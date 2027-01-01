/**
 * Drafter paralelo oficial `DFlash2DraftModel` (`meta-models/Muse-Glimmer-1.5-30B-assistant`, `block_size = 16`:
 * `1` âncora + `15` tokens em paralelo, `5` camadas `sliding_attention` `2048`, `target_layer_ids = [1, 13, 25, 37, 49]`,
 * `mask_token_id = 201818`, `CandidateSelector` `rank = 256, top_k = 16`) para o Muse Glimmer 1.5 (`30B`).
 *
 * Responsabilidades:
 * - carregar e validar em streaming no Pool Host Unificado (`alocar_pool_host_unificado`) os checkpoints oficiais
 *   `DFlash2DraftModel`:
 *   1) `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` (`153` tensores, `1,63 GiB`, `fractional_q4` `gs = 256`),
 *      preservando as `36` matrizes quantizadas diretamente em `FormatoMatrizGlimmer15::FractionalQ4G256` (`N16×K32Split16`
 *      com `FLAG_MATRIZ_G15_W4A16_BF16`, zero requantização para `MXFP4`) e os `45` tensores não-quantizados
 *      (`candidate_selector.*`, `attention_conv.*`, `mlp_conv.*` e normas) em `BF16` exato (`0 ULP`);
 *   2) `meta-models/Muse-Glimmer-1.5-30B-assistant` (`81` tensores `BF16`) e `NVFP4-assistant` (`153` tensores);
 * - injetar os `5` taps (`[1, 13, 25, 37, 49]`, `[n_acc, 33280]` BF16 capturados direto na GPU sem cópia CPU) no anel
 *   circular `SWA-2048` (`ANEL_SWA = 4096`, rewind `O(1)`) via `fc (33280 -> 6656) + hidden_norm + kv_ctx`;
 * - executar em paralelo o bloco `T = 16` (`[ancora, MASK × 15]`, onde `embed_tokens` é lido **sem** `embed_norm` via
 *   `lancar_embedding_norm_mat_g15(..., false, ...)` conforme `modeling_muse_glimmer.py:442`, e `is_causal = false`
 *   dentro do bloco `T = 16` conforme `config.json`), incluindo convolução causal agrupada dinâmica `k = 2, g = 16`
 *   (`proj = 1664`), atenção `GQA 32:8` (`q_norm`/`k_norm` `[128]` + `RoPE theta = 500.000`) e MLP SwiGLU
 *   (`6656 -> 19968 -> 6656`);
 * - selecionar as `15` propostas com `CandidateSelector` (`rank = 256, top_k = 16`, `predecessor_codebook` +
 *   `successor_codebook` `[202048, 256]`) somando o score linear bruto `z_raw` (`output_multiplier = 1.0`, sem
 *   `final_logit_softcapping` conforme `packed_quant_config.json`) extraído diretamente por WMMA QAT `0 ULP`
 *   (`glimmer15_cabeca_top16_wmma_fq4_int8a_df2` em `~4,1 ms`) a `dot_sel`, encadeando `[ancora, p_1..p_15]` na GPU
 *   em `0,00 ms` para o `verify(M = 16)` exato (`δ = 0`), combinado com `IndiceLookupRolanteO1` e bloco fixo `T = 16`.
 *
 * @package megakernel.native.gfx1151.glimmer15
 * @llmdoc Todos os kernels compilam com `0 B/lane` de Scratch, VGPR e SGPR spill em `gfx1150`, `gfx1151` e `gfx1152`.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../../../host_win/json_minimo.h"
#include "../../../host_win/lookup_draft.h"
#include "../../../host_win/pool_host_unificado.h"
#include "../modelos/muse_glimmer_1_5.h"
#include "../mxfp4_delta_e8m0.h"
#include "auxiliares_g15.h"
#include "cabeca_softcap_g15.h"
#include "gemm_denso_g15.h"

namespace megakernel::glimmer15 {

/**
 * Controlador determinístico de largura de bloco especulativo `DFlash2 T = 16` e do cursor do anel circular `SWA-2048`
 * (`ANEL_SWA = 4096`).
 *
 * @llmdoc Livre de estado GPU; mantém `T = min(limite_restante, 16u)` fixo sempre que o anel `SWA-2048` possui contexto
 *   válido (`pos_ctx_valido_ > pos_ctx_base_`), pois em medição `hipEvent` a `93 W` (`Verify M = 16` em `75,93 ms` vs
 *   `Decode M = 1` em `71,95 ms`, `+5,5%`) o bloco fixo `T = 16` vence a histerese com backoff em todos os domínios,
 *   inclusive código (`46,17` vs `38,47 tok/s`, `+20,0%`) e prosa pura (`15,94` vs `14,68 tok/s`, `+8,7%`).
 */
class ControladorHistereseDFlash2G15 {
public:
    static constexpr float EMA_ACEITOS_INICIAL = 2.50f;
    static constexpr float LIMIAR_EMA_T16 = 2.15f;
    static constexpr float LIMIAR_EMA_T8 = 1.65f;

    /**
     * Reinicia o estado de histerese/cooldown e o cursor do anel SWA-2048 exclusivamente para nova requisição fria.
     *
     * @return void
     * @throws Não lança (`noexcept`).
     * @llmdoc Zera `[pos_ctx_base_, pos_ctx_valido_)` e restaura `ema_aceitos_` inicial para `T = 16`.
     */
    void resetar_requisicao_dflash2() noexcept {
        encerrar_requisicao();
        pos_ctx_valido_ = 0;
        pos_ctx_base_ = 0;
    }

    /**
     * Alias compatível com inicialização de vaga para requisição fria.
     *
     * @return void
     * @throws Não lança (`noexcept`).
     * @llmdoc Encaminha diretamente para `resetar_requisicao_dflash2()`.
     */
    void resetar_requisicao() noexcept { resetar_requisicao_dflash2(); }

    /**
     * Encerra a requisição preservando a janela válida `[pos_ctx_base_, pos_ctx_valido_)` para retomada de prefixo.
     *
     * @return void
     * @throws Não lança (`noexcept`).
     * @llmdoc Limpa contadores de histerese, backoff, cooldown e sonda sem descartar o contexto SWA-2048 residente.
     */
    void encerrar_requisicao() noexcept {
        ema_aceitos_ = EMA_ACEITOS_INICIAL;
        passos_ativos_ = 0;
        uns_seguidos_ = 0;
        baixos_ema_seguidos_ = 0;
        cooldown_ = 0;
        nivel_backoff_ = 0;
        sonda_pos_cooldown_ = false;
    }

    /**
     * Registra `n_tokens` comprometidos injetados no anel SWA-2048 (`ANEL_SWA = 4096`) a partir de `pos_inicio`.
     *
     * @param pos_inicio posição absoluta do primeiro token injetado
     * @param n_tokens quantidade de tokens comprometidos injetados
     * @return void
     * @throws Não lança (`noexcept`).
     * @llmdoc Atualiza apenas os limites do anel físico sem alterar `ema_aceitos_`, `cooldown_` ou `nivel_backoff_`.
     */
    void registrar_injecao_ctx(int32_t pos_inicio, int32_t n_tokens) noexcept {
        if (n_tokens <= 0) return;
        if (pos_inicio > pos_ctx_valido_) pos_ctx_base_ = pos_inicio;
        pos_ctx_valido_ = pos_inicio + n_tokens;
        const int32_t piso = std::max<int32_t>(0, pos_ctx_valido_ - dimensoes_glimmer15::ANEL_SWA);
        if (pos_ctx_base_ < piso) pos_ctx_base_ = piso;
    }

    /**
     * Atualiza `pos_ctx_valido_ = pos_base + aceitos` após o verify especulativo preservando `pos_ctx_base_` dentro do
     * anel físico e mantendo intactos os contadores de histerese, `cooldown_` e `nivel_backoff_` entre passos.
     *
     * @param pos_base posição absoluta base do passo especulativo
     * @param aceitos quantidade de tokens aceitos/comprometidos no passo
     * @return void
     * @throws Não lança (`noexcept`).
     * @llmdoc Equivalente sem perda a `registrar_injecao_ctx(pos_base, aceitos)`.
     */
    void ajustar_posicao_pos_verify_dflash2(int32_t pos_base, int32_t aceitos) noexcept {
        registrar_injecao_ctx(pos_base, aceitos);
    }

    /**
     * Rewind O(1) do cursor do anel SWA-2048 para `nova_pos` sem zerar contadores de histerese/cooldown.
     *
     * @param nova_pos nova posição absoluta válida na sequência
     * @return bool verdadeiro se `nova_pos` permaneceu contida na janela física residente `[pos_ctx_base_, pos_ctx_valido_]`
     * @throws Não lança (`noexcept`).
     * @llmdoc Chamado após cada `truncar_para` no verify especulativo; preserva integralmente `ema_aceitos_` e `cooldown_`.
     */
    bool recuar_swa(int32_t nova_pos) noexcept {
        if (nova_pos <= 0) {
            pos_ctx_base_ = 0;
            pos_ctx_valido_ = 0;
            return true;
        }
        if (nova_pos >= pos_ctx_base_ && nova_pos <= pos_ctx_valido_) {
            pos_ctx_valido_ = nova_pos;
            return true;
        }
        pos_ctx_base_ = nova_pos;
        pos_ctx_valido_ = nova_pos;
        return false;
    }

    /**
     * Retorna a largura especulativa ótima `T` (`16` fixo ou `1`) para o próximo passo de geração.
     *
     * @param limite_restante teto de tokens restantes a gerar na requisição
     * @return uint32_t `1u` quando `limite_restante <= 1`, em cooldown explícito ou anel frio, e
     *   `min(limite_restante, 16u)` fixo sempre que `pos_ctx_valido_ > pos_ctx_base_`
     * @throws Não lança (`noexcept`).
     * @llmdoc Política de bloco fixo `T = 16` validada a `93 W` em todos os domínios (`json`, `math`, `code` e `prose`).
     */
    uint32_t largura_bloco_recomendada(uint32_t limite_restante) const noexcept {
        if (limite_restante <= 1u || cooldown_ > 0 || pos_ctx_valido_ <= pos_ctx_base_) {
            return 1u;
        }
        return std::min<uint32_t>(limite_restante, uint32_t(dimensoes_glimmer15::DF2_BLOCO_T));
    }

    /**
     * Retorna a largura especulativa `T_b` (`1`, `8` ou `16`) para uma vaga dentro de um lote `B >= 2` sujeita ao teto
     * roofline `teto_t_lote` escolhido pelo seletor dinâmico `P2` (`8` ou `16`).
     *
     * @param limite_restante teto de tokens restantes a gerar na requisição (`1` durante `thinking_budget` final)
     * @param teto_t_lote teto de bloco do lote (`16u` em `B <= 2` ou alta aceitação `ema >= 5.5f`; `8u` em `B >= 3` com `ema < 5.5f`)
     * @return uint32_t `1u` quando `limite_restante <= 1`, em cooldown ou anel frio, e `min(limite_restante, teto_t_lote, 16u)` caso contrário
     * @throws Não lança (`noexcept`).
     * @llmdoc Preserva `T_b = 1` individual por vaga sem contaminar as demais vagas do lote conjunto.
     */
    uint32_t largura_bloco_recomendada_lote(uint32_t limite_restante, uint32_t teto_t_lote) const noexcept {
        if (limite_restante <= 1u || teto_t_lote <= 1u || cooldown_ > 0 || pos_ctx_valido_ <= pos_ctx_base_) {
            return 1u;
        }
        const uint32_t teto_ef = std::min<uint32_t>(teto_t_lote, uint32_t(dimensoes_glimmer15::DF2_BLOCO_T));
        return std::min<uint32_t>(limite_restante, teto_ef);
    }

    /**
     * Registra quantos tokens (`1..16`) foram comprometidos no passo e atualiza a telemetria EMA de aceitação sem
     * reduzir `T` nem entrar em backoff `M = 1`.
     *
     * @param comprometidos tokens comprometidos neste passo (`1..16`)
     * @return void
     * @throws Não lança (`noexcept`).
     * @llmdoc Mantém `ema_aceitos_` atualizada para diagnóstico em host preservando o regime de bloco fixo `T = 16`.
     */
    void registrar_comprometidos(uint32_t comprometidos) noexcept {
        if (cooldown_ > 0) {
            --cooldown_;
            return;
        }
        ++passos_ativos_;
        sonda_pos_cooldown_ = false;
        const float alpha = (passos_ativos_ <= 2) ? 0.35f : 0.25f;
        ema_aceitos_ = (1.0f - alpha) * ema_aceitos_ + alpha * static_cast<float>(comprometidos);
        uns_seguidos_ = (comprometidos <= 1u) ? (uns_seguidos_ + 1) : 0;
        baixos_ema_seguidos_ = 0;
    }

    /**
     * Retorna o limite superior exclusivo de posições válidas no anel SWA-2048 do drafter.
     *
     * @return int32_t cursor superior válido
     * @throws Não lança (`noexcept`).
     * @llmdoc Leitura O(1) sem efeitos colaterais.
     */
    int32_t pos_ctx_valido() const noexcept { return pos_ctx_valido_; }

    /**
     * Retorna o limite inferior inclusivo de posições válidas no anel SWA-2048 do drafter.
     *
     * @return int32_t cursor base válido
     * @throws Não lança (`noexcept`).
     * @llmdoc Leitura O(1) sem efeitos colaterais.
     */
    int32_t pos_ctx_base() const noexcept { return pos_ctx_base_; }

    /**
     * Retorna a média móvel exponencial corrente de tokens aceitos por passo especulativo.
     *
     * @return float estimativa EMA corrente de `AL`
     * @throws Não lança (`noexcept`).
     * @llmdoc Auxiliar diagnóstico e de inspeção determinística em host.
     */
    float ema_aceitos() const noexcept { return ema_aceitos_; }

    /**
     * Retorna quantos passos especulativos ativos já foram registrados nesta requisição.
     *
     * @return int32_t contagem de passos especulativos concluídos desde `resetar_requisicao` / `encerrar_requisicao`
     * @throws Não lança (`noexcept`).
     * @llmdoc Permite ao seletor dinâmico `P2` distinguir requisições recém-iniciadas (`passos_ativos < 2`) antes da convergência da EMA.
     */
    int32_t passos_ativos() const noexcept { return passos_ativos_; }

    /**
     * Retorna quantos passos puros `M = 1` restam no período atual de `cooldown_`.
     *
     * @return int32_t passos restantes de cooldown (`0` quando especulação está ativa)
     * @throws Não lança (`noexcept`).
     * @llmdoc Auxiliar de inspeção determinística em host.
     */
    int32_t cooldown_restante() const noexcept { return cooldown_; }

    /**
     * Indica se o próximo passo especulativo pós-cooldown executará a sonda curta `T = 8`.
     *
     * @return bool verdadeiro quando aguardando a sonda `T = 8` pós-cooldown
     * @throws Não lança (`noexcept`).
     * @llmdoc Auxiliar de inspeção determinística em host.
     */
    bool em_sonda_pos_cooldown() const noexcept { return sonda_pos_cooldown_; }

private:
    float ema_aceitos_ = EMA_ACEITOS_INICIAL;
    int32_t passos_ativos_ = 0;
    int32_t uns_seguidos_ = 0;
    int32_t baixos_ema_seguidos_ = 0;
    int32_t cooldown_ = 0;
    int32_t nivel_backoff_ = 0;
    bool sonda_pos_cooldown_ = false;
    int32_t pos_ctx_valido_ = 0;
    int32_t pos_ctx_base_ = 0;
};

/**
 * Sub-alocador best-fit thread-safe com até `5` slabs quentes de `46 MiB` úteis alinhados a páginas de `2 MiB` da
 * `UTCL2` (`46 MiB + 2 MiB = 48 MiB == FATIA_MAX_SEGMENTO0_WDDM <= 64 MiB` brutos no `(hipMalloc)`, mantendo a soma com
 * os superblocos quentes do residente em `~446..454 MiB` abaixo do teto `~500 MiB` de `localHeap` no PAL Windows ROCm
 * 10.3 com `UMA = 2 GB`) compartilhado via `std::shared_ptr` entre `ExecutorGlimmer15HIP`, `PesosDFlash2G15GPU` e
 * `EstadoVagaGlimmer15HIP`, e transbordo contíguo em super-slabs de `256 MiB` (`2 MiB` pages) para o `Segment 3`.
 *
 * @llmdoc Reserva os `5` slabs de `46 MiB` (`230 MiB` úteis) do `Segment 0` exclusivamente para os buffers e pesos
 *   quentes `<= 20 MiB` que rodam `16` tokens a cada passo especulativo (sub-arena `M <= 16` do tronco e drafter,
 *   `d_scratch_qat_m16_`, `d_cotas_2b_`, `100%` de `qkv_proj` `19,50 MiB` e `o_proj` `13,00 MiB` das `5` camadas do
 *   `DFlash2`, `seletor_h_proj` `3,25 MiB`, escalas QAT `.escalas_so_f16x2`, normas e `conv_base`), roteando as
 *   matrizes maiores (`> 20 MiB`) e os anéis KV para `overflow_seg3_pool_` (`256 MiB` contíguo no `Segment 3`) sem
 *   fragmentar a `UTCL2` TLB.
 */
class SubAlocadorSeg0Glimmer15 {
public:
    static constexpr size_t TAMANHO_SLAB_FALLBACK_SEG0 = size_t(46ull << 20);
    static constexpr size_t TAMANHO_SLAB_OVERFLOW_SEG3 = size_t(256ull << 20);
    static constexpr size_t LIMIAR_ITEM_QUENTE_SEG0 = size_t(20ull << 20);
    static constexpr uint32_t MAX_SLABS_SEG0 = 5u;
    static constexpr size_t ALINHAMENTO_BASE_2MIB = size_t(2ull << 20);
    static constexpr size_t ORCAMENTO_MAX_SEG0_BYTES =
        size_t(MAX_SLABS_SEG0) * (TAMANHO_SLAB_FALLBACK_SEG0 + ALINHAMENTO_BASE_2MIB);
    static constexpr size_t ALINHAMENTO_SUB_MINIMO = 256u;

    /**
     * Constrói o sub-alocador apoiado em até `5` slabs de `46 MiB` (`2 MiB` pages, `<= 48 MiB` brutos) para `Segment 0`
     * e `SuperSlabPoolHostUnificado(256 MiB, 2 MiB)` para transbordo contíguo no `Segment 3` (e regiões pré-existentes opcionais).
     *
     * @param bases vetor opcional de endereços base device alinhados a `2 MiB` (`nullptr` por padrão)
     * @param caps capacidades úteis correspondentes em bytes (`nullptr` por padrão)
     * @param count quantidade de regiões pré-existentes (`0` por padrão)
     */
    SubAlocadorSeg0Glimmer15(
        const uint64_t* bases = nullptr,
        const uint64_t* caps = nullptr,
        uint32_t count = 0u
    )
        : overflow_seg3_pool_(TAMANHO_SLAB_OVERFLOW_SEG3, ALINHAMENTO_BASE_2MIB) {
        if (bases != nullptr && caps != nullptr && count > 0u) {
            tem_regioes_externas_ = true;
            regioes_.reserve(count);
            for (uint32_t i = 0u; i < count; ++i) {
                if (bases[i] == 0ull || caps[i] == 0ull) continue;
                auto* ptr = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(bases[i]));
                const size_t cap = static_cast<size_t>(caps[i]);
                if (!regioes_.empty() && (regioes_.back().base + regioes_.back().capacidade) == ptr) {
                    regioes_.back().capacidade += cap;
                } else {
                    regioes_.push_back(RegiaoSeg0{ptr, cap, 0u});
                }
            }
        }
    }

    ~SubAlocadorSeg0Glimmer15() noexcept {
        overflow_seg3_pool_.liberar();
        std::lock_guard<std::mutex> lk(mutex_);
        for (auto it = blocos_seg0_.rbegin(); it != blocos_seg0_.rend(); ++it) {
            megakernel::host_win::liberar_pool_host_unificado(*it);
        }
        blocos_seg0_.clear();
        regioes_.clear();
        bytes_reservados_seg0_ = 0ull;
        bytes_usados_seg0_ = 0ull;
    }

    SubAlocadorSeg0Glimmer15(const SubAlocadorSeg0Glimmer15&) = delete;
    SubAlocadorSeg0Glimmer15& operator=(const SubAlocadorSeg0Glimmer15&) = delete;

    /**
     * Sub-aloca `bytes` priorizando os `5` slabs quentes de `46 MiB` (`Segment 0`, `<= 48 MiB` brutos) para itens
     * `<= 20 MiB` com seleção best-fit e roteando itens maiores ou excedentes para super-slabs contíguos de `256 MiB` (`Segment 3`).
     *
     * @param bytes quantidade de bytes solicitada
     * @param contexto rótulo diagnóstico para erros fail-loud
     * @param alinhamento potência de 2 do alinhamento interno (`256 <= alinhamento <= 2 MiB`)
     * @return void* ponteiro device alinhado a `alinhamento`
     * @throws std::invalid_argument se `alinhamento` não for potência de 2 válida
     * @throws std::runtime_error se a alocação no Pool Host Unificado falhar
     * @llmdoc Thread-safe (`std::mutex`).
     */
    void* alocar(
        size_t bytes,
        const char* contexto = "SubAlocadorSeg0Glimmer15",
        size_t alinhamento = ALINHAMENTO_SUB_MINIMO
    ) {
        const size_t bytes_ef = std::max<size_t>(bytes, 16u);
        const size_t alinh_ef = std::max<size_t>(alinhamento, ALINHAMENTO_SUB_MINIMO);
        if (alinh_ef > ALINHAMENTO_BASE_2MIB || (alinh_ef & (alinh_ef - 1u)) != 0u) {
            throw std::invalid_argument(
                std::string(contexto ? contexto : "SubAlocadorSeg0Glimmer15") + ": invalid Segment 0 sub-alignment");
        }
        const size_t masc = alinh_ef - 1u;
        if (bytes_ef > (static_cast<size_t>(-1) - masc)) {
            throw std::runtime_error(
                std::string(contexto ? contexto : "SubAlocadorSeg0Glimmer15") + ": Segment 0 allocation overflow");
        }
        const size_t bytes_al = (bytes_ef + masc) & ~masc;

        if (tem_regioes_externas_ || bytes_al <= LIMIAR_ITEM_QUENTE_SEG0) {
            std::lock_guard<std::mutex> lk(mutex_);
            size_t melhor_idx = regioes_.size();
            size_t melhor_sobra = static_cast<size_t>(-1);
            size_t melhor_off = 0u;
            for (size_t i = 0u; i < regioes_.size(); ++i) {
                const RegiaoSeg0& r = regioes_[i];
                const uintptr_t end_atual = reinterpret_cast<uintptr_t>(r.base) + r.usado;
                const uintptr_t end_al = (end_atual + masc) & ~uintptr_t(masc);
                const size_t off = static_cast<size_t>(end_al - reinterpret_cast<uintptr_t>(r.base));
                if (off <= r.capacidade && (r.capacidade - off) >= bytes_al) {
                    const size_t sobra = (r.capacidade - off) - bytes_al;
                    if (sobra < melhor_sobra) {
                        melhor_sobra = sobra;
                        melhor_idx = i;
                        melhor_off = off;
                        if (sobra == 0u) break;
                    }
                }
            }
            if (melhor_idx < regioes_.size()) {
                RegiaoSeg0& r = regioes_[melhor_idx];
                void* ptr = r.base + melhor_off;
                r.usado = melhor_off + bytes_al;
                bytes_usados_seg0_ += uint64_t(bytes_al);
                return ptr;
            }
            if (blocos_seg0_.size() < MAX_SLABS_SEG0 &&
                bytes_al <= TAMANHO_SLAB_FALLBACK_SEG0 &&
                (bytes_reservados_seg0_ + TAMANHO_SLAB_FALLBACK_SEG0 + ALINHAMENTO_BASE_2MIB) <=
                    ORCAMENTO_MAX_SEG0_BYTES) {
                uint8_t* base_al = nullptr;
                size_t cap_util = 0u;
                auto blk = megakernel::host_win::alocar_alinhado_pool_host_unificado(
                    TAMANHO_SLAB_FALLBACK_SEG0, ALINHAMENTO_BASE_2MIB, base_al, cap_util, forcar_folga_seg0_,
                    contexto ? contexto : "SubAlocadorSeg0Glimmer15.seg0_46m");
                if (base_al == nullptr || cap_util < bytes_al) {
                    megakernel::host_win::liberar_pool_host_unificado(blk);
                    throw std::runtime_error(
                        std::string(contexto ? contexto : "SubAlocadorSeg0Glimmer15") +
                        ": null or undersized 46 MiB Segment 0 slab");
                }
                blocos_seg0_.push_back(blk);
                bytes_reservados_seg0_ += uint64_t(blk.bytes);
                bytes_usados_seg0_ += uint64_t(bytes_al);
                regioes_.push_back(RegiaoSeg0{base_al, cap_util, bytes_al});
                return base_al;
            }
        }
        return overflow_seg3_pool_.alocar(bytes_ef, contexto, alinh_ef);
    }

    /** @return uint64_t total de bytes servidos diretamente pelos slabs de `46 MiB` / regiões do `Segment 0`. */
    uint64_t bytes_usados_seg0() const noexcept {
        std::lock_guard<std::mutex> lk(mutex_);
        return bytes_usados_seg0_;
    }

    /** @return uint64_t total de bytes brutos reservados nos pools de `46 MiB` (`Seg 0`) e `256 MiB` (`Seg 3`). */
    uint64_t bytes_reservados_fallback() const noexcept {
        uint64_t seg0 = 0ull;
        {
            std::lock_guard<std::mutex> lk(mutex_);
            seg0 = bytes_reservados_seg0_;
        }
        return seg0 + overflow_seg3_pool_.bytes_reservados();
    }

private:
    struct RegiaoSeg0 {
        uint8_t* base = nullptr;
        size_t capacidade = 0u;
        size_t usado = 0u;
    };

    mutable std::mutex mutex_;
    std::vector<RegiaoSeg0> regioes_;
    std::vector<megakernel::host_win::BlocoPoolHostUnificado> blocos_seg0_;
    uint64_t bytes_reservados_seg0_ = 0ull;
    uint64_t bytes_usados_seg0_ = 0ull;
    bool forcar_folga_seg0_ = false;
    bool tem_regioes_externas_ = false;
    megakernel::host_win::SuperSlabPoolHostUnificado overflow_seg3_pool_;
};

namespace detalhe_seg0_tls_g15 {
inline thread_local std::weak_ptr<SubAlocadorSeg0Glimmer15> tl_alocador_seg0_ativo;
}  // namespace detalhe_seg0_tls_g15

/**
 * Registra o `SubAlocadorSeg0Glimmer15` da sessão ativa na thread corrente para que `carregar_pesos_dflash2_g15` e
 * `EstadoVagaGlimmer15HIP::inicializar` o consumam automaticamente mesmo sem argumento explícito.
 *
 * @param aloc instância compartilhada do sub-alocador da sessão
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Mantém `std::weak_ptr` para nunca prolongar artificialmente o tempo de vida da sessão.
 */
inline void definir_alocador_seg0_ativo_g15(const std::shared_ptr<SubAlocadorSeg0Glimmer15>& aloc) noexcept {
    detalhe_seg0_tls_g15::tl_alocador_seg0_ativo = aloc;
}

/**
 * Obtém o `SubAlocadorSeg0Glimmer15` ativo na thread corrente (ou `nullptr` se não houver sessão registrada).
 *
 * @return std::shared_ptr<SubAlocadorSeg0Glimmer15> referência compartilhada ativa ou `nullptr`
 * @throws Não lança (`noexcept`).
 * @llmdoc Usado como padrão transparente na carga do `DFlash2` e na inicialização de vagas.
 */
inline std::shared_ptr<SubAlocadorSeg0Glimmer15> obter_alocador_seg0_ativo_g15() noexcept {
    return detalhe_seg0_tls_g15::tl_alocador_seg0_ativo.lock();
}

/**
 * Remove o registro thread-local se ele ainda apontar para `esperado` (ou se já tiver expirado).
 *
 * @param esperado ponteiro bruto do sub-alocador que está encerrando sua sessão
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Evita desregistrar outra instância caso duas sessões aninhadas coexistam na mesma thread.
 */
inline void limpar_alocador_seg0_ativo_g15(const SubAlocadorSeg0Glimmer15* esperado) noexcept {
    const auto atual = detalhe_seg0_tls_g15::tl_alocador_seg0_ativo.lock();
    if (!atual || atual.get() == esperado) {
        detalhe_seg0_tls_g15::tl_alocador_seg0_ativo.reset();
    }
}

/** Pesos residentes na GPU de uma das 5 camadas do `DFlash2DraftModel` (`Muse-Glimmer-1.5-30B-INT4-assistant` / `assistant`). */
struct PesosCamadaDFlash2G15GPU {
    uint16_t* input_layernorm = nullptr;       ///< BF16 [6656]
    uint16_t* post_attn_layernorm = nullptr;   ///< BF16 [6656]
    uint16_t* attn_conv_base = nullptr;        ///< BF16 [2, 2, 6656]
    MatrizDensaGlimmer15GPU attn_conv_proj{};  ///< BF16Denso (0 ULP) ou MXFP4+Delta-E8M0 [1664, 6656]
    uint16_t* mlp_conv_base = nullptr;         ///< BF16 [2, 2, 6656]
    MatrizDensaGlimmer15GPU mlp_conv_proj{};   ///< BF16Denso (0 ULP) ou MXFP4+Delta-E8M0 [1664, 6656]
    MatrizDensaGlimmer15GPU qkv_proj{};        ///< FractionalQ4G256 (W4A16) ou MXFP4+Delta-E8M0 [6144, 6656] fundida [q(4096)|k(1024)|v(1024)]
    MatrizDensaGlimmer15GPU o_proj{};          ///< FractionalQ4G256 (W4A16) ou MXFP4+Delta-E8M0 [6656, 4096]
    uint16_t* q_norm = nullptr;                ///< BF16 [128]
    uint16_t* k_norm = nullptr;                ///< BF16 [128]
    MatrizDensaGlimmer15GPU gate_up_proj{};    ///< FractionalQ4G256 (W4A16) ou MXFP4+Delta-E8M0 [39936, 6656] fundida [gate(19968)|up(19968)]
    MatrizDensaGlimmer15GPU down_proj{};       ///< FractionalQ4G256 (W4A16) ou MXFP4+Delta-E8M0 [6656, 19968]
};

/**
 * Pesos completos residentes no Pool Host Unificado do proponente `DFlash2DraftModel` (`T = 16`), com posse RAII via
 * `BlocoPoolHostUnificado`.
 *
 * @llmdoc Todos os blocos são alocados por `alocar_pool_host_unificado` e liberados deterministicamente por
 *   `liberar_pool_host_unificado` no destrutor.
 */
struct PesosDFlash2G15GPU {
    MatrizDensaGlimmer15GPU fc{};              ///< FractionalQ4G256 (W4A16) ou MXFP4+Delta-E8M0 [6656, 33280]
    uint16_t* hidden_norm = nullptr;           ///< BF16 [6656]
    uint16_t* norm_final = nullptr;            ///< BF16 [6656]
    MatrizDensaGlimmer15GPU seletor_h_proj{};  ///< BF16Denso (0 ULP) ou MXFP4+Delta-E8M0 [256, 6656]
    uint16_t* pred_codebook = nullptr;         ///< BF16 [202048, 256]
    uint16_t* succ_codebook = nullptr;         ///< BF16 [202048, 256]
    PesosCamadaDFlash2G15GPU camadas[dimensoes_glimmer15::DF2_CAMADAS]{};
    uint64_t bytes_alocados_total = 0ull;
    std::vector<megakernel::host_win::BlocoPoolHostUnificado> alocacoes_pool_;

    PesosDFlash2G15GPU() = default;
    PesosDFlash2G15GPU(const PesosDFlash2G15GPU&) = delete;
    PesosDFlash2G15GPU& operator=(const PesosDFlash2G15GPU&) = delete;

    PesosDFlash2G15GPU(PesosDFlash2G15GPU&& outro) noexcept { *this = std::move(outro); }
    PesosDFlash2G15GPU& operator=(PesosDFlash2G15GPU&& outro) noexcept {
        if (this != &outro) {
            liberar();
            fc = outro.fc;
            hidden_norm = outro.hidden_norm;
            norm_final = outro.norm_final;
            seletor_h_proj = outro.seletor_h_proj;
            pred_codebook = outro.pred_codebook;
            succ_codebook = outro.succ_codebook;
            for (int c = 0; c < dimensoes_glimmer15::DF2_CAMADAS; ++c) {
                camadas[c] = outro.camadas[c];
            }
            bytes_alocados_total = outro.bytes_alocados_total;
            alocacoes_pool_ = std::move(outro.alocacoes_pool_);
            ref_seg0_ = std::move(outro.ref_seg0_);
            slab_fallback_ = std::move(outro.slab_fallback_);
            arena_ativa_ptr_ = outro.arena_ativa_ptr_;
            arena_ativa_restante_ = outro.arena_ativa_restante_;
            outro.alocacoes_pool_.clear();
            outro.zerar_ponteiros_();
        }
        return *this;
    }

    ~PesosDFlash2G15GPU() noexcept { liberar(); }

    /**
     * Vincula o sub-alocador `Segment 0` (`2 MiB` pages) da sessão para hospedar os pesos do `DFlash2` no carveout `UMA = 2 GB`.
     *
     * @param aloc sub-alocador compartilhado do `Segment 0` (pode ser `nullptr` para usar `SuperSlabPoolHostUnificado(64 MiB, 2 MiB)`)
     * @return void
     * @throws Não lança (`noexcept`).
     * @llmdoc Mantém referência `std::shared_ptr` até `liberar()`.
     */
    void vincular_alocador_seg0(std::shared_ptr<SubAlocadorSeg0Glimmer15> aloc) noexcept {
        ref_seg0_ = std::move(aloc);
    }

    /**
     * Libera todos os blocos próprios alocados no Pool Host Unificado e solta a referência ao sub-alocador `Segment 0`.
     *
     * @return void
     * @throws Não lança (`noexcept`).
     * @llmdoc Seguro contra chamadas repetidas.
     */
    void liberar() noexcept {
        for (auto& b : alocacoes_pool_) {
            megakernel::host_win::liberar_pool_host_unificado(b);
        }
        alocacoes_pool_.clear();
        slab_fallback_.liberar();
        ref_seg0_.reset();
        zerar_ponteiros_();
    }

    /**
     * Pré-aloca um super-bloco contíguo alinhado a `2 MiB` (`<= 128 MiB`) quando `ref_seg0_` não está vinculado.
     *
     * @param bytes_uteis soma exata dos tamanhos alinhados a `256 B` a sub-alocar neste super-bloco
     * @param contexto rótulo descritivo para diagnóstico fail-loud
     * @return void
     * @throws std::runtime_error se a alocação no Pool Host Unificado falhar
     * @llmdoc Quando `ref_seg0_ != nullptr`, delega cada tensor diretamente aos blocos pré-reservados de `128 MiB` do `Segment 0`.
     */
    void reservar_superbloco(size_t bytes_uteis, const char* contexto) {
        if (bytes_uteis == 0u || ref_seg0_ != nullptr) return;
        const size_t bytes_alinh = alinhar_256_df2_(bytes_uteis);
        uint8_t* base_al = nullptr;
        size_t cap_util = 0u;
        bool forcar_folga = false;
        auto blk = megakernel::host_win::alocar_alinhado_pool_host_unificado(
            bytes_alinh, SubAlocadorSeg0Glimmer15::ALINHAMENTO_BASE_2MIB, base_al, cap_util, forcar_folga, contexto);
        alocacoes_pool_.push_back(blk);
        arena_ativa_ptr_ = base_al;
        arena_ativa_restante_ = cap_util;
    }

    /**
     * Aloca `bytes` alinhados a `256 B` priorizando os blocos `2 MiB` do `Segment 0` (`ref_seg0_`) ou `SuperSlabPoolHostUnificado(64 MiB, 2 MiB)`.
     *
     * @param bytes quantidade de bytes a alocar
     * @param contexto rótulo descritivo para erro fail-loud
     * @return void* ponteiro device alinhado a `256 B`
     * @throws std::runtime_error se a alocação falhar
     * @llmdoc Todos os tensores individuais do `DFlash2` têm `<= 126,75 MiB <= 128 MiB`, cabendo inteiros nos blocos do `Segment 0`.
     */
    void* alocar_pool(size_t bytes, const char* contexto) {
        const size_t bytes_ef = std::max<size_t>(bytes, 16u);
        if (ref_seg0_ != nullptr) {
            void* ptr = ref_seg0_->alocar(bytes_ef, contexto, 256u);
            bytes_alocados_total += bytes;
            return ptr;
        }
        const size_t bytes_256 = alinhar_256_df2_(bytes_ef);
        if (arena_ativa_ptr_ != nullptr && bytes_256 <= arena_ativa_restante_) {
            void* ptr = arena_ativa_ptr_;
            arena_ativa_ptr_ += bytes_256;
            arena_ativa_restante_ -= bytes_256;
            bytes_alocados_total += bytes;
            return ptr;
        }
        void* ptr = slab_fallback_.alocar(bytes_ef, contexto, 256u);
        bytes_alocados_total += bytes;
        return ptr;
    }

private:
    static constexpr size_t alinhar_256_df2_(size_t b) noexcept {
        return (b + 255u) & ~size_t(255u);
    }

    std::shared_ptr<SubAlocadorSeg0Glimmer15> ref_seg0_{};
    megakernel::host_win::SuperSlabPoolHostUnificado slab_fallback_{
        SubAlocadorSeg0Glimmer15::TAMANHO_SLAB_FALLBACK_SEG0,
        SubAlocadorSeg0Glimmer15::ALINHAMENTO_BASE_2MIB};
    uint8_t* arena_ativa_ptr_ = nullptr;
    size_t arena_ativa_restante_ = 0u;

    void zerar_ponteiros_() noexcept {
        fc = {};
        hidden_norm = nullptr;
        norm_final = nullptr;
        seletor_h_proj = {};
        pred_codebook = nullptr;
        succ_codebook = nullptr;
        for (int c = 0; c < dimensoes_glimmer15::DF2_CAMADAS; ++c) {
            camadas[c] = {};
        }
        bytes_alocados_total = 0ull;
        arena_ativa_ptr_ = nullptr;
        arena_ativa_restante_ = 0u;
    }
};

/**
 * Convolução dinâmica causal agrupada de 2 taps (`k = 2, g = 16, grupos = 416`, `y[t] = (base[0]+d0)*x[t] + (base[1]+d1)*x[t-1]`).
 *
 * @param x_in `[T, 6656]` BF16 entrada da convolução
 * @param base_kernel `[2, 2, 6656]` BF16 (`estagio = 0` pré, `estagio = 1` pós)
 * @param coef_din `[T, 1664]` BF16 (`estagio * 832 + tap * 416 + grupo`)
 * @param y_out `[T, 6656]` BF16 saída quando `somar_ao_residual == false`
 * @param residual_inout `[T, 6656]` BF16 acumulador residual atualizado quando `somar_ao_residual == true`
 * @param largura_t largura `T` (`1..16`) do bloco paralelo
 * @param estagio `0` (pré-projeção) ou `1` (pós-projeção)
 * @param somar_ao_residual verdadeiro no estágio pós para fundir `residual += conv_pos(sub_out)`
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(26, largura_t)`, Block: `(256)` (`0 B/lane` spill em `gfx1150`, `gfx1151` e `gfx1152`).
 */
__global__ __launch_bounds__(256, 4)
inline void df2_g15_conv_agrupada_2taps(
    const uint16_t* __restrict__ x_in,
    const uint16_t* __restrict__ base_kernel,
    const uint16_t* __restrict__ coef_din,
    uint16_t* __restrict__ y_out,
    uint16_t* __restrict__ residual_inout,
    uint32_t largura_t,
    uint32_t estagio,
    bool somar_ao_residual
) {
    constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);
    constexpr uint32_t GRUPOS = uint32_t(dimensoes_glimmer15::DF2_CONV_GRUPOS);      // 416
    constexpr uint32_t PROJ_N = uint32_t(dimensoes_glimmer15::DF2_CONV_PROJ_N);      // 1664
    const uint32_t col = blockIdx.x * 256u + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (col >= H || t >= largura_t) return;

    const uint32_t g = col >> 4;  // grupo de 16 canais (0..415)
    const uint16_t* b0 = base_kernel + (uint64_t(estagio) * 2ull + 0ull) * H;
    const uint16_t* b1 = base_kernel + (uint64_t(estagio) * 2ull + 1ull) * H;
    const uint32_t off_est = estagio * (2u * GRUPOS);

    const float d0 = bf16_para_f32_g15(coef_din[uint64_t(t) * PROJ_N + off_est + g]);
    float val = (bf16_para_f32_g15(b0[col]) + d0) * bf16_para_f32_g15(x_in[uint64_t(t) * H + col]);
    if (t > 0u) {
        const float d1 = bf16_para_f32_g15(coef_din[uint64_t(t) * PROJ_N + off_est + GRUPOS + g]);
        val = fmaf(bf16_para_f32_g15(b1[col]) + d1, bf16_para_f32_g15(x_in[uint64_t(t - 1u) * H + col]), val);
    }

    if (somar_ao_residual) {
        const uint64_t idx = uint64_t(t) * H + col;
        residual_inout[idx] = f32_para_bf16_g15(bf16_para_f32_g15(residual_inout[idx]) + val);
    } else {
        y_out[uint64_t(t) * H + col] = f32_para_bf16_g15(val);
    }
}

/**
 * Funde o estágio pós (`estagio = 1`) da convolução dinâmica causal de 2 taps (`residual[t] += conv_pos(x_in[t], x_in[t-1])`)
 * com a `MuseGlimmerRMSNorm` não-centrada seguinte (`post_attn_layernorm`, `layers[c+1].input_layernorm` ou `norm_final`)
 * em um único kernel via LDS (`13.312 B <= 16 KiB`), preservando paridade `0 ULP` bit a bit e `0 B/lane` de spill.
 *
 * @param x_in `[largura_t, 6656]` BF16 saída de `o_proj` ou `down_proj`
 * @param base_kernel `[2, 2, 6656]` BF16 pesos base da convolução (`usa estagio = 1` em `base_kernel + 2 * 6656`)
 * @param coef_din `[largura_t, 1664]` BF16 coeficientes dinâmicos por grupo de `16` canais
 * @param residual_inout `[largura_t, 6656]` BF16 acumulador residual atualizado in-place para todos `t ∈ [0, largura_t)`
 * @param peso_norm `[6656]` BF16 peso da `RMSNorm` seguinte (`nullptr` equivale a ganho unitário `1.0f`)
 * @param norm_out `[largura_t, 6656]` (ou `[largura_t - 1, 6656]` quando `apenas_propostas == true`) BF16 saída normalizada
 * @param largura_t largura `T` (`1..16`) do bloco paralelo do drafter
 * @param eps constante `epsilon` da `RMSNorm` (`DF2_RMS_EPS = 1e-5f`)
 * @param apenas_propostas verdadeiro no final da última camada (`norm_final`), gravando `t >= 1` em `norm_out[t - 1]`
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(largura_t)`, Block: `(256)` (`8` ondas `wave32`, `13.344 B <= 16 KiB` LDS -> `4` CTAs/CU = `32`
 *   ondas/WGP, `0 B/lane` scratch e `0` spill em `gfx1150`, `gfx1151` e `gfx1152`). Elimina `10` lançamentos de kernel e
 *   `10` releituras de `d_residual_` da DRAM por passo especulativo `DFlash2 T = 16`.
 */
__global__ __launch_bounds__(256, 4)
inline void df2_g15_conv_pos_rmsnorm_t16(
    const uint16_t* __restrict__ x_in,
    const uint16_t* __restrict__ base_kernel,
    const uint16_t* __restrict__ coef_din,
    uint16_t* __restrict__ residual_inout,
    const uint16_t* __restrict__ peso_norm,
    uint16_t* __restrict__ norm_out,
    uint32_t largura_t,
    float eps,
    bool apenas_propostas = false
) {
    const uint32_t t = blockIdx.x;
    if (t >= largura_t) return;

    constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);
    constexpr uint32_t GRUPOS = uint32_t(dimensoes_glimmer15::DF2_CONV_GRUPOS);
    constexpr uint32_t PROJ_N = uint32_t(dimensoes_glimmer15::DF2_CONV_PROJ_N);
    constexpr uint32_t OFF_EST1 = 2u * GRUPOS;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    const uint16_t* b0 = base_kernel + 2ull * H;
    const uint16_t* b1 = base_kernel + 3ull * H;
    const uint16_t* x_cur = x_in + uint64_t(t) * H;
    const uint16_t* x_ant = (t > 0u) ? (x_in + uint64_t(t - 1u) * H) : nullptr;
    const uint16_t* coef_t = coef_din + uint64_t(t) * PROJ_N + OFF_EST1;
    uint16_t* res_t = residual_inout + uint64_t(t) * H;

    __shared__ alignas(16) uint16_t lds_res[H];
    __shared__ float lds_s2[8];

    float s2 = 0.0f;
    for (uint32_t col = tid; col < H; col += 256u) {
        const uint32_t g = col >> 4;
        const float d0 = bf16_para_f32_g15(coef_t[g]);
        float val = (bf16_para_f32_g15(b0[col]) + d0) * bf16_para_f32_g15(x_cur[col]);
        if (t > 0u) {
            const float d1 = bf16_para_f32_g15(coef_t[GRUPOS + g]);
            val = fmaf(bf16_para_f32_g15(b1[col]) + d1, bf16_para_f32_g15(x_ant[col]), val);
        }
        const uint16_t soma = f32_para_bf16_g15(bf16_para_f32_g15(res_t[col]) + val);
        res_t[col] = soma;
        lds_res[col] = soma;
        const float rx = bf16_para_f32_g15(soma);
        s2 = fmaf(rx, rx, s2);
    }

    if (apenas_propostas && t == 0u) return;

    s2 = somar_onda32_g15(s2);
    if (lane == 0u) lds_s2[onda] = s2;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds_s2[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) lds_s2[0] = rsqrtf(tot / float(H) + eps);
    }
    __syncthreads();

    const float inv = lds_s2[0];
    const uint32_t t_dst = apenas_propostas ? (t - 1u) : t;
    uint16_t* dst = norm_out + uint64_t(t_dst) * H;
    for (uint32_t col = tid; col < H; col += 256u) {
        const float w = (peso_norm != nullptr) ? bf16_para_f32_g15(peso_norm[col]) : 1.0f;
        dst[col] = f32_para_bf16_g15(bf16_para_f32_g15(lds_res[col]) * inv * w);
    }
}

/**
 * Grava `(K_ctx, V_ctx)` (`[n_acc, 8, 128]`) dos tokens comprometidos no anel SWA-2048 de uma camada do DFlash2
 * aplicando `k_norm [128]` (`RMSNorm` com escala, `eps = 1e-5`) + `RoPE` NeoX `theta = 500.000`.
 *
 * @param k_in `[n_acc, passo_k]` BF16 início das colunas `K` (`1024` canais por linha)
 * @param v_in `[n_acc, passo_v]` BF16 início das colunas `V` (`1024` canais por linha)
 * @param k_norm_w `[128]` BF16 peso de `k_norm`
 * @param k_anel `[ANEL_SWA, 8, 128]` BF16 anel circular SWA-2048 de chaves
 * @param v_anel `[ANEL_SWA, 8, 128]` BF16 anel circular SWA-2048 de valores
 * @param pos_ctx_ini posição absoluta do primeiro token do lote `n_acc`
 * @param n_acc quantidade de tokens comprometidos a gravar
 * @param passo_k stride em elementos BF16 entre linhas consecutivas de `k_in` (`2048` na fatia `k|v` fundida)
 * @param passo_v stride em elementos BF16 entre linhas consecutivas de `v_in` (`2048` na fatia `k|v` fundida)
 * @return void
 * @llmdoc Grid: `(8, n_acc)`, Block: `(64)` (`0 B/lane` spill).
 */
__global__ __launch_bounds__(64, 8)
inline void df2_g15_gravar_kv_contexto_anel(
    const uint16_t* __restrict__ k_in,
    const uint16_t* __restrict__ v_in,
    const uint16_t* __restrict__ k_norm_w,
    uint16_t* __restrict__ k_anel,
    uint16_t* __restrict__ v_anel,
    uint32_t pos_ctx_ini,
    uint32_t n_acc,
    uint32_t passo_k = 1024u,
    uint32_t passo_v = 1024u
) {
    const uint32_t h_kv = blockIdx.x;  // 0..7
    const uint32_t t = blockIdx.y;     // 0..n_acc-1
    const uint32_t tid = threadIdx.x;  // 0..63
    if (h_kv >= 8u || t >= n_acc) return;

    const uint16_t* ks = k_in + uint64_t(t) * uint64_t(passo_k) + uint64_t(h_kv) * 128ull;
    const uint16_t* vs = v_in + uint64_t(t) * uint64_t(passo_v) + uint64_t(h_kv) * 128ull;

    const float x0 = bf16_para_f32_g15(ks[tid]);
    const float x1 = bf16_para_f32_g15(ks[tid + 64u]);
    float s2 = somar_onda32_g15(fmaf(x0, x0, x1 * x1));
    __shared__ float lds[2];
    if ((tid & 31u) == 0u) lds[tid >> 5] = s2;
    __syncthreads();
    const float inv = rsqrtf((lds[0] + lds[1]) * (1.0f / 128.0f) + dimensoes_glimmer15::DF2_RMS_EPS);

    float y0 = x0 * inv * bf16_para_f32_g15(k_norm_w[tid]);
    float y1 = x1 * inv * bf16_para_f32_g15(k_norm_w[tid + 64u]);

    constexpr float LOG2_ROPE_THETA_DF2 = 18.931568569324174f;
    const uint32_t pos_abs = pos_ctx_ini + t;
    const float inv_freq = exp2f(-float(2u * tid) * (LOG2_ROPE_THETA_DF2 * (1.0f / 128.0f)));
    const float ang = float(pos_abs) * inv_freq;
    float s = 0.0f;
    float c = 0.0f;
    __sincosf(ang, &s, &c);
    const float r0 = fmaf(y0, c, -y1 * s);
    const float r1 = fmaf(y1, c,  y0 * s);

    const uint32_t slot = pos_abs & (uint32_t(dimensoes_glimmer15::ANEL_SWA) - 1u);
    const uint64_t off = (uint64_t(slot) * 8ull + h_kv) * 128ull;
    k_anel[off + tid]       = f32_para_bf16_g15(r0);
    k_anel[off + tid + 64u] = f32_para_bf16_g15(r1);
    v_anel[off + tid]       = vs[tid];
    v_anel[off + tid + 64u] = vs[tid + 64u];
}

/**
 * Normaliza e aplica `RoPE` (`theta = 500.000`) em `Q_bloco [T, 32, 128]` e `K_bloco [T, 8, 128]` do bloco `T <= 16`.
 *
 * @param q_bloco `[largura_t, passo_q]` BF16 início das colunas `Q` (`4096` canais por linha)
 * @param k_bloco `[largura_t, passo_k]` BF16 início das colunas `K` (`1024` canais por linha)
 * @param q_norm_w `[128]` BF16 peso de `q_norm`
 * @param k_norm_w `[128]` BF16 peso de `k_norm`
 * @param pos_bloco posição absoluta do token âncora `t = 0`
 * @param largura_t largura `T` (`1..16`) do bloco paralelo
 * @param passo_q stride em elementos BF16 entre linhas consecutivas de `q_bloco` (`6144` em `qkv_proj` fundida)
 * @param passo_k stride em elementos BF16 entre linhas consecutivas de `k_bloco` (`6144` em `qkv_proj` fundida)
 * @return void
 * @llmdoc Grid: `(40, largura_t)`, Block: `(64)` (`0 B/lane` spill).
 */
__global__ __launch_bounds__(64, 8)
inline void df2_g15_norm_rope_bloco(
    uint16_t* __restrict__ q_bloco,
    uint16_t* __restrict__ k_bloco,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    uint32_t pos_bloco,
    uint32_t largura_t,
    uint32_t passo_q = 4096u,
    uint32_t passo_k = 1024u
) {
    const uint32_t item = blockIdx.x;  // 0..31 = Q, 32..39 = K
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;  // 0..63
    if (item >= 40u || t >= largura_t) return;

    const bool eh_q = (item < 32u);
    const uint32_t h = eh_q ? item : (item - 32u);
    uint16_t* vec = eh_q ? (q_bloco + uint64_t(t) * uint64_t(passo_q) + uint64_t(h) * 128ull)
                         : (k_bloco + uint64_t(t) * uint64_t(passo_k) + uint64_t(h) * 128ull);
    const uint16_t* nw = eh_q ? q_norm_w : k_norm_w;

    const float x0 = bf16_para_f32_g15(vec[tid]);
    const float x1 = bf16_para_f32_g15(vec[tid + 64u]);
    float s2 = somar_onda32_g15(fmaf(x0, x0, x1 * x1));
    __shared__ float lds[2];
    if ((tid & 31u) == 0u) lds[tid >> 5] = s2;
    __syncthreads();
    const float inv = rsqrtf((lds[0] + lds[1]) * (1.0f / 128.0f) + dimensoes_glimmer15::DF2_RMS_EPS);

    const float y0 = x0 * inv * bf16_para_f32_g15(nw[tid]);
    const float y1 = x1 * inv * bf16_para_f32_g15(nw[tid + 64u]);
    constexpr float LOG2_ROPE_THETA_DF2 = 18.931568569324174f;
    const uint32_t pos_abs = pos_bloco + t;
    const float inv_freq = exp2f(-float(2u * tid) * (LOG2_ROPE_THETA_DF2 * (1.0f / 128.0f)));
    const float ang = float(pos_abs) * inv_freq;
    float s = 0.0f;
    float c = 0.0f;
    __sincosf(ang, &s, &c);
    vec[tid]       = f32_para_bf16_g15(fmaf(y0, c, -y1 * s));
    vec[tid + 64u] = f32_para_bf16_g15(fmaf(y1, c,  y0 * s));
}

/**
 * Atenção GQA `32:8` (`4:1`) do `DFlash2DraftModel` (`is_causal = false` dentro do bloco `T = 16` + janela `SWA-2048`
 * sobre o anel de contexto `[pos_ctx_ini .. pos_ctx_valido)`!) com leituras/escritas `uint2` (`64-bit`) 100% coalescidas
 * e passo duplo no anel SWA.
 *
 * @param q_bloco `[largura_t, passo_q]` BF16 início das colunas `Q` normalizadas com RoPE
 * @param k_bloco `[largura_t, passo_k]` BF16 início das colunas `K` normalizadas com RoPE
 * @param v_bloco `[largura_t, passo_v]` BF16 início das colunas `V` do bloco paralelo
 * @param k_anel `[ANEL_SWA, 8, 128]` BF16 anel SWA-2048 de chaves comprometidas
 * @param v_anel `[ANEL_SWA, 8, 128]` BF16 anel SWA-2048 de valores comprometidos
 * @param attn_out `[largura_t, 4096]` BF16 saída contígua da atenção para `o_proj`
 * @param pos_ctx_base limite inferior válido no anel SWA-2048
 * @param pos_ctx_valido limite superior exclusivo válido no anel SWA-2048
 * @param pos_bloco posição absoluta da âncora `t = 0`
 * @param largura_t largura `T` (`1..16`) do bloco paralelo
 * @param passo_q stride em elementos BF16 entre linhas de `q_bloco` (`6144` em `qkv_proj` fundida)
 * @param passo_k stride em elementos BF16 entre linhas de `k_bloco` (`6144` em `qkv_proj` fundida)
 * @param passo_v stride em elementos BF16 entre linhas de `v_bloco` (`6144` em `qkv_proj` fundida)
 * @return void
 * @llmdoc Grid: `(8, largura_t)`, Block: `(128)` (`4` ondas `wave32` cooperativas por `(kv_head, token_t)`, compartilhando
 *   em `8 KiB` de LDS (`TILE_SWA = 16`, `8` CTAs/WGP = `160` slots simultâneos >= `128` CTAs -> `1` única onda de hardware!)
 *   a carga de `k_anel`/`v_anel` e `k_bloco`/`v_bloco` entre as `4` cabeças Q de cada cabeça KV (`GQA 4:1`), cortando `4×`
 *   a releitura global do anel SWA e `4×` o overhead de despacho de workgroups com `0 ULP` e `0 B/lane` spill).
 */
__global__ __launch_bounds__(128, 8)
inline void df2_g15_atencao_swa_bloco_t16(
    const uint16_t* __restrict__ q_bloco,
    const uint16_t* __restrict__ k_bloco,
    const uint16_t* __restrict__ v_bloco,
    const uint16_t* __restrict__ k_anel,
    const uint16_t* __restrict__ v_anel,
    uint16_t* __restrict__ attn_out,
    uint32_t pos_ctx_base,
    uint32_t pos_ctx_valido,
    uint32_t pos_bloco,
    uint32_t largura_t,
    uint32_t passo_q = 4096u,
    uint32_t passo_k = 1024u,
    uint32_t passo_v = 1024u
) {
    const uint32_t h_kv = blockIdx.x;          // 0..7 (8 cabeças KV, GQA 4:1)
    const uint32_t t = blockIdx.y;             // 0..largura_t-1
    if (h_kv >= 8u || t >= largura_t) return;

    const uint32_t onda = threadIdx.x >> 5;    // 0..3 (4 cabeças Q da cabeça h_kv)
    const uint32_t lane = threadIdx.x & 31u;   // 0..31
    const uint32_t h_q = h_kv * 4u + onda;     // 0..31
    const uint32_t c4 = lane * 4u;             // 4 canais BF16 contíguos (8 B = uint2) por lane

    const uint16_t* qv = q_bloco + uint64_t(t) * uint64_t(passo_q) + uint64_t(h_q) * 128ull + c4;
    const uint2 q_pk = *reinterpret_cast<const uint2*>(qv);
    const float q0 = bf16_para_f32_g15(uint16_t(q_pk.x));
    const float q1 = bf16_para_f32_g15(uint16_t(q_pk.x >> 16));
    const float q2 = bf16_para_f32_g15(uint16_t(q_pk.y));
    const float q3 = bf16_para_f32_g15(uint16_t(q_pk.y >> 16));
    constexpr float ESC = dimensoes_glimmer15::ESCALA_ATENCAO;
    constexpr uint32_t MASC_ANEL = uint32_t(dimensoes_glimmer15::ANEL_SWA) - 1u;
    constexpr uint32_t TILE_SWA = 16u;

    __shared__ uint2 lds_k[TILE_SWA][32];
    __shared__ uint2 lds_v[TILE_SWA][32];

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const uint32_t pos_q = pos_bloco + t;
    const uint32_t swa_piso = (pos_q >= uint32_t(dimensoes_glimmer15::JANELA_SWA))
        ? (pos_q + 1u - uint32_t(dimensoes_glimmer15::JANELA_SWA))
        : 0u;
    const uint32_t ctx_ini = (pos_ctx_base > swa_piso) ? pos_ctx_base : swa_piso;

    // 1) Contexto comprometido no anel SWA-2048: carga cooperativa 1x por cabeça KV (corte 4x de VMEM) + redução 0 ULP em pares
    for (uint32_t blk_base = ctx_ini; blk_base < pos_ctx_valido; blk_base += TILE_SWA) {
        const uint32_t qtd_blk = ((pos_ctx_valido - blk_base) < TILE_SWA) ? (pos_ctx_valido - blk_base) : TILE_SWA;
        for (uint32_t r = onda; r < qtd_blk; r += 4u) {
            const uint32_t pk_r = blk_base + r;
            const uint64_t off = (uint64_t(pk_r & MASC_ANEL) * 8ull + h_kv) * 128ull + c4;
            lds_k[r][lane] = *reinterpret_cast<const uint2*>(k_anel + off);
            lds_v[r][lane] = *reinterpret_cast<const uint2*>(v_anel + off);
        }
        barreira_lds_g15();

        uint32_t i = 0u;
        for (; i + 1u < qtd_blk; i += 2u) {
            const uint2 ka = lds_k[i][lane];
            const uint2 kb = lds_k[i + 1u][lane];
            const uint2 va = lds_v[i][lane];
            const uint2 vb = lds_v[i + 1u][lane];

            float d0 = fmaf(q0, bf16_para_f32_g15(uint16_t(ka.x)),
                       fmaf(q1, bf16_para_f32_g15(uint16_t(ka.x >> 16)),
                       fmaf(q2, bf16_para_f32_g15(uint16_t(ka.y)),
                            q3 * bf16_para_f32_g15(uint16_t(ka.y >> 16)))));
            float d1 = fmaf(q0, bf16_para_f32_g15(uint16_t(kb.x)),
                       fmaf(q1, bf16_para_f32_g15(uint16_t(kb.x >> 16)),
                       fmaf(q2, bf16_para_f32_g15(uint16_t(kb.y)),
                            q3 * bf16_para_f32_g15(uint16_t(kb.y >> 16)))));
            d0 = somar_onda32_g15(d0) * ESC;
            d1 = somar_onda32_g15(d1) * ESC;

            const float m_par = fmaxf(d0, d1);
            const float mn = fmaxf(m_max, m_par);
            const float re = (m_max == -INFINITY) ? 0.0f : ((m_max == mn) ? 1.0f : expf(m_max - mn));
            const float p0 = expf(d0 - mn);
            const float p1 = expf(d1 - mn);
            l_sum = fmaf(l_sum, re, p0 + p1);
            m_max = mn;

            o0 = fmaf(p1, bf16_para_f32_g15(uint16_t(vb.x)),       fmaf(p0, bf16_para_f32_g15(uint16_t(va.x)),       o0 * re));
            o1 = fmaf(p1, bf16_para_f32_g15(uint16_t(vb.x >> 16)), fmaf(p0, bf16_para_f32_g15(uint16_t(va.x >> 16)), o1 * re));
            o2 = fmaf(p1, bf16_para_f32_g15(uint16_t(vb.y)),       fmaf(p0, bf16_para_f32_g15(uint16_t(va.y)),       o2 * re));
            o3 = fmaf(p1, bf16_para_f32_g15(uint16_t(vb.y >> 16)), fmaf(p0, bf16_para_f32_g15(uint16_t(va.y >> 16)), o3 * re));
        }
        if (i < qtd_blk) {
            const uint2 ka = lds_k[i][lane];
            const uint2 va = lds_v[i][lane];
            float dot = fmaf(q0, bf16_para_f32_g15(uint16_t(ka.x)),
                        fmaf(q1, bf16_para_f32_g15(uint16_t(ka.x >> 16)),
                        fmaf(q2, bf16_para_f32_g15(uint16_t(ka.y)),
                             q3 * bf16_para_f32_g15(uint16_t(ka.y >> 16)))));
            dot = somar_onda32_g15(dot) * ESC;
            const float mn = fmaxf(m_max, dot);
            const float re = (m_max == -INFINITY) ? 0.0f : ((m_max == mn) ? 1.0f : expf(m_max - mn));
            const float p = expf(dot - mn);
            l_sum = fmaf(l_sum, re, p);
            m_max = mn;
            o0 = fmaf(p, bf16_para_f32_g15(uint16_t(va.x)),       o0 * re);
            o1 = fmaf(p, bf16_para_f32_g15(uint16_t(va.x >> 16)), o1 * re);
            o2 = fmaf(p, bf16_para_f32_g15(uint16_t(va.y)),       o2 * re);
            o3 = fmaf(p, bf16_para_f32_g15(uint16_t(va.y >> 16)), o3 * re);
        }
        barreira_lds_g15();
    }

    // 2) Bloco paralelo T <= 16 (is_causal = false: carga cooperativa 1x em LDS + redução sequencial 0 ULP)
    for (uint32_t s = onda; s < largura_t; s += 4u) {
        const uint64_t off_k = uint64_t(s) * uint64_t(passo_k) + uint64_t(h_kv) * 128ull + c4;
        const uint64_t off_v = uint64_t(s) * uint64_t(passo_v) + uint64_t(h_kv) * 128ull + c4;
        lds_k[s][lane] = *reinterpret_cast<const uint2*>(k_bloco + off_k);
        lds_v[s][lane] = *reinterpret_cast<const uint2*>(v_bloco + off_v);
    }
    barreira_lds_g15();

    for (uint32_t s = 0u; s < largura_t; ++s) {
        const uint2 kb = lds_k[s][lane];
        const uint2 vb = lds_v[s][lane];
        float dot = fmaf(q0, bf16_para_f32_g15(uint16_t(kb.x)),
                    fmaf(q1, bf16_para_f32_g15(uint16_t(kb.x >> 16)),
                    fmaf(q2, bf16_para_f32_g15(uint16_t(kb.y)),
                         q3 * bf16_para_f32_g15(uint16_t(kb.y >> 16)))));
        dot = somar_onda32_g15(dot) * ESC;
        const float mn = fmaxf(m_max, dot);
        const float re = (m_max == -INFINITY) ? 0.0f : ((m_max == mn) ? 1.0f : expf(m_max - mn));
        const float p = expf(dot - mn);
        l_sum = fmaf(l_sum, re, p);
        m_max = mn;
        o0 = fmaf(p, bf16_para_f32_g15(uint16_t(vb.x)),       o0 * re);
        o1 = fmaf(p, bf16_para_f32_g15(uint16_t(vb.x >> 16)), o1 * re);
        o2 = fmaf(p, bf16_para_f32_g15(uint16_t(vb.y)),       o2 * re);
        o3 = fmaf(p, bf16_para_f32_g15(uint16_t(vb.y >> 16)), o3 * re);
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint16_t* dst = attn_out + (uint64_t(t) * 32ull + h_q) * 128ull + c4;
    const uint2 out_pk = make_uint2(
        empacotar_bf16x2_g15(f32_para_bf16_g15(o0 * inv_l), f32_para_bf16_g15(o1 * inv_l)),
        empacotar_bf16x2_g15(f32_para_bf16_g15(o2 * inv_l), f32_para_bf16_g15(o3 * inv_l)));
    *reinterpret_cast<uint2*>(dst) = out_pk;
}

/**
 * Especialização `0` LDS e `0` barreiras da atenção GQA `32:8` do `DFlash2DraftModel` para janelas curtas
 * (`pos_ctx_valido - pos_ctx_base <= 512`, onde o anel SWA reside integralmente em `L2`/MALL), lançando `32 × largura_t`
 * (`512` CTAs de `1` onda `wave32`) com a exata mesma ordem de redução em pares (`0 ULP` bit a bit) de `df2_g15_atencao_swa_bloco_t16`.
 *
 * @param q_bloco `[largura_t, passo_q]` BF16 início das colunas `Q` normalizadas com RoPE
 * @param k_bloco `[largura_t, passo_k]` BF16 início das colunas `K` normalizadas com RoPE
 * @param v_bloco `[largura_t, passo_v]` BF16 início das colunas `V` do bloco paralelo
 * @param k_anel `[ANEL_SWA, 8, 128]` BF16 anel SWA-2048 de chaves comprometidas
 * @param v_anel `[ANEL_SWA, 8, 128]` BF16 anel SWA-2048 de valores comprometidos
 * @param attn_out `[largura_t, 4096]` BF16 saída contígua da atenção para `o_proj`
 * @param pos_ctx_base limite inferior válido no anel SWA-2048
 * @param pos_ctx_valido limite superior exclusivo válido no anel SWA-2048
 * @param pos_bloco posição absoluta da âncora `t = 0`
 * @param largura_t largura `T` (`1..16`) do bloco paralelo
 * @param passo_q stride BF16 entre linhas de `q_bloco`
 * @param passo_k stride BF16 entre linhas de `k_bloco`
 * @param passo_v stride BF16 entre linhas de `v_bloco`
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(32, largura_t)`, Block: `(32)` (`0` LDS, `0` barreiras, `0 ULP` e `0 B/lane` spill nas 3 ISAs).
 */
__global__ __launch_bounds__(32, 8)
inline void df2_g15_atencao_swa_curto_bloco_t16(
    const uint16_t* __restrict__ q_bloco,
    const uint16_t* __restrict__ k_bloco,
    const uint16_t* __restrict__ v_bloco,
    const uint16_t* __restrict__ k_anel,
    const uint16_t* __restrict__ v_anel,
    uint16_t* __restrict__ attn_out,
    uint32_t pos_ctx_base,
    uint32_t pos_ctx_valido,
    uint32_t pos_bloco,
    uint32_t largura_t,
    uint32_t passo_q = 4096u,
    uint32_t passo_k = 1024u,
    uint32_t passo_v = 1024u
) {
    const uint32_t h_q = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (h_q >= 32u || t >= largura_t) return;

    const uint32_t h_kv = h_q >> 2;
    const uint32_t lane = threadIdx.x;
    const uint32_t c4 = lane * 4u;

    const uint16_t* qv = q_bloco + uint64_t(t) * uint64_t(passo_q) + uint64_t(h_q) * 128ull + c4;
    const uint2 q_pk = *reinterpret_cast<const uint2*>(qv);
    const float q0 = bf16_para_f32_g15(uint16_t(q_pk.x));
    const float q1 = bf16_para_f32_g15(uint16_t(q_pk.x >> 16));
    const float q2 = bf16_para_f32_g15(uint16_t(q_pk.y));
    const float q3 = bf16_para_f32_g15(uint16_t(q_pk.y >> 16));
    constexpr float ESC = dimensoes_glimmer15::ESCALA_ATENCAO;
    constexpr uint32_t MASC_ANEL = uint32_t(dimensoes_glimmer15::ANEL_SWA) - 1u;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const uint32_t pos_q = pos_bloco + t;
    const uint32_t swa_piso = (pos_q >= uint32_t(dimensoes_glimmer15::JANELA_SWA))
        ? (pos_q + 1u - uint32_t(dimensoes_glimmer15::JANELA_SWA))
        : 0u;
    const uint32_t ctx_ini = (pos_ctx_base > swa_piso) ? pos_ctx_base : swa_piso;

    uint32_t pk = ctx_ini;
    for (; pk + 1u < pos_ctx_valido; pk += 2u) {
        const uint64_t off0 = (uint64_t(pk & MASC_ANEL) * 8ull + h_kv) * 128ull + c4;
        const uint64_t off1 = (uint64_t((pk + 1u) & MASC_ANEL) * 8ull + h_kv) * 128ull + c4;
        const uint2 ka = *reinterpret_cast<const uint2*>(k_anel + off0);
        const uint2 kb = *reinterpret_cast<const uint2*>(k_anel + off1);
        const uint2 va = *reinterpret_cast<const uint2*>(v_anel + off0);
        const uint2 vb = *reinterpret_cast<const uint2*>(v_anel + off1);

        float d0 = fmaf(q0, bf16_para_f32_g15(uint16_t(ka.x)),
                   fmaf(q1, bf16_para_f32_g15(uint16_t(ka.x >> 16)),
                   fmaf(q2, bf16_para_f32_g15(uint16_t(ka.y)),
                        q3 * bf16_para_f32_g15(uint16_t(ka.y >> 16)))));
        float d1 = fmaf(q0, bf16_para_f32_g15(uint16_t(kb.x)),
                   fmaf(q1, bf16_para_f32_g15(uint16_t(kb.x >> 16)),
                   fmaf(q2, bf16_para_f32_g15(uint16_t(kb.y)),
                        q3 * bf16_para_f32_g15(uint16_t(kb.y >> 16)))));
        d0 = somar_onda32_g15(d0) * ESC;
        d1 = somar_onda32_g15(d1) * ESC;

        const float m_par = fmaxf(d0, d1);
        const float mn = fmaxf(m_max, m_par);
        const float re = (m_max == -INFINITY) ? 0.0f : ((m_max == mn) ? 1.0f : expf(m_max - mn));
        const float p0 = expf(d0 - mn);
        const float p1 = expf(d1 - mn);
        l_sum = fmaf(l_sum, re, p0 + p1);
        m_max = mn;

        o0 = fmaf(p1, bf16_para_f32_g15(uint16_t(vb.x)),       fmaf(p0, bf16_para_f32_g15(uint16_t(va.x)),       o0 * re));
        o1 = fmaf(p1, bf16_para_f32_g15(uint16_t(vb.x >> 16)), fmaf(p0, bf16_para_f32_g15(uint16_t(va.x >> 16)), o1 * re));
        o2 = fmaf(p1, bf16_para_f32_g15(uint16_t(vb.y)),       fmaf(p0, bf16_para_f32_g15(uint16_t(va.y)),       o2 * re));
        o3 = fmaf(p1, bf16_para_f32_g15(uint16_t(vb.y >> 16)), fmaf(p0, bf16_para_f32_g15(uint16_t(va.y >> 16)), o3 * re));
    }
    if (pk < pos_ctx_valido) {
        const uint64_t off = (uint64_t(pk & MASC_ANEL) * 8ull + h_kv) * 128ull + c4;
        const uint2 ka = *reinterpret_cast<const uint2*>(k_anel + off);
        const uint2 va = *reinterpret_cast<const uint2*>(v_anel + off);
        float dot = fmaf(q0, bf16_para_f32_g15(uint16_t(ka.x)),
                    fmaf(q1, bf16_para_f32_g15(uint16_t(ka.x >> 16)),
                    fmaf(q2, bf16_para_f32_g15(uint16_t(ka.y)),
                         q3 * bf16_para_f32_g15(uint16_t(ka.y >> 16)))));
        dot = somar_onda32_g15(dot) * ESC;
        const float mn = fmaxf(m_max, dot);
        const float re = (m_max == -INFINITY) ? 0.0f : ((m_max == mn) ? 1.0f : expf(m_max - mn));
        const float p = expf(dot - mn);
        l_sum = fmaf(l_sum, re, p);
        m_max = mn;
        o0 = fmaf(p, bf16_para_f32_g15(uint16_t(va.x)),       o0 * re);
        o1 = fmaf(p, bf16_para_f32_g15(uint16_t(va.x >> 16)), o1 * re);
        o2 = fmaf(p, bf16_para_f32_g15(uint16_t(va.y)),       o2 * re);
        o3 = fmaf(p, bf16_para_f32_g15(uint16_t(va.y >> 16)), o3 * re);
    }

    for (uint32_t s = 0u; s < largura_t; ++s) {
        const uint64_t off_k = uint64_t(s) * uint64_t(passo_k) + uint64_t(h_kv) * 128ull + c4;
        const uint64_t off_v = uint64_t(s) * uint64_t(passo_v) + uint64_t(h_kv) * 128ull + c4;
        const uint2 kb = *reinterpret_cast<const uint2*>(k_bloco + off_k);
        const uint2 vb = *reinterpret_cast<const uint2*>(v_bloco + off_v);
        float dot = fmaf(q0, bf16_para_f32_g15(uint16_t(kb.x)),
                    fmaf(q1, bf16_para_f32_g15(uint16_t(kb.x >> 16)),
                    fmaf(q2, bf16_para_f32_g15(uint16_t(kb.y)),
                         q3 * bf16_para_f32_g15(uint16_t(kb.y >> 16)))));
        dot = somar_onda32_g15(dot) * ESC;
        const float mn = fmaxf(m_max, dot);
        const float re = (m_max == -INFINITY) ? 0.0f : ((m_max == mn) ? 1.0f : expf(m_max - mn));
        const float p = expf(dot - mn);
        l_sum = fmaf(l_sum, re, p);
        m_max = mn;
        o0 = fmaf(p, bf16_para_f32_g15(uint16_t(vb.x)),       o0 * re);
        o1 = fmaf(p, bf16_para_f32_g15(uint16_t(vb.x >> 16)), o1 * re);
        o2 = fmaf(p, bf16_para_f32_g15(uint16_t(vb.y)),       o2 * re);
        o3 = fmaf(p, bf16_para_f32_g15(uint16_t(vb.y >> 16)), o3 * re);
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint16_t* dst = attn_out + (uint64_t(t) * 32ull + h_q) * 128ull + c4;
    const uint2 out_pk = make_uint2(
        empacotar_bf16x2_g15(f32_para_bf16_g15(o0 * inv_l), f32_para_bf16_g15(o1 * inv_l)),
        empacotar_bf16x2_g15(f32_para_bf16_g15(o2 * inv_l), f32_para_bf16_g15(o3 * inv_l)));
    *reinterpret_cast<uint2*>(dst) = out_pk;
}

/**
 * Despacha a atenção SWA-2048 cooperativa em LDS (`df2_g15_atencao_swa_bloco_t16`, `TILE_SWA = 16`, `LDS = 8 KiB` ->
 * `8` CTAs/WGP = `160` slots simultâneos >= `128` CTAs em `1` única onda de hardware com compartilhamento `GQA 4:1` e
 * `-75%` leituras VMEM), mantendo paridade `0 ULP` bit a bit em qualquer comprimento de janela.
 *
 * @param q_bloco `[largura_t, passo_q]` BF16 consultas `Q`
 * @param k_bloco `[largura_t, passo_k]` BF16 chaves `K` do bloco
 * @param v_bloco `[largura_t, passo_v]` BF16 valores `V` do bloco
 * @param k_anel `[ANEL_SWA, 8, 128]` BF16 anel SWA de chaves
 * @param v_anel `[ANEL_SWA, 8, 128]` BF16 anel SWA de valores
 * @param attn_out `[largura_t, 4096]` BF16 saída
 * @param pos_ctx_base limite inferior válido no anel SWA
 * @param pos_ctx_valido limite superior exclusivo válido no anel SWA
 * @param pos_bloco posição absoluta da âncora `t = 0`
 * @param largura_t largura `T` (`1..16`)
 * @param passo_q stride BF16 de `q_bloco`
 * @param passo_k stride BF16 de `k_bloco`
 * @param passo_v stride BF16 de `v_bloco`
 * @param stream stream HIP de execução
 * @return void
 * @llmdoc Como `TILE_SWA = 16` é par e `>= largura_t`, todos os pares `(pk, pk + 1)` visitados são idênticos (`0 ULP`).
 */
inline void lancar_df2_atencao_swa_bloco_t16_g15(
    const uint16_t* q_bloco,
    const uint16_t* k_bloco,
    const uint16_t* v_bloco,
    const uint16_t* k_anel,
    const uint16_t* v_anel,
    uint16_t* attn_out,
    uint32_t pos_ctx_base,
    uint32_t pos_ctx_valido,
    uint32_t pos_bloco,
    uint32_t largura_t,
    uint32_t passo_q,
    uint32_t passo_k,
    uint32_t passo_v,
    hipStream_t stream
) {
    hipLaunchKernelGGL(df2_g15_atencao_swa_bloco_t16, dim3(8u, largura_t), dim3(128u), 0u, stream,
                       q_bloco, k_bloco, v_bloco, k_anel, v_anel, attn_out,
                       pos_ctx_base, pos_ctx_valido, pos_bloco, largura_t, passo_q, passo_k, passo_v);
}

inline constexpr uint32_t DF2_FATIAS_TOPK = 32u;
inline constexpr uint32_t DF2_TAM_FATIA_TOPK = G15_VOCAB / DF2_FATIAS_TOPK;  ///< 6314 exato (32 * 6314 = 202048)
static_assert(DF2_FATIAS_TOPK * DF2_TAM_FATIA_TOPK == G15_VOCAB,
              "G15_VOCAB (202048) must divide evenly into 32 slices of 6314 elements");

/**
 * Grava apenas o token âncora `d_ids_out[0] = ancora_id` quando `gamma == 0`.
 *
 * @param ancora_id ID do token âncora comprometido
 * @param d_ids_out buffer de saída `[1]` na GPU
 * @return void
 * @llmdoc Grid: `(1)`, Block: `(32)` (`0 B/lane` spill).
 */
__global__ __launch_bounds__(32, 8)
inline void df2_g15_gravar_ancora_t16(
    int32_t ancora_id,
    int32_t* __restrict__ d_ids_out
) {
    if (threadIdx.x == 0u) {
        d_ids_out[0] = ancora_id;
    }
}

/**
 * Estágio 1 paralelo da seleção `Top-16` do `DFlash2`: cada CTA `(f, j)` carrega uma fatia disjunta de `6.314`
 * estimativas `cotas_2b[j, f * 6314 .. (f + 1) * 6314)` uma única vez da DRAM diretamente para registradores (`25`
 * valores por thread, eliminando `25.256 B` de `lds_fatia` e `49,1M` leituras de LDS) e extrai os `16` maiores pares
 * `(val, id)` exatos (`100% δ = 0` bit a bit, desempate pelo menor `id`).
 *
 * @param cotas_2b `[gamma, 202048]` FP32 estimativas de 2 bits das posições `0 .. gamma - 1`
 * @param vals_parciais `[gamma, 32, 16]` FP32 saída temporária na linha livre `15` de `d_cotas_2b_`
 * @param ids_parciais `[gamma, 32, 16]` `int32_t` IDs correspondentes na linha livre `15` de `d_cotas_2b_`
 * @param gamma quantidade de tokens propostos (`1 .. 15`)
 * @return void
 * @llmdoc Grid: `(32, gamma)`, Block: `(256)` (`480` CTAs em `gamma = 15`, `LDS = 68 B`, ocupação máxima de `16`
 *   ondas/SIMD e `0 B/lane` spill em `gfx1150`, `gfx1151` e `gfx1152`).
 */
__global__ __launch_bounds__(256, 4)
inline void df2_g15_extrair_top16_fatias(
    const float* __restrict__ cotas_2b,
    float* __restrict__ vals_parciais,
    int32_t* __restrict__ ids_parciais,
    uint32_t gamma
) {
    const uint32_t f = blockIdx.x;
    const uint32_t j = blockIdx.y;
    if (f >= DF2_FATIAS_TOPK || j >= gamma) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;
    const uint32_t base_v = f * DF2_TAM_FATIA_TOPK;
    const float* cotas_j = cotas_2b + uint64_t(j) * G15_VOCAB + base_v;

    constexpr uint32_t ITENS_POR_THREAD = (DF2_TAM_FATIA_TOPK + 255u) / 256u;  // 25
    float reg_v[ITENS_POR_THREAD];
    #pragma unroll
    for (uint32_t s = 0u; s < ITENS_POR_THREAD; ++s) {
        const uint32_t idx = tid + s * 256u;
        reg_v[s] = (idx < DF2_TAM_FATIA_TOPK) ? cotas_j[idx] : __builtin_nanf("");
    }

    __shared__ float lds_red_v[8];
    __shared__ uint32_t lds_red_idx[8];
    __shared__ uint32_t lds_venc_idx;

    const uint32_t base_out = (j * DF2_FATIAS_TOPK + f) * 16u;

    for (uint32_t k = 0u; k < 16u; ++k) {
        float bv = -INFINITY;
        uint32_t bidx = DF2_TAM_FATIA_TOPK;
        #pragma unroll
        for (uint32_t s = 0u; s < ITENS_POR_THREAD; ++s) {
            const uint32_t idx = tid + s * 256u;
            if (idx < DF2_TAM_FATIA_TOPK) {
                const float est = reg_v[s];
                if (est > bv || (est == bv && idx < bidx)) {
                    bv = est;
                    bidx = idx;
                }
            }
        }

        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const uint32_t oidx = __shfl_xor(bidx, off, 32);
            if (oidx < DF2_TAM_FATIA_TOPK && (ov > bv || (ov == bv && oidx < bidx))) {
                bv = ov;
                bidx = oidx;
            }
        }
        if (lane == 0u) {
            lds_red_v[onda] = bv;
            lds_red_idx[onda] = bidx;
        }
        __syncthreads();

        if (onda == 0u) {
            float wv = (lane < 8u) ? lds_red_v[lane] : -INFINITY;
            uint32_t widx = (lane < 8u) ? lds_red_idx[lane] : DF2_TAM_FATIA_TOPK;
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                const float ov = __shfl_xor(wv, off, 32);
                const uint32_t oidx = __shfl_xor(widx, off, 32);
                if (oidx < DF2_TAM_FATIA_TOPK && (ov > wv || (ov == wv && oidx < widx))) {
                    wv = ov;
                    widx = oidx;
                }
            }
            if (lane == 0u) {
                const uint32_t venc_idx = (widx < DF2_TAM_FATIA_TOPK) ? widx : 0u;
                vals_parciais[base_out + k] = wv;
                ids_parciais[base_out + k] = static_cast<int32_t>(base_v + venc_idx);
                lds_venc_idx = venc_idx;
            }
        }
        __syncthreads();

        const uint32_t venc = lds_venc_idx;
        #pragma unroll
        for (uint32_t s = 0u; s < ITENS_POR_THREAD; ++s) {
            if ((tid + s * 256u) == venc) {
                reg_v[s] = __builtin_nanf("");
            }
        }
    }
}

/**
 * Estágio 2 da seleção `DFlash2`: reduz os `32 × 16 = 512` candidatos pré-filtrados por posição `j ∈ [0, gamma)` na
 * LDS (`2` candidatos/thread) para os `Top-16` globais exatos (`100% δ = 0` bit a bit), refina-os com o produto interno
 * linear bruto exato da `lm_head` residente (`z_raw`, `output_multiplier = 1.0` e sem softcapping conforme o
 * `config.json` do `Muse-Glimmer-1.5-30B-assistant`) e executa a caminhada sequencial do `CandidateSelector` (`rank = 256`).
 *
 * @param vals_parciais `[gamma, 512]` FP32 valores Top-16 por fatia
 * @param ids_parciais `[gamma, 512]` `int32_t` IDs Top-16 por fatia
 * @param lm_bf16 `uint16_t[202048, 6656]` quando residente em BF16 (`nullptr` quando quantizada)
 * @param lm_mat descritor da `lm_head` residente quantizada
 * @param h_norm_bloco `[T, 6656]` BF16 estados normalizados do bloco DFlash2
 * @param sel_h_bloco `[T, 256]` BF16 projeção do seletor
 * @param pred_codebook `[202048, 256]` BF16 codebook predecessor
 * @param succ_codebook `[202048, 256]` BF16 codebook sucessor
 * @param ancora_id ID do token âncora na posição `0`
 * @param gamma quantidade de tokens propostos (`1 .. 15`)
 * @param bloco_tokens_out `[gamma + 1]` `int32_t` saída `[ancora_id, prop_1 .. prop_gamma]`
 * @return void
 * @llmdoc Grid: `(1)`, Block: `(256)` (`8` ondas `wave32`, `0 B/lane` spill em `gfx1150`, `gfx1151` e `gfx1152`).
 */
__global__ __launch_bounds__(256, 2)
inline void df2_g15_seletor_caminhada_reduzido_t16(
    const float* __restrict__ vals_parciais,
    const int32_t* __restrict__ ids_parciais,
    const uint16_t* __restrict__ lm_bf16,
    MatrizDensaGlimmer15GPU lm_mat,
    const uint16_t* __restrict__ h_norm_bloco,
    const uint16_t* __restrict__ sel_h_bloco,
    const uint16_t* __restrict__ pred_codebook,
    const uint16_t* __restrict__ succ_codebook,
    int32_t ancora_id,
    uint32_t gamma,
    int32_t* __restrict__ bloco_tokens_out
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    if (tid == 0u) bloco_tokens_out[0] = ancora_id;
    if (gamma == 0u) return;

    p6b_g15::VisaoInt8Fixo6bPatch vis_6b;
    bitpack_int8_lossless::VisaoBitpackInt8 vis_bp;
    mxfp4_delta_e8m0::VisaoDeltaE8M0 vis_delta;
    if (lm_bf16 == nullptr) abrir_visoes_matriz_g15(lm_mat, vis_6b, vis_bp, vis_delta);

    __shared__ float lds_cand512_v[512];
    __shared__ int32_t lds_cand512_id[512];
    __shared__ int32_t lds_top_ids[16];
    __shared__ float lds_top_logits[16];
    __shared__ float lds_red_v[8];
    __shared__ int32_t lds_red_id[8];
    __shared__ uint32_t lds_red_idx[8];
    __shared__ int32_t lds_prev_tok;

    if (tid == 0u) lds_prev_tok = ancora_id;
    __syncthreads();

    for (uint32_t j = 0u; j < gamma; ++j) {
        const uint32_t base_j = j * 512u;
        lds_cand512_v[tid]         = vals_parciais[base_j + tid];
        lds_cand512_id[tid]        = ids_parciais[base_j + tid];
        lds_cand512_v[tid + 256u]  = vals_parciais[base_j + tid + 256u];
        lds_cand512_id[tid + 256u] = ids_parciais[base_j + tid + 256u];
        __syncthreads();

        // 1) Extrai os Top-16 globais exatos a partir dos 512 candidatos pré-filtrados na LDS (2 por thread)
        for (uint32_t k = 0u; k < 16u; ++k) {
            float bv = -INFINITY;
            int32_t bid = INT32_MAX;
            uint32_t bidx = 512u;

            const float v0 = lds_cand512_v[tid];
            const int32_t id0 = lds_cand512_id[tid];
            if (!isnan(v0)) {
                bv = v0;
                bid = id0;
                bidx = tid;
            }
            const float v1 = lds_cand512_v[tid + 256u];
            const int32_t id1 = lds_cand512_id[tid + 256u];
            if (!isnan(v1) && (bidx == 512u || v1 > bv || (v1 == bv && id1 < bid))) {
                bv = v1;
                bid = id1;
                bidx = tid + 256u;
            }

            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const float ov = __shfl_xor(bv, off, 32);
                const int32_t oid = __shfl_xor(bid, off, 32);
                const uint32_t oidx = __shfl_xor(bidx, off, 32);
                if (oidx < 512u && (bidx == 512u || ov > bv || (ov == bv && oid < bid))) {
                    bv = ov;
                    bid = oid;
                    bidx = oidx;
                }
            }
            if (lane == 0u) {
                lds_red_v[onda] = bv;
                lds_red_id[onda] = bid;
                lds_red_idx[onda] = bidx;
            }
            __syncthreads();

            if (onda == 0u) {
                float wv = (lane < 8u) ? lds_red_v[lane] : -INFINITY;
                int32_t wid = (lane < 8u) ? lds_red_id[lane] : INT32_MAX;
                uint32_t widx = (lane < 8u) ? lds_red_idx[lane] : 512u;
                #pragma unroll
                for (int off = 4; off >= 1; off >>= 1) {
                    const float ov = __shfl_xor(wv, off, 32);
                    const int32_t oid = __shfl_xor(wid, off, 32);
                    const uint32_t oidx = __shfl_xor(widx, off, 32);
                    if (oidx < 512u && (widx == 512u || ov > wv || (ov == wv && oid < wid))) {
                        wv = ov;
                        wid = oid;
                        widx = oidx;
                    }
                }
                if (lane == 0u) {
                    const uint32_t venc_idx = (widx < 512u) ? widx : 0u;
                    lds_top_ids[k] = (widx < 512u) ? wid : 0;
                    lds_cand512_v[venc_idx] = __builtin_nanf("");
                }
            }
            __syncthreads();
        }

        // 2) Refina os 16 candidatos com o produto interno linear bruto EXATO da lm_head (z_raw, sem softcap no DFlash2 1.5) + CandidateSelector rank=256
        const uint16_t* x_tok = h_norm_bloco + uint64_t(j) * G15_OCULTO;
        const uint16_t* h_sel = sel_h_bloco + uint64_t(j) * uint64_t(dimensoes_glimmer15::DF2_SELETOR_RANK);
        const uint16_t* pred_vec = pred_codebook + uint64_t(uint32_t(lds_prev_tok)) * 256ull;

        for (uint32_t c_base = 0u; c_base < 16u; c_base += 8u) {
            const uint32_t c_idx = c_base + onda;
            const int32_t cand_id = lds_top_ids[c_idx];
            const float z_raw = dot_linha_exata_cabeca_onda32_g15(
                lm_bf16, lm_mat, vis_6b, vis_bp, vis_delta, x_tok, uint32_t(cand_id), lane);

            const uint16_t* succ_vec = succ_codebook + uint64_t(uint32_t(cand_id)) * 256ull;
            float dot_sel = 0.0f;
            #pragma unroll
            for (uint32_t r = 0u; r < 8u; ++r) {
                const uint32_t col_r = lane * 8u + r;
                const float hs = bf16_para_f32_g15(h_sel[col_r]);
                const float pr = bf16_para_f32_g15(pred_vec[col_r]);
                const float sc = bf16_para_f32_g15(succ_vec[col_r]);
                dot_sel = fmaf(hs * pr, sc, dot_sel);
            }
            dot_sel = somar_onda32_g15(dot_sel);
            if (lane == 0u) {
                lds_top_logits[c_idx] = z_raw + dot_sel;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            float melhor_sc = -INFINITY;
            int32_t escolhido = lds_top_ids[0];
            for (uint32_t k = 0u; k < 16u; ++k) {
                const float sc = lds_top_logits[k];
                const int32_t id = lds_top_ids[k];
                if (sc > melhor_sc || (sc == melhor_sc && id < escolhido)) {
                    melhor_sc = sc;
                    escolhido = id;
                }
            }
            lds_prev_tok = escolhido;
            bloco_tokens_out[j + 1u] = escolhido;
        }
        __syncthreads();
    }
}

/**
 * Lança em 2 estágios o seletor paralelo `Top-16` + caminhada `CandidateSelector` (`DFlash2 T <= 16`) reutilizando a
 * linha livre `15` de `d_cotas_2b` (`808 KiB` livres quando `gamma <= 15`) sem nenhuma alocação extra de memória.
 *
 * @param d_cotas_2b `[16, 202048]` FP32 estimativas de 2 bits nas linhas `0 .. gamma - 1` e scratch na linha `15`
 * @param d_meta_cabeca metadados por linha do plano de 2 bits da `lm_head`
 * @param d_norma_rem normas residuais por posição
 * @param lm_bf16 `lm_head` em BF16 (`nullptr` quando quantizada)
 * @param lm_mat descritor da `lm_head` residente quantizada
 * @param d_norm `[T, 6656]` BF16 estados normalizados finais do bloco DFlash2
 * @param d_df2_sel_h `[T, 256]` BF16 projeção oculta do `CandidateSelector`
 * @param pred_codebook `[202048, 256]` BF16 codebook predecessor
 * @param succ_codebook `[202048, 256]` BF16 codebook sucessor
 * @param ancora_id ID do token âncora na posição `0`
 * @param gamma quantidade de tokens propostos (`0 .. 15`)
 * @param d_ids_out `[gamma + 1]` `int32_t` buffer de saída `[ancora_id, prop_1 .. prop_gamma]`
 * @param stream stream HIP de execução
 * @return void
 * @throws std::invalid_argument se `gamma > 15`
 * @throws std::runtime_error se qualquer lançamento de kernel HIP falhar
 * @llmdoc Elimina `48,5M` leituras globais seriais de 1 CTA distribuindo a varredura de `cotas_2b` em `32 × gamma`
 *   CTAs em LDS com `100% δ = 0` bit a bit.
 */
inline void lancar_seletor_caminhada_t16_g15(
    float* d_cotas_2b,
    const MetaLinhaCabecaG15* d_meta_cabeca,
    const float* d_norma_rem,
    const uint16_t* lm_bf16,
    const MatrizDensaGlimmer15GPU& lm_mat,
    const uint16_t* d_norm,
    const uint16_t* d_df2_sel_h,
    const uint16_t* pred_codebook,
    const uint16_t* succ_codebook,
    int32_t ancora_id,
    uint32_t gamma,
    int32_t* d_ids_out,
    hipStream_t stream
) {
    (void)d_meta_cabeca;
    (void)d_norma_rem;
    if (gamma > uint32_t(dimensoes_glimmer15::DF2_GAMMA)) {
        throw std::invalid_argument("DFlash2 gamma exceeds maximum DF2_GAMMA (15)");
    }
    if (gamma == 0u) {
        df2_g15_gravar_ancora_t16<<<dim3(1u), dim3(32u), 0, stream>>>(ancora_id, d_ids_out);
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            throw std::runtime_error(
                std::string("HIP kernel launch failed (df2_g15_gravar_ancora_t16): ") + hipGetErrorString(err));
        }
        return;
    }

    float* vals_parciais = d_cotas_2b + 15ull * G15_VOCAB;
    int32_t* ids_parciais = reinterpret_cast<int32_t*>(d_cotas_2b + 15ull * G15_VOCAB + 8192u);

    df2_g15_extrair_top16_fatias<<<dim3(DF2_FATIAS_TOPK, gamma), dim3(256u), 0, stream>>>(
        d_cotas_2b, vals_parciais, ids_parciais, gamma);
    {
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            throw std::runtime_error(
                std::string("HIP kernel launch failed (df2_g15_extrair_top16_fatias): ") + hipGetErrorString(err));
        }
    }

    df2_g15_seletor_caminhada_reduzido_t16<<<dim3(1u), dim3(256u), 0, stream>>>(
        vals_parciais,
        ids_parciais,
        lm_bf16,
        lm_mat,
        d_norm,
        d_df2_sel_h,
        pred_codebook,
        succ_codebook,
        ancora_id,
        gamma,
        d_ids_out);
    {
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            throw std::runtime_error(
                std::string("HIP kernel launch failed (df2_g15_seletor_caminhada_reduzido_t16): ") +
                hipGetErrorString(err));
        }
    }
}

/**
 * Estágio 2 direto pós-WMMA do `DFlash2`: reduz os `80 × 16 = 1.280` candidatos `z_raw` já **100% exatos (`0 ULP`)**
 * produzidos por `glimmer15_cabeca_top16_wmma_fq4_int8a_df2` (`5` candidatos por thread em LDS de `10 KiB`) para os
 * `Top-16` globais de cada posição `j ∈ [0, gamma)` — sem reler `lm_head` em `dot_linha_exata_cabeca_onda32_g15`! — e
 * executa a caminhada sequencial do `CandidateSelector` (`rank = 256`).
 *
 * @param vals_parciais_exatos `[gamma, 1280]` FP32 `Top-16` logits `z_raw` exatos por CTA (`80 × 16`)
 * @param ids_parciais_exatos `[gamma, 1280]` `int32_t` IDs de vocabulário correspondentes
 * @param sel_h_bloco `[gamma, 256]` BF16 projeção oculta do `CandidateSelector`
 * @param pred_codebook `[202048, 256]` BF16 codebook predecessor
 * @param succ_codebook `[202048, 256]` BF16 codebook sucessor
 * @param ancora_id ID do token âncora na posição `0`
 * @param gamma quantidade de tokens propostos (`1 .. 15`)
 * @param bloco_tokens_out `[gamma + 1]` `int32_t` saída `[ancora_id, prop_1 .. prop_gamma]`
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(1)`, Block: `(256)` (`LDS = 10.440 B <= 16 KiB`, `0 B/lane` spill em `gfx1150`, `gfx1151` e `gfx1152`).
 */
__global__ __launch_bounds__(256, 4)
inline void df2_g15_seletor_caminhada_wmma_exato_t16(
    const float* __restrict__ vals_parciais_exatos,
    const int32_t* __restrict__ ids_parciais_exatos,
    const uint16_t* __restrict__ sel_h_bloco,
    const uint16_t* __restrict__ pred_codebook,
    const uint16_t* __restrict__ succ_codebook,
    int32_t ancora_id,
    uint32_t gamma,
    int32_t* __restrict__ bloco_tokens_out
) {
    constexpr uint32_t N_CAND = BLOCOS_CABECA_TOP16_WMMA_DF2_G15 * 16u;  // 1280 = 5 * 256
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    if (tid == 0u) bloco_tokens_out[0] = ancora_id;
    if (gamma == 0u) return;

    __shared__ float lds_cand_v[N_CAND];
    __shared__ int32_t lds_cand_id[N_CAND];
    __shared__ int32_t lds_top_ids[16];
    __shared__ float lds_top_z_raw[16];
    __shared__ float lds_top_scores[16];
    __shared__ float lds_red_v[8];
    __shared__ int32_t lds_red_id[8];
    __shared__ uint32_t lds_red_idx[8];
    __shared__ uint32_t lds_nfin;
    __shared__ int32_t lds_prev_tok;

    if (tid == 0u) lds_prev_tok = ancora_id;
    __syncthreads();

    for (uint32_t j = 0u; j < gamma; ++j) {
        if (tid == 0u) lds_nfin = 0u;
        __syncthreads();

        const uint32_t base_j = j * N_CAND;
        uint32_t viu_nan = 0u;
        #pragma unroll
        for (uint32_t s = 0u; s < 5u; ++s) {
            const uint32_t idx = tid + s * 256u;
            const float v = vals_parciais_exatos[base_j + idx];
            const int32_t id = ids_parciais_exatos[base_j + idx];
            if (isnan(v)) viu_nan = 1u;
            lds_cand_v[idx] = v;
            lds_cand_id[idx] = id;
        }
        if (viu_nan != 0u) atomicOr(&lds_nfin, 1u);
        __syncthreads();

        if (lds_nfin != 0u) {
            if (tid == 0u) {
                for (uint32_t r = j; r < gamma; ++r) {
                    bloco_tokens_out[r + 1u] = -1;
                }
            }
            return;
        }

        // 1) Extrai os Top-16 globais exatos (0 ULP) dentre os 1.280 candidatos pré-filtrados
        for (uint32_t k = 0u; k < 16u; ++k) {
            float bv = -INFINITY;
            int32_t bid = -1;
            uint32_t bidx = N_CAND;
            #pragma unroll
            for (uint32_t s = 0u; s < 5u; ++s) {
                const uint32_t idx = tid + s * 256u;
                const int32_t cid = lds_cand_id[idx];
                const float cv = lds_cand_v[idx];
                if (melhor_par_top16_cabeca_g15(cv, cid, bv, bid)) {
                    bv = cv;
                    bid = cid;
                    bidx = idx;
                }
            }

            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const float ov = __shfl_xor(bv, off, 32);
                const int32_t oid = __shfl_xor(bid, off, 32);
                const uint32_t oidx = __shfl_xor(bidx, off, 32);
                if (oidx < N_CAND && melhor_par_top16_cabeca_g15(ov, oid, bv, bid)) {
                    bv = ov;
                    bid = oid;
                    bidx = oidx;
                }
            }
            if (lane == 0u) {
                lds_red_v[onda] = bv;
                lds_red_id[onda] = bid;
                lds_red_idx[onda] = bidx;
            }
            __syncthreads();

            if (onda == 0u) {
                float wv = (lane < 8u) ? lds_red_v[lane] : -INFINITY;
                int32_t wid = (lane < 8u) ? lds_red_id[lane] : -1;
                uint32_t widx = (lane < 8u) ? lds_red_idx[lane] : N_CAND;
                #pragma unroll
                for (int off = 4; off >= 1; off >>= 1) {
                    const float ov = __shfl_xor(wv, off, 32);
                    const int32_t oid = __shfl_xor(wid, off, 32);
                    const uint32_t oidx = __shfl_xor(widx, off, 32);
                    if (oidx < N_CAND && melhor_par_top16_cabeca_g15(ov, oid, wv, wid)) {
                        wv = ov;
                        wid = oid;
                        widx = oidx;
                    }
                }
                if (lane == 0u) {
                    const bool valido = (widx < N_CAND && wid >= 0);
                    lds_top_ids[k] = valido ? wid : 0;
                    lds_top_z_raw[k] = valido ? wv : -INFINITY;
                    if (widx < N_CAND) {
                        lds_cand_id[widx] = -2;
                    }
                }
            }
            __syncthreads();
        }

        // 2) Soma diretamente z_raw exato (já computado pelo WMMA!) + dot_sel do CandidateSelector (rank = 256)
        const uint16_t* h_sel = sel_h_bloco + uint64_t(j) * uint64_t(dimensoes_glimmer15::DF2_SELETOR_RANK);
        const uint16_t* pred_vec = pred_codebook + uint64_t(uint32_t(lds_prev_tok)) * 256ull;

        #pragma unroll
        for (uint32_t c_base = 0u; c_base < 16u; c_base += 8u) {
            const uint32_t c_idx = c_base + onda;
            const int32_t cand_id = lds_top_ids[c_idx];
            const uint16_t* succ_vec = succ_codebook + uint64_t(uint32_t(cand_id)) * 256ull;
            float dot_sel = 0.0f;
            #pragma unroll
            for (uint32_t r = 0u; r < 8u; ++r) {
                const uint32_t col_r = lane * 8u + r;
                const float hs = bf16_para_f32_g15(h_sel[col_r]);
                const float pr = bf16_para_f32_g15(pred_vec[col_r]);
                const float sc = bf16_para_f32_g15(succ_vec[col_r]);
                dot_sel = fmaf(hs * pr, sc, dot_sel);
            }
            dot_sel = somar_onda32_g15(dot_sel);
            if (lane == 0u) {
                lds_top_scores[c_idx] = lds_top_z_raw[c_idx] + dot_sel;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            float melhor_sc = -INFINITY;
            int32_t escolhido = lds_top_ids[0];
            for (uint32_t k = 0u; k < 16u; ++k) {
                const float sc = lds_top_scores[k];
                const int32_t id = lds_top_ids[k];
                if (sc > melhor_sc || (sc == melhor_sc && id < escolhido)) {
                    melhor_sc = sc;
                    escolhido = id;
                }
            }
            lds_prev_tok = escolhido;
            bloco_tokens_out[j + 1u] = escolhido;
        }
        __syncthreads();
    }
}

/**
 * Despacha em `~4,1 ms` a seleção `Top-16` WMMA QAT `FractionalQ4G256` (`0 ULP` `z_raw`) + caminhada `CandidateSelector`
 * (`DFlash2 T <= 16`) reutilizando `160 KiB` iniciais de `d_scratch_cotas` (`d_cotas_2b_` de `12,93 MiB`) sem alocação.
 *
 * @param d_scratch_cotas buffer temporário device `>= 160 KiB` (`d_cotas_2b_`)
 * @param lm_mat descritor residente da `lm_head` em `FormatoMatrizGlimmer15::FractionalQ4G256`
 * @param d_norm `[gamma, 6656]` BF16 estados normalizados finais das propostas `1..gamma` do `DFlash2`
 * @param d_df2_sel_h `[gamma, 256]` BF16 projeção oculta do `CandidateSelector`
 * @param pred_codebook `[202048, 256]` BF16 codebook predecessor
 * @param succ_codebook `[202048, 256]` BF16 codebook sucessor
 * @param ancora_id ID do token âncora na posição `0`
 * @param gamma quantidade de tokens propostos (`0 .. 15`)
 * @param d_ids_out `[gamma + 1]` `int32_t` saída `[ancora_id, prop_1 .. prop_gamma]`
 * @param stream stream HIP de execução
 * @return void
 * @throws std::invalid_argument se `gamma > 15`
 * @throws std::runtime_error se qualquer lançamento HIP falhar
 * @llmdoc Elimina `18,81 ms` da triagem `2-bit` em `gamma = 15` e entrega `Top-16` `100%` exatos sem falsos positivos.
 */
inline void lancar_seletor_caminhada_wmma_fq4_t16_g15(
    float* d_scratch_cotas,
    const MatrizDensaGlimmer15GPU& lm_mat,
    const uint16_t* d_norm,
    const uint16_t* d_df2_sel_h,
    const uint16_t* pred_codebook,
    const uint16_t* succ_codebook,
    int32_t ancora_id,
    uint32_t gamma,
    int32_t* d_ids_out,
    hipStream_t stream
) {
    if (gamma > uint32_t(dimensoes_glimmer15::DF2_GAMMA)) {
        throw std::invalid_argument("DFlash2 gamma exceeds maximum DF2_GAMMA (15)");
    }
    if (gamma == 0u) {
        df2_g15_gravar_ancora_t16<<<dim3(1u), dim3(32u), 0, stream>>>(ancora_id, d_ids_out);
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            throw std::runtime_error(
                std::string("HIP kernel launch failed (df2_g15_gravar_ancora_t16): ") + hipGetErrorString(err));
        }
        return;
    }

    constexpr uint32_t ELEM_PARCIAIS_MAX = 16u * BLOCOS_CABECA_TOP16_WMMA_DF2_G15 * 16u;  // 20.480
    float* vals_parciais = d_scratch_cotas;
    int32_t* ids_parciais = reinterpret_cast<int32_t*>(d_scratch_cotas + ELEM_PARCIAIS_MAX);

    lancar_cabeca_top16_wmma_df2_g15(lm_mat, d_norm, gamma, vals_parciais, ids_parciais, stream);
    df2_g15_seletor_caminhada_wmma_exato_t16<<<dim3(1u), dim3(256u), 0, stream>>>(
        vals_parciais, ids_parciais, d_df2_sel_h, pred_codebook, succ_codebook, ancora_id, gamma, d_ids_out);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        throw std::runtime_error(
            std::string("HIP kernel launch failed (df2_g15_seletor_caminhada_wmma_exato_t16): ") +
            hipGetErrorString(err));
    }
}

/** Capacidade máxima de vagas simultâneas num lote unificado do `DFlash2` (`B <= 4`). */
inline constexpr uint32_t MAX_VAGAS_DF2_LOTE_G15 = 4u;

/**
 * Descritor C-POD leve passado por valor aos kernels multi-vaga do drafter `DFlash2` (`B = 1..4`, `M_df2 <= 64`),
 * isolando convoluções causais de 2 taps, `RoPE`, janela `SWA-2048` e caminhada `CandidateSelector` por vaga.
 *
 * @llmdoc `m_offset[0 .. n_vagas_df2]` mapeia as linhas concatenadas `[0 .. M_df2)` (`T_b` por vaga);
 *   `gamma_offset[0 .. n_vagas_df2]` mapeia as propostas compactadas `[0 .. G_df2)` (`T_b - 1` por vaga, omitindo âncoras);
 *   `ids_out_offset[0 .. n_vagas_df2 - 1]` indica onde gravar `[ancora_b, prop_{b,1}..prop_{b,T_b-1}]` no buffer global do verify.
 */
struct MapaLoteDFlash2G15 {
    uint32_t n_vagas_df2 = 0u;
    uint32_t m_offset[MAX_VAGAS_DF2_LOTE_G15 + 1u] = {};
    uint32_t gamma_offset[MAX_VAGAS_DF2_LOTE_G15 + 1u] = {};
    uint32_t ids_out_offset[MAX_VAGAS_DF2_LOTE_G15] = {};
    uint32_t pos_bloco[MAX_VAGAS_DF2_LOTE_G15] = {};
    uint32_t pos_ctx_base[MAX_VAGAS_DF2_LOTE_G15] = {};
    uint32_t pos_ctx_valido[MAX_VAGAS_DF2_LOTE_G15] = {};
    int32_t ancora_id[MAX_VAGAS_DF2_LOTE_G15] = {};
};

/** Ponteiros dos anéis `SWA-2048` (`K` e `V`) de uma camada `c` do `DFlash2` para as vagas ativas do lote. */
struct AneisCamadaLoteDFlash2G15 {
    uint16_t* k_anel[MAX_VAGAS_DF2_LOTE_G15] = {};
    uint16_t* v_anel[MAX_VAGAS_DF2_LOTE_G15] = {};
};

/** Descritor C-POD por valor para compactação e injeção em lote único dos taps `[1, 13, 25, 37, 49]` aceitos pós-verify. */
struct MapaInjecaoTapsLoteDFlash2G15 {
    uint32_t n_vagas_taps = 0u;
    uint32_t acc_offset[MAX_VAGAS_DF2_LOTE_G15 + 1u] = {};
    uint32_t src_offset[MAX_VAGAS_DF2_LOTE_G15] = {};
    uint32_t pos_ini[MAX_VAGAS_DF2_LOTE_G15] = {};
};

/**
 * Monta na GPU o vetor concatenado `[ancora_0, MASK×(T_0-1), ancora_1, MASK×(T_1-1), ...]` (`M_df2 <= 64`) sem H2D.
 *
 * @param ids_df2_out `[M_df2]` `int32_t` buffer device concatenado de entrada do `DFlash2`
 * @param mapa descritor leve por valor do lote `DFlash2`
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(1)`, Block: `(64)` (`0 B/lane` scratch e `0` spill nas 3 ISAs).
 */
__global__ __launch_bounds__(64, 8)
inline void df2_g15_preencher_ids_mascara_lote(
    int32_t* __restrict__ ids_df2_out,
    MapaLoteDFlash2G15 mapa
) {
    const uint32_t r = threadIdx.x;
    const uint32_t m_total = (mapa.n_vagas_df2 <= MAX_VAGAS_DF2_LOTE_G15) ? mapa.m_offset[mapa.n_vagas_df2] : 0u;
    if (r >= m_total) return;

    uint32_t m_ini = mapa.m_offset[0];
    int32_t ancora = mapa.ancora_id[0];
    #pragma unroll
    for (uint32_t k = 1u; k < MAX_VAGAS_DF2_LOTE_G15; ++k) {
        if (k < mapa.n_vagas_df2 && r >= mapa.m_offset[k]) {
            m_ini = mapa.m_offset[k];
            ancora = mapa.ancora_id[k];
        }
    }
    ids_df2_out[r] = (r == m_ini) ? ancora : dimensoes_glimmer15::DF2_MASK_TOKEN_ID;
}

/**
 * Convolução dinâmica causal agrupada de 2 taps multi-vaga (`M_df2 <= 64`), isolando `r_local = r - m_offset[b] > 0`
 * para que a âncora `r == m_offset[b]` da vaga `b` nunca leia o último token da vaga `b - 1` (`0 ULP` idêntico a `B = 1`).
 *
 * @param x_in `[M_df2, 6656]` BF16 entrada concatenada
 * @param base_kernel `[2, 2, 6656]` BF16 pesos base da convolução
 * @param coef_din `[M_df2, 1664]` BF16 coeficientes dinâmicos concatenados
 * @param y_out `[M_df2, 6656]` BF16 saída quando `somar_ao_residual == false`
 * @param residual_inout `[M_df2, 6656]` BF16 acumulador residual quando `somar_ao_residual == true`
 * @param mapa descritor leve por valor do lote `DFlash2`
 * @param estagio `0` (pré-projeção) ou `1` (pós-projeção)
 * @param somar_ao_residual verdadeiro para somar ao residual
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(26, M_df2)`, Block: `(256)` (`0 B/lane` scratch e `0` spill nas 3 ISAs).
 */
__global__ __launch_bounds__(256, 4)
inline void df2_g15_conv_agrupada_2taps_lote(
    const uint16_t* __restrict__ x_in,
    const uint16_t* __restrict__ base_kernel,
    const uint16_t* __restrict__ coef_din,
    uint16_t* __restrict__ y_out,
    uint16_t* __restrict__ residual_inout,
    MapaLoteDFlash2G15 mapa,
    uint32_t estagio,
    bool somar_ao_residual
) {
    constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);
    constexpr uint32_t GRUPOS = uint32_t(dimensoes_glimmer15::DF2_CONV_GRUPOS);
    constexpr uint32_t PROJ_N = uint32_t(dimensoes_glimmer15::DF2_CONV_PROJ_N);
    const uint32_t col = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t m_total = (mapa.n_vagas_df2 <= MAX_VAGAS_DF2_LOTE_G15) ? mapa.m_offset[mapa.n_vagas_df2] : 0u;
    if (col >= H || r >= m_total) return;

    uint32_t m_ini = mapa.m_offset[0];
    #pragma unroll
    for (uint32_t k = 1u; k < MAX_VAGAS_DF2_LOTE_G15; ++k) {
        if (k < mapa.n_vagas_df2 && r >= mapa.m_offset[k]) {
            m_ini = mapa.m_offset[k];
        }
    }
    const uint32_t r_local = r - m_ini;

    const uint32_t g = col >> 4;
    const uint16_t* b0 = base_kernel + (uint64_t(estagio) * 2ull + 0ull) * H;
    const uint16_t* b1 = base_kernel + (uint64_t(estagio) * 2ull + 1ull) * H;
    const uint32_t off_est = estagio * (2u * GRUPOS);

    const float d0 = bf16_para_f32_g15(coef_din[uint64_t(r) * PROJ_N + off_est + g]);
    float val = (bf16_para_f32_g15(b0[col]) + d0) * bf16_para_f32_g15(x_in[uint64_t(r) * H + col]);
    if (r_local > 0u) {
        const float d1 = bf16_para_f32_g15(coef_din[uint64_t(r) * PROJ_N + off_est + GRUPOS + g]);
        val = fmaf(bf16_para_f32_g15(b1[col]) + d1, bf16_para_f32_g15(x_in[uint64_t(r - 1u) * H + col]), val);
    }

    if (somar_ao_residual) {
        const uint64_t idx = uint64_t(r) * H + col;
        residual_inout[idx] = f32_para_bf16_g15(bf16_para_f32_g15(residual_inout[idx]) + val);
    } else {
        y_out[uint64_t(r) * H + col] = f32_para_bf16_g15(val);
    }
}

/**
 * Fusão multi-vaga (`M_df2 <= 64`) de `conv_pos` (`estagio = 1`, `r_local > 0` isolado por vaga) + `MuseGlimmerRMSNorm`
 * seguinte, compactando automaticamente as `G_df2 = sum(T_b - 1)` propostas em `norm_out[0 .. G_df2 - 1]` quando
 * `apenas_propostas == true` (omitindo a âncora `r_local == 0` de cada vaga).
 *
 * @param x_in `[M_df2, 6656]` BF16 saída de `o_proj` ou `down_proj`
 * @param base_kernel `[2, 2, 6656]` BF16 pesos base da convolução
 * @param coef_din `[M_df2, 1664]` BF16 coeficientes dinâmicos
 * @param residual_inout `[M_df2, 6656]` BF16 acumulador residual atualizado in-place
 * @param peso_norm `[6656]` BF16 peso da `RMSNorm` seguinte
 * @param norm_out `[M_df2, 6656]` (ou `[G_df2, 6656]` quando `apenas_propostas == true`) BF16 saída normalizada
 * @param mapa descritor leve por valor do lote `DFlash2`
 * @param eps constante `epsilon` da `RMSNorm` (`1e-5f`)
 * @param apenas_propostas verdadeiro no epílogo da camada 4 (`norm_final`)
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(M_df2)`, Block: `(256)` (`13.344 B <= 16 KiB` LDS, `0 ULP` e `0 B/lane` scratch/spill nas 3 ISAs).
 */
__global__ __launch_bounds__(256, 4)
inline void df2_g15_conv_pos_rmsnorm_lote(
    const uint16_t* __restrict__ x_in,
    const uint16_t* __restrict__ base_kernel,
    const uint16_t* __restrict__ coef_din,
    uint16_t* __restrict__ residual_inout,
    const uint16_t* __restrict__ peso_norm,
    uint16_t* __restrict__ norm_out,
    MapaLoteDFlash2G15 mapa,
    float eps,
    bool apenas_propostas = false
) {
    const uint32_t r = blockIdx.x;
    const uint32_t m_total = (mapa.n_vagas_df2 <= MAX_VAGAS_DF2_LOTE_G15) ? mapa.m_offset[mapa.n_vagas_df2] : 0u;
    if (r >= m_total) return;

    uint32_t m_ini = mapa.m_offset[0];
    uint32_t g_ini = mapa.gamma_offset[0];
    #pragma unroll
    for (uint32_t k = 1u; k < MAX_VAGAS_DF2_LOTE_G15; ++k) {
        if (k < mapa.n_vagas_df2 && r >= mapa.m_offset[k]) {
            m_ini = mapa.m_offset[k];
            g_ini = mapa.gamma_offset[k];
        }
    }
    const uint32_t r_local = r - m_ini;

    constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);
    constexpr uint32_t GRUPOS = uint32_t(dimensoes_glimmer15::DF2_CONV_GRUPOS);
    constexpr uint32_t PROJ_N = uint32_t(dimensoes_glimmer15::DF2_CONV_PROJ_N);
    constexpr uint32_t OFF_EST1 = 2u * GRUPOS;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    const uint16_t* b0 = base_kernel + 2ull * H;
    const uint16_t* b1 = base_kernel + 3ull * H;
    const uint16_t* x_cur = x_in + uint64_t(r) * H;
    const uint16_t* x_ant = (r_local > 0u) ? (x_in + uint64_t(r - 1u) * H) : nullptr;
    const uint16_t* coef_r = coef_din + uint64_t(r) * PROJ_N + OFF_EST1;
    uint16_t* res_r = residual_inout + uint64_t(r) * H;

    __shared__ alignas(16) uint16_t lds_res[H];
    __shared__ float lds_s2[8];

    float s2 = 0.0f;
    for (uint32_t col = tid; col < H; col += 256u) {
        const uint32_t g = col >> 4;
        const float d0 = bf16_para_f32_g15(coef_r[g]);
        float val = (bf16_para_f32_g15(b0[col]) + d0) * bf16_para_f32_g15(x_cur[col]);
        if (r_local > 0u) {
            const float d1 = bf16_para_f32_g15(coef_r[GRUPOS + g]);
            val = fmaf(bf16_para_f32_g15(b1[col]) + d1, bf16_para_f32_g15(x_ant[col]), val);
        }
        const uint16_t soma = f32_para_bf16_g15(bf16_para_f32_g15(res_r[col]) + val);
        res_r[col] = soma;
        lds_res[col] = soma;
        const float rx = bf16_para_f32_g15(soma);
        s2 = fmaf(rx, rx, s2);
    }

    if (apenas_propostas && r_local == 0u) return;

    s2 = somar_onda32_g15(s2);
    if (lane == 0u) lds_s2[onda] = s2;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds_s2[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) lds_s2[0] = rsqrtf(tot / float(H) + eps);
    }
    __syncthreads();

    const float inv = lds_s2[0];
    const uint32_t r_dst = apenas_propostas ? (g_ini + r_local - 1u) : r;
    uint16_t* dst = norm_out + uint64_t(r_dst) * H;
    for (uint32_t col = tid; col < H; col += 256u) {
        const float w = (peso_norm != nullptr) ? bf16_para_f32_g15(peso_norm[col]) : 1.0f;
        dst[col] = f32_para_bf16_g15(bf16_para_f32_g15(lds_res[col]) * inv * w);
    }
}

/**
 * Normaliza e aplica `RoPE` (`theta = 500.000`) em `Q_bloco [M_df2, 32, 128]` e `K_bloco [M_df2, 8, 128]` usando a
 * posição absoluta `pos_bloco[b] + (r - m_offset[b])` de cada vaga `b`.
 *
 * @param q_bloco `[M_df2, passo_q]` BF16 início das colunas `Q`
 * @param k_bloco `[M_df2, passo_k]` BF16 início das colunas `K`
 * @param q_norm_w `[128]` BF16 peso de `q_norm`
 * @param k_norm_w `[128]` BF16 peso de `k_norm`
 * @param mapa descritor leve por valor do lote `DFlash2`
 * @param passo_q stride BF16 entre linhas de `q_bloco` (`6144`)
 * @param passo_k stride BF16 entre linhas de `k_bloco` (`6144`)
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(40, M_df2)`, Block: `(64)` (`0 ULP` e `0 B/lane` scratch/spill nas 3 ISAs).
 */
__global__ __launch_bounds__(64, 8)
inline void df2_g15_norm_rope_bloco_lote(
    uint16_t* __restrict__ q_bloco,
    uint16_t* __restrict__ k_bloco,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    MapaLoteDFlash2G15 mapa,
    uint32_t passo_q = 6144u,
    uint32_t passo_k = 6144u
) {
    const uint32_t item = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t m_total = (mapa.n_vagas_df2 <= MAX_VAGAS_DF2_LOTE_G15) ? mapa.m_offset[mapa.n_vagas_df2] : 0u;
    if (item >= 40u || r >= m_total) return;

    uint32_t m_ini = mapa.m_offset[0];
    uint32_t p_bloco = mapa.pos_bloco[0];
    #pragma unroll
    for (uint32_t k = 1u; k < MAX_VAGAS_DF2_LOTE_G15; ++k) {
        if (k < mapa.n_vagas_df2 && r >= mapa.m_offset[k]) {
            m_ini = mapa.m_offset[k];
            p_bloco = mapa.pos_bloco[k];
        }
    }
    const uint32_t pos_abs = p_bloco + (r - m_ini);

    const bool eh_q = (item < 32u);
    const uint32_t h = eh_q ? item : (item - 32u);
    uint16_t* vec = eh_q ? (q_bloco + uint64_t(r) * uint64_t(passo_q) + uint64_t(h) * 128ull)
                         : (k_bloco + uint64_t(r) * uint64_t(passo_k) + uint64_t(h) * 128ull);
    const uint16_t* nw = eh_q ? q_norm_w : k_norm_w;

    const float x0 = bf16_para_f32_g15(vec[tid]);
    const float x1 = bf16_para_f32_g15(vec[tid + 64u]);
    float s2 = somar_onda32_g15(fmaf(x0, x0, x1 * x1));
    __shared__ float lds[2];
    if ((tid & 31u) == 0u) lds[tid >> 5] = s2;
    __syncthreads();
    const float inv = rsqrtf((lds[0] + lds[1]) * (1.0f / 128.0f) + dimensoes_glimmer15::DF2_RMS_EPS);

    const float y0 = x0 * inv * bf16_para_f32_g15(nw[tid]);
    const float y1 = x1 * inv * bf16_para_f32_g15(nw[tid + 64u]);
    constexpr float LOG2_ROPE_THETA_DF2 = 18.931568569324174f;
    const float inv_freq = exp2f(-float(2u * tid) * (LOG2_ROPE_THETA_DF2 * (1.0f / 128.0f)));
    const float ang = float(pos_abs) * inv_freq;
    float s = 0.0f;
    float c = 0.0f;
    __sincosf(ang, &s, &c);
    vec[tid]       = f32_para_bf16_g15(fmaf(y0, c, -y1 * s));
    vec[tid + 64u] = f32_para_bf16_g15(fmaf(y1, c,  y0 * s));
}

/**
 * Atenção GQA `32:8` (`4:1`) multi-vaga (`M_df2 <= 64`) do `DFlash2DraftModel`: cada linha `r` atende exclusivamente ao
 * anel `SWA-2048` `[pos_ctx_base[b] .. pos_ctx_valido[b])` da sua vaga `b` e às linhas `[m_offset[b] .. m_offset[b+1])`
 * do bloco paralelo da sua vaga `b` (`is_causal = false` intra-vaga, zero vazamento entre vagas e `0 ULP` exato).
 *
 * @param q_bloco `[M_df2, passo_q]` BF16 início das colunas `Q`
 * @param k_bloco `[M_df2, passo_k]` BF16 início das colunas `K`
 * @param v_bloco `[M_df2, passo_v]` BF16 início das colunas `V`
 * @param aneis ponteiros `(k_anel[b], v_anel[b])` desta camada para as vagas do lote
 * @param attn_out `[M_df2, 4096]` BF16 saída contígua da atenção para `o_proj`
 * @param mapa descritor leve por valor do lote `DFlash2`
 * @param passo_q stride BF16 de `q_bloco` (`6144`)
 * @param passo_k stride BF16 de `k_bloco` (`6144`)
 * @param passo_v stride BF16 de `v_bloco` (`6144`)
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(8, M_df2)`, Block: `(128)` (`8 KiB` LDS -> `8` CTAs/WGP = `160` CTAs simultâneos, `0 ULP` e `0` spill).
 */
__global__ __launch_bounds__(128, 8)
inline void df2_g15_atencao_swa_bloco_lote(
    const uint16_t* __restrict__ q_bloco,
    const uint16_t* __restrict__ k_bloco,
    const uint16_t* __restrict__ v_bloco,
    AneisCamadaLoteDFlash2G15 aneis,
    uint16_t* __restrict__ attn_out,
    MapaLoteDFlash2G15 mapa,
    uint32_t passo_q = 6144u,
    uint32_t passo_k = 6144u,
    uint32_t passo_v = 6144u
) {
    const uint32_t h_kv = blockIdx.x;
    const uint32_t r_tok = blockIdx.y;
    const uint32_t m_total = (mapa.n_vagas_df2 <= MAX_VAGAS_DF2_LOTE_G15) ? mapa.m_offset[mapa.n_vagas_df2] : 0u;
    if (h_kv >= 8u || r_tok >= m_total) return;

    uint32_t m_ini = mapa.m_offset[0];
    uint32_t m_fim = mapa.m_offset[1];
    uint32_t p_bloco = mapa.pos_bloco[0];
    uint32_t ctx_base = mapa.pos_ctx_base[0];
    uint32_t ctx_val = mapa.pos_ctx_valido[0];
    const uint16_t* k_anel = aneis.k_anel[0];
    const uint16_t* v_anel = aneis.v_anel[0];

    #pragma unroll
    for (uint32_t k = 1u; k < MAX_VAGAS_DF2_LOTE_G15; ++k) {
        if (k < mapa.n_vagas_df2 && r_tok >= mapa.m_offset[k]) {
            m_ini = mapa.m_offset[k];
            m_fim = mapa.m_offset[k + 1u];
            p_bloco = mapa.pos_bloco[k];
            ctx_base = mapa.pos_ctx_base[k];
            ctx_val = mapa.pos_ctx_valido[k];
            k_anel = aneis.k_anel[k];
            v_anel = aneis.v_anel[k];
        }
    }
    const uint32_t r_local = r_tok - m_ini;
    const uint32_t largura_t = m_fim - m_ini;

    const uint32_t onda = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h_q = h_kv * 4u + onda;
    const uint32_t c4 = lane * 4u;

    const uint16_t* qv = q_bloco + uint64_t(r_tok) * uint64_t(passo_q) + uint64_t(h_q) * 128ull + c4;
    const uint2 q_pk = *reinterpret_cast<const uint2*>(qv);
    const float q0 = bf16_para_f32_g15(uint16_t(q_pk.x));
    const float q1 = bf16_para_f32_g15(uint16_t(q_pk.x >> 16));
    const float q2 = bf16_para_f32_g15(uint16_t(q_pk.y));
    const float q3 = bf16_para_f32_g15(uint16_t(q_pk.y >> 16));
    constexpr float ESC = dimensoes_glimmer15::ESCALA_ATENCAO;
    constexpr uint32_t MASC_ANEL = uint32_t(dimensoes_glimmer15::ANEL_SWA) - 1u;
    constexpr uint32_t TILE_SWA = 16u;

    __shared__ uint2 lds_k[TILE_SWA][32];
    __shared__ uint2 lds_v[TILE_SWA][32];

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const uint32_t pos_q = p_bloco + r_local;
    const uint32_t swa_piso = (pos_q >= uint32_t(dimensoes_glimmer15::JANELA_SWA))
        ? (pos_q + 1u - uint32_t(dimensoes_glimmer15::JANELA_SWA))
        : 0u;
    const uint32_t ctx_ini = (ctx_base > swa_piso) ? ctx_base : swa_piso;

    for (uint32_t blk_base = ctx_ini; blk_base < ctx_val; blk_base += TILE_SWA) {
        const uint32_t qtd_blk = ((ctx_val - blk_base) < TILE_SWA) ? (ctx_val - blk_base) : TILE_SWA;
        for (uint32_t r = onda; r < qtd_blk; r += 4u) {
            const uint32_t pk_r = blk_base + r;
            const uint64_t off = (uint64_t(pk_r & MASC_ANEL) * 8ull + h_kv) * 128ull + c4;
            lds_k[r][lane] = *reinterpret_cast<const uint2*>(k_anel + off);
            lds_v[r][lane] = *reinterpret_cast<const uint2*>(v_anel + off);
        }
        barreira_lds_g15();

        uint32_t i = 0u;
        for (; i + 1u < qtd_blk; i += 2u) {
            const uint2 ka = lds_k[i][lane];
            const uint2 kb = lds_k[i + 1u][lane];
            const uint2 va = lds_v[i][lane];
            const uint2 vb = lds_v[i + 1u][lane];

            float d0 = fmaf(q0, bf16_para_f32_g15(uint16_t(ka.x)),
                       fmaf(q1, bf16_para_f32_g15(uint16_t(ka.x >> 16)),
                       fmaf(q2, bf16_para_f32_g15(uint16_t(ka.y)),
                            q3 * bf16_para_f32_g15(uint16_t(ka.y >> 16)))));
            float d1 = fmaf(q0, bf16_para_f32_g15(uint16_t(kb.x)),
                       fmaf(q1, bf16_para_f32_g15(uint16_t(kb.x >> 16)),
                       fmaf(q2, bf16_para_f32_g15(uint16_t(kb.y)),
                            q3 * bf16_para_f32_g15(uint16_t(kb.y >> 16)))));
            d0 = somar_onda32_g15(d0) * ESC;
            d1 = somar_onda32_g15(d1) * ESC;

            const float m_par = fmaxf(d0, d1);
            const float mn = fmaxf(m_max, m_par);
            const float re = (m_max == -INFINITY) ? 0.0f : ((m_max == mn) ? 1.0f : expf(m_max - mn));
            const float p0 = expf(d0 - mn);
            const float p1 = expf(d1 - mn);
            l_sum = fmaf(l_sum, re, p0 + p1);
            m_max = mn;

            o0 = fmaf(p1, bf16_para_f32_g15(uint16_t(vb.x)),       fmaf(p0, bf16_para_f32_g15(uint16_t(va.x)),       o0 * re));
            o1 = fmaf(p1, bf16_para_f32_g15(uint16_t(vb.x >> 16)), fmaf(p0, bf16_para_f32_g15(uint16_t(va.x >> 16)), o1 * re));
            o2 = fmaf(p1, bf16_para_f32_g15(uint16_t(vb.y)),       fmaf(p0, bf16_para_f32_g15(uint16_t(va.y)),       o2 * re));
            o3 = fmaf(p1, bf16_para_f32_g15(uint16_t(vb.y >> 16)), fmaf(p0, bf16_para_f32_g15(uint16_t(va.y >> 16)), o3 * re));
        }
        if (i < qtd_blk) {
            const uint2 ka = lds_k[i][lane];
            const uint2 va = lds_v[i][lane];
            float dot = fmaf(q0, bf16_para_f32_g15(uint16_t(ka.x)),
                        fmaf(q1, bf16_para_f32_g15(uint16_t(ka.x >> 16)),
                        fmaf(q2, bf16_para_f32_g15(uint16_t(ka.y)),
                             q3 * bf16_para_f32_g15(uint16_t(ka.y >> 16)))));
            dot = somar_onda32_g15(dot) * ESC;
            const float mn = fmaxf(m_max, dot);
            const float re = (m_max == -INFINITY) ? 0.0f : ((m_max == mn) ? 1.0f : expf(m_max - mn));
            const float p = expf(dot - mn);
            l_sum = fmaf(l_sum, re, p);
            m_max = mn;
            o0 = fmaf(p, bf16_para_f32_g15(uint16_t(va.x)),       o0 * re);
            o1 = fmaf(p, bf16_para_f32_g15(uint16_t(va.x >> 16)), o1 * re);
            o2 = fmaf(p, bf16_para_f32_g15(uint16_t(va.y)),       o2 * re);
            o3 = fmaf(p, bf16_para_f32_g15(uint16_t(va.y >> 16)), o3 * re);
        }
        barreira_lds_g15();
    }

    for (uint32_t s = onda; s < largura_t; s += 4u) {
        const uint64_t off_k = uint64_t(m_ini + s) * uint64_t(passo_k) + uint64_t(h_kv) * 128ull + c4;
        const uint64_t off_v = uint64_t(m_ini + s) * uint64_t(passo_v) + uint64_t(h_kv) * 128ull + c4;
        lds_k[s][lane] = *reinterpret_cast<const uint2*>(k_bloco + off_k);
        lds_v[s][lane] = *reinterpret_cast<const uint2*>(v_bloco + off_v);
    }
    barreira_lds_g15();

    for (uint32_t s = 0u; s < largura_t; ++s) {
        const uint2 kb = lds_k[s][lane];
        const uint2 vb = lds_v[s][lane];
        float dot = fmaf(q0, bf16_para_f32_g15(uint16_t(kb.x)),
                    fmaf(q1, bf16_para_f32_g15(uint16_t(kb.x >> 16)),
                    fmaf(q2, bf16_para_f32_g15(uint16_t(kb.y)),
                         q3 * bf16_para_f32_g15(uint16_t(kb.y >> 16)))));
        dot = somar_onda32_g15(dot) * ESC;
        const float mn = fmaxf(m_max, dot);
        const float re = (m_max == -INFINITY) ? 0.0f : ((m_max == mn) ? 1.0f : expf(m_max - mn));
        const float p = expf(dot - mn);
        l_sum = fmaf(l_sum, re, p);
        m_max = mn;
        o0 = fmaf(p, bf16_para_f32_g15(uint16_t(vb.x)),       o0 * re);
        o1 = fmaf(p, bf16_para_f32_g15(uint16_t(vb.x >> 16)), o1 * re);
        o2 = fmaf(p, bf16_para_f32_g15(uint16_t(vb.y)),       o2 * re);
        o3 = fmaf(p, bf16_para_f32_g15(uint16_t(vb.y >> 16)), o3 * re);
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint16_t* dst = attn_out + (uint64_t(r_tok) * 32ull + h_q) * 128ull + c4;
    const uint2 out_pk = make_uint2(
        empacotar_bf16x2_g15(f32_para_bf16_g15(o0 * inv_l), f32_para_bf16_g15(o1 * inv_l)),
        empacotar_bf16x2_g15(f32_para_bf16_g15(o2 * inv_l), f32_para_bf16_g15(o3 * inv_l)));
    *reinterpret_cast<uint2*>(dst) = out_pk;
}

/**
 * Despacha a atenção SWA-2048 multi-vaga (`M_df2 <= 64`) do `DFlash2`.
 *
 * @param q_bloco `[M_df2, passo_q]` BF16 consultas `Q`
 * @param k_bloco `[M_df2, passo_k]` BF16 chaves `K` do bloco
 * @param v_bloco `[M_df2, passo_v]` BF16 valores `V` do bloco
 * @param aneis ponteiros `(k_anel[b], v_anel[b])` da camada `c`
 * @param attn_out `[M_df2, 4096]` BF16 saída
 * @param mapa descritor leve por valor do lote `DFlash2`
 * @param passo_q stride BF16 de `q_bloco`
 * @param passo_k stride BF16 de `k_bloco`
 * @param passo_v stride BF16 de `v_bloco`
 * @param stream stream HIP de execução
 * @return void
 * @llmdoc Mantém paridade `0 ULP` bit a bit com `lancar_df2_atencao_swa_bloco_t16_g15`.
 */
inline void lancar_df2_atencao_swa_bloco_lote_g15(
    const uint16_t* q_bloco,
    const uint16_t* k_bloco,
    const uint16_t* v_bloco,
    const AneisCamadaLoteDFlash2G15& aneis,
    uint16_t* attn_out,
    const MapaLoteDFlash2G15& mapa,
    uint32_t passo_q,
    uint32_t passo_k,
    uint32_t passo_v,
    hipStream_t stream
) {
    if (mapa.n_vagas_df2 == 0u || mapa.n_vagas_df2 > MAX_VAGAS_DF2_LOTE_G15) return;
    const uint32_t m_total = mapa.m_offset[mapa.n_vagas_df2];
    if (m_total == 0u) return;
    hipLaunchKernelGGL(df2_g15_atencao_swa_bloco_lote, dim3(8u, m_total), dim3(128u), 0u, stream,
                       q_bloco, k_bloco, v_bloco, aneis, attn_out, mapa, passo_q, passo_k, passo_v);
}

/**
 * Estágio 2 multi-vaga pós-WMMA do `DFlash2`: lança `1` CTA por vaga ativa (`blockIdx.x = 0 .. n_vagas_df2 - 1`) para
 * executar as caminhadas `CandidateSelector` (`rank = 256`) em paralelo e gravar `[ancora_b, prop_{b,1}..prop_{b,gamma_b}]`
 * diretamente em `d_ids_verify_out + ids_out_offset[b]` para o verify conjunto!
 *
 * @param vals_parciais_exatos `[G_df2, 1280]` FP32 `Top-16` logits `z_raw` exatos por CTA (`80 × 16`)
 * @param ids_parciais_exatos `[G_df2, 1280]` `int32_t` IDs correspondentes
 * @param sel_h_bloco `[G_df2, 256]` BF16 projeção oculta concatenada do `CandidateSelector`
 * @param pred_codebook `[202048, 256]` BF16 codebook predecessor
 * @param succ_codebook `[202048, 256]` BF16 codebook sucessor
 * @param mapa descritor leve por valor do lote `DFlash2`
 * @param d_ids_verify_out buffer global `d_ids_in_` do verify conjunto
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(n_vagas_df2)`, Block: `(256)` (`LDS = 10.440 B <= 16 KiB`, `0 ULP` e `0 B/lane` scratch/spill).
 */
__global__ __launch_bounds__(256, 4)
inline void df2_g15_seletor_caminhada_wmma_exato_lote(
    const float* __restrict__ vals_parciais_exatos,
    const int32_t* __restrict__ ids_parciais_exatos,
    const uint16_t* __restrict__ sel_h_bloco,
    const uint16_t* __restrict__ pred_codebook,
    const uint16_t* __restrict__ succ_codebook,
    MapaLoteDFlash2G15 mapa,
    int32_t* __restrict__ d_ids_verify_out
) {
    const uint32_t b = blockIdx.x;
    if (b >= mapa.n_vagas_df2 || mapa.n_vagas_df2 > MAX_VAGAS_DF2_LOTE_G15) return;

    uint32_t g_ini = mapa.gamma_offset[0];
    uint32_t g_fim = mapa.gamma_offset[1];
    uint32_t out_off = mapa.ids_out_offset[0];
    int32_t ancora = mapa.ancora_id[0];
    #pragma unroll
    for (uint32_t k = 1u; k < MAX_VAGAS_DF2_LOTE_G15; ++k) {
        if (b == k) {
            g_ini = mapa.gamma_offset[k];
            g_fim = mapa.gamma_offset[k + 1u];
            out_off = mapa.ids_out_offset[k];
            ancora = mapa.ancora_id[k];
        }
    }

    constexpr uint32_t N_CAND = BLOCOS_CABECA_TOP16_WMMA_DF2_G15 * 16u;  // 1280 = 5 * 256
    const uint32_t gamma = g_fim - g_ini;
    int32_t* bloco_tokens_out = d_ids_verify_out + out_off;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    if (tid == 0u) bloco_tokens_out[0] = ancora;
    if (gamma == 0u) return;

    __shared__ float lds_cand_v[N_CAND];
    __shared__ int32_t lds_cand_id[N_CAND];
    __shared__ int32_t lds_top_ids[16];
    __shared__ float lds_top_z_raw[16];
    __shared__ float lds_top_scores[16];
    __shared__ float lds_red_v[8];
    __shared__ int32_t lds_red_id[8];
    __shared__ uint32_t lds_red_idx[8];
    __shared__ uint32_t lds_nfin;
    __shared__ int32_t lds_prev_tok;

    if (tid == 0u) lds_prev_tok = ancora;
    __syncthreads();

    for (uint32_t j = 0u; j < gamma; ++j) {
        if (tid == 0u) lds_nfin = 0u;
        __syncthreads();

        const uint32_t base_j = (g_ini + j) * N_CAND;
        uint32_t viu_nan = 0u;
        #pragma unroll
        for (uint32_t s = 0u; s < 5u; ++s) {
            const uint32_t idx = tid + s * 256u;
            const float v = vals_parciais_exatos[base_j + idx];
            const int32_t id = ids_parciais_exatos[base_j + idx];
            if (isnan(v)) viu_nan = 1u;
            lds_cand_v[idx] = v;
            lds_cand_id[idx] = id;
        }
        if (viu_nan != 0u) atomicOr(&lds_nfin, 1u);
        __syncthreads();

        if (lds_nfin != 0u) {
            if (tid == 0u) {
                for (uint32_t r = j; r < gamma; ++r) {
                    bloco_tokens_out[r + 1u] = -1;
                }
            }
            return;
        }

        for (uint32_t k = 0u; k < 16u; ++k) {
            float bv = -INFINITY;
            int32_t bid = -1;
            uint32_t bidx = N_CAND;
            #pragma unroll
            for (uint32_t s = 0u; s < 5u; ++s) {
                const uint32_t idx = tid + s * 256u;
                const int32_t cid = lds_cand_id[idx];
                const float cv = lds_cand_v[idx];
                if (melhor_par_top16_cabeca_g15(cv, cid, bv, bid)) {
                    bv = cv;
                    bid = cid;
                    bidx = idx;
                }
            }

            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const float ov = __shfl_xor(bv, off, 32);
                const int32_t oid = __shfl_xor(bid, off, 32);
                const uint32_t oidx = __shfl_xor(bidx, off, 32);
                if (oidx < N_CAND && melhor_par_top16_cabeca_g15(ov, oid, bv, bid)) {
                    bv = ov;
                    bid = oid;
                    bidx = oidx;
                }
            }
            if (lane == 0u) {
                lds_red_v[onda] = bv;
                lds_red_id[onda] = bid;
                lds_red_idx[onda] = bidx;
            }
            __syncthreads();

            if (onda == 0u) {
                float wv = (lane < 8u) ? lds_red_v[lane] : -INFINITY;
                int32_t wid = (lane < 8u) ? lds_red_id[lane] : -1;
                uint32_t widx = (lane < 8u) ? lds_red_idx[lane] : N_CAND;
                #pragma unroll
                for (int off = 4; off >= 1; off >>= 1) {
                    const float ov = __shfl_xor(wv, off, 32);
                    const int32_t oid = __shfl_xor(wid, off, 32);
                    const uint32_t oidx = __shfl_xor(widx, off, 32);
                    if (oidx < N_CAND && melhor_par_top16_cabeca_g15(ov, oid, wv, wid)) {
                        wv = ov;
                        wid = oid;
                        widx = oidx;
                    }
                }
                if (lane == 0u) {
                    const bool valido = (widx < N_CAND && wid >= 0);
                    lds_top_ids[k] = valido ? wid : 0;
                    lds_top_z_raw[k] = valido ? wv : -INFINITY;
                    if (widx < N_CAND) {
                        lds_cand_id[widx] = -2;
                    }
                }
            }
            __syncthreads();
        }

        const uint16_t* h_sel = sel_h_bloco + uint64_t(g_ini + j) * uint64_t(dimensoes_glimmer15::DF2_SELETOR_RANK);
        const uint16_t* pred_vec = pred_codebook + uint64_t(uint32_t(lds_prev_tok)) * 256ull;

        #pragma unroll
        for (uint32_t c_base = 0u; c_base < 16u; c_base += 8u) {
            const uint32_t c_idx = c_base + onda;
            const int32_t cand_id = lds_top_ids[c_idx];
            const uint16_t* succ_vec = succ_codebook + uint64_t(uint32_t(cand_id)) * 256ull;
            float dot_sel = 0.0f;
            #pragma unroll
            for (uint32_t r = 0u; r < 8u; ++r) {
                const uint32_t col_r = lane * 8u + r;
                const float hs = bf16_para_f32_g15(h_sel[col_r]);
                const float pr = bf16_para_f32_g15(pred_vec[col_r]);
                const float sc = bf16_para_f32_g15(succ_vec[col_r]);
                dot_sel = fmaf(hs * pr, sc, dot_sel);
            }
            dot_sel = somar_onda32_g15(dot_sel);
            if (lane == 0u) {
                lds_top_scores[c_idx] = lds_top_z_raw[c_idx] + dot_sel;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            float melhor_sc = -INFINITY;
            int32_t escolhido = lds_top_ids[0];
            for (uint32_t k = 0u; k < 16u; ++k) {
                const float sc = lds_top_scores[k];
                const int32_t id = lds_top_ids[k];
                if (sc > melhor_sc || (sc == melhor_sc && id < escolhido)) {
                    melhor_sc = sc;
                    escolhido = id;
                }
            }
            lds_prev_tok = escolhido;
            bloco_tokens_out[j + 1u] = escolhido;
        }
        __syncthreads();
    }
}

/**
 * Despacha em lote único (`1,0×` leitura da `lm_head` para `G_df2 <= 60` propostas!) a seleção `Top-16` WMMA QAT +
 * caminhadas paralelas `CandidateSelector` para todas as vagas ativas do `DFlash2`.
 *
 * @param d_scratch_top16 buffer device `>= 64 * 80 * 16 * 8 = 640 KiB` para candidatos `Top-16` parciais
 * @param lm_mat descritor residente da `lm_head` em `FormatoMatrizGlimmer15::FractionalQ4G256`
 * @param d_norm `[G_df2, 6656]` BF16 propostas normalizadas concatenadas
 * @param d_df2_sel_h `[G_df2, 256]` BF16 projeção oculta concatenada do `CandidateSelector`
 * @param pred_codebook `[202048, 256]` BF16 codebook predecessor
 * @param succ_codebook `[202048, 256]` BF16 codebook sucessor
 * @param mapa descritor leve por valor do lote `DFlash2`
 * @param d_ids_verify_out buffer global `d_ids_in_` do verify conjunto
 * @param stream stream HIP de execução
 * @param scratch_qat_int8 buffer device opcional alinhado a `16 B` para pré-quantizar `d_norm` uma única vez
 * @param scratch_qat_bytes capacidade em bytes de `scratch_qat_int8`
 * @return void
 * @throws std::invalid_argument se `G_df2 > 64`
 * @throws std::runtime_error se qualquer lançamento HIP falhar
 * @llmdoc Lê os `693 MiB` da `lm_head` uma única vez para todas as `B <= 4` vagas com `0 ULP`.
 */
inline void lancar_seletor_caminhada_wmma_fq4_lote_g15(
    float* d_scratch_top16,
    const MatrizDensaGlimmer15GPU& lm_mat,
    const uint16_t* d_norm,
    const uint16_t* d_df2_sel_h,
    const uint16_t* pred_codebook,
    const uint16_t* succ_codebook,
    const MapaLoteDFlash2G15& mapa,
    int32_t* d_ids_verify_out,
    hipStream_t stream,
    void* scratch_qat_int8 = nullptr,
    size_t scratch_qat_bytes = 0u
) {
    if (mapa.n_vagas_df2 == 0u || mapa.n_vagas_df2 > MAX_VAGAS_DF2_LOTE_G15) return;
    const uint32_t gamma_total = mapa.gamma_offset[mapa.n_vagas_df2];
    if (gamma_total > 64u) {
        throw std::invalid_argument("DFlash2 batched gamma_total exceeds maximum 64");
    }
    constexpr uint32_t ELEM_PARCIAIS_LOTE_MAX = 64u * BLOCOS_CABECA_TOP16_WMMA_DF2_G15 * 16u;  // 81.920
    float* vals_parciais = d_scratch_top16;
    int32_t* ids_parciais = reinterpret_cast<int32_t*>(d_scratch_top16 + ELEM_PARCIAIS_LOTE_MAX);

    if (gamma_total > 0u) {
        lancar_cabeca_top16_wmma_df2_g15(
            lm_mat, d_norm, gamma_total, vals_parciais, ids_parciais, stream, scratch_qat_int8, scratch_qat_bytes);
    }
    df2_g15_seletor_caminhada_wmma_exato_lote<<<dim3(mapa.n_vagas_df2), dim3(256u), 0, stream>>>(
        vals_parciais, ids_parciais, d_df2_sel_h, pred_codebook, succ_codebook, mapa, d_ids_verify_out);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        throw std::runtime_error(
            std::string("HIP kernel launch failed (df2_g15_seletor_caminhada_wmma_exato_lote): ") +
            hipGetErrorString(err));
    }
}

/**
 * Estágio 2 multi-vaga do fallback de triagem `2-bit` do `DFlash2` para checkpoints não-QAT (`BF16`/`MXFP4`), executando
 * `1` CTA por vaga ativa em paralelo e gravando em `d_ids_verify_out + ids_out_offset[b]`.
 *
 * @param vals_parciais `[G_df2, 512]` FP32 valores Top-16 por fatia
 * @param ids_parciais `[G_df2, 512]` `int32_t` IDs Top-16 por fatia
 * @param lm_bf16 `uint16_t[202048, 6656]` quando residente em BF16 (`nullptr` quando quantizada)
 * @param lm_mat descritor da `lm_head` residente quantizada
 * @param h_norm_bloco `[G_df2, 6656]` BF16 estados normalizados concatenados
 * @param sel_h_bloco `[G_df2, 256]` BF16 projeção concatenada do seletor
 * @param pred_codebook `[202048, 256]` BF16 codebook predecessor
 * @param succ_codebook `[202048, 256]` BF16 codebook sucessor
 * @param mapa descritor leve por valor do lote `DFlash2`
 * @param d_ids_verify_out buffer global `d_ids_in_` do verify conjunto
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(n_vagas_df2)`, Block: `(256)` (`0 B/lane` scratch e `0` spill nas 3 ISAs).
 */
__global__ __launch_bounds__(256, 2)
inline void df2_g15_seletor_caminhada_reduzido_lote(
    const float* __restrict__ vals_parciais,
    const int32_t* __restrict__ ids_parciais,
    const uint16_t* __restrict__ lm_bf16,
    MatrizDensaGlimmer15GPU lm_mat,
    const uint16_t* __restrict__ h_norm_bloco,
    const uint16_t* __restrict__ sel_h_bloco,
    const uint16_t* __restrict__ pred_codebook,
    const uint16_t* __restrict__ succ_codebook,
    MapaLoteDFlash2G15 mapa,
    int32_t* __restrict__ d_ids_verify_out
) {
    const uint32_t b = blockIdx.x;
    if (b >= mapa.n_vagas_df2 || mapa.n_vagas_df2 > MAX_VAGAS_DF2_LOTE_G15) return;

    uint32_t g_ini = mapa.gamma_offset[0];
    uint32_t g_fim = mapa.gamma_offset[1];
    uint32_t out_off = mapa.ids_out_offset[0];
    int32_t ancora = mapa.ancora_id[0];
    #pragma unroll
    for (uint32_t k = 1u; k < MAX_VAGAS_DF2_LOTE_G15; ++k) {
        if (b == k) {
            g_ini = mapa.gamma_offset[k];
            g_fim = mapa.gamma_offset[k + 1u];
            out_off = mapa.ids_out_offset[k];
            ancora = mapa.ancora_id[k];
        }
    }

    const uint32_t gamma = g_fim - g_ini;
    int32_t* bloco_tokens_out = d_ids_verify_out + out_off;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    if (tid == 0u) bloco_tokens_out[0] = ancora;
    if (gamma == 0u) return;

    p6b_g15::VisaoInt8Fixo6bPatch vis_6b;
    bitpack_int8_lossless::VisaoBitpackInt8 vis_bp;
    mxfp4_delta_e8m0::VisaoDeltaE8M0 vis_delta;
    if (lm_bf16 == nullptr) abrir_visoes_matriz_g15(lm_mat, vis_6b, vis_bp, vis_delta);

    __shared__ float lds_cand512_v[512];
    __shared__ int32_t lds_cand512_id[512];
    __shared__ int32_t lds_top_ids[16];
    __shared__ float lds_top_logits[16];
    __shared__ float lds_red_v[8];
    __shared__ int32_t lds_red_id[8];
    __shared__ uint32_t lds_red_idx[8];
    __shared__ int32_t lds_prev_tok;

    if (tid == 0u) lds_prev_tok = ancora;
    __syncthreads();

    for (uint32_t j = 0u; j < gamma; ++j) {
        const uint32_t base_j = (g_ini + j) * 512u;
        lds_cand512_v[tid]         = vals_parciais[base_j + tid];
        lds_cand512_id[tid]        = ids_parciais[base_j + tid];
        lds_cand512_v[tid + 256u]  = vals_parciais[base_j + tid + 256u];
        lds_cand512_id[tid + 256u] = ids_parciais[base_j + tid + 256u];
        __syncthreads();

        for (uint32_t k = 0u; k < 16u; ++k) {
            float bv = -INFINITY;
            int32_t bid = INT32_MAX;
            uint32_t bidx = 512u;

            const float v0 = lds_cand512_v[tid];
            const int32_t id0 = lds_cand512_id[tid];
            if (!isnan(v0)) {
                bv = v0;
                bid = id0;
                bidx = tid;
            }
            const float v1 = lds_cand512_v[tid + 256u];
            const int32_t id1 = lds_cand512_id[tid + 256u];
            if (!isnan(v1) && (bidx == 512u || v1 > bv || (v1 == bv && id1 < bid))) {
                bv = v1;
                bid = id1;
                bidx = tid + 256u;
            }

            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const float ov = __shfl_xor(bv, off, 32);
                const int32_t oid = __shfl_xor(bid, off, 32);
                const uint32_t oidx = __shfl_xor(bidx, off, 32);
                if (oidx < 512u && (bidx == 512u || ov > bv || (ov == bv && oid < bid))) {
                    bv = ov;
                    bid = oid;
                    bidx = oidx;
                }
            }
            if (lane == 0u) {
                lds_red_v[onda] = bv;
                lds_red_id[onda] = bid;
                lds_red_idx[onda] = bidx;
            }
            __syncthreads();

            if (onda == 0u) {
                float wv = (lane < 8u) ? lds_red_v[lane] : -INFINITY;
                int32_t wid = (lane < 8u) ? lds_red_id[lane] : INT32_MAX;
                uint32_t widx = (lane < 8u) ? lds_red_idx[lane] : 512u;
                #pragma unroll
                for (int off = 4; off >= 1; off >>= 1) {
                    const float ov = __shfl_xor(wv, off, 32);
                    const int32_t oid = __shfl_xor(wid, off, 32);
                    const uint32_t oidx = __shfl_xor(widx, off, 32);
                    if (oidx < 512u && (widx == 512u || ov > wv || (ov == wv && oid < wid))) {
                        wv = ov;
                        wid = oid;
                        widx = oidx;
                    }
                }
                if (lane == 0u) {
                    const uint32_t venc_idx = (widx < 512u) ? widx : 0u;
                    lds_top_ids[k] = (widx < 512u) ? wid : 0;
                    lds_cand512_v[venc_idx] = __builtin_nanf("");
                }
            }
            __syncthreads();
        }

        const uint16_t* x_tok = h_norm_bloco + uint64_t(g_ini + j) * G15_OCULTO;
        const uint16_t* h_sel = sel_h_bloco + uint64_t(g_ini + j) * uint64_t(dimensoes_glimmer15::DF2_SELETOR_RANK);
        const uint16_t* pred_vec = pred_codebook + uint64_t(uint32_t(lds_prev_tok)) * 256ull;

        for (uint32_t c_base = 0u; c_base < 16u; c_base += 8u) {
            const uint32_t c_idx = c_base + onda;
            const int32_t cand_id = lds_top_ids[c_idx];
            const float z_raw = dot_linha_exata_cabeca_onda32_g15(
                lm_bf16, lm_mat, vis_6b, vis_bp, vis_delta, x_tok, uint32_t(cand_id), lane);

            const uint16_t* succ_vec = succ_codebook + uint64_t(uint32_t(cand_id)) * 256ull;
            float dot_sel = 0.0f;
            #pragma unroll
            for (uint32_t r = 0u; r < 8u; ++r) {
                const uint32_t col_r = lane * 8u + r;
                const float hs = bf16_para_f32_g15(h_sel[col_r]);
                const float pr = bf16_para_f32_g15(pred_vec[col_r]);
                const float sc = bf16_para_f32_g15(succ_vec[col_r]);
                dot_sel = fmaf(hs * pr, sc, dot_sel);
            }
            dot_sel = somar_onda32_g15(dot_sel);
            if (lane == 0u) {
                lds_top_logits[c_idx] = z_raw + dot_sel;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            float melhor_sc = -INFINITY;
            int32_t escolhido = lds_top_ids[0];
            for (uint32_t k = 0u; k < 16u; ++k) {
                const float sc = lds_top_logits[k];
                const int32_t id = lds_top_ids[k];
                if (sc > melhor_sc || (sc == melhor_sc && id < escolhido)) {
                    melhor_sc = sc;
                    escolhido = id;
                }
            }
            lds_prev_tok = escolhido;
            bloco_tokens_out[j + 1u] = escolhido;
        }
        __syncthreads();
    }
}

/**
 * Despacha o fallback de triagem `2-bit` + caminhadas paralelas `CandidateSelector` para checkpoints não-QAT em lote.
 *
 * @param d_cotas_2b `[64, 202048]` FP32 estimativas de 2 bits nas linhas `[0 .. G_df2)`
 * @param d_scratch_top16 buffer device `>= 640 KiB` para candidatos `Top-16` parciais
 * @param lm_bf16 `lm_head` em BF16 (`nullptr` quando quantizada)
 * @param lm_mat descritor da `lm_head` residente quantizada
 * @param d_norm `[G_df2, 6656]` BF16 estados normalizados concatenados
 * @param d_df2_sel_h `[G_df2, 256]` BF16 projeção oculta concatenada do `CandidateSelector`
 * @param pred_codebook `[202048, 256]` BF16 codebook predecessor
 * @param succ_codebook `[202048, 256]` BF16 codebook sucessor
 * @param mapa descritor leve por valor do lote `DFlash2`
 * @param d_ids_verify_out buffer global `d_ids_in_` do verify conjunto
 * @param stream stream HIP de execução
 * @return void
 * @throws std::invalid_argument se `G_df2 > 64`
 * @throws std::runtime_error se qualquer lançamento HIP falhar
 * @llmdoc Preserva compatibilidade multi-vaga com checkpoints `BF16`/`MXFP4`.
 */
inline void lancar_seletor_caminhada_lote_g15(
    const float* d_cotas_2b,
    float* d_scratch_top16,
    const uint16_t* lm_bf16,
    const MatrizDensaGlimmer15GPU& lm_mat,
    const uint16_t* d_norm,
    const uint16_t* d_df2_sel_h,
    const uint16_t* pred_codebook,
    const uint16_t* succ_codebook,
    const MapaLoteDFlash2G15& mapa,
    int32_t* d_ids_verify_out,
    hipStream_t stream
) {
    if (mapa.n_vagas_df2 == 0u || mapa.n_vagas_df2 > MAX_VAGAS_DF2_LOTE_G15) return;
    const uint32_t gamma_total = mapa.gamma_offset[mapa.n_vagas_df2];
    if (gamma_total > 64u) {
        throw std::invalid_argument("DFlash2 batched gamma_total exceeds maximum 64");
    }
    constexpr uint32_t ELEM_PARCIAIS_2B_MAX = 64u * DF2_FATIAS_TOPK * 16u;  // 32.768
    float* vals_parciais = d_scratch_top16;
    int32_t* ids_parciais = reinterpret_cast<int32_t*>(d_scratch_top16 + ELEM_PARCIAIS_2B_MAX);

    if (gamma_total > 0u) {
        df2_g15_extrair_top16_fatias<<<dim3(DF2_FATIAS_TOPK, gamma_total), dim3(256u), 0, stream>>>(
            d_cotas_2b, vals_parciais, ids_parciais, gamma_total);
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            throw std::runtime_error(
                std::string("HIP kernel launch failed (df2_g15_extrair_top16_fatias): ") + hipGetErrorString(err));
        }
    }
    df2_g15_seletor_caminhada_reduzido_lote<<<dim3(mapa.n_vagas_df2), dim3(256u), 0, stream>>>(
        vals_parciais, ids_parciais, lm_bf16, lm_mat, d_norm, d_df2_sel_h,
        pred_codebook, succ_codebook, mapa, d_ids_verify_out);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        throw std::runtime_error(
            std::string("HIP kernel launch failed (df2_g15_seletor_caminhada_reduzido_lote): ") +
            hipGetErrorString(err));
    }
}

/**
 * Compacta em `[N_acc_total, 33280]` BF16 apenas as linhas de taps `[1, 13, 25, 37, 49]` efetivamente aceitas no verify
 * conjunto, permitindo que `P.fc` (`106 MiB`) e as `5` fatias `qkv_proj[4096..6144)` (`97,5 MiB`) rodem **uma única vez**
 * (`1,0×` leitura de pesos!) para todas as vagas do passo.
 *
 * @param taps_passo_in `[M_total, 33280]` BF16 taps brutos capturados durante o verify conjunto
 * @param taps_compacto_out `[N_acc_total, 33280]` BF16 taps aceitos contíguos
 * @param mapa descritor leve por valor mapeando cada linha aceita para sua origem em `taps_passo_in`
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(17, N_acc_total)`, Block: `(256)` (`8` BF16 por `uint4` -> `4.160` `uint4`/linha, `0 B/lane` spill).
 */
__global__ __launch_bounds__(256, 4)
inline void df2_g15_compactar_taps_aceitos_lote(
    const uint16_t* __restrict__ taps_passo_in,
    uint16_t* __restrict__ taps_compacto_out,
    MapaInjecaoTapsLoteDFlash2G15 mapa
) {
    constexpr uint32_t CTX_DF2 = uint32_t(dimensoes_glimmer15::DF2_DIM_CONTEXTO);  // 33.280 BF16 = 4.160 uint4
    constexpr uint32_t U4_LINHA = CTX_DF2 / 8u;
    const uint32_t u4_idx = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r_acc = blockIdx.y;
    const uint32_t n_acc_total = (mapa.n_vagas_taps <= MAX_VAGAS_DF2_LOTE_G15)
        ? mapa.acc_offset[mapa.n_vagas_taps]
        : 0u;
    if (u4_idx >= U4_LINHA || r_acc >= n_acc_total) return;

    uint32_t acc_ini = mapa.acc_offset[0];
    uint32_t src_ini = mapa.src_offset[0];
    #pragma unroll
    for (uint32_t k = 1u; k < MAX_VAGAS_DF2_LOTE_G15; ++k) {
        if (k < mapa.n_vagas_taps && r_acc >= mapa.acc_offset[k]) {
            acc_ini = mapa.acc_offset[k];
            src_ini = mapa.src_offset[k];
        }
    }
    const uint32_t r_src = src_ini + (r_acc - acc_ini);
    const uint4* src_u4 = reinterpret_cast<const uint4*>(taps_passo_in + uint64_t(r_src) * CTX_DF2);
    uint4* dst_u4 = reinterpret_cast<uint4*>(taps_compacto_out + uint64_t(r_acc) * CTX_DF2);
    dst_u4[u4_idx] = src_u4[u4_idx];
}

/**
 * Grava `(K_ctx, V_ctx)` (`[N_acc_total, 8, 128]`) dos tokens aceitos compactados nos anéis `SWA-2048` privados de cada
 * vaga do lote aplicando `k_norm [128]` + `RoPE` NeoX `theta = 500.000` com a posição absoluta exata da vaga.
 *
 * @param k_in `[N_acc_total, passo_k]` BF16 início das colunas `K`
 * @param v_in `[N_acc_total, passo_v]` BF16 início das colunas `V`
 * @param k_norm_w `[128]` BF16 peso de `k_norm`
 * @param aneis ponteiros `(k_anel[b], v_anel[b])` da camada `c`
 * @param mapa descritor leve por valor mapeando cada linha aceita para sua vaga e posição absoluta
 * @param passo_k stride BF16 entre linhas de `k_in` (`2048`)
 * @param passo_v stride BF16 entre linhas de `v_in` (`2048`)
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(8, N_acc_total)`, Block: `(64)` (`0 ULP` e `0 B/lane` scratch/spill nas 3 ISAs).
 */
__global__ __launch_bounds__(64, 8)
inline void df2_g15_gravar_kv_contexto_anel_lote(
    const uint16_t* __restrict__ k_in,
    const uint16_t* __restrict__ v_in,
    const uint16_t* __restrict__ k_norm_w,
    AneisCamadaLoteDFlash2G15 aneis,
    MapaInjecaoTapsLoteDFlash2G15 mapa,
    uint32_t passo_k = 2048u,
    uint32_t passo_v = 2048u
) {
    const uint32_t h_kv = blockIdx.x;
    const uint32_t r_acc = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t n_acc_total = (mapa.n_vagas_taps <= MAX_VAGAS_DF2_LOTE_G15)
        ? mapa.acc_offset[mapa.n_vagas_taps]
        : 0u;
    if (h_kv >= 8u || r_acc >= n_acc_total) return;

    uint32_t acc_ini = mapa.acc_offset[0];
    uint32_t p_ini = mapa.pos_ini[0];
    uint16_t* k_anel = aneis.k_anel[0];
    uint16_t* v_anel = aneis.v_anel[0];
    #pragma unroll
    for (uint32_t k = 1u; k < MAX_VAGAS_DF2_LOTE_G15; ++k) {
        if (k < mapa.n_vagas_taps && r_acc >= mapa.acc_offset[k]) {
            acc_ini = mapa.acc_offset[k];
            p_ini = mapa.pos_ini[k];
            k_anel = aneis.k_anel[k];
            v_anel = aneis.v_anel[k];
        }
    }
    const uint32_t pos_abs = p_ini + (r_acc - acc_ini);

    const uint16_t* ks = k_in + uint64_t(r_acc) * uint64_t(passo_k) + uint64_t(h_kv) * 128ull;
    const uint16_t* vs = v_in + uint64_t(r_acc) * uint64_t(passo_v) + uint64_t(h_kv) * 128ull;

    const float x0 = bf16_para_f32_g15(ks[tid]);
    const float x1 = bf16_para_f32_g15(ks[tid + 64u]);
    float s2 = somar_onda32_g15(fmaf(x0, x0, x1 * x1));
    __shared__ float lds[2];
    if ((tid & 31u) == 0u) lds[tid >> 5] = s2;
    __syncthreads();
    const float inv = rsqrtf((lds[0] + lds[1]) * (1.0f / 128.0f) + dimensoes_glimmer15::DF2_RMS_EPS);

    float y0 = x0 * inv * bf16_para_f32_g15(k_norm_w[tid]);
    float y1 = x1 * inv * bf16_para_f32_g15(k_norm_w[tid + 64u]);

    constexpr float LOG2_ROPE_THETA_DF2 = 18.931568569324174f;
    const float inv_freq = exp2f(-float(2u * tid) * (LOG2_ROPE_THETA_DF2 * (1.0f / 128.0f)));
    const float ang = float(pos_abs) * inv_freq;
    float s = 0.0f;
    float c = 0.0f;
    __sincosf(ang, &s, &c);
    const float r0 = fmaf(y0, c, -y1 * s);
    const float r1 = fmaf(y1, c,  y0 * s);

    const uint32_t slot = pos_abs & (uint32_t(dimensoes_glimmer15::ANEL_SWA) - 1u);
    const uint64_t off = (uint64_t(slot) * 8ull + h_kv) * 128ull;
    k_anel[off + tid]       = f32_para_bf16_g15(r0);
    k_anel[off + tid + 64u] = f32_para_bf16_g15(r1);
    v_anel[off + tid]       = vs[tid];
    v_anel[off + tid + 64u] = vs[tid + 64u];
}

namespace detalhe_safetensors_g15 {

/** Metadado indexado de um tensor dentro de um arquivo `.safetensors` do Muse Glimmer 1.5 ou `DFlash2DraftModel`. */
struct MetaTensorShardG15 {
    std::filesystem::path arquivo;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t offset_absoluto = 0ull;
    uint64_t bytes = 0ull;
};

/** Descritor de uma fatia de linhas `N` de um módulo `fractional_q4` (`gs = 256`) a fundir verticalmente em streaming. */
struct FatiaFonteFQ4G15 {
    std::string prefixo;
    uint32_t linhas = 0u;
};

/**
 * Abre e valida o índice `model.safetensors.index.json` (ou `model.safetensors` único) de uma pasta de checkpoint.
 *
 * @param pasta diretório contendo os arquivos `.safetensors`
 * @return std::unordered_map<std::string, MetaTensorShardG15> catálogo completo de tensores indexados
 * @throws std::runtime_error se qualquer cabeçalho/shard estiver ausente, truncado, corrompido ou com chave duplicada
 * @llmdoc Lê apenas os cabeçalhos JSON iniciais dos shards (`0 B` de payload de pesos carregado na indexação).
 */
inline std::unordered_map<std::string, MetaTensorShardG15> indexar_pasta_safetensors_g15(
    const std::filesystem::path& pasta
) {
    std::vector<std::filesystem::path> shards;
    const auto idx_path = pasta / "model.safetensors.index.json";
    if (std::filesystem::is_regular_file(idx_path)) {
        std::ifstream fi(idx_path, std::ios::binary);
        if (!fi) throw std::runtime_error("glimmer15 loader: failed to open " + idx_path.string());
        const std::string txt((std::istreambuf_iterator<char>(fi)), std::istreambuf_iterator<char>());
        const auto raiz = megakernel::host_win::json::analisar(txt);
        const auto& wm = raiz["weight_map"];
        if (wm.tipo != megakernel::host_win::json::Valor::Tipo::OBJETO) {
            throw std::runtime_error("glimmer15 loader: weight_map must be a JSON object");
        }
        std::unordered_map<std::string, bool> vistos;
        for (size_t idx = 0u; idx < wm.chaves.size(); ++idx) {
            const std::string s = wm.valores[idx].str();
            if (!vistos[s]) {
                vistos[s] = true;
                shards.push_back(pasta / s);
            }
        }
    } else if (std::filesystem::is_regular_file(pasta / "model.safetensors")) {
        shards.push_back(pasta / "model.safetensors");
    } else {
        throw std::runtime_error("glimmer15 loader: neither model.safetensors.index.json nor model.safetensors found in " +
                                 pasta.string());
    }

    std::unordered_map<std::string, MetaTensorShardG15> catalogo;
    for (const auto& sh : shards) {
        std::ifstream fs(sh, std::ios::binary | std::ios::ate);
        if (!fs) throw std::runtime_error("glimmer15 loader: failed to open shard " + sh.string());
        const uint64_t tam = static_cast<uint64_t>(fs.tellg());
        if (tam < 16ull) throw std::runtime_error("glimmer15 loader: truncated shard " + sh.string());
        fs.seekg(0);
        uint64_t tam_cab = 0ull;
        fs.read(reinterpret_cast<char*>(&tam_cab), 8);
        if (tam_cab == 0ull || tam_cab > (64ull << 20) || 8ull + tam_cab > tam) {
            throw std::runtime_error("glimmer15 loader: invalid safetensors header in " + sh.string());
        }
        std::string cab(static_cast<size_t>(tam_cab), '\0');
        fs.read(cab.data(), static_cast<std::streamsize>(tam_cab));
        const auto r = megakernel::host_win::json::analisar(cab);
        if (r.tipo != megakernel::host_win::json::Valor::Tipo::OBJETO) {
            throw std::runtime_error("glimmer15 loader: safetensors header root must be a JSON object in " + sh.string());
        }
        const uint64_t base = 8ull + tam_cab;
        for (size_t idx = 0u; idx < r.chaves.size(); ++idx) {
            const auto& nome = r.chaves[idx];
            const auto& val = r.valores[idx];
            if (nome == "__metadata__") continue;
            MetaTensorShardG15 m{};
            m.arquivo = sh;
            m.dtype = val["dtype"].str();
            for (const auto& d : val["shape"].lista) m.shape.push_back(d.inteiro());
            const auto& offs = val["data_offsets"].lista;
            if (offs.size() != 2u) {
                throw std::runtime_error("glimmer15 loader: invalid data_offsets for " + nome);
            }
            const uint64_t ini = static_cast<uint64_t>(offs[0].inteiro());
            const uint64_t fim = static_cast<uint64_t>(offs[1].inteiro());
            if (fim < ini || base + fim > tam) {
                throw std::runtime_error("glimmer15 loader: corrupted tensor offsets for " + nome);
            }
            m.offset_absoluto = base + ini;
            m.bytes = fim - ini;
            if (!catalogo.emplace(nome, std::move(m)).second) {
                throw std::runtime_error("glimmer15 loader: duplicate tensor key " + nome);
            }
        }
    }
    return catalogo;
}

/**
 * Lê sob demanda os bytes exatos de um `MetaTensorShardG15`.
 *
 * @param m metadado do tensor no shard
 * @return std::vector<uint8_t> bytes brutos lidos do disco
 * @throws std::runtime_error se a abertura ou leitura do shard falhar
 * @llmdoc Usado para vetores/matrizes pequenas ou caminho legado BF16/NVFP4.
 */
inline std::vector<uint8_t> ler_bytes_tensor_g15(const MetaTensorShardG15& m) {
    std::ifstream f(m.arquivo, std::ios::binary);
    if (!f) throw std::runtime_error("glimmer15 loader: failed to reopen shard " + m.arquivo.string());
    f.seekg(static_cast<std::streamoff>(m.offset_absoluto));
    std::vector<uint8_t> out(static_cast<size_t>(m.bytes));
    if (m.bytes > 0ull && !f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(m.bytes))) {
        throw std::runtime_error("glimmer15 loader: incomplete read from " + m.arquivo.string());
    }
    return out;
}

/**
 * Copia `bytes` do host para um ponteiro GPU do Pool Host Unificado de forma fail-loud.
 *
 * @param dst_gpu ponteiro device destino
 * @param src_host ponteiro host origem
 * @param bytes tamanho da transferência em bytes
 * @param contexto rótulo diagnóstico em caso de falha
 * @return void
 * @throws std::runtime_error se `hipMemcpy` retornar erro
 * @llmdoc Garante coerência tanto em alocações `Device` (WDDM/VRAM) quanto `HostNonCoherent` (GTT Linux).
 */
inline void copiar_h2d_exigido_g15(void* dst_gpu, const void* src_host, size_t bytes, const char* contexto) {
    if (bytes == 0u) return;
    const hipError_t err = hipMemcpy(dst_gpu, src_host, bytes, hipMemcpyHostToDevice);
    if (err != hipSuccess) {
        throw std::runtime_error(
            std::string("glimmer15 loader H2D copy failed (") + (contexto ? contexto : "tensor") + "): " +
            hipGetErrorString(err));
    }
}

/**
 * Verifica se o `shape` de um tensor no cabeçalho `.safetensors` coincide exatamente com as dimensões esperadas.
 *
 * @param shape_real vetor de dimensões lido do cabeçalho `.safetensors`
 * @param shape_esperado dimensões esperadas `[d0, d1, ...]`
 * @return bool verdadeiro se e somente se `rank` e cada eixo coincidirem exatamente
 * @throws Não lança (`noexcept`).
 * @llmdoc Impede que tensores transpostos ou com eixos permutados passem apenas pela igualdade de bytes (`Review LidIA A3`).
 */
inline bool shape_tensor_igual_g15(
    const std::vector<int64_t>& shape_real,
    std::initializer_list<int64_t> shape_esperado
) noexcept {
    if (shape_real.size() != shape_esperado.size()) return false;
    size_t i = 0u;
    for (const int64_t dim_esp : shape_esperado) {
        if (shape_real[i++] != dim_esp) return false;
    }
    return true;
}

/**
 * Transfere em streaming um tensor `BF16` com `shape_esperado` exato diretamente do `.safetensors` para o Pool Host
 * Unificado em janelas de `8 MiB`, validando `dtype`, `shape`, `bytes` e finitude de todos os elementos.
 *
 * @tparam AlocadorFn função `(size_t bytes, const char* ctx) -> void*`
 * @param alocar_fn alocador no Pool Host Unificado
 * @param cat catálogo de tensores
 * @param chave chave exata do tensor `BF16`
 * @param shape_esperado dimensões exatas esperadas no cabeçalho `.safetensors`
 * @return uint16_t* ponteiro device alocado e populado
 * @throws std::runtime_error se o tensor estiver ausente, com `dtype`/`shape`/tamanho inválido, valor não-finito ou erro de I/O
 * @llmdoc Mantém o consumo de RAM temporária do host em `<= 8 MiB` mesmo para codebooks `[202048, 256]` (`~99 MiB`).
 */
template <class AlocadorFn>
inline uint16_t* subir_bf16_streaming_g15(
    AlocadorFn&& alocar_fn,
    const std::unordered_map<std::string, MetaTensorShardG15>& cat,
    const std::string& chave,
    std::initializer_list<int64_t> shape_esperado
) {
    uint64_t num_elem = 1ull;
    for (const int64_t d : shape_esperado) {
        if (d <= 0) {
            throw std::invalid_argument("glimmer15 loader: invalid expected BF16 tensor dimension for " + chave);
        }
        num_elem *= static_cast<uint64_t>(d);
    }
    const auto it = cat.find(chave);
    const uint64_t bytes_esp = num_elem * sizeof(uint16_t);
    if (it == cat.end() || it->second.dtype != "BF16" || it->second.bytes != bytes_esp ||
        !shape_tensor_igual_g15(it->second.shape, shape_esperado)) {
        throw std::runtime_error("glimmer15 loader: missing or invalid BF16 tensor (dtype/shape/bytes) " + chave);
    }
    std::ifstream f(it->second.arquivo, std::ios::binary);
    if (!f) throw std::runtime_error("glimmer15 loader: failed to open shard for " + chave);
    f.seekg(static_cast<std::streamoff>(it->second.offset_absoluto));

    auto* dst_gpu = static_cast<uint16_t*>(alocar_fn(static_cast<size_t>(bytes_esp), chave.c_str()));
    constexpr uint64_t ELEM_JANELA = 4ull << 20;  // 4M BF16 = 8 MiB
    std::vector<uint16_t> buf(static_cast<size_t>( std::min<uint64_t>(num_elem, ELEM_JANELA) ));

    uint64_t lidos = 0ull;
    while (lidos < num_elem) {
        const uint64_t n = std::min<uint64_t>(ELEM_JANELA, num_elem - lidos);
        if (!f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n * sizeof(uint16_t)))) {
            throw std::runtime_error("glimmer15 loader: short read in BF16 tensor " + chave);
        }
        for (uint64_t i = 0ull; i < n; ++i) {
            if ((buf[static_cast<size_t>(i)] & 0x7F80u) == 0x7F80u) {
                throw std::runtime_error("glimmer15 loader: non-finite BF16 value in " + chave);
            }
        }
        copiar_h2d_exigido_g15(dst_gpu + lidos, buf.data(), static_cast<size_t>(n * sizeof(uint16_t)), chave.c_str());
        lidos += n;
    }
    return dst_gpu;
}

/**
 * Sobrecarga 1D de `subir_bf16_streaming_g15` para vetores `BF16` de `shape == [num_elem]`.
 *
 * @tparam AlocadorFn função `(size_t bytes, const char* ctx) -> void*`
 * @param alocar_fn alocador no Pool Host Unificado
 * @param cat catálogo de tensores
 * @param chave chave exata do vetor `BF16`
 * @param num_elem dimensão única `[num_elem]` esperada
 * @return uint16_t* ponteiro device alocado e populado
 * @throws std::runtime_error se o tensor não for 1D `[num_elem]`, tiver `dtype` inválido ou elemento não-finito
 * @llmdoc Encaminha para `subir_bf16_streaming_g15(..., {int64_t(num_elem)})`.
 */
template <class AlocadorFn>
inline uint16_t* subir_bf16_streaming_g15(
    AlocadorFn&& alocar_fn,
    const std::unordered_map<std::string, MetaTensorShardG15>& cat,
    const std::string& chave,
    uint64_t num_elem
) {
    return subir_bf16_streaming_g15(
        std::forward<AlocadorFn>(alocar_fn), cat, chave, {static_cast<int64_t>(num_elem)});
}

/**
 * Sobe uma matriz `BF16 [N, K]` sem perda (`0 ULP`) diretamente em `FormatoMatrizGlimmer15::BF16Denso` via streaming.
 *
 * @tparam AlocadorFn função `(size_t bytes, const char* ctx) -> void*`
 * @param alocar_fn alocador no Pool Host Unificado
 * @param cat catálogo de tensores
 * @param chave_weight chave `<prefixo>.weight` em `BF16`
 * @param N linhas `N`
 * @param K colunas `K` (`% 16 == 0`)
 * @return MatrizDensaGlimmer15GPU descritor `BF16Denso` pronto
 * @throws std::runtime_error se o tensor não tiver `shape == [N, K]` ou ocorrer falha de alocação/leitura
 * @llmdoc Usado para os módulos não-quantizados do drafter `DFlash2` (`conv_proj` `[1664, 6656]` e `hidden_projection` `[256, 6656]`).
 */
template <class AlocadorFn>
inline MatrizDensaGlimmer15GPU subir_matriz_bf16_densa_streaming_g15(
    AlocadorFn&& alocar_fn,
    const std::unordered_map<std::string, MetaTensorShardG15>& cat,
    const std::string& chave_weight,
    uint32_t N,
    uint32_t K
) {
    if (N == 0u || K == 0u || (K % 16u) != 0u) {
        throw std::invalid_argument("subir_matriz_bf16_densa_streaming_g15: invalid N/K dimensions");
    }
    uint16_t* ptr_bf16 = subir_bf16_streaming_g15(
        std::forward<AlocadorFn>(alocar_fn), cat, chave_weight, {static_cast<int64_t>(N), static_cast<int64_t>(K)});
    MatrizDensaGlimmer15GPU m{};
    m.formato = FormatoMatrizGlimmer15::BF16Denso;
    m.linhas = N;
    m.colunas = K;
    m.dados = reinterpret_cast<uint8_t*>(ptr_bf16);
    return m;
}

/**
 * Carrega e funde verticalmente em streaming `1..4` matrizes QAT `fractional_q4` (`gs = 256`, `.weight_packed` U8 +
 * `.weight_scale` F16 + `.weight_offset` F16) diretamente em `FormatoMatrizGlimmer15::FractionalQ4G256` (`N16×K32Split16`
 * + `escalas_so_f16x2`), sem criar buffer `BF16` intermediário nem requantizar para `MXFP4`.
 *
 * @tparam AlocadorFn função `(size_t bytes, const char* ctx) -> void*`
 * @param alocar_fn alocador no Pool Host Unificado
 * @param cat catálogo de tensores do checkpoint
 * @param fatias fatias verticais (`q|gate|k|v`, `gate|up`, `q|k|v` ou módulo único) com `linhas % 16 == 0`
 * @param K largura comum de redução (`K % 256 == 0`)
 * @param flags_reservado0 `0u` para QAT `INT4w × INT8a` do tronco ou `FLAG_MATRIZ_G15_W4A16_BF16` para o drafter `DFlash2`
 * @param rotulo nome descritivo para diagnósticos
 * @return MatrizDensaGlimmer15GPU descritor `FractionalQ4G256` pronto
 * @throws std::runtime_error se metadados/dimensões forem inválidos, escalas FP16 não-finitas ou falha de I/O/HIP
 * @llmdoc Processa blocos de até `1.024` linhas por vez (`< 34 MiB` de RAM host máxima mesmo em `K = 33.280`).
 */
template <class AlocadorFn>
inline MatrizDensaGlimmer15GPU subir_fatias_fq4_streaming_g15(
    AlocadorFn&& alocar_fn,
    const std::unordered_map<std::string, MetaTensorShardG15>& cat,
    std::span<const FatiaFonteFQ4G15> fatias,
    uint32_t K,
    uint8_t flags_reservado0,
    const char* rotulo
) {
    if (fatias.empty() || K == 0u || (K % 256u) != 0u) {
        throw std::invalid_argument(std::string("FractionalQ4G256 streaming requires K % 256 == 0 for ") +
                                    (rotulo ? rotulo : "matrix"));
    }
    const uint32_t ng = K / 256u;
    uint32_t n_total = 0u;

    for (const auto& f : fatias) {
        if (f.linhas == 0u || (f.linhas % 16u) != 0u) {
            throw std::runtime_error("FractionalQ4G256 slice rows must be a non-zero multiple of 16 for " + f.prefixo);
        }
        const auto it_pk = cat.find(f.prefixo + ".weight_packed");
        const auto it_sc = cat.find(f.prefixo + ".weight_scale");
        const auto it_of = cat.find(f.prefixo + ".weight_offset");
        if (it_pk == cat.end() || it_sc == cat.end() || it_of == cat.end()) {
            throw std::runtime_error("glimmer15 loader: missing FractionalQ4G256 tensors (.weight_packed/.weight_scale/.weight_offset) for " +
                                     f.prefixo);
        }
        const uint64_t bytes_pk_esp = uint64_t(f.linhas) * uint64_t(K / 2u);
        const uint64_t bytes_sc_esp = uint64_t(f.linhas) * uint64_t(ng) * sizeof(uint16_t);
        if (it_pk->second.dtype != "U8" || it_pk->second.bytes != bytes_pk_esp ||
            !shape_tensor_igual_g15(it_pk->second.shape, {static_cast<int64_t>(f.linhas), static_cast<int64_t>(K / 2u)}) ||
            it_sc->second.dtype != "F16" || it_sc->second.bytes != bytes_sc_esp ||
            !shape_tensor_igual_g15(it_sc->second.shape, {static_cast<int64_t>(f.linhas), static_cast<int64_t>(ng)}) ||
            it_of->second.dtype != "F16" || it_of->second.bytes != bytes_sc_esp ||
            !shape_tensor_igual_g15(it_of->second.shape, {static_cast<int64_t>(f.linhas), static_cast<int64_t>(ng)})) {
            throw std::runtime_error("glimmer15 loader: FractionalQ4G256 dtype/shape/size mismatch for " + f.prefixo);
        }
        n_total += f.linhas;
    }

    MatrizDensaGlimmer15GPU m{};
    m.formato = FormatoMatrizGlimmer15::FractionalQ4G256;
    m.reservado_pad[0] = flags_reservado0;
    m.linhas = n_total;
    m.colunas = K;

    const size_t bytes_dados_tot = (size_t(n_total) * size_t(K)) / 2u;
    const size_t bytes_so_tot = size_t(n_total) * size_t(ng) * sizeof(uint32_t);
    m.dados = static_cast<uint8_t*>(alocar_fn(bytes_dados_tot, rotulo));
    m.escalas_so_f16x2 = static_cast<uint32_t*>(alocar_fn(bytes_so_tot, rotulo));

    constexpr uint32_t LINHAS_LOTE = 1024u;
    const uint32_t cap_lote = std::min<uint32_t>(LINHAS_LOTE, n_total);
    const size_t stride_pk_linha = size_t(K / 2u);
    const uint32_t blocos_k32 = K >> 5;

    std::vector<uint8_t> buf_raw_pk(size_t(cap_lote) * stride_pk_linha);
    std::vector<uint8_t> buf_tile_pk(size_t(cap_lote) * stride_pk_linha);
    std::vector<uint16_t> buf_sc(size_t(cap_lote) * size_t(ng));
    std::vector<uint16_t> buf_of(size_t(cap_lote) * size_t(ng));
    std::vector<uint32_t> buf_so(size_t(cap_lote) * size_t(ng));

    uint32_t desl_n_fatia = 0u;
    for (const auto& f : fatias) {
        const auto& m_pk = cat.at(f.prefixo + ".weight_packed");
        const auto& m_sc = cat.at(f.prefixo + ".weight_scale");
        const auto& m_of = cat.at(f.prefixo + ".weight_offset");

        std::ifstream f_pk(m_pk.arquivo, std::ios::binary);
        std::ifstream f_sc(m_sc.arquivo, std::ios::binary);
        std::ifstream f_of(m_of.arquivo, std::ios::binary);
        if (!f_pk || !f_sc || !f_of) {
            throw std::runtime_error("glimmer15 loader: failed to open shard stream for " + f.prefixo);
        }
        f_pk.seekg(static_cast<std::streamoff>(m_pk.offset_absoluto));
        f_sc.seekg(static_cast<std::streamoff>(m_sc.offset_absoluto));
        f_of.seekg(static_cast<std::streamoff>(m_of.offset_absoluto));

        for (uint32_t r0 = 0u; r0 < f.linhas; r0 += LINHAS_LOTE) {
            const uint32_t n_lote = std::min<uint32_t>(LINHAS_LOTE, f.linhas - r0);
            const size_t bytes_pk_lote = size_t(n_lote) * stride_pk_linha;
            const size_t elem_so_lote = size_t(n_lote) * size_t(ng);
            const size_t bytes_f16_lote = elem_so_lote * sizeof(uint16_t);

            if (!f_pk.read(reinterpret_cast<char*>(buf_raw_pk.data()), static_cast<std::streamsize>(bytes_pk_lote)) ||
                !f_sc.read(reinterpret_cast<char*>(buf_sc.data()), static_cast<std::streamsize>(bytes_f16_lote)) ||
                !f_of.read(reinterpret_cast<char*>(buf_of.data()), static_cast<std::streamsize>(bytes_f16_lote))) {
                throw std::runtime_error("glimmer15 loader: short read while streaming FractionalQ4G256 for " + f.prefixo);
            }

            for (size_t i = 0u; i < elem_so_lote; ++i) {
                const uint16_t h_sc = buf_sc[i];
                const uint16_t h_of = buf_of[i];
                if ((h_sc & 0x7C00u) == 0x7C00u || (h_of & 0x7C00u) == 0x7C00u) {
                    throw std::runtime_error("glimmer15 loader: non-finite FP16 scale/offset in " + f.prefixo);
                }
                buf_so[i] = uint32_t(h_sc) | (uint32_t(h_of) << 16);
            }

            const uint32_t blocos_n16 = n_lote >> 4;
            for (uint32_t bn = 0u; bn < blocos_n16; ++bn) {
                for (uint32_t l16 = 0u; l16 < 16u; ++l16) {
                    const uint8_t* src_row = buf_raw_pk.data() + size_t(bn * 16u + l16) * stride_pk_linha;
                    for (uint32_t bk32 = 0u; bk32 < blocos_k32; ++bk32) {
                        const uint8_t* src16 = src_row + size_t(bk32) * 16u;
                        uint8_t* dst16 = buf_tile_pk.data() +
                                         ((size_t(bn) * size_t(blocos_k32) + size_t(bk32)) * 16u + size_t(l16)) * 16u;
                        for (uint32_t b = 0u; b < 8u; ++b) {
                            const uint8_t s_lo = src16[b];
                            const uint8_t s_hi = src16[8u + b];
                            dst16[2u * b + 0u] = static_cast<uint8_t>((s_lo & 0x0Fu) | ((s_hi & 0x0Fu) << 4));
                            dst16[2u * b + 1u] = static_cast<uint8_t>((s_lo >> 4) | (s_hi & 0xF0u));
                        }
                    }
                }
            }

            const uint32_t linha_dst = desl_n_fatia + r0;
            copiar_h2d_exigido_g15(
                m.dados + uint64_t(linha_dst) * stride_pk_linha,
                buf_tile_pk.data(),
                bytes_pk_lote,
                rotulo);
            copiar_h2d_exigido_g15(
                m.escalas_so_f16x2 + uint64_t(linha_dst) * uint64_t(ng),
                buf_so.data(),
                elem_so_lote * sizeof(uint32_t),
                rotulo);
        }
        desl_n_fatia += f.linhas;
    }
    return m;
}

/**
 * Quantiza um escalar `FP32` escalado em nibble `MXFP4 E2M1` (`0..15`, arredondamento ties-to-even, `+0` canônico) na CPU.
 *
 * @param v valor `FP32` já dividido pela escala `2^e` do bloco de `32` pesos
 * @return uint8_t nibble `E2M1` de `4` bits (`bit 3` = sinal, `bits 2:0` = magnitude `0..7`)
 * @throws Não lança (`noexcept`).
 * @llmdoc Usado apenas na conversão offline/carregamento de checkpoints `BF16` / `NVFP4`.
 */
inline uint8_t quantizar_nibble_e2m1_df2_cpu(float v) noexcept {
    const uint8_t s = (v < 0.0f) ? 8u : 0u;
    const float a = std::fabs(v);
    uint8_t m = 7u;
    if (a <= 0.25f) m = 0u;
    else if (a < 0.75f) m = 1u;
    else if (a <= 1.25f) m = 2u;
    else if (a < 1.75f) m = 3u;
    else if (a <= 2.5f) m = 4u;
    else if (a < 3.5f) m = 5u;
    else if (a <= 5.0f) m = 6u;
    return (m == 0u) ? 0u : uint8_t(s | m);
}

/**
 * Comprime em CPU de forma 100% sem perda (`δ = 0`) um vetor de escalas `E8M0` no formato binário `Delta-E8M0` v2 SMEM.
 *
 * @param escalas vetor `uint8_t[bytes_brutos]` de expoentes `UE8M0`
 * @param bytes_brutos quantidade total de grupos de `32` pesos
 * @return std::vector<uint8_t> banco `CabecalhoBancoDeltaE8M0` completo
 * @llmdoc Compartilhado entre `carregar_pesos_dflash2_g15` (checkpoints BF16/NVFP4) e `carregador_pesos_glimmer15.h`.
 */
inline std::vector<uint8_t> comprimir_delta_e8m0_g15_cpu(const uint8_t* escalas, uint32_t bytes_brutos) {
    using namespace mxfp4_delta_e8m0;
    const uint32_t num_sb = contar_superblocos_delta_e8m0(bytes_brutos);
    std::vector<uint64_t> cab_sb(num_sb, 0ull);
    std::vector<uint32_t> planos(size_t(num_sb) * 8u, 0u);
    std::vector<uint8_t> fluxo;
    fluxo.reserve(bytes_brutos / 8u + 64u);

    for (uint32_t sb = 0u; sb < num_sb; ++sb) {
        uint8_t blk[256] = {};
        const uint32_t ini = sb * 256u;
        const uint32_t qtd = std::min<uint32_t>(256u, bytes_brutos - ini);
        std::memcpy(blk, escalas + ini, qtd);

        auto melhor_base = [&](const uint8_t* p128) -> uint8_t {
            uint32_t freq[256] = {};
            for (int i = 0; i < 128; ++i) ++freq[p128[i]];
            uint8_t best_b = p128[0];
            uint32_t best_c = 0u;
            for (int b = 0; b < 255; ++b) {
                const uint32_t c = freq[b] + freq[b + 1];
                if (c > best_c) {
                    best_c = c;
                    best_b = static_cast<uint8_t>(b);
                }
            }
            return best_b;
        };
        const uint8_t b0 = melhor_base(blk);
        const uint8_t b1 = melhor_base(blk + 128);

        uint16_t masc16 = 0u;
        uint16_t em16_por_g[16] = {};
        std::vector<uint8_t> bytes_exc_sb;

        for (uint32_t g = 0u; g < 16u; ++g) {
            const uint8_t base = (g < 8u) ? b0 : b1;
            uint16_t em16 = 0u;
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint32_t idx = g * 16u + j;
                const uint8_t v = blk[idx];
                if (v == base) {
                } else if (v == uint8_t(base + 1u)) {
                    planos[size_t(sb) * 8u + (idx >> 5)] |= (1u << (idx & 31u));
                } else {
                    em16 |= uint16_t(1u << j);
                    bytes_exc_sb.push_back(v);
                }
            }
            if (em16 != 0u) {
                masc16 |= uint16_t(1u << g);
                em16_por_g[g] = em16;
            }
        }

        const uint32_t off_exc = static_cast<uint32_t>(fluxo.size());
        if (masc16 != 0u) {
            uint32_t kc = 0u;
            for (uint32_t g = 0u; g < 16u; ++g) {
                if ((masc16 >> g) & 1u) ++kc;
            }
            uint32_t desl_raw = kc * 4u;
            for (uint32_t g = 0u; g < 16u; ++g) {
                if (((masc16 >> g) & 1u) == 0u) continue;
                const uint32_t desc = (desl_raw << 16) | uint32_t(em16_por_g[g]);
                const uint8_t db[4] = {
                    uint8_t(desc), uint8_t(desc >> 8), uint8_t(desc >> 16), uint8_t(desc >> 24)};
                fluxo.insert(fluxo.end(), db, db + 4);
                desl_raw += static_cast<uint32_t>(__builtin_popcount(uint32_t(em16_por_g[g])));
            }
            fluxo.insert(fluxo.end(), bytes_exc_sb.begin(), bytes_exc_sb.end());
            while ((fluxo.size() & 3u) != 0u) fluxo.push_back(0u);
        }

        cab_sb[sb] = uint64_t(off_exc) |
                     (uint64_t(b0) << 32) |
                     (uint64_t(b1) << 40) |
                     (uint64_t(masc16) << 48);
    }

    const size_t total_bytes = calcular_bytes_banco_delta_e8m0(num_sb, static_cast<uint32_t>(fluxo.size()));
    std::vector<uint8_t> banco(total_bytes, 0u);
    CabecalhoBancoDeltaE8M0 cab{MAGICA_DELTA_E8M0, bytes_brutos, num_sb, static_cast<uint32_t>(fluxo.size())};
    std::memcpy(banco.data(), &cab, 16u);
    if (num_sb > 0u) {
        std::memcpy(banco.data() + 16u, cab_sb.data(), size_t(num_sb) * 8u);
        std::memcpy(banco.data() + 16u + size_t(num_sb) * 8u, planos.data(), size_t(num_sb) * 32u);
        if (!fluxo.empty()) {
            std::memcpy(banco.data() + 16u + size_t(num_sb) * 40u, fluxo.data(), fluxo.size());
        }
    }
    return banco;
}

/**
 * Reconstrói uma matriz `BF16 [N, K]` em memória host a partir de `BF16`, `ModelOpt NVFP4`, `MXFP4 OCP` ou `fractional_q4`.
 *
 * @param cat catálogo de tensores do checkpoint
 * @param prefixo prefixo da matriz sem sufixo `.weight`
 * @param N linhas esperadas
 * @param K colunas esperadas
 * @return std::vector<uint16_t> matriz `BF16 [N, K]` reconstruída
 * @throws std::runtime_error se o módulo estiver ausente ou com tamanhos incompatíveis
 * @llmdoc Usado apenas nos checkpoints `BF16` / `NVFP4`; checkpoints QAT `INT4` usam `subir_fatias_fq4_streaming_g15` direto.
 */
inline std::vector<uint16_t> ler_matriz_como_bf16_g15(
    const std::unordered_map<std::string, MetaTensorShardG15>& cat,
    const std::string& prefixo,
    uint32_t N,
    uint32_t K
) {
    std::vector<uint16_t> out(size_t(N) * size_t(K), 0u);
    const auto it_w = cat.find(prefixo + ".weight");
    const auto it_p = cat.find(prefixo + ".weight_packed");

    if (it_w != cat.end() && it_w->second.dtype == "BF16") {
        if (it_w->second.bytes != uint64_t(N) * uint64_t(K) * 2ull ||
            !shape_tensor_igual_g15(it_w->second.shape, {static_cast<int64_t>(N), static_cast<int64_t>(K)})) {
            throw std::runtime_error("glimmer15 loader: BF16 shape/byte size mismatch for " + prefixo);
        }
        const auto raw = ler_bytes_tensor_g15(it_w->second);
        std::memcpy(out.data(), raw.data(), raw.size());
        return out;
    }

    if (it_p != cat.end()) {
        const auto it_sc = cat.find(prefixo + ".weight_scale");
        const auto it_of = cat.find(prefixo + ".weight_offset");
        if (it_sc == cat.end() || it_of == cat.end() || (K % 256u) != 0u) {
            throw std::runtime_error("glimmer15 loader: invalid INT4 scale/offset or K alignment for " + prefixo);
        }
        const uint32_t ng = K / 256u;
        if (it_p->second.dtype != "U8" || it_sc->second.dtype != "F16" || it_of->second.dtype != "F16" ||
            !shape_tensor_igual_g15(it_p->second.shape, {static_cast<int64_t>(N), static_cast<int64_t>(K / 2u)}) ||
            !shape_tensor_igual_g15(it_sc->second.shape, {static_cast<int64_t>(N), static_cast<int64_t>(ng)}) ||
            !shape_tensor_igual_g15(it_of->second.shape, {static_cast<int64_t>(N), static_cast<int64_t>(ng)})) {
            throw std::runtime_error("glimmer15 loader: INT4 packed/scale/offset dtype or shape mismatch for " + prefixo);
        }
        const auto pk = ler_bytes_tensor_g15(it_p->second);
        const auto sc_b = ler_bytes_tensor_g15(it_sc->second);
        const auto of_b = ler_bytes_tensor_g15(it_of->second);
        if (pk.size() != uint64_t(N) * uint64_t(K / 2u) ||
            sc_b.size() != uint64_t(N) * uint64_t(ng) * sizeof(uint16_t) ||
            of_b.size() != uint64_t(N) * uint64_t(ng) * sizeof(uint16_t)) {
            throw std::runtime_error("glimmer15 loader: INT4 packed/scale/offset size mismatch for " + prefixo);
        }
        const auto* sc_f16 = reinterpret_cast<const uint16_t*>(sc_b.data());
        const auto* of_f16 = reinterpret_cast<const uint16_t*>(of_b.data());
        for (uint32_t r = 0u; r < N; ++r) {
            for (uint32_t g = 0u; g < ng; ++g) {
                const float s = fp16_para_f32_g15(sc_f16[uint64_t(r) * ng + g]);
                const float o = fp16_para_f32_g15(of_f16[uint64_t(r) * ng + g]);
                const uint8_t* p_row = pk.data() + uint64_t(r) * (K / 2u) + g * 128u;
                uint16_t* dst = out.data() + uint64_t(r) * K + g * 256u;
                for (uint32_t b = 0u; b < 128u; ++b) {
                    const float q0 = float(p_row[b] & 0x0Fu);
                    const float q1 = float((p_row[b] >> 4) & 0x0Fu);
                    dst[2u * b]      = f32_para_bf16_g15((q0 + o) * s);
                    dst[2u * b + 1u] = f32_para_bf16_g15((q1 + o) * s);
                }
            }
        }
        return out;
    }

    if (it_w != cat.end() && it_w->second.dtype == "U8") {
        const auto it_sc = cat.find(prefixo + ".weight_scale");
        const auto it_sc2 = cat.find(prefixo + ".weight_scale_2");
        if (it_sc == cat.end()) {
            throw std::runtime_error("glimmer15 loader: missing weight_scale for U8 tensor " + prefixo);
        }
        static constexpr float MAG_E2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        const auto pk = ler_bytes_tensor_g15(it_w->second);
        const auto sc_b = ler_bytes_tensor_g15(it_sc->second);
        if ((K % 2u) != 0u || pk.size() != uint64_t(N) * uint64_t(K / 2u) ||
            !shape_tensor_igual_g15(it_w->second.shape, {static_cast<int64_t>(N), static_cast<int64_t>(K / 2u)})) {
            throw std::runtime_error("glimmer15 loader: U8 packed shape/byte size mismatch for " + prefixo);
        }
        if (it_sc2 != cat.end()) {
            if ((K % 16u) != 0u) {
                throw std::runtime_error("glimmer15 loader: NVFP4 K must be divisible by 16 for " + prefixo);
            }
            const auto sc2_b = ler_bytes_tensor_g15(it_sc2->second);
            const uint32_t ng = K / 16u;
            if (sc_b.size() != uint64_t(N) * uint64_t(ng) || sc2_b.size() != sizeof(float) ||
                !shape_tensor_igual_g15(it_sc->second.shape, {static_cast<int64_t>(N), static_cast<int64_t>(ng)})) {
                throw std::runtime_error("glimmer15 loader: NVFP4 scale/scale_2 shape or size mismatch for " + prefixo);
            }
            float s_global = 1.0f;
            std::memcpy(&s_global, sc2_b.data(), sizeof(float));
            for (uint32_t r = 0u; r < N; ++r) {
                for (uint32_t g = 0u; g < ng; ++g) {
                    const float s = fp8_e4m3_para_f32_g15(sc_b[uint64_t(r) * ng + g]) * s_global;
                    const uint8_t* p_row = pk.data() + uint64_t(r) * (K / 2u) + g * 8u;
                    uint16_t* dst = out.data() + uint64_t(r) * K + g * 16u;
                    for (uint32_t b = 0u; b < 8u; ++b) {
                        const uint8_t n0 = p_row[b] & 0x0Fu;
                        const uint8_t n1 = (p_row[b] >> 4) & 0x0Fu;
                        const float v0 = ((n0 & 8u) ? -MAG_E2M1[n0 & 7u] : MAG_E2M1[n0 & 7u]) * s;
                        const float v1 = ((n1 & 8u) ? -MAG_E2M1[n1 & 7u] : MAG_E2M1[n1 & 7u]) * s;
                        dst[2u * b]      = f32_para_bf16_g15(v0);
                        dst[2u * b + 1u] = f32_para_bf16_g15(v1);
                    }
                }
            }
            return out;
        }

        if ((K % 32u) != 0u) {
            throw std::runtime_error("glimmer15 loader: MXFP4 K must be divisible by 32 for " + prefixo);
        }
        const uint32_t ng = K / 32u;
        if (sc_b.size() != uint64_t(N) * uint64_t(ng) ||
            !shape_tensor_igual_g15(it_sc->second.shape, {static_cast<int64_t>(N), static_cast<int64_t>(ng)})) {
            throw std::runtime_error("glimmer15 loader: MXFP4 weight_scale shape or size mismatch for " + prefixo);
        }
        for (uint32_t r = 0u; r < N; ++r) {
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint8_t e8 = sc_b[uint64_t(r) * ng + g];
                const float s = (e8 == 0u) ? std::ldexp(1.0f, -127) : std::ldexp(1.0f, int(e8) - 127);
                const uint8_t* p_row = pk.data() + uint64_t(r) * (K / 2u) + g * 16u;
                uint16_t* dst = out.data() + uint64_t(r) * K + g * 32u;
                for (uint32_t b = 0u; b < 16u; ++b) {
                    const uint8_t n0 = p_row[b] & 0x0Fu;
                    const uint8_t n1 = (p_row[b] >> 4) & 0x0Fu;
                    const float v0 = ((n0 & 8u) ? -MAG_E2M1[n0 & 7u] : MAG_E2M1[n0 & 7u]) * s;
                    const float v1 = ((n1 & 8u) ? -MAG_E2M1[n1 & 7u] : MAG_E2M1[n1 & 7u]) * s;
                    dst[2u * b]      = f32_para_bf16_g15(v0);
                    dst[2u * b + 1u] = f32_para_bf16_g15(v1);
                }
            }
        }
        return out;
    }

    throw std::runtime_error("glimmer15 loader: required matrix not found: " + prefixo);
}

/**
 * Quantiza uma matriz `BF16 [N, K]` em `MXFP4 + Delta-E8M0` SMEM e envia para o Pool Host Unificado.
 *
 * @tparam AlocadorFn função `(size_t bytes, const char* ctx) -> void*`
 * @param alocar_fn alocador no Pool Host Unificado
 * @param bf16 ponteiro host `uint16_t[N * K]`
 * @param N linhas
 * @param K colunas (`% 32 == 0`)
 * @param usar_delta_e8m0 verdadeiro para comprimir escalas em `Delta-E8M0` lossless
 * @param rotulo nome para diagnóstico
 * @param bytes_economizados_out opcional: acumula bytes economizados por `Delta-E8M0`
 * @return MatrizDensaGlimmer15GPU descritor `MXFP4DeltaE8M0` ou `MXFP4Bloco32`
 * @throws std::runtime_error se houver valor não-finito ou falha de alocação/cópia
 * @llmdoc Compartilhado entre checkpoints `BF16`/`NVFP4` do drafter `DFlash2` e modo `--fast` de checkpoints `BF16` do tronco.
 */
template <class AlocadorFn>
inline MatrizDensaGlimmer15GPU quantizar_bf16_para_mxfp4_pool_g15(
    AlocadorFn&& alocar_fn,
    const uint16_t* bf16,
    uint32_t N,
    uint32_t K,
    bool usar_delta_e8m0,
    const char* rotulo,
    uint64_t* bytes_economizados_out = nullptr
) {
    if ((K % 32u) != 0u) throw std::invalid_argument("MXFP4 requires K divisible by 32");
    const uint32_t gk = K / 32u;
    std::vector<uint8_t> u4(size_t(N) * size_t(K / 2u), 0u);
    std::vector<uint8_t> e8(size_t(N) * size_t(gk), 0u);

    for (uint32_t r = 0u; r < N; ++r) {
        const uint16_t* lin = bf16 + uint64_t(r) * K;
        for (uint32_t g = 0u; g < gk; ++g) {
            float vals[32];
            float amax = 0.0f;
            for (uint32_t j = 0u; j < 32u; ++j) {
                const float v = bf16_para_f32_g15(lin[g * 32u + j]);
                if (!std::isfinite(v)) throw std::runtime_error(std::string("non-finite BF16 weight in ") + rotulo);
                vals[j] = v;
                const float a = std::fabs(v);
                if (a > amax) amax = a;
            }
            uint8_t cod_e = 0u;
            float inv_e = 0.0f;
            if (amax > 0.0f) {
                uint32_t bm = 0u;
                std::memcpy(&bm, &amax, sizeof(uint32_t));
                const int exp_m = int((bm >> 23) & 0xFFu) - 127;
                const int exp_s = (amax > 6.0f * std::ldexp(1.0f, exp_m - 2)) ? (exp_m - 1) : (exp_m - 2);
                const int clamped = std::clamp(exp_s + 127, 0, 240);
                cod_e = static_cast<uint8_t>(clamped);
                inv_e = std::ldexp(1.0f, 127 - clamped);
            }
            e8[uint64_t(r) * gk + g] = cod_e;
            uint8_t* dst = u4.data() + uint64_t(r) * (K / 2u) + g * 16u;
            for (uint32_t b = 0u; b < 16u; ++b) {
                const uint8_t n0 = quantizar_nibble_e2m1_df2_cpu(vals[2u * b] * inv_e);
                const uint8_t n1 = quantizar_nibble_e2m1_df2_cpu(vals[2u * b + 1u] * inv_e);
                dst[b] = static_cast<uint8_t>((n0 & 0x0Fu) | ((n1 & 0x0Fu) << 4));
            }
        }
    }

    MatrizDensaGlimmer15GPU m{};
    m.linhas = N;
    m.colunas = K;
    m.dados = static_cast<uint8_t*>(alocar_fn(u4.size(), rotulo));
    copiar_h2d_exigido_g15(m.dados, u4.data(), u4.size(), rotulo);
    if (usar_delta_e8m0) {
        const auto delta = comprimir_delta_e8m0_g15_cpu(e8.data(), static_cast<uint32_t>(e8.size()));
        m.formato = FormatoMatrizGlimmer15::MXFP4DeltaE8M0;
        m.superblocos_delta = mxfp4_delta_e8m0::contar_superblocos_delta_e8m0(static_cast<uint32_t>(e8.size()));
        m.escalas_e8m0 = static_cast<uint8_t*>(alocar_fn(delta.size(), rotulo));
        copiar_h2d_exigido_g15(m.escalas_e8m0, delta.data(), delta.size(), rotulo);
        if (bytes_economizados_out != nullptr && e8.size() > delta.size()) {
            *bytes_economizados_out += (e8.size() - delta.size());
        }
    } else {
        m.formato = FormatoMatrizGlimmer15::MXFP4Bloco32;
        m.escalas_e8m0 = static_cast<uint8_t*>(alocar_fn(e8.size(), rotulo));
        copiar_h2d_exigido_g15(m.escalas_e8m0, e8.data(), e8.size(), rotulo);
    }
    return m;
}

/**
 * Valida se uma chave de tensor pertence ao contrato oficial `DFlash2DraftModel` (`81` tensores BF16 ou `153` INT4/NVFP4).
 *
 * @param nome chave completa do tensor no cabeçalho `.safetensors`
 * @return bool verdadeiro se o nome pertence ao vocabulário oficial de tensores das `5` camadas + `CandidateSelector`
 * @throws Não lança (`noexcept`).
 * @llmdoc Garante rejeição fail-loud imediata (`A6`) caso um checkpoint incorreto ou corrompido contenha chaves estranhas.
 */
inline bool tensor_dflash2_reconhecido_g15(std::string_view nome) noexcept {
    auto sufixo_matriz_ok = [](std::string_view s, std::string_view pfx) noexcept -> bool {
        if (s.size() <= pfx.size() || s.substr(0u, pfx.size()) != pfx) return false;
        const std::string_view r = s.substr(pfx.size());
        return r == ".weight" || r == ".weight_packed" || r == ".weight_scale" ||
               r == ".weight_offset" || r == ".weight_scale_2";
    };
    if (nome == "hidden_norm.weight" || nome == "norm.weight" ||
        nome == "candidate_selector.predecessor_codebook" ||
        nome == "candidate_selector.successor_codebook") {
        return true;
    }
    if (sufixo_matriz_ok(nome, "fc") || sufixo_matriz_ok(nome, "candidate_selector.hidden_projection")) {
        return true;
    }
    if (nome.size() > 9u && nome.substr(0u, 7u) == "layers." && nome[8] == '.') {
        const char d = nome[7];
        if (d < '0' || d >= char('0' + dimensoes_glimmer15::DF2_CAMADAS)) return false;
        const std::string_view r = nome.substr(9u);
        if (r == "input_layernorm.weight" || r == "post_attention_layernorm.weight" ||
            r == "attention_conv.base_kernel" || r == "mlp_conv.base_kernel" ||
            r == "self_attn.q_norm.weight" || r == "self_attn.k_norm.weight") {
            return true;
        }
        return sufixo_matriz_ok(r, "attention_conv.kernel_projection") ||
               sufixo_matriz_ok(r, "mlp_conv.kernel_projection") ||
               sufixo_matriz_ok(r, "self_attn.q_proj") ||
               sufixo_matriz_ok(r, "self_attn.k_proj") ||
               sufixo_matriz_ok(r, "self_attn.v_proj") ||
               sufixo_matriz_ok(r, "self_attn.qkv_proj") ||
               sufixo_matriz_ok(r, "self_attn.o_proj") ||
               sufixo_matriz_ok(r, "mlp.gate_proj") ||
               sufixo_matriz_ok(r, "mlp.up_proj") ||
               sufixo_matriz_ok(r, "mlp.gate_up_proj") ||
               sufixo_matriz_ok(r, "mlp.down_proj");
    }
    return false;
}

}  // namespace detalhe_safetensors_g15

/**
 * Carrega e valida no Pool Host Unificado (`alocar_pool_host_unificado`) todos os pesos do drafter oficial
 * `DFlash2DraftModel` (`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` de `153` tensores / `1,63 GiB`,
 * `meta-models/Muse-Glimmer-1.5-30B-assistant` de `81` tensores `BF16` ou `NVFP4-assistant`).
 *
 * @param pasta_df2 caminho do diretório contendo `config.json` e `model.safetensors` do drafter
 * @param aloc_seg0 sub-alocador opcional sobre os blocos pré-reservados de `128 MiB` do `Segment 0` (`2 MiB` pages)
 * @return PesosDFlash2G15GPU contêiner RAII com tensores sub-alocados em `Segment 0` (`<= 128 MiB` por tensor)
 * @throws std::runtime_error se `config.json` divergir do contrato `T = 16`, houver tensor desconhecido ou falha HIP/I/O
 * @llmdoc Quando o checkpoint é `fractional_q4` (`gs = 256`), preserva as `36` matrizes quantizadas diretamente em
 *   `FormatoMatrizGlimmer15::FractionalQ4G256` (`N16×K32Split16`, `FLAG_MATRIZ_G15_W4A16_BF16`) sem requantizar para
 *   `MXFP4`, e mantém os `45` tensores não-quantizados (`conv_proj`, `hidden_projection`, `codebooks`, `base_kernel` e
 *   normas) em `BF16` exato (`0 ULP`), quebrando os antigos superblocos de `~310/272 MiB` por tensor (`<= 126,75 MiB`)
 *   para residir `100%` nos blocos de `128 MiB` do `Segment 0`.
 */
inline PesosDFlash2G15GPU carregar_pesos_dflash2_g15(
    const std::filesystem::path& pasta_df2,
    std::shared_ptr<SubAlocadorSeg0Glimmer15> aloc_seg0 = nullptr
) {
    using namespace detalhe_safetensors_g15;
    const auto cfg_path = pasta_df2 / "config.json";
    std::ifstream fc_in(cfg_path, std::ios::binary);
    if (!fc_in) throw std::runtime_error("DFlash2 Glimmer 1.5: missing config.json in " + pasta_df2.string());
    const std::string txt((std::istreambuf_iterator<char>(fc_in)), std::istreambuf_iterator<char>());
    const auto cfg = megakernel::host_win::json::analisar(txt);

    const auto& df_cfg = cfg["dflash_config"];
    if (cfg["hidden_size"].inteiro() != dimensoes_glimmer15::OCULTO ||
        cfg["intermediate_size"].inteiro() != dimensoes_glimmer15::INTERMEDIARIO ||
        cfg["num_hidden_layers"].inteiro() != dimensoes_glimmer15::DF2_CAMADAS ||
        cfg["num_attention_heads"].inteiro() != dimensoes_glimmer15::DF2_CABECAS_Q ||
        cfg["num_key_value_heads"].inteiro() != dimensoes_glimmer15::DF2_CABECAS_KV ||
        cfg["head_dim"].inteiro() != dimensoes_glimmer15::DF2_DIM_CABECA ||
        cfg["vocab_size"].inteiro() != dimensoes_glimmer15::VOCABULARIO ||
        cfg["sliding_window"].inteiro() != dimensoes_glimmer15::JANELA_SWA ||
        (cfg.tem("num_target_layers") && cfg["num_target_layers"].inteiro() != dimensoes_glimmer15::CAMADAS) ||
        (cfg.tem("is_causal") && (cfg["is_causal"].tipo != megakernel::host_win::json::Valor::Tipo::BOOLEANO ||
                                  cfg["is_causal"].booleano != dimensoes_glimmer15::DF2_BLOCO_CAUSAL)) ||
        df_cfg["block_size"].inteiro() != dimensoes_glimmer15::DF2_BLOCO_T ||
        df_cfg["mask_token_id"].inteiro() != dimensoes_glimmer15::DF2_MASK_TOKEN_ID ||
        df_cfg["conv_kernel_size"].inteiro() != dimensoes_glimmer15::DF2_CONV_K ||
        df_cfg["conv_group_size"].inteiro() != dimensoes_glimmer15::DF2_CONV_GRUPO ||
        df_cfg["selector_rank"].inteiro() != dimensoes_glimmer15::DF2_SELETOR_RANK ||
        df_cfg["selector_top_k"].inteiro() != dimensoes_glimmer15::DF2_SELETOR_TOPK) {
        throw std::runtime_error("DFlash2 Glimmer 1.5: config.json geometry mismatch against compiled T=16 contract");
    }
    const auto& ids_alvo = df_cfg["target_layer_ids"].lista;
    if (ids_alvo.size() != size_t(dimensoes_glimmer15::DF2_NUM_TAPS)) {
        throw std::runtime_error("DFlash2 Glimmer 1.5: target_layer_ids count mismatch in config.json");
    }
    for (size_t i = 0u; i < ids_alvo.size(); ++i) {
        if (ids_alvo[i].inteiro() != dimensoes_glimmer15::DF2_CAMADAS_TAP[i]) {
            throw std::runtime_error("DFlash2 Glimmer 1.5: target_layer_ids mismatch against compiled [1,13,25,37,49] taps");
        }
    }
    if (cfg.tem("rope_parameters") && cfg["rope_parameters"].tem("rope_theta")) {
        const auto& v_theta = cfg["rope_parameters"]["rope_theta"];
        if (v_theta.tipo != megakernel::host_win::json::Valor::Tipo::NUMERO ||
            std::fabs(v_theta.numero - double(dimensoes_glimmer15::DF2_ROPE_THETA)) > 1.0) {
            throw std::runtime_error("DFlash2 Glimmer 1.5: rope_theta mismatch against compiled 500000.0 contract");
        }
    } else if (cfg.tem("rope_theta")) {
        const auto& v_theta = cfg["rope_theta"];
        if (v_theta.tipo != megakernel::host_win::json::Valor::Tipo::NUMERO ||
            std::fabs(v_theta.numero - double(dimensoes_glimmer15::DF2_ROPE_THETA)) > 1.0) {
            throw std::runtime_error("DFlash2 Glimmer 1.5: rope_theta mismatch against compiled 500000.0 contract");
        }
    }

    const auto cat = indexar_pasta_safetensors_g15(pasta_df2);
    for (const auto& [nome, _] : cat) {
        if (!tensor_dflash2_reconhecido_g15(nome)) {
            throw std::runtime_error("DFlash2 Glimmer 1.5: unrecognized tensor in checkpoint: " + nome);
        }
    }

    constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);
    constexpr uint32_t I = uint32_t(dimensoes_glimmer15::INTERMEDIARIO);
    constexpr uint32_t V = uint32_t(dimensoes_glimmer15::VOCABULARIO);

    PesosDFlash2G15GPU pesos{};
    pesos.vincular_alocador_seg0(aloc_seg0 ? std::move(aloc_seg0) : obter_alocador_seg0_ativo_g15());
    auto aloc = [&](size_t bytes, const char* ctx) -> void* { return pesos.alocar_pool(bytes, ctx); };

    auto carregar_modulo_nao_quant_ou_fallback = [&](const std::string& pfx, uint32_t N, uint32_t K) -> MatrizDensaGlimmer15GPU {
        const auto it_w = cat.find(pfx + ".weight");
        if (it_w != cat.end() && it_w->second.dtype == "BF16") {
            return subir_matriz_bf16_densa_streaming_g15(aloc, cat, pfx + ".weight", N, K);
        }
        if (cat.count(pfx + ".weight_packed") > 0u) {
            const FatiaFonteFQ4G15 fatia{pfx, N};
            return subir_fatias_fq4_streaming_g15(
                aloc, cat, std::span<const FatiaFonteFQ4G15>(&fatia, 1u), K, FLAG_MATRIZ_G15_W4A16_BF16, pfx.c_str());
        }
        const auto bf = ler_matriz_como_bf16_g15(cat, pfx, N, K);
        return quantizar_bf16_para_mxfp4_pool_g15(aloc, bf.data(), N, K, true, pfx.c_str());
    };

    auto carregar_modulo_denso_df2 = [&](std::span<const FatiaFonteFQ4G15> fatias, uint32_t K, const char* rotulo) -> MatrizDensaGlimmer15GPU {
        if (cat.count(fatias[0].prefixo + ".weight_packed") > 0u) {
            return subir_fatias_fq4_streaming_g15(aloc, cat, fatias, K, FLAG_MATRIZ_G15_W4A16_BF16, rotulo);
        }
        uint32_t n_tot = 0u;
        for (const auto& f : fatias) n_tot += f.linhas;
        std::vector<uint16_t> bf_tot(size_t(n_tot) * size_t(K));
        uint32_t desl_n = 0u;
        for (const auto& f : fatias) {
            const auto bf = ler_matriz_como_bf16_g15(cat, f.prefixo, f.linhas, K);
            std::memcpy(bf_tot.data() + size_t(desl_n) * size_t(K), bf.data(), bf.size() * sizeof(uint16_t));
            desl_n += f.linhas;
        }
        return quantizar_bf16_para_mxfp4_pool_g15(aloc, bf_tot.data(), n_tot, K, true, rotulo);
    };

    {
        const FatiaFonteFQ4G15 fatia_fc{"fc", H};
        pesos.fc = carregar_modulo_denso_df2(
            std::span<const FatiaFonteFQ4G15>(&fatia_fc, 1u), uint32_t(dimensoes_glimmer15::DF2_DIM_CONTEXTO), "df2.fc");
    }
    pesos.hidden_norm    = subir_bf16_streaming_g15(aloc, cat, "hidden_norm.weight", H);
    pesos.norm_final     = subir_bf16_streaming_g15(aloc, cat, "norm.weight", H);
    pesos.seletor_h_proj = carregar_modulo_nao_quant_ou_fallback("candidate_selector.hidden_projection", 256u, H);
    pesos.pred_codebook  = subir_bf16_streaming_g15(
        aloc, cat, "candidate_selector.predecessor_codebook", {static_cast<int64_t>(V), 256});
    pesos.succ_codebook  = subir_bf16_streaming_g15(
        aloc, cat, "candidate_selector.successor_codebook", {static_cast<int64_t>(V), 256});

    for (int c = 0; c < dimensoes_glimmer15::DF2_CAMADAS; ++c) {
        const std::string pfx = "layers." + std::to_string(c) + ".";
        auto& L = pesos.camadas[c];
        L.input_layernorm     = subir_bf16_streaming_g15(aloc, cat, pfx + "input_layernorm.weight", H);
        L.post_attn_layernorm = subir_bf16_streaming_g15(aloc, cat, pfx + "post_attention_layernorm.weight", H);
        L.attn_conv_base      = subir_bf16_streaming_g15(
            aloc, cat, pfx + "attention_conv.base_kernel", {2, 2, static_cast<int64_t>(H)});
        L.attn_conv_proj      = carregar_modulo_nao_quant_ou_fallback(pfx + "attention_conv.kernel_projection", 1664u, H);
        L.mlp_conv_base       = subir_bf16_streaming_g15(
            aloc, cat, pfx + "mlp_conv.base_kernel", {2, 2, static_cast<int64_t>(H)});
        L.mlp_conv_proj       = carregar_modulo_nao_quant_ou_fallback(pfx + "mlp_conv.kernel_projection", 1664u, H);

        const std::string rot_qkv = pfx + "self_attn.qkv_proj";
        if (cat.count(rot_qkv + ".weight") > 0u || cat.count(rot_qkv + ".weight_packed") > 0u) {
            const FatiaFonteFQ4G15 f_qkv{rot_qkv, 6144u};
            L.qkv_proj = carregar_modulo_denso_df2(std::span<const FatiaFonteFQ4G15>(&f_qkv, 1u), H, rot_qkv.c_str());
        } else {
            const std::array<FatiaFonteFQ4G15, 3> f_qkv = {{
                {pfx + "self_attn.q_proj", 4096u},
                {pfx + "self_attn.k_proj", 1024u},
                {pfx + "self_attn.v_proj", 1024u},
            }};
            L.qkv_proj = carregar_modulo_denso_df2(f_qkv, H, rot_qkv.c_str());
        }

        const std::string rot_o = pfx + "self_attn.o_proj";
        const FatiaFonteFQ4G15 f_o{rot_o, H};
        L.o_proj = carregar_modulo_denso_df2(std::span<const FatiaFonteFQ4G15>(&f_o, 1u), 4096u, rot_o.c_str());

        L.q_norm = subir_bf16_streaming_g15(aloc, cat, pfx + "self_attn.q_norm.weight", 128ull);
        L.k_norm = subir_bf16_streaming_g15(aloc, cat, pfx + "self_attn.k_norm.weight", 128ull);

        const std::string rot_gu = pfx + "mlp.gate_up_proj";
        if (cat.count(rot_gu + ".weight") > 0u || cat.count(rot_gu + ".weight_packed") > 0u) {
            const FatiaFonteFQ4G15 f_gu{rot_gu, 2u * I};
            L.gate_up_proj = carregar_modulo_denso_df2(std::span<const FatiaFonteFQ4G15>(&f_gu, 1u), H, rot_gu.c_str());
        } else {
            const std::array<FatiaFonteFQ4G15, 2> f_gu = {{
                {pfx + "mlp.gate_proj", I},
                {pfx + "mlp.up_proj", I},
            }};
            L.gate_up_proj = carregar_modulo_denso_df2(f_gu, H, rot_gu.c_str());
        }

        const std::string rot_dn = pfx + "mlp.down_proj";
        const FatiaFonteFQ4G15 f_dn{rot_dn, H};
        L.down_proj = carregar_modulo_denso_df2(std::span<const FatiaFonteFQ4G15>(&f_dn, 1u), I, rot_dn.c_str());
    }
    return pesos;
}

/**
 * Sobrecarga de `carregar_pesos_dflash2_g15` preenchendo uma instância `PesosDFlash2G15GPU` existente.
 *
 * @param pasta_df2 diretório do checkpoint do drafter `DFlash2DraftModel`
 * @param out instância destino que recebe a posse RAII dos blocos
 * @param aloc_seg0 sub-alocador opcional sobre os blocos pré-reservados de `128 MiB` do `Segment 0`
 * @return void
 * @throws std::runtime_error se a validação ou alocação falhar
 * @llmdoc Libera eventuais blocos anteriores de `out` via atribuição por movimento.
 */
inline void carregar_pesos_dflash2_g15(
    const std::filesystem::path& pasta_df2,
    PesosDFlash2G15GPU& out,
    std::shared_ptr<SubAlocadorSeg0Glimmer15> aloc_seg0 = nullptr
) {
    out = carregar_pesos_dflash2_g15(pasta_df2, std::move(aloc_seg0));
}

}  // namespace megakernel::glimmer15
