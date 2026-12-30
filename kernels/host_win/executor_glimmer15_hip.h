/**
 * Executor HIP nativo multi-arch RDNA 3.5 (`gfx1150`, `gfx1151`, `gfx1152`) das `52` camadas híbridas
 * `[Local SWA-2048 × 3, Global NoPE × 1]`, pipeline Zero-Drain `100%` NPU XDNA 2 e proponente especulativo paralelo
 * `DFlash2DraftModel` (`T = 16`: `1` âncora + `15` propostas, `δ = 0`) do Muse Glimmer 1.5 (`30B`, contexto nativo `1M`).
 *
 * Responsabilidades:
 * - gerenciar o pool dinâmico compartilhado de páginas KV globais (`13` camadas NoPE, `16` tokens/página, `6,50 KiB/token`
 *   em `FP8 E4M3` -> `131.072` tokens = `832 MiB`, `1.048.576` tokens `1M` = `6,50 GiB`) e os `39` anéis circulares fixos
 *   `SWA-2048` por vaga (`4096` slots BF16 = `156,00 MiB` fixos independentemente de `1M` de contexto, rewind `O(1)`);
 * - construir na abertura o plano de triagem de `2 bits` + `64` colunas exatas da `lm_head` (`202.048 × 6.656`),
 *   preservando `argmax` com `δ = 0` exato sob `final_logit_softcapping = 20.0f` e `output_multiplier = 1/sqrt(26)`;
 * - orquestrar o co-processamento 100% paralelo NPU XDNA 2 + GPU RDNA 3.5 em `executar_prefill_bloco` (lookahead QKV
 *   da camada `c + 1` na NPU enquanto a GPU executa a camada `c`, mais `o_proj` `4096 + 2048`, `gate_up` e `down_proj`,
 *   e `100%` na NPU em `--eco-mode` `< 40 W`);
 * - executar `DFlash2 T = 16` (`[1, 13, 25, 37, 49]` taps zero-copy + `CandidateSelector` `rank=256, top_k=16` +
 *   `IndiceLookupRolanteO1` O(1) + encadeamento GPU `0,00 ms`) seguido de `verify(M <= 16)` com aceitação `δ = 0` tanto
 *   em `T = 0` (`argmax`) quanto em `T > 0` (`Gumbel-Max` / `top_p` / `top_k` via `amostragem_espalhada_m16.h`) e
 *   `logprobs` FP64 GPU (`glimmer15_logprobs_fp64_gpu`).
 *
 * @package megakernel.host_win.glimmer15
 * @llmdoc Todos os kernels compilam para `gfx1150`, `gfx1151` e `gfx1152` com `0 B/lane` de Scratch, VGPR e SGPR spill.
 */
#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../native/gfx1151/amostragem_espalhada_m16.h"
#include "../native/gfx1151/amostragem_estocastica_m16.h"
#include "../native/gfx1151/glimmer15/atencao_hibrida_g15.h"
#include "../native/gfx1151/glimmer15/auxiliares_g15.h"
#include "../native/gfx1151/glimmer15/cabeca_softcap_g15.h"
#include "../native/gfx1151/glimmer15/dflash2_t16_g15.h"
#include "../native/gfx1151/glimmer15/gemm_denso_g15.h"
#include "../native/gfx1151/glimmer15/npu_glimmer15_e3.hip.h"
#include "../native/gfx1151/npu_e3/arbitro_npu_multiprocesso.h"
#include "../native/gfx1151/glimmer15/visao_vitg14_g15.h"
#include "../native/gfx1151/modelos/muse_glimmer_1_5.h"
#include "../native/gfx1151/topologia_wgp.h"
#include "carregador_pesos_glimmer15.h"
#include "lookup_draft.h"

namespace megakernel::host_win::glimmer15 {

/** Converte erro HIP em `std::runtime_error` explícito. */
inline void exigir_hip_g15(hipError_t err, const char* etapa) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("ExecutorGlimmer15HIP (") + etapa + "): " + hipGetErrorString(err));
    }
}

/** Confere `hipGetLastError()` imediatamente após um lançamento de kernel (`fail-loud`). */
inline void checar_lancamento_g15(const char* etapa) {
    exigir_hip_g15(hipGetLastError(), etapa);
}

/**
 * Pool compartilhado de páginas KV das `13` camadas globais NoPE (`16` tokens por página = `106.496 B`/página em FP8).
 */
class PoolPaginasKVGlobalG15HIP {
public:
    PoolPaginasKVGlobalG15HIP() = default;
    PoolPaginasKVGlobalG15HIP(const PoolPaginasKVGlobalG15HIP&) = delete;
    PoolPaginasKVGlobalG15HIP& operator=(const PoolPaginasKVGlobalG15HIP&) = delete;
    ~PoolPaginasKVGlobalG15HIP() { liberar(); }

    /** Aloca `total_paginas` (`tokens_pool / 16`) no formato `FP8_E4M3` (`6,5 KiB/tok`) ou `BF16` (`13,0 KiB/tok`). */
    void inicializar(uint32_t total_paginas, megakernel::glimmer15::FormatoKVGlobalGlimmer15 formato) {
        liberar();
        if (total_paginas == 0u) throw std::invalid_argument("PoolPaginasKVGlobalG15HIP: total_paginas must be > 0");
        formato_ = formato;
        total_paginas_ = total_paginas;
        const uint64_t bpt = (formato == megakernel::glimmer15::FormatoKVGlobalGlimmer15::FP8_E4M3)
            ? uint64_t(dimensoes_glimmer15::BYTES_KV_GLOBAL_POR_TOKEN_FP8)
            : uint64_t(dimensoes_glimmer15::BYTES_KV_GLOBAL_POR_TOKEN_BF16);
        bytes_alocados_ = uint64_t(total_paginas_) * uint64_t(dimensoes_glimmer15::PAGINA_KV_TOKENS) * bpt;
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&pool_dev_), bytes_alocados_), "global KV pool hipMalloc");
        livres_.resize(total_paginas_);
        for (uint32_t i = 0u; i < total_paginas_; ++i) {
            livres_[i] = static_cast<int32_t>(total_paginas_ - 1u - i);
        }
    }

    void liberar() noexcept {
        if (pool_dev_ != nullptr) {
            (void)hipFree(pool_dev_);
            pool_dev_ = nullptr;
        }
        livres_.clear();
        total_paginas_ = 0u;
        bytes_alocados_ = 0ull;
    }

    int32_t alocar_pagina() {
        if (livres_.empty()) {
            throw std::runtime_error("PoolPaginasKVGlobalG15HIP: global KV page pool exhausted");
        }
        const int32_t p = livres_.back();
        livres_.pop_back();
        return p;
    }

    void devolver_pagina(int32_t p) noexcept {
        if (p >= 0 && uint32_t(p) < total_paginas_) livres_.push_back(p);
    }

    uint8_t* dados_dev() const noexcept { return pool_dev_; }
    uint32_t total_paginas() const noexcept { return total_paginas_; }
    uint32_t paginas_livres() const noexcept { return static_cast<uint32_t>(livres_.size()); }
    uint64_t bytes_alocados() const noexcept { return bytes_alocados_; }
    megakernel::glimmer15::FormatoKVGlobalGlimmer15 formato() const noexcept { return formato_; }

private:
    uint8_t* pool_dev_ = nullptr;
    uint32_t total_paginas_ = 0u;
    uint64_t bytes_alocados_ = 0ull;
    megakernel::glimmer15::FormatoKVGlobalGlimmer15 formato_ = megakernel::glimmer15::FormatoKVGlobalGlimmer15::FP8_E4M3;
    std::vector<int32_t> livres_;
};

/** Estado dinâmico RAII de uma vaga de atendimento do Muse Glimmer 1.5 (até `1.048.576` tokens de contexto nativo!). */
struct EstadoVagaGlimmer15HIP {
    uint32_t contexto_max = 131072u;
    uint32_t max_paginas = 0u;
    uint32_t posicao_atual = 0u;
    uint32_t max_posicao_escrita_swa = 0u;     ///< Maior posição absoluta já gravada no anel SWA desde o último reset em 0
    uint32_t paginas_alocadas = 0u;            ///< Páginas globais fisicamente retidas por esta vaga no pool
    hipStream_t stream_exec = nullptr;

    uint16_t* anel_local_bf16 = nullptr;       ///< [39, 4096, 2, 2, 128] BF16 (156,00 MiB fixos!)
    int32_t* tabela_paginas_dev = nullptr;     ///< [max_paginas] na GPU
    std::vector<int32_t> tabela_paginas_host;  ///< espelho host para alocação/rewind O(1)

    // Cache KV SWA-2048 privado das 5 camadas do proponente DFlash2 T = 16 (quando carregado)
    std::array<uint16_t*, dimensoes_glimmer15::DF2_CAMADAS> df2_k_anel{};
    std::array<uint16_t*, dimensoes_glimmer15::DF2_CAMADAS> df2_v_anel{};
    uint16_t* buf_visao_emb = nullptr;         ///< [imagem_linhas_max, 6656] BF16

    // Prefix reuse por vaga (FNV-1a 64 bits + posição guardada)
    uint32_t prefixo_guardado_pos = 0u;
    uint64_t prefixo_guardado_fnv = 0ull;
    uint64_t prefixo_guardado_fnv_ids = 0ull;

    megakernel::amostragem::ConfigAmostragemReq amostragem{};
    IndiceLookupRolanteO1 lookup_o1{};
    megakernel::glimmer15::ControladorHistereseDFlash2G15 histerese_df2{};
    std::string ultimo_campo_logprobs{};

    EstadoVagaGlimmer15HIP() = default;
    EstadoVagaGlimmer15HIP(const EstadoVagaGlimmer15HIP&) = delete;
    EstadoVagaGlimmer15HIP& operator=(const EstadoVagaGlimmer15HIP&) = delete;
    ~EstadoVagaGlimmer15HIP() { liberar(nullptr); }

    /** Inicializa o anel SWA-2048 (`4096` slots = `156,00 MiB`), tabela de páginas até `contexto` (`<= 1.048.576`) e anel DFlash2. */
    void inicializar(uint32_t contexto, uint32_t imagem_linhas_max, bool com_dflash2) {
        if (contexto == 0u || contexto > uint32_t(dimensoes_glimmer15::CONTEXTO_MAX_NATIVO)) {
            throw std::invalid_argument("EstadoVagaGlimmer15HIP: invalid context length");
        }
        contexto_max = contexto;
        max_paginas = (contexto + uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS) - 1u) /
                      uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);
        posicao_atual = 0u;
        max_posicao_escrita_swa = 0u;
        paginas_alocadas = 0u;
        exigir_hip_g15(hipStreamCreateWithFlags(&stream_exec, hipStreamNonBlocking), "slot stream");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&anel_local_bf16), dimensoes_glimmer15::BYTES_ANEL_LOCAL_BF16),
                       "local SWA-2048 ring");
        exigir_hip_g15(hipMemsetAsync(anel_local_bf16, 0, dimensoes_glimmer15::BYTES_ANEL_LOCAL_BF16, stream_exec),
                       "zero SWA ring");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&tabela_paginas_dev), size_t(max_paginas) * sizeof(int32_t)),
                       "global KV page table");
        tabela_paginas_host.assign(max_paginas, -1);
        exigir_hip_g15(hipMemcpyAsync(tabela_paginas_dev, tabela_paginas_host.data(),
                                      size_t(max_paginas) * sizeof(int32_t), hipMemcpyHostToDevice, stream_exec),
                       "init page table");

        if (com_dflash2) {
            const size_t bytes_df2 = size_t(dimensoes_glimmer15::ANEL_SWA) *
                                     size_t(dimensoes_glimmer15::DF2_DIM_KV) * sizeof(uint16_t);
            for (int c = 0; c < dimensoes_glimmer15::DF2_CAMADAS; ++c) {
                exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&df2_k_anel[size_t(c)]), bytes_df2), "df2 k ring");
                exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&df2_v_anel[size_t(c)]), bytes_df2), "df2 v ring");
            }
        }
        if (imagem_linhas_max > 0u) {
            exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&buf_visao_emb),
                                     size_t(imagem_linhas_max) * size_t(dimensoes_glimmer15::OCULTO) * 2u),
                           "vision embeddings slot buffer");
        }
        exigir_hip_g15(hipStreamSynchronize(stream_exec), "slot init sync");
        lookup_o1.limpar();
        histerese_df2.resetar_requisicao();
    }

    /** Garante que todas as páginas globais cobrindo `[0 .. novo_fim)` estejam alocadas e sincronizadas na GPU. */
    void garantir_paginas_ate(PoolPaginasKVGlobalG15HIP& pool, uint32_t novo_fim) {
        if (novo_fim == 0u) return;
        const uint32_t pag_nec = (novo_fim + uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS) - 1u) /
                                 uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);
        if (pag_nec > max_paginas) {
            throw std::runtime_error("EstadoVagaGlimmer15HIP: sequence exceeds configured slot context");
        }
        uint32_t p_min = max_paginas, p_max = 0u;
        for (uint32_t p = 0u; p < pag_nec; ++p) {
            if (tabela_paginas_host[p] < 0) {
                tabela_paginas_host[p] = pool.alocar_pagina();
                ++paginas_alocadas;
                if (p < p_min) p_min = p;
                p_max = p + 1u;
            }
        }
        if (p_min < p_max) {
            exigir_hip_g15(hipMemcpyAsync(tabela_paginas_dev + p_min, tabela_paginas_host.data() + p_min,
                                          size_t(p_max - p_min) * sizeof(int32_t), hipMemcpyHostToDevice, stream_exec),
                           "update page table");
        }
    }

    /** Rewind O(1) para `nova_pos` (libera páginas globais excedentes e recua cursores SWA-2048 + Lookup O(1)). */
    void truncar_para(PoolPaginasKVGlobalG15HIP& pool, uint32_t nova_pos) {
        const uint32_t pag_manter = (nova_pos + uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS) - 1u) /
                                    uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);
        bool mudou = false;
        for (uint32_t p = pag_manter; p < max_paginas; ++p) {
            if (tabela_paginas_host[p] >= 0) {
                pool.devolver_pagina(tabela_paginas_host[p]);
                tabela_paginas_host[p] = -1;
                if (paginas_alocadas > 0u) --paginas_alocadas;
                mudou = true;
            }
        }
        if (mudou) {
            exigir_hip_g15(hipMemcpyAsync(tabela_paginas_dev + pag_manter, tabela_paginas_host.data() + pag_manter,
                                          size_t(max_paginas - pag_manter) * sizeof(int32_t),
                                          hipMemcpyHostToDevice, stream_exec),
                           "truncate page table");
        }
        posicao_atual = nova_pos;
        if (nova_pos == 0u) {
            max_posicao_escrita_swa = 0u;
        }
        lookup_o1.truncar_para(nova_pos);
        if (nova_pos == 0u) histerese_df2.resetar_requisicao_dflash2();
        else (void)histerese_df2.recuar_swa(static_cast<int32_t>(nova_pos));
    }

    /**
     * Verifica se a janela deslizante `SWA-2048` (`[max(0, base_reap - JANELA_SWA), base_reap)`) permanece 100% intacta
     * no anel circular físico de `ANEL_SWA = 4096` slots sem ter sido sobrescrita por tokens gerados após `base_reap`.
     */
    bool prefixo_swa_intacto(uint32_t base_reap) const noexcept {
        if (base_reap == 0u) return true;
        const uint32_t piso_janela = (base_reap > uint32_t(dimensoes_glimmer15::JANELA_SWA))
            ? (base_reap - uint32_t(dimensoes_glimmer15::JANELA_SWA))
            : 0u;
        const uint32_t teto_escrito = std::max(max_posicao_escrita_swa, base_reap);
        return (teto_escrito - piso_janela) <= uint32_t(dimensoes_glimmer15::ANEL_SWA);
    }

    /** Invalida os metadados de prefixo salvo na vaga (ex.: após despejo de páginas ou sobrescrita do anel SWA). */
    void esquecer_prefixo_guardado() noexcept {
        prefixo_guardado_pos = 0u;
        prefixo_guardado_fnv = 0ull;
        prefixo_guardado_fnv_ids = 0ull;
    }

    /** Monta a visão device do KV híbrido para os kernels `glimmer15_preparar_qkv_cache_m16` / `atencao_gqa16_wmma`. */
    megakernel::glimmer15::VisaoKVHibridoG15Dev visao_kv(const PoolPaginasKVGlobalG15HIP& pool) const noexcept {
        return megakernel::glimmer15::VisaoKVHibridoG15Dev{
            anel_local_bf16,
            pool.dados_dev(),
            tabela_paginas_dev,
            max_paginas,
            pool.formato(),
        };
    }

    void liberar(PoolPaginasKVGlobalG15HIP* pool) noexcept {
        if (pool != nullptr) {
            for (int32_t& p : tabela_paginas_host) {
                if (p >= 0) { pool->devolver_pagina(p); p = -1; }
            }
        }
        paginas_alocadas = 0u;
        max_posicao_escrita_swa = 0u;
        tabela_paginas_host.clear();
        auto lib = [](auto*& p) noexcept {
            if (p != nullptr) { (void)hipFree(p); p = nullptr; }
        };
        lib(buf_visao_emb);
        for (auto& p : df2_k_anel) lib(p);
        for (auto& p : df2_v_anel) lib(p);
        lib(tabela_paginas_dev);
        lib(anel_local_bf16);
        if (stream_exec != nullptr) {
            (void)hipStreamDestroy(stream_exec);
            stream_exec = nullptr;
        }
    }
};

/** Resultado de um passo especulativo `DFlash2 T = 16` (`1..16` tokens comprometidos com `δ = 0`). */
struct ResultadoEspeculativoG15 {
    uint32_t comprometidos = 0u;
    std::array<int32_t, dimensoes_glimmer15::DF2_BLOCO_T> ids{};
};

/**
 * Executor principal HIP + NPU XDNA 2 + `DFlash2 T = 16` do Muse Glimmer 1.5 (`30B`).
 */
class ExecutorGlimmer15HIP {
public:
    static constexpr uint32_t M_ONDA_PREFILL_PADRAO = 2048u;
    static constexpr uint32_t BLOCOS_TRIAGEM_CABECA = 80u;

    /** Constrói o executor e empacota na GPU o plano de triagem de 2 bits + 64 colunas exatas da `lm_head`. */
    explicit ExecutorGlimmer15HIP(const PesosGlimmer15GPU& pesos) : pesos_(pesos) {
        pesos_.validar_completude();
        try {
            inicializar_cabeca_2bits_();
            alocar_arena_(M_ONDA_PREFILL_PADRAO);
        } catch (...) {
            liberar_tudo_();
            throw;
        }
    }

    ExecutorGlimmer15HIP(const ExecutorGlimmer15HIP&) = delete;
    ExecutorGlimmer15HIP& operator=(const ExecutorGlimmer15HIP&) = delete;
    ~ExecutorGlimmer15HIP() { liberar_tudo_(); }

    /** Carrega o checkpoint opcional do proponente oficial `DFlash2DraftModel` (`block_size = 16`). */
    void carregar_dflash2(const std::filesystem::path& pasta_df2) {
        dflash2_ = std::make_unique<DonoPesosDFlash2G15GPU>();
        dflash2_->carregar(pasta_df2);
    }

    bool tem_dflash2() const noexcept { return dflash2_ != nullptr; }

    /** Monta a sessão Zero-Drain Double-Buffered da NPU XDNA 2 (`8` contratos `_lr_urtp`, `0,00 ms` PDI). */
    void montar_sessao_npu(const std::filesystem::path& pasta_npu, uint64_t mascara_camadas, bool modo_eco) {
        if (npu_retida_) {
            throw std::runtime_error("ExecutorGlimmer15HIP: NPU XDNA 2 is retained after a previous fatal XRT error");
        }
        modo_eco_ = modo_eco;
        std::array<megakernel::glimmer15::npu_e3::PesosCamadaNPUG15, dimensoes_glimmer15::CAMADAS> vis{};
        for (int c = 0; c < dimensoes_glimmer15::CAMADAS; ++c) {
            vis[size_t(c)] = {
                pesos_.camadas[size_t(c)].qkv_gate,
                pesos_.camadas[size_t(c)].o_proj,
                pesos_.camadas[size_t(c)].gate_up,
                pesos_.camadas[size_t(c)].down_proj,
            };
        }
        if (!sessao_npu_) {
            sessao_npu_ = std::make_unique<megakernel::glimmer15::npu_e3::SessaoNPUGlimmer15E3>();
        }
        sessao_npu_->montar(pasta_npu, vis, mascara_camadas, modo_eco);
        sessao_npu_montada_ = true;
    }

    /** Encerra a sessão XDNA 2 retornando falso apenas se houve retenção de segurança por falha ERT. */
    bool encerrar_sessao_npu() noexcept {
        sessao_npu_montada_ = false;
        if (!sessao_npu_) return !npu_retida_;
        const bool limpa = sessao_npu_->fechar();
        if (!limpa || sessao_npu_->retida_por_falha_xrt()) {
            (void)sessao_npu_.release();
            npu_retida_ = true;
            return false;
        }
        sessao_npu_.reset();
        return !npu_retida_;
    }

    /** @return uint64_t bytes de anéis/caixas XRT `host_only` registrados via `hipHostRegister`. */
    uint64_t bytes_anel_npu_registrados_hip() const noexcept {
        return (sessao_npu_ != nullptr) ? sessao_npu_->bytes_mapeados_hip() : 0ull;
    }

    /**
     * Executa o prefill de um bloco `[0 .. n_tokens)` em ondas `M <= 2048` com co-processamento 100% NPU XDNA 2 + GPU,
     * semeando a cauda `<= 2048` do anel SWA-2048 do `DFlash2 T = 16` e devolvendo o primeiro token gerado (se `eh_ultimo`).
     */
    int32_t executar_prefill_bloco(
        EstadoVagaGlimmer15HIP& vaga,
        PoolPaginasKVGlobalG15HIP& pool,
        const int32_t* ids_host,
        uint32_t n_tokens,
        bool eh_ultimo,
        const int32_t* visao_idx_host = nullptr
    ) {
        if (n_tokens == 0u) throw std::invalid_argument("executar_prefill_bloco: n_tokens must be > 0");
        if (sessao_npu_montada_ && (!sessao_npu_ || !sessao_npu_->ativa())) {
            if (sessao_npu_) sessao_npu_->relancar_se_falhou();
            throw std::runtime_error("ExecutorGlimmer15HIP: NPU XDNA 2 session is mandatory for prefill and is not active");
        }
        vaga.garantir_paginas_ate(pool, vaga.posicao_atual + n_tokens);
        vaga.lookup_o1.anexar_faixa(ids_host, ids_host + n_tokens);

        int32_t tok_saida = -1;
        for (uint32_t off = 0u; off < n_tokens;) {
            const uint32_t m_onda = std::min<uint32_t>(M_ONDA_PREFILL_PADRAO, n_tokens - off);
            const bool ultima_onda = eh_ultimo && ((off + m_onda) == n_tokens);
            if (sessao_npu_montada_ && (!sessao_npu_ || !sessao_npu_->ativa())) {
                if (sessao_npu_) sessao_npu_->relancar_se_falhou();
                throw std::runtime_error("ExecutorGlimmer15HIP: NPU XDNA 2 session aborted mid-prefill");
            }
            const bool usar_npu = (sessao_npu_ != nullptr) && sessao_npu_->ativa();
            const uint32_t tokens_arbitro_npu = (usar_npu && m_onda >= 64u)
                ? std::max<uint32_t>(m_onda, cadeia_NPU_E3::LIMIAR_TOKENS_M8B_ARBITRO_NPU)
                : 0u;
            cadeia_NPU_E3::GuardaPrefillNPUMultiprocesso guarda_npu_mp(false, tokens_arbitro_npu);
            tok_saida = executar_onda_interna_(
                vaga, pool, ids_host + off, m_onda,
                (visao_idx_host != nullptr) ? (visao_idx_host + off) : nullptr,
                ultima_onda, usar_npu);
            off += m_onda;
        }
        return tok_saida;
    }

    /** Executa um passo direto do modelo alvo (`M = 1..16`) atualizando KV híbrido, taps DFlash2 e amostragem. */
    int32_t executar_passo_alvo(
        EstadoVagaGlimmer15HIP& vaga,
        PoolPaginasKVGlobalG15HIP& pool,
        const int32_t* ids_host,
        uint32_t n_tokens,
        const int32_t* visao_idx_host = nullptr
    ) {
        if (n_tokens == 0u || n_tokens > M_ONDA_PREFILL_PADRAO) {
            throw std::invalid_argument("executar_passo_alvo: invalid n_tokens");
        }
        vaga.garantir_paginas_ate(pool, vaga.posicao_atual + n_tokens);
        vaga.lookup_o1.anexar_faixa(ids_host, ids_host + n_tokens);
        return executar_onda_interna_(vaga, pool, ids_host, n_tokens, visao_idx_host, true, false);
    }

    /**
     * Executa um passo especulativo completo `DFlash2 T = 16` (`1` âncora + até `15` propostas em paralelo, com
     * fallback automático para `IndiceLookupRolanteO1` O(1)) + verificação paralela `verify(M <= 16)` com `δ = 0`!
     */
    ResultadoEspeculativoG15 executar_verificar_dflash2_t16(
        EstadoVagaGlimmer15HIP& vaga,
        PoolPaginasKVGlobalG15HIP& pool,
        int32_t ancora_id,
        uint32_t limite_saida
    ) {
        ResultadoEspeculativoG15 res{};
        if (limite_saida == 0u) return res;
        if (limite_saida == 1u) {
            res.ids[0] = executar_passo_alvo(vaga, pool, &ancora_id, 1u, nullptr);
            res.comprometidos = 1u;
            return res;
        }

        const uint32_t pos_base = vaga.posicao_atual;
        uint32_t largura_t = std::min<uint32_t>(limite_saida, uint32_t(dimensoes_glimmer15::DF2_BLOCO_T));
        std::array<int32_t, dimensoes_glimmer15::DF2_BLOCO_T> bloco_prop{};
        bloco_prop[0] = ancora_id;
        uint32_t gamma_gerado = 0u;

        // 1) Tenta DFlash2 T = 16 na GPU (0,00 ms encadeado!) quando carregado e com contexto aquecido
        if (dflash2_ != nullptr && vaga.histerese_df2.pos_ctx_valido() > vaga.histerese_df2.pos_ctx_base()) {
            largura_t = vaga.histerese_df2.largura_bloco_recomendada(limite_saida);
            gamma_gerado = largura_t - 1u;
            propor_bloco_dflash2_gpu_(vaga, ancora_id, pos_base, largura_t);
            exigir_hip_g15(hipMemcpyAsync(bloco_prop.data(), d_ids_in_, largura_t * sizeof(int32_t),
                                          hipMemcpyDeviceToHost, vaga.stream_exec),
                           "D2H proposals mirror");
            exigir_hip_g15(hipStreamSynchronize(vaga.stream_exec), "sync proposals");
        } else {
            // 2) Fallback zero-custo: Prompt Lookup N-gram O(1) (< 0,25 us CPU, lookup_draft.h)
            const uint32_t k_des = std::min<uint32_t>(limite_saida - 1u, uint32_t(LOOKUP_MAX_PROPOSTAS));
            if (k_des > 0u) {
                const auto lk = vaga.lookup_o1.consultar(ancora_id, static_cast<int32_t>(k_des),
                                                         3, 16, dimensoes_glimmer15::VOCABULARIO);
                if (lk.encontrou && lk.quantidade > 0) {
                    gamma_gerado = static_cast<uint32_t>(lk.quantidade);
                    for (uint32_t j = 0u; j < gamma_gerado; ++j) bloco_prop[j + 1u] = lk.propostas[j];
                }
            }
            largura_t = 1u + gamma_gerado;
        }

        if (gamma_gerado == 0u) {
            res.ids[0] = executar_passo_alvo(vaga, pool, &ancora_id, 1u, nullptr);
            res.comprometidos = 1u;
            return res;
        }

        // 3) Verify paralelo exato M = largura_t (<= 16) no modelo alvo!
        vaga.garantir_paginas_ate(pool, pos_base + largura_t);
        std::array<int32_t, dimensoes_glimmer15::DF2_BLOCO_T> escolhidos_alvo{};
        executar_verify_bloco_m16_(vaga, pool, bloco_prop.data(), largura_t, escolhidos_alvo.data());

        // 4) Regra de aceitação δ = 0 (exata tanto para T=0 argmax quanto para T>0 Gumbel-Max!):
        //    proposta bloco_prop[j+1] é aceita sse bloco_prop[j+1] == escolhidos_alvo[j] (e o anterior não foi EOS/EOT).
        uint32_t aceitos = 0u;
        for (uint32_t j = 0u; j < largura_t; ++j) {
            const int32_t tok_alvo = escolhidos_alvo[j];
            res.ids[aceitos++] = tok_alvo;
            if (aceitos >= limite_saida || dimensoes_glimmer15::eh_token_fim_glimmer15(tok_alvo)) {
                break;
            }
            if ((j + 1u) >= largura_t || bloco_prop[j + 1u] != tok_alvo) {
                break;
            }
        }

        // 5) Commit dos tokens aceitos no histórico/KV (rewind O(1) das posições rejeitadas!):
        //    Injeta os taps DFlash2 [pos_base .. pos_base + entradas_validas) ANTES de `truncar_para` para preservar
        //    `[pos_ctx_base_, pos_base + entradas_validas)` e os contadores de histerese/cooldown, e sincroniza
        //    `vaga.stream_exec` para impedir corrida nos buffers temporários `d_taps_passo_`/`d_df2_*` em `mtp_lote` multi-vaga!
        const uint32_t entradas_validas = aceitos;  // pos_base .. pos_base + aceitos - 1 têm KV 100% causal válido!
        if (dflash2_ != nullptr) {
            injetar_taps_dflash2_gpu_(vaga, d_taps_passo_, pos_base, entradas_validas);
            vaga.histerese_df2.registrar_comprometidos(aceitos);
        }
        vaga.truncar_para(pool, pos_base + entradas_validas);
        vaga.lookup_o1.anexar(ancora_id);
        for (uint32_t k = 0u; k + 1u < aceitos; ++k) vaga.lookup_o1.anexar(res.ids[k]);
        exigir_hip_g15(hipStreamSynchronize(vaga.stream_exec), "sync speculative verify/taps step");

        res.comprometidos = aceitos;
        return res;
    }

    /** Executa um passo em lote coordenado entre `1..4` vagas ativas. */
    void executar_passo_conjunto(
        PoolPaginasKVGlobalG15HIP& pool,
        std::span<EstadoVagaGlimmer15HIP*> vagas,
        std::span<const int32_t> ancoras,
        std::span<const uint32_t> limites,
        std::span<ResultadoEspeculativoG15> saidas
    ) {
        for (size_t i = 0u; i < vagas.size(); ++i) {
            saidas[i] = executar_verificar_dflash2_t16(*vagas[i], pool, ancoras[i], limites[i]);
        }
    }

private:
    const PesosGlimmer15GPU& pesos_;
    std::unique_ptr<megakernel::glimmer15::npu_e3::SessaoNPUGlimmer15E3> sessao_npu_;
    std::unique_ptr<DonoPesosDFlash2G15GPU> dflash2_;
    bool modo_eco_ = false;
    bool npu_retida_ = false;

    // Plano de triagem 2-bit + 64 colunas exatas da lm_head
    megakernel::glimmer15::MapaColunasCabecaG15* d_mapa_cabeca_ = nullptr;
    uint32_t* d_plano_2b_ = nullptr;
    int8_t* d_exatas_i8_ = nullptr;
    megakernel::glimmer15::MetaLinhaCabecaG15* d_meta_cabeca_ = nullptr;

    // Arena de trabalho GPU (dimensionada para M <= 2048)
    uint32_t cap_arena_m_ = 0u;
    int32_t* d_ids_in_ = nullptr;
    int32_t* d_vis_idx_ = nullptr;
    uint16_t* d_residual_ = nullptr;
    uint16_t* d_norm_ = nullptr;
    uint16_t* d_qkv_gate_ = nullptr;
    uint16_t* d_qkv_lookahead_ = nullptr;
    uint16_t* d_q_norm_ = nullptr;
    uint16_t* d_attn_out_ = nullptr;
    uint16_t* d_sub_out_ = nullptr;
    uint16_t* d_gate_up_ = nullptr;
    uint16_t* d_swiglu_ = nullptr;

    // Buffers da cabeça (M <= 16)
    float* d_x_exatas_ = nullptr;
    uint16_t* d_x_rem_ = nullptr;
    float* d_norma_rem_ = nullptr;
    float* d_cotas_2b_ = nullptr;
    float* d_melhor_est_val_ = nullptr;
    int32_t* d_melhor_est_id_ = nullptr;
    float* d_corte_exato_ = nullptr;
    int32_t* d_id_lider_ = nullptr;
    float* d_parc_val_ = nullptr;
    int32_t* d_parc_id_ = nullptr;
    int32_t* d_argmax_out_ = nullptr;
    float* d_logits_f32_ = nullptr;
    megakernel::amostragem::ParamAmostragemDev* d_param_amost_ = nullptr;
    megakernel::amostragem::EstadoSorteio* d_estado_sorteio_ = nullptr;
    uint32_t* d_lista_sorteio_ = nullptr;
    int32_t* d_logprobs_ids_ = nullptr;
    double* d_logprobs_vals_ = nullptr;

    // Buffers dedicados de taps e rascunho DFlash2 T = 16
    uint16_t* d_taps_passo_ = nullptr;     ///< [16, 33280] BF16
    uint16_t* d_taps_prefill_ = nullptr;   ///< [2048, 33280] BF16
    uint16_t* d_df2_ctx_h_ = nullptr;      ///< [2048, 6656] BF16
    uint16_t* d_df2_k_tmp_ = nullptr;      ///< [2048, 1024] BF16
    uint16_t* d_df2_v_tmp_ = nullptr;      ///< [2048, 1024] BF16
    uint16_t* d_df2_conv_ = nullptr;       ///< [16, 1664] BF16
    uint16_t* d_df2_q_ = nullptr;          ///< [16, 4096] BF16
    uint16_t* d_df2_sel_h_ = nullptr;      ///< [16, 256] BF16

    void inicializar_cabeca_2bits_() {
        using namespace megakernel::glimmer15;
        const auto mapa_h = construir_mapa_colunas_cabeca_g15();
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_mapa_cabeca_), sizeof(MapaColunasCabecaG15)), "mapa_cab");
        exigir_hip_g15(hipMemcpy(d_mapa_cabeca_, &mapa_h, sizeof(MapaColunasCabecaG15), hipMemcpyHostToDevice), "H2D mapa_cab");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_plano_2b_),
                                 size_t(G15_VOCAB) * G15_PALAVRAS_2B_LINHA * sizeof(uint32_t)),
                       "plano_2b");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_exatas_i8_), size_t(G15_VOCAB) * G15_EXATAS), "exatas_i8");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_meta_cabeca_),
                                 size_t(G15_VOCAB) * sizeof(MetaLinhaCabecaG15)),
                       "meta_cabeca");

        hipLaunchKernelGGL(glimmer15_empacotar_plano_2bits_cabeca, dim3(G15_VOCAB), dim3(256u), 0u, nullptr,
                           pesos_.lm_head_bf16, pesos_.lm_head, d_mapa_cabeca_,
                           d_plano_2b_, d_exatas_i8_, d_meta_cabeca_);
        checar_lancamento_g15("glimmer15_empacotar_plano_2bits_cabeca");
        exigir_hip_g15(hipDeviceSynchronize(), "empacotar_plano_2bits_cabeca");
    }

    void alocar_arena_(uint32_t m_max) {
        using namespace megakernel::glimmer15;
        cap_arena_m_ = m_max;
        constexpr size_t H = size_t(dimensoes_glimmer15::OCULTO);
        constexpr size_t I = size_t(dimensoes_glimmer15::INTERMEDIARIO);
        constexpr size_t QKVG = size_t(dimensoes_glimmer15::DIM_QKV_GATE);
        constexpr size_t M16 = size_t(dimensoes_glimmer15::DF2_BLOCO_T);

        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_ids_in_), size_t(m_max) * sizeof(int32_t)), "d_ids_in");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_vis_idx_), size_t(m_max) * sizeof(int32_t)), "d_vis_idx");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_residual_), size_t(m_max) * H * 2u), "d_residual");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_norm_), size_t(m_max) * H * 2u), "d_norm");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_qkv_gate_), size_t(m_max) * QKVG * 2u), "d_qkv_gate");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_qkv_lookahead_), size_t(m_max) * QKVG * 2u), "d_qkv_lookahead");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_q_norm_), size_t(m_max) * 4096u * 2u), "d_q_norm");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_attn_out_), size_t(m_max) * 4096u * 2u), "d_attn_out");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_sub_out_), size_t(m_max) * H * 2u), "d_sub_out");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_gate_up_), size_t(m_max) * 2u * I * 2u), "d_gate_up");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_swiglu_), size_t(m_max) * I * 2u), "d_swiglu");

        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_x_exatas_), M16 * G15_EXATAS * sizeof(float)), "d_x_exatas");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_x_rem_), M16 * G15_NAO_EXATAS * 2u), "d_x_rem");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_norma_rem_), M16 * sizeof(float)), "d_norma_rem");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_cotas_2b_), M16 * G15_VOCAB * sizeof(float)), "d_cotas_2b");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_melhor_est_val_), M16 * BLOCOS_TRIAGEM_CABECA * sizeof(float)),
                       "d_melhor_est_val");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_melhor_est_id_), M16 * BLOCOS_TRIAGEM_CABECA * sizeof(int32_t)),
                       "d_melhor_est_id");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_corte_exato_), M16 * sizeof(float)), "d_corte_exato");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_id_lider_), M16 * sizeof(int32_t)), "d_id_lider");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_parc_val_), M16 * BLOCOS_TRIAGEM_CABECA * sizeof(float)),
                       "d_parc_val");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_parc_id_), M16 * BLOCOS_TRIAGEM_CABECA * sizeof(int32_t)),
                       "d_parc_id");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_argmax_out_), M16 * sizeof(int32_t)), "d_argmax_out");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_logits_f32_), M16 * G15_VOCAB * sizeof(float)), "d_logits_f32");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_param_amost_), sizeof(megakernel::amostragem::ParamAmostragemDev)),
                       "d_param_amost");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_estado_sorteio_),
                                 M16 * sizeof(megakernel::amostragem::EstadoSorteio)),
                       "d_estado_sorteio");
        exigir_hip_g15(hipMemset(d_estado_sorteio_, 0, M16 * sizeof(megakernel::amostragem::EstadoSorteio)), "zero_sorteio");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_lista_sorteio_),
                                 M16 * G15_VOCAB * sizeof(uint32_t)),
                       "d_lista_sorteio");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_logprobs_ids_), 24u * sizeof(int32_t)), "d_lp_ids");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_logprobs_vals_), 24u * sizeof(double)), "d_lp_vals");

        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_taps_passo_),
                                 M16 * size_t(dimensoes_glimmer15::DF2_DIM_CONTEXTO) * 2u),
                       "d_taps_passo");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_taps_prefill_),
                                 size_t(dimensoes_glimmer15::JANELA_SWA) * size_t(dimensoes_glimmer15::DF2_DIM_CONTEXTO) * 2u),
                       "d_taps_prefill");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_df2_ctx_h_),
                                 size_t(dimensoes_glimmer15::JANELA_SWA) * H * 2u),
                       "d_df2_ctx_h");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_df2_k_tmp_),
                                 size_t(dimensoes_glimmer15::JANELA_SWA) * 1024u * 2u),
                       "d_df2_k_tmp");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_df2_v_tmp_),
                                 size_t(dimensoes_glimmer15::JANELA_SWA) * 1024u * 2u),
                       "d_df2_v_tmp");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_df2_conv_), M16 * 1664u * 2u), "d_df2_conv");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_df2_q_), M16 * 4096u * 2u), "d_df2_q");
        exigir_hip_g15(hipMalloc(reinterpret_cast<void**>(&d_df2_sel_h_), M16 * 256u * 2u), "d_df2_sel_h");
    }

    /** Executa o tronco completo de 52 camadas sobre `m_tokens` (`1 .. 2048`) com pipeline NPU+GPU e captura de taps. */
    void executar_tronco_52_camadas_(
        EstadoVagaGlimmer15HIP& vaga,
        PoolPaginasKVGlobalG15HIP& pool,
        uint32_t m_tokens,
        uint32_t pos_ini,
        bool usar_visao,
        bool usar_npu,
        uint16_t* taps_destino,
        uint32_t desl_tap,
        uint32_t max_tap,
        bool precisa_residual_final = true
    ) {
        using namespace megakernel::glimmer15;
        hipStream_t st = vaga.stream_exec;
        constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);
        constexpr uint32_t I = uint32_t(dimensoes_glimmer15::INTERMEDIARIO);
        constexpr uint32_t QKVG = uint32_t(dimensoes_glimmer15::DIM_QKV_GATE);

        // 1) Embedding + MuseGlimmerTextNormedEmbedding (eps = 1e-5, sem escala)
        hipLaunchKernelGGL(glimmer15_embedding_norm_m16, dim3(m_tokens), dim3(256u), 0u, st,
                           pesos_.embed_tokens_bf16, pesos_.embed_tokens.dados, pesos_.embed_tokens.escalas_f32,
                           d_ids_in_, d_residual_, m_tokens, /*aplicar_embed_norm=*/true,
                           usar_visao ? vaga.buf_visao_emb : nullptr, usar_visao ? d_vis_idx_ : nullptr);
        checar_lancamento_g15("glimmer15_embedding_norm_m16");

        const auto kv_dev = vaga.visao_kv(pool);
        const bool npu_onda = usar_npu && (sessao_npu_ != nullptr) && sessao_npu_->ativa() && (m_tokens >= 64u);

        bool tem_lookahead_c = false;
        npu_e3::TicketNPUG15 ticket_lookahead{};

        for (int c = 0; c < dimensoes_glimmer15::CAMADAS; ++c) {
            const auto& L = pesos_.camadas[size_t(c)];
            const auto& desc = dimensoes_glimmer15::TABELA_CAMADAS[size_t(c)];
            const bool eh_glob = (desc.tipo == dimensoes_glimmer15::TipoAtencaoGlimmer15::GLOBAL_NOPE);
            const uint32_t idx_sub = static_cast<uint32_t>(eh_glob ? desc.indice_global : desc.indice_local);
            const bool ultima_so_kv = !precisa_residual_final && ((c + 1) == dimensoes_glimmer15::CAMADAS);

            // Se não houve lookahead pré-disparado para c, normaliza e projeta qkv_gate agora:
            if (tem_lookahead_c) {
                sessao_npu_->consumir_ticket(ticket_lookahead, d_qkv_lookahead_, m_tokens, QKVG, 0u, false, st);
                std::swap(d_qkv_gate_, d_qkv_lookahead_);
                tem_lookahead_c = false;
            } else {
                hipLaunchKernelGGL(glimmer15_rmsnorm_centrada_m16, dim3(m_tokens), dim3(256u), 0u, st,
                                   d_residual_, L.input_layernorm, d_norm_, m_tokens, dimensoes_glimmer15::RMS_NORM_EPS);
                checar_lancamento_g15("glimmer15_rmsnorm_centrada_m16(input)");
                if (ultima_so_kv) {
                    // Onda intermediária na camada 51 (Global NoPE, sem tap DFlash2): projeta apenas K|V [8192..8704).
                    lancar_projecao_densa_fatiada_g15(
                        L.qkv_gate, d_norm_, d_qkv_gate_, m_tokens, H, QKVG, 8192u, 512u, 0u, H, 8192u, false, st);
                } else if (npu_onda && sessao_npu_->tem_lookahead_qkv(uint32_t(c))) {
                    const auto tk = sessao_npu_->enfileirar_lookahead_qkv(uint32_t(c), d_norm_, H, m_tokens, st, true);
                    lancar_projecao_densa_fatiada_g15(
                        L.qkv_gate, d_norm_, d_qkv_gate_, m_tokens, H, QKVG, 2048u, QKVG - 2048u, 0u, H, 2048u, false, st);
                    sessao_npu_->consumir_ticket(tk, d_qkv_gate_, m_tokens, QKVG, 0u, false, st);
                } else {
                    lancar_projecao_densa_integral_g15(L.qkv_gate, d_norm_, d_qkv_gate_, m_tokens, st, false);
                }
            }

            // Atenção Híbrida GQA 16:1 WMMA 16x16x16 + porta sigmoid(gate)
            hipLaunchKernelGGL(glimmer15_preparar_qkv_cache_m16, dim3(34u, m_tokens), dim3(64u), 0u, st,
                               d_qkv_gate_, d_q_norm_, kv_dev, m_tokens, pos_ini, eh_glob, idx_sub);
            checar_lancamento_g15("glimmer15_preparar_qkv_cache_m16");
            if (ultima_so_kv) {
                break;
            }
            hipLaunchKernelGGL(glimmer15_atencao_gqa16_wmma_m16, dim3(2u, m_tokens), dim3(128u), 0u, st,
                               d_q_norm_, d_qkv_gate_, kv_dev, d_attn_out_, m_tokens, pos_ini, eh_glob, idx_sub);
            checar_lancamento_g15("glimmer15_atencao_gqa16_wmma_m16");

            // Saída densa o_proj (4096 -> 6656): 4096 + 2048 = 6144 canais na NPU + 512 canais na GPU (ou 100% NPU em eco-mode!)
            if (npu_onda && sessao_npu_->tem_oproj(uint32_t(c))) {
                const auto tk0 = sessao_npu_->enfileirar_oproj_faixa(uint32_t(c), false, d_attn_out_, 4096u, m_tokens, st, true);
                const auto tk1 = sessao_npu_->enfileirar_oproj_faixa(uint32_t(c), true,  d_attn_out_, 4096u, m_tokens, st, true);
                if (modo_eco_) {
                    const auto tk2 = sessao_npu_->enfileirar_oproj_cauda_eco(uint32_t(c), d_attn_out_, 4096u, m_tokens, st, true);
                    sessao_npu_->consumir_ticket(tk0, d_sub_out_, m_tokens, H, 0u,    false, st);
                    sessao_npu_->consumir_ticket(tk1, d_sub_out_, m_tokens, H, 4096u, false, st);
                    sessao_npu_->consumir_ticket(tk2, d_sub_out_, m_tokens, H, 6144u, false, st);
                } else {
                    lancar_projecao_densa_fatiada_g15(
                        L.o_proj, d_attn_out_, d_sub_out_, m_tokens, 4096u, H, 6144u, 512u, 0u, 4096u, 6144u, false, st);
                    sessao_npu_->consumir_ticket(tk0, d_sub_out_, m_tokens, H, 0u,    false, st);
                    sessao_npu_->consumir_ticket(tk1, d_sub_out_, m_tokens, H, 4096u, false, st);
                }
            } else {
                lancar_projecao_densa_integral_g15(L.o_proj, d_attn_out_, d_sub_out_, m_tokens, st, false);
            }

            // post_attention_layernorm (centrada, eps = 1e-8) + residual
            hipLaunchKernelGGL(glimmer15_post_norm_residual_m16, dim3(m_tokens), dim3(256u), 0u, st,
                               d_sub_out_, L.post_attention_layernorm, d_residual_, m_tokens,
                               dimensoes_glimmer15::POST_NORM_EPS,
                               static_cast<uint16_t*>(nullptr), -1, 0u, 0u);
            checar_lancamento_g15("glimmer15_post_norm_residual_m16(attn)");

            // FFN SwiGLU Densa (6656 -> 2*19968 -> 6656) em co-processamento 100% NPU + 100% GPU!
            hipLaunchKernelGGL(glimmer15_rmsnorm_centrada_m16, dim3(m_tokens), dim3(256u), 0u, st,
                               d_residual_, L.pre_feedforward_layernorm, d_norm_, m_tokens,
                               dimensoes_glimmer15::RMS_NORM_EPS);
            checar_lancamento_g15("glimmer15_rmsnorm_centrada_m16(pre_ffn)");

            if (npu_onda && sessao_npu_->tem_ffn_gate_up(uint32_t(c))) {
                const auto tk_gu = sessao_npu_->enfileirar_ffn_gate_up(uint32_t(c), d_norm_, H, m_tokens, st, true);
                lancar_projecao_densa_fatiada_g15(
                    L.gate_up, d_norm_, d_gate_up_, m_tokens, H, 2u * I, 2048u, 2u * I - 2048u, 0u, H, 2048u, false, st);
                sessao_npu_->consumir_ticket(tk_gu, d_gate_up_, m_tokens, 2u * I, 0u, false, st);
            } else {
                lancar_projecao_densa_integral_g15(L.gate_up, d_norm_, d_gate_up_, m_tokens, st, false);
            }

            hipLaunchKernelGGL(glimmer15_swiglu_m16, dim3((I + 255u) / 256u, m_tokens), dim3(256u), 0u, st,
                               d_gate_up_, d_gate_up_ + I, d_swiglu_, m_tokens, I, 2u * I);
            checar_lancamento_g15("glimmer15_swiglu_m16");

            if (npu_onda && sessao_npu_->tem_ffn_down(uint32_t(c))) {
                const auto tk_dn = sessao_npu_->enfileirar_ffn_down_k4096(uint32_t(c), d_swiglu_, I, m_tokens, st, true);
                // GPU calcula todas as 6656 linhas para K=[4096..19968) + linhas [4096..6656) para K=[0..4096) em paralelo com a NPU!
                lancar_projecao_densa_fatiada_g15(
                    L.down_proj, d_swiglu_, d_sub_out_, m_tokens, I, H, 0u, H, 4096u, I - 4096u, 0u, false, st);
                lancar_projecao_densa_fatiada_g15(
                    L.down_proj, d_swiglu_, d_sub_out_, m_tokens, I, H, 4096u, H - 4096u, 0u, 4096u, 4096u, true, st);
                sessao_npu_->consumir_ticket(tk_dn, d_sub_out_, m_tokens, H, 0u, /*acumular=*/true, st);
            } else {
                lancar_projecao_densa_integral_g15(L.down_proj, d_swiglu_, d_sub_out_, m_tokens, st, false);
            }

            // post_feedforward_layernorm (centrada, eps = 1e-8) + residual + captura zero-copy dos 5 taps [1,13,25,37,49]
            hipLaunchKernelGGL(glimmer15_post_norm_residual_m16, dim3(m_tokens), dim3(256u), 0u, st,
                               d_sub_out_, L.post_feedforward_layernorm, d_residual_, m_tokens,
                               dimensoes_glimmer15::POST_NORM_EPS,
                               taps_destino, int32_t(desc.indice_tap_df2), desl_tap, max_tap);
            checar_lancamento_g15("glimmer15_post_norm_residual_m16(ffn)");

            // Dispara lookahead QKV da camada c + 1 na NPU imediatamente após atualizar d_residual_!
            const bool prox_so_kv = !precisa_residual_final && ((c + 2) == dimensoes_glimmer15::CAMADAS);
            if (npu_onda && !prox_so_kv && (c + 1) < dimensoes_glimmer15::CAMADAS &&
                sessao_npu_->tem_lookahead_qkv(uint32_t(c + 1))) {
                const auto& L_prox = pesos_.camadas[size_t(c + 1)];
                hipLaunchKernelGGL(glimmer15_rmsnorm_centrada_m16, dim3(m_tokens), dim3(256u), 0u, st,
                                   d_residual_, L_prox.input_layernorm, d_norm_, m_tokens,
                                   dimensoes_glimmer15::RMS_NORM_EPS);
                checar_lancamento_g15("glimmer15_rmsnorm_centrada_m16(lookahead)");
                ticket_lookahead = sessao_npu_->enfileirar_lookahead_qkv(uint32_t(c + 1), d_norm_, H, m_tokens, st, true);
                lancar_projecao_densa_fatiada_g15(
                    L_prox.qkv_gate, d_norm_, d_qkv_lookahead_, m_tokens, H, QKVG, 2048u, QKVG - 2048u, 0u, H, 2048u,
                    false, st);
                tem_lookahead_c = true;
            }
        }
    }

    /** Avalia a cabeça `lm_head` (`T=0` via triagem 2-bit `δ = 0`; `T>0` / `logprobs` via softcap `20.0` + Gumbel/FP64). */
    void amostrar_posicoes_finais_(
        EstadoVagaGlimmer15HIP& vaga,
        const uint16_t* h_pos_norm,
        uint32_t n_pos,
        uint32_t pos_abs_primeira,
        int32_t* escolhidos_host_out
    ) {
        using namespace megakernel::glimmer15;
        hipStream_t st = vaga.stream_exec;
        vaga.ultimo_campo_logprobs.clear();

        const bool estocastico = vaga.amostragem.ativa();
        const uint32_t k_lp = vaga.amostragem.logprobs;

        if (!estocastico) {
            // Triagem determinística de 2 bits + Cauchy-Schwarz (fator_cota = 1.0f -> 100% δ = 0!) + refino exato
            hipLaunchKernelGGL(glimmer15_preparar_x_triagem_m16, dim3(n_pos), dim3(256u), 0u, st,
                               h_pos_norm, d_mapa_cabeca_, d_x_exatas_, d_x_rem_, d_norma_rem_, n_pos);
            checar_lancamento_g15("glimmer15_preparar_x_triagem_m16");
            hipLaunchKernelGGL(glimmer15_cabeca_triagem_2b_m16, dim3(BLOCOS_TRIAGEM_CABECA, n_pos), dim3(256u), 0u, st,
                               d_plano_2b_, d_exatas_i8_, d_meta_cabeca_, d_x_exatas_, d_x_rem_, d_norma_rem_,
                               d_cotas_2b_, d_melhor_est_val_, d_melhor_est_id_, n_pos, /*fator_cota=*/1.0f);
            checar_lancamento_g15("glimmer15_cabeca_triagem_2b_m16");
            hipLaunchKernelGGL(glimmer15_cabeca_corte_lider_m16, dim3(n_pos), dim3(32u), 0u, st,
                               pesos_.lm_head_bf16, pesos_.lm_head, h_pos_norm,
                               d_melhor_est_val_, d_melhor_est_id_, BLOCOS_TRIAGEM_CABECA,
                               d_corte_exato_, d_id_lider_, n_pos);
            checar_lancamento_g15("glimmer15_cabeca_corte_lider_m16");
            hipLaunchKernelGGL(glimmer15_cabeca_refino_exato_m16, dim3(BLOCOS_TRIAGEM_CABECA, n_pos), dim3(256u), 0u, st,
                               pesos_.lm_head_bf16, pesos_.lm_head, h_pos_norm,
                               d_cotas_2b_, d_corte_exato_, d_id_lider_, d_parc_val_, d_parc_id_, n_pos);
            checar_lancamento_g15("glimmer15_cabeca_refino_exato_m16");
            hipLaunchKernelGGL(glimmer15_cabeca_reduzir_argmax_m16, dim3(n_pos), dim3(64u), 0u, st,
                               d_parc_val_, d_parc_id_, BLOCOS_TRIAGEM_CABECA, d_argmax_out_, n_pos);
            checar_lancamento_g15("glimmer15_cabeca_reduzir_argmax_m16");

            if (k_lp > 0u) {
                hipLaunchKernelGGL(glimmer15_cabeca_logits_softcap_f32_m16,
                                   dim3((G15_VOCAB + 7u) / 8u, 1u), dim3(256u), 0u, st,
                                   pesos_.lm_head_bf16, pesos_.lm_head,
                                   h_pos_norm + uint64_t(n_pos - 1u) * G15_OCULTO, d_logits_f32_, 1u);
                checar_lancamento_g15("glimmer15_cabeca_logits_softcap_f32_m16(lp)");
            }
        } else {
            // Amostragem estocástica (T > 0, Gumbel-Max, top_p, top_k) sobre logits exatos pós-softcap 20.0!
            hipLaunchKernelGGL(glimmer15_cabeca_logits_softcap_f32_m16,
                               dim3((G15_VOCAB + 7u) / 8u, n_pos), dim3(256u), 0u, st,
                               pesos_.lm_head_bf16, pesos_.lm_head, h_pos_norm, d_logits_f32_, n_pos);
            checar_lancamento_g15("glimmer15_cabeca_logits_softcap_f32_m16(stoch)");

            const auto param_h = megakernel::amostragem::montar_param_amostragem(vaga.amostragem, pos_abs_primeira);
            exigir_hip_g15(hipMemcpyAsync(d_param_amost_, &param_h, sizeof(param_h), hipMemcpyHostToDevice, st),
                           "H2D sampling params");
            megakernel::amostragem::LinhasSorteio linhas{};
            linhas.acrescentar(d_param_amost_, n_pos);
            megakernel::amostragem::lancar_sorteio<G15_VOCAB>(
                d_logits_f32_, linhas, d_estado_sorteio_, d_lista_sorteio_, d_argmax_out_, st,
                [](const char* etapa) { exigir_hip_g15(hipGetLastError(), etapa); });
        }

        exigir_hip_g15(hipMemcpyAsync(escolhidos_host_out, d_argmax_out_, size_t(n_pos) * sizeof(int32_t),
                                      hipMemcpyDeviceToHost, st),
                       "D2H sampled tokens");
        exigir_hip_g15(hipStreamSynchronize(st), "sync sampled tokens");

        for (uint32_t i = 0u; i < n_pos; ++i) {
            if (escolhidos_host_out[i] < 0 || escolhidos_host_out[i] >= dimensoes_glimmer15::VOCABULARIO) {
                throw std::runtime_error("ExecutorGlimmer15HIP: non-finite logits or out-of-range sampled token");
            }
        }

        if (k_lp > 0u) {
            const uint32_t k_ef = std::min<uint32_t>(k_lp, megakernel::amostragem::LOGPROBS_MAXIMO);
            const float* base_lp = estocastico ? (d_logits_f32_ + uint64_t(n_pos - 1u) * G15_VOCAB) : d_logits_f32_;
            const int32_t esc_fin = escolhidos_host_out[n_pos - 1u];
            hipLaunchKernelGGL(glimmer15_logprobs_fp64_gpu, dim3(1u), dim3(256u), 0u, st,
                               base_lp, esc_fin, k_ef, d_logprobs_ids_, d_logprobs_vals_);
            checar_lancamento_g15("glimmer15_logprobs_fp64_gpu");
            std::array<int32_t, 24> ids_lp{};
            std::array<double, 24> vals_lp{};
            exigir_hip_g15(hipMemcpyAsync(ids_lp.data(), d_logprobs_ids_, (k_ef + 1u) * sizeof(int32_t),
                                          hipMemcpyDeviceToHost, st),
                           "D2H logprobs ids");
            exigir_hip_g15(hipMemcpyAsync(vals_lp.data(), d_logprobs_vals_, (k_ef + 1u) * sizeof(double),
                                          hipMemcpyDeviceToHost, st),
                           "D2H logprobs vals");
            exigir_hip_g15(hipStreamSynchronize(st), "sync logprobs");
            if (ids_lp[0] < 0 || !std::isfinite(vals_lp[0])) {
                throw std::runtime_error("ExecutorGlimmer15HIP: non-finite FP64 logprobs on GPU");
            }
            std::string campo = " logprobs=";
            for (uint32_t r = 0u; r <= k_ef; ++r) {
                if (r > 0u) campo += ',';
                char buf[48];
                std::snprintf(buf, sizeof(buf), "%d:%.9g", ids_lp[r], vals_lp[r]);
                campo += buf;
            }
            vaga.ultimo_campo_logprobs = std::move(campo);
        }
    }

    /** Executa uma onda `m_onda` (`<= 2048`) e, se `amostrar_ultimo == true`, devolve o token da última posição. */
    int32_t executar_onda_interna_(
        EstadoVagaGlimmer15HIP& vaga,
        PoolPaginasKVGlobalG15HIP& pool,
        const int32_t* ids_host,
        uint32_t m_onda,
        const int32_t* vis_idx_host,
        bool amostrar_ultimo,
        bool usar_npu
    ) {
        using namespace megakernel::glimmer15;
        hipStream_t st = vaga.stream_exec;
        const uint32_t pos_ini = vaga.posicao_atual;

        exigir_hip_g15(hipMemcpyAsync(d_ids_in_, ids_host, size_t(m_onda) * sizeof(int32_t), hipMemcpyHostToDevice, st),
                       "H2D ids_in");
        const bool tem_vis = (vis_idx_host != nullptr && vaga.buf_visao_emb != nullptr);
        if (tem_vis) {
            exigir_hip_g15(hipMemcpyAsync(d_vis_idx_, vis_idx_host, size_t(m_onda) * sizeof(int32_t),
                                          hipMemcpyHostToDevice, st),
                           "H2D vis_idx");
        }

        const bool cap_taps = (dflash2_ != nullptr);
        uint16_t* dst_taps = cap_taps ? ((m_onda <= 16u) ? d_taps_passo_ : d_taps_prefill_) : nullptr;
        executar_tronco_52_camadas_(vaga, pool, m_onda, pos_ini, tem_vis, usar_npu, dst_taps, 0u,
                                    cap_taps ? m_onda : 0u, /*precisa_residual_final=*/amostrar_ultimo);
        vaga.posicao_atual += m_onda;
        vaga.max_posicao_escrita_swa = std::max(vaga.max_posicao_escrita_swa, vaga.posicao_atual);

        if (cap_taps) {
            injetar_taps_dflash2_gpu_(vaga, dst_taps, pos_ini, m_onda);
        }

        if (usar_npu && m_onda >= 64u) {
            exigir_hip_g15(hipStreamSynchronize(st), "sync NPU prefill wave");
            if (sessao_npu_) sessao_npu_->verificar_saude_pos_onda();
            if (!amostrar_ultimo) return -1;
        } else if (!amostrar_ultimo) {
            exigir_hip_g15(hipStreamSynchronize(st), "sync prefill wave");
            return -1;
        }

        constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);
        const uint16_t* ult_res = d_residual_ + uint64_t(m_onda - 1u) * H;
        hipLaunchKernelGGL(glimmer15_rmsnorm_final_m16, dim3(1u), dim3(256u), 0u, st,
                           ult_res, pesos_.norm_final, d_norm_, 1u, H, dimensoes_glimmer15::RMS_NORM_EPS);
        checar_lancamento_g15("glimmer15_rmsnorm_final_m16(onda)");
        int32_t escolhido = -1;
        amostrar_posicoes_finais_(vaga, d_norm_, 1u, pos_ini + m_onda - 1u, &escolhido);
        return escolhido;
    }

    /** Executa `verify` paralelo sobre `largura_t` (`2..16`) tokens e preenche `escolhidos_out[0..largura_t-1]`. */
    void executar_verify_bloco_m16_(
        EstadoVagaGlimmer15HIP& vaga,
        PoolPaginasKVGlobalG15HIP& pool,
        const int32_t* bloco_ids_host,
        uint32_t largura_t,
        int32_t* escolhidos_out
    ) {
        using namespace megakernel::glimmer15;
        hipStream_t st = vaga.stream_exec;
        const uint32_t pos_ini = vaga.posicao_atual;
        constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);

        exigir_hip_g15(hipMemcpyAsync(d_ids_in_, bloco_ids_host, size_t(largura_t) * sizeof(int32_t),
                                      hipMemcpyHostToDevice, st),
                       "H2D verify block");
        executar_tronco_52_camadas_(vaga, pool, largura_t, pos_ini, false, false,
                                    (dflash2_ != nullptr) ? d_taps_passo_ : nullptr, 0u,
                                    (dflash2_ != nullptr) ? largura_t : 0u);
        vaga.posicao_atual += largura_t;
        vaga.max_posicao_escrita_swa = std::max(vaga.max_posicao_escrita_swa, vaga.posicao_atual);

        hipLaunchKernelGGL(glimmer15_rmsnorm_final_m16, dim3(largura_t), dim3(256u), 0u, st,
                           d_residual_, pesos_.norm_final, d_norm_, largura_t, H, dimensoes_glimmer15::RMS_NORM_EPS);
        checar_lancamento_g15("glimmer15_rmsnorm_final_m16(verify)");
        amostrar_posicoes_finais_(vaga, d_norm_, largura_t, pos_ini, escolhidos_out);
    }

    /** Injeta os `5` taps `[n_acc, 33280]` dos tokens comprometidos no anel circular SWA-2048 do `DFlash2 T = 16`. */
    void injetar_taps_dflash2_gpu_(
        EstadoVagaGlimmer15HIP& vaga,
        const uint16_t* taps_dev,
        uint32_t pos_ini,
        uint32_t n_acc
    ) {
        if (dflash2_ == nullptr || n_acc == 0u) return;
        using namespace megakernel::glimmer15;
        hipStream_t st = vaga.stream_exec;
        const auto& P = dflash2_->pesos;
        constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);

        lancar_projecao_densa_integral_g15(P.fc, taps_dev, d_df2_ctx_h_, n_acc, st, false);
        hipLaunchKernelGGL(glimmer15_rmsnorm_final_m16, dim3(n_acc), dim3(256u), 0u, st,
                           d_df2_ctx_h_, P.hidden_norm, d_df2_ctx_h_, n_acc, H, dimensoes_glimmer15::DF2_RMS_EPS);
        checar_lancamento_g15("glimmer15_rmsnorm_final_m16(df2_ctx)");

        for (int c = 0; c < dimensoes_glimmer15::DF2_CAMADAS; ++c) {
            const auto& L = P.camadas[c];
            lancar_projecao_densa_integral_g15(L.k_proj, d_df2_ctx_h_, d_df2_k_tmp_, n_acc, st, false);
            lancar_projecao_densa_integral_g15(L.v_proj, d_df2_ctx_h_, d_df2_v_tmp_, n_acc, st, false);
            hipLaunchKernelGGL(df2_g15_gravar_kv_contexto_anel, dim3(8u, n_acc), dim3(64u), 0u, st,
                               d_df2_k_tmp_, d_df2_v_tmp_, L.k_norm,
                               vaga.df2_k_anel[size_t(c)], vaga.df2_v_anel[size_t(c)], pos_ini, n_acc);
            checar_lancamento_g15("df2_g15_gravar_kv_contexto_anel");
        }
        vaga.histerese_df2.registrar_injecao_ctx(static_cast<int32_t>(pos_ini), static_cast<int32_t>(n_acc));
    }

    /** Executa as `5` camadas do `DFlash2DraftModel` (`block_size = 16`, `is_causal = false`) e grava `d_ids_in_[0..T-1]`. */
    void propor_bloco_dflash2_gpu_(
        EstadoVagaGlimmer15HIP& vaga,
        int32_t ancora_id,
        uint32_t pos_bloco,
        uint32_t largura_t
    ) {
        using namespace megakernel::glimmer15;
        hipStream_t st = vaga.stream_exec;
        const auto& P = dflash2_->pesos;
        constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);
        constexpr uint32_t I = uint32_t(dimensoes_glimmer15::INTERMEDIARIO);

        hipLaunchKernelGGL(df2_g15_montar_bloco_mascara, dim3(largura_t), dim3(256u), 0u, st,
                           pesos_.embed_tokens_bf16, pesos_.embed_tokens.dados, pesos_.embed_tokens.escalas_f32,
                           ancora_id, d_residual_, largura_t);
        checar_lancamento_g15("df2_g15_montar_bloco_mascara");

        const uint32_t ctx_base = static_cast<uint32_t>(vaga.histerese_df2.pos_ctx_base());
        const uint32_t ctx_val = static_cast<uint32_t>(vaga.histerese_df2.pos_ctx_valido());

        for (int c = 0; c < dimensoes_glimmer15::DF2_CAMADAS; ++c) {
            const auto& L = P.camadas[c];
            hipLaunchKernelGGL(glimmer15_rmsnorm_final_m16, dim3(largura_t), dim3(256u), 0u, st,
                               d_residual_, L.input_layernorm, d_norm_, largura_t, H, dimensoes_glimmer15::DF2_RMS_EPS);
            checar_lancamento_g15("df2_g15_input_layernorm");
            lancar_projecao_densa_integral_g15(L.attn_conv_proj, d_norm_, d_df2_conv_, largura_t, st, false);
            hipLaunchKernelGGL(df2_g15_conv_agrupada_2taps, dim3((H + 255u) / 256u, largura_t), dim3(256u), 0u, st,
                               d_norm_, L.attn_conv_base, d_df2_conv_, d_sub_out_, d_residual_, largura_t, 0u, false);
            checar_lancamento_g15("df2_g15_conv_agrupada_2taps(attn_0)");

            lancar_projecao_densa_integral_g15(L.q_proj, d_sub_out_, d_df2_q_, largura_t, st, false);
            lancar_projecao_densa_integral_g15(L.k_proj, d_sub_out_, d_df2_k_tmp_, largura_t, st, false);
            lancar_projecao_densa_integral_g15(L.v_proj, d_sub_out_, d_df2_v_tmp_, largura_t, st, false);
            hipLaunchKernelGGL(df2_g15_norm_rope_bloco, dim3(40u, largura_t), dim3(64u), 0u, st,
                               d_df2_q_, d_df2_k_tmp_, L.q_norm, L.k_norm, pos_bloco, largura_t);
            checar_lancamento_g15("df2_g15_norm_rope_bloco");
            hipLaunchKernelGGL(df2_g15_atencao_swa_bloco_t16, dim3(32u, largura_t), dim3(32u), 0u, st,
                               d_df2_q_, d_df2_k_tmp_, d_df2_v_tmp_,
                               vaga.df2_k_anel[size_t(c)], vaga.df2_v_anel[size_t(c)],
                               d_attn_out_, ctx_base, ctx_val, pos_bloco, largura_t);
            checar_lancamento_g15("df2_g15_atencao_swa_bloco_t16");
            lancar_projecao_densa_integral_g15(L.o_proj, d_attn_out_, d_sub_out_, largura_t, st, false);
            hipLaunchKernelGGL(df2_g15_conv_agrupada_2taps, dim3((H + 255u) / 256u, largura_t), dim3(256u), 0u, st,
                               d_sub_out_, L.attn_conv_base, d_df2_conv_, d_sub_out_, d_residual_, largura_t, 1u, true);
            checar_lancamento_g15("df2_g15_conv_agrupada_2taps(attn_1)");

            // MLP + conv dinâmica
            hipLaunchKernelGGL(glimmer15_rmsnorm_final_m16, dim3(largura_t), dim3(256u), 0u, st,
                               d_residual_, L.post_attn_layernorm, d_norm_, largura_t, H, dimensoes_glimmer15::DF2_RMS_EPS);
            checar_lancamento_g15("df2_g15_post_attn_layernorm");
            lancar_projecao_densa_integral_g15(L.mlp_conv_proj, d_norm_, d_df2_conv_, largura_t, st, false);
            hipLaunchKernelGGL(df2_g15_conv_agrupada_2taps, dim3((H + 255u) / 256u, largura_t), dim3(256u), 0u, st,
                               d_norm_, L.mlp_conv_base, d_df2_conv_, d_sub_out_, d_residual_, largura_t, 0u, false);
            checar_lancamento_g15("df2_g15_conv_agrupada_2taps(mlp_0)");

            lancar_projecao_densa_integral_g15(L.gate_proj, d_sub_out_, d_gate_up_, largura_t, st, false);
            lancar_projecao_densa_integral_g15(L.up_proj, d_sub_out_, d_gate_up_ + size_t(largura_t) * I, largura_t, st, false);
            hipLaunchKernelGGL(glimmer15_swiglu_m16, dim3((I + 255u) / 256u, largura_t), dim3(256u), 0u, st,
                               d_gate_up_, d_gate_up_ + size_t(largura_t) * I, d_swiglu_, largura_t, I, I);
            checar_lancamento_g15("df2_g15_swiglu");
            lancar_projecao_densa_integral_g15(L.down_proj, d_swiglu_, d_sub_out_, largura_t, st, false);
            hipLaunchKernelGGL(df2_g15_conv_agrupada_2taps, dim3((H + 255u) / 256u, largura_t), dim3(256u), 0u, st,
                               d_sub_out_, L.mlp_conv_base, d_df2_conv_, d_sub_out_, d_residual_, largura_t, 1u, true);
            checar_lancamento_g15("df2_g15_conv_agrupada_2taps(mlp_1)");
        }

        const uint32_t gamma = largura_t - 1u;
        // No DFlash2 (`z-lab/dflash`), as propostas `1..gamma` saem dos estados ocultos das posições `1..largura_t-1` (`d_residual_ + H`)!
        hipLaunchKernelGGL(glimmer15_rmsnorm_final_m16, dim3(gamma), dim3(256u), 0u, st,
                           d_residual_ + H, P.norm_final, d_norm_, gamma, H, dimensoes_glimmer15::DF2_RMS_EPS);
        checar_lancamento_g15("df2_g15_norm_final");
        lancar_projecao_densa_integral_g15(P.seletor_h_proj, d_norm_, d_df2_sel_h_, gamma, st, false);

        // Triagem 2-bit rápida nas gamma linhas (fator_cota = 0.0f -> estimativa direta pura) + CandidateSelector rank=256!
        hipLaunchKernelGGL(glimmer15_preparar_x_triagem_m16, dim3(gamma), dim3(256u), 0u, st,
                           d_norm_, d_mapa_cabeca_, d_x_exatas_, d_x_rem_, d_norma_rem_, gamma);
        checar_lancamento_g15("df2_g15_preparar_x_triagem");
        hipLaunchKernelGGL(glimmer15_cabeca_triagem_2b_m16, dim3(BLOCOS_TRIAGEM_CABECA, gamma), dim3(256u), 0u, st,
                           d_plano_2b_, d_exatas_i8_, d_meta_cabeca_, d_x_exatas_, d_x_rem_, d_norma_rem_,
                           d_cotas_2b_, d_melhor_est_val_, d_melhor_est_id_, gamma, /*fator_cota=*/0.0f);
        checar_lancamento_g15("df2_g15_cabeca_triagem_2b");
        hipLaunchKernelGGL(df2_g15_seletor_caminhada_t16, dim3(1u), dim3(256u), 0u, st,
                           d_cotas_2b_, d_meta_cabeca_, d_norma_rem_,
                           pesos_.lm_head_bf16, pesos_.lm_head, d_norm_, d_df2_sel_h_,
                           P.pred_codebook, P.succ_codebook, ancora_id, gamma, d_ids_in_);
        checar_lancamento_g15("df2_g15_seletor_caminhada_t16");
    }

    void liberar_tudo_() noexcept {
        (void)encerrar_sessao_npu();
        dflash2_.reset();
        auto lib = [](auto*& p) noexcept {
            if (p != nullptr) { (void)hipFree(p); p = nullptr; }
        };
        lib(d_df2_sel_h_); lib(d_df2_q_); lib(d_df2_conv_); lib(d_df2_v_tmp_); lib(d_df2_k_tmp_);
        lib(d_df2_ctx_h_); lib(d_taps_prefill_); lib(d_taps_passo_);
        lib(d_logprobs_vals_); lib(d_logprobs_ids_); lib(d_lista_sorteio_); lib(d_estado_sorteio_);
        lib(d_param_amost_); lib(d_logits_f32_); lib(d_argmax_out_); lib(d_parc_id_); lib(d_parc_val_);
        lib(d_id_lider_); lib(d_corte_exato_); lib(d_melhor_est_id_); lib(d_melhor_est_val_);
        lib(d_cotas_2b_); lib(d_norma_rem_); lib(d_x_rem_); lib(d_x_exatas_);
        lib(d_swiglu_); lib(d_gate_up_); lib(d_sub_out_); lib(d_attn_out_); lib(d_q_norm_);
        lib(d_qkv_lookahead_); lib(d_qkv_gate_); lib(d_norm_); lib(d_residual_); lib(d_vis_idx_); lib(d_ids_in_);
        lib(d_meta_cabeca_); lib(d_exatas_i8_); lib(d_plano_2b_); lib(d_mapa_cabeca_);
    }

    bool sessao_npu_montada_ = false;
};

}  // namespace megakernel::host_win::glimmer15
