/**
 * Carregador streaming multi-formato dos checkpoints oficiais do Muse Glimmer 1.5 (`30B`, Meta) e de seu proponente
 * oficial `DFlash2DraftModel` (`block_size = 16`) no Pool Host Unificado (`pool_host_unificado.h`), com suporte nativo
 * zero-intermediário a QAT `FractionalQ4G256` (`gs = 256`, `N16×K32Split16`), compressão sem perda `Int8-6b-Patch`
 * (`0 ULP`) e `Delta-E8M0` SMEM (`δ = 0`).
 *
 * Responsabilidades:
 * - classificar e validar determinística e exaustivamente todos os tensores dos checkpoints oficiais:
 *   1) `meta-models/Muse-Glimmer-1.5-30B-INT4` (`QAT fractional_q4`, `gs = 256`, `4` shards, `2.772` tensores);
 *   2) `meta-models/Muse-Glimmer-1.5-30B` (`BF16`, `12` shards, `1.436` tensores: `627` texto + `809` visão);
 *   3) pasta convertida pelo NAPKIN (`conversor_glimmer15.py`: `MXFP4 W4A16` + `BF16`);
 *   4) `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (`ModelOpt NVFP4`, `gs = 16`, `5` shards, `2.778` tensores);
 * - fundir verticalmente em streaming na carga (`< 32 MiB` de RAM host temporária no caminho QAT `INT4`):
 *   - `[q_proj(4096) | gate_proj(4096) | k_proj(256) | v_proj(256)]` -> `qkv_gate [8704, 6656]`;
 *   - `[gate_proj(19968) | up_proj(19968)]` -> `gate_up [39936, 6656]`;
 * - carregar o checkpoint oficial QAT `meta-models/Muse-Glimmer-1.5-30B-INT4` diretamente em
 *   `FormatoMatrizGlimmer15::FractionalQ4G256` (`N16×K32Split16` + `escalas_so_f16x2`, `reservado_pad[0] = 0u`,
 *   incluindo `embed_tokens` e `lm_head`) tanto em `ModoCargaGlimmer15::NormalINT8` quanto em `FastMXFP4`, sem criar
 *   buffers `BF16` intermediários nem requantizar para `MXFP4`;
 * - preservar suporte completo aos checkpoints `BF16` (`Int8-6b-Patch` `0 ULP` em `NormalINT8`, ou `MXFP4 + Delta-E8M0`
 *   SMEM `δ = 0` em `FastMXFP4`), `NAPKIN MXFP4` e `NVFP4`, alocando 100% dos blocos via `alocar_pool_host_unificado`
 *   sem qualquer fallback silencioso `(void)hipGetLastError()`;
 * - carregar também o drafter `DFlash2DraftModel` (`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` de `153` tensores
 *   direto em `FractionalQ4G256` `W4A16 BF16`, `Muse-Glimmer-1.5-30B-assistant` `BF16` de `81` tensores ou `NVFP4`).
 *
 * @package megakernel.host_win.glimmer15
 * @llmdoc Portável Windows/Linux (C++20 + HIP runtime + `pool_host_unificado.h` + `json_minimo.h`). Posse 100% RAII em
 *   `PesosGlimmer15GPU::alocacoes_pool_` e `PesosDFlash2G15GPU::alocacoes_pool_`.
 */
#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../native/gfx1151/mxfp4_delta_e8m0.h"
#include "../native/gfx1151/modelos/muse_glimmer_1_5.h"
#include "../native/gfx1151/glimmer15/int8_6b_patch_g15.h"
#include "../native/gfx1151/glimmer15/dflash2_t16_g15.h"
#include "../native/gfx1151/glimmer15/gemm_denso_g15.h"
#include "json_minimo.h"
#include "pool_host_unificado.h"

namespace megakernel::host_win::glimmer15 {

/** Modo de armazenamento residente das projeções lineares densas do Muse Glimmer 1.5. */
enum class ModoCargaGlimmer15 : uint8_t {
    NormalINT8 = 0, ///< `Int8-6b-Patch` lossless (`0 ULP`) sobre `INT8` simétrico por canal
    FastMXFP4 = 6,  ///< `MXFP4 W4A16` + `Delta-E8M0` SMEM lossless (`δ = 0`) nas 52 camadas (`--fast`)
};

/** Grupos funcionais de tensores nos checkpoints oficiais do Muse Glimmer 1.5. */
enum class GrupoTensorGlimmer15 : uint8_t {
    Desconhecido = 0,
    EmbedTokens,
    LMHead,
    NormaFinal,
    NormaCamada,
    AtencaoProj,
    MLPProj,
    VisaoViTG14,
};

/** Classificação determinística de um nome de tensor de `model.safetensors.index.json`. */
struct ClassificacaoTensorGlimmer15 {
    GrupoTensorGlimmer15 grupo = GrupoTensorGlimmer15::Desconhecido;
    int camada = -1;
    std::string_view subnome{};
    bool vai_no_residente_texto = true;
};

/**
 * Verifica se `s` inicia com o prefixo literal `p` sem alocação dinâmica.
 *
 * @param s texto completo a inspecionar
 * @param p prefixo esperado
 * @return bool verdadeiro quando `s` começa com `p`
 * @llmdoc Avaliação `constexpr` O(|p|) livre de exceções.
 */
constexpr bool comeca_com_g15(std::string_view s, std::string_view p) noexcept {
    return s.size() >= p.size() && s.substr(0u, p.size()) == p;
}

/**
 * Verifica se o sufixo de um tensor matricial linear pertence a um dos esquemas oficiais suportados (`BF16`, `MXFP4`,
 * `QAT INT4 fractional_q4` ou `ModelOpt NVFP4`), recusando sufixos inesperados como `.bias` ou `.weight_zero_point`.
 *
 * @param sufixo sufixo após `<modulo>.` (ex.: `"weight"`, `"weight_packed"`)
 * @param permitir_input_scale verdadeiro apenas em módulos MLP que podem trazer `.input_scale` no pacote ModelOpt NVFP4
 * @return bool verdadeiro se e somente se o sufixo for reconhecido e consumido pelo carregador
 */
constexpr bool sufixo_matriz_glimmer15_valido(std::string_view sufixo, bool permitir_input_scale = false) noexcept {
    return sufixo == "weight" ||
           sufixo == "weight_packed" ||
           sufixo == "weight_scale" ||
           sufixo == "weight_offset" ||
           sufixo == "weight_scale_2" ||
           (permitir_input_scale && sufixo == "input_scale");
}

/**
 * Classifica qualquer chave de tensor dos checkpoints oficiais `BF16`, `MXFP4`, `INT4` e `NVFP4` do Muse Glimmer 1.5.
 *
 * @param nome chave exata do tensor no cabeçalho `.safetensors`
 * @return ClassificacaoTensorGlimmer15 grupo funcional e índice de camada (`Desconhecido` causa falha explícita)
 * @llmdoc Reconhece tanto tensores `.weight` quanto triplas QAT `.weight_packed`/`.weight_scale`/`.weight_offset` e
 *   tensores da torre de visão `ViT-G/14` (`vai_no_residente_texto = false`), recusando qualquer sufixo não reconhecido.
 */
inline ClassificacaoTensorGlimmer15 classificar_tensor_glimmer15(std::string_view nome) noexcept {
    ClassificacaoTensorGlimmer15 r{};
    if (comeca_com_g15(nome, "model.vision_tower.") ||
        comeca_com_g15(nome, "model.vision_adapter.") ||
        comeca_com_g15(nome, "model.vision_projection.")) {
        r.grupo = GrupoTensorGlimmer15::VisaoViTG14;
        r.vai_no_residente_texto = false;
        return r;
    }
    if (comeca_com_g15(nome, "model.language_model.embed_tokens.")) {
        const std::string_view suf = nome.substr(34u);
        if (!sufixo_matriz_glimmer15_valido(suf, false)) return r;
        r.grupo = GrupoTensorGlimmer15::EmbedTokens;
        r.subnome = suf;
        return r;
    }
    if (comeca_com_g15(nome, "lm_head.")) {
        const std::string_view suf = nome.substr(8u);
        if (!sufixo_matriz_glimmer15_valido(suf, false)) return r;
        r.grupo = GrupoTensorGlimmer15::LMHead;
        r.subnome = suf;
        return r;
    }
    if (nome == "model.language_model.norm.weight") {
        r.grupo = GrupoTensorGlimmer15::NormaFinal;
        r.subnome = "weight";
        return r;
    }
    constexpr std::string_view PFX = "model.language_model.layers.";
    if (comeca_com_g15(nome, PFX)) {
        const size_t pos_ponto = nome.find('.', PFX.size());
        if (pos_ponto == std::string_view::npos || pos_ponto == PFX.size() || (pos_ponto - PFX.size()) > 2u) {
            return r;
        }
        int idx = 0;
        for (size_t i = PFX.size(); i < pos_ponto; ++i) {
            const char c = nome[i];
            if (c < '0' || c > '9') return r;
            idx = idx * 10 + (c - '0');
        }
        if (idx < 0 || idx >= dimensoes_glimmer15::CAMADAS) return r;
        r.camada = idx;
        const std::string_view resto = nome.substr(pos_ponto + 1u);
        if (resto == "input_layernorm.weight" ||
            resto == "post_attention_layernorm.weight" ||
            resto == "pre_feedforward_layernorm.weight" ||
            resto == "post_feedforward_layernorm.weight") {
            r.grupo = GrupoTensorGlimmer15::NormaCamada;
            r.subnome = resto;
            return r;
        }
        auto checar_proj = [&](std::string_view pfx_mod, GrupoTensorGlimmer15 grp, size_t corte_grupo, bool aceita_in_scale) -> bool {
            if (!comeca_com_g15(resto, pfx_mod)) return false;
            const std::string_view suf = resto.substr(pfx_mod.size());
            if (!sufixo_matriz_glimmer15_valido(suf, aceita_in_scale)) return false;
            r.grupo = grp;
            r.subnome = resto.substr(corte_grupo);
            return true;
        };
        if (checar_proj("self_attn.q_proj.", GrupoTensorGlimmer15::AtencaoProj, 10u, false) ||
            checar_proj("self_attn.gate_proj.", GrupoTensorGlimmer15::AtencaoProj, 10u, false) ||
            checar_proj("self_attn.k_proj.", GrupoTensorGlimmer15::AtencaoProj, 10u, false) ||
            checar_proj("self_attn.v_proj.", GrupoTensorGlimmer15::AtencaoProj, 10u, false) ||
            checar_proj("self_attn.o_proj.", GrupoTensorGlimmer15::AtencaoProj, 10u, false) ||
            checar_proj("self_attn.qkv_gate_proj.", GrupoTensorGlimmer15::AtencaoProj, 10u, false)) {
            return r;
        }
        if (checar_proj("mlp.gate_proj.", GrupoTensorGlimmer15::MLPProj, 4u, true) ||
            checar_proj("mlp.up_proj.", GrupoTensorGlimmer15::MLPProj, 4u, true) ||
            checar_proj("mlp.down_proj.", GrupoTensorGlimmer15::MLPProj, 4u, true) ||
            checar_proj("mlp.gate_up_proj.", GrupoTensorGlimmer15::MLPProj, 4u, true)) {
            return r;
        }
        r = {};
    }
    return r;
}

/** Pesos residentes C-POD de uma das `52` camadas do tronco Muse Glimmer 1.5 (`30B`). */
struct PesosCamadaGlimmer15GPU {
    uint16_t* input_layernorm = nullptr;            ///< BF16 [6656] (centrada, eps=1e-5)
    uint16_t* post_attention_layernorm = nullptr;   ///< BF16 [6656] (centrada, eps=1e-8)
    uint16_t* pre_feedforward_layernorm = nullptr;  ///< BF16 [6656] (centrada, eps=1e-5)
    uint16_t* post_feedforward_layernorm = nullptr; ///< BF16 [6656] (centrada, eps=1e-8)
    megakernel::glimmer15::MatrizDensaGlimmer15GPU qkv_gate{}; ///< [8704, 6656] fundida [q|gate|k|v]
    megakernel::glimmer15::MatrizDensaGlimmer15GPU o_proj{};   ///< [6656, 4096]
    megakernel::glimmer15::MatrizDensaGlimmer15GPU gate_up{};  ///< [39936, 6656] fundida [gate|up]
    megakernel::glimmer15::MatrizDensaGlimmer15GPU down_proj{};///< [6656, 19968]

    /**
     * Verifica se todas as `4` normas e `4` projeções fundidas da camada estão alocadas e válidas.
     *
     * @return bool verdadeiro se a camada inteira estiver pronta para execução na GPU
     * @llmdoc Não invoca o runtime HIP (`noexcept`).
     */
    bool completa() const noexcept {
        return input_layernorm != nullptr &&
               post_attention_layernorm != nullptr &&
               pre_feedforward_layernorm != nullptr &&
               post_feedforward_layernorm != nullptr &&
               qkv_gate.pronta() && o_proj.pronta() && gate_up.pronta() && down_proj.pronta();
    }
};
static_assert(std::is_trivially_copyable_v<PesosCamadaGlimmer15GPU>,
              "PesosCamadaGlimmer15GPU must be trivially copyable for C-POD ABI");

/**
 * Contêiner RAII completo dos pesos residentes do Muse Glimmer 1.5 (`30B`) no Pool Host Unificado.
 *
 * @llmdoc Quando construído por `importar_abi_glimmer15` na biblioteca compartilhada do motor, `alocacoes_pool_` fica
 *   vazio e o destrutor não libera os ponteiros pertencentes ao processo residente.
 */
struct PesosGlimmer15GPU {
    static constexpr size_t TAMANHO_SUPER_SLAB_PADRAO = size_t(512) << 20;
    static constexpr size_t ALINHAMENTO_PAGINA_2MIB = size_t(2) << 20;

    ModoCargaGlimmer15 modo = ModoCargaGlimmer15::NormalINT8;
    bool delta_e8m0 = true;
    bool int8_6b_patch = true;
    uint64_t bytes_alocados_total = 0ull;
    uint64_t bytes_economizados_lossless = 0ull;

    uint16_t* embed_tokens_bf16 = nullptr;                       ///< BF16 [202048, 6656] opcional (nullptr quando quantizada)
    megakernel::glimmer15::MatrizDensaGlimmer15GPU embed_tokens{}; ///< FractionalQ4G256 ou Int8-6b-Patch [202048, 6656]
    uint16_t* lm_head_bf16 = nullptr;                            ///< BF16 [202048, 6656] opcional
    megakernel::glimmer15::MatrizDensaGlimmer15GPU lm_head{};    ///< FractionalQ4G256 ou Int8-6b-Patch [202048, 6656]
    uint16_t* norm_final = nullptr;                              ///< BF16 [6656] (MuseGlimmerRMSNorm não-centrada!)

    std::array<PesosCamadaGlimmer15GPU, dimensoes_glimmer15::CAMADAS> camadas{};
    std::vector<megakernel::host_win::BlocoPoolHostUnificado> alocacoes_pool_;

    PesosGlimmer15GPU() = default;
    PesosGlimmer15GPU(const PesosGlimmer15GPU&) = delete;
    PesosGlimmer15GPU& operator=(const PesosGlimmer15GPU&) = delete;

    /**
     * Construtor de movimento RAII transferindo a posse dos blocos do Pool Host Unificado.
     *
     * @param o instância de origem a esvaziar
     * @llmdoc Não realiza novas chamadas ao runtime HIP.
     */
    PesosGlimmer15GPU(PesosGlimmer15GPU&& o) noexcept { *this = std::move(o); }

    /**
     * Operador de atribuição por movimento liberando blocos anteriores antes de assumir a posse de `o`.
     *
     * @param o instância de origem a esvaziar
     * @return PesosGlimmer15GPU& referência a `*this`
     * @llmdoc Preserva `o` em estado vazio e seguro para destruição.
     */
    PesosGlimmer15GPU& operator=(PesosGlimmer15GPU&& o) noexcept {
        if (this != &o) {
            liberar();
            modo = o.modo;
            delta_e8m0 = o.delta_e8m0;
            int8_6b_patch = o.int8_6b_patch;
            bytes_alocados_total = o.bytes_alocados_total;
            bytes_economizados_lossless = o.bytes_economizados_lossless;
            embed_tokens_bf16 = o.embed_tokens_bf16;
            embed_tokens = o.embed_tokens;
            lm_head_bf16 = o.lm_head_bf16;
            lm_head = o.lm_head;
            norm_final = o.norm_final;
            camadas = o.camadas;
            alocacoes_pool_ = std::move(o.alocacoes_pool_);
            slab_avulso_ = std::move(o.slab_avulso_);
            arena_ativa_ptr_ = o.arena_ativa_ptr_;
            arena_ativa_restante_ = o.arena_ativa_restante_;
            forcar_folga_2mib_ = o.forcar_folga_2mib_;
            o.alocacoes_pool_.clear();
            o.zerar_campos_();
        }
        return *this;
    }

    ~PesosGlimmer15GPU() { liberar(); }

    /**
     * Libera deterministicamente todos os blocos registrados em `alocacoes_pool_` e `slab_avulso_`.
     *
     * @return void
     * @llmdoc Seguro para chamar múltiplas vezes (`noexcept`); visões ABI importadas mantêm `alocacoes_pool_` vazio.
     */
    void liberar() noexcept {
        slab_avulso_.liberar();
        for (auto it = alocacoes_pool_.rbegin(); it != alocacoes_pool_.rend(); ++it) {
            megakernel::host_win::liberar_pool_host_unificado(*it);
        }
        alocacoes_pool_.clear();
        zerar_campos_();
    }

    /**
     * Pré-aloca um super-bloco contíguo alinhado a `2 MiB` (`alocar_alinhado_pool_host_unificado`) no Pool Host
     * Unificado para sub-alocar matrizes e normas residentes com páginas `2 MiB` da `UTCL2`.
     *
     * @param bytes_uteis soma exata dos tamanhos alinhados a `256 B` que serão sub-alocados neste super-bloco
     * @param contexto rótulo descritivo incluído na exceção em caso de falha
     * @return void
     * @throws std::runtime_error se a alocação no Pool Host Unificado falhar ou retornar ponteiro desalinhado
     * @llmdoc O super-bloco inteiro é registrado em `alocacoes_pool_` para rollback/liberação RAII única.
     */
    void reservar_superbloco(size_t bytes_uteis, const char* contexto) {
        if (bytes_uteis == 0u) return;
        const size_t bytes_alinh = alinhar_256_pool_(bytes_uteis);
        uint8_t* ptr_al = nullptr;
        size_t cap_util = 0u;
        auto blk = megakernel::host_win::alocar_alinhado_pool_host_unificado(
            bytes_alinh, ALINHAMENTO_PAGINA_2MIB, ptr_al, cap_util, forcar_folga_2mib_,
            contexto ? contexto : "glimmer15.superblock");
        if (ptr_al == nullptr || (reinterpret_cast<uintptr_t>(ptr_al) & 255u) != 0u || cap_util < bytes_alinh) {
            megakernel::host_win::liberar_pool_host_unificado(blk);
            throw std::runtime_error(
                std::string("PesosGlimmer15GPU::reservar_superbloco (") + (contexto ? contexto : "superblock") +
                "): null or unaligned pointer returned by unified host pool");
        }
        alocacoes_pool_.push_back(blk);
        arena_ativa_ptr_ = ptr_al;
        arena_ativa_restante_ = cap_util;
    }

    /**
     * Aloca `bytes` no Pool Host Unificado servindo a partir do super-bloco ativo alinhado a `2 MiB`, de um bloco
     * dedicado alinhado a `2 MiB` (matrizes gigantes `>= 512 MiB` como `embed_tokens`/`lm_head`) ou de `slab_avulso_`
     * (`SuperSlabPoolHostUnificado(512 MiB, 2 MiB)`).
     *
     * @param bytes quantidade de bytes solicitada
     * @param contexto rótulo descritivo incluído na exceção em caso de falha
     * @return void* ponteiro acessível pela GPU (`ptr_gpu`) alinhado a `256 B` (com base de super-bloco alinhada a `2 MiB`)
     * @throws std::runtime_error se a alocação no Pool Host Unificado falhar ou retornar ponteiro desalinhado
     * @llmdoc Coalesce tensores em super-blocos e super-slabs de `512 MiB` alinhados a páginas `2 MiB` da `UTCL2`.
     */
    void* alocar_gpu(size_t bytes, const char* contexto) {
        const size_t bytes_ef = std::max<size_t>(bytes, 16u);
        const size_t bytes_256 = alinhar_256_pool_(bytes_ef);
        if (arena_ativa_ptr_ != nullptr && bytes_256 <= arena_ativa_restante_) {
            void* ptr = arena_ativa_ptr_;
            arena_ativa_ptr_ += bytes_256;
            arena_ativa_restante_ -= bytes_256;
            bytes_alocados_total += uint64_t(bytes);
            return ptr;
        }
        if (bytes_256 >= TAMANHO_SUPER_SLAB_PADRAO) {
            uint8_t* ptr_al = nullptr;
            size_t cap_util = 0u;
            auto blk = megakernel::host_win::alocar_alinhado_pool_host_unificado(
                bytes_256, ALINHAMENTO_PAGINA_2MIB, ptr_al, cap_util, forcar_folga_2mib_,
                contexto ? contexto : "glimmer15.large_tensor");
            if (ptr_al == nullptr || (reinterpret_cast<uintptr_t>(ptr_al) & 255u) != 0u) {
                megakernel::host_win::liberar_pool_host_unificado(blk);
                throw std::runtime_error(
                    std::string("PesosGlimmer15GPU::alocar_gpu (") + (contexto ? contexto : "tensor") +
                    "): null or unaligned pointer returned by unified host pool");
            }
            alocacoes_pool_.push_back(blk);
            bytes_alocados_total += uint64_t(bytes);
            return ptr_al;
        }
        void* ptr = slab_avulso_.alocar(bytes_ef, contexto ? contexto : "glimmer15.slab_tensor", 256u);
        bytes_alocados_total += uint64_t(bytes);
        return ptr;
    }

    /**
     * Alias explícito de `alocar_gpu` para alocadores genéricos do Pool Host Unificado.
     *
     * @param bytes quantidade de bytes solicitada
     * @param contexto rótulo descritivo incluído na exceção em caso de falha
     * @return void* ponteiro acessível pela GPU (`ptr_gpu`) alinhado a `>= 16 B`
     * @throws std::runtime_error se a alocação no Pool Host Unificado falhar
     * @llmdoc Encaminha diretamente para `alocar_gpu(bytes, contexto)`.
     */
    void* alocar_pool(size_t bytes, const char* contexto) {
        return alocar_gpu(bytes, contexto);
    }

    /**
     * Valida que 100% dos ponteiros obrigatórios das `52` camadas, `embed_tokens`, `norm_final` e `lm_head` estão prontos.
     *
     * @return void
     * @throws std::runtime_error se qualquer tensor global ou camada estiver ausente ou incompleto
     * @llmdoc Executado ao final da carga no residente e na importação da tabela ABI no motor.
     */
    void validar_completude() const {
        const bool tem_emb = (embed_tokens_bf16 != nullptr) || embed_tokens.pronta();
        const bool tem_lm = (lm_head_bf16 != nullptr) || lm_head.pronta();
        if (!tem_emb) throw std::runtime_error("PesosGlimmer15GPU: embed_tokens is missing");
        if (!tem_lm) throw std::runtime_error("PesosGlimmer15GPU: lm_head is missing");
        if (norm_final == nullptr) throw std::runtime_error("PesosGlimmer15GPU: model.language_model.norm is missing");
        for (int c = 0; c < dimensoes_glimmer15::CAMADAS; ++c) {
            if (!camadas[size_t(c)].completa()) {
                throw std::runtime_error("PesosGlimmer15GPU: incomplete weights at layer " + std::to_string(c));
            }
        }
    }

private:
    static constexpr size_t alinhar_256_pool_(size_t b) noexcept {
        return (b + 255u) & ~size_t(255u);
    }

    megakernel::host_win::SuperSlabPoolHostUnificado slab_avulso_{TAMANHO_SUPER_SLAB_PADRAO, ALINHAMENTO_PAGINA_2MIB};
    uint8_t* arena_ativa_ptr_ = nullptr;
    size_t arena_ativa_restante_ = 0u;
    bool forcar_folga_2mib_ = false;

    /**
     * Zera todos os descritores e contadores escalares após liberação ou movimento.
     *
     * @return void
     * @llmdoc Uso interno exclusivo de `liberar()` e `operator=`.
     */
    void zerar_campos_() noexcept {
        bytes_alocados_total = 0ull;
        bytes_economizados_lossless = 0ull;
        embed_tokens_bf16 = nullptr;
        embed_tokens = {};
        lm_head_bf16 = nullptr;
        lm_head = {};
        norm_final = nullptr;
        camadas = {};
        arena_ativa_ptr_ = nullptr;
        arena_ativa_restante_ = 0u;
        forcar_folga_2mib_ = false;
    }
};

namespace detalhe_carga_g15 {

using megakernel::glimmer15::detalhe_safetensors_g15::FatiaFonteFQ4G15;
using megakernel::glimmer15::detalhe_safetensors_g15::MetaTensorShardG15;
using megakernel::glimmer15::detalhe_safetensors_g15::comprimir_delta_e8m0_g15_cpu;
using megakernel::glimmer15::detalhe_safetensors_g15::copiar_h2d_exigido_g15;
using megakernel::glimmer15::detalhe_safetensors_g15::indexar_pasta_safetensors_g15;
using megakernel::glimmer15::detalhe_safetensors_g15::ler_bytes_tensor_g15;
using megakernel::glimmer15::detalhe_safetensors_g15::ler_matriz_como_bf16_g15;
using megakernel::glimmer15::detalhe_safetensors_g15::quantizar_bf16_para_mxfp4_pool_g15;
using megakernel::glimmer15::detalhe_safetensors_g15::shape_tensor_igual_g15;
using megakernel::glimmer15::detalhe_safetensors_g15::subir_bf16_streaming_g15;
using megakernel::glimmer15::detalhe_safetensors_g15::subir_fatias_fq4_streaming_g15;

/**
 * Encaminha a compressão sem perda (`δ = 0`) de escalas `E8M0` em CPU para `comprimir_delta_e8m0_g15_cpu`.
 *
 * @param escalas vetor `uint8_t[bytes_brutos]` de expoentes `UE8M0`
 * @param bytes_brutos quantidade total de grupos de `32` elementos
 * @return std::vector<uint8_t> banco `CabecalhoBancoDeltaE8M0` serializado
 * @llmdoc Mantém DRY entre o carregador do tronco `30B` e o carregador do drafter `DFlash2`.
 */
inline std::vector<uint8_t> comprimir_delta_e8m0_cpu(const uint8_t* escalas, uint32_t bytes_brutos) {
    return comprimir_delta_e8m0_g15_cpu(escalas, bytes_brutos);
}

/**
 * Comprime em CPU de forma 100% sem perda (`0 ULP`) uma matriz `int8_t[N, K]` (`K % 64 == 0`) no formato binário
 * `Int8-6b-Patch` (`CabecalhoBancoInt8Fixo6bPatch` de `int8_6b_patch_g15.h`).
 *
 * @param dados_i8 matriz `int8_t[linhas * colunas]` quantizada por canal
 * @param linhas quantidade de linhas `N`
 * @param colunas quantidade de colunas `K` (`% 64 == 0`)
 * @return std::vector<uint8_t> banco `Int8-6b-Patch` pronto para cópia H2D
 * @throws std::invalid_argument se `colunas` não for múltiplo de `64`
 * @llmdoc Utilizado nos checkpoints `BF16` em modo `NormalINT8` (`embed_tokens`, `lm_head` e `52` camadas).
 */
inline std::vector<uint8_t> comprimir_int8_6b_patch_cpu(const int8_t* dados_i8, uint32_t linhas, uint32_t colunas) {
    using namespace megakernel::glimmer15::p6b_g15;
    if ((colunas % 64u) != 0u) {
        throw std::invalid_argument("Int8-6b-Patch requires columns divisible by 64");
    }
    const uint64_t total_pesos = uint64_t(linhas) * uint64_t(colunas);
    const uint64_t num_pac16 = total_pesos / 16ull;
    const uint32_t num_grupos64 = static_cast<uint32_t>(total_pesos / 64ull);
    const uint32_t num_sb512 = (num_grupos64 + 7u) / 8u;

    std::vector<uint32_t> base6b(size_t(num_pac16) * 3u, 0u);
    for (uint64_t p = 0ull; p < num_pac16; ++p) {
        const int8_t* q = dados_i8 + p * 16ull;
        uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
        for (int i = 0; i < 5; ++i) {
            w0 |= (uint32_t(uint8_t(q[i]) & 0x3Fu) << (6 * i));
            w1 |= (uint32_t(uint8_t(q[5 + i]) & 0x3Fu) << (6 * i));
            w2 |= (uint32_t(uint8_t(q[10 + i]) & 0x3Fu) << (6 * i));
        }
        const uint32_t u15 = uint32_t(uint8_t(q[15]) & 0x3Fu);
        w0 |= ((u15 & 3u) << 30);
        w1 |= (((u15 >> 2) & 3u) << 30);
        w2 |= (((u15 >> 4) & 3u) << 30);
        base6b[size_t(p) * 3u + 0u] = w0;
        base6b[size_t(p) * 3u + 1u] = w1;
        base6b[size_t(p) * 3u + 2u] = w2;
    }

    std::vector<uint32_t> sb_ptr(size_t(num_sb512) + 1u, 0u);
    std::vector<uint64_t> sb_marcos(num_sb512, 0ull);
    std::vector<uint8_t> patch1b;
    patch1b.reserve(size_t(total_pesos / 16ull));

    for (uint32_t sb = 0u; sb < num_sb512; ++sb) {
        const uint32_t base_sb = static_cast<uint32_t>(patch1b.size());
        sb_ptr[sb] = base_sb;
        uint64_t marcos = 0ull;
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint32_t grp_idx = sb * 8u + g;
            if (grp_idx < num_grupos64) {
                const int8_t* qg = dados_i8 + uint64_t(grp_idx) * 64ull;
                for (uint32_t col6 = 0u; col6 < 64u; ++col6) {
                    const int8_t v = qg[col6];
                    if (v < -32 || v > 31) {
                        const uint8_t cod = static_cast<uint8_t>((col6 << 2) | ((uint8_t(v) >> 6) & 3u));
                        patch1b.push_back(cod);
                    }
                }
            }
            if (g < 7u) {
                const uint64_t acum = uint64_t(patch1b.size() - base_sb);
                marcos |= ((acum & 0x1FFull) << (9u * g));
            }
        }
        sb_marcos[sb] = marcos;
    }
    const uint32_t total_outliers = static_cast<uint32_t>(patch1b.size());
    sb_ptr[num_sb512] = total_outliers;
    patch1b.resize(patch1b.size() + BYTES_GUARDA_PATCH, 0u);

    const size_t off_base6b = 256u;
    const size_t bytes_base6b = base6b.size() * sizeof(uint32_t);
    const size_t off_sb_ptr = alinhar_bytes_p6b(off_base6b + bytes_base6b, 16u);
    const size_t off_sb_marcos = alinhar_bytes_p6b(off_sb_ptr + sb_ptr.size() * sizeof(uint32_t), 16u);
    const size_t off_patch1b = alinhar_bytes_p6b(off_sb_marcos + sb_marcos.size() * sizeof(uint64_t), 16u);
    const size_t bytes_totais = alinhar_bytes_p6b(off_patch1b + patch1b.size(), 64u);

    std::vector<uint8_t> banco(bytes_totais, 0u);
    CabecalhoBancoInt8Fixo6bPatch cab{};
    cab.magica0 = MAGICA_INT8_6B_PATCH_W0;
    cab.magica1 = MAGICA_INT8_6B_PATCH_W1;
    cab.linhas = linhas;
    cab.colunas = colunas;
    cab.num_grupos64 = num_grupos64;
    cab.num_sb512 = num_sb512;
    cab.total_outliers = total_outliers;
    cab.off_base6b = static_cast<uint32_t>(off_base6b);
    cab.off_sb_ptr = static_cast<uint32_t>(off_sb_ptr);
    cab.off_sb_marcos = static_cast<uint32_t>(off_sb_marcos);
    cab.off_patch1b = static_cast<uint32_t>(off_patch1b);
    cab.bytes_totais = bytes_totais;
    cab.bytes_logicos = total_pesos;

    std::memcpy(banco.data(), &cab, sizeof(cab));
    std::memcpy(banco.data() + off_base6b, base6b.data(), bytes_base6b);
    std::memcpy(banco.data() + off_sb_ptr, sb_ptr.data(), sb_ptr.size() * sizeof(uint32_t));
    std::memcpy(banco.data() + off_sb_marcos, sb_marcos.data(), sb_marcos.size() * sizeof(uint64_t));
    std::memcpy(banco.data() + off_patch1b, patch1b.data(), patch1b.size());
    return banco;
}

/**
 * Quantiza e envia uma matriz `BF16 [N, K]` em memória host para o Pool Host Unificado de `dono` (`Int8-6b-Patch` /
 * `INT8PorCanal` ou `MXFP4 + Delta-E8M0`).
 *
 * @param dono contêiner RAII dono dos blocos no Pool Host Unificado
 * @param bf16 ponteiro host `uint16_t[N * K]`
 * @param N quantidade de linhas
 * @param K quantidade de colunas
 * @param usar_mxfp4 verdadeiro para quantizar em `MXFP4 W4A16` (`bloco = 32`)
 * @param usar_delta_e8m0 verdadeiro para comprimir escalas `E8M0` em `Delta-E8M0` SMEM (`δ = 0`)
 * @param usar_int8_6b_patch verdadeiro para comprimir pesos `INT8` em `Int8-6b-Patch` (`0 ULP`)
 * @param rotulo nome descritivo para diagnóstico fail-loud
 * @return megakernel::glimmer15::MatrizDensaGlimmer15GPU descritor populado no Pool Host Unificado
 * @throws std::runtime_error se houver peso `BF16` não-finito ou falha de alocação/cópia HIP
 * @llmdoc Todos os blocos são alocados via `dono.alocar_gpu` (`alocar_pool_host_unificado`), sem fallback silencioso.
 */
inline megakernel::glimmer15::MatrizDensaGlimmer15GPU subir_matriz_bf16_para_gpu(
    PesosGlimmer15GPU& dono,
    const uint16_t* bf16,
    uint32_t N,
    uint32_t K,
    bool usar_mxfp4,
    bool usar_delta_e8m0,
    bool usar_int8_6b_patch,
    const char* rotulo
) {
    using megakernel::glimmer15::FormatoMatrizGlimmer15;
    using megakernel::glimmer15::MatrizDensaGlimmer15GPU;

    auto alocar_fn = [&](size_t bytes, const char* ctx) -> void* { return dono.alocar_gpu(bytes, ctx); };
    if (usar_mxfp4) {
        return quantizar_bf16_para_mxfp4_pool_g15(
            alocar_fn, bf16, N, K, usar_delta_e8m0, rotulo, &dono.bytes_economizados_lossless);
    }

    MatrizDensaGlimmer15GPU m{};
    m.linhas = N;
    m.colunas = K;
    auto subir_bloco = [&](const void* src, size_t bytes, const char* etapa) -> void* {
        void* d_dst = dono.alocar_gpu(bytes, rotulo);
        copiar_h2d_exigido_g15(d_dst, src, bytes, etapa);
        return d_dst;
    };

    std::vector<int8_t> q_i8(size_t(N) * size_t(K), 0);
    std::vector<float> esc(N, 1.0f);
    uint64_t outliers_i8 = 0ull;
    for (uint32_t r = 0u; r < N; ++r) {
        const uint16_t* lin = bf16 + uint64_t(r) * K;
        float amax = 0.0f;
        for (uint32_t c = 0u; c < K; ++c) {
            const float v = megakernel::glimmer15::bf16_para_f32_g15(lin[c]);
            if (!std::isfinite(v)) throw std::runtime_error(std::string("non-finite BF16 weight in ") + rotulo);
            const float a = std::fabs(v);
            if (a > amax) amax = a;
        }
        const float s = (amax > 1.0e-30f) ? (amax / 127.0f) : 1.0f;
        const float inv = (amax > 1.0e-30f) ? (127.0f / amax) : 0.0f;
        esc[r] = s;
        int8_t* dst = q_i8.data() + uint64_t(r) * K;
        for (uint32_t c = 0u; c < K; ++c) {
            const float qf = std::nearbyint(megakernel::glimmer15::bf16_para_f32_g15(lin[c]) * inv);
            const int8_t qi = static_cast<int8_t>(std::clamp(qf, -127.0f, 127.0f));
            dst[c] = qi;
            if (qi < -32 || qi > 31) ++outliers_i8;
        }
    }
    m.escalas_f32 = static_cast<float*>(subir_bloco(esc.data(), size_t(N) * sizeof(float), rotulo));
    const uint64_t total_pesos_i8 = uint64_t(N) * uint64_t(K);
    if (usar_int8_6b_patch && (K % 64u) == 0u && (outliers_i8 * 64ull <= total_pesos_i8)) {
        const auto comp = comprimir_int8_6b_patch_cpu(q_i8.data(), N, K);
        if (comp.size() < q_i8.size()) {
            m.formato = FormatoMatrizGlimmer15::Int8Fixo6bPatch;
            m.dados = static_cast<uint8_t*>(subir_bloco(comp.data(), comp.size(), rotulo));
            dono.bytes_economizados_lossless += (q_i8.size() - comp.size());
            return m;
        }
    }
    m.formato = FormatoMatrizGlimmer15::INT8PorCanal;
    m.dados = static_cast<uint8_t*>(subir_bloco(q_i8.data(), q_i8.size(), rotulo));
    return m;
}

/**
 * Sobe diretamente uma matriz `MXFP4` já pré-convertida no disco (`U8 + E8M0`, `conversor_glimmer15.py`), comprimindo
 * opcionalmente as escalas em `Delta-E8M0` SMEM (`δ = 0`).
 *
 * @param dono contêiner RAII dono dos blocos no Pool Host Unificado
 * @param cat catálogo indexado de tensores `.safetensors`
 * @param prefixo prefixo do módulo sem `.weight`
 * @param N linhas esperadas
 * @param K colunas esperadas (`% 32 == 0`)
 * @param delta_e8m0 verdadeiro para comprimir escalas em `Delta-E8M0` SMEM
 * @param out_mat recebe o descritor `MatrizDensaGlimmer15GPU` quando o módulo está pré-empacotado em `MXFP4`
 * @return bool verdadeiro se o módulo foi encontrado e carregado como `MXFP4` pré-convertido
 * @throws std::runtime_error se as dimensões do tensor pré-convertido divergirem ou a alocação/cópia falhar
 * @llmdoc Retorna `false` sem alocar nada quando o checkpoint é `BF16` ou `NVFP4`.
 */
inline bool tentar_subir_mxfp4_direto_g15(
    PesosGlimmer15GPU& dono,
    const std::unordered_map<std::string, MetaTensorShardG15>& cat,
    const std::string& prefixo,
    uint32_t N,
    uint32_t K,
    bool delta_e8m0,
    megakernel::glimmer15::MatrizDensaGlimmer15GPU& out_mat
) {
    const auto it_w = cat.find(prefixo + ".weight");
    const auto it_s = cat.find(prefixo + ".weight_scale");
    const auto it_s2 = cat.find(prefixo + ".weight_scale_2");
    if (it_w == cat.end() || it_s == cat.end() || it_s2 != cat.end() ||
        it_w->second.dtype != "U8" || it_s->second.dtype != "U8") {
        return false;
    }
    const auto u4 = ler_bytes_tensor_g15(it_w->second);
    const auto e8 = ler_bytes_tensor_g15(it_s->second);
    if (u4.size() != size_t(N) * size_t(K / 2u) || e8.size() != size_t(N) * size_t(K / 32u) ||
        !shape_tensor_igual_g15(it_w->second.shape, {static_cast<int64_t>(N), static_cast<int64_t>(K / 2u)}) ||
        !shape_tensor_igual_g15(it_s->second.shape, {static_cast<int64_t>(N), static_cast<int64_t>(K / 32u)})) {
        throw std::runtime_error("glimmer15 loader: pre-packed MXFP4 shape mismatch for " + prefixo);
    }
    out_mat = {};
    out_mat.linhas = N;
    out_mat.colunas = K;
    out_mat.dados = static_cast<uint8_t*>(dono.alocar_gpu(u4.size(), prefixo.c_str()));
    copiar_h2d_exigido_g15(out_mat.dados, u4.data(), u4.size(), prefixo.c_str());
    if (delta_e8m0) {
        const auto delta = comprimir_delta_e8m0_cpu(e8.data(), static_cast<uint32_t>(e8.size()));
        out_mat.formato = megakernel::glimmer15::FormatoMatrizGlimmer15::MXFP4DeltaE8M0;
        out_mat.superblocos_delta = mxfp4_delta_e8m0::contar_superblocos_delta_e8m0(static_cast<uint32_t>(e8.size()));
        out_mat.escalas_e8m0 = static_cast<uint8_t*>(dono.alocar_gpu(delta.size(), prefixo.c_str()));
        copiar_h2d_exigido_g15(out_mat.escalas_e8m0, delta.data(), delta.size(), prefixo.c_str());
        if (e8.size() > delta.size()) dono.bytes_economizados_lossless += (e8.size() - delta.size());
    } else {
        out_mat.formato = megakernel::glimmer15::FormatoMatrizGlimmer15::MXFP4Bloco32;
        out_mat.escalas_e8m0 = static_cast<uint8_t*>(dono.alocar_gpu(e8.size(), prefixo.c_str()));
        copiar_h2d_exigido_g15(out_mat.escalas_e8m0, e8.data(), e8.size(), prefixo.c_str());
    }
    return true;
}

/**
 * Sobe um vetor `BF16 [D]` em streaming validando tamanho exato e finitude de todos os elementos.
 *
 * @param dono contêiner RAII dono dos blocos no Pool Host Unificado
 * @param cat catálogo indexado de tensores `.safetensors`
 * @param chave chave exata do tensor `BF16`
 * @param D quantidade esperada de elementos `uint16_t`
 * @return uint16_t* ponteiro device no Pool Host Unificado
 * @throws std::runtime_error se o tensor estiver ausente, com tamanho inválido, valor não-finito ou falha HIP/I/O
 * @llmdoc Reutiliza `subir_bf16_streaming_g15` (`<= 8 MiB` de buffer temporário no host).
 */
inline uint16_t* subir_vetor_bf16_g15(
    PesosGlimmer15GPU& dono,
    const std::unordered_map<std::string, MetaTensorShardG15>& cat,
    const std::string& chave,
    uint32_t D
) {
    return subir_bf16_streaming_g15(
        [&](size_t bytes, const char* ctx) -> void* { return dono.alocar_gpu(bytes, ctx); },
        cat,
        chave,
        uint64_t(D));
}

/**
 * Descritor pré-reservado de uma transferência de shard `.safetensors` para buffers device disjuntos no caminho QAT `INT4`.
 *
 * @llmdoc Todos os ponteiros device são pré-alocados sequencialmente na thread principal antes da fase paralela; as
 *   threads de shard leem apenas `cat` imutável e gravam em regiões `100%` disjuntas da GPU.
 */
struct TarefaUploadShardQATG15 {
    bool eh_vetor_bf16 = false;
    std::string rotulo;
    const MetaTensorShardG15* meta_principal = nullptr;  ///< BF16 `.weight` ou FQ4 `.weight_packed`
    const MetaTensorShardG15* meta_escala = nullptr;     ///< FQ4 `.weight_scale`
    const MetaTensorShardG15* meta_offset = nullptr;     ///< FQ4 `.weight_offset`
    uint16_t* dst_bf16 = nullptr;
    uint64_t num_elem_bf16 = 0ull;
    uint8_t* dst_fq4_dados = nullptr;
    uint32_t* dst_fq4_so = nullptr;
    uint32_t linhas_fatia = 0u;
    uint32_t colunas_k = 0u;
};

/**
 * Guarda RAII determinística que executa `join()` em todas as `std::thread` de leitura de shards mesmo sob exceção.
 *
 * @llmdoc Impede `std::terminate` caso a criação de uma thread subsequente ou o relançamento de erro ocorra.
 */
struct GuardaJoinThreadsShardG15 {
    std::vector<std::thread>& threads;

    ~GuardaJoinThreadsShardG15() noexcept {
        for (auto& t : threads) {
            if (t.joinable()) t.join();
        }
    }
};

/**
 * Valida o cabeçalho de um vetor `BF16 [D]`, pré-reserva seu ponteiro GPU em `dono` e registra a tarefa de leitura no shard.
 *
 * @param dono contêiner RAII dono dos superblocos no Pool Host Unificado
 * @param cat catálogo indexado de tensores `.safetensors`
 * @param chave chave exata do vetor `BF16`
 * @param D dimensão esperada `[D]`
 * @param tarefas lista sequencial de tarefas de upload por shard
 * @return uint16_t* ponteiro device pré-reservado
 * @throws std::runtime_error se o tensor estiver ausente ou com `dtype`/`shape`/`bytes` inválidos
 * @llmdoc Não realiza leitura de payload de disco na fase sequencial.
 */
inline uint16_t* preparar_upload_vetor_bf16_g15(
    PesosGlimmer15GPU& dono,
    const std::unordered_map<std::string, MetaTensorShardG15>& cat,
    const std::string& chave,
    uint32_t D,
    std::vector<TarefaUploadShardQATG15>& tarefas
) {
    const auto it = cat.find(chave);
    const uint64_t bytes_esp = uint64_t(D) * sizeof(uint16_t);
    if (it == cat.end() || it->second.dtype != "BF16" || it->second.bytes != bytes_esp ||
        !shape_tensor_igual_g15(it->second.shape, {static_cast<int64_t>(D)})) {
        throw std::runtime_error("glimmer15 loader: missing or invalid BF16 tensor (dtype/shape/bytes) " + chave);
    }
    auto* dst_gpu = static_cast<uint16_t*>(dono.alocar_gpu(static_cast<size_t>(bytes_esp), chave.c_str()));
    TarefaUploadShardQATG15 t{};
    t.eh_vetor_bf16 = true;
    t.rotulo = chave;
    t.meta_principal = &it->second;
    t.dst_bf16 = dst_gpu;
    t.num_elem_bf16 = uint64_t(D);
    tarefas.push_back(std::move(t));
    return dst_gpu;
}

/**
 * Valida cabeçalhos de `1..4` fatias QAT `FractionalQ4G256`, pré-reserva `dados` e `escalas_so_f16x2` em `dono` e gera
 * uma tarefa independente por fatia apontando para sua sub-região disjunta na GPU.
 *
 * @param dono contêiner RAII dono dos superblocos no Pool Host Unificado
 * @param cat catálogo indexado de tensores `.safetensors`
 * @param fatias fatias verticais a fundir (`linhas % 16 == 0`)
 * @param K dimensão de redução (`K % 256 == 0`)
 * @param flags_reservado0 flags de `MatrizDensaGlimmer15GPU::reservado_pad[0]`
 * @param rotulo rótulo diagnóstico do módulo
 * @param tarefas lista sequencial de tarefas de upload por shard
 * @return megakernel::glimmer15::MatrizDensaGlimmer15GPU descritor com ponteiros GPU já pré-reservados
 * @throws std::invalid_argument se `K` for inválido
 * @throws std::runtime_error se qualquer fatia estiver ausente ou com `dtype`/`shape`/`bytes` incompatíveis
 * @llmdoc Preserva exatamente a mesma ordem determinística de endereços GPU da carga sequencial.
 */
inline megakernel::glimmer15::MatrizDensaGlimmer15GPU preparar_upload_fatias_fq4_g15(
    PesosGlimmer15GPU& dono,
    const std::unordered_map<std::string, MetaTensorShardG15>& cat,
    std::span<const FatiaFonteFQ4G15> fatias,
    uint32_t K,
    uint8_t flags_reservado0,
    const char* rotulo,
    std::vector<TarefaUploadShardQATG15>& tarefas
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
            throw std::runtime_error(
                "glimmer15 loader: missing FractionalQ4G256 tensors (.weight_packed/.weight_scale/.weight_offset) for " +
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

    megakernel::glimmer15::MatrizDensaGlimmer15GPU m{};
    m.formato = megakernel::glimmer15::FormatoMatrizGlimmer15::FractionalQ4G256;
    m.reservado_pad[0] = flags_reservado0;
    m.linhas = n_total;
    m.colunas = K;

    const size_t stride_pk_linha = size_t(K / 2u);
    const size_t bytes_dados_tot = size_t(n_total) * stride_pk_linha;
    const size_t bytes_so_tot = size_t(n_total) * size_t(ng) * sizeof(uint32_t);
    m.dados = static_cast<uint8_t*>(dono.alocar_gpu(bytes_dados_tot, rotulo));
    m.escalas_so_f16x2 = static_cast<uint32_t*>(dono.alocar_gpu(bytes_so_tot, rotulo));

    uint32_t desl_n = 0u;
    for (const auto& f : fatias) {
        TarefaUploadShardQATG15 t{};
        t.eh_vetor_bf16 = false;
        t.rotulo = f.prefixo;
        t.meta_principal = &cat.at(f.prefixo + ".weight_packed");
        t.meta_escala = &cat.at(f.prefixo + ".weight_scale");
        t.meta_offset = &cat.at(f.prefixo + ".weight_offset");
        t.dst_fq4_dados = m.dados + uint64_t(desl_n) * stride_pk_linha;
        t.dst_fq4_so = m.escalas_so_f16x2 + uint64_t(desl_n) * uint64_t(ng);
        t.linhas_fatia = f.linhas;
        t.colunas_k = K;
        tarefas.push_back(std::move(t));
        desl_n += f.linhas;
    }
    return m;
}

/**
 * Executa uma `TarefaUploadShardQATG15` individual reutilizando os buffers de trabalho da thread do shard.
 *
 * @param t descritor imutável da fatia/vetor a ler e enviar para a GPU
 * @param stream_shard `std::ifstream` aberto sobre o shard principal da thread
 * @param caminho_shard caminho do shard associado a `stream_shard`
 * @param buf_bf16 buffer reutilizável para vetores `BF16`
 * @param buf_raw_pk buffer reutilizável para `.weight_packed` bruto
 * @param buf_tile_pk buffer reutilizável para ladrilhos `N16×K32Split16`
 * @param buf_sc buffer reutilizável para `.weight_scale` FP16
 * @param buf_of buffer reutilizável para `.weight_offset` FP16
 * @param buf_so buffer reutilizável para pares empacotados `scale|offset` `uint32_t`
 * @return void
 * @throws std::runtime_error em erro de leitura, valor não-finito ou falha `hipMemcpy`
 * @llmdoc Mantém `< 12 MiB` de memória temporária por thread (`< 48 MiB` totais nas `4` threads).
 */
inline void executar_tarefa_upload_qat_g15(
    const TarefaUploadShardQATG15& t,
    std::ifstream& stream_shard,
    const std::filesystem::path& caminho_shard,
    std::vector<uint16_t>& buf_bf16,
    std::vector<uint8_t>& buf_raw_pk,
    std::vector<uint8_t>& buf_tile_pk,
    std::vector<uint16_t>& buf_sc,
    std::vector<uint16_t>& buf_of,
    std::vector<uint32_t>& buf_so
) {
    auto ler_intervalo = [&](const MetaTensorShardG15& meta, uint64_t desl_bytes, void* dst, size_t n_bytes) {
        if (meta.arquivo == caminho_shard) {
            stream_shard.seekg(static_cast<std::streamoff>(meta.offset_absoluto + desl_bytes));
            if (!stream_shard.read(static_cast<char*>(dst), static_cast<std::streamsize>(n_bytes))) {
                throw std::runtime_error("glimmer15 loader: short read in shard " + caminho_shard.string() +
                                         " for " + t.rotulo);
            }
        } else {
            std::ifstream f_aux(meta.arquivo, std::ios::binary);
            if (!f_aux) {
                throw std::runtime_error("glimmer15 loader: failed to open auxiliary shard " + meta.arquivo.string());
            }
            f_aux.seekg(static_cast<std::streamoff>(meta.offset_absoluto + desl_bytes));
            if (!f_aux.read(static_cast<char*>(dst), static_cast<std::streamsize>(n_bytes))) {
                throw std::runtime_error("glimmer15 loader: short read in auxiliary shard " + meta.arquivo.string() +
                                         " for " + t.rotulo);
            }
        }
    };

    if (t.eh_vetor_bf16) {
        constexpr uint64_t ELEM_JANELA = 4ull << 20;
        const size_t cap_nec = static_cast<size_t>(std::min<uint64_t>(t.num_elem_bf16, ELEM_JANELA));
        if (buf_bf16.size() < cap_nec) buf_bf16.resize(cap_nec);
        uint64_t lidos = 0ull;
        while (lidos < t.num_elem_bf16) {
            const uint64_t n = std::min<uint64_t>(ELEM_JANELA, t.num_elem_bf16 - lidos);
            ler_intervalo(*t.meta_principal, lidos * sizeof(uint16_t), buf_bf16.data(),
                          static_cast<size_t>(n * sizeof(uint16_t)));
            for (uint64_t i = 0ull; i < n; ++i) {
                if ((buf_bf16[static_cast<size_t>(i)] & 0x7F80u) == 0x7F80u) {
                    throw std::runtime_error("glimmer15 loader: non-finite BF16 value in " + t.rotulo);
                }
            }
            copiar_h2d_exigido_g15(
                t.dst_bf16 + lidos, buf_bf16.data(), static_cast<size_t>(n * sizeof(uint16_t)), t.rotulo.c_str());
            lidos += n;
        }
        return;
    }

    constexpr uint32_t LINHAS_LOTE = 1024u;
    const uint32_t K = t.colunas_k;
    const uint32_t ng = K / 256u;
    const size_t stride_pk_linha = size_t(K / 2u);
    const uint32_t blocos_k32 = K >> 5;
    const uint32_t cap_lote = std::min<uint32_t>(LINHAS_LOTE, t.linhas_fatia);

    const size_t cap_pk = size_t(cap_lote) * stride_pk_linha;
    const size_t cap_so = size_t(cap_lote) * size_t(ng);
    if (buf_raw_pk.size() < cap_pk) buf_raw_pk.resize(cap_pk);
    if (buf_tile_pk.size() < cap_pk) buf_tile_pk.resize(cap_pk);
    if (buf_sc.size() < cap_so) buf_sc.resize(cap_so);
    if (buf_of.size() < cap_so) buf_of.resize(cap_so);
    if (buf_so.size() < cap_so) buf_so.resize(cap_so);

    for (uint32_t r0 = 0u; r0 < t.linhas_fatia; r0 += LINHAS_LOTE) {
        const uint32_t n_lote = std::min<uint32_t>(LINHAS_LOTE, t.linhas_fatia - r0);
        const size_t bytes_pk_lote = size_t(n_lote) * stride_pk_linha;
        const size_t elem_so_lote = size_t(n_lote) * size_t(ng);
        const size_t bytes_f16_lote = elem_so_lote * sizeof(uint16_t);

        ler_intervalo(*t.meta_principal, uint64_t(r0) * stride_pk_linha, buf_raw_pk.data(), bytes_pk_lote);
        ler_intervalo(*t.meta_escala, uint64_t(r0) * uint64_t(ng) * sizeof(uint16_t), buf_sc.data(), bytes_f16_lote);
        ler_intervalo(*t.meta_offset, uint64_t(r0) * uint64_t(ng) * sizeof(uint16_t), buf_of.data(), bytes_f16_lote);

        for (size_t i = 0u; i < elem_so_lote; ++i) {
            const uint16_t h_sc = buf_sc[i];
            const uint16_t h_of = buf_of[i];
            if ((h_sc & 0x7C00u) == 0x7C00u || (h_of & 0x7C00u) == 0x7C00u) {
                throw std::runtime_error("glimmer15 loader: non-finite FP16 scale/offset in " + t.rotulo);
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

        copiar_h2d_exigido_g15(
            t.dst_fq4_dados + uint64_t(r0) * stride_pk_linha, buf_tile_pk.data(), bytes_pk_lote, t.rotulo.c_str());
        copiar_h2d_exigido_g15(
            t.dst_fq4_so + uint64_t(r0) * uint64_t(ng), buf_so.data(), elem_so_lote * sizeof(uint32_t), t.rotulo.c_str());
    }
}

/**
 * Agrupa as tarefas pré-reservadas por shard `.safetensors`, ordena cada shard por `offset_absoluto` crescente e
 * executa a leitura + empacotamento `N16×K32Split16` + upload H2D em paralelo com até `4` threads (`1` por shard).
 *
 * @param tarefas lista completa de tarefas pré-reservadas
 * @return void
 * @throws std::runtime_error se qualquer thread encontrar shard ilegível, tensor não-finito ou falha HIP
 * @llmdoc Usa `GuardaJoinThreadsShardG15` RAII para garantir `join()` determinístico antes de propagar exceções.
 */
inline void executar_uploads_shards_qat_paralelo_g15(const std::vector<TarefaUploadShardQATG15>& tarefas) {
    if (tarefas.empty()) return;

    struct GrupoShard {
        std::filesystem::path arquivo;
        std::vector<const TarefaUploadShardQATG15*> itens;
    };
    std::vector<GrupoShard> grupos;
    std::unordered_map<std::string, size_t> indice_por_shard;
    for (const auto& t : tarefas) {
        const std::string chave_arq = t.meta_principal->arquivo.string();
        auto it = indice_por_shard.find(chave_arq);
        if (it == indice_por_shard.end()) {
            const size_t idx = grupos.size();
            indice_por_shard.emplace(chave_arq, idx);
            grupos.push_back(GrupoShard{t.meta_principal->arquivo, {&t}});
        } else {
            grupos[it->second].itens.push_back(&t);
        }
    }
    for (auto& g : grupos) {
        std::sort(g.itens.begin(), g.itens.end(),
                  [](const TarefaUploadShardQATG15* a, const TarefaUploadShardQATG15* b) noexcept {
                      return a->meta_principal->offset_absoluto < b->meta_principal->offset_absoluto;
                  });
    }

    int dev_hip = 0;
    const hipError_t err_dev = hipGetDevice(&dev_hip);
    if (err_dev != hipSuccess) {
        throw std::runtime_error(std::string("glimmer15 loader: hipGetDevice failed: ") + hipGetErrorString(err_dev));
    }

    auto rodar_grupo = [](const GrupoShard& g, int device_id, const std::atomic<bool>* flag_abortar) {
        const hipError_t e_set = hipSetDevice(device_id);
        if (e_set != hipSuccess) {
            throw std::runtime_error(std::string("glimmer15 loader: hipSetDevice failed in shard worker: ") +
                                     hipGetErrorString(e_set));
        }
        std::ifstream f_sh(g.arquivo, std::ios::binary);
        if (!f_sh) {
            throw std::runtime_error("glimmer15 loader: failed to open shard stream " + g.arquivo.string());
        }
        std::vector<uint16_t> buf_bf16;
        std::vector<uint8_t> buf_raw_pk;
        std::vector<uint8_t> buf_tile_pk;
        std::vector<uint16_t> buf_sc;
        std::vector<uint16_t> buf_of;
        std::vector<uint32_t> buf_so;
        for (const TarefaUploadShardQATG15* item : g.itens) {
            if (flag_abortar != nullptr && flag_abortar->load(std::memory_order_relaxed)) return;
            executar_tarefa_upload_qat_g15(
                *item, f_sh, g.arquivo, buf_bf16, buf_raw_pk, buf_tile_pk, buf_sc, buf_of, buf_so);
        }
    };

    if (grupos.size() == 1u) {
        rodar_grupo(grupos[0], dev_hip, nullptr);
        return;
    }

    const size_t num_threads = std::min<size_t>(4u, grupos.size());
    std::atomic<size_t> proximo_grupo{0u};
    std::atomic<bool> abortar{false};
    std::mutex mtx_erro;
    std::exception_ptr primeiro_erro = nullptr;

    std::vector<std::thread> workers;
    workers.reserve(num_threads);
    {
        GuardaJoinThreadsShardG15 guarda_join{workers};
        for (size_t w = 0u; w < num_threads; ++w) {
            workers.emplace_back([&]() {
                try {
                    while (!abortar.load(std::memory_order_relaxed)) {
                        const size_t idx = proximo_grupo.fetch_add(1u, std::memory_order_relaxed);
                        if (idx >= grupos.size()) break;
                        rodar_grupo(grupos[idx], dev_hip, &abortar);
                    }
                } catch (...) {
                    abortar.store(true, std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lk(mtx_erro);
                    if (!primeiro_erro) primeiro_erro = std::current_exception();
                }
            });
        }
    }
    if (primeiro_erro) {
        std::rethrow_exception(primeiro_erro);
    }
}

}  // namespace detalhe_carga_g15

/**
 * Carrega em streaming todos os pesos residentes de texto do Muse Glimmer 1.5 (`30B`) no Pool Host Unificado.
 *
 * @param pasta_pesos diretório com `config.json` e os shards `.safetensors` (`INT4`, `BF16`, `NAPKIN MXFP4` ou `NVFP4`)
 * @param modo `ModoCargaGlimmer15::NormalINT8` ou `ModoCargaGlimmer15::FastMXFP4`
 * @param delta_e8m0 habilita compressão `Delta-E8M0` SMEM lossless nos bancos MXFP4 (`true` por padrão)
 * @param int8_6b_patch habilita compressão `Int8-6b-Patch` lossless nos bancos INT8 derivados de BF16 (`true` por padrão)
 * @return PesosGlimmer15GPU contêiner RAII completo e validado
 * @throws std::runtime_error se houver tensor desconhecido, formato incompatível, shard truncado ou falha HIP
 * @llmdoc Quando `pasta_pesos` contém o checkpoint oficial QAT `meta-models/Muse-Glimmer-1.5-30B-INT4` (`*.weight_packed`
 *   U8 + `*.weight_scale` F16 + `*.weight_offset` F16, `gs = 256`), carrega diretamente em
 *   `FormatoMatrizGlimmer15::FractionalQ4G256` (`N16×K32Split16`, `reservado_pad[0] = 0u`, incluindo `embed_tokens` e
 *   `lm_head`) tanto em `NormalINT8` quanto em `FastMXFP4`, em streaming `< 32 MiB` de RAM host sem intermediário BF16.
 */
inline PesosGlimmer15GPU carregar_pesos_glimmer15_gpu(
    const std::filesystem::path& pasta_pesos,
    ModoCargaGlimmer15 modo = ModoCargaGlimmer15::NormalINT8,
    bool delta_e8m0 = true,
    bool int8_6b_patch = true
) {
    using namespace detalhe_carga_g15;
    const auto cat = indexar_pasta_safetensors_g15(pasta_pesos);

    // Recusa qualquer tensor desconhecido antes de alocar memória (fail-loud!)
    for (const auto& [nome, _] : cat) {
        const auto cl = classificar_tensor_glimmer15(nome);
        if (cl.grupo == GrupoTensorGlimmer15::Desconhecido) {
            throw std::runtime_error("glimmer15 loader: unrecognized tensor in checkpoint: " + nome);
        }
    }

    PesosGlimmer15GPU p{};
    p.modo = modo;
    p.delta_e8m0 = delta_e8m0;
    p.int8_6b_patch = int8_6b_patch;

    constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);
    constexpr uint32_t I = uint32_t(dimensoes_glimmer15::INTERMEDIARIO);
    constexpr uint32_t V = uint32_t(dimensoes_glimmer15::VOCABULARIO);
    auto alinhar_256 = [](size_t b) constexpr noexcept -> size_t { return (b + 255u) & ~size_t(255u); };

    const bool eh_qat_fq4 =
        cat.count("model.language_model.layers.0.self_attn.q_proj.weight_packed") > 0u ||
        cat.count("model.language_model.layers.0.self_attn.qkv_gate_proj.weight_packed") > 0u ||
        cat.count("model.language_model.embed_tokens.weight_packed") > 0u;

    if (eh_qat_fq4) {
        // Caminho nativo QAT INT4 (`meta-models/Muse-Glimmer-1.5-30B-INT4`, 4 shards):
        // 1) Pré-aloca `globals_meta_superblock` alinhado a páginas 2 MiB;
        // 2) Pré-reserva sequencialmente todos os ponteiros GPU em superblocos alinhados a 2 MiB;
        // 3) Faz leitura + empacotamento N16×K32Split16 + upload H2D em paralelo com até 4 threads (1 por shard).
        auto bytes_fq4_256 = [&](uint32_t N_mat, uint32_t K_mat) constexpr noexcept -> size_t {
            return alinhar_256((size_t(N_mat) * size_t(K_mat)) / 2u) +
                   alinhar_256(size_t(N_mat) * size_t(K_mat / 256u) * sizeof(uint32_t));
        };
        const size_t bytes_norm_h = alinhar_256(size_t(H) * sizeof(uint16_t));
        const size_t bytes_meta_globais =
            (1u + 4u * size_t(dimensoes_glimmer15::CAMADAS)) * bytes_norm_h +
            2u * alinhar_256(size_t(V) * size_t(H / 256u) * sizeof(uint32_t));
        p.reservar_superbloco(bytes_meta_globais, "glimmer15.globals_meta_superblock");

        std::vector<TarefaUploadShardQATG15> tarefas;
        tarefas.reserve(512u);

        p.norm_final = preparar_upload_vetor_bf16_g15(p, cat, "model.language_model.norm.weight", H, tarefas);
        {
            const FatiaFonteFQ4G15 f_emb{"model.language_model.embed_tokens", V};
            p.embed_tokens = preparar_upload_fatias_fq4_g15(
                p, cat, std::span<const FatiaFonteFQ4G15>(&f_emb, 1u), H, /*flags_reservado0=*/0u, "embed_tokens", tarefas);
        }
        {
            const FatiaFonteFQ4G15 f_lm{"lm_head", V};
            p.lm_head = preparar_upload_fatias_fq4_g15(
                p, cat, std::span<const FatiaFonteFQ4G15>(&f_lm, 1u), H, /*flags_reservado0=*/0u, "lm_head", tarefas);
        }
        for (int c = 0; c < dimensoes_glimmer15::CAMADAS; ++c) {
            const std::string pfx = "model.language_model.layers." + std::to_string(c) + ".";
            auto& L = p.camadas[size_t(c)];
            L.input_layernorm            = preparar_upload_vetor_bf16_g15(p, cat, pfx + "input_layernorm.weight", H, tarefas);
            L.post_attention_layernorm   = preparar_upload_vetor_bf16_g15(p, cat, pfx + "post_attention_layernorm.weight", H, tarefas);
            L.pre_feedforward_layernorm  = preparar_upload_vetor_bf16_g15(p, cat, pfx + "pre_feedforward_layernorm.weight", H, tarefas);
            L.post_feedforward_layernorm = preparar_upload_vetor_bf16_g15(p, cat, pfx + "post_feedforward_layernorm.weight", H, tarefas);
        }

        // Pré-reserva ANTES dos super-blocos de `Segment 3` (`layers_pair_superblock`) `6` super-blocos quentes `<= 43 MiB`
        // (`<= 45 MiB` brutos <= `48 MiB`) no `localHeap` do `Segment 0`: `qkv_gate [8704, 6656] + o_proj [6656, 4096]`
        // das camadas `0..3` (`4 × 41,89 MiB = 167,56 MiB`) e `o_proj [6656, 4096]` das camadas `4..9` em dois blocos de
        // `3` camadas (`2 × 40,22 MiB = 80,44 MiB`), elevando `GPU Dedicated` de `248,8 MiB` para `~415..440 MiB` sem
        // adicionar `1` byte extra de RAM e mantendo o restante das camadas `0..51` contíguo no `Segment 3`.
        constexpr int CAMADAS_QKVG_SEG0 = 4;
        constexpr int CAMADAS_OPROJ_SEG0 = 10;
        const size_t bytes_qkv_fq4 = bytes_fq4_256(uint32_t(dimensoes_glimmer15::DIM_QKV_GATE), H);
        const size_t bytes_oproj_fq4 = bytes_fq4_256(H, 4096u);
        const size_t bytes_ffn_fq4 = bytes_fq4_256(2u * I, H) + bytes_fq4_256(H, I);

        auto preparar_qkv_gate_camada = [&](int idx_c) {
            const std::string pfx_c = "model.language_model.layers." + std::to_string(idx_c) + ".";
            const std::string rot_qkvg = pfx_c + "self_attn.qkv_gate_proj";
            if (cat.count(rot_qkvg + ".weight_packed") > 0u) {
                const FatiaFonteFQ4G15 f_qkvg{rot_qkvg, uint32_t(dimensoes_glimmer15::DIM_QKV_GATE)};
                p.camadas[size_t(idx_c)].qkv_gate = preparar_upload_fatias_fq4_g15(
                    p, cat, std::span<const FatiaFonteFQ4G15>(&f_qkvg, 1u), H, 0u, rot_qkvg.c_str(), tarefas);
            } else {
                const std::array<FatiaFonteFQ4G15, 4> fatias_qkvg = {{
                    {pfx_c + "self_attn.q_proj", 4096u},
                    {pfx_c + "self_attn.gate_proj", 4096u},
                    {pfx_c + "self_attn.k_proj", 256u},
                    {pfx_c + "self_attn.v_proj", 256u},
                }};
                p.camadas[size_t(idx_c)].qkv_gate =
                    preparar_upload_fatias_fq4_g15(p, cat, fatias_qkvg, H, 0u, rot_qkvg.c_str(), tarefas);
            }
        };

        auto preparar_oproj_camada = [&](int idx_c) {
            const std::string rot_o =
                "model.language_model.layers." + std::to_string(idx_c) + ".self_attn.o_proj";
            const FatiaFonteFQ4G15 f_o{rot_o, H};
            p.camadas[size_t(idx_c)].o_proj = preparar_upload_fatias_fq4_g15(
                p, cat, std::span<const FatiaFonteFQ4G15>(&f_o, 1u), 4096u, 0u, rot_o.c_str(), tarefas);
        };

        for (int c = 0; c < CAMADAS_QKVG_SEG0; ++c) {
            p.reservar_superbloco(bytes_qkv_fq4 + bytes_oproj_fq4, "glimmer15.qkvg_oproj_seg0_46m_superblock");
            preparar_qkv_gate_camada(c);
            preparar_oproj_camada(c);
        }

        for (int c = CAMADAS_QKVG_SEG0; c < CAMADAS_OPROJ_SEG0; c += 3) {
            const int qtd_o = std::min(3, CAMADAS_OPROJ_SEG0 - c);
            p.reservar_superbloco(
                size_t(qtd_o) * bytes_oproj_fq4,
                "glimmer15.oproj_trio_seg0_46m_superblock");
            for (int k = 0; k < qtd_o; ++k) {
                preparar_oproj_camada(c + k);
            }
        }

        auto bytes_camada_seg3 = [&](int idx_c) constexpr noexcept -> size_t {
            return bytes_ffn_fq4 +
                   ((idx_c < CAMADAS_QKVG_SEG0) ? 0u : bytes_qkv_fq4) +
                   ((idx_c < CAMADAS_OPROJ_SEG0) ? 0u : bytes_oproj_fq4);
        };

        for (int c = 0; c < dimensoes_glimmer15::CAMADAS; ++c) {
            if ((c & 1) == 0) {
                size_t bytes_par = bytes_camada_seg3(c);
                if (c + 1 < dimensoes_glimmer15::CAMADAS) {
                    bytes_par += bytes_camada_seg3(c + 1);
                }
                p.reservar_superbloco(bytes_par, "glimmer15.layers_pair_superblock");
            }
            const std::string pfx = "model.language_model.layers." + std::to_string(c) + ".";
            auto& L = p.camadas[size_t(c)];

            // qkv_gate [8704, 6656] (camada 0 já alocada em super-bloco <= 46 MiB no Segment 0)
            if (c >= CAMADAS_QKVG_SEG0) {
                preparar_qkv_gate_camada(c);
            }

            // o_proj [6656, 4096] (camadas 0..3 já alocadas em 2 super-blocos <= 46 MiB no Segment 0)
            if (c >= CAMADAS_OPROJ_SEG0) {
                preparar_oproj_camada(c);
            }

            // gate_up [39936, 6656] = [gate_proj(19968) | up_proj(19968)]
            const std::string rot_gu = pfx + "mlp.gate_up_proj";
            if (cat.count(rot_gu + ".weight_packed") > 0u) {
                const FatiaFonteFQ4G15 f_gu{rot_gu, 2u * I};
                L.gate_up = preparar_upload_fatias_fq4_g15(
                    p, cat, std::span<const FatiaFonteFQ4G15>(&f_gu, 1u), H, 0u, rot_gu.c_str(), tarefas);
            } else {
                const std::array<FatiaFonteFQ4G15, 2> fatias_gu = {{
                    {pfx + "mlp.gate_proj", I},
                    {pfx + "mlp.up_proj", I},
                }};
                L.gate_up = preparar_upload_fatias_fq4_g15(p, cat, fatias_gu, H, 0u, rot_gu.c_str(), tarefas);
            }

            // down_proj [6656, 19968]
            {
                const std::string rot_dn = pfx + "mlp.down_proj";
                const FatiaFonteFQ4G15 f_dn{rot_dn, H};
                L.down_proj = preparar_upload_fatias_fq4_g15(
                    p, cat, std::span<const FatiaFonteFQ4G15>(&f_dn, 1u), I, 0u, rot_dn.c_str(), tarefas);
            }
        }

        executar_uploads_shards_qat_paralelo_g15(tarefas);
        p.validar_completude();
        return p;
    }

    const bool mxfp4_camadas = (modo == ModoCargaGlimmer15::FastMXFP4);
    if (!mxfp4_camadas) {
        // Recusa fail-loud modo Normal INT8 quando o checkpoint em disco já está pré-reduzido a 4 bits FP4 (MXFP4/NVFP4):
        // re-quantizar MXFP4/NVFP4 -> BF16 -> INT8 consumiria ~25 GiB sem recuperar precisão.
        const bool camada0_ja_fp4 =
            cat.count("model.language_model.layers.0.self_attn.qkv_gate_proj.weight_scale") > 0u ||
            cat.count("model.language_model.layers.0.self_attn.q_proj.weight_scale") > 0u ||
            cat.count("model.language_model.layers.0.self_attn.o_proj.weight_scale") > 0u;
        if (camada0_ja_fp4) {
            throw std::runtime_error(
                "muse-glimmer-1.5: Normal INT8 mode requires BF16 or official QAT INT4 weights on disk, but this "
                "checkpoint was converted in 4-bit MXFP4/NVFP4 (--fast) format; start the resident with --fast or "
                "use BF16 / QAT INT4 weights");
        }
    }

    // 1) Pré-reserva `globals_meta_superblock` (`<= 43 MiB <= 128 MiB`, residente no `Segment 0`) com todas as `209` normas
    p.reservar_superbloco(
        (1u + 4u * size_t(dimensoes_glimmer15::CAMADAS)) * alinhar_256(size_t(H) * sizeof(uint16_t)) +
            2u * alinhar_256(size_t(V) * sizeof(float)),
        "glimmer15.globals_meta_superblock");
    p.norm_final = subir_vetor_bf16_g15(p, cat, "model.language_model.norm.weight", H);
    {
        const auto emb = ler_matriz_como_bf16_g15(cat, "model.language_model.embed_tokens", V, H);
        p.embed_tokens = subir_matriz_bf16_para_gpu(
            p, emb.data(), V, H, false, delta_e8m0, int8_6b_patch, "embed_tokens");
    }
    {
        const auto lm = ler_matriz_como_bf16_g15(cat, "lm_head", V, H);
        p.lm_head = subir_matriz_bf16_para_gpu(p, lm.data(), V, H, false, delta_e8m0, int8_6b_patch, "lm_head");
    }
    for (int c = 0; c < dimensoes_glimmer15::CAMADAS; ++c) {
        const std::string pfx = "model.language_model.layers." + std::to_string(c) + ".";
        auto& L = p.camadas[size_t(c)];
        L.input_layernorm            = subir_vetor_bf16_g15(p, cat, pfx + "input_layernorm.weight", H);
        L.post_attention_layernorm   = subir_vetor_bf16_g15(p, cat, pfx + "post_attention_layernorm.weight", H);
        L.pre_feedforward_layernorm  = subir_vetor_bf16_g15(p, cat, pfx + "pre_feedforward_layernorm.weight", H);
        L.post_feedforward_layernorm = subir_vetor_bf16_g15(p, cat, pfx + "post_feedforward_layernorm.weight", H);
    }

    // 2) 52 camadas híbridas [Local SWA-2048 x 3, Global NoPE x 1]
    for (int c = 0; c < dimensoes_glimmer15::CAMADAS; ++c) {
        const std::string pfx = "model.language_model.layers." + std::to_string(c) + ".";
        auto& L = p.camadas[size_t(c)];

        // qkv_gate [8704, 6656] = [q(4096) | gate(4096) | k(256) | v(256)]
        if (!(mxfp4_camadas && tentar_subir_mxfp4_direto_g15(
                p, cat, pfx + "self_attn.qkv_gate_proj", dimensoes_glimmer15::DIM_QKV_GATE, H, delta_e8m0, L.qkv_gate))) {
            std::vector<uint16_t> qkvg(size_t(dimensoes_glimmer15::DIM_QKV_GATE) * H);
            if (cat.count(pfx + "self_attn.qkv_gate_proj.weight")) {
                qkvg = ler_matriz_como_bf16_g15(cat, pfx + "self_attn.qkv_gate_proj", dimensoes_glimmer15::DIM_QKV_GATE, H);
            } else {
                const auto q = ler_matriz_como_bf16_g15(cat, pfx + "self_attn.q_proj", 4096u, H);
                const auto g = ler_matriz_como_bf16_g15(cat, pfx + "self_attn.gate_proj", 4096u, H);
                const auto k = ler_matriz_como_bf16_g15(cat, pfx + "self_attn.k_proj", 256u, H);
                const auto v = ler_matriz_como_bf16_g15(cat, pfx + "self_attn.v_proj", 256u, H);
                std::memcpy(qkvg.data(),                        q.data(), q.size() * 2u);
                std::memcpy(qkvg.data() + size_t(4096u) * H,    g.data(), g.size() * 2u);
                std::memcpy(qkvg.data() + size_t(8192u) * H,    k.data(), k.size() * 2u);
                std::memcpy(qkvg.data() + size_t(8448u) * H,    v.data(), v.size() * 2u);
            }
            L.qkv_gate = subir_matriz_bf16_para_gpu(
                p, qkvg.data(), dimensoes_glimmer15::DIM_QKV_GATE, H, mxfp4_camadas, delta_e8m0, int8_6b_patch, "qkv_gate");
        }

        // o_proj [6656, 4096]
        if (!(mxfp4_camadas && tentar_subir_mxfp4_direto_g15(
                p, cat, pfx + "self_attn.o_proj", H, 4096u, delta_e8m0, L.o_proj))) {
            const auto o = ler_matriz_como_bf16_g15(cat, pfx + "self_attn.o_proj", H, 4096u);
            L.o_proj = subir_matriz_bf16_para_gpu(
                p, o.data(), H, 4096u, mxfp4_camadas, delta_e8m0, int8_6b_patch, "o_proj");
        }

        // gate_up [39936, 6656] = [gate(19968) | up(19968)]
        if (!(mxfp4_camadas && tentar_subir_mxfp4_direto_g15(
                p, cat, pfx + "mlp.gate_up_proj", 2u * I, H, delta_e8m0, L.gate_up))) {
            std::vector<uint16_t> gu(size_t(2u * I) * H);
            if (cat.count(pfx + "mlp.gate_up_proj.weight")) {
                gu = ler_matriz_como_bf16_g15(cat, pfx + "mlp.gate_up_proj", 2u * I, H);
            } else {
                const auto ga = ler_matriz_como_bf16_g15(cat, pfx + "mlp.gate_proj", I, H);
                const auto up = ler_matriz_como_bf16_g15(cat, pfx + "mlp.up_proj", I, H);
                std::memcpy(gu.data(),                ga.data(), ga.size() * 2u);
                std::memcpy(gu.data() + size_t(I) * H, up.data(), up.size() * 2u);
            }
            L.gate_up = subir_matriz_bf16_para_gpu(
                p, gu.data(), 2u * I, H, mxfp4_camadas, delta_e8m0, int8_6b_patch, "gate_up");
        }

        // down_proj [6656, 19968]
        if (!(mxfp4_camadas && tentar_subir_mxfp4_direto_g15(
                p, cat, pfx + "mlp.down_proj", H, I, delta_e8m0, L.down_proj))) {
            const auto dn = ler_matriz_como_bf16_g15(cat, pfx + "mlp.down_proj", H, I);
            L.down_proj = subir_matriz_bf16_para_gpu(
                p, dn.data(), H, I, mxfp4_camadas, delta_e8m0, int8_6b_patch, "down_proj");
        }
    }

    p.validar_completude();
    return p;
}

using megakernel::glimmer15::carregar_pesos_dflash2_g15;

/**
 * Contêiner RAII dos pesos residentes do proponente oficial `DFlash2DraftModel`
 * (`Muse-Glimmer-1.5-30B-INT4-assistant` / `Muse-Glimmer-1.5-30B-assistant`).
 *
 * @llmdoc Delega a carga para `megakernel::glimmer15::carregar_pesos_dflash2_g15`, que mantém todos os blocos
 *   `BlocoPoolHostUnificado` em `pesos.alocacoes_pool_` e libera-os no destrutor de `PesosDFlash2G15GPU`. O campo
 *   `arena_raii.bytes_alocados_total` espelha `pesos.bytes_alocados_total` (com `arena_raii.alocacoes_pool_` vazio)
 *   para manter a contabilidade `ExecutorGlimmer15HIP::bytes_alocados_gpu()` exata.
 */
struct DonoPesosDFlash2G15GPU {
    megakernel::glimmer15::PesosDFlash2G15GPU pesos{};
    PesosGlimmer15GPU arena_raii{};

    /**
     * Carrega e valida `config.json` + `model.safetensors` (`153` tensores QAT `INT4-assistant` direto em
     * `FractionalQ4G256` `W4A16 BF16` sem requantizar para `MXFP4`, `81` tensores `BF16` ou `153` tensores `NVFP4`).
     *
     * @param pasta_df2 caminho do diretório contendo `config.json` e `model.safetensors` do drafter
     * @param aloc_seg0 sub-alocador opcional sobre os blocos pré-reservados de `128 MiB` do `Segment 0`
     * @return void
     * @throws std::runtime_error se `config.json` divergir do contrato `T = 16`, houver tensor desconhecido ou falha HIP/I/O
     * @llmdoc Sincroniza `arena_raii.bytes_alocados_total` com `pesos.bytes_alocados_total` sem duplicar posse RAII.
     */
    void carregar(
        const std::filesystem::path& pasta_df2,
        std::shared_ptr<megakernel::glimmer15::SubAlocadorSeg0Glimmer15> aloc_seg0 = nullptr
    ) {
        arena_raii.liberar();
        pesos = megakernel::glimmer15::carregar_pesos_dflash2_g15(pasta_df2, std::move(aloc_seg0));
        arena_raii.bytes_alocados_total = pesos.bytes_alocados_total;
    }
};

}  // namespace megakernel::host_win::glimmer15
