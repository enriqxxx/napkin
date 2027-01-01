/**
 * Executor HIP nativo multi-arch RDNA 3.5 (`gfx1150`, `gfx1151`, `gfx1152`) das `52` camadas híbridas
 * `[Local SWA-2048 × 3, Global NoPE × 1]`, pipeline Zero-Drain `100%` NPU XDNA 2 e proponente especulativo paralelo
 * `DFlash2DraftModel` (`T = 16`: `1` âncora + `15` propostas, `δ = 0`) do Muse Glimmer 1.5 (`30B`, contexto nativo `1M`).
 *
 * Responsabilidades:
 * - gerenciar o pool dinâmico compartilhado de páginas KV globais (`13` camadas NoPE, `16` tokens/página, `6,50 KiB/token`
 *   em `FP8 E4M3` -> `131.072` tokens = `832 MiB`, `1.048.576` tokens `1M` = `6,50 GiB`) e os `39` anéis circulares fixos
 *   `SWA-2048` por vaga (`4096` slots BF16 = `156,00 MiB` fixos independentemente de `1M` de contexto, rewind `O(1)`);
 * - construir na abertura o plano de triagem de `2 bits` + `64` colunas exatas da `lm_head` (`202.048 × 6.656`) como
 *   fallback para checkpoints não-QAT, enquanto no checkpoint oficial QAT `FractionalQ4G256` executa `lm_head` via WMMA
 *   direto (`lancar_cabeca_argmax_wmma_m16_g15` em `M >= 1` com paridade `0 ULP` e `lancar_seletor_caminhada_wmma_fq4_t16_g15`
 *   no `DFlash2` em `~4,1 ms`), preservando `argmax` com `δ = 0` exato sob `final_logit_softcapping = 20.0f`;
 * - orquestrar o co-processamento 100% paralelo NPU XDNA 2 + GPU RDNA 3.5 em `executar_prefill_bloco` (contratos largos
 *   `FORMA_M2048_K2048_N4096` com fila ERT 4-profunda e anel coerente assimétrico de `8` slots `A` e `16` slots `C` no
 *   ponto iso-latência: overlap `100%` paralelo de `attn_gate [4096..8192)` na NPU com `Q + KV + RoPE + FlashAttention`
 *   na GPU seguido de `o_proj` `100%` GPU fora de `--eco-mode` ou `100%` NPU em `--eco-mode` `< 40 W`, `gate_up` com
 *   `5 × 4.096 = 20.480` canais NPU fora de eco (`3` faixas em eco) em `1` quantização `A`, `down_proj` com
 *   `K = 6.144 × N = 4.096` na NPU + GPU fora de eco (`K = 12.288` em eco na NPU + GPU sem RMW, com `SwiGLU` BF16 parcial
 *   `[M, 6144]` = `24 MiB` contíguo no MALL), fusão `lancar_rmsnorm_quantizar_qat_int8_g15` +
 *   `lancar_gemm_fq4_x_ja_quantizado_g15` sem releitura de `X_norm` nem re-quantização em `M = 1`, `M = 2..16` e `M > 16`,
 *   atenção `lancar_atencao_gqa16_wmma_g15` e poda `δ = 0` dos taps `DFlash2` fora da janela `SWA-2048`);
 * - executar `DFlash2 T = 16` com projeções fundidas `qkv_proj [6144, 6656]` e `gate_up_proj [39936, 6656]` (`[1, 13,
 *   25, 37, 49]` taps zero-copy + `CandidateSelector` `rank=256, top_k=16` + `IndiceLookupRolanteO1` O(1) +
 *   encadeamento GPU `0,00 ms`) seguido de `verify(M <= 16)` com aceitação `δ = 0` tanto em `T = 0` (`argmax`) quanto
 *   em `T > 0` (`Gumbel-Max` / `top_p` / `top_k` via `amostragem_espalhada_m16.h`), `logprobs` FP64 GPU e aliasing sem
 *   perda de buffers temporalmente disjuntos na arena;
 * - executar `executar_prefill_lote_curto` (`bloco_lote`, `2 <= K <= 4`, `M_total <= 2048`) em varredura única das `52`
 *   camadas para lotes homogêneos e particionada por acelerador para lotes mistos (engajando a NPU XDNA 2 por vaga
 *   estritamente quando `n_b >= limiar_m_npu_()`), com injeção dos `5` taps do `DFlash2` e `lm_head` com paridade `0 ULP`.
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
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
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
#include "pool_host_unificado.h"

namespace megakernel::host_win::glimmer15 {

/** Converte erro HIP em `std::runtime_error` explícito. */
inline void exigir_hip_g15(hipError_t err, const char* etapa) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("ExecutorGlimmer15HIP (") + etapa + "): " + hipGetErrorString(err));
    }
}

/**
 * Confere `hipGetLastError()` imediatamente após um lançamento de kernel (`fail-loud`).
 *
 * @param etapa identificador do lançamento verificado
 * @return void
 * @throws std::runtime_error se `hipGetLastError() != hipSuccess`
 * @llmdoc Garante falha imediata e auditável em caso de erro de configuração ou lançamento HIP.
 */
inline void checar_lancamento_g15(const char* etapa) {
    exigir_hip_g15(hipGetLastError(), etapa);
}

/**
 * Monta na GPU o vetor de IDs `[ancora_id, DF2_MASK_TOKEN_ID, ..., DF2_MASK_TOKEN_ID]` (`largura_t <= 16`) sem cópia H2D,
 * permitindo que `lancar_embedding_norm_mat_g15` (`aplicar_embed_norm = false`) alimente o `DFlash2` em qualquer formato
 * residente de `embed_tokens` (`FractionalQ4G256`, `Int8Fixo6bPatch`, `INT8`, `MXFP4` ou `BF16`).
 *
 * @param ids_out `[largura_t]` `int32_t` buffer device de saída
 * @param ancora_id token âncora na posição `0`
 * @param largura_t largura `T` do bloco especulativo (`1..16`)
 * @return void
 * @llmdoc Grid: `(1)`, Block: `(32)`, `0 B/lane` de Scratch/spill.
 */
__global__ __launch_bounds__(32, 8)
inline void preencher_bloco_ids_mascara_df2_g15(
    int32_t* __restrict__ ids_out,
    int32_t ancora_id,
    uint32_t largura_t
) {
    const uint32_t t = threadIdx.x;
    if (t < largura_t) {
        ids_out[t] = (t == 0u) ? ancora_id : dimensoes_glimmer15::DF2_MASK_TOKEN_ID;
    }
}

/**
 * Descritor C-POD por valor dos índices `[0 .. K - 1]` das últimas linhas de cada vaga num prefill curto coalescido
 * (`bloco_lote`, `2 <= K <= 4`, `M_total <= 2048`) para extração e normalização final em lançamento único.
 *
 * @llmdoc Cada entrada `idx_linha[b]` aponta para `m_offset[b + 1] - 1` no buffer residual concatenado `[M_total, 6656]`.
 */
struct IndicesFinaisPrefillLoteG15 {
    uint32_t n_vagas = 0u;
    uint32_t idx_linha[megakernel::glimmer15::MAX_VAGAS_LOTE_G15] = {};
};

/**
 * Extrai e aplica `MuseGlimmerRMSNorm` final (`model.language_model.norm`, `eps = 1e-5`) às `K` (`2 <= K <= 4`) últimas
 * linhas de cada vaga em `entrada [M_total, 6656]` BF16, gravando `saida [K, 6656]` BF16 contíguo para `lm_head`.
 *
 * @param entrada `[M_total, 6656]` BF16 estados ocultos residuais concatenados após a camada 51
 * @param peso `[6656]` BF16 peso `norm_final`
 * @param saida `[K, 6656]` BF16 linhas finais normalizadas contíguas
 * @param indices descritor por valor com os índices `idx_linha[0 .. K - 1]`
 * @param eps constante `epsilon` da `RMSNorm` (`1e-5f`)
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(K)`, Block: `(256)` (`0 ULP` bit a bit idêntico a `glimmer15_rmsnorm_final_m16`, `0 B/lane` spill).
 */
__global__ __launch_bounds__(256, 4)
inline void glimmer15_rmsnorm_final_indices_lote_g15(
    const uint16_t* __restrict__ entrada,
    const uint16_t* __restrict__ peso,
    uint16_t* __restrict__ saida,
    IndicesFinaisPrefillLoteG15 indices,
    float eps
) {
    const uint32_t b = blockIdx.x;
    if (b >= indices.n_vagas || indices.n_vagas > megakernel::glimmer15::MAX_VAGAS_LOTE_G15) return;

    uint32_t linha_src = indices.idx_linha[0];
    #pragma unroll
    for (uint32_t k = 1u; k < megakernel::glimmer15::MAX_VAGAS_LOTE_G15; ++k) {
        if (b == k) linha_src = indices.idx_linha[k];
    }

    constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    const uint16_t* src = entrada + uint64_t(linha_src) * H;
    uint16_t* dst = saida + uint64_t(b) * H;

    float s2 = 0.0f;
    for (uint32_t d = tid; d < H; d += 256u) {
        const float x = megakernel::glimmer15::bf16_para_f32_g15(src[d]);
        s2 = fmaf(x, x, s2);
    }
    s2 = megakernel::glimmer15::somar_onda32_g15(s2);
    __shared__ float lds[8];
    if (lane == 0u) lds[onda] = s2;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) lds[0] = rsqrtf(tot / float(H) + eps);
    }
    __syncthreads();
    const float inv = lds[0];
    for (uint32_t d = tid; d < H; d += 256u) {
        const float w = (peso != nullptr) ? megakernel::glimmer15::bf16_para_f32_g15(peso[d]) : 1.0f;
        dst[d] = megakernel::glimmer15::f32_para_bf16_g15(
            megakernel::glimmer15::bf16_para_f32_g15(src[d]) * inv * w);
    }
}

/**
 * Aloca um bloco tipado no Pool Host Unificado registrando-o em `lista` e somando seu tamanho exato em `total_bytes`.
 *
 * @tparam T tipo do elemento retornado
 * @param lista vetor RAII dono dos blocos `BlocoPoolHostUnificado`
 * @param total_bytes acumulador de bytes alocados pela estrutura dona
 * @param bytes quantidade de bytes a alocar
 * @param contexto rótulo descritivo fail-loud
 * @return T* ponteiro acessível pelos kernels GPU (`ptr_gpu`)
 * @throws std::runtime_error se `alocar_pool_host_unificado` falhar
 * @llmdoc Alimenta a contabilidade determinística própria da sessão (`Auditoria 146 / ND-1`).
 */
template <class T>
inline T* alocar_bloco_rastreado_g15(
    std::vector<megakernel::host_win::BlocoPoolHostUnificado>& lista,
    uint64_t& total_bytes,
    size_t bytes,
    const char* contexto
) {
    auto blk = megakernel::host_win::alocar_pool_host_unificado(bytes, contexto);
    auto* ptr = static_cast<T*>(blk.ptr_gpu);
    total_bytes += uint64_t(blk.bytes);
    lista.push_back(blk);
    return ptr;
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

    /** Aloca `total_paginas` (`tokens_pool / 16`) no Pool Host Unificado em `FP8_E4M3` (`6,5 KiB/tok`) ou `BF16` (`13,0 KiB/tok`). */
    void inicializar(uint32_t total_paginas, megakernel::glimmer15::FormatoKVGlobalGlimmer15 formato) {
        liberar();
        if (total_paginas == 0u) throw std::invalid_argument("PoolPaginasKVGlobalG15HIP: total_paginas must be > 0");
        formato_ = formato;
        total_paginas_ = total_paginas;
        const uint64_t bpt = (formato == megakernel::glimmer15::FormatoKVGlobalGlimmer15::FP8_E4M3)
            ? uint64_t(dimensoes_glimmer15::BYTES_KV_GLOBAL_POR_TOKEN_FP8)
            : uint64_t(dimensoes_glimmer15::BYTES_KV_GLOBAL_POR_TOKEN_BF16);
        bytes_alocados_ = uint64_t(total_paginas_) * uint64_t(dimensoes_glimmer15::PAGINA_KV_TOKENS) * bpt;
        uint8_t* base_al = nullptr;
        size_t cap_util = 0u;
        bool forcar_folga = false;
        bloco_pool_ = megakernel::host_win::alocar_alinhado_pool_host_unificado(
            static_cast<size_t>(bytes_alocados_), size_t(2) << 20, base_al, cap_util, forcar_folga,
            "PoolPaginasKVGlobalG15HIP");
        pool_dev_ = base_al;
        livres_.resize(total_paginas_);
        for (uint32_t i = 0u; i < total_paginas_; ++i) {
            livres_[i] = static_cast<int32_t>(total_paginas_ - 1u - i);
        }
    }

    void liberar() noexcept {
        megakernel::host_win::liberar_pool_host_unificado(bloco_pool_);
        pool_dev_ = nullptr;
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
    megakernel::host_win::BlocoPoolHostUnificado bloco_pool_{};
    uint8_t* pool_dev_ = nullptr;
    uint32_t total_paginas_ = 0u;
    uint64_t bytes_alocados_ = 0ull;
    megakernel::glimmer15::FormatoKVGlobalGlimmer15 formato_ = megakernel::glimmer15::FormatoKVGlobalGlimmer15::FP8_E4M3;
    std::vector<int32_t> livres_;
};

/** Estado dinâmico RAII de uma vaga de atendimento do Muse Glimmer 1.5 (até `1.048.576` tokens de contexto nativo!). */
struct EstadoVagaGlimmer15HIP {
    bool fronteira_mensagem = false;  ///< Devolver o cabeçalho ao condutor antes de comprometer o corpo.
    uint32_t contexto_max = 131072u;
    uint32_t max_paginas = 0u;
    uint32_t posicao_atual = 0u;
    uint32_t max_posicao_escrita_swa = 0u;     ///< Maior posição absoluta já gravada no anel SWA desde o último reset em 0
    uint32_t paginas_alocadas = 0u;            ///< Páginas globais fisicamente retidas por esta vaga no pool
    hipStream_t stream_exec = nullptr;

    uint16_t* anel_local_bf16 = nullptr;       ///< Anel contíguo [39, 4096, 2, 2, 128] BF16 (156,00 MiB fixos, 0 branch!)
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
    std::vector<megakernel::host_win::BlocoPoolHostUnificado> blocos_pool_{};
    std::shared_ptr<megakernel::glimmer15::SubAlocadorSeg0Glimmer15> ref_seg0_{};
    uint64_t bytes_alocados_gpu_ = 0ull;

    EstadoVagaGlimmer15HIP() = default;
    EstadoVagaGlimmer15HIP(const EstadoVagaGlimmer15HIP&) = delete;
    EstadoVagaGlimmer15HIP& operator=(const EstadoVagaGlimmer15HIP&) = delete;
    ~EstadoVagaGlimmer15HIP() { liberar(nullptr); }

    /**
     * Retorna o total exato de bytes alocados por esta vaga no Pool Host Unificado / `Segment 0`.
     *
     * @return uint64_t bytes alocados nos anéis SWA, tabela de páginas, anéis `DFlash2` e buffer visual da vaga
     * @llmdoc Usado pela contabilidade própria da sessão em `servir_glimmer15.h` (`Auditoria 146 / ND-1`).
     */
    uint64_t bytes_alocados_gpu() const noexcept { return bytes_alocados_gpu_; }

    /**
     * Inicializa o anel `SWA-2048` contíguo (`156,00 MiB`), tabela de páginas até `contexto` (`<= 1.048.576`) e anéis
     * `DFlash2` (`80,00 MiB`) em super-slabs de `512 MiB` alinhados a páginas `2 MiB`.
     *
     * @param contexto comprimento máximo de sequência da vaga (`1 .. CONTEXTO_MAX_NATIVO`)
     * @param imagem_linhas_max capacidade máxima de tokens visuais por vaga (`0` em sessões só-texto)
     * @param com_dflash2 verdadeiro quando o proponente `DFlash2` está ativo
     * @param aloc_seg0 sub-alocador opcional de super-slabs `512 MiB` / `2 MiB` (captura o ativo na thread quando omitido)
     * @return void
     * @throws std::invalid_argument se `contexto` estiver fora da faixa nativa
     * @throws std::runtime_error se a alocação ou inicialização HIP falhar
     */
    void inicializar(
        uint32_t contexto,
        uint32_t imagem_linhas_max,
        bool com_dflash2,
        std::shared_ptr<megakernel::glimmer15::SubAlocadorSeg0Glimmer15> aloc_seg0 = nullptr
    ) {
        if (contexto == 0u || contexto > uint32_t(dimensoes_glimmer15::CONTEXTO_MAX_NATIVO)) {
            throw std::invalid_argument("EstadoVagaGlimmer15HIP: invalid context length");
        }
        ref_seg0_ = aloc_seg0 ? std::move(aloc_seg0) : megakernel::glimmer15::obter_alocador_seg0_ativo_g15();
        auto alocar_quente_vaga = [&](size_t bytes, const char* ctx) -> void* {
            if (ref_seg0_ != nullptr) {
                void* ptr = ref_seg0_->alocar(bytes, ctx, 256u);
                bytes_alocados_gpu_ += uint64_t(bytes);
                return ptr;
            }
            return alocar_bloco_rastreado_g15<uint8_t>(blocos_pool_, bytes_alocados_gpu_, bytes, ctx);
        };

        contexto_max = contexto;
        max_paginas = (contexto + uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS) - 1u) /
                      uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);
        posicao_atual = 0u;
        max_posicao_escrita_swa = 0u;
        paginas_alocadas = 0u;
        exigir_hip_g15(hipStreamCreateWithFlags(&stream_exec, hipStreamNonBlocking), "slot stream");

        constexpr size_t BYTES_ANEL_LOCAL = size_t(dimensoes_glimmer15::BYTES_ANEL_LOCAL_BF16);
        anel_local_bf16 = static_cast<uint16_t*>(alocar_quente_vaga(BYTES_ANEL_LOCAL, "local SWA-2048 ring"));
        exigir_hip_g15(hipMemsetAsync(anel_local_bf16, 0, BYTES_ANEL_LOCAL, stream_exec), "zero SWA ring");

        tabela_paginas_dev = static_cast<int32_t*>(
            alocar_quente_vaga(size_t(max_paginas) * sizeof(int32_t), "global KV page table"));
        tabela_paginas_host.assign(max_paginas, -1);
        exigir_hip_g15(hipMemcpyAsync(tabela_paginas_dev, tabela_paginas_host.data(),
                                      size_t(max_paginas) * sizeof(int32_t), hipMemcpyHostToDevice, stream_exec),
                       "init page table");

        if (com_dflash2) {
            const size_t bytes_df2 = size_t(dimensoes_glimmer15::ANEL_SWA) *
                                     size_t(dimensoes_glimmer15::DF2_DIM_KV) * sizeof(uint16_t);
            for (int c = 0; c < dimensoes_glimmer15::DF2_CAMADAS; ++c) {
                df2_k_anel[size_t(c)] = static_cast<uint16_t*>(alocar_quente_vaga(bytes_df2, "df2 k ring"));
                df2_v_anel[size_t(c)] = static_cast<uint16_t*>(alocar_quente_vaga(bytes_df2, "df2 v ring"));
            }
        }
        if (imagem_linhas_max > 0u) {
            buf_visao_emb = alocar_bloco_rastreado_g15<uint16_t>(
                blocos_pool_, bytes_alocados_gpu_,
                size_t(imagem_linhas_max) * size_t(dimensoes_glimmer15::OCULTO) * 2u,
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
        if (stream_exec != nullptr) {
            (void)hipStreamSynchronize(stream_exec);
        }
        buf_visao_emb = nullptr;
        for (auto& p : df2_k_anel) p = nullptr;
        for (auto& p : df2_v_anel) p = nullptr;
        tabela_paginas_dev = nullptr;
        anel_local_bf16 = nullptr;
        for (auto& blk : blocos_pool_) {
            megakernel::host_win::liberar_pool_host_unificado(blk);
        }
        blocos_pool_.clear();
        ref_seg0_.reset();
        bytes_alocados_gpu_ = 0ull;
        if (stream_exec != nullptr) {
            (void)hipStreamDestroy(stream_exec);
            stream_exec = nullptr;
        }
    }
};

/** Resultado de um passo especulativo `DFlash2 T = 16` (`1..16` tokens comprometidos com `δ = 0` e contagem de drafts propostos). */
struct ResultadoEspeculativoG15 {
    uint32_t comprometidos = 0u;
    uint32_t propostos = 0u;
    std::array<int32_t, dimensoes_glimmer15::DF2_BLOCO_T> ids{};
};

/**
 * Executor principal HIP + NPU XDNA 2 + `DFlash2 T = 16` do Muse Glimmer 1.5 (`30B`).
 */
class ExecutorGlimmer15HIP {
public:
    static constexpr uint32_t BLOCO_PREFILL_MAX_PADRAO = 2048u;
    static constexpr uint32_t M_ONDA_PREFILL_PADRAO = BLOCO_PREFILL_MAX_PADRAO;
    static constexpr uint32_t BLOCOS_TRIAGEM_CABECA = 80u;
    static constexpr uint32_t ANEL_ONDAS_PIN = 4u;
    static constexpr uint32_t MAX_VAGAS_LOTE = megakernel::glimmer15::MAX_VAGAS_LOTE_G15;
    static constexpr uint32_t M_VERIFY_LOTE_MAX = megakernel::glimmer15::M_VERIFY_LOTE_MAX_G15;

    /** Constrói o executor, vincula o sub-alocador de super-slabs `512 MiB` (`2 MiB` pages) e aloca as arenas. */
    explicit ExecutorGlimmer15HIP(const PesosGlimmer15GPU& pesos) : pesos_(pesos) {
        pesos_.validar_completude();
        tronco_100pct_fq4_qat_ = true;
        for (const auto& cam : pesos_.camadas) {
            if (!megakernel::glimmer15::eh_matriz_fq4_qat_g15(cam.qkv_gate) ||
                !megakernel::glimmer15::eh_matriz_fq4_qat_g15(cam.o_proj) ||
                !megakernel::glimmer15::eh_matriz_fq4_qat_g15(cam.gate_up) ||
                !megakernel::glimmer15::eh_matriz_fq4_qat_g15(cam.down_proj)) {
                tronco_100pct_fq4_qat_ = false;
                break;
            }
        }
        try {
            alocador_seg0_ = std::make_shared<megakernel::glimmer15::SubAlocadorSeg0Glimmer15>();
            megakernel::glimmer15::definir_alocador_seg0_ativo_g15(alocador_seg0_);
            const bool cabeca_qat_wmma =
                (pesos_.lm_head_bf16 == nullptr) && megakernel::glimmer15::eh_matriz_fq4_qat_g15(pesos_.lm_head);
            if (!cabeca_qat_wmma) {
                inicializar_cabeca_2bits_();
            }
            alocar_arena_(M_ONDA_PREFILL_PADRAO);
        } catch (...) {
            liberar_tudo_();
            throw;
        }
    }

    ExecutorGlimmer15HIP(const ExecutorGlimmer15HIP&) = delete;
    ExecutorGlimmer15HIP& operator=(const ExecutorGlimmer15HIP&) = delete;
    ~ExecutorGlimmer15HIP() { liberar_tudo_(); }

    /**
     * Retorna o total exato de bytes alocados por este executor (arena, cabeça, `d_taps_prefill_` e pesos `DFlash2`)
     * no Pool Host Unificado (`Auditoria 146 / ND-1`).
     *
     * @return uint64_t bytes alocados pela própria instância na GPU / Pool Host Unificado
     * @llmdoc Contabilidade determinística imune a alocações de processos externos no host.
     */
    uint64_t bytes_alocados_gpu() const noexcept {
        return bytes_arena_alocados_ + uint64_t(bloco_taps_prefill_.bytes) +
               (dflash2_ ? dflash2_->arena_raii.bytes_alocados_total : 0ull);
    }

    /**
     * Carrega o checkpoint opcional do proponente oficial `DFlash2DraftModel` (`block_size = 16`) no `Segment 0` e aloca `d_taps_prefill_`.
     * @param pasta_df2 caminho do diretório contendo `config.json` e `model.safetensors` do drafter
     * @return void
     * @throws std::runtime_error em erro de leitura/geometria ou falha de alocação no Pool Host Unificado
     * @llmdoc Hospeda os pesos quentes `<= 20 MiB` do `DFlash2` (`qkv_proj`, `o_proj`, `seletor_h_proj`, `conv_base`,
     *   normas e escalas QAT das `5` camadas) nos `5` slabs de `46 MiB` (`<= 48 MiB` brutos) do `Segment 0` antes de
     *   reservar `d_taps_prefill_`.
     */
    void carregar_dflash2(const std::filesystem::path& pasta_df2) {
        auto novo = std::make_unique<DonoPesosDFlash2G15GPU>();
        novo->carregar(pasta_df2, alocador_seg0_);
        if (d_taps_prefill_ == nullptr) {
            uint8_t* ptr_taps_al = nullptr;
            size_t cap_taps = 0u;
            bloco_taps_prefill_ = megakernel::host_win::alocar_alinhado_pool_host_unificado(
                size_t(dimensoes_glimmer15::JANELA_SWA) * size_t(dimensoes_glimmer15::DF2_DIM_CONTEXTO) * 2u,
                size_t(2) << 20, ptr_taps_al, cap_taps, forcar_folga_2mib_, "d_taps_prefill");
            d_taps_prefill_ = reinterpret_cast<uint16_t*>(ptr_taps_al);
        }
        dflash2_ = std::move(novo);
    }

    bool tem_dflash2() const noexcept { return dflash2_ != nullptr; }

    /**
     * Monta a sessão Zero-Drain Zero-Pin da NPU XDNA 2 (`8` contratos `_lr_urtp`, `0,00 ms` PDI, `0 B` de BOs `B` fixados).
     *
     * @param pasta_npu diretório dos artefatos `.e3`
     * @param mascara_camadas máscara das `52` camadas habilitadas na NPU
     * @param modo_eco verdadeiro quando `--eco-mode` (`< 40 W`) está ativo
     * @return void
     * @throws std::runtime_error se a NPU estiver retida ou ocorrer falha XRT/HIP
     * @llmdoc Ao término da montagem, apenas os anéis pequenos `A/C` permanecem mapeados no HIP (`0 B` de BOs `B`).
     */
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
     * podando sem perda (`0 ULP`) a captura/projeção de taps `DFlash2` abaixo de `piso_taps_absoluto` e devolvendo o
     * primeiro token gerado (se `eh_ultimo`).
     *
     * @param vaga estado da vaga
     * @param pool pool de páginas KV globais
     * @param ids_host tokens do bloco
     * @param n_tokens quantidade de tokens no bloco (`>= 1`)
     * @param eh_ultimo verdadeiro quando este bloco encerra o prompt e deve amostrar o primeiro token de saída
     * @param visao_idx_host índices visuais opcionais (`nullptr` em texto puro)
     * @param piso_taps_absoluto menor posição absoluta cujo tap `DFlash2` sobreviverá ao fim do prompt e às guardas SWA
     * @return int32_t token amostrado se `eh_ultimo`, ou `-1` em blocos intermediários
     * @throws std::invalid_argument se `n_tokens == 0`
     * @throws std::runtime_error se a sessão NPU obrigatória não estiver ativa ou falhar durante a onda
     * @llmdoc Em prompts longos (`4k`/`8k`/`32k`) fatiados em múltiplos comandos `bloco`, `piso_taps_absoluto` elimina
     *   `100%` das capturas e chamadas `injetar_taps_dflash2_gpu_` (`1,19 TFLOP` por onda) que seriam sobrescritas no anel.
     */
    int32_t executar_prefill_bloco(
        EstadoVagaGlimmer15HIP& vaga,
        PoolPaginasKVGlobalG15HIP& pool,
        const int32_t* ids_host,
        uint32_t n_tokens,
        bool eh_ultimo,
        const int32_t* visao_idx_host = nullptr,
        uint32_t piso_taps_absoluto = 0u
    ) {
        if (n_tokens == 0u) throw std::invalid_argument("executar_prefill_bloco: n_tokens must be > 0");
        if (sessao_npu_montada_ && (!sessao_npu_ || !sessao_npu_->ativa())) {
            if (sessao_npu_) sessao_npu_->relancar_se_falhou();
            throw std::runtime_error("ExecutorGlimmer15HIP: NPU XDNA 2 session is mandatory for prefill and is not active");
        }
        const uint32_t pos_fim_bloco = vaga.posicao_atual + n_tokens;
        vaga.garantir_paginas_ate(pool, pos_fim_bloco);
        vaga.lookup_o1.anexar_faixa(ids_host, ids_host + n_tokens);

        const uint32_t piso_bloco = (pos_fim_bloco > uint32_t(dimensoes_glimmer15::JANELA_SWA))
            ? (pos_fim_bloco - uint32_t(dimensoes_glimmer15::JANELA_SWA))
            : 0u;
        const uint32_t piso_taps_ef = std::max(piso_bloco, piso_taps_absoluto);

        const uint32_t limiar_m_npu = limiar_m_npu_();
        const bool bloco_usa_npu =
            (sessao_npu_ != nullptr) && sessao_npu_->ativa() && (n_tokens >= limiar_m_npu);
        const uint32_t tokens_arbitro_npu = bloco_usa_npu
            ? std::max<uint32_t>(std::min<uint32_t>(n_tokens, M_ONDA_PREFILL_PADRAO),
                                 cadeia_NPU_E3::LIMIAR_TOKENS_M8B_ARBITRO_NPU)
            : 0u;
        cadeia_NPU_E3::GuardaPrefillNPUMultiprocesso guarda_npu_mp(false, tokens_arbitro_npu);

        int32_t tok_saida = -1;
        bool npu_pendente_validacao = false;
        try {
            for (uint32_t off = 0u; off < n_tokens;) {
                const uint32_t m_onda = std::min<uint32_t>(M_ONDA_PREFILL_PADRAO, n_tokens - off);
                const bool fim_bloco = ((off + m_onda) == n_tokens);
                const bool ultima_onda = eh_ultimo && fim_bloco;
                if (sessao_npu_montada_ && (!sessao_npu_ || !sessao_npu_->ativa())) {
                    if (sessao_npu_) sessao_npu_->relancar_se_falhou();
                    throw std::runtime_error("ExecutorGlimmer15HIP: NPU XDNA 2 session aborted mid-prefill");
                }
                const bool usar_npu = (sessao_npu_ != nullptr) && sessao_npu_->ativa() && (m_onda >= limiar_m_npu);
                const uint32_t pos_onda_ini = vaga.posicao_atual;
                const uint32_t pos_onda_fim = pos_onda_ini + m_onda;
                uint32_t desl_tap_onda = 0u;
                uint32_t qtd_taps_onda = 0u;
                if (pos_onda_fim > piso_taps_ef) {
                    desl_tap_onda = (piso_taps_ef > pos_onda_ini) ? (piso_taps_ef - pos_onda_ini) : 0u;
                    qtd_taps_onda = m_onda - desl_tap_onda;
                }
                tok_saida = executar_onda_interna_(
                    vaga, pool, ids_host + off, m_onda,
                    (visao_idx_host != nullptr) ? (visao_idx_host + off) : nullptr,
                    ultima_onda, usar_npu, qtd_taps_onda > 0u, nullptr, desl_tap_onda, qtd_taps_onda,
                    /*sincronizar_onda=*/fim_bloco,
                    /*exigir_verificacao_npu=*/(fim_bloco && npu_pendente_validacao));
                if (usar_npu && !fim_bloco) {
                    npu_pendente_validacao = true;
                }
                off += m_onda;
            }
        } catch (...) {
            (void)hipStreamSynchronize(vaga.stream_exec);
            throw;
        }
        return tok_saida;
    }

    /**
     * Executa o prefill curto coalescido (`bloco_lote`) de `2 <= K <= 4` vagas simultâneas (`M_total = sum(n_b) <= 2048`)
     * particionando as vagas pela elegibilidade individual à NPU XDNA 2 (`n_b >= limiar_m_npu_()`): lotes homogêneos
     * executam uma única varredura das `52` camadas + `DFlash2` + `lm_head`, enquanto lotes mistos despacham cada
     * subconjunto homogêneo com o mesmo acelerador de `B = 1`, preservando paridade exata `0 ULP` bit a bit em todos os modos.
     *
     * @param pool pool compartilhado de páginas KV globais
     * @param vagas ponteiros para as `K` (`2 .. 4`) vagas distintas ativas
     * @param ids_concat_host buffer host contíguo `[M_total]` com os IDs concatenados das `K` vagas
     * @param comprimentos quantidade `n_b` (`>= 1`) de tokens de cada vaga
     * @param pisos_taps_absolutos piso absoluto de sobrevivência dos taps `DFlash2` por vaga
     * @param tokens_saida span `[K]` preenchido com o primeiro token amostrado (`T = 0` ou `T > 0`) de cada vaga
     * @return void
     * @throws std::invalid_argument se `K` estiver fora de `[2, MAX_VAGAS_LOTE]`, tamanhos divergirem ou `M_total > 2048`
     * @throws std::runtime_error se a sessão NPU obrigatória não estiver ativa ou ocorrer falha HIP/XRT/logit não-finito
     * @llmdoc Em lotes homogêneos elimina `3 × 13,67 GB = 41,0 GB` de releitura DRAM; em lotes mistos preserva `0 ULP`
     *   incondicional entre `B = 1` e `B = 2..4` em `Normal`, `--fast` e `--eco-mode`.
     */
    void executar_prefill_lote_curto(
        PoolPaginasKVGlobalG15HIP& pool,
        std::span<EstadoVagaGlimmer15HIP*> vagas,
        const int32_t* ids_concat_host,
        std::span<const uint32_t> comprimentos,
        std::span<const uint32_t> pisos_taps_absolutos,
        std::span<int32_t> tokens_saida
    ) {
        const size_t K = vagas.size();
        if (K < 2u || K > MAX_VAGAS_LOTE || ids_concat_host == nullptr ||
            comprimentos.size() != K || pisos_taps_absolutos.size() != K || tokens_saida.size() != K) {
            throw std::invalid_argument("executar_prefill_lote_curto: invalid batch spans or slot count");
        }
        if (sessao_npu_montada_ && (!sessao_npu_ || !sessao_npu_->ativa())) {
            if (sessao_npu_) sessao_npu_->relancar_se_falhou();
            throw std::runtime_error("ExecutorGlimmer15HIP: NPU XDNA 2 session is mandatory for prefill and is not active");
        }

        std::array<uint32_t, MAX_VAGAS_LOTE + 1u> off_ids{};
        std::array<const int32_t*, MAX_VAGAS_LOTE> ids_por_vaga{};
        uint32_t m_total_lote = 0u;
        for (size_t b = 0u; b < K; ++b) {
            if (vagas[b] == nullptr || comprimentos[b] == 0u || comprimentos[b] > M_ONDA_PREFILL_PADRAO ||
                m_total_lote + comprimentos[b] > M_ONDA_PREFILL_PADRAO) {
                throw std::invalid_argument("executar_prefill_lote_curto: invalid per-slot token length");
            }
            off_ids[b] = m_total_lote;
            ids_por_vaga[b] = ids_concat_host + m_total_lote;
            m_total_lote += comprimentos[b];
        }
        off_ids[K] = m_total_lote;

        if (!tronco_100pct_fq4_qat_) {
            for (size_t b = 0u; b < K; ++b) {
                vagas[b]->ultimo_campo_logprobs.clear();
                tokens_saida[b] = executar_prefill_bloco(
                    *vagas[b],
                    pool,
                    ids_por_vaga[b],
                    comprimentos[b],
                    /*eh_ultimo=*/true,
                    /*visao_idx_host=*/nullptr,
                    pisos_taps_absolutos[b]);
                vagas[b]->ultimo_campo_logprobs.clear();
            }
            return;
        }

        const uint32_t limiar_m_npu = limiar_m_npu_();
        const bool npu_ativa = (sessao_npu_ != nullptr) && sessao_npu_->ativa();
        std::array<size_t, MAX_VAGAS_LOTE> idx_sem_npu{};
        std::array<size_t, MAX_VAGAS_LOTE> idx_com_npu{};
        size_t n_sem_npu = 0u;
        size_t n_com_npu = 0u;
        for (size_t b = 0u; b < K; ++b) {
            const bool npu_vaga = npu_ativa && m_tokens_elegivel_npu_(comprimentos[b], limiar_m_npu);
            if (npu_vaga) {
                idx_com_npu[n_com_npu++] = b;
            } else {
                idx_sem_npu[n_sem_npu++] = b;
            }
        }

        if (n_com_npu == 0u || n_sem_npu == 0u) {
            executar_prefill_lote_curto_homogeneo_(
                pool,
                vagas,
                std::span<const int32_t* const>(ids_por_vaga.data(), K),
                comprimentos,
                pisos_taps_absolutos,
                tokens_saida,
                /*usar_npu=*/(n_com_npu == K));
            return;
        }

        auto despachar_subconjunto = [&](std::span<const size_t> indices_sub, bool usar_npu_sub) {
            if (indices_sub.empty()) return;
            if (indices_sub.size() == 1u) {
                const size_t idx = indices_sub[0];
                vagas[idx]->ultimo_campo_logprobs.clear();
                tokens_saida[idx] = executar_prefill_bloco(
                    *vagas[idx],
                    pool,
                    ids_por_vaga[idx],
                    comprimentos[idx],
                    /*eh_ultimo=*/true,
                    /*visao_idx_host=*/nullptr,
                    pisos_taps_absolutos[idx]);
                vagas[idx]->ultimo_campo_logprobs.clear();
                return;
            }
            const size_t ks = indices_sub.size();
            std::array<EstadoVagaGlimmer15HIP*, MAX_VAGAS_LOTE> vagas_sub{};
            std::array<const int32_t*, MAX_VAGAS_LOTE> ids_sub{};
            std::array<uint32_t, MAX_VAGAS_LOTE> comp_sub{};
            std::array<uint32_t, MAX_VAGAS_LOTE> pisos_sub{};
            std::array<int32_t, MAX_VAGAS_LOTE> saida_sub{};
            for (size_t j = 0u; j < ks; ++j) {
                const size_t idx = indices_sub[j];
                vagas_sub[j] = vagas[idx];
                ids_sub[j] = ids_por_vaga[idx];
                comp_sub[j] = comprimentos[idx];
                pisos_sub[j] = pisos_taps_absolutos[idx];
            }
            executar_prefill_lote_curto_homogeneo_(
                pool,
                std::span<EstadoVagaGlimmer15HIP*>(vagas_sub.data(), ks),
                std::span<const int32_t* const>(ids_sub.data(), ks),
                std::span<const uint32_t>(comp_sub.data(), ks),
                std::span<const uint32_t>(pisos_sub.data(), ks),
                std::span<int32_t>(saida_sub.data(), ks),
                usar_npu_sub);
            for (size_t j = 0u; j < ks; ++j) {
                tokens_saida[indices_sub[j]] = saida_sub[j];
            }
        };

        despachar_subconjunto(std::span<const size_t>(idx_sem_npu.data(), n_sem_npu), /*usar_npu_sub=*/false);
        despachar_subconjunto(std::span<const size_t>(idx_com_npu.data(), n_com_npu), /*usar_npu_sub=*/true);
    }

    /**
     * Executa um passo direto do modelo alvo (`M = 1..16`) atualizando KV híbrido, capturando/injetando os `5` taps
     * `[1, 13, 25, 37, 49]` do `DFlash2` (`taps_destino` explícito ou `d_taps_passo_` quando `DFlash2` está ativo) e amostrando.
     *
     * @param vaga estado da vaga
     * @param pool pool de páginas KV globais
     * @param ids_host tokens de entrada
     * @param n_tokens quantidade de tokens (`1..2048`)
     * @param visao_idx_host índices visuais opcionais
     * @param taps_destino buffer device opcional `[n_tokens, 33280]` BF16 para capturar os 5 taps do `DFlash2`
     * @return int32_t ID do token amostrado na última posição
     * @throws std::invalid_argument se `n_tokens == 0` ou `n_tokens > M_ONDA_PREFILL_PADRAO`
     * @llmdoc Permite manter o contexto `DFlash2` aquecido durante passos `M = 1` em cooldown (`Auditoria 63 + 78`).
     */
    int32_t executar_passo_alvo(
        EstadoVagaGlimmer15HIP& vaga,
        PoolPaginasKVGlobalG15HIP& pool,
        const int32_t* ids_host,
        uint32_t n_tokens,
        const int32_t* visao_idx_host = nullptr,
        uint16_t* taps_destino = nullptr
    ) {
        if (n_tokens == 0u || n_tokens > M_ONDA_PREFILL_PADRAO) {
            throw std::invalid_argument("executar_passo_alvo: invalid n_tokens");
        }
        vaga.garantir_paginas_ate(pool, vaga.posicao_atual + n_tokens);
        vaga.lookup_o1.anexar_faixa(ids_host, ids_host + n_tokens);
        return executar_onda_interna_(
            vaga, pool, ids_host, n_tokens, visao_idx_host, true, false, true, taps_destino);
    }

    /**
     * Executa um passo especulativo completo `DFlash2 T = 16` (`1` âncora + até `15` propostas em paralelo, caindo para
     * `M = 1` com captura de taps durante cooldown real ou usando `IndiceLookupRolanteO1` O(1)) + verificação paralela
     * `verify(M <= 16)` com `δ = 0`!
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
            res.ids[0] = executar_passo_alvo(
                vaga, pool, &ancora_id, 1u, nullptr, (dflash2_ != nullptr) ? d_taps_passo_ : nullptr);
            res.comprometidos = 1u;
            res.propostos = 0u;
            return res;
        }

        const uint32_t pos_base = vaga.posicao_atual;
        uint32_t largura_t = std::min<uint32_t>(limite_saida, uint32_t(dimensoes_glimmer15::DF2_BLOCO_T));
        h_prop_pin_[0] = ancora_id;
        uint32_t gamma_gerado = 0u;
        bool em_cooldown_df2 = false;
        bool ids_ja_em_d_ids_in = false;

        aguardar_arena_se_outra_stream_(vaga.stream_exec);

        // 1) Pipeline Zero-Stall DFlash2 T = 16 -> Verify M = 16 (sem hipStreamSynchronize intermediário nem H2D redundante!)
        if (dflash2_ != nullptr && vaga.histerese_df2.pos_ctx_valido() > vaga.histerese_df2.pos_ctx_base()) {
            largura_t = vaga.histerese_df2.largura_bloco_recomendada(limite_saida);
            if (largura_t > 1u) {
                gamma_gerado = largura_t - 1u;
                propor_bloco_dflash2_gpu_(vaga, ancora_id, pos_base, largura_t);
                exigir_hip_g15(hipMemcpyAsync(h_prop_pin_, d_ids_in_, size_t(largura_t) * sizeof(int32_t),
                                              hipMemcpyDeviceToHost, vaga.stream_exec),
                               "D2H proposals pinned");
                ids_ja_em_d_ids_in = true;
            } else {
                // Em cooldown real (M = 1): não despacha o drafter e alimenta os 5 taps via executar_passo_alvo!
                em_cooldown_df2 = true;
                gamma_gerado = 0u;
            }
        } else {
            // 2) Fallback zero-custo: Prompt Lookup N-gram O(1) (< 0,25 us CPU, lookup_draft.h)
            const uint32_t k_des = std::min<uint32_t>(limite_saida - 1u, uint32_t(LOOKUP_MAX_PROPOSTAS));
            if (k_des > 0u) {
                const auto lk = vaga.lookup_o1.consultar(ancora_id, static_cast<int32_t>(k_des),
                                                         3, 16, dimensoes_glimmer15::VOCABULARIO);
                if (lk.encontrou && lk.quantidade > 0) {
                    gamma_gerado = static_cast<uint32_t>(lk.quantidade);
                    for (uint32_t j = 0u; j < gamma_gerado; ++j) h_prop_pin_[j + 1u] = lk.propostas[j];
                }
            }
            largura_t = 1u + gamma_gerado;
        }

        if (gamma_gerado == 0u) {
            res.ids[0] = executar_passo_alvo(
                vaga, pool, &ancora_id, 1u, nullptr, (dflash2_ != nullptr) ? d_taps_passo_ : nullptr);
            if (em_cooldown_df2 && dflash2_ != nullptr) {
                vaga.histerese_df2.registrar_comprometidos(1u);
            }
            res.comprometidos = 1u;
            res.propostos = 0u;
            return res;
        }

        // 3) Verify paralelo exato M = largura_t (<= 16) direto sobre d_ids_in_ + 1 único hipStreamSynchronize(st)!
        vaga.garantir_paginas_ate(pool, pos_base + largura_t);
        executar_verify_bloco_m16_(vaga, pool, h_prop_pin_, largura_t, h_alvo_pin_, ids_ja_em_d_ids_in);

        // 4) Regra de aceitação δ = 0 (exata tanto para T=0 argmax quanto para T>0 Gumbel-Max!):
        //    proposta h_prop_pin_[j+1] é aceita sse h_prop_pin_[j+1] == h_alvo_pin_[j] (e o anterior não foi EOS/EOT).
        uint32_t aceitos = 0u;
        for (uint32_t j = 0u; j < largura_t; ++j) {
            const int32_t tok_alvo = h_alvo_pin_[j];
            res.ids[aceitos++] = tok_alvo;
            constexpr int32_t ID_MENSAGEM = 200023;  // <|message|> do tokenizador Glimmer 1.5
            if (aceitos >= limite_saida || dimensoes_glimmer15::eh_token_fim_glimmer15(tok_alvo) ||
                (vaga.fronteira_mensagem && tok_alvo == ID_MENSAGEM)) {
                break;
            }
            if ((j + 1u) >= largura_t || h_prop_pin_[j + 1u] != tok_alvo) {
                break;
            }
        }

        // 5) Commit dos tokens aceitos no histórico/KV (rewind O(1) das posições rejeitadas!):
        //    Enfileira `injetar_taps_dflash2_gpu_` de forma assíncrona sem `hipStreamSynchronize` bloqueante extra,
        //    registrando `ev_arena_livre_` para ordenação GPU-GPU caso a próxima chamada troque de vaga.
        const uint32_t entradas_validas = aceitos;  // pos_base .. pos_base + aceitos - 1 têm KV 100% causal válido!
        if (dflash2_ != nullptr) {
            injetar_taps_dflash2_gpu_(vaga, d_taps_passo_, pos_base, entradas_validas);
            vaga.histerese_df2.registrar_comprometidos(aceitos);
        }
        vaga.truncar_para(pool, pos_base + entradas_validas);
        vaga.lookup_o1.anexar(ancora_id);
        for (uint32_t k = 0u; k + 1u < aceitos; ++k) vaga.lookup_o1.anexar(res.ids[k]);
        registrar_uso_arena_(vaga.stream_exec);
        megakernel::glimmer15::npu_e3::enviar_fluxo_sem_espera_g15(vaga.stream_exec);

        res.comprometidos = aceitos;
        res.propostos = (largura_t >= 1u) ? (largura_t - 1u) : 0u;
        return res;
    }

    /**
     * Executa um passo especulativo em lote coordenado e unificado (`B = 2..4`, `M_total <= 64`, `1,0×` leitura dos
     * `13,67 GB` do modelo-alvo + `1,0×` leitura do `DFlash2` e `lm_head`, `1` único sync CPU-GPU), mantendo o caminho
     * direto `executar_verificar_dflash2_t16` intacto para `B = 1`.
     *
     * @param pool pool compartilhado de páginas KV globais
     * @param vagas ponteiros para as vagas ativas do passo
     * @param ancoras tokens âncora comprometidos de cada vaga
     * @param limites limites restantes de geração (`>= 1`) de cada vaga
     * @param saidas vetor de saída preenchido com os tokens comprometidos (`δ = 0`) por vaga
     * @return void
     * @throws std::invalid_argument se os tamanhos dos spans divergirem
     * @throws std::runtime_error em erro HIP ou logit não-finito
     * @llmdoc Em `vagas.size() > 4`, fatia deterministicamente em sub-lotes `<= 4`.
     */
    void executar_passo_conjunto(
        PoolPaginasKVGlobalG15HIP& pool,
        std::span<EstadoVagaGlimmer15HIP*> vagas,
        std::span<const int32_t> ancoras,
        std::span<const uint32_t> limites,
        std::span<ResultadoEspeculativoG15> saidas
    ) {
        if (vagas.size() != ancoras.size() || vagas.size() != limites.size() || vagas.size() != saidas.size()) {
            throw std::invalid_argument("ExecutorGlimmer15HIP::executar_passo_conjunto: mismatched batch span sizes");
        }
        if (vagas.empty()) return;
        if (vagas.size() == 1u) {
            saidas[0] = executar_verificar_dflash2_t16(*vagas[0], pool, ancoras[0], limites[0]);
            return;
        }
        for (size_t off = 0u; off < vagas.size(); off += MAX_VAGAS_LOTE) {
            const size_t n_sub = std::min<size_t>(MAX_VAGAS_LOTE, vagas.size() - off);
            if (n_sub == 1u) {
                saidas[off] = executar_verificar_dflash2_t16(*vagas[off], pool, ancoras[off], limites[off]);
            } else {
                executar_passo_conjunto_sublote_(
                    pool,
                    vagas.subspan(off, n_sub),
                    ancoras.subspan(off, n_sub),
                    limites.subspan(off, n_sub),
                    saidas.subspan(off, n_sub));
            }
        }
    }

private:
    const PesosGlimmer15GPU& pesos_;
    std::unique_ptr<megakernel::glimmer15::npu_e3::SessaoNPUGlimmer15E3> sessao_npu_;
    std::unique_ptr<DonoPesosDFlash2G15GPU> dflash2_;
    bool modo_eco_ = false;
    bool npu_retida_ = false;
    bool tronco_100pct_fq4_qat_ = false;

    // Pool Host Unificado RAII + sub-alocador Segment 0 (2 MiB pages) de todos os blocos fixos da arena e cabeça
    std::shared_ptr<megakernel::glimmer15::SubAlocadorSeg0Glimmer15> alocador_seg0_;
    std::vector<megakernel::host_win::BlocoPoolHostUnificado> blocos_arena_{};
    megakernel::host_win::BlocoPoolHostUnificado bloco_taps_prefill_{};
    uint64_t bytes_arena_alocados_ = 0ull;
    bool forcar_folga_2mib_ = false;

    // Buffers host pinned para pipeline Zero-Stall DFlash2 -> Verify M<=64 + anel 4-ondas H2D assíncrono + eventos GPU-GPU
    int32_t* h_prop_pin_ = nullptr;
    int32_t* h_alvo_pin_ = nullptr;
    int32_t* h_sorteio_pin_ = nullptr;
    megakernel::amostragem::ParamAmostragemDev* h_param_amost_pin_ = nullptr;
    int32_t* h_ids_onda_pin_ = nullptr;
    int32_t* h_vis_onda_pin_ = nullptr;
    std::array<hipEvent_t, ANEL_ONDAS_PIN> ev_onda_pin_{};
    std::array<bool, ANEL_ONDAS_PIN> ev_onda_pin_ativo_{};
    std::array<hipEvent_t, MAX_VAGAS_LOTE> ev_sync_vaga_{};
    uint32_t cursor_onda_pin_ = 0u;
    hipEvent_t ev_arena_livre_ = nullptr;
    hipEvent_t ev_sync_amostragem_ = nullptr;
    hipStream_t ultima_stream_arena_ = nullptr;

    // Plano de triagem 2-bit + 64 colunas exatas da lm_head
    megakernel::glimmer15::MapaColunasCabecaG15* d_mapa_cabeca_ = nullptr;
    uint32_t* d_plano_2b_ = nullptr;
    int8_t* d_exatas_i8_ = nullptr;
    megakernel::glimmer15::MetaLinhaCabecaG15* d_meta_cabeca_ = nullptr;

    // Arena de trabalho GPU (dimensionada para M <= 2048 no Segment 3 + sub-arena quente M <= 16 no Segment 0)
    uint32_t cap_arena_m_ = 0u;
    int32_t* d_ids_in_ = nullptr;
    int32_t* d_vis_idx_ = nullptr;
    uint16_t* d_residual_ = nullptr;
    uint16_t* d_norm_ = nullptr;
    uint16_t* d_qkv_gate_ = nullptr;
    size_t bytes_qkv_gate_ = 0u;
    uint16_t* d_q_norm_ = nullptr;
    uint16_t* d_attn_out_ = nullptr;
    uint16_t* d_sub_out_ = nullptr;
    uint16_t* d_gate_up_ = nullptr;
    uint16_t* d_swiglu_ = nullptr;
    uint8_t* d_scratch_qat_int8_ = nullptr;
    size_t bytes_scratch_qat_ = 0u;
    size_t bytes_scratch_qat_k6656_ = 0u;
    uint8_t* d_scratch_qat_m16_ = nullptr;
    size_t bytes_scratch_qat_m16_ = 0u;

    // Sub-arena quente M <= 16 residente no Segment 0 (3,47 MiB contíguos para Verify M=16 + Drafter DFlash2 T=16)
    uint16_t* d_residual_m16_ = nullptr;
    uint16_t* d_norm_m16_ = nullptr;
    uint16_t* d_qkv_gate_m16_ = nullptr;
    size_t bytes_qkv_gate_m16_ = 0u;
    uint16_t* d_q_norm_m16_ = nullptr;
    uint16_t* d_attn_out_m16_ = nullptr;
    uint16_t* d_sub_out_m16_ = nullptr;
    uint16_t* d_gate_up_m16_ = nullptr;
    uint16_t* d_swiglu_m16_ = nullptr;
    uint16_t* d_df2_ctx_h_m16_ = nullptr;
    uint16_t* d_df2_k_tmp_m16_ = nullptr;

    // Buffers da cabeça e rascunho unificado (M <= 64)
    int32_t* d_ids_df2_ = nullptr;
    float* d_scratch_top16_df2_ = nullptr;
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
    int32_t* d_sorteio_out_ = nullptr;
    float* d_logits_f32_ = nullptr;
    megakernel::amostragem::ParamAmostragemDev* d_param_amost_ = nullptr;
    megakernel::amostragem::EstadoSorteio* d_estado_sorteio_ = nullptr;
    uint32_t* d_lista_sorteio_ = nullptr;
    int32_t* d_logprobs_ids_ = nullptr;
    double* d_logprobs_vals_ = nullptr;

    // Buffers dedicados e aliased de taps e rascunho DFlash2 T = 16
    uint16_t* d_taps_passo_ = nullptr;     ///< [16, 33280] BF16
    uint16_t* d_taps_prefill_ = nullptr;   ///< [2048, 33280] BF16 (alocado sob demanda em carregar_dflash2)
    uint16_t* d_df2_ctx_h_ = nullptr;      ///< [2048, 6656] BF16 (aliased em d_gate_up_ + 64 MiB)
    uint16_t* d_df2_k_tmp_ = nullptr;      ///< [2048, 1024] BF16 (aliased em d_gate_up_ + 90 MiB)
    uint16_t* d_df2_v_tmp_ = nullptr;      ///< [2048, 1024] BF16 (aliased contíguo em d_gate_up_ + 94 MiB)
    uint16_t* d_df2_conv_ = nullptr;       ///< [16, 1664] BF16
    uint16_t* d_df2_sel_h_ = nullptr;      ///< [16, 256] BF16

    /**
     * Ordena assincronamente na GPU (`hipStreamWaitEvent`, sem stall na CPU) o acesso à arena compartilhada quando a
     * chamada corrente usa uma `hipStream_t` distinta da última stream que enfileirou trabalho na arena.
     *
     * @param st stream da vaga corrente
     * @return void
     * @throws std::runtime_error se `hipStreamWaitEvent` falhar
     * @llmdoc Na mesma vaga (`ultima_stream_arena_ == st`), é no-op (`0` chamadas ao runtime HIP).
     */
    void aguardar_arena_se_outra_stream_(hipStream_t st) {
        if (ev_arena_livre_ != nullptr && ultima_stream_arena_ != nullptr && ultima_stream_arena_ != st) {
            exigir_hip_g15(hipStreamWaitEvent(st, ev_arena_livre_, 0u), "wait shared arena event");
        }
    }

    /**
     * Registra `ev_arena_livre_` na stream `st` após enfileirar os kernels finais do passo (`injetar_taps_dflash2_gpu_`).
     *
     * @param st stream da vaga que acabou de usar os buffers temporários da arena
     * @return void
     * @throws std::runtime_error se `hipEventRecord` falhar
     * @llmdoc Substitui `hipStreamSynchronize` bloqueante mantendo segurança determinística em `mtp_lote` multi-vaga.
     */
    void registrar_uso_arena_(hipStream_t st) {
        if (ev_arena_livre_ != nullptr) {
            exigir_hip_g15(hipEventRecord(ev_arena_livre_, st), "record shared arena event");
            ultima_stream_arena_ = st;
        }
    }

    /**
     * Sincroniza a stream `st` após `hipMemcpyAsync` dos tokens amostrados usando sondagem user-space cadenciada
     * (`64` tentativas × `64 × _mm_pause()`) no Decode e bloqueio do SO em ondas longas ou passos longos em voo.
     *
     * @param st stream HIP da vaga corrente
     * @param modo_baixa_latencia verdadeiro em Decode (`!validar_npu_apos_sync`), falso em ondas longas de Prefill
     * @return void
     * @throws std::runtime_error se `hipEventRecord`, `hipEventQuery`, `hipEventSynchronize` ou `hipStreamSynchronize` falhar
     * @llmdoc Limita estritamente a sondagem a `64` chamadas intercaladas por `64 × _mm_pause()` para não disputar o
     *   mutex interno da `amdhip64.dll` nem consumir orçamento térmico de `93 W` do pacote APU.
     */
    void sincronizar_amostragem_stream_(hipStream_t st, bool modo_baixa_latencia) {
        if (!modo_baixa_latencia || ev_sync_amostragem_ == nullptr) {
            exigir_hip_g15(hipStreamSynchronize(st), "sync sampled tokens");
            return;
        }
        exigir_hip_g15(hipEventRecord(ev_sync_amostragem_, st), "record sampled tokens event");
        megakernel::glimmer15::npu_e3::enviar_fluxo_sem_espera_g15(st);
        for (uint32_t tent = 0u; tent < 64u; ++tent) {
            const hipError_t eq = hipEventQuery(ev_sync_amostragem_);
            if (eq == hipSuccess) return;
            if (eq != hipErrorNotReady) {
                exigir_hip_g15(eq, "query sampled tokens event");
            }
            (void)hipGetLastError();
#if defined(__x86_64__) || defined(_M_X64)
            for (uint32_t p = 0u; p < 64u; ++p) {
                _mm_pause();
            }
#endif
        }
        exigir_hip_g15(hipEventSynchronize(ev_sync_amostragem_), "sync sampled tokens event");
    }

    /**
     * Sub-aloca um buffer quente `M <= 16` da arena de decode diretamente no `Segment 0` (`2 MiB` pages) contabilizando
     * `bytes` em `bytes_arena_alocados_`.
     *
     * @tparam T tipo do elemento retornado
     * @param bytes tamanho em bytes a sub-alocar
     * @param contexto rótulo diagnóstico em caso de erro
     * @return T* ponteiro device alinhado a `256 B` no `Segment 0`
     * @throws std::runtime_error se a alocação falhar
     * @llmdoc A posse RAII reside em `PesosGlimmer15GPU` (pré-reserva `seg0_bases`) ou em `alocador_seg0_`.
     */
    template <class T>
    T* alocar_seg0_arena_(size_t bytes, const char* contexto) {
        void* ptr = alocador_seg0_->alocar(bytes, contexto, 256u);
        bytes_arena_alocados_ += uint64_t(bytes);
        return static_cast<T*>(ptr);
    }

    /**
     * Empacota na GPU o plano de triagem de `2 bits` + `64` colunas exatas da `lm_head` em super-bloco alinhado a `2 MiB`.
     *
     * @return void
     * @throws std::runtime_error em falha de alocação, cópia ou lançamento HIP
     * @llmdoc Usado exclusivamente em checkpoints não-QAT (`BF16`/`MXFP4`).
     */
    void inicializar_cabeca_2bits_() {
        using namespace megakernel::glimmer15;
        auto alinhar_256 = [](size_t b) constexpr noexcept -> size_t { return (b + 255u) & ~size_t(255u); };
        const size_t b_mapa = alinhar_256(sizeof(MapaColunasCabecaG15));
        const size_t b_plano = alinhar_256(size_t(G15_VOCAB) * G15_PALAVRAS_2B_LINHA * sizeof(uint32_t));
        const size_t b_exatas = alinhar_256(size_t(G15_VOCAB) * G15_EXATAS);
        const size_t b_meta = alinhar_256(size_t(G15_VOCAB) * sizeof(MetaLinhaCabecaG15));
        uint8_t* base_al = nullptr;
        size_t cap_util = 0u;
        auto blk = megakernel::host_win::alocar_alinhado_pool_host_unificado(
            b_mapa + b_plano + b_exatas + b_meta, size_t(2) << 20, base_al, cap_util, forcar_folga_2mib_,
            "cabeca_2bits_superblock");
        blocos_arena_.push_back(blk);
        bytes_arena_alocados_ += uint64_t(blk.bytes);

        d_mapa_cabeca_ = reinterpret_cast<MapaColunasCabecaG15*>(base_al);
        d_plano_2b_ = reinterpret_cast<uint32_t*>(base_al + b_mapa);
        d_exatas_i8_ = reinterpret_cast<int8_t*>(base_al + b_mapa + b_plano);
        d_meta_cabeca_ = reinterpret_cast<MetaLinhaCabecaG15*>(base_al + b_mapa + b_plano + b_exatas);

        const auto mapa_h = construir_mapa_colunas_cabeca_g15();
        exigir_hip_g15(hipMemcpy(d_mapa_cabeca_, &mapa_h, sizeof(MapaColunasCabecaG15), hipMemcpyHostToDevice), "H2D mapa_cab");

        hipLaunchKernelGGL(glimmer15_empacotar_plano_2bits_cabeca, dim3(G15_VOCAB), dim3(256u), 0u, nullptr,
                           pesos_.lm_head_bf16, pesos_.lm_head, d_mapa_cabeca_,
                           d_plano_2b_, d_exatas_i8_, d_meta_cabeca_);
        checar_lancamento_g15("glimmer15_empacotar_plano_2bits_cabeca");
        exigir_hip_g15(hipDeviceSynchronize(), "empacotar_plano_2bits_cabeca");
    }

    /**
     * Aloca o super-bloco grande de prefill (`M <= m_max`, alinhado a `2 MiB`), sub-aloca os buffers quentes `M <= 16`
     * de decode no `Segment 0` e reserva os buffers host pinned `h_prop_pin_` e `h_alvo_pin_`.
     *
     * @param m_max largura máxima `M` de onda de prefill (`2048`)
     * @return void
     * @throws std::runtime_error ou std::logic_error se qualquer alocação GPU/host pinned falhar
     * @llmdoc Separa buffers frios de prefill (`>= 256 MiB`, `Segment 3`) dos buffers quentes `M <= 16` (`Segment 0`).
     */
    void alocar_arena_(uint32_t m_max) {
        using namespace megakernel::glimmer15;
        cap_arena_m_ = m_max;
        constexpr size_t H = size_t(dimensoes_glimmer15::OCULTO);
        constexpr size_t I = size_t(dimensoes_glimmer15::INTERMEDIARIO);
        constexpr size_t QKVG = size_t(dimensoes_glimmer15::DIM_QKV_GATE);
        constexpr size_t M64 = size_t(M_VERIFY_LOTE_MAX);

        auto alinhar_256 = [](size_t b) constexpr noexcept -> size_t { return (b + 255u) & ~size_t(255u); };
        const size_t bytes_gate_up = size_t(m_max) * 2u * I * 2u;
        bytes_qkv_gate_ = size_t(m_max) * QKVG * 2u;
        bytes_scratch_qat_k6656_ = alinhar_256(bytes_scratch_qat_int8_g15(m_max, uint32_t(H)));
        bytes_scratch_qat_ = std::max(
            alinhar_256(bytes_scratch_qat_int8_g15(m_max, uint32_t(I))),
            3u * bytes_scratch_qat_k6656_);

        // 1) Super-bloco grande de prefill + buffers frios de vocabulário completo (d_cotas_2b_ / d_logits_f32_ e d_lista_sorteio_, M <= 64) alinhado a 2 MiB no Segment 3 / GTT
        const size_t b_res = alinhar_256(size_t(m_max) * H * 2u);
        const size_t b_nrm = alinhar_256(size_t(m_max) * H * 2u);
        const size_t b_qkv = alinhar_256(bytes_qkv_gate_);
        const size_t b_qn  = alinhar_256(size_t(m_max) * 4096u * 2u);
        const size_t b_att = alinhar_256(size_t(m_max) * 4096u * 2u);
        const size_t b_sub = alinhar_256(size_t(m_max) * H * 2u);
        const size_t b_gu  = alinhar_256(bytes_gate_up);
        const size_t b_swi = alinhar_256(size_t(m_max) * I * 2u);
        const size_t b_scr = alinhar_256(bytes_scratch_qat_);
        const size_t b_lst = alinhar_256(M64 * G15_VOCAB * sizeof(uint32_t));
        const size_t b_cot = alinhar_256(M64 * G15_VOCAB * sizeof(float));
        const size_t total_prefill =
            b_res + b_nrm + b_qkv + b_qn + b_att + b_sub + b_gu + b_swi + b_scr + b_lst + b_cot;

        uint8_t* ptr_pre = nullptr;
        size_t cap_pre = 0u;
        auto blk_pre = megakernel::host_win::alocar_alinhado_pool_host_unificado(
            total_prefill, size_t(2) << 20, ptr_pre, cap_pre, forcar_folga_2mib_, "arena_prefill_2mib_superblock");
        blocos_arena_.push_back(blk_pre);
        bytes_arena_alocados_ += uint64_t(blk_pre.bytes);

        size_t cur_pre = 0u;
        auto fatia_pre = [&](size_t tam) -> uint8_t* {
            uint8_t* out = ptr_pre + cur_pre;
            cur_pre += tam;
            return out;
        };
        d_residual_         = reinterpret_cast<uint16_t*>(fatia_pre(b_res));
        d_norm_             = reinterpret_cast<uint16_t*>(fatia_pre(b_nrm));
        d_qkv_gate_         = reinterpret_cast<uint16_t*>(fatia_pre(b_qkv));
        d_q_norm_           = reinterpret_cast<uint16_t*>(fatia_pre(b_qn));
        d_attn_out_         = reinterpret_cast<uint16_t*>(fatia_pre(b_att));
        d_sub_out_          = reinterpret_cast<uint16_t*>(fatia_pre(b_sub));
        d_gate_up_          = reinterpret_cast<uint16_t*>(fatia_pre(b_gu));
        d_swiglu_           = reinterpret_cast<uint16_t*>(fatia_pre(b_swi));
        d_scratch_qat_int8_ = fatia_pre(b_scr);
        d_lista_sorteio_    = reinterpret_cast<uint32_t*>(fatia_pre(b_lst));
        d_cotas_2b_         = reinterpret_cast<float*>(fatia_pre(b_cot));

        // 2) Buffers quentes M <= 64 (4 vagas × 16 tokens) residentes 100% nos 5 slabs de 46 MiB do Segment 0 (cada item <= 13,88 MiB <= 20 MiB!)
        bytes_qkv_gate_m16_ = M64 * QKVG * 2u;
        const size_t bm16_res = alinhar_256(M64 * H * 2u);
        const size_t bm16_nrm = alinhar_256(M64 * H * 2u);
        const size_t bm16_qkv = alinhar_256(bytes_qkv_gate_m16_);
        const size_t bm16_qn  = alinhar_256(M64 * 4096u * 2u);
        const size_t bm16_att = alinhar_256(M64 * 4096u * 2u);
        const size_t bm16_sub = alinhar_256(M64 * H * 2u);
        const size_t bm16_gu  = alinhar_256(M64 * 2u * I * 2u);
        const size_t bm16_swi = alinhar_256(M64 * I * 2u);
        const size_t bm16_ctx = alinhar_256(M64 * H * 2u);
        const size_t bm16_kv  = size_t(dimensoes_glimmer15::DF2_CAMADAS) * alinhar_256(M64 * 2048u * 2u);
        const size_t total_m16_ativ =
            bm16_res + bm16_nrm + bm16_qkv + bm16_qn + bm16_att + bm16_sub + bm16_gu + bm16_swi + bm16_ctx + bm16_kv;
        uint8_t* ptr_m16 = alocar_seg0_arena_<uint8_t>(total_m16_ativ, "arena_decode_m64_seg0");
        size_t cur_m16 = 0u;
        auto fatia_m16 = [&](size_t tam) -> uint8_t* {
            uint8_t* out = ptr_m16 + cur_m16;
            cur_m16 += tam;
            return out;
        };
        d_residual_m16_  = reinterpret_cast<uint16_t*>(fatia_m16(bm16_res));
        d_norm_m16_      = reinterpret_cast<uint16_t*>(fatia_m16(bm16_nrm));
        d_qkv_gate_m16_  = reinterpret_cast<uint16_t*>(fatia_m16(bm16_qkv));
        d_q_norm_m16_    = reinterpret_cast<uint16_t*>(fatia_m16(bm16_qn));
        d_attn_out_m16_  = reinterpret_cast<uint16_t*>(fatia_m16(bm16_att));
        d_sub_out_m16_   = reinterpret_cast<uint16_t*>(fatia_m16(bm16_sub));
        d_gate_up_m16_   = reinterpret_cast<uint16_t*>(fatia_m16(bm16_gu));
        d_swiglu_m16_    = reinterpret_cast<uint16_t*>(fatia_m16(bm16_swi));
        d_df2_ctx_h_m16_ = reinterpret_cast<uint16_t*>(fatia_m16(bm16_ctx));
        d_df2_k_tmp_m16_ = reinterpret_cast<uint16_t*>(fatia_m16(bm16_kv));

        bytes_scratch_qat_m16_ = alinhar_256(bytes_scratch_qat_int8_g15(uint32_t(M64), uint32_t(I)));
        d_scratch_qat_m16_ = alocar_seg0_arena_<uint8_t>(bytes_scratch_qat_m16_, "d_scratch_qat_m64");
        d_ids_in_  = alocar_seg0_arena_<int32_t>(size_t(m_max) * sizeof(int32_t), "d_ids_in");
        d_ids_df2_ = alocar_seg0_arena_<int32_t>(M64 * sizeof(int32_t), "d_ids_df2");
        d_vis_idx_ = alocar_seg0_arena_<int32_t>(size_t(m_max) * sizeof(int32_t), "d_vis_idx");
        d_scratch_top16_df2_ = alocar_seg0_arena_<float>(
            2u * M64 * BLOCOS_CABECA_TOP16_WMMA_DF2_G15 * 16u * sizeof(float), "d_scratch_top16_df2");
        d_x_exatas_ = alocar_seg0_arena_<float>(M64 * G15_EXATAS * sizeof(float), "d_x_exatas");
        d_x_rem_ = alocar_seg0_arena_<uint16_t>(M64 * G15_NAO_EXATAS * 2u, "d_x_rem");
        d_norma_rem_ = alocar_seg0_arena_<float>(M64 * sizeof(float), "d_norma_rem");
        d_melhor_est_val_ = alocar_seg0_arena_<float>(M64 * BLOCOS_TRIAGEM_CABECA * sizeof(float), "d_melhor_est_val");
        d_melhor_est_id_ = alocar_seg0_arena_<int32_t>(M64 * BLOCOS_TRIAGEM_CABECA * sizeof(int32_t), "d_melhor_est_id");
        d_corte_exato_ = alocar_seg0_arena_<float>(M64 * sizeof(float), "d_corte_exato");
        d_id_lider_ = alocar_seg0_arena_<int32_t>(M64 * sizeof(int32_t), "d_id_lider");
        d_parc_val_ = alocar_seg0_arena_<float>(M64 * BLOCOS_TRIAGEM_CABECA * sizeof(float), "d_parc_val");
        d_parc_id_ = alocar_seg0_arena_<int32_t>(M64 * BLOCOS_TRIAGEM_CABECA * sizeof(int32_t), "d_parc_id");
        d_argmax_out_ = alocar_seg0_arena_<int32_t>(M64 * sizeof(int32_t), "d_argmax_out");
        d_sorteio_out_ = alocar_seg0_arena_<int32_t>(M64 * sizeof(int32_t), "d_sorteio_out");
        // Aliasing sem perda: d_logits_f32_ (estocástico / logprobs) é 100% temporalmente disjunto de d_cotas_2b_
        d_logits_f32_ = d_cotas_2b_;
        d_param_amost_ = alocar_seg0_arena_<megakernel::amostragem::ParamAmostragemDev>(
            MAX_VAGAS_LOTE * sizeof(megakernel::amostragem::ParamAmostragemDev), "d_param_amost");
        d_estado_sorteio_ = alocar_seg0_arena_<megakernel::amostragem::EstadoSorteio>(
            M64 * sizeof(megakernel::amostragem::EstadoSorteio), "d_estado_sorteio");
        exigir_hip_g15(hipMemset(d_estado_sorteio_, 0, M64 * sizeof(megakernel::amostragem::EstadoSorteio)), "zero_sorteio");
        d_logprobs_ids_ = alocar_seg0_arena_<int32_t>(24u * sizeof(int32_t), "d_lp_ids");
        d_logprobs_vals_ = alocar_seg0_arena_<double>(24u * sizeof(double), "d_lp_vals");

        d_taps_passo_ = alocar_seg0_arena_<uint16_t>(
            M64 * size_t(dimensoes_glimmer15::DF2_DIM_CONTEXTO) * 2u, "d_taps_passo");
        d_taps_prefill_ = nullptr;

        // Aliasing alinhado a 256 B na metade superior de d_gate_up_ (+64 MiB..+130 MiB <= 156 MiB), com 5 fatias K|V disjuntas!
        const size_t off_ctx_b = size_t(64ull << 20);
        const size_t bytes_ctx_h = alinhar_256(size_t(dimensoes_glimmer15::JANELA_SWA) * H * 2u);
        const size_t bytes_kv_por_camada = alinhar_256(size_t(dimensoes_glimmer15::JANELA_SWA) * 2048u * 2u);
        const size_t bytes_kv_todas_camadas = size_t(dimensoes_glimmer15::DF2_CAMADAS) * bytes_kv_por_camada;
        const size_t off_k_b = off_ctx_b + bytes_ctx_h;
        if (off_k_b + bytes_kv_todas_camadas > bytes_gate_up) {
            throw std::logic_error("ExecutorGlimmer15HIP: d_gate_up_ capacity smaller than DFlash2 aliased region");
        }
        auto* base_gu_u8 = reinterpret_cast<uint8_t*>(d_gate_up_);
        d_df2_ctx_h_ = reinterpret_cast<uint16_t*>(base_gu_u8 + off_ctx_b);
        d_df2_k_tmp_ = reinterpret_cast<uint16_t*>(base_gu_u8 + off_k_b);
        d_df2_v_tmp_ = d_df2_k_tmp_ + 1024u;

        d_df2_conv_ = alocar_seg0_arena_<uint16_t>(M64 * 1664u * 2u, "d_df2_conv");
        d_df2_sel_h_ = alocar_seg0_arena_<uint16_t>(M64 * 256u * 2u, "d_df2_sel_h");

        // 3) Buffers host pinned para pipeline Zero-Stall DFlash2 -> Verify M<=64 + anel 4-ondas H2D assíncrono + eventos GPU-GPU
        exigir_hip_g15(
            hipHostMalloc(reinterpret_cast<void**>(&h_prop_pin_), M64 * sizeof(int32_t), hipHostMallocDefault),
            "hipHostMalloc h_prop_pin");
        exigir_hip_g15(
            hipHostMalloc(reinterpret_cast<void**>(&h_alvo_pin_), M64 * sizeof(int32_t), hipHostMallocDefault),
            "hipHostMalloc h_alvo_pin");
        exigir_hip_g15(
            hipHostMalloc(reinterpret_cast<void**>(&h_sorteio_pin_), M64 * sizeof(int32_t), hipHostMallocDefault),
            "hipHostMalloc h_sorteio_pin");
        exigir_hip_g15(
            hipHostMalloc(reinterpret_cast<void**>(&h_param_amost_pin_),
                          MAX_VAGAS_LOTE * sizeof(megakernel::amostragem::ParamAmostragemDev), hipHostMallocDefault),
            "hipHostMalloc h_param_amost_pin");
        exigir_hip_g15(
            hipHostMalloc(reinterpret_cast<void**>(&h_ids_onda_pin_),
                          size_t(ANEL_ONDAS_PIN) * size_t(m_max) * sizeof(int32_t), hipHostMallocDefault),
            "hipHostMalloc h_ids_onda_pin");
        exigir_hip_g15(
            hipHostMalloc(reinterpret_cast<void**>(&h_vis_onda_pin_),
                          size_t(ANEL_ONDAS_PIN) * size_t(m_max) * sizeof(int32_t), hipHostMallocDefault),
            "hipHostMalloc h_vis_onda_pin");
        for (uint32_t s = 0u; s < ANEL_ONDAS_PIN; ++s) {
            exigir_hip_g15(
                hipEventCreateWithFlags(&ev_onda_pin_[s], hipEventDisableTiming),
                "hipEventCreate ev_onda_pin");
            ev_onda_pin_ativo_[s] = false;
        }
        for (uint32_t b = 0u; b < MAX_VAGAS_LOTE; ++b) {
            exigir_hip_g15(
                hipEventCreateWithFlags(&ev_sync_vaga_[b], hipEventDisableTiming),
                "hipEventCreate ev_sync_vaga");
        }
        cursor_onda_pin_ = 0u;
        exigir_hip_g15(
            hipEventCreateWithFlags(&ev_arena_livre_, hipEventDisableTiming),
            "hipEventCreate ev_arena_livre");
        exigir_hip_g15(
            hipEventCreateWithFlags(&ev_sync_amostragem_, hipEventDisableTiming),
            "hipEventCreate ev_sync_amostragem");
    }

    /**
     * Retorna o limiar mínimo `M` de tokens da onda para engajar os contratos fixos `M = 2048` da NPU XDNA 2.
     * @return uint32_t `64u` em `--eco-mode` (`< 40 W`) ou `512u` em modo normal/`--fast`
     */
    uint32_t limiar_m_npu_() const noexcept {
        return modo_eco_ ? 64u : 512u;
    }

    /**
     * Executa em uma única varredura das `52` camadas + `DFlash2` + `lm_head` um subconjunto homogêneo (`2 <= K <= 4`,
     * `M_total <= 2048`) de vagas de `executar_prefill_lote_curto` que compartilham o mesmo acelerador (`usar_npu`).
     *
     * @param pool pool compartilhado de páginas KV globais
     * @param vagas ponteiros para as `K` (`2 .. 4`) vagas do subconjunto homogêneo
     * @param ids_por_vaga ponteiros host para os tokens `[n_b]` de cada vaga do subconjunto
     * @param comprimentos quantidade `n_b` (`>= 1`) de tokens de cada vaga
     * @param pisos_taps_absolutos piso absoluto de sobrevivência dos taps `DFlash2` por vaga
     * @param tokens_saida span `[K]` preenchido com o primeiro token amostrado de cada vaga
     * @param usar_npu verdadeiro quando todas as vagas do subconjunto são elegíveis à NPU XDNA 2 (`n_b >= limiar_m_npu_()`)
     * @return void
     * @throws std::runtime_error em falha HIP/XRT ou logit não-finito
     * @llmdoc Garante que cada vaga execute exatamente no mesmo acelerador (`GPU QAT INT8a` ou `NPU XDNA 2 + GPU`) que em `B = 1`.
     */
    void executar_prefill_lote_curto_homogeneo_(
        PoolPaginasKVGlobalG15HIP& pool,
        std::span<EstadoVagaGlimmer15HIP*> vagas,
        std::span<const int32_t* const> ids_por_vaga,
        std::span<const uint32_t> comprimentos,
        std::span<const uint32_t> pisos_taps_absolutos,
        std::span<int32_t> tokens_saida,
        bool usar_npu
    ) {
        using namespace megakernel::glimmer15;
        const size_t K = vagas.size();

        MapaLoteVerifyG15 mapa_qkv{};
        mapa_qkv.n_vagas = static_cast<uint32_t>(K);
        mapa_qkv.pool_global_bytes = pool.dados_dev();
        mapa_qkv.formato_global = pool.formato();

        MapaPrefillLoteG15 mapa_attn{};
        mapa_attn.n_vagas = static_cast<uint32_t>(K);
        mapa_attn.pool_global_bytes = pool.dados_dev();
        mapa_attn.formato_global = pool.formato();

        IndicesFinaisPrefillLoteG15 idx_finais{};
        idx_finais.n_vagas = static_cast<uint32_t>(K);

        uint32_t m_total = 0u;
        uint32_t bq_total = 0u;
        for (size_t b = 0u; b < K; ++b) {
            const uint32_t n_b = comprimentos[b];
            mapa_qkv.m_offset[b] = m_total;
            mapa_attn.bloco_q_offset[b] = bq_total;
            mapa_attn.m_ini[b] = m_total;
            mapa_attn.tokens_vaga[b] = n_b;
            if (n_b > 16u) {
                bq_total += (n_b + 15u) / 16u;
            }
            m_total += n_b;
            idx_finais.idx_linha[b] = m_total - 1u;
        }
        mapa_qkv.m_offset[K] = m_total;
        mapa_attn.bloco_q_offset[K] = bq_total;

        for (size_t b = 0u; b < K; ++b) {
            EstadoVagaGlimmer15HIP& vaga = *vagas[b];
            const uint32_t pos_ini_b = vaga.posicao_atual;
            const uint32_t n_b = comprimentos[b];
            vaga.garantir_paginas_ate(pool, pos_ini_b + n_b);
            vaga.lookup_o1.anexar_faixa(ids_por_vaga[b], ids_por_vaga[b] + n_b);
            vaga.ultimo_campo_logprobs.clear();

            mapa_qkv.pos_base[b] = pos_ini_b;
            mapa_qkv.anel_local_bf16[b] = vaga.anel_local_bf16;
            mapa_qkv.tabela_paginas[b] = vaga.tabela_paginas_dev;
            mapa_qkv.max_paginas_vaga[b] = vaga.max_paginas;

            mapa_attn.pos_inicial[b] = pos_ini_b;
            mapa_attn.anel_local_bf16[b] = vaga.anel_local_bf16;
            mapa_attn.tabela_paginas[b] = vaga.tabela_paginas_dev;
            mapa_attn.max_paginas_vaga[b] = vaga.max_paginas;
        }

        const uint32_t tokens_arbitro_npu = usar_npu
            ? std::max<uint32_t>(m_total, cadeia_NPU_E3::LIMIAR_TOKENS_M8B_ARBITRO_NPU)
            : 0u;
        cadeia_NPU_E3::GuardaPrefillNPUMultiprocesso guarda_npu_mp(false, tokens_arbitro_npu);

        hipStream_t st_lider = vagas[0]->stream_exec;
        try {
            aguardar_arena_se_outra_stream_(st_lider);
            for (size_t b = 1u; b < K; ++b) {
                hipStream_t st_seg = vagas[b]->stream_exec;
                if (st_seg != st_lider) {
                    exigir_hip_g15(hipEventRecord(ev_sync_vaga_[b], st_seg), "record follower slot stream (prefill_lote)");
                    exigir_hip_g15(hipStreamWaitEvent(st_lider, ev_sync_vaga_[b], 0u), "wait follower slot stream (prefill_lote)");
                }
            }

            const uint32_t slot_pin = (cursor_onda_pin_++) & (ANEL_ONDAS_PIN - 1u);
            if (ev_onda_pin_ativo_[slot_pin] && ev_onda_pin_[slot_pin] != nullptr) {
                exigir_hip_g15(hipEventSynchronize(ev_onda_pin_[slot_pin]), "sync pinned H2D ring slot (prefill_lote)");
                ev_onda_pin_ativo_[slot_pin] = false;
            }
            int32_t* const dst_ids_pin = h_ids_onda_pin_ + size_t(slot_pin) * size_t(cap_arena_m_);
            for (size_t b = 0u; b < K; ++b) {
                std::memcpy(dst_ids_pin + mapa_qkv.m_offset[b], ids_por_vaga[b], size_t(comprimentos[b]) * sizeof(int32_t));
            }
            exigir_hip_g15(hipMemcpyAsync(d_ids_in_, dst_ids_pin, size_t(m_total) * sizeof(int32_t),
                                          hipMemcpyHostToDevice, st_lider),
                           "H2D prefill_lote ids_in");
            if (ev_onda_pin_[slot_pin] != nullptr) {
                exigir_hip_g15(hipEventRecord(ev_onda_pin_[slot_pin], st_lider), "record pinned H2D ring slot (prefill_lote)");
                ev_onda_pin_ativo_[slot_pin] = true;
            }

            uint16_t* dst_taps = nullptr;
            if (dflash2_ != nullptr) {
                dst_taps = (m_total <= M_VERIFY_LOTE_MAX) ? d_taps_passo_ : d_taps_prefill_;
            }

            executar_tronco_52_camadas_(
                *vagas[0], pool, m_total, 0u, /*usar_visao=*/false, usar_npu,
                dst_taps, 0u, (dst_taps != nullptr) ? m_total : 0u,
                /*precisa_residual_final=*/true, &mapa_qkv, &mapa_attn, st_lider);

            for (size_t b = 0u; b < K; ++b) {
                EstadoVagaGlimmer15HIP& vaga = *vagas[b];
                vaga.posicao_atual += comprimentos[b];
                vaga.max_posicao_escrita_swa = std::max(vaga.max_posicao_escrita_swa, vaga.posicao_atual);
            }

            if (dst_taps != nullptr && dflash2_ != nullptr) {
                injetar_taps_dflash2_prefill_lote_gpu_(
                    st_lider, vagas, dst_taps, mapa_qkv.m_offset, mapa_qkv.pos_base,
                    comprimentos, pisos_taps_absolutos);
            }

            const bool usar_arena_m16 = (m_total <= M_VERIFY_LOTE_MAX) && (d_residual_m16_ != nullptr);
            const uint16_t* buf_res_onda = usar_arena_m16 ? d_residual_m16_ : d_residual_;
            hipLaunchKernelGGL(
                glimmer15_rmsnorm_final_indices_lote_g15,
                dim3(static_cast<uint32_t>(K)), dim3(256u), 0u, st_lider,
                buf_res_onda, pesos_.norm_final, d_norm_m16_, idx_finais, dimensoes_glimmer15::RMS_NORM_EPS);
            checar_lancamento_g15("glimmer15_rmsnorm_final_indices_lote_g15");

            bool alguma_estocastica = false;
            bool alguma_gulosa = false;
            for (size_t b = 0u; b < K; ++b) {
                if (vagas[b]->amostragem.ativa()) alguma_estocastica = true;
                else alguma_gulosa = true;
            }

            lancar_cabeca_argmax_wmma_m16_g15(
                pesos_.lm_head_bf16, pesos_.lm_head, d_norm_m16_, static_cast<uint32_t>(K),
                alguma_gulosa ? d_parc_val_ : nullptr,
                alguma_gulosa ? d_parc_id_ : nullptr,
                alguma_gulosa ? d_argmax_out_ : nullptr,
                st_lider,
                alguma_estocastica ? d_logits_f32_ : nullptr,
                d_scratch_qat_m16_, bytes_scratch_qat_m16_);
            checar_lancamento_g15("lancar_cabeca_argmax_wmma_m16_g15(prefill_lote)");

            if (alguma_gulosa) {
                exigir_hip_g15(hipMemcpyAsync(h_alvo_pin_, d_argmax_out_, K * sizeof(int32_t),
                                              hipMemcpyDeviceToHost, st_lider),
                               "D2H greedy prefill_lote tokens");
            }
            if (alguma_estocastica) {
                megakernel::amostragem::LinhasSorteio linhas{};
                for (size_t b = 0u; b < K; ++b) {
                    const uint32_t pos_ult_b = mapa_qkv.pos_base[b] + comprimentos[b] - 1u;
                    h_param_amost_pin_[b] = megakernel::amostragem::montar_param_amostragem(
                        vagas[b]->amostragem, pos_ult_b);
                    linhas.acrescentar(d_param_amost_ + b, 1u);
                }
                exigir_hip_g15(
                    hipMemcpyAsync(d_param_amost_, h_param_amost_pin_,
                                   K * sizeof(megakernel::amostragem::ParamAmostragemDev),
                                   hipMemcpyHostToDevice, st_lider),
                    "H2D prefill_lote sampling params");
                megakernel::amostragem::lancar_sorteio<G15_VOCAB>(
                    d_logits_f32_, linhas, d_estado_sorteio_, d_lista_sorteio_, d_sorteio_out_, st_lider,
                    [](const char* etapa) { exigir_hip_g15(hipGetLastError(), etapa); });
                exigir_hip_g15(hipMemcpyAsync(h_sorteio_pin_, d_sorteio_out_, K * sizeof(int32_t),
                                              hipMemcpyDeviceToHost, st_lider),
                               "D2H stochastic prefill_lote tokens");
            }

            sincronizar_amostragem_stream_(st_lider, /*modo_baixa_latencia=*/!usar_npu);
            if (usar_npu && sessao_npu_) {
                sessao_npu_->verificar_saude_pos_onda();
            }

            for (size_t b = 0u; b < K; ++b) {
                const int32_t tok = vagas[b]->amostragem.ativa() ? h_sorteio_pin_[b] : h_alvo_pin_[b];
                if (tok < 0 || tok >= dimensoes_glimmer15::VOCABULARIO) {
                    throw std::runtime_error("ExecutorGlimmer15HIP: non-finite logits or out-of-range sampled token");
                }
                tokens_saida[b] = tok;
            }

            registrar_uso_arena_(st_lider);
            for (size_t b = 1u; b < K; ++b) {
                hipStream_t st_seg = vagas[b]->stream_exec;
                if (st_seg != st_lider && ev_arena_livre_ != nullptr) {
                    exigir_hip_g15(hipStreamWaitEvent(st_seg, ev_arena_livre_, 0u), "order follower stream post-prefill_lote");
                }
            }
        } catch (...) {
            (void)hipStreamSynchronize(st_lider);
            throw;
        }
    }

    /**
     * Executa o tronco completo de `52` camadas sobre `m_tokens` (`1 .. 2048`) com pipeline NPU+GPU e captura de taps,
     * tanto para vaga única (`mapa_qkv_lote == nullptr`) quanto para prefill curto coalescido `bloco_lote` (`2 <= K <= 4`).
     *
     * @param vaga estado da vaga (ou vaga líder quando `mapa_qkv_lote != nullptr`)
     * @param pool pool compartilhado de páginas KV globais
     * @param m_tokens quantidade `M` de linhas ativas (`1 .. 2048`)
     * @param pos_ini posição absoluta inicial quando `mapa_qkv_lote == nullptr`
     * @param usar_visao verdadeiro quando há embeddings visuais `ViT-G/14`
     * @param usar_npu verdadeiro para habilitar o co-processamento XDNA 2 NPU
     * @param taps_destino buffer opcional `[M, 33280]` BF16 para capturar os `5` taps do `DFlash2`
     * @param desl_tap deslocamento inicial de captura de taps
     * @param max_tap quantidade máxima de linhas de taps a gravar
     * @param precisa_residual_final falso apenas em ondas intermediárias de prefill longo (otimização `ultima_so_kv`)
     * @param mapa_qkv_lote descritor opcional por vaga para preparo `QKV + RoPE + gravação KV` em `bloco_lote`
     * @param mapa_attn_lote descritor opcional por vaga para atenção `Full-D128` multi-vaga em `bloco_lote`
     * @param stream_override stream HIP explícita opcional (`nullptr` usa `vaga.stream_exec`)
     * @return void
     * @throws std::runtime_error em falha HIP ou XRT
     * @llmdoc Todas as operações lineares por token (Embedding, RMSNorm, QAT INT8, GEMMs GPU e os 8 contratos XDNA 2 NPU)
     *   rodam sobre `[0 .. m_tokens)` sem depender de fronteira de vaga (`0 ULP`).
     */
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
        bool precisa_residual_final = true,
        const megakernel::glimmer15::MapaLoteVerifyG15* mapa_qkv_lote = nullptr,
        const megakernel::glimmer15::MapaPrefillLoteG15* mapa_attn_lote = nullptr,
        hipStream_t stream_override = nullptr
    ) {
        using namespace megakernel::glimmer15;
        hipStream_t st = (stream_override != nullptr) ? stream_override : vaga.stream_exec;
        const bool em_lote_prefill = (mapa_qkv_lote != nullptr && mapa_attn_lote != nullptr);
        constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);
        constexpr uint32_t I = uint32_t(dimensoes_glimmer15::INTERMEDIARIO);
        constexpr uint32_t QKVG = uint32_t(dimensoes_glimmer15::DIM_QKV_GATE);

        const bool usar_arena_m16 =
            (m_tokens <= M_VERIFY_LOTE_MAX) && (d_residual_m16_ != nullptr);
        uint16_t* const buf_residual = usar_arena_m16 ? d_residual_m16_ : d_residual_;
        uint16_t* const buf_norm     = usar_arena_m16 ? d_norm_m16_     : d_norm_;
        uint16_t* const buf_qkv_gate = usar_arena_m16 ? d_qkv_gate_m16_ : d_qkv_gate_;
        const size_t cap_qkv_gate    = usar_arena_m16 ? bytes_qkv_gate_m16_ : bytes_qkv_gate_;
        uint16_t* const buf_q_norm   = usar_arena_m16 ? d_q_norm_m16_   : d_q_norm_;
        uint16_t* const buf_attn_out = usar_arena_m16 ? d_attn_out_m16_ : d_attn_out_;
        uint16_t* const buf_sub_out  = usar_arena_m16 ? d_sub_out_m16_  : d_sub_out_;
        uint16_t* const buf_gate_up  = usar_arena_m16 ? d_gate_up_m16_  : d_gate_up_;
        uint16_t* const buf_swiglu   = usar_arena_m16 ? d_swiglu_m16_   : d_swiglu_;

        // 1) Embedding + MuseGlimmerTextNormedEmbedding (eps = 1e-5, sem escala; suporta FractionalQ4G256, 6b-Patch, INT8 e BF16)
        lancar_embedding_norm_mat_g15(
            pesos_.embed_tokens_bf16, pesos_.embed_tokens, d_ids_in_, buf_residual, m_tokens,
            /*aplicar_embed_norm=*/true, st,
            usar_visao ? vaga.buf_visao_emb : nullptr, usar_visao ? d_vis_idx_ : nullptr);
        checar_lancamento_g15("lancar_embedding_norm_mat_g15");

        const auto kv_dev = em_lote_prefill ? VisaoKVHibridoG15Dev{} : vaga.visao_kv(pool);
        const uint32_t limiar_m_npu = limiar_m_npu_();
        const bool npu_onda = usar_npu && (sessao_npu_ != nullptr) && sessao_npu_->ativa() && (m_tokens >= limiar_m_npu);
        const bool usar_scr_m16 =
            (m_tokens <= M_VERIFY_LOTE_MAX) && (d_scratch_qat_m16_ != nullptr);
        uint8_t* const scr_qat = usar_scr_m16 ? d_scratch_qat_m16_ : d_scratch_qat_int8_;
        const size_t cap_scr_qat = usar_scr_m16 ? bytes_scratch_qat_m16_ : bytes_scratch_qat_;

        void* const scr_h0 = d_scratch_qat_int8_;
        void* const scr_h1 = d_scratch_qat_int8_ + bytes_scratch_qat_k6656_;
        void* const scr_h2 = d_scratch_qat_int8_ + 2u * bytes_scratch_qat_k6656_;

        VisaoScratchQATInt8G15 vis_qkv_q8{};
        bool qkv_ja_preparado = false;

        for (int c = 0; c < dimensoes_glimmer15::CAMADAS; ++c) {
            const auto& L = pesos_.camadas[size_t(c)];
            const auto& desc = dimensoes_glimmer15::TABELA_CAMADAS[size_t(c)];
            const bool eh_glob = (desc.tipo == dimensoes_glimmer15::TipoAtencaoGlimmer15::GLOBAL_NOPE);
            const uint32_t idx_sub = static_cast<uint32_t>(eh_glob ? desc.indice_global : desc.indice_local);
            const bool ultima_so_kv = !precisa_residual_final && ((c + 1) == dimensoes_glimmer15::CAMADAS);
            const bool qkv_fq4_qat = eh_matriz_fq4_qat_g15(L.qkv_gate);
            const bool npu_qkv = !ultima_so_kv && npu_onda && sessao_npu_->tem_lookahead_qkv(uint32_t(c));

            if (!qkv_ja_preparado) {
                if (qkv_fq4_qat) {
                    vis_qkv_q8 = lancar_rmsnorm_quantizar_qat_int8_g15(
                        buf_residual, L.input_layernorm, m_tokens, H, H, dimensoes_glimmer15::RMS_NORM_EPS,
                        /*centrada=*/true, scr_qat, cap_scr_qat, st,
                        npu_qkv ? buf_norm : nullptr, H);
                } else {
                    hipLaunchKernelGGL(glimmer15_rmsnorm_centrada_m16, dim3(m_tokens), dim3(256u), 0u, st,
                                       buf_residual, L.input_layernorm, buf_norm, m_tokens, dimensoes_glimmer15::RMS_NORM_EPS);
                    checar_lancamento_g15("glimmer15_rmsnorm_centrada_m16(input)");
                }
            }
            qkv_ja_preparado = false;

            if (ultima_so_kv) {
                // Onda intermediária na camada 51 (Global NoPE, sem tap DFlash2): projeta apenas K|V [8192..8704).
                if (qkv_fq4_qat) {
                    lancar_gemm_fq4_x_ja_quantizado_g15(
                        L.qkv_gate, vis_qkv_q8, buf_qkv_gate, m_tokens, QKVG,
                        8192u, 512u, 0u, H, 8192u, false, st, false);
                } else {
                    lancar_projecao_densa_fatiada_g15(
                        L.qkv_gate, buf_norm, buf_qkv_gate, m_tokens, H, QKVG, 8192u, 512u, 0u, H, 8192u, false, st,
                        false, scr_qat, cap_scr_qat);
                }
                if (em_lote_prefill) {
                    hipLaunchKernelGGL(glimmer15_preparar_qkv_cache_lote_g15, dim3(34u, m_tokens), dim3(64u), 0u, st,
                                       buf_qkv_gate, buf_q_norm, *mapa_qkv_lote, eh_glob, idx_sub);
                } else {
                    hipLaunchKernelGGL(glimmer15_preparar_qkv_cache_m16, dim3(34u, m_tokens), dim3(64u), 0u, st,
                                       buf_qkv_gate, buf_q_norm, kv_dev, m_tokens, pos_ini, eh_glob, idx_sub);
                }
                checar_lancamento_g15("glimmer15_preparar_qkv_cache_m16(ultima_so_kv)");
                break;
            }

            const bool npu_op = npu_onda && sessao_npu_->tem_oproj(uint32_t(c));
            const bool op_fq4_qat = eh_matriz_fq4_qat_g15(L.o_proj);
            bool oproj_ja_executada = false;

            if (npu_qkv) {
                // Overlap 100% paralelo: NPU XDNA 2 calcula attn_gate [4096 .. 4096 + n_npu_gate) enquanto a GPU
                // calcula Q [0..4096), KV [8192..8704) (+ gate restante/cauda K), RoPE e toda a FlashAttention WMMA!
                const uint32_t desl_gate = sessao_npu_->desl_canal_qkv_npu();
                const uint32_t n_npu_gate = sessao_npu_->canais_lookahead_qkv(uint32_t(c));
                const uint32_t k_npu_gate = sessao_npu_->reducao_k_lookahead_qkv(uint32_t(c));
                const auto tk_gate = sessao_npu_->enfileirar_lookahead_qkv(
                    uint32_t(c), buf_norm, H, m_tokens, st, /*ao_lado=*/false, /*despachar_wddm=*/true);
                const uint32_t ini_rem_qkv = desl_gate + n_npu_gate;

                if (qkv_fq4_qat) {
                    // Consome vis_qkv_q8 [M, 6656] somente-leitura com 0 re-quantização e 100% de overlap AQL!
                    lancar_gemm_fq4_x_ja_quantizado_g15(
                        L.qkv_gate, vis_qkv_q8, buf_qkv_gate, m_tokens, QKVG,
                        0u, desl_gate, 0u, H, 0u, false, st, /*ao_lado=*/true);
                    lancar_gemm_fq4_x_ja_quantizado_g15(
                        L.qkv_gate, vis_qkv_q8, buf_qkv_gate, m_tokens, QKVG,
                        ini_rem_qkv, QKVG - ini_rem_qkv, 0u, H, ini_rem_qkv, false, st, /*ao_lado=*/true);
                    if (k_npu_gate < H) {
                        lancar_gemm_fq4_x_ja_quantizado_g15(
                            L.qkv_gate, vis_qkv_q8, buf_qkv_gate, m_tokens, QKVG,
                            desl_gate, n_npu_gate, k_npu_gate, H - k_npu_gate, desl_gate, false, st, /*ao_lado=*/true);
                    }
                } else {
                    // Q [0..4096) integral (0..H)
                    lancar_projecao_densa_fatiada_g15(
                        L.qkv_gate, buf_norm, buf_qkv_gate, m_tokens, H, QKVG,
                        0u, desl_gate, 0u, H, 0u, false, st, /*ao_lado=*/true,
                        scr_h0, bytes_scratch_qat_k6656_);
                    // Restante de gate (quando n_npu_gate < 4096 em eco) + K|V [8192..8704) integral (0..H)
                    lancar_projecao_densa_fatiada_g15(
                        L.qkv_gate, buf_norm, buf_qkv_gate, m_tokens, H, QKVG,
                        ini_rem_qkv, QKVG - ini_rem_qkv, 0u, H, ini_rem_qkv, false, st, /*ao_lado=*/true,
                        scr_h1, bytes_scratch_qat_k6656_);
                    // Cauda K = 512 de attn_gate [4096 .. 4096 + n_npu_gate) quando k_npu_gate < H (6144 < 6656)
                    if (k_npu_gate < H) {
                        lancar_projecao_densa_fatiada_g15(
                            L.qkv_gate, buf_norm, buf_qkv_gate, m_tokens, H, QKVG,
                            desl_gate, n_npu_gate, k_npu_gate, H - k_npu_gate, desl_gate, false, st, /*ao_lado=*/true,
                            scr_h2, bytes_scratch_qat_k6656_);
                    }
                }

                // Lança RoPE/KV cache e FlashAttention IMEDIATAMENTE sem esperar tk_gate da NPU!
                if (em_lote_prefill) {
                    hipLaunchKernelGGL(glimmer15_preparar_qkv_cache_lote_g15, dim3(34u, m_tokens), dim3(64u), 0u, st,
                                       buf_qkv_gate, buf_q_norm, *mapa_qkv_lote, eh_glob, idx_sub);
                    checar_lancamento_g15("glimmer15_preparar_qkv_cache_lote_g15");
                    lancar_atencao_gqa16_wmma_prefill_lote_g15(
                        buf_q_norm, /*qkv_gate_in=*/nullptr, *mapa_attn_lote, buf_attn_out, eh_glob, idx_sub, st);
                    checar_lancamento_g15("lancar_atencao_gqa16_wmma_prefill_lote_g15(overlap)");
                } else {
                    hipLaunchKernelGGL(glimmer15_preparar_qkv_cache_m16, dim3(34u, m_tokens), dim3(64u), 0u, st,
                                       buf_qkv_gate, buf_q_norm, kv_dev, m_tokens, pos_ini, eh_glob, idx_sub);
                    checar_lancamento_g15("glimmer15_preparar_qkv_cache_m16");
                    lancar_atencao_gqa16_wmma_g15(
                        buf_q_norm, /*qkv_gate_in=*/nullptr, kv_dev, buf_attn_out, m_tokens, pos_ini, eh_glob, idx_sub, st);
                    checar_lancamento_g15("lancar_atencao_gqa16_wmma_g15(overlap)");
                }

                // Só após a atenção: consome attn_gate da NPU e funde sigmoid(gate) + QAT INT8 direto para o_proj
                sessao_npu_->consumir_ticket(
                    tk_gate, buf_qkv_gate, m_tokens, QKVG, desl_gate,
                    /*acumular=*/(k_npu_gate < H), st);
                if (!npu_op && op_fq4_qat) {
                    const auto vis_op_q8 = lancar_porta_atencao_quantizar_qat_int8_g15(
                        buf_attn_out, buf_qkv_gate, m_tokens, scr_qat, cap_scr_qat, st);
                    lancar_gemm_fq4_x_ja_quantizado_g15(
                        L.o_proj, vis_op_q8, buf_sub_out, m_tokens, H,
                        0u, H, 0u, 4096u, 0u, false, st, false);
                    oproj_ja_executada = true;
                } else {
                    hipLaunchKernelGGL(glimmer15_aplicar_porta_atencao_m16, dim3(2u, m_tokens), dim3(256u), 0u, st,
                                       buf_attn_out, buf_qkv_gate, m_tokens);
                    checar_lancamento_g15("glimmer15_aplicar_porta_atencao_m16");
                }
            } else {
                if (qkv_fq4_qat) {
                    lancar_gemm_fq4_x_ja_quantizado_g15(
                        L.qkv_gate, vis_qkv_q8, buf_qkv_gate, m_tokens, QKVG,
                        0u, QKVG, 0u, H, 0u, false, st, false);
                } else {
                    lancar_projecao_densa_integral_g15(
                        L.qkv_gate, buf_norm, buf_qkv_gate, m_tokens, st, false, false,
                        scr_qat, cap_scr_qat);
                }
                if (em_lote_prefill) {
                    hipLaunchKernelGGL(glimmer15_preparar_qkv_cache_lote_g15, dim3(34u, m_tokens), dim3(64u), 0u, st,
                                       buf_qkv_gate, buf_q_norm, *mapa_qkv_lote, eh_glob, idx_sub);
                    checar_lancamento_g15("glimmer15_preparar_qkv_cache_lote_g15");
                    lancar_atencao_gqa16_wmma_prefill_lote_g15(
                        buf_q_norm, buf_qkv_gate, *mapa_attn_lote, buf_attn_out, eh_glob, idx_sub, st);
                    checar_lancamento_g15("lancar_atencao_gqa16_wmma_prefill_lote_g15");
                } else {
                    hipLaunchKernelGGL(glimmer15_preparar_qkv_cache_m16, dim3(34u, m_tokens), dim3(64u), 0u, st,
                                       buf_qkv_gate, buf_q_norm, kv_dev, m_tokens, pos_ini, eh_glob, idx_sub);
                    checar_lancamento_g15("glimmer15_preparar_qkv_cache_m16");
                    lancar_atencao_gqa16_wmma_g15(
                        buf_q_norm, buf_qkv_gate, kv_dev, buf_attn_out, m_tokens, pos_ini, eh_glob, idx_sub, st);
                    checar_lancamento_g15("lancar_atencao_gqa16_wmma_g15");
                }
                if (c == 0 && m_tokens > 16u) {
                    megakernel::glimmer15::npu_e3::enviar_fluxo_sem_espera_g15(st);
                }
            }

            // Saída densa o_proj (4096 -> 6656): 100% GPU fora de --eco-mode (0 stall XRT) ou 100% NPU (3 faixas) em --eco-mode.
            if (!oproj_ja_executada) {
                if (npu_op) {
                    const auto grp_op = sessao_npu_->enfileirar_oproj_eco_completo(
                        uint32_t(c), buf_attn_out, 4096u, m_tokens, st, /*ao_lado=*/false, /*despachar_wddm=*/true);
                    sessao_npu_->consumir_ticket(grp_op.tickets[0], buf_sub_out, m_tokens, H, 0u,    false, st, true);
                    sessao_npu_->consumir_ticket(grp_op.tickets[1], buf_sub_out, m_tokens, H, 4096u, false, st, true);
                    sessao_npu_->consumir_ticket(grp_op.tickets[2], buf_sub_out, m_tokens, H, 6144u, false, st, true);
                } else {
                    lancar_projecao_densa_integral_g15(
                        L.o_proj, buf_attn_out, buf_sub_out, m_tokens, st, false, false,
                        scr_qat, cap_scr_qat);
                }
            }

            // Fusão 0 ULP: post_attention_layernorm (eps = 1e-8) + residual + pre_feedforward_layernorm (eps = 1e-5) + QAT INT8
            const bool gu_fq4_qat = eh_matriz_fq4_qat_g15(L.gate_up);
            const bool npu_gu = npu_onda && sessao_npu_->tem_ffn_gate_up(uint32_t(c));
            VisaoScratchQATInt8G15 vis_gu_q8{};
            if (gu_fq4_qat) {
                vis_gu_q8 = lancar_post_norm_residual_rmsnorm_qat_int8_g15(
                    buf_sub_out, L.post_attention_layernorm, buf_residual,
                    L.pre_feedforward_layernorm, m_tokens,
                    dimensoes_glimmer15::POST_NORM_EPS, dimensoes_glimmer15::RMS_NORM_EPS,
                    scr_qat, cap_scr_qat, st,
                    npu_gu ? buf_norm : nullptr, H);
            } else {
                hipLaunchKernelGGL(glimmer15_post_norm_residual_m16, dim3(m_tokens), dim3(256u), 0u, st,
                                   buf_sub_out, L.post_attention_layernorm, buf_residual, m_tokens,
                                   dimensoes_glimmer15::POST_NORM_EPS,
                                   static_cast<uint16_t*>(nullptr), -1, 0u, 0u);
                checar_lancamento_g15("glimmer15_post_norm_residual_m16(attn)");
                hipLaunchKernelGGL(glimmer15_rmsnorm_centrada_m16, dim3(m_tokens), dim3(256u), 0u, st,
                                   buf_residual, L.pre_feedforward_layernorm, buf_norm, m_tokens,
                                   dimensoes_glimmer15::RMS_NORM_EPS);
                checar_lancamento_g15("glimmer15_rmsnorm_centrada_m16(pre_ffn)");
            }

            if (npu_gu) {
                const uint32_t n_npu_gu = sessao_npu_->canais_ffn_gate_up(uint32_t(c));
                const uint32_t k_npu_gu = sessao_npu_->reducao_k_ffn_gate_up(uint32_t(c));
                const uint32_t larg_fx_gu = sessao_npu_->largura_faixa_ffn_gate_up();
                const auto grp_gu = sessao_npu_->enfileirar_ffn_gate_up_grupo(
                    uint32_t(c), buf_norm, H, m_tokens, st, /*ao_lado=*/false, /*despachar_wddm=*/true);
                if (gu_fq4_qat) {
                    if (k_npu_gu < H) {
                        lancar_gemm_fq4_x_ja_quantizado_g15(
                            L.gate_up, vis_gu_q8, buf_gate_up, m_tokens, 2u * I,
                            0u, n_npu_gu, k_npu_gu, H - k_npu_gu, 0u, false, st, /*ao_lado=*/true);
                    }
                    lancar_gemm_fq4_x_ja_quantizado_g15(
                        L.gate_up, vis_gu_q8, buf_gate_up, m_tokens, 2u * I,
                        n_npu_gu, 2u * I - n_npu_gu, 0u, H, n_npu_gu, false, st, /*ao_lado=*/true);
                } else {
                    if (k_npu_gu < H) {
                        lancar_projecao_densa_fatiada_g15(
                            L.gate_up, buf_norm, buf_gate_up, m_tokens, H, 2u * I,
                            0u, n_npu_gu, k_npu_gu, H - k_npu_gu, 0u, false, st, /*ao_lado=*/true,
                            scr_h0, bytes_scratch_qat_k6656_);
                    }
                    lancar_projecao_densa_fatiada_g15(
                        L.gate_up, buf_norm, buf_gate_up, m_tokens, H, 2u * I,
                        n_npu_gu, 2u * I - n_npu_gu, 0u, H, n_npu_gu, false, st, /*ao_lado=*/true,
                        scr_h1, bytes_scratch_qat_k6656_);
                }
                const bool acum_gu = (k_npu_gu < H);
                for (uint32_t fg = 0u; fg < grp_gu.quantidade; ++fg) {
                    sessao_npu_->consumir_ticket(
                        grp_gu.tickets[fg], buf_gate_up, m_tokens, 2u * I, fg * larg_fx_gu,
                        acum_gu, st, /*ao_lado=*/(fg > 0u));
                }
            } else {
                if (gu_fq4_qat) {
                    lancar_gemm_fq4_x_ja_quantizado_g15(
                        L.gate_up, vis_gu_q8, buf_gate_up, m_tokens, 2u * I,
                        0u, 2u * I, 0u, H, 0u, false, st, false);
                } else {
                    lancar_projecao_densa_integral_g15(
                        L.gate_up, buf_norm, buf_gate_up, m_tokens, st, false, false,
                        scr_qat, cap_scr_qat);
                }
            }

            const bool dn_fq4_qat = eh_matriz_fq4_qat_g15(L.down_proj);
            const bool npu_dn = npu_onda && sessao_npu_->tem_ffn_down(uint32_t(c));
            const uint32_t k_npu_dn = npu_dn ? sessao_npu_->reducao_k_ffn_down(uint32_t(c)) : 0u;
            if (dn_fq4_qat) {
                const uint32_t stride_swi_npu = npu_dn ? k_npu_dn : I;
                const auto vis_dn_q8 = lancar_swiglu_quantizar_qat_int8_g15(
                    buf_gate_up, buf_gate_up + I, m_tokens, I, 2u * I,
                    scr_qat, cap_scr_qat, st,
                    npu_dn ? buf_swiglu : nullptr, stride_swi_npu, /*ao_lado=*/false, k_npu_dn);
                if (npu_dn) {
                    const auto tk_dn = sessao_npu_->enfileirar_ffn_down(
                        uint32_t(c), buf_swiglu, stride_swi_npu, m_tokens, st, /*ao_lado=*/false, /*despachar_wddm=*/true);
                    lancar_gemm_fq4_x_ja_quantizado_g15(
                        L.down_proj, vis_dn_q8, buf_sub_out, m_tokens, H,
                        0u, 4096u, k_npu_dn, I - k_npu_dn, 0u, false, st, /*ao_lado=*/true);
                    lancar_gemm_fq4_x_ja_quantizado_g15(
                        L.down_proj, vis_dn_q8, buf_sub_out, m_tokens, H,
                        4096u, H - 4096u, 0u, I, 4096u, false, st, /*ao_lado=*/true);
                    sessao_npu_->consumir_ticket(tk_dn, buf_sub_out, m_tokens, H, 0u, /*acumular=*/true, st);
                } else {
                    lancar_gemm_fq4_x_ja_quantizado_g15(
                        L.down_proj, vis_dn_q8, buf_sub_out, m_tokens, H,
                        0u, H, 0u, I, 0u, false, st, false);
                }
            } else {
                hipLaunchKernelGGL(glimmer15_swiglu_m16, dim3((I + 255u) / 256u, m_tokens), dim3(256u), 0u, st,
                                   buf_gate_up, buf_gate_up + I, buf_swiglu, m_tokens, I, 2u * I);
                checar_lancamento_g15("glimmer15_swiglu_m16");
                if (npu_dn) {
                    const auto tk_dn = sessao_npu_->enfileirar_ffn_down(
                        uint32_t(c), buf_swiglu, I, m_tokens, st, /*ao_lado=*/false, /*despachar_wddm=*/true);
                    const size_t req_scr_parcial = bytes_scratch_qat_int8_g15(m_tokens, I - k_npu_dn);
                    const bool usar_qkv_aliased_dn = (cap_qkv_gate >= req_scr_parcial);
                    lancar_projecao_densa_fatiada_g15(
                        L.down_proj, buf_swiglu, buf_sub_out, m_tokens, I, H,
                        0u, 4096u, k_npu_dn, I - k_npu_dn, 0u, false, st, /*ao_lado=*/true,
                        usar_qkv_aliased_dn ? static_cast<void*>(buf_qkv_gate) : static_cast<void*>(scr_qat),
                        usar_qkv_aliased_dn ? cap_qkv_gate : cap_scr_qat);
                    lancar_projecao_densa_fatiada_g15(
                        L.down_proj, buf_swiglu, buf_sub_out, m_tokens, I, H,
                        4096u, H - 4096u, 0u, I, 4096u, false, st, /*ao_lado=*/usar_qkv_aliased_dn,
                        scr_qat, cap_scr_qat);
                    sessao_npu_->consumir_ticket(tk_dn, buf_sub_out, m_tokens, H, 0u, /*acumular=*/true, st);
                } else {
                    lancar_projecao_densa_integral_g15(
                        L.down_proj, buf_swiglu, buf_sub_out, m_tokens, st, false, false,
                        scr_qat, cap_scr_qat);
                }
            }

            // Fusão 0 ULP: post_feedforward_layernorm (eps = 1e-8) + residual + tap DFlash2 + próxima input_layernorm QAT INT8
            const bool fundir_prox_qkv =
                ((c + 1) < dimensoes_glimmer15::CAMADAS) &&
                eh_matriz_fq4_qat_g15(pesos_.camadas[size_t(c + 1)].qkv_gate);
            if (fundir_prox_qkv) {
                const auto& L_prox = pesos_.camadas[size_t(c + 1)];
                const bool ultima_so_kv_prox = !precisa_residual_final && ((c + 2) == dimensoes_glimmer15::CAMADAS);
                const bool npu_qkv_prox =
                    !ultima_so_kv_prox && npu_onda && sessao_npu_->tem_lookahead_qkv(uint32_t(c + 1));
                vis_qkv_q8 = lancar_post_norm_residual_rmsnorm_qat_int8_g15(
                    buf_sub_out, L.post_feedforward_layernorm, buf_residual,
                    L_prox.input_layernorm, m_tokens,
                    dimensoes_glimmer15::POST_NORM_EPS, dimensoes_glimmer15::RMS_NORM_EPS,
                    scr_qat, cap_scr_qat, st,
                    npu_qkv_prox ? buf_norm : nullptr, H,
                    taps_destino, int32_t(desc.indice_tap_df2), desl_tap, max_tap);
                qkv_ja_preparado = true;
            } else {
                hipLaunchKernelGGL(glimmer15_post_norm_residual_m16, dim3(m_tokens), dim3(256u), 0u, st,
                                   buf_sub_out, L.post_feedforward_layernorm, buf_residual, m_tokens,
                                   dimensoes_glimmer15::POST_NORM_EPS,
                                   taps_destino, int32_t(desc.indice_tap_df2), desl_tap, max_tap);
                checar_lancamento_g15("glimmer15_post_norm_residual_m16(ffn)");
            }
        }
    }

    /** Avalia a cabeça `lm_head` (`T=0` via triagem 2-bit / WMMA `δ = 0`; `T>0` / `logprobs` via WMMA fundido em `M>=2` ou SIMT em `M=1`). */
    void amostrar_posicoes_finais_(
        EstadoVagaGlimmer15HIP& vaga,
        const uint16_t* h_pos_norm,
        uint32_t n_pos,
        uint32_t pos_abs_primeira,
        int32_t* escolhidos_host_out,
        bool validar_npu_apos_sync = false
    ) {
        using namespace megakernel::glimmer15;
        if (n_pos == 0u || n_pos > M_VERIFY_LOTE_MAX) {
            throw std::invalid_argument("ExecutorGlimmer15HIP::amostrar_posicoes_finais_: invalid n_pos");
        }
        hipStream_t st = vaga.stream_exec;
        vaga.ultimo_campo_logprobs.clear();

        const bool estocastico = vaga.amostragem.ativa();
        const uint32_t k_lp = vaga.amostragem.logprobs;
        const bool precisa_logits = estocastico || (k_lp > 0u);
        const bool usar_wmma_cabeca =
            (n_pos >= 2u) || (pesos_.lm_head_bf16 == nullptr && eh_matriz_fq4_qat_g15(pesos_.lm_head));

        if (!estocastico) {
            if (usar_wmma_cabeca) {
                // Em verify (M >= 2) e em QAT FractionalQ4G256 (M >= 1, paridade exata 0 ULP em ~3,8-4,1 ms vs ~24,5 ms da triagem Cauchy-Schwarz!),
                // materializa d_logits_f32_ no mesmo passe WMMA quando logprobs está ativo!
                lancar_cabeca_argmax_wmma_m16_g15(
                    pesos_.lm_head_bf16, pesos_.lm_head, h_pos_norm, n_pos,
                    d_parc_val_, d_parc_id_, d_argmax_out_, st,
                    precisa_logits ? d_logits_f32_ : nullptr,
                    d_scratch_qat_m16_, bytes_scratch_qat_m16_);
                checar_lancamento_g15("lancar_cabeca_argmax_wmma_m16_g15");
            } else {
                // Triagem determinística de 2 bits + Cauchy-Schwarz (fator_cota = 1.0f -> 100% δ = 0!) + refino exato para M = 1
                hipLaunchKernelGGL(glimmer15_preparar_x_triagem_m16, dim3(n_pos), dim3(256u), 0u, st,
                                   h_pos_norm, d_mapa_cabeca_, d_x_exatas_, d_x_rem_, d_norma_rem_, n_pos);
                checar_lancamento_g15("glimmer15_preparar_x_triagem_m16");
                hipLaunchKernelGGL(glimmer15_cabeca_triagem_2b_m16, dim3(BLOCOS_TRIAGEM_CABECA, 1u), dim3(256u), 0u, st,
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
                                       h_pos_norm, d_logits_f32_, 1u);
                    checar_lancamento_g15("glimmer15_cabeca_logits_softcap_f32_m16(lp_m1)");
                }
            }
        } else {
            // Amostragem estocástica (T > 0, Gumbel-Max, top_p, top_k) sobre logits pós-softcap 20.0:
            // em M >= 2 e em QAT FractionalQ4G256 (M >= 1, 0 ULP) usa o passe único WMMA sem reler lm_head em SIMT!
            if (usar_wmma_cabeca) {
                lancar_cabeca_argmax_wmma_m16_g15(
                    pesos_.lm_head_bf16, pesos_.lm_head, h_pos_norm, n_pos,
                    d_parc_val_, d_parc_id_, d_argmax_out_, st, d_logits_f32_,
                    d_scratch_qat_m16_, bytes_scratch_qat_m16_);
                checar_lancamento_g15("lancar_cabeca_argmax_wmma_m16_g15(stoch)");
            } else {
                hipLaunchKernelGGL(glimmer15_cabeca_logits_softcap_f32_m16,
                                   dim3((G15_VOCAB + 7u) / 8u, 1u), dim3(256u), 0u, st,
                                   pesos_.lm_head_bf16, pesos_.lm_head, h_pos_norm, d_logits_f32_, 1u);
                checar_lancamento_g15("glimmer15_cabeca_logits_softcap_f32_m16(stoch_m1)");
            }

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
        sincronizar_amostragem_stream_(st, /*modo_baixa_latencia=*/!validar_npu_apos_sync);
        if (validar_npu_apos_sync && sessao_npu_) {
            sessao_npu_->verificar_saude_pos_onda();
        }

        for (uint32_t i = 0u; i < n_pos; ++i) {
            if (escolhidos_host_out[i] < 0 || escolhidos_host_out[i] >= dimensoes_glimmer15::VOCABULARIO) {
                throw std::runtime_error("ExecutorGlimmer15HIP: non-finite logits or out-of-range sampled token");
            }
        }

        if (k_lp > 0u) {
            const uint32_t k_ef = std::min<uint32_t>(k_lp, megakernel::amostragem::LOGPROBS_MAXIMO);
            const float* base_lp = d_logits_f32_ + uint64_t(n_pos - 1u) * G15_VOCAB;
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

    /**
     * Executa uma onda `m_onda` (`<= 2048`), poda com `δ = 0` a captura/projeção de taps `DFlash2` exclusivamente aos
     * últimos `min(n_tokens, 2048)` tokens do bloco de prefill e, se `amostrar_ultimo == true`, devolve o último token.
     */
    int32_t executar_onda_interna_(
        EstadoVagaGlimmer15HIP& vaga,
        PoolPaginasKVGlobalG15HIP& pool,
        const int32_t* ids_host,
        uint32_t m_onda,
        const int32_t* vis_idx_host,
        bool amostrar_ultimo,
        bool usar_npu,
        bool capturar_taps_onda = true,
        uint16_t* taps_destino_explicito = nullptr,
        uint32_t desl_tap_onda = 0u,
        uint32_t qtd_taps_onda = 0u,
        bool sincronizar_onda = true,
        bool exigir_verificacao_npu = false
    ) {
        using namespace megakernel::glimmer15;
        hipStream_t st = vaga.stream_exec;
        const uint32_t pos_ini = vaga.posicao_atual;
        aguardar_arena_se_outra_stream_(st);

        const uint32_t slot_pin = (cursor_onda_pin_++) & (ANEL_ONDAS_PIN - 1u);
        if (ev_onda_pin_ativo_[slot_pin] && ev_onda_pin_[slot_pin] != nullptr) {
            exigir_hip_g15(hipEventSynchronize(ev_onda_pin_[slot_pin]), "sync pinned H2D ring slot");
            ev_onda_pin_ativo_[slot_pin] = false;
        }
        int32_t* const dst_ids_pin = h_ids_onda_pin_ + size_t(slot_pin) * size_t(cap_arena_m_);
        std::memcpy(dst_ids_pin, ids_host, size_t(m_onda) * sizeof(int32_t));
        exigir_hip_g15(hipMemcpyAsync(d_ids_in_, dst_ids_pin, size_t(m_onda) * sizeof(int32_t),
                                      hipMemcpyHostToDevice, st),
                       "H2D ids_in");
        const bool tem_vis = (vis_idx_host != nullptr && vaga.buf_visao_emb != nullptr);
        if (tem_vis) {
            int32_t* const dst_vis_pin = h_vis_onda_pin_ + size_t(slot_pin) * size_t(cap_arena_m_);
            std::memcpy(dst_vis_pin, vis_idx_host, size_t(m_onda) * sizeof(int32_t));
            exigir_hip_g15(hipMemcpyAsync(d_vis_idx_, dst_vis_pin, size_t(m_onda) * sizeof(int32_t),
                                          hipMemcpyHostToDevice, st),
                           "H2D vis_idx");
        }
        if (ev_onda_pin_[slot_pin] != nullptr) {
            exigir_hip_g15(hipEventRecord(ev_onda_pin_[slot_pin], st), "record pinned H2D ring slot");
            ev_onda_pin_ativo_[slot_pin] = true;
        }

        const uint32_t limiar_m_npu = limiar_m_npu_();
        const bool npu_onda = usar_npu && (sessao_npu_ != nullptr) && sessao_npu_->ativa() && (m_tokens_elegivel_npu_(m_onda, limiar_m_npu));
        const bool validar_npu = npu_onda || exigir_verificacao_npu;
        const uint32_t n_taps_ef = capturar_taps_onda
            ? ((qtd_taps_onda > 0u) ? qtd_taps_onda : (m_onda - std::min(desl_tap_onda, m_onda)))
            : 0u;
        uint16_t* dst_taps = (n_taps_ef > 0u) ? taps_destino_explicito : nullptr;
        if (dst_taps == nullptr && dflash2_ != nullptr && n_taps_ef > 0u) {
            dst_taps = (n_taps_ef <= M_VERIFY_LOTE_MAX) ? d_taps_passo_ : d_taps_prefill_;
        }
        executar_tronco_52_camadas_(vaga, pool, m_onda, pos_ini, tem_vis, npu_onda,
                                    dst_taps, (dst_taps != nullptr) ? desl_tap_onda : 0u,
                                    (dst_taps != nullptr) ? n_taps_ef : 0u, /*precisa_residual_final=*/amostrar_ultimo);
        vaga.posicao_atual += m_onda;
        vaga.max_posicao_escrita_swa = std::max(vaga.max_posicao_escrita_swa, vaga.posicao_atual);

        if (dst_taps != nullptr && dflash2_ != nullptr && n_taps_ef > 0u) {
            injetar_taps_dflash2_gpu_(vaga, dst_taps, pos_ini + desl_tap_onda, n_taps_ef);
        }

        if (!amostrar_ultimo) {
            if (sincronizar_onda) {
                exigir_hip_g15(hipStreamSynchronize(st), "sync prefill wave");
                if (validar_npu && sessao_npu_) sessao_npu_->verificar_saude_pos_onda();
            } else {
                if (validar_npu && sessao_npu_) sessao_npu_->relancar_se_falhou();
                megakernel::glimmer15::npu_e3::enviar_fluxo_sem_espera_g15(st);
            }
            registrar_uso_arena_(st);
            return -1;
        }

        constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);
        const bool usar_arena_m16 =
            (m_onda <= M_VERIFY_LOTE_MAX) && (d_residual_m16_ != nullptr);
        const uint16_t* buf_res_onda = usar_arena_m16 ? d_residual_m16_ : d_residual_;
        uint16_t* buf_norm_onda = usar_arena_m16 ? d_norm_m16_ : d_norm_;
        const uint16_t* ult_res = buf_res_onda + uint64_t(m_onda - 1u) * H;
        hipLaunchKernelGGL(glimmer15_rmsnorm_final_m16, dim3(1u), dim3(256u), 0u, st,
                           ult_res, pesos_.norm_final, buf_norm_onda, 1u, H, dimensoes_glimmer15::RMS_NORM_EPS);
        checar_lancamento_g15("glimmer15_rmsnorm_final_m16(onda)");
        int32_t escolhido = -1;
        amostrar_posicoes_finais_(vaga, buf_norm_onda, 1u, pos_ini + m_onda - 1u, &escolhido, validar_npu);
        registrar_uso_arena_(st);
        return escolhido;
    }

    /** Executa `verify` paralelo sobre `largura_t` (`2..16`) tokens e preenche `escolhidos_out[0..largura_t-1]`. */
    void executar_verify_bloco_m16_(
        EstadoVagaGlimmer15HIP& vaga,
        PoolPaginasKVGlobalG15HIP& pool,
        const int32_t* bloco_ids_host,
        uint32_t largura_t,
        int32_t* escolhidos_out,
        bool ids_ja_em_d_ids_in = false
    ) {
        using namespace megakernel::glimmer15;
        hipStream_t st = vaga.stream_exec;
        const uint32_t pos_ini = vaga.posicao_atual;
        constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);

        if (!ids_ja_em_d_ids_in) {
            exigir_hip_g15(hipMemcpyAsync(d_ids_in_, bloco_ids_host, size_t(largura_t) * sizeof(int32_t),
                                          hipMemcpyHostToDevice, st),
                           "H2D verify block");
        }
        executar_tronco_52_camadas_(vaga, pool, largura_t, pos_ini, false, false,
                                    (dflash2_ != nullptr) ? d_taps_passo_ : nullptr, 0u,
                                    (dflash2_ != nullptr) ? largura_t : 0u);
        vaga.posicao_atual += largura_t;
        vaga.max_posicao_escrita_swa = std::max(vaga.max_posicao_escrita_swa, vaga.posicao_atual);

        const bool usar_arena_m16 =
            (largura_t <= M_VERIFY_LOTE_MAX) && (d_residual_m16_ != nullptr);
        const uint16_t* buf_res_ver = usar_arena_m16 ? d_residual_m16_ : d_residual_;
        uint16_t* buf_norm_ver = usar_arena_m16 ? d_norm_m16_ : d_norm_;
        hipLaunchKernelGGL(glimmer15_rmsnorm_final_m16, dim3(largura_t), dim3(256u), 0u, st,
                           buf_res_ver, pesos_.norm_final, buf_norm_ver, largura_t, H, dimensoes_glimmer15::RMS_NORM_EPS);
        checar_lancamento_g15("glimmer15_rmsnorm_final_m16(verify)");
        amostrar_posicoes_finais_(vaga, buf_norm_ver, largura_t, pos_ini, escolhidos_out);
    }

    static constexpr bool m_tokens_elegivel_npu_(uint32_t m_onda, uint32_t limiar_m_npu) noexcept {
        return m_onda >= limiar_m_npu;
    }

    /**
     * Injeta os `5` taps `[n_acc, 33280]` dos tokens comprometidos no anel circular SWA-2048 do `DFlash2 T = 16`.
     *
     * @param vaga estado da vaga destino
     * @param taps_dev buffer device `[n_acc, 33280]` BF16
     * @param pos_ini posição absoluta do primeiro token em `taps_dev`
     * @param n_acc quantidade de tokens a gravar nos `5` anéis
     * @param stream_override stream HIP opcional (`nullptr` usa `vaga.stream_exec`)
     * @return void
     * @throws std::runtime_error em falha HIP
     * @llmdoc Usa a sub-arena `Segment 0` quando `n_acc <= 64` e os buffers aliased de `2048` linhas quando `n_acc > 64`.
     */
    void injetar_taps_dflash2_gpu_(
        EstadoVagaGlimmer15HIP& vaga,
        const uint16_t* taps_dev,
        uint32_t pos_ini,
        uint32_t n_acc,
        hipStream_t stream_override = nullptr
    ) {
        if (dflash2_ == nullptr || n_acc == 0u) return;
        using namespace megakernel::glimmer15;
        hipStream_t st = (stream_override != nullptr) ? stream_override : vaga.stream_exec;
        const auto& P = dflash2_->pesos;
        constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);

        const bool usar_m16_taps =
            (n_acc <= M_VERIFY_LOTE_MAX) &&
            (d_df2_ctx_h_m16_ != nullptr) && (d_df2_k_tmp_m16_ != nullptr);
        uint16_t* const buf_ctx_h = usar_m16_taps ? d_df2_ctx_h_m16_ : d_df2_ctx_h_;
        uint16_t* const buf_k_tmp = usar_m16_taps ? d_df2_k_tmp_m16_ : d_df2_k_tmp_;
        uint8_t* const scr_qkv =
            (usar_m16_taps && d_scratch_qat_m16_ != nullptr) ? d_scratch_qat_m16_ : d_scratch_qat_int8_;
        const size_t cap_scr_qkv =
            (usar_m16_taps && d_scratch_qat_m16_ != nullptr) ? bytes_scratch_qat_m16_ : bytes_scratch_qat_;

        lancar_projecao_densa_integral_g15(
            P.fc, taps_dev, buf_ctx_h, n_acc, st, false, false, d_scratch_qat_int8_, bytes_scratch_qat_);
        hipLaunchKernelGGL(glimmer15_rmsnorm_final_m16, dim3(n_acc), dim3(256u), 0u, st,
                           buf_ctx_h, P.hidden_norm, buf_ctx_h, n_acc, H, dimensoes_glimmer15::DF2_RMS_EPS);
        checar_lancamento_g15("glimmer15_rmsnorm_final_m16(df2_ctx)");

        const size_t passo_kv_camada = usar_m16_taps
            ? (size_t(M_VERIFY_LOTE_MAX) * 2048u)
            : (size_t(dimensoes_glimmer15::JANELA_SWA) * 2048u);
        bool todas_sem_scratch_q8 = true;
        for (int c = 0; c < dimensoes_glimmer15::DF2_CAMADAS; ++c) {
            if (eh_matriz_fq4_qat_g15(P.camadas[c].qkv_proj)) {
                todas_sem_scratch_q8 = false;
                break;
            }
        }
        if (todas_sem_scratch_q8) {
            for (int c = 0; c < dimensoes_glimmer15::DF2_CAMADAS; ++c) {
                uint16_t* kv_c = buf_k_tmp + size_t(c) * passo_kv_camada;
                lancar_projecao_densa_fatiada_g15(
                    P.camadas[c].qkv_proj, buf_ctx_h, kv_c, n_acc, H, 2048u,
                    4096u, 2048u, 0u, H, 0u, false, st, /*ao_lado=*/(c > 0), nullptr, 0u);
            }
            for (int c = 0; c < dimensoes_glimmer15::DF2_CAMADAS; ++c) {
                uint16_t* kv_c = buf_k_tmp + size_t(c) * passo_kv_camada;
                lancar_kernel_denso_hip_g15(
                    df2_g15_gravar_kv_contexto_anel, dim3(8u, n_acc), dim3(64u), st, /*ao_lado=*/(c > 0),
                    static_cast<const uint16_t*>(kv_c), static_cast<const uint16_t*>(kv_c + 1024u),
                    P.camadas[c].k_norm,
                    vaga.df2_k_anel[size_t(c)], vaga.df2_v_anel[size_t(c)],
                    pos_ini, n_acc, 2048u, 2048u);
            }
        } else {
            for (int c = 0; c < dimensoes_glimmer15::DF2_CAMADAS; ++c) {
                const auto& L = P.camadas[c];
                lancar_projecao_densa_fatiada_g15(
                    L.qkv_proj, buf_ctx_h, buf_k_tmp, n_acc, H, 2048u,
                    4096u, 2048u, 0u, H, 0u, false, st, false, scr_qkv, cap_scr_qkv);
                hipLaunchKernelGGL(df2_g15_gravar_kv_contexto_anel, dim3(8u, n_acc), dim3(64u), 0u, st,
                                   buf_k_tmp, buf_k_tmp + 1024u, L.k_norm,
                                   vaga.df2_k_anel[size_t(c)], vaga.df2_v_anel[size_t(c)],
                                   pos_ini, n_acc, 2048u, 2048u);
                checar_lancamento_g15("df2_g15_gravar_kv_contexto_anel");
            }
        }
        vaga.histerese_df2.registrar_injecao_ctx(static_cast<int32_t>(pos_ini), static_cast<int32_t>(n_acc));
    }

    /**
     * Injeta nos `5` anéis `SWA-2048` do `DFlash2` os taps capturados num prefill curto coalescido (`bloco_lote`,
     * `2 <= K <= 4`, `M_total <= 2048`): quando todas as vagas conservam suas fatias completas (`desl_b == 0`), executa
     * `P.fc` + `hidden_norm` + `5 × qkv_proj[4096..6144)` + `df2_g15_gravar_kv_contexto_anel_lote` em uma única passada
     * sobre `M_total`; caso alguma vaga com `base > 2048` pode parte inicial da sua fatia, injeta cada fatia podada
     * na stream líder com `0 ULP`.
     *
     * @param st stream líder do lote
     * @param vagas ponteiros para as `K` vagas do lote
     * @param taps_dev buffer `[M_total, 33280]` BF16 capturado pelo tronco de `52` camadas
     * @param m_offset offsets `[0 .. K]` das vagas em `taps_dev`
     * @param pos_base posições absolutas iniciais de cada vaga
     * @param comprimentos comprimentos `n_b` de cada vaga
     * @param pisos_taps_absolutos pisos absolutos de sobrevivência SWA dos taps por vaga
     * @return void
     * @throws std::runtime_error em falha HIP
     * @llmdoc Evita `3×` releituras de `P.fc` (`106 MiB`) e das `5` fatias `qkv_proj` (`97,5 MiB`) no caso comum `base <= 2048`.
     */
    void injetar_taps_dflash2_prefill_lote_gpu_(
        hipStream_t st,
        std::span<EstadoVagaGlimmer15HIP*> vagas,
        const uint16_t* taps_dev,
        const uint32_t* m_offset,
        const uint32_t* pos_base,
        std::span<const uint32_t> comprimentos,
        std::span<const uint32_t> pisos_taps_absolutos
    ) {
        if (dflash2_ == nullptr || taps_dev == nullptr) return;
        using namespace megakernel::glimmer15;
        const size_t K = vagas.size();
        constexpr uint32_t JANELA = uint32_t(dimensoes_glimmer15::JANELA_SWA);
        constexpr uint32_t CTX_DF2 = uint32_t(dimensoes_glimmer15::DF2_DIM_CONTEXTO);

        std::array<uint32_t, MAX_VAGAS_LOTE> desl_vaga{};
        std::array<uint32_t, MAX_VAGAS_LOTE> qtd_vaga{};
        bool contiguo_sem_poda = true;
        for (size_t b = 0u; b < K; ++b) {
            const uint32_t pos_ini_b = pos_base[b];
            const uint32_t n_b = comprimentos[b];
            const uint32_t pos_fim_b = pos_ini_b + n_b;
            const uint32_t piso_bloco = (pos_fim_b > JANELA) ? (pos_fim_b - JANELA) : 0u;
            const uint32_t piso_ef = std::max(piso_bloco, pisos_taps_absolutos[b]);
            if (pos_fim_b > piso_ef) {
                desl_vaga[b] = (piso_ef > pos_ini_b) ? (piso_ef - pos_ini_b) : 0u;
                qtd_vaga[b] = n_b - desl_vaga[b];
            }
            if (desl_vaga[b] != 0u || qtd_vaga[b] != n_b) {
                contiguo_sem_poda = false;
            }
        }

        if (!contiguo_sem_poda) {
            for (size_t b = 0u; b < K; ++b) {
                if (qtd_vaga[b] > 0u) {
                    const uint16_t* fatia_b = taps_dev + uint64_t(m_offset[b] + desl_vaga[b]) * CTX_DF2;
                    injetar_taps_dflash2_gpu_(*vagas[b], fatia_b, pos_base[b] + desl_vaga[b], qtd_vaga[b], st);
                }
            }
            return;
        }

        const uint32_t m_total = m_offset[K];
        if (m_total == 0u) return;

        MapaInjecaoTapsLoteDFlash2G15 mapa_taps{};
        mapa_taps.n_vagas_taps = static_cast<uint32_t>(K);
        for (size_t b = 0u; b < K; ++b) {
            mapa_taps.acc_offset[b] = m_offset[b];
            mapa_taps.src_offset[b] = m_offset[b];
            mapa_taps.pos_ini[b] = pos_base[b];
            vagas[b]->histerese_df2.registrar_injecao_ctx(
                static_cast<int32_t>(pos_base[b]), static_cast<int32_t>(comprimentos[b]));
        }
        mapa_taps.acc_offset[K] = m_total;

        const auto& P = dflash2_->pesos;
        constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);
        const bool usar_m16_taps =
            (m_total <= M_VERIFY_LOTE_MAX) &&
            (d_df2_ctx_h_m16_ != nullptr) && (d_df2_k_tmp_m16_ != nullptr);
        uint16_t* const buf_ctx_h = usar_m16_taps ? d_df2_ctx_h_m16_ : d_df2_ctx_h_;
        uint16_t* const buf_k_tmp = usar_m16_taps ? d_df2_k_tmp_m16_ : d_df2_k_tmp_;
        uint8_t* const scr_qkv =
            (usar_m16_taps && d_scratch_qat_m16_ != nullptr) ? d_scratch_qat_m16_ : d_scratch_qat_int8_;
        const size_t cap_scr_qkv =
            (usar_m16_taps && d_scratch_qat_m16_ != nullptr) ? bytes_scratch_qat_m16_ : bytes_scratch_qat_;

        lancar_projecao_densa_integral_g15(
            P.fc, taps_dev, buf_ctx_h, m_total, st, false, false, d_scratch_qat_int8_, bytes_scratch_qat_);
        hipLaunchKernelGGL(glimmer15_rmsnorm_final_m16, dim3(m_total), dim3(256u), 0u, st,
                           buf_ctx_h, P.hidden_norm, buf_ctx_h, m_total, H, dimensoes_glimmer15::DF2_RMS_EPS);
        checar_lancamento_g15("glimmer15_rmsnorm_final_m16(df2_ctx_prefill_lote)");

        const size_t passo_kv_camada = usar_m16_taps
            ? (size_t(M_VERIFY_LOTE_MAX) * 2048u)
            : (size_t(dimensoes_glimmer15::JANELA_SWA) * 2048u);
        bool todas_sem_scratch_q8 = true;
        for (int c = 0; c < dimensoes_glimmer15::DF2_CAMADAS; ++c) {
            if (eh_matriz_fq4_qat_g15(P.camadas[c].qkv_proj)) {
                todas_sem_scratch_q8 = false;
                break;
            }
        }
        if (todas_sem_scratch_q8) {
            for (int c = 0; c < dimensoes_glimmer15::DF2_CAMADAS; ++c) {
                uint16_t* kv_c = buf_k_tmp + size_t(c) * passo_kv_camada;
                lancar_projecao_densa_fatiada_g15(
                    P.camadas[c].qkv_proj, buf_ctx_h, kv_c, m_total, H, 2048u,
                    4096u, 2048u, 0u, H, 0u, false, st, /*ao_lado=*/(c > 0), nullptr, 0u);
            }
            for (int c = 0; c < dimensoes_glimmer15::DF2_CAMADAS; ++c) {
                AneisCamadaLoteDFlash2G15 aneis_c{};
                for (size_t k = 0u; k < K; ++k) {
                    aneis_c.k_anel[k] = vagas[k]->df2_k_anel[size_t(c)];
                    aneis_c.v_anel[k] = vagas[k]->df2_v_anel[size_t(c)];
                }
                uint16_t* kv_c = buf_k_tmp + size_t(c) * passo_kv_camada;
                lancar_kernel_denso_hip_g15(
                    df2_g15_gravar_kv_contexto_anel_lote, dim3(8u, m_total), dim3(64u), st, /*ao_lado=*/(c > 0),
                    static_cast<const uint16_t*>(kv_c), static_cast<const uint16_t*>(kv_c + 1024u),
                    P.camadas[c].k_norm, aneis_c, mapa_taps, 2048u, 2048u);
            }
        } else {
            for (int c = 0; c < dimensoes_glimmer15::DF2_CAMADAS; ++c) {
                const auto& L = P.camadas[c];
                AneisCamadaLoteDFlash2G15 aneis_c{};
                for (size_t k = 0u; k < K; ++k) {
                    aneis_c.k_anel[k] = vagas[k]->df2_k_anel[size_t(c)];
                    aneis_c.v_anel[k] = vagas[k]->df2_v_anel[size_t(c)];
                }
                lancar_projecao_densa_fatiada_g15(
                    L.qkv_proj, buf_ctx_h, buf_k_tmp, m_total, H, 2048u,
                    4096u, 2048u, 0u, H, 0u, false, st, false, scr_qkv, cap_scr_qkv);
                hipLaunchKernelGGL(df2_g15_gravar_kv_contexto_anel_lote, dim3(8u, m_total), dim3(64u), 0u, st,
                                   buf_k_tmp, buf_k_tmp + 1024u, L.k_norm, aneis_c, mapa_taps, 2048u, 2048u);
                checar_lancamento_g15("df2_g15_gravar_kv_contexto_anel_lote(prefill_lote)");
            }
        }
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
        constexpr uint32_t PASSO_QKV_DF2 = 6144u;

        const bool usar_arena_m16 =
            (largura_t <= uint32_t(dimensoes_glimmer15::DF2_BLOCO_T)) && (d_residual_m16_ != nullptr);
        uint16_t* const buf_residual = usar_arena_m16 ? d_residual_m16_ : d_residual_;
        uint16_t* const buf_norm     = usar_arena_m16 ? d_norm_m16_     : d_norm_;
        uint16_t* const buf_qkv_gate = usar_arena_m16 ? d_qkv_gate_m16_ : d_qkv_gate_;
        uint16_t* const buf_attn_out = usar_arena_m16 ? d_attn_out_m16_ : d_attn_out_;
        uint16_t* const buf_sub_out  = usar_arena_m16 ? d_sub_out_m16_  : d_sub_out_;
        uint16_t* const buf_gate_up  = usar_arena_m16 ? d_gate_up_m16_  : d_gate_up_;
        uint16_t* const buf_swiglu   = usar_arena_m16 ? d_swiglu_m16_   : d_swiglu_;

        hipLaunchKernelGGL(preencher_bloco_ids_mascara_df2_g15, dim3(1u), dim3(32u), 0u, st,
                           d_ids_in_, ancora_id, largura_t);
        checar_lancamento_g15("preencher_bloco_ids_mascara_df2_g15");
        lancar_embedding_norm_mat_g15(
            pesos_.embed_tokens_bf16, pesos_.embed_tokens, d_ids_in_, buf_residual, largura_t,
            /*aplicar_embed_norm=*/false, st);
        checar_lancamento_g15("lancar_embedding_norm_mat_g15(df2_mascara)");

        const uint32_t ctx_base = static_cast<uint32_t>(vaga.histerese_df2.pos_ctx_base());
        const uint32_t ctx_val = static_cast<uint32_t>(vaga.histerese_df2.pos_ctx_valido());
        uint8_t* const scr_df2 = (d_scratch_qat_m16_ != nullptr) ? d_scratch_qat_m16_ : d_scratch_qat_int8_;
        const size_t cap_scr_df2 = (d_scratch_qat_m16_ != nullptr) ? bytes_scratch_qat_m16_ : bytes_scratch_qat_;

        hipLaunchKernelGGL(glimmer15_rmsnorm_final_m16, dim3(largura_t), dim3(256u), 0u, st,
                           buf_residual, P.camadas[0].input_layernorm, buf_norm, largura_t, H,
                           dimensoes_glimmer15::DF2_RMS_EPS);
        checar_lancamento_g15("df2_g15_input_layernorm_0");

        for (int c = 0; c < dimensoes_glimmer15::DF2_CAMADAS; ++c) {
            const auto& L = P.camadas[c];
            lancar_projecao_densa_integral_g15(
                L.attn_conv_proj, buf_norm, d_df2_conv_, largura_t, st, false, false,
                scr_df2, cap_scr_df2);
            hipLaunchKernelGGL(df2_g15_conv_agrupada_2taps, dim3((H + 255u) / 256u, largura_t), dim3(256u), 0u, st,
                               buf_norm, L.attn_conv_base, d_df2_conv_, buf_sub_out, buf_residual, largura_t, 0u, false);
            checar_lancamento_g15("df2_g15_conv_agrupada_2taps(attn_0)");

            lancar_projecao_densa_integral_g15(
                L.qkv_proj, buf_sub_out, buf_qkv_gate, largura_t, st, false, false,
                scr_df2, cap_scr_df2);
            uint16_t* q_blk = buf_qkv_gate;
            uint16_t* k_blk = buf_qkv_gate + 4096u;
            uint16_t* v_blk = buf_qkv_gate + 5120u;
            hipLaunchKernelGGL(df2_g15_norm_rope_bloco, dim3(40u, largura_t), dim3(64u), 0u, st,
                               q_blk, k_blk, L.q_norm, L.k_norm, pos_bloco, largura_t, PASSO_QKV_DF2, PASSO_QKV_DF2);
            checar_lancamento_g15("df2_g15_norm_rope_bloco");
            lancar_df2_atencao_swa_bloco_t16_g15(
                q_blk, k_blk, v_blk,
                vaga.df2_k_anel[size_t(c)], vaga.df2_v_anel[size_t(c)],
                buf_attn_out, ctx_base, ctx_val, pos_bloco, largura_t,
                PASSO_QKV_DF2, PASSO_QKV_DF2, PASSO_QKV_DF2, st);
            checar_lancamento_g15("lancar_df2_atencao_swa_bloco_t16_g15");
            lancar_projecao_densa_integral_g15(
                L.o_proj, buf_attn_out, buf_sub_out, largura_t, st, false, false,
                scr_df2, cap_scr_df2);
            hipLaunchKernelGGL(df2_g15_conv_pos_rmsnorm_t16, dim3(largura_t), dim3(256u), 0u, st,
                               buf_sub_out, L.attn_conv_base, d_df2_conv_, buf_residual,
                               L.post_attn_layernorm, buf_norm, largura_t,
                               dimensoes_glimmer15::DF2_RMS_EPS, /*apenas_propostas=*/false);
            checar_lancamento_g15("df2_g15_conv_pos_rmsnorm_t16(attn)");

            // MLP + conv dinâmica
            lancar_projecao_densa_integral_g15(
                L.mlp_conv_proj, buf_norm, d_df2_conv_, largura_t, st, false, false,
                scr_df2, cap_scr_df2);
            hipLaunchKernelGGL(df2_g15_conv_agrupada_2taps, dim3((H + 255u) / 256u, largura_t), dim3(256u), 0u, st,
                               buf_norm, L.mlp_conv_base, d_df2_conv_, buf_sub_out, buf_residual, largura_t, 0u, false);
            checar_lancamento_g15("df2_g15_conv_agrupada_2taps(mlp_0)");

            lancar_projecao_densa_integral_g15(
                L.gate_up_proj, buf_sub_out, buf_gate_up, largura_t, st, false, false,
                scr_df2, cap_scr_df2);
            hipLaunchKernelGGL(glimmer15_swiglu_m16, dim3((I + 255u) / 256u, largura_t), dim3(256u), 0u, st,
                               buf_gate_up, buf_gate_up + I, buf_swiglu, largura_t, I, 2u * I);
            checar_lancamento_g15("df2_g15_swiglu");
            lancar_projecao_densa_integral_g15(
                L.down_proj, buf_swiglu, buf_sub_out, largura_t, st, false, false,
                scr_df2, cap_scr_df2);

            const bool ultima_camada_df2 = ((c + 1) == dimensoes_glimmer15::DF2_CAMADAS);
            const uint16_t* peso_prox_norm = ultima_camada_df2
                ? P.norm_final
                : P.camadas[c + 1].input_layernorm;
            hipLaunchKernelGGL(df2_g15_conv_pos_rmsnorm_t16, dim3(largura_t), dim3(256u), 0u, st,
                               buf_sub_out, L.mlp_conv_base, d_df2_conv_, buf_residual,
                               peso_prox_norm, buf_norm, largura_t,
                               dimensoes_glimmer15::DF2_RMS_EPS, /*apenas_propostas=*/ultima_camada_df2);
            checar_lancamento_g15("df2_g15_conv_pos_rmsnorm_t16(mlp)");
        }

        const uint32_t gamma = largura_t - 1u;
        // buf_norm[0 .. gamma-1] já contém norm_final(buf_residual[1 .. largura_t-1]) fundida no epílogo da camada 4!
        lancar_projecao_densa_integral_g15(
            P.seletor_h_proj, buf_norm, d_df2_sel_h_, gamma, st, false, false,
            scr_df2, cap_scr_df2);

        if (pesos_.lm_head_bf16 == nullptr && eh_matriz_fq4_qat_g15(pesos_.lm_head)) {
            // Extração WMMA QAT FractionalQ4G256 Top-16 z_raw 100% exata (~4,1 ms vs 18,81 ms da triagem 2-bit + maior tau!)
            lancar_seletor_caminhada_wmma_fq4_t16_g15(
                d_scratch_top16_df2_, pesos_.lm_head, buf_norm, d_df2_sel_h_,
                P.pred_codebook, P.succ_codebook, ancora_id, gamma, d_ids_in_, st);
            checar_lancamento_g15("lancar_seletor_caminhada_wmma_fq4_t16_g15");
        } else {
            // Fallback de triagem 2-bit para checkpoints não-QAT (ex.: BF16/MXFP4)
            hipLaunchKernelGGL(glimmer15_preparar_x_triagem_m16, dim3(gamma), dim3(256u), 0u, st,
                               buf_norm, d_mapa_cabeca_, d_x_exatas_, d_x_rem_, d_norma_rem_, gamma);
            checar_lancamento_g15("df2_g15_preparar_x_triagem");
            hipLaunchKernelGGL(glimmer15_cabeca_triagem_2b_m16, dim3(BLOCOS_TRIAGEM_CABECA, 1u), dim3(256u), 0u, st,
                               d_plano_2b_, d_exatas_i8_, d_meta_cabeca_, d_x_exatas_, d_x_rem_, d_norma_rem_,
                               d_cotas_2b_, d_melhor_est_val_, d_melhor_est_id_, gamma, /*fator_cota=*/0.0f);
            checar_lancamento_g15("df2_g15_cabeca_triagem_2b");
            lancar_seletor_caminhada_t16_g15(
                d_cotas_2b_, d_meta_cabeca_, d_norma_rem_,
                pesos_.lm_head_bf16, pesos_.lm_head, buf_norm, d_df2_sel_h_,
                P.pred_codebook, P.succ_codebook, ancora_id, gamma, d_ids_in_, st);
            checar_lancamento_g15("lancar_seletor_caminhada_t16_g15");
        }
    }

    /**
     * Seletor dinâmico `P2` de largura especulativa `T = 8` vs `T = 16` ciente do lote `B` (`joelho roofline M ≈ 58` na
     * `gfx1151`): preserva `T = 16` em `B = 1`, `B = 2` com boa aceitação e `B >= 3` quando `ema_aceitos >= 5.5f`
     * (`4 × JSON`, $\tau \approx 9,7$) ou durante a sonda inicial de `2` passos (`passos_ativos < 2`), caindo para
     * `T_lote = 8` (`M_total <= 32`, `100%` memory-bound) em `B >= 3` quando `ema_aceitos < 5.5f` (`prose`/`code`/`math`).
     *
     * @param vagas vagas ativas do sub-lote (`2 .. 4`)
     * @param limites limites restantes de geração de cada vaga
     * @return uint32_t teto recomendado `16u` ou `8u` para `largura_bloco_recomendada_lote`
     * @throws Não lança (`noexcept`).
     * @llmdoc Vagas com `limites[b] == 1` (`thinking_budget`) ou em cooldown continuam recebendo `T_b = 1` individualmente.
     */
    uint32_t escolher_teto_t_lote_p2_(
        std::span<EstadoVagaGlimmer15HIP*> vagas,
        std::span<const uint32_t> limites
    ) const noexcept {
        constexpr uint32_t T16 = uint32_t(dimensoes_glimmer15::DF2_BLOCO_T);
        constexpr uint32_t T8 = 8u;
        if (vagas.size() <= 1u) return T16;

        uint32_t n_espec = 0u;
        float soma_ema = 0.0f;
        float max_ema = 0.0f;
        bool em_sonda_inicial = false;
        for (size_t b = 0u; b < vagas.size(); ++b) {
            const auto& h = vagas[b]->histerese_df2;
            if (limites[b] > 1u && h.cooldown_restante() == 0 && h.pos_ctx_valido() > h.pos_ctx_base()) {
                ++n_espec;
                const float e = h.ema_aceitos();
                soma_ema += e;
                if (e > max_ema) max_ema = e;
                if (h.passos_ativos() < 2) em_sonda_inicial = true;
            }
        }
        if (n_espec <= 1u) return T16;
        if (vagas.size() == 2u) {
            if (em_sonda_inicial) return T16;
            const float media_ema = soma_ema / static_cast<float>(n_espec);
            return (media_ema >= 1.85f || max_ema >= 2.15f) ? T16 : T8;
        }
        if (em_sonda_inicial) return T16;
        const float media_ema = soma_ema / static_cast<float>(n_espec);
        return (media_ema >= 5.5f || max_ema >= 5.5f) ? T16 : T8;
    }

    /**
     * Executa as `5` camadas do `DFlash2DraftModel` em uma única varredura concatenada (`M_df2 = sum T_b <= 64`, `1,0×`
     * leitura dos `1,58 GB` do `DFlash2` + `1,0×` leitura dos `693 MB` da `lm_head` Top-16!) e grava os blocos propostos
     * `[ancora_b, prop_{b,1} .. prop_{b,T_b-1}]` diretamente em `d_ids_in_ + ids_out_offset[b]` no `stream` líder.
     *
     * @param st stream líder do lote (`vagas[0]->stream_exec`)
     * @param vagas_df2 ponteiros para as vagas com especulação `DFlash2` ativa neste passo (`1 .. 4`)
     * @param mapa descritor leve por valor mapeando faixas `m_offset`, `gamma_offset` e `ids_out_offset`
     * @return void
     * @throws std::runtime_error em erro HIP
     * @llmdoc Zero `hipStreamSynchronize` entre o `DFlash2` e o `Verify` de `52` camadas do modelo-alvo!
     */
    void propor_lote_dflash2_gpu_(
        hipStream_t st,
        std::span<EstadoVagaGlimmer15HIP* const> vagas_df2,
        const megakernel::glimmer15::MapaLoteDFlash2G15& mapa
    ) {
        using namespace megakernel::glimmer15;
        const uint32_t m_df2 = mapa.m_offset[mapa.n_vagas_df2];
        if (mapa.n_vagas_df2 == 0u || m_df2 == 0u) return;

        const auto& P = dflash2_->pesos;
        constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);
        constexpr uint32_t I = uint32_t(dimensoes_glimmer15::INTERMEDIARIO);
        constexpr uint32_t PASSO_QKV_DF2 = 6144u;

        uint16_t* const buf_residual = d_residual_m16_;
        uint16_t* const buf_norm     = d_norm_m16_;
        uint16_t* const buf_qkv_gate = d_qkv_gate_m16_;
        uint16_t* const buf_attn_out = d_attn_out_m16_;
        uint16_t* const buf_sub_out  = d_sub_out_m16_;
        uint16_t* const buf_gate_up  = d_gate_up_m16_;
        uint16_t* const buf_swiglu   = d_swiglu_m16_;
        uint8_t* const scr_df2       = d_scratch_qat_m16_;
        const size_t cap_scr_df2     = bytes_scratch_qat_m16_;

        hipLaunchKernelGGL(df2_g15_preencher_ids_mascara_lote, dim3(1u), dim3(64u), 0u, st, d_ids_df2_, mapa);
        checar_lancamento_g15("df2_g15_preencher_ids_mascara_lote");
        lancar_embedding_norm_mat_g15(
            pesos_.embed_tokens_bf16, pesos_.embed_tokens, d_ids_df2_, buf_residual, m_df2,
            /*aplicar_embed_norm=*/false, st);
        checar_lancamento_g15("lancar_embedding_norm_mat_g15(df2_lote)");

        hipLaunchKernelGGL(glimmer15_rmsnorm_final_m16, dim3(m_df2), dim3(256u), 0u, st,
                           buf_residual, P.camadas[0].input_layernorm, buf_norm, m_df2, H,
                           dimensoes_glimmer15::DF2_RMS_EPS);
        checar_lancamento_g15("df2_g15_input_layernorm_0(lote)");

        for (int c = 0; c < dimensoes_glimmer15::DF2_CAMADAS; ++c) {
            const auto& L = P.camadas[c];
            AneisCamadaLoteDFlash2G15 aneis_c{};
            for (uint32_t k = 0u; k < mapa.n_vagas_df2; ++k) {
                aneis_c.k_anel[k] = vagas_df2[k]->df2_k_anel[size_t(c)];
                aneis_c.v_anel[k] = vagas_df2[k]->df2_v_anel[size_t(c)];
            }

            lancar_projecao_densa_integral_g15(
                L.attn_conv_proj, buf_norm, d_df2_conv_, m_df2, st, false, false, scr_df2, cap_scr_df2);
            hipLaunchKernelGGL(df2_g15_conv_agrupada_2taps_lote, dim3((H + 255u) / 256u, m_df2), dim3(256u), 0u, st,
                               buf_norm, L.attn_conv_base, d_df2_conv_, buf_sub_out, buf_residual, mapa, 0u, false);
            checar_lancamento_g15("df2_g15_conv_agrupada_2taps_lote(attn_0)");

            lancar_projecao_densa_integral_g15(
                L.qkv_proj, buf_sub_out, buf_qkv_gate, m_df2, st, false, false, scr_df2, cap_scr_df2);
            uint16_t* q_blk = buf_qkv_gate;
            uint16_t* k_blk = buf_qkv_gate + 4096u;
            uint16_t* v_blk = buf_qkv_gate + 5120u;
            hipLaunchKernelGGL(df2_g15_norm_rope_bloco_lote, dim3(40u, m_df2), dim3(64u), 0u, st,
                               q_blk, k_blk, L.q_norm, L.k_norm, mapa, PASSO_QKV_DF2, PASSO_QKV_DF2);
            checar_lancamento_g15("df2_g15_norm_rope_bloco_lote");
            lancar_df2_atencao_swa_bloco_lote_g15(
                q_blk, k_blk, v_blk, aneis_c, buf_attn_out, mapa,
                PASSO_QKV_DF2, PASSO_QKV_DF2, PASSO_QKV_DF2, st);
            checar_lancamento_g15("lancar_df2_atencao_swa_bloco_lote_g15");
            lancar_projecao_densa_integral_g15(
                L.o_proj, buf_attn_out, buf_sub_out, m_df2, st, false, false, scr_df2, cap_scr_df2);
            hipLaunchKernelGGL(df2_g15_conv_pos_rmsnorm_lote, dim3(m_df2), dim3(256u), 0u, st,
                               buf_sub_out, L.attn_conv_base, d_df2_conv_, buf_residual,
                               L.post_attn_layernorm, buf_norm, mapa,
                               dimensoes_glimmer15::DF2_RMS_EPS, /*apenas_propostas=*/false);
            checar_lancamento_g15("df2_g15_conv_pos_rmsnorm_lote(attn)");

            lancar_projecao_densa_integral_g15(
                L.mlp_conv_proj, buf_norm, d_df2_conv_, m_df2, st, false, false, scr_df2, cap_scr_df2);
            hipLaunchKernelGGL(df2_g15_conv_agrupada_2taps_lote, dim3((H + 255u) / 256u, m_df2), dim3(256u), 0u, st,
                               buf_norm, L.mlp_conv_base, d_df2_conv_, buf_sub_out, buf_residual, mapa, 0u, false);
            checar_lancamento_g15("df2_g15_conv_agrupada_2taps_lote(mlp_0)");

            lancar_projecao_densa_integral_g15(
                L.gate_up_proj, buf_sub_out, buf_gate_up, m_df2, st, false, false, scr_df2, cap_scr_df2);
            hipLaunchKernelGGL(glimmer15_swiglu_m16, dim3((I + 255u) / 256u, m_df2), dim3(256u), 0u, st,
                               buf_gate_up, buf_gate_up + I, buf_swiglu, m_df2, I, 2u * I);
            checar_lancamento_g15("df2_g15_swiglu(lote)");
            lancar_projecao_densa_integral_g15(
                L.down_proj, buf_swiglu, buf_sub_out, m_df2, st, false, false, scr_df2, cap_scr_df2);

            const bool ultima_camada_df2 = ((c + 1) == dimensoes_glimmer15::DF2_CAMADAS);
            const uint16_t* peso_prox_norm = ultima_camada_df2
                ? P.norm_final
                : P.camadas[c + 1].input_layernorm;
            hipLaunchKernelGGL(df2_g15_conv_pos_rmsnorm_lote, dim3(m_df2), dim3(256u), 0u, st,
                               buf_sub_out, L.mlp_conv_base, d_df2_conv_, buf_residual,
                               peso_prox_norm, buf_norm, mapa,
                               dimensoes_glimmer15::DF2_RMS_EPS, /*apenas_propostas=*/ultima_camada_df2);
            checar_lancamento_g15("df2_g15_conv_pos_rmsnorm_lote(mlp)");
        }

        const uint32_t gamma_total = mapa.gamma_offset[mapa.n_vagas_df2];
        if (gamma_total > 0u) {
            lancar_projecao_densa_integral_g15(
                P.seletor_h_proj, buf_norm, d_df2_sel_h_, gamma_total, st, false, false, scr_df2, cap_scr_df2);
        }

        if (pesos_.lm_head_bf16 == nullptr && eh_matriz_fq4_qat_g15(pesos_.lm_head)) {
            lancar_seletor_caminhada_wmma_fq4_lote_g15(
                d_scratch_top16_df2_, pesos_.lm_head, buf_norm, d_df2_sel_h_,
                P.pred_codebook, P.succ_codebook, mapa, d_ids_in_, st, scr_df2, cap_scr_df2);
            checar_lancamento_g15("lancar_seletor_caminhada_wmma_fq4_lote_g15");
        } else {
            if (gamma_total > 0u) {
                hipLaunchKernelGGL(glimmer15_preparar_x_triagem_m16, dim3(gamma_total), dim3(256u), 0u, st,
                                   buf_norm, d_mapa_cabeca_, d_x_exatas_, d_x_rem_, d_norma_rem_, gamma_total);
                checar_lancamento_g15("df2_g15_preparar_x_triagem(lote)");
                hipLaunchKernelGGL(glimmer15_cabeca_triagem_2b_m16,
                                   dim3(BLOCOS_TRIAGEM_CABECA, (gamma_total + 15u) / 16u), dim3(256u), 0u, st,
                                   d_plano_2b_, d_exatas_i8_, d_meta_cabeca_, d_x_exatas_, d_x_rem_, d_norma_rem_,
                                   d_cotas_2b_, d_melhor_est_val_, d_melhor_est_id_, gamma_total, /*fator_cota=*/0.0f);
                checar_lancamento_g15("df2_g15_cabeca_triagem_2b(lote)");
            }
            lancar_seletor_caminhada_lote_g15(
                d_cotas_2b_, d_scratch_top16_df2_, pesos_.lm_head_bf16, pesos_.lm_head,
                buf_norm, d_df2_sel_h_, P.pred_codebook, P.succ_codebook, mapa, d_ids_in_, st);
            checar_lancamento_g15("lancar_seletor_caminhada_lote_g15");
        }
    }

    /**
     * Executa o tronco completo de `52` camadas do modelo-alvo em lote único (`M_total = sum T_b <= 64`, `1,0×` leitura
     * dos `13,67 GB` do modelo-alvo!) usando `MapaLoteVerifyG15` por valor para isolar `RoPE`, anéis `SWA-2048` e
     * páginas `Global NoPE` de cada vaga com `0 ULP` de diferença frente a `B = 1`.
     *
     * @param st stream líder do lote (`vagas[0]->stream_exec`)
     * @param mapa descritor leve por valor das `B` vagas concatenadas
     * @param taps_destino buffer `[M_total, 33280]` BF16 opcional (`d_taps_passo_` quando `DFlash2` está carregado)
     * @return void
     * @throws std::runtime_error em erro HIP
     * @llmdoc Opera 100% sobre a sub-arena quente `Segment 0` (`d_*_m16_`, `<= 13,88 MiB`).
     */
    void executar_tronco_52_camadas_lote_(
        hipStream_t st,
        const megakernel::glimmer15::MapaLoteVerifyG15& mapa,
        uint16_t* taps_destino
    ) {
        using namespace megakernel::glimmer15;
        const uint32_t m_total = mapa.m_offset[mapa.n_vagas];
        if (m_total == 0u) return;

        constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);
        constexpr uint32_t I = uint32_t(dimensoes_glimmer15::INTERMEDIARIO);
        constexpr uint32_t QKVG = uint32_t(dimensoes_glimmer15::DIM_QKV_GATE);

        uint16_t* const buf_residual = d_residual_m16_;
        uint16_t* const buf_norm     = d_norm_m16_;
        uint16_t* const buf_qkv_gate = d_qkv_gate_m16_;
        uint16_t* const buf_q_norm   = d_q_norm_m16_;
        uint16_t* const buf_attn_out = d_attn_out_m16_;
        uint16_t* const buf_sub_out  = d_sub_out_m16_;
        uint16_t* const buf_gate_up  = d_gate_up_m16_;
        uint16_t* const buf_swiglu   = d_swiglu_m16_;
        uint8_t* const scr_qat       = d_scratch_qat_m16_;
        const size_t cap_scr_qat     = bytes_scratch_qat_m16_;

        lancar_embedding_norm_mat_g15(
            pesos_.embed_tokens_bf16, pesos_.embed_tokens, d_ids_in_, buf_residual, m_total,
            /*aplicar_embed_norm=*/true, st);
        checar_lancamento_g15("lancar_embedding_norm_mat_g15(verify_lote)");

        VisaoScratchQATInt8G15 vis_qkv_q8{};
        bool qkv_ja_preparado = false;

        for (int c = 0; c < dimensoes_glimmer15::CAMADAS; ++c) {
            const auto& L = pesos_.camadas[size_t(c)];
            const auto& desc = dimensoes_glimmer15::TABELA_CAMADAS[size_t(c)];
            const bool eh_glob = (desc.tipo == dimensoes_glimmer15::TipoAtencaoGlimmer15::GLOBAL_NOPE);
            const uint32_t idx_sub = static_cast<uint32_t>(eh_glob ? desc.indice_global : desc.indice_local);
            const bool qkv_fq4_qat = eh_matriz_fq4_qat_g15(L.qkv_gate);

            if (!qkv_ja_preparado) {
                if (qkv_fq4_qat) {
                    vis_qkv_q8 = lancar_rmsnorm_quantizar_qat_int8_g15(
                        buf_residual, L.input_layernorm, m_total, H, H, dimensoes_glimmer15::RMS_NORM_EPS,
                        /*centrada=*/true, scr_qat, cap_scr_qat, st);
                } else {
                    hipLaunchKernelGGL(glimmer15_rmsnorm_centrada_m16, dim3(m_total), dim3(256u), 0u, st,
                                       buf_residual, L.input_layernorm, buf_norm, m_total, dimensoes_glimmer15::RMS_NORM_EPS);
                    checar_lancamento_g15("glimmer15_rmsnorm_centrada_m16(lote_input)");
                }
            }
            qkv_ja_preparado = false;

            if (qkv_fq4_qat) {
                lancar_gemm_fq4_x_ja_quantizado_g15(
                    L.qkv_gate, vis_qkv_q8, buf_qkv_gate, m_total, QKVG,
                    0u, QKVG, 0u, H, 0u, false, st, false);
            } else {
                lancar_projecao_densa_integral_g15(
                    L.qkv_gate, buf_norm, buf_qkv_gate, m_total, st, false, false, scr_qat, cap_scr_qat);
            }

            hipLaunchKernelGGL(glimmer15_preparar_qkv_cache_lote_g15, dim3(34u, m_total), dim3(64u), 0u, st,
                               buf_qkv_gate, buf_q_norm, mapa, eh_glob, idx_sub);
            checar_lancamento_g15("glimmer15_preparar_qkv_cache_lote_g15");
            lancar_atencao_gqa16_wmma_lote_g15(
                buf_q_norm, buf_qkv_gate, mapa, buf_attn_out, eh_glob, idx_sub, st);
            checar_lancamento_g15("lancar_atencao_gqa16_wmma_lote_g15");

            lancar_projecao_densa_integral_g15(
                L.o_proj, buf_attn_out, buf_sub_out, m_total, st, false, false, scr_qat, cap_scr_qat);

            const bool gu_fq4_qat = eh_matriz_fq4_qat_g15(L.gate_up);
            VisaoScratchQATInt8G15 vis_gu_q8{};
            if (gu_fq4_qat) {
                vis_gu_q8 = lancar_post_norm_residual_rmsnorm_qat_int8_g15(
                    buf_sub_out, L.post_attention_layernorm, buf_residual,
                    L.pre_feedforward_layernorm, m_total,
                    dimensoes_glimmer15::POST_NORM_EPS, dimensoes_glimmer15::RMS_NORM_EPS,
                    scr_qat, cap_scr_qat, st);
            } else {
                hipLaunchKernelGGL(glimmer15_post_norm_residual_m16, dim3(m_total), dim3(256u), 0u, st,
                                   buf_sub_out, L.post_attention_layernorm, buf_residual, m_total,
                                   dimensoes_glimmer15::POST_NORM_EPS,
                                   static_cast<uint16_t*>(nullptr), -1, 0u, 0u);
                checar_lancamento_g15("glimmer15_post_norm_residual_m16(lote_attn)");
                hipLaunchKernelGGL(glimmer15_rmsnorm_centrada_m16, dim3(m_total), dim3(256u), 0u, st,
                                   buf_residual, L.pre_feedforward_layernorm, buf_norm, m_total,
                                   dimensoes_glimmer15::RMS_NORM_EPS);
                checar_lancamento_g15("glimmer15_rmsnorm_centrada_m16(lote_pre_ffn)");
            }

            if (gu_fq4_qat) {
                lancar_gemm_fq4_x_ja_quantizado_g15(
                    L.gate_up, vis_gu_q8, buf_gate_up, m_total, 2u * I,
                    0u, 2u * I, 0u, H, 0u, false, st, false);
            } else {
                lancar_projecao_densa_integral_g15(
                    L.gate_up, buf_norm, buf_gate_up, m_total, st, false, false, scr_qat, cap_scr_qat);
            }

            const bool dn_fq4_qat = eh_matriz_fq4_qat_g15(L.down_proj);
            if (dn_fq4_qat) {
                const auto vis_dn_q8 = lancar_swiglu_quantizar_qat_int8_g15(
                    buf_gate_up, buf_gate_up + I, m_total, I, 2u * I, scr_qat, cap_scr_qat, st);
                lancar_gemm_fq4_x_ja_quantizado_g15(
                    L.down_proj, vis_dn_q8, buf_sub_out, m_total, H,
                    0u, H, 0u, I, 0u, false, st, false);
            } else {
                hipLaunchKernelGGL(glimmer15_swiglu_m16, dim3((I + 255u) / 256u, m_total), dim3(256u), 0u, st,
                                   buf_gate_up, buf_gate_up + I, buf_swiglu, m_total, I, 2u * I);
                checar_lancamento_g15("glimmer15_swiglu_m16(lote)");
                lancar_projecao_densa_integral_g15(
                    L.down_proj, buf_swiglu, buf_sub_out, m_total, st, false, false, scr_qat, cap_scr_qat);
            }

            const uint32_t max_tap_ef = (taps_destino != nullptr) ? m_total : 0u;
            const bool fundir_prox_qkv =
                ((c + 1) < dimensoes_glimmer15::CAMADAS) &&
                eh_matriz_fq4_qat_g15(pesos_.camadas[size_t(c + 1)].qkv_gate);
            if (fundir_prox_qkv) {
                const auto& L_prox = pesos_.camadas[size_t(c + 1)];
                vis_qkv_q8 = lancar_post_norm_residual_rmsnorm_qat_int8_g15(
                    buf_sub_out, L.post_feedforward_layernorm, buf_residual,
                    L_prox.input_layernorm, m_total,
                    dimensoes_glimmer15::POST_NORM_EPS, dimensoes_glimmer15::RMS_NORM_EPS,
                    scr_qat, cap_scr_qat, st,
                    nullptr, H,
                    taps_destino, int32_t(desc.indice_tap_df2), 0u, max_tap_ef);
                qkv_ja_preparado = true;
            } else {
                hipLaunchKernelGGL(glimmer15_post_norm_residual_m16, dim3(m_total), dim3(256u), 0u, st,
                                   buf_sub_out, L.post_feedforward_layernorm, buf_residual, m_total,
                                   dimensoes_glimmer15::POST_NORM_EPS,
                                   taps_destino, int32_t(desc.indice_tap_df2), 0u, max_tap_ef);
                checar_lancamento_g15("glimmer15_post_norm_residual_m16(lote_ffn)");
            }
        }
    }

    /**
     * Compacta e injeta em lote único (`1,0×` leitura dos `106 MiB` de `P.fc` + `97,5 MiB` das `5` fatias `qkv_proj`)
     * os taps `[1, 13, 25, 37, 49]` efetivamente aceitos no verify conjunto nos anéis `SWA-2048` privados de cada vaga.
     *
     * @param st stream líder do lote
     * @param vagas ponteiros para as vagas do lote
     * @param m_offset offsets `[0 .. B]` das vagas em `d_taps_passo_`
     * @param pos_base posições absolutas base de cada vaga no verify
     * @param aceitos quantidade de tokens aceitos (`>= 1`) por vaga
     * @return void
     * @throws std::runtime_error em erro HIP
     * @llmdoc Reaproveita `d_gate_up_m16_` (`4,88 MiB` livres pós-verify no `Segment 0`) para compactar `[N_acc_total, 33280]`.
     */
    void injetar_taps_dflash2_lote_gpu_(
        hipStream_t st,
        std::span<EstadoVagaGlimmer15HIP*> vagas,
        const uint32_t* m_offset,
        const uint32_t* pos_base,
        const uint32_t* aceitos
    ) {
        if (dflash2_ == nullptr) return;
        using namespace megakernel::glimmer15;
        const size_t n_vagas = vagas.size();
        MapaInjecaoTapsLoteDFlash2G15 mapa_taps{};
        std::array<EstadoVagaGlimmer15HIP*, MAX_VAGAS_LOTE> vagas_taps{};
        uint32_t acc_cur = 0u;
        for (size_t b = 0u; b < n_vagas; ++b) {
            if (aceitos[b] == 0u) continue;
            const uint32_t idx = mapa_taps.n_vagas_taps++;
            vagas_taps[idx] = vagas[b];
            mapa_taps.acc_offset[idx] = acc_cur;
            mapa_taps.src_offset[idx] = m_offset[b];
            mapa_taps.pos_ini[idx] = pos_base[b];
            acc_cur += aceitos[b];
            vagas[b]->histerese_df2.registrar_injecao_ctx(
                static_cast<int32_t>(pos_base[b]), static_cast<int32_t>(aceitos[b]));
        }
        mapa_taps.acc_offset[mapa_taps.n_vagas_taps] = acc_cur;
        if (acc_cur == 0u) return;

        const uint32_t m_total_ver = m_offset[n_vagas];
        const uint16_t* fonte_taps = d_taps_passo_;
        if (acc_cur < m_total_ver) {
            uint16_t* taps_compacto = d_gate_up_m16_;
            hipLaunchKernelGGL(df2_g15_compactar_taps_aceitos_lote, dim3(17u, acc_cur), dim3(256u), 0u, st,
                               d_taps_passo_, taps_compacto, mapa_taps);
            checar_lancamento_g15("df2_g15_compactar_taps_aceitos_lote");
            fonte_taps = taps_compacto;
        }

        const auto& P = dflash2_->pesos;
        constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);
        uint16_t* const buf_ctx_h = d_df2_ctx_h_m16_;
        uint16_t* const buf_k_tmp = d_df2_k_tmp_m16_;

        lancar_projecao_densa_integral_g15(
            P.fc, fonte_taps, buf_ctx_h, acc_cur, st, false, false, d_scratch_qat_int8_, bytes_scratch_qat_);
        hipLaunchKernelGGL(glimmer15_rmsnorm_final_m16, dim3(acc_cur), dim3(256u), 0u, st,
                           buf_ctx_h, P.hidden_norm, buf_ctx_h, acc_cur, H, dimensoes_glimmer15::DF2_RMS_EPS);
        checar_lancamento_g15("glimmer15_rmsnorm_final_m16(df2_ctx_lote)");

        constexpr size_t PASSO_KV_CAMADA = size_t(M_VERIFY_LOTE_MAX) * 2048u;
        bool todas_sem_scratch_q8 = true;
        for (int c = 0; c < dimensoes_glimmer15::DF2_CAMADAS; ++c) {
            if (eh_matriz_fq4_qat_g15(P.camadas[c].qkv_proj)) {
                todas_sem_scratch_q8 = false;
                break;
            }
        }
        if (todas_sem_scratch_q8) {
            for (int c = 0; c < dimensoes_glimmer15::DF2_CAMADAS; ++c) {
                uint16_t* kv_c = buf_k_tmp + size_t(c) * PASSO_KV_CAMADA;
                lancar_projecao_densa_fatiada_g15(
                    P.camadas[c].qkv_proj, buf_ctx_h, kv_c, acc_cur, H, 2048u,
                    4096u, 2048u, 0u, H, 0u, false, st, /*ao_lado=*/(c > 0), nullptr, 0u);
            }
            for (int c = 0; c < dimensoes_glimmer15::DF2_CAMADAS; ++c) {
                AneisCamadaLoteDFlash2G15 aneis_c{};
                for (uint32_t k = 0u; k < mapa_taps.n_vagas_taps; ++k) {
                    aneis_c.k_anel[k] = vagas_taps[k]->df2_k_anel[size_t(c)];
                    aneis_c.v_anel[k] = vagas_taps[k]->df2_v_anel[size_t(c)];
                }
                uint16_t* kv_c = buf_k_tmp + size_t(c) * PASSO_KV_CAMADA;
                lancar_kernel_denso_hip_g15(
                    df2_g15_gravar_kv_contexto_anel_lote, dim3(8u, acc_cur), dim3(64u), st, /*ao_lado=*/(c > 0),
                    static_cast<const uint16_t*>(kv_c), static_cast<const uint16_t*>(kv_c + 1024u),
                    P.camadas[c].k_norm, aneis_c, mapa_taps, 2048u, 2048u);
            }
        } else {
            for (int c = 0; c < dimensoes_glimmer15::DF2_CAMADAS; ++c) {
                const auto& L = P.camadas[c];
                AneisCamadaLoteDFlash2G15 aneis_c{};
                for (uint32_t k = 0u; k < mapa_taps.n_vagas_taps; ++k) {
                    aneis_c.k_anel[k] = vagas_taps[k]->df2_k_anel[size_t(c)];
                    aneis_c.v_anel[k] = vagas_taps[k]->df2_v_anel[size_t(c)];
                }
                lancar_projecao_densa_fatiada_g15(
                    L.qkv_proj, buf_ctx_h, buf_k_tmp, acc_cur, H, 2048u,
                    4096u, 2048u, 0u, H, 0u, false, st, false, d_scratch_qat_m16_, bytes_scratch_qat_m16_);
                hipLaunchKernelGGL(df2_g15_gravar_kv_contexto_anel_lote, dim3(8u, acc_cur), dim3(64u), 0u, st,
                                   buf_k_tmp, buf_k_tmp + 1024u, L.k_norm, aneis_c, mapa_taps, 2048u, 2048u);
                checar_lancamento_g15("df2_g15_gravar_kv_contexto_anel_lote");
            }
        }
    }

    /**
     * Executa o Passo Conjunto Unificado Real (`P0 + P1 + P2`) para `2 <= B <= 4` vagas simultâneas (`M_total <= 64`)
     * com zero `hipStreamSynchronize` na entrada, `1,0×` leitura do `DFlash2` + `lm_head` Top-16, `1,0×` leitura das
     * `52` camadas do modelo-alvo, `1,0×` leitura da `lm_head` alvo e **`1` único `sincronizar_amostragem_stream_`**.
     *
     * @param pool pool compartilhado de páginas KV globais
     * @param vagas sub-lote de `2 .. 4` vagas ativas
     * @param ancoras tokens âncora de cada vaga
     * @param limites limites restantes de geração de cada vaga
     * @param saidas vetor de saída preenchido com os tokens comprometidos (`δ = 0`) por vaga
     * @return void
     * @throws std::runtime_error em erro HIP ou logit não-finito
     * @llmdoc Suporta mistura arbitrária de vagas `T = 0` (`argmax`) e `T > 0` (`Gumbel-Max` / `top_p` / `top_k`) com `0 ULP`.
     */
    void executar_passo_conjunto_sublote_(
        PoolPaginasKVGlobalG15HIP& pool,
        std::span<EstadoVagaGlimmer15HIP*> vagas,
        std::span<const int32_t> ancoras,
        std::span<const uint32_t> limites,
        std::span<ResultadoEspeculativoG15> saidas
    ) {
        using namespace megakernel::glimmer15;
        const size_t B = vagas.size();
        for (size_t b = 0u; b < B; ++b) {
            saidas[b] = ResultadoEspeculativoG15{};
        }

        // 1) Seletor dinâmico P2 (T = 8 vs T = 16) + planejamento por vaga (DFlash2 vs Prompt Lookup O(1) vs T_b = 1)
        const uint32_t teto_t_lote = escolher_teto_t_lote_p2_(vagas, limites);

        MapaLoteVerifyG15 mapa_ver{};
        mapa_ver.pool_global_bytes = pool.dados_dev();
        mapa_ver.formato_global = pool.formato();

        MapaLoteDFlash2G15 mapa_df2{};
        std::array<EstadoVagaGlimmer15HIP*, MAX_VAGAS_LOTE> vagas_df2{};
        std::array<bool, MAX_VAGAS_LOTE> em_cooldown_df2{};
        std::array<bool, MAX_VAGAS_LOTE> usou_df2{};
        std::array<uint32_t, MAX_VAGAS_LOTE> largura_vaga{};
        std::array<size_t, MAX_VAGAS_LOTE> idx_orig{};

        uint32_t m_cur = 0u;
        uint32_t m_df2_cur = 0u;
        uint32_t g_df2_cur = 0u;
        bool tem_vaga_sem_df2 = false;

        for (size_t b = 0u; b < B; ++b) {
            if (limites[b] == 0u) continue;
            EstadoVagaGlimmer15HIP& vaga = *vagas[b];
            const uint32_t vb = mapa_ver.n_vagas++;
            idx_orig[vb] = b;
            const uint32_t pos_b = vaga.posicao_atual;
            const int32_t anc_b = ancoras[b];

            uint32_t t_b = 1u;
            if (limites[b] > 1u) {
                if (dflash2_ != nullptr && vaga.histerese_df2.pos_ctx_valido() > vaga.histerese_df2.pos_ctx_base()) {
                    t_b = vaga.histerese_df2.largura_bloco_recomendada_lote(limites[b], teto_t_lote);
                    if (t_b > 1u) {
                        usou_df2[vb] = true;
                        const uint32_t db = mapa_df2.n_vagas_df2++;
                        vagas_df2[db] = &vaga;
                        mapa_df2.m_offset[db] = m_df2_cur;
                        mapa_df2.gamma_offset[db] = g_df2_cur;
                        mapa_df2.ids_out_offset[db] = m_cur;
                        mapa_df2.pos_bloco[db] = pos_b;
                        mapa_df2.pos_ctx_base[db] = static_cast<uint32_t>(vaga.histerese_df2.pos_ctx_base());
                        mapa_df2.pos_ctx_valido[db] = static_cast<uint32_t>(vaga.histerese_df2.pos_ctx_valido());
                        mapa_df2.ancora_id[db] = anc_b;
                        m_df2_cur += t_b;
                        g_df2_cur += (t_b - 1u);
                    } else {
                        em_cooldown_df2[vb] = true;
                    }
                } else {
                    const uint32_t teto_lk = std::min<uint32_t>(limites[b], teto_t_lote);
                    const uint32_t k_des = (teto_lk > 1u)
                        ? std::min<uint32_t>(teto_lk - 1u, uint32_t(LOOKUP_MAX_PROPOSTAS))
                        : 0u;
                    if (k_des > 0u) {
                        const auto lk = vaga.lookup_o1.consultar(
                            anc_b, static_cast<int32_t>(k_des), 3, 16, dimensoes_glimmer15::VOCABULARIO);
                        if (lk.encontrou && lk.quantidade > 0) {
                            const uint32_t g_lk = static_cast<uint32_t>(lk.quantidade);
                            t_b = 1u + g_lk;
                            for (uint32_t j = 0u; j < g_lk; ++j) {
                                h_prop_pin_[m_cur + 1u + j] = lk.propostas[j];
                            }
                        }
                    }
                }
            }

            h_prop_pin_[m_cur] = anc_b;
            if (!usou_df2[vb]) {
                tem_vaga_sem_df2 = true;
            }

            vaga.garantir_paginas_ate(pool, pos_b + t_b);

            largura_vaga[vb] = t_b;
            mapa_ver.m_offset[vb] = m_cur;
            mapa_ver.pos_base[vb] = pos_b;
            mapa_ver.anel_local_bf16[vb] = vaga.anel_local_bf16;
            mapa_ver.tabela_paginas[vb] = vaga.tabela_paginas_dev;
            mapa_ver.max_paginas_vaga[vb] = vaga.max_paginas;
            m_cur += t_b;
        }

        const uint32_t n_ativas = mapa_ver.n_vagas;
        if (n_ativas == 0u) return;
        mapa_ver.m_offset[n_ativas] = m_cur;
        mapa_df2.m_offset[mapa_df2.n_vagas_df2] = m_df2_cur;
        mapa_df2.gamma_offset[mapa_df2.n_vagas_df2] = g_df2_cur;

        // 2) Ordenação GPU-GPU sem bloqueio de host na entrada sobre o stream da vaga líder!
        hipStream_t st_lider = vagas[idx_orig[0]]->stream_exec;
        aguardar_arena_se_outra_stream_(st_lider);
        for (uint32_t vb = 1u; vb < n_ativas; ++vb) {
            hipStream_t st_seg = vagas[idx_orig[vb]]->stream_exec;
            if (st_seg != st_lider) {
                exigir_hip_g15(hipEventRecord(ev_sync_vaga_[vb], st_seg), "record follower slot stream");
                exigir_hip_g15(hipStreamWaitEvent(st_lider, ev_sync_vaga_[vb], 0u), "wait follower slot stream");
            }
        }

        // 3) Montagem do vetor contíguo d_ids_in_ [0 .. m_cur) (H2D único p/ vagas sem DFlash2 + Drafter DFlash2 único!)
        if (tem_vaga_sem_df2) {
            exigir_hip_g15(hipMemcpyAsync(d_ids_in_, h_prop_pin_, size_t(m_cur) * sizeof(int32_t),
                                          hipMemcpyHostToDevice, st_lider),
                           "H2D non-df2 batch ids");
        }
        if (mapa_df2.n_vagas_df2 > 0u) {
            propor_lote_dflash2_gpu_(
                st_lider, std::span<EstadoVagaGlimmer15HIP* const>(vagas_df2.data(), mapa_df2.n_vagas_df2), mapa_df2);
            exigir_hip_g15(hipMemcpyAsync(h_prop_pin_, d_ids_in_, size_t(m_cur) * sizeof(int32_t),
                                          hipMemcpyDeviceToHost, st_lider),
                           "D2H batched proposals pinned");
        }

        // 4) Verify Alvo de 52 Camadas em Lote Único (M_total = m_cur <= 64, 1,0x leitura dos 13,67 GB!)
        executar_tronco_52_camadas_lote_(
            st_lider, mapa_ver, (dflash2_ != nullptr) ? d_taps_passo_ : nullptr);
        for (uint32_t vb = 0u; vb < n_ativas; ++vb) {
            EstadoVagaGlimmer15HIP& vaga = *vagas[idx_orig[vb]];
            vaga.posicao_atual += largura_vaga[vb];
            vaga.max_posicao_escrita_swa = std::max(vaga.max_posicao_escrita_swa, vaga.posicao_atual);
            vaga.ultimo_campo_logprobs.clear();
        }

        constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);
        hipLaunchKernelGGL(glimmer15_rmsnorm_final_m16, dim3(m_cur), dim3(256u), 0u, st_lider,
                           d_residual_m16_, pesos_.norm_final, d_norm_m16_, m_cur, H, dimensoes_glimmer15::RMS_NORM_EPS);
        checar_lancamento_g15("glimmer15_rmsnorm_final_m16(verify_lote)");

        // 5) Cabeça lm_head Alvo Única (M_total <= 64, T=0 argmax + T>0 LinhasSorteio) + 1 Único Sync CPU-GPU!
        bool alguma_estocastica = false;
        bool alguma_gulosa = false;
        bool algum_logprobs = false;
        for (uint32_t vb = 0u; vb < n_ativas; ++vb) {
            const auto& am = vagas[idx_orig[vb]]->amostragem;
            if (am.ativa()) alguma_estocastica = true;
            else alguma_gulosa = true;
            if (am.logprobs > 0u) algum_logprobs = true;
        }
        const bool precisa_logits = alguma_estocastica || algum_logprobs;

        lancar_cabeca_argmax_wmma_m16_g15(
            pesos_.lm_head_bf16, pesos_.lm_head, d_norm_m16_, m_cur,
            alguma_gulosa ? d_parc_val_ : nullptr,
            alguma_gulosa ? d_parc_id_ : nullptr,
            alguma_gulosa ? d_argmax_out_ : nullptr,
            st_lider,
            precisa_logits ? d_logits_f32_ : nullptr,
            d_scratch_qat_m16_, bytes_scratch_qat_m16_);
        checar_lancamento_g15("lancar_cabeca_argmax_wmma_m16_g15(verify_lote)");

        if (alguma_gulosa) {
            exigir_hip_g15(hipMemcpyAsync(h_alvo_pin_, d_argmax_out_, size_t(m_cur) * sizeof(int32_t),
                                          hipMemcpyDeviceToHost, st_lider),
                           "D2H greedy batch tokens");
        }
        if (alguma_estocastica) {
            megakernel::amostragem::LinhasSorteio linhas{};
            for (uint32_t vb = 0u; vb < n_ativas; ++vb) {
                h_param_amost_pin_[vb] = megakernel::amostragem::montar_param_amostragem(
                    vagas[idx_orig[vb]]->amostragem, mapa_ver.pos_base[vb]);
                linhas.acrescentar(d_param_amost_ + vb, largura_vaga[vb]);
            }
            exigir_hip_g15(
                hipMemcpyAsync(d_param_amost_, h_param_amost_pin_,
                               size_t(n_ativas) * sizeof(megakernel::amostragem::ParamAmostragemDev),
                               hipMemcpyHostToDevice, st_lider),
                "H2D batch sampling params");
            megakernel::amostragem::lancar_sorteio<G15_VOCAB>(
                d_logits_f32_, linhas, d_estado_sorteio_, d_lista_sorteio_, d_sorteio_out_, st_lider,
                [](const char* etapa) { exigir_hip_g15(hipGetLastError(), etapa); });
            exigir_hip_g15(hipMemcpyAsync(h_sorteio_pin_, d_sorteio_out_, size_t(m_cur) * sizeof(int32_t),
                                          hipMemcpyDeviceToHost, st_lider),
                           "D2H stochastic batch tokens");
        }

        // ÚNICA sincronização CPU-GPU de todo o passo conjunto B = 2..4!
        sincronizar_amostragem_stream_(st_lider, /*modo_baixa_latencia=*/true);

        // 6) Regra exata δ = 0 de aceitação por vaga + injeção unificada de taps + rewind O(1) + lookup_o1 + histerese
        std::array<EstadoVagaGlimmer15HIP*, MAX_VAGAS_LOTE> vagas_ativas_ptr{};
        std::array<uint32_t, MAX_VAGAS_LOTE> aceitos_vaga{};
        for (uint32_t vb = 0u; vb < n_ativas; ++vb) {
            const size_t b_orig = idx_orig[vb];
            EstadoVagaGlimmer15HIP& vaga = *vagas[b_orig];
            vagas_ativas_ptr[vb] = &vaga;
            const uint32_t m_ini = mapa_ver.m_offset[vb];
            const uint32_t t_b = largura_vaga[vb];
            const uint32_t lim_b = limites[b_orig];
            const int32_t* toks_alvo = vaga.amostragem.ativa() ? (h_sorteio_pin_ + m_ini) : (h_alvo_pin_ + m_ini);
            const int32_t* toks_prop = h_prop_pin_ + m_ini;

            for (uint32_t j = 0u; j < t_b; ++j) {
                if (toks_alvo[j] < 0 || toks_alvo[j] >= dimensoes_glimmer15::VOCABULARIO) {
                    throw std::runtime_error("ExecutorGlimmer15HIP: non-finite logits or out-of-range sampled token");
                }
            }

            ResultadoEspeculativoG15& res_b = saidas[b_orig];
            uint32_t acc = 0u;
            for (uint32_t j = 0u; j < t_b; ++j) {
                const int32_t tok_alvo = toks_alvo[j];
                res_b.ids[acc++] = tok_alvo;
                constexpr int32_t ID_MENSAGEM = 200023;
                if (acc >= lim_b || dimensoes_glimmer15::eh_token_fim_glimmer15(tok_alvo) ||
                    (vaga.fronteira_mensagem && tok_alvo == ID_MENSAGEM)) {
                    break;
                }
                if ((j + 1u) >= t_b || toks_prop[j + 1u] != tok_alvo) {
                    break;
                }
            }
            res_b.comprometidos = acc;
            res_b.propostos = (t_b >= 1u) ? (t_b - 1u) : 0u;
            aceitos_vaga[vb] = acc;

            if (algum_logprobs && vaga.amostragem.logprobs > 0u) {
                const uint32_t k_ef = std::min<uint32_t>(
                    vaga.amostragem.logprobs, megakernel::amostragem::LOGPROBS_MAXIMO);
                const uint32_t linha_lp = m_ini + acc - 1u;
                const int32_t esc_fin = res_b.ids[acc - 1u];
                hipLaunchKernelGGL(glimmer15_logprobs_fp64_gpu, dim3(1u), dim3(256u), 0u, st_lider,
                                   d_logits_f32_ + uint64_t(linha_lp) * G15_VOCAB,
                                   esc_fin, k_ef, d_logprobs_ids_, d_logprobs_vals_);
                checar_lancamento_g15("glimmer15_logprobs_fp64_gpu(lote)");
                std::array<int32_t, 24> ids_lp{};
                std::array<double, 24> vals_lp{};
                exigir_hip_g15(hipMemcpyAsync(ids_lp.data(), d_logprobs_ids_, (k_ef + 1u) * sizeof(int32_t),
                                              hipMemcpyDeviceToHost, st_lider),
                               "D2H batch logprobs ids");
                exigir_hip_g15(hipMemcpyAsync(vals_lp.data(), d_logprobs_vals_, (k_ef + 1u) * sizeof(double),
                                              hipMemcpyDeviceToHost, st_lider),
                               "D2H batch logprobs vals");
                exigir_hip_g15(hipStreamSynchronize(st_lider), "sync batch logprobs");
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

        if (dflash2_ != nullptr) {
            injetar_taps_dflash2_lote_gpu_(
                st_lider,
                std::span<EstadoVagaGlimmer15HIP*>(vagas_ativas_ptr.data(), n_ativas),
                mapa_ver.m_offset,
                mapa_ver.pos_base,
                aceitos_vaga.data());
        }

        for (uint32_t vb = 0u; vb < n_ativas; ++vb) {
            const size_t b_orig = idx_orig[vb];
            EstadoVagaGlimmer15HIP& vaga = *vagas[b_orig];
            const uint32_t acc = aceitos_vaga[vb];
            if (dflash2_ != nullptr && (usou_df2[vb] || em_cooldown_df2[vb])) {
                vaga.histerese_df2.registrar_comprometidos(acc);
            }
            vaga.truncar_para(pool, mapa_ver.pos_base[vb] + acc);
            vaga.lookup_o1.anexar(ancoras[b_orig]);
            for (uint32_t k = 0u; k + 1u < acc; ++k) {
                vaga.lookup_o1.anexar(saidas[b_orig].ids[k]);
            }
        }

        registrar_uso_arena_(st_lider);
        for (uint32_t vb = 1u; vb < n_ativas; ++vb) {
            hipStream_t st_seg = vagas[idx_orig[vb]]->stream_exec;
            if (st_seg != st_lider && ev_arena_livre_ != nullptr) {
                exigir_hip_g15(hipStreamWaitEvent(st_seg, ev_arena_livre_, 0u), "order follower stream post-batch");
            }
        }
        megakernel::glimmer15::npu_e3::enviar_fluxo_sem_espera_g15(st_lider);
    }

    void liberar_tudo_() noexcept {
        (void)encerrar_sessao_npu();
        if (ev_sync_amostragem_ != nullptr) {
            (void)hipEventSynchronize(ev_sync_amostragem_);
            (void)hipEventDestroy(ev_sync_amostragem_);
            ev_sync_amostragem_ = nullptr;
        }
        if (ev_arena_livre_ != nullptr) {
            (void)hipEventSynchronize(ev_arena_livre_);
            (void)hipEventDestroy(ev_arena_livre_);
            ev_arena_livre_ = nullptr;
        }
        for (uint32_t s = 0u; s < ANEL_ONDAS_PIN; ++s) {
            if (ev_onda_pin_[s] != nullptr) {
                if (ev_onda_pin_ativo_[s]) {
                    (void)hipEventSynchronize(ev_onda_pin_[s]);
                }
                (void)hipEventDestroy(ev_onda_pin_[s]);
                ev_onda_pin_[s] = nullptr;
            }
            ev_onda_pin_ativo_[s] = false;
        }
        for (uint32_t b = 0u; b < MAX_VAGAS_LOTE; ++b) {
            if (ev_sync_vaga_[b] != nullptr) {
                (void)hipEventDestroy(ev_sync_vaga_[b]);
                ev_sync_vaga_[b] = nullptr;
            }
        }
        cursor_onda_pin_ = 0u;
        ultima_stream_arena_ = nullptr;
        if (h_prop_pin_ != nullptr) {
            (void)hipHostFree(h_prop_pin_);
            h_prop_pin_ = nullptr;
        }
        if (h_alvo_pin_ != nullptr) {
            (void)hipHostFree(h_alvo_pin_);
            h_alvo_pin_ = nullptr;
        }
        if (h_sorteio_pin_ != nullptr) {
            (void)hipHostFree(h_sorteio_pin_);
            h_sorteio_pin_ = nullptr;
        }
        if (h_param_amost_pin_ != nullptr) {
            (void)hipHostFree(h_param_amost_pin_);
            h_param_amost_pin_ = nullptr;
        }
        if (h_ids_onda_pin_ != nullptr) {
            (void)hipHostFree(h_ids_onda_pin_);
            h_ids_onda_pin_ = nullptr;
        }
        if (h_vis_onda_pin_ != nullptr) {
            (void)hipHostFree(h_vis_onda_pin_);
            h_vis_onda_pin_ = nullptr;
        }
        dflash2_.reset();
        // Limpa todos os ponteiros antes de liberar os blocos do Pool Host Unificado
        d_logits_f32_ = nullptr;
        d_sorteio_out_ = nullptr;
        d_scratch_top16_df2_ = nullptr;
        d_ids_df2_ = nullptr;
        d_df2_ctx_h_ = nullptr;
        d_df2_k_tmp_ = nullptr;
        d_df2_v_tmp_ = nullptr;
        d_df2_sel_h_ = nullptr;
        d_df2_conv_ = nullptr;
        d_taps_prefill_ = nullptr;
        d_taps_passo_ = nullptr;
        d_logprobs_vals_ = nullptr;
        d_logprobs_ids_ = nullptr;
        d_lista_sorteio_ = nullptr;
        d_estado_sorteio_ = nullptr;
        d_param_amost_ = nullptr;
        d_argmax_out_ = nullptr;
        d_parc_id_ = nullptr;
        d_parc_val_ = nullptr;
        d_id_lider_ = nullptr;
        d_corte_exato_ = nullptr;
        d_melhor_est_id_ = nullptr;
        d_melhor_est_val_ = nullptr;
        d_cotas_2b_ = nullptr;
        d_norma_rem_ = nullptr;
        d_x_rem_ = nullptr;
        d_x_exatas_ = nullptr;
        d_scratch_qat_m16_ = nullptr;
        bytes_scratch_qat_m16_ = 0u;
        d_df2_k_tmp_m16_ = nullptr;
        d_df2_ctx_h_m16_ = nullptr;
        d_swiglu_m16_ = nullptr;
        d_gate_up_m16_ = nullptr;
        d_sub_out_m16_ = nullptr;
        d_attn_out_m16_ = nullptr;
        d_q_norm_m16_ = nullptr;
        d_qkv_gate_m16_ = nullptr;
        bytes_qkv_gate_m16_ = 0u;
        d_norm_m16_ = nullptr;
        d_residual_m16_ = nullptr;
        d_scratch_qat_int8_ = nullptr;
        bytes_scratch_qat_ = 0u;
        bytes_scratch_qat_k6656_ = 0u;
        d_swiglu_ = nullptr;
        d_gate_up_ = nullptr;
        d_sub_out_ = nullptr;
        d_attn_out_ = nullptr;
        d_q_norm_ = nullptr;
        d_qkv_gate_ = nullptr;
        bytes_qkv_gate_ = 0u;
        d_norm_ = nullptr;
        d_residual_ = nullptr;
        d_vis_idx_ = nullptr;
        d_ids_in_ = nullptr;
        d_meta_cabeca_ = nullptr;
        d_exatas_i8_ = nullptr;
        d_plano_2b_ = nullptr;
        d_mapa_cabeca_ = nullptr;

        megakernel::host_win::liberar_pool_host_unificado(bloco_taps_prefill_);
        for (auto& blk : blocos_arena_) {
            megakernel::host_win::liberar_pool_host_unificado(blk);
        }
        blocos_arena_.clear();
        if (alocador_seg0_) {
            megakernel::glimmer15::limpar_alocador_seg0_ativo_g15(alocador_seg0_.get());
            alocador_seg0_.reset();
        }
        bytes_arena_alocados_ = 0ull;
        forcar_folga_2mib_ = false;
    }

    bool sessao_npu_montada_ = false;
};

}  // namespace megakernel::host_win::glimmer15
