/**
 * Executor HIP nativo `gfx1151` dos 44 blocos físicos + cabeça MTP (`depth = 3`) do Mistral 5 Nano.
 *
 * Responsabilidades:
 * - prover os kernels de embedding, normas, soma residual fundida com norma do MTP e cabeça de vocabulário inteira
 *   (`262.144` linhas, INT8 e BF16); os demais ficam nos cabeçalhos de `native/gfx1151/mistral5/`;
 * - gerenciar o estado dinâmico RAII por vaga (`EstadoVagaMistral5HIP`: 32 estados GDP = `30,19 MiB` × 4 versões,
 *   8 bancos paginados KV+indexador DSA FP8 + 1 banco dedicado para a camada DSA do MTP, banco visual Pixtral e
 *   buffers scratch reutilizáveis), a arena compartilhada `ArenaPrefillMistral5HIP` (`~1.059 MiB`) e os planos de
 *   triagem da `lm_head` diretamente no Pool Host Unificado (`pool_host_unificado.h`: `UMA = 2 GB` + `90%` WDDM `Seg 3`
 *   no Windows / `90%` GTT no Linux), com guarda `contaminada` fail-loud contra falhas parciais e consulta de memória
 *   livre unificada (`consultar_memoria_livre_sessao_bytes()`);
 * - orquestrar a execução completa dos **44 blocos físicos** (`dimensoes_mistral5::BLOCOS_FISICOS`: `12 GDP_PURO`,
 *   `4 DENSA_PURA`, `20 GDP_MOE`, `8 DSA_MOE`) em `executar_passo_alvo` e da cabeça especulativa completa
 *   `mtp_layers.0` (fusão `mtp_linear` + DSA + Shortcut Latent-MoE + residual + `mtp_norm`, `depth = 3`) em
 *   `enfileirar_draft_mtp`.
 *
 * @package megakernel.host_win.mistral5
 * @llmdoc Os kernels compilam para `gfx1150`, `gfx1151` e `gfx1152` com `0 B/lane` de scratch e `0` spill.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <initializer_list>

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#endif

#include "../native/gfx1151/amostragem_espalhada_m16.h"
#include "../native/gfx1151/mistral5/cabeca_triagem_m5.h"
#include "../native/gfx1151/mistral5/dsa_m16.h"
#include "../native/gfx1151/mistral5/gdp_m16.h"
#include "../native/gfx1151/mistral5/gemv_m5.h"
#include "../native/gfx1151/mistral5/moe_latente_m16.h"
#include "../native/gfx1151/mistral5/prefill_wmma_m5.h"
#include "../native/gfx1151/mistral5/wide_residual_m16.h"
#include <filesystem>
#include <memory>
#include "../native/gfx1151/mistral5/npu_mistral5_e3.hip.h"
#include "../native/gfx1151/npu_e3/arbitro_npu_multiprocesso.h"
#include "../native/gfx1151/prefill_denso/envio_fluxo.h"
#include "../native/gfx1151/modelos/mistral5_nano.h"
#include "pool_host_unificado.h"
#include "carregador_pesos_mistral5.h"
#include "lookup_draft.h"

namespace megakernel::mistral5 {

/**
 * Inicializa as 3 trilhas `wide_residual[M, 3, 3072]` a partir de `tok_embeddings[tokens_ids[t]]`.
 *
 * @param embeddings [262144, 3072] BF16 tabela `tok_embeddings.weight`
 * @param tokens_ids [M] int32 IDs Tekken v15 dos tokens (validados pelo host em `[0, 262144)`)
 * @param wide_out [M, 3, 3072] BF16 saída com as 3 trilhas inicializadas iguais ao embedding
 * @param tokens quantidade M de tokens
 * @param emb_visao opcional tabela BF16 de embeddings Pixtral
 * @param visao_idx opcional `[M]` int32 índices visuais (`-1` para texto)
 * @return void
 * @llmdoc Grid: `(12, tokens)`, Block: `(256)` (`12 * 256 = 3072` dims), `0 B/lane` spill. Token fora da faixa
 *   escreve `NaN` (`0x7FC0u`) como barreira de segurança caso chamado diretamente sem o wrapper host.
 */
__global__ __launch_bounds__(256, 8)
void mistral5_embedding_wide_init_m16(
    const uint16_t* __restrict__ embeddings,
    const int32_t* __restrict__ tokens_ids,
    uint16_t* __restrict__ wide_out,
    uint32_t tokens,
    const uint16_t* __restrict__ emb_visao = nullptr,
    const int32_t* __restrict__ visao_idx = nullptr
) {
    const uint32_t t = blockIdx.y;
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    if (t >= tokens || d >= uint32_t(dimensoes_mistral5::OCULTO)) return;
    const int32_t v_idx = (emb_visao != nullptr && visao_idx != nullptr) ? visao_idx[t] : -1;
    uint16_t v;
    if (v_idx >= 0) {
        v = emb_visao[uint64_t(uint32_t(v_idx)) * uint64_t(dimensoes_mistral5::OCULTO) + d];
    } else {
        const int32_t tid_s = tokens_ids[t];
        v = (tid_s >= 0 && tid_s < dimensoes_mistral5::VOCABULARIO)
            ? embeddings[uint64_t(uint32_t(tid_s)) * uint64_t(dimensoes_mistral5::OCULTO) + d]
            : uint16_t(0x7FC0u);
    }
    uint16_t* dst = wide_out + uint64_t(t) * uint64_t(dimensoes_mistral5::WIDE_RESIDUAL_LARGURA);
    dst[d] = v;
    dst[uint64_t(dimensoes_mistral5::OCULTO) + d] = v;
    dst[2ull * uint64_t(dimensoes_mistral5::OCULTO) + d] = v;
}

/**
 * Monta em lote os vetores concatenados `[mtp_norm_e(emb_{p+1}) || mtp_norm_h(h_p)]` (`[n_pares, 6144]`) na ordem
 * oficial do `MistralLarge5MTPInputProjection` (`torch.cat((inputs_embeds, hidden_states), dim=-1)`) para
 * alimentar causalmente o banco KV da camada DSA do MTP (`IDX_DSA_MTP`) ou iniciar `enfileirar_draft_mtp`.
 *
 * @param oculto_anterior [3072] BF16 estado oculto final pós-norm do último token do passo anterior (se `tem_anterior=1`)
 * @param readout_passo [M, 3072] BF16 estados ocultos finais pós-norm dos tokens do passo atual
 * @param embeddings [262144, 3072] BF16 tabela `tok_embeddings.weight`
 * @param tokens_ids [M] int32 IDs dos tokens do passo atual (validados em `[0, 262144)`)
 * @param norm_h [3072] BF16 `mtp_norm_h.weight`
 * @param norm_e [3072] BF16 `mtp_norm_e.weight`
 * @param cat_out [n_pares, 6144] BF16 saída concatenada `[norm_e || norm_h]` para `mtp_linear`
 * @param n_pares quantidade de pares `(emb_{p+1}, h_p)` (`n_tokens` se `tem_anterior=1`, senão `n_tokens - 1`)
 * @param tem_anterior 1 se `oculto_anterior` contém o estado da posição `posicao_atual - 1`, 0 no primeiro passo
 * @param eps epsilon (`1e-5f`)
 * @param emb_visao opcional tabela BF16 de embeddings Pixtral
 * @param visao_idx opcional `[M]` int32 índices visuais
 * @return void
 * @llmdoc Grid: `(n_pares)`, Block: `(256)`, `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 8)
void mistral5_preparar_cat_mtp_m16(
    const uint16_t* __restrict__ oculto_anterior,
    const uint16_t* __restrict__ readout_passo,
    const uint16_t* __restrict__ embeddings,
    const int32_t* __restrict__ tokens_ids,
    const uint16_t* __restrict__ norm_h,
    const uint16_t* __restrict__ norm_e,
    uint16_t* __restrict__ cat_out,
    uint32_t n_pares,
    uint32_t tem_anterior,
    float eps,
    const uint16_t* __restrict__ emb_visao = nullptr,
    const int32_t* __restrict__ visao_idx = nullptr
) {
    const uint32_t p = blockIdx.x;
    if (p >= n_pares) return;
    constexpr uint32_t D = uint32_t(dimensoes_mistral5::OCULTO);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    const uint16_t* h_src = (tem_anterior && p == 0u)
        ? oculto_anterior
        : (readout_passo + uint64_t(p - tem_anterior) * D);
    const uint32_t idx_tok_e = tem_anterior ? p : (p + 1u);
    const int32_t v_idx = (emb_visao != nullptr && visao_idx != nullptr) ? visao_idx[idx_tok_e] : -1;
    const uint16_t* e_src = nullptr;
    if (v_idx >= 0) {
        e_src = emb_visao + uint64_t(uint32_t(v_idx)) * D;
    } else {
        const int32_t tok_id = tokens_ids[idx_tok_e];
        if (tok_id >= 0 && tok_id < dimensoes_mistral5::VOCABULARIO) {
            e_src = embeddings + uint64_t(uint32_t(tok_id)) * D;
        }
    }
    uint16_t* dst_e = cat_out + uint64_t(p) * (2ull * D);
    uint16_t* dst_h = dst_e + D;

    __shared__ float lds[8];
    float s2_h = 0.0f;
    for (uint32_t d = tid; d < D; d += 256u) {
        const float x = bf16_para_f32(h_src[d]);
        s2_h = fmaf(x, x, s2_h);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) s2_h += __shfl_xor(s2_h, off, 32);
    if (lane == 0u) lds[onda] = s2_h;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) lds[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();
    const float inv_h = lds[0];
    for (uint32_t d = tid; d < D; d += 256u) {
        dst_h[d] = f32_para_bf16(bf16_para_f32(h_src[d]) * inv_h * bf16_para_f32(norm_h[d]));
    }
    __syncthreads();

    float s2_e = 0.0f;
    for (uint32_t d = tid; d < D; d += 256u) {
        const float x = e_src ? bf16_para_f32(e_src[d]) : NAN;
        s2_e = fmaf(x, x, s2_e);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) s2_e += __shfl_xor(s2_e, off, 32);
    if (lane == 0u) lds[onda] = s2_e;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) lds[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();
    const float inv_e = lds[0];
    for (uint32_t d = tid; d < D; d += 256u) {
        const float x = e_src ? bf16_para_f32(e_src[d]) : NAN;
        dst_e[d] = f32_para_bf16(x * inv_e * bf16_para_f32(norm_e[d]));
    }
}

/**
 * RMSNorm sobre vetores `[M, D]` BF16 (`D` múltiplo de 256: `768` para `routed_expert_norm` ou `3072` para `norm`).
 *
 * @param entrada [M, D] BF16
 * @param peso [D] BF16
 * @param saida [M, D] BF16
 * @param tokens quantidade M
 * @param dim dimensão D (`768` ou `3072`)
 * @param eps epsilon (`1e-5f`)
 * @return void
 * @llmdoc Grid: `(tokens)`, Block: `(256)`, `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 8)
void mistral5_rmsnorm_vetor_m16(
    const uint16_t* entrada,
    const uint16_t* __restrict__ peso,
    uint16_t* saida,
    uint32_t tokens,
    uint32_t dim,
    float eps
) {
    const uint32_t t = blockIdx.x;
    if (t >= tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;
    const uint16_t* src = entrada + uint64_t(t) * dim;
    uint16_t* dst = saida + uint64_t(t) * dim;

    float s2 = 0.0f;
    for (uint32_t d = tid; d < dim; d += 256u) {
        const float x = bf16_para_f32(src[d]);
        s2 = fmaf(x, x, s2);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) s2 += __shfl_xor(s2, off, 32);
    __shared__ float lds[8];
    if (lane == 0u) lds[onda] = s2;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) lds[0] = rsqrtf(tot / float(dim) + eps);
    }
    __syncthreads();
    const float inv = lds[0];
    for (uint32_t d = tid; d < dim; d += 256u) {
        dst[d] = f32_para_bf16(bf16_para_f32(src[d]) * inv * bf16_para_f32(peso[d]));
    }
}

/**
 * Duas `RMSNorm` independentes sobre a mesma entrada `[M, D]` BF16 (`saida_a = RMSNorm(entrada) * peso_a` e
 * `saida_b = RMSNorm(entrada) * peso_b`), calculando `inv_rms` uma única vez por token.
 *
 * @param entrada [M, D] BF16 vetor de entrada compartilhado
 * @param peso_a [D] BF16 primeiro vetor de escala
 * @param saida_a [M, D] BF16 primeira saída normalizada
 * @param peso_b [D] BF16 segundo vetor de escala
 * @param saida_b [M, D] BF16 segunda saída normalizada
 * @param tokens quantidade M de tokens
 * @param dim dimensão D (múltiplo de 256, ex.: `3072`)
 * @param eps epsilon (`1e-5f`)
 * @return void
 * @llmdoc Grid: `(tokens)`, Block: `(256)`, `0 B/lane` spill. Bit-idêntico (`δ = 0`) a dois lançamentos de
 *   `mistral5_rmsnorm_vetor_m16`.
 */
__global__ __launch_bounds__(256, 8)
void mistral5_rmsnorm_duplo_m16(
    const uint16_t* __restrict__ entrada,
    const uint16_t* __restrict__ peso_a,
    uint16_t* __restrict__ saida_a,
    const uint16_t* __restrict__ peso_b,
    uint16_t* __restrict__ saida_b,
    uint32_t tokens,
    uint32_t dim,
    float eps
) {
    const uint32_t t = blockIdx.x;
    if (t >= tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;
    const uint64_t off = uint64_t(t) * dim;
    const uint16_t* src = entrada + off;
    uint16_t* dst_a = saida_a + off;
    uint16_t* dst_b = saida_b + off;

    float s2 = 0.0f;
    for (uint32_t d = tid; d < dim; d += 256u) {
        const float x = bf16_para_f32(src[d]);
        s2 = fmaf(x, x, s2);
    }
    #pragma unroll
    for (int off_w = 16; off_w >= 1; off_w >>= 1) s2 += __shfl_xor(s2, off_w, 32);
    __shared__ float lds[8];
    if (lane == 0u) lds[onda] = s2;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off_w = 4; off_w >= 1; off_w >>= 1) tot += __shfl_xor(tot, off_w, 32);
        if (lane == 0u) lds[0] = rsqrtf(tot / float(dim) + eps);
    }
    __syncthreads();
    const float inv = lds[0];
    for (uint32_t d = tid; d < dim; d += 256u) {
        const float xn = bf16_para_f32(src[d]) * inv;
        dst_a[d] = f32_para_bf16(xn * bf16_para_f32(peso_a[d]));
        dst_b[d] = f32_para_bf16(xn * bf16_para_f32(peso_b[d]));
    }
}

/**
 * LayerNorm completo (média + variância + `weight` + `bias`) sobre `[M, D]` BF16 para `attention.indexer.q_input_norm`.
 *
 * @param entrada [M, passo_entrada] BF16 (com `dim` colunas úteis por linha)
 * @param peso [D] BF16 `q_input_norm.weight`
 * @param bias [D] BF16 `q_input_norm.bias`
 * @param saida [M, D] BF16 saída normalizada para `indexer.wq_b`
 * @param tokens quantidade M
 * @param dim dimensão D (`3072`)
 * @param eps epsilon (`1e-6f`)
 * @param passo_entrada BF16 entre linhas de `entrada` (`0` = `dim`)
 * @return void
 * @llmdoc Grid: `(tokens)`, Block: `(256)`, `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 8)
void mistral5_layernorm_vetor_m16(
    const uint16_t* __restrict__ entrada,
    const uint16_t* __restrict__ peso,
    const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ saida,
    uint32_t tokens,
    uint32_t dim,
    float eps,
    uint32_t passo_entrada = 0u
) {
    const uint32_t t = blockIdx.x;
    if (t >= tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;
    const uint32_t passo_in = (passo_entrada != 0u) ? passo_entrada : dim;
    const uint16_t* src = entrada + uint64_t(t) * passo_in;
    uint16_t* dst = saida + uint64_t(t) * dim;

    float soma = 0.0f;
    for (uint32_t d = tid; d < dim; d += 256u) soma += bf16_para_f32(src[d]);
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) soma += __shfl_xor(soma, off, 32);
    __shared__ float lds[8];
    if (lane == 0u) lds[onda] = soma;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) lds[0] = tot / float(dim);
    }
    __syncthreads();
    const float media = lds[0];
    __syncthreads();

    float var = 0.0f;
    for (uint32_t d = tid; d < dim; d += 256u) {
        const float dif = bf16_para_f32(src[d]) - media;
        var = fmaf(dif, dif, var);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) var += __shfl_xor(var, off, 32);
    if (lane == 0u) lds[onda] = var;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) lds[0] = rsqrtf(tot / float(dim) + eps);
    }
    __syncthreads();
    const float inv = lds[0];
    for (uint32_t d = tid; d < dim; d += 256u) {
        const float n = (bf16_para_f32(src[d]) - media) * inv;
        dst[d] = f32_para_bf16(fmaf(n, bf16_para_f32(peso[d]), bf16_para_f32(bias[d])));
    }
}

/**
 * Soma residual BF16 (`s = bf16(a + b)`) fundida com `RMSNorm(s) * peso` num único lançamento para `mtp_layers.0`.
 *
 * @param a [tokens, dim] BF16 primeiro termo residual
 * @param b [tokens, dim] BF16 segundo termo residual
 * @param soma_saida [tokens, dim] BF16 saída opcional da soma residual antes da norma (pode ser alias de `a`/`b`, ou nullptr)
 * @param peso [dim] BF16 peso da RMSNorm
 * @param norm_saida [tokens, dim] BF16 saída normalizada (pode ser alias de `a`/`b` quando `soma_saida == nullptr`)
 * @param tokens quantidade M de tokens
 * @param dim dimensão D (`3072`)
 * @param eps epsilon (`1e-5f`)
 * @return void
 * @llmdoc Grid: `(tokens)`, Block: `(256)`, `0 B/lane` spill. Arredonda a soma para BF16 antes de acumular `s^2`,
 *   preservando igualdade bit a bit (`δ = 0`) com a soma residual BF16 seguida de `mistral5_rmsnorm_vetor_m16`.
 */
__global__ __launch_bounds__(256, 8)
void mistral5_somar_e_rmsnorm_m16(
    const uint16_t* a,
    const uint16_t* b,
    uint16_t* soma_saida,
    const uint16_t* __restrict__ peso,
    uint16_t* norm_saida,
    uint32_t tokens,
    uint32_t dim,
    float eps
) {
    const uint32_t t = blockIdx.x;
    if (t >= tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;
    const uint64_t off = uint64_t(t) * dim;
    const uint16_t* pa = a + off;
    const uint16_t* pb = b + off;
    uint16_t* ps = soma_saida ? (soma_saida + off) : nullptr;
    uint16_t* pn = norm_saida + off;

    float v_reg[12];
    float s2 = 0.0f;
    if (dim == uint32_t(dimensoes_mistral5::OCULTO)) {
        #pragma unroll
        for (uint32_t i = 0u; i < 12u; ++i) {
            const uint32_t d = tid + i * 256u;
            const uint16_t sb = f32_para_bf16(bf16_para_f32(pa[d]) + bf16_para_f32(pb[d]));
            if (ps) ps[d] = sb;
            const float x = bf16_para_f32(sb);
            v_reg[i] = x;
            s2 = fmaf(x, x, s2);
        }
    } else {
        for (uint32_t d = tid; d < dim; d += 256u) {
            const uint16_t sb = f32_para_bf16(bf16_para_f32(pa[d]) + bf16_para_f32(pb[d]));
            if (ps) ps[d] = sb;
            const float x = bf16_para_f32(sb);
            s2 = fmaf(x, x, s2);
        }
    }
    #pragma unroll
    for (int off_w = 16; off_w >= 1; off_w >>= 1) s2 += __shfl_xor(s2, off_w, 32);
    __shared__ float lds[8];
    if (lane == 0u) lds[onda] = s2;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off_w = 4; off_w >= 1; off_w >>= 1) tot += __shfl_xor(tot, off_w, 32);
        if (lane == 0u) lds[0] = rsqrtf(tot / float(dim) + eps);
    }
    __syncthreads();
    const float inv = lds[0];
    if (dim == uint32_t(dimensoes_mistral5::OCULTO)) {
        #pragma unroll
        for (uint32_t i = 0u; i < 12u; ++i) {
            const uint32_t d = tid + i * 256u;
            pn[d] = f32_para_bf16(v_reg[i] * inv * bf16_para_f32(peso[d]));
        }
    } else {
        for (uint32_t d = tid; d < dim; d += 256u) {
            const float x = bf16_para_f32(ps ? ps[d] : f32_para_bf16(bf16_para_f32(pa[d]) + bf16_para_f32(pb[d])));
            pn[d] = f32_para_bf16(x * inv * bf16_para_f32(peso[d]));
        }
    }
}

/**
 * Projeção INT8 por canal vetorizada (`v_perm_b32` + `v_dot2_f32_f16`) da cabeça `lm_head` (`[262144, 3072]`, `768 MiB`)
 * para `--fast`, com rajada de 6 `global_load_b128` não-temporais por linha, leiaute LDS sem conflito de bancos
 * (`par_lds_gemv_m5`) e ocupação máxima de `16` waves/SIMD (`0 B/lane` spill, `δ = 0`).
 *
 * @tparam TM número de tokens simultâneos (`1` ou `4`)
 * @param x [tokens, 3072] BF16 estados ocultos finais pós-norm
 * @param lm_i8 [262144, 3072] int8 matriz `output.weight` quantizada por canal
 * @param lm_esc [262144] FP32 escalas por token do vocabulário
 * @param logits [tokens, 262144] FP32 saída
 * @param tokens quantidade efetiva de tokens (`1..TM`)
 * @return void
 * @llmdoc Grid: `(262144 / 64)`, Block: `(256)` (`8` waves32 × `8` linhas intercaladas/onda = `64` linhas/CTA).
 */
/** Mapa por linha para `lm_head` inteira mista: grava `262.144` logits só onde há `top_p`/`top_k` e reduz as demais inline. */
struct MapaCabecaInteiraM5 {
    uint32_t masc_corte;    ///< bit `m` = 1 se a linha `m` exige logits completos na DRAM (`corta_vocabulario`)
    uint8_t idx_corte[16];  ///< índice compactado `0..m_corte-1` em `logits` para linhas com `masc_corte`
};

/**
 * Pré-converte e embaralha (`par_lds_gemv_m5`) os tokens `8..tokens-1` em FP16 para `mistral5_gemv_lm_head_int8_m16<16>`,
 * mantendo o uso de LDS em `48 KiB <= 64 KiB` enquanto os tokens excedentes (`<= 48 KiB`) residem 100% na L0/L1/L2.
 *
 * @param x `[tokens, 3072]` BF16 estados ocultos pós-norm
 * @param xf16_swizzled `[16, 1536]` U32 pares FP16 no leiaute `par_lds_gemv_m5`
 * @param tokens quantidade total de tokens (`9..16`)
 * @return void
 * @llmdoc Grid: `(8)`, Block: `(256)`, `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 8)
void mistral5_preparar_xf16_lm_head_m16(
    const uint16_t* __restrict__ x,
    uint32_t* __restrict__ xf16_swizzled,
    uint32_t tokens
) {
    constexpr uint32_t K = uint32_t(dimensoes_mistral5::OCULTO);
    constexpr uint32_t K_PARES = K >> 1;
    const uint32_t m = 8u + blockIdx.x;
    if (m >= tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t* xp = reinterpret_cast<const uint32_t*>(x + uint64_t(m) * K);
    uint32_t* dst = xf16_swizzled + uint64_t(m) * K_PARES;
    #pragma unroll
    for (uint32_t p = 0u; p < 6u; ++p) {
        const uint32_t ip = tid + p * 256u;
        dst[par_lds_gemv_m5(ip)] = par_bf16_para_par_f16(xp[ip]);
    }
}

/**
 * Finaliza a cabeça mista (`corta_vocabulario` + linhas gulosas/temperatura direta), mesclando os tokens sorteados das
 * linhas com corte e o `argmax`/Gumbel-Max inline das linhas sem corte e zerando os acumuladores atômicos.
 *
 * @param tokens total de linhas do passo (`1..16`)
 * @param mapa máscara e índices compactados das linhas com corte
 * @param tokens_corte `[m_corte]` tokens produzidos por `lancar_sorteio`
 * @param melhor_direto `[16]` acumulador `atomicMax` das linhas sem corte (zerado ao sair)
 * @param nfin_direto `[16]` flag `atomicOr` de não-finito das linhas sem corte (zerado ao sair)
 * @param token_out destino final dos tokens
 * @param destino_mapa mapa opcional de posições em `token_out`
 * @return void
 * @llmdoc Grid: `(1)`, Block: `(32)`, `0 B/lane` spill.
 */
__global__ __launch_bounds__(32, 1)
void mistral5_finalizar_cabeca_mista_m16(
    uint32_t tokens,
    MapaCabecaInteiraM5 mapa,
    const int32_t* __restrict__ tokens_corte,
    unsigned long long* __restrict__ melhor_direto,
    int32_t* __restrict__ nfin_direto,
    int32_t* __restrict__ token_out,
    MapaDestinoTokenM5 destino_mapa = {}
) {
    const uint32_t m = threadIdx.x;
    if (m >= 16u) return;
    if (m < tokens) {
        int32_t tok = -1;
        if ((mapa.masc_corte & (1u << m)) != 0u) {
            uint32_t ic = 0u;
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                if (m == j) ic = uint32_t(mapa.idx_corte[j]);
            }
            tok = tokens_corte[ic];
        } else {
            const int32_t nf = nfin_direto[m];
            const unsigned long long best = melhor_direto[m];
            if (nf == 0 && best != 0ull) {
                tok = int32_t(~uint32_t(best) & (uint32_t(dimensoes_mistral5::VOCABULARIO) - 1u));
            }
        }
        uint32_t dst = m;
        if (destino_mapa.ativo != 0u) {
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                if (m == j) dst = uint32_t(destino_mapa.pos[j]);
            }
        }
        token_out[dst] = tok;
    }
    if (melhor_direto != nullptr) melhor_direto[m] = 0ull;
    if (nfin_direto != nullptr) nfin_direto[m] = 0;
}

/**
 * Projeção INT8 por canal vetorizada (`v_perm_b32` + `v_dot2_f32_f16`) da cabeça `lm_head` (`[262144, 3072]`, `768 MiB`)
 * para `--fast`, estendida a `TM ∈ {1, 4, 8, 16}` (`1,0×` leitura da `lm_head`, `<= 48 KiB` LDS, `0 B/lane` spill, `δ = 0`),
 * com redução inline opcional para linhas gulosas/sem corte em lotes mistos.
 *
 * @tparam TM número máximo de tokens simultâneos (`1`, `4`, `8` ou `16`)
 * @param x `[tokens, 3072]` BF16 estados ocultos finais pós-norm
 * @param lm_i8 `[262144, 3072]` int8 matriz `output.weight` quantizada por canal
 * @param lm_esc `[262144]` FP32 escalas por token do vocabulário
 * @param logits `[m_corte, 262144]` FP32 saída apenas para linhas marcadas em `mapa.masc_corte`
 * @param tokens quantidade efetiva de tokens (`1..TM`)
 * @param xf16_extra `[16, 1536]` U32 pares FP16 pré-embaralhados para `m >= 8` quando `TM == 16`
 * @param mapa máscara das linhas que gravam logits completos (`0xFFFFu` grava todas em `0..tokens-1`)
 * @param linhas parâmetros Gumbel-Max das linhas para redução inline das linhas fora de `mapa.masc_corte`
 * @param melhor_direto `[16]` acumulador `atomicMax` das linhas reduzidas inline (ou nullptr)
 * @param nfin_direto `[16]` detector de não-finito das linhas reduzidas inline (ou nullptr)
 * @return void
 * @llmdoc Grid: `(262144 / 64)`, Block: `(256)` (`8` waves32 × `8` linhas intercaladas/onda = `64` linhas/CTA).
 */
template <int TM>
__global__ __launch_bounds__(256, 2)
void mistral5_gemv_lm_head_int8_m16(
    const uint16_t* __restrict__ x,
    const int8_t* __restrict__ lm_i8,
    const float* __restrict__ lm_esc,
    float* __restrict__ logits,
    uint32_t tokens,
    const uint32_t* __restrict__ xf16_extra = nullptr,
    MapaCabecaInteiraM5 mapa = {0xFFFFu, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}},
    amostragem::LinhasSorteio linhas = {},
    unsigned long long* __restrict__ melhor_direto = nullptr,
    int32_t* __restrict__ nfin_direto = nullptr
) {
    static_assert(TM == 1 || TM == 4 || TM == 8 || TM == 16, "mistral5_gemv_lm_head_int8_m16: TM must be 1, 4, 8 or 16");
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;
    constexpr uint32_t K = uint32_t(dimensoes_mistral5::OCULTO);
    constexpr uint32_t K_PARES = K >> 1;      // 1536 pares FP16
    constexpr uint32_t BLOCOS = K >> 9;       // 6 passos de 32 × 16 int8 = 3072
    constexpr int TM_LDS = (TM > 8) ? 8 : TM;
    static_assert(uint32_t(dimensoes_mistral5::VOCABULARIO) % 64u == 0u, "VOCABULARIO must be a multiple of 64");

    alignas(16) __shared__ uint32_t lds_x_f16[TM_LDS][K_PARES];
    #pragma unroll
    for (int m = 0; m < TM_LDS; ++m) {
        if (uint32_t(m) < tokens) {
            const uint32_t* xp = reinterpret_cast<const uint32_t*>(x + uint64_t(m) * K);
            #pragma unroll
            for (uint32_t p = 0u; p < BLOCOS; ++p) {
                const uint32_t ip = tid + p * 256u;
                lds_x_f16[m][par_lds_gemv_m5(ip)] = par_bf16_para_par_f16(xp[ip]);
            }
        }
    }
    barreira_lds_m5();

    const uint32_t gira = ((lane >> 2) & 3u) * 4u;
    const uint32_t lds0 = (lane >> 1) * 16u + (((lane & 1u) * 8u + gira) & 12u);
    const uint32_t lds1 = (lane >> 1) * 16u + (((lane & 1u) * 8u + 4u + gira) & 12u);

    const amostragem::SorteioDaLinha sorteio_via = linhas.sorteio((lane < tokens) ? lane : 0u);
    unsigned long long melhor_via = 0ull;
    uint32_t nfin_via = 0u;

    const uint32_t linha_base = blockIdx.x * 64u + onda;
    #pragma nounroll
    for (uint32_t rep = 0u; rep < 8u; ++rep) {
        const uint32_t linha = linha_base + rep * 8u;
        const int8_t* wl = lm_i8 + uint64_t(linha) * K;
        const float es = lm_esc[linha];

        float acc[TM];
        #pragma unroll
        for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

        if constexpr (TM <= 8) {
            uint4 w[BLOCOS];
            #pragma unroll
            for (uint32_t p = 0u; p < BLOCOS; ++p) {
                w[p] = carregar_peso_nt(wl + (p * 32u + lane) * 16u);
            }
            #pragma unroll
            for (uint32_t p = 0u; p < BLOCOS; ++p) {
                #pragma unroll
                for (int m = 0; m < TM; ++m) {
                    if (uint32_t(m) < tokens) {
                        uint4 x2[2];
                        x2[0] = *reinterpret_cast<const uint4*>(lds_x_f16[m] + p * 256u + lds0);
                        x2[1] = *reinterpret_cast<const uint4*>(lds_x_f16[m] + p * 256u + lds1);
                        acc[m] = fixar_vgpr_m5(acc[m] + dot16_int8_f16_fast(w[p], x2));
                    }
                }
            }
        } else {
            #pragma unroll 2
            for (uint32_t p = 0u; p < BLOCOS; ++p) {
                const uint4 wp = carregar_peso_nt(wl + (p * 32u + lane) * 16u);
                #pragma unroll
                for (int m = 0; m < TM; ++m) {
                    if (uint32_t(m) < tokens) {
                        const uint32_t* base_m = (m < TM_LDS) ? lds_x_f16[m] : (xf16_extra + uint64_t(m) * K_PARES);
                        uint4 x2[2];
                        x2[0] = *reinterpret_cast<const uint4*>(base_m + p * 256u + lds0);
                        x2[1] = *reinterpret_cast<const uint4*>(base_m + p * 256u + lds1);
                        acc[m] = fixar_vgpr_m5(acc[m] + dot16_int8_f16_fast(wp, x2));
                    }
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (uint32_t(m) >= tokens) break;
            float a = acc[m];
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) a += __shfl_xor(a, off, 32);
            const float logit = a * es;
            if ((mapa.masc_corte & (1u << uint32_t(m))) != 0u) {
                if (lane == 0u) {
                    logits[uint64_t(mapa.idx_corte[m]) * uint64_t(dimensoes_mistral5::VOCABULARIO) + linha] = logit;
                }
            } else if (melhor_direto != nullptr) {
                const float l0 = __shfl(logit, 0, 32);
                if (lane == uint32_t(m)) {
                    const float pts = amostragem::pontos_sorteio(
                        sorteio_via, l0, amostragem::ruido_sorteio(sorteio_via, linha));
                    if (!isfinite(pts)) {
                        nfin_via = 1u;
                    } else {
                        const float pn = (pts == 0.0f) ? 0.0f : pts;
                        const uint32_t u = __float_as_uint(pn);
                        const uint32_t ch = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
                        const unsigned long long cand =
                            (static_cast<unsigned long long>(ch) << 32) | static_cast<unsigned long long>(~linha);
                        if (cand > melhor_via) melhor_via = cand;
                    }
                }
            }
        }
    }

    if (melhor_direto != nullptr) {
        barreira_lds_m5();
        auto* lds_melhor = reinterpret_cast<unsigned long long (*)[16]>(&lds_x_f16[0][0]);
        if (lane < uint32_t(TM)) {
            lds_melhor[onda][lane] = melhor_via;
            if (nfin_via != 0u && nfin_direto != nullptr) atomicOr(&nfin_direto[lane], 1);
        }
        barreira_lds_m5();
        if (tid < tokens && ((mapa.masc_corte & (1u << tid)) == 0u)) {
            unsigned long long best = 0ull;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                const unsigned long long v = lds_melhor[w][tid];
                if (v > best) best = v;
            }
            if (best != 0ull) atomicMax(&melhor_direto[tid], best);
        }
    }
}

/**
 * Projeção BF16 exata vetorizada 128-bit da cabeça de vocabulário `lm_head` (`[262144, 3072]`) estendida a
 * `TM ∈ {1, 4, 8, 16}` (`1,0×` leitura da `lm_head`, `<= 48 KiB` LDS, `0 B/lane` spill, `δ = 0`), com redução inline
 * opcional para linhas sem `corta_vocabulario`.
 *
 * @tparam TM número máximo de tokens simultâneos (`1`, `4`, `8` ou `16`)
 * @param x `[tokens, 3072]` BF16 estados ocultos finais pós-norm
 * @param lm_head `[262144, 3072]` BF16 matriz `output.weight`
 * @param logits `[m_corte, 262144]` FP32 saída para linhas em `mapa.masc_corte`
 * @param tokens quantidade efetiva de tokens (`1..TM`)
 * @param mapa máscara das linhas que gravam logits completos
 * @param linhas parâmetros Gumbel-Max das linhas para redução inline
 * @param melhor_direto `[16]` acumulador `atomicMax` das linhas reduzidas inline (ou nullptr)
 * @param nfin_direto `[16]` detector de não-finito das linhas reduzidas inline (ou nullptr)
 * @return void
 * @llmdoc Grid: `(262144 / 64)`, Block: `(256)`, `0 B/lane` spill.
 */
template <int TM>
__global__ __launch_bounds__(256, 2)
void mistral5_gemv_bf16_m16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ lm_head,
    float* __restrict__ logits,
    uint32_t tokens,
    MapaCabecaInteiraM5 mapa = {0xFFFFu, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}},
    amostragem::LinhasSorteio linhas = {},
    unsigned long long* __restrict__ melhor_direto = nullptr,
    int32_t* __restrict__ nfin_direto = nullptr
) {
    static_assert(TM == 1 || TM == 4 || TM == 8 || TM == 16, "mistral5_gemv_bf16_m16: TM must be 1, 4, 8 or 16");
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;
    constexpr uint32_t K = uint32_t(dimensoes_mistral5::OCULTO);
    constexpr uint32_t K8 = K >> 3;  // 384 uint4 por vetor
    constexpr int TM_LDS = (TM > 8) ? 8 : TM;

    alignas(16) __shared__ uint16_t lds_x[TM_LDS][K];
    #pragma unroll
    for (int m = 0; m < TM_LDS; ++m) {
        if (uint32_t(m) < tokens) {
            const uint4* src4 = reinterpret_cast<const uint4*>(x + uint64_t(m) * K);
            uint4* dst4 = reinterpret_cast<uint4*>(lds_x[m]);
            for (uint32_t i = tid; i < K8; i += 256u) dst4[i] = src4[i];
        }
    }
    __syncthreads();

    const amostragem::SorteioDaLinha sorteio_via = linhas.sorteio((lane < tokens) ? lane : 0u);
    unsigned long long melhor_via = 0ull;
    uint32_t nfin_via = 0u;

    const uint32_t linha_base = blockIdx.x * 64u + onda;
    for (uint32_t rep = 0; rep < 8u; ++rep) {
        const uint32_t linha = linha_base + rep * 8u;
        if (linha >= uint32_t(dimensoes_mistral5::VOCABULARIO)) break;

        const uint4* wl4 = reinterpret_cast<const uint4*>(lm_head + uint64_t(linha) * K);
        float acc[TM];
        #pragma unroll
        for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

        for (uint32_t c8 = lane; c8 < K8; c8 += 32u) {
            const uint4 w4 = wl4[c8];
            const uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                if (uint32_t(m) < tokens) {
                    const uint4* base_x4 = (m < TM_LDS)
                        ? reinterpret_cast<const uint4*>(lds_x[m])
                        : reinterpret_cast<const uint4*>(x + uint64_t(m) * K);
                    const uint4 xv = base_x4[c8];
                    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
                    float s = acc[m];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        s = fmaf(bf16_para_f32(uint16_t(ww[q] & 0xFFFFu)), bf16_para_f32(uint16_t(xw[q] & 0xFFFFu)), s);
                        s = fmaf(bf16_para_f32(uint16_t(ww[q] >> 16)), bf16_para_f32(uint16_t(xw[q] >> 16)), s);
                    }
                    acc[m] = fixar_vgpr_m5(s);
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (uint32_t(m) >= tokens) break;
            float a = acc[m];
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) a += __shfl_xor(a, off, 32);
            if ((mapa.masc_corte & (1u << uint32_t(m))) != 0u) {
                if (lane == 0u) {
                    logits[uint64_t(mapa.idx_corte[m]) * uint64_t(dimensoes_mistral5::VOCABULARIO) + linha] = a;
                }
            } else if (melhor_direto != nullptr) {
                const float l0 = __shfl(a, 0, 32);
                if (lane == uint32_t(m)) {
                    const float pts = amostragem::pontos_sorteio(
                        sorteio_via, l0, amostragem::ruido_sorteio(sorteio_via, linha));
                    if (!isfinite(pts)) {
                        nfin_via = 1u;
                    } else {
                        const float pn = (pts == 0.0f) ? 0.0f : pts;
                        const uint32_t u = __float_as_uint(pn);
                        const uint32_t ch = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
                        const unsigned long long cand =
                            (static_cast<unsigned long long>(ch) << 32) | static_cast<unsigned long long>(~linha);
                        if (cand > melhor_via) melhor_via = cand;
                    }
                }
            }
        }
    }

    if (melhor_direto != nullptr) {
        __syncthreads();
        auto* lds_melhor = reinterpret_cast<unsigned long long (*)[16]>(&lds_x[0][0]);
        if (lane < uint32_t(TM)) {
            lds_melhor[onda][lane] = melhor_via;
            if (nfin_via != 0u && nfin_direto != nullptr) atomicOr(&nfin_direto[lane], 1);
        }
        __syncthreads();
        if (tid < tokens && ((mapa.masc_corte & (1u << tid)) == 0u)) {
            unsigned long long best = 0ull;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                const unsigned long long v = lds_melhor[w][tid];
                if (v > best) best = v;
            }
            if (best != 0ull) atomicMax(&melhor_direto[tid], best);
        }
    }
}

/** Argumentos para leitura final `wide_residual_ler_rmsnorm` com publicação simultânea nos buffers por vaga (`P3`). */
struct ArgsReadoutVagasM5 {
    uint16_t* readout_vaga[4];
    int32_t* tok_vaga[4];
    const int32_t* tokens_passo;
    uint32_t linha_ini[4];
    uint32_t num_vagas;
};

/**
 * Leitura final pós-norm (`wide_residual_ler + RMSNorm`) do tronco, gravando simultaneamente na arena de passo
 * (`saida_passo`, consumida pela `lm_head`) e no buffer persistente `Segment 0` de cada vaga (`readout_vaga[v]` +
 * `tok_vaga[v]`), tornando cada passo adiantado 100% autocontido (`0 ULP`, `0 B/lane` spill).
 *
 * @llmdoc Grid: `(tokens)`, Block: `(256)`.
 */
__global__ __launch_bounds__(256, 8)
void wide_residual_ler_rmsnorm_vagas_m16(
    const uint16_t* __restrict__ estado_res,
    const uint16_t* __restrict__ read_logit,
    const uint16_t* __restrict__ peso_norm,
    uint16_t* __restrict__ saida_passo,
    ArgsReadoutVagasM5 args,
    uint32_t tokens,
    float eps
) {
    const uint32_t tok = blockIdx.x;
    if (tok >= tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    uint32_t v_idx = 0u;
    #pragma unroll
    for (uint32_t j = 1u; j < 4u; ++j) {
        if (j < args.num_vagas && tok >= args.linha_ini[j]) v_idx = j;
    }
    uint16_t* base_vaga = args.readout_vaga[0];
    int32_t* dst_tok = args.tok_vaga[0];
    uint32_t lin0 = args.linha_ini[0];
    #pragma unroll
    for (uint32_t j = 1u; j < 4u; ++j) {
        if (v_idx == j) {
            base_vaga = args.readout_vaga[j];
            dst_tok = args.tok_vaga[j];
            lin0 = args.linha_ini[j];
        }
    }
    const uint32_t tok_loc = tok - lin0;
    if (tid == 0u && dst_tok != nullptr && args.tokens_passo != nullptr) {
        dst_tok[tok_loc] = args.tokens_passo[tok];
    }

    const float a0 = peso_leitura_m5(read_logit[0]);
    const float a1 = peso_leitura_m5(read_logit[1]);
    const float a2 = peso_leitura_m5(read_logit[2]);

    constexpr int OC = dimensoes_mistral5::OCULTO;
    constexpr int PASSOS = OC / 256;
    const uint16_t* r0 = estado_res + uint64_t(tok) * uint64_t(3 * OC);
    const uint16_t* r1 = r0 + OC;
    const uint16_t* r2 = r1 + OC;

    uint32_t cru[PASSOS][4];
    #pragma unroll
    for (int p = 0; p < PASSOS; ++p) {
        const uint32_t col = tid + uint32_t(p * 256);
        cru[p][0] = palavra_bf16_m5(r0, col);
        cru[p][1] = palavra_bf16_m5(r1, col);
        cru[p][2] = palavra_bf16_m5(r2, col);
        cru[p][3] = palavra_bf16_m5(peso_norm, col);
    }
    float vals[PASSOS];
    float soma2 = 0.0f;
    #pragma unroll
    for (int p = 0; p < PASSOS; ++p) {
        const uint32_t col = tid + uint32_t(p * 256);
        const float val = misturar_streams_m5(
            a0, metade_bf16_m5(cru[p][0], r0, col),
            a1, metade_bf16_m5(cru[p][1], r1, col),
            a2, metade_bf16_m5(cru[p][2], r2, col));
        vals[p] = val;
        soma2 = fmaf(val, val, soma2);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) soma2 += __shfl_xor(soma2, off, 32);
    __shared__ float lds_soma[8];
    if (lane == 0u) lds_soma[onda] = soma2;
    barreira_lds_m5();
    if (onda == 0u) {
        float t = (lane < 8u) ? lds_soma[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) t += __shfl_xor(t, off, 32);
        if (lane == 0u) lds_soma[0] = rsqrtf(t / float(OC) + eps);
    }
    barreira_lds_m5();
    const float inv_rms = lds_soma[0];

    uint16_t* dst_p = saida_passo + uint64_t(tok) * uint64_t(OC);
    uint16_t* dst_v = (base_vaga != nullptr) ? (base_vaga + uint64_t(tok_loc) * uint64_t(OC)) : nullptr;
    #pragma unroll
    for (int p = 0; p < PASSOS; ++p) {
        const uint32_t col = tid + uint32_t(p * 256);
        const float w = metade_bf16_m5(cru[p][3], peso_norm, col);
        const uint16_t y = f32_para_bf16(vals[p] * inv_rms * w);
        dst_p[col] = y;
        if (dst_v != nullptr && dst_v != dst_p) dst_v[col] = y;
    }
}

/** Argumentos para preparar `[mtp_norm_e(emb) || mtp_norm_h(h)]` em lote entre `m_d <= 4` vagas no draft MTP (`P0.3`). */
struct ArgsCatMTPDraftLoteM5 {
    const uint16_t* h_src[4];
    uint32_t pos_tok[4];
    uint32_t m_d;
};

/**
 * Monta `[mtp_norm_e(emb_{pos_tok[r]}) || mtp_norm_h(h_src[r])]` para `m_d <= 4` vagas simultâneas num único lançamento
 * durante o draft `mtp_layers.0` em lote (`0 ULP` idêntico a `mistral5_preparar_cat_mtp_m16`, `0 B/lane` spill).
 *
 * @llmdoc Grid: `(m_d)`, Block: `(256)`.
 */
__global__ __launch_bounds__(256, 8)
void mistral5_preparar_cat_mtp_draft_lote_m16(
    ArgsCatMTPDraftLoteM5 args,
    const uint16_t* __restrict__ embeddings,
    const int32_t* __restrict__ tokens_passo,
    const uint16_t* __restrict__ norm_h,
    const uint16_t* __restrict__ norm_e,
    uint16_t* __restrict__ cat_out,
    float eps
) {
    const uint32_t r = blockIdx.x;
    if (r >= args.m_d) return;
    constexpr uint32_t D = uint32_t(dimensoes_mistral5::OCULTO);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    const uint16_t* h_src = args.h_src[0];
    uint32_t pos_tok = args.pos_tok[0];
    #pragma unroll
    for (uint32_t j = 1u; j < 4u; ++j) {
        if (r == j) {
            h_src = args.h_src[j];
            pos_tok = args.pos_tok[j];
        }
    }
    const int32_t tok_id = tokens_passo[pos_tok];
    const uint16_t* e_src = (tok_id >= 0 && tok_id < dimensoes_mistral5::VOCABULARIO)
        ? (embeddings + uint64_t(uint32_t(tok_id)) * D)
        : nullptr;
    uint16_t* dst_e = cat_out + uint64_t(r) * (2ull * D);
    uint16_t* dst_h = dst_e + D;

    __shared__ float lds[8];
    float s2_h = 0.0f;
    for (uint32_t d = tid; d < D; d += 256u) {
        const float x = bf16_para_f32(h_src[d]);
        s2_h = fmaf(x, x, s2_h);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) s2_h += __shfl_xor(s2_h, off, 32);
    if (lane == 0u) lds[onda] = s2_h;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) lds[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();
    const float inv_h = lds[0];
    for (uint32_t d = tid; d < D; d += 256u) {
        dst_h[d] = f32_para_bf16(bf16_para_f32(h_src[d]) * inv_h * bf16_para_f32(norm_h[d]));
    }
    __syncthreads();

    float s2_e = 0.0f;
    for (uint32_t d = tid; d < D; d += 256u) {
        const float x = e_src ? bf16_para_f32(e_src[d]) : NAN;
        s2_e = fmaf(x, x, s2_e);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) s2_e += __shfl_xor(s2_e, off, 32);
    if (lane == 0u) lds[onda] = s2_e;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) lds[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();
    const float inv_e = lds[0];
    for (uint32_t d = tid; d < D; d += 256u) {
        const float x = e_src ? bf16_para_f32(e_src[d]) : NAN;
        dst_e[d] = f32_para_bf16(x * inv_e * bf16_para_f32(norm_e[d]));
    }
}

/** Destinos por vaga para a norma final `mtp_norm` do draft `mtp_layers.0` em lote (`P0.3`). */
struct ArgsRes2MTPLoteM5 {
    uint16_t* dst_mtp_h[4];
    uint32_t m_d;
};

/**
 * Soma residual final + `mtp_norm` de `mtp_layers.0` em lote (`m_d <= 4`), gravando tanto no buffer contíguo `norm_lote`
 * (para a `lm_head` de draft) quanto em `vaga->buf_mtp_h` de cada vaga ativa (`0 ULP`, `0 B/lane` spill).
 *
 * @llmdoc Grid: `(m_d)`, Block: `(256)`.
 */
__global__ __launch_bounds__(256, 8)
void mistral5_somar_e_rmsnorm_mtp_lote_m16(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    const uint16_t* __restrict__ peso,
    uint16_t* __restrict__ norm_lote,
    ArgsRes2MTPLoteM5 args,
    float eps
) {
    const uint32_t r = blockIdx.x;
    if (r >= args.m_d) return;
    constexpr uint32_t D = uint32_t(dimensoes_mistral5::OCULTO);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;
    const uint64_t off = uint64_t(r) * D;
    const uint16_t* pa = a + off;
    const uint16_t* pb = b + off;
    uint16_t* pn = norm_lote + off;
    uint16_t* pv = args.dst_mtp_h[0];
    #pragma unroll
    for (uint32_t j = 1u; j < 4u; ++j) {
        if (r == j) pv = args.dst_mtp_h[j];
    }

    float v_reg[12];
    float s2 = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 12u; ++i) {
        const uint32_t d = tid + i * 256u;
        const uint16_t sb = f32_para_bf16(bf16_para_f32(pa[d]) + bf16_para_f32(pb[d]));
        const float x = bf16_para_f32(sb);
        v_reg[i] = x;
        s2 = fmaf(x, x, s2);
    }
    #pragma unroll
    for (int off_w = 16; off_w >= 1; off_w >>= 1) s2 += __shfl_xor(s2, off_w, 32);
    __shared__ float lds[8];
    if (lane == 0u) lds[onda] = s2;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off_w = 4; off_w >= 1; off_w >>= 1) tot += __shfl_xor(tot, off_w, 32);
        if (lane == 0u) lds[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();
    const float inv = lds[0];
    #pragma unroll
    for (uint32_t i = 0u; i < 12u; ++i) {
        const uint32_t d = tid + i * 256u;
        const uint16_t y = f32_para_bf16(v_reg[i] * inv * bf16_para_f32(peso[d]));
        pn[d] = y;
        if (pv != nullptr) pv[d] = y;
    }
}

/** Descritor multi-vaga (`1..4` vagas) para vetorizar `encerrar_passo` sem laços seriais de micro-kernels (`P3.2`). */
struct DescritorEncerrarM5 {
    uint16_t* oculto_vaga[4];
    const uint16_t* readout_vaga[4];
    const int32_t* tokens_vaga[4];
    const uint16_t* visao_emb[4];
    const int32_t* visao_idx[4];
    uint32_t par_ini[4];
    uint32_t aceitos[4];
    uint8_t tem_anterior[4];
    uint32_t num_vagas;
    uint32_t vagas_com_pares;
    uint32_t total_pares;
};

/**
 * Monta em um único lançamento todos os `total_pares` vetores `[mtp_norm_e || mtp_norm_h]` de `1..4` vagas em `encerrar_passo`.
 *
 * @llmdoc Grid: `(total_pares)`, Block: `(256)`, `0 B/lane` spill, `0 ULP`.
 */
__global__ __launch_bounds__(256, 8)
void mistral5_preparar_cat_encerrar_m16(
    DescritorEncerrarM5 desc,
    const uint16_t* __restrict__ embeddings,
    const uint16_t* __restrict__ norm_h,
    const uint16_t* __restrict__ norm_e,
    uint16_t* __restrict__ cat_out,
    float eps
) {
    const uint32_t p_glob = blockIdx.x;
    if (p_glob >= desc.total_pares) return;
    constexpr uint32_t D = uint32_t(dimensoes_mistral5::OCULTO);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    uint32_t v = 0u;
    #pragma unroll
    for (uint32_t j = 1u; j < 4u; ++j) {
        if (j < desc.vagas_com_pares && p_glob >= desc.par_ini[j]) v = j;
    }
    const uint16_t* oculto_ant = desc.oculto_vaga[0];
    const uint16_t* readout = desc.readout_vaga[0];
    const int32_t* tokens_ids = desc.tokens_vaga[0];
    const uint16_t* emb_visao = desc.visao_emb[0];
    const int32_t* visao_idx = desc.visao_idx[0];
    uint32_t p0 = desc.par_ini[0];
    uint32_t tem_ant = uint32_t(desc.tem_anterior[0]);
    #pragma unroll
    for (uint32_t j = 1u; j < 4u; ++j) {
        if (v == j) {
            oculto_ant = desc.oculto_vaga[j];
            readout = desc.readout_vaga[j];
            tokens_ids = desc.tokens_vaga[j];
            emb_visao = desc.visao_emb[j];
            visao_idx = desc.visao_idx[j];
            p0 = desc.par_ini[j];
            tem_ant = uint32_t(desc.tem_anterior[j]);
        }
    }
    const uint32_t p = p_glob - p0;
    const uint16_t* h_src = (tem_ant != 0u && p == 0u)
        ? oculto_ant
        : (readout + uint64_t(p - tem_ant) * D);
    const uint32_t idx_tok_e = (tem_ant != 0u) ? p : (p + 1u);
    const int32_t v_idx = (emb_visao != nullptr && visao_idx != nullptr) ? visao_idx[idx_tok_e] : -1;
    const uint16_t* e_src = nullptr;
    if (v_idx >= 0) {
        e_src = emb_visao + uint64_t(uint32_t(v_idx)) * D;
    } else {
        const int32_t tok_id = tokens_ids[idx_tok_e];
        if (tok_id >= 0 && tok_id < dimensoes_mistral5::VOCABULARIO) {
            e_src = embeddings + uint64_t(uint32_t(tok_id)) * D;
        }
    }
    uint16_t* dst_e = cat_out + uint64_t(p_glob) * (2ull * D);
    uint16_t* dst_h = dst_e + D;

    __shared__ float lds[8];
    float s2_h = 0.0f;
    for (uint32_t d = tid; d < D; d += 256u) {
        const float x = bf16_para_f32(h_src[d]);
        s2_h = fmaf(x, x, s2_h);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) s2_h += __shfl_xor(s2_h, off, 32);
    if (lane == 0u) lds[onda] = s2_h;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) lds[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();
    const float inv_h = lds[0];
    for (uint32_t d = tid; d < D; d += 256u) {
        dst_h[d] = f32_para_bf16(bf16_para_f32(h_src[d]) * inv_h * bf16_para_f32(norm_h[d]));
    }
    __syncthreads();

    float s2_e = 0.0f;
    for (uint32_t d = tid; d < D; d += 256u) {
        const float x = e_src ? bf16_para_f32(e_src[d]) : NAN;
        s2_e = fmaf(x, x, s2_e);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) s2_e += __shfl_xor(s2_e, off, 32);
    if (lane == 0u) lds[onda] = s2_e;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) lds[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();
    const float inv_e = lds[0];
    for (uint32_t d = tid; d < D; d += 256u) {
        const float x = e_src ? bf16_para_f32(e_src[d]) : NAN;
        dst_e[d] = f32_para_bf16(x * inv_e * bf16_para_f32(norm_e[d]));
    }
}

/**
 * Copia em um único lançamento o último estado oculto aceito (`readout_vaga[i][aceitos[i] - 1]`) para `oculto_vaga[i]`
 * de todas as `num_vagas` (`1..4`) em `encerrar_passo`.
 *
 * @llmdoc Grid: `(num_vagas)`, Block: `(256)`, `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 8)
void mistral5_copiar_ocultos_lote_m16(
    uint16_t* dst0, const uint16_t* src0,
    uint16_t* dst1, const uint16_t* src1,
    uint16_t* dst2, const uint16_t* src2,
    uint16_t* dst3, const uint16_t* src3,
    uint32_t num_vagas
) {
    const uint32_t v = blockIdx.x;
    if (v >= num_vagas) return;
    uint16_t* dst = dst0;
    const uint16_t* src = src0;
    if (v == 1u) { dst = dst1; src = src1; }
    else if (v == 2u) { dst = dst2; src = src2; }
    else if (v == 3u) { dst = dst3; src = src3; }
    constexpr uint32_t U4_TOTAL = uint32_t(dimensoes_mistral5::OCULTO) / 8u;
    const uint32_t tid = threadIdx.x;
    const auto* src4 = reinterpret_cast<const uint4*>(src);
    auto* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[tid] = src4[tid];
    if (tid + 256u < U4_TOTAL) dst4[tid + 256u] = src4[tid + 256u];
}

/**
 * Lightning Indexer DSA (`sum_j w_j * ReLU(q_j . k_s)`) vetorizado sobre múltiplas vagas (`1..4` vagas, `tokens <= 16`)
 * num único lançamento (`0 ULP` idêntico a `dsa_indexador_pontuar_lote_m5`, `0 B/lane` spill).
 *
 * @llmdoc Grid: `(ceil(comp_max_global / 256), mapa.num_vagas)`, Block: `(256)`.
 */
__global__ __launch_bounds__(256, 2)
void dsa_indexador_pontuar_vagas_m5(
    const uint16_t* __restrict__ idx_q,
    const uint16_t* __restrict__ idx_pesos,
    MapaVagasDSAM5 mapa,
    float* __restrict__ pontuacoes,
    uint32_t tokens,
    uint32_t stride_scores
) {
    const uint32_t v = blockIdx.y;
    if (v >= mapa.num_vagas) return;
    uint32_t t0 = mapa.linha_ini[0];
    uint32_t t_fim = (mapa.num_vagas > 1u) ? mapa.linha_ini[1] : tokens;
    uint32_t pos_base = mapa.pos_ini[0];
    const int32_t* tabela_paginas = mapa.tabela_paginas[0];
    const uint8_t* idx_k_fp8_pool = mapa.idx_k_fp8[0];
    const float* idx_k_esc_pool = mapa.idx_k_esc[0];
    #pragma unroll
    for (uint32_t j = 1u; j < 4u; ++j) {
        if (v == j) {
            t0 = mapa.linha_ini[j];
            t_fim = (j + 1u < mapa.num_vagas) ? mapa.linha_ini[j + 1u] : tokens;
            pos_base = mapa.pos_ini[j];
            tabela_paginas = mapa.tabela_paginas[j];
            idx_k_fp8_pool = mapa.idx_k_fp8[j];
            idx_k_esc_pool = mapa.idx_k_esc[j];
        }
    }
    const uint32_t n_tok = t_fim - t0;
    const uint32_t comp_max = pos_base + n_tok;
    const uint32_t pos_grupo = blockIdx.x * IDX_POSICOES_GRUPO;
    if (n_tok == 0u || comp_max <= uint32_t(dimensoes_mistral5::DSA_TOPK) || pos_grupo >= comp_max) return;

    constexpr uint32_t CONSULTAS = IDX_TOKENS_GRUPO * 4u;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t metade = lane >> 4;
    const uint32_t onda = tid >> 5;

    __shared__ uint4 lds_q_v[CONSULTAS * IDX_PASSO_Q / 8u];
    __shared__ uint2 lds_w[IDX_TOKENS_GRUPO];
    uint16_t* lds_q = reinterpret_cast<uint16_t*>(lds_q_v);

    const uint32_t pos_ult = (comp_max - 1u) & ~15u;
    uint4 cru[2][4];
    float ke[2];
    #pragma unroll
    for (uint32_t b = 0u; b < 2u; ++b) {
        const uint32_t p0 = pos_grupo + (onda + b * 8u) * 16u;
        const uint32_t p = (p0 < comp_max) ? p0 : pos_ult;
        const uint64_t tok_off = uint64_t(uint32_t(tabela_paginas[p >> 4])) * 16ull + uint64_t(l16);
        const uint4* kp = reinterpret_cast<const uint4*>(idx_k_fp8_pool + tok_off * 128ull) + metade * 4u;
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) cru[b][c] = kp[c];
        ke[b] = idx_k_esc_pool[tok_off];
    }

    if (tid < n_tok) lds_w[tid] = reinterpret_cast<const uint2*>(idx_pesos)[t0 + tid];
    {
        uint4 q[8];
        const uint4* qp = reinterpret_cast<const uint4*>(idx_q + uint64_t(t0) * dimensoes_mistral5::DSA_IDX_DIM_Q);
        const uint32_t total = n_tok * 64u;
        #pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t i = tid + s * 256u;
            q[s] = qp[(i < total) ? i : 0u];
        }
        #pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t i = tid + s * 256u;
            lds_q_v[(i >> 4) * (IDX_PASSO_Q / 8u) + (i & 15u)] = q[s];
        }
    }
    barreira_lds_m5();

    const uint32_t blocos = (n_tok + 3u) >> 2;
    #pragma unroll 1
    for (uint32_t b = 0u; b < 2u; ++b) {
        const uint32_t p0 = pos_grupo + (onda + b * 8u) * 16u;
        if (p0 >= comp_max) break;
        const uint32_t pos = p0 + l16;
        const float k_esc = b ? ke[1] : ke[0];
        v16i16_m5 fk[8];
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint4 r = b ? cru[1][c] : cru[0][c];
            const uint4 a0 = fp8x8_para_bf16x8_m5(make_uint2(r.x, r.y));
            const uint4 a1 = fp8x8_para_bf16x8_m5(make_uint2(r.z, r.w));
            const uint32_t meu[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
            u32x8 baixo, alto;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t viz = trocar_metades_m5(meu[i]);
                baixo[i] = metade ? viz : meu[i];
                alto[i] = metade ? meu[i] : viz;
            }
            fk[c] = __builtin_bit_cast(v16i16_m5, baixo);
            fk[c + 4u] = __builtin_bit_cast(v16i16_m5, alto);
        }
        #pragma unroll 1
        for (uint32_t g = 0u; g < blocos; ++g) {
            const uint16_t* q_bloco = lds_q + g * 16u * IDX_PASSO_Q;
            v8f32_m5 sc = v8f32_m5{0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                const v16i16_m5 fq = fragmento_lds_m5(q_bloco, int(l16), sub * 16, int(IDX_PASSO_Q));
                sc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fq, fk[sub], sc);
            }
            float parte[4];
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint2 w = lds_w[g * 4u + k];
                const float d0 = sc[2u * k] * k_esc;
                const float d1 = sc[2u * k + 1u] * k_esc;
                const float r0 = (d0 > 0.0f || isnan(d0)) ? d0 : 0.0f;
                const float r1 = (d1 > 0.0f || isnan(d1)) ? d1 : 0.0f;
                const float w0 = __uint_as_float(metade ? (w.x & 0xFFFF0000u) : (w.x << 16));
                const float w1 = __uint_as_float(metade ? (w.y & 0xFFFF0000u) : (w.y << 16));
                parte[k] = fmaf(w1, r1, w0 * r0);
            }
            #pragma unroll
            for (uint32_t k = 0u; k < 2u; ++k) {
                const float minha = metade ? parte[k + 2u] : parte[k];
                const float dada = metade ? parte[k] : parte[k + 2u];
                const float total = minha + __uint_as_float(trocar_metades_m5(__float_as_uint(dada)));
                const uint32_t ti_loc = g * 4u + metade * 2u + k;
                const uint32_t comp = pos_base + ti_loc + 1u;
                if (ti_loc < n_tok && comp > uint32_t(dimensoes_mistral5::DSA_TOPK) && pos < comp) {
                    pontuacoes[uint64_t(t0 + ti_loc) * stride_scores + pos] = total;
                }
            }
        }
    }
}

/**
 * Seleção Radix top-2048 determinística vetorizada sobre múltiplas vagas (`tokens <= 16`) num único lançamento (`0 ULP`).
 *
 * @llmdoc Grid: `(tokens)`, Block: `(ONDAS * 32)`, `0 B/lane` spill.
 */
template <uint32_t ONDAS>
__global__ __launch_bounds__(ONDAS * 32u, 4)
void mistral5_dsa_topk_selecionar_vagas_m5(
    const float* __restrict__ pontuacoes,
    int32_t* __restrict__ indices_out,
    MapaVagasDSAM5 mapa,
    uint32_t tokens,
    uint32_t stride_scores
) {
    const uint32_t ti = blockIdx.x;
    if (ti >= tokens) return;
    const uint32_t v = mapa.vaga_da_linha(ti);
    uint32_t pos_ini = mapa.pos_ini[0];
    uint32_t lin_ini = mapa.linha_ini[0];
    #pragma unroll
    for (uint32_t j = 1u; j < 4u; ++j) {
        if (v == j) {
            pos_ini = mapa.pos_ini[j];
            lin_ini = mapa.linha_ini[j];
        }
    }
    constexpr uint32_t K_SEL = uint32_t(dimensoes_mistral5::DSA_TOPK);
    constexpr uint32_t THREADS = ONDAS * 32u;
    constexpr uint32_t FAIXAS = 8u;
    constexpr uint32_t JANELA = FAIXAS * THREADS;
    constexpr uint32_t BALDES = 2048u;
    constexpr uint32_t BALDES_THREAD = BALDES / THREADS;
    static_assert(ONDAS <= 32u && BALDES % THREADS == 0u, "one wave sums the waves; buckets split evenly");
    const uint32_t comprimento = pos_ini + (ti - lin_ini) + 1u;
    if (comprimento <= K_SEL) return;

    const float* sc = pontuacoes + uint64_t(ti) * stride_scores;
    int32_t* out = indices_out + uint64_t(ti) * K_SEL;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    __shared__ uint32_t lds_hist[BALDES];
    __shared__ uint32_t lds_ondas[FAIXAS][32];
    __shared__ uint32_t lds_prefixo;
    __shared__ uint32_t lds_faltam;
    __shared__ uint32_t lds_nao_finito;

    if (tid == 0u) {
        lds_prefixo = 0u;
        lds_faltam = K_SEL;
        lds_nao_finito = 0u;
    }

    auto ler_janela = [&](uint32_t base, float (&val)[FAIXAS]) __attribute__((always_inline)) {
        #pragma unroll
        for (uint32_t s = 0u; s < FAIXAS; ++s) {
            const uint32_t idx = base + s * THREADS + tid;
            val[s] = sc[(idx < comprimento) ? idx : 0u];
        }
    };

    uint32_t mascara_acima = 0u;
    #pragma unroll 1
    for (int passo = 0; passo < 3; ++passo) {
        const uint32_t shift = (passo == 0) ? 21u : (passo == 1) ? 10u : 0u;
        const uint32_t mascara_digito = (passo == 2) ? 0x3FFu : 0x7FFu;
        #pragma unroll
        for (uint32_t j = 0u; j < BALDES_THREAD; ++j) lds_hist[tid * BALDES_THREAD + j] = 0u;
        barreira_lds_m5();
        const uint32_t pref = lds_prefixo;
        const uint32_t alvo = lds_faltam;

        float prox[FAIXAS];
        ler_janela(0u, prox);
        #pragma unroll 1
        for (uint32_t base = 0u; base < comprimento; base += JANELA) {
            float val[FAIXAS];
            #pragma unroll
            for (uint32_t s = 0u; s < FAIXAS; ++s) val[s] = prox[s];
            ler_janela(base + JANELA, prox);
            #pragma unroll
            for (uint32_t s = 0u; s < FAIXAS; ++s) {
                if (base + s * THREADS + tid >= comprimento) continue;
                if (passo == 0 && !isfinite(val[s])) atomicOr(&lds_nao_finito, 1u);
                const uint32_t chave = float_para_ordenavel_u32_m5(val[s]);
                if ((chave & mascara_acima) == pref) atomicAdd(&lds_hist[(chave >> shift) & mascara_digito], 1u);
            }
        }
        barreira_lds_m5();

        if (passo == 0 && lds_nao_finito != 0u) {
            if (tid == 0u) out[0] = -1;
            return;
        }

        uint32_t cnt[BALDES_THREAD];
        uint32_t meus = 0u;
        #pragma unroll
        for (uint32_t j = 0u; j < BALDES_THREAD; ++j) {
            cnt[j] = lds_hist[BALDES - 1u - (tid * BALDES_THREAD + j)];
            meus += cnt[j];
        }
        uint32_t incl = prefixo_onda_m5(meus);
        if (lane == 31u) lds_ondas[0][onda] = incl;
        barreira_lds_m5();
        const uint32_t anteriores = prefixo_onda_m5((lane < onda) ? lds_ondas[0][lane] : 0u);
        uint32_t antes = incl - meus + __builtin_amdgcn_readlane(anteriores, 31);
        #pragma unroll
        for (uint32_t j = 0u; j < BALDES_THREAD; ++j) {
            if (cnt[j] != 0u && antes < alvo && antes + cnt[j] >= alvo) {
                lds_prefixo = pref | ((BALDES - 1u - (tid * BALDES_THREAD + j)) << shift);
                lds_faltam = alvo - antes;
            }
            antes += cnt[j];
        }
        mascara_acima |= mascara_digito << shift;
        barreira_lds_m5();
    }

    const uint32_t chave_corte = lds_prefixo;
    const uint32_t empates = lds_faltam;
    const uint32_t bit = 1u << lane;
    uint32_t base_maior = 0u;
    uint32_t base_igual = 0u;
    float prox[FAIXAS];
    ler_janela(0u, prox);
    #pragma unroll 1
    for (uint32_t base = 0u; base < comprimento; base += JANELA) {
        float val[FAIXAS];
        #pragma unroll
        for (uint32_t s = 0u; s < FAIXAS; ++s) val[s] = prox[s];
        ler_janela(base + JANELA, prox);
        uint32_t masc_maior[FAIXAS];
        uint32_t masc_igual[FAIXAS];
        #pragma unroll
        for (uint32_t s = 0u; s < FAIXAS; ++s) {
            const bool dentro = (base + s * THREADS + tid) < comprimento;
            const uint32_t chave = float_para_ordenavel_u32_m5(val[s]);
            masc_maior[s] = uint32_t(__ballot(dentro && chave > chave_corte));
            masc_igual[s] = uint32_t(__ballot(dentro && chave == chave_corte));
            if (lane == 0u) {
                lds_ondas[s][onda] = uint32_t(__popc(masc_maior[s])) | (uint32_t(__popc(masc_igual[s])) << 16);
            }
        }
        barreira_lds_m5();
        uint32_t contagem[FAIXAS];
        #pragma unroll
        for (uint32_t s = 0u; s < FAIXAS; ++s) contagem[s] = (lane < ONDAS) ? lds_ondas[s][lane] : 0u;
        #pragma unroll
        for (uint32_t s = 0u; s < FAIXAS; ++s) {
            const uint32_t acumulado = prefixo_onda_m5(contagem[s]);
            const uint32_t total = __builtin_amdgcn_readlane(acumulado, 31);
            const uint32_t antes = __builtin_amdgcn_readlane(acumulado - contagem[s], onda);
            const uint32_t r_maior = base_maior + (antes & 0xFFFFu) + uint32_t(__popc(masc_maior[s] & (bit - 1u)));
            const uint32_t r_igual = base_igual + (antes >> 16) + uint32_t(__popc(masc_igual[s] & (bit - 1u)));
            const bool entra = (masc_maior[s] & bit) != 0u || ((masc_igual[s] & bit) != 0u && r_igual < empates);
            if (entra) {
                const uint32_t pos = r_maior + ((r_igual < empates) ? r_igual : empates);
                if (pos < K_SEL) out[pos] = int32_t(base + s * THREADS + tid);
            }
            base_maior += total & 0xFFFFu;
            base_igual += total >> 16;
        }
        barreira_lds_m5();
    }
}

/**
 * Atenção MQA `16:1` dividida (`32` pedaços × `64` posições por token) vetorizada sobre múltiplas vagas (`tokens <= 16`),
 * atendendo simultaneamente tokens densos (`comp <= 2048`) e esparsos (`comp > 2048`) num único lançamento (`0 ULP`).
 *
 * @llmdoc Grid: `(pedacos_ativos, tokens)`, Block: `(64)`, `29 KiB` LDS, `0 B/lane` spill.
 */
__global__ __launch_bounds__(64, 2)
void dsa_atender_parcial_vagas_m16(
    const uint16_t* __restrict__ q_in,
    MapaVagasDSAM5 mapa,
    const int32_t* __restrict__ indices_lote,
    float* __restrict__ parciais,
    uint32_t tokens
) {
    const uint32_t g = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (g >= DSA_PEDACOS_DECODE || t >= tokens) return;

    const uint32_t v = __builtin_amdgcn_readfirstlane(mapa.vaga_da_linha(t));
    const int32_t* tabela_paginas = mapa.tabela_paginas[0];
    const uint8_t* k_fp8_pool = mapa.k_fp8[0];
    const float* k_esc_pool = mapa.k_esc[0];
    const uint8_t* v_fp8_pool = mapa.v_fp8[0];
    const float* v_esc_pool = mapa.v_esc[0];
    uint32_t pos_ini = mapa.pos_ini[0];
    uint32_t lin_ini = mapa.linha_ini[0];
    #pragma unroll
    for (uint32_t j = 1u; j < 4u; ++j) {
        if (v == j) {
            tabela_paginas = mapa.tabela_paginas[j];
            k_fp8_pool = mapa.k_fp8[j];
            k_esc_pool = mapa.k_esc[j];
            v_fp8_pool = mapa.v_fp8[j];
            v_esc_pool = mapa.v_esc[j];
            pos_ini = mapa.pos_ini[j];
            lin_ini = mapa.linha_ini[j];
        }
    }

    constexpr uint32_t K_TOPK = uint32_t(dimensoes_mistral5::DSA_TOPK);
    const uint32_t tid = threadIdx.x;
    const uint32_t comp = pos_ini + (t - lin_ini) + 1u;
    const uint32_t n_sel = (comp < K_TOPK) ? comp : K_TOPK;
    const int32_t* indices_sel = (comp > K_TOPK && indices_lote != nullptr) ? (indices_lote + uint64_t(t) * K_TOPK) : nullptr;
    const uint32_t i_ini = g * DSA_POSICOES_PEDACO;
    float* parc = parciais + (uint64_t(t) * DSA_PEDACOS_DECODE + g) * DSA_FLOATS_PARCIAL;
    float* parc_max = parc + 4096u;
    float* parc_sum = parc + 4112u;

    const bool nao_finito = (indices_sel != nullptr && indices_sel[0] < 0);
    if (nao_finito || i_ini >= n_sel) {
        if (nao_finito) {
            const float val = nanf("");
            for (uint32_t i = tid; i < 4096u; i += 64u) parc[i] = val;
            if (tid < 16u) {
                parc_max[tid] = -1e30f;
                parc_sum[tid] = val;
            }
        } else if (tid < 16u) {
            parc_max[tid] = -1e30f;
            parc_sum[tid] = 0.0f;
        }
        return;
    }

    alignas(16) __shared__ uint16_t lds_q[16 * DSA_PASSO_D];
    alignas(16) __shared__ uint16_t lds_k[DSA_LADRILHO_KV * DSA_PASSO_D];
    alignas(16) __shared__ uint16_t lds_vT[DSA_TAM_VT];
    alignas(16) __shared__ uint16_t lds_p[16 * DSA_PASSO_P];
    __shared__ float lds_ke[DSA_LADRILHO_KV];
    __shared__ float lds_ve[DSA_LADRILHO_KV];

    const uint32_t d_half = tid >> 5;
    const uint32_t d_base = d_half * 128u;
    const uint32_t via = tid & 31u;
    const uint32_t l16 = via & 15u;
    const uint32_t metade = via >> 4;
    const uint32_t i_fim = (i_ini + DSA_POSICOES_PEDACO < n_sel) ? (i_ini + DSA_POSICOES_PEDACO) : n_sel;

    carregar_consultas_m5<64>(tid, q_in + uint64_t(t) * uint64_t(dimensoes_mistral5::DSA_DIM_Q), lds_q);

    AcumuladorAtencaoM5 ac;
    ac.iniciar();
    for (uint32_t i0 = i_ini; i0 < i_fim; i0 += DSA_LADRILHO_KV) {
        carregar_ladrilho_kv_m5<64>(tid, i0, i_fim, indices_sel, tabela_paginas, k_fp8_pool, k_esc_pool,
                                    v_fp8_pool, v_esc_pool, lds_k, lds_vT, lds_ke, lds_ve);
        barreira_lds_m5();
        const v8f32_m5 sc = pontuar_ladrilho_m5(lds_q, lds_k, l16);
        ac.pesar(sc, (i0 + l16) < i_fim, lds_ke[l16], lds_ve[l16], lds_p, metade, l16, d_half == 0u);
        barreira_lds_m5();
        ac.somar_valores(lds_p, lds_vT, d_base, l16);
        barreira_lds_m5();
    }

    #pragma unroll
    for (int val_i = 0; val_i < 8; ++val_i) {
        const uint32_t h = 2u * uint32_t(val_i) + metade;
        float* dst = parc + h * 256u + d_base;
        #pragma unroll
        for (int c = 0; c < 8; ++c) dst[uint32_t(c * 16) + l16] = ac.acc_o[c][val_i];
        if (d_half == 0u && l16 == 0u) {
            parc_max[h] = ac.m_max[val_i];
            parc_sum[h] = ac.l_sum[val_i];
        }
    }
}

/**
 * Copia um vetor de estado oculto `[OCULTO]` (`3072` BF16 = `6 KiB`) na fila AQL de computação via `uint4`,
 * eliminando transições e sincronizações WDDM com a engine D2D (`hipMemcpyDeviceToDevice`).
 *
 * @param destino [3072] BF16 buffer destino alinhado a 16 B
 * @param origem [3072] BF16 buffer origem alinhado a 16 B
 * @return void
 * @llmdoc Grid: `(1)`, Block: `(256)`, `0 B/lane` spill (`384` `uint4` = `3072` BF16).
 */
__global__ __launch_bounds__(256, 8)
void mistral5_copiar_oculto_m16(
    uint16_t* __restrict__ destino,
    const uint16_t* __restrict__ origem
) {
    constexpr uint32_t U4_TOTAL = uint32_t(dimensoes_mistral5::OCULTO) / 8u;
    static_assert(U4_TOTAL == 384u, "OCULTO must equal 384 uint4 elements (3072 BF16)");
    const uint32_t tid = threadIdx.x;
    const auto* src4 = reinterpret_cast<const uint4*>(origem);
    auto* dst4 = reinterpret_cast<uint4*>(destino);
    dst4[tid] = src4[tid];
    if (tid + 256u < U4_TOTAL) {
        dst4[tid + 256u] = src4[tid + 256u];
    }
}

/**
 * Projeção GEMV `INT8` especializada para `K = 1536` exato (`BLOCOS = 3`, `REP = 4`, `32` linhas/CTA) com epílogo
 * `wide_pos` fundido (`GDP wo` `[3072, 1536]` nas 32 camadas GDP do decode/verify), eliminando o 4º bloco inativo de
 * `PASSOS = 2` (`-25%` de cargas não-temporais e VALU) com `16` waves/SIMD e `δ = 0` (`0 ULP`).
 *
 * @tparam TM número máximo de tokens por ladrilho (`1` ou `4`)
 * @param x [tokens, 1536] BF16 saída `buf_o_gdp` da recorrência GDP
 * @param w_i8 [N, 1536] int8 pesos quantizados por canal
 * @param esc [N] FP32 escala por linha de saída
 * @param y_bf16 [tokens, N] BF16 termo prévio opcional quando `somar == 1` (ou `nullptr` quando `somar == 0`)
 * @param tokens quantidade M de tokens (`1..4`)
 * @param n linhas de saída N (`3072`)
 * @param somar quando 1, soma `y_bf16` antes de atualizar `wide_out_buf`
 * @param wide_out_buf [tokens, 3, N] BF16 atualizado in-place
 * @param wide_out_write [3] BF16 logits de escrita
 * @param wide_out_ret [3] BF16 logits de retenção
 * @return void
 * @llmdoc Grid: `((N + 31) / 32, ceil(tokens / TM))`, Block: `(256)` (`8` waves32), `0 B/lane` spill nas 3 ISAs
 *   (`gfx1150`, `gfx1151`, `gfx1152`). Mantém exatamente a mesma árvore de adição FP32 de `corpo_gemv_int8_m5<TM, 4, 2, 0, 1>`
 *   (`giro = 0`, `p = 0, 1, 2` seguidos de `gravar_saida_gemv_m5`).
 */
template <int TM, bool CACHEAR_W = false>
__global__ __launch_bounds__(256, 2)
void mistral5_gemv_int8_k1536_pos_m16(
    const uint16_t* __restrict__ x,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ esc,
    uint16_t* __restrict__ y_bf16,
    uint32_t tokens,
    uint32_t n,
    uint32_t somar,
    uint16_t* __restrict__ wide_out_buf,
    const uint16_t* __restrict__ wide_out_write,
    const uint16_t* __restrict__ wide_out_ret
) {
    constexpr int REP = 4;
    constexpr uint32_t FILAS = 2u;
    constexpr uint32_t BLOCOS = 3u;
    constexpr uint32_t K = 1536u;
    uint32_t bloco, t_tile;
    mapear_grade_gemv_m5(bloco, t_tile);
    const uint32_t t_base = t_tile * uint32_t(TM);
    if (t_base >= tokens) return;
    const uint32_t tm = (tokens - t_base < uint32_t(TM)) ? (tokens - t_base) : uint32_t(TM);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t linha_base = bloco * 32u + (tid >> 5);

    alignas(16) __shared__ uint32_t lds_x[TM][BLOCOS * 256u];

    uint4 pend[FILAS][BLOCOS];
    #pragma unroll
    for (uint32_t r = 0u; r < FILAS; ++r) {
        const uint32_t linha = (linha_base + r * 8u < n) ? (linha_base + r * 8u) : (n - 1u);
        const int8_t* wl = w_i8 + uint64_t(linha) * K;
        #pragma unroll
        for (uint32_t p = 0u; p < BLOCOS; ++p) {
            pend[r][p] = carregar_peso_gemv_m5<CACHEAR_W>(wl + (p * 32u + lane) * 16u);
        }
    }

    uint32_t cru[TM][BLOCOS];
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        const uint32_t mm = (uint32_t(m) < tm) ? uint32_t(m) : (tm - 1u);
        const uint32_t* xp = reinterpret_cast<const uint32_t*>(x + uint64_t(t_base + mm) * K);
        #pragma unroll
        for (uint32_t p = 0u; p < BLOCOS; ++p) {
            cru[m][p] = xp[tid + p * 256u];
        }
    }
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        #pragma unroll
        for (uint32_t p = 0u; p < BLOCOS; ++p) {
            lds_x[m][par_lds_gemv_m5(tid + p * 256u)] = par_bf16_para_par_f16(cru[m][p]);
        }
    }
    barreira_lds_m5();

    const uint32_t gira = ((lane >> 2) & 3u) * 4u;
    const uint32_t lds0 = (lane >> 1) * 16u + (((lane & 1u) * 8u + gira) & 12u);
    const uint32_t lds1 = (lane >> 1) * 16u + (((lane & 1u) * 8u + 4u + gira) & 12u);

    uint4 xr[BLOCOS][2];
    if constexpr (TM == 1) {
        #pragma unroll
        for (uint32_t p = 0u; p < BLOCOS; ++p) {
            xr[p][0] = *reinterpret_cast<const uint4*>(&lds_x[0][p * 256u + lds0]);
            xr[p][1] = *reinterpret_cast<const uint4*>(&lds_x[0][p * 256u + lds1]);
        }
    }

    float acc[REP][TM];
    #pragma unroll
    for (int r = 0; r < REP; ++r) {
        #pragma unroll
        for (int m = 0; m < TM; ++m) acc[r][m] = 0.0f;
    }

    #pragma unroll
    for (uint32_t r = 0u; r < uint32_t(REP); ++r) {
        if constexpr (TM > 1) asm volatile("" ::: "memory");
        uint4 (&w)[BLOCOS] = pend[r % FILAS];
        #pragma unroll
        for (uint32_t p = 0u; p < BLOCOS; ++p) {
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                if (uint32_t(m) < tm) {
                    uint4 x2[2] = {xr[p][0], xr[p][1]};
                    if constexpr (TM > 1) {
                        x2[0] = *reinterpret_cast<const uint4*>(&lds_x[m][p * 256u + lds0]);
                        x2[1] = *reinterpret_cast<const uint4*>(&lds_x[m][p * 256u + lds1]);
                    }
                    acc[r][m] = fixar_vgpr_m5(acc[r][m] + dot16_int8_f16_fast(w[p], x2));
                }
            }
        }
        const uint32_t prox = r + FILAS;
        if (prox < uint32_t(REP)) {
            const uint32_t lp = linha_base + prox * 8u;
            const uint32_t linha = (lp < n) ? lp : (n - 1u);
            const int8_t* wl = w_i8 + uint64_t(linha) * K;
            #pragma unroll
            for (uint32_t p = 0u; p < BLOCOS; ++p) {
                w[p] = carregar_peso_gemv_m5<CACHEAR_W>(wl + (p * 32u + lane) * 16u);
            }
        }
    }
    gravar_saida_gemv_m5<TM, REP, 1>(acc, esc, linha_base, t_base, tm, n, somar, y_bf16, nullptr,
                                     wide_out_buf, wide_out_write, wide_out_ret);
}

/** Projeções INT8 de `3072` colunas que dividem a grade de um único lançamento: largas (`> 1024` linhas) e estreitas (`<= 1024`). */
struct GrupoEntradaInt8M5 {
    ProjecaoGemvM5 largas[GEMV_MXFP4_CONJUNTAS];
    uint32_t bloco0[GEMV_MXFP4_CONJUNTAS]; ///< primeiro ladrilho de cada projeção INT8 larga
    uint32_t quantidade;                   ///< projeções INT8 largas válidas (`1..3`)
    uint32_t blocos_largas;                ///< total de ladrilhos das projeções INT8 largas (`REP = 4`, `32` linhas/CTA)
    GrupoGemvInt8M5 int8;                  ///< projeções INT8 estreitas (`REP = 1`, `8` linhas/CTA)
};

/**
 * Projeções INT8 largas (`> 1024` linhas, como `gdp.w_in_proj` ou `dsa.wq`) e estreitas (`<= 1024` linhas) independentes
 * de um bloco físico, todas com `K = 3072` idêntico, fundidas num lançamento só (`0 ULP` / `δ = 0`).
 *
 * @tparam TM número máximo de tokens por ladrilho (`1` ou `4`)
 * @tparam CACHEAR_W verdadeiro para reter pesos na L2 entre ladrilhos de tokens (`M > 4`)
 * @param grupo projeções INT8 independentes; nenhuma lê a saída de outra
 * @param tokens quantidade M (`1..16`)
 * @return void
 * @llmdoc Grid: `(blocos_largas + ladrilhos INT8 estreitos, ceil(tokens / TM))`, Block: `(256)`, `0 B/lane` spill nas
 *   3 ISAs (`gfx1150`, `gfx1151`, `gfx1152`).
 */
template <int TM, bool CACHEAR_W = false>
__global__ __launch_bounds__(256, 2)
void mistral5_gemv_entrada_bloco_int8_m5(GrupoEntradaInt8M5 grupo, uint32_t tokens) {
    __shared__ uint4 lds[bytes_lds_gemv_m5(TM, 3u) / 16u];
    uint32_t b, t_tile;
    mapear_grade_gemv_m5(b, t_tile);
    if (b < grupo.blocos_largas) {
        ProjecaoGemvM5 p = grupo.largas[0];
        uint32_t bloco0 = 0u;
        #pragma unroll
        for (uint32_t i = 1u; i < GEMV_MXFP4_CONJUNTAS; ++i) {
            if (i < grupo.quantidade && b >= grupo.bloco0[i]) {
                p = grupo.largas[i];
                bloco0 = grupo.bloco0[i];
            }
        }
        corpo_gemv_int8_m5<TM, 4, 3u, 0, 0, CACHEAR_W>(b - bloco0, t_tile, lds, p.x,
                                                       reinterpret_cast<const int8_t*>(p.dados),
                                                       static_cast<const float*>(p.escalas), p.y, nullptr, tokens,
                                                       p.n, uint32_t(dimensoes_mistral5::OCULTO), 0u,
                                                       nullptr, nullptr, nullptr, nullptr, nullptr);
    } else {
        corpo_gemv_int8_grupo_m5<TM, CACHEAR_W>(b - grupo.blocos_largas, t_tile, lds, grupo.int8, tokens);
    }
}

/**
 * `w_in_proj` (`INT8`, `K = 3072`) e `w_beta_decay` (`INT8`, `K = 3072`) de um bloco `GDP_PURO` no modo `Normal`,
 * ambas com `K` idêntico e lendo o residual por `wide_residual_ler + RMSNorm` num único lançamento (`0 ULP` / `δ = 0`).
 *
 * @tparam TM número máximo de tokens por ladrilho (`1` ou `4`)
 * @tparam CACHEAR_W verdadeiro para reter pesos na L2 entre ladrilhos de tokens (`M > 4`)
 * @param w_in projeção INT8 larga (`18432` linhas) com `x = wide_buf`
 * @param beta_decay projeção INT8 estreita (`96` linhas) com `x = wide_buf`
 * @param read_logit `[3]` BF16 logits de leitura
 * @param norma `[3072]` BF16 peso RMSNorm
 * @param tokens quantidade M (`1..16`)
 * @return void
 * @llmdoc Grid: `(ceil(w_in.n / 32) + ceil(beta_decay.n / 8), ceil(tokens / TM))`, Block: `(256)`, `0 B/lane` spill nas
 *   3 ISAs (`gfx1150`, `gfx1151`, `gfx1152`).
 */
template <int TM, bool CACHEAR_W = false>
__global__ __launch_bounds__(256, 2)
void mistral5_gemv_entrada_gdp_int8_m5(ProjecaoGemvM5 w_in, AlvoGemvInt8M5 beta_decay,
                                       const uint16_t* __restrict__ read_logit,
                                       const uint16_t* __restrict__ norma, uint32_t tokens) {
    __shared__ uint4 lds[bytes_lds_gemv_m5(TM, 3u) / 16u];
    constexpr uint32_t K = uint32_t(dimensoes_mistral5::OCULTO);
    uint32_t b, t_tile;
    mapear_grade_gemv_m5(b, t_tile);
    const uint32_t blocos_in = (w_in.n + 31u) / 32u;
    if (b < blocos_in) {
        corpo_gemv_int8_m5<TM, 4, 3u, 1, 0, CACHEAR_W>(b, t_tile, lds, w_in.x,
                                                       reinterpret_cast<const int8_t*>(w_in.dados),
                                                       static_cast<const float*>(w_in.escalas), w_in.y, nullptr,
                                                       tokens, w_in.n, K, 0u, read_logit, norma,
                                                       nullptr, nullptr, nullptr);
    } else {
        corpo_gemv_int8_m5<TM, 1, 3u, 1, 0, CACHEAR_W>(b - blocos_in, t_tile, lds, beta_decay.x, beta_decay.dados,
                                                       beta_decay.escalas, beta_decay.y_bf16, nullptr, tokens,
                                                       beta_decay.n, K, 0u, read_logit, norma,
                                                       nullptr, nullptr, nullptr);
    }
}

}  // namespace megakernel::mistral5

namespace megakernel::host_win::mistral5 {

/**
 * Escolhe quantos tokens verificar por passo no modo híbrido, pelo acerto recente de cada rascunho do MTP com
 * histerese multiplicativa (`1,5%`) consistente com o ganho marginal e a curva de `CUSTO` ciente do tamanho do lote
 * (`B = 1`, `B = 2` e `B = 3..4`) calibrada a `93 W`.
 *
 * @llmdoc Guarda a chance condicional do 1o, 2o e 3o rascunho em médias móveis e pega o `M` de maior razão `tau_M / custo[M]`,
 *   aplicando `1,5%` de inércia (`MARGEM_MANTER = 1,015`) à profundidade `ultimo_m >= 3` para evitar oscilação `3 <-> 4`
 *   no cruzamento sem forçar `M = 4` quando o ganho marginal é baixo (ex.: prosa em `B = 4`, onde `M_slot = 1` garante
 *   piso de `~145 tok/s` a `~27,5 ms/passo`). Em `B = 1` sonda `M = 2` a cada `9` passos `M = 1`; em `B >= 2` sincroniza
 *   a sonda `M = 2` de todas as vagas em `M = 1` num único passo conjunto a cada `10` passos conjuntos, mantendo `9/10`
 *   dos passos em `M_total == B` puro (`0` varreduras MTP). Só muda a velocidade (`δ = 0`).
 */
struct EscolhaProfundidadeMTP {
    /** Tempo do passo relativo ao `M_slot = 1`, por `[faixa_lote: B=1, B=2, B>=3][Normal][com cortes][M]`, a `93 W`. */
    static constexpr float CUSTO[3][2][2][5] = {
        {{{0.0f, 1.0f, 1.33f, 1.54f, 1.725f}, {0.0f, 1.0f, 1.25f, 1.46f, 1.63f}},
         {{0.0f, 1.0f, 1.26f, 1.42f, 1.57f}, {0.0f, 1.0f, 1.15f, 1.26f, 1.36f}}},
        {{{0.0f, 1.0f, 1.38f, 1.68f, 1.98f}, {0.0f, 1.0f, 1.32f, 1.58f, 1.84f}},
         {{0.0f, 1.0f, 1.30f, 1.54f, 1.78f}, {0.0f, 1.0f, 1.21f, 1.37f, 1.53f}}},
        {{{0.0f, 1.0f, 1.52f, 1.96f, 2.38f}, {0.0f, 1.0f, 1.45f, 1.85f, 2.22f}},
         {{0.0f, 1.0f, 1.41f, 1.76f, 2.09f}, {0.0f, 1.0f, 1.34f, 1.63f, 1.90f}}},
    };
    static constexpr float MARGEM_MANTER = 1.015f; ///< inércia multiplicativa de `1,5%` para `ultimo_m >= 3` contra oscilação `3 <-> 4`
    float chance[3] = {0.65f, 0.65f, 0.65f};
    uint32_t rodadas = 0u;                 ///< passos com rascunho já observados
    uint32_t sem_rascunho = 0u;            ///< passos `M = 1` seguidos
    uint32_t ultimo_m = 4u;                ///< profundidade escolhida no passo anterior

    /**
     * Escolhe a profundidade do próximo passo maximizando tokens esperados por unidade de custo conforme `total_vagas`.
     *
     * @param normal verdadeiro com a `lm_head` em BF16 (modo Normal)
     * @param cortes verdadeiro com `top_p` ou `top_k`, que calculam a cabeça inteira
     * @param total_vagas quantidade de vagas concorrentes no passo (`1..4`)
     * @param liberar_sonda_conjunta verdadeiro nos passos conjuntos múltiplos de `10` para sondar `M = 2` em fase
     * @return uint32_t tokens a verificar (`1..4`)
     * @llmdoc Preserva `B = 1` (`total_vagas == 1`) 100% idêntico; em `total_vagas >= 2`, alinha a sonda periódica `M = 2`
     *   entre todas as vagas que já acumularam `>= 5` passos em `M = 1`.
     */
    uint32_t escolher(bool normal, bool cortes, uint32_t total_vagas = 1u, bool liberar_sonda_conjunta = false) {
        const uint32_t faixa_lote = (total_vagas >= 3u) ? 2u : ((total_vagas == 2u) ? 1u : 0u);
        const float (&custo)[5] = CUSTO[faixa_lote][normal ? 1 : 0][cortes ? 1 : 0];
        uint32_t melhor = 1u;
        float nota = 1.0f / custo[1], todos = 1.0f, esperado = 1.0f;
        for (uint32_t m = 2u; m <= 4u; ++m) {
            todos *= chance[m - 2u];
            esperado += todos;
            const float inercia = (m >= 3u && m == ultimo_m) ? MARGEM_MANTER : 1.0f;
            const float nota_m = (esperado / custo[m]) * inercia;
            if (nota_m > nota) {
                nota = nota_m;
                melhor = m;
            }
        }
        if (melhor > 1u) {
            sem_rascunho = 0u;
            ultimo_m = melhor;
            return melhor;
        }
        ultimo_m = 1u;
        ++sem_rascunho;
        if (total_vagas >= 2u) {
            if (!liberar_sonda_conjunta || sem_rascunho < 5u) return 1u;
            sem_rascunho = 0u;
            ultimo_m = 2u;
            return 2u;
        }
        if (sem_rascunho <= 8u) return 1u;
        sem_rascunho = 0u;
        ultimo_m = 2u;
        return 2u;
    }

    /**
     * Aprende com um passo do MTP.
     *
     * @param m tokens verificados (`2..4`)
     * @param aceitos tokens aceitos (`1..m`)
     * @return void
     */
    void registrar(uint32_t m, uint32_t aceitos) {
        const float passo = std::max(0.05f, 1.0f / float(++rodadas + 16u));
        for (uint32_t i = 0u; i + 1u < m; ++i) {
            const float certo = (aceitos > i + 1u) ? 1.0f : 0.0f;
            for (uint32_t j = 0u; j < 3u; ++j) chance[j] += passo * ((i == j) ? 1.0f : 0.3f) * (certo - chance[j]);
            if (certo == 0.0f) break;
        }
    }
};

/** Passo do MTP já decidido: o que verificar e, com `na_fila`, lançado na GPU e ainda sem resultado lido. */
struct PlanoMTP {
    bool pronto = false;
    bool na_fila = false;
    bool usou_lookup = false;              ///< rascunhos vindos do histórico, e não do MTP
    int32_t ancora = -1;                   ///< token de entrada do passo
    uint32_t m_alvo = 1u;                  ///< tokens que a escolha da profundidade pediu
    uint32_t m_verif = 1u;                 ///< tokens a verificar (`1` = passo simples, sem rascunho)
    int32_t rascunhos[3] = {0, 0, 0};      ///< só os do histórico; os do MTP ficam na GPU até o fim do passo

    /** @return bool verdadeiro se o MTP gera os rascunhos deste passo */
    bool rascunhos_do_mtp() const noexcept { return m_verif > 1u && !usou_lookup; }
};

/**
 * Aloca uma fatia quente alinhada a `alinhamento_bytes` (ex.: `2 MiB`) no `Segment 0` (`GPU Dedicated` localHeap PAL)
 * validando estritamente o corte bruto de `64 MiB` de `alocar_preferindo_segmento0_pool_host_unificado`.
 *
 * @param bytes capacidade útil exigida (`> 0`)
 * @param alinhamento_bytes potência de 2 (`>= 256`, ex.: `2 MiB`)
 * @param ptr_alinhado_out recebe o ponteiro device alinhado
 * @param capacidade_util_out recebe os bytes úteis a partir de `ptr_alinhado_out`
 * @param contexto rótulo diagnóstico para erro fail-loud
 * @return megakernel::host_win::BlocoPoolHostUnificado descritor bruto para `liberar_pool_host_unificado`
 */
inline megakernel::host_win::BlocoPoolHostUnificado alocar_alinhado_segmento0_m5(
    size_t bytes,
    size_t alinhamento_bytes,
    uint8_t*& ptr_alinhado_out,
    size_t& capacidade_util_out,
    const char* contexto
) {
    const size_t mascara = alinhamento_bytes - 1u;
    megakernel::host_win::BlocoPoolHostUnificado direto =
        megakernel::host_win::alocar_preferindo_segmento0_pool_host_unificado(bytes, contexto);
    if ((reinterpret_cast<uintptr_t>(direto.ptr_gpu) & mascara) == 0u) {
        ptr_alinhado_out = static_cast<uint8_t*>(direto.ptr_gpu);
        capacidade_util_out = bytes & ~size_t(255u);
        return direto;
    }
    megakernel::host_win::liberar_pool_host_unificado(direto);
    megakernel::host_win::BlocoPoolHostUnificado bruto =
        megakernel::host_win::alocar_preferindo_segmento0_pool_host_unificado(bytes + alinhamento_bytes, contexto);
    const uintptr_t ini_bruto = reinterpret_cast<uintptr_t>(bruto.ptr_gpu);
    const uintptr_t fim_bruto = ini_bruto + bruto.bytes;
    const uintptr_t ini_al = (ini_bruto + mascara) & ~uintptr_t(mascara);
    ptr_alinhado_out = reinterpret_cast<uint8_t*>(ini_al);
    capacidade_util_out = static_cast<size_t>(fim_bruto - ini_al) & ~size_t(255u);
    return bruto;
}

/**
 * Estado dinâmico RAII de uma vaga de atendimento do Mistral 5 Nano na GPU HIP.
 *
 * @llmdoc Mantém no `Segment 0` (`GPU Dedicated`, `~24,93 MiB` nominais `<= 27 MiB` brutos `<= 46 MiB <= 64 MiB`)
 *   exclusivamente `gdp_conv_versoes` (`24,75 MiB`) e os pequenos estados persistentes por vaga (`buf_readout_passo`,
 *   `buf_oculto_ultimo`, `buf_mtp_h`, `tabela_paginas`, `d_param_amostragem`, `buf_tokens_in` e `buf_token_out` de
 *   `16` posições), enquanto todo o scratch transitório de passo/cabeça `M = 16` fica centralizado numa única
 *   `ArenaPassoMistral5HIP` no executor, reduzindo o consumo de `GPU Dedicated` em `4 × 65.536` para `~502 MiB <= 560 MiB`.
 */
struct EstadoVagaMistral5HIP {
    uint32_t contexto_max = 0;
    uint32_t num_paginas = 0;
    uint32_t posicao_atual = 0;
    uint32_t mtp_kv_posicao = 0;
    uint32_t max_tokens_passo = 16;
    bool ultimo_oculto_pronto = false;
    bool contaminada = false;
    bool passo_adiantado_pronto = false;   ///< verdadeiro após a D2H do passo adiantado desta vaga já ter sido sincronizada

    // Escolha da profundidade do MTP (M=1..4) e Prompt Lookup por vaga (reiniciados a cada nova requisição)
    EscolhaProfundidadeMTP escolha_mtp{};
    std::vector<int32_t> historico_tokens;  ///< Histórico confirmado `[0 .. posicao_atual)` para Prompt Lookup CPU
    uint32_t lookup_falhas_seguidas = 0u;
    uint32_t lookup_pular_restantes = 0u;
    megakernel::amostragem::ConfigAmostragemReq amostragem{}; ///< Amostragem da requisição (`temperatura==0` = greedy)

    hipStream_t stream_exec = nullptr;
    hipEvent_t ev_fim_passo = nullptr;     ///< evento sem timing gravado após D2H dos tokens verificados/gerados
    hipEvent_t ev_sinc_fluxo = nullptr;    ///< evento sem timing para sincronização GPU-GPU entre fluxos sem `hipStreamSynchronize`
    hipStream_t fluxo_conjunto = nullptr;  ///< fluxo de outra vaga com o fim do último passo conjunto desta, ou nullptr
    megakernel::amostragem::ParamAmostragemDev* d_param_amostragem = nullptr; ///< [1] parâmetros de amostragem (32 B)

    PlanoMTP plano_mtp{};                 ///< passo do MTP decidido antes de ser pedido

    // 32 camadas GDP em blocos contíguos
    static constexpr uint64_t FLOATS_S_POR_CAMADA =
        uint64_t(dimensoes_mistral5::GDP_CABECAS_QK) * dimensoes_mistral5::GDP_DIM_V_CABECA *
        dimensoes_mistral5::GDP_DIM_QK_CABECA;
    static constexpr uint64_t FLOATS_S_TOTAL = uint64_t(dimensoes_mistral5::CAMADAS_GDP) * FLOATS_S_POR_CAMADA;
    static constexpr uint64_t FLOATS_CONV_Q = uint64_t(dimensoes_mistral5::GDP_DIM_Q) * (dimensoes_mistral5::GDP_CONV - 1);
    static constexpr uint64_t FLOATS_CONV_K = uint64_t(dimensoes_mistral5::GDP_DIM_K) * (dimensoes_mistral5::GDP_CONV - 1);
    static constexpr uint64_t FLOATS_CONV_V = uint64_t(dimensoes_mistral5::GDP_DIM_V) * (dimensoes_mistral5::GDP_CONV - 1);
    static constexpr uint64_t FLOATS_CONV_POR_CAMADA = FLOATS_CONV_Q + FLOATS_CONV_K + FLOATS_CONV_V;
    static constexpr uint64_t FLOATS_CONV_TOTAL = uint64_t(dimensoes_mistral5::CAMADAS_GDP) * FLOATS_CONV_POR_CAMADA;

    // Anel de versões do estado: o passo lê a atual e grava uma por token nas seguintes; aceitar `n` tokens só avança o índice.
    static constexpr uint32_t VERSOES_GDP = 4u;
    float* gdp_s_versoes = nullptr;       ///< [4, 32, 24, 64, 128] FP32 (96 MiB, Seg 3)
    float* gdp_conv_versoes = nullptr;    ///< [4, 32, 16896, 3] FP32 (24,75 MiB, Seg 0)
    uint32_t versao_gdp = 0u;             ///< versão atual (`0..3`)
    float* gdp_estado_s_bloco = nullptr;  ///< [32, 24, 64, 128] FP32 da versão atual
    float* gdp_conv_bloco = nullptr;      ///< [32, 16896, 3] FP32 da versão atual
    std::array<float*, dimensoes_mistral5::CAMADAS_GDP> gdp_estado_s{};
    std::array<float*, dimensoes_mistral5::CAMADAS_GDP> gdp_conv_q{};

    // 8 camadas DSA do tronco + 1 camada DSA dedicada do MTP (índice 8) paginadas em FP8
    static constexpr int CAMADAS_DSA_TOTAL = dimensoes_mistral5::CAMADAS_DSA + 1;
    int32_t* tabela_paginas = nullptr;
    std::array<uint8_t*, CAMADAS_DSA_TOTAL> dsa_k_fp8{};
    std::array<float*, CAMADAS_DSA_TOTAL> dsa_k_esc{};
    std::array<uint8_t*, CAMADAS_DSA_TOTAL> dsa_v_fp8{};
    std::array<float*, CAMADAS_DSA_TOTAL> dsa_v_esc{};
    std::array<uint8_t*, CAMADAS_DSA_TOTAL> dsa_idx_k_fp8{};
    std::array<float*, CAMADAS_DSA_TOTAL> dsa_idx_k_esc{};

    // Estados persistentes por vaga entre passos e durante lookahead assíncrono (`M <= 16`)
    uint16_t* buf_readout_passo = nullptr; ///< [M, 3072] BF16 estados ocultos finais pós-norm dos tokens da vaga
    uint16_t* buf_oculto_ultimo = nullptr; ///< [3072] BF16 estado oculto final pós-norm do último token confirmado
    uint16_t* buf_mtp_h = nullptr;         ///< [3072] BF16 estado oculto corrente da cadeia MTP desta vaga
    int32_t* buf_tokens_in = nullptr;      ///< [16] int32 tokens de entrada confirmados/rascunhados desta vaga
    int32_t* buf_token_out = nullptr;      ///< [16] int32 tokens de saída desta vaga
    uint16_t* buf_visao_emb = nullptr;     ///< [max_linhas_visao, 3072] BF16 embeddings Pixtral da requisição
    int32_t* buf_visao_idx = nullptr;      ///< [M] int32 índices em buf_visao_emb (-1 para texto)
    uint32_t max_linhas_visao = 0u;

    // Bloco host fixado cacheado (`hipHostMallocDefault`) para transferências assíncronas H2D/D2H leves
    void* bloco_host_fixado_ = nullptr;
    int32_t* h_tokens_in = nullptr;
    int32_t* h_visao_idx = nullptr;
    int32_t* h_token_out = nullptr;
    megakernel::amostragem::ParamAmostragemDev* h_param_amostragem = nullptr;

    std::vector<megakernel::host_win::BlocoPoolHostUnificado> alocacoes_;

    EstadoVagaMistral5HIP() = default;
    EstadoVagaMistral5HIP(const EstadoVagaMistral5HIP&) = delete;
    EstadoVagaMistral5HIP& operator=(const EstadoVagaMistral5HIP&) = delete;
    ~EstadoVagaMistral5HIP() { liberar(); }

    /**
     * Inicializa e zera toda a memória de uma vaga no Pool Host Unificado para `contexto` tokens e passos de até `max_m` tokens.
     *
     * @param contexto comprimento máximo da vaga (múltiplo de 16)
     * @param max_m máximo de tokens por passo (padrão 16)
     * @param linhas_visao capacidade de embeddings visuais Pixtral por vaga (`0` = texto puro)
     * @return void
     * @throws std::invalid_argument se `contexto` ou `max_m` forem inválidos
     * @throws std::runtime_error erro HIP ou falta de memória no Pool Host Unificado (com rollback integral)
     */
    void inicializar(uint32_t contexto, uint32_t max_m = 16, uint32_t linhas_visao = 0u) {
        if (contexto == 0 || (contexto % 16u) != 0u || max_m == 0 || max_m > 16u) {
            throw std::invalid_argument("EstadoVagaMistral5HIP: context must be a multiple of 16 and max_m in 1..16");
        }
        liberar();
        try {
            contexto_max = contexto;
            num_paginas = contexto / 16u;
            max_tokens_passo = max_m;
            max_linhas_visao = linhas_visao;
            posicao_atual = 0;
            mtp_kv_posicao = 0;
            ultimo_oculto_pronto = false;
            contaminada = false;
            passo_adiantado_pronto = false;
            fluxo_conjunto = nullptr;
            historico_tokens.clear();
            lookup_falhas_seguidas = 0u;
            lookup_pular_restantes = 0u;
            amostragem = {};

            if (hipStreamCreateWithFlags(&stream_exec, hipStreamNonBlocking) != hipSuccess) {
                stream_exec = nullptr;
                throw std::runtime_error("EstadoVagaMistral5HIP: hipStreamCreateWithFlags failed");
            }
            if (hipEventCreateWithFlags(&ev_fim_passo, hipEventDisableTiming) != hipSuccess ||
                hipEventCreateWithFlags(&ev_sinc_fluxo, hipEventDisableTiming) != hipSuccess) {
                throw std::runtime_error("EstadoVagaMistral5HIP: hipEventCreateWithFlags failed");
            }

            using namespace dimensoes_mistral5;
            constexpr size_t ALINHAMENTO_SUPER_VAGA = size_t(2) << 20;
            auto alinhar256 = [](size_t bytes) -> size_t {
                return std::max<size_t>(256u, ((bytes + 255u) / 256u) * 256u);
            };

            const size_t M = std::max<size_t>(max_m, 16u);
            size_t cursor_quente = 0u;
            auto reservar_q = [&](size_t bytes) -> size_t {
                const size_t off = cursor_quente;
                cursor_quente += alinhar256(bytes);
                return off;
            };
            size_t cursor_s = 0u;
            auto reservar_s = [&](size_t bytes) -> size_t {
                const size_t off = cursor_s;
                cursor_s += alinhar256(bytes);
                return off;
            };

            // Bloco 0 quente (~24,93 MiB nominais, <= 27 MiB brutos <= 46 MiB <= 64 MiB -> Segment 0 / GPU Dedicated).
            const size_t off_gdp_conv = reservar_q(size_t(VERSOES_GDP) * size_t(FLOATS_CONV_TOTAL) * sizeof(float));
            const size_t off_readout_passo = reservar_q(M * OCULTO * sizeof(uint16_t));
            const size_t off_oculto_ultimo = reservar_q(OCULTO * sizeof(uint16_t));
            const size_t off_mtp_h = reservar_q(OCULTO * sizeof(uint16_t));
            const size_t off_tab_pag = reservar_q(size_t(num_paginas) * sizeof(int32_t));
            const size_t off_param_amostragem = reservar_q(sizeof(megakernel::amostragem::ParamAmostragemDev));
            const size_t off_tokens_in = reservar_q(M * sizeof(int32_t));
            const size_t off_token_out = reservar_q(M * sizeof(int32_t));

            // Bloco 1 (zerado, Seg 3, 96 MiB + eventual Pixtral): `gdp_s_versoes`.
            const size_t off_gdp_s = reservar_s(size_t(VERSOES_GDP) * size_t(FLOATS_S_TOTAL) * sizeof(float));
            const size_t off_visao_emb = (max_linhas_visao > 0u)
                ? reservar_s(size_t(max_linhas_visao) * OCULTO * sizeof(uint16_t))
                : 0u;
            const size_t off_visao_idx = (max_linhas_visao > 0u) ? reservar_s(M * sizeof(int32_t)) : 0u;

            alocacoes_.reserve(3u);
            bool forcar_folga = false;
            uint8_t* base_quente = nullptr;
            size_t cap_quente = 0u;
            alocacoes_.push_back(alocar_alinhado_segmento0_m5(
                cursor_quente, ALINHAMENTO_SUPER_VAGA, base_quente, cap_quente, "EstadoVagaMistral5HIP::quente_seg0"));
            uint8_t* base_s = nullptr;
            size_t cap_s = 0u;
            alocacoes_.push_back(megakernel::host_win::alocar_alinhado_pool_host_unificado(
                cursor_s, ALINHAMENTO_SUPER_VAGA, base_s, cap_s, forcar_folga, "EstadoVagaMistral5HIP::gdp_s"));
            if (hipMemset(base_quente, 0, cursor_quente) != hipSuccess ||
                hipMemset(base_s, 0, cursor_s) != hipSuccess) {
                throw std::runtime_error("EstadoVagaMistral5HIP: hipMemset failure");
            }

            gdp_s_versoes = reinterpret_cast<float*>(base_s + off_gdp_s);
            gdp_conv_versoes = reinterpret_cast<float*>(base_quente + off_gdp_conv);
            usar_versao_gdp(0u);
            buf_readout_passo = reinterpret_cast<uint16_t*>(base_quente + off_readout_passo);
            buf_oculto_ultimo = reinterpret_cast<uint16_t*>(base_quente + off_oculto_ultimo);
            buf_mtp_h = reinterpret_cast<uint16_t*>(base_quente + off_mtp_h);
            tabela_paginas = reinterpret_cast<int32_t*>(base_quente + off_tab_pag);
            d_param_amostragem = reinterpret_cast<megakernel::amostragem::ParamAmostragemDev*>(base_quente + off_param_amostragem);
            buf_tokens_in = reinterpret_cast<int32_t*>(base_quente + off_tokens_in);
            buf_token_out = reinterpret_cast<int32_t*>(base_quente + off_token_out);
            if (max_linhas_visao > 0u) {
                buf_visao_emb = reinterpret_cast<uint16_t*>(base_s + off_visao_emb);
                buf_visao_idx = reinterpret_cast<int32_t*>(base_s + off_visao_idx);
            }

            std::vector<int32_t> mapa_ident(num_paginas);
            for (uint32_t p = 0; p < num_paginas; ++p) mapa_ident[p] = int32_t(p);
            if (hipMemcpy(tabela_paginas, mapa_ident.data(), size_t(num_paginas) * sizeof(int32_t), hipMemcpyHostToDevice) != hipSuccess) {
                throw std::runtime_error("EstadoVagaMistral5HIP: hipMemcpy of tabela_paginas failed");
            }

            // Super-bloco 2 (não zerado): 9 bancos paginados KV + indexador DSA FP8 contíguos num único bloco alinhado a 2 MiB.
            const size_t tam_k_fp8 = alinhar256(size_t(contexto) * DSA_DIM_CABECA);
            const size_t tam_k_esc = alinhar256(size_t(contexto) * sizeof(float));
            const size_t tam_v_fp8 = alinhar256(size_t(contexto) * DSA_DIM_CABECA);
            const size_t tam_v_esc = alinhar256(size_t(contexto) * sizeof(float));
            const size_t tam_ik_fp8 = alinhar256(size_t(contexto) * DSA_IDX_DIM);
            const size_t tam_ik_esc = alinhar256(size_t(contexto) * sizeof(float));
            const size_t passo_camada_kv = tam_k_fp8 + tam_v_fp8 + tam_ik_fp8 + tam_k_esc + tam_v_esc + tam_ik_esc;
            const size_t total_kv = size_t(CAMADAS_DSA_TOTAL) * passo_camada_kv;

            uint8_t* base_kv = nullptr;
            size_t cap_kv = 0u;
            alocacoes_.push_back(megakernel::host_win::alocar_alinhado_pool_host_unificado(
                total_kv, ALINHAMENTO_SUPER_VAGA, base_kv, cap_kv, forcar_folga, "EstadoVagaMistral5HIP::kv"));
            for (int i = 0; i < CAMADAS_DSA_TOTAL; ++i) {
                uint8_t* c = base_kv + size_t(i) * passo_camada_kv;
                dsa_k_fp8[i] = c;
                c += tam_k_fp8;
                dsa_v_fp8[i] = c;
                c += tam_v_fp8;
                dsa_idx_k_fp8[i] = c;
                c += tam_ik_fp8;
                dsa_k_esc[i] = reinterpret_cast<float*>(c);
                c += tam_k_esc;
                dsa_v_esc[i] = reinterpret_cast<float*>(c);
                c += tam_v_esc;
                dsa_idx_k_esc[i] = reinterpret_cast<float*>(c);
            }

            const auto alinhar64 = [](size_t n) -> size_t { return (n + 63u) & ~size_t(63u); };
            const size_t tam_tok_in = M * sizeof(int32_t);
            const size_t off_tok_in = 0u;
            const size_t off_vis_idx = alinhar64(off_tok_in + tam_tok_in);
            const size_t tam_vis_idx = (max_linhas_visao > 0u) ? (M * sizeof(int32_t)) : 0u;
            const size_t off_tok_out = alinhar64(off_vis_idx + tam_vis_idx);
            const size_t off_param_am = alinhar64(off_tok_out + M * sizeof(int32_t));
            const size_t total_fixado = alinhar64(off_param_am + sizeof(megakernel::amostragem::ParamAmostragemDev));
            const hipError_t e_hm = hipHostMalloc(&bloco_host_fixado_, total_fixado, hipHostMallocDefault);
            if (e_hm != hipSuccess || !bloco_host_fixado_) {
                if (e_hm == hipErrorOutOfMemory) (void)hipGetLastError();
                bloco_host_fixado_ = nullptr;
                throw std::runtime_error("EstadoVagaMistral5HIP: hipHostMallocDefault failure");
            }
            std::memset(bloco_host_fixado_, 0, total_fixado);
            auto* base_h = static_cast<uint8_t*>(bloco_host_fixado_);
            h_tokens_in = reinterpret_cast<int32_t*>(base_h + off_tok_in);
            h_visao_idx = (max_linhas_visao > 0u) ? reinterpret_cast<int32_t*>(base_h + off_vis_idx) : nullptr;
            h_token_out = reinterpret_cast<int32_t*>(base_h + off_tok_out);
            h_param_amostragem = reinterpret_cast<megakernel::amostragem::ParamAmostragemDev*>(base_h + off_param_am);
        } catch (...) {
            liberar();
            throw;
        }
    }

    /**
     * Troca a versão atual do estado GDP.
     *
     * @param versao índice no anel (reduzido módulo `VERSOES_GDP`)
     * @return void
     */
    void usar_versao_gdp(uint32_t versao) {
        versao_gdp = versao % VERSOES_GDP;
        gdp_estado_s_bloco = gdp_s_versoes + uint64_t(versao_gdp) * FLOATS_S_TOTAL;
        gdp_conv_bloco = gdp_conv_versoes + uint64_t(versao_gdp) * FLOATS_CONV_TOTAL;
        for (int i = 0; i < dimensoes_mistral5::CAMADAS_GDP; ++i) {
            gdp_estado_s[i] = gdp_estado_s_bloco + uint64_t(i) * FLOATS_S_POR_CAMADA;
            gdp_conv_q[i] = gdp_conv_bloco + uint64_t(i) * FLOATS_CONV_POR_CAMADA;
        }
    }

    /** @return void @llmdoc Sincroniza e destrói o stream e os eventos da vaga, e libera o bloco host fixado e todos os buffers do Pool Host Unificado sem lançar. */
    void liberar() noexcept {
        if (stream_exec) { (void)hipStreamSynchronize(stream_exec); }
        if (ev_sinc_fluxo) { (void)hipEventDestroy(ev_sinc_fluxo); ev_sinc_fluxo = nullptr; }
        if (ev_fim_passo) { (void)hipEventDestroy(ev_fim_passo); ev_fim_passo = nullptr; }
        if (stream_exec) { (void)hipStreamDestroy(stream_exec); stream_exec = nullptr; }
        if (bloco_host_fixado_) { (void)hipHostFree(bloco_host_fixado_); bloco_host_fixado_ = nullptr; }
        h_tokens_in = nullptr;
        h_visao_idx = nullptr;
        h_token_out = nullptr;
        h_param_amostragem = nullptr;
        for (auto it = alocacoes_.rbegin(); it != alocacoes_.rend(); ++it) {
            megakernel::host_win::liberar_pool_host_unificado(*it);
        }
        alocacoes_.clear();
        gdp_estado_s_bloco = nullptr;
        gdp_conv_bloco = nullptr;
        gdp_s_versoes = nullptr;
        gdp_conv_versoes = nullptr;
        versao_gdp = 0u;
        plano_mtp = {};
        passo_adiantado_pronto = false;
        fluxo_conjunto = nullptr;
        d_param_amostragem = nullptr;
        amostragem = {};
        buf_readout_passo = nullptr;
        buf_oculto_ultimo = nullptr;
        buf_mtp_h = nullptr;
        buf_tokens_in = nullptr;
        buf_token_out = nullptr;
        buf_visao_emb = nullptr;
        buf_visao_idx = nullptr;
        max_linhas_visao = 0u;
        contexto_max = 0;
        num_paginas = 0;
        posicao_atual = 0;
        mtp_kv_posicao = 0;
        ultimo_oculto_pronto = false;
        contaminada = false;
        historico_tokens.clear();
        lookup_falhas_seguidas = 0u;
        lookup_pular_restantes = 0u;
    }
};

/**
 * Arena transitória compartilhada de passo/cabeça (`M_PASSO = 16`, `~14,65 MiB` nominais `<= 17 MiB` brutos no `Segment 0`
 * `GPU Dedicated`) para decode, verify especulativo `M <= 4`, passos conjuntos `B = 2..4` (`M <= 16`) e draft `mtp_layers.0`
 * em lote (`M_draft <= 4`), com sincronização GPU-GPU por evento (`0` `hipStreamSynchronize`).
 */
struct ArenaPassoMistral5HIP {
    static constexpr uint32_t M_PASSO = 16u;
    bool pronta = false;

    uint16_t* wide_buf = nullptr;          ///< [16, 3, 3072] BF16
    uint16_t* x_norm = nullptr;            ///< [16, 3072] BF16
    uint16_t* x_idx_q_norm = nullptr;      ///< [16, 3072] BF16
    uint16_t* x_moe_norm = nullptr;        ///< [16, 3072] BF16
    uint16_t* y_bloco = nullptr;           ///< [16, 3072] BF16
    uint16_t* y_moe = nullptr;             ///< [16, 3072] BF16
    uint16_t* buf_readout_passo = nullptr; ///< [16, 3072] BF16
    uint16_t* buf_mtp_h0 = nullptr;        ///< [16, 3072] BF16
    uint16_t* buf_draft_h = nullptr;       ///< [4, 3072] BF16 scratch contíguo do draft `mtp_layers.0` em lote
    uint16_t* buf_q = nullptr;             ///< [16, 4096] BF16
    uint16_t* buf_k = nullptr;             ///< [16, 256] BF16
    uint16_t* buf_v = nullptr;             ///< [16, 256] BF16
    uint16_t* buf_gdp_in = nullptr;        ///< [16, 18432] BF16
    uint16_t* buf_gdp_bd = nullptr;        ///< [16, 96] BF16
    uint16_t* buf_o_gdp = nullptr;         ///< [16, 1536] BF16
    uint16_t* buf_idx_q = nullptr;         ///< [16, 512] BF16
    uint16_t* buf_idx_k = nullptr;         ///< [16, 128] BF16
    uint16_t* buf_idx_w = nullptr;         ///< [16, 4] BF16
    uint16_t* buf_ffn_inter = nullptr;     ///< [16, 12288] BF16
    float* buf_router_logits = nullptr;    ///< [16, 512] FP32
    int32_t* buf_expert_ids = nullptr;     ///< [16, 10] int32
    float* buf_expert_pesos = nullptr;     ///< [16, 10] FP32
    uint16_t* buf_latente_in = nullptr;    ///< [16, 768] BF16
    uint16_t* buf_latente_norm = nullptr;  ///< [16, 768] BF16
    uint16_t* buf_moe_h = nullptr;         ///< [16, 10, 4096] BF16
    float* buf_moe_parcial_f32 = nullptr;  ///< [16, 10, MOE_W2_PARTES, 768] FP32
    float* buf_dsa_parciais = nullptr;     ///< [16, 32, 4128] FP32
    uint16_t* buf_mtp_cat = nullptr;       ///< [16, 6144] BF16

    // Buffers pré-alocados da cabeça `lm_head` para `TM ∈ {1, 4, 8, 16}` (`P1.2`)
    uint16_t* buf_lm_x_triagem = nullptr;  ///< [16, 3072] BF16 mascarado para `mistral5_cabeca_triagem_wmma_m16`
    uint16_t* buf_lm_x_exato = nullptr;    ///< [16, 64] BF16 colunas exatas da triagem WMMA
    float* buf_lm_soma_x = nullptr;        ///< [16] FP32
    float* buf_lm_norma_x = nullptr;       ///< [16] FP32
    uint32_t* buf_lm_xf16 = nullptr;       ///< [16, 1536] U32 pares FP16 para refino INT8 e `lm_head` `TM = 16`
    megakernel::mistral5::ParcialCabecaM5* buf_lm_parcial = nullptr; ///< [80 * 16] redução inter-blocos do refino
    megakernel::amostragem::EstadoSorteio* buf_amostra = nullptr;    ///< [16] redução do sorteio com `top_p`/`top_k`
    unsigned long long* buf_lm_melhor = nullptr; ///< [16] linha de maior estimativa / argmax inline
    int32_t* buf_lm_nfin = nullptr;        ///< [16] detector de não-finito
    unsigned int* buf_lm_ticket = nullptr; ///< [1] contador atômico de último bloco do refino
    int32_t* buf_tok_corte = nullptr;      ///< [16] tokens sorteados das linhas com `corta_vocabulario`
    int32_t* buf_io_passo = nullptr;       ///< [32] `[buf_tokens_in[0..15] || buf_token_out[0..15]]` contíguos para D2H único
    int32_t* buf_tokens_in = nullptr;      ///< alias `&buf_io_passo[0]`
    int32_t* buf_token_out = nullptr;      ///< alias `&buf_io_passo[16]`

    void* bloco_host_pin_ = nullptr;
    int32_t* h_tokens_init = nullptr;      ///< [16] staging H2D consolidado das âncoras + Prompt Lookup
    int32_t* h_conjunto_io = nullptr;      ///< [32] staging D2H consolidado do passo conjunto (`tokens_in` + `token_out`)

    hipEvent_t ev_arena_livre = nullptr;
    hipStream_t ultimo_stream = nullptr;

    megakernel::host_win::BlocoPoolHostUnificado bloco_seg0_{};
    megakernel::host_win::BlocoPoolHostUnificado bloco_vocab_fallback_{};
    float* fallback_logits_vocab_ = nullptr;
    float* fallback_lm_sup_ = nullptr;

    ArenaPassoMistral5HIP() = default;
    ArenaPassoMistral5HIP(const ArenaPassoMistral5HIP&) = delete;
    ArenaPassoMistral5HIP& operator=(const ArenaPassoMistral5HIP&) = delete;
    ~ArenaPassoMistral5HIP() { liberar(); }

    /** Garante a alocação única da arena de passo `M = 16` no `Segment 0` (`<= 17 MiB <= 46 MiB <= 64 MiB`). */
    void garantir() {
        if (pronta) return;
        using namespace dimensoes_mistral5;
        constexpr size_t ALINHAMENTO_BASE = size_t(2) << 20;
        const size_t M = M_PASSO;
        auto alinhar256 = [](size_t bytes) -> size_t {
            return std::max<size_t>(256u, ((bytes + 255u) / 256u) * 256u);
        };
        size_t cur = 0u;
        auto res = [&](size_t bytes) -> size_t {
            const size_t off = cur;
            cur += alinhar256(bytes);
            return off;
        };

        const size_t off_moe_parcial = res(M * TOPK * megakernel::mistral5::MOE_W2_PARTES * MOE_LATENTE * sizeof(float));
        const size_t off_dsa_parciais = res(
            M * megakernel::mistral5::DSA_PEDACOS_DECODE * megakernel::mistral5::DSA_FLOATS_PARCIAL * sizeof(float));
        const size_t off_moe_h = res(M * TOPK * MOE_INTERMEDIARIO * sizeof(uint16_t));
        const size_t off_gdp_in = res(M * (GDP_DIM_Q + GDP_DIM_K + GDP_DIM_V + GDP_DIM_SAIDA) * sizeof(uint16_t));
        const size_t off_ffn_inter = res(M * DENSA_INTERMEDIARIO * sizeof(uint16_t));
        const size_t off_wide_buf = res(M * WIDE_RESIDUAL_LARGURA * sizeof(uint16_t));
        const size_t off_mtp_cat = res(M * 2u * OCULTO * sizeof(uint16_t));
        const size_t off_q = res(M * DSA_DIM_Q * sizeof(uint16_t));
        const size_t off_x_norm = res(M * OCULTO * sizeof(uint16_t));
        const size_t off_x_idx_q_norm = res(M * OCULTO * sizeof(uint16_t));
        const size_t off_x_moe_norm = res(M * OCULTO * sizeof(uint16_t));
        const size_t off_y_bloco = res(M * OCULTO * sizeof(uint16_t));
        const size_t off_y_moe = res(M * OCULTO * sizeof(uint16_t));
        const size_t off_readout = res(M * OCULTO * sizeof(uint16_t));
        const size_t off_mtp_h0 = res(M * OCULTO * sizeof(uint16_t));
        const size_t off_draft_h = res(4u * OCULTO * sizeof(uint16_t));
        const size_t off_lm_x_triagem = res(M * OCULTO * sizeof(uint16_t));
        const size_t off_lm_xf16 = res(M * size_t(OCULTO / 2u) * sizeof(uint32_t));
        const size_t off_amostra = res(M * sizeof(megakernel::amostragem::EstadoSorteio));
        const size_t off_router_logits = res(M * EXPERTS * sizeof(float));
        const size_t off_o_gdp = res(M * GDP_DIM_SAIDA * sizeof(uint16_t));
        const size_t off_latente_in = res(M * MOE_LATENTE * sizeof(uint16_t));
        const size_t off_latente_norm = res(M * MOE_LATENTE * sizeof(uint16_t));
        const size_t off_idx_q = res(M * DSA_IDX_DIM_Q * sizeof(uint16_t));
        const size_t off_k = res(M * DSA_DIM_CABECA * sizeof(uint16_t));
        const size_t off_v = res(M * DSA_DIM_CABECA * sizeof(uint16_t));
        const size_t off_lm_parcial = res(
            size_t(megakernel::mistral5::M5_CABECA_BLOCOS) * M * sizeof(megakernel::mistral5::ParcialCabecaM5));
        const size_t off_idx_k = res(M * DSA_IDX_DIM * sizeof(uint16_t));
        const size_t off_gdp_bd = res(M * (GDP_LINHAS_BETA + GDP_LINHAS_DECAY) * sizeof(uint16_t));
        const size_t off_lm_x_exato = res(M * size_t(megakernel::mistral5::M5_CABECA_EXATAS) * sizeof(uint16_t));
        const size_t off_expert_ids = res(M * TOPK * sizeof(int32_t));
        const size_t off_expert_pesos = res(M * TOPK * sizeof(float));
        const size_t off_idx_w = res(M * DSA_IDX_CABECAS * sizeof(uint16_t));
        const size_t off_lm_soma_x = res(M * sizeof(float));
        const size_t off_lm_norma_x = res(M * sizeof(float));
        const size_t off_lm_melhor = res(M * sizeof(unsigned long long));
        const size_t off_lm_nfin = res(M * sizeof(int32_t));
        const size_t off_lm_ticket = res(sizeof(unsigned int));
        const size_t off_tok_corte = res(M * sizeof(int32_t));
        const size_t off_io_passo = res(2u * M * sizeof(int32_t));

        try {
            if (hipEventCreateWithFlags(&ev_arena_livre, hipEventDisableTiming) != hipSuccess) {
                ev_arena_livre = nullptr;
                throw std::runtime_error("ArenaPassoMistral5HIP: hipEventCreateWithFlags failed");
            }
            uint8_t* base = nullptr;
            size_t cap = 0u;
            bloco_seg0_ = alocar_alinhado_segmento0_m5(cur, ALINHAMENTO_BASE, base, cap, "ArenaPassoMistral5HIP::seg0");
            if (hipMemset(base, 0, cur) != hipSuccess) {
                throw std::runtime_error("ArenaPassoMistral5HIP: hipMemset failure");
            }

            buf_moe_parcial_f32 = reinterpret_cast<float*>(base + off_moe_parcial);
            buf_dsa_parciais = reinterpret_cast<float*>(base + off_dsa_parciais);
            buf_moe_h = reinterpret_cast<uint16_t*>(base + off_moe_h);
            buf_gdp_in = reinterpret_cast<uint16_t*>(base + off_gdp_in);
            buf_ffn_inter = reinterpret_cast<uint16_t*>(base + off_ffn_inter);
            wide_buf = reinterpret_cast<uint16_t*>(base + off_wide_buf);
            buf_mtp_cat = reinterpret_cast<uint16_t*>(base + off_mtp_cat);
            buf_q = reinterpret_cast<uint16_t*>(base + off_q);
            x_norm = reinterpret_cast<uint16_t*>(base + off_x_norm);
            x_idx_q_norm = reinterpret_cast<uint16_t*>(base + off_x_idx_q_norm);
            x_moe_norm = reinterpret_cast<uint16_t*>(base + off_x_moe_norm);
            y_bloco = reinterpret_cast<uint16_t*>(base + off_y_bloco);
            y_moe = reinterpret_cast<uint16_t*>(base + off_y_moe);
            buf_readout_passo = reinterpret_cast<uint16_t*>(base + off_readout);
            buf_mtp_h0 = reinterpret_cast<uint16_t*>(base + off_mtp_h0);
            buf_draft_h = reinterpret_cast<uint16_t*>(base + off_draft_h);
            buf_lm_x_triagem = reinterpret_cast<uint16_t*>(base + off_lm_x_triagem);
            buf_lm_xf16 = reinterpret_cast<uint32_t*>(base + off_lm_xf16);
            buf_amostra = reinterpret_cast<megakernel::amostragem::EstadoSorteio*>(base + off_amostra);
            buf_router_logits = reinterpret_cast<float*>(base + off_router_logits);
            buf_o_gdp = reinterpret_cast<uint16_t*>(base + off_o_gdp);
            buf_latente_in = reinterpret_cast<uint16_t*>(base + off_latente_in);
            buf_latente_norm = reinterpret_cast<uint16_t*>(base + off_latente_norm);
            buf_idx_q = reinterpret_cast<uint16_t*>(base + off_idx_q);
            buf_k = reinterpret_cast<uint16_t*>(base + off_k);
            buf_v = reinterpret_cast<uint16_t*>(base + off_v);
            buf_lm_parcial = reinterpret_cast<megakernel::mistral5::ParcialCabecaM5*>(base + off_lm_parcial);
            buf_idx_k = reinterpret_cast<uint16_t*>(base + off_idx_k);
            buf_gdp_bd = reinterpret_cast<uint16_t*>(base + off_gdp_bd);
            buf_lm_x_exato = reinterpret_cast<uint16_t*>(base + off_lm_x_exato);
            buf_expert_ids = reinterpret_cast<int32_t*>(base + off_expert_ids);
            buf_expert_pesos = reinterpret_cast<float*>(base + off_expert_pesos);
            buf_idx_w = reinterpret_cast<uint16_t*>(base + off_idx_w);
            buf_lm_soma_x = reinterpret_cast<float*>(base + off_lm_soma_x);
            buf_lm_norma_x = reinterpret_cast<float*>(base + off_lm_norma_x);
            buf_lm_melhor = reinterpret_cast<unsigned long long*>(base + off_lm_melhor);
            buf_lm_nfin = reinterpret_cast<int32_t*>(base + off_lm_nfin);
            buf_lm_ticket = reinterpret_cast<unsigned int*>(base + off_lm_ticket);
            buf_tok_corte = reinterpret_cast<int32_t*>(base + off_tok_corte);
            buf_io_passo = reinterpret_cast<int32_t*>(base + off_io_passo);
            buf_tokens_in = buf_io_passo;
            buf_token_out = buf_io_passo + M;

            const size_t total_pin = 256u;
            const hipError_t e_hm = hipHostMalloc(&bloco_host_pin_, total_pin, hipHostMallocDefault);
            if (e_hm != hipSuccess || !bloco_host_pin_) {
                if (e_hm == hipErrorOutOfMemory) (void)hipGetLastError();
                bloco_host_pin_ = nullptr;
                throw std::runtime_error("ArenaPassoMistral5HIP: hipHostMallocDefault failure");
            }
            std::memset(bloco_host_pin_, 0, total_pin);
            auto* hp = static_cast<uint8_t*>(bloco_host_pin_);
            h_tokens_init = reinterpret_cast<int32_t*>(hp);
            h_conjunto_io = reinterpret_cast<int32_t*>(hp + 64u);
            ultimo_stream = nullptr;
            pronta = true;
        } catch (...) {
            liberar();
            throw;
        }
    }

    /** Insere barreira GPU-GPU caso a arena tenha sido usada por outro stream antes de `st` (`0` espera na CPU). */
    void sincronizar_fluxo(hipStream_t st) {
        if (ultimo_stream != nullptr && ultimo_stream != st) {
            if (hipStreamWaitEvent(st, ev_arena_livre, 0u) != hipSuccess) {
                throw std::runtime_error("ArenaPassoMistral5HIP: hipStreamWaitEvent failed");
            }
        }
    }

    /** Registra o fim do uso da arena em `st` para handoff GPU-GPU ao próximo stream. */
    void registrar_fluxo(hipStream_t st) {
        if (hipEventRecord(ev_arena_livre, st) != hipSuccess) {
            throw std::runtime_error("ArenaPassoMistral5HIP: hipEventRecord failed");
        }
        ultimo_stream = st;
    }

    /**
     * Retorna `{buf_logits_vocab, buf_lm_sup}` para até `16 × 262.144` FP32 (`32 MiB`), reaproveitando sem custo adicional
     * de VRAM o `buf_gdp_in` (`144 MiB` em `Seg 3`) quando `ar_prefill_base != nullptr`.
     */
    std::pair<float*, float*> obter_vocab(uint16_t* ar_prefill_gdp_in) {
        constexpr size_t FLOATS_16_VOCAB = size_t(M_PASSO) * size_t(dimensoes_mistral5::VOCABULARIO);
        if (ar_prefill_gdp_in != nullptr) {
            float* base_f = reinterpret_cast<float*>(ar_prefill_gdp_in);
            return {base_f, base_f + FLOATS_16_VOCAB};
        }
        if (!bloco_vocab_fallback_.ativo()) {
            const size_t bytes_fb = 2u * FLOATS_16_VOCAB * sizeof(float);
            bloco_vocab_fallback_ = megakernel::host_win::alocar_pool_host_unificado(
                bytes_fb, "ArenaPassoMistral5HIP::vocab_fallback");
            fallback_logits_vocab_ = static_cast<float*>(bloco_vocab_fallback_.ptr_gpu);
            fallback_lm_sup_ = fallback_logits_vocab_ + FLOATS_16_VOCAB;
        }
        return {fallback_logits_vocab_, fallback_lm_sup_};
    }

    /**
     * Sincroniza o evento próprio `ev_arena_livre` (se houver trabalho pendente registrado em `ultimo_stream`) e libera
     * os recursos da arena sem tocar em `hipStream_t` externo potencialmente já destruído.
     *
     * @return void
     * @llmdoc Seguro qualquer que seja a ordem de destruição entre `EstadoVagaMistral5HIP` e `ExecutorMistral5HIP`.
     */
    void liberar() noexcept {
        if (ultimo_stream != nullptr && ev_arena_livre != nullptr) {
            (void)hipEventSynchronize(ev_arena_livre);
        }
        ultimo_stream = nullptr;
        if (ev_arena_livre) { (void)hipEventDestroy(ev_arena_livre); ev_arena_livre = nullptr; }
        if (bloco_host_pin_) { (void)hipHostFree(bloco_host_pin_); bloco_host_pin_ = nullptr; }
        h_tokens_init = nullptr;
        h_conjunto_io = nullptr;
        megakernel::host_win::liberar_pool_host_unificado(bloco_vocab_fallback_);
        fallback_logits_vocab_ = nullptr;
        fallback_lm_sup_ = nullptr;
        megakernel::host_win::liberar_pool_host_unificado(bloco_seg0_);
        pronta = false;
    }
};

/**
 * Arena compartilhada única (`~1.059 MiB`, independente do número de vagas) para prefill WMMA ladrilhado em blocos
 * de até `M_MAX = 4096` tokens no `ExecutorMistral5HIP`, reservada na abertura por `reservar_arena` quando o
 * contexto passa de `2048` (senão, alocada na primeira chamada de prefill).
 *
 * @llmdoc Mantém `EstadoVagaMistral5HIP` compacto para decode/verify (`M <= 16`) enquanto libera blocos de até 4.096
 *   tokens com reuso `64×`/`128×` em GEMM WMMA e `~40×` nos experts Delta-E8M0 do Latent MoE. Os buffers `*_dsa_lote`
 *   também servem o decode e o draft MTP acima de `2048` tokens; é seguro porque o motor executa uma vaga por vez e
 *   sincroniza o fluxo ao fim de cada passo.
 */
struct ArenaPrefillMistral5HIP {
    static constexpr uint32_t M_MAX = 4096u;
    static constexpr uint32_t MOE_MT_PREFILL = 64u;
    static constexpr uint32_t MOE_PASSAS_MAX =
        uint32_t(dimensoes_mistral5::EXPERTS) + (M_MAX * uint32_t(dimensoes_mistral5::TOPK) - 1u) / MOE_MT_PREFILL;
    static constexpr uint32_t DSA_LOTE_MAX_M = M_MAX;
    static constexpr uint32_t DSA_LOTE_SCORES_MALL_FLOATS = 8u * 1024u * 1024u;  ///< 32 MiB nominais (~25..27 MiB triângulo causal na MALL)
    static constexpr uint32_t DSA_LOTE_MIN_SATURACAO = 320u;                     ///< 2 ondas cheias de 160 CTAs nos 20 WGPs em 32k..262k
    static constexpr size_t DSA_LOTE_SCORES_CAP_FLOATS =
        (size_t(M_MAX) * dimensoes_mistral5::TOPK * dimensoes_mistral5::MOE_INTERMEDIARIO * sizeof(uint16_t)) / sizeof(float);
    static_assert(size_t(DSA_LOTE_MAX_M) * dimensoes_mistral5::DSA_TOPK * sizeof(int32_t) <=
                      size_t(M_MAX) * dimensoes_mistral5::TOPK * dimensoes_mistral5::MOE_LATENTE * sizeof(float),
                  "buf_moe_parcial_f32 must accommodate DSA top-k indices for DSA_LOTE_MAX_M tokens");
    bool pronta = false;

    uint16_t* wide_buf = nullptr;          ///< [M_MAX, 3, 3072] BF16
    uint16_t* x_norm = nullptr;            ///< [M_MAX, 3072 + folga] BF16
    uint16_t* x_idx_q_norm = nullptr;      ///< [M_MAX, 3072] BF16
    uint16_t* x_moe_norm = nullptr;        ///< [M_MAX, 3072 + folga] BF16
    uint16_t* y_bloco = nullptr;           ///< [M_MAX, 3072] BF16
    uint16_t* y_moe = nullptr;             ///< [M_MAX, 3072] BF16
    uint16_t* buf_readout_passo = nullptr; ///< [M_MAX, 3072] BF16
    uint16_t* buf_mtp_h0 = nullptr;        ///< [M_MAX, 3072] BF16
    uint16_t* buf_gdp_in = nullptr;        ///< [M_MAX, 18432] BF16
    uint16_t* buf_gdp_bd = nullptr;        ///< [M_MAX, 96] BF16
    uint16_t* buf_o_gdp = nullptr;         ///< [M_MAX, 1536] BF16
    uint16_t* buf_q = nullptr;             ///< [M_MAX, 4096] BF16
    uint16_t* buf_k = nullptr;             ///< [M_MAX, 256] BF16
    uint16_t* buf_v = nullptr;             ///< [M_MAX, 256] BF16
    uint16_t* buf_idx_q = nullptr;         ///< [M_MAX, 512] BF16
    uint16_t* buf_idx_k = nullptr;         ///< [M_MAX, 128] BF16
    uint16_t* buf_idx_w = nullptr;         ///< [M_MAX, 4] BF16
    uint16_t* buf_ffn_inter = nullptr;     ///< [M_MAX, 12288 + folga] BF16
    float* buf_router_logits = nullptr;    ///< [M_MAX, 512] FP32
    int32_t* buf_expert_ids = nullptr;     ///< [M_MAX, 10] int32
    float* buf_expert_pesos = nullptr;     ///< [M_MAX, 10] FP32
    uint16_t* buf_latente_in = nullptr;    ///< [M_MAX, 768] BF16
    uint16_t* buf_latente_norm = nullptr;  ///< [M_MAX, 768] BF16
    uint16_t* buf_moe_h = nullptr;         ///< [M_MAX * 10, 4096] BF16 em ladrilhos (`pos_moe_h_m5`)
    float* buf_moe_parcial_f32 = nullptr;  ///< [M_MAX, 10, 768] FP32
    uint32_t* buf_cnt_exp = nullptr;       ///< [512] uint32
    uint32_t* buf_off_exp = nullptr;       ///< [512] uint32
    uint16_t* buf_passa_exp = nullptr;     ///< [MOE_PASSAS_MAX] uint16 expert_id de cada passada paralela
    uint16_t* buf_passa_p0 = nullptr;      ///< [MOE_PASSAS_MAX] uint16 deslocamento p0 de cada passada paralela
    uint32_t* buf_num_passas = nullptr;    ///< [1] uint32 total efetivo de passadas ativas
    uint16_t* buf_moe_usadas = nullptr;    ///< [MOE_PASSAS_MAX, 4096 / 16] uint16 linhas de `w1` com ativação, por passada
    uint16_t* buf_pares_tok = nullptr;     ///< [M_MAX * 10] uint16
    uint8_t* buf_pares_slot = nullptr;     ///< [M_MAX * 10] uint8
    uint16_t* buf_mtp_cat = nullptr;       ///< [M_MAX, 6144] BF16
    int32_t* buf_tokens_in = nullptr;      ///< [M_MAX] int32
    int32_t* buf_visao_idx = nullptr;      ///< [M_MAX] int32
    hipStream_t st_aux = nullptr;          ///< fluxo auxiliar não-bloqueante para sobreposição zero-drain NPU + GPU
    hipEvent_t ev_fork = nullptr;          ///< evento de bifurcação `st -> st_aux` sem medição de tempo
    hipEvent_t ev_join = nullptr;          ///< evento de junção `st_aux -> st` sem medição de tempo
    hipEvent_t ev_pin[2] = {nullptr, nullptr}; ///< eventos de conclusão das cópias H2D de cada turno fixado
    bool pin_em_uso[2] = {false, false};   ///< verdadeiro após gravar `ev_pin[slot]` em `st`
    void* bloco_host_pin_ = nullptr;       ///< staging host fixado de 2 turnos + latch coerente `erro_npu`
    int32_t* h_tokens_pin[2] = {nullptr, nullptr};
    int32_t* h_visao_pin[2] = {nullptr, nullptr};
    uint32_t* h_erro_npu = nullptr;
    uint32_t* d_erro_npu = nullptr;
    uint32_t turno_pin = 0u;
    std::vector<megakernel::host_win::BlocoPoolHostUnificado> alocacoes_;

    ArenaPrefillMistral5HIP() = default;
    ArenaPrefillMistral5HIP(const ArenaPrefillMistral5HIP&) = delete;
    ArenaPrefillMistral5HIP& operator=(const ArenaPrefillMistral5HIP&) = delete;
    ~ArenaPrefillMistral5HIP() { liberar(); }

    /**
     * @return void
     * @llmdoc Empacota os 36 buffers quentes de prefill de `M_MAX` tokens em 2 super-blocos contíguos alinhados a
     *   `2 MiB` (sub-offsets alinhados a `4096 B` / `256 B`) no Pool Host Unificado na primeira chamada, reduzindo
     *   fragmentação e TLB misses em WDDM `Seg 3` / GTT.
     */
    void garantir() {
        if (pronta) return;
        using namespace dimensoes_mistral5;
        constexpr size_t ALINHAMENTO_SUPER_ARENA = size_t(2) << 20;
        constexpr size_t FOLGA = megakernel::mistral5::FOLGA_LINHA_M5;
        const size_t M = M_MAX;
        auto alinhar = [](size_t bytes, size_t al) -> size_t {
            return std::max<size_t>(256u, (bytes + al - 1u) & ~(al - 1u));
        };

        try {
            alocacoes_.reserve(2u);
            bool forcar_folga = false;

            // Super-bloco 0 (~547,28 MiB): ativações densas, GDP, DSA e MTP (todos múltiplos exatos de 16 KiB).
            size_t cur0 = 0u;
            auto res0 = [&](size_t bytes) -> size_t {
                const size_t off = cur0;
                cur0 += alinhar(bytes, 4096u);
                return off;
            };
            const size_t off_wide = res0(M * WIDE_RESIDUAL_LARGURA * sizeof(uint16_t));
            const size_t off_gdp_in = res0(M * (GDP_DIM_Q + GDP_DIM_K + GDP_DIM_V + GDP_DIM_SAIDA) * sizeof(uint16_t));
            const size_t off_ffn_inter = res0(M * (DENSA_INTERMEDIARIO + FOLGA) * sizeof(uint16_t));
            const size_t off_mtp_cat = res0(M * 2u * OCULTO * sizeof(uint16_t));
            const size_t off_q = res0(M * DSA_DIM_Q * sizeof(uint16_t));
            const size_t off_x_norm = res0(M * (OCULTO + FOLGA) * sizeof(uint16_t));
            const size_t off_x_moe_norm = res0(M * (OCULTO + FOLGA) * sizeof(uint16_t));
            const size_t off_x_idx_q_norm = res0(M * OCULTO * sizeof(uint16_t));
            const size_t off_y_bloco = res0(M * OCULTO * sizeof(uint16_t));
            const size_t off_y_moe = res0(M * OCULTO * sizeof(uint16_t));
            const size_t off_readout = res0(M * OCULTO * sizeof(uint16_t));
            const size_t off_mtp_h0 = res0(M * OCULTO * sizeof(uint16_t));
            const size_t off_o_gdp = res0(M * GDP_DIM_SAIDA * sizeof(uint16_t));
            const size_t off_idx_q = res0(M * DSA_IDX_DIM_Q * sizeof(uint16_t));
            const size_t off_k = res0(M * DSA_DIM_CABECA * sizeof(uint16_t));
            const size_t off_v = res0(M * DSA_DIM_CABECA * sizeof(uint16_t));
            const size_t off_idx_k = res0(M * DSA_IDX_DIM * sizeof(uint16_t));
            const size_t off_gdp_bd = res0(M * (GDP_LINHAS_BETA + GDP_LINHAS_DECAY) * sizeof(uint16_t));
            const size_t off_idx_w = res0(M * DSA_IDX_CABECAS * sizeof(uint16_t));
            const size_t off_tok_in = res0(M * sizeof(int32_t));
            const size_t off_vis_idx = res0(M * sizeof(int32_t));

            uint8_t* base0 = nullptr;
            size_t cap0 = 0u;
            alocacoes_.push_back(megakernel::host_win::alocar_alinhado_pool_host_unificado(
                cur0, ALINHAMENTO_SUPER_ARENA, base0, cap0, forcar_folga, "ArenaPrefillMistral5HIP::ativacoes"));

            wide_buf = reinterpret_cast<uint16_t*>(base0 + off_wide);
            buf_gdp_in = reinterpret_cast<uint16_t*>(base0 + off_gdp_in);
            buf_ffn_inter = reinterpret_cast<uint16_t*>(base0 + off_ffn_inter);
            buf_mtp_cat = reinterpret_cast<uint16_t*>(base0 + off_mtp_cat);
            buf_q = reinterpret_cast<uint16_t*>(base0 + off_q);
            x_norm = reinterpret_cast<uint16_t*>(base0 + off_x_norm);
            x_moe_norm = reinterpret_cast<uint16_t*>(base0 + off_x_moe_norm);
            x_idx_q_norm = reinterpret_cast<uint16_t*>(base0 + off_x_idx_q_norm);
            y_bloco = reinterpret_cast<uint16_t*>(base0 + off_y_bloco);
            y_moe = reinterpret_cast<uint16_t*>(base0 + off_y_moe);
            buf_readout_passo = reinterpret_cast<uint16_t*>(base0 + off_readout);
            buf_mtp_h0 = reinterpret_cast<uint16_t*>(base0 + off_mtp_h0);
            buf_o_gdp = reinterpret_cast<uint16_t*>(base0 + off_o_gdp);
            buf_idx_q = reinterpret_cast<uint16_t*>(base0 + off_idx_q);
            buf_k = reinterpret_cast<uint16_t*>(base0 + off_k);
            buf_v = reinterpret_cast<uint16_t*>(base0 + off_v);
            buf_idx_k = reinterpret_cast<uint16_t*>(base0 + off_idx_k);
            buf_gdp_bd = reinterpret_cast<uint16_t*>(base0 + off_gdp_bd);
            buf_idx_w = reinterpret_cast<uint16_t*>(base0 + off_idx_w);
            buf_tokens_in = reinterpret_cast<int32_t*>(base0 + off_tok_in);
            buf_visao_idx = reinterpret_cast<int32_t*>(base0 + off_vis_idx);

            // Super-bloco 1 (~465,17 MiB): buffers quentes do Latent MoE CSR e scratch em lote do Lightning Indexer DSA.
            size_t cur1 = 0u;
            auto res1 = [&](size_t bytes, size_t al_sub) -> size_t {
                cur1 = (cur1 + al_sub - 1u) & ~(al_sub - 1u);
                const size_t off = cur1;
                cur1 += alinhar(bytes, 256u);
                return off;
            };
            const size_t off_moe_h = res1(M * TOPK * MOE_INTERMEDIARIO * sizeof(uint16_t), 4096u);
            const size_t off_moe_parcial = res1(M * TOPK * MOE_LATENTE * sizeof(float), 4096u);
            const size_t off_router_logits = res1(M * EXPERTS * sizeof(float), 4096u);
            const size_t off_latente_in = res1(M * MOE_LATENTE * sizeof(uint16_t), 4096u);
            const size_t off_latente_norm = res1(M * MOE_LATENTE * sizeof(uint16_t), 4096u);
            const size_t off_expert_ids = res1(M * TOPK * sizeof(int32_t), 4096u);
            const size_t off_expert_pesos = res1(M * TOPK * sizeof(float), 4096u);
            const size_t off_pares_tok = res1(M * TOPK * sizeof(uint16_t), 4096u);
            const size_t off_pares_slot = res1(M * TOPK * sizeof(uint8_t), 4096u);
            const size_t off_moe_usadas = res1(size_t(MOE_PASSAS_MAX) * (MOE_INTERMEDIARIO / 8u), 256u);
            const size_t off_cnt_exp = res1(size_t(EXPERTS) * sizeof(uint32_t), 256u);
            const size_t off_off_exp = res1(size_t(EXPERTS) * sizeof(uint32_t), 256u);
            const size_t off_passa_exp = res1(size_t(MOE_PASSAS_MAX) * sizeof(uint16_t), 256u);
            const size_t off_passa_p0 = res1(size_t(MOE_PASSAS_MAX) * sizeof(uint16_t), 256u);
            const size_t off_num_passas = res1(sizeof(uint32_t), 256u);

            uint8_t* base1 = nullptr;
            size_t cap1 = 0u;
            alocacoes_.push_back(megakernel::host_win::alocar_alinhado_pool_host_unificado(
                cur1, ALINHAMENTO_SUPER_ARENA, base1, cap1, forcar_folga, "ArenaPrefillMistral5HIP::moe_dsa"));

            buf_moe_h = reinterpret_cast<uint16_t*>(base1 + off_moe_h);
            buf_moe_parcial_f32 = reinterpret_cast<float*>(base1 + off_moe_parcial);
            buf_router_logits = reinterpret_cast<float*>(base1 + off_router_logits);
            buf_latente_in = reinterpret_cast<uint16_t*>(base1 + off_latente_in);
            buf_latente_norm = reinterpret_cast<uint16_t*>(base1 + off_latente_norm);
            buf_expert_ids = reinterpret_cast<int32_t*>(base1 + off_expert_ids);
            buf_expert_pesos = reinterpret_cast<float*>(base1 + off_expert_pesos);
            buf_pares_tok = reinterpret_cast<uint16_t*>(base1 + off_pares_tok);
            buf_pares_slot = reinterpret_cast<uint8_t*>(base1 + off_pares_slot);
            buf_moe_usadas = reinterpret_cast<uint16_t*>(base1 + off_moe_usadas);
            buf_cnt_exp = reinterpret_cast<uint32_t*>(base1 + off_cnt_exp);
            buf_off_exp = reinterpret_cast<uint32_t*>(base1 + off_off_exp);
            buf_passa_exp = reinterpret_cast<uint16_t*>(base1 + off_passa_exp);
            buf_passa_p0 = reinterpret_cast<uint16_t*>(base1 + off_passa_p0);
            buf_num_passas = reinterpret_cast<uint32_t*>(base1 + off_num_passas);
        } catch (...) {
            liberar();
            throw;
        }
        if (hipStreamCreateWithFlags(&st_aux, hipStreamNonBlocking) != hipSuccess ||
            hipEventCreateWithFlags(&ev_fork, hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&ev_join, hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&ev_pin[0], hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&ev_pin[1], hipEventDisableTiming) != hipSuccess) {
            liberar();
            throw std::runtime_error("ArenaPrefillMistral5HIP: failed to create auxiliary stream/events");
        }
        const size_t bytes_tok_pin = M * sizeof(int32_t);
        const size_t total_pin = 4u * bytes_tok_pin + 64u;
        const hipError_t e_pin = hipHostMalloc(&bloco_host_pin_, total_pin, hipHostMallocMapped);
        if (e_pin != hipSuccess || !bloco_host_pin_) {
            if (e_pin == hipErrorOutOfMemory) (void)hipGetLastError();
            liberar();
            throw std::runtime_error("ArenaPrefillMistral5HIP: hipHostMallocMapped failure");
        }
        std::memset(bloco_host_pin_, 0, total_pin);
        auto* base_p = static_cast<uint8_t*>(bloco_host_pin_);
        h_tokens_pin[0] = reinterpret_cast<int32_t*>(base_p);
        h_tokens_pin[1] = reinterpret_cast<int32_t*>(base_p + bytes_tok_pin);
        h_visao_pin[0] = reinterpret_cast<int32_t*>(base_p + 2u * bytes_tok_pin);
        h_visao_pin[1] = reinterpret_cast<int32_t*>(base_p + 3u * bytes_tok_pin);
        h_erro_npu = reinterpret_cast<uint32_t*>(base_p + 4u * bytes_tok_pin);
        void* dev_err = nullptr;
        if (hipHostGetDevicePointer(&dev_err, h_erro_npu, 0) != hipSuccess || !dev_err) {
            liberar();
            throw std::runtime_error("ArenaPrefillMistral5HIP: hipHostGetDevicePointer failure");
        }
        d_erro_npu = static_cast<uint32_t*>(dev_err);
        pin_em_uso[0] = pin_em_uso[1] = false;
        turno_pin = 0u;
        pronta = true;
    }

    /** @return void @llmdoc Libera todos os buffers da arena na ordem inversa, sem lançar. */
    void liberar() noexcept {
        if (st_aux) { (void)hipStreamSynchronize(st_aux); }
        for (int i = 0; i < 2; ++i) {
            if (ev_pin[i]) {
                if (pin_em_uso[i]) (void)hipEventSynchronize(ev_pin[i]);
                (void)hipEventDestroy(ev_pin[i]);
                ev_pin[i] = nullptr;
            }
            pin_em_uso[i] = false;
        }
        if (ev_join) { (void)hipEventDestroy(ev_join); ev_join = nullptr; }
        if (ev_fork) { (void)hipEventDestroy(ev_fork); ev_fork = nullptr; }
        if (st_aux) { (void)hipStreamDestroy(st_aux); st_aux = nullptr; }
        if (bloco_host_pin_) { (void)hipHostFree(bloco_host_pin_); bloco_host_pin_ = nullptr; }
        h_tokens_pin[0] = h_tokens_pin[1] = nullptr;
        h_visao_pin[0] = h_visao_pin[1] = nullptr;
        h_erro_npu = d_erro_npu = nullptr;
        turno_pin = 0u;
        for (auto it = alocacoes_.rbegin(); it != alocacoes_.rend(); ++it) {
            megakernel::host_win::liberar_pool_host_unificado(*it);
        }
        alocacoes_.clear();
        pronta = false;
    }
};

/** Destino do estado recorrente nas posições de um bloco de prefill em que um prefixo termina (até uma por banco). */
struct GuardaPrefixoBloco {
    static constexpr uint32_t BANCOS = 2u;
    uint32_t tokens[BANCOS] = {0u, 0u};  ///< por banco, tokens do bloco dentro do prefixo (`0` = nada; os dois em ordem crescente)
    float* gdp_s = nullptr;              ///< [BANCOS, 32, 24, 64, 128] FP32
    float* gdp_conv = nullptr;           ///< [BANCOS, 32, 16896, 3] FP32
    uint16_t* oculto = nullptr;          ///< [BANCOS, 3072] BF16 estado oculto do último token do prefixo
    bool vazia() const noexcept { return tokens[0] == 0u && tokens[1] == 0u; }
};

/** Linhas seguidas de um passo que pertencem à mesma vaga: o estado GDP e o KV são dela; o resto do passo é comum. */
struct ParteDoPasso {
    EstadoVagaMistral5HIP* vaga;
    uint32_t linha;    ///< primeira linha da parte no passo
    uint32_t tokens;   ///< linhas da parte
    uint32_t posicao;  ///< posição da primeira delas no KV
};

/** Fim do passo de uma vaga: pares a gravar no KV do MTP e linha do último token aceito. */
struct FimDoPasso {
    EstadoVagaMistral5HIP* vaga;
    uint32_t linha;           ///< primeira linha da vaga no passo
    uint32_t aceitos;         ///< linhas que valem
    uint32_t pares;           ///< pares `(token, estado anterior)` a gravar em `posicao ..`
    uint32_t posicao;         ///< posição do primeiro par no KV do MTP
    bool tinha_anterior;      ///< `buf_oculto_ultimo` guarda o estado anterior ao da primeira linha
};

/**
 * Executor HIP completo do Mistral 5 Nano: 44 blocos físicos + verificação especulativa MTP `M=4` (`depth = 3`).
 *
 * @llmdoc Todos os lançamentos são conferidos com `hipGetLastError()` e respeitam `0 B/lane` de scratch e `0` spill nas
 *   3 ISAs (`gfx1150`, `gfx1151`, `gfx1152`). Os kernels densos (`INT8`, `MXFP4`, `lm_head BF16`) usam cargas vetorizadas
 *   de 128 bits (`uint4`) e reuso multi-token (`TM=4`) garantindo `δ = 0` bit-exato entre `M=1` e `M=4`.
 */
class ExecutorMistral5HIP {
public:
    /**
     * Constrói o executor associado aos pesos residentes, validando imediatamente a completude de todos os ponteiros
     * e empacotando o plano de triagem da `lm_head` no Pool Host Unificado.
     *
     * @param pesos referência aos pesos residentes na GPU (deve sobreviver ao executor)
     * @throws std::runtime_error se `pesos` estiver incompleto ou se o plano da triagem não couber no Pool Host Unificado
     * @llmdoc Empacota os planos de triagem de `262.144` linhas uma única vez na abertura da troca.
     */
    explicit ExecutorMistral5HIP(const PesosMistral5GPU& pesos) : pesos_(pesos) {
        pesos_.validar_completude();
        if (!pesos_.delta_e8m0) {
            throw std::runtime_error("ExecutorMistral5HIP: Mistral 5 Nano requires mxfp4_delta_e8m0=1");
        }
        using namespace dimensoes_mistral5;
        using namespace megakernel::mistral5;
        const size_t bytes_par = size_t(VOCABULARIO) * sizeof(ParLinhaM5);
        ColunasCabecaM5 colunas{};
        for (int i = 0; i < CABECA_EXATAS; ++i) {
            const uint32_t c = CABECA_COLUNAS_EXATAS[i];
            colunas.lista[i] = uint16_t(c);
            colunas.mapa[c >> 5] |= 1u << (c & 31u);
        }
        try {
            auto alinhar256 = [](size_t bytes) -> size_t {
                return std::max<size_t>(256u, ((bytes + 255u) / 256u) * 256u);
            };
            // Mantém `lm_plano_` (`112 MiB`) + `lm_par_` (`4 MiB`) + `lm_escala_` (`1 MiB`) + `lm_colunas_` juntos num único
            // bloco de `117 MiB` (que o sub-alocador ROCr/PAL aloca em arena `>= 128 MiB` no `Segment 3` sem desperdício de WS),
            // preservando os `~270 MiB` livres do `Segment 0` exclusivamente para os estados recorrentes e ativações da vaga.
            const size_t off_plano = 0u;
            const size_t off_par = off_plano + alinhar256(size_t(M5_CABECA_BYTES_PLANO));
            const size_t off_esc = off_par + alinhar256(bytes_par);
            const size_t off_col = off_esc + (cabeca_int8() ? 0u : alinhar256(size_t(VOCABULARIO) * sizeof(float)));
            const size_t total_triagem = off_col + alinhar256(sizeof(colunas));

            bool forcar_folga = false;
            uint8_t* base_triagem = nullptr;
            size_t cap_triagem = 0u;
            blocos_triagem_[0] = megakernel::host_win::alocar_alinhado_pool_host_unificado(
                total_triagem, size_t(2) << 20, base_triagem, cap_triagem, forcar_folga, "ExecutorMistral5HIP::lm_triagem");
            lm_plano_ = reinterpret_cast<uint32_t*>(base_triagem + off_plano);
            lm_par_ = reinterpret_cast<ParLinhaM5*>(base_triagem + off_par);
            lm_escala_ = cabeca_int8() ? nullptr : reinterpret_cast<float*>(base_triagem + off_esc);
            lm_colunas_ = reinterpret_cast<ColunasCabecaM5*>(base_triagem + off_col);

            if (hipMemcpy(lm_colunas_, &colunas, sizeof(colunas), hipMemcpyHostToDevice) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP: hipMemcpy failed for the lm_head triage columns");
            }
        } catch (...) {
            liberar_triagem_();
            throw;
        }
        if (cabeca_int8()) {
            hipLaunchKernelGGL(mistral5_empacotar_planos_cabeca_m16<false>, dim3(VOCABULARIO / 4u), dim3(128u), 0, nullptr,
                               pesos_.output_lm_head_int8.dados, pesos_.output_lm_head_int8.escalas_f32, lm_colunas_,
                               uint32_t(VOCABULARIO), lm_plano_, lm_par_);
        } else {
            hipLaunchKernelGGL(mistral5_empacotar_planos_cabeca_m16<true>, dim3(VOCABULARIO / 4u), dim3(128u), 0, nullptr,
                               pesos_.output_lm_head, lm_escala_, lm_colunas_, uint32_t(VOCABULARIO), lm_plano_, lm_par_);
        }
        const hipError_t e1 = hipGetLastError();
        const hipError_t e2 = hipDeviceSynchronize();
        if (e1 != hipSuccess || e2 != hipSuccess) {
            liberar_triagem_();
            throw std::runtime_error("ExecutorMistral5HIP: lm_head packing kernel failed");
        }
    }

    ExecutorMistral5HIP(const ExecutorMistral5HIP&) = delete;
    ExecutorMistral5HIP& operator=(const ExecutorMistral5HIP&) = delete;
    ~ExecutorMistral5HIP() {
        (void)encerrar_sessao_npu();
        liberar_triagem_();
    }

    /** @return bool verdadeiro se a `lm_head` está em INT8 (`--fast`); falso, em BF16. */
    bool cabeca_int8() const noexcept { return pesos_.output_lm_head_int8.pronta(); }

    /**
     * Consulta a quantidade real de bytes livres no Pool Host Unificado (`UMA = 2 GB` + `90%` WDDM `Seg 3` no Windows
     * ou VRAM acima da reserva + folga GTT no Linux) para a sessão, KV cache e torre visual Pixtral.
     *
     * @return uint64_t bytes disponíveis no Pool Host Unificado
     * @throws std::runtime_error se a consulta ao runtime HIP falhar
     * @llmdoc Substitui `hipMemGetInfo` cru para impedir falsas recusas de visão/KV quando o carveout UMA é de `2 GB`.
     */
    static uint64_t consultar_memoria_livre_sessao_bytes() {
        return megakernel::host_win::consultar_livre_pool_host_unificado();
    }

    /**
     * Reserva a arena compartilhada na abertura do motor quando alguma vaga pode passar de `DSA_TOPK` tokens.
     *
     * @param contexto capacidade em tokens de cada vaga
     * @return void
     * @throws std::runtime_error se faltar memória na GPU
     * @llmdoc O decode acima de `2048` usa a arena mesmo sem prefill WMMA; reservá-la antes da linha de prontidão faz a
     *   falta de memória aparecer na abertura, e não no meio de uma geração com outras vagas ativas.
     */
    void reservar_arena(uint32_t contexto) const {
        arena_passo_.garantir();
        if (contexto > dimensoes_mistral5::DSA_TOPK) arena_prefill_.garantir();
    }

    /**
     * Garante explicitamente a alocação da arena compartilhada de prefill WMMA (`M_MAX = 4096`) antes da montagem NPU.
     *
     * @return void
     * @throws std::runtime_error se faltar memória no Pool Host Unificado
     * @llmdoc Permite medir 100% das alocações GPU da sessão antes dos BOs XRT `host_only` da NPU (`orcamento_ram_gb`).
     */
    void garantir_arena_prefill() const {
        arena_prefill_.garantir();
    }

    /**
     * Sincroniza `ev_arena_livre` (e eventual passo conjunto em voo) e desvincula todas as referências internas a
     * `hipStream_t` e `EstadoVagaMistral5HIP` antes da destruição das vagas da sessão.
     *
     * @return void
     * @llmdoc Deve ser chamado (ou protegido por guarda RAII) enquanto o vetor de vagas ainda está vivo.
     */
    void desvincular_fluxos_vagas() const noexcept {
        if (passo_conjunto_.em_voo) {
            if (passo_conjunto_.ev_fim != nullptr) {
                (void)hipEventSynchronize(passo_conjunto_.ev_fim);
            }
            for (uint32_t i = 0u; i < passo_conjunto_.num_vagas; ++i) {
                if (passo_conjunto_.vagas[i] != nullptr) {
                    passo_conjunto_.vagas[i]->plano_mtp = {};
                    passo_conjunto_.vagas[i]->passo_adiantado_pronto = false;
                    passo_conjunto_.vagas[i]->fluxo_conjunto = nullptr;
                }
            }
            passo_conjunto_ = {};
        }
        if (arena_passo_.ultimo_stream != nullptr && arena_passo_.ev_arena_livre != nullptr) {
            (void)hipEventSynchronize(arena_passo_.ev_arena_livre);
        }
        arena_passo_.ultimo_stream = nullptr;
    }

    /**
     * Configura quais famílias de projeções densas e quais blocos físicos (`0..43`) do prefill do Mistral 5 Nano são
     * descarregados na NPU XDNA 2.
     *
     * @param usar_entrada verdadeiro para `GDP w_in_proj`, `DSA wq` e `DENSA_PURA w1`
     * @param usar_saida verdadeiro para `GDP wo` e `DSA wo`
     * @param usar_shared verdadeiro para `MoE shared_w1`
     * @param mascara_camadas máscara de bits dos blocos físicos `0..43` habilitados em `prefill_NPU_camadas`
     * @param entrada_maxima verdadeiro em `prefill_NPU_lookahead=maximo|total` (`--eco-mode`), cedendo `100%` de `DSA wq`
     *   (`4096` canais) e `6144` canais da 1ª onda de `GDP_PURO` à NPU de `~1 W`
     * @return void
     * @llmdoc Cada bit `b` (`0 <= b < CAMADAS_FISICAS`) habilita o descarregamento NPU no bloco físico `b`.
     */
    void configurar_politica_npu(
        bool usar_entrada,
        bool usar_saida,
        bool usar_shared,
        uint64_t mascara_camadas = (1ull << dimensoes_mistral5::CAMADAS_FISICAS) - 1ull,
        bool entrada_maxima = false) const noexcept {
        npu_usar_entrada_ = usar_entrada;
        npu_entrada_maxima_ = entrada_maxima;
        npu_usar_saida_ = usar_saida;
        npu_usar_shared_ = usar_shared;
        npu_mascara_camadas_ = mascara_camadas;
    }

    /** Define se a sessão NPU XDNA 2 é obrigatória no prefill (`false` quando `prefill_NPU=nao` / `--no-npu`). */
    void definir_exigir_npu(bool exigir) const noexcept {
        exigir_npu_ = exigir;
    }

    /**
     * Monta a sessão NPU XDNA 2 zero-drain (`_lr_urtp`, `K = 3072` residente em MemTile + `N = 12288`) pré-formatando
     * os pesos cedidos dos 44 blocos em RAM (`120` BOs `B` zero-pin).
     *
     * @param pasta_npu diretório dos contratos `.e3` instalados em `kernels/mistral-5-nano/npu`
     * @param modo_eco verdadeiro com `--eco-mode` (`< 40 W`), omitindo a exigência de modo Turbo XRT na NPU
     * @return void
     * @throws std::exception em falha de abertura XRT, confirmação Turbo ou formatação dos pesos
     */
    void montar_sessao_npu(const std::filesystem::path& pasta_npu, bool modo_eco = false) const {
        arena_prefill_.garantir();
        if (!sessao_npu_) {
            sessao_npu_ = std::make_unique<megakernel::mistral5::npu_e3::SessaoNPUMistral5E3>();
        }
        sessao_npu_->montar(pasta_npu, pesos_, modo_eco || npu_entrada_maxima_);
    }

    /** Garante drenagem completa do stream da vaga e do trabalhador XRT antes de soltar a trava multi-processo da NPU. */
    void drenar_npu_linha(EstadoVagaMistral5HIP& vaga) const noexcept {
        if (vaga.stream_exec != nullptr) {
            (void)hipStreamSynchronize(vaga.stream_exec);
        }
        if (sessao_npu_) {
            try { sessao_npu_->aguardar_ociosa(); } catch (...) {}
        }
    }

    /**
     * Fecha ordenadamente a sessão NPU XDNA 2; se houve falha fatal XRT (`wait2` timeout/ERT), libera a posse do ponteiro
     * para reter os BOs XRT e registros HIP vivos no processo residente e reporta fechamento não limpo (`false`).
     *
     * @return bool verdadeiro se a sessão NPU foi destruída de forma limpa (ou não existia); falso se retida por falha XRT
     */
    bool encerrar_sessao_npu() const noexcept {
        if (!sessao_npu_) return !npu_retida_;
        sessao_npu_->fechar();
        if (sessao_npu_->retida_por_falha_xrt()) {
            (void)sessao_npu_.release();
            npu_retida_ = true;
            return false;
        }
        sessao_npu_.reset();
        return !npu_retida_;
    }

    /**
     * Extrai sem cópia uma sub-faixa contígua `[linha_ini .. linha_ini + n_linhas)` de `MatrizDensaGPU`.
     *
     * @param m matriz densa residente (`INT8PorCanal` ou `MXFP4Bloco32`)
     * @param linha_ini primeira linha (canal de saída) da sub-faixa
     * @param n_linhas quantidade de linhas da sub-faixa
     * @return MatrizDensaGPU vista apontando diretamente para os buffers residentes de `m`
     */
    static MatrizDensaGPU fatia_linhas_m5(const MatrizDensaGPU& m, uint32_t linha_ini, uint32_t n_linhas) {
        MatrizDensaGPU r{};
        r.formato = m.formato;
        r.linhas = n_linhas;
        r.colunas = m.colunas;
        if (m.formato == FormatoMatrizDensa::MXFP4Bloco32) {
            r.dados = const_cast<uint8_t*>(m.dados) + static_cast<size_t>(linha_ini) * (m.colunas / 2u);
            r.escalas_e8m0 = const_cast<uint8_t*>(m.escalas_e8m0) + static_cast<size_t>(linha_ini) * (m.colunas / 32u);
        } else {
            r.dados = const_cast<uint8_t*>(m.dados) + static_cast<size_t>(linha_ini) * m.colunas;
            r.escalas_f32 = const_cast<float*>(m.escalas_f32) + linha_ini;
        }
        return r;
    }

    /**
     * Confere erro pendente do runtime HIP após um lançamento de kernel (`fail-loud`).
     *
     * @param contexto nome do kernel ou etapa para diagnóstico
     * @return void
     * @throws std::runtime_error se `hipGetLastError() != hipSuccess`
     */
    static void checar_lancamento_hip(const char* contexto) {
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            throw std::runtime_error(std::string("ExecutorMistral5HIP HIP error at ") + contexto + ": " +
                                     hipGetErrorString(err));
        }
    }

    /**
     * Aguarda a conclusão de `ev` sem disputar o mutex interno da `amdhip64.dll` durante a submissão da fila WDDM e
     * evitando que passos curtos (`~16 ms`) cruzem o limiar de `15,625 ms` de sono profundo CC6 do scheduler Windows NT.
     *
     * @param st fluxo HIP onde `ev` foi gravado
     * @param ev evento HIP (`hipEventDisableTiming`) do fim do passo
     * @param ja_despachado verdadeiro quando `enviar_fluxo_sem_espera(st)` já foi chamado após `hipEventRecord`
     * @param contexto rótulo diagnóstico para exceção fail-loud
     * @return void
     * @throws std::runtime_error se `hipEventQuery`, `hipEventSynchronize` ou o erro corrente falharem
     * @llmdoc Quando `!ja_despachado`, descarrega `st`, cede a fatia (`yield`) à thread de submissão do runtime HIP e
     *   aguarda `~350 us` em `_mm_pause()` puro sem tocar em `hipEventQuery`; em seguida realiza sondagens espaçadas
     *   (`4.096 × _mm_pause()`, `~85 us` por sonda, `<= 14` consultas em `1,2 ms`) antes de delegar a
     *   `hipEventSynchronize(ev)`, preservando `GPU >= 97,8%` em passos longos e wakeup rápido nos passos curtos.
     */
    static void aguardar_evento_spin_(hipStream_t st, hipEvent_t ev, bool ja_despachado, const char* contexto) {
        constexpr auto JANELA_SONDAGEM = std::chrono::microseconds(1200);
        constexpr int PAUSAS_SILENCIO_SUBMISSAO = 16384;
        constexpr int PAUSAS_ENTRE_SONDAGENS = 4096;

        hipError_t q = hipErrorNotReady;
        const auto t_ini = std::chrono::steady_clock::now();
        if (!ja_despachado) {
            megakernel::prefill_denso::enviar_fluxo_sem_espera(st);
            std::this_thread::yield();
            for (int spin = 0; spin < PAUSAS_SILENCIO_SUBMISSAO; ++spin) {
#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
                _mm_pause();
#endif
            }
            q = hipEventQuery(ev);
        } else {
            q = hipEventQuery(ev);
        }

        while (q == hipErrorNotReady && (std::chrono::steady_clock::now() - t_ini) < JANELA_SONDAGEM) {
            for (int spin = 0; spin < PAUSAS_ENTRE_SONDAGENS; ++spin) {
#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
                _mm_pause();
#endif
            }
            q = hipEventQuery(ev);
        }

        if (q != hipSuccess) {
            if (q != hipErrorNotReady) {
                throw std::runtime_error(std::string(contexto) + ": " + hipGetErrorString(q));
            }
            const hipError_t es = hipEventSynchronize(ev);
            if (es != hipSuccess) {
                throw std::runtime_error(std::string(contexto) + ": " + hipGetErrorString(es));
            }
        }
        const hipError_t pendente = hipGetLastError();
        if (pendente != hipSuccess && pendente != hipErrorNotReady) {
            throw std::runtime_error(std::string(contexto) + ": " + hipGetErrorString(pendente));
        }
    }

    /**
     * Lança um kernel com ou sem bit de barreira.
     *
     * @tparam P tipos dos parâmetros do kernel
     * @param kernel função `__global__`
     * @param grade grupos em cada eixo
     * @param grupo threads de um grupo
     * @param stream fluxo HIP
     * @param ao_lado verdadeiro para começar assim que o lançamento anterior começar (`hipExtAnyOrderLaunch`)
     * @param args argumentos do kernel
     * @return void
     * @throws std::runtime_error falha no lançamento
     * @llmdoc Com `ao_lado`, quem chama garante que nenhum dos dois kernels lê o que o outro grava. O lançamento seguinte com
     *   barreira espera os dois.
     */
    template <class... P>
    static void lancar_kernel(void (*kernel)(P...), dim3 grade, dim3 grupo, hipStream_t stream, bool ao_lado,
                              std::type_identity_t<P>... args) {
        void* enderecos[] = {const_cast<void*>(static_cast<const void*>(&args))...};
        const hipError_t err = hipExtLaunchKernel(reinterpret_cast<const void*>(kernel), grade, grupo, enderecos, 0, stream, nullptr,
                                                  nullptr, ao_lado ? hipExtAnyOrderLaunch : 0);
        if (err != hipSuccess) throw std::runtime_error(std::string("ExecutorMistral5HIP: kernel launch failed: ") + hipGetErrorString(err));
    }

    /**
     * Lança a projeção densa na variante de `PASSOS` passos de 1.024 colunas por fatia (ver `lancar_densa_fusao`).
     *
     * @tparam PASSOS resultado de `passos_gemv_m5`
     * @return void
     */
    template <uint32_t PASSOS, int FUSAO_ENTRADA, int FUSAO_SAIDA>
    static void lancar_densa_passos(const MatrizDensaGPU& m, const uint16_t* x, uint16_t* y_bf16, float* y_f32,
                                    uint32_t tokens, uint32_t somar, hipStream_t stream,
                                    const uint16_t* wide_in_read_logit, const uint16_t* wide_in_norm,
                                    uint16_t* wide_out_buf, const uint16_t* wide_out_write,
                                    const uint16_t* wide_out_ret, bool ao_lado = false) {
        using namespace megakernel::mistral5;
        if (m.formato == FormatoMatrizDensa::INT8PorCanal && (m.colunas % 16u) != 0u) {
            throw std::runtime_error("ExecutorMistral5HIP::lancar_densa_passos: INT8 K must be a multiple of 16");
        }
        if (m.formato == FormatoMatrizDensa::MXFP4Bloco32 && (m.colunas % 32u) != 0u) {
            throw std::runtime_error("ExecutorMistral5HIP::lancar_densa_passos: MXFP4 K must be a multiple of 32");
        }
        auto lancar = [&]<int TM, int REP, bool CACHEAR_W>() {
            const dim3 grade((m.linhas + 8u * uint32_t(REP) - 1u) / (8u * uint32_t(REP)), (tokens + uint32_t(TM) - 1u) / uint32_t(TM));
            if (m.formato == FormatoMatrizDensa::INT8PorCanal) {
                if constexpr (PASSOS == 2u && FUSAO_ENTRADA == 0 && FUSAO_SAIDA == 1 && REP == 4) {
                    if (m.colunas == 1536u) {
                        lancar_kernel(mistral5_gemv_int8_k1536_pos_m16<TM, CACHEAR_W>, grade, dim3(256u), stream, ao_lado,
                                      x, reinterpret_cast<const int8_t*>(m.dados), m.escalas_f32,
                                      y_bf16, tokens, m.linhas, somar,
                                      wide_out_buf, wide_out_write, wide_out_ret);
                        return;
                    }
                }
                if constexpr (forma_gemv_int8_m5(TM, REP, PASSOS, FUSAO_ENTRADA, FUSAO_SAIDA)) {
                    lancar_kernel(mistral5_gemv_int8_m16<TM, REP, PASSOS, FUSAO_ENTRADA, FUSAO_SAIDA, CACHEAR_W>,
                                  grade, dim3(256u), stream, ao_lado,
                                  x, reinterpret_cast<const int8_t*>(m.dados), m.escalas_f32,
                                  y_bf16, y_f32, tokens, m.linhas, m.colunas, somar,
                                  wide_in_read_logit, wide_in_norm, wide_out_buf, wide_out_write, wide_out_ret);
                    return;
                }
            } else if (m.formato == FormatoMatrizDensa::MXFP4Bloco32) {
                if constexpr (forma_gemv_mxfp4_m5(REP, PASSOS, FUSAO_ENTRADA, FUSAO_SAIDA)) {
                    lancar_kernel(mistral5_gemv_mxfp4_m16<TM, REP, PASSOS, FUSAO_ENTRADA, FUSAO_SAIDA, CACHEAR_W>,
                                  grade, dim3(256u), stream, ao_lado,
                                  x, m.dados, m.escalas_e8m0, y_bf16, tokens, m.linhas, m.colunas, somar,
                                  wide_in_read_logit, wide_in_norm, wide_out_buf, wide_out_write, wide_out_ret);
                    return;
                }
            }
            throw std::runtime_error("ExecutorMistral5HIP::lancar_densa_passos: no kernel for a " + std::to_string(m.linhas) + "x" +
                                     std::to_string(m.colunas) + " matrix in this format");
        };
        const bool larga = (m.linhas > 1024u);
        if (tokens == 1u) {
            if (larga) lancar.template operator()<1, 4, false>();
            else lancar.template operator()<1, 1, false>();
        } else if (tokens <= 4u) {
            if (larga) lancar.template operator()<4, 4, false>();
            else lancar.template operator()<4, 1, false>();
        } else {
            if (larga) lancar.template operator()<4, 4, true>();
            else lancar.template operator()<4, 1, true>();
        }
    }

    /**
     * Despacha uma projeção linear densa vetorizada (`INT8PorCanal` ou `MXFP4Bloco32`) para `1 <= tokens <= 16` com fusão
     * opcional de prólogo (`FUSAO_ENTRADA = 1`: `wide_pre + RMSNorm`), epílogo (`FUSAO_SAIDA = 1`: `wide_pos`; `2`: `sqReLU`),
     * `w2` esparso pós-`sqReLU` e reúso de pesos na L2 para `tokens >= 5` (`0 ULP` idêntico a `B = 1`).
     *
     * @tparam FUSAO_ENTRADA `0` = entrada BF16 direta; `1` = `wide_pre + RMSNorm`
     * @tparam FUSAO_SAIDA `0` = gravação normal; `1` = `wide_pos`; `2` = `sqReLU` clamp
     * @param m matriz residente na GPU
     * @param x entrada `[tokens, m.colunas]` BF16 (ou `wide_buf` quando `FUSAO_ENTRADA == 1`)
     * @param y_bf16 saída BF16 (ou termo prévio se `somar == 1`)
     * @param y_f32 saída FP32 (nullptr quando `y_bf16 != nullptr` ou `FUSAO_SAIDA != 0`)
     * @param tokens quantidade M (`1..16`)
     * @param somar 1 para acumular, 0 para sobrescrever
     * @param stream fluxo HIP
     * @param wide_in_read_logit logits de leitura (se `FUSAO_ENTRADA == 1`)
     * @param wide_in_norm peso RMSNorm (se `FUSAO_ENTRADA == 1`)
     * @param wide_out_buf buffer `wide_buf` destino (se `FUSAO_SAIDA == 1`)
     * @param wide_out_write logits de escrita (se `FUSAO_SAIDA == 1`)
     * @param wide_out_ret logits de retenção (se `FUSAO_SAIDA == 1`)
     * @param ao_lado verdadeiro para omitir barreira anterior (`hipExtAnyOrderLaunch`)
     * @return void
     * @llmdoc Matriz com cópia por coluna (`w2` depois de `sqReLU`) vai para o kernel esparso em qualquer `tokens <= 16`.
     */
    template <int FUSAO_ENTRADA = 0, int FUSAO_SAIDA = 0>
    static void lancar_densa_fusao(const MatrizDensaGPU& m, const uint16_t* x, uint16_t* y_bf16, float* y_f32,
                                   uint32_t tokens, uint32_t somar, hipStream_t stream,
                                   const uint16_t* wide_in_read_logit = nullptr,
                                   const uint16_t* wide_in_norm = nullptr,
                                   uint16_t* wide_out_buf = nullptr,
                                   const uint16_t* wide_out_write = nullptr,
                                   const uint16_t* wide_out_ret = nullptr,
                                   bool ao_lado = false) {
        using namespace megakernel::mistral5;
        if constexpr (FUSAO_ENTRADA == 1) {
            if (m.colunas != uint32_t(dimensoes_mistral5::OCULTO)) {
                throw std::runtime_error(
                    "ExecutorMistral5HIP::lancar_densa_fusao: FUSAO_ENTRADA=1 requires m.colunas == OCULTO (3072)");
            }
        }
        if (tokens > 16u) {
            throw std::runtime_error("ExecutorMistral5HIP::lancar_densa_fusao: tokens > 16 must use prefill WMMA");
        }
        if constexpr (FUSAO_ENTRADA == 0 && FUSAO_SAIDA == 1) {
            if (m.dados_coluna != nullptr) {
                if (m.linhas % 256u != 0u || m.colunas % 4096u != 0u) {
                    throw std::runtime_error("ExecutorMistral5HIP::lancar_densa_fusao: invalid shape for the sparse w2 projection");
                }
                auto lancar_esparsa = [&]<int TM, bool CACHEAR_W>() {
                    lancar_kernel(megakernel::mistral5::mistral5_gemv_w2_esparso_m5<TM, CACHEAR_W>,
                                  dim3(m.linhas / 256u, (tokens + uint32_t(TM) - 1u) / uint32_t(TM)), dim3(512u), stream, ao_lado,
                                  x, m.dados_coluna, m.escalas_coluna, y_bf16, tokens, m.linhas, m.colunas, somar,
                                  wide_out_buf, wide_out_write, wide_out_ret);
                };
                if (tokens == 1u) lancar_esparsa.template operator()<1, false>();
                else if (tokens == 2u) lancar_esparsa.template operator()<2, false>();
                else if (tokens <= 4u) lancar_esparsa.template operator()<4, false>();
                else lancar_esparsa.template operator()<4, true>();
                return;
            }
        }
        auto lancar = [&]<uint32_t PASSOS>(std::integral_constant<uint32_t, PASSOS>) {
            lancar_densa_passos<PASSOS, FUSAO_ENTRADA, FUSAO_SAIDA>(m, x, y_bf16, y_f32, tokens, somar, stream,
                                                                    wide_in_read_logit, wide_in_norm, wide_out_buf,
                                                                    wide_out_write, wide_out_ret, ao_lado);
        };
        const uint32_t passos = passos_gemv_m5(m.colunas);
        if constexpr (FUSAO_ENTRADA == 1 || FUSAO_SAIDA == 2) {
            lancar(std::integral_constant<uint32_t, 3u>{});
        } else if constexpr (FUSAO_SAIDA == 1) {
            if (passos <= 2u) lancar(std::integral_constant<uint32_t, 2u>{});
            else lancar(std::integral_constant<uint32_t, 4u>{});
        } else {
            switch (passos) {
                case 1u: lancar(std::integral_constant<uint32_t, 1u>{}); break;
                case 2u: lancar(std::integral_constant<uint32_t, 2u>{}); break;
                case 3u: lancar(std::integral_constant<uint32_t, 3u>{}); break;
                default: lancar(std::integral_constant<uint32_t, 4u>{}); break;
            }
        }
    }

    /** Wrapper padrão sem fusões de prólogo/epílogo. */
    static void lancar_densa(const MatrizDensaGPU& m, const uint16_t* x, uint16_t* y_bf16, float* y_f32,
                             uint32_t tokens, uint32_t somar, hipStream_t stream, bool ao_lado = false) {
        lancar_densa_fusao<0, 0>(m, x, y_bf16, y_f32, tokens, somar, stream,
                                 nullptr, nullptr, nullptr, nullptr, nullptr, ao_lado);
    }

    /** Projeção de um lançamento conjunto: matriz, entrada e uma das duas saídas. */
    struct ItemDensaConjunta {
        const MatrizDensaGPU& m;
        const uint16_t* x;
        uint16_t* y_bf16;
        float* y_f32;
    };

    /**
     * Despacha projeções densas independentes de `3072` colunas (`1 <= tokens <= 16`) num único lançamento GEMV fundido
     * (`TM = 1` ou `4`), com reúso coerente de pesos na L2 para `tokens >= 5` e igualdade `0 ULP` com `B = 1`.
     *
     * @param itens projeções; nenhuma pode ler a saída de outra
     * @param tokens quantidade M (`1..16`)
     * @param stream fluxo HIP
     * @return void
     */
    static void lancar_densas_conjuntas(std::initializer_list<ItemDensaConjunta> itens, uint32_t tokens, hipStream_t stream) {
        using namespace megakernel::mistral5;
        bool tem_mxfp4_larga = false;
        for (const auto& it : itens) {
            if (it.m.colunas == uint32_t(dimensoes_mistral5::OCULTO) &&
                it.m.formato == FormatoMatrizDensa::MXFP4Bloco32 && it.y_bf16 != nullptr) {
                tem_mxfp4_larga = true;
                break;
            }
        }
        GrupoEntradaM5 grupo{};
        GrupoEntradaInt8M5 grupo_i8_largo{};
        uint32_t blocos_i8 = 0u;
        bool ja_lancou = false;
        for (const auto& it : itens) {
            const bool cabe = (it.m.colunas == uint32_t(dimensoes_mistral5::OCULTO));
            if (cabe && it.m.formato == FormatoMatrizDensa::MXFP4Bloco32 && it.y_bf16 != nullptr &&
                grupo.quantidade < GEMV_MXFP4_CONJUNTAS) {
                grupo.mxfp4[grupo.quantidade] = {it.x, it.m.dados, it.m.escalas_e8m0, it.y_bf16, it.m.linhas, it.m.colunas};
                grupo.bloco0[grupo.quantidade++] = grupo.blocos_mxfp4;
                grupo.blocos_mxfp4 += (it.m.linhas + 31u) / 32u;
            } else if (!tem_mxfp4_larga && cabe && it.m.formato == FormatoMatrizDensa::INT8PorCanal &&
                       it.m.linhas > 1024u && it.y_bf16 != nullptr &&
                       grupo_i8_largo.quantidade < GEMV_MXFP4_CONJUNTAS) {
                grupo_i8_largo.largas[grupo_i8_largo.quantidade] = {
                    it.x, it.m.dados, it.m.escalas_f32, it.y_bf16, it.m.linhas, it.m.colunas};
                grupo_i8_largo.bloco0[grupo_i8_largo.quantidade++] = grupo_i8_largo.blocos_largas;
                grupo_i8_largo.blocos_largas += (it.m.linhas + 31u) / 32u;
            } else if (cabe && it.m.formato == FormatoMatrizDensa::INT8PorCanal && it.m.linhas <= 1024u &&
                       grupo.int8.quantidade < GEMV_INT8_CONJUNTAS) {
                grupo.int8.alvo[grupo.int8.quantidade++] = {it.x, reinterpret_cast<const int8_t*>(it.m.dados), it.m.escalas_f32,
                                                            it.y_bf16, it.y_f32, it.m.linhas, blocos_i8};
                blocos_i8 += (it.m.linhas + 7u) / 8u;
            } else {
                lancar_densa(it.m, it.x, it.y_bf16, it.y_f32, tokens, 0u, stream, ja_lancou);
                ja_lancou = true;
            }
        }
        const uint32_t grade_t = (tokens + 3u) / 4u;
        if (grupo.quantidade > 0u) {
            const uint32_t total = grupo.blocos_mxfp4 + blocos_i8;
            if (tokens == 1u) {
                lancar_kernel(mistral5_gemv_entrada_bloco_m5<1, false>, dim3(total, 1u), dim3(256u), stream, ja_lancou, grupo, 1u);
            } else if (tokens <= 4u) {
                lancar_kernel(mistral5_gemv_entrada_bloco_m5<4, false>, dim3(total, grade_t), dim3(256u), stream, ja_lancou, grupo, tokens);
            } else {
                lancar_kernel(mistral5_gemv_entrada_bloco_m5<4, true>, dim3(total, grade_t), dim3(256u), stream, ja_lancou, grupo, tokens);
            }
        } else if (grupo_i8_largo.quantidade > 0u) {
            grupo_i8_largo.int8 = grupo.int8;
            const uint32_t total = grupo_i8_largo.blocos_largas + blocos_i8;
            if (tokens == 1u) {
                lancar_kernel(mistral5_gemv_entrada_bloco_int8_m5<1, false>, dim3(total, 1u), dim3(256u), stream, ja_lancou, grupo_i8_largo, 1u);
            } else if (tokens <= 4u) {
                lancar_kernel(mistral5_gemv_entrada_bloco_int8_m5<4, false>, dim3(total, grade_t), dim3(256u), stream, ja_lancou, grupo_i8_largo, tokens);
            } else {
                lancar_kernel(mistral5_gemv_entrada_bloco_int8_m5<4, true>, dim3(total, grade_t), dim3(256u), stream, ja_lancou, grupo_i8_largo, tokens);
            }
        } else if (blocos_i8 > 0u) {
            if (tokens == 1u) {
                lancar_kernel(mistral5_gemv_int8_grupo_m5<1, false>, dim3(blocos_i8, 1u), dim3(256u), stream, ja_lancou, grupo.int8, 1u);
            } else if (tokens <= 4u) {
                lancar_kernel(mistral5_gemv_int8_grupo_m5<4, false>, dim3(blocos_i8, grade_t), dim3(256u), stream, ja_lancou, grupo.int8, tokens);
            } else {
                lancar_kernel(mistral5_gemv_int8_grupo_m5<4, true>, dim3(blocos_i8, grade_t), dim3(256u), stream, ja_lancou, grupo.int8, tokens);
            }
        }
    }

    /**
     * Despacha `w_in` (`MXFP4` ou `INT8`) e `w_beta_decay` (`INT8`) de um bloco GDP sem MoE com `wide_pre + RMSNorm`
     * fundido inline em registradores para todo `1 <= tokens <= 16` (`0 ULP` idêntico a `B = 1`).
     *
     * @param g pesos da camada GDP
     * @param tela arena transitória do passo (lê `wide_buf`; grava `buf_gdp_in` e `buf_gdp_bd`)
     * @param tokens quantidade M (`1..16`)
     * @param stream fluxo HIP
     * @return void
     */
    static void lancar_entrada_gdp(const PesosCamadaGDPGPU& g, ArenaPassoMistral5HIP& tela, uint32_t tokens, hipStream_t stream) {
        using namespace megakernel::mistral5;
        const MatrizDensaGPU& w = g.w_in_proj;
        const MatrizDensaGPU& bd = g.w_beta_decay;
        if ((w.formato != FormatoMatrizDensa::MXFP4Bloco32 && w.formato != FormatoMatrizDensa::INT8PorCanal) ||
            bd.formato != FormatoMatrizDensa::INT8PorCanal || bd.linhas > 1024u) {
            lancar_densa_fusao<1, 0>(w, tela.wide_buf, tela.buf_gdp_in, nullptr, tokens, 0u, stream,
                                     g.conexao.read_logit, g.attn_norm, nullptr, nullptr, nullptr, false);
            lancar_densa_fusao<1, 0>(bd, tela.wide_buf, tela.buf_gdp_bd, nullptr, tokens, 0u, stream,
                                     g.conexao.read_logit, g.attn_norm, nullptr, nullptr, nullptr, true);
            return;
        }
        const AlvoGemvInt8M5 a = {tela.wide_buf, reinterpret_cast<const int8_t*>(bd.dados), bd.escalas_f32, tela.buf_gdp_bd, nullptr,
                                  bd.linhas, 0u};
        const uint32_t total = (w.linhas + 31u) / 32u + (bd.linhas + 7u) / 8u;
        const uint32_t grade_t = (tokens + 3u) / 4u;
        if (w.formato == FormatoMatrizDensa::MXFP4Bloco32) {
            const ProjecaoGemvM5 p = {tela.wide_buf, w.dados, w.escalas_e8m0, tela.buf_gdp_in, w.linhas, w.colunas};
            if (tokens == 1u) {
                hipLaunchKernelGGL((mistral5_gemv_entrada_gdp_m5<1, false>), dim3(total, 1u), dim3(256u), 0, stream,
                                   p, a, g.conexao.read_logit, g.attn_norm, 1u);
            } else if (tokens <= 4u) {
                hipLaunchKernelGGL((mistral5_gemv_entrada_gdp_m5<4, false>), dim3(total, grade_t), dim3(256u), 0, stream,
                                   p, a, g.conexao.read_logit, g.attn_norm, tokens);
            } else {
                hipLaunchKernelGGL((mistral5_gemv_entrada_gdp_m5<4, true>), dim3(total, grade_t), dim3(256u), 0, stream,
                                   p, a, g.conexao.read_logit, g.attn_norm, tokens);
            }
            checar_lancamento_hip("mistral5_gemv_entrada_gdp_m5");
        } else {
            const ProjecaoGemvM5 p = {tela.wide_buf, w.dados, w.escalas_f32, tela.buf_gdp_in, w.linhas, w.colunas};
            if (tokens == 1u) {
                hipLaunchKernelGGL((mistral5_gemv_entrada_gdp_int8_m5<1, false>), dim3(total, 1u), dim3(256u), 0, stream,
                                   p, a, g.conexao.read_logit, g.attn_norm, 1u);
            } else if (tokens <= 4u) {
                hipLaunchKernelGGL((mistral5_gemv_entrada_gdp_int8_m5<4, false>), dim3(total, grade_t), dim3(256u), 0, stream,
                                   p, a, g.conexao.read_logit, g.attn_norm, tokens);
            } else {
                hipLaunchKernelGGL((mistral5_gemv_entrada_gdp_int8_m5<4, true>), dim3(total, grade_t), dim3(256u), 0, stream,
                                   p, a, g.conexao.read_logit, g.attn_norm, tokens);
            }
            checar_lancamento_hip("mistral5_gemv_entrada_gdp_int8_m5");
        }
    }

    /**
     * Despacha a atenção MQA `16:1` dividida de uma única vaga (`32` grupos por token com softmax parcial + redução).
     */
    void lancar_atencao_dividida(const EstadoVagaMistral5HIP& vaga, int di, const uint16_t* q,
                                 const int32_t* indices, uint16_t* saida,
                                 uint32_t pos_base, uint32_t tokens, hipStream_t st) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        arena_passo_.garantir();
        if (tokens > ArenaPassoMistral5HIP::M_PASSO) {
            throw std::runtime_error("ExecutorMistral5HIP::lancar_atencao_dividida: tokens exceed step arena capacity");
        }
        const uint32_t max_n_sel = std::min<uint32_t>(pos_base + tokens, uint32_t(DSA_TOPK));
        const uint32_t pedacos_ativos = std::max<uint32_t>(
            1u, (max_n_sel + DSA_POSICOES_PEDACO - 1u) / DSA_POSICOES_PEDACO);
        hipLaunchKernelGGL(dsa_atender_parcial_m16, dim3(pedacos_ativos, tokens), dim3(64u), 0, st,
                           q, vaga.tabela_paginas, indices, vaga.dsa_k_fp8[di], vaga.dsa_k_esc[di],
                           vaga.dsa_v_fp8[di], vaga.dsa_v_esc[di], arena_passo_.buf_dsa_parciais, pos_base, tokens);
        checar_lancamento_hip("dsa_atender_parcial_m16");
        hipLaunchKernelGGL(dsa_atender_reduzir_m16, dim3(DSA_CABECAS_Q, tokens), dim3(256u), 0, st,
                           arena_passo_.buf_dsa_parciais, saida, tokens, pedacos_ativos);
        checar_lancamento_hip("dsa_atender_reduzir_m16");
    }

    /**
     * Despacha a DSA esparsa de `tokens` posições consecutivas (Lightning Indexer -> top-2048 -> atenção) em sub-lotes
     * paralelos amplos, reusando `buf_moe_h` (`320 MiB`) para escores e `buf_moe_parcial_f32` (`120 MiB`) para índices
     * top-2048 (ambos inativos durante a atenção DSA, com `0 B` de VRAM adicional).
     */
    template <bool ATENCAO_WMMA>
    void lancar_dsa_esparsa_lote(const EstadoVagaMistral5HIP& vaga, int di, const uint16_t* q, const uint16_t* idx_q,
                                 const uint16_t* idx_pesos, uint16_t* saida, uint32_t pos_base, uint32_t tokens,
                                 hipStream_t st) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        if (tokens == 0u) return;
        const uint32_t densos_pref = (pos_base < uint32_t(DSA_TOPK))
            ? std::min<uint32_t>(tokens, uint32_t(DSA_TOPK) - pos_base)
            : 0u;
        if (densos_pref > 0u) {
            if constexpr (ATENCAO_WMMA) {
                hipLaunchKernelGGL(dsa_atender_mqa16_fp8_wmma_prefill_m5<true>, dim3(densos_pref), dim3(64u), 0, st,
                                   q, vaga.tabela_paginas, static_cast<const int32_t*>(nullptr),
                                   vaga.dsa_k_fp8[di], vaga.dsa_k_esc[di], vaga.dsa_v_fp8[di], vaga.dsa_v_esc[di],
                                   saida, pos_base, densos_pref);
                checar_lancamento_hip("dsa_atender_mqa16_fp8_wmma_prefill_m5(dense)");
            } else {
                lancar_atencao_dividida(vaga, di, q, nullptr, saida, pos_base, densos_pref, st);
            }
            if (densos_pref == tokens) return;
        }
        const uint32_t pos_esp = pos_base + densos_pref;
        const uint32_t tok_esp = tokens - densos_pref;
        const uint16_t* q_esp = q + uint64_t(densos_pref) * DSA_DIM_Q;
        const uint16_t* iq_esp = idx_q + uint64_t(densos_pref) * DSA_IDX_DIM_Q;
        const uint16_t* iw_esp = idx_pesos + uint64_t(densos_pref) * DSA_IDX_CABECAS;
        uint16_t* saida_esp = saida + uint64_t(densos_pref) * DSA_DIM_Q;

        arena_prefill_.garantir();
        auto& ar = arena_prefill_;
        float* scores_dsa = reinterpret_cast<float*>(ar.buf_moe_h);
        int32_t* topk_dsa = reinterpret_cast<int32_t*>(ar.buf_moe_parcial_f32);
        const uint32_t comp_fim = pos_esp + tok_esp;
        const uint32_t cap_buf = std::max<uint32_t>(
            1u, static_cast<uint32_t>(ArenaPrefillMistral5HIP::DSA_LOTE_SCORES_CAP_FLOATS / comp_fim));
        const uint32_t alvo_mall = std::max<uint32_t>(
            ArenaPrefillMistral5HIP::DSA_LOTE_MIN_SATURACAO,
            ArenaPrefillMistral5HIP::DSA_LOTE_SCORES_MALL_FLOATS / comp_fim);
        const uint32_t sub_cap = std::min<uint32_t>(
            ArenaPrefillMistral5HIP::DSA_LOTE_MAX_M, std::min<uint32_t>(cap_buf, alvo_mall));
        const uint32_t n_sub = (tok_esp + sub_cap - 1u) / sub_cap;
        const uint32_t sub_bruto = (tok_esp + n_sub - 1u) / n_sub;
        const uint32_t sub_alinhado = ((sub_bruto + IDX_TOKENS_GRUPO - 1u) / IDX_TOKENS_GRUPO) * IDX_TOKENS_GRUPO;
        const uint32_t sub_passo = (n_sub <= 1u) ? tok_esp : std::min<uint32_t>(cap_buf, std::max<uint32_t>(sub_bruto, sub_alinhado));

        for (uint32_t t0 = 0u; t0 < tok_esp; ) {
            const uint32_t pos_sub = pos_esp + t0;
            const uint32_t sub_m = std::min<uint32_t>(tok_esp - t0, sub_passo);
            const uint32_t comp_max = pos_sub + sub_m;
            int32_t* topk_sub = topk_dsa + uint64_t(t0) * DSA_TOPK;
            hipLaunchKernelGGL(dsa_indexador_pontuar_lote_m5,
                               dim3((comp_max + IDX_POSICOES_GRUPO - 1u) / IDX_POSICOES_GRUPO,
                                    (sub_m + IDX_TOKENS_GRUPO - 1u) / IDX_TOKENS_GRUPO),
                               dim3(256u), 0, st,
                               iq_esp + uint64_t(t0) * DSA_IDX_DIM_Q, iw_esp + uint64_t(t0) * DSA_IDX_CABECAS,
                               vaga.tabela_paginas, vaga.dsa_idx_k_fp8[di], vaga.dsa_idx_k_esc[di],
                               scores_dsa, pos_sub, sub_m, comp_max);
            checar_lancamento_hip("dsa_indexador_pontuar_lote_m5");
            constexpr uint32_t ONDAS_SELECAO = ATENCAO_WMMA ? 8u : 32u;
            hipLaunchKernelGGL(mistral5_dsa_topk_selecionar_lote_m5<ONDAS_SELECAO>, dim3(sub_m), dim3(ONDAS_SELECAO * 32u), 0, st,
                               scores_dsa, topk_sub, pos_sub, sub_m, comp_max);
            checar_lancamento_hip("mistral5_dsa_topk_selecionar_lote_m5");
            t0 += sub_m;
        }
        if constexpr (ATENCAO_WMMA) {
            hipLaunchKernelGGL(dsa_atender_mqa16_fp8_wmma_prefill_m5<false>, dim3(tok_esp), dim3(64u), 0, st,
                               q_esp, vaga.tabela_paginas, topk_dsa,
                               vaga.dsa_k_fp8[di], vaga.dsa_k_esc[di], vaga.dsa_v_fp8[di], vaga.dsa_v_esc[di],
                               saida_esp, pos_esp, tok_esp);
            checar_lancamento_hip("dsa_atender_mqa16_fp8_wmma_prefill_m5");
        } else {
            lancar_atencao_dividida(vaga, di, q_esp, topk_dsa, saida_esp, pos_esp, tok_esp, st);
        }
    }

    /**
     * Executa uma camada DSA Sparse-MQA `16:1` + Lightning Indexer vetorizada sobre `1..4` vagas (`tokens <= 16`)
     * eliminando laços seriais de micro-lançamentos por vaga (`P3.2`, `0 ULP`).
     */
    void executar_dsa_camada(const PesosCamadaDSAGPU& d, int di, const uint16_t* x_in, ArenaPassoMistral5HIP& tela,
                             uint16_t* saida, std::span<const ParteDoPasso> partes, uint32_t tokens, hipStream_t stream,
                             const PesosBlocoMoEGPU& moe) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;

        bool precisa_esparsa = false;
        uint32_t comp_max_global = 0u;
        uint32_t max_n_sel = 0u;
        MapaVagasDSAM5 mapa{};
        const EstadoVagaMistral5HIP* unica_vaga = nullptr;
        for (const ParteDoPasso& p : partes) {
            if (p.tokens == 0u) continue;
            const uint32_t idx = mapa.num_vagas++;
            if (idx == 0u) unica_vaga = p.vaga;
            const EstadoVagaMistral5HIP& kv = *p.vaga;
            mapa.tabela_paginas[idx] = kv.tabela_paginas;
            mapa.k_fp8[idx] = kv.dsa_k_fp8[di];
            mapa.k_esc[idx] = kv.dsa_k_esc[di];
            mapa.v_fp8[idx] = kv.dsa_v_fp8[di];
            mapa.v_esc[idx] = kv.dsa_v_esc[di];
            mapa.idx_k_fp8[idx] = kv.dsa_idx_k_fp8[di];
            mapa.idx_k_esc[idx] = kv.dsa_idx_k_esc[di];
            mapa.linha_ini[idx] = p.linha;
            mapa.pos_ini[idx] = p.posicao;
            const uint32_t comp_v = p.posicao + p.tokens;
            if (comp_v > uint32_t(DSA_TOPK)) precisa_esparsa = true;
            comp_max_global = std::max<uint32_t>(comp_max_global, comp_v);
            max_n_sel = std::max<uint32_t>(max_n_sel, std::min<uint32_t>(comp_v, uint32_t(DSA_TOPK)));
        }

        const ItemDensaConjunta q = {d.wq, x_in, tela.buf_q, nullptr}, k = {d.wk, x_in, tela.buf_k, nullptr},
                                v = {d.wv, x_in, tela.buf_v, nullptr}, ik = {d.idx_wk, x_in, tela.buf_idx_k, nullptr},
                                g_moe = {moe.gate, tela.x_moe_norm, nullptr, tela.buf_router_logits},
                                dn_moe = {moe.down_proj, tela.x_moe_norm, tela.buf_latente_in, nullptr};
        if (precisa_esparsa) {
            hipLaunchKernelGGL(mistral5_layernorm_vetor_m16, dim3(tokens), dim3(256u), 0, stream,
                               x_in, d.idx_q_input_norm_w, d.idx_q_input_norm_b, tela.x_idx_q_norm,
                               tokens, OCULTO, DSA_IDX_NORM_EPS);
            checar_lancamento_hip("mistral5_layernorm_vetor_m16");
            const ItemDensaConjunta iq = {d.idx_wq_b, tela.x_idx_q_norm, tela.buf_idx_q, nullptr},
                                    iw = {d.idx_weights_proj, x_in, tela.buf_idx_w, nullptr};
            lancar_densas_conjuntas({q, k, v, iq, ik, iw, g_moe, dn_moe}, tokens, stream);
        } else {
            lancar_densas_conjuntas({q, k, v, ik, g_moe, dn_moe}, tokens, stream);
        }

        if (tokens > 0u && mapa.num_vagas > 0u) {
            if (mapa.num_vagas == 1u) {
                const EstadoVagaMistral5HIP& kv = *unica_vaga;
                hipLaunchKernelGGL(dsa_preparar_fp8_m16, dim3(tokens), dim3(256u), 0, stream,
                                   tela.buf_k, tela.buf_v, tela.buf_idx_k, d.idx_k_norm_w, d.idx_k_norm_b,
                                   kv.tabela_paginas, kv.dsa_k_fp8[di], kv.dsa_k_esc[di],
                                   kv.dsa_v_fp8[di], kv.dsa_v_esc[di], kv.dsa_idx_k_fp8[di], kv.dsa_idx_k_esc[di],
                                   mapa.pos_ini[0], tokens);
                checar_lancamento_hip("dsa_preparar_fp8_m16");
            } else {
                hipLaunchKernelGGL(dsa_preparar_fp8_vagas_m16, dim3(tokens), dim3(256u), 0, stream,
                                   tela.buf_k, tela.buf_v, tela.buf_idx_k, d.idx_k_norm_w, d.idx_k_norm_b,
                                   mapa, tokens);
                checar_lancamento_hip("dsa_preparar_fp8_vagas_m16");
            }
            lancar_kernel(moe_roteador_sigmoid_bias_m16, dim3(tokens), dim3(32u), stream, true,
                          tela.buf_router_logits, moe.router_biases, tela.buf_expert_ids,
                          tela.buf_expert_pesos, tokens, MOE_ESCALA_ROTEADO);

            const int32_t* topk_indices = nullptr;
            if (precisa_esparsa) {
                arena_prefill_.garantir();
                auto& ar = arena_prefill_;
                float* scores_dsa = reinterpret_cast<float*>(ar.buf_moe_h);
                int32_t* topk_dsa = reinterpret_cast<int32_t*>(ar.buf_moe_parcial_f32);
                hipLaunchKernelGGL(dsa_indexador_pontuar_vagas_m5,
                                   dim3((comp_max_global + IDX_POSICOES_GRUPO - 1u) / IDX_POSICOES_GRUPO, mapa.num_vagas),
                                   dim3(256u), 0, stream,
                                   tela.buf_idx_q, tela.buf_idx_w, mapa, scores_dsa, tokens, comp_max_global);
                checar_lancamento_hip("dsa_indexador_pontuar_vagas_m5");
                hipLaunchKernelGGL(mistral5_dsa_topk_selecionar_vagas_m5<32u>, dim3(tokens), dim3(1024u), 0, stream,
                                   scores_dsa, topk_dsa, mapa, tokens, comp_max_global);
                checar_lancamento_hip("mistral5_dsa_topk_selecionar_vagas_m5");
                topk_indices = topk_dsa;
            }
            const uint32_t pedacos_ativos = std::max<uint32_t>(
                1u, (max_n_sel + DSA_POSICOES_PEDACO - 1u) / DSA_POSICOES_PEDACO);
            if (mapa.num_vagas == 1u && !precisa_esparsa) {
                const EstadoVagaMistral5HIP& kv = *unica_vaga;
                hipLaunchKernelGGL(dsa_atender_parcial_m16, dim3(pedacos_ativos, tokens), dim3(64u), 0, stream,
                                   tela.buf_q, kv.tabela_paginas, static_cast<const int32_t*>(nullptr),
                                   kv.dsa_k_fp8[di], kv.dsa_k_esc[di], kv.dsa_v_fp8[di], kv.dsa_v_esc[di],
                                   tela.buf_dsa_parciais, mapa.pos_ini[0], tokens);
                checar_lancamento_hip("dsa_atender_parcial_m16");
            } else {
                hipLaunchKernelGGL(dsa_atender_parcial_vagas_m16, dim3(pedacos_ativos, tokens), dim3(64u), 0, stream,
                                   tela.buf_q, mapa, topk_indices, tela.buf_dsa_parciais, tokens);
                checar_lancamento_hip("dsa_atender_parcial_vagas_m16");
            }
            hipLaunchKernelGGL(dsa_atender_reduzir_m16, dim3(DSA_CABECAS_Q, tokens), dim3(256u), 0, stream,
                               tela.buf_dsa_parciais, tela.buf_ffn_inter, tokens, pedacos_ativos);
            checar_lancamento_hip("dsa_atender_reduzir_m16");
        }
        if (saida != nullptr) lancar_densa(d.wo, tela.buf_ffn_inter, saida, nullptr, tokens, 0u, stream);
    }

    /** Projeção `wo` do mixer de um bloco do tronco, com a entrada e a conexão residual em que ela escreve. */
    struct SaidaMixer {
        const MatrizDensaGPU& wo;
        const uint16_t* x;
        const PesosConexaoWideGPU& conexao;
    };

    /**
     * Lança `wo` do mixer, que grava direto em `tela.wide_buf`.
     */
    static void lancar_saida_mixer(const SaidaMixer& mixer, ArenaPassoMistral5HIP& tela, uint32_t tokens, hipStream_t stream) {
        lancar_densa_fusao<0, 1>(mixer.wo, mixer.x, nullptr, nullptr, tokens, 0u, stream,
                                 nullptr, nullptr, tela.wide_buf, mixer.conexao.write_logit, mixer.conexao.retention_logit);
    }

    /**
     * Executa um bloco Shortcut Latent-MoE completo para `1 <= tokens <= 16` com alta ocupação (`16` ondas/SIMD em `w1` e
     * `10` ondas/SIMD em `w2` esparso), fusão `w1_com_up` e igualdade `0 ULP` bit a bit com `B = 1`.
     */
    void executar_moe_latente(const PesosBlocoMoEGPU& bloco, const uint16_t* x_shared,
                              ArenaPassoMistral5HIP& tela, uint16_t* saida, uint32_t tokens,
                              hipStream_t stream, bool wide_tronco = false, bool roteado = false,
                              const SaidaMixer* mixer = nullptr, bool w1_ao_lado = false) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;

        if (!roteado) {
            hipLaunchKernelGGL(moe_roteador_sigmoid_bias_m16, dim3(tokens), dim3(32u), 0, stream,
                               tela.buf_router_logits, bloco.router_biases, tela.buf_expert_ids,
                               tela.buf_expert_pesos, tokens, MOE_ESCALA_ROTEADO);
            checar_lancamento_hip("moe_roteador_sigmoid_bias_m16");
        }

        const bool co_lancar_w1 = w1_ao_lado && roteado;
        const auto grade = dim3(MOE_INTERMEDIARIO / 32u, tokens * uint32_t(TOPK));
        if (tokens >= 2u) {
            lancar_kernel(moe_latente_w1_m5<4>, grade, dim3(256u), stream, co_lancar_w1,
                          tela.buf_latente_in, bloco.w1_dados, bloco.w1_escalas, tela.buf_expert_ids, tela.buf_moe_h, tokens);
        } else {
            lancar_kernel(moe_latente_w1_m5<1>, grade, dim3(256u), stream, co_lancar_w1,
                          tela.buf_latente_in, bloco.w1_dados, bloco.w1_escalas, tela.buf_expert_ids, tela.buf_moe_h, tokens);
        }
        if (mixer != nullptr) lancar_saida_mixer(*mixer, tela, tokens, stream);
        if (tokens > 1u) {
            lancar_kernel(moe_latente_w2_esparso_m5<true>, dim3(MOE_W2_PARTES, TOPK, tokens), dim3(256u), stream, mixer != nullptr,
                          tela.buf_moe_h, bloco.w2_dados, bloco.w2_escalas, tela.buf_expert_ids, tela.buf_moe_parcial_f32, tokens);
        } else {
            lancar_kernel(moe_latente_w2_esparso_m5<false>, dim3(MOE_W2_PARTES, TOPK, tokens), dim3(256u), stream, mixer != nullptr,
                          tela.buf_moe_h, bloco.w2_dados, bloco.w2_escalas, tela.buf_expert_ids, tela.buf_moe_parcial_f32, tokens);
        }

        hipLaunchKernelGGL(moe_latente_reduzir_norma_m5<MOE_W2_PARTES>, dim3(tokens), dim3(192u), 0, stream,
                           tela.buf_moe_parcial_f32, tela.buf_expert_pesos, bloco.routed_norm, tela.buf_latente_norm, tokens, NORM_EPS);
        checar_lancamento_hip("moe_latente_reduzir_norma_m5(routed)");

        const MatrizDensaGPU& w1 = bloco.shared_w1;
        const MatrizDensaGPU& up = bloco.up_proj;
        const bool w1_com_up = wide_tronco && w1.formato == FormatoMatrizDensa::MXFP4Bloco32 &&
                               w1.linhas > 1024u && w1.colunas == uint32_t(OCULTO) &&
                               up.formato == FormatoMatrizDensa::INT8PorCanal &&
                               up.linhas > 1024u && up.colunas <= 1024u;
        if (w1_com_up) {
            const ProjecaoGemvM5 p_w1 = {tela.wide_buf, w1.dados, w1.escalas_e8m0, tela.buf_ffn_inter, w1.linhas, w1.colunas};
            const ProjecaoGemvM5 p_up = {tela.buf_latente_norm, up.dados, up.escalas_f32, saida, up.linhas, up.colunas};
            const uint32_t blocos = (w1.linhas + 31u) / 32u + (up.linhas + 31u) / 32u;
            const uint32_t grade_t = (tokens + 3u) / 4u;
            if (tokens == 1u) {
                hipLaunchKernelGGL((mistral5_gemv_w1_e_up_m5<1, false>), dim3(blocos, 1u), dim3(256u), 0, stream,
                                   p_w1, bloco.conexao_ffn.read_logit, bloco.ffn_norm, p_up, 1u);
            } else if (tokens <= 4u) {
                hipLaunchKernelGGL((mistral5_gemv_w1_e_up_m5<4, false>), dim3(blocos, grade_t), dim3(256u), 0, stream,
                                   p_w1, bloco.conexao_ffn.read_logit, bloco.ffn_norm, p_up, tokens);
            } else {
                hipLaunchKernelGGL((mistral5_gemv_w1_e_up_m5<4, true>), dim3(blocos, grade_t), dim3(256u), 0, stream,
                                   p_w1, bloco.conexao_ffn.read_logit, bloco.ffn_norm, p_up, tokens);
            }
            checar_lancamento_hip("mistral5_gemv_w1_e_up_m5");
        } else {
            lancar_densa(up, tela.buf_latente_norm, saida, nullptr, tokens, 0u, stream);
        }

        if (wide_tronco) {
            if (!w1_com_up) {
                lancar_densa_fusao<1, 2>(w1, tela.wide_buf, tela.buf_ffn_inter, nullptr, tokens, 0u, stream,
                                         bloco.conexao_ffn.read_logit, bloco.ffn_norm, nullptr, nullptr, nullptr, true);
            }
            lancar_densa_fusao<0, 1>(bloco.shared_w2, tela.buf_ffn_inter, saida, nullptr, tokens, 1u, stream,
                                     nullptr, nullptr, tela.wide_buf, bloco.conexao_ffn.write_logit,
                                     bloco.conexao_ffn.retention_logit);
        } else {
            lancar_densa_fusao<0, 2>(bloco.shared_w1, x_shared, tela.buf_ffn_inter, nullptr, tokens, 0u, stream,
                                     nullptr, nullptr, nullptr, nullptr, nullptr, true);
            lancar_densa(bloco.shared_w2, tela.buf_ffn_inter, saida, nullptr, tokens, 1u, stream);
        }
    }

    /**
     * Executa um dos 44 blocos físicos de `dimensoes_mistral5::BLOCOS_FISICOS` sobre `tela.wide_buf`.
     */
    void executar_bloco_fisico(int idx_bloco, ArenaPassoMistral5HIP& tela, std::span<const ParteDoPasso> partes, uint32_t tokens,
                               bool gravar_snaps, hipStream_t stream) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        const auto& desc = BLOCOS_FISICOS[idx_bloco];
        const bool tem_moe = (desc.indice_moe >= 0);

        if (desc.indice_gdp >= 0) {
            const auto& g = pesos_.gdp[desc.indice_gdp];
            if (tem_moe) {
                const auto& bm = pesos_.moe[desc.indice_moe];
                hipLaunchKernelGGL(wide_residual_ler_duplo_rmsnorm_m16, dim3(tokens), dim3(256u), 0, stream,
                                   tela.wide_buf, bm.shortcut_read_logit, bm.shortcut_pre_norm, tela.x_moe_norm,
                                   g.conexao.read_logit, g.attn_norm, tela.x_norm, tokens, NORM_EPS);
                checar_lancamento_hip("wide_residual_ler_duplo_rmsnorm_m16(gdp_moe)");
                lancar_densas_conjuntas({{g.w_in_proj, tela.x_norm, tela.buf_gdp_in, nullptr},
                                         {g.w_beta_decay, tela.x_norm, tela.buf_gdp_bd, nullptr},
                                         {bm.gate, tela.x_moe_norm, nullptr, tela.buf_router_logits},
                                         {bm.down_proj, tela.x_moe_norm, tela.buf_latente_in, nullptr}}, tokens, stream);
            } else {
                lancar_entrada_gdp(g, tela, tokens, stream);
            }

            GrupoGdpM5 grupo{};
            for (const ParteDoPasso& p : partes) {
                const EstadoVagaMistral5HIP& dona = *p.vaga;
                const bool guardar = gravar_snaps && p.tokens > 1u;
                const uint32_t passos_anel = guardar ? p.tokens : 1u;
                const uint64_t fim = (dona.versao_gdp + passos_anel) % EstadoVagaMistral5HIP::VERSOES_GDP;
                float* anel_s = dona.gdp_s_versoes + uint64_t(desc.indice_gdp) * EstadoVagaMistral5HIP::FLOATS_S_POR_CAMADA;
                float* anel_conv = dona.gdp_conv_versoes + uint64_t(desc.indice_gdp) * EstadoVagaMistral5HIP::FLOATS_CONV_POR_CAMADA;
                grupo.g[grupo.vagas++] = {tela.buf_gdp_in + uint64_t(p.linha) * g.w_in_proj.linhas, g.qkv_conv1d,
                                          dona.gdp_conv_q[desc.indice_gdp], anel_conv + fim * EstadoVagaMistral5HIP::FLOATS_CONV_TOTAL,
                                          tela.buf_gdp_bd + uint64_t(p.linha) * g.w_beta_decay.linhas, g.a_log, g.dt_bias, g.o_norm,
                                          dona.gdp_estado_s[desc.indice_gdp], anel_s + fim * EstadoVagaMistral5HIP::FLOATS_S_TOTAL,
                                          tela.buf_o_gdp + uint64_t(p.linha) * GDP_DIM_SAIDA, p.tokens, NORM_EPS,
                                          guardar ? anel_s : nullptr, EstadoVagaMistral5HIP::FLOATS_S_TOTAL,
                                          guardar ? anel_conv : nullptr, EstadoVagaMistral5HIP::FLOATS_CONV_TOTAL,
                                          0u, passos_anel - 1u, dona.versao_gdp + 1u};
            }
            const float* biases = tem_moe ? pesos_.moe[desc.indice_moe].router_biases : nullptr;
            const uint32_t blocos = uint32_t(GDP_CABECAS_V) * grupo.vagas + (tem_moe ? tokens : 0u);
            if (grupo.vagas > 1u) {
                hipLaunchKernelGGL(gdp_vagas_m5, dim3(blocos), dim3(256u), 0, stream, grupo, tela.buf_router_logits, biases,
                                   tela.buf_expert_ids, tela.buf_expert_pesos, MOE_ESCALA_ROTEADO);
                checar_lancamento_hip("gdp_vagas_m5");
            } else if (tem_moe) {
                hipLaunchKernelGGL(gdp_com_roteador_m5, dim3(blocos), dim3(256u), 0, stream, grupo.g[0], tela.buf_router_logits, biases,
                                   tela.buf_expert_ids, tela.buf_expert_pesos, MOE_ESCALA_ROTEADO);
                checar_lancamento_hip("gdp_com_roteador_m5");
            } else {
                const ArgsGdpM5& u = grupo.g[0];
                hipLaunchKernelGGL(gdp_recorrencia_h3_m16, dim3(blocos), dim3(256u), 0, stream,
                                   u.entrada_in, u.peso_conv, u.estado_conv, u.estado_conv_saida, u.beta_decay_bruto, u.a_log, u.dt_bias,
                                   u.o_norm_peso, u.estado_s, u.estado_s_saida, u.saida_o, u.tokens, 1.0f, u.eps_norm, u.snap_s,
                                   u.stride_snap_s, u.snap_conv, u.stride_snap_conv, u.snap_ini, u.snap_qtd, u.snap_desl);
                checar_lancamento_hip("gdp_recorrencia_h3_m16");
            }
            if (!tem_moe) lancar_saida_mixer({g.wo, tela.buf_o_gdp, g.conexao}, tela, tokens, stream);
        } else if (desc.indice_dsa >= 0) {
            const auto& d = pesos_.dsa[desc.indice_dsa];
            const auto& bm = pesos_.moe[desc.indice_moe];
            hipLaunchKernelGGL(wide_residual_ler_duplo_rmsnorm_m16, dim3(tokens), dim3(256u), 0, stream,
                               tela.wide_buf, bm.shortcut_read_logit, bm.shortcut_pre_norm, tela.x_moe_norm,
                               d.conexao.read_logit, d.attn_norm, tela.x_norm, tokens, NORM_EPS);
            checar_lancamento_hip("wide_residual_ler_duplo_rmsnorm_m16(dsa_moe)");
            executar_dsa_camada(d, desc.indice_dsa, tela.x_norm, tela, nullptr, partes, tokens, stream, bm);
        } else if (desc.indice_densa >= 0) {
            const auto& f = pesos_.densa[desc.indice_densa];
            lancar_densa_fusao<1, 2>(f.w1, tela.wide_buf, tela.buf_ffn_inter, nullptr, tokens, 0u, stream,
                                     f.conexao.read_logit, f.ffn_norm, nullptr, nullptr, nullptr, false);
            lancar_densa_fusao<0, 1>(f.w2, tela.buf_ffn_inter, nullptr, nullptr, tokens, 0u, stream,
                                     nullptr, nullptr, tela.wide_buf, f.conexao.write_logit, f.conexao.retention_logit);
        }

        if (tem_moe) {
            const auto& bm = pesos_.moe[desc.indice_moe];
            const bool gdp = desc.indice_gdp >= 0;
            const SaidaMixer mixer = gdp ? SaidaMixer{pesos_.gdp[desc.indice_gdp].wo, tela.buf_o_gdp, pesos_.gdp[desc.indice_gdp].conexao}
                                         : SaidaMixer{pesos_.dsa[desc.indice_dsa].wo, tela.buf_ffn_inter, pesos_.dsa[desc.indice_dsa].conexao};
            executar_moe_latente(bm, nullptr, tela, tela.y_moe, tokens, stream, true, true, &mixer, !gdp);
        }
    }

    /**
     * Grava de forma vetorizada no KV do MTP (`IDX_DSA_MTP`) os pares `(emb, h)` confirmados de `1..4` vagas e copia
     * o estado final `buf_oculto_ultimo` de todas num único lançamento (`P3.2`), lendo diretamente dos buffers
     * persistentes `buf_readout_passo` e `buf_tokens_in` de cada vaga.
     */
    void encerrar_passo(ArenaPassoMistral5HIP& tela, std::span<const FimDoPasso> fins, hipStream_t stream, bool tem_visao_passo = false) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        if (fins.empty()) return;
        constexpr int IDX_DSA_MTP = CAMADAS_DSA;

        DescritorEncerrarM5 desc{};
        MapaVagasDSAM5 mapa_kv{};
        const EstadoVagaMistral5HIP* unica_kv = nullptr;
        uint16_t* dst_oc[4] = {nullptr, nullptr, nullptr, nullptr};
        const uint16_t* src_oc[4] = {nullptr, nullptr, nullptr, nullptr};
        uint32_t n_oc = 0u;

        for (const FimDoPasso& f : fins) {
            EstadoVagaMistral5HIP& kv = *f.vaga;
            if (n_oc < 4u) {
                dst_oc[n_oc] = kv.buf_oculto_ultimo;
                src_oc[n_oc] = kv.buf_readout_passo + uint64_t(f.aceitos - 1u) * OCULTO;
                ++n_oc;
            }
            if (f.pares == 0u) continue;
            const uint32_t idx = desc.vagas_com_pares++;
            if (idx == 0u) unica_kv = &kv;
            desc.oculto_vaga[idx] = kv.buf_oculto_ultimo;
            desc.readout_vaga[idx] = kv.buf_readout_passo;
            desc.tokens_vaga[idx] = kv.buf_tokens_in;
            desc.visao_emb[idx] = tem_visao_passo ? kv.buf_visao_emb : nullptr;
            desc.visao_idx[idx] = tem_visao_passo ? kv.buf_visao_idx : nullptr;
            desc.par_ini[idx] = desc.total_pares;
            desc.aceitos[idx] = f.aceitos;
            desc.tem_anterior[idx] = f.tinha_anterior ? 1u : 0u;

            mapa_kv.tabela_paginas[idx] = kv.tabela_paginas;
            mapa_kv.k_fp8[idx] = kv.dsa_k_fp8[IDX_DSA_MTP];
            mapa_kv.k_esc[idx] = kv.dsa_k_esc[IDX_DSA_MTP];
            mapa_kv.v_fp8[idx] = kv.dsa_v_fp8[IDX_DSA_MTP];
            mapa_kv.v_esc[idx] = kv.dsa_v_esc[IDX_DSA_MTP];
            mapa_kv.idx_k_fp8[idx] = kv.dsa_idx_k_fp8[IDX_DSA_MTP];
            mapa_kv.idx_k_esc[idx] = kv.dsa_idx_k_esc[IDX_DSA_MTP];
            mapa_kv.linha_ini[idx] = desc.total_pares;
            mapa_kv.pos_ini[idx] = f.posicao;

            desc.total_pares += f.pares;
        }
        desc.num_vagas = n_oc;
        mapa_kv.num_vagas = desc.vagas_com_pares;

        if (desc.total_pares > 0u) {
            hipLaunchKernelGGL(mistral5_preparar_cat_encerrar_m16, dim3(desc.total_pares), dim3(256u), 0, stream,
                               desc, pesos_.tok_embeddings, pesos_.mtp.norm_oculto, pesos_.mtp.norm_embed,
                               tela.buf_mtp_cat, NORM_EPS);
            checar_lancamento_hip("mistral5_preparar_cat_encerrar_m16");
            lancar_densa(pesos_.mtp.linear_fusao, tela.buf_mtp_cat, tela.buf_mtp_h0, nullptr, desc.total_pares, 0u, stream);
            if (n_oc > 0u) {
                lancar_kernel(mistral5_copiar_ocultos_lote_m16, dim3(n_oc), dim3(256u), stream, false,
                              dst_oc[0], src_oc[0], dst_oc[1], src_oc[1],
                              dst_oc[2], src_oc[2], dst_oc[3], src_oc[3], n_oc);
            }
            hipLaunchKernelGGL(mistral5_rmsnorm_vetor_m16, dim3(desc.total_pares), dim3(256u), 0, stream,
                               tela.buf_mtp_h0, pesos_.mtp.dsa.attn_norm, tela.x_norm, desc.total_pares, OCULTO, NORM_EPS);
            checar_lancamento_hip("mistral5_rmsnorm_vetor_m16(mtp_kv_fill)");
            lancar_densas_conjuntas({{pesos_.mtp.dsa.wk, tela.x_norm, tela.buf_k, nullptr},
                                     {pesos_.mtp.dsa.wv, tela.x_norm, tela.buf_v, nullptr},
                                     {pesos_.mtp.dsa.idx_wk, tela.x_norm, tela.buf_idx_k, nullptr}}, desc.total_pares, stream);
            if (mapa_kv.num_vagas == 1u) {
                const EstadoVagaMistral5HIP& kv = *unica_kv;
                hipLaunchKernelGGL(dsa_preparar_fp8_m16, dim3(desc.total_pares), dim3(256u), 0, stream,
                                   tela.buf_k, tela.buf_v, tela.buf_idx_k,
                                   pesos_.mtp.dsa.idx_k_norm_w, pesos_.mtp.dsa.idx_k_norm_b, kv.tabela_paginas,
                                   kv.dsa_k_fp8[IDX_DSA_MTP], kv.dsa_k_esc[IDX_DSA_MTP],
                                   kv.dsa_v_fp8[IDX_DSA_MTP], kv.dsa_v_esc[IDX_DSA_MTP],
                                   kv.dsa_idx_k_fp8[IDX_DSA_MTP], kv.dsa_idx_k_esc[IDX_DSA_MTP],
                                   mapa_kv.pos_ini[0], desc.total_pares);
                checar_lancamento_hip("dsa_preparar_fp8_m16(mtp_kv_fill)");
            } else {
                hipLaunchKernelGGL(dsa_preparar_fp8_vagas_m16, dim3(desc.total_pares), dim3(256u), 0, stream,
                                   tela.buf_k, tela.buf_v, tela.buf_idx_k,
                                   pesos_.mtp.dsa.idx_k_norm_w, pesos_.mtp.dsa.idx_k_norm_b,
                                   mapa_kv, desc.total_pares);
                checar_lancamento_hip("dsa_preparar_fp8_vagas_m16(mtp_kv_fill)");
            }
        } else if (n_oc > 0u) {
            lancar_kernel(mistral5_copiar_ocultos_lote_m16, dim3(n_oc), dim3(256u), stream, false,
                          dst_oc[0], src_oc[0], dst_oc[1], src_oc[1],
                          dst_oc[2], src_oc[2], dst_oc[3], src_oc[3], n_oc);
        }
    }

    /**
     * Cabeça de vocabulário e escolha do token das linhas de uma vaga só (`1..4` posições).
     */
    void lancar_lm_head(const uint16_t* x, EstadoVagaMistral5HIP& vaga, uint32_t n_logits, hipStream_t st,
                        bool rascunho = false, int32_t* token_destino = nullptr) const {
        arena_passo_.garantir();
        megakernel::amostragem::LinhasSorteio linhas{};
        if (!rascunho && vaga.amostragem.ativa()) linhas.acrescentar(vaga.d_param_amostragem, n_logits);
        const uint32_t masc_corte = (!rascunho && corta_vocabulario(vaga)) ? ((1u << n_logits) - 1u) : 0u;
        int32_t* dst_tok = (token_destino != nullptr) ? token_destino : vaga.buf_token_out;
        lancar_cabeca(x, arena_passo_, linhas, n_logits, masc_corte, st,
                      rascunho ? megakernel::mistral5::M5_CABECA_Z_RASCUNHO : megakernel::mistral5::M5_CABECA_Z_PADRAO,
                      dst_tok);
    }

    /** @param vaga estado da vaga @return bool verdadeiro se o pedido dela usa `top_p` ou `top_k`, que precisam de todos os logits */
    static bool corta_vocabulario(const EstadoVagaMistral5HIP& vaga) {
        return megakernel::amostragem::tem_cortes_sorteio(megakernel::amostragem::montar_param_amostragem(vaga.amostragem, 0u),
                                                          uint32_t(dimensoes_mistral5::VOCABULARIO));
    }

    /**
     * Cabeça de vocabulário (`INT8` em `--fast` ou `BF16` em Normal) para `1..16` linhas (`TM ∈ {1, 4, 8, 16}`):
     * - quando `masc_corte == 0`, executa triagem 1-bit + refino exato (`1,0×` leitura do plano de triagem, `0 ULP`);
     * - quando `masc_corte != 0`, lê a `lm_head` estritamente `1,0×`, gravando/sorteando `262.144` logits apenas para
     *   as linhas com `corta_vocabulario` e reduzindo linhas gulosas/temperatura direta inline sem tocar na DRAM (`P1.2`).
     */
    void lancar_cabeca(const uint16_t* x, ArenaPassoMistral5HIP& tela, const megakernel::amostragem::LinhasSorteio& linhas,
                       uint32_t n_logits, uint32_t masc_corte, hipStream_t st, float z,
                       int32_t* token_destino = nullptr,
                       megakernel::mistral5::MapaDestinoTokenM5 destino_mapa = {}) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        int32_t* dst_tok = (token_destino != nullptr) ? token_destino : tela.buf_token_out;
        const auto [buf_logits_vocab, buf_lm_sup] = tela.obter_vocab(arena_prefill_.pronta ? arena_prefill_.buf_gdp_in : nullptr);
        const uint32_t masc_todas = (n_logits >= 32u) ? 0xFFFFFFFFu : ((1u << n_logits) - 1u);
        masc_corte &= masc_todas;

        if (masc_corte == 0u) {
            const float* esc = cabeca_int8() ? pesos_.output_lm_head_int8.escalas_f32 : lm_escala_;
            if (n_logits <= 4u) {
                auto lancar_peq = [&]<int TM, bool BF16>(const void* pesos, const void* x_refino) {
                    hipLaunchKernelGGL(mistral5_cabeca_triagem_m16<TM>, dim3(M5_CABECA_BLOCOS), dim3(256u), 0, st,
                                       lm_plano_, lm_par_, esc, lm_colunas_, x, n_logits, z, linhas,
                                       buf_lm_sup, tela.buf_lm_melhor, tela.buf_lm_nfin, tela.buf_lm_xf16);
                    checar_lancamento_hip("mistral5_cabeca_triagem_m16");
                    hipLaunchKernelGGL((mistral5_cabeca_refino_m16<TM, BF16>), dim3(M5_CABECA_BLOCOS), dim3(256u), 0, st,
                                       pesos, esc, x_refino, n_logits, linhas, buf_lm_sup, tela.buf_lm_melhor,
                                       tela.buf_lm_nfin, tela.buf_lm_parcial, tela.buf_lm_ticket, dst_tok, destino_mapa);
                    checar_lancamento_hip("mistral5_cabeca_refino_m16");
                };
                auto por_fmt_peq = [&]<int TM>() {
                    if (cabeca_int8()) lancar_peq.template operator()<TM, false>(pesos_.output_lm_head_int8.dados, tela.buf_lm_xf16);
                    else lancar_peq.template operator()<TM, true>(pesos_.output_lm_head, x);
                };
                if (n_logits == 1u) por_fmt_peq.template operator()<1>();
                else por_fmt_peq.template operator()<4>();
            } else {
                hipLaunchKernelGGL(mistral5_cabeca_prologo_wmma_m16, dim3(16u), dim3(256u), 0, st,
                                   x, lm_colunas_, n_logits, cabeca_int8() ? 1u : 0u,
                                   tela.buf_lm_x_triagem, tela.buf_lm_x_exato, tela.buf_lm_soma_x, tela.buf_lm_norma_x,
                                   tela.buf_lm_nfin, tela.buf_lm_xf16);
                checar_lancamento_hip("mistral5_cabeca_prologo_wmma_m16");
                auto lancar_wmma = [&]<int TM, bool BF16>(const void* pesos, const void* x_refino) {
                    hipLaunchKernelGGL(mistral5_cabeca_triagem_wmma_m16<TM>, dim3(M5_CABECA_BLOCOS), dim3(256u), 0, st,
                                       lm_plano_, lm_par_, esc, tela.buf_lm_x_triagem, tela.buf_lm_x_exato,
                                       tela.buf_lm_soma_x, tela.buf_lm_norma_x, n_logits, z, linhas,
                                       buf_lm_sup, tela.buf_lm_melhor);
                    checar_lancamento_hip("mistral5_cabeca_triagem_wmma_m16");
                    hipLaunchKernelGGL((mistral5_cabeca_refino_m16<TM, BF16>), dim3(M5_CABECA_BLOCOS), dim3(256u), 0, st,
                                       pesos, esc, x_refino, n_logits, linhas, buf_lm_sup, tela.buf_lm_melhor,
                                       tela.buf_lm_nfin, tela.buf_lm_parcial, tela.buf_lm_ticket, dst_tok, destino_mapa);
                    checar_lancamento_hip("mistral5_cabeca_refino_m16(wmma)");
                };
                auto por_fmt_wmma = [&]<int TM>() {
                    if (cabeca_int8()) lancar_wmma.template operator()<TM, false>(pesos_.output_lm_head_int8.dados, tela.buf_lm_xf16);
                    else lancar_wmma.template operator()<TM, true>(pesos_.output_lm_head, x);
                };
                if (n_logits <= 8u) por_fmt_wmma.template operator()<8>();
                else por_fmt_wmma.template operator()<16>();
            }
            return;
        }

        MapaCabecaInteiraM5 mapa{};
        mapa.masc_corte = masc_corte;
        uint32_t m_corte = 0u;
        for (uint32_t m = 0u; m < n_logits; ++m) {
            if ((masc_corte & (1u << m)) != 0u) {
                mapa.idx_corte[m] = uint8_t(m_corte++);
            }
        }
        megakernel::amostragem::LinhasSorteio linhas_corte{};
        for (uint32_t p = 0u; p < linhas.pedidos; ++p) {
            const uint32_t l0 = linhas.primeira[p];
            const uint32_t l1 = (p + 1u < linhas.pedidos) ? linhas.primeira[p + 1u] : linhas.total;
            if (l1 > l0 && (masc_corte & (1u << l0)) != 0u) {
                linhas_corte.acrescentar(linhas.param[p], l1 - l0);
            }
        }

        const bool tem_diretas = (m_corte < n_logits);
        lancar_cabeca_inteira(x, buf_logits_vocab, n_logits, st, mapa, linhas,
                              tem_diretas ? tela.buf_lm_melhor : nullptr,
                              tem_diretas ? tela.buf_lm_nfin : nullptr);
        int32_t* dst_sorteio = (tem_diretas || destino_mapa.ativo != 0u) ? tela.buf_tok_corte : dst_tok;
        megakernel::amostragem::lancar_sorteio<uint32_t(VOCABULARIO)>(
            buf_logits_vocab, linhas_corte, tela.buf_amostra,
            reinterpret_cast<uint32_t*>(buf_lm_sup),
            dst_sorteio, st, [](const char* nome) { checar_lancamento_hip(nome); });
        if (tem_diretas || destino_mapa.ativo != 0u) {
            hipLaunchKernelGGL(mistral5_finalizar_cabeca_mista_m16, dim3(1u), dim3(32u), 0, st,
                               n_logits, mapa, tela.buf_tok_corte,
                               tem_diretas ? tela.buf_lm_melhor : nullptr,
                               tem_diretas ? tela.buf_lm_nfin : nullptr,
                               dst_tok, destino_mapa);
            checar_lancamento_hip("mistral5_finalizar_cabeca_mista_m16");
        }
    }

    /**
     * Logits do vocabulário inteiro com `1,0×` leitura da `lm_head` (`INT8` em `--fast` ou `BF16` em Normal) para `1..16` linhas.
     */
    void lancar_cabeca_inteira(
        const uint16_t* x,
        float* logits,
        uint32_t n_logits,
        hipStream_t st,
        megakernel::mistral5::MapaCabecaInteiraM5 mapa = {0xFFFFu, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}},
        megakernel::amostragem::LinhasSorteio linhas = {},
        unsigned long long* melhor_direto = nullptr,
        int32_t* nfin_direto = nullptr
    ) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        arena_passo_.garantir();
        if (n_logits > 8u && pesos_.output_lm_head_int8.pronta()) {
            hipLaunchKernelGGL(mistral5_preparar_xf16_lm_head_m16, dim3(8u), dim3(256u), 0, st,
                               x, arena_passo_.buf_lm_xf16, n_logits);
            checar_lancamento_hip("mistral5_preparar_xf16_lm_head_m16");
        }
        auto lancar = [&]<int TM>() {
            if (pesos_.output_lm_head_int8.pronta()) {
                hipLaunchKernelGGL(mistral5_gemv_lm_head_int8_m16<TM>, dim3(VOCABULARIO / 64u), dim3(256u), 0, st,
                                   x, reinterpret_cast<const int8_t*>(pesos_.output_lm_head_int8.dados),
                                   pesos_.output_lm_head_int8.escalas_f32, logits, n_logits,
                                   arena_passo_.buf_lm_xf16, mapa, linhas, melhor_direto, nfin_direto);
                checar_lancamento_hip("mistral5_gemv_lm_head_int8_m16");
            } else {
                hipLaunchKernelGGL(mistral5_gemv_bf16_m16<TM>, dim3(VOCABULARIO / 64u), dim3(256u), 0, st,
                                   x, pesos_.output_lm_head, logits, n_logits, mapa, linhas, melhor_direto, nfin_direto);
                checar_lancamento_hip("mistral5_gemv_bf16_m16");
            }
        };
        if (n_logits == 1u) lancar.template operator()<1>();
        else if (n_logits <= 4u) lancar.template operator()<4>();
        else if (n_logits <= 8u) lancar.template operator()<8>();
        else lancar.template operator()<16>();
    }

    /**
     * Enfileira o tronco (embedding -> 44 blocos -> readout final) sobre `stream` usando `tela`, publicando o readout
     * final e os tokens de entrada simultaneamente em `tela.buf_readout_passo` e nos buffers persistentes de cada vaga.
     */
    void enfileirar_tronco(ArenaPassoMistral5HIP& tela, std::span<const ParteDoPasso> partes, uint32_t n_tokens, bool gravar_snaps,
                           hipStream_t stream, const uint16_t* emb_visao = nullptr, const int32_t* idx_visao = nullptr) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        hipLaunchKernelGGL(mistral5_embedding_wide_init_m16, dim3(12u, n_tokens), dim3(256u), 0, stream,
                           pesos_.tok_embeddings, tela.buf_tokens_in, tela.wide_buf, n_tokens, emb_visao, idx_visao);
        checar_lancamento_hip("mistral5_embedding_wide_init_m16");

        for (int b = 0; b < CAMADAS_FISICAS; ++b) {
            executar_bloco_fisico(b, tela, partes, n_tokens, gravar_snaps, stream);
        }

        ArgsReadoutVagasM5 args_ro{};
        args_ro.tokens_passo = tela.buf_tokens_in;
        for (const ParteDoPasso& p : partes) {
            if (args_ro.num_vagas >= 4u) break;
            const uint32_t idx = args_ro.num_vagas++;
            args_ro.readout_vaga[idx] = p.vaga->buf_readout_passo;
            args_ro.tok_vaga[idx] = p.vaga->buf_tokens_in;
            args_ro.linha_ini[idx] = p.linha;
        }
        hipLaunchKernelGGL(wide_residual_ler_rmsnorm_vagas_m16, dim3(n_tokens), dim3(256u), 0, stream,
                           tela.wide_buf, pesos_.wide_readout_logit, pesos_.norm_final, tela.buf_readout_passo,
                           args_ro, n_tokens, NORM_EPS);
        checar_lancamento_hip("wide_residual_ler_rmsnorm_vagas_m16(final)");
    }

    /**
     * Enfileira o tronco e a cabeça (`lm_head` -> `argmax` ou amostragem) de uma vaga só.
     */
    void enfileirar_tronco_e_cabeca(EstadoVagaMistral5HIP& vaga, ArenaPassoMistral5HIP& tela, uint32_t n_tokens, uint32_t n_logits,
                                    bool gravar_snaps, hipStream_t stream,
                                    bool tem_visao_passo = false) const {
        const ParteDoPasso parte = {&vaga, 0u, n_tokens, vaga.posicao_atual};
        const uint16_t* emb_v = tem_visao_passo ? vaga.buf_visao_emb : nullptr;
        const int32_t* idx_v = tem_visao_passo ? vaga.buf_visao_idx : nullptr;
        enfileirar_tronco(tela, {&parte, 1u}, n_tokens, gravar_snaps, stream, emb_v, idx_v);
        const uint16_t* x_lm = (n_logits == 1u)
            ? (tela.buf_readout_passo + uint64_t(n_tokens - 1u) * dimensoes_mistral5::OCULTO)
            : tela.buf_readout_passo;
        lancar_lm_head(x_lm, vaga, n_logits, stream);
    }

    /**
     * Despacha projeção linear densa em WMMA `16×16×16` para blocos de prefill (`M >= 16`), com o tamanho do grupo escolhido
     * pela quantidade deles.
     *
     * @param m matriz residente (`INT8PorCanal`, `colunas` múltiplo de 32, ou `MXFP4Bloco32`, múltiplo de 64)
     * @param x entrada `[tokens, passo_x]` BF16, com `m.colunas` usadas em cada linha
     * @param y_bf16 saída BF16 (ou nullptr se `y_f32 != nullptr`)
     * @param y_f32 saída FP32 (ou nullptr se `y_bf16 != nullptr`)
     * @param tokens quantidade M de tokens (`1..4096`)
     * @param somar 1 para acumular, 0 para sobrescrever
     * @param sqrelu 1 para aplicar `sqReLU` clamp `16.0` no epílogo
     * @param stream fluxo HIP
     * @param passo_x BF16 entre linhas de `x` (`0` = linhas seguidas)
     * @param passo_y elementos entre linhas da saída (`0` = linhas seguidas)
     * @param ao_lado verdadeiro para omitir a barreira de pacote anterior (`hipExtAnyOrderLaunch`) quando entradas e
     *   saídas forem disjuntas do kernel precedente
     * @return void
     */
    static void lancar_densa_wmma(const MatrizDensaGPU& m, const uint16_t* x, uint16_t* y_bf16, float* y_f32,
                                  uint32_t tokens, uint32_t somar, uint32_t sqrelu, hipStream_t stream, uint32_t passo_x = 0u,
                                  uint32_t passo_y = 0u, bool ao_lado = false) {
        using namespace megakernel::mistral5;
        const uint32_t px = (passo_x != 0u) ? passo_x : m.colunas;
        const uint32_t py = (passo_y != 0u) ? passo_y : m.linhas;
        const uint32_t faixas_m = (tokens + GEMM_MT - 1u) / GEMM_MT;
        constexpr uint32_t WGPS = 20u;  // da gfx1151
        // Turnos por WGP até o último grupo acabar. O largo divide melhor cada leitura (o estreito custa ~15% a mais por linha), mas
        // com poucos grupos o último turno dele fica quase vazio.
        auto turnos = [](uint32_t grupos) { return (grupos + WGPS - 1u) / WGPS; };
        const uint32_t largos = faixas_m * ((m.linhas + 255u) / 256u);
        const bool estreito = turnos(2u * largos) * 23u < turnos(largos) * 40u;
        if (m.formato == FormatoMatrizDensa::MXFP4Bloco32 && y_bf16 != nullptr) {
            if (m.colunas % 64u != 0u) throw std::runtime_error("ExecutorMistral5HIP::lancar_densa_wmma: MXFP4 columns must be a multiple of 64");
            auto lancar = [&]<uint32_t NT, SaidaGemmM5 SAIDA>() {
                lancar_kernel(mistral5_gemm_mxfp4_wmma_m5<NT, SAIDA>, dim3(faixas_m, (m.linhas + NT - 1u) / NT), dim3(NT),
                              stream, ao_lado, x, m.dados, m.escalas_e8m0, y_bf16, tokens, m.linhas, m.colunas, px, py);
            };
            auto escolher = [&]<SaidaGemmM5 SAIDA>() {
                if (estreito) lancar.template operator()<128u, SAIDA>();
                else lancar.template operator()<256u, SAIDA>();
            };
            if (sqrelu) escolher.template operator()<SaidaGemmM5::SQRELU>();
            else if (somar) escolher.template operator()<SaidaGemmM5::SOMAR>();
            else escolher.template operator()<SaidaGemmM5::GRAVAR>();
        } else if (m.formato == FormatoMatrizDensa::INT8PorCanal) {
            auto lancar = [&]<int F, uint32_t NT, SaidaGemmM5 SAIDA>(TipoSaidaGemmM5<SAIDA>* y) {
                constexpr uint32_t MT = 32u * uint32_t(F);
                lancar_kernel(mistral5_gemm_int8_wmma_m5<F, NT, SAIDA>, dim3((tokens + MT - 1u) / MT, (m.linhas + NT - 1u) / NT),
                              dim3(threads_gemm_int8_m5(F, NT)), stream, ao_lado, x, reinterpret_cast<const int8_t*>(m.dados),
                              m.escalas_f32, y, tokens, m.linhas, m.colunas, px, py);
            };
            auto escolher = [&]<SaidaGemmM5 SAIDA>(TipoSaidaGemmM5<SAIDA>* y) {
                if (estreito) lancar.template operator()<4, 128u, SAIDA>(y);
                else lancar.template operator()<4, 256u, SAIDA>(y);
            };
            const bool larga = m.linhas > 256u;
            if (sqrelu && larga && y_bf16) escolher.template operator()<SaidaGemmM5::SQRELU>(y_bf16);
            else if (somar && larga && y_bf16) escolher.template operator()<SaidaGemmM5::SOMAR>(y_bf16);
            else if (sqrelu || somar) throw std::runtime_error("ExecutorMistral5HIP::lancar_densa_wmma: unsupported INT8 output");
            else if (y_f32) escolher.template operator()<SaidaGemmM5::GRAVAR_F32>(y_f32);
            else if (larga) escolher.template operator()<SaidaGemmM5::GRAVAR>(y_bf16);
            else lancar.template operator()<2, 128u, SaidaGemmM5::GRAVAR>(y_bf16);
        } else {
            throw std::runtime_error("ExecutorMistral5HIP::lancar_densa_wmma: invalid matrix format");
        }
    }

    /**
     * Executa um macro-bloco de prefill (`16..4096` tokens) via GEMM WMMA `128×256×64`, Latent MoE agrupado por expert
     * e atenção MQA `16:1` WMMA FP8, pulando `lm_head` em blocos intermediários (`calcular_logits = false`).
     *
     * @param vaga estado da vaga (avança `posicao_atual` e `mtp_kv_posicao` somente se concluir sem erro)
     * @param tokens_ids_host arranjo host `[n_tokens]` de IDs Tekken v15
     * @param n_tokens quantidade de tokens no bloco (`1..M_MAX`)
     * @param calcular_logits verdadeiro apenas no último bloco do prompt (retorna argmax; senão retorna `-1` omitido)
     * @param visao_idx_host opcional `[n_tokens]` índices em `vaga.buf_visao_emb` (`-1` para texto)
     * @param guarda estados recorrentes a gravar no meio ou no fim do bloco (o prefixo não corta o bloco)
     * @param sincronizar_fim verdadeiro para sincronizar `st` ao fim de blocos intermediários; falso permite encavalar
     *   múltiplos blocos de `4096` tokens dentro do mesmo comando `bloco` de `8192+` tokens sem dreno intermediário
     * @param ja_sob_trava_npu verdadeiro quando o chamador já detém `GuardaPrefillNPUMultiprocesso` na linha `bloco`
     * @return int32_t próximo token se `calcular_logits=true`, ou `-1` se intermediário
     */
    int32_t executar_prefill_bloco(EstadoVagaMistral5HIP& vaga, const int32_t* tokens_ids_host,
                                   uint32_t n_tokens, bool calcular_logits,
                                   const int32_t* visao_idx_host = nullptr,
                                   const GuardaPrefixoBloco& guarda = {},
                                   bool sincronizar_fim = true,
                                   bool ja_sob_trava_npu = false) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        if (vaga.contaminada) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: slot contaminated");
        }
        const uint32_t tokens_arbitro_npu = (!ja_sob_trava_npu && sessao_npu_ && n_tokens >= 1536u)
            ? std::max<uint32_t>(n_tokens, cadeia_NPU_E3::LIMIAR_TOKENS_M8B_ARBITRO_NPU)
            : 0u;
        cadeia_NPU_E3::GuardaPrefillNPUMultiprocesso guarda_npu_mp(false, tokens_arbitro_npu);
        if (guarda_npu_mp.ativa()) sincronizar_fim = true;
        const bool guardar = !guarda.vazia();
        const bool dois_estados = guarda.tokens[0] > 0u && guarda.tokens[1] > 0u;
        if (guarda.tokens[0] > n_tokens || guarda.tokens[1] > n_tokens || (dois_estados && guarda.tokens[0] >= guarda.tokens[1]) ||
            (guardar && (!guarda.gdp_s || !guarda.gdp_conv || !guarda.oculto))) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: invalid prefix snapshot request");
        }
        if (!pesos_.tok_embeddings) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: weights were moved or released");
        }
        if (!tokens_ids_host || n_tokens == 0u || n_tokens > ArenaPrefillMistral5HIP::M_MAX ||
            vaga.posicao_atual + n_tokens > vaga.contexto_max) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: block outside slot bounds");
        }
        for (uint32_t i = 0u; i < n_tokens; ++i) {
            if (tokens_ids_host[i] < 0 || tokens_ids_host[i] >= VOCABULARIO) {
                throw std::invalid_argument("ExecutorMistral5HIP::executar_prefill_bloco: token_id out of range");
            }
        }
        const bool tem_visao = (visao_idx_host != nullptr);
        if (tem_visao) {
            if (!vaga.buf_visao_emb) {
                throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: vision buffers absent");
            }
            for (uint32_t i = 0u; i < n_tokens; ++i) {
                if (visao_idx_host[i] >= int32_t(vaga.max_linhas_visao)) {
                    throw std::invalid_argument("ExecutorMistral5HIP::executar_prefill_bloco: vision index out of range");
                }
            }
        }

        descartar_passo_adiantado(vaga, true);
        arena_prefill_.garantir();
        arena_passo_.garantir();
        auto& ar = arena_prefill_;
        hipStream_t st = vaga.stream_exec;
        arena_passo_.sincronizar_fluxo(st);

        const uint32_t slot_pin = (ar.turno_pin++) & 1u;
        if (ar.pin_em_uso[slot_pin]) {
            if (hipEventSynchronize(ar.ev_pin[slot_pin]) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: H2D staging fence sync failed");
            }
            ar.pin_em_uso[slot_pin] = false;
        }
        std::memcpy(ar.h_tokens_pin[slot_pin], tokens_ids_host, size_t(n_tokens) * sizeof(int32_t));
        if (hipMemcpyAsync(ar.buf_tokens_in, ar.h_tokens_pin[slot_pin], size_t(n_tokens) * sizeof(int32_t),
                           hipMemcpyHostToDevice, st) != hipSuccess) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: H2D tokens failed");
        }
        if (tem_visao) {
            std::memcpy(ar.h_visao_pin[slot_pin], visao_idx_host, size_t(n_tokens) * sizeof(int32_t));
            if (hipMemcpyAsync(ar.buf_visao_idx, ar.h_visao_pin[slot_pin], size_t(n_tokens) * sizeof(int32_t),
                               hipMemcpyHostToDevice, st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: H2D visao_idx failed");
            }
        }
        if (hipEventRecord(ar.ev_pin[slot_pin], st) != hipSuccess) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: H2D staging fence record failed");
        }
        ar.pin_em_uso[slot_pin] = true;

        const bool tinha_anterior = vaga.ultimo_oculto_pronto;
        vaga.contaminada = true;
        vaga.ultimo_oculto_pronto = false;

        const uint16_t* emb_v = tem_visao ? vaga.buf_visao_emb : nullptr;
        const int32_t* idx_v = tem_visao ? ar.buf_visao_idx : nullptr;
        hipLaunchKernelGGL(mistral5_embedding_wide_init_m16, dim3(12u, n_tokens), dim3(256u), 0, st,
                           pesos_.tok_embeddings, ar.buf_tokens_in, ar.wide_buf, n_tokens, emb_v, idx_v);
        checar_lancamento_hip("mistral5_embedding_wide_init_m16(prefill)");

        // A saída de cada sub-bloco só entra nos streams residuais na leitura seguinte, num kernel só. Até lá, `delta` não
        // pode ser regravado. Devolve os BF16 entre linhas da saída: `passo`, ou linhas seguidas na primeira leitura do bloco.
        struct EscritaResidual {
            const uint16_t* delta;
            const uint16_t* write_logit;
            const uint16_t* retention_logit;
        };
        EscritaResidual pendente = {nullptr, nullptr, nullptr};
        auto ler_residual_fatia = [&](hipStream_t fluxo_r, uint32_t off_t, uint32_t len_t, bool limpar_pendente,
                                      uint32_t passo, const uint16_t* read_a, const uint16_t* norma_a, uint16_t* saida_a,
                                      const uint16_t* read_b = nullptr, const uint16_t* norma_b = nullptr,
                                      uint16_t* saida_b = nullptr, bool ao_lado = false) -> uint32_t {
            if (pendente.delta == nullptr) passo = uint32_t(OCULTO);
            uint16_t* wide_sub = ar.wide_buf + uint64_t(off_t) * WIDE_RESIDUAL_LARGURA;
            uint16_t* sa_sub = saida_a + uint64_t(off_t) * passo;
            uint16_t* sb_sub = saida_b ? (saida_b + uint64_t(off_t) * passo) : nullptr;
            if (pendente.delta != nullptr) {
                const uint16_t* delta_sub = pendente.delta + uint64_t(off_t) * uint32_t(OCULTO);
                if (read_b != nullptr) {
                    lancar_kernel(wide_residual_escrever_ler_m5<true>, dim3(len_t), dim3(256u), fluxo_r, ao_lado,
                                  wide_sub, delta_sub, pendente.write_logit, pendente.retention_logit,
                                  read_a, norma_a, sa_sub, read_b, norma_b, sb_sub, passo,
                                  len_t, WIDE_RESIDUAL_MAX_FORGET, NORM_EPS);
                } else {
                    lancar_kernel(wide_residual_escrever_ler_m5<false>, dim3(len_t), dim3(256u), fluxo_r, ao_lado,
                                  wide_sub, delta_sub, pendente.write_logit, pendente.retention_logit,
                                  read_a, norma_a, sa_sub, read_b, norma_b, sb_sub, passo,
                                  len_t, WIDE_RESIDUAL_MAX_FORGET, NORM_EPS);
                }
                if (limpar_pendente) pendente.delta = nullptr;
            } else if (read_b != nullptr) {
                lancar_kernel(wide_residual_ler_duplo_rmsnorm_m16, dim3(len_t), dim3(256u), fluxo_r, ao_lado,
                              wide_sub, read_a, norma_a, sa_sub, read_b, norma_b, sb_sub, len_t, NORM_EPS);
            } else {
                lancar_kernel(wide_residual_ler_rmsnorm_m16, dim3(len_t), dim3(256u), fluxo_r, ao_lado,
                              wide_sub, read_a, norma_a, sa_sub, len_t, NORM_EPS);
            }
            return passo;
        };
        auto ler_residual = [&](uint32_t passo, const uint16_t* read_a, const uint16_t* norma_a, uint16_t* saida_a,
                                const uint16_t* read_b = nullptr, const uint16_t* norma_b = nullptr,
                                uint16_t* saida_b = nullptr, bool ao_lado = false) -> uint32_t {
            return ler_residual_fatia(st, 0u, n_tokens, true, passo, read_a, norma_a, saida_a, read_b, norma_b, saida_b, ao_lado);
        };
        constexpr uint32_t PASSO_OCULTO = uint32_t(OCULTO) + FOLGA_LINHA_M5;
        const bool tem_alguma_familia_npu =
            (npu_usar_entrada_ || npu_usar_saida_ || npu_usar_shared_) && (npu_mascara_camadas_ != 0ull);
        if (sessao_npu_ && !sessao_npu_->ativa()) sessao_npu_->aguardar_ociosa();
        if (exigir_npu_ && (!sessao_npu_ || !sessao_npu_->ativa() || !tem_alguma_familia_npu))
            throw std::runtime_error("mistral5: prefill requires an active NPU session");
        const bool sessao_npu_pronta =
            exigir_npu_ && (sessao_npu_ != nullptr) && sessao_npu_->ativa() && tem_alguma_familia_npu;
        const bool usar_npu = sessao_npu_pronta && (n_tokens >= 1536u);
        const bool duas_ondas_npu = usar_npu && (n_tokens > 2048u);
        const uint32_t m0_npu = !usar_npu
            ? n_tokens
            : (!duas_ondas_npu ? n_tokens : ((n_tokens >= 2816u) ? 2048u : ((n_tokens / 2u) & ~127u)));
        const uint32_t m1_npu = duas_ondas_npu ? (n_tokens - m0_npu) : 0u;
        const bool usa_pipeline_npu = usar_npu && (m0_npu <= 2048u) && (m1_npu <= 2048u);
        // Na Strix Halo a 93 W, manter `gdp.wo` e `dsa.wo` na NPU XDNA 2 soma vazão paralela real sobre `ar.st_aux`
        // enquanto a GPU está 100% saturada por banda/potência no caminho crítico do MoE.
        const bool npu_saida_efetiva = npu_usar_saida_;

        // Ramo roteado do MoE até o agrupamento dos tokens em passadas paralelas por expert.
        const uint32_t total_pares_moe = n_tokens * uint32_t(TOPK);
        const uint32_t passas_max_bloco =
            std::min<uint32_t>(uint32_t(EXPERTS), total_pares_moe) +
            (total_pares_moe - 1u) / ArenaPrefillMistral5HIP::MOE_MT_PREFILL;
        const bool cachear_pesos_moe = (n_tokens > 512u);
        const uint32_t banco_ini = (guarda.tokens[0] > 0u) ? 0u : 1u;
        const uint32_t snap_ini = guardar ? guarda.tokens[banco_ini] - 1u : 0u;
        const uint32_t snap_outro = dois_estados ? guarda.tokens[1] - 1u : SNAP_NENHUM;

        for (int b = 0; b < CAMADAS_FISICAS; ++b) {
            const auto& desc = BLOCOS_FISICOS[b];
            const bool tem_moe = (desc.indice_moe >= 0);
            uint32_t passo_x = uint32_t(OCULTO);  // BF16 entre linhas de `x_norm` e `x_moe_norm`
            const bool usa_npu_bloco = usa_pipeline_npu && ((npu_mascara_camadas_ & (1ull << uint32_t(b))) != 0ull);

            if (desc.indice_gdp >= 0) {
                const auto& g = pesos_.gdp[desc.indice_gdp];
                constexpr uint64_t PASSO_S = EstadoVagaMistral5HIP::FLOATS_S_TOTAL, PASSO_CONV = EstadoVagaMistral5HIP::FLOATS_CONV_TOTAL;
                auto lancar_gdp_fatia_st = [&](hipStream_t fluxo_gdp, uint32_t off_t, uint32_t len_t, bool ao_lado) {
                    const bool in0 = guardar && guarda.tokens[0] > off_t && guarda.tokens[0] <= off_t + len_t;
                    const bool in1 = guardar && guarda.tokens[1] > off_t && guarda.tokens[1] <= off_t + len_t;
                    float* s_ptr = nullptr;
                    float* c_ptr = nullptr;
                    uint32_t s_ini_sub = 0u, s_qtd_sub = 0u, s_outro_sub = SNAP_NENHUM;
                    if (in0 && in1) {
                        s_ptr = guarda.gdp_s + uint64_t(desc.indice_gdp) * EstadoVagaMistral5HIP::FLOATS_S_POR_CAMADA;
                        c_ptr = guarda.gdp_conv + uint64_t(desc.indice_gdp) * EstadoVagaMistral5HIP::FLOATS_CONV_POR_CAMADA;
                        s_ini_sub = guarda.tokens[0] - 1u - off_t;
                        s_qtd_sub = 1u;
                        s_outro_sub = guarda.tokens[1] - 1u - off_t;
                    } else if (in0 || in1) {
                        const uint32_t b_alvo = in0 ? 0u : 1u;
                        s_ptr = guarda.gdp_s + b_alvo * PASSO_S + uint64_t(desc.indice_gdp) * EstadoVagaMistral5HIP::FLOATS_S_POR_CAMADA;
                        c_ptr = guarda.gdp_conv + b_alvo * PASSO_CONV + uint64_t(desc.indice_gdp) * EstadoVagaMistral5HIP::FLOATS_CONV_POR_CAMADA;
                        s_ini_sub = guarda.tokens[b_alvo] - 1u - off_t;
                        s_qtd_sub = 1u;
                    }
                    lancar_kernel(gdp_recorrencia_h3_m16, dim3(GDP_CABECAS_V), dim3(256u), fluxo_gdp, ao_lado,
                                  ar.buf_gdp_in + uint64_t(off_t) * g.w_in_proj.linhas, g.qkv_conv1d,
                                  vaga.gdp_conv_q[desc.indice_gdp], vaga.gdp_conv_q[desc.indice_gdp],
                                  ar.buf_gdp_bd + uint64_t(off_t) * g.w_beta_decay.linhas, g.a_log, g.dt_bias, g.o_norm,
                                  vaga.gdp_estado_s[desc.indice_gdp], vaga.gdp_estado_s[desc.indice_gdp],
                                  ar.buf_o_gdp + uint64_t(off_t) * GDP_DIM_SAIDA, len_t, 1.0f, NORM_EPS,
                                  s_ptr, PASSO_S, c_ptr, PASSO_CONV, s_ini_sub, s_qtd_sub, 0u, s_outro_sub);
                };
                if (usa_npu_bloco && (tem_moe || npu_usar_entrada_)) {
                    const uint32_t gi = uint32_t(desc.indice_gdp);
                    if (tem_moe) {
                        const uint32_t mi = uint32_t(desc.indice_moe);
                        const auto& bm = pesos_.moe[mi];
                        passo_x = ler_residual_fatia(st, 0u, m0_npu, m1_npu == 0u, PASSO_OCULTO,
                                                     bm.shortcut_read_logit, bm.shortcut_pre_norm, ar.x_moe_norm,
                                                     g.conexao.read_logit, g.attn_norm, ar.x_norm, false);
                        std::pair<npu_e3::TicketNPUM5, npu_e3::TicketNPUM5> tk_in0{};
                        std::pair<npu_e3::TicketNPUM5, npu_e3::TicketNPUM5> tk_in1{};
                        if (npu_usar_entrada_) {
                            tk_in0 = sessao_npu_->enfileirar_gdp_in_18432(
                                gi, ar.x_norm, passo_x, m0_npu, st, ar.d_erro_npu, false, m1_npu == 0u);
                        }
                        if (m1_npu > 0u) {
                            ler_residual_fatia(st, m0_npu, m1_npu, true, passo_x,
                                               bm.shortcut_read_logit, bm.shortcut_pre_norm, ar.x_moe_norm,
                                               g.conexao.read_logit, g.attn_norm, ar.x_norm, true);
                            if (npu_usar_entrada_) {
                                const uint16_t* x_w1 = ar.x_norm + uint64_t(m0_npu) * passo_x;
                                tk_in1 = sessao_npu_->enfileirar_gdp_in_18432(
                                    gi, x_w1, passo_x, m1_npu, st, ar.d_erro_npu, false, true);
                            }
                        }
                        lancar_densa_wmma(bm.gate, ar.x_moe_norm, nullptr, ar.buf_router_logits, n_tokens, 0u, 0u, st, passo_x, 0u, npu_usar_entrada_);
                        lancar_densa_wmma(g.w_beta_decay, ar.x_norm, ar.buf_gdp_bd, nullptr, n_tokens, 0u, 0u, st, passo_x, 0u, true);
                        lancar_densa_wmma(bm.down_proj, ar.x_moe_norm, ar.buf_latente_in, nullptr, n_tokens, 0u, 0u, st, passo_x, 0u, true);
                        if (!npu_usar_entrada_) {
                            lancar_densa_wmma(g.w_in_proj, ar.x_norm, ar.buf_gdp_in, nullptr, n_tokens, 0u, 0u, st, passo_x, 0u, true);
                        }

                        lancar_kernel(moe_roteador_sigmoid_bias_m16, dim3(n_tokens), dim3(32u), st, false,
                                      ar.buf_router_logits, bm.router_biases, ar.buf_expert_ids,
                                      ar.buf_expert_pesos, n_tokens, MOE_ESCALA_ROTEADO);
                        lancar_kernel(moe_latente_agrupar_m5, dim3(1u), dim3(256u), st, false,
                                      ar.buf_expert_ids, ar.buf_cnt_exp, ar.buf_off_exp, ar.buf_passa_exp,
                                      ar.buf_passa_p0, ar.buf_num_passas, ar.buf_pares_tok, ar.buf_pares_slot, n_tokens);

                        if (hipEventRecord(ar.ev_fork, st) != hipSuccess ||
                            hipStreamWaitEvent(ar.st_aux, ar.ev_fork, 0u) != hipSuccess) {
                            throw std::runtime_error("ExecutorMistral5HIP: GDP_MOE fork event failed");
                        }

                        if (cachear_pesos_moe) {
                            lancar_kernel(moe_latente_w1_wmma_m5<true>, dim3(MOE_INTERMEDIARIO / 128u, passas_max_bloco),
                                          dim3(256u), st, false, ar.buf_latente_in, bm.w1_dados, bm.w1_escalas, ar.buf_cnt_exp,
                                          ar.buf_off_exp, ar.buf_pares_tok, ar.buf_moe_h, ar.buf_passa_exp,
                                          ar.buf_passa_p0, ar.buf_num_passas, ar.buf_moe_usadas);
                        } else {
                            lancar_kernel(moe_latente_w1_wmma_m5<false>, dim3(MOE_INTERMEDIARIO / 128u, passas_max_bloco),
                                          dim3(256u), st, false, ar.buf_latente_in, bm.w1_dados, bm.w1_escalas, ar.buf_cnt_exp,
                                          ar.buf_off_exp, ar.buf_pares_tok, ar.buf_moe_h, ar.buf_passa_exp,
                                          ar.buf_passa_p0, ar.buf_num_passas, ar.buf_moe_usadas);
                        }
                        lancar_kernel(moe_latente_w2_prefill_m5, dim3(MOE_LATENTE / 256u, passas_max_bloco), dim3(MOE_W2_PREFILL_THREADS), st, false,
                                      ar.buf_moe_h, bm.w2_dados, bm.w2_escalas, ar.buf_cnt_exp, ar.buf_off_exp, ar.buf_pares_tok,
                                      ar.buf_pares_slot, ar.buf_moe_parcial_f32, ar.buf_passa_exp, ar.buf_passa_p0, ar.buf_num_passas,
                                      ar.buf_moe_usadas);
                        lancar_kernel(moe_latente_reduzir_norma_m5<1>, dim3(n_tokens), dim3(192u), st, false,
                                      ar.buf_moe_parcial_f32, ar.buf_expert_pesos, bm.routed_norm, ar.buf_latente_norm, n_tokens, NORM_EPS);
                        lancar_densa_wmma(bm.up_proj, ar.buf_latente_norm, ar.y_moe, nullptr, n_tokens, 0u, 0u, st, 0u, 0u, false);

                        if (npu_usar_entrada_) {
                            sessao_npu_->consumir_par<SaidaGemmM5::GRAVAR>(
                                tk_in0.first, ar.buf_gdp_in, g.w_in_proj.linhas, m0_npu,
                                tk_in0.second, ar.buf_gdp_in + 12288u, g.w_in_proj.linhas, m0_npu,
                                ar.st_aux, ar.d_erro_npu, false);
                        }
                        lancar_gdp_fatia_st(ar.st_aux, 0u, m0_npu, false);
                        pendente = {ar.y_bloco, g.conexao.write_logit, g.conexao.retention_logit};
                        npu_e3::TicketNPUM5 tk_wo0{};
                        npu_e3::TicketNPUM5 tk_wo1{};
                        if (npu_saida_efetiva) {
                            tk_wo0 = sessao_npu_->enfileirar_gdp_wo(
                                gi, ar.buf_o_gdp, GDP_DIM_SAIDA, m0_npu, ar.st_aux, ar.d_erro_npu, false, m1_npu == 0u);
                        } else {
                            lancar_densa_wmma(g.wo, ar.buf_o_gdp, ar.y_bloco, nullptr, m0_npu, 0u, 0u, ar.st_aux, 0u, 0u, false);
                        }

                        if (m1_npu > 0u) {
                            if (npu_usar_entrada_) {
                                uint16_t* gdp_in_w1 = ar.buf_gdp_in + uint64_t(m0_npu) * g.w_in_proj.linhas;
                                sessao_npu_->consumir_par<SaidaGemmM5::GRAVAR>(
                                    tk_in1.first, gdp_in_w1, g.w_in_proj.linhas, m1_npu,
                                    tk_in1.second, gdp_in_w1 + 12288u, g.w_in_proj.linhas, m1_npu,
                                    ar.st_aux, ar.d_erro_npu, npu_saida_efetiva);
                            }
                            lancar_gdp_fatia_st(ar.st_aux, m0_npu, m1_npu, false);
                            if (npu_saida_efetiva) {
                                tk_wo1 = sessao_npu_->enfileirar_gdp_wo(
                                    gi, ar.buf_o_gdp + uint64_t(m0_npu) * GDP_DIM_SAIDA, GDP_DIM_SAIDA, m1_npu,
                                    ar.st_aux, ar.d_erro_npu, false, true);
                            } else {
                                lancar_densa_wmma(g.wo, ar.buf_o_gdp + uint64_t(m0_npu) * GDP_DIM_SAIDA,
                                                  ar.y_bloco + uint64_t(m0_npu) * uint32_t(OCULTO), nullptr, m1_npu, 0u, 0u, ar.st_aux, 0u, 0u, false);
                            }
                        }

                        if (npu_saida_efetiva) {
                            if (m1_npu > 0u) {
                                sessao_npu_->consumir_par<SaidaGemmM5::GRAVAR>(
                                    tk_wo0, ar.y_bloco, uint32_t(OCULTO), m0_npu,
                                    tk_wo1, ar.y_bloco + uint64_t(m0_npu) * uint32_t(OCULTO), uint32_t(OCULTO), m1_npu,
                                    ar.st_aux, ar.d_erro_npu, true);
                            } else {
                                sessao_npu_->consumir<SaidaGemmM5::GRAVAR>(
                                    tk_wo0, ar.y_bloco, uint32_t(OCULTO), m0_npu, ar.st_aux, ar.d_erro_npu, true);
                            }
                        }

                        const uint32_t px_sh = ler_residual_fatia(ar.st_aux, 0u, m0_npu, m1_npu == 0u, PASSO_OCULTO,
                                                                  bm.conexao_ffn.read_logit, bm.ffn_norm, ar.x_norm,
                                                                  nullptr, nullptr, nullptr, false);
                        if (m1_npu > 0u) {
                            ler_residual_fatia(ar.st_aux, m0_npu, m1_npu, true, px_sh,
                                               bm.conexao_ffn.read_logit, bm.ffn_norm, ar.x_norm,
                                               nullptr, nullptr, nullptr, true);
                        }

                        npu_e3::TicketNPUM5 tk_sh_w2_0{};
                        npu_e3::TicketNPUM5 tk_sh_w2_1{};
                        const uint32_t passo_h = bm.shared_w1.linhas + FOLGA_LINHA_M5;
                        if (npu_usar_shared_) {
                            if (m1_npu > 0u) {
                                const auto par_sh = sessao_npu_->enfileirar_par_moe_shared_completo(
                                    mi, ar.x_norm, px_sh, m0_npu,
                                    ar.x_norm + uint64_t(m0_npu) * px_sh, px_sh, m1_npu,
                                    ar.st_aux, ar.d_erro_npu);
                                tk_sh_w2_0 = par_sh.first;
                                tk_sh_w2_1 = par_sh.second;
                            } else {
                                tk_sh_w2_0 = sessao_npu_->enfileirar_moe_shared_completo(
                                    mi, ar.x_norm, px_sh, m0_npu, ar.st_aux, ar.d_erro_npu);
                            }
                        } else {
                            lancar_densa_wmma(bm.shared_w1, ar.x_norm, ar.buf_ffn_inter, nullptr, n_tokens, 0u, 1u, ar.st_aux, px_sh, passo_h, false);
                        }
                        if (hipEventRecord(ar.ev_join, ar.st_aux) != hipSuccess ||
                            hipStreamWaitEvent(st, ar.ev_join, 0u) != hipSuccess) {
                            throw std::runtime_error("ExecutorMistral5HIP: GDP_MOE join event failed");
                        }
                        if (npu_usar_shared_) {
                            if (m1_npu > 0u) {
                                sessao_npu_->consumir_par<SaidaGemmM5::SOMAR>(
                                    tk_sh_w2_0, ar.y_moe, uint32_t(OCULTO), m0_npu,
                                    tk_sh_w2_1, ar.y_moe + uint64_t(m0_npu) * uint32_t(OCULTO), uint32_t(OCULTO), m1_npu,
                                    st, ar.d_erro_npu, false);
                            } else {
                                sessao_npu_->consumir<SaidaGemmM5::SOMAR>(
                                    tk_sh_w2_0, ar.y_moe, uint32_t(OCULTO), m0_npu, st, ar.d_erro_npu, false);
                            }
                        } else {
                            lancar_densa_wmma(bm.shared_w2, ar.buf_ffn_inter, ar.y_moe, nullptr, n_tokens, 1u, 0u, st, passo_h, 0u, false);
                        }
                        pendente = {ar.y_moe, bm.conexao_ffn.write_logit, bm.conexao_ffn.retention_logit};
                        continue;
                    } else {
                        passo_x = ler_residual_fatia(st, 0u, m0_npu, m1_npu == 0u, PASSO_OCULTO,
                                                     g.conexao.read_logit, g.attn_norm, ar.x_norm);
                        const uint32_t c_in0_puro = (npu_entrada_maxima_ || m1_npu == 0u) ? 9216u : 8192u;
                        const auto tk_in0 = sessao_npu_->enfileirar_gdp_puro_in(
                            gi, ar.x_norm, passo_x, m0_npu, st, ar.d_erro_npu, false, c_in0_puro, m1_npu == 0u);
                        std::pair<npu_e3::TicketNPUM5, npu_e3::TicketNPUM5> tk_in1{};
                        if (m1_npu > 0u) {
                            ler_residual_fatia(st, m0_npu, m1_npu, true, passo_x,
                                               g.conexao.read_logit, g.attn_norm, ar.x_norm, nullptr, nullptr, nullptr, true);
                            tk_in1 = sessao_npu_->enfileirar_gdp_puro_in(
                                gi, ar.x_norm + uint64_t(m0_npu) * passo_x, passo_x, m1_npu,
                                st, ar.d_erro_npu, false, 9216u, true);
                        }
                        const MatrizDensaGPU in_gpu_puro0 = fatia_linhas_m5(g.w_in_proj, c_in0_puro, g.w_in_proj.linhas - c_in0_puro);
                        lancar_densa_wmma(in_gpu_puro0, ar.x_norm, ar.buf_gdp_in + c_in0_puro, nullptr, m0_npu, 0u, 0u, st, passo_x, g.w_in_proj.linhas, true);
                        lancar_densa_wmma(g.w_beta_decay, ar.x_norm, ar.buf_gdp_bd, nullptr, m0_npu, 0u, 0u, st, passo_x, 0u, true);
                        sessao_npu_->consumir_par<SaidaGemmM5::GRAVAR>(
                            tk_in0.first, ar.buf_gdp_in, g.w_in_proj.linhas, m0_npu,
                            tk_in0.second, ar.buf_gdp_in + 6144u, g.w_in_proj.linhas, m0_npu,
                            st, ar.d_erro_npu, false);

                        lancar_gdp_fatia_st(st, 0u, m0_npu, false);
                        if (m1_npu > 0u) {
                            if (npu_saida_efetiva) {
                                if (hipEventRecord(ar.ev_fork, st) != hipSuccess ||
                                    hipStreamWaitEvent(ar.st_aux, ar.ev_fork, 0u) != hipSuccess) {
                                    throw std::runtime_error("ExecutorMistral5HIP: GDP_PURO fork event failed");
                                }
                                const auto tk_wo0 = sessao_npu_->enfileirar_gdp_wo(gi, ar.buf_o_gdp, GDP_DIM_SAIDA, m0_npu, ar.st_aux, ar.d_erro_npu, false);
                                sessao_npu_->consumir<SaidaGemmM5::GRAVAR>(tk_wo0, ar.y_bloco, uint32_t(OCULTO), m0_npu, ar.st_aux, ar.d_erro_npu, false);
                                if (hipEventRecord(ar.ev_join, ar.st_aux) != hipSuccess) {
                                    throw std::runtime_error("ExecutorMistral5HIP: GDP_PURO join record failed");
                                }
                            } else {
                                lancar_densa_wmma(g.wo, ar.buf_o_gdp, ar.y_bloco, nullptr, m0_npu, 0u, 0u, st, 0u, 0u, false);
                            }

                            const MatrizDensaGPU in_gpu_puro1 = fatia_linhas_m5(g.w_in_proj, 9216u, 9216u);
                            const uint16_t* x_w1 = ar.x_norm + uint64_t(m0_npu) * passo_x;
                            uint16_t* gdp_in_w1 = ar.buf_gdp_in + uint64_t(m0_npu) * g.w_in_proj.linhas;
                            lancar_densa_wmma(in_gpu_puro1, x_w1, gdp_in_w1 + 9216u, nullptr, m1_npu, 0u, 0u, st, passo_x, g.w_in_proj.linhas, true);
                            lancar_densa_wmma(g.w_beta_decay, x_w1, ar.buf_gdp_bd + uint64_t(m0_npu) * g.w_beta_decay.linhas,
                                              nullptr, m1_npu, 0u, 0u, st, passo_x, 0u, true);
                            sessao_npu_->consumir_par<SaidaGemmM5::GRAVAR>(
                                tk_in1.first, gdp_in_w1, g.w_in_proj.linhas, m1_npu,
                                tk_in1.second, gdp_in_w1 + 6144u, g.w_in_proj.linhas, m1_npu,
                                st, ar.d_erro_npu, false);
                            lancar_gdp_fatia_st(st, m0_npu, m1_npu, false);
                            lancar_densa_wmma(g.wo, ar.buf_o_gdp + uint64_t(m0_npu) * GDP_DIM_SAIDA,
                                              ar.y_bloco + uint64_t(m0_npu) * g.wo.linhas, nullptr, m1_npu, 0u, 0u, st, 0u, 0u, false);
                            if (npu_saida_efetiva && hipStreamWaitEvent(st, ar.ev_join, 0u) != hipSuccess) {
                                throw std::runtime_error("ExecutorMistral5HIP: GDP_PURO join wait failed");
                            }
                        } else {
                            lancar_densa_wmma(g.wo, ar.buf_o_gdp, ar.y_bloco, nullptr, m0_npu, 0u, 0u, st, 0u, 0u, false);
                        }
                        pendente = {ar.y_bloco, g.conexao.write_logit, g.conexao.retention_logit};
                        continue;
                    }
                }
                if (tem_moe) {
                    const auto& bm = pesos_.moe[desc.indice_moe];
                    float* snap_s = guardar
                        ? guarda.gdp_s + banco_ini * PASSO_S + uint64_t(desc.indice_gdp) * EstadoVagaMistral5HIP::FLOATS_S_POR_CAMADA : nullptr;
                    float* snap_conv = guardar
                        ? guarda.gdp_conv + banco_ini * PASSO_CONV + uint64_t(desc.indice_gdp) * EstadoVagaMistral5HIP::FLOATS_CONV_POR_CAMADA : nullptr;
                    passo_x = ler_residual(PASSO_OCULTO, bm.shortcut_read_logit, bm.shortcut_pre_norm, ar.x_moe_norm,
                                           g.conexao.read_logit, g.attn_norm, ar.x_norm);
                    // As 4 projeções de entrada (`gate`, `w_beta_decay`, `down_proj`, `w_in_proj`) leem `x_moe_norm`/`x_norm`
                    // e gravam em buffers disjuntos: lançadas ao lado (`hipExtAnyOrderLaunch`) sem dreno entre elas.
                    lancar_densa_wmma(bm.gate, ar.x_moe_norm, nullptr, ar.buf_router_logits, n_tokens, 0u, 0u, st, passo_x, 0u, false);
                    lancar_densa_wmma(g.w_beta_decay, ar.x_norm, ar.buf_gdp_bd, nullptr, n_tokens, 0u, 0u, st, passo_x, 0u, true);
                    lancar_densa_wmma(bm.down_proj, ar.x_moe_norm, ar.buf_latente_in, nullptr, n_tokens, 0u, 0u, st, passo_x, 0u, true);
                    lancar_densa_wmma(g.w_in_proj, ar.x_norm, ar.buf_gdp_in, nullptr, n_tokens, 0u, 0u, st, passo_x, 0u, true);

                    lancar_kernel(moe_roteador_sigmoid_bias_m16, dim3(n_tokens), dim3(32u), st, false,
                                  ar.buf_router_logits, bm.router_biases, ar.buf_expert_ids,
                                  ar.buf_expert_pesos, n_tokens, MOE_ESCALA_ROTEADO);
                    lancar_kernel(moe_latente_agrupar_m5, dim3(1u), dim3(256u), st, false,
                                  ar.buf_expert_ids, ar.buf_cnt_exp, ar.buf_off_exp, ar.buf_passa_exp,
                                  ar.buf_passa_p0, ar.buf_num_passas, ar.buf_pares_tok, ar.buf_pares_slot, n_tokens);

                    const ArgsGdpM5 args_gdp = {ar.buf_gdp_in, g.qkv_conv1d, vaga.gdp_conv_q[desc.indice_gdp],
                                                vaga.gdp_conv_q[desc.indice_gdp], ar.buf_gdp_bd, g.a_log, g.dt_bias, g.o_norm,
                                                vaga.gdp_estado_s[desc.indice_gdp], vaga.gdp_estado_s[desc.indice_gdp],
                                                ar.buf_o_gdp, n_tokens, NORM_EPS, snap_s, PASSO_S, snap_conv, PASSO_CONV,
                                                snap_ini, 1u, 0u, snap_outro};
                    auto lancar_gdp_w1 = [&]<bool CACHEAR_W, bool GUARDA>() {
                        lancar_kernel(gdp_com_moe_w1_m5<CACHEAR_W, GUARDA>,
                                      dim3(uint32_t(GDP_CABECAS_V) + (MOE_INTERMEDIARIO / 128u) * passas_max_bloco), dim3(256u), st, false,
                                      args_gdp, ar.buf_latente_in, bm.w1_dados, bm.w1_escalas, ar.buf_cnt_exp,
                                      ar.buf_off_exp, ar.buf_pares_tok, ar.buf_moe_h,
                                      ar.buf_passa_exp, ar.buf_passa_p0, ar.buf_num_passas, ar.buf_moe_usadas);
                    };
                    if (guardar) {
                        if (cachear_pesos_moe) lancar_gdp_w1.template operator()<true, true>();
                        else lancar_gdp_w1.template operator()<false, true>();
                    } else {
                        if (cachear_pesos_moe) lancar_gdp_w1.template operator()<true, false>();
                        else lancar_gdp_w1.template operator()<false, false>();
                    }
                    // `g.wo` (`buf_o_gdp -> y_bloco`) e `moe_latente_w2_prefill_m5` (`buf_moe_h -> buf_moe_parcial_f32`) são disjuntos.
                    lancar_densa_wmma(g.wo, ar.buf_o_gdp, ar.y_bloco, nullptr, n_tokens, 0u, 0u, st, 0u, 0u, false);
                    lancar_kernel(moe_latente_w2_prefill_m5, dim3(MOE_LATENTE / 256u, passas_max_bloco), dim3(MOE_W2_PREFILL_THREADS), st, true,
                                  ar.buf_moe_h, bm.w2_dados, bm.w2_escalas, ar.buf_cnt_exp, ar.buf_off_exp, ar.buf_pares_tok,
                                  ar.buf_pares_slot, ar.buf_moe_parcial_f32, ar.buf_passa_exp, ar.buf_passa_p0, ar.buf_num_passas,
                                  ar.buf_moe_usadas);
                } else {
                    passo_x = ler_residual(PASSO_OCULTO, g.conexao.read_logit, g.attn_norm, ar.x_norm);
                    auto lancar_gdp_fatia = [&](uint32_t off_t, uint32_t len_t, bool ao_lado) {
                        const bool in0 = guardar && guarda.tokens[0] > off_t && guarda.tokens[0] <= off_t + len_t;
                        const bool in1 = guardar && guarda.tokens[1] > off_t && guarda.tokens[1] <= off_t + len_t;
                        float* s_ptr = nullptr;
                        float* c_ptr = nullptr;
                        uint32_t s_ini_sub = 0u, s_qtd_sub = 0u, s_outro_sub = SNAP_NENHUM;
                        if (in0 && in1) {
                            s_ptr = guarda.gdp_s + uint64_t(desc.indice_gdp) * EstadoVagaMistral5HIP::FLOATS_S_POR_CAMADA;
                            c_ptr = guarda.gdp_conv + uint64_t(desc.indice_gdp) * EstadoVagaMistral5HIP::FLOATS_CONV_POR_CAMADA;
                            s_ini_sub = guarda.tokens[0] - 1u - off_t;
                            s_qtd_sub = 1u;
                            s_outro_sub = guarda.tokens[1] - 1u - off_t;
                        } else if (in0 || in1) {
                            const uint32_t b_alvo = in0 ? 0u : 1u;
                            s_ptr = guarda.gdp_s + b_alvo * PASSO_S + uint64_t(desc.indice_gdp) * EstadoVagaMistral5HIP::FLOATS_S_POR_CAMADA;
                            c_ptr = guarda.gdp_conv + b_alvo * PASSO_CONV + uint64_t(desc.indice_gdp) * EstadoVagaMistral5HIP::FLOATS_CONV_POR_CAMADA;
                            s_ini_sub = guarda.tokens[b_alvo] - 1u - off_t;
                            s_qtd_sub = 1u;
                        }
                        lancar_kernel(gdp_recorrencia_h3_m16, dim3(GDP_CABECAS_V), dim3(256u), st, ao_lado,
                                      ar.buf_gdp_in + uint64_t(off_t) * g.w_in_proj.linhas, g.qkv_conv1d,
                                      vaga.gdp_conv_q[desc.indice_gdp], vaga.gdp_conv_q[desc.indice_gdp],
                                      ar.buf_gdp_bd + uint64_t(off_t) * g.w_beta_decay.linhas, g.a_log, g.dt_bias, g.o_norm,
                                      vaga.gdp_estado_s[desc.indice_gdp], vaga.gdp_estado_s[desc.indice_gdp],
                                      ar.buf_o_gdp + uint64_t(off_t) * GDP_DIM_SAIDA, len_t, 1.0f, NORM_EPS,
                                      s_ptr, PASSO_S, c_ptr, PASSO_CONV, s_ini_sub, s_qtd_sub, 0u, s_outro_sub);
                    };
                    // `gdp_recorrencia_h3_m16` ocupa apenas 24 dos 40 CUs: dividir blocos >= 512 em duas metades alinhadas a
                    // `GEMM_MT = 128` sobrepõe a recorrência da 1ª metade com `w_in_proj` da 2ª e a da 2ª com `wo` da 1ª (`δ = 0`).
                    const uint32_t m0 = (n_tokens >= 512u) ? ((n_tokens / 2u) & ~127u) : 0u;
                    if (m0 >= 256u && n_tokens - m0 >= 256u) {
                        const uint32_t m1 = n_tokens - m0;
                        lancar_densa_wmma(g.w_in_proj, ar.x_norm, ar.buf_gdp_in, nullptr, m0, 0u, 0u, st, passo_x, 0u, false);
                        lancar_densa_wmma(g.w_beta_decay, ar.x_norm, ar.buf_gdp_bd, nullptr, m0, 0u, 0u, st, passo_x, 0u, true);

                        lancar_gdp_fatia(0u, m0, false);
                        lancar_densa_wmma(g.w_in_proj, ar.x_norm + uint64_t(m0) * passo_x,
                                          ar.buf_gdp_in + uint64_t(m0) * g.w_in_proj.linhas, nullptr, m1, 0u, 0u, st, passo_x, 0u, true);
                        lancar_densa_wmma(g.w_beta_decay, ar.x_norm + uint64_t(m0) * passo_x,
                                          ar.buf_gdp_bd + uint64_t(m0) * g.w_beta_decay.linhas, nullptr, m1, 0u, 0u, st, passo_x, 0u, true);

                        lancar_gdp_fatia(m0, m1, false);
                        lancar_densa_wmma(g.wo, ar.buf_o_gdp, ar.y_bloco, nullptr, m0, 0u, 0u, st, 0u, 0u, true);

                        lancar_densa_wmma(g.wo, ar.buf_o_gdp + uint64_t(m0) * GDP_DIM_SAIDA,
                                          ar.y_bloco + uint64_t(m0) * g.wo.linhas, nullptr, m1, 0u, 0u, st, 0u, 0u, false);
                    } else {
                        lancar_densa_wmma(g.w_in_proj, ar.x_norm, ar.buf_gdp_in, nullptr, n_tokens, 0u, 0u, st, passo_x, 0u, false);
                        lancar_densa_wmma(g.w_beta_decay, ar.x_norm, ar.buf_gdp_bd, nullptr, n_tokens, 0u, 0u, st, passo_x, 0u, true);
                        lancar_gdp_fatia(0u, n_tokens, false);
                        lancar_densa_wmma(g.wo, ar.buf_o_gdp, ar.y_bloco, nullptr, n_tokens, 0u, 0u, st, 0u, 0u, false);
                    }
                }
                pendente = {ar.y_bloco, g.conexao.write_logit, g.conexao.retention_logit};
            } else if (desc.indice_dsa >= 0) {
                const auto& d = pesos_.dsa[desc.indice_dsa];
                const int di = desc.indice_dsa;
                const auto& bm = pesos_.moe[desc.indice_moe];  // todo bloco DSA tem MoE
                if (usa_npu_bloco) {
                    const uint32_t mi = uint32_t(desc.indice_moe);
                    const uint32_t c_wq_npu = npu_usar_entrada_ ? 4096u : 0u;
                    passo_x = ler_residual_fatia(st, 0u, m0_npu, m1_npu == 0u, PASSO_OCULTO,
                                                 bm.shortcut_read_logit, bm.shortcut_pre_norm, ar.x_moe_norm,
                                                 d.conexao.read_logit, d.attn_norm, ar.x_norm, false);
                    npu_e3::TicketNPUM5 tk_wq0{};
                    npu_e3::TicketNPUM5 tk_wq1{};
                    if (npu_usar_entrada_) {
                        tk_wq0 = sessao_npu_->enfileirar_dsa_wq(
                            uint32_t(di), c_wq_npu, ar.x_norm, passo_x, m0_npu, st, ar.d_erro_npu, false, m1_npu == 0u);
                    }
                    if (m1_npu > 0u) {
                        ler_residual_fatia(st, m0_npu, m1_npu, true, passo_x,
                                           bm.shortcut_read_logit, bm.shortcut_pre_norm, ar.x_moe_norm,
                                           d.conexao.read_logit, d.attn_norm, ar.x_norm, true);
                        if (npu_usar_entrada_) {
                            tk_wq1 = sessao_npu_->enfileirar_dsa_wq(
                                uint32_t(di), c_wq_npu, ar.x_norm + uint64_t(m0_npu) * passo_x, passo_x, m1_npu,
                                st, ar.d_erro_npu, false, true);
                        }
                    }
                    const bool precisa_esparsa = (vaga.posicao_atual + n_tokens > uint32_t(DSA_TOPK));
                    if (precisa_esparsa) {
                        lancar_kernel(mistral5_layernorm_vetor_m16, dim3(n_tokens), dim3(256u), st, npu_usar_entrada_,
                                      ar.x_norm, d.idx_q_input_norm_w, d.idx_q_input_norm_b, ar.x_idx_q_norm,
                                      n_tokens, uint32_t(OCULTO), DSA_IDX_NORM_EPS, passo_x);
                    }
                    lancar_densa_wmma(bm.gate, ar.x_moe_norm, nullptr, ar.buf_router_logits, n_tokens, 0u, 0u, st, passo_x, 0u,
                                      precisa_esparsa || npu_usar_entrada_);
                    lancar_densa_wmma(bm.down_proj, ar.x_moe_norm, ar.buf_latente_in, nullptr, n_tokens, 0u, 0u, st, passo_x, 0u, true);
                    lancar_densa_wmma(d.wk, ar.x_norm, ar.buf_k, nullptr, n_tokens, 0u, 0u, st, passo_x, 0u, true);
                    lancar_densa_wmma(d.wv, ar.x_norm, ar.buf_v, nullptr, n_tokens, 0u, 0u, st, passo_x, 0u, true);
                    lancar_densa_wmma(d.idx_wk, ar.x_norm, ar.buf_idx_k, nullptr, n_tokens, 0u, 0u, st, passo_x, 0u, true);
                    if (precisa_esparsa) {
                        lancar_densa_wmma(d.idx_weights_proj, ar.x_norm, ar.buf_idx_w, nullptr, n_tokens, 0u, 0u, st, passo_x, 0u, true);
                    }
                    if (c_wq_npu == 0u) {
                        lancar_densa_wmma(d.wq, ar.x_norm, ar.buf_q, nullptr, n_tokens, 0u, 0u, st, passo_x, 0u, true);
                    } else if (c_wq_npu < 4096u) {
                        const MatrizDensaGPU wq_cauda = fatia_linhas_m5(d.wq, c_wq_npu, 4096u - c_wq_npu);
                        lancar_densa_wmma(wq_cauda, ar.x_norm, ar.buf_q + c_wq_npu, nullptr, n_tokens, 0u, 0u, st, passo_x, d.wq.linhas, true);
                    }

                    if (precisa_esparsa) {
                        lancar_densa_wmma(d.idx_wq_b, ar.x_idx_q_norm, ar.buf_idx_q, nullptr, n_tokens, 0u, 0u, st, 0u, 0u, false);
                    }
                    lancar_kernel(dsa_preparar_fp8_m16, dim3(n_tokens), dim3(256u), st, precisa_esparsa,
                                  ar.buf_k, ar.buf_v, ar.buf_idx_k, d.idx_k_norm_w, d.idx_k_norm_b,
                                  vaga.tabela_paginas, vaga.dsa_k_fp8[di], vaga.dsa_k_esc[di],
                                  vaga.dsa_v_fp8[di], vaga.dsa_v_esc[di], vaga.dsa_idx_k_fp8[di],
                                  vaga.dsa_idx_k_esc[di], vaga.posicao_atual, n_tokens);
                    lancar_kernel(moe_roteador_sigmoid_bias_m16, dim3(n_tokens), dim3(32u), st, true,
                                  ar.buf_router_logits, bm.router_biases, ar.buf_expert_ids,
                                  ar.buf_expert_pesos, n_tokens, MOE_ESCALA_ROTEADO);
                    lancar_kernel(moe_latente_agrupar_m5, dim3(1u), dim3(256u), st, false,
                                  ar.buf_expert_ids, ar.buf_cnt_exp, ar.buf_off_exp, ar.buf_passa_exp,
                                  ar.buf_passa_p0, ar.buf_num_passas, ar.buf_pares_tok, ar.buf_pares_slot, n_tokens);
                    if (npu_usar_entrada_) {
                        sessao_npu_->consumir<SaidaGemmM5::GRAVAR>(tk_wq0, ar.buf_q, d.wq.linhas, m0_npu, st, ar.d_erro_npu, true);
                        if (m1_npu > 0u) {
                            sessao_npu_->consumir<SaidaGemmM5::GRAVAR>(tk_wq1, ar.buf_q + uint64_t(m0_npu) * d.wq.linhas,
                                                                       d.wq.linhas, m1_npu, st, ar.d_erro_npu, false);
                        }
                    }
                    const uint32_t densos = (vaga.posicao_atual < uint32_t(DSA_TOPK))
                                                ? std::min<uint32_t>(n_tokens, uint32_t(DSA_TOPK) - vaga.posicao_atual) : 0u;
                    if (densos > 0u) {
                        lancar_kernel(dsa_atender_mqa16_fp8_wmma_prefill_m5<true>, dim3(densos), dim3(64u), st, !npu_usar_entrada_,
                                      ar.buf_q, vaga.tabela_paginas, static_cast<const int32_t*>(nullptr),
                                      vaga.dsa_k_fp8[di], vaga.dsa_k_esc[di],
                                      vaga.dsa_v_fp8[di], vaga.dsa_v_esc[di], ar.buf_ffn_inter,
                                      vaga.posicao_atual, densos);
                    }
                    if (densos < n_tokens) {
                        lancar_dsa_esparsa_lote<true>(vaga, di, ar.buf_q + uint64_t(densos) * DSA_DIM_Q,
                                                      ar.buf_idx_q + uint64_t(densos) * DSA_IDX_DIM_Q,
                                                      ar.buf_idx_w + uint64_t(densos) * DSA_IDX_CABECAS,
                                                      ar.buf_ffn_inter + uint64_t(densos) * DSA_DIM_Q,
                                                      vaga.posicao_atual + densos, n_tokens - densos, st);
                    }

                    if (hipEventRecord(ar.ev_fork, st) != hipSuccess ||
                        hipStreamWaitEvent(ar.st_aux, ar.ev_fork, 0u) != hipSuccess) {
                        throw std::runtime_error("ExecutorMistral5HIP: DSA_MOE fork event failed");
                    }

                    if (cachear_pesos_moe) {
                        lancar_kernel(moe_latente_w1_wmma_m5<true>, dim3(MOE_INTERMEDIARIO / 128u, passas_max_bloco),
                                      dim3(256u), st, false, ar.buf_latente_in, bm.w1_dados, bm.w1_escalas, ar.buf_cnt_exp,
                                      ar.buf_off_exp, ar.buf_pares_tok, ar.buf_moe_h, ar.buf_passa_exp,
                                      ar.buf_passa_p0, ar.buf_num_passas, ar.buf_moe_usadas);
                    } else {
                        lancar_kernel(moe_latente_w1_wmma_m5<false>, dim3(MOE_INTERMEDIARIO / 128u, passas_max_bloco),
                                      dim3(256u), st, false, ar.buf_latente_in, bm.w1_dados, bm.w1_escalas, ar.buf_cnt_exp,
                                      ar.buf_off_exp, ar.buf_pares_tok, ar.buf_moe_h, ar.buf_passa_exp,
                                      ar.buf_passa_p0, ar.buf_num_passas, ar.buf_moe_usadas);
                    }
                    lancar_kernel(moe_latente_w2_prefill_m5, dim3(MOE_LATENTE / 256u, passas_max_bloco), dim3(MOE_W2_PREFILL_THREADS), st, false,
                                  ar.buf_moe_h, bm.w2_dados, bm.w2_escalas, ar.buf_cnt_exp, ar.buf_off_exp, ar.buf_pares_tok,
                                  ar.buf_pares_slot, ar.buf_moe_parcial_f32, ar.buf_passa_exp, ar.buf_passa_p0, ar.buf_num_passas,
                                  ar.buf_moe_usadas);
                    lancar_kernel(moe_latente_reduzir_norma_m5<1>, dim3(n_tokens), dim3(192u), st, false,
                                  ar.buf_moe_parcial_f32, ar.buf_expert_pesos, bm.routed_norm, ar.buf_latente_norm, n_tokens, NORM_EPS);
                    lancar_densa_wmma(bm.up_proj, ar.buf_latente_norm, ar.y_moe, nullptr, n_tokens, 0u, 0u, st, 0u, 0u, false);

                    pendente = {ar.y_bloco, d.conexao.write_logit, d.conexao.retention_logit};
                    npu_e3::TicketNPUM5 tk_dwo0{};
                    npu_e3::TicketNPUM5 tk_dwo1{};
                    if (npu_saida_efetiva) {
                        tk_dwo0 = sessao_npu_->enfileirar_dsa_wo(
                            uint32_t(di), ar.buf_ffn_inter, DSA_DIM_Q, m0_npu, ar.st_aux, ar.d_erro_npu, false, m1_npu == 0u);
                        if (m1_npu > 0u) {
                            tk_dwo1 = sessao_npu_->enfileirar_dsa_wo(
                                uint32_t(di), ar.buf_ffn_inter + uint64_t(m0_npu) * DSA_DIM_Q, DSA_DIM_Q, m1_npu,
                                ar.st_aux, ar.d_erro_npu, true, true);
                            sessao_npu_->consumir_par<SaidaGemmM5::GRAVAR>(
                                tk_dwo0, ar.y_bloco, uint32_t(OCULTO), m0_npu,
                                tk_dwo1, ar.y_bloco + uint64_t(m0_npu) * uint32_t(OCULTO), uint32_t(OCULTO), m1_npu,
                                ar.st_aux, ar.d_erro_npu, false);
                        } else {
                            sessao_npu_->consumir<SaidaGemmM5::GRAVAR>(
                                tk_dwo0, ar.y_bloco, uint32_t(OCULTO), m0_npu, ar.st_aux, ar.d_erro_npu, false);
                        }
                    } else {
                        lancar_densa_wmma(d.wo, ar.buf_ffn_inter, ar.y_bloco, nullptr, n_tokens, 0u, 0u, ar.st_aux, 0u, 0u, false);
                    }

                    const uint32_t px_sh = ler_residual_fatia(ar.st_aux, 0u, m0_npu, m1_npu == 0u, PASSO_OCULTO,
                                                              bm.conexao_ffn.read_logit, bm.ffn_norm, ar.x_norm);
                    if (m1_npu > 0u) {
                        ler_residual_fatia(ar.st_aux, m0_npu, m1_npu, true, px_sh,
                                           bm.conexao_ffn.read_logit, bm.ffn_norm, ar.x_norm, nullptr, nullptr, nullptr, true);
                    }

                    npu_e3::TicketNPUM5 tk_sh_w2_0{};
                    npu_e3::TicketNPUM5 tk_sh_w2_1{};
                    const uint32_t passo_h = bm.shared_w1.linhas + FOLGA_LINHA_M5;
                    if (npu_usar_shared_) {
                        if (m1_npu > 0u) {
                            const auto par_sh = sessao_npu_->enfileirar_par_moe_shared_completo(
                                mi, ar.x_norm, px_sh, m0_npu,
                                ar.x_norm + uint64_t(m0_npu) * px_sh, px_sh, m1_npu,
                                ar.st_aux, ar.d_erro_npu);
                            tk_sh_w2_0 = par_sh.first;
                            tk_sh_w2_1 = par_sh.second;
                        } else {
                            tk_sh_w2_0 = sessao_npu_->enfileirar_moe_shared_completo(
                                mi, ar.x_norm, px_sh, m0_npu, ar.st_aux, ar.d_erro_npu);
                        }
                    } else {
                        lancar_densa_wmma(bm.shared_w1, ar.x_norm, ar.buf_ffn_inter, nullptr, n_tokens, 0u, 1u, ar.st_aux, px_sh, passo_h, false);
                    }
                    if (hipEventRecord(ar.ev_join, ar.st_aux) != hipSuccess ||
                        hipStreamWaitEvent(st, ar.ev_join, 0u) != hipSuccess) {
                        throw std::runtime_error("ExecutorMistral5HIP: DSA_MOE join event failed");
                    }
                    if (npu_usar_shared_) {
                        if (m1_npu > 0u) {
                            sessao_npu_->consumir_par<SaidaGemmM5::SOMAR>(
                                tk_sh_w2_0, ar.y_moe, uint32_t(OCULTO), m0_npu,
                                tk_sh_w2_1, ar.y_moe + uint64_t(m0_npu) * uint32_t(OCULTO), uint32_t(OCULTO), m1_npu,
                                st, ar.d_erro_npu, false);
                        } else {
                            sessao_npu_->consumir<SaidaGemmM5::SOMAR>(
                                tk_sh_w2_0, ar.y_moe, uint32_t(OCULTO), m0_npu, st, ar.d_erro_npu, false);
                        }
                    } else {
                        lancar_densa_wmma(bm.shared_w2, ar.buf_ffn_inter, ar.y_moe, nullptr, n_tokens, 1u, 0u, st, passo_h, 0u, false);
                    }
                    pendente = {ar.y_moe, bm.conexao_ffn.write_logit, bm.conexao_ffn.retention_logit};
                    continue;
                }
                passo_x = ler_residual(PASSO_OCULTO, bm.shortcut_read_logit, bm.shortcut_pre_norm, ar.x_moe_norm,
                                       d.conexao.read_logit, d.attn_norm, ar.x_norm);
                const bool precisa_esparsa = (vaga.posicao_atual + n_tokens > uint32_t(DSA_TOPK));
                if (precisa_esparsa) {
                    lancar_kernel(mistral5_layernorm_vetor_m16, dim3(n_tokens), dim3(256u), st, false,
                                  ar.x_norm, d.idx_q_input_norm_w, d.idx_q_input_norm_b, ar.x_idx_q_norm,
                                  n_tokens, uint32_t(OCULTO), DSA_IDX_NORM_EPS, passo_x);
                }
                lancar_densa_wmma(bm.gate, ar.x_moe_norm, nullptr, ar.buf_router_logits, n_tokens, 0u, 0u, st, passo_x, 0u, precisa_esparsa);
                lancar_densa_wmma(bm.down_proj, ar.x_moe_norm, ar.buf_latente_in, nullptr, n_tokens, 0u, 0u, st, passo_x, 0u, true);
                lancar_densa_wmma(d.wk, ar.x_norm, ar.buf_k, nullptr, n_tokens, 0u, 0u, st, passo_x, 0u, true);
                lancar_densa_wmma(d.wv, ar.x_norm, ar.buf_v, nullptr, n_tokens, 0u, 0u, st, passo_x, 0u, true);
                lancar_densa_wmma(d.idx_wk, ar.x_norm, ar.buf_idx_k, nullptr, n_tokens, 0u, 0u, st, passo_x, 0u, true);
                if (precisa_esparsa) {
                    lancar_densa_wmma(d.idx_weights_proj, ar.x_norm, ar.buf_idx_w, nullptr, n_tokens, 0u, 0u, st, passo_x, 0u, true);
                }
                lancar_densa_wmma(d.wq, ar.x_norm, ar.buf_q, nullptr, n_tokens, 0u, 0u, st, passo_x, 0u, true);

                if (precisa_esparsa) {
                    lancar_densa_wmma(d.idx_wq_b, ar.x_idx_q_norm, ar.buf_idx_q, nullptr, n_tokens, 0u, 0u, st, 0u, 0u, false);
                }
                lancar_kernel(dsa_preparar_fp8_m16, dim3(n_tokens), dim3(256u), st, precisa_esparsa,
                              ar.buf_k, ar.buf_v, ar.buf_idx_k, d.idx_k_norm_w, d.idx_k_norm_b,
                              vaga.tabela_paginas, vaga.dsa_k_fp8[di], vaga.dsa_k_esc[di],
                              vaga.dsa_v_fp8[di], vaga.dsa_v_esc[di], vaga.dsa_idx_k_fp8[di],
                              vaga.dsa_idx_k_esc[di], vaga.posicao_atual, n_tokens);
                lancar_kernel(moe_roteador_sigmoid_bias_m16, dim3(n_tokens), dim3(32u), st, true,
                              ar.buf_router_logits, bm.router_biases, ar.buf_expert_ids,
                              ar.buf_expert_pesos, n_tokens, MOE_ESCALA_ROTEADO);

                lancar_kernel(moe_latente_agrupar_m5, dim3(1u), dim3(256u), st, false,
                              ar.buf_expert_ids, ar.buf_cnt_exp, ar.buf_off_exp, ar.buf_passa_exp,
                              ar.buf_passa_p0, ar.buf_num_passas, ar.buf_pares_tok, ar.buf_pares_slot, n_tokens);
                const uint32_t densos = (vaga.posicao_atual < uint32_t(DSA_TOPK))
                                            ? std::min<uint32_t>(n_tokens, uint32_t(DSA_TOPK) - vaga.posicao_atual) : 0u;
                if (densos > 0u) {
                    lancar_kernel(dsa_atender_mqa16_fp8_wmma_prefill_m5<true>, dim3(densos), dim3(64u), st, true,
                                  ar.buf_q, vaga.tabela_paginas, static_cast<const int32_t*>(nullptr),
                                  vaga.dsa_k_fp8[di], vaga.dsa_k_esc[di],
                                  vaga.dsa_v_fp8[di], vaga.dsa_v_esc[di], ar.buf_ffn_inter,
                                  vaga.posicao_atual, densos);
                }
                if (densos < n_tokens) {
                    lancar_dsa_esparsa_lote<true>(vaga, di, ar.buf_q + uint64_t(densos) * DSA_DIM_Q,
                                                  ar.buf_idx_q + uint64_t(densos) * DSA_IDX_DIM_Q,
                                                  ar.buf_idx_w + uint64_t(densos) * DSA_IDX_CABECAS,
                                                  ar.buf_ffn_inter + uint64_t(densos) * DSA_DIM_Q,
                                                  vaga.posicao_atual + densos, n_tokens - densos, st);
                }

                // A atenção DSA liberou `buf_moe_h`/`buf_moe_parcial_f32`: `d.wo` e `moe_latente_w1_wmma_m5` saem ao lado.
                lancar_densa_wmma(d.wo, ar.buf_ffn_inter, ar.y_bloco, nullptr, n_tokens, 0u, 0u, st, 0u, 0u, false);
                if (cachear_pesos_moe) {
                    lancar_kernel(moe_latente_w1_wmma_m5<true>, dim3(MOE_INTERMEDIARIO / 128u, passas_max_bloco),
                                  dim3(256u), st, true, ar.buf_latente_in, bm.w1_dados, bm.w1_escalas, ar.buf_cnt_exp,
                                  ar.buf_off_exp, ar.buf_pares_tok, ar.buf_moe_h, ar.buf_passa_exp,
                                  ar.buf_passa_p0, ar.buf_num_passas, ar.buf_moe_usadas);
                } else {
                    lancar_kernel(moe_latente_w1_wmma_m5<false>, dim3(MOE_INTERMEDIARIO / 128u, passas_max_bloco),
                                  dim3(256u), st, true, ar.buf_latente_in, bm.w1_dados, bm.w1_escalas, ar.buf_cnt_exp,
                                  ar.buf_off_exp, ar.buf_pares_tok, ar.buf_moe_h, ar.buf_passa_exp,
                                  ar.buf_passa_p0, ar.buf_num_passas, ar.buf_moe_usadas);
                }
                pendente = {ar.y_bloco, d.conexao.write_logit, d.conexao.retention_logit};
            } else if (desc.indice_densa >= 0) {
                const auto& f = pesos_.densa[desc.indice_densa];
                const uint32_t passo_h = f.w1.linhas + FOLGA_LINHA_M5;
                if (usa_npu_bloco && npu_usar_entrada_) {
                    const uint32_t fi = uint32_t(desc.indice_densa);
                    passo_x = ler_residual_fatia(st, 0u, m0_npu, m1_npu == 0u, PASSO_OCULTO, f.conexao.read_logit, f.ffn_norm, ar.x_norm);
                    const auto tk_d0 = sessao_npu_->enfileirar_densa_w1_metade(
                        fi, ar.x_norm, passo_x, m0_npu, st, ar.d_erro_npu, false, m1_npu == 0u);
                    npu_e3::TicketNPUM5 tk_d1{};
                    if (m1_npu > 0u) {
                        ler_residual_fatia(st, m0_npu, m1_npu, true, passo_x, f.conexao.read_logit, f.ffn_norm, ar.x_norm,
                                           nullptr, nullptr, nullptr, true);
                        tk_d1 = sessao_npu_->enfileirar_densa_w1_metade(
                            fi, ar.x_norm + uint64_t(m0_npu) * passo_x, passo_x, m1_npu, st, ar.d_erro_npu, false, true);
                    }
                    const MatrizDensaGPU w1_gpu_cauda = fatia_linhas_m5(f.w1, 6144u, 6144u);
                    lancar_densa_wmma(w1_gpu_cauda, ar.x_norm, ar.buf_ffn_inter + 6144u, nullptr, n_tokens, 0u, 1u, st, passo_x, passo_h, true);
                    if (m1_npu > 0u) {
                        sessao_npu_->consumir_par<SaidaGemmM5::SQRELU>(
                            tk_d0, ar.buf_ffn_inter, passo_h, m0_npu,
                            tk_d1, ar.buf_ffn_inter + uint64_t(m0_npu) * passo_h, passo_h, m1_npu,
                            st, ar.d_erro_npu, true);
                    } else {
                        sessao_npu_->consumir<SaidaGemmM5::SQRELU>(tk_d0, ar.buf_ffn_inter, passo_h, m0_npu, st, ar.d_erro_npu, true);
                    }
                    if (npu_saida_efetiva) {
                        const auto tk_w2_0 = sessao_npu_->enfileirar_densa_w2_1024(
                            fi, ar.buf_ffn_inter, passo_h, m0_npu, st, ar.d_erro_npu, false, m1_npu == 0u);
                        npu_e3::TicketNPUM5 tk_w2_1{};
                        if (m1_npu > 0u) {
                            tk_w2_1 = sessao_npu_->enfileirar_densa_w2_1024(
                                fi, ar.buf_ffn_inter + uint64_t(m0_npu) * passo_h, passo_h, m1_npu,
                                st, ar.d_erro_npu, true, true);
                        }
                        const MatrizDensaGPU w2_gpu_cauda = fatia_linhas_m5(f.w2, 1024u, 2048u);
                        lancar_densa_wmma(w2_gpu_cauda, ar.buf_ffn_inter, ar.y_bloco + 1024u, nullptr,
                                          n_tokens, 0u, 0u, st, passo_h, uint32_t(OCULTO), true);
                        if (m1_npu > 0u) {
                            sessao_npu_->consumir_par<SaidaGemmM5::GRAVAR>(
                                tk_w2_0, ar.y_bloco, uint32_t(OCULTO), m0_npu,
                                tk_w2_1, ar.y_bloco + uint64_t(m0_npu) * uint32_t(OCULTO), uint32_t(OCULTO), m1_npu,
                                st, ar.d_erro_npu, true);
                        } else {
                            sessao_npu_->consumir<SaidaGemmM5::GRAVAR>(
                                tk_w2_0, ar.y_bloco, uint32_t(OCULTO), m0_npu, st, ar.d_erro_npu, true);
                        }
                    } else {
                        lancar_densa_wmma(f.w2, ar.buf_ffn_inter, ar.y_bloco, nullptr, n_tokens, 0u, 0u, st, passo_h);
                    }
                    pendente = {ar.y_bloco, f.conexao.write_logit, f.conexao.retention_logit};
                    continue;
                }
                passo_x = ler_residual(PASSO_OCULTO, f.conexao.read_logit, f.ffn_norm, ar.x_norm);
                lancar_densa_wmma(f.w1, ar.x_norm, ar.buf_ffn_inter, nullptr, n_tokens, 0u, 1u, st, passo_x, passo_h);
                lancar_densa_wmma(f.w2, ar.buf_ffn_inter, ar.y_bloco, nullptr, n_tokens, 0u, 0u, st, passo_h);
                pendente = {ar.y_bloco, f.conexao.write_logit, f.conexao.retention_logit};
            }

            if (tem_moe) {
                const auto& bm = pesos_.moe[desc.indice_moe];
                if (desc.indice_gdp < 0) {
                    lancar_kernel(moe_latente_w2_prefill_m5, dim3(MOE_LATENTE / 256u, passas_max_bloco), dim3(MOE_W2_PREFILL_THREADS), st, false,
                                  ar.buf_moe_h, bm.w2_dados, bm.w2_escalas, ar.buf_cnt_exp, ar.buf_off_exp, ar.buf_pares_tok,
                                  ar.buf_pares_slot, ar.buf_moe_parcial_f32, ar.buf_passa_exp, ar.buf_passa_p0, ar.buf_num_passas,
                                  ar.buf_moe_usadas);
                }
                lancar_kernel(moe_latente_reduzir_norma_m5<1>, dim3(n_tokens), dim3(192u), st, false,
                              ar.buf_moe_parcial_f32, ar.buf_expert_pesos, bm.routed_norm, ar.buf_latente_norm, n_tokens, NORM_EPS);
                passo_x = ler_residual(PASSO_OCULTO, bm.conexao_ffn.read_logit, bm.ffn_norm, ar.x_norm,
                                       nullptr, nullptr, nullptr, true);

                const uint32_t passo_h = bm.shared_w1.linhas + FOLGA_LINHA_M5;
                lancar_densa_wmma(bm.up_proj, ar.buf_latente_norm, ar.y_moe, nullptr, n_tokens, 0u, 0u, st, 0u, 0u, false);
                lancar_densa_wmma(bm.shared_w1, ar.x_norm, ar.buf_ffn_inter, nullptr, n_tokens, 0u, 1u, st, passo_x, passo_h, true);
                lancar_densa_wmma(bm.shared_w2, ar.buf_ffn_inter, ar.y_moe, nullptr, n_tokens, 1u, 0u, st, passo_h, 0u, false);
                pendente = {ar.y_moe, bm.conexao_ffn.write_logit, bm.conexao_ffn.retention_logit};
            }
        }

        // Readout final pós-norm de todos os n_tokens (para alimentar KV do MTP e salvar buf_oculto_ultimo)
        ler_residual(uint32_t(OCULTO), pesos_.wide_readout_logit, pesos_.norm_final, ar.buf_readout_passo);

        // Alimenta KV do MTP em lote via WMMA
        const uint32_t n_pares_mtp = tinha_anterior ? n_tokens : (n_tokens - 1u);
        if (n_pares_mtp > 0u) {
            constexpr int IDX_DSA_MTP = CAMADAS_DSA;
            const uint32_t tem_ant_u = tinha_anterior ? 1u : 0u;
            hipLaunchKernelGGL(mistral5_preparar_cat_mtp_m16, dim3(n_pares_mtp), dim3(256u), 0, st,
                               vaga.buf_oculto_ultimo, ar.buf_readout_passo, pesos_.tok_embeddings,
                               ar.buf_tokens_in, pesos_.mtp.norm_oculto, pesos_.mtp.norm_embed,
                               ar.buf_mtp_cat, n_pares_mtp, tem_ant_u, NORM_EPS, emb_v, idx_v);
            checar_lancamento_hip("mistral5_preparar_cat_mtp_m16(prefill)");
            lancar_densa_wmma(pesos_.mtp.linear_fusao, ar.buf_mtp_cat, ar.buf_mtp_h0, nullptr, n_pares_mtp, 0u, 0u, st);
            hipLaunchKernelGGL(mistral5_rmsnorm_vetor_m16, dim3(n_pares_mtp), dim3(256u), 0, st,
                               ar.buf_mtp_h0, pesos_.mtp.dsa.attn_norm, ar.x_norm, n_pares_mtp, OCULTO, NORM_EPS);
            checar_lancamento_hip("mistral5_rmsnorm_vetor_m16(prefill_mtp_kv)");
            lancar_densa_wmma(pesos_.mtp.dsa.wk, ar.x_norm, ar.buf_k, nullptr, n_pares_mtp, 0u, 0u, st, 0u, 0u, false);
            lancar_densa_wmma(pesos_.mtp.dsa.wv, ar.x_norm, ar.buf_v, nullptr, n_pares_mtp, 0u, 0u, st, 0u, 0u, true);
            lancar_densa_wmma(pesos_.mtp.dsa.idx_wk, ar.x_norm, ar.buf_idx_k, nullptr, n_pares_mtp, 0u, 0u, st, 0u, 0u, true);
            hipLaunchKernelGGL(dsa_preparar_fp8_m16, dim3(n_pares_mtp), dim3(256u), 0, st,
                               ar.buf_k, ar.buf_v, ar.buf_idx_k, pesos_.mtp.dsa.idx_k_norm_w,
                               pesos_.mtp.dsa.idx_k_norm_b, vaga.tabela_paginas,
                               vaga.dsa_k_fp8[IDX_DSA_MTP], vaga.dsa_k_esc[IDX_DSA_MTP],
                               vaga.dsa_v_fp8[IDX_DSA_MTP], vaga.dsa_v_esc[IDX_DSA_MTP],
                               vaga.dsa_idx_k_fp8[IDX_DSA_MTP], vaga.dsa_idx_k_esc[IDX_DSA_MTP],
                               vaga.mtp_kv_posicao, n_pares_mtp);
            checar_lancamento_hip("dsa_preparar_fp8_m16(prefill_mtp)");
        }

        const uint16_t* ult_readout = ar.buf_readout_passo + uint64_t(n_tokens - 1u) * OCULTO;
        lancar_kernel(mistral5_copiar_oculto_m16, dim3(1u), dim3(256u), st, n_pares_mtp > 0u,
                      vaga.buf_oculto_ultimo, ult_readout);
        for (uint32_t banco = 0u; banco < GuardaPrefixoBloco::BANCOS; ++banco) {
            if (guarda.tokens[banco] > 0u &&
                hipMemcpyAsync(guarda.oculto + uint64_t(banco) * OCULTO, ar.buf_readout_passo + uint64_t(guarda.tokens[banco] - 1u) * OCULTO,
                               size_t(OCULTO) * sizeof(uint16_t), hipMemcpyDeviceToDevice, st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: D2D of the prefix hidden state failed");
            }
        }

        int32_t prox = -1;
        if (calcular_logits) {
            if (vaga.amostragem.ativa()) {
                *vaga.h_param_amostragem = megakernel::amostragem::montar_param_amostragem(
                    vaga.amostragem, uint64_t(vaga.posicao_atual) + uint64_t(n_tokens - 1u));
                if (hipMemcpyAsync(vaga.d_param_amostragem, vaga.h_param_amostragem, sizeof(*vaga.h_param_amostragem),
                                   hipMemcpyHostToDevice, st) != hipSuccess) {
                    throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: H2D of d_param_amostragem failed");
                }
            }
            lancar_lm_head(ult_readout, vaga, 1u, st);
            arena_passo_.registrar_fluxo(st);
            *vaga.h_token_out = -1;
            if (hipMemcpyAsync(vaga.h_token_out, vaga.buf_token_out, sizeof(int32_t), hipMemcpyDeviceToHost, st) != hipSuccess ||
                hipStreamSynchronize(st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: token sync failed");
            }
            if (sessao_npu_) sessao_npu_->aguardar_ociosa();
            if (ar.h_erro_npu && *ar.h_erro_npu != 0u) {
                throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: XDNA 2 NPU E3 prefill failure");
            }
            prox = vaga.h_token_out[0];
            if (prox < 0 || prox >= VOCABULARIO) {
                throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: non-finite logits (token=" +
                                         std::to_string(prox) + ")");
            }
        } else if (sincronizar_fim) {
            if (hipStreamSynchronize(st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: intermediate sync failed");
            }
            if (sessao_npu_) sessao_npu_->aguardar_ociosa();
            if (ar.h_erro_npu && *ar.h_erro_npu != 0u) {
                throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: XDNA 2 NPU E3 prefill failure");
            }
        } else {
            const hipError_t q = hipStreamQuery(st);
            if (q != hipSuccess && q != hipErrorNotReady) {
                throw std::runtime_error(std::string("ExecutorMistral5HIP::executar_prefill_bloco: hipStreamQuery failed: ") +
                                         hipGetErrorString(q));
            }
            (void)hipGetLastError();
        }

        vaga.posicao_atual += n_tokens;
        vaga.mtp_kv_posicao += n_pares_mtp;
        vaga.historico_tokens.insert(vaga.historico_tokens.end(), tokens_ids_host, tokens_ids_host + n_tokens);
        vaga.ultimo_oculto_pronto = true;
        vaga.contaminada = false;
        return prox;
    }

    /**
     * Sincroniza dependências pendentes de `v` (`fluxo_conjunto` e `v.stream_exec`) sobre `st` via evento GPU-GPU
     * (`hipEventRecord` + `hipStreamWaitEvent`), sem bloquear a CPU em `hipStreamSynchronize` (`P3.1`).
     */
    static void sincronizar_vaga_no_fluxo_(EstadoVagaMistral5HIP& v, hipStream_t st) {
        const hipStream_t fc = std::exchange(v.fluxo_conjunto, nullptr);
        if (fc != nullptr && fc != st) {
            if (hipEventRecord(v.ev_sinc_fluxo, fc) != hipSuccess ||
                hipStreamWaitEvent(st, v.ev_sinc_fluxo, 0u) != hipSuccess) {
                v.contaminada = true;
                throw std::runtime_error("ExecutorMistral5HIP: GPU-GPU event sync of shared stream failed");
            }
        }
        if (v.stream_exec != nullptr && v.stream_exec != st) {
            if (hipEventRecord(v.ev_sinc_fluxo, v.stream_exec) != hipSuccess ||
                hipStreamWaitEvent(st, v.ev_sinc_fluxo, 0u) != hipSuccess) {
                v.contaminada = true;
                throw std::runtime_error("ExecutorMistral5HIP: GPU-GPU event sync of slot stream failed");
            }
        }
    }

    /**
     * Aguarda uma única vez o evento do passo conjunto adiantado em voo (se houver) e distribui os tokens D2H
     * consolidados para os buffers host individuais de cada vaga participante.
     */
    void finalizar_voo_conjunto_(bool ja_despachado) const {
        if (!passo_conjunto_.em_voo) return;
        const auto voo = passo_conjunto_;
        passo_conjunto_.em_voo = false;
        try {
            aguardar_evento_spin_(voo.stream, voo.ev_fim, ja_despachado,
                                  "ExecutorMistral5HIP: sync of the shared step failed");
        } catch (...) {
            for (uint32_t i = 0u; i < voo.num_vagas; ++i) {
                if (voo.vagas[i]) voo.vagas[i]->contaminada = true;
            }
            throw;
        }
        for (uint32_t i = 0u; i < voo.num_vagas; ++i) {
            EstadoVagaMistral5HIP& v = *voo.vagas[i];
            const uint32_t l = voo.linha[i];
            const uint32_t m = voo.m_verif[i];
            for (uint32_t k = 0u; k < m; ++k) {
                v.h_tokens_in[k] = arena_passo_.h_conjunto_io[l + k];
                v.h_token_out[k] = arena_passo_.h_conjunto_io[ArenaPassoMistral5HIP::M_PASSO + l + k];
            }
            v.passo_adiantado_pronto = true;
        }
    }

    /**
     * Espera a GPU terminar o que a vaga deixou na fila: o passo adiantado (individual ou conjunto), que continua valendo
     * nos buffers próprios desta vaga, e o fim do último passo conjunto.
     */
    void esperar_passo_adiantado(EstadoVagaMistral5HIP& vaga) const {
        if (passo_conjunto_.em_voo) {
            finalizar_voo_conjunto_(true);
        }
        const hipStream_t conjunto = std::exchange(vaga.fluxo_conjunto, nullptr);
        if (conjunto != nullptr && hipStreamSynchronize(conjunto) != hipSuccess) {
            vaga.contaminada = true;
            throw std::runtime_error("ExecutorMistral5HIP: sync of the shared step failed");
        }
        if (!vaga.plano_mtp.na_fila || vaga.passo_adiantado_pronto) return;
        try {
            aguardar_evento_spin_(vaga.stream_exec, vaga.ev_fim_passo, true,
                                  "ExecutorMistral5HIP: sync of the queued step failed");
            vaga.passo_adiantado_pronto = true;
        } catch (...) {
            vaga.contaminada = true;
            throw;
        }
    }

    /**
     * Desfaz o passo adiantado da vaga, se houver, depois de esperar a GPU terminá-lo.
     */
    void descartar_passo_adiantado(EstadoVagaMistral5HIP& vaga, bool continua = false) const {
        esperar_passo_adiantado(vaga);
        if (continua && vaga.plano_mtp.na_fila && vaga.plano_mtp.m_verif >= EstadoVagaMistral5HIP::VERSOES_GDP) {
            vaga.contaminada = true;
            throw std::runtime_error("ExecutorMistral5HIP: the queued step does not match the next request of the sequence");
        }
        vaga.plano_mtp = {};
        vaga.passo_adiantado_pronto = false;
    }

    /**
     * Executa um passo completo do tronco (embedding -> 44 blocos físicos -> readout final -> `lm_head` -> argmax)
     * salvando o estado oculto pós-norm do último token (`n_tokens - 1`) em `vaga.buf_oculto_ultimo` para o MTP.
     */
    int32_t executar_passo_alvo(EstadoVagaMistral5HIP& vaga, const int32_t* tokens_ids_host,
                                uint32_t n_tokens, const int32_t* visao_idx_host = nullptr) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        if (vaga.contaminada) {
            throw std::runtime_error("ExecutorMistral5HIP: slot contaminated by an earlier failure; reinitialize the slot");
        }
        if (!pesos_.tok_embeddings) {
            throw std::runtime_error("ExecutorMistral5HIP: weights were moved or released");
        }
        if (!tokens_ids_host || n_tokens == 0 || n_tokens > vaga.max_tokens_passo ||
            vaga.posicao_atual + n_tokens > vaga.contexto_max) {
            throw std::runtime_error("ExecutorMistral5HIP: step outside the slot bounds");
        }
        for (uint32_t i = 0; i < n_tokens; ++i) {
            if (tokens_ids_host[i] < 0 || tokens_ids_host[i] >= VOCABULARIO) {
                throw std::invalid_argument("ExecutorMistral5HIP: token_id outside [0, 262144): " +
                                            std::to_string(tokens_ids_host[i]));
            }
        }
        const bool tem_visao = (visao_idx_host != nullptr);
        if (tem_visao) {
            if (!vaga.buf_visao_emb || !vaga.buf_visao_idx) {
                throw std::runtime_error("ExecutorMistral5HIP: vision indices supplied without vision buffers");
            }
            for (uint32_t i = 0; i < n_tokens; ++i) {
                if (visao_idx_host[i] >= int32_t(vaga.max_linhas_visao)) {
                    throw std::invalid_argument("ExecutorMistral5HIP: vision embedding index out of range");
                }
            }
        }
        descartar_passo_adiantado(vaga, true);
        arena_passo_.garantir();
        auto& tela = arena_passo_;
        hipStream_t st = vaga.stream_exec;
        tela.sincronizar_fluxo(st);
        sincronizar_vaga_no_fluxo_(vaga, st);

        std::memcpy(vaga.h_tokens_in, tokens_ids_host, size_t(n_tokens) * sizeof(int32_t));
        if (hipMemcpyAsync(tela.buf_tokens_in, vaga.h_tokens_in, size_t(n_tokens) * sizeof(int32_t),
                           hipMemcpyHostToDevice, st) != hipSuccess) {
            throw std::runtime_error("ExecutorMistral5HIP: hipMemcpyAsync of tokens failed");
        }
        if (tem_visao) {
            std::memcpy(vaga.h_visao_idx, visao_idx_host, size_t(n_tokens) * sizeof(int32_t));
            if (hipMemcpyAsync(vaga.buf_visao_idx, vaga.h_visao_idx, size_t(n_tokens) * sizeof(int32_t),
                               hipMemcpyHostToDevice, st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP: hipMemcpyAsync of visao_idx failed");
            }
        }

        const bool tinha_anterior = vaga.ultimo_oculto_pronto;
        vaga.contaminada = true;
        vaga.ultimo_oculto_pronto = false;

        if (vaga.amostragem.ativa()) {
            *vaga.h_param_amostragem = megakernel::amostragem::montar_param_amostragem(
                vaga.amostragem, uint64_t(vaga.posicao_atual) + uint64_t(n_tokens - 1u));
            if (hipMemcpyAsync(vaga.d_param_amostragem, vaga.h_param_amostragem, sizeof(*vaga.h_param_amostragem),
                               hipMemcpyHostToDevice, st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP: H2D of d_param_amostragem failed");
            }
        }

        enfileirar_tronco_e_cabeca(vaga, tela, n_tokens, 1u, false, st, tem_visao);
        vaga.usar_versao_gdp(vaga.versao_gdp + 1u);

        vaga.h_token_out[0] = -1;
        if (hipMemcpyAsync(vaga.h_token_out, vaga.buf_token_out, sizeof(int32_t),
                           hipMemcpyDeviceToHost, st) != hipSuccess ||
            hipEventRecord(vaga.ev_fim_passo, st) != hipSuccess) {
            throw std::runtime_error("ExecutorMistral5HIP: token D2H/event record failed");
        }

        const uint32_t n_pares_mtp = tinha_anterior ? n_tokens : (n_tokens - 1u);
        const FimDoPasso fim = {&vaga, 0u, n_tokens, n_pares_mtp, vaga.mtp_kv_posicao, tinha_anterior};
        encerrar_passo(tela, {&fim, 1u}, st, tem_visao);
        tela.registrar_fluxo(st);

        if (n_tokens == 1u && !tem_visao) {
            aguardar_evento_spin_(st, vaga.ev_fim_passo, false, "ExecutorMistral5HIP: token synchronization/read failed");
        } else if (hipStreamSynchronize(st) != hipSuccess) {
            throw std::runtime_error("ExecutorMistral5HIP: token synchronization/read failed");
        }
        if (sessao_npu_) sessao_npu_->aguardar_ociosa();
        if (arena_prefill_.h_erro_npu && *arena_prefill_.h_erro_npu != 0u) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_passo_alvo: XDNA 2 NPU E3 prefill failure");
        }
        const int32_t prox = vaga.h_token_out[0];
        if (prox < 0 || prox >= VOCABULARIO) {
            throw std::runtime_error("ExecutorMistral5HIP: non-finite logits detected in argmax (token=" +
                                     std::to_string(prox) + ")");
        }
        vaga.posicao_atual += n_tokens;
        vaga.mtp_kv_posicao += n_pares_mtp;
        vaga.historico_tokens.insert(vaga.historico_tokens.end(), tokens_ids_host, tokens_ids_host + n_tokens);
        vaga.ultimo_oculto_pronto = true;
        vaga.contaminada = false;
        return prox;
    }

    /**
     * Enfileira 1 passo do bloco `mtp_layers.0` para uma vaga usando `tela` (`0` cópias D2D intermediárias, `δ = 0`).
     */
    void enfileirar_um_passo_mtp(EstadoVagaMistral5HIP& vaga, ArenaPassoMistral5HIP& tela, uint32_t pos_mtp, hipStream_t st,
                                 const uint16_t* h_entrada = nullptr, const int32_t* tok_entrada = nullptr,
                                 int32_t* tok_saida = nullptr) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        constexpr int IDX_DSA_MTP = CAMADAS_DSA;
        const uint16_t* h_src = (h_entrada != nullptr) ? h_entrada : vaga.buf_mtp_h;
        const int32_t* t_src = (tok_entrada != nullptr) ? tok_entrada : tela.buf_tokens_in;
        int32_t* t_dst = (tok_saida != nullptr) ? tok_saida : vaga.buf_token_out;
        const auto& bm = pesos_.mtp.moe;

        hipLaunchKernelGGL(mistral5_preparar_cat_mtp_m16, dim3(1u), dim3(256u), 0, st,
                           h_src, static_cast<const uint16_t*>(nullptr), pesos_.tok_embeddings,
                           t_src, pesos_.mtp.norm_oculto, pesos_.mtp.norm_embed,
                           tela.buf_mtp_cat, 1u, 1u, NORM_EPS);
        checar_lancamento_hip("mistral5_preparar_cat_mtp_m16(mtp_draft)");
        lancar_densa(pesos_.mtp.linear_fusao, tela.buf_mtp_cat, tela.buf_mtp_h0, nullptr, 1u, 0u, st);

        hipLaunchKernelGGL(mistral5_rmsnorm_duplo_m16, dim3(1u), dim3(256u), 0, st,
                           tela.buf_mtp_h0, pesos_.mtp.dsa.attn_norm, tela.x_norm,
                           bm.shortcut_pre_norm, tela.x_moe_norm, 1u, OCULTO, NORM_EPS);
        checar_lancamento_hip("mistral5_rmsnorm_duplo_m16(mtp_draft)");

        const ParteDoPasso parte = {&vaga, 0u, 1u, pos_mtp};
        executar_dsa_camada(pesos_.mtp.dsa, IDX_DSA_MTP, tela.x_norm, tela, nullptr, {&parte, 1u}, 1u, st, bm);
        lancar_kernel(moe_latente_w1_m5<1>, dim3(MOE_INTERMEDIARIO / 32u, uint32_t(TOPK)), dim3(256u), st, true,
                      tela.buf_latente_in, bm.w1_dados, bm.w1_escalas, tela.buf_expert_ids, tela.buf_moe_h, 1u);

        lancar_densa(pesos_.mtp.dsa.wo, tela.buf_ffn_inter, tela.y_bloco, nullptr, 1u, 0u, st, false);
        lancar_kernel(moe_latente_w2_esparso_m5<false>, dim3(MOE_W2_PARTES, TOPK, 1u), dim3(256u), st, true,
                      tela.buf_moe_h, bm.w2_dados, bm.w2_escalas, tela.buf_expert_ids, tela.buf_moe_parcial_f32, 1u);

        lancar_kernel(mistral5_somar_e_rmsnorm_m16, dim3(1u), dim3(256u), st, false,
                      tela.buf_mtp_h0, tela.y_bloco, vaga.buf_mtp_h,
                      bm.ffn_norm, tela.x_norm, 1u, uint32_t(OCULTO), NORM_EPS);
        lancar_kernel(moe_latente_reduzir_norma_m5<MOE_W2_PARTES>, dim3(1u), dim3(192u), st, true,
                      tela.buf_moe_parcial_f32, tela.buf_expert_pesos, bm.routed_norm, tela.buf_latente_norm, 1u, NORM_EPS);

        lancar_densa(bm.up_proj, tela.buf_latente_norm, tela.y_moe, nullptr, 1u, 0u, st, false);
        lancar_densa_fusao<0, 2>(bm.shared_w1, tela.x_norm, tela.buf_ffn_inter, nullptr, 1u, 0u, st,
                                 nullptr, nullptr, nullptr, nullptr, nullptr, true);
        lancar_densa(bm.shared_w2, tela.buf_ffn_inter, tela.y_moe, nullptr, 1u, 1u, st, false);

        hipLaunchKernelGGL(mistral5_somar_e_rmsnorm_m16, dim3(1u), dim3(256u), 0, st,
                           vaga.buf_mtp_h, tela.y_moe, static_cast<uint16_t*>(nullptr),
                           pesos_.mtp.norm_final, vaga.buf_mtp_h, 1u, OCULTO, NORM_EPS);
        checar_lancamento_hip("mistral5_somar_e_rmsnorm_m16(mtp_res2_norm)");
        lancar_lm_head(vaga.buf_mtp_h, vaga, 1u, st, true, t_dst);
    }

    /**
     * Enfileira até 3 passos do MTP (`mtp_layers.0`) de uma vaga a partir de `vaga.buf_oculto_ultimo`, encadeando
     * diretamente em `arena_passo_.buf_tokens_in[0 .. n_passos]`.
     */
    void enfileirar_draft_mtp(EstadoVagaMistral5HIP& vaga, int32_t token_ancora, uint32_t n_passos, hipStream_t st) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        if (vaga.contaminada) {
            throw std::runtime_error("ExecutorMistral5HIP::enfileirar_draft_mtp: slot contaminated");
        }
        if (!vaga.ultimo_oculto_pronto || vaga.posicao_atual == 0u ||
            vaga.mtp_kv_posicao != vaga.posicao_atual - 1u) {
            throw std::runtime_error("ExecutorMistral5HIP::enfileirar_draft_mtp: requires a synchronized executar_passo_alvo first");
        }
        if (n_passos < 1u || n_passos > uint32_t(MTP_PROFUNDIDADE) || vaga.mtp_kv_posicao + n_passos > vaga.contexto_max) {
            throw std::runtime_error("ExecutorMistral5HIP::enfileirar_draft_mtp: insufficient context or invalid n_passos");
        }

        arena_passo_.garantir();
        auto& tela = arena_passo_;
        vaga.contaminada = true;
        vaga.h_tokens_in[0] = token_ancora;
        if (hipMemcpyAsync(tela.buf_tokens_in, vaga.h_tokens_in, sizeof(int32_t), hipMemcpyHostToDevice, st) != hipSuccess) {
            throw std::runtime_error("ExecutorMistral5HIP::enfileirar_draft_mtp: H2D of anchor token failed");
        }
        for (uint32_t passo = 0u; passo < n_passos; ++passo) {
            const uint32_t pos_mtp = vaga.mtp_kv_posicao + passo;
            const uint16_t* h_in = (passo == 0u) ? vaga.buf_oculto_ultimo : vaga.buf_mtp_h;
            enfileirar_um_passo_mtp(vaga, tela, pos_mtp, st, h_in, tela.buf_tokens_in + passo,
                                    tela.buf_tokens_in + 1u + passo);
        }
        vaga.contaminada = false;
    }

    /**
     * Executa o draft `mtp_layers.0` em lote (`M_draft <= 4` vagas por profundidade `d = 0 .. max_drafts - 1`, até 3
     * passadas em vez de `4 × 3 = 12` seriais!) reutilizando os kernels `TM = 4` existentes e gravando os tokens
     * rascunhados diretamente nas posições finais `tela.buf_tokens_in[partes[i].linha + 1 + d]` (`P0.3`, `0` D2H/D2D).
     */
    void enfileirar_draft_mtp_lote_(ArenaPassoMistral5HIP& tela, std::span<const ParteDoPasso> partes,
                                    std::span<const PlanoMTP> planos, hipStream_t st) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        constexpr int IDX_DSA_MTP = CAMADAS_DSA;
        const auto& bm = pesos_.mtp.moe;
        const uint32_t n_vagas = uint32_t(partes.size());
        uint32_t max_drafts = 0u;
        for (uint32_t i = 0u; i < n_vagas; ++i) {
            if (planos[i].rascunhos_do_mtp()) {
                max_drafts = std::max<uint32_t>(max_drafts, planos[i].m_verif - 1u);
            }
        }
        if (max_drafts == 0u) return;

        for (uint32_t d = 0u; d < max_drafts; ++d) {
            ArgsCatMTPDraftLoteM5 args_cat{};
            ArgsRes2MTPLoteM5 args_res2{};
            MapaDestinoTokenM5 mapa_dest{};
            mapa_dest.ativo = 1u;
            std::array<ParteDoPasso, 4> partes_d{};
            uint32_t m_d = 0u;

            for (uint32_t i = 0u; i < n_vagas; ++i) {
                if (!planos[i].rascunhos_do_mtp() || d >= (planos[i].m_verif - 1u)) continue;
                EstadoVagaMistral5HIP& v = *partes[i].vaga;
                args_cat.h_src[m_d] = (d == 0u) ? v.buf_oculto_ultimo : v.buf_mtp_h;
                args_cat.pos_tok[m_d] = partes[i].linha + d;
                args_res2.dst_mtp_h[m_d] = v.buf_mtp_h;
                mapa_dest.pos[m_d] = uint8_t(partes[i].linha + 1u + d);
                partes_d[m_d] = {&v, m_d, 1u, v.mtp_kv_posicao + d};
                ++m_d;
            }
            if (m_d == 0u) break;
            args_cat.m_d = m_d;
            args_res2.m_d = m_d;

            hipLaunchKernelGGL(mistral5_preparar_cat_mtp_draft_lote_m16, dim3(m_d), dim3(256u), 0, st,
                               args_cat, pesos_.tok_embeddings, tela.buf_tokens_in,
                               pesos_.mtp.norm_oculto, pesos_.mtp.norm_embed, tela.buf_mtp_cat, NORM_EPS);
            checar_lancamento_hip("mistral5_preparar_cat_mtp_draft_lote_m16");
            lancar_densa(pesos_.mtp.linear_fusao, tela.buf_mtp_cat, tela.buf_mtp_h0, nullptr, m_d, 0u, st);

            hipLaunchKernelGGL(mistral5_rmsnorm_duplo_m16, dim3(m_d), dim3(256u), 0, st,
                               tela.buf_mtp_h0, pesos_.mtp.dsa.attn_norm, tela.x_norm,
                               bm.shortcut_pre_norm, tela.x_moe_norm, m_d, OCULTO, NORM_EPS);
            checar_lancamento_hip("mistral5_rmsnorm_duplo_m16(mtp_draft_lote)");

            executar_dsa_camada(pesos_.mtp.dsa, IDX_DSA_MTP, tela.x_norm, tela, nullptr, {partes_d.data(), m_d}, m_d, st, bm);
            const auto grade_w1 = dim3(MOE_INTERMEDIARIO / 32u, m_d * uint32_t(TOPK));
            if (m_d >= 2u) {
                lancar_kernel(moe_latente_w1_m5<4>, grade_w1, dim3(256u), st, true,
                              tela.buf_latente_in, bm.w1_dados, bm.w1_escalas, tela.buf_expert_ids, tela.buf_moe_h, m_d);
            } else {
                lancar_kernel(moe_latente_w1_m5<1>, grade_w1, dim3(256u), st, true,
                              tela.buf_latente_in, bm.w1_dados, bm.w1_escalas, tela.buf_expert_ids, tela.buf_moe_h, m_d);
            }

            lancar_densa(pesos_.mtp.dsa.wo, tela.buf_ffn_inter, tela.y_bloco, nullptr, m_d, 0u, st, false);
            if (m_d > 1u) {
                lancar_kernel(moe_latente_w2_esparso_m5<true>, dim3(MOE_W2_PARTES, TOPK, m_d), dim3(256u), st, true,
                              tela.buf_moe_h, bm.w2_dados, bm.w2_escalas, tela.buf_expert_ids, tela.buf_moe_parcial_f32, m_d);
            } else {
                lancar_kernel(moe_latente_w2_esparso_m5<false>, dim3(MOE_W2_PARTES, TOPK, 1u), dim3(256u), st, true,
                              tela.buf_moe_h, bm.w2_dados, bm.w2_escalas, tela.buf_expert_ids, tela.buf_moe_parcial_f32, 1u);
            }

            lancar_kernel(mistral5_somar_e_rmsnorm_m16, dim3(m_d), dim3(256u), st, false,
                          tela.buf_mtp_h0, tela.y_bloco, tela.buf_draft_h,
                          bm.ffn_norm, tela.x_norm, m_d, uint32_t(OCULTO), NORM_EPS);
            lancar_kernel(moe_latente_reduzir_norma_m5<MOE_W2_PARTES>, dim3(m_d), dim3(192u), st, true,
                          tela.buf_moe_parcial_f32, tela.buf_expert_pesos, bm.routed_norm, tela.buf_latente_norm, m_d, NORM_EPS);

            lancar_densa(bm.up_proj, tela.buf_latente_norm, tela.y_moe, nullptr, m_d, 0u, st, false);
            lancar_densa_fusao<0, 2>(bm.shared_w1, tela.x_norm, tela.buf_ffn_inter, nullptr, m_d, 0u, st,
                                     nullptr, nullptr, nullptr, nullptr, nullptr, true);
            lancar_densa(bm.shared_w2, tela.buf_ffn_inter, tela.y_moe, nullptr, m_d, 1u, st, false);

            hipLaunchKernelGGL(mistral5_somar_e_rmsnorm_mtp_lote_m16, dim3(m_d), dim3(256u), 0, st,
                               tela.buf_draft_h, tela.y_moe, pesos_.mtp.norm_final, tela.buf_draft_h, args_res2, NORM_EPS);
            checar_lancamento_hip("mistral5_somar_e_rmsnorm_mtp_lote_m16");

            lancar_cabeca(tela.buf_draft_h, tela, megakernel::amostragem::LinhasSorteio{}, m_d, 0u, st,
                          M5_CABECA_Z_RASCUNHO, tela.buf_tokens_in, mapa_dest);
        }
    }

    /**
     * Decide o próximo passo especulativo: quantos tokens verificar e de onde vêm os rascunhos.
     *
     * @param vaga estado da vaga
     * @param token_ancora token confirmado de entrada do passo
     * @param limite_aceitos máximo de tokens aceitáveis neste passo
     * @param total_vagas quantidade de vagas concorrentes no passo (`1` em `B = 1`, `2..4` em passo conjunto)
     * @param liberar_sonda_conjunta verdadeiro nos passos conjuntos múltiplos de `10` para sondar `M = 2` sincronizado
     * @return PlanoMTP plano pronto para enfileirar na GPU
     */
    PlanoMTP planejar_passo_mtp(EstadoVagaMistral5HIP& vaga, int32_t token_ancora, uint32_t limite_aceitos,
                                uint32_t total_vagas = 1u, bool liberar_sonda_conjunta = false) const {
        using namespace dimensoes_mistral5;
        PlanoMTP plano;
        plano.pronto = true;
        plano.ancora = token_ancora;
        if (limite_aceitos <= 1u || vaga.posicao_atual + 2u > vaga.contexto_max) return plano;
        const uint32_t folga_ctx = vaga.contexto_max - vaga.posicao_atual;
        plano.m_alvo = std::min(
            limite_aceitos,
            vaga.escolha_mtp.escolher(!cabeca_int8(), corta_vocabulario(vaga), total_vagas, liberar_sonda_conjunta));
        plano.m_verif = std::min(plano.m_alvo, folga_ctx);
        if (vaga.lookup_pular_restantes == 0u) {
            const uint32_t k_lookup = std::min<uint32_t>({limite_aceitos - 1u, uint32_t(MTP_PROFUNDIDADE), folga_ctx - 1u});
            const auto lk = ::megakernel::host_win::buscar_lookup_ngram(
                vaga.historico_tokens, token_ancora, int32_t(k_lookup), 5, 8, int64_t(VOCABULARIO));
            if (lk.encontrou && lk.quantidade >= 1) {
                const uint32_t q_lk = std::min<uint32_t>(uint32_t(lk.quantidade), k_lookup);
                for (uint32_t j = 0u; j < q_lk; ++j) plano.rascunhos[j] = lk.propostas[j];
                plano.usou_lookup = true;
                plano.m_alvo = plano.m_verif = 1u + q_lk;
            }
        }
        return plano;
    }

    /**
     * Lança na GPU os rascunhos, se houver, e a verificação do plano de uma vaga (`B = 1`), sem esperar.
     */
    void enfileirar_passo_mtp(EstadoVagaMistral5HIP& vaga) const {
        using namespace megakernel::mistral5;
        PlanoMTP& plano = vaga.plano_mtp;
        if (!vaga.ultimo_oculto_pronto || vaga.posicao_atual == 0u || vaga.mtp_kv_posicao != vaga.posicao_atual - 1u) {
            throw std::runtime_error("ExecutorMistral5HIP::enfileirar_passo_mtp: requires a synchronized executar_passo_alvo first");
        }
        arena_passo_.garantir();
        auto& tela = arena_passo_;
        hipStream_t st = vaga.stream_exec;
        tela.sincronizar_fluxo(st);
        sincronizar_vaga_no_fluxo_(vaga, st);

        const bool rascunhos_na_gpu = plano.rascunhos_do_mtp();
        if (!rascunhos_na_gpu) {
            vaga.h_tokens_in[0] = plano.ancora;
            for (uint32_t k = 0u; k + 1u < plano.m_verif; ++k) {
                vaga.h_tokens_in[1u + k] = plano.rascunhos[k];
            }
            if (hipMemcpyAsync(tela.buf_tokens_in, vaga.h_tokens_in, size_t(plano.m_verif) * sizeof(int32_t),
                               hipMemcpyHostToDevice, st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP::enfileirar_passo_mtp: H2D of tokens failed");
            }
        } else {
            enfileirar_draft_mtp(vaga, plano.ancora, plano.m_verif - 1u, st);
        }

        vaga.contaminada = true;
        if (vaga.amostragem.ativa()) {
            *vaga.h_param_amostragem = megakernel::amostragem::montar_param_amostragem(
                vaga.amostragem, uint64_t(vaga.posicao_atual));
            if (hipMemcpyAsync(vaga.d_param_amostragem, vaga.h_param_amostragem, sizeof(*vaga.h_param_amostragem),
                               hipMemcpyHostToDevice, st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP::enfileirar_passo_mtp: H2D of d_param_amostragem failed");
            }
        }
        enfileirar_tronco_e_cabeca(vaga, tela, plano.m_verif, plano.m_verif, plano.m_verif > 1u, st, false);

        for (uint32_t k = 0u; k < 4u; ++k) {
            vaga.h_token_out[k] = -1;
        }
        if ((rascunhos_na_gpu &&
             hipMemcpyAsync(vaga.h_tokens_in + 1, vaga.buf_tokens_in + 1,
                            size_t(plano.m_verif - 1u) * sizeof(int32_t),
                            hipMemcpyDeviceToHost, st) != hipSuccess) ||
            hipMemcpyAsync(vaga.h_token_out, vaga.buf_token_out, size_t(plano.m_verif) * sizeof(int32_t),
                           hipMemcpyDeviceToHost, st) != hipSuccess ||
            hipEventRecord(vaga.ev_fim_passo, st) != hipSuccess) {
            throw std::runtime_error("ExecutorMistral5HIP::enfileirar_passo_mtp: D2H of verified tokens failed");
        }
        tela.registrar_fluxo(st);
        vaga.passo_adiantado_pronto = false;
        plano.na_fila = true;
        vaga.contaminada = false;
    }

    /**
     * Decide e lança o passo seguinte de uma vaga (`B = 1`) antes de a requisição pedi-lo.
     */
    void adiantar_passo_mtp(EstadoVagaMistral5HIP& vaga, int32_t token_ancora, uint32_t limite_aceitos) const {
        if (vaga.posicao_atual >= vaga.contexto_max) return;
        vaga.plano_mtp = planejar_passo_mtp(vaga, token_ancora, limite_aceitos);
        enfileirar_passo_mtp(vaga);
        megakernel::prefill_denso::enviar_fluxo_sem_espera(vaga.stream_exec);
    }

    /**
     * Executa um passo completo de decodificação especulativa MTP `M=4` de uma vaga (`B = 1`), aproveitando
     * qualquer passo já adiantado (individual ou conjunto).
     */
    uint32_t executar_verificar_mtp_m4(EstadoVagaMistral5HIP& vaga, int32_t token_ancora, uint32_t limite_aceitos,
                                       int32_t (&tokens_aceitos_out)[4]) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        if (vaga.contaminada) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_verificar_mtp_m4: slot contaminated");
        }
        if (!pesos_.tok_embeddings) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_verificar_mtp_m4: weights were moved or released");
        }
        if (token_ancora < 0 || token_ancora >= VOCABULARIO) {
            throw std::invalid_argument("ExecutorMistral5HIP::executar_verificar_mtp_m4: token_ancora outside [0, 262144)");
        }
        if (passo_conjunto_.em_voo || vaga.fluxo_conjunto != nullptr) esperar_passo_adiantado(vaga);
        const PlanoMTP& previsto = vaga.plano_mtp;
        if (previsto.pronto && previsto.ancora != token_ancora) descartar_passo_adiantado(vaga, true);
        if (!previsto.pronto) vaga.plano_mtp = planejar_passo_mtp(vaga, token_ancora, limite_aceitos);
        const PlanoMTP plano = vaga.plano_mtp;
        if (plano.m_verif <= 1u && !plano.na_fila) {
            vaga.plano_mtp = {};
            vaga.passo_adiantado_pronto = false;
            tokens_aceitos_out[0] = executar_passo_alvo(vaga, &token_ancora, 1u);
            if (vaga.lookup_pular_restantes > 0u) --vaga.lookup_pular_restantes;
            return 1u;
        }
        if (!plano.na_fila) enfileirar_passo_mtp(vaga);

        const bool ja_sinc = vaga.passo_adiantado_pronto;
        vaga.plano_mtp = {};
        vaga.passo_adiantado_pronto = false;
        vaga.contaminada = true;
        vaga.ultimo_oculto_pronto = false;
        if (!ja_sinc) {
            aguardar_evento_spin_(vaga.stream_exec, vaga.ev_fim_passo, plano.na_fila,
                                  "ExecutorMistral5HIP::executar_verificar_mtp_m4: verify sync failed");
        }
        const FimDoPasso fim = confirmar_passo_mtp(vaga, plano, 0u, limite_aceitos, vaga.h_token_out, tokens_aceitos_out);
        arena_passo_.garantir();
        arena_passo_.sincronizar_fluxo(vaga.stream_exec);
        encerrar_passo(arena_passo_, {&fim, 1u}, vaga.stream_exec);
        arena_passo_.registrar_fluxo(vaga.stream_exec);
        vaga.contaminada = false;
        return fim.aceitos;
    }

    /**
     * Aceita os tokens de um passo já lido e avança o estado da vaga.
     */
    FimDoPasso confirmar_passo_mtp(EstadoVagaMistral5HIP& vaga, const PlanoMTP& plano, uint32_t linha, uint32_t limite, const int32_t* alvo,
                                   int32_t (&tokens_aceitos_out)[4]) const {
        using namespace dimensoes_mistral5;
        const uint32_t m_verif = plano.m_verif;
        int32_t drafts[MTP_PROFUNDIDADE] = {0, 0, 0};
        int32_t alvo_local[4] = {-1, -1, -1, -1};
        for (uint32_t k = 0u; k + 1u < m_verif; ++k) {
            drafts[k] = vaga.h_tokens_in[1u + k];
            if (drafts[k] < 0 || drafts[k] >= VOCABULARIO) {
                throw std::runtime_error("ExecutorMistral5HIP::confirmar_passo_mtp: non-finite logits in draft argmax (token=" +
                                         std::to_string(drafts[k]) + ")");
            }
        }
        for (uint32_t k = 0u; k < m_verif; ++k) {
            alvo_local[k] = alvo[k];
            if (alvo_local[k] < 0 || alvo_local[k] >= VOCABULARIO) {
                throw std::runtime_error("ExecutorMistral5HIP::confirmar_passo_mtp: non-finite logits in verify argmax (pos=" +
                                         std::to_string(k) + ", token=" + std::to_string(alvo_local[k]) + ")");
            }
        }

        uint32_t aceitos = 1u;
        tokens_aceitos_out[0] = alvo_local[0];
        for (uint32_t k = 0u; k + 1u < std::min(m_verif, limite); ++k) {
            if (alvo_local[k] == drafts[k]) {
                tokens_aceitos_out[aceitos] = alvo_local[k + 1u];
                ++aceitos;
            } else {
                break;
            }
        }

        vaga.usar_versao_gdp(vaga.versao_gdp + aceitos);

        const uint32_t ja_gravados = plano.rascunhos_do_mtp() ? 1u : 0u;
        const FimDoPasso fim = {&vaga, linha, aceitos, aceitos - ja_gravados, vaga.mtp_kv_posicao + ja_gravados, ja_gravados == 0u};

        if (plano.usou_lookup) {
            if (aceitos <= 1u) {
                ++vaga.lookup_falhas_seguidas;
                if (vaga.lookup_falhas_seguidas >= 2u) {
                    vaga.lookup_pular_restantes = 4u;
                    vaga.lookup_falhas_seguidas = 0u;
                }
            } else {
                vaga.lookup_falhas_seguidas = 0u;
            }
        } else if (vaga.lookup_pular_restantes > 0u) {
            --vaga.lookup_pular_restantes;
        }

        if (plano.rascunhos_do_mtp() && m_verif == plano.m_alvo && limite >= m_verif) vaga.escolha_mtp.registrar(m_verif, aceitos);

        vaga.posicao_atual += aceitos;
        vaga.mtp_kv_posicao += aceitos;
        vaga.historico_tokens.insert(vaga.historico_tokens.end(), vaga.h_tokens_in, vaga.h_tokens_in + aceitos);
        vaga.ultimo_oculto_pronto = true;
        return fim;
    }

    /**
     * Enfileira um passo conjunto `M <= 16` (`2..4` vagas × até `4` tokens por vaga: `MTP K = 3` em lote + `Prompt Lookup`)
     * com sincronização 100% GPU-GPU (`0` `hipStreamSynchronize`) e D2H único consolidado de `128 B` (`P0`, `P1`, `P2`, `P3`).
     */
    void enfileirar_passo_conjunto_(std::span<EstadoVagaMistral5HIP* const> vagas, bool despachar_assincrono) const {
        using namespace dimensoes_mistral5;
        constexpr uint32_t MAX_VAGAS = 4u;
        constexpr uint32_t LINHAS = 16u;
        const uint32_t total_vagas = uint32_t(vagas.size());
        if (total_vagas < 2u || total_vagas > MAX_VAGAS) {
            throw std::runtime_error("ExecutorMistral5HIP: a shared step takes 2 to 4 slots");
        }
        arena_passo_.garantir();
        auto& tela = arena_passo_;
        EstadoVagaMistral5HIP& lider = *vagas[0];
        hipStream_t st = lider.stream_exec;
        tela.sincronizar_fluxo(st);

        std::array<ParteDoPasso, MAX_VAGAS> partes{};
        std::array<PlanoMTP, MAX_VAGAS> planos{};
        uint32_t linhas = 0u;
        bool guloso = true;

        for (uint32_t i = 0u; i < total_vagas; ++i) {
            EstadoVagaMistral5HIP& v = *vagas[i];
            sincronizar_vaga_no_fluxo_(v, st);
            planos[i] = v.plano_mtp;
            partes[i] = {&v, linhas, planos[i].m_verif, v.posicao_atual};
            tela.h_tokens_init[linhas] = planos[i].ancora;
            if (!planos[i].rascunhos_do_mtp()) {
                for (uint32_t k = 0u; k + 1u < planos[i].m_verif; ++k) {
                    tela.h_tokens_init[linhas + 1u + k] = planos[i].rascunhos[k];
                }
            }
            linhas += planos[i].m_verif;
            guloso = guloso && !v.amostragem.ativa();
        }
        if (linhas == 0u || linhas > LINHAS) {
            throw std::runtime_error("ExecutorMistral5HIP: shared step line count outside 1..16");
        }

        auto copiar = [&](void* destino, const void* origem, size_t bytes, hipMemcpyKind tipo) {
            if (hipMemcpyAsync(destino, origem, bytes, tipo, st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP::enfileirar_passo_conjunto_: copy failed");
            }
        };

        // 1 H2D único das âncoras + propostas do Prompt Lookup; o draft `mtp_layers.0` em lote completa as demais posições na GPU.
        copiar(tela.buf_tokens_in, tela.h_tokens_init, size_t(linhas) * sizeof(int32_t), hipMemcpyHostToDevice);
        for (uint32_t i = 0u; i < total_vagas; ++i) {
            vagas[i]->contaminada = true;
        }
        enfileirar_draft_mtp_lote_(tela, {partes.data(), total_vagas}, {planos.data(), total_vagas}, st);
        enfileirar_tronco(tela, {partes.data(), total_vagas}, linhas, true, st);

        megakernel::amostragem::LinhasSorteio sorteio{};
        uint32_t masc_corte = 0u;
        for (uint32_t i = 0u; !guloso && i < total_vagas; ++i) {
            EstadoVagaMistral5HIP& v = *vagas[i];
            *v.h_param_amostragem = megakernel::amostragem::montar_param_amostragem(v.amostragem, uint64_t(v.posicao_atual));
            copiar(v.d_param_amostragem, v.h_param_amostragem, sizeof(*v.h_param_amostragem), hipMemcpyHostToDevice);
            sorteio.acrescentar(v.d_param_amostragem, planos[i].m_verif);
            if (corta_vocabulario(v)) {
                masc_corte |= ((1u << planos[i].m_verif) - 1u) << partes[i].linha;
            }
        }
        lancar_cabeca(tela.buf_readout_passo, tela, sorteio, linhas, masc_corte, st,
                      megakernel::mistral5::M5_CABECA_Z_PADRAO, tela.buf_token_out);

        for (uint32_t k = 0u; k < 2u * LINHAS; ++k) tela.h_conjunto_io[k] = -1;
        copiar(tela.h_conjunto_io, tela.buf_io_passo, size_t(2u * LINHAS) * sizeof(int32_t), hipMemcpyDeviceToHost);
        if (hipEventRecord(lider.ev_fim_passo, st) != hipSuccess) {
            throw std::runtime_error("ExecutorMistral5HIP::enfileirar_passo_conjunto_: event record failed");
        }
        tela.registrar_fluxo(st);

        passo_conjunto_.em_voo = true;
        passo_conjunto_.stream = st;
        passo_conjunto_.ev_fim = lider.ev_fim_passo;
        passo_conjunto_.num_vagas = total_vagas;
        for (uint32_t i = 0u; i < total_vagas; ++i) {
            EstadoVagaMistral5HIP& v = *vagas[i];
            passo_conjunto_.vagas[i] = &v;
            passo_conjunto_.linha[i] = partes[i].linha;
            passo_conjunto_.m_verif[i] = planos[i].m_verif;
            v.plano_mtp.na_fila = true;
            v.passo_adiantado_pronto = false;
            v.contaminada = false;
        }
        if (despachar_assincrono) {
            megakernel::prefill_denso::enviar_fluxo_sem_espera(st);
        }
    }

    /**
     * Colhe em lote `1..4` vagas cujos passos já foram adiantados (`adiantar_passo_conjunto_mtp` ou `adiantar_passo_mtp`)
     * e enfileira uma única chamada vetorizada de `encerrar_passo` sem espera extra na CPU (`P3.3`).
     */
    void colher_passos_adiantados(std::span<EstadoVagaMistral5HIP* const> vagas, std::span<const int32_t> ancoras,
                                  std::span<const uint32_t> limites, std::span<int32_t[4]> aceitos,
                                  std::span<uint32_t> n_aceitos) const {
        const uint32_t total_vagas = uint32_t(vagas.size());
        if (total_vagas == 0u || total_vagas > 4u) {
            throw std::runtime_error("ExecutorMistral5HIP::colher_passos_adiantados: invalid slot count");
        }
        if (passo_conjunto_.em_voo) {
            finalizar_voo_conjunto_(true);
        }
        std::array<PlanoMTP, 4> planos{};
        for (uint32_t i = 0u; i < total_vagas; ++i) {
            EstadoVagaMistral5HIP& v = *vagas[i];
            if (!v.plano_mtp.na_fila || v.plano_mtp.ancora != ancoras[i]) {
                throw std::runtime_error("ExecutorMistral5HIP::colher_passos_adiantados: slot has no matching queued step");
            }
            if (!v.passo_adiantado_pronto) {
                aguardar_evento_spin_(v.stream_exec, v.ev_fim_passo, true,
                                      "ExecutorMistral5HIP::colher_passos_adiantados: queued step sync failed");
            }
            planos[i] = v.plano_mtp;
            v.plano_mtp = {};
            v.passo_adiantado_pronto = false;
            v.contaminada = true;
            v.ultimo_oculto_pronto = false;
        }

        std::array<FimDoPasso, 4> fins{};
        for (uint32_t i = 0u; i < total_vagas; ++i) {
            fins[i] = confirmar_passo_mtp(*vagas[i], planos[i], 0u, limites[i], vagas[i]->h_token_out, aceitos[i]);
            n_aceitos[i] = fins[i].aceitos;
        }

        arena_passo_.garantir();
        auto& tela = arena_passo_;
        hipStream_t st = vagas[0]->stream_exec;
        tela.sincronizar_fluxo(st);
        for (uint32_t i = 0u; i < total_vagas; ++i) {
            sincronizar_vaga_no_fluxo_(*vagas[i], st);
        }
        encerrar_passo(tela, {fins.data(), total_vagas}, st);
        tela.registrar_fluxo(st);
        for (uint32_t i = 0u; i < total_vagas; ++i) {
            vagas[i]->contaminada = false;
            if (i > 0u) vagas[i]->fluxo_conjunto = st;
        }
    }

    /**
     * Planeja e lança assincronamente o próximo passo conjunto (`B = 2..4`, `LINHAS <= 16`) enquanto a resposta do
     * passo anterior viaja pelo protocolo `LOTE-MUX` (`P3.3`).
     */
    void adiantar_passo_conjunto_mtp(std::span<EstadoVagaMistral5HIP* const> vagas, std::span<const int32_t> ancoras,
                                     std::span<const uint32_t> limites) const {
        using namespace dimensoes_mistral5;
        const uint32_t total_vagas = uint32_t(vagas.size());
        if (total_vagas < 2u || total_vagas > 4u) return;
        for (uint32_t i = 0u; i < total_vagas; ++i) {
            EstadoVagaMistral5HIP& v = *vagas[i];
            if (v.contaminada || !v.ultimo_oculto_pronto || v.posicao_atual == 0u || v.posicao_atual >= v.contexto_max) {
                return;
            }
            if (ancoras[i] < 0 || ancoras[i] >= VOCABULARIO || limites[i] <= 1u) return;
        }
        const bool liberar_sonda = ((++contador_sonda_conjunta_ % 10ull) == 0ull);
        for (uint32_t i = 0u; i < total_vagas; ++i) {
            EstadoVagaMistral5HIP& v = *vagas[i];
            if (v.plano_mtp.na_fila) descartar_passo_adiantado(v, true);
            v.plano_mtp = planejar_passo_mtp(v, ancoras[i], std::min<uint32_t>(limites[i], 4u), total_vagas, liberar_sonda);
        }
        enfileirar_passo_conjunto_(vagas, true);
    }

    /**
     * Um passo completo para 2 a 4 vagas simultâneas (`LINHAS = 16`, até `4` tokens por vaga: `MTP K = 3` em lote +
     * `Prompt Lookup`), com sincronização GPU-GPU e um único `aguardar_evento_spin_` ao fim do passo.
     */
    void executar_passo_conjunto(std::span<EstadoVagaMistral5HIP* const> vagas, std::span<const int32_t> ancoras,
                                 std::span<const uint32_t> limites, std::span<int32_t[4]> aceitos, std::span<uint32_t> n_aceitos) const {
        using namespace dimensoes_mistral5;
        constexpr uint32_t MAX_VAGAS = 4u;
        const uint32_t total_vagas = uint32_t(vagas.size());
        if (total_vagas < 2u || total_vagas > MAX_VAGAS) {
            throw std::runtime_error("ExecutorMistral5HIP: a shared step takes 2 to 4 slots");
        }
        if (passo_conjunto_.em_voo) {
            finalizar_voo_conjunto_(true);
        }
        const bool liberar_sonda = ((++contador_sonda_conjunta_ % 10ull) == 0ull);
        for (uint32_t i = 0u; i < total_vagas; ++i) {
            EstadoVagaMistral5HIP& v = *vagas[i];
            if (v.contaminada || !v.ultimo_oculto_pronto || v.posicao_atual == 0u || v.posicao_atual >= v.contexto_max) {
                throw std::runtime_error("ExecutorMistral5HIP: shared step on a slot that is not ready");
            }
            if (ancoras[i] < 0 || ancoras[i] >= VOCABULARIO) {
                throw std::invalid_argument("ExecutorMistral5HIP: token outside [0, 262144)");
            }
            if (v.plano_mtp.na_fila) descartar_passo_adiantado(v, true);
            v.plano_mtp = planejar_passo_mtp(v, ancoras[i], std::min<uint32_t>(limites[i], 4u), total_vagas, liberar_sonda);
        }

        enfileirar_passo_conjunto_(vagas, false);
        finalizar_voo_conjunto_(false);

        std::array<FimDoPasso, MAX_VAGAS> fins{};
        for (uint32_t i = 0u; i < total_vagas; ++i) {
            EstadoVagaMistral5HIP& v = *vagas[i];
            const PlanoMTP plano = v.plano_mtp;
            v.plano_mtp = {};
            v.passo_adiantado_pronto = false;
            v.contaminada = true;
            v.ultimo_oculto_pronto = false;
            fins[i] = confirmar_passo_mtp(v, plano, 0u, limites[i], v.h_token_out, aceitos[i]);
            n_aceitos[i] = fins[i].aceitos;
        }

        hipStream_t st = vagas[0]->stream_exec;
        encerrar_passo(arena_passo_, {fins.data(), total_vagas}, st);
        arena_passo_.registrar_fluxo(st);
        for (uint32_t i = 0u; i < total_vagas; ++i) {
            vagas[i]->contaminada = false;
            if (i > 0u) vagas[i]->fluxo_conjunto = st;
        }
    }

private:
    struct PassoConjuntoAdiantadoM5 {
        bool em_voo = false;
        hipStream_t stream = nullptr;
        hipEvent_t ev_fim = nullptr;
        uint32_t num_vagas = 0u;
        std::array<EstadoVagaMistral5HIP*, 4> vagas{};
        std::array<uint32_t, 4> linha{};
        std::array<uint32_t, 4> m_verif{};
    };

    /**
     * Libera os blocos do plano de triagem da `lm_head` alocados no Pool Host Unificado.
     *
     * @return void
     * @llmdoc Idempotente e `noexcept` para uso no destrutor e no rollback do construtor.
     */
    void liberar_triagem_() noexcept {
        arena_passo_.liberar();
        for (auto& b : blocos_triagem_) {
            megakernel::host_win::liberar_pool_host_unificado(b);
        }
        lm_plano_ = nullptr;
        lm_par_ = nullptr;
        lm_escala_ = nullptr;
        lm_colunas_ = nullptr;
    }

    const PesosMistral5GPU& pesos_;
    mutable ArenaPrefillMistral5HIP arena_prefill_;
    mutable ArenaPassoMistral5HIP arena_passo_;
    mutable PassoConjuntoAdiantadoM5 passo_conjunto_{};
    mutable uint64_t contador_sonda_conjunta_ = 0ull;
    mutable std::unique_ptr<megakernel::mistral5::npu_e3::SessaoNPUMistral5E3> sessao_npu_;
    mutable uint64_t npu_mascara_camadas_ = (1ull << dimensoes_mistral5::CAMADAS_FISICAS) - 1ull;
    mutable bool npu_usar_entrada_ = true;
    mutable bool npu_entrada_maxima_ = false;
    mutable bool npu_usar_saida_ = true;
    mutable bool npu_usar_shared_ = true;
    mutable bool exigir_npu_ = true;
    mutable bool npu_retida_ = false;
    std::array<megakernel::host_win::BlocoPoolHostUnificado, 4> blocos_triagem_{};
    uint32_t* lm_plano_ = nullptr;
    megakernel::mistral5::ParLinhaM5* lm_par_ = nullptr;
    megakernel::mistral5::ColunasCabecaM5* lm_colunas_ = nullptr;
    float* lm_escala_ = nullptr;           ///< [262144] FP32 escala por linha do plano, só com a `lm_head` em BF16
};

}  // namespace megakernel::host_win::mistral5
