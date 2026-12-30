/**
 * Atenção Híbrida `[Local SWA-2048 × 3, Global NoPE × 1]` Gated `GQA 16:1` (`32 Q / 2 KV`, `head_dim = 128`) em
 * WMMA `16×16×16` RDNA 3.5 (`gfx1150`, `gfx1151`, `gfx1152`) para o Muse Glimmer 1.5 (`30B`).
 *
 * Responsabilidades:
 * - manter o KV cache híbrido ultra-enxuto:
 *   1) `39` camadas locais `sliding_attention` (`c % 4 != 3`, `RoPE theta = 500.000`): anel circular fixo BF16
 *      `[39, 4096, 2, 2, 128]` = `163.577.856 B` (`156,00 MiB` fixos totais mesmo em `1M` de contexto, zero sobrescrita
 *      em ondas de prefill `M <= 2048` e rewind `O(1)` sem cópia em rejeições especulativas `DFlash2 T = 16`);
 *   2) `13` camadas globais `full_attention` (`c % 4 == 3`, `NoPE theta = 0`): pool paginado dinâmico (`16` tokens por
 *      página) em `FP8 OCP E4M3FN` (**`6,50 KiB/token`** -> `131.072` tokens custam exatos **`832,00 MiB`**!) ou `BF16`
 *      (`13,00 KiB/token`);
 * - `glimmer15_preparar_qkv_cache_m16`: aplica `qk_norm` sem escala (`eps = 1e-5`, `* 3.87` em `Q`), `RoPE` NeoX
 *   `theta = 500.000` exclusivamente nas `39` camadas locais (`NoPE` nas `13` globais) e grava `(K, V)` no anel
 *   circular SWA-2048 ou na tabela de páginas do pool global;
 * - `glimmer15_atencao_gqa16_wmma_m16`: atenção FlashAttention-2 online-softmax usando `wmma_f32_16x16x16_bf16_w32`
 *   com **100% de ocupação matricial mesmo em `M = 1`** (as `16` cabeças `Q` de cada cabeça `KV` formam uma matriz
 *   `16 × 128` exata!), fundida no epílogo com a porta `sigmoid(gate_proj)` sem ida e volta extra à VRAM.
 *
 * @package megakernel.native.gfx1151.glimmer15
 * @llmdoc Todos os kernels compilam com `0 B/lane` de Scratch, VGPR e SGPR spill em `gfx1150`, `gfx1151` e `gfx1152`.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

#include "../modelos/muse_glimmer_1_5.h"
#include "auxiliares_g15.h"
#include "gemm_denso_g15.h"

namespace megakernel::glimmer15 {

/** Formato de armazenamento das 13 camadas globais NoPE no pool paginado. */
enum class FormatoKVGlobalGlimmer15 : uint8_t {
    FP8_E4M3 = 0, ///< 6,50 KiB/token nas 13 camadas globais (padrão de produção)
    BF16 = 1,     ///< 13,00 KiB/token nas 13 camadas globais
};

/**
 * Descritor device do cache KV híbrido de uma vaga (`39` anéis locais BF16 + tabela de páginas do pool global).
 *
 * @llmdoc Layout físico:
 *   - `anel_local_bf16`: `[39][ANEL_SWA=4096][2 (K=0, V=1)][2 (KV heads)][128]` em `uint16_t` BF16;
 *   - `pool_global_bytes`: `[max_paginas][13][PAGINA=16][2 (K=0, V=1)][2 (KV heads)][128]` em `uint8_t` (FP8) ou
 *     `uint16_t` (BF16);
 *   - `tabela_paginas_vaga`: `int32_t[max_paginas_vaga]` mapeando `pagina_logica = pos / 16` -> `pagina_fisica`.
 */
struct VisaoKVHibridoG15Dev {
    uint16_t* anel_local_bf16 = nullptr;
    uint8_t* pool_global_bytes = nullptr;
    const int32_t* tabela_paginas_vaga = nullptr;
    uint32_t max_paginas_vaga = 0u;
    FormatoKVGlobalGlimmer15 formato_global = FormatoKVGlobalGlimmer15::FP8_E4M3;
};

/** Calcula o deslocamento linear em elementos (`128` por cabeça) dentro do anel local `[39, 4096, 2, 2, 128]`. */
__host__ __device__ __forceinline__ uint64_t offset_anel_local_g15(
    uint32_t idx_local, uint32_t slot_anel, uint32_t eh_v, uint32_t h_kv) noexcept {
    constexpr uint64_t A = uint64_t(dimensoes_glimmer15::ANEL_SWA);
    constexpr uint64_t D = uint64_t(dimensoes_glimmer15::DIM_CABECA);
    return ((((uint64_t(idx_local) * A + uint64_t(slot_anel)) * 2ull + uint64_t(eh_v)) * 2ull + uint64_t(h_kv)) * D);
}

/** Calcula o deslocamento linear em elementos dentro do pool global `[P, 13, 16, 2, 2, 128]`. */
__host__ __device__ __forceinline__ uint64_t offset_pool_global_g15(
    uint32_t pag_fisica, uint32_t idx_global, uint32_t off_na_pag, uint32_t eh_v, uint32_t h_kv) noexcept {
    constexpr uint64_t G = uint64_t(dimensoes_glimmer15::CAMADAS_GLOBAIS);
    constexpr uint64_t PG = uint64_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);
    constexpr uint64_t D = uint64_t(dimensoes_glimmer15::DIM_CABECA);
    return (((((uint64_t(pag_fisica) * G + uint64_t(idx_global)) * PG + uint64_t(off_na_pag)) * 2ull + uint64_t(eh_v)) * 2ull +
             uint64_t(h_kv)) * D);
}

/**
 * Normaliza `Q` (`qk_norm` sem peso, `eps = 1e-5`, `* 3.87`) e `K` (`qk_norm` sem peso, `eps = 1e-5`), aplica `RoPE`
 * NeoX (`theta = 500.000`) apenas nas `39` camadas locais e grava `(K, V)` no cache híbrido da vaga.
 *
 * @param qkv_gate_in `[M, 8704]` BF16 buffer fundido `[q(4096) | gate(4096) | k(256) | v(256)]`
 * @param q_norm_out `[M, 4096]` BF16 `Q` normalizado, escalado por `3.87` e rotacionado (se local)
 * @param kv visão device do cache KV híbrido
 * @param tokens quantidade `M` de tokens deste passo/bloco
 * @param pos_inicial posição absoluta do token `t = 0` na sequência
 * @param eh_global verdadeiro nas 13 camadas globais (`NoPE` + pool paginado), falso nas 39 locais (`RoPE` + anel SWA)
 * @param idx_subtipo `0..12` se `eh_global`, ou `0..38` se local
 * @return void
 * @llmdoc Grid: `(34, tokens)` (`0..31` = 32 cabeças Q; `32..33` = 2 cabeças KV + gravação V), Block: `(64)` (`1` par
 *   NeoX `(i, i + 64)` por thread, `0 B/lane` spill).
 */
__global__ __launch_bounds__(64, 8)
inline void glimmer15_preparar_qkv_cache_m16(
    const uint16_t* __restrict__ qkv_gate_in,
    uint16_t* __restrict__ q_norm_out,
    VisaoKVHibridoG15Dev kv,
    uint32_t tokens,
    uint32_t pos_inicial,
    bool eh_global,
    uint32_t idx_subtipo
) {
    const uint32_t item = blockIdx.x;  // 0..31 = Q heads, 32..33 = KV heads 0..1
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;  // 0..63 (pares i e i+64 de head_dim=128)
    if (t >= tokens || item >= 34u) return;

    constexpr uint32_t STRIDE_IN = uint32_t(dimensoes_glimmer15::DIM_QKV_GATE);
    constexpr uint32_t OFF_K = uint32_t(dimensoes_glimmer15::DIM_Q + dimensoes_glimmer15::DIM_GATE);
    constexpr uint32_t OFF_V = OFF_K + uint32_t(dimensoes_glimmer15::DIM_KV);

    const uint16_t* base_tok = qkv_gate_in + uint64_t(t) * STRIDE_IN;
    const uint32_t pos_abs = pos_inicial + t;

    const bool eh_q = (item < 32u);
    const uint32_t h_idx = eh_q ? item : (item - 32u);
    const uint16_t* vetor_in = eh_q ? (base_tok + h_idx * 128u) : (base_tok + OFF_K + h_idx * 128u);

    const float x0 = bf16_para_f32_g15(vetor_in[tid]);
    const float x1 = bf16_para_f32_g15(vetor_in[tid + 64u]);
    float s2 = fmaf(x0, x0, x1 * x1);
    s2 = somar_onda32_g15(s2);

    __shared__ float lds_s2[2];
    if ((tid & 31u) == 0u) lds_s2[tid >> 5] = s2;
    __syncthreads();
    const float inv_rms = rsqrtf((lds_s2[0] + lds_s2[1]) * (1.0f / 128.0f) + dimensoes_glimmer15::RMS_NORM_EPS);
    const float ganho = eh_q ? (inv_rms * dimensoes_glimmer15::QK_SCALE_FACTOR) : inv_rms;

    float y0 = x0 * ganho;
    float y1 = x1 * ganho;

    // RoPE NeoX half-split aplicado apenas nas 39 camadas locais SWA-2048 (theta = 500000.0)
    if (!eh_global) {
        const float inv_freq = powf(dimensoes_glimmer15::ROPE_THETA_LOCAL, -float(2u * tid) * (1.0f / 128.0f));
        const float ang = float(pos_abs) * inv_freq;
        const float c = cosf(ang);
        const float s = sinf(ang);
        const float r0 = fmaf(y0, c, -y1 * s);
        const float r1 = fmaf(y1, c,  y0 * s);
        y0 = r0;
        y1 = r1;
    }

    if (eh_q) {
        uint16_t* q_dst = q_norm_out + uint64_t(t) * uint64_t(dimensoes_glimmer15::DIM_Q) + h_idx * 128u;
        q_dst[tid]       = f32_para_bf16_g15(y0);
        q_dst[tid + 64u] = f32_para_bf16_g15(y1);
        return;
    }

    // Grava K (y0, y1) e V (copiado direto de OFF_V) no anel SWA-2048 ou no pool paginado global
    const uint16_t* v_in = base_tok + OFF_V + h_idx * 128u;
    const uint16_t v0_bf16 = v_in[tid];
    const uint16_t v1_bf16 = v_in[tid + 64u];

    if (!eh_global) {
        const uint32_t slot_anel = pos_abs % uint32_t(dimensoes_glimmer15::ANEL_SWA);
        uint16_t* k_dst = kv.anel_local_bf16 + offset_anel_local_g15(idx_subtipo, slot_anel, 0u, h_idx);
        uint16_t* v_dst = kv.anel_local_bf16 + offset_anel_local_g15(idx_subtipo, slot_anel, 1u, h_idx);
        k_dst[tid]       = f32_para_bf16_g15(y0);
        k_dst[tid + 64u] = f32_para_bf16_g15(y1);
        v_dst[tid]       = v0_bf16;
        v_dst[tid + 64u] = v1_bf16;
    } else {
        const uint32_t pag_log = pos_abs / uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);
        const uint32_t off_pag = pos_abs % uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);
        if (pag_log >= kv.max_paginas_vaga) return;
        const int32_t pag_fis = kv.tabela_paginas_vaga[pag_log];
        if (pag_fis < 0) return;
        const uint64_t off_k = offset_pool_global_g15(uint32_t(pag_fis), idx_subtipo, off_pag, 0u, h_idx);
        const uint64_t off_v = offset_pool_global_g15(uint32_t(pag_fis), idx_subtipo, off_pag, 1u, h_idx);
        if (kv.formato_global == FormatoKVGlobalGlimmer15::FP8_E4M3) {
            kv.pool_global_bytes[off_k + tid]       = f32_para_fp8_e4m3_g15(y0);
            kv.pool_global_bytes[off_k + tid + 64u] = f32_para_fp8_e4m3_g15(y1);
            kv.pool_global_bytes[off_v + tid]       = f32_para_fp8_e4m3_g15(bf16_para_f32_g15(v0_bf16));
            kv.pool_global_bytes[off_v + tid + 64u] = f32_para_fp8_e4m3_g15(bf16_para_f32_g15(v1_bf16));
        } else {
            auto* pool_bf16 = reinterpret_cast<uint16_t*>(kv.pool_global_bytes);
            pool_bf16[off_k + tid]       = f32_para_bf16_g15(y0);
            pool_bf16[off_k + tid + 64u] = f32_para_bf16_g15(y1);
            pool_bf16[off_v + tid]       = v0_bf16;
            pool_bf16[off_v + tid + 64u] = v1_bf16;
        }
    }
}

/**
 * Atenção FlashAttention-2 Gated `GQA 16:1` em WMMA `16×16×16` (`100%` de preenchimento do ladrilho WMMA mesmo em `M = 1`!).
 *
 * @param q_norm `[M, 4096]` BF16 consultas já normalizadas (`* 3.87`) e rotacionadas
 * @param qkv_gate_in `[M, 8704]` BF16 usado para ler `gate_proj` em `[4096 .. 8192)` no epílogo fundido
 * @param kv visão device do cache KV híbrido
 * @param attn_gated_out `[M, 4096]` BF16 saída `attn_out * sigmoid(gate)` pronta para `o_proj`
 * @param tokens quantidade `M` de tokens
 * @param pos_inicial posição absoluta do primeiro token `t = 0`
 * @param eh_global verdadeiro nas 13 camadas globais (varre `[0 .. pos_q]`), falso nas 39 locais (varre janela `2048`)
 * @param idx_subtipo `0..12` se `eh_global`, `0..38` se local
 * @return void
 * @llmdoc Grid: `(2, tokens)` (`blockIdx.x = h_kv ∈ {0, 1}`, `blockIdx.y = t ∈ [0, M)`), Block: `(128)` (`4` ondas
 *   `wave32`). As `16` cabeças `Q` associadas a `h_kv` formam `Q_tile[16, 128]`. Cada onda `onda ∈ {0..3}` mantém os
 *   acumuladores `O` de `32` colunas (`2` blocos `16×16` = apenas `16` VGPRs de acumulador!), garantindo `< 72` VGPRs
 *   totais e **`0 B/lane` de spill** em `gfx1150`, `gfx1151` e `gfx1152`.
 */
__global__ __launch_bounds__(128, 4)
inline void glimmer15_atencao_gqa16_wmma_m16(
    const uint16_t* __restrict__ q_norm,
    const uint16_t* __restrict__ qkv_gate_in,
    VisaoKVHibridoG15Dev kv,
    uint16_t* __restrict__ attn_gated_out,
    uint32_t tokens,
    uint32_t pos_inicial,
    bool eh_global,
    uint32_t idx_subtipo
) {
    const uint32_t h_kv = blockIdx.x;  // 0 ou 1
    const uint32_t t = blockIdx.y;     // 0 .. tokens-1
    if (h_kv >= 2u || t >= tokens) return;

    const uint32_t tid = threadIdx.x;       // 0..127
    const uint32_t onda = tid >> 5;         // 0..3 (cada onda é dona das colunas [onda*32 .. onda*32+31] de O[16, 128])
    const uint32_t lane = tid & 31u;        // 0..31
    const uint32_t lane16 = lane & 15u;     // 0..15
    const uint32_t metade = lane >> 4;      // 0..1

    const uint32_t pos_q = pos_inicial + t;
    const uint32_t kv_ini = (!eh_global && pos_q >= uint32_t(dimensoes_glimmer15::JANELA_SWA))
        ? (pos_q + 1u - uint32_t(dimensoes_glimmer15::JANELA_SWA))
        : 0u;
    const uint32_t kv_fim = pos_q + 1u;  // exclusivo

    __shared__ uint16_t lds_q[16][130];
    __shared__ uint16_t lds_kv[16][130];
    __shared__ uint16_t lds_p[16][18];
    __shared__ float lds_s[16][18];
    __shared__ float lds_m[16];
    __shared__ float lds_l[16];
    __shared__ float lds_reescala[16];

    // Carrega Q[16, 128] das 16 cabeças Q pertencentes a h_kv (16 * 128 = 2048 BF16 = 16 BF16 por thread)
    const uint16_t* q_base = q_norm + uint64_t(t) * uint64_t(dimensoes_glimmer15::DIM_Q) + h_kv * 16u * 128u;
    for (uint32_t idx = tid; idx < 2048u; idx += 128u) {
        lds_q[idx >> 7][idx & 127u] = q_base[idx];
    }
    if (tid < 16u) {
        lds_m[tid] = -INFINITY;
        lds_l[tid] = 0.0f;
    }
    __syncthreads();

    // Cada onda acumula 2 subtiles 16x16 de O[16, 128]: col_d0 = onda*32, col_d1 = onda*32 + 16
    v8f32_g15 acc_o0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32_g15 acc_o1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t s0 = kv_ini; s0 < kv_fim; s0 += 16u) {
        // 1) Carrega K_tile[16, 128] em lds_kv (128 threads: 16 elementos por thread = linha r = tid >> 3, col = (tid & 7)*16)
        {
            const uint32_t r = tid >> 3;           // 0..15
            const uint32_t c0 = (tid & 7u) * 16u;  // 0, 16, ..., 112
            const uint32_t pos_k = s0 + r;
            if (pos_k < kv_fim) {
                if (!eh_global) {
                    const uint32_t slot = pos_k % uint32_t(dimensoes_glimmer15::ANEL_SWA);
                    const uint16_t* k_src = kv.anel_local_bf16 + offset_anel_local_g15(idx_subtipo, slot, 0u, h_kv) + c0;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 16u; ++j) lds_kv[r][c0 + j] = k_src[j];
                } else {
                    const uint32_t pag_log = pos_k / uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);
                    const uint32_t off_pag = pos_k % uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);
                    const int32_t pag_fis = (pag_log < kv.max_paginas_vaga) ? kv.tabela_paginas_vaga[pag_log] : -1;
                    if (pag_fis >= 0) {
                        const uint64_t off_k = offset_pool_global_g15(uint32_t(pag_fis), idx_subtipo, off_pag, 0u, h_kv) + c0;
                        if (kv.formato_global == FormatoKVGlobalGlimmer15::FP8_E4M3) {
                            #pragma unroll
                            for (uint32_t j = 0u; j < 16u; ++j) {
                                lds_kv[r][c0 + j] = f32_para_bf16_g15(fp8_e4m3_para_f32_g15(kv.pool_global_bytes[off_k + j]));
                            }
                        } else {
                            const auto* pool_bf16 = reinterpret_cast<const uint16_t*>(kv.pool_global_bytes);
                            #pragma unroll
                            for (uint32_t j = 0u; j < 16u; ++j) lds_kv[r][c0 + j] = pool_bf16[off_k + j];
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t j = 0u; j < 16u; ++j) lds_kv[r][c0 + j] = 0u;
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 16u; ++j) lds_kv[r][c0 + j] = 0u;
            }
        }
        __syncthreads();

        // 2) Onda 0 calcula S[16, 16] = Q[16, 128] @ K_tile[16, 128]^T em 8 instruções WMMA 16x16x16 (100% cheio!)
        if (onda == 0u) {
            v8f32_g15 acc_s = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint32_t k0 = 0u; k0 < 128u; k0 += 16u) {
                v16bf16_g15 fa;
                v16bf16_g15 fb;
                #pragma unroll
                for (uint32_t j = 0u; j < 16u; ++j) {
                    fa[j] = static_cast<short>(lds_q[lane16][k0 + j]);
                    fb[j] = static_cast<short>(lds_kv[lane16][k0 + j]);
                }
                acc_s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa, fb, acc_s);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t q_row = uint32_t(2 * i) + metade;
                const uint32_t kv_col = lane16;
                const bool valido = (s0 + kv_col) < kv_fim;
                lds_s[q_row][kv_col] = valido ? (acc_s[i] * dimensoes_glimmer15::ESCALA_ATENCAO) : -INFINITY;
            }
        }
        __syncthreads();

        // 3) Primeiras 16 threads atualizam online-softmax de cada uma das 16 cabeças Q do grupo GQA 16:1
        if (tid < 16u) {
            const float m_ant = lds_m[tid];
            float m_novo = m_ant;
            #pragma unroll
            for (uint32_t c = 0u; c < 16u; ++c) {
                const float sc = lds_s[tid][c];
                if (sc > m_novo) m_novo = sc;
            }
            const float reesc = (m_ant == -INFINITY) ? 0.0f : expf(m_ant - m_novo);
            float l_soma = lds_l[tid] * reesc;
            #pragma unroll
            for (uint32_t c = 0u; c < 16u; ++c) {
                const float sc = lds_s[tid][c];
                const float p = (sc == -INFINITY) ? 0.0f : expf(sc - m_novo);
                l_soma += p;
                lds_p[tid][c] = f32_para_bf16_g15(p);
            }
            lds_m[tid] = m_novo;
            lds_l[tid] = l_soma;
            lds_reescala[tid] = reesc;
        }

        // Enquanto tid < 16 termina lds_p, não sobrescrevemos lds_kv antes da barreira: barreira única e limpa!
        __syncthreads();

        // Carrega V_tile[16, 128] em lds_kv na forma transposta B^T para WMMA:
        // Queremos P[16, 16] @ V[16, 128], logo cada subtile d_col[16] precisa de B_T[col_d, k_step] = V[k_step, col_d]!
        // Armazenamos V[k_step, col_d] em lds_kv[k_step][col_d] e montamos fb[j] = lds_kv[j][col_base + lane16]!
        {
            const uint32_t r = tid >> 3;           // 0..15 (k_step)
            const uint32_t c0 = (tid & 7u) * 16u;  // 0..112 (col_d)
            const uint32_t pos_v = s0 + r;
            if (pos_v < kv_fim) {
                if (!eh_global) {
                    const uint32_t slot = pos_v % uint32_t(dimensoes_glimmer15::ANEL_SWA);
                    const uint16_t* v_src = kv.anel_local_bf16 + offset_anel_local_g15(idx_subtipo, slot, 1u, h_kv) + c0;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 16u; ++j) lds_kv[r][c0 + j] = v_src[j];
                } else {
                    const uint32_t pag_log = pos_v / uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);
                    const uint32_t off_pag = pos_v % uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);
                    const int32_t pag_fis = (pag_log < kv.max_paginas_vaga) ? kv.tabela_paginas_vaga[pag_log] : -1;
                    if (pag_fis >= 0) {
                        const uint64_t off_v = offset_pool_global_g15(uint32_t(pag_fis), idx_subtipo, off_pag, 1u, h_kv) + c0;
                        if (kv.formato_global == FormatoKVGlobalGlimmer15::FP8_E4M3) {
                            #pragma unroll
                            for (uint32_t j = 0u; j < 16u; ++j) {
                                lds_kv[r][c0 + j] = f32_para_bf16_g15(fp8_e4m3_para_f32_g15(kv.pool_global_bytes[off_v + j]));
                            }
                        } else {
                            const auto* pool_bf16 = reinterpret_cast<const uint16_t*>(kv.pool_global_bytes);
                            #pragma unroll
                            for (uint32_t j = 0u; j < 16u; ++j) lds_kv[r][c0 + j] = pool_bf16[off_v + j];
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t j = 0u; j < 16u; ++j) lds_kv[r][c0 + j] = 0u;
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 16u; ++j) lds_kv[r][c0 + j] = 0u;
            }
        }
        __syncthreads();

        // 4) Re-escala acumuladores O da onda e acumula P[16, 16] @ V[16, 32_da_onda] via 2 instruções WMMA 16x16x16!
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float r_q = lds_reescala[uint32_t(2 * i) + metade];
            acc_o0[i] *= r_q;
            acc_o1[i] *= r_q;
        }
        v16bf16_g15 fp;
        v16bf16_g15 fv0;
        v16bf16_g15 fv1;
        const uint32_t col_d0 = onda * 32u + lane16;
        const uint32_t col_d1 = onda * 32u + 16u + lane16;
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            fp[j]  = static_cast<short>(lds_p[lane16][j]);
            fv0[j] = static_cast<short>(lds_kv[j][col_d0]);
            fv1[j] = static_cast<short>(lds_kv[j][col_d1]);
        }
        acc_o0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fp, fv0, acc_o0);
        acc_o1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fp, fv1, acc_o1);
        __syncthreads();
    }

    // 5) Epílogo fundido: normaliza por lds_l[q16] e aplica porta sigmoid(gate_proj) direto na saída [M, 4096]!
    const uint16_t* gate_tok = qkv_gate_in + uint64_t(t) * uint64_t(dimensoes_glimmer15::DIM_QKV_GATE) +
                               uint64_t(dimensoes_glimmer15::DIM_Q) + h_kv * 16u * 128u;
    uint16_t* out_tok = attn_gated_out + uint64_t(t) * uint64_t(dimensoes_glimmer15::DIM_Q) + h_kv * 16u * 128u;

    const uint32_t d0 = onda * 32u + lane16;
    const uint32_t d1 = onda * 32u + 16u + lane16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t q16 = uint32_t(2 * i) + metade;
        const float inv_l = (lds_l[q16] > 0.0f) ? (1.0f / lds_l[q16]) : 0.0f;

        const float g0 = bf16_para_f32_g15(gate_tok[q16 * 128u + d0]);
        const float g1 = bf16_para_f32_g15(gate_tok[q16 * 128u + d1]);
        const float sig0 = 1.0f / (1.0f + expf(-g0));
        const float sig1 = 1.0f / (1.0f + expf(-g1));

        out_tok[q16 * 128u + d0] = f32_para_bf16_g15((acc_o0[i] * inv_l) * sig0);
        out_tok[q16 * 128u + d1] = f32_para_bf16_g15((acc_o1[i] * inv_l) * sig1);
    }
}

}  // namespace megakernel::glimmer15
