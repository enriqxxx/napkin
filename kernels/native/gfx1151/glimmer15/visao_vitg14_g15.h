/**
 * Kernels e executor HIP nativos RDNA 3.5 (`gfx1150`, `gfx1151`, `gfx1152`) para o Perception Encoder `ViT-G/14`
 * (`50` camadas, `hidden = 1536`, `inter = 8960`, `16` cabeças × `96`, `patch = 14`, `temporal = 2`, `merge 2×2`
 * `1536 -> 6144 -> 4096 -> 4096 -> 6656` + `perception_emb_norm`) do Muse Glimmer 1.5 (`30B`).
 *
 * Responsabilidades:
 * - ler e validar os `809` tensores BF16 do shard `torre_visao.safetensors` extraído de `meta-models/Muse-Glimmer-1.5-30B`;
 * - implementar fielmente `MuseGlimmerVisionModel` + `MuseGlimmerVisionAdapter` + `vision_projection` +
 *   `perception_emb_norm` de `modeling_muse_glimmer.py`:
 *   1) `patch_embedding` (`[N_p, 1176] -> [N_p, 1536]`, sem bias) + interpolação bilinear `align_corners=False`,
 *      `padding_mode="zeros"` sobre `position_embedding_table [32, 32, 1536]` com `use_ij_pos_encoding = true` (`y = h / grade_h`, `x = w / grade_w`) e `ln_pre`;
 *   2) `RoPE 2D` axial (`theta = 10000.0`, `head_dim = 96`, `spatial_dim = 48`, offset `+1` nas coordenadas `(h+1, w+1)`);
 *   3) `50` camadas ViT (`37` `window_attention` em janelas `32×32` + `13` `full_attention` nas camadas `c % 4 == 3`
 *      e `c == 49`), com `LayerNorm` `1e-5` (peso + bias), `q/k/v/proj` com bias e `MLP` (`fc1` + `GELU` + `fc2`);
 *   4) `ln_post` (`LayerNorm` `1e-5`) + `pixel_shuffle` `2×2` (`[4 * L_tok, 1536] -> [L_tok, 6144]`);
 *   5) `vision_adapter` (`GELU(fc2(GELU(fc1(x))))`, `6144 -> 4096 -> 4096`) + `vision_projection` (`4096 -> 6656`) +
 *      `perception_emb_norm` (`RMSNorm` sem escala, `eps = 1e-5`).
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
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../../../host_win/json_minimo.h"
#include "../modelos/muse_glimmer_1_5.h"
#include "auxiliares_g15.h"
#include "gemm_denso_g15.h"

namespace megakernel::glimmer15 {

/** CRC-32 IEEE-802.3 para conferência da seção compartilhada de pixels visuais. */
inline uint32_t crc32_pixels_glimmer15(const void* dados, size_t bytes) noexcept {
    const auto* p = static_cast<const uint8_t*>(dados);
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < bytes; ++i) {
        crc ^= uint32_t(p[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t m = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & m);
        }
    }
    return ~crc;
}

/** Ponteiros BF16 de uma camada `0..49` da torre `ViT-G/14`. */
struct PesosCamadaViTG15GPU {
    const uint16_t* norm1_w = nullptr;   ///< [1536]
    const uint16_t* norm1_b = nullptr;   ///< [1536]
    const uint16_t* q_w = nullptr;       ///< [1536, 1536]
    const uint16_t* q_b = nullptr;       ///< [1536]
    const uint16_t* k_w = nullptr;       ///< [1536, 1536]
    const uint16_t* k_b = nullptr;       ///< [1536]
    const uint16_t* v_w = nullptr;       ///< [1536, 1536]
    const uint16_t* v_b = nullptr;       ///< [1536]
    const uint16_t* proj_w = nullptr;    ///< [1536, 1536]
    const uint16_t* proj_b = nullptr;    ///< [1536]
    const uint16_t* norm2_w = nullptr;   ///< [1536]
    const uint16_t* norm2_b = nullptr;   ///< [1536]
    const uint16_t* fc1_w = nullptr;     ///< [8960, 1536]
    const uint16_t* fc1_b = nullptr;     ///< [8960]
    const uint16_t* fc2_w = nullptr;     ///< [1536, 8960]
    const uint16_t* fc2_b = nullptr;     ///< [1536]
};

/** `nn.LayerNorm` exata (`mean` + `var`, `eps = 1e-5`, peso + bias) sobre vetores `[N, 1536]` BF16. */
__global__ __launch_bounds__(256, 4)
inline void vitg15_layernorm_1536(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ peso,
    const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ y,
    uint32_t n_linhas,
    float eps
) {
    const uint32_t r = blockIdx.x;
    if (r >= n_linhas) return;
    constexpr uint32_t D = uint32_t(dimensoes_glimmer15::VISAO_OCULTO);  // 1536 = 6 * 256
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    const uint16_t* src = x + uint64_t(r) * D;
    float vals[6];
    float soma = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        const float v = bf16_para_f32_g15(src[tid + uint32_t(k) * 256u]);
        vals[k] = v;
        soma += v;
    }
    soma = somar_onda32_g15(soma);
    __shared__ float lds[8];
    if (lane == 0u) lds[onda] = soma;
    __syncthreads();
    if (onda == 0u) {
        float t = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) t += __shfl_xor(t, off, 32);
        if (lane == 0u) lds[0] = t * (1.0f / float(D));
    }
    __syncthreads();
    const float media = lds[0];

    float var = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        const float d = vals[k] - media;
        var = fmaf(d, d, var);
    }
    var = somar_onda32_g15(var);
    if (lane == 0u) lds[onda] = var;
    __syncthreads();
    if (onda == 0u) {
        float t = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) t += __shfl_xor(t, off, 32);
        if (lane == 0u) lds[0] = rsqrtf(t * (1.0f / float(D)) + eps);
    }
    __syncthreads();
    const float inv_std = lds[0];

    uint16_t* dst = y + uint64_t(r) * D;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        const uint32_t c = tid + uint32_t(k) * 256u;
        const float n = (vals[k] - media) * inv_std;
        const float out = fmaf(n, bf16_para_f32_g15(peso[c]), bf16_para_f32_g15(bias[c]));
        dst[c] = f32_para_bf16_g15(out);
    }
}

/**
 * GEMM WMMA BF16 `[M, K] @ [N, K]^T + bias (+ residual) (+ GELU)` para a torre `ViT-G/14` (suporta `K` qualquer como `1176`).
 *
 * @llmdoc Grid: `((N + 31) / 32, (M + 31) / 32)`, Block: `(128)` (`4` ondas `wave32`, `< 72` VGPRs, `0 B/lane` spill).
 */
__global__ __launch_bounds__(128, 4)
inline void vitg15_gemm_bf16_epilogo(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ Y,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    bool somar_residual,
    bool aplicar_gelu
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t metade = lane >> 4;
    const uint32_t wm_sub = (onda >> 1) * 16u;
    const uint32_t wn_sub = (onda & 1u) * 16u;

    const uint32_t base_m = blockIdx.y * 32u;
    const uint32_t base_n = blockIdx.x * 32u;
    if (base_m >= M || base_n >= N) return;

    __shared__ uint16_t lds_x[32][18];
    __shared__ uint16_t lds_w[32][18];

    v8f32_g15 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t k0 = 0u; k0 < K; k0 += 16u) {
        // 128 threads carregam 32 x 16 = 512 elementos (4 por thread)
        for (uint32_t idx = tid; idx < 512u; idx += 128u) {
            const uint32_t r = idx >> 4;
            const uint32_t c = idx & 15u;
            lds_x[r][c] = ((base_m + r) < M && (k0 + c) < K) ? X[uint64_t(base_m + r) * K + k0 + c] : 0u;
            lds_w[r][c] = ((base_n + r) < N && (k0 + c) < K) ? W[uint64_t(base_n + r) * K + k0 + c] : 0u;
        }
        __syncthreads();

        v16bf16_g15 fa;
        v16bf16_g15 fb;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            fa[j] = static_cast<short>(lds_x[wm_sub + lane16][j]);
            fb[j] = static_cast<short>(lds_w[wn_sub + lane16][j]);
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa, fb, acc);
        __syncthreads();
    }

    const uint32_t col_n = base_n + wn_sub + lane16;
    if (col_n >= N) return;
    const float b_val = (bias != nullptr) ? bf16_para_f32_g15(bias[col_n]) : 0.0f;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t row_m = base_m + wm_sub + uint32_t(2 * i) + metade;
        if (row_m < M) {
            float v = acc[i] + b_val;
            if (aplicar_gelu) {
                // GELU exata via erff: 0.5 * x * (1 + erf(x / sqrt(2)))
                v = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
            }
            uint16_t* dst = Y + uint64_t(row_m) * N + col_n;
            if (somar_residual) v += bf16_para_f32_g15(*dst);
            *dst = f32_para_bf16_g15(v);
        }
    }
}

/**
 * Soma o embedding posicional bilinear `F.grid_sample(align_corners=False, padding_mode="zeros")` sobre `32 × 32`
 * (`use_ij_pos_encoding = true` do Muse Glimmer 1.5: patch `(h, w)` consulta `(y = h / grade_h, x = w / grade_w)`).
 */
__global__ __launch_bounds__(256, 4)
inline void vitg15_somar_pos_bilinear(
    uint16_t* __restrict__ emb,
    const uint16_t* __restrict__ tab_pos,
    uint32_t grade_t,
    uint32_t grade_h,
    uint32_t grade_w
) {
    const uint32_t p = blockIdx.x;
    const uint32_t total = grade_t * grade_h * grade_w;
    if (p >= total) return;

    const uint32_t hw = p % (grade_h * grade_w);
    const uint32_t h = hw / grade_w;
    const uint32_t w = hw % grade_w;

    constexpr float G = float(dimensoes_glimmer15::VISAO_POS_LADO);  // 32.0
    // Muse Glimmer 1.5 (`vision_config.use_ij_pos_encoding = true`): `grid_sample` (`align_corners = False`) sobre `[1, D, 32, 32]`
    // usa `H_out = grade_h` (eixo y -> linha `y0 * 32`) e `W_out = grade_w` (eixo x -> coluna `+ x0`).
    const float fx = ((float(w) + 0.5f) / float(grade_w)) * G - 0.5f;
    const float fy = ((float(h) + 0.5f) / float(grade_h)) * G - 0.5f;

    const int x0 = static_cast<int>(floorf(fx));
    const int y0 = static_cast<int>(floorf(fy));
    const int x1 = x0 + 1;
    const int y1 = y0 + 1;
    const float wx1 = fx - float(x0);
    const float wy1 = fy - float(y0);
    const float wx0 = 1.0f - wx1;
    const float wy0 = 1.0f - wy1;

    constexpr uint32_t D = uint32_t(dimensoes_glimmer15::VISAO_OCULTO);
    uint16_t* dst = emb + uint64_t(p) * D;
    for (uint32_t d = threadIdx.x; d < D; d += 256u) {
        float pos_v = 0.0f;
        if (y0 >= 0 && y0 < 32 && x0 >= 0 && x0 < 32)
            pos_v += (wy0 * wx0) * bf16_para_f32_g15(tab_pos[uint64_t(y0 * 32 + x0) * D + d]);
        if (y0 >= 0 && y0 < 32 && x1 >= 0 && x1 < 32)
            pos_v += (wy0 * wx1) * bf16_para_f32_g15(tab_pos[uint64_t(y0 * 32 + x1) * D + d]);
        if (y1 >= 0 && y1 < 32 && x0 >= 0 && x0 < 32)
            pos_v += (wy1 * wx0) * bf16_para_f32_g15(tab_pos[uint64_t(y1 * 32 + x0) * D + d]);
        if (y1 >= 0 && y1 < 32 && x1 >= 0 && x1 < 32)
            pos_v += (wy1 * wx1) * bf16_para_f32_g15(tab_pos[uint64_t(y1 * 32 + x1) * D + d]);
        dst[d] = f32_para_bf16_g15(bf16_para_f32_g15(dst[d]) + pos_v);
    }
}

/**
 * Aplica `RoPE 2D` axial (`theta = 10000.0`, `head_dim = 96`, `spatial_dim = 48`) com offset `+1` (`modeling_muse_glimmer.py:806`).
 *
 * @llmdoc Grid: `(n_patches, 16)`, Block: `(48)` (`0..23` = `h` coord `w+1` ou `h+1` após `.flip(-1) + 1`: em
 *   `get_vision_position_ids` `(h, w).flip(-1) + 1` -> col 0 = `w + 1`, col 1 = `h + 1`!).
 */
__global__ __launch_bounds__(64, 8)
inline void vitg15_rope2d_axial_96(
    uint16_t* __restrict__ q,
    uint16_t* __restrict__ k,
    uint32_t grade_t,
    uint32_t grade_h,
    uint32_t grade_w
) {
    const uint32_t p = blockIdx.x;
    const uint32_t cab = blockIdx.y;
    const uint32_t par = threadIdx.x;  // 0..47 (metade 0..47 gira contra 48..95 em rotate_half!)
    const uint32_t total = grade_t * grade_h * grade_w;
    if (p >= total || cab >= 16u || par >= 48u) return;

    const uint32_t hw = p % (grade_h * grade_w);
    const uint32_t h = hw / grade_w;
    const uint32_t w = hw % grade_w;

    // position_ids = get_vision_position_ids(...).flip(-1) + 1 -> [w + 1, h + 1];
    // spatial_dim = 48 -> inv_freq tem 24 frequências (0, 2, ..., 46) / 48:
    // indices 0..23 usam coord0 = w + 1, indices 24..47 usam coord1 = h + 1!
    const bool eh_segunda = (par >= 24u);
    const uint32_t j = eh_segunda ? (par - 24u) : par;  // 0..23
    const float coord = float(eh_segunda ? (h + 1u) : (w + 1u));
    const float inv_freq = powf(dimensoes_glimmer15::VISAO_ROPE_THETA, -float(2u * j) / 48.0f);
    const float ang = coord * inv_freq;
    const float c = cosf(ang);
    const float s = sinf(ang);

    const uint64_t base = (uint64_t(p) * 16ull + cab) * 96ull;
    const float q0 = bf16_para_f32_g15(q[base + par]);
    const float q1 = bf16_para_f32_g15(q[base + par + 48u]);
    q[base + par]       = f32_para_bf16_g15(fmaf(q0, c, -q1 * s));
    q[base + par + 48u] = f32_para_bf16_g15(fmaf(q1, c,  q0 * s));

    const float k0 = bf16_para_f32_g15(k[base + par]);
    const float k1 = bf16_para_f32_g15(k[base + par + 48u]);
    k[base + par]       = f32_para_bf16_g15(fmaf(k0, c, -k1 * s));
    k[base + par + 48u] = f32_para_bf16_g15(fmaf(k1, c,  k0 * s));
}

/**
 * Atenção bidirecional online-softmax da torre `ViT-G/14` (`16` cabeças × `96`), suportando tanto `window_attention`
 * (janelas espaciais `32 × 32` dentro de cada frame) quanto `full_attention` (frame completo).
 *
 * @llmdoc Grid: `(16, n_patches)`, Block: `(32)` (`1` onda `wave32` por `(patch, cabeca)`, `3` dims/lane = `96`, `0 B/lane` spill).
 */
__global__ __launch_bounds__(32, 8)
inline void vitg15_atencao_bidir_96(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    uint16_t* __restrict__ out,
    uint32_t grade_t,
    uint32_t grade_h,
    uint32_t grade_w,
    bool janela_32x32
) {
    const uint32_t cab = blockIdx.x;
    const uint32_t p = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t total = grade_t * grade_h * grade_w;
    if (cab >= 16u || p >= total) return;

    const uint32_t area = grade_h * grade_w;
    const uint32_t f_idx = p / area;
    const uint32_t hw = p % area;
    const uint32_t ph = hw / grade_w;
    const uint32_t pw = hw % grade_w;

    const uint32_t h_ini = janela_32x32 ? ((ph / 32u) * 32u) : 0u;
    const uint32_t h_fim = janela_32x32 ? min(grade_h, h_ini + 32u) : grade_h;
    const uint32_t w_ini = janela_32x32 ? ((pw / 32u) * 32u) : 0u;
    const uint32_t w_fim = janela_32x32 ? min(grade_w, w_ini + 32u) : grade_w;

    const uint16_t* q_vec = q + (uint64_t(p) * 16ull + cab) * 96ull;
    const float q0 = bf16_para_f32_g15(q_vec[lane]);
    const float q1 = bf16_para_f32_g15(q_vec[lane + 32u]);
    const float q2 = bf16_para_f32_g15(q_vec[lane + 64u]);
    constexpr float ESC = 0.10206207261596575f;  // 1 / sqrt(96)

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;

    for (uint32_t ih = h_ini; ih < h_fim; ++ih) {
        for (uint32_t iw = w_ini; iw < w_fim; ++iw) {
            const uint32_t pk = f_idx * area + ih * grade_w + iw;
            const uint16_t* k_vec = k + (uint64_t(pk) * 16ull + cab) * 96ull;
            float dot = q0 * bf16_para_f32_g15(k_vec[lane]) +
                        q1 * bf16_para_f32_g15(k_vec[lane + 32u]) +
                        q2 * bf16_para_f32_g15(k_vec[lane + 64u]);
            dot = somar_onda32_g15(dot) * ESC;

            const float m_novo = (dot > m_max) ? dot : m_max;
            const float reesc = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_novo);
            const float peso = expf(dot - m_novo);
            l_sum = l_sum * reesc + peso;
            m_max = m_novo;

            const uint16_t* v_vec = v + (uint64_t(pk) * 16ull + cab) * 96ull;
            o0 = fmaf(peso, bf16_para_f32_g15(v_vec[lane]),        o0 * reesc);
            o1 = fmaf(peso, bf16_para_f32_g15(v_vec[lane + 32u]),  o1 * reesc);
            o2 = fmaf(peso, bf16_para_f32_g15(v_vec[lane + 64u]),  o2 * reesc);
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint16_t* dst = out + (uint64_t(p) * 16ull + cab) * 96ull;
    dst[lane]       = f32_para_bf16_g15(o0 * inv_l);
    dst[lane + 32u] = f32_para_bf16_g15(o1 * inv_l);
    dst[lane + 64u] = f32_para_bf16_g15(o2 * inv_l);
}

/**
 * `pixel_shuffle` `2 × 2` exato de `MuseGlimmerVisionModel.pixel_shuffle` (`modeling_muse_glimmer.py:783`):
 * agrupa cada bloco espacial `2 × 2` em `view(-1, 4, 1536).permute(0, 2, 1).reshape(-1, 6144)`!
 * Note o `.permute(0, 2, 1)`: para cada canal `d ∈ [0..1535]`, os 4 sub-patches `(0,0), (0,1), (1,0), (1,1)` ficam
 * adjacentes em `[d * 4 + 0 .. d * 4 + 3]`!
 */
__global__ __launch_bounds__(256, 4)
inline void vitg15_pixel_shuffle_2x2(
    const uint16_t* __restrict__ entrada,
    uint16_t* __restrict__ saida,
    uint32_t grade_t,
    uint32_t grade_h,
    uint32_t grade_w
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t hm = grade_h / 2u;
    const uint32_t wm = grade_w / 2u;
    const uint32_t total_tok = grade_t * hm * wm;
    if (tok >= total_tok) return;

    const uint32_t f_idx = tok / (hm * wm);
    const uint32_t rem = tok % (hm * wm);
    const uint32_t mh = rem / wm;
    const uint32_t mw = rem % wm;
    const uint32_t area = grade_h * grade_w;

    const uint32_t p00 = f_idx * area + (2u * mh) * grade_w + (2u * mw);
    const uint32_t p01 = p00 + 1u;
    const uint32_t p10 = p00 + grade_w;
    const uint32_t p11 = p10 + 1u;

    constexpr uint32_t D = uint32_t(dimensoes_glimmer15::VISAO_OCULTO);
    uint16_t* dst = saida + uint64_t(tok) * (4ull * D);
    for (uint32_t d = threadIdx.x; d < D; d += 256u) {
        dst[4u * d + 0u] = entrada[uint64_t(p00) * D + d];
        dst[4u * d + 1u] = entrada[uint64_t(p01) * D + d];
        dst[4u * d + 2u] = entrada[uint64_t(p10) * D + d];
        dst[4u * d + 3u] = entrada[uint64_t(p11) * D + d];
    }
}

/**
 * Carregador RAII e executor HIP completo do Perception Encoder `ViT-G/14` (`809` tensores BF16).
 *
 * @llmdoc Carregado sob demanda quando `torre_visao=` e `imagem_linhas_max > 0` são informados ao motor.
 */
class ExecutorTorreViTG14HIP {
public:
    /**
     * Carrega `torre_visao.safetensors` (`809` tensores BF16) e aloca os buffers scratch para até `max_tokens_visao`.
     *
     * @param caminho_safetensors caminho do shard `torre_visao.safetensors`
     * @param max_tokens_visao máximo de tokens visuais fundidos (`4 * max_tokens_visao` patches)
     */
    ExecutorTorreViTG14HIP(const std::filesystem::path& caminho_safetensors, uint32_t max_tokens_visao)
        : max_tokens_visao_(max_tokens_visao) {
        if (max_tokens_visao_ == 0u) {
            throw std::invalid_argument("ViT-G/14: max_tokens_visao must be positive");
        }
        try {
            carregar_pesos_(caminho_safetensors);
            alocar_scratch_();
        } catch (...) {
            liberar_();
            throw;
        }
    }

    ExecutorTorreViTG14HIP(const ExecutorTorreViTG14HIP&) = delete;
    ExecutorTorreViTG14HIP& operator=(const ExecutorTorreViTG14HIP&) = delete;
    ~ExecutorTorreViTG14HIP() { liberar_(); }

    /**
     * Codifica uma imagem ou clipe de vídeo (`pixels_bf16` `[4 * h_m * w_m * t_f, 1176]`) em `[t_f * h_m * w_m, 6656]` BF16.
     *
     * @param pixels_host vetor BF16 `[n_patches, 1176]`
     * @param grade_t quadros temporais (`>= 1`, cada unidade representa `2` frames pelo `temporal_patch_size = 2`)
     * @param h_m altura em tokens pós-merge (`grade_h = 2 * h_m`)
     * @param w_m largura em tokens pós-merge (`grade_w = 2 * w_m`)
     * @param dst_emb_dev ponteiro device `[grade_t * h_m * w_m, 6656]` BF16
     * @param stream stream HIP
     */
    void executar(const std::vector<uint16_t>& pixels_host,
                  uint32_t grade_t,
                  uint32_t h_m,
                  uint32_t w_m,
                  uint16_t* dst_emb_dev,
                  hipStream_t stream) {
        const uint32_t n_tok = grade_t * h_m * w_m;
        const uint32_t grade_h = 2u * h_m;
        const uint32_t grade_w = 2u * w_m;
        const uint32_t n_patches = grade_t * grade_h * grade_w;
        if (n_tok == 0u || n_tok > max_tokens_visao_) {
            throw std::runtime_error("ViT-G/14: image token count exceeds configured imagem_linhas_max");
        }
        const size_t esp_elem = size_t(n_patches) * size_t(dimensoes_glimmer15::VISAO_ENTRADA_PATCH);
        if (pixels_host.size() != esp_elem) {
            throw std::runtime_error("ViT-G/14: pixel buffer element count mismatch");
        }

        exigir_hip_(hipMemcpyAsync(buf_pixels_, pixels_host.data(), esp_elem * sizeof(uint16_t),
                                   hipMemcpyHostToDevice, stream),
                    "ViT-G/14 H2D pixels");

        constexpr uint32_t D = uint32_t(dimensoes_glimmer15::VISAO_OCULTO);         // 1536
        constexpr uint32_t I = uint32_t(dimensoes_glimmer15::VISAO_INTERMEDIARIO);  // 8960
        constexpr uint32_t K_IN = uint32_t(dimensoes_glimmer15::VISAO_ENTRADA_PATCH); // 1176

        // 1) Patch embedding + position interpolation + ln_pre
        lancar_gemm_(buf_pixels_, patch_emb_w_, nullptr, buf_x_, n_patches, D, K_IN, false, false, stream);
        hipLaunchKernelGGL(vitg15_somar_pos_bilinear, dim3(n_patches), dim3(256u), 0u, stream,
                           buf_x_, pos_emb_tab_, grade_t, grade_h, grade_w);
        hipLaunchKernelGGL(vitg15_layernorm_1536, dim3(n_patches), dim3(256u), 0u, stream,
                           buf_x_, ln_pre_w_, ln_pre_b_, buf_x_, n_patches, dimensoes_glimmer15::VISAO_LN_EPS);

        // 2) 50 camadas ViT-G/14 (37 window_attention 32x32 + 13 full_attention)
        for (int c = 0; c < dimensoes_glimmer15::VISAO_CAMADAS; ++c) {
            const auto& L = camadas_[size_t(c)];
            hipLaunchKernelGGL(vitg15_layernorm_1536, dim3(n_patches), dim3(256u), 0u, stream,
                               buf_x_, L.norm1_w, L.norm1_b, buf_norm_, n_patches, dimensoes_glimmer15::VISAO_LN_EPS);
            lancar_gemm_(buf_norm_, L.q_w, L.q_b, buf_q_, n_patches, D, D, false, false, stream);
            lancar_gemm_(buf_norm_, L.k_w, L.k_b, buf_k_, n_patches, D, D, false, false, stream);
            lancar_gemm_(buf_norm_, L.v_w, L.v_b, buf_v_, n_patches, D, D, false, false, stream);
            hipLaunchKernelGGL(vitg15_rope2d_axial_96, dim3(n_patches, 16u), dim3(48u), 0u, stream,
                               buf_q_, buf_k_, grade_t, grade_h, grade_w);
            const bool janela = !dimensoes_glimmer15::eh_camada_visao_global(c);
            hipLaunchKernelGGL(vitg15_atencao_bidir_96, dim3(16u, n_patches), dim3(32u), 0u, stream,
                               buf_q_, buf_k_, buf_v_, buf_attn_, grade_t, grade_h, grade_w, janela);
            lancar_gemm_(buf_attn_, L.proj_w, L.proj_b, buf_x_, n_patches, D, D, true, false, stream);

            hipLaunchKernelGGL(vitg15_layernorm_1536, dim3(n_patches), dim3(256u), 0u, stream,
                               buf_x_, L.norm2_w, L.norm2_b, buf_norm_, n_patches, dimensoes_glimmer15::VISAO_LN_EPS);
            lancar_gemm_(buf_norm_, L.fc1_w, L.fc1_b, buf_mlp_, n_patches, I, D, false, true, stream);
            lancar_gemm_(buf_mlp_, L.fc2_w, L.fc2_b, buf_x_, n_patches, D, I, true, false, stream);
        }

        // 3) ln_post + pixel_shuffle 2x2 -> [n_tok, 6144]
        hipLaunchKernelGGL(vitg15_layernorm_1536, dim3(n_patches), dim3(256u), 0u, stream,
                           buf_x_, ln_post_w_, ln_post_b_, buf_norm_, n_patches, dimensoes_glimmer15::VISAO_LN_EPS);
        hipLaunchKernelGGL(vitg15_pixel_shuffle_2x2, dim3(n_tok), dim3(256u), 0u, stream,
                           buf_norm_, buf_merged_, grade_t, grade_h, grade_w);

        // 4) vision_adapter (6144 -> 4096 GELU -> 4096 GELU) + vision_projection (4096 -> 6656) + perception_emb_norm
        lancar_gemm_(buf_merged_, adapter_fc1_w_, nullptr, buf_adapt1_, n_tok, 4096u, 6144u, false, true, stream);
        lancar_gemm_(buf_adapt1_, adapter_fc2_w_, nullptr, buf_adapt2_, n_tok, 4096u, 4096u, false, true, stream);
        lancar_gemm_(buf_adapt2_, vision_proj_w_, nullptr, dst_emb_dev, n_tok,
                     uint32_t(dimensoes_glimmer15::OCULTO), 4096u, false, false, stream);
        hipLaunchKernelGGL(glimmer15_rmsnorm_final_m16, dim3(n_tok), dim3(256u), 0u, stream,
                           dst_emb_dev, static_cast<const uint16_t*>(nullptr), dst_emb_dev, n_tok,
                           uint32_t(dimensoes_glimmer15::OCULTO), dimensoes_glimmer15::RMS_NORM_EPS);
        exigir_hip_(hipGetLastError(), "ViT-G/14 kernel launch");
        exigir_hip_(hipStreamSynchronize(stream), "ViT-G/14 stream sync");
    }

private:
    uint32_t max_tokens_visao_ = 0u;
    uint8_t* banco_pesos_dev_ = nullptr;
    uint64_t bytes_pesos_ = 0ull;

    const uint16_t* patch_emb_w_ = nullptr;
    const uint16_t* pos_emb_tab_ = nullptr;
    const uint16_t* ln_pre_w_ = nullptr;
    const uint16_t* ln_pre_b_ = nullptr;
    const uint16_t* ln_post_w_ = nullptr;
    const uint16_t* ln_post_b_ = nullptr;
    const uint16_t* adapter_fc1_w_ = nullptr;
    const uint16_t* adapter_fc2_w_ = nullptr;
    const uint16_t* vision_proj_w_ = nullptr;
    std::array<PesosCamadaViTG15GPU, dimensoes_glimmer15::VISAO_CAMADAS> camadas_{};

    uint16_t* buf_pixels_ = nullptr;
    uint16_t* buf_x_ = nullptr;
    uint16_t* buf_norm_ = nullptr;
    uint16_t* buf_q_ = nullptr;
    uint16_t* buf_k_ = nullptr;
    uint16_t* buf_v_ = nullptr;
    uint16_t* buf_attn_ = nullptr;
    uint16_t* buf_mlp_ = nullptr;
    uint16_t* buf_merged_ = nullptr;
    uint16_t* buf_adapt1_ = nullptr;
    uint16_t* buf_adapt2_ = nullptr;

    static void exigir_hip_(hipError_t err, const char* onde) {
        if (err != hipSuccess) {
            throw std::runtime_error(std::string(onde) + ": " + hipGetErrorString(err));
        }
    }

    static void lancar_gemm_(const uint16_t* X, const uint16_t* W, const uint16_t* bias, uint16_t* Y,
                             uint32_t M, uint32_t N, uint32_t K, bool res, bool gelu, hipStream_t st) {
        const dim3 grade((N + 31u) / 32u, (M + 31u) / 32u);
        hipLaunchKernelGGL(vitg15_gemm_bf16_epilogo, grade, dim3(128u), 0u, st,
                           X, W, bias, Y, M, N, K, res, gelu);
    }

    void carregar_pesos_(const std::filesystem::path& caminho) {
        std::ifstream f(caminho, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("ViT-G/14: failed to open vision shard: " + caminho.string());
        const uint64_t tam_arq = static_cast<uint64_t>(f.tellg());
        if (tam_arq < 16ull) throw std::runtime_error("ViT-G/14: truncated safetensors file");
        f.seekg(0);
        uint64_t tam_cab = 0ull;
        f.read(reinterpret_cast<char*>(&tam_cab), 8);
        if (tam_cab == 0ull || tam_cab > (64ull << 20) || 8ull + tam_cab > tam_arq) {
            throw std::runtime_error("ViT-G/14: invalid safetensors header length");
        }
        std::string cab_txt(static_cast<size_t>(tam_cab), '\0');
        f.read(cab_txt.data(), static_cast<std::streamsize>(tam_cab));
        const auto raiz = host_win::json::analisar(cab_txt);
        if (raiz.tipo != host_win::json::Valor::Tipo::OBJETO) {
            throw std::runtime_error("ViT-G/14: safetensors header root must be a JSON object");
        }

        struct MetaT { uint64_t ini; uint64_t bytes; std::vector<int64_t> shape; };
        std::unordered_map<std::string, MetaT> mapa;
        const uint64_t base_dados = 8ull + tam_cab;
        uint64_t max_fim = 0ull;

        for (size_t idx = 0u; idx < raiz.chaves.size(); ++idx) {
            const auto& nome = raiz.chaves[idx];
            const auto& val = raiz.valores[idx];
            if (nome == "__metadata__") continue;
            if (val["dtype"].str() != "BF16") {
                throw std::runtime_error("ViT-G/14: expected BF16 tensor in vision shard: " + nome);
            }
            std::vector<int64_t> sh;
            uint64_t elem = 1ull;
            for (const auto& d : val["shape"].lista) {
                sh.push_back(d.inteiro());
                elem *= static_cast<uint64_t>(d.inteiro());
            }
            const auto& offs = val["data_offsets"].lista;
            if (offs.size() != 2u) {
                throw std::runtime_error("ViT-G/14: invalid data_offsets for tensor " + nome);
            }
            const uint64_t ini = static_cast<uint64_t>(offs[0].inteiro());
            const uint64_t fim = static_cast<uint64_t>(offs[1].inteiro());
            if (fim < ini || fim - ini != elem * 2ull || base_dados + fim > tam_arq) {
                throw std::runtime_error("ViT-G/14: corrupted offsets/shape for tensor " + nome);
            }
            if (fim > max_fim) max_fim = fim;
            mapa.emplace(nome, MetaT{ini, fim - ini, std::move(sh)});
        }

        if (int(mapa.size()) != dimensoes_glimmer15::TENSORES_VISAO_BF16) {
            throw std::runtime_error("ViT-G/14: expected 809 vision tensors, got " + std::to_string(mapa.size()));
        }

        bytes_pesos_ = max_fim;
        exigir_hip_(hipMalloc(reinterpret_cast<void**>(&banco_pesos_dev_), bytes_pesos_), "ViT-G/14 hipMalloc weights");

        // Copia em janelas de 32 MiB para não duplicar 3,5 GiB na RAM
        constexpr uint64_t JANELA = 32ull << 20;
        std::vector<uint8_t> buf(static_cast<size_t>(std::min<uint64_t>(JANELA, bytes_pesos_)));
        f.seekg(static_cast<std::streamoff>(base_dados));
        uint64_t lidos = 0ull;
        while (lidos < bytes_pesos_) {
            const uint64_t n = std::min<uint64_t>(JANELA, bytes_pesos_ - lidos);
            if (!f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n))) {
                throw std::runtime_error("ViT-G/14: unexpected EOF reading vision weights");
            }
            exigir_hip_(hipMemcpy(banco_pesos_dev_ + lidos, buf.data(), static_cast<size_t>(n), hipMemcpyHostToDevice),
                        "ViT-G/14 H2D weights");
            lidos += n;
        }

        auto exigir_ptr = [&](const std::string& chave, std::initializer_list<int64_t> sh_esp) -> const uint16_t* {
            auto it = mapa.find(chave);
            if (it == mapa.end()) throw std::runtime_error("ViT-G/14: missing required tensor " + chave);
            if (it->second.shape.size() != sh_esp.size() ||
                !std::equal(sh_esp.begin(), sh_esp.end(), it->second.shape.begin())) {
                throw std::runtime_error("ViT-G/14: shape mismatch for tensor " + chave);
            }
            return reinterpret_cast<const uint16_t*>(banco_pesos_dev_ + it->second.ini);
        };

        patch_emb_w_ = exigir_ptr("model.vision_tower.patch_embedder.patch_embedding.weight", {1536, 1176});
        pos_emb_tab_ = exigir_ptr("model.vision_tower.patch_embedder.position_embedding_table.weight", {1024, 1536});
        ln_pre_w_    = exigir_ptr("model.vision_tower.ln_pre.weight", {1536});
        ln_pre_b_    = exigir_ptr("model.vision_tower.ln_pre.bias", {1536});
        ln_post_w_   = exigir_ptr("model.vision_tower.ln_post.weight", {1536});
        ln_post_b_   = exigir_ptr("model.vision_tower.ln_post.bias", {1536});
        adapter_fc1_w_ = exigir_ptr("model.vision_adapter.fc1.weight", {4096, 6144});
        adapter_fc2_w_ = exigir_ptr("model.vision_adapter.fc2.weight", {4096, 4096});
        vision_proj_w_ = exigir_ptr("model.vision_projection.weight", {6656, 4096});

        for (int c = 0; c < dimensoes_glimmer15::VISAO_CAMADAS; ++c) {
            const std::string pfx = "model.vision_tower.layers." + std::to_string(c) + ".";
            auto& L = camadas_[size_t(c)];
            L.norm1_w = exigir_ptr(pfx + "norm1.weight", {1536});
            L.norm1_b = exigir_ptr(pfx + "norm1.bias", {1536});
            L.q_w     = exigir_ptr(pfx + "attn.q_proj.weight", {1536, 1536});
            L.q_b     = exigir_ptr(pfx + "attn.q_proj.bias", {1536});
            L.k_w     = exigir_ptr(pfx + "attn.k_proj.weight", {1536, 1536});
            L.k_b     = exigir_ptr(pfx + "attn.k_proj.bias", {1536});
            L.v_w     = exigir_ptr(pfx + "attn.v_proj.weight", {1536, 1536});
            L.v_b     = exigir_ptr(pfx + "attn.v_proj.bias", {1536});
            L.proj_w  = exigir_ptr(pfx + "attn.proj.weight", {1536, 1536});
            L.proj_b  = exigir_ptr(pfx + "attn.proj.bias", {1536});
            L.norm2_w = exigir_ptr(pfx + "norm2.weight", {1536});
            L.norm2_b = exigir_ptr(pfx + "norm2.bias", {1536});
            L.fc1_w   = exigir_ptr(pfx + "mlp.fc1.weight", {8960, 1536});
            L.fc1_b   = exigir_ptr(pfx + "mlp.fc1.bias", {8960});
            L.fc2_w   = exigir_ptr(pfx + "mlp.fc2.weight", {1536, 8960});
            L.fc2_b   = exigir_ptr(pfx + "mlp.fc2.bias", {1536});
        }
    }

    void alocar_scratch_() {
        const size_t max_p = size_t(max_tokens_visao_) * 4u;
        exigir_hip_(hipMalloc(reinterpret_cast<void**>(&buf_pixels_), max_p * 1176u * 2u), "ViT buf_pixels");
        exigir_hip_(hipMalloc(reinterpret_cast<void**>(&buf_x_), max_p * 1536u * 2u), "ViT buf_x");
        exigir_hip_(hipMalloc(reinterpret_cast<void**>(&buf_norm_), max_p * 1536u * 2u), "ViT buf_norm");
        exigir_hip_(hipMalloc(reinterpret_cast<void**>(&buf_q_), max_p * 1536u * 2u), "ViT buf_q");
        exigir_hip_(hipMalloc(reinterpret_cast<void**>(&buf_k_), max_p * 1536u * 2u), "ViT buf_k");
        exigir_hip_(hipMalloc(reinterpret_cast<void**>(&buf_v_), max_p * 1536u * 2u), "ViT buf_v");
        exigir_hip_(hipMalloc(reinterpret_cast<void**>(&buf_attn_), max_p * 1536u * 2u), "ViT buf_attn");
        exigir_hip_(hipMalloc(reinterpret_cast<void**>(&buf_mlp_), max_p * 8960u * 2u), "ViT buf_mlp");
        exigir_hip_(hipMalloc(reinterpret_cast<void**>(&buf_merged_), size_t(max_tokens_visao_) * 6144u * 2u), "ViT buf_merged");
        exigir_hip_(hipMalloc(reinterpret_cast<void**>(&buf_adapt1_), size_t(max_tokens_visao_) * 4096u * 2u), "ViT buf_adapt1");
        exigir_hip_(hipMalloc(reinterpret_cast<void**>(&buf_adapt2_), size_t(max_tokens_visao_) * 4096u * 2u), "ViT buf_adapt2");
    }

    void liberar_() noexcept {
        auto lib = [](auto*& p) noexcept {
            if (p != nullptr) { (void)hipFree(const_cast<void*>(static_cast<const void*>(p))); p = nullptr; }
        };
        lib(buf_adapt2_);
        lib(buf_adapt1_);
        lib(buf_merged_);
        lib(buf_mlp_);
        lib(buf_attn_);
        lib(buf_v_);
        lib(buf_k_);
        lib(buf_q_);
        lib(buf_norm_);
        lib(buf_x_);
        lib(buf_pixels_);
        lib(banco_pesos_dev_);
    }
};

}  // namespace megakernel::glimmer15
