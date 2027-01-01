/**
 * Primitivas numéricas e kernels elementares RDNA 3.5 (`gfx1150`, `gfx1151`, `gfx1152`) do Muse Glimmer 1.5 (`30B`).
 *
 * Responsabilidades:
 * - conversões sem perda / IEEE RNE entre `BF16`, `FP16`, `FP32`, `INT8 QAT` e `FP8 OCP E4M3FN` (`0 B/lane` spill);
 * - reduções intra-onda `wave32` (`somar_onda32_g15`, `max_onda32_g15`) e função monotônica exata do softcap final
 *   `f(z) = 20.0f * tanhf(z * (MULTIPLICADOR_SAIDA / 20.0f))`;
 * - `glimmer15_embedding_norm_m16`: gather de `embed_tokens` (`BF16`, `INT8` ou `Int8-6b-Patch` lossless) com injeção
 *   opcional de embeddings visuais (`ViT-G/14`) e aplicação exata de `MuseGlimmerTextNormedEmbedding` (`with_scale=false`,
 *   `eps = 1e-5`);
 * - `glimmer15_rmsnorm_centrada_m16`: `MuseGlimmerTextCenteredRMSNorm` (`(1 + w) * x * rsqrt(mean(x^2) + eps)`) para
 *   `input_layernorm` e `pre_feedforward_layernorm`;
 * - `glimmer15_post_norm_residual_m16`: `MuseGlimmerTextCenteredRMSNorm` pós-subcamada (`eps = 1e-8`) fundida com soma
 *   residual e captura zero-copy opcional dos 5 taps `[1, 13, 25, 37, 49]` do proponente `DFlash2 T = 16`;
 * - `glimmer15_rmsnorm_final_m16`: `MuseGlimmerRMSNorm` não-centrada (`w * x * rsqrt(mean(x^2) + 1e-5)`) para `norm` final;
 * - `glimmer15_swiglu_m16`: ativação fundida `SiLU(gate) * up` para a FFN densa `19.968`.
 *
 * @package megakernel.native.gfx1151.glimmer15
 * @llmdoc Todos os kernels usam `__launch_bounds__(256, 4)` com zero arrays dinâmicos em pilha, compilando sem spill
 *   (`0 B/lane`) nos 3 alvos RDNA 3.5 (`gfx1150`, `gfx1151`, `gfx1152`).
 */
#pragma once

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

#include "../modelos/muse_glimmer_1_5.h"
#include "int8_6b_patch_g15.h"

namespace megakernel::glimmer15 {

/** Converte `BF16` (`uint16_t`) em `FP32` exato em host ou device. */
__host__ __device__ __forceinline__ float bf16_para_f32_g15(uint16_t b) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(uint32_t(b) << 16);
#else
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    __builtin_memcpy(&f, &u, sizeof(float));
    return f;
#endif
}

/** Arredonda `FP32` para `BF16` (`uint16_t`) segundo IEEE round-to-nearest-even (RNE). */
__host__ __device__ __forceinline__ uint16_t f32_para_bf16_g15(float f) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t u = __float_as_uint(f);
#else
    uint32_t u = 0u;
    __builtin_memcpy(&u, &f, sizeof(uint32_t));
#endif
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t(0x7FC0u);
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

/** Empacota dois `BF16` em uma palavra `uint32_t`. */
__host__ __device__ __forceinline__ uint32_t empacotar_bf16x2_g15(uint16_t lo, uint16_t hi) noexcept {
    return uint32_t(lo) | (uint32_t(hi) << 16);
}

/**
 * Converte `FP16` (`uint16_t` IEEE-754 binary16) em `FP32` exato em host ou device.
 *
 * @param h palavra de `16` bits em formato IEEE-754 binary16
 * @return float valor `FP32` exato correspondente (preservando subnormais, `±0`, `±Inf` e `NaN`)
 * @throws Não lança (`noexcept`).
 * @llmdoc Em device RDNA 3.5 emite `v_cvt_f32_f16_e32` de `1` ciclo; em host executa reconstrução IEEE-754 sem LUT.
 */
__host__ __device__ __forceinline__ float fp16_para_f32_g15(uint16_t h) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<float>(__builtin_bit_cast(_Float16, h));
#else
    const uint32_t s = uint32_t(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t bits = 0u;
    if (e == 0u) {
        if (m == 0u) {
            bits = s;
        } else {
            const float v = static_cast<float>(m) * (1.0f / 16777216.0f);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | ((m != 0u ? (m | 0x0200u) : 0u) << 13);
    } else {
        bits = s | ((e + (127u - 15u)) << 23) | (m << 13);
    }
    float out = 0.0f;
    __builtin_memcpy(&out, &bits, sizeof(float));
    return out;
#endif
}

/**
 * Arredonda `FP32` para `FP16` (`uint16_t` IEEE-754 binary16) segundo round-to-nearest-even (RTNE) em host ou device.
 *
 * @param v valor `FP32` de entrada
 * @return uint16_t bits IEEE-754 binary16 arredondados com RTNE
 * @throws Não lança (`noexcept`).
 * @llmdoc Em device RDNA 3.5 emite `v_cvt_f16_f32_e32` (RTNE nativo); em host trata subnormais, ties-to-even, overflow e `NaN`.
 */
__host__ __device__ __forceinline__ uint16_t f32_para_fp16_g15(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(uint16_t, static_cast<_Float16>(v));
#else
    uint32_t u = 0u;
    __builtin_memcpy(&u, &v, sizeof(uint32_t));
    const uint32_t s = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) return static_cast<uint16_t>(s | 0x7E00u);
    if (abs_u >= 0x477FF000u) return static_cast<uint16_t>(s | 0x7C00u);
    if (abs_u < 0x33000000u) return static_cast<uint16_t>(s);
    if (abs_u < 0x38800000u) {
        const uint32_t mant = (abs_u & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift_bits = 126u - (abs_u >> 23);
        uint32_t q = mant >> shift_bits;
        const uint32_t rem = mant & ((1u << shift_bits) - 1u);
        const uint32_t half_bit = 1u << (shift_bits - 1u);
        if (rem > half_bit || (rem == half_bit && (q & 1u))) ++q;
        return static_cast<uint16_t>(s | q);
    }
    const uint32_t e_f16 = (abs_u >> 23) - 112u;
    const uint32_t m_f32 = abs_u & 0x007FFFFFu;
    uint32_t q = (e_f16 << 10) | (m_f32 >> 13);
    const uint32_t rem = m_f32 & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) ++q;
    return static_cast<uint16_t>(s | q);
#endif
}

/**
 * Calcula a escala dinâmica por token `scale_x = fp16(max(amax / 127.0f, 2^-24))` da receita QAT `INT4w × INT8a`.
 *
 * @param amax máximo valor absoluto `max_k |x_k|` do token (ou `NaN`/`Inf` se houver entrada não-finita)
 * @return float escala arredondada a `FP16` promovida a `FP32` (`NAN` se `!isfinite(amax)`)
 * @throws Não lança (`noexcept`).
 * @llmdoc Reproduz bit a bit `torch.clamp(amax / 127.0, min=2**-24).to(torch.float16).float()` de `qat_quantization_spec.json`.
 */
__host__ __device__ __forceinline__ float arredondar_escala_fp16_qat_g15(float amax) noexcept {
    if (!isfinite(amax)) return NAN;
    constexpr float PISO_QAT = 1.0f / 16777216.0f;  // 2^-24 exato (menor subnormal positivo FP16)
    const float bruto = fmaxf(amax / 127.0f, PISO_QAT);
    return fp16_para_f32_g15(f32_para_fp16_g15(bruto));
}

/**
 * Quantiza uma ativação escalar `xf` para `int8_t` simétrico `[-127, +127]` segundo `rtne(xf / scale_x)` da receita QAT.
 *
 * @param xf valor `FP32` da ativação
 * @param scale_x escala `FP16->FP32` do token calculada por `arredondar_escala_fp16_qat_g15`
 * @return int8_t inteiro quantizado em `[-127, +127]` (`0` quando `xf` ou `scale_x` não for finito)
 * @throws Não lança (`noexcept`).
 * @llmdoc Usa `__builtin_rintf` (`v_rndne_f32_e32`) no device e `nearbyintf` no host sem conversão indefinida em `NaN`.
 */
__host__ __device__ __forceinline__ int8_t quantizar_escalar_qat_int8_g15(float xf, float scale_x) noexcept {
    if (!isfinite(xf) || !isfinite(scale_x)) return 0;
#if defined(__HIP_DEVICE_COMPILE__)
    const float qf = __builtin_rintf(xf / scale_x);
#else
    const float qf = nearbyintf(xf / scale_x);
#endif
    if (qf <= -127.0f) return static_cast<int8_t>(-127);
    if (qf >= 127.0f) return static_cast<int8_t>(127);
    return static_cast<int8_t>(static_cast<int32_t>(qf));
}

/**
 * Empacota quatro inteiros `int8_t` em uma palavra `uint32_t` little-endian sem poluição por extensão de sinal.
 *
 * @param q0 byte `0` (`bits 0..7`)
 * @param q1 byte `1` (`bits 8..15`)
 * @param q2 byte `2` (`bits 16..23`)
 * @param q3 byte `3` (`bits 24..31`)
 * @return uint32_t pacote pronto para `__builtin_amdgcn_sudot4` ou `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`
 * @throws Não lança (`noexcept`).
 * @llmdoc Converte via `uint8_t` antes do deslocamento para evitar overwrite dos bytes superiores quando `q_i < 0`.
 */
__host__ __device__ __forceinline__ uint32_t empacotar_i8x4_u32_g15(
    int8_t q0,
    int8_t q1,
    int8_t q2,
    int8_t q3
) noexcept {
    return uint32_t(static_cast<uint8_t>(q0)) |
           (uint32_t(static_cast<uint8_t>(q1)) << 8) |
           (uint32_t(static_cast<uint8_t>(q2)) << 16) |
           (uint32_t(static_cast<uint8_t>(q3)) << 24);
}

/**
 * Converte byte `FP8 OCP E4M3FN` (`1` sinal, `4` expoente bias `7`, `3` mantissa, máx `448.0`) em `FP32` exato.
 *
 * @param c código `uint8_t` em `FP8 E4M3FN`
 * @return float valor `FP32` correspondente (`0x7F`/`0xFF` -> `NaN`)
 */
__host__ __device__ __forceinline__ float fp8_e4m3_para_f32_g15(uint8_t c) noexcept {
    const uint32_t sinal = uint32_t(c & 0x80u) << 24;
    const uint32_t exp = (c >> 3) & 0x0Fu;
    const uint32_t man = c & 0x07u;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (man == 0u) {
            bits = sinal;
        } else {
            // Subnormal E4M3: (-1)^s * 2^-6 * (man / 8) = (-1)^s * man * 2^-9
            float val = float(man) * (1.0f / 512.0f);
            return (c & 0x80u) ? -val : val;
        }
    } else if (exp == 15u && man == 7u) {
        bits = sinal | 0x7FC00000u;
    } else {
        bits = sinal | ((exp + (127u - 7u)) << 23) | (man << 20);
    }
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(bits);
#else
    float out = 0.0f;
    __builtin_memcpy(&out, &bits, sizeof(float));
    return out;
#endif
}

/**
 * Quantiza `FP32` para `FP8 OCP E4M3FN` com saturação em `±448.0f` e arredondamento RNE.
 *
 * @param v valor `FP32`
 * @return uint8_t código `FP8 E4M3FN`
 */
__host__ __device__ __forceinline__ uint8_t f32_para_fp8_e4m3_g15(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t u = __float_as_uint(v);
#else
    uint32_t u = 0u;
    __builtin_memcpy(&u, &v, sizeof(uint32_t));
#endif
    const uint8_t sinal = static_cast<uint8_t>((u >> 24) & 0x80u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) return uint8_t(sinal | 0x7Fu);  // NaN
    float av = fabsf(v);
    if (av >= 448.0f) return uint8_t(sinal | 0x7Eu);         // ±448.0 saturado
    if (av < (1.0f / 1024.0f)) return sinal;                 // abaixo de meio subnormal mínimo (2^-10)
    if (av < (1.0f / 64.0f)) {
        // Faixa subnormal: múltiplo de 2^-9 = 1/512 com RNE
        const float esc = av * 512.0f;
        int m = static_cast<int>(esc);
        const float frac = esc - float(m);
        if (frac > 0.5f || (frac == 0.5f && (m & 1))) ++m;
        if (m >= 8) return uint8_t(sinal | 0x08u);
        return uint8_t(sinal | uint8_t(m));
    }
    int exp_f32 = int((abs_u >> 23) & 0xFFu) - 127;
    uint32_t man_f32 = abs_u & 0x7FFFFFu;
    int exp_fp8 = exp_f32 + 7;
    const uint32_t resto = man_f32 & 0xFFFFFu;
    uint32_t man_fp8 = man_f32 >> 20;
    if (resto > 0x80000u || (resto == 0x80000u && (man_fp8 & 1u))) {
        ++man_fp8;
        if (man_fp8 == 8u) {
            man_fp8 = 0u;
            ++exp_fp8;
        }
    }
    if (exp_fp8 > 15 || (exp_fp8 == 15 && man_fp8 >= 7u)) return uint8_t(sinal | 0x7Eu);
    return uint8_t(sinal | uint8_t((exp_fp8 << 3) | int(man_fp8)));
}

/**
 * Aplica o pré-escalonamento `output_multiplier = 1/sqrt(26)` e o softcap final `20 * tanh(z * mult / 20)` do Muse Glimmer 1.5.
 *
 * @param z_bruto produto interno linear bruto `<h_norm, w_vocab>`
 * @return float logit exato pós-softcap em `(-20, +20)`
 * @llmdoc Como `MULTIPLICADOR_SAIDA / SOFTCAP_LOGIT_FINAL > 0` e `tanh` é estritamente crescente em `R`,
 *   `argmax_i softcap_logit_g15(z_i) == argmax_i z_i` (`δ = 0`).
 */
__host__ __device__ __forceinline__ float softcap_logit_g15(float z_bruto) noexcept {
    constexpr float FATOR = dimensoes_glimmer15::MULTIPLICADOR_SAIDA / dimensoes_glimmer15::SOFTCAP_LOGIT_FINAL;
    return dimensoes_glimmer15::SOFTCAP_LOGIT_FINAL * tanhf(z_bruto * FATOR);
}

/** Redução de soma intra-onda `wave32`. */
__device__ __forceinline__ float somar_onda32_g15(float v) noexcept {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

/** Redução de máximo intra-onda `wave32`. */
__device__ __forceinline__ float max_onda32_g15(float v) noexcept {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float o = __shfl_xor(v, off, 32);
        v = (o > v) ? o : v;
    }
    return v;
}

/**
 * Barreira intra-CTA restrita exclusivamente à LDS (`s_waitcnt lgkmcnt(0)` + `s_barrier`), preservando leituras
 * globais `VMEM` (`vmcnt`) em voo no modo WGP (`gfx1150`, `gfx1151`, `gfx1152`).
 *
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Substitui `__syncthreads()` quando a sincronização entre ondas do CTA envolve apenas leituras e escritas em LDS.
 */
__device__ __forceinline__ void barreira_lds_g15() noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
#else
    __syncthreads();
#endif
}

/**
 * Extrai um peso `int8_t` arbitrário de um banco `INT8` linear ou `Int8-6b-Patch` lossless (`0 ULP`).
 *
 * @param ptr_dados ponteiro para `int8_t[N, K]` ou banco `Int8-6b-Patch`
 * @param eh_6b verdadeiro quando `ptr_dados` aponta para `CabecalhoBancoInt8Fixo6bPatch`
 * @param vis_6b visão pré-aberta de `Int8-6b-Patch`
 * @param linha índice da linha (`0..N-1`)
 * @param col índice da coluna (`0..K-1`, múltiplo de 16 no acesso vetorial abaixo)
 * @param out16 recebe `16` bytes `int8_t` consecutivos a partir de `(linha, col)`
 */
__device__ __forceinline__ void ler_16_int8_g15(
    const uint8_t* __restrict__ ptr_dados,
    bool eh_6b,
    const p6b_g15::VisaoInt8Fixo6bPatch& vis_6b,
    uint32_t linha,
    uint32_t col,
    int8_t (&out16)[16]
) noexcept {
    if (!eh_6b) {
        const uint4 v = *reinterpret_cast<const uint4*>(
            ptr_dados + uint64_t(linha) * uint64_t(vis_6b.colunas) + uint64_t(col));
        __builtin_memcpy(out16, &v, 16u);
        return;
    }
    const uint64_t idx_elem = uint64_t(linha) * uint64_t(vis_6b.colunas) + uint64_t(col);
    const uint64_t idx_pac16 = idx_elem >> 4;
    const uint32_t* p3 = vis_6b.base6b_u32 + idx_pac16 * 3ull;
    const uint32_t w0 = p3[0];
    const uint32_t w1 = p3[1];
    const uint32_t w2 = p3[2];

    uint8_t b[16];
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        b[i]      = uint8_t(int8_t(int32_t(w0 << (26 - 6 * i)) >> 26));
        b[5 + i]  = uint8_t(int8_t(int32_t(w1 << (26 - 6 * i)) >> 26));
        b[10 + i] = uint8_t(int8_t(int32_t(w2 << (26 - 6 * i)) >> 26));
    }
    const uint32_t u15 = ((w0 >> 30) & 3u) | (((w1 >> 30) & 3u) << 2) | (((w2 >> 30) & 3u) << 4);
    b[15] = uint8_t(int8_t(int32_t(u15 << 26) >> 26));

    // Aplica patches esparsos de 1 B do grupo de 64 pesos correspondente:
    const uint64_t grp64 = idx_elem >> 6;
    const uint32_t sub16_no_grp = uint32_t((idx_pac16) & 3ull) << 4;
    const uint64_t sb512 = grp64 >> 3;
    const uint32_t g_em_sb = uint32_t(grp64 & 7ull);
    const uint32_t base_sb = vis_6b.sb_ptr[sb512];
    const uint32_t fim_sb = vis_6b.sb_ptr[sb512 + 1ull];
    const uint64_t marcos = vis_6b.sb_marcos[sb512];
    const uint32_t ini_g = (g_em_sb == 0u) ? base_sb : (base_sb + uint32_t((marcos >> (9u * (g_em_sb - 1u))) & 0x1FFull));
    const uint32_t fim_g = (g_em_sb == 7u) ? fim_sb  : (base_sb + uint32_t((marcos >> (9u * g_em_sb)) & 0x1FFull));
    for (uint32_t p = ini_g; p < fim_g; ++p) {
        const uint8_t cod = vis_6b.patch1b[p];
        const uint32_t col6 = uint32_t(cod >> 2);
        if (col6 >= sub16_no_grp && col6 < sub16_no_grp + 16u) {
            const uint32_t k = col6 - sub16_no_grp;
            b[k] = uint8_t((b[k] & 0x3Fu) | ((cod & 3u) << 6));
        }
    }
    __builtin_memcpy(out16, b, 16u);
}

/**
 * Gather de embeddings (`BF16`, `INT8` ou `Int8-6b-Patch`) + injeção multimodal + `embed_norm` sem peso (`eps = 1e-5`).
 *
 * @param emb_bf16 tabela `embed_tokens` em BF16 `[202048, 6656]` (ou `nullptr` quando armazenada em INT8/6b-Patch)
 * @param emb_int8 tabela `embed_tokens` em INT8 ou `Int8-6b-Patch`
 * @param emb_escala escalas por linha `float[202048]` quando `emb_bf16 == nullptr`
 * @param tokens_ids `[M]` IDs dos tokens (`[0, 202048)`)
 * @param saida `[M, 6656]` BF16 saída normalizada pronta para a camada 0
 * @param tokens quantidade `M` de tokens
 * @param aplicar_embed_norm verdadeiro no tronco (`MuseGlimmerTextNormedEmbedding`), falso na entrada bruta do DFlash2
 * @param emb_visao `[L_vis, 6656]` BF16 embeddings visuais já normalizados por `perception_emb_norm` (opcional)
 * @param visao_idx `[M]` índice `>= 0` em `emb_visao` para slots `<|patch|>`/`<|video|>`, ou `-1` para texto
 * @return void
 * @llmdoc Grid: `(tokens)`, Block: `(256)` (`26` elementos BF16 por thread = `6656` exato, `0 B/lane` spill).
 */
__global__ __launch_bounds__(256, 4)
inline void glimmer15_embedding_norm_m16(
    const uint16_t* __restrict__ emb_bf16,
    const uint8_t* __restrict__ emb_int8,
    const float* __restrict__ emb_escala,
    const int32_t* __restrict__ tokens_ids,
    uint16_t* __restrict__ saida,
    uint32_t tokens,
    bool aplicar_embed_norm,
    const uint16_t* __restrict__ emb_visao = nullptr,
    const int32_t* __restrict__ visao_idx = nullptr
) {
    const uint32_t t = blockIdx.x;
    if (t >= tokens) return;
    constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;
    uint16_t* dst = saida + uint64_t(t) * H;

    const int32_t v_idx = (emb_visao != nullptr && visao_idx != nullptr) ? visao_idx[t] : -1;
    if (v_idx >= 0) {
        // Embeddings visuais já passaram por perception_emb_norm no final de get_image_features.
        const uint16_t* src_v = emb_visao + uint64_t(uint32_t(v_idx)) * H;
        for (uint32_t d = tid; d < H; d += 256u) {
            dst[d] = src_v[d];
        }
        return;
    }

    const int32_t tok = tokens_ids[t];
    if (tok < 0 || tok >= dimensoes_glimmer15::VOCABULARIO) {
        for (uint32_t d = tid; d < H; d += 256u) dst[d] = uint16_t(0x7FC0u);
        return;
    }

    const bool eh_6b = (emb_bf16 == nullptr) && p6b_g15::eh_banco_int8_6b_patch(emb_int8);
    p6b_g15::VisaoInt8Fixo6bPatch vis_6b{};
    if (emb_bf16 == nullptr) {
        if (eh_6b) {
            vis_6b = p6b_g15::abrir_visao_int8_6b_patch(emb_int8);
        } else {
            vis_6b.colunas = H;
        }
    }
    const float esc_linha = (emb_bf16 == nullptr) ? emb_escala[uint32_t(tok)] : 1.0f;

    float s2 = 0.0f;
    if (emb_bf16 != nullptr) {
        const uint16_t* src = emb_bf16 + uint64_t(uint32_t(tok)) * H;
        for (uint32_t d = tid; d < H; d += 256u) {
            const float x = bf16_para_f32_g15(src[d]);
            s2 = fmaf(x, x, s2);
            dst[d] = src[d];
        }
    } else {
        // 6656 / 16 = 416 pacotes de 16 elementos por linha
        for (uint32_t p16 = tid; p16 < (H / 16u); p16 += 256u) {
            int8_t q16[16];
            ler_16_int8_g15(emb_int8, eh_6b, vis_6b, uint32_t(tok), p16 * 16u, q16);
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const float x = float(q16[k]) * esc_linha;
                s2 = fmaf(x, x, s2);
                dst[p16 * 16u + uint32_t(k)] = f32_para_bf16_g15(x);
            }
        }
    }

    if (!aplicar_embed_norm) return;

    s2 = somar_onda32_g15(s2);
    __shared__ float lds[8];
    if (lane == 0u) lds[onda] = s2;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) lds[0] = rsqrtf(tot * (1.0f / float(H)) + dimensoes_glimmer15::RMS_NORM_EPS);
    }
    __syncthreads();
    const float inv_rms = lds[0];
    for (uint32_t d = tid; d < H; d += 256u) {
        dst[d] = f32_para_bf16_g15(bf16_para_f32_g15(dst[d]) * inv_rms);
    }
}

/**
 * `MuseGlimmerTextCenteredRMSNorm`: `y[t, d] = x[t, d] * rsqrt(mean(x[t]^2) + eps) * (1.0f + w[d])`.
 *
 * @param entrada `[M, 6656]` BF16
 * @param peso `[6656]` BF16 (`input_layernorm` ou `pre_feedforward_layernorm`)
 * @param saida `[M, 6656]` BF16
 * @param tokens quantidade `M` de linhas
 * @param eps `1e-5f`
 * @return void
 * @llmdoc Grid: `(tokens)`, Block: `(256)` (`0 B/lane` spill).
 */
__global__ __launch_bounds__(256, 4)
inline void glimmer15_rmsnorm_centrada_m16(
    const uint16_t* __restrict__ entrada,
    const uint16_t* __restrict__ peso,
    uint16_t* __restrict__ saida,
    uint32_t tokens,
    float eps
) {
    const uint32_t t = blockIdx.x;
    if (t >= tokens) return;
    constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    const uint16_t* src = entrada + uint64_t(t) * H;
    uint16_t* dst = saida + uint64_t(t) * H;

    float s2 = 0.0f;
    for (uint32_t d = tid; d < H; d += 256u) {
        const float x = bf16_para_f32_g15(src[d]);
        s2 = fmaf(x, x, s2);
    }
    s2 = somar_onda32_g15(s2);
    __shared__ float lds[8];
    if (lane == 0u) lds[onda] = s2;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) lds[0] = rsqrtf(tot * (1.0f / float(H)) + eps);
    }
    __syncthreads();
    const float inv = lds[0];
    for (uint32_t d = tid; d < H; d += 256u) {
        const float x = bf16_para_f32_g15(src[d]) * inv;
        const float ganho = 1.0f + bf16_para_f32_g15(peso[d]);
        dst[d] = f32_para_bf16_g15(x * ganho);
    }
}

/**
 * Aplica `post_attention_layernorm` ou `post_feedforward_layernorm` (`MuseGlimmerTextCenteredRMSNorm`, `eps = 1e-8`),
 * soma ao `residual` in-place e opcionalmente captura o tap `[t, tap_idx * 6656 + d]` para o `DFlash2 T = 16`.
 *
 * @param sub_saida `[M, 6656]` BF16 saída de `o_proj` ou `down_proj`
 * @param peso_post `[6656]` BF16 peso da norma centrada pós-subcamada
 * @param residual `[M, 6656]` BF16 atualizado in-place: `residual += centered_rmsnorm(sub_saida, 1e-8)`
 * @param tokens quantidade `M` de tokens
 * @param eps `1e-8f` (`POST_NORM_EPS`)
 * @param taps_dflash2 buffer `[M_cap, 33280]` BF16 opcional (`nullptr` quando camada não é tap ou DFlash2 inativo)
 * @param indice_tap `0..4` para camadas `{1, 13, 25, 37, 49}` (ou `< 0` para não capturar)
 * @param desl_token_tap primeiro token de `residual` a capturar em `taps_dflash2` (usado para cauda SWA-2048 do prefill)
 * @param max_tokens_tap máximo de tokens a gravar em `taps_dflash2`
 * @return void
 * @llmdoc Grid: `(tokens)`, Block: `(256)` (`0 B/lane` spill).
 */
__global__ __launch_bounds__(256, 4)
inline void glimmer15_post_norm_residual_m16(
    const uint16_t* __restrict__ sub_saida,
    const uint16_t* __restrict__ peso_post,
    uint16_t* __restrict__ residual,
    uint32_t tokens,
    float eps,
    uint16_t* __restrict__ taps_dflash2 = nullptr,
    int32_t indice_tap = -1,
    uint32_t desl_token_tap = 0u,
    uint32_t max_tokens_tap = 0u
) {
    const uint32_t t = blockIdx.x;
    if (t >= tokens) return;
    constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);
    constexpr uint32_t CTX_DF2 = uint32_t(dimensoes_glimmer15::DF2_DIM_CONTEXTO);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    const uint16_t* sub = sub_saida + uint64_t(t) * H;
    uint16_t* res = residual + uint64_t(t) * H;

    float s2 = 0.0f;
    for (uint32_t d = tid; d < H; d += 256u) {
        const float x = bf16_para_f32_g15(sub[d]);
        s2 = fmaf(x, x, s2);
    }
    s2 = somar_onda32_g15(s2);
    __shared__ float lds[8];
    if (lane == 0u) lds[onda] = s2;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) lds[0] = rsqrtf(tot * (1.0f / float(H)) + eps);
    }
    __syncthreads();
    const float inv = lds[0];

    const bool gravar_tap = (taps_dflash2 != nullptr && indice_tap >= 0 &&
                             t >= desl_token_tap && (t - desl_token_tap) < max_tokens_tap);
    uint16_t* dst_tap = gravar_tap
        ? (taps_dflash2 + uint64_t(t - desl_token_tap) * CTX_DF2 + uint64_t(uint32_t(indice_tap)) * H)
        : nullptr;

    for (uint32_t d = tid; d < H; d += 256u) {
        const float normado = bf16_para_f32_g15(sub[d]) * inv * (1.0f + bf16_para_f32_g15(peso_post[d]));
        const uint16_t soma = f32_para_bf16_g15(bf16_para_f32_g15(res[d]) + normado);
        res[d] = soma;
        if (dst_tap != nullptr) dst_tap[d] = soma;
    }
}

/**
 * `MuseGlimmerRMSNorm` não-centrada (`model.language_model.norm` e normas do DFlash2): `y = x * rsqrt(mean(x^2) + eps) * w`.
 *
 * @param entrada `[M, D]` BF16
 * @param peso `[D]` BF16 (ou `nullptr` para norma sem escala)
 * @param saida `[M, D]` BF16
 * @param tokens quantidade `M`
 * @param dimensao largura `D` (múltiplo de 32, ex.: `6656`)
 * @param eps `1e-5f`
 * @return void
 * @llmdoc Grid: `(tokens)`, Block: `(256)` (`0 B/lane` spill).
 */
__global__ __launch_bounds__(256, 4)
inline void glimmer15_rmsnorm_final_m16(
    const uint16_t* __restrict__ entrada,
    const uint16_t* __restrict__ peso,
    uint16_t* __restrict__ saida,
    uint32_t tokens,
    uint32_t dimensao,
    float eps
) {
    const uint32_t t = blockIdx.x;
    if (t >= tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    const uint16_t* src = entrada + uint64_t(t) * dimensao;
    uint16_t* dst = saida + uint64_t(t) * dimensao;

    float s2 = 0.0f;
    for (uint32_t d = tid; d < dimensao; d += 256u) {
        const float x = bf16_para_f32_g15(src[d]);
        s2 = fmaf(x, x, s2);
    }
    s2 = somar_onda32_g15(s2);
    __shared__ float lds[8];
    if (lane == 0u) lds[onda] = s2;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) lds[0] = rsqrtf(tot / float(dimensao) + eps);
    }
    __syncthreads();
    const float inv = lds[0];
    for (uint32_t d = tid; d < dimensao; d += 256u) {
        const float w = (peso != nullptr) ? bf16_para_f32_g15(peso[d]) : 1.0f;
        dst[d] = f32_para_bf16_g15(bf16_para_f32_g15(src[d]) * inv * w);
    }
}

/**
 * Ativação fundida `SwiGLU` (`SiLU(gate[t, i]) * up[t, i]`) sobre matrizes separadas ou buffer fundido `[M, 2*I]`.
 *
 * @param gate `[M, passo_entrada]` BF16 início de `gate`
 * @param up `[M, passo_entrada]` BF16 início de `up` (pode ser `gate + I` quando fundido `[M, 2*I]`)
 * @param saida `[M, I]` BF16 saída pronta para `down_proj`
 * @param tokens quantidade `M`
 * @param inter largura `I` (`19968`)
 * @param passo_entrada stride em BF16 entre linhas de `gate` e `up` (`I` se separados, `2*I` se fundidos)
 * @return void
 * @llmdoc Grid: `((inter + 255) / 256, tokens)`, Block: `(256)` (`0 B/lane` spill).
 */
__global__ __launch_bounds__(256, 4)
inline void glimmer15_swiglu_m16(
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ up,
    uint16_t* __restrict__ saida,
    uint32_t tokens,
    uint32_t inter,
    uint32_t passo_entrada
) {
    const uint32_t col = blockIdx.x * 256u + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= tokens || col >= inter) return;
    const float g = bf16_para_f32_g15(gate[uint64_t(t) * passo_entrada + col]);
    const float u = bf16_para_f32_g15(up[uint64_t(t) * passo_entrada + col]);
    const float silu = g / (1.0f + expf(-g));
    saida[uint64_t(t) * inter + col] = f32_para_bf16_g15(silu * u);
}

}  // namespace megakernel::glimmer15
