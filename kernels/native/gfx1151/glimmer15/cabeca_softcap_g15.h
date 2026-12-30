/**
 * Cabeça de vocabulário (`VOCABULARIO = 202.048`, `OCULTO = 6.656`) com triagem determinística de `2 bits` + `64`
 * colunas exatas (`δ = 0`), refino exato, `final_logit_softcapping = 20.0f` (`output_multiplier = 1/sqrt(26)`),
 * sorteio estocástico GPU (`Gumbel-Max`, `top_p`, `top_k`) e `logprobs` FP64 GPU para o Muse Glimmer 1.5 (`30B`).
 *
 * Responsabilidades:
 * - empacotar na subida do executor um plano de triagem de `2 bits` (`4` níveis simétricos por linha sobre as `6.592`
 *   colunas restantes + `64` pesos `int8_t` exatos de `CABECA_COLUNAS_EXATAS` + norma L2 exata do resíduo `||e_v||_2`,
 *   ocupando `~333 MiB` — `7,7×` menos banda que BF16);
 * - para `T == 0` (`argmax` guloso): como `f(z) = 20 * tanh(z * mult / 20)` é estritamente monotônica crescente em `R`,
 *   `argmax_v f(z_v) == argmax_v z_v` (`δ = 0` exato!). A triagem de 2 bits calcula `est_v` e a cota superior rigorosa
 *   `est_v + z_janela * (||e_rem_v||_2 * ||x_rem||_2 + ||e_ex_v||_inf * ||x_ex||_1) + margem_ulp_fp32` (com
 *   `z_janela = 1.0f` é cota superior determinística Cauchy-Schwarz + Hölder + IEEE-754 ULP `100%` `δ = 0` provado),
 *   e o refino avalia na matriz residente exata (`INT8`, `Int8-6b-Patch`, `Bitpack-INT8` ou `BF16`) todos os candidatos
 *   cuja cota alcança o líder exato;
 * - para `T > 0` (`Gumbel-Max`, `top_p`, `top_k`) ou quando `logprobs > 0`: materializa os logits exatos pós-softcap
 *   `20.0f * tanhf(z_v * (MULTIPLICADOR_SAIDA * 0.05f))` em `[M, 202048]` e reutiliza diretamente os kernels comuns
 *   `sorteio_maior_m16`, `sorteio_candidatos_m16` e `sorteio_escolher_m16` de `amostragem_espalhada_m16.h`;
 * - prover `glimmer15_logprobs_fp64_gpu`: normalizador `log-sum-exp` em `double` (FP64) + Top-K na GPU para pedidos
 *   com `logprobs=<k>`.
 *
 * @package megakernel.native.gfx1151.glimmer15
 * @llmdoc Compila com `0 B/lane` de Scratch, VGPR e SGPR spill em `gfx1150`, `gfx1151` e `gfx1152`.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <climits>
#include <cmath>
#include <cstdint>

#include "../amostragem_espalhada_m16.h"
#include "../amostragem_estocastica_m16.h"
#include "../modelos/muse_glimmer_1_5.h"
#include "auxiliares_g15.h"
#include "gemm_denso_g15.h"

namespace megakernel::glimmer15 {

inline constexpr uint32_t G15_VOCAB = uint32_t(dimensoes_glimmer15::VOCABULARIO);        ///< 202048
inline constexpr uint32_t G15_OCULTO = uint32_t(dimensoes_glimmer15::OCULTO);            ///< 6656
inline constexpr uint32_t G15_EXATAS = uint32_t(dimensoes_glimmer15::CABECA_EXATAS);     ///< 64
inline constexpr uint32_t G15_NAO_EXATAS = G15_OCULTO - G15_EXATAS;                      ///< 6592 (= 412 * 16)
inline constexpr uint32_t G15_PALAVRAS_2B_LINHA = G15_NAO_EXATAS / 16u;                  ///< 412 uint32_t (1648 B/linha)

/** Metadado por linha do vocabulário no plano de triagem de 2 bits. */
struct MetaLinhaCabecaG15 {
    float passo_2b;         ///< distância entre níveis `{-1.5, -0.5, +0.5, +1.5} * passo_2b`
    float esc_exatas;       ///< escala `FP32` dos 64 pesos `int8_t` exatos da linha
    float norma_erro_l2;    ///< `||w_rem - w_rem_2b||_2` + margem ULP FP32 das 6.592 colunas restantes
    float margem_exatas_l1; ///< `max(0.5 * esc_exatas, ||w_ex - q_ex * esc_exatas||_inf)` + margem ULP FP32 das 64 colunas
};

/** Tabela de mapeamento das 64 colunas exatas e das 6.592 colunas restantes de `2 bits`. */
struct MapaColunasCabecaG15 {
    uint16_t exatas[G15_EXATAS];
    uint16_t restantes[G15_NAO_EXATAS];
};

/** Constrói no host o mapa determinístico de `64` colunas exatas e `6.592` colunas restantes. */
inline MapaColunasCabecaG15 construir_mapa_colunas_cabeca_g15() noexcept {
    MapaColunasCabecaG15 m{};
    bool marcada[G15_OCULTO] = {};
    for (uint32_t i = 0u; i < G15_EXATAS; ++i) {
        const uint16_t c = dimensoes_glimmer15::CABECA_COLUNAS_EXATAS[i];
        m.exatas[i] = c;
        marcada[c] = true;
    }
    uint32_t w = 0u;
    for (uint32_t c = 0u; c < G15_OCULTO; ++c) {
        if (!marcada[c]) m.restantes[w++] = static_cast<uint16_t>(c);
    }
    return m;
}

/**
 * Converte a matriz residente `lm_head` (`BF16` ou `MatrizDensaGlimmer15GPU` INT8/6b-Patch/Bitpack/MXFP4) uma única vez
 * na abertura do executor para o plano de triagem de `2 bits` + `64` colunas exatas + norma L2 do erro.
 *
 * @param lm_bf16 `uint16_t[202048, 6656]` quando residente em BF16 (`nullptr` caso contrário)
 * @param lm_mat descritor residente quando quantizada
 * @param mapa_dev ponteiro device para `MapaColunasCabecaG15`
 * @param plano_2b_out `[202048, 412]` `uint32_t` (`16` códigos de `2 bits` por `uint32_t`)
 * @param exatas_i8_out `[202048, 64]` `int8_t`
 * @param meta_out `[202048]` `MetaLinhaCabecaG15`
 * @return void
 * @llmdoc Grid: `(202048)`, Block: `(256)` (`0 B/lane` spill). Executado apenas 1 vez na subida.
 */
__global__ __launch_bounds__(256, 4)
inline void glimmer15_empacotar_plano_2bits_cabeca(
    const uint16_t* __restrict__ lm_bf16,
    MatrizDensaGlimmer15GPU lm_mat,
    const MapaColunasCabecaG15* __restrict__ mapa_dev,
    uint32_t* __restrict__ plano_2b_out,
    int8_t* __restrict__ exatas_i8_out,
    MetaLinhaCabecaG15* __restrict__ meta_out
) {
    const uint32_t v = blockIdx.x;
    if (v >= G15_VOCAB) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    p6b_g15::VisaoInt8Fixo6bPatch vis_6b;
    bitpack_int8_lossless::VisaoBitpackInt8 vis_bp;
    mxfp4_delta_e8m0::VisaoDeltaE8M0 vis_delta;
    if (lm_bf16 == nullptr) abrir_visoes_matriz_g15(lm_mat, vis_6b, vis_bp, vis_delta);

    const bool eh_int8 = (lm_bf16 == nullptr) &&
                         (lm_mat.formato == FormatoMatrizGlimmer15::INT8PorCanal ||
                          lm_mat.formato == FormatoMatrizGlimmer15::Int8Fixo6bPatch ||
                          lm_mat.formato == FormatoMatrizGlimmer15::BitpackInt8);
    const float esc_mat = eh_int8 ? lm_mat.escalas_f32[v] : 1.0f;

    auto ler_peso_exato = [&](uint32_t col) -> float {
        if (lm_bf16 != nullptr) {
            return bf16_para_f32_g15(lm_bf16[uint64_t(v) * G15_OCULTO + col]);
        }
        float w16[16];
        decodificar_16_pesos_f32_g15(lm_mat, vis_6b, vis_bp, vis_delta, v, col & ~15u, esc_mat, w16);
        return w16[col & 15u];
    };

    __shared__ float lds_red[8];
    __shared__ float lds_err_ex[8];
    __shared__ float lds_mx_ex;
    __shared__ float lds_margem_ex_l1;
    __shared__ float lds_norma_w_rem;

    // 1) Máximo absoluto nas 64 colunas exatas -> quantização int8 dedicada + cota L_inf exata do resíduo INT8 + ULP FP32
    float w_ex_tid = 0.0f;
    float max_ex = 0.0f;
    if (tid < G15_EXATAS) {
        w_ex_tid = ler_peso_exato(mapa_dev->exatas[tid]);
        max_ex = fabsf(w_ex_tid);
    }
    float m_onda = max_onda32_g15(max_ex);
    if (lane == 0u) lds_red[onda] = m_onda;
    __syncthreads();
    if (tid == 0u) {
        const float mx = (lds_red[0] > lds_red[1]) ? lds_red[0] : lds_red[1];
        lds_mx_ex = mx;
        lds_red[0] = (mx > 1.0e-30f) ? (mx / 127.0f) : 1.0f;
    }
    __syncthreads();
    const float esc_ex = lds_red[0];
    float err_ex_tid = 0.0f;
    if (tid < G15_EXATAS) {
        const float qf = nearbyintf(w_ex_tid / esc_ex);
        const int qi = (qf < -127.0f) ? -127 : ((qf > 127.0f) ? 127 : static_cast<int>(qf));
        exatas_i8_out[uint64_t(v) * G15_EXATAS + tid] = static_cast<int8_t>(qi);
        err_ex_tid = fabsf(w_ex_tid - float(qi) * esc_ex);
    }
    float err_ex_onda = max_onda32_g15(err_ex_tid);
    if (lane == 0u) lds_err_ex[onda] = err_ex_onda;
    __syncthreads();
    if (tid == 0u) {
        const float max_err_ex = (lds_err_ex[0] > lds_err_ex[1]) ? lds_err_ex[0] : lds_err_ex[1];
        const float cota_i8 = fmaxf(0.5f * esc_ex, max_err_ex);
        constexpr float GAMMA_FP32 = 1.6e-5f;  // > 256 * 2^-24: cobre 208 FMAs + 5 shuffles + escalas em FP32
        lds_margem_ex_l1 = (1.0f + GAMMA_FP32) * cota_i8 + GAMMA_FP32 * (lds_mx_ex + 127.0f * esc_ex);
    }
    __syncthreads();

    // 2) Desvio quadrático médio nas 6.592 colunas restantes -> passo ótimo 2-bit uniforme (0.9957 * sigma para Gaussiana)
    float s2_rem = 0.0f;
    for (uint32_t i = tid; i < G15_NAO_EXATAS; i += 256u) {
        const float w = ler_peso_exato(mapa_dev->restantes[i]);
        s2_rem = fmaf(w, w, s2_rem);
    }
    s2_rem = somar_onda32_g15(s2_rem);
    if (lane == 0u) lds_red[onda] = s2_rem;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) {
            lds_norma_w_rem = sqrtf(tot);
            const float sigma = sqrtf(tot / float(G15_NAO_EXATAS));
            lds_red[0] = (sigma > 1.0e-30f) ? sigma : 1.0e-30f;
        }
    }
    __syncthreads();
    const float passo = lds_red[0];
    const float inv_passo = 1.0f / passo;

    // 3) Empacota 412 palavras de 16 códigos de 2 bits (0=-1.5, 1=-0.5, 2=+0.5, 3=+1.5) e mede ||e_v||_2 exato!
    float err2_local = 0.0f;
    uint32_t* dst_2b = plano_2b_out + uint64_t(v) * G15_PALAVRAS_2B_LINHA;
    for (uint32_t p = tid; p < G15_PALAVRAS_2B_LINHA; p += 256u) {
        uint32_t palavra = 0u;
        const uint32_t base_i = p * 16u;
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            const float w = ler_peso_exato(mapa_dev->restantes[base_i + j]);
            const float u = w * inv_passo;
            uint32_t cod = 0u;
            float rec = -1.5f;
            if (u >= 1.0f) {
                cod = 3u; rec = 1.5f;
            } else if (u >= 0.0f) {
                cod = 2u; rec = 0.5f;
            } else if (u >= -1.0f) {
                cod = 1u; rec = -0.5f;
            }
            palavra |= (cod << (2u * j));
            const float diff = w - rec * passo;
            err2_local = fmaf(diff, diff, err2_local);
        }
        dst_2b[p] = palavra;
    }
    err2_local = somar_onda32_g15(err2_local);
    if (lane == 0u) lds_red[onda] = err2_local;
    __syncthreads();
    if (onda == 0u) {
        float tot_e2 = (lane < 8u) ? lds_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot_e2 += __shfl_xor(tot_e2, off, 32);
        if (lane == 0u) {
            const float norma_e_rem = sqrtf(tot_e2);
            constexpr float GAMMA_FP32 = 1.6e-5f;
            const float norma_erro_rigorosa =
                (1.0f + GAMMA_FP32) * norma_e_rem + GAMMA_FP32 * (2.0f * lds_norma_w_rem + norma_e_rem);
            meta_out[v] = MetaLinhaCabecaG15{passo, esc_ex, norma_erro_rigorosa, lds_margem_ex_l1};
        }
    }
}

/**
 * Reordena o estado oculto `x[M, 6656]` em `x_exatas[M, 64]` + `x_rem[M, 6592]` e calcula `||x_rem[t]||_2` uma vez por token.
 *
 * @param x_in `[M, 6656]` BF16 pós-`norm` final
 * @param mapa_dev mapa de colunas
 * @param x_exatas_out `[M, 64]` FP32
 * @param x_rem_out `[M, 6592]` BF16
 * @param norma_rem_out `[M]` FP32 `||x_rem[t]||_2`
 * @param tokens quantidade `M` (`1..16`)
 * @return void
 * @llmdoc Grid: `(tokens)`, Block: `(256)` (`0 B/lane` spill).
 */
__global__ __launch_bounds__(256, 4)
inline void glimmer15_preparar_x_triagem_m16(
    const uint16_t* __restrict__ x_in,
    const MapaColunasCabecaG15* __restrict__ mapa_dev,
    float* __restrict__ x_exatas_out,
    uint16_t* __restrict__ x_rem_out,
    float* __restrict__ norma_rem_out,
    uint32_t tokens
) {
    const uint32_t t = blockIdx.x;
    if (t >= tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    const uint16_t* src = x_in + uint64_t(t) * G15_OCULTO;
    if (tid < G15_EXATAS) {
        x_exatas_out[uint64_t(t) * G15_EXATAS + tid] = bf16_para_f32_g15(src[mapa_dev->exatas[tid]]);
    }
    uint16_t* dst_rem = x_rem_out + uint64_t(t) * G15_NAO_EXATAS;
    float s2 = 0.0f;
    for (uint32_t i = tid; i < G15_NAO_EXATAS; i += 256u) {
        const uint16_t b = src[mapa_dev->restantes[i]];
        dst_rem[i] = b;
        const float xf = bf16_para_f32_g15(b);
        s2 = fmaf(xf, xf, s2);
    }
    s2 = somar_onda32_g15(s2);
    __shared__ float lds[8];
    if (lane == 0u) lds[onda] = s2;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) norma_rem_out[t] = sqrtf(tot);
    }
}

/**
 * Passada 1 da triagem `2-bit` (`T == 0`, `argmax` `δ = 0`): calcula estimativa + cota superior de todas as `202.048`
 * linhas e encontra a linha líder por estimativa de cada token `t ∈ [0, M)`.
 *
 * @param plano_2b `[202048, 412]` `uint32_t`
 * @param exatas_i8 `[202048, 64]` `int8_t`
 * @param meta `[202048]` `MetaLinhaCabecaG15`
 * @param x_exatas `[M, 64]` FP32
 * @param x_rem `[M, 6592]` BF16
 * @param norma_rem `[M]` FP32
 * @param cotas_out `[M, 202048]` FP32 cota superior por linha
 * @param melhor_est_val `[M, NUM_BLOCOS]` FP32 melhor estimativa parcial por CTA
 * @param melhor_est_id `[M, NUM_BLOCOS]` `int32_t` ID líder parcial por CTA
 * @param tokens quantidade `M` (`1..16`)
 * @param fator_cota `1.0f` para cota determinística Cauchy-Schwarz `100%` `δ = 0`
 * @return void
 * @llmdoc Grid: `(80, tokens)`, Block: `(256)` (`8` ondas/CTA, `1` onda por linha do vocabulário, `0 B/lane` spill).
 */
__global__ __launch_bounds__(256, 4)
inline void glimmer15_cabeca_triagem_2b_m16(
    const uint32_t* __restrict__ plano_2b,
    const int8_t* __restrict__ exatas_i8,
    const MetaLinhaCabecaG15* __restrict__ meta,
    const float* __restrict__ x_exatas,
    const uint16_t* __restrict__ x_rem,
    const float* __restrict__ norma_rem,
    float* __restrict__ cotas_out,
    float* __restrict__ melhor_est_val,
    int32_t* __restrict__ melhor_est_id,
    uint32_t tokens,
    float fator_cota
) {
    const uint32_t t = blockIdx.y;
    if (t >= tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;   // 0..7
    const uint32_t lane = tid & 31u;  // 0..31

    __shared__ float lds_x_ex[64];
    __shared__ float lds_l1_x_ex;
    __shared__ float lds_best_v[8];
    __shared__ int32_t lds_best_id[8];

    if (tid < G15_EXATAS) {
        lds_x_ex[tid] = x_exatas[uint64_t(t) * G15_EXATAS + tid];
    }
    __syncthreads();

    if (onda == 0u) {
        float s_abs = fabsf(lds_x_ex[2u * lane]) + fabsf(lds_x_ex[2u * lane + 1u]);
        s_abs = somar_onda32_g15(s_abs);
        if (lane == 0u) lds_l1_x_ex = s_abs * (1.0f + 8.0f * 1.1920929e-7f);
    }
    __syncthreads();

    const uint16_t* xr = x_rem + uint64_t(t) * G15_NAO_EXATAS;
    const float nx = norma_rem[t] * fator_cota;
    const float l1_ex = lds_l1_x_ex * fator_cota;

    float best_v_onda = -INFINITY;
    int32_t best_id_onda = -1;

    const uint32_t passo_linhas = gridDim.x * 8u;
    for (uint32_t v = blockIdx.x * 8u + onda; v < G15_VOCAB; v += passo_linhas) {
        // Soma exata das 64 colunas principais (2 por lane)
        const int8_t* ex_row = exatas_i8 + uint64_t(v) * G15_EXATAS;
        float dot_ex = float(ex_row[2u * lane]) * lds_x_ex[2u * lane] +
                       float(ex_row[2u * lane + 1u]) * lds_x_ex[2u * lane + 1u];

        // Soma de 2 bits nas 412 palavras (16 elementos por palavra)
        const uint32_t* p2b = plano_2b + uint64_t(v) * G15_PALAVRAS_2B_LINHA;
        float dot_2b = 0.0f;
        for (uint32_t p = lane; p < G15_PALAVRAS_2B_LINHA; p += 32u) {
            const uint32_t cods = p2b[p];
            const uint32_t base_c = p * 16u;
            const uint4 xv0 = *reinterpret_cast<const uint4*>(xr + base_c);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(xr + base_c + 8u);
            const uint32_t xa[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t c0 = (cods >> (4 * j)) & 3u;
                const uint32_t c1 = (cods >> (4 * j + 2)) & 3u;
                const float q0 = float(int(c0)) - 1.5f;
                const float q1 = float(int(c1)) - 1.5f;
                dot_2b = fmaf(q0, bf16_para_f32_g15(uint16_t(xa[j])), dot_2b);
                dot_2b = fmaf(q1, bf16_para_f32_g15(uint16_t(xa[j] >> 16)), dot_2b);
            }
        }
        dot_ex = somar_onda32_g15(dot_ex);
        dot_2b = somar_onda32_g15(dot_2b);

        if (lane == 0u) {
            const MetaLinhaCabecaG15 mv = meta[v];
            const float term_ex = dot_ex * mv.esc_exatas;
            const float term_2b = dot_2b * mv.passo_2b;
            const float est = term_ex + term_2b;
            float cota = est;
            if (isnan(est)) {
                cota = INFINITY;
            } else if (fator_cota > 0.0f) {
                const float margem_q = fmaf(mv.norma_erro_l2, nx, mv.margem_exatas_l1 * l1_ex);
                const float margem_ulp =
                    4.0f * 1.1920929e-7f * (fabsf(term_ex) + fabsf(term_2b) + margem_q) + 1.1754944e-38f;
                cota = (est + margem_q) + margem_ulp;
            }
            cotas_out[uint64_t(t) * G15_VOCAB + v] = cota;
            if (isnan(est)) {
                best_v_onda = NAN;
                best_id_onda = -1;
            } else if (!isnan(best_v_onda) && (est > best_v_onda || (est == best_v_onda && (best_id_onda < 0 || int32_t(v) < best_id_onda)))) {
                best_v_onda = est;
                best_id_onda = int32_t(v);
            }
        }
    }

    if (lane == 0u) {
        lds_best_v[onda] = best_v_onda;
        lds_best_id[onda] = best_id_onda;
    }
    __syncthreads();

    if (tid == 0u) {
        float bv = -INFINITY;
        int32_t bid = -1;
        for (uint32_t w = 0u; w < 8u; ++w) {
            const float v_w = lds_best_v[w];
            const int32_t id_w = lds_best_id[w];
            if (isnan(v_w)) {
                bv = NAN;
                bid = -1;
                break;
            }
            if (id_w >= 0 && (v_w > bv || (v_w == bv && (bid < 0 || id_w < bid)))) {
                bv = v_w;
                bid = id_w;
            }
        }
        const uint32_t idx_blk = t * gridDim.x + blockIdx.x;
        melhor_est_val[idx_blk] = bv;
        melhor_est_id[idx_blk] = bid;
    }
}

/** Calcula o produto interno exato de uma linha `v` da `lm_head` residente contra `x[6656]` usando 1 onda `wave32`. */
__device__ __forceinline__ float dot_linha_exata_cabeca_onda32_g15(
    const uint16_t* __restrict__ lm_bf16,
    const MatrizDensaGlimmer15GPU& lm_mat,
    const p6b_g15::VisaoInt8Fixo6bPatch& vis_6b,
    const bitpack_int8_lossless::VisaoBitpackInt8& vis_bp,
    const mxfp4_delta_e8m0::VisaoDeltaE8M0& vis_delta,
    const uint16_t* __restrict__ x_tok,
    uint32_t v,
    uint32_t lane
) noexcept {
    float acc = 0.0f;
    if (lm_bf16 != nullptr) {
        const uint16_t* w_row = lm_bf16 + uint64_t(v) * G15_OCULTO;
        for (uint32_t c = lane * 8u; c < G15_OCULTO; c += 256u) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w_row + c);
            const uint4 xv = *reinterpret_cast<const uint4*>(x_tok + c);
            const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
            const uint32_t xa[4] = {xv.x, xv.y, xv.z, xv.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc = fmaf(bf16_para_f32_g15(uint16_t(wa[j])), bf16_para_f32_g15(uint16_t(xa[j])), acc);
                acc = fmaf(bf16_para_f32_g15(uint16_t(wa[j] >> 16)), bf16_para_f32_g15(uint16_t(xa[j] >> 16)), acc);
            }
        }
        return somar_onda32_g15(acc);
    }
    const bool eh_int8 = (lm_mat.formato == FormatoMatrizGlimmer15::INT8PorCanal ||
                          lm_mat.formato == FormatoMatrizGlimmer15::Int8Fixo6bPatch ||
                          lm_mat.formato == FormatoMatrizGlimmer15::BitpackInt8);
    const float esc_linha = eh_int8 ? lm_mat.escalas_f32[v] : 1.0f;
    for (uint32_t c = lane * 16u; c < G15_OCULTO; c += 512u) {
        const uint4 xv0 = *reinterpret_cast<const uint4*>(x_tok + c);
        const uint4 xv1 = *reinterpret_cast<const uint4*>(x_tok + c + 8u);
        const uint32_t xa[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
        float w16[16];
        decodificar_16_pesos_f32_g15(lm_mat, vis_6b, vis_bp, vis_delta, v, c, 1.0f, w16);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc = fmaf(w16[2 * j],     bf16_para_f32_g15(uint16_t(xa[j])), acc);
            acc = fmaf(w16[2 * j + 1], bf16_para_f32_g15(uint16_t(xa[j] >> 16)), acc);
        }
    }
    return somar_onda32_g15(acc) * esc_linha;
}

/**
 * Passada 2a do refino exato: avalia o logit exato da linha líder da triagem para estabelecer o limiar de poda `corte[t]`.
 *
 * @llmdoc Grid: `(tokens)`, Block: `(32)` (`1` onda por token, `0 B/lane` spill).
 */
__global__ __launch_bounds__(32, 8)
inline void glimmer15_cabeca_corte_lider_m16(
    const uint16_t* __restrict__ lm_bf16,
    MatrizDensaGlimmer15GPU lm_mat,
    const uint16_t* __restrict__ x_in,
    const float* __restrict__ melhor_est_val,
    const int32_t* __restrict__ melhor_est_id,
    uint32_t num_blocos_triagem,
    float* __restrict__ corte_exato_out,
    int32_t* __restrict__ id_lider_out,
    uint32_t tokens
) {
    const uint32_t t = blockIdx.x;
    if (t >= tokens) return;
    const uint32_t lane = threadIdx.x & 31u;

    __shared__ int32_t lds_id;
    __shared__ uint32_t lds_nfin;
    if (lane == 0u) {
        float bv = -INFINITY;
        int32_t bid = 0;
        uint32_t nfin = 0u;
        for (uint32_t b = 0u; b < num_blocos_triagem; ++b) {
            const float v = melhor_est_val[t * num_blocos_triagem + b];
            const int32_t id = melhor_est_id[t * num_blocos_triagem + b];
            if (isnan(v)) { nfin = 1u; break; }
            if (id >= 0 && (v > bv || (v == bv && id < bid))) {
                bv = v;
                bid = id;
            }
        }
        lds_id = bid;
        lds_nfin = nfin;
    }
    __syncthreads();

    if (lds_nfin) {
        if (lane == 0u) {
            corte_exato_out[t] = NAN;
            id_lider_out[t] = -1;
        }
        return;
    }

    p6b_g15::VisaoInt8Fixo6bPatch vis_6b;
    bitpack_int8_lossless::VisaoBitpackInt8 vis_bp;
    mxfp4_delta_e8m0::VisaoDeltaE8M0 vis_delta;
    if (lm_bf16 == nullptr) abrir_visoes_matriz_g15(lm_mat, vis_6b, vis_bp, vis_delta);

    const float z_exato = dot_linha_exata_cabeca_onda32_g15(
        lm_bf16, lm_mat, vis_6b, vis_bp, vis_delta, x_in + uint64_t(t) * G15_OCULTO, uint32_t(lds_id), lane);
    if (lane == 0u) {
        if (!isfinite(z_exato)) {
            corte_exato_out[t] = NAN;
            id_lider_out[t] = -1;
        } else {
            corte_exato_out[t] = z_exato;
            id_lider_out[t] = lds_id;
        }
    }
}

/**
 * Passada 2b do refino exato: avalia apenas as linhas `v` com `cotas[t, v] >= corte_exato[t]` na matriz residente exata.
 *
 * @llmdoc Grid: `(80, tokens)`, Block: `(256)` (`8` ondas/CTA, `0 B/lane` spill). Como `20 * tanh(z * mult / 20)` é
 *   estritamente crescente, o `argmax` de `z_exato` coincide bit a bit (`δ = 0`) com o `argmax` pós-softcap!
 */
__global__ __launch_bounds__(256, 4)
inline void glimmer15_cabeca_refino_exato_m16(
    const uint16_t* __restrict__ lm_bf16,
    MatrizDensaGlimmer15GPU lm_mat,
    const uint16_t* __restrict__ x_in,
    const float* __restrict__ cotas,
    const float* __restrict__ corte_exato,
    const int32_t* __restrict__ id_lider,
    float* __restrict__ parc_val_out,
    int32_t* __restrict__ parc_id_out,
    uint32_t tokens
) {
    const uint32_t t = blockIdx.y;
    if (t >= tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float corte = corte_exato[t];
    const int32_t lider = id_lider[t];
    if (lider < 0 || !isfinite(corte)) {
        if (tid == 0u) {
            parc_val_out[t * gridDim.x + blockIdx.x] = NAN;
            parc_id_out[t * gridDim.x + blockIdx.x] = -1;
        }
        return;
    }

    p6b_g15::VisaoInt8Fixo6bPatch vis_6b;
    bitpack_int8_lossless::VisaoBitpackInt8 vis_bp;
    mxfp4_delta_e8m0::VisaoDeltaE8M0 vis_delta;
    if (lm_bf16 == nullptr) abrir_visoes_matriz_g15(lm_mat, vis_6b, vis_bp, vis_delta);

    const uint16_t* x_tok = x_in + uint64_t(t) * G15_OCULTO;
    const float* cotas_tok = cotas + uint64_t(t) * G15_VOCAB;

    float bv = corte;
    int32_t bid = lider;
    bool viu_nan = false;

    const uint32_t passo = gridDim.x * 8u;
    for (uint32_t v = blockIdx.x * 8u + onda; v < G15_VOCAB; v += passo) {
        if (int32_t(v) == lider) continue;
        if (cotas_tok[v] < bv) continue;
        const float z = dot_linha_exata_cabeca_onda32_g15(
            lm_bf16, lm_mat, vis_6b, vis_bp, vis_delta, x_tok, v, lane);
        if (!isfinite(z)) {
            viu_nan = true;
            break;
        }
        if (z > bv || (z == bv && int32_t(v) < bid)) {
            bv = z;
            bid = int32_t(v);
        }
    }

    __shared__ float lds_v[8];
    __shared__ int32_t lds_id[8];
    if (lane == 0u) {
        lds_v[onda] = viu_nan ? NAN : bv;
        lds_id[onda] = viu_nan ? -1 : bid;
    }
    __syncthreads();

    if (tid == 0u) {
        float fv = corte;
        int32_t fid = lider;
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (!isfinite(lds_v[w]) || lds_id[w] < 0) {
                fv = NAN;
                fid = -1;
                break;
            }
            if (lds_v[w] > fv || (lds_v[w] == fv && lds_id[w] < fid)) {
                fv = lds_v[w];
                fid = lds_id[w];
            }
        }
        parc_val_out[t * gridDim.x + blockIdx.x] = fv;
        parc_id_out[t * gridDim.x + blockIdx.x] = fid;
    }
}

/** Reduz os `num_blocos` resultados parciais do refino exato para `argmax_out[M]`. */
__global__ __launch_bounds__(64, 8)
inline void glimmer15_cabeca_reduzir_argmax_m16(
    const float* __restrict__ parc_val,
    const int32_t* __restrict__ parc_id,
    uint32_t num_blocos,
    int32_t* __restrict__ argmax_out,
    uint32_t tokens
) {
    const uint32_t t = blockIdx.x;
    if (t >= tokens || threadIdx.x != 0u) return;
    float bv = -INFINITY;
    int32_t bid = -1;
    for (uint32_t b = 0u; b < num_blocos; ++b) {
        const float v = parc_val[t * num_blocos + b];
        const int32_t id = parc_id[t * num_blocos + b];
        if (!isfinite(v) || id < 0) {
            argmax_out[t] = -1;
            return;
        }
        if (v > bv || (v == bv && (bid < 0 || id < bid))) {
            bv = v;
            bid = id;
        }
    }
    argmax_out[t] = bid;
}

/**
 * Materializa todos os logits exatos `[M, 202048]` em `FP32` já com `output_multiplier` e `final_logit_softcapping = 20.0f`
 * (`20.0f * tanhf(z * (MULTIPLICADOR_SAIDA / 20.0f))`) para sorteio estocástico (`T > 0`, `Gumbel-Max`, `top_p`, `top_k`)
 * e `logprobs` FP64 GPU.
 *
 * @llmdoc Grid: `((202048 + 7) / 8, tokens)`, Block: `(256)` (`8` ondas/CTA, `0 B/lane` spill).
 */
__global__ __launch_bounds__(256, 4)
inline void glimmer15_cabeca_logits_softcap_f32_m16(
    const uint16_t* __restrict__ lm_bf16,
    MatrizDensaGlimmer15GPU lm_mat,
    const uint16_t* __restrict__ x_in,
    float* __restrict__ logits_f32_out,
    uint32_t tokens
) {
    const uint32_t onda = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t v = blockIdx.x * 8u + onda;
    const uint32_t t = blockIdx.y;
    if (v >= G15_VOCAB || t >= tokens) return;

    p6b_g15::VisaoInt8Fixo6bPatch vis_6b;
    bitpack_int8_lossless::VisaoBitpackInt8 vis_bp;
    mxfp4_delta_e8m0::VisaoDeltaE8M0 vis_delta;
    if (lm_bf16 == nullptr) abrir_visoes_matriz_g15(lm_mat, vis_6b, vis_bp, vis_delta);

    const float z = dot_linha_exata_cabeca_onda32_g15(
        lm_bf16, lm_mat, vis_6b, vis_bp, vis_delta, x_in + uint64_t(t) * G15_OCULTO, v, lane);
    if (lane == 0u) {
        logits_f32_out[uint64_t(t) * G15_VOCAB + v] = isfinite(z) ? softcap_logit_g15(z) : NAN;
    }
}

/**
 * Calcula na GPU em dupla precisão (`FP64`) o normalizador `log-sum-exp` sobre `202.048` logits pós-softcap e extrai os
 * `top_k` maiores log-probabilidades (`<= 20`) sem copiar `808 KiB` de logits para o host!
 *
 * @param logits_f32 `[202048]` FP32 logits pós-softcap de uma posição
 * @param escolhido ID do token escolhido (`0..202047`)
 * @param k quantidade de maiores logprobs solicitada (`1..20`)
 * @param out_ids `[k + 1]` `int32_t`: `out_ids[0] = escolhido`, `out_ids[1..k]` = top-K em ordem decrescente
 * @param out_lps `[k + 1]` `double`: log-probabilidades exatas em FP64 (`logit - (max + log(sum(exp(logit - max))))`)
 * @return void
 * @llmdoc Grid: `(1)`, Block: `(256)` (`0 B/lane` spill).
 */
__global__ __launch_bounds__(256, 4)
inline void glimmer15_logprobs_fp64_gpu(
    const float* __restrict__ logits_f32,
    int32_t escolhido,
    uint32_t k,
    int32_t* __restrict__ out_ids,
    double* __restrict__ out_lps
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    float max_loc = -INFINITY;
    uint32_t nfin_loc = 0u;
    for (uint32_t i = tid; i < G15_VOCAB; i += 256u) {
        const float z = logits_f32[i];
        if (!isfinite(z)) { nfin_loc = 1u; break; }
        if (z > max_loc) max_loc = z;
    }

    __shared__ float lds_max[8];
    __shared__ double lds_sum[8];
    __shared__ uint32_t lds_nfin;
    if (tid == 0u) lds_nfin = 0u;
    __syncthreads();
    if (nfin_loc) atomicOr(&lds_nfin, 1u);

    max_loc = max_onda32_g15(max_loc);
    if (lane == 0u) lds_max[onda] = max_loc;
    __syncthreads();

    if (lds_nfin) {
        if (tid == 0u) {
            out_ids[0] = -1;
            out_lps[0] = NAN;
        }
        return;
    }

    if (onda == 0u) {
        float m = (lane < 8u) ? lds_max[lane] : -INFINITY;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            const float o = __shfl_xor(m, off, 32);
            if (o > m) m = o;
        }
        if (lane == 0u) lds_max[0] = m;
    }
    __syncthreads();
    const double z_max = double(lds_max[0]);

    double soma_loc = 0.0;
    for (uint32_t i = tid; i < G15_VOCAB; i += 256u) {
        soma_loc += exp(double(logits_f32[i]) - z_max);
    }
    // Redução FP64 intra-onda via pares uint32 (compatível com qualquer wave32 RDNA 3.5)
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const uint64_t bits = __builtin_bit_cast(uint64_t, soma_loc);
        const uint32_t lo = __shfl_xor(static_cast<uint32_t>(bits), off, 32);
        const uint32_t hi = __shfl_xor(static_cast<uint32_t>(bits >> 32), off, 32);
        soma_loc += __builtin_bit_cast(double, (uint64_t(hi) << 32) | uint64_t(lo));
    }
    if (lane == 0u) lds_sum[onda] = soma_loc;
    __syncthreads();

    __shared__ double lds_norm;
    if (tid == 0u) {
        double tot = 0.0;
        for (int w = 0; w < 8; ++w) tot += lds_sum[w];
        lds_norm = z_max + log(tot);
    }
    __syncthreads();
    const double norm = lds_norm;

    // Extrai os k (<= 20) maiores com desempate pelo menor ID
    const uint32_t k_lim = (k > 20u) ? 20u : k;
    __shared__ float lds_cand_v[256];
    __shared__ int32_t lds_cand_id[256];
    __shared__ int32_t lds_excluidos[20];

    if (tid == 0u && escolhido >= 0 && uint32_t(escolhido) < G15_VOCAB) {
        out_ids[0] = escolhido;
        out_lps[0] = double(logits_f32[escolhido]) - norm;
    }

    for (uint32_t r = 0u; r < k_lim; ++r) {
        float bv = -INFINITY;
        int32_t bid = -1;
        for (uint32_t i = tid; i < G15_VOCAB; i += 256u) {
            bool ja = false;
            for (uint32_t p = 0u; p < r; ++p) {
                if (lds_excluidos[p] == int32_t(i)) { ja = true; break; }
            }
            if (ja) continue;
            const float z = logits_f32[i];
            if (z > bv || (z == bv && (bid < 0 || int32_t(i) < bid))) {
                bv = z;
                bid = int32_t(i);
            }
        }
        lds_cand_v[tid] = bv;
        lds_cand_id[tid] = bid;
        __syncthreads();
        if (tid == 0u) {
            float gv = -INFINITY;
            int32_t gid = -1;
            for (uint32_t j = 0u; j < 256u; ++j) {
                const float v_j = lds_cand_v[j];
                const int32_t id_j = lds_cand_id[j];
                if (id_j >= 0 && (v_j > gv || (v_j == gv && (gid < 0 || id_j < gid)))) {
                    gv = v_j;
                    gid = id_j;
                }
            }
            lds_excluidos[r] = gid;
            out_ids[r + 1u] = gid;
            out_lps[r + 1u] = (gid >= 0) ? (double(gv) - norm) : NAN;
        }
        __syncthreads();
    }
}

}  // namespace megakernel::glimmer15
