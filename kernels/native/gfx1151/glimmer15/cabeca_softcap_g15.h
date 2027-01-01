/**
 * Cabeça de vocabulário (`VOCABULARIO = 202.048`, `OCULTO = 6.656`) com triagem determinística de `2 bits` + `64`
 * colunas exatas (`δ = 0`), refino exato, `final_logit_softcapping = 20.0f` (`output_multiplier = 1/sqrt(26)`),
 * sorteio estocástico GPU (`Gumbel-Max`, `top_p`, `top_k`) e `logprobs` FP64 GPU para o Muse Glimmer 1.5 (`30B`).
 *
 * Responsabilidades:
 * - empacotar na subida do executor um plano de triagem de `2 bits` (`4` níveis simétricos por linha sobre as `6.592`
 *   colunas restantes = `412` palavras `uint32_t` de `16` códigos de `2 bits` = `1.648 B/linha` + `64` pesos `int8_t`
 *   exatos de `CABECA_COLUNAS_EXATAS` + `16 B` de `MetaLinhaCabecaG15` = `1.728 B/linha`, ocupando `349.138.944 B` =
 *   `332,96 MiB` — `7,7×` menos banda que BF16);
 * - para `T == 0` (`argmax` guloso): como `f(z) = 20 * tanh(z * mult / 20)` é estritamente monotônica crescente em `R`,
 *   `argmax_v f(z_v) == argmax_v z_v` (`δ = 0` exato!). Provê `glimmer15_cabeca_argmax_wmma_m16` (GEMM WMMA BF16
 *   pipelined `0 ULP` com `barreira_lds_g15()`), `glimmer15_cabeca_argmax_wmma_fq4_int8a_m16` (GEMM WMMA QAT
 *   `INT4w × INT8a` em `INT32` exato por grupo `gs = 256` com paridade `0 ULP` bit-a-bit entre `M = 1` e `M >= 2`,
 *   materializando opcionalmente `logits_softcap_out` na mesma passada), `glimmer15_cabeca_top16_wmma_fq4_int8a_df2`
 *   (`Top-16` logits lineares brutos `z_raw` `0 ULP` em `~4,1 ms` para o `DFlash2`) e o fallback de triagem `2 bits`;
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
#include <stdexcept>
#include <string>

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
    float esc_exatas;       ///< escala `FP32` dos 64 pesos `int8_t` exatos da linha (negativa quando `lm_head` é QAT `FractionalQ4G256` `INT8a`)
    float norma_erro_l2;    ///< `||w_rem - w_rem_2b||_2` + margem ULP FP32 das 6.592 colunas restantes
    float margem_exatas_l1; ///< `max(0.5 * esc_exatas, ||w_ex - q_ex * esc_exatas||_inf)` + margem ULP FP32 das 64 colunas
};
static_assert(G15_PALAVRAS_2B_LINHA == 412u, "2-bit lm_head triage must pack 6592 / 16 = 412 uint32_t words per row");
static_assert(sizeof(MetaLinhaCabecaG15) == 16u, "MetaLinhaCabecaG15 must remain 16 bytes per vocabulary row");

/** Bytes exatos por linha do vocabulário no plano de triagem de 2 bits (`412 * 4 + 64 + 16 = 1728 B`). */
inline constexpr uint64_t G15_BYTES_LINHA_PLANO_2B =
    uint64_t(G15_PALAVRAS_2B_LINHA) * sizeof(uint32_t) + uint64_t(G15_EXATAS) + sizeof(MetaLinhaCabecaG15);
/** Bytes totais do plano de triagem de 2 bits (`202048 * 1728 = 349.138.944 B = 332,96 MiB`). */
inline constexpr uint64_t G15_BYTES_TOTAL_PLANO_2B = uint64_t(G15_VOCAB) * G15_BYTES_LINHA_PLANO_2B;

/** Tabela de mapeamento das 64 colunas exatas e das 6.592 colunas restantes de `2 bits`. */
struct MapaColunasCabecaG15 {
    uint16_t exatas[G15_EXATAS];
    uint16_t restantes[G15_NAO_EXATAS];
};

/**
 * Constrói no host o mapa determinístico de `64` colunas exatas e `6.592` colunas restantes.
 *
 * @return MapaColunasCabecaG15 estrutura preenchida com índices das colunas exatas e restantes
 * @llmdoc Execução determinística sem alocação dinâmica (`noexcept`).
 */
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
    const bool eh_fq4_qat = (lm_bf16 == nullptr) &&
                            (lm_mat.formato == FormatoMatrizGlimmer15::FractionalQ4G256) &&
                            ((lm_mat.reservado_pad[0] & FLAG_MATRIZ_G15_W4A16_BF16) == 0u);
    if (onda == 0u) {
        float tot_e2 = (lane < 8u) ? lds_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot_e2 += __shfl_xor(tot_e2, off, 32);
        if (lane == 0u) {
            const float norma_e_rem = sqrtf(tot_e2);
            constexpr float GAMMA_FP32 = 1.6e-5f;
            const float norma_erro_rigorosa =
                (1.0f + GAMMA_FP32) * norma_e_rem + GAMMA_FP32 * (2.0f * lds_norma_w_rem + norma_e_rem);
            const float esc_ex_meta = eh_fq4_qat ? -esc_ex : esc_ex;
            meta_out[v] = MetaLinhaCabecaG15{passo, esc_ex_meta, norma_erro_rigorosa, lds_margem_ex_l1};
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
 * linhas e encontra a linha líder por estimativa de cada token `t ∈ [0, M)` amortizando a leitura dos `333 MiB` do
 * plano de `2 bits` em fatias de até `LOTE_T = 16` tokens por CTA.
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
 * @param fator_cota `1.0f` para cota determinística Cauchy-Schwarz `100%` `δ = 0` (`0.0f` para estimativa direta)
 * @return void
 * @llmdoc Grid compatível: `(80, tokens)` ou `(80, ceil(tokens / LOTE_T))`, Block: `(256)` (`8` ondas/CTA, `1` onda
 *   por linha do vocabulário, `blockIdx.y * LOTE_T >= tokens` retorna em `1` ciclo, `0 B/lane` spill em
 *   `gfx1150`, `gfx1151` e `gfx1152`).
 */
__global__ __launch_bounds__(256, 2)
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
    constexpr uint32_t LOTE_T = 16u;
    const uint32_t t_base = blockIdx.y * LOTE_T;
    if (t_base >= tokens) return;
    const uint32_t n_lote = ((tokens - t_base) < LOTE_T) ? (tokens - t_base) : LOTE_T;

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;   // 0..7
    const uint32_t lane = tid & 31u;  // 0..31

    __shared__ float lds_x_ex[LOTE_T][G15_EXATAS];
    __shared__ alignas(16) int8_t lds_x_rem_q8[G15_NAO_EXATAS];
    __shared__ float lds_nx[LOTE_T];
    __shared__ float lds_l1_ex[LOTE_T];
    __shared__ float lds_scale_x[LOTE_T];
    __shared__ float lds_red_onda[8];
    __shared__ uint32_t lds_nfin_tok;
    __shared__ float lds_melhor_v[8][LOTE_T];
    __shared__ int32_t lds_melhor_id[8][LOTE_T];

    const bool eh_fq4_qat = (meta[0].esc_exatas < 0.0f);
    const bool qat_rigoroso = eh_fq4_qat && (fator_cota > 0.0f);

    const uint32_t total_ex = n_lote * G15_EXATAS;
    for (uint32_t idx = tid; idx < total_ex; idx += 256u) {
        const uint32_t lt = idx >> 6;
        const uint32_t col_ex = idx & 63u;
        lds_x_ex[lt][col_ex] = x_exatas[uint64_t(t_base + lt) * G15_EXATAS + col_ex];
    }
    if (tid < 8u * LOTE_T) {
        const uint32_t w = tid / LOTE_T;
        const uint32_t lt = tid % LOTE_T;
        lds_melhor_v[w][lt] = -INFINITY;
        lds_melhor_id[w][lt] = -1;
    }
    __syncthreads();

    const uint16_t* xr_base = x_rem + uint64_t(t_base) * G15_NAO_EXATAS;

    if (qat_rigoroso) {
        // Quantiza x_hat = float(q_x) * scale_x exatamente como dot_linha_exata_cabeca_onda32_g15 para cota Cauchy-Schwarz 100% δ = 0!
        for (uint32_t lt = 0u; lt < n_lote; ++lt) {
            if (tid == 0u) lds_nfin_tok = 0u;
            __syncthreads();

            float amax_loc = 0.0f;
            uint32_t nfin_loc = 0u;
            if (tid < G15_EXATAS) {
                const float v_ex = lds_x_ex[lt][tid];
                if (!isfinite(v_ex)) nfin_loc = 1u;
                const float av = fabsf(v_ex);
                if (av > amax_loc) amax_loc = av;
            }
            const uint16_t* xr_lt = xr_base + uint64_t(lt) * G15_NAO_EXATAS;
            for (uint32_t i = tid; i < G15_NAO_EXATAS; i += 256u) {
                const float xf = bf16_para_f32_g15(xr_lt[i]);
                if (!isfinite(xf)) nfin_loc = 1u;
                const float av = fabsf(xf);
                if (av > amax_loc) amax_loc = av;
            }
            if (nfin_loc != 0u) atomicOr(&lds_nfin_tok, 1u);
            amax_loc = max_onda32_g15(amax_loc);
            if (lane == 0u) lds_red_onda[onda] = amax_loc;
            __syncthreads();

            if (onda == 0u) {
                float mx = (lane < 8u) ? lds_red_onda[lane] : 0.0f;
                #pragma unroll
                for (int off = 4; off >= 1; off >>= 1) {
                    const float o = __shfl_xor(mx, off, 32);
                    if (o > mx) mx = o;
                }
                if (lane == 0u) {
                    lds_scale_x[lt] = (lds_nfin_tok != 0u) ? NAN : arredondar_escala_fp16_qat_g15(mx);
                }
            }
            __syncthreads();

            const float sc_x = lds_scale_x[lt];
            if (tid < G15_EXATAS) {
                const int8_t q_ex = quantizar_escalar_qat_int8_g15(lds_x_ex[lt][tid], sc_x);
                lds_x_ex[lt][tid] = static_cast<float>(q_ex) * sc_x;
            }
            float s2_hat = 0.0f;
            for (uint32_t i = tid; i < G15_NAO_EXATAS; i += 256u) {
                const int8_t q_r = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(xr_lt[i]), sc_x);
                if (n_lote == 1u) lds_x_rem_q8[i] = q_r;
                const float xh = static_cast<float>(q_r) * sc_x;
                s2_hat = fmaf(xh, xh, s2_hat);
            }
            s2_hat = somar_onda32_g15(s2_hat);
            if (lane == 0u) lds_red_onda[onda] = s2_hat;
            __syncthreads();

            if (onda == 0u) {
                float tot_s2 = (lane < 8u) ? lds_red_onda[lane] : 0.0f;
                #pragma unroll
                for (int off = 4; off >= 1; off >>= 1) tot_s2 += __shfl_xor(tot_s2, off, 32);
                if (lane == 0u) {
                    lds_nx[lt] = isfinite(sc_x) ? (sqrtf(tot_s2) * fator_cota) : NAN;
                }
            }
            __syncthreads();
        }
        for (uint32_t lt = onda; lt < n_lote; lt += 8u) {
            float s_abs = fabsf(lds_x_ex[lt][2u * lane]) + fabsf(lds_x_ex[lt][2u * lane + 1u]);
            s_abs = somar_onda32_g15(s_abs);
            if (lane == 0u) {
                const float l1_x_ex = s_abs * (1.0f + 8.0f * 1.1920929e-7f);
                lds_l1_ex[lt] = l1_x_ex * fator_cota;
            }
        }
        __syncthreads();
    } else {
        for (uint32_t lt = onda; lt < n_lote; lt += 8u) {
            float s_abs = fabsf(lds_x_ex[lt][2u * lane]) + fabsf(lds_x_ex[lt][2u * lane + 1u]);
            s_abs = somar_onda32_g15(s_abs);
            if (lane == 0u) {
                const float l1_x_ex = s_abs * (1.0f + 8.0f * 1.1920929e-7f);
                lds_l1_ex[lt] = l1_x_ex * fator_cota;
                lds_nx[lt] = norma_rem[t_base + lt] * fator_cota;
                lds_scale_x[lt] = 1.0f;
            }
        }
        __syncthreads();
    }

    const uint32_t passo_linhas = gridDim.x * 8u;

    for (uint32_t v = blockIdx.x * 8u + onda; v < G15_VOCAB; v += passo_linhas) {
        // Soma de 2 bits nas 412 palavras (16 elementos por palavra), lendo plano_2b uma única vez para o lote
        const uint32_t* p2b = plano_2b + uint64_t(v) * G15_PALAVRAS_2B_LINHA;
        float dot_2b[LOTE_T];
        #pragma unroll
        for (uint32_t lt = 0u; lt < LOTE_T; ++lt) {
            dot_2b[lt] = 0.0f;
        }

        if (qat_rigoroso && n_lote == 1u) {
            for (uint32_t p = lane; p < G15_PALAVRAS_2B_LINHA; p += 32u) {
                const uint32_t cods = p2b[p];
                const uint4 qv = reinterpret_cast<const uint4*>(lds_x_rem_q8)[p];
                const uint32_t qa[4] = {qv.x, qv.y, qv.z, qv.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t dw = qa[w];
                    #pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        const int j = w * 2 + b;
                        const float x0 = static_cast<float>(static_cast<int8_t>((dw >> (16 * b)) & 0xFFu));
                        const float x1 = static_cast<float>(static_cast<int8_t>((dw >> (16 * b + 8)) & 0xFFu));
                        const float q0 = float(int((cods >> (4 * j)) & 3u)) - 1.5f;
                        const float q1 = float(int((cods >> (4 * j + 2)) & 3u)) - 1.5f;
                        dot_2b[0] = fmaf(q0, x0, dot_2b[0]);
                        dot_2b[0] = fmaf(q1, x1, dot_2b[0]);
                    }
                }
            }
        } else {
            for (uint32_t p = lane; p < G15_PALAVRAS_2B_LINHA; p += 32u) {
                const uint32_t cods = p2b[p];
                const uint32_t base_c = p * 16u;
                float q0_arr[8];
                float q1_arr[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t c0 = (cods >> (4 * j)) & 3u;
                    const uint32_t c1 = (cods >> (4 * j + 2)) & 3u;
                    q0_arr[j] = float(int(c0)) - 1.5f;
                    q1_arr[j] = float(int(c1)) - 1.5f;
                }
                #pragma unroll
                for (uint32_t lt = 0u; lt < LOTE_T; ++lt) {
                    if (lt < n_lote) {
                        uint32_t off_xr = lt * G15_NAO_EXATAS + base_c;
                        asm volatile("" : "+v"(off_xr));
                        const uint16_t* xr = xr_base + off_xr;
                        const uint4 xv0 = *reinterpret_cast<const uint4*>(xr);
                        const uint4 xv1 = *reinterpret_cast<const uint4*>(xr + 8u);
                        const uint32_t xa[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
                        if (qat_rigoroso) {
                            float sc_x = lds_scale_x[lt];
                            asm volatile("" : "+v"(sc_x));
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const float x0 = static_cast<float>(quantizar_escalar_qat_int8_g15(
                                    bf16_para_f32_g15(uint16_t(xa[j])), sc_x)) * sc_x;
                                const float x1 = static_cast<float>(quantizar_escalar_qat_int8_g15(
                                    bf16_para_f32_g15(uint16_t(xa[j] >> 16)), sc_x)) * sc_x;
                                dot_2b[lt] = fmaf(q0_arr[j], x0, dot_2b[lt]);
                                dot_2b[lt] = fmaf(q1_arr[j], x1, dot_2b[lt]);
                            }
                        } else {
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                dot_2b[lt] = fmaf(q0_arr[j], bf16_para_f32_g15(uint16_t(xa[j])), dot_2b[lt]);
                                dot_2b[lt] = fmaf(q1_arr[j], bf16_para_f32_g15(uint16_t(xa[j] >> 16)), dot_2b[lt]);
                            }
                        }
                    }
                }
            }
        }

        // Soma exata das 64 colunas principais (2 por lane) + metadados da linha lidos uma única vez
        const int8_t* ex_row = exatas_i8 + uint64_t(v) * G15_EXATAS;
        const float ex0 = float(ex_row[2u * lane]);
        const float ex1 = float(ex_row[2u * lane + 1u]);
        MetaLinhaCabecaG15 mv{};
        if (lane == 0u) mv = meta[v];

        #pragma unroll
        for (uint32_t lt = 0u; lt < LOTE_T; ++lt) {
            if (lt < n_lote) {
                float dot_ex = ex0 * lds_x_ex[lt][2u * lane] +
                               ex1 * lds_x_ex[lt][2u * lane + 1u];
                dot_ex = somar_onda32_g15(dot_ex);
                const float d2b = somar_onda32_g15(dot_2b[lt]);

                if (lane == 0u) {
                    const float term_ex = dot_ex * fabsf(mv.esc_exatas);
                    const float mult_2b = (qat_rigoroso && n_lote == 1u) ? (mv.passo_2b * lds_scale_x[0]) : mv.passo_2b;
                    const float term_2b = d2b * mult_2b;
                    const float est = term_ex + term_2b;
                    float cota = est;
                    if (isnan(est) || isnan(lds_nx[lt])) {
                        cota = INFINITY;
                    } else if (fator_cota > 0.0f) {
                        const float margem_q = fmaf(mv.norma_erro_l2, lds_nx[lt], mv.margem_exatas_l1 * lds_l1_ex[lt]);
                        const float margem_ulp =
                            8.0f * 1.1920929e-7f * (fabsf(term_ex) + fabsf(term_2b) + margem_q) + 1.1754944e-38f;
                        cota = (est + margem_q) + margem_ulp;
                    }
                    const uint32_t t_abs = t_base + lt;
                    cotas_out[uint64_t(t_abs) * G15_VOCAB + v] = cota;
                    const float bv_onda = lds_melhor_v[onda][lt];
                    const int32_t bid_onda = lds_melhor_id[onda][lt];
                    if (isnan(est)) {
                        lds_melhor_v[onda][lt] = NAN;
                        lds_melhor_id[onda][lt] = -1;
                    } else if (!isnan(bv_onda) &&
                               (est > bv_onda || (est == bv_onda && (bid_onda < 0 || int32_t(v) < bid_onda)))) {
                        lds_melhor_v[onda][lt] = est;
                        lds_melhor_id[onda][lt] = int32_t(v);
                    }
                }
            }
        }
    }

    __syncthreads();

    if (tid < n_lote) {
        const uint32_t lt = tid;
        float bv = -INFINITY;
        int32_t bid = -1;
        for (uint32_t w = 0u; w < 8u; ++w) {
            const float v_w = lds_melhor_v[w][lt];
            const int32_t id_w = lds_melhor_id[w][lt];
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
        const uint32_t idx_blk = (t_base + lt) * gridDim.x + blockIdx.x;
        melhor_est_val[idx_blk] = bv;
        melhor_est_id[idx_blk] = bid;
    }
}

/**
 * Calcula o produto interno exato de uma linha `v` da `lm_head` residente contra `x_tok[6656]` usando 1 onda `wave32`.
 *
 * @param lm_bf16 `uint16_t[202048, 6656]` quando residente em BF16 (`nullptr` quando quantizada)
 * @param lm_mat descritor da matriz `lm_head` quantizada residente
 * @param vis_6b visão pré-aberta para `Int8Fixo6bPatch`
 * @param vis_bp visão pré-aberta para `BitpackInt8`
 * @param vis_delta visão SMEM pré-aberta para `MXFP4DeltaE8M0`
 * @param x_tok `[6656]` BF16 estado oculto normalizado do token
 * @param v índice da linha do vocabulário (`0 .. 202047`)
 * @param lane índice da lane na onda `wave32` (`0 .. 31`)
 * @return float produto interno linear bruto `<x_tok, w_v>` difundido para todas as lanes da onda
 * @llmdoc Em `MXFP4DeltaE8M0`, processa `32` colunas por lane (`1024` colunas/passo) decodificando `1` escala
 *   `Delta-E8M0` e `16 B` (`uint4`) de nibbles `E2M1` por grupo de `32` pesos com `0 B/lane` spill.
 */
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
    if (lm_mat.formato == FormatoMatrizGlimmer15::FractionalQ4G256 &&
        (lm_mat.reservado_pad[0] & FLAG_MATRIZ_G15_W4A16_BF16) == 0u) {
        // Receita QAT INT4w x INT8a com soma INT32 exata dentro de cada grupo gs=256 e acumulação FP32 sequencial g=0..25
        // (produzindo paridade 0 ULP bit-a-bit entre M = 1 e M >= 2 WMMA!).
        float amax_loc = 0.0f;
        uint32_t nfin_loc = 0u;
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x_tok);
        for (uint32_t g = 0u; g < 26u; ++g) {
            const uint4 xv = x_u4[g * 32u + lane];
            const uint32_t ws[4] = {xv.x, xv.y, xv.z, xv.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float x0 = bf16_para_f32_g15(static_cast<uint16_t>(ws[j]));
                const float x1 = bf16_para_f32_g15(static_cast<uint16_t>(ws[j] >> 16));
                if (!isfinite(x0) || !isfinite(x1)) nfin_loc = 1u;
                const float a0 = fabsf(x0);
                const float a1 = fabsf(x1);
                const float am = (a0 > a1) ? a0 : a1;
                if (am > amax_loc) amax_loc = am;
            }
        }
        amax_loc = max_onda32_g15(amax_loc);
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            nfin_loc |= __shfl_xor(nfin_loc, off, 32);
        }
        const float scale_x = (nfin_loc != 0u) ? NAN : arredondar_escala_fp16_qat_g15(amax_loc);

        const uint32_t bn16 = v >> 4;
        const uint32_t l16 = v & 15u;
        const uint32_t b = lane >> 2;    // 0..7 (bloco bk32 dentro do grupo de 256)
        const uint32_t sub = lane & 3u;  // 0..3 (palavra uint32_t dentro do uint4 de 16 B)
        const uint32_t* w_base_u32 = reinterpret_cast<const uint32_t*>(lm_mat.dados);
        constexpr size_t BLOCOS_K32 = G15_OCULTO >> 5;  // 208

        float acc_f32 = 0.0f;
        #pragma unroll 1
        for (uint32_t g = 0u; g < 26u; ++g) {
            const size_t off_u32 =
                ((size_t(bn16) * BLOCOS_K32 + size_t(g * 8u + b)) * 16u + size_t(l16)) * 4u + size_t(sub);
            const uint32_t w_dw = w_base_u32[off_u32];
            const int32_t w_lo = static_cast<int32_t>(w_dw & 0x0F0F0F0Fu);
            const int32_t w_hi = static_cast<int32_t>((w_dw >> 4) & 0x0F0F0F0Fu);

            const uint32_t col_lo = g * 256u + b * 32u + sub * 4u;
            const uint2 x_lo_u2 = *reinterpret_cast<const uint2*>(x_tok + col_lo);
            const uint2 x_hi_u2 = *reinterpret_cast<const uint2*>(x_tok + col_lo + 16u);

            const int8_t ql0 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(x_lo_u2.x)), scale_x);
            const int8_t ql1 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(x_lo_u2.x >> 16)), scale_x);
            const int8_t ql2 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(x_lo_u2.y)), scale_x);
            const int8_t ql3 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(x_lo_u2.y >> 16)), scale_x);

            const int8_t qh0 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(x_hi_u2.x)), scale_x);
            const int8_t qh1 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(x_hi_u2.x >> 16)), scale_x);
            const int8_t qh2 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(x_hi_u2.y)), scale_x);
            const int8_t qh3 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(x_hi_u2.y >> 16)), scale_x);

            const int32_t xq_lo = static_cast<int32_t>(empacotar_i8x4_u32_g15(ql0, ql1, ql2, ql3));
            const int32_t xq_hi = static_cast<int32_t>(empacotar_i8x4_u32_g15(qh0, qh1, qh2, qh3));
            int32_t sx_lane = int32_t(ql0) + int32_t(ql1) + int32_t(ql2) + int32_t(ql3) +
                              int32_t(qh0) + int32_t(qh1) + int32_t(qh2) + int32_t(qh3);
            int32_t dot_lane = __builtin_amdgcn_sudot4(true, xq_lo, false, w_lo, 0, false);
            dot_lane = __builtin_amdgcn_sudot4(true, xq_hi, false, w_hi, dot_lane, false);

            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                dot_lane += __shfl_xor(dot_lane, off, 32);
                sx_lane  += __shfl_xor(sx_lane, off, 32);
            }

            float sc_w = 0.0f;
            float off_w = 0.0f;
            extrair_scale_offset_fq4_g15(lm_mat.escalas_so_f16x2[size_t(v) * 26u + g], sc_w, off_w);
            acc_f32 = fmaf(static_cast<float>(dot_lane) + off_w * static_cast<float>(sx_lane), sc_w, acc_f32);
        }
        return acc_f32 * scale_x;
    }
    if (lm_mat.formato == FormatoMatrizGlimmer15::MXFP4DeltaE8M0) {
        const uint64_t base_elem = uint64_t(v) * G15_OCULTO;
        for (uint32_t c_base = 0u; c_base < G15_OCULTO; c_base += 1024u) {
            const uint32_t c = c_base + lane * 32u;
            if (c < G15_OCULTO) {
                const uint32_t idx_grupo32 = static_cast<uint32_t>((base_elem + uint64_t(c)) >> 5);
                const uint8_t cod_e8 = static_cast<uint8_t>(
                    mxfp4_delta_e8m0::ler_escala_delta_e8m0(vis_delta, idx_grupo32));
                const float esc = e8m0_para_f32_g15(cod_e8);
                const uint4 pk = *reinterpret_cast<const uint4*>(lm_mat.dados + ((base_elem + uint64_t(c)) >> 1));

                const uint4 xv0 = *reinterpret_cast<const uint4*>(x_tok + c);
                const uint4 xv1 = *reinterpret_cast<const uint4*>(x_tok + c + 8u);
                const uint4 xv2 = *reinterpret_cast<const uint4*>(x_tok + c + 16u);
                const uint4 xv3 = *reinterpret_cast<const uint4*>(x_tok + c + 24u);

                const uint32_t xa0[4] = {xv0.x, xv0.y, xv0.z, xv0.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc = fmaf(decodificar_nibble_e2m1_g15((pk.x >> (8 * j)) & 0xFu, esc),
                               bf16_para_f32_g15(uint16_t(xa0[j])), acc);
                    acc = fmaf(decodificar_nibble_e2m1_g15((pk.x >> (8 * j + 4)) & 0xFu, esc),
                               bf16_para_f32_g15(uint16_t(xa0[j] >> 16)), acc);
                }
                const uint32_t xa1[4] = {xv1.x, xv1.y, xv1.z, xv1.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc = fmaf(decodificar_nibble_e2m1_g15((pk.y >> (8 * j)) & 0xFu, esc),
                               bf16_para_f32_g15(uint16_t(xa1[j])), acc);
                    acc = fmaf(decodificar_nibble_e2m1_g15((pk.y >> (8 * j + 4)) & 0xFu, esc),
                               bf16_para_f32_g15(uint16_t(xa1[j] >> 16)), acc);
                }
                const uint32_t xa2[4] = {xv2.x, xv2.y, xv2.z, xv2.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc = fmaf(decodificar_nibble_e2m1_g15((pk.z >> (8 * j)) & 0xFu, esc),
                               bf16_para_f32_g15(uint16_t(xa2[j])), acc);
                    acc = fmaf(decodificar_nibble_e2m1_g15((pk.z >> (8 * j + 4)) & 0xFu, esc),
                               bf16_para_f32_g15(uint16_t(xa2[j] >> 16)), acc);
                }
                const uint32_t xa3[4] = {xv3.x, xv3.y, xv3.z, xv3.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc = fmaf(decodificar_nibble_e2m1_g15((pk.w >> (8 * j)) & 0xFu, esc),
                               bf16_para_f32_g15(uint16_t(xa3[j])), acc);
                    acc = fmaf(decodificar_nibble_e2m1_g15((pk.w >> (8 * j + 4)) & 0xFu, esc),
                               bf16_para_f32_g15(uint16_t(xa3[j] >> 16)), acc);
                }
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
 * @param lm_bf16 `uint16_t[202048, 6656]` quando residente em BF16 (`nullptr` quando quantizada)
 * @param lm_mat descritor da matriz `lm_head` quantizada residente
 * @param x_in `[M, 6656]` BF16 estado oculto normalizado
 * @param melhor_est_val `[M, num_blocos_triagem]` FP32 estimativas líderes parciais
 * @param melhor_est_id `[M, num_blocos_triagem]` `int32_t` IDs líderes parciais
 * @param num_blocos_triagem número de CTAs da passada de triagem
 * @param corte_exato_out `[M]` FP32 logit linear exato da linha líder
 * @param id_lider_out `[M]` `int32_t` ID da linha líder
 * @param tokens quantidade `M` de tokens
 * @return void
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
 * @param lm_bf16 `uint16_t[202048, 6656]` quando residente em BF16 (`nullptr` quando quantizada)
 * @param lm_mat descritor da matriz `lm_head` quantizada residente
 * @param x_in `[M, 6656]` BF16 estado oculto normalizado
 * @param cotas `[M, 202048]` FP32 cotas superiores por linha
 * @param corte_exato `[M]` FP32 logit exato da linha líder
 * @param id_lider `[M]` `int32_t` ID da linha líder
 * @param parc_val_out `[M, gridDim.x]` FP32 melhor logit parcial por CTA
 * @param parc_id_out `[M, gridDim.x]` `int32_t` melhor ID parcial por CTA
 * @param tokens quantidade `M` de tokens
 * @return void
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

/**
 * Reduz os `num_blocos` resultados parciais por CTA para `argmax_out[M]`.
 *
 * @param parc_val `[M, num_blocos]` FP32 maiores valores parciais por CTA
 * @param parc_id `[M, num_blocos]` `int32_t` IDs vencedores parciais por CTA
 * @param num_blocos quantidade de CTAs parciais por token (`80`)
 * @param argmax_out `[M]` `int32_t` ID vencedor global por token (`-1` em caso de não-finito)
 * @param tokens quantidade `M` de tokens
 * @return void
 * @llmdoc Grid: `(tokens)`, Block: `(64)` (`0 B/lane` spill). Desempata pelo menor ID de vocabulário.
 */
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
 * Converte dois inteiros `int8_t` em um par empacotado `BF16x2` (`uint32_t`) com exatidão `0 ULP` (zero arredondamento).
 *
 * @param q0 primeiro peso `int8_t` (`[-128, +127]`)
 * @param q1 segundo peso `int8_t` (`[-128, +127]`)
 * @return uint32_t palavra little-endian contendo `bf16(q0)` nos `16` bits baixos e `bf16(q1)` nos `16` bits altos
 * @llmdoc Todo inteiro em `[-128, +127]` possui no máximo `7` bits significativos após o bit implícito IEEE-754,
 *   deixando os `16` bits baixos do `FP32` identicamente nulos (`0 ULP` em `BF16`).
 */
__device__ __forceinline__ uint32_t empacotar_i8x2_bf16_exato_g15(int8_t q0, int8_t q1) noexcept {
    const uint32_t u0 = __float_as_uint(static_cast<float>(int(q0))) >> 16;
    const uint32_t u1 = __float_as_uint(static_cast<float>(int(q1))) & 0xFFFF0000u;
    return u0 | u1;
}

/**
 * Converte `16` bytes `int8_t` empacotados em `uint4` para `16` valores `BF16` exatos (`0 ULP`) em dois `uint4`.
 *
 * @param qv pacote `uint4` contendo `16` pesos `int8_t` consecutivos
 * @param out_lo recebe os primeiros `8` pesos `BF16` (`16 B`)
 * @param out_hi recebe os últimos `8` pesos `BF16` (`16 B`)
 * @return void
 * @llmdoc Preserva a ordem little-endian exata dos `16` elementos para escrita vetorizada `ds_write_b128` em LDS.
 */
__device__ __forceinline__ void converter_uint4_i8_para_bf16_g15(
    const uint4& qv,
    uint4& out_lo,
    uint4& out_hi
) noexcept {
    auto par_lo = [](uint32_t w) noexcept -> uint32_t {
        return empacotar_i8x2_bf16_exato_g15(
            static_cast<int8_t>(w & 0xFFu),
            static_cast<int8_t>((w >> 8) & 0xFFu));
    };
    auto par_hi = [](uint32_t w) noexcept -> uint32_t {
        return empacotar_i8x2_bf16_exato_g15(
            static_cast<int8_t>((w >> 16) & 0xFFu),
            static_cast<int8_t>((w >> 24) & 0xFFu));
    };
    out_lo = make_uint4(par_lo(qv.x), par_hi(qv.x), par_lo(qv.y), par_hi(qv.y));
    out_hi = make_uint4(par_lo(qv.z), par_hi(qv.z), par_lo(qv.w), par_hi(qv.w));
}

/**
 * Desempacota `32` pesos `Int8-6b-Patch` já pré-carregados em registradores (`6 × uint32_t` de `base6b_u32` + metadados
 * do superbloco `sb512`) diretamente para `4 × uint4` `BF16` exatos (`0 ULP`), sem array indexado dinamicamente (`0 B/lane` scratch).
 *
 * @param vis_6b visão `Int8-6b-Patch` da `lm_head`
 * @param w6b `6` palavras `uint32_t` pré-carregadas de `vis_6b.base6b_u32` (`32` pesos consecutivos)
 * @param base_sb `vis_6b.sb_ptr[sb512]` pré-carregado
 * @param fim_sb `vis_6b.sb_ptr[sb512 + 1]` pré-carregado
 * @param marcos `vis_6b.sb_marcos[sb512]` pré-carregado
 * @param g_em_sb índice `0..7` do grupo de `64` pesos dentro do superbloco `512`
 * @param sub32_no_grp deslocamento `0` ou `32` dentro do grupo de `64` pesos
 * @param out_bf16 recebe `4 × uint4` (`32` pesos `BF16` sem escala)
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Aplica `patch1b` diretamente em `8` registradores `uint32_t` por deslocamento de bits constante, impedindo spill para scratch.
 */
__device__ __forceinline__ void decodificar_32_p6b_prefetch_bf16_g15(
    const p6b_g15::VisaoInt8Fixo6bPatch& vis_6b,
    const uint32_t (&w6b)[6],
    uint32_t base_sb,
    uint32_t fim_sb,
    uint64_t marcos,
    uint32_t g_em_sb,
    uint32_t sub32_no_grp,
    uint4 (&out_bf16)[4]
) noexcept {
    uint32_t dw[8] = {};
    #pragma unroll
    for (int metade = 0; metade < 2; ++metade) {
        const uint32_t u0 = w6b[metade * 3 + 0];
        const uint32_t u1 = w6b[metade * 3 + 1];
        const uint32_t u2 = w6b[metade * 3 + 2];
        uint8_t b[16];
        #pragma unroll
        for (int i = 0; i < 5; ++i) {
            b[i]      = uint8_t(int8_t(int32_t(u0 << (26 - 6 * i)) >> 26));
            b[5 + i]  = uint8_t(int8_t(int32_t(u1 << (26 - 6 * i)) >> 26));
            b[10 + i] = uint8_t(int8_t(int32_t(u2 << (26 - 6 * i)) >> 26));
        }
        const uint32_t u15 = ((u0 >> 30) & 3u) | (((u1 >> 30) & 3u) << 2) | (((u2 >> 30) & 3u) << 4);
        b[15] = uint8_t(int8_t(int32_t(u15 << 26) >> 26));
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            dw[metade * 4 + w] = uint32_t(b[4 * w + 0]) |
                                 (uint32_t(b[4 * w + 1]) << 8) |
                                 (uint32_t(b[4 * w + 2]) << 16) |
                                 (uint32_t(b[4 * w + 3]) << 24);
        }
    }

    const uint32_t ini_g = (g_em_sb == 0u) ? base_sb : (base_sb + uint32_t((marcos >> (9u * (g_em_sb - 1u))) & 0x1FFull));
    const uint32_t fim_g = (g_em_sb == 7u) ? fim_sb  : (base_sb + uint32_t((marcos >> (9u * g_em_sb)) & 0x1FFull));
    for (uint32_t p = ini_g; p < fim_g; ++p) {
        const uint8_t cod = vis_6b.patch1b[p];
        const uint32_t col6 = uint32_t(cod >> 2);
        if (col6 >= sub32_no_grp && col6 < sub32_no_grp + 32u) {
            const uint32_t k = col6 - sub32_no_grp;
            const uint32_t wi = k >> 2;
            const uint32_t sh = (k & 3u) * 8u;
            const uint32_t m_clr = ~(0xC0u << sh);
            const uint32_t b_hi = uint32_t(cod & 3u) << (sh + 6u);
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (wi == j) dw[j] = (dw[j] & m_clr) | b_hi;
            }
        }
    }

    converter_uint4_i8_para_bf16_g15(make_uint4(dw[0], dw[1], dw[2], dw[3]), out_bf16[0], out_bf16[1]);
    converter_uint4_i8_para_bf16_g15(make_uint4(dw[4], dw[5], dw[6], dw[7]), out_bf16[2], out_bf16[3]);
}

/**
 * GEMM WMMA BF16 pipelined `0 ULP` + `argmax` persistente (e materialização opcional de `logits_softcap_out`) para
 * `lm_head` `[202048, 6656]` em `verify(M = 1..16)`.
 *
 * @param lm_bf16 `uint16_t[202048, 6656]` quando residente em BF16 (`nullptr` quando quantizada)
 * @param lm_mat descritor residente da `lm_head` (`INT8PorCanal`, `Int8Fixo6bPatch`, `BitpackInt8`, `MXFP4`, `W4A16`)
 * @param x_in `[tokens, 6656]` BF16 estado oculto pós-norma final (`1 <= tokens <= 16`)
 * @param tokens quantidade `M` de posições (`1 <= tokens <= 16`)
 * @param melhor_val_bloco `[tokens, gridDim.x]` FP32 maior logit linear bruto parcial do CTA (`nullptr` se omitido)
 * @param melhor_id_bloco `[tokens, gridDim.x]` `int32_t` ID vencedor parcial do CTA (`nullptr` se omitido)
 * @param logits_softcap_out `[tokens, 202048]` FP32 saída opcional de logits pós-softcap na mesma passada (`nullptr` se omitido)
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid persistente: `(80)`, Block: `(256)` (`__launch_bounds__(256, 2)`, `8` ondas `wave32`), ladrilho
 *   `BM = 16, BN = 64, BK = 128` (`6656 = 52 * 128` exato) com Split-K2 intra-CTA, software pipelining via
 *   `barreira_lds_g15()`, leituras LDS vetorizadas `fragmento_lds_g15` (`ds_load_b128`) e `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 2)
inline void glimmer15_cabeca_argmax_wmma_m16(
    const uint16_t* __restrict__ lm_bf16,
    MatrizDensaGlimmer15GPU lm_mat,
    const uint16_t* __restrict__ x_in,
    uint32_t tokens,
    float* __restrict__ melhor_val_bloco,
    int32_t* __restrict__ melhor_id_bloco,
    float* __restrict__ logits_softcap_out = nullptr
) {
    if (tokens == 0u) return;
    const uint32_t n_tok = (tokens > 16u) ? 16u : tokens;
    const uint32_t tid = threadIdx.x;        // 0..255
    const uint32_t onda = tid >> 5;          // 0..7
    const uint32_t lane = tid & 31u;         // 0..31
    const uint32_t lane16 = lane & 15u;      // 0..15
    const uint32_t metade = lane >> 4;       // 0..1

    if (lm_bf16 == nullptr && !lm_mat.pronta()) {
        if (tid < n_tok && melhor_val_bloco != nullptr && melhor_id_bloco != nullptr) {
            melhor_val_bloco[tid * gridDim.x + blockIdx.x] = NAN;
            melhor_id_bloco[tid * gridDim.x + blockIdx.x] = -1;
        }
        return;
    }

    const bool eh_bf16_direto = (lm_bf16 != nullptr) || (lm_mat.formato == FormatoMatrizGlimmer15::BF16Denso);
    const uint16_t* const base_bf16 = (lm_bf16 != nullptr)
        ? lm_bf16
        : reinterpret_cast<const uint16_t*>(lm_mat.dados);
    const bool eh_i8_linear = (lm_bf16 == nullptr) && (lm_mat.formato == FormatoMatrizGlimmer15::INT8PorCanal);
    const bool eh_6b = (lm_bf16 == nullptr) && (lm_mat.formato == FormatoMatrizGlimmer15::Int8Fixo6bPatch);
    const bool eh_mxfp4 = (lm_bf16 == nullptr) &&
                          (lm_mat.formato == FormatoMatrizGlimmer15::MXFP4DeltaE8M0 ||
                           lm_mat.formato == FormatoMatrizGlimmer15::MXFP4Bloco32);
    const bool eh_delta = (lm_bf16 == nullptr) && (lm_mat.formato == FormatoMatrizGlimmer15::MXFP4DeltaE8M0);
    const bool eh_fq4 = (lm_bf16 == nullptr) && (lm_mat.formato == FormatoMatrizGlimmer15::FractionalQ4G256);
    const bool eh_int8 = (lm_bf16 == nullptr) &&
                         (lm_mat.formato == FormatoMatrizGlimmer15::INT8PorCanal ||
                          lm_mat.formato == FormatoMatrizGlimmer15::Int8Fixo6bPatch ||
                          lm_mat.formato == FormatoMatrizGlimmer15::BitpackInt8);

    constexpr uint32_t PASSO_K = 136u;
    alignas(16) __shared__ uint16_t lds_x[16][PASSO_K];
    alignas(16) __shared__ uint16_t lds_w[64][PASSO_K];
    __shared__ float lds_split[16][66];
    __shared__ int32_t lds_cand_id[16][66];

    const uint32_t t_ld_x = tid >> 4;             // 0..15
    const uint32_t c_ld_x = (tid & 15u) * 8u;     // 0, 8, ..., 120

    // Em FractionalQ4G256 W4A16, realinha (v_rel, sub_k32) para leitura coalescida de 256 B por meia-onda
    const uint32_t v_rel = eh_fq4 ? (((tid >> 4) & 3u) * 16u + (tid & 15u)) : (tid >> 2);
    const uint32_t sub_k32 = eh_fq4 ? (tid >> 6) : (tid & 3u);
    const uint32_t c_ld_w = sub_k32 * 32u;        // 0, 32, 64, 96

    const uint32_t metade_k = onda >> 2;          // 0 ou 1
    const uint32_t wn = (onda & 3u) * 16u;        // 0, 16, 32, 48
    const uint32_t k_ini_onda = metade_k * 64u;   // 0 ou 64

    float best_val[8];
    int32_t best_id[8];
    uint32_t viu_nfin_mask = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        best_val[i] = -INFINITY;
        best_id[i] = -1;
    }

    const uint32_t passo_vocab = gridDim.x * 64u;
    for (uint32_t v_base = blockIdx.x * 64u; v_base < G15_VOCAB; v_base += passo_vocab) {
        const uint32_t v_abs_ld = v_base + v_rel;
        const bool v_ld_valido = (v_abs_ld < G15_VOCAB);
        v8f32_g15 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        uint4 pf_x = make_uint4(0u, 0u, 0u, 0u);
        uint4 pf_w0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 pf_w1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 pf_w2 = make_uint4(0u, 0u, 0u, 0u);
        uint4 pf_w3 = make_uint4(0u, 0u, 0u, 0u);
        uint32_t pf_6b[6] = {};
        uint32_t pf_sbp0 = 0u;
        uint32_t pf_sbp1 = 0u;
        uint64_t pf_marcos = 0ull;
        PrefetchEscalaMXFP4G15 pf_esc{0u, 0u};

        auto emitir_prefetch = [&](uint32_t k0) __attribute__((always_inline)) {
            pf_x = (t_ld_x < n_tok)
                ? *reinterpret_cast<const uint4*>(x_in + uint64_t(t_ld_x) * G15_OCULTO + k0 + c_ld_x)
                : make_uint4(0u, 0u, 0u, 0u);
            if (!v_ld_valido) return;
            const uint32_t col_k = k0 + c_ld_w;
            const uint64_t idx_elem = uint64_t(v_abs_ld) * G15_OCULTO + uint64_t(col_k);
            if (eh_bf16_direto) {
                const uint4* src = reinterpret_cast<const uint4*>(base_bf16 + idx_elem);
                pf_w0 = src[0];
                pf_w1 = src[1];
                pf_w2 = src[2];
                pf_w3 = src[3];
            } else if (eh_i8_linear) {
                const uint4* src = reinterpret_cast<const uint4*>(lm_mat.dados + idx_elem);
                pf_w0 = src[0];
                pf_w1 = src[1];
            } else if (eh_6b) {
                const auto vis_6b = p6b_g15::abrir_visao_int8_6b_patch(lm_mat.dados);
                const uint64_t idx_pac16 = idx_elem >> 4;
                const uint32_t* p3 = vis_6b.base6b_u32 + idx_pac16 * 3ull;
                #pragma unroll
                for (int u = 0; u < 6; ++u) pf_6b[u] = p3[u];
                const uint64_t sb512 = idx_elem >> 9;
                pf_sbp0 = vis_6b.sb_ptr[sb512];
                pf_sbp1 = vis_6b.sb_ptr[sb512 + 1ull];
                pf_marcos = vis_6b.sb_marcos[sb512];
            } else if (eh_mxfp4) {
                const uint32_t num_sb_delta = eh_delta ? reinterpret_cast<const uint32_t*>(lm_mat.escalas_e8m0)[2] : 0u;
                const uint32_t* const delta_cab_u32 = reinterpret_cast<const uint32_t*>(lm_mat.escalas_e8m0 + 16u);
                const uint32_t* const delta_b0_u32 = reinterpret_cast<const uint32_t*>(
                    lm_mat.escalas_e8m0 + 16u + size_t(num_sb_delta) * 8u);
                const uint32_t idx_g = static_cast<uint32_t>(idx_elem >> 5);
                pf_w0 = reinterpret_cast<const uint4*>(lm_mat.dados)[idx_g];
                pf_esc = pedir_escala_mxfp4_g15(eh_delta, lm_mat.escalas_e8m0, delta_cab_u32, delta_b0_u32, idx_g);
            }
        };

        auto publicar_lds = [&](uint32_t k0) __attribute__((always_inline)) {
            *reinterpret_cast<uint4*>(&lds_x[t_ld_x][c_ld_x]) = pf_x;
            uint4* dst_w = reinterpret_cast<uint4*>(&lds_w[v_rel][c_ld_w]);
            if (!v_ld_valido) {
                const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                dst_w[0] = zero4;
                dst_w[1] = zero4;
                dst_w[2] = zero4;
                dst_w[3] = zero4;
                return;
            }
            const uint32_t col_k = k0 + c_ld_w;
            if (eh_bf16_direto) {
                dst_w[0] = pf_w0;
                dst_w[1] = pf_w1;
                dst_w[2] = pf_w2;
                dst_w[3] = pf_w3;
            } else if (eh_i8_linear) {
                uint4 b0, b1, b2, b3;
                converter_uint4_i8_para_bf16_g15(pf_w0, b0, b1);
                converter_uint4_i8_para_bf16_g15(pf_w1, b2, b3);
                dst_w[0] = b0;
                dst_w[1] = b1;
                dst_w[2] = b2;
                dst_w[3] = b3;
            } else if (eh_6b) {
                const auto vis_6b = p6b_g15::abrir_visao_int8_6b_patch(lm_mat.dados);
                const uint64_t idx_elem = uint64_t(v_abs_ld) * G15_OCULTO + uint64_t(col_k);
                const uint32_t g_em_sb = uint32_t((idx_elem >> 6) & 7ull);
                const uint32_t sub32_no_grp = col_k & 32u;
                uint4 w_bf16[4];
                decodificar_32_p6b_prefetch_bf16_g15(
                    vis_6b, pf_6b, pf_sbp0, pf_sbp1, pf_marcos, g_em_sb, sub32_no_grp, w_bf16);
                #pragma unroll
                for (int d = 0; d < 4; ++d) dst_w[d] = w_bf16[d];
            } else if (eh_mxfp4) {
                const uint32_t idx_g = static_cast<uint32_t>((uint64_t(v_abs_ld) * G15_OCULTO + uint64_t(col_k)) >> 5);
                const uint32_t cod_e8 = resolver_escala_mxfp4_g15(eh_delta, lm_mat.escalas_e8m0, pf_esc, idx_g);
                uint4 w_bf16[4];
                decodificar_grupo_mxfp4_bf16_g15(pf_w0, cod_e8, w_bf16);
                #pragma unroll
                for (int d = 0; d < 4; ++d) dst_w[d] = w_bf16[d];
            } else {
                p6b_g15::VisaoInt8Fixo6bPatch vis_6b;
                bitpack_int8_lossless::VisaoBitpackInt8 vis_bp;
                mxfp4_delta_e8m0::VisaoDeltaE8M0 vis_delta;
                abrir_visoes_matriz_g15(lm_mat, vis_6b, vis_bp, vis_delta);
                uint4 w_bf16[4];
                decodificar_32_pesos_bf16_g15(lm_mat, vis_6b, vis_bp, vis_delta, v_abs_ld, col_k, w_bf16);
                #pragma unroll
                for (int d = 0; d < 4; ++d) dst_w[d] = w_bf16[d];
            }
        };

        emitir_prefetch(0u);
        #pragma unroll 1
        for (uint32_t k0 = 0u; k0 < G15_OCULTO; k0 += 128u) {
            publicar_lds(k0);
            if (k0 + 128u < G15_OCULTO) {
                emitir_prefetch(k0 + 128u);
            }
            barreira_lds_g15();

            #pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t ks = k_ini_onda + sub * 16u;
                const v16bf16_g15 fa = fragmento_lds_g15(&lds_x[0][0], lane16, ks, PASSO_K);
                const v16bf16_g15 fb = fragmento_lds_g15(&lds_w[0][0], wn + lane16, ks, PASSO_K);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa, fb, acc);
            }
            barreira_lds_g15();
        }

        // Redução Split-K2 em FP32 + escala por linha + gravação opcional de logits softcap + atualização de argmax
        const uint32_t col_v = wn + lane16;
        if (metade_k == 1u) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                lds_split[uint32_t(2 * i) + metade][col_v] = acc[i];
            }
        }
        barreira_lds_g15();

        if (metade_k == 0u) {
            const uint32_t v_abs = v_base + col_v;
            if (v_abs < G15_VOCAB) {
                const float esc_v = eh_int8 ? lm_mat.escalas_f32[v_abs] : 1.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t t = uint32_t(2 * i) + metade;
                    if (t < n_tok) {
                        const float val = (acc[i] + lds_split[t][col_v]) * esc_v;
                        if (logits_softcap_out != nullptr) {
                            logits_softcap_out[uint64_t(t) * G15_VOCAB + v_abs] =
                                isfinite(val) ? softcap_logit_g15(val) : NAN;
                        }
                        const uint32_t bit = 1u << uint32_t(i);
                        if (!isfinite(val)) {
                            viu_nfin_mask |= bit;
                        } else if ((viu_nfin_mask & bit) == 0u) {
                            if (val > best_val[i] ||
                                (val == best_val[i] && (best_id[i] < 0 || int32_t(v_abs) < best_id[i]))) {
                                best_val[i] = val;
                                best_id[i] = int32_t(v_abs);
                            }
                        }
                    }
                }
            }
        }
        barreira_lds_g15();
    }

    if (melhor_val_bloco == nullptr || melhor_id_bloco == nullptr) return;

    // Reduz os 64 vencedores parciais do CTA (col_v = 0..63 nas ondas 0..3) para 1 vencedor por token t < n_tok
    if (metade_k == 0u) {
        const uint32_t col_v = wn + lane16;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t t = uint32_t(2 * i) + metade;
            if (t < n_tok) {
                const bool nfin = ((viu_nfin_mask & (1u << uint32_t(i))) != 0u);
                lds_split[t][col_v] = nfin ? NAN : best_val[i];
                lds_cand_id[t][col_v] = nfin ? -1 : best_id[i];
            }
        }
    }
    __syncthreads();

    if (tid < n_tok) {
        const uint32_t t = tid;
        float fv = -INFINITY;
        int32_t fid = -1;
        for (uint32_t c = 0u; c < 64u; ++c) {
            const float vc = lds_split[t][c];
            const int32_t idc = lds_cand_id[t][c];
            if (isnan(vc)) {
                fv = NAN;
                fid = -1;
                break;
            }
            if (idc >= 0 && (vc > fv || (vc == fv && (fid < 0 || idc < fid)))) {
                fv = vc;
                fid = idc;
            }
        }
        melhor_val_bloco[t * gridDim.x + blockIdx.x] = fv;
        melhor_id_bloco[t * gridDim.x + blockIdx.x] = fid;
    }
}

/**
 * GEMM WMMA BF16 pipelined `0 ULP` + `argmax` persistente para `lm_head` `[202048, 6656]` em lotes `17 <= tokens <= 64`
 * (`BM ∈ {32, 64}, BN = 32, BK = 128`, `Split-K2` intra-CTA) para checkpoints não-QAT (`BF16`, `INT8`, `6b-Patch`, `MXFP4`,
 * `W4A16`), lendo os pesos da `lm_head` estritamente `1,0×` sem fatiar `n_pos` em múltiplos de `16`.
 *
 * @tparam BM altura do ladrilho de posições `M` (`32u` para `17..32`, `64u` para `33..64`)
 * @param lm_bf16 `uint16_t[202048, 6656]` quando residente em BF16 (`nullptr` quando quantizada)
 * @param lm_mat descritor residente da `lm_head`
 * @param x_in `[tokens, 6656]` BF16 estado oculto pós-norma final (`1 <= tokens <= BM`)
 * @param tokens quantidade `M` de posições (`1 <= tokens <= BM`)
 * @param melhor_val_bloco `[tokens, gridDim.x]` FP32 maior logit linear bruto parcial do CTA (`nullptr` se omitido)
 * @param melhor_id_bloco `[tokens, gridDim.x]` `int32_t` ID vencedor parcial do CTA (`nullptr` se omitido)
 * @param logits_softcap_out `[tokens, 202048]` FP32 saída opcional de logits pós-softcap na mesma passada (`nullptr` se omitido)
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid persistente: `(80)`, Block: `(256)` (`__launch_bounds__(256, 2)`), `Split-K2` × `2` grupos `M` × `2`
 *   ladrilhos `N16` (`BN = 32`), `0 ULP` idêntico a `glimmer15_cabeca_argmax_wmma_m16` e `0 B/lane` scratch/spill.
 */
template <uint32_t BM>
__global__ __launch_bounds__(256, 2)
inline void glimmer15_cabeca_argmax_wmma_bf16_lote(
    const uint16_t* __restrict__ lm_bf16,
    MatrizDensaGlimmer15GPU lm_mat,
    const uint16_t* __restrict__ x_in,
    uint32_t tokens,
    float* __restrict__ melhor_val_bloco,
    int32_t* __restrict__ melhor_id_bloco,
    float* __restrict__ logits_softcap_out = nullptr
) {
    static_assert(BM == 32u || BM == 64u, "glimmer15_cabeca_argmax_wmma_bf16_lote requires BM == 32 or BM == 64");
    constexpr uint32_t SUB_M = BM / 32u;
    constexpr uint32_t PASSOS_X = BM / 16u;

    if (tokens == 0u) return;
    const uint32_t n_tok = (tokens > BM) ? BM : tokens;
    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t metade = lane >> 4;

    if (lm_bf16 == nullptr && !lm_mat.pronta()) {
        if (tid < n_tok && melhor_val_bloco != nullptr && melhor_id_bloco != nullptr) {
            melhor_val_bloco[tid * gridDim.x + blockIdx.x] = NAN;
            melhor_id_bloco[tid * gridDim.x + blockIdx.x] = -1;
        }
        return;
    }

    const bool eh_bf16_direto = (lm_bf16 != nullptr) || (lm_mat.formato == FormatoMatrizGlimmer15::BF16Denso);
    const uint16_t* const base_bf16 = (lm_bf16 != nullptr)
        ? lm_bf16
        : reinterpret_cast<const uint16_t*>(lm_mat.dados);
    const bool eh_i8_linear = (lm_bf16 == nullptr) && (lm_mat.formato == FormatoMatrizGlimmer15::INT8PorCanal);
    const bool eh_mxfp4 = (lm_bf16 == nullptr) &&
                          (lm_mat.formato == FormatoMatrizGlimmer15::MXFP4DeltaE8M0 ||
                           lm_mat.formato == FormatoMatrizGlimmer15::MXFP4Bloco32);
    const bool eh_delta = (lm_bf16 == nullptr) && (lm_mat.formato == FormatoMatrizGlimmer15::MXFP4DeltaE8M0);
    const bool eh_fq4 = (lm_bf16 == nullptr) && (lm_mat.formato == FormatoMatrizGlimmer15::FractionalQ4G256);
    const bool eh_int8 = (lm_bf16 == nullptr) &&
                         (lm_mat.formato == FormatoMatrizGlimmer15::INT8PorCanal ||
                          lm_mat.formato == FormatoMatrizGlimmer15::Int8Fixo6bPatch ||
                          lm_mat.formato == FormatoMatrizGlimmer15::BitpackInt8);

    union alignas(16) LDSUniaoXouSplit {
        uint4 x_u4[BM][16];
        struct {
            float split[BM][34];
            int32_t cand_id[BM][34];
        } red;
    };
    __shared__ LDSUniaoXouSplit lds_u;
    __shared__ alignas(16) uint16_t lds_w[32][136];

    const uint32_t r_x0 = tid >> 4;
    const uint32_t c_u4 = tid & 15u;
    const uint32_t c_swz_x = c_u4 ^ ((r_x0 & 7u) << 1);
    const uint32_t swz_l16 = (lane16 & 7u) << 1;

    const bool w_ativo_ld = (tid < 128u);
    const uint32_t tid128 = tid & 127u;
    const uint32_t v_rel = eh_fq4 ? (((tid128 >> 4) & 1u) * 16u + (tid128 & 15u)) : (tid128 >> 2);
    const uint32_t sub_k32 = eh_fq4 ? (tid128 >> 5) : (tid128 & 3u);
    const uint32_t c_ld_w = sub_k32 * 32u;

    const uint32_t metade_k = onda >> 2;
    const uint32_t wm_grp = (onda >> 1) & 1u;
    const uint32_t wn = (onda & 1u) * 16u;
    const uint32_t k_ini_onda = metade_k * 64u;

    float best_val[SUB_M][8];
    int32_t best_id[SUB_M][8];
    uint32_t viu_nfin_mask = 0u;
    #pragma unroll
    for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            best_val[sm][i] = -INFINITY;
            best_id[sm][i] = -1;
        }
    }

    using v8u32_loc = uint32_t __attribute__((ext_vector_type(8)));
    const uint32_t passo_vocab = gridDim.x * 32u;
    for (uint32_t v_base = blockIdx.x * 32u; v_base < G15_VOCAB; v_base += passo_vocab) {
        const uint32_t v_abs_ld = v_base + v_rel;
        const bool v_ld_valido = w_ativo_ld && (v_abs_ld < G15_VOCAB);
        v8f32_g15 acc[SUB_M];
        #pragma unroll
        for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
            acc[sm] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }

        #pragma unroll 1
        for (uint32_t k0 = 0u; k0 < G15_OCULTO; k0 += 128u) {
            #pragma unroll
            for (uint32_t px = 0u; px < PASSOS_X; ++px) {
                const uint32_t r = px * 16u + r_x0;
                lds_u.x_u4[r][c_swz_x] = (r < n_tok)
                    ? *reinterpret_cast<const uint4*>(x_in + uint64_t(r) * G15_OCULTO + k0 + c_u4 * 8u)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            if (w_ativo_ld) {
                uint4* dst_w = reinterpret_cast<uint4*>(&lds_w[v_rel][c_ld_w]);
                if (!v_ld_valido) {
                    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                    dst_w[0] = zero4; dst_w[1] = zero4; dst_w[2] = zero4; dst_w[3] = zero4;
                } else {
                    const uint32_t col_k = k0 + c_ld_w;
                    const uint64_t idx_elem = uint64_t(v_abs_ld) * G15_OCULTO + uint64_t(col_k);
                    if (eh_bf16_direto) {
                        const uint4* src = reinterpret_cast<const uint4*>(base_bf16 + idx_elem);
                        dst_w[0] = src[0]; dst_w[1] = src[1]; dst_w[2] = src[2]; dst_w[3] = src[3];
                    } else if (eh_i8_linear) {
                        const uint4* src = reinterpret_cast<const uint4*>(lm_mat.dados + idx_elem);
                        uint4 b0, b1, b2, b3;
                        converter_uint4_i8_para_bf16_g15(src[0], b0, b1);
                        converter_uint4_i8_para_bf16_g15(src[1], b2, b3);
                        dst_w[0] = b0; dst_w[1] = b1; dst_w[2] = b2; dst_w[3] = b3;
                    } else if (eh_mxfp4) {
                        const uint32_t num_sb_delta = eh_delta ? reinterpret_cast<const uint32_t*>(lm_mat.escalas_e8m0)[2] : 0u;
                        const uint32_t* const delta_cab_u32 = reinterpret_cast<const uint32_t*>(lm_mat.escalas_e8m0 + 16u);
                        const uint32_t* const delta_b0_u32 = reinterpret_cast<const uint32_t*>(
                            lm_mat.escalas_e8m0 + 16u + size_t(num_sb_delta) * 8u);
                        const uint32_t idx_g = static_cast<uint32_t>(idx_elem >> 5);
                        const uint4 pk = reinterpret_cast<const uint4*>(lm_mat.dados)[idx_g];
                        const PrefetchEscalaMXFP4G15 pf = pedir_escala_mxfp4_g15(
                            eh_delta, lm_mat.escalas_e8m0, delta_cab_u32, delta_b0_u32, idx_g);
                        const uint32_t cod_e8 = resolver_escala_mxfp4_g15(eh_delta, lm_mat.escalas_e8m0, pf, idx_g);
                        uint4 w_bf16[4];
                        decodificar_grupo_mxfp4_bf16_g15(pk, cod_e8, w_bf16);
                        #pragma unroll
                        for (int d = 0; d < 4; ++d) dst_w[d] = w_bf16[d];
                    } else {
                        p6b_g15::VisaoInt8Fixo6bPatch vis_6b;
                        bitpack_int8_lossless::VisaoBitpackInt8 vis_bp;
                        mxfp4_delta_e8m0::VisaoDeltaE8M0 vis_delta;
                        abrir_visoes_matriz_g15(lm_mat, vis_6b, vis_bp, vis_delta);
                        uint4 w_bf16[4];
                        decodificar_32_pesos_bf16_g15(lm_mat, vis_6b, vis_bp, vis_delta, v_abs_ld, col_k, w_bf16);
                        #pragma unroll
                        for (int d = 0; d < 4; ++d) dst_w[d] = w_bf16[d];
                    }
                }
            }
            barreira_lds_g15();

            #pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t ks = k_ini_onda + sub * 16u;
                const uint32_t sb = ks >> 4;
                const v16bf16_g15 fb = fragmento_lds_g15(&lds_w[0][0], wn + lane16, ks, 136u);
                #pragma unroll
                for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
                    const uint32_t lin = (wm_grp * SUB_M + sm) * 16u + lane16;
                    const uint4 a0 = lds_u.x_u4[lin][(sb * 2u + 0u) ^ swz_l16];
                    const uint4 a1 = lds_u.x_u4[lin][(sb * 2u + 1u) ^ swz_l16];
                    const v8u32_loc va = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    acc[sm] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                        __builtin_bit_cast(v16bf16_g15, va), fb, acc[sm]);
                }
            }
            barreira_lds_g15();
        }

        const uint32_t col_v = wn + lane16;
        if (metade_k == 1u) {
            #pragma unroll
            for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
                const uint32_t m_tile = (wm_grp * SUB_M + sm) * 16u;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    lds_u.red.split[m_tile + uint32_t(2 * i) + metade][col_v] = acc[sm][i];
                }
            }
        }
        barreira_lds_g15();

        if (metade_k == 0u) {
            const uint32_t v_abs = v_base + col_v;
            if (v_abs < G15_VOCAB) {
                const float esc_v = eh_int8 ? lm_mat.escalas_f32[v_abs] : 1.0f;
                #pragma unroll
                for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
                    const uint32_t m_tile = (wm_grp * SUB_M + sm) * 16u;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t t = m_tile + uint32_t(2 * i) + metade;
                        if (t < n_tok) {
                            const float val = (acc[sm][i] + lds_u.red.split[t][col_v]) * esc_v;
                            if (logits_softcap_out != nullptr) {
                                logits_softcap_out[uint64_t(t) * G15_VOCAB + v_abs] =
                                    isfinite(val) ? softcap_logit_g15(val) : NAN;
                            }
                            const uint32_t bit = 1u << (sm * 8u + uint32_t(i));
                            if (!isfinite(val)) {
                                viu_nfin_mask |= bit;
                            } else if ((viu_nfin_mask & bit) == 0u) {
                                if (val > best_val[sm][i] ||
                                    (val == best_val[sm][i] && (best_id[sm][i] < 0 || int32_t(v_abs) < best_id[sm][i]))) {
                                    best_val[sm][i] = val;
                                    best_id[sm][i] = int32_t(v_abs);
                                }
                            }
                        }
                    }
                }
            }
        }
        barreira_lds_g15();
    }

    if (melhor_val_bloco == nullptr || melhor_id_bloco == nullptr) return;

    if (metade_k == 0u) {
        const uint32_t col_v = wn + lane16;
        #pragma unroll
        for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
            const uint32_t m_tile = (wm_grp * SUB_M + sm) * 16u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t t = m_tile + uint32_t(2 * i) + metade;
                if (t < n_tok) {
                    const bool nfin = ((viu_nfin_mask & (1u << (sm * 8u + uint32_t(i)))) != 0u);
                    lds_u.red.split[t][col_v] = nfin ? NAN : best_val[sm][i];
                    lds_u.red.cand_id[t][col_v] = nfin ? -1 : best_id[sm][i];
                }
            }
        }
    }
    __syncthreads();

    if (tid < n_tok) {
        const uint32_t t = tid;
        float fv = -INFINITY;
        int32_t fid = -1;
        for (uint32_t c = 0u; c < 32u; ++c) {
            const float vc = lds_u.red.split[t][c];
            const int32_t idc = lds_u.red.cand_id[t][c];
            if (isnan(vc)) {
                fv = NAN;
                fid = -1;
                break;
            }
            if (idc >= 0 && (vc > fv || (vc == fv && (fid < 0 || idc < fid)))) {
                fv = vc;
                fid = idc;
            }
        }
        melhor_val_bloco[t * gridDim.x + blockIdx.x] = fv;
        melhor_id_bloco[t * gridDim.x + blockIdx.x] = fid;
    }
}

/**
 * GEMM WMMA QAT `INT4w × INT8a` dedicado para `lm_head` `[202048, 6656]` em `FormatoMatrizGlimmer15::FractionalQ4G256`,
 * com paridade bit-a-bit (`0 ULP`) frente a `dot_linha_exata_cabeca_onda32_g15` (`M = 1`) e gravação opcional em passada
 * única de `logits_softcap_out`.
 *
 * @param lm_mat descritor residente da `lm_head` em `FormatoMatrizGlimmer15::FractionalQ4G256`
 * @param x_in `[tokens, 6656]` BF16 estados ocultos pós-norma final (`1 <= tokens <= 16`)
 * @param tokens quantidade `M` de posições (`1 <= tokens <= 16`)
 * @param melhor_val_bloco `[tokens, gridDim.x]` FP32 maior logit parcial do CTA (`nullptr` se omitido)
 * @param melhor_id_bloco `[tokens, gridDim.x]` `int32_t` ID vencedor parcial do CTA (`nullptr` se omitido)
 * @param logits_softcap_out `[tokens, 202048]` FP32 saída opcional pós-softcap na mesma passada (`nullptr` se omitido)
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(80)`, Block: `(256)` (`__launch_bounds__(256, 2)`, `BN = 128`, `8` ondas = `1` onda por `16` linhas de
 *   vocabulário). Quantiza `x_in` segundo a receita QAT `INT8a`, varre os `26` grupos `gs = 256` (`104` passos `KT = 64`
 *   com software pipelining via `barreira_lds_g15()`) acumulando cada grupo em `INT32` puro com
 *   `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` e somando `g = 0..25` na mesma ordem sequencial `FP32` de `M = 1`
 *   (`0 B/lane` scratch, `0` spill).
 */
__global__ __launch_bounds__(256, 2)
inline void glimmer15_cabeca_argmax_wmma_fq4_int8a_m16(
    MatrizDensaGlimmer15GPU lm_mat,
    const uint16_t* __restrict__ x_in,
    uint32_t tokens,
    float* __restrict__ melhor_val_bloco,
    int32_t* __restrict__ melhor_id_bloco,
    float* __restrict__ logits_softcap_out = nullptr
) {
    if (tokens == 0u) return;
    const uint32_t n_tok = (tokens > 16u) ? 16u : tokens;
    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;       // 0..7 (1 onda por ladrilho N16 dentro de BN=128!)
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;      // 0..15
    const uint32_t metade = lane >> 4;    // 0..1

    if (!lm_mat.pronta() || lm_mat.formato != FormatoMatrizGlimmer15::FractionalQ4G256) {
        if (tid < n_tok && melhor_val_bloco != nullptr && melhor_id_bloco != nullptr) {
            melhor_val_bloco[tid * gridDim.x + blockIdx.x] = NAN;
            melhor_id_bloco[tid * gridDim.x + blockIdx.x] = -1;
        }
        return;
    }

    __shared__ alignas(16) uint32_t lds_a_u32[2][4][16][4]; // 2 KiB ping-pong: [slot][sub16][t][word4]
    __shared__ float lds_scale_x[16];
    __shared__ int32_t lds_somax[16][28];                   // stride 28 p/ zero bank conflict
    __shared__ float lds_wave_v[16][8];
    __shared__ int32_t lds_wave_id[16][8];

    // 1) Prólogo único do CTA: calcula lds_scale_x[0..n_tok-1] (1 meia-onda por token) e lds_somax[0..n_tok-1][0..25]
    const uint32_t r_m = tid >> 4;       // 0..15
    const uint32_t c_m = tid & 15u;      // 0..15
    {
        float amax_loc = 0.0f;
        uint32_t nfin_loc = 0u;
        if (r_m < n_tok) {
            const uint16_t* src_row = x_in + uint64_t(r_m) * G15_OCULTO;
            for (uint32_t c = c_m * 8u; c < G15_OCULTO; c += 128u) {
                const uint4 xv = *reinterpret_cast<const uint4*>(src_row + c);
                const uint32_t ws[4] = {xv.x, xv.y, xv.z, xv.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float x0 = bf16_para_f32_g15(static_cast<uint16_t>(ws[j]));
                    const float x1 = bf16_para_f32_g15(static_cast<uint16_t>(ws[j] >> 16));
                    if (!isfinite(x0) || !isfinite(x1)) nfin_loc = 1u;
                    const float a0 = fabsf(x0);
                    const float a1 = fabsf(x1);
                    const float am = (a0 > a1) ? a0 : a1;
                    if (am > amax_loc) amax_loc = am;
                }
            }
        }
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            const float o = __shfl_xor(amax_loc, off, 32);
            if (o > amax_loc) amax_loc = o;
            nfin_loc |= __shfl_xor(nfin_loc, off, 32);
        }
        if (c_m == 0u) {
            lds_scale_x[r_m] = (r_m >= n_tok)
                ? 0.0f
                : ((nfin_loc != 0u) ? NAN : arredondar_escala_fp16_qat_g15(amax_loc));
        }
    }
    __syncthreads();

    for (uint32_t t = 0u; t < 16u; ++t) {
        if (t < n_tok) {
            const float sc_x = lds_scale_x[t];
            const uint16_t* src_row = x_in + uint64_t(t) * G15_OCULTO;
            for (uint32_t g = onda; g < 26u; g += 8u) {
                const uint4 xv = *reinterpret_cast<const uint4*>(src_row + g * 256u + lane * 8u);
                const uint32_t ws[4] = {xv.x, xv.y, xv.z, xv.w};
                int32_t s8 = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s8 += int32_t(quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(ws[j])), sc_x));
                    s8 += int32_t(quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(ws[j] >> 16)), sc_x));
                }
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    s8 += __shfl_xor(s8, off, 32);
                }
                if (lane == 0u) lds_somax[t][g] = s8;
            }
        } else if (onda == 0u && lane < 26u) {
            lds_somax[t][lane] = 0;
        }
    }
    __syncthreads();

    // Índices de carga cooperativa por passo KT = 64:
    // A: 16 linhas x 64 BF16 -> 4 BF16 (uint2 = 8 B) por thread (r_m = tid >> 4, c_m = tid & 15)
    const uint32_t a_sub16 = c_m >> 2;  // 0..3
    const uint32_t a_word4 = c_m & 3u;  // 0..3
    const float sc_x_rm = lds_scale_x[r_m];

    // B direto em registradores da própria onda (`metade = 0` carrega s32=0, `metade = 1` carrega s32=1 = 512 B contíguos!)
    constexpr uint32_t PASSOS_KT = G15_OCULTO / 64u;     // 104
    constexpr size_t BLOCOS_K32 = G15_OCULTO >> 5;       // 208
    const uint4* const dados_u4 = reinterpret_cast<const uint4*>(lm_mat.dados);

    float best_val[8];
    int32_t best_id[8];
    uint32_t viu_nfin_mask = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        best_val[i] = -INFINITY;
        best_id[i] = -1;
    }

    const uint32_t passo_vocab = gridDim.x * 128u;
    for (uint32_t v_base = blockIdx.x * 128u; v_base < G15_VOCAB; v_base += passo_vocab) {
        const bool onda_n16_valida = (v_base + onda * 16u < G15_VOCAB);
        const uint32_t bn16_onda = (v_base >> 4) + onda;
        const uint32_t v_abs_onda = v_base + onda * 16u + l16;
        const bool v_onda_valido = (v_abs_onda < G15_VOCAB);
        const uint4* const base_b_onda =
            dados_u4 + (size_t(bn16_onda) * BLOCOS_K32 + size_t(metade)) * 16u + size_t(l16);

        auto pedir_x = [&](uint32_t kt) __attribute__((always_inline)) -> uint2 {
            if (r_m >= n_tok) return make_uint2(0u, 0u);
            return *reinterpret_cast<const uint2*>(x_in + uint64_t(r_m) * G15_OCULTO + kt * 64u + c_m * 4u);
        };
        auto pedir_b_onda = [&](uint32_t kt) __attribute__((always_inline)) -> uint4 {
            if (!onda_n16_valida) return make_uint4(0u, 0u, 0u, 0u);
            return base_b_onda[size_t(kt) * 32u];
        };
        auto publicar_a = [&](uint32_t slot, const uint2& rx) __attribute__((always_inline)) {
            uint32_t pk4 = 0u;
            if (r_m < n_tok) {
                const int8_t q0 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(rx.x)), sc_x_rm);
                const int8_t q1 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(rx.x >> 16)), sc_x_rm);
                const int8_t q2 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(rx.y)), sc_x_rm);
                const int8_t q3 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(rx.y >> 16)), sc_x_rm);
                pk4 = empacotar_i8x4_u32_g15(q0, q1, q2, q3);
            }
            lds_a_u32[slot][a_sub16][r_m][a_word4] = pk4;
        };

        v8f32_g15 acc_f32 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        v8i32_g15 acc_i32 = {0, 0, 0, 0, 0, 0, 0, 0};

        uint2 cur_x = pedir_x(0u);
        uint4 cur_b = pedir_b_onda(0u);
        publicar_a(0u, cur_x);
        uint32_t so_reg = v_onda_valido ? lm_mat.escalas_so_f16x2[size_t(v_abs_onda) * 26u + 0u] : 0u;
        barreira_lds_g15();

        #pragma unroll 1
        for (uint32_t kt = 0u; kt < PASSOS_KT; ++kt) {
            const uint32_t slot = kt & 1u;
            uint2 nxt_x = make_uint2(0u, 0u);
            uint4 nxt_b = make_uint4(0u, 0u, 0u, 0u);
            if (kt + 1u < PASSOS_KT) {
                nxt_x = pedir_x(kt + 1u);
                nxt_b = pedir_b_onda(kt + 1u);
            }

            v4i32_g15 meu_lo;
            v4i32_g15 meu_hi;
            desempacotar_fq4_u4_em_2x_v4i32_g15(cur_b, meu_lo, meu_hi);

            v4i32_g15 fb0_lo, fb0_hi, fb1_lo, fb1_hi;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t ml = static_cast<uint32_t>(meu_lo[w]);
                const uint32_t ol = __builtin_amdgcn_permlanex16(ml, ml, 0x76543210u, 0xfedcba98u, false, false);
                fb0_lo[w] = static_cast<int>((metade == 0u) ? ml : ol);
                fb1_lo[w] = static_cast<int>((metade == 0u) ? ol : ml);

                const uint32_t mh = static_cast<uint32_t>(meu_hi[w]);
                const uint32_t oh = __builtin_amdgcn_permlanex16(mh, mh, 0x76543210u, 0xfedcba98u, false, false);
                fb0_hi[w] = static_cast<int>((metade == 0u) ? mh : oh);
                fb1_hi[w] = static_cast<int>((metade == 0u) ? oh : mh);
            }

            const v4i32_g15 fa0_lo = *reinterpret_cast<const v4i32_g15*>(&lds_a_u32[slot][0u][l16][0]);
            const v4i32_g15 fa0_hi = *reinterpret_cast<const v4i32_g15*>(&lds_a_u32[slot][1u][l16][0]);
            const v4i32_g15 fa1_lo = *reinterpret_cast<const v4i32_g15*>(&lds_a_u32[slot][2u][l16][0]);
            const v4i32_g15 fa1_hi = *reinterpret_cast<const v4i32_g15*>(&lds_a_u32[slot][3u][l16][0]);
            acc_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0_lo, false, fb0_lo, acc_i32, false);
            acc_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0_hi, false, fb0_hi, acc_i32, false);
            acc_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1_lo, false, fb1_lo, acc_i32, false);
            acc_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1_hi, false, fb1_hi, acc_i32, false);

            if ((kt & 3u) == 3u) {
                const uint32_t g = kt >> 2;
                float sc_w = 0.0f;
                float off_w = 0.0f;
                extrair_scale_offset_fq4_g15(so_reg, sc_w, off_w);
                if ((g + 1u) < 26u && v_onda_valido) {
                    so_reg = lm_mat.escalas_so_f16x2[size_t(v_abs_onda) * 26u + (g + 1u)];
                }
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const uint32_t t = uint32_t(2 * r) + metade;
                    const float sx_val = static_cast<float>(lds_somax[t][g]);
                    acc_f32[r] = fmaf(static_cast<float>(acc_i32[r]) + off_w * sx_val, sc_w, acc_f32[r]);
                }
                acc_i32 = {0, 0, 0, 0, 0, 0, 0, 0};
            }

            if (kt + 1u < PASSOS_KT) {
                publicar_a(slot ^ 1u, nxt_x);
                cur_b = nxt_b;
                barreira_lds_g15();
            }
        }

        if (v_onda_valido) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const uint32_t t = uint32_t(2 * r) + metade;
                if (t < n_tok) {
                    const float val = acc_f32[r] * lds_scale_x[t];
                    if (logits_softcap_out != nullptr) {
                        logits_softcap_out[uint64_t(t) * G15_VOCAB + v_abs_onda] =
                            isfinite(val) ? softcap_logit_g15(val) : NAN;
                    }
                    const uint32_t bit = 1u << uint32_t(r);
                    if (!isfinite(val)) {
                        viu_nfin_mask |= bit;
                    } else if ((viu_nfin_mask & bit) == 0u) {
                        if (val > best_val[r] ||
                            (val == best_val[r] && (best_id[r] < 0 || int32_t(v_abs_onda) < best_id[r]))) {
                            best_val[r] = val;
                            best_id[r] = int32_t(v_abs_onda);
                        }
                    }
                }
            }
        }
        barreira_lds_g15();
    }

    if (melhor_val_bloco == nullptr || melhor_id_bloco == nullptr) return;

    // Redução intra-meia-onda (16 colunas l16 = 0..15 por onda, preservando metade = 0/1 separadas) -> 8 ondas em LDS
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const uint32_t t = uint32_t(2 * r) + metade;
        uint32_t nfin = ((viu_nfin_mask & (1u << uint32_t(r))) != 0u) ? 1u : 0u;
        float bv = best_val[r];
        int32_t bid = best_id[r];
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const int32_t oid = __shfl_xor(bid, off, 32);
            nfin |= __shfl_xor(nfin, off, 32);
            if (oid >= 0 && (ov > bv || (ov == bv && (bid < 0 || oid < bid)))) {
                bv = ov;
                bid = oid;
            }
        }
        if (l16 == 0u && t < n_tok) {
            lds_wave_v[t][onda] = (nfin != 0u) ? NAN : bv;
            lds_wave_id[t][onda] = (nfin != 0u) ? -1 : bid;
        }
    }
    __syncthreads();

    if (tid < n_tok) {
        const uint32_t t = tid;
        float fv = -INFINITY;
        int32_t fid = -1;
        for (uint32_t w = 0u; w < 8u; ++w) {
            const float vw = lds_wave_v[t][w];
            const int32_t idw = lds_wave_id[t][w];
            if (isnan(vw)) {
                fv = NAN;
                fid = -1;
                break;
            }
            if (idw >= 0 && (vw > fv || (vw == fv && (fid < 0 || idw < fid)))) {
                fv = vw;
                fid = idw;
            }
        }
        melhor_val_bloco[t * gridDim.x + blockIdx.x] = fv;
        melhor_id_bloco[t * gridDim.x + blockIdx.x] = fid;
    }
}

/**
 * GEMM WMMA QAT `INT4w × INT8a` unificado `BM ∈ {16, 32, 64}` (`B` 100% em registradores via `__builtin_amdgcn_permlanex16`,
 * `0 B` de `lds_b`, `1,0×` leitura dos `693 MiB` da `lm_head`!) consumindo ativações `(x_q, scale_x, soma_x)` pré-quantizadas
 * uma única vez para `1 <= tokens <= 64`, com paridade `0 ULP` bit a bit e materialização opcional de `logits_softcap_out`.
 *
 * @tparam BM altura do ladrilho de posições `M` (`16u` para `1..16`, `32u` para `17..32`, `64u` para `33..64`)
 * @param lm_mat descritor residente da `lm_head` em `FormatoMatrizGlimmer15::FractionalQ4G256`
 * @param x_q `[tokens, 6656]` `int8_t` estados ocultos pré-quantizados uma única vez
 * @param scale_x `[tokens]` `float` escalas por token arredondadas a `FP16`
 * @param soma_x `[tokens, 26]` `int32_t` somas exatas por grupo `gs = 256`
 * @param tokens quantidade `M` de posições (`1 <= tokens <= BM`)
 * @param melhor_val_bloco `[tokens, gridDim.x]` FP32 maior logit parcial do CTA (`nullptr` se omitido)
 * @param melhor_id_bloco `[tokens, gridDim.x]` `int32_t` ID vencedor parcial do CTA (`nullptr` se omitido)
 * @param logits_softcap_out `[tokens, 202048]` FP32 saída opcional pós-softcap na mesma passada (`nullptr` se omitido)
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(80)`, Block: `(256)` (`<= 8.960 B` LDS mesmo em `BM = 64` -> `6` CTAs/WGP na `gfx1151`, `80` CTAs
 *   simultâneos 100% residentes, `1` barreira LDS por passo `KT = 64`, `0 ULP` e `0` scratch/spill nas 3 ISAs).
 */
template <uint32_t BM>
__global__ __launch_bounds__(256, 4)
inline void glimmer15_cabeca_argmax_wmma_fq4_int8a_lote(
    MatrizDensaGlimmer15GPU lm_mat,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ scale_x,
    const int32_t* __restrict__ soma_x,
    uint32_t tokens,
    float* __restrict__ melhor_val_bloco,
    int32_t* __restrict__ melhor_id_bloco,
    float* __restrict__ logits_softcap_out = nullptr
) {
    static_assert(BM == 16u || BM == 32u || BM == 64u,
                  "glimmer15_cabeca_argmax_wmma_fq4_int8a_lote requires BM in {16, 32, 64}");
    constexpr uint32_t WM_GRUPOS = (BM == 16u) ? 1u : 2u;
    constexpr uint32_t ONDAS_N = 8u / WM_GRUPOS;
    constexpr uint32_t BN = ONDAS_N * 16u;
    constexpr uint32_t SUB_M = BM / (16u * WM_GRUPOS);
    constexpr uint32_t PASSOS_KT = G15_OCULTO / 64u;
    constexpr size_t BLOCOS_K32 = G15_OCULTO >> 5;

    if (tokens == 0u) return;
    const uint32_t n_tok = (tokens > BM) ? BM : tokens;
    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t metade = lane >> 4;
    const uint32_t swz_l16 = (l16 >> 1) & 3u;

    if (!lm_mat.pronta() || lm_mat.formato != FormatoMatrizGlimmer15::FractionalQ4G256) {
        if (tid < n_tok && melhor_val_bloco != nullptr && melhor_id_bloco != nullptr) {
            melhor_val_bloco[tid * gridDim.x + blockIdx.x] = NAN;
            melhor_id_bloco[tid * gridDim.x + blockIdx.x] = -1;
        }
        return;
    }

    const uint32_t wm_grp = (BM == 16u) ? 0u : (onda >> 2);
    const uint32_t wn = (BM == 16u) ? onda : (onda & 3u);

    union alignas(16) LDSUniaoAouRed {
        uint4 a[2][BM][4];
        struct {
            float wave_v[BM][8];
            int32_t wave_id[BM][8];
        } red;
    };
    __shared__ LDSUniaoAouRed lds_u;
    __shared__ float lds_scale_x[BM];
    __shared__ float lds_sx_g[2][BM];

    if (tid < BM) {
        lds_scale_x[tid] = (tid < n_tok) ? scale_x[tid] : 0.0f;
    }

    const uint32_t a_sub16 = tid & 3u;
    const uint32_t a_lin = tid >> 2;
    const uint32_t col_swz_a = a_sub16 ^ ((a_lin >> 1) & 3u);
    const uint4* const dados_u4 = reinterpret_cast<const uint4*>(lm_mat.dados);

    float best_val[SUB_M][8];
    int32_t best_id[SUB_M][8];
    uint32_t viu_nfin_mask = 0u;
    #pragma unroll
    for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            best_val[sm][r] = -INFINITY;
            best_id[sm][r] = -1;
        }
    }

    auto pedir_a = [&](uint32_t kt) __attribute__((always_inline)) -> uint4 {
        if (a_lin < n_tok) {
            return *reinterpret_cast<const uint4*>(
                x_q + size_t(a_lin) * G15_OCULTO + size_t(kt) * 64u + size_t(a_sub16) * 16u);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    const uint32_t passo_vocab = gridDim.x * BN;
    for (uint32_t v_base = blockIdx.x * BN; v_base < G15_VOCAB; v_base += passo_vocab) {
        const bool onda_n16_valida = (v_base + wn * 16u < G15_VOCAB);
        const uint32_t bn16_onda = (v_base >> 4) + wn;
        const uint32_t v_abs_onda = v_base + wn * 16u + l16;
        const bool v_onda_valido = (v_abs_onda < G15_VOCAB);
        const uint4* const base_b_onda =
            dados_u4 + (size_t(bn16_onda) * BLOCOS_K32 + size_t(metade)) * 16u + size_t(l16);

        auto pedir_b_onda = [&](uint32_t kt) __attribute__((always_inline)) -> uint4 {
            return onda_n16_valida ? base_b_onda[size_t(kt) * 32u] : make_uint4(0u, 0u, 0u, 0u);
        };

        v8f32_g15 acc_f32[SUB_M];
        v8i32_g15 acc_i32[SUB_M];
        #pragma unroll
        for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
            acc_f32[sm] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            acc_i32[sm] = {0, 0, 0, 0, 0, 0, 0, 0};
        }

        if (a_lin < BM) {
            lds_u.a[0][a_lin][col_swz_a] = pedir_a(0u);
        }
        if (tid < BM) {
            lds_sx_g[0][tid] = (tid < n_tok) ? static_cast<float>(soma_x[size_t(tid) * 26u + 0u]) : 0.0f;
        }
        uint4 cur_b = pedir_b_onda(0u);
        uint32_t so_reg = v_onda_valido ? lm_mat.escalas_so_f16x2[size_t(v_abs_onda) * 26u + 0u] : 0u;
        float prox_sx = 0.0f;
        barreira_lds_g15();

        #pragma unroll 1
        for (uint32_t kt = 0u; kt < PASSOS_KT; ++kt) {
            const uint32_t slot = kt & 1u;
            uint4 nxt_a = make_uint4(0u, 0u, 0u, 0u);
            uint4 nxt_b = make_uint4(0u, 0u, 0u, 0u);
            if (kt + 1u < PASSOS_KT) {
                nxt_a = pedir_a(kt + 1u);
                nxt_b = pedir_b_onda(kt + 1u);
            }
            if ((kt & 3u) == 0u && (kt + 4u < PASSOS_KT) && tid < BM) {
                const uint32_t g_prox = (kt >> 2) + 1u;
                prox_sx = (tid < n_tok) ? static_cast<float>(soma_x[size_t(tid) * 26u + g_prox]) : 0.0f;
            }

            v4i32_g15 meu_lo;
            v4i32_g15 meu_hi;
            desempacotar_fq4_u4_em_2x_v4i32_g15(cur_b, meu_lo, meu_hi);

            v4i32_g15 fb0_lo, fb0_hi, fb1_lo, fb1_hi;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t ml = static_cast<uint32_t>(meu_lo[w]);
                const uint32_t ol = __builtin_amdgcn_permlanex16(ml, ml, 0x76543210u, 0xfedcba98u, false, false);
                fb0_lo[w] = static_cast<int>((metade == 0u) ? ml : ol);
                fb1_lo[w] = static_cast<int>((metade == 0u) ? ol : ml);

                const uint32_t mh = static_cast<uint32_t>(meu_hi[w]);
                const uint32_t oh = __builtin_amdgcn_permlanex16(mh, mh, 0x76543210u, 0xfedcba98u, false, false);
                fb0_hi[w] = static_cast<int>((metade == 0u) ? mh : oh);
                fb1_hi[w] = static_cast<int>((metade == 0u) ? oh : mh);
            }

            #pragma unroll
            for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
                const uint32_t lin = (wm_grp * SUB_M + sm) * 16u + l16;
                const v4i32_g15 fa0_lo = *reinterpret_cast<const v4i32_g15*>(&lds_u.a[slot][lin][0u ^ swz_l16]);
                const v4i32_g15 fa0_hi = *reinterpret_cast<const v4i32_g15*>(&lds_u.a[slot][lin][1u ^ swz_l16]);
                const v4i32_g15 fa1_lo = *reinterpret_cast<const v4i32_g15*>(&lds_u.a[slot][lin][2u ^ swz_l16]);
                const v4i32_g15 fa1_hi = *reinterpret_cast<const v4i32_g15*>(&lds_u.a[slot][lin][3u ^ swz_l16]);
                acc_i32[sm] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0_lo, false, fb0_lo, acc_i32[sm], false);
                acc_i32[sm] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0_hi, false, fb0_hi, acc_i32[sm], false);
                acc_i32[sm] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1_lo, false, fb1_lo, acc_i32[sm], false);
                acc_i32[sm] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1_hi, false, fb1_hi, acc_i32[sm], false);
            }

            if ((kt & 3u) == 3u) {
                const uint32_t g = kt >> 2;
                const uint32_t slot_g = g & 1u;
                float sc_w = 0.0f;
                float off_w = 0.0f;
                extrair_scale_offset_fq4_g15(so_reg, sc_w, off_w);
                if ((g + 1u) < 26u && v_onda_valido) {
                    so_reg = lm_mat.escalas_so_f16x2[size_t(v_abs_onda) * 26u + (g + 1u)];
                }
                #pragma unroll
                for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
                    const uint32_t m_tile = (wm_grp * SUB_M + sm) * 16u;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const uint32_t t = m_tile + uint32_t(2 * r) + metade;
                        acc_f32[sm][r] = fmaf(
                            static_cast<float>(acc_i32[sm][r]) + off_w * lds_sx_g[slot_g][t],
                            sc_w, acc_f32[sm][r]);
                    }
                    acc_i32[sm] = {0, 0, 0, 0, 0, 0, 0, 0};
                }
            }

            if ((kt & 3u) == 2u && (kt + 2u < PASSOS_KT) && tid < BM) {
                lds_sx_g[((kt >> 2) + 1u) & 1u][tid] = prox_sx;
            }

            if (kt + 1u < PASSOS_KT) {
                if (a_lin < BM) {
                    lds_u.a[slot ^ 1u][a_lin][col_swz_a] = nxt_a;
                }
                cur_b = nxt_b;
                barreira_lds_g15();
            }
        }

        if (v_onda_valido) {
            #pragma unroll
            for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
                const uint32_t m_tile = (wm_grp * SUB_M + sm) * 16u;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const uint32_t t = m_tile + uint32_t(2 * r) + metade;
                    if (t < n_tok) {
                        const float val = acc_f32[sm][r] * lds_scale_x[t];
                        if (logits_softcap_out != nullptr) {
                            logits_softcap_out[uint64_t(t) * G15_VOCAB + v_abs_onda] =
                                isfinite(val) ? softcap_logit_g15(val) : NAN;
                        }
                        const uint32_t bit = 1u << (sm * 8u + uint32_t(r));
                        if (!isfinite(val)) {
                            viu_nfin_mask |= bit;
                        } else if ((viu_nfin_mask & bit) == 0u) {
                            if (val > best_val[sm][r] ||
                                (val == best_val[sm][r] && (best_id[sm][r] < 0 || int32_t(v_abs_onda) < best_id[sm][r]))) {
                                best_val[sm][r] = val;
                                best_id[sm][r] = int32_t(v_abs_onda);
                            }
                        }
                    }
                }
            }
        }
        barreira_lds_g15();
    }

    if (melhor_val_bloco == nullptr || melhor_id_bloco == nullptr) return;

    #pragma unroll
    for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
        const uint32_t m_tile = (wm_grp * SUB_M + sm) * 16u;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const uint32_t t = m_tile + uint32_t(2 * r) + metade;
            uint32_t nfin = ((viu_nfin_mask & (1u << (sm * 8u + uint32_t(r)))) != 0u) ? 1u : 0u;
            float bv = best_val[sm][r];
            int32_t bid = best_id[sm][r];
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                const float ov = __shfl_xor(bv, off, 32);
                const int32_t oid = __shfl_xor(bid, off, 32);
                nfin |= __shfl_xor(nfin, off, 32);
                if (oid >= 0 && (ov > bv || (ov == bv && (bid < 0 || oid < bid)))) {
                    bv = ov;
                    bid = oid;
                }
            }
            if (l16 == 0u && t < n_tok) {
                lds_u.red.wave_v[t][wn] = (nfin != 0u) ? NAN : bv;
                lds_u.red.wave_id[t][wn] = (nfin != 0u) ? -1 : bid;
            }
        }
    }
    __syncthreads();

    if (tid < n_tok) {
        const uint32_t t = tid;
        float fv = -INFINITY;
        int32_t fid = -1;
        for (uint32_t w = 0u; w < ONDAS_N; ++w) {
            const float vw = lds_u.red.wave_v[t][w];
            const int32_t idw = lds_u.red.wave_id[t][w];
            if (isnan(vw)) {
                fv = NAN;
                fid = -1;
                break;
            }
            if (idw >= 0 && (vw > fv || (vw == fv && (fid < 0 || idw < fid)))) {
                fv = vw;
                fid = idw;
            }
        }
        melhor_val_bloco[t * gridDim.x + blockIdx.x] = fv;
        melhor_id_bloco[t * gridDim.x + blockIdx.x] = fid;
    }
}

/**
 * Despacha na GPU o `argmax` exato `0 ULP` (e opcionalmente materializa `d_logits_softcap_out [n_pos, 202048]` na mesma
 * passada!) via GEMM WMMA direto para `1 <= n_pos <= 64` em passada única (`1,0×` leitura dos `693 MiB` da `lm_head`,
 * pré-quantizando `h_pos_norm` QAT INT8 uma única vez quando `scratch_qat_int8` é fornecido).
 *
 * @param lm_bf16 ponteiro device BF16 `[202048, 6656]` (`nullptr` quando `lm_head` reside quantizada em `lm_mat`)
 * @param lm_mat descritor residente da `lm_head` na GPU
 * @param h_pos_norm `[n_pos, 6656]` BF16 estados ocultos pós-norma final
 * @param n_pos quantidade de posições a avaliar (`1..64` em passada única; fatiado por `64` se `> 64`)
 * @param d_parc_val buffer temporário device `float[n_pos * 80]` para valores líderes por CTA (`nullptr` se só `d_logits_softcap_out`)
 * @param d_parc_id buffer temporário device `int32_t[n_pos * 80]` para IDs líderes por CTA (`nullptr` se só `d_logits_softcap_out`)
 * @param d_argmax_out `[n_pos]` `int32_t` saída device com o token vencedor de cada posição (`nullptr` se só `d_logits_softcap_out`)
 * @param stream stream HIP de execução
 * @param d_logits_softcap_out `[n_pos, 202048]` FP32 saída opcional de logits pós-softcap em passada única (`nullptr` quando omitido)
 * @param scratch_qat_int8 buffer device opcional alinhado a `16 B` para pré-quantizar `h_pos_norm` uma única vez
 * @param scratch_qat_bytes capacidade em bytes de `scratch_qat_int8`
 * @return void
 * @throws std::runtime_error em inglês caso `hipGetLastError()` acuse falha em qualquer lançamento
 * @llmdoc Elimina 100% da releitura `2×..4×` da `lm_head` em `17 <= n_pos <= 64` (`B = 2..4`), mantendo `0 ULP`.
 */
inline void lancar_cabeca_argmax_wmma_m16_g15(
    const uint16_t* lm_bf16,
    const MatrizDensaGlimmer15GPU& lm_mat,
    const uint16_t* h_pos_norm,
    uint32_t n_pos,
    float* d_parc_val,
    int32_t* d_parc_id,
    int32_t* d_argmax_out,
    hipStream_t stream,
    float* d_logits_softcap_out = nullptr,
    void* scratch_qat_int8 = nullptr,
    size_t scratch_qat_bytes = 0u
) {
    if (n_pos == 0u) return;
    const bool usar_fq4_int8a =
        (lm_bf16 == nullptr) &&
        (lm_mat.formato == FormatoMatrizGlimmer15::FractionalQ4G256) &&
        ((lm_mat.reservado_pad[0] & FLAG_MATRIZ_G15_W4A16_BF16) == 0u);
    const bool reduzir_argmax = (d_argmax_out != nullptr && d_parc_val != nullptr && d_parc_id != nullptr);

    for (uint32_t desl = 0u; desl < n_pos; desl += 64u) {
        const uint32_t lote = ((n_pos - desl) < 64u) ? (n_pos - desl) : 64u;
        const uint16_t* x_fatia = h_pos_norm + uint64_t(desl) * G15_OCULTO;
        float* logits_fatia = (d_logits_softcap_out != nullptr)
            ? (d_logits_softcap_out + uint64_t(desl) * G15_VOCAB)
            : nullptr;

        if (usar_fq4_int8a) {
            const bool tem_scr_pre =
                (scratch_qat_int8 != nullptr) &&
                ((reinterpret_cast<uintptr_t>(scratch_qat_int8) & 15u) == 0u) &&
                (scratch_qat_bytes >= bytes_scratch_qat_int8_g15(lote, G15_OCULTO));
            if (tem_scr_pre) {
                const auto vis = lancar_quantizar_x_qat_int8_g15(
                    x_fatia, lote, G15_OCULTO, 0u, G15_OCULTO, scratch_qat_int8, scratch_qat_bytes, stream);
                if (lote <= 16u) {
                    glimmer15_cabeca_argmax_wmma_fq4_int8a_lote<16u><<<dim3(80u), dim3(256u), 0u, stream>>>(
                        lm_mat, vis.x_q, vis.scale_x, vis.soma_x, lote,
                        reduzir_argmax ? d_parc_val : nullptr,
                        reduzir_argmax ? d_parc_id : nullptr,
                        logits_fatia);
                } else if (lote <= 32u) {
                    glimmer15_cabeca_argmax_wmma_fq4_int8a_lote<32u><<<dim3(80u), dim3(256u), 0u, stream>>>(
                        lm_mat, vis.x_q, vis.scale_x, vis.soma_x, lote,
                        reduzir_argmax ? d_parc_val : nullptr,
                        reduzir_argmax ? d_parc_id : nullptr,
                        logits_fatia);
                } else {
                    glimmer15_cabeca_argmax_wmma_fq4_int8a_lote<64u><<<dim3(80u), dim3(256u), 0u, stream>>>(
                        lm_mat, vis.x_q, vis.scale_x, vis.soma_x, lote,
                        reduzir_argmax ? d_parc_val : nullptr,
                        reduzir_argmax ? d_parc_id : nullptr,
                        logits_fatia);
                }
                const hipError_t err = hipGetLastError();
                if (err != hipSuccess) {
                    throw std::runtime_error(
                        std::string("Failed to launch glimmer15_cabeca_argmax_wmma_fq4_int8a_lote: ") +
                        hipGetErrorString(err));
                }
            } else {
                for (uint32_t sub = 0u; sub < lote; sub += 16u) {
                    const uint32_t sub_lote = ((lote - sub) < 16u) ? (lote - sub) : 16u;
                    glimmer15_cabeca_argmax_wmma_fq4_int8a_m16<<<dim3(80u), dim3(256u), 0u, stream>>>(
                        lm_mat, x_fatia + uint64_t(sub) * G15_OCULTO, sub_lote,
                        reduzir_argmax ? (d_parc_val + sub * 80u) : nullptr,
                        reduzir_argmax ? (d_parc_id + sub * 80u) : nullptr,
                        (logits_fatia != nullptr) ? (logits_fatia + uint64_t(sub) * G15_VOCAB) : nullptr);
                    const hipError_t err = hipGetLastError();
                    if (err != hipSuccess) {
                        throw std::runtime_error(
                            std::string("Failed to launch glimmer15_cabeca_argmax_wmma_fq4_int8a_m16: ") +
                            hipGetErrorString(err));
                    }
                }
            }
        } else {
            if (lote <= 16u) {
                glimmer15_cabeca_argmax_wmma_m16<<<dim3(80u), dim3(256u), 0u, stream>>>(
                    lm_bf16, lm_mat, x_fatia, lote,
                    reduzir_argmax ? d_parc_val : nullptr,
                    reduzir_argmax ? d_parc_id : nullptr,
                    logits_fatia);
            } else if (lote <= 32u) {
                glimmer15_cabeca_argmax_wmma_bf16_lote<32u><<<dim3(80u), dim3(256u), 0u, stream>>>(
                    lm_bf16, lm_mat, x_fatia, lote,
                    reduzir_argmax ? d_parc_val : nullptr,
                    reduzir_argmax ? d_parc_id : nullptr,
                    logits_fatia);
            } else {
                glimmer15_cabeca_argmax_wmma_bf16_lote<64u><<<dim3(80u), dim3(256u), 0u, stream>>>(
                    lm_bf16, lm_mat, x_fatia, lote,
                    reduzir_argmax ? d_parc_val : nullptr,
                    reduzir_argmax ? d_parc_id : nullptr,
                    logits_fatia);
            }
            const hipError_t err = hipGetLastError();
            if (err != hipSuccess) {
                throw std::runtime_error(
                    std::string("Failed to launch glimmer15_cabeca_argmax_wmma: ") + hipGetErrorString(err));
            }
        }

        if (reduzir_argmax) {
            glimmer15_cabeca_reduzir_argmax_m16<<<dim3(lote), dim3(64u), 0u, stream>>>(
                d_parc_val, d_parc_id, 80u, d_argmax_out + desl, lote);
            const hipError_t err = hipGetLastError();
            if (err != hipSuccess) {
                throw std::runtime_error(
                    std::string("Failed to launch glimmer15_cabeca_reduzir_argmax_m16: ") + hipGetErrorString(err));
            }
        }
    }
}

/** Quantidade de blocos paralelos de vocabulário na extração `Top-16` WMMA exata (`0 ULP`) do `DFlash2`. */
inline constexpr uint32_t BLOCOS_CABECA_TOP16_WMMA_DF2_G15 = 80u;

/**
 * Compara dois pares `(val, id)` segundo a ordem estrita `Top-K` determinística (`maior val`; empate pelo `menor id`).
 *
 * @param av logit candidato A
 * @param aid ID candidato A (`< 0` indica slot vazio/inválido)
 * @param bv logit candidato B
 * @param bid ID candidato B (`< 0` indica slot vazio/inválido)
 * @return bool verdadeiro se `(av, aid)` é estritamente superior a `(bv, bid)`
 * @throws Não lança (`noexcept`).
 * @llmdoc Garante preenchimento prioritário de slots vazios (`bid < 0`) mesmo para logits finitos negativos.
 */
__device__ __forceinline__ bool melhor_par_top16_cabeca_g15(
    float av,
    int32_t aid,
    float bv,
    int32_t bid
) noexcept {
    if (aid < 0) return false;
    if (bid < 0) return true;
    return (av > bv) || (av == bv && aid < bid);
}

/**
 * Extrai em passada única WMMA QAT `INT4w × INT8a` (`wmma_i32_16x16x16_iu8_w32` + `v_permlanex16_b32`) os `Top-16`
 * logits lineares brutos **100% exatos (`0 ULP`)** (`z_raw`, `output_multiplier = 1.0` e sem softcap conforme o
 * contrato do `Muse-Glimmer-1.5-30B-INT4-assistant`) por fatia de CTA para todas as `gamma` (`1..15`) posições do
 * `DFlash2`, eliminando integralmente a triagem `2-bit` Cauchy-Schwarz (`18,81 ms -> ~4,1 ms`) e seus falsos positivos!
 *
 * @param lm_mat descritor residente da `lm_head [202048, 6656]` em `FormatoMatrizGlimmer15::FractionalQ4G256`
 * @param x_in `[gamma, 6656]` BF16 estados ocultos pós-`norm_final` das propostas `1..gamma` do `DFlash2`
 * @param gamma quantidade de posições propostas (`1..15`)
 * @param vals_parciais_out `[gamma, gridDim.x, 16]` FP32 `Top-16` logits `z_raw` exatos por CTA
 * @param ids_parciais_out `[gamma, gridDim.x, 16]` `int32_t` IDs de vocabulário correspondentes por CTA
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(80)`, Block: `(256)` (`__launch_bounds__(256, 2)`, `LDS = 14.080 B <= 16.384 B`, `0 B/lane` spill em
 *   `gfx1150`, `gfx1151` e `gfx1152`). Ao fim de cada ladrilho `BN = 128` (`~20` ladrilhos por CTA), `16` meias-ondas
 *   (`r_m = tid >> 4`, `c_m = tid & 15`) fundem em paralelo os `128` candidatos exatos na tabela `lds_top_v/id[16][16]`
 *   descartando em `iter == 0` qualquer ladrilho cujo máximo não supere o 16º colocado corrente.
 */
__global__ __launch_bounds__(256, 2)
inline void glimmer15_cabeca_top16_wmma_fq4_int8a_df2(
    MatrizDensaGlimmer15GPU lm_mat,
    const uint16_t* __restrict__ x_in,
    uint32_t gamma,
    float* __restrict__ vals_parciais_out,
    int32_t* __restrict__ ids_parciais_out
) {
    if (gamma == 0u || gamma > 15u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;       // 0..7
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;      // 0..15
    const uint32_t metade = lane >> 4;    // 0..1

    __shared__ alignas(16) uint32_t lds_a_u32[2][4][16][4]; // 2.048 B
    __shared__ float lds_scale_x[16];                       // 64 B
    __shared__ int32_t lds_somax[16][26];                   // 1.664 B
    __shared__ float lds_tile_v[16][128];                   // 8.192 B
    __shared__ float lds_top_v[16][16];                     // 1.024 B
    __shared__ int32_t lds_top_id[16][16];                  // 1.024 B
    __shared__ uint32_t lds_nfin_tok[16];                   // 64 B (total = 14.080 B <= 16 KiB)

    const uint32_t r_m = tid >> 4;   // 0..15 (1 meia-onda por posição t)
    const uint32_t c_m = tid & 15u;  // 0..15

    lds_top_v[r_m][c_m] = -INFINITY;
    lds_top_id[r_m][c_m] = -1;
    if (c_m == 0u) {
        lds_nfin_tok[r_m] = 0u;
    }
    if (r_m >= gamma) {
        #pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            lds_tile_v[r_m][s * 16u + c_m] = -INFINITY;
        }
    }

    // 1) Calcula scale_x[0..gamma-1] arredondada a FP16 com paridade 0 ULP
    {
        float amax_loc = 0.0f;
        uint32_t nfin_loc = 0u;
        if (r_m < gamma) {
            const uint16_t* src_row = x_in + uint64_t(r_m) * G15_OCULTO;
            for (uint32_t col = c_m * 8u; col < G15_OCULTO; col += 128u) {
                const uint4 xv = *reinterpret_cast<const uint4*>(src_row + col);
                const uint32_t ws[4] = {xv.x, xv.y, xv.z, xv.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float x0 = bf16_para_f32_g15(static_cast<uint16_t>(ws[j]));
                    const float x1 = bf16_para_f32_g15(static_cast<uint16_t>(ws[j] >> 16));
                    if (!isfinite(x0) || !isfinite(x1)) nfin_loc = 1u;
                    const float a0 = fabsf(x0);
                    const float a1 = fabsf(x1);
                    const float am = (a0 > a1) ? a0 : a1;
                    if (am > amax_loc) amax_loc = am;
                }
            }
        }
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            const float o = __shfl_xor(amax_loc, off, 32);
            if (o > amax_loc) amax_loc = o;
            nfin_loc |= __shfl_xor(nfin_loc, off, 32);
        }
        if (c_m == 0u) {
            lds_scale_x[r_m] = (r_m >= gamma)
                ? 0.0f
                : ((nfin_loc != 0u) ? NAN : arredondar_escala_fp16_qat_g15(amax_loc));
        }
    }
    __syncthreads();

    // 2) Pré-calcula soma_x[t][g = 0..25] exata em INT32
    for (uint32_t t = 0u; t < 16u; ++t) {
        if (t < gamma) {
            const float sc_x = lds_scale_x[t];
            const uint16_t* src_row = x_in + uint64_t(t) * G15_OCULTO;
            for (uint32_t g = onda; g < 26u; g += 8u) {
                const uint4 xv = *reinterpret_cast<const uint4*>(src_row + g * 256u + lane * 8u);
                const uint32_t ws[4] = {xv.x, xv.y, xv.z, xv.w};
                int32_t s8 = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s8 += int32_t(quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(ws[j])), sc_x));
                    s8 += int32_t(quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(ws[j] >> 16)), sc_x));
                }
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    s8 += __shfl_xor(s8, off, 32);
                }
                if (lane == 0u) lds_somax[t][g] = s8;
            }
        } else if (onda == 0u && lane < 26u) {
            lds_somax[t][lane] = 0;
        }
    }
    __syncthreads();

    const uint32_t a_sub16 = c_m >> 2;  // 0..3
    const uint32_t a_word4 = c_m & 3u;  // 0..3
    const float sc_x_rm = lds_scale_x[r_m];

    constexpr uint32_t PASSOS_KT = G15_OCULTO / 64u;     // 104
    constexpr size_t BLOCOS_K32 = G15_OCULTO >> 5;       // 208
    const uint4* const dados_u4 = reinterpret_cast<const uint4*>(lm_mat.dados);

    const uint32_t passo_vocab = gridDim.x * 128u;
    for (uint32_t v_base = blockIdx.x * 128u; v_base < G15_VOCAB; v_base += passo_vocab) {
        const bool onda_n16_valida = (v_base + onda * 16u < G15_VOCAB);
        const uint32_t bn16_onda = (v_base >> 4) + onda;
        const uint32_t col128 = onda * 16u + l16;
        const uint32_t v_abs_onda = v_base + col128;
        const bool v_onda_valido = (v_abs_onda < G15_VOCAB);
        const uint4* const base_b_onda =
            dados_u4 + (size_t(bn16_onda) * BLOCOS_K32 + size_t(metade)) * 16u + size_t(l16);

        auto pedir_x = [&](uint32_t kt) __attribute__((always_inline)) -> uint2 {
            if (r_m >= gamma) return make_uint2(0u, 0u);
            return *reinterpret_cast<const uint2*>(x_in + uint64_t(r_m) * G15_OCULTO + kt * 64u + c_m * 4u);
        };
        auto pedir_b_onda = [&](uint32_t kt) __attribute__((always_inline)) -> uint4 {
            if (!onda_n16_valida) return make_uint4(0u, 0u, 0u, 0u);
            return base_b_onda[size_t(kt) * 32u];
        };
        auto publicar_a = [&](uint32_t slot, const uint2& rx) __attribute__((always_inline)) {
            uint32_t pk4 = 0u;
            if (r_m < gamma) {
                const int8_t q0 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(rx.x)), sc_x_rm);
                const int8_t q1 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(rx.x >> 16)), sc_x_rm);
                const int8_t q2 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(rx.y)), sc_x_rm);
                const int8_t q3 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(rx.y >> 16)), sc_x_rm);
                pk4 = empacotar_i8x4_u32_g15(q0, q1, q2, q3);
            }
            lds_a_u32[slot][a_sub16][r_m][a_word4] = pk4;
        };

        v8f32_g15 acc_f32 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        v8i32_g15 acc_i32 = {0, 0, 0, 0, 0, 0, 0, 0};

        uint2 cur_x = pedir_x(0u);
        uint4 cur_b = pedir_b_onda(0u);
        publicar_a(0u, cur_x);
        uint32_t so_reg = v_onda_valido ? lm_mat.escalas_so_f16x2[size_t(v_abs_onda) * 26u + 0u] : 0u;
        barreira_lds_g15();

        #pragma unroll 1
        for (uint32_t kt = 0u; kt < PASSOS_KT; ++kt) {
            const uint32_t slot = kt & 1u;
            uint2 nxt_x = make_uint2(0u, 0u);
            uint4 nxt_b = make_uint4(0u, 0u, 0u, 0u);
            if (kt + 1u < PASSOS_KT) {
                nxt_x = pedir_x(kt + 1u);
                nxt_b = pedir_b_onda(kt + 1u);
            }

            v4i32_g15 meu_lo;
            v4i32_g15 meu_hi;
            desempacotar_fq4_u4_em_2x_v4i32_g15(cur_b, meu_lo, meu_hi);

            v4i32_g15 fb0_lo, fb0_hi, fb1_lo, fb1_hi;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t ml = static_cast<uint32_t>(meu_lo[w]);
                const uint32_t ol = __builtin_amdgcn_permlanex16(ml, ml, 0x76543210u, 0xfedcba98u, false, false);
                fb0_lo[w] = static_cast<int>((metade == 0u) ? ml : ol);
                fb1_lo[w] = static_cast<int>((metade == 0u) ? ol : ml);

                const uint32_t mh = static_cast<uint32_t>(meu_hi[w]);
                const uint32_t oh = __builtin_amdgcn_permlanex16(mh, mh, 0x76543210u, 0xfedcba98u, false, false);
                fb0_hi[w] = static_cast<int>((metade == 0u) ? mh : oh);
                fb1_hi[w] = static_cast<int>((metade == 0u) ? oh : mh);
            }

            const v4i32_g15 fa0_lo = *reinterpret_cast<const v4i32_g15*>(&lds_a_u32[slot][0u][l16][0]);
            const v4i32_g15 fa0_hi = *reinterpret_cast<const v4i32_g15*>(&lds_a_u32[slot][1u][l16][0]);
            const v4i32_g15 fa1_lo = *reinterpret_cast<const v4i32_g15*>(&lds_a_u32[slot][2u][l16][0]);
            const v4i32_g15 fa1_hi = *reinterpret_cast<const v4i32_g15*>(&lds_a_u32[slot][3u][l16][0]);
            acc_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0_lo, false, fb0_lo, acc_i32, false);
            acc_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0_hi, false, fb0_hi, acc_i32, false);
            acc_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1_lo, false, fb1_lo, acc_i32, false);
            acc_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1_hi, false, fb1_hi, acc_i32, false);

            if ((kt & 3u) == 3u) {
                const uint32_t g = kt >> 2;
                float sc_w = 0.0f;
                float off_w = 0.0f;
                extrair_scale_offset_fq4_g15(so_reg, sc_w, off_w);
                if ((g + 1u) < 26u && v_onda_valido) {
                    so_reg = lm_mat.escalas_so_f16x2[size_t(v_abs_onda) * 26u + (g + 1u)];
                }
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const uint32_t t = uint32_t(2 * r) + metade;
                    const float sx_val = static_cast<float>(lds_somax[t][g]);
                    acc_f32[r] = fmaf(static_cast<float>(acc_i32[r]) + off_w * sx_val, sc_w, acc_f32[r]);
                }
                acc_i32 = {0, 0, 0, 0, 0, 0, 0, 0};
            }

            if (kt + 1u < PASSOS_KT) {
                publicar_a(slot ^ 1u, nxt_x);
                cur_b = nxt_b;
                barreira_lds_g15();
            }
        }

        // Publica os 128 logits z_raw exatos (0 ULP, sem softcap) deste ladrilho para cada t < gamma
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const uint32_t t = uint32_t(2 * r) + metade;
            if (t < gamma) {
                if (v_onda_valido) {
                    const float val = acc_f32[r] * lds_scale_x[t];
                    if (!isfinite(val)) {
                        atomicOr(&lds_nfin_tok[t], 1u);
                        lds_tile_v[t][col128] = -INFINITY;
                    } else {
                        lds_tile_v[t][col128] = val;
                    }
                } else {
                    lds_tile_v[t][col128] = -INFINITY;
                }
            }
        }
        barreira_lds_g15();

        // Fusão Top-16 exata por meia-onda (r_m = 0..15 em paralelo, EXEC convergente nas 32 lanes)
        float top_v = lds_top_v[r_m][c_m];
        int32_t top_id = lds_top_id[r_m][c_m];
        for (uint32_t iter = 0u; iter < 16u; ++iter) {
            float min_v = top_v;
            int32_t min_id = top_id;
            uint32_t min_slot = c_m;
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                const float ov = __shfl_xor(min_v, off, 32);
                const int32_t oid = __shfl_xor(min_id, off, 32);
                const uint32_t oslot = __shfl_xor(min_slot, off, 32);
                const bool o_mais_fraco =
                    (oid < 0 && min_id < 0) ? (oslot < min_slot) : melhor_par_top16_cabeca_g15(min_v, min_id, ov, oid);
                if (o_mais_fraco) {
                    min_v = ov;
                    min_id = oid;
                    min_slot = oslot;
                }
            }

            float bv = -INFINITY;
            int32_t bid = -1;
            uint32_t bcol = 0u;
            if (r_m < gamma) {
                #pragma unroll
                for (uint32_t s = 0u; s < 8u; ++s) {
                    const uint32_t col = s * 16u + c_m;
                    const uint32_t v_cand = v_base + col;
                    if (v_cand < G15_VOCAB) {
                        const float cv = lds_tile_v[r_m][col];
                        if (isfinite(cv)) {
                            const int32_t cid = static_cast<int32_t>(v_cand);
                            if (melhor_par_top16_cabeca_g15(cv, cid, bv, bid)) {
                                bv = cv;
                                bid = cid;
                                bcol = col;
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                const float ov = __shfl_xor(bv, off, 32);
                const int32_t oid = __shfl_xor(bid, off, 32);
                const uint32_t ocol = __shfl_xor(bcol, off, 32);
                if (melhor_par_top16_cabeca_g15(ov, oid, bv, bid)) {
                    bv = ov;
                    bid = oid;
                    bcol = ocol;
                }
            }

            if (!melhor_par_top16_cabeca_g15(bv, bid, min_v, min_id)) {
                break;
            }
            if (c_m == min_slot) {
                top_v = bv;
                top_id = bid;
            }
            if (r_m < gamma && c_m == (bcol & 15u)) {
                lds_tile_v[r_m][bcol] = -INFINITY;
            }
        }
        if (r_m < gamma) {
            lds_top_v[r_m][c_m] = top_v;
            lds_top_id[r_m][c_m] = top_id;
        }
        barreira_lds_g15();
    }

    __syncthreads();
    if (r_m < gamma) {
        const uint32_t nfin = lds_nfin_tok[r_m];
        const uint32_t idx_out = (r_m * gridDim.x + blockIdx.x) * 16u + c_m;
        vals_parciais_out[idx_out] = (nfin != 0u) ? NAN : lds_top_v[r_m][c_m];
        ids_parciais_out[idx_out] = (nfin != 0u) ? -1 : lds_top_id[r_m][c_m];
    }
}

/**
 * Extrai em passada única WMMA QAT `INT4w × INT8a` (`BM ∈ {16, 32, 64}`, `1,0×` leitura dos `693 MiB` da `lm_head`!) os
 * `Top-16` logits lineares brutos **100% exatos (`0 ULP`)** (`z_raw`, sem softcap) por fatia de CTA para até `64`
 * propostas concatenadas (`B = 1..4` vagas × `15` propostas = `<= 60` linhas!) consumindo `(x_q, scale_x, soma_x)`
 * pré-quantizados uma única vez.
 *
 * @tparam BM altura do ladrilho de propostas `M` (`16u` para `1..16`, `32u` para `17..32`, `64u` para `33..64`)
 * @param lm_mat descritor residente da `lm_head [202048, 6656]` em `FormatoMatrizGlimmer15::FractionalQ4G256`
 * @param x_q `[gamma, 6656]` `int8_t` propostas pré-quantizadas
 * @param scale_x `[gamma]` `float` escalas por token arredondadas a `FP16`
 * @param soma_x `[gamma, 26]` `int32_t` somas exatas por grupo `gs = 256`
 * @param gamma quantidade total de propostas concatenadas (`1..BM`)
 * @param vals_parciais_out `[gamma, gridDim.x, 16]` FP32 `Top-16` logits `z_raw` exatos por CTA
 * @param ids_parciais_out `[gamma, gridDim.x, 16]` `int32_t` IDs de vocabulário correspondentes por CTA
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(80)`, Block: `(256)` (`<= 12,8 KiB` LDS em `BM <= 32` -> `4` CTAs/WGP = `80` CTAs; `17,4 KiB` LDS em
 *   `BM = 64` -> `3` CTAs/WGP = `60` CTAs, `0 ULP` e `0` scratch/spill em `gfx1150`, `gfx1151` e `gfx1152`).
 */
template <uint32_t BM>
__global__ __launch_bounds__(256, 2)
inline void glimmer15_cabeca_top16_wmma_fq4_int8a_df2_lote(
    MatrizDensaGlimmer15GPU lm_mat,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ scale_x,
    const int32_t* __restrict__ soma_x,
    uint32_t gamma,
    float* __restrict__ vals_parciais_out,
    int32_t* __restrict__ ids_parciais_out
) {
    static_assert(BM == 16u || BM == 32u || BM == 64u,
                  "glimmer15_cabeca_top16_wmma_fq4_int8a_df2_lote requires BM in {16, 32, 64}");
    constexpr uint32_t WM_GRUPOS = (BM == 16u) ? 1u : 2u;
    constexpr uint32_t ONDAS_N = 8u / WM_GRUPOS;
    constexpr uint32_t BN = ONDAS_N * 16u;
    constexpr uint32_t SUB_M = BM / (16u * WM_GRUPOS);
    constexpr uint32_t LINHAS_TILE_V = (BM <= 32u) ? BM : 32u;
    constexpr uint32_t PASSOS_KT = G15_OCULTO / 64u;
    constexpr size_t BLOCOS_K32 = G15_OCULTO >> 5;

    if (gamma == 0u || gamma > BM) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t metade = lane >> 4;
    const uint32_t swz_l16 = (l16 >> 1) & 3u;

    const uint32_t wm_grp = (BM == 16u) ? 0u : (onda >> 2);
    const uint32_t wn = (BM == 16u) ? onda : (onda & 3u);
    const uint32_t r_m = tid >> 4;
    const uint32_t c_m = tid & 15u;

    union alignas(16) LDSUniaoAouTileV {
        uint4 a[2][BM][4];
        float tile_v[LINHAS_TILE_V][BN];
    };
    __shared__ LDSUniaoAouTileV lds_u;
    __shared__ float lds_scale_x[BM];
    __shared__ float lds_sx_g[2][BM];
    __shared__ float lds_top_v[BM][16];
    __shared__ int32_t lds_top_id[BM][16];
    __shared__ uint32_t lds_nfin_tok[BM];

    #pragma unroll
    for (uint32_t b16 = 0u; b16 < (BM / 16u); ++b16) {
        const uint32_t tr = b16 * 16u + r_m;
        lds_top_v[tr][c_m] = -INFINITY;
        lds_top_id[tr][c_m] = -1;
    }
    if (tid < BM) {
        lds_scale_x[tid] = (tid < gamma) ? scale_x[tid] : 0.0f;
        lds_nfin_tok[tid] = 0u;
    }

    const uint32_t a_sub16 = tid & 3u;
    const uint32_t a_lin = tid >> 2;
    const uint32_t col_swz_a = a_sub16 ^ ((a_lin >> 1) & 3u);
    const uint4* const dados_u4 = reinterpret_cast<const uint4*>(lm_mat.dados);

    auto pedir_a = [&](uint32_t kt) __attribute__((always_inline)) -> uint4 {
        if (a_lin < gamma) {
            return *reinterpret_cast<const uint4*>(
                x_q + size_t(a_lin) * G15_OCULTO + size_t(kt) * 64u + size_t(a_sub16) * 16u);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    const uint32_t passo_vocab = gridDim.x * BN;
    for (uint32_t v_base = blockIdx.x * BN; v_base < G15_VOCAB; v_base += passo_vocab) {
        const bool onda_n16_valida = (v_base + wn * 16u < G15_VOCAB);
        const uint32_t bn16_onda = (v_base >> 4) + wn;
        const uint32_t col_bn = wn * 16u + l16;
        const uint32_t v_abs_onda = v_base + col_bn;
        const bool v_onda_valido = (v_abs_onda < G15_VOCAB);
        const uint4* const base_b_onda =
            dados_u4 + (size_t(bn16_onda) * BLOCOS_K32 + size_t(metade)) * 16u + size_t(l16);

        auto pedir_b_onda = [&](uint32_t kt) __attribute__((always_inline)) -> uint4 {
            return onda_n16_valida ? base_b_onda[size_t(kt) * 32u] : make_uint4(0u, 0u, 0u, 0u);
        };

        v8f32_g15 acc_f32[SUB_M];
        v8i32_g15 acc_i32[SUB_M];
        #pragma unroll
        for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
            acc_f32[sm] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            acc_i32[sm] = {0, 0, 0, 0, 0, 0, 0, 0};
        }

        if (a_lin < BM) {
            lds_u.a[0][a_lin][col_swz_a] = pedir_a(0u);
        }
        if (tid < BM) {
            lds_sx_g[0][tid] = (tid < gamma) ? static_cast<float>(soma_x[size_t(tid) * 26u + 0u]) : 0.0f;
        }
        uint4 cur_b = pedir_b_onda(0u);
        uint32_t so_reg = v_onda_valido ? lm_mat.escalas_so_f16x2[size_t(v_abs_onda) * 26u + 0u] : 0u;
        float prox_sx = 0.0f;
        barreira_lds_g15();

        #pragma unroll 1
        for (uint32_t kt = 0u; kt < PASSOS_KT; ++kt) {
            const uint32_t slot = kt & 1u;
            uint4 nxt_a = make_uint4(0u, 0u, 0u, 0u);
            uint4 nxt_b = make_uint4(0u, 0u, 0u, 0u);
            if (kt + 1u < PASSOS_KT) {
                nxt_a = pedir_a(kt + 1u);
                nxt_b = pedir_b_onda(kt + 1u);
            }
            if ((kt & 3u) == 0u && (kt + 4u < PASSOS_KT) && tid < BM) {
                const uint32_t g_prox = (kt >> 2) + 1u;
                prox_sx = (tid < gamma) ? static_cast<float>(soma_x[size_t(tid) * 26u + g_prox]) : 0.0f;
            }

            v4i32_g15 meu_lo;
            v4i32_g15 meu_hi;
            desempacotar_fq4_u4_em_2x_v4i32_g15(cur_b, meu_lo, meu_hi);

            v4i32_g15 fb0_lo, fb0_hi, fb1_lo, fb1_hi;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t ml = static_cast<uint32_t>(meu_lo[w]);
                const uint32_t ol = __builtin_amdgcn_permlanex16(ml, ml, 0x76543210u, 0xfedcba98u, false, false);
                fb0_lo[w] = static_cast<int>((metade == 0u) ? ml : ol);
                fb1_lo[w] = static_cast<int>((metade == 0u) ? ol : ml);

                const uint32_t mh = static_cast<uint32_t>(meu_hi[w]);
                const uint32_t oh = __builtin_amdgcn_permlanex16(mh, mh, 0x76543210u, 0xfedcba98u, false, false);
                fb0_hi[w] = static_cast<int>((metade == 0u) ? mh : oh);
                fb1_hi[w] = static_cast<int>((metade == 0u) ? oh : mh);
            }

            #pragma unroll
            for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
                const uint32_t lin = (wm_grp * SUB_M + sm) * 16u + l16;
                const v4i32_g15 fa0_lo = *reinterpret_cast<const v4i32_g15*>(&lds_u.a[slot][lin][0u ^ swz_l16]);
                const v4i32_g15 fa0_hi = *reinterpret_cast<const v4i32_g15*>(&lds_u.a[slot][lin][1u ^ swz_l16]);
                const v4i32_g15 fa1_lo = *reinterpret_cast<const v4i32_g15*>(&lds_u.a[slot][lin][2u ^ swz_l16]);
                const v4i32_g15 fa1_hi = *reinterpret_cast<const v4i32_g15*>(&lds_u.a[slot][lin][3u ^ swz_l16]);
                acc_i32[sm] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0_lo, false, fb0_lo, acc_i32[sm], false);
                acc_i32[sm] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0_hi, false, fb0_hi, acc_i32[sm], false);
                acc_i32[sm] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1_lo, false, fb1_lo, acc_i32[sm], false);
                acc_i32[sm] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1_hi, false, fb1_hi, acc_i32[sm], false);
            }

            if ((kt & 3u) == 3u) {
                const uint32_t g = kt >> 2;
                const uint32_t slot_g = g & 1u;
                float sc_w = 0.0f;
                float off_w = 0.0f;
                extrair_scale_offset_fq4_g15(so_reg, sc_w, off_w);
                if ((g + 1u) < 26u && v_onda_valido) {
                    so_reg = lm_mat.escalas_so_f16x2[size_t(v_abs_onda) * 26u + (g + 1u)];
                }
                #pragma unroll
                for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
                    const uint32_t m_tile = (wm_grp * SUB_M + sm) * 16u;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const uint32_t t = m_tile + uint32_t(2 * r) + metade;
                        acc_f32[sm][r] = fmaf(
                            static_cast<float>(acc_i32[sm][r]) + off_w * lds_sx_g[slot_g][t],
                            sc_w, acc_f32[sm][r]);
                    }
                    acc_i32[sm] = {0, 0, 0, 0, 0, 0, 0, 0};
                }
            }

            if ((kt & 3u) == 2u && (kt + 2u < PASSOS_KT) && tid < BM) {
                lds_sx_g[((kt >> 2) + 1u) & 1u][tid] = prox_sx;
            }

            if (kt + 1u < PASSOS_KT) {
                if (a_lin < BM) {
                    lds_u.a[slot ^ 1u][a_lin][col_swz_a] = nxt_a;
                }
                cur_b = nxt_b;
                barreira_lds_g15();
            }
        }
        barreira_lds_g15();

        constexpr uint32_t JANELAS_M = BM / LINHAS_TILE_V;
        constexpr uint32_t SUB16_POR_JANELA = LINHAS_TILE_V / 16u;
        constexpr uint32_t PASSOS_COL = BN / 16u;

        for (uint32_t jm = 0u; jm < JANELAS_M; ++jm) {
            if (BM <= 32u || wm_grp == jm) {
                #pragma unroll
                for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
                    const uint32_t m_tile_abs = (wm_grp * SUB_M + sm) * 16u;
                    const uint32_t m_tile_loc = m_tile_abs - jm * LINHAS_TILE_V;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const uint32_t t_abs = m_tile_abs + uint32_t(2 * r) + metade;
                        const uint32_t t_loc = m_tile_loc + uint32_t(2 * r) + metade;
                        float out_v = -INFINITY;
                        if (t_abs < gamma && v_onda_valido) {
                            const float val = acc_f32[sm][r] * lds_scale_x[t_abs];
                            if (!isfinite(val)) {
                                atomicOr(&lds_nfin_tok[t_abs], 1u);
                            } else {
                                out_v = val;
                            }
                        }
                        lds_u.tile_v[t_loc][col_bn] = out_v;
                    }
                }
            }
            barreira_lds_g15();

            for (uint32_t s16 = 0u; s16 < SUB16_POR_JANELA; ++s16) {
                const uint32_t t_loc = s16 * 16u + r_m;
                const uint32_t t_abs = jm * LINHAS_TILE_V + t_loc;
                float top_v = lds_top_v[t_abs][c_m];
                int32_t top_id = lds_top_id[t_abs][c_m];

                for (uint32_t iter = 0u; iter < 16u; ++iter) {
                    float min_v = top_v;
                    int32_t min_id = top_id;
                    uint32_t min_slot = c_m;
                    #pragma unroll
                    for (int off = 8; off >= 1; off >>= 1) {
                        const float ov = __shfl_xor(min_v, off, 32);
                        const int32_t oid = __shfl_xor(min_id, off, 32);
                        const uint32_t oslot = __shfl_xor(min_slot, off, 32);
                        const bool o_mais_fraco = (oid < 0 && min_id < 0)
                            ? (oslot < min_slot)
                            : melhor_par_top16_cabeca_g15(min_v, min_id, ov, oid);
                        if (o_mais_fraco) {
                            min_v = ov;
                            min_id = oid;
                            min_slot = oslot;
                        }
                    }

                    float bv = -INFINITY;
                    int32_t bid = -1;
                    uint32_t bcol = 0u;
                    if (t_abs < gamma) {
                        #pragma unroll
                        for (uint32_t sc = 0u; sc < PASSOS_COL; ++sc) {
                            const uint32_t col = sc * 16u + c_m;
                            const uint32_t v_cand = v_base + col;
                            if (v_cand < G15_VOCAB) {
                                const float cv = lds_u.tile_v[t_loc][col];
                                if (isfinite(cv)) {
                                    const int32_t cid = static_cast<int32_t>(v_cand);
                                    if (melhor_par_top16_cabeca_g15(cv, cid, bv, bid)) {
                                        bv = cv;
                                        bid = cid;
                                        bcol = col;
                                    }
                                }
                            }
                        }
                    }
                    #pragma unroll
                    for (int off = 8; off >= 1; off >>= 1) {
                        const float ov = __shfl_xor(bv, off, 32);
                        const int32_t oid = __shfl_xor(bid, off, 32);
                        const uint32_t ocol = __shfl_xor(bcol, off, 32);
                        if (melhor_par_top16_cabeca_g15(ov, oid, bv, bid)) {
                            bv = ov;
                            bid = oid;
                            bcol = ocol;
                        }
                    }

                    if (!melhor_par_top16_cabeca_g15(bv, bid, min_v, min_id)) {
                        break;
                    }
                    if (c_m == min_slot) {
                        top_v = bv;
                        top_id = bid;
                    }
                    if (t_abs < gamma && c_m == (bcol & 15u)) {
                        lds_u.tile_v[t_loc][bcol] = -INFINITY;
                    }
                }
                if (t_abs < gamma) {
                    lds_top_v[t_abs][c_m] = top_v;
                    lds_top_id[t_abs][c_m] = top_id;
                }
            }
            barreira_lds_g15();
        }
    }

    __syncthreads();
    for (uint32_t b16 = 0u; b16 < (BM / 16u); ++b16) {
        const uint32_t t_abs = b16 * 16u + r_m;
        if (t_abs < gamma) {
            const uint32_t nfin = lds_nfin_tok[t_abs];
            const uint32_t idx_out = (t_abs * gridDim.x + blockIdx.x) * 16u + c_m;
            vals_parciais_out[idx_out] = (nfin != 0u) ? NAN : lds_top_v[t_abs][c_m];
            ids_parciais_out[idx_out] = (nfin != 0u) ? -1 : lds_top_id[t_abs][c_m];
        }
    }
}

/**
 * Despacha a extração WMMA QAT `FractionalQ4G256` `Top-16` de logits lineares brutos exatos (`z_raw`, `0 ULP`) sobre
 * todas as `202.048` linhas da `lm_head` em passada única (`1,0×` leitura!) para `1 <= gamma <= 64` propostas do `DFlash2`.
 *
 * @param lm_mat descritor residente da `lm_head` em `FormatoMatrizGlimmer15::FractionalQ4G256`
 * @param h_norm_df2 `[gamma, 6656]` BF16 estados normalizados do `DFlash2`
 * @param gamma quantidade total de tokens propostos (`1..64`)
 * @param d_vals_parciais `[gamma, 80, 16]` FP32 saída parcial por CTA
 * @param d_ids_parciais `[gamma, 80, 16]` `int32_t` IDs parciais por CTA
 * @param stream stream HIP de execução
 * @param scratch_qat_int8 buffer device opcional alinhado a `16 B` para pré-quantizar `h_norm_df2` uma única vez
 * @param scratch_qat_bytes capacidade em bytes de `scratch_qat_int8`
 * @return void
 * @throws std::runtime_error em inglês caso `gamma` ou `lm_mat` sejam inválidos ou `hipGetLastError()` acuse falha
 * @llmdoc Pré-quantiza `h_norm_df2` uma única vez quando `scratch_qat_int8` está presente (`B = 1..4`) e despacha
 *   `BM ∈ {16, 32, 64}` sem reler os `693 MiB` da `lm_head`.
 */
inline void lancar_cabeca_top16_wmma_df2_g15(
    const MatrizDensaGlimmer15GPU& lm_mat,
    const uint16_t* h_norm_df2,
    uint32_t gamma,
    float* d_vals_parciais,
    int32_t* d_ids_parciais,
    hipStream_t stream,
    void* scratch_qat_int8 = nullptr,
    size_t scratch_qat_bytes = 0u
) {
    if (gamma == 0u) return;
    if (gamma > 64u || h_norm_df2 == nullptr || d_vals_parciais == nullptr || d_ids_parciais == nullptr ||
        lm_mat.formato != FormatoMatrizGlimmer15::FractionalQ4G256 ||
        (lm_mat.reservado_pad[0] & FLAG_MATRIZ_G15_W4A16_BF16) != 0u) {
        throw std::runtime_error(
            "lancar_cabeca_top16_wmma_df2_g15: invalid gamma or non-QAT FractionalQ4G256 lm_head");
    }
    const bool tem_scr_pre =
        (scratch_qat_int8 != nullptr) &&
        ((reinterpret_cast<uintptr_t>(scratch_qat_int8) & 15u) == 0u) &&
        (scratch_qat_bytes >= bytes_scratch_qat_int8_g15(gamma, G15_OCULTO));
    if (tem_scr_pre) {
        const auto vis = lancar_quantizar_x_qat_int8_g15(
            h_norm_df2, gamma, G15_OCULTO, 0u, G15_OCULTO, scratch_qat_int8, scratch_qat_bytes, stream);
        if (gamma <= 16u) {
            glimmer15_cabeca_top16_wmma_fq4_int8a_df2_lote<16u>
                <<<dim3(BLOCOS_CABECA_TOP16_WMMA_DF2_G15), dim3(256u), 0u, stream>>>(
                    lm_mat, vis.x_q, vis.scale_x, vis.soma_x, gamma, d_vals_parciais, d_ids_parciais);
        } else if (gamma <= 32u) {
            glimmer15_cabeca_top16_wmma_fq4_int8a_df2_lote<32u>
                <<<dim3(BLOCOS_CABECA_TOP16_WMMA_DF2_G15), dim3(256u), 0u, stream>>>(
                    lm_mat, vis.x_q, vis.scale_x, vis.soma_x, gamma, d_vals_parciais, d_ids_parciais);
        } else {
            glimmer15_cabeca_top16_wmma_fq4_int8a_df2_lote<64u>
                <<<dim3(BLOCOS_CABECA_TOP16_WMMA_DF2_G15), dim3(256u), 0u, stream>>>(
                    lm_mat, vis.x_q, vis.scale_x, vis.soma_x, gamma, d_vals_parciais, d_ids_parciais);
        }
    } else {
        if (gamma > 15u) {
            throw std::runtime_error(
                "lancar_cabeca_top16_wmma_df2_g15: scratch_qat_int8 is required when gamma > 15");
        }
        glimmer15_cabeca_top16_wmma_fq4_int8a_df2<<<dim3(BLOCOS_CABECA_TOP16_WMMA_DF2_G15), dim3(256u), 0u, stream>>>(
            lm_mat, h_norm_df2, gamma, d_vals_parciais, d_ids_parciais);
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        throw std::runtime_error(
            std::string("Failed to launch glimmer15_cabeca_top16_wmma_fq4_int8a_df2: ") + hipGetErrorString(err));
    }
}

/**
 * Materializa todos os logits exatos `[M, 202048]` em `FP32` já com `output_multiplier` e `final_logit_softcapping = 20.0f`
 * (`20.0f * tanhf(z * (MULTIPLICADOR_SAIDA / 20.0f))`) para sorteio estocástico (`T > 0`, `Gumbel-Max`, `top_p`, `top_k`)
 * e `logprobs` FP64 GPU.
 *
 * @param lm_bf16 `uint16_t[202048, 6656]` quando residente em BF16 (`nullptr` quando quantizada)
 * @param lm_mat descritor da matriz `lm_head` quantizada residente
 * @param x_in `[M, 6656]` BF16 estado oculto pós-norma final
 * @param logits_f32_out `[M, 202048]` FP32 saída de logits pós-softcap
 * @param tokens quantidade `M` de tokens
 * @return void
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
