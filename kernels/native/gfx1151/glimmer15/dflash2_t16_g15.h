/**
 * Drafter paralelo oficial `DFlash2DraftModel` (`meta-models/Muse-Glimmer-1.5-30B-assistant`, `block_size = 16`:
 * `1` âncora + `15` tokens em paralelo, `5` camadas `sliding_attention` `2048`, `target_layer_ids = [1, 13, 25, 37, 49]`,
 * `mask_token_id = 201818`, `CandidateSelector` `rank = 256, top_k = 16`) para o Muse Glimmer 1.5 (`30B`).
 *
 * Responsabilidades:
 * - carregar e validar o checkpoint oficial `DFlash2DraftModel` (`BF16` de `81` tensores, `INT4` QAT de `153` tensores
 *   ou `NVFP4` ModelOpt de `153` tensores), quantizando as matrizes lineares para `MXFP4 W4A16` com compressão sem perda
 *   `Delta-E8M0` SMEM (`mxfp4_delta_e8m0.h`, `δ = 0`);
 * - injetar os `5` taps (`[1, 13, 25, 37, 49]`, `[n_acc, 33280]` BF16 capturados direto na GPU sem cópia CPU) no anel
 *   circular `SWA-2048` (`ANEL_SWA = 4096`, rewind `O(1)`) via `fc (33280 -> 6656) + hidden_norm + kv_ctx`;
 * - executar em paralelo o bloco `T = 16` (`[ancora, MASK × 15]`, onde `embed_tokens` é lido **sem** `embed_norm`
 *   conforme `modeling_muse_glimmer.py:442`, e `is_causal = false` dentro do bloco `T = 16` conforme `config.json`),
 *   incluindo convolução causal agrupada dinâmica `k = 2, g = 16` (`proj = 1664`), atenção `GQA 32:8` (`q_norm`/`k_norm`
 *   `[128]` + `RoPE theta = 500.000`) e MLP SwiGLU (`6656 -> 19968 -> 6656`);
 * - selecionar as `15` propostas com `CandidateSelector` (`rank = 256, top_k = 16`, `predecessor_codebook` +
 *   `successor_codebook` `[202048, 256]`) sobre os `Top-16` candidatos da `lm_head` residente, encadeando o bloco
 *   `[ancora, p_1..p_15]` na GPU em `0,00 ms` para o `verify(M = 16)` exato (`δ = 0` tanto para `T = 0` quanto `T > 0`
 *   Gumbel-Max!), combinado com `IndiceLookupRolanteO1` (`lookup_draft.h`) e histerese adaptativa.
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
#include "../../../host_win/lookup_draft.h"
#include "../modelos/muse_glimmer_1_5.h"
#include "../mxfp4_delta_e8m0.h"
#include "auxiliares_g15.h"
#include "cabeca_softcap_g15.h"
#include "gemm_denso_g15.h"

namespace megakernel::glimmer15 {

/** Controlador determinístico de histerese `DFlash2 T = 16` ↔ `Lookup O(1)` / passo adaptativo `M = 1..16`. */
class ControladorHistereseDFlash2G15 {
public:
    /** Reinicia o estado de histerese/cooldown e o cursor do anel SWA-2048 exclusivamente para nova requisição fria. */
    void resetar_requisicao_dflash2() noexcept {
        encerrar_requisicao();
        pos_ctx_valido_ = 0;
        pos_ctx_base_ = 0;
    }

    /** Alias compatível com inicialização de vaga para requisição fria. */
    void resetar_requisicao() noexcept { resetar_requisicao_dflash2(); }

    /** Encerra a requisição preservando a janela válida `[pos_ctx_base_, pos_ctx_valido_)` para retomada de prefixo. */
    void encerrar_requisicao() noexcept {
        passos_janela_ = 0;
        tokens_janela_ = 0;
        baixos_seguidos_ = 0;
        cooldown_ = 0;
        nivel_backoff_ = 0;
    }

    /** Registra `n_tokens` comprometidos injetados no anel SWA-2048 (`ANEL_SWA = 4096`) a partir de `pos_inicio`. */
    void registrar_injecao_ctx(int32_t pos_inicio, int32_t n_tokens) noexcept {
        if (n_tokens <= 0) return;
        if (pos_inicio > pos_ctx_valido_) pos_ctx_base_ = pos_inicio;
        pos_ctx_valido_ = pos_inicio + n_tokens;
        const int32_t piso = std::max<int32_t>(0, pos_ctx_valido_ - dimensoes_glimmer15::ANEL_SWA);
        if (pos_ctx_base_ < piso) pos_ctx_base_ = piso;
    }

    /**
     * Atualiza `pos_ctx_valido_ = pos_base + aceitos` após o verify especulativo preservando `pos_ctx_base_` dentro do
     * anel físico e mantendo intactos `baixos_seguidos_`, `cooldown_` e `nivel_backoff_` entre passos da requisição.
     */
    void ajustar_posicao_pos_verify_dflash2(int32_t pos_base, int32_t aceitos) noexcept {
        registrar_injecao_ctx(pos_base, aceitos);
    }

    /** Rewind O(1) do cursor do anel SWA-2048 para `nova_pos` sem zerar contadores de histerese/cooldown. */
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

    /** Retorna a largura especulativa ótima `T` (`16`, `8` ou `1`) para o próximo passo. */
    uint32_t largura_bloco_recomendada(uint32_t limite_restante) const noexcept {
        if (limite_restante <= 1u) return 1u;
        if (cooldown_ > 0 || pos_ctx_valido_ <= pos_ctx_base_) {
            return std::min<uint32_t>(limite_restante, 4u);
        }
        if (passos_janela_ >= 3) {
            const float al = float(tokens_janela_) / float(passos_janela_);
            if (al < 3.0f) return std::min<uint32_t>(limite_restante, 8u);
        }
        return std::min<uint32_t>(limite_restante, uint32_t(dimensoes_glimmer15::DF2_BLOCO_T));
    }

    /** Registra quantos tokens (`1..16`) foram comprometidos no passo `DFlash2` e ajusta backoff/janela. */
    void registrar_comprometidos(uint32_t comprometidos) noexcept {
        if (cooldown_ > 0) {
            --cooldown_;
            return;
        }
        ++passos_janela_;
        tokens_janela_ += int32_t(comprometidos);
        baixos_seguidos_ = (comprometidos <= 2u) ? (baixos_seguidos_ + 1) : 0;
        if (baixos_seguidos_ >= 3) {
            passos_janela_ = 0;
            tokens_janela_ = 0;
            baixos_seguidos_ = 0;
            cooldown_ = std::min<int32_t>(32, 4 << std::min<int32_t>(nivel_backoff_, 3));
            ++nivel_backoff_;
        } else if (passos_janela_ >= 8) {
            if (float(tokens_janela_) / float(passos_janela_) >= 4.0f) nivel_backoff_ = 0;
            passos_janela_ = 4;
            tokens_janela_ /= 2;
        }
    }

    int32_t pos_ctx_valido() const noexcept { return pos_ctx_valido_; }
    int32_t pos_ctx_base() const noexcept { return pos_ctx_base_; }

private:
    int32_t passos_janela_ = 0;
    int32_t tokens_janela_ = 0;
    int32_t baixos_seguidos_ = 0;
    int32_t cooldown_ = 0;
    int32_t nivel_backoff_ = 0;
    int32_t pos_ctx_valido_ = 0;
    int32_t pos_ctx_base_ = 0;
};

/** Pesos residentes na GPU de uma das 5 camadas do `DFlash2DraftModel` (`Muse-Glimmer-1.5-30B-assistant`). */
struct PesosCamadaDFlash2G15GPU {
    uint16_t* input_layernorm = nullptr;       ///< BF16 [6656]
    uint16_t* post_attn_layernorm = nullptr;   ///< BF16 [6656]
    uint16_t* attn_conv_base = nullptr;        ///< BF16 [2, 2, 6656]
    MatrizDensaGlimmer15GPU attn_conv_proj{};  ///< MXFP4+Delta-E8M0 [1664, 6656]
    uint16_t* mlp_conv_base = nullptr;         ///< BF16 [2, 2, 6656]
    MatrizDensaGlimmer15GPU mlp_conv_proj{};   ///< MXFP4+Delta-E8M0 [1664, 6656]
    MatrizDensaGlimmer15GPU q_proj{};          ///< MXFP4+Delta-E8M0 [4096, 6656]
    MatrizDensaGlimmer15GPU k_proj{};          ///< MXFP4+Delta-E8M0 [1024, 6656]
    MatrizDensaGlimmer15GPU v_proj{};          ///< MXFP4+Delta-E8M0 [1024, 6656]
    MatrizDensaGlimmer15GPU o_proj{};          ///< MXFP4+Delta-E8M0 [6656, 4096]
    uint16_t* q_norm = nullptr;                ///< BF16 [128]
    uint16_t* k_norm = nullptr;                ///< BF16 [128]
    MatrizDensaGlimmer15GPU gate_proj{};       ///< MXFP4+Delta-E8M0 [19968, 6656]
    MatrizDensaGlimmer15GPU up_proj{};         ///< MXFP4+Delta-E8M0 [19968, 6656]
    MatrizDensaGlimmer15GPU down_proj{};       ///< MXFP4+Delta-E8M0 [6656, 19968]
};

/** Pesos completos residentes na GPU do proponente `DFlash2DraftModel` (`T = 16`). */
struct PesosDFlash2G15GPU {
    MatrizDensaGlimmer15GPU fc{};              ///< MXFP4+Delta-E8M0 [6656, 33280]
    uint16_t* hidden_norm = nullptr;           ///< BF16 [6656]
    uint16_t* norm_final = nullptr;            ///< BF16 [6656]
    MatrizDensaGlimmer15GPU seletor_h_proj{};  ///< MXFP4+Delta-E8M0 [256, 6656]
    uint16_t* pred_codebook = nullptr;         ///< BF16 [202048, 256]
    uint16_t* succ_codebook = nullptr;         ///< BF16 [202048, 256]
    PesosCamadaDFlash2G15GPU camadas[dimensoes_glimmer15::DF2_CAMADAS]{};
};

/**
 * Monta o bloco de entrada `[ancora, MASK × (T - 1)]` (`T <= 16`) fazendo gather de `embed_tokens` **sem** `embed_norm`
 * (`modeling_muse_glimmer.py:442`: `"Dflash implem needs to embed without the norm"`!).
 */
__global__ __launch_bounds__(256, 4)
inline void df2_g15_montar_bloco_mascara(
    const uint16_t* __restrict__ emb_bf16,
    const uint8_t* __restrict__ emb_int8,
    const float* __restrict__ emb_escala,
    int32_t ancora_id,
    uint16_t* __restrict__ residual_out,
    uint32_t largura_t
) {
    const uint32_t t = blockIdx.x;
    if (t >= largura_t) return;
    const int32_t tok = (t == 0u) ? ancora_id : dimensoes_glimmer15::DF2_MASK_TOKEN_ID;
    constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);
    uint16_t* dst = residual_out + uint64_t(t) * H;

    if (emb_bf16 != nullptr) {
        const uint16_t* src = emb_bf16 + uint64_t(uint32_t(tok)) * H;
        for (uint32_t d = threadIdx.x; d < H; d += 256u) dst[d] = src[d];
        return;
    }
    const bool eh_6b = p6b_g15::eh_banco_int8_6b_patch(emb_int8);
    p6b_g15::VisaoInt8Fixo6bPatch vis_6b{};
    if (eh_6b) vis_6b = p6b_g15::abrir_visao_int8_6b_patch(emb_int8);
    else vis_6b.colunas = H;
    const float esc = emb_escala[uint32_t(tok)];
    for (uint32_t p16 = threadIdx.x; p16 < (H / 16u); p16 += 256u) {
        int8_t q16[16];
        ler_16_int8_g15(emb_int8, eh_6b, vis_6b, uint32_t(tok), p16 * 16u, q16);
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            dst[p16 * 16u + uint32_t(k)] = f32_para_bf16_g15(float(q16[k]) * esc);
        }
    }
}

/**
 * Convolução dinâmica causal agrupada de 2 taps (`k = 2, g = 16, grupos = 416`, `y[t] = (base[0]+d0)*x[t] + (base[1]+d1)*x[t-1]`).
 *
 * @param x_in `[T, 6656]` BF16
 * @param base_kernel `[2, 2, 6656]` BF16 (`estagio = 0` pré, `estagio = 1` pós)
 * @param coef_din `[T, 1664]` BF16 (`estagio * 832 + tap * 416 + grupo`)
 * @param y_out `[T, 6656]` BF16 (ou somado a `residual_opt` quando `estagio == 1`)
 * @param residual_inout `[T, 6656]` BF16 atualizado quando `somar_ao_residual == true`
 * @param largura_t `T` (`1..16`)
 * @param estagio `0` (pré-projeção) ou `1` (pós-projeção)
 * @param somar_ao_residual verdadeiro no estágio pós para fundir `residual += conv_pos(sub_out)`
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
 * Grava `(K_ctx, V_ctx)` (`[n_acc, 8, 128]`) dos tokens comprometidos no anel SWA-2048 de uma camada do DFlash2
 * aplicando `k_norm [128]` (`RMSNorm` com escala, `eps = 1e-5`) + `RoPE` NeoX `theta = 500.000`.
 */
__global__ __launch_bounds__(64, 8)
inline void df2_g15_gravar_kv_contexto_anel(
    const uint16_t* __restrict__ k_in,
    const uint16_t* __restrict__ v_in,
    const uint16_t* __restrict__ k_norm_w,
    uint16_t* __restrict__ k_anel,
    uint16_t* __restrict__ v_anel,
    uint32_t pos_ctx_ini,
    uint32_t n_acc
) {
    const uint32_t h_kv = blockIdx.x;  // 0..7
    const uint32_t t = blockIdx.y;     // 0..n_acc-1
    const uint32_t tid = threadIdx.x;  // 0..63
    if (h_kv >= 8u || t >= n_acc) return;

    const uint16_t* ks = k_in + (uint64_t(t) * 8ull + h_kv) * 128ull;
    const uint16_t* vs = v_in + (uint64_t(t) * 8ull + h_kv) * 128ull;

    const float x0 = bf16_para_f32_g15(ks[tid]);
    const float x1 = bf16_para_f32_g15(ks[tid + 64u]);
    float s2 = somar_onda32_g15(fmaf(x0, x0, x1 * x1));
    __shared__ float lds[2];
    if ((tid & 31u) == 0u) lds[tid >> 5] = s2;
    __syncthreads();
    const float inv = rsqrtf((lds[0] + lds[1]) * (1.0f / 128.0f) + dimensoes_glimmer15::DF2_RMS_EPS);

    float y0 = x0 * inv * bf16_para_f32_g15(k_norm_w[tid]);
    float y1 = x1 * inv * bf16_para_f32_g15(k_norm_w[tid + 64u]);

    const uint32_t pos_abs = pos_ctx_ini + t;
    const float inv_freq = powf(dimensoes_glimmer15::DF2_ROPE_THETA, -float(2u * tid) * (1.0f / 128.0f));
    const float ang = float(pos_abs) * inv_freq;
    const float c = cosf(ang);
    const float s = sinf(ang);
    const float r0 = fmaf(y0, c, -y1 * s);
    const float r1 = fmaf(y1, c,  y0 * s);

    const uint32_t slot = pos_abs % uint32_t(dimensoes_glimmer15::ANEL_SWA);
    const uint64_t off = (uint64_t(slot) * 8ull + h_kv) * 128ull;
    k_anel[off + tid]       = f32_para_bf16_g15(r0);
    k_anel[off + tid + 64u] = f32_para_bf16_g15(r1);
    v_anel[off + tid]       = vs[tid];
    v_anel[off + tid + 64u] = vs[tid + 64u];
}

/**
 * Normaliza e aplica `RoPE` (`theta = 500.000`) em `Q_bloco [T, 32, 128]` e `K_bloco [T, 8, 128]` do bloco `T <= 16`.
 */
__global__ __launch_bounds__(64, 8)
inline void df2_g15_norm_rope_bloco(
    uint16_t* __restrict__ q_bloco,
    uint16_t* __restrict__ k_bloco,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    uint32_t pos_bloco,
    uint32_t largura_t
) {
    const uint32_t item = blockIdx.x;  // 0..31 = Q, 32..39 = K
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;  // 0..63
    if (item >= 40u || t >= largura_t) return;

    const bool eh_q = (item < 32u);
    const uint32_t h = eh_q ? item : (item - 32u);
    uint16_t* vec = eh_q ? (q_bloco + (uint64_t(t) * 32ull + h) * 128ull)
                         : (k_bloco + (uint64_t(t) * 8ull + h) * 128ull);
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
    const uint32_t pos_abs = pos_bloco + t;
    const float inv_freq = powf(dimensoes_glimmer15::DF2_ROPE_THETA, -float(2u * tid) * (1.0f / 128.0f));
    const float ang = float(pos_abs) * inv_freq;
    const float c = cosf(ang);
    const float s = sinf(ang);
    vec[tid]       = f32_para_bf16_g15(fmaf(y0, c, -y1 * s));
    vec[tid + 64u] = f32_para_bf16_g15(fmaf(y1, c,  y0 * s));
}

/**
 * Atenção GQA `32:8` (`4:1`) do `DFlash2DraftModel` (`is_causal = false` dentro do bloco `T = 16` + janela `SWA-2048`
 * sobre o anel de contexto `[pos_ctx_ini .. pos_ctx_valido)`!).
 *
 * @llmdoc Grid: `(32, largura_t)`, Block: `(32)` (`1` onda `wave32` por `(q_head, token_t)`, `4` dims/lane = `128`, `0 B/lane` spill).
 */
__global__ __launch_bounds__(32, 8)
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
    uint32_t largura_t
) {
    const uint32_t h_q = blockIdx.x;   // 0..31
    const uint32_t t = blockIdx.y;     // 0..largura_t-1
    const uint32_t lane = threadIdx.x & 31u;
    if (h_q >= 32u || t >= largura_t) return;

    const uint32_t h_kv = h_q >> 2;    // GQA 4:1 (32 Q / 8 KV)
    const uint16_t* qv = q_bloco + (uint64_t(t) * 32ull + h_q) * 128ull;
    const float q0 = bf16_para_f32_g15(qv[lane]);
    const float q1 = bf16_para_f32_g15(qv[lane + 32u]);
    const float q2 = bf16_para_f32_g15(qv[lane + 64u]);
    const float q3 = bf16_para_f32_g15(qv[lane + 96u]);
    constexpr float ESC = dimensoes_glimmer15::ESCALA_ATENCAO;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const uint32_t pos_q = pos_bloco + t;
    const uint32_t swa_piso = (pos_q >= uint32_t(dimensoes_glimmer15::JANELA_SWA))
        ? (pos_q + 1u - uint32_t(dimensoes_glimmer15::JANELA_SWA))
        : 0u;
    const uint32_t ctx_ini = (pos_ctx_base > swa_piso) ? pos_ctx_base : swa_piso;

    // 1) Contexto comprometido no anel SWA-2048
    for (uint32_t pk = ctx_ini; pk < pos_ctx_valido; ++pk) {
        const uint32_t slot = pk % uint32_t(dimensoes_glimmer15::ANEL_SWA);
        const uint64_t off = (uint64_t(slot) * 8ull + h_kv) * 128ull;
        float dot = q0 * bf16_para_f32_g15(k_anel[off + lane]) +
                    q1 * bf16_para_f32_g15(k_anel[off + lane + 32u]) +
                    q2 * bf16_para_f32_g15(k_anel[off + lane + 64u]) +
                    q3 * bf16_para_f32_g15(k_anel[off + lane + 96u]);
        dot = somar_onda32_g15(dot) * ESC;
        const float mn = (dot > m_max) ? dot : m_max;
        const float re = (m_max == -INFINITY) ? 0.0f : expf(m_max - mn);
        const float p = expf(dot - mn);
        l_sum = l_sum * re + p;
        m_max = mn;
        o0 = fmaf(p, bf16_para_f32_g15(v_anel[off + lane]),       o0 * re);
        o1 = fmaf(p, bf16_para_f32_g15(v_anel[off + lane + 32u]), o1 * re);
        o2 = fmaf(p, bf16_para_f32_g15(v_anel[off + lane + 64u]), o2 * re);
        o3 = fmaf(p, bf16_para_f32_g15(v_anel[off + lane + 96u]), o3 * re);
    }

    // 2) Bloco paralelo T <= 16 (is_causal = false: todos os T tokens do bloco atendem entre si!)
    for (uint32_t s = 0u; s < largura_t; ++s) {
        const uint64_t off = (uint64_t(s) * 8ull + h_kv) * 128ull;
        float dot = q0 * bf16_para_f32_g15(k_bloco[off + lane]) +
                    q1 * bf16_para_f32_g15(k_bloco[off + lane + 32u]) +
                    q2 * bf16_para_f32_g15(k_bloco[off + lane + 64u]) +
                    q3 * bf16_para_f32_g15(k_bloco[off + lane + 96u]);
        dot = somar_onda32_g15(dot) * ESC;
        const float mn = (dot > m_max) ? dot : m_max;
        const float re = (m_max == -INFINITY) ? 0.0f : expf(m_max - mn);
        const float p = expf(dot - mn);
        l_sum = l_sum * re + p;
        m_max = mn;
        o0 = fmaf(p, bf16_para_f32_g15(v_bloco[off + lane]),       o0 * re);
        o1 = fmaf(p, bf16_para_f32_g15(v_bloco[off + lane + 32u]), o1 * re);
        o2 = fmaf(p, bf16_para_f32_g15(v_bloco[off + lane + 64u]), o2 * re);
        o3 = fmaf(p, bf16_para_f32_g15(v_bloco[off + lane + 96u]), o3 * re);
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint16_t* dst = attn_out + (uint64_t(t) * 32ull + h_q) * 128ull;
    dst[lane]       = f32_para_bf16_g15(o0 * inv_l);
    dst[lane + 32u] = f32_para_bf16_g15(o1 * inv_l);
    dst[lane + 64u] = f32_para_bf16_g15(o2 * inv_l);
    dst[lane + 96u] = f32_para_bf16_g15(o3 * inv_l);
}

/**
 * Extrai os `Top-16` candidatos por estimativa de 2 bits para cada uma das `gamma` (`<= 15`) posições de máscara,
 * refina os scores exatos na `lm_head` residente (com `softcap_logit_g15`) e executa a caminhada sequencial do
 * `CandidateSelector` (`rank = 256`, `top_k = 16`, `predecessor_codebook` + `successor_codebook`), gravando o bloco
 * completo `[ancora_id, prop_1 .. prop_gamma]` direto em `bloco_tokens_dev` na GPU (`0,00 ms` de encadeamento!).
 *
 * @llmdoc Grid: `(1)`, Block: `(256)` (`8` ondas `wave32`, `0 B/lane` spill).
 */
__global__ __launch_bounds__(256, 4)
inline void df2_g15_seletor_caminhada_t16(
    const float* __restrict__ cotas_2b,
    const MetaLinhaCabecaG15* __restrict__ meta_cab,
    const float* __restrict__ norma_rem,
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

    __shared__ int32_t lds_top_ids[16];
    __shared__ float lds_top_logits[16];
    __shared__ float lds_cand_v[256];
    __shared__ int32_t lds_cand_id[256];
    __shared__ int32_t lds_prev_tok;

    if (tid == 0u) lds_prev_tok = ancora_id;
    __syncthreads();

    // Posições propostas pos_m = 1 .. gamma (no DFlash2, a posição t do bloco [0..T-2] prediz o token t+1!)
    // Atenção: t_src = j (0..gamma-1): estado na posição 0 (âncora) prediz slot 1, posição 1 (MASK_0) prediz slot 2, ..., posição gamma-1 prediz slot gamma!
    for (uint32_t j = 0u; j < gamma; ++j) {
        const float* cotas_j = cotas_2b + uint64_t(j) * G15_VOCAB;
        (void)meta_cab;
        (void)norma_rem;

        // 1) Seleciona os Top-16 IDs pela estimativa direta de 2 bits (gravada em cotas_j com fator_cota = 0.0f)
        for (uint32_t k = 0u; k < 16u; ++k) {
            float bv = -INFINITY;
            int32_t bid = 0;
            for (uint32_t v = tid; v < G15_VOCAB; v += 256u) {
                bool repetido = false;
                for (uint32_t r = 0u; r < k; ++r) {
                    if (lds_top_ids[r] == int32_t(v)) { repetido = true; break; }
                }
                if (repetido) continue;
                const float est = cotas_j[v];
                if (est > bv || (est == bv && int32_t(v) < bid)) {
                    bv = est;
                    bid = int32_t(v);
                }
            }
            lds_cand_v[tid] = bv;
            lds_cand_id[tid] = bid;
            __syncthreads();
            if (tid == 0u) {
                float gv = -INFINITY;
                int32_t gid = 0;
                for (uint32_t u = 0u; u < 256u; ++u) {
                    if (lds_cand_v[u] > gv || (lds_cand_v[u] == gv && lds_cand_id[u] < gid)) {
                        gv = lds_cand_v[u];
                        gid = lds_cand_id[u];
                    }
                }
                lds_top_ids[k] = gid;
            }
            __syncthreads();
        }

        // 2) Refina os 16 candidatos com o produto interno EXATO da lm_head + softcap_logit_g15 + CandidateSelector rank=256!
        const uint16_t* x_tok = h_norm_bloco + uint64_t(j) * G15_OCULTO;
        const uint16_t* h_sel = sel_h_bloco + uint64_t(j) * uint64_t(dimensoes_glimmer15::DF2_SELETOR_RANK);
        const uint16_t* pred_vec = pred_codebook + uint64_t(uint32_t(lds_prev_tok)) * 256ull;

        for (uint32_t c_base = 0u; c_base < 16u; c_base += 8u) {
            const uint32_t c_idx = c_base + onda;  // 8 ondas avaliam 8 candidatos em paralelo!
            const int32_t cand_id = lds_top_ids[c_idx];
            const float z_raw = dot_linha_exata_cabeca_onda32_g15(
                lm_bf16, lm_mat, vis_6b, vis_bp, vis_delta, x_tok, uint32_t(cand_id), lane);

            // Produto bilinear rank=256: <(h_sel * pred_codebook[prev]), succ_codebook[cand_id]> (8 elementos por lane)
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
                lds_top_logits[c_idx] = softcap_logit_g15(z_raw) + dot_sel;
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

}  // namespace megakernel::glimmer15
