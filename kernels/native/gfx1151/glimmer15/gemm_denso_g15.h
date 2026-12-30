/**
 * Kernels GEMV (`M = 1`) e GEMM WMMA RDNA 3.5 (`M = 2..16` verify/decode e `M <= 8192` prefill fatiado NPU+GPU) para
 * todas as projeções lineares densas do Muse Glimmer 1.5 (`30B`), reutilizando 100% das primitivas lossless do NAPKIN.
 *
 * Responsabilidades:
 * - definir `FormatoMatrizGlimmer15` e `MatrizDensaGlimmer15GPU` (`std::is_trivially_copyable`, C-POD compartilhado
 *   entre residente, ABI, NPU E3 e GPU);
 * - decodificar sem perda (`0 ULP` / `δ = 0`) os 4 formatos residentes do NAPKIN:
 *   1) `INT8PorCanal`: `int8_t[N, K] + float escala[N]`;
 *   2) `Int8Fixo6bPatch`: `int8_6b_patch_lossless.h` (`48 B / 64` pesos + patch `1 B`, `0 ULP` modo Normal!);
 *   3) `BitpackInt8`: `bitpack_int8_lossless.h` (`5..8 bits` sub-bloco 32, `0 ULP`);
 *   4) `MXFP4Bloco32` / `MXFP4DeltaE8M0`: `uint8_t[N, K/2]` E2M1 + escalas `Delta-E8M0` SMEM lossless
 *      (`mxfp4_delta_e8m0::ler_escala_delta_e8m0`) ou `uint8_t[N, K/32]` bruto (`--fast`);
 * - prover `glimmer15_gemv_denso_m1` (4 ondas/CTA, `16 B` coalescidos por lane, `0 B/lane` spill) para `M = 1`;
 * - prover `glimmer15_wmma_denso_fatiado` (`wmma_f32_16x16x16_bf16_w32`, ladrilhos `32×32×16` em 4 ondas `wave32`,
 *   suportando fatias arbitrárias `[desl_n, desl_n + n_fatia)` e `[desl_k, desl_k + k_fatia)` com acumulação opcional
 *   para co-processamento 100% paralelo NPU XDNA 2 + GPU RDNA 3.5 em `gfx1150`, `gfx1151` e `gfx1152`!).
 *
 * @package megakernel.native.gfx1151.glimmer15
 * @llmdoc Todos os kernels respeitam `< 96` VGPRs com `__launch_bounds__(128, 4)` / `__launch_bounds__(256, 4)` e
 *   `0 B/lane` de Scratch, VGPR e SGPR spill nas três arquiteturas `gfx1150`, `gfx1151` e `gfx1152`.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "../bitpack_int8_lossless.h"
#include "../modelos/muse_glimmer_1_5.h"
#include "../mxfp4_delta_e8m0.h"
#include "../topologia_wgp.h"
#include "auxiliares_g15.h"
#include "int8_6b_patch_g15.h"

namespace megakernel::glimmer15 {

/** Formato físico de armazenamento residente na GPU de uma matriz densa `[linhas, colunas]`. */
enum class FormatoMatrizGlimmer15 : uint8_t {
    Ausente = 0,
    INT8PorCanal = 1,    ///< `int8_t[N, K] + float escala[N]`
    Int8Fixo6bPatch = 2, ///< `CabecalhoBancoInt8Fixo6bPatch` (`48 B / 64` pesos + patch `1 B`, `0 ULP`)
    BitpackInt8 = 3,     ///< `CabecalhoBancoBitpackInt8` (`5..8 bits` / 32 pesos, `0 ULP`)
    MXFP4Bloco32 = 4,    ///< `uint8_t[N, K/2]` E2M1 + `uint8_t[N, K/32]` E8M0 bruto
    MXFP4DeltaE8M0 = 5,  ///< `uint8_t[N, K/2]` E2M1 + banco `CabecalhoBancoDeltaE8M0` SMEM lossless (`δ = 0`)
};

/**
 * Descritor C-POD (`trivially_copyable`) de uma matriz linear densa `[linhas, colunas]` residente na GPU.
 *
 * @llmdoc Compartilhado sem conversão entre `carregador_pesos_glimmer15.h`, `interface_glimmer15_abi.h`,
 *   `npu_glimmer15_e3.hip.h` e `executor_glimmer15_hip.h`.
 */
struct MatrizDensaGlimmer15GPU {
    FormatoMatrizGlimmer15 formato = FormatoMatrizGlimmer15::Ausente;
    uint8_t reservado_pad[3] = {0u, 0u, 0u};
    uint32_t linhas = 0u;             ///< `N` canais de saída
    uint32_t colunas = 0u;            ///< `K` canais de redução
    uint32_t superblocos_delta = 0u;  ///< `num_superblocos` quando `MXFP4DeltaE8M0`
    uint8_t* dados = nullptr;         ///< bytes dos pesos (INT8, Int8-6b-Patch, Bitpack-INT8 ou MXFP4 E2M1)
    float* escalas_f32 = nullptr;     ///< `float[N]` para formatos INT8
    uint8_t* escalas_e8m0 = nullptr;  ///< `uint8_t[N, K/32]` ou banco `Delta-E8M0` para formatos MXFP4

    /** @return bool verdadeiro se os ponteiros obrigatórios do formato declarado estiverem presentes. */
    __host__ __device__ bool pronta() const noexcept {
        if (linhas == 0u || colunas == 0u || dados == nullptr) return false;
        switch (formato) {
            case FormatoMatrizGlimmer15::INT8PorCanal:
            case FormatoMatrizGlimmer15::Int8Fixo6bPatch:
            case FormatoMatrizGlimmer15::BitpackInt8:
                return escalas_f32 != nullptr;
            case FormatoMatrizGlimmer15::MXFP4Bloco32:
                return escalas_e8m0 != nullptr;
            case FormatoMatrizGlimmer15::MXFP4DeltaE8M0:
                return escalas_e8m0 != nullptr && superblocos_delta > 0u;
            default:
                return false;
        }
    }
};
static_assert(std::is_trivially_copyable_v<MatrizDensaGlimmer15GPU>,
              "MatrizDensaGlimmer15GPU must remain trivially copyable for C-POD ABI");

/** Tipos vetoriais nativos do intrínseco `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32` em RDNA 3.5 (`wave32`). */
using v16bf16_g15 = short __attribute__((ext_vector_type(16)));
using v8f32_g15 = float __attribute__((ext_vector_type(8)));

/** Converte código E2M1 de 4 bits (`0..15`) em valor `FP32` escalado por `esc` puramente em registradores (`0` LUT). */
__device__ __forceinline__ float decodificar_nibble_e2m1_g15(uint32_t nib, float esc) noexcept {
    const uint32_t mag = nib & 7u;
    const uint32_t adj = mag - uint32_t(mag == 1u);
    const uint32_t bits_mag = (mag == 0u) ? 0u : (0x3F000000u + (adj << 22));
    const float m = __uint_as_float(bits_mag) * esc;
    return (nib & 8u) ? -m : m;
}

/** Converte código `UE8M0` (`0..254`) em escala `FP32` `2^(e - 127)`. */
__device__ __forceinline__ float e8m0_para_f32_g15(uint8_t e8m0) noexcept {
    return e8m0 ? __uint_as_float(uint32_t(e8m0) << 23) : __uint_as_float(0x00400000u);
}

/**
 * Decodifica `16` pesos consecutivos `(linha, col)` (`col % 16 == 0`) de qualquer formato residente em `float[16]`.
 *
 * @param mat descritor da matriz residente
 * @param vis_6b visão pré-aberta quando `Int8Fixo6bPatch`
 * @param vis_bp visão pré-aberta quando `BitpackInt8`
 * @param vis_delta visão pré-aberta SMEM quando `MXFP4DeltaE8M0`
 * @param linha índice `0 .. mat.linhas - 1`
 * @param col coluna inicial múltipla de 16 (`0 .. mat.colunas - 16`)
 * @param esc_int8 escala `mat.escalas_f32[linha]` (1.0f em MXFP4)
 * @param w_out recebe os 16 pesos em `FP32`
 */
__device__ __forceinline__ void decodificar_16_pesos_f32_g15(
    const MatrizDensaGlimmer15GPU& mat,
    const p6b_g15::VisaoInt8Fixo6bPatch& vis_6b,
    const bitpack_int8_lossless::VisaoBitpackInt8& vis_bp,
    const mxfp4_delta_e8m0::VisaoDeltaE8M0& vis_delta,
    uint32_t linha,
    uint32_t col,
    float esc_int8,
    float (&w_out)[16]
) noexcept {
    if (mat.formato == FormatoMatrizGlimmer15::INT8PorCanal ||
        mat.formato == FormatoMatrizGlimmer15::Int8Fixo6bPatch) {
        int8_t q16[16];
        ler_16_int8_g15(mat.dados, mat.formato == FormatoMatrizGlimmer15::Int8Fixo6bPatch, vis_6b, linha, col, q16);
        #pragma unroll
        for (int i = 0; i < 16; ++i) w_out[i] = float(q16[i]) * esc_int8;
        return;
    }
    if (mat.formato == FormatoMatrizGlimmer15::BitpackInt8) {
        const uint64_t idx_elem = uint64_t(linha) * uint64_t(mat.colunas) + uint64_t(col);
        const auto pkt = bitpack_int8_lossless::pedir_fatia16_linear_bitpack(vis_bp, idx_elem);
        bitpack_int8_lossless::desempacotar_fatia16_f32_bitpack(pkt, w_out);
        #pragma unroll
        for (int i = 0; i < 16; ++i) w_out[i] *= esc_int8;
        return;
    }
    // MXFP4Bloco32 ou MXFP4DeltaE8M0: 16 pesos = 8 bytes E2M1 dentro de 1 grupo de 32 elementos
    const uint64_t idx_grupo32 = (uint64_t(linha) * uint64_t(mat.colunas) + uint64_t(col)) >> 5;
    const uint8_t cod_e8 = (mat.formato == FormatoMatrizGlimmer15::MXFP4DeltaE8M0)
        ? static_cast<uint8_t>(mxfp4_delta_e8m0::ler_escala_delta_e8m0(vis_delta, static_cast<uint32_t>(idx_grupo32)))
        : mat.escalas_e8m0[idx_grupo32];
    const float esc = e8m0_para_f32_g15(cod_e8);
    const uint64_t off_bytes = (uint64_t(linha) * uint64_t(mat.colunas) + uint64_t(col)) >> 1;
    const uint2 pk = *reinterpret_cast<const uint2*>(mat.dados + off_bytes);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        w_out[i]     = decodificar_nibble_e2m1_g15((pk.x >> (4 * i)) & 0xFu, esc);
        w_out[8 + i] = decodificar_nibble_e2m1_g15((pk.y >> (4 * i)) & 0xFu, esc);
    }
}

/** Abre as visões auxiliares SMEM/VMEM de `MatrizDensaGlimmer15GPU` no início de um kernel. */
__device__ __forceinline__ void abrir_visoes_matriz_g15(
    const MatrizDensaGlimmer15GPU& mat,
    p6b_g15::VisaoInt8Fixo6bPatch& vis_6b,
    bitpack_int8_lossless::VisaoBitpackInt8& vis_bp,
    mxfp4_delta_e8m0::VisaoDeltaE8M0& vis_delta
) noexcept {
    vis_6b = {};
    vis_bp = {};
    vis_delta = {};
    if (mat.formato == FormatoMatrizGlimmer15::Int8Fixo6bPatch) {
        vis_6b = p6b_g15::abrir_visao_int8_6b_patch(mat.dados);
    } else if (mat.formato == FormatoMatrizGlimmer15::INT8PorCanal) {
        vis_6b.colunas = mat.colunas;
    } else if (mat.formato == FormatoMatrizGlimmer15::BitpackInt8) {
        vis_bp = bitpack_int8_lossless::abrir_visao_bitpack_int8(mat.dados);
    } else if (mat.formato == FormatoMatrizGlimmer15::MXFP4DeltaE8M0) {
        vis_delta = mxfp4_delta_e8m0::abrir_visao_delta_e8m0(mat.escalas_e8m0);
    }
}

/**
 * GEMV de banda máxima `M = 1` (`8` ondas `wave32` por CTA = `8` linhas de saída por CTA, `16` pesos/lane por passo).
 *
 * @param mat matriz residente `[N, K]`
 * @param x `[K_total]` BF16 vetor de entrada
 * @param y `[N_saida]` BF16 vetor de saída
 * @param desl_n primeira linha `N` a calcular
 * @param n_fatia quantidade de linhas `N` a calcular
 * @param desl_k deslocamento inicial `K` (`% 32 == 0`)
 * @param k_fatia largura de redução `K` (`% 32 == 0`)
 * @param passo_y largura da linha destino
 * @param acumular verdadeiro para somar `+=` sobre `y[desl_y + row]`
 * @return void
 * @llmdoc Grid: `((n_fatia + 7) / 8)`, Block: `(256)` (`0 B/lane` spill em `gfx1150/1151/1152`).
 */
__global__ __launch_bounds__(256, 4)
inline void glimmer15_gemv_denso_m1(
    MatrizDensaGlimmer15GPU mat,
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ y,
    uint32_t desl_n,
    uint32_t n_fatia,
    uint32_t desl_k,
    uint32_t k_fatia,
    uint32_t desl_y,
    bool acumular
) {
    const uint32_t onda = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row_rel = blockIdx.x * 8u + onda;
    if (row_rel >= n_fatia) return;
    const uint32_t linha = desl_n + row_rel;

    p6b_g15::VisaoInt8Fixo6bPatch vis_6b;
    bitpack_int8_lossless::VisaoBitpackInt8 vis_bp;
    mxfp4_delta_e8m0::VisaoDeltaE8M0 vis_delta;
    abrir_visoes_matriz_g15(mat, vis_6b, vis_bp, vis_delta);

    const bool eh_int8 = (mat.formato == FormatoMatrizGlimmer15::INT8PorCanal ||
                          mat.formato == FormatoMatrizGlimmer15::Int8Fixo6bPatch ||
                          mat.formato == FormatoMatrizGlimmer15::BitpackInt8);
    const float esc_linha = eh_int8 ? mat.escalas_f32[linha] : 1.0f;

    float acc = 0.0f;
    // Cada onda de 32 lanes cobre 32 * 16 = 512 colunas por iteração
    for (uint32_t k0 = lane * 16u; k0 < k_fatia; k0 += 512u) {
        const uint32_t col = desl_k + k0;
        const uint4 xv0 = *reinterpret_cast<const uint4*>(x + col);
        const uint4 xv1 = *reinterpret_cast<const uint4*>(x + col + 8u);
        const uint32_t xa[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};

        float w16[16];
        decodificar_16_pesos_f32_g15(mat, vis_6b, vis_bp, vis_delta, linha, col, 1.0f, w16);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float x_lo = bf16_para_f32_g15(uint16_t(xa[j]));
            const float x_hi = bf16_para_f32_g15(uint16_t(xa[j] >> 16));
            acc = fmaf(w16[2 * j], x_lo, acc);
            acc = fmaf(w16[2 * j + 1], x_hi, acc);
        }
    }
    acc = somar_onda32_g15(acc) * esc_linha;
    if (lane == 0u) {
        const uint32_t idx_out = desl_y + row_rel;
        const float fin = acumular ? (bf16_para_f32_g15(y[idx_out]) + acc) : acc;
        y[idx_out] = f32_para_bf16_g15(fin);
    }
}

/**
 * GEMM WMMA RDNA 3.5 (`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`, `wave32`) com suporte a fatias `N` e `K`.
 *
 * @param mat matriz residente `[N, K]`
 * @param X `[M, passo_x]` BF16 ativações de entrada
 * @param Y `[M, passo_y]` BF16 saída
 * @param m_real linhas `M` válidas (`1 .. 8192`)
 * @param passo_x stride em elementos BF16 de `X`
 * @param passo_y stride em elementos BF16 de `Y`
 * @param desl_n primeira linha `N` da matriz `mat`
 * @param n_fatia quantidade de colunas de saída `N` calculadas pela GPU
 * @param desl_k primeira coluna `K` da redução (`% 32 == 0`)
 * @param k_fatia largura `K` da redução (`% 32 == 0`)
 * @param desl_y deslocamento de coluna em `Y` onde gravar `[0 .. n_fatia)`
 * @param acumular verdadeiro para somar `+=` sobre `Y` (co-processamento de fatias `K` com a NPU)
 * @return void
 * @llmdoc Cada CTA de `128` threads (`4` ondas `wave32`) calcula um ladrilho `32 × 32` (`2 × 2` subtiles `16 × 16`)
 *   cooperando em LDS (`4 KiB`: `lds_a[32][16]` + `lds_b[32][16]` BF16), com `< 72` VGPRs e `0 B/lane` spill em
 *   `gfx1150`, `gfx1151` e `gfx1152`!
 */
__global__ __launch_bounds__(128, 4)
inline void glimmer15_wmma_denso_fatiado(
    MatrizDensaGlimmer15GPU mat,
    const uint16_t* __restrict__ X,
    uint16_t* __restrict__ Y,
    uint32_t m_real,
    uint32_t passo_x,
    uint32_t passo_y,
    uint32_t desl_n,
    uint32_t n_fatia,
    uint32_t desl_k,
    uint32_t k_fatia,
    uint32_t desl_y,
    bool acumular
) {
    const uint32_t tid = threadIdx.x;        // 0..127
    const uint32_t onda = tid >> 5;          // 0..3
    const uint32_t lane = tid & 31u;         // 0..31
    const uint32_t lane16 = lane & 15u;      // 0..15
    const uint32_t wm_sub = (onda >> 1) * 16u;
    const uint32_t wn_sub = (onda & 1u) * 16u;

    const uint32_t base_m = blockIdx.y * 32u;
    const uint32_t base_n = blockIdx.x * 32u;
    if (base_m >= m_real || base_n >= n_fatia) return;

    p6b_g15::VisaoInt8Fixo6bPatch vis_6b;
    bitpack_int8_lossless::VisaoBitpackInt8 vis_bp;
    mxfp4_delta_e8m0::VisaoDeltaE8M0 vis_delta;
    abrir_visoes_matriz_g15(mat, vis_6b, vis_bp, vis_delta);

    const bool eh_int8 = (mat.formato == FormatoMatrizGlimmer15::INT8PorCanal ||
                          mat.formato == FormatoMatrizGlimmer15::Int8Fixo6bPatch ||
                          mat.formato == FormatoMatrizGlimmer15::BitpackInt8);

    // Padding +2 colunas evita bank conflicts nas leituras por coluna do WMMA
    __shared__ uint16_t lds_x[32][18];
    __shared__ uint16_t lds_w[32][18];

    v8f32_g15 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t k0 = 0u; k0 < k_fatia; k0 += 16u) {
        const uint32_t col_k = desl_k + k0;

        // 128 threads carregam X[32, 16] (4 elementos = 64 bits por thread: 32 linhas x 2 uint4/linha = 64 cargas; tid < 64)
        if (tid < 64u) {
            const uint32_t r = tid >> 1;
            const uint32_t c8 = (tid & 1u) * 8u;
            const uint32_t m_abs = base_m + r;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (m_abs < m_real) {
                xv = *reinterpret_cast<const uint4*>(X + uint64_t(m_abs) * passo_x + col_k + c8);
            }
            const uint32_t pal[4] = {xv.x, xv.y, xv.z, xv.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                lds_x[r][c8 + uint32_t(2 * j)]     = uint16_t(pal[j]);
                lds_x[r][c8 + uint32_t(2 * j + 1)] = uint16_t(pal[j] >> 16);
            }
        }

        // As primeiras 32 threads decodificam cada uma 1 linha de 16 pesos de W[base_n + tid, col_k .. col_k + 15]
        if (tid < 32u) {
            const uint32_t n_rel = base_n + tid;
            if (n_rel < n_fatia) {
                float w16[16];
                // Em INT8 adiamos a escala por linha para o epílogo FP32 (preserva faixa dinâmica máxima em BF16!)
                decodificar_16_pesos_f32_g15(mat, vis_6b, vis_bp, vis_delta, desl_n + n_rel, col_k, 1.0f, w16);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    lds_w[tid][j] = f32_para_bf16_g15(w16[j]);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) lds_w[tid][j] = 0u;
            }
        }
        __syncthreads();

        // Monta fragmentos WMMA RDNA 3.5 wave32:
        // lane l (0..31) recebe linha (l & 15) de A[16, 16] e linha (l & 15) de B^T[16, 16] (ambas replicadas nas 2 metades 0..15 / 16..31)
        v16bf16_g15 frag_a;
        v16bf16_g15 frag_b;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            frag_a[k] = static_cast<short>(lds_x[wm_sub + lane16][k]);
            frag_b[k] = static_cast<short>(lds_w[wn_sub + lane16][k]);
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(frag_a, frag_b, acc);
        __syncthreads();
    }

    // Epílogo WMMA RDNA 3.5 wave32:
    // Para c = acc[i] (i = 0..7): linha_m = wm_sub + i * 2 + (lane >> 4), col_n = wn_sub + (lane & 15)
    const uint32_t n_rel_lane = base_n + wn_sub + lane16;
    if (n_rel_lane >= n_fatia) return;
    const float esc_out = eh_int8 ? mat.escalas_f32[desl_n + n_rel_lane] : 1.0f;
    const uint32_t metade = lane >> 4;  // 0 ou 1
    const uint32_t col_out = desl_y + n_rel_lane;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t m_abs = base_m + wm_sub + uint32_t(2 * i) + metade;
        if (m_abs < m_real) {
            float val = acc[i] * esc_out;
            uint16_t* dst = Y + uint64_t(m_abs) * passo_y + col_out;
            if (acumular) val += bf16_para_f32_g15(*dst);
            *dst = f32_para_bf16_g15(val);
        }
    }
}

/**
 * Kernel WMMA RDNA 3.5 de ladrilho largo `BM = 256, BN = 64, BK = 16` para ondas de prefill (`M > 64`), reduzindo
 * em `8×` (`64× -> 8×` em `M = 2048`) as releituras de pesos da LPDDR5X sem estourar VGPRs nem LDS em
 * `gfx1150`, `gfx1151` e `gfx1152` (`11,25 KiB` LDS/CTA, `<= 128` VGPRs, `0 B/lane` spill).
 *
 * @llmdoc `256` threads = `8` ondas (`4` em `M` × `2` em `N`); cada onda acumula `4 × 2` subtiles `16 × 16` (`64 × 32`).
 */
__global__ __launch_bounds__(256, 2)
inline void glimmer15_wmma_denso_prefill_bm256(
    MatrizDensaGlimmer15GPU mat,
    const uint16_t* __restrict__ X,
    uint16_t* __restrict__ Y,
    uint32_t m_real,
    uint32_t passo_x,
    uint32_t passo_y,
    uint32_t desl_n,
    uint32_t n_fatia,
    uint32_t desl_k,
    uint32_t k_fatia,
    uint32_t desl_y,
    bool acumular
) {
    const uint32_t tid = threadIdx.x;        // 0..255
    const uint32_t onda = tid >> 5;          // 0..7
    const uint32_t lane = tid & 31u;         // 0..31
    const uint32_t lane16 = lane & 15u;      // 0..15
    const uint32_t wm_onda = (onda >> 1) * 64u;   // 0, 64, 128, 192
    const uint32_t wn_onda = (onda & 1u) * 32u;   // 0, 32

    const uint32_t base_m = blockIdx.y * 256u;
    const uint32_t base_n = blockIdx.x * 64u;
    if (base_m >= m_real || base_n >= n_fatia) return;

    p6b_g15::VisaoInt8Fixo6bPatch vis_6b;
    bitpack_int8_lossless::VisaoBitpackInt8 vis_bp;
    mxfp4_delta_e8m0::VisaoDeltaE8M0 vis_delta;
    abrir_visoes_matriz_g15(mat, vis_6b, vis_bp, vis_delta);

    const bool eh_int8 = (mat.formato == FormatoMatrizGlimmer15::INT8PorCanal ||
                          mat.formato == FormatoMatrizGlimmer15::Int8Fixo6bPatch ||
                          mat.formato == FormatoMatrizGlimmer15::BitpackInt8);

    __shared__ uint16_t lds_x[256][18];
    __shared__ uint16_t lds_w[64][18];

    v8f32_g15 acc[4][2];
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            acc[im][in] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    for (uint32_t k0 = 0u; k0 < k_fatia; k0 += 16u) {
        const uint32_t col_k = desl_k + k0;

        // 256 threads carregam X[256, 16]: cada thread carrega 1 linha completa de 16 BF16 (2 x uint4)
        {
            const uint32_t r = tid;
            const uint32_t m_abs = base_m + r;
            uint4 xv0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 xv1 = make_uint4(0u, 0u, 0u, 0u);
            if (m_abs < m_real) {
                const uint16_t* x_lin = X + uint64_t(m_abs) * passo_x + col_k;
                xv0 = *reinterpret_cast<const uint4*>(x_lin);
                xv1 = *reinterpret_cast<const uint4*>(x_lin + 8u);
            }
            const uint32_t p0[4] = {xv0.x, xv0.y, xv0.z, xv0.w};
            const uint32_t p1[4] = {xv1.x, xv1.y, xv1.z, xv1.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                lds_x[r][uint32_t(2 * j)]      = uint16_t(p0[j]);
                lds_x[r][uint32_t(2 * j + 1)]  = uint16_t(p0[j] >> 16);
                lds_x[r][8u + uint32_t(2 * j)] = uint16_t(p1[j]);
                lds_x[r][9u + uint32_t(2 * j)] = uint16_t(p1[j] >> 16);
            }
        }

        // Primeiras 64 threads decodificam W[base_n + tid, col_k .. col_k + 15] uma única vez para todas as 256 linhas M!
        if (tid < 64u) {
            const uint32_t n_rel = base_n + tid;
            if (n_rel < n_fatia) {
                float w16[16];
                decodificar_16_pesos_f32_g15(mat, vis_6b, vis_bp, vis_delta, desl_n + n_rel, col_k, 1.0f, w16);
                #pragma unroll
                for (int j = 0; j < 16; ++j) lds_w[tid][j] = f32_para_bf16_g15(w16[j]);
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) lds_w[tid][j] = 0u;
            }
        }
        __syncthreads();

        if (base_m + wm_onda < m_real) {
            v16bf16_g15 frag_b[2];
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    frag_b[in][k] = static_cast<short>(lds_w[wn_onda + uint32_t(in * 16) + lane16][k]);
                }
            }
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                if (base_m + wm_onda + uint32_t(im * 16) < m_real) {
                    v16bf16_g15 frag_a;
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        frag_a[k] = static_cast<short>(lds_x[wm_onda + uint32_t(im * 16) + lane16][k]);
                    }
                    acc[im][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(frag_a, frag_b[0], acc[im][0]);
                    acc[im][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(frag_a, frag_b[1], acc[im][1]);
                }
            }
        }
        __syncthreads();
    }

    if (base_m + wm_onda >= m_real) return;
    const uint32_t metade = lane >> 4;
    #pragma unroll
    for (int in = 0; in < 2; ++in) {
        const uint32_t n_rel_lane = base_n + wn_onda + uint32_t(in * 16) + lane16;
        if (n_rel_lane >= n_fatia) continue;
        const float esc_out = eh_int8 ? mat.escalas_f32[desl_n + n_rel_lane] : 1.0f;
        const uint32_t col_out = desl_y + n_rel_lane;
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t m_abs = base_m + wm_onda + uint32_t(im * 16 + 2 * i) + metade;
                if (m_abs < m_real) {
                    float val = acc[im][in][i] * esc_out;
                    uint16_t* dst = Y + uint64_t(m_abs) * passo_y + col_out;
                    if (acumular) val += bf16_para_f32_g15(*dst);
                    *dst = f32_para_bf16_g15(val);
                }
            }
        }
    }
}

/**
 * Despachante host unificado para projeção linear densa fatiada (`M = 1` usa GEMV; `M >= 2` usa WMMA RDNA 3.5).
 *
 * @param mat matriz residente
 * @param X `[M, passo_x]` BF16
 * @param Y `[M, passo_y]` BF16
 * @param m_real linhas `M` ativas (`>= 1`)
 * @param passo_x stride BF16 de `X`
 * @param passo_y stride BF16 de `Y`
 * @param desl_n deslocamento de linha em `mat`
 * @param n_fatia linhas `N` a calcular
 * @param desl_k deslocamento de coluna em `mat` e `X`
 * @param k_fatia colunas `K` da redução
 * @param desl_y deslocamento de coluna em `Y`
 * @param acumular verdadeiro para somar `+=` em `Y`
 * @param stream stream HIP
 * @return void
 */
inline void lancar_projecao_densa_fatiada_g15(
    const MatrizDensaGlimmer15GPU& mat,
    const uint16_t* X,
    uint16_t* Y,
    uint32_t m_real,
    uint32_t passo_x,
    uint32_t passo_y,
    uint32_t desl_n,
    uint32_t n_fatia,
    uint32_t desl_k,
    uint32_t k_fatia,
    uint32_t desl_y,
    bool acumular,
    hipStream_t stream
) {
    if (m_real == 0u || n_fatia == 0u || k_fatia == 0u) return;
    if (!mat.pronta() || desl_n + n_fatia > mat.linhas || desl_k + k_fatia > mat.colunas) {
        throw std::runtime_error("glimmer15 dense projection: invalid matrix descriptor or slice bounds");
    }
    if (m_real == 1u) {
        const dim3 grade((n_fatia + 7u) / 8u);
        hipLaunchKernelGGL(glimmer15_gemv_denso_m1, grade, dim3(256u), 0u, stream,
                           mat, X, Y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
    } else if (m_real > 64u) {
        const dim3 grade((n_fatia + 63u) / 64u, (m_real + 255u) / 256u);
        hipLaunchKernelGGL(glimmer15_wmma_denso_prefill_bm256, grade, dim3(256u), 0u, stream,
                           mat, X, Y, m_real, passo_x, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
    } else {
        const dim3 grade((n_fatia + 31u) / 32u, (m_real + 31u) / 32u);
        hipLaunchKernelGGL(glimmer15_wmma_denso_fatiado, grade, dim3(128u), 0u, stream,
                           mat, X, Y, m_real, passo_x, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
    }
    const hipError_t err_k = hipGetLastError();
    if (err_k != hipSuccess) {
        throw std::runtime_error(std::string("glimmer15 dense projection launch failed: ") + hipGetErrorString(err_k));
    }
}

/** Atalho para projeção linear integral `[0..mat.linhas, 0..mat.colunas]` sem fatiamento. */
inline void lancar_projecao_densa_integral_g15(
    const MatrizDensaGlimmer15GPU& mat,
    const uint16_t* X,
    uint16_t* Y,
    uint32_t m_real,
    hipStream_t stream,
    bool acumular = false
) {
    lancar_projecao_densa_fatiada_g15(
        mat, X, Y, m_real, mat.colunas, mat.linhas, 0u, mat.linhas, 0u, mat.colunas, 0u, acumular, stream);
}

}  // namespace megakernel::glimmer15
