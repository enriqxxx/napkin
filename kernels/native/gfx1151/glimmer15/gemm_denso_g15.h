/**
 * Kernels GEMV (`M = 1`) e GEMM WMMA RDNA 3.5 (`M = 2..16` verify/DFlash2, `M = 17..64` lote médio e `M > 64` prefill
 * fatiado NPU+GPU) para todas as projeções lineares densas do Muse Glimmer 1.5 (`30B`), reutilizando 100% das
 * primitivas lossless do NAPKIN.
 *
 * Responsabilidades:
 * - definir `FormatoMatrizGlimmer15` e `MatrizDensaGlimmer15GPU` (`std::is_trivially_copyable`, C-POD compartilhado
 *   entre residente, ABI, NPU E3 e GPU);
 * - decodificar sem perda (`0 ULP` / `δ = 0`) tanto em `FP32` (`decodificar_16_pesos_f32_g15`,
 *   `decodificar_32_pesos_f32_g15`) quanto diretamente para `uint4` `BF16` via `v_perm_b32`
 *   (`decodificar_grupo_mxfp4_bf16_g15`, `decodificar_16_int8_bf16_g15`, `decodificar_32_pesos_bf16_g15`) os formatos
 *   residentes do NAPKIN:
 *   1) `INT8PorCanal`: `int8_t[N, K] + float escala[N]`;
 *   2) `Int8Fixo6bPatch`: `int8_6b_patch_g15.h` (`48 B / 64` pesos + patch `1 B`, `0 ULP` modo Normal);
 *   3) `BitpackInt8`: `bitpack_int8_lossless.h` (`5..8 bits` sub-bloco 32, `0 ULP`);
 *   4) `MXFP4Bloco32` / `MXFP4DeltaE8M0`: `uint8_t[N, K/2]` E2M1 + escalas `Delta-E8M0` SMEM lossless
 *      (`mxfp4_delta_e8m0::ler_escala_onda32_visao_delta_e8m0` / `ler_escala_delta_e8m0`) ou `uint8_t[N, K/32]` bruto;
 *   5) `FractionalQ4G256`: QAT INT4 oficial Meta (`gs = 256`, layout `N16×K32Split16` + `half2(scale, offset)`), com
 *      fusão `RMSNorm + Quantização QAT INT8 + sum_x` (`glimmer15_rmsnorm_quantizar_qat_int8`), kernels dedicados
 *      `INT4w × INT8a` (`__builtin_amdgcn_sudot4` wave-shuffle sem barreiras em `M = 1` e
 *      `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` pipelined em `M = 2..16` e `M > 16`) e modo `W4A16 BF16` para o
 *      drafter `DFlash2 INT4-assistant`;
 *   6) `BF16Denso`: `uint16_t[N, K]` BF16 sem perda (`0 ULP`) para projeções não-quantizadas do drafter `DFlash2`;
 * - prover `glimmer15_gemv_denso_m1` (`8` ondas/CTA, `32` colunas/lane por passo = `1.024` colunas/onda com leitura
 *   escalar uniforme `SMEM`/`K$` de `Delta-E8M0` em linhas pares e ímpares) para `M = 1`;
 * - prover `glimmer15_wmma_denso_m16_bn64_bk128` (`BM = 16, BN = 64, BK = 128`, `256` threads = `8` ondas `100%` ativas
 *   em `Split-K2` intra-CTA, `64 B` coalescidos por linha em `W` e software pipelining) para `2 <= M <= 16`
 *   (`verify T = 16` e `DFlash2 T = 16`);
 * - prover `glimmer15_wmma_denso_fatiado` (`BM = 32, BN = 64, BK = 64`, `4` ondas, software pipelining e `v_perm_b32`)
 *   para `17 <= M <= 64` e `glimmer15_wmma_denso_prefill_k64` (`MT = 128, NT = 128|256, KT = 64`, `64` WMMAs por onda
 *   por barreira com software pipelining) para `M > 64`, despachados via `hipExtLaunchKernel` com suporte a
 *   `hipExtAnyOrderLaunch` (`ao_lado = true`) em co-processamento NPU XDNA 2 + GPU.
 *
 * @package megakernel.native.gfx1151.glimmer15
 * @llmdoc Todos os kernels compilam com `0 B/lane` de Scratch e `0` VGPR/SGPR spill nas três arquiteturas RDNA 3.5
 *   (`gfx1150`, `gfx1151` e `gfx1152`).
 */
#pragma once

#include <hip/hip_ext.h>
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
    INT8PorCanal = 1,     ///< `int8_t[N, K] + float escala[N]`
    Int8Fixo6bPatch = 2,  ///< `CabecalhoBancoInt8Fixo6bPatch` (`48 B / 64` pesos + patch `1 B`, `0 ULP`)
    BitpackInt8 = 3,      ///< `CabecalhoBancoBitpackInt8` (`5..8 bits` / 32 pesos, `0 ULP`)
    MXFP4Bloco32 = 4,     ///< `uint8_t[N, K/2]` E2M1 + `uint8_t[N, K/32]` E8M0 bruto
    MXFP4DeltaE8M0 = 5,   ///< `uint8_t[N, K/2]` E2M1 + banco `CabecalhoBancoDeltaE8M0` SMEM lossless (`δ = 0`)
    FractionalQ4G256 = 6, ///< QAT INT4 oficial Meta (`gs = 256`): `dados` em layout `N16×K32Split16` (`N*K/2` B) + `escalas_so_f16x2` (`[N, K/256]` `half2(scale, offset)`)
    BF16Denso = 7,        ///< `uint16_t[N, K]` BF16 exato (`0 ULP`, projeções não-quantizadas do drafter DFlash2)
};

/** Flag em `MatrizDensaGlimmer15GPU::reservado_pad[0]` para matrizes `FractionalQ4G256` em regime `W4A16 BF16`. */
inline constexpr uint8_t FLAG_MATRIZ_G15_W4A16_BF16 = 1u; ///< Em `reservado_pad[0]`: usa ativação BF16 W4A16 (drafter DFlash2 INT4-assistant); `0u` = receita QAT INT4w×INT8a dinâmico por token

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
    uint8_t* dados = nullptr;         ///< bytes dos pesos (INT8, Int8-6b-Patch, Bitpack-INT8, MXFP4, N16×K32Split16 ou BF16)
    float* escalas_f32 = nullptr;     ///< `float[N]` para formatos INT8
    uint8_t* escalas_e8m0 = nullptr;  ///< `uint8_t[N, K/32]` ou banco `Delta-E8M0` para formatos MXFP4
    uint32_t* escalas_so_f16x2 = nullptr; ///< `uint32_t[N, K/256]` (`bits & 0xFFFF` = FP16 `weight_scale`, `bits >> 16` = FP16 `weight_offset`) para `FractionalQ4G256`

    /**
     * Valida se o descritor possui dimensões não nulas e todos os ponteiros exigidos pelo formato declarado.
     *
     * @return bool verdadeiro se os ponteiros obrigatórios do formato declarado estiverem presentes
     * @throws Não lança (`noexcept`).
     * @llmdoc Utilizado tanto no host (validação de lançamento) quanto no device.
     */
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
            case FormatoMatrizGlimmer15::FractionalQ4G256:
                return escalas_so_f16x2 != nullptr && (linhas % 16u) == 0u && (colunas % 256u) == 0u;
            case FormatoMatrizGlimmer15::BF16Denso:
                return (colunas % 16u) == 0u;
            default:
                return false;
        }
    }
};
static_assert(std::is_trivially_copyable_v<MatrizDensaGlimmer15GPU>,
              "MatrizDensaGlimmer15GPU must remain trivially copyable for C-POD ABI");

/** Tipos vetoriais nativos dos intrínsecos WMMA `bf16_w32` e `iu8_w32` e de cargas `b128` em RDNA 3.5. */
using v16bf16_g15 = short __attribute__((ext_vector_type(16)));
using v8f32_g15 = float __attribute__((ext_vector_type(8)));
using v4u32_g15 = uint32_t __attribute__((ext_vector_type(4)));
using v4i32_g15 = int __attribute__((ext_vector_type(4)));
using v8i32_g15 = int __attribute__((ext_vector_type(8)));

/**
 * Extrai `(weight_scale, weight_offset)` em `FP32` a partir de uma palavra `uint32_t` `half2(scale, offset)` de `FractionalQ4G256`.
 *
 * @param so_bits `uint32_t` com `bits & 0xFFFF` = `FP16 weight_scale` e `bits >> 16` = `FP16 weight_offset`
 * @param scale_out recebe `weight_scale` convertido para `FP32` exato
 * @param offset_out recebe `weight_offset` convertido para `FP32` exato
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Portável entre host C++20 e device HIP (`__HIP_DEVICE_COMPILE__`).
 */
__host__ __device__ __forceinline__ void extrair_scale_offset_fq4_g15(
    uint32_t so_bits,
    float& scale_out,
    float& offset_out
) noexcept {
    scale_out = fp16_para_f32_g15(static_cast<uint16_t>(so_bits & 0xFFFFu));
    offset_out = fp16_para_f32_g15(static_cast<uint16_t>(so_bits >> 16));
}

/**
 * Decodifica `32` pesos consecutivos `(linha, col32)` (`col32 % 32 == 0`) de uma matriz `FractionalQ4G256` (`N16×K32Split16`)
 * em `float[32]` segundo a fórmula QAT exata `(float(q) + offset) * scale`.
 *
 * @param mat descritor da matriz em `FormatoMatrizGlimmer15::FractionalQ4G256`
 * @param linha índice da linha (`0 .. mat.linhas - 1`)
 * @param col32 coluna inicial múltipla exata de `32` (`0 .. mat.colunas - 32`)
 * @param w_out recebe os `32` pesos reais treinados em `FP32`
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Portável entre host e device; respeita o empacotamento `N16×K32Split16` (`nibble` baixo = `col32 + 0..15`,
 *   `nibble` alto = `col32 + 16..31`).
 */
__host__ __device__ __forceinline__ void decodificar_32_pesos_fq4_f32_g15(
    const MatrizDensaGlimmer15GPU& mat,
    uint32_t linha,
    uint32_t col32,
    float (&w_out)[32]
) noexcept {
    const uint32_t bn16 = linha >> 4;
    const uint32_t l16 = linha & 15u;
    const uint32_t bk32 = col32 >> 5;
    const uint4 pk = reinterpret_cast<const uint4*>(mat.dados)[
        (size_t(bn16) * size_t(mat.colunas >> 5) + size_t(bk32)) * 16u + size_t(l16)];
    float sc = 0.0f;
    float off = 0.0f;
    extrair_scale_offset_fq4_g15(
        mat.escalas_so_f16x2[size_t(linha) * size_t(mat.colunas >> 8) + size_t(col32 >> 8)], sc, off);
    const uint32_t ws[4] = {pk.x, pk.y, pk.z, pk.w};
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t dw = ws[w];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t byte_v = (dw >> (8 * b)) & 0xFFu;
            w_out[w * 4 + b]      = (static_cast<float>(byte_v & 0x0Fu) + off) * sc;
            w_out[16 + w * 4 + b] = (static_cast<float>(byte_v >> 4) + off) * sc;
        }
    }
}

/**
 * Desempacota um `uint4` (`16 B`) em layout `N16×K32Split16` em dois operandos `v4i32_g15` (`uint8[16]` códigos `0..15`)
 * prontos para `__builtin_amdgcn_sudot4` e `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`.
 *
 * @param pk pacote de `16` bytes (`32` códigos `uint4` de uma linha `l16` em um bloco `bk32`)
 * @param lo recebe os `16` códigos `0..15` das colunas `col32 + 0..15`
 * @param hi recebe os `16` códigos `0..15` das colunas `col32 + 16..31`
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Apenas `8` instruções bitwise (`AND` + `LSHR` + `AND`) sem permutação de bytes.
 */
__device__ __forceinline__ void desempacotar_fq4_u4_em_2x_v4i32_g15(
    const uint4& pk,
    v4i32_g15& lo,
    v4i32_g15& hi
) noexcept {
    constexpr uint32_t M = 0x0F0F0F0Fu;
    lo = {int(pk.x & M), int(pk.y & M), int(pk.z & M), int(pk.w & M)};
    hi = {int((pk.x >> 4) & M), int((pk.y >> 4) & M), int((pk.z >> 4) & M), int((pk.w >> 4) & M)};
}

/**
 * Converte código E2M1 de 4 bits (`0..15`) em valor `FP32` escalado por `esc` puramente em registradores (`0` LUT).
 *
 * @param nib código `E2M1` de 4 bits (`bit 3` sinal, `bits 2..0` magnitude)
 * @param esc fator de escala `FP32` do bloco de 32 elementos
 * @return float peso decodificado em `FP32`
 * @throws Não lança (`noexcept`).
 * @llmdoc Reconstrução algébrica sem tabela em LDS nem desvios divergentes.
 */
__device__ __forceinline__ float decodificar_nibble_e2m1_g15(uint32_t nib, float esc) noexcept {
    const uint32_t mag = nib & 7u;
    const uint32_t adj = mag - uint32_t(mag == 1u);
    const uint32_t bits_mag = (mag == 0u) ? 0u : (0x3F000000u + (adj << 22));
    const float m = __uint_as_float(bits_mag) * esc;
    return (nib & 8u) ? -m : m;
}

/**
 * Converte código `UE8M0` (`0..254`) em escala `FP32` `2^(e - 127)`.
 *
 * @param e8m0 expoente sem sinal `UE8M0`
 * @return float potência de dois `2^(e8m0 - 127)` em `FP32` (`e8m0 == 0` retorna subnormal `2^-127`)
 * @throws Não lança (`noexcept`).
 * @llmdoc Preserva representação subnormal exata quando `e8m0 == 0`.
 */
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
 * @param esc_int8 escala `mat.escalas_f32[linha]` (`1.0f` em MXFP4)
 * @param w_out recebe os 16 pesos em `FP32`
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Usado em caudas de `16` colunas do GEMV `M = 1`.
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
    if (mat.formato == FormatoMatrizGlimmer15::FractionalQ4G256) {
        const uint32_t bn16 = linha >> 4;
        const uint32_t l16 = linha & 15u;
        const uint32_t bk32 = col >> 5;
        const uint32_t shift_nib = (col & 16u) ? 4u : 0u;
        const uint4 pk = reinterpret_cast<const uint4*>(mat.dados)[
            (size_t(bn16) * size_t(mat.colunas >> 5) + size_t(bk32)) * 16u + size_t(l16)];
        float sc = 0.0f;
        float off = 0.0f;
        extrair_scale_offset_fq4_g15(
            mat.escalas_so_f16x2[size_t(linha) * size_t(mat.colunas >> 8) + size_t(col >> 8)], sc, off);
        const uint32_t ws[4] = {pk.x, pk.y, pk.z, pk.w};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t dw = ws[w];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t q = (dw >> (uint32_t(8 * b) + shift_nib)) & 0x0Fu;
                w_out[w * 4 + b] = (static_cast<float>(q) + off) * sc;
            }
        }
        return;
    }
    if (mat.formato == FormatoMatrizGlimmer15::BF16Denso) {
        const uint16_t* ptr = reinterpret_cast<const uint16_t*>(mat.dados) +
                              uint64_t(linha) * uint64_t(mat.colunas) + uint64_t(col);
        const uint4 v0 = *reinterpret_cast<const uint4*>(ptr);
        const uint4 v1 = *reinterpret_cast<const uint4*>(ptr + 8u);
        const uint32_t ws[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            w_out[2 * i]     = bf16_para_f32_g15(static_cast<uint16_t>(ws[i]));
            w_out[2 * i + 1] = bf16_para_f32_g15(static_cast<uint16_t>(ws[i] >> 16));
        }
        return;
    }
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

/**
 * Abre as visões auxiliares SMEM/VMEM de `MatrizDensaGlimmer15GPU` no início de um kernel.
 *
 * @param mat descritor da matriz residente na GPU
 * @param vis_6b saída: visão `Int8-6b-Patch` (ou `vis_6b.colunas` preenchido em `INT8PorCanal`)
 * @param vis_bp saída: visão `Bitpack-INT8`
 * @param vis_delta saída: visão `Delta-E8M0` em `SMEM`
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Inicializa apenas a visão correspondente a `mat.formato`, zerando as demais.
 */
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
 * Decodifica `32` nibbles `E2M1` empacotados em `1` `uint4` (`16 B`) para `float[32]` aplicando a escala única `esc`.
 *
 * @param pk pacote alinhado de `16` bytes contendo `32` códigos `E2M1` consecutivos
 * @param esc escala `FP32` única do grupo `MXFP4` de `32` elementos
 * @param w_out recebe os `32` pesos decodificados em `FP32`
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Pura aritmética em registradores (`0` LUT, `0` LDS), preservando a ordem little-endian de nibbles de `uint2`.
 */
__device__ __forceinline__ void decodificar_32_nibbles_e2m1_g15(
    const uint4& pk,
    float esc,
    float (&w_out)[32]
) noexcept {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        w_out[i]      = decodificar_nibble_e2m1_g15((pk.x >> (4 * i)) & 0xFu, esc);
        w_out[8 + i]  = decodificar_nibble_e2m1_g15((pk.y >> (4 * i)) & 0xFu, esc);
        w_out[16 + i] = decodificar_nibble_e2m1_g15((pk.z >> (4 * i)) & 0xFu, esc);
        w_out[24 + i] = decodificar_nibble_e2m1_g15((pk.w >> (4 * i)) & 0xFu, esc);
    }
}

/**
 * Decodifica `32` pesos consecutivos `(linha, col)` (`col % 32 == 0`) de qualquer formato residente em `float[32]`.
 *
 * @param mat descritor da matriz residente (`mat.colunas % 32 == 0`)
 * @param vis_6b visão pré-aberta quando `Int8Fixo6bPatch`
 * @param vis_bp visão pré-aberta quando `BitpackInt8`
 * @param vis_delta visão pré-aberta SMEM quando `MXFP4DeltaE8M0`
 * @param linha índice `0 .. mat.linhas - 1`
 * @param col coluna inicial múltipla exata de 32 (`0 .. mat.colunas - 32`)
 * @param esc_int8 escala `mat.escalas_f32[linha]` para formatos INT8 (`1.0f` em MXFP4 ou quando adiada ao epílogo)
 * @param w_out recebe os `32` pesos em `FP32` (`δ = 0`)
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Em `MXFP4Bloco32` e `MXFP4DeltaE8M0`, consulta a escala `E8M0` uma única vez por grupo de 32 pesos e emite
 *   uma única carga vetorial alinhada de `128 bits` (`uint4`), cortando pela metade as leituras `Delta-E8M0`.
 */
__device__ __forceinline__ void decodificar_32_pesos_f32_g15(
    const MatrizDensaGlimmer15GPU& mat,
    const p6b_g15::VisaoInt8Fixo6bPatch& vis_6b,
    const bitpack_int8_lossless::VisaoBitpackInt8& vis_bp,
    const mxfp4_delta_e8m0::VisaoDeltaE8M0& vis_delta,
    uint32_t linha,
    uint32_t col,
    float esc_int8,
    float (&w_out)[32]
) noexcept {
    if (mat.formato == FormatoMatrizGlimmer15::FractionalQ4G256) {
        decodificar_32_pesos_fq4_f32_g15(mat, linha, col, w_out);
        return;
    }
    if (mat.formato == FormatoMatrizGlimmer15::BF16Denso) {
        const uint16_t* ptr = reinterpret_cast<const uint16_t*>(mat.dados) +
                              uint64_t(linha) * uint64_t(mat.colunas) + uint64_t(col);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint4 v0 = *reinterpret_cast<const uint4*>(ptr + h * 16);
            const uint4 v1 = *reinterpret_cast<const uint4*>(ptr + h * 16 + 8);
            const uint32_t ws[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                w_out[h * 16 + 2 * i]     = bf16_para_f32_g15(static_cast<uint16_t>(ws[i]));
                w_out[h * 16 + 2 * i + 1] = bf16_para_f32_g15(static_cast<uint16_t>(ws[i] >> 16));
            }
        }
        return;
    }
    if (mat.formato == FormatoMatrizGlimmer15::INT8PorCanal ||
        mat.formato == FormatoMatrizGlimmer15::Int8Fixo6bPatch) {
        const bool eh_6b = (mat.formato == FormatoMatrizGlimmer15::Int8Fixo6bPatch);
        int8_t q16[16];
        ler_16_int8_g15(mat.dados, eh_6b, vis_6b, linha, col, q16);
        #pragma unroll
        for (int i = 0; i < 16; ++i) w_out[i] = float(q16[i]) * esc_int8;
        ler_16_int8_g15(mat.dados, eh_6b, vis_6b, linha, col + 16u, q16);
        #pragma unroll
        for (int i = 0; i < 16; ++i) w_out[16 + i] = float(q16[i]) * esc_int8;
        return;
    }
    if (mat.formato == FormatoMatrizGlimmer15::BitpackInt8) {
        const uint64_t idx_elem = uint64_t(linha) * uint64_t(mat.colunas) + uint64_t(col);
        float w16[16];
        const auto pkt0 = bitpack_int8_lossless::pedir_fatia16_linear_bitpack<false>(vis_bp, idx_elem);
        bitpack_int8_lossless::desempacotar_fatia16_f32_bitpack(pkt0, w16);
        #pragma unroll
        for (int i = 0; i < 16; ++i) w_out[i] = w16[i] * esc_int8;
        const auto pkt1 = bitpack_int8_lossless::pedir_fatia16_linear_bitpack<false>(vis_bp, idx_elem + 16ull);
        bitpack_int8_lossless::desempacotar_fatia16_f32_bitpack(pkt1, w16);
        #pragma unroll
        for (int i = 0; i < 16; ++i) w_out[16 + i] = w16[i] * esc_int8;
        return;
    }
    const uint64_t idx_linear = uint64_t(linha) * uint64_t(mat.colunas) + uint64_t(col);
    const uint64_t idx_grupo32 = idx_linear >> 5;
    const uint8_t cod_e8 = (mat.formato == FormatoMatrizGlimmer15::MXFP4DeltaE8M0)
        ? static_cast<uint8_t>(mxfp4_delta_e8m0::ler_escala_delta_e8m0(vis_delta, static_cast<uint32_t>(idx_grupo32)))
        : mat.escalas_e8m0[idx_grupo32];
    const float esc = e8m0_para_f32_g15(cod_e8);
    const uint64_t desl_bytes = idx_linear >> 1;
    const uint4 pk = *reinterpret_cast<const uint4*>(mat.dados + desl_bytes);
    decodificar_32_nibbles_e2m1_g15(pk, esc, w_out);
}

/**
 * Decodifica via SMEM (`K$`) `32` escalas `Delta-E8M0` consecutivas desalinhadas por `+16`
 * (`idx_grupo = (w32_0_uniforme << 5) + 16 + lane`) para uma `wave32` com todas as 32 lanes ativas.
 *
 * @param vis_delta visão constante (`SMEM`) do banco `Delta-E8M0`
 * @param w32_0_uniforme índice uniforme `idx_grupo_base >> 5` na `wave32` (quando `(idx_grupo_base & 31) == 16`)
 * @param lane índice da lane na `wave32` (`0..31`)
 * @return uint32_t código `E8M0` exato (`δ = 0`) da lane
 * @throws Não lança (`noexcept`).
 * @llmdoc Cobre o caso exato das linhas ímpares quando `mat.colunas % 1024 == 512` (`K = 6656` ou `K = 19968`),
 *   combinando as duas metades `w32_0[16..31]` e `(w32_0 + 1)[0..15]` em SGPRs com um único `s_cbranch_scc0` frio.
 */
__device__ __forceinline__ uint32_t ler_escala_onda32_desl16_g15(
    const mxfp4_delta_e8m0::VisaoDeltaE8M0& vis_delta,
    uint32_t w32_0_uniforme,
    uint32_t lane
) noexcept {
    const uint32_t w32_0 = __builtin_amdgcn_readfirstlane(w32_0_uniforme);
    const uint32_t w32_1 = w32_0 + 1u;
    const uint32_t sb0 = w32_0 >> 3;
    const uint32_t sb1 = w32_1 >> 3;
    const uint32_t w_sb0 = w32_0 & 7u;
    const uint32_t w_sb1 = w32_1 & 7u;

    const auto cab_u32 = __builtin_bit_cast(mxfp4_delta_e8m0::PtrConstU32DeltaE8M0, vis_delta.cabecalhos);
    const uint32_t hi0 = cab_u32[(sb0 << 1) | 1u];
    const uint32_t hi1 = (sb1 == sb0) ? hi0 : cab_u32[(sb1 << 1) | 1u];
    const uint32_t b0_0 = vis_delta.planos_b0[w32_0];
    const uint32_t b0_1 = vis_delta.planos_b0[w32_1];

    const uint32_t base_a = (w_sb0 < 4u) ? (hi0 & 0xFFu) : ((hi0 >> 8) & 0xFFu);
    const uint32_t base_b = (w_sb1 < 4u) ? (hi1 & 0xFFu) : ((hi1 >> 8) & 0xFFu);
    const uint32_t b0_comb = (b0_0 >> 16) | (b0_1 << 16);
    const uint32_t base = (lane < 16u) ? base_a : base_b;
    uint32_t val = base + ((b0_comb >> lane) & 1u);

    const uint32_t g16_a = (w_sb0 << 1) | 1u;
    const uint32_t g16_b = (w_sb1 << 1);
    const uint32_t exc_ab = ((hi0 >> (16u + g16_a)) & 1u) | ((hi1 >> (16u + g16_b)) & 1u);
    if (__builtin_expect(exc_ab != 0u, 0)) {
        val = mxfp4_delta_e8m0::ler_escala_delta_e8m0(vis_delta, (w32_0 << 5) + 16u + lane);
    }
    return val;
}

/**
 * Acumula em `FP32` o produto escalar entre `16` pesos `w16` e `16` ativações `BF16` (`2 × uint4`) a partir de `x_col`.
 *
 * @param x_col ponteiro alinhado a `16 B` para `16` elementos `BF16` consecutivos
 * @param w16 `16` pesos já decodificados em `FP32`
 * @param acc acumulador `FP32` parcial da lane
 * @return float novo acumulador `FP32`
 * @throws Não lança (`noexcept`).
 * @llmdoc Usado apenas em eventual cauda `k_fatia % 32 == 16`.
 */
__device__ __forceinline__ float acumular_16_pesos_x_bf16_g15(
    const uint16_t* __restrict__ x_col,
    const float (&w16)[16],
    float acc
) noexcept {
    const uint4 xv0 = *reinterpret_cast<const uint4*>(x_col);
    const uint4 xv1 = *reinterpret_cast<const uint4*>(x_col + 8u);
    const uint32_t xa[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float x_lo = bf16_para_f32_g15(uint16_t(xa[j]));
        const float x_hi = bf16_para_f32_g15(uint16_t(xa[j] >> 16));
        acc = fmaf(w16[2 * j], x_lo, acc);
        acc = fmaf(w16[2 * j + 1], x_hi, acc);
    }
    return acc;
}

/**
 * Acumula em `FP32` o produto escalar entre `32` pesos `w32` e `32` ativações `BF16` (`4 × uint4`) a partir de `x_col`.
 *
 * @param x_col ponteiro alinhado a `16 B` para `32` elementos `BF16` consecutivos
 * @param w32 `32` pesos já decodificados em `FP32`
 * @param acc acumulador `FP32` parcial da lane
 * @return float novo acumulador `FP32`
 * @throws Não lança (`noexcept`).
 * @llmdoc Emite `4` cargas `b128` (`64 B` por lane) que acertam em `L0` nas ondas `1..7` do mesmo CTA.
 */
__device__ __forceinline__ float acumular_32_pesos_x_bf16_g15(
    const uint16_t* __restrict__ x_col,
    const float (&w32)[32],
    float acc
) noexcept {
    const uint4 xv0 = *reinterpret_cast<const uint4*>(x_col);
    const uint4 xv1 = *reinterpret_cast<const uint4*>(x_col + 8u);
    const uint4 xv2 = *reinterpret_cast<const uint4*>(x_col + 16u);
    const uint4 xv3 = *reinterpret_cast<const uint4*>(x_col + 24u);
    const uint32_t xa[16] = {
        xv0.x, xv0.y, xv0.z, xv0.w,
        xv1.x, xv1.y, xv1.z, xv1.w,
        xv2.x, xv2.y, xv2.z, xv2.w,
        xv3.x, xv3.y, xv3.z, xv3.w
    };
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float x_lo = bf16_para_f32_g15(uint16_t(xa[j]));
        const float x_hi = bf16_para_f32_g15(uint16_t(xa[j] >> 16));
        acc = fmaf(w32[2 * j], x_lo, acc);
        acc = fmaf(w32[2 * j + 1], x_hi, acc);
    }
    return acc;
}

/**
 * GEMV de banda máxima `M = 1` (`8` ondas `wave32` por CTA = `8` linhas de saída por CTA, `32` pesos/lane por passo).
 *
 * @param mat matriz residente `[N, K]`
 * @param x `[K_total]` BF16 vetor de entrada
 * @param y `[N_saida]` BF16 vetor de saída
 * @param desl_n primeira linha `N` a calcular
 * @param n_fatia quantidade de linhas `N` a calcular
 * @param desl_k deslocamento inicial `K` (`% 32 == 0`)
 * @param k_fatia largura de redução `K` (`% 16 == 0`, tipicamente `% 32 == 0`)
 * @param desl_y deslocamento inicial no vetor destino `y`
 * @param acumular verdadeiro para somar `+=` sobre `y[desl_y + lin_rel]`
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `((n_fatia + 7) / 8)`, Block: `(256)` (`0 B/lane` spill em `gfx1150`, `gfx1151` e `gfx1152`). Em
 *   `MXFP4DeltaE8M0`, cada passo cheio de `1.024` colunas lê as 32 escalas via `SMEM`/`K$` com 1 desvio escalar por onda.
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
    const uint32_t lin_rel = blockIdx.x * 8u + onda;
    if (lin_rel >= n_fatia) return;
    const uint32_t linha = desl_n + lin_rel;

    p6b_g15::VisaoInt8Fixo6bPatch vis_6b;
    bitpack_int8_lossless::VisaoBitpackInt8 vis_bp;
    mxfp4_delta_e8m0::VisaoDeltaE8M0 vis_delta;
    abrir_visoes_matriz_g15(mat, vis_6b, vis_bp, vis_delta);

    const bool eh_int8 = (mat.formato == FormatoMatrizGlimmer15::INT8PorCanal ||
                          mat.formato == FormatoMatrizGlimmer15::Int8Fixo6bPatch ||
                          mat.formato == FormatoMatrizGlimmer15::BitpackInt8);
    const float esc_linha = eh_int8 ? mat.escalas_f32[linha] : 1.0f;

    float acc = 0.0f;
    // Cada onda de 32 lanes cobre 32 * 32 = 1024 colunas por iteração completa
    for (uint32_t k0_base = 0u; k0_base < k_fatia; k0_base += 1024u) {
        const uint32_t k0 = k0_base + lane * 32u;
        const uint32_t col = desl_k + k0;
        if (mat.formato == FormatoMatrizGlimmer15::MXFP4DeltaE8M0 && (k0_base + 1024u <= k_fatia)) {
            const uint64_t base_linear = uint64_t(linha) * uint64_t(mat.colunas) + uint64_t(desl_k + k0_base);
            const uint32_t idx_grupo_base = static_cast<uint32_t>(base_linear >> 5);
            const uint32_t resto32 = idx_grupo_base & 31u;
            uint32_t cod_e8;
            if (resto32 == 0u) {
                cod_e8 = mxfp4_delta_e8m0::ler_escala_onda32_visao_delta_e8m0(vis_delta, idx_grupo_base >> 5, lane);
            } else if (resto32 == 16u) {
                cod_e8 = ler_escala_onda32_desl16_g15(vis_delta, idx_grupo_base >> 5, lane);
            } else {
                cod_e8 = mxfp4_delta_e8m0::ler_escala_delta_e8m0(vis_delta, idx_grupo_base + lane);
            }
            const float esc = e8m0_para_f32_g15(static_cast<uint8_t>(cod_e8));
            const uint64_t desl_bytes = (base_linear >> 1) + uint64_t(lane) * 16ull;
            const uint4 pk = *reinterpret_cast<const uint4*>(mat.dados + desl_bytes);
            float w32[32];
            decodificar_32_nibbles_e2m1_g15(pk, esc, w32);
            acc = acumular_32_pesos_x_bf16_g15(x + col, w32, acc);
        } else if (k0 + 32u <= k_fatia) {
            float w32[32];
            decodificar_32_pesos_f32_g15(mat, vis_6b, vis_bp, vis_delta, linha, col, 1.0f, w32);
            acc = acumular_32_pesos_x_bf16_g15(x + col, w32, acc);
        } else if (k0 + 16u <= k_fatia) {
            float w16[16];
            decodificar_16_pesos_f32_g15(mat, vis_6b, vis_bp, vis_delta, linha, col, 1.0f, w16);
            acc = acumular_16_pesos_x_bf16_g15(x + col, w16, acc);
        }
    }
    acc = somar_onda32_g15(acc) * esc_linha;
    if (lane == 0u) {
        const uint32_t idx_saida = desl_y + lin_rel;
        const float valor_final = acumular ? (bf16_para_f32_g15(y[idx_saida]) + acc) : acc;
        y[idx_saida] = f32_para_bf16_g15(valor_final);
    }
}

/**
 * GEMV `M = 1` dedicado e `100%` coalescido para matrizes `FractionalQ4G256` em regime `W4A16 BF16`
 * (`FLAG_MATRIZ_G15_W4A16_BF16`, ex.: `injetar_taps` do `DFlash2 INT4-assistant`), lendo blocos `N16×K32Split16`
 * contíguos (`256 B` por bloco, `32` linhas `N` por CTA, `0` LDS e `0` barreiras).
 *
 * @param mat matriz residente em `FormatoMatrizGlimmer15::FractionalQ4G256`
 * @param x `[K_total]` BF16 vetor de entrada
 * @param y `[N_saida]` BF16 vetor de saída
 * @param desl_n primeira linha `N` a calcular (`% 16 == 0`)
 * @param n_fatia quantidade de linhas `N` a calcular (`% 16 == 0`)
 * @param desl_k deslocamento inicial `K` (`% 256 == 0`)
 * @param k_fatia largura de redução `K` (`% 256 == 0`)
 * @param desl_y deslocamento inicial no vetor destino `y`
 * @param acumular verdadeiro para somar `+=` sobre `y`
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `((n_fatia + 31) >> 5)`, Block: `(256)` (`0` LDS, `0` barreiras, `0 B/lane` spill em `gfx1150`/`1151`/`1152`).
 */
__global__ __launch_bounds__(256, 4)
inline void glimmer15_gemv_fq4_w4a16_bf16_m1(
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
    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t metade_cta = onda >> 2;
    const uint32_t bn16_rel = blockIdx.x * 2u + metade_cta;
    if ((bn16_rel << 4) >= n_fatia) return;

    const uint32_t q_onda = onda & 3u;
    const uint32_t l4 = lane & 3u;
    const uint32_t sub_k32 = lane >> 2;  // 0..7
    const uint32_t l16 = q_onda * 4u + l4;
    const uint32_t row_n_rel = (bn16_rel << 4) + l16;
    if (row_n_rel >= n_fatia) return;

    const uint32_t row_n_abs = desl_n + row_n_rel;
    const uint32_t bn16_abs = (desl_n >> 4) + bn16_rel;
    const uint32_t num_grupos = k_fatia >> 8;
    const size_t blocos_k32_mat = size_t(mat.colunas >> 5);
    const size_t grupos_mat = size_t(mat.colunas >> 8);
    const uint32_t g_mat_ini = desl_k >> 8;

    const uint4* __restrict__ ptr_w =
        reinterpret_cast<const uint4*>(mat.dados) +
        (size_t(bn16_abs) * blocos_k32_mat + size_t(g_mat_ini) * 8u + size_t(sub_k32)) * 16u + size_t(l16);
    const uint32_t* __restrict__ ptr_so =
        mat.escalas_so_f16x2 + size_t(row_n_abs) * grupos_mat + size_t(g_mat_ini);
    const uint16_t* __restrict__ x_base = x + desl_k + sub_k32 * 32u;

    uint4 w_cur = ptr_w[0];
    uint32_t so_cur = ptr_so[0];
    float acc = 0.0f;

    #pragma unroll 1
    for (uint32_t g = 0u; g < num_grupos; ++g) {
        uint4 w_nxt{0u, 0u, 0u, 0u};
        uint32_t so_nxt = 0u;
        if (g + 1u < num_grupos) {
            w_nxt = ptr_w[size_t(g + 1u) * 128u];
            so_nxt = ptr_so[g + 1u];
        }

        const uint16_t* x_col = x_base + g * 256u;
        const uint4 xv0 = *reinterpret_cast<const uint4*>(x_col);
        const uint4 xv1 = *reinterpret_cast<const uint4*>(x_col + 8u);
        const uint4 xv2 = *reinterpret_cast<const uint4*>(x_col + 16u);
        const uint4 xv3 = *reinterpret_cast<const uint4*>(x_col + 24u);
        const uint32_t x_lo[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
        const uint32_t x_hi[8] = {xv2.x, xv2.y, xv2.z, xv2.w, xv3.x, xv3.y, xv3.z, xv3.w};

        float sc = 0.0f;
        float off = 0.0f;
        extrair_scale_offset_fq4_g15(so_cur, sc, off);
        const uint32_t ws[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};

        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t dw = ws[w];
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t b0 = (dw >> (16 * p)) & 0xFFu;
                const uint32_t b1 = (dw >> (16 * p + 8)) & 0xFFu;
                const uint32_t xl = x_lo[2 * w + p];
                const uint32_t xh = x_hi[2 * w + p];
                const float wl0 = (static_cast<float>(b0 & 0x0Fu) + off) * sc;
                const float wl1 = (static_cast<float>(b1 & 0x0Fu) + off) * sc;
                const float wh0 = (static_cast<float>(b0 >> 4) + off) * sc;
                const float wh1 = (static_cast<float>(b1 >> 4) + off) * sc;
                acc = fmaf(wl0, bf16_para_f32_g15(static_cast<uint16_t>(xl)), acc);
                acc = fmaf(wl1, bf16_para_f32_g15(static_cast<uint16_t>(xl >> 16)), acc);
                acc = fmaf(wh0, bf16_para_f32_g15(static_cast<uint16_t>(xh)), acc);
                acc = fmaf(wh1, bf16_para_f32_g15(static_cast<uint16_t>(xh >> 16)), acc);
            }
        }

        w_cur = w_nxt;
        so_cur = so_nxt;
    }

    acc += __shfl_xor(acc, 4, 32);
    acc += __shfl_xor(acc, 8, 32);
    acc += __shfl_xor(acc, 16, 32);

    if (lane < 4u) {
        uint16_t* dst = y + desl_y + row_n_rel;
        const float val = acumular ? (bf16_para_f32_g15(*dst) + acc) : acc;
        *dst = f32_para_bf16_g15(val);
    }
}

/**
 * Carrega um fragmento alinhado de `16` valores `BF16` (`32 B` = `2 × ds_load_b128`) da LDS para `WMMA 16×16×16`.
 *
 * @param base ponteiro base alinhado a `16 B` do arranjo em LDS
 * @param linha índice da linha no ladrilho LDS
 * @param coluna deslocamento de coluna em elementos `BF16` (múltiplo de `8`)
 * @param passo stride da linha em elementos `BF16` (múltiplo de `8`)
 * @return v16bf16_g15 operando vetorial pronto para `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`
 * @throws Não lança (`noexcept`).
 * @llmdoc Substitui `16` leituras escalares `ds_load_u16` por duas leituras vetoriais `ds_load_b128` sem conflito de bancos.
 */
__device__ __forceinline__ v16bf16_g15 fragmento_lds_g15(
    const uint16_t* base,
    uint32_t linha,
    uint32_t coluna,
    uint32_t passo
) noexcept {
    const uint4* p = reinterpret_cast<const uint4*>(base + linha * passo + coluna);
    const uint4 a = p[0];
    const uint4 b = p[1];
    const uint32_t d[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(v16bf16_g15, d);
}

/**
 * Desquantiza `32` pesos `MXFP4` (`16 B` empacotados em nibbles `E2M1` + escala `UE8M0`) diretamente para `4 × uint4` `BF16`.
 *
 * @param pk4 `16` bytes empacotados (`nibble` baixo = peso par, `nibble` alto = peso ímpar)
 * @param e código de escala `UE8M0` do grupo (`0..255`)
 * @param saida recebe `4 × uint4` = `32` valores `BF16` exatos em ordem linear
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Monta em registradores a tabela das 8 magnitudes `E2M1 * 2^(e-127)` em `BF16` e consulta 4 pesos por instrução
 *   com `v_perm_b32` (`~2,5` instruções/peso, zero array `float[32]`). Trata `e == 0` e `e >= 253` bit a bit exato.
 */
__device__ __forceinline__ void decodificar_grupo_mxfp4_bf16_g15(
    const uint4& pk4,
    uint32_t e,
    uint4 (&saida)[4]
) noexcept {
    uint32_t p0 = (e != 0u) ? ((e - 1u) << 23) : 0u;
    uint32_t p1 = (e << 23) | (e << 7) | 0x00400000u;
    uint32_t p2 = p1 + 0x00800080u;
    uint32_t p3 = p2 + 0x00800080u;
    if (e >= 253u) p0 = p1 = p2 = p3 = 0x7FC07FC0u;
    const uint32_t tab_l0 = __builtin_amdgcn_perm(p1, p0, 0x06040200u);
    const uint32_t tab_h0 = __builtin_amdgcn_perm(p1, p0, 0x07050301u);
    const uint32_t tab_l1 = __builtin_amdgcn_perm(p3, p2, 0x06040200u);
    const uint32_t tab_h1 = __builtin_amdgcn_perm(p3, p2, 0x07050301u);
    const uint32_t ws[4] = {pk4.x, pk4.y, pk4.z, pk4.w};
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        const uint32_t w = ws[d];
        const uint32_t sel_par = w & 0x07070707u;
        const uint32_t sel_impar = (w >> 4) & 0x07070707u;
        const uint32_t par_l = __builtin_amdgcn_perm(tab_l1, tab_l0, sel_par);
        const uint32_t par_h = __builtin_amdgcn_perm(tab_h1, tab_h0, sel_par) | ((w << 4) & 0x80808080u);
        const uint32_t impar_l = __builtin_amdgcn_perm(tab_l1, tab_l0, sel_impar);
        const uint32_t impar_h = __builtin_amdgcn_perm(tab_h1, tab_h0, sel_impar) | (w & 0x80808080u);
        const uint32_t par_01 = __builtin_amdgcn_perm(par_h, par_l, 0x05010400u);
        const uint32_t par_23 = __builtin_amdgcn_perm(par_h, par_l, 0x07030602u);
        const uint32_t impar_01 = __builtin_amdgcn_perm(impar_h, impar_l, 0x05010400u);
        const uint32_t impar_23 = __builtin_amdgcn_perm(impar_h, impar_l, 0x07030602u);
        saida[d] = make_uint4(__builtin_amdgcn_perm(impar_01, par_01, 0x05040100u),
                              __builtin_amdgcn_perm(impar_01, par_01, 0x07060302u),
                              __builtin_amdgcn_perm(impar_23, par_23, 0x05040100u),
                              __builtin_amdgcn_perm(impar_23, par_23, 0x07060302u));
    }
}

/**
 * Converte sem perda (`0 ULP`) `16` inteiros `int8_t` empacotados em `1` `uint4` para `2 × uint4` `BF16` via `v_perm_b32`.
 *
 * @param q16_packed `16` bytes `int8_t` (`[-128, +127]`) empacotados em little-endian
 * @param saida recebe `2 × uint4` = `16` valores `BF16` exatos sem escala (`escala[linha]` aplicada no epílogo)
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Todo inteiro em `[-128, +127]` cabe com precisão exata (`0 ULP`, `16` bits baixos nulos em `FP32`) nos `7` bits
 *   de mantissa do `BF16`, permitindo empacotar dois `BF16` por instrução `v_perm_b32` (`0x07060302u`).
 */
__device__ __forceinline__ void decodificar_16_int8_bf16_g15(
    const uint4& q16_packed,
    uint4 (&saida)[2]
) noexcept {
    const uint32_t ws[4] = {q16_packed.x, q16_packed.y, q16_packed.z, q16_packed.w};
    uint32_t pares[8];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t dw = ws[s];
        const uint32_t f0 = __float_as_uint(float(int32_t(dw << 24) >> 24));
        const uint32_t f1 = __float_as_uint(float(int32_t(dw << 16) >> 24));
        const uint32_t f2 = __float_as_uint(float(int32_t(dw << 8) >> 24));
        const uint32_t f3 = __float_as_uint(float(int32_t(dw) >> 24));
        pares[2 * s + 0] = __builtin_amdgcn_perm(f1, f0, 0x07060302u);
        pares[2 * s + 1] = __builtin_amdgcn_perm(f3, f2, 0x07060302u);
    }
    saida[0] = make_uint4(pares[0], pares[1], pares[2], pares[3]);
    saida[1] = make_uint4(pares[4], pares[5], pares[6], pares[7]);
}

/** Tabela em registradores (`8 × uint32_t`) com os `16` níveis `BF16` exatos (`0 ULP`) de um grupo `FractionalQ4G256`. */
struct TabPermFQ4BF16G15 {
    uint32_t par[8];  ///< `par[k]` empacota `(bf16((2k + off) * sc), bf16((2k + 1 + off) * sc))` para `k = 0..7`
};

/**
 * Constrói uma única vez por grupo `gs = 256` a tabela `BF16x2` dos `16` códigos `q ∈ [0, 15]` de `FractionalQ4G256`.
 *
 * @param so_bits palavra `half2(weight_scale, weight_offset)` do grupo `gs = 256`
 * @return TabPermFQ4BF16G15 tabela `BF16x2` bit a bit idêntica (`0 ULP`) ao arredondamento RNE `f32_para_bf16_g15`
 * @throws Não lança (`noexcept`).
 * @llmdoc Amortiza o cálculo de `(q + off) * sc` e `f32_para_bf16_g15` sobre `256` pesos (`8` blocos `K32`).
 */
__device__ __forceinline__ TabPermFQ4BF16G15 montar_tabela_fq4_bf16_g15(uint32_t so_bits) noexcept {
    float sc = 0.0f;
    float off = 0.0f;
    extrair_scale_offset_fq4_g15(so_bits, sc, off);
    const float base = off * sc;
    TabPermFQ4BF16G15 t;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint16_t b0 = f32_para_bf16_g15(fmaf(static_cast<float>(2 * k), sc, base));
        const uint16_t b1 = f32_para_bf16_g15(fmaf(static_cast<float>(2 * k + 1), sc, base));
        t.par[k] = empacotar_bf16x2_g15(b0, b1);
    }
    return t;
}

/**
 * Empacota um par `(q0, q1)` de códigos `4-bit` em `BF16x2` via `v_perm_b32` (`0 ULP`) sobre `TabPermFQ4BF16G15`.
 *
 * @param tab tabela `BF16x2` do grupo `gs = 256`
 * @param q0 código `0..15` do elemento par
 * @param q1 código `0..15` do elemento ímpar
 * @return uint32_t palavra `BF16x2` `(w_{q0}, w_{q1})`
 * @throws Não lança (`noexcept`).
 * @llmdoc Em `__builtin_amdgcn_perm(src0, src1, sel)`, `src1` ocupa os bytes `0..3` e `src0` ocupa os bytes `4..7`.
 */
__device__ __forceinline__ uint32_t permutar_par_fq4_bf16_g15(
    const TabPermFQ4BF16G15& tab,
    uint32_t q0,
    uint32_t q1
) noexcept {
    const uint32_t p0 = tab.par[q0 >> 1];
    const uint32_t p1 = tab.par[q1 >> 1];
    const uint32_t sel =
        (((q1 & 1u) != 0u) ? 0x07060000u : 0x05040000u) |
        (((q0 & 1u) != 0u) ? 0x0302u : 0x0100u);
    return __builtin_amdgcn_perm(p1, p0, sel);
}

/**
 * Decodifica um pacote `uint4` (`32` pesos `N16×K32Split16`) diretamente em `4 × uint4` `BF16` usando `TabPermFQ4BF16G15`.
 *
 * @param pk pacote `uint4` (`16 B`) de uma linha `l16` em um bloco `bk32`
 * @param tab tabela `TabPermFQ4BF16G15` pré-construída para o grupo `gs = 256`
 * @param saida recebe `4 × uint4` = `32` valores `BF16` (`0..15` dos nibbles baixos e `16..31` dos nibbles altos)
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Produz exatamente os mesmos bits `BF16` (`0 ULP`) que a avaliação escalar `(float(q) + off) * sc`.
 */
__device__ __forceinline__ void decodificar_32_fq4_tab_bf16_g15(
    const uint4& pk,
    const TabPermFQ4BF16G15& tab,
    uint4 (&saida)[4]
) noexcept {
    const uint32_t ws[4] = {pk.x, pk.y, pk.z, pk.w};
    uint32_t lo_bf16x2[8];
    uint32_t hi_bf16x2[8];
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t dw = ws[w];
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const uint32_t b0 = (dw >> (16 * p)) & 0xFFu;
            const uint32_t b1 = (dw >> (16 * p + 8)) & 0xFFu;
            lo_bf16x2[2 * w + p] = permutar_par_fq4_bf16_g15(tab, b0 & 0x0Fu, b1 & 0x0Fu);
            hi_bf16x2[2 * w + p] = permutar_par_fq4_bf16_g15(tab, b0 >> 4, b1 >> 4);
        }
    }
    saida[0] = make_uint4(lo_bf16x2[0], lo_bf16x2[1], lo_bf16x2[2], lo_bf16x2[3]);
    saida[1] = make_uint4(lo_bf16x2[4], lo_bf16x2[5], lo_bf16x2[6], lo_bf16x2[7]);
    saida[2] = make_uint4(hi_bf16x2[0], hi_bf16x2[1], hi_bf16x2[2], hi_bf16x2[3]);
    saida[3] = make_uint4(hi_bf16x2[4], hi_bf16x2[5], hi_bf16x2[6], hi_bf16x2[7]);
}

/**
 * Decodifica `32` pesos consecutivos `(linha, col)` (`col % 32 == 0`) de qualquer formato residente para `uint4[4]` `BF16`.
 *
 * @param mat descritor da matriz residente (`mat.colunas % 32 == 0`)
 * @param vis_6b visão pré-aberta quando `Int8Fixo6bPatch`
 * @param vis_bp visão pré-aberta quando `BitpackInt8`
 * @param vis_delta visão pré-aberta SMEM quando `MXFP4DeltaE8M0`
 * @param linha índice `0 .. mat.linhas - 1`
 * @param col coluna inicial múltipla exata de `32` (`0 .. mat.colunas - 32`)
 * @param saida recebe `4 × uint4` = `32` valores `BF16` exatos (nos formatos INT8, escala por canal fica para o epílogo)
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Despacha `decodificar_32_fq4_tab_bf16_g15` (`v_perm_b32`) para `FractionalQ4G256`,
 *   `decodificar_grupo_mxfp4_bf16_g15` para `MXFP4DeltaE8M0`/`MXFP4Bloco32` e `decodificar_16_int8_bf16_g15`
 *   para `INT8PorCanal`, `Int8Fixo6bPatch` e `BitpackInt8`, eliminando arrays `float[32]` intermediários.
 */
__device__ __forceinline__ void decodificar_32_pesos_bf16_g15(
    const MatrizDensaGlimmer15GPU& mat,
    const p6b_g15::VisaoInt8Fixo6bPatch& vis_6b,
    const bitpack_int8_lossless::VisaoBitpackInt8& vis_bp,
    const mxfp4_delta_e8m0::VisaoDeltaE8M0& vis_delta,
    uint32_t linha,
    uint32_t col,
    uint4 (&saida)[4]
) noexcept {
    if (mat.formato == FormatoMatrizGlimmer15::FractionalQ4G256) {
        const uint32_t bn16 = linha >> 4;
        const uint32_t l16 = linha & 15u;
        const uint32_t bk32 = col >> 5;
        const uint4 pk = reinterpret_cast<const uint4*>(mat.dados)[
            (size_t(bn16) * size_t(mat.colunas >> 5) + size_t(bk32)) * 16u + size_t(l16)];
        const TabPermFQ4BF16G15 tab = montar_tabela_fq4_bf16_g15(
            mat.escalas_so_f16x2[size_t(linha) * size_t(mat.colunas >> 8) + size_t(col >> 8)]);
        decodificar_32_fq4_tab_bf16_g15(pk, tab, saida);
        return;
    }
    if (mat.formato == FormatoMatrizGlimmer15::BF16Denso) {
        const uint4* ptr = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(mat.dados) + uint64_t(linha) * uint64_t(mat.colunas) + uint64_t(col));
        saida[0] = ptr[0];
        saida[1] = ptr[1];
        saida[2] = ptr[2];
        saida[3] = ptr[3];
        return;
    }
    if (mat.formato == FormatoMatrizGlimmer15::INT8PorCanal) {
        const uint8_t* ptr = mat.dados + uint64_t(linha) * uint64_t(mat.colunas) + uint64_t(col);
        uint4 s0[2];
        uint4 s1[2];
        decodificar_16_int8_bf16_g15(*reinterpret_cast<const uint4*>(ptr), s0);
        decodificar_16_int8_bf16_g15(*reinterpret_cast<const uint4*>(ptr + 16u), s1);
        saida[0] = s0[0];
        saida[1] = s0[1];
        saida[2] = s1[0];
        saida[3] = s1[1];
        return;
    }
    if (mat.formato == FormatoMatrizGlimmer15::Int8Fixo6bPatch) {
        int8_t q0[16];
        int8_t q1[16];
        ler_16_int8_g15(mat.dados, true, vis_6b, linha, col, q0);
        ler_16_int8_g15(mat.dados, true, vis_6b, linha, col + 16u, q1);
        uint4 s0[2];
        uint4 s1[2];
        decodificar_16_int8_bf16_g15(__builtin_bit_cast(uint4, q0), s0);
        decodificar_16_int8_bf16_g15(__builtin_bit_cast(uint4, q1), s1);
        saida[0] = s0[0];
        saida[1] = s0[1];
        saida[2] = s1[0];
        saida[3] = s1[1];
        return;
    }
    if (mat.formato == FormatoMatrizGlimmer15::BitpackInt8) {
        const uint64_t idx_elem = uint64_t(linha) * uint64_t(mat.colunas) + uint64_t(col);
        const auto pct = bitpack_int8_lossless::pedir_subbloco32_linear_bitpack<false>(vis_bp, idx_elem);
        bitpack_int8_lossless::i32x4_bitpack m0;
        bitpack_int8_lossless::i32x4_bitpack m1;
        bitpack_int8_lossless::desempacotar_subbloco32_v4i32_bitpack(pct, m0, m1);
        uint4 s0[2];
        uint4 s1[2];
        decodificar_16_int8_bf16_g15(__builtin_bit_cast(uint4, m0), s0);
        decodificar_16_int8_bf16_g15(__builtin_bit_cast(uint4, m1), s1);
        saida[0] = s0[0];
        saida[1] = s0[1];
        saida[2] = s1[0];
        saida[3] = s1[1];
        return;
    }
    const uint64_t idx_linear = uint64_t(linha) * uint64_t(mat.colunas) + uint64_t(col);
    const uint32_t idx_grupo32 = static_cast<uint32_t>(idx_linear >> 5);
    const uint32_t cod_e8 = (mat.formato == FormatoMatrizGlimmer15::MXFP4DeltaE8M0)
        ? mxfp4_delta_e8m0::ler_escala_delta_e8m0(vis_delta, idx_grupo32)
        : uint32_t(mat.escalas_e8m0[idx_grupo32]);
    const uint4 pk = *reinterpret_cast<const uint4*>(mat.dados + (idx_linear >> 1));
    decodificar_grupo_mxfp4_bf16_g15(pk, cod_e8, saida);
}

/**
 * Decodifica `16` pesos consecutivos `(linha, col)` (`col % 16 == 0`) de qualquer formato residente para `uint4[2]` `BF16`.
 *
 * @param mat descritor da matriz residente
 * @param vis_6b visão pré-aberta quando `Int8Fixo6bPatch`
 * @param vis_bp visão pré-aberta quando `BitpackInt8`
 * @param vis_delta visão pré-aberta SMEM quando `MXFP4DeltaE8M0`
 * @param linha índice `0 .. mat.linhas - 1`
 * @param col coluna inicial múltipla exata de `16` (`0 .. mat.colunas - 16`)
 * @param saida recebe `2 × uint4` = `16` valores `BF16` exatos
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Usado exclusivamente em caudas `k_fatia % 32 == 16` nos kernels WMMA.
 */
__device__ __forceinline__ void decodificar_16_pesos_bf16_g15(
    const MatrizDensaGlimmer15GPU& mat,
    const p6b_g15::VisaoInt8Fixo6bPatch& vis_6b,
    const bitpack_int8_lossless::VisaoBitpackInt8& vis_bp,
    const mxfp4_delta_e8m0::VisaoDeltaE8M0& vis_delta,
    uint32_t linha,
    uint32_t col,
    uint4 (&saida)[2]
) noexcept {
    if (mat.formato == FormatoMatrizGlimmer15::FractionalQ4G256) {
        const uint32_t bn16 = linha >> 4;
        const uint32_t l16 = linha & 15u;
        const uint32_t bk32 = col >> 5;
        const uint32_t shift_nib = (col & 16u) ? 4u : 0u;
        const uint4 pk = reinterpret_cast<const uint4*>(mat.dados)[
            (size_t(bn16) * size_t(mat.colunas >> 5) + size_t(bk32)) * 16u + size_t(l16)];
        float sc = 0.0f;
        float off = 0.0f;
        extrair_scale_offset_fq4_g15(
            mat.escalas_so_f16x2[size_t(linha) * size_t(mat.colunas >> 8) + size_t(col >> 8)], sc, off);
        const uint32_t ws[4] = {pk.x, pk.y, pk.z, pk.w};
        uint32_t bf16x2[8];
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t dw = ws[w];
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t q0 = (dw >> (uint32_t(16 * p) + shift_nib)) & 0x0Fu;
                const uint32_t q1 = (dw >> (uint32_t(16 * p + 8) + shift_nib)) & 0x0Fu;
                bf16x2[2 * w + p] = empacotar_bf16x2_g15(
                    f32_para_bf16_g15((static_cast<float>(q0) + off) * sc),
                    f32_para_bf16_g15((static_cast<float>(q1) + off) * sc));
            }
        }
        saida[0] = make_uint4(bf16x2[0], bf16x2[1], bf16x2[2], bf16x2[3]);
        saida[1] = make_uint4(bf16x2[4], bf16x2[5], bf16x2[6], bf16x2[7]);
        return;
    }
    if (mat.formato == FormatoMatrizGlimmer15::BF16Denso) {
        const uint4* ptr = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(mat.dados) + uint64_t(linha) * uint64_t(mat.colunas) + uint64_t(col));
        saida[0] = ptr[0];
        saida[1] = ptr[1];
        return;
    }
    if (mat.formato == FormatoMatrizGlimmer15::INT8PorCanal) {
        const uint8_t* ptr = mat.dados + uint64_t(linha) * uint64_t(mat.colunas) + uint64_t(col);
        decodificar_16_int8_bf16_g15(*reinterpret_cast<const uint4*>(ptr), saida);
        return;
    }
    if (mat.formato == FormatoMatrizGlimmer15::Int8Fixo6bPatch) {
        int8_t q0[16];
        ler_16_int8_g15(mat.dados, true, vis_6b, linha, col, q0);
        decodificar_16_int8_bf16_g15(__builtin_bit_cast(uint4, q0), saida);
        return;
    }
    if (mat.formato == FormatoMatrizGlimmer15::BitpackInt8) {
        const uint64_t idx_elem = uint64_t(linha) * uint64_t(mat.colunas) + uint64_t(col);
        const auto pct = bitpack_int8_lossless::pedir_fatia16_linear_bitpack<false>(vis_bp, idx_elem);
        const auto m0 = bitpack_int8_lossless::desempacotar_fatia16_v4i32_bitpack(pct);
        decodificar_16_int8_bf16_g15(__builtin_bit_cast(uint4, m0), saida);
        return;
    }
    const uint64_t idx_linear = uint64_t(linha) * uint64_t(mat.colunas) + uint64_t(col);
    const uint32_t idx_grupo32 = static_cast<uint32_t>(idx_linear >> 5);
    const uint32_t cod_e8 = (mat.formato == FormatoMatrizGlimmer15::MXFP4DeltaE8M0)
        ? mxfp4_delta_e8m0::ler_escala_delta_e8m0(vis_delta, idx_grupo32)
        : uint32_t(mat.escalas_e8m0[idx_grupo32]);
    const uint2 pk2 = *reinterpret_cast<const uint2*>(mat.dados + (idx_linear >> 1));
    uint4 tmp[4];
    decodificar_grupo_mxfp4_bf16_g15(make_uint4(pk2.x, pk2.y, 0u, 0u), cod_e8, tmp);
    saida[0] = tmp[0];
    saida[1] = tmp[1];
}

/** Par de palavras em voo para pré-carregar escalas `MXFP4` (`Bruto` ou `Delta-E8M0`) sem desvios antes da barreira LDS. */
struct PrefetchEscalaMXFP4G15 {
    uint32_t hi;
    uint32_t b0;
};

/**
 * Emite as leituras globais assíncronas (`VMEM`) necessárias para decodificar a escala `E8M0` no próximo passo `K`.
 *
 * @param eh_delta verdadeiro quando `mat.formato == FormatoMatrizGlimmer15::MXFP4DeltaE8M0`
 * @param escalas_brutas ponteiro `uint8_t[N * K / 32]` quando `MXFP4Bloco32`
 * @param delta_cab_u32 ponteiro `VMEM` para `cabecalhos` (`uint32_t*`) do banco `Delta-E8M0`
 * @param delta_b0_u32 ponteiro `VMEM` para `planos_b0` (`uint32_t*`) do banco `Delta-E8M0`
 * @param idx_grupo32 índice linear do grupo de `32` pesos
 * @return PrefetchEscalaMXFP4G15 palavras carregadas em registradores sem inspeção nem desvio antes da barreira
 * @throws Não lança (`noexcept`).
 * @llmdoc Não toca nos valores carregados nem emite cargas `SMEM` (`kmcnt`), garantindo que `barreira_lds_g15()`
 *   (`s_waitcnt lgkmcnt(0)`) não aguarde o retorno da memória antes das instruções `WMMA`.
 */
__device__ __forceinline__ PrefetchEscalaMXFP4G15 pedir_escala_mxfp4_g15(
    bool eh_delta,
    const uint8_t* __restrict__ escalas_brutas,
    const uint32_t* __restrict__ delta_cab_u32,
    const uint32_t* __restrict__ delta_b0_u32,
    uint32_t idx_grupo32
) noexcept {
    if (eh_delta) {
        const uint32_t sb = idx_grupo32 >> 8;
        return PrefetchEscalaMXFP4G15{
            delta_cab_u32[(sb << 1) | 1u],
            delta_b0_u32[idx_grupo32 >> 5],
        };
    }
    return PrefetchEscalaMXFP4G15{uint32_t(escalas_brutas[idx_grupo32]), 0u};
}

/**
 * Resolve o código `UE8M0` exato (`δ = 0`) a partir de um `PrefetchEscalaMXFP4G15` já retornado da memória.
 *
 * @param eh_delta verdadeiro quando `mat.formato == FormatoMatrizGlimmer15::MXFP4DeltaE8M0`
 * @param escalas_e8m0 ponteiro base `mat.escalas_e8m0` (usado apenas no desvio frio `< 1%` de exceção `Delta-E8M0`)
 * @param pf palavras `(hi, b0)` pré-carregadas no passo anterior
 * @param idx_grupo32 índice linear do grupo de `32` pesos
 * @return uint32_t código `UE8M0` idêntico bit a bit a `ler_escala_delta_e8m0` / `escalas_e8m0[idx_grupo32]`
 * @throws Não lança (`noexcept`).
 * @llmdoc Abre `VisaoDeltaE8M0` somente dentro do ramo frio `__builtin_expect`, evitando manter 3 ponteiros de 64 bits
 *   vivos durante todo o laço quente `WMMA`.
 */
__device__ __forceinline__ uint32_t resolver_escala_mxfp4_g15(
    bool eh_delta,
    const uint8_t* escalas_e8m0,
    const PrefetchEscalaMXFP4G15& pf,
    uint32_t idx_grupo32
) noexcept {
    if (!eh_delta) return pf.hi;
    const uint32_t loc = idx_grupo32 & 255u;
    const uint32_t base = (loc < 128u) ? (pf.hi & 0xFFu) : ((pf.hi >> 8) & 0xFFu);
    uint32_t val = base + ((pf.b0 >> (loc & 31u)) & 1u);
    if (__builtin_expect(((pf.hi >> (16u + (loc >> 4))) & 1u) != 0u, 0)) {
        const auto vis_delta = mxfp4_delta_e8m0::abrir_visao_delta_e8m0(escalas_e8m0);
        val = mxfp4_delta_e8m0::ler_escala_delta_e8m0(vis_delta, idx_grupo32);
    }
    return val;
}

/**
 * GEMM WMMA RDNA 3.5 `BM = 16, BN = 64, BK = 128` `100%` coalescido com Software Pipelining e `Split-K2` intra-CTA
 * para lotes curtos e conjuntos `2 <= M <= 64` (`verify`, proponente `DFlash2` e passo conjunto `B = 2..4`).
 *
 * @param mat matriz residente `[N, K]`
 * @param X `[M, passo_x]` BF16 ativações de entrada
 * @param Y `[M, passo_y]` BF16 saída
 * @param m_real linhas `M` válidas (`2 .. 64`, fatiadas em blocos `BM = 16` via `blockIdx.y` com `1 .. 16` linhas ativas)
 * @param passo_x stride em elementos BF16 de `X`
 * @param passo_y stride em elementos BF16 de `Y`
 * @param desl_n primeira linha `N` da matriz `mat`
 * @param n_fatia quantidade de colunas de saída `N` calculadas pela GPU
 * @param desl_k primeira coluna `K` da redução (`% 32 == 0`)
 * @param k_fatia largura `K` da redução (`% 16 == 0`, tipicamente `% 128 == 0`)
 * @param desl_y deslocamento de coluna em `Y` onde gravar `[0 .. n_fatia)`
 * @param acumular verdadeiro para somar `+=` sobre `Y`
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc As `256` threads formam `64` quartetos contíguos (`row_n = tid >> 2`, `sub_k32 = tid & 3`) que leem `64 B`
 *   contíguos (`128` pesos `MXFP4` = 1 linha inteira de cache `L2` sem desperdício) por linha de `W` e `1 × uint4`
 *   coalescido de `X[16, 128]` (`21.760 B` LDS: `lds_x[16][136]` + `lds_w[64][136]`). Todas as `8` ondas permanecem
 *   100% ativas no WMMA via `Split-K2` intra-CTA (ondas `0..3` acumulam `k = 0..63`, ondas `4..7` acumulam `k = 64..127`
 *   e reduzem em `FP32` exato na própria LDS no epílogo), com prefetch do passo `k0 + 128` emitido antes de `barreira_lds_g15()`.
 */
__global__ __launch_bounds__(256, 2)
inline void glimmer15_wmma_denso_m16_bn64_bk128(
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
    constexpr uint32_t BK = 128u;
    constexpr uint32_t PASSO_K = 136u;

    const uint32_t tid = threadIdx.x;        // 0..255
    const uint32_t onda = tid >> 5;          // 0..7
    const uint32_t lane = tid & 31u;         // 0..31
    const uint32_t lane16 = lane & 15u;      // 0..15
    const uint32_t metade = lane >> 4;       // 0..1

    const uint32_t metade_k = onda >> 2;     // 0 (ondas 0..3 -> k=0..63) ou 1 (ondas 4..7 -> k=64..127)
    const uint32_t wn = (onda & 3u) * 16u;   // 0, 16, 32, 48
    const uint32_t sub_ini = metade_k * 4u;  // 0 ou 4

    const uint32_t base_m = blockIdx.y * 16u;
    const uint32_t base_n = blockIdx.x * 64u;
    if (base_m >= m_real || base_n >= n_fatia) return;

    const bool eh_int8 = (mat.formato == FormatoMatrizGlimmer15::INT8PorCanal ||
                          mat.formato == FormatoMatrizGlimmer15::Int8Fixo6bPatch ||
                          mat.formato == FormatoMatrizGlimmer15::BitpackInt8);
    const bool eh_mxfp4 = (mat.formato == FormatoMatrizGlimmer15::MXFP4DeltaE8M0 ||
                           mat.formato == FormatoMatrizGlimmer15::MXFP4Bloco32);
    const bool eh_delta = (mat.formato == FormatoMatrizGlimmer15::MXFP4DeltaE8M0);

    __shared__ alignas(16) uint16_t lds_x[16][PASSO_K];
    __shared__ alignas(16) uint16_t lds_w[64][PASSO_K];

    v8f32_g15 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // Índices coalescidos de carga: 1 uint4 de X[16, 128] e 1 grupo de 32 pesos de W[64, 128] por thread
    const uint32_t r_x = tid >> 4;               // 0..15
    const uint32_t c_x = (tid & 15u) * 8u;       // 0..120
    const bool eh_fq4 = (mat.formato == FormatoMatrizGlimmer15::FractionalQ4G256);
    const uint32_t row_n = eh_fq4 ? (((tid >> 4) & 3u) * 16u + (tid & 15u)) : (tid >> 2);
    const uint32_t sub_k32 = eh_fq4 ? (tid >> 6) : (tid & 3u);
    const uint32_t c_w = sub_k32 * 32u;          // 0, 32, 64, 96
    const bool onda_ativa = (base_n + wn < n_fatia);

    const uint32_t k_pipelined_mxfp4 = (eh_mxfp4 && ((desl_k & 31u) == 0u) && ((mat.colunas & 31u) == 0u))
        ? (k_fatia & ~127u)
        : 0u;
    const uint32_t k_pipelined_fq4 = (eh_fq4 && ((desl_k & 255u) == 0u) && ((mat.colunas & 255u) == 0u))
        ? (k_fatia & ~255u)
        : 0u;
    const uint32_t k_pipelined = (k_pipelined_fq4 != 0u) ? k_pipelined_fq4 : k_pipelined_mxfp4;

    if (k_pipelined_fq4 > 0u) {
        const bool x_valido = (base_m + r_x < m_real);
        const bool w_valido = (base_n + row_n < n_fatia);
        const uint16_t* const x_ptr_base = X + uint64_t(x_valido ? (base_m + r_x) : 0u) * passo_x + desl_k + c_x;
        const size_t blocos_k32_mat = size_t(mat.colunas >> 5);
        const size_t grupos_mat = size_t(mat.colunas >> 8);
        const uint32_t bn16_abs = ((desl_n + base_n) >> 4) + ((tid >> 4) & 3u);
        const uint32_t l16_w = tid & 15u;
        const uint4* const base_w =
            reinterpret_cast<const uint4*>(mat.dados) +
            (size_t(bn16_abs) * blocos_k32_mat + size_t(desl_k >> 5) + size_t(sub_k32)) * 16u + size_t(l16_w);
        const uint32_t* const base_so =
            mat.escalas_so_f16x2 + size_t(desl_n + base_n + row_n) * grupos_mat + size_t(desl_k >> 8);

        uint4 xv_reg = x_valido ? *reinterpret_cast<const uint4*>(x_ptr_base) : make_uint4(0u, 0u, 0u, 0u);
        uint4 pk_reg = w_valido ? base_w[0] : make_uint4(0u, 0u, 0u, 0u);
        uint32_t so_reg = w_valido ? base_so[0] : 0u;

        #pragma unroll 1
        for (uint32_t k0 = 0u; k0 < k_pipelined_fq4; k0 += 256u) {
            const TabPermFQ4BF16G15 tab = montar_tabela_fq4_bf16_g15(so_reg);
            #pragma unroll
            for (uint32_t sub128 = 0u; sub128 < 2u; ++sub128) {
                const uint32_t k_cur = k0 + sub128 * BK;
                *reinterpret_cast<uint4*>(&lds_x[r_x][c_x]) = xv_reg;
                uint4 w_bf16[4];
                if (w_valido) {
                    decodificar_32_fq4_tab_bf16_g15(pk_reg, tab, w_bf16);
                } else {
                    #pragma unroll
                    for (int d = 0; d < 4; ++d) w_bf16[d] = make_uint4(0u, 0u, 0u, 0u);
                }
                uint4* dst_w = reinterpret_cast<uint4*>(&lds_w[row_n][c_w]);
                #pragma unroll
                for (int d = 0; d < 4; ++d) dst_w[d] = w_bf16[d];

                const uint32_t k_nxt = k_cur + BK;
                if (k_nxt < k_pipelined_fq4) {
                    xv_reg = x_valido ? *reinterpret_cast<const uint4*>(x_ptr_base + k_nxt) : make_uint4(0u, 0u, 0u, 0u);
                    pk_reg = w_valido ? base_w[size_t(k_nxt >> 5) * 16u] : make_uint4(0u, 0u, 0u, 0u);
                    if (sub128 == 1u) {
                        so_reg = w_valido ? base_so[k_nxt >> 8] : 0u;
                    }
                }
                barreira_lds_g15();

                if (onda_ativa) {
                    #pragma unroll
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        const uint32_t col_sub = (sub_ini + s) * 16u;
                        const v16bf16_g15 frag_a = fragmento_lds_g15(&lds_x[0][0], lane16, col_sub, PASSO_K);
                        const v16bf16_g15 frag_b = fragmento_lds_g15(&lds_w[0][0], wn + lane16, col_sub, PASSO_K);
                        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(frag_a, frag_b, acc);
                    }
                }
                barreira_lds_g15();
            }
        }
    } else if (k_pipelined_mxfp4 > 0u) {
        const uint32_t m_clamp = (base_m + r_x < m_real) ? (base_m + r_x) : (m_real - 1u);
        const uint32_t lw = desl_n + ((base_n + row_n < n_fatia) ? (base_n + row_n) : (n_fatia - 1u));
        const uint16_t* const x_ptr_base = X + uint64_t(m_clamp) * passo_x + desl_k + c_x;
        const uint4* const dados_u4 = reinterpret_cast<const uint4*>(mat.dados);
        const uint32_t base_g = uint32_t((uint64_t(lw) * uint64_t(mat.colunas) + uint64_t(desl_k)) >> 5) + sub_k32;

        const uint32_t num_sb_delta = eh_delta ? reinterpret_cast<const uint32_t*>(mat.escalas_e8m0)[2] : 0u;
        const uint32_t* const delta_cab_u32 = reinterpret_cast<const uint32_t*>(mat.escalas_e8m0 + 16u);
        const uint32_t* const delta_b0_u32 = reinterpret_cast<const uint32_t*>(
            mat.escalas_e8m0 + 16u + size_t(num_sb_delta) * 8u);

        uint4 xv_reg;
        uint4 pk_reg;
        PrefetchEscalaMXFP4G15 pf_esc;

        auto pedir_mxfp4 = [&](uint32_t k_off) __attribute__((always_inline)) {
            xv_reg = *reinterpret_cast<const uint4*>(x_ptr_base + k_off);
            const uint32_t idx_g = base_g + (k_off >> 5);
            pk_reg = dados_u4[idx_g];
            pf_esc = pedir_escala_mxfp4_g15(eh_delta, mat.escalas_e8m0, delta_cab_u32, delta_b0_u32, idx_g);
        };

        pedir_mxfp4(0u);
        for (uint32_t k0 = 0u; k0 < k_pipelined; k0 += BK) {
            *reinterpret_cast<uint4*>(&lds_x[r_x][c_x]) = xv_reg;
            const uint32_t idx_g_atual = base_g + (k0 >> 5);
            const uint32_t cod_e8 = resolver_escala_mxfp4_g15(eh_delta, mat.escalas_e8m0, pf_esc, idx_g_atual);
            uint4 w_bf16[4];
            decodificar_grupo_mxfp4_bf16_g15(pk_reg, cod_e8, w_bf16);
            uint4* dst_w = reinterpret_cast<uint4*>(&lds_w[row_n][c_w]);
            #pragma unroll
            for (int d = 0; d < 4; ++d) dst_w[d] = w_bf16[d];

            if (k0 + BK < k_pipelined) pedir_mxfp4(k0 + BK);
            barreira_lds_g15();

            if (onda_ativa) {
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t col_sub = (sub_ini + s) * 16u;
                    const v16bf16_g15 frag_a = fragmento_lds_g15(&lds_x[0][0], lane16, col_sub, PASSO_K);
                    const v16bf16_g15 frag_b = fragmento_lds_g15(&lds_w[0][0], wn + lane16, col_sub, PASSO_K);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(frag_a, frag_b, acc);
                }
            }
            barreira_lds_g15();
        }
    }

    if (k_pipelined < k_fatia) {
        p6b_g15::VisaoInt8Fixo6bPatch vis_6b;
        bitpack_int8_lossless::VisaoBitpackInt8 vis_bp;
        mxfp4_delta_e8m0::VisaoDeltaE8M0 vis_delta;
        abrir_visoes_matriz_g15(mat, vis_6b, vis_bp, vis_delta);

        for (uint32_t k0 = k_pipelined; k0 < k_fatia; k0 += BK) {
            const uint32_t col_k = desl_k + k0;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if ((base_m + r_x < m_real) && (k0 + c_x < k_fatia)) {
                xv = *reinterpret_cast<const uint4*>(X + uint64_t(base_m + r_x) * passo_x + col_k + c_x);
            }
            *reinterpret_cast<uint4*>(&lds_x[r_x][c_x]) = xv;

            uint4* dst_w = reinterpret_cast<uint4*>(&lds_w[row_n][c_w]);
            if ((base_n + row_n < n_fatia) && (k0 + c_w < k_fatia)) {
                const uint32_t lin_abs = desl_n + base_n + row_n;
                if (k0 + c_w + 32u <= k_fatia) {
                    uint4 w_bf16[4];
                    decodificar_32_pesos_bf16_g15(mat, vis_6b, vis_bp, vis_delta, lin_abs, col_k + c_w, w_bf16);
                    #pragma unroll
                    for (int d = 0; d < 4; ++d) dst_w[d] = w_bf16[d];
                } else {
                    uint4 w_bf16_16[2];
                    decodificar_16_pesos_bf16_g15(mat, vis_6b, vis_bp, vis_delta, lin_abs, col_k + c_w, w_bf16_16);
                    dst_w[0] = w_bf16_16[0];
                    dst_w[1] = w_bf16_16[1];
                    dst_w[2] = make_uint4(0u, 0u, 0u, 0u);
                    dst_w[3] = make_uint4(0u, 0u, 0u, 0u);
                }
            } else {
                #pragma unroll
                for (int d = 0; d < 4; ++d) dst_w[d] = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            if (onda_ativa) {
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t col_sub = (sub_ini + s) * 16u;
                    if (k0 + col_sub < k_fatia) {
                        const v16bf16_g15 frag_a = fragmento_lds_g15(&lds_x[0][0], lane16, col_sub, PASSO_K);
                        const v16bf16_g15 frag_b = fragmento_lds_g15(&lds_w[0][0], wn + lane16, col_sub, PASSO_K);
                        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(frag_a, frag_b, acc);
                    }
                }
            }
            __syncthreads();
        }
    }

    // Epílogo Split-K2 intra-CTA: ondas 4..7 depositam [16 x 64] floats em lds_w (stride 80 = 0 bank conflicts)
    constexpr uint32_t PASSO_RED = 80u;
    float* const lds_red = reinterpret_cast<float*>(&lds_w[0][0]);
    if (metade_k == 1u) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t r_loc = uint32_t(2 * i) + metade;
            lds_red[r_loc * PASSO_RED + wn + lane16] = acc[i];
        }
    }
    barreira_lds_g15();

    if (metade_k != 0u) return;
    const uint32_t n_rel_lane = base_n + wn + lane16;
    if (n_rel_lane >= n_fatia) return;
    const float esc_out = eh_int8 ? mat.escalas_f32[desl_n + n_rel_lane] : 1.0f;
    const uint32_t col_saida = desl_y + n_rel_lane;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t r_loc = uint32_t(2 * i) + metade;
        const uint32_t m_abs = base_m + r_loc;
        if (m_abs < m_real) {
            float val = (acc[i] + lds_red[r_loc * PASSO_RED + wn + lane16]) * esc_out;
            uint16_t* destino = Y + uint64_t(m_abs) * passo_y + col_saida;
            if (acumular) val += bf16_para_f32_g15(*destino);
            *destino = f32_para_bf16_g15(val);
        }
    }
}

/**
 * GEMM WMMA RDNA 3.5 `BM = 16, BN = 32, BK = 128` dedicado e `100%` em registradores para `B` (`0 B` de `lds_w`) em
 * matrizes `BF16Denso` (`conv_proj [1664, 6656]`, `seletor_h_proj [256, 6656]` e `fc [6656, 33280]` do `DFlash2 T = 16`,
 * `2 <= M <= 16`) com `lds_x[2][16][136]` double-buffered (`8.704 B <= 16 KiB` -> `4` CTAs/CU = `32` ondas/WGP),
 * dobrando o número de CTAs ativos nos `20` WGPs e eliminando `100%` das barreiras `__syncthreads()` bloqueantes em `VMEM`.
 *
 * @param mat matriz residente em `FormatoMatrizGlimmer15::BF16Denso`
 * @param X `[M, passo_x]` BF16 ativações de entrada (`16 B` alinhado, `passo_x % 8 == 0`)
 * @param Y `[M, passo_y]` BF16 saída
 * @param m_real linhas `M` válidas (`2 .. 16`)
 * @param passo_x stride em elementos BF16 de `X`
 * @param passo_y stride em elementos BF16 de `Y`
 * @param desl_n primeira linha `N` da matriz `mat` (`% 16 == 0`)
 * @param n_fatia quantidade de colunas de saída `N` calculadas (`% 16 == 0`)
 * @param desl_k primeira coluna `K` da redução (`% 128 == 0`)
 * @param k_fatia largura `K` da redução (`% 128 == 0`)
 * @param desl_y deslocamento de coluna em `Y` onde gravar `[0 .. n_fatia)`
 * @param acumular verdadeiro para somar `+=` sobre `Y`
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `((n_fatia + 31) / 32, (m_real + 15) / 16)`, Block: `(128)` (`4` ondas `wave32`: `Split-K2` × `2`
 *   ladrilhos `N16`). Cada `wave32` pré-carrega `64 B`/lane (`32` elementos `BF16` por meia-onda) direto em registradores,
 *   permuta metades via `v_permlanex16_b32` e acumula na exata ordem `s = 0, 1, 2, 3` + `Split-K2` (`0 ULP` bit a bit
 *   idêntico a `glimmer15_wmma_denso_m16_bn64_bk128`, `0 B/lane` scratch e `0` spill em `gfx1150`, `gfx1151` e `gfx1152`).
 */
__global__ __launch_bounds__(128, 4)
inline void glimmer15_wmma_bf16_denso_m16(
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
    constexpr uint32_t BK = 128u;
    constexpr uint32_t PASSO_K = 136u;

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;       // 0..3
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t metade = lane >> 4;    // 0..1

    const uint32_t metade_k = onda >> 1;  // 0 (k+0..63) ou 1 (k+64..127)
    const uint32_t wn_tile = onda & 1u;   // 0..1
    const uint32_t wn = wn_tile * 16u;    // 0 ou 16
    const uint32_t sub_ini = metade_k * 4u;

    const uint32_t base_m = blockIdx.y * 16u;
    const uint32_t base_n = blockIdx.x * 32u;
    const uint32_t num_passos = k_fatia >> 7;
    if (base_m >= m_real || base_n >= n_fatia || num_passos == 0u) return;

    __shared__ alignas(16) uint16_t lds_x[2][16][PASSO_K];  // 8.704 B <= 16 KiB

    v8f32_g15 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t r_x = tid >> 3;           // 0..15
    const uint32_t c_x = (tid & 7u) * 16u;   // 0, 16, ..., 112
    const bool x_valido = (base_m + r_x < m_real);
    const bool onda_ativa = (base_n + wn < n_fatia);
    const uint32_t row_n_rel = base_n + wn + lane16;
    const bool w_lane_valida = (row_n_rel < n_fatia);

    const uint16_t* const x_ptr_base =
        X + uint64_t(x_valido ? (base_m + r_x) : 0u) * uint64_t(passo_x) + uint64_t(desl_k + c_x);
    const uint16_t* const w_ptr_base =
        reinterpret_cast<const uint16_t*>(mat.dados) +
        uint64_t(w_lane_valida ? (desl_n + row_n_rel) : 0u) * uint64_t(mat.colunas) +
        uint64_t(desl_k + (metade_k * 2u + metade) * 32u);

    using v8u32_loc = uint32_t __attribute__((ext_vector_type(8)));
    uint4 cur_w0{0u, 0u, 0u, 0u};
    uint4 cur_w1{0u, 0u, 0u, 0u};
    uint4 cur_w2{0u, 0u, 0u, 0u};
    uint4 cur_w3{0u, 0u, 0u, 0u};
    {
        uint4 xv0{0u, 0u, 0u, 0u};
        uint4 xv1{0u, 0u, 0u, 0u};
        if (x_valido) {
            xv0 = *reinterpret_cast<const uint4*>(x_ptr_base);
            xv1 = *reinterpret_cast<const uint4*>(x_ptr_base + 8u);
        }
        *reinterpret_cast<uint4*>(&lds_x[0][r_x][c_x])      = xv0;
        *reinterpret_cast<uint4*>(&lds_x[0][r_x][c_x + 8u]) = xv1;
        if (w_lane_valida) {
            cur_w0 = *reinterpret_cast<const uint4*>(w_ptr_base + 0u);
            cur_w1 = *reinterpret_cast<const uint4*>(w_ptr_base + 8u);
            cur_w2 = *reinterpret_cast<const uint4*>(w_ptr_base + 16u);
            cur_w3 = *reinterpret_cast<const uint4*>(w_ptr_base + 24u);
        }
    }
    barreira_lds_g15();

    #pragma unroll 1
    for (uint32_t p = 0u; p < num_passos; ++p) {
        const uint32_t slot_x = p & 1u;
        const uint32_t k_nxt = (p + 1u) * BK;
        const bool tem_prox = (p + 1u < num_passos);

        uint4 nxt_xv0{0u, 0u, 0u, 0u};
        uint4 nxt_xv1{0u, 0u, 0u, 0u};
        uint4 nxt_w0{0u, 0u, 0u, 0u};
        uint4 nxt_w1{0u, 0u, 0u, 0u};
        uint4 nxt_w2{0u, 0u, 0u, 0u};
        uint4 nxt_w3{0u, 0u, 0u, 0u};
        if (tem_prox) {
            if (x_valido) {
                nxt_xv0 = *reinterpret_cast<const uint4*>(x_ptr_base + k_nxt);
                nxt_xv1 = *reinterpret_cast<const uint4*>(x_ptr_base + k_nxt + 8u);
            }
            if (w_lane_valida) {
                nxt_w0 = *reinterpret_cast<const uint4*>(w_ptr_base + k_nxt + 0u);
                nxt_w1 = *reinterpret_cast<const uint4*>(w_ptr_base + k_nxt + 8u);
                nxt_w2 = *reinterpret_cast<const uint4*>(w_ptr_base + k_nxt + 16u);
                nxt_w3 = *reinterpret_cast<const uint4*>(w_ptr_base + k_nxt + 24u);
            }
        }

        if (onda_ativa) {
            const v8u32_loc meu_lo = {
                cur_w0.x, cur_w0.y, cur_w0.z, cur_w0.w,
                cur_w1.x, cur_w1.y, cur_w1.z, cur_w1.w
            };
            const v8u32_loc meu_hi = {
                cur_w2.x, cur_w2.y, cur_w2.z, cur_w2.w,
                cur_w3.x, cur_w3.y, cur_w3.z, cur_w3.w
            };
            const v8u32_loc perm_lo = {
                __builtin_amdgcn_permlanex16(meu_lo[0], meu_lo[0], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_lo[1], meu_lo[1], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_lo[2], meu_lo[2], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_lo[3], meu_lo[3], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_lo[4], meu_lo[4], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_lo[5], meu_lo[5], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_lo[6], meu_lo[6], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_lo[7], meu_lo[7], 0x76543210u, 0xfedcba98u, false, false)
            };
            const v8u32_loc perm_hi = {
                __builtin_amdgcn_permlanex16(meu_hi[0], meu_hi[0], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_hi[1], meu_hi[1], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_hi[2], meu_hi[2], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_hi[3], meu_hi[3], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_hi[4], meu_hi[4], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_hi[5], meu_hi[5], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_hi[6], meu_hi[6], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_hi[7], meu_hi[7], 0x76543210u, 0xfedcba98u, false, false)
            };

            #pragma unroll
            for (uint32_t par = 0u; par < 2u; ++par) {
                const v8u32_loc d_lo = (metade == par) ? meu_lo : perm_lo;
                const v16bf16_g15 fa_lo = fragmento_lds_g15(
                    &lds_x[slot_x][0][0], lane16, (sub_ini + par * 2u + 0u) * 16u, PASSO_K);
                const v16bf16_g15 fb_lo = __builtin_bit_cast(v16bf16_g15, d_lo);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa_lo, fb_lo, acc);

                const v8u32_loc d_hi = (metade == par) ? meu_hi : perm_hi;
                const v16bf16_g15 fa_hi = fragmento_lds_g15(
                    &lds_x[slot_x][0][0], lane16, (sub_ini + par * 2u + 1u) * 16u, PASSO_K);
                const v16bf16_g15 fb_hi = __builtin_bit_cast(v16bf16_g15, d_hi);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa_hi, fb_hi, acc);
            }
        }

        if (tem_prox) {
            *reinterpret_cast<uint4*>(&lds_x[slot_x ^ 1u][r_x][c_x])      = nxt_xv0;
            *reinterpret_cast<uint4*>(&lds_x[slot_x ^ 1u][r_x][c_x + 8u]) = nxt_xv1;
            cur_w0 = nxt_w0;
            cur_w1 = nxt_w1;
            cur_w2 = nxt_w2;
            cur_w3 = nxt_w3;
            barreira_lds_g15();
        }
    }
    barreira_lds_g15();

    constexpr uint32_t PASSO_RED = 36u;
    float* const lds_red = reinterpret_cast<float*>(&lds_x[0][0][0]);
    if (metade_k == 1u) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t r_loc = uint32_t(2 * i) + metade;
            lds_red[r_loc * PASSO_RED + wn + lane16] = acc[i];
        }
    }
    barreira_lds_g15();

    if (metade_k != 0u) return;
    if (row_n_rel >= n_fatia) return;
    const uint32_t col_saida = desl_y + row_n_rel;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t r_loc = uint32_t(2 * i) + metade;
        const uint32_t m_abs = base_m + r_loc;
        if (m_abs < m_real) {
            float val = acc[i] + lds_red[r_loc * PASSO_RED + wn + lane16];
            uint16_t* destino = Y + uint64_t(m_abs) * uint64_t(passo_y) + col_saida;
            if (acumular) val += bf16_para_f32_g15(*destino);
            *destino = f32_para_bf16_g15(val);
        }
    }
}

/**
 * GEMM WMMA RDNA 3.5 `BM ∈ {32, 64}, BN = 32, BK = 128` (`8` ondas `wave32`) dedicado e `100%` em registradores para `B`
 * (`0 B` de `lds_w`, `1,0×` leitura de pesos) em matrizes `BF16Denso` (`conv_proj` e `seletor_h_proj` do `DFlash2` em
 * lote `B = 2..4`, `17 <= M <= 64`) com `lds_x_u4[2][BM][16]` double-buffered e swizzle XOR sem conflitos de banco.
 *
 * @tparam BM altura do ladrilho de linhas `M` (`32u` para `17..32`, `64u` para `33..64`)
 * @param mat matriz residente em `FormatoMatrizGlimmer15::BF16Denso`
 * @param X `[M, passo_x]` BF16 ativações de entrada (`16 B` alinhado, `passo_x % 8 == 0`)
 * @param Y `[M, passo_y]` BF16 saída
 * @param m_real linhas `M` válidas (`17 .. 64`)
 * @param passo_x stride em elementos BF16 de `X`
 * @param passo_y stride em elementos BF16 de `Y`
 * @param desl_n primeira linha `N` da matriz `mat` (`% 16 == 0`)
 * @param n_fatia quantidade de colunas de saída `N` calculadas (`% 16 == 0`)
 * @param desl_k primeira coluna `K` da redução (`% 128 == 0`)
 * @param k_fatia largura `K` da redução (`% 128 == 0`)
 * @param desl_y deslocamento de coluna em `Y` onde gravar `[0 .. n_fatia)`
 * @param acumular verdadeiro para somar `+=` sobre `Y`
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `((n_fatia + 31) / 32, (m_real + BM - 1) / BM)`, Block: `(256)` (`Split-K2` × `2` grupos `M` × `2`
 *   ladrilhos `N16`), preservando a exata ordem de redução `Split-K2` (`0 ULP`) de `glimmer15_wmma_bf16_denso_m16` com
 *   `0 B/lane` scratch e `0` spill em `gfx1150`, `gfx1151` e `gfx1152`.
 */
template <uint32_t BM>
__global__ __launch_bounds__(256, 4)
inline void glimmer15_wmma_bf16_denso_lote(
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
    static_assert(BM == 32u || BM == 64u, "glimmer15_wmma_bf16_denso_lote requires BM == 32 or BM == 64");
    constexpr uint32_t BK = 128u;
    constexpr uint32_t SUB_M = BM / 32u;
    constexpr uint32_t PASSOS_X = BM / 16u;

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;           // 0..7
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t metade = lane >> 4;        // 0..1

    const uint32_t metade_k = onda >> 2;      // 0 (k+0..63) ou 1 (k+64..127)
    const uint32_t wm_grp = (onda >> 1) & 1u; // 0..1
    const uint32_t wn_tile = onda & 1u;       // 0..1
    const uint32_t wn = wn_tile * 16u;
    const uint32_t sub_ini = metade_k * 4u;

    const uint32_t base_m = blockIdx.y * BM;
    const uint32_t base_n = blockIdx.x * 32u;
    const uint32_t num_passos = k_fatia >> 7;
    if (base_m >= m_real || base_n >= n_fatia || num_passos == 0u) return;

    __shared__ alignas(16) uint4 lds_x_u4[2][BM][16];

    v8f32_g15 acc[SUB_M];
    #pragma unroll
    for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
        acc[sm] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint32_t r_x0 = tid >> 4;           // 0..15
    const uint32_t c_u4 = tid & 15u;          // 0..15 (8 BF16 por uint4 = 128 BF16)
    const uint32_t c_swz = c_u4 ^ ((r_x0 & 7u) << 1);
    const bool onda_ativa = (base_n + wn < n_fatia) && (base_m + wm_grp * SUB_M * 16u < m_real);
    const uint32_t row_n_rel = base_n + wn + lane16;
    const bool w_lane_valida = (row_n_rel < n_fatia);

    const uint16_t* const w_ptr_base =
        reinterpret_cast<const uint16_t*>(mat.dados) +
        uint64_t(w_lane_valida ? (desl_n + row_n_rel) : 0u) * uint64_t(mat.colunas) +
        uint64_t(desl_k + (metade_k * 2u + metade) * 32u);

    auto ler_x_linha = [&](uint32_t px, uint32_t k_off) __attribute__((always_inline)) -> uint4 {
        const uint32_t r = px * 16u + r_x0;
        if (base_m + r < m_real) {
            return *reinterpret_cast<const uint4*>(
                X + uint64_t(base_m + r) * uint64_t(passo_x) + uint64_t(desl_k + k_off + c_u4 * 8u));
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    using v8u32_loc = uint32_t __attribute__((ext_vector_type(8)));
    uint4 cur_w0{0u, 0u, 0u, 0u};
    uint4 cur_w1{0u, 0u, 0u, 0u};
    uint4 cur_w2{0u, 0u, 0u, 0u};
    uint4 cur_w3{0u, 0u, 0u, 0u};
    {
        lds_x_u4[0][0u + r_x0][c_swz] = ler_x_linha(0u, 0u);
        lds_x_u4[0][16u + r_x0][c_swz] = ler_x_linha(1u, 0u);
        if constexpr (PASSOS_X > 2u) {
            lds_x_u4[0][32u + r_x0][c_swz] = ler_x_linha(2u, 0u);
            lds_x_u4[0][48u + r_x0][c_swz] = ler_x_linha(3u, 0u);
        }
        if (w_lane_valida) {
            cur_w0 = *reinterpret_cast<const uint4*>(w_ptr_base + 0u);
            cur_w1 = *reinterpret_cast<const uint4*>(w_ptr_base + 8u);
            cur_w2 = *reinterpret_cast<const uint4*>(w_ptr_base + 16u);
            cur_w3 = *reinterpret_cast<const uint4*>(w_ptr_base + 24u);
        }
    }
    barreira_lds_g15();

    const uint32_t swz_l16 = (lane16 & 7u) << 1;

    #pragma unroll 1
    for (uint32_t p = 0u; p < num_passos; ++p) {
        const uint32_t slot_x = p & 1u;
        const uint32_t k_nxt = (p + 1u) * BK;
        const bool tem_prox = (p + 1u < num_passos);

        uint4 nxt_xv0{0u, 0u, 0u, 0u};
        uint4 nxt_xv1{0u, 0u, 0u, 0u};
        uint4 nxt_xv2{0u, 0u, 0u, 0u};
        uint4 nxt_xv3{0u, 0u, 0u, 0u};
        uint4 nxt_w0{0u, 0u, 0u, 0u};
        uint4 nxt_w1{0u, 0u, 0u, 0u};
        uint4 nxt_w2{0u, 0u, 0u, 0u};
        uint4 nxt_w3{0u, 0u, 0u, 0u};
        if (tem_prox) {
            nxt_xv0 = ler_x_linha(0u, k_nxt);
            nxt_xv1 = ler_x_linha(1u, k_nxt);
            if constexpr (PASSOS_X > 2u) {
                nxt_xv2 = ler_x_linha(2u, k_nxt);
                nxt_xv3 = ler_x_linha(3u, k_nxt);
            }
            if (w_lane_valida) {
                nxt_w0 = *reinterpret_cast<const uint4*>(w_ptr_base + k_nxt + 0u);
                nxt_w1 = *reinterpret_cast<const uint4*>(w_ptr_base + k_nxt + 8u);
                nxt_w2 = *reinterpret_cast<const uint4*>(w_ptr_base + k_nxt + 16u);
                nxt_w3 = *reinterpret_cast<const uint4*>(w_ptr_base + k_nxt + 24u);
            }
        }

        if (onda_ativa) {
            const v8u32_loc meu_lo = {
                cur_w0.x, cur_w0.y, cur_w0.z, cur_w0.w,
                cur_w1.x, cur_w1.y, cur_w1.z, cur_w1.w
            };
            const v8u32_loc meu_hi = {
                cur_w2.x, cur_w2.y, cur_w2.z, cur_w2.w,
                cur_w3.x, cur_w3.y, cur_w3.z, cur_w3.w
            };
            const v8u32_loc perm_lo = {
                __builtin_amdgcn_permlanex16(meu_lo[0], meu_lo[0], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_lo[1], meu_lo[1], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_lo[2], meu_lo[2], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_lo[3], meu_lo[3], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_lo[4], meu_lo[4], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_lo[5], meu_lo[5], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_lo[6], meu_lo[6], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_lo[7], meu_lo[7], 0x76543210u, 0xfedcba98u, false, false)
            };
            const v8u32_loc perm_hi = {
                __builtin_amdgcn_permlanex16(meu_hi[0], meu_hi[0], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_hi[1], meu_hi[1], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_hi[2], meu_hi[2], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_hi[3], meu_hi[3], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_hi[4], meu_hi[4], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_hi[5], meu_hi[5], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_hi[6], meu_hi[6], 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(meu_hi[7], meu_hi[7], 0x76543210u, 0xfedcba98u, false, false)
            };

            #pragma unroll
            for (uint32_t par = 0u; par < 2u; ++par) {
                const v16bf16_g15 fb_lo = __builtin_bit_cast(v16bf16_g15, (metade == par) ? meu_lo : perm_lo);
                const v16bf16_g15 fb_hi = __builtin_bit_cast(v16bf16_g15, (metade == par) ? meu_hi : perm_hi);
                const uint32_t sb_lo = sub_ini + par * 2u + 0u;
                const uint32_t sb_hi = sub_ini + par * 2u + 1u;

                #pragma unroll
                for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
                    const uint32_t lin = (wm_grp * SUB_M + sm) * 16u + lane16;
                    const uint4 a_lo0 = lds_x_u4[slot_x][lin][(sb_lo * 2u + 0u) ^ swz_l16];
                    const uint4 a_lo1 = lds_x_u4[slot_x][lin][(sb_lo * 2u + 1u) ^ swz_l16];
                    const v8u32_loc va_lo = {a_lo0.x, a_lo0.y, a_lo0.z, a_lo0.w, a_lo1.x, a_lo1.y, a_lo1.z, a_lo1.w};
                    const uint4 a_hi0 = lds_x_u4[slot_x][lin][(sb_hi * 2u + 0u) ^ swz_l16];
                    const uint4 a_hi1 = lds_x_u4[slot_x][lin][(sb_hi * 2u + 1u) ^ swz_l16];
                    const v8u32_loc va_hi = {a_hi0.x, a_hi0.y, a_hi0.z, a_hi0.w, a_hi1.x, a_hi1.y, a_hi1.z, a_hi1.w};
                    acc[sm] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                        __builtin_bit_cast(v16bf16_g15, va_lo), fb_lo, acc[sm]);
                    acc[sm] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                        __builtin_bit_cast(v16bf16_g15, va_hi), fb_hi, acc[sm]);
                }
            }
        }

        if (tem_prox) {
            lds_x_u4[slot_x ^ 1u][0u + r_x0][c_swz] = nxt_xv0;
            lds_x_u4[slot_x ^ 1u][16u + r_x0][c_swz] = nxt_xv1;
            if constexpr (PASSOS_X > 2u) {
                lds_x_u4[slot_x ^ 1u][32u + r_x0][c_swz] = nxt_xv2;
                lds_x_u4[slot_x ^ 1u][48u + r_x0][c_swz] = nxt_xv3;
            }
            cur_w0 = nxt_w0;
            cur_w1 = nxt_w1;
            cur_w2 = nxt_w2;
            cur_w3 = nxt_w3;
            barreira_lds_g15();
        }
    }
    barreira_lds_g15();

    constexpr uint32_t PASSO_RED = 36u;
    float* const lds_red = reinterpret_cast<float*>(&lds_x_u4[0][0][0]);
    if (metade_k == 1u) {
        #pragma unroll
        for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
            const uint32_t m_tile = (wm_grp * SUB_M + sm) * 16u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t r_loc = m_tile + uint32_t(2 * i) + metade;
                lds_red[r_loc * PASSO_RED + wn + lane16] = acc[sm][i];
            }
        }
    }
    barreira_lds_g15();

    if (metade_k != 0u || row_n_rel >= n_fatia) return;
    const uint32_t col_saida = desl_y + row_n_rel;

    #pragma unroll
    for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
        const uint32_t m_tile = (wm_grp * SUB_M + sm) * 16u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t r_loc = m_tile + uint32_t(2 * i) + metade;
            const uint32_t m_abs = base_m + r_loc;
            if (m_abs < m_real) {
                float val = acc[sm][i] + lds_red[r_loc * PASSO_RED + wn + lane16];
                uint16_t* destino = Y + uint64_t(m_abs) * uint64_t(passo_y) + col_saida;
                if (acumular) val += bf16_para_f32_g15(*destino);
                *destino = f32_para_bf16_g15(val);
            }
        }
    }
}

/**
 * GEMM WMMA RDNA 3.5 `BM = 16, BN = 64, BK = 128` dedicado e `100%` em registradores para `B` (`0 B` de `lds_w`) em
 * matrizes `FractionalQ4G256` `W4A16 BF16` (`DFlash2 T = 16`, `2 <= M <= 16`) com `lds_x[2][16][136]` double-buffered
 * (`8.704 B <= 16 KiB` -> `4` CTAs/WGP = `80` CTAs simultâneos) e apenas `1` barreira LDS por passo `BK = 128`.
 *
 * @param mat matriz residente em `FormatoMatrizGlimmer15::FractionalQ4G256` (`FLAG_MATRIZ_G15_W4A16_BF16`)
 * @param X `[M, passo_x]` BF16 ativações de entrada
 * @param Y `[M, passo_y]` BF16 saída
 * @param m_real linhas `M` válidas (`2 .. 16`)
 * @param passo_x stride em elementos BF16 de `X`
 * @param passo_y stride em elementos BF16 de `Y`
 * @param desl_n primeira linha `N` da matriz `mat` (`% 16 == 0`)
 * @param n_fatia quantidade de colunas de saída `N` calculadas (`% 16 == 0`)
 * @param desl_k primeira coluna `K` da redução (`% 256 == 0`)
 * @param k_fatia largura `K` da redução (`% 256 == 0`)
 * @param desl_y deslocamento de coluna em `Y` onde gravar `[0 .. n_fatia)`
 * @param acumular verdadeiro para somar `+=` sobre `Y`
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Cada `wave32` lê `512 B` contíguos (`2` blocos `N16×K32Split16`) direto em registradores, decodifica com
 *   `TabPermFQ4BF16G15` (`1×` por `gs = 256`), permuta metades via `v_permlanex16_b32` e acumula na exata ordem
 *   `s = 0, 1, 2, 3` + `Split-K2` (`0 ULP` bit a bit idêntico a `glimmer15_wmma_denso_m16_bn64_bk128`, `0` spill).
 */
__global__ __launch_bounds__(256, 4)
inline void glimmer15_wmma_fq4_w4a16_bf16_m16(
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
    constexpr uint32_t BK = 128u;
    constexpr uint32_t PASSO_K = 136u;

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t metade = lane >> 4;

    const uint32_t metade_k = onda >> 2;
    const uint32_t wn_tile = onda & 3u;
    const uint32_t wn = wn_tile * 16u;
    const uint32_t sub_ini = metade_k * 4u;

    const uint32_t base_m = blockIdx.y * 16u;
    const uint32_t base_n = blockIdx.x * 64u;
    const uint32_t num_grupos = k_fatia >> 8;
    if (base_m >= m_real || base_n >= n_fatia || num_grupos == 0u) return;

    __shared__ alignas(16) uint16_t lds_x[2][16][PASSO_K];  // 8.704 B <= 16 KiB (reaproveitado em Split-K2 no epílogo)

    v8f32_g15 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t r_x = tid >> 4;
    const uint32_t c_x = (tid & 15u) * 8u;
    const bool x_valido = (base_m + r_x < m_real);
    const bool onda_ativa = (base_n + wn < n_fatia);

    const uint16_t* const x_ptr_base = X + uint64_t(x_valido ? (base_m + r_x) : 0u) * passo_x + desl_k + c_x;
    const size_t blocos_k32_mat = size_t(mat.colunas >> 5);
    const size_t grupos_mat = size_t(mat.colunas >> 8);
    const uint32_t bn16_abs = ((desl_n + base_n) >> 4) + wn_tile;
    const uint32_t tk32_onda = metade_k * 2u + metade;
    const uint4* const base_w_onda =
        reinterpret_cast<const uint4*>(mat.dados) +
        (size_t(bn16_abs) * blocos_k32_mat + size_t(desl_k >> 5) + size_t(tk32_onda)) * 16u + size_t(lane16);
    const uint32_t* const base_so_onda =
        mat.escalas_so_f16x2 + size_t(desl_n + base_n + wn + lane16) * grupos_mat + size_t(desl_k >> 8);

    const uint4 xv_ini = x_valido ? *reinterpret_cast<const uint4*>(x_ptr_base) : make_uint4(0u, 0u, 0u, 0u);
    uint4 pk_reg = onda_ativa ? base_w_onda[0] : make_uint4(0u, 0u, 0u, 0u);
    uint32_t so_reg = onda_ativa ? base_so_onda[0] : 0u;
    *reinterpret_cast<uint4*>(&lds_x[0][r_x][c_x]) = xv_ini;
    barreira_lds_g15();

    #pragma unroll 1
    for (uint32_t g = 0u; g < num_grupos; ++g) {
        const TabPermFQ4BF16G15 tab = onda_ativa ? montar_tabela_fq4_bf16_g15(so_reg) : TabPermFQ4BF16G15{};
        #pragma unroll
        for (uint32_t sub128 = 0u; sub128 < 2u; ++sub128) {
            const uint32_t slot_x = sub128;
            const uint32_t k_cur = (g << 8) + sub128 * BK;
            const uint32_t k_nxt = k_cur + BK;
            const bool tem_prox = (k_nxt < k_fatia);

            uint4 nxt_xv{0u, 0u, 0u, 0u};
            uint4 nxt_pk{0u, 0u, 0u, 0u};
            uint32_t nxt_so = 0u;
            if (tem_prox) {
                nxt_xv = x_valido ? *reinterpret_cast<const uint4*>(x_ptr_base + k_nxt) : make_uint4(0u, 0u, 0u, 0u);
                nxt_pk = onda_ativa ? base_w_onda[size_t(k_nxt >> 5) * 16u] : make_uint4(0u, 0u, 0u, 0u);
                if (sub128 == 1u) {
                    nxt_so = onda_ativa ? base_so_onda[g + 1u] : 0u;
                }
            }

            if (onda_ativa) {
                uint4 w_bf16[4];
                decodificar_32_fq4_tab_bf16_g15(pk_reg, tab, w_bf16);
                const uint32_t meu_lo[8] = {
                    w_bf16[0].x, w_bf16[0].y, w_bf16[0].z, w_bf16[0].w,
                    w_bf16[1].x, w_bf16[1].y, w_bf16[1].z, w_bf16[1].w
                };
                const uint32_t meu_hi[8] = {
                    w_bf16[2].x, w_bf16[2].y, w_bf16[2].z, w_bf16[2].w,
                    w_bf16[3].x, w_bf16[3].y, w_bf16[3].z, w_bf16[3].w
                };

                #pragma unroll
                for (uint32_t par = 0u; par < 2u; ++par) {
                    uint32_t d_lo[8];
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        const uint32_t ml = meu_lo[w];
                        const uint32_t ol = __builtin_amdgcn_permlanex16(
                            ml, ml, 0x76543210u, 0xfedcba98u, false, false);
                        d_lo[w] = (metade == par) ? ml : ol;
                    }
                    const v16bf16_g15 fa_lo = fragmento_lds_g15(
                        &lds_x[slot_x][0][0], lane16, (sub_ini + par * 2u + 0u) * 16u, PASSO_K);
                    const v16bf16_g15 fb_lo = __builtin_bit_cast(v16bf16_g15, d_lo);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa_lo, fb_lo, acc);

                    uint32_t d_hi[8];
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        const uint32_t mh = meu_hi[w];
                        const uint32_t oh = __builtin_amdgcn_permlanex16(
                            mh, mh, 0x76543210u, 0xfedcba98u, false, false);
                        d_hi[w] = (metade == par) ? mh : oh;
                    }
                    const v16bf16_g15 fa_hi = fragmento_lds_g15(
                        &lds_x[slot_x][0][0], lane16, (sub_ini + par * 2u + 1u) * 16u, PASSO_K);
                    const v16bf16_g15 fb_hi = __builtin_bit_cast(v16bf16_g15, d_hi);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa_hi, fb_hi, acc);
                }
            }

            if (tem_prox) {
                *reinterpret_cast<uint4*>(&lds_x[slot_x ^ 1u][r_x][c_x]) = nxt_xv;
                pk_reg = nxt_pk;
                if (sub128 == 1u) {
                    so_reg = nxt_so;
                }
                barreira_lds_g15();
            }
        }
    }
    barreira_lds_g15();

    constexpr uint32_t PASSO_RED = 68u;
    float* const lds_red = reinterpret_cast<float*>(&lds_x[0][0][0]);
    if (metade_k == 1u) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t r_loc = uint32_t(2 * i) + metade;
            lds_red[r_loc * PASSO_RED + wn + lane16] = acc[i];
        }
    }
    barreira_lds_g15();

    if (metade_k != 0u) return;
    const uint32_t n_rel_lane = base_n + wn + lane16;
    if (n_rel_lane >= n_fatia) return;
    const uint32_t col_saida = desl_y + n_rel_lane;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t r_loc = uint32_t(2 * i) + metade;
        const uint32_t m_abs = base_m + r_loc;
        if (m_abs < m_real) {
            float val = acc[i] + lds_red[r_loc * PASSO_RED + wn + lane16];
            uint16_t* destino = Y + uint64_t(m_abs) * passo_y + col_saida;
            if (acumular) val += bf16_para_f32_g15(*destino);
            *destino = f32_para_bf16_g15(val);
        }
    }
}

/**
 * GEMM WMMA RDNA 3.5 `BM ∈ {32, 64}, BN = 32, BK = 128` (`8` ondas `wave32`) dedicado e `100%` em registradores para `B`
 * (`0 B` de `lds_w`, `1,0×` leitura de pesos) em matrizes `FractionalQ4G256` `W4A16 BF16` (`DFlash2` em lote `B = 2..4`,
 * `17 <= M <= 64`) com `lds_x_u4[2][BM][16]` double-buffered e swizzle XOR sem conflitos de banco.
 *
 * @tparam BM altura do ladrilho de linhas `M` (`32u` para `17..32`, `64u` para `33..64`)
 * @param mat matriz residente em `FormatoMatrizGlimmer15::FractionalQ4G256` (`FLAG_MATRIZ_G15_W4A16_BF16`)
 * @param X `[M, passo_x]` BF16 ativações de entrada
 * @param Y `[M, passo_y]` BF16 saída
 * @param m_real linhas `M` válidas (`17 .. 64`)
 * @param passo_x stride em elementos BF16 de `X`
 * @param passo_y stride em elementos BF16 de `Y`
 * @param desl_n primeira linha `N` da matriz `mat` (`% 16 == 0`)
 * @param n_fatia quantidade de colunas de saída `N` calculadas (`% 16 == 0`)
 * @param desl_k primeira coluna `K` da redução (`% 256 == 0`)
 * @param k_fatia largura `K` da redução (`% 256 == 0`)
 * @param desl_y deslocamento de coluna em `Y` onde gravar `[0 .. n_fatia)`
 * @param acumular verdadeiro para somar `+=` sobre `Y`
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `((n_fatia + 31) / 32, (m_real + BM - 1) / BM)`, Block: `(256)` (`Split-K2` × `2` grupos `M` × `2`
 *   ladrilhos `N16`), decodificando `B` via `TabPermFQ4BF16G15` + `v_permlanex16_b32` uma única vez para ambos os
 *   sub-ladrilhos `M` com paridade `0 ULP` frente a `glimmer15_wmma_fq4_w4a16_bf16_m16` e `0` spill nas 3 ISAs.
 */
template <uint32_t BM>
__global__ __launch_bounds__(256, 4)
inline void glimmer15_wmma_fq4_w4a16_bf16_lote(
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
    static_assert(BM == 32u || BM == 64u, "glimmer15_wmma_fq4_w4a16_bf16_lote requires BM == 32 or BM == 64");
    constexpr uint32_t BK = 128u;
    constexpr uint32_t SUB_M = BM / 32u;
    constexpr uint32_t PASSOS_X = BM / 16u;

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t metade = lane >> 4;

    const uint32_t metade_k = onda >> 2;
    const uint32_t wm_grp = (onda >> 1) & 1u;
    const uint32_t wn_tile = onda & 1u;
    const uint32_t wn = wn_tile * 16u;
    const uint32_t sub_ini = metade_k * 4u;

    const uint32_t base_m = blockIdx.y * BM;
    const uint32_t base_n = blockIdx.x * 32u;
    const uint32_t num_grupos = k_fatia >> 8;
    if (base_m >= m_real || base_n >= n_fatia || num_grupos == 0u) return;

    __shared__ alignas(16) uint4 lds_x_u4[2][BM][16];

    v8f32_g15 acc[SUB_M];
    #pragma unroll
    for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
        acc[sm] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint32_t r_x0 = tid >> 4;
    const uint32_t c_u4 = tid & 15u;
    const uint32_t c_swz = c_u4 ^ ((r_x0 & 7u) << 1);
    const bool onda_n_valida = (base_n + wn < n_fatia);
    const bool onda_ativa = onda_n_valida && (base_m + wm_grp * SUB_M * 16u < m_real);

    const size_t blocos_k32_mat = size_t(mat.colunas >> 5);
    const size_t grupos_mat = size_t(mat.colunas >> 8);
    const uint32_t bn16_abs = ((desl_n + base_n) >> 4) + wn_tile;
    const uint32_t tk32_onda = metade_k * 2u + metade;
    const uint4* const base_w_onda =
        reinterpret_cast<const uint4*>(mat.dados) +
        (size_t(bn16_abs) * blocos_k32_mat + size_t(desl_k >> 5) + size_t(tk32_onda)) * 16u + size_t(lane16);
    const uint32_t* const base_so_onda =
        mat.escalas_so_f16x2 + size_t(desl_n + base_n + wn + lane16) * grupos_mat + size_t(desl_k >> 8);

    auto ler_x_linha = [&](uint32_t px, uint32_t k_off) __attribute__((always_inline)) -> uint4 {
        const uint32_t r = px * 16u + r_x0;
        if (base_m + r < m_real) {
            return *reinterpret_cast<const uint4*>(
                X + uint64_t(base_m + r) * uint64_t(passo_x) + uint64_t(desl_k + k_off + c_u4 * 8u));
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    using v8u32_loc = uint32_t __attribute__((ext_vector_type(8)));
    uint4 pk_reg = onda_n_valida ? base_w_onda[0] : make_uint4(0u, 0u, 0u, 0u);
    uint32_t so_reg = (onda_n_valida && (base_n + wn + lane16 < n_fatia)) ? base_so_onda[0] : 0u;
    {
        lds_x_u4[0][0u + r_x0][c_swz] = ler_x_linha(0u, 0u);
        lds_x_u4[0][16u + r_x0][c_swz] = ler_x_linha(1u, 0u);
        if constexpr (PASSOS_X > 2u) {
            lds_x_u4[0][32u + r_x0][c_swz] = ler_x_linha(2u, 0u);
            lds_x_u4[0][48u + r_x0][c_swz] = ler_x_linha(3u, 0u);
        }
    }
    barreira_lds_g15();

    const uint32_t swz_l16 = (lane16 & 7u) << 1;

    #pragma unroll 1
    for (uint32_t g = 0u; g < num_grupos; ++g) {
        const TabPermFQ4BF16G15 tab = onda_ativa ? montar_tabela_fq4_bf16_g15(so_reg) : TabPermFQ4BF16G15{};
        #pragma unroll
        for (uint32_t sub128 = 0u; sub128 < 2u; ++sub128) {
            const uint32_t slot_x = sub128;
            const uint32_t k_cur = (g << 8) + sub128 * BK;
            const uint32_t k_nxt = k_cur + BK;
            const bool tem_prox = (k_nxt < k_fatia);

            uint4 nxt_xv0{0u, 0u, 0u, 0u};
            uint4 nxt_xv1{0u, 0u, 0u, 0u};
            uint4 nxt_xv2{0u, 0u, 0u, 0u};
            uint4 nxt_xv3{0u, 0u, 0u, 0u};
            uint4 nxt_pk{0u, 0u, 0u, 0u};
            uint32_t nxt_so = 0u;
            if (tem_prox) {
                nxt_xv0 = ler_x_linha(0u, k_nxt);
                nxt_xv1 = ler_x_linha(1u, k_nxt);
                if constexpr (PASSOS_X > 2u) {
                    nxt_xv2 = ler_x_linha(2u, k_nxt);
                    nxt_xv3 = ler_x_linha(3u, k_nxt);
                }
                nxt_pk = onda_n_valida ? base_w_onda[size_t(k_nxt >> 5) * 16u] : make_uint4(0u, 0u, 0u, 0u);
                if (sub128 == 1u && onda_n_valida && (base_n + wn + lane16 < n_fatia)) {
                    nxt_so = base_so_onda[g + 1u];
                }
            }

            if (onda_ativa) {
                uint4 w_bf16[4];
                decodificar_32_fq4_tab_bf16_g15(pk_reg, tab, w_bf16);
                const v8u32_loc meu_lo = {
                    w_bf16[0].x, w_bf16[0].y, w_bf16[0].z, w_bf16[0].w,
                    w_bf16[1].x, w_bf16[1].y, w_bf16[1].z, w_bf16[1].w
                };
                const v8u32_loc meu_hi = {
                    w_bf16[2].x, w_bf16[2].y, w_bf16[2].z, w_bf16[2].w,
                    w_bf16[3].x, w_bf16[3].y, w_bf16[3].z, w_bf16[3].w
                };
                const v8u32_loc perm_lo = {
                    __builtin_amdgcn_permlanex16(meu_lo[0], meu_lo[0], 0x76543210u, 0xfedcba98u, false, false),
                    __builtin_amdgcn_permlanex16(meu_lo[1], meu_lo[1], 0x76543210u, 0xfedcba98u, false, false),
                    __builtin_amdgcn_permlanex16(meu_lo[2], meu_lo[2], 0x76543210u, 0xfedcba98u, false, false),
                    __builtin_amdgcn_permlanex16(meu_lo[3], meu_lo[3], 0x76543210u, 0xfedcba98u, false, false),
                    __builtin_amdgcn_permlanex16(meu_lo[4], meu_lo[4], 0x76543210u, 0xfedcba98u, false, false),
                    __builtin_amdgcn_permlanex16(meu_lo[5], meu_lo[5], 0x76543210u, 0xfedcba98u, false, false),
                    __builtin_amdgcn_permlanex16(meu_lo[6], meu_lo[6], 0x76543210u, 0xfedcba98u, false, false),
                    __builtin_amdgcn_permlanex16(meu_lo[7], meu_lo[7], 0x76543210u, 0xfedcba98u, false, false)
                };
                const v8u32_loc perm_hi = {
                    __builtin_amdgcn_permlanex16(meu_hi[0], meu_hi[0], 0x76543210u, 0xfedcba98u, false, false),
                    __builtin_amdgcn_permlanex16(meu_hi[1], meu_hi[1], 0x76543210u, 0xfedcba98u, false, false),
                    __builtin_amdgcn_permlanex16(meu_hi[2], meu_hi[2], 0x76543210u, 0xfedcba98u, false, false),
                    __builtin_amdgcn_permlanex16(meu_hi[3], meu_hi[3], 0x76543210u, 0xfedcba98u, false, false),
                    __builtin_amdgcn_permlanex16(meu_hi[4], meu_hi[4], 0x76543210u, 0xfedcba98u, false, false),
                    __builtin_amdgcn_permlanex16(meu_hi[5], meu_hi[5], 0x76543210u, 0xfedcba98u, false, false),
                    __builtin_amdgcn_permlanex16(meu_hi[6], meu_hi[6], 0x76543210u, 0xfedcba98u, false, false),
                    __builtin_amdgcn_permlanex16(meu_hi[7], meu_hi[7], 0x76543210u, 0xfedcba98u, false, false)
                };

                #pragma unroll
                for (uint32_t par = 0u; par < 2u; ++par) {
                    const v16bf16_g15 fb_lo = __builtin_bit_cast(v16bf16_g15, (metade == par) ? meu_lo : perm_lo);
                    const v16bf16_g15 fb_hi = __builtin_bit_cast(v16bf16_g15, (metade == par) ? meu_hi : perm_hi);
                    const uint32_t sb_lo = sub_ini + par * 2u + 0u;
                    const uint32_t sb_hi = sub_ini + par * 2u + 1u;

                    #pragma unroll
                    for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
                        const uint32_t lin = (wm_grp * SUB_M + sm) * 16u + lane16;
                        const uint4 a_lo0 = lds_x_u4[slot_x][lin][(sb_lo * 2u + 0u) ^ swz_l16];
                        const uint4 a_lo1 = lds_x_u4[slot_x][lin][(sb_lo * 2u + 1u) ^ swz_l16];
                        const v8u32_loc va_lo = {a_lo0.x, a_lo0.y, a_lo0.z, a_lo0.w, a_lo1.x, a_lo1.y, a_lo1.z, a_lo1.w};
                        const uint4 a_hi0 = lds_x_u4[slot_x][lin][(sb_hi * 2u + 0u) ^ swz_l16];
                        const uint4 a_hi1 = lds_x_u4[slot_x][lin][(sb_hi * 2u + 1u) ^ swz_l16];
                        const v8u32_loc va_hi = {a_hi0.x, a_hi0.y, a_hi0.z, a_hi0.w, a_hi1.x, a_hi1.y, a_hi1.z, a_hi1.w};
                        acc[sm] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                            __builtin_bit_cast(v16bf16_g15, va_lo), fb_lo, acc[sm]);
                        acc[sm] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                            __builtin_bit_cast(v16bf16_g15, va_hi), fb_hi, acc[sm]);
                    }
                }
            }

            if (tem_prox) {
                lds_x_u4[slot_x ^ 1u][0u + r_x0][c_swz] = nxt_xv0;
                lds_x_u4[slot_x ^ 1u][16u + r_x0][c_swz] = nxt_xv1;
                if constexpr (PASSOS_X > 2u) {
                    lds_x_u4[slot_x ^ 1u][32u + r_x0][c_swz] = nxt_xv2;
                    lds_x_u4[slot_x ^ 1u][48u + r_x0][c_swz] = nxt_xv3;
                }
                pk_reg = nxt_pk;
                if (sub128 == 1u) {
                    so_reg = nxt_so;
                }
                barreira_lds_g15();
            }
        }
    }
    barreira_lds_g15();

    constexpr uint32_t PASSO_RED = 36u;
    float* const lds_red = reinterpret_cast<float*>(&lds_x_u4[0][0][0]);
    if (metade_k == 1u) {
        #pragma unroll
        for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
            const uint32_t m_tile = (wm_grp * SUB_M + sm) * 16u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t r_loc = m_tile + uint32_t(2 * i) + metade;
                lds_red[r_loc * PASSO_RED + wn + lane16] = acc[sm][i];
            }
        }
    }
    barreira_lds_g15();

    if (metade_k != 0u) return;
    const uint32_t n_rel_lane = base_n + wn + lane16;
    if (n_rel_lane >= n_fatia) return;
    const uint32_t col_saida = desl_y + n_rel_lane;

    #pragma unroll
    for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
        const uint32_t m_tile = (wm_grp * SUB_M + sm) * 16u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t r_loc = m_tile + uint32_t(2 * i) + metade;
            const uint32_t m_abs = base_m + r_loc;
            if (m_abs < m_real) {
                float val = acc[sm][i] + lds_red[r_loc * PASSO_RED + wn + lane16];
                uint16_t* destino = Y + uint64_t(m_abs) * uint64_t(passo_y) + col_saida;
                if (acumular) val += bf16_para_f32_g15(*destino);
                *destino = f32_para_bf16_g15(val);
            }
        }
    }
}

/**
 * GEMM WMMA RDNA 3.5 `BM = 32, BN = 64, BK = 64` (`4` ondas `wave32`) com Software Pipelining e `v_perm_b32` para
 * lotes intermediários (`17 <= M <= 192`), suportando fatias arbitrárias em `N` e `K`.
 *
 * @param mat matriz residente `[N, K]`
 * @param X `[M, passo_x]` BF16 ativações de entrada
 * @param Y `[M, passo_y]` BF16 saída
 * @param m_real linhas `M` válidas (`17 .. 192`)
 * @param passo_x stride em elementos BF16 de `X`
 * @param passo_y stride em elementos BF16 de `Y`
 * @param desl_n primeira linha `N` da matriz `mat`
 * @param n_fatia quantidade de colunas de saída `N` calculadas pela GPU
 * @param desl_k primeira coluna `K` da redução (`% 32 == 0`)
 * @param k_fatia largura `K` da redução (`% 16 == 0`, tipicamente `% 64 == 0`)
 * @param desl_y deslocamento de coluna em `Y` onde gravar `[0 .. n_fatia)`
 * @param acumular verdadeiro para somar `+=` sobre `Y` (co-processamento de fatias `K` com a NPU)
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Remapeia o índice linear do CTA para varrer `M` primeiro (compartilhando o ladrilho de pesos `W` na `L2`/MALL
 *   entre todas as faixas `M` simultâneas, `1×` leitura DRAM em `P.fc` de `106 MiB` em vez de `6×`), com `13.824 B` LDS
 *   (`4` CTAs/WGP = `80` CTAs) e `8` instruções WMMA por onda por barreira (`0 B/lane` spill).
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
    constexpr uint32_t BK = 64u;
    constexpr uint32_t PASSO_K = 72u;

    const uint32_t tid = threadIdx.x;        // 0..127
    const uint32_t onda = tid >> 5;          // 0..3
    const uint32_t lane = tid & 31u;         // 0..31
    const uint32_t lane16 = lane & 15u;      // 0..15
    const uint32_t wm_sub = (onda >> 1) * 16u;
    const uint32_t wn_onda = (onda & 1u) * 32u;

    const uint32_t lin_cta = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t base_m = (lin_cta % gridDim.y) * 32u;
    const uint32_t base_n = (lin_cta / gridDim.y) * 64u;
    if (base_m >= m_real || base_n >= n_fatia) return;

    const bool eh_int8 = (mat.formato == FormatoMatrizGlimmer15::INT8PorCanal ||
                          mat.formato == FormatoMatrizGlimmer15::Int8Fixo6bPatch ||
                          mat.formato == FormatoMatrizGlimmer15::BitpackInt8);
    const bool eh_mxfp4 = (mat.formato == FormatoMatrizGlimmer15::MXFP4DeltaE8M0 ||
                           mat.formato == FormatoMatrizGlimmer15::MXFP4Bloco32);
    const bool eh_delta = (mat.formato == FormatoMatrizGlimmer15::MXFP4DeltaE8M0);

    __shared__ alignas(16) uint16_t lds_x[32][PASSO_K];
    __shared__ alignas(16) uint16_t lds_w[64][PASSO_K];

    v8f32_g15 acc[2];
    acc[0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    acc[1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t r_x = tid >> 2;               // 0..31
    const uint32_t c_x = (tid & 3u) * 16u;       // 0, 16, 32, 48
    const bool eh_fq4 = (mat.formato == FormatoMatrizGlimmer15::FractionalQ4G256);
    const uint32_t row_n = eh_fq4 ? (((tid >> 4) & 3u) * 16u + (tid & 15u)) : (tid >> 1);
    const uint32_t meia = eh_fq4 ? (tid >> 6) : (tid & 1u);
    const uint32_t c_w = meia * 32u;             // 0, 32
    const bool onda_ativa = (base_m + wm_sub < m_real) && (base_n + wn_onda < n_fatia);

    const uint32_t k_pipelined_mxfp4 = (eh_mxfp4 && ((desl_k & 31u) == 0u) && ((mat.colunas & 31u) == 0u))
        ? (k_fatia & ~63u)
        : 0u;
    const uint32_t k_pipelined_fq4 = (eh_fq4 && ((desl_k & 255u) == 0u) && ((mat.colunas & 255u) == 0u))
        ? (k_fatia & ~255u)
        : 0u;
    const uint32_t k_pipelined = (k_pipelined_fq4 != 0u) ? k_pipelined_fq4 : k_pipelined_mxfp4;

    if (k_pipelined_fq4 > 0u) {
        const bool x_valido = (base_m + r_x < m_real);
        const bool w_valido = (base_n + row_n < n_fatia);
        const uint16_t* const x_ptr_base = X + uint64_t(x_valido ? (base_m + r_x) : 0u) * passo_x + desl_k + c_x;
        const size_t blocos_k32_mat = size_t(mat.colunas >> 5);
        const size_t grupos_mat = size_t(mat.colunas >> 8);
        const uint32_t bn16_abs = ((desl_n + base_n) >> 4) + ((tid >> 4) & 3u);
        const uint32_t l16_w = tid & 15u;
        const uint4* const base_w =
            reinterpret_cast<const uint4*>(mat.dados) +
            (size_t(bn16_abs) * blocos_k32_mat + size_t(desl_k >> 5) + size_t(meia)) * 16u + size_t(l16_w);
        const uint32_t* const base_so =
            mat.escalas_so_f16x2 + size_t(desl_n + base_n + row_n) * grupos_mat + size_t(desl_k >> 8);

        v4u32_g15 xv_reg0 = x_valido ? reinterpret_cast<const v4u32_g15*>(x_ptr_base)[0] : v4u32_g15{0u, 0u, 0u, 0u};
        v4u32_g15 xv_reg1 = x_valido ? reinterpret_cast<const v4u32_g15*>(x_ptr_base)[1] : v4u32_g15{0u, 0u, 0u, 0u};
        uint4 pk_reg = w_valido ? base_w[0] : make_uint4(0u, 0u, 0u, 0u);
        uint32_t so_reg = w_valido ? base_so[0] : 0u;

        #pragma unroll 1
        for (uint32_t k0 = 0u; k0 < k_pipelined_fq4; k0 += 256u) {
            const TabPermFQ4BF16G15 tab = montar_tabela_fq4_bf16_g15(so_reg);
            #pragma unroll
            for (uint32_t sub64 = 0u; sub64 < 4u; ++sub64) {
                const uint32_t k_cur = k0 + sub64 * BK;
                v4u32_g15* dst_x = reinterpret_cast<v4u32_g15*>(&lds_x[r_x][c_x]);
                dst_x[0] = xv_reg0;
                dst_x[1] = xv_reg1;

                uint4 w_bf16[4];
                if (w_valido) {
                    decodificar_32_fq4_tab_bf16_g15(pk_reg, tab, w_bf16);
                } else {
                    #pragma unroll
                    for (int d = 0; d < 4; ++d) w_bf16[d] = make_uint4(0u, 0u, 0u, 0u);
                }
                uint4* dst_w = reinterpret_cast<uint4*>(&lds_w[row_n][c_w]);
                #pragma unroll
                for (int d = 0; d < 4; ++d) dst_w[d] = w_bf16[d];

                barreira_lds_g15();

                const uint32_t k_nxt = k_cur + BK;
                if (k_nxt < k_pipelined_fq4) {
                    if (x_valido) {
                        const v4u32_g15* src_x = reinterpret_cast<const v4u32_g15*>(x_ptr_base + k_nxt);
                        xv_reg0 = src_x[0];
                        xv_reg1 = src_x[1];
                    }
                    pk_reg = w_valido ? base_w[size_t(k_nxt >> 5) * 16u] : make_uint4(0u, 0u, 0u, 0u);
                    if (sub64 == 3u) {
                        so_reg = w_valido ? base_so[k_nxt >> 8] : 0u;
                    }
                }

                if (onda_ativa) {
                    #pragma unroll
                    for (uint32_t sub = 0u; sub < 4u; ++sub) {
                        const uint32_t col_sub = sub * 16u;
                        const v16bf16_g15 frag_a  = fragmento_lds_g15(&lds_x[0][0], wm_sub + lane16, col_sub, PASSO_K);
                        const v16bf16_g15 frag_b0 = fragmento_lds_g15(&lds_w[0][0], wn_onda + lane16, col_sub, PASSO_K);
                        const v16bf16_g15 frag_b1 = fragmento_lds_g15(&lds_w[0][0], wn_onda + 16u + lane16, col_sub, PASSO_K);
                        acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(frag_a, frag_b0, acc[0]);
                        acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(frag_a, frag_b1, acc[1]);
                    }
                }
                if (k_nxt < k_pipelined_fq4) {
                    barreira_lds_g15();
                }
            }
        }
    } else if (k_pipelined_mxfp4 > 0u) {
        const uint32_t m_clamp = (base_m + r_x < m_real) ? (base_m + r_x) : (m_real - 1u);
        const uint32_t lw = desl_n + ((base_n + row_n < n_fatia) ? (base_n + row_n) : (n_fatia - 1u));
        const uint16_t* const x_ptr_base = X + uint64_t(m_clamp) * passo_x + desl_k + c_x;
        const uint4* const dados_u4 = reinterpret_cast<const uint4*>(mat.dados);
        const uint32_t base_g = uint32_t((uint64_t(lw) * uint64_t(mat.colunas) + uint64_t(desl_k)) >> 5) + meia;

        const uint32_t num_sb_delta = eh_delta ? reinterpret_cast<const uint32_t*>(mat.escalas_e8m0)[2] : 0u;
        const uint32_t* const delta_cab_u32 = reinterpret_cast<const uint32_t*>(mat.escalas_e8m0 + 16u);
        const uint32_t* const delta_b0_u32 = reinterpret_cast<const uint32_t*>(
            mat.escalas_e8m0 + 16u + size_t(num_sb_delta) * 8u);

        v4u32_g15 xv_reg0;
        v4u32_g15 xv_reg1;
        v4u32_g15 pk_reg;
        PrefetchEscalaMXFP4G15 pf_esc;

        auto pedir_mxfp4 = [&](uint32_t k_off) __attribute__((always_inline)) {
            const v4u32_g15* src_x = reinterpret_cast<const v4u32_g15*>(x_ptr_base + k_off);
            xv_reg0 = src_x[0];
            xv_reg1 = src_x[1];
            const uint32_t idx_g = base_g + (k_off >> 5);
            pk_reg = reinterpret_cast<const v4u32_g15*>(dados_u4)[idx_g];
            pf_esc = pedir_escala_mxfp4_g15(eh_delta, mat.escalas_e8m0, delta_cab_u32, delta_b0_u32, idx_g);
        };

        pedir_mxfp4(0u);
        for (uint32_t k0 = 0u; k0 < k_pipelined; k0 += BK) {
            v4u32_g15* dst_x = reinterpret_cast<v4u32_g15*>(&lds_x[r_x][c_x]);
            dst_x[0] = xv_reg0;
            dst_x[1] = xv_reg1;

            const uint32_t idx_g_atual = base_g + (k0 >> 5);
            const uint32_t cod_e8 = resolver_escala_mxfp4_g15(eh_delta, mat.escalas_e8m0, pf_esc, idx_g_atual);
            uint4 w_bf16[4];
            decodificar_grupo_mxfp4_bf16_g15(make_uint4(pk_reg.x, pk_reg.y, pk_reg.z, pk_reg.w), cod_e8, w_bf16);
            uint4* dst_w = reinterpret_cast<uint4*>(&lds_w[row_n][c_w]);
            #pragma unroll
            for (int d = 0; d < 4; ++d) dst_w[d] = w_bf16[d];

            if (k0 + BK < k_pipelined) pedir_mxfp4(k0 + BK);
            barreira_lds_g15();

            if (onda_ativa) {
                #pragma unroll
                for (uint32_t sub = 0u; sub < 4u; ++sub) {
                    const uint32_t col_sub = sub * 16u;
                    const v16bf16_g15 frag_a  = fragmento_lds_g15(&lds_x[0][0], wm_sub + lane16, col_sub, PASSO_K);
                    const v16bf16_g15 frag_b0 = fragmento_lds_g15(&lds_w[0][0], wn_onda + lane16, col_sub, PASSO_K);
                    const v16bf16_g15 frag_b1 = fragmento_lds_g15(&lds_w[0][0], wn_onda + 16u + lane16, col_sub, PASSO_K);
                    acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(frag_a, frag_b0, acc[0]);
                    acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(frag_a, frag_b1, acc[1]);
                }
            }
            barreira_lds_g15();
        }
    }

    if (k_pipelined < k_fatia) {
        p6b_g15::VisaoInt8Fixo6bPatch vis_6b;
        bitpack_int8_lossless::VisaoBitpackInt8 vis_bp;
        mxfp4_delta_e8m0::VisaoDeltaE8M0 vis_delta;
        abrir_visoes_matriz_g15(mat, vis_6b, vis_bp, vis_delta);

        for (uint32_t k0 = k_pipelined; k0 < k_fatia; k0 += BK) {
            const uint32_t col_k = desl_k + k0;
            uint4* dst_x = reinterpret_cast<uint4*>(&lds_x[r_x][c_x]);
            #pragma unroll
            for (uint32_t i = 0u; i < 2u; ++i) {
                uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                if ((base_m + r_x < m_real) && (k0 + c_x + i * 8u < k_fatia)) {
                    xv = *reinterpret_cast<const uint4*>(X + uint64_t(base_m + r_x) * passo_x + col_k + c_x + i * 8u);
                }
                dst_x[i] = xv;
            }

            uint4* dst_w = reinterpret_cast<uint4*>(&lds_w[row_n][c_w]);
            if ((base_n + row_n < n_fatia) && (k0 + c_w < k_fatia)) {
                const uint32_t lin_abs = desl_n + base_n + row_n;
                if (k0 + c_w + 32u <= k_fatia) {
                    uint4 w_bf16[4];
                    decodificar_32_pesos_bf16_g15(mat, vis_6b, vis_bp, vis_delta, lin_abs, col_k + c_w, w_bf16);
                    #pragma unroll
                    for (int d = 0; d < 4; ++d) dst_w[d] = w_bf16[d];
                } else {
                    uint4 w_bf16_16[2];
                    decodificar_16_pesos_bf16_g15(mat, vis_6b, vis_bp, vis_delta, lin_abs, col_k + c_w, w_bf16_16);
                    dst_w[0] = w_bf16_16[0];
                    dst_w[1] = w_bf16_16[1];
                    dst_w[2] = make_uint4(0u, 0u, 0u, 0u);
                    dst_w[3] = make_uint4(0u, 0u, 0u, 0u);
                }
            } else {
                #pragma unroll
                for (int d = 0; d < 4; ++d) dst_w[d] = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            if (onda_ativa) {
                #pragma unroll
                for (uint32_t sub = 0u; sub < 4u; ++sub) {
                    const uint32_t col_sub = sub * 16u;
                    if (k0 + col_sub < k_fatia) {
                        const v16bf16_g15 frag_a  = fragmento_lds_g15(&lds_x[0][0], wm_sub + lane16, col_sub, PASSO_K);
                        const v16bf16_g15 frag_b0 = fragmento_lds_g15(&lds_w[0][0], wn_onda + lane16, col_sub, PASSO_K);
                        const v16bf16_g15 frag_b1 = fragmento_lds_g15(&lds_w[0][0], wn_onda + 16u + lane16, col_sub, PASSO_K);
                        acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(frag_a, frag_b0, acc[0]);
                        acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(frag_a, frag_b1, acc[1]);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (!onda_ativa) return;
    const uint32_t metade = lane >> 4;
    #pragma unroll
    for (int in = 0; in < 2; ++in) {
        const uint32_t n_rel_lane = base_n + wn_onda + uint32_t(in * 16) + lane16;
        if (n_rel_lane >= n_fatia) continue;
        const float esc_out = eh_int8 ? mat.escalas_f32[desl_n + n_rel_lane] : 1.0f;
        const uint32_t col_saida = desl_y + n_rel_lane;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t m_abs = base_m + wm_sub + uint32_t(2 * i) + metade;
            if (m_abs < m_real) {
                float val = acc[in][i] * esc_out;
                uint16_t* destino = Y + uint64_t(m_abs) * passo_y + col_saida;
                if (acumular) val += bf16_para_f32_g15(*destino);
                *destino = f32_para_bf16_g15(val);
            }
        }
    }
}

/**
 * Kernel WMMA RDNA 3.5 de prefill (`M > 64`) ladrilhado `MT = 128, NT = 128|256, KT = 64` com Software Pipelining e
 * decodificação `v_perm_b32` inline em LDS (`64` WMMAs por onda por barreira).
 *
 * @tparam NT largura `N` do ladrilho e quantidade de threads por CTA (`128` = `36 KiB` LDS / `3` CTAs por WGP;
 *   `256` = `54 KiB` LDS / `2` CTAs por WGP)
 * @param mat matriz residente `[N, K]`
 * @param X `[M, passo_x]` BF16 ativações de entrada
 * @param Y `[M, passo_y]` BF16 saída
 * @param m_real linhas `M` válidas (`> 64`)
 * @param passo_x stride em elementos BF16 de `X`
 * @param passo_y stride em elementos BF16 de `Y`
 * @param desl_n primeira linha `N` da matriz `mat`
 * @param n_fatia quantidade de colunas de saída `N` calculadas pela GPU
 * @param desl_k primeira coluna `K` da redução (`% 32 == 0`)
 * @param k_fatia largura `K` da redução (`% 16 == 0`, tipicamente `% 64 == 0`)
 * @param desl_y deslocamento de coluna em `Y` onde gravar `[0 .. n_fatia)`
 * @param acumular verdadeiro para somar `+=` sobre `Y`
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `((M + 127) / 128, (N + NT - 1) / NT)` (`blockIdx.x` varre `M` primeiro para que WGPs simultâneos
 *   compartilhem o mesmo bloco de pesos `W` na `L2`/MALL), Block: `(NT)`. Cada onda acumula `acc[4][4]` (`64 × 64`),
 *   emitindo `64` WMMAs por iteração `KT = 64` enquanto as cargas globais `VMEM` de `k0 + 64` correm em paralelo.
 */
template <uint32_t NT = 128u>
__global__ __launch_bounds__(NT, (NT == 256u) ? 4 : 2)
inline void glimmer15_wmma_denso_prefill_k64(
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
    static_assert(NT == 128u || NT == 256u, "glimmer15_wmma_denso_prefill_k64 supports NT == 128 or 256");
    constexpr uint32_t MT = 128u;
    constexpr uint32_t KT = 64u;
    constexpr uint32_t PASSO = 72u;
    constexpr uint32_t PASSOS_A = 512u / NT;
    constexpr uint32_t STRIDE_ROW_A = NT >> 2;

    alignas(16) __shared__ uint16_t lds_a[MT * PASSO];
    alignas(16) __shared__ uint16_t lds_w[NT * PASSO];

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t via = tid & 31u;
    const uint32_t l16 = via & 15u;
    const uint32_t base_m = blockIdx.x * MT;
    const uint32_t base_n = blockIdx.y * NT;
    if (base_m >= m_real || base_n >= n_fatia) return;

    const uint32_t linha_m = (onda & 1u) * 64u;
    const uint32_t linha_n = (onda >> 1) * 64u;
    const bool ativa = (base_m + linha_m < m_real) && (base_n + linha_n < n_fatia);

    const bool eh_int8 = (mat.formato == FormatoMatrizGlimmer15::INT8PorCanal ||
                          mat.formato == FormatoMatrizGlimmer15::Int8Fixo6bPatch ||
                          mat.formato == FormatoMatrizGlimmer15::BitpackInt8);
    const bool eh_mxfp4 = (mat.formato == FormatoMatrizGlimmer15::MXFP4DeltaE8M0 ||
                           mat.formato == FormatoMatrizGlimmer15::MXFP4Bloco32);
    const bool eh_delta = (mat.formato == FormatoMatrizGlimmer15::MXFP4DeltaE8M0);

    v8f32_g15 acc[4][4];
    #pragma unroll
    for (int f = 0; f < 4; ++f) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            acc[f][t] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    const uint32_t row_a0 = tid >> 2;
    const uint32_t col_a = (tid & 3u) * 16u;
    const uint32_t meia = tid & 1u;
    const uint32_t col_w = meia * 32u;
    const uint32_t row_w0 = tid >> 1;
    const uint32_t row_w1 = row_w0 + (NT >> 1);
    const bool eh_fq4 = (mat.formato == FormatoMatrizGlimmer15::FractionalQ4G256);

    const uint32_t k_pipelined_mxfp4 = (eh_mxfp4 && ((desl_k & 31u) == 0u) && ((mat.colunas & 31u) == 0u))
        ? (k_fatia & ~63u)
        : 0u;
    const uint32_t k_pipelined_fq4 = (eh_fq4 && ((desl_k & 255u) == 0u) && ((mat.colunas & 255u) == 0u))
        ? (k_fatia & ~255u)
        : 0u;
    const uint32_t k_pipelined = (k_pipelined_fq4 != 0u) ? k_pipelined_fq4 : k_pipelined_mxfp4;

    if (k_pipelined_fq4 > 0u) {
        const uint32_t fq4_l16 = tid & 15u;
        const uint32_t fq4_meia = (tid >> 4) & 1u;
        const uint32_t fq4_col_w = fq4_meia * 32u;
        const uint32_t fq4_bn0 = tid >> 5;
        const uint32_t fq4_rw0 = fq4_bn0 * 16u + fq4_l16;
        const uint32_t fq4_rw1 = fq4_rw0 + (NT >> 1);
        const bool w_val0 = (base_n + fq4_rw0 < n_fatia);
        const bool w_val1 = (base_n + fq4_rw1 < n_fatia);

        const size_t blocos_k32_mat = size_t(mat.colunas >> 5);
        const size_t grupos_mat = size_t(mat.colunas >> 8);
        const uint32_t bn16_abs0 = ((desl_n + base_n) >> 4) + fq4_bn0;
        const uint32_t bn16_abs1 = bn16_abs0 + (NT >> 5);
        const uint4* const base_w0 =
            reinterpret_cast<const uint4*>(mat.dados) +
            (size_t(bn16_abs0) * blocos_k32_mat + size_t(desl_k >> 5) + size_t(fq4_meia)) * 16u + size_t(fq4_l16);
        const uint4* const base_w1 =
            reinterpret_cast<const uint4*>(mat.dados) +
            (size_t(bn16_abs1) * blocos_k32_mat + size_t(desl_k >> 5) + size_t(fq4_meia)) * 16u + size_t(fq4_l16);
        const uint32_t* const base_so0 =
            mat.escalas_so_f16x2 + size_t(desl_n + base_n + fq4_rw0) * grupos_mat + size_t(desl_k >> 8);
        const uint32_t* const base_so1 =
            mat.escalas_so_f16x2 + size_t(desl_n + base_n + fq4_rw1) * grupos_mat + size_t(desl_k >> 8);

        uint4 pk_reg0;
        uint4 pk_reg1;
        uint32_t so_reg0 = w_val0 ? base_so0[0] : 0u;
        uint32_t so_reg1 = w_val1 ? base_so1[0] : 0u;

        auto pedir_fq4_w = [&](uint32_t k_off) __attribute__((always_inline)) {
            const size_t dk32 = size_t(k_off >> 5) * 16u;
            pk_reg0 = w_val0 ? base_w0[dk32] : make_uint4(0u, 0u, 0u, 0u);
            pk_reg1 = w_val1 ? base_w1[dk32] : make_uint4(0u, 0u, 0u, 0u);
        };

        pedir_fq4_w(0u);
        #pragma unroll 1
        for (uint32_t k0 = 0u; k0 < k_pipelined_fq4; k0 += 256u) {
            const TabPermFQ4BF16G15 tab0 = w_val0 ? montar_tabela_fq4_bf16_g15(so_reg0) : TabPermFQ4BF16G15{};
            const TabPermFQ4BF16G15 tab1 = w_val1 ? montar_tabela_fq4_bf16_g15(so_reg1) : TabPermFQ4BF16G15{};
            #pragma unroll 1
            for (uint32_t sub64 = 0u; sub64 < 4u; ++sub64) {
                const uint32_t k_cur = k0 + sub64 * KT;
                v4u32_g15 a_tmp[PASSOS_A][2];
                const uint16_t* ptr_x_cur = X + uint64_t(base_m + row_a0) * passo_x + desl_k + k_cur + col_a;
                const size_t stride_x_p = size_t(STRIDE_ROW_A) * size_t(passo_x);
                #pragma unroll
                for (uint32_t p = 0u; p < PASSOS_A; ++p) {
                    const uint32_t r = row_a0 + p * STRIDE_ROW_A;
                    if (base_m + r < m_real) {
                        const v4u32_g15* src_a = reinterpret_cast<const v4u32_g15*>(ptr_x_cur);
                        a_tmp[p][0] = src_a[0];
                        a_tmp[p][1] = src_a[1];
                    } else {
                        a_tmp[p][0] = v4u32_g15{0u, 0u, 0u, 0u};
                        a_tmp[p][1] = v4u32_g15{0u, 0u, 0u, 0u};
                    }
                    ptr_x_cur += stride_x_p;
                }

                {
                    uint4 w_bf[4];
                    if (w_val0) {
                        decodificar_32_fq4_tab_bf16_g15(pk_reg0, tab0, w_bf);
                    } else {
                        #pragma unroll
                        for (int d = 0; d < 4; ++d) w_bf[d] = make_uint4(0u, 0u, 0u, 0u);
                    }
                    uint4* dst_w0 = reinterpret_cast<uint4*>(lds_w + fq4_rw0 * PASSO + fq4_col_w);
                    #pragma unroll
                    for (int d = 0; d < 4; ++d) dst_w0[d] = w_bf[d];

                    if (w_val1) {
                        decodificar_32_fq4_tab_bf16_g15(pk_reg1, tab1, w_bf);
                    } else {
                        #pragma unroll
                        for (int d = 0; d < 4; ++d) w_bf[d] = make_uint4(0u, 0u, 0u, 0u);
                    }
                    uint4* dst_w1 = reinterpret_cast<uint4*>(lds_w + fq4_rw1 * PASSO + fq4_col_w);
                    #pragma unroll
                    for (int d = 0; d < 4; ++d) dst_w1[d] = w_bf[d];
                }

                #pragma unroll
                for (uint32_t p = 0u; p < PASSOS_A; ++p) {
                    const uint32_t r = row_a0 + p * STRIDE_ROW_A;
                    v4u32_g15* dst_a = reinterpret_cast<v4u32_g15*>(lds_a + r * PASSO + col_a);
                    dst_a[0] = a_tmp[p][0];
                    dst_a[1] = a_tmp[p][1];
                }
                barreira_lds_g15();

                const uint32_t k_nxt = k_cur + KT;
                if (k_nxt < k_pipelined_fq4) {
                    pedir_fq4_w(k_nxt);
                    if (sub64 == 3u) {
                        so_reg0 = w_val0 ? base_so0[k_nxt >> 8] : 0u;
                        so_reg1 = w_val1 ? base_so1[k_nxt >> 8] : 0u;
                    }
                }

                if (ativa) {
                    #pragma unroll
                    for (uint32_t sub = 0u; sub < 4u; ++sub) {
                        const uint32_t col_sub = sub * 16u;
                        v16bf16_g15 fa[4];
                        #pragma unroll
                        for (int f = 0; f < 4; ++f) {
                            fa[f] = fragmento_lds_g15(lds_a, linha_m + uint32_t(f * 16) + l16, col_sub, PASSO);
                        }
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            const v16bf16_g15 fb = fragmento_lds_g15(lds_w, linha_n + uint32_t(t * 16) + l16, col_sub, PASSO);
                            #pragma unroll
                            for (int f = 0; f < 4; ++f) {
                                acc[f][t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa[f], fb, acc[f][t]);
                            }
                        }
                    }
                }
                if (k_nxt < k_pipelined_fq4) {
                    barreira_lds_g15();
                }
            }
        }
    } else if (k_pipelined_mxfp4 > 0u) {
        const uint32_t lw0 = desl_n + ((base_n + row_w0 < n_fatia) ? (base_n + row_w0) : (n_fatia - 1u));
        const uint32_t lw1 = desl_n + ((base_n + row_w1 < n_fatia) ? (base_n + row_w1) : (n_fatia - 1u));
        const v4u32_g15* const dados_v4 = reinterpret_cast<const v4u32_g15*>(mat.dados);
        const uint32_t base_g0 = uint32_t((uint64_t(lw0) * uint64_t(mat.colunas) + uint64_t(desl_k)) >> 5) + meia;
        const uint32_t base_g1 = uint32_t((uint64_t(lw1) * uint64_t(mat.colunas) + uint64_t(desl_k)) >> 5) + meia;

        const uint32_t num_sb_delta = eh_delta ? reinterpret_cast<const uint32_t*>(mat.escalas_e8m0)[2] : 0u;
        const uint32_t* const delta_cab_u32 = reinterpret_cast<const uint32_t*>(mat.escalas_e8m0 + 16u);
        const uint32_t* const delta_b0_u32 = reinterpret_cast<const uint32_t*>(
            mat.escalas_e8m0 + 16u + size_t(num_sb_delta) * 8u);

        v4u32_g15 pk_reg0;
        v4u32_g15 pk_reg1;
        PrefetchEscalaMXFP4G15 pf_esc0;
        PrefetchEscalaMXFP4G15 pf_esc1;

        auto pedir_mxfp4 = [&](uint32_t k_off) __attribute__((always_inline)) {
            const uint32_t dg = k_off >> 5;
            pk_reg0 = dados_v4[base_g0 + dg];
            pk_reg1 = dados_v4[base_g1 + dg];
            pf_esc0 = pedir_escala_mxfp4_g15(eh_delta, mat.escalas_e8m0, delta_cab_u32, delta_b0_u32, base_g0 + dg);
            pf_esc1 = pedir_escala_mxfp4_g15(eh_delta, mat.escalas_e8m0, delta_cab_u32, delta_b0_u32, base_g1 + dg);
        };

        auto publicar_w = [&](uint32_t rw, const v4u32_g15& pk, const PrefetchEscalaMXFP4G15& pf, uint32_t idx_g)
            __attribute__((always_inline)) {
            const uint32_t cod_e8 = resolver_escala_mxfp4_g15(eh_delta, mat.escalas_e8m0, pf, idx_g);
            uint4 w_bf16[4];
            decodificar_grupo_mxfp4_bf16_g15(make_uint4(pk.x, pk.y, pk.z, pk.w), cod_e8, w_bf16);
            uint4* dst_w = reinterpret_cast<uint4*>(lds_w + rw * PASSO + col_w);
            #pragma unroll
            for (int d = 0; d < 4; ++d) dst_w[d] = w_bf16[d];
        };

        pedir_mxfp4(0u);
        #pragma unroll 1
        for (uint32_t k0 = 0u; k0 < k_pipelined; k0 += KT) {
            #pragma unroll 1
            for (uint32_t p = 0u; p < PASSOS_A; ++p) {
                const uint32_t r = row_a0 + p * STRIDE_ROW_A;
                const uint32_t la = (base_m + r < m_real) ? (base_m + r) : (m_real - 1u);
                const v4u32_g15* src_a = reinterpret_cast<const v4u32_g15*>(
                    X + uint64_t(la) * passo_x + desl_k + k0 + col_a);
                v4u32_g15* dst_a = reinterpret_cast<v4u32_g15*>(lds_a + r * PASSO + col_a);
                dst_a[0] = src_a[0];
                dst_a[1] = src_a[1];
            }
            const uint32_t dg_atual = k0 >> 5;
            publicar_w(row_w0, pk_reg0, pf_esc0, base_g0 + dg_atual);
            publicar_w(row_w1, pk_reg1, pf_esc1, base_g1 + dg_atual);

            if (k0 + KT < k_pipelined) pedir_mxfp4(k0 + KT);
            barreira_lds_g15();

            if (ativa) {
                #pragma unroll
                for (uint32_t sub = 0u; sub < 4u; ++sub) {
                    const uint32_t col_sub = sub * 16u;
                    v16bf16_g15 fa[4];
                    #pragma unroll
                    for (int f = 0; f < 4; ++f) {
                        fa[f] = fragmento_lds_g15(lds_a, linha_m + uint32_t(f * 16) + l16, col_sub, PASSO);
                    }
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const v16bf16_g15 fb = fragmento_lds_g15(lds_w, linha_n + uint32_t(t * 16) + l16, col_sub, PASSO);
                        #pragma unroll
                        for (int f = 0; f < 4; ++f) {
                            acc[f][t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa[f], fb, acc[f][t]);
                        }
                    }
                }
            }
            barreira_lds_g15();
        }
    }

    if (k_pipelined < k_fatia) {
        #pragma unroll 1
        for (uint32_t k0 = k_pipelined; k0 < k_fatia; k0 += KT) {
            const uint32_t col_k = desl_k + k0;
            #pragma unroll 1
            for (uint32_t p = 0u; p < PASSOS_A; ++p) {
                const uint32_t r = row_a0 + p * STRIDE_ROW_A;
                uint4* dst_a = reinterpret_cast<uint4*>(lds_a + r * PASSO + col_a);
                #pragma unroll 1
                for (uint32_t i = 0u; i < 2u; ++i) {
                    uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                    if ((base_m + r < m_real) && (k0 + col_a + i * 8u < k_fatia)) {
                        xv = *reinterpret_cast<const uint4*>(X + uint64_t(base_m + r) * passo_x + col_k + col_a + i * 8u);
                    }
                    dst_a[i] = xv;
                }
            }

            #pragma unroll 1
            for (int h = 0; h < 2; ++h) {
                const uint32_t rw = (h == 0) ? row_w0 : row_w1;
                uint4* dst_w = reinterpret_cast<uint4*>(lds_w + rw * PASSO + col_w);
                if ((base_n + rw < n_fatia) && (k0 + col_w < k_fatia)) {
                    p6b_g15::VisaoInt8Fixo6bPatch vis_6b;
                    bitpack_int8_lossless::VisaoBitpackInt8 vis_bp;
                    mxfp4_delta_e8m0::VisaoDeltaE8M0 vis_delta;
                    abrir_visoes_matriz_g15(mat, vis_6b, vis_bp, vis_delta);
                    const uint32_t lin_abs = desl_n + base_n + rw;
                    if (k0 + col_w + 32u <= k_fatia) {
                        uint4 w_bf16[4];
                        decodificar_32_pesos_bf16_g15(mat, vis_6b, vis_bp, vis_delta, lin_abs, col_k + col_w, w_bf16);
                        #pragma unroll
                        for (int d = 0; d < 4; ++d) dst_w[d] = w_bf16[d];
                    } else {
                        uint4 w_bf16_16[2];
                        decodificar_16_pesos_bf16_g15(mat, vis_6b, vis_bp, vis_delta, lin_abs, col_k + col_w, w_bf16_16);
                        dst_w[0] = w_bf16_16[0];
                        dst_w[1] = w_bf16_16[1];
                        dst_w[2] = make_uint4(0u, 0u, 0u, 0u);
                        dst_w[3] = make_uint4(0u, 0u, 0u, 0u);
                    }
                } else {
                    #pragma unroll
                    for (int d = 0; d < 4; ++d) dst_w[d] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            if (ativa) {
                #pragma unroll 1
                for (uint32_t sub = 0u; sub < 4u; ++sub) {
                    const uint32_t col_sub = sub * 16u;
                    if (k0 + col_sub < k_fatia) {
                        v16bf16_g15 fa[4];
                        #pragma unroll
                        for (int f = 0; f < 4; ++f) {
                            fa[f] = fragmento_lds_g15(lds_a, linha_m + uint32_t(f * 16) + l16, col_sub, PASSO);
                        }
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            const v16bf16_g15 fb = fragmento_lds_g15(lds_w, linha_n + uint32_t(t * 16) + l16, col_sub, PASSO);
                            #pragma unroll
                            for (int f = 0; f < 4; ++f) {
                                acc[f][t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa[f], fb, acc[f][t]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if (!ativa) return;
    float esc_out[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t n_rel = base_n + linha_n + uint32_t(t * 16) + l16;
        esc_out[t] = (eh_int8 && n_rel < n_fatia) ? mat.escalas_f32[desl_n + n_rel] : 1.0f;
    }

    const uint32_t metade = via >> 4;
    const uint32_t lin0 = base_m + linha_m;
    const uint32_t col0 = base_n + linha_n;
    auto gravar_epilogo = [&](auto ladrilho_inteiro) __attribute__((always_inline)) {
        uint16_t* linha_ptr = Y + uint64_t(lin0 + metade) * passo_y + desl_y + col0 + l16;
        #pragma unroll
        for (int f = 0; f < 4; ++f) {
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if constexpr (!decltype(ladrilho_inteiro)::value) {
                        if ((lin0 + uint32_t(f * 16 + 2 * v) + metade >= m_real) ||
                            (col0 + uint32_t(t * 16) + l16 >= n_fatia)) {
                            continue;
                        }
                    }
                    uint16_t* destino = linha_ptr + t * 16;
                    float val = acc[f][t][v] * esc_out[t];
                    if (acumular) val += bf16_para_f32_g15(*destino);
                    *destino = f32_para_bf16_g15(val);
                }
                linha_ptr += 2ull * uint64_t(passo_y);
            }
        }
    };
    if ((lin0 + 64u <= m_real) && (col0 + 64u <= n_fatia)) {
        gravar_epilogo(std::true_type{});
    } else {
        gravar_epilogo(std::false_type{});
    }
}

/**
 * Alinha `bytes` para múltiplo de `256 B` no particionamento do buffer temporário QAT `INT8a`.
 *
 * @param bytes tamanho bruto em bytes
 * @return constexpr size_t tamanho arredondado para cima ao próximo múltiplo de `256 B`
 * @throws Não lança (`noexcept`).
 * @llmdoc Garante alinhamento `b128`/`256 B` entre `x_q`, `scale_x` e `soma_x`.
 */
constexpr size_t alinhar_256_qat_g15(size_t bytes) noexcept {
    return (bytes + 255u) & ~size_t(255u);
}

/**
 * Calcula a capacidade total em bytes do scratch de ativações QAT `INT8a` (`x_q` + `scale_x` + `soma_x`) alinhado a `256 B`.
 *
 * @param m_max número máximo de tokens `M` no lote (`ex.: 2048`)
 * @param k_max largura máxima de redução `K` (`19968` por padrão para cobrir `down_proj`)
 * @return constexpr size_t bytes necessários (`~39,62 MiB` para `M = 2048, K = 19968`)
 * @throws Não lança (`noexcept`).
 * @llmdoc Sub-regiões alinhadas a `256 B`: `x_q[m_max, k_max]` (`int8_t`), `scale_x[m_max]` (`float`) e
 *   `soma_x[m_max, ceil(k_max/256)]` (`int32_t`).
 */
constexpr size_t bytes_scratch_qat_int8_g15(uint32_t m_max, uint32_t k_max = 19968u) noexcept {
    const size_t grupos_k = (size_t(k_max) + 255u) >> 8;
    const size_t b_xq = alinhar_256_qat_g15(size_t(m_max) * size_t(k_max));
    const size_t b_sx = alinhar_256_qat_g15(size_t(m_max) * sizeof(float));
    const size_t b_somax = alinhar_256_qat_g15(size_t(m_max) * grupos_k * sizeof(int32_t));
    return b_xq + b_sx + b_somax;
}

/**
 * Alias constexpr de `bytes_scratch_qat_int8_g15` para consulta rápida de capacidade mínima por fatia `(m_real, k_fatia)`.
 *
 * @param m_real linhas `M` ativas
 * @param k_fatia largura `K` da redução
 * @return constexpr size_t bytes mínimos exigidos no buffer de scratch QAT `INT8a`
 * @throws Não lança (`noexcept`).
 * @llmdoc Encaminha integralmente a `bytes_scratch_qat_int8_g15`.
 */
constexpr size_t bytes_necessarios_scratch_q8_g15(uint32_t m_real, uint32_t k_fatia = 19968u) noexcept {
    return bytes_scratch_qat_int8_g15(m_real, k_fatia);
}

/** Visão tipada das 3 sub-regiões alinhadas a `256 B` dentro de `scratch_qat_int8`. */
struct VisaoScratchQATInt8G15 {
    int8_t* x_q = nullptr;       ///< `[m_real, k_fatia]` `int8_t`
    float* scale_x = nullptr;    ///< `[m_real]` `float` (arredondado a FP16 conforme QAT)
    int32_t* soma_x = nullptr;   ///< `[m_real, k_fatia / 256]` `int32_t`
    uint32_t k_stride = 0u;      ///< `k_fatia`
};

/**
 * Particiona e valida um buffer `scratch_qat_int8` para `(m_real, k_fatia)`.
 *
 * @param scratch ponteiro device alinhado a `>= 16 B`
 * @param scratch_bytes capacidade total disponível em bytes
 * @param m_real linhas `M` ativas
 * @param k_fatia colunas `K` a quantizar (`% 256 == 0`)
 * @return VisaoScratchQATInt8G15 ponteiros `x_q`, `scale_x` e `soma_x` prontos para lançamento
 * @throws std::runtime_error se `scratch` for nulo, desalinhado `< 16 B` ou menor que `bytes_scratch_qat_int8_g15(m_real, k_fatia)`
 * @llmdoc Fail-loud sem fallback silencioso.
 */
inline VisaoScratchQATInt8G15 particionar_scratch_qat_int8_g15(
    void* scratch,
    size_t scratch_bytes,
    uint32_t m_real,
    uint32_t k_fatia
) {
    const size_t req = bytes_scratch_qat_int8_g15(m_real, k_fatia);
    if (scratch == nullptr || (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0u || scratch_bytes < req) {
        throw std::runtime_error("glimmer15 QAT INT8 scratch buffer is null, misaligned (< 16 B), or too small");
    }
    auto* base = static_cast<uint8_t*>(scratch);
    const size_t off_sx = alinhar_256_qat_g15(size_t(m_real) * size_t(k_fatia));
    const size_t off_somax = off_sx + alinhar_256_qat_g15(size_t(m_real) * sizeof(float));
    return VisaoScratchQATInt8G15{
        reinterpret_cast<int8_t*>(base),
        reinterpret_cast<float*>(base + off_sx),
        reinterpret_cast<int32_t*>(base + off_somax),
        k_fatia,
    };
}

/**
 * Indica se `mat` utiliza a receita QAT `INT4w × INT8a` dinâmica por token (`FractionalQ4G256` sem flag `W4A16`).
 *
 * @param mat descritor residente da matriz densa
 * @return bool verdadeiro quando `mat.formato == FractionalQ4G256` e `FLAG_MATRIZ_G15_W4A16_BF16` está desligada
 * @throws Não lança (`noexcept`).
 * @llmdoc Distingue as matrizes QAT `INT4w × INT8a` do tronco (`30B`) das matrizes `W4A16 BF16` do drafter `DFlash2`.
 */
__host__ __device__ __forceinline__ bool eh_matriz_fq4_qat_g15(const MatrizDensaGlimmer15GPU& mat) noexcept {
    return (mat.formato == FormatoMatrizGlimmer15::FractionalQ4G256) &&
           ((mat.reservado_pad[0] & FLAG_MATRIZ_G15_W4A16_BF16) == 0u);
}

/**
 * Funde `RMSNorm` (centrada `1 + w` ou padrão `w`) com quantização dinâmica por token QAT `INT8` (`scale_x` arredondada a
 * `FP16`, `q = rtne(x_norm / scale_x)` em `[-127, +127]` e `soma_x` `int32_t` por grupo de `256` colunas) em uma única
 * leitura de `X` e `peso_norm` da DRAM, gravando opcionalmente `X_norm` `BF16` na mesma passada.
 *
 * @param X `[m_real, passo_x]` BF16 ativações residuais de entrada
 * @param peso_norm `[dimensao_k]` BF16 pesos da norma (`nullptr` equivale a ganho unitário `1.0f`)
 * @param m_real quantidade `M` de linhas/tokens
 * @param passo_x stride em elementos BF16 entre linhas de `X`
 * @param dimensao_k largura `K` da linha (`% 256 == 0`, ex.: `6656`)
 * @param eps constante `epsilon` da `RMSNorm` (`1e-5f`)
 * @param centrada verdadeiro para `MuseGlimmerTextCenteredRMSNorm` (`1.0f + w`), falso para `MuseGlimmerRMSNorm` (`w`)
 * @param x_q_out `[m_real, dimensao_k]` `int8_t` saída quantizada
 * @param scale_x_out `[m_real]` `float` escala por token arredondada a `FP16`
 * @param soma_x_out `[m_real, dimensao_k / 256]` `int32_t` soma exata por grupo de `256` colunas
 * @param d_x_norm_bf16_out `[m_real, passo_x_norm]` BF16 saída normalizada opcional (`nullptr` omite a escrita em DRAM)
 * @param passo_x_norm stride em elementos BF16 de `d_x_norm_bf16_out` (`0` usa `dimensao_k`)
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(m_real)`, Block: `(256)` (`8` ondas `wave32`, `0 B/lane` scratch, `0` spill). Para `dimensao_k <= 8192`
 *   (`K = 6656` no tronco), mantém toda a linha normalizada em registradores (`4 × uint4` por thread) sem reler `X_norm`,
 *   preservando o arredondamento intermediário `BF16` antes da quantização `INT8`, paridade `0 ULP` entre `M = 1` e
 *   `M >= 2` (que compartilham esta mesma partição de soma de quadrados por blocos contíguos de `8` colunas) e propagação
 *   fail-loud de `NaN`.
 */
__global__ __launch_bounds__(256, 4)
inline void glimmer15_rmsnorm_quantizar_qat_int8(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ peso_norm,
    uint32_t m_real,
    uint32_t passo_x,
    uint32_t dimensao_k,
    float eps,
    bool centrada,
    int8_t* __restrict__ x_q_out,
    float* __restrict__ scale_x_out,
    int32_t* __restrict__ soma_x_out,
    uint16_t* __restrict__ d_x_norm_bf16_out = nullptr,
    uint32_t passo_x_norm = 0u
) {
    const uint32_t m = blockIdx.x;
    if (m >= m_real) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t num_grupos = dimensao_k >> 8;
    const uint32_t stride_norm = (passo_x_norm != 0u) ? passo_x_norm : dimensao_k;

    const uint16_t* src_row = X + uint64_t(m) * uint64_t(passo_x);
    uint16_t* dst_norm = (d_x_norm_bf16_out != nullptr)
        ? (d_x_norm_bf16_out + uint64_t(m) * uint64_t(stride_norm))
        : nullptr;
    int8_t* dst_xq = x_q_out + size_t(m) * size_t(dimensao_k);
    int32_t* dst_sx = soma_x_out + size_t(m) * size_t(num_grupos);

    __shared__ float lds_red[8];
    __shared__ float lds_amax[8];
    __shared__ uint32_t lds_nfin[8];

    if (num_grupos <= 32u) {
        uint4 x_reg[4];
        uint4 w_reg[4];
        float s2 = 0.0f;
        uint32_t nfin_loc = 0u;

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t g = onda + uint32_t(p) * 8u;
            if (g < num_grupos) {
                const uint32_t col = g * 256u + lane * 8u;
                const uint4 xv = *reinterpret_cast<const uint4*>(src_row + col);
                x_reg[p] = xv;
                w_reg[p] = (peso_norm != nullptr)
                    ? *reinterpret_cast<const uint4*>(peso_norm + col)
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t xs[4] = {xv.x, xv.y, xv.z, xv.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float x0 = bf16_para_f32_g15(static_cast<uint16_t>(xs[j]));
                    const float x1 = bf16_para_f32_g15(static_cast<uint16_t>(xs[j] >> 16));
                    if (!isfinite(x0) || !isfinite(x1)) nfin_loc = 1u;
                    s2 = fmaf(x0, x0, s2);
                    s2 = fmaf(x1, x1, s2);
                }
            } else {
                x_reg[p] = make_uint4(0u, 0u, 0u, 0u);
                w_reg[p] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        s2 = somar_onda32_g15(s2);
        if (lane == 0u) lds_red[onda] = s2;
        __syncthreads();
        if (onda == 0u) {
            float tot = (lane < 8u) ? lds_red[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
            if (lane == 0u) {
                lds_red[0] = rsqrtf(tot * (1.0f / static_cast<float>(dimensao_k)) + eps);
            }
        }
        __syncthreads();
        const float inv_rms = lds_red[0];

        float amax_loc = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t g = onda + uint32_t(p) * 8u;
            if (g < num_grupos) {
                const uint32_t xs[4] = {x_reg[p].x, x_reg[p].y, x_reg[p].z, x_reg[p].w};
                const uint32_t ws[4] = {w_reg[p].x, w_reg[p].y, w_reg[p].z, w_reg[p].w};
                uint32_t ns[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float w0 = (peso_norm != nullptr)
                        ? (centrada ? (1.0f + bf16_para_f32_g15(static_cast<uint16_t>(ws[j])))
                                    : bf16_para_f32_g15(static_cast<uint16_t>(ws[j])))
                        : 1.0f;
                    const float w1 = (peso_norm != nullptr)
                        ? (centrada ? (1.0f + bf16_para_f32_g15(static_cast<uint16_t>(ws[j] >> 16)))
                                    : bf16_para_f32_g15(static_cast<uint16_t>(ws[j] >> 16)))
                        : 1.0f;
                    const uint16_t b0 = f32_para_bf16_g15(bf16_para_f32_g15(static_cast<uint16_t>(xs[j])) * inv_rms * w0);
                    const uint16_t b1 = f32_para_bf16_g15(bf16_para_f32_g15(static_cast<uint16_t>(xs[j] >> 16)) * inv_rms * w1);
                    ns[j] = empacotar_bf16x2_g15(b0, b1);
                    const float y0 = bf16_para_f32_g15(b0);
                    const float y1 = bf16_para_f32_g15(b1);
                    if (!isfinite(y0) || !isfinite(y1)) nfin_loc = 1u;
                    const float a0 = fabsf(y0);
                    const float a1 = fabsf(y1);
                    const float am = (a0 > a1) ? a0 : a1;
                    if (am > amax_loc) amax_loc = am;
                }
                const uint4 nv = make_uint4(ns[0], ns[1], ns[2], ns[3]);
                x_reg[p] = nv;
                if (dst_norm != nullptr) {
                    *reinterpret_cast<uint4*>(dst_norm + g * 256u + lane * 8u) = nv;
                }
            }
        }

        amax_loc = max_onda32_g15(amax_loc);
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) nfin_loc |= __shfl_xor(nfin_loc, off, 32);
        if (lane == 0u) {
            lds_amax[onda] = amax_loc;
            lds_nfin[onda] = nfin_loc;
        }
        __syncthreads();

        if (onda == 0u) {
            float mx = (lane < 8u) ? lds_amax[lane] : 0.0f;
            uint32_t nf = (lane < 8u) ? lds_nfin[lane] : 0u;
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                const float o = __shfl_xor(mx, off, 32);
                if (o > mx) mx = o;
                nf |= __shfl_xor(nf, off, 32);
            }
            if (lane == 0u) {
                const float sc = (nf != 0u) ? NAN : arredondar_escala_fp16_qat_g15(mx);
                lds_amax[0] = sc;
                scale_x_out[m] = sc;
            }
        }
        __syncthreads();

        const float scale_x = lds_amax[0];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t g = onda + uint32_t(p) * 8u;
            if (g < num_grupos) {
                const uint32_t ns[4] = {x_reg[p].x, x_reg[p].y, x_reg[p].z, x_reg[p].w};
                int8_t q[8];
                int32_t s8 = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int8_t q0 = quantizar_escalar_qat_int8_g15(
                        bf16_para_f32_g15(static_cast<uint16_t>(ns[j])), scale_x);
                    const int8_t q1 = quantizar_escalar_qat_int8_g15(
                        bf16_para_f32_g15(static_cast<uint16_t>(ns[j] >> 16)), scale_x);
                    q[2 * j] = q0;
                    q[2 * j + 1] = q1;
                    s8 += int32_t(q0) + int32_t(q1);
                }
                *reinterpret_cast<uint2*>(dst_xq + g * 256u + lane * 8u) = make_uint2(
                    empacotar_i8x4_u32_g15(q[0], q[1], q[2], q[3]),
                    empacotar_i8x4_u32_g15(q[4], q[5], q[6], q[7]));
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    s8 += __shfl_xor(s8, off, 32);
                }
                if (lane == 0u) {
                    dst_sx[g] = s8;
                }
            }
        }
        return;
    }

    // Caminho geral para larguras arbitrárias K > 8192 múltiplas de 256
    float s2 = 0.0f;
    uint32_t nfin_loc = 0u;
    for (uint32_t c = tid * 8u; c < dimensao_k; c += 2048u) {
        const uint4 xv = *reinterpret_cast<const uint4*>(src_row + c);
        const uint32_t xs[4] = {xv.x, xv.y, xv.z, xv.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x0 = bf16_para_f32_g15(static_cast<uint16_t>(xs[j]));
            const float x1 = bf16_para_f32_g15(static_cast<uint16_t>(xs[j] >> 16));
            if (!isfinite(x0) || !isfinite(x1)) nfin_loc = 1u;
            s2 = fmaf(x0, x0, s2);
            s2 = fmaf(x1, x1, s2);
        }
    }
    s2 = somar_onda32_g15(s2);
    if (lane == 0u) lds_red[onda] = s2;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) lds_red[0] = rsqrtf(tot * (1.0f / static_cast<float>(dimensao_k)) + eps);
    }
    __syncthreads();
    const float inv_rms = lds_red[0];

    float amax_loc = 0.0f;
    for (uint32_t c = tid * 8u; c < dimensao_k; c += 2048u) {
        const uint4 xv = *reinterpret_cast<const uint4*>(src_row + c);
        const uint4 wv = (peso_norm != nullptr)
            ? *reinterpret_cast<const uint4*>(peso_norm + c)
            : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t xs[4] = {xv.x, xv.y, xv.z, xv.w};
        const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
        uint32_t ns[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float w0 = (peso_norm != nullptr)
                ? (centrada ? (1.0f + bf16_para_f32_g15(static_cast<uint16_t>(ws[j])))
                            : bf16_para_f32_g15(static_cast<uint16_t>(ws[j])))
                : 1.0f;
            const float w1 = (peso_norm != nullptr)
                ? (centrada ? (1.0f + bf16_para_f32_g15(static_cast<uint16_t>(ws[j] >> 16)))
                            : bf16_para_f32_g15(static_cast<uint16_t>(ws[j] >> 16)))
                : 1.0f;
            const uint16_t b0 = f32_para_bf16_g15(bf16_para_f32_g15(static_cast<uint16_t>(xs[j])) * inv_rms * w0);
            const uint16_t b1 = f32_para_bf16_g15(bf16_para_f32_g15(static_cast<uint16_t>(xs[j] >> 16)) * inv_rms * w1);
            ns[j] = empacotar_bf16x2_g15(b0, b1);
            const float y0 = bf16_para_f32_g15(b0);
            const float y1 = bf16_para_f32_g15(b1);
            if (!isfinite(y0) || !isfinite(y1)) nfin_loc = 1u;
            const float a0 = fabsf(y0);
            const float a1 = fabsf(y1);
            const float am = (a0 > a1) ? a0 : a1;
            if (am > amax_loc) amax_loc = am;
        }
        if (dst_norm != nullptr) {
            *reinterpret_cast<uint4*>(dst_norm + c) = make_uint4(ns[0], ns[1], ns[2], ns[3]);
        }
    }
    amax_loc = max_onda32_g15(amax_loc);
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) nfin_loc |= __shfl_xor(nfin_loc, off, 32);
    if (lane == 0u) {
        lds_amax[onda] = amax_loc;
        lds_nfin[onda] = nfin_loc;
    }
    __syncthreads();
    if (onda == 0u) {
        float mx = (lane < 8u) ? lds_amax[lane] : 0.0f;
        uint32_t nf = (lane < 8u) ? lds_nfin[lane] : 0u;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            const float o = __shfl_xor(mx, off, 32);
            if (o > mx) mx = o;
            nf |= __shfl_xor(nf, off, 32);
        }
        if (lane == 0u) {
            const float sc = (nf != 0u) ? NAN : arredondar_escala_fp16_qat_g15(mx);
            lds_amax[0] = sc;
            scale_x_out[m] = sc;
        }
    }
    __syncthreads();
    const float scale_x = lds_amax[0];
    for (uint32_t g = onda; g < num_grupos; g += 8u) {
        const uint32_t col = g * 256u + lane * 8u;
        uint32_t ns[4];
        if (dst_norm != nullptr) {
            const uint4 nv = *reinterpret_cast<const uint4*>(dst_norm + col);
            ns[0] = nv.x; ns[1] = nv.y; ns[2] = nv.z; ns[3] = nv.w;
        } else {
            const uint4 xv = *reinterpret_cast<const uint4*>(src_row + col);
            const uint4 wv = (peso_norm != nullptr)
                ? *reinterpret_cast<const uint4*>(peso_norm + col)
                : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t xs[4] = {xv.x, xv.y, xv.z, xv.w};
            const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w0 = (peso_norm != nullptr)
                    ? (centrada ? (1.0f + bf16_para_f32_g15(static_cast<uint16_t>(ws[j])))
                                : bf16_para_f32_g15(static_cast<uint16_t>(ws[j])))
                    : 1.0f;
                const float w1 = (peso_norm != nullptr)
                    ? (centrada ? (1.0f + bf16_para_f32_g15(static_cast<uint16_t>(ws[j] >> 16)))
                                : bf16_para_f32_g15(static_cast<uint16_t>(ws[j] >> 16)))
                    : 1.0f;
                ns[j] = empacotar_bf16x2_g15(
                    f32_para_bf16_g15(bf16_para_f32_g15(static_cast<uint16_t>(xs[j])) * inv_rms * w0),
                    f32_para_bf16_g15(bf16_para_f32_g15(static_cast<uint16_t>(xs[j] >> 16)) * inv_rms * w1));
            }
        }
        int8_t q[8];
        int32_t s8 = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int8_t q0 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(ns[j])), scale_x);
            const int8_t q1 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(ns[j] >> 16)), scale_x);
            q[2 * j] = q0;
            q[2 * j + 1] = q1;
            s8 += int32_t(q0) + int32_t(q1);
        }
        *reinterpret_cast<uint2*>(dst_xq + col) = make_uint2(
            empacotar_i8x4_u32_g15(q[0], q[1], q[2], q[3]),
            empacotar_i8x4_u32_g15(q[4], q[5], q[6], q[7]));
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            s8 += __shfl_xor(s8, off, 32);
        }
        if (lane == 0u) {
            dst_sx[g] = s8;
        }
    }
}

/**
 * Quantiza dinamicamente por token as ativações `X [m_real, passo_x]` (`colunas desl_k .. desl_k + k_fatia - 1`) para
 * `INT8` simétrico segundo a receita QAT oficial (`scale_x = fp16(max(amax / 127.0, 2^-24))`, `q = rtne(x / scale_x)` em
 * `[-127, +127]`, `soma_x[m, g] = sum_{k=0..255} x_q[m, g*256 + k]`).
 *
 * @param X `[m_real, passo_x]` BF16 ativações de entrada
 * @param m_real quantidade de tokens `M`
 * @param passo_x stride em elementos BF16 entre linhas de `X`
 * @param desl_k coluna inicial em `X` (`% 256 == 0`)
 * @param k_fatia quantidade de colunas a quantizar (`% 256 == 0`)
 * @param x_q_out `[m_real, k_fatia]` `int8_t` saída quantizada
 * @param scale_x_out `[m_real]` `float` escala por token arredondada a `FP16`
 * @param soma_x_out `[m_real, k_fatia / 256]` `int32_t` soma exata por grupo de `256` colunas
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(m_real)`, Block: `(256)` (`8` ondas `wave32`; na segunda passada cada `wave32` quantiza e reduz
 *   exatamente `1` grupo de `256` colunas = `8` elementos por lane com `0` barreiras no laço, `0 B/lane` spill).
 */
__global__ __launch_bounds__(256, 4)
inline void glimmer15_quantizar_x_qat_int8_g15(
    const uint16_t* __restrict__ X,
    uint32_t m_real,
    uint32_t passo_x,
    uint32_t desl_k,
    uint32_t k_fatia,
    int8_t* __restrict__ x_q_out,
    float* __restrict__ scale_x_out,
    int32_t* __restrict__ soma_x_out
) {
    const uint32_t m = blockIdx.x;
    if (m >= m_real) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t num_grupos = k_fatia >> 8;
    const uint16_t* src_row = X + uint64_t(m) * uint64_t(passo_x) + uint64_t(desl_k);
    int8_t* dst_xq = x_q_out + size_t(m) * size_t(k_fatia);
    int32_t* dst_sx = soma_x_out + size_t(m) * size_t(num_grupos);

    __shared__ float lds_amax[8];
    __shared__ uint32_t lds_nfin[8];

    if (num_grupos <= 32u) {
        uint4 x_reg[4];
        float amax_loc = 0.0f;
        uint32_t nfin_loc = 0u;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t g = onda + uint32_t(p) * 8u;
            if (g < num_grupos) {
                const uint4 xv = *reinterpret_cast<const uint4*>(src_row + g * 256u + lane * 8u);
                x_reg[p] = xv;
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
            } else {
                x_reg[p] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        amax_loc = max_onda32_g15(amax_loc);
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) nfin_loc |= __shfl_xor(nfin_loc, off, 32);
        if (lane == 0u) {
            lds_amax[onda] = amax_loc;
            lds_nfin[onda] = nfin_loc;
        }
        __syncthreads();

        if (onda == 0u) {
            float mx = (lane < 8u) ? lds_amax[lane] : 0.0f;
            uint32_t nf = (lane < 8u) ? lds_nfin[lane] : 0u;
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                const float o = __shfl_xor(mx, off, 32);
                if (o > mx) mx = o;
                nf |= __shfl_xor(nf, off, 32);
            }
            if (lane == 0u) {
                const float sc = (nf != 0u) ? NAN : arredondar_escala_fp16_qat_g15(mx);
                lds_amax[0] = sc;
                scale_x_out[m] = sc;
            }
        }
        __syncthreads();

        const float scale_x = lds_amax[0];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t g = onda + uint32_t(p) * 8u;
            if (g < num_grupos) {
                const uint32_t ws[4] = {x_reg[p].x, x_reg[p].y, x_reg[p].z, x_reg[p].w};
                int8_t q[8];
                int32_t s8 = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int8_t q0 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(ws[j])), scale_x);
                    const int8_t q1 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(ws[j] >> 16)), scale_x);
                    q[2 * j] = q0;
                    q[2 * j + 1] = q1;
                    s8 += int32_t(q0) + int32_t(q1);
                }
                *reinterpret_cast<uint2*>(dst_xq + g * 256u + lane * 8u) = make_uint2(
                    empacotar_i8x4_u32_g15(q[0], q[1], q[2], q[3]),
                    empacotar_i8x4_u32_g15(q[4], q[5], q[6], q[7]));
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    s8 += __shfl_xor(s8, off, 32);
                }
                if (lane == 0u) {
                    dst_sx[g] = s8;
                }
            }
        }
        return;
    }

    float amax_loc = 0.0f;
    uint32_t nfin_loc = 0u;
    for (uint32_t c = tid * 8u; c < k_fatia; c += 2048u) {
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

    amax_loc = max_onda32_g15(amax_loc);
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) nfin_loc |= __shfl_xor(nfin_loc, off, 32);
    if (lane == 0u) {
        lds_amax[onda] = amax_loc;
        lds_nfin[onda] = nfin_loc;
    }
    __syncthreads();

    if (onda == 0u) {
        float mx = (lane < 8u) ? lds_amax[lane] : 0.0f;
        uint32_t nf = (lane < 8u) ? lds_nfin[lane] : 0u;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            const float o = __shfl_xor(mx, off, 32);
            if (o > mx) mx = o;
            nf |= __shfl_xor(nf, off, 32);
        }
        if (lane == 0u) {
            const float sc = (nf != 0u) ? NAN : arredondar_escala_fp16_qat_g15(mx);
            lds_amax[0] = sc;
            scale_x_out[m] = sc;
        }
    }
    __syncthreads();

    const float scale_x = lds_amax[0];

    for (uint32_t g = onda; g < num_grupos; g += 8u) {
        const uint32_t col = g * 256u + lane * 8u;
        const uint4 xv = *reinterpret_cast<const uint4*>(src_row + col);
        const uint32_t ws[4] = {xv.x, xv.y, xv.z, xv.w};
        int8_t q[8];
        int32_t s8 = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int8_t q0 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(ws[j])), scale_x);
            const int8_t q1 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(ws[j] >> 16)), scale_x);
            q[2 * j] = q0;
            q[2 * j + 1] = q1;
            s8 += int32_t(q0) + int32_t(q1);
        }
        *reinterpret_cast<uint2*>(dst_xq + col) = make_uint2(
            empacotar_i8x4_u32_g15(q[0], q[1], q[2], q[3]),
            empacotar_i8x4_u32_g15(q[4], q[5], q[6], q[7]));
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            s8 += __shfl_xor(s8, off, 32);
        }
        if (lane == 0u) {
            dst_sx[g] = s8;
        }
    }
}

/**
 * Fusão em passada única `SwiGLU + Arredondamento BF16 Exato (0 ULP) + Quantização Dinâmica QAT INT8 + soma_x` para
 * alimentar `down_proj` sem ida-e-volta de `d_swiglu_` pela DRAM/MALL (e gravando `d_swiglu_bf16_out` opcionalmente na
 * mesma passada quando a NPU XDNA 2 co-processa as primeiras colunas de `down_proj`).
 *
 * @param gate `[m_real, passo_entrada]` BF16 início de `gate`
 * @param up `[m_real, passo_entrada]` BF16 início de `up` (`gate + inter` quando fundido `[m_real, 2 * inter]`)
 * @param m_real quantidade de tokens `M`
 * @param inter largura intermediária `I` (`% 256 == 0`, `19968` no Muse Glimmer 1.5)
 * @param passo_entrada stride BF16 entre linhas de `gate` e `up`
 * @param x_q_out `[m_real, inter]` `int8_t` saída quantizada QAT
 * @param scale_x_out `[m_real]` `float` escala por token arredondada a `FP16`
 * @param soma_x_out `[m_real, inter / 256]` `int32_t` soma exata por grupo de `256` colunas
 * @param d_swiglu_bf16_out `[m_real, passo_swiglu]` BF16 saída opcional (`nullptr` em passos sem NPU -> `0 B` de `d_swiglu_`)
 * @param passo_swiglu stride BF16 de `d_swiglu_bf16_out` (`0` usa `inter`)
 * @param cols_bf16_limite quantidade máxima de colunas iniciais `[0 .. cols_bf16_limite)` gravadas em `d_swiglu_bf16_out` (`0` grava todas as `inter` colunas)
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(m_real)`, Block: `(256)` (`0 B/lane` scratch e `0` spill nas 3 ISAs). Para `inter <= 20480` (`78` grupos
 *   no Glimmer 1.5), retém os `10 × uint4` (`40` VGPRs `BF16x2`) em registradores entre a redução de `amax` e a quantização,
 *   cortando `8,51 GiB` de leituras DRAM por onda `M = 2048` e mais `3,15 GiB/onda` de escritas BF16 mortas quando `cols_bf16_limite = 4096`.
 */
__global__ __launch_bounds__(256, 4)
inline void glimmer15_swiglu_quantizar_qat_int8_g15(
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ up,
    uint32_t m_real,
    uint32_t inter,
    uint32_t passo_entrada,
    int8_t* __restrict__ x_q_out,
    float* __restrict__ scale_x_out,
    int32_t* __restrict__ soma_x_out,
    uint16_t* __restrict__ d_swiglu_bf16_out = nullptr,
    uint32_t passo_swiglu = 0u,
    uint32_t cols_bf16_limite = 0u
) {
    const uint32_t m = blockIdx.x;
    if (m >= m_real) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t num_grupos = inter >> 8;
    const uint32_t stride_swi = (passo_swiglu != 0u) ? passo_swiglu : inter;
    const uint32_t lim_swi = (cols_bf16_limite != 0u && cols_bf16_limite < inter) ? cols_bf16_limite : inter;

    const uint16_t* gate_row = gate + uint64_t(m) * uint64_t(passo_entrada);
    const uint16_t* up_row = up + uint64_t(m) * uint64_t(passo_entrada);
    uint16_t* dst_swi = (d_swiglu_bf16_out != nullptr)
        ? (d_swiglu_bf16_out + uint64_t(m) * uint64_t(stride_swi))
        : nullptr;
    int8_t* dst_xq = x_q_out + size_t(m) * size_t(inter);
    int32_t* dst_sx = soma_x_out + size_t(m) * size_t(num_grupos);

    __shared__ float lds_amax[8];
    __shared__ uint32_t lds_nfin[8];

    if (num_grupos <= 80u) {
        uint4 swi_reg[10];
        float amax_loc = 0.0f;
        uint32_t nfin_loc = 0u;

        #pragma unroll
        for (int p = 0; p < 10; ++p) {
            const uint32_t g = onda + uint32_t(p) * 8u;
            if (g < num_grupos) {
                const uint32_t col = g * 256u + lane * 8u;
                const uint4 gv = *reinterpret_cast<const uint4*>(gate_row + col);
                const uint4 uv = *reinterpret_cast<const uint4*>(up_row + col);
                const uint32_t gs[4] = {gv.x, gv.y, gv.z, gv.w};
                const uint32_t us[4] = {uv.x, uv.y, uv.z, uv.w};
                uint32_t ss[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float g0 = bf16_para_f32_g15(static_cast<uint16_t>(gs[j]));
                    const float g1 = bf16_para_f32_g15(static_cast<uint16_t>(gs[j] >> 16));
                    const float u0 = bf16_para_f32_g15(static_cast<uint16_t>(us[j]));
                    const float u1 = bf16_para_f32_g15(static_cast<uint16_t>(us[j] >> 16));
                    const uint16_t b0 = f32_para_bf16_g15((g0 / (1.0f + expf(-g0))) * u0);
                    const uint16_t b1 = f32_para_bf16_g15((g1 / (1.0f + expf(-g1))) * u1);
                    ss[j] = empacotar_bf16x2_g15(b0, b1);
                    const float y0 = bf16_para_f32_g15(b0);
                    const float y1 = bf16_para_f32_g15(b1);
                    if (!isfinite(y0) || !isfinite(y1)) nfin_loc = 1u;
                    const float a0 = fabsf(y0);
                    const float a1 = fabsf(y1);
                    const float am = (a0 > a1) ? a0 : a1;
                    if (am > amax_loc) amax_loc = am;
                }
                const uint4 sv = make_uint4(ss[0], ss[1], ss[2], ss[3]);
                swi_reg[p] = sv;
                if (dst_swi != nullptr && col < lim_swi) {
                    *reinterpret_cast<uint4*>(dst_swi + col) = sv;
                }
            } else {
                swi_reg[p] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        amax_loc = max_onda32_g15(amax_loc);
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) nfin_loc |= __shfl_xor(nfin_loc, off, 32);
        if (lane == 0u) {
            lds_amax[onda] = amax_loc;
            lds_nfin[onda] = nfin_loc;
        }
        __syncthreads();

        if (onda == 0u) {
            float mx = (lane < 8u) ? lds_amax[lane] : 0.0f;
            uint32_t nf = (lane < 8u) ? lds_nfin[lane] : 0u;
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                const float o = __shfl_xor(mx, off, 32);
                if (o > mx) mx = o;
                nf |= __shfl_xor(nf, off, 32);
            }
            if (lane == 0u) {
                const float sc = (nf != 0u) ? NAN : arredondar_escala_fp16_qat_g15(mx);
                lds_amax[0] = sc;
                scale_x_out[m] = sc;
            }
        }
        __syncthreads();

        const float scale_x = lds_amax[0];
        #pragma unroll
        for (int p = 0; p < 10; ++p) {
            const uint32_t g = onda + uint32_t(p) * 8u;
            if (g < num_grupos) {
                const uint32_t ss[4] = {swi_reg[p].x, swi_reg[p].y, swi_reg[p].z, swi_reg[p].w};
                int8_t q[8];
                int32_t s8 = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int8_t q0 = quantizar_escalar_qat_int8_g15(
                        bf16_para_f32_g15(static_cast<uint16_t>(ss[j])), scale_x);
                    const int8_t q1 = quantizar_escalar_qat_int8_g15(
                        bf16_para_f32_g15(static_cast<uint16_t>(ss[j] >> 16)), scale_x);
                    q[2 * j] = q0;
                    q[2 * j + 1] = q1;
                    s8 += int32_t(q0) + int32_t(q1);
                }
                *reinterpret_cast<uint2*>(dst_xq + g * 256u + lane * 8u) = make_uint2(
                    empacotar_i8x4_u32_g15(q[0], q[1], q[2], q[3]),
                    empacotar_i8x4_u32_g15(q[4], q[5], q[6], q[7]));
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    s8 += __shfl_xor(s8, off, 32);
                }
                if (lane == 0u) {
                    dst_sx[g] = s8;
                }
            }
        }
        return;
    }

    float amax_loc = 0.0f;
    uint32_t nfin_loc = 0u;
    for (uint32_t c = tid * 8u; c < inter; c += 2048u) {
        const uint4 gv = *reinterpret_cast<const uint4*>(gate_row + c);
        const uint4 uv = *reinterpret_cast<const uint4*>(up_row + c);
        const uint32_t gs[4] = {gv.x, gv.y, gv.z, gv.w};
        const uint32_t us[4] = {uv.x, uv.y, uv.z, uv.w};
        uint32_t ss[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float g0 = bf16_para_f32_g15(static_cast<uint16_t>(gs[j]));
            const float g1 = bf16_para_f32_g15(static_cast<uint16_t>(gs[j] >> 16));
            const float u0 = bf16_para_f32_g15(static_cast<uint16_t>(us[j]));
            const float u1 = bf16_para_f32_g15(static_cast<uint16_t>(us[j] >> 16));
            const uint16_t b0 = f32_para_bf16_g15((g0 / (1.0f + expf(-g0))) * u0);
            const uint16_t b1 = f32_para_bf16_g15((g1 / (1.0f + expf(-g1))) * u1);
            ss[j] = empacotar_bf16x2_g15(b0, b1);
            const float y0 = bf16_para_f32_g15(b0);
            const float y1 = bf16_para_f32_g15(b1);
            if (!isfinite(y0) || !isfinite(y1)) nfin_loc = 1u;
            const float a0 = fabsf(y0);
            const float a1 = fabsf(y1);
            const float am = (a0 > a1) ? a0 : a1;
            if (am > amax_loc) amax_loc = am;
        }
        if (dst_swi != nullptr && c < lim_swi) {
            *reinterpret_cast<uint4*>(dst_swi + c) = make_uint4(ss[0], ss[1], ss[2], ss[3]);
        }
    }

    amax_loc = max_onda32_g15(amax_loc);
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) nfin_loc |= __shfl_xor(nfin_loc, off, 32);
    if (lane == 0u) {
        lds_amax[onda] = amax_loc;
        lds_nfin[onda] = nfin_loc;
    }
    __syncthreads();
    if (onda == 0u) {
        float mx = (lane < 8u) ? lds_amax[lane] : 0.0f;
        uint32_t nf = (lane < 8u) ? lds_nfin[lane] : 0u;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            const float o = __shfl_xor(mx, off, 32);
            if (o > mx) mx = o;
            nf |= __shfl_xor(nf, off, 32);
        }
        if (lane == 0u) {
            const float sc = (nf != 0u) ? NAN : arredondar_escala_fp16_qat_g15(mx);
            lds_amax[0] = sc;
            scale_x_out[m] = sc;
        }
    }
    __syncthreads();
    const float scale_x = lds_amax[0];
    for (uint32_t g = onda; g < num_grupos; g += 8u) {
        const uint32_t col = g * 256u + lane * 8u;
        uint32_t ss[4];
        if (dst_swi != nullptr && col < lim_swi) {
            const uint4 sv = *reinterpret_cast<const uint4*>(dst_swi + col);
            ss[0] = sv.x; ss[1] = sv.y; ss[2] = sv.z; ss[3] = sv.w;
        } else {
            const uint4 gv = *reinterpret_cast<const uint4*>(gate_row + col);
            const uint4 uv = *reinterpret_cast<const uint4*>(up_row + col);
            const uint32_t gs[4] = {gv.x, gv.y, gv.z, gv.w};
            const uint32_t us[4] = {uv.x, uv.y, uv.z, uv.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g0 = bf16_para_f32_g15(static_cast<uint16_t>(gs[j]));
                const float g1 = bf16_para_f32_g15(static_cast<uint16_t>(gs[j] >> 16));
                const float u0 = bf16_para_f32_g15(static_cast<uint16_t>(us[j]));
                const float u1 = bf16_para_f32_g15(static_cast<uint16_t>(us[j] >> 16));
                ss[j] = empacotar_bf16x2_g15(
                    f32_para_bf16_g15((g0 / (1.0f + expf(-g0))) * u0),
                    f32_para_bf16_g15((g1 / (1.0f + expf(-g1))) * u1));
            }
        }
        int8_t q[8];
        int32_t s8 = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int8_t q0 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(ss[j])), scale_x);
            const int8_t q1 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(ss[j] >> 16)), scale_x);
            q[2 * j] = q0;
            q[2 * j + 1] = q1;
            s8 += int32_t(q0) + int32_t(q1);
        }
        *reinterpret_cast<uint2*>(dst_xq + col) = make_uint2(
            empacotar_i8x4_u32_g15(q[0], q[1], q[2], q[3]),
            empacotar_i8x4_u32_g15(q[4], q[5], q[6], q[7]));
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            s8 += __shfl_xor(s8, off, 32);
        }
        if (lane == 0u) {
            dst_sx[g] = s8;
        }
    }
}

/**
 * Especialização larga (`1.024` threads = `32` ondas `wave32` por CTA, `3` passes em registradores `swi_reg[3]`) da
 * fusão `SwiGLU + Quantização Dinâmica QAT INT8 + soma_x` para lotes curtos (`M <= 32`, ex.: `Decode M = 1` e
 * `Verify M = 16`), multiplicando por `4,0×` o paralelismo de ondas/VMEM/SFU (`512` vs `128` ondas em `M = 16`) com
 * paridade `0 ULP` bit a bit frente a `glimmer15_swiglu_quantizar_qat_int8_g15`.
 *
 * @param gate `[m_real, passo_entrada]` BF16 início de `gate`
 * @param up `[m_real, passo_entrada]` BF16 início de `up`
 * @param m_real linhas `M` ativas (`1 .. 32`)
 * @param inter largura intermediária `I` (`% 256 == 0`, `<= 24.576`)
 * @param passo_entrada stride BF16 de `gate` e `up`
 * @param x_q_out `[m_real, inter]` `int8_t` saída quantizada QAT
 * @param scale_x_out `[m_real]` `float` escala por token arredondada a `FP16`
 * @param soma_x_out `[m_real, inter / 256]` `int32_t` soma exata por grupo de `256` colunas
 * @param d_swiglu_bf16_out `[m_real, passo_swiglu]` BF16 saída opcional (`nullptr` em passos sem NPU)
 * @param passo_swiglu stride BF16 de `d_swiglu_bf16_out` (`0` usa `inter`)
 * @param cols_bf16_limite quantidade máxima de colunas iniciais gravadas em `d_swiglu_bf16_out` (`0` grava `inter`)
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(m_real)`, Block: `(1024)` (`32` ondas/CTA, `LDS = 256 B`, `~50` VGPRs `<= 64`, `0 B/lane` scratch e
 *   `0` spill em `gfx1150`, `gfx1151` e `gfx1152`).
 */
__global__ __launch_bounds__(1024, 8)
inline void glimmer15_swiglu_quantizar_qat_int8_m16_1024_g15(
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ up,
    uint32_t m_real,
    uint32_t inter,
    uint32_t passo_entrada,
    int8_t* __restrict__ x_q_out,
    float* __restrict__ scale_x_out,
    int32_t* __restrict__ soma_x_out,
    uint16_t* __restrict__ d_swiglu_bf16_out = nullptr,
    uint32_t passo_swiglu = 0u,
    uint32_t cols_bf16_limite = 0u
) {
    const uint32_t m = blockIdx.x;
    if (m >= m_real) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;   // 0..31
    const uint32_t lane = tid & 31u;  // 0..31
    const uint32_t num_grupos = inter >> 8;
    const uint32_t stride_swi = (passo_swiglu != 0u) ? passo_swiglu : inter;
    const uint32_t lim_swi = (cols_bf16_limite != 0u && cols_bf16_limite < inter) ? cols_bf16_limite : inter;

    const uint16_t* gate_row = gate + uint64_t(m) * uint64_t(passo_entrada);
    const uint16_t* up_row = up + uint64_t(m) * uint64_t(passo_entrada);
    uint16_t* dst_swi = (d_swiglu_bf16_out != nullptr)
        ? (d_swiglu_bf16_out + uint64_t(m) * uint64_t(stride_swi))
        : nullptr;
    int8_t* dst_xq = x_q_out + size_t(m) * size_t(inter);
    int32_t* dst_sx = soma_x_out + size_t(m) * size_t(num_grupos);

    __shared__ float lds_amax[32];
    __shared__ uint32_t lds_nfin[32];

    uint4 swi_reg[3];
    float amax_loc = 0.0f;
    uint32_t nfin_loc = 0u;

    #pragma unroll
    for (int p = 0; p < 3; ++p) {
        const uint32_t g = onda + uint32_t(p) * 32u;
        if (g < num_grupos) {
            const uint32_t col = g * 256u + lane * 8u;
            const uint4 gv = *reinterpret_cast<const uint4*>(gate_row + col);
            const uint4 uv = *reinterpret_cast<const uint4*>(up_row + col);
            const uint32_t gs[4] = {gv.x, gv.y, gv.z, gv.w};
            const uint32_t us[4] = {uv.x, uv.y, uv.z, uv.w};
            uint32_t ss[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g0 = bf16_para_f32_g15(static_cast<uint16_t>(gs[j]));
                const float g1 = bf16_para_f32_g15(static_cast<uint16_t>(gs[j] >> 16));
                const float u0 = bf16_para_f32_g15(static_cast<uint16_t>(us[j]));
                const float u1 = bf16_para_f32_g15(static_cast<uint16_t>(us[j] >> 16));
                const uint16_t b0 = f32_para_bf16_g15((g0 / (1.0f + expf(-g0))) * u0);
                const uint16_t b1 = f32_para_bf16_g15((g1 / (1.0f + expf(-g1))) * u1);
                ss[j] = empacotar_bf16x2_g15(b0, b1);
                const float y0 = bf16_para_f32_g15(b0);
                const float y1 = bf16_para_f32_g15(b1);
                if (!isfinite(y0) || !isfinite(y1)) nfin_loc = 1u;
                const float a0 = fabsf(y0);
                const float a1 = fabsf(y1);
                const float am = (a0 > a1) ? a0 : a1;
                if (am > amax_loc) amax_loc = am;
            }
            const uint4 sv = make_uint4(ss[0], ss[1], ss[2], ss[3]);
            swi_reg[p] = sv;
            if (dst_swi != nullptr && col < lim_swi) {
                *reinterpret_cast<uint4*>(dst_swi + col) = sv;
            }
        } else {
            swi_reg[p] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    amax_loc = max_onda32_g15(amax_loc);
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) nfin_loc |= __shfl_xor(nfin_loc, off, 32);
    if (lane == 0u) {
        lds_amax[onda] = amax_loc;
        lds_nfin[onda] = nfin_loc;
    }
    __syncthreads();

    if (onda == 0u) {
        const float mx = max_onda32_g15(lds_amax[lane]);
        uint32_t nf = lds_nfin[lane];
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) nf |= __shfl_xor(nf, off, 32);
        if (lane == 0u) {
            const float sc = (nf != 0u) ? NAN : arredondar_escala_fp16_qat_g15(mx);
            lds_amax[0] = sc;
            scale_x_out[m] = sc;
        }
    }
    __syncthreads();

    const float scale_x = lds_amax[0];
    #pragma unroll
    for (int p = 0; p < 3; ++p) {
        const uint32_t g = onda + uint32_t(p) * 32u;
        if (g < num_grupos) {
            const uint32_t ss[4] = {swi_reg[p].x, swi_reg[p].y, swi_reg[p].z, swi_reg[p].w};
            int8_t q[8];
            int32_t s8 = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int8_t q0 = quantizar_escalar_qat_int8_g15(
                    bf16_para_f32_g15(static_cast<uint16_t>(ss[j])), scale_x);
                const int8_t q1 = quantizar_escalar_qat_int8_g15(
                    bf16_para_f32_g15(static_cast<uint16_t>(ss[j] >> 16)), scale_x);
                q[2 * j] = q0;
                q[2 * j + 1] = q1;
                s8 += int32_t(q0) + int32_t(q1);
            }
            *reinterpret_cast<uint2*>(dst_xq + g * 256u + lane * 8u) = make_uint2(
                empacotar_i8x4_u32_g15(q[0], q[1], q[2], q[3]),
                empacotar_i8x4_u32_g15(q[4], q[5], q[6], q[7]));
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                s8 += __shfl_xor(s8, off, 32);
            }
            if (lane == 0u) {
                dst_sx[g] = s8;
            }
        }
    }
}

/**
 * GEMV `M = 1` QAT `INT4w × INT8a` de `0` LDS e `0` barreiras sobre ativações `(x_q, scale_x, soma_x)` já quantizadas.
 *
 * @param mat matriz residente em `FormatoMatrizGlimmer15::FractionalQ4G256`
 * @param x_q `[passo_xq]` `int8_t` linha do token já quantizada
 * @param scale_x `[1]` `float` escala `FP16->FP32` do token
 * @param soma_x `[passo_xq / 256]` `int32_t` somas exatas por grupo de `256` colunas
 * @param desl_xq deslocamento inicial de coluna em `x_q` (`% 256 == 0`)
 * @param Y `[N_saida]` BF16 vetor de saída
 * @param desl_n primeira linha `N` em `mat` (`% 16 == 0`)
 * @param n_fatia quantidade de linhas `N` a calcular (`% 16 == 0`)
 * @param desl_k coluna inicial `K` em `mat` (`% 256 == 0`)
 * @param k_fatia largura de redução `K` (`% 256 == 0`)
 * @param desl_y deslocamento inicial em `Y`
 * @param acumular verdadeiro para somar `+=` sobre `Y[desl_y + row_n_rel]`
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `((n_fatia + 31) / 32)`, Block: `(256)` (`8` ondas `wave32`, `32` canais `N` = `2` ladrilhos `N16` por CTA).
 *   Cada `wave32` (`l4 = lane & 3`, `sub_k32 = lane >> 2`) lê `8` cache lines de `64 B` `100%` preenchidas no layout
 *   `N16×K32Split16`, reduz as `256` colunas de cada grupo `g` em `INT32` exato via `3` `__shfl_xor` (`4, 8, 16`) sem LDS
 *   nem `__syncthreads()`, pré-carrega `g + 1` em registradores e acumula `g = 0 .. num_grupos - 1` com `fmaf` sequencial
 *   puro (`0 ULP` exato frente a `M >= 2`).
 */
__global__ __launch_bounds__(256, 8)
inline void glimmer15_gemv_fq4_int8a_x_pre_m1(
    MatrizDensaGlimmer15GPU mat,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ scale_x,
    const int32_t* __restrict__ soma_x,
    uint32_t desl_xq,
    uint16_t* __restrict__ Y,
    uint32_t desl_n,
    uint32_t n_fatia,
    uint32_t desl_k,
    uint32_t k_fatia,
    uint32_t desl_y,
    bool acumular
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t metade_cta = onda >> 2;
    const uint32_t bn16_rel = blockIdx.x * 2u + metade_cta;
    if ((bn16_rel << 4) >= n_fatia) return;

    const uint32_t q_onda = onda & 3u;
    const uint32_t l4 = lane & 3u;
    const uint32_t sub_k32 = lane >> 2;
    const uint32_t l16 = q_onda * 4u + l4;
    const uint32_t row_n_rel = (bn16_rel << 4) + l16;
    const uint32_t row_n_abs = desl_n + row_n_rel;
    const uint32_t bn16_abs = (desl_n >> 4) + bn16_rel;

    const uint32_t num_grupos = k_fatia >> 8;
    const size_t blocos_k32_mat = size_t(mat.colunas >> 5);
    const size_t grupos_mat = size_t(mat.colunas >> 8);
    const uint32_t g_mat_ini = desl_k >> 8;

    const uint4* __restrict__ ptr_w =
        reinterpret_cast<const uint4*>(mat.dados) +
        (size_t(bn16_abs) * blocos_k32_mat + size_t(g_mat_ini) * 8u + size_t(sub_k32)) * 16u + size_t(l16);
    const uint4* __restrict__ ptr_xq =
        reinterpret_cast<const uint4*>(x_q + size_t(desl_xq) + size_t(sub_k32) * 32u);
    const uint32_t* __restrict__ ptr_so =
        mat.escalas_so_f16x2 + size_t(row_n_abs) * grupos_mat + size_t(g_mat_ini);
    const int32_t* __restrict__ ptr_sx = soma_x + (size_t(desl_xq) >> 8);

    uint4 w_cur = ptr_w[0];
    uint4 x0_cur = ptr_xq[0];
    uint4 x1_cur = ptr_xq[1];
    uint32_t so_cur = (lane < 4u) ? ptr_so[0] : 0u;
    int32_t sx_cur = (lane < 4u) ? ptr_sx[0] : 0;

    float soma_seq = 0.0f;

    #pragma unroll 1
    for (uint32_t g = 0u; g < num_grupos; ++g) {
        uint4 w_nxt{0u, 0u, 0u, 0u};
        uint4 x0_nxt{0u, 0u, 0u, 0u};
        uint4 x1_nxt{0u, 0u, 0u, 0u};
        uint32_t so_nxt = 0u;
        int32_t sx_nxt = 0;
        if (g + 1u < num_grupos) {
            const size_t off_w = size_t(g + 1u) * 128u;
            const size_t off_x = size_t(g + 1u) * 16u;
            w_nxt = ptr_w[off_w];
            x0_nxt = ptr_xq[off_x];
            x1_nxt = ptr_xq[off_x + 1u];
            if (lane < 4u) {
                so_nxt = ptr_so[g + 1u];
                sx_nxt = ptr_sx[g + 1u];
            }
        }

        v4i32_g15 w_lo;
        v4i32_g15 w_hi;
        desempacotar_fq4_u4_em_2x_v4i32_g15(w_cur, w_lo, w_hi);

        int32_t acc = 0;
        acc = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(x0_cur.x), false, w_lo[0], acc, false);
        acc = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(x0_cur.y), false, w_lo[1], acc, false);
        acc = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(x0_cur.z), false, w_lo[2], acc, false);
        acc = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(x0_cur.w), false, w_lo[3], acc, false);
        acc = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(x1_cur.x), false, w_hi[0], acc, false);
        acc = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(x1_cur.y), false, w_hi[1], acc, false);
        acc = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(x1_cur.z), false, w_hi[2], acc, false);
        acc = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(x1_cur.w), false, w_hi[3], acc, false);

        acc += __shfl_xor(acc, 4, 32);
        acc += __shfl_xor(acc, 8, 32);
        acc += __shfl_xor(acc, 16, 32);

        if (lane < 4u) {
            float sc_w = 0.0f;
            float off_w = 0.0f;
            extrair_scale_offset_fq4_g15(so_cur, sc_w, off_w);
            soma_seq = fmaf(static_cast<float>(acc) + off_w * static_cast<float>(sx_cur), sc_w, soma_seq);
        }

        w_cur = w_nxt;
        x0_cur = x0_nxt;
        x1_cur = x1_nxt;
        so_cur = so_nxt;
        sx_cur = sx_nxt;
    }

    if (lane < 4u) {
        float val = soma_seq * scale_x[0];
        uint16_t* dst_y = Y + desl_y + row_n_rel;
        if (acumular) val += bf16_para_f32_g15(*dst_y);
        *dst_y = f32_para_bf16_g15(val);
    }
}

/**
 * GEMV dedicado `M = 1` QAT `INT4w × INT8a` (`__launch_bounds__(256, 8)`) sobre layout `N16×K32Split16` (`FractionalQ4G256`).
 *
 * @param mat matriz residente em `FormatoMatrizGlimmer15::FractionalQ4G256`
 * @param X `[passo_x]` BF16 vetor de ativação do token
 * @param Y `[N_saida]` BF16 vetor de saída
 * @param desl_n primeira linha `N` (`% 16 == 0`)
 * @param n_fatia quantidade de linhas `N` (`% 16 == 0`)
 * @param desl_k coluna inicial `K` (`% 256 == 0`)
 * @param k_fatia largura de redução `K` (`% 256 == 0`, arbitrária sem teto de `19.968`)
 * @param desl_y deslocamento inicial em `Y`
 * @param acumular verdadeiro para somar `+=` sobre `Y[desl_y + lin_rel]`
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `((n_fatia + 31) / 32)`, Block: `(256)` (`8` ondas `wave32`, `32` canais `N` = `2` ladrilhos `N16` por CTA).
 *   Calcula `scale_x` em `FP16` no prólogo (`64 B` LDS) e executa todo o laço `g = 0 .. num_grupos - 1` com `0` barreiras
 *   `__syncthreads()`, quantizando `256` elementos `BF16` cooperativamente dentro de cada `wave32` via `__shfl`, lendo
 *   cache lines de `64 B` `100%` coalescidas de `W` com prefetch de `g + 1` em registradores e somando `fmaf` em ordem
 *   estritamente sequencial (`0 ULP` exato frente a `M >= 2`).
 */
__global__ __launch_bounds__(256, 8)
inline void glimmer15_gemv_fq4_int8a_m1(
    MatrizDensaGlimmer15GPU mat,
    const uint16_t* __restrict__ X,
    uint16_t* __restrict__ Y,
    uint32_t desl_n,
    uint32_t n_fatia,
    uint32_t desl_k,
    uint32_t k_fatia,
    uint32_t desl_y,
    bool acumular
) {
    if ((blockIdx.x * 32u) >= n_fatia) return;

    __shared__ float lds_amax[8];
    __shared__ uint32_t lds_nfin[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint16_t* x_base = X + uint64_t(desl_k);

    float amax_loc = 0.0f;
    uint32_t nfin_loc = 0u;
    for (uint32_t c = tid * 8u; c < k_fatia; c += 2048u) {
        const uint4 xv = *reinterpret_cast<const uint4*>(x_base + c);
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
    for (int off = 16; off >= 1; off >>= 1) nfin_loc |= __shfl_xor(nfin_loc, off, 32);
    if (lane == 0u) {
        lds_amax[onda] = amax_loc;
        lds_nfin[onda] = nfin_loc;
    }
    __syncthreads();

    if (onda == 0u) {
        float mx = (lane < 8u) ? lds_amax[lane] : 0.0f;
        uint32_t nf = (lane < 8u) ? lds_nfin[lane] : 0u;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            const float o = __shfl_xor(mx, off, 32);
            if (o > mx) mx = o;
            nf |= __shfl_xor(nf, off, 32);
        }
        if (lane == 0u) {
            lds_amax[0] = (nf != 0u) ? NAN : arredondar_escala_fp16_qat_g15(mx);
        }
    }
    __syncthreads();

    const uint32_t metade_cta = onda >> 2;
    const uint32_t bn16_rel = blockIdx.x * 2u + metade_cta;
    if ((bn16_rel << 4) >= n_fatia) return;

    const float scale_x = lds_amax[0];
    const uint32_t q_onda = onda & 3u;
    const uint32_t l4 = lane & 3u;
    const uint32_t sub_k32 = lane >> 2;
    const uint32_t base_q = lane & ~3u;
    const uint32_t l16 = q_onda * 4u + l4;
    const uint32_t row_n_rel = (bn16_rel << 4) + l16;
    const uint32_t row_n_abs = desl_n + row_n_rel;
    const uint32_t bn16_abs = (desl_n >> 4) + bn16_rel;

    const uint32_t num_grupos = k_fatia >> 8;
    const size_t blocos_k32_mat = size_t(mat.colunas >> 5);
    const size_t grupos_mat = size_t(mat.colunas >> 8);
    const uint32_t g_mat_ini = desl_k >> 8;

    const uint4* __restrict__ ptr_w =
        reinterpret_cast<const uint4*>(mat.dados) +
        (size_t(bn16_abs) * blocos_k32_mat + size_t(g_mat_ini) * 8u + size_t(sub_k32)) * 16u + size_t(l16);
    const uint32_t* __restrict__ ptr_so =
        mat.escalas_so_f16x2 + size_t(row_n_abs) * grupos_mat + size_t(g_mat_ini);

    uint4 w_cur = ptr_w[0];
    uint4 xbf_cur = *reinterpret_cast<const uint4*>(x_base + lane * 8u);
    uint32_t so_cur = (lane < 4u) ? ptr_so[0] : 0u;

    float soma_seq = 0.0f;

    #pragma unroll 1
    for (uint32_t g = 0u; g < num_grupos; ++g) {
        uint4 w_nxt{0u, 0u, 0u, 0u};
        uint4 xbf_nxt{0u, 0u, 0u, 0u};
        uint32_t so_nxt = 0u;
        if (g + 1u < num_grupos) {
            w_nxt = ptr_w[size_t(g + 1u) * 128u];
            xbf_nxt = *reinterpret_cast<const uint4*>(x_base + (g + 1u) * 256u + lane * 8u);
            if (lane < 4u) {
                so_nxt = ptr_so[g + 1u];
            }
        }

        const uint32_t xs[4] = {xbf_cur.x, xbf_cur.y, xbf_cur.z, xbf_cur.w};
        int8_t q8[8];
        int32_t s8 = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int8_t q0 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(xs[j])), scale_x);
            const int8_t q1 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(xs[j] >> 16)), scale_x);
            q8[2 * j] = q0;
            q8[2 * j + 1] = q1;
            s8 += int32_t(q0) + int32_t(q1);
        }
        const int32_t q_lo4 = static_cast<int32_t>(empacotar_i8x4_u32_g15(q8[0], q8[1], q8[2], q8[3]));
        const int32_t q_hi4 = static_cast<int32_t>(empacotar_i8x4_u32_g15(q8[4], q8[5], q8[6], q8[7]));
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            s8 += __shfl_xor(s8, off, 32);
        }

        const int32_t x0 = __shfl(q_lo4, static_cast<int>(base_q + 0u), 32);
        const int32_t x1 = __shfl(q_hi4, static_cast<int>(base_q + 0u), 32);
        const int32_t x2 = __shfl(q_lo4, static_cast<int>(base_q + 1u), 32);
        const int32_t x3 = __shfl(q_hi4, static_cast<int>(base_q + 1u), 32);
        const int32_t x4 = __shfl(q_lo4, static_cast<int>(base_q + 2u), 32);
        const int32_t x5 = __shfl(q_hi4, static_cast<int>(base_q + 2u), 32);
        const int32_t x6 = __shfl(q_lo4, static_cast<int>(base_q + 3u), 32);
        const int32_t x7 = __shfl(q_hi4, static_cast<int>(base_q + 3u), 32);

        v4i32_g15 w_lo;
        v4i32_g15 w_hi;
        desempacotar_fq4_u4_em_2x_v4i32_g15(w_cur, w_lo, w_hi);

        int32_t acc = 0;
        acc = __builtin_amdgcn_sudot4(true, x0, false, w_lo[0], acc, false);
        acc = __builtin_amdgcn_sudot4(true, x1, false, w_lo[1], acc, false);
        acc = __builtin_amdgcn_sudot4(true, x2, false, w_lo[2], acc, false);
        acc = __builtin_amdgcn_sudot4(true, x3, false, w_lo[3], acc, false);
        acc = __builtin_amdgcn_sudot4(true, x4, false, w_hi[0], acc, false);
        acc = __builtin_amdgcn_sudot4(true, x5, false, w_hi[1], acc, false);
        acc = __builtin_amdgcn_sudot4(true, x6, false, w_hi[2], acc, false);
        acc = __builtin_amdgcn_sudot4(true, x7, false, w_hi[3], acc, false);

        acc += __shfl_xor(acc, 4, 32);
        acc += __shfl_xor(acc, 8, 32);
        acc += __shfl_xor(acc, 16, 32);

        if (lane < 4u) {
            float sc_w = 0.0f;
            float off_w = 0.0f;
            extrair_scale_offset_fq4_g15(so_cur, sc_w, off_w);
            soma_seq = fmaf(static_cast<float>(acc) + off_w * static_cast<float>(s8), sc_w, soma_seq);
        }

        w_cur = w_nxt;
        xbf_cur = xbf_nxt;
        so_cur = so_nxt;
    }

    if (lane < 4u) {
        float val = soma_seq * scale_x;
        uint16_t* dst_y = Y + desl_y + row_n_rel;
        if (acumular) val += bf16_para_f32_g15(*dst_y);
        *dst_y = f32_para_bf16_g15(val);
    }
}

/**
 * GEMM WMMA QAT `INT4w × INT8a` (`BM = 16, BN = 64, BK = 256`, `8` ondas com `Split-K2` em `INT32` exato por grupo `gs = 256`)
 * para lotes curtos `2 <= M <= 16` (`verify T = 16`).
 *
 * @param mat matriz residente em `FormatoMatrizGlimmer15::FractionalQ4G256`
 * @param X `[m_real, passo_x]` BF16 entrada (`nullptr` quando `x_q_pre != nullptr`)
 * @param x_q_pre `[m_real, passo_xq]` `int8_t` pré-quantizado opcional (`nullptr` ativa quantização cooperativa in-CTA)
 * @param scale_x_pre `[m_real]` `float` escalas pré-calculadas opcionais
 * @param soma_x_pre `[m_real, passo_xq / 256]` `int32_t` somas por grupo pré-calculadas opcionais
 * @param Y `[m_real, passo_y]` BF16 saída
 * @param m_real linhas `M` válidas
 * @param passo_x stride BF16 de `X`
 * @param passo_xq stride `int8_t` de `x_q_pre`
 * @param desl_xq coluna inicial em `x_q_pre` (`% 256 == 0`)
 * @param passo_y stride BF16 de `Y`
 * @param desl_n primeira linha `N` em `mat` (`% 16 == 0`)
 * @param n_fatia quantidade de colunas `N` a calcular (`% 16 == 0`)
 * @param desl_k coluna inicial `K` em `mat` e `X` (`% 256 == 0`)
 * @param k_fatia largura `K` da redução (`% 256 == 0`)
 * @param desl_y coluna inicial de escrita em `Y`
 * @param acumular verdadeiro para somar `+=` sobre `Y`
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `((n_fatia + 63) / 64, (m_real + 15) / 16)`, Block: `(256)` (`9.408 B <= 10.922 B` de LDS -> `6`
 *   CTAs/WGP = `48` ondas/WGP = `120` CTAs simultâneos na `gfx1151`, `4` CTAs/WGP em `gfx1150`/`gfx1152`, `0 B/lane`
 *   spill). Mantém prefetch global VMEM de `g + 1` (`nxt_a`, `nxt_b0`, `nxt_b1`, `nxt_sx`, `nxt_so`) sobreposto às `8`
 *   WMMAs com ping-pong `lds_sx[2][16]` / `lds_so[2][64]` e `lds_a[16][17]` + `lds_red_i32[16][68]` enxutos (`0 ULP`).
 */
__global__ __launch_bounds__(256, 4)
inline void glimmer15_wmma_fq4_int8a_m16(
    MatrizDensaGlimmer15GPU mat,
    const uint16_t* __restrict__ X,
    const int8_t* __restrict__ x_q_pre,
    const float* __restrict__ scale_x_pre,
    const int32_t* __restrict__ soma_x_pre,
    uint16_t* __restrict__ Y,
    uint32_t m_real,
    uint32_t passo_x,
    uint32_t passo_xq,
    uint32_t desl_xq,
    uint32_t passo_y,
    uint32_t desl_n,
    uint32_t n_fatia,
    uint32_t desl_k,
    uint32_t k_fatia,
    uint32_t desl_y,
    bool acumular
) {
    const uint32_t base_n = blockIdx.x * 64u;
    const uint32_t base_m = blockIdx.y * 16u;
    if (base_n >= n_fatia || base_m >= m_real) return;

    __shared__ alignas(16) uint4 lds_a[16][17];      // 4.352 B: [sub_k16][m_loc] sem conflito de bancos
    __shared__ int32_t lds_red_i32[16][68];          // 4.352 B: Split-K2 INT32 com pad +4
    __shared__ int32_t lds_sx[2][16];                // 128 B: ping-pong [g & 1][m_loc]
    __shared__ float lds_scale_x[16];                // 64 B
    __shared__ uint32_t lds_so[2][64];               // 512 B: ping-pong [g & 1][n_col] (LDS total = 9.408 B -> 6 CTAs/WGP!)

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t metade = lane >> 4;
    const uint32_t metade_k = onda >> 2;  // 0 (tk32 = 0..3) ou 1 (tk32 = 4..7)
    const uint32_t wn = onda & 3u;        // 0..3 (ladrilho N16 dentro de BN=64)

    const uint32_t r_m = tid >> 4;        // 0..15 (1 meia-onda por linha M do ladrilho!)
    const uint32_t sub_k16 = tid & 15u;   // 0..15 (16 elementos por thread = 256 colunas por linha M!)

    if (x_q_pre != nullptr) {
        if (tid < 16u) {
            const uint32_t m_abs = base_m + tid;
            lds_scale_x[tid] = (m_abs < m_real) ? scale_x_pre[m_abs] : 0.0f;
        }
    } else {
        const uint32_t m_abs = base_m + r_m;
        float amax_loc = 0.0f;
        uint32_t nfin_loc = 0u;
        if (m_abs < m_real) {
            const uint16_t* src_row = X + uint64_t(m_abs) * uint64_t(passo_x) + uint64_t(desl_k);
            for (uint32_t c = sub_k16 * 8u; c < k_fatia; c += 128u) {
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
        if (sub_k16 == 0u) {
            lds_scale_x[r_m] = (m_abs >= m_real)
                ? 0.0f
                : ((nfin_loc != 0u) ? NAN : arredondar_escala_fp16_qat_g15(amax_loc));
        }
    }

    const uint32_t num_grupos = k_fatia >> 8;
    const size_t blocos_k32_mat = size_t(mat.colunas >> 5);
    const size_t grupos_mat = size_t(mat.colunas >> 8);
    const size_t grupos_xq = (x_q_pre != nullptr) ? size_t(passo_xq >> 8) : 0u;
    const uint32_t g_mat_ini = desl_k >> 8;
    const uint32_t g_xq_ini = desl_xq >> 8;

    const bool onda_n_valida = (base_n + wn * 16u < n_fatia);
    const uint32_t bn16_onda = ((desl_n + base_n) >> 4) + wn;
    const uint32_t tk32_onda0 = metade_k * 4u + metade;
    const uint32_t tk32_onda1 = metade_k * 4u + 2u + metade;
    const uint4* const base_w_onda =
        reinterpret_cast<const uint4*>(mat.dados) + size_t(bn16_onda) * blocos_k32_mat * 16u + size_t(l16);

    auto acumular_4k32_onda = [&](const uint4& rb0, const uint4& rb1)
        __attribute__((always_inline)) -> v8i32_g15 {
        v8i32_g15 acc_i32 = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint4 pks[2] = {rb0, rb1};
        #pragma unroll
        for (uint32_t par = 0u; par < 2u; ++par) {
            v4i32_g15 meu_lo;
            v4i32_g15 meu_hi;
            desempacotar_fq4_u4_em_2x_v4i32_g15(pks[par], meu_lo, meu_hi);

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

            const uint32_t tk_par = metade_k * 4u + par * 2u;
            const v4i32_g15 fa0_lo = *reinterpret_cast<const v4i32_g15*>(&lds_a[tk_par * 2u + 0u][l16]);
            const v4i32_g15 fa0_hi = *reinterpret_cast<const v4i32_g15*>(&lds_a[tk_par * 2u + 1u][l16]);
            const v4i32_g15 fa1_lo = *reinterpret_cast<const v4i32_g15*>(&lds_a[tk_par * 2u + 2u][l16]);
            const v4i32_g15 fa1_hi = *reinterpret_cast<const v4i32_g15*>(&lds_a[tk_par * 2u + 3u][l16]);
            acc_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0_lo, false, fb0_lo, acc_i32, false);
            acc_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0_hi, false, fb0_hi, acc_i32, false);
            acc_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1_lo, false, fb1_lo, acc_i32, false);
            acc_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1_hi, false, fb1_hi, acc_i32, false);
        }
        return acc_i32;
    };

    v8f32_g15 acc_f32 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (x_q_pre != nullptr) {
        const uint32_t m_abs_a = base_m + r_m;
        auto pedir_grupo_pre = [&](uint32_t g, uint4& ra, uint4& rb0, uint4& rb1, int32_t& rsx, uint32_t& rso)
            __attribute__((always_inline)) {
            const uint32_t g_mat = g_mat_ini + g;
            ra = {0u, 0u, 0u, 0u};
            if (m_abs_a < m_real) {
                ra = *reinterpret_cast<const uint4*>(
                    x_q_pre + size_t(m_abs_a) * size_t(passo_xq) + size_t(desl_xq) + g * 256u + sub_k16 * 16u);
            }
            if (onda_n_valida) {
                const size_t off_g = size_t(g_mat) * 128u;
                rb0 = base_w_onda[off_g + tk32_onda0 * 16u];
                rb1 = base_w_onda[off_g + tk32_onda1 * 16u];
            } else {
                rb0 = {0u, 0u, 0u, 0u};
                rb1 = {0u, 0u, 0u, 0u};
            }
            rsx = 0;
            rso = 0u;
            if (tid < 16u) {
                const uint32_t mr = base_m + tid;
                rsx = (mr < m_real) ? soma_x_pre[size_t(mr) * grupos_xq + g_xq_ini + g] : 0;
            } else if (tid >= 64u && tid < 128u) {
                const uint32_t nc = tid - 64u;
                rso = (base_n + nc < n_fatia)
                    ? mat.escalas_so_f16x2[size_t(desl_n + base_n + nc) * grupos_mat + g_mat]
                    : 0u;
            }
        };

        auto publicar_meta_pre = [&](uint32_t slot_m, int32_t rsx, uint32_t rso)
            __attribute__((always_inline)) {
            if (tid < 16u) {
                lds_sx[slot_m][tid] = rsx;
            } else if (tid >= 64u && tid < 128u) {
                lds_so[slot_m][tid - 64u] = rso;
            }
        };

        uint4 cur_b0{0u, 0u, 0u, 0u};
        uint4 cur_b1{0u, 0u, 0u, 0u};
        if (num_grupos > 0u) {
            uint4 ra0;
            int32_t rsx0;
            uint32_t rso0;
            pedir_grupo_pre(0u, ra0, cur_b0, cur_b1, rsx0, rso0);
            lds_a[sub_k16][r_m] = ra0;
            publicar_meta_pre(0u, rsx0, rso0);
        }
        barreira_lds_g15();

        #pragma unroll 1
        for (uint32_t g = 0u; g < num_grupos; ++g) {
            const uint32_t slot_m = g & 1u;
            uint4 nxt_a{0u, 0u, 0u, 0u};
            uint4 nxt_b0{0u, 0u, 0u, 0u};
            uint4 nxt_b1{0u, 0u, 0u, 0u};
            int32_t nxt_sx = 0;
            uint32_t nxt_so = 0u;
            if (g + 1u < num_grupos) {
                pedir_grupo_pre(g + 1u, nxt_a, nxt_b0, nxt_b1, nxt_sx, nxt_so);
            }

            const v8i32_g15 acc_i32 = acumular_4k32_onda(cur_b0, cur_b1);

            if (metade_k == 1u) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    lds_red_i32[uint32_t(2 * r) + metade][wn * 16u + l16] = acc_i32[r];
                }
            }
            if (g + 1u < num_grupos) {
                publicar_meta_pre(slot_m ^ 1u, nxt_sx, nxt_so);
            }
            barreira_lds_g15();

            if (metade_k == 0u) {
                float sc_w = 0.0f;
                float off_w = 0.0f;
                extrair_scale_offset_fq4_g15(lds_so[slot_m][wn * 16u + l16], sc_w, off_w);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const uint32_t r_loc = uint32_t(2 * r) + metade;
                    const int32_t tot_i32 = acc_i32[r] + lds_red_i32[r_loc][wn * 16u + l16];
                    acc_f32[r] = fmaf(
                        static_cast<float>(tot_i32) + off_w * static_cast<float>(lds_sx[slot_m][r_loc]),
                        sc_w, acc_f32[r]);
                }
            }
            if (g + 1u < num_grupos) {
                lds_a[sub_k16][r_m] = nxt_a;
                cur_b0 = nxt_b0;
                cur_b1 = nxt_b1;
                barreira_lds_g15();
            }
        }
    } else {
        __syncthreads();
        for (uint32_t g = 0u; g < num_grupos; ++g) {
            const uint32_t g_mat = g_mat_ini + g;
            const uint32_t m_abs_a = base_m + r_m;

            uint32_t pk_q[4] = {0u, 0u, 0u, 0u};
            int32_t s16 = 0;
            if (m_abs_a < m_real) {
                const float sc_x = lds_scale_x[r_m];
                const uint16_t* src_x =
                    X + uint64_t(m_abs_a) * uint64_t(passo_x) + uint64_t(desl_k) + g * 256u + sub_k16 * 16u;
                const uint4 xv0 = *reinterpret_cast<const uint4*>(src_x);
                const uint4 xv1 = *reinterpret_cast<const uint4*>(src_x + 8u);
                const uint32_t xa[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const int8_t q0 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(xa[2 * w])), sc_x);
                    const int8_t q1 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(xa[2 * w] >> 16)), sc_x);
                    const int8_t q2 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(xa[2 * w + 1])), sc_x);
                    const int8_t q3 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(xa[2 * w + 1] >> 16)), sc_x);
                    s16 += int32_t(q0) + int32_t(q1) + int32_t(q2) + int32_t(q3);
                    pk_q[w] = empacotar_i8x4_u32_g15(q0, q1, q2, q3);
                }
            }
            lds_a[sub_k16][r_m] = make_uint4(pk_q[0], pk_q[1], pk_q[2], pk_q[3]);
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                s16 += __shfl_xor(s16, off, 32);
            }
            if (sub_k16 == 0u) {
                lds_sx[0][r_m] = s16;
            }

            uint4 rb0{0u, 0u, 0u, 0u};
            uint4 rb1{0u, 0u, 0u, 0u};
            if (onda_n_valida) {
                const size_t off_g = size_t(g_mat) * 128u;
                rb0 = base_w_onda[off_g + tk32_onda0 * 16u];
                rb1 = base_w_onda[off_g + tk32_onda1 * 16u];
            }
            if (tid < 64u) {
                lds_so[0][tid] = (base_n + tid < n_fatia)
                    ? mat.escalas_so_f16x2[size_t(desl_n + base_n + tid) * grupos_mat + g_mat]
                    : 0u;
            }
            barreira_lds_g15();

            const v8i32_g15 acc_i32 = acumular_4k32_onda(rb0, rb1);

            if (metade_k == 1u) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    lds_red_i32[uint32_t(2 * r) + metade][wn * 16u + l16] = acc_i32[r];
                }
            }
            barreira_lds_g15();

            if (metade_k == 0u) {
                float sc_w = 0.0f;
                float off_w = 0.0f;
                extrair_scale_offset_fq4_g15(lds_so[0][wn * 16u + l16], sc_w, off_w);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const uint32_t r_loc = uint32_t(2 * r) + metade;
                    const int32_t tot_i32 = acc_i32[r] + lds_red_i32[r_loc][wn * 16u + l16];
                    acc_f32[r] = fmaf(
                        static_cast<float>(tot_i32) + off_w * static_cast<float>(lds_sx[0][r_loc]), sc_w, acc_f32[r]);
                }
            }
            if (g + 1u < num_grupos) {
                barreira_lds_g15();
            }
        }
    }

    if (metade_k != 0u) return;
    const uint32_t n_rel = base_n + wn * 16u + l16;
    if (n_rel >= n_fatia) return;
    const uint32_t col_saida = desl_y + n_rel;

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const uint32_t r_loc = uint32_t(2 * r) + metade;
        const uint32_t m_abs = base_m + r_loc;
        if (m_abs < m_real) {
            float val = acc_f32[r] * lds_scale_x[r_loc];
            uint16_t* dst = Y + uint64_t(m_abs) * uint64_t(passo_y) + col_saida;
            if (acumular) val += bf16_para_f32_g15(*dst);
            *dst = f32_para_bf16_g15(val);
        }
    }
}

/**
 * GEMM WMMA pipelined QAT `INT4w × INT8a` (`MT = 128, NT ∈ {128, 256}, KT = 64`, `Block = 2 * NT` threads, estágio
 * único em LDS de **`16.384 B` (`NT=128` -> `4` CTAs/WGP = `32` ondas/WGP exatos!) ou `24.576 B` (`NT=256` -> `2` CTAs/WGP
 * = `32` ondas/WGP!)** na `gfx1151`) para lotes médios e prefill (`M > 192`), com desempacotamento cooperativo único de `B`
 * (`INT4 -> INT8`) antes da barreira (`0` VALU de unpack dentro do laço das `16` WMMAs), corte de `50%` nas releituras de
 * `A` em `NT = 256` (`PASSOS_A = 1`) e prefetch global `VMEM` de `kt + 1` em registradores sobreposto a `100%` das WMMAs
 * com `0` scratch/spill.
 *
 * @tparam NT largura de colunas `N` do ladrilho do CTA (`128u` -> `256` threads; `256u` -> `512` threads)
 * @param x_q `[m_real, passo_xq]` `int8_t` ativações quantizadas por `glimmer15_quantizar_x_qat_int8_g15`
 * @param scale_x `[m_real]` `float` escalas por token arredondadas a `FP16`
 * @param soma_x `[m_real, passo_xq / 256]` `int32_t` somas exatas por grupo de `256` colunas
 * @param mat matriz residente em `FormatoMatrizGlimmer15::FractionalQ4G256`
 * @param Y `[m_real, passo_y]` BF16 saída
 * @param m_real linhas `M` válidas
 * @param passo_xq stride em bytes `int8_t` de `x_q` (`% 256 == 0`)
 * @param desl_xq deslocamento inicial de coluna em `x_q` (`% 256 == 0`)
 * @param passo_y stride em elementos BF16 de `Y`
 * @param desl_n primeira linha `N` em `mat` (`% 16 == 0`)
 * @param n_fatia quantidade de colunas `N` calculadas (`% 16 == 0`)
 * @param desl_k coluna inicial `K` em `mat` (`% 256 == 0`)
 * @param k_fatia largura `K` da redução (`% 256 == 0`)
 * @param desl_y coluna inicial de escrita em `Y`
 * @param acumular verdadeiro para somar `+=` sobre `Y`
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Usa `minWavesPerEU = 8` ondas/SIMD (`<= 192` VGPRs -> `2` CTAs `<256u>` ou `4` CTAs `<128u>` = `32` ondas/WGP,
 *   pois `LDS(<128u>) = 16.384 B <= 64 KiB / 4`) na `gfx1151` (`1.536` VGPRs/SIMD) e `minWavesPerEU = 4` (`256` VGPRs) em
 *   `gfx1150`/`gfx1152` (`1.024` VGPRs/SIMD), com `0 B/lane` de scratch e `0` spill nas 3 ISAs e acumulação `0 ULP` exata.
 */
template <uint32_t NT = 128u>
#if defined(__gfx1151__)
__global__ __launch_bounds__(2u * NT, 8)
#else
__global__ __launch_bounds__(2u * NT, 4)
#endif
inline void glimmer15_wmma_fq4_int8a_prefill_k64(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ scale_x,
    const int32_t* __restrict__ soma_x,
    MatrizDensaGlimmer15GPU mat,
    uint16_t* __restrict__ Y,
    uint32_t m_real,
    uint32_t passo_xq,
    uint32_t desl_xq,
    uint32_t passo_y,
    uint32_t desl_n,
    uint32_t n_fatia,
    uint32_t desl_k,
    uint32_t k_fatia,
    uint32_t desl_y,
    bool acumular
) {
    static_assert(NT == 128u || NT == 256u, "glimmer15_wmma_fq4_int8a_prefill_k64 requires NT == 128 or NT == 256");
    constexpr uint32_t MT = 128u;
    constexpr uint32_t KT = 64u;
    constexpr uint32_t THREADS = 2u * NT;
    constexpr uint32_t ONDAS_N = NT / 64u;
    constexpr uint32_t PASSOS_A = 512u / THREADS;
    constexpr uint32_t PASSO_LIN_A = THREADS / 4u;

    const uint32_t num_grupos = k_fatia >> 8;
    const uint32_t base_m = blockIdx.x * MT;
    const uint32_t base_n = blockIdx.y * NT;
    if (base_m >= m_real || base_n >= n_fatia || num_grupos == 0u) return;

    __shared__ alignas(16) uint4 lds_a[MT][4];        // 8.192 B: swizzle XOR s ^ ((lin >> 1) & 3) -> 0 bank conflicts
    __shared__ alignas(16) v4i32_g15 lds_b_i8[4][NT]; // 8.192 B (NT=128 -> 16 KiB total!) ou 16.384 B (NT=256 -> 24 KiB!)
    static_assert(sizeof(lds_a) + sizeof(lds_b_i8) <= (NT == 128u ? 16384u : 32768u),
                  "glimmer15_wmma_fq4_int8a_prefill_k64 LDS budget exceeded for 32 waves/WGP");

    const uint32_t tid = threadIdx.x;
    const uint32_t id_onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t metade = lane >> 4;
    const uint32_t swz_l16 = (l16 >> 1) & 3u;

    const uint32_t wm = id_onda / ONDAS_N;   // 0..3 (32 linhas M = 2 tiles M16 por onda)
    const uint32_t wn = id_onda % ONDAS_N;   // 0..(ONDAS_N-1) (64 colunas N = 4 tiles N16 por onda)
    const bool onda_ativa = (base_m + wm * 32u < m_real) && (base_n + wn * 64u < n_fatia);

    // 4 lanes contíguas leem 64 B (1 cache line completa) de x_q por linha M; col_swz_a é invariante em PASSOS_A!
    const uint32_t a_sub16 = tid & 3u;
    const uint32_t a_lin0 = tid >> 2;
    const uint32_t col_swz_a = a_sub16 ^ ((a_lin0 >> 1) & 3u);

    // 1 carga uint4 de B por thread (16 lanes contíguas = 256 B contíguos de N16xK32Split16) desempacotada 1 única vez!
    const uint32_t b_sub32 = tid / NT;          // 0..1
    const uint32_t b_col_n = tid & (NT - 1u);   // 0..(NT-1)
    const uint32_t b_tn16 = b_col_n >> 4;       // 0..(NT/16 - 1)
    const uint32_t b_l16 = b_col_n & 15u;       // 0..15
    const bool b_tn_valido = (base_n + b_tn16 * 16u < n_fatia);
    const uint32_t bn16_global = ((desl_n + base_n) >> 4) + b_tn16;

    const size_t blocos_k32_mat = size_t(mat.colunas >> 5);
    const size_t grupos_mat = size_t(mat.colunas >> 8);
    const size_t grupos_xq = size_t(passo_xq >> 8);
    const uint32_t bk32_ini = desl_k >> 5;
    const uint32_t g_mat_ini = desl_k >> 8;
    const uint32_t g_xq_ini = desl_xq >> 8;

    const uint4* const ptr_b_tile_base =
        reinterpret_cast<const uint4*>(mat.dados) +
        (size_t(bn16_global) * blocos_k32_mat + size_t(bk32_ini + b_sub32)) * 16u + size_t(b_l16);

    auto carregar_global_a = [&](uint32_t kt, uint4 (&ra)[PASSOS_A]) __attribute__((always_inline)) {
        const size_t off_k = size_t(kt) * KT;
        #pragma unroll
        for (uint32_t p = 0u; p < PASSOS_A; ++p) {
            const uint32_t r = a_lin0 + p * PASSO_LIN_A;
            uint4 v_a{0u, 0u, 0u, 0u};
            if (base_m + r < m_real) {
                v_a = *reinterpret_cast<const uint4*>(
                    x_q + size_t(base_m + r) * size_t(passo_xq) + size_t(desl_xq) + size_t(a_sub16) * 16u + off_k);
            }
            ra[p] = v_a;
        }
    };

    auto carregar_global_b = [&](uint32_t kt) __attribute__((always_inline)) -> uint4 {
        uint4 v_b{0u, 0u, 0u, 0u};
        if (b_tn_valido) {
            v_b = ptr_b_tile_base[size_t(kt) * 32u];
        }
        return v_b;
    };

    auto carregar_meta_grupo = [&](uint32_t g_idx) __attribute__((always_inline)) -> uint32_t {
        if (tid < MT) {
            const uint32_t m_abs = base_m + tid;
            const float sx_f = (m_abs < m_real)
                ? static_cast<float>(soma_x[size_t(m_abs) * grupos_xq + g_xq_ini + g_idx])
                : 0.0f;
            return __float_as_uint(sx_f);
        }
        if (tid < (MT + NT)) {
            const uint32_t n_loc = tid - MT;
            return (base_n + n_loc < n_fatia)
                ? mat.escalas_so_f16x2[size_t(desl_n + base_n + n_loc) * grupos_mat + g_mat_ini + g_idx]
                : 0u;
        }
        return 0u;
    };

    auto gravar_lds = [&](const uint4 (&ra)[PASSOS_A], const uint4& rb) __attribute__((always_inline)) {
        #pragma unroll
        for (uint32_t p = 0u; p < PASSOS_A; ++p) {
            lds_a[a_lin0 + p * PASSO_LIN_A][col_swz_a] = ra[p];
        }
        v4i32_g15 fb_lo_w;
        v4i32_g15 fb_hi_w;
        desempacotar_fq4_u4_em_2x_v4i32_g15(rb, fb_lo_w, fb_hi_w);
        lds_b_i8[b_sub32 * 2u + 0u][b_col_n] = fb_lo_w;
        lds_b_i8[b_sub32 * 2u + 1u][b_col_n] = fb_hi_w;
    };

    v8f32_g15 acc_f32[2][4];
    #pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
            acc_f32[tm][tn] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    {
        uint4 ra_ini[PASSOS_A];
        carregar_global_a(0u, ra_ini);
        const uint4 rb_ini = carregar_global_b(0u);
        gravar_lds(ra_ini, rb_ini);
    }
    barreira_lds_g15();

    constexpr v8i32_g15 ZERO_ACC_I32 = {0, 0, 0, 0, 0, 0, 0, 0};

    #pragma unroll 1
    for (uint32_t g = 0u; g < num_grupos; ++g) {
        v8i32_g15 acc_i32[2][4];
        uint32_t reg_meta_cur = 0u;
        const bool tem_prox_grupo = (g + 1u < num_grupos);

        #pragma unroll
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            const uint32_t kt = g * 4u + sub;
            const bool tem_prox_kt = (sub < 3u) || tem_prox_grupo;

            uint4 nxt_a[PASSOS_A];
            #pragma unroll
            for (uint32_t p = 0u; p < PASSOS_A; ++p) nxt_a[p] = {0u, 0u, 0u, 0u};
            uint4 nxt_b{0u, 0u, 0u, 0u};

            // Dispara leituras VMEM de kt + 1 ANTES das 16 WMMAs (100% de sobreposição LPDDR5X <-> WMMA!)
            if (tem_prox_kt) {
                carregar_global_a(kt + 1u, nxt_a);
                nxt_b = carregar_global_b(kt + 1u);
            }
            if (sub == 1u) {
                reg_meta_cur = carregar_meta_grupo(g);
            }

            if (onda_ativa) {
                const uint32_t lin_lds0 = wm * 32u + l16;
                const uint32_t lin_lds1 = lin_lds0 + 16u;
                const uint32_t col_b_onda = wn * 64u + l16;
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t col_swz = s ^ swz_l16;
                    const v4i32_g15 fa0 = *reinterpret_cast<const v4i32_g15*>(&lds_a[lin_lds0][col_swz]);
                    const v4i32_g15 fa1 = *reinterpret_cast<const v4i32_g15*>(&lds_a[lin_lds1][col_swz]);
                    #pragma unroll
                    for (int tn = 0; tn < 4; ++tn) {
                        const v4i32_g15 fb = lds_b_i8[s][col_b_onda + uint32_t(tn) * 16u];
                        const v8i32_g15 c0_ini = (sub == 0u && s == 0u) ? ZERO_ACC_I32 : acc_i32[0][tn];
                        const v8i32_g15 c1_ini = (sub == 0u && s == 0u) ? ZERO_ACC_I32 : acc_i32[1][tn];
                        acc_i32[0][tn] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                            true, fa0, false, fb, c0_ini, false);
                        acc_i32[1][tn] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                            true, fa1, false, fb, c1_ini, false);
                    }
                }
            }

            if (sub < 3u) {
                barreira_lds_g15();
                gravar_lds(nxt_a, nxt_b);
                barreira_lds_g15();
            } else {
                barreira_lds_g15();
                float* const lds_sx_tmp = reinterpret_cast<float*>(&lds_a[0][0]);
                uint32_t* const lds_so_tmp = reinterpret_cast<uint32_t*>(&lds_a[32][0]);
                if (tid < MT) {
                    lds_sx_tmp[tid] = __uint_as_float(reg_meta_cur);
                } else if (tid < (MT + NT)) {
                    lds_so_tmp[tid - MT] = reg_meta_cur;
                }
                barreira_lds_g15();
                if (onda_ativa) {
                    #pragma unroll
                    for (int tn = 0; tn < 4; ++tn) {
                        float sc_w = 0.0f;
                        float off_w = 0.0f;
                        extrair_scale_offset_fq4_g15(
                            lds_so_tmp[wn * 64u + uint32_t(tn) * 16u + l16], sc_w, off_w);
                        #pragma unroll
                        for (int tm = 0; tm < 2; ++tm) {
                            const uint32_t m_loc_base = wm * 32u + uint32_t(tm) * 16u;
                            #pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const float sx_tm_r = lds_sx_tmp[m_loc_base + uint32_t(2 * r) + metade];
                                acc_f32[tm][tn][r] = fmaf(
                                    static_cast<float>(acc_i32[tm][tn][r]) + off_w * sx_tm_r,
                                    sc_w, acc_f32[tm][tn][r]);
                            }
                        }
                    }
                }
                if (tem_prox_grupo) {
                    barreira_lds_g15();
                    gravar_lds(nxt_a, nxt_b);
                    barreira_lds_g15();
                }
            }
        }
    }

    if (!onda_ativa) return;

    const uint32_t lin0 = base_m + wm * 32u;
    const uint32_t col0 = base_n + wn * 64u;
    auto gravar_epilogo_fq4 = [&](auto ladrilho_inteiro) __attribute__((always_inline)) {
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const uint32_t m_loc_tile = wm * 32u + uint32_t(tm) * 16u;
            const uint32_t m_base_tile = base_m + m_loc_tile;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const uint32_t m_off = uint32_t(2 * r) + metade;
                const uint32_t m_abs = m_base_tile + m_off;
                if constexpr (!decltype(ladrilho_inteiro)::value) {
                    if (m_abs >= m_real) continue;
                }
                const float sx = scale_x[m_abs];
                uint16_t* row_y = Y + uint64_t(m_abs) * uint64_t(passo_y) + desl_y + col0 + l16;
                #pragma unroll
                for (int tn = 0; tn < 4; ++tn) {
                    if constexpr (!decltype(ladrilho_inteiro)::value) {
                        if (col0 + uint32_t(tn) * 16u + l16 >= n_fatia) continue;
                    }
                    uint16_t* dst = row_y + uint32_t(tn) * 16u;
                    float val = acc_f32[tm][tn][r] * sx;
                    if (acumular) val += bf16_para_f32_g15(*dst);
                    *dst = f32_para_bf16_g15(val);
                }
            }
        }
    };
    if ((lin0 + 32u <= m_real) && (col0 + 64u <= n_fatia)) {
        gravar_epilogo_fq4(std::true_type{});
    } else {
        gravar_epilogo_fq4(std::false_type{});
    }
}

/**
 * GEMM WMMA pipelined QAT `INT4w × INT8a` enxuto (`MT = 32, NT = 128, KT = 64`, `Block = 128` threads = `4` ondas,
 * `11.648 B` de LDS -> `5` CTAs/WGP = `100` CTAs simultâneos) para prompts curtos e caudas de prefill (`17 <= M <= 192`).
 *
 * @param x_q `[m_real, passo_xq]` `int8_t` ativações quantizadas
 * @param scale_x `[m_real]` `float` escalas por token arredondadas a `FP16`
 * @param soma_x `[m_real, passo_xq / 256]` `int32_t` somas exatas por grupo de `256` colunas
 * @param mat matriz residente em `FormatoMatrizGlimmer15::FractionalQ4G256`
 * @param Y `[m_real, passo_y]` BF16 saída
 * @param m_real linhas `M` válidas (`17 .. 192`)
 * @param passo_xq stride em `int8_t` de `x_q` (`% 256 == 0`)
 * @param desl_xq deslocamento inicial de coluna em `x_q` (`% 256 == 0`)
 * @param passo_y stride BF16 de `Y`
 * @param desl_n primeira linha `N` em `mat` (`% 16 == 0`)
 * @param n_fatia quantidade de colunas `N` calculadas (`% 16 == 0`)
 * @param desl_k coluna inicial `K` em `mat` (`% 256 == 0`)
 * @param k_fatia largura `K` da redução (`% 256 == 0`)
 * @param desl_y coluna inicial de escrita em `Y`
 * @param acumular verdadeiro para somar `+=` sobre `Y`
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `((m_real + 31) / 32, (n_fatia + 127) / 128)` (`blockIdx.x` varre `M` primeiro para `100%` de reúso de
 *   pesos `W` no MALL de `32 MiB`), eliminando `25%..48%` de linhas vazias de `MT = 128` em `M = 45..177` e mantendo
 *   `100` CTAs simultâneos com `0 ULP` e `0` spill nas 3 ISAs.
 */
__global__ __launch_bounds__(128, 4)
inline void glimmer15_wmma_fq4_int8a_medio_m32_n128(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ scale_x,
    const int32_t* __restrict__ soma_x,
    MatrizDensaGlimmer15GPU mat,
    uint16_t* __restrict__ Y,
    uint32_t m_real,
    uint32_t passo_xq,
    uint32_t desl_xq,
    uint32_t passo_y,
    uint32_t desl_n,
    uint32_t n_fatia,
    uint32_t desl_k,
    uint32_t k_fatia,
    uint32_t desl_y,
    bool acumular
) {
    constexpr uint32_t MT = 32u;
    constexpr uint32_t NT = 128u;
    constexpr uint32_t KT = 64u;

    const uint32_t num_grupos = k_fatia >> 8;
    const uint32_t base_m = blockIdx.x * MT;
    const uint32_t base_n = blockIdx.y * NT;
    if (base_m >= m_real || base_n >= n_fatia || num_grupos == 0u) return;

    __shared__ alignas(16) uint4 lds_a[MT][4];        // 2.048 B
    __shared__ alignas(16) v4i32_g15 lds_b_i8[4][NT]; // 8.192 B
    __shared__ float lds_sx[2][MT];                   // 256 B
    __shared__ uint32_t lds_so[2][NT];                // 1.024 B
    __shared__ float lds_scale_x[MT];                 // 128 B (total = 11.648 B -> 5 CTAs/WGP = 100 CTAs!)

    const uint32_t tid = threadIdx.x;        // 0..127
    const uint32_t id_onda = tid >> 5;       // 0..3
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t metade = lane >> 4;
    const uint32_t swz_l16 = (l16 >> 1) & 3u;

    const uint32_t wm = id_onda >> 1;        // 0..1 (16 linhas M por onda)
    const uint32_t wn = id_onda & 1u;        // 0..1 (64 colunas N por onda)
    const bool onda_ativa = (base_m + wm * 16u < m_real) && (base_n + wn * 64u < n_fatia);

    const uint32_t a_sub16 = tid & 3u;
    const uint32_t a_lin = tid >> 2;         // 0..31
    const uint32_t col_swz_a = a_sub16 ^ ((a_lin >> 1) & 3u);

    const uint32_t b_tn16 = tid >> 4;        // 0..7
    const uint32_t b_l16 = tid & 15u;        // 0..15
    const bool b_valido = (base_n + tid < n_fatia);
    const bool b_tn_valido = (base_n + b_tn16 * 16u < n_fatia);
    const uint32_t bn16_global = ((desl_n + base_n) >> 4) + b_tn16;

    const size_t blocos_k32_mat = size_t(mat.colunas >> 5);
    const size_t grupos_mat = size_t(mat.colunas >> 8);
    const size_t grupos_xq = size_t(passo_xq >> 8);
    const uint32_t bk32_ini = desl_k >> 5;
    const uint32_t g_mat_ini = desl_k >> 8;
    const uint32_t g_xq_ini = desl_xq >> 8;

    const uint4* const ptr_b_tile_base =
        reinterpret_cast<const uint4*>(mat.dados) +
        (size_t(bn16_global) * blocos_k32_mat + size_t(bk32_ini)) * 16u + size_t(b_l16);

    auto carregar_a = [&](uint32_t kt) __attribute__((always_inline)) -> uint4 {
        return (base_m + a_lin < m_real)
            ? *reinterpret_cast<const uint4*>(
                  x_q + size_t(base_m + a_lin) * size_t(passo_xq) + size_t(desl_xq) + size_t(a_sub16) * 16u + size_t(kt) * KT)
            : make_uint4(0u, 0u, 0u, 0u);
    };

    auto carregar_b2 = [&](uint32_t kt, uint4& rb0, uint4& rb1) __attribute__((always_inline)) {
        if (b_tn_valido) {
            const size_t off = size_t(kt) * 32u;
            rb0 = ptr_b_tile_base[off + 0u];
            rb1 = ptr_b_tile_base[off + 16u];
        } else {
            rb0 = make_uint4(0u, 0u, 0u, 0u);
            rb1 = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto gravar_lds_m32 = [&](const uint4& ra, const uint4& rb0, const uint4& rb1) __attribute__((always_inline)) {
        lds_a[a_lin][col_swz_a] = ra;
        v4i32_g15 fb0_lo, fb0_hi, fb1_lo, fb1_hi;
        desempacotar_fq4_u4_em_2x_v4i32_g15(rb0, fb0_lo, fb0_hi);
        desempacotar_fq4_u4_em_2x_v4i32_g15(rb1, fb1_lo, fb1_hi);
        lds_b_i8[0][tid] = fb0_lo;
        lds_b_i8[1][tid] = fb0_hi;
        lds_b_i8[2][tid] = fb1_lo;
        lds_b_i8[3][tid] = fb1_hi;
    };

    if (tid < MT) {
        const uint32_t m_abs = base_m + tid;
        lds_scale_x[tid] = (m_abs < m_real) ? scale_x[m_abs] : 0.0f;
        lds_sx[0][tid] = (m_abs < m_real)
            ? static_cast<float>(soma_x[size_t(m_abs) * grupos_xq + g_xq_ini])
            : 0.0f;
    }
    lds_so[0][tid] = b_valido
        ? mat.escalas_so_f16x2[size_t(desl_n + base_n + tid) * grupos_mat + g_mat_ini]
        : 0u;
    {
        uint4 rb0_ini, rb1_ini;
        const uint4 ra_ini = carregar_a(0u);
        carregar_b2(0u, rb0_ini, rb1_ini);
        gravar_lds_m32(ra_ini, rb0_ini, rb1_ini);
    }
    barreira_lds_g15();

    v8f32_g15 acc_f32[4];
    #pragma unroll
    for (int tn = 0; tn < 4; ++tn) {
        acc_f32[tn] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
    constexpr v8i32_g15 ZERO_ACC_I32 = {0, 0, 0, 0, 0, 0, 0, 0};

    #pragma unroll 1
    for (uint32_t g = 0u; g < num_grupos; ++g) {
        v8i32_g15 acc_i32[4];
        float prox_sx = 0.0f;
        uint32_t prox_so = 0u;
        const uint32_t buf_meta = g & 1u;
        const bool tem_prox_grupo = (g + 1u < num_grupos);

        #pragma unroll
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            const uint32_t kt = g * 4u + sub;
            const bool tem_prox_kt = (sub < 3u) || tem_prox_grupo;

            uint4 nxt_a{0u, 0u, 0u, 0u};
            uint4 nxt_b0{0u, 0u, 0u, 0u};
            uint4 nxt_b1{0u, 0u, 0u, 0u};
            if (tem_prox_kt) {
                nxt_a = carregar_a(kt + 1u);
                carregar_b2(kt + 1u, nxt_b0, nxt_b1);
            }
            if (sub == 0u && tem_prox_grupo) {
                if (tid < MT) {
                    const uint32_t m_abs = base_m + tid;
                    prox_sx = (m_abs < m_real)
                        ? static_cast<float>(soma_x[size_t(m_abs) * grupos_xq + g_xq_ini + g + 1u])
                        : 0.0f;
                }
                prox_so = b_valido
                    ? mat.escalas_so_f16x2[size_t(desl_n + base_n + tid) * grupos_mat + g_mat_ini + g + 1u]
                    : 0u;
            }

            if (onda_ativa) {
                const uint32_t lin_lds = wm * 16u + l16;
                const uint32_t col_b_onda = wn * 64u + l16;
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const v4i32_g15 fa = *reinterpret_cast<const v4i32_g15*>(&lds_a[lin_lds][s ^ swz_l16]);
                    #pragma unroll
                    for (int tn = 0; tn < 4; ++tn) {
                        const v4i32_g15 fb = lds_b_i8[s][col_b_onda + uint32_t(tn) * 16u];
                        const v8i32_g15 c_ini = (sub == 0u && s == 0u) ? ZERO_ACC_I32 : acc_i32[tn];
                        acc_i32[tn] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                            true, fa, false, fb, c_ini, false);
                    }
                }
            }

            if (onda_ativa && sub == 3u) {
                const uint32_t m_loc_base = wm * 16u;
                #pragma unroll
                for (int tn = 0; tn < 4; ++tn) {
                    float sc_w = 0.0f;
                    float off_w = 0.0f;
                    extrair_scale_offset_fq4_g15(
                        lds_so[buf_meta][wn * 64u + uint32_t(tn) * 16u + l16], sc_w, off_w);
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float sx_r = lds_sx[buf_meta][m_loc_base + uint32_t(2 * r) + metade];
                        acc_f32[tn][r] = fmaf(
                            static_cast<float>(acc_i32[tn][r]) + off_w * sx_r,
                            sc_w, acc_f32[tn][r]);
                    }
                }
            }

            if (tem_prox_kt) {
                barreira_lds_g15();
                gravar_lds_m32(nxt_a, nxt_b0, nxt_b1);
                if (sub == 2u && tem_prox_grupo) {
                    if (tid < MT) {
                        lds_sx[buf_meta ^ 1u][tid] = prox_sx;
                    }
                    lds_so[buf_meta ^ 1u][tid] = prox_so;
                }
                barreira_lds_g15();
            }
        }
    }

    if (!onda_ativa) return;
    const uint32_t m_loc_tile = wm * 16u;
    const uint32_t m_base_tile = base_m + m_loc_tile;
    const uint32_t col0 = base_n + wn * 64u;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const uint32_t m_off = uint32_t(2 * r) + metade;
        const uint32_t m_abs = m_base_tile + m_off;
        if (m_abs >= m_real) continue;
        const float sx = lds_scale_x[m_loc_tile + m_off];
        uint16_t* row_y = Y + uint64_t(m_abs) * uint64_t(passo_y) + desl_y + col0 + l16;
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
            if (col0 + uint32_t(tn) * 16u + l16 >= n_fatia) continue;
            uint16_t* dst = row_y + uint32_t(tn) * 16u;
            float val = acc_f32[tn][r] * sx;
            if (acumular) val += bf16_para_f32_g15(*dst);
            *dst = f32_para_bf16_g15(val);
        }
    }
}

/**
 * GEMM WMMA QAT `INT4w × INT8a` `BM ∈ {32, 64}, BN = 64, KT = 64` (`8` ondas `wave32`, **`B` 100% em registradores via
 * `__builtin_amdgcn_permlanex16`, `0 B` de `lds_b`**, `1,0×` leitura DRAM dos pesos) para o passo conjunto `B = 2..4`
 * (`17 <= M <= 64`).
 *
 * @tparam BM altura do ladrilho `M` (`32u` para `17..32`, `64u` para `33..64`)
 * @param x_q `[m_real, passo_xq]` `int8_t` ativações pré-quantizadas
 * @param scale_x `[m_real]` `float` escalas por token arredondadas a `FP16`
 * @param soma_x `[m_real, passo_xq / 256]` `int32_t` somas exatas por grupo `gs = 256`
 * @param mat matriz residente em `FormatoMatrizGlimmer15::FractionalQ4G256`
 * @param Y `[m_real, passo_y]` BF16 saída
 * @param m_real linhas `M` válidas (`17 .. 64`)
 * @param passo_xq stride em `int8_t` de `x_q` (`% 256 == 0`)
 * @param desl_xq deslocamento inicial de coluna em `x_q` (`% 256 == 0`)
 * @param passo_y stride BF16 de `Y`
 * @param desl_n primeira linha `N` em `mat` (`% 16 == 0`)
 * @param n_fatia quantidade de colunas `N` calculadas (`% 16 == 0`)
 * @param desl_k coluna inicial `K` em `mat` (`% 256 == 0`)
 * @param k_fatia largura `K` da redução (`% 256 == 0`)
 * @param desl_y coluna inicial de escrita em `Y`
 * @param acumular verdadeiro para somar `+=` sobre `Y`
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `((n_fatia + 63) / 64, (m_real + BM - 1) / BM)`, Block: `(256)` (`4.992 B` LDS em `BM=32` e `9.472 B`
 *   LDS em `BM=64` -> `6` CTAs/WGP = `48` ondas/WGP na `gfx1151`, `4` CTAs/WGP em `gfx1150`/`gfx1152`), `1` única
 *   barreira LDS por passo `KT = 64`, `0 ULP` e `0` scratch/spill nas 3 ISAs.
 */
template <uint32_t BM>
__global__ __launch_bounds__(256, 4)
inline void glimmer15_wmma_fq4_int8a_lote_bn64(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ scale_x,
    const int32_t* __restrict__ soma_x,
    MatrizDensaGlimmer15GPU mat,
    uint16_t* __restrict__ Y,
    uint32_t m_real,
    uint32_t passo_xq,
    uint32_t desl_xq,
    uint32_t passo_y,
    uint32_t desl_n,
    uint32_t n_fatia,
    uint32_t desl_k,
    uint32_t k_fatia,
    uint32_t desl_y,
    bool acumular
) {
    static_assert(BM == 32u || BM == 64u, "glimmer15_wmma_fq4_int8a_lote_bn64 requires BM == 32 or BM == 64");
    constexpr uint32_t KT = 64u;
    constexpr uint32_t SUB_M = BM / 32u;

    const uint32_t num_grupos = k_fatia >> 8;
    const uint32_t base_n = blockIdx.x * 64u;
    const uint32_t base_m = blockIdx.y * BM;
    if (base_n >= n_fatia || base_m >= m_real || num_grupos == 0u) return;

    __shared__ alignas(16) uint4 lds_a[2][BM][4];
    __shared__ float lds_scale_x[BM];
    __shared__ float lds_sx[2][BM];
    __shared__ uint32_t lds_so[2][64];

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;       // 0..7
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t metade = lane >> 4;
    const uint32_t swz_l16 = (l16 >> 1) & 3u;

    const uint32_t wm_grp = onda >> 2;    // 0..1 (2 grupos M)
    const uint32_t wn = onda & 3u;        // 0..3 (4 tiles N16 = BN 64)
    const bool onda_n_valida = (base_n + wn * 16u < n_fatia);
    const bool onda_ativa = onda_n_valida && (base_m + wm_grp * SUB_M * 16u < m_real);

    const uint32_t a_sub16 = tid & 3u;
    const uint32_t a_lin = tid >> 2;      // 0..63
    const uint32_t col_swz_a = a_sub16 ^ ((a_lin >> 1) & 3u);

    const size_t blocos_k32_mat = size_t(mat.colunas >> 5);
    const size_t grupos_mat = size_t(mat.colunas >> 8);
    const size_t grupos_xq = size_t(passo_xq >> 8);
    const uint32_t bk32_ini = desl_k >> 5;
    const uint32_t g_mat_ini = desl_k >> 8;
    const uint32_t g_xq_ini = desl_xq >> 8;

    const uint32_t bn16_onda = ((desl_n + base_n) >> 4) + wn;
    const uint4* const base_w_onda =
        reinterpret_cast<const uint4*>(mat.dados) +
        (size_t(bn16_onda) * blocos_k32_mat + size_t(bk32_ini + metade)) * 16u + size_t(l16);

    auto pedir_a = [&](uint32_t kt) __attribute__((always_inline)) -> uint4 {
        if (a_lin < BM && (base_m + a_lin < m_real)) {
            return *reinterpret_cast<const uint4*>(
                x_q + size_t(base_m + a_lin) * size_t(passo_xq) + size_t(desl_xq) +
                size_t(kt) * KT + size_t(a_sub16) * 16u);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };
    auto pedir_b_onda = [&](uint32_t kt) __attribute__((always_inline)) -> uint4 {
        return onda_n_valida ? base_w_onda[size_t(kt) * 32u] : make_uint4(0u, 0u, 0u, 0u);
    };

    if (tid < BM) {
        const uint32_t m_abs = base_m + tid;
        lds_scale_x[tid] = (m_abs < m_real) ? scale_x[m_abs] : 0.0f;
        lds_sx[0][tid] = (m_abs < m_real)
            ? static_cast<float>(soma_x[size_t(m_abs) * grupos_xq + g_xq_ini])
            : 0.0f;
    } else if (tid >= 128u && tid < 192u) {
        const uint32_t nc = tid - 128u;
        lds_so[0][nc] = (base_n + nc < n_fatia)
            ? mat.escalas_so_f16x2[size_t(desl_n + base_n + nc) * grupos_mat + g_mat_ini]
            : 0u;
    }

    uint4 cur_b = pedir_b_onda(0u);
    {
        const uint4 ra0 = pedir_a(0u);
        if (a_lin < BM) {
            lds_a[0][a_lin][col_swz_a] = ra0;
        }
    }
    barreira_lds_g15();

    v8f32_g15 acc_f32[SUB_M];
    v8i32_g15 acc_i32[SUB_M];
    #pragma unroll
    for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
        acc_f32[sm] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        acc_i32[sm] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    const uint32_t passos_kt = num_grupos * 4u;
    float prox_sx = 0.0f;
    uint32_t prox_so = 0u;

    #pragma unroll 1
    for (uint32_t kt = 0u; kt < passos_kt; ++kt) {
        const uint32_t slot_a = kt & 1u;
        const bool tem_prox = (kt + 1u < passos_kt);

        uint4 nxt_a{0u, 0u, 0u, 0u};
        uint4 nxt_b{0u, 0u, 0u, 0u};
        if (tem_prox) {
            nxt_a = pedir_a(kt + 1u);
            nxt_b = pedir_b_onda(kt + 1u);
        }
        if ((kt & 3u) == 0u && (kt + 4u < passos_kt)) {
            const uint32_t g_prox = (kt >> 2) + 1u;
            if (tid < BM) {
                const uint32_t m_abs = base_m + tid;
                prox_sx = (m_abs < m_real)
                    ? static_cast<float>(soma_x[size_t(m_abs) * grupos_xq + g_xq_ini + g_prox])
                    : 0.0f;
            } else if (tid >= 128u && tid < 192u) {
                const uint32_t nc = tid - 128u;
                prox_so = (base_n + nc < n_fatia)
                    ? mat.escalas_so_f16x2[size_t(desl_n + base_n + nc) * grupos_mat + g_mat_ini + g_prox]
                    : 0u;
            }
        }

        if (onda_ativa) {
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
                const v4i32_g15 fa0_lo = *reinterpret_cast<const v4i32_g15*>(&lds_a[slot_a][lin][0u ^ swz_l16]);
                const v4i32_g15 fa0_hi = *reinterpret_cast<const v4i32_g15*>(&lds_a[slot_a][lin][1u ^ swz_l16]);
                const v4i32_g15 fa1_lo = *reinterpret_cast<const v4i32_g15*>(&lds_a[slot_a][lin][2u ^ swz_l16]);
                const v4i32_g15 fa1_hi = *reinterpret_cast<const v4i32_g15*>(&lds_a[slot_a][lin][3u ^ swz_l16]);
                acc_i32[sm] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0_lo, false, fb0_lo, acc_i32[sm], false);
                acc_i32[sm] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0_hi, false, fb0_hi, acc_i32[sm], false);
                acc_i32[sm] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1_lo, false, fb1_lo, acc_i32[sm], false);
                acc_i32[sm] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1_hi, false, fb1_hi, acc_i32[sm], false);
            }

            if ((kt & 3u) == 3u) {
                const uint32_t slot_g = (kt >> 2) & 1u;
                float sc_w = 0.0f;
                float off_w = 0.0f;
                extrair_scale_offset_fq4_g15(lds_so[slot_g][wn * 16u + l16], sc_w, off_w);
                #pragma unroll
                for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
                    const uint32_t m_tile = (wm_grp * SUB_M + sm) * 16u;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float sx_r = lds_sx[slot_g][m_tile + uint32_t(2 * r) + metade];
                        acc_f32[sm][r] = fmaf(
                            static_cast<float>(acc_i32[sm][r]) + off_w * sx_r, sc_w, acc_f32[sm][r]);
                    }
                    acc_i32[sm] = {0, 0, 0, 0, 0, 0, 0, 0};
                }
            }
        }

        if ((kt & 3u) == 2u && (kt + 2u < passos_kt)) {
            const uint32_t slot_prox_g = ((kt >> 2) + 1u) & 1u;
            if (tid < BM) {
                lds_sx[slot_prox_g][tid] = prox_sx;
            } else if (tid >= 128u && tid < 192u) {
                lds_so[slot_prox_g][tid - 128u] = prox_so;
            }
        }

        if (tem_prox) {
            if (a_lin < BM) {
                lds_a[slot_a ^ 1u][a_lin][col_swz_a] = nxt_a;
            }
            cur_b = nxt_b;
            barreira_lds_g15();
        }
    }

    if (!onda_ativa) return;
    const uint32_t n_rel = base_n + wn * 16u + l16;
    if (n_rel >= n_fatia) return;
    const uint32_t col_saida = desl_y + n_rel;

    #pragma unroll
    for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
        const uint32_t m_tile = (wm_grp * SUB_M + sm) * 16u;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const uint32_t r_loc = m_tile + uint32_t(2 * r) + metade;
            const uint32_t m_abs = base_m + r_loc;
            if (m_abs < m_real) {
                float val = acc_f32[sm][r] * lds_scale_x[r_loc];
                uint16_t* dst = Y + uint64_t(m_abs) * uint64_t(passo_y) + col_saida;
                if (acumular) val += bf16_para_f32_g15(*dst);
                *dst = f32_para_bf16_g15(val);
            }
        }
    }
}

/**
 * GEMM WMMA QAT `INT4w × INT8a` `BM ∈ {32, 64}, BN = 32, Split-K2` intra-CTA em `INT32` exato (`8` ondas `wave32`,
 * **`B` 100% em registradores via `__builtin_amdgcn_permlanex16`, `0 B` de `lds_b`**) para fatias `N` pequenas
 * (`n_fatia <= 2560`) no passo conjunto `B = 2..4` (`17 <= M <= 64`), dobrando a contagem de CTAs para saturar os `20` WGPs.
 *
 * @tparam BM altura do ladrilho `M` (`32u` para `17..32`, `64u` para `33..64`)
 * @param x_q `[m_real, passo_xq]` `int8_t` ativações pré-quantizadas
 * @param scale_x `[m_real]` `float` escalas por token arredondadas a `FP16`
 * @param soma_x `[m_real, passo_xq / 256]` `int32_t` somas exatas por grupo `gs = 256`
 * @param mat matriz residente em `FormatoMatrizGlimmer15::FractionalQ4G256`
 * @param Y `[m_real, passo_y]` BF16 saída
 * @param m_real linhas `M` válidas (`17 .. 64`)
 * @param passo_xq stride em `int8_t` de `x_q` (`% 256 == 0`)
 * @param desl_xq deslocamento inicial de coluna em `x_q` (`% 256 == 0`)
 * @param passo_y stride BF16 de `Y`
 * @param desl_n primeira linha `N` em `mat` (`% 16 == 0`)
 * @param n_fatia quantidade de colunas `N` calculadas (`% 16 == 0`)
 * @param desl_k coluna inicial `K` em `mat` (`% 256 == 0`)
 * @param k_fatia largura `K` da redução (`% 256 == 0`)
 * @param desl_y coluna inicial de escrita em `Y`
 * @param acumular verdadeiro para somar `+=` sobre `Y`
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `((n_fatia + 31) / 32, (m_real + BM - 1) / BM)`, Block: `(256)` (`Split-K2` × `2` grupos `M` × `2`
 *   tiles `N16`, `<= 9.856 B` LDS -> `6` CTAs/WGP), paridade `0 ULP` exata e `0` scratch/spill nas 3 ISAs.
 */
template <uint32_t BM>
__global__ __launch_bounds__(256, 4)
inline void glimmer15_wmma_fq4_int8a_lote_splitk2_bn32(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ scale_x,
    const int32_t* __restrict__ soma_x,
    MatrizDensaGlimmer15GPU mat,
    uint16_t* __restrict__ Y,
    uint32_t m_real,
    uint32_t passo_xq,
    uint32_t desl_xq,
    uint32_t passo_y,
    uint32_t desl_n,
    uint32_t n_fatia,
    uint32_t desl_k,
    uint32_t k_fatia,
    uint32_t desl_y,
    bool acumular
) {
    static_assert(BM == 32u || BM == 64u, "glimmer15_wmma_fq4_int8a_lote_splitk2_bn32 requires BM == 32 or BM == 64");
    constexpr uint32_t SUB_M = BM / 32u;

    const uint32_t num_grupos = k_fatia >> 8;
    const uint32_t base_n = blockIdx.x * 32u;
    const uint32_t base_m = blockIdx.y * BM;
    if (base_n >= n_fatia || base_m >= m_real || num_grupos == 0u) return;

    union alignas(16) LDSUniaoAouRed {
        uint4 a[2][BM][4];
        int32_t red_i32[BM][36];
    };
    __shared__ LDSUniaoAouRed lds_u;
    __shared__ float lds_scale_x[BM];
    __shared__ float lds_sx[BM];
    __shared__ uint32_t lds_so[32];

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;           // 0..7
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t metade = lane >> 4;
    const uint32_t swz_l16 = (l16 >> 1) & 3u;

    const uint32_t metade_k = onda >> 2;      // 0..1 (Split-K2 sobre 256 colunas do grupo)
    const uint32_t wm_grp = (onda >> 1) & 1u; // 0..1
    const uint32_t wn = onda & 1u;            // 0..1 (BN = 32)
    const bool onda_n_valida = (base_n + wn * 16u < n_fatia);
    const bool onda_ativa = onda_n_valida && (base_m + wm_grp * SUB_M * 16u < m_real);

    const uint32_t mk_ld = tid >> 7;          // 0..1
    const uint32_t tid128 = tid & 127u;
    const uint32_t a_sub16 = tid128 & 3u;     // 0..3
    const uint32_t a_lin0 = tid128 >> 2;      // 0..31
    const uint32_t col_swz_a = a_sub16 ^ ((a_lin0 >> 1) & 3u);

    const size_t blocos_k32_mat = size_t(mat.colunas >> 5);
    const size_t grupos_mat = size_t(mat.colunas >> 8);
    const size_t grupos_xq = size_t(passo_xq >> 8);
    const uint32_t bk32_ini = desl_k >> 5;
    const uint32_t g_mat_ini = desl_k >> 8;
    const uint32_t g_xq_ini = desl_xq >> 8;

    const uint32_t bn16_onda = ((desl_n + base_n) >> 4) + wn;
    const uint4* const base_w_onda =
        reinterpret_cast<const uint4*>(mat.dados) +
        (size_t(bn16_onda) * blocos_k32_mat + size_t(bk32_ini + metade_k * 4u + metade)) * 16u + size_t(l16);

    if (tid < BM) {
        const uint32_t m_abs = base_m + tid;
        lds_scale_x[tid] = (m_abs < m_real) ? scale_x[m_abs] : 0.0f;
    }

    v8f32_g15 acc_f32[SUB_M];
    #pragma unroll
    for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
        acc_f32[sm] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    #pragma unroll 1
    for (uint32_t g = 0u; g < num_grupos; ++g) {
        if (tid < BM) {
            const uint32_t m_abs = base_m + tid;
            lds_sx[tid] = (m_abs < m_real)
                ? static_cast<float>(soma_x[size_t(m_abs) * grupos_xq + g_xq_ini + g])
                : 0.0f;
        } else if (tid >= 64u && tid < 96u) {
            const uint32_t nc = tid - 64u;
            lds_so[nc] = (base_n + nc < n_fatia)
                ? mat.escalas_so_f16x2[size_t(desl_n + base_n + nc) * grupos_mat + g_mat_ini + g]
                : 0u;
        }

        v8i32_g15 acc_i32[SUB_M];
        #pragma unroll
        for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
            acc_i32[sm] = {0, 0, 0, 0, 0, 0, 0, 0};
        }

        #pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const size_t k_off_a = size_t(g) * 256u + size_t(mk_ld) * 128u + size_t(sub) * 64u + size_t(a_sub16) * 16u;
            #pragma unroll
            for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
                const uint32_t r = sm * 32u + a_lin0;
                uint4 ra{0u, 0u, 0u, 0u};
                if (base_m + r < m_real) {
                    ra = *reinterpret_cast<const uint4*>(
                        x_q + size_t(base_m + r) * size_t(passo_xq) + size_t(desl_xq) + k_off_a);
                }
                lds_u.a[mk_ld][r][col_swz_a] = ra;
            }
            const uint4 cur_b = onda_n_valida
                ? base_w_onda[(size_t(g) * 8u + size_t(sub) * 2u) * 16u]
                : make_uint4(0u, 0u, 0u, 0u);
            barreira_lds_g15();

            if (onda_ativa) {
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
                    const v4i32_g15 fa0_lo = *reinterpret_cast<const v4i32_g15*>(&lds_u.a[metade_k][lin][0u ^ swz_l16]);
                    const v4i32_g15 fa0_hi = *reinterpret_cast<const v4i32_g15*>(&lds_u.a[metade_k][lin][1u ^ swz_l16]);
                    const v4i32_g15 fa1_lo = *reinterpret_cast<const v4i32_g15*>(&lds_u.a[metade_k][lin][2u ^ swz_l16]);
                    const v4i32_g15 fa1_hi = *reinterpret_cast<const v4i32_g15*>(&lds_u.a[metade_k][lin][3u ^ swz_l16]);
                    acc_i32[sm] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0_lo, false, fb0_lo, acc_i32[sm], false);
                    acc_i32[sm] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0_hi, false, fb0_hi, acc_i32[sm], false);
                    acc_i32[sm] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1_lo, false, fb1_lo, acc_i32[sm], false);
                    acc_i32[sm] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1_hi, false, fb1_hi, acc_i32[sm], false);
                }
            }
            barreira_lds_g15();
        }

        if (metade_k == 1u) {
            #pragma unroll
            for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
                const uint32_t m_tile = (wm_grp * SUB_M + sm) * 16u;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    lds_u.red_i32[m_tile + uint32_t(2 * r) + metade][wn * 16u + l16] = acc_i32[sm][r];
                }
            }
        }
        barreira_lds_g15();

        if (metade_k == 0u && onda_ativa) {
            float sc_w = 0.0f;
            float off_w = 0.0f;
            extrair_scale_offset_fq4_g15(lds_so[wn * 16u + l16], sc_w, off_w);
            #pragma unroll
            for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
                const uint32_t m_tile = (wm_grp * SUB_M + sm) * 16u;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const uint32_t r_loc = m_tile + uint32_t(2 * r) + metade;
                    const int32_t tot_i32 = acc_i32[sm][r] + lds_u.red_i32[r_loc][wn * 16u + l16];
                    acc_f32[sm][r] = fmaf(
                        static_cast<float>(tot_i32) + off_w * lds_sx[r_loc], sc_w, acc_f32[sm][r]);
                }
            }
        }
        if (g + 1u < num_grupos) {
            barreira_lds_g15();
        }
    }

    if (metade_k != 0u || !onda_ativa) return;
    const uint32_t n_rel = base_n + wn * 16u + l16;
    if (n_rel >= n_fatia) return;
    const uint32_t col_saida = desl_y + n_rel;

    #pragma unroll
    for (uint32_t sm = 0u; sm < SUB_M; ++sm) {
        const uint32_t m_tile = (wm_grp * SUB_M + sm) * 16u;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const uint32_t r_loc = m_tile + uint32_t(2 * r) + metade;
            const uint32_t m_abs = base_m + r_loc;
            if (m_abs < m_real) {
                float val = acc_f32[sm][r] * lds_scale_x[r_loc];
                uint16_t* dst = Y + uint64_t(m_abs) * uint64_t(passo_y) + col_saida;
                if (acumular) val += bf16_para_f32_g15(*dst);
                *dst = f32_para_bf16_g15(val);
            }
        }
    }
}

/**
 * Empacota argumentos tipados e despacha um kernel denso via `hipExtLaunchKernel` com `hipExtAnyOrderLaunch` opcional.
 *
 * @tparam P tipos exatos dos parâmetros do kernel `__global__`
 * @param kernel ponteiro para a função `__global__`
 * @param grade dimensões da grade de CTAs
 * @param grupo dimensões do grupo de threads por CTA
 * @param stream stream HIP de execução
 * @param ao_lado verdadeiro para habilitar `hipExtAnyOrderLaunch` (sobreposição sem barreira implícita no stream)
 * @param args valores dos argumentos a transmitir ao kernel
 * @return void
 * @throws std::runtime_error quando `hipExtLaunchKernel` retorna erro HIP
 * @llmdoc Mesmo contrato de `lancar_hip_` em `npu_glimmer15_e3.hip.h`.
 */
template <class... P>
inline void lancar_kernel_denso_hip_g15(
    void (*kernel)(P...),
    dim3 grade,
    dim3 grupo,
    hipStream_t stream,
    bool ao_lado,
    std::type_identity_t<P>... args
) {
    void* enderecos[] = {const_cast<void*>(static_cast<const void*>(&args))...};
    const hipError_t err = hipExtLaunchKernel(
        reinterpret_cast<const void*>(kernel),
        grade,
        grupo,
        enderecos,
        0u,
        stream,
        nullptr,
        nullptr,
        ao_lado ? hipExtAnyOrderLaunch : 0u);
    if (err != hipSuccess) {
        throw std::runtime_error(
            std::string("glimmer15 dense projection launch failed: ") + hipGetErrorString(err));
    }
}

/**
 * Despacha a fusão `RMSNorm + Quantização Dinâmica QAT INT8 + sum_x` (`glimmer15_rmsnorm_quantizar_qat_int8`) sobre
 * `X [m_real, passo_x]` em `scratch_qat_int8`, gravando opcionalmente `X_norm` `BF16` na mesma passada.
 *
 * @param X `[m_real, passo_x]` BF16 ativações residuais de entrada
 * @param peso_norm `[dimensao_k]` BF16 pesos da norma (`nullptr` para ganho unitário `1.0f`)
 * @param m_real linhas `M` ativas (`>= 1`)
 * @param passo_x stride em elementos BF16 de `X`
 * @param dimensao_k largura total `K` da linha (`% 256 == 0`)
 * @param eps constante `epsilon` da `RMSNorm` (`1e-5f`)
 * @param centrada verdadeiro para `MuseGlimmerTextCenteredRMSNorm` (`1 + w`), falso para `MuseGlimmerRMSNorm` (`w`)
 * @param scratch_qat_int8 buffer device alinhado a `>= 16 B`
 * @param scratch_qat_bytes capacidade em bytes de `scratch_qat_int8`
 * @param stream stream HIP
 * @param d_x_norm_bf16_out `[m_real, passo_x_norm]` BF16 saída normalizada opcional (`nullptr` evita escrita/releitura DRAM)
 * @param passo_x_norm stride BF16 de `d_x_norm_bf16_out` (`0` usa `dimensao_k`)
 * @param ao_lado verdadeiro para despachar com `hipExtAnyOrderLaunch`
 * @return VisaoScratchQATInt8G15 visão pronta para `lancar_gemm_fq4_x_ja_quantizado_g15`
 * @throws std::runtime_error se argumentos/alinhamentos forem inválidos ou o lançamento HIP falhar
 * @llmdoc Elimina `104` round-trips DRAM por passo entre `RMSNorm` e `quantizar_x_qat_int8` nas `52` camadas do tronco.
 */
inline VisaoScratchQATInt8G15 lancar_rmsnorm_quantizar_qat_int8_g15(
    const uint16_t* X,
    const uint16_t* peso_norm,
    uint32_t m_real,
    uint32_t passo_x,
    uint32_t dimensao_k,
    float eps,
    bool centrada,
    void* scratch_qat_int8,
    size_t scratch_qat_bytes,
    hipStream_t stream,
    uint16_t* d_x_norm_bf16_out = nullptr,
    uint32_t passo_x_norm = 0u,
    bool ao_lado = false
) {
    if (X == nullptr || dimensao_k == 0u || (dimensao_k & 255u) != 0u || passo_x < dimensao_k ||
        (d_x_norm_bf16_out != nullptr && passo_x_norm != 0u && passo_x_norm < dimensao_k)) {
        throw std::runtime_error(
            "lancar_rmsnorm_quantizar_qat_int8_g15: X must be non-null and dimensao_k a non-zero multiple of 256");
    }
    const auto vis = particionar_scratch_qat_int8_g15(scratch_qat_int8, scratch_qat_bytes, m_real, dimensao_k);
    if (m_real > 0u) {
        const uint32_t stride_norm = (passo_x_norm != 0u) ? passo_x_norm : dimensao_k;
        lancar_kernel_denso_hip_g15(
            glimmer15_rmsnorm_quantizar_qat_int8, dim3(m_real), dim3(256u), stream, ao_lado,
            X, peso_norm, m_real, passo_x, dimensao_k, eps, centrada,
            vis.x_q, vis.scale_x, vis.soma_x, d_x_norm_bf16_out, stride_norm);
    }
    return vis;
}

/**
 * Quantiza uma vez as ativações `X [m_real, passo_x]` (`desl_k .. desl_k + k_fatia - 1`) para `scratch_qat_int8` segundo
 * a receita QAT `INT8a`, permitindo reutilizar a mesma ativação quantizada em múltiplas fatias `N`/`K` concorrentes.
 *
 * @param X `[m_real, passo_x]` BF16 ativações de entrada
 * @param m_real linhas `M` ativas (`>= 1`)
 * @param passo_x stride BF16 de `X`
 * @param desl_k coluna inicial em `X` (`% 256 == 0`)
 * @param k_fatia colunas `K` a quantizar (`% 256 == 0`)
 * @param scratch_qat_int8 buffer device alinhado a `>= 16 B`
 * @param scratch_qat_bytes capacidade em bytes de `scratch_qat_int8`
 * @param stream stream HIP
 * @param ao_lado verdadeiro para despachar com `hipExtAnyOrderLaunch`
 * @return VisaoScratchQATInt8G15 visão pronta para `lancar_gemm_fq4_x_ja_quantizado_g15`
 * @throws std::runtime_error se argumentos/alinhamentos forem inválidos ou o lançamento HIP falhar
 * @llmdoc Útil para quantizar ativações uma única vez antes de despachar múltiplas fatias GPU sobrepostas à NPU XDNA 2.
 */
inline VisaoScratchQATInt8G15 lancar_quantizar_x_qat_int8_g15(
    const uint16_t* X,
    uint32_t m_real,
    uint32_t passo_x,
    uint32_t desl_k,
    uint32_t k_fatia,
    void* scratch_qat_int8,
    size_t scratch_qat_bytes,
    hipStream_t stream,
    bool ao_lado = false
) {
    if (X == nullptr || (desl_k & 255u) != 0u || (k_fatia & 255u) != 0u || k_fatia == 0u || passo_x < desl_k + k_fatia) {
        throw std::runtime_error("lancar_quantizar_x_qat_int8_g15: desl_k and k_fatia must be non-zero multiples of 256");
    }
    const auto vis = particionar_scratch_qat_int8_g15(scratch_qat_int8, scratch_qat_bytes, m_real, k_fatia);
    if (m_real > 0u) {
        lancar_kernel_denso_hip_g15(
            glimmer15_quantizar_x_qat_int8_g15, dim3(m_real), dim3(256u), stream, ao_lado,
            X, m_real, passo_x, desl_k, k_fatia, vis.x_q, vis.scale_x, vis.soma_x);
    }
    return vis;
}

/**
 * Despacha a fusão `SwiGLU + Quantização Dinâmica QAT INT8 + soma_x` (`glimmer15_swiglu_quantizar_qat_int8_g15`),
 * gravando opcionalmente `d_swiglu_bf16_out` na mesma passada quando a NPU XDNA 2 está ativa na onda.
 *
 * @param gate `[m_real, passo_entrada]` BF16 início de `gate`
 * @param up `[m_real, passo_entrada]` BF16 início de `up`
 * @param m_real linhas `M` ativas (`>= 1`)
 * @param inter largura intermediária `I` (`% 256 == 0`)
 * @param passo_entrada stride BF16 de `gate` e `up`
 * @param scratch_qat_int8 buffer device alinhado a `>= 16 B`
 * @param scratch_qat_bytes capacidade em bytes de `scratch_qat_int8`
 * @param stream stream HIP
 * @param d_swiglu_bf16_out `[m_real, passo_swiglu]` BF16 saída opcional (`nullptr` em passos sem NPU)
 * @param passo_swiglu stride BF16 de `d_swiglu_bf16_out` (`0` usa `inter`)
 * @param ao_lado verdadeiro para despachar com `hipExtAnyOrderLaunch`
 * @param cols_bf16_limite quantidade máxima de colunas iniciais gravadas em `d_swiglu_bf16_out` (`0` grava `inter`)
 * @return VisaoScratchQATInt8G15 visão pronta para `lancar_gemm_fq4_x_ja_quantizado_g15`
 * @throws std::runtime_error se argumentos/alinhamentos forem inválidos ou o lançamento HIP falhar
 * @llmdoc Seleciona `glimmer15_swiglu_quantizar_qat_int8_m16_1024_g15` (`32` ondas/CTA = `4×` paralelismo) em lotes
 *   curtos `m_real <= 32` e `glimmer15_swiglu_quantizar_qat_int8_g15` em `m_real > 32`, cortando `8,51 GiB/onda` de
 *   releituras e `3,15 GiB/onda` de escritas BF16 mortas quando `cols_bf16_limite = 4096`.
 */
inline VisaoScratchQATInt8G15 lancar_swiglu_quantizar_qat_int8_g15(
    const uint16_t* gate,
    const uint16_t* up,
    uint32_t m_real,
    uint32_t inter,
    uint32_t passo_entrada,
    void* scratch_qat_int8,
    size_t scratch_qat_bytes,
    hipStream_t stream,
    uint16_t* d_swiglu_bf16_out = nullptr,
    uint32_t passo_swiglu = 0u,
    bool ao_lado = false,
    uint32_t cols_bf16_limite = 0u
) {
    const uint32_t lim_bf16_ef = (cols_bf16_limite != 0u && cols_bf16_limite < inter) ? cols_bf16_limite : inter;
    if (gate == nullptr || up == nullptr || inter == 0u || (inter & 255u) != 0u || passo_entrada < inter ||
        (d_swiglu_bf16_out != nullptr && passo_swiglu != 0u && passo_swiglu < lim_bf16_ef)) {
        throw std::runtime_error(
            "lancar_swiglu_quantizar_qat_int8_g15: gate/up must be non-null and inter a non-zero multiple of 256");
    }
    const auto vis = particionar_scratch_qat_int8_g15(scratch_qat_int8, scratch_qat_bytes, m_real, inter);
    if (m_real > 0u) {
        const uint32_t stride_swi = (passo_swiglu != 0u) ? passo_swiglu : inter;
        if (m_real <= 64u && (inter >> 8) <= 96u) {
            lancar_kernel_denso_hip_g15(
                glimmer15_swiglu_quantizar_qat_int8_m16_1024_g15, dim3(m_real), dim3(1024u), stream, ao_lado,
                gate, up, m_real, inter, passo_entrada,
                vis.x_q, vis.scale_x, vis.soma_x, d_swiglu_bf16_out, stride_swi, cols_bf16_limite);
        } else {
            lancar_kernel_denso_hip_g15(
                glimmer15_swiglu_quantizar_qat_int8_g15, dim3(m_real), dim3(256u), stream, ao_lado,
                gate, up, m_real, inter, passo_entrada,
                vis.x_q, vis.scale_x, vis.soma_x, d_swiglu_bf16_out, stride_swi, cols_bf16_limite);
        }
    }
    return vis;
}

/**
 * Funde a porta de atenção pós-NPU (`bf16(attn_in[t, d] * sigmoid(qkv_gate_in[t, 4096 + d]))`) diretamente com a
 * quantização dinâmica por token QAT `INT8a` (`scale_x`, `x_q`, `soma_x` sobre `D_Q = 4096`) em registradores (`2 × uint4`
 * por thread), eliminando a escrita e a releitura de `d_attn_out_` (`33,6 MiB/camada`) e `52` lançamentos por onda.
 *
 * @param attn_in `[m_real, 4096]` BF16 saída pura da `FlashAttention`
 * @param qkv_gate_in `[m_real, 8704]` BF16 buffer com `attn_gate` consumida da NPU em `[4096 .. 8192)`
 * @param m_real quantidade `M` de tokens
 * @param x_q_out `[m_real, 4096]` `int8_t` saída quantizada QAT para `o_proj`
 * @param scale_x_out `[m_real]` `float` escala por token arredondada a `FP16`
 * @param soma_x_out `[m_real, 16]` `int32_t` soma exata por grupo de `256` colunas
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(m_real)`, Block: `(256)` (`8` ondas `wave32`, `64 B` LDS, `< 40` VGPRs, `0 ULP` bit a bit idêntico à
 *   sequência `glimmer15_aplicar_porta_atencao_m16` + `glimmer15_quantizar_x_qat_int8_g15`, `0 B/lane` scratch e `0` spill).
 */
__global__ __launch_bounds__(256, 4)
inline void glimmer15_porta_atencao_quantizar_qat_int8_g15(
    const uint16_t* __restrict__ attn_in,
    const uint16_t* __restrict__ qkv_gate_in,
    uint32_t m_real,
    int8_t* __restrict__ x_q_out,
    float* __restrict__ scale_x_out,
    int32_t* __restrict__ soma_x_out
) {
    const uint32_t m = blockIdx.x;
    if (m >= m_real) return;

    constexpr uint32_t D_Q = uint32_t(dimensoes_glimmer15::DIM_Q);              // 4096
    constexpr uint32_t NUM_GRUPOS = D_Q >> 8;                                  // 16
    constexpr uint32_t STRIDE_QKVG = uint32_t(dimensoes_glimmer15::DIM_QKV_GATE);

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint16_t* attn_tok = attn_in + uint64_t(m) * D_Q;
    const uint16_t* gate_tok = qkv_gate_in + uint64_t(m) * STRIDE_QKVG + D_Q;
    int8_t* dst_xq = x_q_out + size_t(m) * size_t(D_Q);
    int32_t* dst_sx = soma_x_out + size_t(m) * size_t(NUM_GRUPOS);

    uint4 gated_reg[2];
    float amax_loc = 0.0f;
    uint32_t nfin_loc = 0u;

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const uint32_t g = onda + uint32_t(p) * 8u;
        const uint32_t col = g * 256u + lane * 8u;
        const uint4 av = *reinterpret_cast<const uint4*>(attn_tok + col);
        const uint4 gv = *reinterpret_cast<const uint4*>(gate_tok + col);
        const uint32_t pa[4] = {av.x, av.y, av.z, av.w};
        const uint32_t pg[4] = {gv.x, gv.y, gv.z, gv.w};
        uint32_t po[4];
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float a0 = bf16_para_f32_g15(static_cast<uint16_t>(pa[w]));
            const float a1 = bf16_para_f32_g15(static_cast<uint16_t>(pa[w] >> 16));
            const float g0 = bf16_para_f32_g15(static_cast<uint16_t>(pg[w]));
            const float g1 = bf16_para_f32_g15(static_cast<uint16_t>(pg[w] >> 16));
            const float s0 = 1.0f / (1.0f + expf(-g0));
            const float s1 = 1.0f / (1.0f + expf(-g1));
            const uint16_t b0 = f32_para_bf16_g15(a0 * s0);
            const uint16_t b1 = f32_para_bf16_g15(a1 * s1);
            po[w] = empacotar_bf16x2_g15(b0, b1);
            const float y0 = bf16_para_f32_g15(b0);
            const float y1 = bf16_para_f32_g15(b1);
            if (!isfinite(y0) || !isfinite(y1)) nfin_loc = 1u;
            const float m0 = fabsf(y0);
            const float m1 = fabsf(y1);
            const float am = (m0 > m1) ? m0 : m1;
            if (am > amax_loc) amax_loc = am;
        }
        gated_reg[p] = make_uint4(po[0], po[1], po[2], po[3]);
    }

    __shared__ float lds_amax[8];
    __shared__ uint32_t lds_nfin[8];
    amax_loc = max_onda32_g15(amax_loc);
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) nfin_loc |= __shfl_xor(nfin_loc, off, 32);
    if (lane == 0u) {
        lds_amax[onda] = amax_loc;
        lds_nfin[onda] = nfin_loc;
    }
    __syncthreads();

    if (onda == 0u) {
        float mx = (lane < 8u) ? lds_amax[lane] : 0.0f;
        uint32_t nf = (lane < 8u) ? lds_nfin[lane] : 0u;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            const float o = __shfl_xor(mx, off, 32);
            if (o > mx) mx = o;
            nf |= __shfl_xor(nf, off, 32);
        }
        if (lane == 0u) {
            const float sc = (nf != 0u) ? NAN : arredondar_escala_fp16_qat_g15(mx);
            lds_amax[0] = sc;
            scale_x_out[m] = sc;
        }
    }
    __syncthreads();

    const float scale_x = lds_amax[0];
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const uint32_t g = onda + uint32_t(p) * 8u;
        const uint32_t col = g * 256u + lane * 8u;
        const uint32_t ws[4] = {gated_reg[p].x, gated_reg[p].y, gated_reg[p].z, gated_reg[p].w};
        int8_t q[8];
        int32_t s8 = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int8_t q0 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(ws[j])), scale_x);
            const int8_t q1 = quantizar_escalar_qat_int8_g15(bf16_para_f32_g15(static_cast<uint16_t>(ws[j] >> 16)), scale_x);
            q[2 * j] = q0;
            q[2 * j + 1] = q1;
            s8 += int32_t(q0) + int32_t(q1);
        }
        *reinterpret_cast<uint2*>(dst_xq + col) = make_uint2(
            empacotar_i8x4_u32_g15(q[0], q[1], q[2], q[3]),
            empacotar_i8x4_u32_g15(q[4], q[5], q[6], q[7]));
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            s8 += __shfl_xor(s8, off, 32);
        }
        if (lane == 0u) {
            dst_sx[g] = s8;
        }
    }
}

/**
 * Despacha `glimmer15_porta_atencao_quantizar_qat_int8_g15` (`sigmoid(attn_gate)` + quantização QAT `INT8a` em `D_Q = 4096`).
 *
 * @param attn_in `[m_real, 4096]` BF16 saída pura da `FlashAttention`
 * @param qkv_gate_in `[m_real, 8704]` BF16 buffer com `attn_gate` em `[4096 .. 8192)`
 * @param m_real linhas `M` ativas (`>= 1`)
 * @param scratch_qat_int8 buffer device alinhado a `>= 16 B`
 * @param scratch_qat_bytes capacidade em bytes de `scratch_qat_int8`
 * @param stream stream HIP
 * @return VisaoScratchQATInt8G15 visão pronta para `lancar_gemm_fq4_x_ja_quantizado_g15(L.o_proj, ...)`
 * @throws std::runtime_error se ponteiros/capacidade forem inválidos ou o lançamento HIP falhar
 * @llmdoc Elimina `52` lançamentos e `1,70 GiB/onda` de tráfego DRAM sobre `d_attn_out_` no prefill QAT `INT4`.
 */
inline VisaoScratchQATInt8G15 lancar_porta_atencao_quantizar_qat_int8_g15(
    const uint16_t* attn_in,
    const uint16_t* qkv_gate_in,
    uint32_t m_real,
    void* scratch_qat_int8,
    size_t scratch_qat_bytes,
    hipStream_t stream
) {
    constexpr uint32_t D_Q = uint32_t(dimensoes_glimmer15::DIM_Q);
    if (attn_in == nullptr || qkv_gate_in == nullptr) {
        throw std::runtime_error("lancar_porta_atencao_quantizar_qat_int8_g15: attn_in and qkv_gate_in must be non-null");
    }
    const auto vis = particionar_scratch_qat_int8_g15(scratch_qat_int8, scratch_qat_bytes, m_real, D_Q);
    if (m_real > 0u) {
        lancar_kernel_denso_hip_g15(
            glimmer15_porta_atencao_quantizar_qat_int8_g15, dim3(m_real), dim3(256u), stream, false,
            attn_in, qkv_gate_in, m_real, vis.x_q, vis.scale_x, vis.soma_x);
    }
    return vis;
}

/**
 * Funde `post_norm_residual` (`MuseGlimmerTextCenteredRMSNorm`, `eps_post = 1e-8`, atualização in-place de `residual` +
 * captura opcional do tap `DFlash2`) diretamente com a `MuseGlimmerTextCenteredRMSNorm` + quantização dinâmica QAT `INT8`
 * da subcamada seguinte (`pre_feedforward_layernorm` ou `layers[c+1].input_layernorm`, `eps_pre = 1e-5`) via LDS
 * (`lds_res[6656]` = `13.312 B <= 16 KiB`), preservando as duas ordens de redução `0 ULP` bit a bit.
 *
 * @param sub_saida `[m_real, 6656]` BF16 saída de `o_proj` ou `down_proj`
 * @param peso_post `[6656]` BF16 peso da norma centrada pós-subcamada (`eps_post = 1e-8`)
 * @param residual `[m_real, 6656]` BF16 acumulador residual atualizado in-place
 * @param peso_pre `[6656]` BF16 peso da norma centrada pré-subcamada seguinte (`eps_pre = 1e-5`)
 * @param m_real quantidade `M` de tokens
 * @param eps_post constante `epsilon` pós-subcamada (`1e-8f`)
 * @param eps_pre constante `epsilon` pré-subcamada (`1e-5f`)
 * @param x_q_out `[m_real, 6656]` `int8_t` saída quantizada QAT para a subcamada seguinte
 * @param scale_x_out `[m_real]` `float` escala por token arredondada a `FP16`
 * @param soma_x_out `[m_real, 26]` `int32_t` soma exata por grupo de `256` colunas
 * @param d_x_norm_bf16_out `[m_real, passo_x_norm]` BF16 saída normalizada opcional para a NPU (`nullptr` omite escrita)
 * @param passo_x_norm stride BF16 de `d_x_norm_bf16_out` (`6656`)
 * @param taps_dflash2 buffer `[M_cap, 33280]` BF16 opcional (`nullptr` quando não há captura de tap)
 * @param indice_tap `0..4` nas camadas `{1, 13, 25, 37, 49}` (`< 0` nas demais)
 * @param desl_token_tap primeiro token a capturar em `taps_dflash2`
 * @param max_tokens_tap máximo de tokens a gravar em `taps_dflash2`
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(m_real)`, Block: `(256)` (`8` ondas `wave32`, `13.408 B <= 16 KiB` LDS -> `4` CTAs/CU = `32` ondas/WGP,
 *   `0 B/lane` scratch e `0` spill nas 3 ISAs). Elimina `103` lançamentos de kernel por passo/onda e `2,68 GiB/onda` de
 *   releituras de `d_residual_` da DRAM.
 */
__global__ __launch_bounds__(256, 4)
inline void glimmer15_post_norm_residual_rmsnorm_qat_int8_g15(
    const uint16_t* __restrict__ sub_saida,
    const uint16_t* __restrict__ peso_post,
    uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ peso_pre,
    uint32_t m_real,
    float eps_post,
    float eps_pre,
    int8_t* __restrict__ x_q_out,
    float* __restrict__ scale_x_out,
    int32_t* __restrict__ soma_x_out,
    uint16_t* __restrict__ d_x_norm_bf16_out = nullptr,
    uint32_t passo_x_norm = 6656u,
    uint16_t* __restrict__ taps_dflash2 = nullptr,
    int32_t indice_tap = -1,
    uint32_t desl_token_tap = 0u,
    uint32_t max_tokens_tap = 0u
) {
    const uint32_t m = blockIdx.x;
    if (m >= m_real) return;

    constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);              // 6656
    constexpr uint32_t NUM_GRUPOS = H >> 8;                                    // 26
    constexpr uint32_t CTX_DF2 = uint32_t(dimensoes_glimmer15::DF2_DIM_CONTEXTO);

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint16_t* sub = sub_saida + uint64_t(m) * H;
    uint16_t* res = residual + uint64_t(m) * H;

    __shared__ alignas(16) uint16_t lds_res[H];
    __shared__ float lds_red[8];
    __shared__ float lds_amax[8];
    __shared__ uint32_t lds_nfin[8];

    // Estágio 1: post_norm_residual (ordem de soma stride-256 idêntica a glimmer15_post_norm_residual_m16 -> 0 ULP)
    float s2_post = 0.0f;
    for (uint32_t d = tid; d < H; d += 256u) {
        const float x = bf16_para_f32_g15(sub[d]);
        s2_post = fmaf(x, x, s2_post);
    }
    s2_post = somar_onda32_g15(s2_post);
    if (lane == 0u) lds_red[onda] = s2_post;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) lds_red[0] = rsqrtf(tot * (1.0f / float(H)) + eps_post);
    }
    __syncthreads();
    const float inv_post = lds_red[0];

    const bool gravar_tap = (taps_dflash2 != nullptr && indice_tap >= 0 &&
                             m >= desl_token_tap && (m - desl_token_tap) < max_tokens_tap);
    uint16_t* dst_tap = gravar_tap
        ? (taps_dflash2 + uint64_t(m - desl_token_tap) * CTX_DF2 + uint64_t(uint32_t(indice_tap)) * H)
        : nullptr;

    for (uint32_t d = tid; d < H; d += 256u) {
        const float normado = bf16_para_f32_g15(sub[d]) * inv_post * (1.0f + bf16_para_f32_g15(peso_post[d]));
        const uint16_t soma = f32_para_bf16_g15(bf16_para_f32_g15(res[d]) + normado);
        res[d] = soma;
        lds_res[d] = soma;
        if (dst_tap != nullptr) dst_tap[d] = soma;
    }
    __syncthreads();

    // Estágio 2: rmsnorm_quantizar_qat_int8 (ordem uint4 contígua idêntica a glimmer15_rmsnorm_quantizar_qat_int8 -> 0 ULP)
    const uint32_t stride_norm = (passo_x_norm != 0u) ? passo_x_norm : H;
    uint16_t* dst_norm = (d_x_norm_bf16_out != nullptr)
        ? (d_x_norm_bf16_out + uint64_t(m) * uint64_t(stride_norm))
        : nullptr;
    int8_t* dst_xq = x_q_out + size_t(m) * size_t(H);
    int32_t* dst_sx = soma_x_out + size_t(m) * size_t(NUM_GRUPOS);

    uint4 x_reg[4];
    uint4 w_reg[4];
    float s2_pre = 0.0f;
    uint32_t nfin_loc = 0u;

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t g = onda + uint32_t(p) * 8u;
        if (g < NUM_GRUPOS) {
            const uint32_t col = g * 256u + lane * 8u;
            const uint4 xv = *reinterpret_cast<const uint4*>(lds_res + col);
            x_reg[p] = xv;
            w_reg[p] = (peso_pre != nullptr)
                ? *reinterpret_cast<const uint4*>(peso_pre + col)
                : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t xs[4] = {xv.x, xv.y, xv.z, xv.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float x0 = bf16_para_f32_g15(static_cast<uint16_t>(xs[j]));
                const float x1 = bf16_para_f32_g15(static_cast<uint16_t>(xs[j] >> 16));
                if (!isfinite(x0) || !isfinite(x1)) nfin_loc = 1u;
                s2_pre = fmaf(x0, x0, s2_pre);
                s2_pre = fmaf(x1, x1, s2_pre);
            }
        } else {
            x_reg[p] = make_uint4(0u, 0u, 0u, 0u);
            w_reg[p] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    s2_pre = somar_onda32_g15(s2_pre);
    if (lane == 0u) lds_red[onda] = s2_pre;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) {
            lds_red[0] = rsqrtf(tot * (1.0f / static_cast<float>(H)) + eps_pre);
        }
    }
    __syncthreads();
    const float inv_pre = lds_red[0];

    float amax_loc = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t g = onda + uint32_t(p) * 8u;
        if (g < NUM_GRUPOS) {
            const uint32_t xs[4] = {x_reg[p].x, x_reg[p].y, x_reg[p].z, x_reg[p].w};
            const uint32_t ws[4] = {w_reg[p].x, w_reg[p].y, w_reg[p].z, w_reg[p].w};
            uint32_t ns[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w0 = (peso_pre != nullptr)
                    ? (1.0f + bf16_para_f32_g15(static_cast<uint16_t>(ws[j])))
                    : 1.0f;
                const float w1 = (peso_pre != nullptr)
                    ? (1.0f + bf16_para_f32_g15(static_cast<uint16_t>(ws[j] >> 16)))
                    : 1.0f;
                const uint16_t b0 = f32_para_bf16_g15(bf16_para_f32_g15(static_cast<uint16_t>(xs[j])) * inv_pre * w0);
                const uint16_t b1 = f32_para_bf16_g15(bf16_para_f32_g15(static_cast<uint16_t>(xs[j] >> 16)) * inv_pre * w1);
                ns[j] = empacotar_bf16x2_g15(b0, b1);
                const float y0 = bf16_para_f32_g15(b0);
                const float y1 = bf16_para_f32_g15(b1);
                if (!isfinite(y0) || !isfinite(y1)) nfin_loc = 1u;
                const float a0 = fabsf(y0);
                const float a1 = fabsf(y1);
                const float am = (a0 > a1) ? a0 : a1;
                if (am > amax_loc) amax_loc = am;
            }
            const uint4 nv = make_uint4(ns[0], ns[1], ns[2], ns[3]);
            x_reg[p] = nv;
            if (dst_norm != nullptr) {
                *reinterpret_cast<uint4*>(dst_norm + g * 256u + lane * 8u) = nv;
            }
        }
    }

    amax_loc = max_onda32_g15(amax_loc);
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) nfin_loc |= __shfl_xor(nfin_loc, off, 32);
    if (lane == 0u) {
        lds_amax[onda] = amax_loc;
        lds_nfin[onda] = nfin_loc;
    }
    __syncthreads();

    if (onda == 0u) {
        float mx = (lane < 8u) ? lds_amax[lane] : 0.0f;
        uint32_t nf = (lane < 8u) ? lds_nfin[lane] : 0u;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            const float o = __shfl_xor(mx, off, 32);
            if (o > mx) mx = o;
            nf |= __shfl_xor(nf, off, 32);
        }
        if (lane == 0u) {
            const float sc = (nf != 0u) ? NAN : arredondar_escala_fp16_qat_g15(mx);
            lds_amax[0] = sc;
            scale_x_out[m] = sc;
        }
    }
    __syncthreads();

    const float scale_x = lds_amax[0];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t g = onda + uint32_t(p) * 8u;
        if (g < NUM_GRUPOS) {
            const uint32_t ns[4] = {x_reg[p].x, x_reg[p].y, x_reg[p].z, x_reg[p].w};
            int8_t q[8];
            int32_t s8 = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int8_t q0 = quantizar_escalar_qat_int8_g15(
                    bf16_para_f32_g15(static_cast<uint16_t>(ns[j])), scale_x);
                const int8_t q1 = quantizar_escalar_qat_int8_g15(
                    bf16_para_f32_g15(static_cast<uint16_t>(ns[j] >> 16)), scale_x);
                q[2 * j] = q0;
                q[2 * j + 1] = q1;
                s8 += int32_t(q0) + int32_t(q1);
            }
            *reinterpret_cast<uint2*>(dst_xq + g * 256u + lane * 8u) = make_uint2(
                empacotar_i8x4_u32_g15(q[0], q[1], q[2], q[3]),
                empacotar_i8x4_u32_g15(q[4], q[5], q[6], q[7]));
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                s8 += __shfl_xor(s8, off, 32);
            }
            if (lane == 0u) {
                dst_sx[g] = s8;
            }
        }
    }
}

/**
 * Despacha `glimmer15_post_norm_residual_rmsnorm_qat_int8_g15` fundindo `post_norm_residual` (+ tap opcional `DFlash2`)
 * com `rmsnorm_quantizar_qat_int8` da subcamada seguinte (`K = 6656`).
 *
 * @param sub_saida `[m_real, 6656]` BF16 saída de `o_proj` ou `down_proj`
 * @param peso_post `[6656]` BF16 peso da norma pós-subcamada (`eps_post = 1e-8`)
 * @param residual `[m_real, 6656]` BF16 acumulador residual atualizado in-place
 * @param peso_pre `[6656]` BF16 peso da norma pré-subcamada seguinte (`eps_pre = 1e-5`)
 * @param m_real linhas `M` ativas (`>= 1`)
 * @param eps_post constante `epsilon` pós-subcamada (`1e-8f`)
 * @param eps_pre constante `epsilon` pré-subcamada (`1e-5f`)
 * @param scratch_qat_int8 buffer device alinhado a `>= 16 B`
 * @param scratch_qat_bytes capacidade em bytes de `scratch_qat_int8`
 * @param stream stream HIP
 * @param d_x_norm_bf16_out `[m_real, passo_x_norm]` BF16 saída opcional para a NPU (`nullptr` omite escrita)
 * @param passo_x_norm stride BF16 de `d_x_norm_bf16_out` (`6656`)
 * @param taps_dflash2 buffer `[M_cap, 33280]` BF16 opcional (`nullptr` sem captura)
 * @param indice_tap `0..4` nas camadas de tap (`-1` nas demais)
 * @param desl_token_tap primeiro token a capturar em `taps_dflash2`
 * @param max_tokens_tap máximo de tokens a gravar em `taps_dflash2`
 * @return VisaoScratchQATInt8G15 visão pronta para `lancar_gemm_fq4_x_ja_quantizado_g15`
 * @throws std::runtime_error se ponteiros/capacidade forem inválidos ou o lançamento HIP falhar
 * @llmdoc Preserva paridade `0 ULP` bit a bit em `Decode M = 1`, `Verify M = 16` e `Prefill M = 2048`.
 */
inline VisaoScratchQATInt8G15 lancar_post_norm_residual_rmsnorm_qat_int8_g15(
    const uint16_t* sub_saida,
    const uint16_t* peso_post,
    uint16_t* residual,
    const uint16_t* peso_pre,
    uint32_t m_real,
    float eps_post,
    float eps_pre,
    void* scratch_qat_int8,
    size_t scratch_qat_bytes,
    hipStream_t stream,
    uint16_t* d_x_norm_bf16_out = nullptr,
    uint32_t passo_x_norm = 6656u,
    uint16_t* taps_dflash2 = nullptr,
    int32_t indice_tap = -1,
    uint32_t desl_token_tap = 0u,
    uint32_t max_tokens_tap = 0u
) {
    constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);
    if (sub_saida == nullptr || peso_post == nullptr || residual == nullptr ||
        (d_x_norm_bf16_out != nullptr && passo_x_norm != 0u && passo_x_norm < H)) {
        throw std::runtime_error(
            "lancar_post_norm_residual_rmsnorm_qat_int8_g15: sub_saida, peso_post, and residual must be non-null");
    }
    const auto vis = particionar_scratch_qat_int8_g15(scratch_qat_int8, scratch_qat_bytes, m_real, H);
    if (m_real > 0u) {
        const uint32_t stride_norm = (passo_x_norm != 0u) ? passo_x_norm : H;
        lancar_kernel_denso_hip_g15(
            glimmer15_post_norm_residual_rmsnorm_qat_int8_g15, dim3(m_real), dim3(256u), stream, false,
            sub_saida, peso_post, residual, peso_pre, m_real, eps_post, eps_pre,
            vis.x_q, vis.scale_x, vis.soma_x, d_x_norm_bf16_out, stride_norm,
            taps_dflash2, indice_tap, desl_token_tap, max_tokens_tap);
    }
    return vis;
}

/**
 * Despacha GEMV/GEMM QAT `INT4w × INT8a` (`FractionalQ4G256`) consumindo ativações `(x_q, scale_x, soma_x)` já quantizadas.
 *
 * @param mat matriz residente em `FormatoMatrizGlimmer15::FractionalQ4G256` (`FLAG_MATRIZ_G15_W4A16_BF16 == 0`)
 * @param x_q `[m_real, passo_xq]` `int8_t` ativações já quantizadas
 * @param scale_x `[m_real]` `float` escalas por token
 * @param soma_x `[m_real, passo_xq / 256]` `int32_t` somas por grupo de `256` colunas
 * @param passo_xq stride em `int8_t` de `x_q` (`% 256 == 0`, ex.: `K_total`)
 * @param desl_xq coluna inicial em `x_q` correspondente a `desl_k` (`% 256 == 0`, `g_ini = desl_xq / 256`)
 * @param Y `[m_real, passo_y]` BF16 saída
 * @param m_real linhas `M` ativas (`1` -> GEMV 0-LDS/0-barreira; `2..16` -> WMMA `m16`; `> 16` -> WMMA `prefill_k64`)
 * @param passo_y stride BF16 de `Y`
 * @param desl_n linha inicial em `mat` (`% 16 == 0`)
 * @param n_fatia linhas `N` a calcular (`% 16 == 0`)
 * @param desl_k coluna inicial em `mat` (`% 256 == 0`)
 * @param k_fatia colunas `K` da redução (`% 256 == 0`)
 * @param desl_y coluna inicial em `Y`
 * @param acumular verdadeiro para somar `+=` em `Y`
 * @param stream stream HIP
 * @param ao_lado verdadeiro para despachar com `hipExtAnyOrderLaunch` (seguro entre fatias somente-leitura de `x_q`)
 * @return void
 * @throws std::runtime_error se o descritor/alinhamentos forem inválidos ou `hipExtLaunchKernel` falhar
 * @llmdoc Suporta fatias parciais arbitrárias de `K` (`c_ini % 256 == 0`, inclusive `c_ini = 6144 = 24 * 256`) com `0`
 *   cópia e `0` re-quantização sobre `[M, K_total]`.
 */
inline void lancar_gemm_fq4_x_ja_quantizado_g15(
    const MatrizDensaGlimmer15GPU& mat,
    const int8_t* x_q,
    const float* scale_x,
    const int32_t* soma_x,
    uint32_t passo_xq,
    uint32_t desl_xq,
    uint16_t* Y,
    uint32_t m_real,
    uint32_t passo_y,
    uint32_t desl_n,
    uint32_t n_fatia,
    uint32_t desl_k,
    uint32_t k_fatia,
    uint32_t desl_y,
    bool acumular,
    hipStream_t stream,
    bool ao_lado = false
) {
    if (m_real == 0u || n_fatia == 0u || k_fatia == 0u) return;
    if (!mat.pronta() || !eh_matriz_fq4_qat_g15(mat) ||
        desl_n + n_fatia > mat.linhas || desl_k + k_fatia > mat.colunas ||
        (desl_n & 15u) != 0u || (n_fatia & 15u) != 0u ||
        (desl_k & 255u) != 0u || (k_fatia & 255u) != 0u ||
        (passo_xq & 255u) != 0u || (desl_xq & 255u) != 0u || desl_xq + k_fatia > passo_xq ||
        x_q == nullptr || scale_x == nullptr || soma_x == nullptr || Y == nullptr) {
        throw std::runtime_error("lancar_gemm_fq4_x_ja_quantizado_g15: invalid FractionalQ4G256 slice or scratch pointers");
    }
    if (m_real == 1u) {
        const dim3 grade((n_fatia + 31u) >> 5);
        lancar_kernel_denso_hip_g15(
            glimmer15_gemv_fq4_int8a_x_pre_m1, grade, dim3(256u), stream, ao_lado,
            mat, x_q, scale_x, soma_x, desl_xq, Y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
    } else if (m_real <= 16u) {
        const dim3 grade((n_fatia + 63u) / 64u, (m_real + 15u) / 16u);
        lancar_kernel_denso_hip_g15(
            glimmer15_wmma_fq4_int8a_m16, grade, dim3(256u), stream, ao_lado,
            mat, static_cast<const uint16_t*>(nullptr), x_q, scale_x, soma_x, Y,
            m_real, 0u, passo_xq, desl_xq, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
    } else if (m_real <= 32u) {
        if (n_fatia <= 2560u) {
            const dim3 grade((n_fatia + 31u) / 32u, 1u);
            lancar_kernel_denso_hip_g15(
                glimmer15_wmma_fq4_int8a_lote_splitk2_bn32<32u>, grade, dim3(256u), stream, ao_lado,
                x_q, scale_x, soma_x, mat, Y,
                m_real, passo_xq, desl_xq, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
        } else {
            const dim3 grade((n_fatia + 63u) / 64u, 1u);
            lancar_kernel_denso_hip_g15(
                glimmer15_wmma_fq4_int8a_lote_bn64<32u>, grade, dim3(256u), stream, ao_lado,
                x_q, scale_x, soma_x, mat, Y,
                m_real, passo_xq, desl_xq, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
        }
    } else if (m_real <= 64u) {
        if (n_fatia <= 2560u) {
            const dim3 grade((n_fatia + 31u) / 32u, 1u);
            lancar_kernel_denso_hip_g15(
                glimmer15_wmma_fq4_int8a_lote_splitk2_bn32<64u>, grade, dim3(256u), stream, ao_lado,
                x_q, scale_x, soma_x, mat, Y,
                m_real, passo_xq, desl_xq, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
        } else {
            const dim3 grade((n_fatia + 63u) / 64u, 1u);
            lancar_kernel_denso_hip_g15(
                glimmer15_wmma_fq4_int8a_lote_bn64<64u>, grade, dim3(256u), stream, ao_lado,
                x_q, scale_x, soma_x, mat, Y,
                m_real, passo_xq, desl_xq, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
        }
    } else if (m_real <= 192u) {
        const dim3 grade((m_real + 31u) / 32u, (n_fatia + 127u) / 128u);
        lancar_kernel_denso_hip_g15(
            glimmer15_wmma_fq4_int8a_medio_m32_n128, grade, dim3(128u), stream, ao_lado,
            x_q, scale_x, soma_x, mat, Y,
            m_real, passo_xq, desl_xq, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
    } else {
        const uint32_t faixas_m = (m_real + 127u) / 128u;
        const uint32_t blocos_n256 = (n_fatia + 255u) / 256u;
        if (n_fatia >= 2048u && (faixas_m * blocos_n256) >= 40u) {
            const dim3 grade(faixas_m, blocos_n256);
            lancar_kernel_denso_hip_g15(
                glimmer15_wmma_fq4_int8a_prefill_k64<256u>, grade, dim3(512u), stream, ao_lado,
                x_q, scale_x, soma_x, mat, Y,
                m_real, passo_xq, desl_xq, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
        } else {
            const dim3 grade(faixas_m, (n_fatia + 127u) / 128u);
            lancar_kernel_denso_hip_g15(
                glimmer15_wmma_fq4_int8a_prefill_k64<128u>, grade, dim3(256u), stream, ao_lado,
                x_q, scale_x, soma_x, mat, Y,
                m_real, passo_xq, desl_xq, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
        }
    }
}

/**
 * Sobrecarga de `lancar_gemm_fq4_x_ja_quantizado_g15` consumindo diretamente uma `VisaoScratchQATInt8G15` `[M, K_total]`.
 *
 * @param mat matriz residente em `FormatoMatrizGlimmer15::FractionalQ4G256`
 * @param vis_q8 visão `(x_q, scale_x, soma_x, k_stride = K_total)` preenchida para `[m_real, K_total]`
 * @param Y `[m_real, passo_y]` BF16 saída
 * @param m_real linhas `M` ativas
 * @param passo_y stride BF16 de `Y`
 * @param desl_n linha inicial em `mat` (`% 16 == 0`)
 * @param n_fatia linhas `N` a calcular (`% 16 == 0`)
 * @param desl_k coluna inicial `c_ini` em `mat` e em `vis_q8` (`% 256 == 0`)
 * @param k_fatia colunas `K` da redução (`% 256 == 0`)
 * @param desl_y coluna inicial em `Y`
 * @param acumular verdadeiro para somar `+=` em `Y`
 * @param stream stream HIP
 * @param ao_lado verdadeiro para despachar com `hipExtAnyOrderLaunch`
 * @return void
 * @throws std::runtime_error se `vis_q8` ou os limites da fatia forem inválidos
 * @llmdoc Indexa `desl_xq = desl_k` (`g_ini = desl_k / 256`) com stride `vis_q8.k_stride` (`num_grupos_total = K_total / 256`).
 */
inline void lancar_gemm_fq4_x_ja_quantizado_g15(
    const MatrizDensaGlimmer15GPU& mat,
    const VisaoScratchQATInt8G15& vis_q8,
    uint16_t* Y,
    uint32_t m_real,
    uint32_t passo_y,
    uint32_t desl_n,
    uint32_t n_fatia,
    uint32_t desl_k,
    uint32_t k_fatia,
    uint32_t desl_y,
    bool acumular,
    hipStream_t stream,
    bool ao_lado = false
) {
    lancar_gemm_fq4_x_ja_quantizado_g15(
        mat, vis_q8.x_q, vis_q8.scale_x, vis_q8.soma_x, vis_q8.k_stride, desl_k,
        Y, m_real, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular, stream, ao_lado);
}

/**
 * Despacha projeção fatiada `[desl_n .. desl_n + n_fatia) × [c_ini .. c_ini + k_fatia)` sobre `X` já quantizado para `[M, K_total]`.
 *
 * @param mat matriz residente em `FormatoMatrizGlimmer15::FractionalQ4G256`
 * @param d_x_q8 `[m_real, k_total]` `int8_t` ativações quantizadas
 * @param d_x_sc_f16 `[m_real]` `float` escalas por token arredondadas a `FP16`
 * @param d_x_sum_g256 `[m_real, k_total / 256]` `int32_t` somas por grupo `gs = 256`
 * @param k_total largura total `K_total` quantizada em `d_x_q8` e `d_x_sum_g256` (`% 256 == 0`)
 * @param Y `[m_real, passo_y]` BF16 saída
 * @param m_real linhas `M` ativas
 * @param passo_y stride BF16 de `Y`
 * @param desl_n linha inicial em `mat` (`% 16 == 0`)
 * @param n_fatia linhas `N` a calcular (`% 16 == 0`)
 * @param c_ini coluna inicial em `mat` e em `d_x_q8` (`% 256 == 0`, deslocamento de grupo `g_ini = c_ini / 256`)
 * @param k_fatia colunas `K` da fatia (`% 256 == 0`)
 * @param desl_y coluna inicial em `Y`
 * @param acumular verdadeiro para somar `+=` em `Y`
 * @param stream stream HIP
 * @param ao_lado verdadeiro para despachar com `hipExtAnyOrderLaunch`
 * @return void
 * @throws std::runtime_error se `c_ini % 256 != 0` ou os limites/ponteiros forem inválidos
 * @llmdoc Preserva `0` cópia e `0` re-quantização em fatias integrais e parciais (`ex.: c_ini = 6144 = 24 * 256`).
 */
inline void lancar_gemm_fq4_fatiado_x_ja_quantizado_g15(
    const MatrizDensaGlimmer15GPU& mat,
    const int8_t* d_x_q8,
    const float* d_x_sc_f16,
    const int32_t* d_x_sum_g256,
    uint32_t k_total,
    uint16_t* Y,
    uint32_t m_real,
    uint32_t passo_y,
    uint32_t desl_n,
    uint32_t n_fatia,
    uint32_t c_ini,
    uint32_t k_fatia,
    uint32_t desl_y,
    bool acumular,
    hipStream_t stream,
    bool ao_lado = false
) {
    lancar_gemm_fq4_x_ja_quantizado_g15(
        mat, d_x_q8, d_x_sc_f16, d_x_sum_g256, k_total, c_ini,
        Y, m_real, passo_y, desl_n, n_fatia, c_ini, k_fatia, desl_y, acumular, stream, ao_lado);
}

/**
 * Sobrecarga de `lancar_gemm_fq4_x_ja_quantizado_g15` a partir do buffer `scratch_qat_int8` já preenchido sobre `k_quantizado` colunas.
 *
 * @param mat matriz residente em `FormatoMatrizGlimmer15::FractionalQ4G256`
 * @param scratch_qat_int8 buffer device preenchido previamente por `lancar_quantizar_x_qat_int8_g15` ou `lancar_rmsnorm_quantizar_qat_int8_g15`
 * @param scratch_qat_bytes capacidade em bytes de `scratch_qat_int8`
 * @param k_quantizado largura total `K` quantizada em `scratch_qat_int8` (`ex.: mat.colunas`)
 * @param Y `[m_real, passo_y]` BF16 saída
 * @param m_real linhas `M` ativas
 * @param passo_y stride BF16 de `Y`
 * @param desl_n linha inicial em `mat` (`% 16 == 0`)
 * @param n_fatia linhas `N` a calcular (`% 16 == 0`)
 * @param desl_k coluna inicial em `mat` e em `scratch_qat_int8` (`% 256 == 0`)
 * @param k_fatia colunas `K` da redução (`% 256 == 0`)
 * @param desl_y coluna inicial em `Y`
 * @param acumular verdadeiro para somar `+=` em `Y`
 * @param stream stream HIP
 * @param ao_lado verdadeiro para despachar com `hipExtAnyOrderLaunch`
 * @return void
 * @throws std::runtime_error se o buffer de scratch ou os limites da fatia forem inválidos
 * @llmdoc Indexa automaticamente `desl_xq = desl_k` dentro do `x_q [m_real, k_quantizado]` pré-quantizado.
 */
inline void lancar_gemm_fq4_x_ja_quantizado_g15(
    const MatrizDensaGlimmer15GPU& mat,
    const void* scratch_qat_int8,
    size_t scratch_qat_bytes,
    uint32_t k_quantizado,
    uint16_t* Y,
    uint32_t m_real,
    uint32_t passo_y,
    uint32_t desl_n,
    uint32_t n_fatia,
    uint32_t desl_k,
    uint32_t k_fatia,
    uint32_t desl_y,
    bool acumular,
    hipStream_t stream,
    bool ao_lado = false
) {
    if (m_real == 0u || n_fatia == 0u || k_fatia == 0u) return;
    const auto vis = particionar_scratch_qat_int8_g15(
        const_cast<void*>(scratch_qat_int8), scratch_qat_bytes, m_real, k_quantizado);
    lancar_gemm_fq4_x_ja_quantizado_g15(
        mat, vis.x_q, vis.scale_x, vis.soma_x, k_quantizado, desl_k,
        Y, m_real, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular, stream, ao_lado);
}

/**
 * Sobrecarga de `lancar_projecao_densa_fatiada_g15` consumindo ativações QAT `INT8` já quantizadas para `[m_real, k_total]`.
 *
 * @param mat matriz residente em `FormatoMatrizGlimmer15::FractionalQ4G256`
 * @param vis_q8 visão `(x_q, scale_x, soma_x, k_stride = K_total)` já quantizada
 * @param Y `[m_real, passo_y]` BF16 saída
 * @param m_real linhas `M` ativas
 * @param passo_y stride BF16 de `Y`
 * @param desl_n deslocamento de linha em `mat` (`% 16 == 0`)
 * @param n_fatia linhas `N` a calcular (`% 16 == 0`)
 * @param desl_k coluna inicial `c_ini` em `mat` e em `vis_q8` (`% 256 == 0`)
 * @param k_fatia colunas `K` da redução (`% 256 == 0`)
 * @param desl_y deslocamento de coluna em `Y`
 * @param acumular verdadeiro para somar `+=` em `Y`
 * @param stream stream HIP
 * @param ao_lado verdadeiro para despachar com `hipExtAnyOrderLaunch`
 * @return void
 * @throws std::runtime_error se `desl_k % 256 != 0` ou o descritor/fatia forem inválidos
 * @llmdoc Aplicável sempre que `c_ini % 256 == 0`, encaminhando diretamente para `lancar_gemm_fq4_x_ja_quantizado_g15`.
 */
inline void lancar_projecao_densa_fatiada_g15(
    const MatrizDensaGlimmer15GPU& mat,
    const VisaoScratchQATInt8G15& vis_q8,
    uint16_t* Y,
    uint32_t m_real,
    uint32_t passo_y,
    uint32_t desl_n,
    uint32_t n_fatia,
    uint32_t desl_k,
    uint32_t k_fatia,
    uint32_t desl_y,
    bool acumular,
    hipStream_t stream,
    bool ao_lado = false
) {
    lancar_gemm_fq4_x_ja_quantizado_g15(
        mat, vis_q8, Y, m_real, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular, stream, ao_lado);
}

/**
 * Despachante host unificado para projeção linear densa fatiada (`M = 1` GEMV; `2..16`, `17..64` e `> 64` WMMA).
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
 * @param ao_lado verdadeiro para despachar com `hipExtAnyOrderLaunch` sem barreira implícita com o kernel anterior
 * @param scratch_qat_int8 buffer temporário opcional para quantização dinâmica QAT `INT8a` (`nullptr` se ausente)
 * @param scratch_qat_bytes capacidade em bytes de `scratch_qat_int8`
 * @return void
 * @throws std::runtime_error descritor/fatia inválidos ou falha em `hipExtLaunchKernel`
 * @llmdoc Para `FractionalQ4G256` QAT (`FLAG_MATRIZ_G15_W4A16_BF16 == 0`), roteia `M = 1` para
 *   `glimmer15_quantizar_x_qat_int8_g15` + `glimmer15_gemv_fq4_int8a_x_pre_m1` (quando `scratch_qat_int8` está disponível,
 *   eliminando `N/32` quantizações redundantes) ou `glimmer15_gemv_fq4_int8a_m1`, `2..16` para
 *   `glimmer15_wmma_fq4_int8a_m16` (`BN = 64, Split-K2`, `1` única leitura de `x_q` por grupo de `64` colunas `N`),
 *   `17..192` para `glimmer15_wmma_fq4_int8a_medio_m32_n128` e `M > 192` para `glimmer15_wmma_fq4_int8a_prefill_k64`;
 *   nos demais formatos, roteia `FractionalQ4G256` `W4A16 BF16` e `BF16Denso` para os kernels dedicados `Split-K2`
 *   (`*_m16` em `2..16` e `*_lote` em `17..64`) e `MXFP4`/`INT8`/`6b-Patch` em `2..64` para blocos `BM = 16` de
 *   `glimmer15_wmma_denso_m16_bn64_bk128` (`Split-K2` `0 ULP` entre `B = 1` e `B = 2..4`).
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
    hipStream_t stream,
    bool ao_lado = false,
    void* scratch_qat_int8 = nullptr,
    size_t scratch_qat_bytes = 0u
) {
    if (m_real == 0u || n_fatia == 0u || k_fatia == 0u) return;
    if (!mat.pronta() || desl_n + n_fatia > mat.linhas || desl_k + k_fatia > mat.colunas) {
        throw std::runtime_error("glimmer15 dense projection: invalid matrix descriptor or slice bounds");
    }

    if (eh_matriz_fq4_qat_g15(mat)) {
        if (((desl_n & 15u) != 0u) || ((n_fatia & 15u) != 0u) ||
            ((desl_k & 255u) != 0u) || ((k_fatia & 255u) != 0u)) {
            throw std::runtime_error(
                "glimmer15 QAT INT4 projection: slice bounds must align to N % 16 == 0 and K % 256 == 0");
        }
        const bool tem_scratch_q8 =
            (scratch_qat_int8 != nullptr) &&
            ((reinterpret_cast<uintptr_t>(scratch_qat_int8) & 15u) == 0u) &&
            (scratch_qat_bytes >= bytes_scratch_qat_int8_g15(m_real, k_fatia));
        if (m_real == 1u) {
            const dim3 grade((n_fatia + 31u) >> 5);
            if (tem_scratch_q8) {
                const auto vis = particionar_scratch_qat_int8_g15(scratch_qat_int8, scratch_qat_bytes, 1u, k_fatia);
                lancar_kernel_denso_hip_g15(
                    glimmer15_quantizar_x_qat_int8_g15, dim3(1u), dim3(256u), stream, ao_lado,
                    X, 1u, passo_x, desl_k, k_fatia, vis.x_q, vis.scale_x, vis.soma_x);
                lancar_kernel_denso_hip_g15(
                    glimmer15_gemv_fq4_int8a_x_pre_m1, grade, dim3(256u), stream, false,
                    mat, vis.x_q, vis.scale_x, vis.soma_x, 0u, Y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
            } else {
                lancar_kernel_denso_hip_g15(
                    glimmer15_gemv_fq4_int8a_m1, grade, dim3(256u), stream, ao_lado,
                    mat, X, Y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
            }
            return;
        }
        if (m_real <= 16u) {
            if (tem_scratch_q8) {
                const auto vis = particionar_scratch_qat_int8_g15(scratch_qat_int8, scratch_qat_bytes, m_real, k_fatia);
                lancar_kernel_denso_hip_g15(
                    glimmer15_quantizar_x_qat_int8_g15, dim3(m_real), dim3(256u), stream, ao_lado,
                    X, m_real, passo_x, desl_k, k_fatia, vis.x_q, vis.scale_x, vis.soma_x);
                lancar_kernel_denso_hip_g15(
                    glimmer15_wmma_fq4_int8a_m16, dim3((n_fatia + 63u) / 64u, 1u), dim3(256u), stream, false,
                    mat, static_cast<const uint16_t*>(nullptr), vis.x_q, vis.scale_x, vis.soma_x, Y,
                    m_real, 0u, k_fatia, 0u, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
            } else {
                lancar_kernel_denso_hip_g15(
                    glimmer15_wmma_fq4_int8a_m16, dim3((n_fatia + 63u) / 64u, 1u), dim3(256u), stream, ao_lado,
                    mat, X, static_cast<const int8_t*>(nullptr), static_cast<const float*>(nullptr),
                    static_cast<const int32_t*>(nullptr), Y,
                    m_real, passo_x, 0u, 0u, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
            }
            return;
        }
        if (!tem_scratch_q8) {
            throw std::runtime_error(
                "glimmer15 QAT INT4 projection: valid 16-byte-aligned scratch_qat_int8 buffer is mandatory for M > 16");
        }
        const auto vis = particionar_scratch_qat_int8_g15(scratch_qat_int8, scratch_qat_bytes, m_real, k_fatia);
        lancar_kernel_denso_hip_g15(
            glimmer15_quantizar_x_qat_int8_g15, dim3(m_real), dim3(256u), stream, ao_lado,
            X, m_real, passo_x, desl_k, k_fatia, vis.x_q, vis.scale_x, vis.soma_x);
        lancar_gemm_fq4_x_ja_quantizado_g15(
            mat, vis.x_q, vis.scale_x, vis.soma_x, k_fatia, 0u,
            Y, m_real, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular, stream, false);
        return;
    }

    if (m_real == 1u) {
        if (mat.formato == FormatoMatrizGlimmer15::FractionalQ4G256 &&
            ((desl_n & 15u) == 0u) && ((n_fatia & 15u) == 0u) &&
            ((desl_k & 255u) == 0u) && ((k_fatia & 255u) == 0u)) {
            const dim3 grade((n_fatia + 31u) >> 5);
            lancar_kernel_denso_hip_g15(glimmer15_gemv_fq4_w4a16_bf16_m1, grade, dim3(256u), stream, ao_lado,
                                        mat, X, Y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
        } else {
            const dim3 grade((n_fatia + 7u) / 8u);
            lancar_kernel_denso_hip_g15(glimmer15_gemv_denso_m1, grade, dim3(256u), stream, ao_lado,
                                        mat, X, Y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
        }
    } else if (m_real <= 16u) {
        if (mat.formato == FormatoMatrizGlimmer15::FractionalQ4G256 &&
            ((desl_n & 15u) == 0u) && ((n_fatia & 15u) == 0u) &&
            ((desl_k & 255u) == 0u) && ((k_fatia & 255u) == 0u)) {
            const dim3 grade((n_fatia + 63u) / 64u, 1u);
            lancar_kernel_denso_hip_g15(glimmer15_wmma_fq4_w4a16_bf16_m16, grade, dim3(256u), stream, ao_lado,
                                        mat, X, Y, m_real, passo_x, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
        } else if (mat.formato == FormatoMatrizGlimmer15::BF16Denso &&
                   ((desl_n & 15u) == 0u) && ((n_fatia & 15u) == 0u) &&
                   ((desl_k & 127u) == 0u) && ((k_fatia & 127u) == 0u) &&
                   ((mat.colunas & 127u) == 0u) && ((passo_x & 7u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(mat.dados) & 15u) == 0u)) {
            const dim3 grade((n_fatia + 31u) / 32u, 1u);
            lancar_kernel_denso_hip_g15(glimmer15_wmma_bf16_denso_m16, grade, dim3(128u), stream, ao_lado,
                                        mat, X, Y, m_real, passo_x, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
        } else {
            const dim3 grade((n_fatia + 63u) / 64u, 1u);
            lancar_kernel_denso_hip_g15(glimmer15_wmma_denso_m16_bn64_bk128, grade, dim3(256u), stream, ao_lado,
                                        mat, X, Y, m_real, passo_x, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
        }
    } else if (m_real <= 64u) {
        if (mat.formato == FormatoMatrizGlimmer15::FractionalQ4G256 &&
            ((desl_n & 15u) == 0u) && ((n_fatia & 15u) == 0u) &&
            ((desl_k & 255u) == 0u) && ((k_fatia & 255u) == 0u)) {
            const dim3 grade((n_fatia + 31u) / 32u, 1u);
            if (m_real <= 32u) {
                lancar_kernel_denso_hip_g15(
                    glimmer15_wmma_fq4_w4a16_bf16_lote<32u>, grade, dim3(256u), stream, ao_lado,
                    mat, X, Y, m_real, passo_x, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
            } else {
                lancar_kernel_denso_hip_g15(
                    glimmer15_wmma_fq4_w4a16_bf16_lote<64u>, grade, dim3(256u), stream, ao_lado,
                    mat, X, Y, m_real, passo_x, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
            }
        } else if (mat.formato == FormatoMatrizGlimmer15::BF16Denso &&
                   ((desl_n & 15u) == 0u) && ((n_fatia & 15u) == 0u) &&
                   ((desl_k & 127u) == 0u) && ((k_fatia & 127u) == 0u) &&
                   ((mat.colunas & 127u) == 0u) && ((passo_x & 7u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(mat.dados) & 15u) == 0u)) {
            const dim3 grade((n_fatia + 31u) / 32u, 1u);
            if (m_real <= 32u) {
                lancar_kernel_denso_hip_g15(
                    glimmer15_wmma_bf16_denso_lote<32u>, grade, dim3(256u), stream, ao_lado,
                    mat, X, Y, m_real, passo_x, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
            } else {
                lancar_kernel_denso_hip_g15(
                    glimmer15_wmma_bf16_denso_lote<64u>, grade, dim3(256u), stream, ao_lado,
                    mat, X, Y, m_real, passo_x, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
            }
        } else {
            const dim3 grade((n_fatia + 63u) / 64u, (m_real + 15u) / 16u);
            lancar_kernel_denso_hip_g15(glimmer15_wmma_denso_m16_bn64_bk128, grade, dim3(256u), stream, ao_lado,
                                        mat, X, Y, m_real, passo_x, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
        }
    } else if (m_real <= 192u) {
        const dim3 grade((n_fatia + 63u) / 64u, (m_real + 31u) / 32u);
        lancar_kernel_denso_hip_g15(glimmer15_wmma_denso_fatiado, grade, dim3(128u), stream, ao_lado,
                                    mat, X, Y, m_real, passo_x, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
    } else {
        const uint32_t faixas_m = (m_real + 127u) / 128u;
        const uint32_t wgps = topologia_wgp::wgps_dispositivo_atual();
        const auto turnos = [wgps](uint32_t grupos) { return (grupos + wgps - 1u) / wgps; };
        const uint32_t largos = faixas_m * ((n_fatia + 255u) / 256u);
        const uint32_t estreitos = faixas_m * ((n_fatia + 127u) / 128u);
        if (turnos(estreitos) * 23u < turnos(largos) * 40u) {
            const dim3 grade(faixas_m, (n_fatia + 127u) / 128u);
            lancar_kernel_denso_hip_g15(glimmer15_wmma_denso_prefill_k64<128u>, grade, dim3(128u), stream, ao_lado,
                                        mat, X, Y, m_real, passo_x, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
        } else {
            const dim3 grade(faixas_m, (n_fatia + 255u) / 256u);
            lancar_kernel_denso_hip_g15(glimmer15_wmma_denso_prefill_k64<256u>, grade, dim3(256u), stream, ao_lado,
                                        mat, X, Y, m_real, passo_x, passo_y, desl_n, n_fatia, desl_k, k_fatia, desl_y, acumular);
        }
    }
}

/**
 * Atalho para projeção linear integral `[0..mat.linhas, 0..mat.colunas]` sem fatiamento.
 *
 * @param mat matriz residente `[N, K]`
 * @param X `[M, K]` BF16 ativações de entrada
 * @param Y `[M, N]` BF16 saída
 * @param m_real linhas `M` ativas (`>= 1`)
 * @param stream stream HIP
 * @param acumular verdadeiro para somar `+=` em `Y`
 * @param ao_lado verdadeiro para despachar com `hipExtAnyOrderLaunch`
 * @param scratch_qat_int8 buffer temporário opcional para quantização dinâmica QAT `INT8a` em `M > 1` (`nullptr` se ausente)
 * @param scratch_qat_bytes capacidade em bytes de `scratch_qat_int8`
 * @return void
 * @throws std::runtime_error descritor inválido ou falha em `hipExtLaunchKernel`
 * @llmdoc Encaminha integralmente a `lancar_projecao_densa_fatiada_g15`.
 */
inline void lancar_projecao_densa_integral_g15(
    const MatrizDensaGlimmer15GPU& mat,
    const uint16_t* X,
    uint16_t* Y,
    uint32_t m_real,
    hipStream_t stream,
    bool acumular = false,
    bool ao_lado = false,
    void* scratch_qat_int8 = nullptr,
    size_t scratch_qat_bytes = 0u
) {
    lancar_projecao_densa_fatiada_g15(
        mat, X, Y, m_real, mat.colunas, mat.linhas, 0u, mat.linhas, 0u, mat.colunas, 0u,
        acumular, stream, ao_lado, scratch_qat_int8, scratch_qat_bytes);
}

/**
 * Kernel universal de gather de `embed_tokens` (`BF16`, `INT8PorCanal`, `Int8Fixo6bPatch`, `BitpackInt8`, `MXFP4` e
 * `FractionalQ4G256`) + injeção multimodal + `MuseGlimmerTextNormedEmbedding` (`eps = 1e-5`, sem escala).
 *
 * @param emb_bf16 tabela `embed_tokens` em BF16 `[202048, 6656]` (`nullptr` quando residente em `emb_mat`)
 * @param emb_mat descritor residente de `embed_tokens` (`[202048, 6656]`)
 * @param tokens_ids `[tokens]` IDs dos tokens (`[0, 202048)`)
 * @param saida `[tokens, 6656]` BF16 saída
 * @param tokens quantidade `M` de tokens
 * @param aplicar_embed_norm verdadeiro no tronco (`MuseGlimmerTextNormedEmbedding`), falso na entrada bruta do `DFlash2`
 * @param emb_visao `[L_vis, 6656]` BF16 embeddings visuais opcionais já normalizados por `perception_emb_norm`
 * @param visao_idx `[tokens]` índice `>= 0` em `emb_visao` para slots visuais, ou `-1` para texto
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(tokens)`, Block: `(256)` (`0 B/lane` spill). Em `FractionalQ4G256`, reconstrói bit a bit o BF16
 *   treinado `bf16((q + offset) * scale)` antes de acumular `s2` para `embed_norm` e envenena com `NaN` (`0x7FC0`)
 *   qualquer `token_id` fora de `[0, 202048)`.
 */
__global__ __launch_bounds__(256, 4)
inline void glimmer15_embedding_norm_mat_m16(
    const uint16_t* __restrict__ emb_bf16,
    MatrizDensaGlimmer15GPU emb_mat,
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
        const uint16_t* src_v = emb_visao + uint64_t(uint32_t(v_idx)) * H;
        for (uint32_t d = tid; d < H; d += 256u) {
            dst[d] = src_v[d];
        }
        return;
    }

    const int32_t tok = tokens_ids[t];
    if (tok < 0 || tok >= dimensoes_glimmer15::VOCABULARIO) {
        for (uint32_t d = tid; d < H; d += 256u) {
            dst[d] = uint16_t(0x7FC0u);
        }
        return;
    }

    float s2 = 0.0f;
    if (emb_bf16 != nullptr) {
        const uint16_t* src = emb_bf16 + uint64_t(uint32_t(tok)) * H;
        for (uint32_t d = tid; d < H; d += 256u) {
            const uint16_t b = src[d];
            dst[d] = b;
            const float x = bf16_para_f32_g15(b);
            s2 = fmaf(x, x, s2);
        }
    } else {
        p6b_g15::VisaoInt8Fixo6bPatch vis_6b;
        bitpack_int8_lossless::VisaoBitpackInt8 vis_bp;
        mxfp4_delta_e8m0::VisaoDeltaE8M0 vis_delta;
        abrir_visoes_matriz_g15(emb_mat, vis_6b, vis_bp, vis_delta);

        const bool eh_int8 = (emb_mat.formato == FormatoMatrizGlimmer15::INT8PorCanal ||
                              emb_mat.formato == FormatoMatrizGlimmer15::Int8Fixo6bPatch ||
                              emb_mat.formato == FormatoMatrizGlimmer15::BitpackInt8);
        const float esc_linha = eh_int8 ? emb_mat.escalas_f32[uint32_t(tok)] : 1.0f;
        const bool eh_fq4 = (emb_mat.formato == FormatoMatrizGlimmer15::FractionalQ4G256);

        for (uint32_t p16 = tid; p16 < (H / 16u); p16 += 256u) {
            float w16[16];
            decodificar_16_pesos_f32_g15(emb_mat, vis_6b, vis_bp, vis_delta, uint32_t(tok), p16 * 16u, esc_linha, w16);
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const uint16_t b = f32_para_bf16_g15(w16[k]);
                dst[p16 * 16u + uint32_t(k)] = b;
                const float x = eh_fq4 ? bf16_para_f32_g15(b) : w16[k];
                s2 = fmaf(x, x, s2);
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
 * Despacha o gather universal de `embed_tokens` (`BF16`, `INT8PorCanal`, `Int8Fixo6bPatch` e `FractionalQ4G256`) com
 * injeção multimodal opcional e `MuseGlimmerTextNormedEmbedding` (`eps = 1e-5`), sem dependência circular entre cabeçalhos.
 *
 * @param emb_bf16 ponteiro device BF16 `[202048, 6656]` (`nullptr` quando `embed_tokens` reside em `emb_mat`)
 * @param emb_mat descritor `MatrizDensaGlimmer15GPU` residente de `embed_tokens`
 * @param tokens_ids `[tokens]` IDs de entrada na GPU
 * @param saida `[tokens, 6656]` BF16 buffer de saída na GPU
 * @param tokens quantidade `M` de tokens
 * @param aplicar_embed_norm verdadeiro no tronco (`MuseGlimmerTextNormedEmbedding`), falso no `DFlash2`
 * @param stream stream HIP de execução
 * @param emb_visao `[L_vis, 6656]` BF16 embeddings visuais opcionais
 * @param visao_idx `[tokens]` mapa de slots visuais opcional
 * @return void
 * @throws std::runtime_error se nem `emb_bf16` nem `emb_mat.pronta()` estiverem disponíveis ou o lançamento HIP falhar
 * @llmdoc Mantém `glimmer15_embedding_norm_m16` em `auxiliares_g15.h` intacto para compatibilidade legada.
 */
inline void lancar_embedding_norm_mat_g15(
    const uint16_t* emb_bf16,
    const MatrizDensaGlimmer15GPU& emb_mat,
    const int32_t* tokens_ids,
    uint16_t* saida,
    uint32_t tokens,
    bool aplicar_embed_norm,
    hipStream_t stream,
    const uint16_t* emb_visao = nullptr,
    const int32_t* visao_idx = nullptr
) {
    if (tokens == 0u) return;
    if (emb_bf16 == nullptr && (
            !emb_mat.pronta() ||
            emb_mat.linhas != uint32_t(dimensoes_glimmer15::VOCABULARIO) ||
            emb_mat.colunas != uint32_t(dimensoes_glimmer15::OCULTO))) {
        throw std::runtime_error("lancar_embedding_norm_mat_g15: invalid or missing embed_tokens matrix descriptor");
    }
    glimmer15_embedding_norm_mat_m16<<<dim3(tokens), dim3(256u), 0u, stream>>>(
        emb_bf16, emb_mat, tokens_ids, saida, tokens, aplicar_embed_norm, emb_visao, visao_idx);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        throw std::runtime_error(
            std::string("Failed to launch glimmer15_embedding_norm_mat_m16: ") + hipGetErrorString(err));
    }
}

}  // namespace megakernel::glimmer15
