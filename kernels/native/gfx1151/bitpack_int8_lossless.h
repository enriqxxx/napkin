/**
 * Compressão 100% sem perda (lossless, δ = 0) `Bitpack-INT8` por sub-bloco de 32 pesos para matrizes INT8 em `gfx1151`.
 *
 * Responsabilidades:
 * - definir o formato binário contíguo `Bitpack-INT8` em super-blocos de 512 pesos (16 sub-blocos de 32 pesos, cada
 *   sub-bloco empacotado em `b ∈ {5, 6, 7, 8}` bits por peso = `b` palavras `uint32_t` sempre alinhadas a 4 B, com
 *   cabeçalho escalar único `uint64_t` de 8 B por super-bloco em `SMEM` / cache `K$`);
 * - fornecer os leitores `__device__` sem desvios divergentes (`100% branchless` em SIMT `wave32`), sem LDS e com
 *   0 B/lane de spill para os três padrões de acesso do decode (`pedir_fatia16_onda_bitpack` para projeções VALU por
 *   onda, `pedir_fatia16_linear_bitpack` para acesso linear múltiplo de 16 e `pedir_subbloco32_linear_bitpack` para
 *   ladrilhos WMMA 16×16×16 e refino da `lm_head`);
 * - fornecer sob `MK395_INCLUIR_COMPRESSOR_BITPACK_INT8` o compressor paralelo em 2 passadas na GPU e o verificador
 *   exaustivo de roundtrip bit a bit (`erros_roundtrip == 0`) executados na carga do residente.
 *
 * @package megakernel.native.gfx1151
 * @llmdoc Cada banco `Bitpack-INT8` começa com `CabecalhoBancoBitpackInt8` (32 B, mágica `0xFFFE4250u`), seguido por:
 *   1) `uint64_t cabecalhos[num_sb]` (8 B por super-bloco de 512 pesos: bits 0..31 = `desl_u32` em `dados_u32`;
 *      bits 32..63 = `codigos_2b`, 16 códigos de 2 bits `c_s = b_s - 5 ∈ {0..3}` para `s = 0..15`);
 *   2) `uint32_t dados_u32[palavras_alocadas]` (iniciando em deslocamento alinhado a 16 B, com `PALAVRAS_GUARDA_CAUDA`
 *      palavras zero ao final para permitir carga vetorial única `global_load_b128` em qualquer meio-subbloco válido).
 *   Dentro de cada sub-bloco de 32 pesos (`b` palavras `uint32_t`), cada metade `h ∈ {0, 1}` de 16 pesos é formada por
 *   4 grupos contíguos de `4 * b` bits (`k = 0..3`), extraídos por `v_alignbit_b32` + `v_bfe_i32` (`__builtin_amdgcn_sbfe`)
 *   em ciclo único e reconstruindo bit a bit os mesmos `int8_t` originais (`δ = 0`).
 */
#pragma once

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace bitpack_int8_lossless {

/** Assinatura mágica no início de todo banco comprimido `Bitpack-INT8` (`"BP\xFE\xFF"`). */
inline constexpr uint32_t MAGICA_BITPACK_INT8 = 0xFFFE4250u;

/** Quantidade de pesos INT8 por sub-bloco de largura uniforme `b ∈ {5, 6, 7, 8}` bits. */
inline constexpr uint32_t PESOS_POR_SUBBLOCO = 32u;

/** Quantidade de sub-blocos de 32 pesos por super-bloco (`16 × 2 bits = 32 bits` de códigos no cabeçalho). */
inline constexpr uint32_t SUBBLOCOS_POR_SUPERBLOCO = 16u;

/** Quantidade de pesos INT8 por super-bloco (`16 × 32 = 512` pesos = 1 fatia `wave32` de 16 pesos/lane). */
inline constexpr uint32_t PESOS_POR_SUPERBLOCO = PESOS_POR_SUBBLOCO * SUBBLOCOS_POR_SUPERBLOCO;

/** Palavras `uint32_t` extras zeradas no fim de `dados_u32` para cargas `b128` seguras no último sub-bloco. */
inline constexpr uint32_t PALAVRAS_GUARDA_CAUDA = 8u;

/** Cabeçalho fixo de 32 bytes no início de todo banco comprimido `Bitpack-INT8`. */
struct alignas(16) CabecalhoBancoBitpackInt8 {
    uint32_t magica;                ///< `MAGICA_BITPACK_INT8` (`0xFFFE4250u`)
    uint32_t linhas;                ///< linhas lógicas `N` da matriz INT8 original
    uint32_t colunas;               ///< colunas lógicas `K` da matriz INT8 original (múltiplo de 32)
    uint32_t num_superblocos;       ///< `(uint64_t(linhas) * colunas) / 512`
    uint32_t palavras_dados;        ///< total exato de palavras `uint32_t` úteis em `dados_u32`
    uint32_t palavras_alocadas;     ///< `palavras_dados + PALAVRAS_GUARDA_CAUDA`
    uint64_t bytes_brutos_logicos;  ///< `uint64_t(linhas) * uint64_t(colunas)`
};
static_assert(sizeof(CabecalhoBancoBitpackInt8) == 32u, "CabecalhoBancoBitpackInt8 must have 32 bytes");

/** Vetor de 4 `uint32_t` com alinhamento de 4 B (emite `global_load_b128` único em `gfx1151` para qualquer `off_u32`). */
typedef uint32_t u32x4_alinhado4 __attribute__((ext_vector_type(4), aligned(4)));

/** Vetor de 4 `int32_t` compatível bit a bit com `f3_gdn::v4i32` / `uint4` (16 pesos `int8_t` empacotados). */
typedef int32_t i32x4_bitpack __attribute__((ext_vector_type(4)));

#if defined(__HIP_DEVICE_COMPILE__)
using PtrConstU64Bitpack = const uint64_t __attribute__((address_space(4))) *;
using PtrConstU32Bitpack = const uint32_t __attribute__((address_space(4))) *;
#else
using PtrConstU64Bitpack = const uint64_t*;
using PtrConstU32Bitpack = const uint32_t*;
#endif

/** Visão leve de leitura na GPU: cabeçalhos em `VMEM`/`SMEM` e fluxo de palavras em `VMEM`. */
struct VisaoBitpackInt8 {
    const uint64_t* cabecalhos;  ///< `[num_superblocos]` descritores `(uint64_t(codigos_2b) << 32) | desl_u32`
    const uint32_t* dados_u32;   ///< `[palavras_alocadas]` fluxo `uint32_t` alinhado a 4 B
};

/** Pacote em voo (5 VGPRs) de uma meia-fatia de 16 pesos para pré-carga `fi + 1` antes das FMAs. */
struct PacoteFatia16Bitpack {
    u32x4_alinhado4 palavras;  ///< 4 dwords carregados a partir do início da metade `h`
    uint32_t meta;             ///< `b | (h << 8)`, onde `b ∈ {5..8}` e `h ∈ {0, 1}`
};

/** Pacote em voo de um sub-bloco inteiro de 32 pesos (duas metades de 16 pesos) para kernels WMMA e refino. */
struct PacoteSubbloco32Bitpack {
    u32x4_alinhado4 palavras0;  ///< 4 dwords da metade `h = 0` (`q[0..15]`)
    u32x4_alinhado4 palavras1;  ///< 4 dwords da metade `h = 1` (`q[16..31]`)
    uint32_t largura_b;         ///< `b ∈ {5, 6, 7, 8}`
};

/**
 * Deslocamento em bytes alinhado a 16 B onde começa `dados_u32` dentro do banco comprimido.
 *
 * @param num_sb número de super-blocos de 512 pesos
 * @return size_t deslocamento em bytes a partir da base do banco
 * @llmdoc `32 B` do cabeçalho global + `8 B * num_sb` arredondado a múltiplo de 16 B.
 */
__host__ __device__ __forceinline__ constexpr size_t deslocamento_dados_bitpack_int8(uint32_t num_sb) noexcept {
    return (size_t(sizeof(CabecalhoBancoBitpackInt8)) + size_t(num_sb) * sizeof(uint64_t) + 15u) & ~size_t(15u);
}

/**
 * Calcula o tamanho total exato em bytes de um banco `Bitpack-INT8`.
 *
 * @param num_sb quantidade de super-blocos de 512 pesos
 * @param palavras_alocadas `palavras_dados + PALAVRAS_GUARDA_CAUDA`
 * @return size_t tamanho total em bytes do banco comprimido
 */
__host__ __device__ __forceinline__ constexpr size_t calcular_bytes_banco_bitpack_int8(
    uint32_t num_sb, uint32_t palavras_alocadas) noexcept {
    return deslocamento_dados_bitpack_int8(num_sb) + size_t(palavras_alocadas) * sizeof(uint32_t);
}

/**
 * Abre uma `VisaoBitpackInt8` lendo `num_superblocos` do cabeçalho de 32 B em `SMEM` (`s_load_b32`).
 *
 * @param banco ponteiro alinhado a 16 B para o início do banco `Bitpack-INT8`
 * @return VisaoBitpackInt8 ponteiros de `cabecalhos` (`SMEM`) e `dados_u32` (`VMEM`)
 */
__host__ __device__ __forceinline__ VisaoBitpackInt8 abrir_visao_bitpack_int8(const uint8_t* banco) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t num_sb = __builtin_bit_cast(PtrConstU32Bitpack, banco)[3];
#else
    const uint32_t num_sb = reinterpret_cast<const CabecalhoBancoBitpackInt8*>(banco)->num_superblocos;
#endif
    return VisaoBitpackInt8{
        reinterpret_cast<const uint64_t*>(banco + sizeof(CabecalhoBancoBitpackInt8)),
        reinterpret_cast<const uint32_t*>(banco + deslocamento_dados_bitpack_int8(num_sb)),
    };
}

/**
 * Lê `palavras_dados` do cabeçalho global de 32 B do banco `Bitpack-INT8` via `SMEM` (`s_load_b32`).
 *
 * @param banco ponteiro alinhado a 16 B para o início do banco `Bitpack-INT8`
 * @return uint32_t total de palavras `uint32_t` úteis em `dados_u32`
 */
__host__ __device__ __forceinline__ uint32_t palavras_dados_bitpack_int8(const uint8_t* banco) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(PtrConstU32Bitpack, banco)[4];
#else
    return reinterpret_cast<const CabecalhoBancoBitpackInt8*>(banco)->palavras_dados;
#endif
}

/**
 * Conta bits 1 em uma palavra de 32 bits no HOST ou no dispositivo AMDGCN (`v_bcnt_u32_b32` / `s_bcnt1_i32_b32`).
 *
 * @param x máscara de 32 bits
 * @return uint32_t quantidade de bits ativos (`0..32`)
 */
__host__ __device__ __forceinline__ uint32_t popcount32_bitpack_int8(uint32_t x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return uint32_t(__popc(x));
#else
    return uint32_t(__builtin_popcount(x));
#endif
}

/**
 * Extrai 32 bits alinhados de um par de dwords `(lo, hi)` deslocado por `s & 31` bits (`v_alignbit_b32` no device).
 *
 * @param lo palavra de menor ordem (bits `0..31`)
 * @param hi palavra de maior ordem (bits `32..63`)
 * @param s deslocamento em bits (`s & 31` aplicado sem comportamento indefinido)
 * @return uint32_t `uint32_t(((uint64_t(hi) << 32) | uint64_t(lo)) >> (s & 31u))`
 */
__host__ __device__ __forceinline__ uint32_t alinhar_par_u32_bitpack(uint32_t lo, uint32_t hi, uint32_t s) noexcept {
    const uint32_t sh = s & 31u;
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_alignbit(hi, lo, sh);
#else
    return uint32_t(((uint64_t(hi) << 32) | uint64_t(lo)) >> sh);
#endif
}

/**
 * Extrai campo de bits com extensão de sinal (`v_bfe_i32` de 1 ciclo no device, compatível com HOST).
 *
 * @param palavra palavra de origem
 * @param desl bit inicial (`0..31`)
 * @param larg largura em bits (`1..31`, aqui `5..8`)
 * @return int32_t valor com sinal estendido (`-128..127`)
 */
__host__ __device__ __forceinline__ int32_t extrair_signed_bitpack(uint32_t palavra,
                                                                   uint32_t desl,
                                                                   uint32_t larg) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sbfe(palavra, desl, larg);
#else
    const uint32_t sh_esq = 32u - (desl + larg);
    const uint32_t sh_dir = 32u - larg;
    return int32_t(palavra << sh_esq) >> sh_dir;
#endif
}

/**
 * Carrega 16 B (`4 × uint32_t` alinhados a 4 B) de `dados_u32`, com opção não-temporal (`slc dlc` no `gfx1151`).
 *
 * @tparam NT `true` para `__builtin_nontemporal_load`, `false` para carga cacheável L0/GL1/L2
 * @param p ponteiro alinhado a 4 B dentro de `dados_u32`
 * @return u32x4_alinhado4 as 4 palavras carregadas em uma única instrução `global_load_b128`
 */
template <bool NT = true>
__host__ __device__ __forceinline__ u32x4_alinhado4 carregar_u32x4_bitpack(const uint32_t* p) noexcept {
    const auto* pv = reinterpret_cast<const u32x4_alinhado4*>(p);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (NT) return __builtin_nontemporal_load(pv);
    else return *pv;
#else
    return *pv;
#endif
}

/**
 * Calcula em O(1) (sem laços, sem LDS e sem desvios) o deslocamento `uint32_t` do sub-bloco `s ∈ {0..15}` e sua largura.
 *
 * @param cab descritor de 64 bits do super-bloco (`desl_u32` nos 32b baixos, `codigos_2b` nos 32b altos)
 * @param s índice do sub-bloco de 32 pesos dentro do super-bloco (`0..15`)
 * @param largura_b saída: largura `b ∈ {5, 6, 7, 8}`
 * @return uint32_t deslocamento inicial em palavras `uint32_t` dentro de `dados_u32`
 */
__host__ __device__ __forceinline__ uint32_t resolver_subbloco32_bitpack(uint64_t cab,
                                                                         uint32_t s,
                                                                         uint32_t& largura_b) noexcept {
    const uint32_t desl_u32 = uint32_t(cab);
    const uint32_t codigos = uint32_t(cab >> 32);
    const uint32_t shift_s = s << 1;
    const uint32_t c = (codigos >> shift_s) & 3u;
    largura_b = 5u + c;
    const uint32_t abaixo = codigos & ((1u << shift_s) - 1u);
    const uint32_t soma_c = popcount32_bitpack_int8(abaixo & 0x55555555u) +
                            (popcount32_bitpack_int8(abaixo & 0xAAAAAAAAu) << 1);
    return desl_u32 + 5u * s + soma_c;
}

/**
 * Emite a carga de 16 pesos (`lane = 0..31`) de um super-bloco de 512 pesos uniforme na `wave32`.
 *
 * @tparam NT `true` para carga não-temporal de pesos, `false` para carga cacheável
 * @param v visão aberta do banco `Bitpack-INT8`
 * @param sb_uniforme índice do super-bloco de 512 pesos (igual nas 32 lanes da wave)
 * @param lane índice da lane na wave (`0..31`)
 * @return PacoteFatia16Bitpack pacote em voo pronto para desempacotar após a espera de memória
 */
template <bool NT = true>
__device__ __forceinline__ PacoteFatia16Bitpack pedir_fatia16_onda_bitpack(const VisaoBitpackInt8& v,
                                                                           uint32_t sb_uniforme,
                                                                           uint32_t lane) noexcept {
    const uint32_t sb = __builtin_amdgcn_readfirstlane(sb_uniforme);
    const uint64_t cab = __builtin_bit_cast(PtrConstU64Bitpack, v.cabecalhos)[sb];
    const uint32_t s = lane >> 1;
    const uint32_t h = lane & 1u;
    uint32_t b = 8u;
    const uint32_t off_sb = resolver_subbloco32_bitpack(cab, s, b);
    const uint32_t off_h = off_sb + (h ? (b >> 1) : 0u);
    return PacoteFatia16Bitpack{carregar_u32x4_bitpack<NT>(v.dados_u32 + off_h), b | (h << 8)};
}

/**
 * Emite a carga de 16 pesos consecutivos em qualquer deslocamento linear múltiplo de 16 (`row * K + col16`).
 *
 * @tparam NT `true` para carga não-temporal, `false` para carga cacheável
 * @param v visão aberta do banco `Bitpack-INT8`
 * @param idx_linear_mult16 índice linear do primeiro dos 16 pesos (múltiplo exato de 16)
 * @return PacoteFatia16Bitpack pacote em voo dos 16 pesos
 */
template <bool NT = true>
__host__ __device__ __forceinline__ PacoteFatia16Bitpack pedir_fatia16_linear_bitpack(
    const VisaoBitpackInt8& v, uint64_t idx_linear_mult16) noexcept {
    const uint32_t sb = uint32_t(idx_linear_mult16 >> 9);
    const uint32_t s = uint32_t((idx_linear_mult16 >> 5) & 15ull);
    const uint32_t h = uint32_t((idx_linear_mult16 >> 4) & 1ull);
    const uint64_t cab = v.cabecalhos[sb];
    uint32_t b = 8u;
    const uint32_t off_sb = resolver_subbloco32_bitpack(cab, s, b);
    const uint32_t off_h = off_sb + (h ? (b >> 1) : 0u);
    return PacoteFatia16Bitpack{carregar_u32x4_bitpack<NT>(v.dados_u32 + off_h), b | (h << 8)};
}

/**
 * Emite as duas cargas de 16 B de um sub-bloco inteiro de 32 pesos (`row * K + col32`, múltiplo de 32).
 *
 * @tparam NT `true` para carga não-temporal, `false` para carga cacheável (padrão dos kernels WMMA)
 * @param v visão aberta do banco `Bitpack-INT8`
 * @param idx_linear_mult32 índice linear do primeiro dos 32 pesos (múltiplo exato de 32)
 * @return PacoteSubbloco32Bitpack pacote em voo das duas metades (`0..15` e `16..31`)
 */
template <bool NT = false>
__host__ __device__ __forceinline__ PacoteSubbloco32Bitpack pedir_subbloco32_linear_bitpack(
    const VisaoBitpackInt8& v, uint64_t idx_linear_mult32) noexcept {
    const uint32_t sb = uint32_t(idx_linear_mult32 >> 9);
    const uint32_t s = uint32_t((idx_linear_mult32 >> 5) & 15ull);
    const uint64_t cab = v.cabecalhos[sb];
    uint32_t b = 8u;
    const uint32_t off_sb = resolver_subbloco32_bitpack(cab, s, b);
    return PacoteSubbloco32Bitpack{
        carregar_u32x4_bitpack<NT>(v.dados_u32 + off_sb),
        carregar_u32x4_bitpack<NT>(v.dados_u32 + off_sb + (b >> 1)),
        b,
    };
}

/**
 * Separa sem desvios (`100% branchless`) um `PacoteFatia16Bitpack` em 4 chunks `u[0..3]`, cada um com 4 pesos de `b` bits.
 *
 * @param pct pacote carregado
 * @param u saída: 4 palavras contendo 4 pesos `b`-bit cada nos bits `[0 .. 4*b - 1]`
 * @param b saída: largura `b ∈ {5, 6, 7, 8}`
 * @return void
 */
__host__ __device__ __forceinline__ void extrair_chunks4_fatia16_bitpack(const PacoteFatia16Bitpack& pct,
                                                                         uint32_t (&u)[4],
                                                                         uint32_t& b) noexcept {
    b = pct.meta & 0xFFu;
    const uint32_t h = (pct.meta >> 8) & 1u;
    const uint32_t bit0 = (h & b) << 4;
    const uint32_t raw0 = alinhar_par_u32_bitpack(pct.palavras[0], pct.palavras[1], bit0);
    const uint32_t raw1 = alinhar_par_u32_bitpack(pct.palavras[1], pct.palavras[2], bit0);
    const uint32_t raw2 = alinhar_par_u32_bitpack(pct.palavras[2], pct.palavras[3], bit0);
    const uint32_t raw3 = pct.palavras[3] >> bit0;

    const bool eh8 = (b == 8u);
    const uint32_t w = b << 2;
    u[0] = raw0;
    u[1] = eh8 ? raw1 : alinhar_par_u32_bitpack(raw0, raw1, w);
    u[2] = eh8 ? raw2 : alinhar_par_u32_bitpack(raw1, raw2, 2u * w - 32u);
    u[3] = (b == 5u) ? alinhar_par_u32_bitpack(raw1, raw2, 28u)
                     : (eh8 ? raw3 : alinhar_par_u32_bitpack(raw2, raw3, 3u * w - 64u));
}

/**
 * Desempacota sem desvios 16 pesos `Bitpack-INT8` diretamente para `float wf[16]` (`δ = 0` exato em VALU FP32).
 *
 * @param pct pacote de 16 pesos carregado
 * @param wf saída FP32 exata dos 16 inteiros `int8_t` (`-128.0f .. 127.0f`)
 * @return void
 */
__host__ __device__ __forceinline__ void desempacotar_fatia16_f32_bitpack(const PacoteFatia16Bitpack& pct,
                                                                          float (&wf)[16]) noexcept {
    uint32_t u[4];
    uint32_t b = 8u;
    extrair_chunks4_fatia16_bitpack(pct, u, b);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            wf[4 * k + i] = float(extrair_signed_bitpack(u[k], uint32_t(i) * b, b));
        }
    }
}

/**
 * Empacota 4 inteiros `int32_t` (`-128..127`) nos 4 bytes de um `uint32_t` (`v_perm_b32` no device).
 *
 * @param q0 byte 0
 * @param q1 byte 1
 * @param q2 byte 2
 * @param q3 byte 3
 * @return uint32_t palavra com os 4 bytes `int8_t` exatos
 */
__host__ __device__ __forceinline__ uint32_t empacotar_4bytes_bitpack(int32_t q0,
                                                                      int32_t q1,
                                                                      int32_t q2,
                                                                      int32_t q3) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t p01 = __builtin_amdgcn_perm(uint32_t(q1), uint32_t(q0), 0x0C0C0400u);
    const uint32_t p012 = __builtin_amdgcn_perm(uint32_t(q2), p01, 0x0C040100u);
    return __builtin_amdgcn_perm(uint32_t(q3), p012, 0x04020100u);
#else
    return (uint32_t(q0) & 0xFFu) | ((uint32_t(q1) & 0xFFu) << 8) |
           ((uint32_t(q2) & 0xFFu) << 16) | ((uint32_t(q3) & 0xFFu) << 24);
#endif
}

/**
 * Desempacota sem desvios 16 pesos `Bitpack-INT8` para `i32x4_bitpack` (idêntico bit a bit a `v4i32` / `uint4` bruto).
 *
 * @param pct pacote de 16 pesos carregado
 * @return i32x4_bitpack 16 bytes `int8_t` reconstruídos sem perda (`δ = 0`)
 */
__host__ __device__ __forceinline__ i32x4_bitpack desempacotar_fatia16_v4i32_bitpack(
    const PacoteFatia16Bitpack& pct) noexcept {
    uint32_t u[4];
    uint32_t b = 8u;
    extrair_chunks4_fatia16_bitpack(pct, u, b);
    i32x4_bitpack out{};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int32_t q0 = extrair_signed_bitpack(u[k], 0u, b);
        const int32_t q1 = extrair_signed_bitpack(u[k], b, b);
        const int32_t q2 = extrair_signed_bitpack(u[k], 2u * b, b);
        const int32_t q3 = extrair_signed_bitpack(u[k], 3u * b, b);
        out[k] = int32_t(empacotar_4bytes_bitpack(q0, q1, q2, q3));
    }
    return out;
}

/**
 * Desempacota um `PacoteSubbloco32Bitpack` nas duas metades `i32x4_bitpack` (`m0` e `m1`) usadas pelos kernels WMMA e refino.
 *
 * @param pct pacote de 32 pesos carregado
 * @param m0 saída: primeiros 16 bytes `int8_t` (`q[0..15]`)
 * @param m1 saída: segundos 16 bytes `int8_t` (`q[16..31]`)
 * @return void
 */
__host__ __device__ __forceinline__ void desempacotar_subbloco32_v4i32_bitpack(const PacoteSubbloco32Bitpack& pct,
                                                                               i32x4_bitpack& m0,
                                                                               i32x4_bitpack& m1) noexcept {
    m0 = desempacotar_fatia16_v4i32_bitpack(PacoteFatia16Bitpack{pct.palavras0, pct.largura_b});
    m1 = desempacotar_fatia16_v4i32_bitpack(PacoteFatia16Bitpack{pct.palavras1, pct.largura_b | (1u << 8)});
}

/**
 * Lê um único peso escalar `(linha, coluna)` de um banco `Bitpack-INT8` (usado na 2ª fase esparsa da triagem V=1).
 *
 * @param v visão aberta do banco `Bitpack-INT8`
 * @param colunas largura lógica `K` da matriz
 * @param linha índice da linha (`0 .. linhas - 1`)
 * @param coluna índice da coluna (`0 .. colunas - 1`)
 * @return int8_t peso reconstruído exato (`δ = 0`)
 */
__host__ __device__ __forceinline__ int8_t ler_escalar_bitpack_int8(const VisaoBitpackInt8& v,
                                                                    uint32_t colunas,
                                                                    uint32_t linha,
                                                                    uint32_t coluna) noexcept {
    const uint64_t idx = uint64_t(linha) * uint64_t(colunas) + uint64_t(coluna);
    const PacoteFatia16Bitpack pct = pedir_fatia16_linear_bitpack<false>(v, idx & ~uint64_t(15u));
    uint32_t u[4];
    uint32_t b = 8u;
    extrair_chunks4_fatia16_bitpack(pct, u, b);
    const uint32_t pos = uint32_t(idx & 15ull);
    return int8_t(extrair_signed_bitpack(u[pos >> 2], (pos & 3u) * b, b));
}

#if defined(MK395_INCLUIR_COMPRESSOR_BITPACK_INT8)

/**
 * Escolhe o código `c ∈ {0, 1, 2, 3}` (`b = 5 + c ∈ {5, 6, 7, 8}`) necessário para representar 32 `int8_t` sem perda.
 *
 * @param q32 ponteiro para 32 pesos `int8_t` consecutivos da mesma linha
 * @return uint32_t código `0` (`5b`), `1` (`6b`), `2` (`7b`) ou `3` (`8b`)
 */
__host__ __device__ __forceinline__ uint32_t escolher_codigo_subbloco32_bitpack(const int8_t* q32) noexcept {
    int32_t vmin = 127;
    int32_t vmax = -128;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int32_t v = int32_t(q32[i]);
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }
    if (vmin >= -16 && vmax <= 15) return 0u;
    if (vmin >= -32 && vmax <= 31) return 1u;
    if (vmin >= -64 && vmax <= 63) return 2u;
    return 3u;
}

/**
 * Empacota 32 pesos `int8_t` em `b = 5 + c` palavras `uint32_t` no formato de 4 chunks por metade.
 *
 * @param q32 32 pesos `int8_t` consecutivos
 * @param b largura em bits (`5, 6, 7` ou `8`)
 * @param d saída: `d[0 .. b - 1]` preenchidos com os bits empacotados
 * @return void
 */
__host__ __device__ __forceinline__ void empacotar_subbloco32_bitpack(const int8_t* q32,
                                                                      uint32_t b,
                                                                      uint32_t (&d)[8]) noexcept {
#pragma unroll
    for (int i = 0; i < 8; ++i) d[i] = 0u;
    const uint32_t mascara = (1u << b) - 1u;
    for (uint32_t h = 0u; h < 2u; ++h) {
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t base = h * 16u + k * 4u;
            const uint32_t ck =
                ((uint32_t(uint8_t(q32[base + 0u])) & mascara)) |
                ((uint32_t(uint8_t(q32[base + 1u])) & mascara) << b) |
                ((uint32_t(uint8_t(q32[base + 2u])) & mascara) << (2u * b)) |
                ((uint32_t(uint8_t(q32[base + 3u])) & mascara) << (3u * b));
            const uint32_t bit_pos = h * (16u * b) + k * (4u * b);
            const uint32_t wi = bit_pos >> 5;
            const uint32_t sh = bit_pos & 31u;
            d[wi] |= (ck << sh);
            if (sh > 0u && sh + 4u * b > 32u) {
                d[wi + 1u] |= (ck >> (32u - sh));
            }
        }
    }
}

/**
 * 1ª passada GPU do compressor `Bitpack-INT8`: 16 lanes por super-bloco calculam `codigos_2b` e `palavras_sb`.
 *
 * @param w_bruto matriz INT8 residente `[linhas][passo_bruto]`
 * @param colunas colunas lógicas `K` (múltiplo de 32)
 * @param passo_bruto distância em bytes entre linhas em `w_bruto` (`>= colunas`)
 * @param num_sb total de super-blocos de 512 pesos
 * @param codigos_out saída `[num_sb]` com os 16 códigos de 2 bits empacotados
 * @param palavras_out saída `[num_sb]` com a soma de palavras `uint32_t` (`80..128` dwords) do super-bloco
 * @return void
 */
static __global__ void __launch_bounds__(256) analisar_superblocos_bitpack_int8_kernel(
    const int8_t* __restrict__ w_bruto,
    uint32_t colunas,
    uint32_t passo_bruto,
    uint32_t num_sb,
    uint32_t* __restrict__ codigos_out,
    uint32_t* __restrict__ palavras_out) {
    // 16 lanes por super-bloco -> 16 super-blocos por CTA de 256 threads (2 super-blocos por wave32).
    const uint32_t tid = uint32_t(threadIdx.x);
    const uint32_t sb = uint32_t(blockIdx.x) * 16u + (tid >> 4);
    const uint32_t s = tid & 15u;
    if (sb >= num_sb) return;

    const uint64_t idx0 = uint64_t(sb) * uint64_t(PESOS_POR_SUPERBLOCO) + uint64_t(s) * uint64_t(PESOS_POR_SUBBLOCO);
    const uint64_t linha = idx0 / uint64_t(colunas);
    const uint64_t col = idx0 - linha * uint64_t(colunas);
    const int8_t* q32 = w_bruto + linha * uint64_t(passo_bruto) + col;
    const uint32_t c = escolher_codigo_subbloco32_bitpack(q32);
    uint32_t codigos = c << (2u * s);
    uint32_t palavras = 5u + c;
#pragma unroll
    for (int d = 8; d >= 1; d >>= 1) {
        codigos |= uint32_t(__shfl_xor(int(codigos), d, 32));
        palavras += uint32_t(__shfl_xor(int(palavras), d, 32));
    }
    if (s == 0u) {
        codigos_out[sb] = codigos;
        palavras_out[sb] = palavras;
    }
}

/**
 * 2ª passada GPU do compressor `Bitpack-INT8`: grava cabeçalho global, `cabecalhos[num_sb]` e `dados_u32`.
 *
 * @param w_bruto matriz INT8 residente `[linhas][passo_bruto]`
 * @param linhas linhas lógicas `N`
 * @param colunas colunas lógicas `K`
 * @param passo_bruto passo em bytes entre linhas em `w_bruto`
 * @param num_sb total de super-blocos
 * @param palavras_dados total de palavras `uint32_t` úteis
 * @param codigos_in entrada `[num_sb]` da 1ª passada
 * @param desl_in entrada `[num_sb]` com os deslocamentos exclusivos em `dados_u32`
 * @param dst_banco buffer destino alinhado a 256 B (já zerado)
 * @return void
 */
static __global__ void __launch_bounds__(256) empacotar_superblocos_bitpack_int8_kernel(
    const int8_t* __restrict__ w_bruto,
    uint32_t linhas,
    uint32_t colunas,
    uint32_t passo_bruto,
    uint32_t num_sb,
    uint32_t palavras_dados,
    const uint32_t* __restrict__ codigos_in,
    const uint32_t* __restrict__ desl_in,
    uint8_t* __restrict__ dst_banco) {
    const uint32_t tid = uint32_t(threadIdx.x);
    const uint32_t sb = uint32_t(blockIdx.x) * 16u + (tid >> 4);
    const uint32_t s = tid & 15u;

    if (sb == 0u && s == 0u) {
        auto* hdr = reinterpret_cast<CabecalhoBancoBitpackInt8*>(dst_banco);
        hdr->magica = MAGICA_BITPACK_INT8;
        hdr->linhas = linhas;
        hdr->colunas = colunas;
        hdr->num_superblocos = num_sb;
        hdr->palavras_dados = palavras_dados;
        hdr->palavras_alocadas = palavras_dados + PALAVRAS_GUARDA_CAUDA;
        hdr->bytes_brutos_logicos = uint64_t(linhas) * uint64_t(colunas);
    }
    if (sb >= num_sb) return;

    auto* cabecalhos = reinterpret_cast<uint64_t*>(dst_banco + sizeof(CabecalhoBancoBitpackInt8));
    auto* dados_u32 = reinterpret_cast<uint32_t*>(dst_banco + deslocamento_dados_bitpack_int8(num_sb));

    const uint32_t codigos = codigos_in[sb];
    const uint32_t desl_sb = desl_in[sb];
    const uint64_t cab = uint64_t(desl_sb) | (uint64_t(codigos) << 32);
    if (s == 0u) cabecalhos[sb] = cab;

    uint32_t b = 8u;
    const uint32_t off_u32 = resolver_subbloco32_bitpack(cab, s, b);

    const uint64_t idx0 = uint64_t(sb) * uint64_t(PESOS_POR_SUPERBLOCO) + uint64_t(s) * uint64_t(PESOS_POR_SUBBLOCO);
    const uint64_t linha = idx0 / uint64_t(colunas);
    const uint64_t col = idx0 - linha * uint64_t(colunas);
    const int8_t* q32 = w_bruto + linha * uint64_t(passo_bruto) + col;

    uint32_t d[8];
    empacotar_subbloco32_bitpack(q32, b, d);
    for (uint32_t i = 0u; i < b; ++i) {
        dados_u32[off_u32 + i] = d[i];
    }
}

/**
 * Verificador exaustivo GPU de roundtrip `Bitpack-INT8 == INT8 bruto` em 100% dos `linhas * colunas` pesos (`δ = 0`).
 *
 * @param w_bruto matriz INT8 original `[linhas][passo_bruto]`
 * @param banco_comp banco comprimido `Bitpack-INT8`
 * @param linhas número de linhas lógicas da matriz
 * @param colunas colunas lógicas `K`
 * @param passo_bruto passo em bytes entre linhas em `w_bruto`
 * @param num_sb total de super-blocos de 512 pesos
 * @param erros_dev contador atômico de divergências encontradas
 * @return void
 * @llmdoc Cada `wave32` verifica simultaneamente os 512 pesos de um super-bloco pelos três leitores de produção:
 *   `pedir_fatia16_onda_bitpack` + `desempacotar_fatia16_f32_bitpack`,
 *   `pedir_fatia16_linear_bitpack` + `desempacotar_fatia16_v4i32_bitpack`, e
 *   `pedir_subbloco32_linear_bitpack` + `desempacotar_subbloco32_v4i32_bitpack`.
 */
static __global__ void __launch_bounds__(256) verificar_roundtrip_bitpack_int8_kernel(
    const int8_t* __restrict__ w_bruto,
    const uint8_t* __restrict__ banco_comp,
    uint32_t linhas,
    uint32_t colunas,
    uint32_t passo_bruto,
    uint32_t num_sb,
    uint32_t* __restrict__ erros_dev) {
    const uint32_t onda = uint32_t(threadIdx.x >> 5);
    const uint32_t lane = uint32_t(threadIdx.x & 31u);
    const uint32_t sb = uint32_t(blockIdx.x) * 8u + onda;
    if (sb >= num_sb) return;

    const VisaoBitpackInt8 vis = abrir_visao_bitpack_int8(banco_comp);
    const uint64_t idx16 = uint64_t(sb) * uint64_t(PESOS_POR_SUPERBLOCO) + uint64_t(lane) * 16ull;
    const uint64_t linha = idx16 / uint64_t(colunas);
    const uint64_t col = idx16 - linha * uint64_t(colunas);
    const int8_t* q_ref = w_bruto + linha * uint64_t(passo_bruto) + col;

    // 1) Leitor por onda VALU -> FP32
    float wf[16];
    desempacotar_fatia16_f32_bitpack(pedir_fatia16_onda_bitpack<true>(vis, sb, lane), wf);

    // 2) Leitor linear múltiplo de 16 -> v4i32
    const i32x4_bitpack v16 = desempacotar_fatia16_v4i32_bitpack(pedir_fatia16_linear_bitpack<false>(vis, idx16));
    const auto* b16 = reinterpret_cast<const int8_t*>(&v16);

    // 3) Leitor linear múltiplo de 32 com linhas divergentes entre lanes da mesma wave (padrão WMMA 16×16×16)
    const uint64_t linha_div = (linha + uint64_t(lane & 15u)) % uint64_t(linhas);
    const uint64_t col_div32 = col & ~uint64_t(31u);
    i32x4_bitpack m0{}, m1{};
    desempacotar_subbloco32_v4i32_bitpack(
        pedir_subbloco32_linear_bitpack<false>(vis, linha_div * uint64_t(colunas) + col_div32), m0, m1);
    const int8_t* q_div_ref = w_bruto + linha_div * uint64_t(passo_bruto) + col_div32;
    const auto* b32_0 = reinterpret_cast<const int8_t*>(&m0);
    const auto* b32_1 = reinterpret_cast<const int8_t*>(&m1);

    bool ok = true;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int8_t esp = q_ref[j];
        if (wf[j] != float(esp) || b16[j] != esp) ok = false;
        if (b32_0[j] != q_div_ref[j] || b32_1[j] != q_div_ref[j + 16]) ok = false;
    }
    // Verifica também 1 amostra por lane via leitor escalar
    if (ler_escalar_bitpack_int8(vis, colunas, uint32_t(linha), uint32_t(col + (lane & 15u))) != q_ref[lane & 15u]) {
        ok = false;
    }
    if (!ok) atomicAdd(erros_dev, 1u);
}

/** Resultado da compressão GPU e validação `δ = 0` de um banco INT8. */
struct BancoComprimidoBitpackInt8 {
    uint8_t* ptr_dev = nullptr;       ///< buffer device temporário alocado por `hipMalloc`
    uint32_t bytes_comp = 0u;         ///< tamanho exato em bytes do banco `Bitpack-INT8`
    size_t bytes_alinhados256 = 0u;   ///< tamanho alocado alinhado a 256 B
};

/**
 * Comprime na GPU uma matriz INT8 `[linhas][passo_bruto]` em `Bitpack-INT8` e verifica roundtrip exato (`δ = 0`).
 *
 * @param bruto_ptr ponteiro device do banco INT8 bruto carregado
 * @param linhas linhas lógicas `N`
 * @param colunas colunas lógicas `K` (exige múltiplo de 32 e `(N * K) % 512 == 0`)
 * @param passo_bruto passo em bytes entre linhas em `bruto_ptr` (`>= colunas`)
 * @param nome_banco nome diagnóstico do banco
 * @return BancoComprimidoBitpackInt8 buffer device validado com `erros_roundtrip == 0`
 * @throws std::runtime_error geometria inválida, falha HIP, estouro de 32 bits ou divergência de roundtrip
 */
inline BancoComprimidoBitpackInt8 comprimir_um_banco_bitpack_int8_hip(const int8_t* bruto_ptr,
                                                                      uint32_t linhas,
                                                                      uint32_t colunas,
                                                                      uint32_t passo_bruto,
                                                                      const std::string& nome_banco) {
    auto checar_hip = [&](hipError_t err, const char* etapa) {
        if (err != hipSuccess) {
            throw std::runtime_error("Bitpack-INT8 (" + nome_banco + " / " + etapa + "): " + hipGetErrorString(err));
        }
    };
    const uint64_t total_pesos = uint64_t(linhas) * uint64_t(colunas);
    if (!bruto_ptr || linhas == 0u || colunas == 0u || (colunas % 32u) != 0u ||
        passo_bruto < colunas || (total_pesos % PESOS_POR_SUPERBLOCO) != 0ull) {
        throw std::runtime_error("Bitpack-INT8: invalid matrix geometry in " + nome_banco);
    }
    const uint64_t num_sb64 = total_pesos / uint64_t(PESOS_POR_SUPERBLOCO);
    if (num_sb64 == 0ull || num_sb64 > UINT32_MAX) {
        throw std::runtime_error("Bitpack-INT8: superblock count out of range in " + nome_banco);
    }
    const uint32_t num_sb = uint32_t(num_sb64);

    uint32_t* cod_dev = nullptr;
    uint32_t* pal_dev = nullptr;
    uint32_t* desl_dev = nullptr;
    uint32_t* err_dev = nullptr;
    uint8_t* dst_dev = nullptr;
    auto limpar_temp = [&]() noexcept {
        if (err_dev) { (void)hipFree(err_dev); err_dev = nullptr; }
        if (desl_dev) { (void)hipFree(desl_dev); desl_dev = nullptr; }
        if (pal_dev) { (void)hipFree(pal_dev); pal_dev = nullptr; }
        if (cod_dev) { (void)hipFree(cod_dev); cod_dev = nullptr; }
    };

    try {
        checar_hip(hipMalloc(reinterpret_cast<void**>(&cod_dev), size_t(num_sb) * sizeof(uint32_t)), "alloc cod");
        checar_hip(hipMalloc(reinterpret_cast<void**>(&pal_dev), size_t(num_sb) * sizeof(uint32_t)), "alloc pal");
        checar_hip(hipMalloc(reinterpret_cast<void**>(&desl_dev), size_t(num_sb) * sizeof(uint32_t)), "alloc desl");
        checar_hip(hipMalloc(reinterpret_cast<void**>(&err_dev), sizeof(uint32_t)), "alloc err");
        checar_hip(hipMemsetAsync(err_dev, 0, sizeof(uint32_t), nullptr), "zero err");

        const uint32_t blocos_16 = (num_sb + 15u) / 16u;
        hipLaunchKernelGGL(analisar_superblocos_bitpack_int8_kernel, dim3(blocos_16), dim3(256u), 0, nullptr,
                           bruto_ptr, colunas, passo_bruto, num_sb, cod_dev, pal_dev);
        checar_hip(hipGetLastError(), "analisar");

        std::vector<uint32_t> pal_host(num_sb);
        checar_hip(hipMemcpy(pal_host.data(), pal_dev, size_t(num_sb) * sizeof(uint32_t), hipMemcpyDeviceToHost),
                   "D2H pal");
        std::vector<uint32_t> desl_host(num_sb);
        uint64_t acum = 0ull;
        for (uint32_t s = 0u; s < num_sb; ++s) {
            desl_host[s] = uint32_t(acum);
            acum += pal_host[s];
        }
        if (acum + uint64_t(PALAVRAS_GUARDA_CAUDA) > UINT32_MAX) {
            throw std::runtime_error("Bitpack-INT8: word stream exceeded 32-bit offset capacity in " + nome_banco);
        }
        const uint32_t palavras_dados = uint32_t(acum);
        const uint32_t palavras_alocadas = palavras_dados + PALAVRAS_GUARDA_CAUDA;
        const size_t bytes_c = calcular_bytes_banco_bitpack_int8(num_sb, palavras_alocadas);
        if (bytes_c > UINT32_MAX) {
            throw std::runtime_error("Bitpack-INT8: compressed bank exceeded 4 GiB in " + nome_banco);
        }
        const size_t bytes_alinhados = ((bytes_c + 255u) / 256u) * 256u;
        checar_hip(hipMalloc(reinterpret_cast<void**>(&dst_dev), bytes_alinhados), "alloc dst");
        checar_hip(hipMemsetAsync(dst_dev, 0, bytes_alinhados, nullptr), "zero dst");
        checar_hip(hipMemcpyAsync(desl_dev, desl_host.data(), size_t(num_sb) * sizeof(uint32_t),
                                  hipMemcpyHostToDevice, nullptr),
                   "H2D desl");

        hipLaunchKernelGGL(empacotar_superblocos_bitpack_int8_kernel, dim3(blocos_16), dim3(256u), 0, nullptr,
                           bruto_ptr, linhas, colunas, passo_bruto, num_sb, palavras_dados, cod_dev, desl_dev, dst_dev);
        checar_hip(hipGetLastError(), "empacotar");

        const uint32_t blocos_8 = (num_sb + 7u) / 8u;
        hipLaunchKernelGGL(verificar_roundtrip_bitpack_int8_kernel, dim3(blocos_8), dim3(256u), 0, nullptr,
                           bruto_ptr, dst_dev, linhas, colunas, passo_bruto, num_sb, err_dev);
        checar_hip(hipGetLastError(), "roundtrip");

        uint32_t erros = 0u;
        checar_hip(hipMemcpy(&erros, err_dev, sizeof(uint32_t), hipMemcpyDeviceToHost), "D2H err");
        if (erros != 0u) {
            throw std::runtime_error("Bitpack-INT8: roundtrip failure (" + std::to_string(erros) +
                                     " lane mismatches) in " + nome_banco);
        }
        limpar_temp();
        return BancoComprimidoBitpackInt8{dst_dev, uint32_t(bytes_c), bytes_alinhados};
    } catch (...) {
        limpar_temp();
        if (dst_dev) (void)hipFree(dst_dev);
        throw;
    }
}

#endif  // MK395_INCLUIR_COMPRESSOR_BITPACK_INT8

}  // namespace bitpack_int8_lossless
