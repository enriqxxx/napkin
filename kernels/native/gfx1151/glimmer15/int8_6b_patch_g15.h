/**
 * Leitor e cabeçalho binário isolado `Int8-6b-Patch` (`48 B / 64` pesos + patch esparso `1 B`, `0 ULP`) para o motor
 * Muse Glimmer 1.5 (`30B`), 100% compatível bit a bit com o formato de fio do residente (`0x80808080u`, `0x36425080u`).
 *
 * Responsabilidades:
 * - definir `CabecalhoBancoInt8Fixo6bPatch` com `64 B` exatos (`16` palavras `uint32_t`, deslocamento `off_base6b = 256`),
 *   isolado em `namespace megakernel::glimmer15::p6b_g15` para zero colisão de símbolos ou cabeçalhos com outros alvos;
 * - fornecer `VisaoInt8Fixo6bPatch`, `eh_banco_int8_6b_patch`, `alinhar_bytes_p6b` e `abrir_visao_int8_6b_patch` tanto
 *   em HOST quanto em DEVICE (`address_space(4)` escalar `SMEM` nas arquiteturas `gfx1150`, `gfx1151` e `gfx1152`).
 *
 * @package megakernel.native.gfx1151.glimmer15
 * @llmdoc Mantém compatibilidade binária 1:1 com bancos `Int8-6b-Patch` gerados pelo residente ou pelo carregador
 *   `carregador_pesos_glimmer15.h`, garantindo `0 B/lane` de spill e `0 ULP` de perda sobre `INT8` simétrico por canal.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace megakernel::glimmer15::p6b_g15 {

/** Primeira palavra mágica (`4` bytes `-128 = 0x80`, disjuntos de `INT8` simétrico `[-127, +127]`). */
inline constexpr uint32_t MAGICA_INT8_6B_PATCH_W0 = 0x80808080u;
/** Segunda palavra mágica (`"\x80PB6"` em little-endian). */
inline constexpr uint32_t MAGICA_INT8_6B_PATCH_W1 = 0x36425080u;
/** Bytes de guarda zerados ao final de `patch1b`. */
inline constexpr uint32_t BYTES_GUARDA_PATCH = 32u;

/** Cabeçalho fixo de `64` bytes no início de todo banco `Int8-6b-Patch`. */
struct alignas(64) CabecalhoBancoInt8Fixo6bPatch {
    uint32_t magica0;          ///< `MAGICA_INT8_6B_PATCH_W0` (`0x80808080u`)
    uint32_t magica1;          ///< `MAGICA_INT8_6B_PATCH_W1` (`0x36425080u`)
    uint32_t linhas;           ///< `N` linhas lógicas da matriz
    uint32_t colunas;          ///< `K` colunas lógicas da matriz (`K % 64 == 0`)
    uint32_t num_grupos64;     ///< `(uint64_t(linhas) * colunas) / 64`
    uint32_t num_sb512;        ///< `(num_grupos64 + 7) / 8`
    uint32_t total_outliers;   ///< total exato de outliers (`q < -32 || q > 31`)
    uint32_t off_base6b;       ///< deslocamento em bytes (`256`, alinhado a `256 B`) do plano base `uint3`
    uint32_t off_sb_ptr;       ///< deslocamento alinhado a `16 B` de `uint32_t sb_ptr[num_sb512 + 1]`
    uint32_t off_sb_marcos;    ///< deslocamento alinhado a `16 B` de `uint64_t sb_marcos[num_sb512]`
    uint32_t off_patch1b;      ///< deslocamento alinhado a `16 B` de `uint8_t patch1b[total_outliers + 32]`
    uint32_t reservado0;       ///< reservado (`0`)
    uint64_t bytes_totais;     ///< tamanho total útil do banco comprimido em bytes
    uint64_t bytes_logicos;    ///< `uint64_t(linhas) * uint64_t(colunas)`
};
static_assert(sizeof(CabecalhoBancoInt8Fixo6bPatch) == 64u, "CabecalhoBancoInt8Fixo6bPatch must have 64 bytes");

#if defined(__HIP_DEVICE_COMPILE__)
using PtrConstU32P6B = const uint32_t __attribute__((address_space(4))) *;
using PtrConstU64P6B = const uint64_t __attribute__((address_space(4))) *;
using PtrConstU8P6B = const uint8_t __attribute__((address_space(4))) *;
#else
using PtrConstU32P6B = const uint32_t*;
using PtrConstU64P6B = const uint64_t*;
using PtrConstU8P6B = const uint8_t*;
#endif

/** Visão leve de leitura de um banco `Int8-6b-Patch` no HOST ou na GPU. */
struct VisaoInt8Fixo6bPatch {
    const uint32_t* base6b_u32 = nullptr; ///< plano base fixo: `3 × uint32_t` (`12 B`) por pacote de `16` pesos
    PtrConstU32P6B sb_ptr = nullptr;      ///< `[num_sb512 + 1]` offset inicial em `patch1b`
    PtrConstU64P6B sb_marcos = nullptr;   ///< `[num_sb512]` `7 × 9 bits` com offsets cumulativos dos sub-blocos `1..7`
    PtrConstU8P6B patch1b = nullptr;      ///< `[total_outliers + 32]` bytes `(col6 << 2) | top2`
    uint32_t linhas = 0u;                 ///< `N`
    uint32_t colunas = 0u;                ///< `K`
};

/**
 * Testa se um ponteiro de pesos aponta para um banco comprimido `Int8-6b-Patch`.
 *
 * @param ptr ponteiro para o início do banco (alinhado a `>= 4 B`)
 * @return bool verdadeiro se as duas palavras mágicas casarem com `Int8-6b-Patch`
 */
__host__ __device__ __forceinline__ bool eh_banco_int8_6b_patch(const void* ptr) noexcept {
    if (!ptr) return false;
    const auto* u = static_cast<const uint32_t*>(ptr);
    return u[0] == MAGICA_INT8_6B_PATCH_W0 && u[1] == MAGICA_INT8_6B_PATCH_W1;
}

/**
 * Alinha um deslocamento em bytes para cima ao próximo múltiplo de `alinhamento` (potência de 2).
 *
 * @param v valor em bytes
 * @param alinhamento potência de 2
 * @return size_t valor alinhado
 */
__host__ __device__ __forceinline__ constexpr size_t alinhar_bytes_p6b(size_t v, size_t alinhamento) noexcept {
    return (v + (alinhamento - 1u)) & ~(alinhamento - 1u);
}

/**
 * Abre uma `VisaoInt8Fixo6bPatch` a partir do ponteiro base do banco comprimido.
 *
 * @param banco ponteiro alinhado a `64 B` para o início do banco `Int8-6b-Patch`
 * @return VisaoInt8Fixo6bPatch ponteiros para plano base, diretório e stream de patches
 */
__host__ __device__ __forceinline__ VisaoInt8Fixo6bPatch abrir_visao_int8_6b_patch(const void* banco) noexcept {
    const auto* base = static_cast<const uint8_t*>(banco);
#if defined(__HIP_DEVICE_COMPILE__)
    const auto* cab_u32 = __builtin_bit_cast(PtrConstU32P6B, base);
    const uint32_t lin = cab_u32[2];
    const uint32_t col = cab_u32[3];
    const uint32_t off_base = cab_u32[7];
    const uint32_t off_ptr = cab_u32[8];
    const uint32_t off_marcos = cab_u32[9];
    const uint32_t off_patch = cab_u32[10];
    return VisaoInt8Fixo6bPatch{
        reinterpret_cast<const uint32_t*>(base + off_base),
        __builtin_bit_cast(PtrConstU32P6B, base + off_ptr),
        __builtin_bit_cast(PtrConstU64P6B, base + off_marcos),
        __builtin_bit_cast(PtrConstU8P6B, base + off_patch),
        lin,
        col,
    };
#else
    const auto* cab = reinterpret_cast<const CabecalhoBancoInt8Fixo6bPatch*>(base);
    return VisaoInt8Fixo6bPatch{
        reinterpret_cast<const uint32_t*>(base + cab->off_base6b),
        reinterpret_cast<const uint32_t*>(base + cab->off_sb_ptr),
        reinterpret_cast<const uint64_t*>(base + cab->off_sb_marcos),
        base + cab->off_patch1b,
        cab->linhas,
        cab->colunas,
    };
#endif
}

}  // namespace megakernel::glimmer15::p6b_g15
