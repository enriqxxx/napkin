/**
 * Armazenamento `INT8` 100% sem perda (`δ = 0`, `0 ULP`) com plano base fixo `6-bit` coalescido (`48 B` por `64`
 * pesos, zero offset variável) + patch esparso de `1 B/outlier` em complemento de dois (`Int8-6b-Patch`).
 *
 * Responsabilidades:
 * - definir o formato binário contíguo `CabecalhoBancoInt8Fixo6bPatch` (`64 B`, mágicas `0x80808080u` + `0x36425080u`,
 *   matematicamente disjuntas de qualquer banco `I8` simétrico `[-127, +127]` produzido por `quantizar_int8_canal`);
 * - separar o plano base fixo `base6b` (`12 B = uint3` por `16` pesos = `48 B` por `64` pesos = `384 B` por fatia
 *   `wave32` de `512` pesos, carregado em endereço linear fixo sem pré-leitura de cabeçalho nem `popcount`) do fluxo
 *   esparso `patch1b` (`1 B` por outlier `q ∉ [-32, +31]`: `(col6 << 2) | ((uint8_t(q) >> 6) & 3u)`), indexado em
 *   `O(1)` por `sb_ptr` (`uint32_t` por `512` pesos) + `sb_marcos` (`uint64_t` com `7 × 9 bits` dos sub-blocos de
 *   `64` pesos);
 * - fornecer leitores `__host__ __device__` `0 ULP` (reconstrução exata dos `int8_t` em registradores sem LDS, sem
 *   indexação dinâmica de array local e com `0 B/lane` de Scratch spill) para kernels `VALU` (`16` pesos/lane com
 *   pré-carga `fi + 1`), `WMMA` (`32` pesos/lane por linha `n0 + l16`), `4` pesos/lane (`K = 640` no Flash-Next) e
 *   formatadores one-shot da NPU E3 (`8` pesos), além do micro-kernel `descompactar_int8_6b_patch_kernel` para arena
 *   temporária de prefill GPU (`M = 2048`) sem alterar `gemm_denso.h`;
 * - fornecer sob `MK395_INCLUIR_COMPRESSOR_INT8_6B_PATCH` o compressor paralelo em 2 passadas na GPU e o verificador
 *   exaustivo de roundtrip bit a bit (`erros_roundtrip == 0`).
 *
 * @package megakernel.native.gfx1151
 * @llmdoc Empacotamento `0` cross-word dos `16` valores `u6 = uint8_t(q) & 0x3Fu` nas 3 palavras `w0, w1, w2` (`12 B`):
 *   - `w0`: elementos `0..4` nos bits `0..29` + bits `[1:0]` do elemento `15` nos bits `30..31`;
 *   - `w1`: elementos `5..9` nos bits `0..29` + bits `[3:2]` do elemento `15` nos bits `30..31`;
 *   - `w2`: elementos `10..14` nos bits `0..29` + bits `[5:4]` do elemento `15` nos bits `30..31`.
 *   A extração usa `15` instruções `v_bfe_i32` diretas + montagem de `6` bits do elemento `15`. Para qualquer outlier
 *   `q ∉ [-32, +31]`, substituir os bits `[7:6]` do byte correspondente por `code2 = (uint8_t(q) >> 6) & 3u` reconstrói
 *   `uint8_t(q)` de forma exata para todos os `256` valores `int8_t` (`-128..+127`), sem transporte entre bytes.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace int8_6b_patch_lossless {

/** Primeira palavra mágica (`4` bytes `-128 = 0x80`, impossíveis na quantização simétrica `[-127, +127]`). */
inline constexpr uint32_t MAGICA_INT8_6B_PATCH_W0 = 0x80808080u;
/** Segunda palavra mágica (`"\x80PB6"` em little-endian). */
inline constexpr uint32_t MAGICA_INT8_6B_PATCH_W1 = 0x36425080u;

/** Pesos por pacote de `12 B` (`uint3`) no plano base `6-bit`. */
inline constexpr uint32_t PESOS_POR_PACOTE16 = 16u;
/** Pesos por grupo indexado em `sb_marcos` (`48 B` de plano base, `col6 ∈ [0..63]`). */
inline constexpr uint32_t PESOS_POR_GRUPO64 = 64u;
/** Grupos de `64` pesos por super-bloco de metadados (`8 × 64 = 512` pesos). */
inline constexpr uint32_t GRUPOS64_POR_SB512 = 8u;
/** Pesos por super-bloco de metadados (`512` pesos = `1` fatia `wave32` de `16` pesos/lane). */
inline constexpr uint32_t PESOS_POR_SB512 = PESOS_POR_GRUPO64 * GRUPOS64_POR_SB512;
/** Bytes de guarda zerados ao final de `patch1b`. */
inline constexpr uint32_t BYTES_GUARDA_PATCH = 32u;
/**
 * Razão inversa máxima de outliers (`|q| > 31`) para habilitar `Int8-6b-Patch` em produção (`1 / 64 = 1,5625%`,
 * no máximo `1` outlier médio por sub-bloco de `64` pesos). Acima dessa densidade (ex.: matrizes `amax / 127`
 * gaussianas com `~20–25%` de outliers), a varredura byte a byte em `patch1b` custa mais banda/ciclos de decode
 * que a economia líquida de VRAM e o banco permanece em `I8` bruto (`0` overhead).
 */
inline constexpr uint32_t DENOMINADOR_MAX_OUTLIERS_P6B = 64u;

/** Cabeçalho fixo de `64` bytes no início de todo banco `Int8-6b-Patch`. */
struct alignas(64) CabecalhoBancoInt8Fixo6bPatch {
    uint32_t magica0;          ///< `MAGICA_INT8_6B_PATCH_W0` (`0x80808080u`)
    uint32_t magica1;          ///< `MAGICA_INT8_6B_PATCH_W1` (`0x36425080u`)
    uint32_t linhas;           ///< `N` linhas lógicas da matriz
    uint32_t colunas;          ///< `K` colunas lógicas da matriz (múltiplo positivo de `64`)
    uint32_t num_grupos64;     ///< `(uint64_t(linhas) * colunas) / 64`
    uint32_t num_sb512;        ///< `(num_grupos64 + 7) / 8`
    uint32_t total_outliers;   ///< total exato de outliers (`q < -32 || q > 31`) no banco
    uint32_t off_base6b;       ///< deslocamento em bytes (`256`, alinhado a `256 B`) do plano base `uint3`
    uint32_t off_sb_ptr;       ///< deslocamento alinhado a `16 B` de `uint32_t sb_ptr[num_sb512 + 1]`
    uint32_t off_sb_marcos;    ///< deslocamento alinhado a `16 B` de `uint64_t sb_marcos[num_sb512]`
    uint32_t off_patch1b;      ///< deslocamento alinhado a `16 B` de `uint8_t patch1b[total_outliers + 32]`
    uint32_t reservado0;       ///< reservado (`0`)
    uint64_t bytes_totais;     ///< tamanho total útil do banco comprimido em bytes
    uint64_t bytes_logicos;    ///< `uint64_t(linhas) * uint64_t(colunas)`
};
static_assert(sizeof(CabecalhoBancoInt8Fixo6bPatch) == 64u, "CabecalhoBancoInt8Fixo6bPatch must have 64 bytes");

/** Vetor de `4 × int32_t` (`16` bytes `int8_t` empacotados, idêntico a `f3_gdn::v4i32`). */
typedef int32_t i32x4_p6b __attribute__((ext_vector_type(4)));

/** Pacote base de `12 B` (`16` pesos de `6` bits) carregado em voo antes das FMAs. */
struct PacoteBase16Int8P6B {
    uint32_t w0;
    uint32_t w1;
    uint32_t w2;
};

/** Par de pacotes base (`24 B` = `32` pesos de `6` bits) carregado em voo nos kernels WMMA. */
struct PacotePar32Int8P6B {
    PacoteBase16Int8P6B m0;
    PacoteBase16Int8P6B m1;
};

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
    const uint32_t* base6b_u32;   ///< plano base fixo: `3 × uint32_t` (`12 B`) por pacote de `16` pesos
    PtrConstU32P6B sb_ptr;        ///< `[num_sb512 + 1]` offset inicial em `patch1b`
    PtrConstU64P6B sb_marcos;     ///< `[num_sb512]` `7 × 9 bits` com offsets cumulativos dos sub-blocos `1..7`
    PtrConstU8P6B patch1b;        ///< `[total_outliers + 32]` bytes `(col6 << 2) | top2`
    uint32_t linhas;              ///< `N`
    uint32_t colunas;             ///< `K`
};

/**
 * Testa exclusivamente no device se um ponteiro de pesos aponta para um banco comprimido `Int8-6b-Patch`.
 *
 * @param ptr ponteiro device para o início do banco (alinhado a pelo menos `4 B`)
 * @return bool verdadeiro se as duas palavras mágicas casarem com `Int8-6b-Patch`
 * @llmdoc Nunca chamar diretamente na CPU sobre memória `hipMalloc`; no HOST usar
 *   `eh_ponteiro_device_int8_6b_patch_host` ou `inspecionar_ponteiro_device_int8_6b_patch_host`.
 */
__device__ __forceinline__ bool eh_banco_int8_6b_patch_device(const void* ptr) noexcept {
    if (!ptr) return false;
    const auto* u = static_cast<const uint32_t*>(ptr);
    return u[0] == MAGICA_INT8_6B_PATCH_W0 && u[1] == MAGICA_INT8_6B_PATCH_W1;
}

/** Entrada cacheada no HOST com o resultado da inspeção D2H do cabeçalho `Int8-6b-Patch` de um ponteiro device. */
struct EntradaCacheHostInt8P6B {
    bool comprimido = false;
    bool cabecalho_completo = false;
    CabecalhoBancoInt8Fixo6bPatch cabecalho{};
};

/**
 * Devolve o mutex e a tabela de cache HOST de cabeçalhos `Int8-6b-Patch` por endereço base device.
 *
 * @return std::pair<std::mutex&, std::unordered_map<uintptr_t, EntradaCacheHostInt8P6B>&> estado estático do processo
 */
inline std::pair<std::mutex&, std::unordered_map<uintptr_t, EntradaCacheHostInt8P6B>&>
estado_cache_host_int8_6b_patch() {
    static std::mutex mtx;
    static std::unordered_map<uintptr_t, EntradaCacheHostInt8P6B> cache;
    return {mtx, cache};
}

/**
 * Registra ou remove explicitamente um ponteiro device no cache HOST de bancos `Int8-6b-Patch`.
 *
 * @param ptr ponteiro base do banco em memória device
 * @param cab cabeçalho conhecido quando comprimido (`nullptr` remove o endereço do cache)
 * @return void
 */
inline void atualizar_cache_ponteiro_int8_6b_patch_host(
    const void* ptr, const CabecalhoBancoInt8Fixo6bPatch* cab = nullptr) {
    if (!ptr) return;
    auto [mtx, cache] = estado_cache_host_int8_6b_patch();
    std::lock_guard<std::mutex> trava(mtx);
    const uintptr_t chave = reinterpret_cast<uintptr_t>(ptr);
    if (!cab) {
        cache.erase(chave);
        return;
    }
    if (cache.size() >= 16384u) cache.clear();
    cache[chave] = EntradaCacheHostInt8P6B{true, true, *cab};
}

/**
 * Inspeciona no HOST, sem nunca desreferenciar `ptr` na CPU, se um ponteiro device aponta para um banco
 * `Int8-6b-Patch` (usando `hipMemcpy` D2H de `16 B` para sondagem rápida ou `64 B` para leitura do cabeçalho completo,
 * cacheando o resultado em RAM protegido por `std::mutex`).
 *
 * @param ptr ponteiro device para o início do banco
 * @param out_cab saída opcional: recebe o cabeçalho completo de `64 B` quando `ptr` é `Int8-6b-Patch`
 * @return bool verdadeiro se o banco device tiver as mágicas `MAGICA_INT8_6B_PATCH_W0` e `MAGICA_INT8_6B_PATCH_W1`
 * @throws std::runtime_error falha em `hipMemcpy` D2H ao inspecionar o ponteiro device
 */
inline bool inspecionar_ponteiro_device_int8_6b_patch_host(
    const void* ptr, CabecalhoBancoInt8Fixo6bPatch* out_cab = nullptr) {
    if (!ptr) return false;
    const uintptr_t chave = reinterpret_cast<uintptr_t>(ptr);
    if ((chave & 3u) != 0u) return false;
    auto [mtx, cache] = estado_cache_host_int8_6b_patch();
    {
        std::lock_guard<std::mutex> trava(mtx);
        const auto it = cache.find(chave);
        if (it != cache.end()) {
            if (!it->second.comprimido) return false;
            if (!out_cab) return true;
            if (it->second.cabecalho_completo) {
                *out_cab = it->second.cabecalho;
                return true;
            }
        }
    }

    EntradaCacheHostInt8P6B nova{};
    if (out_cab) {
        const hipError_t e64 = hipMemcpy(&nova.cabecalho, ptr, sizeof(CabecalhoBancoInt8Fixo6bPatch),
                                         hipMemcpyDeviceToHost);
        if (e64 != hipSuccess) {
            throw std::runtime_error(std::string("int8_6b_patch host header hipMemcpy(64B) failed: ") +
                                     hipGetErrorString(e64));
        }
        nova.comprimido = (nova.cabecalho.magica0 == MAGICA_INT8_6B_PATCH_W0 &&
                           nova.cabecalho.magica1 == MAGICA_INT8_6B_PATCH_W1);
        nova.cabecalho_completo = nova.comprimido;
        if (!nova.comprimido) nova.cabecalho = CabecalhoBancoInt8Fixo6bPatch{};
    } else {
        alignas(16) uint32_t sonda16[4]{};
        const hipError_t e16 = hipMemcpy(sonda16, ptr, sizeof(sonda16), hipMemcpyDeviceToHost);
        if (e16 != hipSuccess) {
            throw std::runtime_error(std::string("int8_6b_patch host header hipMemcpy(16B) failed: ") +
                                     hipGetErrorString(e16));
        }
        nova.comprimido = (sonda16[0] == MAGICA_INT8_6B_PATCH_W0 &&
                           sonda16[1] == MAGICA_INT8_6B_PATCH_W1);
        if (nova.comprimido) {
            const hipError_t e64 = hipMemcpy(&nova.cabecalho, ptr, sizeof(CabecalhoBancoInt8Fixo6bPatch),
                                             hipMemcpyDeviceToHost);
            if (e64 != hipSuccess) {
                throw std::runtime_error(std::string("int8_6b_patch host header hipMemcpy(64B) failed: ") +
                                         hipGetErrorString(e64));
            }
            nova.cabecalho_completo = true;
        }
    }

    {
        std::lock_guard<std::mutex> trava(mtx);
        if (cache.size() >= 16384u) cache.clear();
        cache[chave] = nova;
    }
    if (nova.comprimido && out_cab) *out_cab = nova.cabecalho;
    return nova.comprimido;
}

/**
 * Consulta host-safe (com cache em RAM via `hipMemcpy` D2H) se um ponteiro device aponta para banco `Int8-6b-Patch`.
 *
 * @param ptr ponteiro device do banco
 * @return bool verdadeiro se `ptr` for banco `Int8-6b-Patch`
 * @throws std::runtime_error falha em `hipMemcpy` D2H na primeira consulta do ponteiro
 */
inline bool eh_ponteiro_device_int8_6b_patch_host(const void* ptr) {
    return inspecionar_ponteiro_device_int8_6b_patch_host(ptr, nullptr);
}

/**
 * Testa se um ponteiro device de pesos aponta para um banco comprimido `Int8-6b-Patch` (despachando para leitura direta
 * em compilação `__device__` e para `eh_ponteiro_device_int8_6b_patch_host` via `hipMemcpy` cacheado no HOST).
 *
 * @param ptr ponteiro device para o início do banco (alinhado a pelo menos `4 B`)
 * @return bool verdadeiro se as duas palavras mágicas casarem com `Int8-6b-Patch`
 */
__host__ __device__ __forceinline__ bool eh_banco_int8_6b_patch(const void* ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    return eh_banco_int8_6b_patch_device(ptr);
#else
    return eh_ponteiro_device_int8_6b_patch_host(ptr);
#endif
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

/**
 * Extrai campo de bits com extensão de sinal (`v_bfe_i32` de 1 ciclo no device, compatível com HOST).
 *
 * @param palavra palavra de 32 bits
 * @param desl deslocamento inicial em bits (`0..26`)
 * @param larg largura em bits (`1..31`)
 * @return int32_t inteiro com sinal estendido
 */
__host__ __device__ __forceinline__ int32_t sbfe_p6b(uint32_t palavra, uint32_t desl, uint32_t larg) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sbfe(palavra, desl, larg);
#else
    const uint32_t sh_esq = 32u - (desl + larg);
    const uint32_t sh_dir = 32u - larg;
    return int32_t(palavra << sh_esq) >> sh_dir;
#endif
}

/**
 * Empacota 4 inteiros `int32_t` nos 4 bytes de um `uint32_t` (`v_perm_b32` no device).
 *
 * @param q0 byte 0
 * @param q1 byte 1
 * @param q2 byte 2
 * @param q3 byte 3
 * @return uint32_t palavra de 4 bytes empacotada
 */
__host__ __device__ __forceinline__ uint32_t empacotar4_bytes_p6b(int32_t q0,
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
 * Emite a carga coalescida de `12 B` (`global_load_b96`) do pacote `idx16` (`(linha * K + col16) >> 4`) do plano base.
 *
 * @tparam NT `true` para carga não-temporal, `false` para carga cacheável
 * @param v visão aberta do banco `Int8-6b-Patch`
 * @param idx16 índice linear do pacote de 16 pesos (`(uint64_t(linha) * K + col16) >> 4`)
 * @return PacoteBase16Int8P6B 3 palavras `uint32_t` carregadas em endereço fixo
 */
template <bool NT = true>
__host__ __device__ __forceinline__ PacoteBase16Int8P6B pedir_base16_int8_6b_patch(
    const VisaoInt8Fixo6bPatch& v, uint32_t idx16) noexcept {
    const uint32_t* p = v.base6b_u32 + size_t(idx16) * 3u;
#if defined(__HIP_DEVICE_COMPILE__)
    typedef uint32_t u32x3_alinhado4 __attribute__((ext_vector_type(3), aligned(4)));
    const auto* pv = reinterpret_cast<const u32x3_alinhado4*>(p);
    const u32x3_alinhado4 r = NT ? __builtin_nontemporal_load(pv) : *pv;
    return PacoteBase16Int8P6B{r[0], r[1], r[2]};
#else
    return PacoteBase16Int8P6B{p[0], p[1], p[2]};
#endif
}

/**
 * Emite a carga de `24 B` (`2` pacotes consecutivos de `16` pesos = `32` pesos) para kernels WMMA.
 *
 * @tparam NT `true` para carga não-temporal, `false` para carga cacheável
 * @param v visão aberta do banco `Int8-6b-Patch`
 * @param idx16_par índice linear par do primeiro pacote de 16 pesos (`(uint64_t(linha) * K + col32) >> 4`)
 * @return PacotePar32Int8P6B os dois pacotes `m0` (`[0..15]`) e `m1` (`[16..31]`)
 */
template <bool NT = false>
__host__ __device__ __forceinline__ PacotePar32Int8P6B pedir_par32_int8_6b_patch(
    const VisaoInt8Fixo6bPatch& v, uint32_t idx16_par) noexcept {
    return PacotePar32Int8P6B{
        pedir_base16_int8_6b_patch<NT>(v, idx16_par),
        pedir_base16_int8_6b_patch<NT>(v, idx16_par + 1u),
    };
}

/**
 * Desempacota `PacoteBase16Int8P6B` (`12 B`) nos `4 × uint32_t` (`16` bytes `int8_t` base `[-32, +31]`).
 *
 * @param pct pacote de 12 B carregado
 * @return i32x4_p6b 16 bytes `b6` com sinal estendido para 8 bits
 */
__host__ __device__ __forceinline__ i32x4_p6b desempacotar_base16_v4i32_p6b(const PacoteBase16Int8P6B& pct) noexcept {
    const int32_t q0 = sbfe_p6b(pct.w0, 0u, 6u);
    const int32_t q1 = sbfe_p6b(pct.w0, 6u, 6u);
    const int32_t q2 = sbfe_p6b(pct.w0, 12u, 6u);
    const int32_t q3 = sbfe_p6b(pct.w0, 18u, 6u);
    const int32_t q4 = sbfe_p6b(pct.w0, 24u, 6u);

    const int32_t q5 = sbfe_p6b(pct.w1, 0u, 6u);
    const int32_t q6 = sbfe_p6b(pct.w1, 6u, 6u);
    const int32_t q7 = sbfe_p6b(pct.w1, 12u, 6u);
    const int32_t q8 = sbfe_p6b(pct.w1, 18u, 6u);
    const int32_t q9 = sbfe_p6b(pct.w1, 24u, 6u);

    const int32_t q10 = sbfe_p6b(pct.w2, 0u, 6u);
    const int32_t q11 = sbfe_p6b(pct.w2, 6u, 6u);
    const int32_t q12 = sbfe_p6b(pct.w2, 12u, 6u);
    const int32_t q13 = sbfe_p6b(pct.w2, 18u, 6u);
    const int32_t q14 = sbfe_p6b(pct.w2, 24u, 6u);

    const uint32_t u15 = (pct.w0 >> 30) | ((pct.w1 >> 30) << 2) | ((pct.w2 >> 30) << 4);
    const int32_t q15 = sbfe_p6b(u15, 0u, 6u);

    i32x4_p6b out{};
    out[0] = int32_t(empacotar4_bytes_p6b(q0, q1, q2, q3));
    out[1] = int32_t(empacotar4_bytes_p6b(q4, q5, q6, q7));
    out[2] = int32_t(empacotar4_bytes_p6b(q8, q9, q10, q11));
    out[3] = int32_t(empacotar4_bytes_p6b(q12, q13, q14, q15));
    return out;
}

/**
 * Resolve em `O(1)` o intervalo `[ini, fim)` de outliers em `patch1b` do grupo `g64` de `64` pesos.
 *
 * @param v visão aberta do banco
 * @param g64 índice linear do grupo de `64` pesos (`(uint64_t(linha) * K + col64) >> 6`)
 * @param ini saída: índice inicial em `patch1b`
 * @param fim saída: índice final exclusivo em `patch1b`
 * @return void
 */
__host__ __device__ __forceinline__ void intervalo_patch_grupo64_p6b(const VisaoInt8Fixo6bPatch& v,
                                                                     uint32_t g64,
                                                                     uint32_t& ini,
                                                                     uint32_t& fim) noexcept {
    const uint32_t sb = g64 >> 3;
    const uint32_t sub = g64 & 7u;
    const uint32_t off0 = v.sb_ptr[sb];
    const uint32_t off1 = v.sb_ptr[sb + 1u];
    if (off0 == off1) {
        ini = off0;
        fim = off0;
        return;
    }
    const uint64_t marcos = v.sb_marcos[sb];
    const uint32_t rel_ini = (sub == 0u) ? 0u : uint32_t((marcos >> ((sub - 1u) * 9u)) & 0x1FFull);
    const uint32_t rel_fim = (sub == 7u) ? (off1 - off0) : uint32_t((marcos >> (sub * 9u)) & 0x1FFull);
    ini = off0 + rel_ini;
    fim = off0 + rel_fim;
}

/**
 * Aplica os bits `[7:6]` (`top2`) de um outlier na posição `pos16 ∈ [0..15]` de um vetor `i32x4_p6b` sem transporte
 * entre bytes e sem indexação dinâmica de array local (`0 B/lane` de Scratch spill).
 *
 * @param w vetor `4 × int32_t` (`16` bytes) modificado no lugar
 * @param pos16 índice do elemento dentro do pacote (`0..15`)
 * @param top2 os 2 bits superiores verdadeiros (`(uint8_t(q) >> 6) & 3u`)
 * @return void
 */
__host__ __device__ __forceinline__ void aplicar_top2_em_v4i32_p6b(i32x4_p6b& w,
                                                                   uint32_t pos16,
                                                                   uint32_t top2) noexcept {
    const uint32_t sh = ((pos16 & 3u) << 3) + 6u;
    const uint32_t limpo = ~(3u << sh);
    const uint32_t bits = (top2 & 3u) << sh;
    const uint32_t sel = pos16 >> 2;
    if (sel == 0u) w[0] = int32_t((uint32_t(w[0]) & limpo) | bits);
    else if (sel == 1u) w[1] = int32_t((uint32_t(w[1]) & limpo) | bits);
    else if (sel == 2u) w[2] = int32_t((uint32_t(w[2]) & limpo) | bits);
    else w[3] = int32_t((uint32_t(w[3]) & limpo) | bits);
}

/**
 * Reconstrói com `0 ULP` (`100%` bit-idêntico ao `v4i32` bruto) o pacote `idx16` de `16` pesos `int8_t`.
 *
 * @param v visão aberta do banco `Int8-6b-Patch`
 * @param pct pacote base de `12 B` previamente carregado por `pedir_base16_int8_6b_patch`
 * @param idx16 índice linear do pacote de `16` pesos (`(uint64_t(linha) * K + col16) >> 4`)
 * @return i32x4_p6b 16 pesos `int8_t` exatos
 */
__host__ __device__ __forceinline__ i32x4_p6b reconstruir_fatia16_v4i32_int8_6b_patch(
    const VisaoInt8Fixo6bPatch& v,
    const PacoteBase16Int8P6B& pct,
    uint32_t idx16) noexcept {
    i32x4_p6b w = desempacotar_base16_v4i32_p6b(pct);
    uint32_t ini = 0u, fim = 0u;
    intervalo_patch_grupo64_p6b(v, idx16 >> 2, ini, fim);
    if (ini == fim) return w;

    const uint32_t sub16 = idx16 & 3u;
    const uint32_t col_min = sub16 << 4;
    const uint32_t col_max = col_min + 16u;
    if (sub16 <= 1u) {
        for (uint32_t p = ini; p < fim; ++p) {
            const uint32_t b = v.patch1b[p];
            const uint32_t col6 = b >> 2;
            if (col6 >= col_max) break;
            if (col6 >= col_min) aplicar_top2_em_v4i32_p6b(w, col6 - col_min, b & 3u);
        }
    } else {
        for (int32_t p = int32_t(fim) - 1; p >= int32_t(ini); --p) {
            const uint32_t b = v.patch1b[uint32_t(p)];
            const uint32_t col6 = b >> 2;
            if (col6 < col_min) break;
            if (col6 < col_max) aplicar_top2_em_v4i32_p6b(w, col6 - col_min, b & 3u);
        }
    }
    return w;
}

/**
 * Reconstrói com `0 ULP` os `16` pesos `int8_t` do pacote `idx16` diretamente em `float wf[16]` para kernels `VALU`.
 *
 * @param v visão aberta do banco `Int8-6b-Patch`
 * @param pct pacote base de `12 B` carregado
 * @param idx16 índice linear do pacote de `16` pesos
 * @param wf saída: `16` floats exatos em `[-128.0f, +127.0f]`
 * @return void
 */
__host__ __device__ __forceinline__ void reconstruir_fatia16_f32_int8_6b_patch(
    const VisaoInt8Fixo6bPatch& v,
    const PacoteBase16Int8P6B& pct,
    uint32_t idx16,
    float (&wf)[16]) noexcept {
    const i32x4_p6b wv = reconstruir_fatia16_v4i32_int8_6b_patch(v, pct, idx16);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        wf[j] = float(int32_t(uint32_t(wv[j >> 2]) << (24 - 8 * (j & 3))) >> 24);
    }
}

/**
 * Reconstrói com `0 ULP` um par de `32` pesos (`m0` `[0..15]` e `m1` `[16..31]`) para kernels `WMMA` (`1` única
 * varredura bidirecional em `patch1b` sobre a metade correspondente do grupo de `64` pesos).
 *
 * @param v visão aberta do banco `Int8-6b-Patch`
 * @param pct par de pacotes base (`24 B`) carregado por `pedir_par32_int8_6b_patch`
 * @param idx16_par índice linear par do primeiro pacote (`(uint64_t(linha) * K + col32) >> 4`)
 * @param m0 saída: primeiros `16` bytes `int8_t` exatos
 * @param m1 saída: segundos `16` bytes `int8_t` exatos
 * @return void
 */
__host__ __device__ __forceinline__ void reconstruir_par32_v4i32_int8_6b_patch(
    const VisaoInt8Fixo6bPatch& v,
    const PacotePar32Int8P6B& pct,
    uint32_t idx16_par,
    i32x4_p6b& m0,
    i32x4_p6b& m1) noexcept {
    m0 = desempacotar_base16_v4i32_p6b(pct.m0);
    m1 = desempacotar_base16_v4i32_p6b(pct.m1);
    uint32_t ini = 0u, fim = 0u;
    intervalo_patch_grupo64_p6b(v, idx16_par >> 2, ini, fim);
    if (ini == fim) return;

    const bool metade_alta = ((idx16_par & 2u) != 0u);
    if (!metade_alta) {
        for (uint32_t p = ini; p < fim; ++p) {
            const uint32_t b = v.patch1b[p];
            const uint32_t col6 = b >> 2;
            if (col6 >= 32u) break;
            if (col6 < 16u) aplicar_top2_em_v4i32_p6b(m0, col6, b & 3u);
            else aplicar_top2_em_v4i32_p6b(m1, col6 - 16u, b & 3u);
        }
    } else {
        for (int32_t p = int32_t(fim) - 1; p >= int32_t(ini); --p) {
            const uint32_t b = v.patch1b[uint32_t(p)];
            const uint32_t col6 = b >> 2;
            if (col6 < 32u) break;
            const uint32_t loc = col6 - 32u;
            if (loc < 16u) aplicar_top2_em_v4i32_p6b(m0, loc, b & 3u);
            else aplicar_top2_em_v4i32_p6b(m1, loc - 16u, b & 3u);
        }
    }
}

/**
 * Reconstrói `4` pesos `int8_t` consecutivos (`int32_t` empacotado) em deslocamento múltiplo de `4` (`idx4 = (linha*K + col4) >> 2`),
 * usado por `moe_shared_w8a16_slot_m16` (`K = 512` ou `K = 640`) e por formatadores de `8` pesos da NPU E3.
 *
 * @param v visão aberta do banco `Int8-6b-Patch`
 * @param idx4 índice linear do quarteto de `4` pesos
 * @return int32_t `4` bytes `int8_t` exatos empacotados em little-endian
 */
__host__ __device__ __forceinline__ int32_t ler_quatro_int8_6b_patch(
    const VisaoInt8Fixo6bPatch& v, uint32_t idx4) noexcept {
    const uint32_t idx16 = idx4 >> 2;
    const PacoteBase16Int8P6B pct = pedir_base16_int8_6b_patch<false>(v, idx16);
    const i32x4_p6b w = reconstruir_fatia16_v4i32_int8_6b_patch(v, pct, idx16);
    const uint32_t sub4 = idx4 & 3u;
    if (sub4 == 0u) return w[0];
    if (sub4 == 1u) return w[1];
    if (sub4 == 2u) return w[2];
    return w[3];
}

/**
 * Lê `8` pesos `int8_t` consecutivos (`col8` múltiplo de `8`) de um banco bruto `I8` ou comprimido `Int8-6b-Patch`
 * (usado pelos formatadores one-shot `preparar_B_*_E3` na montagem da sessão NPU E3).
 *
 * @param banco_ou_bruto ponteiro para o banco (`CabecalhoBancoInt8Fixo6bPatch` ou `int8_t` bruto)
 * @param eh_p6b `true` quando `eh_banco_int8_6b_patch(banco_ou_bruto)`
 * @param visao visão pré-aberta (válida quando `eh_p6b == true`)
 * @param passo_bruto passo em bytes entre linhas quando `eh_p6b == false`
 * @param linha índice da linha (`0 .. N - 1`)
 * @param col8 coluna inicial (múltipla de `8`)
 * @param out8 saída: `8` pesos `int8_t` exatos
 * @return void
 */
__host__ __device__ __forceinline__ void ler_oito_hibrido_int8_6b_patch(
    const int8_t* banco_ou_bruto,
    bool eh_p6b,
    const VisaoInt8Fixo6bPatch& visao,
    size_t passo_bruto,
    size_t linha,
    size_t col8,
    int8_t (&out8)[8]) noexcept {
    if (!eh_p6b) {
        const int8_t* src = banco_ou_bruto + linha * passo_bruto + col8;
#pragma unroll
        for (int i = 0; i < 8; ++i) out8[i] = src[i];
        return;
    }
    const uint32_t idx4 = uint32_t((uint64_t(linha) * uint64_t(visao.colunas) + uint64_t(col8)) >> 2);
    const uint32_t w_lo = uint32_t(ler_quatro_int8_6b_patch(visao, idx4));
    const uint32_t w_hi = uint32_t(ler_quatro_int8_6b_patch(visao, idx4 + 1u));
    out8[0] = int8_t(w_lo & 0xFFu);
    out8[1] = int8_t((w_lo >> 8) & 0xFFu);
    out8[2] = int8_t((w_lo >> 16) & 0xFFu);
    out8[3] = int8_t((w_lo >> 24) & 0xFFu);
    out8[4] = int8_t(w_hi & 0xFFu);
    out8[5] = int8_t((w_hi >> 8) & 0xFFu);
    out8[6] = int8_t((w_hi >> 16) & 0xFFu);
    out8[7] = int8_t((w_hi >> 24) & 0xFFu);
}

/**
 * Micro-kernel que reconstrói uma matriz `Int8-6b-Patch` com `passo_destino` em um buffer temporário da `ArenaPrefill`
 * (mantendo `gemm_denso.h` e `gemm_hc_baixo.h` com `0` VGPR extra e `100%` da ocupação no prefill GPU `M = 2048`).
 *
 * @param banco ponteiro para o banco `Int8-6b-Patch`
 * @param destino_i8 buffer temporário na `ArenaPrefill` (`linhas * passo_destino` bytes)
 * @param passo_destino passo em bytes por linha esperado pelo kernel consumidor (`passo_linha_int8(K)` ou `K`)
 * @return void
 */
static __global__ void __launch_bounds__(256) descompactar_int8_6b_patch_kernel(const uint8_t* __restrict__ banco,
                                                                         int8_t* __restrict__ destino_i8,
                                                                         uint32_t passo_destino) {
    const VisaoInt8Fixo6bPatch v = abrir_visao_int8_6b_patch(banco);
    const uint32_t pacotes_por_linha = v.colunas >> 4;
    const uint32_t total_pacotes = v.linhas * pacotes_por_linha;
    const uint32_t passo_grade = gridDim.x * blockDim.x;
    for (uint32_t idx16 = blockIdx.x * blockDim.x + threadIdx.x; idx16 < total_pacotes; idx16 += passo_grade) {
        const PacoteBase16Int8P6B pct = pedir_base16_int8_6b_patch<false>(v, idx16);
        const i32x4_p6b w = reconstruir_fatia16_v4i32_int8_6b_patch(v, pct, idx16);
        const uint32_t lin = idx16 / pacotes_por_linha;
        const uint32_t col16 = (idx16 - lin * pacotes_por_linha) << 4;
        auto* dst = reinterpret_cast<i32x4_p6b*>(destino_i8 + size_t(lin) * size_t(passo_destino) + size_t(col16));
        *dst = w;
    }
}

/**
 * Despacha `descompactar_int8_6b_patch_kernel` se `peso` for `Int8-6b-Patch`, devolvendo `destino_temp` pronto para
 * leitura `I8`; se `peso` já for `I8` bruto, devolve `peso` sem lançar kernel.
 *
 * @param peso ponteiro residente do peso (`I8` bruto ou `Int8-6b-Patch`)
 * @param destino_temp scratch na `ArenaPrefill` com capacidade `>= linhas * passo_destino`
 * @param bytes_destino_temp capacidade em bytes de `destino_temp`
 * @param linhas `N` esperado
 * @param colunas `K` esperado
 * @param passo_destino passo em bytes por linha (`passo_linha_int8(K)` ou `K`)
 * @param fluxo stream HIP
 * @return const int8_t* ponteiro `I8` pronto para consumo imediato no mesmo `fluxo`
 */
inline const int8_t* materializar_int8_6b_patch_se_comprimido(const int8_t* peso,
                                                              int8_t* destino_temp,
                                                              size_t bytes_destino_temp,
                                                              uint32_t linhas,
                                                              uint32_t colunas,
                                                              uint32_t passo_destino,
                                                              hipStream_t fluxo) {
    if (!eh_ponteiro_device_int8_6b_patch_host(peso)) return peso;
    const size_t necessarios = size_t(linhas) * size_t(passo_destino);
    if (!destino_temp || bytes_destino_temp < necessarios) {
        throw std::runtime_error("int8_6b_patch prefill materialize: insufficient scratch buffer (" +
                                 std::to_string(bytes_destino_temp) + " < " + std::to_string(necessarios) + ")");
    }
    const uint32_t total_pacotes = linhas * (colunas >> 4);
    uint32_t blocos = (total_pacotes + 255u) / 256u;
    if (blocos > 320u) blocos = 320u;
    if (blocos == 0u) blocos = 1u;
    hipLaunchKernelGGL(descompactar_int8_6b_patch_kernel, dim3(blocos), dim3(256), 0, fluxo,
                       reinterpret_cast<const uint8_t*>(peso), destino_temp, passo_destino);
    return destino_temp;
}

#if defined(MK395_INCLUIR_COMPRESSOR_INT8_6B_PATCH)

/**
 * Empacota `16` pesos `int8_t` consecutivos em `PacoteBase16Int8P6B` (`12 B`, layout `0` cross-word).
 *
 * @param q16 ponteiro para `16` pesos `int8_t`
 * @return PacoteBase16Int8P6B as 3 palavras `uint32_t` do plano base
 */
__host__ __device__ __forceinline__ PacoteBase16Int8P6B empacotar_base16_p6b(const int8_t* q16) noexcept {
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
#pragma unroll
    for (uint32_t j = 0u; j < 5u; ++j) {
        w0 |= (uint32_t(uint8_t(q16[j])) & 0x3Fu) << (6u * j);
        w1 |= (uint32_t(uint8_t(q16[5u + j])) & 0x3Fu) << (6u * j);
        w2 |= (uint32_t(uint8_t(q16[10u + j])) & 0x3Fu) << (6u * j);
    }
    const uint32_t u15 = uint32_t(uint8_t(q16[15])) & 0x3Fu;
    w0 |= (u15 & 3u) << 30;
    w1 |= ((u15 >> 2) & 3u) << 30;
    w2 |= ((u15 >> 4) & 3u) << 30;
    return PacoteBase16Int8P6B{w0, w1, w2};
}

/**
 * 1ª passada GPU: conta outliers por super-bloco `sb` (`512` pesos) e preenche `sb_marcos[sb]` (`7 × 9 bits`).
 */
static __global__ void __launch_bounds__(256) contar_outliers_sb512_p6b_kernel(const int8_t* __restrict__ bruto,
                                                                        uint32_t linhas,
                                                                        uint32_t colunas,
                                                                        uint32_t passo_bruto,
                                                                        uint32_t num_grupos64,
                                                                        uint32_t num_sb512,
                                                                        uint32_t* __restrict__ contagens_sb,
                                                                        uint64_t* __restrict__ marcos_sb) {
    const uint32_t grupos_por_linha = colunas >> 6;
    for (uint32_t sb = blockIdx.x * blockDim.x + threadIdx.x; sb < num_sb512; sb += gridDim.x * blockDim.x) {
        uint32_t acum = 0u;
        uint64_t marcos = 0ull;
        for (uint32_t sub = 0u; sub < 8u; ++sub) {
            const uint32_t g64 = (sb << 3) + sub;
            uint32_t c_sub = 0u;
            if (g64 < num_grupos64) {
                const uint32_t lin = g64 / grupos_por_linha;
                const uint32_t col0 = (g64 - lin * grupos_por_linha) << 6;
                const int8_t* p = bruto + size_t(lin) * size_t(passo_bruto) + size_t(col0);
                for (uint32_t k = 0u; k < 64u; ++k) {
                    const int32_t q = int32_t(p[k]);
                    if (q < -32 || q > 31) ++c_sub;
                }
            }
            acum += c_sub;
            if (sub < 7u) {
                marcos |= (uint64_t(acum & 0x1FFu) << (sub * 9u));
            }
        }
        contagens_sb[sb] = acum;
        marcos_sb[sb] = marcos;
    }
}

/**
 * 2ª passada GPU: grava o plano base fixo `base6b` (`12 B` por `16` pesos) e os bytes `patch1b` ordenados por `col6`.
 */
static __global__ void __launch_bounds__(256) gravar_base_e_patch_p6b_kernel(const int8_t* __restrict__ bruto,
                                                                      uint32_t linhas,
                                                                      uint32_t colunas,
                                                                      uint32_t passo_bruto,
                                                                      uint32_t num_grupos64,
                                                                      uint32_t* __restrict__ base6b_u32,
                                                                      const uint32_t* __restrict__ sb_ptr,
                                                                      const uint64_t* __restrict__ sb_marcos,
                                                                      uint8_t* __restrict__ patch1b) {
    const uint32_t grupos_por_linha = colunas >> 6;
    for (uint32_t g64 = blockIdx.x * blockDim.x + threadIdx.x; g64 < num_grupos64; g64 += gridDim.x * blockDim.x) {
        const uint32_t lin = g64 / grupos_por_linha;
        const uint32_t col0 = (g64 - lin * grupos_por_linha) << 6;
        const int8_t* src = bruto + size_t(lin) * size_t(passo_bruto) + size_t(col0);

        for (uint32_t s16 = 0u; s16 < 4u; ++s16) {
            const PacoteBase16Int8P6B pct = empacotar_base16_p6b(src + s16 * 16u);
            uint32_t* dst_b = base6b_u32 + size_t((g64 << 2) + s16) * 3u;
            dst_b[0] = pct.w0;
            dst_b[1] = pct.w1;
            dst_b[2] = pct.w2;
        }

        const uint32_t sb = g64 >> 3;
        const uint32_t sub = g64 & 7u;
        const uint32_t off0 = sb_ptr[sb];
        const uint64_t marcos = sb_marcos[sb];
        const uint32_t rel_ini = (sub == 0u) ? 0u : uint32_t((marcos >> ((sub - 1u) * 9u)) & 0x1FFull);
        uint32_t cursor = off0 + rel_ini;
        for (uint32_t k = 0u; k < 64u; ++k) {
            const int8_t q = src[k];
            if (int32_t(q) < -32 || int32_t(q) > 31) {
                patch1b[cursor++] = uint8_t((k << 2) | ((uint32_t(uint8_t(q)) >> 6) & 3u));
            }
        }
    }
}

/**
 * Verificador exaustivo na GPU: testa `100%` dos pesos pelos dois leitores (`reconstruir_fatia16_v4i32` e
 * `reconstruir_par32_v4i32`) contra o banco bruto original (`0` divergências exigidas).
 */
static __global__ void __launch_bounds__(256) verificar_roundtrip_p6b_kernel(const int8_t* __restrict__ bruto,
                                                                      const uint8_t* __restrict__ banco_comp,
                                                                      uint32_t linhas,
                                                                      uint32_t colunas,
                                                                      uint32_t passo_bruto,
                                                                      uint32_t* __restrict__ erros) {
    const VisaoInt8Fixo6bPatch v = abrir_visao_int8_6b_patch(banco_comp);
    const uint32_t pares32_por_linha = colunas >> 5;
    const uint32_t total_pares32 = linhas * pares32_por_linha;
    for (uint32_t p32 = blockIdx.x * blockDim.x + threadIdx.x; p32 < total_pares32; p32 += gridDim.x * blockDim.x) {
        const uint32_t lin = p32 / pares32_por_linha;
        const uint32_t col32 = (p32 - lin * pares32_por_linha) << 5;
        const auto* ref = reinterpret_cast<const i32x4_p6b*>(bruto + size_t(lin) * size_t(passo_bruto) + size_t(col32));
        const i32x4_p6b r0 = ref[0];
        const i32x4_p6b r1 = ref[1];

        const uint32_t idx16_0 = p32 << 1;
        const i32x4_p6b v0 = reconstruir_fatia16_v4i32_int8_6b_patch(
            v, pedir_base16_int8_6b_patch<false>(v, idx16_0), idx16_0);
        const i32x4_p6b v1 = reconstruir_fatia16_v4i32_int8_6b_patch(
            v, pedir_base16_int8_6b_patch<false>(v, idx16_0 + 1u), idx16_0 + 1u);

        i32x4_p6b w0{}, w1{};
        reconstruir_par32_v4i32_int8_6b_patch(
            v, pedir_par32_int8_6b_patch<false>(v, idx16_0), idx16_0, w0, w1);

        bool dif = false;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (v0[i] != r0[i] || v1[i] != r1[i] || w0[i] != r0[i] || w1[i] != r1[i]) dif = true;
        }
        if (dif) atomicAdd(erros, 1u);
    }
}

/** Resultado da compressão GPU de um banco `Int8-6b-Patch`. */
struct ResultadoCompressaoInt8P6B {
    void* ptr_dev = nullptr;            ///< buffer `hipMalloc` contendo o banco `Int8-6b-Patch` validado (`nullptr` se não reduziu)
    uint64_t bytes_comp = 0;            ///< bytes exatos do banco comprimido
    uint64_t bytes_alinhados256 = 0;    ///< `bytes_comp` alinhado a `256 B`
    uint32_t total_outliers = 0;        ///< outliers codificados em `patch1b`
};

/**
 * Comprime um banco `I8` residente na GPU para `Int8-6b-Patch` e executa roundtrip bit a bit completo (`δ = 0`).
 * Se o banco comprimido alinhado a `256 B` não for estritamente menor que `bytes_fisicos_atuais`, ou se
 * `exigir_outliers_esparsos` estiver ativo e a fração de outliers exceder `1 / DENOMINADOR_MAX_OUTLIERS_P6B`
 * (`> 1,5625%`, onde o laço divergente de patches penaliza o decode), libera os temporários e devolve
 * `ptr_dev = nullptr` para preservar o banco `I8` bruto sem overhead de leitura.
 *
 * @param ptr_bruto_dev ponteiro GPU para o banco `I8` carregado
 * @param linhas `N`
 * @param colunas `K` (deve ser múltiplo positivo de `64`)
 * @param passo_bruto passo em bytes por linha em `ptr_bruto_dev`
 * @param bytes_fisicos_atuais tamanho físico atual em VRAM (`alinhar256(b.bytes)`)
 * @param nome_banco nome do banco para mensagens de erro
 * @param exigir_outliers_esparsos quando `true` (padrão de produção), exige `total_outliers * 64 <= total_pesos`
 * @return ResultadoCompressaoInt8P6B buffer validado ou `ptr_dev = nullptr` quando sem ganho líquido ou denso em outliers
 * @throws std::runtime_error geometria inválida, falha HIP, overflow de offsets ou divergência no roundtrip
 * @llmdoc Todos os consumidores GPU/NPU testam a assinatura mágica (`eh_banco_int8_6b_patch_device`) e usam o caminho
 *   `I8` bruto de custo zero sempre que este compressor devolve `nullptr`.
 */
inline ResultadoCompressaoInt8P6B comprimir_um_banco_int8_6b_patch_hip(const int8_t* ptr_bruto_dev,
                                                                       uint32_t linhas,
                                                                       uint32_t colunas,
                                                                       uint32_t passo_bruto,
                                                                       uint64_t bytes_fisicos_atuais,
                                                                       const std::string& nome_banco,
                                                                       bool exigir_outliers_esparsos = true) {
    if (!ptr_bruto_dev || linhas == 0u || colunas == 0u || (colunas % 64u) != 0u || passo_bruto < colunas) {
        throw std::runtime_error("int8_6b_patch: invalid matrix geometry for " + nome_banco);
    }
    const uint64_t total_pesos = uint64_t(linhas) * uint64_t(colunas);
    const uint32_t num_grupos64 = uint32_t(total_pesos >> 6);
    const uint32_t num_sb512 = (num_grupos64 + 7u) >> 3;

    uint32_t* cont_dev = nullptr;
    uint64_t* marcos_dev = nullptr;
    uint32_t* sb_ptr_dev = nullptr;
    uint32_t* erros_dev = nullptr;
    void* out_dev = nullptr;

    auto limpar_temp = [&]() noexcept {
        if (cont_dev) (void)hipFree(cont_dev);
        if (marcos_dev) (void)hipFree(marcos_dev);
        if (sb_ptr_dev) (void)hipFree(sb_ptr_dev);
        if (erros_dev) (void)hipFree(erros_dev);
    };
    auto checar_hip = [&](hipError_t e, const char* etapa) {
        if (e != hipSuccess) {
            limpar_temp();
            if (out_dev) (void)hipFree(out_dev);
            throw std::runtime_error(std::string("int8_6b_patch(") + nome_banco + ") " + etapa + ": " +
                                     hipGetErrorString(e));
        }
    };

    checar_hip(hipMalloc(&cont_dev, size_t(num_sb512) * sizeof(uint32_t)), "hipMalloc(cont)");
    checar_hip(hipMalloc(&marcos_dev, size_t(num_sb512) * sizeof(uint64_t)), "hipMalloc(marcos)");

    const uint32_t blocos_sb = std::min<uint32_t>(256u, std::max<uint32_t>(1u, (num_sb512 + 255u) / 256u));
    hipLaunchKernelGGL(contar_outliers_sb512_p6b_kernel, dim3(blocos_sb), dim3(256), 0, nullptr,
                       ptr_bruto_dev, linhas, colunas, passo_bruto, num_grupos64, num_sb512, cont_dev, marcos_dev);
    checar_hip(hipGetLastError(), "contar_outliers");

    std::vector<uint32_t> cont_host(num_sb512, 0u);
    checar_hip(hipMemcpy(cont_host.data(), cont_dev, size_t(num_sb512) * sizeof(uint32_t), hipMemcpyDeviceToHost),
               "hipMemcpy(cont D2H)");

    std::vector<uint32_t> sb_ptr_host(size_t(num_sb512) + 1u, 0u);
    uint64_t acum64 = 0ull;
    for (uint32_t i = 0u; i < num_sb512; ++i) {
        sb_ptr_host[i] = uint32_t(acum64);
        acum64 += uint64_t(cont_host[i]);
    }
    if (acum64 > 0x7FFFFFFFull) {
        limpar_temp();
        throw std::runtime_error("int8_6b_patch: outlier offset overflow in " + nome_banco);
    }
    const uint32_t total_outliers = uint32_t(acum64);
    sb_ptr_host[num_sb512] = total_outliers;

    const size_t off_base6b = 256u;
    const size_t bytes_base6b = size_t(total_pesos >> 4) * 12u;
    const size_t off_sb_ptr = alinhar_bytes_p6b(off_base6b + bytes_base6b, 16u);
    const size_t bytes_sb_ptr = (size_t(num_sb512) + 1u) * sizeof(uint32_t);
    const size_t off_sb_marcos = alinhar_bytes_p6b(off_sb_ptr + bytes_sb_ptr, 16u);
    const size_t bytes_sb_marcos = size_t(num_sb512) * sizeof(uint64_t);
    const size_t off_patch1b = alinhar_bytes_p6b(off_sb_marcos + bytes_sb_marcos, 16u);
    const size_t bytes_patch1b = size_t(total_outliers) + size_t(BYTES_GUARDA_PATCH);
    const uint64_t bytes_comp = uint64_t(alinhar_bytes_p6b(off_patch1b + bytes_patch1b, 16u));
    const uint64_t bytes_alinhados256 = uint64_t(alinhar_bytes_p6b(size_t(bytes_comp), 256u));

    const bool outliers_densos =
        exigir_outliers_esparsos &&
        (uint64_t(total_outliers) * uint64_t(DENOMINADOR_MAX_OUTLIERS_P6B) > total_pesos);
    if (bytes_alinhados256 >= bytes_fisicos_atuais || outliers_densos) {
        limpar_temp();
        return ResultadoCompressaoInt8P6B{nullptr, bytes_comp, bytes_alinhados256, total_outliers};
    }

    checar_hip(hipMalloc(&out_dev, size_t(bytes_alinhados256)), "hipMalloc(out)");
    checar_hip(hipMemset(out_dev, 0, size_t(bytes_alinhados256)), "hipMemset(out)");

    CabecalhoBancoInt8Fixo6bPatch cab{};
    cab.magica0 = MAGICA_INT8_6B_PATCH_W0;
    cab.magica1 = MAGICA_INT8_6B_PATCH_W1;
    cab.linhas = linhas;
    cab.colunas = colunas;
    cab.num_grupos64 = num_grupos64;
    cab.num_sb512 = num_sb512;
    cab.total_outliers = total_outliers;
    cab.off_base6b = uint32_t(off_base6b);
    cab.off_sb_ptr = uint32_t(off_sb_ptr);
    cab.off_sb_marcos = uint32_t(off_sb_marcos);
    cab.off_patch1b = uint32_t(off_patch1b);
    cab.bytes_totais = bytes_comp;
    cab.bytes_logicos = total_pesos;

    auto* out_u8 = static_cast<uint8_t*>(out_dev);
    checar_hip(hipMemcpy(out_u8, &cab, sizeof(cab), hipMemcpyHostToDevice), "hipMemcpy(cab)");
    checar_hip(hipMemcpy(out_u8 + off_sb_ptr, sb_ptr_host.data(), bytes_sb_ptr, hipMemcpyHostToDevice),
               "hipMemcpy(sb_ptr)");
    checar_hip(hipMemcpy(out_u8 + off_sb_marcos, marcos_dev, bytes_sb_marcos, hipMemcpyDeviceToDevice),
               "hipMemcpy(sb_marcos)");

    const uint32_t blocos_g64 = std::min<uint32_t>(320u, std::max<uint32_t>(1u, (num_grupos64 + 255u) / 256u));
    hipLaunchKernelGGL(gravar_base_e_patch_p6b_kernel, dim3(blocos_g64), dim3(256), 0, nullptr,
                       ptr_bruto_dev, linhas, colunas, passo_bruto, num_grupos64,
                       reinterpret_cast<uint32_t*>(out_u8 + off_base6b),
                       reinterpret_cast<const uint32_t*>(out_u8 + off_sb_ptr),
                       reinterpret_cast<const uint64_t*>(out_u8 + off_sb_marcos),
                       out_u8 + off_patch1b);
    checar_hip(hipGetLastError(), "gravar_base_e_patch");

    checar_hip(hipMalloc(&erros_dev, sizeof(uint32_t)), "hipMalloc(erros)");
    checar_hip(hipMemset(erros_dev, 0, sizeof(uint32_t)), "hipMemset(erros)");
    hipLaunchKernelGGL(verificar_roundtrip_p6b_kernel, dim3(blocos_g64), dim3(256), 0, nullptr,
                       ptr_bruto_dev, out_u8, linhas, colunas, passo_bruto, erros_dev);
    checar_hip(hipGetLastError(), "verificar_roundtrip");

    uint32_t erros_host = 0u;
    checar_hip(hipMemcpy(&erros_host, erros_dev, sizeof(uint32_t), hipMemcpyDeviceToHost), "hipMemcpy(erros D2H)");
    limpar_temp();

    if (erros_host != 0u) {
        (void)hipFree(out_dev);
        throw std::runtime_error("int8_6b_patch: round-trip check failed with " + std::to_string(erros_host) +
                                 " errors in " + nome_banco);
    }
    atualizar_cache_ponteiro_int8_6b_patch_host(out_dev, &cab);
    return ResultadoCompressaoInt8P6B{out_dev, bytes_comp, bytes_alinhados256, total_outliers};
}

#endif  // MK395_INCLUIR_COMPRESSOR_INT8_6B_PATCH

}  // namespace int8_6b_patch_lossless
