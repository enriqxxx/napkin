/**
 * Pipeline Zero-Drain Double-Buffered E3 utilizando **100% da Capacidade da NPU XDNA 2** (`50 TOPS` `bfp16ebs8`, `8`
 * colunas, `0,00 ms` de troca de PDI sobre `.xclbin` universal único) para todas as `52` camadas densas do
 * Muse Glimmer 1.5 (`30B`, `OCULTO = 6656 = 2 × 3072 + 512`, `INTERMEDIARIO = 19968 = 4 × 3072 + 7680`).
 *
 * Responsabilidades:
 * - carregar os `7` contratos universais `_lr_urtp` (`M = 2048`, `K ∈ {3072, 2048, 512}`,
 *   `N ∈ {16384, 8192, 4096, 2048, 1024}`) já verificados no silício da XDNA 2 compartilhando um único `xrt::xclbin`
 *   (`122.398 B`, `K = 3072` residente em `507.904 B <= 512 KiB` de MemTile) e `xrt::hw_context`
 *   (`gops = 50000`, modo `Turbo` confirmado via `exigir_energia_maxima_E3`);
 * - pré-formatar sem perda (`δ_W = 0`) os pesos residentes (`INT8PorCanal`, `Int8Fixo6bPatch`, `BitpackInt8`,
 *   `MXFP4Bloco32`, `MXFP4DeltaE8M0` e `FractionalQ4G256`) em BOs XRT `host_only` exclusivos da NPU
 *   (`BufferPesoSomenteNPUG15E3`) usando registro efêmero `CoarseGrained` (`RegistroEfemeroCoarseNPU`, `< 512 MiB` por
 *   lote, `0 B` retidos em `DXCore` / `Seg 0` / `56 GiB` `ExistingSysMem` após a montagem!), dimensionando
 *   dinamicamente o orçamento de BOs para sistemas de `48 GB`, `64 GB`, `96 GB` e `128 GB` via
 *   `topologia_wgp::ram_fisica_host_bytes()` e RAM livre pós-pesos (`consultar_ram_livre_host_bytes_g15_e3()`);
 * - decompor `K = 6656 = 3072 × 2 + 512` e `K = 19968 = 3072 × 4 + 7680` fora de `--eco-mode` (e `K = 2048 × 3 + 512`,
 *   `K = 4096 = 2048 × 2`, `K = 19968 = 2048 × 6 + 7680` em `--eco-mode`) em janela deslizante ERT 4-profunda (`21 -> 8`
 *   runs ERT/camada a `29,27 TOPS`, anéis coerentes enxutos `A_` de `8` slots, `C_` de `6` slots `N <= 4096` e
 *   `C_largo_` dedicado de `4` slots `N = 16384 / 8192`, `bytes_mapeados_hip() = 1,09 GiB`):
 *   1) **Overlap intra-camada de `attn_gate` (`qkv_gate [4096..8192)`)**: `2 × FORMA_M2048_K3072_N4096` (`N = 4.096`,
 *      `K = [0..6144)`, `2` runs ERT, `27 MiB/camada`) fora de `--eco-mode` (ou `N = 2.048 × K = 6.656` em
 *      `--eco-mode`), calculada na NPU `100%` em paralelo com `Q + KV + RoPE + FlashAttention` na GPU e aplicada via
 *      `glimmer15_porta_atencao_quantizar_qat_int8_g15` antes de `o_proj`;
 *   2) **Saída densa de Atenção (`o_proj`, `4096 -> 6656`)**: executada `100%` na GPU fora de `--eco-mode` e `100%` dos
 *      `6.656` canais (`3` faixas `N` com uma única quantização `A`) na NPU em `--eco-mode`;
 *   3) **Co-processamento Largo `K = 3072 + N = 16384` da FFN SwiGLU Densa (`6656 -> 2×19968 -> 6656`)**: em hosts de
 *      `128 GB` fora de `--eco-mode`, despacha **`1` único tíquete largo `2 × FORMA_M2048_K3072_N16384`** (`N = 16.384`
 *      colunas × `K = [0..6144)` = `2` runs ERT a `28,71 TOPS` em `14,36 ms`, `108 MiB/camada`, com degraus limpos
 *      `16384 -> 8192 -> 4096` e consumo por `120` CTAs) em `gate_up` e **`4 × FORMA_M2048_K3072_N4096`** (`K = [0..12288)`
 *      = `61,5%` de `down_proj` × `N = 4.096` = `4` runs ERT em `7,61 ms`, `54 MiB/camada`) em `down_proj`, mantendo o
 *      consumo total de BOs `B` em `(27 + 108 + 54) MiB × 52 = 9,60 GiB` (`0 B` extras!) e consumindo `C` com
 *      `__builtin_nontemporal_load`.
 *
 * @package megakernel.native.gfx1151.glimmer15
 * @llmdoc NPU XDNA 2 via XRT (Windows) ou `amdxdna` (`xrt_linux.h`, Linux). Todos os kernels HIP compilam para
 *   `gfx1150`, `gfx1151` e `gfx1152` com `0 B/lane` de Scratch, VGPR e SGPR spill.
 */
#pragma once

#include "../../../host_win/pool_host_unificado.h"
#include "../npu_e3/api_xrt_e3.h"
#include "../npu_e3/cadeia_e3.hip.h"
#include "../npu_e3/energia_maxima_e3.hip.h"
#include "../npu_e3/arbitro_npu_multiprocesso.h"
#include "../npu_e3/metadados_e3.hip.h"
#include "../modelos/muse_glimmer_1_5.h"
#include "../topologia_wgp.h"
#include "auxiliares_g15.h"
#include "gemm_denso_g15.h"

#include <hip/hip_ext.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

namespace megakernel::glimmer15::npu_e3 {

/** Quantidade de contratos universais `_lr_urtp` (`M = 2048`) carregados na sessão XDNA 2 do Muse Glimmer 1.5. */
inline constexpr size_t NUM_FORMAS_G15_E3 = 7u;
/** Profundidade do anel coerente de ativações `A` (`8` slots: comporta `> 2,6` camadas de `3` ativações `A`/camada fora de eco e `2` camadas em `--eco-mode`). */
inline constexpr uint32_t SLOTS_ANEL_A_G15_E3 = 8u;
/** Capacidade máxima do anel coerente `C_` (`N <= 4096`): `6` slots ativos fora de `--eco-mode` e `16` slots em `--eco-mode`. */
inline constexpr uint32_t SLOTS_ANEL_G15_E3 = 16u;
/** Slots ativos no anel `C_` (`N <= 4096`) fora de `--eco-mode` (`3` camadas completas de `attn_gate + down_proj` ou `2` camadas de `3` tíquetes). */
inline constexpr uint32_t SLOTS_ANEL_C_CURTO_PADRAO_G15_E3 = 6u;
/** Profundidade do anel coerente dedicado `C_largo_` para `gate_up` com `N > 4096` (`4` slots = `4` camadas completas de profundidade!). */
inline constexpr uint32_t SLOTS_ANEL_C_LARGO_G15_E3 = 4u;
/** Fatias `K = 3072` por slot do anel `C_largo_` (`K = 6144 = 2 × 3072`). */
inline constexpr uint32_t FATIAS_K_C_LARGO_G15_E3 = 2u;
/** Total de caixas coerentes `CaixaSinalG15E3` dos três anéis independentes (`A_`, `C_` e `C_largo_`). */
inline constexpr uint32_t TOTAL_CAIXAS_ANEL_G15_E3 =
    SLOTS_ANEL_A_G15_E3 + SLOTS_ANEL_G15_E3 + SLOTS_ANEL_C_LARGO_G15_E3;
/** Deslocamento inicial de linha em `qkv_gate [8704, 6656]` processado pela NPU (`attn_gate [4096..8192)`). */
inline constexpr uint32_t DESL_CANAL_QKV_NPU_G15_E3 = 4096u;
/** Máximo de fatias `K` encadeadas num único tíquete (`down_proj` em `128 GB` usa `4` fatias `K=3072` fora de eco e `6` fatias `K=2048` em `--eco-mode`, até `8`). */
inline constexpr uint32_t MAX_FATIAS_K_G15_E3 = 8u;
/** Máximo de faixas `N` despachadas em grupo sobre a mesma ativação `A` quantizada uma única vez (`o_proj` e `gate_up` em `--eco-mode` = `3` faixas). */
inline constexpr uint32_t MAX_FAIXAS_N_GRUPO_G15_E3 = 5u;
/** CTAs por fatia `K` no preparo de `A` e no consumo de `C` com `N <= 4096` (`2` CTAs/WGP nos `20` WGPs da `gfx1151`). */
inline constexpr uint32_t CTAS_POR_FATIA_G15_E3 = 40u;
/** CTAs no consumo de `C_largo_` quando `N > 4096` (`6` CTAs/WGP nos `20` WGPs para saturar a banda drenando `16.384` colunas). */
inline constexpr uint32_t CTAS_CONSUMO_C_LARGO_G15_E3 = 120u;
static_assert(SLOTS_ANEL_G15_E3 >= MAX_FAIXAS_N_GRUPO_G15_E3,
              "SLOTS_ANEL_G15_E3 must hold all distinct sub-ticket slots of an N-band group");
/** Capacidade máxima `M` de um slot `A/C` (`2048` = `M_ONDA_PREFILL_PADRAO` exato). */
inline constexpr uint32_t M_MAX_SLOT_G15_E3 = 2048u;
/** Capacidade máxima `K` de um slot `A` (`3072` residente em MemTile fora de `--eco-mode`). */
inline constexpr uint32_t K_MAX_SLOT_G15_E3 = 3072u;
/** Capacidade máxima de bytes de um slot `A` (`M=2048, K=3072 -> 2048 * 384 * 9 = 7.077.888 B = 6,75 MiB`). */
inline constexpr size_t BYTES_MAX_A_SLOT_G15_E3 = size_t(M_MAX_SLOT_G15_E3) * size_t(K_MAX_SLOT_G15_E3 / 8u) * 9u;
/** Capacidade de bytes de um slot `C` padrão `N <= 4096` (`M=2048, N=4096 * 2 B = 16.777.216 B = 16,00 MiB`). */
inline constexpr size_t BYTES_MAX_C_SLOT_G15_E3 = size_t(M_MAX_SLOT_G15_E3) * size_t(4096u) * 2u;
/** Prazo máximo de espera nos contadores constantes da GPU (`20 s` a `100 MHz`). */
inline constexpr uint64_t PRAZO_CICLOS_GPU_G15_E3 = 2000000000ull;
/** Bit sinalizado em `d_erro_npu_` em falha ou timeout. */
inline constexpr uint32_t ERRO_NPU_G15_FALHOU = 1u;

/** Índices simbólicos dos 7 contratos universais `_lr_urtp` (`M = 2048`) da XDNA 2. */
enum IndiceFormaG15E3 : uint8_t {
    FORMA_M2048_K3072_N16384 = 0,
    FORMA_M2048_K3072_N8192  = 1,
    FORMA_M2048_K3072_N4096  = 2,
    FORMA_M2048_K2048_N4096  = 3,
    FORMA_M2048_K2048_N2048  = 4,
    FORMA_M2048_K2048_N1024  = 5,
    FORMA_M2048_K512_N2048   = 6,
};

/** Metadado estático de cada um dos 7 contratos universais `.e3`. */
struct DescritorContratoG15E3 {
    const char* arquivo;
    int m;
    int k;
    int n;
};

/** Tabela canônica dos 7 contratos universais `_lr_urtp` (`M = 2048`) de 8 colunas XDNA 2. */
inline constexpr std::array<DescritorContratoG15E3, NUM_FORMAS_G15_E3> CONTRATOS_G15_E3 = {{
    {"densa_M2048_K3072_N16384_lr_urtp.e3", 2048, 3072, 16384},
    {"densa_M2048_K3072_N8192_lr_urtp.e3",  2048, 3072,  8192},
    {"densa_M2048_K3072_N4096_lr_urtp.e3",  2048, 3072,  4096},
    {"densa_M2048_K2048_N4096_lr_urtp.e3",  2048, 2048,  4096},
    {"densa_M2048_K2048_N2048_lr_urtp.e3",  2048, 2048,  2048},
    {"densa_M2048_K2048_N1024_lr_urtp.e3",  2048, 2048,  1024},
    {"densa_M2048_K512_N2048_lr_urtp.e3",   2048,  512,  2048},
}};

/** Visão C-POD dos 4 operadores densos de uma camada do Muse Glimmer 1.5 para a montagem E3. */
struct PesosCamadaNPUG15 {
    MatrizDensaGlimmer15GPU qkv_gate{}; ///< [8704, 6656]
    MatrizDensaGlimmer15GPU o_proj{};   ///< [6656, 4096]
    MatrizDensaGlimmer15GPU gate_up{};  ///< [39936, 6656]
    MatrizDensaGlimmer15GPU down{};     ///< [6656, 19968]
};

/** Orçamento dinâmico de BOs XRT `host_only` calculado a partir da RAM física total e livre do host (`48/64/96/128 GB`). */
struct OrcamentoNPUG15 {
    uint64_t ram_host_bytes = 0ull;
    uint32_t camadas_lookahead_qkv = 0u; ///< camadas com lookahead de `qkv_gate` (`N=4096, K=6144` ou `N=2048, K=6656`) pré-formatado
    uint32_t camadas_oproj = 0u;         ///< camadas com `o_proj` (`6656` canais em `--eco-mode`; `0` fora de eco) pré-formatada
    uint32_t camadas_ffn_gate_up = 0u;   ///< camadas com `gate_up` (`N=16384/8192/4096` fora de eco ou `1..3` faixas `N=2048` em eco)
    uint32_t camadas_ffn_down = 0u;      ///< camadas com fatia `N=4096` (`4` fatias `K=3072` fora de eco ou `6` fatias `K=2048` em eco)
    uint32_t faixas_ffn_gate_up = 0u;    ///< fora de eco: unidades de `4096` (`4`->`N=16384`, `2`->`N=8192`, `1`->`N=4096`) num único contrato; em eco: `1..3` faixas `N=2048`
    uint32_t fatias_k_ffn_down = 0u;     ///< `4` fatias `K=3072` (`K=12288` fora de eco em `>= 112 GiB`) ou `2..6` fatias `K=2048` em `--eco-mode`
    bool modo_eco = false;
    bool usar_k3072_largo = false;       ///< verdadeiro fora de `--eco-mode` (contratos residentes em MemTile `K = 3072`, `N ∈ {16384, 8192, 4096}`)
};

/**
 * Retorna a largura `N` efetiva de `gate_up` na NPU para `orc` (`16384`, `8192` ou `4096` fora de `--eco-mode`;
 * `2048 * faixas` em `--eco-mode`; `0` quando `gate_up` não está ativo na NPU).
 *
 * @param orc orçamento NPU avaliado
 * @return uint32_t total de colunas `N` de `gate_up` descarregadas na NPU por camada ativa
 * @llmdoc Garante correspondência exata entre `estimar_bytes_bo_orcamento_npu_g15`, `montar` e `largura_faixa_ffn_gate_up`.
 */
constexpr uint32_t largura_n_gate_up_orcamento_g15(const OrcamentoNPUG15& orc) noexcept {
    if (orc.camadas_ffn_gate_up == 0u || orc.faixas_ffn_gate_up == 0u) return 0u;
    if (orc.usar_k3072_largo) {
        if (orc.faixas_ffn_gate_up >= 4u) return 16384u;
        if (orc.faixas_ffn_gate_up >= 2u) return 8192u;
        return 4096u;
    }
    const uint32_t fx = (orc.faixas_ffn_gate_up < MAX_FAIXAS_N_GRUPO_G15_E3)
        ? orc.faixas_ffn_gate_up
        : MAX_FAIXAS_N_GRUPO_G15_E3;
    return fx * 2048u;
}

/**
 * Mapeia a largura `N` (`16384`, `8192` ou `4096`) de `gate_up` fora de `--eco-mode` para o índice do contrato `K = 3072`.
 *
 * @param largura_n colunas `N` do tíquete único de `gate_up` (`16384`, `8192` ou `4096`)
 * @return uint8_t índice em `CONTRATOS_G15_E3`
 * @llmdoc Degraus limpos `FORMA_M2048_K3072_N16384 -> FORMA_M2048_K3072_N8192 -> FORMA_M2048_K3072_N4096`.
 */
constexpr uint8_t forma_gate_up_k3072_g15(uint32_t largura_n) noexcept {
    if (largura_n >= 16384u) return FORMA_M2048_K3072_N16384;
    if (largura_n >= 8192u) return FORMA_M2048_K3072_N8192;
    return FORMA_M2048_K3072_N4096;
}

/**
 * Retorna a quantidade de slots ativos no anel `C_` (`N <= 4096`) para `orc` (`6` fora de `--eco-mode`, `16` em `--eco-mode`).
 *
 * @param orc orçamento NPU avaliado
 * @return uint32_t profundidade ativa do anel `C_`
 * @llmdoc Mantém `bytes_mapeados_hip() <= 1,09 GiB` em `128 GB` e `300 MiB` em `<= 96 GB` sem colisão de slots.
 */
constexpr uint32_t slots_c_anel_orcamento_g15(const OrcamentoNPUG15& orc) noexcept {
    return orc.usar_k3072_largo ? SLOTS_ANEL_C_CURTO_PADRAO_G15_E3 : SLOTS_ANEL_G15_E3;
}

/**
 * Retorna a quantidade de slots ativos no anel dedicado `C_largo_` (`4` quando `gate_up` usa `N > 4096`, `0` caso contrário).
 *
 * @param orc orçamento NPU avaliado
 * @return uint32_t `4` em `N ∈ {16384, 8192}` fora de `--eco-mode`, ou `0` em `--eco-mode` e `<= 96 GB`
 * @llmdoc Isola os buffers largos (`32..64 MiB/fatia`) em `4` slots × `2` fatias `K = 3072` (`256..512 MiB`).
 */
constexpr uint32_t slots_c_largo_orcamento_g15(const OrcamentoNPUG15& orc) noexcept {
    return (orc.usar_k3072_largo && largura_n_gate_up_orcamento_g15(orc) > 4096u)
        ? SLOTS_ANEL_C_LARGO_G15_E3
        : 0u;
}

/**
 * Retorna o número máximo de fatias `K` simultâneas necessárias nos anéis `A_` e `C_` para `orc`.
 *
 * @param orc orçamento NPU avaliado
 * @return uint32_t `4` em `128 GB` fora de eco (`2` em `<= 96 GB` fora de eco), ou `4..6` em `--eco-mode`
 * @llmdoc Evita alocar `A_[2..3]` e `C_[2..3]` quando `down_proj` não está ativo fora de `--eco-mode`.
 */
constexpr uint32_t max_fatias_anel_orcamento_g15(const OrcamentoNPUG15& orc) noexcept {
    const uint32_t lim_fk = (orc.camadas_ffn_down > 0u)
        ? ((orc.fatias_k_ffn_down < MAX_FATIAS_K_G15_E3) ? orc.fatias_k_ffn_down : MAX_FATIAS_K_G15_E3)
        : 0u;
    const uint32_t base_k = orc.usar_k3072_largo ? 2u : 4u;
    return (lim_fk > base_k) ? lim_fk : base_k;
}

/**
 * Consulta a RAM física livre/disponível atual do sistema operacional no host (`GlobalMemoryStatusEx` no Windows,
 * `MemAvailable:` de `/proc/meminfo` no Linux), protegendo a montagem de BOs `host_only` quando `vmmemWSL` ou outros
 * processos ocupam parte da RAM de `128 GB`.
 *
 * @return uint64_t bytes livres/disponíveis no host (`0` caso indisponível em compilação device)
 * @llmdoc Amostra leve sem alocação em heap na chamada Windows (`GlobalMemoryStatusEx`) e leitura direta de `/proc/meminfo` no Linux.
 */
inline uint64_t consultar_ram_livre_host_bytes_g15_e3() noexcept {
#if !defined(__HIP_DEVICE_COMPILE__)
#if defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st) && st.ullAvailPhys > 0ull) {
        return static_cast<uint64_t>(st.ullAvailPhys);
    }
#elif defined(__linux__)
    std::ifstream f("/proc/meminfo");
    std::string chave;
    uint64_t valor_kib = 0ull;
    std::string unidade;
    while (f >> chave >> valor_kib) {
        std::getline(f, unidade);
        if (chave == "MemAvailable:") {
            return valor_kib * 1024ull;
        }
    }
#endif
#endif
    return 0ull;
}

/**
 * Calcula o consumo exato em bytes de RAM `host_only` (anéis `A_`, `C_`, `C_largo_` + todos os BOs `B` pré-formatados)
 * de um `OrcamentoNPUG15`.
 *
 * @param orc orçamento candidato de camadas, largura/faixas `N` e fatias `K`
 * @return uint64_t total exato de bytes de BOs XRT `host_only` exigidos por `orc`
 * @llmdoc Todos os tamanhos individuais dos contratos `M=2048` já são múltiplos exatos de `64 KiB` (`65.536 B`).
 */
inline uint64_t estimar_bytes_bo_orcamento_npu_g15(const OrcamentoNPUG15& orc) noexcept {
    constexpr uint64_t BYTES_A_K3072 = uint64_t(2048u) * uint64_t(3072u / 8u) * 9ull;
    constexpr uint64_t BYTES_A_K2048 = uint64_t(2048u) * uint64_t(2048u / 8u) * 9ull;
    constexpr uint64_t BYTES_A_K512  = uint64_t(2048u) * uint64_t(512u / 8u) * 9ull;
    constexpr uint64_t BYTES_C_N4096 = uint64_t(2048u) * uint64_t(4096u) * 2ull;
    constexpr uint64_t BYTES_B_4096_K3072 = uint64_t(4096u) * uint64_t(3072u / 8u) * 9ull;
    constexpr uint64_t BYTES_B_4096_K2048 = uint64_t(4096u) * uint64_t(2048u / 8u) * 9ull;
    constexpr uint64_t BYTES_B_2048_K2048 = uint64_t(2048u) * uint64_t(2048u / 8u) * 9ull;
    constexpr uint64_t BYTES_B_1024_K2048 = uint64_t(1024u) * uint64_t(2048u / 8u) * 9ull;
    constexpr uint64_t BYTES_B_2048_K512  = uint64_t(2048u) * uint64_t(512u / 8u) * 9ull;

    const uint32_t lim_fk = (orc.camadas_ffn_down > 0u)
        ? std::min<uint32_t>(orc.fatias_k_ffn_down, MAX_FATIAS_K_G15_E3)
        : 0u;
    const uint32_t max_fatias_anel = max_fatias_anel_orcamento_g15(orc);
    const uint32_t slots_c = slots_c_anel_orcamento_g15(orc);

    if (orc.usar_k3072_largo) {
        const uint32_t larg_gu = largura_n_gate_up_orcamento_g15(orc);
        const uint32_t slots_cl = slots_c_largo_orcamento_g15(orc);
        const uint64_t bytes_c_largo_fatia = uint64_t(2048u) * uint64_t(larg_gu) * 2ull;
        uint64_t total =
            uint64_t(SLOTS_ANEL_A_G15_E3) * uint64_t(max_fatias_anel) * BYTES_A_K3072 +
            uint64_t(slots_c) * uint64_t(max_fatias_anel) * BYTES_C_N4096 +
            uint64_t(slots_cl) * uint64_t(FATIAS_K_C_LARGO_G15_E3) * bytes_c_largo_fatia;

        total += uint64_t(orc.camadas_lookahead_qkv) * (2ull * BYTES_B_4096_K3072);
        total += uint64_t(orc.camadas_ffn_gate_up) * (2ull * uint64_t(larg_gu / 4096u) * BYTES_B_4096_K3072);
        total += uint64_t(orc.camadas_ffn_down) * uint64_t(lim_fk) * BYTES_B_4096_K3072;
        return total;
    }

    const uint64_t bytes_a3 = (max_fatias_anel >= 4u)
        ? ((lim_fk >= 4u) ? BYTES_A_K2048 : BYTES_A_K512)
        : 0ull;
    const uint64_t fatias_extras = (max_fatias_anel > 4u) ? uint64_t(max_fatias_anel - 4u) : 0ull;
    uint64_t total =
        uint64_t(SLOTS_ANEL_A_G15_E3) * ((3ull + fatias_extras) * BYTES_A_K2048 + bytes_a3) +
        uint64_t(slots_c) * (uint64_t(max_fatias_anel) * BYTES_C_N4096);

    const uint64_t por_faixa_k6656 = 3ull * BYTES_B_2048_K2048 + BYTES_B_2048_K512;
    const uint64_t por_camada_oproj = orc.modo_eco
        ? (2ull * (BYTES_B_4096_K2048 + BYTES_B_2048_K2048 + BYTES_B_1024_K2048))
        : 0ull;
    const uint32_t fx_eco = std::min<uint32_t>(orc.faixas_ffn_gate_up, MAX_FAIXAS_N_GRUPO_G15_E3);

    total += uint64_t(orc.camadas_lookahead_qkv) * por_faixa_k6656;
    total += uint64_t(orc.camadas_oproj) * por_camada_oproj;
    total += uint64_t(orc.camadas_ffn_gate_up) * uint64_t(fx_eco) * por_faixa_k6656;
    total += uint64_t(orc.camadas_ffn_down) * uint64_t(lim_fk) * BYTES_B_4096_K2048;
    return total;
}

/**
 * Seleciona a partição de `gate_up` (`N = 16384 / 8192 / 4096` fora de eco ou `1..3 × 2048` em eco) e `down_proj`
 * (`K = 12288` fora de eco ou `K = 4096..12288` em eco) na NPU XDNA 2 em função da RAM física total, da RAM livre
 * pós-pesos no host (`GlobalMemoryStatusEx` / `MemAvailable`), de `--eco-mode` e de `multi_residente`.
 *
 * @param ram_bytes RAM física efetiva considerada para o escalonamento por patamar
 * @param ram_livre_bytes RAM física livre atual no host (`0` consulta `consultar_ram_livre_host_bytes_g15_e3()`)
 * @param modo_eco verdadeiro quando `--eco-mode` (`< 40 W`, `o_proj` `100%` NPU e `K = 6656` completo) está ativo
 * @param multi_residente verdadeiro quando há co-residência multiprocesso na NPU (`multi_residente_ativo_E3`)
 * @return OrcamentoNPUG15 orçamento base antes de eventual corte por `teto_explicito_bytes`
 * @llmdoc Quando `!modo_eco` (`usar_k3072_largo = true`):
 *   - em `>= 112 GiB` (`128 GB`), fixa `faixas_ffn_gate_up = 4u` (`1` tíquete único `N = 16.384` × `K = 6.144` via
 *     `2 × FORMA_M2048_K3072_N16384` = `108 MiB/camada`, `14,36 ms` NPU), `camadas_ffn_down = 52u` e
 *     `fatias_k_ffn_down = 4u` (`K = 12.288` = `61,5%` de `down_proj` × `N = 4.096` via `4 × FORMA_M2048_K3072_N4096` =
 *     `54 MiB/camada`, `7,61 ms` NPU), mantendo `camadas_oproj = 0u` e `(27 + 108 + 54) × 52 = 9,60 GiB` de BOs `B`.
 */
inline OrcamentoNPUG15 escolher_orcamento_ram_npu_g15_e3(
    uint64_t ram_bytes,
    uint64_t ram_livre_bytes,
    bool modo_eco,
    bool multi_residente
) noexcept {
    constexpr uint64_t GIB = 1ull << 30;
    constexpr double BYTES_POR_GIB = static_cast<double>(GIB);
    uint64_t ram_efetiva = ram_bytes;
    if (multi_residente && ram_efetiva > 64ull * GIB) {
        ram_efetiva = 64ull * GIB;
    }
    if (ram_livre_bytes > 0ull) {
        if (ram_efetiva >= 112ull * GIB && ram_livre_bytes < 18ull * GIB) {
            ram_efetiva = (ram_livre_bytes >= 8ull * GIB) ? (80ull * GIB) : (56ull * GIB);
        } else if (ram_efetiva >= 80ull * GIB && ram_livre_bytes < 8ull * GIB) {
            ram_efetiva = 56ull * GIB;
        }
    }
    const double ram_total_gib = static_cast<double>(ram_efetiva) / BYTES_POR_GIB;

    OrcamentoNPUG15 orc{};
    orc.ram_host_bytes = ram_bytes;
    orc.modo_eco = modo_eco;
    orc.usar_k3072_largo = !modo_eco;

    if (ram_total_gib >= 112.0) {
        orc.camadas_lookahead_qkv = 52u;
        orc.camadas_ffn_gate_up = 52u;
        if (modo_eco) {
            orc.camadas_oproj = 52u;
            orc.camadas_ffn_down = 52u;
            orc.faixas_ffn_gate_up = 3u;
            orc.fatias_k_ffn_down = 6u;
        } else {
            orc.camadas_oproj = 0u;
            orc.camadas_ffn_down = 52u;
            orc.faixas_ffn_gate_up = 4u;
            orc.fatias_k_ffn_down = 4u;
        }
    } else if (ram_efetiva >= 80ull * GIB) {
        const uint32_t cam_ffn = (ram_efetiva >= 92ull * GIB) ? 52u : 26u;
        orc.camadas_lookahead_qkv = 52u;
        orc.camadas_oproj = modo_eco ? 52u : 0u;
        orc.camadas_ffn_gate_up = cam_ffn;
        orc.camadas_ffn_down = modo_eco ? cam_ffn : 0u;
        orc.faixas_ffn_gate_up = 1u;
        orc.fatias_k_ffn_down = modo_eco ? 2u : 0u;
    } else if (ram_efetiva >= 56ull * GIB) {
        orc.camadas_lookahead_qkv = 52u;
        orc.camadas_oproj = modo_eco ? 52u : 0u;
        orc.camadas_ffn_gate_up = 0u;
        orc.camadas_ffn_down = 0u;
        orc.faixas_ffn_gate_up = 0u;
        orc.fatias_k_ffn_down = 0u;
    } else {
        const uint32_t cam_base = static_cast<uint32_t>(
            std::max<uint64_t>(1ull, std::min<uint64_t>(26ull, (ram_efetiva * 26ull) / (44ull * GIB))));
        orc.camadas_lookahead_qkv = cam_base;
        orc.camadas_oproj = modo_eco ? cam_base : 0u;
        orc.camadas_ffn_gate_up = 0u;
        orc.camadas_ffn_down = 0u;
        orc.faixas_ffn_gate_up = 0u;
        orc.fatias_k_ffn_down = 0u;
    }
    return orc;
}

/**
 * Calcula o orçamento ótimo de BOs XRT `host_only` sem estourar a RAM do sistema em APUs de `48/64/96/128 GB` nem um
 * eventual teto explícito `teto_explicito_bytes` configurado via `orcamento_ram_gb_ativo_E3()`.
 *
 * @param ram_bytes RAM física efetiva considerada para o escalonamento por patamar
 * @param modo_eco verdadeiro quando `--eco-mode` (`< 40 W`, `o_proj` `100%` NPU e `K = 6656` completo) está ativo
 * @param teto_explicito_bytes teto estrito em bytes quando `orcamento_ram_gb_ativo_E3() > 0.0` (`0` = sem teto estrito)
 * @param multi_residente verdadeiro quando há co-residência multiprocesso na NPU (`multi_residente_ativo_E3`)
 * @param ram_livre_bytes RAM física livre pós-pesos no host (`0` consulta `consultar_ram_livre_host_bytes_g15_e3()`)
 * @return OrcamentoNPUG15 limites de camadas, largura/faixas `N` e fatias `K` pré-formatadas
 * @throws std::runtime_error quando `teto_explicito_bytes > 0` não comporta nem o anel mínimo + ao menos 1 camada na NPU
 * @llmdoc Delega o escalonamento de patamar (`N = 16.384` em `gate_up` + `4` fatias `K = 3.072` em `down_proj` fora de
 *   eco, com degraus limpos `16384 -> 8192 -> 4096`, ou `3u/6u` + `o_proj` integral em `--eco-mode` em `128 GB`) para
 *   `escolher_orcamento_ram_npu_g15_e3`, aplicando o corte determinístico por `teto_corte_bytes`.
 */
inline OrcamentoNPUG15 calcular_orcamento_bo_npu_g15(
    uint64_t ram_bytes,
    bool modo_eco,
    uint64_t teto_explicito_bytes = 0ull,
    bool multi_residente = false,
    uint64_t ram_livre_bytes = 0ull
) {
    constexpr uint64_t GIB = 1ull << 30;
    constexpr uint64_t RESERVA_RAM_LIVRE_HOST_G15 = 4ull * GIB;
    if (ram_livre_bytes == 0ull && teto_explicito_bytes == 0ull && std::getenv("NAPKIN_SIMULAR_RAM_GB") == nullptr) {
        ram_livre_bytes = consultar_ram_livre_host_bytes_g15_e3();
    }
    const OrcamentoNPUG15 orc_nominal =
        escolher_orcamento_ram_npu_g15_e3(ram_bytes, 0ull, modo_eco, false);
    OrcamentoNPUG15 orc =
        escolher_orcamento_ram_npu_g15_e3(ram_bytes, ram_livre_bytes, modo_eco, multi_residente);

    const uint64_t teto_por_ram_livre =
        (ram_livre_bytes > RESERVA_RAM_LIVRE_HOST_G15)
            ? (ram_livre_bytes - RESERVA_RAM_LIVRE_HOST_G15)
            : (ram_livre_bytes / 2ull);
    const uint64_t teto_corte_bytes =
        (teto_explicito_bytes > 0ull)
            ? teto_explicito_bytes
            : ((ram_livre_bytes > 0ull) ? teto_por_ram_livre : 0ull);

    if (teto_corte_bytes > 0ull) {
        while (estimar_bytes_bo_orcamento_npu_g15(orc) > teto_corte_bytes) {
            if (orc.fatias_k_ffn_down > 2u) {
                --orc.fatias_k_ffn_down;
            } else if (orc.faixas_ffn_gate_up > 1u) {
                if (orc.usar_k3072_largo) {
                    orc.faixas_ffn_gate_up = (orc.faixas_ffn_gate_up >= 4u) ? 2u : 1u;
                } else {
                    --orc.faixas_ffn_gate_up;
                }
            } else if (!orc.modo_eco && orc.camadas_oproj > 0u) {
                orc.camadas_oproj = (orc.camadas_oproj > 4u) ? (orc.camadas_oproj - 4u) : (orc.camadas_oproj - 1u);
            } else if (orc.camadas_ffn_down > 0u) {
                orc.camadas_ffn_down = (orc.camadas_ffn_down > 4u) ? (orc.camadas_ffn_down - 4u) : (orc.camadas_ffn_down - 1u);
                if (orc.camadas_ffn_down == 0u) orc.fatias_k_ffn_down = 0u;
            } else if (orc.camadas_ffn_gate_up > 0u) {
                orc.camadas_ffn_gate_up = (orc.camadas_ffn_gate_up > 4u) ? (orc.camadas_ffn_gate_up - 4u) : (orc.camadas_ffn_gate_up - 1u);
                if (orc.camadas_ffn_gate_up == 0u) orc.faixas_ffn_gate_up = 0u;
            } else if (orc.camadas_lookahead_qkv > 0u || orc.camadas_oproj > 0u) {
                if (orc.camadas_lookahead_qkv > 0u) {
                    orc.camadas_lookahead_qkv =
                        (orc.camadas_lookahead_qkv > 4u) ? (orc.camadas_lookahead_qkv - 4u) : (orc.camadas_lookahead_qkv - 1u);
                }
                if (orc.camadas_oproj > 0u) {
                    orc.camadas_oproj = (orc.camadas_oproj > 4u) ? (orc.camadas_oproj - 4u) : (orc.camadas_oproj - 1u);
                }
            } else {
                break;
            }
        }
        const uint64_t bytes_fin = estimar_bytes_bo_orcamento_npu_g15(orc);
        const bool zero_camadas = (orc.camadas_lookahead_qkv == 0u && orc.camadas_oproj == 0u &&
                                   orc.camadas_ffn_gate_up == 0u && orc.camadas_ffn_down == 0u);
        if (bytes_fin > teto_corte_bytes || zero_camadas) {
            throw std::runtime_error(
                "SessaoNPUGlimmer15E3: available host RAM budget (" +
                std::to_string(teto_corte_bytes >> 20) +
                " MiB) cannot fit the minimum XDNA 2 NPU A/C ring plus at least 1 formatted layer");
        }
    }
#if !defined(__HIP_DEVICE_COMPILE__)
    const uint64_t bytes_escolhidos = estimar_bytes_bo_orcamento_npu_g15(orc);
    const uint64_t bytes_nominais = estimar_bytes_bo_orcamento_npu_g15(orc_nominal);
    if (teto_explicito_bytes == 0ull && bytes_escolhidos < bytes_nominais) {
        std::printf(
            "serve G15 E3 BO budget stepped down from %.2f GiB to %.2f GiB (post-weights free host RAM = %.2f GiB, multi_resident=%d)\n",
            static_cast<double>(bytes_nominais) / static_cast<double>(GIB),
            static_cast<double>(bytes_escolhidos) / static_cast<double>(GIB),
            static_cast<double>(ram_livre_bytes) / static_cast<double>(GIB),
            multi_residente ? 1 : 0);
        std::fflush(stdout);
    }
#endif
    return orc;
}

/** Caixa coerente de `64 B` para sincronização zero-drain GPU ↔ trabalhador XRT por slot do anel. */
struct alignas(64) CaixaSinalG15E3 {
    uint64_t seq_a_pronto;
    uint64_t seq_c_pronto;
    uint64_t seq_slot_livre;
    uint64_t seq_npu_a_livre;
    uint32_t ctas_preparo;
    uint32_t ctas_consumo;
    uint32_t erro_preparo;
    uint32_t erro_npu;
    uint32_t reservado[4];
};
static_assert(sizeof(CaixaSinalG15E3) == 64u, "CaixaSinalG15E3 must fit in one 64-byte cache line");

/** Tíquete assíncrono retornado ao despachar uma operação NPU de `1..8` fatias `K`. */
struct TicketNPUG15 {
    uint32_t slot = 0u;
    uint64_t seq = 0ull;
    uint32_t num_fatias_k = 0u;
    uint32_t m_forma = 2048u;
    uint32_t n_forma = 2048u;
    uint32_t n_validos = 2048u;
    uint32_t desl_linha_escala = 0u;
    const float* escala_int8 = nullptr;
    bool usa_c_largo = false; ///< verdadeiro quando a saída reside em `C_largo_` / `caixas_c_largo_` (`N > 4096`)
};

/** Grupo de `1..5` tíquetes NPU que compartilham a mesma ativação `A` quantizada uma única vez na GPU. */
struct GrupoTicketsNPUG15 {
    uint32_t quantidade = 0u;
    std::array<TicketNPUG15, MAX_FAIXAS_N_GRUPO_G15_E3> tickets{};
};

/** BO XRT `host_only` mapeado no espaço de endereçamento HIP (`hipHostRegisterMapped`). */
struct BufferMapeadoG15E3 {
    std::unique_ptr<xrt::bo> buffer;
    void* host = nullptr;
    void* gpu = nullptr;
    size_t capacidade = 0u;
    bool registrado = false;

    BufferMapeadoG15E3() = default;
    BufferMapeadoG15E3(const BufferMapeadoG15E3&) = delete;
    BufferMapeadoG15E3& operator=(const BufferMapeadoG15E3&) = delete;

    /** Aloca BO XRT `host_only` alinhado a `64 KiB` e registra no runtime HIP. */
    void montar(xrt::device& dispositivo, int grupo, size_t bytes) {
        if (buffer || bytes == 0u || bytes > SIZE_MAX - 65535u) {
            throw std::invalid_argument("SessaoNPUGlimmer15E3: invalid mapped BO size");
        }
        capacidade = ((bytes + 65535u) / 65536u) * 65536u;
        buffer = std::make_unique<xrt::bo>(dispositivo, capacidade, xrt::bo::flags::host_only, grupo);
        host = buffer->map<void*>();
        if (!host) {
            buffer.reset();
            capacidade = 0u;
            throw std::runtime_error("SessaoNPUGlimmer15E3: xrt::bo::map returned null");
        }
        const hipError_t e1 = hipHostRegister(host, capacidade, hipHostRegisterMapped);
        if (e1 != hipSuccess) {
            host = nullptr;
            buffer.reset();
            capacidade = 0u;
            throw std::runtime_error(std::string("SessaoNPUGlimmer15E3: hipHostRegister failed: ") + hipGetErrorString(e1));
        }
        registrado = true;
        const hipError_t e2 = hipHostGetDevicePointer(&gpu, host, 0);
        if (e2 != hipSuccess || (reinterpret_cast<uintptr_t>(gpu) & 15u) != 0u) {
            (void)hipHostUnregister(host);
            registrado = false;
            gpu = nullptr;
            host = nullptr;
            buffer.reset();
            capacidade = 0u;
            throw std::runtime_error("SessaoNPUGlimmer15E3: hipHostGetDevicePointer failed or misaligned");
        }
    }

    /** Desregistra do HIP e destrói o BO XRT após quiescência confirmada. */
    void fechar() noexcept {
        if (registrado && host) {
            (void)hipHostUnregister(host);
            registrado = false;
            gpu = nullptr;
        }
        buffer.reset();
        host = nullptr;
        capacidade = 0u;
    }

    /** Retém intencionalmente o BO XRT e o registro HIP quando o contexto XDNA 2 entrou em falha fatal. */
    void reter_sem_destruir() noexcept {
        (void)buffer.release();
        registrado = false;
        gpu = nullptr;
        host = nullptr;
        capacidade = 0u;
    }
};

/**
 * BO XRT `host_only` dedicado a pesos imutáveis `B` da NPU XDNA 2 sem registro HIP permanente (`0 B` de pin na GPU!).
 *
 * @llmdoc Durante `montar(...)`, os BOs `B` são registrados temporariamente em lotes `< 1 GiB` com
 *   `megakernel::host_win::RegistroEfemeroCoarseNPU` (`hipHostRegisterMapped | hipExtHostRegisterCoarseGrained`),
 *   escritos pela GPU via `preparar_B_g15_universal_E3` e imediatamente desregistrados e sincronizados com a NPU.
 *   Ao fim da montagem, `0 B` de BOs `B` permanecem em `DXCore`, `Seg 0` ou `ExistingSysMem` (`56 GiB`).
 */
struct BufferPesoSomenteNPUG15E3 {
    std::unique_ptr<xrt::bo> buffer;
    void* host = nullptr;
    size_t capacidade = 0u;

    BufferPesoSomenteNPUG15E3() = default;
    BufferPesoSomenteNPUG15E3(const BufferPesoSomenteNPUG15E3&) = delete;
    BufferPesoSomenteNPUG15E3& operator=(const BufferPesoSomenteNPUG15E3&) = delete;
    BufferPesoSomenteNPUG15E3(BufferPesoSomenteNPUG15E3&&) noexcept = default;
    BufferPesoSomenteNPUG15E3& operator=(BufferPesoSomenteNPUG15E3&&) noexcept = default;

    /**
     * Indica se o BO XRT `host_only` está alocado e mapeado na CPU.
     *
     * @return bool verdadeiro quando `buffer != nullptr && host != nullptr && capacidade > 0`
     * @llmdoc Consulta `O(1)` sem tocar no driver XRT.
     */
    bool ativo() const noexcept { return buffer != nullptr && host != nullptr && capacidade > 0u; }

    /**
     * Retorna o ponteiro bruto para o `xrt::bo` subjacente.
     *
     * @return xrt::bo* ponteiro do BO (`nullptr` se vazio)
     * @llmdoc Usado ao montar descritores de execução ERT no trabalhador XRT.
     */
    xrt::bo* get() const noexcept { return buffer.get(); }

    /**
     * Aloca um BO XRT `host_only` alinhado a `64 KiB` e obtém seu ponteiro host sem registrá-lo no runtime HIP.
     *
     * @param dispositivo dispositivo XRT ativo
     * @param grupo `group_id` do argumento `B` do kernel XDNA 2
     * @param bytes tamanho útil em bytes da fatia `B` formatada
     * @return void
     * @throws std::invalid_argument se já montado ou `bytes == 0`
     * @throws std::runtime_error se `xrt::bo::map` retornar nulo
     * @llmdoc Mantém `0 B` de registro permanente no HIP (`DXCore` / `Seg 0` / `ExistingSysMem`).
     */
    void montar(xrt::device& dispositivo, int grupo, size_t bytes) {
        if (buffer || bytes == 0u || bytes > SIZE_MAX - 65535u) {
            throw std::invalid_argument("SessaoNPUGlimmer15E3: invalid NPU-only B weight BO size");
        }
        capacidade = ((bytes + 65535u) / 65536u) * 65536u;
        buffer = std::make_unique<xrt::bo>(dispositivo, capacidade, xrt::bo::flags::host_only, grupo);
        host = buffer->map<void*>();
        if (!host) {
            buffer.reset();
            capacidade = 0u;
            throw std::runtime_error("SessaoNPUGlimmer15E3: failed to map NPU-only B host_only BO");
        }
    }

    /**
     * Libera o BO XRT `host_only` após quiescência do trabalhador XRT.
     *
     * @return void
     * @llmdoc Idempotente e `noexcept`; não chama `hipHostUnregister` pois o BO já foi desregistrado na montagem.
     */
    void fechar() noexcept {
        buffer.reset();
        host = nullptr;
        capacidade = 0u;
    }

    /**
     * Retém intencionalmente o BO XRT sem destruir quando o contexto XDNA 2 entrou em falha fatal ERT.
     *
     * @return void
     * @llmdoc Evita falha secundária no driver XDNA 2 quando comandos ERT falharam ou expiraram.
     */
    void reter_sem_destruir() noexcept {
        (void)buffer.release();
        host = nullptr;
        capacidade = 0u;
    }
};

/**
 * Carrega um contrato `.e3` de forma portável entre Windows (após `reescrever_e3`) e Linux (resolvendo `<pasta>/<stem>/<arq>`
 * quando o `.e3` ainda traz caminho UNC de empacotamento).
 */
inline cadeia_NPU_E3::ArtefatoE3 carregar_artefato_portavel_g15_E3(
    const std::filesystem::path& pasta_npu,
    const char* nome_e3
) {
    const auto caminho = pasta_npu / nome_e3;
    try {
        return cadeia_NPU_E3::carregar_artefato_E3(caminho);
    } catch (...) {
        // Fallback portável Linux: analisa os metadados E3PROGRAMA e resolve os binários na subpasta irmã <stem>/
        std::ifstream entrada(caminho);
        if (!entrada) throw std::runtime_error("SessaoNPUGlimmer15E3: failed to open " + caminho.string());
        cadeia_NPU_E3::ArtefatoE3 art{};
        int versao = 0, fatia_k = 0;
        std::string modo, passos_l2, bin_str, inst_str, sha_bin, sha_inst;
        size_t bytes_bin = 0, bytes_inst = 0, bytes_ir = 0;
        std::string contrato_host, ir_str, sha_ir;
        cadeia_NPU_E3::exigir_campo_E3(entrada, "E3PROGRAMA"); entrada >> versao;
        cadeia_NPU_E3::exigir_campo_E3(entrada, "modo"); entrada >> std::quoted(modo);
        cadeia_NPU_E3::exigir_campo_E3(entrada, "forma");
        entrada >> art.forma.linhas >> art.forma.reducao >> art.forma.colunas
                >> art.forma.linhas_C >> art.forma.linhas_A >> fatia_k
                >> art.forma.colunas_unidade >> std::quoted(passos_l2);
        cadeia_NPU_E3::exigir_campo_E3(entrada, "fontes"); entrada >> art.fontes;
        cadeia_NPU_E3::exigir_campo_E3(entrada, "xclbin"); entrada >> std::quoted(bin_str) >> bytes_bin >> sha_bin;
        cadeia_NPU_E3::exigir_campo_E3(entrada, "instrucoes"); entrada >> std::quoted(inst_str) >> bytes_inst >> sha_inst;
        if (versao == 2) {
            int qtd_h = 0, h0 = -1, h1 = -1, h2 = -1;
            cadeia_NPU_E3::exigir_campo_E3(entrada, "usos_HOST");
            entrada >> std::quoted(contrato_host) >> qtd_h >> h0 >> h1 >> h2;
            cadeia_NPU_E3::exigir_campo_E3(entrada, "IR_HOST"); entrada >> std::quoted(ir_str) >> bytes_ir >> sha_ir;
        }
        cadeia_NPU_E3::exigir_campo_E3(entrada, "fim");
        art.forma.passos_L2 = (passos_l2 == "r") ? 0 : std::stoi(passos_l2);
        cadeia_NPU_E3::validar_forma(art.forma);
        if (fatia_k != 128) throw std::invalid_argument("SessaoNPUGlimmer15E3: invalid K slice in " + caminho.string());

        auto extrair_nome_base = [](const std::string& s) -> std::string {
            const size_t p1 = s.find_last_of("/\\");
            return (p1 == std::string::npos) ? s : s.substr(p1 + 1u);
        };
        const auto subpasta = caminho.parent_path() / caminho.stem();
        art.binario = cadeia_NPU_E3::ler_arquivo_E3(subpasta / extrair_nome_base(bin_str));
        art.instrucoes = cadeia_NPU_E3::ler_arquivo_E3(subpasta / extrair_nome_base(inst_str));
        return art;
    }
}

/**
 * Codifica `8` pesos `FP32` em um bloco `bfp16ebs8` de `9 B` (`1` expoente compartilhado + `8` mantissas com sinal),
 * aplicando arredondamento IEEE RNE `FP32 -> BF16` e tratando o transporte `mantissa == 128` (`++expoente`) + saturação
 * em `[-128, 127]` exatamente como `codificar_faixa_X_onda576_E3` (nunca invertendo `+128` para `-128`).
 *
 * @param dst destino de `9 B` no BO `B_out` (`indice_B * 9`)
 * @param w8 `8` pesos `FP32` consecutivos da mesma linha `N`
 * @return void
 * @llmdoc Todos os laços possuem `#pragma unroll` com índices constantes, mantendo `0 B/lane` de Scratch.
 */
__device__ __forceinline__ void gravar_bloco8_bfp16_b_g15(
    uint8_t* __restrict__ dst,
    const float (&w8)[8]
) noexcept {
    uint16_t bits[8];
    unsigned expoente = 0u;
    bool invalido = false;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const uint16_t b = f32_para_bf16_g15(w8[e]);
        bits[e] = b;
        const unsigned ex = (b >> 7) & 255u;
        invalido = invalido || (ex == 255u);
        if (ex > expoente) expoente = ex;
    }
    if (invalido) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) dst[i] = 0u;
        return;
    }
    bool transporte = false;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        transporte = transporte || (cadeia_NPU_E3::mantissa_BF16(bits[e], expoente) > 127);
    }
    if (transporte && expoente < 254u) {
        ++expoente;
    }
    dst[0] = static_cast<uint8_t>(expoente);
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int m = cadeia_NPU_E3::mantissa_BF16(bits[e], expoente);
        const int lim = (m < -128) ? -128 : ((m > 127) ? 127 : m);
        dst[e + 1] = static_cast<uint8_t>(static_cast<int8_t>(lim));
    }
}

/**
 * Formata uma sub-matriz `[forma.colunas, forma.reducao]` (`K ∈ {3072, 2048, 512}`) de qualquer um dos `6` formatos
 * residentes do Muse Glimmer 1.5 (`INT8PorCanal`, `Int8Fixo6bPatch`, `BitpackInt8` e `MXFP4` com `δ_W = 0`;
 * `FractionalQ4G256` com arredondamento RNE sem viés para `bfp16ebs8`) diretamente no leiaute físico `bfp16ebs8`
 * (`indice_B`) da NPU XDNA 2.
 *
 * @param mat descritor da matriz residente `[linhas, colunas]`
 * @param B_out buffer mapeado efêmero (`CoarseGrained`) onde gravar o leiaute `bfp16ebs8`
 * @param desl_linha primeira linha `N` da sub-matriz em `mat`
 * @param desl_k primeira coluna `K` da sub-matriz em `mat` (`% 32 == 0`)
 * @param forma geometria física do contrato `.e3` (`forma.reducao % 128 == 0`)
 * @return void
 * @llmdoc Cada thread processa `4` blocos `gk8` consecutivos (`32` pesos de uma linha `col`), decodificando `32` pesos
 *   de uma só vez em `MXFP4` e `FractionalQ4G256` (`(q + offset) * scale` já incorporado no bloco `bfp16ebs8`!) e
 *   aproveitando ambas as metades `w16[0..7]` e `w16[8..15]` em `INT8`, com zero-padding automático e `0 B/lane` de Scratch.
 */
__global__ __launch_bounds__(256, 4)
inline void preparar_B_g15_universal_E3(
    MatrizDensaGlimmer15GPU mat,
    uint8_t* __restrict__ B_out,
    uint32_t desl_linha,
    uint32_t desl_k,
    cadeia_NPU_E3::Forma forma
) {
    p6b_g15::VisaoInt8Fixo6bPatch vis_6b;
    bitpack_int8_lossless::VisaoBitpackInt8 vis_bp;
    mxfp4_delta_e8m0::VisaoDeltaE8M0 vis_delta;
    abrir_visoes_matriz_g15(mat, vis_6b, vis_bp, vis_delta);

    const size_t grupos_k32 = static_cast<size_t>(forma.reducao / 32);
    const size_t total_k32 = static_cast<size_t>(forma.colunas) * grupos_k32;
    const bool eh_mxfp4 = (mat.formato == FormatoMatrizGlimmer15::MXFP4Bloco32 ||
                           mat.formato == FormatoMatrizGlimmer15::MXFP4DeltaE8M0);
    const bool eh_fq4 = (mat.formato == FormatoMatrizGlimmer15::FractionalQ4G256);

    for (size_t item = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         item < total_k32;
         item += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const uint32_t col = static_cast<uint32_t>(item / grupos_k32);
        const uint32_t gk32 = static_cast<uint32_t>(item % grupos_k32);
        const uint32_t gk8_base = gk32 * 4u;
        const uint32_t lin_abs = desl_linha + col;
        const uint32_t k_abs_base = desl_k + gk32 * 32u;

        if (lin_abs >= mat.linhas || k_abs_base >= mat.colunas) {
            #pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) {
                uint8_t* dst = B_out + cadeia_NPU_E3::indice_B(
                    static_cast<int>(col), static_cast<int>(gk8_base + g),
                    forma.reducao, forma.colunas_unidade) * 9u;
                #pragma unroll
                for (int i = 0; i < 9; ++i) dst[i] = 0u;
            }
            continue;
        }

        if (eh_fq4 && ((k_abs_base & 31u) == 0u) && (k_abs_base + 32u <= mat.colunas)) {
            float w32[32];
            decodificar_32_pesos_fq4_f32_g15(mat, lin_abs, k_abs_base, w32);
            #pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) {
                uint8_t* dst = B_out + cadeia_NPU_E3::indice_B(
                    static_cast<int>(col), static_cast<int>(gk8_base + g),
                    forma.reducao, forma.colunas_unidade) * 9u;
                float w8[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    w8[i] = w32[g * 8u + uint32_t(i)];
                }
                gravar_bloco8_bfp16_b_g15(dst, w8);
            }
            continue;
        }

        if (eh_mxfp4 && ((k_abs_base & 31u) == 0u) && (k_abs_base + 32u <= mat.colunas)) {
            const uint64_t idx_elem = uint64_t(lin_abs) * uint64_t(mat.colunas) + uint64_t(k_abs_base);
            const uint64_t idx_grupo32 = idx_elem >> 5;
            const uint8_t cod_e8 = (mat.formato == FormatoMatrizGlimmer15::MXFP4DeltaE8M0)
                ? static_cast<uint8_t>(
                      mxfp4_delta_e8m0::ler_escala_delta_e8m0(vis_delta, static_cast<uint32_t>(idx_grupo32)))
                : mat.escalas_e8m0[idx_grupo32];
            const float esc = e8m0_para_f32_g15(cod_e8);
            const uint4 pk4 = *reinterpret_cast<const uint4*>(mat.dados + (idx_elem >> 1));
            const uint32_t palavras[4] = {pk4.x, pk4.y, pk4.z, pk4.w};

            #pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) {
                uint8_t* dst = B_out + cadeia_NPU_E3::indice_B(
                    static_cast<int>(col), static_cast<int>(gk8_base + g),
                    forma.reducao, forma.colunas_unidade) * 9u;
                float w8[8];
                const uint32_t pw = palavras[g];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    w8[i] = decodificar_nibble_e2m1_g15((pw >> (4 * i)) & 0xFu, esc);
                }
                gravar_bloco8_bfp16_b_g15(dst, w8);
            }
            continue;
        }

        // Em INT8, `escalas_f32` é aplicada no consumo FP32 (mantendo mantissa inteira exata em bfp16ebs8!)
        #pragma unroll
        for (uint32_t metade = 0u; metade < 2u; ++metade) {
            const uint32_t k16 = k_abs_base + metade * 16u;
            uint8_t* dst0 = B_out + cadeia_NPU_E3::indice_B(
                static_cast<int>(col), static_cast<int>(gk8_base + metade * 2u),
                forma.reducao, forma.colunas_unidade) * 9u;
            uint8_t* dst1 = B_out + cadeia_NPU_E3::indice_B(
                static_cast<int>(col), static_cast<int>(gk8_base + metade * 2u + 1u),
                forma.reducao, forma.colunas_unidade) * 9u;
            if (k16 >= mat.colunas) {
                #pragma unroll
                for (int i = 0; i < 9; ++i) {
                    dst0[i] = 0u;
                    dst1[i] = 0u;
                }
            } else {
                float w16[16];
                decodificar_16_pesos_f32_g15(mat, vis_6b, vis_bp, vis_delta, lin_abs, k16 & ~15u, 1.0f, w16);
                float w_lo[8];
                float w_hi[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    w_lo[i] = w16[i];
                    w_hi[i] = w16[8 + i];
                }
                gravar_bloco8_bfp16_b_g15(dst0, w_lo);
                if (k16 + 8u >= mat.colunas) {
                    #pragma unroll
                    for (int i = 0; i < 9; ++i) dst1[i] = 0u;
                } else {
                    gravar_bloco8_bfp16_b_g15(dst1, w_hi);
                }
            }
        }
    }
}

/**
 * Quantiza uma fatia `K` (`3072`, `2048` ou `512`) de `X` BF16 `[m_real, passo_x]` em `A_dst` (`bfp16ebs8`) via
 * `codificar_faixa_X_onda576_E3`, aguardando a liberação do slot em todas as fatias `0 .. F-1` e publicando
 * `seq_a_pronto` em escopo de sistema somente no último CTA entre todas as fatias concorrentes da projeção.
 *
 * @llmdoc Grid: `(40)`, Block: `(256)`, `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 4)
inline void preparar_X_fatia_g15_E3(
    const uint16_t* __restrict__ X,
    uint32_t passo_x,
    uint32_t m_real,
    uint32_t desl_k,
    uint8_t* __restrict__ A_dst,
    CaixaSinalG15E3* __restrict__ caixa,
    uint64_t seq,
    cadeia_NPU_E3::Forma forma,
    uint32_t* __restrict__ erro_npu,
    uint64_t prazo_ciclos,
    uint32_t total_ctas_todas_fatias
) {
    __shared__ alignas(16) uint8_t lds_ondas[8][576];
    __shared__ uint32_t lds_ok;
    __shared__ uint32_t lds_err;

    if (threadIdx.x == 0u) {
        lds_err = 0u;
        uint32_t ok = (__scoped_atomic_load_n(erro_npu, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) == 0u) ? 1u : 0u;
        if (ok && seq > SLOTS_ANEL_A_G15_E3) {
            const uint64_t alvo = seq - SLOTS_ANEL_A_G15_E3;
            const uint64_t t0 = __builtin_readsteadycounter();
            uint64_t a_liv = __scoped_atomic_load_n(&caixa->seq_npu_a_livre, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            while (a_liv < alvo) {
                if (__builtin_readsteadycounter() - t0 > prazo_ciclos ||
                    __scoped_atomic_load_n(erro_npu, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) != 0u) {
                    ok = 0u;
                    break;
                }
                __builtin_amdgcn_s_sleep(8);
                a_liv = __scoped_atomic_load_n(&caixa->seq_npu_a_livre, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            }
            if (!ok) atomicOr(erro_npu, ERRO_NPU_G15_FALHOU);
        }
        lds_ok = ok;
    }
    __syncthreads();

    if (!lds_ok) {
        if (threadIdx.x == 0u) {
            __scoped_atomic_fetch_or(&caixa->erro_preparo, 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
            __threadfence_system();
            const uint32_t feitos =
                __scoped_atomic_fetch_add(&caixa->ctas_preparo, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_SYSTEM) + 1u;
            if (feitos == total_ctas_todas_fatias) {
                __scoped_atomic_store_n(&caixa->ctas_preparo, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
                __threadfence_system();
                __scoped_atomic_store_n(&caixa->seq_a_pronto, ~uint64_t(0), __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
            }
        }
        return;
    }

    const uint32_t err_onda = cadeia_NPU_E3::codificar_faixa_X_onda576_E3(
        X + desl_k, passo_x, m_real, A_dst, forma, 0u, static_cast<uint32_t>(forma.linhas / 16),
        lds_ondas[threadIdx.x >> 5]);
    if (err_onda) {
        atomicOr(&lds_err, err_onda);
        atomicOr(erro_npu, ERRO_NPU_G15_FALHOU);
    }
    __threadfence_system();
    __syncthreads();

    if (threadIdx.x == 0u) {
        if (lds_err) {
            __scoped_atomic_fetch_or(&caixa->erro_preparo, lds_err, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }
        __threadfence_system();
        const uint32_t feitos =
            __scoped_atomic_fetch_add(&caixa->ctas_preparo, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_SYSTEM) + 1u;
        if (feitos == total_ctas_todas_fatias) {
            __scoped_atomic_store_n(&caixa->ctas_preparo, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            const uint32_t ep = __scoped_atomic_load_n(&caixa->erro_preparo, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            __threadfence_system();
            __scoped_atomic_store_n(&caixa->seq_a_pronto, ep ? ~uint64_t(0) : seq,
                                    __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }
    }
}

/**
 * Lê `16 B` (`8` elementos `BF16`) alinhados de um buffer `C` host-mapped da NPU XDNA 2 usando
 * `__builtin_nontemporal_load`, evitando poluir os `32 MiB` de MALL da GPU com saídas transitórias consumidas uma vez.
 *
 * @param ptr_c ponteiro alinhado a `16 B` dentro do BO `C` mapeado (`hipHostRegisterMapped`)
 * @return uint4 pacote de `8` valores `BF16` pronto para `cadeia_NPU_E3::desempacotar_C_u4_em_f32`
 * @throws Não lança (`noexcept`).
 * @llmdoc Usa tipo vetorial nativo `ext_vector_type(4)` exigido pelo intrínseco `__builtin_nontemporal_load` do Clang/HIP.
 */
__device__ __forceinline__ uint4 carregar_c_u4_nontemporal_g15_E3(const uint16_t* ptr_c) noexcept {
    using VecU4C = uint32_t __attribute__((ext_vector_type(4)));
    const VecU4C v = __builtin_nontemporal_load(reinterpret_cast<const VecU4C*>(ptr_c));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

/**
 * Aguarda `seq_c_pronto >= seq` em escopo de sistema, soma `1..8` fatias `C[0..num_fatias-1]` (`BF16` em ladrilhos `8×8`
 * `[M_forma, N_forma]` produzidos pela NPU XDNA 2) em `FP32` com leituras não-temporais (`__builtin_nontemporal_load`),
 * aplica `escala_int8` opcional, grava ou acumula em `Y [m_real, passo_y]` e libera o slot.
 *
 * @param C0 ponteiro GPU da fatia `C[0]`
 * @param C1 ponteiro GPU da fatia `C[1]`
 * @param C2 ponteiro GPU da fatia `C[2]`
 * @param C3 ponteiro GPU da fatia `C[3]`
 * @param C4 ponteiro GPU da fatia `C[4]`
 * @param C5 ponteiro GPU da fatia `C[5]`
 * @param C6 ponteiro GPU da fatia `C[6]`
 * @param C7 ponteiro GPU da fatia `C[7]`
 * @param num_fatias quantidade de fatias `K` ativas (`1..8`)
 * @param n_forma largura física `N` do contrato NPU
 * @param n_validos colunas `N` válidas a publicar em `Y` (`% 8 == 0`)
 * @param escala_int8 escalas por canal opcionais (`nullptr` quando `FractionalQ4G256` / `MXFP4`)
 * @param desl_escala deslocamento inicial em `escala_int8`
 * @param Y `[m_real, passo_y]` BF16 saída em VRAM
 * @param m_real linhas `M` ativas
 * @param passo_y stride BF16 de `Y`
 * @param desl_y coluna inicial em `Y`
 * @param acumular verdadeiro para somar `+=` sobre `Y`
 * @param caixa caixa coerente `CaixaSinalG15E3` do slot
 * @param seq número de sequência esperado em `seq_c_pronto`
 * @param erro_npu flag global coerente de erro NPU
 * @param prazo_ciclos timeout máximo em ciclos constantes da GPU
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(40)` (`N <= 4096`) ou `(120)` (`N > 4096`), Block: `(256)`, leituras vetorizadas não-temporais `16 B`
 *   preservando os `32 MiB` de MALL, acumulação sequencial `0 ULP` e `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 4)
inline void consumir_C_fatias_g15_E3(
    const uint16_t* __restrict__ C0,
    const uint16_t* __restrict__ C1,
    const uint16_t* __restrict__ C2,
    const uint16_t* __restrict__ C3,
    const uint16_t* __restrict__ C4,
    const uint16_t* __restrict__ C5,
    const uint16_t* __restrict__ C6,
    const uint16_t* __restrict__ C7,
    uint32_t num_fatias,
    uint32_t n_forma,
    uint32_t n_validos,
    const float* __restrict__ escala_int8,
    uint32_t desl_escala,
    uint16_t* __restrict__ Y,
    uint32_t m_real,
    uint32_t passo_y,
    uint32_t desl_y,
    bool acumular,
    CaixaSinalG15E3* __restrict__ caixa,
    uint64_t seq,
    uint32_t* __restrict__ erro_npu,
    uint64_t prazo_ciclos
) {
    __shared__ uint32_t lds_ok;
    if (threadIdx.x == 0u) {
        uint32_t ok = (__scoped_atomic_load_n(erro_npu, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) == 0u) ? 1u : 0u;
        if (ok) {
            const uint64_t t0 = __builtin_readsteadycounter();
            uint64_t pronto = __scoped_atomic_load_n(&caixa->seq_c_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            while (pronto < seq) {
                if (__builtin_readsteadycounter() - t0 > prazo_ciclos ||
                    __scoped_atomic_load_n(erro_npu, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) != 0u) {
                    ok = 0u;
                    break;
                }
                __builtin_amdgcn_s_sleep(8);
                pronto = __scoped_atomic_load_n(&caixa->seq_c_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            }
            if (!ok || pronto == ~uint64_t(0) ||
                __scoped_atomic_load_n(&caixa->erro_npu, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) != 0u) {
                ok = 0u;
                atomicOr(erro_npu, ERRO_NPU_G15_FALHOU);
            }
        }
        lds_ok = ok;
    }
    __syncthreads();

    if (lds_ok) {
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        // Processa pacotes de 8 colunas BF16 (uint4) ao longo de [m_real, n_validos]
        const uint16_t* const ptrs_c[MAX_FATIAS_K_G15_E3] = {C0, C1, C2, C3, C4, C5, C6, C7};
        const uint32_t pacotes_n = n_validos >> 3;
        const uint64_t total_pkt = uint64_t(m_real) * uint64_t(pacotes_n);
        const uint64_t passo_grid = uint64_t(gridDim.x) * uint64_t(blockDim.x);

        for (uint64_t pkt = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; pkt < total_pkt; pkt += passo_grid) {
            const uint32_t r = static_cast<uint32_t>(pkt / pacotes_n);
            const uint32_t c8 = static_cast<uint32_t>(pkt % pacotes_n) * 8u;
            const uint64_t off_c =
                (uint64_t(r >> 3) * uint64_t(n_forma >> 3) + uint64_t(c8 >> 3)) * 64ull + uint64_t(r & 7u) * 8ull;

            float soma[8];
            cadeia_NPU_E3::desempacotar_C_u4_em_f32(carregar_c_u4_nontemporal_g15_E3(ptrs_c[0] + off_c), soma);
            #pragma unroll
            for (uint32_t fk = 1u; fk < MAX_FATIAS_K_G15_E3; ++fk) {
                if (num_fatias > fk) {
                    float pk[8];
                    cadeia_NPU_E3::desempacotar_C_u4_em_f32(carregar_c_u4_nontemporal_g15_E3(ptrs_c[fk] + off_c), pk);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) soma[i] += pk[i];
                }
            }

            if (escala_int8 != nullptr) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) soma[i] *= escala_int8[desl_escala + c8 + uint32_t(i)];
            }

            uint16_t* dst = Y + uint64_t(r) * uint64_t(passo_y) + desl_y + c8;
            if (acumular) {
                float ant[8];
                cadeia_NPU_E3::desempacotar_C_u4_em_f32(*reinterpret_cast<const uint4*>(dst), ant);
                #pragma unroll
                for (int i = 0; i < 8; ++i) soma[i] += ant[i];
            }

            uint4 out_u4;
            out_u4.x = empacotar_bf16x2_g15(f32_para_bf16_g15(soma[0]), f32_para_bf16_g15(soma[1]));
            out_u4.y = empacotar_bf16x2_g15(f32_para_bf16_g15(soma[2]), f32_para_bf16_g15(soma[3]));
            out_u4.z = empacotar_bf16x2_g15(f32_para_bf16_g15(soma[4]), f32_para_bf16_g15(soma[5]));
            out_u4.w = empacotar_bf16x2_g15(f32_para_bf16_g15(soma[6]), f32_para_bf16_g15(soma[7]));
            *reinterpret_cast<uint4*>(dst) = out_u4;
        }
    }

    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t feitos =
            __scoped_atomic_fetch_add(&caixa->ctas_consumo, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_SYSTEM) + 1u;
        if (feitos == gridDim.x) {
            __scoped_atomic_store_n(&caixa->ctas_consumo, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            __threadfence_system();
            __scoped_atomic_store_n(&caixa->seq_slot_livre, lds_ok ? seq : ~uint64_t(0),
                                    __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }
    }
}

/**
 * Força o runtime HIP no Windows WDDM (`HAGS = OFF`) a submeter imediatamente ao `dxgkrnl.sys` os pacotes AQL
 * acumulados em user-space na stream `st`, sem bloquear a thread da CPU.
 *
 * @param st stream HIP cujos kernels pendentes devem ser despachados imediatamente
 * @return void
 * @throws std::runtime_error se `hipStreamQuery` reportar falha assíncrona real distinta de `hipSuccess` / `hipErrorNotReady`
 * @llmdoc Impede que `preparar_X_fatia_g15_E3` e as primeiras camadas da onda fiquem retidos no buffer user-space da
 *   `amdhip64.dll` enquanto a fila de hardware da GPU está vazia (`0%` PDH) e o trabalhador XRT aguarda `seq_a_pronto`.
 */
inline void enviar_fluxo_sem_espera_g15(hipStream_t st) {
    if (st == nullptr) return;
    const hipError_t st_q = hipStreamQuery(st);
    if (st_q == hipErrorNotReady) {
        (void)hipGetLastError();
        return;
    }
    if (st_q != hipSuccess) {
        throw std::runtime_error(
            std::string("SessaoNPUGlimmer15E3: hipStreamQuery flush failed: ") + hipGetErrorString(st_q));
    }
}

/**
 * Sessão persistente Zero-Drain Double-Buffered da NPU XDNA 2 para todas as 52 camadas do Muse Glimmer 1.5 (`30B`).
 */
class SessaoNPUGlimmer15E3 {
public:
    SessaoNPUGlimmer15E3() = default;
    SessaoNPUGlimmer15E3(const SessaoNPUGlimmer15E3&) = delete;
    SessaoNPUGlimmer15E3& operator=(const SessaoNPUGlimmer15E3&) = delete;
    ~SessaoNPUGlimmer15E3() { (void)fechar(); }

    /** @return bool verdadeiro quando a sessão NPU está montada e sem aborto. */
    bool ativa() const noexcept { return ativa_ && !abortado_.load(std::memory_order_acquire); }

    /** @return bool verdadeiro se a sessão foi marcada para retenção permanente por falha fatal XRT/ERT. */
    bool retida_por_falha_xrt() const noexcept { return falha_fatal_xrt_.load(std::memory_order_acquire); }

    /** @return uint64_t total de bytes em RAM do host registrados no HIP (`hipHostRegister` + caixas coerentes). */
    uint64_t bytes_mapeados_hip() const noexcept {
        uint64_t total = 0ull;
        for (const auto& arr : A_) for (const auto& b : arr) if (b.registrado) total += uint64_t(b.capacidade);
        for (const auto& arr : C_) for (const auto& b : arr) if (b.registrado) total += uint64_t(b.capacidade);
        for (const auto& arr : C_largo_) for (const auto& b : arr) if (b.registrado) total += uint64_t(b.capacidade);
        if (caixas_ != nullptr) {
            total += uint64_t(TOTAL_CAIXAS_ANEL_G15_E3 * sizeof(CaixaSinalG15E3));
        }
        if (d_erro_npu_ != nullptr) total += uint64_t(sizeof(uint32_t));
        return total;
    }

    /** Relança imediatamente a exceção capturada pelo trabalhador XRT, se houver. */
    void relancar_se_falhou() {
        std::lock_guard<std::mutex> lk(mutex_);
        if (falha_) std::rethrow_exception(falha_);
    }

    /**
     * Valida de forma fail-loud a saúde da sessão NPU XDNA 2 após `hipStreamSynchronize` de uma onda de prefill:
     * aguarda o trabalhador XRT esvaziar a fila e concluir os comandos em voo, relança qualquer exceção `falha_`
     * e verifica `*d_erro_npu_ == 0`, impedindo fallback silencioso para GPU ou retorno HTTP 200 sobre buffers velhos.
     *
     * @return void
     * @throws std::runtime_error falha/timeout XRT, aborto da sessão ou sinalização `ERRO_NPU_G15_FALHOU` na GPU
     */
    void verificar_saude_pos_onda() {
        {
            std::unique_lock<std::mutex> lk(mutex_);
            const bool drenou = cv_ocioso_.wait_for(
                lk, std::chrono::milliseconds(20000),
                [&]() { return abortado_.load(std::memory_order_acquire) || (fila_.empty() && !ocupado_trabalhador_); });
            if (falha_) std::rethrow_exception(falha_);
            if (!drenou) {
                throw std::runtime_error("SessaoNPUGlimmer15E3: timeout draining XDNA 2 worker after prefill wave");
            }
        }
        const uint32_t err_gpu = (d_erro_npu_ != nullptr)
            ? __atomic_load_n(d_erro_npu_, __ATOMIC_ACQUIRE)
            : 0u;
        if (!ativa_ || abortado_.load(std::memory_order_acquire) || err_gpu != 0u) {
            relancar_se_falhou();
            throw std::runtime_error(
                "SessaoNPUGlimmer15E3: XDNA 2 NPU prefill failed (erro_gpu=" + std::to_string(err_gpu) + ")");
        }
    }

    /** @return const OrcamentoNPUG15& orçamento de BOs ativo para a RAM física do host. */
    const OrcamentoNPUG15& orcamento() const noexcept { return orcamento_; }

    /**
     * Retorna o deslocamento inicial de canal em `qkv_gate [8704, 6656]` calculado pela NPU (`attn_gate` em `4096`).
     *
     * @return uint32_t deslocamento fixo `4096u` (`[4096 .. 4096 + n_npu_qkv)`)
     * @llmdoc Elimina números mágicos no executor ao sobrepor `attn_gate` na NPU com `QKV + RoPE + FlashAttention` na GPU.
     */
    constexpr uint32_t desl_canal_qkv_npu() const noexcept { return DESL_CANAL_QKV_NPU_G15_E3; }

    /**
     * Informa se a camada `c` possui `attn_gate` (`qkv_gate [4096 .. 4096 + n_npu)`) pré-formatada na NPU.
     * @param c índice da camada (`0..51`)
     * @return bool verdadeiro se os BOs `B_qkv_` da camada `c` estão prontos
     * @llmdoc Exige `2` BOs `FORMA_M2048_K3072_N4096` fora de `--eco-mode` ou `4` BOs `N=2048` em `--eco-mode`.
     */
    bool tem_lookahead_qkv(uint32_t c) const noexcept {
        if (!ativa() || c >= orcamento_.camadas_lookahead_qkv) return false;
        const uint32_t nf = orcamento_.usar_k3072_largo ? 2u : 4u;
        for (uint32_t fk = 0u; fk < nf; ++fk) {
            if (!B_qkv_[c][fk].ativo()) return false;
        }
        return true;
    }

    /**
     * Retorna a quantidade de canais `N` (`4.096` fora de eco ou `2.048` em `--eco-mode`) de `attn_gate` calculados na NPU.
     * @param c índice da camada (`0..51`)
     * @return uint32_t canais `[4096 .. 4096 + n_npu)` de `qkv_gate`
     * @llmdoc Em contratos `N = 4.096`, cobre `100%` de `attn_gate [4096..8192)` na XDNA 2.
     */
    uint32_t canais_lookahead_qkv(uint32_t c) const noexcept {
        if (!tem_lookahead_qkv(c)) return 0u;
        return orcamento_.usar_k3072_largo ? 4096u : 2048u;
    }

    /**
     * Retorna a largura `K` (`6.144` fora de eco ou `6.656` em `--eco-mode`) de `attn_gate` reduzida na NPU.
     * @param c índice da camada (`0..51`)
     * @return uint32_t largura `K` processada na NPU
     * @llmdoc Quando `< 6656`, a GPU calcula a cauda `K = [6144..6656)` em paralelo antes da soma de `consumir_ticket`.
     */
    uint32_t reducao_k_lookahead_qkv(uint32_t c) const noexcept {
        if (!tem_lookahead_qkv(c)) return 0u;
        return orcamento_.usar_k3072_largo ? 6144u : 6656u;
    }

    /**
     * Informa se a camada `c` possui `o_proj` (`6.656` canais completos em `--eco-mode`) pré-formatada na NPU.
     *
     * @param c índice da camada (`0..51`)
     * @return bool verdadeiro quando os `3` sub-bancos (`4096 + 2048 + 512`) de `--eco-mode` estão prontos na camada `c`
     */
    bool tem_oproj(uint32_t c) const noexcept {
        if (!ativa() || !orcamento_.modo_eco || c >= orcamento_.camadas_oproj) return false;
        return B_oproj_4096_[c][0].ativo() && B_oproj_4096_[c][1].ativo() &&
               B_oproj_2048_[c][0].ativo() && B_oproj_2048_[c][1].ativo() &&
               B_oproj_cauda_eco_[c][0].ativo() && B_oproj_cauda_eco_[c][1].ativo();
    }

    /**
     * Retorna a largura `N` (`16.384`, `8.192` ou `4.096` fora de eco; `2.048` em `--eco-mode`) de cada tíquete de `gate_up`.
     * @return uint32_t canais por tíquete `N` de `gate_up`
     * @llmdoc Fora de `--eco-mode` `gate_up` despacha `1` único tíquete largo (`fg == 0 -> desl_y == 0`); em `--eco-mode`
     *   posiciona `desl_y = fg * 2048`.
     */
    uint32_t largura_faixa_ffn_gate_up() const noexcept {
        if (orcamento_.usar_k3072_largo) {
            const uint32_t larg = largura_n_gate_up_orcamento_g15(orcamento_);
            return (larg > 0u) ? larg : 4096u;
        }
        return 2048u;
    }

    /**
     * Informa se a camada `c` possui `gate_up` pré-formatada na NPU.
     * @param c índice da camada (`0..51`)
     * @return bool verdadeiro se `B_gate_up_[c][0]` está completo
     * @llmdoc Valida as `2` fatias `K = 3072` fora de `--eco-mode` ou as `4` fatias (`3×K2048 + K512`) em `--eco-mode`.
     */
    bool tem_ffn_gate_up(uint32_t c) const noexcept {
        if (!ativa() || c >= orcamento_.camadas_ffn_gate_up || orcamento_.faixas_ffn_gate_up == 0u) return false;
        const uint32_t nf = orcamento_.usar_k3072_largo ? 2u : 4u;
        for (uint32_t fk = 0u; fk < nf; ++fk) {
            if (!B_gate_up_[c][0][fk].ativo()) return false;
        }
        return true;
    }

    /**
     * Retorna a quantidade de tíquetes `N` (`1` tíquete largo fora de eco, ou `1..3` faixas `N=2048` em `--eco-mode`)
     * pré-formatados para `gate_up` na camada `c`.
     * @param c índice da camada (`0..51`)
     * @return uint32_t `1` fora de `--eco-mode` (`N = 16384 / 8192 / 4096`), `3` ou `1` em `--eco-mode`, ou `0`
     * @llmdoc Mantém o contrato `canais_ffn_gate_up(c) == faixas_ffn_gate_up_camada(c) * largura_faixa_ffn_gate_up()`.
     */
    uint32_t faixas_ffn_gate_up_camada(uint32_t c) const noexcept {
        if (!tem_ffn_gate_up(c)) return 0u;
        if (orcamento_.usar_k3072_largo) return 1u;
        const uint32_t lim = std::min<uint32_t>(orcamento_.faixas_ffn_gate_up, MAX_FAIXAS_N_GRUPO_G15_E3);
        uint32_t n = 0u;
        while (n < lim) {
            bool ok = true;
            for (uint32_t fk = 0u; fk < 4u; ++fk) {
                if (!B_gate_up_[c][n][fk].ativo()) { ok = false; break; }
            }
            if (!ok) break;
            ++n;
        }
        return n;
    }

    /**
     * Retorna o total de canais `N` (`16.384`, `8.192` ou `4.096` fora de eco; `2.048 .. 6.144` em eco) de `gate_up`
     * processados pela NPU na camada `c`.
     * @param c índice da camada (`0..51`)
     * @return uint32_t quantidade de canais iniciais `[0 .. n_npu)` calculados na NPU
     * @llmdoc Produto `faixas_ffn_gate_up_camada(c) * largura_faixa_ffn_gate_up()`.
     */
    uint32_t canais_ffn_gate_up(uint32_t c) const noexcept {
        return faixas_ffn_gate_up_camada(c) * largura_faixa_ffn_gate_up();
    }

    /**
     * Retorna a largura `K` (`6.144` fora de eco ou `6.656` em `--eco-mode`) de `gate_up` reduzida na NPU.
     * @param c índice da camada (`0..51`)
     * @return uint32_t largura `K` processada na NPU
     * @llmdoc Quando `< 6656`, a GPU calcula a cauda `K = [6144..6656)` em `[0 .. n_npu)` antes de `consumir_ticket`.
     */
    uint32_t reducao_k_ffn_gate_up(uint32_t c) const noexcept {
        if (!tem_ffn_gate_up(c)) return 0u;
        return orcamento_.usar_k3072_largo ? 6144u : 6656u;
    }

    /**
     * Informa se a camada `c` possui fatia `N = 4096` (`2..4` fatias `K = 3072` fora de eco ou `2..6` fatias `K = 2048` em eco)
     * de `down_proj` pré-formatada na NPU.
     * @param c índice da camada (`0..51`)
     * @return bool verdadeiro se ao menos `2` fatias `K` de `B_down_4096_[c]` estão prontas
     */
    bool tem_ffn_down(uint32_t c) const noexcept {
        return ativa() && c < orcamento_.camadas_ffn_down && orcamento_.fatias_k_ffn_down >= 2u &&
               B_down_4096_[c][0].ativo() && B_down_4096_[c][1].ativo();
    }

    /**
     * Retorna a quantidade de fatias `K` (`3072` fora de eco, `2048` em eco) pré-formatadas para `down_proj` na camada `c`.
     * @param c índice da camada (`0..51`)
     * @return uint32_t `4` (`K = 12.288` fora de eco) ou `6` (`K = 12.288` em `--eco-mode`) em `>= 112 GiB`, `2` em `80..112 GiB` eco, ou `0`
     */
    uint32_t fatias_k_ffn_down_camada(uint32_t c) const noexcept {
        if (!tem_ffn_down(c)) return 0u;
        const uint32_t lim = std::min<uint32_t>(orcamento_.fatias_k_ffn_down, MAX_FATIAS_K_G15_E3);
        uint32_t n = 0u;
        while (n < lim && B_down_4096_[c][n].ativo()) ++n;
        return (n >= 2u) ? n : 0u;
    }

    /**
     * Retorna a largura `K` (`6.144 .. 12.288` fora de eco ou `4.096 .. 16.384` em eco) de `down_proj` reduzida na NPU
     * para as linhas `[0..4096)` da camada `c`.
     * @param c índice da camada (`0..51`)
     * @return uint32_t largura `K` processada na NPU (`fatias_k * 3072u` fora de eco, `fatias_k * 2048u` em `--eco-mode`)
     */
    uint32_t reducao_k_ffn_down(uint32_t c) const noexcept {
        const uint32_t passo_k = orcamento_.usar_k3072_largo ? 3072u : 2048u;
        return fatias_k_ffn_down_camada(c) * passo_k;
    }

    /**
     * Monta o contexto XRT universal de 8 colunas, confirma `Turbo`, dimensiona o orçamento dinâmico de BOs pela RAM
     * física do host e pré-formata em lote os pesos das 52 camadas em RAM `host_only` (`0 B` de VRAM retida).
     */
    void montar(
        const std::filesystem::path& pasta_npu,
        const std::array<PesosCamadaNPUG15, dimensoes_glimmer15::CAMADAS>& camadas,
        uint64_t mascara_camadas,
        bool modo_eco
    ) {
        if (ativa_) return;

        std::array<cadeia_NPU_E3::ArtefatoE3, NUM_FORMAS_G15_E3> arts{};
        for (size_t i = 0u; i < NUM_FORMAS_G15_E3; ++i) {
            const auto& d = CONTRATOS_G15_E3[i];
            arts[i] = carregar_artefato_portavel_g15_E3(pasta_npu, d.arquivo);
            if (arts[i].forma.linhas != d.m || arts[i].forma.reducao != d.k ||
                arts[i].forma.colunas != d.n || arts[i].forma.colunas_unidade != 128) {
                throw std::runtime_error(std::string("SessaoNPUGlimmer15E3: shape mismatch in ") + d.arquivo);
            }
            if (arts[i].instrucoes.empty() || (arts[i].instrucoes.size() % 4u) != 0u) {
                throw std::runtime_error(std::string("SessaoNPUGlimmer15E3: invalid instruction stream in ") + d.arquivo);
            }
            formas_[i] = arts[i].forma;
        }
        const auto& bin_ref = arts[0].binario;
        for (size_t i = 1u; i < NUM_FORMAS_G15_E3; ++i) {
            if (arts[i].binario != bin_ref) {
                throw std::runtime_error("SessaoNPUGlimmer15E3: all 7 _lr_urtp contracts must share the single universal .xclbin");
            }
        }
        for (size_t i = 0u; i < NUM_FORMAS_G15_E3; ++i) {
            for (size_t j = i + 1u; j < NUM_FORMAS_G15_E3; ++j) {
                if (formas_[i].linhas == formas_[j].linhas && formas_[i].reducao == formas_[j].reducao) {
                    if (formas_[i].linhas_C != formas_[j].linhas_C || formas_[i].linhas_A != formas_[j].linhas_A) {
                        throw std::runtime_error("SessaoNPUGlimmer15E3: incompatible A tiling across same-(M,K) contracts");
                    }
                }
            }
        }

        uint64_t ram_orcamento_bytes = topologia_wgp::ram_fisica_host_bytes();
        uint64_t teto_explicito_bytes = 0ull;
        const double teto_ram_escopo_gb = cadeia_NPU_E3::orcamento_ram_gb_ativo_E3();
        if (teto_ram_escopo_gb > 0.0) {
            const double bytes_teto = teto_ram_escopo_gb * double(1ull << 30);
            teto_explicito_bytes = static_cast<uint64_t>(bytes_teto);
            if (bytes_teto < double(ram_orcamento_bytes)) {
                ram_orcamento_bytes = teto_explicito_bytes;
            }
        }
        const bool multi_residente = cadeia_NPU_E3::multi_residente_ativo_E3(false);
        const uint64_t ram_livre_bytes = consultar_ram_livre_host_bytes_g15_e3();
        orcamento_ = calcular_orcamento_bo_npu_g15(
            ram_orcamento_bytes, modo_eco, teto_explicito_bytes, multi_residente, ram_livre_bytes);
        if (orcamento_.camadas_lookahead_qkv == 0u && orcamento_.camadas_oproj == 0u &&
            orcamento_.camadas_ffn_gate_up == 0u && orcamento_.camadas_ffn_down == 0u) {
            throw std::runtime_error(
                "SessaoNPUGlimmer15E3: host RAM budget cannot fit at least 1 formatted layer on XDNA 2 NPU");
        }

        dispositivo_ = std::make_unique<xrt::device>(0);
        cadeia_NPU_E3::exigir_energia_maxima_E3(*dispositivo_, /*pular_turbo=*/modo_eco);

        binario_ = std::make_unique<xrt::xclbin>(
            std::string_view(reinterpret_cast<const char*>(bin_ref.data()), bin_ref.size()));
        const auto krns = binario_->get_kernels();
        if (krns.size() != 1u) {
            throw std::runtime_error("SessaoNPUGlimmer15E3: universal .xclbin must expose exactly one kernel");
        }
        const auto n_args = krns[0].get_args().size();
        if (n_args != 6u && n_args != 8u) {
            throw std::runtime_error("SessaoNPUGlimmer15E3: unsupported XRT kernel ABI argument count");
        }
        quantidade_argumentos_ = static_cast<uint32_t>(n_args);
        dispositivo_->register_xclbin(*binario_);
        const auto qos = cadeia_NPU_E3::selecionar_qos_hw_context_E3<xrt::hw_context::cfg_param_type>(multi_residente);
        contexto_ = std::make_unique<xrt::hw_context>(*dispositivo_, binario_->get_uuid(), qos);
        kernel_ = std::make_unique<xrt::kernel>(*contexto_, krns[0].get_name());

        const int grp_inst = kernel_->group_id(1);
        const int grp_a = kernel_->group_id(3);
        const int grp_b = kernel_->group_id(4);
        const int grp_c = kernel_->group_id(5);

        for (size_t i = 0u; i < NUM_FORMAS_G15_E3; ++i) {
            inst_bo_[i] = std::make_unique<xrt::bo>(*dispositivo_, arts[i].instrucoes.size(), XCL_BO_FLAGS_CACHEABLE, grp_inst);
            std::memcpy(inst_bo_[i]->map<void*>(), arts[i].instrucoes.data(), arts[i].instrucoes.size());
            inst_bo_[i]->sync(XCL_BO_SYNC_BO_TO_DEVICE, arts[i].instrucoes.size(), 0u);
            ninstr_[i] = static_cast<uint32_t>(arts[i].instrucoes.size() / 4u);
        }
        for (size_t r = 0u; r < runs_.size(); ++r) {
            runs_[r] = std::make_unique<xrt::run>(*kernel_);
            runs_[r]->set_arg(0, uint64_t{3});
        }

        // Aloca apenas as fatias K e slots C efetivamente exigidos pelo orçamento ativo:
        // - Fora de `--eco-mode`: A_ (8 slots x 2..4 fatias K=3072 = 108..216 MiB), C_ (6 slots x 2..4 fatias N=4096 = 192..384 MiB)
        //   e C_largo_ dedicado (4 slots x 2 fatias N=16384/8192 = 512/256 MiB apenas quando largura_gate_up > 4096).
        // - Em `--eco-mode`: A_ (8 slots x 4..6 fatias K=2048/512) e C_ (16 slots x 4..6 fatias N<=4096), C_largo_ = 0 B.
        const uint32_t max_fatias_anel = max_fatias_anel_orcamento_g15(orcamento_);
        slots_c_ativos_ = slots_c_anel_orcamento_g15(orcamento_);
        const uint32_t slots_c_largo = slots_c_largo_orcamento_g15(orcamento_);
        const size_t bytes_c_n4096 = BYTES_MAX_C_SLOT_G15_E3;

        if (orcamento_.usar_k3072_largo) {
            const size_t bytes_a_k3072 = BYTES_MAX_A_SLOT_G15_E3;
            for (uint32_t s = 0u; s < SLOTS_ANEL_A_G15_E3; ++s) {
                for (uint32_t f = 0u; f < max_fatias_anel; ++f) {
                    A_[f][s].montar(*dispositivo_, grp_a, bytes_a_k3072);
                }
            }
            if (slots_c_largo > 0u) {
                const uint32_t larg_gu = largura_n_gate_up_orcamento_g15(orcamento_);
                const size_t bytes_c_largo_fatia = size_t(M_MAX_SLOT_G15_E3) * size_t(larg_gu) * 2u;
                for (uint32_t s = 0u; s < slots_c_largo; ++s) {
                    for (uint32_t f = 0u; f < FATIAS_K_C_LARGO_G15_E3; ++f) {
                        C_largo_[f][s].montar(*dispositivo_, grp_c, bytes_c_largo_fatia);
                    }
                }
            }
        } else {
            const size_t bytes_a_k2048 = size_t(M_MAX_SLOT_G15_E3) * size_t(2048u / 8u) * 9u;
            const size_t bytes_a_k512  = size_t(M_MAX_SLOT_G15_E3) * size_t(512u / 8u) * 9u;
            const uint32_t lim_fk_anel = (orcamento_.camadas_ffn_down > 0u)
                ? std::min<uint32_t>(orcamento_.fatias_k_ffn_down, MAX_FATIAS_K_G15_E3)
                : 0u;
            const size_t bytes_a_f3 = (lim_fk_anel >= 4u) ? bytes_a_k2048 : bytes_a_k512;
            for (uint32_t s = 0u; s < SLOTS_ANEL_A_G15_E3; ++s) {
                for (uint32_t f = 0u; f < 3u; ++f) A_[f][s].montar(*dispositivo_, grp_a, bytes_a_k2048);
                if (max_fatias_anel >= 4u) {
                    A_[3][s].montar(*dispositivo_, grp_a, bytes_a_f3);
                }
                for (uint32_t f = 4u; f < max_fatias_anel; ++f) {
                    A_[f][s].montar(*dispositivo_, grp_a, bytes_a_k2048);
                }
            }
        }
        for (uint32_t s = 0u; s < slots_c_ativos_; ++s) {
            for (uint32_t f = 0u; f < max_fatias_anel; ++f) {
                C_[f][s].montar(*dispositivo_, grp_c, bytes_c_n4096);
            }
        }

        constexpr size_t TOTAL_CAIXAS_ANEL = size_t(TOTAL_CAIXAS_ANEL_G15_E3);
        if (hipHostMalloc(reinterpret_cast<void**>(&caixas_), TOTAL_CAIXAS_ANEL * sizeof(CaixaSinalG15E3),
                          hipHostMallocCoherent) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&d_erro_npu_), sizeof(uint32_t),
                          hipHostMallocCoherent | hipHostMallocMapped) != hipSuccess) {
            throw std::runtime_error("SessaoNPUGlimmer15E3: coherent hipHostMalloc failed");
        }
        std::memset(caixas_, 0, TOTAL_CAIXAS_ANEL * sizeof(CaixaSinalG15E3));
        caixas_a_ = caixas_;
        caixas_c_ = caixas_ + SLOTS_ANEL_A_G15_E3;
        caixas_c_largo_ = caixas_c_ + SLOTS_ANEL_G15_E3;
        *d_erro_npu_ = 0u;

        hipStream_t st_fmt = nullptr;
        if (hipStreamCreateWithFlags(&st_fmt, hipStreamNonBlocking) != hipSuccess) {
            throw std::runtime_error("SessaoNPUGlimmer15E3: hipStreamCreateWithFlags failed");
        }

        std::vector<PedidoFormatarB_> pedidos;
        for (uint32_t c = 0u; c < uint32_t(dimensoes_glimmer15::CAMADAS); ++c) {
            if (((mascara_camadas >> c) & 1ull) == 0ull) continue;
            const auto& L = camadas[c];
            // 1) Overlap attn_gate (`qkv_gate [4096..8192)`): 2 x K3072_N4096 fora de eco, ou N=2048 x K=6656 em eco-mode
            if (c < orcamento_.camadas_lookahead_qkv && L.qkv_gate.pronta()) {
                esc_qkv_[c] = eh_formato_int8_(L.qkv_gate) ? L.qkv_gate.escalas_f32 : nullptr;
                if (orcamento_.usar_k3072_largo) {
                    for (uint32_t fk = 0u; fk < 2u; ++fk) {
                        pedidos.push_back({&B_qkv_[c][fk], &L.qkv_gate, DESL_CANAL_QKV_NPU_G15_E3, fk * 3072u,
                                           FORMA_M2048_K3072_N4096});
                    }
                } else {
                    for (uint32_t fk = 0u; fk < 3u; ++fk) {
                        pedidos.push_back({&B_qkv_[c][fk], &L.qkv_gate, DESL_CANAL_QKV_NPU_G15_E3, fk * 2048u,
                                           FORMA_M2048_K2048_N2048});
                    }
                    pedidos.push_back({&B_qkv_[c][3], &L.qkv_gate, DESL_CANAL_QKV_NPU_G15_E3, 6144u,
                                       FORMA_M2048_K512_N2048});
                }
            }
            // 2) Saída de atenção o_proj (K=4096 = 2*2048): 4096+2048+512 (100% dos 6656 canais) em --eco-mode
            if (c < orcamento_.camadas_oproj && L.o_proj.pronta()) {
                esc_oproj_[c] = eh_formato_int8_(L.o_proj) ? L.o_proj.escalas_f32 : nullptr;
                if (modo_eco) {
                    for (uint32_t fk = 0u; fk < 2u; ++fk) {
                        pedidos.push_back({&B_oproj_4096_[c][fk], &L.o_proj, 0u, fk * 2048u, FORMA_M2048_K2048_N4096});
                        pedidos.push_back({&B_oproj_2048_[c][fk], &L.o_proj, 4096u, fk * 2048u, FORMA_M2048_K2048_N2048});
                        pedidos.push_back({&B_oproj_cauda_eco_[c][fk], &L.o_proj, 6144u, fk * 2048u, FORMA_M2048_K2048_N1024});
                    }
                }
            }
            // 3) FFN SwiGLU gate_up: 1 contrato largo 2 x K3072_N(16384/8192/4096) fora de eco, ou 1..3 faixas N=2048 x K=6656 em eco-mode
            if (c < orcamento_.camadas_ffn_gate_up && L.gate_up.pronta() && orcamento_.faixas_ffn_gate_up > 0u) {
                esc_gate_up_[c] = eh_formato_int8_(L.gate_up) ? L.gate_up.escalas_f32 : nullptr;
                if (orcamento_.usar_k3072_largo) {
                    const uint32_t larg_gu = largura_n_gate_up_orcamento_g15(orcamento_);
                    const uint8_t forma_gu = forma_gate_up_k3072_g15(larg_gu);
                    for (uint32_t fk = 0u; fk < 2u; ++fk) {
                        pedidos.push_back({&B_gate_up_[c][0][fk], &L.gate_up, 0u, fk * 3072u, forma_gu});
                    }
                } else {
                    const uint32_t lim_fx = std::min<uint32_t>(orcamento_.faixas_ffn_gate_up, MAX_FAIXAS_N_GRUPO_G15_E3);
                    for (uint32_t fx = 0u; fx < lim_fx; ++fx) {
                        const uint32_t desl_n = fx * 2048u;
                        for (uint32_t fk = 0u; fk < 3u; ++fk) {
                            pedidos.push_back(
                                {&B_gate_up_[c][fx][fk], &L.gate_up, desl_n, fk * 2048u, FORMA_M2048_K2048_N2048});
                        }
                        pedidos.push_back({&B_gate_up_[c][fx][3], &L.gate_up, desl_n, 6144u, FORMA_M2048_K512_N2048});
                    }
                }
            }
            // 4) FFN SwiGLU down_proj (K=19968): 4 fatias K=3072 (K=12288) fora de eco ou até 6 fatias K=2048 em eco x N=4096 na NPU
            if (c < orcamento_.camadas_ffn_down && L.down.pronta()) {
                esc_down_[c] = eh_formato_int8_(L.down) ? L.down.escalas_f32 : nullptr;
                const uint32_t lim_fk = std::min<uint32_t>(orcamento_.fatias_k_ffn_down, MAX_FATIAS_K_G15_E3);
                const uint8_t forma_dn = orcamento_.usar_k3072_largo ? FORMA_M2048_K3072_N4096 : FORMA_M2048_K2048_N4096;
                const uint32_t passo_k_dn = orcamento_.usar_k3072_largo ? 3072u : 2048u;
                for (uint32_t fk = 0u; fk < lim_fk; ++fk) {
                    pedidos.push_back({&B_down_4096_[c][fk], &L.down, 0u, fk * passo_k_dn, forma_dn});
                }
            }
        }

        if (pedidos.empty()) {
            (void)hipStreamDestroy(st_fmt);
            throw std::runtime_error(
                "SessaoNPUGlimmer15E3: zero XDNA 2 NPU weight slices matched active RAM budget and layer mask");
        }

        try {
            formatar_lote_b_(pedidos, grp_b, st_fmt);
        } catch (...) {
            (void)hipStreamDestroy(st_fmt);
            throw;
        }
        (void)hipStreamDestroy(st_fmt);

        parar_ = false;
        abortado_.store(false, std::memory_order_release);
        trabalhador_ = std::thread([this]() { laco_trabalhador_(); });
        ativa_ = true;
    }

    /**
     * Despacha `attn_gate` (`qkv_gate [4096 .. 4096 + n_npu)`) da camada `c` na NPU XDNA 2
     * (`[4096..8192, 0..6144)` com `2 × FORMA_M2048_K3072_N4096` fora de `--eco-mode`, ou `[4096..6144, 0..6656)` em
     * `--eco-mode`), permitindo sobreposição `100%` paralela com `Q + KV + RoPE + FlashAttention` na GPU.
     */
    TicketNPUG15 enfileirar_lookahead_qkv(
        uint32_t c,
        const uint16_t* x_onda,
        uint32_t passo_x,
        uint32_t m_onda,
        hipStream_t st,
        bool ao_lado = false,
        bool despachar_wddm = false
    ) {
        if (orcamento_.usar_k3072_largo) {
            std::array<uint8_t, MAX_FATIAS_K_G15_E3> f_idx = {
                FORMA_M2048_K3072_N4096, FORMA_M2048_K3072_N4096, 0u, 0u, 0u, 0u, 0u, 0u
            };
            std::array<uint32_t, MAX_FATIAS_K_G15_E3> d_k = {0u, 3072u, 0u, 0u, 0u, 0u, 0u, 0u};
            std::array<xrt::bo*, MAX_FATIAS_K_G15_E3> bos = {
                B_qkv_[c][0].get(), B_qkv_[c][1].get(), nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr
            };
            return enfileirar_fatias_(
                2u, f_idx, d_k, bos, 4096u, DESL_CANAL_QKV_NPU_G15_E3, esc_qkv_[c],
                x_onda, passo_x, m_onda, st, ao_lado, despachar_wddm);
        }
        std::array<uint8_t, MAX_FATIAS_K_G15_E3> f_idx = {
            FORMA_M2048_K2048_N2048, FORMA_M2048_K2048_N2048, FORMA_M2048_K2048_N2048, FORMA_M2048_K512_N2048,
            0u, 0u, 0u, 0u
        };
        std::array<uint32_t, MAX_FATIAS_K_G15_E3> d_k = {0u, 2048u, 4096u, 6144u, 0u, 0u, 0u, 0u};
        std::array<xrt::bo*, MAX_FATIAS_K_G15_E3> bos = {
            B_qkv_[c][0].get(), B_qkv_[c][1].get(), B_qkv_[c][2].get(), B_qkv_[c][3].get(),
            nullptr, nullptr, nullptr, nullptr
        };
        return enfileirar_fatias_(
            4u, f_idx, d_k, bos, 2048u, DESL_CANAL_QKV_NPU_G15_E3, esc_qkv_[c],
            x_onda, passo_x, m_onda, st, ao_lado, despachar_wddm);
    }

    /**
     * Despacha `100%` dos `6.656` canais de `o_proj` (`4096 + 2048 + 512`) em `--eco-mode` usando uma única quantização
     * `preparar_X_fatia_g15_E3` compartilhada pelas `3` faixas `N` na NPU XDNA 2.
     *
     * @param c índice da camada (`0..51`)
     * @param attn_onda `[m_onda, passo_x]` BF16 saída da atenção
     * @param passo_x stride em elementos BF16 de `attn_onda`
     * @param m_onda quantidade `M` de tokens da onda (`<= 2048`)
     * @param st stream HIP
     * @param ao_lado reservado para compatibilidade de chamada
     * @param despachar_wddm verdadeiro para forçar flush imediato WDDM (`enviar_fluxo_sem_espera_g15`) antes dos GEMMs GPU
     * @return GrupoTicketsNPUG15 `3` tíquetes correspondentes a `[0..4096)`, `[4096..6144)` e `[6144..6656)`
     */
    GrupoTicketsNPUG15 enfileirar_oproj_eco_completo(
        uint32_t c,
        const uint16_t* attn_onda,
        uint32_t passo_x,
        uint32_t m_onda,
        hipStream_t st,
        bool ao_lado = false,
        bool despachar_wddm = false
    ) {
        std::array<uint32_t, MAX_FATIAS_K_G15_E3> d_k = {0u, 2048u, 0u, 0u, 0u, 0u, 0u, 0u};
        std::array<DescritorFaixaNG15_, MAX_FAIXAS_N_GRUPO_G15_E3> faixas{};
        faixas[0] = {
            {FORMA_M2048_K2048_N4096, FORMA_M2048_K2048_N4096, 0u, 0u, 0u, 0u, 0u, 0u},
            {B_oproj_4096_[c][0].get(), B_oproj_4096_[c][1].get(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},
            4096u, 0u
        };
        faixas[1] = {
            {FORMA_M2048_K2048_N2048, FORMA_M2048_K2048_N2048, 0u, 0u, 0u, 0u, 0u, 0u},
            {B_oproj_2048_[c][0].get(), B_oproj_2048_[c][1].get(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},
            2048u, 4096u
        };
        faixas[2] = {
            {FORMA_M2048_K2048_N1024, FORMA_M2048_K2048_N1024, 0u, 0u, 0u, 0u, 0u, 0u},
            {B_oproj_cauda_eco_[c][0].get(), B_oproj_cauda_eco_[c][1].get(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},
            512u, 6144u
        };
        return enfileirar_grupo_faixas_n_(
            3u, 2u, d_k, faixas, esc_oproj_[c], attn_onda, passo_x, m_onda, st, ao_lado, despachar_wddm);
    }

    /**
     * Despacha `1` tíquete largo (`N = 16.384`, `8.192` ou `4.096` × `K = [0..6144)` com `2 × FORMA_M2048_K3072_N*` fora
     * de `--eco-mode`) ou `1..3` faixas `N = 2.048` (`[0..6144)` × `K = [0..6656)` em `--eco-mode`) de `gate_up` na NPU
     * reutilizando uma única quantização `A` de `h_ffn`.
     *
     * @param c índice da camada (`0..51`)
     * @param h_ffn `[m_onda, passo_x]` BF16 saída de `pre_feedforward_layernorm`
     * @param passo_x stride em elementos BF16 de `h_ffn`
     * @param m_onda quantidade `M` de tokens da onda (`<= 2048`)
     * @param st stream HIP
     * @param ao_lado reservado para compatibilidade de chamada
     * @param despachar_wddm verdadeiro para forçar flush imediato WDDM (`enviar_fluxo_sem_espera_g15`) antes dos GEMMs GPU
     * @return GrupoTicketsNPUG15 `1` tíquete largo fora de `--eco-mode` ou `1..3` tíquetes em `--eco-mode`
     */
    GrupoTicketsNPUG15 enfileirar_ffn_gate_up_grupo(
        uint32_t c,
        const uint16_t* h_ffn,
        uint32_t passo_x,
        uint32_t m_onda,
        hipStream_t st,
        bool ao_lado = false,
        bool despachar_wddm = false
    ) {
        std::array<DescritorFaixaNG15_, MAX_FAIXAS_N_GRUPO_G15_E3> faixas{};
        if (orcamento_.usar_k3072_largo) {
            const uint32_t larg_gu = largura_faixa_ffn_gate_up();
            const uint8_t forma_gu = forma_gate_up_k3072_g15(larg_gu);
            std::array<uint32_t, MAX_FATIAS_K_G15_E3> d_k = {0u, 3072u, 0u, 0u, 0u, 0u, 0u, 0u};
            faixas[0] = {
                {forma_gu, forma_gu, 0u, 0u, 0u, 0u, 0u, 0u},
                {B_gate_up_[c][0][0].get(), B_gate_up_[c][0][1].get(), nullptr,
                 nullptr, nullptr, nullptr, nullptr, nullptr},
                larg_gu, 0u
            };
            return enfileirar_grupo_faixas_n_(
                1u, 2u, d_k, faixas, esc_gate_up_[c], h_ffn, passo_x, m_onda, st, ao_lado, despachar_wddm);
        }
        const uint32_t n_faixas = faixas_ffn_gate_up_camada(c);
        std::array<uint32_t, MAX_FATIAS_K_G15_E3> d_k = {0u, 2048u, 4096u, 6144u, 0u, 0u, 0u, 0u};
        for (uint32_t fx = 0u; fx < n_faixas; ++fx) {
            faixas[fx] = {
                {FORMA_M2048_K2048_N2048, FORMA_M2048_K2048_N2048, FORMA_M2048_K2048_N2048, FORMA_M2048_K512_N2048,
                 0u, 0u, 0u, 0u},
                {B_gate_up_[c][fx][0].get(), B_gate_up_[c][fx][1].get(), B_gate_up_[c][fx][2].get(),
                 B_gate_up_[c][fx][3].get(), nullptr, nullptr, nullptr, nullptr},
                2048u, fx * 2048u
            };
        }
        return enfileirar_grupo_faixas_n_(
            n_faixas, 4u, d_k, faixas, esc_gate_up_[c], h_ffn, passo_x, m_onda, st, ao_lado, despachar_wddm);
    }

    /** Despacha o primeiro tíquete `N` (`16.384 / 8.192 / 4.096` fora de eco ou `2.048` em eco) de `gate_up` na NPU. */
    TicketNPUG15 enfileirar_ffn_gate_up(
        uint32_t c, const uint16_t* h_ffn, uint32_t passo_x, uint32_t m_onda, hipStream_t st, bool ao_lado = false
    ) {
        if (orcamento_.usar_k3072_largo) {
            return enfileirar_ffn_gate_up_grupo(c, h_ffn, passo_x, m_onda, st, ao_lado, false).tickets[0];
        }
        std::array<uint8_t, MAX_FATIAS_K_G15_E3> f_idx = {
            FORMA_M2048_K2048_N2048, FORMA_M2048_K2048_N2048, FORMA_M2048_K2048_N2048, FORMA_M2048_K512_N2048,
            0u, 0u, 0u, 0u
        };
        std::array<uint32_t, MAX_FATIAS_K_G15_E3> d_k = {0u, 2048u, 4096u, 6144u, 0u, 0u, 0u, 0u};
        std::array<xrt::bo*, MAX_FATIAS_K_G15_E3> bos = {
            B_gate_up_[c][0][0].get(), B_gate_up_[c][0][1].get(), B_gate_up_[c][0][2].get(),
            B_gate_up_[c][0][3].get(), nullptr, nullptr, nullptr, nullptr
        };
        return enfileirar_fatias_(4u, f_idx, d_k, bos, 2048u, 0u, esc_gate_up_[c], h_ffn, passo_x, m_onda, st, ao_lado);
    }

    /**
     * Despacha `2..4` fatias `K = 3072` (`K = 12288` fora de `--eco-mode`) ou `2..6` fatias `K = 2048` (em `--eco-mode`)
     * × `N = 4096` de `down_proj` na NPU.
     *
     * @param c índice da camada (`0..51`)
     * @param swiglu_onda `[m_onda, passo_x]` BF16 saída de `glimmer15_swiglu_m16` / `lancar_swiglu_quantizar_qat_int8_g15`
     * @param passo_x stride em elementos BF16 de `swiglu_onda` (`12288` ou `19968`)
     * @param m_onda quantidade `M` de tokens da onda (`<= 2048`)
     * @param st stream HIP
     * @param ao_lado reservado para compatibilidade de chamada
     * @param despachar_wddm verdadeiro para forçar flush imediato WDDM (`enviar_fluxo_sem_espera_g15`) antes dos GEMMs GPU
     * @return TicketNPUG15 tíquete de acumulação nas linhas `[0..4096)`
     */
    TicketNPUG15 enfileirar_ffn_down(
        uint32_t c,
        const uint16_t* swiglu_onda,
        uint32_t passo_x,
        uint32_t m_onda,
        hipStream_t st,
        bool ao_lado = false,
        bool despachar_wddm = false
    ) {
        const uint32_t n_fatias_k = fatias_k_ffn_down_camada(c);
        const uint8_t forma_dn = orcamento_.usar_k3072_largo ? FORMA_M2048_K3072_N4096 : FORMA_M2048_K2048_N4096;
        const uint32_t passo_k_dn = orcamento_.usar_k3072_largo ? 3072u : 2048u;
        std::array<uint8_t, MAX_FATIAS_K_G15_E3> f_idx{};
        std::array<uint32_t, MAX_FATIAS_K_G15_E3> d_k{};
        std::array<xrt::bo*, MAX_FATIAS_K_G15_E3> bos{};
        for (uint32_t fk = 0u; fk < n_fatias_k; ++fk) {
            f_idx[fk] = forma_dn;
            d_k[fk] = fk * passo_k_dn;
            bos[fk] = B_down_4096_[c][fk].get();
        }
        return enfileirar_fatias_(
            n_fatias_k, f_idx, d_k, bos, 4096u, 0u, esc_down_[c],
            swiglu_onda, passo_x, m_onda, st, ao_lado, despachar_wddm);
    }

    /** Despacha as `2` primeiras fatias `K` (`2 × K3072 = 6144` fora de eco ou `2 × K2048 = 4096` em eco) × `N = 4096` de `down_proj`. */
    TicketNPUG15 enfileirar_ffn_down_k4096(
        uint32_t c, const uint16_t* swiglu_onda, uint32_t passo_x, uint32_t m_onda, hipStream_t st, bool ao_lado = false
    ) {
        const uint8_t forma_dn = orcamento_.usar_k3072_largo ? FORMA_M2048_K3072_N4096 : FORMA_M2048_K2048_N4096;
        const uint32_t passo_k_dn = orcamento_.usar_k3072_largo ? 3072u : 2048u;
        std::array<uint8_t, MAX_FATIAS_K_G15_E3> f_idx = {
            forma_dn, forma_dn, 0u, 0u, 0u, 0u, 0u, 0u
        };
        std::array<uint32_t, MAX_FATIAS_K_G15_E3> d_k = {0u, passo_k_dn, 0u, 0u, 0u, 0u, 0u, 0u};
        std::array<xrt::bo*, MAX_FATIAS_K_G15_E3> bos = {
            B_down_4096_[c][0].get(), B_down_4096_[c][1].get(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr
        };
        return enfileirar_fatias_(2u, f_idx, d_k, bos, 4096u, 0u, esc_down_[c], swiglu_onda, passo_x, m_onda, st, ao_lado);
    }

    /**
     * Consome assincronamente na GPU o resultado `C` (do anel `C_` ou do anel dedicado `C_largo_`) de um `TicketNPUG15`,
     * gravando ou somando em `Y` com `dim3(120u)` quando `tk.n_validos > 4096u` e `dim3(40u)` quando `tk.n_validos <= 4096u`.
     *
     * @param tk tíquete retornado pelo enfileiramento NPU
     * @param Y `[m_onda, passo_y]` BF16 matriz de saída
     * @param m_onda quantidade `M` de linhas válidas
     * @param passo_y stride em elementos BF16 de `Y`
     * @param desl_y coluna inicial em `Y`
     * @param acumular verdadeiro para somar `+=` sobre `Y`
     * @param st stream HIP
     * @param ao_lado verdadeiro (`hipExtAnyOrderLaunch`) somente quando o chamador deseja sobrepor múltiplos consumos
     *   disjuntos entre si após o término dos GEMMs GPU (ex.: `o_proj` ou `gate_up` em `--eco-mode`)
     * @llmdoc Em `gate_up` largo (`tk.n_validos = 16384` ou `8192`), `120` CTAs (`6` CTAs/WGP nos `20` WGPs) saturam a
     *   drenagem não-temporal sobre o Infinity Fabric após a conclusão dos GEMMs da GPU (`ao_lado == false`).
     */
    void consumir_ticket(
        const TicketNPUG15& tk, uint16_t* Y, uint32_t m_onda, uint32_t passo_y, uint32_t desl_y,
        bool acumular, hipStream_t st, bool ao_lado = false
    ) {
        const uint32_t ctas_consumo = (tk.n_validos > 4096u) ? CTAS_CONSUMO_C_LARGO_G15_E3 : CTAS_POR_FATIA_G15_E3;
        if (tk.usa_c_largo) {
            lancar_hip_(consumir_C_fatias_g15_E3, dim3(ctas_consumo), dim3(256u), st, ao_lado,
                        static_cast<const uint16_t*>(C_largo_[0][tk.slot].gpu),
                        static_cast<const uint16_t*>(C_largo_[1][tk.slot].gpu),
                        static_cast<const uint16_t*>(nullptr),
                        static_cast<const uint16_t*>(nullptr),
                        static_cast<const uint16_t*>(nullptr),
                        static_cast<const uint16_t*>(nullptr),
                        static_cast<const uint16_t*>(nullptr),
                        static_cast<const uint16_t*>(nullptr),
                        tk.num_fatias_k, tk.n_forma, tk.n_validos, tk.escala_int8, tk.desl_linha_escala,
                        Y, m_onda, passo_y, desl_y, acumular,
                        &caixas_c_largo_[tk.slot], tk.seq, d_erro_npu_, PRAZO_CICLOS_GPU_G15_E3);
            return;
        }
        lancar_hip_(consumir_C_fatias_g15_E3, dim3(ctas_consumo), dim3(256u), st, ao_lado,
                    static_cast<const uint16_t*>(C_[0][tk.slot].gpu),
                    static_cast<const uint16_t*>(C_[1][tk.slot].gpu),
                    static_cast<const uint16_t*>(C_[2][tk.slot].gpu),
                    static_cast<const uint16_t*>(C_[3][tk.slot].gpu),
                    static_cast<const uint16_t*>(C_[4][tk.slot].gpu),
                    static_cast<const uint16_t*>(C_[5][tk.slot].gpu),
                    static_cast<const uint16_t*>(C_[6][tk.slot].gpu),
                    static_cast<const uint16_t*>(C_[7][tk.slot].gpu),
                    tk.num_fatias_k, tk.n_forma, tk.n_validos, tk.escala_int8, tk.desl_linha_escala,
                    Y, m_onda, passo_y, desl_y, acumular,
                    &caixas_c_[tk.slot], tk.seq, d_erro_npu_, PRAZO_CICLOS_GPU_G15_E3);
    }

    /** Encerra de forma limpa o trabalhador XRT e libera todos os BOs (salvo retenção por falha fatal ERT). */
    bool fechar() noexcept {
        if (fechada_) return !falha_fatal_xrt_.load(std::memory_order_acquire);
        fechada_ = true;
        ativa_ = false;

        if (trabalhador_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mutex_);
                parar_ = true;
            }
            cv_.notify_all();
            try { trabalhador_.join(); } catch (...) {}
        }
        (void)hipDeviceSynchronize();
        if (falha_fatal_xrt_.load(std::memory_order_acquire)) {
            auto reter_mat = [](auto& m) noexcept {
                for (auto& lin : m) for (auto& p : lin) p.reter_sem_destruir();
            };
            reter_mat(B_qkv_);
            reter_mat(B_oproj_4096_);
            reter_mat(B_oproj_2048_);
            reter_mat(B_oproj_cauda_eco_);
            for (auto& cam : B_gate_up_) for (auto& fx : cam) for (auto& p : fx) p.reter_sem_destruir();
            reter_mat(B_down_4096_);
            for (auto& arr : A_) for (auto& b : arr) b.reter_sem_destruir();
            for (auto& arr : C_) for (auto& b : arr) b.reter_sem_destruir();
            for (auto& arr : C_largo_) for (auto& b : arr) b.reter_sem_destruir();
            for (auto& r : runs_) (void)r.release();
            for (auto& i : inst_bo_) (void)i.release();
            (void)kernel_.release();
            (void)contexto_.release();
            (void)binario_.release();
            (void)dispositivo_.release();
            caixas_a_ = nullptr;
            caixas_c_ = nullptr;
            caixas_c_largo_ = nullptr;
            caixas_ = nullptr;
            d_erro_npu_ = nullptr;
            std::fprintf(stderr, "SESSAO-E3-G15 desfecho=RETIDA_POR_FALHA_XRT\n");
            std::fflush(stderr);
            return false;
        }

        auto fechar_mat = [](auto& m) noexcept {
            for (auto& lin : m) for (auto& p : lin) p.fechar();
        };
        fechar_mat(B_qkv_);
        fechar_mat(B_oproj_4096_);
        fechar_mat(B_oproj_2048_);
        fechar_mat(B_oproj_cauda_eco_);
        for (auto& cam : B_gate_up_) for (auto& fx : cam) for (auto& p : fx) p.fechar();
        fechar_mat(B_down_4096_);
        for (auto& arr : A_) for (auto& b : arr) b.fechar();
        for (auto& arr : C_) for (auto& b : arr) b.fechar();
        for (auto& arr : C_largo_) for (auto& b : arr) b.fechar();
        for (auto& r : runs_) r.reset();
        for (auto& i : inst_bo_) i.reset();
        kernel_.reset();
        contexto_.reset();
        binario_.reset();
        dispositivo_.reset();

        caixas_a_ = nullptr;
        caixas_c_ = nullptr;
        caixas_c_largo_ = nullptr;
        if (caixas_) { (void)hipHostFree(caixas_); caixas_ = nullptr; }
        if (d_erro_npu_) { (void)hipHostFree(d_erro_npu_); d_erro_npu_ = nullptr; }
        return true;
    }

private:
    struct DescritorFaixaNG15_ {
        std::array<uint8_t, MAX_FATIAS_K_G15_E3> idx_forma{};
        std::array<xrt::bo*, MAX_FATIAS_K_G15_E3> bos{};
        uint32_t n_validos = 0u;
        uint32_t desl_escala = 0u;
    };

    struct ItemFilaG15_ {
        uint8_t num_fatias_k = 0u;
        uint8_t slot_a = 0u;
        uint8_t slot_c = 0u;
        bool sincronizar_a = true;
        bool libera_a = true;
        bool usa_c_largo = false;
        uint64_t seq_a = 0ull;
        uint64_t seq_c = 0ull;
        std::array<uint8_t, MAX_FATIAS_K_G15_E3> idx_forma{};
        std::array<xrt::bo*, MAX_FATIAS_K_G15_E3> b{};
    };

    struct PedidoFormatarB_ {
        BufferPesoSomenteNPUG15E3* destino = nullptr;
        const MatrizDensaGlimmer15GPU* matriz = nullptr;
        uint32_t desl_linha = 0u;
        uint32_t desl_k = 0u;
        uint8_t idx_forma = 0u;
    };

    OrcamentoNPUG15 orcamento_{};
    uint32_t slots_c_ativos_ = SLOTS_ANEL_G15_E3;
    std::unique_ptr<xrt::device> dispositivo_;
    std::unique_ptr<xrt::xclbin> binario_;
    std::unique_ptr<xrt::hw_context> contexto_;
    std::unique_ptr<xrt::kernel> kernel_;
    uint32_t quantidade_argumentos_ = 0u;

    std::array<cadeia_NPU_E3::Forma, NUM_FORMAS_G15_E3> formas_{};
    std::array<std::unique_ptr<xrt::bo>, NUM_FORMAS_G15_E3> inst_bo_{};
    std::array<uint32_t, NUM_FORMAS_G15_E3> ninstr_{};
    std::array<std::unique_ptr<xrt::run>, 4> runs_{};

    std::array<std::array<BufferMapeadoG15E3, SLOTS_ANEL_A_G15_E3>, MAX_FATIAS_K_G15_E3> A_{};
    std::array<std::array<BufferMapeadoG15E3, SLOTS_ANEL_G15_E3>, MAX_FATIAS_K_G15_E3> C_{};
    std::array<std::array<BufferMapeadoG15E3, SLOTS_ANEL_C_LARGO_G15_E3>, FATIAS_K_C_LARGO_G15_E3> C_largo_{};
    CaixaSinalG15E3* caixas_ = nullptr;
    CaixaSinalG15E3* caixas_a_ = nullptr;
    CaixaSinalG15E3* caixas_c_ = nullptr;
    CaixaSinalG15E3* caixas_c_largo_ = nullptr;
    uint32_t* d_erro_npu_ = nullptr;

    std::array<std::array<BufferPesoSomenteNPUG15E3, 4>, dimensoes_glimmer15::CAMADAS> B_qkv_{};
    std::array<const float*, dimensoes_glimmer15::CAMADAS> esc_qkv_{};
    std::array<std::array<BufferPesoSomenteNPUG15E3, 2>, dimensoes_glimmer15::CAMADAS> B_oproj_4096_{};
    std::array<std::array<BufferPesoSomenteNPUG15E3, 2>, dimensoes_glimmer15::CAMADAS> B_oproj_2048_{};
    std::array<std::array<BufferPesoSomenteNPUG15E3, 2>, dimensoes_glimmer15::CAMADAS> B_oproj_cauda_eco_{};
    std::array<const float*, dimensoes_glimmer15::CAMADAS> esc_oproj_{};
    std::array<std::array<std::array<BufferPesoSomenteNPUG15E3, 4>, MAX_FAIXAS_N_GRUPO_G15_E3>,
               dimensoes_glimmer15::CAMADAS> B_gate_up_{};
    std::array<const float*, dimensoes_glimmer15::CAMADAS> esc_gate_up_{};
    std::array<std::array<BufferPesoSomenteNPUG15E3, MAX_FATIAS_K_G15_E3>, dimensoes_glimmer15::CAMADAS> B_down_4096_{};
    std::array<const float*, dimensoes_glimmer15::CAMADAS> esc_down_{};

    std::mutex mutex_;
    std::condition_variable cv_;
    std::condition_variable cv_ocioso_;
    std::deque<ItemFilaG15_> fila_;
    std::thread trabalhador_;
    bool parar_ = false;
    bool ocupado_trabalhador_ = false;
    std::atomic<bool> abortado_{false};
    std::atomic<bool> falha_fatal_xrt_{false};
    std::exception_ptr falha_;
    uint64_t seq_a_emitida_ = 0ull;
    uint64_t seq_emitida_ = 0ull;
    uint64_t seq_c_largo_emitida_ = 0ull;
    bool fechada_ = false;
    bool ativa_ = false;

    /**
     * Informa se a varredura `clflushopt` da CPU (`xrt::bo::sync`) deve ser dispensada nos BOs `host_only` de anel
     * (`A_`, `C_` e `C_largo_`) durante o laço quente de prefill (`1` por padrão; `MK_NPU_SYNC_HOST_ONLY=1` reabilita).
     *
     * @return bool verdadeiro quando os anéis `host_only` dispensam `xrt::bo::sync` em runtime
     * @llmdoc Os anéis `A_`, `C_` e `C_largo_` nunca são lidos nem escritos pela CPU em runtime (apenas GPU com fence
     *   `__MEMORY_SCOPE_SYSTEM` + stores/loads não-temporais e Shim DMA coerente da NPU XDNA 2); dispensar `clflushopt`
     *   elimina a tempestade de snoop no Infinity Fabric, preservando `0 ULP` bit a bit.
     */
    static bool pular_sync_anel_host_only_() noexcept {
        static const bool pular = []() noexcept {
            const char* v = std::getenv("MK_NPU_SYNC_HOST_ONLY");
            return !(v != nullptr && v[0] == '1');
        }();
        return pular;
    }

    static bool eh_formato_int8_(const MatrizDensaGlimmer15GPU& m) noexcept {
        return m.formato == FormatoMatrizGlimmer15::INT8PorCanal ||
               m.formato == FormatoMatrizGlimmer15::Int8Fixo6bPatch ||
               m.formato == FormatoMatrizGlimmer15::BitpackInt8;
    }

    template <class... P>
    static void lancar_hip_(void (*kernel)(P...), dim3 grade, dim3 grupo, hipStream_t st, bool ao_lado,
                            std::type_identity_t<P>... args) {
        void* enderecos[] = {const_cast<void*>(static_cast<const void*>(&args))...};
        const hipError_t err = hipExtLaunchKernel(reinterpret_cast<const void*>(kernel), grade, grupo, enderecos, 0u,
                                                  st, nullptr, nullptr, ao_lado ? hipExtAnyOrderLaunch : 0u);
        if (err != hipSuccess) {
            throw std::runtime_error(std::string("SessaoNPUGlimmer15E3: HIP kernel launch failed: ") +
                                     hipGetErrorString(err));
        }
    }

    /**
     * Pré-formata todos os BOs `B` em lotes de `< 512 MiB` usando registro HIP `CoarseGrained` efêmero
     * (`megakernel::host_win::RegistroEfemeroCoarseNPU`), desregistrando cada BO do HIP imediatamente após
     * `hipStreamSynchronize(st_fmt)` e sincronizando-o para DMA da NPU (`0 B` fixados na GPU após a montagem!).
     *
     * @param pedidos lista linear de todas as fatias `B` das camadas ativas no orçamento
     * @param grp_b `group_id` XRT do argumento `B`
     * @param st_fmt stream HIP temporário de pré-formatação
     * @return void
     * @throws std::runtime_error se a alocação XRT, registro efêmero, kernel HIP ou sincronização XRT falhar
     * @llmdoc Mantém o pico simultâneo registrado no HIP abaixo de `512 MiB` e termina com `0 B` registrados para `B`.
     */
    void formatar_lote_b_(const std::vector<PedidoFormatarB_>& pedidos, int grp_b, hipStream_t st_fmt) {
        constexpr size_t MAX_ITENS_LOTE = 16u;
        constexpr size_t TETO_BYTES_REGISTRADOS_LOTE = size_t(512ull << 20);

        size_t ini = 0u;
        while (ini < pedidos.size()) {
            size_t fim = ini;
            size_t bytes_lote = 0u;
            while (fim < pedidos.size() && (fim - ini) < MAX_ITENS_LOTE) {
                const auto& f = formas_[pedidos[fim].idx_forma];
                const size_t bytes_b = size_t(f.colunas) * size_t(f.reducao / 8) * 9u;
                const size_t cap_b = ((bytes_b + 65535u) / 65536u) * 65536u;
                if (fim > ini && (bytes_lote + cap_b) > TETO_BYTES_REGISTRADOS_LOTE) break;
                bytes_lote += cap_b;
                ++fim;
            }

            std::vector<megakernel::host_win::RegistroEfemeroCoarseNPU> regs(fim - ini);
            for (size_t j = ini; j < fim; ++j) {
                const auto& p = pedidos[j];
                const auto& forma = formas_[p.idx_forma];
                const size_t bytes_b = size_t(forma.colunas) * size_t(forma.reducao / 8) * 9u;
                p.destino->montar(*dispositivo_, grp_b, bytes_b);
                if (p.destino->capacidade > bytes_b) {
                    std::memset(static_cast<uint8_t*>(p.destino->host) + bytes_b, 0, p.destino->capacidade - bytes_b);
                }
                void* dev_b = regs[j - ini].registrar(
                    p.destino->host, p.destino->capacidade, "SessaoNPUGlimmer15E3::formatar_lote_b");
                lancar_hip_(preparar_B_g15_universal_E3, dim3(256u), dim3(256u), st_fmt, /*ao_lado=*/(j > ini),
                            *p.matriz, static_cast<uint8_t*>(dev_b), p.desl_linha, p.desl_k, forma);
            }
            const hipError_t e_sync = hipStreamSynchronize(st_fmt);
            if (e_sync != hipSuccess) {
                throw std::runtime_error(
                    std::string("SessaoNPUGlimmer15E3: GPU B formatting synchronization failed: ") +
                    hipGetErrorString(e_sync));
            }
            for (size_t j = ini; j < fim; ++j) {
                auto& bo_dst = *pedidos[j].destino;
                regs[j - ini].desregistrar_e_sincronizar_npu(
                    *bo_dst.buffer, XCL_BO_SYNC_BO_TO_DEVICE, bo_dst.capacidade,
                    "SessaoNPUGlimmer15E3::formatar_lote_b");
            }
            ini = fim;
        }
    }

    GrupoTicketsNPUG15 enfileirar_grupo_faixas_n_(
        uint32_t m_faixas,
        uint32_t num_fatias,
        const std::array<uint32_t, MAX_FATIAS_K_G15_E3>& desl_k,
        const std::array<DescritorFaixaNG15_, MAX_FAIXAS_N_GRUPO_G15_E3>& faixas,
        const float* escala_int8,
        const uint16_t* x_onda,
        uint32_t passo_x,
        uint32_t m_onda,
        hipStream_t st,
        bool ao_lado,
        bool despachar_wddm = false
    ) {
        if (!ativa_ || m_faixas == 0u || m_faixas > MAX_FAIXAS_N_GRUPO_G15_E3 ||
            num_fatias == 0u || num_fatias > MAX_FATIAS_K_G15_E3) {
            throw std::runtime_error("SessaoNPUGlimmer15E3: invalid N-band group or K-slice count");
        }
        const auto& f0 = formas_[faixas[0].idx_forma[0]];
        if (m_onda == 0u || m_onda > uint32_t(f0.linhas)) {
            throw std::runtime_error("SessaoNPUGlimmer15E3: invalid session state or wave length");
        }
        std::array<bool, MAX_FAIXAS_N_GRUPO_G15_E3> usa_largo_arr{};
        for (uint32_t j = 0u; j < m_faixas; ++j) {
            for (uint32_t fk = 0u; fk < num_fatias; ++fk) {
                const auto& fj = formas_[faixas[j].idx_forma[fk]];
                const auto& f_ref = formas_[faixas[0].idx_forma[fk]];
                if (faixas[j].bos[fk] == nullptr || fj.linhas != f0.linhas || fj.reducao != f_ref.reducao) {
                    throw std::runtime_error("SessaoNPUGlimmer15E3: missing B BO or mismatched (M,K) across N-band group");
                }
            }
            const auto& fj0 = formas_[faixas[j].idx_forma[0]];
            const bool usa_largo = (uint32_t(fj0.colunas) > 4096u);
            if (usa_largo) {
                if (num_fatias > FATIAS_K_C_LARGO_G15_E3 || !C_largo_[0][0].registrado ||
                    size_t(fj0.linhas) * size_t(fj0.colunas) * 2u > C_largo_[0][0].capacidade) {
                    throw std::runtime_error(
                        "SessaoNPUGlimmer15E3: dedicated wide C ring is not mounted or too small for N > 4096");
                }
            }
            usa_largo_arr[j] = usa_largo;
        }

        uint64_t seq_a = 0ull;
        std::array<uint64_t, MAX_FAIXAS_N_GRUPO_G15_E3> seqs_j{};
        std::array<uint32_t, MAX_FAIXAS_N_GRUPO_G15_E3> slots_j{};
        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (falha_) std::rethrow_exception(falha_);
            seq_a = ++seq_a_emitida_;
            for (uint32_t j = 0u; j < m_faixas; ++j) {
                if (usa_largo_arr[j]) {
                    const uint64_t sj = ++seq_c_largo_emitida_;
                    seqs_j[j] = sj;
                    slots_j[j] = static_cast<uint32_t>((sj - 1ull) % SLOTS_ANEL_C_LARGO_G15_E3);
                } else {
                    const uint64_t sj = ++seq_emitida_;
                    seqs_j[j] = sj;
                    slots_j[j] = static_cast<uint32_t>((sj - 1ull) % slots_c_ativos_);
                }
            }
        }
        const uint32_t slot_a = static_cast<uint32_t>((seq_a - 1ull) % SLOTS_ANEL_A_G15_E3);
        const uint32_t total_ctas_todas_fatias = num_fatias * CTAS_POR_FATIA_G15_E3;
        GrupoTicketsNPUG15 grp{};
        grp.quantidade = m_faixas;
        try {
            for (uint32_t fk = 0u; fk < num_fatias; ++fk) {
                lancar_hip_(preparar_X_fatia_g15_E3, dim3(CTAS_POR_FATIA_G15_E3), dim3(256u), st,
                            /*ao_lado=*/(ao_lado || (fk > 0u)),
                            x_onda, passo_x, m_onda, desl_k[fk],
                            static_cast<uint8_t*>(A_[fk][slot_a].gpu),
                            &caixas_a_[slot_a], seq_a, formas_[faixas[0].idx_forma[fk]],
                            d_erro_npu_, PRAZO_CICLOS_GPU_G15_E3, total_ctas_todas_fatias);
            }
            {
                std::lock_guard<std::mutex> lk(mutex_);
                if (falha_) std::rethrow_exception(falha_);
                for (uint32_t j = 0u; j < m_faixas; ++j) {
                    const uint64_t seq_j = seqs_j[j];
                    const uint32_t slot_j = slots_j[j];
                    const bool usa_largo = usa_largo_arr[j];
                    const bool primeiro = (j == 0u);
                    const bool ultimo = ((j + 1u) == m_faixas);
                    fila_.push_back(ItemFilaG15_{
                        static_cast<uint8_t>(num_fatias),
                        static_cast<uint8_t>(slot_a),
                        static_cast<uint8_t>(slot_j),
                        primeiro,
                        ultimo,
                        usa_largo,
                        seq_a,
                        seq_j,
                        faixas[j].idx_forma,
                        faixas[j].bos
                    });
                    const auto& fj0 = formas_[faixas[j].idx_forma[0]];
                    grp.tickets[j] = TicketNPUG15{
                        slot_j, seq_j, num_fatias, uint32_t(fj0.linhas), uint32_t(fj0.colunas),
                        faixas[j].n_validos, faixas[j].desl_escala, escala_int8, usa_largo
                    };
                }
            }
            cv_.notify_one();
            if (despachar_wddm) {
                enviar_fluxo_sem_espera_g15(st);
            }
        } catch (...) {
            abortado_.store(true, std::memory_order_release);
            desbloquear_erro_();
            cv_.notify_all();
            cv_ocioso_.notify_all();
            throw;
        }
        return grp;
    }

    TicketNPUG15 enfileirar_fatias_(
        uint32_t num_fatias,
        const std::array<uint8_t, MAX_FATIAS_K_G15_E3>& f_idx,
        const std::array<uint32_t, MAX_FATIAS_K_G15_E3>& desl_k,
        const std::array<xrt::bo*, MAX_FATIAS_K_G15_E3>& bos,
        uint32_t n_validos,
        uint32_t desl_escala,
        const float* escala_int8,
        const uint16_t* x_onda,
        uint32_t passo_x,
        uint32_t m_onda,
        hipStream_t st,
        bool ao_lado,
        bool despachar_wddm = false
    ) {
        std::array<DescritorFaixaNG15_, MAX_FAIXAS_N_GRUPO_G15_E3> faixas{};
        faixas[0] = {f_idx, bos, n_validos, desl_escala};
        return enfileirar_grupo_faixas_n_(
            1u, num_fatias, desl_k, faixas, escala_int8, x_onda, passo_x, m_onda, st, ao_lado, despachar_wddm).tickets[0];
    }

    void desbloquear_erro_() noexcept {
        if (d_erro_npu_ != nullptr) {
            __atomic_store_n(d_erro_npu_, ERRO_NPU_G15_FALHOU, __ATOMIC_RELEASE);
        }
        if (!caixas_) return;
        for (uint32_t s = 0u; s < TOTAL_CAIXAS_ANEL_G15_E3; ++s) {
            __atomic_store_n(&caixas_[s].erro_npu, 1u, __ATOMIC_RELEASE);
            __atomic_store_n(&caixas_[s].seq_c_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
            __atomic_store_n(&caixas_[s].seq_slot_livre, ~uint64_t(0), __ATOMIC_RELEASE);
            __atomic_store_n(&caixas_[s].seq_npu_a_livre, ~uint64_t(0), __ATOMIC_RELEASE);
        }
    }

    void laco_trabalhador_() noexcept {
        struct EmVoo {
            uint32_t run_idx = 0u;
            uint8_t fk = 0u;
            uint8_t idx_forma = 0u;
            uint8_t slot_a = 0u;
            uint8_t slot_c = 0u;
            bool fim_item = false;
            bool libera_a = false;
            bool usa_c_largo = false;
            uint64_t seq_a = 0ull;
            uint64_t seq_c = 0ull;
        };
        const bool pular_sync_anel = pular_sync_anel_host_only_();
        std::array<EmVoo, 4> voo{};
        uint32_t n_voo = 0u;
        uint32_t cab_voo = 0u;
        uint32_t cursor_run = 0u;
        ItemFilaG15_ atual{};
        uint8_t prox_fk = 0u;
        bool tem_atual = false;

        auto item_pronto = [&](const ItemFilaG15_& it) noexcept -> bool {
            if (__atomic_load_n(&caixas_a_[it.slot_a].seq_a_pronto, __ATOMIC_ACQUIRE) < it.seq_a) return false;
            if (it.usa_c_largo) {
                if (it.seq_c > SLOTS_ANEL_C_LARGO_G15_E3) {
                    if (__atomic_load_n(&caixas_c_largo_[it.slot_c].seq_slot_livre, __ATOMIC_ACQUIRE) <
                        it.seq_c - SLOTS_ANEL_C_LARGO_G15_E3)
                        return false;
                }
            } else {
                if (it.seq_c > slots_c_ativos_) {
                    if (__atomic_load_n(&caixas_c_[it.slot_c].seq_slot_livre, __ATOMIC_ACQUIRE) <
                        it.seq_c - slots_c_ativos_)
                        return false;
                }
            }
            return true;
        };

        auto retirar_mais_antigo = [&]() {
            const EmVoo ev = voo[cab_voo];
            cab_voo = (cab_voo + 1u) & 3u;
            --n_voo;
            auto& cmd = *runs_[ev.run_idx];
            if (cmd.wait2(std::chrono::milliseconds(15000)) == std::cv_status::timeout ||
                cmd.state() != ERT_CMD_STATE_COMPLETED) {
                throw std::runtime_error("SessaoNPUGlimmer15E3: XDNA 2 ERT command timeout or error");
            }
            auto& buf_c_ev = ev.usa_c_largo ? C_largo_[ev.fk][ev.slot_c] : C_[ev.fk][ev.slot_c];
            CaixaSinalG15E3& cx_c_ev = ev.usa_c_largo ? caixas_c_largo_[ev.slot_c] : caixas_c_[ev.slot_c];
            if (!pular_sync_anel) {
                const auto& f_ev = formas_[ev.idx_forma];
                const size_t bytes_c = size_t(f_ev.linhas) * size_t(f_ev.colunas) * 2u;
                buf_c_ev.buffer->sync(XCL_BO_SYNC_BO_FROM_DEVICE, bytes_c, 0u);
            }
            if (ev.fim_item) {
                if (ev.libera_a) {
                    __atomic_store_n(&caixas_a_[ev.slot_a].seq_npu_a_livre, ev.seq_a, __ATOMIC_RELEASE);
                }
                __atomic_store_n(&cx_c_ev.seq_c_pronto, ev.seq_c, __ATOMIC_RELEASE);
            }
        };

        for (;;) {
            bool fatal_xrt = false;
            try {
                while (n_voo < 4u && !abortado_.load(std::memory_order_acquire)) {
                    fatal_xrt = false;
                    if (!tem_atual) {
                        std::unique_lock<std::mutex> lk(mutex_);
                        if (fila_.empty()) {
                            if (n_voo > 0u) break;
                            ocupado_trabalhador_ = false;
                            cv_ocioso_.notify_all();
                            cv_.wait(lk, [&]() { return parar_ || abortado_.load(std::memory_order_acquire) || !fila_.empty(); });
                            if ((parar_ && fila_.empty()) || abortado_.load(std::memory_order_acquire)) {
                                if (abortado_.load(std::memory_order_acquire)) {
                                    fila_.clear();
                                    ocupado_trabalhador_ = false;
                                    cv_ocioso_.notify_all();
                                    desbloquear_erro_();
                                }
                                return;
                            }
                        }
                        if (n_voo > 0u && !item_pronto(fila_.front())) break;
                        atual = fila_.front();
                        fila_.pop_front();
                        ocupado_trabalhador_ = true;
                        tem_atual = true;
                        prox_fk = 0u;
                    }

                    if (prox_fk == 0u) {
                        // A espera por `seq_a_pronto` e `erro_preparo` não invoca o XRT: mantém `fatal_xrt = false`
                        // para que o laço `catch` drene eventuais comandos ERT anteriores em voo e só marque falha
                        // fatal do XRT se algum comando ERT realmente falhar ou expirar em `wait2`.
                        const auto t0 = std::chrono::steady_clock::now();
                        while (!item_pronto(atual)) {
                            if (abortado_.load(std::memory_order_acquire)) break;
                            if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(20000)) {
                                throw std::runtime_error("SessaoNPUGlimmer15E3: host timeout waiting for GPU seq_a_pronto");
                            }
#if defined(__x86_64__) || defined(_M_X64)
                            _mm_pause();
#else
                            std::this_thread::yield();
#endif
                        }
                        if (abortado_.load(std::memory_order_acquire)) break;
                        const uint64_t sap = __atomic_load_n(&caixas_a_[atual.slot_a].seq_a_pronto, __ATOMIC_ACQUIRE);
                        const uint32_t ep_val = __atomic_load_n(&caixas_a_[atual.slot_a].erro_preparo, __ATOMIC_ACQUIRE);
                        if (sap == ~uint64_t(0) || ep_val != 0u) {
                            const uint32_t en_val = __atomic_load_n(d_erro_npu_, __ATOMIC_ACQUIRE);
                            const CaixaSinalG15E3& cx_c_err =
                                atual.usa_c_largo ? caixas_c_largo_[atual.slot_c] : caixas_c_[atual.slot_c];
                            const uint64_t liv_val = __atomic_load_n(&cx_c_err.seq_slot_livre, __ATOMIC_ACQUIRE);
                            const uint64_t aliv_val = __atomic_load_n(&caixas_a_[atual.slot_a].seq_npu_a_livre, __ATOMIC_ACQUIRE);
                            throw std::runtime_error(
                                "SessaoNPUGlimmer15E3: GPU activation preparation reported error (seq_a=" +
                                std::to_string(atual.seq_a) + " seq_c=" + std::to_string(atual.seq_c) +
                                " slot_a=" + std::to_string(atual.slot_a) + " ep=" + std::to_string(ep_val) +
                                " en=" + std::to_string(en_val) + " liv=" + std::to_string(liv_val) +
                                " aliv=" + std::to_string(aliv_val) + ")");
                        }
                    }

                    fatal_xrt = true;
                    const uint32_t r = (cursor_run++) & 3u;
                    auto& cmd = *runs_[r];
                    const uint8_t fk_cur = prox_fk;
                    const uint8_t fi = atual.idx_forma[fk_cur];
                    auto& bo_a = *A_[fk_cur][atual.slot_a].buffer;
                    auto& bo_c = atual.usa_c_largo
                        ? *C_largo_[fk_cur][atual.slot_c].buffer
                        : *C_[fk_cur][atual.slot_c].buffer;
                    if (atual.sincronizar_a && !pular_sync_anel) {
                        const auto& f_cur = formas_[fi];
                        const size_t bytes_a = size_t(f_cur.linhas) * size_t(f_cur.reducao / 8) * 9u;
                        bo_a.sync(XCL_BO_SYNC_BO_TO_DEVICE, bytes_a, 0u);
                    }
                    cmd.set_arg(1, *inst_bo_[fi]);
                    cmd.set_arg(2, ninstr_[fi]);
                    cmd.set_arg(3, bo_a);
                    cmd.set_arg(4, *atual.b[fk_cur]);
                    cmd.set_arg(5, bo_c);
                    if (quantidade_argumentos_ == 8u) {
                        cmd.set_arg(6, bo_a);
                        cmd.set_arg(7, bo_a);
                    }
                    cmd.start();

                    ++prox_fk;
                    const bool fim = (prox_fk == atual.num_fatias_k);
                    voo[(cab_voo + n_voo) & 3u] = EmVoo{
                        r, fk_cur, fi, atual.slot_a, atual.slot_c, fim, fim && atual.libera_a, atual.usa_c_largo,
                        atual.seq_a, atual.seq_c
                    };
                    ++n_voo;
                    if (fim) tem_atual = false;
                    fatal_xrt = false;
                }

                if (n_voo > 0u) {
                    fatal_xrt = true;
                    retirar_mais_antigo();
                    fatal_xrt = false;
                } else if (abortado_.load(std::memory_order_acquire)) {
                    fatal_xrt = false;
                    desbloquear_erro_();
                    std::unique_lock<std::mutex> lk(mutex_);
                    fila_.clear();
                    ocupado_trabalhador_ = false;
                    cv_ocioso_.notify_all();
                    if (parar_) return;
                    cv_.wait(lk, [&]() { return parar_; });
                    return;
                }
            } catch (...) {
                const auto ex = std::current_exception();
                for (uint32_t k = 0u; k < n_voo; ++k) {
                    try {
                        auto& r_cmd = *runs_[voo[(cab_voo + k) & 3u].run_idx];
                        const auto st_w = r_cmd.wait2(std::chrono::milliseconds(3000));
                        if (st_w == std::cv_status::timeout || r_cmd.state() != ERT_CMD_STATE_COMPLETED) {
                            fatal_xrt = true;
                        }
                    } catch (...) {
                        fatal_xrt = true;
                    }
                }
                n_voo = 0u;
                tem_atual = false;
                if (fatal_xrt) falha_fatal_xrt_.store(true, std::memory_order_release);
                abortado_.store(true, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> lk(mutex_);
                    ocupado_trabalhador_ = false;
                    if (!falha_) falha_ = ex;
                }
                cv_ocioso_.notify_all();
                desbloquear_erro_();
            }
        }
    }
};

}  // namespace megakernel::glimmer15::npu_e3
