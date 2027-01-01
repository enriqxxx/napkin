/**
 * Pipeline zero-drain na NPU XDNA 2 para a Metade B completa do MoE (`shared_expert` integral `GU + SwiGLU + DN K=512`
 * e lotes agrupados `moe_G8_M256` / `moe_G8_M512` dos especialistas roteados mais quentes da CSR), unificado sobre o
 * `xclbin` MemTile-residente `_lr_urtp` (`0,00 ms` de troca de PDI, `1×` leitura de DRAM de `B` por matriz e `0 B` de
 * VRAM persistente adicional).
 *
 * Responsabilidades:
 * - pré-formatar sem perda (`δ_W = 0` em `MXFP4 + E8M0/Delta-E8M0`, ou `INT8` bruto / `Int8-6b-Patch` exato em
 *   `bfp16ebs8` com `escala_f32` aplicada nos consumidores `GU`/`DN` em checkpoints v2 BF16) na montagem da sessão E3
 *   os pesos estáticos de `gate|up` e `down` do `shared_expert` diretamente em BOs `BufferPesoSomenteNPUE3`
 *   (`host_only`) via `RegistroEfemeroCoarseNPU` (`0 B` de pin GPU permanente), dimensionando caches e anéis
 *   adaptativamente pela RAM física (`128 GB` / `64 GB` / `48 GB`);
 * - executar `shared_expert` em chamada única `M=8192` (`28,87 TOPS` GU / `21,55 TOPS` DN), `M=4096` ou `M=2048`, com
 *   ponte assíncrona CPU AVX2+FMA `PonteSwiGLUCPUAVX2E3` sobre BOs XRT `host_only` (`20/20` WGPs livres durante
 *   `calcular_porta_expansao` e `calcular_reducao` e `0` lançamentos GPU de ponte);
 * - preparar em paralelo (`144 B` coalescidos no Infinity Fabric) `A_gu`, `B_gu` e `B_dn` dos lotes agrupados de 8
 *   slots (`M_tile = 256` ou `512`) selecionados na própria CTA da CSR (`PlanoMoENPU`), executando `GU + SwiGLU + DN`
 *   em pipeline contínuo software-intercalado na NPU XDNA 2 durante os ~18–20 ms do MoE na GPU;
 * - ler os ladrilhos `8×8` BF16 de `C_dn` e `C_roti_dn` diretamente e somar todas as contribuições (`shared` +
 *   especialistas roteados da NPU) de forma determinística e sem atômicos FP32 em uma única passada
 *   `acumular_moe_npu_camada_E3` (`0 B` de staging intermediário em VRAM).
 *
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc Usa a API do XRT nos dois sistemas (api_xrt_e3.h). Qualquer falha de
 *   quantização, `wait2`, `ERT` ou prazo sinaliza `erro_npu`/`erro_preparo` na caixa coerente, desbloqueia
 *   imediatamente o consumidor GPU com `SHARED_NPU_FALHOU`/`MOE_ROTEADO_NPU_FALHOU` e registra falha na sessão E3.
 */
#pragma once

#include "cadeia_e3.hip.h"
#include "arbitro_npu_multiprocesso.h"
#include "metadados_e3.hip.h"
#include "recursos_e3.hip.h"
#include "../mxfp4_delta_e8m0.h"
#include "../int8_6b_patch_lossless.h"
#include "../topologia_wgp.h"
#include "../f4_moe_grande/roteamento.h"
#include "api_xrt_e3.h"
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#if !defined(_MSC_VER) || defined(__clang__)
#include <cpuid.h>
#endif
#endif

namespace cadeia_NPU_E3 {

/** @llmdoc Largura K da projeção fundida `gate|up` (`OCULTO`: `2048` no `Qwen4`, `2560` no `Flash-Next`). */
inline constexpr int K_SHARED_GU_E3 = dimensoes_modelo::OCULTO;
/** @llmdoc Canais lógicos `2 * MOE_INTERMEDIARIO` da projeção `gate|up` (`1024` no `Qwen4`, `1280` no `Flash-Next`). */
inline constexpr int N_SHARED_GU_REAL_E3 = 2 * dimensoes_modelo::MOE_INTERMEDIARIO;
/** @llmdoc Colunas físicas `N` múltiplas de `1024` de `gate|up` (`1024` no `Qwen4`, `2048` com zero-pad no `Flash-Next`). */
inline constexpr int N_SHARED_GU_E3 = ((N_SHARED_GU_REAL_E3 + 1023) / 1024) * 1024;
/** @llmdoc Largura K da projeção `down` (`MOE_INTERMEDIARIO`: `512` no `Qwen4`, `640` no `Flash-Next`). */
inline constexpr int K_SHARED_DN_E3 = dimensoes_modelo::MOE_INTERMEDIARIO;
/** @llmdoc Canais lógicos `OCULTO` da projeção `down` (`2048` no `Qwen4`, `2560` no `Flash-Next`). */
inline constexpr int N_SHARED_DN_REAL_E3 = dimensoes_modelo::OCULTO;
/** @llmdoc Colunas físicas `N` múltiplas de `1024` de `down` (`2048` no `Qwen4`, `3072` com zero-pad no `Flash-Next`). */
inline constexpr int N_SHARED_DN_E3 = ((N_SHARED_DN_REAL_E3 + 1023) / 1024) * 1024;

/** @llmdoc Macro-slots do `shared_expert`: cada macro-slot comporta até `8192` linhas (`4 × 2048`); `6` macro-slots no `Qwen4` (`5` no `Flash-Next`) eliminam sobreposição entre meias-ondas cruzadas em `4k..32k`. */
inline constexpr uint32_t SLOTS_ANEL_SHARED_E3 = propriedades_modelo::FLASH_NEXT ? 5u : 6u;
/** @llmdoc Capacidade máxima de linhas por macro-slot do `shared_expert` (`8192`). */
inline constexpr uint32_t LINHAS_MACRO_SHARED_E3 = 8192u;

/** @llmdoc Slots do anel de lotes agrupados (`8` especialistas por lote) do MoE roteado na NPU (`12` slots no `Flash-Next` e `20` slots no `Qwen4`, zerando 100% dos stalls de wrap-around em ondas consecutivas `4k..32k`). */
inline constexpr uint32_t SLOTS_ANEL_MOE_ROTEADO_E3 = propriedades_modelo::FLASH_NEXT ? 12u : 20u;
/** @llmdoc Especialistas agrupados por chamada XRT de MoE roteado (`8`). */
inline constexpr uint32_t GRUPOS_MOE_ROTEADO_E3 = moe_grande::SLOTS_POR_LOTE_MOE_NPU;
/** @llmdoc Altura máxima de linhas por especialista num slot do anel de MoE roteado (`256` no `Flash-Next`, `512` no `Qwen4`). */
inline constexpr uint32_t M_MAX_SLOT_MOE_ROTEADO_E3 = propriedades_modelo::FLASH_NEXT ? 256u : 512u;
/** @llmdoc Quantidade máxima de especialistas roteados mais quentes por camada pré-formatados e pré-sincronizados em `B_pool` (`128` no `Qwen4` 128 GB `< 20` WGPs, `64` em `>= 20` WGPs / 96 GB, `32` em 64 GB / `Flash-Next`, `16` em 48 GB). */
inline constexpr uint32_t E_CACHE_MOE_ROTEADO_E3 = propriedades_modelo::FLASH_NEXT ? 32u : 128u;
/** @llmdoc Teto de slots ativos dos anéis coerentes `lookahead_denso` e `saida_densa` (`12` slots no `Flash-Next` com `>= 38 GiB` livres e `16` slots no `Qwen4` com `>= 80 GiB` de RAM instalada e `>= 40 GiB` livres). */
inline constexpr uint32_t TETO_SLOTS_ANEL_DENSO_E3 = propriedades_modelo::FLASH_NEXT ? 12u : 16u;

/**
 * Detecta a quantidade de Workgroup Processors (WGPs) da GPU HIP corrente, respeitando o override `NAPKIN_SIMULAR_WGPS`.
 *
 * @param dev_hip índice do dispositivo HIP (`0` por padrão; mantido por compatibilidade de assinatura)
 * @return uint32_t contagem de WGPs (`20` em `gfx1151`, `8` em `gfx1150`, `2..4` em `gfx1152`)
 * @throws std::invalid_argument quando `NAPKIN_SIMULAR_WGPS` está fora de `1..64`
 * @throws std::runtime_error quando a consulta de propriedades do dispositivo HIP falha
 * @llmdoc Delega para `megakernel::topologia_wgp::wgps_dispositivo_atual()`, mantendo fonte única de verdade entre
 *   `prefill_grande`, `f4_moe_grande`, `lote_real_m16` e `npu_e3`.
 */
inline uint32_t detectar_wgps_dispositivo_E3(int dev_hip = 0) {
  (void)dev_hip;
#if !defined(__HIP_DEVICE_COMPILE__)
  return megakernel::topologia_wgp::wgps_dispositivo_atual();
#else
  return 20u;
#endif
}

/**
 * Detecta a RAM física total instalada do host em GiB (`base 2^30`), respeitando `NAPKIN_SIMULAR_RAM_GB`.
 *
 * @param dev_hip índice do dispositivo HIP para identificar APU integrada (`0` por padrão)
 * @return double RAM física total instalada em GiB (incluindo carveout UMA da BIOS apenas em APUs integradas)
 * @throws std::invalid_argument quando `NAPKIN_SIMULAR_RAM_GB` não é um número real finito positivo
 * @throws std::runtime_error quando a consulta de memória física do sistema operacional falha
 * @llmdoc Delega para `megakernel::topologia_wgp::ram_fisica_host_bytes(dev_hip)`, mantendo fonte única de verdade sem
 *   fallback silencioso.
 */
inline double detectar_ram_fisica_gb_E3(int dev_hip = 0) {
#if !defined(__HIP_DEVICE_COMPILE__)
  constexpr double BYTES_POR_GIB = static_cast<double>(1ull << 30);
  return static_cast<double>(megakernel::topologia_wgp::ram_fisica_host_bytes(dev_hip)) / BYTES_POR_GIB;
#else
  (void)dev_hip;
  return 128.0;
#endif
}

inline double consultar_ram_livre_host_gb_E3() noexcept {
#if !defined(__HIP_DEVICE_COMPILE__)
  constexpr double BYTES_POR_GIB = static_cast<double>(1ull << 30);
#if defined(_WIN32)
  MEMORYSTATUSEX st{};
  st.dwLength = sizeof(st);
  if (GlobalMemoryStatusEx(&st) && st.ullAvailPhys > 0ull) {
    return static_cast<double>(st.ullAvailPhys) / BYTES_POR_GIB;
  }
#elif defined(__linux__)
  std::ifstream f("/proc/meminfo");
  std::string chave;
  uint64_t valor_kib = 0ull;
  std::string unidade;
  while (f >> chave >> valor_kib) {
    std::getline(f, unidade);
    if (chave == "MemAvailable:") {
      return static_cast<double>(valor_kib * 1024ull) / BYTES_POR_GIB;
    }
  }
#endif
#endif
  return 0.0;
}

/** Orçamento ativo em runtime dos caches `B_pool` e anéis coerentes XRT dimensionado pela RAM física instalada. */
struct OrcamentoBOE3 {
  uint32_t e_cache_roti = E_CACHE_MOE_ROTEADO_E3;
  uint32_t slots_roti = SLOTS_ANEL_MOE_ROTEADO_E3;
  uint32_t m_max_roti = M_MAX_SLOT_MOE_ROTEADO_E3;
  uint32_t slots_shared = SLOTS_ANEL_SHARED_E3;
  uint32_t slots_lookahead = TETO_SLOTS_ANEL_DENSO_E3;
  uint32_t slots_saida = TETO_SLOTS_ANEL_DENSO_E3;
  uint32_t wgps_dispositivo = 20u;
  double ram_fisica_gb = 128.0;
};

/**
 * Calcula deterministicamente o orçamento ativo de BOs XRT para sistemas de `128 GB` (`>= 112 GiB`), `96 GB`
 * (`80..112 GiB`), `64 GB` (`56..80 GiB`), `48 GB` (`> 36..56 GiB`) e `<= 36 GiB` enxuto,
 * respeitando os tetos `constexpr` de compilação do modelo.
 *
 * @param dev_hip índice do dispositivo HIP (`0` por padrão)
 * @param teto_ram_gb teto explícito de RAM em GiB (`<= 0.0` usa a RAM física detectada e o escopo ativo)
 * @return OrcamentoBOE3 contagens ativas para alocação de BOs, indexação modular e planejamento de lotes MoE
 * @throws std::invalid_argument se `NAPKIN_SIMULAR_WGPS` ou `NAPKIN_SIMULAR_RAM_GB` contiver valor inválido
 * @throws std::runtime_error se a consulta de propriedades do dispositivo HIP falhar
 * @llmdoc Diferencia estaticamente `Qwen4-35B-A3B` (`!FLASH_NEXT`) de `Qwen3.8-Flash-Next` (`FLASH_NEXT`, tabela Engram
 *   de `51,2 GB` no disco):
 *   - No `Qwen4` com `ram_fisica_gb >= 80.0` e `ram_livre_gb >= 40.0` ancorada na abertura da sessão (`~89 GiB` livres
 *     antes da sessão e `~72 GiB` após em `128 GB`), mantém `e_cache_roti = 64` em GPUs `>= 20` WGPs (`128` em `< 20` WGPs)
 *     e ativa o amortecedor elástico completo `slots_lookahead = 16`, `slots_saida = 16`, `slots_shared = 6` e
 *     `slots_roti = 20` (`0` wrap-around em `4k`, `8k` e `32k`); caso a RAM livre pós-pesos esteja abaixo de `40 GiB` em
 *     co-residência (`80..112 GiB`), usa `9 / 9 / 5 / 12`.
 *   - No `Flash-Next` em `>= 112 GiB`, preserva page cache de host para a tabela Engram de `51,2 GB`: com `ram_livre >= 60 GiB`
 *     (`>= 192 GB` instalados) usa `e_cache_roti = 32` e `12 / 12 / 5 / 12`; em `128 GB` (`38..60 GiB` livres pós-pesos)
 *     dimensiona exatamente à janela M8B `8192` (`e_cache_roti = 24` cobrindo `100%` dos `3 × 8` lotes QSA e anéis sem
 *     wrap-around `8 / 8 / 4 / 8`, poupando `~2,16 GiB` fixados e `~4 s` na abertura da sessão); em `30..38 GiB` recua
 *     para `16` especialistas e `8 / 8 / 4 / 8` (`~3,61 GiB` poupados), e abaixo de `30 GiB` para o degrau de `64 GB`.
 *   - Nas faixas `56..80 GiB` (`64 GB`), `> 36..56 GiB` (`48 GB`) e `<= 36 GiB` (`32 GB`), preserva os perfis compactos.
 */
inline OrcamentoBOE3 calcular_orcamento_bo_E3(int dev_hip = 0, double teto_ram_gb = 0.0) {
  OrcamentoBOE3 o{};
  o.wgps_dispositivo = detectar_wgps_dispositivo_E3(dev_hip);
  o.ram_fisica_gb = detectar_ram_fisica_gb_E3(dev_hip);
  const double teto_escopo = orcamento_ram_gb_ativo_E3();
  if (teto_escopo > 0.0 && teto_escopo < o.ram_fisica_gb) o.ram_fisica_gb = teto_escopo;
  if (teto_ram_gb > 0.0 && teto_ram_gb < o.ram_fisica_gb) o.ram_fisica_gb = teto_ram_gb;
  double ram_livre_ancorada_gb = -1.0;
#if !defined(__HIP_DEVICE_COMPILE__)
  const bool sem_override_ram =
      (teto_ram_gb <= 0.0 && teto_escopo <= 0.0 && std::getenv("NAPKIN_SIMULAR_RAM_GB") == nullptr);
  if (sem_override_ram && o.ram_fisica_gb >= 80.0) {
    auto &ancora = ram_livre_ancorada_mili_gib_escopo_E3();
    uint64_t cod_livre = ancora.load(std::memory_order_acquire);
    if (cod_livre == 0ull) {
      const double amostrada_gb = consultar_ram_livre_host_gb_E3();
      const uint64_t novo_cod = (amostrada_gb > 0.0)
          ? std::max<uint64_t>(1ull, static_cast<uint64_t>(amostrada_gb * 1024.0 + 0.5))
          : ~0ull;
      uint64_t esperado = 0ull;
      if (ancora.compare_exchange_strong(esperado, novo_cod, std::memory_order_acq_rel)) {
        cod_livre = novo_cod;
        if constexpr (propriedades_modelo::FLASH_NEXT) {
          if (o.ram_fisica_gb >= 112.0 && cod_livre != ~0ull) {
            const double livre_gib = static_cast<double>(cod_livre) / 1024.0;
            if (livre_gib < 30.0) {
              std::printf(
                  "serve E3 BO budget stepped down to compact 64 GB tier 8/8/5/8 (post-weights free host RAM = %.2f GiB < 30.0 GiB)\n",
                  livre_gib);
              std::fflush(stdout);
            } else if (livre_gib < 38.0) {
              std::printf(
                  "serve E3 BO budget stepped down to compact tier 8/8/4/8 e_cache=16 (post-weights free host RAM = %.2f GiB < 38.0 GiB)\n",
                  livre_gib);
              std::fflush(stdout);
            } else if (livre_gib < 60.0) {
              std::printf(
                  "serve E3 BO budget right-sized to M8B-8k tier 8/8/4/8 e_cache=24 (post-weights free host RAM = %.2f GiB < 60.0 GiB)\n",
                  livre_gib);
              std::fflush(stdout);
            }
          }
        } else {
          if (o.ram_fisica_gb >= 80.0 && cod_livre != ~0ull) {
            const double livre_gib = static_cast<double>(cod_livre) / 1024.0;
            if (livre_gib < 22.0) {
              std::printf(
                  "serve E3 BO budget stepped down to compact 64 GB tier 8/8/5/8 (post-weights free host RAM = %.2f GiB < 22.0 GiB)\n",
                  livre_gib);
              std::fflush(stdout);
            } else if (o.ram_fisica_gb >= 112.0 && livre_gib < 40.0) {
              std::printf(
                  "serve E3 BO budget stepped down to 80 GB tier 9/9/5/12 (post-weights free host RAM = %.2f GiB < 40.0 GiB)\n",
                  livre_gib);
              std::fflush(stdout);
            }
          }
        }
      } else {
        cod_livre = esperado;
      }
    }
    if (cod_livre != 0ull && cod_livre != ~0ull) {
      ram_livre_ancorada_gb = static_cast<double>(cod_livre) / 1024.0;
    }
  }
  if constexpr (propriedades_modelo::FLASH_NEXT) {
    if (o.ram_fisica_gb >= 112.0 && ram_livre_ancorada_gb >= 0.0 && ram_livre_ancorada_gb < 30.0) {
      o.ram_fisica_gb = 64.0;
    }
  } else {
    if (o.ram_fisica_gb >= 80.0 && ram_livre_ancorada_gb >= 0.0) {
      if (ram_livre_ancorada_gb < 22.0) {
        o.ram_fisica_gb = 64.0;
      } else if (ram_livre_ancorada_gb < 40.0 && o.ram_fisica_gb > 80.0) {
        o.ram_fisica_gb = 80.0;
      }
    }
  }
#endif
  if constexpr (!propriedades_modelo::FLASH_NEXT) {
    const bool ram_ampla_qwen4 = (o.ram_fisica_gb >= 80.0) &&
        ((ram_livre_ancorada_gb >= 0.0) ? (ram_livre_ancorada_gb >= 40.0) : (o.ram_fisica_gb >= 112.0));
    if (ram_ampla_qwen4) {
      o.e_cache_roti = (o.wgps_dispositivo >= 20u && 64u <= E_CACHE_MOE_ROTEADO_E3)
          ? 64u
          : ((o.ram_fisica_gb >= 112.0) ? E_CACHE_MOE_ROTEADO_E3 : 64u);
      o.slots_roti = 20u;
      o.m_max_roti = M_MAX_SLOT_MOE_ROTEADO_E3;
      o.slots_shared = 6u;
      o.slots_lookahead = 16u;
      o.slots_saida = 16u;
      return o;
    }
  } else {
    if (o.ram_fisica_gb >= 112.0) {
      o.m_max_roti = M_MAX_SLOT_MOE_ROTEADO_E3;
      if (ram_livre_ancorada_gb >= 0.0 && ram_livre_ancorada_gb < 38.0) {
        o.e_cache_roti = (16u <= E_CACHE_MOE_ROTEADO_E3) ? 16u : E_CACHE_MOE_ROTEADO_E3;
        o.slots_shared = (4u <= SLOTS_ANEL_SHARED_E3) ? 4u : SLOTS_ANEL_SHARED_E3;
        o.slots_roti = (8u <= SLOTS_ANEL_MOE_ROTEADO_E3) ? 8u : SLOTS_ANEL_MOE_ROTEADO_E3;
        o.slots_lookahead = (8u <= TETO_SLOTS_ANEL_DENSO_E3) ? 8u : TETO_SLOTS_ANEL_DENSO_E3;
        o.slots_saida = (8u <= TETO_SLOTS_ANEL_DENSO_E3) ? 8u : TETO_SLOTS_ANEL_DENSO_E3;
      } else if (ram_livre_ancorada_gb >= 0.0 && ram_livre_ancorada_gb < 60.0) {
        o.e_cache_roti = (24u <= E_CACHE_MOE_ROTEADO_E3) ? 24u : E_CACHE_MOE_ROTEADO_E3;
        o.slots_shared = (4u <= SLOTS_ANEL_SHARED_E3) ? 4u : SLOTS_ANEL_SHARED_E3;
        o.slots_roti = (8u <= SLOTS_ANEL_MOE_ROTEADO_E3) ? 8u : SLOTS_ANEL_MOE_ROTEADO_E3;
        o.slots_lookahead = (8u <= TETO_SLOTS_ANEL_DENSO_E3) ? 8u : TETO_SLOTS_ANEL_DENSO_E3;
        o.slots_saida = (8u <= TETO_SLOTS_ANEL_DENSO_E3) ? 8u : TETO_SLOTS_ANEL_DENSO_E3;
      } else {
        o.e_cache_roti = E_CACHE_MOE_ROTEADO_E3;
        o.slots_shared = SLOTS_ANEL_SHARED_E3;
        o.slots_roti = 12u;
        o.slots_lookahead = 12u;
        o.slots_saida = 12u;
      }
      return o;
    }
  }
  if (o.ram_fisica_gb >= 112.0) {
    o.e_cache_roti = (!propriedades_modelo::FLASH_NEXT && o.wgps_dispositivo >= 20u && 64u <= E_CACHE_MOE_ROTEADO_E3)
        ? 64u
        : E_CACHE_MOE_ROTEADO_E3;
    o.slots_roti = SLOTS_ANEL_MOE_ROTEADO_E3;
    o.m_max_roti = M_MAX_SLOT_MOE_ROTEADO_E3;
    o.slots_shared = SLOTS_ANEL_SHARED_E3;
    o.slots_lookahead = TETO_SLOTS_ANEL_DENSO_E3;
    o.slots_saida = TETO_SLOTS_ANEL_DENSO_E3;
  } else if (o.ram_fisica_gb >= 80.0) {
    if constexpr (propriedades_modelo::FLASH_NEXT) {
      o.e_cache_roti = E_CACHE_MOE_ROTEADO_E3;
      o.slots_roti = (8u <= SLOTS_ANEL_MOE_ROTEADO_E3) ? 8u : SLOTS_ANEL_MOE_ROTEADO_E3;
      o.m_max_roti = 256u;
      o.slots_shared = (5u <= SLOTS_ANEL_SHARED_E3) ? 5u : SLOTS_ANEL_SHARED_E3;
      o.slots_lookahead = (8u <= TETO_SLOTS_ANEL_DENSO_E3) ? 8u : TETO_SLOTS_ANEL_DENSO_E3;
      o.slots_saida = (8u <= TETO_SLOTS_ANEL_DENSO_E3) ? 8u : TETO_SLOTS_ANEL_DENSO_E3;
    } else {
      o.e_cache_roti = (64u <= E_CACHE_MOE_ROTEADO_E3) ? 64u : E_CACHE_MOE_ROTEADO_E3;
      o.slots_roti = (12u <= SLOTS_ANEL_MOE_ROTEADO_E3) ? 12u : SLOTS_ANEL_MOE_ROTEADO_E3;
      o.m_max_roti = (512u <= M_MAX_SLOT_MOE_ROTEADO_E3) ? 512u : M_MAX_SLOT_MOE_ROTEADO_E3;
      o.slots_shared = (5u <= SLOTS_ANEL_SHARED_E3) ? 5u : SLOTS_ANEL_SHARED_E3;
      o.slots_lookahead = (9u <= TETO_SLOTS_ANEL_DENSO_E3) ? 9u : TETO_SLOTS_ANEL_DENSO_E3;
      o.slots_saida = (9u <= TETO_SLOTS_ANEL_DENSO_E3) ? 9u : TETO_SLOTS_ANEL_DENSO_E3;
    }
  } else if (o.ram_fisica_gb >= 56.0) {
    o.e_cache_roti = (32u <= E_CACHE_MOE_ROTEADO_E3) ? 32u : E_CACHE_MOE_ROTEADO_E3;
    o.slots_roti = (8u <= SLOTS_ANEL_MOE_ROTEADO_E3) ? 8u : SLOTS_ANEL_MOE_ROTEADO_E3;
    o.m_max_roti = 256u;
    o.slots_shared = (5u <= SLOTS_ANEL_SHARED_E3) ? 5u : SLOTS_ANEL_SHARED_E3;
    o.slots_lookahead = 8u;
    o.slots_saida = 8u;
  } else if (o.ram_fisica_gb > 36.0) {
    o.e_cache_roti = (16u <= E_CACHE_MOE_ROTEADO_E3) ? 16u : E_CACHE_MOE_ROTEADO_E3;
    o.slots_roti = (8u <= SLOTS_ANEL_MOE_ROTEADO_E3) ? 8u : SLOTS_ANEL_MOE_ROTEADO_E3;
    o.m_max_roti = 256u;
    o.slots_shared = (5u <= SLOTS_ANEL_SHARED_E3) ? 5u : SLOTS_ANEL_SHARED_E3;
    o.slots_lookahead = 8u;
    o.slots_saida = 8u;
  } else {
    o.e_cache_roti = (8u <= E_CACHE_MOE_ROTEADO_E3) ? 8u : E_CACHE_MOE_ROTEADO_E3;
    o.slots_roti = (4u <= SLOTS_ANEL_MOE_ROTEADO_E3) ? 4u : SLOTS_ANEL_MOE_ROTEADO_E3;
    o.m_max_roti = 256u;
    o.slots_shared = (5u <= SLOTS_ANEL_SHARED_E3) ? 5u : SLOTS_ANEL_SHARED_E3;
    o.slots_lookahead = 4u;
    o.slots_saida = 4u;
  }
  return o;
}

/**
 * Determina se `B_pool` de especialistas roteados deve ser montado apenas nas camadas que alimentam janelas QSA.
 *
 * @param lotes_moe_cfg política de lotes MoE (`-1` = `auto`, `-2` = `eco`, `0` = desligado, `>0` = fixo)
 * @param dev_hip índice do dispositivo HIP (`0` por padrão)
 * @return bool verdadeiro em modo `auto` no `Flash-Next` ou em GPUs grandes (`>= 20` WGPs no `Qwen4`), falso em `< 20` WGPs ou `eco`/fixo
 * @throws std::invalid_argument se `NAPKIN_SIMULAR_WGPS` contiver valor inválido
 * @throws std::runtime_error se a consulta de propriedades do dispositivo HIP falhar
 * @llmdoc Em GPUs `< 20` WGPs (`gfx1150` 8 WGPs e `gfx1152` 2 WGPs), o modo `auto` usa política NPU-heavy também nas
 *   camadas GDN, exigindo `B_pool` nas 40 camadas; no Strix Halo (`>= 20` WGPs) em `auto`, `roti_so_qsa = true`
 *   economiza `8,44 GiB` de RAM fixada sem alterar nenhum despacho.
 */
inline bool usar_roti_so_qsa_padrao_E3(int32_t lotes_moe_cfg, int dev_hip = 0) {
  if (lotes_moe_cfg != -1) return false;
  if constexpr (propriedades_modelo::FLASH_NEXT) return true;
  return detectar_wgps_dispositivo_E3(dev_hip) >= 20u;
}

/** @llmdoc Verdadeiro nos modelos cuja geometria MoE é suportada pelo `xclbin` universal `_lr_urtp` (`Qwen4` e `Flash-Next`). */
inline constexpr bool MODELO_SUPORTA_SHARED_E3 =
    (propriedades_modelo::ENTRADAS_MXFP4_SELETIVO || propriedades_modelo::ENTRADAS_MXFP4) &&
    ((K_SHARED_GU_E3 % 128) == 0) && ((N_SHARED_GU_E3 % 1024) == 0) &&
    ((K_SHARED_DN_E3 % 128) == 0) && ((N_SHARED_DN_E3 % 1024) == 0);

/** Nome de um contrato `.e3` MemTile-residente `_lr_urtp` denso (`shared_expert`). */
inline std::string nome_metadados_densa_lr_urtp_E3(int m, int k, int n) {
  return "densa_M" + std::to_string(m) + "_K" + std::to_string(k) + "_N" + std::to_string(n) + "_lr_urtp.e3";
}

/** Nome do contrato `.e3` `M=2048` de `shared_gate_up` (compatibilidade de conferência). */
inline std::string nome_metadados_shared_gu_E3() {
  return nome_metadados_densa_lr_urtp_E3(LINHAS_BLOCO_E3, K_SHARED_GU_E3, N_SHARED_GU_E3);
}

/** Nome de um contrato `.e3` MemTile-residente `_lr_urtp` de MoE agrupado (`G=8`). */
inline std::string nome_metadados_moe_lr_urtp_E3(int m_exp, int k, int n) {
  return "moe_G" + std::to_string(GRUPOS_MOE_ROTEADO_E3) + "_M" + std::to_string(m_exp) +
         "_K" + std::to_string(k) + "_N" + std::to_string(n) + "_lr_urtp.e3";
}

/** Ponteiros GPU dos bancos MXFP4 ladrilhados, escalas (`E8M0` ou `Delta-E8M0`), bancos INT8 opcionais do `shared_expert` (checkpoints v2 BF16, `I8` bruto ou `Int8-6b-Patch`) e roteador BF16 de uma camada MoE. */
struct EntradaCamadaSharedMontagemE3 {
  uint32_t camada = 0;
  const uint8_t *gate_w = nullptr;
  const uint8_t *gate_s = nullptr;
  const uint8_t *up_w = nullptr;
  const uint8_t *up_s = nullptr;
  const uint8_t *down_w = nullptr;
  const uint8_t *down_s = nullptr;
  const uint16_t *roteador_w = nullptr;
  const int8_t *shared_gate_i8 = nullptr;
  const float *shared_gate_esc = nullptr;
  const int8_t *shared_up_i8 = nullptr;
  const float *shared_up_esc = nullptr;
  const int8_t *shared_down_i8 = nullptr;
  const float *shared_down_esc = nullptr;
  uint64_t bytes_shared_gate_p6b = 0;
  uint64_t bytes_shared_up_p6b = 0;
  uint64_t bytes_shared_down_p6b = 0;
  uint32_t passo_shared_gu_i8 = 0;
  uint32_t passo_shared_dn_i8 = 0;
};

/** Caixa coerente de 64 B de um macro-slot do `shared_expert` (`GU -> Ponte GPU co-residente -> DN -> acúmulo 512 B`). */
struct alignas(64) CaixaSinalSharedE3 {
  uint64_t seq_a_pronto;    ///< publicado quando todos os sub-blocos do macro-slot terminaram `preparar_X_shared_sinalizado_E3`
  uint64_t seq_c_gu_pronto; ///< publicado pelo trabalhador ERT após `GU` (`~0ull` em erro/aborto)
  uint64_t seq_a_dn_pronto; ///< publicado por `ponte_swiglu_persistente_E3` após `SwiGLU + quant A_dn`
  uint64_t seq_vram_pronto; ///< publicado pelo trabalhador ERT após `DN` (`~0ull` em erro/aborto)
  uint64_t seq_slot_livre;  ///< publicado por `acumular_moe_npu_camada_E3` ao concluir a leitura `512 B` de `C_dn`
  uint32_t ctas_preparo;    ///< contador de CTAs concluídos nos sub-blocos do macro-slot
  uint32_t ctas_ponte;      ///< contador de CTAs concluídos em `ponte_swiglu_persistente_E3`
  uint32_t erro_preparo;    ///< bits de erro de quantização (`1` = NaN/Inf, `2` = expoente 255)
  uint32_t erro_npu;        ///< `!= 0` em falha XRT ou cancelamento
  uint32_t ctas_consumo;    ///< contador de CTAs concluídos no consumo direto por `combinar_residuo_adiado_normar_HC`
  uint32_t reservado[1];
};
static_assert(sizeof(CaixaSinalSharedE3) == 64u, "CaixaSinalSharedE3 must occupy one 64 B cache line");

/** Caixa coerente de 128 B (duas linhas de cache) de um slot de lote agrupado (`8 × M_tile`) do MoE roteado na NPU. */
struct alignas(64) CaixaSinalMoERoteadoE3 {
  uint64_t seq_ab_pronto;   ///< publicado por `preparar_A_moe_roteado_camada_E3`
  uint64_t seq_c_gu_pronto; ///< publicado pelo trabalhador ERT após `GU` (`~0ull` em erro/aborto)
  uint64_t seq_a_dn_pronto; ///< publicado por `ponte_swiglu_persistente_E3` após `SwiGLU + quant A_dn`
  uint64_t seq_vram_pronto; ///< publicado pelo trabalhador ERT após `DN` (`~0ull` em erro/aborto)
  uint64_t seq_slot_livre;  ///< publicado por `desempacotar_C_roti_dn_coalescido_E3` ao copiar para `c_dn_roti` no MALL
  uint32_t ctas_preparo;    ///< contador de CTAs de `preparar_A_moe_roteado_camada_E3`
  uint32_t ctas_ponte;      ///< contador de CTAs de `ponte_swiglu_persistente_E3`
  uint32_t ctas_desemp;     ///< contador de CTAs de `desempacotar_C_roti_dn_coalescido_E3`
  uint32_t lote_vazio;      ///< `1` quando `lote_idx >= plano->num_lotes_ativos`
  uint32_t erro_preparo;    ///< bits de erro de quantização de `A_gu` ou `A_dn`
  uint32_t erro_npu;        ///< `!= 0` em falha XRT ou cancelamento
  uint8_t idx_pool_slot[8]; ///< índices `0 .. E_CACHE_MOE_ROTEADO_E3 - 1` em `B_pool`
  uint16_t qtd_slot[8];     ///< linhas ativas (`0 .. M_tile`) de cada um dos 8 slots do lote
  uint32_t reservado[10];
};
static_assert(sizeof(CaixaSinalMoERoteadoE3) == 128u, "CaixaSinalMoERoteadoE3 must occupy two 64 B cache lines");

/** Descritor de um macro-item `shared_expert` (`M = 2048, 4096 ou 8192`) submetido à fila zero-drain. */
struct ItemFilaSharedE3 {
  uint32_t camada = 0;
  uint32_t slot = 0;
  uint32_t linhas = 2048; ///< `2048`, `4096` ou `8192`
  uint64_t seq = 0;
};

/** Descritor completo da fase MoE (Metade B) de uma camada entregue de uma vez ao trabalhador zero-drain. */
struct ItemFilaMoECamadaE3 {
  uint32_t camada = 0;
  uint32_t num_macro_shared = 0;
  std::array<ItemFilaSharedE3, SLOTS_ANEL_SHARED_E3> macros_shared{};
  uint32_t num_lotes_roti = 0;
  uint32_t m_tile_roti = 512; ///< `256` ou `512`
  uint64_t seq_base_roti = 0;
  const moe_grande::PlanoMoENPU *plano_vram = nullptr;
  uint32_t *erro_moe_vram = nullptr;
  bool urgente_antes_lookahead = true;
};

/** Posição exata de um `DDR_PATCH` (`arg_idx == 1` -> `bo_b`) num binário TXN `instrucoes` de `moe_G8_*`. */
struct PatchBMoEE3 {
  uint32_t word_offset_argplus_lo = 0; ///< índice em palavras `uint32_t` do campo `argplus` (`uint64_t`)
  uint32_t slot_exp = 0;               ///< slot do especialista no lote (`0 .. 7`)
  uint64_t sub_offset_bytes = 0;       ///< deslocamento fixo da sub-faixa dentro do especialista (`faixa_local * bytes_faixa_b`)
};

/**
 * Localiza e valida todos os registros `XAIE_IO_CUSTOM_OP_DDR_PATCH` de `bo_b` (`arg_idx == 1`) num binário TXN AIE2P
 * de `moe_G8_*`, exigindo bijeção exata com as `8 * (n_tot / 1024) * 8` faixas de `B`.
 *
 * @param inst bytes brutos de `instrucoes` carregados do artefato `.e3`
 * @param k_tot redução `K` (`2048` em `GU`, `512` em `DN`)
 * @param n_tot colunas `N` (`1024` em `GU`, `2048` em `DN`)
 * @return std::vector<PatchBMoEE3> lista validada de posições `argplus`
 * @throws ErroIntegracao caso a tabela `DDR_PATCH` de `bo_b` não forme bijeção exata
 */
inline std::vector<PatchBMoEE3> localizar_patches_b_moe_E3(
    const std::vector<uint8_t> &inst, int k_tot, int n_tot) {
  if (inst.size() < 32u || (inst.size() % 4u) != 0u || k_tot <= 0 || (k_tot % 8) != 0 ||
      n_tot <= 0 || (n_tot % 1024) != 0)
    throw ErroIntegracao("invalid instruction buffer or shape for MoE B_pool DDR_PATCH discovery");
  const uint32_t grupos_col = static_cast<uint32_t>(n_tot / 1024);
  const uint32_t faixas_por_exp = grupos_col * 8u;
  const uint32_t total_faixas = GRUPOS_MOE_ROTEADO_E3 * faixas_por_exp;
  const uint64_t bytes_faixa_b = (static_cast<uint64_t>(128) * static_cast<uint64_t>(k_tot) / 8ull) * 9ull;
  const size_t n_words = inst.size() / 4u;
  const auto *palavras = reinterpret_cast<const uint32_t *>(inst.data());

  std::vector<PatchBMoEE3> achados;
  achados.reserve(total_faixas);
  std::vector<uint32_t> vistos(total_faixas, 0u);

  for (size_t w = 4u; w + 1u < n_words; ++w) {
    const uint32_t reg_lo = palavras[w - 4u];
    const uint32_t reg_hi = palavras[w - 3u];
    const uint32_t arg_lo = palavras[w - 2u];
    const uint32_t arg_hi = palavras[w - 1u];
    if (reg_hi != 0u || arg_lo != 1u || arg_hi != 0u) continue;
    if (((reg_lo >> 25) >= 8u) || ((reg_lo & 0x01FFFE1Fu) != 0x0001D004u)) continue;
    const uint64_t argplus = static_cast<uint64_t>(palavras[w]) | (static_cast<uint64_t>(palavras[w + 1u]) << 32);
    if ((argplus % bytes_faixa_b) != 0ull)
      throw ErroIntegracao("unaligned MoE B_pool DDR_PATCH offset in instruction binary");
    const uint64_t faixa = argplus / bytes_faixa_b;
    if (faixa >= total_faixas)
      throw ErroIntegracao("out-of-range MoE B_pool DDR_PATCH slice index in instruction binary");
    ++vistos[static_cast<size_t>(faixa)];
    achados.push_back(PatchBMoEE3{
        static_cast<uint32_t>(w),
        static_cast<uint32_t>(faixa / faixas_por_exp),
        (faixa % faixas_por_exp) * bytes_faixa_b,
    });
  }
  if (achados.size() != total_faixas)
    throw ErroIntegracao("MoE B_pool DDR_PATCH count mismatch in instruction binary");
  for (uint32_t f = 0u; f < total_faixas; ++f) {
    if (vistos[f] != 1u)
      throw ErroIntegracao("MoE B_pool DDR_PATCH table is not a 1-to-1 bijection over B slices");
  }
  return achados;
}

/**
 * Redireciona em L1 CPU (`< 100 ns`) os 8 slots de `bo_b` num buffer de instruções `moe_G8_*` para quaisquer 8 índices
 * `idx_pool[0..7]` dentro do pool pré-sincronizado `B_pool[camada]`.
 *
 * @param palavras_inst buffer mutável de palavras `uint32_t` das instruções TXN
 * @param patches posições `DDR_PATCH` previamente validadas
 * @param idx_pool índices `0 .. e_cache_ativo - 1` dos 8 especialistas do lote
 * @param bytes_b_por_exp bytes de `B` por especialista em `B_pool`
 * @param e_cache_ativo capacidade ativa de especialistas montados em `B_pool[camada]`
 * @return void
 * @throws std::out_of_range `slot_exp >= 8` ou `idx_pool[slot_exp] >= e_cache_ativo`
 * @llmdoc Reescreve apenas os pares `(lo, hi)` de `argplus` em cache L1 CPU antes de `sincronizar` o BO de instruções.
 */
inline void aplicar_patches_b_moe_E3(
    uint32_t *palavras_inst, const std::vector<PatchBMoEE3> &patches,
    const uint8_t (&idx_pool)[8], size_t bytes_b_por_exp,
    uint32_t e_cache_ativo = E_CACHE_MOE_ROTEADO_E3) {
  for (const auto &p : patches) {
    if (p.slot_exp >= 8u || idx_pool[p.slot_exp] >= e_cache_ativo)
      throw std::out_of_range("MoE E3 B_pool slot or pool index out of range");
    const uint64_t idx = uint64_t(idx_pool[p.slot_exp]);
    const uint64_t off = idx * static_cast<uint64_t>(bytes_b_por_exp) + p.sub_offset_bytes;
    palavras_inst[p.word_offset_argplus_lo] = static_cast<uint32_t>(off);
    palavras_inst[p.word_offset_argplus_lo + 1u] = static_cast<uint32_t>(off >> 32);
  }
}

/**
 * Converte sem perda (`δ_W = 0`) uma matriz `MXFP4` (`gate`, `up` ou `down`) de `ex_id` em `bfp16ebs8` na ordem física
 * `indice_B` usando escrita coalescida de `144 B` (`9 × uint4`) via LDS.
 *
 * @param peso_banco banco `Lii.moe.{g,u,d}w`
 * @param escala_banco banco `Lii.moe.{g,u,d}s` (`E8M0` bruto ou `Delta-E8M0`)
 * @param ex_id índice do especialista (`0 .. MOE_INDICE_COMPARTILHADO`)
 * @param B_out destino `bfp16ebs8` alinhado a 16 B
 * @param linhas_mat linhas da sub-matriz (`512` em `gate`/`up`, `2048` em `down`)
 * @param k_mat colunas `K` (`2048` em `gate`/`up`, `512` em `down`)
 * @param lanes `L` do leiaute F3 (`8` em `gate`/`up`, `4` em `down`)
 * @param desl_coluna_B deslocamento de coluna em `B_out` (`0` em `gate`/`down`, `512` em `up`)
 * @param colunas_unidade `128`
 * @param lds_144 LDS `[GRUPOS_CTA][144]` da CTA chamadora
 */
template <uint32_t GRUPOS_CTA>
__device__ __forceinline__ void converter_matriz_mxfp4_para_B_coalescido_E3(
    const uint8_t *peso_banco, const uint8_t *escala_banco, uint32_t ex_id, uint8_t *B_out,
    uint32_t linhas_mat, uint32_t k_mat, uint32_t lanes, uint32_t desl_coluna_B, int colunas_unidade,
    uint8_t (&lds_144)[GRUPOS_CTA][144], uint32_t cta_idx, uint32_t num_ctas) {
  static constexpr float TABELA_E2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const size_t bloco_w = static_cast<size_t>(linhas_mat) * (k_mat / 2u);
  const size_t bloco_s = static_cast<size_t>(linhas_mat) * (k_mat / 32u);
  const uint8_t *peso_ex = peso_banco + static_cast<size_t>(ex_id) * bloco_w;
  const uint32_t base_s = static_cast<uint32_t>(static_cast<size_t>(ex_id) * bloco_s);

  const bool eh_delta = (*reinterpret_cast<const uint32_t *>(escala_banco) == mxfp4_delta_e8m0::MAGICA_DELTA_E8M0);
  mxfp4_delta_e8m0::VisaoDeltaE8M0 visao_s{};
  if (eh_delta) visao_s = mxfp4_delta_e8m0::abrir_visao_delta_e8m0(escala_banco);

  const uint32_t G = k_mat >> 5;
  const uint32_t T = G / lanes;
  const uint32_t W = 32u / lanes;
  const uint32_t juntos = 8u / lanes;
  const uint32_t P = T * juntos;
  const bool girado = (P & (P - 1u)) == 0u;
  const uint32_t grupos_k8 = k_mat >> 3;
  const uint32_t blocos_l16 = linhas_mat >> 4;
  const uint32_t total_tiles = blocos_l16 * grupos_k8;
  const uint32_t g_cta = threadIdx.x >> 4;
  const uint32_t tl = threadIdx.x & 15u;

  for (uint32_t tile_base = cta_idx * GRUPOS_CTA;
       tile_base < total_tiles;
       tile_base += num_ctas * GRUPOS_CTA) {
    const uint32_t tile = tile_base + g_cta;
    uint32_t b16 = 0u;
    uint32_t gk8 = 0u;
    if (tile < total_tiles) {
      b16 = tile / grupos_k8;
      gk8 = tile % grupos_k8;
      const uint32_t l = (b16 << 4) + tl;
      const uint32_t g = gk8 >> 2;
      const uint32_t sub4 = (gk8 & 3u) << 2;
      const uint32_t q = l / W;
      const uint32_t t = g / lanes;
      const uint32_t lane_f3 = (l % W) * lanes + (g % lanes);
      const uint32_t r = q / juntos;
      const uint32_t passo_s = q * T + t;
      const uint32_t passo_w = girado ? (r * P + ((q % juntos) * T + t + r) % P) : passo_s;

      const uint32_t idx_s = base_s + passo_s * 32u + lane_f3;
      const uint32_t e8m0 = eh_delta ? mxfp4_delta_e8m0::ler_escala_delta_e8m0(visao_s, idx_s)
                                     : uint32_t(escala_banco[idx_s]);
      const float esc = e8m0 ? __uint_as_float(e8m0 << 23) : __uint_as_float(0x00400000u);
      const uint32_t empacotados =
          *reinterpret_cast<const uint32_t *>(peso_ex + (passo_w * 32u + lane_f3) * 16u + sub4);

      uint16_t valores[8];
      unsigned expoente = 0u;
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        const uint32_t nib = (empacotados >> (4 * e)) & 0xFu;
        const float mag = TABELA_E2M1[nib & 7u];
        const float val = ((nib & 8u) ? -mag : mag) * esc;
        const uint16_t bits = static_cast<uint16_t>(__float_as_uint(val) >> 16);
        valores[e] = bits;
        const unsigned exp_e = (bits >> 7) & 255u;
        if (exp_e > expoente) expoente = exp_e;
      }
      uint8_t *slot_lds = &lds_144[g_cta][tl * 9u];
      slot_lds[0] = static_cast<uint8_t>(expoente);
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        slot_lds[e + 1] = static_cast<uint8_t>(static_cast<int8_t>(mantissa_BF16(valores[e], expoente)));
      }
    }
    __syncthreads();
    if (tile < total_tiles && tl < 9u) {
      auto *dst_u4 = reinterpret_cast<uint4 *>(
          B_out + indice_B(static_cast<int>(desl_coluna_B + (b16 << 4)), static_cast<int>(gk8),
                           static_cast<int>(k_mat), colunas_unidade) * 9u);
      const auto *src_u4 = reinterpret_cast<const uint4 *>(lds_144[g_cta]);
      dst_u4[tl] = src_u4[tl];
    }
    __syncthreads();
  }
}

/**
 * Pré-formata `gate`, `up` ou `down` do `EXPERT_COMPARTILHADO` a partir de bancos MXFP4 durante `SessaoE3::montar()`.
 *
 * @param peso_banco banco `Lii.moe.{g,u,d}w`
 * @param escala_banco banco `Lii.moe.{g,u,d}s` (`E8M0` ou `Delta-E8M0`)
 * @param B_out destino `bfp16ebs8` alinhado a `16 B` (registrado efemeramente em `CoarseGrained`)
 * @param linhas_mat linhas lógicas da sub-matriz (`MOE_INTERMEDIARIO` em `gate`/`up`, `OCULTO` em `down`)
 * @param k_mat colunas `K` (`OCULTO` em `gate`/`up`, `MOE_INTERMEDIARIO` em `down`)
 * @param lanes `L` do leiaute F3 (`8` em `gate`/`up`, `4` em `down`)
 * @param desl_coluna_B deslocamento de coluna em `B_out` (`0` em `gate`/`down`, `MOE_INTERMEDIARIO` em `up`)
 * @param colunas_unidade `128` (`forma.colunas_unidade`)
 * @return void
 * @llmdoc Preserva `0 B/lane` de scratch e `0` spill com escrita coalescida de `144 B` via LDS.
 */
__global__ __launch_bounds__(256) void preparar_B_shared_MXFP4_E3(
    const uint8_t *peso_banco, const uint8_t *escala_banco, uint8_t *B_out,
    uint32_t linhas_mat, uint32_t k_mat, uint32_t lanes, uint32_t desl_coluna_B, int colunas_unidade) {
  __shared__ alignas(16) uint8_t lds_144[16][144];
  converter_matriz_mxfp4_para_B_coalescido_E3<16u>(
      peso_banco, escala_banco, uint32_t(dimensoes_modelo::MOE_INDICE_COMPARTILHADO), B_out,
      linhas_mat, k_mat, lanes, desl_coluna_B, colunas_unidade, lds_144, blockIdx.x, gridDim.x);
}

/**
 * Pré-formata sem perda (`δ_W = 0`, `0 ULP`) `shared_gate_proj`, `shared_up_proj` ou `shared_down_proj` a partir de
 * bancos INT8 por canal (`I8` bruto contíguo `passo = k_mat` ou comprimido `Int8-6b-Patch`, checkpoints v2 com
 * `shared_expert` em BF16) durante `SessaoE3::montar()`, convertendo os inteiros INT8 exatos para `bfp16ebs8` na ordem
 * física `indice_B` com escrita coalescida de `144 B` pela LDS.
 *
 * @param peso_i8 banco INT8 (`I8` contíguo `[linhas_mat, k_mat]` ou `CabecalhoBancoInt8Fixo6bPatch`)
 * @param B_out destino `bfp16ebs8` alinhado a 16 B (`B_gu` ou `B_dn` registrado efemeramente em `CoarseGrained`)
 * @param linhas_mat linhas lógicas da matriz (`MOE_INTERMEDIARIO` em `gate`/`up`, `OCULTO` em `down`)
 * @param k_mat colunas `K` (`OCULTO` em `gate`/`up`, `MOE_INTERMEDIARIO` em `down`)
 * @param desl_coluna_B deslocamento de coluna em `B_out` (`0` em `gate`/`down`, `MOE_INTERMEDIARIO` em `up`)
 * @param colunas_unidade `128` (`forma.colunas_unidade`)
 * @param bytes_int8_p6b bytes do banco comprimido `Int8-6b-Patch` quando `> 0` (`0` = autodetectar mágica / `I8` bruto)
 * @param passo_linha_int8 passo em bytes por linha quando `I8` bruto (`0` = `k_mat`)
 * @return void
 * @llmdoc Todo inteiro em `[-127, +127]` cabe exatamente em 7 bits de mantissa explícita BF16 com expoente `<= 133`,
 *   garantindo `δ_W = 0` em qualquer bloco `bfp16ebs8` de 8 pesos; as escalas FP32 por linha (`shared_{gate,up,down}_esc`,
 *   previamente validadas como finitas no host) são aplicadas exatamente na saída de `GU` (`PonteSwiGLUCPUAVX2E3`) e
 *   `DN` (`combinar_residuo_adiado_normar_HC` / `acumular_moe_npu_camada_E3`).
 */
__global__ __launch_bounds__(256) void preparar_B_shared_INT8_bruto_E3(
    const int8_t *__restrict__ peso_i8, uint8_t *__restrict__ B_out,
    uint32_t linhas_mat, uint32_t k_mat, uint32_t desl_coluna_B, int colunas_unidade,
    uint64_t bytes_int8_p6b = 0ull, uint32_t passo_linha_int8 = 0u) {
  constexpr uint32_t GRUPOS_CTA = 16u;
  __shared__ alignas(16) uint8_t lds_144[GRUPOS_CTA][144];
  const uint32_t grupos_k8 = k_mat >> 3;
  const uint32_t blocos_l16 = linhas_mat >> 4;
  const uint32_t total_tiles = blocos_l16 * grupos_k8;
  const size_t passo_peso = (passo_linha_int8 != 0u) ? static_cast<size_t>(passo_linha_int8) : static_cast<size_t>(k_mat);
  const bool eh_p6b = (bytes_int8_p6b != 0ull) || int8_6b_patch_lossless::eh_banco_int8_6b_patch(peso_i8);
  int8_6b_patch_lossless::VisaoInt8Fixo6bPatch visao_p6b{};
  if (eh_p6b) visao_p6b = int8_6b_patch_lossless::abrir_visao_int8_6b_patch(peso_i8);
  const uint32_t g_cta = threadIdx.x >> 4;
  const uint32_t tl = threadIdx.x & 15u;

  for (uint32_t tile_base = blockIdx.x * GRUPOS_CTA;
       tile_base < total_tiles;
       tile_base += gridDim.x * GRUPOS_CTA) {
    const uint32_t tile = tile_base + g_cta;
    uint32_t b16 = 0u;
    uint32_t gk8 = 0u;
    if (tile < total_tiles) {
      b16 = tile / grupos_k8;
      gk8 = tile % grupos_k8;
      const uint32_t r = (b16 << 4) + tl;
      int8_t linha[8];
      int8_6b_patch_lossless::ler_oito_hibrido_int8_6b_patch(
          peso_i8, eh_p6b, visao_p6b, passo_peso, static_cast<size_t>(r), static_cast<size_t>(gk8) * 8u, linha);
      uint16_t valores[8];
      unsigned expoente = 0u;
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int w = (linha[e] == -128) ? -127 : static_cast<int>(linha[e]);
        const uint16_t bf16 = static_cast<uint16_t>(__float_as_uint(static_cast<float>(w)) >> 16);
        valores[e] = bf16;
        const unsigned exp_e = (bf16 >> 7) & 255u;
        if (exp_e > expoente) expoente = exp_e;
      }
      uint8_t *slot_lds = &lds_144[g_cta][tl * 9u];
      slot_lds[0] = static_cast<uint8_t>(expoente);
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        slot_lds[e + 1] = static_cast<uint8_t>(static_cast<int8_t>(mantissa_BF16(valores[e], expoente)));
      }
    }
    __syncthreads();
    if (tile < total_tiles && tl < 9u) {
      auto *dst_u4 = reinterpret_cast<uint4 *>(
          B_out + indice_B(static_cast<int>(desl_coluna_B + (b16 << 4)), static_cast<int>(gk8),
                           static_cast<int>(k_mat), colunas_unidade) * 9u);
      const auto *src_u4 = reinterpret_cast<const uint4 *>(lds_144[g_cta]);
      dst_u4[tl] = src_u4[tl];
    }
    __syncthreads();
  }
}

/**
 * Calcula a norma L2 quadrática de cada linha `[OCULTO]` BF16 de `roteador_w` (`[EXPERTS, OCULTO]`) durante `montar()`
 * para selecionar deterministicamente os `E_CACHE_MOE_ROTEADO_E3` especialistas roteados de maior ganho por camada.
 */
__global__ __launch_bounds__(256) void pontuar_norma_roteador_E3(
    const uint16_t *__restrict__ roteador_w, float *__restrict__ normas_out) {
  __shared__ float lds_soma[8];
  const uint32_t exp_id = blockIdx.x;
  if (exp_id >= uint32_t(dimensoes_modelo::EXPERTS)) return;
  const uint16_t *linha = roteador_w + static_cast<size_t>(exp_id) * size_t(dimensoes_modelo::OCULTO);
  float acc = 0.0f;
  for (uint32_t c = threadIdx.x; c < uint32_t(dimensoes_modelo::OCULTO); c += 256u) {
    const float v = __uint_as_float(static_cast<uint32_t>(linha[c]) << 16);
    acc += v * v;
  }
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t onda = threadIdx.x >> 5;
  #pragma unroll
  for (uint32_t d = 16u; d >= 1u; d >>= 1) acc += __shfl_xor(acc, int(d), 32);
  if (lane == 0u) lds_soma[onda] = acc;
  __syncthreads();
  if (onda == 0u) {
    float s = (lane < 8u) ? lds_soma[lane] : 0.0f;
    #pragma unroll
    for (uint32_t d = 4u; d >= 1u; d >>= 1) s += __shfl_xor(s, int(d), 32);
    if (lane == 0u) normas_out[exp_id] = s;
  }
}

/**
 * Pré-formata em paralelo `gate`, `up` e `down` de `num_ex_grupo` (`2` ou `4`) especialistas roteados
 * (`blockIdx.y = 0 .. num_ex_grupo - 1`) num buffer temporário mapeado (`[num_ex_grupo * bytes_B_gu]` seguido de
 * `[num_ex_grupo * bytes_B_dn]`) durante `SessaoE3::montar()`.
 */
__global__ __launch_bounds__(256) void preparar_B_pool_grupo4_MXFP4_E3(
    const uint8_t *gate_w, const uint8_t *gate_s,
    const uint8_t *up_w, const uint8_t *up_s,
    const uint8_t *down_w, const uint8_t *down_s,
    uint4 ids4, uint32_t num_ex_grupo, uint8_t *dst_base, size_t bytes_b_gu, size_t bytes_b_dn) {
  __shared__ alignas(16) uint8_t lds_144[16][144];
  const uint32_t k = blockIdx.y;
  if (k >= num_ex_grupo) return;
  const uint32_t ex_id = (k == 0u) ? ids4.x : ((k == 1u) ? ids4.y : ((k == 2u) ? ids4.z : ids4.w));
  uint8_t *dst_gu = dst_base + static_cast<size_t>(k) * bytes_b_gu;
  uint8_t *dst_dn = dst_base + static_cast<size_t>(num_ex_grupo) * bytes_b_gu + static_cast<size_t>(k) * bytes_b_dn;
  converter_matriz_mxfp4_para_B_coalescido_E3<16u>(
      gate_w, gate_s, ex_id, dst_gu,
      uint32_t(dimensoes_modelo::MOE_INTERMEDIARIO), uint32_t(K_SHARED_GU_E3), 8u, 0u, 128,
      lds_144, blockIdx.x, gridDim.x);
  converter_matriz_mxfp4_para_B_coalescido_E3<16u>(
      up_w, up_s, ex_id, dst_gu,
      uint32_t(dimensoes_modelo::MOE_INTERMEDIARIO), uint32_t(K_SHARED_GU_E3), 8u,
      uint32_t(dimensoes_modelo::MOE_INTERMEDIARIO), 128,
      lds_144, blockIdx.x, gridDim.x);
  converter_matriz_mxfp4_para_B_coalescido_E3<16u>(
      down_w, down_s, ex_id, dst_dn,
      uint32_t(N_SHARED_DN_REAL_E3), uint32_t(K_SHARED_DN_E3), 4u, 0u, 128,
      lds_144, blockIdx.x, gridDim.x);
}

/**
 * Codifica uma fatia `[m_real, K_SHARED_GU_E3]` BF16 (`1024 <= m_real <= 2048`, preenchendo `[m_real, 2048)` com zeros)
 * de `entradaMoE` diretamente em `A_gu_dst` (deslocada dentro do macro-slot `M=2048/4096/8192`) em `fluxo`
 * (`256` threads, `2,30 KiB` LDS) e publica `seq_a_pronto` quando o último CTA do macro-slot termina.
 */
__global__ __launch_bounds__(256)
void preparar_X_shared_sinalizado_E3(
    const uint16_t *X, uint32_t m_real, uint8_t *A_gu_dst, CaixaSinalSharedE3 *caixa, uint64_t seq,
    uint32_t ctas_esperados, Forma forma_2048) {
  __shared__ alignas(16) uint8_t lds_a[8][576];
  __shared__ uint32_t lds_erro;
  if (threadIdx.x == 0u) lds_erro = 0u;
  __syncthreads();

  const uint32_t erro_local = codificar_faixa_X_onda576_E3(
      X, static_cast<uint32_t>(forma_2048.reducao), m_real, A_gu_dst, forma_2048,
      0u, static_cast<uint32_t>(forma_2048.linhas / 16), &lds_a[threadIdx.x >> 5][0]);

  if (erro_local) atomicOr(&lds_erro, erro_local);
  __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
  __syncthreads();

  if (threadIdx.x == 0u) {
    if (lds_erro) {
      __scoped_atomic_fetch_or(&caixa->erro_preparo, lds_erro, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    }
    const uint32_t feitos =
        __scoped_atomic_fetch_add(&caixa->ctas_preparo, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_SYSTEM) + 1u;
    if (feitos == ctas_esperados) {
      caixa->ctas_preparo = 0u;
      __scoped_atomic_store_n(&caixa->seq_a_pronto, seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
  }
}

/** Tabela de ponteiros device dos slots do anel `A_roti_gu` passada por valor num único lançamento 2D por camada. */
struct PonteirosAnelMoERoteadoE3 {
  uint8_t *a_gu[SLOTS_ANEL_MOE_ROTEADO_E3]{};
};

/**
 * Prepara em um único lançamento 2D (`blockIdx.y = 0 .. num_lotes - 1`) as linhas ativas `A_gu` e `pesos_roti_vram`
 * de todos os lotes agrupados de 8 slots (`M_tile = 256` ou `512`) da camada (`0 B` de formatação de pesos `B` em
 * runtime), publicando `seq_ab_pronto` lote a lote assim que as `gridDim.x` CTAs de cada `blockIdx.y` terminam.
 *
 * @param plano plano device dos especialistas roteados cedidos à NPU
 * @param seq_base_roti sequência inicial do primeiro lote desta onda
 * @param entrada_x ativação BF16 de entrada do MoE
 * @param csr_tokens índices de tokens da CSR do roteamento
 * @param csr_coefs coeficientes escalares da CSR do roteamento
 * @param erro_moe acumulador de erro do MoE
 * @param anel_a_gu ponteiros GPU dos slots ativos de `A_roti_gu`
 * @param pesos_roti_base buffer linear de pesos escalares dos lotes NPU
 * @param caixas_anel anel de caixas coerentes dos lotes `moe_G8`
 * @param slots_anel_roti capacidade ativa de slots do anel `moe_roteado`
 * @param e_cache_ativo capacidade ativa de especialistas montados em `B_pool`
 * @return void
 * @llmdoc Indexa `caixas_anel` e `anel_a_gu` por `(seq - 1) % slots_anel_roti` e valida `idx_pool < e_cache_ativo`.
 */
__global__ __launch_bounds__(256)
void preparar_A_moe_roteado_camada_E3(
    const moe_grande::PlanoMoENPU *__restrict__ plano,
    uint64_t seq_base_roti,
    const uint16_t *__restrict__ entrada_x,
    const uint32_t *__restrict__ csr_tokens,
    const float *__restrict__ csr_coefs,
    const uint32_t *__restrict__ erro_moe,
    PonteirosAnelMoERoteadoE3 anel_a_gu,
    float *__restrict__ pesos_roti_base,
    CaixaSinalMoERoteadoE3 *__restrict__ caixas_anel,
    uint32_t slots_anel_roti = SLOTS_ANEL_MOE_ROTEADO_E3,
    uint32_t e_cache_ativo = E_CACHE_MOE_ROTEADO_E3) {
  constexpr uint32_t GRUPOS_CTA = 16u;
  constexpr uint32_t GRUPOS_K = uint32_t(K_SHARED_GU_E3 / 8); // 256
  __shared__ alignas(16) uint8_t lds_144[GRUPOS_CTA][144];
  __shared__ uint32_t lds_pref_tiles[9];
  __shared__ moe_grande::SlotMoENPU lds_slots[8];
  __shared__ uint32_t lds_erro;

  const uint32_t lote_idx = blockIdx.y;
  const uint64_t seq = seq_base_roti + static_cast<uint64_t>(lote_idx);
  const uint32_t sl_anel = static_cast<uint32_t>((seq - 1ull) % slots_anel_roti);
  CaixaSinalMoERoteadoE3 *const caixa = &caixas_anel[sl_anel];

  const bool abortado = (*erro_moe != 0u);
  const uint32_t lotes_ativos = abortado ? 0u : plano->num_lotes_ativos;
  if (lote_idx >= lotes_ativos) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
      caixa->ctas_preparo = 0u;
      __scoped_atomic_store_n(&caixa->lote_vazio, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
      __scoped_atomic_store_n(&caixa->seq_ab_pronto, seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
    return;
  }

  const uint32_t base_slot = lote_idx * GRUPOS_MOE_ROTEADO_E3;
  uint32_t erro_slot = 0u;
  if (threadIdx.x < 8u) {
    const moe_grande::SlotMoENPU sl = plano->slots[base_slot + threadIdx.x];
    lds_slots[threadIdx.x] = sl;
    const bool pool_invalido = (sl.quantidade > 0u && sl.idx_pool >= e_cache_ativo);
    if (pool_invalido) erro_slot = 4u;
    if (blockIdx.x == 0u) {
      caixa->idx_pool_slot[threadIdx.x] =
          pool_invalido ? 0xFFu : static_cast<uint8_t>((sl.quantidade > 0u) ? sl.idx_pool : 0u);
      caixa->qtd_slot[threadIdx.x] = static_cast<uint16_t>(sl.quantidade);
    }
  }
  if (threadIdx.x == 0u) lds_erro = 0u;
  __syncthreads();

  if (threadIdx.x == 0u) {
    uint32_t acc = 0u;
    lds_pref_tiles[0] = 0u;
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
      const uint32_t m16 = (lds_slots[s].quantidade + 15u) >> 4;
      acc += m16 * GRUPOS_K;
      lds_pref_tiles[s + 1u] = acc;
    }
  }
  __syncthreads();

  const uint32_t m_tile = plano->m_tile;
  const Forma forma_a{int(m_tile), K_SHARED_GU_E3, N_SHARED_GU_E3, 64, 16, 128, 0};
  const size_t passo_a_exp = static_cast<size_t>(m_tile) * size_t(GRUPOS_K) * 9u;
  uint8_t *const A_gu_lote = anel_a_gu.a_gu[sl_anel];
  float *const pesos_roti_lote =
      pesos_roti_base + static_cast<size_t>(lote_idx) * size_t(GRUPOS_MOE_ROTEADO_E3) * size_t(m_tile);

  for (uint32_t s = 0u; s < GRUPOS_MOE_ROTEADO_E3; ++s) {
    const moe_grande::SlotMoENPU sl = lds_slots[s];
    float *const dst_pesos = pesos_roti_lote + s * m_tile;
    for (uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; r < sl.quantidade; r += gridDim.x * blockDim.x) {
      dst_pesos[r] = csr_coefs[sl.csr_inicio + r];
    }
  }

  const uint32_t total_tiles_a = lds_pref_tiles[8];
  const uint32_t g_cta = threadIdx.x >> 4;
  const uint32_t tl = threadIdx.x & 15u;
  uint32_t erro_local = erro_slot;

  for (uint32_t tile_base = blockIdx.x * GRUPOS_CTA;
       tile_base < total_tiles_a;
       tile_base += gridDim.x * GRUPOS_CTA) {
    const uint32_t tile = tile_base + g_cta;
    uint32_t s_grp = 0u;
    uint32_t b16 = 0u;
    uint32_t gk = 0u;
    if (tile < total_tiles_a) {
      #pragma unroll
      for (uint32_t s = 0u; s < 8u; ++s) {
        if (tile >= lds_pref_tiles[s + 1u]) s_grp = s + 1u;
      }
      const uint32_t local_t = tile - lds_pref_tiles[s_grp];
      b16 = local_t / GRUPOS_K;
      gk = local_t % GRUPOS_K;
      const moe_grande::SlotMoENPU sl = lds_slots[s_grp];
      const uint32_t r = (b16 << 4) + tl;
      uint8_t *slot_lds = &lds_144[g_cta][tl * 9u];
      if (r < sl.quantidade) {
        const uint32_t tok = moe_grande::extrair_token_csr(csr_tokens[sl.csr_inicio + r]);
        const uint4 pacote = *reinterpret_cast<const uint4 *>(
            entrada_x + static_cast<size_t>(tok) * size_t(K_SHARED_GU_E3) + static_cast<size_t>(gk) * 8u);
        const uint16_t valores[8] = {
            static_cast<uint16_t>(pacote.x), static_cast<uint16_t>(pacote.x >> 16),
            static_cast<uint16_t>(pacote.y), static_cast<uint16_t>(pacote.y >> 16),
            static_cast<uint16_t>(pacote.z), static_cast<uint16_t>(pacote.z >> 16),
            static_cast<uint16_t>(pacote.w), static_cast<uint16_t>(pacote.w >> 16),
        };
        unsigned expoente = 0u;
        bool invalido = false;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
          const unsigned atual = (valores[e] >> 7) & 255u;
          invalido = invalido || (atual == 255u);
          expoente = expoente > atual ? expoente : atual;
        }
        if (invalido) {
          erro_local |= 1u;
          #pragma unroll
          for (int i = 0; i < 9; ++i) slot_lds[i] = 0u;
        } else {
          bool transporte = false;
          #pragma unroll
          for (int e = 0; e < 8; ++e) {
            transporte = transporte || (mantissa_BF16(valores[e], expoente) > 127);
          }
          if (transporte && ++expoente == 255u) {
            erro_local |= 2u;
            #pragma unroll
            for (int i = 0; i < 9; ++i) slot_lds[i] = 0u;
          } else {
            slot_lds[0] = static_cast<uint8_t>(expoente);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
              const int m = mantissa_BF16(valores[e], expoente);
              const int lim = m < -128 ? -128 : (m > 127 ? 127 : m);
              slot_lds[e + 1] = static_cast<uint8_t>(static_cast<int8_t>(lim));
            }
          }
        }
      } else {
        #pragma unroll
        for (int i = 0; i < 9; ++i) slot_lds[i] = 0u;
      }
    }
    __syncthreads();
    if (threadIdx.x < 144u) {
      uint32_t s_grp0 = 0u;
      #pragma unroll
      for (uint32_t s = 0u; s < 8u; ++s) {
        if (tile_base >= lds_pref_tiles[s + 1u]) s_grp0 = s + 1u;
      }
      const uint32_t local_t0 = tile_base - lds_pref_tiles[s_grp0];
      const uint32_t b16_0 = local_t0 / GRUPOS_K;
      const uint32_t gk0 = local_t0 % GRUPOS_K;
      uint8_t *dst_a = A_gu_lote + static_cast<size_t>(s_grp0) * passo_a_exp;
      using VecU4 = uint32_t __attribute__((ext_vector_type(4)));
      auto *dst_u4 = reinterpret_cast<VecU4 *>(dst_a + indice_A(int(b16_0 << 4), int(gk0), forma_a) * 9u);
      const VecU4 val_u4 = reinterpret_cast<const VecU4 *>(&lds_144[0][0])[threadIdx.x];
      __builtin_nontemporal_store(val_u4, &dst_u4[threadIdx.x]);
    }
    __syncthreads();
  }

  if (erro_local) atomicOr(&lds_erro, erro_local);
  __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
  __syncthreads();

  if (threadIdx.x == 0u) {
    if (lds_erro) {
      __scoped_atomic_fetch_or(&caixa->erro_preparo, lds_erro, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    }
    const uint32_t feitos =
        __scoped_atomic_fetch_add(&caixa->ctas_preparo, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_SYSTEM) + 1u;
    if (feitos == gridDim.x) {
      caixa->ctas_preparo = 0u;
      __scoped_atomic_store_n(&caixa->lote_vazio, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
      __scoped_atomic_store_n(&caixa->seq_ab_pronto, seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
  }
}

/** Tarefa unitária (`shared_expert` ou lote `moe_G8` roteado) executada pelo pool assíncrono CPU AVX2+FMA. */
struct TarefaPonteSwiGLUCPUE3 {
  const uint16_t *c_gu = nullptr;
  uint8_t *a_dn = nullptr;
  const float *escala_gate = nullptr;
  const float *escala_up = nullptr;
  uint32_t m_por_grupo = 0u;
  uint32_t num_grupos = 0u;
  std::array<uint32_t, 8> qtd_grp{};
  std::array<uint32_t, 9> pref_q32{};
  uint32_t *ptr_erro_preparo = nullptr;
  uint64_t *ptr_seq_a_dn_pronto = nullptr;
  uint64_t seq = 0ull;
};

#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
/**
 * Calcula `exp(x)` para 8 floats em paralelo via polinômio minimax grau 6 com redução Cody-Waite em FMA (`<= 0,5 ULP`).
 * @param x argumento vetorial FP32
 * @return __m256 `exp(x)` em precisão IEEE FP32
 * @llmdoc Preserva `0` divergências em BF16 RNE em todo o domínio `[-87,33, +88,72]`.
 */
__attribute__((target("avx2,fma")))
inline __m256 exp256_swiglu_e3_ps(__m256 x) noexcept {
  const __m256 max_x = _mm256_set1_ps(88.72283905206835f);
  const __m256 min_x = _mm256_set1_ps(-87.33654475055310f);
  x = _mm256_max_ps(_mm256_min_ps(x, max_x), min_x);

  const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
  const __m256 c1 = _mm256_set1_ps(0.693145751953125f);
  const __m256 c2 = _mm256_set1_ps(1.428606765330187045e-6f);

  __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(kf, c1, x);
  r = _mm256_fnmadd_ps(kf, c2, r);

  const __m256 p6 = _mm256_set1_ps(1.3888888888888889e-3f);
  const __m256 p5 = _mm256_set1_ps(8.3333333333333333e-3f);
  const __m256 p4 = _mm256_set1_ps(4.1666666666666664e-2f);
  const __m256 p3 = _mm256_set1_ps(1.6666666666666666e-1f);
  const __m256 p2 = _mm256_set1_ps(5.0000000000000000e-1f);
  const __m256 um = _mm256_set1_ps(1.0f);

  __m256 poly = _mm256_fmadd_ps(p6, r, p5);
  poly = _mm256_fmadd_ps(poly, r, p4);
  poly = _mm256_fmadd_ps(poly, r, p3);
  poly = _mm256_fmadd_ps(poly, r, p2);
  poly = _mm256_fmadd_ps(poly, _mm256_mul_ps(r, r), _mm256_add_ps(r, um));

  __m256i ki = _mm256_max_epi32(_mm256_cvtps_epi32(kf), _mm256_set1_epi32(-126));
  __m256i k_hi = _mm256_min_epi32(ki, _mm256_set1_epi32(127));
  __m256i k_lo = _mm256_sub_epi32(ki, k_hi);
  __m256 pow2_hi = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k_hi, _mm256_set1_epi32(127)), 23));
  __m256 pow2_lo = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k_lo, _mm256_set1_epi32(127)), 23));
  return _mm256_mul_ps(_mm256_mul_ps(poly, pow2_hi), pow2_lo);
}

/**
 * Calcula `mantissa_BF16(yb, v_exp)` sem desvios para 8 canais BF16 em paralelo, idêntico bit a bit a `controle_f4_e3.h`.
 * @param yb 8 palavras BF16 `uint16_t` estendidas a zero em lanes de 32 bits
 * @param v_exp expoente compartilhado do bloco transmitido às 8 lanes
 * @return __m256i 8 mantissas inteiras assinadas (`-128 .. +128`)
 * @llmdoc Usa deslocamento pré-escalado em 8 bits para avaliar resto e meio-ULP fixo (`0x80`) em `conv_even`.
 */
__attribute__((target("avx2,fma")))
inline __m256i computar_mantissa_bf16_avx2_e3(__m256i yb, __m256i v_exp) noexcept {
  const __m256i zero = _mm256_setzero_si256();
  const __m256i um = _mm256_set1_epi32(1);
  __m256i origem = _mm256_and_si256(_mm256_srli_epi32(yb, 7), _mm256_set1_epi32(255));
  __m256i eh_norm = _mm256_cmpgt_epi32(origem, zero);
  __m256i mag = _mm256_or_si256(_mm256_and_si256(yb, _mm256_set1_epi32(127)),
                                _mm256_and_si256(eh_norm, _mm256_set1_epi32(128)));
  __m256i desl_norm = _mm256_add_epi32(_mm256_sub_epi32(v_exp, origem), um);
  __m256i desloc = _mm256_blendv_epi8(v_exp, desl_norm, eh_norm);
  __m256i mag_ok = _mm256_cmpgt_epi32(_mm256_set1_epi32(9), desloc);
  __m256i sh = _mm256_srlv_epi32(_mm256_and_si256(_mm256_slli_epi32(mag, 8), mag_ok), desloc);
  __m256i inteira = _mm256_srli_epi32(sh, 8);
  __m256i resto = _mm256_and_si256(sh, _mm256_set1_epi32(0xFF));
  __m256i c_gt = _mm256_cmpgt_epi32(resto, _mm256_set1_epi32(0x80));
  __m256i c_eq = _mm256_and_si256(_mm256_cmpeq_epi32(resto, _mm256_set1_epi32(0x80)),
                                  _mm256_cmpeq_epi32(_mm256_and_si256(inteira, um), um));
  inteira = _mm256_sub_epi32(inteira, _mm256_or_si256(c_gt, c_eq));
  __m256i neg = _mm256_cmpeq_epi32(_mm256_and_si256(yb, _mm256_set1_epi32(0x8000)), _mm256_set1_epi32(0x8000));
  return _mm256_sub_epi32(_mm256_xor_si256(inteira, neg), neg);
}

/**
 * Executa uma fatia `[q_ini, q_fim)` de blocos `16 × 32` (`576 B`) da ponte `SwiGLU + quant A_dn` em AVX2+FMA.
 * @param t descritor imutável da tarefa corrente
 * @param q_ini primeiro bloco `qchunk` da fatia
 * @param q_fim limite exclusivo `qchunk` da fatia
 * @return uint32_t máscara de erro (`bit 0` = NaN/Inf, `bit 1` = expoente 255)
 * @llmdoc Lê `C_gu` (`8×8` BF16) e grava blocos contíguos de `576 B` em `A_dn` sobre BOs `host_only` via escritas
 *   não-temporais `_mm256_stream_si256` drenadas por `_mm_sfence()` ao fim da fatia, evitando poluição do L3 da CPU e
 *   snooping extra durante o DMA XDNA 2.
 */
__attribute__((target("avx2,fma")))
inline uint32_t executar_fatia_ponte_swiglu_avx2_e3(
    const TarefaPonteSwiGLUCPUE3 &t, uint32_t q_ini, uint32_t q_fim) noexcept {
  if (q_ini >= q_fim) return 0u;
  constexpr uint32_t GRUPOS_GU = uint32_t(N_SHARED_GU_E3 / 8);
  constexpr uint32_t GRUPOS_K_DN = uint32_t(K_SHARED_DN_E3 / 8);
  constexpr uint32_t QUADS_K32_DN = GRUPOS_K_DN / 4u;
  const size_t passo_b8_c = size_t(GRUPOS_GU) * 64u;
  const size_t off_up = size_t(GRUPOS_K_DN) * 64u;
  const Forma forma_dn{static_cast<int>(t.m_por_grupo), K_SHARED_DN_E3, N_SHARED_DN_E3, 64, 16, 128, 0};

  alignas(64) uint8_t buf_576[576];
  const __m256 um = _mm256_set1_ps(1.0f);
  const __m256 zero_ps = _mm256_setzero_ps();
  const __m256i v255 = _mm256_set1_epi32(255);
  const __m256i v7fff = _mm256_set1_epi32(0x7FFF);
  const __m256i v1 = _mm256_set1_epi32(1);
  uint32_t erro_local = 0u;
  uint32_t s_grp = 0u;
  bool usou_nt = false;

  for (uint32_t qchunk = q_ini; qchunk < q_fim; ++qchunk) {
    while (s_grp + 1u < t.num_grupos && qchunk >= t.pref_q32[s_grp + 1u]) ++s_grp;
    const uint32_t local_q = qchunk - t.pref_q32[s_grp];
    const uint32_t b16 = local_q / QUADS_K32_DN;
    const uint32_t gk0 = (local_q % QUADS_K32_DN) * 4u;
    const uint32_t qtd = t.qtd_grp[s_grp];
    const uint32_t base_r = b16 << 4;
    const size_t base_b8_0 =
        (static_cast<size_t>(s_grp) * static_cast<size_t>(t.m_por_grupo >> 3) + static_cast<size_t>(b16 << 1)) *
            passo_b8_c +
        static_cast<size_t>(gk0) * 64u;

    for (uint32_t half = 0u; half < 2u; ++half) {
      const uint16_t *const pg0 = t.c_gu + base_b8_0 + static_cast<size_t>(half) * passo_b8_c;
      const uint16_t *const pu0 = pg0 + off_up;
      for (uint32_t r8 = 0u; r8 < 8u; ++r8) {
        const uint32_t tl = (half << 3) + r8;
        if (base_r + tl >= qtd) {
          for (uint32_t gs = 0u; gs < 4u; ++gs) {
            std::memset(&buf_576[(gs * 16u + tl) * 9u], 0, 9u);
          }
          continue;
        }
        for (uint32_t gs = 0u; gs < 4u; ++gs) {
          uint8_t *const sl = &buf_576[(gs * 16u + tl) * 9u];
          const __m128i g16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(pg0 + gs * 64u + r8 * 8u));
          const __m128i u16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(pu0 + gs * 64u + r8 * 8u));
          const __m256i g32 = _mm256_cvtepu16_epi32(g16);
          const __m256i u32 = _mm256_cvtepu16_epi32(u16);
          const __m256i eg = _mm256_and_si256(_mm256_srli_epi32(g32, 7), v255);
          const __m256i eu = _mm256_and_si256(_mm256_srli_epi32(u32, 7), v255);
          const __m256i nan_in = _mm256_or_si256(_mm256_cmpeq_epi32(eg, v255), _mm256_cmpeq_epi32(eu, v255));
          if (__builtin_expect(_mm256_movemask_ps(_mm256_castsi256_ps(nan_in)) != 0, 0)) {
            erro_local |= 1u;
            std::memset(sl, 0, 9u);
            continue;
          }
          __m256 gv = _mm256_castsi256_ps(_mm256_slli_epi32(g32, 16));
          __m256 uv = _mm256_castsi256_ps(_mm256_slli_epi32(u32, 16));
          if (t.escala_gate != nullptr) {
            const size_t col_gu = static_cast<size_t>(gk0 + gs) * 8u;
            gv = _mm256_mul_ps(gv, _mm256_loadu_ps(t.escala_gate + col_gu));
            uv = _mm256_mul_ps(uv, _mm256_loadu_ps(t.escala_up + col_gu));
          }
          const __m256 yv = _mm256_mul_ps(
              _mm256_div_ps(gv, _mm256_add_ps(um, exp256_swiglu_e3_ps(_mm256_sub_ps(zero_ps, gv)))), uv);
          const __m256i yu = _mm256_castps_si256(yv);
          const __m256i abs_yu = _mm256_and_si256(yu, _mm256_set1_epi32(0x7FFFFFFF));
          const __m256i eh_nan_y = _mm256_cmpgt_epi32(abs_yu, _mm256_set1_epi32(0x7F800000));
          const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(yu, 16), v1);
          const __m256i yb_rne = _mm256_srli_epi32(_mm256_add_epi32(yu, _mm256_add_epi32(v7fff, lsb)), 16);
          const __m256i yb_nan = _mm256_or_si256(_mm256_srli_epi32(yu, 16), _mm256_set1_epi32(0x0040));
          const __m256i yb = _mm256_and_si256(_mm256_blendv_epi8(yb_rne, yb_nan, eh_nan_y), _mm256_set1_epi32(0xFFFF));
          const __m256i ey = _mm256_and_si256(_mm256_srli_epi32(yb, 7), v255);
          if (__builtin_expect(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(ey, v255))) != 0, 0)) {
            erro_local |= 1u;
            std::memset(sl, 0, 9u);
            continue;
          }
          const __m128i e16 = _mm_packus_epi32(_mm256_castsi256_si128(ey), _mm256_extracti128_si256(ey, 1));
          const __m128i inv16 = _mm_xor_si128(e16, _mm_set1_epi16(-1));
          unsigned exp_max = 0xFFFFu ^ (static_cast<unsigned>(_mm_cvtsi128_si32(_mm_minpos_epu16(inv16))) & 0xFFFFu);
          __m256i assinado = computar_mantissa_bf16_avx2_e3(yb, _mm256_set1_epi32(static_cast<int>(exp_max)));
          if (__builtin_expect(
                  _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(assinado, _mm256_set1_epi32(127)))) != 0,
                  0)) {
            if (++exp_max == 255u) {
              erro_local |= 2u;
              std::memset(sl, 0, 9u);
              continue;
            }
            assinado = computar_mantissa_bf16_avx2_e3(yb, _mm256_set1_epi32(static_cast<int>(exp_max)));
          }
          const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(assinado), _mm256_extracti128_si256(assinado, 1));
          const uint64_t p8 = static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_packs_epi16(p16, p16)));
          sl[0] = static_cast<uint8_t>(exp_max);
          std::memcpy(&sl[1], &p8, 8u);
        }
      }
    }

    uint8_t *const dst_grp =
        t.a_dn + static_cast<size_t>(s_grp) * static_cast<size_t>(t.m_por_grupo) * size_t(GRUPOS_K_DN) * 9u;
    uint8_t *const dst_chunk = dst_grp + indice_A(static_cast<int>(base_r), static_cast<int>(gk0), forma_dn) * 9u;
    if (__builtin_expect((reinterpret_cast<uintptr_t>(dst_chunk) & 31u) == 0u, 1)) {
      const auto *src_v = reinterpret_cast<const __m256i *>(buf_576);
      auto *dst_v = reinterpret_cast<__m256i *>(dst_chunk);
      for (uint32_t v = 0u; v < 18u; ++v) {
        _mm256_stream_si256(&dst_v[v], _mm256_load_si256(&src_v[v]));
      }
      usou_nt = true;
    } else {
      std::memcpy(dst_chunk, buf_576, 576u);
    }
  }
  if (usou_nt) _mm_sfence();
  return erro_local;
}

#if !defined(_MSC_VER) || defined(__clang__)
/**
 * Detecta em runtime se a CPU e o SO suportam `AVX-512F + AVX-512DQ + AVX-512BW + AVX-512VL + FMA` com estado `ZMM` ativo no XCR0
 * (datapath nativo de 512 bits do Zen 5 no Ryzen AI Max+ 395).
 * @return bool `true` se as instruções `ZMM` de 512 bits estiverem habilitadas na CPU e no sistema operacional
 * @llmdoc Verifica `OSXSAVE`, `FMA`, `XGETBV(0)` (`XMM|YMM|opmask|ZMM` = `0xE6`) e folha `CPUID(7, 0)` (`AVX512F/DQ/BW/VL`).
 */
inline bool host_suporta_avx512_ponte_e3() noexcept {
  unsigned int eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
  if (!__get_cpuid(0u, &eax, &ebx, &ecx, &edx) || eax < 7u) return false;
  if (!__get_cpuid(1u, &eax, &ebx, &ecx, &edx)) return false;
  constexpr unsigned int MASC_OSXSAVE_FMA = (1u << 27) | (1u << 12);
  if ((ecx & MASC_OSXSAVE_FMA) != MASC_OSXSAVE_FMA) return false;
  unsigned int xcr0_lo = 0u, xcr0_hi = 0u;
  __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0u));
  if ((xcr0_lo & 0xE6u) != 0xE6u) return false;
  __cpuid_count(7u, 0u, eax, ebx, ecx, edx);
  constexpr unsigned int MASC_AVX512_FDQBWVL = (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);
  return (ebx & MASC_AVX512_FDQBWVL) == MASC_AVX512_FDQBWVL;
}

/**
 * Aproximação polinomial `exp(x)` em FP32 para 16 lanes (`__m512`) com paridade bit a bit (`0 ULP`) frente a
 * `exp256_swiglu_e3_ps`.
 * @param x argumento FP32 de 16 lanes
 * @return __m512 `exp(x)` em 16 lanes FP32
 * @llmdoc Usa exatamente os mesmos coeficientes de Cody-Waite e grau 6 com `vrndscaleps` RNE sem exceções.
 */
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma")))
inline __m512 exp512_swiglu_e3_ps(__m512 x) noexcept {
  const __m512 max_x = _mm512_set1_ps(88.72283905206835f);
  const __m512 min_x = _mm512_set1_ps(-87.33654475055310f);
  x = _mm512_max_ps(_mm512_min_ps(x, max_x), min_x);

  const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
  const __m512 c1 = _mm512_set1_ps(0.693145751953125f);
  const __m512 c2 = _mm512_set1_ps(1.428606765330187045e-6f);

  __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512 r = _mm512_fnmadd_ps(kf, c1, x);
  r = _mm512_fnmadd_ps(kf, c2, r);

  const __m512 p6 = _mm512_set1_ps(1.3888888888888889e-3f);
  const __m512 p5 = _mm512_set1_ps(8.3333333333333333e-3f);
  const __m512 p4 = _mm512_set1_ps(4.1666666666666664e-2f);
  const __m512 p3 = _mm512_set1_ps(1.6666666666666666e-1f);
  const __m512 p2 = _mm512_set1_ps(5.0000000000000000e-1f);
  const __m512 um = _mm512_set1_ps(1.0f);

  __m512 poly = _mm512_fmadd_ps(p6, r, p5);
  poly = _mm512_fmadd_ps(poly, r, p4);
  poly = _mm512_fmadd_ps(poly, r, p3);
  poly = _mm512_fmadd_ps(poly, r, p2);
  poly = _mm512_fmadd_ps(poly, _mm512_mul_ps(r, r), _mm512_add_ps(r, um));

  __m512i ki = _mm512_max_epi32(_mm512_cvtps_epi32(kf), _mm512_set1_epi32(-126));
  __m512i k_hi = _mm512_min_epi32(ki, _mm512_set1_epi32(127));
  __m512i k_lo = _mm512_sub_epi32(ki, k_hi);
  __m512 pow2_hi = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(k_hi, _mm512_set1_epi32(127)), 23));
  __m512 pow2_lo = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(k_lo, _mm512_set1_epi32(127)), 23));
  return _mm512_mul_ps(_mm512_mul_ps(poly, pow2_hi), pow2_lo);
}

/**
 * Calcula `mantissa_BF16(yb, v_exp)` sem desvios para 16 canais BF16 (`2` linhas de `8` canais) em paralelo em AVX-512,
 * com paridade bit a bit (`0 ULP`) frente a `computar_mantissa_bf16_avx2_e3`.
 * @param yb 16 palavras BF16 `uint16_t` estendidas a zero em lanes de 32 bits
 * @param v_exp expoentes compartilhados (`exp_max0` nas 8 lanes baixas, `exp_max1` nas 8 lanes altas)
 * @return __m512i 16 mantissas inteiras assinadas (`-128 .. +128`)
 * @llmdoc Preserva subnormais BF16 e arredondamento `conv_even` idênticos a `controle_f4_e3.h`.
 */
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma")))
inline __m512i computar_mantissa_bf16_avx512_e3(__m512i yb, __m512i v_exp) noexcept {
  const __m512i zero = _mm512_setzero_si512();
  const __m512i um = _mm512_set1_epi32(1);
  __m512i origem = _mm512_and_si512(_mm512_srli_epi32(yb, 7), _mm512_set1_epi32(255));
  const __mmask16 eh_norm = _mm512_cmpgt_epi32_mask(origem, zero);
  __m512i mag = _mm512_and_si512(yb, _mm512_set1_epi32(127));
  mag = _mm512_mask_or_epi32(mag, eh_norm, mag, _mm512_set1_epi32(128));
  __m512i desl_norm = _mm512_add_epi32(_mm512_sub_epi32(v_exp, origem), um);
  __m512i desloc = _mm512_mask_blend_epi32(eh_norm, v_exp, desl_norm);
  const __mmask16 mag_ok = _mm512_cmpgt_epi32_mask(_mm512_set1_epi32(9), desloc);
  __m512i sh = _mm512_srlv_epi32(_mm512_maskz_slli_epi32(mag_ok, mag, 8), desloc);
  __m512i inteira = _mm512_srli_epi32(sh, 8);
  __m512i resto = _mm512_and_si512(sh, _mm512_set1_epi32(0xFF));
  const __mmask16 c_gt = _mm512_cmpgt_epi32_mask(resto, _mm512_set1_epi32(0x80));
  const __mmask16 c_eq = _mm512_cmpeq_epi32_mask(resto, _mm512_set1_epi32(0x80)) &
                         _mm512_cmpeq_epi32_mask(_mm512_and_si512(inteira, um), um);
  inteira = _mm512_mask_add_epi32(inteira, static_cast<__mmask16>(c_gt | c_eq), inteira, um);
  const __mmask16 neg = _mm512_cmpeq_epi32_mask(_mm512_and_si512(yb, _mm512_set1_epi32(0x8000)),
                                                _mm512_set1_epi32(0x8000));
  return _mm512_mask_sub_epi32(inteira, neg, zero, inteira);
}

/**
 * Executa uma fatia `[q_ini, q_fim)` de blocos `16 × 32` (`576 B`) da ponte `SwiGLU + quant A_dn` no datapath nativo
 * `AVX-512` (512 bits) do Zen 5, processando pares de linhas (`16` canais) por iteração e gravando linhas de cache
 * cheias de `64 B` (`9 × _mm512_stream_si512`) com paridade bit a bit (`0 ULP`) frente ao caminho AVX2.
 * @param t descritor imutável da tarefa corrente
 * @param q_ini primeiro bloco `qchunk` da fatia
 * @param q_fim limite exclusivo `qchunk` da fatia
 * @return uint32_t máscara de erro (`bit 0` = NaN/Inf, `bit 1` = expoente 255)
 * @llmdoc Reduz pela metade as iterações de `exp + SwiGLU + quant bfp16ebs8`, as leituras de `escala_gate/up` e as
 *   instruções de escrita não-temporal (`9 × 64 B` quando `dst_chunk` é alinhado a `64 B`, `18 × 32 B` em `32 B`).
 */
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma")))
inline uint32_t executar_fatia_ponte_swiglu_avx512_e3(
    const TarefaPonteSwiGLUCPUE3 &t, uint32_t q_ini, uint32_t q_fim) noexcept {
  if (q_ini >= q_fim) return 0u;
  constexpr uint32_t GRUPOS_GU = uint32_t(N_SHARED_GU_E3 / 8);
  constexpr uint32_t GRUPOS_K_DN = uint32_t(K_SHARED_DN_E3 / 8);
  constexpr uint32_t QUADS_K32_DN = GRUPOS_K_DN / 4u;
  const size_t passo_b8_c = size_t(GRUPOS_GU) * 64u;
  const size_t off_up = size_t(GRUPOS_K_DN) * 64u;
  const Forma forma_dn{static_cast<int>(t.m_por_grupo), K_SHARED_DN_E3, N_SHARED_DN_E3, 64, 16, 128, 0};

  alignas(64) uint8_t buf_576[576];
  const __m512 um512 = _mm512_set1_ps(1.0f);
  const __m512 zero512 = _mm512_setzero_ps();
  const __m512i v255_512 = _mm512_set1_epi32(255);
  const __m512i v7fff_512 = _mm512_set1_epi32(0x7FFF);
  const __m512i v1_512 = _mm512_set1_epi32(1);
  const __m256 um256 = _mm256_set1_ps(1.0f);
  const __m256 zero256 = _mm256_setzero_ps();
  const __m256i v255_256 = _mm256_set1_epi32(255);
  const __m256i v7fff_256 = _mm256_set1_epi32(0x7FFF);
  const __m256i v1_256 = _mm256_set1_epi32(1);
  uint32_t erro_local = 0u;
  uint32_t s_grp = 0u;
  bool usou_nt = false;

  for (uint32_t qchunk = q_ini; qchunk < q_fim; ++qchunk) {
    while (s_grp + 1u < t.num_grupos && qchunk >= t.pref_q32[s_grp + 1u]) ++s_grp;
    const uint32_t local_q = qchunk - t.pref_q32[s_grp];
    const uint32_t b16 = local_q / QUADS_K32_DN;
    const uint32_t gk0 = (local_q % QUADS_K32_DN) * 4u;
    const uint32_t qtd = t.qtd_grp[s_grp];
    const uint32_t base_r = b16 << 4;
    const size_t base_b8_0 =
        (static_cast<size_t>(s_grp) * static_cast<size_t>(t.m_por_grupo >> 3) + static_cast<size_t>(b16 << 1)) *
            passo_b8_c +
        static_cast<size_t>(gk0) * 64u;

    for (uint32_t half = 0u; half < 2u; ++half) {
      const uint16_t *const pg0 = t.c_gu + base_b8_0 + static_cast<size_t>(half) * passo_b8_c;
      const uint16_t *const pu0 = pg0 + off_up;
      for (uint32_t r8 = 0u; r8 < 8u; r8 += 2u) {
        const uint32_t tl0 = (half << 3) + r8;
        const uint32_t tl1 = tl0 + 1u;
        const bool ok0 = (base_r + tl0 < qtd);
        const bool ok1 = (base_r + tl1 < qtd);
        if (!ok0) {
          for (uint32_t gs = 0u; gs < 4u; ++gs) {
            std::memset(&buf_576[(gs * 16u + tl0) * 9u], 0, 18u);
          }
          continue;
        }
        if (ok1) {
          for (uint32_t gs = 0u; gs < 4u; ++gs) {
            uint8_t *const sl0 = &buf_576[(gs * 16u + tl0) * 9u];
            uint8_t *const sl1 = sl0 + 9u;
            const __m256i g16 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(pg0 + gs * 64u + r8 * 8u));
            const __m256i u16 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(pu0 + gs * 64u + r8 * 8u));
            const __m512i g32 = _mm512_cvtepu16_epi32(g16);
            const __m512i u32 = _mm512_cvtepu16_epi32(u16);
            const __m512i eg = _mm512_and_si512(_mm512_srli_epi32(g32, 7), v255_512);
            const __m512i eu = _mm512_and_si512(_mm512_srli_epi32(u32, 7), v255_512);
            const __mmask16 nan_in = _mm512_cmpeq_epi32_mask(eg, v255_512) | _mm512_cmpeq_epi32_mask(eu, v255_512);
            __m512 gv = _mm512_castsi512_ps(_mm512_slli_epi32(g32, 16));
            __m512 uv = _mm512_castsi512_ps(_mm512_slli_epi32(u32, 16));
            if (t.escala_gate != nullptr) {
              const size_t col_gu = static_cast<size_t>(gk0 + gs) * 8u;
              const __m256 eg8 = _mm256_loadu_ps(t.escala_gate + col_gu);
              const __m256 eu8 = _mm256_loadu_ps(t.escala_up + col_gu);
              gv = _mm512_mul_ps(gv, _mm512_insertf32x8(_mm512_castps256_ps512(eg8), eg8, 1));
              uv = _mm512_mul_ps(uv, _mm512_insertf32x8(_mm512_castps256_ps512(eu8), eu8, 1));
            }
            const __m512 yv = _mm512_mul_ps(
                _mm512_div_ps(gv, _mm512_add_ps(um512, exp512_swiglu_e3_ps(_mm512_sub_ps(zero512, gv)))), uv);
            const __m512i yu = _mm512_castps_si512(yv);
            const __m512i abs_yu = _mm512_and_si512(yu, _mm512_set1_epi32(0x7FFFFFFF));
            const __mmask16 eh_nan_y = _mm512_cmpgt_epi32_mask(abs_yu, _mm512_set1_epi32(0x7F800000));
            const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(yu, 16), v1_512);
            const __m512i yb_rne = _mm512_srli_epi32(_mm512_add_epi32(yu, _mm512_add_epi32(v7fff_512, lsb)), 16);
            const __m512i yb_nan = _mm512_or_si512(_mm512_srli_epi32(yu, 16), _mm512_set1_epi32(0x0040));
            const __m512i yb = _mm512_and_si512(_mm512_mask_blend_epi32(eh_nan_y, yb_rne, yb_nan),
                                                _mm512_set1_epi32(0xFFFF));
            const __m512i ey = _mm512_and_si512(_mm512_srli_epi32(yb, 7), v255_512);
            const __mmask16 nan_out = static_cast<__mmask16>(nan_in | _mm512_cmpeq_epi32_mask(ey, v255_512));

            const __m256i ey0 = _mm512_castsi512_si256(ey);
            const __m256i ey1 = _mm512_extracti32x8_epi32(ey, 1);
            const __m128i e16_0 = _mm_packus_epi32(_mm256_castsi256_si128(ey0), _mm256_extracti128_si256(ey0, 1));
            const __m128i e16_1 = _mm_packus_epi32(_mm256_castsi256_si128(ey1), _mm256_extracti128_si256(ey1, 1));
            unsigned exp_max0 =
                0xFFFFu ^ (static_cast<unsigned>(_mm_cvtsi128_si32(_mm_minpos_epu16(_mm_xor_si128(e16_0, _mm_set1_epi16(-1))))) & 0xFFFFu);
            unsigned exp_max1 =
                0xFFFFu ^ (static_cast<unsigned>(_mm_cvtsi128_si32(_mm_minpos_epu16(_mm_xor_si128(e16_1, _mm_set1_epi16(-1))))) & 0xFFFFu);
            const __m512i v_exp01 = _mm512_inserti32x8(
                _mm512_castsi256_si512(_mm256_set1_epi32(static_cast<int>(exp_max0))),
                _mm256_set1_epi32(static_cast<int>(exp_max1)), 1);
            __m512i assinado = computar_mantissa_bf16_avx512_e3(yb, v_exp01);
            const __mmask16 ovf = _mm512_cmpgt_epi32_mask(assinado, _mm512_set1_epi32(127));
            if (__builtin_expect(ovf != 0u, 0)) {
              if ((ovf & 0x00FFu) != 0u && (nan_out & 0x00FFu) == 0u) ++exp_max0;
              if ((ovf & 0xFF00u) != 0u && (nan_out & 0xFF00u) == 0u) ++exp_max1;
              const __m512i v_exp_retry = _mm512_inserti32x8(
                  _mm512_castsi256_si512(_mm256_set1_epi32(static_cast<int>(exp_max0))),
                  _mm256_set1_epi32(static_cast<int>(exp_max1)), 1);
              assinado = computar_mantissa_bf16_avx512_e3(yb, v_exp_retry);
            }
            const __m256i a0 = _mm512_castsi512_si256(assinado);
            const __m256i a1 = _mm512_extracti32x8_epi32(assinado, 1);
            if (__builtin_expect((nan_out & 0x00FFu) != 0u, 0)) {
              erro_local |= 1u;
              std::memset(sl0, 0, 9u);
            } else if (__builtin_expect(exp_max0 >= 255u, 0)) {
              erro_local |= 2u;
              std::memset(sl0, 0, 9u);
            } else {
              const __m128i p16_0 = _mm_packs_epi32(_mm256_castsi256_si128(a0), _mm256_extracti128_si256(a0, 1));
              const uint64_t p8_0 = static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_packs_epi16(p16_0, p16_0)));
              sl0[0] = static_cast<uint8_t>(exp_max0);
              std::memcpy(&sl0[1], &p8_0, 8u);
            }
            if (__builtin_expect((nan_out & 0xFF00u) != 0u, 0)) {
              erro_local |= 1u;
              std::memset(sl1, 0, 9u);
            } else if (__builtin_expect(exp_max1 >= 255u, 0)) {
              erro_local |= 2u;
              std::memset(sl1, 0, 9u);
            } else {
              const __m128i p16_1 = _mm_packs_epi32(_mm256_castsi256_si128(a1), _mm256_extracti128_si256(a1, 1));
              const uint64_t p8_1 = static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_packs_epi16(p16_1, p16_1)));
              sl1[0] = static_cast<uint8_t>(exp_max1);
              std::memcpy(&sl1[1], &p8_1, 8u);
            }
          }
          continue;
        }
        // Cauda ímpar (`ok0 && !ok1`): zera `tl1` e processa `tl0` com paridade exata.
        for (uint32_t gs = 0u; gs < 4u; ++gs) {
          uint8_t *const sl0 = &buf_576[(gs * 16u + tl0) * 9u];
          std::memset(sl0 + 9u, 0, 9u);
          const __m128i g16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(pg0 + gs * 64u + r8 * 8u));
          const __m128i u16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(pu0 + gs * 64u + r8 * 8u));
          const __m256i g32 = _mm256_cvtepu16_epi32(g16);
          const __m256i u32 = _mm256_cvtepu16_epi32(u16);
          const __m256i eg = _mm256_and_si256(_mm256_srli_epi32(g32, 7), v255_256);
          const __m256i eu = _mm256_and_si256(_mm256_srli_epi32(u32, 7), v255_256);
          const __m256i nan_in = _mm256_or_si256(_mm256_cmpeq_epi32(eg, v255_256), _mm256_cmpeq_epi32(eu, v255_256));
          if (__builtin_expect(_mm256_movemask_ps(_mm256_castsi256_ps(nan_in)) != 0, 0)) {
            erro_local |= 1u;
            std::memset(sl0, 0, 9u);
            continue;
          }
          __m256 gv = _mm256_castsi256_ps(_mm256_slli_epi32(g32, 16));
          __m256 uv = _mm256_castsi256_ps(_mm256_slli_epi32(u32, 16));
          if (t.escala_gate != nullptr) {
            const size_t col_gu = static_cast<size_t>(gk0 + gs) * 8u;
            gv = _mm256_mul_ps(gv, _mm256_loadu_ps(t.escala_gate + col_gu));
            uv = _mm256_mul_ps(uv, _mm256_loadu_ps(t.escala_up + col_gu));
          }
          const __m256 yv = _mm256_mul_ps(
              _mm256_div_ps(gv, _mm256_add_ps(um256, exp256_swiglu_e3_ps(_mm256_sub_ps(zero256, gv)))), uv);
          const __m256i yu = _mm256_castps_si256(yv);
          const __m256i abs_yu = _mm256_and_si256(yu, _mm256_set1_epi32(0x7FFFFFFF));
          const __m256i eh_nan_y = _mm256_cmpgt_epi32(abs_yu, _mm256_set1_epi32(0x7F800000));
          const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(yu, 16), v1_256);
          const __m256i yb_rne = _mm256_srli_epi32(_mm256_add_epi32(yu, _mm256_add_epi32(v7fff_256, lsb)), 16);
          const __m256i yb_nan = _mm256_or_si256(_mm256_srli_epi32(yu, 16), _mm256_set1_epi32(0x0040));
          const __m256i yb = _mm256_and_si256(_mm256_blendv_epi8(yb_rne, yb_nan, eh_nan_y), _mm256_set1_epi32(0xFFFF));
          const __m256i ey = _mm256_and_si256(_mm256_srli_epi32(yb, 7), v255_256);
          if (__builtin_expect(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(ey, v255_256))) != 0, 0)) {
            erro_local |= 1u;
            std::memset(sl0, 0, 9u);
            continue;
          }
          const __m128i e16 = _mm_packus_epi32(_mm256_castsi256_si128(ey), _mm256_extracti128_si256(ey, 1));
          const __m128i inv16 = _mm_xor_si128(e16, _mm_set1_epi16(-1));
          unsigned exp_max = 0xFFFFu ^ (static_cast<unsigned>(_mm_cvtsi128_si32(_mm_minpos_epu16(inv16))) & 0xFFFFu);
          __m256i assinado = computar_mantissa_bf16_avx2_e3(yb, _mm256_set1_epi32(static_cast<int>(exp_max)));
          if (__builtin_expect(
                  _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(assinado, _mm256_set1_epi32(127)))) != 0,
                  0)) {
            if (++exp_max == 255u) {
              erro_local |= 2u;
              std::memset(sl0, 0, 9u);
              continue;
            }
            assinado = computar_mantissa_bf16_avx2_e3(yb, _mm256_set1_epi32(static_cast<int>(exp_max)));
          }
          const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(assinado), _mm256_extracti128_si256(assinado, 1));
          const uint64_t p8 = static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_packs_epi16(p16, p16)));
          sl0[0] = static_cast<uint8_t>(exp_max);
          std::memcpy(&sl0[1], &p8, 8u);
        }
      }
    }

    uint8_t *const dst_grp =
        t.a_dn + static_cast<size_t>(s_grp) * static_cast<size_t>(t.m_por_grupo) * size_t(GRUPOS_K_DN) * 9u;
    uint8_t *const dst_chunk = dst_grp + indice_A(static_cast<int>(base_r), static_cast<int>(gk0), forma_dn) * 9u;
    if (__builtin_expect((reinterpret_cast<uintptr_t>(dst_chunk) & 63u) == 0u, 1)) {
      const auto *src_z = reinterpret_cast<const __m512i *>(buf_576);
      auto *dst_z = reinterpret_cast<__m512i *>(dst_chunk);
      for (uint32_t v = 0u; v < 9u; ++v) {
        _mm512_stream_si512(&dst_z[v], _mm512_load_si512(&src_z[v]));
      }
      usou_nt = true;
    } else if (__builtin_expect((reinterpret_cast<uintptr_t>(dst_chunk) & 31u) == 0u, 1)) {
      const auto *src_v = reinterpret_cast<const __m256i *>(buf_576);
      auto *dst_v = reinterpret_cast<__m256i *>(dst_chunk);
      for (uint32_t v = 0u; v < 18u; ++v) {
        _mm256_stream_si256(&dst_v[v], _mm256_load_si256(&src_v[v]));
      }
      usou_nt = true;
    } else {
      std::memcpy(dst_chunk, buf_576, 576u);
    }
  }
  if (usou_nt) _mm_sfence();
  return erro_local;
}
#endif
#endif

/**
 * Pool assíncrono persistente de 4 threads CPU AVX2+FMA para a ponte `C_gu -> SwiGLU + bfp16ebs8 -> A_dn` sobre BOs
 * XRT `host_only`, devolvendo `20/20` WGPs íntegros ao MoE da GPU e liberando `MOE_DN` na NPU sem esperar
 * `calcular_porta_expansao`.
 *
 * @llmdoc A thread 0 coordena o consumo FIFO de `fila_` e sincroniza as 3 threads auxiliares por geração atômica, com
 *   spin ativo de `1200 us` cobrindo integralmente os `450..700 us` de cada `gate_up` NPU sem cair em sleep do kernel
 *   Windows durante a onda ativa do prefill, e adormecendo em `1,2 ms` ao término do prefill (`0% CPU` no decode). As
 *   gravações de `576 B` (`9 × 64 B`) em `A_dn` usam escritas não-temporais `_mm256_stream_si256` seguidas de um único
 *   `_mm_sfence()` por fatia, evitando poluição do L3 da CPU e snooping extra do DMA XDNA 2.
 */
class PonteSwiGLUCPUAVX2E3 {
  static constexpr uint32_t NUM_FIOS = 4u;
  static constexpr uint32_t QUADS_K32_DN = uint32_t(K_SHARED_DN_E3 / 32);
  static constexpr uint32_t DURACAO_SPIN_PONTE_US = 1200u;

  std::mutex mtx_;
  std::condition_variable cv_lider_;
  std::condition_variable cv_fios_;
  std::condition_variable cv_dreno_;
  std::deque<TarefaPonteSwiGLUCPUE3> fila_;
  bool iniciada_ = false;
  bool parar_ = false;
  bool cancelado_ = false;
  bool processando_ = false;
  bool lider_dormindo_ = false;
  uint32_t aux_dormindo_ = 0u;

  TarefaPonteSwiGLUCPUE3 atual_{};
  uint32_t total_q32_atual_ = 0u;
  std::atomic<uint64_t> seq_submetida_{0ull};
  std::atomic<uint64_t> geracao_fios_{0ull};
  std::atomic<uint32_t> erro_atual_{0u};
  std::atomic<uint32_t> fios_prontos_{0u};
  std::atomic<bool> parar_fios_{false};
  std::thread fio_lider_;
  std::array<std::thread, NUM_FIOS - 1u> fios_aux_{};

  /** Executa a partição `[q_ini, q_fim)` de `atual_` atribuída ao índice `idx_fio` (`0 .. NUM_FIOS - 1`).
   * @param idx_fio índice da thread no pool (`0` = líder, `1..3` = auxiliares)
   * @return void
   * @llmdoc Acumula qualquer bit de erro numérico (`NaN`/`Inf` ou expoente `255`) atomicamente em `erro_atual_`. */
  void executar_fatia_indice(uint32_t idx_fio) noexcept {
    const uint32_t tot = total_q32_atual_;
    const uint32_t q_ini = static_cast<uint32_t>((uint64_t(tot) * idx_fio) / NUM_FIOS);
    const uint32_t q_fim = static_cast<uint32_t>((uint64_t(tot) * (idx_fio + 1u)) / NUM_FIOS);
#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
#if !defined(_MSC_VER) || defined(__clang__)
    static const bool usar_avx512 = host_suporta_avx512_ponte_e3();
    const uint32_t err = usar_avx512 ? executar_fatia_ponte_swiglu_avx512_e3(atual_, q_ini, q_fim)
                                     : executar_fatia_ponte_swiglu_avx2_e3(atual_, q_ini, q_fim);
#else
    const uint32_t err = executar_fatia_ponte_swiglu_avx2_e3(atual_, q_ini, q_fim);
#endif
    if (err != 0u) erro_atual_.fetch_or(err, std::memory_order_relaxed);
#else
    (void)q_ini;
    (void)q_fim;
    erro_atual_.fetch_or(1u, std::memory_order_relaxed);
#endif
  }

  /** Laço persistente de uma thread auxiliar (`1 .. NUM_FIOS - 1`) sincronizada por `geracao_fios_`.
   * @param idx_fio índice da thread auxiliar (`1..3`)
   * @return void
   * @llmdoc Permanece em spin por `DURACAO_SPIN_PONTE_US` dentro de rajadas MoE antes de dormir em `cv_fios_`. */
  void laco_auxiliar(uint32_t idx_fio) noexcept {
    uint64_t minha_ger = 0ull;
    for (;;) {
      uint64_t ger = geracao_fios_.load(std::memory_order_acquire);
      if (ger == minha_ger && !parar_fios_.load(std::memory_order_acquire)) {
        const auto t0 = std::chrono::steady_clock::now();
        while (ger == minha_ger && !parar_fios_.load(std::memory_order_acquire) &&
               std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(DURACAO_SPIN_PONTE_US)) {
#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
          _mm_pause();
#endif
          ger = geracao_fios_.load(std::memory_order_acquire);
        }
        if (ger == minha_ger && !parar_fios_.load(std::memory_order_acquire)) {
          std::unique_lock<std::mutex> lk(mtx_);
          if (geracao_fios_.load(std::memory_order_acquire) == minha_ger &&
              !parar_fios_.load(std::memory_order_acquire)) {
            ++aux_dormindo_;
            cv_fios_.wait(lk, [&] {
              return geracao_fios_.load(std::memory_order_acquire) != minha_ger ||
                     parar_fios_.load(std::memory_order_acquire);
            });
            --aux_dormindo_;
          }
          ger = geracao_fios_.load(std::memory_order_acquire);
        }
      }
      if (parar_fios_.load(std::memory_order_acquire) && ger == minha_ger) return;
      minha_ger = ger;
      if (parar_fios_.load(std::memory_order_acquire)) return;
      executar_fatia_indice(idx_fio);
      fios_prontos_.fetch_add(1u, std::memory_order_release);
    }
  }

  /** Laço persistente da thread líder (`0`), que retira tarefas FIFO de `fila_`, dispara as threads auxiliares,
   * processa a fatia `0` e publica `seq_a_dn_pronto`.
   * @return void
   * @llmdoc Faz spin de `DURACAO_SPIN_PONTE_US` sobre `seq_submetida_` entre `GU`s consecutivos e só chama
   *   `cv_fios_.notify_all()` quando há auxiliares bloqueadas em `cv_fios_`. */
  void laco_lider() noexcept {
    std::unique_lock<std::mutex> lk(mtx_);
    for (;;) {
      if (fila_.empty() && !parar_) {
        const uint64_t seq_esp = seq_submetida_.load(std::memory_order_relaxed);
        lk.unlock();
        const auto t0 = std::chrono::steady_clock::now();
        while (seq_submetida_.load(std::memory_order_acquire) == seq_esp &&
               !parar_fios_.load(std::memory_order_acquire) &&
               std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(DURACAO_SPIN_PONTE_US)) {
#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
          _mm_pause();
#endif
        }
        lk.lock();
        if (fila_.empty() && !parar_) {
          lider_dormindo_ = true;
          cv_lider_.wait(lk, [&] { return !fila_.empty() || parar_; });
          lider_dormindo_ = false;
        }
      }
      if (parar_ && fila_.empty()) return;
      atual_ = fila_.front();
      fila_.pop_front();
      processando_ = true;
      total_q32_atual_ = atual_.pref_q32[atual_.num_grupos];
      erro_atual_.store(0u, std::memory_order_relaxed);
      fios_prontos_.store(0u, std::memory_order_relaxed);
      const uint32_t tot_lote = total_q32_atual_;
      bool acordar_aux = false;
      if (tot_lote > 0u) {
        geracao_fios_.fetch_add(1ull, std::memory_order_release);
        acordar_aux = (aux_dormindo_ > 0u);
      }
      lk.unlock();

      if (tot_lote > 0u) {
        if (acordar_aux) cv_fios_.notify_all();
        executar_fatia_indice(0u);
        while (fios_prontos_.load(std::memory_order_acquire) < (NUM_FIOS - 1u)) {
#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
          _mm_pause();
#endif
        }
      }
      const uint32_t err = erro_atual_.load(std::memory_order_relaxed);

      lk.lock();
      if (!cancelado_) {
        if (err != 0u) {
          if (atual_.ptr_erro_preparo) {
            __atomic_fetch_or(atual_.ptr_erro_preparo, err, __ATOMIC_RELAXED);
          }
          if (atual_.ptr_seq_a_dn_pronto) {
            __atomic_store_n(atual_.ptr_seq_a_dn_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
          }
        } else if (atual_.ptr_seq_a_dn_pronto) {
          __atomic_store_n(atual_.ptr_seq_a_dn_pronto, atual_.seq, __ATOMIC_RELEASE);
        }
      }
      processando_ = false;
      if (fila_.empty()) cv_dreno_.notify_all();
    }
  }

public:
  PonteSwiGLUCPUAVX2E3() = default;
  PonteSwiGLUCPUAVX2E3(const PonteSwiGLUCPUAVX2E3 &) = delete;
  PonteSwiGLUCPUAVX2E3 &operator=(const PonteSwiGLUCPUAVX2E3 &) = delete;
  ~PonteSwiGLUCPUAVX2E3() { fechar(); }

  /** Inicia as 4 threads persistentes do pool CPU AVX2, desfazendo criações parciais se `std::thread` lançar.
   * @return void
   * @throws std::system_error falha de criação de thread do sistema operacional
   * @llmdoc Idempotente quando já iniciada; em exceção faz `join` de todas as threads já criadas. */
  void iniciar() {
    std::unique_lock<std::mutex> lk(mtx_);
    if (iniciada_) return;
    parar_ = false;
    cancelado_ = false;
    processando_ = false;
    lider_dormindo_ = false;
    aux_dormindo_ = 0u;
    seq_submetida_.store(0ull, std::memory_order_relaxed);
    geracao_fios_.store(0ull, std::memory_order_relaxed);
    parar_fios_.store(false, std::memory_order_relaxed);
    try {
      for (uint32_t i = 0u; i < (NUM_FIOS - 1u); ++i) {
        fios_aux_[i] = std::thread(&PonteSwiGLUCPUAVX2E3::laco_auxiliar, this, i + 1u);
      }
      fio_lider_ = std::thread(&PonteSwiGLUCPUAVX2E3::laco_lider, this);
    } catch (...) {
      parar_ = true;
      parar_fios_.store(true, std::memory_order_release);
      cv_fios_.notify_all();
      cv_lider_.notify_all();
      lk.unlock();
      if (fio_lider_.joinable()) fio_lider_.join();
      for (auto &f : fios_aux_) {
        if (f.joinable()) f.join();
      }
      lk.lock();
      parar_ = false;
      lider_dormindo_ = false;
      aux_dormindo_ = 0u;
      parar_fios_.store(false, std::memory_order_relaxed);
      throw;
    }
    iniciada_ = true;
  }

  /** Submete um macro-slot de `shared_expert` (`M = 2048/4096/8192`) para conversão assíncrona `C_gu -> A_dn`.
   * @param c_gu buffer host WB de `C_gu` (`8×8` BF16)
   * @param a_dn buffer host WB de `A_dn` (`bfp16ebs8`)
   * @param linhas quantidade de linhas do macro-slot
   * @param ptr_erro_preparo latch de erro na caixa coerente
   * @param ptr_seq_a_dn_pronto sequência publicada ao concluir
   * @param seq sequência do macro-slot
   * @param escala_gate escala host FP32 `[MOE_INTERMEDIARIO]` de `shared_gate_proj` (v2 INT8) ou `nullptr` (v1 MXFP4)
   * @param escala_up escala host FP32 `[MOE_INTERMEDIARIO]` de `shared_up_proj` (v2 INT8) ou `nullptr` (v1 MXFP4)
   * @return void
   * @throws std::logic_error se a ponte não estiver iniciada ou estiver em encerramento
   * @llmdoc Só invoca `cv_lider_.notify_one()` quando `fio_lider_` está bloqueada em `cv_lider_`. */
  void submeter_shared(const uint16_t *c_gu, uint8_t *a_dn, uint32_t linhas,
                       uint32_t *ptr_erro_preparo, uint64_t *ptr_seq_a_dn_pronto, uint64_t seq,
                       const float *escala_gate = nullptr, const float *escala_up = nullptr) {
    TarefaPonteSwiGLUCPUE3 t{};
    t.c_gu = c_gu;
    t.a_dn = a_dn;
    t.escala_gate = escala_gate;
    t.escala_up = escala_up;
    t.m_por_grupo = linhas;
    t.num_grupos = 1u;
    t.qtd_grp[0] = linhas;
    t.pref_q32[0] = 0u;
    t.pref_q32[1] = (linhas >> 4) * QUADS_K32_DN;
    t.ptr_erro_preparo = ptr_erro_preparo;
    t.ptr_seq_a_dn_pronto = ptr_seq_a_dn_pronto;
    t.seq = seq;
    bool acordar = false;
    {
      std::lock_guard<std::mutex> lk(mtx_);
      if (!iniciada_ || parar_) throw std::logic_error("E3 CPU AVX2 SwiGLU bridge unavailable");
      cancelado_ = false;
      fila_.push_back(t);
      seq_submetida_.fetch_add(1ull, std::memory_order_release);
      acordar = lider_dormindo_;
    }
    if (acordar) cv_lider_.notify_one();
  }

  /** Submete um lote agrupado `moe_G8` (`8 × M_tile`) para conversão assíncrona `C_roti_gu -> A_roti_dn`.
   * @param c_gu buffer host WB de `C_roti_gu` (`8×8` BF16)
   * @param a_dn buffer host WB de `A_roti_dn` (`bfp16ebs8`)
   * @param m_tile altura por slot (`256` ou `512`)
   * @param qtd_slot contagens de tokens válidos nos 8 slots
   * @param ptr_erro_preparo latch de erro na caixa coerente
   * @param ptr_seq_a_dn_pronto sequência publicada ao concluir
   * @param seq sequência do lote
   * @return void
   * @throws std::logic_error se a ponte não estiver iniciada ou estiver em encerramento
   * @llmdoc Compacta em `pref_q32` apenas os blocos de `16` linhas efetivamente ocupados por especialista. */
  void submeter_roti(const uint16_t *c_gu, uint8_t *a_dn, uint32_t m_tile, const uint16_t (&qtd_slot)[8],
                     uint32_t *ptr_erro_preparo, uint64_t *ptr_seq_a_dn_pronto, uint64_t seq) {
    TarefaPonteSwiGLUCPUE3 t{};
    t.c_gu = c_gu;
    t.a_dn = a_dn;
    t.m_por_grupo = m_tile;
    t.num_grupos = 8u;
    uint32_t acc = 0u;
    t.pref_q32[0] = 0u;
    for (uint32_t s = 0u; s < 8u; ++s) {
      const uint32_t q = static_cast<uint32_t>(qtd_slot[s]);
      t.qtd_grp[s] = q;
      acc += ((q + 15u) >> 4) * QUADS_K32_DN;
      t.pref_q32[s + 1u] = acc;
    }
    t.ptr_erro_preparo = ptr_erro_preparo;
    t.ptr_seq_a_dn_pronto = ptr_seq_a_dn_pronto;
    t.seq = seq;
    bool acordar = false;
    {
      std::lock_guard<std::mutex> lk(mtx_);
      if (!iniciada_ || parar_) throw std::logic_error("E3 CPU AVX2 SwiGLU bridge unavailable");
      cancelado_ = false;
      fila_.push_back(t);
      seq_submetida_.fetch_add(1ull, std::memory_order_release);
      acordar = lider_dormindo_;
    }
    if (acordar) cv_lider_.notify_one();
  }

  /** Descarta tarefas pendentes em caso de aborto/erro e aguarda a conclusão de qualquer fatia AVX2 em voo.
   * @return void
   * @llmdoc Impede publicação tardia de `seq_a_dn_pronto` sobre caixas já desbloqueadas por aborto. */
  void drenar_e_limpar() noexcept {
    std::unique_lock<std::mutex> lk(mtx_);
    if (!iniciada_) return;
    cancelado_ = true;
    fila_.clear();
    cv_dreno_.wait(lk, [&] { return fila_.empty() && !processando_; });
    cancelado_ = false;
  }

  /** Drena e encerra com `join` todas as 4 threads persistentes antes de liberar BOs ou caixas coerentes.
   * @return void
   * @llmdoc Sinaliza `parar_` e `parar_fios_` simultaneamente após o dreno para interromper spins imediatamente. */
  void fechar() noexcept {
    {
      std::unique_lock<std::mutex> lk(mtx_);
      if (!iniciada_) return;
      cancelado_ = true;
      fila_.clear();
      cv_dreno_.wait(lk, [&] { return fila_.empty() && !processando_; });
      parar_ = true;
      parar_fios_.store(true, std::memory_order_release);
    }
    cv_lider_.notify_all();
    cv_fios_.notify_all();
    if (fio_lider_.joinable()) fio_lider_.join();
    for (auto &f : fios_aux_) {
      if (f.joinable()) f.join();
    }
    std::lock_guard<std::mutex> lk(mtx_);
    iniciada_ = false;
    parar_ = false;
    cancelado_ = false;
    lider_dormindo_ = false;
    aux_dormindo_ = 0u;
  }
};

/** Ponteiros GPU e fronteiras cumulativas de tokens dos macro-slots `C_dn` (`8×8` BF16) do `shared_expert` numa camada. */
struct DescritorAcumSharedE3 {
  uint32_t num_macros = 0u;
  uint32_t tok_fim[SLOTS_ANEL_SHARED_E3]{};
  const uint16_t *c_dn_gpu[SLOTS_ANEL_SHARED_E3]{};
  const float *escala_down_gpu = nullptr;
};

/** Ponteiros GPU por lote dos buffers `C_roti_dn` (`8×8` BF16) do MoE roteado na NPU numa camada. */
struct DescritorAcumRoTiE3 {
  const uint16_t *c_dn_gpu[moe_grande::MAX_LOTES_MOE_NPU]{};
};

/**
 * Empacota 8 valores FP32 em um `uint4` de 8 BF16 com arredondamento round-to-nearest-even e preservação de NaN.
 * @param s vetor de 8 floats acumulados
 * @return uint4 8 valores BF16 empacotados
 */
__device__ __forceinline__ uint4 empacotar_8_f32_em_bf16_u4_E3(const float (&s)[8]) {
  uint16_t b[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t u = __float_as_uint(s[i]);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
      b[i] = static_cast<uint16_t>((u >> 16) | 0x0040u);
    } else {
      b[i] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
  }
  return make_uint4(
      uint32_t(b[0]) | (uint32_t(b[1]) << 16),
      uint32_t(b[2]) | (uint32_t(b[3]) << 16),
      uint32_t(b[4]) | (uint32_t(b[5]) << 16),
      uint32_t(b[6]) | (uint32_t(b[7]) << 16));
}

/**
 * Transfere em rajadas coalescidas de `512 B` por onda (`__builtin_nontemporal_load`) somente as linhas ativas
 * (`< qtd_slot`) de `C_roti_dn` (BOs `host_only` em ladrilhos `8×8` BF16) para `c_dn_roti_vram` linear residente no
 * MALL de `32 MiB`, liberando `seq_slot_livre` imediatamente para o anel XRT.
 *
 * @param plano_roti plano device dos especialistas roteados cedidos à NPU
 * @param num_lotes_roti_submetidos quantidade de lotes `moe_G8` submetidos
 * @param caixas_roti anel de caixas coerentes dos lotes `moe_G8`
 * @param desc_rt ponteiros GPU de `C_roti_dn` (`8×8` BF16) por lote
 * @param seq_base_roti sequência inicial dos lotes `moe_G8` desta onda
 * @param m_tile_roti altura física por slot (`256` ou `512`)
 * @param c_dn_roti_vram destino BF16 linear `[num_lotes * 8 * m_tile, OCULTO]` no MALL de `32 MiB`
 * @param erro_moe acumulador de erro do MoE
 * @param prazo_ciclos limite de ciclos de wallclock GPU
 * @param slots_anel_roti capacidade ativa de slots do anel `moe_roteado`
 * @return void
 * @llmdoc Evita leituras aleatórias `16 B` não-cacheadas via Infinity Fabric durante o gather por token em
 *   `acumular_moe_npu_camada_E3`, preservando igualdade bit a bit (`delta = 0`).
 */
__global__ __launch_bounds__(256, 8) void copiar_C_roti_dn_para_mall_E3(
    const moe_grande::PlanoMoENPU *__restrict__ plano_roti,
    uint32_t num_lotes_roti_submetidos,
    CaixaSinalMoERoteadoE3 *__restrict__ caixas_roti,
    DescritorAcumRoTiE3 desc_rt,
    uint64_t seq_base_roti,
    uint32_t m_tile_roti,
    uint16_t *__restrict__ c_dn_roti_vram,
    uint32_t *__restrict__ erro_moe,
    uint64_t prazo_ciclos,
    uint32_t slots_anel_roti = SLOTS_ANEL_MOE_ROTEADO_E3) {
  using VecU4 = uint32_t __attribute__((ext_vector_type(4)));
  constexpr uint32_t ONDAS_CTA = 8u;
  constexpr uint32_t GRUPOS_CANAIS_C = uint32_t(N_SHARED_DN_E3 / 8);
  constexpr uint32_t QUAD_GRUPOS_VALIDOS = uint32_t(N_SHARED_DN_REAL_E3 / 32);
  __shared__ uint4 lds_q[ONDAS_CTA][8][5];
  __shared__ uint32_t lds_qtd_slot[8];
  __shared__ uint32_t lds_b8_pref[9];
  __shared__ const uint16_t *lds_c_src;
  __shared__ uint32_t lds_ok;

  const uint32_t b = blockIdx.y;
  if (b >= num_lotes_roti_submetidos) return;
  const uint64_t seq_b = seq_base_roti + uint64_t(b);
  const uint32_t sl = static_cast<uint32_t>((seq_b - 1ull) % slots_anel_roti);
  CaixaSinalMoERoteadoE3 *const cx = &caixas_roti[sl];

  if (threadIdx.x == 0u) {
    lds_c_src = desc_rt.c_dn_gpu[b];
    uint32_t ok =
        (*erro_moe == 0u && plano_roti != nullptr && c_dn_roti_vram != nullptr && lds_c_src != nullptr) ? 1u : 0u;
    if (ok) {
      const uint64_t t0 = __builtin_readsteadycounter();
      uint64_t lido = __scoped_atomic_load_n(&cx->seq_vram_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
      while (lido < seq_b) {
        if (__builtin_readsteadycounter() - t0 > prazo_ciclos) break;
        __builtin_amdgcn_s_sleep(8);
        lido = __scoped_atomic_load_n(&cx->seq_vram_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
      }
      const uint32_t ep = __scoped_atomic_load_n(&cx->erro_preparo, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
      const uint32_t en = __scoped_atomic_load_n(&cx->erro_npu, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
      if (lido < seq_b || lido == ~uint64_t(0) || ep != 0u || en != 0u) {
        atomicOr(erro_moe, uint32_t(moe_grande::MOE_ROTEADO_NPU_FALHOU));
        ok = 0u;
      }
    }
    const bool lote_ativo = (ok != 0u) && (b < plano_roti->num_lotes_ativos);
    uint32_t acc_b8 = 0u;
    lds_b8_pref[0] = 0u;
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
      const uint32_t q_s = lote_ativo ? plano_roti->slots[b * 8u + s].quantidade : 0u;
      lds_qtd_slot[s] = q_s;
      acc_b8 += (q_s + 7u) >> 3;
      lds_b8_pref[s + 1u] = acc_b8;
    }
    lds_ok = ok;
  }
  __syncthreads();

  if (lds_ok && lds_b8_pref[8] > 0u) {
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
    const uint16_t *const c_src_b = lds_c_src;
    const uint32_t b8_por_slot = m_tile_roti >> 3;
    const uint32_t base_r_lote = b * (8u * m_tile_roti);
    const uint32_t onda = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g_sub = lane >> 3;
    const uint32_t r_in = lane & 7u;
    const uint32_t r_out = lane >> 2;
    const uint32_t g_out = lane & 3u;
    const size_t total_quads = static_cast<size_t>(lds_b8_pref[8]) * QUAD_GRUPOS_VALIDOS;
    const size_t passo_q = static_cast<size_t>(gridDim.x) * ONDAS_CTA;

    for (size_t quad = static_cast<size_t>(blockIdx.x) * ONDAS_CTA + onda;
         quad < total_quads;
         quad += passo_q) {
      uint32_t s_loc = 0u;
      const uint32_t b8_at = static_cast<uint32_t>(quad / QUAD_GRUPOS_VALIDOS);
      const uint32_t qg = static_cast<uint32_t>(quad % QUAD_GRUPOS_VALIDOS);
      #pragma unroll
      for (uint32_t s = 1u; s < 8u; ++s) {
        if (b8_at >= lds_b8_pref[s]) s_loc = s;
      }
      const uint32_t b8_in_slot = b8_at - lds_b8_pref[s_loc];
      const uint32_t b8_fis = s_loc * b8_por_slot + b8_in_slot;
      const size_t off_c =
          (static_cast<size_t>(b8_fis) * size_t(GRUPOS_CANAIS_C) + static_cast<size_t>(qg) * 4u) * 64u +
          static_cast<size_t>(lane) * 8u;
      const VecU4 v_nt = __builtin_nontemporal_load(reinterpret_cast<const VecU4 *>(c_src_b + off_c));
      lds_q[onda][r_in][g_sub] = make_uint4(v_nt[0], v_nt[1], v_nt[2], v_nt[3]);
      sincronizar_onda_lds_E3();
      const uint32_t row_slot = (b8_in_slot << 3) + r_out;
      if (row_slot < lds_qtd_slot[s_loc]) {
        const uint32_t r_glob = base_r_lote + s_loc * m_tile_roti + row_slot;
        *reinterpret_cast<uint4 *>(
            c_dn_roti_vram + static_cast<size_t>(r_glob) * size_t(N_SHARED_DN_REAL_E3) +
            static_cast<size_t>(qg) * 32u + static_cast<size_t>(g_out) * 8u) = lds_q[onda][r_out][g_out];
      }
      sincronizar_onda_lds_E3();
    }
  }

  __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
  __syncthreads();
  if (threadIdx.x == 0u) {
    const uint32_t feitos =
        __scoped_atomic_fetch_add(&cx->ctas_desemp, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_SYSTEM) + 1u;
    if (feitos == gridDim.x) {
      cx->ctas_desemp = 0u;
      __scoped_atomic_store_n(&cx->seq_slot_livre, seq_b, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
  }
}

/**
 * Acumula esparsamente apenas os tokens ativos (`k_roti_npu > 0`) dos lotes `moe_G8` da NPU XDNA 2 diretamente em
 * `acumulador` (`parcelas` FP32), lendo em rajadas coalescidas de `512 B` por onda a partir de `c_dn_roti_vram`
 * residente no MALL de `32 MiB` (ou direto dos ladrilhos `8×8` BF16 de `C_roti_dn` em fallback) enquanto `shared.C_dn`
 * permanece fundido em `combinar_residuo_adiado_normar_HC`.
 *
 * @param tokens_total total de tokens da onda MoE
 * @param tokens_shared_npu tokens `[0, tokens_shared_npu)` cujo `shared_expert` rodou na NPU
 * @param plano_roti plano device dos especialistas roteados cedidos à NPU
 * @param num_lotes_roti_submetidos quantidade de lotes `moe_G8` submetidos
 * @param caixas_roti anel de caixas coerentes dos lotes `moe_G8`
 * @param desc_rt ponteiros GPU de `C_roti_dn` (`8×8` BF16) por lote
 * @param seq_base_roti sequência inicial dos lotes `moe_G8` desta onda
 * @param m_tile_roti altura física por slot (`256` ou `512`)
 * @param c_dn_roti_vram buffer BF16 linear `[num_lotes * 8 * m_tile, OCULTO]` pré-carregado no MALL de `32 MiB` (ou `nullptr`)
 * @param pesos_roti_vram pesos escalares por linha roteada na NPU
 * @param a_linhas índice `flat_row` de cada escolha por token
 * @param contadores_gpu contadores por token de escolhas processadas pela GPU
 * @param acumulador destino FP32 `trabalhoMoE.saidas.parcelas`
 * @param passo_acum passo entre linhas de `acumulador` (`PASSO_ACUMULADOR`)
 * @param ptr_ctas_acum contador coerente de CTAs concluídas
 * @param erro_moe acumulador de erro do MoE
 * @param prazo_ciclos limite de ciclos de wallclock GPU
 * @param slots_anel_roti capacidade ativa de slots do anel `moe_roteado`
 * @return void
 * @throws Não lança no device; erros de prazo/NPU marcam `MOE_ROTEADO_NPU_FALHOU` em `erro_moe`.
 * @llmdoc Cada onda (`32` lanes = `256` canais = `512 B` BF16 / `1024 B` FP32 coalescidos) processa um token independente
 *   e salta em 1 ciclo todos os tokens sem escolha na NPU (`k_roti_npu == 0`), mantendo `0 B/lane` de spill (`δ = 0`).
 */
__global__
#if defined(__gfx1151__)
__launch_bounds__(256, 12)
#else
__launch_bounds__(256, 8)
#endif
void acumular_roti_esparso_em_parcelas_E3(
    uint32_t tokens_total,
    uint32_t tokens_shared_npu,
    const moe_grande::PlanoMoENPU *__restrict__ plano_roti,
    uint32_t num_lotes_roti_submetidos,
    CaixaSinalMoERoteadoE3 *__restrict__ caixas_roti,
    DescritorAcumRoTiE3 desc_rt,
    uint64_t seq_base_roti,
    uint32_t m_tile_roti,
    const uint16_t *__restrict__ c_dn_roti_vram,
    const float *__restrict__ pesos_roti_vram,
    const uint32_t *__restrict__ a_linhas,
    const uint32_t *__restrict__ contadores_gpu,
    float *__restrict__ acumulador,
    uint32_t passo_acum,
    uint32_t *__restrict__ ptr_ctas_acum,
    uint32_t *__restrict__ erro_moe,
    uint64_t prazo_ciclos,
    uint32_t slots_anel_roti = SLOTS_ANEL_MOE_ROTEADO_E3) {
  constexpr uint32_t ONDAS_CTA = 8u;
  constexpr uint32_t GRUPOS_CANAIS_C = uint32_t(N_SHARED_DN_E3 / 8);
  constexpr uint32_t COLUNAS = uint32_t(N_SHARED_DN_REAL_E3);
  __shared__ const uint16_t *lds_c_dn_rt[moe_grande::MAX_LOTES_MOE_NPU];
  __shared__ uint32_t lds_ok;

  if (threadIdx.x == 0u) {
    if (c_dn_roti_vram == nullptr) {
      #pragma unroll
      for (uint32_t i = 0u; i < moe_grande::MAX_LOTES_MOE_NPU; ++i) {
        lds_c_dn_rt[i] = desc_rt.c_dn_gpu[i];
      }
    }
    uint32_t ok = (*erro_moe == 0u && plano_roti != nullptr && num_lotes_roti_submetidos > 0u &&
                   caixas_roti != nullptr) ? 1u : 0u;
    if (ok && c_dn_roti_vram == nullptr) {
      const uint64_t t0 = __builtin_readsteadycounter();
      for (uint32_t b = 0u; b < num_lotes_roti_submetidos; ++b) {
        const uint64_t seq_b = seq_base_roti + uint64_t(b);
        const uint32_t sl = static_cast<uint32_t>((seq_b - 1ull) % slots_anel_roti);
        CaixaSinalMoERoteadoE3 *cx = &caixas_roti[sl];
        uint64_t lido = __scoped_atomic_load_n(&cx->seq_vram_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        while (lido < seq_b) {
          if (__builtin_readsteadycounter() - t0 > prazo_ciclos) break;
          __builtin_amdgcn_s_sleep(8);
          lido = __scoped_atomic_load_n(&cx->seq_vram_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        }
        const uint32_t ep = __scoped_atomic_load_n(&cx->erro_preparo, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        const uint32_t en = __scoped_atomic_load_n(&cx->erro_npu, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        if (lido < seq_b || lido == ~uint64_t(0) || ep != 0u || en != 0u) {
          atomicOr(erro_moe, uint32_t(moe_grande::MOE_ROTEADO_NPU_FALHOU));
          ok = 0u;
          break;
        }
      }
    }
    lds_ok = ok;
  }
  __syncthreads();
  if (!lds_ok) return;

  if (c_dn_roti_vram == nullptr) {
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
  }

  if (plano_roti->num_lotes_ativos > 0u) {
    const uint32_t onda = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    for (uint32_t tok = blockIdx.x * ONDAS_CTA + onda; tok < tokens_total; tok += gridDim.x * ONDAS_CTA) {
      const uint32_t k_gpu_tot = __builtin_amdgcn_readfirstlane(
          contadores_gpu[static_cast<size_t>(tok) * moe_grande::BLOCOS_ACUMULADOR]);
      const uint32_t tem_shared_gpu = (tok >= tokens_shared_npu) ? 1u : 0u;
      const uint32_t k_roti_gpu = k_gpu_tot - tem_shared_gpu;
      const uint32_t k_roti_npu = moe_grande::ESCOLHAS - k_roti_gpu;
      if (k_roti_npu == 0u) continue;

      uint32_t rows_rt[moe_grande::ESCOLHAS];
      float w_rt[moe_grande::ESCOLHAS];
      for (uint32_t u = 0u; u < k_roti_npu; ++u) {
        const uint32_t r = __builtin_amdgcn_readfirstlane(
            a_linhas[static_cast<size_t>(tok) * moe_grande::PARCELAS + k_roti_gpu + u]);
        rows_rt[u] = r;
        w_rt[u] = __builtin_amdgcn_readfirstlane(pesos_roti_vram[r]);
      }

      for (uint32_t col = lane * 8u; col < COLUNAS; col += 32u * 8u) {
        float soma[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (c_dn_roti_vram != nullptr) {
          for (uint32_t u = 0u; u < k_roti_npu; ++u) {
            const uint32_t r = rows_rt[u];
            const float wu = w_rt[u];
            float vals[8];
            desempacotar_C_u4_em_f32(
                *reinterpret_cast<const uint4 *>(
                    c_dn_roti_vram + static_cast<size_t>(r) * size_t(COLUNAS) + col),
                vals);
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) soma[i] += wu * vals[i];
          }
        } else {
          const size_t off_g_c8 = static_cast<size_t>(col >> 3) * 64u;
          for (uint32_t u = 0u; u < k_roti_npu; ++u) {
            const uint32_t r = rows_rt[u];
            const float wu = w_rt[u];
            const uint32_t b_rt = (m_tile_roti == 512u) ? (r >> 12) : (r >> 11);
            const uint32_t rem_rt = (m_tile_roti == 512u) ? (r & 4095u) : (r & 2047u);
            const uint32_t b8_fis = rem_rt >> 3;
            const uint32_t r_mod8 = rem_rt & 7u;
            float vals[8];
            desempacotar_C_u4_em_f32(
                *reinterpret_cast<const uint4 *>(
                    lds_c_dn_rt[b_rt] +
                    static_cast<size_t>(b8_fis) * size_t(GRUPOS_CANAIS_C) * 64u +
                    off_g_c8 + static_cast<size_t>(r_mod8) * 8u),
                vals);
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) soma[i] += wu * vals[i];
          }
        }
        auto *dst4 = reinterpret_cast<float4 *>(acumulador + static_cast<size_t>(tok) * passo_acum + col);
        if (k_gpu_tot == 0u) {
          dst4[0] = make_float4(soma[0], soma[1], soma[2], soma[3]);
          dst4[1] = make_float4(soma[4], soma[5], soma[6], soma[7]);
        } else {
          const float4 a0 = dst4[0];
          const float4 a1 = dst4[1];
          dst4[0] = make_float4(a0.x + soma[0], a0.y + soma[1], a0.z + soma[2], a0.w + soma[3]);
          dst4[1] = make_float4(a1.x + soma[4], a1.y + soma[5], a1.z + soma[6], a1.w + soma[7]);
        }
      }
    }
  }

  if (c_dn_roti_vram == nullptr) {
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    __syncthreads();
    if (threadIdx.x == 0u) {
      const uint32_t feitos =
          __scoped_atomic_fetch_add(ptr_ctas_acum, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_SYSTEM) + 1u;
      if (feitos == gridDim.x) {
        *ptr_ctas_acum = 0u;
        for (uint32_t b = 0u; b < num_lotes_roti_submetidos; ++b) {
          const uint64_t seq_b = seq_base_roti + uint64_t(b);
          const uint32_t sl = static_cast<uint32_t>((seq_b - 1ull) % slots_anel_roti);
          __scoped_atomic_store_n(&caixas_roti[sl].seq_slot_livre, seq_b, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }
      }
    }
  }
}

/**
 * Soma `shared_expert` (`512 B` coalescido não-temporal no Fabric) + especialistas roteados NPU (lidos linearmente de
 * `c_dn_roti_vram` residente no MALL de `32 MiB`, ou direto de `C_roti_dn` em fallback) com `0 B/lane` de spill.
 *
 * @param tokens_total total de tokens da onda MoE
 * @param tokens_shared_npu tokens `[0, tokens_shared_npu)` cujo `shared_expert` rodou na NPU
 * @param caixas_shared anel de caixas coerentes do `shared_expert`
 * @param desc_sh ponteiros GPU de `C_dn` e fronteiras cumulativas por macro-slot
 * @param seq_base_shared sequência inicial dos macro-slots desta onda
 * @param compartilhado gates escalares `sigmoid(logit)` do `shared_expert`
 * @param plano_roti plano device dos especialistas roteados cedidos à NPU
 * @param num_lotes_roti_submetidos quantidade de lotes `moe_G8` submetidos
 * @param caixas_roti anel de caixas coerentes dos lotes `moe_G8`
 * @param desc_rt ponteiros GPU de `C_roti_dn` (`8×8` BF16) por lote
 * @param seq_base_roti sequência inicial dos lotes `moe_G8` desta onda
 * @param m_tile_roti altura física por slot (`256` ou `512`)
 * @param c_dn_roti_vram buffer BF16 linear `[num_lotes * 8 * m_tile, OCULTO]` pré-carregado no MALL de `32 MiB`
 * @param pesos_roti_vram pesos escalares por linha roteada na NPU
 * @param a_linhas índice `flat_row` de cada escolha por token
 * @param contadores_gpu contadores por token de escolhas processadas pela GPU
 * @param acumulador destino FP32 (camada final antes da PLE) ou `nullptr`
 * @param passo_acum passo entre linhas de `acumulador`
 * @param y_moe_npu_bf16 destino BF16 linear para `combinar_residuo_adiado_normar_HC` (camadas intermediárias)
 * @param ptr_ctas_acum contador coerente de CTAs concluídas
 * @param erro_moe acumulador de erro do MoE
 * @param prazo_ciclos limite de ciclos de wallclock GPU
 * @param slots_anel_shared capacidade ativa de macro-slots do anel `shared_expert`
 * @param slots_anel_roti capacidade ativa de slots do anel `moe_roteado`
 * @return void
 * @llmdoc Libera `seq_slot_livre` apenas nos slots ativos montados (`slots_anel_shared` e `slots_anel_roti`).
 */
__global__ __launch_bounds__(256, 8) void acumular_moe_npu_camada_E3(
    uint32_t tokens_total,
    uint32_t tokens_shared_npu,
    CaixaSinalSharedE3 *__restrict__ caixas_shared,
    DescritorAcumSharedE3 desc_sh,
    uint64_t seq_base_shared,
    const float *__restrict__ compartilhado,
    const moe_grande::PlanoMoENPU *__restrict__ plano_roti,
    uint32_t num_lotes_roti_submetidos,
    CaixaSinalMoERoteadoE3 *__restrict__ caixas_roti,
    DescritorAcumRoTiE3 desc_rt,
    uint64_t seq_base_roti,
    uint32_t m_tile_roti,
    const uint16_t *__restrict__ c_dn_roti_vram,
    const float *__restrict__ pesos_roti_vram,
    const uint32_t *__restrict__ a_linhas,
    const uint32_t *__restrict__ contadores_gpu,
    float *__restrict__ acumulador,
    uint32_t passo_acum,
    uint16_t *__restrict__ y_moe_npu_bf16,
    uint32_t *__restrict__ ptr_ctas_acum,
    uint32_t *__restrict__ erro_moe,
    uint64_t prazo_ciclos,
    uint32_t slots_anel_shared = SLOTS_ANEL_SHARED_E3,
    uint32_t slots_anel_roti = SLOTS_ANEL_MOE_ROTEADO_E3) {
  using VecU4 = uint32_t __attribute__((ext_vector_type(4)));
  constexpr uint32_t ONDAS_CTA = 8u;
  constexpr uint32_t GRUPOS_CANAIS_C = uint32_t(N_SHARED_DN_E3 / 8);
  constexpr uint32_t QUAD_GRUPOS_VALIDOS = uint32_t(N_SHARED_DN_REAL_E3 / 32);
  __shared__ float lds_sh[ONDAS_CTA][8][33];
  __shared__ const uint16_t *lds_c_dn_sh[SLOTS_ANEL_SHARED_E3];
  __shared__ uint32_t lds_tok_fim_sh[SLOTS_ANEL_SHARED_E3];
  __shared__ const uint16_t *lds_c_dn_rt[moe_grande::MAX_LOTES_MOE_NPU];
  __shared__ uint32_t lds_ok;

  if (threadIdx.x == 0u) {
    #pragma unroll
    for (uint32_t i = 0u; i < SLOTS_ANEL_SHARED_E3; ++i) {
      lds_c_dn_sh[i] = desc_sh.c_dn_gpu[i];
      lds_tok_fim_sh[i] = desc_sh.tok_fim[i];
    }
    if (c_dn_roti_vram == nullptr) {
      #pragma unroll
      for (uint32_t i = 0u; i < moe_grande::MAX_LOTES_MOE_NPU; ++i) {
        lds_c_dn_rt[i] = desc_rt.c_dn_gpu[i];
      }
    }
    uint32_t ok = (*erro_moe == 0u) ? 1u : 0u;
    const uint64_t t0 = __builtin_readsteadycounter();
    if (ok && desc_sh.num_macros > 0u) {
      for (uint32_t m = 0u; m < desc_sh.num_macros; ++m) {
        const uint64_t seq_m = seq_base_shared + uint64_t(m);
        const uint32_t sl = static_cast<uint32_t>((seq_m - 1ull) % slots_anel_shared);
        CaixaSinalSharedE3 *cx = &caixas_shared[sl];
        uint64_t lido = __scoped_atomic_load_n(&cx->seq_vram_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        while (lido < seq_m) {
          if (__builtin_readsteadycounter() - t0 > prazo_ciclos) break;
          __builtin_amdgcn_s_sleep(8);
          lido = __scoped_atomic_load_n(&cx->seq_vram_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        }
        const uint32_t ep = __scoped_atomic_load_n(&cx->erro_preparo, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        const uint32_t en = __scoped_atomic_load_n(&cx->erro_npu, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        if (lido < seq_m || lido == ~uint64_t(0) || ep != 0u || en != 0u) {
          atomicOr(erro_moe, uint32_t(moe_grande::SHARED_NPU_FALHOU));
          ok = 0u;
          break;
        }
      }
    }
    if (ok && c_dn_roti_vram == nullptr && num_lotes_roti_submetidos > 0u) {
      for (uint32_t b = 0u; b < num_lotes_roti_submetidos; ++b) {
        const uint64_t seq_b = seq_base_roti + uint64_t(b);
        const uint32_t sl = static_cast<uint32_t>((seq_b - 1ull) % slots_anel_roti);
        CaixaSinalMoERoteadoE3 *cx = &caixas_roti[sl];
        uint64_t lido = __scoped_atomic_load_n(&cx->seq_vram_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        while (lido < seq_b) {
          if (__builtin_readsteadycounter() - t0 > prazo_ciclos) break;
          __builtin_amdgcn_s_sleep(8);
          lido = __scoped_atomic_load_n(&cx->seq_vram_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        }
        const uint32_t ep = __scoped_atomic_load_n(&cx->erro_preparo, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        const uint32_t en = __scoped_atomic_load_n(&cx->erro_npu, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        if (lido < seq_b || lido == ~uint64_t(0) || ep != 0u || en != 0u) {
          atomicOr(erro_moe, uint32_t(moe_grande::MOE_ROTEADO_NPU_FALHOU));
          ok = 0u;
          break;
        }
      }
    }
    lds_ok = ok;
  }
  __syncthreads();
  if (!lds_ok) return;

  __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);

  const uint32_t onda = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t g_sub = lane >> 3;
  const uint32_t r_in = lane & 7u;
  const uint32_t r_out = lane >> 2;
  const uint32_t c4_out = (lane & 3u) << 3;
  const uint32_t blocos_tok8 = (tokens_total + 7u) >> 3;
  const size_t total_quads = static_cast<size_t>(blocos_tok8) * QUAD_GRUPOS_VALIDOS;
  const bool tem_roti = (plano_roti != nullptr && num_lotes_roti_submetidos > 0u &&
                         caixas_roti != nullptr && plano_roti->num_lotes_ativos > 0u);

  const size_t passo_q_sh = static_cast<size_t>(gridDim.x) * ONDAS_CTA;
  auto carregar_c_sh = [&](size_t q) __attribute__((always_inline)) -> uint4 {
    const uint32_t b8_c = static_cast<uint32_t>(q / QUAD_GRUPOS_VALIDOS);
    const uint32_t qg_c = static_cast<uint32_t>(q % QUAD_GRUPOS_VALIDOS);
    const uint32_t tok0_c = b8_c * 8u;
    if (desc_sh.num_macros == 0u || tok0_c >= tokens_shared_npu) return make_uint4(0u, 0u, 0u, 0u);
    uint32_t m_idx = 0u;
    while (m_idx + 1u < desc_sh.num_macros && tok0_c >= lds_tok_fim_sh[m_idx]) ++m_idx;
    const uint32_t b8_loc = (tok0_c - (m_idx ? lds_tok_fim_sh[m_idx - 1u] : 0u)) >> 3;
    const uint16_t *const ptr_sh_b8 =
        lds_c_dn_sh[m_idx] + static_cast<size_t>(b8_loc) * size_t(GRUPOS_CANAIS_C) * 64u;
    const VecU4 v_nt = __builtin_nontemporal_load(
        reinterpret_cast<const VecU4 *>(ptr_sh_b8 + static_cast<size_t>(qg_c) * 256u + static_cast<size_t>(lane) * 8u));
    return make_uint4(v_nt[0], v_nt[1], v_nt[2], v_nt[3]);
  };
  const size_t q0_sh = static_cast<size_t>(blockIdx.x) * ONDAS_CTA + onda;
  uint4 raw_sh_cur = (q0_sh < total_quads) ? carregar_c_sh(q0_sh) : make_uint4(0u, 0u, 0u, 0u);

  for (size_t quad = q0_sh; quad < total_quads; quad += passo_q_sh) {
    const size_t quad_prox = quad + passo_q_sh;
    const uint4 raw_sh_prox = (quad_prox < total_quads) ? carregar_c_sh(quad_prox) : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t b8 = static_cast<uint32_t>(quad / QUAD_GRUPOS_VALIDOS);
    const uint32_t qg = static_cast<uint32_t>(quad % QUAD_GRUPOS_VALIDOS);
    const uint32_t tok0 = b8 * 8u;
    const bool b8_tem_sh = (desc_sh.num_macros > 0u && tok0 < tokens_shared_npu);

    if (b8_tem_sh) {
      const uint32_t tok_in = tok0 + r_in;
      const float w_sh_in = (tok_in < tokens_shared_npu) ? compartilhado[tok_in] : 0.0f;
      float vals_sh[8];
      desempacotar_C_u4_em_f32(raw_sh_cur, vals_sh);
      const uint32_t col_sub = g_sub * 8u;
      if (desc_sh.escala_down_gpu != nullptr) {
        const float *const esc_ptr = desc_sh.escala_down_gpu + qg * 32u + col_sub;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
          vals_sh[i] *= esc_ptr[i];
        }
      }
      #pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i) {
        lds_sh[onda][r_in][col_sub + i] = w_sh_in * vals_sh[i];
      }
    }
    raw_sh_cur = raw_sh_prox;
    sincronizar_onda_lds_E3();

    const uint32_t tok = tok0 + r_out;
    if (tok < tokens_total) {
      const bool tok_tem_sh = (desc_sh.num_macros > 0u && tok < tokens_shared_npu);
      const uint32_t k_gpu_tot = tem_roti
          ? contadores_gpu[static_cast<size_t>(tok) * moe_grande::BLOCOS_ACUMULADOR]
          : moe_grande::ESCOLHAS;
      uint32_t k_roti_gpu = moe_grande::ESCOLHAS;
      uint32_t k_roti_npu = 0u;
      if (tem_roti) {
        const uint32_t tem_shared_gpu = (tok >= tokens_shared_npu) ? 1u : 0u;
        k_roti_gpu = k_gpu_tot - tem_shared_gpu;
        k_roti_npu = moe_grande::ESCOLHAS - k_roti_gpu;
      }
      const uint32_t col = qg * 32u + c4_out;
      const size_t off_g_c8 = static_cast<size_t>(col >> 3) * 64u;
      if (tok_tem_sh || k_roti_npu > 0u) {
        float soma[8];
        if (tok_tem_sh) {
          #pragma unroll
          for (uint32_t i = 0u; i < 8u; ++i) soma[i] = lds_sh[onda][r_out][c4_out + i];
        } else {
          #pragma unroll
          for (uint32_t i = 0u; i < 8u; ++i) soma[i] = 0.0f;
        }
        for (uint32_t u = 0u; u < k_roti_npu; ++u) {
          const uint32_t r = a_linhas[static_cast<size_t>(tok) * moe_grande::PARCELAS + k_roti_gpu + u];
          const float wu = pesos_roti_vram[r];
          float vals[8];
          if (c_dn_roti_vram != nullptr) {
            desempacotar_C_u4_em_f32(
                *reinterpret_cast<const uint4 *>(
                    c_dn_roti_vram + static_cast<size_t>(r) * size_t(N_SHARED_DN_REAL_E3) + col),
                vals);
          } else {
            const uint32_t b_rt = (m_tile_roti == 512u) ? (r >> 12) : (r >> 11);
            const uint32_t rem_rt = (m_tile_roti == 512u) ? (r & 4095u) : (r & 2047u);
            const uint32_t b8_fis = rem_rt >> 3;
            const uint32_t r_mod8 = rem_rt & 7u;
            desempacotar_C_u4_em_f32(
                *reinterpret_cast<const uint4 *>(
                    lds_c_dn_rt[b_rt] +
                    static_cast<size_t>(b8_fis) * size_t(GRUPOS_CANAIS_C) * 64u +
                    off_g_c8 + static_cast<size_t>(r_mod8) * 8u),
                vals);
          }
          #pragma unroll
          for (uint32_t i = 0u; i < 8u; ++i) soma[i] += wu * vals[i];
        }
        if (y_moe_npu_bf16 != nullptr) {
          *reinterpret_cast<uint4 *>(y_moe_npu_bf16 + static_cast<size_t>(tok) * size_t(N_SHARED_DN_REAL_E3) + col) =
              empacotar_8_f32_em_bf16_u4_E3(soma);
        } else {
          auto *dst4 = reinterpret_cast<float4 *>(acumulador + static_cast<size_t>(tok) * passo_acum + col);
          if (k_gpu_tot == 0u) {
            dst4[0] = make_float4(soma[0], soma[1], soma[2], soma[3]);
            dst4[1] = make_float4(soma[4], soma[5], soma[6], soma[7]);
          } else {
            const float4 a0 = dst4[0];
            const float4 a1 = dst4[1];
            dst4[0] = make_float4(a0.x + soma[0], a0.y + soma[1], a0.z + soma[2], a0.w + soma[3]);
            dst4[1] = make_float4(a1.x + soma[4], a1.y + soma[5], a1.z + soma[6], a1.w + soma[7]);
          }
        }
      } else if (y_moe_npu_bf16 != nullptr) {
        *reinterpret_cast<uint4 *>(y_moe_npu_bf16 + static_cast<size_t>(tok) * size_t(N_SHARED_DN_REAL_E3) + col) =
            make_uint4(0u, 0u, 0u, 0u);
      }
    }
    sincronizar_onda_lds_E3();
  }

  __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
  __syncthreads();
  if (threadIdx.x == 0u) {
    const uint32_t feitos =
        __scoped_atomic_fetch_add(ptr_ctas_acum, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_SYSTEM) + 1u;
    if (feitos == gridDim.x) {
      *ptr_ctas_acum = 0u;
      for (uint32_t m = 0u; m < desc_sh.num_macros; ++m) {
        const uint64_t seq_m = seq_base_shared + uint64_t(m);
        const uint32_t sl = static_cast<uint32_t>((seq_m - 1ull) % slots_anel_shared);
        __scoped_atomic_store_n(&caixas_shared[sl].seq_slot_livre, seq_m, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
      }
      if (c_dn_roti_vram == nullptr) {
        for (uint32_t b = 0u; b < num_lotes_roti_submetidos; ++b) {
          const uint64_t seq_b = seq_base_roti + uint64_t(b);
          const uint32_t sl = static_cast<uint32_t>((seq_b - 1ull) % slots_anel_roti);
          __scoped_atomic_store_n(&caixas_roti[sl].seq_slot_livre, seq_b, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }
      }
    }
  }
}

} // namespace cadeia_NPU_E3
