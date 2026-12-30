/**
 * Consulta leve e cacheada (host-side) da topologia real de WGPs, presença do MALL de 32 MiB e RAM física do host.
 *
 * Responsabilidades:
 * - determinar o número exato de WGPs (`wgps_dispositivo_atual`) do dispositivo HIP corrente em RDNA 3.5 (`gfx1151` =
 *   `20`/`16`/`8`, `gfx1150` = `8`/`6`, `gfx1152` = `4`/`2`), priorizando `simd_count / 4` da topologia KFD no Linux
 *   quando disponível e detectando tanto o relato em WGPs quanto o relato em CUs (`maxThreadsPerMultiProcessor <= 1024`
 *   com `mp` par) de `hipDeviceProp_t::multiProcessorCount` sem KFD (Windows WDDM e WSL2);
 * - expor `obter_topologia_dispositivo_atual()`, `tem_mall_32mb_atual()` (`true` apenas no Strix Halo `gfx1151` quando
 *   `NAPKIN_SIMULAR_MALL` não força `0` e `NAPKIN_SIMULAR_WGPS` não força `<= 8`), `vgprs_por_simd_atual()` (`1536` no
 *   ISA físico `gfx1151`, `1024` em `gfx1150`/`gfx1152`) e `granulo_vgpr_atual()` (`24` vs `16`, sempre pelo ISA físico);
 * - expor `ram_fisica_host_bytes()` no Windows (`GlobalMemoryStatusEx`) e no Linux (`_SC_PHYS_PAGES * page_size` somado
 *   ao carveout UMA `mem_info_vram_total` da APU no sysfs DRM quando presente), com suporte a `NAPKIN_SIMULAR_RAM_GB`.
 *
 * @package megakernel.native.gfx1151
 * @llmdoc Funções `inline` seguras entre múltiplas unidades de tradução HIP (`.hip`). As propriedades do dispositivo HIP
 *   e do host são cacheadas de forma thread-safe na primeira consulta; variáveis de ambiente de simulação
 *   (`NAPKIN_SIMULAR_WGPS`, `NAPKIN_SIMULAR_MALL` e `NAPKIN_SIMULAR_RAM_GB`) são verificadas dinamicamente, limitando
 *   `NAPKIN_SIMULAR_WGPS` ao teto físico `info.wgps` para evitar co-residência spin-wait com deadlock em GPUs `< 20` WGPs.
 */
#pragma once

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>

namespace megakernel::topologia_wgp {

namespace detalhe {

/** Metadados cacheados por índice de dispositivo HIP. */
struct InfoTopologiaDispositivo {
    uint32_t wgps = 1u;
    bool eh_gfx1151 = false;
};

/** Entrada atômica de cache por dispositivo HIP. */
struct EntradaCacheDispositivo {
    std::atomic<bool> pronto{false};
    InfoTopologiaDispositivo info{};
};

/**
 * Lê e valida o override opcional `NAPKIN_SIMULAR_WGPS` (`1..64`).
 *
 * @return uint32_t valor simulado em `1..64`, ou `0` quando a variável não está definida
 * @throws std::invalid_argument quando definida com valor fora de `1..64` ou não inteiro
 * @llmdoc Rejeita valores silenciosamente inválidos para evitar simulação ambígua de grade GPU.
 */
inline uint32_t ler_simulacao_wgps_env() {
    const char* env = std::getenv("NAPKIN_SIMULAR_WGPS");
    if (env == nullptr || env[0] == '\0') return 0u;
    char* fim = nullptr;
    errno = 0;
    const long val = std::strtol(env, &fim, 10);
    if (errno != 0 || fim == env || *fim != '\0' || val < 1 || val > 64) {
        throw std::invalid_argument("NAPKIN_SIMULAR_WGPS must be an integer between 1 and 64");
    }
    return uint32_t(val);
}

/**
 * Lê e valida o override opcional `NAPKIN_SIMULAR_MALL` (`0` ou `1`).
 *
 * @return int `-1` quando a variável não está definida, `0` quando simula ausência de MALL ou `1` quando força MALL 32 MiB
 * @throws std::invalid_argument quando definida com valor diferente de `0` e `1`
 * @llmdoc Permite ensaiar heurísticas de MALL independentemente do número de WGPs e sem alterar o tamanho físico do
 *   arquivo de VGPRs do ISA (`vgprs_por_simd_atual` / `granulo_vgpr_atual`).
 */
inline int ler_simulacao_mall_env() {
    const char* env = std::getenv("NAPKIN_SIMULAR_MALL");
    if (env == nullptr || env[0] == '\0') return -1;
    if (env[0] == '0' && env[1] == '\0') return 0;
    if (env[0] == '1' && env[1] == '\0') return 1;
    throw std::invalid_argument("NAPKIN_SIMULAR_MALL must be 0 or 1");
}

#if !defined(_WIN32)
/**
 * Consulta `simd_count` do nó GPU correspondente em `/sys/class/kfd/kfd/topology/nodes` no Linux.
 *
 * @param dominio_pci `pciDomainID` reportado pelo HIP
 * @param barramento_pci `pciBusID` reportado pelo HIP
 * @param dispositivo_pci `pciDeviceID` reportado pelo HIP
 * @return uint32_t `simd_count` do nó KFD correspondente, ou `0` quando o sysfs KFD não existir (ex.: WSL2)
 * @throws Não lança; erros de acesso ao sysfs devolvem `0`.
 * @llmdoc Casa `(domain, bus, device)` via `location_id` do KFD; quando há apenas um nó GPU (`simd_count > 0`) no host,
 *   usa-o como fallback direto para APUs integradas.
 */
inline uint32_t consultar_simd_count_kfd_linux(int dominio_pci, int barramento_pci, int dispositivo_pci) noexcept {
    std::error_code ec;
    const std::filesystem::path raiz("/sys/class/kfd/kfd/topology/nodes");
    if (!std::filesystem::is_directory(raiz, ec)) return 0u;

    uint32_t simd_unico = 0u;
    uint32_t nos_gpu = 0u;
    for (const auto& ent : std::filesystem::directory_iterator(raiz, ec)) {
        if (ec) break;
        const auto arq = ent.path() / "properties";
        if (!std::filesystem::is_regular_file(arq, ec)) continue;
        std::ifstream f(arq);
        if (!f) continue;

        uint64_t simd_count = 0ull;
        uint64_t domain = 0ull;
        uint64_t location_id = 0ull;
        bool tem_domain = false;
        bool tem_loc = false;
        std::string chave;
        uint64_t valor = 0ull;
        while (f >> chave >> valor) {
            if (chave == "simd_count") {
                simd_count = valor;
            } else if (chave == "domain") {
                domain = valor;
                tem_domain = true;
            } else if (chave == "location_id") {
                location_id = valor;
                tem_loc = true;
            }
        }
        if (simd_count == 0ull) continue;
        ++nos_gpu;
        simd_unico = uint32_t(simd_count);
        if (tem_domain && tem_loc) {
            const int bus_kfd = int((location_id >> 8) & 0xFFull);
            const int dev_kfd = int((location_id >> 3) & 0x1Full);
            if (int(domain) == dominio_pci && bus_kfd == barramento_pci && dev_kfd == dispositivo_pci) {
                return uint32_t(simd_count);
            }
        }
    }
    return (nos_gpu == 1u) ? simd_unico : 0u;
}

/**
 * Lê o carveout `mem_info_vram_total` da APU integrada AMD correspondente ao dispositivo HIP `dev_hip` no sysfs DRM do Linux.
 *
 * @param dev_hip índice do dispositivo HIP (`0` por padrão)
 * @return uint64_t bytes de VRAM carveout UMA reportados pelo driver `amdgpu`, ou `0` em GPU discreta / sysfs ausente
 * @throws Não lança; ausência de `/sys/class/drm` ou dispositivo discreto devolve `0`.
 * @llmdoc Em APUs RDNA 3.5 bare-metal Linux, a RAM dedicada ao carveout UMA da BIOS é subtraída das páginas visíveis do
 *   kernel e exposta em `mem_info_vram_total`. Ignora placas discretas (`prop.integrated == 0`) e casa `PCI_SLOT_NAME`
 *   do dispositivo HIP antes de somar a VRAM ao orçamento de RAM física.
 */
inline uint64_t consultar_vram_carveout_sysfs_linux(int dev_hip = 0) noexcept {
    hipDeviceProp_t prop{};
    bool tem_prop = false;
    if (hipGetDeviceProperties(&prop, dev_hip) == hipSuccess) {
        if (prop.integrated == 0) return 0ull;
        tem_prop = true;
    }
    char pci_alvo[32]{};
    if (tem_prop) {
        std::snprintf(pci_alvo, sizeof(pci_alvo), "%04x:%02x:%02x.",
                      unsigned(prop.pciDomainID) & 0xFFFFu,
                      unsigned(prop.pciBusID) & 0xFFu,
                      unsigned(prop.pciDeviceID) & 0xFFu);
    }
    std::error_code ec;
    const std::filesystem::path raiz("/sys/class/drm");
    if (!std::filesystem::is_directory(raiz, ec)) return 0ull;
    uint32_t cartoes_amd = 0u;
    uint64_t vram_unico = 0ull;
    for (const auto& ent : std::filesystem::directory_iterator(raiz, ec)) {
        if (ec) break;
        const std::string nome = ent.path().filename().string();
        if (nome.rfind("card", 0) != 0 || nome.find('-') != std::string::npos) continue;
        const auto dev = ent.path() / "device";
        std::ifstream fv(dev / "vendor");
        std::string vendor;
        if (!(fv >> vendor) || (vendor != "0x1002" && vendor != "0X1002")) continue;
        std::ifstream fm(dev / "mem_info_vram_total");
        unsigned long long vram = 0ull;
        if (!(fm >> vram) || vram == 0ull) continue;
        ++cartoes_amd;
        vram_unico = uint64_t(vram);
        if (tem_prop) {
            std::ifstream fue(dev / "uevent");
            std::string linha;
            while (std::getline(fue, linha)) {
                if (linha.rfind("PCI_SLOT_NAME=", 0) == 0 &&
                    linha.compare(14, std::strlen(pci_alvo), pci_alvo) == 0) {
                    return uint64_t(vram);
                }
            }
        }
    }
    return (!tem_prop && cartoes_amd == 1u) ? vram_unico : 0ull;
}
#endif

/**
 * Consulta e cacheia os metadados de topologia WGP e arquitetura do dispositivo HIP atual.
 *
 * @return InfoTopologiaDispositivo estrutura com `wgps >= 1` e flag `eh_gfx1151`
 * @throws std::runtime_error quando `hipGetDeviceProperties` falha
 * @llmdoc Cache estático para até 64 dispositivos HIP; lock-free após a primeira consulta do dispositivo.
 */
inline InfoTopologiaDispositivo obter_info_dispositivo_atual() {
    static constexpr size_t MAX_DISPOSITIVOS = 64u;
    static std::array<EntradaCacheDispositivo, MAX_DISPOSITIVOS> cache{};
    static std::mutex trava;

    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0) dev = 0;
    if (size_t(dev) < MAX_DISPOSITIVOS && cache[size_t(dev)].pronto.load(std::memory_order_acquire)) {
        return cache[size_t(dev)].info;
    }

    std::lock_guard<std::mutex> guarda(trava);
    if (size_t(dev) < MAX_DISPOSITIVOS && cache[size_t(dev)].pronto.load(std::memory_order_relaxed)) {
        return cache[size_t(dev)].info;
    }

    hipDeviceProp_t prop{};
    const hipError_t err = hipGetDeviceProperties(&prop, dev);
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("failed to query HIP device properties for WGP topology: ") +
                                 hipGetErrorString(err));
    }

    const bool eh_gfx1151 = (std::strncmp(prop.gcnArchName, "gfx1151", 7) == 0);
    const bool eh_gfx1150 = (std::strncmp(prop.gcnArchName, "gfx1150", 7) == 0);
    const bool eh_gfx1152 = (std::strncmp(prop.gcnArchName, "gfx1152", 7) == 0);
    const bool eh_gfx11 = (std::strncmp(prop.gcnArchName, "gfx11", 5) == 0);

    uint32_t wgps = 0u;
#if !defined(_WIN32)
    if (eh_gfx11) {
        const uint32_t simd_count = consultar_simd_count_kfd_linux(prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
        if (simd_count >= 4u) {
            wgps = simd_count / 4u;
        }
    }
#endif
    if (wgps == 0u) {
        const uint32_t mp = (prop.multiProcessorCount > 0) ? uint32_t(prop.multiProcessorCount) : 1u;
        const bool modo_cu = (prop.maxThreadsPerMultiProcessor > 0 &&
                              prop.maxThreadsPerMultiProcessor <= 1024 &&
                              (mp % 2u) == 0u);
        if (modo_cu || (eh_gfx1151 && mp > 20u) || (eh_gfx1150 && mp > 8u) || (eh_gfx1152 && mp > 4u)) {
            wgps = mp / 2u;
        } else {
            wgps = mp;
        }
    }
    InfoTopologiaDispositivo info{};
    info.wgps = std::max<uint32_t>(1u, wgps);
    info.eh_gfx1151 = eh_gfx1151;

    if (size_t(dev) < MAX_DISPOSITIVOS) {
        cache[size_t(dev)].info = info;
        cache[size_t(dev)].pronto.store(true, std::memory_order_release);
    }
    return info;
}

}  // namespace detalhe

using InfoTopologiaDispositivo = detalhe::InfoTopologiaDispositivo;

/**
 * Consulta (com cache thread-safe por dispositivo HIP) a topologia física real de WGPs e o flag `eh_gfx1151`.
 *
 * @return InfoTopologiaDispositivo estrutura com `wgps >= 1` físicos e `eh_gfx1151`
 * @throws std::runtime_error quando `hipGetDeviceProperties` falha
 * @llmdoc Não sofre efeito de `NAPKIN_SIMULAR_WGPS` nem de `NAPKIN_SIMULAR_MALL`: reflete sempre o silício físico.
 */
inline InfoTopologiaDispositivo obter_topologia_dispositivo_atual() {
    return detalhe::obter_info_dispositivo_atual();
}

/**
 * Retorna a quantidade de Workgroup Processors (WGPs) efetiva do dispositivo HIP corrente.
 *
 * @return uint32_t quantidade de WGPs (`>= 1`; ex.: `20`/`16`/`8` no Strix Halo, `8`/`6` no Strix Point, `4`/`2` no Krackan Point)
 * @throws std::invalid_argument quando `NAPKIN_SIMULAR_WGPS` está definida fora de `1..64`
 * @throws std::runtime_error quando `hipGetDeviceProperties` falha
 * @llmdoc Respeita `NAPKIN_SIMULAR_WGPS` apenas para reduzir WGPs (`std::min(simulado, info.wgps)`), impedindo que
 *   `NAPKIN_SIMULAR_WGPS=20` numa GPU física de `< 20` WGPs habilite co-residência spin-wait com deadlock.
 */
inline uint32_t wgps_dispositivo_atual() {
    const uint32_t simulado = detalhe::ler_simulacao_wgps_env();
    const auto info = obter_topologia_dispositivo_atual();
    if (simulado != 0u) return std::min(simulado, info.wgps);
    return info.wgps;
}

/**
 * Indica se o dispositivo HIP corrente dispõe do cache MALL (Infinity Cache) de 32 MiB.
 *
 * @return bool `true` em `gfx1151` (salvo override `NAPKIN_SIMULAR_MALL=0` ou `NAPKIN_SIMULAR_WGPS <= 8`); `false` nos demais
 * @throws std::invalid_argument quando `NAPKIN_SIMULAR_MALL` não é `0|1` ou `NAPKIN_SIMULAR_WGPS` está fora de `1..64`
 * @throws std::runtime_error quando `hipGetDeviceProperties` falha
 * @llmdoc Strix Halo (`gfx1151`, incluindo Radeon `8060S`/`8050S`/`8040S`) possui 32 MiB de MALL; Strix Point (`gfx1150`)
 *   e Krackan Point (`gfx1152`) não possuem MALL. `NAPKIN_SIMULAR_MALL=0|1` sobrepõe explicitamente a detecção para testes.
 */
inline bool tem_mall_32mb_atual() {
    const int sim_mall = detalhe::ler_simulacao_mall_env();
    const uint32_t simulado = detalhe::ler_simulacao_wgps_env();
    const auto info = obter_topologia_dispositivo_atual();
    if (sim_mall >= 0) return sim_mall != 0;
    if (simulado != 0u && simulado <= 8u) return false;
    return info.eh_gfx1151;
}

/**
 * Retorna a quantidade física de VGPRs Wave32 por SIMD do ISA do dispositivo HIP corrente.
 *
 * @return uint32_t `1536` no Strix Halo (`gfx1151`, inclusive Radeon `8040S`) e `1024` em `gfx1150` / `gfx1152`
 * @throws std::runtime_error quando `hipGetDeviceProperties` falha
 * @llmdoc Lê sempre o ISA físico (`obter_topologia_dispositivo_atual().eh_gfx1151`), desacoplado de `tem_mall_32mb_atual()`
 *   e de variáveis de simulação, pois o alocador de registradores do hardware segue estritamente a arquitetura `gfx*`.
 */
inline uint32_t vgprs_por_simd_atual() {
    return obter_topologia_dispositivo_atual().eh_gfx1151 ? 1536u : 1024u;
}

/**
 * Retorna o grânulo físico de alocação de VGPRs Wave32 por onda do ISA do dispositivo HIP corrente.
 *
 * @return uint32_t `24` no Strix Halo (`gfx1151`, inclusive Radeon `8040S`) e `16` em `gfx1150` / `gfx1152`
 * @throws std::runtime_error quando `hipGetDeviceProperties` falha
 * @llmdoc Pareado com `vgprs_por_simd_atual()` e lido sempre de `obter_topologia_dispositivo_atual().eh_gfx1151`:
 *   `gfx1151` aloca VGPRs em múltiplos de `24` (`1536` por SIMD) e `gfx1150`/`gfx1152` em múltiplos de `16` (`1024` por SIMD).
 */
inline uint32_t granulo_vgpr_atual() {
    return obter_topologia_dispositivo_atual().eh_gfx1151 ? 24u : 16u;
}

/**
 * Retorna a RAM física total instalada no host em bytes, respeitando `NAPKIN_SIMULAR_RAM_GB` quando definida.
 *
 * @param dev_hip índice do dispositivo HIP (`0` por padrão) para identificar carveout UMA de APU integrada no Linux
 * @return uint64_t total de bytes de RAM física do host
 * @throws std::invalid_argument quando `NAPKIN_SIMULAR_RAM_GB` não é um número real positivo
 * @throws std::runtime_error quando todas as consultas de memória física do sistema operacional falham
 * @llmdoc Fonte única de verdade para orçamento de RAM do host (compartilhada com `npu_e3`). No Windows usa SMBIOS
 *   (`GetPhysicallyInstalledSystemMemory`) com fallback `GlobalMemoryStatusEx`; no Linux prioriza os blocos físicos de
 *   `/sys/devices/system/memory` (ou `sysconf(_SC_PHYS_PAGES)` / `/proc/meminfo`) somados ao carveout UMA somente
 *   quando `dev_hip` é uma APU integrada (`prop.integrated != 0`).
 */
inline uint64_t ram_fisica_host_bytes(int dev_hip = 0) {
    const char* env = std::getenv("NAPKIN_SIMULAR_RAM_GB");
    if (env != nullptr && env[0] != '\0') {
        char* fim = nullptr;
        errno = 0;
        const double gb = std::strtod(env, &fim);
        if (errno != 0 || fim == env || *fim != '\0' || !std::isfinite(gb) || gb <= 0.0) {
            throw std::invalid_argument("NAPKIN_SIMULAR_RAM_GB must be a positive finite number");
        }
        return uint64_t(gb * double(1ull << 30));
    }

    static constexpr size_t MAX_DEV_RAM = 64u;
    static std::array<std::atomic<uint64_t>, MAX_DEV_RAM> cache_ram{};
    const size_t idx_cache = (dev_hip >= 0 && size_t(dev_hip) < MAX_DEV_RAM) ? size_t(dev_hip) : 0u;
    const uint64_t lido = cache_ram[idx_cache].load(std::memory_order_acquire);
    if (lido != 0ull) return lido;

    uint64_t total = 0ull;
#if defined(_WIN32)
    (void)dev_hip;
    ULONGLONG ram_kb = 0ull;
    if (GetPhysicallyInstalledSystemMemory(&ram_kb) && ram_kb > 0ull) {
        total = uint64_t(ram_kb) * 1024ull;
    } else {
        MEMORYSTATUSEX st{};
        st.dwLength = sizeof(st);
        if (!GlobalMemoryStatusEx(&st) || st.ullTotalPhys == 0ull) {
            throw std::runtime_error("GlobalMemoryStatusEx failed to query physical host RAM");
        }
        total = uint64_t(st.ullTotalPhys);
    }
#else
    const uint64_t vram_uma = detalhe::consultar_vram_carveout_sysfs_linux(dev_hip);
    uint64_t bytes_so = 0ull;
    {
        std::error_code ec_mem;
        const std::filesystem::path dir_blocos("/sys/devices/system/memory");
        std::ifstream fbs(dir_blocos / "block_size_bytes");
        std::string hex_tam;
        if (fbs >> hex_tam) {
            char* fim = nullptr;
            const unsigned long long tam_bloco = std::strtoull(hex_tam.c_str(), &fim, 16);
            if (fim != hex_tam.c_str() && tam_bloco > 0ull) {
                uint64_t qtd_blocos = 0ull;
                for (const auto& ent : std::filesystem::directory_iterator(dir_blocos, ec_mem)) {
                    const std::string nm = ent.path().filename().string();
                    if (nm.size() > 6u && nm.rfind("memory", 0) == 0 &&
                        nm.find_first_not_of("0123456789", 6) == std::string::npos) {
                        ++qtd_blocos;
                    }
                }
                if (qtd_blocos > 0ull) {
                    bytes_so = qtd_blocos * uint64_t(tam_bloco);
                }
            }
        }
    }
    if (bytes_so == 0ull) {
        const long paginas = ::sysconf(_SC_PHYS_PAGES);
        const long tam_pagina = ::sysconf(_SC_PAGESIZE);
        if (paginas > 0 && tam_pagina > 0) {
            bytes_so = uint64_t(paginas) * uint64_t(tam_pagina);
        }
    }
    if (bytes_so == 0ull) {
        std::ifstream fmi("/proc/meminfo");
        std::string chave;
        unsigned long long kb = 0ull;
        std::string unid;
        while (fmi >> chave >> kb) {
            std::getline(fmi, unid);
            if (chave == "MemTotal:" && kb > 0ull) {
                bytes_so = uint64_t(kb) * 1024ull;
                break;
            }
        }
    }
    if (bytes_so == 0ull) {
        throw std::runtime_error("failed to query physical host RAM on Linux (/sys/devices/system/memory, sysconf, /proc/meminfo)");
    }
    total = bytes_so + vram_uma;
#endif
    cache_ram[idx_cache].store(total, std::memory_order_release);
    return total;
}

}  // namespace megakernel::topologia_wgp
