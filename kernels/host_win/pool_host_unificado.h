/**
 * Primitivas multiplataforma do Pool Host Unificado (`UMA = 2 GB` + `90%` WDDM `Seg 3` no Windows 11 e `90%` GTT no
 * Linux) e de registro efêmero `CoarseGrained` zero-pin para pesos `B` da NPU XDNA 2 nos 4 motores C++ do NAPKIN.
 *
 * Responsabilidades:
 * - alocar e liberar blocos de pesos, arenas e caches KV no Pool Host Unificado (`alocar_pool_host_unificado` e
 *   `liberar_pool_host_unificado`) de forma determinística e fail-loud, preservando a reserva mínima de VRAM dedicada
 *   para filas AQL/kernargs no Linux (`hipHostMallocNonCoherent`) e usando o segmento unificado WDDM `Seg 3` no Windows;
 * - consultar a memória efetivamente livre no Pool Host Unificado (`consultar_livre_pool_host_unificado`), somando no
 *   Linux a folga real de GTT (`/sys/class/drm/card<N>/device/mem_info_gtt_*` limitada por `MemAvailable`) à VRAM acima
 *   da reserva, evitando falsas recusas quando `hipMemGetInfo` reporta apenas o carveout UMA de `2 GB`;
 * - prover `RegistroEfemeroCoarseNPU` para registrar temporariamente BOs `xrt::bo` (`host_only`) na GPU com
 *   `hipHostRegisterMapped | hipExtHostRegisterCoarseGrained` (`~211,5 GB/s`, `2,85×` mais rápido que fine-grained)
 *   apenas durante os milissegundos do kernel `preparar_B_*_E3`, desregistrando-os imediatamente após a formatação para
 *   que os BOs `B` da NPU consumam `0 B` do orçamento GPU `DXCore`, `0 B` de tabelas de página `Seg 0` e `0 B` do teto
 *   de `56 GiB` de `ExistingSysMem` do Windows NT;
 * - prover `RegistroCoarsePersistenteGPUNPU` quando uma fatia de pesos ou buffer compartilhado permanece mapeada
 *   simultaneamente para leitura direta `CoarseGrained` na GPU (cacheável em L2/MALL) e DMA na NPU XDNA 2;
 * - prover `alocar_alinhado_pool_host_unificado` e o sub-alocador RAII `SuperSlabPoolHostUnificado` (super-slabs de
 *   `512 MiB` com base alinhada a `2 MiB` e sub-alocações alinhadas a `256 B` / `4 KiB`), coalescendo mais de mil
 *   micro-alocações `(hipMalloc)` em poucos blocos contíguos amigáveis às huge-pages `64 KiB / 2 MiB` da `UTCL2`.
 *
 * @package megakernel.host_win
 * @llmdoc Portável Windows (`_WIN32`) e Linux (`__linux__`), sem dependência obrigatória de cabeçalhos XRT para que
 *   possa ser incluído tanto em unidades de tradução só-GPU quanto nas sessões NPU E3.
 */
#pragma once

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <hip/hip_ext.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef hipExtHostRegisterCoarseGrained
#define hipExtHostRegisterCoarseGrained 0x8
#endif

namespace megakernel::host_win {

/**
 * Teto bruto por fatia (`48 MiB`) para alocações quentes destinadas ao `Segment 0` (`GPU Dedicated` carveout,
 * `UMA = 2 GB`) no Windows ROCm 10.3 WDDM.
 *
 * @llmdoc No seletor `Device::chooseHeap` do driver PAL Windows ROCm 10.3 com `localHeap` pequeno (`UMA = 2 GB`), o
 *   corte exato de sub-alocação no `localHeap` (`Segment 0`) é `<= 64 MiB` (`67.108.864 B` brutos no `(hipMalloc)`,
 *   incluindo qualquer folga de alinhamento); pedidos `> 64 MiB` (como `64 MiB + 2 MiB = 66 MiB`) são desviados para o
 *   `Segment 3` (`GpuHeapGartUswc` / `GPU Shared`). Com `48 MiB` nominais, mesmo somando `+2 MiB` de alinhamento a
 *   chamada bruta a `(hipMalloc)` pede no máximo `50 MiB <= 64 MiB`, entrando deterministicamente no `Segment 0`.
 */
inline constexpr size_t FATIA_MAX_SEGMENTO0_WDDM = 48ull << 20;

/**
 * Piso mínimo de alocação única (`160 MiB > 128 MiB`) que força o seletor `Device::chooseHeap` do PAL Windows ROCm 10.3
 * a alocar diretamente no `Segment 3` (`GpuHeapGartUswc`) sem consumir um único byte do `Segment 0`.
 */
inline constexpr size_t PISO_ALOCACAO_SEGMENTO3_WDDM = size_t(160) << 20;

/** Origem física da alocação no Pool Host Unificado para liberação determinística. */
enum class DonoPoolHostUnificado : uint8_t {
    Nenhum = 0,          ///< Bloco vazio / já liberado
    Device = 1,          ///< Alocado via `(hipMalloc)` (WDDM `Seg 0`/`Seg 3` no Windows ou VRAM acima da reserva no Linux)
    HostNonCoherent = 2, ///< Alocado via `hipHostMalloc(..., hipHostMallocNonCoherent)` (transbordo GTT no Linux)
};

/**
 * Descritor de um bloco alocado no Pool Host Unificado.
 *
 * @llmdoc `ptr_gpu` é o ponteiro acessível pelos kernels HIP (`device pointer`); `ptr_base` é o ponteiro original
 *   entregue a `(hipFree)` ou `hipHostFree`.
 */
struct BlocoPoolHostUnificado {
    void* ptr_gpu = nullptr;
    void* ptr_base = nullptr;
    size_t bytes = 0u;
    DonoPoolHostUnificado dono = DonoPoolHostUnificado::Nenhum;

    /**
     * Indica se o bloco possui alocação ativa válida.
     *
     * @return bool verdadeiro se `ptr_gpu != nullptr` e `dono != DonoPoolHostUnificado::Nenhum`
     * @llmdoc Não invoca APIs do runtime HIP.
     */
    bool ativo() const noexcept {
        return ptr_gpu != nullptr && ptr_base != nullptr && dono != DonoPoolHostUnificado::Nenhum;
    }
};

namespace detalhe_pool_host_unificado {

#if defined(__linux__)
/**
 * Lê um inteiro sem sinal em bytes de um arquivo sysfs do driver `amdgpu`.
 *
 * @param caminho caminho absoluto em `/sys/class/drm/...`
 * @param valor_out recebe o valor lido em bytes quando bem-sucedido
 * @return bool verdadeiro se o arquivo existir e contiver um inteiro válido
 * @llmdoc Usado na contabilidade somente-leitura do GTT no Linux.
 */
inline bool ler_u64_sysfs_pool(const std::filesystem::path& caminho, uint64_t& valor_out) noexcept {
    std::ifstream f(caminho);
    if (!f.is_open()) return false;
    uint64_t v = 0ull;
    if (!(f >> v)) return false;
    valor_out = v;
    return true;
}

/**
 * Lê `MemAvailable` de `/proc/meminfo` em bytes no Linux.
 *
 * @return uint64_t bytes de RAM disponíveis para alocação sem swap (`0` se indisponível)
 * @llmdoc Usado para limitar a folga teórica de GTT pela RAM física efetivamente livre no host.
 */
inline uint64_t ler_mem_available_linux_bytes() noexcept {
    std::ifstream f("/proc/meminfo");
    if (!f.is_open()) return 0ull;
    std::string chave;
    uint64_t valor_kib = 0ull;
    std::string unidade;
    while (f >> chave >> valor_kib) {
        std::getline(f, unidade);
        if (chave == "MemAvailable:") {
            return valor_kib * 1024ull;
        }
    }
    return 0ull;
}

/**
 * Consulta a folga real de GTT (`mem_info_gtt_total - mem_info_gtt_used`) do dispositivo HIP ativo no Linux.
 *
 * @param hip_dev índice do dispositivo HIP a casar pelo endereço PCI BDF (`hipDeviceGetPCIBusId`)
 * @return std::optional<uint64_t> bytes livres no GTT (`0` quando GTT está esgotado; `std::nullopt` se sysfs não existir)
 * @llmdoc Casa primeiro o BDF PCI exato do dispositivo HIP (evitando ler uma dGPU ociosa em notebook híbrido); se o BDF
 *   não estiver acessível, restringe o fallback a dispositivos AMD (`vendor == 0x1002`).
 */
inline std::optional<uint64_t> consultar_folga_gtt_sysfs_linux_bytes(int hip_dev = 0) noexcept {
    std::error_code ec;
    const std::filesystem::path base("/sys/class/drm");
    if (!std::filesystem::exists(base, ec)) return std::nullopt;

    std::string bdf_alvo;
    char bdf_buf[64] = {};
    if (hipDeviceGetPCIBusId(bdf_buf, static_cast<int>(sizeof(bdf_buf)), hip_dev) == hipSuccess) {
        bdf_alvo = bdf_buf;
        for (char& ch : bdf_alvo) {
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }
    } else {
        (void)hipGetLastError();
    }

    std::optional<uint64_t> fallback_amd;
    for (const auto& entrada : std::filesystem::directory_iterator(base, ec)) {
        if (ec) break;
        const std::string nome = entrada.path().filename().string();
        if (nome.rfind("card", 0) != 0 || nome.find('-') != std::string::npos) continue;
        const auto dev_dir = entrada.path() / "device";
        uint64_t gtt_total = 0ull;
        uint64_t gtt_usado = 0ull;
        if (!ler_u64_sysfs_pool(dev_dir / "mem_info_gtt_total", gtt_total) ||
            !ler_u64_sysfs_pool(dev_dir / "mem_info_gtt_used", gtt_usado)) {
            continue;
        }
        const uint64_t folga = (gtt_total > gtt_usado) ? (gtt_total - gtt_usado) : 0ull;

        if (!bdf_alvo.empty()) {
            std::error_code ec_sym;
            const auto alvo_sym = std::filesystem::read_symlink(dev_dir, ec_sym);
            if (!ec_sym) {
                std::string bdf_card = alvo_sym.filename().string();
                for (char& ch : bdf_card) {
                    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                }
                if (bdf_card == bdf_alvo) {
                    return folga;
                }
            }
        }

        uint64_t vendor_id = 0ull;
        std::ifstream fv(dev_dir / "vendor");
        if (fv.is_open()) {
            fv >> std::hex >> vendor_id;
        }
        if (vendor_id == 0x1002ull) {
            fallback_amd = fallback_amd.has_value() ? std::max<uint64_t>(*fallback_amd, folga) : folga;
        }
    }
    return fallback_amd;
}
#endif

/**
 * Calcula a reserva segura de VRAM dedicada no Linux para filas AQL, kernargs e descritores internos do ROCr.
 *
 * @param total_vram_bytes tamanho total do carveout UMA reportado por `hipMemGetInfo`
 * @return size_t bytes que não devem ser consumidos por tensores de modelo na VRAM dedicada
 * @llmdoc Espelha a regra de `memoria_transbordo_linux.h`: `1 GiB` quando `total > 2 GiB`, ou `25%` quando `<= 2 GiB`.
 */
constexpr size_t reserva_segura_vram_linux_bytes(size_t total_vram_bytes) noexcept {
    constexpr size_t UM_GIB = size_t(1) << 30;
    return (total_vram_bytes <= 2u * UM_GIB) ? (total_vram_bytes / 4u) : UM_GIB;
}

}  // namespace detalhe_pool_host_unificado

/**
 * Consulta a quantidade real de bytes livres para alocação no Pool Host Unificado (Windows WDDM ou Linux VRAM+GTT).
 *
 * @return uint64_t bytes disponíveis no Pool Host Unificado
 * @throws std::runtime_error se `hipMemGetInfo` falhar e não houver telemetria alternativa válida
 * @llmdoc No Windows com `UMA = 2 GB` e `90%` WDDM (`windows-unified-memory.reg`), `hipMemGetInfo` já reflete o pool
 *   unificado WDDM (`Seg 0 + Seg 3`, limitado pela RAM física livre do Windows). No Linux com `UMA = 2 GB`,
 *   `hipMemGetInfo` reporta apenas o carveout UMA dedicado, portanto esta função soma a VRAM acima da reserva com a
 *   folga real do GTT limitada por `MemAvailable`, impedindo falsas recusas de memória sob demanda.
 */
inline uint64_t consultar_livre_pool_host_unificado() {
    size_t livre_hip = 0u;
    size_t total_hip = 0u;
    const hipError_t err = hipMemGetInfo(&livre_hip, &total_hip);
    if (err != hipSuccess) {
        throw std::runtime_error(
            std::string("pool_host_unificado: hipMemGetInfo failed: ") + hipGetErrorString(err));
    }

#if defined(_WIN32)
    uint64_t livre_unificado = static_cast<uint64_t>(livre_hip);
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st) && st.ullAvailPhys > 0ull) {
        // Nunca reporta mais do que a RAM física + carveout efetivamente disponíveis sem paginação em disco.
        const uint64_t teto_fisico = st.ullAvailPhys + (2ull << 30);
        if (livre_unificado > teto_fisico) {
            livre_unificado = teto_fisico;
        }
    }
    return livre_unificado;
#elif defined(__linux__)
    int hip_dev = 0;
    if (hipGetDevice(&hip_dev) != hipSuccess) {
        (void)hipGetLastError();
        hip_dev = 0;
    }
    const size_t reserva = detalhe_pool_host_unificado::reserva_segura_vram_linux_bytes(total_hip);
    const uint64_t folga_vram = (livre_hip > reserva) ? static_cast<uint64_t>(livre_hip - reserva) : 0ull;
    const auto folga_gtt_opt = detalhe_pool_host_unificado::consultar_folga_gtt_sysfs_linux_bytes(hip_dev);
    const uint64_t mem_avail = detalhe_pool_host_unificado::ler_mem_available_linux_bytes();
    const uint64_t mem_util = (mem_avail > (1ull << 30)) ? (mem_avail - (1ull << 30)) : 0ull;
    uint64_t folga_host = 0ull;
    if (folga_gtt_opt.has_value()) {
        folga_host = (mem_avail > 0ull) ? std::min<uint64_t>(*folga_gtt_opt, mem_util) : *folga_gtt_opt;
    } else if (mem_avail > 0ull) {
        folga_host = mem_util;
    }
    return folga_vram + folga_host;
#else
    return static_cast<uint64_t>(livre_hip);
#endif
}

/**
 * Aloca um bloco de memória acessível à GPU no Pool Host Unificado (`UMA = 2 GB` + `90%` WDDM/GTT).
 *
 * @param bytes quantidade de bytes a alocar (`> 0`)
 * @param contexto rótulo descritivo incluído na exceção em caso de falha
 * @return BlocoPoolHostUnificado bloco alocado com `ptr_gpu` alinhado e `dono` rastreado explicitamente
 * @throws std::invalid_argument se `bytes == 0`
 * @throws std::runtime_error se a alocação falhar no runtime HIP (sem fallback silencioso)
 * @llmdoc Usa `(hipMalloc)` entre parênteses para chamar diretamente o símbolo do runtime HIP sem reentrar na macro de
 *   `memoria_transbordo_linux.h`, rastreando `DonoPoolHostUnificado::HostNonCoherent` quando o transbordo GTT ocorre
 *   no Linux para liberar deterministicamente com `hipHostFree`.
 */
inline BlocoPoolHostUnificado alocar_pool_host_unificado(
    size_t bytes,
    const char* contexto = "pool_host_unificado"
) {
    if (bytes == 0u) {
        throw std::invalid_argument(
            std::string(contexto ? contexto : "pool_host_unificado") + ": zero-byte unified pool allocation");
    }

    BlocoPoolHostUnificado out{};
    out.bytes = bytes;

#if defined(__linux__)
    constexpr size_t BLOCO_GRANDE = size_t(1) << 20;
    size_t livre = 0u;
    size_t total = 0u;
    bool apertado = false;
    if (hipMemGetInfo(&livre, &total) == hipSuccess && total > 0u) {
        const size_t reserva = detalhe_pool_host_unificado::reserva_segura_vram_linux_bytes(total);
        const bool carveout_pequeno = (total <= (size_t(2) << 30));
        if (carveout_pequeno || bytes >= BLOCO_GRANDE) {
            apertado = (livre < bytes) || ((livre - bytes) < reserva);
        }
    } else {
        (void)hipGetLastError();
    }

    if (!apertado) {
        void* dev_ptr = nullptr;
        const hipError_t e_dev = (hipMalloc)(&dev_ptr, bytes);
        if (e_dev == hipSuccess) {
            out.ptr_gpu = dev_ptr;
            out.ptr_base = dev_ptr;
            out.dono = DonoPoolHostUnificado::Device;
            return out;
        }
        if (e_dev != hipErrorOutOfMemory) {
            throw std::runtime_error(
                std::string(contexto ? contexto : "pool_host_unificado") +
                ": hipMalloc failed: " + hipGetErrorString(e_dev));
        }
        (void)hipGetLastError();
    }

    void* host_ptr = nullptr;
    const hipError_t e_host = hipHostMalloc(&host_ptr, bytes, hipHostMallocNonCoherent);
    if (e_host != hipSuccess || host_ptr == nullptr) {
        throw std::runtime_error(
            std::string(contexto ? contexto : "pool_host_unificado") +
            ": hipHostMalloc(hipHostMallocNonCoherent, " + std::to_string(bytes) +
            " B) failed: " + hipGetErrorString(e_host));
    }
    void* gpu_ptr = nullptr;
    const hipError_t e_map = hipHostGetDevicePointer(&gpu_ptr, host_ptr, 0u);
    if (e_map != hipSuccess || gpu_ptr == nullptr) {
        (void)hipHostFree(host_ptr);
        throw std::runtime_error(
            std::string(contexto ? contexto : "pool_host_unificado") +
            ": hipHostGetDevicePointer failed: " + hipGetErrorString(e_map));
    }
    out.ptr_gpu = gpu_ptr;
    out.ptr_base = host_ptr;
    out.dono = DonoPoolHostUnificado::HostNonCoherent;
    return out;
#else
    void* dev_ptr = nullptr;
    const hipError_t err = (hipMalloc)(&dev_ptr, bytes);
    if (err != hipSuccess || dev_ptr == nullptr) {
        throw std::runtime_error(
            std::string(contexto ? contexto : "pool_host_unificado") +
            ": unified WDDM hipMalloc(" + std::to_string(bytes) + " B) failed: " + hipGetErrorString(err));
    }
    out.ptr_gpu = dev_ptr;
    out.ptr_base = dev_ptr;
    out.dono = DonoPoolHostUnificado::Device;
    return out;
#endif
}

/**
 * Aloca uma fatia quente (`<= 48 MiB` nominais, `<= 50 MiB` brutos com alinhamento de `2 MiB`, estritamente dentro do
 * corte bruto de `64 MiB` do `localHeap` PAL) destinada prioritariamente ao `Segment 0` (`GPU Dedicated` carveout) no
 * Windows ROCm 10.3 WDDM, com transbordo transparente para o `Segment 3` / GTT caso o saldo dedicado se esgote.
 *
 * @param bytes quantidade de bytes brutos da fatia quente (`1 .. 64 MiB`; `<= 64 MiB` entra no `localHeap` `Segment 0`)
 * @param contexto rótulo descritivo incluído na exceção em caso de falha
 * @return BlocoPoolHostUnificado bloco alocado com `dono` rastreado para `liberar_pool_host_unificado`
 * @throws std::invalid_argument se `bytes == 0` ou `bytes > 64 MiB`
 * @throws std::runtime_error se a alocação falhar no runtime HIP
 * @llmdoc Garante por contrato fail-loud que nenhum chamador passe acidentalmente um bloco `> 64 MiB` brutos (que seria
 *   desviado silenciosamente para o `Segment 3` pelo seletor `Device::chooseHeap` do driver PAL Windows ROCm 10.3).
 */
inline BlocoPoolHostUnificado alocar_preferindo_segmento0_pool_host_unificado(
    size_t bytes,
    const char* contexto = "pool_host_unificado_seg0"
) {
    constexpr size_t LIMIAR_LOCALHEAP_SEG0_PAL = size_t(64) << 20;
    if (bytes == 0u || bytes > LIMIAR_LOCALHEAP_SEG0_PAL) {
        throw std::invalid_argument(
            std::string(contexto ? contexto : "pool_host_unificado_seg0") +
            ": Segment 0 slice size (" + std::to_string(bytes) +
            " B) must be in 1..67108864 B (<= 64 MiB PAL localHeap Segment 0 threshold)");
    }
    return alocar_pool_host_unificado(bytes, contexto);
}

/**
 * Libera deterministicamente um `BlocoPoolHostUnificado` de acordo com seu `DonoPoolHostUnificado`.
 *
 * @param bloco descritor a liberar (é zerado ao final; chamadas repetidas são seguras)
 * @return void
 * @llmdoc Seguro para uso em destrutores RAII (`noexcept`).
 */
inline void liberar_pool_host_unificado(BlocoPoolHostUnificado& bloco) noexcept {
    if (bloco.ptr_base != nullptr) {
        if (bloco.dono == DonoPoolHostUnificado::HostNonCoherent) {
            (void)hipHostFree(bloco.ptr_base);
        } else if (bloco.dono == DonoPoolHostUnificado::Device) {
            (void)(hipFree)(bloco.ptr_base);
        }
    }
    bloco.ptr_gpu = nullptr;
    bloco.ptr_base = nullptr;
    bloco.bytes = 0u;
    bloco.dono = DonoPoolHostUnificado::Nenhum;
}

/**
 * Guardião RAII para registro HIP `CoarseGrained` efêmero sobre um BO `xrt::bo` (`host_only`) de pesos `B` da NPU.
 *
 * @llmdoc Registra a memória host do BO XRT com `hipHostRegisterMapped | hipExtHostRegisterCoarseGrained`
 *   (`~211,5 GB/s` de escrita GPU, `2,85×` mais rápido que `hipHostRegisterMapped` fino) apenas enquanto o kernel de
 *   pré-formatação `preparar_B_*_E3` grava os pesos. Assim que o stream sincroniza, `desregistrar()` devolve 100%
 *   das tabelas de página `Seg 0`, do orçamento `DXCore` e do limite de `56 GiB` de `ExistingSysMem` ao sistema,
 *   mantendo apenas o `xrt::bo` vivo para DMA direto da NPU XDNA 2.
 */
class RegistroEfemeroCoarseNPU {
public:
    RegistroEfemeroCoarseNPU() = default;
    RegistroEfemeroCoarseNPU(const RegistroEfemeroCoarseNPU&) = delete;
    RegistroEfemeroCoarseNPU& operator=(const RegistroEfemeroCoarseNPU&) = delete;

    /**
     * Move a posse de um registro efêmero ativo.
     *
     * @param outro instância de origem
     */
    RegistroEfemeroCoarseNPU(RegistroEfemeroCoarseNPU&& outro) noexcept
        : host_ptr_(outro.host_ptr_),
          gpu_ptr_(outro.gpu_ptr_),
          capacidade_(outro.capacidade_),
          registrado_(outro.registrado_) {
        outro.host_ptr_ = nullptr;
        outro.gpu_ptr_ = nullptr;
        outro.capacidade_ = 0u;
        outro.registrado_ = false;
    }

    /**
     * Move a posse de um registro efêmero ativo por atribuição.
     *
     * @param outro instância de origem
     * @return RegistroEfemeroCoarseNPU& referência para `*this`
     */
    RegistroEfemeroCoarseNPU& operator=(RegistroEfemeroCoarseNPU&& outro) noexcept {
        if (this != &outro) {
            limpar_noexcept_();
            host_ptr_ = outro.host_ptr_;
            gpu_ptr_ = outro.gpu_ptr_;
            capacidade_ = outro.capacidade_;
            registrado_ = outro.registrado_;
            outro.host_ptr_ = nullptr;
            outro.gpu_ptr_ = nullptr;
            outro.capacidade_ = 0u;
            outro.registrado_ = false;
        }
        return *this;
    }

    /**
     * Em caso de exceção antes de `desregistrar()`, aguarda quiescência da GPU e desregistra sem vazar páginas fixadas.
     */
    ~RegistroEfemeroCoarseNPU() noexcept {
        limpar_noexcept_();
    }

    /**
     * Registra `host_ptr` (`capacidade_bytes` múltiplos de `4 KiB` / `64 KiB`) em modo `CoarseGrained` mapeado na GPU.
     *
     * @param host_ptr ponteiro retornado por `bo.map<void*>()`
     * @param capacidade_bytes tamanho total mapeado do BO em bytes
     * @param contexto rótulo descritivo para mensagens de erro
     * @return void* ponteiro device alinhado a `16 B` pronto para escrita pelo kernel de formatação
     * @throws std::invalid_argument se `host_ptr == nullptr`, `capacidade_bytes == 0` ou já registrado
     * @throws std::runtime_error se `hipHostRegister` ou `hipHostGetDevicePointer` falharem ou vierem desalinhados
     */
    void* registrar(
        void* host_ptr,
        size_t capacidade_bytes,
        const char* contexto = "RegistroEfemeroCoarseNPU"
    ) {
        if (registrado_ || host_ptr == nullptr || capacidade_bytes == 0u) {
            throw std::invalid_argument(
                std::string(contexto ? contexto : "RegistroEfemeroCoarseNPU") + ": invalid ephemeral BO registration");
        }
        const unsigned int flags = hipHostRegisterMapped | hipExtHostRegisterCoarseGrained;
        const hipError_t e1 = hipHostRegister(host_ptr, capacidade_bytes, flags);
        if (e1 != hipSuccess) {
            throw std::runtime_error(
                std::string(contexto ? contexto : "RegistroEfemeroCoarseNPU") +
                ": hipHostRegister(CoarseGrained) failed: " + hipGetErrorString(e1));
        }
        void* dev = nullptr;
        const hipError_t e2 = hipHostGetDevicePointer(&dev, host_ptr, 0u);
        if (e2 != hipSuccess || dev == nullptr || (reinterpret_cast<uintptr_t>(dev) & 15u) != 0u) {
            (void)hipHostUnregister(host_ptr);
            throw std::runtime_error(
                std::string(contexto ? contexto : "RegistroEfemeroCoarseNPU") +
                ": hipHostGetDevicePointer failed or misaligned (< 16 B)");
        }
        host_ptr_ = host_ptr;
        gpu_ptr_ = dev;
        capacidade_ = capacidade_bytes;
        registrado_ = true;
        return gpu_ptr_;
    }

    /**
     * Desregistra `host_ptr_` do runtime HIP após o chamador já ter comprovado `hipStreamSynchronize` / `hipDeviceSynchronize`.
     *
     * @param contexto rótulo descritivo para erro fail-loud
     * @return void
     * @throws std::runtime_error se `hipHostUnregister` falhar
     * @llmdoc Deve ser chamado somente após a conclusão na GPU dos kernels que escreveram em `ptr_gpu()`.
     */
    void desregistrar(const char* contexto = "RegistroEfemeroCoarseNPU") {
        if (!registrado_) return;
        void* h = host_ptr_;
        host_ptr_ = nullptr;
        gpu_ptr_ = nullptr;
        capacidade_ = 0u;
        registrado_ = false;
        const hipError_t err = hipHostUnregister(h);
        if (err != hipSuccess) {
            throw std::runtime_error(
                std::string(contexto ? contexto : "RegistroEfemeroCoarseNPU") +
                ": hipHostUnregister failed: " + hipGetErrorString(err));
        }
    }

    /**
     * Desregistra `host_ptr_` do HIP (após sync prévio do stream) e sincroniza os caches para DMA da NPU XDNA 2.
     *
     * @tparam TipoBO tipo `xrt::bo` com método `.sync(direction, size, offset)`
     * @tparam TipoDir enum `xclBOSyncDirection` (`XCL_BO_SYNC_BO_TO_DEVICE`)
     * @param bo objeto `xrt::bo` dono da memória host
     * @param direcao_to_device constante `XCL_BO_SYNC_BO_TO_DEVICE`
     * @param bytes_sync quantidade de bytes a sincronizar (`0` = usa a capacidade registrada)
     * @param contexto rótulo descritivo para erro fail-loud
     * @return void
     */
    template <class TipoBO, class TipoDir>
    void desregistrar_e_sincronizar_npu(
        TipoBO& bo,
        TipoDir direcao_to_device,
        size_t bytes_sync = 0u,
        const char* contexto = "RegistroEfemeroCoarseNPU"
    ) {
        const size_t n_bytes = (bytes_sync > 0u) ? bytes_sync : capacidade_;
        desregistrar(contexto);
        if (n_bytes > 0u) {
            bo.sync(direcao_to_device, n_bytes, 0u);
        }
    }

    /** @return void* ponteiro device ativo durante a janela de pré-formatação. */
    void* ptr_gpu() const noexcept { return gpu_ptr_; }
    /** @return void* ponteiro host registrado. */
    void* ptr_host() const noexcept { return host_ptr_; }
    /** @return size_t capacidade registrada em bytes. */
    size_t capacidade() const noexcept { return capacidade_; }
    /** @return bool verdadeiro enquanto o registro HIP estiver ativo. */
    bool ativo() const noexcept { return registrado_; }

private:
    void limpar_noexcept_() noexcept {
        if (registrado_ && host_ptr_ != nullptr) {
            (void)hipDeviceSynchronize();
            (void)hipHostUnregister(host_ptr_);
        }
        host_ptr_ = nullptr;
        gpu_ptr_ = nullptr;
        capacidade_ = 0u;
        registrado_ = false;
    }

    void* host_ptr_ = nullptr;
    void* gpu_ptr_ = nullptr;
    size_t capacidade_ = 0u;
    bool registrado_ = false;
};

/**
 * Registro persistente `CoarseGrained` para buffers `xrt::bo` (`host_only`) lidos diretamente tanto pela GPU (com cache
 * L2/MALL habilitado a `~211,5 GB/s`) quanto pela NPU XDNA 2 sem duplicação de cópias.
 *
 * @llmdoc Ao contrário de `BufferCompartilhado` (que usa `hipHostRegisterMapped` fine-grained sem cache para anéis de
 *   sinalização frequente `A`/`C`), este registro habilita `hipExtHostRegisterCoarseGrained` para pesos imutáveis
 *   compartilhados entre GPU e NPU. Exige fechamento explícito após quiescência de ambos os dispositivos.
 */
struct RegistroCoarsePersistenteGPUNPU {
    void* host = nullptr;
    void* gpu = nullptr;
    size_t capacidade = 0u;
    bool registrado = false;

    RegistroCoarsePersistenteGPUNPU() = default;
    RegistroCoarsePersistenteGPUNPU(const RegistroCoarsePersistenteGPUNPU&) = delete;
    RegistroCoarsePersistenteGPUNPU& operator=(const RegistroCoarsePersistenteGPUNPU&) = delete;

    /**
     * Registra um ponteiro `bo.map<void*>()` com `hipHostRegisterMapped | hipExtHostRegisterCoarseGrained`.
     *
     * @param ptr_host ponteiro mapeado do `xrt::bo`
     * @param bytes capacidade total alinhada em bytes
     * @param contexto rótulo para diagnóstico fail-loud
     * @return void
     * @throws std::invalid_argument argumentos nulos ou registro duplicado
     * @throws std::runtime_error falha em `hipHostRegister` ou desalinhamento `< 16 B`
     */
    void registrar(void* ptr_host, size_t bytes, const char* contexto = "RegistroCoarsePersistenteGPUNPU") {
        if (registrado || ptr_host == nullptr || bytes == 0u) {
            throw std::invalid_argument(
                std::string(contexto ? contexto : "RegistroCoarsePersistenteGPUNPU") + ": invalid persistent BO registration");
        }
        const hipError_t e1 = hipHostRegister(
            ptr_host, bytes, hipHostRegisterMapped | hipExtHostRegisterCoarseGrained);
        if (e1 != hipSuccess) {
            throw std::runtime_error(
                std::string(contexto ? contexto : "RegistroCoarsePersistenteGPUNPU") +
                ": hipHostRegister(CoarseGrained) failed: " + hipGetErrorString(e1));
        }
        void* dev = nullptr;
        const hipError_t e2 = hipHostGetDevicePointer(&dev, ptr_host, 0u);
        if (e2 != hipSuccess || dev == nullptr || (reinterpret_cast<uintptr_t>(dev) & 15u) != 0u) {
            (void)hipHostUnregister(ptr_host);
            throw std::runtime_error(
                std::string(contexto ? contexto : "RegistroCoarsePersistenteGPUNPU") +
                ": hipHostGetDevicePointer failed or misaligned (< 16 B)");
        }
        host = ptr_host;
        gpu = dev;
        capacidade = bytes;
        registrado = true;
    }

    /**
     * Desregistra do runtime HIP após quiescência confirmada da GPU e da NPU.
     *
     * @return void
     * @throws std::runtime_error se `hipHostUnregister` falhar
     */
    void fechar() {
        if (registrado && host != nullptr) {
            const hipError_t err = hipHostUnregister(host);
            if (err != hipSuccess) {
                throw std::runtime_error(
                    std::string("RegistroCoarsePersistenteGPUNPU: hipHostUnregister failed: ") +
                    hipGetErrorString(err));
            }
        }
        registrado = false;
        gpu = nullptr;
        host = nullptr;
        capacidade = 0u;
    }

    /**
     * Abandona o desregistro intencionalmente quando o contexto de hardware entrou em estado fatal irrecuperável.
     *
     * @return void
     */
    void reter_sem_desregistrar() noexcept {
        registrado = false;
        gpu = nullptr;
        host = nullptr;
        capacidade = 0u;
    }
};

/**
 * Aloca um bloco no Pool Host Unificado garantindo endereço device inicial alinhado a `alinhamento_bytes` (ex.: `2 MiB`).
 *
 * @param bytes capacidade mínima útil exigida a partir do endereço alinhado (`> 0`)
 * @param alinhamento_bytes potência de 2 do alinhamento da base (`>= 256`, ex.: `2 MiB`)
 * @param ptr_alinhado_out recebe o ponteiro device alinhado a `alinhamento_bytes`
 * @param capacidade_util_out recebe a capacidade efetiva em bytes (múltipla de `256 B`, `>= bytes`) a partir de `ptr_alinhado_out`
 * @param forcar_folga_inout se falso, tenta primeiro alocação exata de `bytes` (`0 B` de folga quando o runtime já entrega
 *   base alinhada a `alinhamento_bytes`); se vier desalinhada, ativa `forcar_folga_inout = true` e realoca com `+ alinhamento_bytes`
 * @param contexto rótulo descritivo incluído na exceção em caso de falha
 * @return BlocoPoolHostUnificado bloco bruto dono de `ptr_base` para liberação determinística por `liberar_pool_host_unificado`
 * @throws std::invalid_argument se `bytes == 0`, `alinhamento_bytes < 256` ou `alinhamento_bytes` não for potência de 2
 * @throws std::runtime_error se a alocação no Pool Host Unificado falhar ou ocorrer overflow de tamanho
 * @llmdoc Preserva `ptr_base` original intacto dentro do `BlocoPoolHostUnificado` retornado para `(hipFree)` / `hipHostFree`,
 *   aproveitando qualquer folga residual ao final do bloco quando `+ alinhamento_bytes` é necessário.
 */
inline BlocoPoolHostUnificado alocar_alinhado_pool_host_unificado(
    size_t bytes,
    size_t alinhamento_bytes,
    uint8_t*& ptr_alinhado_out,
    size_t& capacidade_util_out,
    bool& forcar_folga_inout,
    const char* contexto = "pool_host_unificado"
) {
    if (bytes == 0u || alinhamento_bytes < 256u || (alinhamento_bytes & (alinhamento_bytes - 1u)) != 0u) {
        throw std::invalid_argument(
            std::string(contexto ? contexto : "pool_host_unificado") +
            ": invalid size or non-power-of-two base alignment");
    }
    const size_t mascara = alinhamento_bytes - 1u;
    if (!forcar_folga_inout) {
        BlocoPoolHostUnificado direto = alocar_pool_host_unificado(bytes, contexto);
        if ((reinterpret_cast<uintptr_t>(direto.ptr_gpu) & mascara) == 0u) {
            ptr_alinhado_out = static_cast<uint8_t*>(direto.ptr_gpu);
            capacidade_util_out = bytes & ~size_t(255u);
            return direto;
        }
        liberar_pool_host_unificado(direto);
        forcar_folga_inout = true;
    }
    if (bytes > (static_cast<size_t>(-1) - alinhamento_bytes)) {
        throw std::runtime_error(
            std::string(contexto ? contexto : "pool_host_unificado") + ": size overflow in aligned unified allocation");
    }
    BlocoPoolHostUnificado bruto = alocar_pool_host_unificado(bytes + alinhamento_bytes, contexto);
    const uintptr_t ini_bruto = reinterpret_cast<uintptr_t>(bruto.ptr_gpu);
    const uintptr_t fim_bruto = ini_bruto + bruto.bytes;
    const uintptr_t ini_al = (ini_bruto + mascara) & ~uintptr_t(mascara);
    ptr_alinhado_out = reinterpret_cast<uint8_t*>(ini_al);
    capacidade_util_out = static_cast<size_t>(fim_bruto - ini_al) & ~size_t(255u);
    return bruto;
}

/**
 * Sub-alocador RAII thread-safe de super-slabs contíguos (`512 MiB` por padrão, base alinhada a `2 MiB` e sub-alocações
 * alinhadas a `256 B` / `4 KiB`) sobre o Pool Host Unificado.
 *
 * @llmdoc Elimina milhares de chamadas individuais `(hipMalloc)` ao kernel WDDM `dxgmms2.sys` (`Seg 3`) e ao GTT do
 *   Linux, acelerando drasticamente a carga e o desligamento de modelos com muitos tensores (como os `> 1.400` tensores
 *   residentes do Mistral 5 Nano) e favorecendo coalescimento de PTEs `64 KiB / 2 MiB` na `UTCL2` da `gfx1151`.
 *   Tensores maiores que `tam_slab_padrao_` recebem um super-slab dedicado `max(512 MiB, bytes)` alinhado a `2 MiB`,
 *   enquanto a busca best-fit sobre os slabs abertos preenche sobras intermediárias sem fragmentação externa.
 */
class SuperSlabPoolHostUnificado {
public:
    /** Tamanho padrão de cada super-slab (`512 MiB`). */
    static constexpr size_t TAMANHO_SLAB_PADRAO = size_t(512) << 20;
    /** Alinhamento padrão do endereço base device de cada super-slab (`2 MiB`). */
    static constexpr size_t ALINHAMENTO_BASE_PADRAO = size_t(2) << 20;
    /** Alinhamento mínimo padrão das sub-alocações internas (`256 B`). */
    static constexpr size_t ALINHAMENTO_SUB_PADRAO = 256u;

    /**
     * Constrói um sub-alocador de super-slabs vazio (nenhuma chamada HIP é feita até a primeira alocação).
     *
     * @param tam_slab_padrao tamanho mínimo útil de cada super-slab (múltiplo de `alinhamento_base`, padrão `512 MiB`)
     * @param alinhamento_base potência de 2 do alinhamento da base de cada super-slab (`>= 256`, padrão `2 MiB`)
     * @throws std::invalid_argument se `alinhamento_base` não for potência de 2 `>= 256` ou `tam_slab_padrao == 0`
     */
    explicit SuperSlabPoolHostUnificado(
        size_t tam_slab_padrao = TAMANHO_SLAB_PADRAO,
        size_t alinhamento_base = ALINHAMENTO_BASE_PADRAO
    )
        : tam_slab_padrao_(((tam_slab_padrao + alinhamento_base - 1u) / alinhamento_base) * alinhamento_base),
          alinhamento_base_(alinhamento_base) {
        if (tam_slab_padrao == 0u || alinhamento_base < 256u || (alinhamento_base & (alinhamento_base - 1u)) != 0u) {
            throw std::invalid_argument("SuperSlabPoolHostUnificado: invalid slab size or base alignment");
        }
    }

    SuperSlabPoolHostUnificado(const SuperSlabPoolHostUnificado&) = delete;
    SuperSlabPoolHostUnificado& operator=(const SuperSlabPoolHostUnificado&) = delete;

    /**
     * Move a posse de todos os super-slabs e blocos adotados de outra instância.
     *
     * @param outro instância de origem (fica vazia após a transferência)
     */
    SuperSlabPoolHostUnificado(SuperSlabPoolHostUnificado&& outro) noexcept {
        mover_de_(std::move(outro));
    }

    /**
     * Move a posse de todos os super-slabs e blocos adotados por atribuição, liberando antes os blocos atuais.
     *
     * @param outro instância de origem (fica vazia após a transferência)
     * @return SuperSlabPoolHostUnificado& referência para `*this`
     */
    SuperSlabPoolHostUnificado& operator=(SuperSlabPoolHostUnificado&& outro) noexcept {
        if (this != &outro) {
            liberar();
            mover_de_(std::move(outro));
        }
        return *this;
    }

    /**
     * Libera todos os super-slabs e blocos adotados no Pool Host Unificado em ordem inversa (`noexcept`).
     */
    ~SuperSlabPoolHostUnificado() noexcept {
        liberar();
    }

    /**
     * Sub-aloca `bytes` dentro de um super-slab alinhado a `2 MiB` (abrindo um novo super-slab de `max(512 MiB, bytes)`
     * quando nenhum slab existente comportar a requisição).
     *
     * @param bytes quantidade mínima de bytes a sub-alocar (`> 0`)
     * @param contexto rótulo diagnóstico para mensagens de erro fail-loud
     * @param alinhamento_sub potência de 2 para alinhamento do sub-offset (`256 <= alinhamento_sub <= alinhamento_base_`)
     * @return void* ponteiro device alinhado a `alinhamento_sub`
     * @throws std::invalid_argument se `bytes == 0` ou `alinhamento_sub` for inválido
     * @throws std::runtime_error se a alocação de um novo super-slab falhar no runtime HIP
     * @llmdoc Thread-safe (`std::mutex` interno) e com seleção best-fit entre os slabs abertos para aproveitar sobras
     *   deixadas antes de tensores gigantes (`> 512 MiB`).
     */
    void* alocar(
        size_t bytes,
        const char* contexto = "SuperSlabPoolHostUnificado",
        size_t alinhamento_sub = ALINHAMENTO_SUB_PADRAO
    ) {
        if (bytes == 0u || alinhamento_sub < ALINHAMENTO_SUB_PADRAO ||
            alinhamento_sub > alinhamento_base_ || (alinhamento_sub & (alinhamento_sub - 1u)) != 0u) {
            throw std::invalid_argument(
                std::string(contexto ? contexto : "SuperSlabPoolHostUnificado") +
                ": invalid sub-allocation size or alignment");
        }
        const size_t masc_sub = alinhamento_sub - 1u;
        if (bytes > (static_cast<size_t>(-1) - masc_sub)) {
            throw std::runtime_error(
                std::string(contexto ? contexto : "SuperSlabPoolHostUnificado") + ": sub-allocation size overflow");
        }
        const size_t bytes_al = (bytes + masc_sub) & ~masc_sub;

        std::lock_guard<std::mutex> lk(mutex_);
        size_t melhor_idx = slabs_.size();
        size_t melhor_sobra = static_cast<size_t>(-1);
        size_t melhor_off = 0u;
        for (size_t i = 0u; i < slabs_.size(); ++i) {
            const Slab& s = slabs_[i];
            const size_t off = (s.usado + masc_sub) & ~masc_sub;
            if (off <= s.capacidade && (s.capacidade - off) >= bytes_al) {
                const size_t sobra = (s.capacidade - off) - bytes_al;
                if (sobra < melhor_sobra) {
                    melhor_sobra = sobra;
                    melhor_idx = i;
                    melhor_off = off;
                    if (sobra == 0u) break;
                }
            }
        }

        if (melhor_idx < slabs_.size()) {
            Slab& s = slabs_[melhor_idx];
            void* ptr = s.base_alinhada + melhor_off;
            s.usado = melhor_off + bytes_al;
            bytes_subalocados_ += uint64_t(bytes_al);
            return ptr;
        }

        const size_t masc_base = alinhamento_base_ - 1u;
        if (bytes_al > (static_cast<size_t>(-1) - masc_base)) {
            throw std::runtime_error(
                std::string(contexto ? contexto : "SuperSlabPoolHostUnificado") + ": slab size overflow");
        }
        const size_t bytes_slab = std::max<size_t>(tam_slab_padrao_, (bytes_al + masc_base) & ~masc_base);
        slabs_.reserve(slabs_.size() + 1u);
        blocos_.reserve(blocos_.size() + 1u);

        uint8_t* base_al = nullptr;
        size_t cap_util = 0u;
        BlocoPoolHostUnificado novo_bloco = alocar_alinhado_pool_host_unificado(
            bytes_slab, alinhamento_base_, base_al, cap_util, forcar_folga_alinhamento_, contexto);
        bytes_reservados_ += uint64_t(novo_bloco.bytes);
        bytes_subalocados_ += uint64_t(bytes_al);
        blocos_.push_back(novo_bloco);
        slabs_.push_back(Slab{base_al, cap_util, bytes_al});
        return base_al;
    }

    /**
     * Tenta sub-alocar `bytes` respeitando um orçamento útil acumulado máximo (`orcamento_util_max`) e garantindo que
     * cada novo slab aberto peça no máximo `FATIA_MAX_SEGMENTO0_WDDM` bytes brutos (`<= 48 MiB`) ao runtime HIP.
     *
     * @param bytes quantidade mínima de bytes a sub-alocar (`> 0`)
     * @param orcamento_util_max teto máximo da soma de capacidades úteis dos slabs desta instância
     * @param contexto rótulo diagnóstico para mensagens de erro fail-loud
     * @param alinhamento_sub potência de 2 para alinhamento do sub-offset (`256 <= alinhamento_sub <= alinhamento_base_`)
     * @return void* ponteiro device alinhado a `alinhamento_sub`, ou `nullptr` quando o orçamento `Segment 0` não comportar
     * @throws std::invalid_argument se `bytes == 0` ou `alinhamento_sub` for inválido
     * @throws std::runtime_error se uma alocação HIP dentro do orçamento falhar no runtime
     * @llmdoc Thread-safe; preenche primeiro sobras best-fit nos slabs já abertos e dimensiona o último slab pelo saldo
     *   restante arredondado a `alinhamento_base_` sem ultrapassar `FATIA_MAX_SEGMENTO0_WDDM` brutos.
     */
    void* tentar_alocar_ate_orcamento(
        size_t bytes,
        uint64_t orcamento_util_max,
        const char* contexto = "SuperSlabPoolHostUnificado::seg0",
        size_t alinhamento_sub = ALINHAMENTO_SUB_PADRAO
    ) {
        if (bytes == 0u || alinhamento_sub < ALINHAMENTO_SUB_PADRAO ||
            alinhamento_sub > alinhamento_base_ || (alinhamento_sub & (alinhamento_sub - 1u)) != 0u) {
            throw std::invalid_argument(
                std::string(contexto ? contexto : "SuperSlabPoolHostUnificado::seg0") +
                ": invalid sub-allocation size or alignment");
        }
        const size_t masc_sub = alinhamento_sub - 1u;
        if (bytes > (static_cast<size_t>(-1) - masc_sub)) {
            return nullptr;
        }
        const size_t bytes_al = (bytes + masc_sub) & ~masc_sub;
        const size_t teto_util_fatia = (FATIA_MAX_SEGMENTO0_WDDM > alinhamento_base_)
            ? (FATIA_MAX_SEGMENTO0_WDDM - alinhamento_base_)
            : tam_slab_padrao_;
        if (bytes_al > teto_util_fatia) {
            return nullptr;
        }

        std::lock_guard<std::mutex> lk(mutex_);
        size_t melhor_idx = slabs_.size();
        size_t melhor_sobra = static_cast<size_t>(-1);
        size_t melhor_off = 0u;
        uint64_t cap_acumulada = 0ull;
        for (size_t i = 0u; i < slabs_.size(); ++i) {
            const Slab& s = slabs_[i];
            cap_acumulada += uint64_t(s.capacidade);
            const size_t off = (s.usado + masc_sub) & ~masc_sub;
            if (off <= s.capacidade && (s.capacidade - off) >= bytes_al) {
                const size_t sobra = (s.capacidade - off) - bytes_al;
                if (sobra < melhor_sobra) {
                    melhor_sobra = sobra;
                    melhor_idx = i;
                    melhor_off = off;
                }
            }
        }

        if (melhor_idx < slabs_.size()) {
            Slab& s = slabs_[melhor_idx];
            void* ptr = s.base_alinhada + melhor_off;
            s.usado = melhor_off + bytes_al;
            bytes_subalocados_ += uint64_t(bytes_al);
            return ptr;
        }

        if (cap_acumulada >= orcamento_util_max) {
            return nullptr;
        }
        const uint64_t saldo = orcamento_util_max - cap_acumulada;
        if (saldo < uint64_t(bytes_al)) {
            return nullptr;
        }
        const size_t masc_base = alinhamento_base_ - 1u;
        const uint64_t saldo_al = (saldo + uint64_t(masc_base)) & ~uint64_t(masc_base);
        const size_t padrao_seg0 = std::min<size_t>(tam_slab_padrao_, teto_util_fatia);
        const size_t alvo_slab = (saldo_al < uint64_t(padrao_seg0)) ? static_cast<size_t>(saldo_al) : padrao_seg0;
        const size_t min_slab = (bytes_al + masc_base) & ~masc_base;
        const size_t bytes_slab = std::max<size_t>(alvo_slab, min_slab);
        if (bytes_slab > teto_util_fatia) {
            return nullptr;
        }

        slabs_.reserve(slabs_.size() + 1u);
        blocos_.reserve(blocos_.size() + 1u);
        uint8_t* base_al = nullptr;
        size_t cap_util = 0u;
        BlocoPoolHostUnificado novo_bloco = alocar_alinhado_pool_host_unificado(
            bytes_slab, alinhamento_base_, base_al, cap_util, forcar_folga_alinhamento_, contexto);
        bytes_reservados_ += uint64_t(novo_bloco.bytes);
        bytes_subalocados_ += uint64_t(bytes_al);
        blocos_.push_back(novo_bloco);
        slabs_.push_back(Slab{base_al, cap_util, bytes_al});
        return base_al;
    }

    /**
     * Adota a posse RAII de um `BlocoPoolHostUnificado` já alocado externamente, liberando-o junto com os super-slabs.
     *
     * @param bloco descritor ativo do Pool Host Unificado (ignorado se `!bloco.ativo()`)
     * @return void
     * @llmdoc Thread-safe; contabiliza o bloco adotado em `size()` e `bytes_reservados()`.
     */
    void adotar_bloco(BlocoPoolHostUnificado bloco) {
        if (!bloco.ativo()) return;
        std::lock_guard<std::mutex> lk(mutex_);
        blocos_.push_back(bloco);
        bytes_reservados_ += uint64_t(bloco.bytes);
    }

    /**
     * Libera deterministicamente todos os super-slabs e blocos adotados em ordem inversa.
     *
     * @return void
     * @llmdoc Idempotente e `noexcept` para uso em destrutores e rollback de exceções.
     */
    void liberar() noexcept {
        std::lock_guard<std::mutex> lk(mutex_);
        for (auto it = blocos_.rbegin(); it != blocos_.rend(); ++it) {
            liberar_pool_host_unificado(*it);
        }
        blocos_.clear();
        slabs_.clear();
        bytes_reservados_ = 0ull;
        bytes_subalocados_ = 0ull;
    }

    /**
     * Retorna a quantidade total de alocações raiz (`BlocoPoolHostUnificado`) mantidas no Pool Host Unificado.
     *
     * @return size_t número de super-slabs + blocos adotados ativos
     * @llmdoc Mantém compatibilidade direta com chamadas `.size()` em telemetria de carga do residente.
     */
    size_t size() const noexcept {
        std::lock_guard<std::mutex> lk(mutex_);
        return blocos_.size();
    }

    /** @return bool verdadeiro se nenhum bloco raiz estiver alocado. */
    bool empty() const noexcept {
        std::lock_guard<std::mutex> lk(mutex_);
        return blocos_.empty();
    }

    /** @return size_t quantidade de super-slabs ativos disponíveis para sub-alocação. */
    size_t quantidade_slabs() const noexcept {
        std::lock_guard<std::mutex> lk(mutex_);
        return slabs_.size();
    }

    /** @return uint64_t total de bytes brutos reservados no Pool Host Unificado pelos blocos raiz. */
    uint64_t bytes_reservados() const noexcept {
        std::lock_guard<std::mutex> lk(mutex_);
        return bytes_reservados_;
    }

    /** @return uint64_t soma dos bytes alinhados sub-alocados dentro dos super-slabs. */
    uint64_t bytes_subalocados() const noexcept {
        std::lock_guard<std::mutex> lk(mutex_);
        return bytes_subalocados_;
    }

private:
    struct Slab {
        uint8_t* base_alinhada = nullptr;
        size_t capacidade = 0u;
        size_t usado = 0u;
    };

    void mover_de_(SuperSlabPoolHostUnificado&& outro) noexcept {
        std::lock_guard<std::mutex> lk_outro(outro.mutex_);
        tam_slab_padrao_ = outro.tam_slab_padrao_;
        alinhamento_base_ = outro.alinhamento_base_;
        forcar_folga_alinhamento_ = outro.forcar_folga_alinhamento_;
        bytes_reservados_ = outro.bytes_reservados_;
        bytes_subalocados_ = outro.bytes_subalocados_;
        slabs_ = std::move(outro.slabs_);
        blocos_ = std::move(outro.blocos_);
        outro.slabs_.clear();
        outro.blocos_.clear();
        outro.bytes_reservados_ = 0ull;
        outro.bytes_subalocados_ = 0ull;
    }

    mutable std::mutex mutex_;
    size_t tam_slab_padrao_ = TAMANHO_SLAB_PADRAO;
    size_t alinhamento_base_ = ALINHAMENTO_BASE_PADRAO;
    bool forcar_folga_alinhamento_ = false;
    uint64_t bytes_reservados_ = 0ull;
    uint64_t bytes_subalocados_ = 0ull;
    std::vector<Slab> slabs_;
    std::vector<BlocoPoolHostUnificado> blocos_;
};

}  // namespace megakernel::host_win
