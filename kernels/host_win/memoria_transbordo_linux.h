#pragma once
/**
 * Interceptador `hipMalloc` com transbordo automático para RAM mapeada GTT (`hipHostMallocNonCoherent`), só no Linux.
 *
 * Responsabilidades:
 * - preservar uma reserva segura de VRAM dedicada para filas AQL, kernargs e scratch do runtime ROCr antes de
 *   esgotar o carveout UMA da BIOS (`1 GiB` quando `total > 2 GiB`, ou reserva proporcional de `25%` aplicada também
 *   a alocações `< 1 MiB` quando `total <= 2 GiB`, ex.: `128 MiB` num carveout BIOS de `512 MiB`);
 * - redirecionar o excedente para `hipHostMallocNonCoherent` (compatível com `hipFree` tanto no motor quanto no
 *   residente `napkin-resident`).
 *
 * @package megakernel.host_win
 * @llmdoc Entra por `-include` no build Linux da biblioteca do motor e do residente (`napkin/build.py`). No Windows o
 *   driver WDDM transborda sozinho para o segmento compartilhado (`NonLocal`). Em APUs RDNA 3.5 a VRAM carveout e a
 *   RAM mapeada GTT residem na mesma DRAM física.
 */
#if defined(__linux__)
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdio>

/**
 * Aloca na VRAM e, se atingir a reserva de segurança ou falhar por falta de VRAM, aloca em RAM fixada mapeada na GPU.
 *
 * @param saida endereço acessível à GPU
 * @param bytes tamanho em bytes
 * @return hipError_t `hipSuccess` ou o erro da última tentativa
 * @llmdoc Quando `total > 2 GiB`, blocos a partir de `1 MiB` deixam `1 GiB` livre na VRAM; quando `total <= 2 GiB`
 *   (carveouts UMA de `512 MiB..2 GiB` em laptops Linux), aplica reserva proporcional de `25%` (`total / 4`) a todas
 *   as alocações (inclusive `< 1 MiB`) para impedir que milhares de pequenos buffers drenem a VRAM até `0 B` e
 *   quebrem filas/kernargs do ROCr com `hipErrorInvalidDeviceFunction` ou `hipErrorOutOfMemory`.
 */
inline hipError_t napkin_hip_malloc_transborda(void** saida, std::size_t bytes) {
    constexpr std::size_t GRANDE = std::size_t(1) << 20, RESERVA = std::size_t(1) << 30;
    std::size_t livre = 0, total = 0;
    const bool info_ok = (hipMemGetInfo(&livre, &total) == hipSuccess && total > 0);
    if (!info_ok) (void)hipGetLastError();
    bool apertado = false;
    if (info_ok) {
        const bool carveout_pequeno = (total <= 2 * RESERVA);
        const std::size_t reserva = carveout_pequeno ? (total / 4) : RESERVA;
        if (carveout_pequeno || bytes >= GRANDE) {
            apertado = (livre < bytes) || ((livre - bytes) < reserva);
        }
    }
    if (!apertado) {
        const hipError_t erro = hipMalloc(saida, bytes);
        if (erro != hipErrorOutOfMemory) return erro;
        (void)hipGetLastError();
    }
    const hipError_t erro = hipHostMalloc(saida, bytes, hipHostMallocNonCoherent);
    if (erro == hipSuccess && bytes >= GRANDE)
        std::fprintf(stderr, "[memory] %.1f MiB in mapped RAM (GPU memory full)\n", double(bytes) / 1048576.0);
    return erro;
}
template <class T> inline hipError_t napkin_hip_malloc_transborda(T** saida, std::size_t bytes) {
    return napkin_hip_malloc_transborda(reinterpret_cast<void**>(saida), bytes);
}
#define hipMalloc(...) napkin_hip_malloc_transborda(__VA_ARGS__)
#endif
