#pragma once
// hipMalloc com transbordo para a RAM, só no Linux. Entra por `-include` no build do motor (napkin/build.py).
//
// No Windows o driver transborda sozinho para a RAM quando a memória dedicada da GPU enche. No Linux o hipMalloc falha
// com hipErrorOutOfMemory mesmo com RAM livre. Em APU as duas são a mesma DRAM: medido no gfx1151, a GPU lê a RAM
// mapeada a 236 GB/s e a VRAM a 239 GB/s. O hipFree do ROCm aceita os dois ponteiros, então nada muda na liberação.
#if defined(__linux__)
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdio>

/**
 * Aloca na VRAM e, se não couber, em RAM fixada e mapeada na GPU.
 *
 * @param saida endereço acessível à GPU
 * @param bytes tamanho
 * @return hipError_t hipSuccess ou o erro da última tentativa
 * @llmdoc Blocos a partir de 1 MiB deixam 1 GiB livre na VRAM, para os kernels, as filas e a memória de trabalho do HIP:
 *   sem isso o lançamento falha com hipErrorInvalidDeviceFunction. A RAM
 *   não coerente equivale à memória de device: visibilidade entre kernels e nas sincronizações do HIP.
 */
inline hipError_t napkin_hip_malloc_transborda(void** saida, std::size_t bytes) {
    constexpr std::size_t GRANDE = std::size_t(1) << 20, RESERVA = std::size_t(1) << 30;
    std::size_t livre = 0, total = 0;
    const bool apertado = bytes >= GRANDE && hipMemGetInfo(&livre, &total) == hipSuccess && livre < bytes + RESERVA;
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
