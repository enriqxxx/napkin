/**
 * Unidade de tradução HIP isolada da biblioteca compartilhada do motor Muse Glimmer 1.5 (`30B`, Meta) para
 * RDNA 3.5 multi-arch (`gfx1150`, `gfx1151`, `gfx1152`) + 100% NPU XDNA 2 + `DFlash2 T = 16`.
 *
 * Responsabilidades:
 * - compilar de forma 100% modular e autocontida todos os kernels device/host de `glimmer15/`, o executor
 *   `ExecutorGlimmer15HIP`, o carregador `carregador_pesos_glimmer15.h` e o servidor `servir_glimmer15.h` sem tocar em
 *   nenhum arquivo dos modelos Qwen ou Mistral 5;
 * - exportar o ponto de entrada ABI padrão `mk395_motor_executar(const InterfaceMotor*)` consumido por
 *   `residente_pesos.exe` / `napkin-resident` no Windows e no Linux.
 *
 * @package megakernel.host_win.glimmer15
 * @llmdoc Compilada com `--offload-arch=gfx1150 --offload-arch=gfx1151 --offload-arch=gfx1152` e `0 B/lane` de spill.
 */
#define MK395_MOTOR_DLL 1
#define MK395_MODELO_MUSE_GLIMMER_1_5 1

#include "servir_glimmer15.h"

#if defined(_WIN32)
#define MK395_G15_EXPORTAR __declspec(dllexport)
#else
#define MK395_G15_EXPORTAR __attribute__((visibility("default")))
#endif

/**
 * Ponto de entrada C exportado pela biblioteca compartilhada do motor (`libnapkin-engine.so` / `napkin-engine.dll`).
 *
 * @param residentes interface C-POD entregue pelo processo residente dos pesos
 * @return int `0` em sucesso, `CODIGO_ERRO_HOST_LIMPO` (`3`) em erro de protocolo/host com GPU íntegra, `2` em erro GPU/NPU
 */
extern "C" MK395_G15_EXPORTAR int mk395_motor_executar(const megakernel::host_win::InterfaceMotor* residentes) {
    if (!residentes || residentes->argc < 2 || !residentes->argv) {
        std::fprintf(stderr, "RESULTADO glimmer15 engine rejected interface: null or without arguments argc=%d\n",
                     residentes ? residentes->argc : -1);
        megakernel::host_win::fechar_CRT_da_troca();
        return 2;
    }
    std::string relato;
    if (!megakernel::host_win::descritores_da_troca(*residentes, relato)) {
        std::fprintf(stderr, "RESULTADO glimmer15 engine rejected descriptors: %s\n", relato.c_str());
        megakernel::host_win::fechar_CRT_da_troca();
        return 2;
    }
    bool npu_limpa = true;
    int rc = megakernel::host_win::glimmer15::executar_motor_glimmer15(
        residentes->argc, residentes->argv, *residentes, npu_limpa);
    const hipError_t pend = hipPeekAtLastError();
    const hipError_t sinc = hipDeviceSynchronize();
    if (pend != hipSuccess || sinc != hipSuccess || !npu_limpa) {
        rc = 2;
    } else if (rc != 0) {
        rc = megakernel::host_win::CODIGO_ERRO_HOST_LIMPO;
    }
    megakernel::host_win::fechar_CRT_da_troca();
    return rc;
}
