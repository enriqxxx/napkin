/**
 * Pipeline zero-drain na NPU XDNA 2 (`_lr_urtp`, `K = 3072` residente em MemTile + `N = 12288` com `0,00 ms` de troca
 * de PDI) para as projeções densas e `shared_experts` (`GDP w_in_proj`, `GDP wo`, `DSA wq`, `DSA wo`, `DENSA_PURA w1`,
 * `DENSA_PURA w2`, `MoE shared_w1` e `MoE shared_w2`) dos 44 blocos físicos do Mistral 5 Nano (`OCULTO = 3072`).
 *
 * Responsabilidades:
 * - carregar os 8 contratos universais `(M = 2048, K = 3072, N in {1024, 2048, 3072, 4096, 6144, 12288})`,
 *   `(M = 2048, K = 1536, N = 3072)` (`GDP wo`, rearm MemTile) e `(M = 2048, K = 1024, N = 3072)` (`DSA wo` e
 *   `MoE shared_w2` 2ª fatia exata `3072 + 1024 = 4096`, zero zero-pad, rearm MemTile) sobre um único `xrt::xclbin` e
 *   `xrt::hw_context` com pedido de `Turbo` na abertura (confirmação obrigatória no Windows);
 * - pré-formatar sem perda (`δ_W = 0`) na montagem da sessão os `224` BOs `B` dos pesos `INT8PorCanal` (`Normal` e
 *   `gi = 0` em `--fast`) e `MXFP4Bloco32` (`--fast`) em BOs XRT `host_only` (`BufferPesoSomenteNPUM5E3`, **sem
 *   `hipHostRegister` permanente**) usando registro efêmero `CoarseGrained` (`RegistroEfemeroCoarseNPU`, `~211,5 GB/s`)
 *   em lotes enxutos (`<= 256 MiB` simultâneos), retendo **`0 B`** de commit GPU `DXCore`, `0 B` de PTEs `Seg 0` e
 *   `0 B` de `ExistingSysMem` nos BOs `B`;
 * - quantizar `1` fatia (`K = 3072` ou `K = 1536`, inclusive compartilhando o mesmo `A_[0][slot_a]` entre duas faixas
 *   horizontais de canais `N`), `2` fatias heterogêneas exatas (`DSA wo`: `K = 3072 + 1024 = 4096`) ou `4` fatias
 *   (`DENSA_PURA w2`: `K = 4 × 3072 = 12288`) de ativações BF16 na GPU para o anel coerente `A[0..3][8]` acoplado a
 *   `C[0..3][8]` (`SLOTS_ANEL_M5_E3 = 8`) e publicar `seq_a_pronto` em escopo de sistema;
 * - executar em paralelo na CPU (`PonteSqReLUCPUAVX512M5E3`, 4 threads persistentes Zen 5 AVX-512 com fallback AVX2)
 *   a ponte `C(shared_w1) -> ReLU(16 * tanh(x / 16))^2 + RNE BF16 + bfp16ebs8 -> A[0..1](shared_w2)` (`0 ULP`, `0`
 *   lançamentos GPU entre `shared_w1` e `shared_w2`);
 * - drenar na thread persistente XRT uma janela deslizante contínua 2-profunda (`4` handles `xrt::run`) sem `bo.sync`
 *   no laço quente, executando `100%` de `GDP_MOE w_in_proj` (`12.288 + 6.144 = 18.432` canais), `GDP_PURO w_in_proj`
 *   (`6.144 + 2.048 = 8.192` ou `6.144 + 3.072 = 9.216` canais), `100%` de `GDP wo` (`3.072` canais), `100%` de
 *   `DSA wq` (`4.096` canais), `100%` de `DSA wo` (`3072 + 1024`), `100%` de `MoE shared_w1` (`4.096` canais) +
 *   `MoE shared_w2` (`3072 + 1024` via ponte AVX-512), `50%` de `DENSA_PURA w1` (`6.144` canais) e `33,3%` de
 *   `DENSA_PURA w2` (`1.024` canais, `4 × K = 3072`), publicando `seq_c_pronto` e `seq_npu_a_livre`;
 * - ler `C` em rajadas coalescidas de `512 B` no Infinity Fabric, somar fatias `K` em FP32 antes do arredondamento único
 *   BF16 (`0 ULP`), aplicar escala INT8 opcional e epílogo (`GRAVAR`, `SQRELU` ou `SOMAR`) e liberar o slot do anel.
 *
 * @package megakernel.native.gfx1151.mistral5
 * @llmdoc NPU XDNA 2 obrigatória via XRT no Windows ou via amdxdna no Linux. Todos os
 *   kernels HIP compilam para `gfx1150`, `gfx1151` e `gfx1152` com `0 B/lane` de Scratch, VGPR e SGPR spill.
 */
#pragma once

#include "../npu_e3/cadeia_e3.hip.h"
#include "../npu_e3/metadados_e3.hip.h"
#include "../npu_e3/energia_maxima_e3.hip.h"
#include "../npu_e3/arbitro_npu_multiprocesso.h"
#include "../prefill_denso/envio_fluxo.h"
#include "../modelos/mistral5_nano.h"
#include "prefill_wmma_m5.h"
#include "../../../host_win/pool_host_unificado.h"
#include "../../../host_win/carregador_pesos_mistral5.h"

#include <hip/hip_ext.h>
#include "../npu_e3/api_xrt_e3.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#if !defined(_MSC_VER) || defined(__clang__)
#include <cpuid.h>
#endif
#endif
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace megakernel::mistral5::npu_e3 {

/** @llmdoc Linhas `M` de cada onda cedida à NPU XDNA 2 no prefill do Mistral 5 Nano. */
inline constexpr int M_BLOCO_M5_E3 = 2048;
/** @llmdoc Capacidade máxima de fatias `K` por item (`1`, `2` em `DSA wo` / `shared_w2` ou `4` em `DENSA_PURA w2`). */
inline constexpr uint32_t MAX_FATIAS_K_M5_E3 = 4u;
/** @llmdoc Capacidade máxima `K` de cada slot `A_[0..3]` (`K = 3072` = `6,75 MiB`; comporta também `K = 1536` e `K = 1024`). */
inline constexpr int K_MAX_SLOT_A_M5_E3 = 3072;
/** @llmdoc Capacidade máxima de colunas `N` de um slot `C_[0]` (`N = 12288` = `48,00 MiB`, `GDP_MOE w_in_proj` 1ª faixa). */
inline constexpr int N_MAX_SLOT_C0_M5_E3 = 12288;
/** @llmdoc Capacidade máxima de colunas `N` de um slot `C_[1]` (`N = 3072` = `12,00 MiB`, 2ª fatia de `DSA wo` / `shared_w2`). */
inline constexpr int N_MAX_SLOT_C1_M5_E3 = 3072;
/** @llmdoc Capacidade máxima de colunas `N` dos slots `C_[2]` e `C_[3]` (`N = 1024` = `4,00 MiB`, 3ª e 4ª fatias de `DENSA_PURA w2`). */
inline constexpr int N_MAX_SLOT_C23_M5_E3 = 1024;
/** @llmdoc Quantidade de slots no anel coerente `A/C` entre GPU, CPU AVX-512 e NPU XDNA 2 (`8 × 95,00 MiB = 760,00 MiB`, zero wrap-around). */
inline constexpr uint32_t SLOTS_ANEL_M5_E3 = 8u;
static_assert(SLOTS_ANEL_M5_E3 >= 8u, "SLOTS_ANEL_M5_E3 must cover dual-wave multi-slice NPU pipelining without stall");
/** @llmdoc Bit sinalizado no latch `d_erro_npu` em qualquer falha de quantização, timeout ou ERT. */
inline constexpr uint32_t ERRO_NPU_M5_FALHOU = 1u;
/** @llmdoc Prazo máximo de espera nos contadores GPU (`20 s` no relógio constante de `100 MHz` da `gfx1151`). */
inline constexpr uint64_t PRAZO_CICLOS_GPU_M5_E3 = 2000000000ull;

/**
 * Caixa coerente alinhada a linha de cache (`64 B`) para sincronização zero-drain GPU ↔ trabalhador XRT por slot.
 *
 * @llmdoc Alocada via `hipHostMalloc(..., hipHostMallocCoherent)` e acessada exclusivamente com operações atômicas em
 *   `__MEMORY_SCOPE_SYSTEM` na GPU e `__atomic_*` na CPU.
 */
struct alignas(64) CaixaSinalM5E3 {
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
static_assert(sizeof(CaixaSinalM5E3) == 64u, "CaixaSinalM5E3 must fit in one 64-byte cache line");

/**
 * Tíquete retornado pelo enfileiramento de um trabalho NPU para posterior consumo assíncrono na GPU.
 *
 * @llmdoc Carrega o slot do anel, o número de sequência monotônico, a quantidade de fatias `K` (`1` em `K ∈ {3072, 1536}`
 *   ou `2` em `DSA wo` `K = 3072 + 1024`), os canais `N` calculados e o ponteiro opcional de escalas FP32 (`nullptr`
 *   em matrizes `MXFP4Bloco32`).
 */
struct TicketNPUM5 {
    uint32_t slot = 0u;
    uint64_t seq = 0ull;
    uint32_t metades_k = 1u;
    uint32_t canais_npu = 0u;
    const float* escala_int8 = nullptr;
};

/**
 * Buffer XRT `host_only` registrado no runtime HIP (`hipHostRegisterMapped`) para leitura/escrita zero-copy pela GPU.
 *
 * @llmdoc Desregistra explicitamente o ponteiro host no HIP antes de destruir o `xrt::bo`, exigindo quiescência prévia.
 */
struct BufferMapeadoM5E3 {
    std::unique_ptr<xrt::bo> buffer;
    void* host = nullptr;
    void* gpu = nullptr;
    size_t capacidade = 0u;
    bool registrado = false;

    /** @llmdoc Construtor padrão sem alocação de dispositivo. */
    BufferMapeadoM5E3() = default;
    BufferMapeadoM5E3(const BufferMapeadoM5E3&) = delete;
    BufferMapeadoM5E3& operator=(const BufferMapeadoM5E3&) = delete;

    /**
     * Aloca um BO XRT `host_only` arredondado a 64 KiB e o registra no espaço de endereçamento da GPU.
     *
     * @param dispositivo dispositivo XRT aberto
     * @param grupo grupo de memória do argumento do kernel NPU
     * @param bytes capacidade mínima útil em bytes
     * @return void
     * @throws std::exception em falha de alocação XRT, registro HIP ou alinhamento `< 16 B`
     * @llmdoc Mantém registro `hipHostRegisterMapped` permanente apenas nos BOs do anel `A_` e `C_`.
     */
    void montar(xrt::device& dispositivo, int grupo, size_t bytes) {
        if (buffer || bytes == 0u || bytes > SIZE_MAX - 65535u) {
            throw std::invalid_argument("SessaoNPUMistral5E3: invalid mapped BO size");
        }
        capacidade = ((bytes + 65535u) / 65536u) * 65536u;
        buffer = std::make_unique<xrt::bo>(dispositivo, capacidade, xrt::bo::flags::host_only, grupo);
        host = buffer->map<void*>();
        if (!host) {
            buffer.reset();
            capacidade = 0u;
            throw std::runtime_error("SessaoNPUMistral5E3: xrt::bo::map returned null");
        }
        const hipError_t e1 = hipHostRegister(host, capacidade, hipHostRegisterMapped);
        if (e1 != hipSuccess) {
            if (e1 == hipErrorOutOfMemory) (void)hipGetLastError();
            host = nullptr;
            buffer.reset();
            capacidade = 0u;
            throw std::runtime_error(std::string("SessaoNPUMistral5E3: hipHostRegister failed: ") + hipGetErrorString(e1));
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
            throw std::runtime_error("SessaoNPUMistral5E3: hipHostGetDevicePointer failed or misaligned");
        }
    }

    /**
     * Desregistra o mapeamento HIP e libera o BO XRT após quiescência comprovada.
     *
     * @return void
     * @llmdoc Seguro para chamadas repetidas (`noexcept`).
     */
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
};

/**
 * Buffer XRT `host_only` exclusivo para pesos imutáveis `B` da NPU XDNA 2 sem `hipHostRegister` permanente.
 *
 * @llmdoc Pré-formatado na GPU via `RegistroEfemeroCoarseNPU` (`hipHostRegisterMapped | hipExtHostRegisterCoarseGrained`)
 *   e desregistrado imediatamente ao fim de cada lote em `montar()`, consumindo `0 B` de orçamento GPU `DXCore`,
 *   `0 B` de tabelas de página `Seg 0` e `0 B` do limite de `56 GiB` de `ExistingSysMem` durante toda a sessão.
 */
struct BufferPesoSomenteNPUM5E3 {
    std::unique_ptr<xrt::bo> buffer;
    void* host = nullptr;
    size_t capacidade = 0u;

    /** @llmdoc Construtor padrão sem alocação de dispositivo. */
    BufferPesoSomenteNPUM5E3() = default;
    BufferPesoSomenteNPUM5E3(const BufferPesoSomenteNPUM5E3&) = delete;
    BufferPesoSomenteNPUM5E3& operator=(const BufferPesoSomenteNPUM5E3&) = delete;
    BufferPesoSomenteNPUM5E3(BufferPesoSomenteNPUM5E3&&) noexcept = default;
    BufferPesoSomenteNPUM5E3& operator=(BufferPesoSomenteNPUM5E3&&) noexcept = default;

    /**
     * Aloca um BO XRT `host_only` arredondado a `64 KiB` e mapeia seu ponteiro host sem registrá-lo no runtime HIP.
     *
     * @param dispositivo dispositivo XRT aberto
     * @param grupo grupo de memória do argumento `B` do kernel NPU
     * @param bytes capacidade mínima útil em bytes
     * @return void
     * @throws std::invalid_argument se `buffer` já existir ou `bytes` for inválido
     * @throws std::runtime_error se a alocação ou `bo.map` falhar
     * @llmdoc Não invoca `hipHostRegister`; o registro GPU ocorre apenas de forma efêmera em `formatar_lote_b_`.
     */
    void montar(xrt::device& dispositivo, int grupo, size_t bytes) {
        if (buffer || bytes == 0u || bytes > SIZE_MAX - 65535u) {
            throw std::invalid_argument("SessaoNPUMistral5E3: invalid NPU-only weight BO size");
        }
        capacidade = ((bytes + 65535u) / 65536u) * 65536u;
        buffer = std::make_unique<xrt::bo>(dispositivo, capacidade, xrt::bo::flags::host_only, grupo);
        host = buffer->map<void*>();
        if (!host) {
            buffer.reset();
            capacidade = 0u;
            throw std::runtime_error("SessaoNPUMistral5E3: xrt::bo::map returned null for NPU-only B BO");
        }
    }

    /**
     * Libera o BO XRT `host_only` de pesos `B`.
     *
     * @return void
     * @llmdoc Seguro para chamadas repetidas (`noexcept`); não requer `hipHostUnregister`.
     */
    void fechar() noexcept {
        buffer.reset();
        host = nullptr;
        capacidade = 0u;
    }
};

/**
 * Formata sem perda (`δ_W = 0`) uma sub-matriz `[forma.colunas, forma.reducao]` de `INT8PorCanal` linear `[N, k_fonte]`
 * diretamente na ordem física `bfp16ebs8` (`indice_B`) consumida pelo MemTile da NPU XDNA 2 para qualquer
 * `forma.reducao ∈ {3072, 1536, 1024}` (`% 128 == 0`).
 *
 * @param pesos ponteiro GPU da matriz `int8_t[N * k_fonte]`
 * @param B_out buffer destino `bfp16ebs8` (`forma.colunas * (forma.reducao / 8) * 9` bytes)
 * @param desl_linha primeira linha (canal de saída) a extrair de `pesos`
 * @param desl_k deslocamento na dimensão `K` (`0` ou `3072`)
 * @param k_fonte largura total `K` da matriz em `pesos` (`1536`, `3072` ou `4096`)
 * @param forma geometria física validada do contrato `.e3`
 * @return void
 * @llmdoc Executado uma única vez na montagem da sessão E3 (`0 B/lane` spill).
 */
__global__ __launch_bounds__(256) inline void preparar_B_m5_int8_E3(
    const int8_t* __restrict__ pesos,
    uint8_t* __restrict__ B_out,
    uint32_t desl_linha,
    uint32_t desl_k,
    uint32_t k_fonte,
    cadeia_NPU_E3::Forma forma
) {
    const size_t grupos_k8 = static_cast<size_t>(forma.reducao / 8);
    const size_t total = static_cast<size_t>(forma.colunas) * grupos_k8;
    for (size_t item = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         item < total;
         item += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const uint32_t col = static_cast<uint32_t>(item / grupos_k8);
        const uint32_t gk8 = static_cast<uint32_t>(item % grupos_k8);
        const size_t k_abs = static_cast<size_t>(desl_k) + static_cast<size_t>(gk8) * 8u;
        uint8_t* dst = B_out + cadeia_NPU_E3::indice_B(static_cast<int>(col), static_cast<int>(gk8),
                                                       forma.reducao, forma.colunas_unidade) * 9u;
        if (k_abs >= static_cast<size_t>(k_fonte)) {
            #pragma unroll
            for (int i = 0; i < 9; ++i) dst[i] = 0u;
            continue;
        }
        const int8_t* linha = pesos + static_cast<size_t>(desl_linha + col) * k_fonte + k_abs;
        uint16_t valores[8];
        unsigned expoente = 0u;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint16_t bits = static_cast<uint16_t>(__float_as_uint(static_cast<float>(linha[e])) >> 16);
            valores[e] = bits;
            const unsigned exp_e = (bits >> 7) & 255u;
            if (exp_e > expoente) expoente = exp_e;
        }
        dst[0] = static_cast<uint8_t>(expoente);
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            dst[e + 1] = static_cast<uint8_t>(static_cast<int8_t>(cadeia_NPU_E3::mantissa_BF16(valores[e], expoente)));
        }
    }
}

/**
 * Formata sem perda (`δ_W = 0`) uma sub-matriz `[forma.colunas, forma.reducao]` de `MXFP4Bloco32` linear
 * (`[N, k_fonte/2]` E2M1 + `[N, k_fonte/32]` UE8M0) em `bfp16ebs8` (`indice_B`) para qualquer
 * `forma.reducao ∈ {3072, 1536, 1024}` (`% 128 == 0`), embutindo a escala UE8M0 no expoente compartilhado.
 *
 * @param dados_mxfp4 ponteiro GPU dos nibbles E2M1 empacotados `[N, k_fonte / 2]`
 * @param escalas_e8m0 ponteiro GPU das escalas UE8M0 `[N, k_fonte / 32]`
 * @param B_out buffer destino `bfp16ebs8` (`forma.colunas * (forma.reducao / 8) * 9` bytes)
 * @param desl_linha primeira linha (canal de saída) a extrair
 * @param desl_k deslocamento na dimensão `K` (`0` ou `3072`, múltiplo de 32)
 * @param k_fonte largura total `K` da matriz (`1536`, `3072` ou `4096`)
 * @param forma geometria física validada do contrato `.e3`
 * @return void
 * @llmdoc Todos os 16 produtos `E2M1 × 2^(E8M0 - 127)` possuem mantissa inteira exata em `bfp16ebs8` (`0 B/lane` spill).
 */
__global__ __launch_bounds__(256) inline void preparar_B_m5_mxfp4_E3(
    const uint8_t* __restrict__ dados_mxfp4,
    const uint8_t* __restrict__ escalas_e8m0,
    uint8_t* __restrict__ B_out,
    uint32_t desl_linha,
    uint32_t desl_k,
    uint32_t k_fonte,
    cadeia_NPU_E3::Forma forma
) {
    static constexpr float TAB_E2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const size_t grupos_k8 = static_cast<size_t>(forma.reducao / 8);
    const size_t passo_pk = static_cast<size_t>(k_fonte / 2u);
    const size_t passo_esc = static_cast<size_t>(k_fonte / 32u);
    const size_t total = static_cast<size_t>(forma.colunas) * grupos_k8;
    for (size_t item = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         item < total;
         item += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const uint32_t col = static_cast<uint32_t>(item / grupos_k8);
        const uint32_t gk8 = static_cast<uint32_t>(item % grupos_k8);
        const size_t lin_abs = static_cast<size_t>(desl_linha + col);
        const size_t k_abs = static_cast<size_t>(desl_k) + static_cast<size_t>(gk8) * 8u;
        uint8_t* dst = B_out + cadeia_NPU_E3::indice_B(static_cast<int>(col), static_cast<int>(gk8),
                                                       forma.reducao, forma.colunas_unidade) * 9u;
        if (k_abs >= static_cast<size_t>(k_fonte)) {
            #pragma unroll
            for (int i = 0; i < 9; ++i) dst[i] = 0u;
            continue;
        }
        const uint32_t e8m0 = static_cast<uint32_t>(escalas_e8m0[lin_abs * passo_esc + (k_abs >> 5)]);
        const float esc = e8m0 ? __uint_as_float(e8m0 << 23) : __uint_as_float(0x00400000u);
        const uint32_t pk = *reinterpret_cast<const uint32_t*>(dados_mxfp4 + lin_abs * passo_pk + (k_abs >> 1));
        uint16_t valores[8];
        unsigned expoente = 0u;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t nib = (pk >> (4 * e)) & 0xFu;
            const float mag = TAB_E2M1[nib & 7u];
            const float val = ((nib & 8u) ? -mag : mag) * esc;
            const uint16_t bits = static_cast<uint16_t>(__float_as_uint(val) >> 16);
            valores[e] = bits;
            const unsigned exp_e = (bits >> 7) & 255u;
            if (exp_e > expoente) expoente = exp_e;
        }
        dst[0] = static_cast<uint8_t>(expoente);
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            dst[e + 1] = static_cast<uint8_t>(static_cast<int8_t>(cadeia_NPU_E3::mantissa_BF16(valores[e], expoente)));
        }
    }
}

/**
 * Quantiza `1` fatia (`K ∈ {3072, 1536}` em `A[0][slot]`), `2` fatias heterogêneas exatas (`DSA wo`: `K = 3072 + 1024`)
 * ou `4` fatias homogêneas (`DENSA_PURA w2`: `K = 4 × 3072 = 12288` em `A[0..3][slot]`) de `X` BF16 em `bfp16ebs8`
 * (escritas coalescidas de `576 B` por onda via LDS), respeitando contrapressão de `seq_slot_livre` e `seq_npu_a_livre`
 * e publicando `seq_a_pronto` em escopo de sistema.
 *
 * @tparam METADES_K quantidade de fatias `K` (`1`, `2` ou `4`)
 * @param X entrada BF16 `[m_real, passo_x]` alinhada a 16 B
 * @param passo_x elementos BF16 entre linhas consecutivas de `X`
 * @param m_real quantidade de tokens válidos na onda (`1 .. 2048`; linhas `[m_real, 2048)` recebem zero)
 * @param k_limite colunas `K` válidas em `X` (`1536`, `3072`, `4096` ou `12288`; colunas `>= k_limite` recebem zero)
 * @param A_dst0 ponteiro GPU do BO `A[0][slot]` (`6,75 MiB`)
 * @param A_dst1 ponteiro GPU do BO `A[1][slot]` (`6,75 MiB`, usado quando `METADES_K >= 2`)
 * @param A_dst2 ponteiro GPU do BO `A[2][slot]` (`6,75 MiB`, usado quando `METADES_K == 4`)
 * @param A_dst3 ponteiro GPU do BO `A[3][slot]` (`6,75 MiB`, usado quando `METADES_K == 4`)
 * @param caixa caixa de sinalização coerente do `slot`
 * @param seq número de sequência monotônico do item (`>= 1`)
 * @param forma0 forma física da fatia `0` (e das fatias `1..3` quando `METADES_K == 4`)
 * @param forma1 forma física da fatia `1` quando `METADES_K == 2` (`K = 1024`)
 * @param erro_npu latch de erro em memória mapeada
 * @param prazo_ciclos limite de espera em ciclos do contador constante da GPU
 * @return void
 * @llmdoc Grid: `(32, METADES_K)`, Block: `(256)`, `0 B/lane` spill.
 */
template <uint32_t METADES_K>
__global__ __launch_bounds__(256) inline void preparar_X_m5_E3(
    const uint16_t* __restrict__ X,
    uint32_t passo_x,
    uint32_t m_real,
    uint32_t k_limite,
    uint8_t* __restrict__ A_dst0,
    uint8_t* __restrict__ A_dst1,
    uint8_t* __restrict__ A_dst2,
    uint8_t* __restrict__ A_dst3,
    CaixaSinalM5E3* __restrict__ caixa,
    uint64_t seq,
    cadeia_NPU_E3::Forma forma0,
    cadeia_NPU_E3::Forma forma1,
    uint32_t* __restrict__ erro_npu,
    uint64_t prazo_ciclos
) {
    static_assert(METADES_K == 1u || METADES_K == 2u || METADES_K == 4u, "METADES_K must be 1, 2 or 4");
    using VecU4M5 = uint32_t __attribute__((ext_vector_type(4)));
    constexpr uint32_t ONDAS_CTA = 8u;
    __shared__ alignas(16) uint8_t lds_onda_all[ONDAS_CTA][576];
    __shared__ uint32_t lds_erro;
    __shared__ uint32_t lds_ok;

    if (threadIdx.x == 0u) {
        lds_erro = 0u;
        const uint32_t err_global = __scoped_atomic_load_n(erro_npu, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        const uint32_t err_caixa = __scoped_atomic_load_n(&caixa->erro_npu, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        uint32_t ok = (err_global == 0u && err_caixa == 0u) ? 1u : 0u;
        if (err_caixa != 0u && err_global == 0u) {
            atomicOr(erro_npu, ERRO_NPU_M5_FALHOU);
        }
        if (ok && seq > SLOTS_ANEL_M5_E3) {
            const uint64_t alvo = seq - SLOTS_ANEL_M5_E3;
            const uint64_t t0 = __builtin_readsteadycounter();
            uint64_t livre = __scoped_atomic_load_n(&caixa->seq_slot_livre, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            uint64_t a_liv = __scoped_atomic_load_n(&caixa->seq_npu_a_livre, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            while (livre < alvo || a_liv < alvo) {
                if (__builtin_readsteadycounter() - t0 > prazo_ciclos ||
                    __scoped_atomic_load_n(erro_npu, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) != 0u ||
                    __scoped_atomic_load_n(&caixa->erro_npu, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) != 0u) {
                    ok = 0u;
                    break;
                }
                __builtin_amdgcn_s_sleep(8);
                livre = __scoped_atomic_load_n(&caixa->seq_slot_livre, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
                a_liv = __scoped_atomic_load_n(&caixa->seq_npu_a_livre, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            }
            if (__scoped_atomic_load_n(&caixa->erro_npu, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) != 0u ||
                __scoped_atomic_load_n(erro_npu, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) != 0u) {
                ok = 0u;
            }
            if (!ok) atomicOr(erro_npu, ERRO_NPU_M5_FALHOU);
        }
        lds_ok = ok;
    }
    __syncthreads();

    if (!lds_ok) {
        if (threadIdx.x == 0u) {
            const uint32_t alvo_ctas = gridDim.x * gridDim.y;
            const uint32_t feitos =
                __scoped_atomic_fetch_add(&caixa->ctas_preparo, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_SYSTEM) + 1u;
            if (feitos == alvo_ctas) {
                caixa->ctas_preparo = 0u;
                __scoped_atomic_fetch_or(&caixa->erro_preparo, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
                __scoped_atomic_store_n(&caixa->seq_a_pronto, ~uint64_t(0), __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
            }
        }
        return;
    }

    const uint32_t metade_k = (METADES_K > 1u) ? blockIdx.y : 0u;
    const cadeia_NPU_E3::Forma forma = (METADES_K == 2u && metade_k == 1u) ? forma1 : forma0;
    const uint32_t base_k_metade = (METADES_K > 1u)
        ? (metade_k * static_cast<uint32_t>(forma0.reducao))
        : 0u;
    const uint16_t* X_m = X + static_cast<size_t>(base_k_metade);
    uint8_t* A_dst = A_dst0;
    if constexpr (METADES_K == 2u) {
        A_dst = (metade_k == 1u) ? A_dst1 : A_dst0;
    } else if constexpr (METADES_K == 4u) {
        A_dst = (metade_k == 0u) ? A_dst0 : ((metade_k == 1u) ? A_dst1 : ((metade_k == 2u) ? A_dst2 : A_dst3));
    }
    const uint32_t onda = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t tl0 = lane >> 2;
    const uint32_t tl1 = 8u + tl0;
    const uint32_t g_sub = lane & 3u;
    uint8_t* lds_onda = lds_onda_all[onda];

    const size_t quads_k32 = static_cast<size_t>(forma.reducao / 32);
    const size_t blocos_m16 = static_cast<size_t>(forma.linhas / 16);
    const size_t total_chunks = blocos_m16 * quads_k32;
    const size_t passo_chunks = static_cast<size_t>(gridDim.x) * ONDAS_CTA;
    const size_t chunk_ini = static_cast<size_t>(blockIdx.x) * ONDAS_CTA + onda;

    auto carregar_par_x = [&](size_t chunk, uint4& p0, uint4& p1, uint32_t& b0_out, uint32_t& gk0_out)
        __attribute__((always_inline)) {
        const uint32_t b0 = static_cast<uint32_t>(chunk / quads_k32);
        const uint32_t gk0 = static_cast<uint32_t>(chunk % quads_k32) * 4u;
        b0_out = b0;
        gk0_out = gk0;
        const uint32_t col_lane = (gk0 + g_sub) * 8u;
        const bool col_ok = (base_k_metade + col_lane) < k_limite;
        const uint32_t r0 = (b0 << 4) + tl0;
        const uint32_t r1 = (b0 << 4) + tl1;
        p0 = (col_ok && r0 < m_real)
            ? *reinterpret_cast<const uint4*>(X_m + static_cast<size_t>(r0) * passo_x + col_lane)
            : make_uint4(0u, 0u, 0u, 0u);
        p1 = (col_ok && r1 < m_real)
            ? *reinterpret_cast<const uint4*>(X_m + static_cast<size_t>(r1) * passo_x + col_lane)
            : make_uint4(0u, 0u, 0u, 0u);
    };

    auto quantizar_um = [&](const uint4& pkt, bool valido, uint8_t* slot_lds, uint32_t& erro_acc)
        __attribute__((always_inline)) {
        if (!valido) {
            #pragma unroll
            for (int i = 0; i < 9; ++i) slot_lds[i] = 0u;
            return;
        }
        const uint16_t v[8] = {
            static_cast<uint16_t>(pkt.x), static_cast<uint16_t>(pkt.x >> 16),
            static_cast<uint16_t>(pkt.y), static_cast<uint16_t>(pkt.y >> 16),
            static_cast<uint16_t>(pkt.z), static_cast<uint16_t>(pkt.z >> 16),
            static_cast<uint16_t>(pkt.w), static_cast<uint16_t>(pkt.w >> 16),
        };
        unsigned exp = 0u;
        bool inv = false;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const unsigned a = (v[e] >> 7) & 255u;
            inv = inv || (a == 255u);
            exp = (exp > a) ? exp : a;
        }
        if (inv) {
            erro_acc |= 1u;
            #pragma unroll
            for (int i = 0; i < 9; ++i) slot_lds[i] = 0u;
            return;
        }
        bool tr = false;
        #pragma unroll
        for (int e = 0; e < 8; ++e) tr = tr || (cadeia_NPU_E3::mantissa_BF16(v[e], exp) > 127);
        if (tr && ++exp == 255u) {
            erro_acc |= 2u;
            #pragma unroll
            for (int i = 0; i < 9; ++i) slot_lds[i] = 0u;
            return;
        }
        slot_lds[0] = static_cast<uint8_t>(exp);
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = cadeia_NPU_E3::mantissa_BF16(v[e], exp);
            slot_lds[e + 1] = static_cast<uint8_t>(static_cast<int8_t>(m < -128 ? -128 : (m > 127 ? 127 : m)));
        }
    };

    uint32_t erro_local = 0u;
    uint4 p0_cur = make_uint4(0u, 0u, 0u, 0u), p1_cur = make_uint4(0u, 0u, 0u, 0u);
    uint32_t b0_cur = 0u, gk0_cur = 0u;
    if (chunk_ini < total_chunks) {
        carregar_par_x(chunk_ini, p0_cur, p1_cur, b0_cur, gk0_cur);
    }

    for (size_t chunk = chunk_ini; chunk < total_chunks; chunk += passo_chunks) {
        const size_t chunk_prox = chunk + passo_chunks;
        uint4 p0_prox = make_uint4(0u, 0u, 0u, 0u), p1_prox = make_uint4(0u, 0u, 0u, 0u);
        uint32_t b0_prox = 0u, gk0_prox = 0u;
        if (chunk_prox < total_chunks) {
            carregar_par_x(chunk_prox, p0_prox, p1_prox, b0_prox, gk0_prox);
        }

        const uint32_t base_r = b0_cur << 4;
        const bool col_cur_ok = (base_k_metade + (gk0_cur + g_sub) * 8u) < k_limite;
        quantizar_um(p0_cur, col_cur_ok && (base_r + tl0) < m_real, &lds_onda[(g_sub * 16u + tl0) * 9u], erro_local);
        quantizar_um(p1_cur, col_cur_ok && (base_r + tl1) < m_real, &lds_onda[(g_sub * 16u + tl1) * 9u], erro_local);
        cadeia_NPU_E3::sincronizar_onda_lds_E3();

        auto* dst_u4 = reinterpret_cast<VecU4M5*>(
            A_dst + cadeia_NPU_E3::indice_A(static_cast<int>(base_r), static_cast<int>(gk0_cur), forma) * 9u);
        const auto* src_u4 = reinterpret_cast<const VecU4M5*>(lds_onda);
        __builtin_nontemporal_store(src_u4[lane], &dst_u4[lane]);
        if (lane < 4u) {
            __builtin_nontemporal_store(src_u4[32u + lane], &dst_u4[32u + lane]);
        }
        cadeia_NPU_E3::sincronizar_onda_lds_E3();

        p0_cur = p0_prox;
        p1_cur = p1_prox;
        b0_cur = b0_prox;
        gk0_cur = gk0_prox;
    }

    if (erro_local) {
        atomicOr(&lds_erro, erro_local);
        atomicOr(erro_npu, ERRO_NPU_M5_FALHOU);
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    __syncthreads();

    if (threadIdx.x == 0u) {
        if (lds_erro) {
            __scoped_atomic_fetch_or(&caixa->erro_preparo, lds_erro, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        }
        const uint32_t alvo_ctas = gridDim.x * gridDim.y;
        const uint32_t feitos =
            __scoped_atomic_fetch_add(&caixa->ctas_preparo, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_SYSTEM) + 1u;
        if (feitos == alvo_ctas) {
            caixa->ctas_preparo = 0u;
            __scoped_atomic_store_n(&caixa->seq_a_pronto, seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }
    }
}

/**
 * Aguarda `seq_c_pronto >= seq` usando apenas 1 onda (`32` threads, `0 B` de LDS) para não ocupar LDS nem WGPs
 * enquanto `moe_latente_w1_wmma_m5` (`2 × 30 KiB` LDS/CU) ou `mistral5_gemm_mxfp4_wmma_m5<256>` (`54 KiB` LDS) rodam.
 *
 * @param caixa caixa de sinalização coerente do `slot`
 * @param seq número de sequência monotônico esperado
 * @param erro_npu latch de erro em memória mapeada
 * @param prazo_ciclos limite de espera em ciclos do contador constante da GPU
 * @return void
 * @llmdoc Grid: `(1)`, Block: `(32)`, `0 B` LDS, `0 B/lane` spill. O `consumir_npu_m5_E3` subsequente entra no mesmo
 *   stream com `ao_lado = false` (`BARRIER_AND` no CP), só despachando seus CTAs após `seq_c_pronto` confirmado.
 */
__global__ __launch_bounds__(32) inline void aguardar_npu_m5_E3(
    CaixaSinalM5E3* __restrict__ caixa,
    uint64_t seq,
    uint32_t* __restrict__ erro_npu,
    uint64_t prazo_ciclos
) {
    if (threadIdx.x == 0u &&
        __scoped_atomic_load_n(erro_npu, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) == 0u) {
        const uint64_t t0 = __builtin_readsteadycounter();
        uint64_t lido = __scoped_atomic_load_n(&caixa->seq_c_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        while (lido < seq) {
            if (__builtin_readsteadycounter() - t0 > prazo_ciclos ||
                __scoped_atomic_load_n(erro_npu, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) != 0u ||
                __scoped_atomic_load_n(&caixa->erro_npu, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) != 0u) {
                break;
            }
            __builtin_amdgcn_s_sleep(63);
            lido = __scoped_atomic_load_n(&caixa->seq_c_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        }
        const uint32_t ep = __scoped_atomic_load_n(&caixa->erro_preparo, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        const uint32_t en = __scoped_atomic_load_n(&caixa->erro_npu, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        if (lido < seq || lido == ~uint64_t(0) || ep != 0u || en != 0u) {
            atomicOr(erro_npu, ERRO_NPU_M5_FALHOU);
        }
    }
}

/**
 * Aguarda `seq_c_pronto`, lê `C[0..METADES_K-1][slot]` em rajadas coalescidas de `512 B` por onda no Infinity Fabric,
 * soma as fatias `K` em FP32 (`METADES_K == 2` em `DSA wo` / `shared_w2` ou `METADES_K == 4` em `DENSA_PURA w2`),
 * multiplica `escala_int8` (quando presente), aplica `GRAVAR`, `SQRELU` (`clamp 16,0`) ou `SOMAR` e grava linhas BF16
 * coalescidas (`uint4` = 8 BF16) com `passo_y` arbitrário, liberando o slot do anel.
 *
 * @tparam METADES_K quantidade de fatias `C` a consumir (`1`, `2` ou `4`)
 * @tparam SAIDA modo de epílogo (`SaidaGemmM5::GRAVAR`, `SQRELU` ou `SOMAR`)
 * @param c_src0 ponteiro GPU de `C[0][slot]` (`48,00 MiB`)
 * @param c_src1 ponteiro GPU de `C[1][slot]` (`12,00 MiB`, lido quando `METADES_K >= 2`)
 * @param c_src2 ponteiro GPU de `C[2][slot]` (`4,00 MiB`, lido quando `METADES_K == 4`)
 * @param c_src3 ponteiro GPU de `C[3][slot]` (`4,00 MiB`, lido quando `METADES_K == 4`)
 * @param caixa caixa de sinalização coerente do `slot`
 * @param seq número de sequência monotônico esperado
 * @param m_real quantidade de tokens válidos na onda (`1 .. 2048`)
 * @param canais_npu largura `N` calculada pela NPU (`1024, 2048, 3072, 4096, 6144` ou `12288`)
 * @param escala_int8 ponteiro GPU `float[canais_npu]` para matrizes `INT8PorCanal`, ou `nullptr` em `MXFP4Bloco32`
 * @param saida_bf16 destino `[m_real, passo_y]` BF16 alinhado a 16 B
 * @param passo_y elementos BF16 entre linhas consecutivas de `saida_bf16`
 * @param erro_npu latch de erro em memória mapeada
 * @param prazo_ciclos limite de espera em ciclos do contador constante da GPU
 * @return void
 * @llmdoc Grid: `(48)` quando `canais_npu > 6144` ou `(24)` nos demais, Block: `(256)` (`8` ondas/CTA), `0 B/lane` spill.
 */
template <uint32_t METADES_K, megakernel::mistral5::SaidaGemmM5 SAIDA>
__global__ __launch_bounds__(256) inline void consumir_npu_m5_E3(
    const uint16_t* __restrict__ c_src0,
    const uint16_t* __restrict__ c_src1,
    const uint16_t* __restrict__ c_src2,
    const uint16_t* __restrict__ c_src3,
    CaixaSinalM5E3* __restrict__ caixa,
    uint64_t seq,
    uint32_t m_real,
    uint32_t canais_npu,
    const float* __restrict__ escala_int8,
    uint16_t* __restrict__ saida_bf16,
    uint32_t passo_y,
    uint32_t* __restrict__ erro_npu,
    uint64_t prazo_ciclos
) {
    static_assert(METADES_K == 1u || METADES_K == 2u || METADES_K == 4u, "METADES_K must be 1, 2 or 4");
    constexpr uint32_t ONDAS_CTA = 8u;
    __shared__ uint16_t lds[ONDAS_CTA][8][36];
    __shared__ uint32_t lds_ok;

    if (threadIdx.x == 0u) {
        uint32_t ok = (__scoped_atomic_load_n(erro_npu, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) == 0u) ? 1u : 0u;
        if (ok) {
            const uint64_t t0 = __builtin_readsteadycounter();
            uint64_t lido = __scoped_atomic_load_n(&caixa->seq_c_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            while (lido < seq) {
                if (__builtin_readsteadycounter() - t0 > prazo_ciclos ||
                    __scoped_atomic_load_n(erro_npu, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) != 0u ||
                    __scoped_atomic_load_n(&caixa->erro_npu, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) != 0u) {
                    break;
                }
                __builtin_amdgcn_s_sleep(8);
                lido = __scoped_atomic_load_n(&caixa->seq_c_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            }
            const uint32_t ep = __scoped_atomic_load_n(&caixa->erro_preparo, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            const uint32_t en = __scoped_atomic_load_n(&caixa->erro_npu, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            if (lido < seq || lido == ~uint64_t(0) || ep != 0u || en != 0u) {
                atomicOr(erro_npu, ERRO_NPU_M5_FALHOU);
                ok = 0u;
            }
        }
        lds_ok = ok;
    }
    __syncthreads();

    if (lds_ok) {
        using VecU4M5 = uint32_t __attribute__((ext_vector_type(4)));
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        const uint32_t grupos_canais = canais_npu >> 3;
        const uint32_t quad_grupos = grupos_canais >> 2;
        const uint32_t blocos_m8 = (m_real + 7u) >> 3;
        const size_t total_quads = static_cast<size_t>(blocos_m8) * static_cast<size_t>(quad_grupos);
        const uint32_t onda = threadIdx.x >> 5;
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t g_sub = lane >> 3;
        const uint32_t r_in = lane & 7u;
        const uint32_t r_out = lane >> 2;
        const uint32_t c8_out = (lane & 3u) << 3;
        const size_t passo_q = static_cast<size_t>(gridDim.x) * ONDAS_CTA;
        const size_t quad_ini = static_cast<size_t>(blockIdx.x) * ONDAS_CTA + onda;

        if constexpr (METADES_K == 4u) {
            for (size_t quad = quad_ini; quad < total_quads; quad += passo_q) {
                #pragma clang fp contract(off)
                const uint32_t b8_cur = static_cast<uint32_t>(quad / quad_grupos);
                const uint32_t qg_cur = static_cast<uint32_t>(quad % quad_grupos);
                const size_t off_c =
                    (static_cast<size_t>(b8_cur) * grupos_canais + static_cast<size_t>(qg_cur) * 4u) * 64u +
                    static_cast<size_t>(lane) * 8u;
                const VecU4M5 v0 = __builtin_nontemporal_load(reinterpret_cast<const VecU4M5*>(c_src0 + off_c));
                const VecU4M5 v1 = __builtin_nontemporal_load(reinterpret_cast<const VecU4M5*>(c_src1 + off_c));
                const VecU4M5 v2 = __builtin_nontemporal_load(reinterpret_cast<const VecU4M5*>(c_src2 + off_c));
                const VecU4M5 v3 = __builtin_nontemporal_load(reinterpret_cast<const VecU4M5*>(c_src3 + off_c));
                float vals0[8], vals1[8], vals2[8], vals3[8], vals[8];
                cadeia_NPU_E3::desempacotar_C_u4_em_f32(make_uint4(v0[0], v0[1], v0[2], v0[3]), vals0);
                cadeia_NPU_E3::desempacotar_C_u4_em_f32(make_uint4(v1[0], v1[1], v1[2], v1[3]), vals1);
                cadeia_NPU_E3::desempacotar_C_u4_em_f32(make_uint4(v2[0], v2[1], v2[2], v2[3]), vals2);
                cadeia_NPU_E3::desempacotar_C_u4_em_f32(make_uint4(v3[0], v3[1], v3[2], v3[3]), vals3);
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    vals[i] = (vals0[i] + vals1[i]) + (vals2[i] + vals3[i]);
                }
                const uint32_t col_base = g_sub * 8u;
                if (escala_int8) {
                    const auto* e = reinterpret_cast<const float4*>(escala_int8 + qg_cur * 32u + col_base);
                    const float4 e0 = e[0];
                    const float4 e1 = e[1];
                    vals[0] *= e0.x; vals[1] *= e0.y; vals[2] *= e0.z; vals[3] *= e0.w;
                    vals[4] *= e1.x; vals[5] *= e1.y; vals[6] *= e1.z; vals[7] *= e1.w;
                }
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    float v = vals[i];
                    if constexpr (SAIDA == megakernel::mistral5::SaidaGemmM5::SQRELU) {
                        v = megakernel::mistral5::sqrelu_clamp_seguro_m5(v);
                    }
                    lds[onda][r_in][col_base + i] = megakernel::mistral5::f32_para_bf16(v);
                }
                cadeia_NPU_E3::sincronizar_onda_lds_E3();
                const uint32_t tok = b8_cur * 8u + r_out;
                if (tok < m_real) {
                    uint16_t* dst = saida_bf16 + static_cast<size_t>(tok) * passo_y + static_cast<size_t>(qg_cur) * 32u + c8_out;
                    uint4 pkt = *reinterpret_cast<const uint4*>(&lds[onda][r_out][c8_out]);
                    if constexpr (SAIDA == megakernel::mistral5::SaidaGemmM5::SOMAR) {
                        const uint4 ant = *reinterpret_cast<const uint4*>(dst);
                        uint16_t res[8];
                        const uint16_t* p_ant = reinterpret_cast<const uint16_t*>(&ant);
                        const uint16_t* p_nov = reinterpret_cast<const uint16_t*>(&pkt);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            res[i] = megakernel::mistral5::f32_para_bf16(
                                megakernel::mistral5::bf16_para_f32(p_ant[i]) +
                                megakernel::mistral5::bf16_para_f32(p_nov[i]));
                        }
                        pkt = *reinterpret_cast<const uint4*>(res);
                    }
                    *reinterpret_cast<uint4*>(dst) = pkt;
                }
                cadeia_NPU_E3::sincronizar_onda_lds_E3();
            }
        } else {
            (void)c_src2;
            (void)c_src3;
            auto carregar_quad = [&](size_t q_idx, uint4& raw0, uint4& raw1,
                                     uint32_t& b8_out, uint32_t& qg_out) __attribute__((always_inline)) {
                const uint32_t b8_l = static_cast<uint32_t>(q_idx / quad_grupos);
                const uint32_t qg_l = static_cast<uint32_t>(q_idx % quad_grupos);
                b8_out = b8_l;
                qg_out = qg_l;
                const size_t off_c = (static_cast<size_t>(b8_l) * grupos_canais + static_cast<size_t>(qg_l) * 4u) * 64u +
                                     static_cast<size_t>(lane) * 8u;
                const VecU4M5 v0 = __builtin_nontemporal_load(reinterpret_cast<const VecU4M5*>(c_src0 + off_c));
                raw0 = make_uint4(v0[0], v0[1], v0[2], v0[3]);
                if constexpr (METADES_K == 2u) {
                    const VecU4M5 v1 = __builtin_nontemporal_load(reinterpret_cast<const VecU4M5*>(c_src1 + off_c));
                    raw1 = make_uint4(v1[0], v1[1], v1[2], v1[3]);
                }
            };

            uint4 raw0_cur = make_uint4(0u, 0u, 0u, 0u);
            uint4 raw1_cur = make_uint4(0u, 0u, 0u, 0u);
            uint32_t b8_cur = 0u;
            uint32_t qg_cur = 0u;
            if (quad_ini < total_quads) {
                carregar_quad(quad_ini, raw0_cur, raw1_cur, b8_cur, qg_cur);
            }

            for (size_t quad = quad_ini; quad < total_quads; quad += passo_q) {
                const size_t quad_prox = quad + passo_q;
                uint4 raw0_prox = make_uint4(0u, 0u, 0u, 0u);
                uint4 raw1_prox = make_uint4(0u, 0u, 0u, 0u);
                uint32_t b8_prox = 0u;
                uint32_t qg_prox = 0u;
                if (quad_prox < total_quads) {
                    carregar_quad(quad_prox, raw0_prox, raw1_prox, b8_prox, qg_prox);
                }

                {
                    #pragma clang fp contract(off)
                    float vals[8];
                    cadeia_NPU_E3::desempacotar_C_u4_em_f32(raw0_cur, vals);
                    if constexpr (METADES_K == 2u) {
                        float vals1[8];
                        cadeia_NPU_E3::desempacotar_C_u4_em_f32(raw1_cur, vals1);
                        #pragma unroll
                        for (uint32_t i = 0u; i < 8u; ++i) vals[i] += vals1[i];
                    }
                    const uint32_t col_base = g_sub * 8u;
                    if (escala_int8) {
                        const auto* e = reinterpret_cast<const float4*>(escala_int8 + qg_cur * 32u + col_base);
                        const float4 e0 = e[0];
                        const float4 e1 = e[1];
                        vals[0] *= e0.x; vals[1] *= e0.y; vals[2] *= e0.z; vals[3] *= e0.w;
                        vals[4] *= e1.x; vals[5] *= e1.y; vals[6] *= e1.z; vals[7] *= e1.w;
                    }
                    #pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        float v = vals[i];
                        if constexpr (SAIDA == megakernel::mistral5::SaidaGemmM5::SQRELU) {
                            v = megakernel::mistral5::sqrelu_clamp_seguro_m5(v);
                        }
                        lds[onda][r_in][col_base + i] = megakernel::mistral5::f32_para_bf16(v);
                    }
                }
                cadeia_NPU_E3::sincronizar_onda_lds_E3();

                const uint32_t tok = b8_cur * 8u + r_out;
                if (tok < m_real) {
                    uint16_t* dst = saida_bf16 + static_cast<size_t>(tok) * passo_y + static_cast<size_t>(qg_cur) * 32u + c8_out;
                    uint4 pkt = *reinterpret_cast<const uint4*>(&lds[onda][r_out][c8_out]);
                    if constexpr (SAIDA == megakernel::mistral5::SaidaGemmM5::SOMAR) {
                        const uint4 ant = *reinterpret_cast<const uint4*>(dst);
                        uint16_t res[8];
                        const uint16_t* p_ant = reinterpret_cast<const uint16_t*>(&ant);
                        const uint16_t* p_nov = reinterpret_cast<const uint16_t*>(&pkt);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            res[i] = megakernel::mistral5::f32_para_bf16(
                                megakernel::mistral5::bf16_para_f32(p_ant[i]) +
                                megakernel::mistral5::bf16_para_f32(p_nov[i]));
                        }
                        pkt = *reinterpret_cast<const uint4*>(res);
                    }
                    *reinterpret_cast<uint4*>(dst) = pkt;
                }
                cadeia_NPU_E3::sincronizar_onda_lds_E3();

                raw0_cur = raw0_prox;
                raw1_cur = raw1_prox;
                b8_cur = b8_prox;
                qg_cur = qg_prox;
            }
        }
    }

    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t feitos =
            __scoped_atomic_fetch_add(&caixa->ctas_consumo, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_SYSTEM) + 1u;
        if (feitos == gridDim.x) {
            caixa->ctas_consumo = 0u;
            __scoped_atomic_store_n(&caixa->seq_slot_livre, seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }
    }
}

/** Descritor de uma tarefa assíncrona `C(shared_w1) -> ReLU(16 * tanh(x / 16))^2 + bfp16ebs8 -> A[0..1](shared_w2)`. */
struct TarefaPonteSqReLUM5E3 {
    const uint16_t* c_w1 = nullptr;
    uint8_t* a_w2_0 = nullptr;
    uint8_t* a_w2_1 = nullptr;
    const float* esc_w1 = nullptr;
    uint32_t m_onda = 0u;
    cadeia_NPU_E3::Forma forma_k3072{};
    cadeia_NPU_E3::Forma forma_k1024{};
    CaixaSinalM5E3* caixa_w1 = nullptr;
    uint64_t seq_w1 = 0ull;
    CaixaSinalM5E3* caixa_w2 = nullptr;
    uint64_t seq_w2 = 0ull;
};

#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))

/**
 * Aproximação polinomial `exp(x)` em FP32 para 8 lanes (`__m256`, Cody-Waite grau 6, `< 0,52 ULP` FP32).
 *
 * @param x argumento FP32 de 8 lanes
 * @return __m256 `exp(x)` em 8 lanes FP32
 * @llmdoc Caminho escalonável AVX2+FMA com os mesmos coeficientes do datapath AVX-512.
 */
__attribute__((target("avx2,fma")))
inline __m256 exp256_sqrelu_m5_e3_ps(__m256 x) noexcept {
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
 * Avalia `ReLU(16 * tanh(x / 16))^2` em 8 lanes AVX2+FMA com paridade `0 ULP` em BF16 frente a `sqrelu_clamp_seguro_m5`.
 *
 * @param x pré-ativação FP32 finita (8 lanes)
 * @return __m256 `ReLU(16 * tanh(x / 16))^2`
 * @llmdoc Combina racional Padé `[3/3]` para `z = max(x, 0)/16 <= 0,625` (`< 0,01 ULP` FP32) e `(1 - exp(-2z))/(1 + exp(-2z))`
 *   para `z > 0,625` (zero cancelamento catastrófico).
 */
__attribute__((target("avx2,fma")))
inline __m256 avaliar_sqrelu256_m5_e3_ps(__m256 x) noexcept {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 um = _mm256_set1_ps(1.0f);
    const __m256 x_pos = _mm256_max_ps(x, zero);
    const __m256 z = _mm256_mul_ps(x_pos, _mm256_set1_ps(0.0625f));
    const __m256 z2 = _mm256_mul_ps(z, z);

    __m256 num = _mm256_add_ps(_mm256_set1_ps(378.0f), z2);
    num = _mm256_fmadd_ps(num, z2, _mm256_set1_ps(17325.0f));
    num = _mm256_fmadd_ps(num, z2, _mm256_set1_ps(135135.0f));
    num = _mm256_mul_ps(z, num);

    __m256 den = _mm256_fmadd_ps(_mm256_set1_ps(28.0f), z2, _mm256_set1_ps(3150.0f));
    den = _mm256_fmadd_ps(den, z2, _mm256_set1_ps(62370.0f));
    den = _mm256_fmadd_ps(den, z2, _mm256_set1_ps(135135.0f));
    const __m256 t_pade = _mm256_div_ps(num, den);

    const __m256 e = exp256_sqrelu_m5_e3_ps(_mm256_mul_ps(x_pos, _mm256_set1_ps(-0.125f)));
    const __m256 t_exp = _mm256_div_ps(_mm256_sub_ps(um, e), _mm256_add_ps(um, e));
    const __m256 m_peq = _mm256_cmp_ps(z, _mm256_set1_ps(0.625f), _CMP_LE_OQ);
    const __m256 t = _mm256_blendv_ps(t_exp, t_pade, m_peq);
    const __m256 r = _mm256_mul_ps(_mm256_set1_ps(16.0f), t);
    return _mm256_mul_ps(r, r);
}

/**
 * Calcula `mantissa_BF16(yb, v_exp)` sem desvios para 8 canais BF16 em AVX2.
 *
 * @param yb 8 palavras BF16 `uint16_t` estendidas a zero em lanes de 32 bits
 * @param v_exp expoente compartilhado transmitido às 8 lanes
 * @return __m256i 8 mantissas inteiras assinadas (`-128 .. +128`)
 * @llmdoc Preserva subnormais BF16 e arredondamento `conv_even` idênticos a `mantissa_BF16`.
 */
__attribute__((target("avx2,fma")))
inline __m256i computar_mantissa_bf16_avx2_m5_e3(__m256i yb, __m256i v_exp) noexcept {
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
 * Executa uma fatia `[q_ini, q_fim)` dos `16.384` blocos `16 × 32` (`576 B`) da ponte `shared_w1 -> SQRELU -> shared_w2`
 * em AVX2+FMA.
 *
 * @param t descritor imutável da tarefa corrente
 * @param q_ini primeiro bloco `qchunk` (`0 .. 16384`)
 * @param q_fim limite exclusivo `qchunk`
 * @return uint32_t máscara de erro (`bit 0` = NaN/Inf, `bit 1` = expoente 255)
 * @llmdoc Particiona automaticamente as colunas `[0, 3072)` em `a_w2_0` e `[3072, 4096)` em `a_w2_1`, zerando `[m_onda, 2048)`.
 */
__attribute__((target("avx2,fma")))
inline uint32_t executar_fatia_ponte_sqrelu_avx2_m5_e3(
    const TarefaPonteSqReLUM5E3& t, uint32_t q_ini, uint32_t q_fim) noexcept {
    if (q_ini >= q_fim) return 0u;
    constexpr uint32_t GRUPOS_W1 = 4096u / 8u;
    constexpr size_t PASSO_B8_C = size_t(GRUPOS_W1) * 64u;
    alignas(64) uint8_t buf_576[576];
    alignas(64) uint8_t zeros_576[576]{};
    const __m256i v255 = _mm256_set1_epi32(255);
    const __m256i v7fff = _mm256_set1_epi32(0x7FFF);
    const __m256i v1 = _mm256_set1_epi32(1);
    uint32_t erro_local = 0u;
    bool usou_nt = false;

    for (uint32_t qchunk = q_ini; qchunk < q_fim; ++qchunk) {
        const uint32_t b16 = qchunk >> 7;
        const uint32_t qg_abs = qchunk & 127u;
        const uint32_t base_r = b16 << 4;
        uint8_t* const a_dst = (qg_abs < 96u) ? t.a_w2_0 : t.a_w2_1;
        const uint32_t gk0_local = ((qg_abs < 96u) ? qg_abs : (qg_abs - 96u)) << 2;
        const cadeia_NPU_E3::Forma& forma_dst = (qg_abs < 96u) ? t.forma_k3072 : t.forma_k1024;
        uint8_t* const dst_chunk =
            a_dst + cadeia_NPU_E3::indice_A(static_cast<int>(base_r), static_cast<int>(gk0_local), forma_dst) * 9u;

        if (base_r >= t.m_onda) {
            if (__builtin_expect((reinterpret_cast<uintptr_t>(dst_chunk) & 31u) == 0u, 1)) {
                const __m256i z256 = _mm256_setzero_si256();
                auto* dst_v = reinterpret_cast<__m256i*>(dst_chunk);
                for (uint32_t v = 0u; v < 18u; ++v) _mm256_stream_si256(&dst_v[v], z256);
                usou_nt = true;
            } else {
                std::memcpy(dst_chunk, zeros_576, 576u);
            }
            continue;
        }

        const uint32_t gk0_abs = qg_abs << 2;
        const size_t base_b8_0 = static_cast<size_t>(b16 << 1) * PASSO_B8_C + static_cast<size_t>(gk0_abs) * 64u;
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint16_t* const p0 = t.c_w1 + base_b8_0 + static_cast<size_t>(half) * PASSO_B8_C;
            for (uint32_t r8 = 0u; r8 < 8u; ++r8) {
                const uint32_t tl = (half << 3) + r8;
                if (base_r + tl >= t.m_onda) {
                    for (uint32_t gs = 0u; gs < 4u; ++gs) std::memset(&buf_576[(gs * 16u + tl) * 9u], 0, 9u);
                    continue;
                }
                for (uint32_t gs = 0u; gs < 4u; ++gs) {
                    uint8_t* const sl = &buf_576[(gs * 16u + tl) * 9u];
                    const __m128i x16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + gs * 64u + r8 * 8u));
                    const __m256i x32 = _mm256_cvtepu16_epi32(x16);
                    const __m256i ex = _mm256_and_si256(_mm256_srli_epi32(x32, 7), v255);
                    if (__builtin_expect(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(ex, v255))) != 0, 0)) {
                        erro_local |= 1u;
                        std::memset(sl, 0, 9u);
                        continue;
                    }
                    __m256 xv = _mm256_castsi256_ps(_mm256_slli_epi32(x32, 16));
                    if (t.esc_w1 != nullptr) {
                        xv = _mm256_mul_ps(xv, _mm256_loadu_ps(t.esc_w1 + static_cast<size_t>(gk0_abs + gs) * 8u));
                    }
                    const __m256 yv = avaliar_sqrelu256_m5_e3_ps(xv);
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
                    __m256i assinado = computar_mantissa_bf16_avx2_m5_e3(yb, _mm256_set1_epi32(static_cast<int>(exp_max)));
                    if (__builtin_expect(
                            _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(assinado, _mm256_set1_epi32(127)))) != 0,
                            0)) {
                        if (++exp_max == 255u) {
                            erro_local |= 2u;
                            std::memset(sl, 0, 9u);
                            continue;
                        }
                        assinado = computar_mantissa_bf16_avx2_m5_e3(yb, _mm256_set1_epi32(static_cast<int>(exp_max)));
                    }
                    const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(assinado), _mm256_extracti128_si256(assinado, 1));
                    const uint64_t p8 = static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_packs_epi16(p16, p16)));
                    sl[0] = static_cast<uint8_t>(exp_max);
                    std::memcpy(&sl[1], &p8, 8u);
                }
            }
        }

        if (__builtin_expect((reinterpret_cast<uintptr_t>(dst_chunk) & 31u) == 0u, 1)) {
            const auto* src_v = reinterpret_cast<const __m256i*>(buf_576);
            auto* dst_v = reinterpret_cast<__m256i*>(dst_chunk);
            for (uint32_t v = 0u; v < 18u; ++v) _mm256_stream_si256(&dst_v[v], _mm256_load_si256(&src_v[v]));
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
 * Detecta em runtime se a CPU e o SO suportam `AVX-512F/DQ/BW/VL + FMA` com estado `ZMM` ativo no `XCR0` (Zen 5).
 *
 * @return bool verdadeiro se o datapath nativo de 512 bits estiver habilitado
 * @llmdoc Consulta `OSXSAVE`, `FMA`, `XGETBV(0)` (`0xE6`) e `CPUID(7, 0)`.
 */
inline bool host_suporta_avx512_ponte_m5_e3() noexcept {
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
 * Aproximação polinomial `exp(x)` em FP32 para 16 lanes (`__m512`, Cody-Waite grau 6, paridade `0 ULP` com AVX2).
 *
 * @param x argumento FP32 de 16 lanes
 * @return __m512 `exp(x)` em 16 lanes FP32
 * @llmdoc Usa `vrndscaleps` RNE sem exceções no datapath nativo de 512 bits do Zen 5.
 */
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma")))
inline __m512 exp512_sqrelu_m5_e3_ps(__m512 x) noexcept {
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
 * Avalia `ReLU(16 * tanh(x / 16))^2` em 16 lanes AVX-512 com paridade `0 ULP` em BF16 frente a `sqrelu_clamp_seguro_m5`.
 *
 * @param x pré-ativação FP32 finita (16 lanes)
 * @return __m512 `ReLU(16 * tanh(x / 16))^2`
 * @llmdoc Racional Padé `[3/3]` em `z <= 0,625` e `(1 - exp(-2z))/(1 + exp(-2z))` em `z > 0,625`.
 */
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma")))
inline __m512 avaliar_sqrelu512_m5_e3_ps(__m512 x) noexcept {
    const __m512 zero = _mm512_setzero_ps();
    const __m512 um = _mm512_set1_ps(1.0f);
    const __m512 x_pos = _mm512_max_ps(x, zero);
    const __m512 z = _mm512_mul_ps(x_pos, _mm512_set1_ps(0.0625f));
    const __m512 z2 = _mm512_mul_ps(z, z);

    __m512 num = _mm512_add_ps(_mm512_set1_ps(378.0f), z2);
    num = _mm512_fmadd_ps(num, z2, _mm512_set1_ps(17325.0f));
    num = _mm512_fmadd_ps(num, z2, _mm512_set1_ps(135135.0f));
    num = _mm512_mul_ps(z, num);

    __m512 den = _mm512_fmadd_ps(_mm512_set1_ps(28.0f), z2, _mm512_set1_ps(3150.0f));
    den = _mm512_fmadd_ps(den, z2, _mm512_set1_ps(62370.0f));
    den = _mm512_fmadd_ps(den, z2, _mm512_set1_ps(135135.0f));
    const __m512 t_pade = _mm512_div_ps(num, den);

    const __m512 e = exp512_sqrelu_m5_e3_ps(_mm512_mul_ps(x_pos, _mm512_set1_ps(-0.125f)));
    const __m512 t_exp = _mm512_div_ps(_mm512_sub_ps(um, e), _mm512_add_ps(um, e));
    const __mmask16 m_peq = _mm512_cmp_ps_mask(z, _mm512_set1_ps(0.625f), _CMP_LE_OQ);
    const __m512 t = _mm512_mask_blend_ps(m_peq, t_exp, t_pade);
    const __m512 r = _mm512_mul_ps(_mm512_set1_ps(16.0f), t);
    return _mm512_mul_ps(r, r);
}

/**
 * Calcula `mantissa_BF16(yb, v_exp)` sem desvios para 16 canais BF16 (`2` linhas × `8` canais) em AVX-512.
 *
 * @param yb 16 palavras BF16 `uint16_t` estendidas a zero em lanes de 32 bits
 * @param v_exp expoentes compartilhados (`exp_max0` nas 8 baixas, `exp_max1` nas 8 altas)
 * @return __m512i 16 mantissas inteiras assinadas (`-128 .. +128`)
 * @llmdoc Paridade bit a bit (`0 ULP`) frente a `computar_mantissa_bf16_avx2_m5_e3`.
 */
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma")))
inline __m512i computar_mantissa_bf16_avx512_m5_e3(__m512i yb, __m512i v_exp) noexcept {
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
 * Executa uma fatia `[q_ini, q_fim)` dos `16.384` blocos `16 × 32` (`576 B`) da ponte `shared_w1 -> SQRELU -> shared_w2`
 * no datapath nativo `AVX-512` (512 bits) do Zen 5 (`2` linhas/iteração + `9 × _mm512_stream_si512` de `64 B`).
 *
 * @param t descritor imutável da tarefa corrente
 * @param q_ini primeiro bloco `qchunk` (`0 .. 16384`)
 * @param q_fim limite exclusivo `qchunk`
 * @return uint32_t máscara de erro (`bit 0` = NaN/Inf, `bit 1` = expoente 255)
 * @llmdoc Particiona `[0, 3072)` em `a_w2_0` e `[3072, 4096)` em `a_w2_1` com paridade `0 ULP` e escritas não-temporais.
 */
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma")))
inline uint32_t executar_fatia_ponte_sqrelu_avx512_m5_e3(
    const TarefaPonteSqReLUM5E3& t, uint32_t q_ini, uint32_t q_fim) noexcept {
    if (q_ini >= q_fim) return 0u;
    constexpr uint32_t GRUPOS_W1 = 4096u / 8u;
    constexpr size_t PASSO_B8_C = size_t(GRUPOS_W1) * 64u;
    alignas(64) uint8_t buf_576[576];
    alignas(64) uint8_t zeros_576[576]{};
    const __m512i v255_512 = _mm512_set1_epi32(255);
    const __m512i v7fff_512 = _mm512_set1_epi32(0x7FFF);
    const __m512i v1_512 = _mm512_set1_epi32(1);
    const __m256i v255_256 = _mm256_set1_epi32(255);
    const __m256i v7fff_256 = _mm256_set1_epi32(0x7FFF);
    const __m256i v1_256 = _mm256_set1_epi32(1);
    uint32_t erro_local = 0u;
    bool usou_nt = false;

    for (uint32_t qchunk = q_ini; qchunk < q_fim; ++qchunk) {
        const uint32_t b16 = qchunk >> 7;
        const uint32_t qg_abs = qchunk & 127u;
        const uint32_t base_r = b16 << 4;
        uint8_t* const a_dst = (qg_abs < 96u) ? t.a_w2_0 : t.a_w2_1;
        const uint32_t gk0_local = ((qg_abs < 96u) ? qg_abs : (qg_abs - 96u)) << 2;
        const cadeia_NPU_E3::Forma& forma_dst = (qg_abs < 96u) ? t.forma_k3072 : t.forma_k1024;
        uint8_t* const dst_chunk =
            a_dst + cadeia_NPU_E3::indice_A(static_cast<int>(base_r), static_cast<int>(gk0_local), forma_dst) * 9u;

        if (base_r >= t.m_onda) {
            if (__builtin_expect((reinterpret_cast<uintptr_t>(dst_chunk) & 63u) == 0u, 1)) {
                const __m512i z512 = _mm512_setzero_si512();
                auto* dst_z = reinterpret_cast<__m512i*>(dst_chunk);
                for (uint32_t v = 0u; v < 9u; ++v) _mm512_stream_si512(&dst_z[v], z512);
                usou_nt = true;
            } else if (__builtin_expect((reinterpret_cast<uintptr_t>(dst_chunk) & 31u) == 0u, 1)) {
                const __m256i z256 = _mm256_setzero_si256();
                auto* dst_v = reinterpret_cast<__m256i*>(dst_chunk);
                for (uint32_t v = 0u; v < 18u; ++v) _mm256_stream_si256(&dst_v[v], z256);
                usou_nt = true;
            } else {
                std::memcpy(dst_chunk, zeros_576, 576u);
            }
            continue;
        }

        const uint32_t gk0_abs = qg_abs << 2;
        const size_t base_b8_0 = static_cast<size_t>(b16 << 1) * PASSO_B8_C + static_cast<size_t>(gk0_abs) * 64u;
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint16_t* const p0 = t.c_w1 + base_b8_0 + static_cast<size_t>(half) * PASSO_B8_C;
            for (uint32_t r8 = 0u; r8 < 8u; r8 += 2u) {
                const uint32_t tl0 = (half << 3) + r8;
                const uint32_t tl1 = tl0 + 1u;
                const bool ok0 = (base_r + tl0 < t.m_onda);
                const bool ok1 = (base_r + tl1 < t.m_onda);
                if (!ok0) {
                    for (uint32_t gs = 0u; gs < 4u; ++gs) std::memset(&buf_576[(gs * 16u + tl0) * 9u], 0, 18u);
                    continue;
                }
                if (ok1) {
                    for (uint32_t gs = 0u; gs < 4u; ++gs) {
                        uint8_t* const sl0 = &buf_576[(gs * 16u + tl0) * 9u];
                        uint8_t* const sl1 = sl0 + 9u;
                        const __m256i x16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + gs * 64u + r8 * 8u));
                        const __m512i x32 = _mm512_cvtepu16_epi32(x16);
                        const __m512i ex = _mm512_and_si512(_mm512_srli_epi32(x32, 7), v255_512);
                        const __mmask16 nan_in = _mm512_cmpeq_epi32_mask(ex, v255_512);
                        __m512 xv = _mm512_castsi512_ps(_mm512_slli_epi32(x32, 16));
                        if (t.esc_w1 != nullptr) {
                            const __m256 e8 = _mm256_loadu_ps(t.esc_w1 + static_cast<size_t>(gk0_abs + gs) * 8u);
                            xv = _mm512_mul_ps(xv, _mm512_insertf32x8(_mm512_castps256_ps512(e8), e8, 1));
                        }
                        const __m512 yv = avaliar_sqrelu512_m5_e3_ps(xv);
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
                        __m512i assinado = computar_mantissa_bf16_avx512_m5_e3(yb, v_exp01);
                        const __mmask16 ovf = _mm512_cmpgt_epi32_mask(assinado, _mm512_set1_epi32(127));
                        if (__builtin_expect(ovf != 0u, 0)) {
                            if ((ovf & 0x00FFu) != 0u && (nan_out & 0x00FFu) == 0u) ++exp_max0;
                            if ((ovf & 0xFF00u) != 0u && (nan_out & 0xFF00u) == 0u) ++exp_max1;
                            const __m512i v_exp_retry = _mm512_inserti32x8(
                                _mm512_castsi256_si512(_mm256_set1_epi32(static_cast<int>(exp_max0))),
                                _mm256_set1_epi32(static_cast<int>(exp_max1)), 1);
                            assinado = computar_mantissa_bf16_avx512_m5_e3(yb, v_exp_retry);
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
                for (uint32_t gs = 0u; gs < 4u; ++gs) {
                    uint8_t* const sl0 = &buf_576[(gs * 16u + tl0) * 9u];
                    std::memset(sl0 + 9u, 0, 9u);
                    const __m128i x16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + gs * 64u + r8 * 8u));
                    const __m256i x32 = _mm256_cvtepu16_epi32(x16);
                    const __m256i ex = _mm256_and_si256(_mm256_srli_epi32(x32, 7), v255_256);
                    if (__builtin_expect(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(ex, v255_256))) != 0, 0)) {
                        erro_local |= 1u;
                        std::memset(sl0, 0, 9u);
                        continue;
                    }
                    __m256 xv = _mm256_castsi256_ps(_mm256_slli_epi32(x32, 16));
                    if (t.esc_w1 != nullptr) {
                        xv = _mm256_mul_ps(xv, _mm256_loadu_ps(t.esc_w1 + static_cast<size_t>(gk0_abs + gs) * 8u));
                    }
                    const __m256 yv = avaliar_sqrelu256_m5_e3_ps(xv);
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
                    __m256i assinado = computar_mantissa_bf16_avx2_m5_e3(yb, _mm256_set1_epi32(static_cast<int>(exp_max)));
                    if (__builtin_expect(
                            _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(assinado, _mm256_set1_epi32(127)))) != 0,
                            0)) {
                        if (++exp_max == 255u) {
                            erro_local |= 2u;
                            std::memset(sl0, 0, 9u);
                            continue;
                        }
                        assinado = computar_mantissa_bf16_avx2_m5_e3(yb, _mm256_set1_epi32(static_cast<int>(exp_max)));
                    }
                    const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(assinado), _mm256_extracti128_si256(assinado, 1));
                    const uint64_t p8 = static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_packs_epi16(p16, p16)));
                    sl0[0] = static_cast<uint8_t>(exp_max);
                    std::memcpy(&sl0[1], &p8, 8u);
                }
            }
        }

        if (__builtin_expect((reinterpret_cast<uintptr_t>(dst_chunk) & 63u) == 0u, 1)) {
            const auto* src_z = reinterpret_cast<const __m512i*>(buf_576);
            auto* dst_z = reinterpret_cast<__m512i*>(dst_chunk);
            for (uint32_t v = 0u; v < 9u; ++v) _mm512_stream_si512(&dst_z[v], _mm512_load_si512(&src_z[v]));
            usou_nt = true;
        } else if (__builtin_expect((reinterpret_cast<uintptr_t>(dst_chunk) & 31u) == 0u, 1)) {
            const auto* src_v = reinterpret_cast<const __m256i*>(buf_576);
            auto* dst_v = reinterpret_cast<__m256i*>(dst_chunk);
            for (uint32_t v = 0u; v < 18u; ++v) _mm256_stream_si256(&dst_v[v], _mm256_load_si256(&src_v[v]));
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
 * Pool assíncrono persistente de 4 threads CPU Zen 5 AVX-512 (com fallback AVX2) para a ponte
 * `C(shared_w1) -> ReLU(16 * tanh(x / 16))^2 + bfp16ebs8 -> A[0..1](shared_w2)` sobre BOs XRT `host_only`.
 *
 * @llmdoc Mantém `40/40` CUs da GPU dedicados ao MoE latente roteado e executa `0` lançamentos HIP entre `shared_w1`
 *   e `shared_w2`. O líder aguarda contrapressão de `slot_w2` antes de gravar `A[0..1]` e libera `slot_w1` assim que a
 *   leitura de `C(shared_w1)` termina.
 */
class PonteSqReLUCPUAVX512M5E3 {
    static constexpr uint32_t NUM_FIOS = 4u;
    static constexpr uint32_t TOTAL_QCHUNKS = 128u * 128u;
    static constexpr uint32_t DURACAO_SPIN_PONTE_US = 1200u;

    std::mutex mtx_;
    std::condition_variable cv_lider_;
    std::condition_variable cv_fios_;
    std::condition_variable cv_dreno_;
    std::deque<TarefaPonteSqReLUM5E3> fila_;
    bool iniciada_ = false;
    bool parar_ = false;
    bool cancelado_ = false;
    bool processando_ = false;
    bool lider_dormindo_ = false;
    uint32_t aux_dormindo_ = 0u;

    TarefaPonteSqReLUM5E3 atual_{};
    std::atomic<uint64_t> seq_submetida_{0ull};
    std::atomic<uint64_t> geracao_fios_{0ull};
    std::atomic<uint32_t> erro_atual_{0u};
    std::atomic<uint32_t> fios_prontos_{0u};
    std::atomic<bool> parar_fios_{false};
    std::thread fio_lider_;
    std::array<std::thread, NUM_FIOS - 1u> fios_aux_{};

    /** Executa a partição `[q_ini, q_fim)` atribuída ao índice `idx_fio` (`0..3`). */
    void executar_fatia_indice(uint32_t idx_fio) noexcept {
#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
        const uint32_t q_ini = (TOTAL_QCHUNKS * idx_fio) / NUM_FIOS;
        const uint32_t q_fim = (TOTAL_QCHUNKS * (idx_fio + 1u)) / NUM_FIOS;
#if !defined(_MSC_VER) || defined(__clang__)
        static const bool usar_avx512 = host_suporta_avx512_ponte_m5_e3();
        const uint32_t err = usar_avx512 ? executar_fatia_ponte_sqrelu_avx512_m5_e3(atual_, q_ini, q_fim)
                                         : executar_fatia_ponte_sqrelu_avx2_m5_e3(atual_, q_ini, q_fim);
#else
        const uint32_t err = executar_fatia_ponte_sqrelu_avx2_m5_e3(atual_, q_ini, q_fim);
#endif
        if (err != 0u) erro_atual_.fetch_or(err, std::memory_order_relaxed);
#else
        (void)idx_fio;
        erro_atual_.fetch_or(1u, std::memory_order_relaxed);
#endif
    }

    /** Laço persistente de uma thread auxiliar (`1..3`). */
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

    /** Laço persistente da thread líder (`0`). */
    void laco_lider() noexcept {
#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
        std::unique_lock<std::mutex> lk(mtx_);
        for (;;) {
            if (fila_.empty() && !parar_) {
                const uint64_t seq_esp = seq_submetida_.load(std::memory_order_relaxed);
                lk.unlock();
                const auto t0 = std::chrono::steady_clock::now();
                while (seq_submetida_.load(std::memory_order_acquire) == seq_esp &&
                       !parar_fios_.load(std::memory_order_acquire) &&
                       std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(DURACAO_SPIN_PONTE_US)) {
                    _mm_pause();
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
            erro_atual_.store(0u, std::memory_order_relaxed);
            fios_prontos_.store(0u, std::memory_order_relaxed);
            lk.unlock();

            bool slot_ok = true;
            if (atual_.seq_w2 > SLOTS_ANEL_M5_E3 && atual_.caixa_w2 != nullptr) {
                const uint64_t alvo = atual_.seq_w2 - SLOTS_ANEL_M5_E3;
                const auto t0 = std::chrono::steady_clock::now();
                while (__atomic_load_n(&atual_.caixa_w2->seq_slot_livre, __ATOMIC_ACQUIRE) < alvo ||
                       __atomic_load_n(&atual_.caixa_w2->seq_npu_a_livre, __ATOMIC_ACQUIRE) < alvo) {
                    if (parar_fios_.load(std::memory_order_acquire) ||
                        __atomic_load_n(&atual_.caixa_w2->erro_npu, __ATOMIC_ACQUIRE) != 0u ||
                        std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(20000)) {
                        slot_ok = false;
                        break;
                    }
                    _mm_pause();
                }
            }

            if (slot_ok && !parar_fios_.load(std::memory_order_acquire)) {
                bool acordar_aux = false;
                {
                    std::lock_guard<std::mutex> lk2(mtx_);
                    geracao_fios_.fetch_add(1ull, std::memory_order_release);
                    acordar_aux = (aux_dormindo_ > 0u);
                }
                if (acordar_aux) cv_fios_.notify_all();
                executar_fatia_indice(0u);
                while (fios_prontos_.load(std::memory_order_acquire) < (NUM_FIOS - 1u)) {
                    _mm_pause();
                }
            } else {
                erro_atual_.fetch_or(1u, std::memory_order_relaxed);
            }
            const uint32_t err = erro_atual_.load(std::memory_order_relaxed);

            lk.lock();
            if (!cancelado_) {
                if (atual_.caixa_w1 != nullptr) {
                    __atomic_store_n(&atual_.caixa_w1->seq_c_pronto, atual_.seq_w1, __ATOMIC_RELEASE);
                    __atomic_store_n(&atual_.caixa_w1->seq_slot_livre, atual_.seq_w1, __ATOMIC_RELEASE);
                }
                if (atual_.caixa_w2 != nullptr) {
                    if (err != 0u) {
                        __atomic_fetch_or(&atual_.caixa_w2->erro_preparo, err, __ATOMIC_RELAXED);
                        __atomic_store_n(&atual_.caixa_w2->seq_a_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
                    } else {
                        __atomic_store_n(&atual_.caixa_w2->seq_a_pronto, atual_.seq_w2, __ATOMIC_RELEASE);
                    }
                }
            }
            processando_ = false;
            if (fila_.empty()) cv_dreno_.notify_all();
        }
#endif
    }

public:
    PonteSqReLUCPUAVX512M5E3() = default;
    PonteSqReLUCPUAVX512M5E3(const PonteSqReLUCPUAVX512M5E3&) = delete;
    PonteSqReLUCPUAVX512M5E3& operator=(const PonteSqReLUCPUAVX512M5E3&) = delete;
    ~PonteSqReLUCPUAVX512M5E3() { fechar(); }

    /** Inicia as 4 threads persistentes da ponte CPU AVX-512/AVX2. */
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
                fios_aux_[i] = std::thread(&PonteSqReLUCPUAVX512M5E3::laco_auxiliar, this, i + 1u);
            }
            fio_lider_ = std::thread(&PonteSqReLUCPUAVX512M5E3::laco_lider, this);
        } catch (...) {
            parar_ = true;
            parar_fios_.store(true, std::memory_order_release);
            cv_fios_.notify_all();
            cv_lider_.notify_all();
            lk.unlock();
            if (fio_lider_.joinable()) fio_lider_.join();
            for (auto& f : fios_aux_) if (f.joinable()) f.join();
            throw;
        }
        iniciada_ = true;
    }

#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
    /** Enfileira uma onda `shared_w1 -> SQRELU -> shared_w2` na ponte CPU. */
    void submeter(const TarefaPonteSqReLUM5E3& t) {
        bool acordar = false;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!iniciada_ || parar_) throw std::logic_error("SessaoNPUMistral5E3: CPU SqReLU bridge unavailable");
            cancelado_ = false;
            fila_.push_back(t);
            seq_submetida_.fetch_add(1ull, std::memory_order_release);
            acordar = lider_dormindo_;
        }
        if (acordar) cv_lider_.notify_one();
    }
#endif

    /** Descarta tarefas pendentes em aborto e aguarda conclusão de qualquer fatia ativa. */
    void drenar_e_limpar() noexcept {
        std::unique_lock<std::mutex> lk(mtx_);
        if (!iniciada_) return;
        cancelado_ = true;
        fila_.clear();
        cv_dreno_.wait(lk, [&] { return fila_.empty() && !processando_; });
        cancelado_ = false;
    }

    /** Drena e encerra com `join` as 4 threads persistentes antes de liberar BOs ou caixas coerentes. */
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
        for (auto& f : fios_aux_) if (f.joinable()) f.join();
        std::lock_guard<std::mutex> lk(mtx_);
        iniciada_ = false;
        parar_ = false;
        cancelado_ = false;
        lider_dormindo_ = false;
        aux_dormindo_ = 0u;
    }
};

/**
 * Sessão persistente XRT + HIP + CPU AVX-512 da NPU XDNA 2 para o prefill zero-drain dos 44 blocos físicos do Mistral 5 Nano.
 *
 * @llmdoc Carrega o `xclbin` universal `K = 3072, N = 12288` uma única vez, pré-formata os `224` bancos `B` em RAM
 *   `host_only` (`0 B` de VRAM extra) e opera uma fila FIFO assíncrona 2-profunda acoplada à ponte `PonteSqReLUCPUAVX512M5E3`.
 */
class SessaoNPUMistral5E3 final {
    static constexpr size_t NUM_FORMAS = 8u;

    struct EspecificacaoFormaM5E3 {
        const char* arquivo;
        int reducao;
        int colunas;
    };

    static constexpr std::array<EspecificacaoFormaM5E3, NUM_FORMAS> ESPEC_FORMAS = {{
        {"densa_M2048_K3072_N1024_lr_urtp.e3",  3072,  1024},
        {"densa_M2048_K3072_N2048_lr_urtp.e3",  3072,  2048},
        {"densa_M2048_K3072_N3072_lr_urtp.e3",  3072,  3072},
        {"densa_M2048_K3072_N4096_lr_urtp.e3",  3072,  4096},
        {"densa_M2048_K3072_N6144_lr_urtp.e3",  3072,  6144},
        {"densa_M2048_K3072_N12288_lr_urtp.e3", 3072, 12288},
        {"densa_M2048_K1536_N3072_lr_urtp.e3",  1536,  3072},
        {"densa_M2048_K1024_N3072_lr_urtp.e3",  1024,  3072},
    }};
    static constexpr uint8_t IDX_FORMA_K3072_N1024  = 0u;
    static constexpr uint8_t IDX_FORMA_K3072_N2048  = 1u;
    static constexpr uint8_t IDX_FORMA_K3072_N3072  = 2u;
    static constexpr uint8_t IDX_FORMA_K3072_N4096  = 3u;
    static constexpr uint8_t IDX_FORMA_K3072_N6144  = 4u;
    static constexpr uint8_t IDX_FORMA_K3072_N12288 = 5u;
    static constexpr uint8_t IDX_FORMA_K1536_N3072  = 6u;
    static constexpr uint8_t IDX_FORMA_K1024_N3072  = 7u;

    struct ItemFilaM5E3 {
        uint8_t metades_k = 1u;
        std::array<uint8_t, MAX_FATIAS_K_M5_E3> idx_forma{0u, 0u, 0u, 0u};
        uint8_t slot_a = 0u;
        uint8_t slot_c = 0u;
        uint8_t ultimo_leitor_a = 1u;
        uint64_t seq_a = 0ull;
        uint64_t seq_c = 0ull;
        std::array<xrt::bo*, MAX_FATIAS_K_M5_E3> b{nullptr, nullptr, nullptr, nullptr};
        bool ponte_sh_w2 = false;
        uint8_t slot_w2 = 0u;
        uint64_t seq_w2 = 0ull;
        uint32_t mi_ponte = 0u;
        uint32_t m_onda_ponte = 0u;
    };

    std::unique_ptr<xrt::device> dispositivo_;
    std::unique_ptr<xrt::xclbin> binario_;
    std::unique_ptr<xrt::hw_context> contexto_;
    std::unique_ptr<xrt::kernel> kernel_;
    uint32_t quantidade_argumentos_ = 0u;

    std::array<cadeia_NPU_E3::Forma, NUM_FORMAS> formas_{};
    std::array<std::unique_ptr<xrt::bo>, NUM_FORMAS> inst_bo_{};
    std::array<uint32_t, NUM_FORMAS> ninstr_{};
    std::array<std::unique_ptr<xrt::run>, 4> runs_{};

    std::array<std::array<BufferMapeadoM5E3, SLOTS_ANEL_M5_E3>, MAX_FATIAS_K_M5_E3> A_{};
    std::array<std::array<BufferMapeadoM5E3, SLOTS_ANEL_M5_E3>, MAX_FATIAS_K_M5_E3> C_{};
    CaixaSinalM5E3* caixas_ = nullptr;
    PonteSqReLUCPUAVX512M5E3 ponte_sqrelu_{};

    // Bancos `B` imutáveis em RAM `host_only` sem `hipHostRegister` permanente (`0 B` de commit GPU / `Seg 0` / `ExistingSysMem`):
    std::array<bool, dimensoes_mistral5::CAMADAS_GDP> gdp_tem_moe_{};
    std::array<BufferPesoSomenteNPUM5E3, dimensoes_mistral5::CAMADAS_GDP> B_gdp_in_{};
    std::array<const float*, dimensoes_mistral5::CAMADAS_GDP> esc_gdp_in_{};
    std::array<BufferPesoSomenteNPUM5E3, dimensoes_mistral5::CAMADAS_GDP> B_gdp_in_extra_{};
    std::array<const float*, dimensoes_mistral5::CAMADAS_GDP> esc_gdp_in_extra_{};
    std::array<BufferPesoSomenteNPUM5E3, dimensoes_mistral5::CAMADAS_GDP> B_gdp_wo_{};
    std::array<const float*, dimensoes_mistral5::CAMADAS_GDP> esc_gdp_wo_{};
    std::array<BufferPesoSomenteNPUM5E3, dimensoes_mistral5::CAMADAS_DSA> B_dsa_wq_{};
    std::array<const float*, dimensoes_mistral5::CAMADAS_DSA> esc_dsa_wq_{};
    std::array<std::array<BufferPesoSomenteNPUM5E3, 2>, dimensoes_mistral5::CAMADAS_DSA> B_dsa_wo_{};
    std::array<const float*, dimensoes_mistral5::CAMADAS_DSA> esc_dsa_wo_{};
    std::array<BufferPesoSomenteNPUM5E3, dimensoes_mistral5::CAMADAS_MOE> B_moe_sh_w1_{};
    std::array<const float*, dimensoes_mistral5::CAMADAS_MOE> esc_moe_sh_w1_{};
    std::array<std::vector<float>, dimensoes_mistral5::CAMADAS_MOE> esc_moe_sh_w1_host_{};
    std::array<std::array<BufferPesoSomenteNPUM5E3, 2>, dimensoes_mistral5::CAMADAS_MOE> B_moe_sh_w2_{};
    std::array<const float*, dimensoes_mistral5::CAMADAS_MOE> esc_moe_sh_w2_{};
    std::array<BufferPesoSomenteNPUM5E3, dimensoes_mistral5::CAMADAS_DENSA> B_densa_w1_{};
    std::array<const float*, dimensoes_mistral5::CAMADAS_DENSA> esc_densa_w1_{};
    std::array<std::array<BufferPesoSomenteNPUM5E3, 4>, dimensoes_mistral5::CAMADAS_DENSA> B_densa_w2_{};
    std::array<const float*, dimensoes_mistral5::CAMADAS_DENSA> esc_densa_w2_{};
    uint64_t bytes_bo_total_ = 0ull;
    uint64_t bytes_bo_b_zero_pin_ = 0ull;

    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<ItemFilaM5E3> fila_;
    std::thread trabalhador_;
    bool parar_ = false;
    bool em_execucao_ = false;
    std::atomic<bool> abortado_{false};
    std::atomic<bool> falha_fatal_xrt_{false};
    std::exception_ptr falha_;
    uint64_t seq_emitida_ = 0ull;
    bool fechada_ = false;
    bool ativa_ = false;

    /**
     * Resolve o par `(k_fatia, canais)` no índice correspondente de `ESPEC_FORMAS`.
     */
    static uint8_t indice_forma_k_canais(uint32_t k_fatia, uint32_t canais) {
        for (size_t i = 0u; i < NUM_FORMAS; ++i) {
            if (uint32_t(ESPEC_FORMAS[i].reducao) == k_fatia &&
                uint32_t(ESPEC_FORMAS[i].colunas) == canais) {
                return static_cast<uint8_t>(i);
            }
        }
        throw std::invalid_argument("SessaoNPUMistral5E3: unsupported NPU shape (K=" +
                                    std::to_string(k_fatia) + ", N=" + std::to_string(canais) + ")");
    }

    /**
     * Lança um kernel HIP com ou sem `hipExtAnyOrderLaunch`.
     */
    template <class... P>
    static void lancar_hip_(void (*kernel)(P...), dim3 grade, dim3 grupo, hipStream_t st, bool ao_lado,
                            std::type_identity_t<P>... args) {
        void* enderecos[] = {const_cast<void*>(static_cast<const void*>(&args))...};
        const hipError_t err = hipExtLaunchKernel(reinterpret_cast<const void*>(kernel), grade, grupo, enderecos, 0u,
                                                  st, nullptr, nullptr, ao_lado ? hipExtAnyOrderLaunch : 0u);
        if (err != hipSuccess) {
            throw std::runtime_error(std::string("SessaoNPUMistral5E3: HIP kernel launch failed: ") +
                                     hipGetErrorString(err));
        }
    }

    /**
     * Desbloqueia todas as caixas do anel com marcador de erro em caso de falha ou aborto.
     */
    void desbloquear_caixas_erro_() noexcept {
        if (!caixas_) return;
        for (uint32_t s = 0u; s < SLOTS_ANEL_M5_E3; ++s) {
            __atomic_store_n(&caixas_[s].erro_npu, 1u, __ATOMIC_RELEASE);
            __atomic_store_n(&caixas_[s].seq_c_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
            __atomic_store_n(&caixas_[s].seq_slot_livre, ~uint64_t(0) >> 1, __ATOMIC_RELEASE);
            __atomic_store_n(&caixas_[s].seq_npu_a_livre, ~uint64_t(0) >> 1, __ATOMIC_RELEASE);
        }
    }

    /**
     * Registra falha assíncrona do trabalhador XRT e acorda eventuais consumidores bloqueados na GPU e no host.
     */
    void registrar_falha_trabalhador_(std::exception_ptr ex, bool fatal_xrt) noexcept {
        if (fatal_xrt) falha_fatal_xrt_.store(true, std::memory_order_release);
        abortado_.store(true, std::memory_order_release);
        ponte_sqrelu_.drenar_e_limpar();
        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (!falha_) falha_ = ex;
        }
        desbloquear_caixas_erro_();
        cv_.notify_all();
    }

    /**
     * Executa o laço FIFO zero-drain da thread persistente XRT em janela deslizante ERT 2-profunda contínua,
     * disparando automaticamente `PonteSqReLUCPUAVX512M5E3` ao término de `MoE shared_w1`.
     */
    void laco_trabalhador_() noexcept {
        struct EmVoo {
            uint32_t run_idx = 0u;
            uint8_t slot_a = 0u;
            uint8_t slot_c = 0u;
            uint8_t ultimo_leitor_a = 1u;
            uint64_t seq_a = 0ull;
            uint64_t seq_c = 0ull;
            bool fim_item = false;
            bool ponte_sh_w2 = false;
            uint8_t slot_w2 = 0u;
            uint64_t seq_w2 = 0ull;
            uint32_t mi_ponte = 0u;
            uint32_t m_onda_ponte = 0u;
        };
        std::array<EmVoo, 2> voo{};
        uint32_t n_voo = 0u;
        uint32_t cab_voo = 0u;
        uint32_t cursor_run = 0u;
        ItemFilaM5E3 atual{};
        uint8_t prox_h = 0u;
        bool tem_atual = false;

        auto item_pronto_agora = [&](const ItemFilaM5E3& it) noexcept -> bool {
            const uint64_t pa = __atomic_load_n(&caixas_[it.slot_a].seq_a_pronto, __ATOMIC_ACQUIRE);
            if (pa == ~uint64_t(0) ||
                __atomic_load_n(&caixas_[it.slot_a].erro_preparo, __ATOMIC_ACQUIRE) != 0u ||
                __atomic_load_n(&caixas_[it.slot_a].erro_npu, __ATOMIC_ACQUIRE) != 0u) {
                return true;
            }
            if (pa < it.seq_a) return false;
            if (it.seq_c > SLOTS_ANEL_M5_E3) {
                const uint64_t alvo_c = it.seq_c - SLOTS_ANEL_M5_E3;
                if (__atomic_load_n(&caixas_[it.slot_c].seq_slot_livre, __ATOMIC_ACQUIRE) < alvo_c) return false;
                if (it.slot_c != it.slot_a &&
                    __atomic_load_n(&caixas_[it.slot_c].seq_npu_a_livre, __ATOMIC_ACQUIRE) < alvo_c) {
                    return false;
                }
            }
            return true;
        };

        auto retirar_mais_antigo = [&]() {
            const EmVoo ev = voo[cab_voo];
            cab_voo = (cab_voo + 1u) & 1u;
            --n_voo;
            auto& cmd = *runs_[ev.run_idx];
            if (cmd.wait2(std::chrono::milliseconds(15000)) == std::cv_status::timeout ||
                cmd.state() != ERT_CMD_STATE_COMPLETED) {
                throw std::runtime_error("SessaoNPUMistral5E3: XDNA 2 ERT command did not complete (state=" +
                                         std::to_string(static_cast<int>(cmd.state())) + ")");
            }
            if (ev.fim_item) {
                if (ev.ultimo_leitor_a != 0u) {
                    __atomic_store_n(&caixas_[ev.slot_a].seq_npu_a_livre, ev.seq_a, __ATOMIC_RELEASE);
                }
                if (ev.slot_c != ev.slot_a) {
                    __atomic_store_n(&caixas_[ev.slot_c].seq_npu_a_livre, ev.seq_c, __ATOMIC_RELEASE);
                }
                if (ev.ponte_sh_w2) {
#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
                    const auto& esc_vec = esc_moe_sh_w1_host_[ev.mi_ponte];
                    TarefaPonteSqReLUM5E3 tp{};
                    tp.c_w1 = static_cast<const uint16_t*>(C_[0][ev.slot_c].host);
                    tp.a_w2_0 = static_cast<uint8_t*>(A_[0][ev.slot_w2].host);
                    tp.a_w2_1 = static_cast<uint8_t*>(A_[1][ev.slot_w2].host);
                    tp.esc_w1 = esc_vec.empty() ? nullptr : esc_vec.data();
                    tp.m_onda = ev.m_onda_ponte;
                    tp.forma_k3072 = formas_[IDX_FORMA_K3072_N3072];
                    tp.forma_k1024 = formas_[IDX_FORMA_K1024_N3072];
                    tp.caixa_w1 = &caixas_[ev.slot_c];
                    tp.seq_w1 = ev.seq_c;
                    tp.caixa_w2 = &caixas_[ev.slot_w2];
                    tp.seq_w2 = ev.seq_w2;
                    ponte_sqrelu_.submeter(tp);
#else
                    throw std::runtime_error("SessaoNPUMistral5E3: x86_64 host required for CPU SqReLU bridge");
#endif
                } else {
                    __atomic_store_n(&caixas_[ev.slot_c].seq_c_pronto, ev.seq_c, __ATOMIC_RELEASE);
                }
            }
        };

        for (;;) {
            bool fatal_xrt = false;
            try {
                while (n_voo < 2u && !abortado_.load(std::memory_order_acquire)) {
                    fatal_xrt = false;
                    if (!tem_atual) {
                        std::unique_lock<std::mutex> lk(mutex_);
                        if (fila_.empty()) {
                            if (n_voo > 0u) break;
                            em_execucao_ = false;
                            cv_.notify_all();
                            cv_.wait(lk, [&]() { return parar_ || !fila_.empty(); });
                            if (parar_ && fila_.empty()) return;
                        }
                        if (n_voo > 0u && !item_pronto_agora(fila_.front())) {
                            break;
                        }
                        atual = fila_.front();
                        fila_.pop_front();
                        em_execucao_ = true;
                        tem_atual = true;
                        prox_h = 0u;
                    }

                    if (prox_h == 0u) {
                        const auto t0 = std::chrono::steady_clock::now();
                        while (!item_pronto_agora(atual)) {
                            if (abortado_.load(std::memory_order_acquire)) break;
                            if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(20000)) {
                                throw std::runtime_error("SessaoNPUMistral5E3: host timeout waiting for GPU/CPU seq_a_pronto/slot");
                            }
#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
                            _mm_pause();
#endif
                        }
                        if (abortado_.load(std::memory_order_acquire)) break;
                        const uint64_t pa = __atomic_load_n(&caixas_[atual.slot_a].seq_a_pronto, __ATOMIC_ACQUIRE);
                        if (pa == ~uint64_t(0) || __atomic_load_n(&caixas_[atual.slot_a].erro_preparo, __ATOMIC_RELAXED) != 0u) {
                            throw std::runtime_error("SessaoNPUMistral5E3: activation quantization failed");
                        }
                    }

                    fatal_xrt = true;
                    const uint32_t r = (cursor_run++) & 3u;
                    const uint8_t idx_f = atual.idx_forma[prox_h];
                    auto& cmd = *runs_[r];
                    auto& bo_a = *A_[prox_h][atual.slot_a].buffer;
                    auto& bo_c = *C_[prox_h][atual.slot_c].buffer;
                    cmd.set_arg(1, *inst_bo_[idx_f]);
                    cmd.set_arg(2, ninstr_[idx_f]);
                    cmd.set_arg(3, bo_a);
                    cmd.set_arg(4, *atual.b[prox_h]);
                    cmd.set_arg(5, bo_c);
                    if (quantidade_argumentos_ == 8u) {
                        cmd.set_arg(6, bo_a);
                        cmd.set_arg(7, bo_a);
                    }
                    cmd.start();

                    ++prox_h;
                    const bool fim = (prox_h == atual.metades_k);
                    voo[(cab_voo + n_voo) & 1u] = EmVoo{
                        r, atual.slot_a, atual.slot_c, atual.ultimo_leitor_a, atual.seq_a, atual.seq_c, fim,
                        fim && atual.ponte_sh_w2, atual.slot_w2, atual.seq_w2, atual.mi_ponte, atual.m_onda_ponte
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
                    std::unique_lock<std::mutex> lk(mutex_);
                    fila_.clear();
                    tem_atual = false;
                    em_execucao_ = false;
                    cv_.notify_all();
                    if (parar_) return;
                    cv_.wait(lk, [&]() { return parar_; });
                    return;
                }
            } catch (...) {
                const auto ex_cap = std::current_exception();
                bool drenagem_falhou = false;
                for (uint32_t k = 0u; k < n_voo; ++k) {
                    const uint32_t r_p = voo[(cab_voo + k) & 1u].run_idx;
                    try {
                        if (runs_[r_p]->wait2(std::chrono::milliseconds(5000)) == std::cv_status::timeout ||
                            runs_[r_p]->state() != ERT_CMD_STATE_COMPLETED) {
                            drenagem_falhou = true;
                        }
                    } catch (...) {
                        drenagem_falhou = true;
                    }
                }
                tem_atual = false;
                n_voo = 0u;
                registrar_falha_trabalhador_(ex_cap, fatal_xrt || drenagem_falhou);
            }
        }
    }

    /** Pedido de pré-formatação em lote de uma fatia `[colunas, reducao]` para `BufferPesoSomenteNPUM5E3` na montagem. */
    struct PedidoFormatarBM5 {
        BufferPesoSomenteNPUM5E3* destino = nullptr;
        const megakernel::host_win::mistral5::MatrizDensaGPU* matriz = nullptr;
        uint32_t desl_linha = 0u;
        uint8_t idx_forma = 0u;
        uint32_t desl_k = 0u;
    };

    /**
     * Pré-formata os BOs `B` imutáveis diretamente em `BufferPesoSomenteNPUM5E3` usando lotes enxutos (`<= 16` fatias e
     * `<= 256 MiB` simultaneamente registrados) via `RegistroEfemeroCoarseNPU`.
     */
    uint64_t formatar_lote_b_(const std::vector<PedidoFormatarBM5>& pedidos, int grp_b, hipStream_t st_fmt) {
        using megakernel::host_win::mistral5::FormatoMatrizDensa;
        constexpr size_t MAX_FATIAS_LOTE_B = 16u;
        constexpr size_t TETO_BYTES_LOTE_B = 256ull << 20;
        uint64_t total_b_bytes = 0ull;

        size_t ini = 0u;
        while (ini < pedidos.size()) {
            std::array<megakernel::host_win::RegistroEfemeroCoarseNPU, MAX_FATIAS_LOTE_B> regs{};
            size_t bytes_lote = 0u;
            size_t fim = ini;
            while (fim < pedidos.size() && (fim - ini) < MAX_FATIAS_LOTE_B) {
                const auto& p = pedidos[fim];
                const auto& forma = formas_[p.idx_forma];
                const size_t bytes_b =
                    static_cast<size_t>(forma.colunas) * static_cast<size_t>(forma.reducao / 8) * 9u;
                const size_t cap_b = ((bytes_b + 65535u) / 65536u) * 65536u;
                if (fim > ini && (bytes_lote + cap_b) > TETO_BYTES_LOTE_B) {
                    break;
                }
                p.destino->montar(*dispositivo_, grp_b, bytes_b);
                if (p.destino->capacidade > bytes_b) {
                    std::memset(static_cast<uint8_t*>(p.destino->host) + bytes_b, 0, p.destino->capacidade - bytes_b);
                }
                auto* dst_gpu = static_cast<uint8_t*>(regs[fim - ini].registrar(
                    p.destino->host, p.destino->capacidade, "SessaoNPUMistral5E3::formatar_lote_b_"));
                const auto& m = *p.matriz;
                const bool ao_lado = (fim > ini);
                if (m.formato == FormatoMatrizDensa::INT8PorCanal) {
                    lancar_hip_(preparar_B_m5_int8_E3, dim3(256u), dim3(256u), st_fmt, ao_lado,
                                reinterpret_cast<const int8_t*>(m.dados), dst_gpu,
                                p.desl_linha, p.desl_k, m.colunas, forma);
                } else if (m.formato == FormatoMatrizDensa::MXFP4Bloco32) {
                    lancar_hip_(preparar_B_m5_mxfp4_E3, dim3(256u), dim3(256u), st_fmt, ao_lado,
                                m.dados, m.escalas_e8m0, dst_gpu,
                                p.desl_linha, p.desl_k, m.colunas, forma);
                } else {
                    throw std::runtime_error("SessaoNPUMistral5E3: unknown MatrizDensaGPU format during B assembly");
                }
                bytes_lote += p.destino->capacidade;
                total_b_bytes += uint64_t(p.destino->capacidade);
                ++fim;
            }
            if (hipStreamSynchronize(st_fmt) != hipSuccess) {
                throw std::runtime_error("SessaoNPUMistral5E3: GPU B batch formatting synchronization failed");
            }
            for (size_t j = ini; j < fim; ++j) {
                auto& bo_b = *pedidos[j].destino;
                regs[j - ini].desregistrar_e_sincronizar_npu(
                    *bo_b.buffer, XCL_BO_SYNC_BO_TO_DEVICE, bo_b.capacidade, "SessaoNPUMistral5E3::formatar_lote_b_");
            }
            ini = fim;
        }
        return total_b_bytes;
    }

    /**
     * Enfileira um item de `1`, `2` ou `4` fatias `K` no stream GPU e na fila FIFO do trabalhador XRT.
     */
    template <uint32_t METADES_K>
    TicketNPUM5 enfileirar_interno_(uint8_t idx_forma0, uint8_t idx_forma1, uint32_t k_limite,
                                    xrt::bo* b0, xrt::bo* b1, xrt::bo* b2, xrt::bo* b3,
                                    const float* escala_int8,
                                    const uint16_t* x_onda, uint32_t passo_x, uint32_t m_onda,
                                    hipStream_t st, uint32_t* d_erro_npu, bool ao_lado,
                                    bool despachar_fluxo = true) {
        static_assert(METADES_K == 1u || METADES_K == 2u || METADES_K == 4u, "METADES_K must be 1, 2 or 4");
        if (!ativa_ || m_onda == 0u || m_onda > uint32_t(M_BLOCO_M5_E3) || !b0 ||
            (METADES_K >= 2u && !b1) || (METADES_K == 4u && (!b2 || !b3))) {
            throw std::runtime_error("SessaoNPUMistral5E3: invalid session state or wave size in enqueue");
        }
        uint64_t seq = 0ull;
        uint32_t slot = 0u;
        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (falha_) std::rethrow_exception(falha_);
            seq = ++seq_emitida_;
            slot = static_cast<uint32_t>((seq - 1ull) % SLOTS_ANEL_M5_E3);
        }
        lancar_hip_(preparar_X_m5_E3<METADES_K>, dim3(32u, METADES_K), dim3(256u), st, ao_lado,
                    x_onda, passo_x, m_onda, k_limite,
                    static_cast<uint8_t*>(A_[0][slot].gpu),
                    static_cast<uint8_t*>(METADES_K >= 2u ? A_[1][slot].gpu : A_[0][slot].gpu),
                    static_cast<uint8_t*>(METADES_K == 4u ? A_[2][slot].gpu : A_[0][slot].gpu),
                    static_cast<uint8_t*>(METADES_K == 4u ? A_[3][slot].gpu : A_[0][slot].gpu),
                    &caixas_[slot], seq, formas_[idx_forma0], formas_[idx_forma1], d_erro_npu, PRAZO_CICLOS_GPU_M5_E3);
        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (falha_) std::rethrow_exception(falha_);
            if (abortado_.load(std::memory_order_acquire)) {
                throw std::runtime_error("SessaoNPUMistral5E3: session aborted before queue insertion");
            }
            fila_.push_back(ItemFilaM5E3{
                static_cast<uint8_t>(METADES_K),
                {idx_forma0, idx_forma1, idx_forma0, idx_forma0},
                static_cast<uint8_t>(slot), static_cast<uint8_t>(slot), 1u,
                seq, seq, {b0, b1, b2, b3}
            });
        }
        if (despachar_fluxo) {
            megakernel::prefill_denso::enviar_fluxo_sem_espera(st);
        }
        cv_.notify_one();
        return TicketNPUM5{slot, seq, METADES_K, static_cast<uint32_t>(ESPEC_FORMAS[idx_forma0].colunas), escala_int8};
    }

    /**
     * Enfileira duas faixas horizontais de canais `N` (`K = 3072`) compartilhando uma única quantização `preparar_X_m5_E3<1u>`
     * em `A_[0][slot0]` (`ultimo_leitor_a = 0` na 1ª faixa, `1` na 2ª).
     */
    std::pair<TicketNPUM5, TicketNPUM5> enfileirar_duas_faixas_mesmo_x_(
        uint8_t idx_f0, xrt::bo* b0, const float* esc0,
        uint8_t idx_f1, xrt::bo* b1, const float* esc1,
        const uint16_t* x_onda, uint32_t passo_x, uint32_t m_onda,
        hipStream_t st, uint32_t* d_erro_npu, bool ao_lado, bool despachar_fluxo) {
        if (!ativa_ || m_onda == 0u || m_onda > uint32_t(M_BLOCO_M5_E3) || !b0 || !b1) {
            throw std::runtime_error("SessaoNPUMistral5E3: invalid session state in dual-slice enqueue");
        }
        uint64_t seq0 = 0ull, seq1 = 0ull;
        uint32_t slot0 = 0u, slot1 = 0u;
        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (falha_) std::rethrow_exception(falha_);
            seq0 = ++seq_emitida_;
            seq1 = ++seq_emitida_;
            slot0 = static_cast<uint32_t>((seq0 - 1ull) % SLOTS_ANEL_M5_E3);
            slot1 = static_cast<uint32_t>((seq1 - 1ull) % SLOTS_ANEL_M5_E3);
        }
        lancar_hip_(preparar_X_m5_E3<1u>, dim3(32u, 1u), dim3(256u), st, ao_lado,
                    x_onda, passo_x, m_onda, 3072u,
                    static_cast<uint8_t*>(A_[0][slot0].gpu),
                    static_cast<uint8_t*>(A_[0][slot0].gpu),
                    static_cast<uint8_t*>(A_[0][slot0].gpu),
                    static_cast<uint8_t*>(A_[0][slot0].gpu),
                    &caixas_[slot0], seq0, formas_[idx_f0], formas_[idx_f0], d_erro_npu, PRAZO_CICLOS_GPU_M5_E3);
        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (falha_) std::rethrow_exception(falha_);
            if (abortado_.load(std::memory_order_acquire)) {
                throw std::runtime_error("SessaoNPUMistral5E3: session aborted before dual-slice queue insertion");
            }
            fila_.push_back(ItemFilaM5E3{
                1u, {idx_f0, idx_f0, 0u, 0u},
                static_cast<uint8_t>(slot0), static_cast<uint8_t>(slot0), 0u,
                seq0, seq0, {b0, nullptr, nullptr, nullptr}
            });
            fila_.push_back(ItemFilaM5E3{
                1u, {idx_f1, idx_f1, 0u, 0u},
                static_cast<uint8_t>(slot0), static_cast<uint8_t>(slot1), 1u,
                seq0, seq1, {b1, nullptr, nullptr, nullptr}
            });
        }
        if (despachar_fluxo) {
            megakernel::prefill_denso::enviar_fluxo_sem_espera(st);
        }
        cv_.notify_one();
        return {
            TicketNPUM5{slot0, seq0, 1u, static_cast<uint32_t>(ESPEC_FORMAS[idx_f0].colunas), esc0},
            TicketNPUM5{slot1, seq1, 1u, static_cast<uint32_t>(ESPEC_FORMAS[idx_f1].colunas), esc1}
        };
    }

public:
    /** @llmdoc Construtor padrão; recursos só são adquiridos em `montar`. */
    SessaoNPUMistral5E3() = default;
    SessaoNPUMistral5E3(const SessaoNPUMistral5E3&) = delete;
    SessaoNPUMistral5E3& operator=(const SessaoNPUMistral5E3&) = delete;
    ~SessaoNPUMistral5E3() { fechar(); }

    /** @return bool verdadeiro se a sessão está montada e saudável. */
    bool ativa() const noexcept { return ativa_ && !abortado_.load(std::memory_order_acquire); }

    /** @return bool verdadeiro quando ocorreu falha fatal XRT e os BOs precisam ficar retidos no processo. */
    bool retida_por_falha_xrt() const noexcept { return falha_fatal_xrt_.load(std::memory_order_acquire); }

    /**
     * Retorna os bytes totais em RAM do host permanentemente registrados no HIP (`A_[0..3]`, `C_[0..3]` e `caixas_`).
     */
    uint64_t bytes_mapeados_hip() const noexcept {
        uint64_t total = 0ull;
        for (const auto& arr : A_) for (const auto& b : arr) if (b.registrado) total += uint64_t(b.capacidade);
        for (const auto& arr : C_) for (const auto& b : arr) if (b.registrado) total += uint64_t(b.capacidade);
        if (caixas_ != nullptr) total += uint64_t(sizeof(CaixaSinalM5E3) * SLOTS_ANEL_M5_E3);
        return total;
    }

    /** @return uint64_t bytes totais de BOs XRT ativos. */
    uint64_t bytes_bo_total() const noexcept { return bytes_bo_total_; }

    /** @return uint64_t bytes totais dos BOs `B` zero-pin (`0 B` de commit GPU `DXCore` / `Seg 0`). */
    uint64_t bytes_bo_b_zero_pin() const noexcept { return bytes_bo_b_zero_pin_; }

    /**
     * Monta o contexto XRT universal `K = 3072, N = 12288`, confirma modo `Turbo` na NPU, inicia `PonteSqReLUCPUAVX512M5E3`,
     * aloca o anel coerente `A/C` (`8` slots) e pré-formata todos os pesos cedidos dos 44 blocos físicos em `224` BOs
     * `BufferPesoSomenteNPUM5E3` via `RegistroEfemeroCoarseNPU`.
     */
    void montar(const std::filesystem::path& pasta_npu, const megakernel::host_win::mistral5::PesosMistral5GPU& pesos,
                bool modo_eco = false) {
        using megakernel::host_win::mistral5::FormatoMatrizDensa;
        if (ativa_) return;
        const auto t_ini = std::chrono::steady_clock::now();

        std::array<cadeia_NPU_E3::ArtefatoE3, NUM_FORMAS> arts{};
        uint64_t bytes_inst_total = 0ull;
        for (size_t i = 0u; i < NUM_FORMAS; ++i) {
            const std::string nome = ESPEC_FORMAS[i].arquivo;
            arts[i] = cadeia_NPU_E3::carregar_artefato_E3(pasta_npu / nome);
            if (arts[i].forma.linhas != M_BLOCO_M5_E3 ||
                arts[i].forma.reducao != ESPEC_FORMAS[i].reducao ||
                arts[i].forma.colunas != ESPEC_FORMAS[i].colunas ||
                arts[i].forma.colunas_unidade != 128) {
                throw std::runtime_error("SessaoNPUMistral5E3: unexpected shape in " + nome);
            }
            if (arts[i].instrucoes.empty() || (arts[i].instrucoes.size() % 4u) != 0u) {
                throw std::runtime_error("SessaoNPUMistral5E3: invalid instruction buffer in " + nome);
            }
            formas_[i] = arts[i].forma;
            bytes_inst_total += ((uint64_t(arts[i].instrucoes.size()) + 4095ull) / 4096ull) * 4096ull;
        }
        const auto& bin_ref = arts[IDX_FORMA_K3072_N12288].binario;
        for (size_t i = 0u; i < NUM_FORMAS; ++i) {
            if (arts[i].binario != bin_ref) {
                throw std::runtime_error(
                    "SessaoNPUMistral5E3: all 8 _lr_urtp .e3 contracts must share the exact universal K=3072 .xclbin");
            }
        }

        gdp_tem_moe_.fill(false);
        for (int b = 0; b < dimensoes_mistral5::CAMADAS_FISICAS; ++b) {
            const auto& d = dimensoes_mistral5::BLOCOS_FISICOS[b];
            if (d.indice_gdp >= 0 && d.indice_moe >= 0) {
                gdp_tem_moe_[size_t(d.indice_gdp)] = true;
            }
        }

        std::vector<PedidoFormatarBM5> pedidos_b;
        pedidos_b.reserve(224u);
        for (uint32_t gi = 0u; gi < uint32_t(dimensoes_mistral5::CAMADAS_GDP); ++gi) {
            const auto& g = pesos.gdp[gi];
            esc_gdp_in_[gi] = (g.w_in_proj.formato == FormatoMatrizDensa::INT8PorCanal) ? g.w_in_proj.escalas_f32 : nullptr;
            if (gdp_tem_moe_[gi]) {
                pedidos_b.push_back({&B_gdp_in_[gi], &g.w_in_proj, 0u, IDX_FORMA_K3072_N12288, 0u});
                esc_gdp_in_extra_[gi] = esc_gdp_in_[gi] ? (esc_gdp_in_[gi] + 12288u) : nullptr;
                pedidos_b.push_back({&B_gdp_in_extra_[gi], &g.w_in_proj, 12288u, IDX_FORMA_K3072_N6144, 0u});
            } else {
                pedidos_b.push_back({&B_gdp_in_[gi], &g.w_in_proj, 0u, IDX_FORMA_K3072_N6144, 0u});
                esc_gdp_in_extra_[gi] = esc_gdp_in_[gi] ? (esc_gdp_in_[gi] + 6144u) : nullptr;
                pedidos_b.push_back({&B_gdp_in_extra_[gi], &g.w_in_proj, 6144u, IDX_FORMA_K3072_N3072, 0u});
            }

            esc_gdp_wo_[gi] = (g.wo.formato == FormatoMatrizDensa::INT8PorCanal) ? g.wo.escalas_f32 : nullptr;
            pedidos_b.push_back({&B_gdp_wo_[gi], &g.wo, 0u, IDX_FORMA_K1536_N3072, 0u});
        }
        for (uint32_t di = 0u; di < uint32_t(dimensoes_mistral5::CAMADAS_DSA); ++di) {
            const auto& d = pesos.dsa[di];
            esc_dsa_wq_[di] = (d.wq.formato == FormatoMatrizDensa::INT8PorCanal) ? d.wq.escalas_f32 : nullptr;
            pedidos_b.push_back({&B_dsa_wq_[di], &d.wq, 0u, IDX_FORMA_K3072_N4096, 0u});

            esc_dsa_wo_[di] = (d.wo.formato == FormatoMatrizDensa::INT8PorCanal) ? d.wo.escalas_f32 : nullptr;
            pedidos_b.push_back({&B_dsa_wo_[di][0], &d.wo, 0u, IDX_FORMA_K3072_N3072, 0u});
            pedidos_b.push_back({&B_dsa_wo_[di][1], &d.wo, 0u, IDX_FORMA_K1024_N3072, 3072u});
        }
        for (uint32_t mi = 0u; mi < uint32_t(dimensoes_mistral5::CAMADAS_MOE); ++mi) {
            const auto& bm = pesos.moe[mi];
            esc_moe_sh_w1_[mi] = (bm.shared_w1.formato == FormatoMatrizDensa::INT8PorCanal) ? bm.shared_w1.escalas_f32 : nullptr;
            esc_moe_sh_w1_host_[mi].clear();
            if (esc_moe_sh_w1_[mi] != nullptr) {
                esc_moe_sh_w1_host_[mi].resize(4096u);
                if (hipMemcpy(esc_moe_sh_w1_host_[mi].data(), esc_moe_sh_w1_[mi], 4096u * sizeof(float),
                              hipMemcpyDeviceToHost) != hipSuccess) {
                    throw std::runtime_error("SessaoNPUMistral5E3: D2H copy of shared_w1 scales failed");
                }
            }
            pedidos_b.push_back({&B_moe_sh_w1_[mi], &bm.shared_w1, 0u, IDX_FORMA_K3072_N4096, 0u});

            esc_moe_sh_w2_[mi] = (bm.shared_w2.formato == FormatoMatrizDensa::INT8PorCanal) ? bm.shared_w2.escalas_f32 : nullptr;
            pedidos_b.push_back({&B_moe_sh_w2_[mi][0], &bm.shared_w2, 0u, IDX_FORMA_K3072_N3072, 0u});
            pedidos_b.push_back({&B_moe_sh_w2_[mi][1], &bm.shared_w2, 0u, IDX_FORMA_K1024_N3072, 3072u});
        }
        for (uint32_t fi = 0u; fi < uint32_t(dimensoes_mistral5::CAMADAS_DENSA); ++fi) {
            const auto& f = pesos.densa[fi];
            esc_densa_w1_[fi] = (f.w1.formato == FormatoMatrizDensa::INT8PorCanal) ? f.w1.escalas_f32 : nullptr;
            pedidos_b.push_back({&B_densa_w1_[fi], &f.w1, 0u, IDX_FORMA_K3072_N6144, 0u});

            esc_densa_w2_[fi] = (f.w2.formato == FormatoMatrizDensa::INT8PorCanal) ? f.w2.escalas_f32 : nullptr;
            for (uint32_t h = 0u; h < 4u; ++h) {
                pedidos_b.push_back({&B_densa_w2_[fi][h], &f.w2, 0u, IDX_FORMA_K3072_N1024, h * 3072u});
            }
        }

        auto arredondar64k = [](uint64_t n) noexcept -> uint64_t {
            return ((n + 65535ull) / 65536ull) * 65536ull;
        };
        const size_t bytes_a = static_cast<size_t>(M_BLOCO_M5_E3) * static_cast<size_t>(K_MAX_SLOT_A_M5_E3 / 8) * 9u;
        const size_t bytes_c0 = static_cast<size_t>(M_BLOCO_M5_E3) * static_cast<size_t>(N_MAX_SLOT_C0_M5_E3) * sizeof(uint16_t);
        const size_t bytes_c1 = static_cast<size_t>(M_BLOCO_M5_E3) * static_cast<size_t>(N_MAX_SLOT_C1_M5_E3) * sizeof(uint16_t);
        const size_t bytes_c23 = static_cast<size_t>(M_BLOCO_M5_E3) * static_cast<size_t>(N_MAX_SLOT_C23_M5_E3) * sizeof(uint16_t);
        const uint64_t bytes_anel_estimado =
            uint64_t(SLOTS_ANEL_M5_E3) * (4ull * arredondar64k(bytes_a) + arredondar64k(bytes_c0) +
                                          arredondar64k(bytes_c1) + 2ull * arredondar64k(bytes_c23)) +
            uint64_t(sizeof(CaixaSinalM5E3) * SLOTS_ANEL_M5_E3);
        uint64_t bytes_b_estimado = 0ull;
        for (const auto& p : pedidos_b) {
            const auto& forma = formas_[p.idx_forma];
            bytes_b_estimado += arredondar64k(
                uint64_t(forma.colunas) * uint64_t(forma.reducao / 8) * 9ull);
        }
        const uint64_t bytes_sessao_npu = bytes_inst_total + bytes_anel_estimado + bytes_b_estimado;
        const double teto_ram_escopo_gb = cadeia_NPU_E3::orcamento_ram_gb_ativo_E3();
        const uint64_t teto_explicito_bytes = (teto_ram_escopo_gb > 0.0)
            ? static_cast<uint64_t>(teto_ram_escopo_gb * double(1ull << 30))
            : 0ull;
        if (teto_explicito_bytes > 0ull && bytes_sessao_npu > teto_explicito_bytes) {
            const uint64_t exigido_mib = (bytes_sessao_npu + ((1ull << 20) - 1ull)) >> 20;
            const uint64_t teto_mib = teto_explicito_bytes >> 20;
            throw std::runtime_error(
                "SessaoNPUMistral5E3: required XRT BO memory (" + std::to_string(exigido_mib) +
                " MiB) exceeds explicit orcamento_ram_gb ceiling (" + std::to_string(teto_mib) + " MiB)");
        }

        dispositivo_ = std::make_unique<xrt::device>(0);
        cadeia_NPU_E3::exigir_energia_maxima_E3(*dispositivo_, /*pular_turbo=*/modo_eco);

        binario_ = std::make_unique<xrt::xclbin>(
            std::string_view(reinterpret_cast<const char*>(bin_ref.data()), bin_ref.size()));
        const auto krns = binario_->get_kernels();
        if (krns.size() != 1u) {
            throw std::runtime_error("SessaoNPUMistral5E3: universal .xclbin must expose a single kernel");
        }
        const auto n_args = krns[0].get_args().size();
        if (n_args != 6u && n_args != 8u) {
            throw std::runtime_error("SessaoNPUMistral5E3: unsupported XRT kernel ABI argument count");
        }
        quantidade_argumentos_ = static_cast<uint32_t>(n_args);
        dispositivo_->register_xclbin(*binario_);
        try {
            const auto qos = cadeia_NPU_E3::selecionar_qos_hw_context_E3<xrt::hw_context::cfg_param_type>(
                cadeia_NPU_E3::multi_residente_ativo_E3(false));
            contexto_ = std::make_unique<xrt::hw_context>(*dispositivo_, binario_->get_uuid(), qos);
        } catch (const std::exception& ex_qos) {
            std::fprintf(stderr, "NPU_M5_E3 notice: hw_context gops=50000 unavailable (%s); using default QoS context\n",
                         ex_qos.what());
            std::fflush(stderr);
            contexto_ = std::make_unique<xrt::hw_context>(*dispositivo_, binario_->get_uuid());
        }
        kernel_ = std::make_unique<xrt::kernel>(*contexto_, krns[0].get_name());

        const int grp_inst = kernel_->group_id(1);
        const int grp_a = kernel_->group_id(3);
        const int grp_b = kernel_->group_id(4);
        const int grp_c = kernel_->group_id(5);

        for (size_t i = 0u; i < NUM_FORMAS; ++i) {
            inst_bo_[i] = std::make_unique<xrt::bo>(*dispositivo_, arts[i].instrucoes.size(), XCL_BO_FLAGS_CACHEABLE, grp_inst);
            std::memcpy(inst_bo_[i]->map<void*>(), arts[i].instrucoes.data(), arts[i].instrucoes.size());
            inst_bo_[i]->sync(XCL_BO_SYNC_BO_TO_DEVICE, arts[i].instrucoes.size(), 0u);
            ninstr_[i] = static_cast<uint32_t>(arts[i].instrucoes.size() / 4u);
        }
        for (size_t r = 0u; r < runs_.size(); ++r) {
            runs_[r] = std::make_unique<xrt::run>(*kernel_);
            runs_[r]->set_arg(0, uint64_t{3});
        }

        for (size_t s = 0u; s < SLOTS_ANEL_M5_E3; ++s) {
            for (size_t h = 0u; h < MAX_FATIAS_K_M5_E3; ++h) {
                A_[h][s].montar(*dispositivo_, grp_a, bytes_a);
            }
            C_[0][s].montar(*dispositivo_, grp_c, bytes_c0);
            C_[1][s].montar(*dispositivo_, grp_c, bytes_c1);
            C_[2][s].montar(*dispositivo_, grp_c, bytes_c23);
            C_[3][s].montar(*dispositivo_, grp_c, bytes_c23);
        }
        void* caixas_raw = nullptr;
        const hipError_t e_cx = hipHostMalloc(&caixas_raw, sizeof(CaixaSinalM5E3) * SLOTS_ANEL_M5_E3, hipHostMallocCoherent);
        if (e_cx != hipSuccess || !caixas_raw) {
            if (e_cx == hipErrorOutOfMemory) (void)hipGetLastError();
            throw std::runtime_error("SessaoNPUMistral5E3: hipHostMallocCoherent for caixas_ failed");
        }
        std::memset(caixas_raw, 0, sizeof(CaixaSinalM5E3) * SLOTS_ANEL_M5_E3);
        caixas_ = static_cast<CaixaSinalM5E3*>(caixas_raw);

        hipStream_t st_fmt = nullptr;
        if (hipStreamCreateWithFlags(&st_fmt, hipStreamNonBlocking) != hipSuccess) {
            throw std::runtime_error("SessaoNPUMistral5E3: failed to create formatting HIP stream");
        }
        struct GuardaStreamFmt {
            hipStream_t s;
            ~GuardaStreamFmt() { if (s) (void)hipStreamDestroy(s); }
        } guarda_st{st_fmt};

        bytes_bo_b_zero_pin_ = formatar_lote_b_(pedidos_b, grp_b, st_fmt);
        bytes_bo_total_ = bytes_inst_total + bytes_mapeados_hip() + bytes_bo_b_zero_pin_;

        ponte_sqrelu_.iniciar();
        parar_ = false;
        em_execucao_ = false;
        abortado_.store(false, std::memory_order_release);
        falha_fatal_xrt_.store(false, std::memory_order_release);
        falha_ = nullptr;
        seq_emitida_ = 0ull;
        trabalhador_ = std::thread(&SessaoNPUMistral5E3::laco_trabalhador_, this);
        ativa_ = true;

        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ini).count();
        std::fprintf(stderr,
                     "NPU_M5_E3 mounted shapes=8 k_max=3072 n_max=12288 slots=%u bos_b=%zu ms=%.1f hip_pinned_mib=%.2f bo_b_zero_pin_mib=%.2f\n",
                     SLOTS_ANEL_M5_E3, pedidos_b.size(), ms,
                     double(bytes_mapeados_hip()) / double(1ull << 20),
                     double(bytes_bo_b_zero_pin_) / double(1ull << 20));
        std::fflush(stderr);
    }

    /**
     * Enfileira `100%` (`18.432 = 12.288 + 6.144` canais) de `GDP w_in_proj` nos blocos `GDP_MOE` reutilizando uma única
     * quantização `preparar_X_m5_E3<1u>` em `A_[0]`.
     */
    std::pair<TicketNPUM5, TicketNPUM5> enfileirar_gdp_in_18432(
        uint32_t gi, const uint16_t* x_onda, uint32_t passo_x, uint32_t m_onda,
        hipStream_t st, uint32_t* d_erro_npu, bool ao_lado = false, bool despachar_fluxo = true) {
        if (gi >= uint32_t(dimensoes_mistral5::CAMADAS_GDP) || !gdp_tem_moe_[gi]) {
            throw std::runtime_error("SessaoNPUMistral5E3: enfileirar_gdp_in_18432 requires a GDP_MOE layer");
        }
        return enfileirar_duas_faixas_mesmo_x_(
            IDX_FORMA_K3072_N12288, B_gdp_in_[gi].buffer.get(), esc_gdp_in_[gi],
            IDX_FORMA_K3072_N6144, B_gdp_in_extra_[gi].buffer.get(), esc_gdp_in_extra_[gi],
            x_onda, passo_x, m_onda, st, d_erro_npu, ao_lado, despachar_fluxo);
    }

    /**
     * Enfileira `8.192` (`6.144 + 2.048`) ou `9.216` (`6.144 + 3.072`) canais de `GDP w_in_proj` nos blocos `GDP_PURO`
     * reutilizando uma única quantização `preparar_X_m5_E3<1u>` em `A_[0]`.
     */
    std::pair<TicketNPUM5, TicketNPUM5> enfileirar_gdp_puro_in(
        uint32_t gi, const uint16_t* x_onda, uint32_t passo_x, uint32_t m_onda,
        hipStream_t st, uint32_t* d_erro_npu, bool ao_lado = false,
        uint32_t canais_totais = 9216u, bool despachar_fluxo = true) {
        if (gi >= uint32_t(dimensoes_mistral5::CAMADAS_GDP) || gdp_tem_moe_[gi]) {
            throw std::runtime_error("SessaoNPUMistral5E3: enfileirar_gdp_puro_in requires a GDP_PURO layer");
        }
        if (canais_totais != 8192u && canais_totais != 9216u) {
            throw std::invalid_argument("SessaoNPUMistral5E3: GDP_PURO NPU channels must be 8192 or 9216");
        }
        const uint8_t idx_extra = (canais_totais == 8192u) ? IDX_FORMA_K3072_N2048 : IDX_FORMA_K3072_N3072;
        return enfileirar_duas_faixas_mesmo_x_(
            IDX_FORMA_K3072_N6144, B_gdp_in_[gi].buffer.get(), esc_gdp_in_[gi],
            idx_extra, B_gdp_in_extra_[gi].buffer.get(), esc_gdp_in_extra_[gi],
            x_onda, passo_x, m_onda, st, d_erro_npu, ao_lado, despachar_fluxo);
    }

    /**
     * Enfileira `100%` de `GDP wo` (`(K = 1536, N = 3072)`, `1` run ERT).
     */
    TicketNPUM5 enfileirar_gdp_wo(uint32_t gi, const uint16_t* o_onda, uint32_t passo_x, uint32_t m_onda,
                                  hipStream_t st, uint32_t* d_erro_npu, bool ao_lado = false,
                                  bool despachar_fluxo = true) {
        return enfileirar_interno_<1u>(IDX_FORMA_K1536_N3072, IDX_FORMA_K1536_N3072, 1536u,
                                       B_gdp_wo_[gi].buffer.get(), nullptr, nullptr, nullptr, esc_gdp_wo_[gi],
                                       o_onda, passo_x, m_onda, st, d_erro_npu, ao_lado, despachar_fluxo);
    }

    /**
     * Enfileira `DSA wq` (`(K = 3072, N = 4096)` = `100%`, `1` run ERT).
     */
    TicketNPUM5 enfileirar_dsa_wq(uint32_t di, uint32_t canais_npu, const uint16_t* x_onda, uint32_t passo_x,
                                  uint32_t m_onda, hipStream_t st, uint32_t* d_erro_npu, bool ao_lado = false,
                                  bool despachar_fluxo = true) {
        if (canais_npu > 4096u) {
            throw std::invalid_argument("SessaoNPUMistral5E3: DSA wq channels exceed 4096");
        }
        const uint8_t idx_f = indice_forma_k_canais(3072u, canais_npu);
        return enfileirar_interno_<1u>(idx_f, idx_f, 3072u,
                                       B_dsa_wq_[di].buffer.get(), nullptr, nullptr, nullptr, esc_dsa_wq_[di],
                                       x_onda, passo_x, m_onda, st, d_erro_npu, ao_lado, despachar_fluxo);
    }

    /**
     * Enfileira `100%` de `DSA wo` (`(K = 4096 = 3072 + 1024, N = 3072)`, `2` runs ERT exatos).
     */
    TicketNPUM5 enfileirar_dsa_wo(uint32_t di, const uint16_t* attn_onda, uint32_t passo_x, uint32_t m_onda,
                                  hipStream_t st, uint32_t* d_erro_npu, bool ao_lado = false,
                                  bool despachar_fluxo = true) {
        return enfileirar_interno_<2u>(IDX_FORMA_K3072_N3072, IDX_FORMA_K1024_N3072, 4096u,
                                       B_dsa_wo_[di][0].buffer.get(), B_dsa_wo_[di][1].buffer.get(),
                                       nullptr, nullptr,
                                       esc_dsa_wo_[di], attn_onda, passo_x, m_onda, st, d_erro_npu, ao_lado,
                                       despachar_fluxo);
    }

    /**
     * Enfileira o pipeline completo `MoE shared_w1 -> PonteSqReLUCPUAVX512M5E3 -> MoE shared_w2` para 1 onda (`m1 == 0`).
     */
    TicketNPUM5 enfileirar_moe_shared_completo(uint32_t mi, const uint16_t* x_onda, uint32_t passo_x, uint32_t m_onda,
                                               hipStream_t st, uint32_t* d_erro_npu, bool ao_lado = false) {
        if (!ativa_ || mi >= uint32_t(dimensoes_mistral5::CAMADAS_MOE) || m_onda == 0u || m_onda > uint32_t(M_BLOCO_M5_E3)) {
            throw std::runtime_error("SessaoNPUMistral5E3: invalid state in single-wave MoE shared enqueue");
        }
        uint64_t seq_w1 = 0ull, seq_w2 = 0ull;
        uint32_t s_w1 = 0u, s_w2 = 0u;
        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (falha_) std::rethrow_exception(falha_);
            seq_w1 = ++seq_emitida_;
            seq_w2 = ++seq_emitida_;
            s_w1 = static_cast<uint32_t>((seq_w1 - 1ull) % SLOTS_ANEL_M5_E3);
            s_w2 = static_cast<uint32_t>((seq_w2 - 1ull) % SLOTS_ANEL_M5_E3);
        }
        lancar_hip_(preparar_X_m5_E3<1u>, dim3(32u, 1u), dim3(256u), st, ao_lado,
                    x_onda, passo_x, m_onda, 3072u,
                    static_cast<uint8_t*>(A_[0][s_w1].gpu),
                    static_cast<uint8_t*>(A_[0][s_w1].gpu),
                    static_cast<uint8_t*>(A_[0][s_w1].gpu),
                    static_cast<uint8_t*>(A_[0][s_w1].gpu),
                    &caixas_[s_w1], seq_w1, formas_[IDX_FORMA_K3072_N4096], formas_[IDX_FORMA_K3072_N4096],
                    d_erro_npu, PRAZO_CICLOS_GPU_M5_E3);
        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (falha_) std::rethrow_exception(falha_);
            if (abortado_.load(std::memory_order_acquire)) {
                throw std::runtime_error("SessaoNPUMistral5E3: session aborted before MoE shared queue insertion");
            }
            fila_.push_back(ItemFilaM5E3{
                1u, {IDX_FORMA_K3072_N4096, IDX_FORMA_K3072_N4096, 0u, 0u},
                static_cast<uint8_t>(s_w1), static_cast<uint8_t>(s_w1), 1u,
                seq_w1, seq_w1, {B_moe_sh_w1_[mi].buffer.get(), nullptr, nullptr, nullptr},
                true, static_cast<uint8_t>(s_w2), seq_w2, mi, m_onda
            });
            fila_.push_back(ItemFilaM5E3{
                2u, {IDX_FORMA_K3072_N3072, IDX_FORMA_K1024_N3072, 0u, 0u},
                static_cast<uint8_t>(s_w2), static_cast<uint8_t>(s_w2), 1u,
                seq_w2, seq_w2, {B_moe_sh_w2_[mi][0].buffer.get(), B_moe_sh_w2_[mi][1].buffer.get(), nullptr, nullptr}
            });
        }
        megakernel::prefill_denso::enviar_fluxo_sem_espera(st);
        cv_.notify_one();
        return TicketNPUM5{s_w2, seq_w2, 2u, 3072u, esc_moe_sh_w2_[mi]};
    }

    /**
     * Enfileira o pipeline completo `MoE shared_w1 -> PonteSqReLUCPUAVX512M5E3 -> MoE shared_w2` para 2 ondas
     * na ordem FIFO zero-bolha `[sh_w1(0), sh_w1(1), sh_w2(0), sh_w2(1)]` (`0,00 ms` de latência de ponte exposta).
     */
    std::pair<TicketNPUM5, TicketNPUM5> enfileirar_par_moe_shared_completo(
        uint32_t mi,
        const uint16_t* x0, uint32_t px0, uint32_t m0,
        const uint16_t* x1, uint32_t px1, uint32_t m1,
        hipStream_t st, uint32_t* d_erro_npu) {
        if (!ativa_ || mi >= uint32_t(dimensoes_mistral5::CAMADAS_MOE) ||
            m0 == 0u || m0 > uint32_t(M_BLOCO_M5_E3) || m1 == 0u || m1 > uint32_t(M_BLOCO_M5_E3)) {
            throw std::runtime_error("SessaoNPUMistral5E3: invalid state in dual-wave MoE shared enqueue");
        }
        uint64_t seq_w1_0 = 0ull, seq_w1_1 = 0ull, seq_w2_0 = 0ull, seq_w2_1 = 0ull;
        uint32_t s_w1_0 = 0u, s_w1_1 = 0u, s_w2_0 = 0u, s_w2_1 = 0u;
        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (falha_) std::rethrow_exception(falha_);
            seq_w1_0 = ++seq_emitida_;
            seq_w1_1 = ++seq_emitida_;
            seq_w2_0 = ++seq_emitida_;
            seq_w2_1 = ++seq_emitida_;
            s_w1_0 = static_cast<uint32_t>((seq_w1_0 - 1ull) % SLOTS_ANEL_M5_E3);
            s_w1_1 = static_cast<uint32_t>((seq_w1_1 - 1ull) % SLOTS_ANEL_M5_E3);
            s_w2_0 = static_cast<uint32_t>((seq_w2_0 - 1ull) % SLOTS_ANEL_M5_E3);
            s_w2_1 = static_cast<uint32_t>((seq_w2_1 - 1ull) % SLOTS_ANEL_M5_E3);
        }
        lancar_hip_(preparar_X_m5_E3<1u>, dim3(32u, 1u), dim3(256u), st, false,
                    x0, px0, m0, 3072u,
                    static_cast<uint8_t*>(A_[0][s_w1_0].gpu),
                    static_cast<uint8_t*>(A_[0][s_w1_0].gpu),
                    static_cast<uint8_t*>(A_[0][s_w1_0].gpu),
                    static_cast<uint8_t*>(A_[0][s_w1_0].gpu),
                    &caixas_[s_w1_0], seq_w1_0, formas_[IDX_FORMA_K3072_N4096], formas_[IDX_FORMA_K3072_N4096],
                    d_erro_npu, PRAZO_CICLOS_GPU_M5_E3);
        lancar_hip_(preparar_X_m5_E3<1u>, dim3(32u, 1u), dim3(256u), st, true,
                    x1, px1, m1, 3072u,
                    static_cast<uint8_t*>(A_[0][s_w1_1].gpu),
                    static_cast<uint8_t*>(A_[0][s_w1_1].gpu),
                    static_cast<uint8_t*>(A_[0][s_w1_1].gpu),
                    static_cast<uint8_t*>(A_[0][s_w1_1].gpu),
                    &caixas_[s_w1_1], seq_w1_1, formas_[IDX_FORMA_K3072_N4096], formas_[IDX_FORMA_K3072_N4096],
                    d_erro_npu, PRAZO_CICLOS_GPU_M5_E3);
        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (falha_) std::rethrow_exception(falha_);
            if (abortado_.load(std::memory_order_acquire)) {
                throw std::runtime_error("SessaoNPUMistral5E3: session aborted before dual-wave MoE shared queue insertion");
            }
            fila_.push_back(ItemFilaM5E3{
                1u, {IDX_FORMA_K3072_N4096, IDX_FORMA_K3072_N4096, 0u, 0u},
                static_cast<uint8_t>(s_w1_0), static_cast<uint8_t>(s_w1_0), 1u,
                seq_w1_0, seq_w1_0, {B_moe_sh_w1_[mi].buffer.get(), nullptr, nullptr, nullptr},
                true, static_cast<uint8_t>(s_w2_0), seq_w2_0, mi, m0
            });
            fila_.push_back(ItemFilaM5E3{
                1u, {IDX_FORMA_K3072_N4096, IDX_FORMA_K3072_N4096, 0u, 0u},
                static_cast<uint8_t>(s_w1_1), static_cast<uint8_t>(s_w1_1), 1u,
                seq_w1_1, seq_w1_1, {B_moe_sh_w1_[mi].buffer.get(), nullptr, nullptr, nullptr},
                true, static_cast<uint8_t>(s_w2_1), seq_w2_1, mi, m1
            });
            fila_.push_back(ItemFilaM5E3{
                2u, {IDX_FORMA_K3072_N3072, IDX_FORMA_K1024_N3072, 0u, 0u},
                static_cast<uint8_t>(s_w2_0), static_cast<uint8_t>(s_w2_0), 1u,
                seq_w2_0, seq_w2_0, {B_moe_sh_w2_[mi][0].buffer.get(), B_moe_sh_w2_[mi][1].buffer.get(), nullptr, nullptr}
            });
            fila_.push_back(ItemFilaM5E3{
                2u, {IDX_FORMA_K3072_N3072, IDX_FORMA_K1024_N3072, 0u, 0u},
                static_cast<uint8_t>(s_w2_1), static_cast<uint8_t>(s_w2_1), 1u,
                seq_w2_1, seq_w2_1, {B_moe_sh_w2_[mi][0].buffer.get(), B_moe_sh_w2_[mi][1].buffer.get(), nullptr, nullptr}
            });
        }
        megakernel::prefill_denso::enviar_fluxo_sem_espera(st);
        cv_.notify_one();
        return {
            TicketNPUM5{s_w2_0, seq_w2_0, 2u, 3072u, esc_moe_sh_w2_[mi]},
            TicketNPUM5{s_w2_1, seq_w2_1, 2u, 3072u, esc_moe_sh_w2_[mi]}
        };
    }

    /**
     * Enfileira os primeiros `6.144` canais (`50%`) de `DENSA_PURA w1` (`(K = 3072, N = 6144)`, `1` run ERT).
     */
    TicketNPUM5 enfileirar_densa_w1_metade(uint32_t fi, const uint16_t* x_onda, uint32_t passo_x, uint32_t m_onda,
                                           hipStream_t st, uint32_t* d_erro_npu, bool ao_lado = false,
                                           bool despachar_fluxo = true) {
        return enfileirar_interno_<1u>(IDX_FORMA_K3072_N6144, IDX_FORMA_K3072_N6144, 3072u,
                                       B_densa_w1_[fi].buffer.get(), nullptr, nullptr, nullptr, esc_densa_w1_[fi],
                                       x_onda, passo_x, m_onda, st, d_erro_npu, ao_lado, despachar_fluxo);
    }

    /**
     * Enfileira os primeiros `1.024` canais de saída (`33,3%`) de `DENSA_PURA w2` (`(K = 12288 = 4 × 3072, N = 1024)`,
     * `4` runs ERT somados em FP32 = `0 ULP`).
     */
    TicketNPUM5 enfileirar_densa_w2_1024(uint32_t fi, const uint16_t* h_onda, uint32_t passo_x, uint32_t m_onda,
                                         hipStream_t st, uint32_t* d_erro_npu, bool ao_lado = false,
                                         bool despachar_fluxo = true) {
        if (fi >= uint32_t(dimensoes_mistral5::CAMADAS_DENSA)) {
            throw std::invalid_argument("SessaoNPUMistral5E3: invalid DENSA_PURA layer index in w2 enqueue");
        }
        return enfileirar_interno_<4u>(IDX_FORMA_K3072_N1024, IDX_FORMA_K3072_N1024, 12288u,
                                       B_densa_w2_[fi][0].buffer.get(), B_densa_w2_[fi][1].buffer.get(),
                                       B_densa_w2_[fi][2].buffer.get(), B_densa_w2_[fi][3].buffer.get(),
                                       esc_densa_w2_[fi], h_onda, passo_x, m_onda, st, d_erro_npu, ao_lado,
                                       despachar_fluxo);
    }

    /**
     * Despacha `consumir_npu_m5_E3` para um único tíquete já aguardado previamente por `aguardar_npu_m5_E3`.
     */
    template <megakernel::mistral5::SaidaGemmM5 SAIDA>
    void despachar_consumidor_interno_(const TicketNPUM5& tk, uint16_t* y_onda, uint32_t passo_y, uint32_t m_onda,
                                       hipStream_t st, uint32_t* d_erro_npu, bool ao_lado) {
        const auto* c0 = static_cast<const uint16_t*>(C_[0][tk.slot].gpu);
        const auto* c1 = static_cast<const uint16_t*>(C_[1][tk.slot].gpu);
        const auto* c2 = static_cast<const uint16_t*>(C_[2][tk.slot].gpu);
        const auto* c3 = static_cast<const uint16_t*>(C_[3][tk.slot].gpu);
        const dim3 grade_cons((tk.canais_npu > 6144u) ? 48u : 24u);
        if (tk.metades_k == 1u) {
            lancar_hip_(consumir_npu_m5_E3<1u, SAIDA>, grade_cons, dim3(256u), st, ao_lado,
                        c0, c0, c0, c0, &caixas_[tk.slot], tk.seq, m_onda, tk.canais_npu, tk.escala_int8,
                        y_onda, passo_y, d_erro_npu, PRAZO_CICLOS_GPU_M5_E3);
        } else if (tk.metades_k == 2u) {
            lancar_hip_(consumir_npu_m5_E3<2u, SAIDA>, grade_cons, dim3(256u), st, ao_lado,
                        c0, c1, c0, c0, &caixas_[tk.slot], tk.seq, m_onda, tk.canais_npu, tk.escala_int8,
                        y_onda, passo_y, d_erro_npu, PRAZO_CICLOS_GPU_M5_E3);
        } else if (tk.metades_k == 4u) {
            lancar_hip_(consumir_npu_m5_E3<4u, SAIDA>, grade_cons, dim3(256u), st, ao_lado,
                        c0, c1, c2, c3, &caixas_[tk.slot], tk.seq, m_onda, tk.canais_npu, tk.escala_int8,
                        y_onda, passo_y, d_erro_npu, PRAZO_CICLOS_GPU_M5_E3);
        } else {
            throw std::runtime_error("SessaoNPUMistral5E3: unsupported TicketNPUM5 metades_k in consumer dispatch");
        }
    }

    /**
     * Enfileira na GPU a espera de 1 onda sem LDS (`aguardar_npu_m5_E3`) seguida pelo consumo coalescido de `C`.
     */
    template <megakernel::mistral5::SaidaGemmM5 SAIDA>
    void consumir(const TicketNPUM5& tk, uint16_t* y_onda, uint32_t passo_y, uint32_t m_onda,
                  hipStream_t st, uint32_t* d_erro_npu, bool ao_lado = false) {
        lancar_hip_(aguardar_npu_m5_E3, dim3(1u), dim3(32u), st, ao_lado,
                    &caixas_[tk.slot], tk.seq, d_erro_npu, PRAZO_CICLOS_GPU_M5_E3);
        despachar_consumidor_interno_<SAIDA>(tk, y_onda, passo_y, m_onda, st, d_erro_npu, false);
    }

    /**
     * Consome simultaneamente dois tíquetes NPU com destinos BF16 disjuntos sem barreira intermediária de drenagem.
     */
    template <megakernel::mistral5::SaidaGemmM5 SAIDA>
    void consumir_par(const TicketNPUM5& tk0, uint16_t* y0, uint32_t passo_y0, uint32_t m0,
                      const TicketNPUM5& tk1, uint16_t* y1, uint32_t passo_y1, uint32_t m1,
                      hipStream_t st, uint32_t* d_erro_npu, bool ao_lado = false) {
        lancar_hip_(aguardar_npu_m5_E3, dim3(1u), dim3(32u), st, ao_lado,
                    &caixas_[tk0.slot], tk0.seq, d_erro_npu, PRAZO_CICLOS_GPU_M5_E3);
        lancar_hip_(aguardar_npu_m5_E3, dim3(1u), dim3(32u), st, true,
                    &caixas_[tk1.slot], tk1.seq, d_erro_npu, PRAZO_CICLOS_GPU_M5_E3);
        despachar_consumidor_interno_<SAIDA>(tk0, y0, passo_y0, m0, st, d_erro_npu, false);
        despachar_consumidor_interno_<SAIDA>(tk1, y1, passo_y1, m1, st, d_erro_npu, true);
    }

    /**
     * Aguarda a fila XRT ficar ociosa e relança qualquer exceção capturada pelo trabalhador.
     */
    void aguardar_ociosa() {
        std::unique_lock<std::mutex> lk(mutex_);
        if (!fila_.empty() && !em_execucao_ && falha_ == nullptr && !abortado_.load(std::memory_order_acquire)) {
            cv_.notify_one();
        }
        cv_.wait(lk, [&]() {
            return !em_execucao_ &&
                   (fila_.empty() || falha_ != nullptr || abortado_.load(std::memory_order_acquire));
        });
        if (falha_) std::rethrow_exception(falha_);
    }

    /**
     * Aborta operações pendentes em caso de falha na GPU para permitir fechamento ordenado do trabalhador.
     */
    void abortar() noexcept {
        abortado_.store(true, std::memory_order_release);
        ponte_sqrelu_.drenar_e_limpar();
        desbloquear_caixas_erro_();
        cv_.notify_all();
    }

    /**
     * Encerra a thread trabalhadora e a ponte AVX-512, comprova quiescência GPU e libera todos os BOs XRT e registros HIP.
     */
    void fechar() noexcept {
        if (fechada_) return;
        fechada_ = true;
        if (trabalhador_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mutex_);
                parar_ = true;
            }
            cv_.notify_all();
            try { trabalhador_.join(); } catch (...) {}
        }
        ponte_sqrelu_.fechar();
        (void)hipDeviceSynchronize();
        ativa_ = false;
        if (falha_fatal_xrt_.load(std::memory_order_acquire)) {
            std::fprintf(stderr, "SESSAO-E3-M5 desfecho=RETIDA_POR_FALHA_XRT\n");
            std::fflush(stderr);
            return;
        }
        for (auto& r : runs_) r.reset();
        for (auto& i : inst_bo_) i.reset();
        for (auto& g : B_gdp_in_) g.fechar();
        for (auto& g : B_gdp_in_extra_) g.fechar();
        for (auto& g : B_gdp_wo_) g.fechar();
        for (auto& d : B_dsa_wq_) d.fechar();
        for (auto& d : B_dsa_wo_) for (auto& h : d) h.fechar();
        for (auto& m : B_moe_sh_w1_) m.fechar();
        for (auto& v : esc_moe_sh_w1_host_) v.clear();
        for (auto& m : B_moe_sh_w2_) for (auto& h : m) h.fechar();
        for (auto& f : B_densa_w1_) f.fechar();
        for (auto& f : B_densa_w2_) for (auto& h : f) h.fechar();
        gdp_tem_moe_.fill(false);
        bytes_bo_total_ = 0ull;
        bytes_bo_b_zero_pin_ = 0ull;
        for (size_t h = 0u; h < MAX_FATIAS_K_M5_E3; ++h) {
            for (size_t s = 0u; s < SLOTS_ANEL_M5_E3; ++s) {
                A_[h][s].fechar();
                C_[h][s].fechar();
            }
        }
        if (caixas_) {
            (void)hipHostFree(caixas_);
            caixas_ = nullptr;
        }
        kernel_.reset();
        contexto_.reset();
        binario_.reset();
        dispositivo_.reset();
        std::fprintf(stderr, "SESSAO-E3-M5 desfecho=DESTRUIDA retidas=0 fatais=0\n");
        std::fflush(stderr);
    }
};

}  // namespace megakernel::mistral5::npu_e3
