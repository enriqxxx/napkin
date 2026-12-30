/**
 * Pipeline zero-drain na NPU XDNA 2 (`_lr_urtp`, fatias `K = 1536` residentes em MemTile com `0,00 ms` de troca de PDI)
 * para as projeções densas (`GDP w_in_proj`, `GDP wo`, `DSA wq`, `DSA wo`, `DENSA_PURA w1` e `MoE shared_w1`) dos
 * 44 blocos físicos do Mistral 5 Nano (`OCULTO = 3072`).
 *
 * Responsabilidades:
 * - carregar os 5 contratos universais `(M = 2048, K = 1536, N in {1024, 2048, 3072, 4096, 6144})` sobre um único
 *   `xrt::xclbin` e `xrt::hw_context` com pedido de `Turbo` na abertura (confirmação obrigatória no Windows);
 * - pré-formatar sem perda (`δ_W = 0`) na montagem da sessão os pesos `INT8PorCanal` (`Normal` e `gi = 0` em `--fast`)
 *   e `MXFP4Bloco32` (`--fast`) em BOs XRT `host_only` na RAM do sistema (`0 B` de VRAM extra retida);
 * - quantizar `1` (`K = 1536`), `2` (`K = 3072 = 2 × 1536`) ou `3` (`K = 4096 = 1536 + 1536 + 1024` com zero-pad)
 *   fatias de ativações BF16 na GPU para o anel coerente `A[0..2][12]` e publicar `seq_a_pronto` em escopo de sistema;
 * - drenar na thread persistente XRT uma janela deslizante contínua 2-profunda (`4` handles `xrt::run`) entre fatias e
 *   itens consecutivos e publicar `seq_c_pronto` e `seq_npu_a_livre`;
 * - somar as fatias `K = 1536` em FP32 na GPU a partir de leituras coalescidas de `512 B` no Infinity Fabric, aplicar
 *   escala INT8 opcional e epílogo (`GRAVAR`, `SQRELU` clamp `16,0` ou `SOMAR`) e liberar o slot do anel.
 *
 * @package megakernel.native.gfx1151.mistral5
 * @llmdoc NPU XDNA 2 obrigatória via XRT no Windows ou via amdxdna no Linux. Todos os
 *   kernels HIP compilam para `gfx1151` com `0 B/lane` de Scratch, VGPR e SGPR spill.
 */
#pragma once

#include "../npu_e3/cadeia_e3.hip.h"
#include "../npu_e3/metadados_e3.hip.h"
#include "../npu_e3/energia_maxima_e3.hip.h"
#include "../npu_e3/arbitro_npu_multiprocesso.h"
#include "../modelos/mistral5_nano.h"
#include "prefill_wmma_m5.h"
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
#include <immintrin.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace megakernel::mistral5::npu_e3 {

/** @llmdoc Linhas `M` de cada onda cedida à NPU XDNA 2 no prefill do Mistral 5 Nano. */
inline constexpr int M_BLOCO_M5_E3 = 2048;
/** @llmdoc Largura `K` de cada fatia residente em MemTile (`OCULTO = 3072 = 2 × 1536`; `GDP wo` tem `K = 1536` nativo). */
inline constexpr int K_FATIA_M5_E3 = 1536;
/** @llmdoc Capacidade máxima de colunas `N` de um slot do anel coerente `C[0..1]` (`N = 6144`). */
inline constexpr int N_MAX_SLOT_M5_E3 = 6144;
/** @llmdoc Capacidade máxima de colunas `N` da 3ª fatia `K` (`DSA wo` e `MoE shared_w2` têm `N <= 3072`). */
inline constexpr int N_MAX_SLOT_C2_M5_E3 = 3072;
/** @llmdoc Quantidade de slots no anel coerente `A/C` entre GPU e NPU XDNA 2. */
inline constexpr uint32_t SLOTS_ANEL_M5_E3 = 12u;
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
 * @llmdoc Carrega o slot do anel, o número de sequência monotônico, a quantidade de fatias `K = 1536` (`1` ou `2`),
 *   os canais `N` calculados e o ponteiro opcional de escalas FP32 (`nullptr` em matrizes `MXFP4Bloco32`).
 */
struct TicketNPUM5 {
    uint32_t slot = 0u;
    uint64_t seq = 0ull;
    uint32_t metades_k = 2u;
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
 * Formata sem perda (`δ_W = 0`) uma sub-matriz `[forma.colunas, 1536]` de `INT8PorCanal` linear `[N, k_fonte]`
 * diretamente na ordem física `bfp16ebs8` (`indice_B`) consumida pelo MemTile da NPU XDNA 2.
 *
 * @param pesos ponteiro GPU da matriz `int8_t[N * k_fonte]`
 * @param B_out buffer destino `bfp16ebs8` (`forma.colunas * (1536 / 8) * 9` bytes)
 * @param desl_linha primeira linha (canal de saída) a extrair de `pesos`
 * @param desl_k deslocamento na dimensão `K` (`0` ou `1536`)
 * @param k_fonte largura total `K` da matriz em `pesos` (`1536` ou `3072`)
 * @param forma geometria física validada do contrato `.e3`
 * @return void
 * @llmdoc Executado uma única vez na montagem da sessão E3 (`0 B/lane` spill).
 */
__global__ __launch_bounds__(256) inline void preparar_B_m5_int8_k1536_E3(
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
 * Formata sem perda (`δ_W = 0`) uma sub-matriz `[forma.colunas, 1536]` de `MXFP4Bloco32` linear (`[N, k_fonte/2]`
 * E2M1 + `[N, k_fonte/32]` UE8M0) em `bfp16ebs8` (`indice_B`), embutindo a escala UE8M0 no expoente compartilhado.
 *
 * @param dados_mxfp4 ponteiro GPU dos nibbles E2M1 empacotados `[N, k_fonte / 2]`
 * @param escalas_e8m0 ponteiro GPU das escalas UE8M0 `[N, k_fonte / 32]`
 * @param B_out buffer destino `bfp16ebs8` (`forma.colunas * (1536 / 8) * 9` bytes)
 * @param desl_linha primeira linha (canal de saída) a extrair
 * @param desl_k deslocamento na dimensão `K` (`0` ou `1536`, múltiplo de 32)
 * @param k_fonte largura total `K` da matriz (`1536` ou `3072`)
 * @param forma geometria física validada do contrato `.e3`
 * @return void
 * @llmdoc Todos os 16 produtos `E2M1 × 2^(E8M0 - 127)` possuem mantissa inteira exata em `bfp16ebs8` (`0 B/lane` spill).
 */
__global__ __launch_bounds__(256) inline void preparar_B_m5_mxfp4_k1536_E3(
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
 * Quantiza `1` (`K = 1536`), `2` (`K = 3072`) ou `3` (`K = 4096`, zero-pad em `[k_limite, 4608)`) fatias de `X` BF16
 * em `A[0..2][slot]` (`bfp16ebs8`, escritas coalescidas de `2.304 B` via LDS), respeitando contrapressão de
 * `seq_slot_livre` e `seq_npu_a_livre` e publicando `seq_a_pronto` em escopo de sistema.
 *
 * @tparam METADES_K quantidade de fatias `K = 1536` (`1`, `2` ou `3`)
 * @param X entrada BF16 `[m_real, passo_x]` alinhada a 16 B
 * @param passo_x elementos BF16 entre linhas consecutivas de `X`
 * @param m_real quantidade de tokens válidos na onda (`1 .. 2048`; linhas `[m_real, 2048)` recebem zero)
 * @param k_limite colunas `K` válidas em `X` (`1536`, `3072` ou `4096`; colunas `>= k_limite` recebem zero)
 * @param A_dst0 ponteiro GPU do BO `A[0][slot]`
 * @param A_dst1 ponteiro GPU do BO `A[1][slot]` (usado quando `METADES_K >= 2`)
 * @param A_dst2 ponteiro GPU do BO `A[2][slot]` (usado quando `METADES_K == 3`)
 * @param caixa caixa de sinalização coerente do `slot`
 * @param seq número de sequência monotônico do item (`>= 1`)
 * @param forma forma física `(M=2048, K=1536, ...)`
 * @param erro_npu latch de erro em memória mapeada
 * @param prazo_ciclos limite de espera em ciclos do contador constante da GPU
 * @return void
 * @llmdoc Grid: `(32, METADES_K)`, Block: `(256)`, `0 B/lane` spill. Em caso de falha/timeout anterior, a última CTA
 *   sinaliza `erro_preparo` e `seq_a_pronto = ~0ull` para desbloquear imediatamente o trabalhador host.
 */
template <uint32_t METADES_K>
__global__ __launch_bounds__(256) inline void preparar_X_k1536_m5_E3(
    const uint16_t* __restrict__ X,
    uint32_t passo_x,
    uint32_t m_real,
    uint32_t k_limite,
    uint8_t* __restrict__ A_dst0,
    uint8_t* __restrict__ A_dst1,
    uint8_t* __restrict__ A_dst2,
    CaixaSinalM5E3* __restrict__ caixa,
    uint64_t seq,
    cadeia_NPU_E3::Forma forma,
    uint32_t* __restrict__ erro_npu,
    uint64_t prazo_ciclos
) {
    using VecU4M5 = uint32_t __attribute__((ext_vector_type(4)));
    constexpr uint32_t ONDAS_CTA = 8u;
    __shared__ alignas(16) uint8_t lds_onda_all[ONDAS_CTA][576];
    __shared__ uint32_t lds_erro;
    __shared__ uint32_t lds_ok;

    if (threadIdx.x == 0u) {
        lds_erro = 0u;
        uint32_t ok = (*erro_npu == 0u) ? 1u : 0u;
        if (ok && seq > SLOTS_ANEL_M5_E3) {
            const uint64_t alvo = seq - SLOTS_ANEL_M5_E3;
            const uint64_t t0 = __builtin_readsteadycounter();
            uint64_t livre = __scoped_atomic_load_n(&caixa->seq_slot_livre, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            uint64_t a_liv = __scoped_atomic_load_n(&caixa->seq_npu_a_livre, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            while (livre < alvo || a_liv < alvo) {
                if (__builtin_readsteadycounter() - t0 > prazo_ciclos) {
                    ok = 0u;
                    break;
                }
                __builtin_amdgcn_s_sleep(8);
                livre = __scoped_atomic_load_n(&caixa->seq_slot_livre, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
                a_liv = __scoped_atomic_load_n(&caixa->seq_npu_a_livre, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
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
    const uint32_t base_k_metade = metade_k * uint32_t(K_FATIA_M5_E3);
    const uint16_t* X_m = X + static_cast<size_t>(base_k_metade);
    uint8_t* A_dst = (metade_k == 0u) ? A_dst0 : ((metade_k == 1u) ? A_dst1 : A_dst2);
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
    if (threadIdx.x == 0u && *erro_npu == 0u) {
        const uint64_t t0 = __builtin_readsteadycounter();
        uint64_t lido = __scoped_atomic_load_n(&caixa->seq_c_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        while (lido < seq) {
            if (__builtin_readsteadycounter() - t0 > prazo_ciclos) break;
            __builtin_amdgcn_s_sleep(63);
            lido = __scoped_atomic_load_n(&caixa->seq_c_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        }
        const uint32_t ep = __scoped_atomic_load_n(&caixa->erro_preparo, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        const uint32_t en = __scoped_atomic_load_n(&caixa->erro_npu, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        if (lido < seq || lido == ~uint64_t(0) || ep != 0u || en != 0u) {
            atomicOr(erro_npu, ERRO_NPU_M5_FALHOU);
        }
    }
}

/**
 * Aguarda `seq_c_pronto`, lê `C[0..METADES_K-1][slot]` em rajadas coalescidas de `512 B` por onda no Infinity Fabric,
 * soma as fatias `K = 1536` em FP32, multiplica `escala_int8` (quando presente), aplica `GRAVAR`, `SQRELU` (`clamp 16,0`)
 * ou `SOMAR` e grava linhas BF16 coalescidas (`uint4` = 8 BF16) com `passo_y` arbitrário, liberando o slot do anel.
 *
 * @tparam METADES_K quantidade de fatias `K = 1536` a somar (`1`, `2` ou `3`)
 * @tparam SAIDA modo de epílogo (`SaidaGemmM5::GRAVAR`, `SQRELU` ou `SOMAR`)
 * @param c_src0 ponteiro GPU de `C[0][slot]`
 * @param c_src1 ponteiro GPU de `C[1][slot]` (usado quando `METADES_K >= 2`)
 * @param c_src2 ponteiro GPU de `C2_[slot]` (usado quando `METADES_K == 3`)
 * @param caixa caixa de sinalização coerente do `slot`
 * @param seq número de sequência monotônico esperado
 * @param m_real quantidade de tokens válidos na onda (`1 .. 2048`)
 * @param canais_npu largura `N` calculada pela NPU (`1024, 2048, 3072, 4096` ou `6144`)
 * @param escala_int8 ponteiro GPU `float[canais_npu]` para matrizes `INT8PorCanal`, ou `nullptr` em `MXFP4Bloco32`
 * @param saida_bf16 destino `[m_real, passo_y]` BF16 alinhado a 16 B
 * @param passo_y elementos BF16 entre linhas consecutivas de `saida_bf16`
 * @param erro_npu latch de erro em memória mapeada
 * @param prazo_ciclos limite de espera em ciclos do contador constante da GPU
 * @return void
 * @llmdoc Grid: `(24)`, Block: `(256)` (`8` ondas/CTA), `0 B/lane` spill.
 */
template <uint32_t METADES_K, megakernel::mistral5::SaidaGemmM5 SAIDA>
__global__ __launch_bounds__(256) inline void consumir_npu_m5_E3(
    const uint16_t* __restrict__ c_src0,
    const uint16_t* __restrict__ c_src1,
    const uint16_t* __restrict__ c_src2,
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
    constexpr uint32_t ONDAS_CTA = 8u;
    __shared__ uint16_t lds[ONDAS_CTA][8][36];
    __shared__ uint32_t lds_ok;

    if (threadIdx.x == 0u) {
        uint32_t ok = (*erro_npu == 0u) ? 1u : 0u;
        if (ok) {
            const uint64_t t0 = __builtin_readsteadycounter();
            uint64_t lido = __scoped_atomic_load_n(&caixa->seq_c_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            while (lido < seq) {
                if (__builtin_readsteadycounter() - t0 > prazo_ciclos) break;
                __builtin_amdgcn_s_sleep(8);
                lido = __scoped_atomic_load_n(&caixa->seq_c_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            }
            const uint32_t ep = __scoped_atomic_load_n(&caixa->erro_preparo, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            const uint32_t en = __scoped_atomic_load_n(&caixa->erro_npu, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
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

        auto carregar_quad = [&](size_t q_idx, uint4& raw0, uint4& raw1, uint4& raw2,
                                 uint32_t& b8_out, uint32_t& qg_out) __attribute__((always_inline)) {
            const uint32_t b8_l = static_cast<uint32_t>(q_idx / quad_grupos);
            const uint32_t qg_l = static_cast<uint32_t>(q_idx % quad_grupos);
            b8_out = b8_l;
            qg_out = qg_l;
            const size_t off_c = (static_cast<size_t>(b8_l) * grupos_canais + static_cast<size_t>(qg_l) * 4u) * 64u +
                                 static_cast<size_t>(lane) * 8u;
            const VecU4M5 v0 = __builtin_nontemporal_load(reinterpret_cast<const VecU4M5*>(c_src0 + off_c));
            raw0 = make_uint4(v0[0], v0[1], v0[2], v0[3]);
            if constexpr (METADES_K >= 2u) {
                const VecU4M5 v1 = __builtin_nontemporal_load(reinterpret_cast<const VecU4M5*>(c_src1 + off_c));
                raw1 = make_uint4(v1[0], v1[1], v1[2], v1[3]);
            }
            if constexpr (METADES_K == 3u) {
                const VecU4M5 v2 = __builtin_nontemporal_load(reinterpret_cast<const VecU4M5*>(c_src2 + off_c));
                raw2 = make_uint4(v2[0], v2[1], v2[2], v2[3]);
            }
        };

        uint4 raw0_cur = make_uint4(0u, 0u, 0u, 0u);
        uint4 raw1_cur = make_uint4(0u, 0u, 0u, 0u);
        uint4 raw2_cur = make_uint4(0u, 0u, 0u, 0u);
        uint32_t b8_cur = 0u;
        uint32_t qg_cur = 0u;
        if (quad_ini < total_quads) {
            carregar_quad(quad_ini, raw0_cur, raw1_cur, raw2_cur, b8_cur, qg_cur);
        }

        for (size_t quad = quad_ini; quad < total_quads; quad += passo_q) {
            const size_t quad_prox = quad + passo_q;
            uint4 raw0_prox = make_uint4(0u, 0u, 0u, 0u);
            uint4 raw1_prox = make_uint4(0u, 0u, 0u, 0u);
            uint4 raw2_prox = make_uint4(0u, 0u, 0u, 0u);
            uint32_t b8_prox = 0u;
            uint32_t qg_prox = 0u;
            if (quad_prox < total_quads) {
                carregar_quad(quad_prox, raw0_prox, raw1_prox, raw2_prox, b8_prox, qg_prox);
            }

            {
                #pragma clang fp contract(off)
                float vals[8];
                cadeia_NPU_E3::desempacotar_C_u4_em_f32(raw0_cur, vals);
                if constexpr (METADES_K >= 2u) {
                    float vals1[8];
                    cadeia_NPU_E3::desempacotar_C_u4_em_f32(raw1_cur, vals1);
                    #pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) vals[i] += vals1[i];
                }
                if constexpr (METADES_K == 3u) {
                    float vals2[8];
                    cadeia_NPU_E3::desempacotar_C_u4_em_f32(raw2_cur, vals2);
                    #pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) vals[i] += vals2[i];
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
            raw2_cur = raw2_prox;
            b8_cur = b8_prox;
            qg_cur = qg_prox;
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

/**
 * Sessão persistente XRT + HIP da NPU XDNA 2 para o prefill zero-drain dos 44 blocos físicos do Mistral 5 Nano.
 *
 * @llmdoc Carrega o `xclbin` universal `K = 1536` uma única vez, pré-formata os bancos `B` em RAM `host_only` (`0 B` de
 *   VRAM extra) e opera uma fila FIFO assíncrona em thread dedicada sem `hipEventSynchronize` por camada. No
 *   encerramento, exige drenagem explícita da fila XRT e `hipDeviceSynchronize` antes de desregistrar os BOs mapeados.
 */
class SessaoNPUMistral5E3 final {
    static constexpr size_t NUM_FORMAS = 5u;
    static constexpr std::array<int, NUM_FORMAS> CANAIS_FORMAS = {1024, 2048, 3072, 4096, 6144};

    struct ItemFilaM5E3 {
        uint8_t metades_k = 2u;
        uint8_t idx_forma = 0u;
        uint8_t slot_a = 0u;
        uint8_t slot_c = 0u;
        uint8_t ultimo_leitor_a = 1u;
        uint64_t seq_a = 0ull;
        uint64_t seq_c = 0ull;
        std::array<xrt::bo*, 3> b{nullptr, nullptr, nullptr};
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

    std::array<std::array<BufferMapeadoM5E3, SLOTS_ANEL_M5_E3>, 3> A_{};
    std::array<std::array<BufferMapeadoM5E3, SLOTS_ANEL_M5_E3>, 2> C_{};
    std::array<BufferMapeadoM5E3, SLOTS_ANEL_M5_E3> C2_{};
    CaixaSinalM5E3* caixas_ = nullptr;

    // Bancos `B` imutáveis em RAM `host_only` (`0 B` de VRAM extra):
    std::array<std::array<std::array<std::unique_ptr<xrt::bo>, 2>, 2>, dimensoes_mistral5::CAMADAS_GDP> B_gdp_in_{};
    std::array<const float*, dimensoes_mistral5::CAMADAS_GDP> esc_gdp_in_{};
    std::array<std::unique_ptr<xrt::bo>, dimensoes_mistral5::CAMADAS_GDP> B_gdp_wo_{};
    std::array<const float*, dimensoes_mistral5::CAMADAS_GDP> esc_gdp_wo_{};
    std::array<std::array<std::unique_ptr<xrt::bo>, 2>, dimensoes_mistral5::CAMADAS_DSA> B_dsa_wq_{};
    std::array<const float*, dimensoes_mistral5::CAMADAS_DSA> esc_dsa_wq_{};
    std::array<std::array<std::unique_ptr<xrt::bo>, 3>, dimensoes_mistral5::CAMADAS_DSA> B_dsa_wo_{};
    std::array<const float*, dimensoes_mistral5::CAMADAS_DSA> esc_dsa_wo_{};
    std::array<std::array<std::unique_ptr<xrt::bo>, 2>, dimensoes_mistral5::CAMADAS_MOE> B_moe_sh_w1_{};
    std::array<const float*, dimensoes_mistral5::CAMADAS_MOE> esc_moe_sh_w1_{};
    std::array<std::array<std::unique_ptr<xrt::bo>, 2>, dimensoes_mistral5::CAMADAS_DENSA> B_densa_w1_{};
    std::array<const float*, dimensoes_mistral5::CAMADAS_DENSA> esc_densa_w1_{};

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
     * Converte quantidade de canais `N` no índice correspondente de `CANAIS_FORMAS`.
     *
     * @param canais largura `N` (`1024, 2048, 3072, 4096` ou `6144`)
     * @return uint8_t índice `0..4`
     * @throws std::invalid_argument se `canais` não pertencer ao conjunto universal
     */
    static uint8_t indice_forma_por_canais(uint32_t canais) {
        for (size_t i = 0u; i < NUM_FORMAS; ++i) {
            if (uint32_t(CANAIS_FORMAS[i]) == canais) return static_cast<uint8_t>(i);
        }
        throw std::invalid_argument("SessaoNPUMistral5E3: unsupported NPU channel width: " + std::to_string(canais));
    }

    /**
     * Lança um kernel HIP com ou sem `hipExtAnyOrderLaunch`.
     *
     * @tparam P tipos dos parâmetros do kernel
     * @param kernel ponteiro para a função `__global__`
     * @param grade dimensões da grade de CTAs
     * @param grupo dimensões do bloco de threads
     * @param st stream HIP alvo
     * @param ao_lado verdadeiro para omitir a barreira de pacote anterior (`hipExtAnyOrderLaunch`)
     * @param args argumentos passados por valor
     * @return void
     * @throws std::runtime_error se `hipExtLaunchKernel` falhar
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
     *
     * @return void
     */
    void desbloquear_caixas_erro_() noexcept {
        if (!caixas_) return;
        for (uint32_t s = 0u; s < SLOTS_ANEL_M5_E3; ++s) {
            __atomic_store_n(&caixas_[s].erro_npu, 1u, __ATOMIC_RELAXED);
            __atomic_store_n(&caixas_[s].seq_c_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
            __atomic_store_n(&caixas_[s].seq_slot_livre, ~uint64_t(0) >> 1, __ATOMIC_RELEASE);
            __atomic_store_n(&caixas_[s].seq_npu_a_livre, ~uint64_t(0) >> 1, __ATOMIC_RELEASE);
        }
    }

    /**
     * Registra falha assíncrona do trabalhador XRT e acorda eventuais consumidores bloqueados na GPU.
     *
     * @param ex exceção capturada
     * @param fatal_xrt verdadeiro quando a falha ocorreu dentro do driver/ERT XRT (exige retenção segura)
     * @return void
     */
    void registrar_falha_trabalhador_(std::exception_ptr ex, bool fatal_xrt) noexcept {
        if (fatal_xrt) falha_fatal_xrt_.store(true, std::memory_order_release);
        abortado_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (!falha_) falha_ = ex;
        }
        desbloquear_caixas_erro_();
    }

    /**
     * Executa o laço FIFO zero-drain da thread persistente XRT em janela deslizante ERT 2-profunda contínua entre
     * fatias `K` e itens consecutivos sem esvaziar a fila de hardware do XDNA 2.
     *
     * @return void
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
            if (pa < it.seq_a) return false;
            if (it.seq_c > SLOTS_ANEL_M5_E3) {
                const uint64_t liv = __atomic_load_n(&caixas_[it.slot_c].seq_slot_livre, __ATOMIC_ACQUIRE);
                if (liv < it.seq_c - SLOTS_ANEL_M5_E3) return false;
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
                __atomic_store_n(&caixas_[ev.slot_c].seq_c_pronto, ev.seq_c, __ATOMIC_RELEASE);
            }
        };

        for (;;) {
            bool fatal_xrt = false;
            try {
                while (n_voo < 2u && !abortado_.load(std::memory_order_acquire)) {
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
                                throw std::runtime_error("SessaoNPUMistral5E3: host timeout waiting for GPU seq_a_pronto/slot");
                            }
                            _mm_pause();
                        }
                        if (abortado_.load(std::memory_order_acquire)) break;
                        const uint64_t pa = __atomic_load_n(&caixas_[atual.slot_a].seq_a_pronto, __ATOMIC_ACQUIRE);
                        if (pa == ~uint64_t(0) || __atomic_load_n(&caixas_[atual.slot_a].erro_preparo, __ATOMIC_RELAXED) != 0u) {
                            throw std::runtime_error("SessaoNPUMistral5E3: GPU activation quantization failed");
                        }
                    }

                    fatal_xrt = true;
                    const uint32_t r = (cursor_run++) & 3u;
                    auto& cmd = *runs_[r];
                    auto& bo_a = *A_[prox_h][atual.slot_a].buffer;
                    auto& bo_c = (prox_h == 2u) ? *C2_[atual.slot_c].buffer : *C_[prox_h][atual.slot_c].buffer;
                    cmd.set_arg(1, *inst_bo_[atual.idx_forma]);
                    cmd.set_arg(2, ninstr_[atual.idx_forma]);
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
                        r, atual.slot_a, atual.slot_c, atual.ultimo_leitor_a, atual.seq_a, atual.seq_c, fim
                    };
                    ++n_voo;
                    if (fim) tem_atual = false;
                }

                if (n_voo > 0u) {
                    fatal_xrt = true;
                    retirar_mais_antigo();
                } else if (abortado_.load(std::memory_order_acquire)) {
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

    /** Pedido de pré-formatação em lote de uma fatia `[n_canais, 1536]` para BO XRT `host_only` na montagem. */
    struct PedidoFormatarBM5 {
        std::unique_ptr<xrt::bo>* destino = nullptr;
        const megakernel::host_win::mistral5::MatrizDensaGPU* matriz = nullptr;
        uint32_t desl_linha = 0u;
        uint32_t n_canais = 0u;
        uint32_t desl_k = 0u;
    };

    /**
     * Pré-formata em lotes paralelos de até `2 * SLOTS_ANEL_M5_E3` (`24`) fatias `[n_canais, 1536]` usando os buffers já
     * mapeados `C_[0..1][0..SLOTS_ANEL_M5_E3-1]` (`0 B` de `hipMalloc` extra e `1` única sincronização WDDM por lote de 24),
     * copiando e sincronizando cada fatia para seu BO XRT `host_only`.
     *
     * @param pedidos lista completa das fatias `B` dos 44 blocos físicos
     * @param grp_b `group_id(4)` do kernel XRT
     * @param st_fmt stream HIP temporário de montagem
     * @return void
     */
    void formatar_lote_b_(const std::vector<PedidoFormatarBM5>& pedidos, int grp_b, hipStream_t st_fmt) {
        using megakernel::host_win::mistral5::FormatoMatrizDensa;
        constexpr size_t LOTE_STAGING = 2u * size_t(SLOTS_ANEL_M5_E3);
        for (size_t ini = 0u; ini < pedidos.size(); ini += LOTE_STAGING) {
            const size_t fim = std::min(pedidos.size(), ini + LOTE_STAGING);
            for (size_t j = ini; j < fim; ++j) {
                const auto& p = pedidos[j];
                const auto& m = *p.matriz;
                const uint8_t idx_f = indice_forma_por_canais(p.n_canais);
                const auto& forma = formas_[idx_f];
                const size_t bytes_b = static_cast<size_t>(forma.colunas) * static_cast<size_t>(forma.reducao / 8) * 9u;
                const size_t idx_buf = j - ini;
                const BufferMapeadoM5E3& stg = C_[idx_buf / SLOTS_ANEL_M5_E3][idx_buf % SLOTS_ANEL_M5_E3];
                if (bytes_b > stg.capacidade) {
                    throw std::runtime_error("SessaoNPUMistral5E3: C_ staging buffer smaller than formatted B slice");
                }
                auto* stage_gpu = static_cast<uint8_t*>(stg.gpu);
                const bool ao_lado = (j > ini);
                if (m.formato == FormatoMatrizDensa::INT8PorCanal) {
                    lancar_hip_(preparar_B_m5_int8_k1536_E3, dim3(256u), dim3(256u), st_fmt, ao_lado,
                                reinterpret_cast<const int8_t*>(m.dados), stage_gpu,
                                p.desl_linha, p.desl_k, m.colunas, forma);
                } else if (m.formato == FormatoMatrizDensa::MXFP4Bloco32) {
                    lancar_hip_(preparar_B_m5_mxfp4_k1536_E3, dim3(256u), dim3(256u), st_fmt, ao_lado,
                                m.dados, m.escalas_e8m0, stage_gpu,
                                p.desl_linha, p.desl_k, m.colunas, forma);
                } else {
                    throw std::runtime_error("SessaoNPUMistral5E3: unknown MatrizDensaGPU format during B assembly");
                }
            }
            if (hipStreamSynchronize(st_fmt) != hipSuccess) {
                throw std::runtime_error("SessaoNPUMistral5E3: GPU B batch formatting synchronization failed");
            }
            for (size_t j = ini; j < fim; ++j) {
                const auto& p = pedidos[j];
                const uint8_t idx_f = indice_forma_por_canais(p.n_canais);
                const auto& forma = formas_[idx_f];
                const size_t bytes_b = static_cast<size_t>(forma.colunas) * static_cast<size_t>(forma.reducao / 8) * 9u;
                const size_t cap_b = ((bytes_b + 65535u) / 65536u) * 65536u;
                const size_t idx_buf = j - ini;
                const BufferMapeadoM5E3& stg = C_[idx_buf / SLOTS_ANEL_M5_E3][idx_buf % SLOTS_ANEL_M5_E3];
                auto bo = std::make_unique<xrt::bo>(*dispositivo_, cap_b, xrt::bo::flags::host_only, grp_b);
                void* dst = bo->map<void*>();
                if (!dst) throw std::runtime_error("SessaoNPUMistral5E3: failed to map B host_only BO");
                std::memcpy(dst, stg.host, bytes_b);
                if (cap_b > bytes_b) std::memset(static_cast<uint8_t*>(dst) + bytes_b, 0, cap_b - bytes_b);
                bo->sync(XCL_BO_SYNC_BO_TO_DEVICE, cap_b, 0u);
                *p.destino = std::move(bo);
            }
        }
        for (size_t h = 0u; h < 2u; ++h) {
            for (size_t s = 0u; s < SLOTS_ANEL_M5_E3; ++s) {
                std::memset(C_[h][s].host, 0, C_[h][s].capacidade);
            }
        }
    }

    /**
     * Enfileira um item de `1`, `2` ou `3` fatias `K = 1536` no stream GPU e na fila FIFO do trabalhador XRT.
     *
     * @tparam METADES_K `1`, `2` ou `3`
     * @param idx_forma índice `0..4` da forma em `formas_`
     * @param k_limite colunas `K` válidas em `x_onda` (`1536`, `3072` ou `4096`)
     * @param b0 BO `B` da primeira fatia `K = 1536`
     * @param b1 BO `B` da segunda fatia `K = 1536` (`nullptr` quando `METADES_K == 1`)
     * @param b2 BO `B` da terceira fatia `K = 1536` (`nullptr` quando `METADES_K <= 2`)
     * @param escala_int8 ponteiro GPU das escalas FP32 (`nullptr` em MXFP4)
     * @param x_onda entrada BF16 `[m_onda, passo_x]`
     * @param passo_x BF16 entre linhas de `x_onda`
     * @param m_onda tokens válidos na onda (`1 .. 2048`)
     * @param st stream HIP onde `preparar_X` será lançado
     * @param d_erro_npu latch de erro em memória mapeada
     * @param ao_lado verdadeiro para `hipExtAnyOrderLaunch`
     * @return TicketNPUM5 tíquete para `consumir`
     */
    template <uint32_t METADES_K>
    TicketNPUM5 enfileirar_interno_(uint8_t idx_forma, uint32_t k_limite,
                                    xrt::bo* b0, xrt::bo* b1, xrt::bo* b2, const float* escala_int8,
                                    const uint16_t* x_onda, uint32_t passo_x, uint32_t m_onda,
                                    hipStream_t st, uint32_t* d_erro_npu, bool ao_lado) {
        static_assert(METADES_K >= 1u && METADES_K <= 3u);
        if (!ativa_ || m_onda == 0u || m_onda > uint32_t(M_BLOCO_M5_E3)) {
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
        lancar_hip_(preparar_X_k1536_m5_E3<METADES_K>, dim3(32u, METADES_K), dim3(256u), st, ao_lado,
                    x_onda, passo_x, m_onda, k_limite,
                    static_cast<uint8_t*>(A_[0][slot].gpu),
                    static_cast<uint8_t*>(METADES_K >= 2u ? A_[1][slot].gpu : A_[0][slot].gpu),
                    static_cast<uint8_t*>(METADES_K == 3u ? A_[2][slot].gpu : A_[0][slot].gpu),
                    &caixas_[slot], seq, formas_[idx_forma], d_erro_npu, PRAZO_CICLOS_GPU_M5_E3);
        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (falha_) std::rethrow_exception(falha_);
            if (abortado_.load(std::memory_order_acquire)) {
                throw std::runtime_error("SessaoNPUMistral5E3: session aborted before queue insertion");
            }
            fila_.push_back(ItemFilaM5E3{
                static_cast<uint8_t>(METADES_K), idx_forma,
                static_cast<uint8_t>(slot), static_cast<uint8_t>(slot), 1u,
                seq, seq, {b0, b1, b2}
            });
        }
        cv_.notify_one();
        return TicketNPUM5{slot, seq, METADES_K, static_cast<uint32_t>(CANAIS_FORMAS[idx_forma]), escala_int8};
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
     * Monta o contexto XRT universal `K = 1536`, confirma modo `Turbo` na NPU, aloca o anel `A/C` e pré-formata todos
     * os pesos cedidos dos 44 blocos físicos em RAM `host_only`.
     *
     * @param pasta_npu diretório contendo `densa_M2048_K1536_N{1024..6144}_lr_urtp.e3`
     * @param pesos pesos residentes na GPU do Mistral 5 Nano
     * @return void
     * @throws std::exception em qualquer ausência de artefato, divergência de `.xclbin` ou erro XRT/HIP
     */
    void montar(const std::filesystem::path& pasta_npu, const megakernel::host_win::mistral5::PesosMistral5GPU& pesos,
                bool modo_eco = false) {
        using megakernel::host_win::mistral5::FormatoMatrizDensa;
        if (ativa_) return;
        const auto t_ini = std::chrono::steady_clock::now();

        std::array<cadeia_NPU_E3::ArtefatoE3, NUM_FORMAS> arts{};
        for (size_t i = 0u; i < NUM_FORMAS; ++i) {
            const std::string nome = "densa_M2048_K1536_N" + std::to_string(CANAIS_FORMAS[i]) + "_lr_urtp.e3";
            arts[i] = cadeia_NPU_E3::carregar_artefato_E3(pasta_npu / nome);
            if (arts[i].forma.linhas != M_BLOCO_M5_E3 || arts[i].forma.reducao != K_FATIA_M5_E3 ||
                arts[i].forma.colunas != CANAIS_FORMAS[i] || arts[i].forma.colunas_unidade != 128) {
                throw std::runtime_error("SessaoNPUMistral5E3: unexpected shape in " + nome);
            }
            if (arts[i].instrucoes.empty() || (arts[i].instrucoes.size() % 4u) != 0u) {
                throw std::runtime_error("SessaoNPUMistral5E3: invalid instruction buffer in " + nome);
            }
            formas_[i] = arts[i].forma;
        }
        const auto& bin_ref = arts[NUM_FORMAS - 1u].binario;
        for (size_t i = 0u; i + 1u < NUM_FORMAS; ++i) {
            if (arts[i].binario != bin_ref) {
                throw std::runtime_error("SessaoNPUMistral5E3: all K=1536 .e3 contracts must share the exact universal .xclbin");
            }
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

        const size_t bytes_a = static_cast<size_t>(M_BLOCO_M5_E3) * static_cast<size_t>(K_FATIA_M5_E3 / 8) * 9u;
        const size_t bytes_c = static_cast<size_t>(M_BLOCO_M5_E3) * static_cast<size_t>(N_MAX_SLOT_M5_E3) * sizeof(uint16_t);
        const size_t bytes_c2 = static_cast<size_t>(M_BLOCO_M5_E3) * static_cast<size_t>(N_MAX_SLOT_C2_M5_E3) * sizeof(uint16_t);
        for (size_t h = 0u; h < 3u; ++h) {
            for (size_t s = 0u; s < SLOTS_ANEL_M5_E3; ++s) {
                A_[h][s].montar(*dispositivo_, grp_a, bytes_a);
            }
        }
        for (size_t h = 0u; h < 2u; ++h) {
            for (size_t s = 0u; s < SLOTS_ANEL_M5_E3; ++s) {
                C_[h][s].montar(*dispositivo_, grp_c, bytes_c);
            }
        }
        for (size_t s = 0u; s < SLOTS_ANEL_M5_E3; ++s) {
            C2_[s].montar(*dispositivo_, grp_c, bytes_c2);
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

        // Descobre quais índices GDP pertencem a blocos `GDP_MOE` (2 faixas de 6144 ch) vs `GDP_PURO` (1 faixa de 6144 ch).
        std::array<bool, dimensoes_mistral5::CAMADAS_GDP> gdp_tem_moe{};
        for (int b = 0; b < dimensoes_mistral5::CAMADAS_FISICAS; ++b) {
            const auto& d = dimensoes_mistral5::BLOCOS_FISICOS[b];
            if (d.indice_gdp >= 0 && d.indice_moe >= 0) {
                gdp_tem_moe[size_t(d.indice_gdp)] = true;
            }
        }

        std::vector<PedidoFormatarBM5> pedidos_b;
        pedidos_b.reserve(224u);
        for (uint32_t gi = 0u; gi < uint32_t(dimensoes_mistral5::CAMADAS_GDP); ++gi) {
            const auto& g = pesos.gdp[gi];
            esc_gdp_in_[gi] = (g.w_in_proj.formato == FormatoMatrizDensa::INT8PorCanal) ? g.w_in_proj.escalas_f32 : nullptr;
            const uint32_t n_faixas_6k = gdp_tem_moe[gi] ? 2u : 1u;
            for (uint32_t fx = 0u; fx < n_faixas_6k; ++fx) {
                for (uint32_t h = 0u; h < 2u; ++h) {
                    pedidos_b.push_back({&B_gdp_in_[gi][fx][h], &g.w_in_proj, fx * 6144u, 6144u, h * 1536u});
                }
            }
            esc_gdp_wo_[gi] = (g.wo.formato == FormatoMatrizDensa::INT8PorCanal) ? g.wo.escalas_f32 : nullptr;
            pedidos_b.push_back({&B_gdp_wo_[gi], &g.wo, 0u, 3072u, 0u});
        }
        for (uint32_t di = 0u; di < uint32_t(dimensoes_mistral5::CAMADAS_DSA); ++di) {
            const auto& d = pesos.dsa[di];
            esc_dsa_wq_[di] = (d.wq.formato == FormatoMatrizDensa::INT8PorCanal) ? d.wq.escalas_f32 : nullptr;
            for (uint32_t h = 0u; h < 2u; ++h) {
                pedidos_b.push_back({&B_dsa_wq_[di][h], &d.wq, 0u, 4096u, h * 1536u});
            }
            esc_dsa_wo_[di] = (d.wo.formato == FormatoMatrizDensa::INT8PorCanal) ? d.wo.escalas_f32 : nullptr;
            for (uint32_t h = 0u; h < 3u; ++h) {
                pedidos_b.push_back({&B_dsa_wo_[di][h], &d.wo, 0u, 3072u, h * 1536u});
            }
        }
        for (uint32_t mi = 0u; mi < uint32_t(dimensoes_mistral5::CAMADAS_MOE); ++mi) {
            const auto& bm = pesos.moe[mi];
            esc_moe_sh_w1_[mi] = (bm.shared_w1.formato == FormatoMatrizDensa::INT8PorCanal) ? bm.shared_w1.escalas_f32 : nullptr;
            for (uint32_t h = 0u; h < 2u; ++h) {
                pedidos_b.push_back({&B_moe_sh_w1_[mi][h], &bm.shared_w1, 0u, 4096u, h * 1536u});
            }
        }
        for (uint32_t fi = 0u; fi < uint32_t(dimensoes_mistral5::CAMADAS_DENSA); ++fi) {
            const auto& f = pesos.densa[fi];
            esc_densa_w1_[fi] = (f.w1.formato == FormatoMatrizDensa::INT8PorCanal) ? f.w1.escalas_f32 : nullptr;
            for (uint32_t h = 0u; h < 2u; ++h) {
                pedidos_b.push_back({&B_densa_w1_[fi][h], &f.w1, 0u, 4096u, h * 1536u});
            }
        }
        formatar_lote_b_(pedidos_b, grp_b, st_fmt);

        parar_ = false;
        em_execucao_ = false;
        abortado_.store(false, std::memory_order_release);
        falha_fatal_xrt_.store(false, std::memory_order_release);
        falha_ = nullptr;
        seq_emitida_ = 0ull;
        trabalhador_ = std::thread(&SessaoNPUMistral5E3::laco_trabalhador_, this);
        ativa_ = true;

        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ini).count();
        std::fprintf(stderr, "NPU_M5_E3 montada formas=5 k_fatia=1536 slots=%u ms=%.1f\n", SLOTS_ANEL_M5_E3, ms);
        std::fflush(stderr);
    }

    /**
     * Enfileira os primeiros `canais_npu` (`3072`, `4096` ou `6144`) de uma faixa de `GDP w_in_proj` pelo prefixo físico de `indice_B`.
     *
     * @param gi índice GDP (`0..31`)
     * @param faixa_6144 índice da faixa (`0` ou `1`)
     * @param x_onda entrada `x_norm` da onda `[m_onda, passo_x]`
     * @param passo_x BF16 entre linhas de `x_onda`
     * @param m_onda tokens na onda (`1..2048`)
     * @param st stream HIP
     * @param d_erro_npu latch de erro GPU
     * @param ao_lado verdadeiro para `hipExtAnyOrderLaunch`
     * @param canais_npu largura `N` (`3072`, `4096` ou `6144`)
     * @return TicketNPUM5 tíquete de consumo
     */
    TicketNPUM5 enfileirar_gdp_in_faixa(uint32_t gi, uint32_t faixa_6144, const uint16_t* x_onda, uint32_t passo_x,
                                        uint32_t m_onda, hipStream_t st, uint32_t* d_erro_npu, bool ao_lado = false,
                                        uint32_t canais_npu = 6144u) {
        const uint8_t idx_f = indice_forma_por_canais(canais_npu);
        const float* esc = esc_gdp_in_[gi] ? (esc_gdp_in_[gi] + faixa_6144 * 6144u) : nullptr;
        return enfileirar_interno_<2u>(idx_f, 3072u, B_gdp_in_[gi][faixa_6144][0].get(), B_gdp_in_[gi][faixa_6144][1].get(),
                                       nullptr, esc, x_onda, passo_x, m_onda, st, d_erro_npu, ao_lado);
    }

    /**
     * Quantiza `x_onda` uma única vez em `A_[0..1][s0]` e enfileira as 2 faixas (`6144 + 6144 = 12288` canais)
     * de `GDP w_in_proj` nos blocos `GDP_MOE`, reutilizando o mesmo slot `A` nas 2 execuções NPU XDNA 2.
     *
     * @param gi índice GDP (`0..31`)
     * @param x_onda entrada `x_norm` da onda `[m_onda, passo_x]`
     * @param passo_x BF16 entre linhas de `x_onda`
     * @param m_onda tokens na onda (`1..2048`)
     * @param st stream HIP
     * @param d_erro_npu latch de erro GPU
     * @param ao_lado verdadeiro para `hipExtAnyOrderLaunch`
     * @return std::array<TicketNPUM5, 2> tíquetes para `[0..6144)` e `[6144..12288)`
     */
    std::array<TicketNPUM5, 2> enfileirar_gdp_in_2faixas(uint32_t gi, const uint16_t* x_onda, uint32_t passo_x,
                                                         uint32_t m_onda, hipStream_t st, uint32_t* d_erro_npu,
                                                         bool ao_lado = false) {
        if (!ativa_ || m_onda == 0u || m_onda > uint32_t(M_BLOCO_M5_E3) || !B_gdp_in_[gi][1][0]) {
            throw std::runtime_error("SessaoNPUMistral5E3: invalid session state or wave size in 2-slice GDP enqueue");
        }
        uint64_t q0 = 0ull, q1 = 0ull;
        uint32_t s0 = 0u, s1 = 0u;
        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (falha_) std::rethrow_exception(falha_);
            q0 = ++seq_emitida_;
            q1 = ++seq_emitida_;
            s0 = static_cast<uint32_t>((q0 - 1ull) % SLOTS_ANEL_M5_E3);
            s1 = static_cast<uint32_t>((q1 - 1ull) % SLOTS_ANEL_M5_E3);
        }
        lancar_hip_(preparar_X_k1536_m5_E3<2u>, dim3(32u, 2u), dim3(256u), st, ao_lado,
                    x_onda, passo_x, m_onda, 3072u,
                    static_cast<uint8_t*>(A_[0][s0].gpu),
                    static_cast<uint8_t*>(A_[1][s0].gpu),
                    static_cast<uint8_t*>(A_[0][s0].gpu),
                    &caixas_[s0], q0, formas_[4u], d_erro_npu, PRAZO_CICLOS_GPU_M5_E3);
        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (falha_) std::rethrow_exception(falha_);
            if (abortado_.load(std::memory_order_acquire)) {
                throw std::runtime_error("SessaoNPUMistral5E3: session aborted before 2-slice queue insertion");
            }
            fila_.push_back(ItemFilaM5E3{2u, 4u, static_cast<uint8_t>(s0), static_cast<uint8_t>(s0), 0u, q0, q0,
                                         {B_gdp_in_[gi][0][0].get(), B_gdp_in_[gi][0][1].get(), nullptr}});
            fila_.push_back(ItemFilaM5E3{2u, 4u, static_cast<uint8_t>(s0), static_cast<uint8_t>(s1), 1u, q0, q1,
                                         {B_gdp_in_[gi][1][0].get(), B_gdp_in_[gi][1][1].get(), nullptr}});
        }
        cv_.notify_one();
        const float* e0 = esc_gdp_in_[gi];
        const float* e1 = e0 ? (e0 + 6144u) : nullptr;
        return {
            TicketNPUM5{s0, q0, 2u, 6144u, e0},
            TicketNPUM5{s1, q1, 2u, 6144u, e1}
        };
    }

    /**
     * Enfileira `100%` de `GDP wo` (`(K = 1536, N = 3072)`, `1` única execução NPU por onda).
     *
     * @param gi índice GDP (`0..31`)
     * @param o_onda saída da recorrência `buf_o_gdp` da onda `[m_onda, 1536]`
     * @param passo_x BF16 entre linhas de `o_onda` (`1536`)
     * @param m_onda tokens na onda (`1..2048`)
     * @param st stream HIP
     * @param d_erro_npu latch de erro GPU
     * @param ao_lado verdadeiro para `hipExtAnyOrderLaunch`
     * @return TicketNPUM5 tíquete de consumo
     */
    TicketNPUM5 enfileirar_gdp_wo(uint32_t gi, const uint16_t* o_onda, uint32_t passo_x, uint32_t m_onda,
                                  hipStream_t st, uint32_t* d_erro_npu, bool ao_lado = false) {
        return enfileirar_interno_<1u>(2u, 1536u, B_gdp_wo_[gi].get(), nullptr, nullptr, esc_gdp_wo_[gi],
                                       o_onda, passo_x, m_onda, st, d_erro_npu, ao_lado);
    }

    /**
     * Enfileira os primeiros `canais_npu` (`2048`, `3072` ou `4096`) de `DSA wq` usando o mesmo par de BOs `N = 4096`
     * pelo prefixo físico de `indice_B`.
     *
     * @param di índice DSA (`0..7`)
     * @param canais_npu `2048`, `3072` ou `4096`
     * @param x_onda entrada `x_norm` da onda
     * @param passo_x BF16 entre linhas de `x_onda`
     * @param m_onda tokens na onda (`1..2048`)
     * @param st stream HIP
     * @param d_erro_npu latch de erro GPU
     * @param ao_lado verdadeiro para `hipExtAnyOrderLaunch`
     * @return TicketNPUM5 tíquete de consumo
     */
    TicketNPUM5 enfileirar_dsa_wq(uint32_t di, uint32_t canais_npu, const uint16_t* x_onda, uint32_t passo_x,
                                  uint32_t m_onda, hipStream_t st, uint32_t* d_erro_npu, bool ao_lado = false) {
        const uint8_t idx_f = indice_forma_por_canais(canais_npu);
        return enfileirar_interno_<2u>(idx_f, 3072u, B_dsa_wq_[di][0].get(), B_dsa_wq_[di][1].get(), nullptr,
                                       esc_dsa_wq_[di], x_onda, passo_x, m_onda, st, d_erro_npu, ao_lado);
    }

    /**
     * Enfileira `100%` de `DSA wo` (`(K = 4096 = 1536 + 1536 + 1024, N = 3072)`).
     *
     * @param di índice DSA (`0..7`)
     * @param attn_onda saída da atenção DSA da onda `[m_onda, passo_x]`
     * @param passo_x BF16 entre linhas de `attn_onda` (`4096`)
     * @param m_onda tokens na onda (`1..2048`)
     * @param st stream HIP
     * @param d_erro_npu latch de erro GPU
     * @param ao_lado verdadeiro para `hipExtAnyOrderLaunch`
     * @return TicketNPUM5 tíquete de consumo
     */
    TicketNPUM5 enfileirar_dsa_wo(uint32_t di, const uint16_t* attn_onda, uint32_t passo_x, uint32_t m_onda,
                                  hipStream_t st, uint32_t* d_erro_npu, bool ao_lado = false) {
        return enfileirar_interno_<3u>(2u, 4096u, B_dsa_wo_[di][0].get(), B_dsa_wo_[di][1].get(), B_dsa_wo_[di][2].get(),
                                       esc_dsa_wo_[di], attn_onda, passo_x, m_onda, st, d_erro_npu, ao_lado);
    }

    /**
     * Enfileira `100%` de `MoE shared_w1` (`(K = 3072 = 2 × 1536, N = 4096)`).
     *
     * @param mi índice MoE (`0..27`)
     * @param x_onda entrada `x_norm` pós-`ffn_norm` da onda
     * @param passo_x BF16 entre linhas de `x_onda`
     * @param m_onda tokens na onda (`1..2048`)
     * @param st stream HIP
     * @param d_erro_npu latch de erro GPU
     * @param ao_lado verdadeiro para `hipExtAnyOrderLaunch`
     * @return TicketNPUM5 tíquete de consumo
     */
    TicketNPUM5 enfileirar_moe_shared_w1(uint32_t mi, const uint16_t* x_onda, uint32_t passo_x, uint32_t m_onda,
                                         hipStream_t st, uint32_t* d_erro_npu, bool ao_lado = false) {
        return enfileirar_interno_<2u>(3u, 3072u, B_moe_sh_w1_[mi][0].get(), B_moe_sh_w1_[mi][1].get(), nullptr,
                                       esc_moe_sh_w1_[mi], x_onda, passo_x, m_onda, st, d_erro_npu, ao_lado);
    }

    /**
     * Enfileira os primeiros `4096` canais (`33%`) de `DENSA_PURA w1` (`(K = 3072 = 2 × 1536, N = 4096)`).
     *
     * @param fi índice FFN densa (`0..3`)
     * @param x_onda entrada `x_norm` da onda
     * @param passo_x BF16 entre linhas de `x_onda`
     * @param m_onda tokens na onda (`1..2048`)
     * @param st stream HIP
     * @param d_erro_npu latch de erro GPU
     * @param ao_lado verdadeiro para `hipExtAnyOrderLaunch`
     * @return TicketNPUM5 tíquete de consumo
     */
    TicketNPUM5 enfileirar_densa_w1_metade(uint32_t fi, const uint16_t* x_onda, uint32_t passo_x, uint32_t m_onda,
                                           hipStream_t st, uint32_t* d_erro_npu, bool ao_lado = false) {
        return enfileirar_interno_<2u>(3u, 3072u, B_densa_w1_[fi][0].get(), B_densa_w1_[fi][1].get(), nullptr,
                                       esc_densa_w1_[fi], x_onda, passo_x, m_onda, st, d_erro_npu, ao_lado);
    }

    /**
     * Enfileira na GPU a espera de 1 onda sem LDS (`aguardar_npu_m5_E3`) seguida pelo consumo coalescido de `C`
     * correspondente a `tk` (`ao_lado = false` via `BARRIER_AND` no CP), aplicando o epílogo `SAIDA`.
     *
     * @tparam SAIDA `SaidaGemmM5::GRAVAR`, `SQRELU` ou `SOMAR`
     * @param tk tíquete devolvido pelo enfileiramento
     * @param y_onda ponteiro destino BF16 da primeira linha/canal da onda
     * @param passo_y BF16 entre linhas consecutivas de `y_onda`
     * @param m_onda tokens válidos na onda (`1..2048`)
     * @param st stream HIP onde o consumidor rodará
     * @param d_erro_npu latch de erro GPU
     * @param ao_lado verdadeiro para `hipExtAnyOrderLaunch` na espera de 1 onda
     * @return void
     */
    template <megakernel::mistral5::SaidaGemmM5 SAIDA>
    void consumir(const TicketNPUM5& tk, uint16_t* y_onda, uint32_t passo_y, uint32_t m_onda,
                  hipStream_t st, uint32_t* d_erro_npu, bool ao_lado = false) {
        lancar_hip_(aguardar_npu_m5_E3, dim3(1u), dim3(32u), st, ao_lado,
                    &caixas_[tk.slot], tk.seq, d_erro_npu, PRAZO_CICLOS_GPU_M5_E3);
        const auto* c0 = static_cast<const uint16_t*>(C_[0][tk.slot].gpu);
        const auto* c1 = static_cast<const uint16_t*>(C_[1][tk.slot].gpu);
        const auto* c2 = static_cast<const uint16_t*>(C2_[tk.slot].gpu);
        if (tk.metades_k == 1u) {
            lancar_hip_(consumir_npu_m5_E3<1u, SAIDA>, dim3(24u), dim3(256u), st, false,
                        c0, c0, c0, &caixas_[tk.slot], tk.seq, m_onda, tk.canais_npu, tk.escala_int8,
                        y_onda, passo_y, d_erro_npu, PRAZO_CICLOS_GPU_M5_E3);
        } else if (tk.metades_k == 2u) {
            lancar_hip_(consumir_npu_m5_E3<2u, SAIDA>, dim3(24u), dim3(256u), st, false,
                        c0, c1, c1, &caixas_[tk.slot], tk.seq, m_onda, tk.canais_npu, tk.escala_int8,
                        y_onda, passo_y, d_erro_npu, PRAZO_CICLOS_GPU_M5_E3);
        } else {
            lancar_hip_(consumir_npu_m5_E3<3u, SAIDA>, dim3(24u), dim3(256u), st, false,
                        c0, c1, c2, &caixas_[tk.slot], tk.seq, m_onda, tk.canais_npu, tk.escala_int8,
                        y_onda, passo_y, d_erro_npu, PRAZO_CICLOS_GPU_M5_E3);
        }
    }

    /**
     * Aguarda a fila XRT ficar ociosa e relança qualquer exceção capturada pelo trabalhador.
     *
     * @return void
     * @throws std::exception falha registrada durante a drenagem XRT
     */
    void aguardar_ociosa() {
        std::unique_lock<std::mutex> lk(mutex_);
        cv_.wait(lk, [&]() {
            return !em_execucao_ &&
                   (fila_.empty() || falha_ != nullptr || abortado_.load(std::memory_order_acquire));
        });
        if (falha_) std::rethrow_exception(falha_);
    }

    /**
     * Aborta operações pendentes em caso de falha na GPU para permitir fechamento ordenado do trabalhador.
     *
     * @return void
     */
    void abortar() noexcept {
        abortado_.store(true, std::memory_order_release);
        desbloquear_caixas_erro_();
        cv_.notify_all();
    }

    /**
     * Encerra a thread trabalhadora, comprova quiescência GPU e libera todos os BOs XRT e registros HIP.
     *
     * @return void
     * @llmdoc Se houve falha fatal dentro do driver XRT (`wait2` timeout/erro), retém os BOs mapeados sem destruir o
     *   dispositivo para evitar acesso pós-liberação pelo Shim DMA.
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
        (void)hipDeviceSynchronize();
        ativa_ = false;
        if (falha_fatal_xrt_.load(std::memory_order_acquire)) {
            std::fprintf(stderr, "SESSAO-E3-M5 desfecho=RETIDA_POR_FALHA_XRT\n");
            std::fflush(stderr);
            return;
        }
        for (auto& r : runs_) r.reset();
        for (auto& i : inst_bo_) i.reset();
        for (auto& g : B_gdp_in_) for (auto& fx : g) for (auto& h : fx) h.reset();
        for (auto& g : B_gdp_wo_) g.reset();
        for (auto& d : B_dsa_wq_) for (auto& h : d) h.reset();
        for (auto& d : B_dsa_wo_) for (auto& h : d) h.reset();
        for (auto& m : B_moe_sh_w1_) for (auto& h : m) h.reset();
        for (auto& f : B_densa_w1_) for (auto& h : f) h.reset();
        for (size_t h = 0u; h < 3u; ++h) {
            for (size_t s = 0u; s < SLOTS_ANEL_M5_E3; ++s) {
                A_[h][s].fechar();
            }
        }
        for (size_t h = 0u; h < 2u; ++h) {
            for (size_t s = 0u; s < SLOTS_ANEL_M5_E3; ++s) {
                C_[h][s].fechar();
            }
        }
        for (size_t s = 0u; s < SLOTS_ANEL_M5_E3; ++s) {
            C2_[s].fechar();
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

