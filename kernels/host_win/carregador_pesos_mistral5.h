/**
 * Carregador streaming dos 4 shards oficiais do Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) para a GPU HIP.
 *
 * Responsabilidades:
 * - abrir `consolidated.safetensors.index.json` e os cabeçalhos dos 4 shards (`60.861` tensores) via `json_minimo.h`,
 *   validando cada chave com `classificar_tensor_mistral5`, exigindo dtype, shape, offsets e tamanho exatos por tensor
 *   e recusando tensores desconhecidos, duplicados ou ausentes;
 * - carregar os 29 blocos MoE (`28` do tronco + `1` de `mtp_layers.0`, `512` experts cada) e os `> 1.400` tensores
 *   permanentes empacotados em fatias prioritárias `<= 46 MiB` úteis (`<= 48 MiB` brutas, orçamento `112 MiB` no
 *   `Segment 0` / `localHeap` WDDM para `mtp` denso/shared, `gdp` `w_beta_decay`/`qkv_conv1d`, `dsa` `wk`/`wv`/`idx_wk`,
 *   normas e escalas por canal) mais super-slabs contíguos de `512 MiB` alinhados a `2 MiB`
 *   (`SuperSlabPoolHostUnificado` em `alocacoes_`) no Pool Host Unificado (`UMA = 2 GB` +
 *   `90%` WDDM `Seg 3` no Windows / `90%` GTT no Linux) com máscara de presença
 *   4-bits por expert (`w1.weight`, `w2.weight`, `w1.weight_scale`, `w2.weight_scale`, cobertura 100% obrigatória
 *   antes do uso), preservando os dados `MXFP4` (`U8`) intactos e comprimindo cada um dos 29 bancos de escalas `UE8M0`
 *   na GPU via `Delta-E8M0` lossless (`δ = 0`, roundtrip verificado em `comprimir_um_banco_moe_delta_e8m0_hip<196608>`)
 *   assim que os 512 experts da camada completam a chegada, liberando imediatamente o `BlocoPoolHostUnificado` bruto
 *   temporário individual (`48 MiB`) para cortar `-1,2+ GiB` do pico de memória na subida;
 * - carregar os 4 shards em paralelo (1 thread por shard, janelas sequenciais de 64 MiB via `CreateFileW` +
 *   `FILE_FLAG_SEQUENTIAL_SCAN` + `SetFilePointerEx`/`ReadFile` sem lock global de disco no Windows/NVMe nativo, ou
 *   16 MiB com `pread` + `posix_fadvise(POSIX_FADV_DONTNEED)` por fatia e retry com backoff em `ENOMEM` transitório do
 *   9p no POSIX/WSL2, quantização/transposição `AVX2` bit-exata `0 ULP` com paralelismo intra-matriz em tensores densos
 *   grandes, coalescimento local `< 64 MiB`/worker das cópias H2D dos `29 × 512` experts MoE, liberação imediata de
 *   `buf_host` logo após tensores `> 64 MiB` como `output.weight` de `1,50 GiB`, sincronização periódica de `hipMemcpy`
 *   no POSIX para conter `inactive_anon`, log de progresso por shard e quantização CPU livre de lock; sem
 *   duplicar o checkpoint em RAM) quantizando `BF16` para:
 *   - modo `NormalINT8`: `INT8` simétrico por canal (`int8_t[N, K] + float escala[N]`, imune a subnormais);
 *   - modo `FastMXFP4` (`--fast`): `MXFP4 W4A16` (`uint8_t[N, K/2] + uint8_t escala_e8m0[N, K/32]`) em `GDP L1..31`,
 *     `DSA`, `FFN Densa` e `Shared Experts`, `INT8` em `GDP L0`, `Indexador`, `MoE Latente/Router`, `MTP Denso` e
 *     `output` (`output_lm_head_int8`, deixando `output_lm_head = nullptr`), mantendo `tok_embeddings`/`normas`/`wide_residual`
 *     em `BF16` integral;
 * - gerenciar toda memória do Pool Host Unificado de forma estritamente RAII (`PesosMistral5GPU`) com
 *   `validar_completude()` exaustiva de 100% dos ponteiros usados por `ExecutorMistral5HIP` (tronco + `mtp_layers.0`
 *   DSA + MoE + fusão).
 *
 * @package megakernel.host_win.mistral5
 * @llmdoc Portável Windows/Linux (C++20 + HIP runtime + `pool_host_unificado.h` + `json_minimo.h`). Os 276 tensores da
 *   torre visual Pixtral são ignorados nesta carga de texto (ficam no shard dedicado `torre_visao.safetensors` extraído
 *   por `conversor_mistral5.py`).
 */
#pragma once

#include <hip/hip_runtime.h>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <unistd.h>
#endif

#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
#define MK395_MISTRAL5_HOST_X86_64 1
#include <immintrin.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define MK395_MISTRAL5_TARGET_AVX2
#else
#include <cpuid.h>
#define MK395_MISTRAL5_TARGET_AVX2 __attribute__((target("avx2")))
#endif
#else
#define MK395_MISTRAL5_HOST_X86_64 0
#define MK395_MISTRAL5_TARGET_AVX2
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../native/gfx1151/modelos/mistral5_nano.h"
#include "../native/gfx1151/mxfp4_delta_e8m0.h"
#include "json_minimo.h"
#include "leiaute_pesos_mistral5.h"
#include "pool_host_unificado.h"

namespace megakernel::host_win::mistral5 {

/** Piso mínimo normal para escalas de quantização (evita overflow `127/amax -> +inf` em subnormais BF16). */
inline constexpr float AMAX_MINIMO_NORMAL = 1.0e-30f;

/** Formato de armazenamento residente de uma projeção linear densa na GPU. */
enum class FormatoMatrizDensa : uint8_t {
    Ausente = 0,
    INT8PorCanal = 1,
    MXFP4Bloco32 = 2,
};

/** Descritor de uma matriz linear `[linhas, colunas]` residente na GPU (`INT8` por canal ou `MXFP4 W4A16`). */
struct MatrizDensaGPU {
    FormatoMatrizDensa formato = FormatoMatrizDensa::Ausente;
    uint32_t linhas = 0;
    uint32_t colunas = 0;
    uint8_t* dados = nullptr;        ///< `int8_t[N, K]` (INT8) ou `uint8_t[N, K/2]` (MXFP4)
    float* escalas_f32 = nullptr;    ///< `float[N]` quando `INT8PorCanal`
    uint8_t* escalas_e8m0 = nullptr; ///< `uint8_t[N, K/32]` quando `MXFP4Bloco32`
    uint8_t* dados_coluna = nullptr;   ///< cópia MXFP4 por coluna `[K, N/2]` para o decode esparso, ou nullptr
    uint8_t* escalas_coluna = nullptr; ///< `[K/32, N/2]` expoentes de 4 bits por coluna + `[K/32]` bases, ou nullptr

    /** @return bool verdadeiro se a matriz estiver alocada na GPU com ponteiros consistentes. */
    bool pronta() const noexcept {
        if (formato == FormatoMatrizDensa::INT8PorCanal) return dados != nullptr && escalas_f32 != nullptr;
        if (formato == FormatoMatrizDensa::MXFP4Bloco32) return dados != nullptr && escalas_e8m0 != nullptr;
        return false;
    }
};

/** Pesos residentes de uma conexão `wide_residual` (3 trilhas: `read_logit`, `write_logit`, `retention_logit`). */
struct PesosConexaoWideGPU {
    uint16_t* read_logit = nullptr;      ///< BF16[3]
    uint16_t* write_logit = nullptr;     ///< BF16[3]
    uint16_t* retention_logit = nullptr; ///< BF16[3]

    /** @return bool verdadeiro se os 3 vetores da conexão estiverem presentes. */
    bool completa() const noexcept {
        return read_logit != nullptr && write_logit != nullptr && retention_logit != nullptr;
    }
};

/** Pesos residentes de uma camada Gated DeltaProduct (`GDP`, 32 camadas) com projeções de entrada e conv1d fundidas. */
struct PesosCamadaGDPGPU {
    PesosConexaoWideGPU conexao;
    uint16_t* attn_norm = nullptr;  ///< BF16[3072]
    MatrizDensaGPU w_in_proj;       ///< [18432, 3072] fundida `[wq(3072) | wk(9216) | wv(4608) | wo_gate(1536)]`
    MatrizDensaGPU w_beta_decay;    ///< [96, 3072] INT8 fundida `[w_beta(72) | w_decay(24)]`
    MatrizDensaGPU wo;              ///< [3072, 1536]
    uint16_t* qkv_conv1d = nullptr; ///< BF16[16896, 4] fundida `[q_conv1d(3072) | k_conv1d(9216) | v_conv1d(4608)]`
    uint16_t* o_norm = nullptr;     ///< BF16[1536]
    uint16_t* a_log = nullptr;      ///< BF16[24]
    uint16_t* dt_bias = nullptr;    ///< BF16[24]
};

/** Pesos residentes de uma camada DSA Sparse-MQA `16:1` + Lightning Indexer (`8` tronco + `1` MTP). */
struct PesosCamadaDSAGPU {
    PesosConexaoWideGPU conexao;            ///< usado nas 8 camadas do tronco (ausente em `mtp_layers.0`)
    uint16_t* attn_norm = nullptr;          ///< BF16[3072]
    MatrizDensaGPU wq;                      ///< [4096, 3072]
    MatrizDensaGPU wk;                      ///< [256, 3072]
    MatrizDensaGPU wv;                      ///< [256, 3072]
    MatrizDensaGPU wo;                      ///< [3072, 4096]
    MatrizDensaGPU idx_wq_b;                ///< [512, 3072]
    MatrizDensaGPU idx_wk;                  ///< [128, 3072]
    MatrizDensaGPU idx_weights_proj;        ///< [4, 3072]
    uint16_t* idx_q_input_norm_w = nullptr; ///< BF16[3072]
    uint16_t* idx_q_input_norm_b = nullptr; ///< BF16[3072]
    uint16_t* idx_k_norm_w = nullptr;       ///< BF16[128]
    uint16_t* idx_k_norm_b = nullptr;       ///< BF16[128]
};

/** Pesos residentes de uma camada Dense FFN pura (`4` camadas: `L1, L3, L69, L71`). */
struct PesosCamadaDensaFFNGPU {
    PesosConexaoWideGPU conexao;
    uint16_t* ffn_norm = nullptr; ///< BF16[3072]
    MatrizDensaGPU w1;            ///< [12288, 3072]
    MatrizDensaGPU w2;            ///< [3072, 12288]
};

/** Pesos residentes de um bloco Shortcut Latent-MoE (`28` alvo + `1` MTP, `512` experts MXFP4 + Delta-E8M0). */
struct PesosBlocoMoEGPU {
    PesosConexaoWideGPU conexao_ffn;         ///< usado nos 28 blocos do tronco (ausente em `mtp_layers.0`)
    uint16_t* shortcut_read_logit = nullptr; ///< BF16[3] (usado nos 28 blocos do tronco)
    uint16_t* shortcut_pre_norm = nullptr;   ///< BF16[3072]
    uint16_t* ffn_norm = nullptr;            ///< BF16[3072]
    MatrizDensaGPU gate;                     ///< [512, 3072]
    float* router_biases = nullptr;          ///< F32[512]
    MatrizDensaGPU down_proj;                ///< [768, 3072]
    uint16_t* routed_norm = nullptr;         ///< BF16[768]
    MatrizDensaGPU up_proj;                  ///< [3072, 768]
    MatrizDensaGPU shared_w1;                ///< [4096, 3072]
    MatrizDensaGPU shared_w2;                ///< [3072, 4096]
    uint8_t* w1_dados = nullptr;             ///< U8[512, 4096, 384] MXFP4
    uint8_t* w1_escalas = nullptr;           ///< Delta-E8M0 (se `delta_e8m0=true`) ou U8[512, 4096, 24]
    uint8_t* w2_dados = nullptr;             ///< U8[512, 4096, 384] MXFP4 por coluna (`transpor_mxfp4`)
    uint8_t* w2_escalas = nullptr;           ///< U8[512, 128, 384] expoentes de 4 bits por coluna + U8[512, 128] bases (`empacotar_escalas_coluna`)
};

/** Pesos residentes da cabeça MTP (`mtp_layers.0`, `depth = 3`): fusão + DSA + Shortcut Latent-MoE + norm final. */
struct PesosMTPMistral5GPU {
    MatrizDensaGPU linear_fusao;    ///< `mtp_linear.weight` [3072, 6144]
    uint16_t* norm_oculto = nullptr; ///< `mtp_norm_h.weight` BF16[3072]
    uint16_t* norm_embed = nullptr;  ///< `mtp_norm_e.weight` BF16[3072]
    uint16_t* norm_final = nullptr;  ///< `mtp_norm.weight` BF16[3072]
    PesosCamadaDSAGPU dsa;           ///< `mtp_layers.0.attention.*` + `attention_norm`
    PesosBlocoMoEGPU moe;            ///< `mtp_layers.0.*` MoE + Shared Experts
};

/**
 * Contêiner RAII completo dos pesos residentes do Mistral 5 Nano no Pool Host Unificado (`UMA = 2 GB` + `90%` WDDM/GTT).
 *
 * @llmdoc Reserva até `112 MiB` úteis em fatias `<= 46 MiB` úteis (`<= 48 MiB` brutas alinhadas a `2 MiB` em
 *   `alocacoes_seg0_`) para os tensores quentes por-token (`mtp` denso/shared, `gdp` `w_beta_decay`/`qkv_conv1d`,
 *   `dsa` `wk`/`wv`/`idx_wk`, normas, conexões `wide_residual` e todas as escalas por canal) diretamente no `Segment 0`
 *   (`localHeap` PAL Windows, preservando margem para a vaga quente) e empacota o restante dos `> 1.400` tensores e
 *   `29 × 512` experts MoE nos super-slabs contíguos de `512 MiB` alinhados a `2 MiB` (`alocacoes_`, `Segment 3`).
 */
struct PesosMistral5GPU {
    /** Fatia útil máxima (`46 MiB`, `<= 48 MiB` brutos com alinhamento de `2 MiB`) para sub-alocação no `Segment 0` WDDM. */
    static constexpr size_t FATIA_UTIL_SEG0_MISTRAL5 =
        FATIA_MAX_SEGMENTO0_WDDM - SuperSlabPoolHostUnificado::ALINHAMENTO_BASE_PADRAO;
    /** Orçamento útil dedicado no `Segment 0` (`112 MiB` -> `GPU Ded ~ 460 MiB`, preservando a vaga quente no `localHeap`). */
    static constexpr size_t ORCAMENTO_SEG0_MISTRAL5 = size_t(112) << 20;

    ModoCargaMistral5 modo = ModoCargaMistral5::NormalINT8;
    bool delta_e8m0 = true;
    uint64_t bytes_alocados_total = 0;
    uint64_t bytes_economizados_delta = 0;

    uint16_t* tok_embeddings = nullptr;     ///< BF16[262144, 3072]
    uint16_t* output_lm_head = nullptr;     ///< BF16[262144, 3072] (NormalINT8) ou nullptr em FastMXFP4
    MatrizDensaGPU output_lm_head_int8{};   ///< INT8[262144, 3072] (FastMXFP4: 768 MiB, 2× banda em target e MTP)
    uint16_t* norm_final = nullptr;         ///< BF16[3072]
    uint16_t* wide_readout_logit = nullptr; ///< BF16[3]

    std::array<PesosCamadaGDPGPU, dimensoes_mistral5::CAMADAS_GDP> gdp{};
    std::array<PesosCamadaDSAGPU, dimensoes_mistral5::CAMADAS_DSA> dsa{};
    std::array<PesosCamadaDensaFFNGPU, dimensoes_mistral5::CAMADAS_DENSA> densa{};
    std::array<PesosBlocoMoEGPU, dimensoes_mistral5::CAMADAS_MOE> moe{};
    PesosMTPMistral5GPU mtp{};

    SuperSlabPoolHostUnificado alocacoes_seg0_{
        FATIA_UTIL_SEG0_MISTRAL5, SuperSlabPoolHostUnificado::ALINHAMENTO_BASE_PADRAO};
    SuperSlabPoolHostUnificado alocacoes_{};

    /** @return void @llmdoc Zera todos os ponteiros e metadados sem liberar memória (usado após move e em `liberar`). */
    void zerar_campos_() noexcept {
        delta_e8m0 = false;
        bytes_alocados_total = 0;
        bytes_economizados_delta = 0;
        tok_embeddings = nullptr;
        output_lm_head = nullptr;
        output_lm_head_int8 = {};
        norm_final = nullptr;
        wide_readout_logit = nullptr;
        gdp = {};
        dsa = {};
        densa = {};
        moe = {};
        mtp = {};
    }

    PesosMistral5GPU() = default;
    PesosMistral5GPU(const PesosMistral5GPU&) = delete;
    PesosMistral5GPU& operator=(const PesosMistral5GPU&) = delete;
    PesosMistral5GPU(PesosMistral5GPU&& outro) noexcept { *this = std::move(outro); }
    PesosMistral5GPU& operator=(PesosMistral5GPU&& outro) noexcept {
        if (this != &outro) {
            liberar();
            modo = outro.modo;
            delta_e8m0 = outro.delta_e8m0;
            bytes_alocados_total = outro.bytes_alocados_total;
            bytes_economizados_delta = outro.bytes_economizados_delta;
            tok_embeddings = outro.tok_embeddings;
            output_lm_head = outro.output_lm_head;
            output_lm_head_int8 = outro.output_lm_head_int8;
            norm_final = outro.norm_final;
            wide_readout_logit = outro.wide_readout_logit;
            gdp = outro.gdp;
            dsa = outro.dsa;
            densa = outro.densa;
            moe = outro.moe;
            mtp = outro.mtp;
            alocacoes_seg0_ = std::move(outro.alocacoes_seg0_);
            alocacoes_ = std::move(outro.alocacoes_);
            outro.zerar_campos_();
        }
        return *this;
    }

    /** @return void @llmdoc Libera todos os super-slabs e blocos do Pool Host Unificado registrados sem lançar. */
    ~PesosMistral5GPU() { liberar(); }

    /**
     * Sub-aloca `bytes` (alinhado a `4096 B` para tensores `>= 64 KiB` e `256 B` para tensores menores) priorizando
     * `alocacoes_seg0_` (`Segment 0`, fatias `<= 46 MiB` úteis / `<= 48 MiB` brutas até `112 MiB`) quando
     * `preferir_seg0` é verdadeiro, com transbordo transparente para os super-slabs de `512 MiB` de `alocacoes_`.
     *
     * @param bytes tamanho mínimo em bytes (`> 0`)
     * @param etiqueta rótulo diagnóstico em caso de falha de alocação
     * @param zerar quando verdadeiro, executa `hipMemset(ptr_gpu, 0, alinhado)`
     * @param preferir_seg0 quando verdadeiro, tenta sub-alocar primeiro no orçamento dedicado do `Segment 0`
     * @return void* ponteiro device válido acessível pelos kernels HIP
     * @throws std::invalid_argument se `bytes == 0`
     * @throws std::runtime_error erro HIP ou `std::bad_alloc` sem vazamento de memória
     * @llmdoc Mantém os tensores quentes por-token no `localHeap` de baixa latência (`Segment 0`) e coalesce os demais
     *   tensores em super-slabs contíguos alinhados a `2 MiB` para a `UTCL2` da `gfx1151`.
     */
    void* alocar(size_t bytes, const std::string& etiqueta, bool zerar = false, bool preferir_seg0 = false) {
        const size_t alinhamento_sub = (bytes >= 65536u) ? 4096u : 256u;
        const size_t alinhado = ((bytes + 255u) / 256u) * 256u;
        void* ptr = nullptr;
        if (preferir_seg0) {
            ptr = alocacoes_seg0_.tentar_alocar_ate_orcamento(
                alinhado, ORCAMENTO_SEG0_MISTRAL5, etiqueta.c_str(), alinhamento_sub);
        }
        if (ptr == nullptr) {
            ptr = alocacoes_.alocar(alinhado, etiqueta.c_str(), alinhamento_sub);
        }
        if (zerar) {
            const hipError_t ez = hipMemset(ptr, 0, alinhado);
            if (ez != hipSuccess) {
                throw std::runtime_error("hipMemset failed at " + etiqueta + ": " + hipGetErrorString(ez));
            }
        }
        bytes_alocados_total += alinhado;
        return ptr;
    }

    /**
     * Registra um `BlocoPoolHostUnificado` já alocado externamente assumindo sua posse RAII.
     *
     * @param bloco descritor ativo do Pool Host Unificado
     * @return void
     * @llmdoc Transfere a posse para `alocacoes_.adotar_bloco(...)` para liberação determinística em `liberar()`.
     */
    void registrar_alocacao(BlocoPoolHostUnificado bloco) {
        if (!bloco.ativo()) return;
        alocacoes_.adotar_bloco(bloco);
        bytes_alocados_total += bloco.bytes;
    }

    /** @return void @llmdoc Libera todos os super-slabs (`Segment 3` e `Segment 0`) em ordem inversa e zera os ponteiros. */
    void liberar() noexcept {
        alocacoes_.liberar();
        alocacoes_seg0_.liberar();
        zerar_campos_();
    }

    /**
     * Valida que 100% dos ponteiros obrigatórios dos 44 blocos físicos, globais e MTP foram preenchidos.
     *
     * @return void
     * @throws std::runtime_error se qualquer tensor obrigatório estiver ausente
     * @llmdoc Cobre todos os tensores lidos por `ExecutorMistral5HIP` (incluindo conexões `wide_residual`,
     *   `shortcut_read_logit`, `shortcut_pre_norm`, `ffn_norm`, `idx_q_input_norm_*` e bloco completo `mtp_layers.0`).
     */
    void validar_completude() const {
        auto exigir = [](bool cond, const std::string& msg) {
            if (!cond) throw std::runtime_error("PesosMistral5GPU incomplete: missing " + msg);
        };
        exigir(tok_embeddings && (output_lm_head != nullptr || output_lm_head_int8.pronta()) &&
               norm_final && wide_readout_logit, "global tensors");
        for (int i = 0; i < dimensoes_mistral5::CAMADAS_GDP; ++i) {
            const auto& g = gdp[i];
            exigir(g.conexao.completa() && g.attn_norm && g.w_in_proj.pronta() && g.w_beta_decay.pronta() &&
                   g.wo.pronta() && g.qkv_conv1d && g.o_norm && g.a_log && g.dt_bias,
                   "GDP layer " + std::to_string(i));
        }
        for (int i = 0; i < dimensoes_mistral5::CAMADAS_DSA; ++i) {
            const auto& d = dsa[i];
            exigir(d.conexao.completa() && d.attn_norm && d.wq.pronta() && d.wk.pronta() && d.wv.pronta() &&
                   d.wo.pronta() && d.idx_wq_b.pronta() && d.idx_wk.pronta() && d.idx_weights_proj.pronta() &&
                   d.idx_q_input_norm_w && d.idx_q_input_norm_b && d.idx_k_norm_w && d.idx_k_norm_b,
                   "DSA layer " + std::to_string(i));
        }
        for (int i = 0; i < dimensoes_mistral5::CAMADAS_DENSA; ++i) {
            const auto& f = densa[i];
            exigir(f.conexao.completa() && f.ffn_norm && f.w1.pronta() && f.w2.pronta(),
                   "dense FFN layer " + std::to_string(i));
        }
        for (int i = 0; i < dimensoes_mistral5::CAMADAS_MOE; ++i) {
            const auto& m = moe[i];
            exigir(m.conexao_ffn.completa() && m.shortcut_read_logit && m.shortcut_pre_norm && m.ffn_norm &&
                   m.gate.pronta() && m.router_biases && m.down_proj.pronta() && m.routed_norm &&
                   m.up_proj.pronta() && m.shared_w1.pronta() && m.shared_w2.pronta() &&
                   m.w1_dados && m.w1_escalas && m.w2_dados && m.w2_escalas,
                   "MoE block " + std::to_string(i));
        }
        exigir(mtp.linear_fusao.pronta() && mtp.norm_oculto && mtp.norm_embed && mtp.norm_final,
               "MTP fusion head/norms");
        exigir(mtp.dsa.attn_norm && mtp.dsa.wq.pronta() && mtp.dsa.wk.pronta() && mtp.dsa.wv.pronta() &&
               mtp.dsa.wo.pronta() && mtp.dsa.idx_wq_b.pronta() && mtp.dsa.idx_wk.pronta() &&
               mtp.dsa.idx_weights_proj.pronta() && mtp.dsa.idx_q_input_norm_w && mtp.dsa.idx_q_input_norm_b &&
               mtp.dsa.idx_k_norm_w && mtp.dsa.idx_k_norm_b,
               "MTP DSA layer");
        exigir(mtp.moe.ffn_norm && mtp.moe.shortcut_pre_norm && mtp.moe.gate.pronta() && mtp.moe.router_biases &&
               mtp.moe.down_proj.pronta() && mtp.moe.routed_norm && mtp.moe.up_proj.pronta() &&
               mtp.moe.shared_w1.pronta() && mtp.moe.shared_w2.pronta() &&
               mtp.moe.w1_dados && mtp.moe.w1_escalas && mtp.moe.w2_dados && mtp.moe.w2_escalas,
               "MTP MoE block");
    }
};

/** Converte `uint16_t` BF16 para `float` IEEE-754 no host. */
inline float host_bf16_para_f32(uint16_t v) noexcept {
    uint32_t u = uint32_t(v) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

/**
 * Devolve o tamanho em bytes por elemento para um `dtype` safetensors suportado.
 *
 * @param dtype string do campo `"dtype"` do cabeçalho safetensors
 * @return size_t bytes por elemento (`1`, `2` ou `4`)
 * @throws std::runtime_error se `dtype` não for suportado
 */
inline size_t bytes_por_elemento_dtype(std::string_view dtype) {
    if (dtype == "U8" || dtype == "I8" || dtype == "F8_E4M3") return 1u;
    if (dtype == "BF16" || dtype == "F16") return 2u;
    if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4u;
    throw std::runtime_error("unsupported safetensors dtype: " + std::string(dtype));
}

/**
 * Valida estritamente `dtype`, `shape` e `tam` de um tensor antes de interpretá-lo ou copiá-lo para a GPU.
 *
 * @param meta objeto JSON do tensor no cabeçalho safetensors
 * @param nome chave canônica do tensor
 * @param dtype_esperado dtype esperado (`"BF16"`, `"F32"` ou `"U8"`)
 * @param shape_esperada dimensões exatas esperadas
 * @param tam tamanho em bytes extraído de `data_offsets`
 * @return void
 * @throws std::runtime_error se `dtype`, `shape` ou `tam` divergirem
 */
inline void validar_meta_tensor(const json::Valor& meta, const std::string& nome, std::string_view dtype_esperado,
                                std::initializer_list<uint32_t> shape_esperada, size_t tam) {
    const std::string dtype = meta["dtype"].str();
    if (dtype != dtype_esperado) {
        throw std::runtime_error("invalid dtype in " + nome + ": expected " + std::string(dtype_esperado) +
                                 ", got " + dtype);
    }
    const auto& shp = meta["shape"].lista;
    if (shp.size() != shape_esperada.size()) {
        throw std::runtime_error("invalid rank in " + nome + ": expected " + std::to_string(shape_esperada.size()) +
                                 ", got " + std::to_string(shp.size()));
    }
    uint64_t nelem = 1ull;
    size_t idx = 0u;
    for (uint32_t dim_esp : shape_esperada) {
        const int64_t dim_obt = shp[idx].inteiro();
        if (dim_obt != int64_t(dim_esp)) {
            throw std::runtime_error("invalid shape in " + nome + " axis " + std::to_string(idx) + ": expected " +
                                     std::to_string(dim_esp) + ", got " + std::to_string(dim_obt));
        }
        nelem *= uint64_t(dim_esp);
        ++idx;
    }
    const uint64_t bytes_esp = nelem * bytes_por_elemento_dtype(dtype_esperado);
    if (uint64_t(tam) != bytes_esp) {
        throw std::runtime_error("invalid byte size in " + nome + ": expected " + std::to_string(bytes_esp) +
                                 ", got " + std::to_string(tam));
    }
}

/** Buffers host de uma matriz já quantizada em INT8 simétrico por canal (prontos para upload HIP). */
struct MatrizINT8Host {
    std::vector<int8_t> dados;
    std::vector<float> escalas;
};

/** Buffers host de uma matriz já quantizada em OCP MXFP4 bloco 32 (prontos para upload HIP). */
struct MatrizMXFP4Host {
    std::vector<uint8_t> dados;
    std::vector<uint8_t> escalas;
};

namespace detalhe_cpu_mistral5 {

#if MK395_MISTRAL5_HOST_X86_64
/**
 * Verifica em tempo de execução via `CPUID` e `XGETBV` se a CPU e o sistema operacional habilitaram `AVX2` (YMM).
 *
 * @return bool verdadeiro quando `OSXSAVE`, `XCR0[2:1] == 0b11` e `CPUID.7.0:EBX[5]` (`AVX2`) estão ativos
 * @llmdoc Livre de dependência do símbolo externo `__cpu_model` para linkagem limpa tanto em Linux ELF quanto em Windows COFF.
 */
inline bool cpu_suporta_avx2() noexcept {
    static const bool suportado = []() noexcept -> bool {
#if defined(_MSC_VER) && !defined(__clang__)
        int info[4] = {0, 0, 0, 0};
        __cpuid(info, 0);
        if (info[0] < 7) return false;
        __cpuid(info, 1);
        if ((info[2] & (1 << 27)) == 0 || (info[2] & (1 << 28)) == 0) return false;
        if ((_xgetbv(0) & 0x6ull) != 0x6ull) return false;
        __cpuidex(info, 7, 0);
        return (info[1] & (1 << 5)) != 0;
#else
        unsigned int eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
        if (!__get_cpuid(1u, &eax, &ebx, &ecx, &edx)) return false;
        if ((ecx & (1u << 27)) == 0u || (ecx & (1u << 28)) == 0u) return false;
        unsigned int xcr0_lo = 0u, xcr0_hi = 0u;
        __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0u));
        if ((xcr0_lo & 0x6u) != 0x6u) return false;
        if (!__get_cpuid_count(7u, 0u, &eax, &ebx, &ecx, &edx)) return false;
        return (ebx & (1u << 5)) != 0u;
#endif
    }();
    return suportado;
}
#endif

/**
 * Constrói `2^(exp_enviesado - 127)` em `float` IEEE-754 normal sem chamar `std::ldexp`.
 *
 * @param exp_enviesado expoente IEEE-754 enviesado no intervalo normal `[1, 254]`
 * @return float potência exata de 2 correspondente (`0 ULP` contra `std::ldexp(1.0f, exp_enviesado - 127)`)
 * @llmdoc Todos os candidatos `E8M0` válidos (`[1, 240]`) e seus inversos (`254 - cand` em `[14, 253]`) são normais em FP32.
 */
inline float pot2_e8m0_f32(int exp_enviesado) noexcept {
    const uint32_t bits = static_cast<uint32_t>(exp_enviesado) << 23;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

/**
 * Escolhe a quantidade de threads para quantização paralela intra-matriz em tensores densos grandes.
 *
 * @param linhas número de linhas `N` da matriz
 * @param colunas número de colunas `K` da matriz
 * @return uint32_t quantidade de threads (`1`, até `4` em matrizes `>= 2M` elem, ou até `8` em matrizes `>= 128M` elem)
 * @llmdoc Evita oversubscription quando 4 shards rodam simultaneamente (4 × 4 = 16 núcleos físicos no Ryzen 395) e acelera
 *   `output.weight` (`[262144, 3072]`, `805M` elementos BF16) com até 8 threads.
 */
inline uint32_t escolher_threads_quantizacao(uint32_t linhas, uint32_t colunas) noexcept {
    const uint64_t nelem = uint64_t(linhas) * uint64_t(colunas);
    if (linhas < 64u || nelem < (2ull << 20)) return 1u;
    const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
    const uint32_t alvo = (nelem >= (128ull << 20)) ? 8u : 4u;
    return std::min<uint32_t>({alvo, hw, linhas / 16u});
}

/**
 * Quantiza uma única linha `BF16[colunas]` para `INT8` simétrico por canal pelo caminho escalar de referência.
 *
 * @param src linha de entrada `BF16[colunas]`
 * @param colunas largura `K` da linha
 * @param dst saída `int8_t[colunas]`
 * @param escala_out recebe a escala `amax / 127.0f` (ou `1.0f` quando `amax < AMAX_MINIMO_NORMAL`)
 * @return bool `false` se algum elemento for não-finito (`NaN`/`Inf`), `true` caso contrário
 * @llmdoc Implementação escalar canônica IEEE-754 RNE (`std::lrintf` + `std::clamp(..., -127, 127)`).
 */
inline bool quantizar_linha_bf16_para_int8_escalar(const uint16_t* src, uint32_t colunas,
                                                   int8_t* dst, float& escala_out) noexcept {
    float amax = 0.0f;
    for (uint32_t c = 0u; c < colunas; ++c) {
        const float v = host_bf16_para_f32(src[c]);
        if (!std::isfinite(v)) return false;
        amax = std::max(amax, std::fabs(v));
    }
    if (amax < AMAX_MINIMO_NORMAL) {
        escala_out = 1.0f;
        if (colunas > 0u) std::memset(dst, 0, colunas);
        return true;
    }
    const float s = amax / 127.0f;
    const float inv = 127.0f / amax;
    escala_out = s;
    for (uint32_t c = 0u; c < colunas; ++c) {
        const int qi = static_cast<int>(std::lrintf(host_bf16_para_f32(src[c]) * inv));
        dst[c] = static_cast<int8_t>(std::clamp(qi, -127, 127));
    }
    return true;
}

/**
 * Referência escalar integral single-thread de `quantizar_bf16_para_int8_host` para verificação bit a bit (`0 ULP`).
 *
 * @param bf16 matriz `BF16[linhas * colunas]`
 * @param linhas número de linhas `N`
 * @param colunas número de colunas `K`
 * @param nome etiqueta diagnóstica para exceção
 * @return MatrizINT8Host resultado escalar canônico
 * @throws std::runtime_error se houver valor não-finito
 * @llmdoc Preserva exatamente a semântica original linha por linha para auditoria de paridade `memcmp == 0`.
 */
inline MatrizINT8Host quantizar_bf16_para_int8_escalar_referencia(const uint16_t* bf16, uint32_t linhas,
                                                                  uint32_t colunas, const std::string& nome) {
    MatrizINT8Host out;
    out.dados.resize(size_t(linhas) * colunas);
    out.escalas.resize(linhas);
    for (uint32_t r = 0u; r < linhas; ++r) {
        if (!quantizar_linha_bf16_para_int8_escalar(
                bf16 + size_t(r) * colunas, colunas, out.dados.data() + size_t(r) * colunas, out.escalas[r])) {
            throw std::runtime_error("non-finite value in " + nome);
        }
    }
    return out;
}

#if MK395_MISTRAL5_HOST_X86_64
/**
 * Quantiza uma única linha `BF16[colunas]` para `INT8` simétrico por canal com vetorização `AVX2` (`16` elementos/laço).
 *
 * @param src linha de entrada `BF16[colunas]`
 * @param colunas largura `K` da linha
 * @param dst saída `int8_t[colunas]`
 * @param escala_out recebe a escala `amax / 127.0f` (ou `1.0f` quando `amax < AMAX_MINIMO_NORMAL`)
 * @return bool `false` se algum elemento for não-finito (`NaN`/`Inf`), `true` caso contrário
 * @llmdoc Identidade bit a bit (`0 ULP`) com `quantizar_linha_bf16_para_int8_escalar`: testa máscara de expoente
 *   `0x7F800000`, reduz `amax` exato, multiplica por `127.0f / amax`, arredonda com `_MM_FROUND_TO_NEAREST_INT` (RNE)
 *   e satura em `[-127, 127]`.
 */
MK395_MISTRAL5_TARGET_AVX2
inline bool quantizar_linha_bf16_para_int8_avx2(const uint16_t* src, uint32_t colunas,
                                                int8_t* dst, float& escala_out) noexcept {
    const __m256i masc_exp = _mm256_set1_epi32(0x7F800000);
    const __m256i masc_abs = _mm256_set1_epi32(0x7FFFFFFF);
    __m256i acum_nf = _mm256_setzero_si256();
    __m256 vmax0 = _mm256_setzero_ps();
    __m256 vmax1 = _mm256_setzero_ps();

    uint32_t c = 0u;
    for (; c + 16u <= colunas; c += 16u) {
        const __m256i bruto = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + c));
        const __m128i h0 = _mm256_castsi256_si128(bruto);
        const __m128i h1 = _mm256_extracti128_si256(bruto, 1);
        const __m256i i0 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h0), 16);
        const __m256i i1 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h1), 16);
        const __m256i nf0 = _mm256_cmpeq_epi32(_mm256_and_si256(i0, masc_exp), masc_exp);
        const __m256i nf1 = _mm256_cmpeq_epi32(_mm256_and_si256(i1, masc_exp), masc_exp);
        acum_nf = _mm256_or_si256(acum_nf, _mm256_or_si256(nf0, nf1));
        vmax0 = _mm256_max_ps(vmax0, _mm256_castsi256_ps(_mm256_and_si256(i0, masc_abs)));
        vmax1 = _mm256_max_ps(vmax1, _mm256_castsi256_ps(_mm256_and_si256(i1, masc_abs)));
    }
    if (!_mm256_testz_si256(acum_nf, acum_nf)) {
        return false;
    }
    const __m256 vmax256 = _mm256_max_ps(vmax0, vmax1);
    const __m128 vmax128 = _mm_max_ps(_mm256_castps256_ps128(vmax256), _mm256_extractf128_ps(vmax256, 1));
    const __m128 vmax64 = _mm_max_ps(vmax128, _mm_movehl_ps(vmax128, vmax128));
    const __m128 vmax32 = _mm_max_ss(vmax64, _mm_shuffle_ps(vmax64, vmax64, 1));
    float amax = _mm_cvtss_f32(vmax32);
    for (; c < colunas; ++c) {
        const float v = host_bf16_para_f32(src[c]);
        if (!std::isfinite(v)) return false;
        amax = std::max(amax, std::fabs(v));
    }
    if (amax < AMAX_MINIMO_NORMAL) {
        escala_out = 1.0f;
        if (colunas > 0u) std::memset(dst, 0, colunas);
        return true;
    }
    const float s = amax / 127.0f;
    const float inv = 127.0f / amax;
    escala_out = s;

    const __m256 v_inv = _mm256_set1_ps(inv);
    const __m128i piso_i8 = _mm_set1_epi8(-127);
    uint32_t k = 0u;
    for (; k + 16u <= colunas; k += 16u) {
        const __m256i bruto = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + k));
        const __m128i h0 = _mm256_castsi256_si128(bruto);
        const __m128i h1 = _mm256_extracti128_si256(bruto, 1);
        const __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h0), 16));
        const __m256 f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h1), 16));
        const __m256 r0 = _mm256_round_ps(_mm256_mul_ps(f0, v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256 r1 = _mm256_round_ps(_mm256_mul_ps(f1, v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256i q0 = _mm256_cvttps_epi32(r0);
        const __m256i q1 = _mm256_cvttps_epi32(r1);
        const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), _MM_SHUFFLE(3, 1, 2, 0));
        const __m128i p8_bruto = _mm_packs_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
        const __m128i p8 = _mm_max_epi8(p8_bruto, piso_i8);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + k), p8);
    }
    for (; k < colunas; ++k) {
        const int qi = static_cast<int>(std::lrintf(host_bf16_para_f32(src[k]) * inv));
        dst[k] = static_cast<int8_t>(std::clamp(qi, -127, 127));
    }
    return true;
}
#endif

/**
 * Quantiza um grupo de `32` floats para códigos `E2M1` (`4 bits`) sob o expoente candidato `cand` pelo caminho escalar.
 *
 * @param vals `32` valores FP32 do grupo
 * @param cand expoente `UE8M0` candidato em `[1, 240]`
 * @param cods recebe os `32` códigos `E2M1` (`0..15`)
 * @return float erro quadrático acumulado (`MSE`) na ordem estrita `0..31`
 * @llmdoc Usa limiares de ponto médio com desempate para código par.
 */
inline float quantizar_grupo_mxfp4_escalar(const float (&vals)[32], uint8_t cand, uint8_t (&cods)[32]) noexcept {
    constexpr float TAB_E2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float esc = std::ldexp(1.0f, int(cand) - 127);
    const float inv_esc = std::ldexp(1.0f, 127 - int(cand));
    float mse = 0.0f;
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float v = vals[i] * inv_esc;
        const uint8_t sinal = (v < 0.0f) ? 8u : 0u;
        const float av = std::fabs(v);
        uint8_t mag = 7u;
        if (av <= 0.25f) mag = 0u;
        else if (av < 0.75f) mag = 1u;
        else if (av <= 1.25f) mag = 2u;
        else if (av < 1.75f) mag = 3u;
        else if (av <= 2.5f) mag = 4u;
        else if (av < 3.5f) mag = 5u;
        else if (av <= 5.0f) mag = 6u;
        cods[i] = (mag == 0u) ? 0u : static_cast<uint8_t>(sinal | mag);
        const float q_abs = TAB_E2M1[mag] * esc;
        const float q_val = (sinal != 0u) ? -q_abs : q_abs;
        const float diff = vals[i] - q_val;
        mse += diff * diff;
    }
    return mse;
}

/**
 * Empacota `32` códigos `E2M1` de 4 bits em `16` bytes (`nibble` baixo = índice par).
 *
 * @param cods `32` códigos de 4 bits
 * @param dst16 buffer destino de `16` bytes
 * @return void
 * @llmdoc Helper escalar de referência para OCP MXFP4 bloco 32.
 */
inline void empacotar16_mxfp4_escalar(const uint8_t (&cods)[32], uint8_t* dst16) noexcept {
    for (uint32_t b = 0u; b < 16u; ++b) {
        dst16[b] = static_cast<uint8_t>((cods[2u * b] & 0x0Fu) | ((cods[2u * b + 1u] & 0x0Fu) << 4));
    }
}

/**
 * Quantiza uma linha `BF16[colunas]` (`colunas % 32 == 0`) em `MXFP4` pelo caminho escalar.
 *
 * @param src ponteiro `BF16[colunas]` da linha
 * @param grupos número de blocos de `32` colunas (`colunas / 32`)
 * @param dst_p destino empacotado `uint8_t[colunas / 2]`
 * @param dst_s destino de escalas `uint8_t[grupos]`
 * @param dst_tetos destino opcional `uint8_t[grupos]` com `e8m0_ceil` quando `por_coluna == true` (ou `nullptr`)
 * @return bool `false` se encontrar valor não-finito, `true` caso contrário
 * @llmdoc Preserva 100% da decisão entre `e8m0_ceil` e `e8m0_ceil - 1`.
 */
inline bool quantizar_linha_bf16_para_mxfp4_escalar(const uint16_t* src, uint32_t grupos,
                                                    uint8_t* dst_p, uint8_t* dst_s,
                                                    uint8_t* dst_tetos) noexcept {
    for (uint32_t g = 0u; g < grupos; ++g) {
        float amax = 0.0f;
        float vals[32];
        for (uint32_t i = 0u; i < 32u; ++i) {
            const float v = host_bf16_para_f32(src[g * 32u + i]);
            if (!std::isfinite(v)) return false;
            vals[i] = v;
            amax = std::max(amax, std::fabs(v));
        }
        if (amax < AMAX_MINIMO_NORMAL) {
            dst_s[g] = 0u;
            if (dst_tetos) dst_tetos[g] = 0u;
            std::memset(dst_p + g * 16u, 0, 16u);
            continue;
        }
        uint32_t bits_max = 0u;
        std::memcpy(&bits_max, &amax, 4);
        const int exp_max = int((bits_max >> 23) & 0xFFu) - 127;
        const int exp_s_ceil = (amax > 6.0f * std::ldexp(1.0f, exp_max - 2)) ? (exp_max - 1) : (exp_max - 2);
        const uint8_t e8m0_ceil = static_cast<uint8_t>(std::clamp(exp_s_ceil + 127, 1, 240));
        if (dst_tetos) dst_tetos[g] = e8m0_ceil;
        uint8_t melhor_c[32];
        float melhor_mse = quantizar_grupo_mxfp4_escalar(vals, e8m0_ceil, melhor_c);
        uint8_t melhor_e = e8m0_ceil;
        if (e8m0_ceil > 1u) {
            const uint8_t cand1 = static_cast<uint8_t>(e8m0_ceil - 1u);
            const float esc1 = std::ldexp(1.0f, int(cand1) - 127);
            if (amax <= 7.25f * esc1) {
                uint8_t cand_c[32];
                const float mse1 = quantizar_grupo_mxfp4_escalar(vals, cand1, cand_c);
                if (mse1 < melhor_mse) {
                    melhor_mse = mse1;
                    melhor_e = cand1;
                    std::memcpy(melhor_c, cand_c, 32u);
                }
            }
        }
        dst_s[g] = melhor_e;
        empacotar16_mxfp4_escalar(melhor_c, dst_p + g * 16u);
    }
    return true;
}

/**
 * Referência escalar integral single-thread de `quantizar_bf16_para_mxfp4_host` para verificação bit a bit (`0 ULP`).
 *
 * @param bf16 matriz `BF16[linhas * colunas]`
 * @param linhas número de linhas `N`
 * @param colunas número de colunas `K` (`% 32 == 0`)
 * @param nome etiqueta diagnóstica
 * @param por_coluna ativa ajuste de faixa de 4 bits por coluna (`maior - menor <= 15`)
 * @return MatrizMXFP4Host resultado escalar canônico
 * @throws std::runtime_error se `colunas % 32 != 0` ou houver valor não-finito
 * @llmdoc Mantém a implementação escalar original para auditoria `memcmp == 0`.
 */
inline MatrizMXFP4Host quantizar_bf16_para_mxfp4_escalar_referencia(const uint16_t* bf16, uint32_t linhas,
                                                                    uint32_t colunas, const std::string& nome,
                                                                    bool por_coluna = false) {
    if (colunas % 32u != 0u) {
        throw std::runtime_error("MXFP4 requires a column count that is a multiple of 32 in " + nome);
    }
    const uint32_t grupos = colunas / 32u;
    MatrizMXFP4Host out;
    out.dados.resize(size_t(linhas) * (colunas / 2u));
    out.escalas.resize(size_t(linhas) * grupos);
    std::vector<uint8_t> tetos;
    if (por_coluna) tetos.resize(size_t(linhas) * grupos);
    for (uint32_t r = 0u; r < linhas; ++r) {
        uint8_t* ptr_teto = por_coluna ? (tetos.data() + size_t(r) * grupos) : nullptr;
        if (!quantizar_linha_bf16_para_mxfp4_escalar(
                bf16 + size_t(r) * colunas, grupos,
                out.dados.data() + size_t(r) * (colunas / 2u),
                out.escalas.data() + size_t(r) * grupos, ptr_teto)) {
            throw std::runtime_error("non-finite value in " + nome);
        }
    }
    if (por_coluna && linhas > 0u) {
        for (uint32_t g = 0u; g < grupos; ++g) {
            uint8_t menor = 255u, maior = 0u;
            for (uint32_t r = 0u; r < linhas; ++r) {
                const uint8_t e = out.escalas[size_t(r) * grupos + g];
                menor = std::min(menor, e);
                maior = std::max(maior, e);
            }
            if (maior - menor <= 15) continue;
            for (uint32_t r = 0u; r < linhas; ++r) {
                const size_t idx = size_t(r) * grupos + g;
                const uint8_t e = out.escalas[idx];
                const uint8_t teto = tetos[idx];
                if (e < teto && int(maior) - int(e) > 15) {
                    float vals[32];
                    const uint16_t* src = bf16 + size_t(r) * colunas + g * 32u;
                    for (uint32_t i = 0u; i < 32u; ++i) vals[i] = host_bf16_para_f32(src[i]);
                    uint8_t cods[32];
                    (void)quantizar_grupo_mxfp4_escalar(vals, teto, cods);
                    out.escalas[idx] = teto;
                    empacotar16_mxfp4_escalar(cods, out.dados.data() + size_t(r) * (colunas / 2u) + g * 16u);
                }
            }
        }
    }
    return out;
}

#if MK395_MISTRAL5_HOST_X86_64
/**
 * Quantiza um grupo de `32` valores FP32 (em `4 × __m256`) para `16` bytes `MXFP4` sob o candidato `cand` via `AVX2`.
 *
 * @param vals `4` vetores `__m256` contendo os `32` elementos do grupo
 * @param cand expoente candidato `UE8M0` em `[1, 240]`
 * @param dst16 destino de `16` bytes empacotados (`2` nibbles E2M1 por byte)
 * @return float erro quadrático (`MSE`) somado na ordem estrita `0..31` (`0 ULP` contra o caminho escalar)
 * @llmdoc Elimina `std::ldexp` e desvios condicionais usando soma de máscaras de comparação e `_mm256_permutevar8x32_ps`.
 */
MK395_MISTRAL5_TARGET_AVX2
inline float quantizar_grupo_mxfp4_avx2(const __m256 (&vals)[4], uint8_t cand, uint8_t* dst16) noexcept {
    const float esc = pot2_e8m0_f32(int(cand));
    const float inv_esc = pot2_e8m0_f32(254 - int(cand));
    const __m256 v_esc = _mm256_set1_ps(esc);
    const __m256 v_inv = _mm256_set1_ps(inv_esc);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_mzero = _mm256_set1_ps(-0.0f);
    const __m256 t0 = _mm256_set1_ps(0.25f);
    const __m256 t1 = _mm256_set1_ps(0.75f);
    const __m256 t2 = _mm256_set1_ps(1.25f);
    const __m256 t3 = _mm256_set1_ps(1.75f);
    const __m256 t4 = _mm256_set1_ps(2.5f);
    const __m256 t5 = _mm256_set1_ps(3.5f);
    const __m256 t6 = _mm256_set1_ps(5.0f);
    const __m256 tab_e2m1 = _mm256_setr_ps(0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f);
    const __m256i v_oito = _mm256_set1_epi32(8);
    const __m256i izero = _mm256_setzero_si256();

    __m256i cods_v[4];
    alignas(32) float d2_buf[32];
    for (int k = 0; k < 4; ++k) {
        const __m256 v = _mm256_mul_ps(vals[k], v_inv);
        const __m256 m_neg = _mm256_cmp_ps(v, v_zero, _CMP_LT_OQ);
        const __m256 av = _mm256_andnot_ps(v_mzero, v);
        __m256i mag = izero;
        mag = _mm256_sub_epi32(mag, _mm256_castps_si256(_mm256_cmp_ps(av, t0, _CMP_GT_OQ)));
        mag = _mm256_sub_epi32(mag, _mm256_castps_si256(_mm256_cmp_ps(av, t1, _CMP_GE_OQ)));
        mag = _mm256_sub_epi32(mag, _mm256_castps_si256(_mm256_cmp_ps(av, t2, _CMP_GT_OQ)));
        mag = _mm256_sub_epi32(mag, _mm256_castps_si256(_mm256_cmp_ps(av, t3, _CMP_GE_OQ)));
        mag = _mm256_sub_epi32(mag, _mm256_castps_si256(_mm256_cmp_ps(av, t4, _CMP_GT_OQ)));
        mag = _mm256_sub_epi32(mag, _mm256_castps_si256(_mm256_cmp_ps(av, t5, _CMP_GE_OQ)));
        mag = _mm256_sub_epi32(mag, _mm256_castps_si256(_mm256_cmp_ps(av, t6, _CMP_GT_OQ)));
        const __m256i sinal = _mm256_and_si256(_mm256_castps_si256(m_neg), v_oito);
        const __m256i nz = _mm256_cmpgt_epi32(mag, izero);
        cods_v[k] = _mm256_and_si256(_mm256_or_si256(sinal, mag), nz);

        const __m256 q_abs = _mm256_mul_ps(_mm256_permutevar8x32_ps(tab_e2m1, mag), v_esc);
        const __m256 q_val = _mm256_or_ps(q_abs, _mm256_and_ps(m_neg, v_mzero));
        const __m256 diff = _mm256_sub_ps(vals[k], q_val);
        _mm256_store_ps(d2_buf + k * 8, _mm256_mul_ps(diff, diff));
    }
    const __m256i p16_01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(cods_v[0], cods_v[1]), _MM_SHUFFLE(3, 1, 2, 0));
    const __m256i p16_23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(cods_v[2], cods_v[3]), _MM_SHUFFLE(3, 1, 2, 0));
    const __m256i p8_32 = _mm256_permute4x64_epi64(_mm256_packus_epi16(p16_01, p16_23), _MM_SHUFFLE(3, 1, 2, 0));
    const __m256i nib16 = _mm256_or_si256(_mm256_and_si256(p8_32, _mm256_set1_epi16(0x000F)),
                                          _mm256_srli_epi16(p8_32, 4));
    const __m128i emp16 = _mm_packus_epi16(_mm256_castsi256_si128(nib16), _mm256_extracti128_si256(nib16, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst16), emp16);

    float mse = 0.0f;
    for (int i = 0; i < 32; ++i) {
        mse += d2_buf[i];
    }
    return mse;
}

/**
 * Quantiza uma linha `BF16[grupos * 32]` em `MXFP4` via `AVX2` com paridade bit a bit (`0 ULP`).
 *
 * @param src ponteiro `BF16[grupos * 32]` da linha
 * @param grupos número de grupos de `32` colunas
 * @param dst_p destino empacotado `uint8_t[grupos * 16]`
 * @param dst_s destino de escalas `uint8_t[grupos]`
 * @param dst_tetos destino opcional `uint8_t[grupos]` com `e8m0_ceil` (ou `nullptr`)
 * @return bool `false` se encontrar valor não-finito, `true` caso contrário
 * @llmdoc Converte `32` BF16 em `4 × __m256`, valida finitude em registrador e escolhe entre `e8m0_ceil` e `e8m0_ceil - 1`.
 */
MK395_MISTRAL5_TARGET_AVX2
inline bool quantizar_linha_bf16_para_mxfp4_avx2(const uint16_t* src, uint32_t grupos,
                                                 uint8_t* dst_p, uint8_t* dst_s,
                                                 uint8_t* dst_tetos) noexcept {
    const __m256i masc_exp = _mm256_set1_epi32(0x7F800000);
    const __m256i masc_abs = _mm256_set1_epi32(0x7FFFFFFF);
    for (uint32_t g = 0u; g < grupos; ++g) {
        const uint16_t* g_src = src + g * 32u;
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g_src));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g_src + 16u));
        const __m256i i0 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(b0)), 16);
        const __m256i i1 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(b0, 1)), 16);
        const __m256i i2 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(b1)), 16);
        const __m256i i3 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(b1, 1)), 16);
        const __m256i nf01 = _mm256_or_si256(_mm256_cmpeq_epi32(_mm256_and_si256(i0, masc_exp), masc_exp),
                                             _mm256_cmpeq_epi32(_mm256_and_si256(i1, masc_exp), masc_exp));
        const __m256i nf23 = _mm256_or_si256(_mm256_cmpeq_epi32(_mm256_and_si256(i2, masc_exp), masc_exp),
                                             _mm256_cmpeq_epi32(_mm256_and_si256(i3, masc_exp), masc_exp));
        const __m256i nf = _mm256_or_si256(nf01, nf23);
        if (!_mm256_testz_si256(nf, nf)) {
            return false;
        }
        const __m256 vals[4] = {
            _mm256_castsi256_ps(i0),
            _mm256_castsi256_ps(i1),
            _mm256_castsi256_ps(i2),
            _mm256_castsi256_ps(i3),
        };
        const __m256 m01 = _mm256_max_ps(_mm256_castsi256_ps(_mm256_and_si256(i0, masc_abs)),
                                         _mm256_castsi256_ps(_mm256_and_si256(i1, masc_abs)));
        const __m256 m23 = _mm256_max_ps(_mm256_castsi256_ps(_mm256_and_si256(i2, masc_abs)),
                                         _mm256_castsi256_ps(_mm256_and_si256(i3, masc_abs)));
        const __m256 vmax256 = _mm256_max_ps(m01, m23);
        const __m128 vmax128 = _mm_max_ps(_mm256_castps256_ps128(vmax256), _mm256_extractf128_ps(vmax256, 1));
        const __m128 vmax64 = _mm_max_ps(vmax128, _mm_movehl_ps(vmax128, vmax128));
        const __m128 vmax32 = _mm_max_ss(vmax64, _mm_shuffle_ps(vmax64, vmax64, 1));
        const float amax = _mm_cvtss_f32(vmax32);

        if (amax < AMAX_MINIMO_NORMAL) {
            dst_s[g] = 0u;
            if (dst_tetos) dst_tetos[g] = 0u;
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_p + g * 16u), _mm_setzero_si128());
            continue;
        }
        uint32_t bits_max = 0u;
        std::memcpy(&bits_max, &amax, 4);
        const int exp_max = int((bits_max >> 23) & 0xFFu) - 127;
        const int exp_s_ceil = (amax > 6.0f * pot2_e8m0_f32(exp_max + 125)) ? (exp_max - 1) : (exp_max - 2);
        const uint8_t e8m0_ceil = static_cast<uint8_t>(std::clamp(exp_s_ceil + 127, 1, 240));
        if (dst_tetos) dst_tetos[g] = e8m0_ceil;

        float melhor_mse = quantizar_grupo_mxfp4_avx2(vals, e8m0_ceil, dst_p + g * 16u);
        uint8_t melhor_e = e8m0_ceil;
        if (e8m0_ceil > 1u) {
            const uint8_t cand1 = static_cast<uint8_t>(e8m0_ceil - 1u);
            const float esc1 = pot2_e8m0_f32(int(cand1));
            if (amax <= 7.25f * esc1) {
                uint8_t cand_pac[16];
                const float mse1 = quantizar_grupo_mxfp4_avx2(vals, cand1, cand_pac);
                if (mse1 < melhor_mse) {
                    melhor_mse = mse1;
                    melhor_e = cand1;
                    std::memcpy(dst_p + g * 16u, cand_pac, 16u);
                }
            }
        }
        dst_s[g] = melhor_e;
    }
    return true;
}

/**
 * Requantiza um único grupo de `32` BF16 para um expoente `teto` fixo via `AVX2` (usado no ajuste `por_coluna`).
 *
 * @param g_src ponteiro `BF16[32]`
 * @param teto expoente `UE8M0` alvo
 * @param dst16 destino empacotado de `16` bytes
 * @return void
 * @llmdoc Mantém paridade bit a bit na segunda passada de `por_coluna`.
 */
MK395_MISTRAL5_TARGET_AVX2
inline void requantizar_grupo_teto_mxfp4_avx2(const uint16_t* g_src, uint8_t teto, uint8_t* dst16) noexcept {
    const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g_src));
    const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g_src + 16u));
    const __m256 vals[4] = {
        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(b0)), 16)),
        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(b0, 1)), 16)),
        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(b1)), 16)),
        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(b1, 1)), 16)),
    };
    (void)quantizar_grupo_mxfp4_avx2(vals, teto, dst16);
}
#endif

/**
 * Guarda RAII que aguarda (`join()`) todas as threads `joinable()` de `threads` na saída normal ou por exceção.
 *
 * @llmdoc Impede `std::terminate` caso `std::vector<std::thread>::emplace_back` lance `std::system_error` após já ter
 *   criado uma ou mais threads auxiliares de quantização.
 */
struct GuardaJoinThreadsQuantMistral5 {
    std::vector<std::thread>& threads;

    /**
     * Sincroniza todas as threads auxiliares já iniciadas antes da destruição do vetor.
     *
     * @llmdoc Destrutor `noexcept` seguro durante stack unwinding.
     */
    ~GuardaJoinThreadsQuantMistral5() noexcept {
        for (auto& th : threads) {
            if (th.joinable()) th.join();
        }
    }
};

}  // namespace detalhe_cpu_mistral5

/**
 * Quantiza uma matriz BF16 `[linhas, colunas]` no host para `INT8` simétrico por canal (`[-127, 127]`), sem tocar GPU.
 *
 * @param bf16 buffer host `[linhas * colunas]`
 * @param linhas número de linhas N
 * @param colunas número de colunas K
 * @param nome etiqueta para erro
 * @return MatrizINT8Host buffers quantizados prontos para cópia H2D
 * @throws std::runtime_error em elemento não-finito
 * @llmdoc Livre de estado compartilhado (thread-safe para quantização paralela entre shards), com caminho `AVX2`
 *   (`0 ULP`) e paralelismo intra-matriz em tensores densos grandes (`>= 2M` elementos). Linhas com
 *   `amax < AMAX_MINIMO_NORMAL` recebem `s = 1.0f` e `int8 = 0`, impedindo overflow em subnormais BF16.
 */
inline MatrizINT8Host quantizar_bf16_para_int8_host(const uint16_t* bf16, uint32_t linhas, uint32_t colunas,
                                                    const std::string& nome) {
    MatrizINT8Host out;
    out.dados.resize(size_t(linhas) * colunas);
    out.escalas.resize(linhas);
    if (linhas == 0u) return out;

#if MK395_MISTRAL5_HOST_X86_64
    const bool usar_avx2 = detalhe_cpu_mistral5::cpu_suporta_avx2();
#endif
    auto processar_faixa = [&](uint32_t r_ini, uint32_t r_fim, std::atomic<bool>* erro_nf) noexcept -> bool {
        for (uint32_t r = r_ini; r < r_fim; ++r) {
            if (erro_nf && (r & 15u) == 0u && erro_nf->load(std::memory_order_relaxed)) return false;
            const uint16_t* src = bf16 + size_t(r) * colunas;
            int8_t* dst = out.dados.data() + size_t(r) * colunas;
            bool ok = false;
#if MK395_MISTRAL5_HOST_X86_64
            if (usar_avx2) {
                ok = detalhe_cpu_mistral5::quantizar_linha_bf16_para_int8_avx2(src, colunas, dst, out.escalas[r]);
            } else
#endif
            {
                ok = detalhe_cpu_mistral5::quantizar_linha_bf16_para_int8_escalar(src, colunas, dst, out.escalas[r]);
            }
            if (!ok) {
                if (erro_nf) erro_nf->store(true, std::memory_order_relaxed);
                return false;
            }
        }
        return true;
    };

    const uint32_t n_threads = detalhe_cpu_mistral5::escolher_threads_quantizacao(linhas, colunas);
    if (n_threads <= 1u) {
        if (!processar_faixa(0u, linhas, nullptr)) {
            throw std::runtime_error("non-finite value in " + nome);
        }
        return out;
    }

    std::atomic<bool> erro_nf{false};
    {
        std::vector<std::thread> aux;
        detalhe_cpu_mistral5::GuardaJoinThreadsQuantMistral5 guarda_join{aux};
        aux.reserve(n_threads - 1u);
        const uint32_t fatia = (linhas + n_threads - 1u) / n_threads;
        for (uint32_t t = 0u; t + 1u < n_threads; ++t) {
            const uint32_t r_ini = std::min<uint32_t>(linhas, t * fatia);
            const uint32_t r_fim = std::min<uint32_t>(linhas, r_ini + fatia);
            if (r_ini < r_fim) {
                aux.emplace_back([&, r_ini, r_fim]() { (void)processar_faixa(r_ini, r_fim, &erro_nf); });
            }
        }
        const uint32_t r_ini_ult = std::min<uint32_t>(linhas, (n_threads - 1u) * fatia);
        if (r_ini_ult < linhas) {
            (void)processar_faixa(r_ini_ult, linhas, &erro_nf);
        }
    }
    if (erro_nf.load(std::memory_order_relaxed)) {
        throw std::runtime_error("non-finite value in " + nome);
    }
    return out;
}

/**
 * Quantiza uma matriz BF16 `[linhas, colunas]` (`colunas % 32 == 0`) no host para OCP MXFP4 (E2M1 + UE8M0), sem GPU.
 *
 * @param bf16 buffer host `[linhas * colunas]`
 * @param linhas número de linhas N
 * @param colunas número de colunas K (múltiplo de 32)
 * @param nome etiqueta para erro
 * @param por_coluna verdadeiro em matrizes `w2` que também geram `empacotar_escalas_coluna` (respeitando `maior - menor <= 15`)
 * @return MatrizMXFP4Host buffers empacotados prontos para cópia H2D
 * @throws std::runtime_error em K não múltiplo de 32 ou valor não-finito
 * @llmdoc Livre de estado compartilhado (thread-safe para quantização paralela entre shards), com caminho `AVX2`
 *   (`0 ULP`) e paralelismo intra-matriz em tensores densos grandes. Avalia os 2 expoentes `E8M0` vizinhos
 *   (`e8m0_ceil` e `e8m0_ceil - 1`) pelos pontos médios E2M1 com desempate para código par, escolhendo o de menor
 *   erro quadrático (MSE) e revertendo ao teto apenas linhas que estourariam a faixa de 4 bits por coluna.
 */
inline MatrizMXFP4Host quantizar_bf16_para_mxfp4_host(const uint16_t* bf16, uint32_t linhas, uint32_t colunas,
                                                      const std::string& nome, bool por_coluna = false) {
    if (colunas % 32u != 0u) {
        throw std::runtime_error("MXFP4 requires a column count that is a multiple of 32 in " + nome);
    }
    const uint32_t grupos = colunas / 32u;
    MatrizMXFP4Host out;
    out.dados.resize(size_t(linhas) * (colunas / 2u));
    out.escalas.resize(size_t(linhas) * grupos);
    if (linhas == 0u || colunas == 0u) return out;
    std::vector<uint8_t> tetos;
    if (por_coluna) tetos.resize(size_t(linhas) * grupos);

#if MK395_MISTRAL5_HOST_X86_64
    const bool usar_avx2 = detalhe_cpu_mistral5::cpu_suporta_avx2();
#endif
    auto processar_faixa = [&](uint32_t r_ini, uint32_t r_fim, std::atomic<bool>* erro_nf) noexcept -> bool {
        for (uint32_t r = r_ini; r < r_fim; ++r) {
            if (erro_nf && (r & 15u) == 0u && erro_nf->load(std::memory_order_relaxed)) return false;
            const uint16_t* src = bf16 + size_t(r) * colunas;
            uint8_t* dst_p = out.dados.data() + size_t(r) * (colunas / 2u);
            uint8_t* dst_s = out.escalas.data() + size_t(r) * grupos;
            uint8_t* dst_t = por_coluna ? (tetos.data() + size_t(r) * grupos) : nullptr;
            bool ok = false;
#if MK395_MISTRAL5_HOST_X86_64
            if (usar_avx2) {
                ok = detalhe_cpu_mistral5::quantizar_linha_bf16_para_mxfp4_avx2(src, grupos, dst_p, dst_s, dst_t);
            } else
#endif
            {
                ok = detalhe_cpu_mistral5::quantizar_linha_bf16_para_mxfp4_escalar(src, grupos, dst_p, dst_s, dst_t);
            }
            if (!ok) {
                if (erro_nf) erro_nf->store(true, std::memory_order_relaxed);
                return false;
            }
        }
        return true;
    };

    const uint32_t n_threads = detalhe_cpu_mistral5::escolher_threads_quantizacao(linhas, colunas);
    if (n_threads <= 1u) {
        if (!processar_faixa(0u, linhas, nullptr)) {
            throw std::runtime_error("non-finite value in " + nome);
        }
    } else {
        std::atomic<bool> erro_nf{false};
        {
            std::vector<std::thread> aux;
            detalhe_cpu_mistral5::GuardaJoinThreadsQuantMistral5 guarda_join{aux};
            aux.reserve(n_threads - 1u);
            const uint32_t fatia = (linhas + n_threads - 1u) / n_threads;
            for (uint32_t t = 0u; t + 1u < n_threads; ++t) {
                const uint32_t r_ini = std::min<uint32_t>(linhas, t * fatia);
                const uint32_t r_fim = std::min<uint32_t>(linhas, r_ini + fatia);
                if (r_ini < r_fim) {
                    aux.emplace_back([&, r_ini, r_fim]() { (void)processar_faixa(r_ini, r_fim, &erro_nf); });
                }
            }
            const uint32_t r_ini_ult = std::min<uint32_t>(linhas, (n_threads - 1u) * fatia);
            if (r_ini_ult < linhas) {
                (void)processar_faixa(r_ini_ult, linhas, &erro_nf);
            }
        }
        if (erro_nf.load(std::memory_order_relaxed)) {
            throw std::runtime_error("non-finite value in " + nome);
        }
    }

    if (por_coluna && linhas > 0u) {
        for (uint32_t g = 0u; g < grupos; ++g) {
            uint8_t menor = 255u, maior = 0u;
            for (uint32_t r = 0u; r < linhas; ++r) {
                const uint8_t e = out.escalas[size_t(r) * grupos + g];
                menor = std::min(menor, e);
                maior = std::max(maior, e);
            }
            if (maior - menor <= 15) continue;
            for (uint32_t r = 0u; r < linhas; ++r) {
                const size_t idx = size_t(r) * grupos + g;
                const uint8_t e = out.escalas[idx];
                const uint8_t teto = tetos[idx];
                if (e < teto && int(maior) - int(e) > 15) {
                    const uint16_t* src = bf16 + size_t(r) * colunas + g * 32u;
                    uint8_t* dst16 = out.dados.data() + size_t(r) * (colunas / 2u) + g * 16u;
#if MK395_MISTRAL5_HOST_X86_64
                    if (usar_avx2) {
                        detalhe_cpu_mistral5::requantizar_grupo_teto_mxfp4_avx2(src, teto, dst16);
                    } else
#endif
                    {
                        float vals[32];
                        for (uint32_t i = 0u; i < 32u; ++i) vals[i] = host_bf16_para_f32(src[i]);
                        uint8_t cods[32];
                        (void)detalhe_cpu_mistral5::quantizar_grupo_mxfp4_escalar(vals, teto, cods);
                        detalhe_cpu_mistral5::empacotar16_mxfp4_escalar(cods, dst16);
                    }
                    out.escalas[idx] = teto;
                }
            }
        }
    }
    return out;
}

/**
 * Aloca e sobe uma matriz INT8 já quantizada no host para `PesosMistral5GPU`.
 *
 * @param pesos contêiner RAII dono das alocações HIP
 * @param host buffers quantizados no host
 * @param linhas número de linhas N
 * @param colunas número de colunas K
 * @param nome etiqueta diagnóstica
 * @param preferir_seg0_dados verdadeiro para priorizar `Segment 0` nos dados da matriz (escalas sempre priorizam `Segment 0`)
 * @return MatrizDensaGPU descritor pronto na GPU
 * @llmdoc Aloca `escalas_f32` (e opcionalmente `dados` das projeções quentes) nas fatias de `Segment 0`, mantendo as
 *   matrizes largas nos super-slabs contíguos de `512 MiB` alinhados a `2 MiB`.
 */
inline MatrizDensaGPU subir_matriz_int8_gpu(PesosMistral5GPU& pesos, const MatrizINT8Host& host,
                                            uint32_t linhas, uint32_t colunas, const std::string& nome,
                                            bool preferir_seg0_dados = false) {
    MatrizDensaGPU m{};
    m.formato = FormatoMatrizDensa::INT8PorCanal;
    m.linhas = linhas;
    m.colunas = colunas;
    m.dados = static_cast<uint8_t*>(pesos.alocar(host.dados.size(), nome + ".int8", false, preferir_seg0_dados));
    m.escalas_f32 = static_cast<float*>(pesos.alocar(host.escalas.size() * sizeof(float), nome + ".esc", false, true));
    if (hipMemcpy(m.dados, host.dados.data(), host.dados.size(), hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(m.escalas_f32, host.escalas.data(), host.escalas.size() * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
        throw std::runtime_error("hipMemcpy failed at " + nome);
    }
    return m;
}

/**
 * Sobe uma faixa de linhas INT8 já quantizada no host para o deslocamento `linha_ini` de `dst`.
 *
 * @param dst matriz densa INT8 pré-alocada na GPU
 * @param linha_ini linha inicial em `dst`
 * @param host buffers quantizados no host
 * @param linhas número de linhas da submatriz
 * @param colunas número de colunas (`== dst.colunas`)
 * @param nome etiqueta diagnóstica
 * @return void
 */
inline void subir_faixa_int8_gpu(MatrizDensaGPU& dst, uint32_t linha_ini, const MatrizINT8Host& host,
                                 uint32_t linhas, uint32_t colunas, const std::string& nome) {
    if (dst.formato != FormatoMatrizDensa::INT8PorCanal || dst.colunas != colunas || linha_ini + linhas > dst.linhas) {
        throw std::runtime_error("subir_faixa_int8_gpu: invalid target bounds at " + nome);
    }
    if (hipMemcpy(dst.dados + size_t(linha_ini) * colunas, host.dados.data(), host.dados.size(), hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(dst.escalas_f32 + linha_ini, host.escalas.data(), host.escalas.size() * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
        throw std::runtime_error("hipMemcpy failed at " + nome);
    }
}

/**
 * Aloca e sobe uma matriz MXFP4 já quantizada no host para `PesosMistral5GPU`.
 *
 * @param pesos contêiner RAII dono das alocações HIP
 * @param host buffers quantizados no host
 * @param linhas número de linhas N
 * @param colunas número de colunas K (múltiplo de 32)
 * @param nome etiqueta diagnóstica
 * @param preferir_seg0_dados verdadeiro para priorizar `Segment 0` nos dados da matriz
 * @return MatrizDensaGPU descritor pronto na GPU
 * @llmdoc Prioriza `Segment 0` para `escalas_e8m0` pequenas (`<= 1 MiB`) e projeções quentes selecionadas, mantendo as
 *   matrizes largas nos super-slabs contíguos de `512 MiB` alinhados a `2 MiB`.
 */
inline MatrizDensaGPU subir_matriz_mxfp4_gpu(PesosMistral5GPU& pesos, const MatrizMXFP4Host& host,
                                             uint32_t linhas, uint32_t colunas, const std::string& nome,
                                             bool preferir_seg0_dados = false) {
    MatrizDensaGPU m{};
    m.formato = FormatoMatrizDensa::MXFP4Bloco32;
    m.linhas = linhas;
    m.colunas = colunas;
    m.dados = static_cast<uint8_t*>(pesos.alocar(host.dados.size(), nome + ".mxfp4", false, preferir_seg0_dados));
    m.escalas_e8m0 = static_cast<uint8_t*>(
        pesos.alocar(host.escalas.size(), nome + ".e8m0", false, host.escalas.size() <= (1ull << 20)));
    if (hipMemcpy(m.dados, host.dados.data(), host.dados.size(), hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(m.escalas_e8m0, host.escalas.data(), host.escalas.size(), hipMemcpyHostToDevice) != hipSuccess) {
        throw std::runtime_error("hipMemcpy failed at " + nome);
    }
    return m;
}

/**
 * Sobe uma faixa de linhas MXFP4 já quantizada no host para o deslocamento `linha_ini` de `dst`.
 *
 * @param dst matriz densa MXFP4 pré-alocada na GPU
 * @param linha_ini linha inicial em `dst`
 * @param host buffers quantizados no host
 * @param linhas número de linhas da submatriz
 * @param colunas número de colunas (`== dst.colunas`, múltiplo de 32)
 * @param nome etiqueta diagnóstica
 * @return void
 */
inline void subir_faixa_mxfp4_gpu(MatrizDensaGPU& dst, uint32_t linha_ini, const MatrizMXFP4Host& host,
                                  uint32_t linhas, uint32_t colunas, const std::string& nome) {
    if (dst.formato != FormatoMatrizDensa::MXFP4Bloco32 || dst.colunas != colunas ||
        (colunas % 32u) != 0u || linha_ini + linhas > dst.linhas) {
        throw std::runtime_error("subir_faixa_mxfp4_gpu: invalid target bounds at " + nome);
    }
    const uint32_t grupos = colunas / 32u;
    if (hipMemcpy(dst.dados + size_t(linha_ini) * (colunas / 2u), host.dados.data(), host.dados.size(), hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(dst.escalas_e8m0 + size_t(linha_ini) * grupos, host.escalas.data(), host.escalas.size(), hipMemcpyHostToDevice) != hipSuccess) {
        throw std::runtime_error("hipMemcpy failed at " + nome);
    }
}

/**
 * Copia um tensor bruto (BF16/F32) do host para um novo buffer HIP registrado em `pesos`.
 *
 * @param pesos contêiner RAII dono da alocação
 * @param dados bytes lidos do shard
 * @param bytes tamanho exato em bytes
 * @param nome etiqueta diagnóstica
 * @param preferir_seg0 verdadeiro para priorizar `Segment 0` (normas, conexões `wide_residual` e biases quentes)
 * @return void* ponteiro device preenchido
 * @llmdoc Sub-aloca tensores quentes pequenos no `Segment 0` e tensores grandes nos super-slabs de `512 MiB`.
 */
inline void* enviar_bruto_gpu(PesosMistral5GPU& pesos, const void* dados, size_t bytes, const std::string& nome,
                              bool preferir_seg0 = false) {
    void* dst = pesos.alocar(bytes, nome, false, preferir_seg0);
    if (hipMemcpy(dst, dados, bytes, hipMemcpyHostToDevice) != hipSuccess) {
        throw std::runtime_error("raw hipMemcpy failed at " + nome);
    }
    return dst;
}

/**
 * Comprime um banco de escalas `E8M0` dos 512 experts do Mistral 5 Nano via `Delta-E8M0` (`NUM_SB = 196608`)
 * com verificação de roundtrip `δ = 0`, libera imediatamente `bruto_bloco` (`48 MiB` individual) e sub-aloca o banco
 * comprimido permanente dentro do `SuperSlabPoolHostUnificado` de `pesos`.
 *
 * @param pesos contêiner RAII que sub-alocará o banco final em seus super-slabs de `512 MiB` alinhados a `2 MiB`
 * @param bruto_bloco bloco temporário individual do Pool Host Unificado (sempre liberado e zerado aqui, mesmo em exceção)
 * @param bytes_brutos tamanho do banco bruto (`50.331.648 B`)
 * @param nome etiqueta diagnóstica
 * @return uint8_t* ponteiro device final dentro do super-slab de `pesos`
 * @throws std::invalid_argument se `!pesos.delta_e8m0`
 * @throws std::runtime_error falha de compressão, roundtrip ou cópia HIP
 * @llmdoc Libera `bruto_bloco` de verdade via `liberar_pool_host_unificado` antes de sub-alocar o banco comprimido em
 *   `pesos.alocar(...)`, garantindo devolução imediata dos `48 MiB` brutos e zero `(hipMalloc)` avulso permanente.
 */
inline uint8_t* finalizar_banco_escalas_moe(PesosMistral5GPU& pesos, BlocoPoolHostUnificado& bruto_bloco,
                                            uint32_t bytes_brutos, const std::string& nome) {
    if (!pesos.delta_e8m0) {
        liberar_pool_host_unificado(bruto_bloco);
        throw std::invalid_argument("finalizar_banco_escalas_moe: Mistral 5 Nano requires delta_e8m0=true");
    }
    constexpr uint32_t SB = dimensoes_mistral5::MOE_W1_SB_POR_BANCO;
    uint8_t* comp_ptr = nullptr;
    try {
        const auto comp = ::mxfp4_delta_e8m0::comprimir_um_banco_moe_delta_e8m0_hip<SB>(
            static_cast<const uint8_t*>(bruto_bloco.ptr_gpu), bytes_brutos, nome);
        comp_ptr = comp.ptr_dev;
        liberar_pool_host_unificado(bruto_bloco);

        auto* dst_ptr = static_cast<uint8_t*>(pesos.alocar(comp.bytes_alinhados256, nome + ".delta_e8m0"));
        if (hipMemcpy(dst_ptr, comp_ptr, comp.bytes_alinhados256, hipMemcpyDeviceToDevice) != hipSuccess) {
            throw std::runtime_error("Delta-E8M0 D2D transfer failed at " + nome);
        }
        (void)hipFree(comp_ptr);
        comp_ptr = nullptr;

        if (bytes_brutos > comp.bytes_alinhados256) {
            pesos.bytes_economizados_delta += (bytes_brutos - comp.bytes_alinhados256);
        }
        return dst_ptr;
    } catch (...) {
        if (comp_ptr) (void)hipFree(comp_ptr);
        liberar_pool_host_unificado(bruto_bloco);
        throw;
    }
}

namespace detalhe_cpu_mistral5 {

/**
 * Referência escalar original de `transpor_mxfp4` para auditoria bit a bit (`memcmp == 0`).
 *
 * @param origem `[linhas, colunas / 2]` U8
 * @param destino `[colunas, linhas / 2]` U8
 * @param linhas múltiplo de 16
 * @param colunas múltiplo de 16
 * @return void
 * @throws std::runtime_error se `linhas` ou `colunas` não for múltiplo de 16
 * @llmdoc Preserva exatamente a implementação escalar original de referência.
 */
inline void transpor_mxfp4_escalar_referencia(const uint8_t* origem, uint8_t* destino, size_t linhas, size_t colunas) {
    const size_t BK = colunas / 2u, BL = linhas / 2u;
    if (BL % 8u != 0u || BK % 8u != 0u) throw std::runtime_error("transpor_mxfp4: dimensions must be multiples of 16");
    std::vector<uint8_t> pares(8u * 2u * BK);
    uint8_t* baixos = pares.data();
    uint8_t* altos = baixos + 8u * BK;
    for (size_t p0 = 0u; p0 < BL; p0 += 8u) {
        for (size_t p = 0u; p < 8u; ++p) {
            const uint8_t* a = origem + (2u * (p0 + p)) * BK;
            const uint8_t* b = a + BK;
            for (size_t j = 0u; j < BK; ++j) {
                baixos[p * BK + j] = uint8_t((a[j] & 0x0Fu) | (b[j] << 4));
                altos[p * BK + j] = uint8_t((a[j] >> 4) | (b[j] & 0xF0u));
            }
        }
        for (size_t metade = 0u; metade < 2u; ++metade) {
            const uint8_t* m = (metade == 0u) ? baixos : altos;
            for (size_t j0 = 0u; j0 < BK; j0 += 8u) {
                uint64_t x[8];
                for (size_t p = 0u; p < 8u; ++p) std::memcpy(&x[p], m + p * BK + j0, 8u);
                auto trocar = [&](size_t dist, uint32_t desloca, uint64_t mascara) {
                    for (size_t p = 0u; p < 8u; ++p) {
                        if (p & dist) continue;
                        const uint64_t d = ((x[p] >> desloca) ^ x[p + dist]) & mascara;
                        x[p] ^= d << desloca;
                        x[p + dist] ^= d;
                    }
                };
                trocar(4u, 32u, 0x00000000FFFFFFFFull);
                trocar(2u, 16u, 0x0000FFFF0000FFFFull);
                trocar(1u, 8u, 0x00FF00FF00FF00FFull);
                for (size_t c = 0u; c < 8u; ++c) std::memcpy(destino + (2u * (j0 + c) + metade) * BL + p0, &x[c], 8u);
            }
        }
    }
}

/**
 * Referência escalar original de `empacotar_escalas_coluna` para auditoria bit a bit (`memcmp == 0`).
 *
 * @param origem `[L, G]` U8 expoentes por linha e bloco
 * @param destino `[G, L / 2]` U8
 * @param bases `[G]` U8 saída
 * @param L linhas (par)
 * @param G blocos de 32 colunas
 * @param nome etiqueta diagnóstica
 * @return void
 * @throws std::runtime_error se a faixa de um bloco passar de 15 ou `maior > 240`
 * @llmdoc Preserva exatamente a implementação escalar original de referência.
 */
inline void empacotar_escalas_coluna_escalar_referencia(const uint8_t* origem, uint8_t* destino, uint8_t* bases,
                                                        size_t L, size_t G, const std::string& nome) {
    for (size_t g = 0u; g < G; ++g) {
        uint8_t menor = 255u, maior = 0u;
        for (size_t l = 0u; l < L; ++l) {
            menor = std::min(menor, origem[l * G + g]);
            maior = std::max(maior, origem[l * G + g]);
        }
        if (maior - menor > 15 || maior > 240u) {
            throw std::runtime_error("scale exponents outside the 4-bit range in " + nome);
        }
        bases[g] = menor;
        for (size_t p = 0u; p < L / 2u; ++p) {
            destino[g * (L / 2u) + p] = uint8_t((origem[2u * p * G + g] - menor) |
                                                ((origem[(2u * p + 1u) * G + g] - menor) << 4));
        }
    }
}

/**
 * Transpõe in-place uma matriz `8 × 8` de bytes representada em `8` palavras `uint64_t` little-endian.
 *
 * @param x `8` linhas de `8` bytes cada, sobrescritas pelas `8` colunas de `8` bytes cada
 * @return void
 * @llmdoc Rede butterfly SWAR de 3 estágios (`32`, `16` e `8` bits) sem alocação nem desvios.
 */
inline void transpor_8x8_u64_swar(uint64_t (&x)[8]) noexcept {
    for (size_t p = 0u; p < 4u; ++p) {
        const uint64_t d = ((x[p] >> 32u) ^ x[p + 4u]) & 0x00000000FFFFFFFFull;
        x[p] ^= d << 32u;
        x[p + 4u] ^= d;
    }
    for (size_t p : {size_t(0u), size_t(1u), size_t(4u), size_t(5u)}) {
        const uint64_t d = ((x[p] >> 16u) ^ x[p + 2u]) & 0x0000FFFF0000FFFFull;
        x[p] ^= d << 16u;
        x[p + 2u] ^= d;
    }
    for (size_t p = 0u; p < 8u; p += 2u) {
        const uint64_t d = ((x[p] >> 8u) ^ x[p + 1u]) & 0x00FF00FF00FF00FFull;
        x[p] ^= d << 8u;
        x[p + 1u] ^= d;
    }
}

/**
 * Transpõe um ladrilho de `8` pares de linhas (`p0..p0+7`) e `8` bytes de coluna (`j0..j0+7`) em SWAR 64-bit sem heap.
 *
 * @param origem matriz origem `[linhas, BK]`
 * @param destino matriz destino `[2 * BK, BL]`
 * @param BK bytes por linha na origem (`colunas / 2`)
 * @param BL bytes por linha no destino (`linhas / 2`)
 * @param p0 par de linhas inicial (múltiplo de 8)
 * @param j0 byte de coluna inicial (múltiplo de 8)
 * @return void
 * @llmdoc Elimina o `std::vector<uint8_t>` temporário processando `8` bytes por vez em registradores `uint64_t`.
 */
inline void transpor_bloco_8x8_mxfp4_swar(const uint8_t* origem, uint8_t* destino,
                                          size_t BK, size_t BL, size_t p0, size_t j0) noexcept {
    constexpr uint64_t MASC_BAIXO = 0x0F0F0F0F0F0F0F0Full;
    constexpr uint64_t MASC_ALTO = 0xF0F0F0F0F0F0F0F0ull;
    uint64_t xb[8], xa[8];
    for (size_t p = 0u; p < 8u; ++p) {
        const uint8_t* a = origem + (2u * (p0 + p)) * BK + j0;
        const uint8_t* b = a + BK;
        uint64_t a8 = 0ull, b8 = 0ull;
        std::memcpy(&a8, a, 8u);
        std::memcpy(&b8, b, 8u);
        xb[p] = (a8 & MASC_BAIXO) | ((b8 & MASC_BAIXO) << 4u);
        xa[p] = ((a8 >> 4u) & MASC_BAIXO) | (b8 & MASC_ALTO);
    }
    transpor_8x8_u64_swar(xb);
    transpor_8x8_u64_swar(xa);
    for (size_t c = 0u; c < 8u; ++c) {
        std::memcpy(destino + (2u * (j0 + c)) * BL + p0, &xb[c], 8u);
        std::memcpy(destino + (2u * (j0 + c) + 1u) * BL + p0, &xa[c], 8u);
    }
}

#if MK395_MISTRAL5_HOST_X86_64
/**
 * Transpõe simultaneamente `4` matrizes `8 × 8` de bytes (`8` linhas × `32` colunas em `r[0..7]`) via `AVX2`.
 *
 * @param r `8` registradores `__m256i` onde o byte `c` (`0..31`) de `r[p]` é o elemento `(p, c)`
 * @param dst_base endereço destino da coluna `c = 0` no deslocamento `p0`
 * @param passo_col stride em bytes de uma linha no destino (`BL` ou `L / 2`)
 * @param multi_col multiplicador de índice de coluna (`2` para `transpor_mxfp4`, `1` para `empacotar_escalas_coluna`)
 * @return void
 * @llmdoc Micro-kernel compartilhado entre `transpor_mxfp4` e `empacotar_escalas_coluna`, gravando `32` fatias de `8 B`.
 */
MK395_MISTRAL5_TARGET_AVX2
inline void transpor_4x_8x8_u8_avx2(const __m256i (&r)[8], uint8_t* dst_base,
                                    size_t passo_col, size_t multi_col = 1u) noexcept {
    const __m256i t0 = _mm256_unpacklo_epi8(r[0], r[1]);
    const __m256i t1 = _mm256_unpackhi_epi8(r[0], r[1]);
    const __m256i t2 = _mm256_unpacklo_epi8(r[2], r[3]);
    const __m256i t3 = _mm256_unpackhi_epi8(r[2], r[3]);
    const __m256i t4 = _mm256_unpacklo_epi8(r[4], r[5]);
    const __m256i t5 = _mm256_unpackhi_epi8(r[4], r[5]);
    const __m256i t6 = _mm256_unpacklo_epi8(r[6], r[7]);
    const __m256i t7 = _mm256_unpackhi_epi8(r[6], r[7]);

    const __m256i u0 = _mm256_unpacklo_epi16(t0, t2);
    const __m256i u1 = _mm256_unpackhi_epi16(t0, t2);
    const __m256i u2 = _mm256_unpacklo_epi16(t4, t6);
    const __m256i u3 = _mm256_unpackhi_epi16(t4, t6);
    const __m256i u4 = _mm256_unpacklo_epi16(t1, t3);
    const __m256i u5 = _mm256_unpackhi_epi16(t1, t3);
    const __m256i u6 = _mm256_unpacklo_epi16(t5, t7);
    const __m256i u7 = _mm256_unpackhi_epi16(t5, t7);

    const __m256i w[8] = {
        _mm256_unpacklo_epi32(u0, u2),
        _mm256_unpackhi_epi32(u0, u2),
        _mm256_unpacklo_epi32(u1, u3),
        _mm256_unpackhi_epi32(u1, u3),
        _mm256_unpacklo_epi32(u4, u6),
        _mm256_unpackhi_epi32(u4, u6),
        _mm256_unpacklo_epi32(u5, u7),
        _mm256_unpackhi_epi32(u5, u7),
    };

    const size_t salto = multi_col * passo_col;
    for (size_t k = 0u; k < 8u; ++k) {
        const __m128i lo = _mm256_castsi256_si128(w[k]);
        const __m128i hi = _mm256_extracti128_si256(w[k], 1);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_base + (2u * k) * salto), lo);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_base + (2u * k + 1u) * salto), _mm_unpackhi_epi64(lo, lo));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_base + (16u + 2u * k) * salto), hi);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_base + (16u + 2u * k + 1u) * salto), _mm_unpackhi_epi64(hi, hi));
    }
}

/**
 * Transpõe pesos `MXFP4` `[linhas, colunas]` para `[colunas, linhas]` via `AVX2` (`1.024` nibbles por bloco) sem heap.
 *
 * @param origem `[linhas, BK]` U8
 * @param destino `[colunas, BL]` U8
 * @param BK `colunas / 2` (múltiplo de 8)
 * @param BL `linhas / 2` (múltiplo de 8)
 * @return void
 * @llmdoc Percorre `j0` no laço externo (`64` linhas de saída × `BL = 384 B` = `24 KiB` residentes 100% na L1D de `48 KiB`
 *   do Zen 5) e `p0` no laço interno com escritas sequenciais `0..BL-8`, eliminando misses RFO em `1,5 MiB` nos `14.848`
 *   experts MoE (`0 ULP` / `memcmp == 0`) e tratando o resto `BK % 32` em SWAR 64-bit.
 */
MK395_MISTRAL5_TARGET_AVX2
inline void transpor_mxfp4_avx2(const uint8_t* origem, uint8_t* destino, size_t BK, size_t BL) noexcept {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i mf0 = _mm256_set1_epi8(static_cast<char>(0xF0));
    size_t j0 = 0u;
    for (; j0 + 32u <= BK; j0 += 32u) {
        for (size_t p0 = 0u; p0 < BL; p0 += 8u) {
            __m256i rb[8], ra[8];
            for (size_t p = 0u; p < 8u; ++p) {
                const uint8_t* a = origem + (2u * (p0 + p)) * BK + j0;
                const uint8_t* b = a + BK;
                const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
                const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
                rb[p] = _mm256_or_si256(_mm256_and_si256(va, m0f),
                                        _mm256_and_si256(_mm256_slli_epi16(vb, 4), mf0));
                ra[p] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(va, 4), m0f),
                                        _mm256_and_si256(vb, mf0));
            }
            transpor_4x_8x8_u8_avx2(rb, destino + (2u * j0) * BL + p0, BL, 2u);
            transpor_4x_8x8_u8_avx2(ra, destino + (2u * j0 + 1u) * BL + p0, BL, 2u);
        }
    }
    if (j0 < BK) {
        for (size_t p0 = 0u; p0 < BL; p0 += 8u) {
            for (size_t jr = j0; jr < BK; jr += 8u) {
                transpor_bloco_8x8_mxfp4_swar(origem, destino, BK, BL, p0, jr);
            }
        }
    }
}

/**
 * Empacota e transpõe escalas `E8M0` `[L, G]` para `[G, L / 2]` + `bases[G]` via `AVX2` com leitura contígua stride-1.
 *
 * @param origem `[L, G]` U8 expoentes por linha e bloco
 * @param destino `[G, L / 2]` U8
 * @param bases `[G]` U8 saída
 * @param L linhas (par)
 * @param G blocos de 32 colunas
 * @param nome etiqueta diagnóstica
 * @return void
 * @throws std::runtime_error se `maior - menor > 15` ou `maior > 240`
 * @llmdoc Varre `origem` contiguamente com `_mm256_min_epu8`/`_mm256_max_epu8`, valida as `G` faixas e transpõe os
 *   nibbles em registradores YMM via `transpor_4x_8x8_u8_avx2`, preservando 100% de identidade bit a bit (`0 ULP`).
 */
MK395_MISTRAL5_TARGET_AVX2
inline void empacotar_escalas_coluna_avx2(const uint8_t* origem, uint8_t* destino, uint8_t* bases,
                                          size_t L, size_t G, const std::string& nome) {
    if (G == 0u) return;
    std::array<uint8_t, 512> buf_menor_pilha{};
    std::array<uint8_t, 512> buf_maior_pilha{};
    std::vector<uint8_t> buf_heap;
    uint8_t* menor_arr = buf_menor_pilha.data();
    uint8_t* maior_arr = buf_maior_pilha.data();
    if (G > buf_menor_pilha.size()) {
        buf_heap.resize(2u * G);
        menor_arr = buf_heap.data();
        maior_arr = buf_heap.data() + G;
    }

    size_t g0 = 0u;
    for (; g0 + 128u <= G; g0 += 128u) {
        __m256i vmin0 = _mm256_set1_epi8(static_cast<char>(0xFF));
        __m256i vmin1 = vmin0, vmin2 = vmin0, vmin3 = vmin0;
        __m256i vmax0 = _mm256_setzero_si256();
        __m256i vmax1 = vmax0, vmax2 = vmax0, vmax3 = vmax0;
        for (size_t l = 0u; l < L; ++l) {
            const uint8_t* lin = origem + l * G + g0;
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lin));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lin + 32u));
            const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lin + 64u));
            const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lin + 96u));
            vmin0 = _mm256_min_epu8(vmin0, v0);
            vmax0 = _mm256_max_epu8(vmax0, v0);
            vmin1 = _mm256_min_epu8(vmin1, v1);
            vmax1 = _mm256_max_epu8(vmax1, v1);
            vmin2 = _mm256_min_epu8(vmin2, v2);
            vmax2 = _mm256_max_epu8(vmax2, v2);
            vmin3 = _mm256_min_epu8(vmin3, v3);
            vmax3 = _mm256_max_epu8(vmax3, v3);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(menor_arr + g0), vmin0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(menor_arr + g0 + 32u), vmin1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(menor_arr + g0 + 64u), vmin2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(menor_arr + g0 + 96u), vmin3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(maior_arr + g0), vmax0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(maior_arr + g0 + 32u), vmax1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(maior_arr + g0 + 64u), vmax2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(maior_arr + g0 + 96u), vmax3);
    }
    for (; g0 + 32u <= G; g0 += 32u) {
        __m256i vmin = _mm256_set1_epi8(static_cast<char>(0xFF));
        __m256i vmax = _mm256_setzero_si256();
        for (size_t l = 0u; l < L; ++l) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(origem + l * G + g0));
            vmin = _mm256_min_epu8(vmin, v);
            vmax = _mm256_max_epu8(vmax, v);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(menor_arr + g0), vmin);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(maior_arr + g0), vmax);
    }
    for (size_t g = g0; g < G; ++g) {
        uint8_t mn = 255u, mx = 0u;
        for (size_t l = 0u; l < L; ++l) {
            const uint8_t v = origem[l * G + g];
            mn = std::min(mn, v);
            mx = std::max(mx, v);
        }
        menor_arr[g] = mn;
        maior_arr[g] = mx;
    }

    for (size_t g = 0u; g < G; ++g) {
        if (int(maior_arr[g]) - int(menor_arr[g]) > 15 || maior_arr[g] > 240u) {
            throw std::runtime_error("scale exponents outside the 4-bit range in " + nome);
        }
        bases[g] = menor_arr[g];
    }

    const size_t P = L / 2u;
    size_t gc = 0u;
    for (; gc + 32u <= G; gc += 32u) {
        const __m256i v_base = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bases + gc));
        size_t p0 = 0u;
        for (; p0 + 8u <= P; p0 += 8u) {
            __m256i r[8];
            for (size_t k = 0u; k < 8u; ++k) {
                const uint8_t* a = origem + (2u * (p0 + k)) * G + gc;
                const uint8_t* b = a + G;
                const __m256i ea = _mm256_sub_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a)), v_base);
                const __m256i eb = _mm256_sub_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b)), v_base);
                r[k] = _mm256_or_si256(ea, _mm256_slli_epi16(eb, 4));
            }
            transpor_4x_8x8_u8_avx2(r, destino + gc * P + p0, P, 1u);
        }
        for (size_t p = p0; p < P; ++p) {
            const uint8_t* a = origem + (2u * p) * G + gc;
            const uint8_t* b = a + G;
            for (size_t c = 0u; c < 32u; ++c) {
                const uint8_t mn = bases[gc + c];
                destino[(gc + c) * P + p] = uint8_t((a[c] - mn) | ((b[c] - mn) << 4));
            }
        }
    }
    for (size_t g = gc; g < G; ++g) {
        const uint8_t mn = bases[g];
        for (size_t p = 0u; p < P; ++p) {
            destino[g * P + p] = uint8_t((origem[2u * p * G + g] - mn) | ((origem[(2u * p + 1u) * G + g] - mn) << 4));
        }
    }
}
#endif

}  // namespace detalhe_cpu_mistral5

/**
 * Transpõe pesos MXFP4 de `[linhas, colunas]` para `[colunas, linhas]`.
 *
 * @param origem `[linhas, colunas / 2]` U8 (nibble baixo = coluna par)
 * @param destino `[colunas, linhas / 2]` U8 (nibble baixo = linha par)
 * @param linhas múltiplo de 16
 * @param colunas múltiplo de 16
 * @return void
 * @throws std::runtime_error se `linhas` ou `colunas` não for múltiplo de 16
 * @llmdoc A entrada das `w2` sai de `sqReLU` e é zero exato em ~88% das colunas nos experts, ~72% nas densas e ~50% no ramo
 *   compartilhado: por coluna, o decode lê só as que contam. Usa caminho `AVX2` (`1.024` nibbles/bloco) ou SWAR 64-bit
 *   diretamente em registradores (zero alocação de heap e paridade bit a bit `0 ULP`).
 */
inline void transpor_mxfp4(const uint8_t* origem, uint8_t* destino, size_t linhas, size_t colunas) {
    const size_t BK = colunas / 2u, BL = linhas / 2u;
    if (BL % 8u != 0u || BK % 8u != 0u) throw std::runtime_error("transpor_mxfp4: dimensions must be multiples of 16");
#if MK395_MISTRAL5_HOST_X86_64
    if (detalhe_cpu_mistral5::cpu_suporta_avx2()) {
        detalhe_cpu_mistral5::transpor_mxfp4_avx2(origem, destino, BK, BL);
        return;
    }
#endif
    for (size_t p0 = 0u; p0 < BL; p0 += 8u) {
        for (size_t j0 = 0u; j0 < BK; j0 += 8u) {
            detalhe_cpu_mistral5::transpor_bloco_8x8_mxfp4_swar(origem, destino, BK, BL, p0, j0);
        }
    }
}

/**
 * Empacota escalas E8M0 por coluna, em 4 bits acima de uma base por bloco de 32 colunas.
 *
 * @param origem `[L, G]` U8 expoentes por linha e bloco
 * @param destino `[G, L / 2]` U8, dois expoentes por byte (nibble baixo = linha par)
 * @param bases `[G]` U8 saída: o expoente original é `bases[bloco] + nibble`
 * @param L linhas (par)
 * @param G blocos de 32 colunas
 * @param nome etiqueta diagnóstica
 * @return void
 * @throws std::runtime_error se a faixa de um bloco passar de 15 ou houver escala não finita
 * @llmdoc Em `x86_64` com `AVX2`, lê `origem` contiguamente em faixas vetoriais e transpõe os nibbles em registradores
 *   YMM, preservando 100% de identidade bit a bit (`0 ULP`) com o caminho escalar.
 */
inline void empacotar_escalas_coluna(const uint8_t* origem, uint8_t* destino, uint8_t* bases, size_t L, size_t G, const std::string& nome) {
#if MK395_MISTRAL5_HOST_X86_64
    if (detalhe_cpu_mistral5::cpu_suporta_avx2()) {
        detalhe_cpu_mistral5::empacotar_escalas_coluna_avx2(origem, destino, bases, L, G, nome);
        return;
    }
#endif
    detalhe_cpu_mistral5::empacotar_escalas_coluna_escalar_referencia(origem, destino, bases, L, G, nome);
}

/**
 * Extrai e valida o índice numérico de expert (`0..511`) e o sufixo a partir de `*.experts.<id>.<sub>`.
 *
 * @param nome nome canônico do tensor
 * @param exp_id_out índice validado em `[0, 512)`
 * @param sub_out sufixo após `experts.<id>.`
 * @return void
 * @throws std::runtime_error se o formato ou intervalo for inválido
 */
inline void extrair_expert_id_e_sufixo(const std::string& nome, uint32_t& exp_id_out, std::string& sub_out) {
    const size_t pos_exp = nome.find(".experts.");
    if (pos_exp == std::string::npos) {
        throw std::runtime_error("invalid expert tensor name: " + nome);
    }
    const size_t p_ini = pos_exp + 9u;
    const size_t p_fim = nome.find('.', p_ini);
    if (p_fim == std::string::npos || p_fim == p_ini || (p_fim - p_ini) > 3u) {
        throw std::runtime_error("invalid expert index in " + nome);
    }
    uint32_t id = 0u;
    for (size_t i = p_ini; i < p_fim; ++i) {
        const char c = nome[i];
        if (c < '0' || c > '9') {
            throw std::runtime_error("non-numeric expert index in " + nome);
        }
        id = id * 10u + uint32_t(c - '0');
    }
    if (id >= uint32_t(dimensoes_mistral5::EXPERTS)) {
        throw std::runtime_error("expert index outside the range [0, 512) in " + nome);
    }
    exp_id_out = id;
    sub_out = nome.substr(p_fim + 1u);
}

/**
 * Carrega integralmente o checkpoint Mistral 5 Nano (4 shards safetensors) em `PesosMistral5GPU` na GPU HIP.
 *
 * @param pasta_pesos diretório contendo `consolidated.safetensors.index.json` e os 4 shards `.safetensors`
 * @param modo `ModoCargaMistral5::NormalINT8` (`δ = 0`) ou `ModoCargaMistral5::FastMXFP4` (`--fast`)
 * @param usar_delta_e8m0 ativa compressão lossless `Delta-E8M0` nos 29 bancos de escalas de `w1` do MoE
 * @return PesosMistral5GPU pesos completos, validados e prontos para `ExecutorMistral5HIP`
 * @throws std::runtime_error se índice, shard, tensor, dtype, dimensão, completude ou `hipMalloc` falhar
 * @llmdoc Lê os 4 shards em paralelo (1 worker por shard em janelas sequenciais de 64 MiB e quantização CPU fora do
 *   mutex), conferindo estritamente `dtype`, `shape`, `data_offsets`, unicidade e completude de todos os
 *   `29 × 512 × 4` subtensores dos experts e de todos os blocos densos/MTP.
 */
inline PesosMistral5GPU carregar_pesos_mistral5_gpu(const std::filesystem::path& pasta_pesos,
                                                    ModoCargaMistral5 modo = ModoCargaMistral5::NormalINT8,
                                                    bool usar_delta_e8m0 = true) {
    using namespace dimensoes_mistral5;
    if (!usar_delta_e8m0) {
        throw std::invalid_argument("carregar_pesos_mistral5_gpu: Mistral 5 Nano requires mxfp4_delta_e8m0=1");
    }
    const auto arq_indice = pasta_pesos / "consolidated.safetensors.index.json";
    std::vector<std::string> shards;
    {
        std::ifstream f_idx(arq_indice, std::ios::binary);
        if (!f_idx) throw std::runtime_error("index not found: " + arq_indice.string());
        const std::string texto_idx((std::istreambuf_iterator<char>(f_idx)), std::istreambuf_iterator<char>());
        const auto root_idx = json::analisar(texto_idx);
        const auto& mapa = root_idx["weight_map"];
        std::unordered_map<std::string, bool> vistos;
        for (size_t i = 0; i < mapa.chaves.size(); ++i) {
            const std::string& sh = mapa.valores[i].str();
            if (vistos.emplace(sh, true).second) shards.push_back(sh);
        }
        std::sort(shards.begin(), shards.end());
    }
    if (shards.empty()) throw std::runtime_error("empty weight_map in " + arq_indice.string());

    PesosMistral5GPU pesos;
    pesos.modo = modo;
    pesos.delta_e8m0 = usar_delta_e8m0;

    constexpr uint32_t BYTES_W1_EXP = uint32_t(MOE_INTERMEDIARIO) * (MOE_LATENTE / 2u);
    constexpr uint32_t BYTES_W2_EXP = uint32_t(MOE_LATENTE) * (MOE_INTERMEDIARIO / 2u);
    constexpr uint32_t ESC_W1_EXP = uint32_t(MOE_INTERMEDIARIO) * MOE_W1_GRUPOS_K;
    constexpr uint32_t BYTES_ESC_BANCO = uint32_t(EXPERTS) * ESC_W1_EXP;

    std::array<BlocoPoolHostUnificado, CAMADAS_MOE + 1> esc_w1_bruto{};
    std::array<uint32_t, CAMADAS_MOE + 1> esc_w1_contagem{};
    std::array<std::array<uint8_t, EXPERTS>, CAMADAS_MOE + 1> exp_mask{};
    std::array<uint8_t, CAMADAS_GDP> gdp_in_mask{};
    std::array<uint8_t, CAMADAS_GDP> gdp_conv_mask{};

    constexpr uint32_t GDP_LINHAS_IN = GDP_DIM_Q + GDP_DIM_K + GDP_DIM_V + GDP_DIM_SAIDA;       // 18432
    constexpr uint32_t GDP_LINHAS_BD = GDP_LINHAS_BETA + GDP_LINHAS_DECAY;                       // 96
    constexpr uint32_t GDP_CANAIS_QKV = GDP_DIM_Q + GDP_DIM_K + GDP_DIM_V;                       // 16896

    auto limpar_brutos = [&]() noexcept {
        for (auto& b : esc_w1_bruto) liberar_pool_host_unificado(b);
    };

    try {
        // Pré-aloca deterministicamente `100%` das matrizes densas INT8 do MTP (`~75,5 MiB`, lidas `3×` a `4×` por passo
        // especulativo) e os tensores quentes por-token das camadas GDP (`w_beta_decay`, `qkv_conv1d` e `in_proj.esc` em
        // modo Normal) no `Segment 0` (`alocacoes_seg0_`, fatias `<= 46 MiB` úteis / `<= 48 MiB` brutas) ANTES da partida
        // das 4 threads de shard, garantindo colocação 100% determinística no `Segment 0` tanto em `NormalINT8` quanto em
        // `FastMXFP4`. Em `FastMXFP4`, `w_in_proj.escalas_e8m0` (`1,69 MiB/camada > 1 MiB`, `52,3 MiB` total) permanece nos
        // super-slabs de `512 MiB` (`Segment 3`) para nunca deslocar o MTP do `Segment 0`.
        auto prealocar_int8_seg0 = [&](MatrizDensaGPU& m, uint32_t linhas, uint32_t colunas, const std::string& tag) {
            m.formato = FormatoMatrizDensa::INT8PorCanal;
            m.linhas = linhas;
            m.colunas = colunas;
            m.dados = static_cast<uint8_t*>(pesos.alocar(size_t(linhas) * colunas, tag + ".int8", false, true));
            m.escalas_f32 = static_cast<float*>(pesos.alocar(size_t(linhas) * sizeof(float), tag + ".esc", false, true));
        };
        prealocar_int8_seg0(pesos.mtp.moe.shared_w1, SHARED_INTERMEDIARIO, OCULTO, "mtp.shared_w1");
        prealocar_int8_seg0(pesos.mtp.moe.shared_w2, OCULTO, SHARED_INTERMEDIARIO, "mtp.shared_w2");
        prealocar_int8_seg0(pesos.mtp.linear_fusao, OCULTO, 2u * OCULTO, "mtp.linear");
        prealocar_int8_seg0(pesos.mtp.dsa.wq, DSA_DIM_Q, OCULTO, "mtp.dsa.wq");
        prealocar_int8_seg0(pesos.mtp.dsa.wk, DSA_DIM_CABECA, OCULTO, "mtp.dsa.wk");
        prealocar_int8_seg0(pesos.mtp.dsa.wv, DSA_DIM_CABECA, OCULTO, "mtp.dsa.wv");
        prealocar_int8_seg0(pesos.mtp.dsa.wo, OCULTO, DSA_DIM_Q, "mtp.dsa.wo");
        prealocar_int8_seg0(pesos.mtp.dsa.idx_wq_b, DSA_IDX_DIM_Q, OCULTO, "mtp.dsa.idx_wq_b");
        prealocar_int8_seg0(pesos.mtp.dsa.idx_wk, DSA_IDX_DIM, OCULTO, "mtp.dsa.idx_wk");
        prealocar_int8_seg0(pesos.mtp.dsa.idx_weights_proj, DSA_IDX_CABECAS, OCULTO, "mtp.dsa.idx_weights_proj");
        prealocar_int8_seg0(pesos.mtp.moe.gate, EXPERTS, OCULTO, "mtp.moe.gate");
        prealocar_int8_seg0(pesos.mtp.moe.down_proj, MOE_LATENTE, OCULTO, "mtp.moe.down_proj");
        prealocar_int8_seg0(pesos.mtp.moe.up_proj, OCULTO, MOE_LATENTE, "mtp.moe.up_proj");
        uint32_t mtp_densa_mask = 0u;

        for (size_t gi = 0; gi < CAMADAS_GDP; ++gi) {
            auto& g = pesos.gdp[gi];
            const std::string tag = "gdp" + std::to_string(gi);
            g.w_beta_decay.formato = FormatoMatrizDensa::INT8PorCanal;
            g.w_beta_decay.linhas = GDP_LINHAS_BD;
            g.w_beta_decay.colunas = OCULTO;
            g.w_beta_decay.dados = static_cast<uint8_t*>(
                pesos.alocar(size_t(GDP_LINHAS_BD) * OCULTO, tag + ".bd.int8", false, true));
            g.w_beta_decay.escalas_f32 = static_cast<float*>(
                pesos.alocar(size_t(GDP_LINHAS_BD) * sizeof(float), tag + ".bd.esc", false, true));
            g.qkv_conv1d = static_cast<uint16_t*>(
                pesos.alocar(size_t(GDP_CANAIS_QKV) * GDP_CONV * sizeof(uint16_t), tag + ".qkv_conv1d", false, true));
        }
        for (size_t gi = 0; gi < CAMADAS_GDP; ++gi) {
            auto& g = pesos.gdp[gi];
            const std::string tag = "gdp" + std::to_string(gi);
            const bool usar_mxfp4 = (modo == ModoCargaMistral5::FastMXFP4 && gi > 0u);
            g.w_in_proj.linhas = GDP_LINHAS_IN;
            g.w_in_proj.colunas = OCULTO;
            if (usar_mxfp4) {
                g.w_in_proj.formato = FormatoMatrizDensa::MXFP4Bloco32;
                g.w_in_proj.escalas_e8m0 = static_cast<uint8_t*>(
                    pesos.alocar(size_t(GDP_LINHAS_IN) * (OCULTO / 32u), tag + ".in_proj.e8m0", false, false));
                g.w_in_proj.dados = static_cast<uint8_t*>(
                    pesos.alocar(size_t(GDP_LINHAS_IN) * (OCULTO / 2u), tag + ".in_proj.mxfp4", false, false));
            } else {
                g.w_in_proj.formato = FormatoMatrizDensa::INT8PorCanal;
                g.w_in_proj.escalas_f32 = static_cast<float*>(
                    pesos.alocar(size_t(GDP_LINHAS_IN) * sizeof(float), tag + ".in_proj.esc", false, true));
                g.w_in_proj.dados = static_cast<uint8_t*>(
                    pesos.alocar(size_t(GDP_LINHAS_IN) * OCULTO, tag + ".in_proj.int8", false, false));
            }
        }

        // Pré-aloca apenas os bancos permanentes dos 29 blocos MoE; `esc_w1_bruto[m]` (`48 MiB`) é alocado sob demanda
        // e comprimido/liberado imediatamente ao completar os 512 experts de cada camada, poupando ~1,36 GiB de pico.
        for (size_t m = 0; m < CAMADAS_MOE + 1; ++m) {
            PesosBlocoMoEGPU& dst = (m < CAMADAS_MOE) ? pesos.moe[m] : pesos.mtp.moe;
            const std::string tag = (m < CAMADAS_MOE) ? ("moe" + std::to_string(m)) : "mtp_moe";
            dst.w1_dados = static_cast<uint8_t*>(
                pesos.alocar(size_t(EXPERTS) * BYTES_W1_EXP, tag + ".w1_dados", false));
            dst.w2_dados = static_cast<uint8_t*>(
                pesos.alocar(size_t(EXPERTS) * BYTES_W2_EXP, tag + ".w2_dados", false));
            dst.w2_escalas = static_cast<uint8_t*>(
                pesos.alocar(size_t(EXPERTS) * (MOE_W2_BYTES_ESC_EXPERT + MOE_W2_GRUPOS_K), tag + ".w2_escalas", false));
        }

        uint64_t tam_janela_seq = 64ull << 20;
        uint64_t pedido_max_posix = 64ull << 20;
        bool serializar_io_disco = false;
#if !defined(_WIN32)
        {
            struct statfs stfs{};
            constexpr unsigned long V9FS_MAGIC_WSL = 0x01021997ul;
            if (::statfs(pasta_pesos.c_str(), &stfs) == 0 &&
                static_cast<unsigned long>(stfs.f_type) == V9FS_MAGIC_WSL) {
                tam_janela_seq = 16ull << 20;
                pedido_max_posix = 512ull << 10;
                serializar_io_disco = true;
            }
        }
#endif
        int dev_ativo = 0;
        if (hipGetDevice(&dev_ativo) != hipSuccess) {
            throw std::runtime_error("hipGetDevice failed before parallel shard load");
        }
        std::mutex mtx_gpu;
        std::mutex mtx_disco;
        std::mutex mtx_log;
        std::mutex mtx_erro;
        std::exception_ptr primeiro_erro;
        std::atomic<bool> cancelar{false};
        auto registrar_erro_worker = [&](std::exception_ptr ep) noexcept {
            cancelar.store(true, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lk(mtx_erro);
            if (!primeiro_erro) primeiro_erro = ep;
        };
#if !defined(_WIN32)
        size_t copias_h2d_desde_sync = 0u;
        size_t bytes_h2d_desde_sync = 0u;
        auto contabilizar_sync_posix_sob_lock = [&](size_t bytes_copiados) {
            copias_h2d_desde_sync += 1u;
            bytes_h2d_desde_sync += bytes_copiados;
            if (bytes_copiados >= (64ull << 20) || copias_h2d_desde_sync >= 128u ||
                bytes_h2d_desde_sync >= (128ull << 20)) {
                const hipError_t es = hipDeviceSynchronize();
                if (es != hipSuccess) {
                    throw std::runtime_error(std::string("hipDeviceSynchronize failed during shard load: ") +
                                             hipGetErrorString(es));
                }
                copias_h2d_desde_sync = 0u;
                bytes_h2d_desde_sync = 0u;
            }
        };
#else
        auto contabilizar_sync_posix_sob_lock = [&](size_t) {};
#endif

        /**
         * Leitor RAII de shard: `CreateFileW` (`FILE_FLAG_SEQUENTIAL_SCAN`) + `SetFilePointerEx`/`ReadFile` de `64 MiB`
         * no Windows; `open`/`fstat`/`pread` + `POSIX_FADV_DONTNEED` + backoff `ENOMEM` no POSIX.
         *
         * @llmdoc Cada thread de shard possui sua própria instância e descritor exclusivo, permitindo read-ahead
         *   sequencial paralelo do kernel NT nos 4 shards sem contenção de `mtx_disco`.
         */
        class LeitorShardMistral5 {
        public:
            /**
             * Abre o arquivo `.safetensors` do shard e consulta seu tamanho total em bytes.
             *
             * @param caminho caminho completo do arquivo `.safetensors`
             * @param pedido_max tamanho máximo por chamada de leitura no POSIX
             * @param cancelar_ref flag atômica compartilhada de cancelamento entre workers
             * @throws std::runtime_error se o arquivo não existir, não puder ser lido ou tiver menos de 8 bytes
             * @llmdoc No Windows ativa `FILE_FLAG_SEQUENTIAL_SCAN` para maximizar a janela de read-ahead do Cache Manager NT.
             */
            LeitorShardMistral5(const std::filesystem::path& caminho, uint64_t pedido_max,
                                const std::atomic<bool>& cancelar_ref)
                : nome_(caminho.filename().string()), pedido_max_(pedido_max), cancelar_(cancelar_ref) {
#if defined(_WIN32)
                if (cancelar_.load(std::memory_order_relaxed)) {
                    cancelado_ = true;
                    return;
                }
                arquivo_ = ::CreateFileW(caminho.wstring().c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                         OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
                if (arquivo_ == INVALID_HANDLE_VALUE) {
                    const DWORD err_abertura = ::GetLastError();
                    if (cancelar_.load(std::memory_order_relaxed)) {
                        cancelado_ = true;
                        return;
                    }
                    throw std::runtime_error("shard not found: " + caminho.string() +
                                             " (Win32 error " + std::to_string(err_abertura) + ")");
                }
                LARGE_INTEGER tam_li{};
                if (!::GetFileSizeEx(arquivo_, &tam_li)) {
                    const DWORD err_tam = ::GetLastError();
                    ::CloseHandle(arquivo_);
                    arquivo_ = INVALID_HANDLE_VALUE;
                    throw std::runtime_error("GetFileSizeEx failed for " + nome_ +
                                             ": Win32 error " + std::to_string(err_tam));
                }
                if (tam_li.QuadPart < 8) {
                    ::CloseHandle(arquivo_);
                    arquivo_ = INVALID_HANDLE_VALUE;
                    throw std::runtime_error("shard smaller than 8 bytes: " + nome_);
                }
                tam_arq_ = static_cast<uint64_t>(tam_li.QuadPart);
                pos_cursor_ = 0ull;
#else
                int tent_open = 0;
                while (true) {
                    if (cancelar_.load(std::memory_order_relaxed)) {
                        cancelado_ = true;
                        return;
                    }
                    fd_ = ::open(caminho.c_str(), O_RDONLY);
                    if (fd_ >= 0) break;
                    const int e = errno;
                    if (e == EINTR) continue;
                    if (e == ENOMEM && tent_open < 32 && !cancelar_.load(std::memory_order_relaxed)) {
                        ++tent_open;
                        const unsigned espera_ms = std::min<unsigned>(500u, 50u * unsigned(tent_open));
                        std::this_thread::sleep_for(std::chrono::milliseconds(espera_ms));
                        continue;
                    }
                    if (cancelar_.load(std::memory_order_relaxed)) {
                        cancelado_ = true;
                        return;
                    }
                    throw std::runtime_error("open failed for " + caminho.string() + ": errno " + std::to_string(e));
                }
                struct stat st{};
                int tent_stat = 0;
                while (true) {
                    if (cancelar_.load(std::memory_order_relaxed)) {
                        ::close(fd_);
                        fd_ = -1;
                        cancelado_ = true;
                        return;
                    }
                    if (::fstat(fd_, &st) == 0) break;
                    const int e = errno;
                    if (e == EINTR) continue;
                    if (e == ENOMEM && tent_stat < 32 && !cancelar_.load(std::memory_order_relaxed)) {
                        ++tent_stat;
                        const unsigned espera_ms = std::min<unsigned>(500u, 50u * unsigned(tent_stat));
                        std::this_thread::sleep_for(std::chrono::milliseconds(espera_ms));
                        continue;
                    }
                    ::close(fd_);
                    fd_ = -1;
                    if (cancelar_.load(std::memory_order_relaxed)) {
                        cancelado_ = true;
                        return;
                    }
                    throw std::runtime_error("fstat failed for " + nome_ + ": errno " + std::to_string(e));
                }
                if (st.st_size < 8) {
                    ::close(fd_);
                    fd_ = -1;
                    throw std::runtime_error("shard smaller than 8 bytes: " + nome_);
                }
                tam_arq_ = uint64_t(st.st_size);
#endif
            }
            LeitorShardMistral5(const LeitorShardMistral5&) = delete;
            LeitorShardMistral5& operator=(const LeitorShardMistral5&) = delete;
            /** @return void @llmdoc Fecha o handle Win32 ou descritor POSIX descartando page cache temporário. */
            ~LeitorShardMistral5() {
#if defined(_WIN32)
                if (arquivo_ != INVALID_HANDLE_VALUE) {
                    ::CloseHandle(arquivo_);
                    arquivo_ = INVALID_HANDLE_VALUE;
                }
#else
                if (fd_ >= 0) {
                    (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
                    ::close(fd_);
                }
#endif
            }
            /** @return bool verdadeiro se a abertura foi interrompida por cancelamento externo. */
            bool cancelado() const noexcept { return cancelado_; }
            /** @return uint64_t tamanho total em bytes do arquivo `.safetensors`. */
            uint64_t tamanho() const noexcept { return tam_arq_; }
            /**
             * Lê exatamente `n` bytes a partir do deslocamento `pos` em `destino`.
             *
             * @param pos deslocamento inicial em bytes desde o começo do arquivo
             * @param destino buffer de saída com ao menos `n` bytes
             * @param n quantidade exata de bytes a ler
             * @param contexto rótulo diagnóstico em caso de falha ou truncamento
             * @return bool `true` se `n` bytes foram lidos, ou `false` sem lançar quando `cancelar_` está ativo
             * @throws std::runtime_error em falha de I/O ou fim de arquivo prematuro
             * @llmdoc No Windows, evita `SetFilePointerEx` redundante quando `pos == pos_cursor_` para preservar a trilha
             *   sequencial contínua do Cache Manager NT em blocos de até `64 MiB`, tratando leituras parciais em laço.
             */
            bool ler_em(uint64_t pos, void* destino, size_t n, const std::string& contexto) {
                if (n == 0u) return true;
                auto* dst = static_cast<uint8_t*>(destino);
#if defined(_WIN32)
                if (cancelar_.load(std::memory_order_relaxed)) return false;
                if (pos != pos_cursor_) {
                    LARGE_INTEGER desl_li{};
                    desl_li.QuadPart = static_cast<LONGLONG>(pos);
                    if (!::SetFilePointerEx(arquivo_, desl_li, nullptr, FILE_BEGIN)) {
                        const DWORD err_seek = ::GetLastError();
                        pos_cursor_ = std::numeric_limits<uint64_t>::max();
                        if (cancelar_.load(std::memory_order_relaxed)) return false;
                        throw std::runtime_error("SetFilePointerEx failed in " + nome_ + " (" + contexto +
                                                 "): Win32 error " + std::to_string(err_seek));
                    }
                    pos_cursor_ = pos;
                }
                constexpr size_t BLOCO_MAX_WIN32 = 64ull << 20;
                size_t feitos = 0u;
                while (feitos < n) {
                    if (cancelar_.load(std::memory_order_relaxed)) return false;
                    const DWORD ped = static_cast<DWORD>(std::min<size_t>(BLOCO_MAX_WIN32, n - feitos));
                    DWORD lidos = 0u;
                    if (!::ReadFile(arquivo_, dst + feitos, ped, &lidos, nullptr)) {
                        const DWORD err_read = ::GetLastError();
                        pos_cursor_ = std::numeric_limits<uint64_t>::max();
                        if (cancelar_.load(std::memory_order_relaxed)) return false;
                        throw std::runtime_error("ReadFile failed in " + nome_ + " (" + contexto +
                                                 "): Win32 error " + std::to_string(err_read));
                    }
                    if (lidos == 0u) {
                        pos_cursor_ = std::numeric_limits<uint64_t>::max();
                        if (cancelar_.load(std::memory_order_relaxed)) return false;
                        throw std::runtime_error("truncated read in " + nome_ + " (" + contexto + ")");
                    }
                    feitos += static_cast<size_t>(lidos);
                    pos_cursor_ += static_cast<uint64_t>(lidos);
                }
                return true;
#else
                size_t feitos = 0;
                uint64_t ped_atual = pedido_max_;
                int tentativas_enomem = 0;
                while (feitos < n) {
                    if (cancelar_.load(std::memory_order_relaxed)) return false;
                    const size_t ped = size_t(std::min<uint64_t>(ped_atual, uint64_t(n - feitos)));
                    const ssize_t r = ::pread(fd_, dst + feitos, ped, off_t(pos + feitos));
                    if (r < 0) {
                        const int e = errno;
                        if (e == EINTR) continue;
                        if (cancelar_.load(std::memory_order_relaxed)) return false;
                        if (e == ENOMEM && tentativas_enomem < 32) {
                            ++tentativas_enomem;
                            if (ped_atual > 32768u) {
                                ped_atual = std::max<uint64_t>(32768u, ped_atual / 2u);
                            }
                            const unsigned espera_ms = std::min<unsigned>(500u, 50u * unsigned(tentativas_enomem));
                            std::this_thread::sleep_for(std::chrono::milliseconds(espera_ms));
                            continue;
                        }
                        throw std::runtime_error("read error in " + nome_ + " (" + contexto + "): errno " +
                                                 std::to_string(e));
                    }
                    if (r == 0) {
                        throw std::runtime_error("truncated read in " + nome_ + " (" + contexto + ")");
                    }
                    tentativas_enomem = 0;
                    (void)::posix_fadvise(fd_, off_t(pos + feitos), off_t(r), POSIX_FADV_DONTNEED);
                    feitos += size_t(r);
                }
                return true;
#endif
            }
        private:
            std::string nome_;
            uint64_t pedido_max_ = 64ull << 20;
            uint64_t tam_arq_ = 0;
            const std::atomic<bool>& cancelar_;
            bool cancelado_ = false;
#if defined(_WIN32)
            HANDLE arquivo_ = INVALID_HANDLE_VALUE;
            uint64_t pos_cursor_ = std::numeric_limits<uint64_t>::max();
#else
            int fd_ = -1;
#endif
        };

        auto carregar_um_shard = [&](const std::string& nome_shard) {
            if (cancelar.load(std::memory_order_relaxed)) return;
            if (hipSetDevice(dev_ativo) != hipSuccess) {
                throw std::runtime_error("hipSetDevice failed in shard worker: " + nome_shard);
            }
            const auto arq_sh = pasta_pesos / nome_shard;
            LeitorShardMistral5 leitor(arq_sh, pedido_max_posix, cancelar);
            if (leitor.cancelado()) return;
            const uint64_t tam_arq = leitor.tamanho();

            uint64_t tam_cab = 0;
            std::string cab_txt;
            {
                std::unique_lock<std::mutex> lk_io(mtx_disco, std::defer_lock);
                if (serializar_io_disco) lk_io.lock();
                if (!leitor.ler_em(0u, &tam_cab, 8u, "header_len")) return;
                if (tam_cab == 0 || tam_cab > (64ull << 20) || 8ull + tam_cab > tam_arq) {
                    throw std::runtime_error("invalid safetensors header in " + nome_shard);
                }
                cab_txt.resize(size_t(tam_cab), '\0');
                if (!leitor.ler_em(8u, cab_txt.data(), size_t(tam_cab), "header")) return;
            }
            const auto cab = json::analisar(cab_txt);
            std::string().swap(cab_txt);
            const uint64_t base_dados = 8ull + tam_cab;
            const uint64_t max_dados = tam_arq - base_dados;

            struct ItemShard {
                uint64_t ini;
                uint64_t fim;
                size_t idx_cab;
                ClassificacaoTensorMistral5 cls;
            };
            std::vector<ItemShard> itens_shard;
            itens_shard.reserve(cab.chaves.size());
            for (size_t k = 0; k < cab.chaves.size(); ++k) {
                const std::string& nome = cab.chaves[k];
                if (nome == "__metadata__") continue;
                const auto cls = classificar_tensor_mistral5(nome);
                if (cls.grupo == GrupoTensorMistral5::Desconhecido) {
                    throw std::runtime_error("unknown tensor in the Mistral 5 Nano checkpoint: " + nome);
                }
                if (!cls.vai_no_residente_texto) continue;  // Torre Pixtral vai em torre_visao.safetensors
                if (cls.eh_escala && termina_com(nome, ".qscale_weight")) continue;  // Escalas de referência BF16
                const auto& meta = cab.valores[k];
                const auto& offs = meta["data_offsets"];
                if (offs.tipo != json::Valor::Tipo::LISTA || offs.lista.size() != 2u) {
                    throw std::runtime_error("invalid data_offsets in " + nome);
                }
                const int64_t ini_i = offs.lista[0].inteiro();
                const int64_t fim_i = offs.lista[1].inteiro();
                if (ini_i < 0 || fim_i < ini_i || uint64_t(fim_i) > max_dados) {
                    throw std::runtime_error("data_offsets outside the shard bounds in " + nome);
                }
                itens_shard.push_back({uint64_t(ini_i), uint64_t(fim_i), k, cls});
            }
            // Leitura 100% sequencial por deslocamento em janelas (64 MiB NVMe / 16 MiB WSL2 9p, paralela entre shards).
            std::sort(itens_shard.begin(), itens_shard.end(),
                      [](const ItemShard& a, const ItemShard& b) { return a.ini < b.ini; });

            std::vector<uint8_t> janela_arq;
            janela_arq.reserve(size_t(tam_janela_seq));
            std::vector<uint8_t> buf_host;
            uint64_t jan_ini = 0u, jan_fim = 0u;
            uint64_t bytes_itens_total = 0u;
            for (const auto& it : itens_shard) bytes_itens_total += (it.fim - it.ini);
            uint64_t bytes_itens_lidos = 0u;
            unsigned proximo_marco_pct = 25u;
            constexpr size_t TETO_CAPACIDADE_BUF_HOST = 64ull << 20;

            // Coalescedor local por worker para os 29 × 512 experts MoE (< 64 MiB por thread, ~254 MiB nos 4 workers).
            // Como os nomes `experts.<id>.*` nos shards safetensors vêm em ordem lexicográfica (`0, 1, 10, 100..109, 11...`),
            // particionar os lotes pelas 3 faixas de dígitos decimais (`0..9`, `10..99`, `100..511`) transforma cada faixa
            // em uma sequência estritamente consecutiva `exp_id == exp_ini + qtd`, coalescendo ~74.240 micro-hipMemcpys em
            // transferências grandes de múltiplos experts fora da região crítica de CPU.
            struct LoteContiguoSimples {
                uint32_t cap = 0u;
                size_t passo = 0u;
                uint32_t exp_ini = 0u;
                uint32_t qtd = 0u;
                size_t bytes_orig = 0u;
                std::vector<uint8_t> buf;
                std::vector<size_t> idx_cab;

                void iniciar(uint32_t cap_exp, size_t bytes_por_exp) {
                    cap = cap_exp;
                    passo = bytes_por_exp;
                    exp_ini = 0u;
                    qtd = 0u;
                    bytes_orig = 0u;
                    buf.resize(size_t(cap_exp) * bytes_por_exp);
                    idx_cab.resize(cap_exp, 0u);
                }
                bool precisa_despejar(uint32_t exp_id) const noexcept {
                    return qtd > 0u && (qtd >= cap || exp_id != exp_ini + qtd);
                }
            };
            struct LoteContiguoW2Esc {
                uint32_t cap = 0u;
                uint32_t exp_ini = 0u;
                uint32_t qtd = 0u;
                size_t bytes_orig = 0u;
                std::vector<uint8_t> buf_esc;
                std::vector<uint8_t> buf_bases;
                std::vector<size_t> idx_cab;

                void iniciar(uint32_t cap_exp) {
                    cap = cap_exp;
                    exp_ini = 0u;
                    qtd = 0u;
                    bytes_orig = 0u;
                    buf_esc.resize(size_t(cap_exp) * MOE_W2_BYTES_ESC_EXPERT);
                    buf_bases.resize(size_t(cap_exp) * MOE_W2_GRUPOS_K);
                    idx_cab.resize(cap_exp, 0u);
                }
                bool precisa_despejar(uint32_t exp_id) const noexcept {
                    return qtd > 0u && (qtd >= cap || exp_id != exp_ini + qtd);
                }
            };
            constexpr uint32_t CAP_DADOS_FAIXA[3] = {4u, 6u, 8u};     // 18 × (1,5 + 1,5) MiB = 54,00 MiB
            constexpr uint32_t CAP_ESC_FAIXA[3] = {10u, 30u, 28u};    // 68 × (96 + 48,125) KiB = 9,57 MiB -> total 63,57 MiB
            std::array<LoteContiguoSimples, 3> lotes_w1{};
            std::array<LoteContiguoSimples, 3> lotes_w2{};
            std::array<LoteContiguoSimples, 3> lotes_w1_esc{};
            std::array<LoteContiguoW2Esc, 3> lotes_w2_esc{};
            for (size_t s = 0u; s < 3u; ++s) {
                lotes_w1[s].iniciar(CAP_DADOS_FAIXA[s], BYTES_W1_EXP);
                lotes_w2[s].iniciar(CAP_DADOS_FAIXA[s], BYTES_W2_EXP);
                lotes_w1_esc[s].iniciar(CAP_ESC_FAIXA[s], ESC_W1_EXP);
                lotes_w2_esc[s].iniciar(CAP_ESC_FAIXA[s]);
            }
            size_t m_idx_lote = std::numeric_limits<size_t>::max();
            auto faixa_digitos_expert = [](uint32_t eid) noexcept -> size_t {
                return (eid < 10u) ? 0u : ((eid < 100u) ? 1u : 2u);
            };
            auto despejar_mascara_faixa = [&](size_t s, uint8_t mascara_tipos) {
                if (m_idx_lote > size_t(CAMADAS_MOE)) return;
                const bool tem_w1 = ((mascara_tipos & 0x01u) != 0u) && (lotes_w1[s].qtd > 0u);
                const bool tem_w2 = ((mascara_tipos & 0x02u) != 0u) && (lotes_w2[s].qtd > 0u);
                const bool tem_w1e = ((mascara_tipos & 0x04u) != 0u) && (lotes_w1_esc[s].qtd > 0u);
                const bool tem_w2e = ((mascara_tipos & 0x08u) != 0u) && (lotes_w2_esc[s].qtd > 0u);
                if (!tem_w1 && !tem_w2 && !tem_w1e && !tem_w2e) return;

                PesosBlocoMoEGPU& dst_m = (m_idx_lote < CAMADAS_MOE) ? pesos.moe[m_idx_lote] : pesos.mtp.moe;
                std::lock_guard<std::mutex> lk(mtx_gpu);
                size_t bytes_lote_sync = 0u;

                if (tem_w1) {
                    auto& L = lotes_w1[s];
                    for (uint32_t u = 0u; u < L.qtd; ++u) {
                        if ((exp_mask[m_idx_lote][L.exp_ini + u] & 0x01u) != 0u) {
                            throw std::runtime_error("duplicate expert subtensor: " + cab.chaves[L.idx_cab[u]]);
                        }
                    }
                    if (hipMemcpy(dst_m.w1_dados + size_t(L.exp_ini) * BYTES_W1_EXP, L.buf.data(),
                                  size_t(L.qtd) * BYTES_W1_EXP, hipMemcpyHostToDevice) != hipSuccess) {
                        throw std::runtime_error("expert hipMemcpy failed at " + cab.chaves[L.idx_cab[0]]);
                    }
                    for (uint32_t u = 0u; u < L.qtd; ++u) exp_mask[m_idx_lote][L.exp_ini + u] |= 0x01u;
                    bytes_lote_sync += L.bytes_orig;
                    L.qtd = 0u;
                    L.bytes_orig = 0u;
                }
                if (tem_w2) {
                    auto& L = lotes_w2[s];
                    for (uint32_t u = 0u; u < L.qtd; ++u) {
                        if ((exp_mask[m_idx_lote][L.exp_ini + u] & 0x02u) != 0u) {
                            throw std::runtime_error("duplicate expert subtensor: " + cab.chaves[L.idx_cab[u]]);
                        }
                    }
                    if (hipMemcpy(dst_m.w2_dados + size_t(L.exp_ini) * BYTES_W2_EXP, L.buf.data(),
                                  size_t(L.qtd) * BYTES_W2_EXP, hipMemcpyHostToDevice) != hipSuccess) {
                        throw std::runtime_error("expert hipMemcpy failed at " + cab.chaves[L.idx_cab[0]]);
                    }
                    for (uint32_t u = 0u; u < L.qtd; ++u) exp_mask[m_idx_lote][L.exp_ini + u] |= 0x02u;
                    bytes_lote_sync += L.bytes_orig;
                    L.qtd = 0u;
                    L.bytes_orig = 0u;
                }
                if (tem_w1e) {
                    auto& L = lotes_w1_esc[s];
                    for (uint32_t u = 0u; u < L.qtd; ++u) {
                        if ((exp_mask[m_idx_lote][L.exp_ini + u] & 0x04u) != 0u) {
                            throw std::runtime_error("duplicate expert subtensor: " + cab.chaves[L.idx_cab[u]]);
                        }
                    }
                    if (!esc_w1_bruto[m_idx_lote].ativo()) {
                        const std::string tag_m = (m_idx_lote < CAMADAS_MOE) ? ("moe" + std::to_string(m_idx_lote)) : "mtp_moe";
                        esc_w1_bruto[m_idx_lote] = alocar_pool_host_unificado(
                            BYTES_ESC_BANCO, (tag_m + ".w1_esc_raw").c_str());
                    }
                    uint8_t* alvo_esc = static_cast<uint8_t*>(esc_w1_bruto[m_idx_lote].ptr_gpu) + size_t(L.exp_ini) * ESC_W1_EXP;
                    if (hipMemcpy(alvo_esc, L.buf.data(), size_t(L.qtd) * ESC_W1_EXP, hipMemcpyHostToDevice) != hipSuccess) {
                        throw std::runtime_error("expert hipMemcpy failed at " + cab.chaves[L.idx_cab[0]]);
                    }
                    for (uint32_t u = 0u; u < L.qtd; ++u) exp_mask[m_idx_lote][L.exp_ini + u] |= 0x04u;
                    const uint32_t qtd_env = L.qtd;
                    bytes_lote_sync += L.bytes_orig;
                    L.qtd = 0u;
                    L.bytes_orig = 0u;
                    esc_w1_contagem[m_idx_lote] += qtd_env;
                    if (esc_w1_contagem[m_idx_lote] == uint32_t(EXPERTS)) {
                        const std::string tag_m = (m_idx_lote < CAMADAS_MOE) ? ("moe" + std::to_string(m_idx_lote)) : "mtp_moe";
                        dst_m.w1_escalas = finalizar_banco_escalas_moe(
                            pesos, esc_w1_bruto[m_idx_lote], BYTES_ESC_BANCO, tag_m + ".w1");
                    }
                }
                if (tem_w2e) {
                    auto& L = lotes_w2_esc[s];
                    for (uint32_t u = 0u; u < L.qtd; ++u) {
                        if ((exp_mask[m_idx_lote][L.exp_ini + u] & 0x08u) != 0u) {
                            throw std::runtime_error("duplicate expert subtensor: " + cab.chaves[L.idx_cab[u]]);
                        }
                    }
                    uint8_t* alvo_esc = dst_m.w2_escalas + size_t(L.exp_ini) * MOE_W2_BYTES_ESC_EXPERT;
                    uint8_t* alvo_bases = dst_m.w2_escalas + size_t(EXPERTS) * MOE_W2_BYTES_ESC_EXPERT +
                                          size_t(L.exp_ini) * MOE_W2_GRUPOS_K;
                    if (hipMemcpy(alvo_esc, L.buf_esc.data(), size_t(L.qtd) * MOE_W2_BYTES_ESC_EXPERT,
                                  hipMemcpyHostToDevice) != hipSuccess ||
                        hipMemcpy(alvo_bases, L.buf_bases.data(), size_t(L.qtd) * MOE_W2_GRUPOS_K,
                                  hipMemcpyHostToDevice) != hipSuccess) {
                        throw std::runtime_error("expert hipMemcpy failed at " + cab.chaves[L.idx_cab[0]]);
                    }
                    for (uint32_t u = 0u; u < L.qtd; ++u) exp_mask[m_idx_lote][L.exp_ini + u] |= 0x08u;
                    bytes_lote_sync += L.bytes_orig;
                    L.qtd = 0u;
                    L.bytes_orig = 0u;
                }

                if (bytes_lote_sync > 0u) {
                    contabilizar_sync_posix_sob_lock(bytes_lote_sync);
                }
            };
            auto despejar_todos_lotes_moe = [&]() {
                for (size_t s = 0u; s < 3u; ++s) {
                    despejar_mascara_faixa(s, 0x0Fu);
                }
            };

            for (const auto& it : itens_shard) {
                if (cancelar.load(std::memory_order_relaxed)) return;
                const size_t k = it.idx_cab;
                const std::string& nome = cab.chaves[k];
                const auto& cls = it.cls;
                const auto& meta = cab.valores[k];
                const uint64_t ini = it.ini;
                const size_t tam = size_t(it.fim - it.ini);
                struct LiberarBufGrande {
                    std::vector<uint8_t>& buf;
                    ~LiberarBufGrande() {
                        if (buf.capacity() > TETO_CAPACIDADE_BUF_HOST) {
                            std::vector<uint8_t>().swap(buf);
                        }
                    }
                } liberar_buf_grande{buf_host};
                auto ler_disco_fatiado = [&](uint64_t pos, uint8_t* dst_io, size_t n_io) -> bool {
                    size_t off_io = 0u;
                    while (off_io < n_io) {
                        if (cancelar.load(std::memory_order_relaxed)) return false;
                        const size_t fatia_io = std::min<size_t>(size_t(tam_janela_seq), n_io - off_io);
                        std::unique_lock<std::mutex> lk_io(mtx_disco, std::defer_lock);
                        if (serializar_io_disco) lk_io.lock();
                        if (!leitor.ler_em(pos + off_io, dst_io + off_io, fatia_io, nome)) return false;
                        off_io += fatia_io;
                    }
                    return true;
                };
                const uint8_t* ptr_tensor = nullptr;
                if (tam <= tam_janela_seq) {
                    if (ini < jan_ini || it.fim > jan_fim) {
                        const uint64_t ler_tam = std::min<uint64_t>(tam_janela_seq, max_dados - ini);
                        janela_arq.resize(size_t(ler_tam));
                        if (!ler_disco_fatiado(base_dados + ini, janela_arq.data(), size_t(ler_tam))) return;
                        jan_ini = ini;
                        jan_fim = ini + ler_tam;
                    }
                    const uint8_t* ptr_jan = janela_arq.data() + size_t(ini - jan_ini);
                    if ((reinterpret_cast<uintptr_t>(ptr_jan) & 3u) == 0u) {
                        ptr_tensor = ptr_jan;
                    } else {
                        buf_host.resize(tam);
                        if (tam > 0u) std::memcpy(buf_host.data(), ptr_jan, tam);
                        ptr_tensor = buf_host.data();
                    }
                } else {
                    buf_host.resize(tam);
                    if (!ler_disco_fatiado(base_dados + ini, buf_host.data(), tam)) return;
                    ptr_tensor = buf_host.data();
                }
                if (cancelar.load(std::memory_order_relaxed)) return;

                auto registrar_progresso_pos_upload = [&]() {
                    bytes_itens_lidos += uint64_t(tam);
                    if (bytes_itens_total > 0u) {
                        const unsigned pct = unsigned((bytes_itens_lidos * 100u) / bytes_itens_total);
                        if (pct >= proximo_marco_pct) {
                            while (proximo_marco_pct <= pct && proximo_marco_pct < 100u) proximo_marco_pct += 25u;
                            if (pct >= 100u) proximo_marco_pct = 101u;
                            std::lock_guard<std::mutex> lk(mtx_log);
                            std::fprintf(stderr, "resident load %s: %u%% (%.2f/%.2f GiB)\n",
                                         nome_shard.c_str(), pct,
                                         double(bytes_itens_lidos) / double(1ull << 30),
                                         double(bytes_itens_total) / double(1ull << 30));
                            std::fflush(stderr);
                        }
                    }
                };

                // `por_coluna`: a matriz recebe a saída de uma `sqReLU` e ganha uma cópia por coluna para o decode esparso.
                auto gravar_densa = [&](MatrizDensaGPU& dst, uint32_t n_esp, uint32_t k_esp, bool permite_fast,
                                        bool por_coluna = false, bool preferir_seg0 = false) {
                    validar_meta_tensor(meta, nome, "BF16", {n_esp, k_esp}, tam);
                    if (permite_fast && modo == ModoCargaMistral5::FastMXFP4 && (k_esp % 32u == 0u)) {
                        const auto host = quantizar_bf16_para_mxfp4_host(
                            reinterpret_cast<const uint16_t*>(ptr_tensor), n_esp, k_esp, nome, por_coluna);
                        if (buf_host.capacity() > TETO_CAPACIDADE_BUF_HOST) {
                            std::vector<uint8_t>().swap(buf_host);
                        }
                        std::vector<uint8_t> dados_col, esc_col;
                        if (por_coluna) {
                            dados_col.resize(host.dados.size());
                            transpor_mxfp4(host.dados.data(), dados_col.data(), n_esp, k_esp);
                            const size_t blocos = k_esp / 32u, bytes_nib = blocos * (n_esp / 2u);
                            esc_col.resize(bytes_nib + blocos);
                            empacotar_escalas_coluna(host.escalas.data(), esc_col.data(), esc_col.data() + bytes_nib, n_esp, blocos, nome);
                        }
                        std::lock_guard<std::mutex> lk(mtx_gpu);
                        if (dst.pronta()) throw std::runtime_error("duplicate dense tensor: " + nome);
                        dst = subir_matriz_mxfp4_gpu(pesos, host, n_esp, k_esp, nome, preferir_seg0);
                        if (por_coluna) {
                            dst.dados_coluna = static_cast<uint8_t*>(
                                enviar_bruto_gpu(pesos, dados_col.data(), dados_col.size(), nome + ".col", preferir_seg0));
                            dst.escalas_coluna = static_cast<uint8_t*>(
                                enviar_bruto_gpu(pesos, esc_col.data(), esc_col.size(), nome + ".col.e8m0", true));
                        }
                        contabilizar_sync_posix_sob_lock(host.dados.size() + host.escalas.size() + dados_col.size() + esc_col.size());
                    } else {
                        const auto host = quantizar_bf16_para_int8_host(
                            reinterpret_cast<const uint16_t*>(ptr_tensor), n_esp, k_esp, nome);
                        if (buf_host.capacity() > TETO_CAPACIDADE_BUF_HOST) {
                            std::vector<uint8_t>().swap(buf_host);
                        }
                        std::lock_guard<std::mutex> lk(mtx_gpu);
                        if (dst.pronta()) throw std::runtime_error("duplicate dense tensor: " + nome);
                        dst = subir_matriz_int8_gpu(pesos, host, n_esp, k_esp, nome, preferir_seg0);
                        contabilizar_sync_posix_sob_lock(host.dados.size() + host.escalas.size() * sizeof(float));
                    }
                };

                auto gravar_bf16 = [&](uint16_t*& dst, std::initializer_list<uint32_t> shp_esp) {
                    validar_meta_tensor(meta, nome, "BF16", shp_esp, tam);
                    std::lock_guard<std::mutex> lk(mtx_gpu);
                    if (dst != nullptr) throw std::runtime_error("duplicate BF16 tensor: " + nome);
                    dst = static_cast<uint16_t*>(enviar_bruto_gpu(pesos, ptr_tensor, tam, nome, tam <= (1ull << 20)));
                    contabilizar_sync_posix_sob_lock(tam);
                };

                auto gravar_f32 = [&](float*& dst, std::initializer_list<uint32_t> shp_esp) {
                    validar_meta_tensor(meta, nome, "F32", shp_esp, tam);
                    std::lock_guard<std::mutex> lk(mtx_gpu);
                    if (dst != nullptr) throw std::runtime_error("duplicate F32 tensor: " + nome);
                    dst = static_cast<float*>(enviar_bruto_gpu(pesos, ptr_tensor, tam, nome, tam <= (1ull << 20)));
                    contabilizar_sync_posix_sob_lock(tam);
                };

                // 1) Globais
                if (cls.grupo == GrupoTensorMistral5::Global) {
                    if (nome == "tok_embeddings.weight") gravar_bf16(pesos.tok_embeddings, {VOCABULARIO, OCULTO});
                    else if (nome == "output.weight") {
                        if (modo == ModoCargaMistral5::FastMXFP4) {
                            gravar_densa(pesos.output_lm_head_int8, VOCABULARIO, OCULTO, false);
                        } else {
                            gravar_bf16(pesos.output_lm_head, {VOCABULARIO, OCULTO});
                        }
                    }
                    else if (nome == "norm.weight") gravar_bf16(pesos.norm_final, {OCULTO});
                    else if (nome == "wide_residual_readout.read_logit") gravar_bf16(pesos.wide_readout_logit, {WIDE_RESIDUAL_RAMOS});
                    else throw std::runtime_error("unexpected global tensor: " + nome);
                    registrar_progresso_pos_upload();
                    continue;
                }

                // 2) Experts roteados MXFP4 (alvo + MTP): acumulação em lotes contíguos em CPU fora de `mtx_gpu`.
                if (cls.grupo == GrupoTensorMistral5::ExpertRoteadoMXFP4 ||
                    cls.grupo == GrupoTensorMistral5::MTPRoteadoMXFP4) {
                    uint32_t exp_id = 0u;
                    std::string sub;
                    extrair_expert_id_e_sufixo(nome, exp_id, sub);
                    const size_t m_idx = (cls.grupo == GrupoTensorMistral5::MTPRoteadoMXFP4)
                        ? size_t(CAMADAS_MOE)
                        : size_t(BLOCOS_FISICOS[cls.bloco_fisico].indice_moe);
                    if (m_idx_lote != m_idx) {
                        despejar_todos_lotes_moe();
                        m_idx_lote = m_idx;
                    }
                    const size_t s = faixa_digitos_expert(exp_id);
                    if (sub == "w1.weight") {
                        validar_meta_tensor(meta, nome, "U8", {MOE_INTERMEDIARIO, MOE_LATENTE / 2u}, tam);
                        if (lotes_w1[s].precisa_despejar(exp_id)) {
                            uint8_t m_desp = 0x01u;
                            if (lotes_w2[s].precisa_despejar(exp_id)) m_desp |= 0x02u;
                            if (lotes_w1_esc[s].precisa_despejar(exp_id)) m_desp |= 0x04u;
                            if (lotes_w2_esc[s].precisa_despejar(exp_id)) m_desp |= 0x08u;
                            despejar_mascara_faixa(s, m_desp);
                        }
                        auto& L = lotes_w1[s];
                        if (L.qtd == 0u) L.exp_ini = exp_id;
                        std::memcpy(L.buf.data() + size_t(L.qtd) * BYTES_W1_EXP, ptr_tensor, BYTES_W1_EXP);
                        L.idx_cab[L.qtd] = k;
                        L.bytes_orig += tam;
                        ++L.qtd;
                    } else if (sub == "w2.weight") {
                        validar_meta_tensor(meta, nome, "U8", {MOE_LATENTE, MOE_INTERMEDIARIO / 2u}, tam);
                        if (lotes_w2[s].precisa_despejar(exp_id)) {
                            uint8_t m_desp = 0x02u;
                            if (lotes_w1[s].qtd >= lotes_w1[s].cap) m_desp |= 0x01u;
                            if (lotes_w1_esc[s].qtd >= lotes_w1_esc[s].cap) m_desp |= 0x04u;
                            if (lotes_w2_esc[s].qtd >= lotes_w2_esc[s].cap) m_desp |= 0x08u;
                            despejar_mascara_faixa(s, m_desp);
                        }
                        auto& L = lotes_w2[s];
                        if (L.qtd == 0u) L.exp_ini = exp_id;
                        transpor_mxfp4(ptr_tensor, L.buf.data() + size_t(L.qtd) * BYTES_W2_EXP,
                                       MOE_LATENTE, MOE_INTERMEDIARIO);
                        L.idx_cab[L.qtd] = k;
                        L.bytes_orig += tam;
                        ++L.qtd;
                    } else if (sub == "w1.weight_scale") {
                        validar_meta_tensor(meta, nome, "U8", {MOE_INTERMEDIARIO, MOE_W1_GRUPOS_K}, tam);
                        if (lotes_w1_esc[s].precisa_despejar(exp_id)) {
                            uint8_t m_desp = 0x04u;
                            if (lotes_w2_esc[s].precisa_despejar(exp_id)) m_desp |= 0x08u;
                            if (lotes_w1[s].qtd >= lotes_w1[s].cap) m_desp |= 0x01u;
                            if (lotes_w2[s].qtd >= lotes_w2[s].cap) m_desp |= 0x02u;
                            despejar_mascara_faixa(s, m_desp);
                        }
                        auto& L = lotes_w1_esc[s];
                        if (L.qtd == 0u) L.exp_ini = exp_id;
                        std::memcpy(L.buf.data() + size_t(L.qtd) * ESC_W1_EXP, ptr_tensor, ESC_W1_EXP);
                        L.idx_cab[L.qtd] = k;
                        L.bytes_orig += tam;
                        ++L.qtd;
                    } else if (sub == "w2.weight_scale") {
                        validar_meta_tensor(meta, nome, "U8", {MOE_LATENTE, MOE_W2_GRUPOS_K}, tam);
                        if (lotes_w2_esc[s].precisa_despejar(exp_id)) {
                            uint8_t m_desp = 0x08u;
                            if (lotes_w1_esc[s].qtd >= lotes_w1_esc[s].cap) m_desp |= 0x04u;
                            if (lotes_w1[s].qtd >= lotes_w1[s].cap) m_desp |= 0x01u;
                            if (lotes_w2[s].qtd >= lotes_w2[s].cap) m_desp |= 0x02u;
                            despejar_mascara_faixa(s, m_desp);
                        }
                        auto& L = lotes_w2_esc[s];
                        if (L.qtd == 0u) L.exp_ini = exp_id;
                        empacotar_escalas_coluna(ptr_tensor,
                                                 L.buf_esc.data() + size_t(L.qtd) * MOE_W2_BYTES_ESC_EXPERT,
                                                 L.buf_bases.data() + size_t(L.qtd) * MOE_W2_GRUPOS_K,
                                                 MOE_LATENTE, MOE_W2_GRUPOS_K, nome);
                        L.idx_cab[L.qtd] = k;
                        L.bytes_orig += tam;
                        ++L.qtd;
                    } else {
                        throw std::runtime_error("unexpected expert subtensor: " + nome);
                    }
                    registrar_progresso_pos_upload();
                    continue;
                }

                // 3) MTP compartilhado e denso (`100%` pré-alocado deterministicamente no `Segment 0` antes das threads).
                auto gravar_mtp_prealocada = [&](MatrizDensaGPU& dst, uint32_t n_esp, uint32_t k_esp, uint32_t bit_mtp) {
                    validar_meta_tensor(meta, nome, "BF16", {n_esp, k_esp}, tam);
                    const auto host = quantizar_bf16_para_int8_host(
                        reinterpret_cast<const uint16_t*>(ptr_tensor), n_esp, k_esp, nome);
                    if (buf_host.capacity() > TETO_CAPACIDADE_BUF_HOST) {
                        std::vector<uint8_t>().swap(buf_host);
                    }
                    std::lock_guard<std::mutex> lk(mtx_gpu);
                    if ((mtp_densa_mask & bit_mtp) != 0u) throw std::runtime_error("duplicate dense tensor: " + nome);
                    subir_faixa_int8_gpu(dst, 0u, host, n_esp, k_esp, nome);
                    mtp_densa_mask |= bit_mtp;
                    contabilizar_sync_posix_sob_lock(host.dados.size() + host.escalas.size() * sizeof(float));
                };
                if (cls.grupo == GrupoTensorMistral5::MTPCompartilhado) {
                    if (nome == "mtp_layers.0.shared_experts.w1.weight") gravar_mtp_prealocada(pesos.mtp.moe.shared_w1, SHARED_INTERMEDIARIO, OCULTO, 1u << 0);
                    else if (nome == "mtp_layers.0.shared_experts.w2.weight") gravar_mtp_prealocada(pesos.mtp.moe.shared_w2, OCULTO, SHARED_INTERMEDIARIO, 1u << 1);
                    else throw std::runtime_error("unexpected shared MTP subtensor: " + nome);
                    registrar_progresso_pos_upload();
                    continue;
                }
                if (cls.grupo == GrupoTensorMistral5::MTPDenso) {
                    if (nome == "mtp_linear.weight") gravar_mtp_prealocada(pesos.mtp.linear_fusao, OCULTO, 2u * OCULTO, 1u << 2);
                    else if (nome == "mtp_norm_h.weight") gravar_bf16(pesos.mtp.norm_oculto, {OCULTO});
                    else if (nome == "mtp_norm_e.weight") gravar_bf16(pesos.mtp.norm_embed, {OCULTO});
                    else if (nome == "mtp_norm.weight") gravar_bf16(pesos.mtp.norm_final, {OCULTO});
                    else if (nome == "mtp_layers.0.attention_norm.weight") gravar_bf16(pesos.mtp.dsa.attn_norm, {OCULTO});
                    else if (nome == "mtp_layers.0.attention.wq.weight") gravar_mtp_prealocada(pesos.mtp.dsa.wq, DSA_DIM_Q, OCULTO, 1u << 3);
                    else if (nome == "mtp_layers.0.attention.wk.weight") gravar_mtp_prealocada(pesos.mtp.dsa.wk, DSA_DIM_CABECA, OCULTO, 1u << 4);
                    else if (nome == "mtp_layers.0.attention.wv.weight") gravar_mtp_prealocada(pesos.mtp.dsa.wv, DSA_DIM_CABECA, OCULTO, 1u << 5);
                    else if (nome == "mtp_layers.0.attention.wo.weight") gravar_mtp_prealocada(pesos.mtp.dsa.wo, OCULTO, DSA_DIM_Q, 1u << 6);
                    else if (nome == "mtp_layers.0.attention.indexer.wq_b.weight") gravar_mtp_prealocada(pesos.mtp.dsa.idx_wq_b, DSA_IDX_DIM_Q, OCULTO, 1u << 7);
                    else if (nome == "mtp_layers.0.attention.indexer.wk.weight") gravar_mtp_prealocada(pesos.mtp.dsa.idx_wk, DSA_IDX_DIM, OCULTO, 1u << 8);
                    else if (nome == "mtp_layers.0.attention.indexer.weights_proj.weight") gravar_mtp_prealocada(pesos.mtp.dsa.idx_weights_proj, DSA_IDX_CABECAS, OCULTO, 1u << 9);
                    else if (nome == "mtp_layers.0.attention.indexer.q_input_norm.weight") gravar_bf16(pesos.mtp.dsa.idx_q_input_norm_w, {OCULTO});
                    else if (nome == "mtp_layers.0.attention.indexer.q_input_norm.bias") gravar_bf16(pesos.mtp.dsa.idx_q_input_norm_b, {OCULTO});
                    else if (nome == "mtp_layers.0.attention.indexer.k_norm.weight") gravar_bf16(pesos.mtp.dsa.idx_k_norm_w, {DSA_IDX_DIM});
                    else if (nome == "mtp_layers.0.attention.indexer.k_norm.bias") gravar_bf16(pesos.mtp.dsa.idx_k_norm_b, {DSA_IDX_DIM});
                    else if (nome == "mtp_layers.0.ffn_norm.weight") gravar_bf16(pesos.mtp.moe.ffn_norm, {OCULTO});
                    else if (nome == "mtp_layers.0.shortcut_moe_pre_norm.weight") gravar_bf16(pesos.mtp.moe.shortcut_pre_norm, {OCULTO});
                    else if (nome == "mtp_layers.0.gate.weight") gravar_mtp_prealocada(pesos.mtp.moe.gate, EXPERTS, OCULTO, 1u << 10);
                    else if (nome == "mtp_layers.0.router_biases") gravar_f32(pesos.mtp.moe.router_biases, {EXPERTS});
                    else if (nome == "mtp_layers.0.routed_expert_down_proj.weight") gravar_mtp_prealocada(pesos.mtp.moe.down_proj, MOE_LATENTE, OCULTO, 1u << 11);
                    else if (nome == "mtp_layers.0.routed_expert_norm.weight") gravar_bf16(pesos.mtp.moe.routed_norm, {MOE_LATENTE});
                    else if (nome == "mtp_layers.0.routed_expert_up_proj.weight") gravar_mtp_prealocada(pesos.mtp.moe.up_proj, OCULTO, MOE_LATENTE, 1u << 12);
                    else throw std::runtime_error("unexpected dense MTP subtensor: " + nome);
                    registrar_progresso_pos_upload();
                    continue;
                }

                // 4) Camadas do tronco (44 blocos físicos)
                const auto& desc = BLOCOS_FISICOS[cls.bloco_fisico];
                const size_t pos_sub = nome.find('.', 7u) + 1u;
                const std::string_view sub(nome.data() + pos_sub, nome.size() - pos_sub);

                if (cls.grupo == GrupoTensorMistral5::GDP) {
                    const size_t gi = size_t(desc.indice_gdp);
                    auto& g = pesos.gdp[gi];
                    const bool fast_ok = (desc.indice_gdp > 0);  // L0 GDP permanece em INT8
                    auto gravar_in_faixa = [&](uint32_t lin_ini, uint32_t n_lin, uint8_t bit) {
                        validar_meta_tensor(meta, nome, "BF16", {n_lin, OCULTO}, tam);
                        if (g.w_in_proj.formato == FormatoMatrizDensa::MXFP4Bloco32) {
                            const auto host = quantizar_bf16_para_mxfp4_host(
                                reinterpret_cast<const uint16_t*>(ptr_tensor), n_lin, OCULTO, nome);
                            std::lock_guard<std::mutex> lk(mtx_gpu);
                            if ((gdp_in_mask[gi] & bit) != 0u) throw std::runtime_error("duplicate GDP tensor: " + nome);
                            subir_faixa_mxfp4_gpu(g.w_in_proj, lin_ini, host, n_lin, OCULTO, nome);
                            gdp_in_mask[gi] |= bit;
                            contabilizar_sync_posix_sob_lock(host.dados.size() + host.escalas.size());
                        } else {
                            const auto host = quantizar_bf16_para_int8_host(
                                reinterpret_cast<const uint16_t*>(ptr_tensor), n_lin, OCULTO, nome);
                            std::lock_guard<std::mutex> lk(mtx_gpu);
                            if ((gdp_in_mask[gi] & bit) != 0u) throw std::runtime_error("duplicate GDP tensor: " + nome);
                            subir_faixa_int8_gpu(g.w_in_proj, lin_ini, host, n_lin, OCULTO, nome);
                            gdp_in_mask[gi] |= bit;
                            contabilizar_sync_posix_sob_lock(host.dados.size() + host.escalas.size() * sizeof(float));
                        }
                    };
                    auto gravar_bd_faixa = [&](uint32_t lin_ini, uint32_t n_lin, uint8_t bit) {
                        validar_meta_tensor(meta, nome, "BF16", {n_lin, OCULTO}, tam);
                        const auto host = quantizar_bf16_para_int8_host(
                            reinterpret_cast<const uint16_t*>(ptr_tensor), n_lin, OCULTO, nome);
                        std::lock_guard<std::mutex> lk(mtx_gpu);
                        if ((gdp_in_mask[gi] & bit) != 0u) throw std::runtime_error("duplicate GDP tensor: " + nome);
                        subir_faixa_int8_gpu(g.w_beta_decay, lin_ini, host, n_lin, OCULTO, nome);
                        gdp_in_mask[gi] |= bit;
                        contabilizar_sync_posix_sob_lock(host.dados.size() + host.escalas.size() * sizeof(float));
                    };
                    auto gravar_conv_faixa = [&](uint32_t canal_ini, uint32_t n_canais, uint8_t bit) {
                        validar_meta_tensor(meta, nome, "BF16", {n_canais, GDP_CONV}, tam);
                        std::lock_guard<std::mutex> lk(mtx_gpu);
                        if ((gdp_conv_mask[gi] & bit) != 0u) throw std::runtime_error("duplicate GDP conv tensor: " + nome);
                        if (hipMemcpy(g.qkv_conv1d + size_t(canal_ini) * GDP_CONV, ptr_tensor, tam,
                                      hipMemcpyHostToDevice) != hipSuccess) {
                            throw std::runtime_error("hipMemcpy failed at " + nome);
                        }
                        gdp_conv_mask[gi] |= bit;
                        contabilizar_sync_posix_sob_lock(tam);
                    };
                    if (sub == "attention.wq.weight") gravar_in_faixa(0u, GDP_DIM_Q, 0x01u);
                    else if (sub == "attention.wk.weight") gravar_in_faixa(GDP_DIM_Q, GDP_DIM_K, 0x02u);
                    else if (sub == "attention.wv.weight") gravar_in_faixa(GDP_DIM_Q + GDP_DIM_K, GDP_DIM_V, 0x04u);
                    else if (sub == "attention.wo_gate.weight") gravar_in_faixa(GDP_DIM_Q + GDP_DIM_K + GDP_DIM_V, GDP_DIM_SAIDA, 0x08u);
                    else if (sub == "attention.w_beta.weight") gravar_bd_faixa(0u, GDP_LINHAS_BETA, 0x10u);
                    else if (sub == "attention.w_decay.weight") gravar_bd_faixa(GDP_LINHAS_BETA, GDP_LINHAS_DECAY, 0x20u);
                    else if (sub == "attention.wo.weight") gravar_densa(g.wo, OCULTO, GDP_DIM_SAIDA, fast_ok);
                    else if (sub == "attention.q_conv1d.weight") gravar_conv_faixa(0u, GDP_DIM_Q, 0x01u);
                    else if (sub == "attention.k_conv1d.weight") gravar_conv_faixa(GDP_DIM_Q, GDP_DIM_K, 0x02u);
                    else if (sub == "attention.v_conv1d.weight") gravar_conv_faixa(GDP_DIM_Q + GDP_DIM_K, GDP_DIM_V, 0x04u);
                    else if (sub == "attention.o_norm.weight") gravar_bf16(g.o_norm, {GDP_DIM_SAIDA});
                    else if (sub == "attention.decay.A_log") gravar_bf16(g.a_log, {GDP_CABECAS_V});
                    else if (sub == "attention.decay.dt_bias") gravar_bf16(g.dt_bias, {GDP_CABECAS_V});
                    else throw std::runtime_error("unexpected GDP subtensor: " + nome);
                } else if (cls.grupo == GrupoTensorMistral5::DSA) {
                    auto& d = pesos.dsa[desc.indice_dsa];
                    if (sub == "attention.wq.weight") gravar_densa(d.wq, DSA_DIM_Q, OCULTO, true);
                    else if (sub == "attention.wk.weight") gravar_densa(d.wk, DSA_DIM_CABECA, OCULTO, true, false, true);
                    else if (sub == "attention.wv.weight") gravar_densa(d.wv, DSA_DIM_CABECA, OCULTO, true, false, true);
                    else if (sub == "attention.wo.weight") gravar_densa(d.wo, OCULTO, DSA_DIM_Q, true);
                    else throw std::runtime_error("unexpected DSA subtensor: " + nome);
                } else if (cls.grupo == GrupoTensorMistral5::IndexadorDSA) {
                    auto& d = pesos.dsa[desc.indice_dsa];
                    if (sub == "attention.indexer.wq_b.weight") gravar_densa(d.idx_wq_b, DSA_IDX_DIM_Q, OCULTO, false);
                    else if (sub == "attention.indexer.wk.weight") gravar_densa(d.idx_wk, DSA_IDX_DIM, OCULTO, false, false, true);
                    else if (sub == "attention.indexer.weights_proj.weight") gravar_densa(d.idx_weights_proj, DSA_IDX_CABECAS, OCULTO, false, false, true);
                    else if (sub == "attention.indexer.q_input_norm.weight") gravar_bf16(d.idx_q_input_norm_w, {OCULTO});
                    else if (sub == "attention.indexer.q_input_norm.bias") gravar_bf16(d.idx_q_input_norm_b, {OCULTO});
                    else if (sub == "attention.indexer.k_norm.weight") gravar_bf16(d.idx_k_norm_w, {DSA_IDX_DIM});
                    else if (sub == "attention.indexer.k_norm.bias") gravar_bf16(d.idx_k_norm_b, {DSA_IDX_DIM});
                    else throw std::runtime_error("unexpected DSA indexer subtensor: " + nome);
                } else if (cls.grupo == GrupoTensorMistral5::FFNDensa) {
                    auto& f = pesos.densa[desc.indice_densa];
                    if (sub == "ffn.ffn.w1.weight") gravar_densa(f.w1, DENSA_INTERMEDIARIO, OCULTO, true);
                    else if (sub == "ffn.ffn.w2.weight") gravar_densa(f.w2, OCULTO, DENSA_INTERMEDIARIO, true, true);
                    else throw std::runtime_error("unexpected dense FFN subtensor: " + nome);
                } else if (cls.grupo == GrupoTensorMistral5::ExpertCompartilhado) {
                    auto& m = pesos.moe[desc.indice_moe];
                    if (sub == "shared_experts.w1.weight") gravar_densa(m.shared_w1, SHARED_INTERMEDIARIO, OCULTO, true);
                    else if (sub == "shared_experts.w2.weight") gravar_densa(m.shared_w2, OCULTO, SHARED_INTERMEDIARIO, true, true);
                    else throw std::runtime_error("unexpected shared expert subtensor: " + nome);
                } else if (cls.grupo == GrupoTensorMistral5::MoELatente) {
                    auto& m = pesos.moe[desc.indice_moe];
                    if (sub == "gate.weight") gravar_densa(m.gate, EXPERTS, OCULTO, false);
                    else if (sub == "router_biases") gravar_f32(m.router_biases, {EXPERTS});
                    else if (sub == "routed_expert_down_proj.weight") gravar_densa(m.down_proj, MOE_LATENTE, OCULTO, false);
                    else if (sub == "routed_expert_norm.weight") gravar_bf16(m.routed_norm, {MOE_LATENTE});
                    else if (sub == "routed_expert_up_proj.weight") gravar_densa(m.up_proj, OCULTO, MOE_LATENTE, false);
                    else throw std::runtime_error("unexpected latent MoE subtensor: " + nome);
                } else if (cls.grupo == GrupoTensorMistral5::WideResidualNorm) {
                    if (sub == "attention_norm.weight") {
                        if (desc.indice_gdp >= 0) gravar_bf16(pesos.gdp[desc.indice_gdp].attn_norm, {OCULTO});
                        else if (desc.indice_dsa >= 0) gravar_bf16(pesos.dsa[desc.indice_dsa].attn_norm, {OCULTO});
                        else throw std::runtime_error("attention_norm in a block without attention: " + nome);
                    } else if (sub == "ffn_norm.weight") {
                        if (desc.indice_densa >= 0) gravar_bf16(pesos.densa[desc.indice_densa].ffn_norm, {OCULTO});
                        else if (desc.indice_moe >= 0) gravar_bf16(pesos.moe[desc.indice_moe].ffn_norm, {OCULTO});
                        else throw std::runtime_error("ffn_norm in a block without FFN/MoE: " + nome);
                    } else if (sub == "shortcut_moe_pre_norm.weight" && desc.indice_moe >= 0) {
                        gravar_bf16(pesos.moe[desc.indice_moe].shortcut_pre_norm, {OCULTO});
                    } else if (sub == "shortcut_moe_reader.read_logit" && desc.indice_moe >= 0) {
                        gravar_bf16(pesos.moe[desc.indice_moe].shortcut_read_logit, {WIDE_RESIDUAL_RAMOS});
                    } else if (comeca_com(sub, "attention_connection.")) {
                        PesosConexaoWideGPU* cx = (desc.indice_gdp >= 0) ? &pesos.gdp[desc.indice_gdp].conexao
                                                : ((desc.indice_dsa >= 0) ? &pesos.dsa[desc.indice_dsa].conexao : nullptr);
                        if (!cx) throw std::runtime_error("attention_connection without an owner: " + nome);
                        if (sub == "attention_connection.reader.read_logit") gravar_bf16(cx->read_logit, {WIDE_RESIDUAL_RAMOS});
                        else if (sub == "attention_connection.writer.write_logit") gravar_bf16(cx->write_logit, {WIDE_RESIDUAL_RAMOS});
                        else if (sub == "attention_connection.writer.discount.retention_logit") gravar_bf16(cx->retention_logit, {WIDE_RESIDUAL_RAMOS});
                        else throw std::runtime_error("unexpected attention_connection subtensor: " + nome);
                    } else if (comeca_com(sub, "ffn_connection.")) {
                        PesosConexaoWideGPU* cx = (desc.indice_densa >= 0) ? &pesos.densa[desc.indice_densa].conexao
                                                : ((desc.indice_moe >= 0) ? &pesos.moe[desc.indice_moe].conexao_ffn : nullptr);
                        if (!cx) throw std::runtime_error("ffn_connection without an owner: " + nome);
                        if (sub == "ffn_connection.reader.read_logit") gravar_bf16(cx->read_logit, {WIDE_RESIDUAL_RAMOS});
                        else if (sub == "ffn_connection.writer.write_logit") gravar_bf16(cx->write_logit, {WIDE_RESIDUAL_RAMOS});
                        else if (sub == "ffn_connection.writer.discount.retention_logit") gravar_bf16(cx->retention_logit, {WIDE_RESIDUAL_RAMOS});
                        else throw std::runtime_error("unexpected ffn_connection subtensor: " + nome);
                    } else {
                        throw std::runtime_error("unexpected WideResidualNorm subtensor: " + nome);
                    }
                } else {
                    throw std::runtime_error("unhandled tensor group: " + nome);
                }
                registrar_progresso_pos_upload();
            }
            if (!cancelar.load(std::memory_order_relaxed)) {
                despejar_todos_lotes_moe();
            }
        };

        if (shards.size() <= 1u) {
            carregar_um_shard(shards[0]);
        } else {
            // 1 thread por shard (4 threads no checkpoint oficial): I/O 64 MiB e quantização CPU 100% paralelos.
            std::vector<std::thread> workers;
            workers.reserve(shards.size());
            auto juntar_workers = [&]() noexcept {
                for (auto& w : workers) {
                    if (w.joinable()) w.join();
                }
            };
            try {
                for (size_t i = 0; i < shards.size(); ++i) {
                    workers.emplace_back([&, i]() {
                        try {
                            carregar_um_shard(shards[i]);
                        } catch (...) {
                            registrar_erro_worker(std::current_exception());
                        }
                    });
                }
            } catch (...) {
                registrar_erro_worker(std::current_exception());
                juntar_workers();
                throw;
            }
            juntar_workers();
            if (primeiro_erro) std::rethrow_exception(primeiro_erro);
        }

        if (mtp_densa_mask != ((1u << 13) - 1u)) {
            throw std::runtime_error("incomplete preallocated MTP dense tensors mask=" +
                                     std::to_string(mtp_densa_mask));
        }

        // Verifica que todas as 32 camadas GDP receberam os 6 subtensores de entrada e os 3 de conv1d.
        for (size_t gi = 0; gi < CAMADAS_GDP; ++gi) {
            if (gdp_in_mask[gi] != 0x3Fu || gdp_conv_mask[gi] != 0x07u) {
                throw std::runtime_error("incomplete fused GDP layer " + std::to_string(gi) +
                                         " in_mask=" + std::to_string(unsigned(gdp_in_mask[gi])) +
                                         " conv_mask=" + std::to_string(unsigned(gdp_conv_mask[gi])));
            }
        }

        // Verifica que 100% dos 29 × 512 × 4 subtensores de experts chegaram antes de comprimir as escalas.
        for (size_t m = 0; m < CAMADAS_MOE + 1; ++m) {
            const std::string tag = (m < CAMADAS_MOE) ? ("moe" + std::to_string(m)) : "mtp_moe";
            for (uint32_t e = 0; e < uint32_t(EXPERTS); ++e) {
                if (exp_mask[m][e] != 0x0Fu) {
                    throw std::runtime_error("incomplete expert in " + tag + " expert=" + std::to_string(e) +
                                             " mask=" + std::to_string(unsigned(exp_mask[m][e])));
                }
            }
        }

        // Finaliza eventual banco de escalas de w1 ainda não comprimido durante o streaming.
        for (size_t m = 0; m < CAMADAS_MOE + 1; ++m) {
            PesosBlocoMoEGPU& dst = (m < CAMADAS_MOE) ? pesos.moe[m] : pesos.mtp.moe;
            if (!dst.w1_escalas) {
                const std::string tag = (m < CAMADAS_MOE) ? ("moe" + std::to_string(m)) : "mtp_moe";
                dst.w1_escalas = finalizar_banco_escalas_moe(
                    pesos, esc_w1_bruto[m], BYTES_ESC_BANCO, tag + ".w1");
            }
        }

        pesos.validar_completude();
        return pesos;
    } catch (...) {
        limpar_brutos();
        throw;
    }
}

}  // namespace megakernel::host_win::mistral5
