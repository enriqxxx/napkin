/**
 * Pipeline Zero-Drain Double-Buffered E3 utilizando **100% da Capacidade da NPU XDNA 2** (`50 TOPS` `bfp16ebs8`, `8`
 * colunas, `0,00 ms` de troca de PDI sobre `.xclbin` universal único) para todas as `52` camadas densas do
 * Muse Glimmer 1.5 (`30B`, `OCULTO = 6656 = 3 × 2048 + 512`, `INTERMEDIARIO = 19968 = 9 × 2048 + 3 × 512`).
 *
 * Responsabilidades:
 * - carregar os `8` contratos universais `_lr_urtp` já verificados da XDNA 2 (`M ∈ {2048, 4096, 8192}`,
 *   `K ∈ {2048, 512}`, `N ∈ {4096, 2048, 1024}`) compartilhando um único `xrt::xclbin` e `xrt::hw_context`
 *   (`gops = 50000`, modo `Turbo` confirmado via `exigir_energia_maxima_E3`);
 * - pré-formatar sem perda (`δ_W = 0`) os pesos residentes (`INT8PorCanal`, `Int8Fixo6bPatch`, `BitpackInt8`,
 *   `MXFP4Bloco32` e `MXFP4DeltaE8M0`) em BOs XRT `host_only` na RAM do sistema (`0 B` de VRAM extra), dimensionando
 *   dinamicamente o orçamento de BOs para sistemas de `48 GB`, `64 GB`, `96 GB` e `128 GB` via
 *   `topologia_wgp::ram_fisica_host_bytes()`;
 * - decompor `K = 6656 = 2048 × 3 + 512 × 1`, `K = 4096 = 2048 × 2` e `K = 19968 = 2048 × 9 + 512 × 3` sem desperdício
 *   para descarregar na NPU XDNA 2 em janela deslizante ERT 2-profunda (`4` handles `xrt::run`, anel coerente de `16`
 *   slots `CaixaSinalG15E3`):
 *   1) **Lookahead denso de Atenção**: fatias de `qkv_gate` da camada `c + 1` calculadas na NPU em paralelo com a
 *      execução GPU da camada `c`;
 *   2) **Saída densa de Atenção (`o_proj`, `4096 -> 6656`)**: `2` fatias `K = 2048` cobrindo `6.144` canais na NPU em
 *      paralelo com os `512` canais complementares na GPU (ou `100%` dos `6.656` canais na NPU em `--eco-mode`);
 *   3) **Co-processamento NPU + GPU da FFN SwiGLU Densa (`6656 -> 2×19968 -> 6656`)**: fatias `N` de `gate_up` e fatias
 *      `K` de `down_proj` despachadas zero-drain na NPU enquanto os WGPs RDNA 3.5 processam as fatias complementares,
 *      saturando **100% da NPU + 100% da GPU simultaneamente** (e **100% das projeções na NPU** em `--eco-mode` `< 40 W`!).
 *
 * @package megakernel.native.gfx1151.glimmer15
 * @llmdoc NPU XDNA 2 via XRT (Windows) ou `amdxdna` (`xrt_linux.h`, Linux). Todos os kernels HIP compilam para
 *   `gfx1150`, `gfx1151` e `gfx1152` com `0 B/lane` de Scratch, VGPR e SGPR spill.
 */
#pragma once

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

/** Quantidade de contratos universais `_lr_urtp` carregados na sessão XDNA 2 do Muse Glimmer 1.5. */
inline constexpr size_t NUM_FORMAS_G15_E3 = 8u;
/** Profundidade do anel coerente double/multi-buffered GPU ↔ XDNA 2. */
inline constexpr uint32_t SLOTS_ANEL_G15_E3 = 16u;
/** Máximo de fatias `K` encadeadas num único tíquete (`K = 6656` usa `4` fatias: `2048, 2048, 2048, 512`). */
inline constexpr uint32_t MAX_FATIAS_K_G15_E3 = 4u;
/** Capacidade máxima `M` de um slot `A/C` (`8192` para ondas `M8B` diretas sem subdivisão). */
inline constexpr uint32_t M_MAX_SLOT_G15_E3 = 8192u;
/** Capacidade máxima `K` de um slot `A` (`2048`). */
inline constexpr uint32_t K_MAX_SLOT_G15_E3 = 2048u;
/** Capacidade máxima de bytes de um slot `A` (`M=8192, K=2048 -> 8192 * 256 * 9 = 18.874.368 B = 18 MiB`). */
inline constexpr size_t BYTES_MAX_A_SLOT_G15_E3 = size_t(8192u) * size_t(2048u / 8u) * 9u;
/** Capacidade máxima de bytes de um slot `C` (`max(2048*4096, 8192*2048) * 2 B = 33.554.432 B = 32 MiB`). */
inline constexpr size_t BYTES_MAX_C_SLOT_G15_E3 = size_t(8192u) * size_t(2048u) * 2u;
/** Prazo máximo de espera nos contadores constantes da GPU (`20 s` a `100 MHz`). */
inline constexpr uint64_t PRAZO_CICLOS_GPU_G15_E3 = 2000000000ull;
/** Bit sinalizado em `d_erro_npu_` em falha ou timeout. */
inline constexpr uint32_t ERRO_NPU_G15_FALHOU = 1u;

/** Índices simbólicos dos 8 contratos universais `_lr_urtp` da XDNA 2. */
enum IndiceFormaG15E3 : uint8_t {
    FORMA_M2048_K2048_N4096 = 0,
    FORMA_M2048_K2048_N2048 = 1,
    FORMA_M2048_K2048_N1024 = 2,
    FORMA_M4096_K2048_N1024 = 3,
    FORMA_M8192_K2048_N1024 = 4,
    FORMA_M2048_K512_N2048  = 5,
    FORMA_M4096_K512_N2048  = 6,
    FORMA_M8192_K512_N2048  = 7,
};

/** Metadado estático de cada um dos 8 contratos universais `.e3`. */
struct DescritorContratoG15E3 {
    const char* arquivo;
    int m;
    int k;
    int n;
};

/** Tabela canônica dos 8 contratos universais `_lr_urtp` de 8 colunas XDNA 2. */
inline constexpr std::array<DescritorContratoG15E3, NUM_FORMAS_G15_E3> CONTRATOS_G15_E3 = {{
    {"densa_M2048_K2048_N4096_lr_urtp.e3", 2048, 2048, 4096},
    {"densa_M2048_K2048_N2048_lr_urtp.e3", 2048, 2048, 2048},
    {"densa_M2048_K2048_N1024_lr_urtp.e3", 2048, 2048, 1024},
    {"densa_M4096_K2048_N1024_lr_urtp.e3", 4096, 2048, 1024},
    {"densa_M8192_K2048_N1024_lr_urtp.e3", 8192, 2048, 1024},
    {"densa_M2048_K512_N2048_lr_urtp.e3",  2048,  512, 2048},
    {"densa_M4096_K512_N2048_lr_urtp.e3",  4096,  512, 2048},
    {"densa_M8192_K512_N2048_lr_urtp.e3",  8192,  512, 2048},
}};

/** Visão C-POD dos 4 operadores densos de uma camada do Muse Glimmer 1.5 para a montagem E3. */
struct PesosCamadaNPUG15 {
    MatrizDensaGlimmer15GPU qkv_gate{}; ///< [8704, 6656]
    MatrizDensaGlimmer15GPU o_proj{};   ///< [6656, 4096]
    MatrizDensaGlimmer15GPU gate_up{};  ///< [39936, 6656]
    MatrizDensaGlimmer15GPU down{};     ///< [6656, 19968]
};

/** Orçamento dinâmico de BOs XRT `host_only` calculado a partir da RAM física real do host (`48/64/96/128 GB`). */
struct OrcamentoNPUG15 {
    uint64_t ram_host_bytes = 0ull;
    uint32_t camadas_lookahead_qkv = 0u; ///< camadas com fatia `N=2048` (`3*K2048 + 1*K512`) pré-formatada
    uint32_t camadas_oproj = 0u;         ///< camadas com `o_proj` `N=6144` (`4096 + 2048`) pré-formatada
    uint32_t camadas_ffn_gate_up = 0u;   ///< camadas com fatia `gate_up` `N=2048` pré-formatada
    uint32_t camadas_ffn_down = 0u;      ///< camadas com fatia `down` `K=2560, N=4096` pré-formatada
    bool modo_eco = false;
};

/**
 * Calcula o orçamento ótimo de BOs XRT `host_only` sem estourar a RAM do sistema em APUs de `48/64/96/128 GB`.
 *
 * @param ram_bytes RAM física total do host retornada por `topologia_wgp::ram_fisica_host_bytes()`
 * @param modo_eco verdadeiro quando `--eco-mode` (`< 40 W`, `100%` das projeções via NPU) está ativo
 * @return OrcamentoNPUG15 limites de camadas pré-formatadas
 */
inline OrcamentoNPUG15 calcular_orcamento_bo_npu_g15(uint64_t ram_bytes, bool modo_eco) noexcept {
    constexpr uint64_t GIB = 1ull << 30;
    OrcamentoNPUG15 orc{};
    orc.ram_host_bytes = ram_bytes;
    orc.modo_eco = modo_eco;
    if (ram_bytes >= 112ull * GIB) {
        // 128 GB: todas as 52 camadas com lookahead QKV + o_proj + FFN gate_up + FFN down residentes em MemTile/host_only!
        orc.camadas_lookahead_qkv = 52u;
        orc.camadas_oproj = 52u;
        orc.camadas_ffn_gate_up = 52u;
        orc.camadas_ffn_down = 52u;
    } else if (ram_bytes >= 80ull * GIB) {
        // 96 GB: 52 camadas QKV + o_proj + 26 camadas FFN
        orc.camadas_lookahead_qkv = 52u;
        orc.camadas_oproj = 52u;
        orc.camadas_ffn_gate_up = 26u;
        orc.camadas_ffn_down = 26u;
    } else if (ram_bytes >= 56ull * GIB) {
        // 64 GB: 52 camadas QKV + 52 camadas o_proj
        orc.camadas_lookahead_qkv = 52u;
        orc.camadas_oproj = 52u;
        orc.camadas_ffn_gate_up = 0u;
        orc.camadas_ffn_down = 0u;
    } else {
        // 48 GB: 26 camadas QKV + 26 camadas o_proj (com staging sob demanda em --eco-mode)
        orc.camadas_lookahead_qkv = 26u;
        orc.camadas_oproj = 26u;
        orc.camadas_ffn_gate_up = 0u;
        orc.camadas_ffn_down = 0u;
    }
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

/** Tíquete assíncrono retornado ao despachar uma operação NPU de `1..4` fatias `K`. */
struct TicketNPUG15 {
    uint32_t slot = 0u;
    uint64_t seq = 0ull;
    uint32_t num_fatias_k = 0u;
    uint32_t m_forma = 2048u;
    uint32_t n_forma = 2048u;
    uint32_t n_validos = 2048u;
    uint32_t desl_linha_escala = 0u;
    const float* escala_int8 = nullptr;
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
 * Formata sem perda (`δ_W = 0`) uma sub-matriz `[forma.colunas, forma.reducao]` (`K ∈ {2048, 512}`) de qualquer um dos
 * `5` formatos residentes do Muse Glimmer 1.5 diretamente no leiaute físico `bfp16ebs8` (`indice_B`) da NPU XDNA 2.
 *
 * @llmdoc Suporta zero-padding automático em linhas (`desl_linha + col >= mat.linhas`, ex.: últimos `512` canais ao
 *   cobrir `6.656` com `4096 + 2048 + 1024` em `--eco-mode`) e em colunas (`0 B/lane` spill).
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

    // Em INT8, a escala por canal `escalas_f32` é aplicada no consumo FP32 (mantendo mantissa inteira exata em bfp16ebs8!)
    const size_t grupos_k8 = static_cast<size_t>(forma.reducao / 8);
    const size_t total = static_cast<size_t>(forma.colunas) * grupos_k8;

    for (size_t item = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         item < total;
         item += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const uint32_t col = static_cast<uint32_t>(item / grupos_k8);
        const uint32_t gk8 = static_cast<uint32_t>(item % grupos_k8);
        const uint32_t lin_abs = desl_linha + col;
        const uint32_t k_abs = desl_k + gk8 * 8u;

        uint8_t* dst = B_out + cadeia_NPU_E3::indice_B(static_cast<int>(col), static_cast<int>(gk8),
                                                       forma.reducao, forma.colunas_unidade) * 9u;
        if (lin_abs >= mat.linhas || k_abs >= mat.colunas) {
            #pragma unroll
            for (int i = 0; i < 9; ++i) dst[i] = 0u;
            continue;
        }

        float w16[16];
        decodificar_16_pesos_f32_g15(mat, vis_6b, vis_bp, vis_delta, lin_abs, k_abs & ~15u, 1.0f, w16);
        const float* w8 = w16 + (k_abs & 8u);

        uint16_t bits[8];
        unsigned expoente = 0u;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint16_t b = static_cast<uint16_t>(__float_as_uint(w8[e]) >> 16);
            bits[e] = b;
            const unsigned ex = (b >> 7) & 255u;
            if (ex > expoente) expoente = ex;
        }
        dst[0] = static_cast<uint8_t>(expoente);
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            dst[e + 1] = static_cast<uint8_t>(static_cast<int8_t>(cadeia_NPU_E3::mantissa_BF16(bits[e], expoente)));
        }
    }
}

/**
 * Quantiza uma fatia `K` (`2048` ou `512`) de `X` BF16 `[m_real, passo_x]` em `A_dst` (`bfp16ebs8`) via
 * `codificar_faixa_X_onda576_E3`, aguardando a liberação do slot em todas as fatias `0 .. F-1` e publicando
 * `seq_a_pronto` em escopo de sistema somente no último CTA entre todas as fatias concorrentes da projeção.
 *
 * @llmdoc Grid: `(32)`, Block: `(256)`, `0 B/lane` spill.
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
        if (ok && seq > SLOTS_ANEL_G15_E3) {
            const uint64_t alvo = seq - SLOTS_ANEL_G15_E3;
            const uint64_t t0 = __builtin_readsteadycounter();
            uint64_t liv = __scoped_atomic_load_n(&caixa->seq_slot_livre, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            uint64_t a_liv = __scoped_atomic_load_n(&caixa->seq_npu_a_livre, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            while (liv < alvo || a_liv < alvo) {
                if (__builtin_readsteadycounter() - t0 > prazo_ciclos ||
                    __scoped_atomic_load_n(erro_npu, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) != 0u) {
                    ok = 0u;
                    break;
                }
                __builtin_amdgcn_s_sleep(8);
                liv = __scoped_atomic_load_n(&caixa->seq_slot_livre, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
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
 * Aguarda `seq_c_pronto >= seq` em escopo de sistema, soma `1..4` fatias `C[0..num_fatias-1]` (`BF16` em ladrilhos `8×8`
 * `[M_forma, N_forma]` produzidos pela NPU XDNA 2) em `FP32`, aplica `escala_int8` opcional, grava ou acumula em `Y [m_real, passo_y]` e libera o slot.
 *
 * @llmdoc Grid: `(32)`, Block: `(256)`, leituras vetorizadas `uint4` (`8` BF16 = `16 B`), `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 4)
inline void consumir_C_fatias_g15_E3(
    const uint16_t* __restrict__ C0,
    const uint16_t* __restrict__ C1,
    const uint16_t* __restrict__ C2,
    const uint16_t* __restrict__ C3,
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
        uint32_t ok = (*erro_npu == 0u) ? 1u : 0u;
        if (ok) {
            const uint64_t t0 = __builtin_readsteadycounter();
            uint64_t pronto = __scoped_atomic_load_n(&caixa->seq_c_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            while (pronto < seq) {
                if (__builtin_readsteadycounter() - t0 > prazo_ciclos) {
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
        // Processa pacotes de 8 colunas BF16 (uint4) ao longo de [m_real, n_validos]
        const uint32_t pacotes_n = n_validos >> 3;
        const uint64_t total_pkt = uint64_t(m_real) * uint64_t(pacotes_n);
        const uint64_t passo_grid = uint64_t(gridDim.x) * uint64_t(blockDim.x);

        for (uint64_t pkt = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; pkt < total_pkt; pkt += passo_grid) {
            const uint32_t r = static_cast<uint32_t>(pkt / pacotes_n);
            const uint32_t c8 = static_cast<uint32_t>(pkt % pacotes_n) * 8u;
            const uint64_t off_c =
                (uint64_t(r >> 3) * uint64_t(n_forma >> 3) + uint64_t(c8 >> 3)) * 64ull + uint64_t(r & 7u) * 8ull;

            float soma[8];
            cadeia_NPU_E3::desempacotar_C_u4_em_f32(*reinterpret_cast<const uint4*>(C0 + off_c), soma);
            if (num_fatias >= 2u) {
                float p1[8];
                cadeia_NPU_E3::desempacotar_C_u4_em_f32(*reinterpret_cast<const uint4*>(C1 + off_c), p1);
                #pragma unroll
                for (int i = 0; i < 8; ++i) soma[i] += p1[i];
            }
            if (num_fatias >= 3u) {
                float p2[8];
                cadeia_NPU_E3::desempacotar_C_u4_em_f32(*reinterpret_cast<const uint4*>(C2 + off_c), p2);
                #pragma unroll
                for (int i = 0; i < 8; ++i) soma[i] += p2[i];
            }
            if (num_fatias >= 4u) {
                float p3[8];
                cadeia_NPU_E3::desempacotar_C_u4_em_f32(*reinterpret_cast<const uint4*>(C3 + off_c), p3);
                #pragma unroll
                for (int i = 0; i < 8; ++i) soma[i] += p3[i];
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
            caixa->ctas_consumo = 0u;
            __scoped_atomic_store_n(&caixa->seq_slot_livre, seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }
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
        if (caixas_ != nullptr) total += uint64_t(SLOTS_ANEL_G15_E3 * sizeof(CaixaSinalG15E3));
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

    /** Informa se a camada `c` possui lookahead QKV pré-formatado na NPU. */
    bool tem_lookahead_qkv(uint32_t c) const noexcept {
        return ativa() && c < orcamento_.camadas_lookahead_qkv && B_qkv_[c][0] != nullptr;
    }

    /** Informa se a camada `c` possui `o_proj` (`6144` canais = `4096 + 2048`) pré-formatada na NPU. */
    bool tem_oproj(uint32_t c) const noexcept {
        return ativa() && c < orcamento_.camadas_oproj && B_oproj_4096_[c][0] != nullptr && B_oproj_2048_[c][0] != nullptr;
    }

    /** Informa se a camada `c` possui fatia `N = 2048` de `gate_up` pré-formatada na NPU. */
    bool tem_ffn_gate_up(uint32_t c) const noexcept {
        return ativa() && c < orcamento_.camadas_ffn_gate_up && B_gate_up_[c][0] != nullptr;
    }

    /** Informa se a camada `c` possui fatia `K = 2048, N = 4096` de `down_proj` pré-formatada na NPU. */
    bool tem_ffn_down(uint32_t c) const noexcept {
        return ativa() && c < orcamento_.camadas_ffn_down && B_down_4096_[c][0] != nullptr;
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
                throw std::runtime_error("SessaoNPUGlimmer15E3: all 8 _lr_urtp contracts must share the single universal .xclbin");
            }
        }

        uint64_t ram_orcamento_bytes = topologia_wgp::ram_fisica_host_bytes();
        const double teto_ram_escopo_gb = cadeia_NPU_E3::orcamento_ram_gb_ativo_E3();
        if (teto_ram_escopo_gb > 0.0) {
            const double bytes_teto = teto_ram_escopo_gb * double(1ull << 30);
            if (bytes_teto < double(ram_orcamento_bytes)) {
                ram_orcamento_bytes = static_cast<uint64_t>(bytes_teto);
            }
        }
        orcamento_ = calcular_orcamento_bo_npu_g15(ram_orcamento_bytes, modo_eco);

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
        try {
            const auto qos = cadeia_NPU_E3::selecionar_qos_hw_context_E3<xrt::hw_context::cfg_param_type>(
                cadeia_NPU_E3::multi_residente_ativo_E3(false));
            contexto_ = std::make_unique<xrt::hw_context>(*dispositivo_, binario_->get_uuid(), qos);
        } catch (...) {
            contexto_ = std::make_unique<xrt::hw_context>(*dispositivo_, binario_->get_uuid());
        }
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

        // Aloca o anel coerente A[4][16] e C[4][16] dimensionado para M=2048 (ou M=8192 no slot 0..3 em ondas M8B)
        const size_t bytes_a_k2048 = size_t(2048u) * size_t(2048u / 8u) * 9u;
        const size_t bytes_a_k512  = size_t(2048u) * size_t(512u / 8u) * 9u;
        const size_t bytes_c_n4096 = size_t(2048u) * size_t(4096u) * 2u;
        for (uint32_t s = 0u; s < SLOTS_ANEL_G15_E3; ++s) {
            for (uint32_t f = 0u; f < 3u; ++f) A_[f][s].montar(*dispositivo_, grp_a, bytes_a_k2048);
            A_[3][s].montar(*dispositivo_, grp_a, bytes_a_k512);
            for (uint32_t f = 0u; f < MAX_FATIAS_K_G15_E3; ++f) C_[f][s].montar(*dispositivo_, grp_c, bytes_c_n4096);
        }

        if (hipHostMalloc(reinterpret_cast<void**>(&caixas_), SLOTS_ANEL_G15_E3 * sizeof(CaixaSinalG15E3),
                          hipHostMallocCoherent) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&d_erro_npu_), sizeof(uint32_t),
                          hipHostMallocCoherent | hipHostMallocMapped) != hipSuccess) {
            throw std::runtime_error("SessaoNPUGlimmer15E3: coherent hipHostMalloc failed");
        }
        std::memset(caixas_, 0, SLOTS_ANEL_G15_E3 * sizeof(CaixaSinalG15E3));
        *d_erro_npu_ = 0u;

        hipStream_t st_fmt = nullptr;
        if (hipStreamCreateWithFlags(&st_fmt, hipStreamNonBlocking) != hipSuccess) {
            throw std::runtime_error("SessaoNPUGlimmer15E3: hipStreamCreateWithFlags failed");
        }

        std::vector<PedidoFormatarB_> pedidos;
        for (uint32_t c = 0u; c < uint32_t(dimensoes_glimmer15::CAMADAS); ++c) {
            if (((mascara_camadas >> c) & 1ull) == 0ull) continue;
            const auto& L = camadas[c];
            // 1) Lookahead QKV: primeiros 2048 canais de q_proj com K = 3*2048 + 1*512 = 6656 exato!
            if (c < orcamento_.camadas_lookahead_qkv && L.qkv_gate.pronta()) {
                esc_qkv_[c] = eh_formato_int8_(L.qkv_gate) ? L.qkv_gate.escalas_f32 : nullptr;
                for (uint32_t fk = 0u; fk < 3u; ++fk) {
                    pedidos.push_back({&B_qkv_[c][fk], &L.qkv_gate, 0u, fk * 2048u, FORMA_M2048_K2048_N2048});
                }
                pedidos.push_back({&B_qkv_[c][3], &L.qkv_gate, 0u, 6144u, FORMA_M2048_K512_N2048});
            }
            // 2) Saída de atenção o_proj (K=4096 = 2*2048): 4096 + 2048 = 6144 canais na NPU (+ 1024 cauda em eco-mode)
            if (c < orcamento_.camadas_oproj && L.o_proj.pronta()) {
                esc_oproj_[c] = eh_formato_int8_(L.o_proj) ? L.o_proj.escalas_f32 : nullptr;
                for (uint32_t fk = 0u; fk < 2u; ++fk) {
                    pedidos.push_back({&B_oproj_4096_[c][fk], &L.o_proj, 0u,    fk * 2048u, FORMA_M2048_K2048_N4096});
                    pedidos.push_back({&B_oproj_2048_[c][fk], &L.o_proj, 4096u, fk * 2048u, FORMA_M2048_K2048_N2048});
                    if (modo_eco) {
                        pedidos.push_back({&B_oproj_cauda_eco_[c][fk], &L.o_proj, 6144u, fk * 2048u, FORMA_M2048_K2048_N1024});
                    }
                }
            }
            // 3) FFN SwiGLU gate_up (K=6656 = 3*2048 + 512): fatia N=2048 na NPU em co-processamento com a GPU!
            if (c < orcamento_.camadas_ffn_gate_up && L.gate_up.pronta()) {
                esc_gate_up_[c] = eh_formato_int8_(L.gate_up) ? L.gate_up.escalas_f32 : nullptr;
                for (uint32_t fk = 0u; fk < 3u; ++fk) {
                    pedidos.push_back({&B_gate_up_[c][fk], &L.gate_up, 0u, fk * 2048u, FORMA_M2048_K2048_N2048});
                }
                pedidos.push_back({&B_gate_up_[c][3], &L.gate_up, 0u, 6144u, FORMA_M2048_K512_N2048});
            }
            // 4) FFN SwiGLU down_proj (K=19968): fatia K=4096 (2*2048) x N=4096 na NPU somada à fatia complementar GPU!
            if (c < orcamento_.camadas_ffn_down && L.down.pronta()) {
                esc_down_[c] = eh_formato_int8_(L.down) ? L.down.escalas_f32 : nullptr;
                for (uint32_t fk = 0u; fk < 2u; ++fk) {
                    pedidos.push_back({&B_down_4096_[c][fk], &L.down, 0u, fk * 2048u, FORMA_M2048_K2048_N4096});
                }
            }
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

    /** Despacha o lookahead `qkv_gate` `[0..2048, 0..6656]` (`3 × K2048 + 1 × K512`) da camada `c` na NPU XDNA 2. */
    TicketNPUG15 enfileirar_lookahead_qkv(
        uint32_t c, const uint16_t* x_onda, uint32_t passo_x, uint32_t m_onda, hipStream_t st, bool ao_lado = false
    ) {
        std::array<uint8_t, 4> f_idx = {
            FORMA_M2048_K2048_N2048, FORMA_M2048_K2048_N2048, FORMA_M2048_K2048_N2048, FORMA_M2048_K512_N2048
        };
        std::array<uint32_t, 4> d_k = {0u, 2048u, 4096u, 6144u};
        std::array<xrt::bo*, 4> bos = {
            B_qkv_[c][0].get(), B_qkv_[c][1].get(), B_qkv_[c][2].get(), B_qkv_[c][3].get()
        };
        return enfileirar_fatias_(4u, f_idx, d_k, bos, 2048u, 0u, esc_qkv_[c], x_onda, passo_x, m_onda, st, ao_lado);
    }

    /** Despacha a faixa principal `N = 4096` (`[0..4096)`) ou `N = 2048` (`[4096..6144)`) de `o_proj` (`K = 4096 = 2 × 2048`). */
    TicketNPUG15 enfileirar_oproj_faixa(
        uint32_t c, bool segunda_faixa_2048, const uint16_t* attn_onda, uint32_t passo_x, uint32_t m_onda,
        hipStream_t st, bool ao_lado = false
    ) {
        const uint8_t fi = segunda_faixa_2048 ? FORMA_M2048_K2048_N2048 : FORMA_M2048_K2048_N4096;
        const uint32_t n_val = segunda_faixa_2048 ? 2048u : 4096u;
        const uint32_t desl_esc = segunda_faixa_2048 ? 4096u : 0u;
        std::array<uint8_t, 4> f_idx = {fi, fi, 0u, 0u};
        std::array<uint32_t, 4> d_k = {0u, 2048u, 0u, 0u};
        std::array<xrt::bo*, 4> bos = {
            segunda_faixa_2048 ? B_oproj_2048_[c][0].get() : B_oproj_4096_[c][0].get(),
            segunda_faixa_2048 ? B_oproj_2048_[c][1].get() : B_oproj_4096_[c][1].get(),
            nullptr, nullptr
        };
        return enfileirar_fatias_(2u, f_idx, d_k, bos, n_val, desl_esc, esc_oproj_[c],
                                  attn_onda, passo_x, m_onda, st, ao_lado);
    }

    /** Despacha a cauda `[6144..6656)` (`512` canais válidos em contrato `N = 1024`) de `o_proj` em `--eco-mode`. */
    TicketNPUG15 enfileirar_oproj_cauda_eco(
        uint32_t c, const uint16_t* attn_onda, uint32_t passo_x, uint32_t m_onda, hipStream_t st, bool ao_lado = false
    ) {
        std::array<uint8_t, 4> f_idx = {FORMA_M2048_K2048_N1024, FORMA_M2048_K2048_N1024, 0u, 0u};
        std::array<uint32_t, 4> d_k = {0u, 2048u, 0u, 0u};
        std::array<xrt::bo*, 4> bos = {B_oproj_cauda_eco_[c][0].get(), B_oproj_cauda_eco_[c][1].get(), nullptr, nullptr};
        return enfileirar_fatias_(2u, f_idx, d_k, bos, 512u, 6144u, esc_oproj_[c],
                                  attn_onda, passo_x, m_onda, st, ao_lado);
    }

    /** Despacha a fatia `N = 2048` (`[0..2048)`) de `gate_up` (`K = 6656 = 3 × 2048 + 512`) na NPU enquanto a GPU roda `[2048..39936)`. */
    TicketNPUG15 enfileirar_ffn_gate_up(
        uint32_t c, const uint16_t* h_ffn, uint32_t passo_x, uint32_t m_onda, hipStream_t st, bool ao_lado = false
    ) {
        std::array<uint8_t, 4> f_idx = {
            FORMA_M2048_K2048_N2048, FORMA_M2048_K2048_N2048, FORMA_M2048_K2048_N2048, FORMA_M2048_K512_N2048
        };
        std::array<uint32_t, 4> d_k = {0u, 2048u, 4096u, 6144u};
        std::array<xrt::bo*, 4> bos = {
            B_gate_up_[c][0].get(), B_gate_up_[c][1].get(), B_gate_up_[c][2].get(), B_gate_up_[c][3].get()
        };
        return enfileirar_fatias_(4u, f_idx, d_k, bos, 2048u, 0u, esc_gate_up_[c], h_ffn, passo_x, m_onda, st, ao_lado);
    }

    /** Despacha a fatia `K = 4096` (`[0..4096)`, `2 × K2048`) × `N = 4096` de `down_proj` na NPU enquanto a GPU roda `[4096..19968)`. */
    TicketNPUG15 enfileirar_ffn_down_k4096(
        uint32_t c, const uint16_t* swiglu_onda, uint32_t passo_x, uint32_t m_onda, hipStream_t st, bool ao_lado = false
    ) {
        std::array<uint8_t, 4> f_idx = {FORMA_M2048_K2048_N4096, FORMA_M2048_K2048_N4096, 0u, 0u};
        std::array<uint32_t, 4> d_k = {0u, 2048u, 0u, 0u};
        std::array<xrt::bo*, 4> bos = {B_down_4096_[c][0].get(), B_down_4096_[c][1].get(), nullptr, nullptr};
        return enfileirar_fatias_(2u, f_idx, d_k, bos, 4096u, 0u, esc_down_[c], swiglu_onda, passo_x, m_onda, st, ao_lado);
    }

    /** Consome assincronamente na GPU o resultado `C` de um `TicketNPUG15`, gravando ou somando em `Y`. */
    void consumir_ticket(
        const TicketNPUG15& tk, uint16_t* Y, uint32_t m_onda, uint32_t passo_y, uint32_t desl_y,
        bool acumular, hipStream_t st
    ) {
        lancar_hip_(consumir_C_fatias_g15_E3, dim3(32u), dim3(256u), st, false,
                    static_cast<const uint16_t*>(C_[0][tk.slot].gpu),
                    static_cast<const uint16_t*>(C_[1][tk.slot].gpu),
                    static_cast<const uint16_t*>(C_[2][tk.slot].gpu),
                    static_cast<const uint16_t*>(C_[3][tk.slot].gpu),
                    tk.num_fatias_k, tk.n_forma, tk.n_validos, tk.escala_int8, tk.desl_linha_escala,
                    Y, m_onda, passo_y, desl_y, acumular,
                    &caixas_[tk.slot], tk.seq, d_erro_npu_, PRAZO_CICLOS_GPU_G15_E3);
    }

    /** Encerra de forma limpa o trabalhador XRT e libera todos os BOs mapeados (salvo retenção por falha fatal ERT). */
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
                for (auto& lin : m) for (auto& p : lin) (void)p.release();
            };
            reter_mat(B_qkv_);
            reter_mat(B_oproj_4096_);
            reter_mat(B_oproj_2048_);
            reter_mat(B_oproj_cauda_eco_);
            reter_mat(B_gate_up_);
            reter_mat(B_down_4096_);
            for (auto& arr : A_) for (auto& b : arr) b.reter_sem_destruir();
            for (auto& arr : C_) for (auto& b : arr) b.reter_sem_destruir();
            for (auto& r : runs_) (void)r.release();
            for (auto& i : inst_bo_) (void)i.release();
            (void)kernel_.release();
            (void)contexto_.release();
            (void)binario_.release();
            (void)dispositivo_.release();
            caixas_ = nullptr;
            d_erro_npu_ = nullptr;
            std::fprintf(stderr, "SESSAO-E3-G15 desfecho=RETIDA_POR_FALHA_XRT\n");
            std::fflush(stderr);
            return false;
        }

        B_qkv_ = {};
        B_oproj_4096_ = {};
        B_oproj_2048_ = {};
        B_oproj_cauda_eco_ = {};
        B_gate_up_ = {};
        B_down_4096_ = {};
        for (auto& arr : A_) for (auto& b : arr) b.fechar();
        for (auto& arr : C_) for (auto& b : arr) b.fechar();
        for (auto& r : runs_) r.reset();
        for (auto& i : inst_bo_) i.reset();
        kernel_.reset();
        contexto_.reset();
        binario_.reset();
        dispositivo_.reset();

        if (caixas_) { (void)hipHostFree(caixas_); caixas_ = nullptr; }
        if (d_erro_npu_) { (void)hipHostFree(d_erro_npu_); d_erro_npu_ = nullptr; }
        return true;
    }

private:
    struct ItemFilaG15_ {
        uint8_t num_fatias_k = 0u;
        uint8_t slot = 0u;
        uint64_t seq = 0ull;
        std::array<uint8_t, MAX_FATIAS_K_G15_E3> idx_forma{};
        std::array<xrt::bo*, MAX_FATIAS_K_G15_E3> b{};
    };

    struct PedidoFormatarB_ {
        std::unique_ptr<xrt::bo>* destino = nullptr;
        const MatrizDensaGlimmer15GPU* matriz = nullptr;
        uint32_t desl_linha = 0u;
        uint32_t desl_k = 0u;
        uint8_t idx_forma = 0u;
    };

    OrcamentoNPUG15 orcamento_{};
    std::unique_ptr<xrt::device> dispositivo_;
    std::unique_ptr<xrt::xclbin> binario_;
    std::unique_ptr<xrt::hw_context> contexto_;
    std::unique_ptr<xrt::kernel> kernel_;
    uint32_t quantidade_argumentos_ = 0u;

    std::array<cadeia_NPU_E3::Forma, NUM_FORMAS_G15_E3> formas_{};
    std::array<std::unique_ptr<xrt::bo>, NUM_FORMAS_G15_E3> inst_bo_{};
    std::array<uint32_t, NUM_FORMAS_G15_E3> ninstr_{};
    std::array<std::unique_ptr<xrt::run>, 4> runs_{};

    std::array<std::array<BufferMapeadoG15E3, SLOTS_ANEL_G15_E3>, MAX_FATIAS_K_G15_E3> A_{};
    std::array<std::array<BufferMapeadoG15E3, SLOTS_ANEL_G15_E3>, MAX_FATIAS_K_G15_E3> C_{};
    CaixaSinalG15E3* caixas_ = nullptr;
    uint32_t* d_erro_npu_ = nullptr;

    std::array<std::array<std::unique_ptr<xrt::bo>, 4>, dimensoes_glimmer15::CAMADAS> B_qkv_{};
    std::array<const float*, dimensoes_glimmer15::CAMADAS> esc_qkv_{};
    std::array<std::array<std::unique_ptr<xrt::bo>, 2>, dimensoes_glimmer15::CAMADAS> B_oproj_4096_{};
    std::array<std::array<std::unique_ptr<xrt::bo>, 2>, dimensoes_glimmer15::CAMADAS> B_oproj_2048_{};
    std::array<std::array<std::unique_ptr<xrt::bo>, 2>, dimensoes_glimmer15::CAMADAS> B_oproj_cauda_eco_{};
    std::array<const float*, dimensoes_glimmer15::CAMADAS> esc_oproj_{};
    std::array<std::array<std::unique_ptr<xrt::bo>, 4>, dimensoes_glimmer15::CAMADAS> B_gate_up_{};
    std::array<const float*, dimensoes_glimmer15::CAMADAS> esc_gate_up_{};
    std::array<std::array<std::unique_ptr<xrt::bo>, 2>, dimensoes_glimmer15::CAMADAS> B_down_4096_{};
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
    uint64_t seq_emitida_ = 0ull;
    bool fechada_ = false;
    bool ativa_ = false;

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

    void formatar_lote_b_(const std::vector<PedidoFormatarB_>& pedidos, int grp_b, hipStream_t st_fmt) {
        constexpr size_t LOTE = size_t(SLOTS_ANEL_G15_E3);
        for (size_t ini = 0u; ini < pedidos.size(); ini += LOTE) {
            const size_t fim = std::min(pedidos.size(), ini + LOTE);
            for (size_t j = ini; j < fim; ++j) {
                const auto& p = pedidos[j];
                const auto& forma = formas_[p.idx_forma];
                const size_t bytes_b = size_t(forma.colunas) * size_t(forma.reducao / 8) * 9u;
                const auto& stg = C_[0][j - ini];
                if (bytes_b > stg.capacidade) {
                    throw std::runtime_error("SessaoNPUGlimmer15E3: staging buffer smaller than formatted B slice");
                }
                lancar_hip_(preparar_B_g15_universal_E3, dim3(256u), dim3(256u), st_fmt, j > ini,
                            *p.matriz, static_cast<uint8_t*>(stg.gpu), p.desl_linha, p.desl_k, forma);
            }
            if (hipStreamSynchronize(st_fmt) != hipSuccess) {
                throw std::runtime_error("SessaoNPUGlimmer15E3: GPU B formatting synchronization failed");
            }
            for (size_t j = ini; j < fim; ++j) {
                const auto& p = pedidos[j];
                const auto& forma = formas_[p.idx_forma];
                const size_t bytes_b = size_t(forma.colunas) * size_t(forma.reducao / 8) * 9u;
                const size_t cap_b = ((bytes_b + 65535u) / 65536u) * 65536u;
                const auto& stg = C_[0][j - ini];
                auto bo = std::make_unique<xrt::bo>(*dispositivo_, cap_b, xrt::bo::flags::host_only, grp_b);
                void* dst = bo->map<void*>();
                if (!dst) throw std::runtime_error("SessaoNPUGlimmer15E3: failed to map B host_only BO");
                std::memcpy(dst, stg.host, bytes_b);
                if (cap_b > bytes_b) std::memset(static_cast<uint8_t*>(dst) + bytes_b, 0, cap_b - bytes_b);
                bo->sync(XCL_BO_SYNC_BO_TO_DEVICE, cap_b, 0u);
                *p.destino = std::move(bo);
            }
        }
        for (uint32_t s = 0u; s < SLOTS_ANEL_G15_E3; ++s) {
            std::memset(C_[0][s].host, 0, C_[0][s].capacidade);
        }
    }

    TicketNPUG15 enfileirar_fatias_(
        uint32_t num_fatias,
        const std::array<uint8_t, 4>& f_idx,
        const std::array<uint32_t, 4>& desl_k,
        const std::array<xrt::bo*, 4>& bos,
        uint32_t n_validos,
        uint32_t desl_escala,
        const float* escala_int8,
        const uint16_t* x_onda,
        uint32_t passo_x,
        uint32_t m_onda,
        hipStream_t st,
        bool ao_lado
    ) {
        const auto& f0 = formas_[f_idx[0]];
        if (!ativa_ || m_onda == 0u || m_onda > uint32_t(f0.linhas)) {
            throw std::runtime_error("SessaoNPUGlimmer15E3: invalid session state or wave length");
        }
        uint64_t seq = 0ull;
        uint32_t slot = 0u;
        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (falha_) std::rethrow_exception(falha_);
            seq = ++seq_emitida_;
            slot = static_cast<uint32_t>((seq - 1ull) % SLOTS_ANEL_G15_E3);
        }
        (void)ao_lado;  // A fatia fk == 0 SEMPRE sincroniza com o kernel produtor anterior no stream (barreira implícita)!
        constexpr uint32_t CTAS_POR_FATIA = 32u;
        const uint32_t total_ctas_todas_fatias = num_fatias * CTAS_POR_FATIA;
        for (uint32_t fk = 0u; fk < num_fatias; ++fk) {
            lancar_hip_(preparar_X_fatia_g15_E3, dim3(CTAS_POR_FATIA), dim3(256u), st, /*ao_lado=*/(fk > 0u),
                        x_onda, passo_x, m_onda, desl_k[fk],
                        static_cast<uint8_t*>(A_[fk][slot].gpu),
                        &caixas_[slot], seq, formas_[f_idx[fk]], d_erro_npu_, PRAZO_CICLOS_GPU_G15_E3,
                        total_ctas_todas_fatias);
        }
        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (falha_) std::rethrow_exception(falha_);
            fila_.push_back(ItemFilaG15_{static_cast<uint8_t>(num_fatias), static_cast<uint8_t>(slot), seq, f_idx, bos});
        }
        cv_.notify_one();
        return TicketNPUG15{
            slot, seq, num_fatias, uint32_t(f0.linhas), uint32_t(f0.colunas), n_validos, desl_escala, escala_int8
        };
    }

    void desbloquear_erro_() noexcept {
        if (!caixas_) return;
        for (uint32_t s = 0u; s < SLOTS_ANEL_G15_E3; ++s) {
            __atomic_store_n(&caixas_[s].erro_npu, 1u, __ATOMIC_RELAXED);
            __atomic_store_n(&caixas_[s].seq_c_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
            __atomic_store_n(&caixas_[s].seq_slot_livre, ~uint64_t(0) >> 1, __ATOMIC_RELEASE);
            __atomic_store_n(&caixas_[s].seq_npu_a_livre, ~uint64_t(0) >> 1, __ATOMIC_RELEASE);
        }
    }

    void laco_trabalhador_() noexcept {
        struct EmVoo {
            uint32_t run_idx = 0u;
            uint8_t slot = 0u;
            uint64_t seq = 0ull;
            bool fim_item = false;
        };
        std::array<EmVoo, 2> voo{};
        uint32_t n_voo = 0u;
        uint32_t cab_voo = 0u;
        uint32_t cursor_run = 0u;
        ItemFilaG15_ atual{};
        uint8_t prox_fk = 0u;
        bool tem_atual = false;

        auto item_pronto = [&](const ItemFilaG15_& it) noexcept -> bool {
            if (__atomic_load_n(&caixas_[it.slot].seq_a_pronto, __ATOMIC_ACQUIRE) < it.seq) return false;
            if (it.seq > SLOTS_ANEL_G15_E3) {
                if (__atomic_load_n(&caixas_[it.slot].seq_slot_livre, __ATOMIC_ACQUIRE) < it.seq - SLOTS_ANEL_G15_E3)
                    return false;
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
                throw std::runtime_error("SessaoNPUGlimmer15E3: XDNA 2 ERT command timeout or error");
            }
            if (ev.fim_item) {
                __atomic_store_n(&caixas_[ev.slot].seq_npu_a_livre, ev.seq, __ATOMIC_RELEASE);
                __atomic_store_n(&caixas_[ev.slot].seq_c_pronto, ev.seq, __ATOMIC_RELEASE);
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
                            ocupado_trabalhador_ = false;
                            cv_ocioso_.notify_all();
                            cv_.wait(lk, [&]() { return parar_ || !fila_.empty(); });
                            if (parar_ && fila_.empty()) return;
                        }
                        if (n_voo > 0u && !item_pronto(fila_.front())) break;
                        atual = fila_.front();
                        fila_.pop_front();
                        ocupado_trabalhador_ = true;
                        tem_atual = true;
                        prox_fk = 0u;
                    }

                    if (prox_fk == 0u) {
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
                        if (__atomic_load_n(&caixas_[atual.slot].seq_a_pronto, __ATOMIC_ACQUIRE) == ~uint64_t(0) ||
                            __atomic_load_n(&caixas_[atual.slot].erro_preparo, __ATOMIC_ACQUIRE) != 0u) {
                            throw std::runtime_error("SessaoNPUGlimmer15E3: GPU activation preparation reported error");
                        }
                    }

                    fatal_xrt = true;
                    const uint32_t r = (cursor_run++) & 3u;
                    auto& cmd = *runs_[r];
                    const uint8_t fi = atual.idx_forma[prox_fk];
                    auto& bo_a = *A_[prox_fk][atual.slot].buffer;
                    auto& bo_c = *C_[prox_fk][atual.slot].buffer;
                    cmd.set_arg(1, *inst_bo_[fi]);
                    cmd.set_arg(2, ninstr_[fi]);
                    cmd.set_arg(3, bo_a);
                    cmd.set_arg(4, *atual.b[prox_fk]);
                    cmd.set_arg(5, bo_c);
                    if (quantidade_argumentos_ == 8u) {
                        cmd.set_arg(6, bo_a);
                        cmd.set_arg(7, bo_a);
                    }
                    cmd.start();

                    ++prox_fk;
                    const bool fim = (prox_fk == atual.num_fatias_k);
                    voo[(cab_voo + n_voo) & 1u] = EmVoo{r, atual.slot, atual.seq, fim};
                    ++n_voo;
                    if (fim) tem_atual = false;
                }

                if (n_voo > 0u) {
                    fatal_xrt = true;
                    retirar_mais_antigo();
                } else if (abortado_.load(std::memory_order_acquire)) {
                    std::unique_lock<std::mutex> lk(mutex_);
                    fila_.clear();
                    if (parar_) return;
                    cv_.wait(lk, [&]() { return parar_; });
                    return;
                }
            } catch (...) {
                const auto ex = std::current_exception();
                for (uint32_t k = 0u; k < n_voo; ++k) {
                    try {
                        auto& r_cmd = *runs_[voo[(cab_voo + k) & 1u].run_idx];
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
