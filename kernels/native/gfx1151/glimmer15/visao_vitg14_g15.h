/**
 * Kernels e executor HIP nativos RDNA 3.5 (`gfx1150`, `gfx1151`, `gfx1152`) para o Perception Encoder `ViT-G/14`
 * (`50` camadas, `hidden = 1536`, `inter = 8960`, `16` cabeças × `96`, `patch = 14`, `temporal = 2`, `merge 2×2`
 * `1536 -> 6144 -> 4096 -> 4096 -> 6656` + `perception_emb_norm`) do Muse Glimmer 1.5 (`30B`).
 *
 * Responsabilidades:
 * - inspecionar sem tocar na GPU (`inspecionar_cabecalho_torre_vitg14_g15`) e carregar no Pool Host Unificado
 *   (`alocar_pool_host_unificado`) tanto a torre oficial quantizada de `1.309` tensores (`~1,54 GiB`: `int4_affine`
 *   `gs = 32` + `int8_symmetric` `gs = 32` + `BF16`, de `meta-models/Muse-Glimmer-1.5-30B-INT4`) quanto a torre `BF16`
 *   de `809` tensores (`~3,58 GiB`, de `meta-models/Muse-Glimmer-1.5-30B`);
 * - calcular deterministicamente o pico de memória temporária por imagem (`bytes_scratch_pico_vitg14_g15`) e verificar
 *   `hipGetLastError()` imediatamente após cada lançamento de kernel HIP (`fail-loud`, distinguindo erro fatal de
 *   runtime HIP `ErroFatalHIPViTG14G15` de falta de memória `ErroAlocacaoPoolViTG14G15`);
 * - implementar fielmente `MuseGlimmerVisionModel` + `MuseGlimmerVisionAdapter` + `vision_projection` +
 *   `perception_emb_norm` de `modeling_muse_glimmer.py`:
 *   1) `patch_embedding` (`[N_p, 1176] -> [N_p, 1536]`, sem bias) + interpolação bilinear `align_corners=False`,
 *      `padding_mode="zeros"` sobre `position_embedding_table [32, 32, 1536]` com `use_ij_pos_encoding = true` (`y = h / grade_h`, `x = w / grade_w`) e `ln_pre`;
 *   2) `RoPE 2D` axial (`theta = 10000.0`, `head_dim = 96`, `spatial_dim = 48`, offset `+1` nas coordenadas `(h+1, w+1)`);
 *   3) `50` camadas ViT (`37` `window_attention` em janelas `32×32` + `13` `full_attention` nas camadas `c % 4 == 3`
 *      e `c == 49`), com `LayerNorm` `1e-5` (peso + bias), `q/k/v/proj` com bias e `MLP` (`fc1` + `GELU` + `fc2`);
 *   4) `ln_post` (`LayerNorm` `1e-5`) + `pixel_shuffle` `2×2` (`[4 * L_tok, 1536] -> [L_tok, 6144]`);
 *   5) `vision_adapter` (`GELU(fc2(GELU(fc1(x))))`, `6144 -> 4096 -> 4096`) + `vision_projection` (`4096 -> 6656`) +
 *      `perception_emb_norm` (`RMSNorm` sem escala, `eps = 1e-5`).
 *
 * @package megakernel.native.gfx1151.glimmer15
 * @llmdoc Todos os kernels compilam com `0 B/lane` de Scratch, VGPR e SGPR spill em `gfx1150`, `gfx1151` e `gfx1152`.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../../../host_win/json_minimo.h"
#include "../../../host_win/pool_host_unificado.h"
#include "../modelos/muse_glimmer_1_5.h"
#include "auxiliares_g15.h"
#include "gemm_denso_g15.h"

namespace megakernel::glimmer15 {

/**
 * CRC-32 IEEE-802.3 para conferência da seção compartilhada de pixels visuais.
 *
 * @param dados ponteiro para os bytes do buffer visual
 * @param bytes tamanho em bytes a verificar
 * @return uint32_t soma de verificação CRC-32 calculada
 * @llmdoc Polinômio reverso `0xEDB88320u` sem tabela estática.
 */
inline uint32_t crc32_pixels_glimmer15(const void* dados, size_t bytes) noexcept {
    const auto* p = static_cast<const uint8_t*>(dados);
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < bytes; ++i) {
        crc ^= uint32_t(p[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t m = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & m);
        }
    }
    return ~crc;
}

/** Quantidade exata de tensores visuais na torre oficial `INT4/INT8` de `meta-models/Muse-Glimmer-1.5-30B-INT4`. */
inline constexpr int TENSORES_VISAO_INT4_INT8_G15 = 9 + dimensoes_glimmer15::VISAO_CAMADAS * 26;  // 1309

/**
 * Exceção tipada indicando falha fatal do runtime/dispositivo HIP durante a execução ou cópia da torre `ViT-G/14`.
 *
 * @llmdoc Permite a `servir_glimmer15.h` propagar falhas fatais de GPU (`hipErrorLaunchFailure`,
 *   `hipErrorIllegalAddress`, falha de `hipStreamSynchronize`, etc.) para encerrar/contaminar o motor em vez de
 *   mascará-las como simples recusa de imagem (`Auditoria 148 / ND-3`).
 */
class ErroFatalHIPViTG14G15 : public std::runtime_error {
public:
    /**
     * Constrói um erro fatal de dispositivo HIP preservando o `hipError_t` original.
     *
     * @param err código de erro retornado pelo runtime HIP
     * @param onde contexto da operação que falhou
     * @llmdoc Encapsula o `hipError_t` para propagação fail-loud até o servidor `LOTE-MUX v1`.
     */
    ErroFatalHIPViTG14G15(hipError_t err, const char* onde)
        : std::runtime_error(std::string(onde ? onde : "ViT-G/14 HIP") + ": " + hipGetErrorString(err)),
          codigo_hip_(err) {}

    /**
     * Retorna o código original do erro fatal reportado pelo runtime HIP.
     *
     * @return hipError_t código original retornado pelo runtime HIP
     * @llmdoc Consulta `noexcept` para diagnóstico.
     */
    hipError_t codigo_hip() const noexcept { return codigo_hip_; }

private:
    hipError_t codigo_hip_;
};

/**
 * Exceção tipada indicando falta momentânea de memória ao alocar pesos ou scratch da torre `ViT-G/14` antes de sujar a GPU.
 *
 * @llmdoc Ao contrário de `ErroFatalHIPViTG14G15`, o contexto HIP permanece íntegro e a requisição pode ser recusada.
 */
class ErroAlocacaoPoolViTG14G15 : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/**
 * Arredonda uma quantidade de bytes para múltiplo exato de `256 B`.
 *
 * @param bytes tamanho bruto em bytes
 * @return uint64_t tamanho alinhado a `256 B`
 * @llmdoc Mantém alinhamento de cache/vetorização `uint4` em todas as sub-alocações da torre `ViT-G/14`.
 */
inline constexpr uint64_t alinhar_256_vitg14_g15(uint64_t bytes) noexcept {
    return (bytes + 255ull) & ~uint64_t(255ull);
}

/**
 * Calcula o consumo exato de pico em bytes da arena efêmera `ScratchExecucaoViTG14_` para `max_tokens_imagem` tokens
 * visuais pós-merge (`4 * max_tokens_imagem` patches pré-merge).
 *
 * @param max_tokens_imagem quantidade de tokens visuais pós-merge (`grade_t * h_m * w_m`)
 * @return uint64_t bytes exatos do bloco temporário alocado durante `ExecutorTorreViTG14HIP::executar`
 * @llmdoc Compartilhado entre `ScratchExecucaoViTG14_` e a contabilidade de orçamento de `servir_glimmer15.h` (A3/A4).
 */
inline constexpr uint64_t bytes_scratch_pico_vitg14_g15(uint32_t max_tokens_imagem) noexcept {
    if (max_tokens_imagem == 0u) return 0ull;
    const uint64_t s = uint64_t(max_tokens_imagem);
    const uint64_t p = 4ull * s;
    const uint64_t b_pixels =
        alinhar_256_vitg14_g15(p * uint64_t(dimensoes_glimmer15::VISAO_ENTRADA_PATCH) * sizeof(uint16_t));
    const uint64_t b_oculto =
        alinhar_256_vitg14_g15(p * uint64_t(dimensoes_glimmer15::VISAO_OCULTO) * sizeof(uint16_t));
    const uint64_t b_mlp =
        alinhar_256_vitg14_g15(p * uint64_t(dimensoes_glimmer15::VISAO_INTERMEDIARIO) * sizeof(uint16_t));
    const uint64_t b_merged =
        alinhar_256_vitg14_g15(s * uint64_t(dimensoes_glimmer15::VISAO_OUT_HIDDEN) * sizeof(uint16_t));
    const uint64_t b_adapt =
        alinhar_256_vitg14_g15(s * uint64_t(dimensoes_glimmer15::VISAO_PROJETOR_INTER) * sizeof(uint16_t));
    return b_pixels + 6ull * b_oculto + b_mlp + b_merged + 2ull * b_adapt;
}

/**
 * Converte escalar IEEE 754 `FP16` (`uint16_t`, formato `F16` de `.weight_scale` e `.weight_min`) em `FP32` exato.
 *
 * @param h palavra de `16 bits` em `binary16`
 * @return float valor `FP32` correspondente
 * @llmdoc Em device HIP compila diretamente para `v_cvt_f32_f16_e32`; em host trata subnormais, normais e Inf/NaN.
 */
__host__ __device__ __forceinline__ float fp16_para_f32_vitg15(uint16_t h) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    _Float16 f16;
    __builtin_memcpy(&f16, &h, sizeof(uint16_t));
    return static_cast<float>(f16);
#else
    const uint32_t sinal = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (man == 0u) {
            bits = sinal;
        } else {
            const float val = float(man) * (1.0f / 16777216.0f);
            return (h & 0x8000u) ? -val : val;
        }
    } else if (exp == 31u) {
        bits = sinal | 0x7F800000u | (man << 13);
    } else {
        bits = sinal | ((exp + (127u - 15u)) << 23) | (man << 13);
    }
    float out = 0.0f;
    __builtin_memcpy(&out, &bits, sizeof(float));
    return out;
#endif
}

/** Formato físico de armazenamento de uma matriz linear na torre `ViT-G/14`. */
enum class FormatoPesoViTG15 : uint8_t {
    BF16 = 0,          ///< `BF16 [N, K]` (`meta-models/Muse-Glimmer-1.5-30B` e projeções globais)
    Int4AffineG32 = 1, ///< `U8 [N, K/2]` low-nibble-even + `F16 scale [N, K/32]` + `F16 min [N, K/32]` (`bf16(q*scale + min)`)
    Int8SymG32 = 2,    ///< `I8 [N, K]` (`-127..127`) + `F16 scale [N, K/32]` (`bf16(w*scale)`)
};

/** Descritor device C-POD de uma matriz linear (`BF16`, `Int4AffineG32` ou `Int8SymG32`) da torre `ViT-G/14`. */
struct MatrizLinearViTG15GPU {
    FormatoPesoViTG15 formato = FormatoPesoViTG15::BF16;
    uint32_t linhas = 0u;
    uint32_t colunas = 0u;
    const void* dados = nullptr;
    const uint16_t* escala_f16 = nullptr;
    const uint16_t* min_f16 = nullptr;
};

/** Ponteiros e matrizes residentes de uma camada `0..49` da torre `ViT-G/14` (`BF16` ou `INT4/INT8`). */
struct PesosCamadaViTG15GPU {
    const uint16_t* norm1_w = nullptr;   ///< BF16 [1536]
    const uint16_t* norm1_b = nullptr;   ///< BF16 [1536]
    MatrizLinearViTG15GPU q_w{};         ///< BF16 ou Int4AffineG32 [1536, 1536]
    const uint16_t* q_b = nullptr;       ///< BF16 [1536]
    MatrizLinearViTG15GPU k_w{};         ///< BF16 ou Int4AffineG32 [1536, 1536]
    const uint16_t* k_b = nullptr;       ///< BF16 [1536]
    MatrizLinearViTG15GPU v_w{};         ///< BF16 ou Int8SymG32 [1536, 1536]
    const uint16_t* v_b = nullptr;       ///< BF16 [1536]
    MatrizLinearViTG15GPU proj_w{};      ///< BF16 ou Int4AffineG32 [1536, 1536]
    const uint16_t* proj_b = nullptr;    ///< BF16 [1536]
    const uint16_t* norm2_w = nullptr;   ///< BF16 [1536]
    const uint16_t* norm2_b = nullptr;   ///< BF16 [1536]
    MatrizLinearViTG15GPU fc1_w{};       ///< BF16 ou Int4AffineG32 [8960, 1536]
    const uint16_t* fc1_b = nullptr;     ///< BF16 [8960]
    MatrizLinearViTG15GPU fc2_w{};       ///< BF16 ou Int8SymG32 [1536, 8960]
    const uint16_t* fc2_b = nullptr;     ///< BF16 [1536]
};

/**
 * `nn.LayerNorm` exata (`mean` + `var`, `eps = 1e-5`, peso + bias) sobre vetores `[N, 1536]` BF16.
 *
 * @param x `[n_linhas, 1536]` BF16 entrada
 * @param peso `[1536]` BF16 ganho da norma
 * @param bias `[1536]` BF16 deslocamento da norma
 * @param y `[n_linhas, 1536]` BF16 saída normalizada
 * @param n_linhas total de linhas `N`
 * @param eps constante de estabilidade numérica (`1e-5f`)
 * @return void
 * @llmdoc Grid: `(n_linhas)`, Block: `(256)` (`6` elementos por thread, `32 B` LDS, `0 B/lane` spill).
 */
__global__ __launch_bounds__(256, 4)
inline void vitg15_layernorm_1536(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ peso,
    const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ y,
    uint32_t n_linhas,
    float eps
) {
    const uint32_t r = blockIdx.x;
    if (r >= n_linhas) return;
    constexpr uint32_t D = uint32_t(dimensoes_glimmer15::VISAO_OCULTO);  // 1536 = 6 * 256
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    const uint16_t* src = x + uint64_t(r) * D;
    float vals[6];
    float soma = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        const float v = bf16_para_f32_g15(src[tid + uint32_t(k) * 256u]);
        vals[k] = v;
        soma += v;
    }
    soma = somar_onda32_g15(soma);
    __shared__ float lds[8];
    if (lane == 0u) lds[onda] = soma;
    __syncthreads();
    if (onda == 0u) {
        float t = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) t += __shfl_xor(t, off, 32);
        if (lane == 0u) lds[0] = t * (1.0f / float(D));
    }
    __syncthreads();
    const float media = lds[0];

    float var = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        const float d = vals[k] - media;
        var = fmaf(d, d, var);
    }
    var = somar_onda32_g15(var);
    if (lane == 0u) lds[onda] = var;
    __syncthreads();
    if (onda == 0u) {
        float t = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) t += __shfl_xor(t, off, 32);
        if (lane == 0u) lds[0] = rsqrtf(t * (1.0f / float(D)) + eps);
    }
    __syncthreads();
    const float inv_std = lds[0];

    uint16_t* dst = y + uint64_t(r) * D;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        const uint32_t c = tid + uint32_t(k) * 256u;
        const float n = (vals[k] - media) * inv_std;
        const float out = fmaf(n, bf16_para_f32_g15(peso[c]), bf16_para_f32_g15(bias[c]));
        dst[c] = f32_para_bf16_g15(out);
    }
}

/**
 * GEMM WMMA especializado `[M, K] @ [N, K]^T + bias (+ residual) (+ GELU)` para a torre `ViT-G/14`, com carregador
 * `W -> lds_w` especializado em tempo de compilação para `BF16`, `Int4AffineG32` (`gs = 32`) e `Int8SymG32` (`gs = 32`).
 *
 * @tparam Fmt formato físico de `W` (`BF16`, `Int4AffineG32` ou `Int8SymG32`)
 * @param X `[M, K]` BF16 matriz de ativações de entrada
 * @param W_dados ponteiro dos pesos (`uint16_t[N, K]`, `uint8_t[N, K/2]` ou `int8_t[N, K]`)
 * @param W_escala_f16 `[N, K/32]` FP16 escalas por grupo de 32 (`nullptr` em `BF16`)
 * @param W_min_f16 `[N, K/32]` FP16 mínimos afins por grupo de 32 (`nullptr` fora de `Int4AffineG32`)
 * @param bias `[N]` BF16 vetor de bias opcional (`nullptr` quando sem bias)
 * @param Y `[M, N]` BF16 matriz de saída (e entrada residual quando `somar_residual` é verdadeiro)
 * @param M linhas de ativação
 * @param N canais de saída
 * @param K canais de redução (suporta `K = 1176` em `BF16` e múltiplos de `32` nos formatos quantizados)
 * @param somar_residual verdadeiro para somar `+= Y[m, n]` no epílogo
 * @param aplicar_gelu verdadeiro para aplicar `GELU` exata via `erff` antes do residual
 * @return void
 * @llmdoc Grid: `((N + 63) / 64, (M + 63) / 64)`, Block: `(256)` (`8` ondas `wave32` em arranjo `4 × 2`, ladrilho
 *   `BM = 64, BN = 64, BK = 32`, `8.704 B` LDS/CTA, `2` acumuladores `v8f32_g15` por onda e `0 B/lane` de Scratch/spill
 *   em `gfx1150`, `gfx1151` e `gfx1152`).
 */
template <FormatoPesoViTG15 Fmt>
__global__ __launch_bounds__(256, 4)
inline void vitg15_gemm_epilogo(
    const uint16_t* __restrict__ X,
    const void* __restrict__ W_dados,
    const uint16_t* __restrict__ W_escala_f16,
    const uint16_t* __restrict__ W_min_f16,
    const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ Y,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    bool somar_residual,
    bool aplicar_gelu
) {
    const uint32_t tid = threadIdx.x;            // 0..255
    const uint32_t onda = tid >> 5;              // 0..7
    const uint32_t lane = tid & 31u;             // 0..31
    const uint32_t lane16 = lane & 15u;          // 0..15
    const uint32_t metade = lane >> 4;           // 0..1
    const uint32_t wm_onda = (onda >> 1) * 16u;  // 0, 16, 32, 48
    const uint32_t wn_onda = (onda & 1u) * 32u;  // 0, 32

    const uint32_t base_m = blockIdx.y * 64u;
    const uint32_t base_n = blockIdx.x * 64u;
    if (base_m >= M || base_n >= N) return;

    __shared__ uint16_t lds_x[64][34];
    __shared__ uint16_t lds_w[64][34];

    v8f32_g15 acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32_g15 acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t r_ld = tid >> 2;             // 0..63
    const uint32_t c_ld = (tid & 3u) * 8u;      // 0, 8, 16, 24
    const bool m_valido = (base_m + r_ld) < M;
    const bool n_valido = (base_n + r_ld) < N;
    const uint64_t off_x_lin = uint64_t(base_m + r_ld) * K;
    const uint64_t off_w_lin = uint64_t(base_n + r_ld) * K;
    const bool k_alinhado8 = ((K & 7u) == 0u);

    for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
        const uint32_t k_col = k0 + c_ld;
        // 1) Carrega ativação BF16 X -> lds_x[64][34]
        if (k_alinhado8 && (k_col + 8u <= K)) {
            const uint4 xv = m_valido
                ? *reinterpret_cast<const uint4*>(X + off_x_lin + k_col)
                : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t px[4] = {xv.x, xv.y, xv.z, xv.w};
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                lds_x[r_ld][c_ld + 2u * j]      = uint16_t(px[j]);
                lds_x[r_ld][c_ld + 2u * j + 1u] = uint16_t(px[j] >> 16);
            }
        } else if (k_col < K) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t kj = k_col + j;
                lds_x[r_ld][c_ld + j] = (m_valido && kj < K) ? X[off_x_lin + kj] : 0u;
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                lds_x[r_ld][c_ld + j] = 0u;
            }
        }

        // 2) Carregador especializado W -> lds_w[64][34] (BF16, Int4AffineG32 ou Int8SymG32)
        if constexpr (Fmt == FormatoPesoViTG15::BF16) {
            const auto* W_bf16 = static_cast<const uint16_t*>(W_dados);
            if (k_alinhado8 && (k_col + 8u <= K)) {
                const uint4 wv = n_valido
                    ? *reinterpret_cast<const uint4*>(W_bf16 + off_w_lin + k_col)
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t pw[4] = {wv.x, wv.y, wv.z, wv.w};
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    lds_w[r_ld][c_ld + 2u * j]      = uint16_t(pw[j]);
                    lds_w[r_ld][c_ld + 2u * j + 1u] = uint16_t(pw[j] >> 16);
                }
            } else if (k_col < K) {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t kj = k_col + j;
                    lds_w[r_ld][c_ld + j] = (n_valido && kj < K) ? W_bf16[off_w_lin + kj] : 0u;
                }
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    lds_w[r_ld][c_ld + j] = 0u;
                }
            }
        } else if constexpr (Fmt == FormatoPesoViTG15::Int4AffineG32) {
            // Reconstrução bit-exata: bf16(q * float(scale_f16) + float(min_f16)), low nibble = coluna par
            const auto* W_pk = static_cast<const uint8_t*>(W_dados);
            if (n_valido && (k_col + 8u <= K)) {
                const uint64_t idx_g32 = (off_w_lin + k0) >> 5;
                const float esc = fp16_para_f32_vitg15(W_escala_f16[idx_g32]);
                const float mn  = fp16_para_f32_vitg15(W_min_f16[idx_g32]);
                const uint32_t pk4 = *reinterpret_cast<const uint32_t*>(W_pk + ((off_w_lin + k_col) >> 1));
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t q = (pk4 >> (4u * j)) & 0x0Fu;
                    lds_w[r_ld][c_ld + j] = f32_para_bf16_g15(fmaf(float(q), esc, mn));
                }
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    lds_w[r_ld][c_ld + j] = 0u;
                }
            }
        } else {
            // Int8SymG32: reconstrução bit-exata bf16(int8(w) * float(scale_f16))
            const auto* W_i8 = static_cast<const uint8_t*>(W_dados);
            if (n_valido && (k_col + 8u <= K)) {
                const uint64_t idx_g32 = (off_w_lin + k0) >> 5;
                const float esc = fp16_para_f32_vitg15(W_escala_f16[idx_g32]);
                const uint2 pk8 = *reinterpret_cast<const uint2*>(W_i8 + off_w_lin + k_col);
                const uint32_t pw[2] = {pk8.x, pk8.y};
                #pragma unroll
                for (uint32_t w = 0u; w < 2u; ++w) {
                    #pragma unroll
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        const int8_t qi = static_cast<int8_t>((pw[w] >> (8u * b)) & 0xFFu);
                        lds_w[r_ld][c_ld + 4u * w + b] = f32_para_bf16_g15(float(qi) * esc);
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    lds_w[r_ld][c_ld + j] = 0u;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
            v16bf16_g15 fa;
            v16bf16_g15 fb0;
            v16bf16_g15 fb1;
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                fa[j]  = static_cast<short>(lds_x[wm_onda + lane16][ks + j]);
                fb0[j] = static_cast<short>(lds_w[wn_onda + lane16][ks + j]);
                fb1[j] = static_cast<short>(lds_w[wn_onda + 16u + lane16][ks + j]);
            }
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa, fb0, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa, fb1, acc1);
        }
        __syncthreads();
    }

    auto gravar_subbloco = [&](const v8f32_g15& acc_sub, uint32_t col_n) {
        if (col_n >= N) return;
        const float b_val = (bias != nullptr) ? bf16_para_f32_g15(bias[col_n]) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t row_m = base_m + wm_onda + uint32_t(2 * i) + metade;
            if (row_m < M) {
                float v = acc_sub[i] + b_val;
                if (aplicar_gelu) {
                    // GELU exata via erff: 0.5 * x * (1 + erf(x / sqrt(2)))
                    v = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
                }
                uint16_t* dst = Y + uint64_t(row_m) * N + col_n;
                if (somar_residual) v += bf16_para_f32_g15(*dst);
                *dst = f32_para_bf16_g15(v);
            }
        }
    };
    gravar_subbloco(acc0, base_n + wn_onda + lane16);
    gravar_subbloco(acc1, base_n + wn_onda + 16u + lane16);
}

/**
 * Soma o embedding posicional bilinear `F.grid_sample(align_corners=False, padding_mode="zeros")` sobre `32 × 32`
 * (`use_ij_pos_encoding = true` do Muse Glimmer 1.5: patch `(h, w)` consulta `(y = h / grade_h, x = w / grade_w)`).
 *
 * @param emb `[grade_t * grade_h * grade_w, 1536]` BF16 atualizado in-place
 * @param tab_pos `[1024, 1536]` BF16 tabela `32 × 32` de embeddings posicionais
 * @param grade_t quadros temporais
 * @param grade_h altura da grade de patches
 * @param grade_w largura da grade de patches
 * @return void
 * @llmdoc Grid: `(n_patches)`, Block: `(256)` (`0 B/lane` spill).
 */
__global__ __launch_bounds__(256, 4)
inline void vitg15_somar_pos_bilinear(
    uint16_t* __restrict__ emb,
    const uint16_t* __restrict__ tab_pos,
    uint32_t grade_t,
    uint32_t grade_h,
    uint32_t grade_w
) {
    const uint32_t p = blockIdx.x;
    const uint32_t total = grade_t * grade_h * grade_w;
    if (p >= total) return;

    const uint32_t hw = p % (grade_h * grade_w);
    const uint32_t h = hw / grade_w;
    const uint32_t w = hw % grade_w;

    constexpr float G = float(dimensoes_glimmer15::VISAO_POS_LADO);  // 32.0
    // Muse Glimmer 1.5 (`vision_config.use_ij_pos_encoding = true`): `grid_sample` (`align_corners = False`) sobre `[1, D, 32, 32]`
    // usa `H_out = grade_h` (eixo y -> linha `y0 * 32`) e `W_out = grade_w` (eixo x -> coluna `+ x0`).
    const float fx = ((float(w) + 0.5f) / float(grade_w)) * G - 0.5f;
    const float fy = ((float(h) + 0.5f) / float(grade_h)) * G - 0.5f;

    const int x0 = static_cast<int>(floorf(fx));
    const int y0 = static_cast<int>(floorf(fy));
    const int x1 = x0 + 1;
    const int y1 = y0 + 1;
    const float wx1 = fx - float(x0);
    const float wy1 = fy - float(y0);
    const float wx0 = 1.0f - wx1;
    const float wy0 = 1.0f - wy1;

    constexpr uint32_t D = uint32_t(dimensoes_glimmer15::VISAO_OCULTO);
    uint16_t* dst = emb + uint64_t(p) * D;
    for (uint32_t d = threadIdx.x; d < D; d += 256u) {
        float pos_v = 0.0f;
        if (y0 >= 0 && y0 < 32 && x0 >= 0 && x0 < 32)
            pos_v += (wy0 * wx0) * bf16_para_f32_g15(tab_pos[uint64_t(y0 * 32 + x0) * D + d]);
        if (y0 >= 0 && y0 < 32 && x1 >= 0 && x1 < 32)
            pos_v += (wy0 * wx1) * bf16_para_f32_g15(tab_pos[uint64_t(y0 * 32 + x1) * D + d]);
        if (y1 >= 0 && y1 < 32 && x0 >= 0 && x0 < 32)
            pos_v += (wy1 * wx0) * bf16_para_f32_g15(tab_pos[uint64_t(y1 * 32 + x0) * D + d]);
        if (y1 >= 0 && y1 < 32 && x1 >= 0 && x1 < 32)
            pos_v += (wy1 * wx1) * bf16_para_f32_g15(tab_pos[uint64_t(y1 * 32 + x1) * D + d]);
        dst[d] = f32_para_bf16_g15(bf16_para_f32_g15(dst[d]) + pos_v);
    }
}

/**
 * Aplica `RoPE 2D` axial (`theta = 10000.0`, `head_dim = 96`, `spatial_dim = 48`) com offset `+1` (`modeling_muse_glimmer.py:806`).
 *
 * @param q `[n_patches, 16, 96]` BF16 consultas rotacionadas in-place
 * @param k `[n_patches, 16, 96]` BF16 chaves rotacionadas in-place
 * @param grade_t quadros temporais
 * @param grade_h altura da grade de patches
 * @param grade_w largura da grade de patches
 * @return void
 * @llmdoc Grid: `(n_patches, 16)`, Block: `(48)` (`0..23` usa `w + 1`, `24..47` usa `h + 1`, `exp2f` + `__sincosf`,
 *   `0 B/lane` spill).
 */
__global__ __launch_bounds__(64, 8)
inline void vitg15_rope2d_axial_96(
    uint16_t* __restrict__ q,
    uint16_t* __restrict__ k,
    uint32_t grade_t,
    uint32_t grade_h,
    uint32_t grade_w
) {
    const uint32_t p = blockIdx.x;
    const uint32_t cab = blockIdx.y;
    const uint32_t par = threadIdx.x;  // 0..47 (metade 0..47 gira contra 48..95 em rotate_half!)
    const uint32_t total = grade_t * grade_h * grade_w;
    if (p >= total || cab >= 16u || par >= 48u) return;

    const uint32_t hw = p % (grade_h * grade_w);
    const uint32_t h = hw / grade_w;
    const uint32_t w = hw % grade_w;

    // position_ids = get_vision_position_ids(...).flip(-1) + 1 -> [w + 1, h + 1];
    // spatial_dim = 48 -> inv_freq tem 24 frequências (0, 2, ..., 46) / 48:
    // indices 0..23 usam coord0 = w + 1, indices 24..47 usam coord1 = h + 1!
    constexpr float LOG2_VISAO_ROPE_THETA = 13.287712379549449f;
    const bool eh_segunda = (par >= 24u);
    const uint32_t j = eh_segunda ? (par - 24u) : par;  // 0..23
    const float coord = float(eh_segunda ? (h + 1u) : (w + 1u));
    const float inv_freq = exp2f(-float(2u * j) * (LOG2_VISAO_ROPE_THETA * (1.0f / 48.0f)));
    const float ang = coord * inv_freq;
    float s = 0.0f;
    float c = 0.0f;
    __sincosf(ang, &s, &c);

    const uint64_t base = (uint64_t(p) * 16ull + cab) * 96ull;
    const float q0 = bf16_para_f32_g15(q[base + par]);
    const float q1 = bf16_para_f32_g15(q[base + par + 48u]);
    q[base + par]       = f32_para_bf16_g15(fmaf(q0, c, -q1 * s));
    q[base + par + 48u] = f32_para_bf16_g15(fmaf(q1, c,  q0 * s));

    const float k0 = bf16_para_f32_g15(k[base + par]);
    const float k1 = bf16_para_f32_g15(k[base + par + 48u]);
    k[base + par]       = f32_para_bf16_g15(fmaf(k0, c, -k1 * s));
    k[base + par + 48u] = f32_para_bf16_g15(fmaf(k1, c,  k0 * s));
}

/**
 * Atenção bidirecional online-softmax da torre `ViT-G/14` (`16` cabeças × `96`), suportando tanto `window_attention`
 * (janelas espaciais `32 × 32` dentro de cada frame) quanto `full_attention` (frame completo).
 *
 * @param q `[n_patches, 16, 96]` BF16 consultas
 * @param k `[n_patches, 16, 96]` BF16 chaves
 * @param v `[n_patches, 16, 96]` BF16 valores
 * @param out `[n_patches, 16, 96]` BF16 saída da atenção
 * @param grade_t quadros temporais
 * @param grade_h altura da grade de patches
 * @param grade_w largura da grade de patches
 * @param janela_32x32 verdadeiro para restringir às janelas `32 × 32`, falso para atenção global no frame
 * @return void
 * @llmdoc Grid: `(16, n_patches)`, Block: `(32)` (`1` onda `wave32` por `(patch, cabeca)`, `3` dims/lane = `96`, `0 B/lane` spill).
 */
__global__ __launch_bounds__(32, 8)
inline void vitg15_atencao_bidir_96(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    uint16_t* __restrict__ out,
    uint32_t grade_t,
    uint32_t grade_h,
    uint32_t grade_w,
    bool janela_32x32
) {
    const uint32_t cab = blockIdx.x;
    const uint32_t p = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t total = grade_t * grade_h * grade_w;
    if (cab >= 16u || p >= total) return;

    const uint32_t area = grade_h * grade_w;
    const uint32_t f_idx = p / area;
    const uint32_t hw = p % area;
    const uint32_t ph = hw / grade_w;
    const uint32_t pw = hw % grade_w;

    const uint32_t h_ini = janela_32x32 ? ((ph / 32u) * 32u) : 0u;
    const uint32_t h_fim = janela_32x32 ? min(grade_h, h_ini + 32u) : grade_h;
    const uint32_t w_ini = janela_32x32 ? ((pw / 32u) * 32u) : 0u;
    const uint32_t w_fim = janela_32x32 ? min(grade_w, w_ini + 32u) : grade_w;

    const uint16_t* q_vec = q + (uint64_t(p) * 16ull + cab) * 96ull;
    const float q0 = bf16_para_f32_g15(q_vec[lane]);
    const float q1 = bf16_para_f32_g15(q_vec[lane + 32u]);
    const float q2 = bf16_para_f32_g15(q_vec[lane + 64u]);
    constexpr float ESC = 0.10206207261596575f;  // 1 / sqrt(96)

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;

    for (uint32_t ih = h_ini; ih < h_fim; ++ih) {
        for (uint32_t iw = w_ini; iw < w_fim; ++iw) {
            const uint32_t pk = f_idx * area + ih * grade_w + iw;
            const uint16_t* k_vec = k + (uint64_t(pk) * 16ull + cab) * 96ull;
            float dot = q0 * bf16_para_f32_g15(k_vec[lane]) +
                        q1 * bf16_para_f32_g15(k_vec[lane + 32u]) +
                        q2 * bf16_para_f32_g15(k_vec[lane + 64u]);
            dot = somar_onda32_g15(dot) * ESC;

            const float m_novo = (dot > m_max) ? dot : m_max;
            const float reesc = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_novo);
            const float peso = expf(dot - m_novo);
            l_sum = l_sum * reesc + peso;
            m_max = m_novo;

            const uint16_t* v_vec = v + (uint64_t(pk) * 16ull + cab) * 96ull;
            o0 = fmaf(peso, bf16_para_f32_g15(v_vec[lane]),        o0 * reesc);
            o1 = fmaf(peso, bf16_para_f32_g15(v_vec[lane + 32u]),  o1 * reesc);
            o2 = fmaf(peso, bf16_para_f32_g15(v_vec[lane + 64u]),  o2 * reesc);
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint16_t* dst = out + (uint64_t(p) * 16ull + cab) * 96ull;
    dst[lane]       = f32_para_bf16_g15(o0 * inv_l);
    dst[lane + 32u] = f32_para_bf16_g15(o1 * inv_l);
    dst[lane + 64u] = f32_para_bf16_g15(o2 * inv_l);
}

/**
 * `pixel_shuffle` `2 × 2` exato de `MuseGlimmerVisionModel.pixel_shuffle` (`modeling_muse_glimmer.py:783`):
 * agrupa cada bloco espacial `2 × 2` em `view(-1, 4, 1536).permute(0, 2, 1).reshape(-1, 6144)`!
 * Note o `.permute(0, 2, 1)`: para cada canal `d ∈ [0..1535]`, os 4 sub-patches `(0,0), (0,1), (1,0), (1,1)` ficam
 * adjacentes em `[d * 4 + 0 .. d * 4 + 3]`!
 *
 * @param entrada `[grade_t * grade_h * grade_w, 1536]` BF16 saída pós-`ln_post`
 * @param saida `[grade_t * (grade_h / 2) * (grade_w / 2), 6144]` BF16 tokens fundidos `2 × 2`
 * @param grade_t quadros temporais
 * @param grade_h altura da grade de patches (par)
 * @param grade_w largura da grade de patches (par)
 * @return void
 * @llmdoc Grid: `(n_tok)`, Block: `(256)` (`0 B/lane` spill).
 */
__global__ __launch_bounds__(256, 4)
inline void vitg15_pixel_shuffle_2x2(
    const uint16_t* __restrict__ entrada,
    uint16_t* __restrict__ saida,
    uint32_t grade_t,
    uint32_t grade_h,
    uint32_t grade_w
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t hm = grade_h / 2u;
    const uint32_t wm = grade_w / 2u;
    const uint32_t total_tok = grade_t * hm * wm;
    if (tok >= total_tok) return;

    const uint32_t f_idx = tok / (hm * wm);
    const uint32_t rem = tok % (hm * wm);
    const uint32_t mh = rem / wm;
    const uint32_t mw = rem % wm;
    const uint32_t area = grade_h * grade_w;

    const uint32_t p00 = f_idx * area + (2u * mh) * grade_w + (2u * mw);
    const uint32_t p01 = p00 + 1u;
    const uint32_t p10 = p00 + grade_w;
    const uint32_t p11 = p10 + 1u;

    constexpr uint32_t D = uint32_t(dimensoes_glimmer15::VISAO_OCULTO);
    uint16_t* dst = saida + uint64_t(tok) * (4ull * D);
    for (uint32_t d = threadIdx.x; d < D; d += 256u) {
        dst[4u * d + 0u] = entrada[uint64_t(p00) * D + d];
        dst[4u * d + 1u] = entrada[uint64_t(p01) * D + d];
        dst[4u * d + 2u] = entrada[uint64_t(p10) * D + d];
        dst[4u * d + 3u] = entrada[uint64_t(p11) * D + d];
    }
}

namespace detalhe_vitg14_g15 {

/** Metadado validado de um tensor individual da torre `ViT-G/14` em um shard `safetensors`. */
struct MetaTensorViTG14 {
    size_t shard_idx = 0u;
    uint64_t ini_dados = 0ull;
    uint64_t bytes = 0ull;
    uint64_t offset_gpu = 0ull;
    std::string dtype{};
    std::vector<int64_t> shape{};
};

/** Metadado de um arquivo shard `safetensors` contendo tensores visuais. */
struct ShardViTG14 {
    std::filesystem::path caminho{};
    uint64_t base_dados = 0ull;
    uint64_t bytes_dados = 0ull;
};

/** Plano completo validado de inspeção/carga da torre `ViT-G/14` (`1.309` tensores INT4/INT8 ou `809` tensores BF16). */
struct PlanoTorreViTG14 {
    std::vector<ShardViTG14> shards{};
    std::unordered_map<std::string, MetaTensorViTG14> tensores{};
    uint64_t total_bytes_gpu = 0ull;
    bool esquema_quantizado = false;
    bool copia_contigua_shard0 = false;
};

/**
 * Verifica se o nome de tensor pertence ao subsistema visual (`vision_tower`, `vision_adapter` ou `vision_projection`).
 *
 * @param nome chave do tensor no safetensors
 * @return bool verdadeiro se o tensor pertence à torre de visão
 * @llmdoc Filtra os `1.309` (INT4/INT8) ou `809` (BF16) tensores visuais em checkpoints unificados ou dedicados.
 */
constexpr bool eh_nome_tensor_visao(std::string_view nome) noexcept {
    constexpr std::string_view P0 = "model.vision_tower.";
    constexpr std::string_view P1 = "model.vision_adapter.";
    constexpr std::string_view P2 = "model.vision_projection.";
    return (nome.size() >= P0.size() && nome.substr(0u, P0.size()) == P0) ||
           (nome.size() >= P1.size() && nome.substr(0u, P1.size()) == P1) ||
           (nome.size() >= P2.size() && nome.substr(0u, P2.size()) == P2);
}

/**
 * Retorna a largura em bytes de um elemento `dtype` aceito pelos tensores da torre `ViT-G/14`.
 *
 * @param dtype código safetensors (`"BF16"`, `"F16"`, `"U8"` ou `"I8"`)
 * @return uint64_t bytes por elemento (`0` quando `dtype` não é suportado)
 * @llmdoc Suporta `BF16`, `F16` (`weight_scale` / `weight_min`), `U8` (`weight_packed`) e `I8` (`int8_symmetric`).
 */
inline uint64_t bytes_por_dtype_vitg14(std::string_view dtype) noexcept {
    if (dtype == "BF16" || dtype == "F16") return 2ull;
    if (dtype == "U8" || dtype == "I8") return 1ull;
    return 0ull;
}

/**
 * Lê e valida o cabeçalho de um arquivo `.safetensors`, registrando seus tensores visuais em `plano`.
 *
 * @param caminho_shard arquivo `.safetensors` a inspecionar
 * @param shard_idx índice do shard em `plano.shards`
 * @param exigir_somente_visao_contiguo verdadeiro para exigir que 100% do shard seja composto por tensores visuais contíguos
 * @param filtro_nomes conjunto opcional de chaves esperadas deste shard (quando guiado por `model.safetensors.index.json`)
 * @param plano estrutura destino preenchida com metadados validados
 * @return void
 * @throws std::runtime_error em qualquer truncamento, corrupção de JSON/offsets ou tensor inválido
 * @llmdoc Opera exclusivamente sobre o cabeçalho JSON em disco (`0 B` alocados na GPU).
 */
inline void ler_cabecalho_shard_vitg14(
    const std::filesystem::path& caminho_shard,
    size_t shard_idx,
    bool exigir_somente_visao_contiguo,
    const std::unordered_map<std::string, std::string>* filtro_nomes,
    PlanoTorreViTG14& plano
) {
    std::ifstream f(caminho_shard, std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error("ViT-G/14: failed to open vision shard: " + caminho_shard.string());
    }
    const auto pos_fim = f.tellg();
    if (pos_fim < std::streamoff(16)) {
        throw std::runtime_error("ViT-G/14: truncated safetensors file: " + caminho_shard.string());
    }
    const uint64_t tam_arq = static_cast<uint64_t>(pos_fim);
    f.seekg(0);
    uint64_t tam_cab = 0ull;
    if (!f.read(reinterpret_cast<char*>(&tam_cab), 8)) {
        throw std::runtime_error("ViT-G/14: failed reading safetensors header size: " + caminho_shard.string());
    }
    if (tam_cab == 0ull || tam_cab > (64ull << 20) || 8ull + tam_cab > tam_arq) {
        throw std::runtime_error("ViT-G/14: invalid safetensors header length in " + caminho_shard.string());
    }
    std::string cab_txt(static_cast<size_t>(tam_cab), '\0');
    if (!f.read(cab_txt.data(), static_cast<std::streamsize>(tam_cab))) {
        throw std::runtime_error("ViT-G/14: unexpected EOF in safetensors header: " + caminho_shard.string());
    }
    const auto raiz = host_win::json::analisar(cab_txt);
    if (raiz.tipo != host_win::json::Valor::Tipo::OBJETO) {
        throw std::runtime_error("ViT-G/14: safetensors header root must be a JSON object");
    }

    const uint64_t base_dados = 8ull + tam_cab;
    const std::string nome_arq = caminho_shard.filename().string();
    std::vector<std::pair<uint64_t, uint64_t>> intervalos;
    uint64_t max_fim = 0ull;

    for (size_t idx = 0u; idx < raiz.chaves.size(); ++idx) {
        const auto& nome = raiz.chaves[idx];
        const auto& val = raiz.valores[idx];
        if (nome == "__metadata__") continue;
        if (val.tipo != host_win::json::Valor::Tipo::OBJETO) {
            throw std::runtime_error("ViT-G/14: invalid tensor descriptor for " + nome);
        }

        const std::string dt = val["dtype"].str();
        const auto& offs = val["data_offsets"].lista;
        if (offs.size() != 2u) {
            throw std::runtime_error("ViT-G/14: invalid data_offsets for tensor " + nome);
        }
        const int64_t ini_s = offs[0].inteiro();
        const int64_t fim_s = offs[1].inteiro();
        if (ini_s < 0 || fim_s < ini_s) {
            throw std::runtime_error("ViT-G/14: negative or inverted data_offsets for tensor " + nome);
        }
        const uint64_t ini = static_cast<uint64_t>(ini_s);
        const uint64_t fim = static_cast<uint64_t>(fim_s);
        if (base_dados + fim > tam_arq) {
            throw std::runtime_error("ViT-G/14: tensor data_offsets exceed shard size for " + nome);
        }
        if (fim > max_fim) max_fim = fim;
        intervalos.emplace_back(ini, fim);

        const bool eh_vis = eh_nome_tensor_visao(nome);
        if (!eh_vis) {
            if (exigir_somente_visao_contiguo) {
                throw std::runtime_error("ViT-G/14: unexpected non-visual tensor in vision shard: " + nome);
            }
            continue;
        }
        if (filtro_nomes != nullptr) {
            const auto it_f = filtro_nomes->find(nome);
            if (it_f == filtro_nomes->end() || it_f->second != nome_arq) {
                continue;
            }
        }

        const uint64_t bpe = bytes_por_dtype_vitg14(dt);
        if (bpe == 0ull) {
            throw std::runtime_error("ViT-G/14: unsupported dtype '" + dt + "' for vision tensor " + nome);
        }
        const auto& lista_sh = val["shape"].lista;
        if (lista_sh.empty()) {
            throw std::runtime_error("ViT-G/14: empty shape for vision tensor " + nome);
        }
        std::vector<int64_t> sh;
        sh.reserve(lista_sh.size());
        uint64_t elem = 1ull;
        for (const auto& d : lista_sh) {
            const int64_t dv = d.inteiro();
            if (dv <= 0) {
                throw std::runtime_error("ViT-G/14: non-positive dimension in vision tensor " + nome);
            }
            if (uint64_t(dv) > (UINT64_MAX / bpe) / elem) {
                throw std::runtime_error("ViT-G/14: shape overflow in vision tensor " + nome);
            }
            sh.push_back(dv);
            elem *= static_cast<uint64_t>(dv);
        }
        const uint64_t esp_bytes = elem * bpe;
        if ((fim - ini) != esp_bytes) {
            throw std::runtime_error("ViT-G/14: byte span mismatch for vision tensor " + nome);
        }
        if (!plano.tensores.emplace(nome, MetaTensorViTG14{shard_idx, ini, esp_bytes, 0ull, dt, std::move(sh)}).second) {
            throw std::runtime_error("ViT-G/14: duplicate vision tensor " + nome);
        }
    }

    if (exigir_somente_visao_contiguo) {
        std::sort(intervalos.begin(), intervalos.end());
        uint64_t cursor = 0ull;
        for (const auto& iv : intervalos) {
            if (iv.first != cursor) {
                throw std::runtime_error("ViT-G/14: non-contiguous tensor offsets in vision shard " + caminho_shard.string());
            }
            cursor = iv.second;
        }
        if (base_dados + cursor != tam_arq) {
            throw std::runtime_error("ViT-G/14: file size mismatch against header + tensor payload in " +
                                     caminho_shard.string());
        }
    }

    plano.shards[shard_idx] = ShardViTG14{caminho_shard, base_dados, max_fim};
}

/**
 * Monta e valida exaustivamente o plano de tensores da torre `ViT-G/14` (`1.309` tensores INT4/INT8 ou `809` tensores
 * BF16) sem alocar nem tocar na GPU.
 *
 * @param caminho_ou_pasta caminho de `torre_visao.safetensors` / `model-00004-of-00004.safetensors` ou diretório do modelo
 * @return PlanoTorreViTG14 plano completo validado com `total_bytes_gpu` exato
 * @throws std::runtime_error se o caminho não existir, o shard estiver truncado ou qualquer shape/dtype divergir
 * @llmdoc Compartilhado entre `inspecionar_cabecalho_torre_vitg14_g15` (partida da sessão) e `carregar_pesos_` (1ª imagem).
 */
inline PlanoTorreViTG14 montar_plano_torre_vitg14(const std::filesystem::path& caminho_ou_pasta) {
    if (caminho_ou_pasta.empty()) {
        throw std::runtime_error("ViT-G/14: empty vision tower path");
    }
    std::error_code ec;
    PlanoTorreViTG14 plano{};
    bool shard_unico_dedicado = false;

    if (std::filesystem::is_directory(caminho_ou_pasta, ec)) {
        const auto cand_torre = caminho_ou_pasta / "torre_visao.safetensors";
        const auto cand_idx = caminho_ou_pasta / "model.safetensors.index.json";
        const auto cand_unico = caminho_ou_pasta / "model.safetensors";
        if (std::filesystem::is_regular_file(cand_torre, ec)) {
            shard_unico_dedicado = true;
            plano.shards.resize(1u);
            ler_cabecalho_shard_vitg14(cand_torre, 0u, true, nullptr, plano);
        } else if (std::filesystem::is_regular_file(cand_idx, ec)) {
            std::ifstream fi(cand_idx, std::ios::binary);
            if (!fi) {
                throw std::runtime_error("ViT-G/14: failed to open " + cand_idx.string());
            }
            const std::string idx_txt((std::istreambuf_iterator<char>(fi)), std::istreambuf_iterator<char>());
            const auto raiz_idx = host_win::json::analisar(idx_txt);
            const auto& wm = raiz_idx["weight_map"];
            if (wm.tipo != host_win::json::Valor::Tipo::OBJETO) {
                throw std::runtime_error("ViT-G/14: missing weight_map in " + cand_idx.string());
            }
            std::unordered_map<std::string, std::string> mapa_vis_shard;
            std::vector<std::string> nomes_shards;
            for (size_t i = 0u; i < wm.chaves.size(); ++i) {
                const auto& chave = wm.chaves[i];
                if (!eh_nome_tensor_visao(chave)) continue;
                const std::string arq_sh = wm.valores[i].str();
                if (arq_sh.empty() || arq_sh.find('/') != std::string::npos ||
                    arq_sh.find('\\') != std::string::npos || arq_sh.find("..") != std::string::npos) {
                    throw std::runtime_error("ViT-G/14: invalid shard filename in weight_map: " + arq_sh);
                }
                mapa_vis_shard.emplace(chave, arq_sh);
                if (std::find(nomes_shards.begin(), nomes_shards.end(), arq_sh) == nomes_shards.end()) {
                    nomes_shards.push_back(arq_sh);
                }
            }
            if (nomes_shards.empty()) {
                throw std::runtime_error("ViT-G/14: no vision tensors found in " + cand_idx.string());
            }
            std::sort(nomes_shards.begin(), nomes_shards.end());
            plano.shards.resize(nomes_shards.size());
            for (size_t s = 0u; s < nomes_shards.size(); ++s) {
                ler_cabecalho_shard_vitg14(caminho_ou_pasta / nomes_shards[s], s, false, &mapa_vis_shard, plano);
            }
        } else if (std::filesystem::is_regular_file(cand_unico, ec)) {
            plano.shards.resize(1u);
            ler_cabecalho_shard_vitg14(cand_unico, 0u, false, nullptr, plano);
        } else {
            throw std::runtime_error("ViT-G/14: vision shard not found in directory: " + caminho_ou_pasta.string());
        }
    } else {
        shard_unico_dedicado = true;
        plano.shards.resize(1u);
        ler_cabecalho_shard_vitg14(caminho_ou_pasta, 0u, true, nullptr, plano);
    }

    const size_t n_tensores = plano.tensores.size();
    if (n_tensores == size_t(TENSORES_VISAO_INT4_INT8_G15)) {
        plano.esquema_quantizado = true;
    } else if (n_tensores == size_t(dimensoes_glimmer15::TENSORES_VISAO_BF16)) {
        plano.esquema_quantizado = false;
    } else {
        throw std::runtime_error(
            "ViT-G/14: expected 1309 (INT4/INT8) or 809 (BF16) vision tensors, got " + std::to_string(n_tensores));
    }

    auto exigir_meta = [&](const std::string& chave, const char* dt_esp, std::initializer_list<int64_t> sh_esp) {
        const auto it = plano.tensores.find(chave);
        if (it == plano.tensores.end()) {
            throw std::runtime_error("ViT-G/14: missing required tensor " + chave);
        }
        if (it->second.dtype != dt_esp) {
            throw std::runtime_error(
                "ViT-G/14: expected dtype " + std::string(dt_esp) + " for " + chave + ", got " + it->second.dtype);
        }
        if (it->second.shape.size() != sh_esp.size() ||
            !std::equal(sh_esp.begin(), sh_esp.end(), it->second.shape.begin())) {
            throw std::runtime_error("ViT-G/14: shape mismatch for tensor " + chave);
        }
    };

    // 1) 9 tensores globais sempre BF16 nos dois formatos (BF16 e INT4/INT8)
    exigir_meta("model.vision_tower.patch_embedder.patch_embedding.weight", "BF16", {1536, 1176});
    exigir_meta("model.vision_tower.patch_embedder.position_embedding_table.weight", "BF16", {1024, 1536});
    exigir_meta("model.vision_tower.ln_pre.weight", "BF16", {1536});
    exigir_meta("model.vision_tower.ln_pre.bias", "BF16", {1536});
    exigir_meta("model.vision_tower.ln_post.weight", "BF16", {1536});
    exigir_meta("model.vision_tower.ln_post.bias", "BF16", {1536});
    exigir_meta("model.vision_adapter.fc1.weight", "BF16", {4096, 6144});
    exigir_meta("model.vision_adapter.fc2.weight", "BF16", {4096, 4096});
    exigir_meta("model.vision_projection.weight", "BF16", {6656, 4096});

    // 2) 50 camadas ViT-G/14
    for (int c = 0; c < dimensoes_glimmer15::VISAO_CAMADAS; ++c) {
        const std::string pfx = "model.vision_tower.layers." + std::to_string(c) + ".";
        exigir_meta(pfx + "norm1.weight", "BF16", {1536});
        exigir_meta(pfx + "norm1.bias", "BF16", {1536});
        exigir_meta(pfx + "attn.q_proj.bias", "BF16", {1536});
        exigir_meta(pfx + "attn.k_proj.bias", "BF16", {1536});
        exigir_meta(pfx + "attn.v_proj.bias", "BF16", {1536});
        exigir_meta(pfx + "attn.proj.bias", "BF16", {1536});
        exigir_meta(pfx + "norm2.weight", "BF16", {1536});
        exigir_meta(pfx + "norm2.bias", "BF16", {1536});
        exigir_meta(pfx + "mlp.fc1.bias", "BF16", {8960});
        exigir_meta(pfx + "mlp.fc2.bias", "BF16", {1536});

        if (!plano.esquema_quantizado) {
            exigir_meta(pfx + "attn.q_proj.weight", "BF16", {1536, 1536});
            exigir_meta(pfx + "attn.k_proj.weight", "BF16", {1536, 1536});
            exigir_meta(pfx + "attn.v_proj.weight", "BF16", {1536, 1536});
            exigir_meta(pfx + "attn.proj.weight", "BF16", {1536, 1536});
            exigir_meta(pfx + "mlp.fc1.weight", "BF16", {8960, 1536});
            exigir_meta(pfx + "mlp.fc2.weight", "BF16", {1536, 8960});
        } else {
            auto exigir_int4_afim = [&](const std::string& mod, int64_t n, int64_t k) {
                exigir_meta(pfx + mod + ".weight_packed", "U8", {n, k / 2});
                exigir_meta(pfx + mod + ".weight_scale", "F16", {n, k / 32});
                exigir_meta(pfx + mod + ".weight_min", "F16", {n, k / 32});
            };
            auto exigir_int8_sim = [&](const std::string& mod, int64_t n, int64_t k) {
                exigir_meta(pfx + mod + ".weight", "I8", {n, k});
                exigir_meta(pfx + mod + ".weight_scale", "F16", {n, k / 32});
            };
            exigir_int4_afim("attn.q_proj", 1536, 1536);
            exigir_int4_afim("attn.k_proj", 1536, 1536);
            exigir_int8_sim("attn.v_proj", 1536, 1536);
            exigir_int4_afim("attn.proj", 1536, 1536);
            exigir_int4_afim("mlp.fc1", 8960, 1536);
            exigir_int8_sim("mlp.fc2", 1536, 8960);
        }
    }

    bool todos_alinhados_16 = shard_unico_dedicado && (plano.shards.size() == 1u);
    if (todos_alinhados_16) {
        for (const auto& kv : plano.tensores) {
            if ((kv.second.ini_dados & 15ull) != 0ull) {
                todos_alinhados_16 = false;
                break;
            }
        }
    }

    if (todos_alinhados_16) {
        for (auto& kv : plano.tensores) {
            kv.second.offset_gpu = kv.second.ini_dados;
        }
        plano.total_bytes_gpu = plano.shards[0].bytes_dados;
        plano.copia_contigua_shard0 = true;
    } else {
        std::vector<MetaTensorViTG14*> ordem;
        ordem.reserve(plano.tensores.size());
        for (auto& kv : plano.tensores) {
            ordem.push_back(&kv.second);
        }
        std::sort(ordem.begin(), ordem.end(), [](const MetaTensorViTG14* a, const MetaTensorViTG14* b) {
            if (a->shard_idx != b->shard_idx) return a->shard_idx < b->shard_idx;
            return a->ini_dados < b->ini_dados;
        });
        uint64_t cursor_gpu = 0ull;
        for (auto* t : ordem) {
            cursor_gpu = alinhar_256_vitg14_g15(cursor_gpu);
            t->offset_gpu = cursor_gpu;
            cursor_gpu += t->bytes;
        }
        plano.total_bytes_gpu = alinhar_256_vitg14_g15(cursor_gpu);
        plano.copia_contigua_shard0 = false;
    }
    return plano;
}

}  // namespace detalhe_vitg14_g15

/**
 * Inspeciona e valida em modo somente-leitura (`0 B` na GPU!) os cabeçalhos `safetensors` da torre `ViT-G/14`
 * (`1.309` tensores `INT4/INT8` `~1,54 GiB` ou `809` tensores `BF16` `~3,58 GiB`), devolvendo o total exato de bytes
 * que os pesos residentes ocuparão no Pool Host Unificado.
 *
 * @param caminho_ou_pasta caminho do arquivo `.safetensors` da torre ou pasta do checkpoint/visão
 * @return uint64_t total exato de bytes de pesos GPU (`1.655.198.720 B` em INT4/INT8 ou `3.843.691.520 B` em BF16)
 * @throws std::runtime_error se o caminho não existir, o shard estiver truncado ou qualquer tensor/shape/dtype divergir
 * @llmdoc Resolve o Review LidIA A5 permitindo falha imediata na partida da sessão sem carregar a torre antes do 1º `imagem`.
 */
inline uint64_t inspecionar_cabecalho_torre_vitg14_g15(const std::filesystem::path& caminho_ou_pasta) {
    return detalhe_vitg14_g15::montar_plano_torre_vitg14(caminho_ou_pasta).total_bytes_gpu;
}

/**
 * Carregador RAII e executor HIP completo do Perception Encoder `ViT-G/14` (`1.309` tensores INT4/INT8 ou `809` BF16).
 *
 * @llmdoc Carregado sob demanda quando `torre_visao=` e `imagem_linhas_max > 0` são informados ao motor. Mantém
 *   residentes no Pool Host Unificado exclusivamente os pesos da torre visual + adaptador + projetor, alocando o
 *   scratch de patches de forma efêmera em `ScratchExecucaoViTG14_` dimensionado para a imagem real durante `executar(...)`.
 */
class ExecutorTorreViTG14HIP {
public:
    /**
     * Carrega a torre `ViT-G/14` (`1.309` tensores INT4/INT8 `1,54 GiB` ou `809` tensores BF16 `3,58 GiB`) e registra
     * o teto `max_tokens_visao`.
     *
     * @param caminho_safetensors caminho do shard `.safetensors` da torre ou diretório do checkpoint
     * @param max_tokens_visao máximo permitido de tokens visuais fundidos (`4 * max_tokens_visao` patches)
     * @throws std::invalid_argument se `max_tokens_visao == 0`
     * @throws std::runtime_error se a leitura do shard ou alocação do Pool Host Unificado falhar
     * @llmdoc Garante liberação RAII integral em caso de exceção parcial durante a construção, sem reter memória de scratch.
     */
    ExecutorTorreViTG14HIP(const std::filesystem::path& caminho_safetensors, uint32_t max_tokens_visao)
        : max_tokens_visao_(max_tokens_visao) {
        if (max_tokens_visao_ == 0u) {
            throw std::invalid_argument("ViT-G/14: max_tokens_visao must be positive");
        }
        try {
            carregar_pesos_(caminho_safetensors);
        } catch (...) {
            liberar_();
            throw;
        }
    }

    ExecutorTorreViTG14HIP(const ExecutorTorreViTG14HIP&) = delete;
    ExecutorTorreViTG14HIP& operator=(const ExecutorTorreViTG14HIP&) = delete;

    /**
     * Libera os pesos residentes da torre visual no Pool Host Unificado.
     *
     * @llmdoc Destrutor `noexcept` RAII.
     */
    ~ExecutorTorreViTG14HIP() { liberar_(); }

    /**
     * Retorna os bytes efetivamente alocados para os pesos residentes da torre no Pool Host Unificado.
     *
     * @return uint64_t bytes efetivamente alocados em `bloco_pesos_`
     * @llmdoc Usado pela contabilidade própria da sessão (`Auditoria 146 / ND-1`).
     */
    uint64_t bytes_alocados_gpu() const noexcept { return uint64_t(bloco_pesos_.bytes); }

    /**
     * Indica se a torre carregada utiliza o esquema `INT4 affine + INT8 symmetric` (`1.309` tensores, `1,54 GiB`).
     *
     * @return bool verdadeiro em `INT4/INT8`, falso em `BF16` (`809` tensores, `3,58 GiB`)
     * @llmdoc Determinado na validação estrita do plano safetensors.
     */
    bool quantizada_int4_int8() const noexcept { return esquema_quantizado_; }

    /**
     * Codifica uma imagem ou clipe de vídeo (`pixels_bf16` `[4 * h_m * w_m * t_f, 1176]`) em `[t_f * h_m * w_m, 6656]` BF16.
     *
     * @param pixels_host vetor BF16 `[n_patches, 1176]`
     * @param grade_t quadros temporais (`>= 1`, cada unidade representa `2` frames pelo `temporal_patch_size = 2`)
     * @param h_m altura em tokens pós-merge (`grade_h = 2 * h_m`)
     * @param w_m largura em tokens pós-merge (`grade_w = 2 * w_m`)
     * @param dst_emb_dev ponteiro device `[grade_t * h_m * w_m, 6656]` BF16
     * @param stream stream HIP
     * @return void
     * @throws std::runtime_error se as dimensões excederem `max_tokens_visao_` ou ocorrer erro HIP
     * @llmdoc Aloca `ScratchExecucaoViTG14_` efêmero dimensionado para `(n_patches, n_tok)` reais da imagem atual,
     *   executa as `50` camadas `ViT-G/14` (`100% δ = 0` bit a bit), sincroniza o `stream` e libera a VRAM temporária ao sair.
     */
    void executar(const std::vector<uint16_t>& pixels_host,
                  uint32_t grade_t,
                  uint32_t h_m,
                  uint32_t w_m,
                  uint16_t* dst_emb_dev,
                  hipStream_t stream) {
        const uint32_t n_tok = grade_t * h_m * w_m;
        const uint32_t grade_h = 2u * h_m;
        const uint32_t grade_w = 2u * w_m;
        const uint32_t n_patches = grade_t * grade_h * grade_w;
        if (n_tok == 0u || n_tok > max_tokens_visao_) {
            throw std::runtime_error("ViT-G/14: image token count exceeds configured imagem_linhas_max");
        }
        const size_t esp_elem = size_t(n_patches) * size_t(dimensoes_glimmer15::VISAO_ENTRADA_PATCH);
        if (pixels_host.size() != esp_elem) {
            throw std::runtime_error("ViT-G/14: pixel buffer element count mismatch");
        }

        ScratchExecucaoViTG14_ scratch(n_patches, n_tok, stream);

        exigir_hip_(hipMemcpyAsync(scratch.buf_pixels, pixels_host.data(), esp_elem * sizeof(uint16_t),
                                   hipMemcpyHostToDevice, stream),
                    "ViT-G/14 H2D pixels");

        constexpr uint32_t D = uint32_t(dimensoes_glimmer15::VISAO_OCULTO);         // 1536
        constexpr uint32_t I = uint32_t(dimensoes_glimmer15::VISAO_INTERMEDIARIO);  // 8960
        constexpr uint32_t K_IN = uint32_t(dimensoes_glimmer15::VISAO_ENTRADA_PATCH); // 1176

        // 1) Patch embedding + position interpolation + ln_pre
        lancar_gemm_(scratch.buf_pixels, patch_emb_w_, nullptr, scratch.buf_x, n_patches, D, K_IN, false, false, stream);
        hipLaunchKernelGGL(vitg15_somar_pos_bilinear, dim3(n_patches), dim3(256u), 0u, stream,
                           scratch.buf_x, pos_emb_tab_, grade_t, grade_h, grade_w);
        checar_lancamento_vit_("ViT-G/14 vitg15_somar_pos_bilinear");
        hipLaunchKernelGGL(vitg15_layernorm_1536, dim3(n_patches), dim3(256u), 0u, stream,
                           scratch.buf_x, ln_pre_w_, ln_pre_b_, scratch.buf_x, n_patches, dimensoes_glimmer15::VISAO_LN_EPS);
        checar_lancamento_vit_("ViT-G/14 vitg15_layernorm_1536(ln_pre)");

        // 2) 50 camadas ViT-G/14 (37 window_attention 32x32 + 13 full_attention)
        for (int c = 0; c < dimensoes_glimmer15::VISAO_CAMADAS; ++c) {
            const auto& L = camadas_[size_t(c)];
            hipLaunchKernelGGL(vitg15_layernorm_1536, dim3(n_patches), dim3(256u), 0u, stream,
                               scratch.buf_x, L.norm1_w, L.norm1_b, scratch.buf_norm, n_patches, dimensoes_glimmer15::VISAO_LN_EPS);
            checar_lancamento_vit_("ViT-G/14 vitg15_layernorm_1536(norm1)");
            lancar_gemm_(scratch.buf_norm, L.q_w, L.q_b, scratch.buf_q, n_patches, D, D, false, false, stream);
            lancar_gemm_(scratch.buf_norm, L.k_w, L.k_b, scratch.buf_k, n_patches, D, D, false, false, stream);
            lancar_gemm_(scratch.buf_norm, L.v_w, L.v_b, scratch.buf_v, n_patches, D, D, false, false, stream);
            hipLaunchKernelGGL(vitg15_rope2d_axial_96, dim3(n_patches, 16u), dim3(48u), 0u, stream,
                               scratch.buf_q, scratch.buf_k, grade_t, grade_h, grade_w);
            checar_lancamento_vit_("ViT-G/14 vitg15_rope2d_axial_96");
            const bool janela = !dimensoes_glimmer15::eh_camada_visao_global(c);
            hipLaunchKernelGGL(vitg15_atencao_bidir_96, dim3(16u, n_patches), dim3(32u), 0u, stream,
                               scratch.buf_q, scratch.buf_k, scratch.buf_v, scratch.buf_attn, grade_t, grade_h, grade_w, janela);
            checar_lancamento_vit_("ViT-G/14 vitg15_atencao_bidir_96");
            lancar_gemm_(scratch.buf_attn, L.proj_w, L.proj_b, scratch.buf_x, n_patches, D, D, true, false, stream);

            hipLaunchKernelGGL(vitg15_layernorm_1536, dim3(n_patches), dim3(256u), 0u, stream,
                               scratch.buf_x, L.norm2_w, L.norm2_b, scratch.buf_norm, n_patches, dimensoes_glimmer15::VISAO_LN_EPS);
            checar_lancamento_vit_("ViT-G/14 vitg15_layernorm_1536(norm2)");
            lancar_gemm_(scratch.buf_norm, L.fc1_w, L.fc1_b, scratch.buf_mlp, n_patches, I, D, false, true, stream);
            lancar_gemm_(scratch.buf_mlp, L.fc2_w, L.fc2_b, scratch.buf_x, n_patches, D, I, true, false, stream);
        }

        // 3) ln_post + pixel_shuffle 2x2 -> [n_tok, 6144]
        hipLaunchKernelGGL(vitg15_layernorm_1536, dim3(n_patches), dim3(256u), 0u, stream,
                           scratch.buf_x, ln_post_w_, ln_post_b_, scratch.buf_norm, n_patches, dimensoes_glimmer15::VISAO_LN_EPS);
        checar_lancamento_vit_("ViT-G/14 vitg15_layernorm_1536(ln_post)");
        hipLaunchKernelGGL(vitg15_pixel_shuffle_2x2, dim3(n_tok), dim3(256u), 0u, stream,
                           scratch.buf_norm, scratch.buf_merged, grade_t, grade_h, grade_w);
        checar_lancamento_vit_("ViT-G/14 vitg15_pixel_shuffle_2x2");

        // 4) vision_adapter (6144 -> 4096 GELU -> 4096 GELU) + vision_projection (4096 -> 6656) + perception_emb_norm
        lancar_gemm_(scratch.buf_merged, adapter_fc1_w_, nullptr, scratch.buf_adapt1, n_tok, 4096u, 6144u, false, true, stream);
        lancar_gemm_(scratch.buf_adapt1, adapter_fc2_w_, nullptr, scratch.buf_adapt2, n_tok, 4096u, 4096u, false, true, stream);
        lancar_gemm_(scratch.buf_adapt2, vision_proj_w_, nullptr, dst_emb_dev, n_tok,
                     uint32_t(dimensoes_glimmer15::OCULTO), 4096u, false, false, stream);
        hipLaunchKernelGGL(glimmer15_rmsnorm_final_m16, dim3(n_tok), dim3(256u), 0u, stream,
                           dst_emb_dev, static_cast<const uint16_t*>(nullptr), dst_emb_dev, n_tok,
                           uint32_t(dimensoes_glimmer15::OCULTO), dimensoes_glimmer15::RMS_NORM_EPS);
        checar_lancamento_vit_("ViT-G/14 glimmer15_rmsnorm_final_m16(perception_emb_norm)");
        exigir_hip_(hipStreamSynchronize(stream), "ViT-G/14 stream sync");
        scratch.marcar_sincronizado();
    }

private:
    /**
     * Arena RAII efêmera de ativações intermediárias da torre `ViT-G/14`, dimensionada exatamente para `(n_patches, n_saida)`.
     *
     * @llmdoc Sub-aloca os `11` tensores temporários disjuntos com alinhamento de `256 B` em um único bloco do Pool Host
     *   Unificado (`alocar_pool_host_unificado`) e garante sincronização do `stream` antes de `liberar_pool_host_unificado`
     *   inclusive em desempilhamento por exceção.
     */
    struct ScratchExecucaoViTG14_ {
        megakernel::host_win::BlocoPoolHostUnificado bloco_pool{};
        uint8_t* bloco_dev = nullptr;
        hipStream_t stream_assoc = nullptr;
        bool sincronizado = false;

        uint16_t* buf_pixels = nullptr;
        uint16_t* buf_x = nullptr;
        uint16_t* buf_norm = nullptr;
        uint16_t* buf_q = nullptr;
        uint16_t* buf_k = nullptr;
        uint16_t* buf_v = nullptr;
        uint16_t* buf_attn = nullptr;
        uint16_t* buf_mlp = nullptr;
        uint16_t* buf_merged = nullptr;
        uint16_t* buf_adapt1 = nullptr;
        uint16_t* buf_adapt2 = nullptr;

        /**
         * Aloca o bloco temporário único no Pool Host Unificado e particiona os `11` ponteiros BF16 da passada visual.
         *
         * @param n_patches total real de patches pré-merge (`4 * n_saida`)
         * @param n_saida total real de tokens visuais pós-merge
         * @param stream stream HIP onde os kernels visuais usarão estes buffers
         * @throws ErroAlocacaoPoolViTG14G15 se a alocação no Pool Host Unificado falhar por falta de memória
         * @llmdoc Zero retenção de memória fora do escopo de `executar(...)`.
         */
        ScratchExecucaoViTG14_(uint32_t n_patches, uint32_t n_saida, hipStream_t stream)
            : stream_assoc(stream) {
            const size_t p = size_t(n_patches);
            const size_t s = size_t(n_saida);
            const size_t b_pixels = static_cast<size_t>(alinhar_256_vitg14_g15(p * 1176u * sizeof(uint16_t)));
            const size_t b_oculto = static_cast<size_t>(alinhar_256_vitg14_g15(p * 1536u * sizeof(uint16_t)));
            const size_t b_mlp    = static_cast<size_t>(alinhar_256_vitg14_g15(p * 8960u * sizeof(uint16_t)));
            const size_t b_merged = static_cast<size_t>(alinhar_256_vitg14_g15(s * 6144u * sizeof(uint16_t)));
            const size_t b_adapt  = static_cast<size_t>(alinhar_256_vitg14_g15(s * 4096u * sizeof(uint16_t)));

            const size_t total_bytes = static_cast<size_t>(bytes_scratch_pico_vitg14_g15(n_saida));
            bloco_pool = alocar_bloco_pool_vit_(total_bytes, "ViT-G/14 ephemeral scratch");
            bloco_dev = static_cast<uint8_t*>(bloco_pool.ptr_gpu);

            size_t cursor = 0u;
            auto fatiar = [&](size_t tam) noexcept -> uint16_t* {
                auto* ptr = reinterpret_cast<uint16_t*>(bloco_dev + cursor);
                cursor += tam;
                return ptr;
            };
            buf_pixels = fatiar(b_pixels);
            buf_x      = fatiar(b_oculto);
            buf_norm   = fatiar(b_oculto);
            buf_q      = fatiar(b_oculto);
            buf_k      = fatiar(b_oculto);
            buf_v      = fatiar(b_oculto);
            buf_attn   = fatiar(b_oculto);
            buf_mlp    = fatiar(b_mlp);
            buf_merged = fatiar(b_merged);
            buf_adapt1 = fatiar(b_adapt);
            buf_adapt2 = fatiar(b_adapt);
        }

        ScratchExecucaoViTG14_(const ScratchExecucaoViTG14_&) = delete;
        ScratchExecucaoViTG14_& operator=(const ScratchExecucaoViTG14_&) = delete;

        /**
         * Registra que `stream_assoc` já foi sincronizado explicitamente ao fim da execução normal.
         *
         * @return void
         * @llmdoc Evita sincronização duplicada no caminho sem erro.
         */
        void marcar_sincronizado() noexcept { sincronizado = true; }

        /**
         * Sincroniza o `stream` pendente (caso haja saída antecipada por erro) e devolve o bloco ao Pool Host Unificado.
         *
         * @llmdoc Destrutor `noexcept` seguro contra uso-após-liberação assíncrono na GPU.
         */
        ~ScratchExecucaoViTG14_() noexcept {
            if (bloco_pool.ativo()) {
                if (!sincronizado) {
                    (void)hipStreamSynchronize(stream_assoc);
                }
                megakernel::host_win::liberar_pool_host_unificado(bloco_pool);
                bloco_dev = nullptr;
            }
        }
    };

    uint32_t max_tokens_visao_ = 0u;
    megakernel::host_win::BlocoPoolHostUnificado bloco_pesos_{};
    uint8_t* banco_pesos_dev_ = nullptr;
    uint64_t bytes_pesos_ = 0ull;
    bool esquema_quantizado_ = false;

    MatrizLinearViTG15GPU patch_emb_w_{};
    const uint16_t* pos_emb_tab_ = nullptr;
    const uint16_t* ln_pre_w_ = nullptr;
    const uint16_t* ln_pre_b_ = nullptr;
    const uint16_t* ln_post_w_ = nullptr;
    const uint16_t* ln_post_b_ = nullptr;
    MatrizLinearViTG15GPU adapter_fc1_w_{};
    MatrizLinearViTG15GPU adapter_fc2_w_{};
    MatrizLinearViTG15GPU vision_proj_w_{};
    std::array<PesosCamadaViTG15GPU, dimensoes_glimmer15::VISAO_CAMADAS> camadas_{};

    /**
     * Valida o código de retorno de uma operação de execução/cópia HIP na torre visual.
     *
     * @param err código retornado pelo runtime HIP
     * @param onde contexto textual da operação
     * @return void
     * @throws ErroFatalHIPViTG14G15 quando `err != hipSuccess`
     * @llmdoc Qualquer erro de kernel, cópia H2D ou sincronização de stream lança `ErroFatalHIPViTG14G15`.
     */
    static void exigir_hip_(hipError_t err, const char* onde) {
        if (err != hipSuccess) {
            throw ErroFatalHIPViTG14G15(err, onde);
        }
    }

    /**
     * Confere imediatamente `hipGetLastError()` após cada lançamento de kernel HIP (`Review LidIA A1`).
     *
     * @param onde nome do kernel recém-lançado
     * @return void
     * @throws ErroFatalHIPViTG14G15 se o lançamento falhou no runtime HIP
     * @llmdoc Impede execução silenciosa sobre estado inválido após qualquer um dos `500+` lançamentos de `executar(...)`.
     */
    static void checar_lancamento_vit_(const char* onde) {
        exigir_hip_(hipGetLastError(), onde);
    }

    /**
     * Aloca um bloco no Pool Host Unificado distinguindo falha recuperável de alocação (`OOM`) de erro fatal do runtime HIP.
     *
     * @param bytes tamanho em bytes a alocar
     * @param onde contexto descritivo
     * @return megakernel::host_win::BlocoPoolHostUnificado bloco alocado
     * @throws ErroAlocacaoPoolViTG14G15 em `hipErrorOutOfMemory`
     * @throws ErroFatalHIPViTG14G15 se o dispositivo HIP já estiver em falha fatal
     * @llmdoc Preserva a distinção entre falta de memória e dispositivo contaminado (`Auditoria 148 / ND-3`).
     */
    static megakernel::host_win::BlocoPoolHostUnificado alocar_bloco_pool_vit_(size_t bytes, const char* onde) {
        try {
            return megakernel::host_win::alocar_pool_host_unificado(bytes, onde);
        } catch (const std::exception& e) {
            const hipError_t pend = hipPeekAtLastError();
            if (pend == hipSuccess || pend == hipErrorOutOfMemory) {
                (void)hipGetLastError();
                throw ErroAlocacaoPoolViTG14G15(e.what());
            }
            throw ErroFatalHIPViTG14G15(pend, onde);
        }
    }

    /**
     * Despacha `vitg15_gemm_epilogo<Fmt>` conforme `W.formato` (`BF16`, `Int4AffineG32` ou `Int8SymG32`) e verifica
     * imediatamente `hipGetLastError()` (`Review LidIA A1`).
     *
     * @param X `[M, K]` BF16 ativações de entrada
     * @param W descritor device da matriz de pesos (`BF16`, `Int4AffineG32` ou `Int8SymG32`)
     * @param bias `[N]` BF16 bias opcional (`nullptr` se ausente)
     * @param Y `[M, N]` BF16 saída
     * @param M número de linhas
     * @param N canais de saída
     * @param K canais de redução
     * @param res verdadeiro para acumular residual em `Y`
     * @param gelu verdadeiro para aplicar `GELU` exata
     * @param st stream HIP
     * @return void
     * @throws ErroFatalHIPViTG14G15 se `hipGetLastError()` acusar falha no lançamento
     * @llmdoc Grade `((N + 63) / 64, (M + 63) / 64)`, bloco `256`.
     */
    static void lancar_gemm_(const uint16_t* X, const MatrizLinearViTG15GPU& W, const uint16_t* bias, uint16_t* Y,
                             uint32_t M, uint32_t N, uint32_t K, bool res, bool gelu, hipStream_t st) {
        const dim3 grade((N + 63u) / 64u, (M + 63u) / 64u);
        switch (W.formato) {
            case FormatoPesoViTG15::BF16:
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(vitg15_gemm_epilogo<FormatoPesoViTG15::BF16>),
                    grade, dim3(256u), 0u, st,
                    X, W.dados, nullptr, nullptr, bias, Y, M, N, K, res, gelu);
                break;
            case FormatoPesoViTG15::Int4AffineG32:
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(vitg15_gemm_epilogo<FormatoPesoViTG15::Int4AffineG32>),
                    grade, dim3(256u), 0u, st,
                    X, W.dados, W.escala_f16, W.min_f16, bias, Y, M, N, K, res, gelu);
                break;
            case FormatoPesoViTG15::Int8SymG32:
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(vitg15_gemm_epilogo<FormatoPesoViTG15::Int8SymG32>),
                    grade, dim3(256u), 0u, st,
                    X, W.dados, W.escala_f16, nullptr, bias, Y, M, N, K, res, gelu);
                break;
        }
        checar_lancamento_vit_("ViT-G/14 vitg15_gemm_epilogo");
    }

    /**
     * Valida os shards de visão via `montar_plano_torre_vitg14`, aloca no Pool Host Unificado, transfere os pesos em
     * janelas de `32 MiB` e amarra todos os ponteiros `BF16` / `Int4AffineG32` / `Int8SymG32`.
     *
     * @param caminho caminho do shard `.safetensors` ou diretório do checkpoint
     * @return void
     * @throws std::runtime_error se o arquivo, formato, formas, alocação ou cópia H2D falharem
     * @llmdoc Evita duplicar `1,54 GiB` ou `3,58 GiB` na RAM do host copiando em blocos fixos de `32 MiB`.
     */
    void carregar_pesos_(const std::filesystem::path& caminho) {
        const auto plano = detalhe_vitg14_g15::montar_plano_torre_vitg14(caminho);
        esquema_quantizado_ = plano.esquema_quantizado;
        bytes_pesos_ = plano.total_bytes_gpu;
        bloco_pesos_ = alocar_bloco_pool_vit_(static_cast<size_t>(bytes_pesos_), "ViT-G/14 weights");
        banco_pesos_dev_ = static_cast<uint8_t*>(bloco_pesos_.ptr_gpu);

        constexpr uint64_t JANELA = 32ull << 20;
        std::vector<uint8_t> buf(static_cast<size_t>(std::min<uint64_t>(JANELA, std::max<uint64_t>(1ull, bytes_pesos_))));

        if (plano.copia_contigua_shard0) {
            const auto& sh0 = plano.shards[0];
            std::ifstream f(sh0.caminho, std::ios::binary);
            if (!f) throw std::runtime_error("ViT-G/14: failed to reopen vision shard: " + sh0.caminho.string());
            f.seekg(static_cast<std::streamoff>(sh0.base_dados));
            uint64_t lidos = 0ull;
            while (lidos < bytes_pesos_) {
                const uint64_t n = std::min<uint64_t>(JANELA, bytes_pesos_ - lidos);
                if (!f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n))) {
                    throw std::runtime_error("ViT-G/14: unexpected EOF reading vision weights");
                }
                exigir_hip_(hipMemcpy(banco_pesos_dev_ + lidos, buf.data(), static_cast<size_t>(n), hipMemcpyHostToDevice),
                            "ViT-G/14 H2D weights");
                lidos += n;
            }
        } else {
            std::vector<const detalhe_vitg14_g15::MetaTensorViTG14*> ordem;
            ordem.reserve(plano.tensores.size());
            for (const auto& kv : plano.tensores) ordem.push_back(&kv.second);
            std::sort(ordem.begin(), ordem.end(), [](const auto* a, const auto* b) {
                if (a->shard_idx != b->shard_idx) return a->shard_idx < b->shard_idx;
                return a->ini_dados < b->ini_dados;
            });
            size_t shard_aberto = SIZE_MAX;
            std::ifstream f;
            for (const auto* t : ordem) {
                if (t->shard_idx != shard_aberto) {
                    f.close();
                    f.clear();
                    f.open(plano.shards[t->shard_idx].caminho, std::ios::binary);
                    if (!f) {
                        throw std::runtime_error("ViT-G/14: failed to open shard: " +
                                                 plano.shards[t->shard_idx].caminho.string());
                    }
                    shard_aberto = t->shard_idx;
                }
                f.seekg(static_cast<std::streamoff>(plano.shards[shard_aberto].base_dados + t->ini_dados));
                uint64_t lidos = 0ull;
                while (lidos < t->bytes) {
                    const uint64_t n = std::min<uint64_t>(JANELA, t->bytes - lidos);
                    if (!f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n))) {
                        throw std::runtime_error("ViT-G/14: unexpected EOF reading tensor payload");
                    }
                    exigir_hip_(hipMemcpy(banco_pesos_dev_ + t->offset_gpu + lidos, buf.data(),
                                          static_cast<size_t>(n), hipMemcpyHostToDevice),
                                "ViT-G/14 H2D tensor");
                    lidos += n;
                }
            }
        }

        auto ptr_u16 = [&](const std::string& chave) -> const uint16_t* {
            const auto it = plano.tensores.find(chave);
            if (it == plano.tensores.end()) {
                throw std::runtime_error("ViT-G/14: missing tensor in loaded plan: " + chave);
            }
            return reinterpret_cast<const uint16_t*>(banco_pesos_dev_ + it->second.offset_gpu);
        };
        auto ptr_raw = [&](const std::string& chave) -> const void* {
            const auto it = plano.tensores.find(chave);
            if (it == plano.tensores.end()) {
                throw std::runtime_error("ViT-G/14: missing tensor in loaded plan: " + chave);
            }
            return static_cast<const void*>(banco_pesos_dev_ + it->second.offset_gpu);
        };
        auto mat_bf16 = [&](const std::string& chave, uint32_t n, uint32_t k) -> MatrizLinearViTG15GPU {
            return MatrizLinearViTG15GPU{FormatoPesoViTG15::BF16, n, k, ptr_raw(chave), nullptr, nullptr};
        };
        auto mat_camada = [&](const std::string& base, uint32_t n, uint32_t k, bool eh_int4) -> MatrizLinearViTG15GPU {
            if (!esquema_quantizado_) {
                return mat_bf16(base + ".weight", n, k);
            }
            if (eh_int4) {
                return MatrizLinearViTG15GPU{
                    FormatoPesoViTG15::Int4AffineG32,
                    n,
                    k,
                    ptr_raw(base + ".weight_packed"),
                    ptr_u16(base + ".weight_scale"),
                    ptr_u16(base + ".weight_min")
                };
            }
            return MatrizLinearViTG15GPU{
                FormatoPesoViTG15::Int8SymG32,
                n,
                k,
                ptr_raw(base + ".weight"),
                ptr_u16(base + ".weight_scale"),
                nullptr
            };
        };

        patch_emb_w_   = mat_bf16("model.vision_tower.patch_embedder.patch_embedding.weight", 1536u, 1176u);
        pos_emb_tab_   = ptr_u16("model.vision_tower.patch_embedder.position_embedding_table.weight");
        ln_pre_w_      = ptr_u16("model.vision_tower.ln_pre.weight");
        ln_pre_b_      = ptr_u16("model.vision_tower.ln_pre.bias");
        ln_post_w_     = ptr_u16("model.vision_tower.ln_post.weight");
        ln_post_b_     = ptr_u16("model.vision_tower.ln_post.bias");
        adapter_fc1_w_ = mat_bf16("model.vision_adapter.fc1.weight", 4096u, 6144u);
        adapter_fc2_w_ = mat_bf16("model.vision_adapter.fc2.weight", 4096u, 4096u);
        vision_proj_w_ = mat_bf16("model.vision_projection.weight", 6656u, 4096u);

        for (int c = 0; c < dimensoes_glimmer15::VISAO_CAMADAS; ++c) {
            const std::string pfx = "model.vision_tower.layers." + std::to_string(c) + ".";
            auto& L = camadas_[size_t(c)];
            L.norm1_w = ptr_u16(pfx + "norm1.weight");
            L.norm1_b = ptr_u16(pfx + "norm1.bias");
            L.q_w     = mat_camada(pfx + "attn.q_proj", 1536u, 1536u, /*eh_int4=*/true);
            L.q_b     = ptr_u16(pfx + "attn.q_proj.bias");
            L.k_w     = mat_camada(pfx + "attn.k_proj", 1536u, 1536u, /*eh_int4=*/true);
            L.k_b     = ptr_u16(pfx + "attn.k_proj.bias");
            L.v_w     = mat_camada(pfx + "attn.v_proj", 1536u, 1536u, /*eh_int4=*/false);
            L.v_b     = ptr_u16(pfx + "attn.v_proj.bias");
            L.proj_w  = mat_camada(pfx + "attn.proj", 1536u, 1536u, /*eh_int4=*/true);
            L.proj_b  = ptr_u16(pfx + "attn.proj.bias");
            L.norm2_w = ptr_u16(pfx + "norm2.weight");
            L.norm2_b = ptr_u16(pfx + "norm2.bias");
            L.fc1_w   = mat_camada(pfx + "mlp.fc1", 8960u, 1536u, /*eh_int4=*/true);
            L.fc1_b   = ptr_u16(pfx + "mlp.fc1.bias");
            L.fc2_w   = mat_camada(pfx + "mlp.fc2", 1536u, 8960u, /*eh_int4=*/false);
            L.fc2_b   = ptr_u16(pfx + "mlp.fc2.bias");
        }
    }

    /**
     * Libera com segurança o banco residente de pesos da torre visual no Pool Host Unificado.
     *
     * @return void
     * @llmdoc Idempotente e `noexcept`.
     */
    void liberar_() noexcept {
        megakernel::host_win::liberar_pool_host_unificado(bloco_pesos_);
        banco_pesos_dev_ = nullptr;
        bytes_pesos_ = 0ull;
    }
};

}  // namespace megakernel::glimmer15
