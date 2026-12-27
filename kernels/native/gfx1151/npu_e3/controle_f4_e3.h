/**
 * Geometria da entrada GDN cedida à NPU, preparo único de B e desempacotamento de C.
 *
 * Responsabilidades:
 * - derivar a geometria da projeção de entrada GDN exclusivamente de dimensoes_modelo::* (Qwen3.8 e Qwen4);
 * - validar a forma declarada no artefato contra a do modelo compilado, com erro que traz as dimensões esperadas e as
 *   obtidas;
 * - registrar o preparo único dos pesos imutáveis B e recusar bloco com ponteiro ou geometria diferente;
 * - desempacotar oito BF16 de uma carga de 16 bytes, bit a bit.
 *
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc Sem dependência de XRT ou Win32. Não aloca memória de dispositivo nem invoca APIs de driver.
 */
#pragma once

#include "../dimensoes_modelo.h"
#include "../leiaute_densas.h"
#include "../modelos/propriedades_modelo.h"
#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <hip/hip_runtime.h>

namespace cadeia_NPU_E3 {

/** @llmdoc Linhas M do bloco de prefill cedido à NPU (não é dimensão de modelo). */
inline constexpr int LINHAS_BLOCO_E3 = 2048;

/** @llmdoc Largura K da projeção de entrada GDN. */
inline constexpr int K_ENTRADA_E3 = dimensoes_modelo::OCULTO;

/** @llmdoc Total de canais N da projeção de entrada GDN. */
inline constexpr int N_TOTAL_ENTRADA_E3 = dimensoes_modelo::GDN_LINHAS_ENTRADA;

/** @llmdoc Canais da faixa NPU: 6144 no Qwen3.8 e 4096 no Qwen4, o N físico dos artefatos publicados. */
inline constexpr int N_FAIXA_NPU_E3 = dimensoes_modelo::GDN_DIM_V;

/** @llmdoc Quantidade de canais da faixa complementar na GPU. */
inline constexpr int N_FAIXA_GPU_E3 = N_TOTAL_ENTRADA_E3 - N_FAIXA_NPU_E3;

/** @llmdoc Primeiro canal lógico de saída da faixa NPU: 0 no Qwen4 (`q|k` INT8 `[0, 4096)`), `N_FAIXA_GPU_E3` no Qwen3.8. */
inline constexpr int DESL_CANAL_NPU_E3 = propriedades_modelo::ENTRADAS_MXFP4_SELETIVO ? 0 : N_FAIXA_GPU_E3;

/** @llmdoc Primeiro canal lógico de saída da faixa GPU: `N_FAIXA_NPU_E3` (`4096`) no Qwen4, `0` no Qwen3.8. */
inline constexpr int DESL_CANAL_GPU_E3 = propriedades_modelo::ENTRADAS_MXFP4_SELETIVO ? N_FAIXA_NPU_E3 : 0;

/** @llmdoc Colunas por unidade física (`n128`) dos artefatos `.e3` publicados para Qwen3.8 e Qwen4. */
inline constexpr int COLUNAS_UNIDADE_PADRAO_E3 = 128;

/** @llmdoc Tamanho útil em bytes de um banco `B` pré-formatado em `bfp16ebs8` para a entrada GDN (`N_FAIXA_NPU_E3 * K / 8 * 9`). */
inline constexpr size_t BYTES_B_NPU_E3 =
    static_cast<size_t>(N_FAIXA_NPU_E3) * static_cast<size_t>(K_ENTRADA_E3 / 8) * 9u;

/** @llmdoc Quantidade total de camadas GDN (`linear_attention`) no modelo compilado (`30` no Qwen4, `36` no Qwen3.8). */
inline constexpr uint32_t CAMADAS_GDN_MODELO =
    dimensoes_modelo::CAMADAS - (dimensoes_modelo::CAMADAS / dimensoes_modelo::INTERVALO_ATENCAO);

static_assert(K_ENTRADA_E3 > 0 && K_ENTRADA_E3 % 128 == 0, "E3 input K must be a multiple of 128");
static_assert(N_FAIXA_GPU_E3 > 0 && N_FAIXA_NPU_E3 > 0 && N_FAIXA_NPU_E3 % 1024 == 0,
              "E3 NPU range must be a multiple of 1024 below the total of GDN input channels");
static_assert(N_FAIXA_GPU_E3 % 4 == 0 && N_TOTAL_ENTRADA_E3 % 4 == 0 && DESL_CANAL_NPU_E3 % 8 == 0,
              "E3 consumption writes groups of FP32 aligned to 16 bytes");

/**
 * Arredonda BF16 para a mantissa inteira do expoente compartilhado (`bfp16ebs8`).
 * @param bits BF16 finito
 * @param expoente expoente compartilhado >= expoente da entrada
 * @return int mantissa `conv_even`
 * @llmdoc Inteiros evitam FTZ: normal `(128+f)/2^(E-e+1)`, subnormal `f/2^E`.
 */
__host__ __device__ inline int mantissa_BF16(uint16_t bits, unsigned expoente) {
  const unsigned origem = (bits >> 7) & 255u;
  const unsigned magnitude = origem ? 128u + (bits & 127u) : bits & 127u;
  const unsigned deslocamento = origem ? expoente - origem + 1 : expoente;
  unsigned inteira = 0;
  if (!deslocamento) {
    inteira = magnitude;
  } else if (deslocamento <= 8) {
    inteira = magnitude >> deslocamento;
    const unsigned resto = magnitude & ((1u << deslocamento) - 1u);
    const unsigned metade = 1u << (deslocamento - 1u);
    if (resto > metade || (resto == metade && (inteira & 1u))) ++inteira;
  }
  return bits & 0x8000u ? -static_cast<int>(inteira) : static_cast<int>(inteira);
}

/**
 * Índice de um bloco `B` (`bfp16ebs8`, 9 bytes) na ordem física de consumo da NPU E3.
 * @param coluna coluna de saída física na faixa NPU (`0 .. colunas - 1`)
 * @param grupo_K grupo de oito pesos (`0 .. K/8 - 1`)
 * @param K largura física de redução
 * @param n colunas por unidade NPU (`colunas_unidade`, 128 nos artefatos `n128`)
 * @return size_t índice em blocos de nove bytes
 * @llmdoc Eixos: `faixaN, passoK128, faixa16, p8, meia, coluna8`.
 */
__host__ __device__ inline size_t indice_B(int coluna, int grupo_K, int K, int n) {
  const int dentro = coluna % n;
  size_t indice = coluna / n;
  indice = indice * (K / 128) + grupo_K / 16;
  indice = indice * (n / 16) + dentro / 16;
  indice = indice * 16 + grupo_K % 16;
  indice = indice * 2 + (dentro % 16) / 8;
  return indice * 8 + dentro % 8;
}

/**
 * Pré-formata em GPU uma faixa de pesos INT8 `[colunas][reducao]` diretamente no leiaute `bfp16ebs8` (`B`) da NPU E3.
 * @param pesos banco INT8 de origem com passo `leiaute_densas::passo_linha_int8(reducao)`
 * @param B buffer destino de `colunas * (reducao / 8) * 9` bytes
 * @param desl_linha primeira linha dentro de `pesos` pertencente à faixa NPU
 * @param colunas número de linhas/canais da faixa NPU (`N_FAIXA_NPU_E3`)
 * @param reducao largura `K` (`K_ENTRADA_E3`)
 * @param colunas_unidade ladrilho `n` da unidade NPU (`COLUNAS_UNIDADE_PADRAO_E3`)
 * @return void
 * @llmdoc Executado uma única vez na carga dos pesos residentes (ou no fallback de montagem), sem dependência de XRT.
 */
__global__ inline void preparar_B_W8_E3_preformatado(const int8_t *pesos, uint8_t *B, int desl_linha, int colunas,
                                                     int reducao, int colunas_unidade) {
  const size_t total = static_cast<size_t>(colunas) * static_cast<size_t>(reducao / 8);
  const size_t passo_peso = leiaute_densas::passo_linha_int8(static_cast<uint64_t>(reducao));
  for (size_t grupo = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
       grupo < total; grupo += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int coluna = static_cast<int>(grupo / static_cast<size_t>(reducao / 8));
    const int grupo_K = static_cast<int>(grupo % static_cast<size_t>(reducao / 8));
    uint16_t valores[8];
    unsigned expoente = 0;
    #pragma unroll
    for (int elemento = 0; elemento < 8; ++elemento) {
      const float valor = pesos[static_cast<size_t>(desl_linha + coluna) * passo_peso + grupo_K * 8 + elemento];
      valores[elemento] = static_cast<uint16_t>(__float_as_uint(valor) >> 16);
      const unsigned atual = (valores[elemento] >> 7) & 255u;
      expoente = expoente > atual ? expoente : atual;
    }
    uint8_t *destino = B + indice_B(coluna, grupo_K, reducao, colunas_unidade) * 9;
    destino[0] = static_cast<uint8_t>(expoente);
    #pragma unroll
    for (int elemento = 0; elemento < 8; ++elemento)
      destino[elemento + 1] = static_cast<uint8_t>(static_cast<int8_t>(mantissa_BF16(valores[elemento], expoente)));
  }
}

/**
 * Erro explícito de integração da cadeia E3 (ponteiro de pesos B, forma do artefato ou violação de contrato).
 * @llmdoc Nunca convertido em outro caminho nem em recarga implícita de pesos.
 */
struct ErroIntegracao : std::logic_error {
  using std::logic_error::logic_error;
};

/**
 * Controlador do preparo e da sincronização únicos dos pesos imutáveis B (de 1 até todas as camadas GDN).
 * @llmdoc A montagem registra cada camada cedida uma única vez; cada bloco confere que recebeu o mesmo ponteiro da
 *   camada correspondente. Divergência dispara ErroIntegracao, nunca recarga silenciosa.
 */
class ControladorBUnicoE3 {
  std::array<const void *, dimensoes_modelo::CAMADAS> pesos_por_camada_{};
  uint64_t sincronizacoes_ = 0;

public:
  /**
   * Registra a sincronização única de B de uma camada GDN cedida.
   * @param camada índice da camada (`0 .. CAMADAS - 1`)
   * @param pesos endereço do banco de pesos INT8 imutável da camada
   * @param bytes tamanho do buffer B sincronizado
   * @param emitir_log verdadeiro para emitir linha resumo no stderr
   * @return void
   * @throws ErroIntegracao camada fora de faixa, ponteiro nulo ou segundo registro da mesma camada
   * @llmdoc Emite `serve NPU_E3 setup_B=assembly_single`.
   */
  void registrar_camada(uint32_t camada, const void *pesos, size_t bytes, bool emitir_log = true) {
    if (camada >= dimensoes_modelo::CAMADAS || !pesos || pesos_por_camada_[camada])
      throw ErroIntegracao("single E3 B preparation repeated, out of range or without a weights pointer");
    pesos_por_camada_[camada] = pesos;
    ++sincronizacoes_;
    if (emitir_log) {
      std::fprintf(stderr, "serve NPU_E3 setup_B=assembly_single layer=%u operator=0 bytes=%zu syncs_total=%llu\n",
                   camada, bytes, static_cast<unsigned long long>(sincronizacoes_));
      std::fflush(stderr);
    }
  }

  /** Compatibilidade para registro único na camada 0.
   * @param pesos endereço do banco INT8 da camada 0
   * @param bytes bytes sincronizados
   * @return void */
  void registrar(const void *pesos, size_t bytes) { registrar_camada(0u, pesos, bytes, true); }

  /**
   * Confere que o bloco da camada usa exatamente o banco preparado na montagem.
   * @param camada índice da camada
   * @param pesos ponteiro de pesos recebido neste bloco
   * @return void
   * @throws ErroIntegracao ponteiro diferente do registrado para a camada
   * @llmdoc Só leitura.
   */
  void conferir_camada(uint32_t camada, const void *pesos) const {
    if (camada >= dimensoes_modelo::CAMADAS || !pesos || pesos != pesos_por_camada_[camada])
      throw ErroIntegracao("pointer mismatch of the immutable B weights in E3 session (silent reload forbidden)");
  }

  /** Compatibilidade para conferência na camada 0.
   * @param pesos ponteiro da camada 0
   * @return void */
  void conferir(const void *pesos) const { conferir_camada(0u, pesos); }

  /** Quantidade de sincronizações TO_DEVICE de B desde a montagem. @return uint64_t @llmdoc Só leitura. */
  uint64_t sincronizacoes() const noexcept { return sincronizacoes_; }

  /** Volta ao estado de antes da montagem. @return void @llmdoc Chamado no fechamento completo da sessão. */
  void reiniciar() noexcept { *this = {}; }
};

/**
 * Desempacota uma carga de 16 bytes (oito BF16) em oito FP32.
 * @param pacote quatro palavras de 32 bits, dois BF16 em cada uma, o de índice menor na metade baixa
 * @param saida vetor de oito floats na ordem dos BF16
 * @return void
 * @llmdoc Exato bit a bit em todos os valores BF16, incluindo subnormais, ±0, ±Inf e NaN.
 */
__device__ inline void desempacotar_C_u4_em_f32(uint4 pacote, float saida[8]) noexcept {
  const uint32_t palavras[4] = {pacote.x, pacote.y, pacote.z, pacote.w};
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    saida[2 * i] = __uint_as_float(palavras[i] << 16);
    saida[2 * i + 1] = __uint_as_float(palavras[i] & 0xFFFF0000u);
  }
}

}  // namespace cadeia_NPU_E3
