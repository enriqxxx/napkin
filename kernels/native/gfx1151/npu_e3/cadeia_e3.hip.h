/**
 * Preparo e consumo reais da cadeia GPU/NPU E3, restritos à bancada.
 * Responsabilidades: codificar X BF16 em A bfp16ebs8 e consumir C BF16 em
 * ladrilhos 8x8 diretamente do BO registrado no HIP, sem cópia de Y.
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc Não estabelece coerência do XRT nem dispara a NPU. O chamador
 *   verifica erros antes do DMA e estabelece visibilidade antes do consumo.
 *   Aritmética exclusivamente x1bf16/k128; pares ficam no caminho existente.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include "controle_f4_e3.h"
#include "../leiaute_densas.h"
#include "../int8_6b_patch_lossless.h"

namespace cadeia_NPU_E3 {

/**
 * Ordena escritas e leituras de LDS entre as 32 lanes da própria onda sem barreira de CTA.
 *
 * @return void
 * @llmdoc Impede reordenação do compilador em escopo `wavefront` (`__builtin_amdgcn_wave_barrier`).
 */
__device__ __forceinline__ void sincronizar_onda_lds_E3() {
  __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "wavefront");
  __builtin_amdgcn_wave_barrier();
}

/** Forma física do programa E3; dimensões incluem preenchimento.
 * @llmdoc K128 é a fatia aritmética, não o K total da projeção. passos_L2=0 é
 *   B residente na memtile ("r" no .e3); >=1 é B sem residência com esse
 *   número de passos de k por objeto da memtile. O leiaute host de A/B/C não
 *   depende de passos_L2 (indice_A e indice_B só usam mc/ma/k/n). */
struct Forma {
  int linhas, reducao, colunas, linhas_C, linhas_A, colunas_unidade;
  int passos_L2 = 0;
};

/** Verifica as restrições físicas de x1bf16/k128.
 * @param forma forma física do programa compilado
 * @return void
 * @throws std::invalid_argument forma inválida
 * @llmdoc Não escolhe parâmetros nem estende aprovação numérica. */
inline void validar_forma(const Forma &forma) {
  if (forma.linhas <= 0 || forma.reducao <= 0 || forma.colunas <= 0 ||
      forma.linhas_C <= 0 || forma.linhas_A <= 0 || forma.colunas_unidade <= 0 ||
      forma.linhas_A % 16 || forma.linhas_C % forma.linhas_A ||
      forma.linhas % (4LL * forma.linhas_C) || forma.reducao % 128 ||
      forma.colunas_unidade % 16 || forma.colunas % (8LL * forma.colunas_unidade) ||
      forma.passos_L2 < 0 || (forma.passos_L2 && forma.reducao % (128LL * forma.passos_L2)))
    throw std::invalid_argument("shape outside the E3 x1bf16/k128 contract");
}

/** Confere o alinhamento do consumo.
 * @param C início do BO
 * @param escalas escalas da faixa NPU
 * @param Y destino FP32 em linha maior
 * @return void
 * @throws std::invalid_argument algum endereço não múltiplo de 16 bytes
 * @llmdoc Lifetime, capacidades e visibilidade continuam com o chamador. */
inline void validar_consumo(const void *C, const void *escalas, const void *Y) {
  const auto alinhado = [](const void *p) { return p && reinterpret_cast<uintptr_t>(p) % 16 == 0; };
  if (!alinhado(C) || !alinhado(escalas) || !alinhado(Y))
    throw std::invalid_argument("invalid Y range, alignment or step");
}

/** Índice do bloco de nove bytes de A sem o eixo byte.
 * @param linha linha física de X
 * @param grupo_K grupo de oito valores de K
 * @param forma forma validada
 * @return índice do bloco bfp16ebs8
 * @llmdoc Eixos: faixa,passoK,sub,faixa16,p8,meia,linha8. */
__host__ __device__ inline size_t indice_A(int linha, int grupo_K, const Forma &forma) {
  const int dentro_C = linha % forma.linhas_C;
  const int dentro_A = dentro_C % forma.linhas_A;
  size_t indice = linha / forma.linhas_C;
  indice = indice * (forma.reducao / 128) + grupo_K / 16;
  indice = indice * (forma.linhas_C / forma.linhas_A) + dentro_C / forma.linhas_A;
  indice = indice * (forma.linhas_A / 16) + dentro_A / 16;
  indice = indice * 16 + grupo_K % 16;
  indice = indice * 2 + (dentro_A % 16) / 8;
  return indice * 8 + dentro_A % 8;
}

/**
 * Quantiza sem perda estrutural uma submatriz BF16 `[16, 32]` (`2` pacotes `uint4` por lane) em `lds_onda` (`576 B`
 * exclusivos da onda) e transmite `9` linhas de cache completas de `64 B` (`36 × 16 B`) em `A_dst`.
 *
 * @param X base da matriz BF16 de entrada
 * @param passo_x passo em elementos BF16 entre linhas consecutivas de `X`
 * @param m_real quantidade de linhas válidas em `X` (`linhas >= m_real` são zeradas)
 * @param A_dst base do BO `bfp16ebs8` mapeado na GPU
 * @param forma forma física validada do artefato E3 (`forma.reducao % 128 == 0`, `forma.linhas % 16 == 0`)
 * @param b_ini primeiro bloco de `16` linhas (`0` no bloco inteiro)
 * @param b_lim limite exclusivo de blocos de `16` linhas (`forma.linhas / 16` no bloco inteiro)
 * @param lds_onda fatia exclusiva `[576]` bytes de LDS pertencente à onda corrente (`threadIdx.x >> 5`)
 * @return uint32_t máscara de erro local da lane (`bit 0` = NaN/Inf, `bit 1` = expoente 255)
 * @llmdoc Cada onda de `32` lanes opera de forma 100% independente (`0` `__syncthreads()` no laço, `0 B` de `lds_x`),
 *   pré-carregando os `2 × uint4` do próximo bloco `(b0, qk32)` em registradores enquanto emite `36` escritas
 *   não-temporais `VecU4` alinhadas a `64 B` (`576 = 9 × 64 B`) sobre o Infinity Fabric.
 */
__device__ __forceinline__ uint32_t codificar_faixa_X_onda576_E3(
    const uint16_t *X, uint32_t passo_x, uint32_t m_real, uint8_t *A_dst, const Forma &forma,
    uint32_t b_ini, uint32_t b_lim, uint8_t *lds_onda) {
  typedef uint32_t VecU4 __attribute__((ext_vector_type(4)));
  constexpr uint32_t ONDAS_CTA = 8u;
  const uint32_t onda = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t tl0 = lane >> 2;
  const uint32_t tl1 = 8u + tl0;
  const uint32_t g_sub = lane & 3u;

  const size_t quads_k32 = static_cast<size_t>(forma.reducao / 32);
  const size_t blocos_m16 = (b_lim > b_ini) ? static_cast<size_t>(b_lim - b_ini) : 0u;
  const size_t total_chunks = blocos_m16 * quads_k32;
  const size_t passo_chunks = static_cast<size_t>(gridDim.x) * ONDAS_CTA;
  const size_t chunk_ini = static_cast<size_t>(blockIdx.x) * ONDAS_CTA + onda;

  auto carregar_par_x = [&](size_t chunk, uint4 &p0, uint4 &p1, uint32_t &b0_out, uint32_t &gk0_out)
      __attribute__((always_inline)) {
    const uint32_t b0 = b_ini + static_cast<uint32_t>(chunk / quads_k32);
    const uint32_t gk0 = static_cast<uint32_t>(chunk % quads_k32) * 4u;
    b0_out = b0;
    gk0_out = gk0;
    const uint32_t r0 = (b0 << 4) + tl0;
    const uint32_t r1 = (b0 << 4) + tl1;
    const size_t col = static_cast<size_t>(gk0 + g_sub) * 8u;
    p0 = (r0 < m_real)
        ? *reinterpret_cast<const uint4 *>(X + static_cast<size_t>(r0) * static_cast<size_t>(passo_x) + col)
        : make_uint4(0u, 0u, 0u, 0u);
    p1 = (r1 < m_real)
        ? *reinterpret_cast<const uint4 *>(X + static_cast<size_t>(r1) * static_cast<size_t>(passo_x) + col)
        : make_uint4(0u, 0u, 0u, 0u);
  };

  auto quantizar_um = [&](const uint4 &pacote, bool linha_valida, uint8_t *slot_lds, uint32_t &erro_acc)
      __attribute__((always_inline)) {
    if (!linha_valida) {
      #pragma unroll
      for (int i = 0; i < 9; ++i) slot_lds[i] = 0u;
      return;
    }
    const uint16_t valores[8] = {
        static_cast<uint16_t>(pacote.x), static_cast<uint16_t>(pacote.x >> 16),
        static_cast<uint16_t>(pacote.y), static_cast<uint16_t>(pacote.y >> 16),
        static_cast<uint16_t>(pacote.z), static_cast<uint16_t>(pacote.z >> 16),
        static_cast<uint16_t>(pacote.w), static_cast<uint16_t>(pacote.w >> 16),
    };
    unsigned expoente = 0u;
    bool invalido = false;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const unsigned atual = (valores[e] >> 7) & 255u;
      invalido = invalido || (atual == 255u);
      expoente = expoente > atual ? expoente : atual;
    }
    if (invalido) {
      erro_acc |= 1u;
      #pragma unroll
      for (int i = 0; i < 9; ++i) slot_lds[i] = 0u;
      return;
    }
    bool transporte = false;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      transporte = transporte || (mantissa_BF16(valores[e], expoente) > 127);
    }
    if (transporte && ++expoente == 255u) {
      erro_acc |= 2u;
      #pragma unroll
      for (int i = 0; i < 9; ++i) slot_lds[i] = 0u;
      return;
    }
    slot_lds[0] = static_cast<uint8_t>(expoente);
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int m = mantissa_BF16(valores[e], expoente);
      const int lim = m < -128 ? -128 : (m > 127 ? 127 : m);
      slot_lds[e + 1] = static_cast<uint8_t>(static_cast<int8_t>(lim));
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
    quantizar_um(p0_cur, (base_r + tl0) < m_real, &lds_onda[(g_sub * 16u + tl0) * 9u], erro_local);
    quantizar_um(p1_cur, (base_r + tl1) < m_real, &lds_onda[(g_sub * 16u + tl1) * 9u], erro_local);
    sincronizar_onda_lds_E3();

    auto *dst_u4 = reinterpret_cast<VecU4 *>(
        A_dst + indice_A(static_cast<int>(base_r), static_cast<int>(gk0_cur), forma) * 9u);
    const auto *src_u4 = reinterpret_cast<const VecU4 *>(lds_onda);
    __builtin_nontemporal_store(src_u4[lane], &dst_u4[lane]);
    if (lane < 4u) {
      __builtin_nontemporal_store(src_u4[32u + lane], &dst_u4[32u + lane]);
    }
    sincronizar_onda_lds_E3();

    p0_cur = p0_prox;
    p1_cur = p1_prox;
    b0_cur = b0_prox;
    gk0_cur = gk0_prox;
  }
  return erro_local;
}

/** Prepara pesos INT8 reais de uma faixa de canais em B do E3.
 * @param pesos bancoINT8 da camada em ordem natural, uma linha a cada passo_linha_int8(K) bytes
 * @param B BO B do programa E3
 * @param forma forma física previamente validada
 * @return void
 * @llmdoc Cada grupo usa o expoente compartilhado da codificação host
 *   existente; INT8 estende exatamente a BF16. EscalasF32 por canal ficam no
 *   epílogo, não em B. A faixa NPU começa em DESL_CANAL_NPU_E3 e enche as colunas físicas. */
__global__ void preparar_B_W8_E3(const int8_t *pesos, uint8_t *B, Forma forma) {
  const size_t total = static_cast<size_t>(forma.colunas) * (forma.reducao / 8);
  const size_t passo_peso = leiaute_densas::passo_linha_int8(static_cast<uint64_t>(forma.reducao));
  const bool eh_p6b = int8_6b_patch_lossless::eh_banco_int8_6b_patch(pesos);
  int8_6b_patch_lossless::VisaoInt8Fixo6bPatch visao_p6b{};
  if (eh_p6b) visao_p6b = int8_6b_patch_lossless::abrir_visao_int8_6b_patch(pesos);
  for (size_t grupo = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
       grupo < total; grupo += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int coluna = static_cast<int>(grupo / (forma.reducao / 8));
    const int grupo_K = static_cast<int>(grupo % (forma.reducao / 8));
    int8_t linha[8];
    int8_6b_patch_lossless::ler_oito_hibrido_int8_6b_patch(
        pesos, eh_p6b, visao_p6b, passo_peso,
        static_cast<size_t>(DESL_CANAL_NPU_E3 + coluna),
        static_cast<size_t>(grupo_K) * 8u, linha);
    uint16_t valores[8];
    unsigned expoente = 0;
    for (int elemento = 0; elemento < 8; ++elemento) {
      const float valor = static_cast<float>(linha[elemento]);
      valores[elemento] = static_cast<uint16_t>(__float_as_uint(valor) >> 16);
      const unsigned atual = (valores[elemento] >> 7) & 255u;
      expoente = expoente > atual ? expoente : atual;
    }
    uint8_t *destino = B + indice_B(coluna, grupo_K, forma.reducao, forma.colunas_unidade) * 9;
    destino[0] = static_cast<uint8_t>(expoente);
    for (int elemento = 0; elemento < 8; ++elemento)
      destino[elemento + 1] = static_cast<uint8_t>(static_cast<int8_t>(mantissa_BF16(valores[elemento], expoente)));
  }
}

/** Quantiza X real e escreve A diretamente no BO mapeado.
 * @param X matriz BF16 [M][K]
 * @param A BO com M*K*9/8 bytes
 * @param erros estado previamente zerado
 * @param forma forma validada
 * @return void
 * @llmdoc Um item codifica oito valores. Erros: bit0 NaN/Inf, bit1 expoente255.
 *   Esperar, verificar erros e estabelecer visibilidade antes do DMA. */
__global__ __launch_bounds__(256) void preparar_X_x1BF16_E3(const uint16_t *X, uint8_t *A, unsigned *erros, Forma forma) {
  const size_t grupos_k = static_cast<size_t>(forma.reducao / 8);
  const size_t total = static_cast<size_t>(forma.linhas) * grupos_k;
  const bool alinhado16 = (reinterpret_cast<uintptr_t>(X) & 15u) == 0u;
  uint32_t erro_local = 0u;
  for (size_t grupo = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
       grupo < total; grupo += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int linha = static_cast<int>(grupo / grupos_k);
    const int grupo_K = static_cast<int>(grupo % grupos_k);
    const uint16_t *ptr_x = X + static_cast<size_t>(linha) * forma.reducao + static_cast<size_t>(grupo_K) * 8u;
    uint16_t valores[8];
    if (alinhado16) {
      const uint4 p = *reinterpret_cast<const uint4 *>(ptr_x);
      valores[0] = static_cast<uint16_t>(p.x);
      valores[1] = static_cast<uint16_t>(p.x >> 16);
      valores[2] = static_cast<uint16_t>(p.y);
      valores[3] = static_cast<uint16_t>(p.y >> 16);
      valores[4] = static_cast<uint16_t>(p.z);
      valores[5] = static_cast<uint16_t>(p.z >> 16);
      valores[6] = static_cast<uint16_t>(p.w);
      valores[7] = static_cast<uint16_t>(p.w >> 16);
    } else {
      #pragma unroll
      for (int elemento = 0; elemento < 8; ++elemento) valores[elemento] = ptr_x[elemento];
    }
    unsigned expoente = 0;
    bool invalido = false;
    #pragma unroll
    for (int elemento = 0; elemento < 8; ++elemento) {
      const unsigned atual = (valores[elemento] >> 7) & 255u;
      invalido = invalido || atual == 255u;
      expoente = expoente > atual ? expoente : atual;
    }
    if (invalido) { erro_local |= 1u; continue; }
    bool transporte = false;
    #pragma unroll
    for (int elemento = 0; elemento < 8; ++elemento)
      transporte = transporte || mantissa_BF16(valores[elemento], expoente) > 127;
    if (transporte && ++expoente == 255u) { erro_local |= 2u; continue; }
    uint8_t *destino = A + indice_A(linha, grupo_K, forma) * 9;
    destino[0] = static_cast<uint8_t>(expoente);
    #pragma unroll
    for (int elemento = 0; elemento < 8; ++elemento) {
      const int mantissa = mantissa_BF16(valores[elemento], expoente);
      const int limitada = mantissa < -128 ? -128 : (mantissa > 127 ? 127 : mantissa);
      destino[elemento + 1] = static_cast<uint8_t>(static_cast<int8_t>(limitada));
    }
  }
  if (erro_local) atomicOr(erros, erro_local);
}

/** Consome C bruto 8x8 do BO e escreve a faixa NPU de Y em FP32 linear (linha maior).
 * @param C BO após o protocolo de visibilidade (registro fino hipHostRegisterMapped), alinhado a 16 bytes
 * @param escalas escala INT8 por coluna NPU, alinhada a 16 bytes
 * @param Y destino FP32 [M][N_TOTAL_ENTRADA_E3], alinhado a 16 bytes
 * @return void
 * @llmdoc Cada elemento recebe C*escala exatamente em FP32, sem cópia de C ou soma atômica. */
__global__ void consumir_Y_escalado_E3(const uint16_t *C, const float *escalas, float *Y) {
  constexpr int GRUPOS = N_FAIXA_NPU_E3 / 8;
  constexpr size_t TOTAL = static_cast<size_t>(LINHAS_BLOCO_E3) * GRUPOS;
  for (size_t item = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
       item < TOTAL; item += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int linha = static_cast<int>(item / GRUPOS);
    const int grupo = static_cast<int>(item % GRUPOS);
    const size_t bloco = static_cast<size_t>(linha / 8) * GRUPOS + grupo;
    float valores[8];
    desempacotar_C_u4_em_f32(*reinterpret_cast<const uint4 *>(C + bloco * 64 + (linha % 8) * 8), valores);
    const auto *e = reinterpret_cast<const float4 *>(escalas + grupo * 8);
    auto *destino = reinterpret_cast<float4 *>(
        Y + static_cast<size_t>(linha) * N_TOTAL_ENTRADA_E3 + DESL_CANAL_NPU_E3 + grupo * 8);
    const float4 e0 = e[0], e1 = e[1];
    destino[0] = make_float4(valores[0] * e0.x, valores[1] * e0.y, valores[2] * e0.z, valores[3] * e0.w);
    destino[1] = make_float4(valores[4] * e1.x, valores[5] * e1.y, valores[6] * e1.z, valores[7] * e1.w);
  }
}

/**
 * Consome C bruto 8x8 do BO XRT e publica a faixa NPU de Y diretamente no leiaute `F32_GDN_BLOCADA`
 * (`[token/16][canal][token%2][(token%16)/2]`), preservando `recorrer_gdn_bloco_blocado` e a saída sobreposta.
 *
 * @param C BO após `FROM_DEVICE`, alinhado a 16 bytes
 * @param escalas escala F32 por canal da faixa NPU (`DESL_CANAL_NPU_E3`), alinhada a 16 bytes
 * @param Y destino FP32 blocado (`LINHAS_BLOCO_E3 * N_TOTAL_ENTRADA_E3`), alinhado a 16 bytes
 * @return void
 * @llmdoc Cada grupo de 16 lanes (meia wave32) lê dois blocos 8x8 verticais de C (`16 tokens × 8 canais`) via cargas
 *   coalescidas de 16 B (`uint4`), aplica a escala F32 exata, transpõe em `8,5 KiB` de LDS sem conflito de bancos
 *   (`lds[16][8][17]`) e grava 128 floats contíguos (`2 × 256 B` em `float4` coalescidos) em `Y`.
 */
__global__ __launch_bounds__(256) void consumir_Y_escalado_blocado_E3(const uint16_t *C, const float *escalas, float *Y) {
  constexpr int GRUPOS_CANAIS = N_FAIXA_NPU_E3 / 8;
  constexpr int BLOCOS_M16 = LINHAS_BLOCO_E3 / 16;
  constexpr size_t TOTAL_TILES = static_cast<size_t>(BLOCOS_M16) * GRUPOS_CANAIS;
  constexpr size_t TILES_POR_CTA = 256 / 16;
  __shared__ float lds[TILES_POR_CTA][8][17];

  const uint32_t grupo_cta = threadIdx.x >> 4;
  const uint32_t tid_local = threadIdx.x & 15u;
  const uint32_t j_out = tid_local >> 2;
  const uint32_t off_out = (tid_local & 3u) << 2;

  for (size_t base_tile = static_cast<size_t>(blockIdx.x) * TILES_POR_CTA;
       base_tile < TOTAL_TILES;
       base_tile += static_cast<size_t>(gridDim.x) * TILES_POR_CTA) {
    const size_t tile = base_tile + grupo_cta;
    if (tile < TOTAL_TILES) {
      const int b = static_cast<int>(tile / GRUPOS_CANAIS);
      const int grupo = static_cast<int>(tile % GRUPOS_CANAIS);
      const size_t bloco_c = static_cast<size_t>(2 * b + static_cast<int>(tid_local >> 3)) * GRUPOS_CANAIS + grupo;
      float valores[8];
      desempacotar_C_u4_em_f32(*reinterpret_cast<const uint4 *>(C + bloco_c * 64 + (tid_local & 7u) * 8u), valores);
      const auto *e = reinterpret_cast<const float4 *>(escalas + grupo * 8);
      const float4 e0 = e[0], e1 = e[1];
      const uint32_t pos_t16 = ((tid_local & 1u) << 3) | (tid_local >> 1);
      lds[grupo_cta][0][pos_t16] = valores[0] * e0.x;
      lds[grupo_cta][1][pos_t16] = valores[1] * e0.y;
      lds[grupo_cta][2][pos_t16] = valores[2] * e0.z;
      lds[grupo_cta][3][pos_t16] = valores[3] * e0.w;
      lds[grupo_cta][4][pos_t16] = valores[4] * e1.x;
      lds[grupo_cta][5][pos_t16] = valores[5] * e1.y;
      lds[grupo_cta][6][pos_t16] = valores[6] * e1.z;
      lds[grupo_cta][7][pos_t16] = valores[7] * e1.w;
    }
    __syncthreads();
    if (tile < TOTAL_TILES) {
      const int b = static_cast<int>(tile / GRUPOS_CANAIS);
      const int grupo = static_cast<int>(tile % GRUPOS_CANAIS);
      auto *destino = reinterpret_cast<float4 *>(
          Y + (static_cast<size_t>(b) * N_TOTAL_ENTRADA_E3 + DESL_CANAL_NPU_E3 + grupo * 8) * 16);
      const float *p0 = &lds[grupo_cta][j_out][off_out];
      const float *p1 = &lds[grupo_cta][4u + j_out][off_out];
      destino[tid_local] = make_float4(p0[0], p0[1], p0[2], p0[3]);
      destino[16u + tid_local] = make_float4(p1[0], p1[1], p1[2], p1[3]);
    }
    __syncthreads();
  }
}
} // namespace cadeia_NPU_E3
