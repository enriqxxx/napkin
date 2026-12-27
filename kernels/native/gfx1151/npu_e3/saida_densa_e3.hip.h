/**
 * Pipeline zero-drain na NPU XDNA 2 para as projeções densas de saída (`out_proj` GDN + `o_proj` QSA,
 * `[M=2048, K=SAIDA_MISTURADOR, N=2048]`) sobrepostas entre sub-blocos no prefill sobre o `xclbin` universal
 * MemTile-residente `_lr_urtp` (`26,05 TOPS`, `1×` leitura de DRAM, `0,00 ms` de troca de PDI).
 *
 * Responsabilidades:
 * - decompor `K = SAIDA_MISTURADOR` sem perda (`δ_W = 0`) em `METADES_K_SAIDA_DENSA_E3` fatias `K = 2048` residentes em
 *   MemTile (`2 × 2048` no `Qwen4-35B-A3B` e `3 × 2048` no `Qwen3.8-Flash-Next`), pré-formatando na montagem da sessão
 *   E3 BOs `host_only` `[2048, 2048]` (`4,5 MiB` cada, `0 B` de VRAM retida), cujo prefixo `[0, 2,25 MiB)` também
 *   alimenta diretamente a forma parcial de `1024` canais (`indice_B` tem `coluna / 128` como eixo externo);
 * - quantizar `atencao` (`[m_real, K_SAIDA_DENSA_E3]` BF16) num único lançamento 2D (`A_out[0..METADES-1][slot]`) logo
 *   após a recorrência GDN/QSA do sub-bloco `k`, liberando `atencao` imediatamente para `k + 1` enquanto a NPU calcula
 *   as fatias `K = 2048` de `out_proj(k)` / `o_proj(k)` em pipeline contínuo 2-profundo;
 * - aguardar `seq_c_pronto` na GPU na Fase 2B (antes de `HCMoE(k)`), somar `C_out[0..METADES-1]` em registradores FP32
 *   com leituras coalescidas de `512 B` por onda no Infinity Fabric e gravar linhas coalescidas de `128 B` em
 *   `saidaN[k]`.
 *
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc Compilado exclusivamente no Windows (`_WIN32`), compartilhando o `.xclbin` universal MemTile-residente
 *   `_lr_urtp` de 8 colunas (`0,00 ms` de troca de PDI) com `in_proj` e `shared_gate_up`. Qualquer falha de
 *   quantização, `wait2`, `ERT` ou prazo sinaliza `moe_grande::SAIDA_DENSA_NPU_FALHOU` no latch de erro verificado em
 *   `moe_grande::concluir`.
 */
#pragma once
#ifndef _WIN32
#error "saida_densa_e3 requires native Windows with XRT"
#endif

#include "denso_lookahead_e3.hip.h"
#include <cstddef>
#include <cstdint>
#include <string>

namespace cadeia_NPU_E3 {

/** @llmdoc Capacidade do anel coerente de saída (`16 × 2048 = 32768` tokens por chamada M8B sem reuso intra-camada). */
inline constexpr uint32_t SLOTS_ANEL_SAIDA_DENSA_E3 = 16u;

/** @llmdoc Redução `K` total de `out_proj` GDN e `o_proj` QSA (`4096` no `Qwen4-35B-A3B`, `6144` no `Qwen3.8-Flash-Next`). */
inline constexpr int K_SAIDA_DENSA_E3 = int(dimensoes_modelo::SAIDA_MISTURADOR);

/** @llmdoc Redução `K = 2048` fixa de cada fatia MemTile-residente (`288 KiB` em MemTile, compatível com `Qwen4` e `Flash-Next`). */
inline constexpr int K_METADE_SAIDA_DENSA_E3 = 2048;

/** @llmdoc Quantidade de fatias `K = 2048` que compõem `K_SAIDA_DENSA_E3` (`2` no `Qwen4-35B-A3B`, `3` no `Qwen3.8-Flash-Next`). */
inline constexpr uint32_t METADES_K_SAIDA_DENSA_E3 =
    (K_SAIDA_DENSA_E3 > 0 && (K_SAIDA_DENSA_E3 % K_METADE_SAIDA_DENSA_E3 == 0))
        ? uint32_t(K_SAIDA_DENSA_E3 / K_METADE_SAIDA_DENSA_E3)
        : 2u;

/** @llmdoc Máximo de canais `N` múltiplos de `1024` cedidos à NPU em `out_proj / o_proj` (`2048` no `Qwen4` e no `Flash-Next`). */
inline constexpr int N_SAIDA_TOTAL_E3 = (int(dimensoes_modelo::OCULTO) / 1024) * 1024;

/** @llmdoc Metade de canais `N` (`1024`) na divisão parcial NPU + GPU. */
inline constexpr int N_SAIDA_METADE_E3 = 1024;

/** @llmdoc Verdadeiro nos modelos cuja geometria de saída suporta o pipeline zero-drain `_lr_urtp` (`Qwen4` e `Flash-Next`). */
inline constexpr bool MODELO_SUPORTA_SAIDA_DENSA_E3 =
    (propriedades_modelo::ENTRADAS_MXFP4_SELETIVO || propriedades_modelo::ENTRADAS_MXFP4) &&
    (K_SAIDA_DENSA_E3 == int(METADES_K_SAIDA_DENSA_E3) * K_METADE_SAIDA_DENSA_E3) &&
    (METADES_K_SAIDA_DENSA_E3 == 2u || METADES_K_SAIDA_DENSA_E3 == 3u) &&
    (N_SAIDA_TOTAL_E3 == 2048);

/** Política de repartição de `out_proj` GDN / `o_proj` QSA por sub-bloco `k` entre NPU XDNA 2 e GPU `gfx1151`. */
enum class ModoSaidaDensaE3 : uint8_t {
  DESLIGADO = 0,
  PARCIAL = 1,    ///< `1024` canais (`50%`) na NPU + restante na GPU em `k = 0 .. S - 1`
  HIBRIDO = 2,    ///< `2048` canais dentro de cada onda e `1024` canais nas fronteiras de onda (`k = S - 1` e `k = S/2 - 1` quando `S >= 4`)
  MISTO = 3,      ///< `2048` canais (`100%`) em `k = 0 .. S - 2` e `1024` canais (`50%`) na borda `k = S - 1`
  ANTECIPADO = 4, ///< `2048` canais (`100%`) em `k = 0 .. S - 2` e `0` canais (`100%` GPU) na borda `k = S - 1`
  TOTAL = 5,      ///< `2048` canais (`100%`) na NPU em todos os sub-blocos `k = 0 .. S - 1`
  ADAPTATIVO = 6, ///< `MISTO` (`2048, 1024`) em `S = 2` quando `OCULTO == 2048`, e `TOTAL` (`2048`) em `S >= 3` ou `OCULTO > 2048`
};

/** Nome do artefato `.e3` universal MemTile-residente `_lr_urtp` da entrada densa (`M=2048, K=2048, N=4096`). */
inline std::string nome_metadados_entrada_urtp_E3() {
  return "densa_M" + std::to_string(LINHAS_BLOCO_E3) + "_K" + std::to_string(K_ENTRADA_E3) +
         "_N" + std::to_string(N_FAIXA_NPU_E3) + "_lr_urtp.e3";
}

/** Nome do artefato `.e3` universal MemTile-residente `_lr_urtp` da saída parcial (`M=2048, K=2048, N=1024`). */
inline std::string nome_metadados_saida_metade_urtp_E3() {
  return "densa_M" + std::to_string(LINHAS_BLOCO_E3) + "_K" + std::to_string(K_METADE_SAIDA_DENSA_E3) +
         "_N" + std::to_string(N_SAIDA_METADE_E3) + "_lr_urtp.e3";
}

/** Nome do artefato `.e3` universal MemTile-residente `_lr_urtp` da saída integral (`M=2048, K=2048, N=2048`). */
inline std::string nome_metadados_saida_total_urtp_E3() {
  return "densa_M" + std::to_string(LINHAS_BLOCO_E3) + "_K" + std::to_string(K_METADE_SAIDA_DENSA_E3) +
         "_N" + std::to_string(N_SAIDA_TOTAL_E3) + "_lr_urtp.e3";
}

/** Confere a forma de uma metade MemTile-residente de saída densa contra `(LINHAS_BLOCO_E3, 2048, n_esp)`. */
inline void exigir_forma_saida_E3(const Forma &forma, int n_esp, const std::string &nome) {
  if (forma.linhas == LINHAS_BLOCO_E3 && forma.reducao == K_METADE_SAIDA_DENSA_E3 && forma.colunas == n_esp) return;
  throw ErroIntegracao("mismatch between output E3 artifact and dimensoes_modelo: expected=" + nome +
                       ", obtained=(M=" + std::to_string(forma.linhas) + ",K=" + std::to_string(forma.reducao) +
                       ",N=" + std::to_string(forma.colunas) + ")");
}

/**
 * Escolhe quantos canais (`0`, `1024` ou `2048`) de `out_proj` / `o_proj` o sub-bloco `k` cede à NPU XDNA 2.
 *
 * @param modo política ativa de saída densa
 * @param eh_qsa verdadeiro em camada QSA (`o_proj`), falso em camada GDN (`out_proj`); reservado pela interface comum
 * @param k índice do sub-bloco elegível (`0 .. subblocos_elegiveis - 1`)
 * @param subblocos_elegiveis quantidade de sub-blocos elegíveis (`m >= 1024`) na chamada
 * @return uint32_t `0`, `1024` ou `2048` canais calculados pela NPU
 */
constexpr uint32_t canais_saida_densa_E3(
    ModoSaidaDensaE3 modo, bool eh_qsa, uint32_t k, uint32_t subblocos_elegiveis) noexcept {
  (void)eh_qsa;
  if (modo == ModoSaidaDensaE3::DESLIGADO || subblocos_elegiveis < 2u || k >= subblocos_elegiveis)
    return 0u;
  switch (modo) {
    case ModoSaidaDensaE3::PARCIAL:
      return uint32_t(N_SAIDA_METADE_E3);
    case ModoSaidaDensaE3::HIBRIDO: {
      const uint32_t corte = subblocos_elegiveis / 2u;
      const bool borda_onda = (k + 1u == subblocos_elegiveis) ||
          (subblocos_elegiveis >= 4u && k + 1u == corte);
      return borda_onda ? uint32_t(N_SAIDA_METADE_E3) : uint32_t(N_SAIDA_TOTAL_E3);
    }
    case ModoSaidaDensaE3::MISTO:
      return (k + 1u < subblocos_elegiveis) ? uint32_t(N_SAIDA_TOTAL_E3) : uint32_t(N_SAIDA_METADE_E3);
    case ModoSaidaDensaE3::ANTECIPADO:
      return (k + 1u < subblocos_elegiveis) ? uint32_t(N_SAIDA_TOTAL_E3) : 0u;
    case ModoSaidaDensaE3::TOTAL:
      return uint32_t(N_SAIDA_TOTAL_E3);
    case ModoSaidaDensaE3::ADAPTATIVO:
      if constexpr (int(dimensoes_modelo::OCULTO) > N_SAIDA_TOTAL_E3) {
        return uint32_t(N_SAIDA_TOTAL_E3);
      }
      if (subblocos_elegiveis <= 2u) {
        return (k + 1u < subblocos_elegiveis) ? uint32_t(N_SAIDA_TOTAL_E3) : uint32_t(N_SAIDA_METADE_E3);
      }
      return uint32_t(N_SAIDA_TOTAL_E3);
    default:
      return 0u;
  }
}

/** Bytes totais dos BOs XRT do pipeline de saída densa (`2 × 16` slots `A`, `2 × 16` slots `C` e `40 × 2` bancos `B`). */
inline size_t bytes_BO_saida_densa_E3(const Forma &forma_metade_k_total) {
  const auto arredondar = [](size_t bytes) { return ((bytes + 65535u) / 65536u) * 65536u; };
  const size_t cap_A =
      arredondar(static_cast<size_t>(forma_metade_k_total.linhas) * forma_metade_k_total.reducao / 8u * 9u);
  const size_t cap_B =
      arredondar(static_cast<size_t>(forma_metade_k_total.colunas) * forma_metade_k_total.reducao / 8u * 9u);
  const size_t cap_C =
      arredondar(static_cast<size_t>(forma_metade_k_total.linhas) * forma_metade_k_total.colunas * 2u);
  return size_t(METADES_K_SAIDA_DENSA_E3) *
         (size_t(SLOTS_ANEL_SAIDA_DENSA_E3) * (cap_A + cap_C) + size_t(dimensoes_modelo::CAMADAS) * cap_B);
}

/** Ponteiros GPU imutáveis de `gdn.out_proj` ou `qsa.o_proj` de uma camada para pré-formatação na montagem E3. */
struct EntradaCamadaSaidaDensaMontagemE3 {
  uint32_t camada = 0;
  bool eh_qsa = false;
  const uint8_t *peso_mxfp4 = nullptr;  ///< banco `U8_MXFP4_DENSA` (`[2048, 2048]`, nulo quando INT8)
  const uint8_t *escala_e8m0 = nullptr; ///< banco `E8M0_DENSA` (`[2048, 128]`, nulo quando INT8)
  const int8_t *peso_int8 = nullptr;    ///< banco `I8` (`[2048, 4096]`, nulo quando MXFP4)
};

/** Item de trabalho de saída densa enfileirado na fila FIFO zero-drain unificada do trabalhador NPU. */
struct ItemFilaSaidaDensaE3 {
  uint32_t camada = 0;
  uint32_t canais_npu = 0; ///< `1024` ou `2048`
  uint32_t slot = 0;
  uint64_t seq = 0;
};

/**
 * Formata sem perda (`δ_W = 0`) uma metade `K` (`[desl_k, desl_k + forma.reducao)`) de banco INT8 `[2048, k_fonte]`
 * em `bfp16ebs8` na ordem física `indice_B` da NPU E3.
 *
 * @param pesos banco INT8 de origem com passo `leiaute_densas::passo_linha_int8(k_fonte)`
 * @param B_out destino `bfp16ebs8` da metade `K`
 * @param desl_k coluna inicial `K` na matriz de origem (`0` ou `2048`)
 * @param k_fonte largura `K` total da matriz de origem (`4096`)
 * @param forma forma validada da metade (`M=2048, K=2048, N=2048`)
 */
__global__ __launch_bounds__(256) inline void preparar_B_saida_W8_metadeK_E3(
    const int8_t *pesos, uint8_t *B_out, uint32_t desl_k, uint32_t k_fonte, Forma forma) {
  const size_t grupos_k8 = static_cast<size_t>(forma.reducao / 8);
  const size_t total = static_cast<size_t>(forma.colunas) * grupos_k8;
  const size_t passo_peso = leiaute_densas::passo_linha_int8(static_cast<uint64_t>(k_fonte));
  for (size_t item = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       item < total;
       item += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const uint32_t col = static_cast<uint32_t>(item / grupos_k8);
    const uint32_t gk8 = static_cast<uint32_t>(item % grupos_k8);
    const int8_t *linha = pesos + static_cast<size_t>(col) * passo_peso + static_cast<size_t>(desl_k) +
                          static_cast<size_t>(gk8) * 8u;
    uint16_t valores[8];
    unsigned expoente = 0u;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float v = static_cast<float>(linha[e]);
      const uint16_t bits = static_cast<uint16_t>(__float_as_uint(v) >> 16);
      valores[e] = bits;
      const unsigned exp_e = (bits >> 7) & 255u;
      if (exp_e > expoente) expoente = exp_e;
    }
    uint8_t *destino = B_out + indice_B(static_cast<int>(col), static_cast<int>(gk8),
                                        forma.reducao, forma.colunas_unidade) * 9u;
    destino[0] = static_cast<uint8_t>(expoente);
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      destino[e + 1] = static_cast<uint8_t>(static_cast<int8_t>(mantissa_BF16(valores[e], expoente)));
    }
  }
}

/**
 * Formata sem perda (`δ_W = 0`) uma metade `K` (`[desl_k, desl_k + forma.reducao)`) de banco `U8_MXFP4_DENSA` +
 * `E8M0_DENSA` (`[2048, k_fonte]` ladrilhado em blocos de 16 linhas) em `bfp16ebs8` na ordem física `indice_B`.
 *
 * @param peso_mxfp4 banco `U8_MXFP4_DENSA` de origem (`k_fonte = 4096`)
 * @param escala_e8m0 banco `E8M0_DENSA` de origem (`k_fonte / 32 = 128` grupos por linha)
 * @param B_out destino `bfp16ebs8` da metade `K`
 * @param desl_k coluna inicial `K` na matriz de origem (`0` ou `2048`, múltiplo de `32`)
 * @param k_fonte largura `K` total da matriz de origem (`4096`)
 * @param forma forma validada da metade (`M=2048, K=2048, N=2048`)
 */
__global__ __launch_bounds__(256) inline void preparar_B_saida_MXFP4_metadeK_E3(
    const uint8_t *peso_mxfp4, const uint8_t *escala_e8m0, uint8_t *B_out,
    uint32_t desl_k, uint32_t k_fonte, Forma forma) {
  static constexpr float TABELA_E2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const size_t grupos_k8 = static_cast<size_t>(forma.reducao / 8);
  const size_t grupos_k32_fonte = static_cast<size_t>(k_fonte / 32u);
  const size_t desl_g32 = static_cast<size_t>(desl_k >> 5);
  const size_t passo_ladrilho_fonte = leiaute_densas::passo_ladrilho_mxfp4(static_cast<uint64_t>(k_fonte));
  const size_t total = static_cast<size_t>(forma.colunas) * grupos_k8;

  for (size_t item = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       item < total;
       item += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const uint32_t col = static_cast<uint32_t>(item / grupos_k8);
    const uint32_t gk8 = static_cast<uint32_t>(item % grupos_k8);
    const size_t tile_abs = static_cast<size_t>(col >> 4);
    const size_t l16_abs = static_cast<size_t>(col & 15u);
    const size_t g32_fonte = desl_g32 + static_cast<size_t>(gk8 >> 2);
    const size_t sub4 = static_cast<size_t>(gk8 & 3u) << 2;

    const uint32_t e8m0 = uint32_t(escala_e8m0[(tile_abs * grupos_k32_fonte + g32_fonte) * 16u + l16_abs]);
    const float esc = e8m0 ? __uint_as_float(e8m0 << 23) : __uint_as_float(0x00400000u);
    const uint32_t empacotados = *reinterpret_cast<const uint32_t *>(
        peso_mxfp4 + tile_abs * passo_ladrilho_fonte + g32_fonte * 256u + l16_abs * 16u + sub4);

    uint16_t valores[8];
    unsigned expoente = 0u;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const uint32_t nib = (empacotados >> (4 * e)) & 0xFu;
      const float mag = TABELA_E2M1[nib & 7u];
      const float val = ((nib & 8u) ? -mag : mag) * esc;
      const uint16_t bits = static_cast<uint16_t>(__float_as_uint(val) >> 16);
      valores[e] = bits;
      const unsigned exp_e = (bits >> 7) & 255u;
      if (exp_e > expoente) expoente = exp_e;
    }
    uint8_t *destino = B_out + indice_B(static_cast<int>(col), static_cast<int>(gk8),
                                        forma.reducao, forma.colunas_unidade) * 9u;
    destino[0] = static_cast<uint8_t>(expoente);
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      destino[e + 1] = static_cast<uint8_t>(static_cast<int8_t>(mantissa_BF16(valores[e], expoente)));
    }
  }
}

/**
 * Codifica num lançamento 2D (`gridDim.y = METADES_K_SAIDA_DENSA_E3`, `2` ou `3`) a faixa de ladrilhos `[b_ini, b_fim)`
 * (`16` linhas por ladrilho) das fatias `K = 2048` de `atencao` (`[m_real, K_SAIDA_DENSA_E3]` BF16) nos BOs mapeados
 * `A_dst0`, `A_dst1` e `A_dst2`, publicando `seq_a_pronto` quando todos os `ctas_esperados` CTAs do item concluem.
 *
 * @param X ativação BF16 `[m_real, passo_x]` (`passo_x >= K_SAIDA_DENSA_E3`)
 * @param passo_x passo em elementos BF16 entre linhas de `X`
 * @param m_real linhas válidas do sub-bloco (`768 .. 2048`)
 * @param A_dst0 ponteiro GPU de `A_out[0][slot]` (`K in [0, 2048)`)
 * @param A_dst1 ponteiro GPU de `A_out[1][slot]` (`K in [2048, 4096)`)
 * @param A_dst2 ponteiro GPU de `A_out[2][slot]` (`K in [4096, 6144)` no `Flash-Next`, `nullptr` no `Qwen4`)
 * @param caixa caixa coerente do `slot`
 * @param seq sequência monotônica do item
 * @param forma forma validada de fatia `K = 2048`
 * @param b_ini primeiro bloco de 16 linhas codificado por este lançamento (`0` no modo integral ou 1ª metade)
 * @param b_fim limite exclusivo de blocos de 16 linhas (`0` = `forma.linhas / 16`)
 * @param ctas_esperados total de CTAs que compõem o item completo (`0` = `gridDim.x * gridDim.y`)
 */
__global__ __launch_bounds__(256) inline void preparar_X_saida_dupla_sinalizado_E3(
    const uint16_t *X, uint32_t passo_x, uint32_t m_real,
    uint8_t *A_dst0, uint8_t *A_dst1, uint8_t *A_dst2,
    CaixaSinalLookaheadDensoE3 *caixa, uint64_t seq, Forma forma,
    uint32_t b_ini = 0u, uint32_t b_fim = 0u, uint32_t ctas_esperados = 0u) {
  constexpr uint32_t GRUPOS_CTA = 16u;
  __shared__ alignas(16) uint8_t lds_a[GRUPOS_CTA][144];
  __shared__ uint32_t lds_erro;
  if (threadIdx.x == 0u) lds_erro = 0u;
  __syncthreads();

  const uint32_t metade_k = blockIdx.y;
  const uint16_t *const X_metade = X + static_cast<size_t>(metade_k) * static_cast<size_t>(K_METADE_SAIDA_DENSA_E3);
  uint8_t *const A_dst = (metade_k == 0u) ? A_dst0 : ((metade_k == 1u) ? A_dst1 : A_dst2);
  const size_t grupos_k = static_cast<size_t>(forma.reducao / 8);
  const uint32_t b_lim = (b_fim == 0u) ? static_cast<uint32_t>(forma.linhas / 16) : b_fim;
  const size_t blocos_m16 = static_cast<size_t>(b_lim - b_ini);
  const size_t total_tiles = blocos_m16 * grupos_k;
  const uint32_t g = threadIdx.x >> 4;
  const uint32_t tl = threadIdx.x & 15u;
  uint32_t erro_local = 0u;

  for (size_t tile_base = static_cast<size_t>(blockIdx.x) * GRUPOS_CTA;
       tile_base < total_tiles;
       tile_base += static_cast<size_t>(gridDim.x) * GRUPOS_CTA) {
    const size_t tile = tile_base + g;
    int b = 0;
    int grupo_K = 0;
    if (tile < total_tiles) {
      b = static_cast<int>(b_ini) + static_cast<int>(tile / grupos_k);
      grupo_K = static_cast<int>(tile % grupos_k);
      const uint32_t linha = static_cast<uint32_t>(16 * b) + tl;
      uint8_t *slot_lds = &lds_a[g][tl * 9u];
      if (linha >= m_real) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) slot_lds[i] = 0u;
      } else {
        const uint4 pacote = *reinterpret_cast<const uint4 *>(
            X_metade + static_cast<size_t>(linha) * static_cast<size_t>(passo_x) + static_cast<size_t>(grupo_K) * 8u);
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
          erro_local |= 1u;
          #pragma unroll
          for (int i = 0; i < 9; ++i) slot_lds[i] = 0u;
        } else {
          bool transporte = false;
          #pragma unroll
          for (int e = 0; e < 8; ++e) {
            transporte = transporte || (mantissa_BF16(valores[e], expoente) > 127);
          }
          if (transporte && ++expoente == 255u) {
            erro_local |= 2u;
            #pragma unroll
            for (int i = 0; i < 9; ++i) slot_lds[i] = 0u;
          } else {
            slot_lds[0] = static_cast<uint8_t>(expoente);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
              const int m = mantissa_BF16(valores[e], expoente);
              const int lim = m < -128 ? -128 : (m > 127 ? 127 : m);
              slot_lds[e + 1] = static_cast<uint8_t>(static_cast<int8_t>(lim));
            }
          }
        }
      }
    }
    __syncthreads();
    if (threadIdx.x < 144u) {
      const int b0 = static_cast<int>(b_ini) + static_cast<int>(tile_base / grupos_k);
      const int gk0 = static_cast<int>(tile_base % grupos_k);
      auto *dst_u4 = reinterpret_cast<uint4 *>(A_dst + indice_A(16 * b0, gk0, forma) * 9u);
      const auto *src_u4 = reinterpret_cast<const uint4 *>(&lds_a[0][0]);
      dst_u4[threadIdx.x] = src_u4[threadIdx.x];
    }
    __syncthreads();
  }

  if (erro_local) atomicOr(&lds_erro, erro_local);
  __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
  __syncthreads();

  if (threadIdx.x == 0u) {
    if (lds_erro) {
      __scoped_atomic_fetch_or(&caixa->erro_preparo, lds_erro, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    }
    const uint32_t alvo_ctas = (ctas_esperados == 0u) ? (gridDim.x * gridDim.y) : ctas_esperados;
    const uint32_t feitos =
        __scoped_atomic_fetch_add(&caixa->ctas_preparo, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_SYSTEM) + 1u;
    if (feitos == alvo_ctas) {
      caixa->ctas_preparo = 0u;
      __scoped_atomic_store_n(&caixa->seq_a_pronto, seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
  }
}

/**
 * Aguarda `seq_c_pronto`, lê `C_0..C_{METADES-1}` (`[2048, canais_npu]` em ladrilhos `8×8` BF16) em transações
 * coalescidas de `512 B` por onda no Infinity Fabric, soma as fatias `K = 2048` em FP32, aplica escala opcional (`1,0`
 * no MXFP4) e publica `[0, canais_npu)` em linha maior coalescida (`128 B` por linha) em `saida_f32`, liberando o slot.
 *
 * @param c_src0 ponteiro GPU de `C_out[0][slot]` (`K in [0, 2048)`)
 * @param c_src1 ponteiro GPU de `C_out[1][slot]` (`K in [2048, 4096)`)
 * @param c_src2 ponteiro GPU de `C_out[2][slot]` (`K in [4096, 6144)` no `Flash-Next`, `nullptr` no `Qwen4`)
 * @param caixa caixa coerente do `slot`
 * @param seq sequência monotônica do item
 * @param m_real linhas válidas do sub-bloco (`1024 .. 2048`)
 * @param canais_npu colunas produzidas pela NPU (`1024` ou `2048`, múltiplo de `32`)
 * @param escala_int8 escalas FP32 por canal quando o peso da camada é INT8, ou `nullptr` quando MXFP4
 * @param saida_f32 destino FP32 `saidaN + linha(k) * OCULTO`
 * @param erro_moe latch de erro `moe_grande`
 * @param prazo_ciclos limite de ciclos `__builtin_readsteadycounter` (`20 s`)
 */
__global__ __launch_bounds__(256) inline void consumir_saida_densa_E3(
    const uint16_t *c_src0, const uint16_t *c_src1, const uint16_t *c_src2,
    CaixaSinalLookaheadDensoE3 *caixa, uint64_t seq,
    uint32_t m_real, uint32_t canais_npu, const float *escala_int8, float *saida_f32,
    uint32_t *erro_moe, uint64_t prazo_ciclos) {
  (void)c_src2;
  constexpr uint32_t ONDAS_CTA = 8u;
  __shared__ float lds[ONDAS_CTA][8][33];
  __shared__ uint32_t lds_ok;

  if (threadIdx.x == 0u) {
    uint32_t ok = 1u;
    if (*erro_moe) {
      ok = 0u;
    } else {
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
        atomicOr(erro_moe, uint32_t(moe_grande::SAIDA_DENSA_NPU_FALHOU));
        ok = 0u;
      }
    }
    lds_ok = ok;
  }
  __syncthreads();

  if (lds_ok) {
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
    const uint32_t grupos_canais = canais_npu >> 3; // 128 ou 256
    const uint32_t quad_grupos = grupos_canais >> 2; // 32 ou 64
    const uint32_t blocos_m8 = (m_real + 7u) >> 3;
    const size_t total_quads = static_cast<size_t>(blocos_m8) * static_cast<size_t>(quad_grupos);
    const uint32_t onda = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g_sub = lane >> 3; // 0..3 (ladrilho 8x8 dentro do quad)
    const uint32_t r_in = lane & 7u;  // 0..7 (linha dentro do ladrilho 8x8)
    const uint32_t r_out = lane >> 2; // 0..7 (linha de escrita)
    const uint32_t c4_out = (lane & 3u) << 3; // 0, 8, 16, 24

    const size_t passo_q = static_cast<size_t>(gridDim.x) * ONDAS_CTA;
    auto carregar_fatias_c = [&](size_t q, uint4 &u0, uint4 &u1, uint4 &u2) __attribute__((always_inline)) {
      const uint32_t b8_c = static_cast<uint32_t>(q / quad_grupos);
      const uint32_t qg_c = static_cast<uint32_t>(q % quad_grupos);
      const size_t off_c =
          (static_cast<size_t>(b8_c) * grupos_canais + static_cast<size_t>(qg_c) * 4u) * 64u +
          static_cast<size_t>(lane) * 8u;
      u0 = *reinterpret_cast<const uint4 *>(c_src0 + off_c);
      u1 = *reinterpret_cast<const uint4 *>(c_src1 + off_c);
      if constexpr (METADES_K_SAIDA_DENSA_E3 >= 3u) {
        u2 = *reinterpret_cast<const uint4 *>(c_src2 + off_c);
      } else {
        (void)u2;
      }
    };
    uint4 raw0_cur = make_uint4(0u, 0u, 0u, 0u), raw1_cur = make_uint4(0u, 0u, 0u, 0u),
          raw2_cur = make_uint4(0u, 0u, 0u, 0u);
    const size_t q0_ini = static_cast<size_t>(blockIdx.x) * ONDAS_CTA + onda;
    if (q0_ini < total_quads) carregar_fatias_c(q0_ini, raw0_cur, raw1_cur, raw2_cur);

    for (size_t base_q = static_cast<size_t>(blockIdx.x) * ONDAS_CTA;
         base_q < total_quads;
         base_q += passo_q) {
      const size_t quad = base_q + onda;
      const size_t quad_prox = quad + passo_q;
      uint4 raw0_prox = make_uint4(0u, 0u, 0u, 0u), raw1_prox = make_uint4(0u, 0u, 0u, 0u),
            raw2_prox = make_uint4(0u, 0u, 0u, 0u);
      if (quad_prox < total_quads) carregar_fatias_c(quad_prox, raw0_prox, raw1_prox, raw2_prox);
      uint32_t b8 = 0u;
      uint32_t qg = 0u;
      if (quad < total_quads) {
        #pragma clang fp contract(off)
        b8 = static_cast<uint32_t>(quad / quad_grupos);
        qg = static_cast<uint32_t>(quad % quad_grupos);
        float vals0[8], vals1[8];
        desempacotar_C_u4_em_f32(raw0_cur, vals0);
        desempacotar_C_u4_em_f32(raw1_cur, vals1);
        float vals[8];
        if constexpr (METADES_K_SAIDA_DENSA_E3 >= 3u) {
          float vals2[8];
          desempacotar_C_u4_em_f32(raw2_cur, vals2);
          #pragma unroll
          for (uint32_t i = 0u; i < 8u; ++i) {
            vals[i] = (vals0[i] + vals1[i]) + vals2[i];
          }
        } else {
          #pragma unroll
          for (uint32_t i = 0u; i < 8u; ++i) {
            vals[i] = vals0[i] + vals1[i];
          }
        }
        const uint32_t col_base = g_sub * 8u;
        if (escala_int8) {
          const auto *e = reinterpret_cast<const float4 *>(escala_int8 + qg * 32u + col_base);
          const float4 e0 = e[0], e1 = e[1];
          vals[0] *= e0.x; vals[1] *= e0.y; vals[2] *= e0.z; vals[3] *= e0.w;
          vals[4] *= e1.x; vals[5] *= e1.y; vals[6] *= e1.z; vals[7] *= e1.w;
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
          lds[onda][r_in][col_base + i] = vals[i];
        }
      }
      raw0_cur = raw0_prox;
      raw1_cur = raw1_prox;
      raw2_cur = raw2_prox;
      __syncthreads();
      if (quad < total_quads) {
        const uint32_t tok = b8 * 8u + r_out;
        if (tok < m_real) {
          const float *src_lds = &lds[onda][r_out][c4_out];
          auto *dst = reinterpret_cast<float4 *>(
              saida_f32 + static_cast<size_t>(tok) * size_t(dimensoes_modelo::OCULTO) +
              static_cast<size_t>(qg) * 32u + c4_out);
          dst[0] = make_float4(src_lds[0], src_lds[1], src_lds[2], src_lds[3]);
          dst[1] = make_float4(src_lds[4], src_lds[5], src_lds[6], src_lds[7]);
        }
      }
      __syncthreads();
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

}  // namespace cadeia_NPU_E3
