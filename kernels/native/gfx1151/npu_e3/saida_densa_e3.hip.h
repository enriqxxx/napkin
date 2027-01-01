/**
 * Pipeline zero-drain na NPU XDNA 2 para as projeções densas de saída (`out_proj` GDN + `o_proj` QSA,
 * `[M=2048, K=SAIDA_MISTURADOR, N=OCULTO]`) sobrepostas entre sub-blocos no prefill sobre o `xclbin` universal
 * MemTile-residente `_lr_urtp` (`26,47 TOPS`, `1×` leitura de DRAM, `0,00 ms` de troca de PDI).
 *
 * Responsabilidades:
 * - decompor `K = SAIDA_MISTURADOR` sem perda (`δ_W = 0`) em `METADES_K_SAIDA_DENSA_E3 = 2` fatias
 *   `K = K_METADE_SAIDA_DENSA_E3` residentes em MemTile (`2 × 2048` no `Qwen4-35B-A3B` e `2 × 3072` no
 *   `Qwen3.8-Flash-Next`), pré-formatando na montagem da sessão E3 BOs `BufferPesoSomenteNPUE3` (`host_only`) via
 *   `RegistroEfemeroCoarseNPU` (`0 B` de VRAM e `0 B` de pin GPU permanente retido), cujo prefixo (`[0, 2,25 MiB)` no
 *   `Qwen4` e `[0, 3,375 MiB)` no `Flash-Next`) também alimenta diretamente a forma parcial de `1024` canais
 *   (`indice_B` tem `coluna / 128` como eixo externo);
 * - quantizar `atencao` (`[m_real, K_SAIDA_DENSA_E3]` BF16) num único lançamento 2D (`A_out[0..1][slot]`) logo
 *   após a recorrência GDN/QSA do sub-bloco `k`, liberando `atencao` imediatamente para `k + 1` enquanto a NPU calcula
 *   as `2` fatias `K = K_METADE_SAIDA_DENSA_E3` de `out_proj(k)` / `o_proj(k)` em pipeline contínuo 2-profundo;
 * - aguardar `seq_c_pronto` na GPU na Fase 2B (antes de `HCMoE(k)`), somar `C_out[0..1]` em registradores FP32
 *   com leituras coalescidas de `512 B` por onda no Infinity Fabric e gravar linhas coalescidas de `128 B` em
 *   `saidaN[k]`.
 *
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc Compartilha o `.xclbin` universal MemTile-residente
 *   `_lr_urtp` de 8 colunas (`0,00 ms` de troca de PDI) com `in_proj`, `shared_expert` e `moe_G8`. Qualquer falha de
 *   quantização, `wait2`, `ERT` ou prazo sinaliza `moe_grande::SAIDA_DENSA_NPU_FALHOU` no latch de erro verificado em
 *   `moe_grande::concluir`.
 */
#pragma once

#include "denso_lookahead_e3.hip.h"
#include "../mxfp4_delta_e8m0.h"
#include "../int8_6b_patch_lossless.h"
#include <cstddef>
#include <cstdint>
#include <string>

namespace cadeia_NPU_E3 {

/** @llmdoc Capacidade máxima de sub-blocos indexáveis por chamada M8B no host (`16 × 2048 = 32768` tokens; slots `>= slots_ativos` não alocam BOs XRT). */
inline constexpr uint32_t SLOTS_ANEL_SAIDA_DENSA_E3 = 16u;

/** @llmdoc Slots `A`/`C` efetivamente montados por padrão no anel coerente `saida_densa` (`16` no `Qwen4` e `12` no `Flash-Next` em `>= 112 GiB`, cobrindo integralmente janelas M8B de `16384` tokens sem colisão inter-camada e meias-ondas de `16384` tokens em `P = 32768` sem wrap-around). */
inline constexpr uint32_t SLOTS_ATIVOS_ANEL_SAIDA_DENSA_E3 =
    propriedades_modelo::FLASH_NEXT ? 12u : 16u;

/** @llmdoc Redução `K` total de `out_proj` GDN e `o_proj` QSA (`4096` no `Qwen4-35B-A3B`, `6144` no `Qwen3.8-Flash-Next`). */
inline constexpr int K_SAIDA_DENSA_E3 = int(dimensoes_modelo::SAIDA_MISTURADOR);

/** @llmdoc Redução `K` de cada fatia MemTile-residente de saída (`3072` = `432 KiB` em MemTile no `Qwen3.8-Flash-Next`, `2048` = `288 KiB` no `Qwen4-35B-A3B`). */
inline constexpr int K_METADE_SAIDA_DENSA_E3 = propriedades_modelo::FLASH_NEXT ? 3072 : 2048;

/** @llmdoc Quantidade de fatias `K = K_METADE_SAIDA_DENSA_E3` que compõem `K_SAIDA_DENSA_E3` (`2` tanto no `Qwen4-35B-A3B` quanto no `Qwen3.8-Flash-Next`). */
inline constexpr uint32_t METADES_K_SAIDA_DENSA_E3 =
    (K_SAIDA_DENSA_E3 > 0 && (K_SAIDA_DENSA_E3 % K_METADE_SAIDA_DENSA_E3 == 0))
        ? uint32_t(K_SAIDA_DENSA_E3 / K_METADE_SAIDA_DENSA_E3)
        : 2u;

/** @llmdoc Canais lógicos `OCULTO` cobertos pelo ramo integral de `out_proj / o_proj` (`2048` no `Qwen4`, `2560` no `Flash-Next`). */
inline constexpr int N_SAIDA_LOGICO_E3 = int(dimensoes_modelo::OCULTO);

/** @llmdoc Colunas físicas `N` múltiplas de `1024` do artefato `.e3` integral de saída (`2048` no `Qwen4`, `3072` com zero-pad no `Flash-Next`). */
inline constexpr int N_SAIDA_TOTAL_E3 = ((int(dimensoes_modelo::OCULTO) + 1023) / 1024) * 1024;

/** @llmdoc Metade de canais `N` (`1024`) na divisão parcial NPU + GPU. */
inline constexpr int N_SAIDA_METADE_E3 = 1024;

/** @llmdoc Verdadeiro nos modelos cuja geometria de saída suporta o pipeline zero-drain `_lr_urtp` (`Qwen4` e `Flash-Next`). */
inline constexpr bool MODELO_SUPORTA_SAIDA_DENSA_E3 =
    (propriedades_modelo::ENTRADAS_MXFP4_SELETIVO || propriedades_modelo::ENTRADAS_MXFP4) &&
    (K_SAIDA_DENSA_E3 == int(METADES_K_SAIDA_DENSA_E3) * K_METADE_SAIDA_DENSA_E3) &&
    (METADES_K_SAIDA_DENSA_E3 == 2u || METADES_K_SAIDA_DENSA_E3 == 3u) &&
    (N_SAIDA_TOTAL_E3 == 2048 || N_SAIDA_TOTAL_E3 == 3072);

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

/** Nome do artefato `.e3` universal MemTile-residente `_lr_urtp` da saída parcial (`M=2048, K=K_METADE_SAIDA_DENSA_E3, N=1024`). */
inline std::string nome_metadados_saida_metade_urtp_E3() {
  return "densa_M" + std::to_string(LINHAS_BLOCO_E3) + "_K" + std::to_string(K_METADE_SAIDA_DENSA_E3) +
         "_N" + std::to_string(N_SAIDA_METADE_E3) + "_lr_urtp.e3";
}

/** Nome do artefato `.e3` universal MemTile-residente `_lr_urtp` da saída integral (`M=2048, K=K_METADE_SAIDA_DENSA_E3, N=N_SAIDA_TOTAL_E3`). */
inline std::string nome_metadados_saida_total_urtp_E3() {
  return "densa_M" + std::to_string(LINHAS_BLOCO_E3) + "_K" + std::to_string(K_METADE_SAIDA_DENSA_E3) +
         "_N" + std::to_string(N_SAIDA_TOTAL_E3) + "_lr_urtp.e3";
}

/** Confere a forma de uma metade MemTile-residente de saída densa contra `(LINHAS_BLOCO_E3, K_METADE_SAIDA_DENSA_E3, n_esp)`. */
inline void exigir_forma_saida_E3(const Forma &forma, int n_esp, const std::string &nome) {
  if (forma.linhas == LINHAS_BLOCO_E3 && forma.reducao == K_METADE_SAIDA_DENSA_E3 && forma.colunas == n_esp) return;
  throw ErroIntegracao("mismatch between output E3 artifact and dimensoes_modelo: expected=" + nome +
                       ", obtained=(M=" + std::to_string(forma.linhas) + ",K=" + std::to_string(forma.reducao) +
                       ",N=" + std::to_string(forma.colunas) + ")");
}

/**
 * Escolhe quantos canais lógicos (`0`, `1024` ou `N_SAIDA_LOGICO_E3`) de `out_proj` / `o_proj` o sub-bloco `k` cede à NPU XDNA 2.
 *
 * @param modo política ativa de saída densa
 * @param eh_qsa verdadeiro em camada QSA (`o_proj`), falso em camada GDN (`out_proj`); reservado pela interface comum
 * @param k índice do sub-bloco elegível (`0 .. subblocos_elegiveis - 1`)
 * @param subblocos_elegiveis quantidade de sub-blocos elegíveis (`m >= 1024`) na chamada
 * @return uint32_t `0`, `1024` ou `N_SAIDA_LOGICO_E3` (`2048` no `Qwen4`, `2560` no `Flash-Next`) canais calculados pela NPU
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
          (subblocos_elegiveis >= 2u && k + 1u == corte);
      return borda_onda ? uint32_t(N_SAIDA_METADE_E3) : uint32_t(N_SAIDA_LOGICO_E3);
    }
    case ModoSaidaDensaE3::MISTO:
      return (k + 1u < subblocos_elegiveis) ? uint32_t(N_SAIDA_LOGICO_E3) : uint32_t(N_SAIDA_METADE_E3);
    case ModoSaidaDensaE3::ANTECIPADO:
      return (k + 1u < subblocos_elegiveis) ? uint32_t(N_SAIDA_LOGICO_E3) : 0u;
    case ModoSaidaDensaE3::TOTAL:
      return uint32_t(N_SAIDA_LOGICO_E3);
    case ModoSaidaDensaE3::ADAPTATIVO:
      if constexpr (N_SAIDA_LOGICO_E3 == 2048) {
        if (subblocos_elegiveis <= 2u) {
          return (k + 1u < subblocos_elegiveis) ? uint32_t(N_SAIDA_LOGICO_E3) : uint32_t(N_SAIDA_METADE_E3);
        }
      }
      return uint32_t(N_SAIDA_LOGICO_E3);
    default:
      return 0u;
  }
}

/** Bytes totais dos BOs XRT do pipeline de saída densa (`METADES_K × slots_anel` slots `A`/`C` e `CAMADAS × METADES_K` bancos `B`).
 * @param forma_metade_k_total forma validada da metade `K = K_METADE_SAIDA_DENSA_E3` integral de saída
 * @param slots_anel quantidade ativa de slots do anel coerente (`16` no `Qwen4` e `12` no `Flash-Next` em `>= 112 GiB`; `8` em `48..128 GB M8B-8k`; `4` em `<= 36 GiB`)
 * @return size_t bytes arredondados a 64 KiB
 * @llmdoc Contabiliza apenas os `slots_anel` efetivamente montados no orçamento adaptativo da sessão. */
inline size_t bytes_BO_saida_densa_E3(const Forma &forma_metade_k_total,
                                      uint32_t slots_anel = SLOTS_ATIVOS_ANEL_SAIDA_DENSA_E3) {
  const auto arredondar = [](size_t bytes) { return ((bytes + 65535u) / 65536u) * 65536u; };
  const size_t cap_A =
      arredondar(static_cast<size_t>(forma_metade_k_total.linhas) * forma_metade_k_total.reducao / 8u * 9u);
  const size_t cap_B =
      arredondar(static_cast<size_t>(forma_metade_k_total.colunas) * forma_metade_k_total.reducao / 8u * 9u);
  const size_t cap_C =
      arredondar(static_cast<size_t>(forma_metade_k_total.linhas) * forma_metade_k_total.colunas * 2u);
  return size_t(METADES_K_SAIDA_DENSA_E3) *
         (size_t(slots_anel) * (cap_A + cap_C) + size_t(dimensoes_modelo::CAMADAS) * cap_B);
}

/** Ponteiros GPU imutáveis de `gdn.out_proj` ou `qsa.o_proj` de uma camada para pré-formatação zero-pin na montagem E3. */
struct EntradaCamadaSaidaDensaMontagemE3 {
  uint32_t camada = 0;
  bool eh_qsa = false;
  const uint8_t *peso_mxfp4 = nullptr;  ///< banco `U8_MXFP4_DENSA` (`[OCULTO, K/2]`, nulo quando INT8)
  const uint8_t *escala_e8m0 = nullptr; ///< banco `E8M0_DENSA` (`[OCULTO, K/32]`, nulo quando INT8)
  const int8_t *peso_int8 = nullptr;    ///< banco `I8` bruto ou `Int8-6b-Patch` (`[OCULTO, K]`, nulo quando MXFP4)
  uint64_t bytes_int8_p6b = 0;          ///< `> 0` quando `peso_int8` reside comprimido em `Int8-6b-Patch` (`0 ULP`)
  uint32_t passo_linha_int8 = 0;        ///< passo em bytes por linha de `peso_int8` bruto (`0` = `leiaute_densas::passo_linha_int8(K)`)
};

/** Item de trabalho de saída densa enfileirado na fila FIFO zero-drain unificada do trabalhador NPU. */
struct ItemFilaSaidaDensaE3 {
  uint32_t camada = 0;
  uint32_t canais_npu = 0; ///< `1024` ou `2048`
  uint32_t slot = 0;
  uint64_t seq = 0;
};

/**
 * Formata sem perda (`δ_W = 0`, `0 ULP`) uma metade `K` (`[desl_k, desl_k + forma.reducao)`) de banco INT8
 * `[OCULTO, k_fonte]` (`I8` bruto ou `Int8-6b-Patch`) em `bfp16ebs8` na ordem física `indice_B` da NPU E3.
 *
 * @param pesos banco INT8 de origem (`I8` bruto ou `CabecalhoBancoInt8Fixo6bPatch`)
 * @param B_out destino `bfp16ebs8` da metade `K`
 * @param desl_k coluna inicial `K` na matriz de origem (`0` ou `K_METADE_SAIDA_DENSA_E3`: `2048` no `Qwen4`, `3072` no `Flash-Next`)
 * @param k_fonte largura `K` total da matriz de origem (`SAIDA_MISTURADOR`)
 * @param forma forma validada da metade (`M=2048, K=K_METADE_SAIDA_DENSA_E3, N=N_SAIDA_TOTAL_E3`)
 * @param bytes_int8_p6b bytes do banco comprimido `Int8-6b-Patch` quando `> 0` (`0` = autodetectar mágica / `I8` bruto)
 * @param passo_linha_int8 passo em bytes por linha quando `I8` bruto (`0` = `leiaute_densas::passo_linha_int8(k_fonte)`)
 * @return void
 * @llmdoc Zera as colunas físicas `[OCULTO, forma.colunas)` quando `N_SAIDA_TOTAL_E3 > OCULTO` e mantém `0` spill.
 */
__global__ __launch_bounds__(256) inline void preparar_B_saida_W8_metadeK_E3(
    const int8_t *pesos, uint8_t *B_out, uint32_t desl_k, uint32_t k_fonte, Forma forma,
    uint64_t bytes_int8_p6b = 0ull, uint32_t passo_linha_int8 = 0u) {
  const size_t grupos_k8 = static_cast<size_t>(forma.reducao / 8);
  const size_t total = static_cast<size_t>(forma.colunas) * grupos_k8;
  const size_t passo_peso = (passo_linha_int8 != 0u)
      ? static_cast<size_t>(passo_linha_int8)
      : static_cast<size_t>(leiaute_densas::passo_linha_int8(static_cast<uint64_t>(k_fonte)));
  const bool eh_p6b = (bytes_int8_p6b != 0ull) || int8_6b_patch_lossless::eh_banco_int8_6b_patch(pesos);
  int8_6b_patch_lossless::VisaoInt8Fixo6bPatch visao_p6b{};
  if (eh_p6b) visao_p6b = int8_6b_patch_lossless::abrir_visao_int8_6b_patch(pesos);
  for (size_t item = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       item < total;
       item += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const uint32_t col = static_cast<uint32_t>(item / grupos_k8);
    const uint32_t gk8 = static_cast<uint32_t>(item % grupos_k8);
    uint8_t *destino = B_out + indice_B(static_cast<int>(col), static_cast<int>(gk8),
                                        forma.reducao, forma.colunas_unidade) * 9u;
    if (col >= uint32_t(dimensoes_modelo::OCULTO)) {
      #pragma unroll
      for (int i = 0; i < 9; ++i) destino[i] = 0u;
      continue;
    }
    int8_t linha[8];
    int8_6b_patch_lossless::ler_oito_hibrido_int8_6b_patch(
        pesos, eh_p6b, visao_p6b, passo_peso, static_cast<size_t>(col),
        static_cast<size_t>(desl_k) + static_cast<size_t>(gk8) * 8u, linha);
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
    destino[0] = static_cast<uint8_t>(expoente);
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      destino[e + 1] = static_cast<uint8_t>(static_cast<int8_t>(mantissa_BF16(valores[e], expoente)));
    }
  }
}

/**
 * Formata sem perda (`δ_W = 0`) uma metade `K` (`[desl_k, desl_k + forma.reducao)`) de banco `U8_MXFP4_DENSA` +
 * `E8M0_DENSA` (`[OCULTO, k_fonte]` ladrilhado em blocos de 16 linhas) em `bfp16ebs8` na ordem física `indice_B`.
 *
 * @param peso_mxfp4 banco `U8_MXFP4_DENSA` de origem (`k_fonte = SAIDA_MISTURADOR`)
 * @param escala_e8m0 banco `E8M0_DENSA` de origem (`k_fonte / 32` grupos por linha)
 * @param B_out destino `bfp16ebs8` da metade `K`
 * @param desl_k coluna inicial `K` na matriz de origem (`0` ou `K_METADE_SAIDA_DENSA_E3`, múltiplo de `32`)
 * @param k_fonte largura `K` total da matriz de origem (`SAIDA_MISTURADOR`)
 * @param forma forma validada da metade (`M=2048, K=K_METADE_SAIDA_DENSA_E3, N=N_SAIDA_TOTAL_E3`)
 * @return void
 * @llmdoc Zera as colunas físicas `[OCULTO, forma.colunas)` quando `N_SAIDA_TOTAL_E3 > OCULTO` e preserva `δ_W = 0`.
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
  const bool eh_delta = (*reinterpret_cast<const uint32_t *>(escala_e8m0) == mxfp4_delta_e8m0::MAGICA_DELTA_E8M0);
  mxfp4_delta_e8m0::VisaoDeltaE8M0 visao_s{};
  if (eh_delta) visao_s = mxfp4_delta_e8m0::abrir_visao_delta_e8m0(escala_e8m0);

  for (size_t item = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       item < total;
       item += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const uint32_t col = static_cast<uint32_t>(item / grupos_k8);
    const uint32_t gk8 = static_cast<uint32_t>(item % grupos_k8);
    uint8_t *destino = B_out + indice_B(static_cast<int>(col), static_cast<int>(gk8),
                                        forma.reducao, forma.colunas_unidade) * 9u;
    if (col >= uint32_t(dimensoes_modelo::OCULTO)) {
      #pragma unroll
      for (int i = 0; i < 9; ++i) destino[i] = 0u;
      continue;
    }
    const size_t tile_abs = static_cast<size_t>(col >> 4);
    const size_t l16_abs = static_cast<size_t>(col & 15u);
    const size_t g32_fonte = desl_g32 + static_cast<size_t>(gk8 >> 2);
    const size_t sub4 = static_cast<size_t>(gk8 & 3u) << 2;

    const uint32_t idx_s = static_cast<uint32_t>((tile_abs * grupos_k32_fonte + g32_fonte) * 16u + l16_abs);
    const uint32_t e8m0 = eh_delta ? mxfp4_delta_e8m0::ler_escala_delta_e8m0(visao_s, idx_s)
                                   : uint32_t(escala_e8m0[idx_s]);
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
    destino[0] = static_cast<uint8_t>(expoente);
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      destino[e + 1] = static_cast<uint8_t>(static_cast<int8_t>(mantissa_BF16(valores[e], expoente)));
    }
  }
}

/**
 * Codifica num lançamento 2D (`gridDim.y = METADES_K_SAIDA_DENSA_E3 = 2`) a faixa de ladrilhos `[b_ini, b_fim)`
 * (`16` linhas por ladrilho) das fatias `K = K_METADE_SAIDA_DENSA_E3` de `atencao` (`[m_real, K_SAIDA_DENSA_E3]` BF16)
 * nos BOs mapeados `A_dst0` e `A_dst1`, publicando `seq_a_pronto` quando todos os `ctas_esperados` CTAs concluem.
 *
 * @param X ativação BF16 `[m_real, passo_x]` (`passo_x >= K_SAIDA_DENSA_E3`)
 * @param passo_x passo em elementos BF16 entre linhas de `X`
 * @param m_real linhas válidas do sub-bloco (`768 .. 2048`)
 * @param A_dst0 ponteiro GPU de `A_out[0][slot]` (`K in [0, K_METADE_SAIDA_DENSA_E3)`)
 * @param A_dst1 ponteiro GPU de `A_out[1][slot]` (`K in [K_METADE_SAIDA_DENSA_E3, 2 * K_METADE_SAIDA_DENSA_E3)`)
 * @param A_dst2 reservado para compatibilidade ABI (`nullptr` quando `METADES_K_SAIDA_DENSA_E3 == 2`)
 * @param caixa caixa coerente do `slot`
 * @param seq sequência monotônica do item
 * @param forma forma validada de fatia `K = K_METADE_SAIDA_DENSA_E3`
 * @param b_ini primeiro bloco de 16 linhas codificado por este lançamento (`0` no modo integral ou 1ª metade)
 * @param b_fim limite exclusivo de blocos de 16 linhas (`0` = `forma.linhas / 16`)
 * @param ctas_esperados total de CTAs que compõem o item completo (`0` = `gridDim.x * gridDim.y`)
 * @return void
 * @llmdoc Usa `codificar_faixa_X_onda576_E3` com escritas não-temporais alinhadas a `64 B` no Infinity Fabric.
 */
__global__ __launch_bounds__(256) inline void preparar_X_saida_dupla_sinalizado_E3(
    const uint16_t *X, uint32_t passo_x, uint32_t m_real,
    uint8_t *A_dst0, uint8_t *A_dst1, uint8_t *A_dst2,
    CaixaSinalLookaheadDensoE3 *caixa, uint64_t seq, Forma forma,
    uint32_t b_ini = 0u, uint32_t b_fim = 0u, uint32_t ctas_esperados = 0u) {
  __shared__ alignas(16) uint8_t lds_a[8][576];
  __shared__ uint32_t lds_erro;
  if (threadIdx.x == 0u) lds_erro = 0u;
  __syncthreads();

  const uint32_t metade_k = blockIdx.y;
  const uint16_t *const X_metade = X + static_cast<size_t>(metade_k) * static_cast<size_t>(K_METADE_SAIDA_DENSA_E3);
  uint8_t *const A_dst = (metade_k == 0u) ? A_dst0 : ((metade_k == 1u) ? A_dst1 : A_dst2);
  const uint32_t b_lim = (b_fim == 0u) ? static_cast<uint32_t>(forma.linhas / 16) : b_fim;
  const uint32_t erro_local = codificar_faixa_X_onda576_E3(
      X_metade, passo_x, m_real, A_dst, forma, b_ini, b_lim, &lds_a[threadIdx.x >> 5][0]);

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
 * coalescidas de `512 B` por onda no Infinity Fabric, soma as `2` fatias `K = K_METADE_SAIDA_DENSA_E3` em FP32, aplica
 * escala opcional (`1,0` no MXFP4) e publica `[0, canais_npu)` em linha maior coalescida (`128 B` por linha) em
 * `saida_f32`, liberando o slot.
 *
 * @param c_src0 ponteiro GPU de `C_out[0][slot]` (`K in [0, K_METADE_SAIDA_DENSA_E3)`)
 * @param c_src1 ponteiro GPU de `C_out[1][slot]` (`K in [K_METADE_SAIDA_DENSA_E3, 2 * K_METADE_SAIDA_DENSA_E3)`)
 * @param c_src2 reservado para compatibilidade ABI (`nullptr` quando `METADES_K_SAIDA_DENSA_E3 == 2`)
 * @param caixa caixa coerente do `slot`
 * @param seq sequência monotônica do item
 * @param m_real linhas válidas do sub-bloco (`1024 .. 2048`)
 * @param canais_npu colunas produzidas pela NPU (`1024` ou `N_SAIDA_LOGICO_E3`, múltiplo de `32`)
 * @param escala_int8 escalas FP32 por canal quando o peso da camada é INT8, ou `nullptr` quando MXFP4
 * @param saida_f32 destino FP32 `saidaN + linha(k) * OCULTO`
 * @param erro_moe latch de erro `moe_grande`
 * @param prazo_ciclos limite de ciclos `__builtin_readsteadycounter` (`20 s`)
 * @return void
 * @llmdoc Com `METADES_K_SAIDA_DENSA_E3 == 2`, o ramo `c_src2` é eliminado estaticamente por `if constexpr`.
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
    const uint32_t n_fisico = (canais_npu + 1023u) & ~1023u;
    const uint32_t grupos_canais_c = n_fisico >> 3; // 128, 256 ou 384 (stride físico de ladrilhos 8x8 em C)
    const uint32_t quad_grupos = canais_npu >> 5;   // 32, 64 ou 80 (quads válidos publicados em saida_f32)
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
      using VecU4C = uint32_t __attribute__((ext_vector_type(4)));
      const uint32_t b8_c = static_cast<uint32_t>(q / quad_grupos);
      const uint32_t qg_c = static_cast<uint32_t>(q % quad_grupos);
      const size_t off_c =
          (static_cast<size_t>(b8_c) * grupos_canais_c + static_cast<size_t>(qg_c) * 4u) * 64u +
          static_cast<size_t>(lane) * 8u;
      const VecU4C v0 = __builtin_nontemporal_load(reinterpret_cast<const VecU4C *>(c_src0 + off_c));
      const VecU4C v1 = __builtin_nontemporal_load(reinterpret_cast<const VecU4C *>(c_src1 + off_c));
      u0 = make_uint4(v0[0], v0[1], v0[2], v0[3]);
      u1 = make_uint4(v1[0], v1[1], v1[2], v1[3]);
      if constexpr (METADES_K_SAIDA_DENSA_E3 >= 3u) {
        const VecU4C v2 = __builtin_nontemporal_load(reinterpret_cast<const VecU4C *>(c_src2 + off_c));
        u2 = make_uint4(v2[0], v2[1], v2[2], v2[3]);
      } else {
        (void)u2;
      }
    };
    uint4 raw0_cur = make_uint4(0u, 0u, 0u, 0u), raw1_cur = make_uint4(0u, 0u, 0u, 0u),
          raw2_cur = make_uint4(0u, 0u, 0u, 0u);
    const size_t q0_ini = static_cast<size_t>(blockIdx.x) * ONDAS_CTA + onda;
    if (q0_ini < total_quads) carregar_fatias_c(q0_ini, raw0_cur, raw1_cur, raw2_cur);

    for (size_t quad = q0_ini; quad < total_quads; quad += passo_q) {
      #pragma clang fp contract(off)
      const size_t quad_prox = quad + passo_q;
      uint4 raw0_prox = make_uint4(0u, 0u, 0u, 0u), raw1_prox = make_uint4(0u, 0u, 0u, 0u),
            raw2_prox = make_uint4(0u, 0u, 0u, 0u);
      if (quad_prox < total_quads) carregar_fatias_c(quad_prox, raw0_prox, raw1_prox, raw2_prox);
      const uint32_t b8 = static_cast<uint32_t>(quad / quad_grupos);
      const uint32_t qg = static_cast<uint32_t>(quad % quad_grupos);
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
      raw0_cur = raw0_prox;
      raw1_cur = raw1_prox;
      raw2_cur = raw2_prox;
      sincronizar_onda_lds_E3();
      const uint32_t tok = b8 * 8u + r_out;
      if (tok < m_real) {
        const float *src_lds = &lds[onda][r_out][c4_out];
        auto *dst = reinterpret_cast<float4 *>(
            saida_f32 + static_cast<size_t>(tok) * size_t(dimensoes_modelo::OCULTO) +
            static_cast<size_t>(qg) * 32u + c4_out);
        dst[0] = make_float4(src_lds[0], src_lds[1], src_lds[2], src_lds[3]);
        dst[1] = make_float4(src_lds[4], src_lds[5], src_lds[6], src_lds[7]);
      }
      sincronizar_onda_lds_E3();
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

/** @llmdoc Anel coerente de `HC_baixo` (`8` slots cobrem com folga `2` ondas simultâneas sem reuso prematuro). */
inline constexpr uint32_t SLOTS_ANEL_HC_BAIXO_E3 = 8u;
/** @llmdoc Fatias de redução `K = 2048` de `hc_down` (`HC_LARGURA = 8192 = 4 × 2048` no `Qwen4-35B-A3B`). */
inline constexpr uint32_t FATIAS_K_HC_BAIXO_E3 = 4u;
/** @llmdoc Largura `K` de cada fatia de `hc_down` (`2048`). */
inline constexpr int K_FATIA_HC_BAIXO_E3 = 2048;
/** @llmdoc Colunas físicas `N = 1024` de `densa_M2048_K2048_N1024_lr_urtp.e3` para `HC_LINHAS_BAIXO = 260`. */
inline constexpr int N_FISICO_HC_BAIXO_E3 = 1024;

/** @llmdoc Verdadeiro nos modelos cuja geometria de Hyper-Connections cabe em `4 × K=2048, N<=1024` (`Qwen4-35B-A3B`). */
inline constexpr bool MODELO_SUPORTA_HC_BAIXO_E3 =
    propriedades_modelo::ENTRADAS_MXFP4_SELETIVO &&
    (int(dimensoes_modelo::HC_LARGURA) == int(FATIAS_K_HC_BAIXO_E3) * K_FATIA_HC_BAIXO_E3) &&
    (int(dimensoes_modelo::HC_LINHAS_BAIXO) <= N_FISICO_HC_BAIXO_E3) &&
    ((int(dimensoes_modelo::HC_POSTO) % 32) == 0) &&
    (int(dimensoes_modelo::HC_RAMOS) == 4);

/** Ponteiros GPU imutáveis dos bancos INT8 de `hc_attn.hc_down.peso` e `hc_mlp.hc_down.peso` (`[260, 8192]`) por camada. */
struct EntradaCamadaHCBaixoMontagemE3 {
  uint32_t camada = 0;
  const int8_t *peso_atn_int8 = nullptr; ///< `Lii.hc_attn.hc_down.peso` (`I8` bruto ou `Int8-6b-Patch`)
  const int8_t *peso_moe_int8 = nullptr; ///< `Lii.hc_mlp.hc_down.peso` (`I8` bruto ou `Int8-6b-Patch`)
  uint64_t bytes_atn_int8_p6b = 0;       ///< `> 0` quando `peso_atn_int8` reside comprimido em `Int8-6b-Patch`
  uint64_t bytes_moe_int8_p6b = 0;       ///< `> 0` quando `peso_moe_int8` reside comprimido em `Int8-6b-Patch`
  uint32_t passo_linha_int8 = 0;         ///< passo em bytes por linha quando bruto (`0` = `leiaute_densas::passo_linha_int8(K)`)
};

/** Item enfileirado em `fila_hc_urgente_` (`banco = 2 * camada + (eh_moe ? 1 : 0)`). */
struct ItemFilaHCBaixoE3 {
  uint32_t banco = 0;
  uint32_t slot = 0;
  uint64_t seq = 0;
};

/** Bytes totais dos BOs XRT do pipeline `HC_baixo` (`8` slots `A[4]`/`C[4]` e `80 × 4` bancos `B` `host_only`).
 * @param forma_1024 forma validada de `densa_M2048_K2048_N1024_lr_urtp.e3`
 * @return size_t bytes arredondados a 64 KiB */
inline size_t bytes_BO_hc_baixo_E3(const Forma &forma_1024) {
  const auto arredondar = [](size_t bytes) { return ((bytes + 65535u) / 65536u) * 65536u; };
  const size_t cap_A = arredondar(static_cast<size_t>(forma_1024.linhas) * forma_1024.reducao / 8u * 9u);
  const size_t cap_B = arredondar(static_cast<size_t>(forma_1024.colunas) * forma_1024.reducao / 8u * 9u);
  const size_t cap_C = arredondar(static_cast<size_t>(forma_1024.linhas) * forma_1024.colunas * 2u);
  return size_t(FATIAS_K_HC_BAIXO_E3) * size_t(SLOTS_ANEL_HC_BAIXO_E3) * (cap_A + cap_C) +
         2u * size_t(dimensoes_modelo::CAMADAS) * size_t(FATIAS_K_HC_BAIXO_E3) * cap_B;
}

/** Converte FP32 em BF16 RNE com NaN canônico (mesmo contrato de `arredondar_denso`). */
__device__ __forceinline__ uint16_t arredondar_bf16_hc_E3(float valor) {
  const uint32_t bits = __float_as_uint(valor);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
  return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

/**
 * Formata sem perda (`δ_W = 0`, `0 ULP`) uma fatia `K = 2048` (`[desl_k, desl_k + 2048)`) de `hc_down.peso`
 * (`[260, 8192]` `I8` bruto ou `Int8-6b-Patch`) em `bfp16ebs8` (`N = 1024`, zerando `[260, 1024)`).
 *
 * @param pesos banco INT8 de origem (`I8` bruto ou `CabecalhoBancoInt8Fixo6bPatch`)
 * @param B_out destino `bfp16ebs8` da fatia `K`
 * @param desl_k coluna inicial `K` na matriz de origem (`0`, `2048`, `4096` ou `6144`)
 * @param k_fonte largura `K` total da matriz de origem (`HC_LARGURA`)
 * @param forma forma validada (`M=2048, K=2048, N=1024`)
 * @param bytes_int8_p6b bytes do banco comprimido `Int8-6b-Patch` quando `> 0` (`0` = autodetectar mágica / `I8` bruto)
 * @param passo_linha_int8 passo em bytes por linha quando `I8` bruto (`0` = `leiaute_densas::passo_linha_int8(k_fonte)`)
 * @return void
 * @llmdoc Executa uma única vez na montagem sobre `BufferPesoSomenteNPUE3` registrado efemeramente em `CoarseGrained`.
 */
__global__ __launch_bounds__(256) inline void preparar_B_hc_baixo_W8_fatiaK_E3(
    const int8_t *pesos, uint8_t *B_out, uint32_t desl_k, uint32_t k_fonte, Forma forma,
    uint64_t bytes_int8_p6b = 0ull, uint32_t passo_linha_int8 = 0u) {
  const size_t grupos_k8 = static_cast<size_t>(forma.reducao / 8);
  const size_t total = static_cast<size_t>(forma.colunas) * grupos_k8;
  const size_t passo_peso = (passo_linha_int8 != 0u)
      ? static_cast<size_t>(passo_linha_int8)
      : static_cast<size_t>(leiaute_densas::passo_linha_int8(static_cast<uint64_t>(k_fonte)));
  const bool eh_p6b = (bytes_int8_p6b != 0ull) || int8_6b_patch_lossless::eh_banco_int8_6b_patch(pesos);
  int8_6b_patch_lossless::VisaoInt8Fixo6bPatch visao_p6b{};
  if (eh_p6b) visao_p6b = int8_6b_patch_lossless::abrir_visao_int8_6b_patch(pesos);
  for (size_t item = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       item < total;
       item += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const uint32_t col = static_cast<uint32_t>(item / grupos_k8);
    const uint32_t gk8 = static_cast<uint32_t>(item % grupos_k8);
    uint8_t *destino = B_out + indice_B(static_cast<int>(col), static_cast<int>(gk8),
                                        forma.reducao, forma.colunas_unidade) * 9u;
    if (col >= uint32_t(dimensoes_modelo::HC_LINHAS_BAIXO)) {
      #pragma unroll
      for (int i = 0; i < 9; ++i) destino[i] = 0u;
      continue;
    }
    int8_t linha[8];
    int8_6b_patch_lossless::ler_oito_hibrido_int8_6b_patch(
        pesos, eh_p6b, visao_p6b, passo_peso, static_cast<size_t>(col),
        static_cast<size_t>(desl_k) + static_cast<size_t>(gk8) * 8u, linha);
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
    destino[0] = static_cast<uint8_t>(expoente);
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      destino[e + 1] = static_cast<uint8_t>(static_cast<int8_t>(mantissa_BF16(valores[e], expoente)));
    }
  }
}

/**
 * Codifica num único lançamento 2D (`gridDim.y = 4`) as 4 fatias `K = 2048` de `normado` (`passo_x = PASSO_NORMADO`)
 * em `A_hc[0..3][slot]` e publica `seq_a_pronto` quando o último CTA termina.
 */
__global__ __launch_bounds__(256) inline void preparar_X_hc_baixo_quatro_sinalizado_E3(
    const uint16_t *X, uint32_t passo_x, uint32_t m_real,
    uint8_t *A_dst0, uint8_t *A_dst1, uint8_t *A_dst2, uint8_t *A_dst3,
    CaixaSinalLookaheadDensoE3 *caixa, uint64_t seq, Forma forma) {
  __shared__ alignas(16) uint8_t lds_a[8][576];
  __shared__ uint32_t lds_erro;
  if (threadIdx.x == 0u) lds_erro = 0u;
  __syncthreads();

  const uint32_t fk = blockIdx.y;
  const uint16_t *const X_fatia = X + static_cast<size_t>(fk) * static_cast<size_t>(K_FATIA_HC_BAIXO_E3);
  uint8_t *const A_dst = (fk == 0u) ? A_dst0 : ((fk == 1u) ? A_dst1 : ((fk == 2u) ? A_dst2 : A_dst3));
  const uint32_t erro_local = codificar_faixa_X_onda576_E3(
      X_fatia, passo_x, m_real, A_dst, forma, 0u, static_cast<uint32_t>(forma.linhas / 16),
      &lds_a[threadIdx.x >> 5][0]);

  if (erro_local) atomicOr(&lds_erro, erro_local);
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
 * Soma os 9 quad-grupos ativos (`260` canais em `288` lidos) de `C_hc[0..3][slot]`, multiplica por `escala_baixo`
 * e aplica o epílogo exato de `ModoSaidaDensa::HC_BAIXO` (`silu(v/4)` BF16 em `baixo_bf16` + `injecao_f32`).
 */
__global__ __launch_bounds__(256) inline void consumir_hc_baixo_E3(
    const uint16_t *c_src0, const uint16_t *c_src1, const uint16_t *c_src2, const uint16_t *c_src3,
    CaixaSinalLookaheadDensoE3 *caixa, uint64_t seq, uint32_t m_real,
    const float *escala_baixo, uint16_t *baixo_bf16, float *injecao_f32,
    uint32_t *erro_moe, uint64_t prazo_ciclos) {
  constexpr uint32_t ONDAS_CTA = 8u;
  constexpr uint32_t GRUPOS_CANAIS_C = uint32_t(N_FISICO_HC_BAIXO_E3 / 8);
  constexpr uint32_t QUADS_POSTO = uint32_t(dimensoes_modelo::HC_POSTO / 32);
  constexpr uint32_t QUADS_ATIVOS = uint32_t((dimensoes_modelo::HC_LINHAS_BAIXO + 31) / 32);
  __shared__ float lds[ONDAS_CTA][8][33];
  __shared__ uint32_t lds_ok;

  if (threadIdx.x == 0u) {
    uint32_t ok = (*erro_moe == 0u) ? 1u : 0u;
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
        atomicOr(erro_moe, uint32_t(moe_grande::HC_BAIXO_NPU_FALHOU));
        ok = 0u;
      }
    }
    lds_ok = ok;
  }
  __syncthreads();

  if (lds_ok) {
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
    const uint32_t blocos_m8 = (m_real + 7u) >> 3;
    const size_t total_quads = static_cast<size_t>(blocos_m8) * QUADS_ATIVOS;
    const uint32_t onda = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g_sub = lane >> 3;
    const uint32_t r_in = lane & 7u;
    const uint32_t r_out = lane >> 2;
    const uint32_t c4_out = (lane & 3u) << 3;
    const size_t passo_q = static_cast<size_t>(gridDim.x) * ONDAS_CTA;

    for (size_t quad = static_cast<size_t>(blockIdx.x) * ONDAS_CTA + onda;
         quad < total_quads;
         quad += passo_q) {
      #pragma clang fp contract(off)
      const uint32_t b8 = static_cast<uint32_t>(quad / QUADS_ATIVOS);
      const uint32_t qg = static_cast<uint32_t>(quad % QUADS_ATIVOS);
      const size_t off_c =
          (static_cast<size_t>(b8) * GRUPOS_CANAIS_C + static_cast<size_t>(qg) * 4u) * 64u +
          static_cast<size_t>(lane) * 8u;
      using VecU4HC = uint32_t __attribute__((ext_vector_type(4)));
      const VecU4HC r0 = __builtin_nontemporal_load(reinterpret_cast<const VecU4HC *>(c_src0 + off_c));
      const VecU4HC r1 = __builtin_nontemporal_load(reinterpret_cast<const VecU4HC *>(c_src1 + off_c));
      const VecU4HC r2 = __builtin_nontemporal_load(reinterpret_cast<const VecU4HC *>(c_src2 + off_c));
      const VecU4HC r3 = __builtin_nontemporal_load(reinterpret_cast<const VecU4HC *>(c_src3 + off_c));
      float v0[8], v1[8], v2[8], v3[8];
      desempacotar_C_u4_em_f32(make_uint4(r0[0], r0[1], r0[2], r0[3]), v0);
      desempacotar_C_u4_em_f32(make_uint4(r1[0], r1[1], r1[2], r1[3]), v1);
      desempacotar_C_u4_em_f32(make_uint4(r2[0], r2[1], r2[2], r2[3]), v2);
      desempacotar_C_u4_em_f32(make_uint4(r3[0], r3[1], r3[2], r3[3]), v3);
      const uint32_t col_sub = g_sub * 8u;
      const uint32_t col_abs = qg * 32u + col_sub;
      #pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i) {
        float acc = (v0[i] + v1[i]) + (v2[i] + v3[i]);
        const uint32_t c = col_abs + i;
        acc = (c < uint32_t(dimensoes_modelo::HC_LINHAS_BAIXO)) ? (acc * escala_baixo[c]) : 0.0f;
        lds[onda][r_in][col_sub + i] = acc;
      }
      sincronizar_onda_lds_E3();
      const uint32_t tok = b8 * 8u + r_out;
      if (tok < m_real) {
        if (qg < QUADS_POSTO) {
          const float *src_lds = &lds[onda][r_out][c4_out];
          uint16_t bf[8];
          #pragma unroll
          for (uint32_t i = 0u; i < 8u; ++i) {
            const float ent = src_lds[i] * 0.25f;
            bf[i] = arredondar_bf16_hc_E3(ent / (1.0f + __builtin_expf(-ent)));
          }
          *reinterpret_cast<uint4 *>(
              baixo_bf16 + static_cast<size_t>(tok) * size_t(dimensoes_modelo::HC_POSTO) +
              static_cast<size_t>(qg) * 32u + c4_out) = *reinterpret_cast<const uint4 *>(bf);
        } else if (c4_out == 0u && injecao_f32 != nullptr) {
          const float *src_lds = &lds[onda][r_out][0];
          *reinterpret_cast<float4 *>(
              injecao_f32 + static_cast<size_t>(tok) * size_t(dimensoes_modelo::HC_RAMOS)) =
              make_float4(src_lds[0], src_lds[1], src_lds[2], src_lds[3]);
        }
      }
      sincronizar_onda_lds_E3();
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
