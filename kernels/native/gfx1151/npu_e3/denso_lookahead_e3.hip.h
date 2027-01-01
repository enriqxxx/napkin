/**
 * Pipeline lookahead zero-drain na NPU XDNA 2 para as projeções densas de entrada (`30` GDN + `10` QSA) no prefill.
 *
 * Responsabilidades:
 * - pré-formatar sem perda (`δ_W = 0`) na montagem da sessão E3 até `3` fatias por camada GDN (`q|k`, `v` e `z`,
 *   tanto em MXFP4 seletivo quanto em INT8 monolítico `gdn_mxfp4 == 0`, decodificando nativamente `I8` bruto ou
 *   `Int8-6b-Patch` sem banco `U8_E3_B` duplicado) e até `4` fatias por camada QSA (`Q_0..15`, `gate_0..15`, `k|v` e
 *   `indexer`) diretamente em BOs `BufferPesoSomenteNPUE3` (`host_only`) via `RegistroEfemeroCoarseNPU` (`0 B` de VRAM
 *   e `0 B` de pin GPU permanente retido);
 * - codificar na GPU as ativações `entrada_k` (`[2048, 2048]` BF16) no anel `A[slot]` (`bfp16ebs8`) para todos os
 *   sub-blocos cheios no início da camada e publicar `seq_a_pronto` em escopo de sistema (`__MEMORY_SCOPE_SYSTEM`)
 *   sem `hipEventSynchronize` no host;
 * - executar na thread persistente E3 `1..3` fatias consecutivas do mesmo sub-bloco sobre o kernel `lr` de `27,3 TOPS`
 *   (sincronizando `A[slot]` uma única vez por sub-bloco e sobrepondo `C[f-1].sync(FROM_DEVICE)` à execução NPU da
 *   fatia `f`), publicando `seq_c_pronto`;
 * - aguardar `seq_c_pronto` na GPU e publicar todas as fatias calculadas diretamente nos leiautes `F32_GDN_BLOCADA`
 *   (GDN `q|k`, `v`, `z`) ou `F32_QSA_BLOCADA` + `F32` linear (QSA `Q_0..15` + `gate_0..15`), liberando o slot.
 *
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc Usa a API do XRT nos dois sistemas (api_xrt_e3.h). Qualquer erro de
 *   quantização, `wait2`, `ERT` ou prazo sinaliza `erro_npu`/`erro_preparo` na caixa coerente, desbloqueia
 *   imediatamente o consumidor GPU com `moe_grande::LOOKAHEAD_DENSO_NPU_FALHOU` e registra falha na sessão E3
 *   (fail-loud, sem fallback silencioso).
 */
#pragma once

#include "cadeia_e3.hip.h"
#include "metadados_e3.hip.h"
#include "recursos_e3.hip.h"
#include "../leiaute_densas.h"
#include "../mxfp4_delta_e8m0.h"
#include "../int8_6b_patch_lossless.h"
#include "../f4_moe_grande/roteamento.h"
#include "api_xrt_e3.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace cadeia_NPU_E3 {

/** @llmdoc Capacidade máxima de sub-blocos indexáveis por chamada M8B no host (`16 × 2048 = 32768` tokens; slots `>= slots_ativos` não alocam BOs XRT). */
inline constexpr uint32_t SLOTS_ANEL_LOOKAHEAD_DENSO_E3 = 16u;

/** @llmdoc Slots `A`/`C` efetivamente montados por padrão no anel coerente `lookahead_denso` (`16` no `Qwen4` e `12` no `Flash-Next` em `>= 112 GiB`, cobrindo integralmente janelas M8B de `16384` tokens sem colisão inter-camada e meias-ondas de `16384` tokens em `P = 32768` sem wrap-around). */
inline constexpr uint32_t SLOTS_ATIVOS_ANEL_LOOKAHEAD_DENSO_E3 =
    propriedades_modelo::FLASH_NEXT ? 12u : 16u;

/** @llmdoc Canais `N` da 3ª fatia GDN (`q|k` `[0, 4096)` + `b|a` `[4096, 4192)` INT8 em `N=6144`) no `Qwen3.8-Flash-Next` (`ENTRADAS_MXFP4`). */
inline constexpr int N_FATIA3_GDN_MX_E3 = N_FAIXA_NPU_E3;

/** @llmdoc Canais `N` da 3ª fatia QSA (`k+v+indexer = 1664` em `N=2048` no Flash-Next; `k|v = 1024` no Qwen4). */
inline constexpr int N_FATIA3_QSA_MX_E3 = propriedades_modelo::ENTRADAS_MXFP4 ? 2048 : 1024;

/** @llmdoc Verdadeiro quando a QSA seletiva (`Qwen4-35B-A3B`) empacota `k_proj` INT8 + `v_proj` MXFP4 (`512+512=1024`) na 3ª fatia `_lr_urtp`. */
inline constexpr bool TEM_FATIA3_QSA_SELETIVO_E3 =
    propriedades_modelo::ENTRADAS_MXFP4_SELETIVO &&
    (2 * int(dimensoes_modelo::ATENCAO_DIM_KV) == N_FATIA3_QSA_MX_E3) &&
    (int(dimensoes_modelo::ATENCAO_DIM_KV) % 128 == 0);

/** @llmdoc Verdadeiro quando o `index_qk_proj` INT8 (`640 <= 1024`) da QSA seletiva cabe numa 4ª fatia `N=1024` `_lr_urtp` sobre o mesmo `A[slot]`. */
inline constexpr bool TEM_FATIA4_QSA_SELETIVO_E3 =
    TEM_FATIA3_QSA_SELETIVO_E3 &&
    (int(dimensoes_modelo::INDEXADOR_LINHAS) <= N_FATIA3_QSA_MX_E3) &&
    (int(dimensoes_modelo::INDEXADOR_LINHAS) % 32 == 0);

/** @llmdoc Máximo de fatias por sub-bloco (`4` na QSA seletiva do Qwen4, `3` na GDN e no Flash-Next `_lr_urtp`). */
inline constexpr uint32_t FATIAS_MAX_LOOKAHEAD_DENSO_E3 = TEM_FATIA4_QSA_SELETIVO_E3 ? 4u : 3u;

/** Nome do artefato `.e3` `_lr_urtp` da 3ª fatia GDN (`M=2048, K=2560, N=4096`) no `Qwen3.8-Flash-Next`. */
inline std::string nome_metadados_lookahead_gdn3_urtp_E3() {
  return "densa_M" + std::to_string(LINHAS_BLOCO_E3) + "_K" + std::to_string(K_ENTRADA_E3) +
         "_N" + std::to_string(N_FATIA3_GDN_MX_E3) + "_lr_urtp.e3";
}

/** Nome do artefato `.e3` `_lr_urtp` da 3ª fatia QSA (`M=2048, K=2560, N=1024`) no `Qwen3.8-Flash-Next`. */
inline std::string nome_metadados_lookahead_qsa3_urtp_E3() {
  return "densa_M" + std::to_string(LINHAS_BLOCO_E3) + "_K" + std::to_string(K_ENTRADA_E3) +
         "_N" + std::to_string(N_FATIA3_QSA_MX_E3) + "_lr_urtp.e3";
}

/** Confere a forma de uma 3ª fatia `_lr_urtp` do `Qwen3.8-Flash-Next` contra `(LINHAS_BLOCO_E3, K_ENTRADA_E3, n_esp)`. */
inline void exigir_forma_lookahead_extra_E3(const Forma &forma, int n_esp, const std::string &nome) {
  if (forma.linhas == LINHAS_BLOCO_E3 && forma.reducao == K_ENTRADA_E3 && forma.colunas == n_esp) return;
  throw ErroIntegracao("mismatch between lookahead E3 artifact and dimensoes_modelo: expected=" + nome +
                       ", obtained=(M=" + std::to_string(forma.linhas) + ",K=" + std::to_string(forma.reducao) +
                       ",N=" + std::to_string(forma.colunas) + ")");
}

/** @llmdoc Verdadeiro nos modelos cuja geometria densa suporta o pipeline lookahead zero-drain na NPU (`Qwen4` e `Flash-Next`). */
inline constexpr bool MODELO_SUPORTA_LOOKAHEAD_DENSO_E3 =
    (propriedades_modelo::ENTRADAS_MXFP4_SELETIVO &&
     (K_ENTRADA_E3 == 2048) &&
     (N_FAIXA_NPU_E3 == 4096) &&
     (int(dimensoes_modelo::ATENCAO_DIM) == N_FAIXA_NPU_E3) &&
     (propriedades_modelo::GDN_LINHAS_VZ_MXFP4 == 2 * N_FAIXA_NPU_E3)) ||
    (propriedades_modelo::ENTRADAS_MXFP4 &&
     (K_ENTRADA_E3 == 2560) &&
     (N_FAIXA_NPU_E3 == 6144) &&
     (int(dimensoes_modelo::GDN_DIM_V) == N_FAIXA_NPU_E3) &&
     (propriedades_modelo::GDN_LINHAS_VZ_MXFP4 == 2 * N_FAIXA_NPU_E3) &&
     (2 * N_FAIXA_NPU_E3 < int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA)));

/** Política de repartição de fatias por sub-bloco `k` entre NPU XDNA 2 e GPU `gfx1151`. */
enum class ModoLookaheadDensoE3 : uint8_t {
  DESLIGADO = 0,
  CONSERVADOR = 1,
  AGRESSIVO = 2,
  EQUILIBRADO = 3,
  MAXIMO = 4,
  CRUZADO = 5,
  TOTAL = 6,
};

/**
 * Escolhe quantas fatias de `4096` canais o sub-bloco `k` cede à NPU XDNA 2.
 *
 * @param modo política (`DESLIGADO`, `CONSERVADOR`, `AGRESSIVO`, `EQUILIBRADO`, `MAXIMO`, `CRUZADO` ou `TOTAL`)
 * @param eh_qsa verdadeiro em camadas QSA (`full_attention`), falso em camadas GDN (`linear_attention`)
 * @param k índice do sub-bloco cheio dentro da chamada (`0 .. subblocos_cheios - 1`)
 * @param subblocos_cheios total de sub-blocos cheios de `2048` linhas na chamada
 * @return uint32_t quantidade de fatias (`0` quando desligado, `1..2` na QSA, `1..3` na GDN)
 * @llmdoc Com `subblocos_cheios >= 2`, o pipeline cruzado de 2 ondas antecipa a Onda A (`k < subblocos_cheios / 2`)
 *   para rodar na NPU XDNA 2 durante o `MoE` da Onda B da camada anterior: `CRUZADO` cede `3` fatias GDN (`99,5%`) na
 *   Onda A e `2` fatias na Onda B (`2` fatias em toda a QSA); `TOTAL` cede `3` fatias em todos os sub-blocos GDN e `2`
 *   fatias em todos os sub-blocos QSA.
 */
constexpr uint32_t fatias_lookahead_denso_E3(
    ModoLookaheadDensoE3 modo, bool eh_qsa, uint32_t k, uint32_t subblocos_cheios) noexcept {
  if (modo == ModoLookaheadDensoE3::DESLIGADO || subblocos_cheios < 2u || k >= subblocos_cheios)
    return 0u;
  if constexpr (!propriedades_modelo::ENTRADAS_MXFP4_SELETIVO) {
    // No Flash-Next `_lr_urtp` (2,33 ms/fatia N=6144, 1,60 ms N=4096 GDN, 0,51 ms N=1024 QSA vs ~20 ms/sub-bloco GPU):
    // 3 fatias cobrem 99,4% do `in_proj` GDN (6,24 ms) e 95,4% do `in_proj` QSA (5,17 ms) sem troca de PDI.
    if (modo == ModoLookaheadDensoE3::EQUILIBRADO) {
      if (subblocos_cheios == 2u) return 1u;
      return (k > 0u && k + 1u < subblocos_cheios) ? 2u : 1u;
    }
    if (modo == ModoLookaheadDensoE3::MAXIMO || modo == ModoLookaheadDensoE3::TOTAL ||
        modo == ModoLookaheadDensoE3::CRUZADO) {
      return 3u;
    }
    if (modo == ModoLookaheadDensoE3::CONSERVADOR) {
      if (subblocos_cheios == 2u) return (k == 0u) ? 1u : 3u;
      return (k == 0u) ? 2u : 3u;
    }
    if (subblocos_cheios == 2u) return (k == 0u) ? 2u : 3u;
    return 3u;
  }
  if (modo == ModoLookaheadDensoE3::TOTAL || modo == ModoLookaheadDensoE3::CRUZADO ||
      modo == ModoLookaheadDensoE3::MAXIMO) {
    return eh_qsa ? (TEM_FATIA4_QSA_SELETIVO_E3 ? 4u : (TEM_FATIA3_QSA_SELETIVO_E3 ? 3u : 2u)) : 3u;
  }
  if (modo == ModoLookaheadDensoE3::EQUILIBRADO) {
    if (subblocos_cheios == 2u) return 1u;
    return (k > 0u && k + 1u < subblocos_cheios) ? 2u : 1u;
  }
  if (subblocos_cheios == 2u) return (k == 0u) ? 1u : 2u;
  if (eh_qsa) {
    return (k == 0u && modo == ModoLookaheadDensoE3::CONSERVADOR) ? 1u : 2u;
  }
  if (modo == ModoLookaheadDensoE3::CONSERVADOR) {
    if (subblocos_cheios <= 4u) return 2u;
    return (k >= 2u && k + 1u < subblocos_cheios && (k & 1u) == 0u) ? 3u : 2u;
  }
  if (subblocos_cheios <= 4u) {
    return (k == 2u && k + 1u < subblocos_cheios) ? 3u : 2u;
  }
  return (k >= 1u && k + 1u < subblocos_cheios && (k % 3u) != 0u) ? 3u : 2u;
}

/** Bytes totais dos BOs XRT do pipeline lookahead denso zero-drain (`slots_anel` slots `A`/`C` e bancos `B`).
 * @param forma forma validada de `densa_M2048_K2048_N4096.e3`
 * @param slots_anel quantidade ativa de slots do anel coerente (`16` no `Qwen4` e `12` no `Flash-Next` em `>= 112 GiB`; `8` em `48..64 GB`; `4` em `<= 36 GiB`)
 * @param camadas_gdn_compartilhadas camadas GDN cuja fatia `0` (`q|k`) reutiliza `denso.B[s]` sem alocar novo BO
 * @return size_t bytes arredondados a 64 KiB
 * @llmdoc Soma apenas os slots `A`, `C` e os bancos `B` efetivamente alocados para o orçamento ativo da sessão. */
inline size_t bytes_BO_lookahead_denso_E3(const Forma &forma,
                                          uint32_t slots_anel = SLOTS_ATIVOS_ANEL_LOOKAHEAD_DENSO_E3,
                                          size_t camadas_gdn_compartilhadas = 0u) {
  const auto arredondar = [](size_t bytes) { return ((bytes + 65535u) / 65536u) * 65536u; };
  const size_t cap_A = arredondar(static_cast<size_t>(forma.linhas) * forma.reducao / 8u * 9u);
  const size_t cap_B = arredondar(static_cast<size_t>(forma.colunas) * forma.reducao / 8u * 9u);
  const size_t cap_C = arredondar(static_cast<size_t>(forma.linhas) * forma.colunas * 2u);
  const size_t camadas_qsa = size_t(dimensoes_modelo::CAMADAS / dimensoes_modelo::INTERVALO_ATENCAO);
  const size_t camadas_gdn = size_t(dimensoes_modelo::CAMADAS) - camadas_qsa;
  if constexpr (!propriedades_modelo::ENTRADAS_MXFP4_SELETIVO) {
    (void)camadas_gdn_compartilhadas;
    const size_t cap_B_gdn3 = arredondar(static_cast<size_t>(N_FATIA3_GDN_MX_E3) * forma.reducao / 8u * 9u);
    const size_t cap_B_qsa3 = arredondar(static_cast<size_t>(N_FATIA3_QSA_MX_E3) * forma.reducao / 8u * 9u);
    const size_t cap_C_fat2 = arredondar(static_cast<size_t>(forma.linhas) * size_t(N_FATIA3_GDN_MX_E3) * 2u);
    return size_t(slots_anel) * (cap_A + 2u * cap_C + cap_C_fat2) +
           2u * (camadas_gdn + camadas_qsa) * cap_B + camadas_gdn * cap_B_gdn3 + camadas_qsa * cap_B_qsa3;
  }
  const size_t cap_B_qsa3_sel = TEM_FATIA3_QSA_SELETIVO_E3
      ? arredondar(static_cast<size_t>(N_FATIA3_QSA_MX_E3) * forma.reducao / 8u * 9u)
      : 0u;
  const size_t cap_C_qsa3_sel = TEM_FATIA4_QSA_SELETIVO_E3
      ? arredondar(static_cast<size_t>(forma.linhas) * size_t(N_FATIA3_QSA_MX_E3) * 2u)
      : 0u;
  const size_t gdn_dedup = std::min(camadas_gdn_compartilhadas, camadas_gdn);
  const size_t total_b = (3u * camadas_gdn - gdn_dedup) + 2u * camadas_qsa;
  const size_t mult_qsa_extra = (TEM_FATIA3_QSA_SELETIVO_E3 ? 1u : 0u) + (TEM_FATIA4_QSA_SELETIVO_E3 ? 1u : 0u);
  return size_t(slots_anel) * (cap_A + 3u * cap_C + cap_C_qsa3_sel) +
         total_b * cap_B + mult_qsa_extra * camadas_qsa * cap_B_qsa3_sel;
}

/** Ponteiros GPU imutáveis de uma camada (`GDN` ou `QSA`) para pré-formatação zero-pin dos BOs `B` na montagem E3.
 * @llmdoc Quando `peso_b_preformatado == nullptr`, a fatia `0` é formatada diretamente na GPU a partir de `peso_int8`
 *   (tanto `I8` bruto com passo `passo_linha_int8` ou `leiaute_densas::passo_linha_int8(K)`, quanto comprimido sem
 *   perda em `Int8-6b-Patch` quando `bytes_int8_p6b > 0` ou com assinatura mágica no cabeçalho). */
struct EntradaCamadaLookaheadDensoMontagemE3 {
  uint32_t camada = 0;
  bool eh_qsa = false;
  const int8_t *peso_int8 = nullptr;            ///< `gdn.in_proj_qk.peso` / `gdn.in_proj.peso` ou `qsa.entrada_int8.peso` / `qsa.entrada.peso`
  const uint8_t *peso_b_preformatado = nullptr; ///< banco `bfp16ebs8` opcional pré-formatado (`nullptr` = formatação GPU direta)
  const uint8_t *peso_mxfp4 = nullptr;          ///< `gdn.in_proj.peso` (`v|z`) ou `qsa.entrada.peso` (`gate|v`)
  const uint8_t *escala_e8m0 = nullptr;         ///< `gdn.in_proj.escala` ou `qsa.entrada.escala`
  const int8_t *peso_ab_int8 = nullptr;         ///< `gdn.in_proj_ab.peso` (`[96, 2560]` INT8 nas camadas GDN do Flash-Next)
  uint64_t bytes_int8_p6b = 0;                  ///< `> 0` quando `peso_int8` reside comprimido em `Int8-6b-Patch` (`0 ULP`)
  uint32_t passo_linha_int8 = 0;                ///< passo em bytes por linha de `peso_int8` bruto (`0` = `leiaute_densas::passo_linha_int8(K)`)
};

/** Alias de compatibilidade para o descritor de camada do lookahead denso na montagem E3. */
using EntradaCamadaLookaheadDensoE3 = EntradaCamadaLookaheadDensoMontagemE3;

/** Caixa de sinalização coerente GPU↔CPU de 64 B (uma linha de cache por slot do anel, zero falso compartilhamento). */
struct alignas(64) CaixaSinalLookaheadDensoE3 {
  uint64_t seq_a_pronto;    ///< publicado pelo último CTA de `preparar_X_denso_sinalizado_E3` (`__ATOMIC_RELEASE`)
  uint64_t seq_c_pronto;    ///< publicado pelo trabalhador NPU após o último `C.sync(FROM_DEVICE)` (`~0ull` em erro)
  uint64_t seq_slot_livre;  ///< publicado pelo último CTA de `consumir_fatias_lookahead_denso_E3`
  uint32_t ctas_preparo;    ///< contador de CTAs concluídos no preparo de `A[slot]`
  uint32_t ctas_consumo;    ///< contador de CTAs concluídos no consumo de `C[0..num_fatias-1][slot]`
  uint32_t erro_preparo;    ///< bits de erro de quantização de `X` (`1` = NaN/Inf, `2` = expoente 255)
  uint32_t erro_npu;        ///< `!= 0` em falha XRT ou cancelamento
  uint32_t reservado[6];
};
static_assert(sizeof(CaixaSinalLookaheadDensoE3) == 64u,
              "CaixaSinalLookaheadDensoE3 must occupy exactly one 64 B cache line");

/** Item de trabalho enfileirado para o trabalhador NPU persistente. */
struct ItemFilaLookaheadDensoE3 {
  uint32_t camada = 0;
  uint32_t num_fatias = 0;
  uint32_t slot = 0;
  uint64_t seq = 0;
  uint32_t fat_ini = 0;
};

/**
 * Formata sem perda (`δ_W = 0`, `0 ULP`) uma fatia INT8 `[forma.colunas, forma.reducao]` a partir de `desl_linha` em
 * `bfp16ebs8` na ordem física `indice_B` da NPU E3, lendo tanto `I8` bruto quanto `Int8-6b-Patch` comprimido.
 *
 * @param pesos banco INT8 de origem (`I8` bruto ou `CabecalhoBancoInt8Fixo6bPatch`)
 * @param B_out buffer `bfp16ebs8` de saída (`forma.colunas * (forma.reducao / 8) * 9` bytes)
 * @param desl_linha primeira linha dentro de `pesos`
 * @param forma forma validada do artefato E3
 * @param col_validas quantidade de colunas ativas antes do zero-pad (`0` = todas as `forma.colunas`)
 * @param bytes_int8_p6b bytes do banco comprimido `Int8-6b-Patch` quando `> 0` (`0` = autodetectar mágica / `I8` bruto)
 * @param passo_linha_int8 passo em bytes por linha quando `I8` bruto (`0` = `leiaute_densas::passo_linha_int8(forma.reducao)`)
 * @return void
 * @llmdoc Preserva `0 B/lane` de scratch e `0` VGPR/SGPR spill, reconstruindo `bfp16ebs8` bit a bit sobre BOs
 *   registrados efemeramente em modo `CoarseGrained`.
 */
__global__ __launch_bounds__(256) inline void preparar_B_denso_W8_E3(
    const int8_t *pesos, uint8_t *B_out, uint32_t desl_linha, Forma forma, uint32_t col_validas = 0u,
    uint64_t bytes_int8_p6b = 0ull, uint32_t passo_linha_int8 = 0u) {
  const size_t grupos_k8 = static_cast<size_t>(forma.reducao / 8);
  const size_t total = static_cast<size_t>(forma.colunas) * grupos_k8;
  const size_t passo_peso = (passo_linha_int8 != 0u)
      ? static_cast<size_t>(passo_linha_int8)
      : static_cast<size_t>(leiaute_densas::passo_linha_int8(static_cast<uint64_t>(forma.reducao)));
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
    if (col_validas != 0u && col >= col_validas) {
      #pragma unroll
      for (int i = 0; i < 9; ++i) destino[i] = 0u;
      continue;
    }
    int8_t linha[8];
    int8_6b_patch_lossless::ler_oito_hibrido_int8_6b_patch(
        pesos, eh_p6b, visao_p6b, passo_peso, static_cast<size_t>(desl_linha + col), static_cast<size_t>(gk8) * 8u,
        linha);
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
 * Extrai sem perda (`δ_W = 0`) a fatia desintercalada `Q_0..15` (`eh_porta = false`, `h * 512 + [0..256)`) ou
 * `gate_0..15` (`eh_porta = true`, `h * 512 + [256..512)`) de um banco INT8 monolítico `L<cc>.qsa.entrada.peso`
 * (`gdn_mxfp4 == 0`, onde `self_attn.q_proj` permanece intercalado por cabeça em `[0, 8192)`) para `bfp16ebs8`
 * na ordem física `indice_B` da NPU E3.
 *
 * @param pesos banco INT8 monolítico `qsa.entrada.peso` (`I8` bruto ou `Int8-6b-Patch`)
 * @param B_out buffer `bfp16ebs8` de saída (`forma.colunas * (forma.reducao / 8) * 9` bytes)
 * @param eh_porta falso para `Q_0..15` (fatia 0), verdadeiro para `gate_0..15` (fatia 1)
 * @param forma forma validada do artefato `densa_M2048_K2048_N4096`
 * @param bytes_int8_p6b bytes do banco comprimido `Int8-6b-Patch` quando `> 0` (`0` = autodetectar mágica / `I8` bruto)
 * @param passo_linha_int8 passo em bytes por linha quando `I8` bruto (`0` = `leiaute_densas::passo_linha_int8(forma.reducao)`)
 * @return void
 * @llmdoc Desintercala os pares `[DIM_CAB Q, DIM_CAB Gate]` por cabeça `h = 0..15` com `δ_W = 0`, preservando o mesmo
 *   leiaute lógico consumido por `consumir_fatias_lookahead_denso_E3`.
 */
__global__ __launch_bounds__(256) inline void preparar_B_qsa_q_porta_int8_monolitico_E3(
    const int8_t *pesos, uint8_t *B_out, bool eh_porta, Forma forma,
    uint64_t bytes_int8_p6b = 0ull, uint32_t passo_linha_int8 = 0u) {
  constexpr uint32_t DIM_CAB = uint32_t(dimensoes_modelo::ATENCAO_DIM_CABECA);
  const size_t grupos_k8 = static_cast<size_t>(forma.reducao / 8);
  const size_t total = static_cast<size_t>(forma.colunas) * grupos_k8;
  const size_t passo_peso = (passo_linha_int8 != 0u)
      ? static_cast<size_t>(passo_linha_int8)
      : static_cast<size_t>(leiaute_densas::passo_linha_int8(static_cast<uint64_t>(forma.reducao)));
  const bool eh_p6b = (bytes_int8_p6b != 0ull) || int8_6b_patch_lossless::eh_banco_int8_6b_patch(pesos);
  int8_6b_patch_lossless::VisaoInt8Fixo6bPatch visao_p6b{};
  if (eh_p6b) visao_p6b = int8_6b_patch_lossless::abrir_visao_int8_6b_patch(pesos);
  for (size_t item = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       item < total;
       item += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const uint32_t col = static_cast<uint32_t>(item / grupos_k8);
    const uint32_t gk8 = static_cast<uint32_t>(item % grupos_k8);
    const uint32_t h = col / DIM_CAB;
    const uint32_t dentro = col % DIM_CAB;
    const uint32_t lin_src = h * (2u * DIM_CAB) + (eh_porta ? DIM_CAB : 0u) + dentro;
    uint8_t *destino = B_out + indice_B(static_cast<int>(col), static_cast<int>(gk8),
                                        forma.reducao, forma.colunas_unidade) * 9u;
    int8_t linha[8];
    int8_6b_patch_lossless::ler_oito_hibrido_int8_6b_patch(
        pesos, eh_p6b, visao_p6b, passo_peso, static_cast<size_t>(lin_src), static_cast<size_t>(gk8) * 8u, linha);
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
 * Converte FP32 em BF16 round-to-nearest-even preservando NaN canônico nas saídas BF16 compactas de `lookahead_denso`.
 *
 * @param valor escalar FP32 já multiplicado pela escala por canal INT8
 * @return uint16_t representação BF16 arredondada por RNE
 * @llmdoc Usado nos canais compactos `v|z` da GDN e `gate`/`v` da QSA no modo Normal (`gdn_mxfp4 == 0`).
 */
__device__ __forceinline__ uint16_t f32_para_bf16_rne_lookahead_E3(float valor) noexcept {
  const uint32_t bits = __float_as_uint(valor);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

/**
 * Formata sem perda (`δ_W = 0`) uma fatia `[forma.colunas, forma.reducao]` de banco denso `U8_MXFP4_DENSA` +
 * `E8M0_DENSA` (ladrilhado em blocos de 16 linhas por `ladrilhar_densa_mxfp4_n16`) em `bfp16ebs8` na ordem `indice_B`.
 *
 * @param peso_mxfp4 banco `U8_MXFP4_DENSA` (`gdn.in_proj.peso` ou `qsa.entrada.peso`)
 * @param escala_e8m0 banco `E8M0_DENSA` correspondente
 * @param B_out buffer `bfp16ebs8` de saída
 * @param desl_linha primeira linha dentro do banco MXFP4 (`0` ou `4096`, múltiplo de 16)
 * @param forma forma validada do artefato E3
 * @param col_validas quantidade de colunas ativas antes do zero-pad (`0` = todas as `forma.colunas`)
 * @llmdoc Todos os 16 níveis `E2M1 × 2^(E8M0 - 127)` têm mantissa inteira exata em `bfp16ebs8` (`{0, 8, 16, 24, 32,
 *   48, 64, 96}`), de modo que a escala por coluna já fica embutida no peso com erro zero (`escala` de saída = `1,0`).
 */
__global__ __launch_bounds__(256) inline void preparar_B_denso_MXFP4_E3(
    const uint8_t *peso_mxfp4, const uint8_t *escala_e8m0, uint8_t *B_out, uint32_t desl_linha, Forma forma,
    uint32_t col_validas = 0u) {
  static constexpr float TABELA_E2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const size_t grupos_k8 = static_cast<size_t>(forma.reducao / 8);
  const size_t grupos_k32 = static_cast<size_t>(forma.reducao / 32);
  const size_t passo_ladrilho = leiaute_densas::passo_ladrilho_mxfp4(static_cast<uint64_t>(forma.reducao));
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
    if (col_validas != 0u && col >= col_validas) {
      #pragma unroll
      for (int i = 0; i < 9; ++i) destino[i] = 0u;
      continue;
    }
    const uint32_t lin_abs = desl_linha + col;
    const size_t tile_abs = static_cast<size_t>(lin_abs >> 4);
    const size_t l16_abs = static_cast<size_t>(lin_abs & 15u);
    const size_t g32 = static_cast<size_t>(gk8 >> 2);
    const size_t sub4 = static_cast<size_t>(gk8 & 3u) << 2;

    const uint32_t idx_s = static_cast<uint32_t>((tile_abs * grupos_k32 + g32) * 16u + l16_abs);
    const uint32_t e8m0 = eh_delta ? mxfp4_delta_e8m0::ler_escala_delta_e8m0(visao_s, idx_s)
                                   : uint32_t(escala_e8m0[idx_s]);
    const float esc = e8m0 ? __uint_as_float(e8m0 << 23) : __uint_as_float(0x00400000u);
    const uint32_t empacotados = *reinterpret_cast<const uint32_t *>(
        peso_mxfp4 + tile_abs * passo_ladrilho + g32 * 256u + l16_abs * 16u + sub4);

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
 * Codifica a ativação BF16 `X` (`[m_real, K_ENTRADA_E3]` com passo `passo_x`, preenchendo com zeros as linhas de
 * padding `[m_real, forma.linhas)`) no BO mapeado `A_dst` e publica `seq_a_pronto` em escopo de sistema quando o
 * último CTA termina, sem `hipEventSynchronize` no host.
 *
 * @param X ativação BF16 produzida por `HCAtencao` (`m_real` linhas válidas)
 * @param passo_x passo em elementos BF16 entre linhas de `X`
 * @param m_real quantidade de linhas úteis do sub-bloco (`1024 <= m_real <= 2048`)
 * @param A_dst ponteiro GPU do BO mapeado `A[slot]`
 * @param caixa caixa coerente do `slot`
 * @param seq número de sequência monotônico (`>= 1`)
 * @param forma forma validada de `densa_M2048_K2048_N4096.e3`
 * @return void
 * @llmdoc Quando `m_real < 2048`, as linhas `[m_real, 2048)` de `A_dst` são zeradas em LDS antes do store vetorial
 *   `uint4` para que o ladrilho fixo `M = 2048` da NPU não leia lixo nem produza NaN.
 */
__global__ __launch_bounds__(256) inline void preparar_X_denso_sinalizado_E3(
    const uint16_t *X, uint32_t passo_x, uint32_t m_real, uint8_t *A_dst, CaixaSinalLookaheadDensoE3 *caixa,
    uint64_t seq, Forma forma) {
  __shared__ alignas(16) uint8_t lds_a[8][576];
  __shared__ uint32_t lds_erro;
  if (threadIdx.x == 0u) lds_erro = 0u;
  __syncthreads();

  const uint32_t erro_local = codificar_faixa_X_onda576_E3(
      X, passo_x, m_real, A_dst, forma, 0u, static_cast<uint32_t>(forma.linhas / 16), &lds_a[threadIdx.x >> 5][0]);

  if (erro_local) atomicOr(&lds_erro, erro_local);
  __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
  __syncthreads();

  if (threadIdx.x == 0u) {
    if (lds_erro) {
      __scoped_atomic_fetch_or(&caixa->erro_preparo, lds_erro, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    }
    const uint32_t feitos =
        __scoped_atomic_fetch_add(&caixa->ctas_preparo, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_SYSTEM) + 1u;
    if (feitos == gridDim.x) {
      caixa->ctas_preparo = 0u;
      __scoped_atomic_store_n(&caixa->seq_a_pronto, seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
  }
}

/**
 * Aguarda `seq_c_pronto` para o sub-bloco corrente, publica as `num_fatias` (`blockIdx.y = 0 .. num_fatias - 1`) nos
 * leiautes blocados/lineares exatos de `Y` (`PROJECAO`) e libera o slot via `seq_slot_livre`.
 *
 * @param c0 ponteiro GPU de `C[0][slot]` (`q|k` INT8 na GDN; `Q_0..15` INT8 na QSA)
 * @param c1 ponteiro GPU de `C[1][slot]` (`v` na GDN; `gate_0..15` na QSA)
 * @param c2 ponteiro GPU de `C[2][slot]` (`z` na GDN; `k|v` na QSA seletiva/monolítica)
 * @param c3 ponteiro GPU de `C[3][slot]` (`index_qk_proj` na QSA seletiva/monolítica; nulo na GDN)
 * @param caixa caixa coerente do `slot`
 * @param seq sequência monotônica do sub-bloco
 * @param m_real quantidade de linhas úteis do sub-bloco (`1024 <= m_real <= 2048`)
 * @param eh_qsa verdadeiro em camada QSA, falso em camada GDN
 * @param escala_int8 escalas FP32 por canal da fatia `0` (`4096` floats)
 * @param escala_ab escalas FP32 das portas GDN `b|a` quando empacotadas na última fatia
 * @param Y destino FP32 `PROJECAO` (reservado para ao menos `((m_real + 15) / 16) * 16` linhas — `2048` na arena M8B)
 * @param erro_moe latch de erro `moe_grande` verificado em `moe_grande::concluir`
 * @param prazo_ciclos limite de ciclos `__builtin_readsteadycounter` (`20 s`)
 * @param b_m16_ini bloco inicial de `16` linhas (`0` no caminho integral, `metade >> 4` na 2ª metade sobreposta da GDN)
 * @param b_m16_lim_override limite exclusivo de blocos de `16` linhas (`0` usa `ceil(m_real / 16)`)
 * @param ctas_esperados_override total de CTAs consumidores nas duas metades antes de liberar `seq_slot_livre` (`0` usa `gridDim.x * gridDim.y`)
 * @param monolitico_int8 verdadeiro no modo Normal (`gdn_mxfp4 == 0`) do `Qwen4-35B-A3B`, onde todas as fatias vêm de bancos INT8 monolíticos
 * @return void
 * @llmdoc Nos ramos blocados (`F32_GDN_BLOCADA` e `Q_0..15` de `F32_QSA_BLOCADA`), a transposição escreve ladrilhos
 *   completos de `16` linhas (`blocos_m16_ativos = ceil(m_real / 16)`), exigindo que `Y` comporte o múltiplo de `16`
 *   imediatamente superior a `m_real` (garantido pela arena M8B de `2048` linhas); o ramo linear `gate_0..15` da QSA
 *   guarda `tok < m_real`. Quando dividido em duas metades GDN, a 2ª metade roda nos 4 WGPs livres durante a 1ª faixa
 *   compactada da recorrência e somente a última das duas metades publica `seq_slot_livre`.
 */
__global__ __launch_bounds__(256) inline void consumir_fatias_lookahead_denso_E3(
    const uint16_t *c0, const uint16_t *c1, const uint16_t *c2, const uint16_t *c3,
    CaixaSinalLookaheadDensoE3 *caixa, uint64_t seq, uint32_t m_real, bool eh_qsa,
    const float *escala_int8, const float *escala_ab, float *Y, uint32_t *erro_moe, uint64_t prazo_ciclos,
    uint32_t b_m16_ini = 0u, uint32_t b_m16_lim_override = 0u, uint32_t ctas_esperados_override = 0u,
    bool monolitico_int8 = false) {
  constexpr int GRUPOS_CANAIS = N_FAIXA_NPU_E3 / 8;     // 512 ou 768
  constexpr uint32_t ONDAS_CTA = 8u;                    // 8 ondas independentes (0 __syncthreads nos laços)
  const uint32_t blocos_m16_ativos = (m_real + 15u) >> 4;
  union LdsTransposicao {
    float gdn_f32[ONDAS_CTA][32][17];
    uint16_t gdn_bf16[ONDAS_CTA][32][18];
    float qsa_f32[ONDAS_CTA][16][33];
  };
  __shared__ LdsTransposicao lds;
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
        atomicOr(erro_moe, uint32_t(moe_grande::LOOKAHEAD_DENSO_NPU_FALHOU));
        ok = 0u;
      }
    }
    lds_ok = ok;
  }
  __syncthreads();

  if (lds_ok) {
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
    const uint32_t fatia = blockIdx.y;
    const uint16_t *const C = (fatia == 0u) ? c0 : ((fatia == 1u) ? c1 : ((fatia == 2u) ? c2 : c3));

    if (!eh_qsa) {
      constexpr uint32_t QUADS_QK_MX = uint32_t(propriedades_modelo::GDN_LINHAS_QK_INT8 / 32);
      constexpr uint32_t QUADS_AB_MX = uint32_t((2 * dimensoes_modelo::GDN_CABECAS_V) / 32);
      const uint32_t onda = threadIdx.x >> 5;
      const uint32_t lane = threadIdx.x & 31u;
      const uint32_t g_sub = lane >> 3;
      const uint32_t r8 = lane & 7u;
      const uint32_t grupos_canais_fat = (!propriedades_modelo::ENTRADAS_MXFP4_SELETIVO && fatia == 2u)
          ? uint32_t(N_FATIA3_GDN_MX_E3 / 8)
          : uint32_t(GRUPOS_CANAIS);
      const size_t quad_grupos_fat = (!propriedades_modelo::ENTRADAS_MXFP4_SELETIVO && fatia == 2u)
          ? static_cast<size_t>(QUADS_QK_MX + QUADS_AB_MX)
          : static_cast<size_t>(grupos_canais_fat >> 2);
      const uint32_t b_m16_fim = (b_m16_lim_override > 0u && b_m16_lim_override < blocos_m16_ativos)
          ? b_m16_lim_override
          : blocos_m16_ativos;
      const uint32_t blocos_m16_faixa = (b_m16_fim > b_m16_ini) ? (b_m16_fim - b_m16_ini) : 0u;
      const size_t total_quads_fat = static_cast<size_t>(blocos_m16_faixa) * quad_grupos_fat;
      const size_t desl_canal = propriedades_modelo::ENTRADAS_MXFP4_SELETIVO
          ? (static_cast<size_t>(fatia) * static_cast<size_t>(N_FAIXA_NPU_E3))
          : ((fatia < 2u)
                 ? (static_cast<size_t>(dimensoes_modelo::GDN_LINHA_PORTAS) -
                    static_cast<size_t>(fatia + 1u) * static_cast<size_t>(N_FAIXA_NPU_E3))
                 : 0u);
      const bool usar_escala = propriedades_modelo::ENTRADAS_MXFP4_SELETIVO
          ? (monolitico_int8 || (fatia == 0u))
          : (escala_int8 != nullptr);
      const bool compactar_vz_bf16 = propriedades_modelo::ENTRADAS_MXFP4_SELETIVO
          ? ((c2 != nullptr) && (fatia >= 1u))
          : ((c1 != nullptr) && (fatia < 2u) && !usar_escala);
      const float *const escala_fatia = usar_escala ? (escala_int8 + desl_canal) : nullptr;
      using VecU4C = uint32_t __attribute__((ext_vector_type(4)));

      if (compactar_vz_bf16) {
        constexpr size_t BASE_VZ = static_cast<size_t>(2 * dimensoes_modelo::GDN_DIM_QK);
        const uint32_t c_out = lane >> 1;
        const uint32_t off_out = (lane & 1u) << 3;
        const uint32_t pos0 = ((r8 & 1u) << 3) | (r8 >> 1);
        const uint32_t pos1 = pos0 + 4u;
        const uint32_t c_base = g_sub << 3;
        const size_t passo_q = static_cast<size_t>(gridDim.x) * ONDAS_CTA;
        auto carregar_par_vz = [&](size_t q, VecU4C &o0, VecU4C &o1) __attribute__((always_inline)) {
          const uint32_t b_c = b_m16_ini + static_cast<uint32_t>(q / quad_grupos_fat);
          const uint32_t qg_c = static_cast<uint32_t>(q % quad_grupos_fat);
          const size_t off0_c =
              (static_cast<size_t>(2u * b_c) * static_cast<size_t>(grupos_canais_fat) +
               static_cast<size_t>(qg_c) * 4u) * 64u +
              static_cast<size_t>(lane) * 8u;
          o0 = __builtin_nontemporal_load(reinterpret_cast<const VecU4C *>(C + off0_c));
          o1 = __builtin_nontemporal_load(
              reinterpret_cast<const VecU4C *>(C + off0_c + static_cast<size_t>(grupos_canais_fat) * 64u));
        };
        VecU4C r0 = {0u, 0u, 0u, 0u}, r1 = {0u, 0u, 0u, 0u};
        const size_t q_ini = static_cast<size_t>(blockIdx.x) * ONDAS_CTA + onda;
        if (q_ini < total_quads_fat) carregar_par_vz(q_ini, r0, r1);

        for (size_t quad = q_ini; quad < total_quads_fat; quad += passo_q) {
          VecU4C r0_prox = {0u, 0u, 0u, 0u}, r1_prox = {0u, 0u, 0u, 0u};
          if (quad + passo_q < total_quads_fat) carregar_par_vz(quad + passo_q, r0_prox, r1_prox);
          const uint32_t b = b_m16_ini + static_cast<uint32_t>(quad / quad_grupos_fat);
          const uint32_t qg = static_cast<uint32_t>(quad % quad_grupos_fat);

          if (usar_escala) {
            const auto *e = reinterpret_cast<const float4 *>(escala_fatia + (qg * 4u + g_sub) * 8u);
            const float4 e0 = e[0], e1 = e[1];
            float v0[8], v1[8];
            desempacotar_C_u4_em_f32(make_uint4(r0[0], r0[1], r0[2], r0[3]), v0);
            desempacotar_C_u4_em_f32(make_uint4(r1[0], r1[1], r1[2], r1[3]), v1);
            lds.gdn_bf16[onda][c_base + 0u][pos0] = f32_para_bf16_rne_lookahead_E3(v0[0] * e0.x);
            lds.gdn_bf16[onda][c_base + 1u][pos0] = f32_para_bf16_rne_lookahead_E3(v0[1] * e0.y);
            lds.gdn_bf16[onda][c_base + 2u][pos0] = f32_para_bf16_rne_lookahead_E3(v0[2] * e0.z);
            lds.gdn_bf16[onda][c_base + 3u][pos0] = f32_para_bf16_rne_lookahead_E3(v0[3] * e0.w);
            lds.gdn_bf16[onda][c_base + 4u][pos0] = f32_para_bf16_rne_lookahead_E3(v0[4] * e1.x);
            lds.gdn_bf16[onda][c_base + 5u][pos0] = f32_para_bf16_rne_lookahead_E3(v0[5] * e1.y);
            lds.gdn_bf16[onda][c_base + 6u][pos0] = f32_para_bf16_rne_lookahead_E3(v0[6] * e1.z);
            lds.gdn_bf16[onda][c_base + 7u][pos0] = f32_para_bf16_rne_lookahead_E3(v0[7] * e1.w);

            lds.gdn_bf16[onda][c_base + 0u][pos1] = f32_para_bf16_rne_lookahead_E3(v1[0] * e0.x);
            lds.gdn_bf16[onda][c_base + 1u][pos1] = f32_para_bf16_rne_lookahead_E3(v1[1] * e0.y);
            lds.gdn_bf16[onda][c_base + 2u][pos1] = f32_para_bf16_rne_lookahead_E3(v1[2] * e0.z);
            lds.gdn_bf16[onda][c_base + 3u][pos1] = f32_para_bf16_rne_lookahead_E3(v1[3] * e0.w);
            lds.gdn_bf16[onda][c_base + 4u][pos1] = f32_para_bf16_rne_lookahead_E3(v1[4] * e1.x);
            lds.gdn_bf16[onda][c_base + 5u][pos1] = f32_para_bf16_rne_lookahead_E3(v1[5] * e1.y);
            lds.gdn_bf16[onda][c_base + 6u][pos1] = f32_para_bf16_rne_lookahead_E3(v1[6] * e1.z);
            lds.gdn_bf16[onda][c_base + 7u][pos1] = f32_para_bf16_rne_lookahead_E3(v1[7] * e1.w);
          } else {
            lds.gdn_bf16[onda][c_base + 0u][pos0] = static_cast<uint16_t>(r0[0]);
            lds.gdn_bf16[onda][c_base + 1u][pos0] = static_cast<uint16_t>(r0[0] >> 16);
            lds.gdn_bf16[onda][c_base + 2u][pos0] = static_cast<uint16_t>(r0[1]);
            lds.gdn_bf16[onda][c_base + 3u][pos0] = static_cast<uint16_t>(r0[1] >> 16);
            lds.gdn_bf16[onda][c_base + 4u][pos0] = static_cast<uint16_t>(r0[2]);
            lds.gdn_bf16[onda][c_base + 5u][pos0] = static_cast<uint16_t>(r0[2] >> 16);
            lds.gdn_bf16[onda][c_base + 6u][pos0] = static_cast<uint16_t>(r0[3]);
            lds.gdn_bf16[onda][c_base + 7u][pos0] = static_cast<uint16_t>(r0[3] >> 16);

            lds.gdn_bf16[onda][c_base + 0u][pos1] = static_cast<uint16_t>(r1[0]);
            lds.gdn_bf16[onda][c_base + 1u][pos1] = static_cast<uint16_t>(r1[0] >> 16);
            lds.gdn_bf16[onda][c_base + 2u][pos1] = static_cast<uint16_t>(r1[1]);
            lds.gdn_bf16[onda][c_base + 3u][pos1] = static_cast<uint16_t>(r1[1] >> 16);
            lds.gdn_bf16[onda][c_base + 4u][pos1] = static_cast<uint16_t>(r1[2]);
            lds.gdn_bf16[onda][c_base + 5u][pos1] = static_cast<uint16_t>(r1[2] >> 16);
            lds.gdn_bf16[onda][c_base + 6u][pos1] = static_cast<uint16_t>(r1[3]);
            lds.gdn_bf16[onda][c_base + 7u][pos1] = static_cast<uint16_t>(r1[3] >> 16);
          }
          r0 = r0_prox;
          r1 = r1_prox;
          sincronizar_onda_lds_E3();

          uint16_t *base_vz_b = reinterpret_cast<uint16_t *>(
              Y + (static_cast<size_t>(b) * N_TOTAL_ENTRADA_E3 + BASE_VZ) * 16u);
          auto *dst_u4 = reinterpret_cast<VecU4C *>(
              base_vz_b + ((desl_canal - BASE_VZ) + static_cast<size_t>(qg) * 32u) * 16u);
          const uint16_t *p0 = &lds.gdn_bf16[onda][c_out][off_out];
          const uint16_t *p1 = &lds.gdn_bf16[onda][16u + c_out][off_out];
          const VecU4C u0 = {
              uint32_t(p0[0]) | (uint32_t(p0[1]) << 16), uint32_t(p0[2]) | (uint32_t(p0[3]) << 16),
              uint32_t(p0[4]) | (uint32_t(p0[5]) << 16), uint32_t(p0[6]) | (uint32_t(p0[7]) << 16)};
          const VecU4C u1 = {
              uint32_t(p1[0]) | (uint32_t(p1[1]) << 16), uint32_t(p1[2]) | (uint32_t(p1[3]) << 16),
              uint32_t(p1[4]) | (uint32_t(p1[5]) << 16), uint32_t(p1[6]) | (uint32_t(p1[7]) << 16)};
          if (fatia >= 2u) {
            __builtin_nontemporal_store(u0, &dst_u4[lane]);
            __builtin_nontemporal_store(u1, &dst_u4[32u + lane]);
          } else {
            dst_u4[lane] = u0;
            dst_u4[32u + lane] = u1;
          }
          sincronizar_onda_lds_E3();
        }
      } else {
        const uint32_t c_out = lane >> 2;
        const uint32_t off_out = (lane & 3u) << 2;
        const uint32_t pos0 = ((r8 & 1u) << 3) | (r8 >> 1);
        const uint32_t pos1 = pos0 + 4u;
        const uint32_t c_base = g_sub << 3;
        using VecF4NT = float __attribute__((ext_vector_type(4)));
        const size_t passo_q = static_cast<size_t>(gridDim.x) * ONDAS_CTA;
        auto carregar_par_f32 = [&](size_t q, VecU4C &o0, VecU4C &o1) __attribute__((always_inline)) {
          const uint32_t b_c = b_m16_ini + static_cast<uint32_t>(q / quad_grupos_fat);
          const uint32_t qg_c = static_cast<uint32_t>(q % quad_grupos_fat);
          const size_t off0_c =
              (static_cast<size_t>(2u * b_c) * static_cast<size_t>(grupos_canais_fat) +
               static_cast<size_t>(qg_c) * 4u) * 64u +
              static_cast<size_t>(lane) * 8u;
          o0 = __builtin_nontemporal_load(reinterpret_cast<const VecU4C *>(C + off0_c));
          o1 = __builtin_nontemporal_load(
              reinterpret_cast<const VecU4C *>(C + off0_c + static_cast<size_t>(grupos_canais_fat) * 64u));
        };
        VecU4C r0 = {0u, 0u, 0u, 0u}, r1 = {0u, 0u, 0u, 0u};
        const size_t q_ini = static_cast<size_t>(blockIdx.x) * ONDAS_CTA + onda;
        if (q_ini < total_quads_fat) carregar_par_f32(q_ini, r0, r1);

        for (size_t quad = q_ini; quad < total_quads_fat; quad += passo_q) {
          VecU4C r0_prox = {0u, 0u, 0u, 0u}, r1_prox = {0u, 0u, 0u, 0u};
          if (quad + passo_q < total_quads_fat) carregar_par_f32(quad + passo_q, r0_prox, r1_prox);
          const uint32_t b = b_m16_ini + static_cast<uint32_t>(quad / quad_grupos_fat);
          const uint32_t qg = static_cast<uint32_t>(quad % quad_grupos_fat);

          const bool eh_cauda_ab = (!propriedades_modelo::ENTRADAS_MXFP4_SELETIVO && fatia == 2u && qg >= QUADS_QK_MX);
          float4 e0 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
          float4 e1 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
          if (eh_cauda_ab) {
            const auto *e = reinterpret_cast<const float4 *>(escala_ab + ((qg - QUADS_QK_MX) * 4u + g_sub) * 8u);
            e0 = e[0];
            e1 = e[1];
          } else if (usar_escala) {
            const auto *e = reinterpret_cast<const float4 *>(escala_fatia + (qg * 4u + g_sub) * 8u);
            e0 = e[0];
            e1 = e[1];
          }
          float v0[8], v1[8];
          desempacotar_C_u4_em_f32(make_uint4(r0[0], r0[1], r0[2], r0[3]), v0);
          desempacotar_C_u4_em_f32(make_uint4(r1[0], r1[1], r1[2], r1[3]), v1);
          r0 = r0_prox;
          r1 = r1_prox;
          lds.gdn_f32[onda][c_base + 0u][pos0] = v0[0] * e0.x;
          lds.gdn_f32[onda][c_base + 1u][pos0] = v0[1] * e0.y;
          lds.gdn_f32[onda][c_base + 2u][pos0] = v0[2] * e0.z;
          lds.gdn_f32[onda][c_base + 3u][pos0] = v0[3] * e0.w;
          lds.gdn_f32[onda][c_base + 4u][pos0] = v0[4] * e1.x;
          lds.gdn_f32[onda][c_base + 5u][pos0] = v0[5] * e1.y;
          lds.gdn_f32[onda][c_base + 6u][pos0] = v0[6] * e1.z;
          lds.gdn_f32[onda][c_base + 7u][pos0] = v0[7] * e1.w;

          lds.gdn_f32[onda][c_base + 0u][pos1] = v1[0] * e0.x;
          lds.gdn_f32[onda][c_base + 1u][pos1] = v1[1] * e0.y;
          lds.gdn_f32[onda][c_base + 2u][pos1] = v1[2] * e0.z;
          lds.gdn_f32[onda][c_base + 3u][pos1] = v1[3] * e0.w;
          lds.gdn_f32[onda][c_base + 4u][pos1] = v1[4] * e1.x;
          lds.gdn_f32[onda][c_base + 5u][pos1] = v1[5] * e1.y;
          lds.gdn_f32[onda][c_base + 6u][pos1] = v1[6] * e1.z;
          lds.gdn_f32[onda][c_base + 7u][pos1] = v1[7] * e1.w;
          sincronizar_onda_lds_E3();

          const size_t col_y = (!propriedades_modelo::ENTRADAS_MXFP4_SELETIVO && fatia == 2u && qg >= QUADS_QK_MX)
              ? (static_cast<size_t>(dimensoes_modelo::GDN_LINHA_PORTAS) + static_cast<size_t>(qg - QUADS_QK_MX) * 32u)
              : (desl_canal + static_cast<size_t>(qg) * 32u);
          auto *dst_nt = reinterpret_cast<VecF4NT *>(
              Y + (static_cast<size_t>(b) * N_TOTAL_ENTRADA_E3 + col_y) * 16u);
          #pragma unroll
          for (uint32_t s = 0u; s < 4u; ++s) {
            const float *ps = &lds.gdn_f32[onda][s * 8u + c_out][off_out];
            __builtin_nontemporal_store(VecF4NT{ps[0], ps[1], ps[2], ps[3]}, &dst_nt[s * 32u + lane]);
          }
          sincronizar_onda_lds_E3();
        }
      }
    } else if constexpr (!propriedades_modelo::ENTRADAS_MXFP4_SELETIVO) {
      // QSA linear (`ENTRADAS_MXFP4`, Flash-Next): fatia `0..1` (`N=6144`) ou fatia `2` (`N=2048` cobrindo os `1664`
      // canais `[12288, 13952)` = `k + v + indexer`), gravando `gate` e `v` diretamente em BF16 compacto (`δ = 0`).
      constexpr size_t PASSO_QSA = static_cast<size_t>(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA);
      const uint32_t grupos_canais_qsa = (fatia == 2u) ? uint32_t(N_FATIA3_QSA_MX_E3 / 8) : uint32_t(GRUPOS_CANAIS);
      const size_t quad_grupos = (fatia == 2u)
          ? static_cast<size_t>((int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) - 2 * N_FAIXA_NPU_E3) / 32)
          : static_cast<size_t>(GRUPOS_CANAIS / 4);
      const uint32_t blocos_m8_ativos = (m_real + 7u) >> 3;
      const size_t total_quads = static_cast<size_t>(blocos_m8_ativos) * quad_grupos;
      const uint32_t onda_cta = threadIdx.x >> 5;
      const uint32_t lane = threadIdx.x & 31u;
      const uint32_t r = lane >> 2;
      const uint32_t g_sub = lane & 3u;
      const size_t desl_canal = static_cast<size_t>(fatia) * static_cast<size_t>(N_FAIXA_NPU_E3);
      const bool compactar_porta_bf16 = (c1 != nullptr && fatia < 2u);
      const bool compactar_v_bf16 = (c2 != nullptr && fatia == 2u);

      #pragma unroll 4
      for (size_t quad = static_cast<size_t>(blockIdx.x) * 8u + onda_cta;
           quad < total_quads;
           quad += static_cast<size_t>(gridDim.x) * 8u) {
        const uint32_t b = static_cast<uint32_t>(quad / quad_grupos);
        const uint32_t qg_local = static_cast<uint32_t>(quad % quad_grupos);
        const uint32_t grupo = qg_local * 4u + g_sub;
        const uint32_t linha = (b << 3) + r;
        if (linha < m_real) {
          constexpr uint32_t QUADS_CAB_QSA_MX = uint32_t(dimensoes_modelo::ATENCAO_DIM_CABECA / 32);
          constexpr size_t DIM_CAB_QSA_MX = static_cast<size_t>(dimensoes_modelo::ATENCAO_DIM_CABECA);
          constexpr size_t PASSO_CAB_QSA_MX = 2u * DIM_CAB_QSA_MX;
          using VecU4C = uint32_t __attribute__((ext_vector_type(4)));
          const size_t bloco_c = static_cast<size_t>(b) * static_cast<size_t>(grupos_canais_qsa) + grupo;
          const VecU4C vc = __builtin_nontemporal_load(reinterpret_cast<const VecU4C *>(C + bloco_c * 64u + r * 8u));
          const uint4 raw = make_uint4(vc[0], vc[1], vc[2], vc[3]);
          const size_t canal = desl_canal + static_cast<size_t>(grupo) * 8u;
          const bool aplicar_escala_qsa_i8 = (monolitico_int8 && escala_int8 != nullptr);
          if (compactar_porta_bf16 && ((qg_local % (2u * QUADS_CAB_QSA_MX)) >= QUADS_CAB_QSA_MX)) {
            uint4 out_porta = raw;
            if (aplicar_escala_qsa_i8) {
              float vals[8];
              desempacotar_C_u4_em_f32(raw, vals);
              const auto *e = reinterpret_cast<const float4 *>(escala_int8 + canal);
              const float4 e0 = e[0], e1 = e[1];
              const uint16_t b0 = f32_para_bf16_rne_lookahead_E3(vals[0] * e0.x);
              const uint16_t b1 = f32_para_bf16_rne_lookahead_E3(vals[1] * e0.y);
              const uint16_t b2 = f32_para_bf16_rne_lookahead_E3(vals[2] * e0.z);
              const uint16_t b3 = f32_para_bf16_rne_lookahead_E3(vals[3] * e0.w);
              const uint16_t b4 = f32_para_bf16_rne_lookahead_E3(vals[4] * e1.x);
              const uint16_t b5 = f32_para_bf16_rne_lookahead_E3(vals[5] * e1.y);
              const uint16_t b6 = f32_para_bf16_rne_lookahead_E3(vals[6] * e1.z);
              const uint16_t b7 = f32_para_bf16_rne_lookahead_E3(vals[7] * e1.w);
              out_porta = make_uint4(
                  uint32_t(b0) | (uint32_t(b1) << 16),
                  uint32_t(b2) | (uint32_t(b3) << 16),
                  uint32_t(b4) | (uint32_t(b5) << 16),
                  uint32_t(b6) | (uint32_t(b7) << 16));
            }
            const size_t h = canal / PASSO_CAB_QSA_MX;
            const size_t base_porta = h * PASSO_CAB_QSA_MX + DIM_CAB_QSA_MX;
            const size_t dentro_porta = canal - base_porta;
            *reinterpret_cast<uint4 *>(
                reinterpret_cast<uint16_t *>(Y + static_cast<size_t>(linha) * PASSO_QSA + base_porta) + dentro_porta) =
                out_porta;
          } else if (compactar_v_bf16 && qg_local >= 16u && qg_local < 32u) {
            uint4 out_v = raw;
            if (aplicar_escala_qsa_i8) {
              float vals[8];
              desempacotar_C_u4_em_f32(raw, vals);
              const auto *e = reinterpret_cast<const float4 *>(escala_int8 + canal);
              const float4 e0 = e[0], e1 = e[1];
              const uint16_t b0 = f32_para_bf16_rne_lookahead_E3(vals[0] * e0.x);
              const uint16_t b1 = f32_para_bf16_rne_lookahead_E3(vals[1] * e0.y);
              const uint16_t b2 = f32_para_bf16_rne_lookahead_E3(vals[2] * e0.z);
              const uint16_t b3 = f32_para_bf16_rne_lookahead_E3(vals[3] * e0.w);
              const uint16_t b4 = f32_para_bf16_rne_lookahead_E3(vals[4] * e1.x);
              const uint16_t b5 = f32_para_bf16_rne_lookahead_E3(vals[5] * e1.y);
              const uint16_t b6 = f32_para_bf16_rne_lookahead_E3(vals[6] * e1.z);
              const uint16_t b7 = f32_para_bf16_rne_lookahead_E3(vals[7] * e1.w);
              out_v = make_uint4(
                  uint32_t(b0) | (uint32_t(b1) << 16),
                  uint32_t(b2) | (uint32_t(b3) << 16),
                  uint32_t(b4) | (uint32_t(b5) << 16),
                  uint32_t(b6) | (uint32_t(b7) << 16));
            }
            *reinterpret_cast<uint4 *>(
                reinterpret_cast<uint16_t *>(
                    Y + static_cast<size_t>(linha) * PASSO_QSA +
                    static_cast<size_t>(dimensoes_modelo::ATENCAO_DESLOCAMENTO_V)) +
                static_cast<size_t>(grupo - 64u) * 8u) = out_v;
          } else {
            float vals[8];
            desempacotar_C_u4_em_f32(raw, vals);
            if (aplicar_escala_qsa_i8) {
              const auto *e = reinterpret_cast<const float4 *>(escala_int8 + canal);
              const float4 e0 = e[0], e1 = e[1];
              vals[0] *= e0.x; vals[1] *= e0.y; vals[2] *= e0.z; vals[3] *= e0.w;
              vals[4] *= e1.x; vals[5] *= e1.y; vals[6] *= e1.z; vals[7] *= e1.w;
            }
            auto *dst = reinterpret_cast<float4 *>(Y + static_cast<size_t>(linha) * PASSO_QSA + canal);
            dst[0] = make_float4(vals[0], vals[1], vals[2], vals[3]);
            dst[1] = make_float4(vals[4], vals[5], vals[6], vals[7]);
          }
        }
      }
    } else if (fatia == 0u) {
      // QSA fatia 0 (`Q_0..15` INT8): transposição independente por onda (`0` `__syncthreads` no laço) com leitura
      // não-temporal `512 B` no Infinity Fabric e escrita contígua `128 B` por linha.
      constexpr size_t PASSO_QSA = static_cast<size_t>(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA);
      constexpr uint32_t QUADS_CABECA_Q = uint32_t(dimensoes_modelo::ATENCAO_DIM_CABECA / 32); // 8
      constexpr uint32_t PASSO_CABECA_Q_PORTA = uint32_t(2 * dimensoes_modelo::ATENCAO_DIM_CABECA); // 512
      constexpr size_t QUAD_GRUPOS_Q = static_cast<size_t>(GRUPOS_CANAIS / 4); // 128
      const size_t total_quads_q = static_cast<size_t>(blocos_m16_ativos) * QUAD_GRUPOS_Q;
      const uint32_t onda = threadIdx.x >> 5;
      const uint32_t lane = threadIdx.x & 31u;
      const uint32_t g_sub = lane >> 3;
      const uint32_t r8 = lane & 7u;
      const uint32_t paridade = r8 & 1u;
      const uint32_t col0 = (g_sub << 3) + (r8 >> 1);
      const uint32_t col1 = col0 + 4u;
      const uint32_t t_out0 = lane >> 2;
      const uint32_t t_out1 = t_out0 + 8u;
      const uint32_t c8_out = (lane & 3u) << 3;
      using VecU4C = uint32_t __attribute__((ext_vector_type(4)));

      const size_t passo_q_qsa = static_cast<size_t>(gridDim.x) * ONDAS_CTA;
      auto carregar_par_qsa0 = [&](size_t q, VecU4C &o0, VecU4C &o1) __attribute__((always_inline)) {
        const uint32_t b_c = static_cast<uint32_t>(q / QUAD_GRUPOS_Q);
        const uint32_t qg_c = static_cast<uint32_t>(q % QUAD_GRUPOS_Q);
        const size_t off0_c =
            (static_cast<size_t>(2u * b_c) * GRUPOS_CANAIS + static_cast<size_t>(qg_c) * 4u) * 64u +
            static_cast<size_t>(lane) * 8u;
        o0 = __builtin_nontemporal_load(reinterpret_cast<const VecU4C *>(C + off0_c));
        o1 = __builtin_nontemporal_load(
            reinterpret_cast<const VecU4C *>(C + off0_c + static_cast<size_t>(GRUPOS_CANAIS) * 64u));
      };
      VecU4C r0 = {0u, 0u, 0u, 0u}, r1 = {0u, 0u, 0u, 0u};
      const size_t q_ini_qsa = static_cast<size_t>(blockIdx.x) * ONDAS_CTA + onda;
      if (q_ini_qsa < total_quads_q) carregar_par_qsa0(q_ini_qsa, r0, r1);

      for (size_t quad = q_ini_qsa; quad < total_quads_q; quad += passo_q_qsa) {
        VecU4C r0_prox = {0u, 0u, 0u, 0u}, r1_prox = {0u, 0u, 0u, 0u};
        if (quad + passo_q_qsa < total_quads_q) carregar_par_qsa0(quad + passo_q_qsa, r0_prox, r1_prox);
        const uint32_t b = static_cast<uint32_t>(quad / QUAD_GRUPOS_Q);
        const uint32_t qg = static_cast<uint32_t>(quad % QUAD_GRUPOS_Q);
        const uint32_t h = qg / QUADS_CABECA_Q;
        const uint32_t dentro = (qg % QUADS_CABECA_Q) * 32u;
        float v0[8], v1[8];
        desempacotar_C_u4_em_f32(make_uint4(r0[0], r0[1], r0[2], r0[3]), v0);
        desempacotar_C_u4_em_f32(make_uint4(r1[0], r1[1], r1[2], r1[3]), v1);
        r0 = r0_prox;
        r1 = r1_prox;
        const size_t desl_esc_q = monolitico_int8
            ? static_cast<size_t>(h * PASSO_CABECA_Q_PORTA + dentro + g_sub * 8u)
            : static_cast<size_t>((qg * 4u + g_sub) * 8u);
        const auto *e = reinterpret_cast<const float4 *>(escala_int8 + desl_esc_q);
        const float4 e0 = e[0], e1 = e[1];

        lds.qsa_f32[onda][0u + paridade][col0] = v0[0] * e0.x;
        lds.qsa_f32[onda][2u + paridade][col0] = v0[1] * e0.y;
        lds.qsa_f32[onda][4u + paridade][col0] = v0[2] * e0.z;
        lds.qsa_f32[onda][6u + paridade][col0] = v0[3] * e0.w;
        lds.qsa_f32[onda][8u + paridade][col0] = v0[4] * e1.x;
        lds.qsa_f32[onda][10u + paridade][col0] = v0[5] * e1.y;
        lds.qsa_f32[onda][12u + paridade][col0] = v0[6] * e1.z;
        lds.qsa_f32[onda][14u + paridade][col0] = v0[7] * e1.w;

        lds.qsa_f32[onda][0u + paridade][col1] = v1[0] * e0.x;
        lds.qsa_f32[onda][2u + paridade][col1] = v1[1] * e0.y;
        lds.qsa_f32[onda][4u + paridade][col1] = v1[2] * e0.z;
        lds.qsa_f32[onda][6u + paridade][col1] = v1[3] * e0.w;
        lds.qsa_f32[onda][8u + paridade][col1] = v1[4] * e1.x;
        lds.qsa_f32[onda][10u + paridade][col1] = v1[5] * e1.y;
        lds.qsa_f32[onda][12u + paridade][col1] = v1[6] * e1.z;
        lds.qsa_f32[onda][14u + paridade][col1] = v1[7] * e1.w;
        sincronizar_onda_lds_E3();

        const size_t canal_base = static_cast<size_t>(h * PASSO_CABECA_Q_PORTA + dentro + c8_out);
        const float *p0 = &lds.qsa_f32[onda][t_out0][c8_out];
        const float *p1 = &lds.qsa_f32[onda][t_out1][c8_out];
        auto *dst0 = reinterpret_cast<float4 *>(Y + static_cast<size_t>(16u * b + t_out0) * PASSO_QSA + canal_base);
        auto *dst1 = reinterpret_cast<float4 *>(Y + static_cast<size_t>(16u * b + t_out1) * PASSO_QSA + canal_base);
        dst0[0] = make_float4(p0[0], p0[1], p0[2], p0[3]);
        dst0[1] = make_float4(p0[4], p0[5], p0[6], p0[7]);
        dst1[0] = make_float4(p1[0], p1[1], p1[2], p1[3]);
        dst1[1] = make_float4(p1[4], p1[5], p1[6], p1[7]);
        sincronizar_onda_lds_E3();
      }
    } else if (fatia == 1u) {
      // QSA fatia 1 (`gate_0..15` MXFP4): leitura contígua de 4 ladrilhos `8x8` (`512 B`) por onda em `C` e escrita
      // coalescida de `128 B` por linha em `Y` (`escala = 1,0`) sem LDS.
      constexpr size_t PASSO_QSA = static_cast<size_t>(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA);
      constexpr uint32_t DIM_CAB = uint32_t(dimensoes_modelo::ATENCAO_DIM_CABECA); // 256
      constexpr uint32_t GRUPOS_CABECA_Q = DIM_CAB / 8u;                           // 32
      constexpr size_t QUAD_GRUPOS = static_cast<size_t>(GRUPOS_CANAIS / 4);       // 128
      const uint32_t blocos_m8_ativos = (m_real + 7u) >> 3;
      const size_t total_quads = static_cast<size_t>(blocos_m8_ativos) * QUAD_GRUPOS;
      const uint32_t onda_cta = threadIdx.x >> 5;
      const uint32_t lane = threadIdx.x & 31u;
      const uint32_t r = lane >> 2;
      const uint32_t g_sub = lane & 3u;

      #pragma unroll 4
      for (size_t quad = static_cast<size_t>(blockIdx.x) * 8u + onda_cta;
           quad < total_quads;
           quad += static_cast<size_t>(gridDim.x) * 8u) {
        const uint32_t b = static_cast<uint32_t>(quad / QUAD_GRUPOS);
        const uint32_t grupo = static_cast<uint32_t>((quad % QUAD_GRUPOS) * 4u) + g_sub;
        const uint32_t linha = (b << 3) + r;
        if (linha < m_real) {
          using VecU4C = uint32_t __attribute__((ext_vector_type(4)));
          const size_t bloco_c = static_cast<size_t>(b) * GRUPOS_CANAIS + grupo;
          const uint32_t h = grupo / GRUPOS_CABECA_Q;
          const uint32_t dentro = (grupo % GRUPOS_CABECA_Q) * 8u;
          const size_t base_porta = static_cast<size_t>(h * (2u * DIM_CAB) + DIM_CAB);
          const VecU4C vc = __builtin_nontemporal_load(reinterpret_cast<const VecU4C *>(C + bloco_c * 64u + r * 8u));
          VecU4C vc_out = vc;
          if (monolitico_int8) {
            float vals[8];
            desempacotar_C_u4_em_f32(make_uint4(vc[0], vc[1], vc[2], vc[3]), vals);
            const auto *e = reinterpret_cast<const float4 *>(escala_int8 + base_porta + dentro);
            const float4 e0 = e[0], e1 = e[1];
            const uint16_t b0 = f32_para_bf16_rne_lookahead_E3(vals[0] * e0.x);
            const uint16_t b1 = f32_para_bf16_rne_lookahead_E3(vals[1] * e0.y);
            const uint16_t b2 = f32_para_bf16_rne_lookahead_E3(vals[2] * e0.z);
            const uint16_t b3 = f32_para_bf16_rne_lookahead_E3(vals[3] * e0.w);
            const uint16_t b4 = f32_para_bf16_rne_lookahead_E3(vals[4] * e1.x);
            const uint16_t b5 = f32_para_bf16_rne_lookahead_E3(vals[5] * e1.y);
            const uint16_t b6 = f32_para_bf16_rne_lookahead_E3(vals[6] * e1.z);
            const uint16_t b7 = f32_para_bf16_rne_lookahead_E3(vals[7] * e1.w);
            vc_out = VecU4C{
                uint32_t(b0) | (uint32_t(b1) << 16),
                uint32_t(b2) | (uint32_t(b3) << 16),
                uint32_t(b4) | (uint32_t(b5) << 16),
                uint32_t(b6) | (uint32_t(b7) << 16)};
          }
          __builtin_nontemporal_store(
              vc_out,
              reinterpret_cast<VecU4C *>(
                  reinterpret_cast<uint16_t *>(Y + static_cast<size_t>(linha) * PASSO_QSA + base_porta) + dentro));
        }
      }
    } else if (TEM_FATIA3_QSA_SELETIVO_E3 && fatia == 2u) {
      // QSA fatia 2 (`N = 1024`: `k_proj` INT8 `[0, 512)` em `F32_QSA_BLOCADA` por onda sem `__syncthreads` + `v_proj` MXFP4 `[512, 1024)` linear).
      constexpr size_t PASSO_QSA = static_cast<size_t>(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA);
      constexpr uint32_t GRUPOS_QSA3 = uint32_t(N_FATIA3_QSA_MX_E3 / 8);           // 128
      constexpr uint32_t GRUPOS_KV = uint32_t(dimensoes_modelo::ATENCAO_DIM_KV / 8); // 64
      constexpr size_t QUAD_GRUPOS_K = static_cast<size_t>(GRUPOS_KV / 4u);         // 16
      const size_t total_quads_k = static_cast<size_t>(blocos_m16_ativos) * QUAD_GRUPOS_K;
      const uint32_t onda_cta = threadIdx.x >> 5;
      const uint32_t lane = threadIdx.x & 31u;
      const uint32_t g_sub_k = lane >> 3;
      const uint32_t r8_k = lane & 7u;
      const uint32_t paridade = r8_k & 1u;
      const uint32_t col0 = (g_sub_k << 3) + (r8_k >> 1);
      const uint32_t col1 = col0 + 4u;
      const uint32_t t_out0 = lane >> 2;
      const uint32_t t_out1 = t_out0 + 8u;
      const uint32_t c8_out = (lane & 3u) << 3;
      const float *const esc_k = escala_int8 +
          (monolitico_int8 ? dimensoes_modelo::ATENCAO_LINHAS_Q_PORTA : dimensoes_modelo::ATENCAO_DIM);
      using VecU4C = uint32_t __attribute__((ext_vector_type(4)));

      for (size_t quad = static_cast<size_t>(blockIdx.x) * ONDAS_CTA + onda_cta;
           quad < total_quads_k;
           quad += static_cast<size_t>(gridDim.x) * ONDAS_CTA) {
        const uint32_t b = static_cast<uint32_t>(quad / QUAD_GRUPOS_K);
        const uint32_t qg = static_cast<uint32_t>(quad % QUAD_GRUPOS_K);
        const size_t off0 =
            (static_cast<size_t>(2u * b) * GRUPOS_QSA3 + static_cast<size_t>(qg) * 4u) * 64u +
            static_cast<size_t>(lane) * 8u;
        const size_t off1 = off0 + static_cast<size_t>(GRUPOS_QSA3) * 64u;
        const VecU4C r0 = __builtin_nontemporal_load(reinterpret_cast<const VecU4C *>(C + off0));
        const VecU4C r1 = __builtin_nontemporal_load(reinterpret_cast<const VecU4C *>(C + off1));
        float v0[8], v1[8];
        desempacotar_C_u4_em_f32(make_uint4(r0[0], r0[1], r0[2], r0[3]), v0);
        desempacotar_C_u4_em_f32(make_uint4(r1[0], r1[1], r1[2], r1[3]), v1);
        const auto *e = reinterpret_cast<const float4 *>(esc_k + (qg * 4u + g_sub_k) * 8u);
        const float4 e0 = e[0], e1 = e[1];

        lds.qsa_f32[onda_cta][0u + paridade][col0] = v0[0] * e0.x;
        lds.qsa_f32[onda_cta][2u + paridade][col0] = v0[1] * e0.y;
        lds.qsa_f32[onda_cta][4u + paridade][col0] = v0[2] * e0.z;
        lds.qsa_f32[onda_cta][6u + paridade][col0] = v0[3] * e0.w;
        lds.qsa_f32[onda_cta][8u + paridade][col0] = v0[4] * e1.x;
        lds.qsa_f32[onda_cta][10u + paridade][col0] = v0[5] * e1.y;
        lds.qsa_f32[onda_cta][12u + paridade][col0] = v0[6] * e1.z;
        lds.qsa_f32[onda_cta][14u + paridade][col0] = v0[7] * e1.w;

        lds.qsa_f32[onda_cta][0u + paridade][col1] = v1[0] * e0.x;
        lds.qsa_f32[onda_cta][2u + paridade][col1] = v1[1] * e0.y;
        lds.qsa_f32[onda_cta][4u + paridade][col1] = v1[2] * e0.z;
        lds.qsa_f32[onda_cta][6u + paridade][col1] = v1[3] * e0.w;
        lds.qsa_f32[onda_cta][8u + paridade][col1] = v1[4] * e1.x;
        lds.qsa_f32[onda_cta][10u + paridade][col1] = v1[5] * e1.y;
        lds.qsa_f32[onda_cta][12u + paridade][col1] = v1[6] * e1.z;
        lds.qsa_f32[onda_cta][14u + paridade][col1] = v1[7] * e1.w;
        sincronizar_onda_lds_E3();

        const size_t canal_base =
            static_cast<size_t>(dimensoes_modelo::ATENCAO_LINHAS_Q_PORTA) + static_cast<size_t>(qg) * 32u + c8_out;
        const float *p0 = &lds.qsa_f32[onda_cta][t_out0][c8_out];
        const float *p1 = &lds.qsa_f32[onda_cta][t_out1][c8_out];
        auto *dst0 = reinterpret_cast<float4 *>(Y + static_cast<size_t>(16u * b + t_out0) * PASSO_QSA + canal_base);
        auto *dst1 = reinterpret_cast<float4 *>(Y + static_cast<size_t>(16u * b + t_out1) * PASSO_QSA + canal_base);
        dst0[0] = make_float4(p0[0], p0[1], p0[2], p0[3]);
        dst0[1] = make_float4(p0[4], p0[5], p0[6], p0[7]);
        dst1[0] = make_float4(p1[0], p1[1], p1[2], p1[3]);
        dst1[1] = make_float4(p1[4], p1[5], p1[6], p1[7]);
        sincronizar_onda_lds_E3();
      }

      constexpr size_t QUAD_GRUPOS_V = static_cast<size_t>(GRUPOS_KV / 4u); // 16
      const uint32_t blocos_m8_ativos = (m_real + 7u) >> 3;
      const size_t total_quads_v = static_cast<size_t>(blocos_m8_ativos) * QUAD_GRUPOS_V;
      const uint32_t r = lane >> 2;
      const uint32_t g_sub = lane & 3u;

      #pragma unroll 4
      for (size_t quad = static_cast<size_t>(blockIdx.x) * 8u + onda_cta;
           quad < total_quads_v;
           quad += static_cast<size_t>(gridDim.x) * 8u) {
        const uint32_t b = static_cast<uint32_t>(quad / QUAD_GRUPOS_V);
        const uint32_t grupo_v = static_cast<uint32_t>((quad % QUAD_GRUPOS_V) * 4u) + g_sub;
        const uint32_t linha = (b << 3) + r;
        if (linha < m_real) {
          const size_t bloco_c = static_cast<size_t>(b) * GRUPOS_QSA3 + (GRUPOS_KV + grupo_v);
          const VecU4C vc = __builtin_nontemporal_load(reinterpret_cast<const VecU4C *>(C + bloco_c * 64u + r * 8u));
          uint4 vc_v_out = make_uint4(vc[0], vc[1], vc[2], vc[3]);
          if (monolitico_int8) {
            float vals[8];
            desempacotar_C_u4_em_f32(vc_v_out, vals);
            const auto *e = reinterpret_cast<const float4 *>(
                escala_int8 + dimensoes_modelo::ATENCAO_DESLOCAMENTO_V + static_cast<size_t>(grupo_v) * 8u);
            const float4 e0 = e[0], e1 = e[1];
            const uint16_t b0 = f32_para_bf16_rne_lookahead_E3(vals[0] * e0.x);
            const uint16_t b1 = f32_para_bf16_rne_lookahead_E3(vals[1] * e0.y);
            const uint16_t b2 = f32_para_bf16_rne_lookahead_E3(vals[2] * e0.z);
            const uint16_t b3 = f32_para_bf16_rne_lookahead_E3(vals[3] * e0.w);
            const uint16_t b4 = f32_para_bf16_rne_lookahead_E3(vals[4] * e1.x);
            const uint16_t b5 = f32_para_bf16_rne_lookahead_E3(vals[5] * e1.y);
            const uint16_t b6 = f32_para_bf16_rne_lookahead_E3(vals[6] * e1.z);
            const uint16_t b7 = f32_para_bf16_rne_lookahead_E3(vals[7] * e1.w);
            vc_v_out = make_uint4(
                uint32_t(b0) | (uint32_t(b1) << 16),
                uint32_t(b2) | (uint32_t(b3) << 16),
                uint32_t(b4) | (uint32_t(b5) << 16),
                uint32_t(b6) | (uint32_t(b7) << 16));
          }
          *reinterpret_cast<uint4 *>(
              reinterpret_cast<uint16_t *>(
                  Y + static_cast<size_t>(linha) * PASSO_QSA +
                  static_cast<size_t>(dimensoes_modelo::ATENCAO_DESLOCAMENTO_V)) +
              static_cast<size_t>(grupo_v) * 8u) = vc_v_out;
        }
      }
    } else if constexpr (TEM_FATIA4_QSA_SELETIVO_E3) {
      // QSA fatia 3 (`index_qk_proj` INT8, `INDEXADOR_LINHAS = 640` linear em `[ATENCAO_DESLOCAMENTO_INDEXADOR, ATENCAO_LINHAS_ENTRADA)`).
      constexpr size_t PASSO_QSA = static_cast<size_t>(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA);
      constexpr uint32_t GRUPOS_QSA4 = uint32_t(N_FATIA3_QSA_MX_E3 / 8);
      constexpr size_t QUAD_GRUPOS_IDX = static_cast<size_t>(dimensoes_modelo::INDEXADOR_LINHAS / 32);
      const uint32_t blocos_m8_ativos = (m_real + 7u) >> 3;
      const size_t total_quads_idx = static_cast<size_t>(blocos_m8_ativos) * QUAD_GRUPOS_IDX;
      const uint32_t onda_cta = threadIdx.x >> 5;
      const uint32_t lane = threadIdx.x & 31u;
      const uint32_t r = lane >> 2;
      const uint32_t g_sub = lane & 3u;
      const float *const esc_idx = escala_int8 +
          (monolitico_int8
               ? dimensoes_modelo::ATENCAO_DESLOCAMENTO_INDEXADOR
               : (dimensoes_modelo::ATENCAO_DIM + dimensoes_modelo::ATENCAO_DIM_KV));

      #pragma unroll 4
      for (size_t quad = static_cast<size_t>(blockIdx.x) * 8u + onda_cta;
           quad < total_quads_idx;
           quad += static_cast<size_t>(gridDim.x) * 8u) {
        const uint32_t b = static_cast<uint32_t>(quad / QUAD_GRUPOS_IDX);
        const uint32_t grupo = static_cast<uint32_t>((quad % QUAD_GRUPOS_IDX) * 4u) + g_sub;
        const uint32_t linha = (b << 3) + r;
        if (linha < m_real) {
          using VecU4C = uint32_t __attribute__((ext_vector_type(4)));
          const size_t bloco_c = static_cast<size_t>(b) * GRUPOS_QSA4 + grupo;
          const VecU4C vc = __builtin_nontemporal_load(reinterpret_cast<const VecU4C *>(C + bloco_c * 64u + r * 8u));
          float vals[8];
          desempacotar_C_u4_em_f32(make_uint4(vc[0], vc[1], vc[2], vc[3]), vals);
          const auto *e = reinterpret_cast<const float4 *>(esc_idx + grupo * 8u);
          const float4 e0 = e[0], e1 = e[1];
          auto *dst = reinterpret_cast<float4 *>(
              Y + static_cast<size_t>(linha) * PASSO_QSA +
              static_cast<size_t>(dimensoes_modelo::ATENCAO_DESLOCAMENTO_INDEXADOR) +
              static_cast<size_t>(grupo) * 8u);
          dst[0] = make_float4(vals[0] * e0.x, vals[1] * e0.y, vals[2] * e0.z, vals[3] * e0.w);
          dst[1] = make_float4(vals[4] * e1.x, vals[5] * e1.y, vals[6] * e1.z, vals[7] * e1.w);
        }
      }
    }
  }
  __syncthreads();

  if (threadIdx.x == 0u) {
    const uint32_t total_ctas = (ctas_esperados_override > 0u)
        ? ctas_esperados_override
        : (gridDim.x * gridDim.y);
    const uint32_t feitos =
        __scoped_atomic_fetch_add(&caixa->ctas_consumo, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_SYSTEM) + 1u;
    if (feitos == total_ctas) {
      caixa->ctas_consumo = 0u;
      __scoped_atomic_store_n(&caixa->seq_slot_livre, seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
  }
}

}  // namespace cadeia_NPU_E3
