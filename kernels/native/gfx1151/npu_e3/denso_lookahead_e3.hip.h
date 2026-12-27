/**
 * Pipeline lookahead zero-drain na NPU XDNA 2 para as projeções densas de entrada (`30` GDN + `10` QSA) no prefill.
 *
 * Responsabilidades:
 * - pré-formatar sem perda (`δ_W = 0`) na montagem da sessão E3 até `3` fatias `[4096, 2048]` por camada GDN
 *   (`q|k` INT8, `v` MXFP4 e `z` MXFP4) e até `2` fatias `[4096, 2048]` por camada QSA (`Q_0..15` INT8 e
 *   `gate_0..15` MXFP4) em BOs XRT `host_only` (`0 B` de VRAM permanente retida);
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
 * @llmdoc Compilado exclusivamente no Windows (`_WIN32`, onde XRT é obrigatório nos modelos Qwen). Qualquer erro de
 *   quantização, `wait2`, `ERT` ou prazo sinaliza `erro_npu`/`erro_preparo` na caixa coerente, desbloqueia
 *   imediatamente o consumidor GPU com `moe_grande::LOOKAHEAD_DENSO_NPU_FALHOU` e registra falha na sessão E3
 *   (fail-loud, sem fallback silencioso).
 */
#pragma once
#ifndef _WIN32
#error "denso_lookahead_e3 requires native Windows with XRT"
#endif

#include "cadeia_e3.hip.h"
#include "metadados_e3.hip.h"
#include "recursos_e3.hip.h"
#include "../leiaute_densas.h"
#include "../f4_moe_grande/roteamento.h"
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace cadeia_NPU_E3 {

/** @llmdoc Capacidade do anel coerente (cobre até `16 × 2048 = 32768` tokens por chamada M8B sem reuso intra-camada). */
inline constexpr uint32_t SLOTS_ANEL_LOOKAHEAD_DENSO_E3 = 16u;

/** @llmdoc Máximo de fatias por sub-bloco (`3` na GDN do Qwen4 e `3` na GDN + QSA do Flash-Next `_lr_urtp`). */
inline constexpr uint32_t FATIAS_MAX_LOOKAHEAD_DENSO_E3 = 3u;

/** @llmdoc Canais `N` da 3ª fatia GDN (`q|k` `[0, 4096)`) no `Qwen3.8-Flash-Next` (`ENTRADAS_MXFP4`). */
inline constexpr int N_FATIA3_GDN_MX_E3 = int(propriedades_modelo::GDN_LINHAS_QK_INT8);

/** @llmdoc Canais `N` da 3ª fatia QSA (`[12288, 13312)` no Flash-Next; `k_proj|v_proj` `512+512=1024` no Qwen4). */
inline constexpr int N_FATIA3_QSA_MX_E3 = 1024;

/** @llmdoc Verdadeiro quando a QSA seletiva (`Qwen4-35B-A3B`) empacota `k_proj` INT8 + `v_proj` MXFP4 (`512+512=1024`) na 3ª fatia `_lr_urtp`. */
inline constexpr bool TEM_FATIA3_QSA_SELETIVO_E3 =
    propriedades_modelo::ENTRADAS_MXFP4_SELETIVO &&
    (2 * int(dimensoes_modelo::ATENCAO_DIM_KV) == N_FATIA3_QSA_MX_E3) &&
    (int(dimensoes_modelo::ATENCAO_DIM_KV) % 128 == 0);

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
    return eh_qsa ? (TEM_FATIA3_QSA_SELETIVO_E3 ? 3u : 2u) : 3u;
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

/** Bytes totais dos BOs XRT do pipeline lookahead denso zero-drain (`16` slots `A`, `3 × 16` slots `C` e bancos `B`).
 * @param forma forma validada de `densa_M2048_K2048_N4096.e3`
 * @return size_t bytes arredondados a 64 KiB */
inline size_t bytes_BO_lookahead_denso_E3(const Forma &forma) {
  const auto arredondar = [](size_t bytes) { return ((bytes + 65535u) / 65536u) * 65536u; };
  const size_t cap_A = arredondar(static_cast<size_t>(forma.linhas) * forma.reducao / 8u * 9u);
  const size_t cap_B = arredondar(static_cast<size_t>(forma.colunas) * forma.reducao / 8u * 9u);
  const size_t cap_C = arredondar(static_cast<size_t>(forma.linhas) * forma.colunas * 2u);
  const size_t camadas_qsa = size_t(dimensoes_modelo::CAMADAS / dimensoes_modelo::INTERVALO_ATENCAO);
  const size_t camadas_gdn = size_t(dimensoes_modelo::CAMADAS) - camadas_qsa;
  if constexpr (!propriedades_modelo::ENTRADAS_MXFP4_SELETIVO) {
    const size_t cap_B_gdn3 = arredondar(static_cast<size_t>(N_FATIA3_GDN_MX_E3) * forma.reducao / 8u * 9u);
    const size_t cap_B_qsa3 = arredondar(static_cast<size_t>(N_FATIA3_QSA_MX_E3) * forma.reducao / 8u * 9u);
    const size_t cap_C_fat2 = arredondar(static_cast<size_t>(forma.linhas) * size_t(N_FATIA3_GDN_MX_E3) * 2u);
    return size_t(SLOTS_ANEL_LOOKAHEAD_DENSO_E3) * (cap_A + 2u * cap_C + cap_C_fat2) +
           2u * (camadas_gdn + camadas_qsa) * cap_B + camadas_gdn * cap_B_gdn3 + camadas_qsa * cap_B_qsa3;
  }
  const size_t cap_B_qsa3_sel = TEM_FATIA3_QSA_SELETIVO_E3
      ? arredondar(static_cast<size_t>(N_FATIA3_QSA_MX_E3) * forma.reducao / 8u * 9u)
      : 0u;
  const size_t total_b = 3u * camadas_gdn + 2u * camadas_qsa;
  return size_t(SLOTS_ANEL_LOOKAHEAD_DENSO_E3) * (cap_A + size_t(FATIAS_MAX_LOOKAHEAD_DENSO_E3) * cap_C) +
         total_b * cap_B + camadas_qsa * cap_B_qsa3_sel;
}

/** Ponteiros GPU imutáveis de uma camada (`GDN` ou `QSA`) para pré-formatação dos BOs `B` na montagem da sessão E3. */
struct EntradaCamadaLookaheadDensoMontagemE3 {
  uint32_t camada = 0;
  bool eh_qsa = false;
  const int8_t *peso_int8 = nullptr;           ///< `gdn.in_proj_qk.peso` ou `qsa.entrada_int8.peso`
  const uint8_t *peso_b_preformatado = nullptr; ///< `L00.gdn.in_proj_npu_b` opcional já formatado na carga
  const uint8_t *peso_mxfp4 = nullptr;         ///< `gdn.in_proj.peso` (`v|z`) ou `qsa.entrada.peso` (`gate|v`)
  const uint8_t *escala_e8m0 = nullptr;        ///< `gdn.in_proj.escala` ou `qsa.entrada.escala`
};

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
 * Formata sem perda (`δ_W = 0`) uma fatia INT8 `[forma.colunas, forma.reducao]` a partir de `desl_linha` em `bfp16ebs8`
 * na ordem física `indice_B` da NPU E3.
 *
 * @param pesos banco INT8 de origem (`gdn.in_proj_qk` ou `qsa.entrada_int8`)
 * @param B_out buffer `bfp16ebs8` de saída (`forma.colunas * (forma.reducao / 8) * 9` bytes)
 * @param desl_linha primeira linha dentro de `pesos`
 * @param forma forma validada do artefato E3
 */
__global__ __launch_bounds__(256) inline void preparar_B_denso_W8_E3(
    const int8_t *pesos, uint8_t *B_out, uint32_t desl_linha, Forma forma) {
  const size_t grupos_k8 = static_cast<size_t>(forma.reducao / 8);
  const size_t total = static_cast<size_t>(forma.colunas) * grupos_k8;
  const size_t passo_peso = leiaute_densas::passo_linha_int8(static_cast<uint64_t>(forma.reducao));
  for (size_t item = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       item < total;
       item += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const uint32_t col = static_cast<uint32_t>(item / grupos_k8);
    const uint32_t gk8 = static_cast<uint32_t>(item % grupos_k8);
    const int8_t *linha = pesos + static_cast<size_t>(desl_linha + col) * passo_peso + static_cast<size_t>(gk8) * 8u;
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
 * Formata sem perda (`δ_W = 0`) uma fatia `[forma.colunas, forma.reducao]` de banco denso `U8_MXFP4_DENSA` +
 * `E8M0_DENSA` (ladrilhado em blocos de 16 linhas por `ladrilhar_densa_mxfp4_n16`) em `bfp16ebs8` na ordem `indice_B`.
 *
 * @param peso_mxfp4 banco `U8_MXFP4_DENSA` (`gdn.in_proj.peso` ou `qsa.entrada.peso`)
 * @param escala_e8m0 banco `E8M0_DENSA` correspondente
 * @param B_out buffer `bfp16ebs8` de saída
 * @param desl_linha primeira linha dentro do banco MXFP4 (`0` ou `4096`, múltiplo de 16)
 * @param forma forma validada do artefato E3
 * @llmdoc Todos os 16 níveis `E2M1 × 2^(E8M0 - 127)` têm mantissa inteira exata em `bfp16ebs8` (`{0, 8, 16, 24, 32,
 *   48, 64, 96}`), de modo que a escala por coluna já fica embutida no peso com erro zero (`escala` de saída = `1,0`).
 */
__global__ __launch_bounds__(256) inline void preparar_B_denso_MXFP4_E3(
    const uint8_t *peso_mxfp4, const uint8_t *escala_e8m0, uint8_t *B_out, uint32_t desl_linha, Forma forma) {
  static constexpr float TABELA_E2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const size_t grupos_k8 = static_cast<size_t>(forma.reducao / 8);
  const size_t grupos_k32 = static_cast<size_t>(forma.reducao / 32);
  const size_t passo_ladrilho = leiaute_densas::passo_ladrilho_mxfp4(static_cast<uint64_t>(forma.reducao));
  const size_t total = static_cast<size_t>(forma.colunas) * grupos_k8;

  for (size_t item = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       item < total;
       item += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const uint32_t col = static_cast<uint32_t>(item / grupos_k8);
    const uint32_t gk8 = static_cast<uint32_t>(item % grupos_k8);
    const uint32_t lin_abs = desl_linha + col;
    const size_t tile_abs = static_cast<size_t>(lin_abs >> 4);
    const size_t l16_abs = static_cast<size_t>(lin_abs & 15u);
    const size_t g32 = static_cast<size_t>(gk8 >> 2);
    const size_t sub4 = static_cast<size_t>(gk8 & 3u) << 2;

    const uint32_t e8m0 = uint32_t(escala_e8m0[(tile_abs * grupos_k32 + g32) * 16u + l16_abs]);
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
  constexpr uint32_t GRUPOS_CTA = 16u;
  __shared__ alignas(16) uint8_t lds_a[GRUPOS_CTA][144];
  __shared__ uint32_t lds_erro;
  if (threadIdx.x == 0u) lds_erro = 0u;
  __syncthreads();

  const size_t grupos_k = static_cast<size_t>(forma.reducao / 8);
  const size_t blocos_m16 = static_cast<size_t>(forma.linhas / 16);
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
      b = static_cast<int>(tile / grupos_k);
      grupo_K = static_cast<int>(tile % grupos_k);
      const uint32_t linha = static_cast<uint32_t>(16 * b) + tl;
      uint8_t *slot_lds = &lds_a[g][tl * 9u];
      if (linha >= m_real) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) slot_lds[i] = 0u;
      } else {
        const uint4 pacote = *reinterpret_cast<const uint4 *>(
            X + static_cast<size_t>(linha) * static_cast<size_t>(passo_x) + static_cast<size_t>(grupo_K) * 8u);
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
      const int b0 = static_cast<int>(tile_base / grupos_k);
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
 * @param c1 ponteiro GPU de `C[1][slot]` (`v` MXFP4 na GDN; `gate_0..15` MXFP4 na QSA)
 * @param c2 ponteiro GPU de `C[2][slot]` (`z` MXFP4 na GDN; nulo ou não usado na QSA)
 * @param caixa caixa coerente do `slot`
 * @param seq sequência monotônica do sub-bloco
 * @param m_real quantidade de linhas úteis do sub-bloco (`1024 <= m_real <= 2048`)
 * @param eh_qsa verdadeiro em camada QSA, falso em camada GDN
 * @param escala_int8 escalas FP32 por canal da fatia `0` (`4096` floats)
 * @param Y destino FP32 `PROJECAO` (reservado para ao menos `((m_real + 15) / 16) * 16` linhas — `2048` na arena M8B)
 * @param erro_moe latch de erro `moe_grande` verificado em `moe_grande::concluir`
 * @param prazo_ciclos limite de ciclos `__builtin_readsteadycounter` (`20 s`)
 * @return void
 * @llmdoc Nos ramos blocados (`F32_GDN_BLOCADA` e `Q_0..15` de `F32_QSA_BLOCADA`), a transposição escreve ladrilhos
 *   completos de `16` linhas (`blocos_m16_ativos = ceil(m_real / 16)`), exigindo que `Y` comporte o múltiplo de `16`
 *   imediatamente superior a `m_real` (garantido pela arena M8B de `2048` linhas); o ramo linear `gate_0..15` da QSA
 *   guarda `tok < m_real`.
 */
__global__ __launch_bounds__(256) inline void consumir_fatias_lookahead_denso_E3(
    const uint16_t *c0, const uint16_t *c1, const uint16_t *c2,
    CaixaSinalLookaheadDensoE3 *caixa, uint64_t seq, uint32_t m_real, bool eh_qsa,
    const float *escala_int8, float *Y, uint32_t *erro_moe, uint64_t prazo_ciclos) {
  constexpr int GRUPOS_CANAIS = N_FAIXA_NPU_E3 / 8;     // 512
  constexpr uint32_t PARES_CTA = 4u;                    // 4 pares de 2 ondas (64 threads/par)
  const uint32_t blocos_m16_ativos = (m_real + 15u) >> 4;
  union LdsTransposicao {
    float gdn_quad[PARES_CTA][32][17];
    uint16_t gdn_quad_bf16[PARES_CTA][32][18];
    float qsa_quad[PARES_CTA][16][33];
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
    const uint16_t *const C = (fatia == 0u) ? c0 : ((fatia == 1u) ? c1 : c2);

    if (!eh_qsa) {
      const uint32_t par = threadIdx.x >> 6;
      const uint32_t tid64 = threadIdx.x & 63u;
      const uint32_t meia = tid64 >> 5;
      const uint32_t lane = tid64 & 31u;
      const uint32_t g_sub = lane >> 3;
      const uint32_t r8 = lane & 7u;
      const uint32_t c_out = tid64 >> 2;
      const uint32_t off_out = (tid64 & 3u) << 2;
      const uint32_t grupos_canais_fat = (!propriedades_modelo::ENTRADAS_MXFP4_SELETIVO && fatia == 2u)
          ? uint32_t(N_FATIA3_GDN_MX_E3 / 8)
          : uint32_t(GRUPOS_CANAIS);
      const size_t quad_grupos_fat = static_cast<size_t>(grupos_canais_fat >> 2);
      const size_t total_quads_fat = static_cast<size_t>(blocos_m16_ativos) * quad_grupos_fat;
      const size_t desl_canal = propriedades_modelo::ENTRADAS_MXFP4_SELETIVO
          ? (static_cast<size_t>(fatia) * static_cast<size_t>(N_FAIXA_NPU_E3))
          : ((fatia < 2u)
                 ? (static_cast<size_t>(dimensoes_modelo::GDN_LINHA_PORTAS) -
                    static_cast<size_t>(fatia + 1u) * static_cast<size_t>(N_FAIXA_NPU_E3))
                 : 0u);
      const bool usar_escala = propriedades_modelo::ENTRADAS_MXFP4_SELETIVO
          ? (fatia == 0u)
          : (escala_int8 != nullptr);
      const bool compactar_vz_bf16 = propriedades_modelo::ENTRADAS_MXFP4_SELETIVO
          ? ((c2 != nullptr) && !usar_escala)
          : ((c1 != nullptr) && (fatia < 2u) && !usar_escala);
      const float *const escala_fatia = usar_escala ? (escala_int8 + desl_canal) : nullptr;

      if (compactar_vz_bf16) {
        constexpr size_t BASE_VZ = static_cast<size_t>(2 * dimensoes_modelo::GDN_DIM_QK);
        const size_t passo_q = static_cast<size_t>(gridDim.x) * PARES_CTA;
        auto carregar_c_gdn = [&](size_t q) __attribute__((always_inline)) -> uint4 {
          const uint32_t b = static_cast<uint32_t>(q / quad_grupos_fat);
          const uint32_t qg = static_cast<uint32_t>(q % quad_grupos_fat);
          const size_t off_c =
              (static_cast<size_t>(2u * b + meia) * static_cast<size_t>(grupos_canais_fat) +
               static_cast<size_t>(qg) * 4u) * 64u +
              static_cast<size_t>(lane) * 8u;
          return *reinterpret_cast<const uint4 *>(C + off_c);
        };
        const size_t q0 = static_cast<size_t>(blockIdx.x) * PARES_CTA + par;
        uint4 raw_cur = (q0 < total_quads_fat) ? carregar_c_gdn(q0) : make_uint4(0u, 0u, 0u, 0u);
        for (size_t base_q = static_cast<size_t>(blockIdx.x) * PARES_CTA;
             base_q < total_quads_fat;
             base_q += passo_q) {
          const size_t quad = base_q + par;
          const size_t quad_prox = quad + passo_q;
          const uint4 raw_prox = (quad_prox < total_quads_fat) ? carregar_c_gdn(quad_prox) : make_uint4(0u, 0u, 0u, 0u);
          if (quad < total_quads_fat) {
            const uint4 raw = raw_cur;
            const uint32_t pos_t16 = ((r8 & 1u) << 3) | ((meia << 2) + (r8 >> 1));
            const uint32_t c_base = g_sub << 3;
            lds.gdn_quad_bf16[par][c_base + 0u][pos_t16] = static_cast<uint16_t>(raw.x);
            lds.gdn_quad_bf16[par][c_base + 1u][pos_t16] = static_cast<uint16_t>(raw.x >> 16);
            lds.gdn_quad_bf16[par][c_base + 2u][pos_t16] = static_cast<uint16_t>(raw.y);
            lds.gdn_quad_bf16[par][c_base + 3u][pos_t16] = static_cast<uint16_t>(raw.y >> 16);
            lds.gdn_quad_bf16[par][c_base + 4u][pos_t16] = static_cast<uint16_t>(raw.z);
            lds.gdn_quad_bf16[par][c_base + 5u][pos_t16] = static_cast<uint16_t>(raw.z >> 16);
            lds.gdn_quad_bf16[par][c_base + 6u][pos_t16] = static_cast<uint16_t>(raw.w);
            lds.gdn_quad_bf16[par][c_base + 7u][pos_t16] = static_cast<uint16_t>(raw.w >> 16);
          }
          raw_cur = raw_prox;
          __syncthreads();
          if (quad < total_quads_fat) {
            const uint32_t b = static_cast<uint32_t>(quad / quad_grupos_fat);
            const uint32_t qg = static_cast<uint32_t>(quad % quad_grupos_fat);
            uint16_t *base_vz_b = reinterpret_cast<uint16_t *>(
                Y + (static_cast<size_t>(b) * N_TOTAL_ENTRADA_E3 + BASE_VZ) * 16u);
            auto *destino_bf16 = reinterpret_cast<uint2 *>(
                base_vz_b + ((desl_canal - BASE_VZ) + static_cast<size_t>(qg) * 32u) * 16u);
            const uint16_t *p0 = &lds.gdn_quad_bf16[par][c_out][off_out];
            const uint16_t *p1 = &lds.gdn_quad_bf16[par][16u + c_out][off_out];
            destino_bf16[tid64] = make_uint2(
                uint32_t(p0[0]) | (uint32_t(p0[1]) << 16),
                uint32_t(p0[2]) | (uint32_t(p0[3]) << 16));
            destino_bf16[64u + tid64] = make_uint2(
                uint32_t(p1[0]) | (uint32_t(p1[1]) << 16),
                uint32_t(p1[2]) | (uint32_t(p1[3]) << 16));
          }
          __syncthreads();
        }
      } else {
        const size_t passo_q = static_cast<size_t>(gridDim.x) * PARES_CTA;
        auto carregar_c_gdn_f32 = [&](size_t q) __attribute__((always_inline)) -> uint4 {
          const uint32_t b = static_cast<uint32_t>(q / quad_grupos_fat);
          const uint32_t qg = static_cast<uint32_t>(q % quad_grupos_fat);
          const size_t off_c =
              (static_cast<size_t>(2u * b + meia) * static_cast<size_t>(grupos_canais_fat) +
               static_cast<size_t>(qg) * 4u) * 64u +
              static_cast<size_t>(lane) * 8u;
          return *reinterpret_cast<const uint4 *>(C + off_c);
        };
        const size_t q0 = static_cast<size_t>(blockIdx.x) * PARES_CTA + par;
        uint4 raw_cur = (q0 < total_quads_fat) ? carregar_c_gdn_f32(q0) : make_uint4(0u, 0u, 0u, 0u);
        for (size_t base_q = static_cast<size_t>(blockIdx.x) * PARES_CTA;
             base_q < total_quads_fat;
             base_q += passo_q) {
          const size_t quad = base_q + par;
          const size_t quad_prox = quad + passo_q;
          const uint4 raw_prox = (quad_prox < total_quads_fat) ? carregar_c_gdn_f32(quad_prox) : make_uint4(0u, 0u, 0u, 0u);
          if (quad < total_quads_fat) {
            const uint32_t qg = static_cast<uint32_t>(quad % quad_grupos_fat);
            float valores[8];
            desempacotar_C_u4_em_f32(raw_cur, valores);
            float4 e0 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            float4 e1 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            if (usar_escala) {
              const auto *e = reinterpret_cast<const float4 *>(escala_fatia + (qg * 4u + g_sub) * 8u);
              e0 = e[0];
              e1 = e[1];
            }
            const uint32_t pos_t16 = ((r8 & 1u) << 3) | ((meia << 2) + (r8 >> 1));
            const uint32_t c_base = g_sub << 3;
            lds.gdn_quad[par][c_base + 0u][pos_t16] = valores[0] * e0.x;
            lds.gdn_quad[par][c_base + 1u][pos_t16] = valores[1] * e0.y;
            lds.gdn_quad[par][c_base + 2u][pos_t16] = valores[2] * e0.z;
            lds.gdn_quad[par][c_base + 3u][pos_t16] = valores[3] * e0.w;
            lds.gdn_quad[par][c_base + 4u][pos_t16] = valores[4] * e1.x;
            lds.gdn_quad[par][c_base + 5u][pos_t16] = valores[5] * e1.y;
            lds.gdn_quad[par][c_base + 6u][pos_t16] = valores[6] * e1.z;
            lds.gdn_quad[par][c_base + 7u][pos_t16] = valores[7] * e1.w;
          }
          raw_cur = raw_prox;
          __syncthreads();
          if (quad < total_quads_fat) {
            const uint32_t b = static_cast<uint32_t>(quad / quad_grupos_fat);
            const uint32_t qg = static_cast<uint32_t>(quad % quad_grupos_fat);
            auto *destino = reinterpret_cast<float4 *>(
                Y + (static_cast<size_t>(b) * N_TOTAL_ENTRADA_E3 + desl_canal + static_cast<size_t>(qg) * 32u) * 16u);
            const float *p0 = &lds.gdn_quad[par][c_out][off_out];
            const float *p1 = &lds.gdn_quad[par][16u + c_out][off_out];
            destino[tid64] = make_float4(p0[0], p0[1], p0[2], p0[3]);
            destino[64u + tid64] = make_float4(p1[0], p1[1], p1[2], p1[3]);
          }
          __syncthreads();
        }
      }
    } else if constexpr (!propriedades_modelo::ENTRADAS_MXFP4_SELETIVO) {
      // QSA linear (`ENTRADAS_MXFP4`, Flash-Next): fatia `0..1` (`N=6144`) ou fatia `2` (`N=1024`, `[12288, 13312)`),
      // lida em quartetos `512 B` coalescidos em `C` e escrita contiguamente (`128 B` por linha em `Y`) sem LDS.
      constexpr size_t PASSO_QSA = static_cast<size_t>(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA);
      const uint32_t grupos_canais_qsa = (fatia == 2u) ? uint32_t(N_FATIA3_QSA_MX_E3 / 8) : uint32_t(GRUPOS_CANAIS);
      const size_t quad_grupos = static_cast<size_t>(grupos_canais_qsa / 4u);
      const uint32_t blocos_m8_ativos = (m_real + 7u) >> 3;
      const size_t total_quads = static_cast<size_t>(blocos_m8_ativos) * quad_grupos;
      const uint32_t onda_cta = threadIdx.x >> 5;
      const uint32_t lane = threadIdx.x & 31u;
      const uint32_t r = lane >> 2;
      const uint32_t g_sub = lane & 3u;
      const size_t desl_canal = static_cast<size_t>(fatia) * static_cast<size_t>(N_FAIXA_NPU_E3);

      #pragma unroll 4
      for (size_t quad = static_cast<size_t>(blockIdx.x) * 8u + onda_cta;
           quad < total_quads;
           quad += static_cast<size_t>(gridDim.x) * 8u) {
        const uint32_t b = static_cast<uint32_t>(quad / quad_grupos);
        const uint32_t grupo = static_cast<uint32_t>((quad % quad_grupos) * 4u) + g_sub;
        const uint32_t linha = (b << 3) + r;
        if (linha < m_real) {
          const size_t bloco_c = static_cast<size_t>(b) * static_cast<size_t>(grupos_canais_qsa) + grupo;
          float vals[8];
          desempacotar_C_u4_em_f32(*reinterpret_cast<const uint4 *>(C + bloco_c * 64u + r * 8u), vals);
          const size_t canal = desl_canal + static_cast<size_t>(grupo) * 8u;
          auto *dst = reinterpret_cast<float4 *>(Y + static_cast<size_t>(linha) * PASSO_QSA + canal);
          dst[0] = make_float4(vals[0], vals[1], vals[2], vals[3]);
          dst[1] = make_float4(vals[4], vals[5], vals[6], vals[7]);
        }
      }
    } else if (fatia == 0u) {
      // QSA fatia 0 (`Q_0..15` INT8): leitura `512 B` por onda no Infinity Fabric + escrita contígua `128 B` por linha.
      constexpr size_t PASSO_QSA = static_cast<size_t>(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA);
      constexpr uint32_t QUADS_CABECA_Q = uint32_t(dimensoes_modelo::ATENCAO_DIM_CABECA / 32); // 8
      constexpr uint32_t PASSO_CABECA_Q_PORTA = uint32_t(2 * dimensoes_modelo::ATENCAO_DIM_CABECA); // 512
      constexpr size_t QUAD_GRUPOS_Q = static_cast<size_t>(GRUPOS_CANAIS / 4); // 128
      const size_t total_quads_q = static_cast<size_t>(blocos_m16_ativos) * QUAD_GRUPOS_Q;
      const uint32_t par = threadIdx.x >> 6;
      const uint32_t tid64 = threadIdx.x & 63u;
      const uint32_t meia = tid64 >> 5;
      const uint32_t lane = tid64 & 31u;
      const uint32_t g_sub = lane >> 3;
      const uint32_t r8 = lane & 7u;
      const uint32_t t_out = tid64 >> 2;
      const uint32_t c8_out = (tid64 & 3u) << 3;

      const size_t passo_qq = static_cast<size_t>(gridDim.x) * PARES_CTA;
      auto carregar_c_qsa0 = [&](size_t q) __attribute__((always_inline)) -> uint4 {
        const uint32_t b = static_cast<uint32_t>(q / QUAD_GRUPOS_Q);
        const uint32_t qg = static_cast<uint32_t>(q % QUAD_GRUPOS_Q);
        const size_t off_c =
            (static_cast<size_t>(2u * b + meia) * GRUPOS_CANAIS + static_cast<size_t>(qg) * 4u) * 64u +
            static_cast<size_t>(lane) * 8u;
        return *reinterpret_cast<const uint4 *>(C + off_c);
      };
      const size_t qq0 = static_cast<size_t>(blockIdx.x) * PARES_CTA + par;
      uint4 raw_q_cur = (qq0 < total_quads_q) ? carregar_c_qsa0(qq0) : make_uint4(0u, 0u, 0u, 0u);

      for (size_t base_q = static_cast<size_t>(blockIdx.x) * PARES_CTA;
           base_q < total_quads_q;
           base_q += passo_qq) {
        const size_t quad = base_q + par;
        const size_t quad_prox = quad + passo_qq;
        const uint4 raw_q_prox = (quad_prox < total_quads_q) ? carregar_c_qsa0(quad_prox) : make_uint4(0u, 0u, 0u, 0u);
        if (quad < total_quads_q) {
          const uint32_t qg = static_cast<uint32_t>(quad % QUAD_GRUPOS_Q);
          float valores[8];
          desempacotar_C_u4_em_f32(raw_q_cur, valores);
          const auto *e = reinterpret_cast<const float4 *>(escala_int8 + (qg * 4u + g_sub) * 8u);
          const float4 e0 = e[0], e1 = e[1];
          const uint32_t paridade = r8 & 1u;
          const uint32_t col32 = (g_sub << 3) + ((meia << 2) + (r8 >> 1));
          lds.qsa_quad[par][0u + paridade][col32] = valores[0] * e0.x;
          lds.qsa_quad[par][2u + paridade][col32] = valores[1] * e0.y;
          lds.qsa_quad[par][4u + paridade][col32] = valores[2] * e0.z;
          lds.qsa_quad[par][6u + paridade][col32] = valores[3] * e0.w;
          lds.qsa_quad[par][8u + paridade][col32] = valores[4] * e1.x;
          lds.qsa_quad[par][10u + paridade][col32] = valores[5] * e1.y;
          lds.qsa_quad[par][12u + paridade][col32] = valores[6] * e1.z;
          lds.qsa_quad[par][14u + paridade][col32] = valores[7] * e1.w;
        }
        raw_q_cur = raw_q_prox;
        __syncthreads();
        if (quad < total_quads_q) {
          const uint32_t b = static_cast<uint32_t>(quad / QUAD_GRUPOS_Q);
          const uint32_t qg = static_cast<uint32_t>(quad % QUAD_GRUPOS_Q);
          const uint32_t h = qg / QUADS_CABECA_Q;
          const uint32_t dentro = (qg % QUADS_CABECA_Q) * 32u;
          const size_t canal_base = static_cast<size_t>(h * PASSO_CABECA_Q_PORTA + dentro + c8_out);
          const size_t tok_fisico = static_cast<size_t>(16u * b + t_out);
          const float *p = &lds.qsa_quad[par][t_out][c8_out];
          auto *dst = reinterpret_cast<float4 *>(Y + tok_fisico * PASSO_QSA + canal_base);
          dst[0] = make_float4(p[0], p[1], p[2], p[3]);
          dst[1] = make_float4(p[4], p[5], p[6], p[7]);
        }
        __syncthreads();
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
          const size_t bloco_c = static_cast<size_t>(b) * GRUPOS_CANAIS + grupo;
          const uint32_t h = grupo / GRUPOS_CABECA_Q;
          const uint32_t dentro = (grupo % GRUPOS_CABECA_Q) * 8u;
          const size_t base_porta = static_cast<size_t>(h * (2u * DIM_CAB) + DIM_CAB);
          *reinterpret_cast<uint4 *>(
              reinterpret_cast<uint16_t *>(Y + static_cast<size_t>(linha) * PASSO_QSA + base_porta) + dentro) =
              *reinterpret_cast<const uint4 *>(C + bloco_c * 64u + r * 8u);
        }
      }
    } else if constexpr (TEM_FATIA3_QSA_SELETIVO_E3) {
      // QSA fatia 2 (`N = 1024`: `k_proj` INT8 `[0, 512)` em `F32_QSA_BLOCADA` + `v_proj` MXFP4 `[512, 1024)` linear).
      constexpr size_t PASSO_QSA = static_cast<size_t>(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA);
      constexpr uint32_t GRUPOS_QSA3 = uint32_t(N_FATIA3_QSA_MX_E3 / 8);           // 128
      constexpr uint32_t GRUPOS_KV = uint32_t(dimensoes_modelo::ATENCAO_DIM_KV / 8); // 64
      constexpr size_t QUAD_GRUPOS_K = static_cast<size_t>(GRUPOS_KV / 4u);         // 16
      const size_t total_quads_k = static_cast<size_t>(blocos_m16_ativos) * QUAD_GRUPOS_K;
      const uint32_t par = threadIdx.x >> 6;
      const uint32_t tid64 = threadIdx.x & 63u;
      const uint32_t meia = tid64 >> 5;
      const uint32_t lane_k = tid64 & 31u;
      const uint32_t g_sub_k = lane_k >> 3;
      const uint32_t r8_k = lane_k & 7u;
      const uint32_t t_out = tid64 >> 2;
      const uint32_t c8_out = (tid64 & 3u) << 3;
      const float *const esc_k = escala_int8 + dimensoes_modelo::ATENCAO_DIM;

      for (size_t base_q = static_cast<size_t>(blockIdx.x) * PARES_CTA;
           base_q < total_quads_k;
           base_q += static_cast<size_t>(gridDim.x) * PARES_CTA) {
        const size_t quad = base_q + par;
        if (quad < total_quads_k) {
          const uint32_t b = static_cast<uint32_t>(quad / QUAD_GRUPOS_K);
          const uint32_t qg = static_cast<uint32_t>(quad % QUAD_GRUPOS_K);
          const size_t off_c =
              (static_cast<size_t>(2u * b + meia) * GRUPOS_QSA3 + static_cast<size_t>(qg) * 4u) * 64u +
              static_cast<size_t>(lane_k) * 8u;
          float valores[8];
          desempacotar_C_u4_em_f32(*reinterpret_cast<const uint4 *>(C + off_c), valores);
          const auto *e = reinterpret_cast<const float4 *>(esc_k + (qg * 4u + g_sub_k) * 8u);
          const float4 e0 = e[0], e1 = e[1];
          const uint32_t paridade = r8_k & 1u;
          const uint32_t col32 = (g_sub_k << 3) + ((meia << 2) + (r8_k >> 1));
          lds.qsa_quad[par][0u + paridade][col32] = valores[0] * e0.x;
          lds.qsa_quad[par][2u + paridade][col32] = valores[1] * e0.y;
          lds.qsa_quad[par][4u + paridade][col32] = valores[2] * e0.z;
          lds.qsa_quad[par][6u + paridade][col32] = valores[3] * e0.w;
          lds.qsa_quad[par][8u + paridade][col32] = valores[4] * e1.x;
          lds.qsa_quad[par][10u + paridade][col32] = valores[5] * e1.y;
          lds.qsa_quad[par][12u + paridade][col32] = valores[6] * e1.z;
          lds.qsa_quad[par][14u + paridade][col32] = valores[7] * e1.w;
        }
        __syncthreads();
        if (quad < total_quads_k) {
          const uint32_t b = static_cast<uint32_t>(quad / QUAD_GRUPOS_K);
          const uint32_t qg = static_cast<uint32_t>(quad % QUAD_GRUPOS_K);
          const size_t canal_base =
              static_cast<size_t>(dimensoes_modelo::ATENCAO_LINHAS_Q_PORTA) + static_cast<size_t>(qg) * 32u + c8_out;
          const size_t tok_fisico = static_cast<size_t>(16u * b + t_out);
          const float *p = &lds.qsa_quad[par][t_out][c8_out];
          auto *dst = reinterpret_cast<float4 *>(Y + tok_fisico * PASSO_QSA + canal_base);
          dst[0] = make_float4(p[0], p[1], p[2], p[3]);
          dst[1] = make_float4(p[4], p[5], p[6], p[7]);
        }
        __syncthreads();
      }

      constexpr size_t QUAD_GRUPOS_V = static_cast<size_t>(GRUPOS_KV / 4u); // 16
      const uint32_t blocos_m8_ativos = (m_real + 7u) >> 3;
      const size_t total_quads_v = static_cast<size_t>(blocos_m8_ativos) * QUAD_GRUPOS_V;
      const uint32_t onda_cta = threadIdx.x >> 5;
      const uint32_t lane = threadIdx.x & 31u;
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
          *reinterpret_cast<uint4 *>(
              reinterpret_cast<uint16_t *>(
                  Y + static_cast<size_t>(linha) * PASSO_QSA +
                  static_cast<size_t>(dimensoes_modelo::ATENCAO_DESLOCAMENTO_V)) +
              static_cast<size_t>(grupo_v) * 8u) =
              *reinterpret_cast<const uint4 *>(C + bloco_c * 64u + r * 8u);
        }
      }
    }
  }
  __syncthreads();

  if (threadIdx.x == 0u) {
    const uint32_t total_ctas = gridDim.x * gridDim.y;
    const uint32_t feitos =
        __scoped_atomic_fetch_add(&caixa->ctas_consumo, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_SYSTEM) + 1u;
    if (feitos == total_ctas) {
      caixa->ctas_consumo = 0u;
      __scoped_atomic_store_n(&caixa->seq_slot_livre, seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
  }
}

}  // namespace cadeia_NPU_E3
