/**
 * Pipeline zero-drain na NPU XDNA 2 para a Metade B completa do MoE (`shared_expert` integral `GU + SwiGLU + DN K=512`
 * e lotes agrupados `moe_G8_M256` / `moe_G8_M512` dos especialistas roteados mais quentes da CSR), unificado sobre o
 * `xclbin` MemTile-residente `_lr_urtp` (`0,00 ms` de troca de PDI, `1×` leitura de DRAM de `B` por matriz e `0 B` de
 * VRAM persistente adicional).
 *
 * Responsabilidades:
 * - pré-formatar sem perda (`δ_W = 0`) na montagem da sessão E3 os pesos `MXFP4 + E8M0/Delta-E8M0` de `gate|up`
 *   (`[1024, 2048]`) e `down` (`[2048, 512]`) do `shared_expert` das 40 camadas em BOs XRT `host_only`;
 * - executar `shared_expert` em chamada única `M=8192` (`28,87 TOPS` GU / `21,55 TOPS` DN), `M=4096` ou `M=2048`, com
 *   ponte `SwiGLU + quant A_dn` (`<= 96` VGPRs, `1,15 KiB` LDS) em stream HIP dedicado de alta prioridade sem roubar
 *   ocupação de `calcular_porta_expansao` / `calcular_reducao` nem watts de CPU;
 * - preparar em paralelo (`144 B` coalescidos no Infinity Fabric) `A_gu`, `B_gu` e `B_dn` dos lotes agrupados de 8
 *   slots (`M_tile = 256` ou `512`) selecionados na própria CTA da CSR (`PlanoMoENPU`), executando `GU + SwiGLU + DN`
 *   em pipeline contínuo software-intercalado na NPU XDNA 2 durante os ~18–20 ms do MoE na GPU;
 * - desempacotar `C_dn` em leituras sequenciais de `512 B` para o miolo livre de `s.parcelas` em VRAM e somar todas as
 *   contribuições (`shared` + especialistas roteados da NPU) de forma determinística e sem atômicos FP32 em uma única
 *   passada `acumular_moe_npu_camada_E3`.
 *
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc Compilado exclusivamente no Windows (`_WIN32`, onde XRT é obrigatório nos modelos Qwen). Qualquer falha de
 *   quantização, `wait2`, `ERT` ou prazo sinaliza `erro_npu`/`erro_preparo` na caixa coerente, desbloqueia
 *   imediatamente o consumidor GPU com `SHARED_NPU_FALHOU`/`MOE_ROTEADO_NPU_FALHOU` e registra falha na sessão E3.
 */
#pragma once
#ifndef _WIN32
#error "shared_expert_e3 requires native Windows with XRT"
#endif

#include "cadeia_e3.hip.h"
#include "metadados_e3.hip.h"
#include "recursos_e3.hip.h"
#include "../mxfp4_delta_e8m0.h"
#include "../f4_moe_grande/roteamento.h"
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#ifndef __HIP_DEVICE_COMPILE__
#include <windows.h>
#endif

namespace cadeia_NPU_E3 {

/** @llmdoc Largura K da projeção fundida `gate|up` (`OCULTO = 2048`). */
inline constexpr int K_SHARED_GU_E3 = dimensoes_modelo::OCULTO;
/** @llmdoc Canais N da projeção fundida `gate|up` (`2 * MOE_INTERMEDIARIO = 1024`). */
inline constexpr int N_SHARED_GU_E3 = 2 * dimensoes_modelo::MOE_INTERMEDIARIO;
/** @llmdoc Largura K da projeção `down` (`MOE_INTERMEDIARIO = 512`). */
inline constexpr int K_SHARED_DN_E3 = dimensoes_modelo::MOE_INTERMEDIARIO;
/** @llmdoc Canais N da projeção `down` (`OCULTO = 2048`). */
inline constexpr int N_SHARED_DN_E3 = dimensoes_modelo::OCULTO;

/** @llmdoc Macro-slots do `shared_expert`: cada macro-slot comporta até `8192` linhas (`4 × 2048`), cobrindo `S = 1..16` sem reuso intra-camada. */
inline constexpr uint32_t SLOTS_ANEL_SHARED_E3 = 8u;
/** @llmdoc Capacidade máxima de linhas por macro-slot do `shared_expert` (`8192`). */
inline constexpr uint32_t LINHAS_MACRO_SHARED_E3 = 8192u;

/** @llmdoc Slots do anel de lotes agrupados (`8` especialistas por lote) do MoE roteado na NPU (`20` slots > `MAX_LOTES_MOE_NPU`). */
inline constexpr uint32_t SLOTS_ANEL_MOE_ROTEADO_E3 = 20u;
/** @llmdoc Especialistas agrupados por chamada XRT de MoE roteado (`8`). */
inline constexpr uint32_t GRUPOS_MOE_ROTEADO_E3 = moe_grande::SLOTS_POR_LOTE_MOE_NPU;
/** @llmdoc Altura máxima de linhas por especialista num slot do anel de MoE roteado (`512`). */
inline constexpr uint32_t M_MAX_SLOT_MOE_ROTEADO_E3 = 512u;
/** @llmdoc Quantidade de especialistas roteados mais quentes por camada pré-formatados e pré-sincronizados em `B_pool` (`0 B` de `B.sync` em runtime). */
inline constexpr uint32_t E_CACHE_MOE_ROTEADO_E3 = 128u;

/** @llmdoc Verdadeiro nos modelos cuja geometria MoE é suportada pelo `xclbin` universal `_lr_urtp`. */
inline constexpr bool MODELO_SUPORTA_SHARED_E3 =
    propriedades_modelo::ENTRADAS_MXFP4_SELETIVO &&
    (K_SHARED_GU_E3 == 2048) && (N_SHARED_GU_E3 == 1024) &&
    (K_SHARED_DN_E3 == 512) && (N_SHARED_DN_E3 == 2048);

/** Nome de um contrato `.e3` MemTile-residente `_lr_urtp` denso (`shared_expert`). */
inline std::string nome_metadados_densa_lr_urtp_E3(int m, int k, int n) {
  return "densa_M" + std::to_string(m) + "_K" + std::to_string(k) + "_N" + std::to_string(n) + "_lr_urtp.e3";
}

/** Nome do contrato `.e3` `M=2048` de `shared_gate_up` (compatibilidade de conferência). */
inline std::string nome_metadados_shared_gu_E3() {
  return nome_metadados_densa_lr_urtp_E3(LINHAS_BLOCO_E3, K_SHARED_GU_E3, N_SHARED_GU_E3);
}

/** Nome de um contrato `.e3` MemTile-residente `_lr_urtp` de MoE agrupado (`G=8`). */
inline std::string nome_metadados_moe_lr_urtp_E3(int m_exp, int k, int n) {
  return "moe_G" + std::to_string(GRUPOS_MOE_ROTEADO_E3) + "_M" + std::to_string(m_exp) +
         "_K" + std::to_string(k) + "_N" + std::to_string(n) + "_lr_urtp.e3";
}

/** Ponteiros GPU dos bancos MXFP4 ladrilhados, escalas (`E8M0` ou `Delta-E8M0`) e roteador BF16 de uma camada MoE. */
struct EntradaCamadaSharedMontagemE3 {
  uint32_t camada = 0;
  const uint8_t *gate_w = nullptr;
  const uint8_t *gate_s = nullptr;
  const uint8_t *up_w = nullptr;
  const uint8_t *up_s = nullptr;
  const uint8_t *down_w = nullptr;
  const uint8_t *down_s = nullptr;
  const uint16_t *roteador_w = nullptr;
};

/** Caixa coerente de 64 B de um macro-slot do `shared_expert` (`GU -> ponte GPU single-stream -> DN -> acúmulo 512 B`). */
struct alignas(64) CaixaSinalSharedE3 {
  uint64_t seq_a_pronto;     ///< publicado quando todos os sub-blocos do macro-slot terminaram `preparar_X_shared_sinalizado_E3`
  uint64_t seq_c_gu_pronto;  ///< publicado por `fio_sync_volta` após `C_gu.sync(FROM_DEVICE)` (`~0ull` em erro)
  uint64_t seq_a_dn_pronto;  ///< publicado por `ponte_swiglu_camada_gpu_E3` em `fluxo` (`~0ull` em erro)
  uint64_t seq_vram_pronto;  ///< publicado por `fio_sync_volta` após `C_dn.sync(FROM_DEVICE)` (`~0ull` em erro)
  uint64_t seq_slot_livre;   ///< publicado por `acumular_moe_npu_camada_E3` ao concluir a leitura `512 B` de `C_dn`
  uint32_t ctas_preparo;     ///< contador de CTAs concluídos nos sub-blocos do macro-slot
  uint32_t ctas_ponte;       ///< contador de CTAs concluídos em `ponte_swiglu_camada_gpu_E3`
  uint32_t erro_preparo;     ///< bits de erro de quantização (`1` = NaN/Inf, `2` = expoente 255)
  uint32_t erro_npu;         ///< `!= 0` em falha XRT ou cancelamento
  uint32_t reservado[2];
};
static_assert(sizeof(CaixaSinalSharedE3) == 64u, "CaixaSinalSharedE3 must occupy one 64 B cache line");

/** Caixa coerente de 128 B (duas linhas de cache) de um slot de lote agrupado (`8 × M_tile`) do MoE roteado na NPU. */
struct alignas(64) CaixaSinalMoERoteadoE3 {
  uint64_t seq_ab_pronto;    ///< publicado por `preparar_A_moe_roteado_camada_E3` (`A_gu`, `idx_pool_slot` e `qtd_slot` prontos)
  uint64_t seq_c_gu_pronto;  ///< publicado por `fio_sync_volta` após `C_roti_gu.sync(FROM_DEVICE)` (`~0ull` em erro)
  uint64_t seq_a_dn_pronto;  ///< publicado por `ponte_swiglu_camada_gpu_E3` em `fluxo` (`~0ull` em erro)
  uint64_t seq_vram_pronto;  ///< publicado por `fio_sync_volta` após `C_roti_dn.sync(FROM_DEVICE)` (`~0ull` em erro)
  uint64_t seq_slot_livre;   ///< publicado por `desempacotar_C_roti_dn_coalescido_E3` ao liberar `C_roti_dn`
  uint64_t seq_desempacotado;///< publicado na última CTA de `desempacotar_C_roti_dn_coalescido_E3` (`~0ull` em erro)
  uint32_t ctas_preparo;     ///< contador de CTAs de `preparar_A_moe_roteado_camada_E3`
  uint32_t ctas_ponte;       ///< contador de CTAs de `ponte_swiglu_camada_gpu_E3`
  uint32_t ctas_desempacote; ///< contador de CTAs de `desempacotar_C_roti_dn_coalescido_E3`
  uint32_t lote_vazio;       ///< `1` quando `lote_idx >= plano->num_lotes_ativos` (curto-circuito em `0,00 ms`)
  uint32_t erro_preparo;     ///< bits de erro de quantização de `A_gu` ou `A_dn`
  uint32_t erro_npu;         ///< `!= 0` em falha XRT ou cancelamento
  uint8_t idx_pool_slot[8];  ///< índices `0 .. E_CACHE_MOE_ROTEADO_E3 - 1` em `B_pool` para os 8 slots do lote
  uint16_t qtd_slot[8];      ///< linhas ativas (`0 .. M_tile`) de cada um dos 8 slots do lote
  uint32_t reservado[8];
};
static_assert(sizeof(CaixaSinalMoERoteadoE3) == 128u, "CaixaSinalMoERoteadoE3 must occupy two 64 B cache lines");

/** Descritor de um macro-item `shared_expert` (`M = 2048, 4096 ou 8192`) submetido à fila zero-drain. */
struct ItemFilaSharedE3 {
  uint32_t camada = 0;
  uint32_t slot = 0;
  uint32_t linhas = 2048; ///< `2048`, `4096` ou `8192`
  uint64_t seq = 0;
};

/** Descritor completo da fase MoE (Metade B) de uma camada entregue de uma vez ao trabalhador zero-drain. */
struct ItemFilaMoECamadaE3 {
  uint32_t camada = 0;
  uint32_t num_macro_shared = 0;
  std::array<ItemFilaSharedE3, SLOTS_ANEL_SHARED_E3> macros_shared{};
  uint32_t num_lotes_roti = 0;
  uint32_t m_tile_roti = 512; ///< `256` ou `512`
  uint64_t seq_base_roti = 0;
  const moe_grande::PlanoMoENPU *plano_vram = nullptr;
};

/** Posição exata de um `DDR_PATCH` (`arg_idx == 1` -> `bo_b`) num binário TXN `instrucoes` de `moe_G8_*`. */
struct PatchBMoEE3 {
  uint32_t word_offset_argplus_lo = 0; ///< índice em palavras `uint32_t` do campo `argplus` (`uint64_t`)
  uint32_t slot_exp = 0;               ///< slot do especialista no lote (`0 .. 7`)
  uint64_t sub_offset_bytes = 0;       ///< deslocamento fixo da sub-faixa dentro do especialista (`faixa_local * bytes_faixa_b`)
};

/**
 * Localiza e valida todos os registros `XAIE_IO_CUSTOM_OP_DDR_PATCH` de `bo_b` (`arg_idx == 1`) num binário TXN AIE2P
 * de `moe_G8_*`, exigindo bijeção exata com as `8 * (n_tot / 1024) * 8` faixas de `B`.
 *
 * @param inst bytes brutos de `instrucoes` carregados do artefato `.e3`
 * @param k_tot redução `K` (`2048` em `GU`, `512` em `DN`)
 * @param n_tot colunas `N` (`1024` em `GU`, `2048` em `DN`)
 * @return std::vector<PatchBMoEE3> lista validada de posições `argplus`
 * @throws ErroIntegracao caso a tabela `DDR_PATCH` de `bo_b` não forme bijeção exata
 */
inline std::vector<PatchBMoEE3> localizar_patches_b_moe_E3(
    const std::vector<uint8_t> &inst, int k_tot, int n_tot) {
  if (inst.size() < 32u || (inst.size() % 4u) != 0u || k_tot <= 0 || (k_tot % 8) != 0 ||
      n_tot <= 0 || (n_tot % 1024) != 0)
    throw ErroIntegracao("invalid instruction buffer or shape for MoE B_pool DDR_PATCH discovery");
  const uint32_t grupos_col = static_cast<uint32_t>(n_tot / 1024);
  const uint32_t faixas_por_exp = grupos_col * 8u;
  const uint32_t total_faixas = GRUPOS_MOE_ROTEADO_E3 * faixas_por_exp;
  const uint64_t bytes_faixa_b = (static_cast<uint64_t>(128) * static_cast<uint64_t>(k_tot) / 8ull) * 9ull;
  const size_t n_words = inst.size() / 4u;
  const auto *palavras = reinterpret_cast<const uint32_t *>(inst.data());

  std::vector<PatchBMoEE3> achados;
  achados.reserve(total_faixas);
  std::vector<uint32_t> vistos(total_faixas, 0u);

  for (size_t w = 4u; w + 1u < n_words; ++w) {
    const uint32_t reg_lo = palavras[w - 4u];
    const uint32_t reg_hi = palavras[w - 3u];
    const uint32_t arg_lo = palavras[w - 2u];
    const uint32_t arg_hi = palavras[w - 1u];
    if (reg_hi != 0u || arg_lo != 1u || arg_hi != 0u) continue;
    if (((reg_lo >> 25) >= 8u) || ((reg_lo & 0x01FFFE1Fu) != 0x0001D004u)) continue;
    const uint64_t argplus = static_cast<uint64_t>(palavras[w]) | (static_cast<uint64_t>(palavras[w + 1u]) << 32);
    if ((argplus % bytes_faixa_b) != 0ull)
      throw ErroIntegracao("unaligned MoE B_pool DDR_PATCH offset in instruction binary");
    const uint64_t faixa = argplus / bytes_faixa_b;
    if (faixa >= total_faixas)
      throw ErroIntegracao("out-of-range MoE B_pool DDR_PATCH slice index in instruction binary");
    ++vistos[static_cast<size_t>(faixa)];
    achados.push_back(PatchBMoEE3{
        static_cast<uint32_t>(w),
        static_cast<uint32_t>(faixa / faixas_por_exp),
        (faixa % faixas_por_exp) * bytes_faixa_b,
    });
  }
  if (achados.size() != total_faixas)
    throw ErroIntegracao("MoE B_pool DDR_PATCH count mismatch in instruction binary");
  for (uint32_t f = 0u; f < total_faixas; ++f) {
    if (vistos[f] != 1u)
      throw ErroIntegracao("MoE B_pool DDR_PATCH table is not a 1-to-1 bijection over B slices");
  }
  return achados;
}

/**
 * Redireciona em L1 CPU (`< 100 ns`) os 8 slots de `bo_b` num buffer de instruções `moe_G8_*` para quaisquer 8 índices
 * `idx_pool[0..7]` dentro do pool pré-sincronizado `B_pool[camada]`.
 *
 * @throws std::out_of_range `slot_exp >= 8` ou `idx_pool[slot_exp] >= E_CACHE_MOE_ROTEADO_E3`
 */
inline void aplicar_patches_b_moe_E3(
    uint32_t *palavras_inst, const std::vector<PatchBMoEE3> &patches,
    const uint8_t (&idx_pool)[8], size_t bytes_b_por_exp) {
  for (const auto &p : patches) {
    if (p.slot_exp >= 8u || idx_pool[p.slot_exp] >= E_CACHE_MOE_ROTEADO_E3)
      throw std::out_of_range("MoE E3 B_pool slot or pool index out of range");
    const uint64_t idx = uint64_t(idx_pool[p.slot_exp]);
    const uint64_t off = idx * static_cast<uint64_t>(bytes_b_por_exp) + p.sub_offset_bytes;
    palavras_inst[p.word_offset_argplus_lo] = static_cast<uint32_t>(off);
    palavras_inst[p.word_offset_argplus_lo + 1u] = static_cast<uint32_t>(off >> 32);
  }
}

/**
 * Converte sem perda (`δ_W = 0`) uma matriz `MXFP4` (`gate`, `up` ou `down`) de `ex_id` em `bfp16ebs8` na ordem física
 * `indice_B` usando escrita coalescida de `144 B` (`9 × uint4`) via LDS.
 *
 * @param peso_banco banco `Lii.moe.{g,u,d}w`
 * @param escala_banco banco `Lii.moe.{g,u,d}s` (`E8M0` bruto ou `Delta-E8M0`)
 * @param ex_id índice do especialista (`0 .. MOE_INDICE_COMPARTILHADO`)
 * @param B_out destino `bfp16ebs8` alinhado a 16 B
 * @param linhas_mat linhas da sub-matriz (`512` em `gate`/`up`, `2048` em `down`)
 * @param k_mat colunas `K` (`2048` em `gate`/`up`, `512` em `down`)
 * @param lanes `L` do leiaute F3 (`8` em `gate`/`up`, `4` em `down`)
 * @param desl_coluna_B deslocamento de coluna em `B_out` (`0` em `gate`/`down`, `512` em `up`)
 * @param colunas_unidade `128`
 * @param lds_144 LDS `[GRUPOS_CTA][144]` da CTA chamadora
 */
template <uint32_t GRUPOS_CTA>
__device__ __forceinline__ void converter_matriz_mxfp4_para_B_coalescido_E3(
    const uint8_t *peso_banco, const uint8_t *escala_banco, uint32_t ex_id, uint8_t *B_out,
    uint32_t linhas_mat, uint32_t k_mat, uint32_t lanes, uint32_t desl_coluna_B, int colunas_unidade,
    uint8_t (&lds_144)[GRUPOS_CTA][144], uint32_t cta_idx, uint32_t num_ctas) {
  static constexpr float TABELA_E2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const size_t bloco_w = static_cast<size_t>(linhas_mat) * (k_mat / 2u);
  const size_t bloco_s = static_cast<size_t>(linhas_mat) * (k_mat / 32u);
  const uint8_t *peso_ex = peso_banco + static_cast<size_t>(ex_id) * bloco_w;
  const uint32_t base_s = static_cast<uint32_t>(static_cast<size_t>(ex_id) * bloco_s);

  const bool eh_delta = (*reinterpret_cast<const uint32_t *>(escala_banco) == mxfp4_delta_e8m0::MAGICA_DELTA_E8M0);
  mxfp4_delta_e8m0::VisaoDeltaE8M0 visao_s{};
  if (eh_delta) visao_s = mxfp4_delta_e8m0::abrir_visao_delta_e8m0(escala_banco);

  const uint32_t G = k_mat >> 5;
  const uint32_t T = G / lanes;
  const uint32_t W = 32u / lanes;
  const uint32_t juntos = 8u / lanes;
  const uint32_t P = T * juntos;
  const bool girado = (P & (P - 1u)) == 0u;
  const uint32_t grupos_k8 = k_mat >> 3;
  const uint32_t blocos_l16 = linhas_mat >> 4;
  const uint32_t total_tiles = blocos_l16 * grupos_k8;
  const uint32_t g_cta = threadIdx.x >> 4;
  const uint32_t tl = threadIdx.x & 15u;

  for (uint32_t tile_base = cta_idx * GRUPOS_CTA;
       tile_base < total_tiles;
       tile_base += num_ctas * GRUPOS_CTA) {
    const uint32_t tile = tile_base + g_cta;
    uint32_t b16 = 0u;
    uint32_t gk8 = 0u;
    if (tile < total_tiles) {
      b16 = tile / grupos_k8;
      gk8 = tile % grupos_k8;
      const uint32_t l = (b16 << 4) + tl;
      const uint32_t g = gk8 >> 2;
      const uint32_t sub4 = (gk8 & 3u) << 2;
      const uint32_t q = l / W;
      const uint32_t t = g / lanes;
      const uint32_t lane_f3 = (l % W) * lanes + (g % lanes);
      const uint32_t r = q / juntos;
      const uint32_t passo_s = q * T + t;
      const uint32_t passo_w = girado ? (r * P + ((q % juntos) * T + t + r) % P) : passo_s;

      const uint32_t idx_s = base_s + passo_s * 32u + lane_f3;
      const uint32_t e8m0 = eh_delta ? mxfp4_delta_e8m0::ler_escala_delta_e8m0(visao_s, idx_s)
                                     : uint32_t(escala_banco[idx_s]);
      const float esc = e8m0 ? __uint_as_float(e8m0 << 23) : __uint_as_float(0x00400000u);
      const uint32_t empacotados =
          *reinterpret_cast<const uint32_t *>(peso_ex + (passo_w * 32u + lane_f3) * 16u + sub4);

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
      uint8_t *slot_lds = &lds_144[g_cta][tl * 9u];
      slot_lds[0] = static_cast<uint8_t>(expoente);
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        slot_lds[e + 1] = static_cast<uint8_t>(static_cast<int8_t>(mantissa_BF16(valores[e], expoente)));
      }
    }
    __syncthreads();
    if (tile < total_tiles && tl < 9u) {
      auto *dst_u4 = reinterpret_cast<uint4 *>(
          B_out + indice_B(static_cast<int>(desl_coluna_B + (b16 << 4)), static_cast<int>(gk8),
                           static_cast<int>(k_mat), colunas_unidade) * 9u);
      const auto *src_u4 = reinterpret_cast<const uint4 *>(lds_144[g_cta]);
      dst_u4[tl] = src_u4[tl];
    }
    __syncthreads();
  }
}

/**
 * Pré-formata `gate`, `up` ou `down` do `EXPERT_COMPARTILHADO` durante `SessaoE3::montar()`.
 */
__global__ __launch_bounds__(256) void preparar_B_shared_MXFP4_E3(
    const uint8_t *peso_banco, const uint8_t *escala_banco, uint8_t *B_out,
    uint32_t linhas_mat, uint32_t k_mat, uint32_t lanes, uint32_t desl_coluna_B, int colunas_unidade) {
  __shared__ alignas(16) uint8_t lds_144[16][144];
  converter_matriz_mxfp4_para_B_coalescido_E3<16u>(
      peso_banco, escala_banco, uint32_t(dimensoes_modelo::MOE_INDICE_COMPARTILHADO), B_out,
      linhas_mat, k_mat, lanes, desl_coluna_B, colunas_unidade, lds_144, blockIdx.x, gridDim.x);
}

/**
 * Calcula a norma L2 quadrática de cada linha `[OCULTO]` BF16 de `roteador_w` (`[EXPERTS, OCULTO]`) durante `montar()`
 * para selecionar deterministicamente os `E_CACHE_MOE_ROTEADO_E3` especialistas roteados de maior ganho por camada.
 */
__global__ __launch_bounds__(256) void pontuar_norma_roteador_E3(
    const uint16_t *__restrict__ roteador_w, float *__restrict__ normas_out) {
  __shared__ float lds_soma[8];
  const uint32_t exp_id = blockIdx.x;
  if (exp_id >= uint32_t(dimensoes_modelo::EXPERTS)) return;
  const uint16_t *linha = roteador_w + static_cast<size_t>(exp_id) * size_t(dimensoes_modelo::OCULTO);
  float acc = 0.0f;
  for (uint32_t c = threadIdx.x; c < uint32_t(dimensoes_modelo::OCULTO); c += 256u) {
    const float v = __uint_as_float(static_cast<uint32_t>(linha[c]) << 16);
    acc += v * v;
  }
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t onda = threadIdx.x >> 5;
  #pragma unroll
  for (uint32_t d = 16u; d >= 1u; d >>= 1) acc += __shfl_xor(acc, int(d), 32);
  if (lane == 0u) lds_soma[onda] = acc;
  __syncthreads();
  if (onda == 0u) {
    float s = (lane < 8u) ? lds_soma[lane] : 0.0f;
    #pragma unroll
    for (uint32_t d = 4u; d >= 1u; d >>= 1) s += __shfl_xor(s, int(d), 32);
    if (lane == 0u) normas_out[exp_id] = s;
  }
}

/**
 * Pré-formata em paralelo `gate`, `up` e `down` de 4 especialistas roteados (`blockIdx.y = 0..3`) num buffer temporário
 * mapeado (`[4 * bytes_B_gu]` seguido de `[4 * bytes_B_dn]`) durante `SessaoE3::montar()`.
 */
__global__ __launch_bounds__(256) void preparar_B_pool_grupo4_MXFP4_E3(
    const uint8_t *gate_w, const uint8_t *gate_s,
    const uint8_t *up_w, const uint8_t *up_s,
    const uint8_t *down_w, const uint8_t *down_s,
    uint4 ids4, uint8_t *dst_base, size_t bytes_b_gu, size_t bytes_b_dn) {
  __shared__ alignas(16) uint8_t lds_144[16][144];
  const uint32_t k = blockIdx.y;
  const uint32_t ex_id = (k == 0u) ? ids4.x : ((k == 1u) ? ids4.y : ((k == 2u) ? ids4.z : ids4.w));
  uint8_t *dst_gu = dst_base + static_cast<size_t>(k) * bytes_b_gu;
  uint8_t *dst_dn = dst_base + 4u * bytes_b_gu + static_cast<size_t>(k) * bytes_b_dn;
  converter_matriz_mxfp4_para_B_coalescido_E3<16u>(
      gate_w, gate_s, ex_id, dst_gu,
      uint32_t(dimensoes_modelo::MOE_INTERMEDIARIO), uint32_t(K_SHARED_GU_E3), 8u, 0u, 128,
      lds_144, blockIdx.x, gridDim.x);
  converter_matriz_mxfp4_para_B_coalescido_E3<16u>(
      up_w, up_s, ex_id, dst_gu,
      uint32_t(dimensoes_modelo::MOE_INTERMEDIARIO), uint32_t(K_SHARED_GU_E3), 8u,
      uint32_t(dimensoes_modelo::MOE_INTERMEDIARIO), 128,
      lds_144, blockIdx.x, gridDim.x);
  converter_matriz_mxfp4_para_B_coalescido_E3<16u>(
      down_w, down_s, ex_id, dst_dn,
      uint32_t(N_SHARED_DN_E3), uint32_t(K_SHARED_DN_E3), 4u, 0u, 128,
      lds_144, blockIdx.x, gridDim.x);
}

/**
 * Codifica uma fatia `[m_real, K_SHARED_GU_E3]` BF16 (`1024 <= m_real <= 2048`, preenchendo `[m_real, 2048)` com zeros)
 * de `entradaMoE` diretamente em `A_gu_dst` (deslocada dentro do macro-slot `M=2048/4096/8192`) em `fluxo`
 * (`256` threads, `2,30 KiB` LDS) e publica `seq_a_pronto` quando o último CTA do macro-slot termina.
 */
__global__ __launch_bounds__(256)
void preparar_X_shared_sinalizado_E3(
    const uint16_t *X, uint32_t m_real, uint8_t *A_gu_dst, CaixaSinalSharedE3 *caixa, uint64_t seq,
    uint32_t ctas_esperados, Forma forma_2048) {
  constexpr uint32_t GRUPOS_CTA = 16u;
  __shared__ alignas(16) uint8_t lds_a[GRUPOS_CTA][144];
  __shared__ uint32_t lds_erro;
  if (threadIdx.x == 0u) lds_erro = 0u;
  __syncthreads();

  const size_t grupos_k = static_cast<size_t>(forma_2048.reducao / 8);
  const size_t blocos_m16 = static_cast<size_t>(forma_2048.linhas / 16);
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
            X + static_cast<size_t>(linha) * static_cast<size_t>(forma_2048.reducao) +
            static_cast<size_t>(grupo_K) * 8u);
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
      auto *dst_u4 = reinterpret_cast<uint4 *>(A_gu_dst + indice_A(16 * b0, gk0, forma_2048) * 9u);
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
    if (feitos == ctas_esperados) {
      caixa->ctas_preparo = 0u;
      __scoped_atomic_store_n(&caixa->seq_a_pronto, seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
  }
}

/** Tabela de ponteiros device dos slots do anel `A_roti_gu` passada por valor num único lançamento 2D por camada. */
struct PonteirosAnelMoERoteadoE3 {
  uint8_t *a_gu[SLOTS_ANEL_MOE_ROTEADO_E3]{};
};

/**
 * Prepara em um único lançamento 2D (`blockIdx.y = 0 .. num_lotes - 1`) as linhas ativas `A_gu` e `pesos_roti_vram`
 * de todos os lotes agrupados de 8 slots (`M_tile = 256` ou `512`) da camada (`0 B` de formatação de pesos `B` em
 * runtime), publicando `seq_ab_pronto` lote a lote assim que as `gridDim.x` CTAs de cada `blockIdx.y` terminam.
 */
__global__ __launch_bounds__(256)
void preparar_A_moe_roteado_camada_E3(
    const moe_grande::PlanoMoENPU *__restrict__ plano,
    uint64_t seq_base_roti,
    const uint16_t *__restrict__ entrada_x,
    const uint32_t *__restrict__ csr_tokens,
    const float *__restrict__ csr_coefs,
    const uint32_t *__restrict__ erro_moe,
    PonteirosAnelMoERoteadoE3 anel_a_gu,
    float *__restrict__ pesos_roti_base,
    CaixaSinalMoERoteadoE3 *__restrict__ caixas_anel) {
  constexpr uint32_t GRUPOS_CTA = 16u;
  constexpr uint32_t GRUPOS_K = uint32_t(K_SHARED_GU_E3 / 8); // 256
  __shared__ alignas(16) uint8_t lds_144[GRUPOS_CTA][144];
  __shared__ uint32_t lds_pref_tiles[9];
  __shared__ moe_grande::SlotMoENPU lds_slots[8];
  __shared__ uint32_t lds_erro;

  const uint32_t lote_idx = blockIdx.y;
  const uint64_t seq = seq_base_roti + static_cast<uint64_t>(lote_idx);
  const uint32_t sl_anel = static_cast<uint32_t>((seq - 1ull) % SLOTS_ANEL_MOE_ROTEADO_E3);
  CaixaSinalMoERoteadoE3 *const caixa = &caixas_anel[sl_anel];

  const bool abortado = (*erro_moe != 0u);
  const uint32_t lotes_ativos = abortado ? 0u : plano->num_lotes_ativos;
  if (lote_idx >= lotes_ativos) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
      caixa->ctas_preparo = 0u;
      __scoped_atomic_store_n(&caixa->lote_vazio, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
      __scoped_atomic_store_n(&caixa->seq_ab_pronto, seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
    return;
  }

  const uint32_t base_slot = lote_idx * GRUPOS_MOE_ROTEADO_E3;
  uint32_t erro_slot = 0u;
  if (threadIdx.x < 8u) {
    const moe_grande::SlotMoENPU sl = plano->slots[base_slot + threadIdx.x];
    lds_slots[threadIdx.x] = sl;
    const bool pool_invalido = (sl.quantidade > 0u && sl.idx_pool >= E_CACHE_MOE_ROTEADO_E3);
    if (pool_invalido) erro_slot = 4u;
    if (blockIdx.x == 0u) {
      caixa->idx_pool_slot[threadIdx.x] =
          pool_invalido ? 0xFFu : static_cast<uint8_t>((sl.quantidade > 0u) ? sl.idx_pool : 0u);
      caixa->qtd_slot[threadIdx.x] = static_cast<uint16_t>(sl.quantidade);
    }
  }
  if (threadIdx.x == 0u) lds_erro = 0u;
  __syncthreads();

  if (threadIdx.x == 0u) {
    uint32_t acc = 0u;
    lds_pref_tiles[0] = 0u;
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
      const uint32_t m16 = (lds_slots[s].quantidade + 15u) >> 4;
      acc += m16 * GRUPOS_K;
      lds_pref_tiles[s + 1u] = acc;
    }
  }
  __syncthreads();

  const uint32_t m_tile = plano->m_tile;
  const Forma forma_a{int(m_tile), K_SHARED_GU_E3, N_SHARED_GU_E3, 64, 16, 128, 0};
  const size_t passo_a_exp = static_cast<size_t>(m_tile) * size_t(GRUPOS_K) * 9u;
  uint8_t *const A_gu_lote = anel_a_gu.a_gu[sl_anel];
  float *const pesos_roti_lote =
      pesos_roti_base + static_cast<size_t>(lote_idx) * size_t(GRUPOS_MOE_ROTEADO_E3) * size_t(m_tile);

  for (uint32_t s = 0u; s < GRUPOS_MOE_ROTEADO_E3; ++s) {
    const moe_grande::SlotMoENPU sl = lds_slots[s];
    float *const dst_pesos = pesos_roti_lote + s * m_tile;
    for (uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; r < sl.quantidade; r += gridDim.x * blockDim.x) {
      dst_pesos[r] = csr_coefs[sl.csr_inicio + r];
    }
  }

  const uint32_t total_tiles_a = lds_pref_tiles[8];
  const uint32_t g_cta = threadIdx.x >> 4;
  const uint32_t tl = threadIdx.x & 15u;
  uint32_t erro_local = erro_slot;

  for (uint32_t tile_base = blockIdx.x * GRUPOS_CTA;
       tile_base < total_tiles_a;
       tile_base += gridDim.x * GRUPOS_CTA) {
    const uint32_t tile = tile_base + g_cta;
    uint32_t s_grp = 0u;
    uint32_t b16 = 0u;
    uint32_t gk = 0u;
    if (tile < total_tiles_a) {
      #pragma unroll
      for (uint32_t s = 0u; s < 8u; ++s) {
        if (tile >= lds_pref_tiles[s + 1u]) s_grp = s + 1u;
      }
      const uint32_t local_t = tile - lds_pref_tiles[s_grp];
      b16 = local_t / GRUPOS_K;
      gk = local_t % GRUPOS_K;
      const moe_grande::SlotMoENPU sl = lds_slots[s_grp];
      const uint32_t r = (b16 << 4) + tl;
      uint8_t *slot_lds = &lds_144[g_cta][tl * 9u];
      if (r < sl.quantidade) {
        const uint32_t tok = moe_grande::extrair_token_csr(csr_tokens[sl.csr_inicio + r]);
        const uint4 pacote = *reinterpret_cast<const uint4 *>(
            entrada_x + static_cast<size_t>(tok) * size_t(K_SHARED_GU_E3) + static_cast<size_t>(gk) * 8u);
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
      } else {
        #pragma unroll
        for (int i = 0; i < 9; ++i) slot_lds[i] = 0u;
      }
    }
    __syncthreads();
    if (threadIdx.x < 144u) {
      uint32_t s_grp0 = 0u;
      #pragma unroll
      for (uint32_t s = 0u; s < 8u; ++s) {
        if (tile_base >= lds_pref_tiles[s + 1u]) s_grp0 = s + 1u;
      }
      const uint32_t local_t0 = tile_base - lds_pref_tiles[s_grp0];
      const uint32_t b16_0 = local_t0 / GRUPOS_K;
      const uint32_t gk0 = local_t0 % GRUPOS_K;
      uint8_t *dst_a = A_gu_lote + static_cast<size_t>(s_grp0) * passo_a_exp;
      auto *dst_u4 = reinterpret_cast<uint4 *>(dst_a + indice_A(int(b16_0 << 4), int(gk0), forma_a) * 9u);
      const auto *src_u4 = reinterpret_cast<const uint4 *>(&lds_144[0][0]);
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
      __scoped_atomic_store_n(&caixa->lote_vazio, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
      __scoped_atomic_store_n(&caixa->seq_ab_pronto, seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
  }
}

/** Descritor single-stream da ponte GPU `C_gu -> SwiGLU -> A_dn` executada em `fluxo` (`20/20` WGPs, `0` streams extras)
 * exatamente na fronteira `65%/35%` entre `calcular_porta_expansao` e `calcular_reducao`. */
struct DescritorPonteMoECamadaE3 {
  uint32_t num_macro_shared = 0u;
  uint32_t num_lotes_roti = 0u;
  uint32_t m_tile_roti = 256u;
  uint64_t seq_base_shared = 0ull;
  uint64_t seq_base_roti = 0ull;
  uint8_t slot_sh[SLOTS_ANEL_SHARED_E3]{};
  uint16_t linhas_sh[SLOTS_ANEL_SHARED_E3]{};
  const uint16_t *c_gu_sh[SLOTS_ANEL_SHARED_E3]{};
  uint8_t *a_dn_sh[SLOTS_ANEL_SHARED_E3]{};
  const uint16_t *c_gu_rt[SLOTS_ANEL_MOE_ROTEADO_E3]{};
  uint8_t *a_dn_rt[SLOTS_ANEL_MOE_ROTEADO_E3]{};
};

/**
 * Converte em `20/20` WGPs no próprio stream `fluxo` (entre `calcular_porta_expansao` e `calcular_reducao`, `~150 µs`
 * totais, `0` streams secundários e `0,00 ms` de preempção WDDM) todas as saídas `C_gu` (`shared_expert` + lotes
 * `moe_G8_*` da camada) em `SwiGLU(gate, up) -> bfp16ebs8 A_dn`, publicando `seq_a_dn_pronto` item a item para que a
 * NPU XDNA 2 inicie imediatamente a onda `DN` em paralelo a `calcular_reducao`.
 */
__global__ __launch_bounds__(256) void ponte_swiglu_camada_gpu_E3(
    DescritorPonteMoECamadaE3 desc,
    CaixaSinalSharedE3 *__restrict__ caixas_sh,
    CaixaSinalMoERoteadoE3 *__restrict__ caixas_rt,
    uint32_t *__restrict__ erro_moe,
    uint64_t prazo_ciclos) {
  constexpr uint32_t GRUPOS_CTA = 16u;
  constexpr uint32_t GRUPOS_GU = uint32_t(N_SHARED_GU_E3 / 8);   // 128
  constexpr uint32_t GRUPOS_K_DN = uint32_t(K_SHARED_DN_E3 / 8); // 64
  __shared__ alignas(16) uint8_t lds_144[GRUPOS_CTA][144];
  __shared__ uint32_t lds_pref_tiles[9];
  __shared__ uint32_t lds_qtd[8];
  __shared__ uint32_t lds_ok;
  __shared__ uint32_t lds_vazio;
  __shared__ uint32_t lds_erro;

  const uint32_t j = blockIdx.y;
  const bool eh_sh = (j < desc.num_macro_shared);
  const uint32_t b_rt = eh_sh ? 0u : (j - desc.num_macro_shared);
  const uint64_t seq = eh_sh ? (desc.seq_base_shared + uint64_t(j)) : (desc.seq_base_roti + uint64_t(b_rt));
  const uint32_t sl = eh_sh
      ? uint32_t(desc.slot_sh[j])
      : static_cast<uint32_t>((seq - 1ull) % SLOTS_ANEL_MOE_ROTEADO_E3);

  if (threadIdx.x == 0u) {
    lds_erro = 0u;
    lds_vazio = 0u;
    uint32_t ok = (*erro_moe == 0u) ? 1u : 0u;
    const uint64_t t0 = __builtin_readsteadycounter();
    if (eh_sh) {
      CaixaSinalSharedE3 *cx = &caixas_sh[sl];
      if (ok) {
        uint64_t lido = __scoped_atomic_load_n(&cx->seq_c_gu_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        while (lido < seq) {
          if (__builtin_readsteadycounter() - t0 > prazo_ciclos) break;
          __builtin_amdgcn_s_sleep(8);
          lido = __scoped_atomic_load_n(&cx->seq_c_gu_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        }
        const uint32_t ep = __scoped_atomic_load_n(&cx->erro_preparo, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        const uint32_t en = __scoped_atomic_load_n(&cx->erro_npu, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        if (lido < seq || lido == ~uint64_t(0) || ep != 0u || en != 0u) {
          atomicOr(erro_moe, uint32_t(moe_grande::SHARED_NPU_FALHOU));
          ok = 0u;
        }
      }
    } else {
      CaixaSinalMoERoteadoE3 *cx = &caixas_rt[sl];
      if (ok) {
        uint64_t lido = __scoped_atomic_load_n(&cx->seq_c_gu_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        while (lido < seq) {
          if (__builtin_readsteadycounter() - t0 > prazo_ciclos) break;
          __builtin_amdgcn_s_sleep(8);
          lido = __scoped_atomic_load_n(&cx->seq_c_gu_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        }
        const uint32_t ep = __scoped_atomic_load_n(&cx->erro_preparo, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        const uint32_t en = __scoped_atomic_load_n(&cx->erro_npu, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        if (lido < seq || lido == ~uint64_t(0) || ep != 0u || en != 0u) {
          atomicOr(erro_moe, uint32_t(moe_grande::MOE_ROTEADO_NPU_FALHOU));
          ok = 0u;
        } else if (__scoped_atomic_load_n(&cx->lote_vazio, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) != 0u) {
          lds_vazio = 1u;
        }
      }
    }
    lds_ok = ok;
  }
  __syncthreads();

  if (!lds_ok || lds_vazio) {
    if (threadIdx.x == 0u) {
      uint32_t *ptr_cnt = eh_sh ? &caixas_sh[sl].ctas_ponte : &caixas_rt[sl].ctas_ponte;
      const uint32_t feitos = __scoped_atomic_fetch_add(ptr_cnt, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_SYSTEM) + 1u;
      if (feitos == gridDim.x) {
        *ptr_cnt = 0u;
        if (eh_sh) {
          __scoped_atomic_fetch_or(&caixas_sh[sl].erro_preparo, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
          __scoped_atomic_store_n(&caixas_sh[sl].seq_a_dn_pronto, ~uint64_t(0), __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        } else if (lds_vazio) {
          __scoped_atomic_store_n(&caixas_rt[sl].seq_a_dn_pronto, seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        } else {
          __scoped_atomic_fetch_or(&caixas_rt[sl].erro_preparo, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
          __scoped_atomic_store_n(&caixas_rt[sl].seq_a_dn_pronto, ~uint64_t(0), __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }
      }
    }
    return;
  }

  __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);

  const uint32_t num_grupos = eh_sh ? 1u : GRUPOS_MOE_ROTEADO_E3;
  const uint32_t m_por_grupo = eh_sh ? uint32_t(desc.linhas_sh[j]) : desc.m_tile_roti;
  if (threadIdx.x == 0u) {
    lds_pref_tiles[0] = 0u;
    uint32_t acc = 0u;
    for (uint32_t g = 0u; g < num_grupos; ++g) {
      const uint32_t q = eh_sh ? m_por_grupo : uint32_t(caixas_rt[sl].qtd_slot[g]);
      lds_qtd[g] = q;
      acc += ((q + 15u) >> 4) * GRUPOS_K_DN;
      lds_pref_tiles[g + 1u] = acc;
    }
  }
  __syncthreads();

  const uint16_t *const C_gu_base = eh_sh ? desc.c_gu_sh[sl] : desc.c_gu_rt[sl];
  uint8_t *const A_dn_base = eh_sh ? desc.a_dn_sh[sl] : desc.a_dn_rt[sl];
  const Forma forma_dn{int(m_por_grupo), K_SHARED_DN_E3, N_SHARED_DN_E3, 64, 16, 128, 0};
  const size_t passo_c_grp = static_cast<size_t>(m_por_grupo) * size_t(N_SHARED_GU_E3);
  const size_t passo_a_grp = static_cast<size_t>(m_por_grupo) * size_t(GRUPOS_K_DN) * 9u;
  const uint32_t total_tiles = lds_pref_tiles[num_grupos];
  const uint32_t onda = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t meia = onda >> 2;
  const uint32_t q_sub = onda & 3u;
  const uint32_t g_local = (q_sub << 2) | (lane >> 3);
  const uint32_t r8 = lane & 7u;
  const uint32_t tl = (meia << 3) | r8;
  uint32_t erro_local = 0u;

  for (uint32_t tile_base = blockIdx.x * GRUPOS_CTA;
       tile_base < total_tiles;
       tile_base += gridDim.x * GRUPOS_CTA) {
    uint32_t grp0 = 0u;
    while (grp0 + 1u < num_grupos && tile_base >= lds_pref_tiles[grp0 + 1u]) ++grp0;
    const uint32_t rem0 = tile_base - lds_pref_tiles[grp0];
    const uint32_t b16_0 = rem0 / GRUPOS_K_DN;
    const uint32_t gk0 = rem0 % GRUPOS_K_DN;
    const uint32_t lin_local = (b16_0 << 4) + tl;
    uint8_t *slot_lds = &lds_144[g_local][tl * 9u];
    if (lin_local >= lds_qtd[grp0]) {
      #pragma unroll
      for (int i = 0; i < 9; ++i) slot_lds[i] = 0u;
    } else {
      const uint16_t *const c_grp = C_gu_base + static_cast<size_t>(grp0) * passo_c_grp;
      const uint32_t b8 = (b16_0 << 1) + meia;
      const size_t off_g =
          (static_cast<size_t>(b8) * GRUPOS_GU + static_cast<size_t>(gk0 + (q_sub << 2))) * 64u +
          static_cast<size_t>(lane) * 8u;
      const size_t off_u = off_g + static_cast<size_t>(GRUPOS_K_DN) * 64u;
      float g_vals[8], u_vals[8];
      desempacotar_C_u4_em_f32(*reinterpret_cast<const uint4 *>(c_grp + off_g), g_vals);
      desempacotar_C_u4_em_f32(*reinterpret_cast<const uint4 *>(c_grp + off_u), u_vals);

      uint16_t valores[8];
      unsigned expoente = 0u;
      bool invalido = false;
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float gv = g_vals[e];
        const float uv = u_vals[e];
        if (!isfinite(gv) || !isfinite(uv)) {
          invalido = true;
          valores[e] = 0u;
        } else {
          const float y = (gv / (1.0f + __expf(-gv))) * uv;
          const uint32_t y_u = __float_as_uint(y);
          const uint32_t lsb = (y_u >> 16) & 1u;
          const uint16_t bv = static_cast<uint16_t>((y_u + 0x7FFFu + lsb) >> 16);
          valores[e] = bv;
          const unsigned exp_e = (bv >> 7) & 255u;
          if (exp_e == 255u) invalido = true;
          if (exp_e > expoente) expoente = exp_e;
        }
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
    __syncthreads();
    if (threadIdx.x < 144u) {
      uint8_t *dst_a = A_dn_base + static_cast<size_t>(grp0) * passo_a_grp;
      auto *dst_u4 = reinterpret_cast<uint4 *>(dst_a + indice_A(int(b16_0 << 4), int(gk0), forma_dn) * 9u);
      const auto *src_u4 = reinterpret_cast<const uint4 *>(&lds_144[0][0]);
      dst_u4[threadIdx.x] = src_u4[threadIdx.x];
    }
    __syncthreads();
  }

  if (erro_local) atomicOr(&lds_erro, erro_local);
  __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
  __syncthreads();

  if (threadIdx.x == 0u) {
    if (lds_erro) {
      if (eh_sh) {
        __scoped_atomic_fetch_or(&caixas_sh[sl].erro_preparo, lds_erro, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        atomicOr(erro_moe, uint32_t(moe_grande::SHARED_NPU_FALHOU));
      } else {
        __scoped_atomic_fetch_or(&caixas_rt[sl].erro_preparo, lds_erro, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        atomicOr(erro_moe, uint32_t(moe_grande::MOE_ROTEADO_NPU_FALHOU));
      }
    }
    uint32_t *ptr_cnt = eh_sh ? &caixas_sh[sl].ctas_ponte : &caixas_rt[sl].ctas_ponte;
    const uint32_t feitos = __scoped_atomic_fetch_add(ptr_cnt, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_SYSTEM) + 1u;
    if (feitos == gridDim.x) {
      *ptr_cnt = 0u;
      if (eh_sh) {
        __scoped_atomic_store_n(&caixas_sh[sl].seq_a_dn_pronto, seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
      } else {
        __scoped_atomic_store_n(&caixas_rt[sl].seq_a_dn_pronto, seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
      }
    }
  }
}

/** Ponteiros GPU e fronteiras cumulativas de tokens dos macro-slots `C_dn` (`8×8` BF16) do `shared_expert` numa camada. */
struct DescritorAcumSharedE3 {
  uint32_t num_macros = 0u;
  uint32_t tok_fim[SLOTS_ANEL_SHARED_E3]{};
  const uint16_t *c_dn_gpu[SLOTS_ANEL_SHARED_E3]{};
};

/** Ponteiros GPU por lote dos buffers `C_roti_dn` (`8×8` BF16) do MoE roteado na NPU numa camada. */
struct DescritorAcumRoTiE3 {
  const uint16_t *c_dn_gpu[moe_grande::MAX_LOTES_MOE_NPU]{};
};

/**
 * Desempacota as linhas ativas `0 .. qtd_slot[s] - 1` de todos os lotes `C_roti_dn` (`8×8` BF16) em rajadas `512 B`
 * 100% contíguas sobre o Infinity Fabric (`lane * 8u`) para `c_dn_roti_vram` (linear BF16 no miolo livre de
 * `s.parcelas`, quente no MALL/VRAM, `0 B` de `hipMalloc` extra) e libera imediatamente `caixas_roti[sl].seq_slot_livre`.
 */
__global__ __launch_bounds__(256) void desempacotar_C_roti_dn_coalescido_E3(
    DescritorAcumRoTiE3 desc_rt,
    CaixaSinalMoERoteadoE3 *__restrict__ caixas_roti,
    uint64_t seq_base_roti,
    uint32_t m_tile_roti,
    uint16_t *__restrict__ c_dn_roti_vram,
    uint32_t *__restrict__ erro_moe,
    uint64_t prazo_ciclos) {
  constexpr uint32_t ONDAS_CTA = 8u;
  constexpr uint32_t GRUPOS_CANAIS = uint32_t(N_SHARED_DN_E3 / 8); // 256
  constexpr uint32_t QUAD_GRUPOS = GRUPOS_CANAIS >> 2;             // 64
  __shared__ alignas(16) uint16_t lds_u16[ONDAS_CTA][8][40];
  __shared__ uint32_t lds_pref_quads[9];
  __shared__ uint32_t lds_qtd[8];
  __shared__ uint32_t lds_ok;
  __shared__ uint32_t lds_vazio;

  const uint32_t b = blockIdx.y;
  const uint64_t seq_b = seq_base_roti + uint64_t(b);
  const uint32_t sl = static_cast<uint32_t>((seq_b - 1ull) % SLOTS_ANEL_MOE_ROTEADO_E3);
  CaixaSinalMoERoteadoE3 *const cx = &caixas_roti[sl];

  if (threadIdx.x == 0u) {
    lds_vazio = 0u;
    uint32_t ok = (*erro_moe == 0u) ? 1u : 0u;
    if (ok) {
      const uint64_t t0 = __builtin_readsteadycounter();
      uint64_t lido = __scoped_atomic_load_n(&cx->seq_vram_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
      while (lido < seq_b) {
        if (__builtin_readsteadycounter() - t0 > prazo_ciclos) break;
        __builtin_amdgcn_s_sleep(8);
        lido = __scoped_atomic_load_n(&cx->seq_vram_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
      }
      const uint32_t ep = __scoped_atomic_load_n(&cx->erro_preparo, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
      const uint32_t en = __scoped_atomic_load_n(&cx->erro_npu, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
      if (lido < seq_b || lido == ~uint64_t(0) || ep != 0u || en != 0u) {
        atomicOr(erro_moe, uint32_t(moe_grande::MOE_ROTEADO_NPU_FALHOU));
        ok = 0u;
      } else if (__scoped_atomic_load_n(&cx->lote_vazio, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) != 0u) {
        lds_vazio = 1u;
      }
    }
    lds_ok = ok;
  }
  __syncthreads();

  if (!lds_ok || lds_vazio) {
    if (threadIdx.x == 0u) {
      const uint32_t feitos =
          __scoped_atomic_fetch_add(&cx->ctas_desempacote, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_SYSTEM) + 1u;
      if (feitos == gridDim.x) {
        cx->ctas_desempacote = 0u;
        if (lds_vazio) {
          __scoped_atomic_store_n(&cx->seq_desempacotado, seq_b, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
          __scoped_atomic_store_n(&cx->seq_slot_livre, seq_b, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        } else {
          __scoped_atomic_store_n(&cx->seq_desempacotado, ~uint64_t(0), __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        }
      }
    }
    return;
  }

  __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);

  if (threadIdx.x == 0u) {
    lds_pref_quads[0] = 0u;
    uint32_t acc = 0u;
    #pragma unroll
    for (uint32_t s = 0u; s < GRUPOS_MOE_ROTEADO_E3; ++s) {
      const uint32_t q = uint32_t(cx->qtd_slot[s]);
      lds_qtd[s] = q;
      acc += ((q + 7u) >> 3) * QUAD_GRUPOS;
      lds_pref_quads[s + 1u] = acc;
    }
  }
  __syncthreads();

  const uint16_t *const c_base_lote = desc_rt.c_dn_gpu[b];
  const size_t passo_c_grp = static_cast<size_t>(m_tile_roti) * size_t(N_SHARED_DN_E3);
  const uint32_t total_quads = lds_pref_quads[GRUPOS_MOE_ROTEADO_E3];
  const uint32_t onda = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t g_sub = lane >> 3;
  const uint32_t r_in = lane & 7u;
  const uint32_t r_out = lane >> 2;
  const uint32_t c4_out = (lane & 3u) << 3;

  const uint32_t passo_q_rt = gridDim.x * ONDAS_CTA;
  auto carregar_c_roti = [&](uint32_t q) __attribute__((always_inline)) -> uint4 {
    uint32_t sg = 0u;
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
      if (q >= lds_pref_quads[s + 1u]) sg = s + 1u;
    }
    const uint32_t loc = q - lds_pref_quads[sg];
    const uint32_t b8_c = loc >> 6;
    const uint32_t qg_c = loc & 63u;
    const uint16_t *const c_grp = c_base_lote + static_cast<size_t>(sg) * passo_c_grp;
    const size_t off_c = (static_cast<size_t>(b8_c) * GRUPOS_CANAIS + static_cast<size_t>(qg_c) * 4u) * 64u +
                         static_cast<size_t>(lane) * 8u;
    return *reinterpret_cast<const uint4 *>(c_grp + off_c);
  };
  const uint32_t q0_rt = blockIdx.x * ONDAS_CTA + onda;
  uint4 raw_rt_cur = (q0_rt < total_quads) ? carregar_c_roti(q0_rt) : make_uint4(0u, 0u, 0u, 0u);

  for (uint32_t base_q = blockIdx.x * ONDAS_CTA; base_q < total_quads; base_q += passo_q_rt) {
    const uint32_t quad = base_q + onda;
    const uint32_t quad_prox = quad + passo_q_rt;
    const uint4 raw_rt_prox = (quad_prox < total_quads) ? carregar_c_roti(quad_prox) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t s_grp = 0u;
    uint32_t b8 = 0u;
    uint32_t qg = 0u;
    if (quad < total_quads) {
      #pragma unroll
      for (uint32_t s = 0u; s < 8u; ++s) {
        if (quad >= lds_pref_quads[s + 1u]) s_grp = s + 1u;
      }
      const uint32_t loc = quad - lds_pref_quads[s_grp];
      b8 = loc >> 6;
      qg = loc & 63u;
      *reinterpret_cast<uint4 *>(&lds_u16[onda][r_in][g_sub * 8u]) = raw_rt_cur;
    }
    raw_rt_cur = raw_rt_prox;
    __syncthreads();
    if (quad < total_quads) {
      const uint32_t lin_slot = b8 * 8u + r_out;
      if (lin_slot < lds_qtd[s_grp]) {
        const uint32_t flat_r = (b * GRUPOS_MOE_ROTEADO_E3 + s_grp) * m_tile_roti + lin_slot;
        *reinterpret_cast<uint4 *>(c_dn_roti_vram + static_cast<size_t>(flat_r) * size_t(N_SHARED_DN_E3) +
                                   static_cast<size_t>(qg) * 32u + c4_out) =
            *reinterpret_cast<const uint4 *>(&lds_u16[onda][r_out][c4_out]);
      }
    }
    __syncthreads();
  }

  __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
  __syncthreads();
  if (threadIdx.x == 0u) {
    const uint32_t feitos =
        __scoped_atomic_fetch_add(&cx->ctas_desempacote, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_SYSTEM) + 1u;
    if (feitos == gridDim.x) {
      cx->ctas_desempacote = 0u;
      __scoped_atomic_store_n(&cx->seq_desempacotado, seq_b, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
      __scoped_atomic_store_n(&cx->seq_slot_livre, seq_b, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
  }
}

/** Empacota 8 valores FP32 em um `uint4` de 8 BF16 com arredondamento round-to-nearest-even e preservação de NaN. */
__device__ __forceinline__ uint4 empacotar_8_f32_em_bf16_u4_E3(const float (&s)[8]) {
  uint16_t b[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t u = __float_as_uint(s[i]);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
      b[i] = static_cast<uint16_t>((u >> 16) | 0x0040u);
    } else {
      b[i] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
  }
  return make_uint4(
      uint32_t(b[0]) | (uint32_t(b[1]) << 16),
      uint32_t(b[2]) | (uint32_t(b[3]) << 16),
      uint32_t(b[4]) | (uint32_t(b[5]) << 16),
      uint32_t(b[6]) | (uint32_t(b[7]) << 16));
}

/**
 * Aguarda `seq_vram_pronto` dos macro-slots do `shared_expert`, lê `C_dn` do `shared_expert` em rajadas `512 B`
 * 100% coalescidas sobre o Infinity Fabric (`lane * 8u` + transposição `lds_sh[8][8][33]` sem buffer VRAM extra),
 * combina com as parcelas lineares `c_dn_roti_vram` (em leituras `64 B` coalescidas no MALL/VRAM) e publica:
 * - quando `y_moe_npu_bf16 != nullptr` (camadas `1..39`, `0 B` de leitura/escrita em `acumulador`): escrita pura de
 *   `16 B` (`uint4` BF16, residente no MALL de `32 MiB`) consumida diretamente por `combinar_residuo_adiado_normar_HC`;
 * - quando `y_moe_npu_bf16 == nullptr` (camada `0` antes da PLE): soma `128 B` em `acumulador` (`saidaN`),
 * publicando `caixas_shared[sl].seq_slot_livre` na última CTA.
 */
__global__ __launch_bounds__(256) void acumular_moe_npu_camada_E3(
    uint32_t tokens_total,
    uint32_t tokens_shared_npu,
    CaixaSinalSharedE3 *__restrict__ caixas_shared,
    DescritorAcumSharedE3 desc_sh,
    uint64_t seq_base_shared,
    const float *__restrict__ compartilhado,
    CaixaSinalMoERoteadoE3 *__restrict__ caixas_roti,
    uint64_t seq_base_roti,
    const moe_grande::PlanoMoENPU *__restrict__ plano_roti,
    uint32_t num_lotes_roti_submetidos,
    const uint16_t *__restrict__ c_dn_roti_vram,
    const float *__restrict__ pesos_roti_vram,
    const uint32_t *__restrict__ a_linhas,
    const uint32_t *__restrict__ contadores_gpu,
    float *__restrict__ acumulador,
    uint32_t passo_acum,
    uint16_t *__restrict__ y_moe_npu_bf16,
    uint32_t *__restrict__ ptr_ctas_acum,
    uint32_t *__restrict__ erro_moe,
    uint64_t prazo_ciclos) {
  constexpr uint32_t ONDAS_CTA = 8u;
  constexpr uint32_t GRUPOS_CANAIS = uint32_t(N_SHARED_DN_E3 / 8); // 256
  constexpr uint32_t QUAD_GRUPOS = GRUPOS_CANAIS >> 2;             // 64
  __shared__ float lds_sh[ONDAS_CTA][8][33];
  __shared__ uint32_t lds_ok;

  if (threadIdx.x == 0u) {
    uint32_t ok = (*erro_moe == 0u) ? 1u : 0u;
    const uint64_t t0 = __builtin_readsteadycounter();
    if (ok && desc_sh.num_macros > 0u) {
      for (uint32_t m = 0u; m < desc_sh.num_macros; ++m) {
        const uint64_t seq_m = seq_base_shared + uint64_t(m);
        const uint32_t sl = static_cast<uint32_t>((seq_m - 1ull) % SLOTS_ANEL_SHARED_E3);
        CaixaSinalSharedE3 *cx = &caixas_shared[sl];
        uint64_t lido = __scoped_atomic_load_n(&cx->seq_vram_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        while (lido < seq_m) {
          if (__builtin_readsteadycounter() - t0 > prazo_ciclos) break;
          __builtin_amdgcn_s_sleep(8);
          lido = __scoped_atomic_load_n(&cx->seq_vram_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        }
        const uint32_t ep = __scoped_atomic_load_n(&cx->erro_preparo, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        const uint32_t en = __scoped_atomic_load_n(&cx->erro_npu, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        if (lido < seq_m || lido == ~uint64_t(0) || ep != 0u || en != 0u) {
          atomicOr(erro_moe, uint32_t(moe_grande::SHARED_NPU_FALHOU));
          ok = 0u;
          break;
        }
      }
    }
    if (ok && num_lotes_roti_submetidos > 0u && c_dn_roti_vram != nullptr && caixas_roti != nullptr) {
      for (uint32_t b = 0u; b < num_lotes_roti_submetidos; ++b) {
        const uint64_t seq_b = seq_base_roti + uint64_t(b);
        const uint32_t sl = static_cast<uint32_t>((seq_b - 1ull) % SLOTS_ANEL_MOE_ROTEADO_E3);
        CaixaSinalMoERoteadoE3 *cx = &caixas_roti[sl];
        uint64_t lido = __scoped_atomic_load_n(&cx->seq_desempacotado, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        while (lido < seq_b) {
          if (__scoped_atomic_load_n(erro_moe, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) != 0u ||
              __builtin_readsteadycounter() - t0 > prazo_ciclos)
            break;
          __builtin_amdgcn_s_sleep(8);
          lido = __scoped_atomic_load_n(&cx->seq_desempacotado, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        }
        const uint32_t ep = __scoped_atomic_load_n(&cx->erro_preparo, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        const uint32_t en = __scoped_atomic_load_n(&cx->erro_npu, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        if (lido < seq_b || lido == ~uint64_t(0) || ep != 0u || en != 0u ||
            __scoped_atomic_load_n(erro_moe, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) != 0u) {
          atomicOr(erro_moe, uint32_t(moe_grande::MOE_ROTEADO_NPU_FALHOU));
          ok = 0u;
          break;
        }
      }
    }
    lds_ok = ok;
  }
  __syncthreads();
  if (!lds_ok) return;

  __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);

  const uint32_t onda = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t g_sub = lane >> 3;
  const uint32_t r_in = lane & 7u;
  const uint32_t r_out = lane >> 2;
  const uint32_t c4_out = (lane & 3u) << 3;
  const uint32_t blocos_tok8 = (tokens_total + 7u) >> 3;
  const size_t total_quads = static_cast<size_t>(blocos_tok8) * QUAD_GRUPOS;
  const bool tem_roti = (plano_roti != nullptr && num_lotes_roti_submetidos > 0u &&
                         c_dn_roti_vram != nullptr && plano_roti->num_lotes_ativos > 0u);

  const size_t passo_q_sh = static_cast<size_t>(gridDim.x) * ONDAS_CTA;
  auto carregar_c_sh = [&](size_t q) __attribute__((always_inline)) -> uint4 {
    const uint32_t b8_c = static_cast<uint32_t>(q >> 6);
    const uint32_t qg_c = static_cast<uint32_t>(q & 63u);
    const uint32_t tok0_c = b8_c * 8u;
    if (desc_sh.num_macros == 0u || tok0_c >= tokens_shared_npu) return make_uint4(0u, 0u, 0u, 0u);
    uint32_t m_idx = 0u;
    while (m_idx + 1u < desc_sh.num_macros && tok0_c >= desc_sh.tok_fim[m_idx]) ++m_idx;
    const uint32_t b8_loc = (tok0_c - (m_idx ? desc_sh.tok_fim[m_idx - 1u] : 0u)) >> 3;
    const uint16_t *const ptr_sh_b8 =
        desc_sh.c_dn_gpu[m_idx] + static_cast<size_t>(b8_loc) * size_t(GRUPOS_CANAIS) * 64u;
    return *reinterpret_cast<const uint4 *>(ptr_sh_b8 + static_cast<size_t>(qg_c) * 256u + static_cast<size_t>(lane) * 8u);
  };
  const size_t q0_sh = static_cast<size_t>(blockIdx.x) * ONDAS_CTA + onda;
  uint4 raw_sh_cur = (q0_sh < total_quads) ? carregar_c_sh(q0_sh) : make_uint4(0u, 0u, 0u, 0u);

  for (size_t base_q = static_cast<size_t>(blockIdx.x) * ONDAS_CTA;
       base_q < total_quads;
       base_q += passo_q_sh) {
    const size_t quad = base_q + onda;
    const size_t quad_prox = quad + passo_q_sh;
    const uint4 raw_sh_prox = (quad_prox < total_quads) ? carregar_c_sh(quad_prox) : make_uint4(0u, 0u, 0u, 0u);
    const bool q_valido = (quad < total_quads);
    const uint32_t b8 = q_valido ? static_cast<uint32_t>(quad >> 6) : 0u;
    const uint32_t qg = q_valido ? static_cast<uint32_t>(quad & 63u) : 0u;
    const uint32_t tok0 = b8 * 8u;
    const bool b8_tem_sh = (q_valido && desc_sh.num_macros > 0u && tok0 < tokens_shared_npu);

    if (b8_tem_sh) {
      const uint32_t tok_in = tok0 + r_in;
      const float w_sh_in = (tok_in < tokens_shared_npu) ? compartilhado[tok_in] : 0.0f;
      float vals_sh[8];
      desempacotar_C_u4_em_f32(raw_sh_cur, vals_sh);
      const uint32_t col_sub = g_sub * 8u;
      #pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i) {
        lds_sh[onda][r_in][col_sub + i] = w_sh_in * vals_sh[i];
      }
    }
    raw_sh_cur = raw_sh_prox;
    __syncthreads();

    if (q_valido) {
      const uint32_t tok = tok0 + r_out;
      if (tok < tokens_total) {
        const bool tok_tem_sh = (desc_sh.num_macros > 0u && tok < tokens_shared_npu);
        const uint32_t k_gpu_tot = tem_roti
            ? contadores_gpu[static_cast<size_t>(tok) * moe_grande::BLOCOS_ACUMULADOR]
            : moe_grande::ESCOLHAS;
        uint32_t k_roti_gpu = moe_grande::ESCOLHAS;
        uint32_t k_roti_npu = 0u;
        if (tem_roti) {
          const uint32_t tem_shared_gpu = (tok >= tokens_shared_npu) ? 1u : 0u;
          k_roti_gpu = k_gpu_tot - tem_shared_gpu;
          k_roti_npu = moe_grande::ESCOLHAS - k_roti_gpu;
        }
        if (tok_tem_sh || k_roti_npu > 0u) {
          float soma[8];
          if (tok_tem_sh) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) soma[i] = lds_sh[onda][r_out][c4_out + i];
          } else {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) soma[i] = 0.0f;
          }
          const uint32_t col = qg * 32u + c4_out;
          for (uint32_t u = 0u; u < k_roti_npu; ++u) {
            const uint32_t r = a_linhas[static_cast<size_t>(tok) * moe_grande::PARCELAS + k_roti_gpu + u];
            const float wu = pesos_roti_vram[r];
            float vals[8];
            desempacotar_C_u4_em_f32(
                *reinterpret_cast<const uint4 *>(c_dn_roti_vram + static_cast<size_t>(r) * size_t(N_SHARED_DN_E3) + col),
                vals);
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) soma[i] += wu * vals[i];
          }
          if (y_moe_npu_bf16 != nullptr) {
            *reinterpret_cast<uint4 *>(y_moe_npu_bf16 + static_cast<size_t>(tok) * size_t(N_SHARED_DN_E3) + col) =
                empacotar_8_f32_em_bf16_u4_E3(soma);
          } else {
            auto *dst4 = reinterpret_cast<float4 *>(acumulador + static_cast<size_t>(tok) * passo_acum + col);
            if (k_gpu_tot == 0u) {
              dst4[0] = make_float4(soma[0], soma[1], soma[2], soma[3]);
              dst4[1] = make_float4(soma[4], soma[5], soma[6], soma[7]);
            } else {
              const float4 a0 = dst4[0];
              const float4 a1 = dst4[1];
              dst4[0] = make_float4(a0.x + soma[0], a0.y + soma[1], a0.z + soma[2], a0.w + soma[3]);
              dst4[1] = make_float4(a1.x + soma[4], a1.y + soma[5], a1.z + soma[6], a1.w + soma[7]);
            }
          }
        } else if (y_moe_npu_bf16 != nullptr) {
          const uint32_t col = qg * 32u + c4_out;
          *reinterpret_cast<uint4 *>(y_moe_npu_bf16 + static_cast<size_t>(tok) * size_t(N_SHARED_DN_E3) + col) =
              make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    __syncthreads();
  }

  __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
  __syncthreads();
  if (threadIdx.x == 0u) {
    const uint32_t feitos =
        __scoped_atomic_fetch_add(ptr_ctas_acum, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_SYSTEM) + 1u;
    if (feitos == gridDim.x) {
      *ptr_ctas_acum = 0u;
      for (uint32_t m = 0u; m < desc_sh.num_macros; ++m) {
        const uint64_t seq_m = seq_base_shared + uint64_t(m);
        const uint32_t sl = static_cast<uint32_t>((seq_m - 1ull) % SLOTS_ANEL_SHARED_E3);
        __scoped_atomic_store_n(&caixas_shared[sl].seq_slot_livre, seq_m, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
      }
    }
  }
}

} // namespace cadeia_NPU_E3
