/**
 * Soma real GPU/NPU da entrada GDN da camada 0 sob a sessão E3 persistente.
 * Responsabilidades: cobrir bancos externos por leases, preparar A, lançar a faixa F3 no fluxo 1, executar o programa e
 * consumir C, publicando por evento.
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc Não altera interface F3, peso INT8, acúmulo ou K128. A capacidade privada é conferida antes de qualquer uso.
 *   Preparo e consumo têm prova HIP explícita; um wait2 mais COMPLETED e FROM_DEVICE precedem o consumo. A espera final
 *   impede reescrever BOs enquanto o consumidor anterior usa C. A faixa complementar é enviada ao runtime logo após o
 *   lançamento, antes da espera do lote do fluxo 0, para correr durante a NPU. B já vem preparado da montagem.
 */
#pragma once
#include "montador_e3.hip.h"
#include "../prefill_denso/lancador_denso.h"
#include "../mxfp4_delta_e8m0.h"
#include "../int8_6b_patch_lossless.h"

namespace cadeia_NPU_E3 {

/**
 * Resolve o tamanho físico real em bytes de um banco `E8M0_DENSA` (bruto ou comprimido em `Delta-E8M0`) para leases E3,
 * inspecionando os `64 B` iniciais via `hipMemcpy` D2H com cache em RAM para nunca desreferenciar ponteiro device no host.
 *
 * @param ptr ponteiro device do banco `E8M0_DENSA`
 * @param bytes_brutos tamanho bruto nominal em bytes
 * @return size_t bytes físicos residentes no banco
 */
inline size_t bytes_lease_escala_e8m0_E3(const uint8_t *ptr, size_t bytes_brutos) {
  if (!ptr) return bytes_brutos;
  static std::mutex mtx;
  static std::unordered_map<uintptr_t, size_t> cache;
  const uintptr_t chave = reinterpret_cast<uintptr_t>(ptr);
  {
    std::lock_guard<std::mutex> trava(mtx);
    const auto it = cache.find(chave);
    if (it != cache.end()) return (it->second > 0u) ? it->second : bytes_brutos;
  }
  alignas(64) uint8_t buf64[64]{};
  const hipError_t err = hipMemcpy(buf64, ptr, sizeof(buf64), hipMemcpyDeviceToHost);
  if (err != hipSuccess) {
    throw std::runtime_error(std::string("E3 Delta-E8M0 lease header hipMemcpy(64B) failed: ") +
                             hipGetErrorString(err));
  }
  mxfp4_delta_e8m0::CabecalhoBancoDeltaE8M0 cab{};
  std::memcpy(&cab, buf64, sizeof(cab));
  const size_t fisico = (cab.magica == mxfp4_delta_e8m0::MAGICA_DELTA_E8M0)
      ? mxfp4_delta_e8m0::calcular_bytes_banco_delta_e8m0(cab.num_superblocos, cab.bytes_fluxo_exc)
      : 0u;
  {
    std::lock_guard<std::mutex> trava(mtx);
    if (cache.size() >= 16384u) cache.clear();
    cache[chave] = fisico;
  }
  return (fisico > 0u) ? fisico : bytes_brutos;
}

/**
 * Resolve o tamanho físico real em bytes de um banco `I8` (bruto ou comprimido em `Int8-6b-Patch`) para leases E3,
 * usando o cache host-safe `inspecionar_ponteiro_device_int8_6b_patch_host`.
 *
 * @param ptr ponteiro device do banco `I8`
 * @param bytes_brutos tamanho bruto nominal em bytes
 * @return size_t bytes físicos residentes no banco
 */
inline size_t bytes_lease_int8_E3(const int8_t *ptr, size_t bytes_brutos) {
  int8_6b_patch_lossless::CabecalhoBancoInt8Fixo6bPatch cab{};
  if (int8_6b_patch_lossless::inspecionar_ponteiro_device_int8_6b_patch_host(ptr, &cab)) {
    return static_cast<size_t>(cab.bytes_totais);
  }
  return bytes_brutos;
}

/** Confere que o descritor F3 é o da entrada GDN compatível com a divisão GPU/NPU (INT8 integral ou MXFP4 seletivo).
 * @param dados bancos completos F3
 * @return void
 * @throws std::invalid_argument forma diferente de [2048][N][K] ou descritor inválido
 * @llmdoc Chamado antes dos leases, no fio despachante. */
inline void exigir_dados_entrada_E3(const megakernel::prefill_denso::ParametrosDensos &dados) {
  if (dados.m != LINHAS_BLOCO_E3 || dados.n != N_TOTAL_ENTRADA_E3 || dados.k != K_ENTRADA_E3)
    throw std::invalid_argument("dense projection incompatible with the E3 operator");
  if (!dados.peso || !dados.escala)
    throw std::invalid_argument("E3 GDN input requires INT8 weights and scales for the NPU range");
  if (dados.pesoMXFP4 && !propriedades_modelo::ENTRADAS_MXFP4_SELETIVO)
    throw std::invalid_argument("non-selective MXFP4 GDN input is incompatible with E3");
  megakernel::prefill_denso::validar_densa(dados, megakernel::prefill_denso::ModoSaidaDensa::F32, 0, 0);
}

/** Executa o corpo denso dentro do escopo capturado da sessão, publicando em `F32_GDN_BLOCADA`.
 * @param camada índice da camada GDN cedida
 * @param dados bancos completos F3; descritores não são donos
 * @param programa vista do programa da sessão para `camada`
 * @param erros palavra U32 exclusiva E3 coberta por lease
 * @param grafo controle da sessão
 * @return void
 * @throws std::exception contrato, HIP/XRT ou quantização inválida
 * @llmdoc Erro de quantização é lançado depois de gravar os dois fluxos (sem usuário sem evento). Sucesso comprova o
 *   consumo blocado de C e a faixa GPU complementar antes de devolver o corpo. */
inline void executar_corpo_soma_densa_E3(
    uint32_t camada, const megakernel::prefill_denso::ParametrosDensos &dados,
    ProgramaEmprestado &programa, unsigned *erros, ControleSessaoE3 &grafo) {
  (void)grafo.obter_admissao_normal();
  programa.validar();
  if (&grafo != &programa.grafo) throw std::logic_error("E3 sum with different sessions");
  const float *escalas = dados.escala + DESL_CANAL_NPU_E3;
  validar_consumo(programa.C_GPU, escalas, dados.saidaF32);
  const size_t passo_i8 = leiaute_densas::passo_linha_int8(uint64_t(dados.k));
  grafo.exigir_lease(dados.x, size_t(dados.m) * dados.k * sizeof(uint16_t));
  if (dados.pesoMXFP4) {
    const size_t n_i8 = size_t(propriedades_modelo::GDN_LINHAS_QK_INT8);
    const size_t n_mx = size_t(propriedades_modelo::GDN_LINHAS_VZ_MXFP4);
    const size_t passo_mx = leiaute_densas::passo_ladrilho_mxfp4(uint64_t(dados.k));
    grafo.exigir_lease(dados.peso, bytes_lease_int8_E3(dados.peso, n_i8 * passo_i8));
    if (dados.pesoGPUComplemento) grafo.exigir_lease(dados.pesoGPUComplemento, n_i8 * passo_i8);
    grafo.exigir_lease(dados.escala, n_i8 * sizeof(float));
    grafo.exigir_lease(dados.pesoMXFP4, (n_mx / 16u) * passo_mx);
    grafo.exigir_lease(dados.escalaE8M0, bytes_lease_escala_e8m0_E3(dados.escalaE8M0, n_mx * size_t(dados.k / 32)));
    if (dados.pesoAB) {
      grafo.exigir_lease(dados.pesoAB, bytes_lease_int8_E3(dados.pesoAB, size_t(dados.linhasAB) * passo_i8));
      if (dados.pesoABGPUComplemento) grafo.exigir_lease(dados.pesoABGPUComplemento, size_t(dados.linhasAB) * passo_i8);
      grafo.exigir_lease(dados.escalaAB, size_t(dados.linhasAB) * sizeof(float));
    }
  } else {
    grafo.exigir_lease(dados.peso, bytes_lease_int8_E3(dados.peso, size_t(dados.n) * passo_i8));
    if (dados.pesoGPUComplemento) grafo.exigir_lease(dados.pesoGPUComplemento, size_t(dados.n) * passo_i8);
    grafo.exigir_lease(dados.escala, size_t(dados.n) * sizeof(float));
  }
  grafo.exigir_lease(dados.saidaF32, size_t(dados.m) * dados.n * sizeof(float));
  grafo.exigir_lease(erros, sizeof(unsigned));
  const auto fluxo_NPU = grafo.obter_fluxo(0), fluxo_GPU = grafo.obter_fluxo(1);
  grafo.obter_controle_B_unico().conferir_camada(camada, dados.peso);
  grafo.aguardar_entrada();
  grafo.iniciar_GPU(0);
  verificar_orquestracao_HIP(hipMemsetAsync(erros, 0, sizeof(unsigned), fluxo_NPU));
  hipLaunchKernelGGL(preparar_X_x1BF16_E3, dim3(256), dim3(256), 0, fluxo_NPU,
      dados.x, programa.A_GPU, erros, programa.forma);
  verificar_orquestracao_HIP(hipGetLastError());
  grafo.ordenar_fluxo1_apos_fluxo0();
  grafo.iniciar_GPU(1);
  auto dados_gpu = dados;
  if (dados_gpu.pesoGPUComplemento) dados_gpu.peso = dados_gpu.pesoGPUComplemento;
  if (dados_gpu.pesoABGPUComplemento) dados_gpu.pesoAB = dados_gpu.pesoABGPUComplemento;
  megakernel::prefill_denso::lancar_densa_faixa_GPU_E3(dados_gpu, true, fluxo_GPU);
  megakernel::prefill_denso::enviar_fluxo_sem_espera(fluxo_GPU);
  const unsigned erro = grafo.esperar_lote(erros);
  if (erro) {
    grafo.gravar_fluxos();
    throw std::runtime_error("E3 sum X quantization rejected, error=" + std::to_string(erro));
  }
  programa.submeter();
  programa.aguardar_saida();
  grafo.iniciar_GPU(0, true);
  hipLaunchKernelGGL(consumir_Y_escalado_blocado_E3, dim3(256), dim3(256), 0, fluxo_NPU,
      programa.C_GPU, escalas, dados.saidaF32);
  verificar_orquestracao_HIP(hipGetLastError());
  grafo.publicar_consumo_denso();
}

/** Compatibilidade para camada 0. */
inline void executar_corpo_soma_densa_E3(
    const megakernel::prefill_denso::ParametrosDensos &dados,
    ProgramaEmprestado &programa, unsigned *erros, ControleSessaoE3 &grafo) {
  executar_corpo_soma_densa_E3(0u, dados, programa, erros, grafo);
}

/** Gera os leases exatos da soma densa a partir das alocações com dono.
 * @param alocacoes donos fortes da arena e dos bancos densos
 * @param dados descritores F3 já conferidos por exigir_dados_entrada_E3
 * @param erros palavra U32 exclusiva E3
 * @return std::vector<LeaseRegiaoE3> leases nas faixas exigidas pela execução
 * @throws std::invalid_argument faixa, dono ou alias inválido
 * @llmdoc Não aloca nem toca o dispositivo; suporta modo INT8 integral e modo MXFP4 seletivo. */
inline std::vector<LeaseRegiaoE3> montar_leases_densa_E3(const std::vector<DonoAlocacaoE3> &alocacoes,
    const megakernel::prefill_denso::ParametrosDensos &dados, unsigned *erros) {
  const size_t passo_i8 = leiaute_densas::passo_linha_int8(uint64_t(dados.k));
  std::vector<RegiaoUsoE3> regioes;
  regioes.reserve(9);
  regioes.push_back({dados.x, size_t(dados.m) * dados.k * sizeof(uint16_t), false});
  if (dados.pesoMXFP4) {
    const size_t n_i8 = size_t(propriedades_modelo::GDN_LINHAS_QK_INT8);
    const size_t n_mx = size_t(propriedades_modelo::GDN_LINHAS_VZ_MXFP4);
    const size_t passo_mx = leiaute_densas::passo_ladrilho_mxfp4(uint64_t(dados.k));
    regioes.push_back({dados.peso, bytes_lease_int8_E3(dados.peso, n_i8 * passo_i8), false});
    if (dados.pesoGPUComplemento) regioes.push_back({dados.pesoGPUComplemento, n_i8 * passo_i8, false});
    regioes.push_back({dados.escala, n_i8 * sizeof(float), false});
    regioes.push_back({dados.pesoMXFP4, (n_mx / 16u) * passo_mx, false});
    regioes.push_back({dados.escalaE8M0, bytes_lease_escala_e8m0_E3(dados.escalaE8M0, n_mx * size_t(dados.k / 32)), false});
    if (dados.pesoAB) {
      regioes.push_back({dados.pesoAB, bytes_lease_int8_E3(dados.pesoAB, size_t(dados.linhasAB) * passo_i8), false});
      if (dados.pesoABGPUComplemento)
        regioes.push_back({dados.pesoABGPUComplemento, size_t(dados.linhasAB) * passo_i8, false});
      regioes.push_back({dados.escalaAB, size_t(dados.linhasAB) * sizeof(float), false});
    }
  } else {
    regioes.push_back({dados.peso, bytes_lease_int8_E3(dados.peso, size_t(dados.n) * passo_i8), false});
    if (dados.pesoGPUComplemento) regioes.push_back({dados.pesoGPUComplemento, size_t(dados.n) * passo_i8, false});
    regioes.push_back({dados.escala, size_t(dados.n) * sizeof(float), false});
  }
  regioes.push_back({dados.saidaF32, size_t(dados.m) * dados.n * sizeof(float), true});
  regioes.push_back({erros, sizeof(unsigned), true});
  std::vector<LeaseRegiaoE3> leases;
  leases.reserve(regioes.size());
  for (const auto &regiao : regioes) leases.push_back(arrendar_regiao_E3(alocacoes, regiao.ponteiro, regiao.bytes));
  recusar_alias_escrita_E3(regioes);
  return leases;
}

/** Entrega a soma densa de `slot_camada` (`camada`) ao trabalhador dedicado.
 * @param sessao sessão montada com trabalhador iniciado
 * @param slot_camada índice da camada na tabela de BOs/runs da sessão
 * @param camada índice lógico da camada GDN no modelo
 * @param fluxo_pipeline stream produtor (entrada gravada neste fio)
 * @param dados descritores F3
 * @param erros palavra exclusiva E3
 * @param leases capacidades fortes
 * @return EstadoOperacaoE3 SUBMETENDO se aceita
 * @throws std::logic_error trabalhador ausente ou ocupado
 * @llmdoc Concluir com sessao.aguardar_operacao(fluxo_pipeline). */
inline EstadoOperacaoE3 submeter_soma_densa_E3(SessaoE3 &sessao, size_t slot_camada, uint32_t camada,
    hipStream_t fluxo_pipeline, const megakernel::prefill_denso::ParametrosDensos &dados, unsigned *erros,
    std::vector<LeaseRegiaoE3> leases) {
  auto cedidos = std::make_shared<std::vector<LeaseRegiaoE3>>(std::move(leases));
  return sessao.entregar_trabalhador(fluxo_pipeline, [&sessao, slot_camada, camada, dados, erros, cedidos]() noexcept {
    return sessao.operar_densa(slot_camada, std::move(*cedidos),
                               [&](ProgramaEmprestado &programa, ControleSessaoE3 &grafo) {
                                 executar_corpo_soma_densa_E3(camada, dados, programa, erros, grafo);
                               });
  });
}

/** Compatibilidade para camada 0 (slot 0). */
inline EstadoOperacaoE3 submeter_soma_densa_E3(SessaoE3 &sessao, hipStream_t fluxo_pipeline,
    const megakernel::prefill_denso::ParametrosDensos &dados, unsigned *erros, std::vector<LeaseRegiaoE3> leases) {
  return submeter_soma_densa_E3(sessao, 0u, 0u, fluxo_pipeline, dados, erros, std::move(leases));
}
} // namespace cadeia_NPU_E3
