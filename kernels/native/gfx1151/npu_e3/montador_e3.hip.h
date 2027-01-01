/**
 * Sessão persistente da cadeia NPU E3: montagem única zero-pin, leases por camada e fila FIFO zero-drain.
 * Responsabilidades: carregar artefatos `.e3`, `.xclbin` universal (`_lr_urtp` ou base), contexto XRT, instruções e
 * BOs uma única vez na abertura da sessão; pré-formatar diretamente na GPU todos os BOs imutáveis `B`
 * (`ProgramaDensoE3`, `lookahead_denso`, `saida_densa`, `hc_baixo` e `shared_expert`) sobre `BufferPesoSomenteNPUE3`
 * usando lotes efêmeros `RegistroEfemeroCoarseNPU` (`0 B` de pin GPU permanente e `0 B` de banco `U8_E3_B` duplicado,
 * lendo nativamente `I8` bruto ou `Int8-6b-Patch`); operar `ProgramaDensoE3` em ping-pong (`A[2]/C[2]`) para
 * `1..CAMADAS_GDN_MODELO` camadas GDN sob leases e eventos próprios; drenar em fila FIFO única por ordem de stream os
 * pipelines zero-drain (`lookahead_denso`, `saida_densa`, `hc_baixo` e `shared_expert`) sobre o mesmo `xrt::hw_context`
 * sem troca de PDI; fechar explicitamente somente após quiescência GPU e XRT comprovada; exigir modo Turbo confirmado
 * pelo `xrt-smi` no Windows.
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc Admite somente assinaturas exatas ABI6/ABI8; slots extras ABI8 são aliases de A no mesmo grupo de memória.
 *   Não há cache externo, callback `run&` nem troca de `.xclbin` no meio da sessão. As capacidades de `ProgramaDensoE3`
 *   têm destrutor privado (uma por camada GDN cedida, com contagem finita): `publicar_consumo_denso` registra o evento
 *   do consumidor HIP sem bloquear a stream, e a prova de consumo ocorre antes de reutilizar o banco `C[paridade]`
 *   (no `esperar_lote` de mesma paridade, em `comprovar_consumo_pendente` ou antes do fechamento).
 */
#pragma once
#include "metadados_e3.hip.h"
#include "recursos_e3.hip.h"
#include "shared_expert_e3.hip.h"
#include "denso_lookahead_e3.hip.h"
#include "saida_densa_e3.hip.h"
#include "../dimensoes_modelo.h"
#include "energia_maxima_e3.hip.h"
#include "arbitro_npu_multiprocesso.h"
#include <hip/hip_ext.h>
#include "api_xrt_e3.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <thread>

namespace cadeia_NPU_E3 {

/** Nome do contrato .e3 da entrada GDN.
 * @return std::string "densa_M2048_K<K>_N<faixa NPU>.e3"
 * @llmdoc O gerador (tools/npu_e3/gerar_densa_e3.py) grava a forma com este nome. */
inline std::string nome_metadados_entrada_E3() {
  return "densa_M" + std::to_string(LINHAS_BLOCO_E3) + "_K" + std::to_string(K_ENTRADA_E3) +
         "_N" + std::to_string(N_FAIXA_NPU_E3) + ".e3";
}

/** Confere a forma declarada no artefato contra a entrada GDN do modelo compilado.
 * @param forma forma declarada nos metadados
 * @return void
 * @throws ErroIntegracao dimensões esperadas e obtidas
 * @llmdoc O ladrilho (linhas_C, linhas_A, colunas_unidade) vem do artefato e é conferido por validar_forma. */
inline void exigir_forma_entrada_E3(const Forma &forma) {
  if (forma.linhas == LINHAS_BLOCO_E3 && forma.reducao == K_ENTRADA_E3 && forma.colunas == N_FAIXA_NPU_E3) return;
  throw ErroIntegracao("mismatch between E3 xclbin and dimensoes_modelo (model_id=" +
                       std::to_string(dimensoes_modelo::MODELO_ID) + "): expected=" + nome_metadados_entrada_E3() +
                       ", obtained=(M=" + std::to_string(forma.linhas) + ",K=" + std::to_string(forma.reducao) +
                       ",N=" + std::to_string(forma.colunas) + ")");
}

/** Confere uma forma declarada para fase do `shared_expert` ou `moe_grouped` contra as dimensões esperadas.
 * @param forma forma declarada nos metadados `.e3`
 * @param m_esp linhas M por especialista esperadas (`2048/4096/8192` em `shared`, `256/512` em `moe_G8`)
 * @param k_esp redução K esperada
 * @param n_esp colunas N esperadas
 * @param nome nome do arquivo `.e3` esperado
 * @return void
 * @throws ErroIntegracao dimensões divergentes */
inline void exigir_forma_moe_E3(const Forma &forma, int m_esp, int k_esp, int n_esp, const std::string &nome) {
  if (forma.linhas == m_esp && forma.reducao == k_esp && forma.colunas == n_esp) return;
  throw ErroIntegracao("mismatch between MoE E3 artifact and dimensoes_modelo: expected=" + nome +
                       ", obtained=(M=" + std::to_string(forma.linhas) + ",K=" + std::to_string(forma.reducao) +
                       ",N=" + std::to_string(forma.colunas) + ")");
}

/** Compatibilidade para conferência `M=2048` do `shared_expert`. */
inline void exigir_forma_shared_E3(const Forma &forma, int k_esp, int n_esp, const std::string &nome) {
  exigir_forma_moe_E3(forma, LINHAS_BLOCO_E3, k_esp, n_esp, nome);
}

/** Indica se a camada `c` (`0 .. num_camadas - 1`) pode receber lotes `moe_roteado` na política ativa.
 * @param c índice da camada (`0 .. num_camadas - 1`)
 * @param num_camadas total de camadas do modelo
 * @param roti_so_qsa verdadeiro em modo `auto` (`lotes_roti_cfg == -1`) no `Flash-Next` ou em GPUs `>= 20` WGPs no `Qwen4`, onde apenas janelas QSA usam `moe_roteado`
 * @return bool verdadeiro nas camadas QSA e nas camadas GDN imediatamente anteriores a uma QSA (`Onda B` cruzada com `Onda A` da QSA) */
constexpr bool camada_elegivel_b_pool_roti_E3(size_t c, size_t num_camadas, bool roti_so_qsa) noexcept {
  if (!roti_so_qsa) return true;
  constexpr size_t I = size_t(dimensoes_modelo::INTERVALO_ATENCAO);
  constexpr size_t CAMADA_PLE_E3 = 1u;
  if (((c + 1u) % I) == 0u) return true;
  return (c + 1u < num_camadas) && (c + 1u > CAMADA_PLE_E3) && (((c + 2u) % I) == 0u);
}

/** Bytes totais dos BOs XRT do pipeline zero-drain da Metade B MoE (`shared_expert` `GU+DN` + `moe_roteado` opcional).
 * @param num_camadas camadas MoE do modelo (`40` no Qwen4, `48` no Flash-Next)
 * @param com_shared verdadeiro quando `shared_expert` `GU+DN` está ativo
 * @param com_roti verdadeiro quando lotes agrupados de especialistas roteados `moe_G8_*` estão ativos
 * @param roti_so_qsa verdadeiro quando `B_pool` é montado apenas nas camadas que alimentam janelas QSA
 * @param orc orçamento adaptativo de cache e anéis pela RAM física do host
 * @return size_t bytes arredondados a 64 KiB
 * @llmdoc Reflete exatamente a alocação real de `ProgramaSharedExpertE3::montar` em `128 GB`, `64 GB` e `48 GB`. */
inline size_t bytes_BO_moe_E3(size_t num_camadas, bool com_shared, bool com_roti, bool roti_so_qsa = false,
                              const OrcamentoBOE3 &orc = calcular_orcamento_bo_E3()) {
  const auto arredondar = [](size_t bytes) { return (bytes + 65535u) / 65536u * 65536u; };
  size_t total = 0u;
  if (com_shared) {
    const size_t a_gu = arredondar(size_t(LINHAS_MACRO_SHARED_E3) * size_t(K_SHARED_GU_E3 / 8) * 9u);
    const size_t c_gu = arredondar(size_t(LINHAS_MACRO_SHARED_E3) * size_t(N_SHARED_GU_E3) * 2u);
    const size_t a_dn = arredondar(size_t(LINHAS_MACRO_SHARED_E3) * size_t(K_SHARED_DN_E3 / 8) * 9u);
    const size_t c_dn = arredondar(size_t(LINHAS_MACRO_SHARED_E3) * size_t(N_SHARED_DN_E3) * 2u);
    const size_t b_gu = arredondar(size_t(N_SHARED_GU_E3) * size_t(K_SHARED_GU_E3 / 8) * 9u);
    const size_t b_dn = arredondar(size_t(N_SHARED_DN_E3) * size_t(K_SHARED_DN_E3 / 8) * 9u);
    total += size_t(orc.slots_shared) * (a_gu + c_gu + a_dn + c_dn) + num_camadas * (b_gu + b_dn);
  }
  if (com_roti) {
    const size_t m_tot = size_t(GRUPOS_MOE_ROTEADO_E3) * size_t(orc.m_max_roti);
    const size_t a_gu = arredondar(m_tot * size_t(K_SHARED_GU_E3 / 8) * 9u);
    const size_t c_gu = arredondar(m_tot * size_t(N_SHARED_GU_E3) * 2u);
    const size_t a_dn = arredondar(m_tot * size_t(K_SHARED_DN_E3 / 8) * 9u);
    const size_t c_dn = arredondar(m_tot * size_t(N_SHARED_DN_E3) * 2u);
    const size_t pool_b_gu = arredondar(size_t(orc.e_cache_roti) * size_t(N_SHARED_GU_E3) * size_t(K_SHARED_GU_E3 / 8) * 9u);
    const size_t pool_b_dn = arredondar(size_t(orc.e_cache_roti) * size_t(N_SHARED_DN_E3) * size_t(K_SHARED_DN_E3 / 8) * 9u);
    size_t cam_roti = 0u;
    for (size_t c = 0u; c < num_camadas; ++c) {
      if (camada_elegivel_b_pool_roti_E3(c, num_camadas, roti_so_qsa)) ++cam_roti;
    }
    total += size_t(orc.slots_roti) * (a_gu + c_gu + a_dn + c_dn) + cam_roti * (pool_b_gu + pool_b_dn);
  }
  return total;
}

/** Compatibilidade com chamadores que consultam apenas o orçamento do `shared_expert`. */
inline size_t bytes_BO_shared_E3(const Forma &, size_t num_camadas) {
  return bytes_BO_moe_E3(num_camadas, true, false);
}

/** Bytes dos BOs XRT (A, `num_camadas` bancos B e C, arredondados a 64 KiB) de uma forma.
 * @param forma forma validada
 * @param num_camadas quantidade de camadas GDN cedidas à NPU (padrão 1)
 * @return size_t bytes reservados
 * @llmdoc Mesmo arredondamento de BufferCompartilhado::montar. */
inline size_t bytes_BO_E3(const Forma &forma, size_t num_camadas = 1) {
  const auto arredondar = [](size_t bytes) { return (bytes + 65535) / 65536 * 65536; };
  const size_t nB = num_camadas ? num_camadas : 1u;
  return 2u * arredondar(static_cast<size_t>(forma.linhas) * forma.reducao / 8 * 9) +
         nB * arredondar(static_cast<size_t>(forma.colunas) * forma.reducao / 8 * 9) +
         2u * arredondar(static_cast<size_t>(forma.linhas) * forma.colunas * 2);
}

/** Descritor de pesos imutáveis `B` de uma camada GDN cedida à sessão E3 na montagem.
 * @llmdoc `peso_int8` é o ponteiro canônico verificado por `ControladorBUnicoE3` a cada bloco (`I8` bruto ou banco
 *   comprimido sem perda `Int8-6b-Patch` quando `bytes_int8_p6b > 0` ou com assinatura mágica no cabeçalho). Quando
 *   `peso_b_preformatado == nullptr`, `SessaoE3::montar()` formata `B` diretamente na GPU em `BufferPesoSomenteNPUE3`
 *   via `RegistroEfemeroCoarseNPU` (`0 B` de pin GPU permanente e `0 B` de banco `U8_E3_B` duplicado). */
struct EntradaCamadaBMontagemE3 {
  uint32_t camada = 0;
  const int8_t *peso_int8 = nullptr;
  const uint8_t *peso_b_preformatado = nullptr;
  uint64_t bytes_int8_p6b = 0;
  uint32_t passo_linha_int8 = 0;
};

/** Valida no host o ponteiro e os metadados opcionais `Int8-6b-Patch` / passo de linha de um banco INT8 na montagem E3.
 * @param peso_int8 ponteiro device do banco de pesos (`I8` bruto ou `CabecalhoBancoInt8Fixo6bPatch`)
 * @param bytes_int8_p6b tamanho declarado do banco `Int8-6b-Patch` (`0` quando bruto ou autodeteção por mágica)
 * @param passo_linha_int8 passo explícito em bytes por linha quando bruto (`0` usa o passo padrão do leiaute)
 * @param k_fonte_esperado largura `K` esperada da matriz de pesos de origem
 * @param contexto rótulo do estágio E3 para diagnóstico fail-loud
 * @return void
 * @throws std::invalid_argument ponteiro nulo ou `passo_linha_int8` menor que `k_fonte_esperado`
 * @throws ErroIntegracao `bytes_int8_p6b > 0` incompatível com o cabeçalho `CabecalhoBancoInt8Fixo6bPatch` no device
 * @llmdoc Não realiza fallback silencioso caso `bytes_int8_p6b > 0` aponte para buffer truncado ou sem mágica `P6B`. */
inline void validar_contrato_peso_int8_montagem_E3(
    const int8_t *peso_int8, uint64_t bytes_int8_p6b, uint32_t passo_linha_int8,
    int k_fonte_esperado, const char *contexto) {
  if (!peso_int8) {
    throw std::invalid_argument(std::string(contexto) + ": missing INT8 weight pointer in E3 assembly");
  }
  if (passo_linha_int8 != 0u && static_cast<int>(passo_linha_int8) < k_fonte_esperado) {
    throw std::invalid_argument(std::string(contexto) + ": passo_linha_int8 smaller than source reduction K");
  }
  if (bytes_int8_p6b != 0ull) {
    int8_6b_patch_lossless::CabecalhoBancoInt8Fixo6bPatch cab{};
    if (bytes_int8_p6b < sizeof(cab) ||
        !int8_6b_patch_lossless::inspecionar_ponteiro_device_int8_6b_patch_host(peso_int8, &cab) ||
        cab.colunas != static_cast<uint32_t>(k_fonte_esperado) ||
        bytes_int8_p6b < cab.bytes_totais) {
      throw ErroIntegracao(std::string(contexto) + ": bytes_int8_p6b mismatch with device Int8-6b-Patch header");
    }
  }
}

/** Região usada pela operação, com indicação de escrita para conferir aliases.
 * @llmdoc Auxiliar host da montagem de leases; não é exposto a kernels. */
struct RegiaoUsoE3 {
  const void *ponteiro;
  size_t bytes;
  bool escrita;
};

/** Recusa sobreposição de região escrita com qualquer outra região.
 * @param regioes regiões declaradas da operação
 * @return void
 * @throws std::invalid_argument alias de escrita
 * @llmdoc Leitura/leitura pode coincidir; escrita nunca. */
inline void recusar_alias_escrita_E3(const std::vector<RegiaoUsoE3> &regioes) {
  for (size_t i = 0; i < regioes.size(); ++i)
    for (size_t j = i + 1; j < regioes.size(); ++j) {
      if (!regioes[i].escrita && !regioes[j].escrita) continue;
      const auto a = reinterpret_cast<uintptr_t>(regioes[i].ponteiro);
      const auto b = reinterpret_cast<uintptr_t>(regioes[j].ponteiro);
      if (a < b + regioes[j].bytes && b < a + regioes[i].bytes)
        throw std::invalid_argument("E3 written region overlaps another region of the operation");
    }
}

/** Descrição literal de um argumento da ABI E3 publicada pelo SDK.
 * @llmdoc Strings são contratos externos; não normalizar nomes ou tipos. */
struct ArgumentoAssinaturaE3 {
  const char *nome;
  const char *tipo;
  uint64_t bytes;
  uint64_t deslocamento;
};

/** Prefixo ABI6 e extensão ABI8 do kernel MLIR_AIE.
 * @llmdoc Índice é a posição; ABI6 termina em bo2 e ABI8 termina em bo4.
 *   Qualificador/endereço host não são expostos pela API pública xclbin::arg. */
inline constexpr std::array<ArgumentoAssinaturaE3, 8> ARGUMENTOS_ASSINATURA_E3{{
    {"opcode", "uint64_t", 8, 0x00}, {"instr", "char *", 8, 0x08},
    {"ninstr", "uint32_t", 4, 0x10}, {"bo0", "void*", 8, 0x14},
    {"bo1", "void*", 8, 0x1c}, {"bo2", "void*", 8, 0x24},
    {"bo3", "void*", 8, 0x2c}, {"bo4", "void*", 8, 0x34}}};

/** Confere assinatura inteira usando o carregador de metadados XRT.
 * @param kernel único kernel extraído do xclbin carregado dos bytes lidos do disco (sem conferência de bytes)
 * @return size_t quantidade exata: 6 ou 8
 * @throws std::invalid_argument kernel, ordem, nome, tipo, tamanho ou offset divergente
 * @llmdoc Sem parser XML próprio. Não admite argumentos desconhecidos nem
 *   contagem genérica >=6. Esta conferência não atesta o uso dos slots extras. */
inline size_t validar_assinatura_programa_E3(const xrt::xclbin::kernel &kernel) {
  const auto quantidade = kernel.get_num_args();
  if (kernel.get_name() != "MLIR_AIE" || kernel.get_type() != xrt::xclbin::kernel::kernel_type::dpu ||
      (quantidade != 6 && quantidade != 8))
    throw std::invalid_argument("incompatible E3 kernel or argument count");
  const auto argumentos = kernel.get_args();
  if (argumentos.size() != quantidade) throw std::invalid_argument("E3 metadata with incomplete arguments");
  for (size_t indice = 0; indice < quantidade; ++indice) {
    const auto &recebido = argumentos[indice];
    const auto &esperado = ARGUMENTOS_ASSINATURA_E3[indice];
    if (recebido.get_index() != indice || recebido.get_name() != esperado.nome ||
        recebido.get_host_type() != esperado.tipo || recebido.get_size() != esperado.bytes ||
        recebido.get_offset() != esperado.deslocamento)
      throw std::invalid_argument("E3 signature mismatch in argument " + std::to_string(indice));
  }
  return quantidade;
}

/** Sessão concreta, exclusiva e serial, com montagem única.
 * @llmdoc Todos os objetos de dispositivo são membros (diretos ou descendentes)
 *   antes da primeira API. Só destruir_vazia alcança o destrutor privado. O
 *   coordenador mantém a capacidade durante toda a sessão de prefill. */
class SessaoE3 final : public ControleSessaoE3 {
  /** Base estática privada: não pode escapar para outro cache/owner.
   * @llmdoc Dispositivo pai pertence ao owner exterior e morre por último. */
  struct ProgramaCarregado {
    ArtefatoE3 artefato;
    std::unique_ptr<xrt::xclbin> binario;
    std::unique_ptr<xrt::hw_context> contexto;
    std::unique_ptr<xrt::kernel> kernel;
    std::unique_ptr<xrt::bo> instrucoes;
    size_t quantidade_argumentos = 0;

    /** Guarda os bytes lidos do artefato, sem criar objetos de dispositivo.
     * @param lido artefato cujo conteúdo será carregado literalmente
     * @return ProgramaCarregado base host
     * @llmdoc A base entra no owner antes de montar. Os bytes vêm de carregar_artefato_E3 sem conferência. */
    explicit ProgramaCarregado(ArtefatoE3 lido) : artefato(std::move(lido)) {}

    /** Monta base sob latch de transferências do mesmo grafo.
     * @param dispositivo pai pertencente ao owner exterior
     * @param grafo controlador de usuários
     * @return void
     * @throws std::exception contrato ou falha XRT
     * @llmdoc Confere ABI6/8 antes de registrar. ABI8 exige grupo idêntico para o
     *   alias A/bo3/bo4 antes de adquirir qualquer BO (sem ele o mesmo BO não pode
     *   ser passado nos três argumentos); a versão dos metadados não é exigida.
     *   Inclui instruções no protocolo; erro de sync não desfaz a base nem concede
     *   liberação. */
    void montar(xrt::device &dispositivo, ControleSessaoE3 &grafo) {
      (void)grafo.obter_admissao_normal();
      grafo.exigir_escopo();
      if (artefato.instrucoes.empty() || artefato.instrucoes.size() % 4 ||
          artefato.instrucoes.size() / 4 > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("invalid E3 instruction size");
      binario = std::make_unique<xrt::xclbin>(std::string_view(
          reinterpret_cast<const char *>(artefato.binario.data()), artefato.binario.size()));
      const auto kernels = binario->get_kernels();
      if (kernels.size() != 1) throw std::invalid_argument("E3 xclbin requires a single kernel");
      quantidade_argumentos = validar_assinatura_programa_E3(kernels[0]);
      dispositivo.register_xclbin(*binario);
      try {
        const auto qos = selecionar_qos_hw_context_E3<xrt::hw_context::cfg_param_type>(false);
        contexto = std::make_unique<xrt::hw_context>(dispositivo, binario->get_uuid(), qos);
      } catch (const std::exception &ex_qos) {
        std::fprintf(stderr, "NPU E3 notice: hw_context gops=50000 unavailable (%s); using default QoS context\n",
                     ex_qos.what());
        std::fflush(stderr);
        contexto = std::make_unique<xrt::hw_context>(dispositivo, binario->get_uuid());
      }
      kernel = std::make_unique<xrt::kernel>(*contexto, kernels[0].get_name());
      if (quantidade_argumentos == 8) {
        const int grupo_A = kernel->group_id(3);
        if (grupo_A < 0 || kernel->group_id(6) != grupo_A || kernel->group_id(7) != grupo_A)
          throw std::invalid_argument("extra E3 ABI8 slots without a group compatible with A alias");
      }
      instrucoes = std::make_unique<xrt::bo>(dispositivo, artefato.instrucoes.size(),
          XCL_BO_FLAGS_CACHEABLE, kernel->group_id(1));
      std::memcpy(instrucoes->map<void *>(), artefato.instrucoes.data(), artefato.instrucoes.size());
      grafo.sincronizar(*instrucoes, XCL_BO_SYNC_BO_TO_DEVICE, instrucoes->size());
    }

    /** Libera a base depois de eliminar todos os runs e BOs dependentes.
     * @return void
     * @llmdoc Chamado exclusivamente pelo fechamento ordenado do owner. */
    void fechar() {
      instrucoes.reset(); kernel.reset(); contexto.reset(); binario.reset();
    }
  };

  /** Programa da entrada GDN: base, BOs ping-pong `A[2]` e `C[2]`, um BO `B` zero-pin e dois runs pré-vinculados por camada cedida.
   * @llmdoc Montado uma vez; fechado só no fechamento da sessão. Os BOs `B` usam `BufferPesoSomenteNPUE3` (`0 B` de pin permanente). */
  struct ProgramaDensoE3 {
    std::unique_ptr<ProgramaCarregado> base;
    std::array<BufferCompartilhado, 2> A, C;
    std::vector<BufferPesoSomenteNPUE3> B;
    std::vector<std::array<std::unique_ptr<xrt::run>, 2>> comandos;

    /** Monta os recursos do programa já armazenado no owner, com a base já montada.
     * @param dispositivo pai estável
     * @param grafo controle que conserva a capacidade privada NORMAL
     * @param entradas_camadas camadas GDN cedidas com ponteiros de pesos (`I8` bruto ou `Int8-6b-Patch`)
     * @return void
     * @throws std::exception falha HIP/XRT ou contrato de pesos inválido
     * @llmdoc Aquisição parcial mantém BOs e registro parcial no grafo. ABI8 vincula bo3/bo4 ao MESMO BO A[par] do par. */
    void montar(xrt::device &dispositivo, ControleSessaoE3 &grafo,
                const std::vector<EntradaCamadaBMontagemE3> &entradas_camadas) {
      const auto *admissao = grafo.obter_admissao_normal();
      if (entradas_camadas.empty() || entradas_camadas.size() > CAMADAS_GDN_MODELO)
        throw std::invalid_argument("invalid number of ceded GDN layers in E3 assembly");
      const auto &f = base->artefato.forma;
      const size_t bytes_A = static_cast<size_t>(f.linhas) * f.reducao / 8 * 9;
      const size_t bytes_B = static_cast<size_t>(f.colunas) * f.reducao / 8 * 9;
      const size_t bytes_C = static_cast<size_t>(f.linhas) * f.colunas * 2;
      for (size_t par = 0; par < 2; ++par) {
        A[par].montar(dispositivo, base->kernel->group_id(3), bytes_A, admissao);
        C[par].montar(dispositivo, base->kernel->group_id(5), bytes_C, admissao);
      }
      const int grupo_B = base->kernel->group_id(4);
      B.resize(entradas_camadas.size());
      comandos.reserve(entradas_camadas.size());
      for (size_t s = 0; s < entradas_camadas.size(); ++s) {
        const auto &ent = entradas_camadas[s];
        validar_contrato_peso_int8_montagem_E3(
            ent.peso_int8, ent.bytes_int8_p6b, ent.passo_linha_int8, f.reducao, "ProgramaDensoE3");
        if (ent.peso_b_preformatado != nullptr &&
            (f.colunas_unidade != COLUNAS_UNIDADE_PADRAO_E3 || bytes_B != BYTES_B_NPU_E3)) {
          throw ErroIntegracao("pre-formatted E3 B bank incompatible with artifact unit columns");
        }
        B[s].montar(dispositivo, grupo_B, bytes_B, admissao);
        std::array<std::unique_ptr<xrt::run>, 2> par_cmds{};
        for (size_t par = 0; par < 2; ++par) {
          auto cmd = std::make_unique<xrt::run>(*base->kernel);
          cmd->set_arg(0, uint64_t{3});
          cmd->set_arg(1, *base->instrucoes);
          cmd->set_arg(2, static_cast<uint32_t>(base->artefato.instrucoes.size() / 4));
          cmd->set_arg(3, *A[par].buffer);
          cmd->set_arg(4, *B[s].buffer);
          cmd->set_arg(5, *C[par].buffer);
          if (base->quantidade_argumentos == 8) {
            cmd->set_arg(6, *A[par].buffer);
            cmd->set_arg(7, *A[par].buffer);
          }
          par_cmds[par] = std::move(cmd);
        }
        comandos.push_back(std::move(par_cmds));
      }
    }

    /** Cria vista apenas para o corpo síncrono sob escopo capturado, alternando o par `(A[par], C[par])`.
     * @param slot_camada índice `0 .. comandos.size() - 1` da camada cedida
     * @param par_buf par ping-pong (`0` ou `1`) desta submissão
     * @param grafo owner de todos os usuários
     * @return ProgramaEmprestado vista interna, nunca lease independente
     * @llmdoc O owner não expõe este método a chamadores do pipeline. */
    ProgramaEmprestado emprestar(size_t slot_camada, size_t par_buf, ControleSessaoE3 &grafo) {
      grafo.exigir_escopo();
      if (slot_camada >= comandos.size() || par_buf >= 2) throw std::out_of_range("E3 layer/ping-pong slot out of range");
      return {base->artefato.forma, *comandos[slot_camada][par_buf], *A[par_buf].buffer, *C[par_buf].buffer,
          static_cast<uint8_t *>(A[par_buf].GPU), static_cast<uint16_t *>(C[par_buf].GPU), grafo};
    }

    /** Fecha os runs, depois os BOs e por último a base.
     * @return void
     * @throws std::exception erro de desregistro HIP nos anéis `A`/`C`
     * @llmdoc Falha conserva o restante na sessão. */
    void fechar() {
      comandos.clear();
      for (auto &c_buf : C) c_buf.fechar();
      for (auto &b_buf : B) b_buf.fechar();
      B.clear();
      for (auto &a_buf : A) a_buf.fechar();
      if (base) { base->fechar(); base.reset(); }
    }
  };

  /** Programa zero-drain completo da Metade B MoE (`shared_expert` `GU+DN` + lotes agrupados `moe_G8_*` `GU+DN`) sobre `denso.base` (`_lr_urtp`, `0` troca de PDI, `0 B` de VRAM extra). */
  struct ProgramaSharedExpertE3 {
    bool ativo = false;
    bool ativo_shared = false;
    bool ativo_roti = false;
    int32_t lotes_roti_cfg = -1; ///< `-1` = auto por `S`, `-2` = eco, `0` = desligado, `1..16` = `x256`, `101..116` = `x512`
    uint32_t slots_shared_ativos = SLOTS_ANEL_SHARED_E3;
    uint32_t slots_roti_ativos = SLOTS_ANEL_MOE_ROTEADO_E3;
    uint32_t m_max_roti_ativo = M_MAX_SLOT_MOE_ROTEADO_E3;
    uint32_t e_cache_roti_ativo = E_CACHE_MOE_ROTEADO_E3;

    Forma forma_gu_2048{};
    std::array<std::unique_ptr<xrt::bo>, 3> inst_sh_gu; ///< `[0]=2048, [1]=4096, [2]=8192`
    std::array<uint32_t, 3> ninstr_sh_gu{};
    std::array<std::unique_ptr<xrt::bo>, 3> inst_sh_dn;
    std::array<uint32_t, 3> ninstr_sh_dn{};

    std::array<BufferCompartilhado, SLOTS_ANEL_SHARED_E3> A_gu;
    std::array<BufferCacheavelHostE3, SLOTS_ANEL_SHARED_E3> C_gu;
    std::array<BufferCacheavelHostE3, SLOTS_ANEL_SHARED_E3> A_dn;
    std::array<BufferCompartilhado, SLOTS_ANEL_SHARED_E3> C_dn;
    CaixaSinalSharedE3 *caixas = nullptr;
    std::vector<BufferPesoSomenteNPUE3> B_gu;
    std::vector<BufferPesoSomenteNPUE3> B_dn;
    std::vector<std::vector<float>> esc_sh_gate_host;
    std::vector<std::vector<float>> esc_sh_up_host;
    std::vector<const float *> esc_sh_down_gpu;
    std::vector<EntradaCamadaSharedMontagemE3> bancos_moe_gpu;

    std::array<std::array<std::unique_ptr<xrt::bo>, 2>, 2> inst_roti_gu; ///< `[forma 256/512][ping 0/1]`
    std::array<uint32_t, 2> ninstr_roti_gu{};
    std::array<std::vector<PatchBMoEE3>, 2> patches_roti_gu;
    std::array<std::array<std::unique_ptr<xrt::bo>, 2>, 2> inst_roti_dn; ///< `[forma 256/512][ping 0/1]`
    std::array<uint32_t, 2> ninstr_roti_dn{};
    std::array<std::vector<PatchBMoEE3>, 2> patches_roti_dn;
    std::array<BufferCompartilhado, SLOTS_ANEL_MOE_ROTEADO_E3> A_roti_gu;
    std::array<BufferCacheavelHostE3, SLOTS_ANEL_MOE_ROTEADO_E3> C_roti_gu;
    std::array<BufferCacheavelHostE3, SLOTS_ANEL_MOE_ROTEADO_E3> A_roti_dn;
    std::array<BufferCompartilhado, SLOTS_ANEL_MOE_ROTEADO_E3> C_roti_dn;
    PonteSwiGLUCPUAVX2E3 ponte_cpu;
    std::vector<std::unique_ptr<xrt::bo>> B_pool_gu;
    std::vector<std::unique_ptr<xrt::bo>> B_pool_dn;
    std::vector<std::array<uint32_t, moe_grande::PALAVRAS_MASCARA_MOE_NPU>> mascaras_cache_roti;
    CaixaSinalMoERoteadoE3 *caixas_roti = nullptr;
    uint32_t *contador_ctas_acum = nullptr;

    static constexpr size_t MAX_JOBS_MOE_CAMADA = SLOTS_ANEL_SHARED_E3 + SLOTS_ANEL_MOE_ROTEADO_E3;

    std::array<std::unique_ptr<xrt::run>, 2> runs;
    hipEvent_t evento_uso_gpu = nullptr;
    size_t quantidade_argumentos = 0;
    size_t bytes_A_gu_2k = 0, bytes_C_gu_2k = 0, bytes_A_dn_2k = 0, bytes_C_dn_2k = 0;
    size_t bytes_B_gu = 0, bytes_B_dn = 0;
    size_t bytes_B_roti_gu = 0, bytes_B_roti_dn = 0;
    uint64_t prazo_ciclos = 0;

    /** Monta instruções `GU+DN` (`shared` `2k/4k/8k` e `moe_G8` `256/512`), anéis coerentes adaptativos e BOs `B_gu/B_dn` (`0 B` VRAM). */
    void montar(xrt::device &dispositivo, ProgramaCarregado &base_denso, SessaoE3 &grafo, int dev_hip,
                const std::filesystem::path &dir,
                const std::vector<EntradaCamadaSharedMontagemE3> &entradas_shared,
                bool habilitar_shared, int32_t lotes_moe_cfg, const OrcamentoBOE3 &orc) {
      const auto *admissao = grafo.obter_admissao_normal();
      grafo.exigir_escopo();
      if constexpr (!MODELO_SUPORTA_SHARED_E3) {
        return;
      }
      if (entradas_shared.empty() || (!habilitar_shared && lotes_moe_cfg == 0)) return;
      if (entradas_shared.size() != size_t(dimensoes_modelo::CAMADAS))
        throw std::invalid_argument("MoE E3 assembly requires all model layers");
      if (!orc.slots_shared || orc.slots_shared > SLOTS_ANEL_SHARED_E3 ||
          !orc.slots_roti || orc.slots_roti > SLOTS_ANEL_MOE_ROTEADO_E3 ||
          (orc.m_max_roti != 256u && orc.m_max_roti != 512u) || orc.m_max_roti > M_MAX_SLOT_MOE_ROTEADO_E3 ||
          !orc.e_cache_roti || orc.e_cache_roti > E_CACHE_MOE_ROTEADO_E3)
        throw std::invalid_argument("MoE E3 adaptive BO budget outside ring/cache bounds");
      slots_shared_ativos = orc.slots_shared;
      slots_roti_ativos = orc.slots_roti;
      m_max_roti_ativo = orc.m_max_roti;
      e_cache_roti_ativo = orc.e_cache_roti;
      bancos_moe_gpu = entradas_shared;
      for (size_t c = 0; c < entradas_shared.size(); ++c) {
        const auto &e = entradas_shared[c];
        const bool tem_sh_i8 =
            (e.shared_gate_i8 && e.shared_gate_esc && e.shared_up_i8 && e.shared_up_esc &&
             e.shared_down_i8 && e.shared_down_esc);
        const bool parcial_sh_i8 = !tem_sh_i8 &&
            (e.shared_gate_i8 || e.shared_gate_esc || e.shared_up_i8 || e.shared_up_esc ||
             e.shared_down_i8 || e.shared_down_esc);
        const bool exige_mx = (lotes_moe_cfg != 0) || !tem_sh_i8;
        if (e.camada != uint32_t(c) || parcial_sh_i8 ||
            (exige_mx && (!e.gate_w || !e.gate_s || !e.up_w || !e.up_s || !e.down_w || !e.down_s)) ||
            (lotes_moe_cfg != 0 && !e.roteador_w))
          throw std::invalid_argument("MoE E3 assembly received incomplete or unsorted layer pointers");
      }

      auto &krn = *base_denso.kernel;
      quantidade_argumentos = base_denso.quantidade_argumentos;
      const int grp_inst = krn.group_id(1);
      const int grp_A = krn.group_id(3);
      const int grp_B = krn.group_id(4);
      const int grp_C = krn.group_id(5);
      const auto arredondar = [](size_t b) { return ((b + 65535u) / 65536u) * 65536u; };

      auto carregar_inst = [&](const std::string &nome, int m_esp, int k_esp, int n_esp,
                               std::unique_ptr<xrt::bo> &bo_dst, uint32_t &ninstr_dst) -> Forma {
        auto art = carregar_artefato_E3(dir / nome);
        exigir_forma_moe_E3(art.forma, m_esp, k_esp, n_esp, nome);
        if (art.forma.linhas_C != 64 || art.forma.linhas_A != 16)
          throw ErroIntegracao("MoE E3 artifact " + nome + " outside 64x16 A-tile contract");
        if (art.binario != base_denso.artefato.binario)
          throw ErroIntegracao("MoE E3 artifact " + nome + " must share the universal _lr_urtp xclbin of base_denso");
        if (art.instrucoes.empty() || art.instrucoes.size() % 4u)
          throw std::invalid_argument("invalid instruction size in MoE E3 artifact " + nome);
        bo_dst = std::make_unique<xrt::bo>(dispositivo, art.instrucoes.size(), XCL_BO_FLAGS_CACHEABLE, grp_inst);
        std::memcpy(bo_dst->map<void *>(), art.instrucoes.data(), art.instrucoes.size());
        grafo.sincronizar(*bo_dst, XCL_BO_SYNC_BO_TO_DEVICE, bo_dst->size());
        ninstr_dst = static_cast<uint32_t>(art.instrucoes.size() / 4u);
        return art.forma;
      };

      bytes_A_gu_2k = size_t(LINHAS_BLOCO_E3) * size_t(K_SHARED_GU_E3 / 8) * 9u;
      bytes_C_gu_2k = size_t(LINHAS_BLOCO_E3) * size_t(N_SHARED_GU_E3) * 2u;
      bytes_A_dn_2k = size_t(LINHAS_BLOCO_E3) * size_t(K_SHARED_DN_E3 / 8) * 9u;
      bytes_C_dn_2k = size_t(LINHAS_BLOCO_E3) * size_t(N_SHARED_DN_E3) * 2u;
      bytes_B_gu = size_t(N_SHARED_GU_E3) * size_t(K_SHARED_GU_E3 / 8) * 9u;
      bytes_B_dn = size_t(N_SHARED_DN_E3) * size_t(K_SHARED_DN_E3 / 8) * 9u;

      if (habilitar_shared) {
        static constexpr int MS_SH[3] = {2048, 4096, 8192};
        for (int i = 0; i < 3; ++i) {
          const Forma fg = carregar_inst(
              nome_metadados_densa_lr_urtp_E3(MS_SH[i], K_SHARED_GU_E3, N_SHARED_GU_E3),
              MS_SH[i], K_SHARED_GU_E3, N_SHARED_GU_E3, inst_sh_gu[i], ninstr_sh_gu[i]);
          if (i == 0) forma_gu_2048 = fg;
          (void)carregar_inst(
              nome_metadados_densa_lr_urtp_E3(MS_SH[i], K_SHARED_DN_E3, N_SHARED_DN_E3),
              MS_SH[i], K_SHARED_DN_E3, N_SHARED_DN_E3, inst_sh_dn[i], ninstr_sh_dn[i]);
        }
        for (uint32_t s = 0; s < slots_shared_ativos; ++s) {
          A_gu[s].montar(dispositivo, grp_A, 4u * bytes_A_gu_2k, admissao);
          C_gu[s].montar(dispositivo, grp_C, 4u * bytes_C_gu_2k, admissao);
          A_dn[s].montar(dispositivo, grp_A, 4u * bytes_A_dn_2k, admissao);
          C_dn[s].montar(dispositivo, grp_C, 4u * bytes_C_dn_2k, admissao);
          std::memset(A_dn[s].host, 0, A_dn[s].capacidade);
          grafo.sincronizar(*A_dn[s].buffer, XCL_BO_SYNC_BO_TO_DEVICE, A_dn[s].capacidade);
          std::memset(C_dn[s].host, 0, C_dn[s].capacidade);
        }
        void *mem_cx = nullptr;
        verificar_orquestracao_HIP(
            hipHostMalloc(&mem_cx, size_t(slots_shared_ativos) * sizeof(CaixaSinalSharedE3), hipHostMallocCoherent));
        std::memset(mem_cx, 0, size_t(slots_shared_ativos) * sizeof(CaixaSinalSharedE3));
        caixas = static_cast<CaixaSinalSharedE3 *>(mem_cx);

        const size_t num_cam = entradas_shared.size();
        B_gu.resize(num_cam);
        B_dn.resize(num_cam);
        esc_sh_gate_host.assign(num_cam, {});
        esc_sh_up_host.assign(num_cam, {});
        esc_sh_down_gpu.assign(num_cam, nullptr);
        std::vector<float> tmp_esc_down(size_t(N_SHARED_DN_REAL_E3), 0.0f);
        auto copiar_validar_escala_sh = [&](const float *ptr_gpu, size_t n, std::vector<float> &dst_host,
                                            const char *rotulo, size_t camada_idx) {
          dst_host.assign(n, 0.0f);
          verificar_orquestracao_HIP(hipMemcpy(dst_host.data(), ptr_gpu, n * sizeof(float), hipMemcpyDeviceToHost));
          for (size_t idx = 0; idx < n; ++idx) {
            if (!std::isfinite(dst_host[idx])) {
              throw std::runtime_error("non-finite INT8 shared_expert " + std::string(rotulo) +
                                       " scale at layer " + std::to_string(camada_idx) +
                                       ", row " + std::to_string(idx));
            }
          }
        };
        for (size_t c = 0; c < num_cam; ++c) {
          B_gu[c].montar(dispositivo, grp_B, bytes_B_gu, admissao);
          B_dn[c].montar(dispositivo, grp_B, bytes_B_dn, admissao);
          const auto &e = entradas_shared[c];
          if (e.shared_gate_i8 != nullptr) {
            validar_contrato_peso_int8_montagem_E3(
                e.shared_gate_i8, e.bytes_shared_gate_p6b, e.passo_shared_gu_i8, K_SHARED_GU_E3, "shared_gate_i8");
            validar_contrato_peso_int8_montagem_E3(
                e.shared_up_i8, e.bytes_shared_up_p6b, e.passo_shared_gu_i8, K_SHARED_GU_E3, "shared_up_i8");
            validar_contrato_peso_int8_montagem_E3(
                e.shared_down_i8, e.bytes_shared_down_p6b, e.passo_shared_dn_i8, K_SHARED_DN_E3, "shared_down_i8");
            copiar_validar_escala_sh(e.shared_gate_esc, size_t(dimensoes_modelo::MOE_INTERMEDIARIO),
                                     esc_sh_gate_host[c], "gate", c);
            copiar_validar_escala_sh(e.shared_up_esc, size_t(dimensoes_modelo::MOE_INTERMEDIARIO),
                                     esc_sh_up_host[c], "up", c);
            copiar_validar_escala_sh(e.shared_down_esc, size_t(N_SHARED_DN_REAL_E3),
                                     tmp_esc_down, "down", c);
            esc_sh_down_gpu[c] = e.shared_down_esc;
          }
        }

        // Formata `B_gu` e `B_dn` diretamente na GPU em lotes `<= 8` camadas via `RegistroEfemeroCoarseNPU` (`0 B` pin permanente).
        constexpr size_t LOTE_EFEMERO_SHARED_B = 8u;
        for (size_t ini = 0; ini < num_cam; ini += LOTE_EFEMERO_SHARED_B) {
          const size_t fim = std::min(num_cam, ini + LOTE_EFEMERO_SHARED_B);
          std::array<megakernel::host_win::RegistroEfemeroCoarseNPU, LOTE_EFEMERO_SHARED_B> regs_gu{};
          std::array<megakernel::host_win::RegistroEfemeroCoarseNPU, LOTE_EFEMERO_SHARED_B> regs_dn{};
          for (size_t c = ini; c < fim; ++c) {
            regs_gu[c - ini] = B_gu[c].registrar_coarse_efemero_gpu("ProgramaSharedExpertE3::B_gu");
            regs_dn[c - ini] = B_dn[c].registrar_coarse_efemero_gpu("ProgramaSharedExpertE3::B_dn");
          }
          grafo.iniciar_GPU(0);
          for (size_t c = ini; c < fim; ++c) {
            const auto &e = entradas_shared[c];
            uint8_t *dst_gu = static_cast<uint8_t *>(regs_gu[c - ini].ptr_gpu());
            uint8_t *dst_dn = static_cast<uint8_t *>(regs_dn[c - ini].ptr_gpu());
            if (e.shared_gate_i8 != nullptr) {
              hipLaunchKernelGGL(preparar_B_shared_INT8_bruto_E3, dim3(128), dim3(256), 0, grafo.obter_fluxo(0),
                                 e.shared_gate_i8, dst_gu,
                                 uint32_t(dimensoes_modelo::MOE_INTERMEDIARIO), uint32_t(K_SHARED_GU_E3), 0u,
                                 forma_gu_2048.colunas_unidade, e.bytes_shared_gate_p6b, e.passo_shared_gu_i8);
              verificar_orquestracao_HIP(hipGetLastError());
              hipLaunchKernelGGL(preparar_B_shared_INT8_bruto_E3, dim3(128), dim3(256), 0, grafo.obter_fluxo(0),
                                 e.shared_up_i8, dst_gu,
                                 uint32_t(dimensoes_modelo::MOE_INTERMEDIARIO), uint32_t(K_SHARED_GU_E3),
                                 uint32_t(dimensoes_modelo::MOE_INTERMEDIARIO), forma_gu_2048.colunas_unidade,
                                 e.bytes_shared_up_p6b, e.passo_shared_gu_i8);
              verificar_orquestracao_HIP(hipGetLastError());
              hipLaunchKernelGGL(preparar_B_shared_INT8_bruto_E3, dim3(128), dim3(256), 0, grafo.obter_fluxo(0),
                                 e.shared_down_i8, dst_dn,
                                 uint32_t(N_SHARED_DN_REAL_E3), uint32_t(K_SHARED_DN_E3), 0u,
                                 forma_gu_2048.colunas_unidade, e.bytes_shared_down_p6b, e.passo_shared_dn_i8);
              verificar_orquestracao_HIP(hipGetLastError());
            } else {
              hipLaunchKernelGGL(preparar_B_shared_MXFP4_E3, dim3(128), dim3(256), 0, grafo.obter_fluxo(0),
                                 e.gate_w, e.gate_s, dst_gu,
                                 uint32_t(dimensoes_modelo::MOE_INTERMEDIARIO), uint32_t(K_SHARED_GU_E3), 8u, 0u,
                                 forma_gu_2048.colunas_unidade);
              verificar_orquestracao_HIP(hipGetLastError());
              hipLaunchKernelGGL(preparar_B_shared_MXFP4_E3, dim3(128), dim3(256), 0, grafo.obter_fluxo(0),
                                 e.up_w, e.up_s, dst_gu,
                                 uint32_t(dimensoes_modelo::MOE_INTERMEDIARIO), uint32_t(K_SHARED_GU_E3), 8u,
                                 uint32_t(dimensoes_modelo::MOE_INTERMEDIARIO), forma_gu_2048.colunas_unidade);
              verificar_orquestracao_HIP(hipGetLastError());
              hipLaunchKernelGGL(preparar_B_shared_MXFP4_E3, dim3(128), dim3(256), 0, grafo.obter_fluxo(0),
                                 e.down_w, e.down_s, dst_dn,
                                 uint32_t(N_SHARED_DN_REAL_E3), uint32_t(K_SHARED_DN_E3), 4u, 0u,
                                 forma_gu_2048.colunas_unidade);
              verificar_orquestracao_HIP(hipGetLastError());
            }
          }
          grafo.comprovar_fluxo0_montagem();
          for (size_t c = ini; c < fim; ++c) {
            regs_gu[c - ini].desregistrar("ProgramaSharedExpertE3::B_gu");
            regs_dn[c - ini].desregistrar("ProgramaSharedExpertE3::B_dn");
            B_gu[c].sincronizar_para_npu(grafo);
            B_dn[c].sincronizar_para_npu(grafo);
          }
        }
        ativo_shared = true;
      }

      if (lotes_moe_cfg != 0) {
        static constexpr int MS_RT[2] = {256, 512};
        auto carregar_inst_roti = [&](const std::string &nome, int m_esp, int k_esp, int n_esp,
                                      std::array<std::unique_ptr<xrt::bo>, 2> &bos_dst,
                                      uint32_t &ninstr_dst, std::vector<PatchBMoEE3> &patches_dst) {
          auto art = carregar_artefato_E3(dir / nome);
          exigir_forma_moe_E3(art.forma, m_esp, k_esp, n_esp, nome);
          if (art.forma.linhas_C != 64 || art.forma.linhas_A != 16)
            throw ErroIntegracao("MoE E3 artifact " + nome + " outside 64x16 A-tile contract");
          if (art.binario != base_denso.artefato.binario)
            throw ErroIntegracao("MoE E3 artifact " + nome + " must share the universal _lr_urtp xclbin of base_denso");
          if (art.instrucoes.empty() || art.instrucoes.size() % 4u)
            throw std::invalid_argument("invalid instruction size in MoE E3 artifact " + nome);
          patches_dst = localizar_patches_b_moe_E3(art.instrucoes, k_esp, n_esp);
          for (size_t p = 0; p < 2u; ++p) {
            bos_dst[p] = std::make_unique<xrt::bo>(dispositivo, art.instrucoes.size(), XCL_BO_FLAGS_CACHEABLE, grp_inst);
            std::memcpy(bos_dst[p]->map<void *>(), art.instrucoes.data(), art.instrucoes.size());
            grafo.sincronizar(*bos_dst[p], XCL_BO_SYNC_BO_TO_DEVICE, bos_dst[p]->size());
          }
          ninstr_dst = static_cast<uint32_t>(art.instrucoes.size() / 4u);
        };
        const int num_formas_rt = (m_max_roti_ativo >= 512u) ? 2 : 1;
        for (int i = 0; i < num_formas_rt; ++i) {
          carregar_inst_roti(
              nome_metadados_moe_lr_urtp_E3(MS_RT[i], K_SHARED_GU_E3, N_SHARED_GU_E3),
              MS_RT[i], K_SHARED_GU_E3, N_SHARED_GU_E3, inst_roti_gu[i], ninstr_roti_gu[i], patches_roti_gu[i]);
          carregar_inst_roti(
              nome_metadados_moe_lr_urtp_E3(MS_RT[i], K_SHARED_DN_E3, N_SHARED_DN_E3),
              MS_RT[i], K_SHARED_DN_E3, N_SHARED_DN_E3, inst_roti_dn[i], ninstr_roti_dn[i], patches_roti_dn[i]);
        }
        const size_t m_cap = size_t(GRUPOS_MOE_ROTEADO_E3) * size_t(m_max_roti_ativo);
        const size_t cap_a_gu = m_cap * size_t(K_SHARED_GU_E3 / 8) * 9u;
        const size_t cap_c_gu = m_cap * size_t(N_SHARED_GU_E3) * 2u;
        const size_t cap_a_dn = m_cap * size_t(K_SHARED_DN_E3 / 8) * 9u;
        const size_t cap_c_dn = m_cap * size_t(N_SHARED_DN_E3) * 2u;
        bytes_B_roti_gu = size_t(e_cache_roti_ativo) * bytes_B_gu;
        bytes_B_roti_dn = size_t(e_cache_roti_ativo) * bytes_B_dn;
        for (uint32_t s = 0; s < slots_roti_ativos; ++s) {
          A_roti_gu[s].montar(dispositivo, grp_A, cap_a_gu, admissao);
          C_roti_gu[s].montar(dispositivo, grp_C, cap_c_gu, admissao);
          A_roti_dn[s].montar(dispositivo, grp_A, cap_a_dn, admissao);
          C_roti_dn[s].montar(dispositivo, grp_C, cap_c_dn, admissao);
          std::memset(A_roti_gu[s].host, 0, cap_a_gu);
          std::memset(A_roti_dn[s].host, 0, A_roti_dn[s].capacidade);
          grafo.sincronizar(*A_roti_dn[s].buffer, XCL_BO_SYNC_BO_TO_DEVICE, A_roti_dn[s].capacidade);
          std::memset(C_roti_dn[s].host, 0, C_roti_dn[s].capacidade);
        }

        // Seleciona os `e_cache_roti_ativo` especialistas roteados de maior norma L2 do roteador por camada e
        // pré-formata `B_pool_gu[c]` e `B_pool_dn[c]` reusando `C_roti_dn` (`0 B` de `hipMalloc` extra!).
        const uint32_t ex_por_slot_staging =
            (m_max_roti_ativo >= 512u) ? (propriedades_modelo::FLASH_NEXT ? 2u : 4u) : 1u;
        if ((e_cache_roti_ativo % ex_por_slot_staging) != 0u)
          throw std::logic_error("MoE E3 active e_cache_roti must be divisible by ex_por_slot_staging");
        const size_t num_cam = entradas_shared.size();
        const size_t cap_pool_gu = arredondar(bytes_B_roti_gu);
        const size_t cap_pool_dn = arredondar(bytes_B_roti_dn);
        if (cap_c_dn < size_t(ex_por_slot_staging) * (bytes_B_gu + bytes_B_dn))
          throw std::logic_error("MoE E3 C_roti_dn buffer too small for B_pool staging");
        const bool roti_so_qsa = usar_roti_so_qsa_padrao_E3(lotes_moe_cfg, dev_hip);
        const auto camada_usa_roti = [&](size_t c) noexcept -> bool {
          return camada_elegivel_b_pool_roti_E3(c, num_cam, roti_so_qsa);
        };
        B_pool_gu.resize(num_cam);
        B_pool_dn.resize(num_cam);
        mascaras_cache_roti.assign(num_cam, std::array<uint32_t, moe_grande::PALAVRAS_MASCARA_MOE_NPU>{});
        for (size_t c = 0; c < num_cam; ++c) {
          if (!camada_usa_roti(c)) continue;
          B_pool_gu[c] = std::make_unique<xrt::bo>(dispositivo, cap_pool_gu, xrt::bo::flags::host_only, grp_B);
          B_pool_dn[c] = std::make_unique<xrt::bo>(dispositivo, cap_pool_dn, xrt::bo::flags::host_only, grp_B);
        }

        float *normas_gpu = static_cast<float *>(C_roti_dn[0].GPU);
        grafo.iniciar_GPU(0);
        for (size_t c = 0; c < num_cam; ++c) {
          if (!camada_usa_roti(c)) continue;
          hipLaunchKernelGGL(pontuar_norma_roteador_E3, dim3(uint32_t(dimensoes_modelo::EXPERTS)), dim3(256), 0,
                             grafo.obter_fluxo(0), entradas_shared[c].roteador_w,
                             normas_gpu + c * size_t(dimensoes_modelo::EXPERTS));
          verificar_orquestracao_HIP(hipGetLastError());
        }
        grafo.comprovar_fluxo0_montagem();

        const float *normas_host = C_roti_dn[0].buffer->map<const float *>();
        std::vector<std::vector<uint32_t>> ids_cache(num_cam, std::vector<uint32_t>(e_cache_roti_ativo, 0u));
        for (size_t c = 0; c < num_cam; ++c) {
          if (!camada_usa_roti(c)) continue;
          std::array<uint32_t, dimensoes_modelo::EXPERTS> ord{};
          for (uint32_t e = 0u; e < uint32_t(dimensoes_modelo::EXPERTS); ++e) ord[e] = e;
          const float *nc = normas_host + c * size_t(dimensoes_modelo::EXPERTS);
          std::partial_sort(ord.begin(), ord.begin() + e_cache_roti_ativo, ord.end(),
                            [&](uint32_t a, uint32_t b) {
                              return (nc[a] != nc[b]) ? (nc[a] > nc[b]) : (a < b);
                            });
          std::copy(ord.begin(), ord.begin() + e_cache_roti_ativo, ids_cache[c].begin());
          std::sort(ids_cache[c].begin(), ids_cache[c].end());
          for (const uint32_t e_sel : ids_cache[c]) {
            mascaras_cache_roti[c][e_sel >> 5] |= (1u << (e_sel & 31u));
          }
        }
        std::memset(C_roti_dn[0].host, 0, num_cam * size_t(dimensoes_modelo::EXPERTS) * sizeof(float));

        const uint32_t grupos_por_passo = slots_roti_ativos;
        for (size_t c = 0; c < num_cam; ++c) {
          if (!camada_usa_roti(c)) continue;
          const auto &e = entradas_shared[c];
          uint8_t *dst_pool_gu = B_pool_gu[c]->map<uint8_t *>();
          uint8_t *dst_pool_dn = B_pool_dn[c]->map<uint8_t *>();
          for (uint32_t base_k = 0u; base_k < e_cache_roti_ativo;
               base_k += grupos_por_passo * ex_por_slot_staging) {
            const uint32_t n_g = std::min<uint32_t>(
                grupos_por_passo, (e_cache_roti_ativo - base_k) / ex_por_slot_staging);
            grafo.iniciar_GPU(0);
            for (uint32_t g4 = 0u; g4 < n_g; ++g4) {
              const uint32_t k0 = base_k + g4 * ex_por_slot_staging;
              const uint4 ids4 = make_uint4(
                  ids_cache[c][k0],
                  (ex_por_slot_staging > 1u) ? ids_cache[c][k0 + 1u] : 0u,
                  (ex_por_slot_staging > 2u) ? ids_cache[c][k0 + 2u] : 0u,
                  (ex_por_slot_staging > 3u) ? ids_cache[c][k0 + 3u] : 0u);
              hipLaunchKernelGGL(preparar_B_pool_grupo4_MXFP4_E3, dim3(64, ex_por_slot_staging), dim3(256), 0,
                                 grafo.obter_fluxo(0), e.gate_w, e.gate_s, e.up_w, e.up_s, e.down_w, e.down_s,
                                 ids4, ex_por_slot_staging, static_cast<uint8_t *>(C_roti_dn[g4].GPU),
                                 bytes_B_gu, bytes_B_dn);
              verificar_orquestracao_HIP(hipGetLastError());
            }
            grafo.comprovar_fluxo0_montagem();
            for (uint32_t g4 = 0u; g4 < n_g; ++g4) {
              const uint32_t k0 = base_k + g4 * ex_por_slot_staging;
              const uint8_t *src_h = C_roti_dn[g4].buffer->map<const uint8_t *>();
              std::memcpy(dst_pool_gu + static_cast<size_t>(k0) * bytes_B_gu, src_h,
                          size_t(ex_por_slot_staging) * bytes_B_gu);
              std::memcpy(dst_pool_dn + static_cast<size_t>(k0) * bytes_B_dn,
                          src_h + size_t(ex_por_slot_staging) * bytes_B_gu,
                          size_t(ex_por_slot_staging) * bytes_B_dn);
            }
          }
          grafo.sincronizar(*B_pool_gu[c], XCL_BO_SYNC_BO_TO_DEVICE, bytes_B_roti_gu);
          grafo.sincronizar(*B_pool_dn[c], XCL_BO_SYNC_BO_TO_DEVICE, bytes_B_roti_dn);
        }
        for (uint32_t s = 0; s < slots_roti_ativos; ++s) {
          std::memset(C_roti_dn[s].buffer->map<void *>(), 0,
                      size_t(ex_por_slot_staging) * (bytes_B_gu + bytes_B_dn));
        }

        void *mem_cx_r = nullptr;
        verificar_orquestracao_HIP(
            hipHostMalloc(&mem_cx_r, size_t(slots_roti_ativos) * sizeof(CaixaSinalMoERoteadoE3),
                          hipHostMallocCoherent));
        std::memset(mem_cx_r, 0, size_t(slots_roti_ativos) * sizeof(CaixaSinalMoERoteadoE3));
        caixas_roti = static_cast<CaixaSinalMoERoteadoE3 *>(mem_cx_r);
        ativo_roti = true;
      }
      lotes_roti_cfg = lotes_moe_cfg;

      for (size_t r = 0; r < runs.size(); ++r) {
        auto cmd = std::make_unique<xrt::run>(krn);
        cmd->set_arg(0, uint64_t{3});
        runs[r] = std::move(cmd);
      }

      void *mem_acum = nullptr;
      verificar_orquestracao_HIP(hipHostMalloc(&mem_acum, 64u, hipHostMallocCoherent));
      std::memset(mem_acum, 0, 64u);
      contador_ctas_acum = static_cast<uint32_t *>(mem_acum);
      verificar_orquestracao_HIP(hipEventCreateWithFlags(&evento_uso_gpu, hipEventDisableTiming));

      int khz = 0;
      verificar_orquestracao_HIP(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev_hip));
      if (khz <= 0) throw std::runtime_error("invalid GPU wallclock frequency for MoE E3 timeout");
      prazo_ciclos = static_cast<uint64_t>(khz) * 20000ull;
      if (ativo_shared || ativo_roti) {
        ponte_cpu.iniciar();
      }
      ativo = (ativo_shared || ativo_roti);
    }

    /** Fecha pool CPU AVX2, eventos, runs, BOs e caixas coerentes na ordem inversa da aquisição. */
    void fechar() {
      ponte_cpu.fechar();
      for (auto &r : runs) r.reset();
      for (auto &b : C_roti_dn) b.fechar();
      for (auto &b : A_roti_dn) b.fechar();
      for (auto &b : C_roti_gu) b.fechar();
      for (auto &b : A_roti_gu) b.fechar();
      B_pool_dn.clear();
      B_pool_gu.clear();
      mascaras_cache_roti.clear();
      for (auto &par : inst_roti_dn) for (auto &p : par) p.reset();
      for (auto &par : inst_roti_gu) for (auto &p : par) p.reset();
      for (auto &v : patches_roti_dn) v.clear();
      for (auto &v : patches_roti_gu) v.clear();

      for (auto &b : C_dn) b.fechar();
      for (auto &b : A_dn) b.fechar();
      for (auto &b : C_gu) b.fechar();
      for (auto &b : A_gu) b.fechar();
      for (auto &b : B_dn) b.fechar();
      B_dn.clear();
      for (auto &b : B_gu) b.fechar();
      B_gu.clear();
      bancos_moe_gpu.clear();
      for (auto &p : inst_sh_dn) p.reset();
      for (auto &p : inst_sh_gu) p.reset();

      if (evento_uso_gpu) {
        verificar_orquestracao_HIP(hipEventDestroy(evento_uso_gpu));
        evento_uso_gpu = nullptr;
      }
      if (contador_ctas_acum) {
        verificar_orquestracao_HIP(hipHostFree(contador_ctas_acum));
        contador_ctas_acum = nullptr;
      }
      if (caixas_roti) {
        verificar_orquestracao_HIP(hipHostFree(caixas_roti));
        caixas_roti = nullptr;
      }
      if (caixas) {
        verificar_orquestracao_HIP(hipHostFree(caixas));
        caixas = nullptr;
      }
      ativo_roti = false;
      ativo_shared = false;
      ativo = false;
    }
  };

  /** Programa zero-drain lookahead das projeções densas de entrada (`GDN` + `QSA`) sobre `denso.base` (`lr` / `_lr_urtp`). */
  struct ProgramaLookaheadDensoE3 {
    bool ativo = false;
    ModoLookaheadDensoE3 modo = ModoLookaheadDensoE3::DESLIGADO;
    std::optional<ArtefatoE3> artefato_gdn3;
    std::optional<ArtefatoE3> artefato_qsa3;
    std::unique_ptr<xrt::bo> instrucoes_gdn3;
    std::unique_ptr<xrt::bo> instrucoes_qsa3;
    uint32_t ninstr_base = 0, ninstr_gdn3 = 0, ninstr_qsa3 = 0;
    std::array<BufferCompartilhado, SLOTS_ANEL_LOOKAHEAD_DENSO_E3> A;
    std::array<std::array<BufferCompartilhado, SLOTS_ANEL_LOOKAHEAD_DENSO_E3>, FATIAS_MAX_LOOKAHEAD_DENSO_E3> C;
    CaixaSinalLookaheadDensoE3 *caixas = nullptr;
    uint32_t slots_ativos = TETO_SLOTS_ANEL_DENSO_E3;
    std::vector<std::array<BufferPesoSomenteNPUE3, FATIAS_MAX_LOOKAHEAD_DENSO_E3>> B;
    std::vector<uint32_t> fatias_disponiveis;
    std::vector<uint8_t> eh_qsa_camada;
    std::vector<uint8_t> monolitico_int8_camada;
    std::array<std::unique_ptr<xrt::run>, 4> runs;
    size_t quantidade_argumentos = 0;
    size_t bytes_A = 0, bytes_B = 0, bytes_C = 0;
    size_t bytes_B_gdn3 = 0, bytes_B_qsa3 = 0, bytes_C_gdn3 = 0, bytes_C_qsa3 = 0;
    uint64_t prazo_ciclos = 0;
    hipEvent_t evento_uso_gpu = nullptr;

    /** Monta o anel coerente (`slots_look_cfg` slots `A`/`C`) e formata os BOs `host_only` de `B` de todas as camadas,
     * compartilhando `denso_pronto->B[s]` na fatia `0` das camadas GDN idênticas (`0 B` de duplicação de pesos `B`). */
    void montar(xrt::device &dispositivo, const std::filesystem::path &dir, ProgramaCarregado &base_denso,
                SessaoE3 &grafo, int dev_hip, ModoLookaheadDensoE3 modo_cfg,
                const std::vector<EntradaCamadaLookaheadDensoMontagemE3> &entradas,
                uint32_t slots_look_cfg = TETO_SLOTS_ANEL_DENSO_E3,
                const ProgramaDensoE3 *denso_pronto = nullptr,
                const std::vector<EntradaCamadaBMontagemE3> *camadas_denso = nullptr) {
      const auto *admissao = grafo.obter_admissao_normal();
      grafo.exigir_escopo();
      if constexpr (!MODELO_SUPORTA_LOOKAHEAD_DENSO_E3) {
        (void)dir;
        return;
      }
      if (modo_cfg == ModoLookaheadDensoE3::DESLIGADO || entradas.empty()) return;
      if (entradas.size() != size_t(dimensoes_modelo::CAMADAS))
        throw std::invalid_argument("lookahead dense E3 assembly requires all model layers");
      if (!slots_look_cfg || slots_look_cfg > SLOTS_ANEL_LOOKAHEAD_DENSO_E3)
        throw std::invalid_argument("lookahead dense E3 active ring slots outside bounds");
      slots_ativos = slots_look_cfg;
      for (size_t c = 0; c < entradas.size(); ++c) {
        const auto &e = entradas[c];
        const bool qsa_esp = (((c + 1u) % dimensoes_modelo::INTERVALO_ATENCAO) == 0u);
        bool ponteiros_ok = false;
        if constexpr (propriedades_modelo::ENTRADAS_MXFP4_SELETIVO) {
          const bool seletivo_mx = (e.peso_int8 != nullptr && e.peso_mxfp4 != nullptr && e.escala_e8m0 != nullptr);
          const bool monolitico_i8 = (e.peso_int8 != nullptr && e.peso_mxfp4 == nullptr && e.escala_e8m0 == nullptr);
          ponteiros_ok = seletivo_mx || monolitico_i8;
        } else {
          const bool monolitico_i8 =
              (e.peso_int8 != nullptr && !e.peso_mxfp4 && !e.escala_e8m0 && !e.peso_ab_int8);
          const bool mxfp4_com_ab =
              (!e.peso_int8 && e.peso_mxfp4 != nullptr && e.escala_e8m0 != nullptr &&
               (e.eh_qsa ? (e.peso_ab_int8 == nullptr) : (e.peso_ab_int8 != nullptr)));
          ponteiros_ok = monolitico_i8 || ((c > 0u || e.eh_qsa) && mxfp4_com_ab);
        }
        if (e.camada != uint32_t(c) || e.eh_qsa != qsa_esp || !ponteiros_ok)
          throw std::invalid_argument("lookahead dense E3 assembly received incomplete or unsorted layer pointers");
      }

      const auto &f = base_denso.artefato.forma;
      for (size_t c = 0; c < entradas.size(); ++c) {
        const auto &e = entradas[c];
        if (e.peso_int8 != nullptr) {
          validar_contrato_peso_int8_montagem_E3(
              e.peso_int8, e.bytes_int8_p6b, e.passo_linha_int8, f.reducao, "ProgramaLookaheadDensoE3");
        }
        if (e.peso_ab_int8 != nullptr) {
          validar_contrato_peso_int8_montagem_E3(
              e.peso_ab_int8, 0ull, 0u, f.reducao, "ProgramaLookaheadDensoE3::ab");
        }
      }
      bytes_A = static_cast<size_t>(f.linhas) * f.reducao / 8u * 9u;
      bytes_B = static_cast<size_t>(f.colunas) * f.reducao / 8u * 9u;
      bytes_C = static_cast<size_t>(f.linhas) * f.colunas * 2u;

      auto &krn = *base_denso.kernel;
      quantidade_argumentos = base_denso.quantidade_argumentos;
      const int grp_instr = krn.group_id(1);
      const int grp_A = krn.group_id(3);
      const int grp_B = krn.group_id(4);
      const int grp_C = krn.group_id(5);

      ninstr_base = static_cast<uint32_t>(base_denso.artefato.instrucoes.size() / 4u);
      size_t bytes_C_fat2 = bytes_C;
      if constexpr (propriedades_modelo::ENTRADAS_MXFP4) {
        artefato_gdn3 = carregar_artefato_E3(dir / nome_metadados_lookahead_gdn3_urtp_E3());
        artefato_qsa3 = carregar_artefato_E3(dir / nome_metadados_lookahead_qsa3_urtp_E3());
        exigir_forma_lookahead_extra_E3(artefato_gdn3->forma, N_FATIA3_GDN_MX_E3,
                                        nome_metadados_lookahead_gdn3_urtp_E3());
        exigir_forma_lookahead_extra_E3(artefato_qsa3->forma, N_FATIA3_QSA_MX_E3,
                                        nome_metadados_lookahead_qsa3_urtp_E3());
        if (artefato_gdn3->binario != base_denso.artefato.binario ||
            artefato_qsa3->binario != base_denso.artefato.binario)
          throw ErroIntegracao("lookahead extra E3 artifacts must share the universal _lr_urtp xclbin of base_denso");
        if (artefato_gdn3->instrucoes.empty() || artefato_gdn3->instrucoes.size() % 4u ||
            artefato_qsa3->instrucoes.empty() || artefato_qsa3->instrucoes.size() % 4u)
          throw std::invalid_argument("invalid instruction buffer size in lookahead extra E3 artifacts");
        instrucoes_gdn3 = std::make_unique<xrt::bo>(
            dispositivo, artefato_gdn3->instrucoes.size(), XCL_BO_FLAGS_CACHEABLE, grp_instr);
        std::memcpy(instrucoes_gdn3->map<void *>(), artefato_gdn3->instrucoes.data(), artefato_gdn3->instrucoes.size());
        grafo.sincronizar(*instrucoes_gdn3, XCL_BO_SYNC_BO_TO_DEVICE, instrucoes_gdn3->size());
        instrucoes_qsa3 = std::make_unique<xrt::bo>(
            dispositivo, artefato_qsa3->instrucoes.size(), XCL_BO_FLAGS_CACHEABLE, grp_instr);
        std::memcpy(instrucoes_qsa3->map<void *>(), artefato_qsa3->instrucoes.data(), artefato_qsa3->instrucoes.size());
        grafo.sincronizar(*instrucoes_qsa3, XCL_BO_SYNC_BO_TO_DEVICE, instrucoes_qsa3->size());
        ninstr_gdn3 = static_cast<uint32_t>(artefato_gdn3->instrucoes.size() / 4u);
        ninstr_qsa3 = static_cast<uint32_t>(artefato_qsa3->instrucoes.size() / 4u);
        bytes_B_gdn3 = static_cast<size_t>(artefato_gdn3->forma.colunas) * artefato_gdn3->forma.reducao / 8u * 9u;
        bytes_B_qsa3 = static_cast<size_t>(artefato_qsa3->forma.colunas) * artefato_qsa3->forma.reducao / 8u * 9u;
        bytes_C_gdn3 = static_cast<size_t>(artefato_gdn3->forma.linhas) * artefato_gdn3->forma.colunas * 2u;
        bytes_C_qsa3 = static_cast<size_t>(artefato_qsa3->forma.linhas) * artefato_qsa3->forma.colunas * 2u;
        bytes_C_fat2 = std::max(bytes_C_gdn3, bytes_C_qsa3);
      } else if constexpr (TEM_FATIA3_QSA_SELETIVO_E3) {
        artefato_qsa3 = carregar_artefato_E3(dir / nome_metadados_lookahead_qsa3_urtp_E3());
        exigir_forma_lookahead_extra_E3(artefato_qsa3->forma, N_FATIA3_QSA_MX_E3,
                                        nome_metadados_lookahead_qsa3_urtp_E3());
        if (artefato_qsa3->binario != base_denso.artefato.binario)
          throw ErroIntegracao("selective QSA 3rd-slice E3 artifact must share the universal _lr_urtp xclbin of base_denso");
        if (artefato_qsa3->instrucoes.empty() || artefato_qsa3->instrucoes.size() % 4u)
          throw std::invalid_argument("invalid instruction buffer size in selective QSA 3rd-slice E3 artifact");
        instrucoes_qsa3 = std::make_unique<xrt::bo>(
            dispositivo, artefato_qsa3->instrucoes.size(), XCL_BO_FLAGS_CACHEABLE, grp_instr);
        std::memcpy(instrucoes_qsa3->map<void *>(), artefato_qsa3->instrucoes.data(), artefato_qsa3->instrucoes.size());
        grafo.sincronizar(*instrucoes_qsa3, XCL_BO_SYNC_BO_TO_DEVICE, instrucoes_qsa3->size());
        ninstr_qsa3 = static_cast<uint32_t>(artefato_qsa3->instrucoes.size() / 4u);
        bytes_B_qsa3 = static_cast<size_t>(artefato_qsa3->forma.colunas) * artefato_qsa3->forma.reducao / 8u * 9u;
        bytes_C_qsa3 = static_cast<size_t>(artefato_qsa3->forma.linhas) * artefato_qsa3->forma.colunas * 2u;
      }

      for (uint32_t s = 0; s < slots_ativos; ++s) {
        A[s].montar(dispositivo, grp_A, bytes_A, admissao);
        for (uint32_t fat = 0; fat < FATIAS_MAX_LOOKAHEAD_DENSO_E3; ++fat) {
          C[fat][s].montar(
              dispositivo, grp_C, (fat == 3u) ? bytes_C_qsa3 : ((fat == 2u) ? bytes_C_fat2 : bytes_C), admissao);
        }
      }

      void *mem_caixas = nullptr;
      verificar_orquestracao_HIP(
          hipHostMalloc(&mem_caixas, size_t(slots_ativos) * sizeof(CaixaSinalLookaheadDensoE3),
                        hipHostMallocCoherent));
      std::memset(mem_caixas, 0, size_t(slots_ativos) * sizeof(CaixaSinalLookaheadDensoE3));
      caixas = static_cast<CaixaSinalLookaheadDensoE3 *>(mem_caixas);

      for (size_t r = 0; r < runs.size(); ++r) {
        auto cmd = std::make_unique<xrt::run>(krn);
        cmd->set_arg(0, uint64_t{3});
        cmd->set_arg(1, *base_denso.instrucoes);
        cmd->set_arg(2, ninstr_base);
        runs[r] = std::move(cmd);
      }

      const size_t num_cam = entradas.size();
      B.resize(num_cam);
      fatias_disponiveis.resize(num_cam, 0u);
      eh_qsa_camada.resize(num_cam, 0u);
      monolitico_int8_camada.resize(num_cam, 0u);
      for (size_t c = 0; c < num_cam; ++c) {
        eh_qsa_camada[c] = entradas[c].eh_qsa ? 1u : 0u;
        monolitico_int8_camada[c] = (entradas[c].peso_mxfp4 == nullptr) ? 1u : 0u;
        const uint32_t n_fat = entradas[c].eh_qsa
            ? (TEM_FATIA4_QSA_SELETIVO_E3
                   ? 4u
                   : ((!propriedades_modelo::ENTRADAS_MXFP4_SELETIVO || TEM_FATIA3_QSA_SELETIVO_E3) ? 3u : 2u))
            : 3u;
        fatias_disponiveis[c] = n_fat;
        for (uint32_t fat = 0; fat < n_fat; ++fat) {
          size_t bytes_fat = bytes_B;
          if constexpr (propriedades_modelo::ENTRADAS_MXFP4) {
            if (fat == 2u) bytes_fat = entradas[c].eh_qsa ? bytes_B_qsa3 : bytes_B_gdn3;
          } else if constexpr (TEM_FATIA3_QSA_SELETIVO_E3) {
            if ((fat == 2u || fat == 3u) && entradas[c].eh_qsa) bytes_fat = bytes_B_qsa3;
          }
          bool compartilhou = false;
          if constexpr (propriedades_modelo::ENTRADAS_MXFP4_SELETIVO && DESL_CANAL_NPU_E3 == 0) {
            if (fat == 0u && !entradas[c].eh_qsa && denso_pronto != nullptr && camadas_denso != nullptr) {
              const size_t n_denso = std::min(camadas_denso->size(), denso_pronto->B.size());
              for (size_t s = 0; s < n_denso; ++s) {
                const auto &ent_d = (*camadas_denso)[s];
                if (ent_d.camada == entradas[c].camada &&
                    ent_d.peso_int8 == entradas[c].peso_int8 &&
                    ent_d.peso_b_preformatado == entradas[c].peso_b_preformatado &&
                    ent_d.bytes_int8_p6b == entradas[c].bytes_int8_p6b &&
                    ent_d.passo_linha_int8 == entradas[c].passo_linha_int8) {
                  B[c][0].compartilhar_de(denso_pronto->B[s]);
                  compartilhou = true;
                  break;
                }
              }
            }
          }
          if (!compartilhou) {
            B[c][fat].montar(dispositivo, grp_B, bytes_fat, admissao);
          }
        }
      }

      // Formata todos os BOs B diretamente em `BufferPesoSomenteNPUE3` via lotes `RegistroEfemeroCoarseNPU` (`<= 8` camadas,
      // `0 B` de `hipMalloc`, `0 B` de pin GPU permanente e suporte direto a `Int8-6b-Patch` sem `U8_E3_B`).
      constexpr size_t LOTE_EFEMERO_LOOKAHEAD_B = 8u;
      for (size_t ini = 0; ini < num_cam; ini += LOTE_EFEMERO_LOOKAHEAD_B) {
        const size_t fim = std::min(num_cam, ini + LOTE_EFEMERO_LOOKAHEAD_B);
        std::array<std::array<megakernel::host_win::RegistroEfemeroCoarseNPU, FATIAS_MAX_LOOKAHEAD_DENSO_E3>,
                   LOTE_EFEMERO_LOOKAHEAD_B> regs_b{};
        for (size_t c = ini; c < fim; ++c) {
          const auto &e = entradas[c];
          const size_t idx_local = c - ini;
          const uint32_t n_fat = fatias_disponiveis[c];
          for (uint32_t fat = 0; fat < n_fat; ++fat) {
            if (B[c][fat].compartilhado) continue;
            if (fat == 0u && e.peso_b_preformatado != nullptr) continue;
            regs_b[idx_local][fat] = B[c][fat].registrar_coarse_efemero_gpu("ProgramaLookaheadDensoE3::B");
          }
        }
        grafo.iniciar_GPU(0);
        for (size_t c = ini; c < fim; ++c) {
          const auto &e = entradas[c];
          const size_t idx_local = c - ini;
          if constexpr (propriedades_modelo::ENTRADAS_MXFP4_SELETIVO) {
            if (e.peso_mxfp4 == nullptr) {
              if (!e.eh_qsa) {
                if (!e.peso_b_preformatado && !B[c][0].compartilhado) {
                  hipLaunchKernelGGL(preparar_B_denso_W8_E3, dim3(256), dim3(256), 0, grafo.obter_fluxo(0),
                                     e.peso_int8, static_cast<uint8_t *>(regs_b[idx_local][0].ptr_gpu()), 0u, f,
                                     0u, e.bytes_int8_p6b, e.passo_linha_int8);
                  verificar_orquestracao_HIP(hipGetLastError());
                }
                hipLaunchKernelGGL(preparar_B_denso_W8_E3, dim3(256), dim3(256), 0, grafo.obter_fluxo(0),
                                   e.peso_int8, static_cast<uint8_t *>(regs_b[idx_local][1].ptr_gpu()),
                                   uint32_t(N_FAIXA_NPU_E3), f, 0u, e.bytes_int8_p6b, e.passo_linha_int8);
                verificar_orquestracao_HIP(hipGetLastError());
                hipLaunchKernelGGL(preparar_B_denso_W8_E3, dim3(256), dim3(256), 0, grafo.obter_fluxo(0),
                                   e.peso_int8, static_cast<uint8_t *>(regs_b[idx_local][2].ptr_gpu()),
                                   uint32_t(2 * N_FAIXA_NPU_E3), f, 0u, e.bytes_int8_p6b, e.passo_linha_int8);
                verificar_orquestracao_HIP(hipGetLastError());
              } else {
                hipLaunchKernelGGL(preparar_B_qsa_q_porta_int8_monolitico_E3, dim3(256), dim3(256), 0,
                                   grafo.obter_fluxo(0), e.peso_int8,
                                   static_cast<uint8_t *>(regs_b[idx_local][0].ptr_gpu()),
                                   false, f, e.bytes_int8_p6b, e.passo_linha_int8);
                verificar_orquestracao_HIP(hipGetLastError());
                hipLaunchKernelGGL(preparar_B_qsa_q_porta_int8_monolitico_E3, dim3(256), dim3(256), 0,
                                   grafo.obter_fluxo(0), e.peso_int8,
                                   static_cast<uint8_t *>(regs_b[idx_local][1].ptr_gpu()),
                                   true, f, e.bytes_int8_p6b, e.passo_linha_int8);
                verificar_orquestracao_HIP(hipGetLastError());
                if constexpr (TEM_FATIA3_QSA_SELETIVO_E3) {
                  uint8_t *dst_qsa3 = static_cast<uint8_t *>(regs_b[idx_local][2].ptr_gpu());
                  hipLaunchKernelGGL(preparar_B_denso_W8_E3, dim3(128), dim3(256), 0, grafo.obter_fluxo(0),
                                     e.peso_int8, dst_qsa3,
                                     uint32_t(dimensoes_modelo::ATENCAO_LINHAS_Q_PORTA), artefato_qsa3->forma,
                                     0u, e.bytes_int8_p6b, e.passo_linha_int8);
                  verificar_orquestracao_HIP(hipGetLastError());
                  if constexpr (TEM_FATIA4_QSA_SELETIVO_E3) {
                    uint8_t *dst_qsa4 = static_cast<uint8_t *>(regs_b[idx_local][3].ptr_gpu());
                    hipLaunchKernelGGL(
                        preparar_B_denso_W8_E3, dim3(128), dim3(256), 0, grafo.obter_fluxo(0),
                        e.peso_int8, dst_qsa4,
                        uint32_t(dimensoes_modelo::ATENCAO_DESLOCAMENTO_INDEXADOR),
                        artefato_qsa3->forma, uint32_t(dimensoes_modelo::INDEXADOR_LINHAS),
                        e.bytes_int8_p6b, e.passo_linha_int8);
                    verificar_orquestracao_HIP(hipGetLastError());
                  }
                }
              }
            } else {
              if (!e.peso_b_preformatado && !B[c][0].compartilhado) {
                hipLaunchKernelGGL(preparar_B_denso_W8_E3, dim3(256), dim3(256), 0, grafo.obter_fluxo(0),
                                   e.peso_int8, static_cast<uint8_t *>(regs_b[idx_local][0].ptr_gpu()), 0u, f,
                                   0u, e.bytes_int8_p6b, e.passo_linha_int8);
                verificar_orquestracao_HIP(hipGetLastError());
              }
              hipLaunchKernelGGL(preparar_B_denso_MXFP4_E3, dim3(256), dim3(256), 0, grafo.obter_fluxo(0),
                                 e.peso_mxfp4, e.escala_e8m0,
                                 static_cast<uint8_t *>(regs_b[idx_local][1].ptr_gpu()), 0u, f);
              verificar_orquestracao_HIP(hipGetLastError());
              if (!e.eh_qsa) {
                hipLaunchKernelGGL(preparar_B_denso_MXFP4_E3, dim3(256), dim3(256), 0, grafo.obter_fluxo(0),
                                   e.peso_mxfp4, e.escala_e8m0,
                                   static_cast<uint8_t *>(regs_b[idx_local][2].ptr_gpu()),
                                   uint32_t(N_FAIXA_NPU_E3), f);
                verificar_orquestracao_HIP(hipGetLastError());
              } else if constexpr (TEM_FATIA3_QSA_SELETIVO_E3) {
                Forma f_qsa_meia = artefato_qsa3->forma;
                f_qsa_meia.colunas = int(dimensoes_modelo::ATENCAO_DIM_KV);
                const size_t off_v_b =
                    size_t(dimensoes_modelo::ATENCAO_DIM_KV) * size_t(f_qsa_meia.reducao / 8) * 9u;
                uint8_t *dst_qsa3 = static_cast<uint8_t *>(regs_b[idx_local][2].ptr_gpu());
                hipLaunchKernelGGL(preparar_B_denso_W8_E3, dim3(64), dim3(256), 0, grafo.obter_fluxo(0),
                                   e.peso_int8, dst_qsa3, uint32_t(dimensoes_modelo::ATENCAO_DIM), f_qsa_meia,
                                   0u, e.bytes_int8_p6b, e.passo_linha_int8);
                verificar_orquestracao_HIP(hipGetLastError());
                hipLaunchKernelGGL(preparar_B_denso_MXFP4_E3, dim3(64), dim3(256), 0, grafo.obter_fluxo(0),
                                   e.peso_mxfp4, e.escala_e8m0, dst_qsa3 + off_v_b,
                                   uint32_t(dimensoes_modelo::ATENCAO_DIM), f_qsa_meia);
                verificar_orquestracao_HIP(hipGetLastError());
                if constexpr (TEM_FATIA4_QSA_SELETIVO_E3) {
                  uint8_t *dst_qsa4 = static_cast<uint8_t *>(regs_b[idx_local][3].ptr_gpu());
                  hipLaunchKernelGGL(
                      preparar_B_denso_W8_E3, dim3(128), dim3(256), 0, grafo.obter_fluxo(0),
                      e.peso_int8, dst_qsa4,
                      uint32_t(dimensoes_modelo::ATENCAO_DIM + dimensoes_modelo::ATENCAO_DIM_KV),
                      artefato_qsa3->forma, uint32_t(dimensoes_modelo::INDEXADOR_LINHAS),
                      e.bytes_int8_p6b, e.passo_linha_int8);
                  verificar_orquestracao_HIP(hipGetLastError());
                }
              }
            }
          } else {
            const uint32_t desl0 = e.eh_qsa
                ? 0u
                : uint32_t(int(dimensoes_modelo::GDN_LINHA_PORTAS) - N_FAIXA_NPU_E3);
            const uint32_t desl1 = e.eh_qsa
                ? uint32_t(N_FAIXA_NPU_E3)
                : uint32_t(int(dimensoes_modelo::GDN_LINHA_PORTAS) - 2 * N_FAIXA_NPU_E3);
            const uint32_t desl2 = e.eh_qsa ? uint32_t(2 * N_FAIXA_NPU_E3) : 0u;
            const Forma &f2 = e.eh_qsa ? artefato_qsa3->forma : artefato_gdn3->forma;
            if (e.eh_qsa) {
              const uint32_t col_qsa2 = uint32_t(int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) - 2 * N_FAIXA_NPU_E3);
              if (e.peso_mxfp4) {
                hipLaunchKernelGGL(preparar_B_denso_MXFP4_E3, dim3(256), dim3(256), 0, grafo.obter_fluxo(0),
                                   e.peso_mxfp4, e.escala_e8m0,
                                   static_cast<uint8_t *>(regs_b[idx_local][0].ptr_gpu()), desl0, f);
                verificar_orquestracao_HIP(hipGetLastError());
                hipLaunchKernelGGL(preparar_B_denso_MXFP4_E3, dim3(256), dim3(256), 0, grafo.obter_fluxo(0),
                                   e.peso_mxfp4, e.escala_e8m0,
                                   static_cast<uint8_t *>(regs_b[idx_local][1].ptr_gpu()), desl1, f);
                verificar_orquestracao_HIP(hipGetLastError());
                hipLaunchKernelGGL(preparar_B_denso_MXFP4_E3, dim3(256), dim3(256), 0, grafo.obter_fluxo(0),
                                   e.peso_mxfp4, e.escala_e8m0,
                                   static_cast<uint8_t *>(regs_b[idx_local][2].ptr_gpu()), desl2, f2,
                                   col_qsa2);
                verificar_orquestracao_HIP(hipGetLastError());
              } else {
                hipLaunchKernelGGL(preparar_B_denso_W8_E3, dim3(256), dim3(256), 0, grafo.obter_fluxo(0),
                                   e.peso_int8, static_cast<uint8_t *>(regs_b[idx_local][0].ptr_gpu()), desl0, f,
                                   0u, e.bytes_int8_p6b, e.passo_linha_int8);
                verificar_orquestracao_HIP(hipGetLastError());
                hipLaunchKernelGGL(preparar_B_denso_W8_E3, dim3(256), dim3(256), 0, grafo.obter_fluxo(0),
                                   e.peso_int8, static_cast<uint8_t *>(regs_b[idx_local][1].ptr_gpu()), desl1, f,
                                   0u, e.bytes_int8_p6b, e.passo_linha_int8);
                verificar_orquestracao_HIP(hipGetLastError());
                hipLaunchKernelGGL(preparar_B_denso_W8_E3, dim3(256), dim3(256), 0, grafo.obter_fluxo(0),
                                   e.peso_int8, static_cast<uint8_t *>(regs_b[idx_local][2].ptr_gpu()), desl2, f2,
                                   col_qsa2, e.bytes_int8_p6b, e.passo_linha_int8);
                verificar_orquestracao_HIP(hipGetLastError());
              }
            } else {
              Forma f_qk = f2;
              f_qk.colunas = int(propriedades_modelo::GDN_LINHAS_QK_INT8);
              Forma f_ab = f2;
              f_ab.colunas = f2.colunas - f_qk.colunas;
              uint8_t *dst_gdn3 = static_cast<uint8_t *>(regs_b[idx_local][2].ptr_gpu());
              uint8_t *dst_ab = dst_gdn3 + size_t(f_qk.colunas) * size_t(f2.reducao / 8) * 9u;
              const uint32_t col_ab = uint32_t(2 * dimensoes_modelo::GDN_CABECAS_V);
              if (e.peso_mxfp4) {
                hipLaunchKernelGGL(preparar_B_denso_MXFP4_E3, dim3(256), dim3(256), 0, grafo.obter_fluxo(0),
                                   e.peso_mxfp4, e.escala_e8m0,
                                   static_cast<uint8_t *>(regs_b[idx_local][0].ptr_gpu()), desl0, f);
                verificar_orquestracao_HIP(hipGetLastError());
                hipLaunchKernelGGL(preparar_B_denso_MXFP4_E3, dim3(256), dim3(256), 0, grafo.obter_fluxo(0),
                                   e.peso_mxfp4, e.escala_e8m0,
                                   static_cast<uint8_t *>(regs_b[idx_local][1].ptr_gpu()), desl1, f);
                verificar_orquestracao_HIP(hipGetLastError());
                hipLaunchKernelGGL(preparar_B_denso_MXFP4_E3, dim3(256), dim3(256), 0, grafo.obter_fluxo(0),
                                   e.peso_mxfp4, e.escala_e8m0, dst_gdn3, 0u, f_qk);
                verificar_orquestracao_HIP(hipGetLastError());
                hipLaunchKernelGGL(preparar_B_denso_W8_E3, dim3(128), dim3(256), 0, grafo.obter_fluxo(0),
                                   e.peso_ab_int8, dst_ab, 0u, f_ab, col_ab);
                verificar_orquestracao_HIP(hipGetLastError());
              } else {
                if (!e.peso_b_preformatado) {
                  hipLaunchKernelGGL(preparar_B_denso_W8_E3, dim3(256), dim3(256), 0, grafo.obter_fluxo(0),
                                     e.peso_int8, static_cast<uint8_t *>(regs_b[idx_local][0].ptr_gpu()), desl0, f,
                                     0u, e.bytes_int8_p6b, e.passo_linha_int8);
                  verificar_orquestracao_HIP(hipGetLastError());
                }
                hipLaunchKernelGGL(preparar_B_denso_W8_E3, dim3(256), dim3(256), 0, grafo.obter_fluxo(0),
                                   e.peso_int8, static_cast<uint8_t *>(regs_b[idx_local][1].ptr_gpu()), desl1, f,
                                   0u, e.bytes_int8_p6b, e.passo_linha_int8);
                verificar_orquestracao_HIP(hipGetLastError());
                hipLaunchKernelGGL(preparar_B_denso_W8_E3, dim3(256), dim3(256), 0, grafo.obter_fluxo(0),
                                   e.peso_int8, dst_gdn3, 0u, f_qk, 0u, e.bytes_int8_p6b, e.passo_linha_int8);
                verificar_orquestracao_HIP(hipGetLastError());
                hipLaunchKernelGGL(preparar_B_denso_W8_E3, dim3(128), dim3(256), 0, grafo.obter_fluxo(0),
                                   e.peso_int8, dst_ab, uint32_t(dimensoes_modelo::GDN_LINHA_PORTAS), f_ab, col_ab,
                                   e.bytes_int8_p6b, e.passo_linha_int8);
                verificar_orquestracao_HIP(hipGetLastError());
              }
            }
          }
        }
        grafo.comprovar_fluxo0_montagem();
        for (size_t c = ini; c < fim; ++c) {
          const auto &e = entradas[c];
          const size_t idx_local = c - ini;
          const uint32_t n_fat = fatias_disponiveis[c];
          for (uint32_t fat = 0; fat < n_fat; ++fat) {
            if (B[c][fat].compartilhado) continue;
            if (fat == 0u && e.peso_b_preformatado != nullptr) {
              verificar_orquestracao_HIP(
                  hipMemcpy(B[c][0].host, e.peso_b_preformatado, bytes_B, hipMemcpyDeviceToHost));
            } else {
              regs_b[idx_local][fat].desregistrar("ProgramaLookaheadDensoE3::B");
            }
            B[c][fat].sincronizar_para_npu(grafo);
          }
        }
      }

      int khz = 0;
      verificar_orquestracao_HIP(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev_hip));
      if (khz <= 0) throw std::runtime_error("invalid GPU wallclock frequency for lookahead dense E3 timeout");
      prazo_ciclos = static_cast<uint64_t>(khz) * 20000ull;
      verificar_orquestracao_HIP(hipEventCreateWithFlags(&evento_uso_gpu, hipEventDisableTiming));
      modo = modo_cfg;
      ativo = true;
    }

    /** Fecha runs, BOs, evento GPU e caixas coerentes na ordem inversa da aquisição. */
    void fechar() {
      for (auto &r : runs) r.reset();
      for (uint32_t fat = 0; fat < FATIAS_MAX_LOOKAHEAD_DENSO_E3; ++fat) {
        for (auto &c_buf : C[fat]) c_buf.fechar();
      }
      for (auto &a_buf : A) a_buf.fechar();
      for (auto &cam_b : B) {
        for (auto &fat_b : cam_b) fat_b.fechar();
      }
      B.clear();
      fatias_disponiveis.clear();
      eh_qsa_camada.clear();
      monolitico_int8_camada.clear();
      instrucoes_qsa3.reset();
      instrucoes_gdn3.reset();
      artefato_qsa3.reset();
      artefato_gdn3.reset();
      if (evento_uso_gpu) {
        verificar_orquestracao_HIP(hipEventDestroy(evento_uso_gpu));
        evento_uso_gpu = nullptr;
      }
      if (caixas) {
        verificar_orquestracao_HIP(hipHostFree(caixas));
        caixas = nullptr;
      }
      modo = ModoLookaheadDensoE3::DESLIGADO;
      ativo = false;
    }
  };

  /** Programa zero-drain das projeções densas de saída (`30` `gdn.out_proj` + `10` `qsa.o_proj`) sobre `denso.base` (`_lr_urtp`, `2 × K=2048`). */
  struct ProgramaSaidaDensaE3 {
    bool ativo = false;
    ModoSaidaDensaE3 modo = ModoSaidaDensaE3::DESLIGADO;
    std::optional<ArtefatoE3> artefato_metade;
    std::optional<ArtefatoE3> artefato_total;
    std::unique_ptr<xrt::bo> instrucoes_metade;
    std::unique_ptr<xrt::bo> instrucoes_total;
    uint32_t ninstr_metade = 0;
    uint32_t ninstr_total = 0;
    std::array<std::array<BufferCompartilhado, SLOTS_ANEL_SAIDA_DENSA_E3>, METADES_K_SAIDA_DENSA_E3> A;
    std::array<std::array<BufferCompartilhado, SLOTS_ANEL_SAIDA_DENSA_E3>, METADES_K_SAIDA_DENSA_E3> C;
    CaixaSinalLookaheadDensoE3 *caixas = nullptr;
    uint32_t slots_ativos = TETO_SLOTS_ANEL_DENSO_E3;
    std::vector<std::array<BufferPesoSomenteNPUE3, METADES_K_SAIDA_DENSA_E3>> B;
    std::array<std::unique_ptr<xrt::run>, 4> runs;
    size_t quantidade_argumentos = 0;
    size_t bytes_A = 0, bytes_B = 0, bytes_C_metade = 0, bytes_C_total = 0;
    uint64_t prazo_ciclos = 0;
    hipEvent_t evento_uso_gpu = nullptr;

    /** Monta instruções `N=1024`/`N=2048` (`_lr_urtp`), anel `2 × slots_saida_cfg` slots e `40 × 2` bancos `B` (`host_only`, `0 B` VRAM). */
    void montar(xrt::device &dispositivo, ProgramaCarregado &base_denso, SessaoE3 &grafo, int dev_hip,
                const std::filesystem::path &dir, ModoSaidaDensaE3 modo_cfg,
                const std::vector<EntradaCamadaSaidaDensaMontagemE3> &entradas,
                uint32_t slots_saida_cfg = TETO_SLOTS_ANEL_DENSO_E3) {
      const auto *admissao = grafo.obter_admissao_normal();
      grafo.exigir_escopo();
      if constexpr (!MODELO_SUPORTA_SAIDA_DENSA_E3) {
        return;
      }
      if (modo_cfg == ModoSaidaDensaE3::DESLIGADO || entradas.empty()) return;
      if (entradas.size() != size_t(dimensoes_modelo::CAMADAS))
        throw std::invalid_argument("output dense E3 assembly requires all model layers");
      if (!slots_saida_cfg || slots_saida_cfg > SLOTS_ANEL_SAIDA_DENSA_E3)
        throw std::invalid_argument("output dense E3 active ring slots outside bounds");
      slots_ativos = slots_saida_cfg;
      for (size_t c = 0; c < entradas.size(); ++c) {
        const auto &e = entradas[c];
        const bool qsa_esp = (((c + 1u) % dimensoes_modelo::INTERVALO_ATENCAO) == 0u);
        const bool tem_mx = (e.peso_mxfp4 != nullptr && e.escala_e8m0 != nullptr);
        const bool tem_i8 = (e.peso_int8 != nullptr);
        if (e.camada != uint32_t(c) || e.eh_qsa != qsa_esp || (tem_mx == tem_i8))
          throw std::invalid_argument("output dense E3 assembly received incomplete or ambiguous layer pointers");
        if (tem_i8) {
          validar_contrato_peso_int8_montagem_E3(
              e.peso_int8, e.bytes_int8_p6b, e.passo_linha_int8, K_SAIDA_DENSA_E3, "ProgramaSaidaDensaE3");
        }
      }

      artefato_metade = carregar_artefato_E3(dir / nome_metadados_saida_metade_urtp_E3());
      artefato_total = carregar_artefato_E3(dir / nome_metadados_saida_total_urtp_E3());
      exigir_forma_saida_E3(artefato_metade->forma, N_SAIDA_METADE_E3, nome_metadados_saida_metade_urtp_E3());
      exigir_forma_saida_E3(artefato_total->forma, N_SAIDA_TOTAL_E3, nome_metadados_saida_total_urtp_E3());
      if (artefato_metade->binario != base_denso.artefato.binario ||
          artefato_total->binario != base_denso.artefato.binario)
        throw ErroIntegracao("output dense E3 artifacts must share the universal _lr_urtp xclbin of base_denso");
      if (artefato_metade->instrucoes.empty() || artefato_metade->instrucoes.size() % 4u ||
          artefato_total->instrucoes.empty() || artefato_total->instrucoes.size() % 4u)
        throw std::invalid_argument("invalid instruction size in output dense E3 artifact");

      auto &krn = *base_denso.kernel;
      quantidade_argumentos = base_denso.quantidade_argumentos;
      instrucoes_metade = std::make_unique<xrt::bo>(
          dispositivo, artefato_metade->instrucoes.size(), XCL_BO_FLAGS_CACHEABLE, krn.group_id(1));
      std::memcpy(instrucoes_metade->map<void *>(), artefato_metade->instrucoes.data(),
                  artefato_metade->instrucoes.size());
      grafo.sincronizar(*instrucoes_metade, XCL_BO_SYNC_BO_TO_DEVICE, instrucoes_metade->size());
      ninstr_metade = static_cast<uint32_t>(artefato_metade->instrucoes.size() / 4u);

      instrucoes_total = std::make_unique<xrt::bo>(
          dispositivo, artefato_total->instrucoes.size(), XCL_BO_FLAGS_CACHEABLE, krn.group_id(1));
      std::memcpy(instrucoes_total->map<void *>(), artefato_total->instrucoes.data(),
                  artefato_total->instrucoes.size());
      grafo.sincronizar(*instrucoes_total, XCL_BO_SYNC_BO_TO_DEVICE, instrucoes_total->size());
      ninstr_total = static_cast<uint32_t>(artefato_total->instrucoes.size() / 4u);

      const auto &f_tot = artefato_total->forma;
      bytes_A = static_cast<size_t>(f_tot.linhas) * f_tot.reducao / 8u * 9u;
      bytes_B = static_cast<size_t>(f_tot.colunas) * f_tot.reducao / 8u * 9u;
      bytes_C_total = static_cast<size_t>(f_tot.linhas) * f_tot.colunas * 2u;
      bytes_C_metade = static_cast<size_t>(artefato_metade->forma.linhas) * artefato_metade->forma.colunas * 2u;

      const int grp_A = krn.group_id(3);
      const int grp_B = krn.group_id(4);
      const int grp_C = krn.group_id(5);

      for (uint32_t h = 0; h < METADES_K_SAIDA_DENSA_E3; ++h) {
        for (uint32_t s = 0; s < slots_ativos; ++s) {
          A[h][s].montar(dispositivo, grp_A, bytes_A, admissao);
          C[h][s].montar(dispositivo, grp_C, bytes_C_total, admissao);
        }
      }

      void *mem_caixas = nullptr;
      verificar_orquestracao_HIP(
          hipHostMalloc(&mem_caixas, size_t(slots_ativos) * sizeof(CaixaSinalLookaheadDensoE3),
                        hipHostMallocCoherent));
      std::memset(mem_caixas, 0, size_t(slots_ativos) * sizeof(CaixaSinalLookaheadDensoE3));
      caixas = static_cast<CaixaSinalLookaheadDensoE3 *>(mem_caixas);

      for (size_t r = 0; r < runs.size(); ++r) {
        auto cmd = std::make_unique<xrt::run>(krn);
        cmd->set_arg(0, uint64_t{3});
        runs[r] = std::move(cmd);
      }

      const size_t num_cam = entradas.size();
      B.resize(num_cam);
      for (size_t c = 0; c < num_cam; ++c) {
        for (uint32_t h = 0; h < METADES_K_SAIDA_DENSA_E3; ++h) {
          B[c][h].montar(dispositivo, grp_B, bytes_B, admissao);
        }
      }

      constexpr size_t LOTE_EFEMERO_SAIDA_B = 8u;
      for (size_t ini = 0; ini < num_cam; ini += LOTE_EFEMERO_SAIDA_B) {
        const size_t fim = std::min(num_cam, ini + LOTE_EFEMERO_SAIDA_B);
        std::array<std::array<megakernel::host_win::RegistroEfemeroCoarseNPU, METADES_K_SAIDA_DENSA_E3>,
                   LOTE_EFEMERO_SAIDA_B> regs_b{};
        for (size_t c = ini; c < fim; ++c) {
          for (uint32_t h = 0; h < METADES_K_SAIDA_DENSA_E3; ++h) {
            regs_b[c - ini][h] = B[c][h].registrar_coarse_efemero_gpu("ProgramaSaidaDensaE3::B");
          }
        }
        grafo.iniciar_GPU(0);
        for (size_t c = ini; c < fim; ++c) {
          const auto &e = entradas[c];
          const size_t idx_local = c - ini;
          for (uint32_t h = 0; h < METADES_K_SAIDA_DENSA_E3; ++h) {
            uint8_t *dst_b = static_cast<uint8_t *>(regs_b[idx_local][h].ptr_gpu());
            const uint32_t desl_k = h * uint32_t(K_METADE_SAIDA_DENSA_E3);
            if (e.peso_mxfp4) {
              hipLaunchKernelGGL(preparar_B_saida_MXFP4_metadeK_E3, dim3(256), dim3(256), 0, grafo.obter_fluxo(0),
                                 e.peso_mxfp4, e.escala_e8m0, dst_b, desl_k, uint32_t(K_SAIDA_DENSA_E3), f_tot);
            } else {
              hipLaunchKernelGGL(preparar_B_saida_W8_metadeK_E3, dim3(256), dim3(256), 0, grafo.obter_fluxo(0),
                                 e.peso_int8, dst_b, desl_k, uint32_t(K_SAIDA_DENSA_E3), f_tot,
                                 e.bytes_int8_p6b, e.passo_linha_int8);
            }
            verificar_orquestracao_HIP(hipGetLastError());
          }
        }
        grafo.comprovar_fluxo0_montagem();
        for (size_t c = ini; c < fim; ++c) {
          const size_t idx_local = c - ini;
          for (uint32_t h = 0; h < METADES_K_SAIDA_DENSA_E3; ++h) {
            regs_b[idx_local][h].desregistrar("ProgramaSaidaDensaE3::B");
            B[c][h].sincronizar_para_npu(grafo);
          }
        }
      }

      int khz = 0;
      verificar_orquestracao_HIP(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev_hip));
      if (khz <= 0) throw std::runtime_error("invalid GPU wallclock frequency for output dense E3 timeout");
      prazo_ciclos = static_cast<uint64_t>(khz) * 20000ull;
      verificar_orquestracao_HIP(hipEventCreateWithFlags(&evento_uso_gpu, hipEventDisableTiming));
      modo = modo_cfg;
      ativo = true;
    }

    /** Fecha runs, BOs, evento GPU e caixas coerentes na ordem inversa da aquisição. */
    void fechar() {
      for (auto &r : runs) r.reset();
      for (uint32_t h = 0; h < METADES_K_SAIDA_DENSA_E3; ++h) {
        for (auto &c_buf : C[h]) c_buf.fechar();
        for (auto &a_buf : A[h]) a_buf.fechar();
      }
      for (auto &cam_b : B) {
        for (auto &h_b : cam_b) h_b.fechar();
      }
      B.clear();
      instrucoes_total.reset();
      instrucoes_metade.reset();
      artefato_total.reset();
      artefato_metade.reset();
      if (evento_uso_gpu) {
        verificar_orquestracao_HIP(hipEventDestroy(evento_uso_gpu));
        evento_uso_gpu = nullptr;
      }
      if (caixas) {
        verificar_orquestracao_HIP(hipHostFree(caixas));
        caixas = nullptr;
      }
      modo = ModoSaidaDensaE3::DESLIGADO;
      ativo = false;
    }
  };

  /** Programa zero-drain dos 80 misturadores `hc_attn.hc_down` / `hc_mlp.hc_down` (`4 × K=2048, N=1024` `_lr_urtp`). */
  struct ProgramaHCBaixoE3 {
    bool ativo = false;
    std::optional<ArtefatoE3> artefato_1024;
    std::unique_ptr<xrt::bo> instrucoes;
    uint32_t ninstr = 0;
    std::array<std::array<BufferCompartilhado, SLOTS_ANEL_HC_BAIXO_E3>, FATIAS_K_HC_BAIXO_E3> A;
    std::array<std::array<BufferCompartilhado, SLOTS_ANEL_HC_BAIXO_E3>, FATIAS_K_HC_BAIXO_E3> C;
    CaixaSinalLookaheadDensoE3 *caixas = nullptr;
    std::vector<std::array<BufferPesoSomenteNPUE3, FATIAS_K_HC_BAIXO_E3>> B;
    std::array<std::unique_ptr<xrt::run>, 4> runs;
    size_t quantidade_argumentos = 0;
    size_t bytes_A = 0, bytes_B = 0, bytes_C = 0;
    uint64_t prazo_ciclos = 0;
    hipEvent_t evento_uso_gpu = nullptr;

    /** Monta instruções `N=1024` (`_lr_urtp`), anel `4 × 8` slots e `80 × 4` bancos `B` (`host_only`, `0 B` VRAM). */
    void montar(xrt::device &dispositivo, ProgramaCarregado &base_denso, SessaoE3 &grafo, int dev_hip,
                const std::filesystem::path &dir,
                const std::vector<EntradaCamadaHCBaixoMontagemE3> &entradas, bool habilitar) {
      const auto *admissao = grafo.obter_admissao_normal();
      grafo.exigir_escopo();
      if constexpr (!MODELO_SUPORTA_HC_BAIXO_E3) {
        return;
      }
      if (!habilitar || entradas.empty()) return;
      if (entradas.size() != size_t(dimensoes_modelo::CAMADAS))
        throw std::invalid_argument("HC_baixo E3 assembly requires all model layers");
      for (size_t c = 0; c < entradas.size(); ++c) {
        const auto &e = entradas[c];
        if (e.camada != uint32_t(c) || !e.peso_atn_int8 || !e.peso_moe_int8)
          throw std::invalid_argument("HC_baixo E3 assembly received incomplete or unsorted layer pointers");
        validar_contrato_peso_int8_montagem_E3(
            e.peso_atn_int8, e.bytes_atn_int8_p6b, e.passo_linha_int8,
            int(dimensoes_modelo::HC_LARGURA), "ProgramaHCBaixoE3::atn");
        validar_contrato_peso_int8_montagem_E3(
            e.peso_moe_int8, e.bytes_moe_int8_p6b, e.passo_linha_int8,
            int(dimensoes_modelo::HC_LARGURA), "ProgramaHCBaixoE3::moe");
      }

      artefato_1024 = carregar_artefato_E3(dir / nome_metadados_saida_metade_urtp_E3());
      exigir_forma_saida_E3(artefato_1024->forma, N_FISICO_HC_BAIXO_E3, nome_metadados_saida_metade_urtp_E3());
      if (artefato_1024->binario != base_denso.artefato.binario)
        throw ErroIntegracao("HC_baixo E3 artifact must share the universal _lr_urtp xclbin of base_denso");
      if (artefato_1024->instrucoes.empty() || artefato_1024->instrucoes.size() % 4u)
        throw std::invalid_argument("invalid instruction size in HC_baixo E3 artifact");

      auto &krn = *base_denso.kernel;
      quantidade_argumentos = base_denso.quantidade_argumentos;
      instrucoes = std::make_unique<xrt::bo>(
          dispositivo, artefato_1024->instrucoes.size(), XCL_BO_FLAGS_CACHEABLE, krn.group_id(1));
      std::memcpy(instrucoes->map<void *>(), artefato_1024->instrucoes.data(), artefato_1024->instrucoes.size());
      grafo.sincronizar(*instrucoes, XCL_BO_SYNC_BO_TO_DEVICE, instrucoes->size());
      ninstr = static_cast<uint32_t>(artefato_1024->instrucoes.size() / 4u);

      const auto &f1024 = artefato_1024->forma;
      bytes_A = static_cast<size_t>(f1024.linhas) * f1024.reducao / 8u * 9u;
      bytes_B = static_cast<size_t>(f1024.colunas) * f1024.reducao / 8u * 9u;
      bytes_C = static_cast<size_t>(f1024.linhas) * f1024.colunas * 2u;

      const int grp_A = krn.group_id(3);
      const int grp_B = krn.group_id(4);
      const int grp_C = krn.group_id(5);

      for (uint32_t fk = 0; fk < FATIAS_K_HC_BAIXO_E3; ++fk) {
        for (uint32_t s = 0; s < SLOTS_ANEL_HC_BAIXO_E3; ++s) {
          A[fk][s].montar(dispositivo, grp_A, bytes_A, admissao);
          C[fk][s].montar(dispositivo, grp_C, bytes_C, admissao);
        }
      }

      void *mem_caixas = nullptr;
      verificar_orquestracao_HIP(
          hipHostMalloc(&mem_caixas, size_t(SLOTS_ANEL_HC_BAIXO_E3) * sizeof(CaixaSinalLookaheadDensoE3),
                        hipHostMallocCoherent));
      std::memset(mem_caixas, 0, size_t(SLOTS_ANEL_HC_BAIXO_E3) * sizeof(CaixaSinalLookaheadDensoE3));
      caixas = static_cast<CaixaSinalLookaheadDensoE3 *>(mem_caixas);

      for (size_t r = 0; r < runs.size(); ++r) {
        auto cmd = std::make_unique<xrt::run>(krn);
        cmd->set_arg(0, uint64_t{3});
        cmd->set_arg(1, *instrucoes);
        cmd->set_arg(2, ninstr);
        runs[r] = std::move(cmd);
      }

      const size_t num_bancos = 2u * entradas.size();
      B.resize(num_bancos);
      for (size_t b = 0; b < num_bancos; ++b) {
        for (uint32_t fk = 0; fk < FATIAS_K_HC_BAIXO_E3; ++fk) {
          B[b][fk].montar(dispositivo, grp_B, bytes_B, admissao);
        }
      }

      constexpr size_t LOTE_EFEMERO_HC_B = 8u;
      for (size_t ini = 0; ini < num_bancos; ini += LOTE_EFEMERO_HC_B) {
        const size_t fim = std::min(num_bancos, ini + LOTE_EFEMERO_HC_B);
        std::array<std::array<megakernel::host_win::RegistroEfemeroCoarseNPU, FATIAS_K_HC_BAIXO_E3>,
                   LOTE_EFEMERO_HC_B> regs_b{};
        for (size_t b = ini; b < fim; ++b) {
          for (uint32_t fk = 0; fk < FATIAS_K_HC_BAIXO_E3; ++fk) {
            regs_b[b - ini][fk] = B[b][fk].registrar_coarse_efemero_gpu("ProgramaHCBaixoE3::B");
          }
        }
        grafo.iniciar_GPU(0);
        for (size_t b = ini; b < fim; ++b) {
          const auto &e = entradas[b >> 1];
          const bool eh_moe = ((b & 1u) != 0u);
          const int8_t *peso_src = eh_moe ? e.peso_moe_int8 : e.peso_atn_int8;
          const uint64_t bytes_p6b = eh_moe ? e.bytes_moe_int8_p6b : e.bytes_atn_int8_p6b;
          const size_t idx_local = b - ini;
          for (uint32_t fk = 0; fk < FATIAS_K_HC_BAIXO_E3; ++fk) {
            uint8_t *dst_b = static_cast<uint8_t *>(regs_b[idx_local][fk].ptr_gpu());
            const uint32_t desl_k = fk * uint32_t(K_FATIA_HC_BAIXO_E3);
            hipLaunchKernelGGL(preparar_B_hc_baixo_W8_fatiaK_E3, dim3(128), dim3(256), 0, grafo.obter_fluxo(0),
                               peso_src, dst_b, desl_k, uint32_t(dimensoes_modelo::HC_LARGURA), f1024,
                               bytes_p6b, e.passo_linha_int8);
            verificar_orquestracao_HIP(hipGetLastError());
          }
        }
        grafo.comprovar_fluxo0_montagem();
        for (size_t b = ini; b < fim; ++b) {
          const size_t idx_local = b - ini;
          for (uint32_t fk = 0; fk < FATIAS_K_HC_BAIXO_E3; ++fk) {
            regs_b[idx_local][fk].desregistrar("ProgramaHCBaixoE3::B");
            B[b][fk].sincronizar_para_npu(grafo);
          }
        }
      }

      int khz = 0;
      verificar_orquestracao_HIP(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev_hip));
      if (khz <= 0) throw std::runtime_error("invalid GPU wallclock frequency for HC_baixo E3 timeout");
      prazo_ciclos = static_cast<uint64_t>(khz) * 20000ull;
      verificar_orquestracao_HIP(hipEventCreateWithFlags(&evento_uso_gpu, hipEventDisableTiming));
      ativo = true;
    }

    /** Fecha runs, BOs, evento GPU e caixas coerentes na ordem inversa da aquisição. */
    void fechar() {
      for (auto &r : runs) r.reset();
      for (uint32_t fk = 0; fk < FATIAS_K_HC_BAIXO_E3; ++fk) {
        for (auto &c_buf : C[fk]) c_buf.fechar();
        for (auto &a_buf : A[fk]) a_buf.fechar();
      }
      for (auto &b_arr : B) {
        for (auto &fk_b : b_arr) fk_b.fechar();
      }
      B.clear();
      instrucoes.reset();
      artefato_1024.reset();
      if (evento_uso_gpu) {
        verificar_orquestracao_HIP(hipEventDestroy(evento_uso_gpu));
        evento_uso_gpu = nullptr;
      }
      if (caixas) {
        verificar_orquestracao_HIP(hipHostFree(caixas));
        caixas = nullptr;
      }
      ativo = false;
    }
  };

  /** Tipo de item da fila FIFO zero-drain unificada (`in_proj`, `out_proj`, `moe` e `hc_baixo`). */
  enum class TipoItemZeroDrainE3 : uint8_t {
    ENTRADA_LOOKAHEAD = 0,
    SAIDA_DENSA = 1,
    MOE_GU = 2,
    HC_BAIXO = 3,
  };

  /** Envelope unificado da fila FIFO zero-drain do trabalhador NPU persistente. */
  struct ItemZeroDrainE3 {
    TipoItemZeroDrainE3 tipo = TipoItemZeroDrainE3::ENTRADA_LOOKAHEAD;
    bool a0_ja_sincronizado = false;
    ItemFilaLookaheadDensoE3 entrada{};
    ItemFilaSaidaDensaE3 saida{};
    ItemFilaMoECamadaE3 moe{};
    ItemFilaHCBaixoE3 hc{};
  };

  std::filesystem::path diretorio;  ///< pasta dos artefatos .e3
  std::vector<EntradaCamadaBMontagemE3> camadas_B;  ///< bancos das camadas GDN cedidas, já na GPU
  std::vector<EntradaCamadaSharedMontagemE3> camadas_shared_B;  ///< bancos MXFP4 das camadas MoE
  bool habilitar_shared_cfg_ = false;
  int32_t lotes_moe_roti_cfg_ = 0;
  std::vector<EntradaCamadaLookaheadDensoMontagemE3> camadas_lookahead_B;  ///< bancos das 40 camadas para lookahead denso
  ModoLookaheadDensoE3 modo_lookahead_cfg_ = ModoLookaheadDensoE3::DESLIGADO;
  std::vector<EntradaCamadaSaidaDensaMontagemE3> camadas_saida_B;  ///< bancos das 40 camadas para `out_proj / o_proj`
  ModoSaidaDensaE3 modo_saida_cfg_ = ModoSaidaDensaE3::DESLIGADO;
  std::vector<EntradaCamadaHCBaixoMontagemE3> camadas_hc_baixo_B;  ///< bancos INT8 de `hc_attn/hc_mlp.hc_down`
  bool habilitar_hc_baixo_cfg_ = false;
  int dispositivo_HIP = -1;
  std::thread trabalhador;
  std::mutex mutex_trabalhador;
  std::condition_variable sinal_trabalhador;
  std::function<EstadoOperacaoE3()> tarefa;
  bool tarefa_pronta = false;
  bool tarefa_ocupada = false;
  bool tarefa_concluida = false;
  bool parar_trabalhador = false;
  EstadoOperacaoE3 resultado_tarefa = EstadoOperacaoE3::VAZIO;
  std::deque<ItemZeroDrainE3> fila_zero_drain_;
  std::deque<ItemZeroDrainE3> fila_moe_urgente_;
  std::deque<ItemZeroDrainE3> fila_hc_urgente_;
  bool zero_drain_em_execucao_ = false;
  std::atomic<bool> lookahead_denso_abortado_{false};
  std::exception_ptr falha_lookahead_denso_;
  std::mutex mutex_fluxo_lookahead_denso_;
  hipStream_t ultimo_fluxo_lookahead_denso_ = nullptr;
  uint64_t geracao_lancada_lookahead_denso_ = 0;
  uint64_t geracao_evento_lookahead_denso_ = 0;
  std::atomic<bool> saida_densa_abortada_{false};
  std::exception_ptr falha_saida_densa_;
  std::mutex mutex_fluxo_saida_densa_;
  hipStream_t ultimo_fluxo_saida_densa_ = nullptr;
  uint64_t geracao_lancada_saida_densa_ = 0;
  uint64_t geracao_evento_saida_densa_ = 0;
  std::atomic<bool> hc_baixo_abortado_{false};
  std::exception_ptr falha_hc_baixo_;
  std::mutex mutex_fluxo_hc_baixo_;
  hipStream_t ultimo_fluxo_hc_baixo_ = nullptr;
  uint64_t geracao_lancada_hc_baixo_ = 0;
  uint64_t geracao_evento_hc_baixo_ = 0;
  std::atomic<bool> shared_abortado_{false};
  std::exception_ptr falha_shared_;
  std::mutex mutex_fluxo_shared_;
  hipStream_t ultimo_fluxo_shared_ = nullptr;
  uint64_t geracao_lancada_shared_ = 0;
  uint64_t geracao_evento_shared_ = 0;
  std::unique_ptr<xrt::device> dispositivo;
  ProgramaDensoE3 denso;
  ProgramaLookaheadDensoE3 lookahead_denso;
  ProgramaSaidaDensaE3 saida_densa;
  ProgramaHCBaixoE3 hc_baixo;
  ProgramaSharedExpertE3 shared;
  OrcamentoBOE3 orcamento_bo_{};
  std::function<bool()> sonda_dn_moe_em_espera_;

  /** Cria somente controle host, sem dispositivo. */
  SessaoE3(std::filesystem::path pasta, std::vector<EntradaCamadaBMontagemE3> camadas,
           std::vector<EntradaCamadaSharedMontagemE3> camadas_shared,
           std::shared_ptr<const AdmissaoNormalEntradaE3> permissao,
           ModoLookaheadDensoE3 modo_lookahead = ModoLookaheadDensoE3::DESLIGADO,
           std::vector<EntradaCamadaLookaheadDensoMontagemE3> camadas_lookahead = {},
           ModoSaidaDensaE3 modo_saida = ModoSaidaDensaE3::DESLIGADO,
           std::vector<EntradaCamadaSaidaDensaMontagemE3> camadas_saida = {},
           bool habilitar_shared = false,
           int32_t lotes_moe_roti = 0,
           std::vector<EntradaCamadaHCBaixoMontagemE3> camadas_hc = {},
           bool habilitar_hc_baixo = false)
      : ControleSessaoE3(std::move(permissao)), diretorio(std::move(pasta)), camadas_B(std::move(camadas)),
        camadas_shared_B(std::move(camadas_shared)), habilitar_shared_cfg_(habilitar_shared),
        lotes_moe_roti_cfg_(lotes_moe_roti), camadas_lookahead_B(std::move(camadas_lookahead)),
        modo_lookahead_cfg_(modo_lookahead), camadas_saida_B(std::move(camadas_saida)),
        modo_saida_cfg_(modo_saida), camadas_hc_baixo_B(std::move(camadas_hc)),
        habilitar_hc_baixo_cfg_(habilitar_hc_baixo) {}

  /** Destrói apenas depois de fechar e comprovar sessão vazia.
   * @return void
   * @llmdoc Privado: timeout/exceção de operação não destrói a sessão. */
  ~SessaoE3() = default;

  /** Fixa no fio corrente o dispositivo HIP registrado na montagem.
   * @return void
   * @throws std::runtime_error erro HIP
   * @llmdoc Necessário no trabalhador dedicado; inócuo no despachante. */
  void fixar_dispositivo_HIP() {
    verificar_orquestracao_HIP(hipSetDevice(dispositivo_HIP));
  }

  /** Sinaliza erro e `seq_c_pronto = ~0ull` em todas as caixas do anel lookahead denso para liberar consumidores GPU. */
  void desbloquear_todas_caixas_lookahead_denso() noexcept {
    if (!lookahead_denso.caixas) return;
    for (uint32_t s = 0; s < lookahead_denso.slots_ativos; ++s) {
      __atomic_store_n(&lookahead_denso.caixas[s].erro_npu, 1u, __ATOMIC_RELAXED);
      __atomic_store_n(&lookahead_denso.caixas[s].seq_c_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
    }
  }

  /** Registra lançamento GPU do pipeline lookahead denso e grava `evento_uso_gpu` quando solicitado sem espera no host. */
  template <class Lancar>
  void registrar_lancamento_gpu_lookahead_denso(hipStream_t fluxo, bool gravar_evento, Lancar &&lancar) {
    std::lock_guard<std::mutex> trava_fluxo(mutex_fluxo_lookahead_denso_);
    if (geracao_lancada_lookahead_denso_ > 0 && fluxo != ultimo_fluxo_lookahead_denso_) {
      if (geracao_evento_lookahead_denso_ == geracao_lancada_lookahead_denso_ && lookahead_denso.evento_uso_gpu) {
        verificar_orquestracao_HIP(hipStreamWaitEvent(fluxo, lookahead_denso.evento_uso_gpu, 0));
      } else {
        verificar_orquestracao_HIP(hipStreamSynchronize(ultimo_fluxo_lookahead_denso_));
      }
    }
    ++geracao_lancada_lookahead_denso_;
    ultimo_fluxo_lookahead_denso_ = fluxo;
    lancar();
    if (gravar_evento) {
      verificar_orquestracao_HIP(hipEventRecord(lookahead_denso.evento_uso_gpu, fluxo));
      geracao_evento_lookahead_denso_ = geracao_lancada_lookahead_denso_;
    }
  }

  /** Registra falha de um item lookahead denso, desbloqueia o consumidor GPU e, se fatal, marca retenção no controle. */
  void marcar_erro_lookahead_denso(CaixaSinalLookaheadDensoE3 &caixa, std::exception_ptr ex, const char *orig,
                                   bool fatal_xrt, ert_cmd_state ert = ERT_CMD_STATE_NEW) noexcept {
    lookahead_denso_abortado_.store(true, std::memory_order_release);
    if (fatal_xrt) {
      registrar_falha_fatal_shared(ex, orig, ert);
    } else if (ex) {
      try { std::rethrow_exception(ex); }
      catch (const std::exception &e) {
        std::fprintf(stderr, "FALHA-NAO-FATAL-E3 origem=%s erro=\"%s\"\n", orig ? orig : "lookahead", e.what());
        std::fflush(stderr);
      } catch (...) {}
    }
    {
      std::lock_guard<std::mutex> trava(mutex_trabalhador);
      if (!falha_lookahead_denso_) falha_lookahead_denso_ = ex;
    }
    __atomic_store_n(&caixa.erro_npu, 1u, __ATOMIC_RELAXED);
    __atomic_store_n(&caixa.seq_c_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
  }

  /** Indica (com `mutex_trabalhador` retido) se o item `MOE_GU` unificado na frente de `fila_moe_urgente_` já teve o
   * primeiro produtor GPU publicado em memória do sistema (permitindo iniciar `shared_expert` imediatamente durante
   * `roteador + CSR` sem esperar pelos lotes `roti` nem por `IN(k=1)`). */
  bool frente_moe_urgente_pronta_sem_trava() const noexcept {
    if (fila_moe_urgente_.empty()) return false;
    if (shared_abortado_.load(std::memory_order_acquire)) return true;
    const auto &fr = fila_moe_urgente_.front();
    if (fr.moe.num_macro_shared > 0u) {
      const auto &m0 = fr.moe.macros_shared[0];
      const auto &cx = shared.caixas[m0.slot];
      if (__atomic_load_n(&cx.erro_preparo, __ATOMIC_RELAXED) != 0u) return true;
      if (__atomic_load_n(&cx.seq_a_pronto, __ATOMIC_ACQUIRE) < m0.seq) return false;
      if (m0.seq > shared.slots_shared_ativos &&
          __atomic_load_n(&cx.seq_slot_livre, __ATOMIC_ACQUIRE) < m0.seq - shared.slots_shared_ativos)
        return false;
      return true;
    }
    if (fr.moe.num_lotes_roti > 0u) {
      const uint64_t seq0 = fr.moe.seq_base_roti;
      const uint32_t sl0 = static_cast<uint32_t>((seq0 - 1ull) % shared.slots_roti_ativos);
      const auto &cx = shared.caixas_roti[sl0];
      if (__atomic_load_n(&cx.erro_preparo, __ATOMIC_RELAXED) != 0u) return true;
      if (__atomic_load_n(&cx.seq_ab_pronto, __ATOMIC_ACQUIRE) < seq0) return false;
      if (seq0 > shared.slots_roti_ativos &&
          __atomic_load_n(&cx.seq_slot_livre, __ATOMIC_ACQUIRE) < seq0 - shared.slots_roti_ativos)
        return false;
      return true;
    }
    return true;
  }

  /** Indica (com `mutex_trabalhador` retido) se o item `HC_BAIXO` na frente de `fila_hc_urgente_` já teve `seq_a_pronto` publicado. */
  bool frente_hc_urgente_pronta_sem_trava() const noexcept {
    if (fila_hc_urgente_.empty()) return false;
    if (hc_baixo_abortado_.load(std::memory_order_acquire)) return true;
    const auto &h = fila_hc_urgente_.front().hc;
    const auto &cx = hc_baixo.caixas[h.slot];
    if (__atomic_load_n(&cx.erro_preparo, __ATOMIC_RELAXED) != 0u) return true;
    if (__atomic_load_n(&cx.seq_a_pronto, __ATOMIC_ACQUIRE) < h.seq) return false;
    if (h.seq > SLOTS_ANEL_HC_BAIXO_E3 &&
        __atomic_load_n(&cx.seq_slot_livre, __ATOMIC_ACQUIRE) < h.seq - SLOTS_ANEL_HC_BAIXO_E3)
      return false;
    return true;
  }

  /** Os BOs `host_only` de anel (`A` e `C`) nunca são lidos/escritos pela CPU em runtime (somente GPU com fence
   * `__MEMORY_SCOPE_SYSTEM` e Shim DMA coerente da NPU XDNA 2): dispensar a varredura `clflushopt` da CPU preserva
   * `δ = 0` bit a bit e elimina `~200–650 ms` de tempestades de snoop no Infinity Fabric. */
  bool pular_sync_host_only() const noexcept {
    return true;
  }

  void sincronizar_a_host_only(xrt::bo &bo, size_t bytes) {
    if (pular_sync_host_only()) return;
    bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, bytes, 0);
  }

  /** Executa `C.sync(FROM_DEVICE)` inline no trabalhador ERT quando exigido e publica `seq` de forma coerente. */
  void enfileirar_sync_c(xrt::bo *bo, size_t bytes, uint64_t *ptr_seq, uint64_t seq,
                         [[maybe_unused]] CaixaSinalLookaheadDensoE3 *caixa_densa,
                         [[maybe_unused]] uint8_t tipo_origem) {
    if (!pular_sync_host_only()) {
      bo->sync(XCL_BO_SYNC_BO_FROM_DEVICE, bytes, 0);
    }
    if (ptr_seq) {
      __atomic_store_n(ptr_seq, seq, __ATOMIC_RELEASE);
    }
  }

  /** Indica (com `mutex_trabalhador` retido) se o item na frente de `fila_zero_drain_` já teve o primeiro produtor GPU
   * publicado (ou erro/aborto). */
  bool frente_zero_drain_pronta_sem_trava() const noexcept {
    if (fila_zero_drain_.empty()) return false;
    const auto &fr = fila_zero_drain_.front();
    if (fr.tipo == TipoItemZeroDrainE3::ENTRADA_LOOKAHEAD) {
      if (lookahead_denso_abortado_.load(std::memory_order_acquire)) return true;
      const auto &e = fr.entrada;
      const auto &cx = lookahead_denso.caixas[e.slot];
      if (__atomic_load_n(&cx.erro_preparo, __ATOMIC_RELAXED) != 0u) return true;
      if (__atomic_load_n(&cx.seq_a_pronto, __ATOMIC_ACQUIRE) < e.seq) return false;
      if (e.seq > lookahead_denso.slots_ativos &&
          __atomic_load_n(&cx.seq_slot_livre, __ATOMIC_ACQUIRE) < e.seq - lookahead_denso.slots_ativos)
        return false;
      return true;
    }
    if (fr.tipo == TipoItemZeroDrainE3::SAIDA_DENSA) {
      if (saida_densa_abortada_.load(std::memory_order_acquire)) return true;
      const auto &s = fr.saida;
      const auto &cx = saida_densa.caixas[s.slot];
      if (__atomic_load_n(&cx.erro_preparo, __ATOMIC_RELAXED) != 0u) return true;
      if (__atomic_load_n(&cx.seq_a_pronto, __ATOMIC_ACQUIRE) < s.seq) return false;
      if (s.seq > saida_densa.slots_ativos &&
          __atomic_load_n(&cx.seq_slot_livre, __ATOMIC_ACQUIRE) < s.seq - saida_densa.slots_ativos)
        return false;
      return true;
    }
    if (shared_abortado_.load(std::memory_order_acquire)) return true;
    if (fr.moe.num_macro_shared > 0u) {
      const auto &m0 = fr.moe.macros_shared[0];
      const auto &cx = shared.caixas[m0.slot];
      if (__atomic_load_n(&cx.erro_preparo, __ATOMIC_RELAXED) != 0u) return true;
      if (__atomic_load_n(&cx.seq_a_pronto, __ATOMIC_ACQUIRE) < m0.seq) return false;
      if (m0.seq > shared.slots_shared_ativos &&
          __atomic_load_n(&cx.seq_slot_livre, __ATOMIC_ACQUIRE) < m0.seq - shared.slots_shared_ativos)
        return false;
      return true;
    }
    if (fr.moe.num_lotes_roti > 0u) {
      const uint64_t seq0 = fr.moe.seq_base_roti;
      const uint32_t sl0 = static_cast<uint32_t>((seq0 - 1ull) % shared.slots_roti_ativos);
      const auto &cx = shared.caixas_roti[sl0];
      if (__atomic_load_n(&cx.erro_preparo, __ATOMIC_RELAXED) != 0u) return true;
      if (__atomic_load_n(&cx.seq_ab_pronto, __ATOMIC_ACQUIRE) < seq0) return false;
      if (seq0 > shared.slots_roti_ativos &&
          __atomic_load_n(&cx.seq_slot_livre, __ATOMIC_ACQUIRE) < seq0 - shared.slots_roti_ativos)
        return false;
      return true;
    }
    return true;
  }

  /** Pré-sincroniza `A` do próximo item de tipo diferente na frente de `fila_moe_urgente_` ou `fila_zero_drain_` caso já
   * esteja pronto na GPU, eliminando bolha de transição entre `in_proj -> out_proj -> MoE -> próximo in_proj`. */
  void presincronizar_frente_proxima_fase_se_pronta() {
    uint8_t acao = 0u; // 1 = lookahead, 2 = saida, 3 = moe_gu0
    uint32_t slot_alvo = 0u;
    size_t bytes_alvo = 0u;
    {
      std::lock_guard<std::mutex> trava(mutex_trabalhador);
      const bool usar_urg = frente_moe_urgente_pronta_sem_trava();
      auto &fila_alvo = usar_urg ? fila_moe_urgente_ : fila_zero_drain_;
      if (fila_alvo.empty() || fila_alvo.front().a0_ja_sincronizado) return;
      auto &fr = fila_alvo.front();
      if (fr.tipo == TipoItemZeroDrainE3::ENTRADA_LOOKAHEAD &&
          !lookahead_denso_abortado_.load(std::memory_order_acquire)) {
        const auto &e = fr.entrada;
        auto &cx = lookahead_denso.caixas[e.slot];
        const bool a_ok = __atomic_load_n(&cx.seq_a_pronto, __ATOMIC_ACQUIRE) >= e.seq &&
                          __atomic_load_n(&cx.erro_preparo, __ATOMIC_RELAXED) == 0u;
        const bool sl_ok = e.seq <= lookahead_denso.slots_ativos ||
                           __atomic_load_n(&cx.seq_slot_livre, __ATOMIC_ACQUIRE) >= e.seq - lookahead_denso.slots_ativos;
        if (a_ok && sl_ok) {
          fr.a0_ja_sincronizado = true;
          acao = 1u;
          slot_alvo = e.slot;
          bytes_alvo = lookahead_denso.bytes_A;
        }
      } else if (fr.tipo == TipoItemZeroDrainE3::SAIDA_DENSA &&
                 !saida_densa_abortada_.load(std::memory_order_acquire)) {
        const auto &s = fr.saida;
        auto &cx = saida_densa.caixas[s.slot];
        const bool a_ok = __atomic_load_n(&cx.seq_a_pronto, __ATOMIC_ACQUIRE) >= s.seq &&
                          __atomic_load_n(&cx.erro_preparo, __ATOMIC_RELAXED) == 0u;
        const bool sl_ok = s.seq <= saida_densa.slots_ativos ||
                           __atomic_load_n(&cx.seq_slot_livre, __ATOMIC_ACQUIRE) >= s.seq - saida_densa.slots_ativos;
        if (a_ok && sl_ok) {
          fr.a0_ja_sincronizado = true;
          acao = 2u;
          slot_alvo = s.slot;
          bytes_alvo = saida_densa.bytes_A;
        }
      } else if (fr.tipo == TipoItemZeroDrainE3::MOE_GU &&
                 !shared_abortado_.load(std::memory_order_acquire) &&
                 fr.moe.num_macro_shared > 0u) {
        const auto &m0 = fr.moe.macros_shared[0];
        auto &cx = shared.caixas[m0.slot];
        const bool a_ok = __atomic_load_n(&cx.seq_a_pronto, __ATOMIC_ACQUIRE) >= m0.seq &&
                          __atomic_load_n(&cx.erro_preparo, __ATOMIC_RELAXED) == 0u;
        const bool sl_ok = m0.seq <= shared.slots_shared_ativos ||
                           __atomic_load_n(&cx.seq_slot_livre, __ATOMIC_ACQUIRE) >= m0.seq - shared.slots_shared_ativos;
        if (a_ok && sl_ok) {
          fr.a0_ja_sincronizado = true;
          acao = 3u;
          slot_alvo = m0.slot;
          bytes_alvo = (m0.linhas / uint32_t(LINHAS_BLOCO_E3)) * shared.bytes_A_gu_2k;
        }
      }
    }
    if (acao != 0u) {
      if (acao == 1u) {
        sincronizar_a_host_only(*lookahead_denso.A[slot_alvo].buffer, bytes_alvo);
      } else if (acao == 2u) {
        sincronizar_a_host_only(*saida_densa.A[0][slot_alvo].buffer, bytes_alvo);
      } else if (acao == 3u) {
        sincronizar_a_host_only(*shared.A_gu[slot_alvo].buffer, bytes_alvo);
      }
    }
  }

  /** Drena em pipeline contínuo 2-profundo (`runs[0..3]`) os itens lookahead densos enfileirados, submetendo a fatia
   * seguinte ao ERT antes do retorno de `wait2()` da fatia corrente e cedendo imediatamente a `fila_moe_urgente_`. */
  void drenar_fila_lookahead_denso_pipeline(ItemFilaLookaheadDensoE3 primeiro, bool primeiro_a0_sinc = false) noexcept {
    uint32_t par_run = 0u;
    uint32_t mascara_runs_ativos = 0u;
    ItemFilaLookaheadDensoE3 item = primeiro;
    bool item_ja_iniciado = false;
    bool a0_ja_sinc = primeiro_a0_sinc;

    for (;;) {
      CaixaSinalLookaheadDensoE3 &caixa = lookahead_denso.caixas[item.slot];
      if (!item_ja_iniciado) {
        if (lookahead_denso_abortado_.load(std::memory_order_acquire)) {
          __atomic_store_n(&caixa.erro_npu, 1u, __ATOMIC_RELAXED);
          __atomic_store_n(&caixa.seq_c_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
          return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        uint64_t pronto = __atomic_load_n(&caixa.seq_a_pronto, __ATOMIC_ACQUIRE);
        while (pronto < item.seq) {
          if (lookahead_denso_abortado_.load(std::memory_order_acquire)) {
            __atomic_store_n(&caixa.erro_npu, 1u, __ATOMIC_RELAXED);
            __atomic_store_n(&caixa.seq_c_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
            return;
          }
          if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(20000)) {
            marcar_erro_lookahead_denso(
                caixa,
                std::make_exception_ptr(std::runtime_error("E3 lookahead dense host timeout waiting for GPU seq_a_pronto")),
                "timeout_seq_a_lookahead", false);
            return;
          }
          _mm_pause();
          pronto = __atomic_load_n(&caixa.seq_a_pronto, __ATOMIC_ACQUIRE);
        }
        if (__atomic_load_n(&caixa.erro_preparo, __ATOMIC_RELAXED) != 0u) {
          const uint32_t ep = __atomic_load_n(&caixa.erro_preparo, __ATOMIC_RELAXED);
          marcar_erro_lookahead_denso(
              caixa,
              std::make_exception_ptr(std::runtime_error(
                  "E3 lookahead dense GPU input quantization failed (camada=" + std::to_string(item.camada) +
                  " slot=" + std::to_string(item.slot) + " seq=" + std::to_string(item.seq) +
                  " err=" + std::to_string(ep) + ")")),
              "erro_preparo_lookahead", false);
          return;
        }
        if (item.seq > lookahead_denso.slots_ativos) {
          const uint64_t min_livre = item.seq - lookahead_denso.slots_ativos;
          uint64_t livre = __atomic_load_n(&caixa.seq_slot_livre, __ATOMIC_ACQUIRE);
          while (livre < min_livre) {
            if (lookahead_denso_abortado_.load(std::memory_order_acquire)) {
              __atomic_store_n(&caixa.erro_npu, 1u, __ATOMIC_RELAXED);
              __atomic_store_n(&caixa.seq_c_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
              return;
            }
            if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(20000)) {
              marcar_erro_lookahead_denso(
                  caixa,
                  std::make_exception_ptr(std::runtime_error("E3 lookahead dense host timeout waiting for free ring slot")),
                  "timeout_slot_lookahead", false);
              return;
            }
            _mm_pause();
            livre = __atomic_load_n(&caixa.seq_slot_livre, __ATOMIC_ACQUIRE);
          }
        }
      }

      auto vincular_e_iniciar_item = [&](uint32_t idx_run, const ItemFilaLookaheadDensoE3 &alvo, uint32_t fat) {
        const uint32_t r_mod = idx_run & 3u;
        auto &bo_a_alvo = *lookahead_denso.A[alvo.slot].buffer;
        auto &cmd = *lookahead_denso.runs[r_mod];
        const bool usar_qsa3 =
            ((fat == 2u || fat == 3u) && lookahead_denso.eh_qsa_camada[alvo.camada] &&
             lookahead_denso.instrucoes_qsa3 != nullptr);
        const bool usar_gdn3 =
            (fat == 2u && !lookahead_denso.eh_qsa_camada[alvo.camada] && lookahead_denso.instrucoes_gdn3 != nullptr);
        if (usar_qsa3) {
          cmd.set_arg(1, *lookahead_denso.instrucoes_qsa3);
          cmd.set_arg(2, lookahead_denso.ninstr_qsa3);
        } else if (usar_gdn3) {
          cmd.set_arg(1, *lookahead_denso.instrucoes_gdn3);
          cmd.set_arg(2, lookahead_denso.ninstr_gdn3);
        } else {
          cmd.set_arg(1, *denso.base->instrucoes);
          cmd.set_arg(2, lookahead_denso.ninstr_base);
        }
        cmd.set_arg(3, bo_a_alvo);
        cmd.set_arg(4, *lookahead_denso.B[alvo.camada][fat].buffer);
        cmd.set_arg(5, *lookahead_denso.C[fat][alvo.slot].buffer);
        if (lookahead_denso.quantidade_argumentos == 8u) {
          cmd.set_arg(6, bo_a_alvo);
          cmd.set_arg(7, bo_a_alvo);
        }
        cmd.start();
        mascara_runs_ativos |= (1u << r_mod);
      };

      const char *etapa_xrt = "sync_A_lookahead";
      ert_cmd_state ert_lido = ERT_CMD_STATE_NEW;
      std::optional<ItemFilaLookaheadDensoE3> prox_pronto;
      bool prox_iniciado = false;
      const uint32_t fat_ini = item.fat_ini;
      const uint32_t n_rest = item.num_fatias - fat_ini;
      const uint32_t idx_run_prox = (par_run + n_rest) & 3u;
      uint32_t prox_fat_lancar = fat_ini;

      auto pode_pipelinar_extra = [&]() noexcept -> bool {
        if (sonda_dn_moe_em_espera_) return false;
        std::lock_guard<std::mutex> trava(mutex_trabalhador);
        return fila_moe_urgente_.empty() && fila_hc_urgente_.empty();
      };

      try {
        if (!item_ja_iniciado) {
          if (!a0_ja_sinc) {
            sincronizar_a_host_only(*lookahead_denso.A[item.slot].buffer, lookahead_denso.bytes_A);
          }
          a0_ja_sinc = false;
          etapa_xrt = "start_lookahead_0";
          vincular_e_iniciar_item(par_run, item, fat_ini);
        }
        prox_fat_lancar = fat_ini + 1u;
        if (prox_fat_lancar < item.num_fatias && pode_pipelinar_extra()) {
          etapa_xrt = "start_lookahead_1_pipelined";
          vincular_e_iniciar_item(par_run + 1u, item, prox_fat_lancar);
          ++prox_fat_lancar;
        }

        for (uint32_t fat = fat_ini; fat < item.num_fatias; ++fat) {
          const uint32_t passo = fat - fat_ini;
          const uint32_t r_fat = (par_run + passo) & 3u;
          auto &cmd_atual = *lookahead_denso.runs[r_fat];

          // Enquanto a última fatia de `item` roda na NPU, sincroniza e já enfileira `cand` no ERT antes de `wait2`
          // somente quando não há item MoE urgente aguardando sinal em `fila_moe_urgente_`.
          if (fat + 1u == item.num_fatias && !sonda_dn_moe_em_espera_ &&
              !lookahead_denso_abortado_.load(std::memory_order_acquire)) {
            std::optional<ItemFilaLookaheadDensoE3> cand;
            bool cand_ja_sinc = false;
            {
              std::lock_guard<std::mutex> trava(mutex_trabalhador);
              if (!frente_moe_urgente_pronta_sem_trava() &&
                  !frente_hc_urgente_pronta_sem_trava() &&
                  !fila_zero_drain_.empty() &&
                  fila_zero_drain_.front().tipo == TipoItemZeroDrainE3::ENTRADA_LOOKAHEAD) {
                const ItemFilaLookaheadDensoE3 &frente = fila_zero_drain_.front().entrada;
                CaixaSinalLookaheadDensoE3 &cx_p = lookahead_denso.caixas[frente.slot];
                const bool a_ok = __atomic_load_n(&cx_p.seq_a_pronto, __ATOMIC_ACQUIRE) >= frente.seq &&
                                  __atomic_load_n(&cx_p.erro_preparo, __ATOMIC_RELAXED) == 0u;
                const bool slot_ok =
                    frente.fat_ini > 0u ||
                    frente.seq <= lookahead_denso.slots_ativos ||
                    __atomic_load_n(&cx_p.seq_slot_livre, __ATOMIC_ACQUIRE) >=
                        frente.seq - lookahead_denso.slots_ativos;
                if (a_ok && slot_ok && frente.slot != item.slot) {
                  cand = frente;
                  cand_ja_sinc = fila_zero_drain_.front().a0_ja_sincronizado;
                  fila_zero_drain_.pop_front();
                }
              }
            }
            if (cand) {
              etapa_xrt = "sync_A_next_lookahead";
              if (!cand_ja_sinc) {
                sincronizar_a_host_only(*lookahead_denso.A[cand->slot].buffer, lookahead_denso.bytes_A);
              }
              prox_pronto = *cand;
              if (!lookahead_denso_abortado_.load(std::memory_order_acquire)) {
                etapa_xrt = "start_lookahead_next_item_pipelined";
                vincular_e_iniciar_item(idx_run_prox, *prox_pronto, prox_pronto->fat_ini);
                prox_iniciado = true;
              }
            } else {
              presincronizar_frente_proxima_fase_se_pronta();
            }
          }

          etapa_xrt = "wait2_lookahead";
          const auto st_w = cmd_atual.wait2(std::chrono::milliseconds(20000));
          mascara_runs_ativos &= ~(1u << r_fat);
          if (st_w == std::cv_status::timeout)
            throw std::runtime_error("E3 lookahead dense wait2 timeout");
          ert_lido = cmd_atual.state();
          if (ert_lido != ERT_CMD_STATE_COMPLETED)
            throw std::runtime_error("E3 lookahead dense finished without COMPLETED (ERT=" +
                                     std::to_string(static_cast<int>(ert_lido)) + ")");

          etapa_xrt = "sync_C_lookahead";
          const bool usar_qsa3 =
              ((fat == 2u || fat == 3u) && lookahead_denso.eh_qsa_camada[item.camada] &&
               lookahead_denso.instrucoes_qsa3 != nullptr);
          const bool usar_gdn3 =
              (fat == 2u && !lookahead_denso.eh_qsa_camada[item.camada] && lookahead_denso.instrucoes_gdn3 != nullptr);
          const size_t bytes_c_sync = usar_qsa3 ? lookahead_denso.bytes_C_qsa3
              : (usar_gdn3 ? lookahead_denso.bytes_C_gdn3 : lookahead_denso.bytes_C);
          uint64_t *const ptr_pub = (fat + 1u == item.num_fatias) ? &caixa.seq_c_pronto : nullptr;
          enfileirar_sync_c(lookahead_denso.C[fat][item.slot].buffer.get(), bytes_c_sync, ptr_pub, item.seq, &caixa, 0u);

          if (fat + 1u < item.num_fatias && prox_fat_lancar == fat + 1u) {
            bool urg_pronta = (sonda_dn_moe_em_espera_ && sonda_dn_moe_em_espera_());
            if (!urg_pronta) {
              std::lock_guard<std::mutex> trava(mutex_trabalhador);
              urg_pronta = frente_moe_urgente_pronta_sem_trava() || frente_hc_urgente_pronta_sem_trava();
            }
            if (urg_pronta) {
              ItemZeroDrainE3 resto{};
              resto.tipo = TipoItemZeroDrainE3::ENTRADA_LOOKAHEAD;
              resto.a0_ja_sincronizado = true;
              resto.entrada = {item.camada, item.num_fatias, item.slot, item.seq, fat + 1u};
              {
                std::lock_guard<std::mutex> trava(mutex_trabalhador);
                fila_zero_drain_.push_front(resto);
              }
              return;
            }
            etapa_xrt = "start_lookahead_step";
            vincular_e_iniciar_item(par_run + (prox_fat_lancar - fat_ini), item, prox_fat_lancar);
            ++prox_fat_lancar;
            if (prox_fat_lancar < item.num_fatias && pode_pipelinar_extra()) {
              etapa_xrt = "start_lookahead_step_pipelined";
              vincular_e_iniciar_item(par_run + (prox_fat_lancar - fat_ini), item, prox_fat_lancar);
              ++prox_fat_lancar;
            }
          } else if (prox_fat_lancar < item.num_fatias) {
            if (pode_pipelinar_extra()) {
              etapa_xrt = "start_lookahead_next_pipelined";
              vincular_e_iniciar_item(par_run + (prox_fat_lancar - fat_ini), item, prox_fat_lancar);
              ++prox_fat_lancar;
            }
          }
        }
      } catch (...) {
        const auto ex_cap = std::current_exception();
        for (uint32_t r = 0u; r < 4u; ++r) {
          if (mascara_runs_ativos & (1u << r)) {
            try { (void)lookahead_denso.runs[r]->wait2(std::chrono::milliseconds(20000)); } catch (...) {}
          }
        }
        mascara_runs_ativos = 0u;
        if (prox_pronto) {
          CaixaSinalLookaheadDensoE3 &cx_p = lookahead_denso.caixas[prox_pronto->slot];
          __atomic_store_n(&cx_p.erro_npu, 1u, __ATOMIC_RELAXED);
          __atomic_store_n(&cx_p.seq_c_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
        }
        marcar_erro_lookahead_denso(caixa, ex_cap, etapa_xrt, true, ert_lido);
        return;
      }

      par_run = idx_run_prox;

      if (prox_iniciado) {
        item = *prox_pronto;
        item_ja_iniciado = true;
        continue;
      }
      if (prox_pronto) {
        CaixaSinalLookaheadDensoE3 &cx_p = lookahead_denso.caixas[prox_pronto->slot];
        __atomic_store_n(&cx_p.erro_npu, 1u, __ATOMIC_RELAXED);
        __atomic_store_n(&cx_p.seq_c_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
        return;
      }

      if (sonda_dn_moe_em_espera_ && sonda_dn_moe_em_espera_()) {
        return;
      }
      {
        std::lock_guard<std::mutex> trava(mutex_trabalhador);
        if (frente_moe_urgente_pronta_sem_trava() ||
            frente_hc_urgente_pronta_sem_trava() ||
            !frente_zero_drain_pronta_sem_trava() ||
            fila_zero_drain_.front().tipo != TipoItemZeroDrainE3::ENTRADA_LOOKAHEAD) {
          return;
        }
        item = fila_zero_drain_.front().entrada;
        a0_ja_sinc = fila_zero_drain_.front().a0_ja_sincronizado;
        fila_zero_drain_.pop_front();
        item_ja_iniciado = false;
      }
    }
  }

  /** Sinaliza erro e `seq_c_pronto = ~0ull` em todas as caixas do anel de saída densa para liberar consumidores GPU. */
  void desbloquear_todas_caixas_saida_densa() noexcept {
    if (!saida_densa.caixas) return;
    for (uint32_t s = 0; s < saida_densa.slots_ativos; ++s) {
      __atomic_store_n(&saida_densa.caixas[s].ctas_preparo, 0u, __ATOMIC_RELAXED);
      __atomic_store_n(&saida_densa.caixas[s].ctas_consumo, 0u, __ATOMIC_RELAXED);
      __atomic_store_n(&saida_densa.caixas[s].erro_npu, 1u, __ATOMIC_RELAXED);
      __atomic_store_n(&saida_densa.caixas[s].seq_c_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
    }
  }

  /** Registra lançamento GPU do pipeline de saída densa e grava `evento_uso_gpu` quando solicitado sem espera no host. */
  template <class Lancar>
  void registrar_lancamento_gpu_saida_densa(hipStream_t fluxo, bool gravar_evento, Lancar &&lancar) {
    std::lock_guard<std::mutex> trava_fluxo(mutex_fluxo_saida_densa_);
    if (geracao_lancada_saida_densa_ > 0 && fluxo != ultimo_fluxo_saida_densa_) {
      if (geracao_evento_saida_densa_ == geracao_lancada_saida_densa_ && saida_densa.evento_uso_gpu) {
        verificar_orquestracao_HIP(hipStreamWaitEvent(fluxo, saida_densa.evento_uso_gpu, 0));
      } else {
        verificar_orquestracao_HIP(hipStreamSynchronize(ultimo_fluxo_saida_densa_));
      }
    }
    ++geracao_lancada_saida_densa_;
    ultimo_fluxo_saida_densa_ = fluxo;
    lancar();
    if (gravar_evento) {
      verificar_orquestracao_HIP(hipEventRecord(saida_densa.evento_uso_gpu, fluxo));
      geracao_evento_saida_densa_ = geracao_lancada_saida_densa_;
    }
  }

  /** Registra falha de um item de saída densa, desbloqueia o consumidor GPU e marca retenção fatal quando aplicável. */
  void marcar_erro_saida_densa(CaixaSinalLookaheadDensoE3 &caixa, std::exception_ptr ex, const char *orig,
                               bool fatal_xrt, ert_cmd_state ert = ERT_CMD_STATE_NEW) noexcept {
    saida_densa_abortada_.store(true, std::memory_order_release);
    if (fatal_xrt) {
      registrar_falha_fatal_shared(ex, orig, ert);
    } else if (ex) {
      try { std::rethrow_exception(ex); }
      catch (const std::exception &e) {
        std::fprintf(stderr, "FALHA-NAO-FATAL-E3 origem=%s erro=\"%s\"\n", orig ? orig : "saida", e.what());
        std::fflush(stderr);
      } catch (...) {}
    }
    {
      std::lock_guard<std::mutex> trava(mutex_trabalhador);
      if (!falha_saida_densa_) falha_saida_densa_ = ex;
    }
    __atomic_store_n(&caixa.erro_npu, 1u, __ATOMIC_RELAXED);
    __atomic_store_n(&caixa.seq_c_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
  }

  /** Drena em pipeline contínuo 2-profundo (`runs[0..3]`) as `METADES_K_SAIDA_DENSA_E3` fatias `K = 2048` (`_lr_urtp`) de `out_proj / o_proj`. */
  void drenar_fila_saida_densa_pipeline(ItemFilaSaidaDensaE3 primeiro, bool primeiro_a0_sinc = false) noexcept {
    uint32_t par_run = 0u;
    uint32_t mascara_runs_ativos = 0u;
    ItemFilaSaidaDensaE3 item = primeiro;
    bool item_ja_iniciado = false;
    bool a0_ja_sinc = primeiro_a0_sinc;

    auto vincular_e_iniciar_saida = [&](uint32_t idx_run, const ItemFilaSaidaDensaE3 &alvo, uint32_t metade_k) {
      const uint32_t r_mod = idx_run & 3u;
      const bool eh_metade = (alvo.canais_npu == uint32_t(N_SAIDA_METADE_E3));
      auto &bo_inst = eh_metade ? *saida_densa.instrucoes_metade : *saida_densa.instrucoes_total;
      const uint32_t ninstr = eh_metade ? saida_densa.ninstr_metade : saida_densa.ninstr_total;
      auto &bo_a_alvo = *saida_densa.A[metade_k][alvo.slot].buffer;
      auto &cmd = *saida_densa.runs[r_mod];
      cmd.set_arg(1, bo_inst);
      cmd.set_arg(2, ninstr);
      cmd.set_arg(3, bo_a_alvo);
      cmd.set_arg(4, *saida_densa.B[alvo.camada][metade_k].buffer);
      cmd.set_arg(5, *saida_densa.C[metade_k][alvo.slot].buffer);
      if (saida_densa.quantidade_argumentos == 8u) {
        cmd.set_arg(6, bo_a_alvo);
        cmd.set_arg(7, bo_a_alvo);
      }
      cmd.start();
      mascara_runs_ativos |= (1u << r_mod);
    };

    for (;;) {
      CaixaSinalLookaheadDensoE3 &caixa = saida_densa.caixas[item.slot];
      if (!item_ja_iniciado) {
        if (saida_densa_abortada_.load(std::memory_order_acquire)) {
          __atomic_store_n(&caixa.erro_npu, 1u, __ATOMIC_RELAXED);
          __atomic_store_n(&caixa.seq_c_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
          return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        uint64_t pronto = __atomic_load_n(&caixa.seq_a_pronto, __ATOMIC_ACQUIRE);
        while (pronto < item.seq) {
          if (saida_densa_abortada_.load(std::memory_order_acquire)) {
            __atomic_store_n(&caixa.erro_npu, 1u, __ATOMIC_RELAXED);
            __atomic_store_n(&caixa.seq_c_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
            return;
          }
          if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(20000)) {
            marcar_erro_saida_densa(
                caixa,
                std::make_exception_ptr(std::runtime_error("E3 output dense host timeout waiting for GPU seq_a_pronto")),
                "timeout_seq_a_saida", false);
            return;
          }
          _mm_pause();
          pronto = __atomic_load_n(&caixa.seq_a_pronto, __ATOMIC_ACQUIRE);
        }
        if (__atomic_load_n(&caixa.erro_preparo, __ATOMIC_RELAXED) != 0u) {
          marcar_erro_saida_densa(
              caixa, std::make_exception_ptr(std::runtime_error("E3 output dense GPU input quantization failed")),
              "erro_preparo_saida", false);
          return;
        }
        if (item.seq > saida_densa.slots_ativos) {
          const uint64_t min_livre = item.seq - saida_densa.slots_ativos;
          uint64_t livre = __atomic_load_n(&caixa.seq_slot_livre, __ATOMIC_ACQUIRE);
          while (livre < min_livre) {
            if (saida_densa_abortada_.load(std::memory_order_acquire)) {
              __atomic_store_n(&caixa.erro_npu, 1u, __ATOMIC_RELAXED);
              __atomic_store_n(&caixa.seq_c_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
              return;
            }
            if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(20000)) {
              marcar_erro_saida_densa(
                  caixa,
                  std::make_exception_ptr(std::runtime_error("E3 output dense host timeout waiting for free ring slot")),
                  "timeout_slot_saida", false);
              return;
            }
            _mm_pause();
            livre = __atomic_load_n(&caixa.seq_slot_livre, __ATOMIC_ACQUIRE);
          }
        }
      }

      const char *etapa_xrt = "sync_A0_saida";
      ert_cmd_state ert_lido = ERT_CMD_STATE_NEW;
      std::optional<ItemFilaSaidaDensaE3> prox_pronto;
      bool prox_iniciado = false;
      const uint32_t idx_run_prox = (par_run + METADES_K_SAIDA_DENSA_E3) & 3u;
      const size_t bytes_c_atual =
          (item.canais_npu == uint32_t(N_SAIDA_METADE_E3)) ? saida_densa.bytes_C_metade : saida_densa.bytes_C_total;

      try {
        if (!item_ja_iniciado) {
          if (!a0_ja_sinc) {
            sincronizar_a_host_only(*saida_densa.A[0][item.slot].buffer, saida_densa.bytes_A);
          }
          a0_ja_sinc = false;
          etapa_xrt = "start_saida_0";
          vincular_e_iniciar_saida(par_run, item, 0u);
        }

        // Enquanto a fatia 0 roda na NPU, sincroniza `A[1]` e já enfileira a fatia 1 no ERT antes de `wait2`.
        etapa_xrt = "sync_A1_saida";
        sincronizar_a_host_only(*saida_densa.A[1][item.slot].buffer, saida_densa.bytes_A);
        etapa_xrt = "start_saida_1_pipelined";
        vincular_e_iniciar_saida(par_run + 1u, item, 1u);

        for (uint32_t h = 0u; h < METADES_K_SAIDA_DENSA_E3; ++h) {
          const uint32_t r_h = (par_run + h) & 3u;
          auto &cmd_h = *saida_densa.runs[r_h];
          etapa_xrt = (h == 0u) ? "wait2_saida_0" : ((h == 1u) ? "wait2_saida_1" : "wait2_saida_2");
          const auto st_h = cmd_h.wait2(std::chrono::milliseconds(20000));
          mascara_runs_ativos &= ~(1u << r_h);
          if (st_h == std::cv_status::timeout)
            throw std::runtime_error("E3 output dense slice " + std::to_string(h) + " wait2 timeout");
          ert_lido = cmd_h.state();
          if (ert_lido != ERT_CMD_STATE_COMPLETED)
            throw std::runtime_error("E3 output dense slice " + std::to_string(h) +
                                     " finished without COMPLETED (ERT=" +
                                     std::to_string(static_cast<int>(ert_lido)) + ")");

          const bool ultima_fatia = (h + 1u == METADES_K_SAIDA_DENSA_E3);
          etapa_xrt = ultima_fatia ? "sync_C_final_saida" : "sync_C_parcial_saida";
          uint64_t *const ptr_pub = ultima_fatia ? &caixa.seq_c_pronto : nullptr;
          enfileirar_sync_c(
              saida_densa.C[h][item.slot].buffer.get(), bytes_c_atual, ptr_pub, item.seq, &caixa, 1u);

          if (h + 2u < METADES_K_SAIDA_DENSA_E3) {
            const uint32_t h_prox = h + 2u;
            etapa_xrt = "sync_A2_saida";
            sincronizar_a_host_only(*saida_densa.A[h_prox][item.slot].buffer, saida_densa.bytes_A);
            etapa_xrt = "start_saida_2_pipelined";
            vincular_e_iniciar_saida(par_run + h_prox, item, h_prox);
          } else if (h + 2u == METADES_K_SAIDA_DENSA_E3 && !sonda_dn_moe_em_espera_ &&
                     !saida_densa_abortada_.load(std::memory_order_acquire)) {
            std::optional<ItemFilaSaidaDensaE3> cand;
            bool cand_ja_sinc = false;
            {
              std::lock_guard<std::mutex> trava(mutex_trabalhador);
              if (!frente_moe_urgente_pronta_sem_trava() &&
                  !fila_zero_drain_.empty() &&
                  fila_zero_drain_.front().tipo == TipoItemZeroDrainE3::SAIDA_DENSA) {
                const ItemFilaSaidaDensaE3 &frente = fila_zero_drain_.front().saida;
                CaixaSinalLookaheadDensoE3 &cx_p = saida_densa.caixas[frente.slot];
                const bool a_ok = __atomic_load_n(&cx_p.seq_a_pronto, __ATOMIC_ACQUIRE) >= frente.seq &&
                                  __atomic_load_n(&cx_p.erro_preparo, __ATOMIC_RELAXED) == 0u;
                const bool slot_ok =
                    frente.seq <= saida_densa.slots_ativos ||
                    __atomic_load_n(&cx_p.seq_slot_livre, __ATOMIC_ACQUIRE) >=
                        frente.seq - saida_densa.slots_ativos;
                if (a_ok && slot_ok && frente.slot != item.slot) {
                  cand = frente;
                  cand_ja_sinc = fila_zero_drain_.front().a0_ja_sincronizado;
                  fila_zero_drain_.pop_front();
                }
              }
            }
            if (cand) {
              etapa_xrt = "sync_A0_next_saida";
              if (!cand_ja_sinc) {
                sincronizar_a_host_only(*saida_densa.A[0][cand->slot].buffer, saida_densa.bytes_A);
              }
              prox_pronto = *cand;
              if (!saida_densa_abortada_.load(std::memory_order_acquire)) {
                etapa_xrt = "start_next_saida_0_pipelined";
                vincular_e_iniciar_saida(idx_run_prox, *prox_pronto, 0u);
                prox_iniciado = true;
              }
            } else {
              presincronizar_frente_proxima_fase_se_pronta();
            }
          }
        }
      } catch (...) {
        const auto ex_cap = std::current_exception();
        for (uint32_t r = 0u; r < 4u; ++r) {
          if (mascara_runs_ativos & (1u << r)) {
            try { (void)saida_densa.runs[r]->wait2(std::chrono::milliseconds(20000)); } catch (...) {}
          }
        }
        mascara_runs_ativos = 0u;
        if (prox_pronto) {
          CaixaSinalLookaheadDensoE3 &cx_p = saida_densa.caixas[prox_pronto->slot];
          __atomic_store_n(&cx_p.erro_npu, 1u, __ATOMIC_RELAXED);
          __atomic_store_n(&cx_p.seq_c_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
        }
        marcar_erro_saida_densa(caixa, ex_cap, etapa_xrt, true, ert_lido);
        return;
      }

      par_run = idx_run_prox;

      if (prox_iniciado) {
        item = *prox_pronto;
        item_ja_iniciado = true;
        continue;
      }
      if (prox_pronto) {
        CaixaSinalLookaheadDensoE3 &cx_p = saida_densa.caixas[prox_pronto->slot];
        __atomic_store_n(&cx_p.erro_npu, 1u, __ATOMIC_RELAXED);
        __atomic_store_n(&cx_p.seq_c_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
        return;
      }

      if (sonda_dn_moe_em_espera_ && sonda_dn_moe_em_espera_()) {
        return;
      }
      {
        std::lock_guard<std::mutex> trava(mutex_trabalhador);
        if (frente_moe_urgente_pronta_sem_trava() ||
            !frente_zero_drain_pronta_sem_trava() ||
            fila_zero_drain_.front().tipo != TipoItemZeroDrainE3::SAIDA_DENSA) {
          return;
        }
        item = fila_zero_drain_.front().saida;
        a0_ja_sinc = fila_zero_drain_.front().a0_ja_sincronizado;
        fila_zero_drain_.pop_front();
        item_ja_iniciado = false;
      }
    }
  }

  /** Sinaliza erro e `seq_c_pronto = ~0ull` em todas as caixas do anel `HC_baixo` para liberar consumidores GPU. */
  void desbloquear_todas_caixas_hc_baixo() noexcept {
    if (!hc_baixo.caixas) return;
    for (uint32_t s = 0; s < SLOTS_ANEL_HC_BAIXO_E3; ++s) {
      __atomic_store_n(&hc_baixo.caixas[s].ctas_preparo, 0u, __ATOMIC_RELAXED);
      __atomic_store_n(&hc_baixo.caixas[s].ctas_consumo, 0u, __ATOMIC_RELAXED);
      __atomic_store_n(&hc_baixo.caixas[s].erro_npu, 1u, __ATOMIC_RELAXED);
      __atomic_store_n(&hc_baixo.caixas[s].seq_c_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
    }
  }

  /** Registra lançamento GPU do pipeline `HC_baixo` e grava `evento_uso_gpu` quando solicitado sem espera no host. */
  template <class Lancar>
  void registrar_lancamento_gpu_hc_baixo(hipStream_t fluxo, bool gravar_evento, Lancar &&lancar) {
    std::lock_guard<std::mutex> trava_fluxo(mutex_fluxo_hc_baixo_);
    if (geracao_lancada_hc_baixo_ > 0 && fluxo != ultimo_fluxo_hc_baixo_) {
      if (geracao_evento_hc_baixo_ == geracao_lancada_hc_baixo_ && hc_baixo.evento_uso_gpu) {
        verificar_orquestracao_HIP(hipStreamWaitEvent(fluxo, hc_baixo.evento_uso_gpu, 0));
      } else {
        verificar_orquestracao_HIP(hipStreamSynchronize(ultimo_fluxo_hc_baixo_));
      }
    }
    ++geracao_lancada_hc_baixo_;
    ultimo_fluxo_hc_baixo_ = fluxo;
    lancar();
    if (gravar_evento) {
      verificar_orquestracao_HIP(hipEventRecord(hc_baixo.evento_uso_gpu, fluxo));
      geracao_evento_hc_baixo_ = geracao_lancada_hc_baixo_;
    }
  }

  /** Registra falha de um item `HC_baixo`, desbloqueia o consumidor GPU e marca retenção fatal quando aplicável. */
  void marcar_erro_hc_baixo(CaixaSinalLookaheadDensoE3 &caixa, std::exception_ptr ex, const char *orig,
                            bool fatal_xrt, ert_cmd_state ert = ERT_CMD_STATE_NEW) noexcept {
    hc_baixo_abortado_.store(true, std::memory_order_release);
    if (fatal_xrt) {
      registrar_falha_fatal_shared(ex, orig, ert);
    } else if (ex) {
      try { std::rethrow_exception(ex); }
      catch (const std::exception &e) {
        std::fprintf(stderr, "FALHA-NAO-FATAL-E3 origem=%s erro=\"%s\"\n", orig ? orig : "hc_baixo", e.what());
        std::fflush(stderr);
      } catch (...) {}
    }
    {
      std::lock_guard<std::mutex> trava(mutex_trabalhador);
      if (!falha_hc_baixo_) falha_hc_baixo_ = ex;
    }
    __atomic_store_n(&caixa.erro_npu, 1u, __ATOMIC_RELAXED);
    __atomic_store_n(&caixa.seq_c_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
  }

  /** Drena em pipeline contínuo 2-profundo (`runs[0..3]`) as 4 fatias `K = 2048, N = 1024` (`_lr_urtp`) de `hc_down`. */
  void drenar_fila_hc_baixo_pipeline(ItemFilaHCBaixoE3 item) noexcept {
    uint32_t mascara_runs_ativos = 0u;
    CaixaSinalLookaheadDensoE3 &caixa = hc_baixo.caixas[item.slot];
    if (hc_baixo_abortado_.load(std::memory_order_acquire)) {
      __atomic_store_n(&caixa.erro_npu, 1u, __ATOMIC_RELAXED);
      __atomic_store_n(&caixa.seq_c_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
      return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t pronto = __atomic_load_n(&caixa.seq_a_pronto, __ATOMIC_ACQUIRE);
    while (pronto < item.seq) {
      if (hc_baixo_abortado_.load(std::memory_order_acquire)) {
        __atomic_store_n(&caixa.erro_npu, 1u, __ATOMIC_RELAXED);
        __atomic_store_n(&caixa.seq_c_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
        return;
      }
      if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(20000)) {
        marcar_erro_hc_baixo(
            caixa, std::make_exception_ptr(std::runtime_error("E3 HC_baixo host timeout waiting for GPU seq_a_pronto")),
            "timeout_seq_a_hc_baixo", false);
        return;
      }
      _mm_pause();
      pronto = __atomic_load_n(&caixa.seq_a_pronto, __ATOMIC_ACQUIRE);
    }
    if (__atomic_load_n(&caixa.erro_preparo, __ATOMIC_RELAXED) != 0u) {
      marcar_erro_hc_baixo(
          caixa, std::make_exception_ptr(std::runtime_error("E3 HC_baixo GPU input quantization failed")),
          "erro_preparo_hc_baixo", false);
      return;
    }
    if (item.seq > SLOTS_ANEL_HC_BAIXO_E3) {
      const uint64_t min_livre = item.seq - SLOTS_ANEL_HC_BAIXO_E3;
      uint64_t livre = __atomic_load_n(&caixa.seq_slot_livre, __ATOMIC_ACQUIRE);
      while (livre < min_livre) {
        if (hc_baixo_abortado_.load(std::memory_order_acquire)) {
          __atomic_store_n(&caixa.erro_npu, 1u, __ATOMIC_RELAXED);
          __atomic_store_n(&caixa.seq_c_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
          return;
        }
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(20000)) {
          marcar_erro_hc_baixo(
              caixa, std::make_exception_ptr(std::runtime_error("E3 HC_baixo host timeout waiting for free ring slot")),
              "timeout_slot_hc_baixo", false);
          return;
        }
        _mm_pause();
        livre = __atomic_load_n(&caixa.seq_slot_livre, __ATOMIC_ACQUIRE);
      }
    }

    auto vincular_e_iniciar_hc = [&](uint32_t fk) {
      auto &bo_a = *hc_baixo.A[fk][item.slot].buffer;
      auto &cmd = *hc_baixo.runs[fk];
      cmd.set_arg(1, *hc_baixo.instrucoes);
      cmd.set_arg(2, hc_baixo.ninstr);
      cmd.set_arg(3, bo_a);
      cmd.set_arg(4, *hc_baixo.B[item.banco][fk].buffer);
      cmd.set_arg(5, *hc_baixo.C[fk][item.slot].buffer);
      if (hc_baixo.quantidade_argumentos == 8u) {
        cmd.set_arg(6, bo_a);
        cmd.set_arg(7, bo_a);
      }
      cmd.start();
      mascara_runs_ativos |= (1u << fk);
    };

    const char *etapa_xrt = "sync_A0_hc_baixo";
    ert_cmd_state ert_lido = ERT_CMD_STATE_NEW;
    try {
      sincronizar_a_host_only(*hc_baixo.A[0][item.slot].buffer, hc_baixo.bytes_A);
      etapa_xrt = "start_hc_baixo_0";
      vincular_e_iniciar_hc(0u);
      etapa_xrt = "sync_A1_hc_baixo";
      sincronizar_a_host_only(*hc_baixo.A[1][item.slot].buffer, hc_baixo.bytes_A);
      etapa_xrt = "start_hc_baixo_1";
      vincular_e_iniciar_hc(1u);

      for (uint32_t fk = 0u; fk < FATIAS_K_HC_BAIXO_E3; ++fk) {
        auto &cmd_fk = *hc_baixo.runs[fk];
        etapa_xrt = "wait2_hc_baixo";
        const auto st_fk = cmd_fk.wait2(std::chrono::milliseconds(20000));
        mascara_runs_ativos &= ~(1u << fk);
        if (st_fk == std::cv_status::timeout)
          throw std::runtime_error("E3 HC_baixo slice " + std::to_string(fk) + " wait2 timeout");
        ert_lido = cmd_fk.state();
        if (ert_lido != ERT_CMD_STATE_COMPLETED)
          throw std::runtime_error("E3 HC_baixo slice " + std::to_string(fk) +
                                   " finished without COMPLETED (ERT=" +
                                   std::to_string(static_cast<int>(ert_lido)) + ")");
        const bool ultima = (fk + 1u == FATIAS_K_HC_BAIXO_E3);
        etapa_xrt = ultima ? "sync_C_final_hc_baixo" : "sync_C_parcial_hc_baixo";
        uint64_t *const ptr_pub = ultima ? &caixa.seq_c_pronto : nullptr;
        enfileirar_sync_c(hc_baixo.C[fk][item.slot].buffer.get(), hc_baixo.bytes_C, ptr_pub, item.seq, &caixa, 3u);
        if (fk + 2u < FATIAS_K_HC_BAIXO_E3) {
          const uint32_t fk_prox = fk + 2u;
          etapa_xrt = "sync_A_prox_hc_baixo";
          sincronizar_a_host_only(*hc_baixo.A[fk_prox][item.slot].buffer, hc_baixo.bytes_A);
          etapa_xrt = "start_hc_baixo_prox";
          vincular_e_iniciar_hc(fk_prox);
        }
      }
    } catch (...) {
      const auto ex_cap = std::current_exception();
      for (uint32_t r = 0u; r < 4u; ++r) {
        if (mascara_runs_ativos & (1u << r)) {
          try { (void)hc_baixo.runs[r]->wait2(std::chrono::milliseconds(20000)); } catch (...) {}
        }
      }
      marcar_erro_hc_baixo(caixa, ex_cap, etapa_xrt, true, ert_lido);
    }
  }

  /** Sinaliza erro e desbloqueia todas as sequências coerentes em `shared_expert` e `moe_roteado`. */
  void desbloquear_todas_caixas_shared() noexcept {
    if (shared.caixas) {
      for (uint32_t s = 0; s < shared.slots_shared_ativos; ++s) {
        __atomic_store_n(&shared.caixas[s].ctas_preparo, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&shared.caixas[s].ctas_ponte, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&shared.caixas[s].ctas_consumo, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&shared.caixas[s].erro_npu, 1u, __ATOMIC_RELAXED);
        __atomic_store_n(&shared.caixas[s].seq_c_gu_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
        __atomic_store_n(&shared.caixas[s].seq_a_dn_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
        __atomic_store_n(&shared.caixas[s].seq_vram_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
      }
    }
    if (shared.caixas_roti) {
      for (uint32_t s = 0; s < shared.slots_roti_ativos; ++s) {
        __atomic_store_n(&shared.caixas_roti[s].ctas_preparo, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&shared.caixas_roti[s].ctas_ponte, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&shared.caixas_roti[s].ctas_desemp, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&shared.caixas_roti[s].erro_npu, 1u, __ATOMIC_RELAXED);
        __atomic_store_n(&shared.caixas_roti[s].seq_c_gu_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
        __atomic_store_n(&shared.caixas_roti[s].seq_a_dn_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
        __atomic_store_n(&shared.caixas_roti[s].seq_vram_pronto, ~uint64_t(0), __ATOMIC_RELEASE);
      }
    }
  }

  /** Registra um lançamento GPU da fase MoE E3 no fluxo do pipeline e grava `evento_uso_gpu` sem espera no host. */
  template <class Lancar>
  void registrar_lancamento_gpu_shared(hipStream_t fluxo, bool gravar_evento, Lancar &&lancar) {
    std::lock_guard<std::mutex> trava_fluxo(mutex_fluxo_shared_);
    if (geracao_lancada_shared_ > 0 && fluxo != ultimo_fluxo_shared_) {
      if (geracao_evento_shared_ == geracao_lancada_shared_ && shared.evento_uso_gpu) {
        verificar_orquestracao_HIP(hipStreamWaitEvent(fluxo, shared.evento_uso_gpu, 0));
      } else {
        verificar_orquestracao_HIP(hipStreamSynchronize(ultimo_fluxo_shared_));
      }
    }
    ++geracao_lancada_shared_;
    ultimo_fluxo_shared_ = fluxo;
    lancar();
    if (gravar_evento) {
      verificar_orquestracao_HIP(hipEventRecord(shared.evento_uso_gpu, fluxo));
      geracao_evento_shared_ = geracao_lancada_shared_;
    }
  }

  /** Registra falha na fase MoE E3, desbloqueia todas as caixas coerentes e marca retenção fatal quando ocorreu em XRT. */
  void marcar_erro_moe_camada(std::exception_ptr ex, const char *orig, bool fatal_xrt,
                              ert_cmd_state ert = ERT_CMD_STATE_NEW) noexcept {
    shared_abortado_.store(true, std::memory_order_release);
    if (fatal_xrt) {
      registrar_falha_fatal_shared(ex, orig, ert);
    } else if (ex) {
      try { std::rethrow_exception(ex); }
      catch (const std::exception &e) {
        std::fprintf(stderr, "FALHA-NAO-FATAL-E3 origem=%s erro=\"%s\"\n", orig ? orig : "moe", e.what());
        std::fflush(stderr);
      } catch (...) {}
    }
    {
      std::lock_guard<std::mutex> trava(mutex_trabalhador);
      if (!falha_shared_) falha_shared_ = ex;
    }
    desbloquear_todas_caixas_shared();
  }

  /**
   * Drena em pipeline 2-profundo `GU-first` (`runs[0..1]`) toda a onda MoE (`GU -> ponte_swiglu_persistente_E3`
   * co-residente em `fluxo` -> `seq_a_dn_pronto -> DN -> seq_vram_pronto`), mantendo 0 leituras CPU em BOs `host_only`.
   */
  void drenar_fila_moe_unificada_pipeline(ItemFilaMoECamadaE3 item, bool primeiro_a0_sinc = false) noexcept {
    const uint32_t n_sh = item.num_macro_shared;
    const uint32_t n_rt = item.num_lotes_roti;
    const uint32_t total_jobs = n_sh + n_rt;
    if (total_jobs == 0u) return;
    const size_t teto_jobs = size_t(shared.slots_shared_ativos) + size_t(shared.slots_roti_ativos);
    if (total_jobs > teto_jobs || total_jobs > ProgramaSharedExpertE3::MAX_JOBS_MOE_CAMADA ||
        n_rt > shared.slots_roti_ativos ||
        (n_rt > 0u && ((item.m_tile_roti != 256u && item.m_tile_roti != 512u) ||
                       item.m_tile_roti > shared.m_max_roti_ativo))) {
      marcar_erro_moe_camada(
          std::make_exception_ptr(std::out_of_range("MoE E3 layer jobs or m_tile_roti exceed ring capacity")),
          "overflow_jobs_moe", false);
      return;
    }

    auto indice_forma_sh = [](uint32_t linhas) -> uint32_t {
      return (linhas == 8192u) ? 2u : ((linhas == 4096u) ? 1u : 0u);
    };
    const uint32_t idx_rt_forma = (item.m_tile_roti == 256u) ? 0u : 1u;
    const uint32_t linhas_lote_rt = GRUPOS_MOE_ROTEADO_E3 * item.m_tile_roti;
    const size_t bytes_a_gu_rt = size_t(linhas_lote_rt) * size_t(K_SHARED_GU_E3 / 8) * 9u;
    const size_t bytes_c_gu_rt = size_t(linhas_lote_rt) * size_t(N_SHARED_GU_E3) * 2u;
    const size_t bytes_a_dn_rt = size_t(linhas_lote_rt) * size_t(K_SHARED_DN_E3 / 8) * 9u;
    const size_t bytes_c_dn_rt = size_t(linhas_lote_rt) * size_t(N_SHARED_DN_E3) * 2u;

    const char *etapa_inl = "wait_a_gu_moe";
    ert_cmd_state ert_inl = ERT_CMD_STATE_NEW;
    uint32_t masc_inl = 0u;

    struct VooMoENPU {
      uint32_t j = 0u;
      uint32_t r_idx = 0u;
      bool eh_dn = false;
    };

    // 0 = pendente GU, 1 = GU em voo, 2 = aguardando seq_a_dn_pronto, 3 = DN em voo, 4 = concluído
    uint8_t estado_job[ProgramaSharedExpertE3::MAX_JOBS_MOE_CAMADA]{};

    auto job_gu_pronto_sem_espera = [&](uint32_t j) noexcept -> bool {
      if (j < n_sh) {
        const auto &m = item.macros_shared[j];
        const auto &cx = shared.caixas[m.slot];
        if (__atomic_load_n(&cx.erro_preparo, __ATOMIC_RELAXED) != 0u) return true;
        if (__atomic_load_n(&cx.seq_a_pronto, __ATOMIC_ACQUIRE) < m.seq) return false;
        return m.seq <= shared.slots_shared_ativos ||
               __atomic_load_n(&cx.seq_slot_livre, __ATOMIC_ACQUIRE) >= m.seq - shared.slots_shared_ativos;
      }
      const uint32_t b = j - n_sh;
      const uint64_t seq_b = item.seq_base_roti + uint64_t(b);
      const uint32_t sl = static_cast<uint32_t>((seq_b - 1ull) % shared.slots_roti_ativos);
      const auto &cx = shared.caixas_roti[sl];
      if (__atomic_load_n(&cx.erro_preparo, __ATOMIC_RELAXED) != 0u) return true;
      if (__atomic_load_n(&cx.seq_ab_pronto, __ATOMIC_ACQUIRE) < seq_b) return false;
      return seq_b <= shared.slots_roti_ativos ||
             __atomic_load_n(&cx.seq_slot_livre, __ATOMIC_ACQUIRE) >= seq_b - shared.slots_roti_ativos;
    };

    auto job_dn_pronto_sem_espera = [&](uint32_t j) noexcept -> bool {
      if (j < n_sh) {
        const auto &m = item.macros_shared[j];
        const auto &cx = shared.caixas[m.slot];
        if (__atomic_load_n(&cx.erro_preparo, __ATOMIC_RELAXED) != 0u) return true;
        const uint64_t lido = __atomic_load_n(&cx.seq_a_dn_pronto, __ATOMIC_ACQUIRE);
        return lido >= m.seq || lido == ~uint64_t(0);
      }
      const uint32_t b = j - n_sh;
      const uint64_t seq_b = item.seq_base_roti + uint64_t(b);
      const uint32_t sl = static_cast<uint32_t>((seq_b - 1ull) % shared.slots_roti_ativos);
      const auto &cx = shared.caixas_roti[sl];
      if (__atomic_load_n(&cx.erro_preparo, __ATOMIC_RELAXED) != 0u) return true;
      const uint64_t lido = __atomic_load_n(&cx.seq_a_dn_pronto, __ATOMIC_ACQUIRE);
      return lido >= seq_b || lido == ~uint64_t(0);
    };

    auto iniciar_gu_job = [&](uint32_t j, uint32_t r_idx, bool a_ja_sinc) -> bool {
      auto &cmd = *shared.runs[r_idx];
      if (j < n_sh) {
        const auto &m = item.macros_shared[j];
        auto &cx = shared.caixas[m.slot];
        if (__atomic_load_n(&cx.erro_preparo, __ATOMIC_RELAXED) != 0u) {
          etapa_inl = "erro_preparo_shared";
          throw std::runtime_error("E3 shared_expert GPU input quantization failed");
        }
        const uint32_t mult = m.linhas / uint32_t(LINHAS_BLOCO_E3);
        if (!a_ja_sinc) {
          etapa_inl = "sync_A_gu_shared";
          sincronizar_a_host_only(*shared.A_gu[m.slot].buffer, mult * shared.bytes_A_gu_2k);
        }
        const uint32_t fi = indice_forma_sh(m.linhas);
        auto &bo_a = *shared.A_gu[m.slot].buffer;
        cmd.set_arg(1, *shared.inst_sh_gu[fi]);
        cmd.set_arg(2, shared.ninstr_sh_gu[fi]);
        cmd.set_arg(3, bo_a);
        cmd.set_arg(4, *shared.B_gu[m.camada].buffer);
        cmd.set_arg(5, *shared.C_gu[m.slot].buffer);
        if (shared.quantidade_argumentos == 8u) {
          cmd.set_arg(6, bo_a);
          cmd.set_arg(7, bo_a);
        }
        etapa_inl = "start_moe_gu";
        cmd.start();
        masc_inl |= (1u << r_idx);
        return true;
      }

      const uint32_t b = j - n_sh;
      const uint64_t seq_b = item.seq_base_roti + uint64_t(b);
      const uint32_t sl = static_cast<uint32_t>((seq_b - 1ull) % shared.slots_roti_ativos);
      auto &cx = shared.caixas_roti[sl];
      if (__atomic_load_n(&cx.erro_preparo, __ATOMIC_RELAXED) != 0u) {
        etapa_inl = "erro_preparo_roti";
        throw std::runtime_error("E3 routed MoE GPU input quantization failed");
      }
      if (__atomic_load_n(&cx.lote_vazio, __ATOMIC_ACQUIRE) != 0u) {
        __atomic_store_n(&cx.seq_vram_pronto, seq_b, __ATOMIC_RELEASE);
        return false;
      }
      etapa_inl = "sync_A_gu_roti";
      sincronizar_a_host_only(*shared.A_roti_gu[sl].buffer, bytes_a_gu_rt);

      auto &bo_inst = *shared.inst_roti_gu[idx_rt_forma][r_idx];
      etapa_inl = "sync_inst_moe_gu";
      aplicar_patches_b_moe_E3(bo_inst.map<uint32_t *>(), shared.patches_roti_gu[idx_rt_forma],
                               cx.idx_pool_slot, shared.bytes_B_gu, shared.e_cache_roti_ativo);
      bo_inst.sync(XCL_BO_SYNC_BO_TO_DEVICE, bo_inst.size(), 0);
      if (item.camada >= shared.B_pool_gu.size() || !shared.B_pool_gu[item.camada]) {
        etapa_inl = "b_pool_gu_ausente";
        throw std::logic_error("E3 routed MoE B_pool_gu not mounted for layer");
      }
      auto &bo_a = *shared.A_roti_gu[sl].buffer;
      cmd.set_arg(1, bo_inst);
      cmd.set_arg(2, shared.ninstr_roti_gu[idx_rt_forma]);
      cmd.set_arg(3, bo_a);
      cmd.set_arg(4, *shared.B_pool_gu[item.camada]);
      cmd.set_arg(5, *shared.C_roti_gu[sl].buffer);
      if (shared.quantidade_argumentos == 8u) {
        cmd.set_arg(6, bo_a);
        cmd.set_arg(7, bo_a);
      }
      etapa_inl = "start_moe_gu";
      cmd.start();
      masc_inl |= (1u << r_idx);
      return true;
    };

    auto iniciar_dn_job = [&](uint32_t j, uint32_t r_idx) {
      auto &cmd = *shared.runs[r_idx];
      if (j < n_sh) {
        const auto &m = item.macros_shared[j];
        auto &cx = shared.caixas[m.slot];
        if (__atomic_load_n(&cx.erro_preparo, __ATOMIC_RELAXED) != 0u ||
            __atomic_load_n(&cx.seq_a_dn_pronto, __ATOMIC_ACQUIRE) == ~uint64_t(0)) {
          etapa_inl = "erro_ponte_gpu_shared";
          throw std::runtime_error("E3 shared_expert GPU SwiGLU bridge failed");
        }
        const uint32_t mult = m.linhas / uint32_t(LINHAS_BLOCO_E3);
        etapa_inl = "sync_A_dn_shared";
        shared.A_dn[m.slot].buffer->sync(XCL_BO_SYNC_BO_TO_DEVICE, mult * shared.bytes_A_dn_2k, 0);
        const uint32_t fi = indice_forma_sh(m.linhas);
        auto &bo_a = *shared.A_dn[m.slot].buffer;
        cmd.set_arg(1, *shared.inst_sh_dn[fi]);
        cmd.set_arg(2, shared.ninstr_sh_dn[fi]);
        cmd.set_arg(3, bo_a);
        cmd.set_arg(4, *shared.B_dn[m.camada].buffer);
        cmd.set_arg(5, *shared.C_dn[m.slot].buffer);
        if (shared.quantidade_argumentos == 8u) {
          cmd.set_arg(6, bo_a);
          cmd.set_arg(7, bo_a);
        }
        etapa_inl = "start_moe_dn";
        cmd.start();
        masc_inl |= (1u << r_idx);
        return;
      }
      const uint32_t b = j - n_sh;
      const uint64_t seq_b = item.seq_base_roti + uint64_t(b);
      const uint32_t sl = static_cast<uint32_t>((seq_b - 1ull) % shared.slots_roti_ativos);
      auto &cx = shared.caixas_roti[sl];
      if (__atomic_load_n(&cx.erro_preparo, __ATOMIC_RELAXED) != 0u ||
          __atomic_load_n(&cx.seq_a_dn_pronto, __ATOMIC_ACQUIRE) == ~uint64_t(0)) {
        etapa_inl = "erro_ponte_gpu_roti";
        throw std::runtime_error("E3 routed MoE GPU SwiGLU bridge failed");
      }
      etapa_inl = "sync_A_dn_roti";
      shared.A_roti_dn[sl].buffer->sync(XCL_BO_SYNC_BO_TO_DEVICE, bytes_a_dn_rt, 0);
      auto &bo_inst = *shared.inst_roti_dn[idx_rt_forma][r_idx];
      etapa_inl = "sync_inst_moe_dn";
      aplicar_patches_b_moe_E3(bo_inst.map<uint32_t *>(), shared.patches_roti_dn[idx_rt_forma],
                               cx.idx_pool_slot, shared.bytes_B_dn, shared.e_cache_roti_ativo);
      bo_inst.sync(XCL_BO_SYNC_BO_TO_DEVICE, bo_inst.size(), 0);
      if (item.camada >= shared.B_pool_dn.size() || !shared.B_pool_dn[item.camada]) {
        etapa_inl = "b_pool_dn_ausente";
        throw std::logic_error("E3 routed MoE B_pool_dn not mounted for layer");
      }
      auto &bo_a = *shared.A_roti_dn[sl].buffer;
      cmd.set_arg(1, bo_inst);
      cmd.set_arg(2, shared.ninstr_roti_dn[idx_rt_forma]);
      cmd.set_arg(3, bo_a);
      cmd.set_arg(4, *shared.B_pool_dn[item.camada]);
      cmd.set_arg(5, *shared.C_roti_dn[sl].buffer);
      if (shared.quantidade_argumentos == 8u) {
        cmd.set_arg(6, bo_a);
        cmd.set_arg(7, bo_a);
      }
      etapa_inl = "start_moe_dn";
      cmd.start();
      masc_inl |= (1u << r_idx);
    };

    auto buscar_dn_pronto = [&](uint32_t limite) noexcept -> int32_t {
      for (uint32_t jd = 0u; jd < limite; ++jd) {
        if (estado_job[jd] == 2u && job_dn_pronto_sem_espera(jd)) return static_cast<int32_t>(jd);
      }
      return -1;
    };

    auto tem_dn_aguardando_ponte = [&](uint32_t limite) noexcept -> bool {
      for (uint32_t jd = 0u; jd < limite; ++jd) {
        if (estado_job[jd] == 2u) return true;
      }
      return false;
    };

    try {
      fixar_dispositivo_HIP();
      VooMoENPU voos[2]{};
      uint32_t n_voos = 0u;
      uint32_t r_cursor = 0u;
      uint32_t j_gu_prox = 0u;
      uint32_t n_concluidos = 0u;
      bool usar_a0_sinc = primeiro_a0_sinc;

      while (n_concluidos < total_jobs) {
        if (shared_abortado_.load(std::memory_order_acquire)) {
          bool drenagem_aborto_falhou = false;
          ert_cmd_state ert_aborto = ERT_CMD_STATE_NEW;
          for (uint32_t r = 0u; r < 2u; ++r) {
            if (masc_inl & (1u << r)) {
              try {
                const auto st_ab = shared.runs[r]->wait2(std::chrono::milliseconds(20000));
                if (st_ab == std::cv_status::timeout) {
                  drenagem_aborto_falhou = true;
                } else {
                  const auto st_ert = shared.runs[r]->state();
                  if (st_ert != ERT_CMD_STATE_COMPLETED) {
                    drenagem_aborto_falhou = true;
                    ert_aborto = st_ert;
                  }
                }
              } catch (...) {
                drenagem_aborto_falhou = true;
              }
            }
          }
          masc_inl = 0u;
          shared.ponte_cpu.drenar_e_limpar();
          if (drenagem_aborto_falhou) {
            registrar_falha_fatal_shared(
                std::make_exception_ptr(std::runtime_error("E3 MoE abort drain wait2 timeout or non-COMPLETED")),
                "abort_wait2_moe", ert_aborto);
          }
          desbloquear_todas_caixas_shared();
          return;
        }

        auto tentar_preencher_voos = [&]() -> bool {
          bool lancou = false;
          while (n_voos < 2u) {
            if (j_gu_prox < total_jobs && job_gu_pronto_sem_espera(j_gu_prox)) {
              const uint32_t jg = j_gu_prox++;
              const bool a0 = (jg == 0u && usar_a0_sinc);
              usar_a0_sinc = false;
              if (iniciar_gu_job(jg, r_cursor, a0)) {
                estado_job[jg] = 1u;
                voos[n_voos++] = {jg, r_cursor, false};
                r_cursor ^= 1u;
                lancou = true;
              } else {
                estado_job[jg] = 4u;
                ++n_concluidos;
              }
              continue;
            }
            const int32_t jd = buscar_dn_pronto(j_gu_prox);
            if (jd >= 0) {
              const uint32_t ujd = static_cast<uint32_t>(jd);
              iniciar_dn_job(ujd, r_cursor);
              estado_job[ujd] = 3u;
              voos[n_voos++] = {ujd, r_cursor, true};
              r_cursor ^= 1u;
              lancou = true;
              continue;
            }
            break;
          }
          return lancou;
        };

        (void)tentar_preencher_voos();
        if (n_concluidos >= total_jobs) break;

        if (n_voos == 0u) {
          auto t_w0 = std::chrono::steady_clock::now();
          while (!tentar_preencher_voos() && n_concluidos < total_jobs) {
            if (shared_abortado_.load(std::memory_order_acquire)) break;
            if (!sonda_dn_moe_em_espera_) {
              std::optional<ItemZeroDrainE3> sub_item;
              {
                std::lock_guard<std::mutex> trava(mutex_trabalhador);
                const bool zd_ok = frente_zero_drain_pronta_sem_trava() &&
                                   (fila_zero_drain_.front().tipo != TipoItemZeroDrainE3::MOE_GU);
                const bool saida_ok = zd_ok && (fila_zero_drain_.front().tipo == TipoItemZeroDrainE3::SAIDA_DENSA);
                const bool hc_ok = !saida_ok && frente_hc_urgente_pronta_sem_trava();
                const bool usar_zd_sub = !hc_ok && zd_ok;
                if (hc_ok || usar_zd_sub) {
                  auto &fila_sub = hc_ok ? fila_hc_urgente_ : fila_zero_drain_;
                  sub_item = fila_sub.front();
                  fila_sub.pop_front();
                }
              }
              if (sub_item) {
                struct GuardaSondaMoE {
                  std::function<bool()> &alvo;
                  ~GuardaSondaMoE() { alvo = nullptr; }
                } guarda_sonda{sonda_dn_moe_em_espera_};
                sonda_dn_moe_em_espera_ = [&]() noexcept -> bool {
                  if (shared_abortado_.load(std::memory_order_acquire)) return true;
                  if (j_gu_prox < total_jobs && job_gu_pronto_sem_espera(j_gu_prox)) return true;
                  return buscar_dn_pronto(j_gu_prox) >= 0;
                };
                switch (sub_item->tipo) {
                  case TipoItemZeroDrainE3::ENTRADA_LOOKAHEAD:
                    drenar_fila_lookahead_denso_pipeline(sub_item->entrada, sub_item->a0_ja_sincronizado);
                    break;
                  case TipoItemZeroDrainE3::SAIDA_DENSA:
                    drenar_fila_saida_densa_pipeline(sub_item->saida, sub_item->a0_ja_sincronizado);
                    break;
                  case TipoItemZeroDrainE3::HC_BAIXO:
                    drenar_fila_hc_baixo_pipeline(sub_item->hc);
                    break;
                  case TipoItemZeroDrainE3::MOE_GU:
                    break;
                }
                t_w0 = std::chrono::steady_clock::now();
                continue;
              }
            }
            if (std::chrono::steady_clock::now() - t_w0 > std::chrono::milliseconds(20000)) {
              etapa_inl = "timeout_moe_gpu_signal";
              throw std::runtime_error("E3 MoE host timeout waiting for GPU A_gu or A_dn signal");
            }
            _mm_pause();
          }
          if (n_voos == 0u) continue;
        } else if (n_voos == 1u && (j_gu_prox < total_jobs || tem_dn_aguardando_ponte(j_gu_prox))) {
          const auto prazo_sp = (j_gu_prox < total_jobs)
              ? std::chrono::microseconds(450)
              : std::chrono::microseconds(320);
          const auto t_sp = std::chrono::steady_clock::now();
          while (n_voos < 2u && std::chrono::steady_clock::now() - t_sp < prazo_sp) {
            if (shared_abortado_.load(std::memory_order_acquire)) break;
            if (tentar_preencher_voos()) break;
            _mm_pause();
          }
        }

        if (n_voos == 1u && voos[0].eh_dn && n_concluidos + 1u == total_jobs) {
          presincronizar_frente_proxima_fase_se_pronta();
        }

        const VooMoENPU atual = voos[0];
        voos[0] = voos[1];
        --n_voos;

        auto &cmd = *shared.runs[atual.r_idx];
        etapa_inl = atual.eh_dn ? "wait2_moe_dn" : "wait2_moe_gu";
        const auto st = cmd.wait2(std::chrono::milliseconds(20000));
        masc_inl &= ~(1u << atual.r_idx);
        if (st == std::cv_status::timeout)
          throw std::runtime_error("E3 MoE inline wait2 timeout");
        ert_inl = cmd.state();
        if (ert_inl != ERT_CMD_STATE_COMPLETED)
          throw std::runtime_error("E3 MoE inline finished without COMPLETED (ERT=" +
                                   std::to_string(static_cast<int>(ert_inl)) + ")");

        if (atual.eh_dn) {
          etapa_inl = "sync_C_dn_moe";
          if (atual.j < n_sh) {
            const auto &m = item.macros_shared[atual.j];
            const uint32_t mult = m.linhas / uint32_t(LINHAS_BLOCO_E3);
            enfileirar_sync_c(shared.C_dn[m.slot].buffer.get(), mult * shared.bytes_C_dn_2k,
                              &shared.caixas[m.slot].seq_vram_pronto, m.seq, nullptr, 2u);
          } else {
            const uint32_t b = atual.j - n_sh;
            const uint64_t seq_b = item.seq_base_roti + uint64_t(b);
            const uint32_t sl = static_cast<uint32_t>((seq_b - 1ull) % shared.slots_roti_ativos);
            enfileirar_sync_c(shared.C_roti_dn[sl].buffer.get(), bytes_c_dn_rt,
                              &shared.caixas_roti[sl].seq_vram_pronto, seq_b, nullptr, 2u);
          }
          estado_job[atual.j] = 4u;
          ++n_concluidos;
        } else {
          etapa_inl = "sync_C_gu_moe";
          if (atual.j < n_sh) {
            const auto &m = item.macros_shared[atual.j];
            const uint32_t mult = m.linhas / uint32_t(LINHAS_BLOCO_E3);
            shared.C_gu[m.slot].buffer->sync(XCL_BO_SYNC_BO_FROM_DEVICE, mult * shared.bytes_C_gu_2k, 0);
            __atomic_store_n(&shared.caixas[m.slot].seq_c_gu_pronto, m.seq, __ATOMIC_RELEASE);
            const float *esc_g =
                (m.camada < shared.esc_sh_gate_host.size() && !shared.esc_sh_gate_host[m.camada].empty())
                    ? shared.esc_sh_gate_host[m.camada].data()
                    : nullptr;
            const float *esc_u =
                (m.camada < shared.esc_sh_up_host.size() && !shared.esc_sh_up_host[m.camada].empty())
                    ? shared.esc_sh_up_host[m.camada].data()
                    : nullptr;
            shared.ponte_cpu.submeter_shared(
                static_cast<const uint16_t *>(shared.C_gu[m.slot].host),
                static_cast<uint8_t *>(shared.A_dn[m.slot].host),
                m.linhas, &shared.caixas[m.slot].erro_preparo,
                &shared.caixas[m.slot].seq_a_dn_pronto, m.seq, esc_g, esc_u);
          } else {
            const uint32_t b = atual.j - n_sh;
            const uint64_t seq_b = item.seq_base_roti + uint64_t(b);
            const uint32_t sl = static_cast<uint32_t>((seq_b - 1ull) % shared.slots_roti_ativos);
            auto &cx_rt = shared.caixas_roti[sl];
            shared.C_roti_gu[sl].buffer->sync(XCL_BO_SYNC_BO_FROM_DEVICE, bytes_c_gu_rt, 0);
            __atomic_store_n(&cx_rt.seq_c_gu_pronto, seq_b, __ATOMIC_RELEASE);
            shared.ponte_cpu.submeter_roti(
                static_cast<const uint16_t *>(shared.C_roti_gu[sl].host),
                static_cast<uint8_t *>(shared.A_roti_dn[sl].host),
                item.m_tile_roti, cx_rt.qtd_slot,
                &cx_rt.erro_preparo, &cx_rt.seq_a_dn_pronto, seq_b);
          }
          estado_job[atual.j] = 2u;
        }
      }
      return;
    } catch (...) {
      const auto ex_inl = std::current_exception();
      shared.ponte_cpu.drenar_e_limpar();
      bool drenagem_falhou = false;
      for (uint32_t r = 0u; r < 2u; ++r) {
        if (masc_inl & (1u << r)) {
          try {
            const auto st_dr = shared.runs[r]->wait2(std::chrono::milliseconds(20000));
            if (st_dr == std::cv_status::timeout || shared.runs[r]->state() != ERT_CMD_STATE_COMPLETED) {
              drenagem_falhou = true;
            }
          } catch (...) {
            drenagem_falhou = true;
          }
        }
      }
      const bool fatal_xrt = drenagem_falhou ||
                             (std::strncmp(etapa_inl, "sync_", 5) == 0 ||
                              std::strncmp(etapa_inl, "start_", 6) == 0 ||
                              std::strncmp(etapa_inl, "wait2_", 6) == 0);
      marcar_erro_moe_camada(ex_inl, etapa_inl, fatal_xrt, ert_inl);
      return;
    }
  }

  /** Laço do trabalhador dedicado: atende operações densas bloqueantes ou as filas zero-drain (`MOE_GU > HC_BAIXO > FIFO`). */
  void laco_trabalhador() noexcept {
    std::unique_lock<std::mutex> trava(mutex_trabalhador);
    for (;;) {
      sinal_trabalhador.wait(trava, [this] {
        return tarefa_pronta || !fila_zero_drain_.empty() || !fila_moe_urgente_.empty() ||
               !fila_hc_urgente_.empty() || parar_trabalhador;
      });
      if (tarefa_pronta) {
        auto atual = std::move(tarefa);
        tarefa_pronta = false;
        trava.unlock();
        const auto estado_tarefa = atual();
        trava.lock();
        resultado_tarefa = estado_tarefa;
        tarefa_concluida = true;
        sinal_trabalhador.notify_all();
        continue;
      }
      const bool usar_urg = frente_moe_urgente_pronta_sem_trava();
      const bool zd_pronta = !usar_urg && frente_zero_drain_pronta_sem_trava();
      const bool saida_urg = zd_pronta && (fila_zero_drain_.front().tipo == TipoItemZeroDrainE3::SAIDA_DENSA);
      const bool usar_hc = !usar_urg && !saida_urg && frente_hc_urgente_pronta_sem_trava();
      const bool usar_zd = !usar_urg && !usar_hc && zd_pronta;
      if (usar_urg || usar_hc || usar_zd) {
        auto &fila_alvo = usar_urg ? fila_moe_urgente_ : (usar_hc ? fila_hc_urgente_ : fila_zero_drain_);
        const ItemZeroDrainE3 item = fila_alvo.front();
        fila_alvo.pop_front();
        zero_drain_em_execucao_ = true;
        trava.unlock();
        switch (item.tipo) {
          case TipoItemZeroDrainE3::ENTRADA_LOOKAHEAD:
            drenar_fila_lookahead_denso_pipeline(item.entrada, item.a0_ja_sincronizado);
            break;
          case TipoItemZeroDrainE3::SAIDA_DENSA:
            drenar_fila_saida_densa_pipeline(item.saida, item.a0_ja_sincronizado);
            break;
          case TipoItemZeroDrainE3::MOE_GU:
            drenar_fila_moe_unificada_pipeline(item.moe, item.a0_ja_sincronizado);
            break;
          case TipoItemZeroDrainE3::HC_BAIXO:
            drenar_fila_hc_baixo_pipeline(item.hc);
            break;
        }
        trava.lock();
        zero_drain_em_execucao_ = false;
        if (fila_zero_drain_.empty() && fila_moe_urgente_.empty() && fila_hc_urgente_.empty())
          sinal_trabalhador.notify_all();
        continue;
      }
      if (!fila_zero_drain_.empty() || !fila_moe_urgente_.empty() || !fila_hc_urgente_.empty()) {
        zero_drain_em_execucao_ = true;
        const auto t_esp0 = std::chrono::steady_clock::now();
        bool desbloqueou = false;
        trava.unlock();
        while (std::chrono::steady_clock::now() - t_esp0 <= std::chrono::milliseconds(20000)) {
          for (int sp = 0; sp < 32; ++sp) _mm_pause();
          std::lock_guard<std::mutex> lk_poll(mutex_trabalhador);
          if (tarefa_pronta || parar_trabalhador ||
              (fila_zero_drain_.empty() && fila_moe_urgente_.empty() && fila_hc_urgente_.empty()) ||
              frente_moe_urgente_pronta_sem_trava() ||
              frente_hc_urgente_pronta_sem_trava() ||
              frente_zero_drain_pronta_sem_trava()) {
            desbloqueou = true;
            break;
          }
        }
        trava.lock();
        if (desbloqueou || tarefa_pronta || parar_trabalhador ||
            (fila_zero_drain_.empty() && fila_moe_urgente_.empty() && fila_hc_urgente_.empty()) ||
            frente_moe_urgente_pronta_sem_trava() ||
            frente_hc_urgente_pronta_sem_trava() ||
            frente_zero_drain_pronta_sem_trava()) {
          zero_drain_em_execucao_ = false;
          if (fila_zero_drain_.empty() && fila_moe_urgente_.empty() && fila_hc_urgente_.empty())
            sinal_trabalhador.notify_all();
          continue;
        }
        auto &fila_to = !fila_zero_drain_.empty()
            ? fila_zero_drain_
            : (!fila_hc_urgente_.empty() ? fila_hc_urgente_ : fila_moe_urgente_);
        const ItemZeroDrainE3 item_to = fila_to.front();
        fila_to.pop_front();
        trava.unlock();
        switch (item_to.tipo) {
          case TipoItemZeroDrainE3::ENTRADA_LOOKAHEAD:
            drenar_fila_lookahead_denso_pipeline(item_to.entrada, item_to.a0_ja_sincronizado);
            break;
          case TipoItemZeroDrainE3::SAIDA_DENSA:
            drenar_fila_saida_densa_pipeline(item_to.saida, item_to.a0_ja_sincronizado);
            break;
          case TipoItemZeroDrainE3::MOE_GU:
            drenar_fila_moe_unificada_pipeline(item_to.moe, item_to.a0_ja_sincronizado);
            break;
          case TipoItemZeroDrainE3::HC_BAIXO:
            drenar_fila_hc_baixo_pipeline(item_to.hc);
            break;
        }
        trava.lock();
        zero_drain_em_execucao_ = false;
        if (fila_zero_drain_.empty() && fila_moe_urgente_.empty() && fila_hc_urgente_.empty())
          sinal_trabalhador.notify_all();
        continue;
      }
      if (parar_trabalhador) return;
    }
  }

public:
  /** Entrega uma operação ao trabalhador depois de gravar a entrada no despachante. */
  EstadoOperacaoE3 entregar_trabalhador(hipStream_t fluxo_pipeline, std::function<EstadoOperacaoE3()> operacao) {
    std::lock_guard<std::mutex> trava(mutex_trabalhador);
    if (!trabalhador.joinable() || tarefa_pronta || tarefa_ocupada || !fila_zero_drain_.empty() ||
        !fila_moe_urgente_.empty() || !fila_hc_urgente_.empty() || zero_drain_em_execucao_)
      throw std::logic_error("E3 worker missing or with operation not awaited");
    if (!gravar_entrada(fluxo_pipeline)) return obter_estado();
    tarefa = std::move(operacao);
    tarefa_pronta = tarefa_ocupada = true;
    tarefa_concluida = false;
    sinal_trabalhador.notify_all();
    return EstadoOperacaoE3::SUBMETENDO;
  }

  /** Cria capacidade manual multi-camada com suporte opcional a `lookahead`, `out_proj/o_proj`, `hc_baixo`, `shared_expert` e `moe_roteado`. */
  static SessaoE3 *criar(std::filesystem::path pasta, std::vector<EntradaCamadaBMontagemE3> camadas,
      std::shared_ptr<const AdmissaoNormalEntradaE3> permissao,
      std::vector<EntradaCamadaSharedMontagemE3> camadas_shared = {},
      ModoLookaheadDensoE3 modo_lookahead = ModoLookaheadDensoE3::DESLIGADO,
      std::vector<EntradaCamadaLookaheadDensoMontagemE3> camadas_lookahead = {},
      ModoSaidaDensaE3 modo_saida = ModoSaidaDensaE3::DESLIGADO,
      std::vector<EntradaCamadaSaidaDensaMontagemE3> camadas_saida = {},
      bool habilitar_shared = false,
      int32_t lotes_moe_roti = 0,
      std::vector<EntradaCamadaHCBaixoMontagemE3> camadas_hc = {},
      bool habilitar_hc_baixo = false) {
    exigir_admissao_normal_E3(permissao.get());
    return new SessaoE3(std::move(pasta), std::move(camadas), std::move(camadas_shared), std::move(permissao),
                        modo_lookahead, std::move(camadas_lookahead), modo_saida, std::move(camadas_saida),
                        habilitar_shared, lotes_moe_roti, std::move(camadas_hc), habilitar_hc_baixo);
  }

  /** Compatibilidade para criação com apenas a camada 0. */
  static SessaoE3 *criar(std::filesystem::path pasta, const int8_t *peso,
      std::shared_ptr<const AdmissaoNormalEntradaE3> permissao) {
    return criar(std::move(pasta), std::vector<EntradaCamadaBMontagemE3>{{0u, peso, nullptr}}, std::move(permissao));
  }

  /** Monta UMA vez device, artefato, xclbin, contexto, instruções, BOs e a transferência/preparo de B de todas as camadas cedidas. */
  EstadoOperacaoE3 montar() noexcept {
    return executar_escopo(true, {}, [&] {
      (void)obter_admissao_normal();
      const bool precisa_urtp = (!camadas_shared_B.empty() && (habilitar_shared_cfg_ || lotes_moe_roti_cfg_ != 0)) ||
          (!camadas_saida_B.empty() && modo_saida_cfg_ != ModoSaidaDensaE3::DESLIGADO) ||
          (!camadas_hc_baixo_B.empty() && habilitar_hc_baixo_cfg_) ||
          ((propriedades_modelo::ENTRADAS_MXFP4 || TEM_FATIA3_QSA_SELETIVO_E3) && !camadas_lookahead_B.empty() &&
           modo_lookahead_cfg_ != ModoLookaheadDensoE3::DESLIGADO);
      const auto nome_ent = precisa_urtp ? nome_metadados_entrada_urtp_E3() : nome_metadados_entrada_E3();
      auto artefato = carregar_artefato_E3(diretorio / nome_ent);
      exigir_forma_entrada_E3(artefato.forma);
      verificar_orquestracao_HIP(hipGetDevice(&dispositivo_HIP));
      orcamento_bo_ = calcular_orcamento_bo_E3(dispositivo_HIP);
      dispositivo = std::make_unique<xrt::device>(0);
      if (lotes_moe_roti_cfg_ != -2 && !deve_pular_turbo_energia_E3()) {
        exigir_energia_maxima_E3(*dispositivo);
      }
      montar_controle();
      denso.base = std::make_unique<ProgramaCarregado>(std::move(artefato));
      denso.base->montar(*dispositivo, *this);
      denso.montar(*dispositivo, *this, camadas_B);
      const auto &forma = denso.base->artefato.forma;
      const size_t bytes_B = static_cast<size_t>(forma.colunas) * forma.reducao / 8 * 9;
      constexpr size_t LOTE_EFEMERO_DENSO_B = 8u;
      for (size_t ini = 0; ini < camadas_B.size(); ini += LOTE_EFEMERO_DENSO_B) {
        const size_t fim = std::min(camadas_B.size(), ini + LOTE_EFEMERO_DENSO_B);
        std::array<megakernel::host_win::RegistroEfemeroCoarseNPU, LOTE_EFEMERO_DENSO_B> regs_b{};
        bool lancou_gpu = false;
        for (size_t s = ini; s < fim; ++s) {
          const auto &ent = camadas_B[s];
          if (!ent.peso_b_preformatado) {
            regs_b[s - ini] = denso.B[s].registrar_coarse_efemero_gpu("ProgramaDensoE3::B");
            if (!lancou_gpu) {
              iniciar_GPU(0);
              lancou_gpu = true;
            }
            hipLaunchKernelGGL(preparar_B_denso_W8_E3, dim3(256), dim3(256), 0, obter_fluxo(0),
                               ent.peso_int8, static_cast<uint8_t *>(regs_b[s - ini].ptr_gpu()),
                               uint32_t(DESL_CANAL_NPU_E3), forma, 0u,
                               ent.bytes_int8_p6b, ent.passo_linha_int8);
            verificar_orquestracao_HIP(hipGetLastError());
          }
        }
        if (lancou_gpu) {
          comprovar_fluxo0_montagem();
        }
        for (size_t s = ini; s < fim; ++s) {
          const auto &ent = camadas_B[s];
          if (ent.peso_b_preformatado) {
            verificar_orquestracao_HIP(
                hipMemcpy(denso.B[s].host, ent.peso_b_preformatado, bytes_B, hipMemcpyDeviceToHost));
          } else {
            regs_b[s - ini].desregistrar("ProgramaDensoE3::B");
          }
          denso.B[s].sincronizar_para_npu(*this);
          const bool emitir = (s == 0) || (s + 1 == camadas_B.size());
          obter_controle_B_unico().registrar_camada(ent.camada, ent.peso_int8, bytes_B, emitir);
        }
      }
      if (!camadas_lookahead_B.empty() && modo_lookahead_cfg_ != ModoLookaheadDensoE3::DESLIGADO) {
        lookahead_denso.montar(*dispositivo, diretorio, *denso.base, *this, dispositivo_HIP, modo_lookahead_cfg_,
                               camadas_lookahead_B, orcamento_bo_.slots_lookahead, &denso, &camadas_B);
      }
      if (!camadas_saida_B.empty() && modo_saida_cfg_ != ModoSaidaDensaE3::DESLIGADO) {
        saida_densa.montar(*dispositivo, *denso.base, *this, dispositivo_HIP, diretorio, modo_saida_cfg_,
                           camadas_saida_B, orcamento_bo_.slots_saida);
      }
      if (!camadas_hc_baixo_B.empty() && habilitar_hc_baixo_cfg_) {
        hc_baixo.montar(*dispositivo, *denso.base, *this, dispositivo_HIP, diretorio, camadas_hc_baixo_B, true);
      }
      if (!camadas_shared_B.empty() && (habilitar_shared_cfg_ || lotes_moe_roti_cfg_ != 0)) {
        shared.montar(*dispositivo, *denso.base, *this, dispositivo_HIP, diretorio, camadas_shared_B,
                      habilitar_shared_cfg_, lotes_moe_roti_cfg_, orcamento_bo_);
      }
    });
  }

  /** Executa a operação densa de `slot_camada` com entrada já gravada.
   * @param slot_camada índice da camada cedida em `camadas_B`
   * @param leases capacidades fortes das regiões
   * @param corpo recebe a vista do programa e o controle; aguarda a entrada e grava os fluxos
   * @return EstadoOperacaoE3 resultado da operação
   * @llmdoc Roda no trabalhador, que fixa o dispositivo HIP da montagem. */
  template<class Corpo> EstadoOperacaoE3 operar_densa(size_t slot_camada, std::vector<LeaseRegiaoE3> leases,
                                                      Corpo &&corpo) noexcept {
    return executar_escopo(false, std::move(leases), [&] {
      (void)obter_admissao_normal();
      fixar_dispositivo_HIP();
      validar_reuso_denso();
      const size_t par_buf = static_cast<size_t>(obter_resultado().identidade_comando & 1ull);
      auto programa = denso.emprestar(slot_camada, par_buf, *this);
      corpo(programa, static_cast<ControleSessaoE3 &>(*this));
    });
  }

  /** Compatibilidade para operação no slot 0. */
  template<class Corpo> EstadoOperacaoE3 operar_densa(std::vector<LeaseRegiaoE3> leases, Corpo &&corpo) noexcept {
    return operar_densa(0u, std::move(leases), std::forward<Corpo>(corpo));
  }

  /** Inicia o trabalhador dedicado, somente sem trabalhador anterior vivo.
   * @return void
   * @throws std::exception sessão não montada, trabalhador já ativo ou falha de thread
   * @llmdoc Thread nunca destacada: encerrar_trabalhador faz join antes de fechar. */
  void iniciar_trabalhador() {
    (void)obter_admissao_normal();
    std::lock_guard<std::mutex> trava(mutex_trabalhador);
    if (!obter_montada() || trabalhador.joinable())
      throw std::logic_error("E3 worker without mounted session or already active");
    parar_trabalhador = false;
    trabalhador = std::thread([this] { laco_trabalhador(); });
  }

  /** Indica se o pipeline zero-drain do `shared_expert` (`GU+DN`) está montado e ativo nesta sessão. */
  bool tem_shared_expert() const noexcept { return shared.ativo_shared; }

  /** Indica se o pipeline zero-drain de especialistas roteados agrupados (`moe_G8_*`) está montado e ativo. */
  bool tem_moe_roteado() const noexcept { return shared.ativo_roti; }

  /** Devolve a máscara de 256 bits dos especialistas pré-sincronizados em `B_pool[camada]`. */
  std::array<uint32_t, moe_grande::PALAVRAS_MASCARA_MOE_NPU> mascara_cache_moe_roteado(
      uint32_t camada) const noexcept {
    if (!shared.ativo_roti || camada >= shared.mascaras_cache_roti.size()) return {};
    return shared.mascaras_cache_roti[camada];
  }

  /** Devolve o orçamento ativo de BOs e topologia da sessão montada.
   * @return const OrcamentoBOE3& orçamento ativo calculado em `montar()`
   * @llmdoc Mantém os limites efetivos de anéis, `B_pool` e `WGPs` usados pela sessão E3. */
  const OrcamentoBOE3 &orcamento_bo() const noexcept { return orcamento_bo_; }

  /** Slots ativos do anel `shared_expert` nesta sessão.
   * @return uint32_t quantidade de macro-slots montados (`5` ou `6`)
   * @llmdoc Limita a partição de macro-chamadas e a indexação modular de `shared`. */
  uint32_t slots_anel_shared_ativos() const noexcept { return shared.slots_shared_ativos; }

  /** Slots ativos do anel `lookahead_denso` nesta sessão.
   * @return uint32_t quantidade de slots montados (`4`, `8`, `12` ou `16`)
   * @llmdoc Define a janela máxima em voo de sub-blocos em `lookahead_denso`. */
  uint32_t slots_anel_lookahead_ativos() const noexcept { return lookahead_denso.slots_ativos; }

  /** Slots ativos do anel `saida_densa` nesta sessão.
   * @return uint32_t quantidade de slots montados (`4`, `8`, `12` ou `16`)
   * @llmdoc Define a janela máxima em voo de sub-blocos em `saida_densa`. */
  uint32_t slots_anel_saida_ativos() const noexcept { return saida_densa.slots_ativos; }

  /** Resolve `(num_lotes, m_tile)` de especialistas roteados cedidos à NPU para `subblocos_cheios` (`S_onda`).
   * @param subblocos_cheios quantidade de sub-blocos cheios na onda MoE
   * @param eh_qsa verdadeiro em onda associada a camada QSA
   * @return std::pair<uint32_t, uint32_t> par `(num_lotes, m_tile)` limitado a `slots_roti_ativos` e `m_max_roti_ativo`
   * @llmdoc Em GPUs `< 20` WGPs (`gfx1150`/`gfx1152`) em modo `auto`, ativa automaticamente a política NPU-heavy estilo `eco`. */
  std::pair<uint32_t, uint32_t> plano_lotes_moe_roteado(uint32_t subblocos_cheios, bool eh_qsa) const noexcept {
    if (!shared.ativo_roti || subblocos_cheios == 0u) return {0u, 256u};
    const uint32_t teto_s = std::min<uint32_t>(moe_grande::MAX_LOTES_MOE_NPU, shared.slots_roti_ativos);
    const uint32_t m_max_rt = shared.m_max_roti_ativo;
    if (shared.lotes_roti_cfg > 0) {
      const bool m512 = (m_max_rt >= 512u) && (shared.lotes_roti_cfg > 100);
      const uint32_t m_tile = m512 ? 512u : 256u;
      const uint32_t alvo_onda = uint32_t((shared.lotes_roti_cfg > 100) ? (shared.lotes_roti_cfg - 100) : shared.lotes_roti_cfg);
      if constexpr (!propriedades_modelo::FLASH_NEXT) {
        if (subblocos_cheios < 2u && orcamento_bo_.wgps_dispositivo >= 20u) return {0u, m_tile};
      }
      uint32_t esc = std::max<uint32_t>(1u, (alvo_onda * subblocos_cheios) / 2u);
      if (!propriedades_modelo::FLASH_NEXT && eh_qsa && subblocos_cheios >= 2u && !m512) {
        esc += (3u * subblocos_cheios);
      }
      return {esc <= teto_s ? esc : teto_s, m_tile};
    }
    if (shared.lotes_roti_cfg == 0) return {0u, 256u};
    const bool usar_politica_pesada_npu =
        (shared.lotes_roti_cfg == -2) ||
        (shared.lotes_roti_cfg == -1 && !propriedades_modelo::FLASH_NEXT && orcamento_bo_.wgps_dispositivo < 20u);
    if (usar_politica_pesada_npu) {
      if constexpr (propriedades_modelo::FLASH_NEXT) {
        const uint32_t esc_fn = (subblocos_cheios == 1u) ? 4u : ((subblocos_cheios == 2u) ? 6u : 8u);
        return {std::min<uint32_t>(teto_s, esc_fn), 256u};
      }
      if (subblocos_cheios == 1u) {
        const uint32_t esc_s1 = eh_qsa ? 7u : 5u;
        return {std::min<uint32_t>(teto_s, esc_s1), 256u};
      }
      constexpr uint32_t TETO_ECO_MALL = 13u;
      const uint32_t alvo_onda_2sub = eh_qsa ? 7u : 5u;
      uint32_t esc_eco = (alvo_onda_2sub * subblocos_cheios) / 2u;
      if (m_max_rt < 512u && eh_qsa) {
        esc_eco = std::max<uint32_t>(esc_eco, alvo_onda_2sub);
      }
      const uint32_t teto_eco = std::min<uint32_t>(TETO_ECO_MALL, teto_s);
      return {std::min<uint32_t>(teto_eco, esc_eco), (m_max_rt >= 512u) ? 512u : 256u};
    }
    if constexpr (propriedades_modelo::FLASH_NEXT) {
      if (!eh_qsa) return {0u, 256u};
      const uint32_t esc_fn = (subblocos_cheios <= 2u) ? 3u : 4u;
      return {std::min<uint32_t>(teto_s, esc_fn), 256u};
    }
    const uint32_t m_auto = (m_max_rt >= 512u) ? 512u : 256u;
    if (!eh_qsa || subblocos_cheios < 2u) return {0u, m_auto};
    const uint32_t mult_qsa = (m_auto >= 512u) ? 3u : 5u;
    const uint32_t esc_qsa = std::min<uint32_t>(teto_s, (mult_qsa * subblocos_cheios) / 2u);
    return {esc_qsa, m_auto};
  }

  /** Indica se o pipeline zero-drain de `hc_attn.hc_down` / `hc_mlp.hc_down` está montado e ativo nesta sessão. */
  bool tem_hc_baixo() const noexcept { return hc_baixo.ativo; }

  /** Prazo em ciclos de wallclock GPU para espera de `shared.C_dn`. */
  uint64_t prazo_ciclos_shared() const noexcept { return shared.prazo_ciclos; }

  /** Ponteiro GPU mapeado do slot `slot` de `shared.C_dn` (`8x8` BF16). */
  const uint16_t *ponteiro_c_dn_shared_gpu(uint32_t slot) const {
    if (slot >= shared.slots_shared_ativos)
      throw std::out_of_range("shared_expert E3 C_dn slot out of active ring range");
    return static_cast<const uint16_t *>(shared.C_dn.at(slot).GPU);
  }

  /** Ponteiro coerente da caixa de sinalização do slot `slot` de `shared_expert`. */
  CaixaSinalSharedE3 *caixa_shared_slot(uint32_t slot) const {
    if (!shared.caixas || slot >= shared.slots_shared_ativos)
      throw std::out_of_range("shared_expert E3 signal box slot out of range");
    return &shared.caixas[slot];
  }

  /** Ponteiro device da escala FP32 `[OCULTO]` de `shared_down_proj` na camada `camada` (v2 INT8) ou `nullptr` (v1 MXFP4). */
  const float *escala_down_shared_gpu(uint32_t camada) const noexcept {
    return (camada < shared.esc_sh_down_gpu.size()) ? shared.esc_sh_down_gpu[camada] : nullptr;
  }

  /** Grava `shared.evento_uso_gpu` após a última fusão direta `shared.C_dn` em `combinar_residuo_adiado_normar_HC`. */
  void registrar_quiescencia_consumo_direto_shared(hipStream_t fluxo) {
    registrar_lancamento_gpu_shared(fluxo, true, [] {});
  }

  /** Indica se o pipeline lookahead denso zero-drain das 40 camadas está montado e ativo nesta sessão. */
  bool tem_lookahead_denso() const noexcept { return lookahead_denso.ativo; }

  /** Devolve a política lookahead denso ativa (`DESLIGADO`, `CONSERVADOR`, `AGRESSIVO`, `EQUILIBRADO` ou `MAXIMO`). */
  ModoLookaheadDensoE3 modo_lookahead_denso() const noexcept { return lookahead_denso.modo; }

  /** Indica se o pipeline zero-drain de `out_proj / o_proj` das 40 camadas está montado e ativo nesta sessão. */
  bool tem_saida_densa() const noexcept { return saida_densa.ativo; }

  /** Devolve a política de saída densa ativa. */
  ModoSaidaDensaE3 modo_saida_densa() const noexcept { return saida_densa.modo; }

  /** Enfileira na GPU `preparar_X_denso_sinalizado_E3` para `(camada, num_fatias, m_real, seq)` e devolve o item da fila XRT. */
  ItemFilaLookaheadDensoE3 lancar_preparo_lookahead_denso_M2048(
      uint32_t camada, uint32_t num_fatias, uint32_t m_real, const uint16_t *entrada_x, uint32_t passo_x,
      uint64_t seq, hipStream_t fluxo) {
    if (!lookahead_denso.ativo || camada >= lookahead_denso.B.size() || !num_fatias ||
        num_fatias > lookahead_denso.fatias_disponiveis[camada] || m_real < 768u || m_real > 2048u ||
        !entrada_x || seq == 0ull)
      throw std::invalid_argument("invalid lookahead dense E3 preparation arguments");
    if (lookahead_denso_abortado_.load(std::memory_order_acquire))
      throw std::runtime_error("lookahead dense E3 session already aborted");
    const uint32_t slot = static_cast<uint32_t>((seq - 1ull) % lookahead_denso.slots_ativos);
    registrar_lancamento_gpu_lookahead_denso(fluxo, false, [&] {
      hipLaunchKernelGGL(preparar_X_denso_sinalizado_E3, dim3(80), dim3(256), 0, fluxo,
                         entrada_x, passo_x, m_real, static_cast<uint8_t *>(lookahead_denso.A[slot].GPU),
                         &lookahead_denso.caixas[slot], seq, denso.base->artefato.forma);
      verificar_orquestracao_HIP(hipGetLastError());
    });
    return {camada, num_fatias, slot, seq};
  }

  /** Submete um item de entrada à fila FIFO zero-drain unificada do trabalhador NPU persistente sem bloquear o host. */
  void submeter_item_lookahead_denso(const ItemFilaLookaheadDensoE3 &item) {
    {
      std::lock_guard<std::mutex> trava(mutex_trabalhador);
      if (!trabalhador.joinable() || parar_trabalhador)
        throw std::logic_error("E3 worker unavailable for lookahead dense submission");
      ItemZeroDrainE3 env{};
      env.tipo = TipoItemZeroDrainE3::ENTRADA_LOOKAHEAD;
      env.entrada = item;
      fila_zero_drain_.push_back(env);
    }
    sinal_trabalhador.notify_one();
  }

  /** Enfileira na GPU `preparar_X_saida_dupla_sinalizado_E3` (integral ou em metade `[b_ini, b_fim)` sobreposta à GDN /
   * `exportar_estado_gdn` via `hipExtAnyOrderLaunch`) para `out_proj / o_proj` (`atencao -> A_out[0..1][slot]`). */
  ItemFilaSaidaDensaE3 lancar_preparo_saida_densa_M2048(
      uint32_t camada, uint32_t canais_npu, uint32_t m_real, const uint16_t *atencao_x, uint32_t passo_x,
      uint64_t seq, hipStream_t fluxo,
      uint32_t b_ini = 0u, uint32_t b_fim = 0u, uint32_t ctas_gx = 80u, uint32_t ctas_esperados = 0u,
      bool sem_barreira = false) {
    if (!saida_densa.ativo || camada >= saida_densa.B.size() ||
        (canais_npu != uint32_t(N_SAIDA_METADE_E3) && canais_npu != uint32_t(N_SAIDA_LOGICO_E3)) ||
        m_real < 768u || m_real > 2048u || !atencao_x || seq == 0ull || !ctas_gx)
      throw std::invalid_argument("invalid output dense E3 preparation arguments");
    if (saida_densa_abortada_.load(std::memory_order_acquire))
      throw std::runtime_error("output dense E3 session already aborted");
    const uint32_t slot = static_cast<uint32_t>((seq - 1ull) % saida_densa.slots_ativos);
    uint8_t *a0 = static_cast<uint8_t *>(saida_densa.A[0][slot].GPU);
    uint8_t *a1 = static_cast<uint8_t *>(saida_densa.A[1][slot].GPU);
    uint8_t *a2 = nullptr;
    if constexpr (METADES_K_SAIDA_DENSA_E3 >= 3u) {
      a2 = static_cast<uint8_t *>(saida_densa.A[2][slot].GPU);
    }
    CaixaSinalLookaheadDensoE3 *cx = &saida_densa.caixas[slot];
    Forma forma_tot = saida_densa.artefato_total->forma;
    const uint32_t flags = sem_barreira ? uint32_t(hipExtAnyOrderLaunch) : 0u;
    registrar_lancamento_gpu_saida_densa(fluxo, false, [&] {
      void *args[] = {
          &atencao_x, &passo_x, &m_real, &a0, &a1, &a2, &cx, &seq, &forma_tot,
          &b_ini, &b_fim, &ctas_esperados,
      };
      verificar_orquestracao_HIP(hipExtLaunchKernel(
          reinterpret_cast<const void *>(preparar_X_saida_dupla_sinalizado_E3),
          dim3(ctas_gx, METADES_K_SAIDA_DENSA_E3), dim3(256u), args, 0, fluxo, nullptr, nullptr, flags));
      verificar_orquestracao_HIP(hipGetLastError());
    });
    return {camada, canais_npu, slot, seq};
  }

  /** Submete um item de saída densa à fila FIFO zero-drain unificada sem bloquear o host. */
  void submeter_item_saida_densa(const ItemFilaSaidaDensaE3 &item) {
    {
      std::lock_guard<std::mutex> trava(mutex_trabalhador);
      if (!trabalhador.joinable() || parar_trabalhador)
        throw std::logic_error("E3 worker unavailable for output dense submission");
      ItemZeroDrainE3 env{};
      env.tipo = TipoItemZeroDrainE3::SAIDA_DENSA;
      env.saida = item;
      fila_zero_drain_.push_back(env);
    }
    sinal_trabalhador.notify_one();
  }

  /** Enfileira na GPU `consumir_saida_densa_E3` (`C_out[0][slot] + C_out[1][slot] -> saida_f32`). */
  void lancar_consumo_saida_densa_M2048(
      uint32_t camada, uint32_t canais_npu, uint32_t m_real, uint64_t seq,
      const float *escala_int8, float *saida_f32, uint32_t *erro_moe, hipStream_t fluxo,
      bool sem_barreira = true) {
    if (!saida_densa.ativo || camada >= saida_densa.B.size() ||
        (canais_npu != uint32_t(N_SAIDA_METADE_E3) && canais_npu != uint32_t(N_SAIDA_LOGICO_E3)) ||
        m_real < 768u || m_real > 2048u || !saida_f32 || !erro_moe || seq == 0ull)
      throw std::invalid_argument("invalid output dense E3 consumption arguments");
    const uint32_t slot = static_cast<uint32_t>((seq - 1ull) % saida_densa.slots_ativos);
    const uint16_t *c_src0 = static_cast<const uint16_t *>(saida_densa.C[0][slot].GPU);
    const uint16_t *c_src1 = static_cast<const uint16_t *>(saida_densa.C[1][slot].GPU);
    const uint16_t *c_src2 = nullptr;
    if constexpr (METADES_K_SAIDA_DENSA_E3 >= 3u) {
      c_src2 = static_cast<const uint16_t *>(saida_densa.C[2][slot].GPU);
    }
    CaixaSinalLookaheadDensoE3 *cx_ptr = &saida_densa.caixas[slot];
    uint64_t prazo = saida_densa.prazo_ciclos;
    const bool gravar_ev = (camada + 1u == uint32_t(dimensoes_modelo::CAMADAS));
    const uint32_t flags =
        (sem_barreira && megakernel::topologia_wgp::wgps_dispositivo_atual() >= 20u)
            ? uint32_t(hipExtAnyOrderLaunch)
            : 0u;
    registrar_lancamento_gpu_saida_densa(fluxo, gravar_ev, [&] {
      void *args[] = {
          &c_src0, &c_src1, &c_src2, &cx_ptr, &seq, &m_real, &canais_npu,
          &escala_int8, &saida_f32, &erro_moe, &prazo,
      };
      verificar_orquestracao_HIP(hipExtLaunchKernel(
          reinterpret_cast<const void *>(consumir_saida_densa_E3),
          dim3(40), dim3(256), args, 0, fluxo, nullptr, nullptr, flags));
      verificar_orquestracao_HIP(hipGetLastError());
    });
  }

  /** Ponteiros GPU e caixa coerente de um slot preparado de `saida_densa` para consumo fundido na norma HC adiada. */
  struct SlotSaidaDensaFundidaE3 {
    const uint16_t *c_src0 = nullptr;
    const uint16_t *c_src1 = nullptr;
    const uint16_t *c_src2 = nullptr;
    CaixaSinalLookaheadDensoE3 *caixa = nullptr;
    uint64_t prazo_ciclos = 0ull;
  };

  /** Devolve os ponteiros GPU mapeados `C_out[0..2][slot]` e a caixa coerente de `seq` para consumo fundido na norma HC. */
  SlotSaidaDensaFundidaE3 obter_slot_saida_densa_fundida_M2048(
      uint32_t camada, uint32_t canais_npu, uint64_t seq) const {
    if (!saida_densa.ativo || camada >= saida_densa.B.size() ||
        canais_npu != uint32_t(N_SAIDA_LOGICO_E3) || seq == 0ull)
      throw std::invalid_argument("invalid fused output dense E3 descriptor arguments");
    const uint32_t slot = static_cast<uint32_t>((seq - 1ull) % saida_densa.slots_ativos);
    SlotSaidaDensaFundidaE3 s{};
    s.c_src0 = static_cast<const uint16_t *>(saida_densa.C[0][slot].GPU);
    s.c_src1 = static_cast<const uint16_t *>(saida_densa.C[1][slot].GPU);
    if constexpr (METADES_K_SAIDA_DENSA_E3 >= 3u) {
      s.c_src2 = static_cast<const uint16_t *>(saida_densa.C[2][slot].GPU);
    }
    s.caixa = &saida_densa.caixas[slot];
    s.prazo_ciclos = saida_densa.prazo_ciclos;
    return s;
  }

  /** Registra `saida_densa.evento_uso_gpu` após a última norma HC fundida que lê `saida_densa.C`. */
  void registrar_quiescencia_consumo_fundido_saida_densa(hipStream_t fluxo) {
    registrar_lancamento_gpu_saida_densa(fluxo, true, [] {});
  }

  /** Comprova que todos os kernels GPU do pipeline de saída densa lançados no fluxo terminaram antes de fechar. */
  bool comprovar_quiescencia_gpu_saida_densa() noexcept {
    std::lock_guard<std::mutex> trava_fluxo(mutex_fluxo_saida_densa_);
    if (geracao_lancada_saida_densa_ == 0) return true;
    try {
      fixar_dispositivo_HIP();
      hipError_t err = hipSuccess;
      if (geracao_evento_saida_densa_ == geracao_lancada_saida_densa_ && saida_densa.evento_uso_gpu) {
        err = hipEventSynchronize(saida_densa.evento_uso_gpu);
      } else {
        err = hipStreamSynchronize(ultimo_fluxo_saida_densa_);
      }
      if (err != hipSuccess) verificar_orquestracao_HIP(err);
      geracao_lancada_saida_densa_ = 0;
      geracao_evento_saida_densa_ = 0;
      return true;
    } catch (...) {
      registrar_falha_fatal_shared(std::current_exception(), "quiescencia_gpu_saida");
      return false;
    }
  }

  /** Enfileira na GPU `preparar_X_hc_baixo_quatro_sinalizado_E3` (`normado -> A_hc[0..3][slot]`). */
  ItemFilaHCBaixoE3 lancar_preparo_hc_baixo_M2048(
      uint32_t camada, bool eh_moe, uint32_t m_real, const uint16_t *normado_x, uint32_t passo_x,
      uint64_t seq, hipStream_t fluxo) {
    const uint32_t banco = 2u * camada + (eh_moe ? 1u : 0u);
    if (!hc_baixo.ativo || banco >= hc_baixo.B.size() || m_real < 768u || m_real > 2048u || !normado_x || seq == 0ull)
      throw std::invalid_argument("invalid HC_baixo E3 preparation arguments");
    if (hc_baixo_abortado_.load(std::memory_order_acquire))
      throw std::runtime_error("HC_baixo E3 session already aborted");
    const uint32_t slot = static_cast<uint32_t>((seq - 1ull) % SLOTS_ANEL_HC_BAIXO_E3);
    uint8_t *a0 = static_cast<uint8_t *>(hc_baixo.A[0][slot].GPU);
    uint8_t *a1 = static_cast<uint8_t *>(hc_baixo.A[1][slot].GPU);
    uint8_t *a2 = static_cast<uint8_t *>(hc_baixo.A[2][slot].GPU);
    uint8_t *a3 = static_cast<uint8_t *>(hc_baixo.A[3][slot].GPU);
    CaixaSinalLookaheadDensoE3 *cx = &hc_baixo.caixas[slot];
    Forma f1024 = hc_baixo.artefato_1024->forma;
    registrar_lancamento_gpu_hc_baixo(fluxo, false, [&] {
      hipLaunchKernelGGL(
          preparar_X_hc_baixo_quatro_sinalizado_E3, dim3(40u, FATIAS_K_HC_BAIXO_E3), dim3(256u), 0, fluxo,
          normado_x, passo_x, m_real, a0, a1, a2, a3, cx, seq, f1024);
      verificar_orquestracao_HIP(hipGetLastError());
    });
    return {banco, slot, seq};
  }

  /** Submete um item `HC_baixo` à fila prioritária `fila_hc_urgente_` sem bloquear o host. */
  void submeter_item_hc_baixo(const ItemFilaHCBaixoE3 &item) {
    {
      std::lock_guard<std::mutex> trava(mutex_trabalhador);
      if (!trabalhador.joinable() || parar_trabalhador)
        throw std::logic_error("E3 worker unavailable for HC_baixo submission");
      ItemZeroDrainE3 env{};
      env.tipo = TipoItemZeroDrainE3::HC_BAIXO;
      env.hc = item;
      fila_hc_urgente_.push_back(env);
    }
    sinal_trabalhador.notify_one();
  }

  /** Enfileira na GPU `consumir_hc_baixo_E3` (`C_hc[0..3][slot] -> baixo_bf16 + injecao_f32`). */
  void lancar_consumo_hc_baixo_M2048(
      uint32_t camada, uint32_t m_real, uint64_t seq, const float *escala_baixo,
      uint16_t *baixo_bf16, float *injecao_f32, uint32_t *erro_moe, hipStream_t fluxo,
      bool gravar_ev, bool sem_barreira = true) {
    if (!hc_baixo.ativo || (2u * camada + 1u) >= hc_baixo.B.size() || m_real < 768u || m_real > 2048u ||
        !escala_baixo || !baixo_bf16 || !erro_moe || seq == 0ull)
      throw std::invalid_argument("invalid HC_baixo E3 consumption arguments");
    const uint32_t slot = static_cast<uint32_t>((seq - 1ull) % SLOTS_ANEL_HC_BAIXO_E3);
    const uint16_t *c0 = static_cast<const uint16_t *>(hc_baixo.C[0][slot].GPU);
    const uint16_t *c1 = static_cast<const uint16_t *>(hc_baixo.C[1][slot].GPU);
    const uint16_t *c2 = static_cast<const uint16_t *>(hc_baixo.C[2][slot].GPU);
    const uint16_t *c3 = static_cast<const uint16_t *>(hc_baixo.C[3][slot].GPU);
    CaixaSinalLookaheadDensoE3 *cx_ptr = &hc_baixo.caixas[slot];
    uint64_t prazo = hc_baixo.prazo_ciclos;
    const uint32_t flags = sem_barreira ? uint32_t(hipExtAnyOrderLaunch) : 0u;
    registrar_lancamento_gpu_hc_baixo(fluxo, gravar_ev, [&] {
      void *args[] = {
          &c0, &c1, &c2, &c3, &cx_ptr, &seq, &m_real,
          &escala_baixo, &baixo_bf16, &injecao_f32, &erro_moe, &prazo,
      };
      verificar_orquestracao_HIP(hipExtLaunchKernel(
          reinterpret_cast<const void *>(consumir_hc_baixo_E3),
          dim3(40u), dim3(256u), args, 0, fluxo, nullptr, nullptr, flags));
      verificar_orquestracao_HIP(hipGetLastError());
    });
  }

  /** Comprova que todos os kernels GPU do pipeline `HC_baixo` lançados no fluxo terminaram antes de fechar. */
  bool comprovar_quiescencia_gpu_hc_baixo() noexcept {
    std::lock_guard<std::mutex> trava_fluxo(mutex_fluxo_hc_baixo_);
    if (geracao_lancada_hc_baixo_ == 0) return true;
    try {
      fixar_dispositivo_HIP();
      hipError_t err = hipSuccess;
      if (geracao_evento_hc_baixo_ == geracao_lancada_hc_baixo_ && hc_baixo.evento_uso_gpu) {
        err = hipEventSynchronize(hc_baixo.evento_uso_gpu);
      } else {
        err = hipStreamSynchronize(ultimo_fluxo_hc_baixo_);
      }
      if (err != hipSuccess) verificar_orquestracao_HIP(err);
      geracao_lancada_hc_baixo_ = 0;
      geracao_evento_hc_baixo_ = 0;
      return true;
    } catch (...) {
      registrar_falha_fatal_shared(std::current_exception(), "quiescencia_gpu_hc_baixo");
      return false;
    }
  }

  /** Enfileira na GPU a espera de `seq_c_pronto` e o desempacotamento blocado/linear das `num_fatias` em `Y` (integral ou em metade GDN). */
  void lancar_consumo_lookahead_denso_M2048(
      uint32_t camada, uint32_t num_fatias, uint32_t m_real, uint64_t seq, bool eh_qsa,
      const float *escala_int8, float *saida_projecao, uint32_t *erro_moe, hipStream_t fluxo,
      const float *escala_ab = nullptr, bool sem_barreira = true,
      uint32_t b_m16_ini = 0u, uint32_t b_m16_lim = 0u, uint32_t ctas_gx = 40u,
      uint32_t ctas_esperados = 0u, bool fechar_camada_ev = true) {
    const bool mono_i8_cam = (camada < lookahead_denso.monolitico_int8_camada.size()) &&
                             (lookahead_denso.monolitico_int8_camada[camada] != 0u);
    const bool exige_escala =
        propriedades_modelo::ENTRADAS_MXFP4_SELETIVO || mono_i8_cam || (!eh_qsa && camada == 0u);
    const bool exige_escala_ab = (!eh_qsa && propriedades_modelo::ENTRADAS_MXFP4 && num_fatias >= 3u);
    if (!lookahead_denso.ativo || camada >= lookahead_denso.B.size() || !num_fatias ||
        num_fatias > lookahead_denso.fatias_disponiveis[camada] || m_real < 768u || m_real > 2048u ||
        (exige_escala && !escala_int8) || (exige_escala_ab && !escala_ab) ||
        !saida_projecao || !erro_moe || seq == 0ull || !ctas_gx)
      throw std::invalid_argument("invalid lookahead dense E3 consumption arguments");
    const uint32_t slot = static_cast<uint32_t>((seq - 1ull) % lookahead_denso.slots_ativos);
    const uint16_t *c0 = static_cast<const uint16_t *>(lookahead_denso.C[0][slot].GPU);
    const uint16_t *c1 = (num_fatias >= 2u) ? static_cast<const uint16_t *>(lookahead_denso.C[1][slot].GPU) : nullptr;
    const uint16_t *c2 = (num_fatias >= 3u) ? static_cast<const uint16_t *>(lookahead_denso.C[2][slot].GPU) : nullptr;
    const uint16_t *c3 = nullptr;
    if constexpr (FATIAS_MAX_LOOKAHEAD_DENSO_E3 >= 4u) {
      c3 = (num_fatias >= 4u) ? static_cast<const uint16_t *>(lookahead_denso.C[3][slot].GPU) : nullptr;
    }
    CaixaSinalLookaheadDensoE3 *cx_ptr = &lookahead_denso.caixas[slot];
    uint64_t prazo = lookahead_denso.prazo_ciclos;
    bool mono_i8 = (camada < lookahead_denso.monolitico_int8_camada.size()) &&
                   (lookahead_denso.monolitico_int8_camada[camada] != 0u);
    const bool gravar_ev = fechar_camada_ev && (camada + 1u == uint32_t(dimensoes_modelo::CAMADAS));
    const uint32_t flags = sem_barreira ? uint32_t(hipExtAnyOrderLaunch) : 0u;
    registrar_lancamento_gpu_lookahead_denso(fluxo, gravar_ev, [&] {
      void *args[] = {
          &c0, &c1, &c2, &c3, &cx_ptr, &seq, &m_real, &eh_qsa,
          &escala_int8, &escala_ab, &saida_projecao, &erro_moe, &prazo,
          &b_m16_ini, &b_m16_lim, &ctas_esperados, &mono_i8,
      };
      verificar_orquestracao_HIP(hipExtLaunchKernel(
          reinterpret_cast<const void *>(consumir_fatias_lookahead_denso_E3),
          dim3(ctas_gx, num_fatias), dim3(256), args, 0, fluxo, nullptr, nullptr, flags));
      verificar_orquestracao_HIP(hipGetLastError());
    });
  }

  /** Comprova que todos os kernels GPU do pipeline lookahead denso lançados no fluxo terminaram antes de fechar. */
  bool comprovar_quiescencia_gpu_lookahead_denso() noexcept {
    std::lock_guard<std::mutex> trava_fluxo(mutex_fluxo_lookahead_denso_);
    if (geracao_lancada_lookahead_denso_ == 0) return true;
    try {
      fixar_dispositivo_HIP();
      hipError_t err = hipSuccess;
      if (geracao_evento_lookahead_denso_ == geracao_lancada_lookahead_denso_ && lookahead_denso.evento_uso_gpu) {
        err = hipEventSynchronize(lookahead_denso.evento_uso_gpu);
      } else {
        err = hipStreamSynchronize(ultimo_fluxo_lookahead_denso_);
      }
      if (err != hipSuccess) verificar_orquestracao_HIP(err);
      geracao_lancada_lookahead_denso_ = 0;
      geracao_evento_lookahead_denso_ = 0;
      return true;
    } catch (...) {
      registrar_falha_fatal_shared(std::current_exception(), "quiescencia_gpu_lookahead");
      return false;
    }
  }

  /** Aguarda o trabalhador drenar toda a fila FIFO zero-drain unificada, relançando qualquer falha. */
  void aguardar_lookahead_denso_ocioso() {
    std::exception_ptr erro_capturado;
    {
      std::unique_lock<std::mutex> trava(mutex_trabalhador);
      sinal_trabalhador.wait(trava, [this] {
        return fila_zero_drain_.empty() && fila_moe_urgente_.empty() && fila_hc_urgente_.empty() &&
               !zero_drain_em_execucao_;
      });
      erro_capturado = falha_lookahead_denso_ ? falha_lookahead_denso_
          : (falha_saida_densa_ ? falha_saida_densa_ : (falha_hc_baixo_ ? falha_hc_baixo_ : falha_shared_));
    }
    if (erro_capturado) std::rethrow_exception(erro_capturado);
  }

  /** Aborta todos os itens zero-drain pendentes (entrada, saída, HC_baixo e MoE) e aguarda o trabalhador. */
  void abortar_e_aguardar_lookahead_denso() noexcept {
    lookahead_denso_abortado_.store(true, std::memory_order_release);
    saida_densa_abortada_.store(true, std::memory_order_release);
    hc_baixo_abortado_.store(true, std::memory_order_release);
    shared_abortado_.store(true, std::memory_order_release);
    desbloquear_todas_caixas_lookahead_denso();
    desbloquear_todas_caixas_saida_densa();
    desbloquear_todas_caixas_hc_baixo();
    desbloquear_todas_caixas_shared();
    {
      std::unique_lock<std::mutex> trava(mutex_trabalhador);
      fila_zero_drain_.clear();
      fila_moe_urgente_.clear();
      fila_hc_urgente_.clear();
      sinal_trabalhador.notify_all();
      sinal_trabalhador.wait(trava, [this] {
        return fila_zero_drain_.empty() && fila_moe_urgente_.empty() && fila_hc_urgente_.empty() &&
               !zero_drain_em_execucao_;
      });
    }
    desbloquear_todas_caixas_lookahead_denso();
    desbloquear_todas_caixas_saida_densa();
    desbloquear_todas_caixas_hc_baixo();
    desbloquear_todas_caixas_shared();
  }

  /** Enfileira diretamente em `fluxo` (`dim3(160), dim3(256)`, ~45 µs com `entrada_moe` quente no MALL!) `preparar_X_shared_sinalizado_E3`
   * antes que `calcular_porta_expansao` ocupe os 20 WGPs. */
  void lancar_preparo_subbloco_shared_M2048(uint32_t camada, [[maybe_unused]] uint32_t k_sub, uint32_t m_real,
                                            const uint16_t *entrada_moe,
                                            uint32_t slot_macro, uint32_t sub_no_macro,
                                            uint32_t total_subs_no_macro, uint64_t seq_macro,
                                            hipStream_t fluxo, uint32_t ctas_esperados_override = 0u) {
    if (!shared.ativo_shared || camada >= shared.B_gu.size() || !entrada_moe || seq_macro == 0ull ||
        m_real < 768u || m_real > 2048u ||
        slot_macro >= shared.slots_shared_ativos || sub_no_macro >= total_subs_no_macro || total_subs_no_macro > 4u)
      throw std::invalid_argument("invalid shared_expert E3 macro preparation arguments");
    if (shared_abortado_.load(std::memory_order_acquire))
      throw std::runtime_error("shared_expert E3 session already aborted");
    uint8_t *dst_a = static_cast<uint8_t *>(shared.A_gu[slot_macro].GPU) + size_t(sub_no_macro) * shared.bytes_A_gu_2k;
    constexpr uint32_t CTAS_PREP_SH = 80u;
    const uint32_t ctas_esp = ctas_esperados_override ? ctas_esperados_override : (total_subs_no_macro * CTAS_PREP_SH);
    registrar_lancamento_gpu_shared(fluxo, false, [&] {
      hipLaunchKernelGGL(preparar_X_shared_sinalizado_E3, dim3(CTAS_PREP_SH), dim3(256), 0, fluxo,
                         entrada_moe, m_real, dst_a, &shared.caixas[slot_macro],
                         seq_macro, ctas_esp, shared.forma_gu_2048);
      verificar_orquestracao_HIP(hipGetLastError());
    });
  }

  /** Enfileira diretamente em `fluxo` logo após `dispersar_rotas` (e ANTES de `calcular_porta_expansao` ocupar 100% dos
   * 20 WGPs!) um único lançamento 2D (`preparar_A_moe_roteado_camada_E3`, ~0,35 ms) preparando todos os `num_lotes` lotes. */
  void lancar_preparo_moe_roteado_camada(uint32_t camada, uint32_t num_lotes, uint64_t seq_base_roti,
                                         const moe_grande::PlanoMoENPU *plano_vram,
                                         const uint16_t *entrada_x, const uint32_t *csr_tokens,
                                         const float *csr_coefs, uint32_t *erro_moe,
                                         float *pesos_roti_vram, uint32_t m_tile,
                                         hipStream_t fluxo) {
    if (!shared.ativo_roti || camada >= shared.bancos_moe_gpu.size() ||
        camada >= shared.B_pool_gu.size() || !shared.B_pool_gu[camada] || !shared.B_pool_dn[camada] ||
        !num_lotes || num_lotes > shared.slots_roti_ativos || !plano_vram || !entrada_x || !csr_tokens ||
        !csr_coefs || !erro_moe || !pesos_roti_vram ||
        (m_tile != 256u && m_tile != 512u) || m_tile > shared.m_max_roti_ativo)
      throw std::invalid_argument("invalid routed MoE E3 preparation arguments");
    if (shared_abortado_.load(std::memory_order_acquire))
      throw std::runtime_error("MoE E3 session already aborted");
    PonteirosAnelMoERoteadoE3 anel_a{};
    for (uint32_t s = 0u; s < shared.slots_roti_ativos; ++s) {
      anel_a.a_gu[s] = static_cast<uint8_t *>(shared.A_roti_gu[s].GPU);
    }

    const uint32_t ctas_x = (num_lotes >= 4u) ? 32u : ((num_lotes >= 2u) ? 40u : 80u);
    const uint32_t slots_rt_ativo = shared.slots_roti_ativos;
    const uint32_t e_cache_ativo = shared.e_cache_roti_ativo;
    registrar_lancamento_gpu_shared(fluxo, false, [&] {
      hipLaunchKernelGGL(
          preparar_A_moe_roteado_camada_E3, dim3(ctas_x, num_lotes), dim3(256), 0, fluxo,
          plano_vram, seq_base_roti, entrada_x, csr_tokens, csr_coefs, erro_moe,
          anel_a, pesos_roti_vram, shared.caixas_roti, slots_rt_ativo, e_cache_ativo);
      verificar_orquestracao_HIP(hipGetLastError());
    });
  }

  /** Valida o estado da sessão MoE para a ponte SwiGLU (executada assincronamente em CPU AVX2 sobre BOs `host_only`,
   * `0` kernels GPU lançados e `20/20` WGPs livres para o MoE da GPU). */
  void lancar_ponte_moe_camada(const ItemFilaMoECamadaE3 &item, uint64_t seq_base_shared, hipStream_t fluxo,
                               bool entre_porta_e_reducao = false) {
    (void)seq_base_shared;
    (void)fluxo;
    (void)entre_porta_e_reducao;
    if (!shared.ativo || (item.num_macro_shared == 0u && item.num_lotes_roti == 0u) || !item.erro_moe_vram)
      throw std::invalid_argument("invalid MoE E3 SwiGLU bridge launch arguments");
    if (shared_abortado_.load(std::memory_order_acquire))
      throw std::runtime_error("MoE E3 session already aborted");
  }

  /** Submete a fase MoE unificada (`GU -> ponte_swiglu_persistente_E3 -> DN`) em ordem EDF (`fila_moe_urgente_` quando
   * consumida antes do próximo `ENTRADA_LOOKAHEAD`, ou `fila_zero_drain_` atrás de `ENTRADA_LOOKAHEAD` caso contrário). */
  void submeter_item_moe_gu(const ItemFilaMoECamadaE3 &item) {
    if (item.num_macro_shared == 0u && item.num_lotes_roti == 0u) return;
    {
      std::lock_guard<std::mutex> trava(mutex_trabalhador);
      if (!trabalhador.joinable() || parar_trabalhador)
        throw std::logic_error("E3 worker unavailable for MoE GU submission");
      ItemZeroDrainE3 env{};
      env.tipo = TipoItemZeroDrainE3::MOE_GU;
      env.moe = item;
      if (item.urgente_antes_lookahead) {
        fila_moe_urgente_.push_back(env);
      } else {
        fila_zero_drain_.push_back(env);
      }
    }
    sinal_trabalhador.notify_one();
  }

  /** Enfileira `acumular_moe_npu_camada_E3` lendo diretamente os ladrilhos `8x8` BF16 de `C_dn` e `C_roti_dn`. */
  void lancar_acumulo_moe_camada(
      uint32_t tokens_total, uint32_t tokens_shared_npu,
      const ItemFilaSharedE3 *macros_shared, uint32_t num_macro_shared, uint64_t seq_base_shared,
      const float *compartilhado,
      const moe_grande::PlanoMoENPU *plano_roti, uint32_t num_lotes_roti, uint32_t m_tile_roti, uint64_t seq_base_roti,
      uint16_t *c_dn_roti_vram, const float *pesos_roti_vram,
      const uint32_t *a_linhas, const uint32_t *contadores_gpu,
      float *acumulador, uint32_t passo_acum, uint32_t *erro_moe,
      hipStream_t fluxo, bool gravar_evento = true, uint16_t *y_moe_npu_bf16 = nullptr,
      bool reducao_ja_drenada = false) {
    if (!shared.ativo || ((acumulador == nullptr) == (y_moe_npu_bf16 == nullptr)) ||
        !erro_moe || !contadores_gpu || !shared.contador_ctas_acum)
      throw std::invalid_argument("invalid MoE E3 accumulation arguments");
    if (num_macro_shared > shared.slots_shared_ativos ||
        num_lotes_roti > std::min<uint32_t>(moe_grande::MAX_LOTES_MOE_NPU, shared.slots_roti_ativos))
      throw std::out_of_range("MoE E3 accumulation exceeds ring/batch descriptor capacity");

    DescritorAcumSharedE3 desc_sh{};
    desc_sh.num_macros = num_macro_shared;
    if (num_macro_shared > 0u && macros_shared != nullptr) {
      const uint32_t cam0 = macros_shared[0].camada;
      for (uint32_t m = 1u; m < num_macro_shared; ++m) {
        if (macros_shared[m].camada != cam0)
          throw std::invalid_argument("MoE E3 accumulation macros_shared must belong to a single layer");
      }
      desc_sh.escala_down_gpu = escala_down_shared_gpu(cam0);
    }
    uint32_t acc_tok = 0u;
    for (uint32_t m = 0u; m < num_macro_shared; ++m) {
      const uint64_t seq_m = seq_base_shared + uint64_t(m);
      const uint32_t sl = static_cast<uint32_t>((seq_m - 1ull) % shared.slots_shared_ativos);
      acc_tok += macros_shared ? macros_shared[m].linhas : uint32_t(LINHAS_BLOCO_E3);
      desc_sh.tok_fim[m] = acc_tok;
      desc_sh.c_dn_gpu[m] = static_cast<const uint16_t *>(shared.C_dn[sl].GPU);
    }

    DescritorAcumRoTiE3 desc_rt{};
    for (uint32_t b = 0u; b < num_lotes_roti; ++b) {
      const uint64_t seq_b = seq_base_roti + uint64_t(b);
      const uint32_t sl = static_cast<uint32_t>((seq_b - 1ull) % shared.slots_roti_ativos);
      desc_rt.c_dn_gpu[b] = static_cast<const uint16_t *>(shared.C_roti_dn[sl].GPU);
    }

    CaixaSinalMoERoteadoE3 *cx_rt = shared.caixas_roti;
    CaixaSinalSharedE3 *cx_sh = shared.caixas;
    uint32_t *ptr_cnt_acum = shared.contador_ctas_acum;
    uint64_t prazo = shared.prazo_ciclos;
    uint32_t slots_sh_arg = shared.slots_shared_ativos;
    uint32_t slots_rt_arg = shared.slots_roti_ativos;

    if (num_macro_shared == 0u && num_lotes_roti > 0u && acumulador != nullptr && y_moe_npu_bf16 == nullptr) {
      if (!plano_roti || !pesos_roti_vram || !a_linhas)
        throw std::invalid_argument("sparse routed MoE E3 accumulation requires non-null plan, weights and row map");
      const uint32_t ctas_esp = std::max<uint32_t>(1u, std::min<uint32_t>(120u, (tokens_total + 7u) >> 3));
      const bool estagiar_mall_esp = (c_dn_roti_vram != nullptr);
      const uint16_t *ptr_roti_mall_esp = estagiar_mall_esp ? c_dn_roti_vram : nullptr;
      registrar_lancamento_gpu_shared(fluxo, gravar_evento, [&] {
        if (estagiar_mall_esp) {
          const uint32_t ctas_cp = (num_lotes_roti >= 3u) ? 40u : 80u;
          void *args_cp[] = {
              &plano_roti, &num_lotes_roti, &cx_rt, &desc_rt, &seq_base_roti,
              &m_tile_roti, &c_dn_roti_vram, &erro_moe, &prazo, &slots_rt_arg,
          };
          const uint32_t flags_cp = reducao_ja_drenada ? uint32_t(hipExtAnyOrderLaunch) : 0u;
          verificar_orquestracao_HIP(hipExtLaunchKernel(
              reinterpret_cast<const void *>(copiar_C_roti_dn_para_mall_E3),
              dim3(ctas_cp, num_lotes_roti), dim3(256u), args_cp, 0, fluxo, nullptr, nullptr, flags_cp));
          verificar_orquestracao_HIP(hipGetLastError());
        }
        void *args_esp[] = {
            &tokens_total, &tokens_shared_npu,
            &plano_roti, &num_lotes_roti, &cx_rt, &desc_rt, &seq_base_roti, &m_tile_roti,
            &ptr_roti_mall_esp, &pesos_roti_vram, &a_linhas, &contadores_gpu,
            &acumulador, &passo_acum, &ptr_cnt_acum, &erro_moe, &prazo, &slots_rt_arg,
        };
        verificar_orquestracao_HIP(hipExtLaunchKernel(
            reinterpret_cast<const void *>(acumular_roti_esparso_em_parcelas_E3),
            dim3(ctas_esp), dim3(256u), args_esp, 0, fluxo, nullptr, nullptr, 0u));
        verificar_orquestracao_HIP(hipGetLastError());
      });
      return;
    }

    const uint32_t blocos_tok8 = (tokens_total + 7u) >> 3;
    const uint32_t total_quads_acum = blocos_tok8 * uint32_t(N_SHARED_DN_REAL_E3 / 32);
    const uint32_t ctas = std::max<uint32_t>(1u, std::min<uint32_t>(160u, (total_quads_acum + 7u) >> 3));
    const bool sem_barreira_inicial = (y_moe_npu_bf16 != nullptr && reducao_ja_drenada);
    const bool estagiar_roti_mall = (num_lotes_roti > 0u && c_dn_roti_vram != nullptr);
    const uint16_t *ptr_roti_mall = estagiar_roti_mall ? c_dn_roti_vram : nullptr;

    registrar_lancamento_gpu_shared(fluxo, gravar_evento, [&] {
      const uint32_t flags_primeiro = sem_barreira_inicial ? uint32_t(hipExtAnyOrderLaunch) : 0u;
      if (estagiar_roti_mall) {
        const uint32_t ctas_cp = (num_lotes_roti >= 3u) ? 40u : 80u;
        void *args_cp[] = {
            &plano_roti, &num_lotes_roti, &cx_rt, &desc_rt, &seq_base_roti,
            &m_tile_roti, &c_dn_roti_vram, &erro_moe, &prazo, &slots_rt_arg,
        };
        verificar_orquestracao_HIP(hipExtLaunchKernel(
            reinterpret_cast<const void *>(copiar_C_roti_dn_para_mall_E3),
            dim3(ctas_cp, num_lotes_roti), dim3(256u), args_cp, 0, fluxo, nullptr, nullptr, flags_primeiro));
        verificar_orquestracao_HIP(hipGetLastError());
      }
      void *args_a[] = {
          &tokens_total, &tokens_shared_npu,
          &cx_sh, &desc_sh, &seq_base_shared, &compartilhado,
          &plano_roti, &num_lotes_roti, &cx_rt, &desc_rt, &seq_base_roti, &m_tile_roti,
          &ptr_roti_mall, &pesos_roti_vram,
          &a_linhas, &contadores_gpu, &acumulador, &passo_acum, &y_moe_npu_bf16, &ptr_cnt_acum, &erro_moe, &prazo,
          &slots_sh_arg, &slots_rt_arg,
      };
      const uint32_t flags_acum = estagiar_roti_mall ? 0u : flags_primeiro;
      verificar_orquestracao_HIP(hipExtLaunchKernel(
          reinterpret_cast<const void *>(acumular_moe_npu_camada_E3),
          dim3(ctas), dim3(256u), args_a, 0, fluxo, nullptr, nullptr, flags_acum));
      verificar_orquestracao_HIP(hipGetLastError());
    });
  }

  /** Comprova quiescência do stream GPU `ultimo_fluxo_shared_`. */
  bool comprovar_quiescencia_gpu_shared() noexcept {
    std::lock_guard<std::mutex> trava_fluxo(mutex_fluxo_shared_);
    if (geracao_lancada_shared_ == 0) return true;
    try {
      fixar_dispositivo_HIP();
      hipError_t err = hipSuccess;
      if (geracao_evento_shared_ == geracao_lancada_shared_ && shared.evento_uso_gpu) {
        err = hipEventSynchronize(shared.evento_uso_gpu);
      } else {
        err = hipStreamSynchronize(ultimo_fluxo_shared_);
      }
      if (err != hipSuccess) verificar_orquestracao_HIP(err);
      geracao_lancada_shared_ = 0;
      geracao_evento_shared_ = 0;
      return true;
    } catch (...) {
      registrar_falha_fatal_shared(std::current_exception(), "quiescencia_gpu_moe");
      return false;
    }
  }

  /** Aguarda o trabalhador drenar todos os itens MoE pendentes e relança qualquer falha. */
  void aguardar_shared_ocioso() {
    std::exception_ptr erro_capturado;
    {
      std::unique_lock<std::mutex> trava(mutex_trabalhador);
      sinal_trabalhador.wait(trava, [this] {
        return fila_zero_drain_.empty() && fila_moe_urgente_.empty() && fila_hc_urgente_.empty() &&
               !zero_drain_em_execucao_;
      });
      erro_capturado = falha_shared_;
    }
    if (erro_capturado) std::rethrow_exception(erro_capturado);
  }

  /** Aborta itens MoE pendentes e aguarda o trabalhador. */
  void abortar_e_aguardar_shared() noexcept {
    shared_abortado_.store(true, std::memory_order_release);
    desbloquear_todas_caixas_shared();
    {
      std::unique_lock<std::mutex> trava(mutex_trabalhador);
      fila_moe_urgente_.clear();
      fila_zero_drain_.erase(
          std::remove_if(fila_zero_drain_.begin(), fila_zero_drain_.end(),
                         [](const ItemZeroDrainE3 &it) {
                           return it.tipo == TipoItemZeroDrainE3::MOE_GU;
                         }),
          fila_zero_drain_.end());
      sinal_trabalhador.notify_all();
      sinal_trabalhador.wait(trava, [this] {
        return fila_moe_urgente_.empty() && !zero_drain_em_execucao_;
      });
    }
    shared.ponte_cpu.drenar_e_limpar();
    desbloquear_todas_caixas_shared();
  }

  /** Indica se o trabalhador persistente está ativo e ocioso (sem tarefa densa nem item zero-drain pendente). */
  bool trabalhador_ocioso() const noexcept {
    std::lock_guard<std::mutex> trava(const_cast<std::mutex &>(mutex_trabalhador));
    return trabalhador.joinable() && !tarefa_pronta && !tarefa_ocupada &&
           fila_zero_drain_.empty() && fila_moe_urgente_.empty() && fila_hc_urgente_.empty() &&
           !zero_drain_em_execucao_;
  }

  /** Espera (variável de condição) a operação entregue e encadeia a publicação.
   * @param fluxo_pipeline stream consumidor, no fio despachante
   * @return EstadoOperacaoE3 resultado; QUIESCENTE só com publicação encadeada
   * @throws std::logic_error nenhuma operação entregue
   * @llmdoc Única espera do despachante por operação nesta variante; vem
   *   antes de enfileirar dependentes, porque o evento de publicação só existe
   *   depois do último consumo (sem interop GPU→host antecipada). */
  EstadoOperacaoE3 aguardar_operacao(hipStream_t fluxo_pipeline) {
    EstadoOperacaoE3 estado_tarefa;
    {
      std::unique_lock<std::mutex> trava(mutex_trabalhador);
      if (!tarefa_ocupada) throw std::logic_error("no E3 operation delivered to the worker");
      sinal_trabalhador.wait(trava, [this] { return tarefa_concluida; });
      tarefa_ocupada = tarefa_concluida = false;
      estado_tarefa = resultado_tarefa;
    }
    return estado_tarefa == EstadoOperacaoE3::QUIESCENTE ? encadear_publicacao(fluxo_pipeline) : estado_tarefa;
  }

  /** Encerra o trabalhador ocioso com join.
   * @return bool false se houver operação não aguardada ou se join falhar
   * @llmdoc O join ocorre com o trabalhador já ocioso; não é fence de dispositivo.
   *   Exceção da API join retém a thread e o owner, sem terminate/saída do processo. */
  bool encerrar_trabalhador() noexcept {
    {
      std::lock_guard<std::mutex> trava(mutex_trabalhador);
      if (!trabalhador.joinable()) {
        return true;
      }
      if (tarefa_pronta || tarefa_ocupada || !fila_zero_drain_.empty() || !fila_moe_urgente_.empty() ||
          !fila_hc_urgente_.empty() || zero_drain_em_execucao_)
        return false;
      parar_trabalhador = true;
      sinal_trabalhador.notify_all();
    }
    if (trabalhador.joinable()) {
      try { trabalhador.join(); }
      catch (...) { return false; }
    }
    return true;
  }

  /** Fecha admissão e libera a sessão se todos os usuários forem comprovados. */
  bool fechar() noexcept {
    if (trabalhador.joinable()) return false;
    if (lookahead_denso.ativo || lookahead_denso.caixas) {
      desbloquear_todas_caixas_lookahead_denso();
      if (!comprovar_quiescencia_gpu_lookahead_denso()) return false;
    }
    if (saida_densa.ativo || saida_densa.caixas) {
      desbloquear_todas_caixas_saida_densa();
      if (!comprovar_quiescencia_gpu_saida_densa()) return false;
    }
    if (hc_baixo.ativo || hc_baixo.caixas) {
      desbloquear_todas_caixas_hc_baixo();
      if (!comprovar_quiescencia_gpu_hc_baixo()) return false;
    }
    if (shared.ativo || shared.caixas || shared.caixas_roti) {
      desbloquear_todas_caixas_shared();
      if (!comprovar_quiescencia_gpu_shared()) return false;
    }
    if (!iniciar_fechamento()) return false;
    try {
      shared.fechar();
      hc_baixo.fechar();
      saida_densa.fechar();
      lookahead_denso.fechar();
      denso.fechar();
      dispositivo.reset();
      finalizar_fechamento();
      devolver_controle();
      return true;
    } catch (...) {
      registrar_falha_fechamento();
      devolver_controle();
      return false;
    }
  }

  /** Destrói a capacidade somente após fechamento integral confirmado.
   * @return bool false se ainda houver estado ou recursos
   * @llmdoc Único acesso ao destrutor privado; não existe deleter de fallback. */
  bool destruir_vazia() noexcept {
    if (obter_estado() != EstadoOperacaoE3::VAZIO || dispositivo || denso.base ||
        lookahead_denso.ativo || lookahead_denso.caixas ||
        saida_densa.ativo || saida_densa.caixas ||
        hc_baixo.ativo || hc_baixo.caixas ||
        shared.ativo || shared.caixas || shared.caixas_roti || trabalhador.joinable())
      return false;
    delete this;
    return true;
  }
};

/** Término da sessão: desfecho e diagnóstico capturado antes do fechamento.
 * @llmdoc Em DESTRUIDA, resultado é copiado antes de fechar (a sessão deixa
 *   de existir). Em retenção, é atualizado após fechar para incluir falhas novas. */
struct TerminoSessaoE3 {
  DesfechoFechamentoE3 desfecho;
  ResultadoOperacaoE3 resultado;
  EstadoOperacaoE3 estado_final;
};

/** Fecha e destrói a sessão somente se todos os usuários estiverem comprovados.
 * @param sessao capacidade manual; zerada apenas quando destruída
 * @return TerminoSessaoE3 desfecho, diagnóstico e estado final
 * @throws std::invalid_argument capacidade nula
 * @llmdoc INDETERMINADO devolve RETIDA_COM_USUARIO sem tocar recursos; o
 *   coordenador mantém o ponteiro e os donos externos vivos. FALHA_LIBERACAO
 *   conserva o restante; nova chamada explícita é permitida. */
inline TerminoSessaoE3 encerrar_sessao_E3(SessaoE3 *&sessao) {
  if (!sessao) throw std::invalid_argument("E3 termination without capacity");
  TerminoSessaoE3 termino{DesfechoFechamentoE3::RETIDA_COM_USUARIO, sessao->obter_resultado(),
      sessao->obter_estado()};
  if (sessao->fechar() && sessao->destruir_vazia()) {
    sessao = nullptr;
    termino.desfecho = DesfechoFechamentoE3::DESTRUIDA;
    termino.estado_final = EstadoOperacaoE3::VAZIO;
    return termino;
  }
  termino.resultado = sessao->obter_resultado();
  termino.estado_final = sessao->obter_estado();
  if (termino.estado_final == EstadoOperacaoE3::FALHA_LIBERACAO)
    termino.desfecho = DesfechoFechamentoE3::FALHA_LIBERACAO;
  return termino;
}

/** Situação explícita de uma sessão retida pelo dono persistente do HOST.
 * @llmdoc INDETERMINADO_FATAL é impedimento real (sem dreno, sem término). */
enum class SituacaoRetencaoE3 { INDETERMINADO_FATAL, INDETERMINADO_DRENAVEL, QUIESCENTE_COM_FALHA, FALHA_LIBERACAO };

/** Classifica a situação de uma sessão que não pôde ser destruída.
 * @param sessao sessão viva
 * @return SituacaoRetencaoE3 situação
 * @throws std::logic_error sessão em estado que não exige retenção
 * @llmdoc Só INDETERMINADO, QUIESCENTE_COM_FALHA e FALHA_LIBERACAO são retíveis. */
inline SituacaoRetencaoE3 classificar_retencao_E3(const SessaoE3 &sessao) {
  switch (sessao.obter_estado()) {
    case EstadoOperacaoE3::INDETERMINADO:
      return sessao.obter_falha_fatal() ? SituacaoRetencaoE3::INDETERMINADO_FATAL : SituacaoRetencaoE3::INDETERMINADO_DRENAVEL;
    case EstadoOperacaoE3::QUIESCENTE_COM_FALHA: return SituacaoRetencaoE3::QUIESCENTE_COM_FALHA;
    case EstadoOperacaoE3::FALHA_LIBERACAO: return SituacaoRetencaoE3::FALHA_LIBERACAO;
    default: throw std::logic_error("E3 session in this state is not retained: close via the normal path");
  }
}

/** Dono forte e persistente do HOST para sessões E3 que não terminaram.
 * @llmdoc Vive do primeiro uso até o fim do processo (alocado uma vez e nunca
 *   destruído: nenhum destrutor estático solta sessão). O fim do processo NÃO
 *   é fence: sessão fatal aqui é impedimento real e visível (quantidade_fatal,
 *   quantidade). Sem espera ativa, sem kill/reset, sem timeout escalado. */
class RegistroRetencaoE3 {
  mutable std::mutex mutex;
  std::vector<SessaoE3 *> sessoes;

  /** Constrói o registro vazio.
   * @return RegistroRetencaoE3 registro sem sessões
   * @llmdoc Só registro_retencao_E3 constrói. */
  RegistroRetencaoE3() = default;
  friend RegistroRetencaoE3 &registro_retencao_E3();

public:
  RegistroRetencaoE3(const RegistroRetencaoE3 &) = delete;
  RegistroRetencaoE3 &operator=(const RegistroRetencaoE3 &) = delete;

  /** Transfere a sessão retida para o registro, invalidando o ponteiro do coordenador.
   * @param sessao capacidade; zerada na transferência
   * @return void
   * @throws std::logic_error nula, trabalhador com operação não aguardada ou estado não retível
   * @llmdoc A admissão já está invalidada pela falha; o trabalhador ocioso é
   *   encerrado com join antes da transferência. Leases e alocações ficam vivos. */
  void reter(SessaoE3 *&sessao) {
    if (!sessao) throw std::logic_error("E3 retention without capacity");
    classificar_retencao_E3(*sessao);
    if (!sessao->encerrar_trabalhador())
      throw std::logic_error("E3 retention with operation not awaited in the worker");
    std::lock_guard<std::mutex> trava(mutex);
    sessoes.push_back(sessao);
    sessao = nullptr;
  }

  /** Quantidade de sessões retidas.
   * @return size_t sessões vivas no registro
   * @llmdoc Não chama driver. */
  size_t quantidade() const {
    std::lock_guard<std::mutex> trava(mutex);
    return sessoes.size();
  }

  /** Quantidade de sessões em INDETERMINADO fatal.
   * @return size_t impedimentos reais vivos
   * @llmdoc O host não pode relatar sucesso com valor diferente de zero. */
  size_t quantidade_fatal() const {
    std::lock_guard<std::mutex> trava(mutex);
    size_t total = 0;
    for (const auto *sessao : sessoes)
      total += classificar_retencao_E3(*sessao) == SituacaoRetencaoE3::INDETERMINADO_FATAL;
    return total;
  }
};

/** Dono persistente do HOST, criado no primeiro uso e nunca destruído.
 * @return RegistroRetencaoE3& registro do processo
 * @llmdoc Alocação intencionalmente sem destrutor: nenhuma sessão retida é
 *   solta por teardown estático. */
inline RegistroRetencaoE3 &registro_retencao_E3() {
  static RegistroRetencaoE3 *const registro = new RegistroRetencaoE3();
  return *registro;
}

} // namespace cadeia_NPU_E3
