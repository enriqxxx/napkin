/**
 * Modo Turbo da NPU antes da montagem E3: solicitado via `xrt-smi` no Windows e via driver no Linux, com degradação
 * graciosa quando recusado pelo firmware/bateria/EC OEM e opção de omissão em `--eco-mode`.
 *
 * Responsabilidades:
 * - no Windows, executar o `xrt-smi` oficial sem shell ou elevação, recolhendo o processo filho e seus canais antes de
 *   retornar, inclusive em falhas de comando e de leitura;
 * - não abortar `SessaoE3::montar()` caso `xrt-smi configure --pmode turbo` ou a leitura de confirmação seja recusada
 *   pelo firmware, bateria, EC OEM ou política de privilégio — emitir `Warning:` em `stderr` e prosseguir com a sessão
 *   XRT válida;
 * - permitir pular o pedido de modo Turbo quando `--eco-mode` estiver ativo (`pular_turbo`, `EscopoModoEcoEnergiaE3`
 *   ou `NAPKIN_ECO_MODE=1`).
 *
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc O modo é do dispositivo identificado pelo BDF do owner XRT, validado estritamente antes de compor argumentos;
 *   não é QoS de contexto, garantia de clocks ou bloqueio de D3. A saída combinada é limitada em memória, mas drenada
 *   integralmente antes do retorno. O filho usa o diretório oficial AMD como diretório de trabalho, entrada `NUL`
 *   somente leitura e `--batch`, sem prompt interativo ou `--force`. Nenhuma operação estabelece fence HIP ou XRT.
 */
#pragma once

#include <atomic>
#include <cstdlib>

namespace cadeia_NPU_E3 {

/**
 * Contador thread-safe de escopos `--eco-mode` ativos que dispensam `xrt-smi configure --pmode turbo`.
 *
 * @return std::atomic<uint32_t>& contador global de escopos eco ativos
 * @llmdoc Permite que `CoordenadorPrefillE3::montar()` sinalize `--eco-mode` sem exigir alteração de assinatura nos
 *   chamadores intermediários de `exigir_energia_maxima_E3`.
 */
inline std::atomic<uint32_t>& contador_escopo_eco_energia_E3() noexcept {
  static std::atomic<uint32_t> contador{0u};
  return contador;
}

/**
 * Informa se o modo `--eco-mode` está ativo para a configuração de energia da NPU E3.
 *
 * @param pular_turbo flag explícita passada pelo chamador
 * @return bool verdadeiro quando `pular_turbo` é verdadeiro, há um `EscopoModoEcoEnergiaE3` ativo ou `NAPKIN_ECO_MODE=1`
 * @llmdoc Evita forçar `pmode=turbo` em perfis `< 40 W` (`--eco-mode`).
 */
inline bool deve_pular_turbo_energia_E3(bool pular_turbo = false) noexcept {
  if (pular_turbo) return true;
  if (contador_escopo_eco_energia_E3().load(std::memory_order_acquire) > 0u) return true;
  const char* env = std::getenv("NAPKIN_ECO_MODE");
  return (env != nullptr && env[0] == '1' && env[1] == '\0');
}

/**
 * Guarda RAII que marca `--eco-mode` ativo durante `SessaoE3::montar()`.
 *
 * @llmdoc Incrementa `contador_escopo_eco_energia_E3()` apenas quando `ativo == true` e reverte no destrutor.
 */
class EscopoModoEcoEnergiaE3 final {
  bool ativo_ = false;
public:
  /**
   * Abre o escopo eco opcional.
   * @param ativo verdadeiro quando a sessão está montando em `--eco-mode`
   */
  explicit EscopoModoEcoEnergiaE3(bool ativo) noexcept : ativo_(ativo) {
    if (ativo_) contador_escopo_eco_energia_E3().fetch_add(1u, std::memory_order_acq_rel);
  }
  EscopoModoEcoEnergiaE3(const EscopoModoEcoEnergiaE3&) = delete;
  EscopoModoEcoEnergiaE3& operator=(const EscopoModoEcoEnergiaE3&) = delete;
  /** Encerra o escopo eco opcional. */
  ~EscopoModoEcoEnergiaE3() {
    if (ativo_) contador_escopo_eco_energia_E3().fetch_sub(1u, std::memory_order_acq_rel);
  }
};

} // namespace cadeia_NPU_E3

#if defined(_WIN32)
#pragma push_macro("NOMINMAX")
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#pragma pop_macro("NOMINMAX")
#include "api_xrt_e3.h"
#include <array>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace cadeia_NPU_E3 {

/** Dono exclusivo de um recurso Win32 do condutor de energia.
 * @llmdoc Só fecha o recurso: não encerra processos nem representa fence. */
class DonoRecursoEnergiaE3 final {
  HANDLE recurso_ = nullptr;
public:
  /** Assume um recurso já aberto ou um estado vazio.
   * @param recurso recurso cuja propriedade é transferida
   * @return DonoRecursoEnergiaE3 dono exclusivo
   * @llmdoc Não chama o sistema operacional. */
  explicit DonoRecursoEnergiaE3(HANDLE recurso = nullptr) noexcept : recurso_(recurso) {}
  DonoRecursoEnergiaE3(const DonoRecursoEnergiaE3&) = delete;
  DonoRecursoEnergiaE3& operator=(const DonoRecursoEnergiaE3&) = delete;

  /** Fecha o recurso possuído.
   * @return void
   * @llmdoc O processo filho já foi recolhido pelo condutor antes deste fechamento. */
  ~DonoRecursoEnergiaE3() { fechar(); }

  /** Consulta o recurso sem transferir propriedade.
   * @return HANDLE recurso atual
   * @llmdoc Não cria herança nem duplica o recurso. */
  HANDLE obter() const noexcept { return recurso_; }

  /** Fecha uma vez e esvazia o dono.
   * @return void
   * @llmdoc Aceita o estado vazio e INVALID_HANDLE_VALUE. */
  void fechar() noexcept {
    if (recurso_ && recurso_ != INVALID_HANDLE_VALUE) CloseHandle(recurso_);
    recurso_ = nullptr;
  }
};

/** Falha explícita com a operação e o código original do Windows.
 * @param operacao chamada que falhou
 * @param codigo código capturado imediatamente após a falha
 * @return std::runtime_error diagnóstico sem consultar novamente GetLastError
 * @throws std::bad_alloc memória insuficiente para o diagnóstico
 * @llmdoc Não repete a operação nem altera privilégios. */
inline std::runtime_error erro_energia_E3(const char* operacao, DWORD codigo) {
  return std::runtime_error(std::string("E3 NPU power: ") + operacao +
      " failed; error_Win32=" + std::to_string(codigo));
}

/** Lista Win32 que restringe os recursos herdados pelo filho.
 * @llmdoc Usa a lista explícita do STARTUPINFOEX, nunca herança irrestrita. */
class ListaRecursosHerdadosEnergiaE3 final {
  LPPROC_THREAD_ATTRIBUTE_LIST lista_ = nullptr;
public:
  /** Prepara a herança somente do pipe de saída e da entrada NUL.
   * @param recursos dois recursos herdáveis pertencentes ao condutor
   * @return ListaRecursosHerdadosEnergiaE3 lista inicializada
   * @throws std::runtime_error dimensionamento, alocação ou lista recusados
   * @llmdoc Todos os recursos parciais são liberados antes de lançar exceção. */
  explicit ListaRecursosHerdadosEnergiaE3(std::array<HANDLE, 2>& recursos) {
    SIZE_T bytes = 0;
    const BOOL dimensionada = InitializeProcThreadAttributeList(nullptr, 1, 0, &bytes);
    const DWORD erro = GetLastError();
    if (dimensionada || erro != ERROR_INSUFFICIENT_BUFFER || !bytes)
      throw erro_energia_E3("size resource list", erro);
    lista_ = static_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(HeapAlloc(GetProcessHeap(), 0, bytes));
    if (!lista_) throw std::runtime_error("E3 NPU power: insufficient memory for resource list");
    if (!InitializeProcThreadAttributeList(lista_, 1, 0, &bytes)) {
      const DWORD codigo = GetLastError();
      HeapFree(GetProcessHeap(), 0, lista_);
      lista_ = nullptr;
      throw erro_energia_E3("initialize resource list", codigo);
    }
    if (!UpdateProcThreadAttribute(lista_, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
        recursos.data(), sizeof(recursos), nullptr, nullptr)) {
      const DWORD codigo = GetLastError();
      DeleteProcThreadAttributeList(lista_);
      HeapFree(GetProcessHeap(), 0, lista_);
      lista_ = nullptr;
      throw erro_energia_E3("restrict child resources", codigo);
    }
  }
  ListaRecursosHerdadosEnergiaE3(const ListaRecursosHerdadosEnergiaE3&) = delete;
  ListaRecursosHerdadosEnergiaE3& operator=(const ListaRecursosHerdadosEnergiaE3&) = delete;

  /** Libera a lista depois da criação do filho.
   * @return void
   * @llmdoc A lista não é dona dos recursos declarados. */
  ~ListaRecursosHerdadosEnergiaE3() {
    DeleteProcThreadAttributeList(lista_);
    HeapFree(GetProcessHeap(), 0, lista_);
  }

  /** Consulta a lista para o STARTUPINFOEX.
   * @return LPPROC_THREAD_ATTRIBUTE_LIST lista válida durante este escopo
   * @llmdoc Não transfere propriedade. */
  LPPROC_THREAD_ATTRIBUTE_LIST obter() const noexcept { return lista_; }
};

/** Executa uma chamada fixa do xrt-smi oficial e recolhe o processo.
 * @param argumentos argumentos fixos, sem entrada do usuário ou shell
 * @return std::string saída combinada de stdout e stderr, até 64 KiB
 * @throws std::runtime_error abertura, execução, leitura, recolhimento ou comando recusados
 * @throws std::bad_alloc memória insuficiente antes de criar ou depois de recolher o filho
 * @llmdoc Não aloca memória C++ entre CreateProcessW e o recolhimento. Drena até
 *   EOF mesmo se ultrapassar o limite; erro de leitura fecha o pipe antes da
 *   espera. Não usa timeout, retry, kill, arquivos temporários ou elevação. */
inline std::string executar_controle_energia_E3(const wchar_t* argumentos) {
  std::array<wchar_t, 32768> diretorio{};
  const UINT quantidade = GetSystemDirectoryW(diretorio.data(), DWORD(diretorio.size()));
  if (!quantidade) throw erro_energia_E3("GetSystemDirectoryW", GetLastError());
  if (quantidade >= diretorio.size())
    throw std::runtime_error("E3 NPU power: system directory exceeds capacity");
  const std::wstring diretorioAMD = std::wstring(diretorio.data()) + L"\\AMD";
  const std::wstring executavel = diretorioAMD + L"\\xrt-smi.exe";
  const std::wstring comando = L"\"" + executavel + L"\" " + argumentos;
  std::vector<wchar_t> linha(comando.begin(), comando.end());
  linha.push_back(L'\0');
  SECURITY_ATTRIBUTES seguranca{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
  HANDLE leituraBruta = nullptr, escritaBruta = nullptr;
  if (!CreatePipe(&leituraBruta, &escritaBruta, &seguranca, 0))
    throw erro_energia_E3("CreatePipe", GetLastError());
  DonoRecursoEnergiaE3 leitura(leituraBruta), escrita(escritaBruta);
  if (!SetHandleInformation(leitura.obter(), HANDLE_FLAG_INHERIT, 0))
    throw erro_energia_E3("SetHandleInformation", GetLastError());
  DonoRecursoEnergiaE3 entrada(CreateFileW(L"NUL", GENERIC_READ,
      FILE_SHARE_READ | FILE_SHARE_WRITE, &seguranca, OPEN_EXISTING, 0, nullptr));
  if (entrada.obter() == INVALID_HANDLE_VALUE)
    throw erro_energia_E3("open NUL input", GetLastError());
  std::array<HANDLE, 2> herdados{escrita.obter(), entrada.obter()};
  ListaRecursosHerdadosEnergiaE3 atributos(herdados);
  STARTUPINFOEXW inicio{};
  inicio.StartupInfo.cb = sizeof(inicio);
  inicio.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
  inicio.StartupInfo.hStdInput = entrada.obter();
  inicio.StartupInfo.hStdOutput = escrita.obter();
  inicio.StartupInfo.hStdError = escrita.obter();
  inicio.lpAttributeList = atributos.obter();
  PROCESS_INFORMATION processo{};
  std::array<char, 65536> capturada{};
  std::array<char, 4096> trecho{};
  size_t utilizados = 0;
  bool excedeu = false;
  DWORD erroLeitura = ERROR_SUCCESS;
  if (!CreateProcessW(executavel.c_str(), linha.data(), nullptr, nullptr, TRUE,
      EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW, nullptr, diretorioAMD.c_str(),
      &inicio.StartupInfo, &processo))
    throw erro_energia_E3("CreateProcessW xrt-smi", GetLastError());
  DonoRecursoEnergiaE3 filho(processo.hProcess), fio(processo.hThread);
  escrita.fechar();
  entrada.fechar();
  for (;;) {
    DWORD recebidos = 0;
    if (!ReadFile(leitura.obter(), trecho.data(), DWORD(trecho.size()), &recebidos, nullptr)) {
      const DWORD codigo = GetLastError();
      if (codigo != ERROR_BROKEN_PIPE) erroLeitura = codigo;
      break;
    }
    if (!recebidos) continue;
    const size_t disponiveis = capturada.size() - utilizados;
    const size_t copiar = recebidos < disponiveis ? size_t(recebidos) : disponiveis;
    for (size_t i = 0; i < copiar; ++i) capturada[utilizados + i] = trecho[i];
    utilizados += copiar;
    if (copiar != recebidos) excedeu = true;
  }
  leitura.fechar();
  const DWORD espera = WaitForSingleObject(filho.obter(), INFINITE);
  const DWORD erroEspera = espera == WAIT_FAILED ? GetLastError() : ERROR_SUCCESS;
  DWORD codigoFilho = 0;
  const BOOL consultado = espera == WAIT_OBJECT_0 && GetExitCodeProcess(filho.obter(), &codigoFilho);
  const DWORD erroConsulta = consultado ? ERROR_SUCCESS : GetLastError();
  if (espera != WAIT_OBJECT_0) throw erro_energia_E3("collect xrt-smi", erroEspera);
  if (!consultado) throw erro_energia_E3("GetExitCodeProcess", erroConsulta);
  if (erroLeitura != ERROR_SUCCESS) throw erro_energia_E3("read xrt-smi output", erroLeitura);
  if (excedeu) throw std::runtime_error("E3 NPU power: xrt-smi output exceeds 64 KiB; child reaped");
  std::string saida(capturada.data(), utilizados);
  if (codigoFilho != 0)
    throw std::runtime_error("E3 NPU power: xrt-smi returned code=" +
        std::to_string(codigoFilho) + "; output=" + saida);
  return saida;
}

/** Remove somente espaços ASCII das bordas de um campo do relatório.
 * @param campo linha, chave ou valor extraído do CLI
 * @return std::string_view campo sem espaços nas extremidades
 * @llmdoc Preserva conteúdo interno e caixa; não fabrica valor ausente. */
inline std::string_view aparar_campo_energia_E3(std::string_view campo) noexcept {
  const auto inicio = campo.find_first_not_of(" \t\r\n");
  if (inicio == std::string_view::npos) return {};
  return campo.substr(inicio, campo.find_last_not_of(" \t\r\n") - inicio + 1);
}

/** Exige uma única declaração Power Mode cujo valor real seja Turbo.
 * @param saida relatório original do xrt-smi
 * @return void
 * @throws std::runtime_error campo ausente, duplicado ou diferente de Turbo
 * @llmdoc Não usa o código de saída como confirmação do modo e não aceita
 *   correspondência parcial, modo presumido ou normalização que esconda divergência. */
inline void conferir_Turbo_energia_E3(std::string_view saida) {
  size_t campos = 0;
  bool confirmado = false;
  for (size_t inicio = 0; inicio < saida.size();) {
    const size_t fim = saida.find('\n', inicio);
    const auto linha = saida.substr(inicio, fim == std::string_view::npos ? fim : fim - inicio);
    const size_t separador = linha.find(':');
    if (separador != std::string_view::npos &&
        aparar_campo_energia_E3(linha.substr(0, separador)) == "Power Mode") {
      ++campos;
      confirmado = aparar_campo_energia_E3(linha.substr(separador + 1)) == "Turbo";
    }
    if (fim == std::string_view::npos) break;
    inicio = fim + 1;
  }
  if (campos != 1 || !confirmado)
    throw std::runtime_error("E3 NPU power: confirmation read requires a single Power Mode: Turbo; output=" +
        std::string(saida));
}

/** Confere o BDF PCI completo antes de usá-lo como argumento do CLI.
 * @param BDF identificador informado pelo próprio dispositivo XRT
 * @return void
 * @throws std::invalid_argument BDF fora de dddd:bb:dd.f ou com caracteres inválidos
 * @llmdoc Exige domínio de quatro hexadecimais, barramento e dispositivo de dois,
 *   função de um; não converte identificador ausente nem usa dispositivo padrão. */
inline void validar_BDF_energia_E3(std::string_view BDF) {
  if (BDF.size() != 12 || BDF[4] != ':' || BDF[7] != ':' || BDF[10] != '.')
    throw std::invalid_argument("E3 NPU power: BDF requires format dddd:bb:dd.f; recebido=" + std::string(BDF));
  for (size_t i = 0; i < BDF.size(); ++i) {
    if (i == 4 || i == 7 || i == 10) continue;
    const char caractere = BDF[i];
    if (!((caractere >= '0' && caractere <= '9') ||
          (caractere >= 'a' && caractere <= 'f') || (caractere >= 'A' && caractere <= 'F')))
      throw std::invalid_argument("E3 NPU power: BDF contains invalid character");
  }
  if (BDF[11] > '7' || BDF[8] > '1')
    throw std::invalid_argument("E3 NPU power: PCI device or function out of BDF range");
}

/** Solicita e confirma Turbo na NPU antes de adquirir contextos, BOs ou runs E3, degradando com `Warning:` se recusado.
 * @param dispositivo owner XRT já aberto, o mesmo que montará os programas E3
 * @param pular_turbo verdadeiro para omitir `xrt-smi configure --pmode turbo` (ex.: `--eco-mode`)
 * @return void
 * @throws std::invalid_argument quando o BDF PCI reportado pelo XRT está fora do formato `dddd:bb:dd.f`
 * @llmdoc Valida o BDF estritamente antes de qualquer chamada externa. Em `--eco-mode` (`deve_pular_turbo_energia_E3`),
 *   pula a elevação para Turbo mantendo o perfil de baixa potência da NPU. Caso `xrt-smi configure --pmode turbo` ou a
 *   confirmação `Power Mode: Turbo` seja recusada pelo firmware, bateria, EC OEM ou falta de privilégio, emite
 *   `Warning:` em `stderr` e prossegue com a sessão XRT válida sem abortar `SessaoE3::montar()`. */
inline void exigir_energia_maxima_E3(xrt::device& dispositivo, bool pular_turbo = false) {
  const std::string BDF = dispositivo.get_info<xrt::info::device::bdf>();
  validar_BDF_energia_E3(BDF);
  if (deve_pular_turbo_energia_E3(pular_turbo)) {
    std::fprintf(stderr, "RESULTADO NPU E3 power modo_confirmado=eco_mantido BDF=%s origem=eco_mode\n", BDF.c_str());
    std::fflush(stderr);
    return;
  }
  const std::wstring alvo(BDF.begin(), BDF.end());
  const std::wstring configurar = L"configure --batch -d " + alvo + L" --pmode turbo";
  const std::wstring consultar = L"examine --batch -d " + alvo + L" --report platform";
  try {
    (void)executar_controle_energia_E3(configurar.c_str());
    const auto saida = executar_controle_energia_E3(consultar.c_str());
    conferir_Turbo_energia_E3(saida);
    (void)std::fwrite(saida.data(), 1, saida.size(), stderr);
    std::fprintf(stderr,
                 "\nRESULTADO NPU E3 power modo_confirmado=turbo BDF=%s origem=xrt-smi escopo=dispositivo "
                 "restauracao_automatica=nao clocks_maximos_nao_garantidos=sim anti_idle_nao_garantido=sim\n",
                 BDF.c_str());
    std::fflush(stderr);
  } catch (const std::exception& erro) {
    std::fprintf(stderr,
                 "Warning: NPU E3 could not enable Turbo power mode via xrt-smi on %s (%s); "
                 "continuing with current NPU power mode.\n",
                 BDF.c_str(), erro.what());
    std::fflush(stderr);
  }
}

} // namespace cadeia_NPU_E3
#else
#include <cstdio>
#include <cstring>
#include "api_xrt_e3.h"

namespace cadeia_NPU_E3 {

/** Pede o Turbo ao driver Linux (salvo em `--eco-mode`) e registra no log o que ele respondeu, sem abortar em recusa.
 * @param dispositivo a NPU já aberta
 * @param pular_turbo verdadeiro para omitir `pedir_turbo()` em `--eco-mode`
 * @return void
 * @llmdoc Em `--eco-mode`, mantém o modo de potência corrente sem pedir Turbo. Fora do `--eco-mode`, se o driver
 *   `amdxdna` recusar a troca de modo (ex.: falta de privilégio, bateria ou EC OEM), emite `Warning:` em `stderr` e
 *   prossegue normalmente com a sessão XRT válida. */
inline void exigir_energia_maxima_E3(xrt::device& dispositivo, bool pular_turbo = false) {
  if (deve_pular_turbo_energia_E3(pular_turbo)) {
    std::fprintf(stderr, "RESULTADO NPU E3 power modo_pedido=eco_mantido resposta=skipped\n");
    std::fflush(stderr);
    return;
  }
  const int erro = dispositivo.pedir_turbo();
  if (erro != 0) {
    std::fprintf(stderr,
                 "Warning: NPU E3 could not enable Turbo power mode (%s); continuing with current NPU power mode.\n",
                 std::strerror(erro));
  }
  std::fprintf(stderr, "RESULTADO NPU E3 power modo_pedido=turbo resposta=%s\n", erro ? std::strerror(erro) : "ok");
  std::fflush(stderr);
}

} // namespace cadeia_NPU_E3
#endif
