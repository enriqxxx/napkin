/**
 * Árbitro inter-processos da NPU XDNA 2 para co-residência e execução simultânea multi-modelo (`128 GB`).
 *
 * Responsabilidades:
 * - serializar exclusivamente os pedaços de prefill grande (`M8B >= 2048` tokens) na NPU XDNA 2 entre processos
 *   `napkin-resident` distintos via mutex nomeado Win32 (`CreateMutexW(L"Global\\MK395.NPU.Prefill")` com verificação
 *   fail-loud via `OpenMutexW` em caso de `ERROR_ACCESS_DENIED`) no Windows e `flock` (`LOCK_EX`) em inode único global
 *   do host (`/sys/class/accel/accel0/device/uevent` quando o driver `amdxdna` está presente, ou
 *   `/tmp/mk395-npu-prefill.lock` aberto em `O_RDONLY | O_NOFOLLOW` compatível com `fs.protected_regular=2` entre
 *   sessões e UIDs) no Linux/POSIX;
 * - preservar a residência `_lr_urtp` dos pesos pré-formatados nos `8` MemTiles durante todo o pedaço `M8B` de um
 *   modelo sem disputa nem troca de contexto PDI com outro residente, enquanto o modelo irmão executa decode 100% na
 *   GPU RDNA 3.5 a `180+ tok/s` sem nunca adquirir esta trava;
 * - tratar posse abandonada (`WAIT_ABANDONED` no Win32 e fechamento automático do descritor pelo kernel no POSIX) para
 *   impedir deadlock caso um processo co-residente encerre abruptamente no meio de um prefill;
 * - oferecer `qos_contexto_xrt_E3(multi_residente)` (`cfg_param_type{}` vazio quando `multi_residente == true`,
 *   permitindo coexistência de múltiplos `xrt::hw_context` nos drivers XRT/amdxdna sem reserva exclusiva dos
 *   `50.000 GOPS`) e a guarda RAII `GuardaPrefillNPUMultiprocesso` pronta para plugar em 3 linhas em
 *   `montador_e3.hip.h`, `npu_mistral5_e3.hip.h` e `npu_glimmer15_e3.hip.h`.
 *
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc Header standalone C++17/20/HIP sem dependência obrigatória de HIP device code (`__HIP_DEVICE_COMPILE__` safe).
 *   Identificadores e documentação em português; mensagens de exceção em inglês.
 */
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(__HIP_DEVICE_COMPILE__)
#if defined(_WIN32)
#pragma push_macro("NOMINMAX")
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#pragma pop_macro("NOMINMAX")
#else
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#endif

namespace cadeia_NPU_E3 {

/** @llmdoc Nome global do mutex Win32 de serialização de pedaços `M8B >= 2048` entre processos co-residentes. */
inline constexpr const wchar_t *NOME_MUTEX_NPU_PREFILL_WIN32 = L"Global\\MK395.NPU.Prefill";

/** @llmdoc Fallback de sessão Win32 usado apenas quando `Global\` não existe (`ERROR_FILE_NOT_FOUND` em `OpenMutexW`) e falta `SeCreateGlobalPrivilege`. */
inline constexpr const wchar_t *NOME_MUTEX_NPU_PREFILL_LOCAL_WIN32 = L"Local\\MK395.NPU.Prefill";

/** @llmdoc Inode kernel-owned da NPU XDNA 2 (`root:root`, `0644`, único em toda a máquina independentemente de UID ou sessão). */
inline constexpr const char *CAMINHO_SYSFS_TRAVA_NPU_XDNA2_POSIX = "/sys/class/accel/accel0/device/uevent";

/** @llmdoc Caminho único global no host POSIX quando `amdxdna` sysfs não está presente (aberto em `O_RDONLY | O_NOFOLLOW` para atravessar `fs.protected_regular=2` entre sessões e UIDs). */
inline constexpr const char *CAMINHO_GLOBAL_TRAVA_NPU_PREFILL_POSIX = "/tmp/mk395-npu-prefill.lock";

#if !defined(__HIP_DEVICE_COMPILE__) && !defined(_WIN32)
/**
 * Resolve o caminho único em toda a máquina para a trava `flock` da NPU física no Linux/POSIX.
 *
 * @return std::string caminho absoluto único compartilhado por todos os processos do host
 * @llmdoc Não depende de `UID`, `XDG_RUNTIME_DIR` nem `NAPKIN_RUNTIME_DIR` (evitando que processos de login vs
 *   `systemd`/`cron` ou de usuários distintos abram travas separadas para a mesma NPU física). Prioriza o arquivo
 *   regular `root:root` `0644` `/sys/class/accel/accel0/device/uevent` exposto pelo kernel para a XDNA 2; na ausência
 *   do driver `amdxdna` (ex.: ambiente de teste sem sysfs `accel0`), usa `/tmp/mk395-npu-prefill.lock` com abertura em
 *   duas fases (`O_RDONLY | O_NOFOLLOW` sem `O_CREAT`, ou `O_CREAT | O_EXCL | O_RDONLY | O_NOFOLLOW` + `fchmod 0644`
 *   apenas no criador), imune a symlinks e compatível com `fs.protected_regular = 2` entre UIDs distintos.
 */
inline std::string resolver_caminho_padrao_trava_npu_posix() {
  struct stat st_sys {};
  if (::lstat(CAMINHO_SYSFS_TRAVA_NPU_XDNA2_POSIX, &st_sys) == 0 &&
      !S_ISLNK(st_sys.st_mode) && S_ISREG(st_sys.st_mode) && st_sys.st_uid == 0) {
    int flags_teste = O_RDONLY | O_NOFOLLOW;
#ifdef O_CLOEXEC
    flags_teste |= O_CLOEXEC;
#endif
    const int fd_teste = ::open(CAMINHO_SYSFS_TRAVA_NPU_XDNA2_POSIX, flags_teste);
    if (fd_teste >= 0) {
      (void)::close(fd_teste);
      return std::string(CAMINHO_SYSFS_TRAVA_NPU_XDNA2_POSIX);
    }
  }
  return std::string(CAMINHO_GLOBAL_TRAVA_NPU_PREFILL_POSIX);
}

/**
 * Abre com segurança um arquivo regular para `flock(LOCK_EX)` compartilhável por todos os processos do host.
 *
 * @param caminho caminho absoluto do arquivo de trava
 * @return int descritor aberto (`>= 0`) pronto para `flock`
 * @throws std::runtime_error se `caminho` for symlink, FIFO/dispositivo não regular ou inacessível (`EACCES`)
 * @llmdoc `flock(fd, LOCK_EX)` no Linux VFS opera sobre descritores `O_RDONLY`, e `fs.protected_regular=2` só
 *   restringe `open()` com `O_CREAT` em diretórios sticky (`01777`). Por isso:
 *   1) Tenta primeiro `open(caminho, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)` sem `O_CREAT` (funciona mesmo
 *      quando o arquivo em `/tmp` pertence a outro UID ou a `root` em `/sys`, e `O_NONBLOCK` impede bloqueio caso um
 *      FIFO tenha sido plantado antes da checagem `S_ISREG`);
 *   2) Apenas em `ENOENT`, cria atomicamente com `open(caminho, O_CREAT | O_EXCL | O_RDONLY | O_NOFOLLOW | O_CLOEXEC,
 *      0644)` e aplica `fchmod(fd, 0644)` exclusivamente sobre o inode recém-criado pelo próprio processo (ignorando
 *      `umask` restritiva sem jamais chamar `fchmod` em arquivo preexistente); se outro processo venceu a corrida
 *      (`EEXIST`), repete o passo 1.
 */
inline int abrir_arquivo_trava_npu_posix_seguro(const std::string &caminho) {
#ifndef O_NOFOLLOW
#error "ArbitroNPUMultiprocesso requires O_NOFOLLOW on POSIX platforms"
#endif
  int flags_leitura = O_RDONLY | O_NOFOLLOW;
#ifdef O_NONBLOCK
  flags_leitura |= O_NONBLOCK;
#endif
#ifdef O_CLOEXEC
  flags_leitura |= O_CLOEXEC;
#endif
  for (int tentativa = 0; tentativa < 4; ++tentativa) {
    int fd = ::open(caminho.c_str(), flags_leitura);
    bool criado_agora = false;
    if (fd < 0 && errno == ENOENT) {
      int flags_criar = O_CREAT | O_EXCL | O_RDONLY | O_NOFOLLOW;
#ifdef O_CLOEXEC
      flags_criar |= O_CLOEXEC;
#endif
      fd = ::open(caminho.c_str(), flags_criar, 0644);
      if (fd < 0 && errno == EEXIST) {
        continue;
      }
      criado_agora = (fd >= 0);
    }
    if (fd < 0) {
      const int err = errno;
      throw std::runtime_error("ArbitroNPUMultiprocesso: open(" + caminho +
                               ") failed: " + std::string(std::strerror(err)));
    }
    struct stat st_fd {};
    if (::fstat(fd, &st_fd) != 0) {
      const int err = errno;
      (void)::close(fd);
      throw std::runtime_error("ArbitroNPUMultiprocesso: fstat(" + caminho +
                               ") failed: " + std::string(std::strerror(err)));
    }
    if (!S_ISREG(st_fd.st_mode)) {
      (void)::close(fd);
      throw std::runtime_error(
          "ArbitroNPUMultiprocesso: refusing non-regular lock file at " + caminho);
    }
    if (criado_agora && (st_fd.st_mode & 0777) != 0644) {
      if (::fchmod(fd, 0644) != 0) {
        const int err = errno;
        (void)::close(fd);
        throw std::runtime_error("ArbitroNPUMultiprocesso: fchmod(0644, " + caminho +
                                 ") failed: " + std::string(std::strerror(err)));
      }
    }
    return fd;
  }
  throw std::runtime_error("ArbitroNPUMultiprocesso: concurrent creation race did not converge for " + caminho);
}
#endif

/** @llmdoc Limiar mínimo em tokens (`M8B >= 2048`) a partir do qual o pedaço de prefill toma a trava inter-processos. */
inline constexpr uint32_t LIMIAR_TOKENS_M8B_ARBITRO_NPU = 2048u;

/** @llmdoc Prazo padrão de aquisição de uma fatia `M8B` na NPU (`120.000 ms` = `120 s`). */
inline constexpr uint32_t PRAZO_PADRAO_FATIA_NPU_MS = 120000u;

/**
 * Contador thread-safe de escopos `multi_residente=1` ativos neste processo.
 *
 * @return std::atomic<uint32_t>& contador atômico global do processo
 * @llmdoc Permite propagar `multi_residente=1` para `SessaoE3::ProgramaCarregado::montar()` e sessões E3 irmãs sem
 *   quebrar assinaturas legadas de montagem.
 */
inline std::atomic<uint32_t> &contador_escopo_multi_residente_E3() noexcept {
  static std::atomic<uint32_t> contador{0u};
  return contador;
}

/**
 * Informa se o modo co-residente multi-processo (`multi_residente=1`) está ativo neste processo.
 *
 * @param flag_explicita flag `multi_residente` explícita da sessão atual
 * @return bool verdadeiro quando `flag_explicita` é verdadeiro, há um `EscopoMultiResidenteE3` ativo ou
 *   `NAPKIN_MULTI_RESIDENTE=1`
 */
inline bool multi_residente_ativo_E3(bool flag_explicita = false) noexcept {
  if (flag_explicita) return true;
  if (contador_escopo_multi_residente_E3().load(std::memory_order_acquire) > 0u) return true;
  const char *env = std::getenv("NAPKIN_MULTI_RESIDENTE");
  return (env != nullptr && env[0] == '1' && env[1] == '\0');
}

/**
 * Guarda RAII que sinaliza `multi_residente=1` durante a abertura de `xrt::hw_context` em sessões co-residentes.
 */
class EscopoMultiResidenteE3 final {
  bool ativo_ = false;

public:
  /**
   * Abre o escopo `multi_residente`.
   * @param ativo verdadeiro quando `multi_residente=1` foi passado no `argv` da troca
   */
  explicit EscopoMultiResidenteE3(bool ativo) noexcept : ativo_(ativo) {
    if (ativo_) contador_escopo_multi_residente_E3().fetch_add(1u, std::memory_order_acq_rel);
  }
  EscopoMultiResidenteE3(const EscopoMultiResidenteE3 &) = delete;
  EscopoMultiResidenteE3 &operator=(const EscopoMultiResidenteE3 &) = delete;

  /** Reverte o incremento ao sair do escopo. */
  ~EscopoMultiResidenteE3() {
    if (ativo_) contador_escopo_multi_residente_E3().fetch_sub(1u, std::memory_order_acq_rel);
  }
};

/**
 * Armazenamento atômico em milésimos de GiB do teto cooperativo `orcamento_ram_gb` da sessão E3 corrente.
 *
 * @return std::atomic<uint64_t>& valor em `round(ram_gb * 1024.0)` (`0` = sem teto explícito)
 */
inline std::atomic<uint64_t> &orcamento_ram_mili_gib_escopo_E3() noexcept {
  static std::atomic<uint64_t> valor{0ull};
  return valor;
}

/**
 * Devolve o teto cooperativo `orcamento_ram_gb` ativo neste processo (`0.0` quando não configurado).
 *
 * @return double teto de RAM em GiB para `calcular_orcamento_bo_E3`, ou `0.0`
 */
inline double orcamento_ram_gb_ativo_E3() noexcept {
  const uint64_t cod = orcamento_ram_mili_gib_escopo_E3().load(std::memory_order_acquire);
  return (cod > 0ull) ? (static_cast<double>(cod) / 1024.0) : 0.0;
}

/**
 * Armazenamento atômico em milésimos de GiB da amostra única de RAM livre pós-pesos ancorada na abertura da `SessaoTroca`.
 *
 * @return std::atomic<uint64_t>& valor em `round(livre_gb * 1024.0)` (`0` = ainda não amostrado nesta sessão)
 * @llmdoc Garante que todas as chamadas de `calcular_orcamento_bo_E3()` na mesma sessão (`ler_opcoes`, reserva,
 *   coordenador e montagem) enxerguem exatamente a mesma decisão determinística, sendo zerado ao sair de `EscopoOrcamentoRamE3`.
 */
inline std::atomic<uint64_t> &ram_livre_ancorada_mili_gib_escopo_E3() noexcept {
  static std::atomic<uint64_t> valor{0ull};
  return valor;
}

/**
 * Guarda RAII que propaga `orcamento_ram_gb` da `SessaoTroca` para todas as chamadas `calcular_orcamento_bo_E3()`
 * e limpa a âncora de RAM livre ao encerrar a sessão.
 */
class EscopoOrcamentoRamE3 final {
  uint64_t anterior_ = 0ull;
  bool ativo_ = false;

public:
  /**
   * Define o teto cooperativo de RAM em GiB enquanto a troca estiver ativa.
   * @param ram_gb valor `orcamento_ram_gb` (`<= 0.0` mantém o estado atual inalterado)
   */
  explicit EscopoOrcamentoRamE3(double ram_gb) noexcept {
    if (ram_gb > 0.0) {
      const uint64_t cod = static_cast<uint64_t>(ram_gb * 1024.0 + 0.5);
      if (cod > 0ull) {
        anterior_ = orcamento_ram_mili_gib_escopo_E3().exchange(cod, std::memory_order_acq_rel);
        ativo_ = true;
      }
    }
  }
  EscopoOrcamentoRamE3(const EscopoOrcamentoRamE3 &) = delete;
  EscopoOrcamentoRamE3 &operator=(const EscopoOrcamentoRamE3 &) = delete;

  /** Restaura o valor anterior e libera a âncora de RAM livre ao encerrar a troca. */
  ~EscopoOrcamentoRamE3() {
    if (ativo_) orcamento_ram_mili_gib_escopo_E3().store(anterior_, std::memory_order_release);
    ram_livre_ancorada_mili_gib_escopo_E3().store(0ull, std::memory_order_release);
  }
};

/**
 * Seleciona o mapa `QoS` de `xrt::hw_context` conforme o modo single-model (`gops=50000`) ou co-residente (`{}`).
 *
 * @tparam MapaQoS tipo `xrt::hw_context::cfg_param_type`
 * @param multi_residente verdadeiro quando `multi_residente=1` está ativo
 * @param gops_exclusivo pedido de GOPS em modo de modelo único (`50000u` na XDNA 2)
 * @return MapaQoS mapa vazio `{}` em co-residência (evitando reserva exclusiva de colunas da XDNA 2) ou `{{"gops", gops_exclusivo}}`
 */
template <typename MapaQoS>
inline MapaQoS selecionar_qos_hw_context_E3(bool multi_residente, uint32_t gops_exclusivo = 50000u) {
  if (multi_residente_ativo_E3(multi_residente)) {
    return MapaQoS{};
  }
  return MapaQoS{{"gops", gops_exclusivo}};
}

/**
 * Árbitro inter-processos que serializa fatias `M8B >= 2048` na NPU XDNA 2 mantendo decode GPU concorrente livre.
 *
 * @llmdoc Singleton por processo (ou instância dedicada em testes com nome/caminho customizado). Combina um
 *   `std::timed_mutex` intra-processo com o primitivo inter-processos do SO (`CreateMutexW` no Windows ou `flock` em
 *   `/tmp/mk395-npu-prefill.lock` no POSIX).
 */
class ArbitroNPUMultiprocesso final {
#if !defined(__HIP_DEVICE_COMPILE__)
#if defined(_WIN32)
  HANDLE mutex_os_ = nullptr;
  std::wstring nome_win32_;
#else
  int fd_lock_ = -1;
  std::string caminho_posix_;
#endif
  std::mutex mutex_abertura_;
  std::timed_mutex mutex_intraprocesso_;
  std::atomic<uint64_t> fatias_adquiridas_{0ull};
  std::atomic<uint64_t> recuperacoes_abandonadas_{0ull};
#endif

public:
  /**
   * Constrói o árbitro com os identificadores padrão de produção (`Global\MK395.NPU.Prefill` / `/tmp/mk395-npu-prefill.lock`).
   *
   * @param caminho_posix_override caminho alternativo do arquivo de lock no POSIX (para testes isolados)
   * @param nome_win32_override nome alternativo do mutex no Windows (para testes isolados)
   */
  explicit ArbitroNPUMultiprocesso(
      const char *caminho_posix_override = nullptr,
      const wchar_t *nome_win32_override = nullptr) {
#if !defined(__HIP_DEVICE_COMPILE__)
#if defined(_WIN32)
    (void)caminho_posix_override;
    nome_win32_ = (nome_win32_override && nome_win32_override[0] != L'\0')
                      ? std::wstring(nome_win32_override)
                      : std::wstring(NOME_MUTEX_NPU_PREFILL_WIN32);
#else
    (void)nome_win32_override;
    const char *env_lock = std::getenv("NAPKIN_NPU_PREFILL_LOCK_PATH");
    if (caminho_posix_override && caminho_posix_override[0] != '\0') {
      caminho_posix_ = caminho_posix_override;
    } else if (env_lock && env_lock[0] != '\0') {
      caminho_posix_ = env_lock;
    } else {
      caminho_posix_ = resolver_caminho_padrao_trava_npu_posix();
    }
#endif
#else
    (void)caminho_posix_override;
    (void)nome_win32_override;
#endif
  }

  ArbitroNPUMultiprocesso(const ArbitroNPUMultiprocesso &) = delete;
  ArbitroNPUMultiprocesso &operator=(const ArbitroNPUMultiprocesso &) = delete;

  /** Fecha o recurso de sincronização do SO ao encerrar o processo. */
  ~ArbitroNPUMultiprocesso() noexcept {
#if !defined(__HIP_DEVICE_COMPILE__)
#if defined(_WIN32)
    if (mutex_os_ != nullptr) {
      (void)CloseHandle(mutex_os_);
      mutex_os_ = nullptr;
    }
#else
    if (fd_lock_ >= 0) {
      (void)::close(fd_lock_);
      fd_lock_ = -1;
    }
#endif
#endif
  }

  /**
   * Instância compartilhada do processo atual.
   *
   * @return ArbitroNPUMultiprocesso& singleton thread-safe do processo
   */
  static ArbitroNPUMultiprocesso &global() {
    static ArbitroNPUMultiprocesso instancia;
    return instancia;
  }

  /**
   * Garante que o handle Win32 ou descritor POSIX do árbitro esteja aberto de forma segura.
   *
   * @return void
   * @throws std::runtime_error se o SO recusar a criação/abertura da primitiva inter-processos, se existir mutex
   *   `Global\` com DACL incompatível no Windows, ou se o caminho POSIX for symlink, não regular ou inacessível
   * @llmdoc No Windows, `ERROR_ACCESS_DENIED` em `CreateMutexW(Global\...)` consulta `OpenMutexW`: só cai para
   *   `Local\...` quando `OpenMutexW` retorna `ERROR_FILE_NOT_FOUND` (falta de `SeCreateGlobalPrivilege` sem objeto
   *   global existente), falhando alto se o mutex global já existir em outra conta. No POSIX, delega para
   *   `abrir_arquivo_trava_npu_posix_seguro`, abrindo com `O_RDONLY | O_NOFOLLOW` (e `O_CREAT | O_EXCL` + `fchmod 0644`
   *   apenas na primeira criação) para funcionar de forma idêntica entre sessões e UIDs sob `fs.protected_regular=2`.
   */
  void garantir_aberto() {
#if !defined(__HIP_DEVICE_COMPILE__)
    std::lock_guard<std::mutex> trava(mutex_abertura_);
#if defined(_WIN32)
    if (mutex_os_ != nullptr) return;
    HANDLE h = CreateMutexW(nullptr, FALSE, nome_win32_.c_str());
    if (h == nullptr) {
      const DWORD err_create = GetLastError();
      if (err_create == ERROR_ACCESS_DENIED && nome_win32_ == NOME_MUTEX_NPU_PREFILL_WIN32) {
        HANDLE h_open = OpenMutexW(SYNCHRONIZE | MUTEX_MODIFY_STATE, FALSE, NOME_MUTEX_NPU_PREFILL_WIN32);
        if (h_open != nullptr) {
          h = h_open;
        } else {
          const DWORD err_open = GetLastError();
          if (err_open == ERROR_ACCESS_DENIED) {
            throw std::runtime_error(
                "ArbitroNPUMultiprocesso: Global\\MK395.NPU.Prefill already exists in another process with "
                "incompatible DACL (OpenMutexW ERROR_ACCESS_DENIED); refusing unsafe fallback to Local\\");
          }
          if (err_open == ERROR_FILE_NOT_FOUND) {
            h = CreateMutexW(nullptr, FALSE, NOME_MUTEX_NPU_PREFILL_LOCAL_WIN32);
            if (h == nullptr) {
              const DWORD cod_local = GetLastError();
              throw std::runtime_error(
                  "ArbitroNPUMultiprocesso: CreateMutexW(Local\\MK395.NPU.Prefill) failed (Win32=" +
                  std::to_string(cod_local) + ")");
            }
          } else {
            throw std::runtime_error(
                "ArbitroNPUMultiprocesso: OpenMutexW(Global\\MK395.NPU.Prefill) failed (Win32=" +
                std::to_string(err_open) + ")");
          }
        }
      } else {
        throw std::runtime_error("ArbitroNPUMultiprocesso: CreateMutexW failed (Win32=" +
                                 std::to_string(err_create) + ")");
      }
    }
    mutex_os_ = h;
#else
    if (fd_lock_ >= 0) return;
    fd_lock_ = abrir_arquivo_trava_npu_posix_seguro(caminho_posix_);
#endif
#endif
  }

#if !defined(__HIP_DEVICE_COMPILE__) && !defined(_WIN32)
  /**
   * Caminho efetivo do arquivo de trava `flock` usado por esta instância no POSIX.
   *
   * @return const std::string& caminho absoluto resolvido
   */
  const std::string &caminho_posix() const noexcept { return caminho_posix_; }
#endif

  /**
   * Adquire a posse exclusiva da NPU para um pedaço de prefill `M8B >= 2048`.
   *
   * @param prazo_ms tempo máximo de espera em milissegundos (`PRAZO_PADRAO_FATIA_NPU_MS` por padrão)
   * @return void
   * @throws std::runtime_error em timeout ou erro do SO
   */
  void adquirir(uint32_t prazo_ms = PRAZO_PADRAO_FATIA_NPU_MS) {
#if !defined(__HIP_DEVICE_COMPILE__)
    garantir_aberto();
    if (!mutex_intraprocesso_.try_lock_for(std::chrono::milliseconds(prazo_ms))) {
      throw std::runtime_error("ArbitroNPUMultiprocesso: timed out waiting for intra-process NPU prefill lock (" +
                               std::to_string(prazo_ms) + " ms)");
    }
#if defined(_WIN32)
    const DWORD espera = WaitForSingleObject(mutex_os_, static_cast<DWORD>(prazo_ms));
    if (espera == WAIT_ABANDONED) {
      recuperacoes_abandonadas_.fetch_add(1ull, std::memory_order_relaxed);
      std::fprintf(stderr,
                   "NPU E3 notice: recovered abandoned Global\\MK395.NPU.Prefill mutex from exited peer process\n");
      std::fflush(stderr);
    } else if (espera != WAIT_OBJECT_0) {
      const DWORD cod = (espera == WAIT_FAILED) ? GetLastError() : espera;
      mutex_intraprocesso_.unlock();
      throw std::runtime_error("ArbitroNPUMultiprocesso: WaitForSingleObject failed or timed out (status=" +
                               std::to_string(cod) + ")");
    }
#else
    const auto inicio = std::chrono::steady_clock::now();
    const auto limite = inicio + std::chrono::milliseconds(prazo_ms);
    while (true) {
      if (::flock(fd_lock_, LOCK_EX | LOCK_NB) == 0) {
        break;
      }
      const int err = errno;
      if (err == EINTR) continue;
      if (err != EWOULDBLOCK && err != EAGAIN) {
        mutex_intraprocesso_.unlock();
        throw std::runtime_error("ArbitroNPUMultiprocesso: flock(LOCK_EX) failed: " +
                                 std::string(std::strerror(err)));
      }
      if (std::chrono::steady_clock::now() >= limite) {
        mutex_intraprocesso_.unlock();
        throw std::runtime_error("ArbitroNPUMultiprocesso: timed out after " + std::to_string(prazo_ms) +
                                 " ms waiting for POSIX NPU prefill flock (" + caminho_posix_ + ")");
      }
      ::usleep(1000);
    }
#endif
    fatias_adquiridas_.fetch_add(1ull, std::memory_order_relaxed);
#else
    (void)prazo_ms;
#endif
  }

  /**
   * Libera a posse exclusiva da NPU ao concluir o pedaço `M8B` de prefill.
   *
   * @return void
   */
  void liberar() noexcept {
#if !defined(__HIP_DEVICE_COMPILE__)
#if defined(_WIN32)
    if (mutex_os_ != nullptr) {
      (void)ReleaseMutex(mutex_os_);
    }
#else
    if (fd_lock_ >= 0) {
      while (::flock(fd_lock_, LOCK_UN) != 0 && errno == EINTR) {
      }
    }
#endif
    mutex_intraprocesso_.unlock();
#endif
  }

  /** Total acumulado de fatias `M8B >= 2048` serializadas por esta instância. */
  uint64_t fatias_adquiridas() const noexcept {
#if !defined(__HIP_DEVICE_COMPILE__)
    return fatias_adquiridas_.load(std::memory_order_relaxed);
#else
    return 0ull;
#endif
  }

  /** Quantidade de recuperações de `WAIT_ABANDONED` observadas no Windows. */
  uint64_t recuperacoes_abandonadas() const noexcept {
#if !defined(__HIP_DEVICE_COMPILE__)
    return recuperacoes_abandonadas_.load(std::memory_order_relaxed);
#else
    return 0ull;
#endif
  }
};

/**
 * Guarda RAII de 1 linha para serializar pedaços `M8B >= 2048` na NPU XDNA 2 em `montador_e3.hip.h`,
 * `npu_mistral5_e3.hip.h` e `npu_glimmer15_e3.hip.h`.
 *
 * @llmdoc Só toma o lock inter-processos quando `multi_residente_ativo_E3(multi_residente)` é verdadeiro E
 *   `m_tokens >= LIMIAR_TOKENS_M8B_ARBITRO_NPU` (`2048`). Em modelo único (`multi_residente == false`) ou em passos
 *   curtos / decode (`m_tokens < 2048`), tem custo zero (nenhuma syscall).
 */
class GuardaPrefillNPUMultiprocesso final {
  ArbitroNPUMultiprocesso *arbitro_ = nullptr;
  bool tomada_ = false;

public:
  /**
   * Adquire condicionalmente a trava inter-processos da NPU para o pedaço `m_tokens`.
   *
   * @param multi_residente flag `multi_residente` da sessão (ou `false` para consultar `EscopoMultiResidenteE3`/env)
   * @param m_tokens quantidade de tokens do pedaço de prefill atual
   * @param arbitro instância do árbitro (`ArbitroNPUMultiprocesso::global()` por padrão)
   * @param prazo_ms timeout máximo de espera em milissegundos
   */
  GuardaPrefillNPUMultiprocesso(
      bool multi_residente,
      uint32_t m_tokens,
      ArbitroNPUMultiprocesso &arbitro = ArbitroNPUMultiprocesso::global(),
      uint32_t prazo_ms = PRAZO_PADRAO_FATIA_NPU_MS) {
    if (m_tokens >= LIMIAR_TOKENS_M8B_ARBITRO_NPU && multi_residente_ativo_E3(multi_residente)) {
      arbitro.adquirir(prazo_ms);
      arbitro_ = &arbitro;
      tomada_ = true;
    }
  }

  GuardaPrefillNPUMultiprocesso(const GuardaPrefillNPUMultiprocesso &) = delete;
  GuardaPrefillNPUMultiprocesso &operator=(const GuardaPrefillNPUMultiprocesso &) = delete;

  /** Construtor de movimento para retorno por valor. */
  GuardaPrefillNPUMultiprocesso(GuardaPrefillNPUMultiprocesso &&outra) noexcept
      : arbitro_(outra.arbitro_), tomada_(outra.tomada_) {
    outra.arbitro_ = nullptr;
    outra.tomada_ = false;
  }

  /** Atribuição por movimento liberando eventual posse anterior. */
  GuardaPrefillNPUMultiprocesso &operator=(GuardaPrefillNPUMultiprocesso &&outra) noexcept {
    if (this != &outra) {
      destravar();
      arbitro_ = outra.arbitro_;
      tomada_ = outra.tomada_;
      outra.arbitro_ = nullptr;
      outra.tomada_ = false;
    }
    return *this;
  }

  /** Libera antecipadamente a trava da NPU antes do fim do escopo léxico, se tomada. */
  void destravar() noexcept {
    if (tomada_ && arbitro_ != nullptr) {
      arbitro_->liberar();
      arbitro_ = nullptr;
      tomada_ = false;
    }
  }

  /** Informa se esta guarda detém atualmente a trava inter-processos da NPU. */
  bool ativa() const noexcept { return tomada_; }

  /** Destrutor RAII infalível. */
  ~GuardaPrefillNPUMultiprocesso() noexcept { destravar(); }
};

} // namespace cadeia_NPU_E3
