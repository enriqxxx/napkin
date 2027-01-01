"""Inspeção de firmware/BIOS AGESA (Windows) e fixação automática de `FCLK` / inspeção de `PMFW` (Linux) na Strix Halo
(`gfx1151`) para uso seguro da NPU XDNA 2 na subida dos motores e no `napkin doctor`.

Responsabilidades:
- detectar na subida (`napkin resident` e `napkin serve`) e no `napkin doctor` se uma APU AMD Ryzen AI Max / Strix Halo
  (`gfx1151`) está sujeita ao defeito de firmware de transição dinâmica de clock do Data Fabric sob tráfego simultâneo
  GPU + NPU (`PMFW < 10.100.8.0`, `ROCm/TheRock #8709`);
- no Windows 11 (`gfx1151`), inspecionar `HKLM\\HARDWARE\\DESCRIPTION\\System\\BIOS` e a string
  `StrixHaloPI-FP11 <ver>` nas tabelas brutas SMBIOS (`MSSmBios_RawSMBIOSTables`, sem exigir privilégio de
  administrador): somente quando `AGESA StrixHaloPI-FP11 <= 1.0.0.2` (antes de `1.0.0.2b`), emitir banner visível e
  ativar subida automática sem NPU (`--no-npu`); se não for possível ler ou identificar o AGESA, emitir aviso visível
  e subir com a NPU habilitada;
- no Linux nativo (`gfx1151`), inspecionar `fw_version/smc_fw_version` (`PMFW`), o SMBIOS/DMI do Linux quando `PMFW`
  estiver ausente (`StrixHaloPI-FP11`), `power_dpm_force_performance_level` e `pp_dpm_fclk` no cartão DRM da APU
  integrada, distinguindo três estados:
  * **confirmado corrigido** (`PMFW >= 10.100.8.0` ou `AGESA >= 1.0.0.2b`): não força `FCLK` e não emite aviso;
  * **confirmado defeituoso** (`PMFW < 10.100.8.0` ou `AGESA StrixHaloPI-FP11 <= 1.0.0.2` sem `PMFW` legível): na
    subida com NPU ativa (`not --no-npu`), emite sempre banner `WARNING` em `stderr`, salva atomicamente o modo DPM
    anterior em `dados/fclk-npu-linux.json` (somente se o `FCLK` ainda não estava fixado externamente no topo), **força**
    `power_dpm_force_performance_level = manual` e `pp_dpm_fclk` no maior nível (`2000 MHz`, direto via `sysfs` ou
    elevando via `sudo tee`), aguarda `*` estabilizar no topo, cancela a subida com `SystemExit` limpo caso a fixação
    falhe (salvo `--force-npu`, que avisa e prossegue), e restaura o estado anterior ao descarregar o último residente
    NPU (usando `sudo tee` interativo se o ticket `sudo` tiver expirado num TTY);
  * **indeterminado / ilegível** (`smc_fw_version` ausente/ilegível e `AGESA` ilegível no DMI sem root ou sem string
    `StrixHaloPI-FP11`): não força `FCLK`, mas emite banner `WARNING` explícito em `stderr` na subida (e `warn` no
    `napkin doctor`) quando o `FCLK` ainda não estiver travado em `2000 MHz`;
  * no `napkin doctor`, operar em modo 100% somente-leitura, relendo `pp_dpm_fclk` por alguns segundos quando `manual`
    acabou de ser aplicado e o marcador `*` ainda está estabilizando;
- arbitrar as flags explícitas `--no-npu` e `--force-npu` e recusar combinações incompatíveis (`--no-npu` + `--force-npu`
  ou modo sem NPU + `--eco-mode`).

@package napkin
@llmdoc Identificadores e `@llmdoc` em português; mensagens exibidas ao usuário em `en-US`. No Windows permanece 100%
        somente-leitura; no Linux só escreve em `power_dpm_force_performance_level` / `pp_dpm_fclk` na subida real com
        NPU ativa (nunca no `doctor` nem em `--dry-run` nem com `--no-npu`), preservando intacta qualquer trava externa
        pré-existente.
"""

from __future__ import annotations

import contextlib
import errno
import json
import os
import re
import secrets
import shutil
import stat
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .plataforma import eh_windows

LIMIAR_PMFW_CORRIGIDO = (10, 100, 8, 0)
"""Primeira versão de PMFW da Strix Halo que corrige o crash de Data Fabric GPU + NPU (`10.100.8.0`, `TheRock #8709`)."""

PRIMEIRO_AGESA_CORRIGIDO = ((1, 0, 0, 2), "b")
"""Primeira versão `StrixHaloPI-FP11` com PMFW `>= 10.100.8.0` corrigido no Windows (`1.0.0.2b+`)."""

NOME_ARQUIVO_GUARDA_FCLK_LINUX = "fclk-npu-linux.json"
"""Arquivo atômico em `dados/` com o estado DPM/FCLK anterior salvo pelo NAPKIN ao travar o FCLK no Linux."""

NOME_ARQUIVO_LEASES_FCLK_LINUX = "leases-fclk-npu-linux.json"
"""Arquivo atômico em `dados/` com detentores transitórios `(instancia, PID, criacao_FILETIME)` durante cargas com NPU."""

NOME_ARQUIVO_TRAVA_FCLK_LINUX = ".fclk-npu-linux.lock"
"""Arquivo de trava entre processos (`fcntl.flock`) para serializar leases, fixação e restauração do FCLK no Linux."""

_TRAVA_THREAD_FCLK = threading.RLock()
"""Trava reentrante intra-processo que acompanha `fcntl.flock` entre processos em `_trava_arquivo_fclk_linux`."""

_CONTADORES_TRAVA_FCLK: dict[Path, list[Any]] = {}
"""Estado `[profundidade, arquivo_aberto]` por caminho de `.fclk-npu-linux.lock` resolvido."""

PRAZO_ESTABILIZACAO_FCLK_SUBIDA_S = 15.0
"""Tempo máximo (em segundos) aguardando o marcador `*` estabilizar no maior índice de `pp_dpm_fclk` após fixação."""

PRAZO_ESTABILIZACAO_FCLK_DOCTOR_S = 3.0
"""Janela de releitura no `napkin doctor` quando `dpm='manual'` já foi aplicado e o `FCLK` ainda está subindo."""

INTERVALO_POLL_FCLK_S = 0.25
"""Intervalo entre releituras de `pp_dpm_fclk` durante a estabilização do clock do Data Fabric."""

_RE_AGESA_STRIX_HALO = re.compile(
    rb"StrixHaloPI-FP11\s+([0-9]+(?:\.[0-9]+){2,3}[A-Za-z0-9_-]*)",
    re.IGNORECASE,
)
_RE_VERSAO_AGESA = re.compile(r"^\s*(\d+)\.(\d+)\.(\d+)(?:\.(\d+))?([A-Za-z0-9_-]*)\s*$")
_RE_LINHA_FCLK = re.compile(r"^\s*(\d+)\s*:\s*(\d+)\s*Mhz\s*(\*)?\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class DiagnosticoSegurancaNPU:
    """Resultado da avaliação de segurança de firmware/FCLK para uso da NPU XDNA 2 na subida e no `doctor`.

    @llmdoc `desativar_npu_automatico` só vale `True` no Windows 11 (`gfx1151`) quando o AGESA é comprovadamente
            `<= 1.0.0.2`. No Linux (`gfx1151`), quando `PMFW < 10.100.8.0` e o `FCLK` está solto, `desativar_npu_automatico`
            vale `False` e `precisa_fixar_fclk_linux` vale `True`: a subida trava o `FCLK` automaticamente no topo (ou
            recusa subir se não conseguir), nunca desligando a NPU calada.
    """

    eh_strix_halo: bool
    desativar_npu_automatico: bool
    motivo_curto: str = ""
    correcao_recomendada: str = ""
    banner_aviso: str = ""
    agesa_detectado: str | None = None
    pmfw_detectado: str | None = None
    fclk_estado: str | None = None
    precisa_fixar_fclk_linux: bool = False
    firmware_indeterminado_linux: bool = False
    fclk_gravavel_linux: bool = False
    cartao_drm_linux: str | None = None
    fclk_indice_topo: int | None = None
    fclk_mhz_topo: int | None = None


def caminho_guarda_fclk_linux(pasta_dados: Path) -> Path:
    """Devolve o caminho de `dados/fclk-npu-linux.json` usado para restaurar o DPM do FCLK ao descarregar no Linux.

    @param pasta_dados Pasta `dados/` ou `dados/residente/`.
    @return Path Caminho calculado na raiz `dados/`.
    """
    base = pasta_dados.parent if pasta_dados.name == "residente" else pasta_dados
    return base / NOME_ARQUIVO_GUARDA_FCLK_LINUX


def caminho_leases_fclk_linux(pasta_dados: Path) -> Path:
    """Devolve o caminho de `dados/leases-fclk-npu-linux.json` que protege cargas concorrentes de residentes NPU.

    @param pasta_dados Pasta `dados/` ou `dados/residente/`.
    @return Path Caminho calculado na raiz `dados/`.
    """
    base = pasta_dados.parent if pasta_dados.name == "residente" else pasta_dados
    return base / NOME_ARQUIVO_LEASES_FCLK_LINUX


def caminho_trava_fclk_linux(pasta_dados: Path) -> Path:
    """Devolve o caminho de `dados/.fclk-npu-linux.lock` usado para exclusão mútua POSIX entre processos.

    @param pasta_dados Pasta `dados/` ou `dados/residente/`.
    @return Path Caminho do arquivo de trava na raiz `dados/`.
    """
    base = pasta_dados.parent if pasta_dados.name == "residente" else pasta_dados
    return base / NOME_ARQUIVO_TRAVA_FCLK_LINUX


def _uid_gid_usuario_sudo_linux() -> tuple[int, int] | None:
    """Resolve `(pw_uid, pw_gid)` de `SUDO_USER` quando o processo atual roda como `uid 0` sob `sudo` no Linux.

    @return tuple[int, int] | None `(uid, gid)` não-root do usuário invocador, ou `None` fora desse cenário.
    """
    if eh_windows() or not hasattr(os, "geteuid") or os.geteuid() != 0:
        return None
    usuario = os.environ.get("SUDO_USER", "").strip()
    if not usuario or usuario == "root":
        return None
    with contextlib.suppress(ImportError, KeyError):
        import pwd

        info = pwd.getpwnam(usuario)
        if info.pw_uid != 0:
            return (int(info.pw_uid), int(info.pw_gid))
    return None


def preservar_dono_arvore_sudo_linux(raiz_dados: Path | None) -> None:
    """Devolve a `SUDO_USER` o dono de pastas e arquivos criados como `uid 0` dentro de `dados/` sob `sudo` no Linux.

    @param raiz_dados Diretório `dados/` (ou subpasta/arquivo dentro dele).
    @return None
    @llmdoc Impede que uma execução eventual com `sudo` deixe `dados/residente`, `dados/motor` ou arquivos de controle
            com dono `root`, o que bloquearia execuções posteriores do usuário comum sem `sudo`. Não segue symlinks.
    """
    alvo_ug = _uid_gid_usuario_sudo_linux()
    if alvo_ug is None or raiz_dados is None or not hasattr(os, "chown"):
        return
    uid_u, gid_u = alvo_ug

    def _ajustar_um(p: Path) -> None:
        with contextlib.suppress(OSError):
            st = os.lstat(p)
            if not stat.S_ISLNK(st.st_mode) and st.st_uid == 0:
                os.chown(p, uid_u, gid_u)

    if not raiz_dados.exists():
        return
    _ajustar_um(raiz_dados)
    if raiz_dados.is_dir() and not raiz_dados.is_symlink():
        with contextlib.suppress(OSError):
            for dirpath, dirnames, filenames in os.walk(raiz_dados, followlinks=False):
                base_d = Path(dirpath)
                for nome_d in dirnames:
                    _ajustar_um(base_d / nome_d)
                for nome_a in filenames:
                    _ajustar_um(base_d / nome_a)


def _abrir_arquivo_trava_fclk_linux(arq_trava: Path):
    """Abre (ou cria com modo `0666`) `.fclk-npu-linux.lock` de forma compatível com `fcntl.flock` entre `root` e usuário.

    @param arq_trava Caminho de `dados/.fclk-npu-linux.lock`.
    @return IO[bytes]ou None Descritor aberto pronto para `fcntl.flock`, ou `None` se o diretório for somente-leitura.
    @llmdoc `fcntl.flock(LOCK_EX)` no Linux opera sobre qualquer descritor aberto, inclusive `O_RDONLY` (`'rb'`). Abrir em
            `'rb'` quando o arquivo já existe evita `PermissionError` mesmo se uma execução anterior como `root` tiver
            criado o arquivo com `0644`. Se o arquivo existir como `0600 root:root` dentro de `dados/` do usuário, remove
            e recria com `0666`.
    """
    try:
        arq_trava.parent.mkdir(parents=True, exist_ok=True)
        preservar_dono_arvore_sudo_linux(arq_trava.parent)
    except OSError:
        pass
    for _ in range(2):
        if arq_trava.is_file():
            try:
                return open(arq_trava, "rb")
            except FileNotFoundError:
                continue
            except PermissionError:
                try:
                    arq_trava.unlink()
                except OSError:
                    return None
        try:
            fd = os.open(arq_trava, os.O_CREAT | os.O_RDWR, 0o666)
        except PermissionError:
            try:
                return open(arq_trava, "rb")
            except OSError:
                return None
        except OSError:
            return None
        with contextlib.suppress(OSError):
            os.fchmod(fd, 0o666)
        preservar_dono_arvore_sudo_linux(arq_trava)
        return os.fdopen(fd, "r+b")
    return None


@contextlib.contextmanager
def _trava_arquivo_fclk_linux(pasta_dados: Path | None):
    """Adquire trava reentrante intra-processo (`RLock`) + entre processos (`fcntl.flock`) sobre `.fclk-npu-linux.lock`.

    @param pasta_dados Pasta `dados/` ou `dados/residente/` (`None` ou Windows = no-op).
    @return Iterator[None] Contexto com exclusão mútua sobre leases, guarda e sysfs do `FCLK`.
    """
    if pasta_dados is None or eh_windows():
        yield
        return
    import fcntl

    arq_trava = caminho_trava_fclk_linux(pasta_dados)
    try:
        chave = arq_trava.resolve()
    except OSError:
        chave = arq_trava
    with _TRAVA_THREAD_FCLK:
        estado = _CONTADORES_TRAVA_FCLK.get(chave)
        if estado is None:
            handle = _abrir_arquivo_trava_fclk_linux(arq_trava)
            if handle is None:
                yield
                return
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            except BaseException:
                handle.close()
                raise
            _CONTADORES_TRAVA_FCLK[chave] = [1, handle]
        else:
            estado[0] += 1
        try:
            yield
        finally:
            atual = _CONTADORES_TRAVA_FCLK.get(chave)
            if atual is not None:
                atual[0] -= 1
                if atual[0] <= 0:
                    _CONTADORES_TRAVA_FCLK.pop(chave, None)
                    handle_fim = atual[1]
                    try:
                        with contextlib.suppress(OSError):
                            fcntl.flock(handle_fim.fileno(), fcntl.LOCK_UN)
                    finally:
                        with contextlib.suppress(OSError):
                            handle_fim.close()


def _ler_boot_id_linux(caminho_boot_id: Path = Path("/proc/sys/kernel/random/boot_id")) -> str | None:
    """Lê o identificador único do boot atual do kernel Linux (`/proc/sys/kernel/random/boot_id`).

    @param caminho_boot_id Caminho de `boot_id` (injetável em testes).
    @return str | None UUID do boot atual em minúsculas, ou `None` quando indisponível.
    """
    if not caminho_boot_id.is_file():
        return None
    try:
        texto = caminho_boot_id.read_text(encoding="ascii", errors="replace").strip().lower()
    except OSError:
        return None
    return texto or None


def _ler_pci_slot_cartao_drm_linux(card_dev: Path | None) -> str:
    """Extrai `PCI_SLOT_NAME` em minúsculas de `card*/device/uevent` para rastrear renumeração de cartões DRM.

    @param card_dev Diretório `/sys/class/drm/card*/device`, ou `None`.
    @return str Endereço PCI (`0000:c5:00.0`), ou string vazia quando indisponível.
    """
    if card_dev is None:
        return ""
    uevent = card_dev / "uevent"
    if not uevent.is_file():
        return ""
    try:
        for ln in uevent.read_text(encoding="ascii", errors="replace").splitlines():
            if ln.startswith("PCI_SLOT_NAME="):
                return ln.split("=", 1)[1].strip().lower()
    except OSError:
        return ""
    return ""


def gerar_id_instancia_lease_fclk() -> str:
    """Gera um token hexadecimal único para rastrear uma subida em curso em `leases-fclk-npu-linux.json`.

    @return str Identificador hexadecimal de 16 caracteres.
    """
    return secrets.token_hex(8)


def _gravar_json_atomico_fclk(destino: Path, dados: dict[str, Any]) -> None:
    """Persiste `dados` em JSON UTF-8 de forma atômica via arquivo temporário irmão, `fsync` e `os.replace`.

    @param destino Caminho final do JSON.
    @param dados Objeto serializável.
    @return None
    @throws OSError Em falha de escrita ou substituição.
    """
    destino.parent.mkdir(parents=True, exist_ok=True)
    preservar_dono_arvore_sudo_linux(destino.parent)
    tmp = destino.with_name(f".{destino.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as arq:
            arq.write(json.dumps(dados, indent=2, ensure_ascii=False) + "\n")
            arq.flush()
            os.fsync(arq.fileno())
        preservar_dono_arvore_sudo_linux(tmp)
        os.replace(tmp, destino)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def registrar_detentor_lease_fclk_linux(pasta_dados: Path, instancia_id: str) -> None:
    """Registra `(instancia_id, PID, criacao_FILETIME)` em `leases-fclk-npu-linux.json` durante a subida com NPU no Linux.

    @param pasta_dados Pasta `dados/` ou `dados/residente/`.
    @param instancia_id Token único da subida atual.
    @return None
    @llmdoc No-op fora do Linux; serializado por `_trava_arquivo_fclk_linux` e poda entradas mortas via `(PID, FILETIME)`.
    """
    if eh_windows():
        return
    from . import residente as modulo_residente

    with _trava_arquivo_fclk_linux(pasta_dados):
        arq = caminho_leases_fclk_linux(pasta_dados)
        try:
            ident = modulo_residente.obter_identidade_pid(os.getpid())
        except OSError:
            ident = {"PID": os.getpid(), "criacao_FILETIME": 0}
        atuais: list[dict[str, Any]] = []
        if arq.is_file():
            try:
                lido = json.loads(arq.read_text(encoding="utf-8"))
                lista = lido.get("detentores") if isinstance(lido, dict) else (lido if isinstance(lido, list) else [])
                if isinstance(lista, list):
                    for item in lista:
                        if not isinstance(item, dict) or item.get("instancia") == instancia_id:
                            continue
                        pid_i = item.get("PID")
                        ft_i = item.get("criacao_FILETIME")
                        if isinstance(pid_i, int) and isinstance(ft_i, int):
                            try:
                                if modulo_residente.obter_identidade_pid(pid_i) == {"PID": pid_i, "criacao_FILETIME": ft_i}:
                                    atuais.append(item)
                            except OSError:
                                continue
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                atuais = []
        atuais.append(
            {
                "instancia": str(instancia_id),
                "PID": int(ident["PID"]),
                "criacao_FILETIME": int(ident["criacao_FILETIME"]),
            }
        )
        with contextlib.suppress(OSError):
            _gravar_json_atomico_fclk(arq, {"detentores": atuais})


def remover_detentor_lease_fclk_linux(pasta_dados: Path, instancia_id: str) -> None:
    """Remove `instancia_id` de `leases-fclk-npu-linux.json`, apagando o arquivo quando nenhum detentor vivo restar.

    @param pasta_dados Pasta `dados/` ou `dados/residente/`.
    @param instancia_id Token único da subida concluída ou abortada.
    @return None
    """
    if eh_windows():
        return
    from . import residente as modulo_residente

    with _trava_arquivo_fclk_linux(pasta_dados):
        arq = caminho_leases_fclk_linux(pasta_dados)
        if not arq.is_file():
            return
        restantes: list[dict[str, Any]] = []
        try:
            lido = json.loads(arq.read_text(encoding="utf-8"))
            lista = lido.get("detentores") if isinstance(lido, dict) else (lido if isinstance(lido, list) else [])
            if isinstance(lista, list):
                for item in lista:
                    if not isinstance(item, dict) or item.get("instancia") == instancia_id:
                        continue
                    pid_i = item.get("PID")
                    ft_i = item.get("criacao_FILETIME")
                    if isinstance(pid_i, int) and isinstance(ft_i, int):
                        try:
                            if modulo_residente.obter_identidade_pid(pid_i) == {"PID": pid_i, "criacao_FILETIME": ft_i}:
                                restantes.append(item)
                        except OSError:
                            continue
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            restantes = []
        with contextlib.suppress(OSError):
            if restantes:
                _gravar_json_atomico_fclk(arq, {"detentores": restantes})
            else:
                arq.unlink(missing_ok=True)


def algum_detentor_fclk_npu_vivo(
    pasta_dados: Path,
    *,
    ignorar_instancia: str | None = None,
    pasta_residente: Path | None = None,
) -> bool:
    """Verifica se há algum residente vivo com NPU ativa (`not sem_npu`) ou outra subida NPU viva em `leases-fclk-npu-linux.json`.

    @param pasta_dados Pasta `dados/` ou `dados/residente/`.
    @param ignorar_instancia `instancia_id` opcional da subida que está limpando sua própria reserva.
    @param pasta_residente Pasta explícita de registros de residentes (quando diferente de `dados/residente`).
    @return bool Verdadeiro quando algum processo vivo ainda exige o `FCLK` travado no topo.
    """
    from . import residente as modulo_residente

    dir_res = (
        pasta_residente
        if pasta_residente is not None
        else (pasta_dados if pasta_dados.name == "residente" else (pasta_dados / "residente"))
    )
    if dir_res.is_dir():
        vivos_res = modulo_residente.consultar_residentes_vivos(dir_res)
        for dados_r in vivos_res.values():
            est_r = dados_r.get("estado") or {}
            sem_npu_r = bool(
                dados_r.get("sem_npu")
                or est_r.get("sem_npu")
                or (est_r.get("npu_xrt_disponivel") is False)
            )
            if not sem_npu_r:
                return True

    arq = caminho_leases_fclk_linux(pasta_dados)
    if not arq.is_file():
        return False
    vivos_leases: list[dict[str, Any]] = []
    alterou = False
    try:
        lido = json.loads(arq.read_text(encoding="utf-8"))
        lista = lido.get("detentores") if isinstance(lido, dict) else (lido if isinstance(lido, list) else None)
        if not isinstance(lista, list):
            return False
        for item in lista:
            if not isinstance(item, dict):
                alterou = True
                continue
            if ignorar_instancia is not None and item.get("instancia") == ignorar_instancia:
                continue
            pid_i = item.get("PID")
            ft_i = item.get("criacao_FILETIME")
            if isinstance(pid_i, int) and isinstance(ft_i, int):
                try:
                    if modulo_residente.obter_identidade_pid(pid_i) == {"PID": pid_i, "criacao_FILETIME": ft_i}:
                        vivos_leases.append(item)
                        continue
                except OSError:
                    pass
            alterou = True
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False

    if alterou and ignorar_instancia is None:
        with contextlib.suppress(OSError):
            if vivos_leases:
                _gravar_json_atomico_fclk(arq, {"detentores": vivos_leases})
            else:
                arq.unlink(missing_ok=True)
    return bool(vivos_leases)


def analisar_versao_agesa_strix_halo(versao_texto: str) -> tuple[tuple[int, int, int, int], str] | None:
    """Converte uma versão `StrixHaloPI-FP11` (ex.: `'1.0.0.2'`, `'1.0.0.2b'`, `'1.0.0.0c'`) em chave comparável.

    @param versao_texto Texto da versão extraído da tabela SMBIOS Tipo 0.
    @return tuple[tuple[int, int, int, int], str] | None `((maior, menor, patch, build), sufixo_minusculo)` ou `None`.
    """
    achado = _RE_VERSAO_AGESA.match(versao_texto or "")
    if not achado:
        return None
    n0, n1, n2, n3_opt, sufixo = achado.groups()
    numeros = (int(n0), int(n1), int(n2), int(n3_opt) if n3_opt is not None else 0)
    return numeros, (sufixo or "").strip().lower()


def agesa_strix_halo_afetado(versao_texto: str) -> bool:
    """Diz se `versao_texto` de `StrixHaloPI-FP11` é anterior a `1.0.0.2b` (ex.: `<= 1.0.0.2` ou `1.0.0.2a`).

    @param versao_texto Versão AGESA detectada (ex.: `'1.0.0.2'` -> `True`; `'1.0.0.2a'` -> `True`; `'1.0.0.2b'` -> `False`).
    @return bool Verdadeiro quando comprovadamente anterior a `1.0.0.2b`.
    """
    chave = analisar_versao_agesa_strix_halo(versao_texto)
    if chave is None:
        return False
    return chave < PRIMEIRO_AGESA_CORRIGIDO


def extrair_agesa_smbios_bruto(dados_smbios: bytes) -> str | None:
    """Extrai a string de versão `StrixHaloPI-FP11 <ver>` dos bytes brutos `MSSmBios_RawSMBIOSTables`.

    @param dados_smbios Conteúdo binário de `SMBiosData`.
    @return str | None Versão AGESA encontrada (ex.: `'1.0.0.2b'`), ou `None` quando ausente.
    """
    if not dados_smbios:
        return None
    achado = _RE_AGESA_STRIX_HALO.search(dados_smbios)
    if not achado:
        return None
    return achado.group(1).decode("ascii", errors="replace").strip()


def analisar_versao_pmfw_strix_halo(texto: str) -> tuple[int, int, int, int] | None:
    """Interpreta `smc_fw_version` do sysfs Linux (`0x0a640800`, `0x00640800` ou `'10.100.8.0'`) como 4 inteiros.

    @param texto Conteúdo lido de `fw_version/smc_fw_version`.
    @return tuple[int, int, int, int] | None Tupla `(maior, familia, menor, patch)` ou `None` quando zero/ilegível.
    @llmdoc No driver `amdgpu` (`smu_v14_0_2`), o byte mais significativo pode vir como `0x0a` (`10.100.8.0`) ou `0x00`
            (`0.100.8.0`); quando `b3 == 0` e `b2 == 100`, normaliza `b3 = 10` para comparar com `(10, 100, 8, 0)`.
    """
    limpo = (texto or "").strip()
    if not limpo:
        return None
    if "." in limpo:
        partes = limpo.split(".")
        if len(partes) not in (3, 4) or not all(p.strip().isdigit() for p in partes):
            return None
        nums = [int(p.strip()) for p in partes]
        if len(nums) == 3:
            nums.append(0)
        if all(x == 0 for x in nums):
            return None
        if nums[0] == 0 and nums[1] == 100:
            nums[0] = 10
        return (nums[0], nums[1], nums[2], nums[3])
    try:
        val = int(limpo, 0)
    except ValueError:
        return None
    if val <= 0:
        return None
    b3 = (val >> 24) & 0xFF
    b2 = (val >> 16) & 0xFF
    b1 = (val >> 8) & 0xFF
    b0 = val & 0xFF
    if b3 == 0 and b2 == 100:
        b3 = 10
    return (b3, b2, b1, b0)


def _extrair_niveis_pp_dpm_fclk(texto_pp_dpm_fclk: str | None) -> list[tuple[int, int, bool]]:
    """Extrai a lista ordenada `(indice, mhz, ativo)` de `pp_dpm_fclk`.

    @param texto_pp_dpm_fclk Conteúdo bruto lido de `pp_dpm_fclk`.
    @return list[tuple[int, int, bool]] Níveis reconhecidos.
    """
    niveis: list[tuple[int, int, bool]] = []
    for linha in (texto_pp_dpm_fclk or "").splitlines():
        m = _RE_LINHA_FCLK.match(linha)
        if m:
            niveis.append((int(m.group(1)), int(m.group(2)), bool(m.group(3))))
    return niveis


def avaliar_fclk_manual_topo_linux(
    texto_dpm_level: str | None,
    texto_pp_dpm_fclk: str | None,
) -> tuple[bool, str, int | None, int | None]:
    """Verifica se o `FCLK` está fixado em `manual` exclusivamente no maior índice de `pp_dpm_fclk`.

    @param texto_dpm_level Conteúdo de `power_dpm_force_performance_level`.
    @param texto_pp_dpm_fclk Conteúdo de `pp_dpm_fclk`.
    @return tuple[bool, str, int | None, int | None] `(fixado_no_topo, resumo_estado, maior_indice, maior_mhz)`.
    """
    modo_dpm = (texto_dpm_level or "").strip().lower() or "unknown"
    niveis = _extrair_niveis_pp_dpm_fclk(texto_pp_dpm_fclk)
    if not niveis:
        return False, f"dpm='{modo_dpm}', pp_dpm_fclk unreadable", None, None
    max_idx, max_mhz, _ = max(niveis, key=lambda item: (item[0], item[1]))
    ativos = [(idx, mhz) for idx, mhz, ativo in niveis if ativo]
    if ativos:
        ativos_txt = ",".join(f"{idx}:{mhz}MHz*" for idx, mhz in ativos)
    else:
        ativos_txt = "no active '*' level"
    resumo = f"dpm='{modo_dpm}', fclk={ativos_txt} (top={max_idx}:{max_mhz}MHz)"
    travado_topo = modo_dpm == "manual" and len(ativos) == 1 and ativos[0][0] == max_idx
    return travado_topo, resumo, max_idx, max_mhz


def _montar_banner_aviso(titulo: str, linhas_corpo: list[str]) -> str:
    """Formata um banner multi-linha de alta visibilidade em inglês para `stderr`.

    @param titulo Linha de cabeçalho do aviso.
    @param linhas_corpo Linhas explicativas do aviso.
    @return str Texto formatado com moldura ASCII de 80 colunas.
    """
    barra = "=" * 80
    traco = "-" * 80
    corpo = "\n".join(linhas_corpo)
    return f"\n{barra}\n{titulo}\n{traco}\n{corpo}\n{barra}\n"


def _coletar_dados_bios_smbios_windows() -> dict:
    """Coleta em uma única chamada PowerShell não-interativa os metadados de BIOS e AGESA SMBIOS no Windows.

    @return dict Dicionário com `ColetaOk`, `Manufacturer`, `Product`, `Board`, `BIOSVersion`, `BIOSReleaseDate`,
            `AGESA` ou `ErroColeta` em falha.
    @llmdoc Lê somente `HKLM\\HARDWARE\\DESCRIPTION\\System\\BIOS` e `MSSmBios_RawSMBIOSTables` (sem consultar o log
            de eventos WHEA do Windows).
    """
    no_wsl = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
    executavel = shutil.which("powershell") or shutil.which("powershell.exe") or shutil.which(no_wsl)
    if executavel is None:
        return {"ColetaOk": False, "ErroColeta": "powershell.exe not found"}
    script = (
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        "$ErrorActionPreference = 'Stop'; "
        "try { "
        "  $b = Get-ItemProperty 'HKLM:\\HARDWARE\\DESCRIPTION\\System\\BIOS'; "
        "  $agesa = ''; "
        "  $raw = (Get-CimInstance -Namespace root\\wmi -ClassName MSSmBios_RawSMBIOSTables).SMBiosData; "
        "  if ($raw) { "
        "    $s = [System.Text.Encoding]::ASCII.GetString($raw); "
        "    $m = [regex]::Match($s, 'StrixHaloPI-FP11\\s+([0-9]+(?:\\.[0-9]+){2,3}[A-Za-z0-9_-]*)'); "
        "    if ($m.Success) { $agesa = $m.Groups[1].Value } "
        "  }; "
        "  [PSCustomObject]@{ "
        "    ColetaOk=$true; "
        "    Manufacturer=[string]$b.SystemManufacturer; "
        "    Product=[string]$b.SystemProductName; "
        "    Board=[string]$b.BaseBoardProduct; "
        "    BIOSVersion=[string]$b.BIOSVersion; "
        "    BIOSReleaseDate=[string]$b.BIOSReleaseDate; "
        "    AGESA=$agesa "
        "  } | ConvertTo-Json -Depth 3 -Compress "
        "} catch { "
        "  [PSCustomObject]@{ColetaOk=$false; ErroColeta=[string]$_.Exception.Message} | ConvertTo-Json -Compress "
        "}"
    )
    try:
        res = subprocess.run(
            [executavel, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=15.0,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"ColetaOk": False, "ErroColeta": "PowerShell SMBIOS inspection timed out after 15 s"}
    except OSError as erro:
        return {"ColetaOk": False, "ErroColeta": f"PowerShell execution failed ({erro})"}
    if res.returncode != 0 or not res.stdout.strip():
        detalhe = (res.stderr or "").strip() or f"exit code {res.returncode}"
        return {"ColetaOk": False, "ErroColeta": f"PowerShell SMBIOS query returned no JSON ({detalhe})"}
    try:
        dados = json.loads(res.stdout.strip())
    except json.JSONDecodeError as erro:
        return {"ColetaOk": False, "ErroColeta": f"invalid SMBIOS JSON ({erro})"}
    return dados if isinstance(dados, dict) else {"ColetaOk": False, "ErroColeta": "unexpected SMBIOS payload"}


def avaliar_seguranca_npu_windows(dados_coletados: dict | None = None) -> DiagnosticoSegurancaNPU:
    """Avalia a segurança do firmware Strix Halo no Windows 11 exclusivamente pela versão AGESA em SMBIOS.

    @param dados_coletados Dados já coletados (para injeção determinística em testes), ou `None` para ler do sistema.
    @return DiagnosticoSegurancaNPU Diagnóstico: somente `AGESA StrixHaloPI-FP11 <= 1.0.0.2` define
            `desativar_npu_automatico=True`; falha de leitura ou AGESA ausente/irreconhecível emite aviso visível e
            mantém `desativar_npu_automatico=False` (sobe com a NPU habilitada).
    """
    dados = _coletar_dados_bios_smbios_windows() if dados_coletados is None else dados_coletados
    correcao_inconclusiva = (
        "Ensure your BIOS includes AMD PMFW >= 10.100.8.0 (AGESA StrixHaloPI-FP11 >= 1.0.0.2b), "
        "or pass --no-npu if your BIOS is older."
    )
    if dados.get("ColetaOk") is False or (dados_coletados is None and not dados):
        erro_coleta = str(dados.get("ErroColeta") or "unable to read SMBIOS BIOS tables").strip()
        motivo_falha = f"could not read Strix Halo AGESA version from SMBIOS ({erro_coleta})"
        banner_falha = _montar_banner_aviso(
            "WARNING: COULD NOT READ STRIX HALO AGESA VERSION — STARTING WITH NPU ENABLED",
            [
                f"Reason: {motivo_falha}",
                "NAPKIN is proceeding with XDNA 2 NPU acceleration enabled.",
                f"Action: {correcao_inconclusiva}",
            ],
        )
        return DiagnosticoSegurancaNPU(
            eh_strix_halo=True,
            desativar_npu_automatico=False,
            motivo_curto=motivo_falha,
            correcao_recomendada=correcao_inconclusiva,
            banner_aviso=banner_falha,
        )

    agesa = str(dados.get("AGESA") or "").strip() or None
    produto = str(dados.get("Product") or dados.get("Board") or "Strix Halo PC").strip()
    bios_ver = str(dados.get("BIOSVersion") or "unknown").strip()
    bios_data = str(dados.get("BIOSReleaseDate") or "").strip()

    if not agesa or analisar_versao_agesa_strix_halo(agesa) is None:
        detalhe_agesa = f"unrecognized string {agesa!r}" if agesa else f"BIOS {bios_ver}"
        motivo_ausente = f"Strix Halo AGESA version not found in SMBIOS ({detalhe_agesa})"
        banner_ausente = _montar_banner_aviso(
            "WARNING: COULD NOT READ STRIX HALO AGESA VERSION — STARTING WITH NPU ENABLED",
            [
                f"System: {produto} | BIOS {bios_ver}" + (f" ({bios_data})" if bios_data else ""),
                f"Reason: {motivo_ausente}",
                "NAPKIN is proceeding with XDNA 2 NPU acceleration enabled.",
                f"Action: {correcao_inconclusiva}",
            ],
        )
        return DiagnosticoSegurancaNPU(
            eh_strix_halo=True,
            desativar_npu_automatico=False,
            motivo_curto=motivo_ausente,
            correcao_recomendada=correcao_inconclusiva,
            banner_aviso=banner_ausente,
            agesa_detectado=agesa,
        )

    if not agesa_strix_halo_afetado(agesa):
        return DiagnosticoSegurancaNPU(
            eh_strix_halo=True,
            desativar_npu_automatico=False,
            agesa_detectado=agesa,
        )

    motivo = f"AGESA StrixHaloPI-FP11 {agesa} < 1.0.0.2b (BIOS {bios_ver})"
    correcao = (
        "Update your system BIOS to a release containing AMD PMFW >= 10.100.8.0 (AGESA StrixHaloPI-FP11 >= 1.0.0.2b) "
        "to re-enable XDNA 2 NPU acceleration safely (or pass --force-npu to override at your own risk)."
    )
    bios_resumo = f"{produto} | BIOS {bios_ver}" + (f" ({bios_data})" if bios_data else "")
    bios_resumo += f" | AGESA StrixHaloPI-FP11 {agesa}"
    linhas = [
        f"System: {bios_resumo}",
        f"Trigger: {motivo}",
        "Concurrent GPU + NPU memory traffic on older Strix Halo firmware (PMFW < 10.100.8.0,",
        "ROCm/TheRock #8709) causes Data Fabric clock-transition machine checks and hard resets.",
        "NAPKIN is automatically starting in 100% GPU mode (--no-npu) to keep this PC stable.",
        f"Action: {correcao}",
    ]
    banner = _montar_banner_aviso(
        "WARNING: AMD STRIX HALO DATA FABRIC FIRMWARE BUG DETECTED — STARTING WITHOUT NPU",
        linhas,
    )
    return DiagnosticoSegurancaNPU(
        eh_strix_halo=True,
        desativar_npu_automatico=True,
        motivo_curto=motivo,
        correcao_recomendada=correcao,
        banner_aviso=banner,
        agesa_detectado=agesa,
    )


def _kfd_tem_strix_halo_linux(raiz_kfd: Path) -> bool:
    """Verifica se `raiz_kfd` enumera uma iGPU `gfx1151` (`gfx_target_version 110501`).

    @param raiz_kfd Diretório `/sys/class/kfd/kfd/topology/nodes`.
    @return bool Verdadeiro quando ao menos um nó KFD expõe `gfx_target_version 110501`.
    """
    if not raiz_kfd.is_dir():
        return False
    for arq in sorted(raiz_kfd.glob("*/properties")):
        try:
            txt = arq.read_text(encoding="ascii", errors="replace")
        except OSError:
            continue
        for ln in txt.splitlines():
            partes = ln.split()
            if len(partes) == 2 and partes[0] == "gfx_target_version" and partes[1] == "110501":
                return True
    return False


def _selecionar_cartao_strix_halo_drm_linux(raiz_drm: Path, raiz_kfd: Path) -> Path | None:
    """Localiza o diretório `/sys/class/drm/card*/device` da APU `gfx1151` no Linux.

    @param raiz_drm Diretório `/sys/class/drm`.
    @param raiz_kfd Diretório `/sys/class/kfd/kfd/topology/nodes`.
    @return Path | None Caminho `card*/device` da APU AMD integrada, ou `None` quando ausente.
    """
    from . import energia as modulo_energia

    if not raiz_drm.is_dir():
        return None
    prefixos = modulo_energia._prefixos_pci_apu_rdna35_kfd(raiz_kfd)
    cartoes_amd: list[tuple[Path, str]] = []
    for dev in sorted(raiz_drm.glob("card*/device")):
        if "-" in dev.parent.name:
            continue
        vendor = dev / "vendor"
        if not vendor.is_file():
            continue
        try:
            if vendor.read_text(encoding="ascii", errors="replace").strip().lower() != "0x1002":
                continue
        except OSError:
            continue
        pci_slot = ""
        uevent = dev / "uevent"
        if uevent.is_file():
            try:
                for ln in uevent.read_text(encoding="ascii", errors="replace").splitlines():
                    if ln.startswith("PCI_SLOT_NAME="):
                        pci_slot = ln.split("=", 1)[1].strip().lower()
                        break
            except OSError:
                pci_slot = ""
        cartoes_amd.append((dev, pci_slot))
    if prefixos:
        for dev, pci_slot in cartoes_amd:
            if any(pci_slot.startswith(pref) for pref in prefixos):
                return dev
        return None
    if len(cartoes_amd) == 1:
        return cartoes_amd[0][0]
    return None


def _ler_dpm_e_fclk_cartao_linux(card_dev: Path | None) -> tuple[str, str | None, str | None]:
    """Lê `(smc_fw_version, power_dpm_force_performance_level, pp_dpm_fclk)` do cartão DRM da APU no Linux.

    @param card_dev Diretório `/sys/class/drm/card*/device`, ou `None`.
    @return tuple[str, str | None, str | None] Textos lidos (vazio/`None` quando ausentes).
    """
    if card_dev is None:
        return "", None, None
    texto_smc = ""
    texto_dpm = None
    texto_fclk = None
    arq_smc = card_dev / "fw_version" / "smc_fw_version"
    if arq_smc.is_file():
        try:
            texto_smc = arq_smc.read_text(encoding="ascii", errors="replace").strip()
        except OSError:
            texto_smc = ""
    arq_dpm = card_dev / "power_dpm_force_performance_level"
    if arq_dpm.is_file():
        try:
            texto_dpm = arq_dpm.read_text(encoding="ascii", errors="replace")
        except OSError:
            texto_dpm = None
    arq_fclk = card_dev / "pp_dpm_fclk"
    if arq_fclk.is_file():
        try:
            texto_fclk = arq_fclk.read_text(encoding="ascii", errors="replace")
        except OSError:
            texto_fclk = None
    return texto_smc, texto_dpm, texto_fclk


def _extrair_agesa_dmi_linux(
    *,
    caminho_dmi_tabela: Path = Path("/sys/firmware/dmi/tables/DMI"),
    raiz_dmi_id: Path = Path("/sys/class/dmi/id"),
) -> tuple[str | None, str | None]:
    """Procura `StrixHaloPI-FP11 <ver>` nas tabelas SMBIOS/DMI expostas pelo kernel Linux.

    @param caminho_dmi_tabela Caminho da tabela SMBIOS binária (`/sys/firmware/dmi/tables/DMI`, injetável em testes).
    @param raiz_dmi_id Diretório `/sys/class/dmi/id` com strings DMI legíveis sem root (`bios_version`, etc.).
    @return tuple[str | None, str | None] `(agesa_detectada, erro_leitura_dmi_tabela)` onde `erro_leitura_dmi_tabela`
            descreve `PermissionError` / `OSError` em `/sys/firmware/dmi/tables/DMI` quando nenhuma string
            `StrixHaloPI-FP11` pôde ser extraída.
    @llmdoc Operação 100% somente-leitura sem invocar `sudo`.
    """
    erro_dmi_tabela: str | None = None
    try:
        dados_brutos = caminho_dmi_tabela.read_bytes()
    except FileNotFoundError:
        dados_brutos = b""
    except PermissionError as erro_perm:
        dados_brutos = b""
        detalhe_perm = erro_perm.strerror or "permission denied"
        erro_dmi_tabela = f"permission denied reading {caminho_dmi_tabela} ({detalhe_perm}; root privileges required)"
    except OSError as erro_os:
        dados_brutos = b""
        if erro_os.errno in (errno.EACCES, errno.EPERM):
            detalhe_os = erro_os.strerror or "permission denied"
            erro_dmi_tabela = f"permission denied reading {caminho_dmi_tabela} ({detalhe_os}; root privileges required)"
        else:
            erro_dmi_tabela = f"could not read {caminho_dmi_tabela} ({erro_os})"

    if dados_brutos:
        achado_raw = extrair_agesa_smbios_bruto(dados_brutos)
        if achado_raw:
            return achado_raw, None

    if raiz_dmi_id.is_dir():
        for nome_arq in ("bios_version", "bios_release", "product_version"):
            arq = raiz_dmi_id / nome_arq
            if not arq.is_file():
                continue
            try:
                achado_txt = extrair_agesa_smbios_bruto(arq.read_bytes())
                if achado_txt:
                    return achado_txt, None
            except OSError:
                continue
    return None, erro_dmi_tabela


def _firmware_strix_halo_linux_afetado(
    texto_smc: str,
    *,
    caminho_dmi_tabela: Path = Path("/sys/firmware/dmi/tables/DMI"),
    raiz_dmi_id: Path = Path("/sys/class/dmi/id"),
) -> tuple[bool, bool, str | None, str | None, str]:
    """Classifica o firmware/AGESA da Strix Halo no Linux em corrigido, defeituoso ou indeterminado.

    @param texto_smc Conteúdo lido de `fw_version/smc_fw_version`.
    @param caminho_dmi_tabela Caminho de `/sys/firmware/dmi/tables/DMI` (usado só quando `smc_fw_version` está ausente).
    @param raiz_dmi_id Diretório `/sys/class/dmi/id` (usado só quando `smc_fw_version` está ausente).
    @return tuple[bool, bool, str | None, str | None, str] `(afetado, indeterminado, pmfw_txt, agesa_txt, descricao_gatilho)`:
            - `(False, False, ...)`: confirmado corrigido (`PMFW >= 10.100.8.0` ou `AGESA >= 1.0.0.2b`);
            - `(True, False, ...)`: confirmado defeituoso (`PMFW < 10.100.8.0` ou `AGESA <= 1.0.0.2`);
            - `(False, True, ...)`: indeterminado / ilegível (`smc_fw_version` ausente/ilegível e `AGESA` ilegível no DMI).
    @llmdoc Nunca falha em silêncio quando nem `smc_fw_version` nem `StrixHaloPI-FP11` podem ser lidos (por exemplo,
            `PermissionError` em `/sys/firmware/dmi/tables/DMI` sem root).
    """
    pmfw_tupla = analisar_versao_pmfw_strix_halo(texto_smc)
    if pmfw_tupla is not None:
        pmfw_txt = ".".join(str(x) for x in pmfw_tupla)
        if pmfw_tupla >= LIMIAR_PMFW_CORRIGIDO:
            return False, False, pmfw_txt, None, ""
        return True, False, pmfw_txt, None, f"PMFW {pmfw_txt} (< 10.100.8.0)"

    agesa_txt, erro_dmi_tabela = _extrair_agesa_dmi_linux(
        caminho_dmi_tabela=caminho_dmi_tabela,
        raiz_dmi_id=raiz_dmi_id,
    )
    if agesa_txt and analisar_versao_agesa_strix_halo(agesa_txt) is not None:
        if agesa_strix_halo_afetado(agesa_txt):
            return (
                True,
                False,
                None,
                agesa_txt,
                f"AGESA StrixHaloPI-FP11 {agesa_txt} (< 1.0.0.2b, smc_fw_version unavailable)",
            )
        return False, False, None, agesa_txt, ""

    if erro_dmi_tabela:
        motivo_indet = (
            f"smc_fw_version unavailable and {erro_dmi_tabela} "
            f"(no StrixHaloPI-FP11 string in {raiz_dmi_id})"
        )
    elif agesa_txt:
        motivo_indet = (
            f"smc_fw_version unavailable and unrecognized StrixHaloPI-FP11 version {agesa_txt!r} in DMI"
        )
    else:
        motivo_indet = (
            f"smc_fw_version unavailable and StrixHaloPI-FP11 AGESA version not found in "
            f"{caminho_dmi_tabela} or {raiz_dmi_id}"
        )
    return False, True, None, agesa_txt, motivo_indet


def _stdin_eh_tty_interativo() -> bool:
    """Informa se `sys.stdin` está conectado a um terminal interativo capaz de responder a prompt de `sudo`.

    @return bool Verdadeiro quando `sys.stdin.isatty()` é verdadeiro.
    """
    try:
        return bool(sys.stdin is not None and hasattr(sys.stdin, "isatty") and sys.stdin.isatty())
    except (OSError, ValueError):
        return False


def _executar_sudo_tee_linux(alvo: Path, conteudo: str, *, interativo: bool = False) -> bool:
    """Grava `conteudo` em `alvo` via `sudo -n tee` (não-interativo) ou `sudo tee` (interativo com TTY).

    @param alvo Caminho do atributo sysfs (`power_dpm_force_performance_level` ou `pp_dpm_fclk`).
    @param conteudo Valor ASCII a gravar (ex.: `'manual\\n'` ou `'7\\n'`).
    @param interativo Verdadeiro para permitir solicitação de senha no terminal (`/dev/tty`).
    @return bool Verdadeiro quando `sudo tee` concluiu com código `0`.
    """
    sudo_exe = shutil.which("sudo")
    if sudo_exe is None:
        return False
    cmd = [sudo_exe, "tee", str(alvo)] if interativo else [sudo_exe, "-n", "tee", str(alvo)]
    if interativo:
        valor_limpo = conteudo.strip()
        restaurando = (
            alvo.name == "power_dpm_force_performance_level" and valor_limpo.lower() != "manual"
        ) or (alvo.name == "pp_dpm_fclk" and " " in valor_limpo)
        msg_sudo = (
            f"napkin: requesting sudo to restore Strix Halo FCLK state to '{valor_limpo}' ({alvo})..."
            if restaurando
            else f"napkin: defective Strix Halo firmware detected; requesting sudo to force FCLK = 2000 MHz ({alvo})..."
        )
        with contextlib.suppress(OSError, ValueError):
            print(msg_sudo, file=sys.stderr, flush=True)
    try:
        res = subprocess.run(
            cmd,
            input=conteudo,
            text=True,
            encoding="ascii",
            stdout=subprocess.DEVNULL,
            stderr=None if interativo else subprocess.PIPE,
            timeout=60.0 if interativo else 15.0,
            check=False,
        )
        return res.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _escrever_sysfs_fclk_linux(
    alvo: Path,
    conteudo: str,
    *,
    permitir_sudo_interativo: bool = True,
) -> None:
    """Escreve `conteudo` em um atributo sysfs de `FCLK`, forçando via `sudo tee` caso falte permissão direta.

    @param alvo Arquivo sysfs (`power_dpm_force_performance_level` ou `pp_dpm_fclk`).
    @param conteudo String ASCII a gravar.
    @param permitir_sudo_interativo Verdadeiro para tentar `sudo tee` interativo quando `sudo -n tee` falhar e
           `_stdin_eh_tty_interativo()` for verdadeiro (nunca bloqueando em daemon/background sem TTY).
    @return None
    @throws OSError Quando nem a escrita direta nem `sudo tee` conseguem gravar `alvo`.
    """
    try:
        alvo.write_text(conteudo, encoding="ascii")
        return
    except OSError as erro:
        eh_perm = isinstance(erro, PermissionError) or erro.errno in (errno.EACCES, errno.EPERM)
        if not eh_perm:
            raise
        if _executar_sudo_tee_linux(alvo, conteudo, interativo=False):
            return
        if permitir_sudo_interativo and _stdin_eh_tty_interativo():
            if _executar_sudo_tee_linux(alvo, conteudo, interativo=True):
                return
        raise


def avaliar_seguranca_npu_linux(
    *,
    raiz_drm: Path = Path("/sys/class/drm"),
    raiz_kfd: Path = Path("/sys/class/kfd/kfd/topology/nodes"),
    caminho_dmi_tabela: Path = Path("/sys/firmware/dmi/tables/DMI"),
    raiz_dmi_id: Path = Path("/sys/class/dmi/id"),
    aguardar_estabilizacao_s: float = 0.0,
    intervalo_poll_s: float = INTERVALO_POLL_FCLK_S,
) -> DiagnosticoSegurancaNPU:
    """Avalia em modo somente-leitura `smc_fw_version` (`PMFW`), DMI `AGESA` e `pp_dpm_fclk` na Strix Halo (`gfx1151`) no Linux.

    @param raiz_drm Raiz `/sys/class/drm`.
    @param raiz_kfd Raiz `/sys/class/kfd/kfd/topology/nodes`.
    @param caminho_dmi_tabela Caminho `/sys/firmware/dmi/tables/DMI` (consultado apenas se `smc_fw_version` estiver ausente).
    @param raiz_dmi_id Diretório `/sys/class/dmi/id` (consultado apenas se `smc_fw_version` estiver ausente).
    @param aguardar_estabilizacao_s Janela opcional de releitura quando `dpm='manual'` já está ativo mas o nível `*`
           ainda está migrando para o topo (ex.: `3.0` s no `napkin doctor` logo após fixação manual).
    @param intervalo_poll_s Intervalo entre releituras durante `aguardar_estabilizacao_s`.
    @return DiagnosticoSegurancaNPU Diagnóstico somente-leitura (`desativar_npu_automatico=False`, `precisa_fixar_fclk_linux=True`
            somente quando o firmware é defeituoso e o `FCLK` está solto).
    """
    if not _kfd_tem_strix_halo_linux(raiz_kfd):
        return DiagnosticoSegurancaNPU(eh_strix_halo=False, desativar_npu_automatico=False)

    card_dev = _selecionar_cartao_strix_halo_drm_linux(raiz_drm, raiz_kfd)
    caminho_dev_txt = str(card_dev) if card_dev is not None else "/sys/class/drm/card0/device"
    texto_smc, texto_dpm, texto_fclk = _ler_dpm_e_fclk_cartao_linux(card_dev)

    afetado, indeterminado, pmfw_txt, agesa_txt, gatilho_txt = _firmware_strix_halo_linux_afetado(
        texto_smc,
        caminho_dmi_tabela=caminho_dmi_tabela,
        raiz_dmi_id=raiz_dmi_id,
    )
    fclk_travado, fclk_resumo, max_idx, max_mhz = avaliar_fclk_manual_topo_linux(texto_dpm, texto_fclk)

    if (
        (afetado or indeterminado)
        and not fclk_travado
        and card_dev is not None
        and aguardar_estabilizacao_s > 0.0
        and (texto_dpm or "").strip().lower() == "manual"
    ):
        limite = time.monotonic() + float(aguardar_estabilizacao_s)
        passo = max(0.01, float(intervalo_poll_s))
        while time.monotonic() < limite:
            time.sleep(passo)
            _, texto_dpm, texto_fclk = _ler_dpm_e_fclk_cartao_linux(card_dev)
            fclk_travado, fclk_resumo, max_idx, max_mhz = avaliar_fclk_manual_topo_linux(texto_dpm, texto_fclk)
            if fclk_travado or (texto_dpm or "").strip().lower() != "manual":
                break

    gravavel = bool(
        card_dev is not None
        and max_idx is not None
        and (card_dev / "power_dpm_force_performance_level").is_file()
        and (card_dev / "pp_dpm_fclk").is_file()
        and os.access(card_dev / "power_dpm_force_performance_level", os.W_OK)
        and os.access(card_dev / "pp_dpm_fclk", os.W_OK)
    )
    idx_cmd = str(max_idx) if max_idx is not None else f"$(tail -n1 {caminho_dev_txt}/pp_dpm_fclk | cut -d: -f1)"
    mhz_alvo = max_mhz or 2000
    cmd_fixar = (
        f"echo manual | sudo tee {caminho_dev_txt}/power_dpm_force_performance_level && "
        f"echo {idx_cmd} | sudo tee {caminho_dev_txt}/pp_dpm_fclk"
    )

    if indeterminado:
        if fclk_travado:
            return DiagnosticoSegurancaNPU(
                eh_strix_halo=True,
                desativar_npu_automatico=False,
                agesa_detectado=agesa_txt,
                pmfw_detectado=pmfw_txt,
                fclk_estado=fclk_resumo,
                firmware_indeterminado_linux=True,
                fclk_gravavel_linux=gravavel,
                cartao_drm_linux=caminho_dev_txt if card_dev is not None else None,
                fclk_indice_topo=max_idx,
                fclk_mhz_topo=max_mhz,
            )
        motivo_indet = (
            f"could not read Strix Halo PMFW/AGESA version without root privileges ({gatilho_txt}) "
            f"while Data Fabric clock is unlocked ({fclk_resumo})"
        )
        correcao_indet = (
            f"Verify your BIOS version (for example 'sudo dmidecode -t bios' reading {caminho_dmi_tabela}): if this "
            f"machine runs older AGESA StrixHaloPI-FP11 <= 1.0.0.2 (PMFW < 10.100.8.0), update BIOS to "
            f"AGESA >= 1.0.0.2b (PMFW >= 10.100.8.0), or run 'sudo ./installer/install.sh --configure-unified-memory' "
            f"(installs /etc/udev/rules.d/99-napkin-fclk.rules) and pin FCLK = {mhz_alvo} MHz with `{cmd_fixar}`, "
            f"or pass --no-npu."
        )
        return DiagnosticoSegurancaNPU(
            eh_strix_halo=True,
            desativar_npu_automatico=False,
            motivo_curto=motivo_indet,
            correcao_recomendada=correcao_indet,
            agesa_detectado=agesa_txt,
            pmfw_detectado=pmfw_txt,
            fclk_estado=fclk_resumo,
            precisa_fixar_fclk_linux=False,
            firmware_indeterminado_linux=True,
            fclk_gravavel_linux=gravavel,
            cartao_drm_linux=caminho_dev_txt if card_dev is not None else None,
            fclk_indice_topo=max_idx,
            fclk_mhz_topo=max_mhz,
        )

    if not afetado:
        return DiagnosticoSegurancaNPU(
            eh_strix_halo=True,
            desativar_npu_automatico=False,
            agesa_detectado=agesa_txt,
            pmfw_detectado=pmfw_txt,
            fclk_estado=fclk_resumo,
            cartao_drm_linux=caminho_dev_txt if card_dev is not None else None,
            fclk_indice_topo=max_idx,
            fclk_mhz_topo=max_mhz,
        )

    if fclk_travado:
        return DiagnosticoSegurancaNPU(
            eh_strix_halo=True,
            desativar_npu_automatico=False,
            agesa_detectado=agesa_txt,
            pmfw_detectado=pmfw_txt,
            fclk_estado=fclk_resumo,
            cartao_drm_linux=caminho_dev_txt if card_dev is not None else None,
            fclk_indice_topo=max_idx,
            fclk_mhz_topo=max_mhz,
        )

    alvo_mhz_txt = f" ({max_mhz} MHz, index {max_idx})" if (max_idx is not None and max_mhz is not None) else ""
    motivo = f"{gatilho_txt} with unlocked Data Fabric clock ({fclk_resumo})"
    correcao = (
        f"NAPKIN automatically forces FCLK to manual top level{alvo_mhz_txt} via sysfs or sudo tee on load, warns on "
        f"stderr, and restores it on unload ('./installer/install.sh --configure-unified-memory' installs "
        f"/etc/udev/rules.d/99-napkin-fclk.rules for passwordless 'render' group write access); you can also pre-pin "
        f"FCLK manually with `{cmd_fixar}`, update BIOS to PMFW >= 10.100.8.0 (AGESA >= 1.0.0.2b), or pass --no-npu."
    )
    return DiagnosticoSegurancaNPU(
        eh_strix_halo=True,
        desativar_npu_automatico=False,
        motivo_curto=motivo,
        correcao_recomendada=correcao,
        agesa_detectado=agesa_txt,
        pmfw_detectado=pmfw_txt,
        fclk_estado=fclk_resumo,
        precisa_fixar_fclk_linux=True,
        fclk_gravavel_linux=gravavel,
        cartao_drm_linux=caminho_dev_txt if card_dev is not None else None,
        fclk_indice_topo=max_idx,
        fclk_mhz_topo=max_mhz,
    )


def restaurar_fclk_npu_linux(
    pasta_dados: Path | None,
    *,
    caminho_boot_id: Path = Path("/proc/sys/kernel/random/boot_id"),
    permitir_sudo_interativo: bool = False,
) -> bool:
    """Restaura o modo DPM / `pp_dpm_fclk` anterior salvo em `dados/fclk-npu-linux.json` ao descarregar no Linux.

    @param pasta_dados Pasta `dados/` ou `dados/residente/`.
    @param caminho_boot_id Caminho de `/proc/sys/kernel/random/boot_id` para descartar guardas anteriores a reboot.
    @param permitir_sudo_interativo Verdadeiro apenas em descarga explícita de CLI (`napkin resident --stop`); falso
           em descargas automáticas do roteador (`napkin serve`) e rollbacks para nunca bloquear esperando senha.
    @return bool Verdadeiro quando uma guarda ativa criada pelo NAPKIN neste boot foi restaurada e removida com sucesso.
    @llmdoc Se `fclk-npu-linux.json` não existir (por exemplo, quando o `FCLK` já estava travado externamente antes da
            subida do NAPKIN), não altera nada. Se o `boot_id` da guarda divergir do boot atual, descarta a guarda
            obsoleta sem tocar no sysfs. Caso o cartão DRM tenha sido renumerado (`card0 -> card1`), localiza o cartão
            pelo `pci_slot_apu` salvo antes de restaurar, nunca escrevendo em outra GPU.
    """
    if pasta_dados is None or eh_windows():
        return False
    with _trava_arquivo_fclk_linux(pasta_dados):
        guarda = caminho_guarda_fclk_linux(pasta_dados)
        if not guarda.exists():
            return False
        try:
            dados = json.loads(guarda.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as erro:
            with contextlib.suppress(OSError, ValueError):
                print(
                    f"napkin: warning: could not read {guarda} while restoring Linux FCLK mode: {erro}",
                    file=sys.stderr,
                    flush=True,
                )
            return False
        if not isinstance(dados, dict) or dados.get("plataforma") != "linux":
            with contextlib.suppress(OSError, ValueError):
                print(
                    f"napkin: warning: retained {guarda} because its payload is not a valid Linux FCLK guard.",
                    file=sys.stderr,
                    flush=True,
                )
            return False

        boot_guarda = dados.get("boot_id")
        boot_atual = _ler_boot_id_linux(caminho_boot_id)
        if isinstance(boot_guarda, str) and boot_guarda and boot_atual is not None and boot_guarda != boot_atual:
            with contextlib.suppress(OSError):
                guarda.unlink(missing_ok=True)
            return False

        caminho_cartao_str = dados.get("caminho_cartao_drm")
        dpm_ant = dados.get("dpm_anterior")
        if not isinstance(caminho_cartao_str, str) or not caminho_cartao_str or not isinstance(dpm_ant, str) or not dpm_ant:
            with contextlib.suppress(OSError, ValueError):
                print(
                    f"napkin: warning: retained {guarda} because caminho_cartao_drm or dpm_anterior is missing.",
                    file=sys.stderr,
                    flush=True,
                )
            return False

        card_dev = Path(caminho_cartao_str)
        pci_esperado = str(dados.get("pci_slot_apu") or "").strip().lower()
        if pci_esperado:
            pci_card_salvo = _ler_pci_slot_cartao_drm_linux(card_dev)
            if (not (card_dev / "power_dpm_force_performance_level").is_file()) or (pci_card_salvo != pci_esperado):
                raiz_drm_cand = card_dev.parent.parent
                substituto: Path | None = None
                if raiz_drm_cand.is_dir():
                    for cand in sorted(raiz_drm_cand.glob("card*/device")):
                        if "-" in cand.parent.name:
                            continue
                        if _ler_pci_slot_cartao_drm_linux(cand) == pci_esperado:
                            substituto = cand
                            break
                if substituto is None:
                    with contextlib.suppress(OSError, ValueError):
                        print(
                            f"napkin: warning: retained {guarda} because APU DRM device for PCI slot "
                            f"'{pci_esperado}' was not found under {raiz_drm_cand}.",
                            file=sys.stderr,
                            flush=True,
                        )
                    return False
                card_dev = substituto

        arq_dpm = card_dev / "power_dpm_force_performance_level"
        arq_fclk = card_dev / "pp_dpm_fclk"
        if not arq_dpm.is_file():
            with contextlib.suppress(OSError, ValueError):
                print(
                    f"napkin: warning: retained {guarda} because {arq_dpm} is no longer present.",
                    file=sys.stderr,
                    flush=True,
                )
            return False

        erros: list[str] = []
        dpm_limpo = dpm_ant.strip()
        niveis_ant = dados.get("niveis_fclk_anteriores")
        niveis_ant_validos = (
            isinstance(niveis_ant, list)
            and bool(niveis_ant)
            and all(isinstance(x, int) and not isinstance(x, bool) for x in niveis_ant)
        )
        _, texto_dpm_vivo, texto_fclk_vivo = _ler_dpm_e_fclk_cartao_linux(card_dev)
        ja_no_dpm_alvo = (texto_dpm_vivo or "").strip().lower() == dpm_limpo.lower()
        ativos_vivos = [idx for idx, _, ativo in _extrair_niveis_pp_dpm_fclk(texto_fclk_vivo) if ativo]
        ja_nos_niveis_alvo = (dpm_limpo.lower() != "manual") or (not niveis_ant_validos) or (ativos_vivos == niveis_ant)

        if not (ja_no_dpm_alvo and ja_nos_niveis_alvo):
            try:
                _escrever_sysfs_fclk_linux(
                    arq_dpm, f"{dpm_limpo}\n", permitir_sudo_interativo=permitir_sudo_interativo
                )
            except OSError as erro:
                erros.append(f"failed to restore {arq_dpm} to '{dpm_limpo}': {erro}")

            if not erros and dpm_limpo.lower() == "manual" and niveis_ant_validos:
                if not arq_fclk.is_file():
                    erros.append(f"missing {arq_fclk} while restoring manual FCLK indices {niveis_ant}")
                else:
                    mascara_txt = " ".join(str(x) for x in niveis_ant)
                    try:
                        _escrever_sysfs_fclk_linux(
                            arq_fclk, f"{mascara_txt}\n", permitir_sudo_interativo=permitir_sudo_interativo
                        )
                    except OSError as erro:
                        erros.append(f"failed to restore {arq_fclk} indices '{mascara_txt}': {erro}")

        if erros:
            cmd_manual = f"echo {dpm_limpo} | sudo tee {arq_dpm}"
            if dpm_limpo.lower() == "manual" and niveis_ant_validos:
                mascara_manual = " ".join(str(x) for x in niveis_ant)
                cmd_manual = f"{cmd_manual} && echo '{mascara_manual}' | sudo tee {arq_fclk}"
            with contextlib.suppress(OSError, ValueError):
                print(
                    f"napkin: warning: could not restore Linux FCLK state ({'; '.join(erros)}); "
                    f"kept {guarda} for retry. To restore manually without rebooting, run: `{cmd_manual}`.",
                    file=sys.stderr,
                    flush=True,
                )
            return False

        with contextlib.suppress(OSError):
            guarda.unlink(missing_ok=True)
        with contextlib.suppress(OSError, ValueError):
            print(
                f"Restored Strix Halo Data Fabric clock (FCLK) DPM mode to '{dpm_limpo}' on {card_dev}.",
                flush=True,
            )
        return True


def restaurar_fclk_npu_se_nenhum_vivo(
    pasta_dados: Path | None,
    *,
    ignorar_instancia: str | None = None,
    pasta_residente: Path | None = None,
    caminho_boot_id: Path = Path("/proc/sys/kernel/random/boot_id"),
    permitir_sudo_interativo: bool = False,
) -> bool:
    """Restaura o `FCLK` do Linux de forma atômica somente quando nenhum residente NPU nem carga NPU concorrente restar vivo.

    @param pasta_dados Pasta `dados/` ou `dados/residente/`.
    @param ignorar_instancia `instancia_id` opcional da subida encerrando sua própria reserva.
    @param pasta_residente Pasta explícita de registros de residentes (quando diferente de `dados/residente`).
    @param caminho_boot_id Caminho de `/proc/sys/kernel/random/boot_id` (injetável em testes).
    @param permitir_sudo_interativo Verdadeiro apenas em `napkin resident --stop` interativo.
    @return bool Verdadeiro quando `restaurar_fclk_npu_linux` efetivamente restaurou e removeu a guarda.
    """
    if pasta_dados is None or eh_windows():
        return False
    with _trava_arquivo_fclk_linux(pasta_dados):
        if algum_detentor_fclk_npu_vivo(
            pasta_dados, ignorar_instancia=ignorar_instancia, pasta_residente=pasta_residente
        ):
            return False
        return restaurar_fclk_npu_linux(
            pasta_dados,
            caminho_boot_id=caminho_boot_id,
            permitir_sudo_interativo=permitir_sudo_interativo,
        )


def garantir_fclk_npu_subida_linux(
    pasta_dados: Path,
    *,
    no_npu: bool = False,
    force_npu: bool = False,
    instancia_id: str | None = None,
    pasta_residente: Path | None = None,
    raiz_drm: Path = Path("/sys/class/drm"),
    raiz_kfd: Path = Path("/sys/class/kfd/kfd/topology/nodes"),
    caminho_boot_id: Path = Path("/proc/sys/kernel/random/boot_id"),
    caminho_dmi_tabela: Path = Path("/sys/firmware/dmi/tables/DMI"),
    raiz_dmi_id: Path = Path("/sys/class/dmi/id"),
    prazo_estabilizacao_s: float = PRAZO_ESTABILIZACAO_FCLK_SUBIDA_S,
    intervalo_poll_s: float = INTERVALO_POLL_FCLK_S,
) -> bool:
    """Força `FCLK = 2000 MHz` e emite aviso visível na subida Linux SOMENTE em firmware Strix Halo defeituoso.

    @param pasta_dados Pasta `dados/` ou `dados/residente/` onde `fclk-npu-linux.json` é persistido.
    @param no_npu Verdadeiro com `--no-npu` (não toca no `FCLK`).
    @param force_npu Verdadeiro com `--force-npu` (mantém NPU e emite aviso caso a fixação falhe).
    @param instancia_id `instancia_id` do lease registrado pelo chamador atual (ignorado em caso de rollback desta subida).
    @param pasta_residente Pasta explícita de registros de residentes (quando diferente de `dados/residente`).
    @param raiz_drm Raiz `/sys/class/drm` (injetável em testes).
    @param raiz_kfd Raiz `/sys/class/kfd/kfd/topology/nodes` (injetável em testes).
    @param caminho_boot_id Caminho de `/proc/sys/kernel/random/boot_id` (injetável em testes).
    @param caminho_dmi_tabela Caminho `/sys/firmware/dmi/tables/DMI` (consultado se `smc_fw_version` estiver ausente).
    @param raiz_dmi_id Diretório `/sys/class/dmi/id` (consultado se `smc_fw_version` estiver ausente).
    @param prazo_estabilizacao_s Prazo máximo aguardando `*` estabilizar no topo de `pp_dpm_fclk`.
    @param intervalo_poll_s Intervalo de polling até estabilizar.
    @return bool Verdadeiro quando o NAPKIN fixou/mantém uma guarda própria do `FCLK`; falso quando não aplicável, já
            fixado externamente ou sob `--force-npu` após falha de escrita.
    @throws SystemExit Se o firmware for defeituoso, `not force_npu`, e nem escrita direta em sysfs nem `sudo tee`
            conseguirem fixar/estabilizar `FCLK = 2000 MHz` (impedindo travamento completo da máquina sem desligar a NPU
            em silêncio).
    @llmdoc Em `PMFW >= 10.100.8.0` (ou sem `PMFW` e `AGESA >= 1.0.0.2b`), retorna imediatamente sem tocar no `FCLK` e
            sem avisar. Quando a versão de `PMFW`/`AGESA` é indeterminada (ex.: `PermissionError` em
            `/sys/firmware/dmi/tables/DMI` sem root e `smc_fw_version` ausente), não força o `FCLK`, mas emite banner
            `WARNING` explícito em `sys.stderr` caso o `FCLK` ainda não esteja travado em `2000 MHz`. Em firmware
            comprovadamente defeituoso, força `FCLK = 2000 MHz` via escrita direta em sysfs ou fallback imediato
            `sudo -n tee` / `sudo tee`, sempre emitindo banner `WARNING` visível em `sys.stderr`.
    """
    if no_npu or eh_windows() or not _kfd_tem_strix_halo_linux(raiz_kfd):
        return False

    with _trava_arquivo_fclk_linux(pasta_dados):
        card_dev = _selecionar_cartao_strix_halo_drm_linux(raiz_drm, raiz_kfd)
        caminho_dev_txt = str(card_dev) if card_dev is not None else "/sys/class/drm/card0/device"
        texto_smc, texto_dpm, texto_fclk = _ler_dpm_e_fclk_cartao_linux(card_dev)
        afetado, indeterminado, _pmfw_txt, _agesa_txt, gatilho_txt = _firmware_strix_halo_linux_afetado(
            texto_smc,
            caminho_dmi_tabela=caminho_dmi_tabela,
            raiz_dmi_id=raiz_dmi_id,
        )
        if not afetado and not indeterminado:
            return False

        fclk_travado, fclk_resumo, max_idx, max_mhz = avaliar_fclk_manual_topo_linux(texto_dpm, texto_fclk)
        if indeterminado:
            if (
                not fclk_travado
                and card_dev is not None
                and (texto_dpm or "").strip().lower() == "manual"
                and prazo_estabilizacao_s > 0.0
            ):
                janela_indet = min(float(prazo_estabilizacao_s), PRAZO_ESTABILIZACAO_FCLK_DOCTOR_S)
                limite_indet = time.monotonic() + janela_indet
                passo_indet = max(0.005, float(intervalo_poll_s))
                while time.monotonic() < limite_indet:
                    time.sleep(passo_indet)
                    _, texto_dpm, texto_fclk = _ler_dpm_e_fclk_cartao_linux(card_dev)
                    fclk_travado, fclk_resumo, max_idx, max_mhz = avaliar_fclk_manual_topo_linux(texto_dpm, texto_fclk)
                    if fclk_travado or (texto_dpm or "").strip().lower() != "manual":
                        break
            if not fclk_travado:
                mhz_indet = max_mhz or 2000
                idx_cmd_indet = (
                    str(max_idx)
                    if max_idx is not None
                    else f"$(tail -n1 {caminho_dev_txt}/pp_dpm_fclk | cut -d: -f1)"
                )
                cmd_fixar_indet = (
                    f"echo manual | sudo tee {caminho_dev_txt}/power_dpm_force_performance_level && "
                    f"echo {idx_cmd_indet} | sudo tee {caminho_dev_txt}/pp_dpm_fclk"
                )
                aviso_indet = _montar_banner_aviso(
                    "WARNING: COULD NOT READ STRIX HALO PMFW / AGESA VERSION ON LINUX — STARTING WITH NPU ENABLED",
                    [
                        f"Detected: Strix Halo gfx1151 | {gatilho_txt}",
                        f"Current Data Fabric clock state: {fclk_resumo} (not pinned at {mhz_indet} MHz).",
                        f"PMFW/AGESA version could not be read without root privileges ({caminho_dmi_tabela}).",
                        "NAPKIN is proceeding with XDNA 2 NPU acceleration enabled without forcing FCLK.",
                        "Action: check your BIOS version with 'sudo dmidecode -t bios'. If this machine runs older",
                        "AGESA StrixHaloPI-FP11 <= 1.0.0.2 (PMFW < 10.100.8.0, ROCm/TheRock #8709), update BIOS to",
                        "AGESA >= 1.0.0.2b (PMFW >= 10.100.8.0), or run 'sudo ./installer/install.sh --configure-unified-memory'",
                        f"(installs /etc/udev/rules.d/99-napkin-fclk.rules) and pin FCLK = {mhz_indet} MHz (`{cmd_fixar_indet}`),",
                        "or pass --no-npu.",
                    ],
                )
                with contextlib.suppress(OSError, ValueError):
                    print(aviso_indet, file=sys.stderr, flush=True)
            return False
        guarda = caminho_guarda_fclk_linux(pasta_dados)
        boot_atual = _ler_boot_id_linux(caminho_boot_id)
        pci_slot_atual = _ler_pci_slot_cartao_drm_linux(card_dev)

        def _emitir_aviso_fclk_ativo(*, modo_restauracao: str) -> None:
            mhz_exibido = max_mhz or 2000
            aviso_ok = _montar_banner_aviso(
                f"WARNING: STRIX HALO FIRMWARE WORKAROUND — FORCED FCLK = {mhz_exibido} MHz ON LINUX",
                [
                    f"Detected: Strix Halo gfx1151 | {gatilho_txt}",
                    "Concurrent GPU + XDNA 2 NPU traffic on older Strix Halo firmware (ROCm/TheRock #8709)",
                    f"requires Data Fabric clock (FCLK) locked at {mhz_exibido} MHz (manual index {max_idx}).",
                    modo_restauracao,
                    "Tip: update your BIOS to PMFW >= 10.100.8.0 (AGESA StrixHaloPI-FP11 >= 1.0.0.2b) to",
                    "remove the need for FCLK pinning.",
                ],
            )
            with contextlib.suppress(OSError, ValueError):
                print(aviso_ok, file=sys.stderr, flush=True)

        guarda_existente: dict[str, Any] | None = None
        if guarda.exists():
            try:
                lido_g = json.loads(guarda.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as erro:
                raise SystemExit(
                    f"corrupt Linux FCLK guard {guarda} ({erro}): inspect/restore "
                    f"{caminho_dev_txt}/power_dpm_force_performance_level and remove {guarda}"
                ) from None
            if not isinstance(lido_g, dict) or lido_g.get("plataforma") != "linux":
                raise SystemExit(f"invalid Linux FCLK guard {guarda}: expected Linux JSON object")
            boot_g = lido_g.get("boot_id")
            if isinstance(boot_g, str) and boot_g and boot_atual is not None and boot_g != boot_atual:
                with contextlib.suppress(OSError):
                    guarda.unlink(missing_ok=True)
            elif card_dev is not None and lido_g.get("caminho_cartao_drm") != str(card_dev):
                pci_g = str(lido_g.get("pci_slot_apu") or "").strip().lower()
                if pci_g and pci_slot_atual and pci_g == pci_slot_atual:
                    lido_g = dict(lido_g)
                    lido_g["caminho_cartao_drm"] = str(card_dev)
                    with contextlib.suppress(OSError):
                        _gravar_json_atomico_fclk(guarda, lido_g)
                    guarda_existente = lido_g
                elif not algum_detentor_fclk_npu_vivo(
                    pasta_dados, ignorar_instancia=instancia_id, pasta_residente=pasta_residente
                ):
                    with contextlib.suppress(OSError):
                        guarda.unlink(missing_ok=True)
                else:
                    guarda_existente = lido_g
            else:
                guarda_existente = lido_g

        # Se não há guarda nossa válida e o usuário acabou de aplicar `manual`, aguarda rápida estabilização.
        if (
            guarda_existente is None
            and not fclk_travado
            and card_dev is not None
            and (texto_dpm or "").strip().lower() == "manual"
            and prazo_estabilizacao_s > 0.0
        ):
            janela_ext = min(float(prazo_estabilizacao_s), PRAZO_ESTABILIZACAO_FCLK_DOCTOR_S)
            limite_ext = time.monotonic() + janela_ext
            passo_ext = max(0.005, float(intervalo_poll_s))
            while time.monotonic() < limite_ext:
                time.sleep(passo_ext)
                _, texto_dpm, texto_fclk = _ler_dpm_e_fclk_cartao_linux(card_dev)
                fclk_travado, fclk_resumo, max_idx, max_mhz = avaliar_fclk_manual_topo_linux(texto_dpm, texto_fclk)
                if fclk_travado or (texto_dpm or "").strip().lower() != "manual":
                    break

        # Trava pré-existente externa: não cria guarda para jamais desfazê-la na saída, mas avisa sobre o firmware antigo!
        if fclk_travado and guarda_existente is None:
            _emitir_aviso_fclk_ativo(
                modo_restauracao=(
                    f"FCLK is already pinned externally at {max_mhz or 2000} MHz on {caminho_dev_txt} "
                    "(external pin will be preserved on unload)."
                )
            )
            return False
        if fclk_travado and guarda_existente is not None:
            dpm_salvo_g = str(guarda_existente.get("dpm_anterior") or "auto")
            _emitir_aviso_fclk_ativo(
                modo_restauracao=(
                    f"NAPKIN forced FCLK = {max_mhz or 2000} MHz on {caminho_dev_txt} "
                    f"(previous DPM mode '{dpm_salvo_g}' in {guarda.name} will be restored on unload)."
                )
            )
            return True

        def _tratar_falha_fixacao(causa_erro: str) -> bool:
            idx_cmd = str(max_idx) if max_idx is not None else f"$(tail -n1 {caminho_dev_txt}/pp_dpm_fclk | cut -d: -f1)"
            alvo_txt = f" ({max_mhz} MHz, index {max_idx})" if (max_idx is not None and max_mhz is not None) else ""
            cmd_fixar = (
                f"echo manual | sudo tee {caminho_dev_txt}/power_dpm_force_performance_level && "
                f"echo {idx_cmd} | sudo tee {caminho_dev_txt}/pp_dpm_fclk"
            )
            if force_npu:
                aviso_force = _montar_banner_aviso(
                    "WARNING: --force-npu OVERRIDING FAILED LINUX STRIX HALO FCLK PIN",
                    [
                        f"Detected: Strix Halo gfx1151 | {gatilho_txt} | {fclk_resumo}",
                        f"Pin failure: {causa_erro}",
                        "Proceeding with XDNA 2 NPU enabled because --force-npu was explicitly requested.",
                        f"Recommended fix: run './installer/install.sh --configure-unified-memory' or `{cmd_fixar}`.",
                    ],
                )
                with contextlib.suppress(OSError, ValueError):
                    print(aviso_force, file=sys.stderr, flush=True)
                return False
            aviso_recusa = _montar_banner_aviso(
                "CANNOT FORCE STRIX HALO FCLK = 2000 MHz ON LINUX — STARTUP CANCELLED FOR HARDWARE SAFETY",
                [
                    f"Detected: Strix Halo gfx1151 | {gatilho_txt} | {fclk_resumo}",
                    f"Pin failure: {causa_erro}",
                    f"NAPKIN tried to lock Data Fabric clock (FCLK){alvo_txt} via sysfs and sudo tee, which is required",
                    "before starting concurrent GPU + XDNA 2 NPU execution on older Strix Halo firmware (ROCm/TheRock #8709).",
                    "Fix: run './installer/install.sh --configure-unified-memory' once (installs /etc/udev/rules.d/99-napkin-fclk.rules),",
                    f"pre-pin with `{cmd_fixar}`, update BIOS to PMFW >= 10.100.8.0 (AGESA >= 1.0.0.2b), or pass --no-npu.",
                ],
            )
            raise SystemExit(aviso_recusa)

        if card_dev is None or max_idx is None:
            return _tratar_falha_fixacao(
                f"could not read Strix Halo DRM card / pp_dpm_fclk top index under {raiz_drm}"
            )

        arq_dpm = card_dev / "power_dpm_force_performance_level"
        arq_fclk = card_dev / "pp_dpm_fclk"
        if not arq_dpm.is_file() or not arq_fclk.is_file():
            return _tratar_falha_fixacao(
                f"missing sysfs attributes {arq_dpm} or {arq_fclk}"
            )

        dpm_anterior = (texto_dpm or "").strip() or "auto"
        niveis_atuais = _extrair_niveis_pp_dpm_fclk(texto_fclk)
        indices_ativos_ant = [idx for idx, _, ativo in niveis_atuais if ativo]
        criou_guarda = False
        if guarda_existente is None:
            dados_guarda: dict[str, Any] = {
                "plataforma": "linux",
                "caminho_cartao_drm": str(card_dev),
                "dpm_anterior": dpm_anterior,
                "niveis_fclk_anteriores": indices_ativos_ant,
                "indice_topo_aplicado": int(max_idx),
                "mhz_topo_aplicado": int(max_mhz or 0),
            }
            if boot_atual is not None:
                dados_guarda["boot_id"] = boot_atual
            if pci_slot_atual:
                dados_guarda["pci_slot_apu"] = pci_slot_atual
            try:
                _gravar_json_atomico_fclk(guarda, dados_guarda)
                criou_guarda = True
            except OSError as erro:
                return _tratar_falha_fixacao(f"could not write FCLK guard {guarda}: {erro}")

        def _desfazer_guarda_se_isolado(*, mutou: bool) -> None:
            if not criou_guarda:
                return
            if not mutou:
                with contextlib.suppress(OSError):
                    guarda.unlink(missing_ok=True)
                return
            restaurar_fclk_npu_se_nenhum_vivo(
                pasta_dados,
                ignorar_instancia=instancia_id,
                pasta_residente=pasta_residente,
                caminho_boot_id=caminho_boot_id,
            )

        mutou_sysfs = False
        try:
            try:
                if (texto_dpm or "").strip().lower() != "manual":
                    _escrever_sysfs_fclk_linux(arq_dpm, "manual\n", permitir_sudo_interativo=True)
                    mutou_sysfs = True
                _escrever_sysfs_fclk_linux(arq_fclk, f"{max_idx}\n", permitir_sudo_interativo=True)
                mutou_sysfs = True
            except OSError as erro:
                _desfazer_guarda_se_isolado(mutou=mutou_sysfs)
                return _tratar_falha_fixacao(f"cannot write sysfs FCLK controls on {card_dev} ({erro})")

            _, texto_dpm_pos, texto_fclk_pos = _ler_dpm_e_fclk_cartao_linux(card_dev)
            travado_pos, resumo_pos, _, _ = avaliar_fclk_manual_topo_linux(texto_dpm_pos, texto_fclk_pos)
            if not travado_pos and prazo_estabilizacao_s > 0.0:
                limite = time.monotonic() + float(prazo_estabilizacao_s)
                passo = max(0.005, float(intervalo_poll_s))
                while not travado_pos and time.monotonic() < limite:
                    time.sleep(passo)
                    _, texto_dpm_pos, texto_fclk_pos = _ler_dpm_e_fclk_cartao_linux(card_dev)
                    travado_pos, resumo_pos, _, _ = avaliar_fclk_manual_topo_linux(texto_dpm_pos, texto_fclk_pos)

            if not travado_pos:
                _desfazer_guarda_se_isolado(mutou=mutou_sysfs)
                return _tratar_falha_fixacao(
                    f"FCLK did not settle at top index {max_idx} ({max_mhz} MHz) within {prazo_estabilizacao_s:.1f} s "
                    f"(last state: {resumo_pos})"
                )
        except BaseException:
            with contextlib.suppress(BaseException):
                _desfazer_guarda_se_isolado(mutou=mutou_sysfs)
            raise

        dpm_salvo = str((guarda_existente or {}).get("dpm_anterior") or dpm_anterior)
        _emitir_aviso_fclk_ativo(
            modo_restauracao=(
                f"NAPKIN forced FCLK = {max_mhz or 2000} MHz (manual index {max_idx} on {card_dev}; "
                f"previous DPM mode '{dpm_salvo}' saved to {guarda.name} and will be restored on unload)."
            )
        )
        print(
            f"Pinned Strix Halo Data Fabric clock (FCLK) to {max_mhz} MHz (manual index {max_idx} on {card_dev}; "
            f"previous mode '{dpm_salvo}' saved to {guarda.name} and will be restored on unload).",
            flush=True,
        )
        return True


def avaliar_seguranca_npu_plataforma(
    *,
    eh_strix_halo_windows: bool | None = None,
    raiz_drm: Path = Path("/sys/class/drm"),
    raiz_kfd: Path = Path("/sys/class/kfd/kfd/topology/nodes"),
    caminho_dmi_tabela: Path = Path("/sys/firmware/dmi/tables/DMI"),
    raiz_dmi_id: Path = Path("/sys/class/dmi/id"),
    aguardar_estabilizacao_s: float = 0.0,
) -> DiagnosticoSegurancaNPU:
    """Ponto único de avaliação somente-leitura da segurança de firmware/FCLK da NPU na plataforma atual.

    @param eh_strix_halo_windows Override opcional indicando se a GPU Windows é `gfx1151` (`None` consulta `cli._gpu_eh_strix_halo`).
    @param raiz_drm Raiz `/sys/class/drm` no Linux.
    @param raiz_kfd Raiz `/sys/class/kfd/kfd/topology/nodes` no Linux.
    @param caminho_dmi_tabela Caminho `/sys/firmware/dmi/tables/DMI` no Linux.
    @param raiz_dmi_id Diretório `/sys/class/dmi/id` no Linux.
    @param aguardar_estabilizacao_s Janela opcional de releitura no Linux quando `dpm='manual'` está estabilizando.
    @return DiagnosticoSegurancaNPU Diagnóstico consolidado.
    """
    if eh_windows():
        eh_halo = eh_strix_halo_windows
        if eh_halo is None:
            from . import cli as modulo_cli
            eh_halo = modulo_cli._gpu_eh_strix_halo()
        if not eh_halo:
            return DiagnosticoSegurancaNPU(eh_strix_halo=False, desativar_npu_automatico=False)
        return avaliar_seguranca_npu_windows()
    return avaliar_seguranca_npu_linux(
        raiz_drm=raiz_drm,
        raiz_kfd=raiz_kfd,
        caminho_dmi_tabela=caminho_dmi_tabela,
        raiz_dmi_id=raiz_dmi_id,
        aguardar_estabilizacao_s=aguardar_estabilizacao_s,
    )


def resolver_modo_sem_npu_subida(
    *,
    no_npu: bool = False,
    force_npu: bool = False,
    modo_eco: bool = False,
    emitir_aviso: bool = True,
    diagnostico: DiagnosticoSegurancaNPU | None = None,
) -> tuple[bool, str | None]:
    """Resolve na subida se o motor deve operar sem NPU (`sem_npu=True`) e emite o aviso visível correspondente.

    @param no_npu Flag explícita `--no-npu`.
    @param force_npu Flag explícita `--force-npu`.
    @param modo_eco Flag explícita `--eco-mode` (incompatível com modo sem NPU).
    @param emitir_aviso Verdadeiro para imprimir o banner em `sys.stderr`.
    @param diagnostico Diagnóstico pré-calculado opcional (`None` avalia a plataforma atual).
    @return tuple[bool, str | None] `(sem_npu_efetivo, banner_aviso_persistido_ou_None)`.
    @throws SystemExit Em `--no-npu` + `--force-npu`, ou quando `--eco-mode` é pedido com NPU desabilitada.
    @llmdoc No Windows (`AGESA <= 1.0.0.2`), `diag.desativar_npu_automatico=True` ativa `sem_npu=True` automaticamente
            (salvo `--force-npu`). No Linux, `diag.desativar_npu_automatico` é sempre `False`: a NPU permanece ativa e a
            subida real chama `garantir_fclk_npu_subida_linux` para travar o `FCLK` (ou recusar a subida se falhar).
    """
    if no_npu and force_npu:
        raise SystemExit("use only one of --no-npu and --force-npu at a time")
    if no_npu:
        if modo_eco:
            raise SystemExit(
                "--eco-mode cannot be combined with --no-npu (--eco-mode requires ~1 W XDNA 2 NPU prefill offload)"
            )
        return True, None

    diag = avaliar_seguranca_npu_plataforma() if diagnostico is None else diagnostico
    if not diag.desativar_npu_automatico:
        if emitir_aviso and diag.banner_aviso:
            print(diag.banner_aviso, file=sys.stderr, flush=True)
        return False, None

    if force_npu:
        if emitir_aviso:
            aviso_override = _montar_banner_aviso(
                "WARNING: --force-npu OVERRIDING STRIX HALO FIRMWARE / FCLK SAFETY CHECK",
                [
                    f"Detected condition: {diag.motivo_curto}",
                    "Proceeding with XDNA 2 NPU enabled because --force-npu was explicitly requested.",
                    f"Recommendation: {diag.correcao_recomendada}",
                ],
            )
            print(aviso_override, file=sys.stderr, flush=True)
        return False, None

    if emitir_aviso and diag.banner_aviso:
        print(diag.banner_aviso, file=sys.stderr, flush=True)
    if modo_eco:
        raise SystemExit(
            f"--eco-mode cancelled because XDNA 2 NPU was automatically disabled for safety ({diag.motivo_curto}). "
            f"{diag.correcao_recomendada}"
        )
    return True, (diag.banner_aviso or None)
