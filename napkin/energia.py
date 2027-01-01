"""Verificação somente-leitura (`<= 40 W`), aplicação opcional de economia no host (`--apply-system-power`) para o
`--eco-mode` e aplicação/restauração automática do modo de desempenho máximo do sistema para a suíte oficial de
benchmarks (`benchmarks/run_benchmarks.py`).

Responsabilidades:
- por padrão (sem `--apply-system-power`), garantir que o NAPKIN **nunca modifique** limites de potência, perfis de
  energia do SO, arquivos do G-Helper nem atributos `sysfs` (`power1_cap` / `platform_profile`) em Windows ou Linux,
  verificando em modo 100% somente-leitura se a máquina já está em `<= 40 W` ou em plano de economia e cancelando a
  subida com `SystemExit` caso esteja acima de `40 W` (orientando sobre `--apply-system-power`);
- com `--apply-system-power` junto de `--eco-mode`, capturar atomicamente o modo de energia anterior do sistema em
  `dados/energia-eco-sistema.json` (sem sobrescrever uma guarda já ativa em co-residência ou após queda), alternar o SO
  para o modo nativo de economia de energia **sem depender de G-Helper no Windows e funcionando em qualquer Linux**, e
  restaurar exatamente o modo anterior quando o último residente `--eco-mode` for descarregado;
- para a suíte unificada de benchmarks (`aplicar_modo_desempenho_maximo_sistema` / `restaurar_potencia_benchmark`),
  salvar atomicamente o estado de energia anterior em `dados/energia-benchmark-sistema.json`, detectar e ativar o modo
  nativo de desempenho/carga máxima da máquina (`Best performance` / `High performance` via `powrprof.dll` no Windows 11;
  `powerprofilesctl performance` + `platform_profile=performance` + `ppt_*/max_value` + `amdgpu power1_cap_max` no Linux)
  sem tocar em arquivos do G-Helper, e restaurar integralmente o estado original na saída;
- no Windows 11 com `--apply-system-power`: usar `powrprof.dll` (`PowerGetActiveScheme`, `PowerSetActiveScheme`,
  `PowerGetActualOverlayScheme`, `PowerSetActiveOverlayScheme`, com fallback em `powercfg.exe`) para ativar o overlay
  `Best power efficiency` sobre `Balanced` (ou o esquema `Power saver` em SKUs sem overlay), sem privilégio de
  Administrador e sem tocar em aplicativos de terceiros;
- no Linux com `--apply-system-power`: usar `powerprofilesctl` (`power-saver`, sem `sudo` via Polkit/D-Bus em sessões
  desktop), com fallback direto em `/sys/firmware/acpi/platform_profile` (`low-power` / `quiet`) e ajuste opcional de
  `hwmon/hwmon*/power1_cap` (`36 W`, respeitando `power1_cap_min` e `power1_cap_max`) quando gravável.

@package napkin
@llmdoc Identificadores e `@llmdoc` 100% em português; mensagens exibidas ao usuário em `en-US`. Sem
        `--apply-system-power`, `aplicar_limite_potencia_eco` permanece estritamente somente-leitura.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

from .plataforma import eh_windows

LIMITE_MAXIMO_ECO_W = 40
"""Teto máximo permitido na verificação somente-leitura de subida do `--eco-mode` (`<= 40 W`)."""

LIMITE_POTENCIA_ECO_W = 40
"""Alias público de compatibilidade para o limite máximo aceito pelo `--eco-mode` (`<= 40 W`)."""

LIMITE_ALVO_APLICAR_ECO_W = 36
"""Alvo padrão em Watts (`36 W`) aplicado em `power1_cap` no Linux quando gravável com `--apply-system-power`."""

NOME_ARQUIVO_GUARDA_ECO = "energia-antes-do-eco.json"
"""Nome legado do arquivo de guarda de versões antigas (somente avisado em modo leitura; nunca é criado)."""

NOME_ARQUIVO_GUARDA_SISTEMA_ECO = "energia-eco-sistema.json"
"""Arquivo atômico em `dados/` com o modo de energia anterior do SO capturado por `--apply-system-power`."""

NOME_ARQUIVO_LEASES_SISTEMA_ECO = "leases-eco.json"
"""Registro atômico em `dados/` dos processos `serve` com lease ativo de `--apply-system-power` (`PID + FILETIME`)."""

NOME_ARQUIVO_GUARDA_BENCHMARK = "energia-benchmark-sistema.json"
"""Arquivo atômico em `dados/` com o modo de energia anterior do SO capturado pela suíte oficial de benchmark."""

_TRAVA_GERENCIADORES_LEASES_ECO = threading.Lock()
"""Trava do cache por pasta de `GerenciadorLeasesEnergia` para `adquirir/liberar_lease_potencia_eco`."""

_GERENCIADORES_LEASES_ECO: dict[Path, Any] = {}
"""Instâncias compartilhadas de `GerenciadorLeasesEnergia` indexadas pela pasta `dados/` resolvida."""

GUID_ESQUEMA_EQUILIBRADO_WINDOWS = "381b4222-f694-41f0-9685-ff5bb260df2e"
"""GUID padrão do esquema `Balanced` do Windows (base exigida pelos overlays `Power Mode` do Windows 11)."""

GUID_ESQUEMA_ECONOMIA_WINDOWS = "a1841308-3541-4fab-bc81-f71556f20b4a"
"""GUID padrão do esquema `Power saver` do Windows."""

GUID_ESQUEMA_ALTO_DESEMPENHO_WINDOWS = "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c"
"""GUID padrão do esquema `High performance` do Windows."""

GUID_ESQUEMA_DESEMPENHO_MAXIMO_WINDOWS = "e9a42b02-d5df-448d-aa00-03f14749eb61"
"""GUID padrão do esquema `Ultimate performance` do Windows."""

GUID_OVERLAY_EQUILIBRADO_WIN11 = "00000000-0000-0000-0000-000000000000"
"""GUID nulo do overlay do Windows 11 que restaura o modo `Balanced` padrão."""

GUID_OVERLAY_MELHOR_EFICIENCIA_WIN11 = "961cc777-2547-4f9d-8174-7d86181b8a7a"
"""GUID do modo de energia `Best power efficiency` (overlay AC/DC do Windows 11)."""

GUID_OVERLAY_MELHOR_DESEMPENHO_WIN11 = "ded574b5-45a0-4f42-8737-46345c09c238"
"""GUID do modo de energia `Best performance` (overlay AC/DC do Windows 11)."""

_PADRAO_GUID = re.compile(r"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}")
"""Expressão regular para extrair GUIDs canônicos da saída do `powercfg` ou `reg query`."""


def caminho_guarda_eco(pasta_dados: Path) -> Path:
    """Devolve o caminho legado de `energia-antes-do-eco.json` (somente cálculo de `Path`, sem E/S).

    @param pasta_dados Pasta `dados/` ou `dados/residente/`.
    @return Path Caminho calculado.
    """
    base = pasta_dados.parent if pasta_dados.name == "residente" else pasta_dados
    return base / NOME_ARQUIVO_GUARDA_ECO


def caminho_guarda_sistema_eco(pasta_dados: Path) -> Path:
    """Devolve o caminho de `energia-eco-sistema.json` usado por `--apply-system-power`.

    @param pasta_dados Pasta `dados/` ou `dados/residente/`.
    @return Path Caminho do arquivo de guarda do estado anterior do SO.
    """
    base = pasta_dados.parent if pasta_dados.name == "residente" else pasta_dados
    return base / NOME_ARQUIVO_GUARDA_SISTEMA_ECO


def caminho_leases_sistema_eco(pasta_dados: Path) -> Path:
    """Devolve o caminho de `leases-eco.json` que rastreia processos `serve` ativos com `--apply-system-power`.

    @param pasta_dados Pasta `dados/` ou `dados/residente/`.
    @return Path Caminho do arquivo de detentores vivos de `--apply-system-power`.
    @llmdoc Só é criado quando `--apply-system-power` é utilizado; o modo `--eco-mode` padrão permanece 100% leitura.
    """
    base = pasta_dados.parent if pasta_dados.name == "residente" else pasta_dados
    return base / NOME_ARQUIVO_LEASES_SISTEMA_ECO


def gerar_id_instancia_lease_eco() -> str:
    """Gera um identificador opaco único por instância de `GerenciadorLeasesEnergia`.

    @return str Token hexadecimal de 16 caracteres.
    @llmdoc Distingue múltiplos coordenadores dentro do mesmo processo ou entre processos distintos.
    """
    return secrets.token_hex(8)


def registrar_detentor_lease_eco(pasta_dados: Path, instancia_id: str) -> None:
    """Registra `(instancia_id, PID, criacao_FILETIME)` deste processo em `leases-eco.json` para co-residência.

    @param pasta_dados Pasta `dados/` ou `dados/residente/`.
    @param instancia_id Identificador único da instância de `GerenciadorLeasesEnergia`.
    @return None
    @llmdoc Impede que um `napkin resident --stop --model B` concorrente restaure o perfil de alto desempenho enquanto
            outro processo `napkin serve A --eco-mode --apply-system-power` continua ativo.
    """
    from . import residente as modulo_residente

    arq = caminho_leases_sistema_eco(pasta_dados)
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
        _gravar_guarda_atomica(arq, {"detentores": atuais})


def remover_detentor_lease_eco(pasta_dados: Path, instancia_id: str) -> None:
    """Remove `instancia_id` de `leases-eco.json`, apagando o arquivo quando nenhum detentor vivo restar.

    @param pasta_dados Pasta `dados/` ou `dados/residente/`.
    @param instancia_id Identificador único da instância de `GerenciadorLeasesEnergia`.
    @return None
    """
    from . import residente as modulo_residente

    arq = caminho_leases_sistema_eco(pasta_dados)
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
            _gravar_guarda_atomica(arq, {"detentores": restantes})
        else:
            arq.unlink(missing_ok=True)


def algum_detentor_eco_externo_vivo(
    pasta_dados: Path,
    *,
    ignorar_instancia: str | None = None,
    pasta_residente: Path | None = None,
) -> bool:
    """Verifica se há algum residente `modo_eco=True` vivo em disco ou outro `serve` vivo em `leases-eco.json`.

    @param pasta_dados Pasta `dados/` ou `dados/residente/`.
    @param ignorar_instancia `instancia_id` opcional do coordenador que acabou de encerrar seus próprios leases.
    @param pasta_residente Pasta explícita de registros de residentes (quando diferente de `dados/residente`).
    @return bool Verdadeiro quando outro processo vivo ainda exige o modo de economia do sistema ativo.
    @llmdoc Poda automaticamente entradas órfãs de processos encerrados por `SIGKILL` usando `(PID, criacao_FILETIME)`.
    """
    from . import residente as modulo_residente

    dir_res = (
        pasta_residente
        if pasta_residente is not None
        else (pasta_dados if pasta_dados.name == "residente" else (pasta_dados / "residente"))
    )
    if dir_res.is_dir():
        vivos_res = modulo_residente.consultar_residentes_vivos(dir_res)
        if any(bool(d.get("modo_eco")) for d in vivos_res.values()):
            return True

    arq = caminho_leases_sistema_eco(pasta_dados)
    if not arq.is_file():
        return False
    vivos_srv: list[dict[str, Any]] = []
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
                        vivos_srv.append(item)
                        continue
                except OSError:
                    pass
            alterou = True
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False

    if alterou and ignorar_instancia is None:
        with contextlib.suppress(OSError):
            if vivos_srv:
                _gravar_guarda_atomica(arq, {"detentores": vivos_srv})
            else:
                arq.unlink(missing_ok=True)
    return bool(vivos_srv)


def _gravar_guarda_atomica(destino: Path, dados: dict[str, Any]) -> None:
    """Persiste `dados` em JSON UTF-8 de forma atômica via temporário irmão, `fsync` e `os.replace`.

    @param destino Caminho final do arquivo JSON.
    @param dados Estrutura serializável com o estado de energia anterior do sistema.
    @return None
    @throws OSError Se a gravação ou substituição falhar.
    """
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_name(f".{destino.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as arq:
            arq.write(json.dumps(dados, indent=2, ensure_ascii=False) + "\n")
            arq.flush()
            os.fsync(arq.fileno())
        os.replace(tmp, destino)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _prefixos_pci_apu_rdna35_kfd(
    raiz_kfd: Path = Path("/sys/class/kfd/kfd/topology/nodes"),
) -> set[str]:
    """Lê da topologia KFD os prefixos PCI `DDDD:BB:DD.` das iGPUs RDNA 3.5 (`gfx1150`/`gfx1151`/`gfx1152`).

    @param raiz_kfd Diretório `/sys/class/kfd/kfd/topology/nodes`.
    @return set[str] Conjunto de prefixos `DDDD:BB:DD.` em minúsculas, ou vazio quando o KFD não está disponível.
    @llmdoc Impede que `_localizar_power1_cap_linux` selecione uma GPU discreta AMD (`0x1002`) numa máquina híbrida
            APU + dGPU quando a iGPU não expõe `power1_cap`.
    """
    alvos_rdna35 = {110500, 110501, 110502}
    prefixos: set[str] = set()
    if not raiz_kfd.is_dir():
        return prefixos
    for arq_prop in sorted(raiz_kfd.glob("*/properties")):
        try:
            texto = arq_prop.read_text(encoding="ascii", errors="replace")
        except OSError:
            continue
        campos: dict[str, int] = {}
        for linha in texto.splitlines():
            partes = linha.split()
            if len(partes) == 2 and partes[0] in ("gfx_target_version", "domain", "location_id"):
                try:
                    campos[partes[0]] = int(partes[1])
                except ValueError:
                    continue
        if campos.get("gfx_target_version") in alvos_rdna35 and "location_id" in campos:
            dominio = campos.get("domain", 0) & 0xFFFF
            loc = campos["location_id"]
            bus = (loc >> 8) & 0xFF
            dev_pci = (loc >> 3) & 0x1F
            prefixos.add(f"{dominio:04x}:{bus:02x}:{dev_pci:02x}.")
    return prefixos


def _localizar_power1_cap_linux(
    raiz_drm: Path = Path("/sys/class/drm"),
    raiz_kfd: Path = Path("/sys/class/kfd/kfd/topology/nodes"),
) -> Path | None:
    """Localiza `power1_cap` da APU integrada `amdgpu` (`vendor == 0x1002`) no sysfs Linux, ignorando dGPUs discretas.

    @param raiz_drm Raiz `/sys/class/drm` a inspecionar.
    @param raiz_kfd Raiz `/sys/class/kfd/kfd/topology/nodes` para casar o endereço PCI da APU RDNA 3.5.
    @return Path | None Caminho do `power1_cap` da APU, ou None quando o kernel/APU não o expõe.
    """
    if not raiz_drm.is_dir():
        return None
    prefixos_apu = _prefixos_pci_apu_rdna35_kfd(raiz_kfd)
    cartoes_amd: list[tuple[Path, str, list[Path]]] = []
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
                for linha in uevent.read_text(encoding="ascii", errors="replace").splitlines():
                    if linha.startswith("PCI_SLOT_NAME="):
                        pci_slot = linha.split("=", 1)[1].strip().lower()
                        break
            except OSError:
                pci_slot = ""
        caps = [c for c in sorted(dev.glob("hwmon/hwmon*/power1_cap")) if c.is_file()]
        cartoes_amd.append((dev, pci_slot, caps))

    if prefixos_apu:
        for _, pci_slot, caps in cartoes_amd:
            if any(pci_slot.startswith(pref) for pref in prefixos_apu):
                return caps[0] if caps else None
        return None

    if len(cartoes_amd) == 1:
        return cartoes_amd[0][2][0] if cartoes_amd[0][2] else None

    for dev, _, caps in cartoes_amd:
        if not caps:
            continue
        boot_vga = dev / "boot_vga"
        try:
            eh_boot = boot_vga.is_file() and boot_vga.read_text(encoding="ascii", errors="replace").strip() == "1"
        except OSError:
            eh_boot = False
        if not eh_boot:
            continue
        cap_max = caps[0].with_name("power1_cap_max")
        if cap_max.is_file():
            try:
                if int(cap_max.read_text(encoding="ascii").strip()) >= 150_000_000:
                    continue
            except (OSError, ValueError):
                pass
        return caps[0]
    return None


def _windows_em_bateria() -> bool:
    """Informa se o Windows está operando na bateria (`ACLineStatus == 0` via `GetSystemPowerStatus`).

    @return bool Verdadeiro somente quando `GetSystemPowerStatus` reporta `ACLineStatus == 0` (DC/bateria).
    """
    if os.name != "nt" or not hasattr(ctypes, "windll"):
        return False

    class _EstadoEnergiaSistema(ctypes.Structure):
        _fields_ = [
            ("ACLineStatus", ctypes.c_ubyte),
            ("BatteryFlag", ctypes.c_ubyte),
            ("BatteryLifePercent", ctypes.c_ubyte),
            ("SystemStatusFlag", ctypes.c_ubyte),
            ("BatteryLifeTime", ctypes.c_ulong),
            ("BatteryFullLifeTime", ctypes.c_ulong),
        ]

    estado = _EstadoEnergiaSistema()
    try:
        ok = ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(estado))
    except Exception:
        return False
    return bool(ok) and int(estado.ACLineStatus) == 0


def _ler_plano_economia_windows() -> tuple[bool, str]:
    """Lê de forma somente-leitura o esquema `powercfg` e o overlay AC/DC ativo do Windows 11.

    @return tuple[bool, str] `(em_economia, descricao_atual)`.
    """
    powercfg_exe = shutil.which("powercfg") or shutil.which("powercfg.exe") or r"C:\Windows\System32\powercfg.exe"
    esquema_txt = ""
    try:
        res_p = subprocess.run(
            [powercfg_exe, "/getactivescheme"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
        )
        if res_p.returncode == 0:
            esquema_txt = res_p.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        esquema_txt = ""

    esquema_low = esquema_txt.lower()
    if GUID_ESQUEMA_ECONOMIA_WINDOWS in esquema_low or "power saver" in esquema_low:
        return True, esquema_txt or "Power saver"

    # Se o esquema base for High performance ou Ultimate performance, o overlay de economia não se aplica.
    if (
        GUID_ESQUEMA_ALTO_DESEMPENHO_WINDOWS in esquema_low
        or GUID_ESQUEMA_DESEMPENHO_MAXIMO_WINDOWS in esquema_low
    ):
        return False, esquema_txt or "High performance"

    em_bateria = _windows_em_bateria()
    nome_valor_overlay = "ActiveOverlayDcPowerScheme" if em_bateria else "ActiveOverlayAcPowerScheme"
    fonte_txt = "DC/battery" if em_bateria else "AC"
    reg_exe = shutil.which("reg") or shutil.which("reg.exe") or r"C:\Windows\System32\reg.exe"
    overlay_txt = ""
    try:
        res_r = subprocess.run(
            [
                reg_exe,
                "query",
                r"HKLM\SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes",
                "/v",
                nome_valor_overlay,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
        )
        if res_r.returncode == 0:
            overlay_txt = res_r.stdout.strip().lower()
    except (OSError, subprocess.TimeoutExpired):
        overlay_txt = ""

    # Em builds do Windows 11 onde `PowerSetActiveOverlayScheme` atualiza o overlay efetivo em memória antes/sem a
    # subchave específica de AC/DC, confirma também via `powrprof.PowerGetActualOverlayScheme` se disponível.
    if not overlay_txt and os.name == "nt":
        ov_dll = _powrprof_ler_overlay_windows()
        if ov_dll:
            overlay_txt = ov_dll.lower()

    if GUID_OVERLAY_MELHOR_EFICIENCIA_WIN11 in overlay_txt:
        return True, f"Windows 11 Power Mode ({fonte_txt}): Best power efficiency"
    if GUID_OVERLAY_MELHOR_DESEMPENHO_WIN11 in overlay_txt:
        detalhe = f"{esquema_txt}; overlay ({fonte_txt})=Best performance" if esquema_txt else f"Best performance ({fonte_txt})"
        return False, detalhe
    return False, (esquema_txt or "unverified Windows power plan")


def _powrprof_ler_esquema_windows() -> str | None:
    """Lê o GUID do esquema de energia ativo via `powrprof.PowerGetActiveScheme` (fallback em `powercfg`).

    @return str | None GUID canônico em minúsculas, ou `None` se indisponível.
    """
    if os.name == "nt" and hasattr(ctypes, "WinDLL"):
        try:
            powr = ctypes.WinDLL("powrprof.dll")
            k32 = ctypes.WinDLL("kernel32.dll")
            fn = powr.PowerGetActiveScheme
            fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
            fn.restype = ctypes.c_uint32
            k32.LocalFree.argtypes = [ctypes.c_void_p]
            k32.LocalFree.restype = ctypes.c_void_p
            ptr = ctypes.c_void_p()
            rc = fn(None, ctypes.byref(ptr))
            if rc == 0 and ptr.value:
                try:
                    bruto = ctypes.string_at(ptr.value, 16)
                    return str(uuid.UUID(bytes_le=bruto)).lower()
                finally:
                    k32.LocalFree(ptr)
        except Exception:
            pass
    powercfg_exe = shutil.which("powercfg") or shutil.which("powercfg.exe") or r"C:\Windows\System32\powercfg.exe"
    try:
        res = subprocess.run(
            [powercfg_exe, "/getactivescheme"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
        )
        if res.returncode == 0:
            achado = _PADRAO_GUID.search(res.stdout)
            if achado:
                return achado.group(0).lower()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def _powrprof_definir_esquema_windows(guid_esquema: str) -> bool:
    """Ativa o esquema de energia `guid_esquema` via `powrprof.PowerSetActiveScheme` ou `powercfg /setactive`.

    @param guid_esquema GUID canônico do esquema de energia do Windows.
    @return bool Verdadeiro quando o esquema foi aplicado com código `0`.
    """
    guid_limpo = str(uuid.UUID(guid_esquema)).lower()
    if os.name == "nt" and hasattr(ctypes, "WinDLL"):
        try:
            powr = ctypes.WinDLL("powrprof.dll")
            fn = powr.PowerSetActiveScheme
            fn.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            fn.restype = ctypes.c_uint32
            if fn(None, uuid.UUID(guid_limpo).bytes_le) == 0:
                return True
        except Exception:
            pass
    powercfg_exe = shutil.which("powercfg") or shutil.which("powercfg.exe") or r"C:\Windows\System32\powercfg.exe"
    try:
        res = subprocess.run(
            [powercfg_exe, "/setactive", guid_limpo],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=6.0,
            check=False,
        )
        if res.returncode == 0:
            return True
        if guid_limpo == GUID_ESQUEMA_ECONOMIA_WINDOWS:
            subprocess.run(
                [powercfg_exe, "-duplicatescheme", guid_limpo, guid_limpo],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=6.0,
                check=False,
            )
            res2 = subprocess.run(
                [powercfg_exe, "/setactive", guid_limpo],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=6.0,
                check=False,
            )
            return res2.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        pass
    return False


def _powrprof_ler_overlay_windows() -> str | None:
    """Lê o GUID do overlay `Power Mode` ativo no Windows 11 (`PowerGetActualOverlayScheme` ou registro).

    @return str | None GUID canônico do overlay ativo (`00000000-...` para `Balanced`), ou `None` se indisponível.
    """
    if os.name == "nt" and hasattr(ctypes, "WinDLL"):
        try:
            powr = ctypes.WinDLL("powrprof.dll")
            if hasattr(powr, "PowerGetActualOverlayScheme"):
                fn = powr.PowerGetActualOverlayScheme
                fn.argtypes = [ctypes.c_char_p]
                fn.restype = ctypes.c_uint32
                buf = ctypes.create_string_buffer(16)
                if fn(buf) == 0:
                    return str(uuid.UUID(bytes_le=buf.raw)).lower()
        except Exception:
            pass
    nome_valor = "ActiveOverlayDcPowerScheme" if _windows_em_bateria() else "ActiveOverlayAcPowerScheme"
    reg_exe = shutil.which("reg") or shutil.which("reg.exe") or r"C:\Windows\System32\reg.exe"
    try:
        res_r = subprocess.run(
            [reg_exe, "query", r"HKLM\SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes", "/v", nome_valor],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
        )
        if res_r.returncode == 0:
            achado = _PADRAO_GUID.search(res_r.stdout)
            if achado:
                return achado.group(0).lower()
            return None
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def _powrprof_definir_overlay_windows(guid_overlay: str) -> bool:
    """Define o overlay `Power Mode` do Windows 11 via `powrprof.PowerSetActiveOverlayScheme`.

    @param guid_overlay GUID canônico do overlay (`961cc777-...` para `Best power efficiency`, `00000000-...` para `Balanced`).
    @return bool Verdadeiro quando `PowerSetActiveOverlayScheme` existe e retornou `0`.
    """
    if os.name != "nt" or not hasattr(ctypes, "WinDLL"):
        return False
    try:
        guid_limpo = str(uuid.UUID(guid_overlay)).lower()
        powr = ctypes.WinDLL("powrprof.dll")
        if not hasattr(powr, "PowerSetActiveOverlayScheme"):
            return False
        fn = powr.PowerSetActiveOverlayScheme
        fn.argtypes = [ctypes.c_char_p]
        fn.restype = ctypes.c_uint32
        return fn(uuid.UUID(guid_limpo).bytes_le) == 0
    except Exception:
        return False


def _avisar_override_ghelper_se_ativo(teto_w: int) -> None:
    """Emite aviso informativo no `stderr` caso exista `GHelper\\config.json` com override customizado `> teto_w`.

    @param teto_w Limite máximo de referência do modo Eco (`40 W`).
    @return None
    @llmdoc `--apply-system-power` nunca depende de G-Helper nem modifica `config.json`; apenas alerta o usuário caso um
            perfil customizado do G-Helper esteja configurado para sobrescrever o modo de energia do Windows.
    """
    appdata = os.environ.get("APPDATA", "")
    if not appdata:
        return
    caminho_cfg = Path(appdata) / "GHelper" / "config.json"
    if not caminho_cfg.is_file():
        return
    try:
        dados_cfg = json.loads(caminho_cfg.read_text(encoding="utf-8"))
        modo = dados_cfg.get("performance_mode")
        if isinstance(modo, int) and not isinstance(modo, bool) and dados_cfg.get(f"auto_apply_power_{modo}") == 1:
            limites = [
                int(dados_cfg[ch])
                for ch in (f"limit_total_{modo}", f"limit_slow_{modo}", f"limit_fast_{modo}")
                if isinstance(dados_cfg.get(ch), int) and not isinstance(dados_cfg.get(ch), bool)
            ]
            if limites and max(limites) > teto_w:
                print(
                    f"napkin: notice: Windows Power Mode switched to power-saving, while G-Helper profile {modo} has "
                    f"custom power limits ({max(limites)} W > {teto_w} W) configured in {caminho_cfg}.",
                    file=sys.stderr,
                    flush=True,
                )
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pass


def _ler_perfil_powerprofilesctl_linux() -> str | None:
    """Lê o perfil ativo do `powerprofilesctl` no Linux (`power-saver`, `balanced` ou `performance`), se disponível.

    @return str | None Nome do perfil ativo em minúsculas, ou `None` quando o utilitário/daemon não está ativo.
    """
    exe = shutil.which("powerprofilesctl")
    if not exe:
        return None
    try:
        res = subprocess.run(
            [exe, "get"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
        )
        if res.returncode == 0:
            val = res.stdout.strip().lower()
            if val:
                return val
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def _definir_perfil_powerprofilesctl_linux(perfil: str) -> bool:
    """Aplica `perfil` via `powerprofilesctl set <perfil>` no Linux (funciona sem `sudo` via D-Bus/Polkit em desktop).

    @param perfil Perfil desejado (ex.: `"power-saver"`, `"balanced"`, `"performance"`).
    @return bool Verdadeiro quando o comando retornou código `0`.
    """
    exe = shutil.which("powerprofilesctl")
    if not exe:
        return False
    try:
        res = subprocess.run(
            [exe, "set", str(perfil)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=6.0,
            check=False,
        )
        return res.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _calcular_alvo_uw_power1_cap(cap: Path, alvo_w: int) -> int:
    """Calcula o valor em microwatts para `power1_cap`, respeitando `power1_cap_min` e `power1_cap_max` para evitar `EINVAL`.

    @param cap Caminho de `hwmon/hwmon*/power1_cap`.
    @param alvo_w Meta em Watts (ex.: `36 W`).
    @return int Valor em microwatts ajustado aos limites expostos pelo driver `amdgpu`.
    """
    alvo_uw = int(alvo_w) * 1_000_000
    cap_min = cap.with_name("power1_cap_min")
    cap_max = cap.with_name("power1_cap_max")
    if cap_min.is_file():
        try:
            min_uw = int(cap_min.read_text(encoding="ascii").strip())
            if min_uw > 0:
                alvo_uw = max(alvo_uw, min_uw)
        except (OSError, ValueError):
            pass
    if cap_max.is_file():
        try:
            max_uw = int(cap_max.read_text(encoding="ascii").strip())
            if max_uw > 0:
                alvo_uw = min(alvo_uw, max_uw)
        except (OSError, ValueError):
            pass
    return alvo_uw


def aplicar_modo_economia_sistema(
    pasta_dados: Path,
    limite_max_w: int = LIMITE_MAXIMO_ECO_W,
    *,
    alvo_aplicar_w: int = LIMITE_ALVO_APLICAR_ECO_W,
    raiz_drm: Path = Path("/sys/class/drm"),
    raiz_kfd: Path = Path("/sys/class/kfd/kfd/topology/nodes"),
    caminho_perfil_acpi: Path = Path("/sys/firmware/acpi/platform_profile"),
) -> int | None:
    """Aplica o modo de economia do SO (`--apply-system-power`) salvando o estado anterior para restauração na saída.

    @param pasta_dados Pasta `dados/` ou `dados/residente/` onde `energia-eco-sistema.json` será gravado.
    @param limite_max_w Limite máximo aceito pelo modo Eco (`40 W` padrão).
    @param alvo_aplicar_w Meta em Watts (`36 W` padrão) caso `power1_cap` seja gravável no Linux.
    @param raiz_drm Raiz `/sys/class/drm` no Linux.
    @param raiz_kfd Raiz `/sys/class/kfd/kfd/topology/nodes` no Linux.
    @param caminho_perfil_acpi Caminho `/sys/firmware/acpi/platform_profile` no Linux.
    @return int | None Watts efetivos aplicados quando mensuráveis em `power1_cap`, ou `None` quando aplicado via perfil do SO.
    @throws SystemExit Se o sistema operacional não permitir aplicar o modo de economia nem já estiver em `<= 40 W`.
    """
    teto_w = int(limite_max_w)
    if not (1 <= teto_w <= LIMITE_MAXIMO_ECO_W):
        raise SystemExit(
            f"--eco-mode maximum allowed power threshold must be between 1 and {LIMITE_MAXIMO_ECO_W} W, got {limite_max_w} W"
        )
    guarda = caminho_guarda_sistema_eco(pasta_dados)
    plat_esperada = "windows" if eh_windows() else "linux"
    guarda_existente: dict[str, Any] | None = None
    if guarda.exists():
        try:
            lido = json.loads(guarda.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as erro:
            raise SystemExit(
                f"--apply-system-power refused to overwrite unreadable power guard {guarda}: {erro}. "
                f"Restore your system power settings and fix or remove {guarda} before retrying."
            ) from None
        if not isinstance(lido, dict) or lido.get("plataforma") != plat_esperada:
            raise SystemExit(
                f"--apply-system-power found invalid or cross-platform power guard {guarda} "
                f"(expected platform '{plat_esperada}'). Restore your system power settings and remove {guarda}."
            )
        guarda_existente = lido

    if eh_windows():
        ja_em_eco, desc_atual = _ler_plano_economia_windows()
        if ja_em_eco and guarda_existente is None:
            _avisar_override_ghelper_se_ativo(teto_w)
            print(f"Eco mode system power already active: {desc_atual}", flush=True)
            return None

        em_bateria_atual = bool(_windows_em_bateria())
        fonte_chave = "dc" if em_bateria_atual else "ac"
        esquema_ativo_agora = _powrprof_ler_esquema_windows()
        esquema_ant = (
            str(guarda_existente["esquema_anterior_guid"])
            if guarda_existente and guarda_existente.get("esquema_anterior_guid")
            else esquema_ativo_agora
        )
        overlay_lido_agora = _powrprof_ler_overlay_windows()
        overlays_salvos: dict[str, str] = {}
        if guarda_existente is not None:
            if isinstance(guarda_existente.get("overlays_anteriores"), dict):
                overlays_salvos = {
                    str(k): str(v)
                    for k, v in guarda_existente["overlays_anteriores"].items()
                    if k in ("ac", "dc") and isinstance(v, str) and v
                }
            elif isinstance(guarda_existente.get("overlay_anterior_guid"), str) and guarda_existente["overlay_anterior_guid"]:
                f_ant = "dc" if bool(guarda_existente.get("em_bateria_anterior", em_bateria_atual)) else "ac"
                overlays_salvos[f_ant] = str(guarda_existente["overlay_anterior_guid"])
        overlay_ant: str | None = overlays_salvos.get(fonte_chave, overlay_lido_agora)
        if not esquema_ant:
            raise SystemExit(
                "--apply-system-power could not read the active Windows power scheme GUID (powrprof.dll / powercfg)."
            )

        criou_guarda = guarda_existente is None
        adicionou_fonte_guarda = False
        if criou_guarda:
            if overlay_ant is not None:
                overlays_salvos[fonte_chave] = overlay_ant
            _gravar_guarda_atomica(
                guarda,
                {
                    "plataforma": "windows",
                    "esquema_anterior_guid": esquema_ant,
                    "overlay_anterior_guid": overlay_ant,
                    "em_bateria_anterior": em_bateria_atual,
                    "overlays_anteriores": overlays_salvos,
                    "descricao_anterior": desc_atual,
                },
            )
        elif (
            not ja_em_eco
            and (
                (overlay_ant is not None and fonte_chave not in overlays_salvos)
                or not guarda_existente.get("esquema_anterior_guid")
            )
        ):
            if overlay_ant is not None and fonte_chave not in overlays_salvos:
                overlays_salvos[fonte_chave] = overlay_ant
            dados_atualizados = dict(guarda_existente)
            dados_atualizados["esquema_anterior_guid"] = esquema_ant
            dados_atualizados["overlays_anteriores"] = dict(overlays_salvos)
            if overlay_ant is not None and not dados_atualizados.get("overlay_anterior_guid"):
                dados_atualizados["overlay_anterior_guid"] = overlay_ant
                dados_atualizados["em_bateria_anterior"] = em_bateria_atual
            _gravar_guarda_atomica(guarda, dados_atualizados)
            adicionou_fonte_guarda = True

        aplicou_win = False
        desc_pos = desc_atual
        try:
            # Só altera o overlay `Power Mode` quando o GUID anterior da fonte atual pôde ser lido com segurança (`overlay_ant is not None`).
            if overlay_ant is not None:
                esquema_base_ok = (
                    (esquema_ativo_agora is not None and esquema_ativo_agora.lower() == GUID_ESQUEMA_EQUILIBRADO_WINDOWS)
                    or _powrprof_definir_esquema_windows(GUID_ESQUEMA_EQUILIBRADO_WINDOWS)
                )
                if esquema_base_ok and _powrprof_definir_overlay_windows(GUID_OVERLAY_MELHOR_EFICIENCIA_WIN11):
                    ok_pos, desc_pos = _ler_plano_economia_windows()
                    if ok_pos:
                        aplicou_win = True
            # Fallback para SKUs/máquinas sem suporte/leitura de overlay: ativa diretamente o esquema `Power saver`.
            if not aplicou_win and _powrprof_definir_esquema_windows(GUID_ESQUEMA_ECONOMIA_WINDOWS):
                ok_pos, desc_pos = _ler_plano_economia_windows()
                if ok_pos:
                    aplicou_win = True
        except BaseException:
            if criou_guarda:
                restaurar_potencia_eco(pasta_dados)
            elif adicionou_fonte_guarda and guarda_existente is not None:
                with contextlib.suppress(OSError):
                    _gravar_guarda_atomica(guarda, guarda_existente)
            raise

        if not aplicou_win:
            if criou_guarda:
                restaurar_potencia_eco(pasta_dados)
            elif adicionou_fonte_guarda and guarda_existente is not None:
                with contextlib.suppress(OSError):
                    _gravar_guarda_atomica(guarda, guarda_existente)
            raise SystemExit(
                f"--apply-system-power failed to switch Windows 11 from '{desc_atual}' to power-saving mode "
                "('Best power efficiency' / 'Power saver'). Switch your Windows Power Mode manually or check group policy."
            )

        _avisar_override_ghelper_se_ativo(teto_w)
        print(
            f"Eco mode system power applied (--apply-system-power): {desc_pos} "
            f"(previous mode saved to {guarda.name} and will be restored on unload)",
            flush=True,
        )
        return None

    # Linux: verifica estado atual de `power1_cap` e `platform_profile` / `powerprofilesctl`.
    cap = _localizar_power1_cap_linux(raiz_drm=raiz_drm, raiz_kfd=raiz_kfd)
    atual_uw = 0
    if cap is not None:
        try:
            atual_uw = int(cap.read_text(encoding="ascii").strip())
        except (OSError, ValueError):
            atual_uw = 0

    perfil_acpi_atual: str | None = None
    if caminho_perfil_acpi.is_file():
        try:
            perfil_acpi_atual = caminho_perfil_acpi.read_text(encoding="ascii", errors="replace").strip().lower()
        except OSError:
            perfil_acpi_atual = None

    perfil_ppd_atual = _ler_perfil_powerprofilesctl_linux()
    cap_ja_ok = atual_uw > 0 and atual_uw <= (teto_w * 1_000_000)
    perfil_ja_ok = (perfil_acpi_atual in ("low-power", "quiet")) or (perfil_ppd_atual == "power-saver")

    if guarda_existente is None and (
        (cap_ja_ok and (perfil_acpi_atual is None or perfil_ja_ok))
        or (atual_uw <= 0 and perfil_ja_ok)
    ):
        watts_atuais = max(1, round(atual_uw / 1_000_000.0)) if cap_ja_ok else None
        detalhe_ja = f"{watts_atuais} W via {cap}" if watts_atuais is not None else (
            f"powerprofilesctl='{perfil_ppd_atual}'" if perfil_ppd_atual == "power-saver" else f"ACPI='{perfil_acpi_atual}'"
        )
        print(f"Eco mode system power already active: {detalhe_ja}", flush=True)
        return watts_atuais

    dados_guarda_lnx: dict[str, Any] = (
        dict(guarda_existente)
        if guarda_existente is not None
        else {"plataforma": "linux"}
    )
    criou_guarda_lnx = False
    completou_guarda_lnx = False
    campos_novos_lnx: set[str] = set()
    if "perfil_ppd_anterior" not in dados_guarda_lnx and perfil_ppd_atual and perfil_ppd_atual != "power-saver":
        dados_guarda_lnx["perfil_ppd_anterior"] = perfil_ppd_atual
        campos_novos_lnx.add("ppd")
    if "perfil_acpi_anterior" not in dados_guarda_lnx and perfil_acpi_atual and perfil_acpi_atual not in ("low-power", "quiet"):
        dados_guarda_lnx["perfil_acpi_anterior"] = perfil_acpi_atual
        dados_guarda_lnx["caminho_perfil_acpi"] = str(caminho_perfil_acpi)
        campos_novos_lnx.add("acpi")
    if "microwatts_anterior" not in dados_guarda_lnx and cap is not None and atual_uw > (teto_w * 1_000_000):
        dados_guarda_lnx["microwatts_anterior"] = atual_uw
        dados_guarda_lnx["caminho_power1_cap"] = str(cap)
        campos_novos_lnx.add("cap")
    if guarda_existente is None:
        if len(dados_guarda_lnx) > 1:
            _gravar_guarda_atomica(guarda, dados_guarda_lnx)
            criou_guarda_lnx = True
    elif campos_novos_lnx:
        _gravar_guarda_atomica(guarda, dados_guarda_lnx)
        completou_guarda_lnx = True

    acoes_aplicadas: list[str] = []
    watts_aplicados: int | None = None
    try:
        # 1) Tenta `powerprofilesctl set power-saver` (funciona sem root em desktops Linux via D-Bus/Polkit).
        if (
            perfil_ppd_atual is not None
            and perfil_ppd_atual != "power-saver"
            and _definir_perfil_powerprofilesctl_linux("power-saver")
        ):
            acoes_aplicadas.append("powerprofilesctl='power-saver'")
            if caminho_perfil_acpi.is_file():
                try:
                    perfil_acpi_atual = caminho_perfil_acpi.read_text(encoding="ascii", errors="replace").strip().lower()
                except OSError:
                    pass

        # 2) Fallback direto em `/sys/firmware/acpi/platform_profile` (servidores/terminais com permissão de escrita).
        if (
            perfil_acpi_atual is not None
            and perfil_acpi_atual not in ("low-power", "quiet")
            and caminho_perfil_acpi.is_file()
        ):
            escolhas_arq = caminho_perfil_acpi.with_name("platform_profile_choices")
            escolhas: list[str] = []
            if escolhas_arq.is_file():
                try:
                    escolhas = escolhas_arq.read_text(encoding="ascii", errors="replace").strip().lower().split()
                except OSError:
                    escolhas = []
            candidatos_acpi = [c for c in ("low-power", "quiet") if (not escolhas or c in escolhas)] or ["low-power", "quiet"]
            for cand in candidatos_acpi:
                try:
                    caminho_perfil_acpi.write_text(f"{cand}\n", encoding="ascii")
                    perfil_acpi_atual = cand
                    acoes_aplicadas.append(f"platform_profile='{cand}'")
                    break
                except OSError:
                    continue

        # 3) Re-lê `power1_cap` (o perfil ACPI pode já tê-lo reduzido) e grava `alvo_aplicar_w` (`36 W`) se ainda `> teto_w` e gravável.
        if cap is not None:
            try:
                atual_uw = int(cap.read_text(encoding="ascii").strip())
            except (OSError, ValueError):
                atual_uw = 0
            if atual_uw > (teto_w * 1_000_000):
                alvo_uw = _calcular_alvo_uw_power1_cap(cap, min(teto_w, max(1, int(alvo_aplicar_w))))
                if alvo_uw <= (teto_w * 1_000_000):
                    try:
                        cap.write_text(f"{alvo_uw}\n", encoding="ascii")
                        atual_uw = int(cap.read_text(encoding="ascii").strip())
                        acoes_aplicadas.append(f"power1_cap={atual_uw // 1_000_000} W")
                    except OSError:
                        pass
            if 0 < atual_uw <= (teto_w * 1_000_000):
                watts_aplicados = max(1, round(atual_uw / 1_000_000.0))

        # Confere se o sistema efetivamente entrou em `<= 40 W` ou em perfil de economia (`power-saver` / `low-power` / `quiet`).
        perfil_ppd_pos = _ler_perfil_powerprofilesctl_linux()
        em_eco_pos = (
            watts_aplicados is not None
            or (atual_uw <= 0 and (perfil_acpi_atual in ("low-power", "quiet") or perfil_ppd_pos == "power-saver"))
            or (acoes_aplicadas and atual_uw <= (teto_w * 1_000_000))
        )
        if not em_eco_pos or (cap is not None and atual_uw > (teto_w * 1_000_000)):
            detalhe_falha = (
                f"APU power1_cap is still {atual_uw / 1_000_000.0:.1f} W (> {teto_w} W, permission denied or min cap > {teto_w} W on {cap})"
                if (cap is not None and atual_uw > (teto_w * 1_000_000))
                else "neither 'powerprofilesctl' nor writable '/sys/firmware/acpi/platform_profile' / 'power1_cap' is available"
            )
            raise SystemExit(
                f"--apply-system-power could not switch Linux to <= {teto_w} W power-saving mode ({detalhe_falha}). "
                "Install power-profiles-daemon ('powerprofilesctl') or grant write access to power1_cap / platform_profile."
            )
    except BaseException:
        if criou_guarda_lnx:
            restaurar_potencia_eco(pasta_dados)
        elif completou_guarda_lnx and guarda_existente is not None:
            if "ppd" in campos_novos_lnx and isinstance(dados_guarda_lnx.get("perfil_ppd_anterior"), str):
                _definir_perfil_powerprofilesctl_linux(str(dados_guarda_lnx["perfil_ppd_anterior"]))
            if "acpi" in campos_novos_lnx and caminho_perfil_acpi.is_file() and isinstance(dados_guarda_lnx.get("perfil_acpi_anterior"), str):
                with contextlib.suppress(OSError):
                    caminho_perfil_acpi.write_text(f"{dados_guarda_lnx['perfil_acpi_anterior']}\n", encoding="ascii")
            with contextlib.suppress(OSError):
                _gravar_guarda_atomica(guarda, guarda_existente)
        raise

    resumo_acoes = ", ".join(acoes_aplicadas) if acoes_aplicadas else "verified active eco profile"
    print(
        f"Eco mode system power applied (--apply-system-power): {resumo_acoes} "
        f"(previous mode saved to {guarda.name} and will be restored on unload)",
        flush=True,
    )
    return watts_aplicados


def verificar_potencia_eco_somente_leitura(
    limite_max_w: int = LIMITE_MAXIMO_ECO_W,
    *,
    raiz_drm: Path = Path("/sys/class/drm"),
    raiz_kfd: Path = Path("/sys/class/kfd/kfd/topology/nodes"),
    caminho_perfil_acpi: Path = Path("/sys/firmware/acpi/platform_profile"),
) -> int | None:
    """Confere em modo 100% somente-leitura que o sistema está limitado a `<= limite_max_w` (`40 W`) ou em economia.

    @param limite_max_w Teto máximo aceito em Watts (padrão `40 W`).
    @param raiz_drm Raiz `/sys/class/drm` no Linux.
    @param raiz_kfd Raiz `/sys/class/kfd/kfd/topology/nodes` no Linux.
    @param caminho_perfil_acpi Caminho `/sys/firmware/acpi/platform_profile` no Linux.
    @return int | None Watts lidos do sistema quando há leitura numérica `<= limite_max_w`, ou `None` quando confirmado
            pelo perfil de economia de energia do SO (`Power saver` / `Best power efficiency` / `low-power`).
    @throws SystemExit Se a potência configurada for `> limite_max_w` ou o sistema estiver fora do plano de economia.
    """
    teto_w = int(limite_max_w)
    if not (1 <= teto_w <= LIMITE_MAXIMO_ECO_W):
        raise SystemExit(
            f"--eco-mode maximum allowed power threshold must be between 1 and {LIMITE_MAXIMO_ECO_W} W, got {limite_max_w} W"
        )

    if eh_windows():
        appdata = os.environ.get("APPDATA", "")
        caminho_cfg = Path(appdata) / "GHelper" / "config.json" if appdata else Path()
        if appdata and caminho_cfg.is_file():
            try:
                dados_cfg = json.loads(caminho_cfg.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as erro:
                raise SystemExit(f"--eco-mode could not read {caminho_cfg}: {erro}") from None
            modo = dados_cfg.get("performance_mode")
            if not isinstance(modo, int) or isinstance(modo, bool):
                raise SystemExit(
                    f"--eco-mode cancelled: {caminho_cfg} has no valid integer performance_mode. "
                    f"Without --apply-system-power, NAPKIN never modifies your system power settings; configure a "
                    f"<= {teto_w} W power profile in your system power plan / G-Helper or pass --apply-system-power."
                )
            chave_auto = f"auto_apply_power_{modo}"
            if dados_cfg.get(chave_auto) == 1:
                chaves = (f"limit_total_{modo}", f"limit_slow_{modo}", f"limit_fast_{modo}")
                faltando = [
                    ch for ch in chaves
                    if not isinstance(dados_cfg.get(ch), int) or isinstance(dados_cfg.get(ch), bool) or int(dados_cfg[ch]) < 1
                ]
                if faltando:
                    raise SystemExit(
                        f"--eco-mode cancelled: G-Helper profile {modo} in {caminho_cfg} has {chave_auto}=1 without "
                        f"valid power limits ({', '.join(faltando)}). Set all power limits <= {teto_w} W in your "
                        "system power plan / G-Helper (or pass --apply-system-power) before starting --eco-mode."
                    )
                valores = {ch: int(dados_cfg[ch]) for ch in chaves}
                maior_w = max(valores.values())
                if maior_w > teto_w:
                    resumo_lim = ", ".join(f"{ch}={val} W" for ch, val in valores.items())
                    raise SystemExit(
                        f"--eco-mode cancelled: current system power limit is {maior_w} W (> {teto_w} W) in G-Helper "
                        f"profile {modo} ({resumo_lim}). Without --apply-system-power, NAPKIN never modifies your user "
                        f"power settings; set your maximum power to <= {teto_w} W or pass --eco-mode --apply-system-power."
                    )
                print(
                    f"Eco mode power verified (read-only): {maior_w} W (<= {teto_w} W in G-Helper profile {modo})",
                    flush=True,
                )
                return maior_w

        em_economia, detalhe_win = _ler_plano_economia_windows()
        if not em_economia:
            raise SystemExit(
                f"--eco-mode cancelled: system power plan is not in power-saving mode ({detalhe_win}) and no "
                f"<= {teto_w} W power cap is active. Without --apply-system-power, NAPKIN never modifies your user "
                f"power settings; switch Windows Power Mode to 'Best power efficiency' / 'Power saver' or pass "
                "--eco-mode --apply-system-power."
            )
        print(f"Eco mode power plan verified (read-only): {detalhe_win}", flush=True)
        return None

    cap = _localizar_power1_cap_linux(raiz_drm=raiz_drm, raiz_kfd=raiz_kfd)
    if cap is not None:
        try:
            atual_uw = int(cap.read_text(encoding="ascii").strip())
        except (OSError, ValueError) as erro:
            raise SystemExit(f"--eco-mode could not read APU power cap from {cap}: {erro}") from None
        if atual_uw > 0:
            teto_uw = teto_w * 1_000_000
            atual_w = atual_uw / 1_000_000.0
            if atual_uw > teto_uw:
                raise SystemExit(
                    f"--eco-mode cancelled: current APU power limit is {atual_w:.1f} W (> {teto_w} W in {cap}). "
                    f"Without --apply-system-power, NAPKIN never modifies your user power settings; set your maximum "
                    f"power <= {teto_w} W or pass --eco-mode --apply-system-power."
                )
            watts_ef = max(1, round(atual_w))
            print(f"Eco mode power verified (read-only): {watts_ef} W (<= {teto_w} W via {cap})", flush=True)
            return watts_ef

    if caminho_perfil_acpi.is_file():
        try:
            perfil = caminho_perfil_acpi.read_text(encoding="ascii", errors="replace").strip().lower()
        except OSError as erro:
            raise SystemExit(f"--eco-mode could not read {caminho_perfil_acpi}: {erro}") from None
        if perfil in ("low-power", "quiet"):
            print(f"Eco mode power profile verified (read-only): ACPI platform_profile='{perfil}'", flush=True)
            return None
        raise SystemExit(
            f"--eco-mode cancelled: Linux system power profile is '{perfil}' (expected 'low-power' or 'quiet', "
            f"<= {teto_w} W). Without --apply-system-power, NAPKIN never modifies your user power settings; switch "
            "your system power plan (e.g. 'powerprofilesctl set power-saver') or pass --eco-mode --apply-system-power."
        )

    raise SystemExit(
        f"--eco-mode cancelled: could not confirm a <= {teto_w} W power limit on Linux (neither amdgpu power1_cap "
        f"nor {caminho_perfil_acpi} is available). Configure <= {teto_w} W in your system/BIOS power plan or pass "
        "--eco-mode --apply-system-power."
    )


def aplicar_limite_potencia_eco(
    pasta_dados: Path | None = None,
    watts: int = LIMITE_MAXIMO_ECO_W,
    *,
    aplicar_no_host: bool = False,
) -> int | None:
    """Valida `<= watts` em modo somente-leitura ou, com `aplicar_no_host=True`, aplica o perfil de economia no SO.

    @param pasta_dados Pasta `dados/` ou `dados/residente/` (obrigatória quando `aplicar_no_host=True`).
    @param watts Limite máximo aceito em Watts (padrão `40 W`).
    @param aplicar_no_host Verdadeiro quando o usuário passou `--apply-system-power`.
    @return int | None Watts lidos/aplicados quando disponíveis (`<= watts`), ou `None` quando validado por perfil do SO.
    @throws SystemExit Se a verificação falhar (sem `aplicar_no_host`) ou o SO recusar a troca (com `aplicar_no_host`).
    """
    teto = min(LIMITE_MAXIMO_ECO_W, max(1, int(watts)))
    if aplicar_no_host:
        if pasta_dados is None:
            raise ValueError("pasta_dados is required when aplicar_no_host=True (--apply-system-power)")
        return aplicar_modo_economia_sistema(pasta_dados, limite_max_w=teto)
    return verificar_potencia_eco_somente_leitura(limite_max_w=teto)


def restaurar_potencia_eco(pasta_dados: Path | None = None) -> bool:
    """Restaura o modo de energia anterior do SO salvo por `--apply-system-power` (ou avisa sobre guarda legada).

    @param pasta_dados Pasta `dados/` ou `dados/residente/`.
    @return bool Verdadeiro quando uma guarda ativa de `--apply-system-power` (`energia-eco-sistema.json`) foi restaurada.
    """
    if pasta_dados is None:
        return False

    restaurou_sistema = False
    guarda_sis = caminho_guarda_sistema_eco(pasta_dados)
    if guarda_sis.exists():
        try:
            dados = json.loads(guarda_sis.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as erro:
            with contextlib.suppress(OSError, ValueError):
                print(
                    f"napkin: warning: could not read {guarda_sis} while restoring system power mode: {erro}",
                    file=sys.stderr,
                    flush=True,
                )
            dados = None

        plat_esperada = "windows" if eh_windows() else "linux"
        if dados is not None and (not isinstance(dados, dict) or dados.get("plataforma") != plat_esperada):
            with contextlib.suppress(OSError, ValueError):
                print(
                    f"napkin: warning: retained power guard {guarda_sis} because its platform "
                    f"({dados.get('plataforma') if isinstance(dados, dict) else type(dados).__name__!r}) "
                    f"does not match current platform '{plat_esperada}'.",
                    file=sys.stderr,
                    flush=True,
                )
        elif isinstance(dados, dict):
            plat = dados.get("plataforma")
            erros_rest: list[str] = []
            detalhes_rest: list[str] = []
            dados_pendentes: dict[str, Any] = dict(dados)
            if plat == "windows" and eh_windows():
                fonte_atual = "dc" if _windows_em_bateria() else "ac"
                overlays_map: dict[str, str] = {}
                if isinstance(dados.get("overlays_anteriores"), dict):
                    overlays_map = {
                        str(k): str(v)
                        for k, v in dados["overlays_anteriores"].items()
                        if k in ("ac", "dc") and isinstance(v, str) and v
                    }
                elif isinstance(dados.get("overlay_anterior_guid"), str) and dados["overlay_anterior_guid"]:
                    f_salva = (
                        ("dc" if bool(dados["em_bateria_anterior"]) else "ac")
                        if "em_bateria_anterior" in dados
                        else fonte_atual
                    )
                    overlays_map[f_salva] = str(dados["overlay_anterior_guid"])

                if fonte_atual in overlays_map:
                    ov_ant = overlays_map[fonte_atual]
                    # Overlays do Windows 11 exigem `Balanced` ativo no momento da aplicação/limpeza.
                    esq_agora = _powrprof_ler_esquema_windows()
                    ok_base = (
                        (esq_agora is not None and esq_agora.lower() == GUID_ESQUEMA_EQUILIBRADO_WINDOWS)
                        or _powrprof_definir_esquema_windows(GUID_ESQUEMA_EQUILIBRADO_WINDOWS)
                    )
                    if not ok_base:
                        erros_rest.append("failed to activate Windows Balanced scheme before restoring power overlay")
                    elif _powrprof_definir_overlay_windows(ov_ant):
                        detalhes_rest.append(f"overlay({fonte_atual.upper()})={ov_ant}")
                        overlays_map.pop(fonte_atual, None)
                    else:
                        erros_rest.append(f"failed to restore Windows {fonte_atual.upper()} power overlay {ov_ant}")

                for outra_fonte, ov_pend in overlays_map.items():
                    if outra_fonte != fonte_atual:
                        erros_rest.append(
                            f"cannot restore Windows {outra_fonte.upper()} power overlay ({ov_pend}) "
                            f"while running on {fonte_atual.upper()} power"
                        )

                if overlays_map:
                    dados_pendentes["overlays_anteriores"] = dict(overlays_map)
                    prim_f, prim_ov = next(iter(overlays_map.items()))
                    dados_pendentes["overlay_anterior_guid"] = prim_ov
                    dados_pendentes["em_bateria_anterior"] = prim_f == "dc"
                else:
                    dados_pendentes.pop("overlays_anteriores", None)
                    dados_pendentes.pop("overlay_anterior_guid", None)
                    dados_pendentes.pop("em_bateria_anterior", None)

                esq_ant = dados.get("esquema_anterior_guid")
                if isinstance(esq_ant, str) and esq_ant:
                    if _powrprof_definir_esquema_windows(esq_ant):
                        detalhes_rest.append(f"scheme={esq_ant}")
                        if not overlays_map:
                            dados_pendentes.pop("esquema_anterior_guid", None)
                    else:
                        erros_rest.append(f"failed to restore Windows power scheme {esq_ant}")
            elif plat == "linux" and not eh_windows():
                ppd_ant = dados.get("perfil_ppd_anterior")
                if isinstance(ppd_ant, str) and ppd_ant:
                    if _definir_perfil_powerprofilesctl_linux(ppd_ant) or _ler_perfil_powerprofilesctl_linux() == ppd_ant.lower():
                        detalhes_rest.append(f"powerprofilesctl='{ppd_ant}'")
                        dados_pendentes.pop("perfil_ppd_anterior", None)
                    else:
                        erros_rest.append(f"failed to restore powerprofilesctl profile '{ppd_ant}'")

                acpi_ant = dados.get("perfil_acpi_anterior")
                arq_acpi_str = dados.get("caminho_perfil_acpi")
                if isinstance(acpi_ant, str) and acpi_ant and isinstance(arq_acpi_str, str) and arq_acpi_str:
                    arq_acpi = Path(arq_acpi_str)
                    if not arq_acpi.is_file():
                        erros_rest.append(f"missing ACPI profile path {arq_acpi}")
                    else:
                        ja_acpi = False
                        try:
                            ja_acpi = arq_acpi.read_text(encoding="ascii", errors="replace").strip().lower() == acpi_ant.lower()
                        except OSError:
                            ja_acpi = False
                        if ja_acpi:
                            detalhes_rest.append(f"platform_profile='{acpi_ant}'")
                            dados_pendentes.pop("perfil_acpi_anterior", None)
                            dados_pendentes.pop("caminho_perfil_acpi", None)
                        else:
                            try:
                                arq_acpi.write_text(f"{acpi_ant}\n", encoding="ascii")
                                detalhes_rest.append(f"platform_profile='{acpi_ant}'")
                                dados_pendentes.pop("perfil_acpi_anterior", None)
                                dados_pendentes.pop("caminho_perfil_acpi", None)
                            except OSError as erro:
                                erros_rest.append(f"failed to restore {arq_acpi}: {erro}")

                uw_ant = dados.get("microwatts_anterior")
                arq_cap_str = dados.get("caminho_power1_cap")
                if isinstance(uw_ant, int) and uw_ant > 0 and isinstance(arq_cap_str, str) and arq_cap_str:
                    arq_cap = Path(arq_cap_str)
                    if not arq_cap.is_file():
                        erros_rest.append(f"missing power1_cap path {arq_cap}")
                    else:
                        ja_cap = False
                        try:
                            ja_cap = int(arq_cap.read_text(encoding="ascii").strip()) == uw_ant
                        except (OSError, ValueError):
                            ja_cap = False
                        if ja_cap:
                            detalhes_rest.append(f"power1_cap={uw_ant // 1_000_000} W")
                            dados_pendentes.pop("microwatts_anterior", None)
                            dados_pendentes.pop("caminho_power1_cap", None)
                        else:
                            try:
                                arq_cap.write_text(f"{uw_ant}\n", encoding="ascii")
                                detalhes_rest.append(f"power1_cap={uw_ant // 1_000_000} W")
                                dados_pendentes.pop("microwatts_anterior", None)
                                dados_pendentes.pop("caminho_power1_cap", None)
                            except OSError as erro:
                                erros_rest.append(f"failed to restore {arq_cap}: {erro}")

            if not erros_rest and not detalhes_rest:
                erros_rest.append("power guard contains no restorable state fields")

            if erros_rest:
                if detalhes_rest:
                    with contextlib.suppress(OSError):
                        _gravar_guarda_atomica(guarda_sis, dados_pendentes)
                parcial_txt = f" (restored so far: {', '.join(detalhes_rest)})" if detalhes_rest else ""
                with contextlib.suppress(OSError, ValueError):
                    print(
                        f"napkin: warning: incomplete restoration of previous system power profile from {guarda_sis}"
                        f"{parcial_txt}: {'; '.join(erros_rest)}. Guard retained for retry.",
                        file=sys.stderr,
                        flush=True,
                    )
            else:
                guarda_sis.unlink(missing_ok=True)
                restaurou_sistema = True
                resumo = ", ".join(detalhes_rest)
                with contextlib.suppress(OSError, ValueError):
                    print(f"Restored previous system power profile ({resumo}).", flush=True)

    guarda_leg = caminho_guarda_eco(pasta_dados)
    if guarda_leg.is_file():
        detalhe = ""
        try:
            salvo = json.loads(guarda_leg.read_text(encoding="utf-8"))
            if isinstance(salvo, dict):
                if isinstance(salvo.get("limites_anteriores"), dict):
                    lim_txt = ", ".join(f"{k}={v} W" for k, v in salvo["limites_anteriores"].items())
                    detalhe = f" (previous G-Helper limits recorded: {lim_txt})"
                elif isinstance(salvo.get("microwatts_anterior"), int):
                    w_ant = salvo["microwatts_anterior"] / 1_000_000.0
                    detalhe = f" (previous Linux power1_cap recorded: {w_ant:.0f} W)"
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            detalhe = ""
        with contextlib.suppress(OSError, ValueError):
            print(
                f"napkin: notice: found legacy eco power guard {guarda_leg}{detalhe}. "
                "Without --apply-system-power, NAPKIN is read-only and never modifies your power settings; restore your "
                f"preferred power limits in G-Helper / OS settings and delete {guarda_leg}.",
                file=sys.stderr,
                flush=True,
            )
    return restaurou_sistema


def _obter_gerenciador_leases_eco(pasta_dados: Path) -> Any:
    """Devolve a instância compartilhada de `GerenciadorLeasesEnergia` associada à pasta `dados/` normalizada.

    @param pasta_dados Pasta `dados/` ou `dados/residente/`.
    @return Any Instância compartilhada de `GerenciadorLeasesEnergia`.
    @llmdoc Garante que pares `adquirir_lease_potencia_eco` / `liberar_lease_potencia_eco` operem sobre os mesmos
            leases refcounted em memória.
    """
    from .coordenador_multimodelo import GerenciadorLeasesEnergia

    base = (pasta_dados.parent if pasta_dados.name == "residente" else pasta_dados).resolve()
    with _TRAVA_GERENCIADORES_LEASES_ECO:
        existente = _GERENCIADORES_LEASES_ECO.get(base)
        if existente is None:
            existente = GerenciadorLeasesEnergia(base)
            _GERENCIADORES_LEASES_ECO[base] = existente
        return existente


def adquirir_lease_potencia_eco(
    pasta_dados: Path,
    modelo_id: str,
    identidade: dict[str, int],
    watts: int = LIMITE_MAXIMO_ECO_W,
    *,
    aplicar_no_host: bool = False,
) -> int | None:
    """Valida (ou aplica com `aplicar_no_host=True`) a potência eco e registra o vínculo no `GerenciadorLeasesEnergia`.

    @param pasta_dados Pasta `dados/residente` ou `dados/`.
    @param modelo_id Identificador do modelo co-residente.
    @param identidade Dicionário `{"PID": ..., "criacao_FILETIME": ...}` do processo residente.
    @param watts Teto máximo aceito em Watts (`40 W` padrão).
    @param aplicar_no_host Verdadeiro quando `--apply-system-power` foi solicitado.
    @return int | None Watts verificados/aplicados no hardware, ou `None` quando confirmado via perfil de energia do SO.
    """
    return _obter_gerenciador_leases_eco(pasta_dados).adquirir_lease(
        modelo_id, identidade, watts=watts, aplicar_no_host=aplicar_no_host
    )


def liberar_lease_potencia_eco(
    pasta_dados: Path,
    modelo_id: str | None = None,
    identidade: dict[str, int] | None = None,
) -> bool:
    """Remove o vínculo eco em memória do `GerenciadorLeasesEnergia` e restaura o SO se restarem 0 residentes eco.

    @param pasta_dados Pasta `dados/residente` ou `dados/`.
    @param modelo_id Identificador opcional do modelo a liberar.
    @param identidade Dicionário opcional `{"PID": ..., "criacao_FILETIME": ...}` do processo encerrado.
    @return bool Verdadeiro quando a transição `N -> 0` restaurou `energia-eco-sistema.json`.
    """
    return _obter_gerenciador_leases_eco(pasta_dados).liberar_lease(modelo_id, identidade)


def caminho_guarda_sistema_benchmark(pasta_dados: Path) -> Path:
    """Devolve o caminho de `energia-benchmark-sistema.json` usado pela suíte oficial de benchmark.

    @param pasta_dados Pasta `dados/` ou `dados/residente/`.
    @return Path Caminho do arquivo de guarda atômica do estado de energia anterior ao benchmark.
    """
    base = pasta_dados.parent if pasta_dados.name == "residente" else pasta_dados
    return base / NOME_ARQUIVO_GUARDA_BENCHMARK


def _ler_plano_desempenho_maximo_windows() -> tuple[bool, str]:
    """Lê de forma somente-leitura se o Windows 11 já está em modo de desempenho máximo (`Best performance` / `High`).

    @return tuple[bool, str] `(em_desempenho_maximo, descricao_atual)`.
    @llmdoc Reconhece tanto os esquemas `Ultimate performance` / `High performance` quanto o esquema `Balanced` combinado
            com o overlay `Best performance` (`ded574b5-45a0-4f42-8737-46345c09c238`) na fonte de alimentação ativa.
    """
    powercfg_exe = shutil.which("powercfg") or shutil.which("powercfg.exe") or r"C:\Windows\System32\powercfg.exe"
    esquema_txt = ""
    try:
        res_p = subprocess.run(
            [powercfg_exe, "/getactivescheme"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
        )
        if res_p.returncode == 0:
            esquema_txt = res_p.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        esquema_txt = ""

    esquema_low = esquema_txt.lower()
    if GUID_ESQUEMA_DESEMPENHO_MAXIMO_WINDOWS in esquema_low or "ultimate performance" in esquema_low:
        return True, esquema_txt or "Ultimate performance"
    if GUID_ESQUEMA_ALTO_DESEMPENHO_WINDOWS in esquema_low or "high performance" in esquema_low:
        return True, esquema_txt or "High performance"
    if GUID_ESQUEMA_ECONOMIA_WINDOWS in esquema_low or "power saver" in esquema_low:
        return False, esquema_txt or "Power saver"

    em_bateria = _windows_em_bateria()
    nome_valor_overlay = "ActiveOverlayDcPowerScheme" if em_bateria else "ActiveOverlayAcPowerScheme"
    fonte_txt = "DC/battery" if em_bateria else "AC"
    reg_exe = shutil.which("reg") or shutil.which("reg.exe") or r"C:\Windows\System32\reg.exe"
    overlay_txt = ""
    try:
        res_r = subprocess.run(
            [
                reg_exe,
                "query",
                r"HKLM\SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes",
                "/v",
                nome_valor_overlay,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
        )
        if res_r.returncode == 0:
            overlay_txt = res_r.stdout.strip().lower()
    except (OSError, subprocess.TimeoutExpired):
        overlay_txt = ""

    if not overlay_txt and os.name == "nt":
        ov_dll = _powrprof_ler_overlay_windows()
        if ov_dll:
            overlay_txt = ov_dll.lower()

    if GUID_OVERLAY_MELHOR_DESEMPENHO_WIN11 in overlay_txt:
        return True, f"Windows 11 Power Mode ({fonte_txt}): Best performance"
    if GUID_OVERLAY_MELHOR_EFICIENCIA_WIN11 in overlay_txt:
        return False, f"Windows 11 Power Mode ({fonte_txt}): Best power efficiency"
    return False, (esquema_txt or "Balanced")


def _inspecionar_limite_ghelper_benchmark_windows() -> int | None:
    """Inspeciona em modo somente-leitura se `GHelper\\config.json` impõe um teto customizado de potência no Windows.

    @return int | None Teto ativo em Watts configurado no perfil atual do G-Helper (quando `auto_apply_power == 1`),
            ou `None` quando não há override ativo do G-Helper.
    @llmdoc Nunca modifica `GHelper\\config.json`. Caso o perfil ativo tenha um limite menor que o maior limite presente
            no próprio `config.json` (ex.: `85 W` diário vs `93 W` máximo), emite aviso informativo no `stderr`.
    """
    appdata = os.environ.get("APPDATA", "")
    if not appdata:
        return None
    caminho_cfg = Path(appdata) / "GHelper" / "config.json"
    if not caminho_cfg.is_file():
        return None
    try:
        dados_cfg = json.loads(caminho_cfg.read_text(encoding="utf-8"))
        if not isinstance(dados_cfg, dict):
            return None
        modo = dados_cfg.get("performance_mode")
        if not isinstance(modo, int) or isinstance(modo, bool) or dados_cfg.get(f"auto_apply_power_{modo}") != 1:
            return None
        atuais = [
            int(dados_cfg[ch])
            for ch in (f"limit_total_{modo}", f"limit_slow_{modo}", f"limit_fast_{modo}")
            if isinstance(dados_cfg.get(ch), int) and not isinstance(dados_cfg.get(ch), bool) and int(dados_cfg[ch]) > 0
        ]
        if not atuais:
            return None
        teto_ativo = min(atuais)
        todos_limites = [
            int(v)
            for k, v in dados_cfg.items()
            if k.startswith(("limit_total_", "limit_slow_", "limit_fast_"))
            and isinstance(v, int)
            and not isinstance(v, bool)
            and 1 <= int(v) <= 500
        ]
        maior_conhecido = max(todos_limites) if todos_limites else teto_ativo
        if teto_ativo < maior_conhecido:
            with contextlib.suppress(OSError, ValueError):
                print(
                    f"napkin: notice: Windows Power Mode is set to maximum performance, while G-Helper profile {modo} "
                    f"has custom power limits active ({teto_ativo} W < {maior_conhecido} W in {caminho_cfg}). "
                    "NAPKIN never modifies G-Helper files.",
                    file=sys.stderr,
                    flush=True,
                )
        return teto_ativo
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def _localizar_atributos_ppt_firmware_linux(
    raiz_firmware: Path = Path("/sys/class/firmware-attributes"),
) -> list[dict[str, Any]]:
    """Descobre atributos `ppt_*` (`SPL`/`sPPT`/`fPPT`) expostos pelo driver de firmware no sysfs Linux, com `max_value`.

    @param raiz_firmware Diretório `/sys/class/firmware-attributes` a inspecionar.
    @return list[dict[str, Any]] Lista ordenada de dicionários `{"nome", "caminho_atual", "atual_w", "max_w"}`.
    @llmdoc Compatível com `asus-armoury` e demais drivers `firmware-attributes` que expõem `current_value` e `max_value`
            inteiros em Watts (`1..500 W`).
    """
    achados: list[dict[str, Any]] = []
    if not raiz_firmware.is_dir():
        return achados
    nomes_aceitos = ("ppt_pl1_spl", "ppt_pl2_sppt", "ppt_fppt")
    for pasta_drv in sorted(raiz_firmware.glob("*/attributes")):
        for nome_attr in nomes_aceitos:
            pasta_attr = pasta_drv / nome_attr
            arq_atual = pasta_attr / "current_value"
            arq_max = pasta_attr / "max_value"
            if not (arq_atual.is_file() and arq_max.is_file()):
                continue
            try:
                atual_w = int(arq_atual.read_text(encoding="ascii").strip())
                max_w = int(arq_max.read_text(encoding="ascii").strip())
            except (OSError, ValueError):
                continue
            if 1 <= atual_w <= 500 and 1 <= max_w <= 500:
                achados.append(
                    {
                        "nome": nome_attr,
                        "caminho_atual": arq_atual,
                        "atual_w": atual_w,
                        "max_w": max_w,
                    }
                )
    return achados


def _ler_teto_maximo_power1_cap_uw_linux(cap: Path) -> int:
    """Lê o teto máximo em microwatts suportado por `cap` (`power1_cap_max`, com fallback em `power1_cap_default`).

    @param cap Caminho de `hwmon/hwmon*/power1_cap`.
    @return int Teto máximo em microwatts (`> 0`), ou `0` quando o driver não expõe teto válido.
    """
    for sufixo in ("power1_cap_max", "power1_cap_default"):
        arq = cap.with_name(sufixo)
        if arq.is_file():
            try:
                val = int(arq.read_text(encoding="ascii").strip())
                if 1_000_000 <= val <= 500_000_000:
                    return val
            except (OSError, ValueError):
                continue
    return 0


def aplicar_modo_desempenho_maximo_sistema(
    pasta_dados: Path,
    *,
    teto_opcional_w: int | None = None,
    raiz_drm: Path = Path("/sys/class/drm"),
    raiz_kfd: Path = Path("/sys/class/kfd/kfd/topology/nodes"),
    raiz_firmware: Path = Path("/sys/class/firmware-attributes"),
    caminho_perfil_acpi: Path = Path("/sys/firmware/acpi/platform_profile"),
) -> dict[str, Any]:
    """Detecta e aplica o modo de desempenho/carga máxima da máquina no início do benchmark, salvando guarda atômica.

    @param pasta_dados Pasta `dados/` ou `dados/residente/` onde `energia-benchmark-sistema.json` será gravado.
    @param teto_opcional_w Teto opcional em Watts solicitado pelo usuário (`None` = usa 100% da carga máxima do hardware).
    @param raiz_drm Raiz `/sys/class/drm` no Linux.
    @param raiz_kfd Raiz `/sys/class/kfd/kfd/topology/nodes` no Linux.
    @param raiz_firmware Raiz `/sys/class/firmware-attributes` no Linux.
    @param caminho_perfil_acpi Caminho `/sys/firmware/acpi/platform_profile` no Linux.
    @return dict[str, Any] Metadados `{"watts": int | None, "descricao": str, "alterou_sistema": bool}`.
    @throws SystemExit Se existir guarda eco ativa, guarda de benchmark corrompida/de outra plataforma, ou se o SO
            impedir a ativação do modo de desempenho máximo.
    @llmdoc Simétrico a `aplicar_modo_economia_sistema`: nunca toca em arquivos do G-Helper; no Windows 11 usa
            `powrprof.dll` (`Best performance` overlay ou `Ultimate`/`High performance`); no Linux ativa
            `powerprofilesctl performance` + `platform_profile=performance` antes de elevar `ppt_*` (`max_value`) e
            `amdgpu power1_cap` (`power1_cap_max`, limitado pelo teto de `ppt_*` do chassi quando ambos existem).
    """
    if teto_opcional_w is not None and int(teto_opcional_w) < 1:
        raise SystemExit(f"Benchmark optional power ceiling must be >= 1 W, got {teto_opcional_w} W")

    guarda_eco = caminho_guarda_sistema_eco(pasta_dados)
    if guarda_eco.exists():
        raise SystemExit(
            f"Refused to apply maximum benchmark power while eco power guard {guarda_eco} is active. "
            "Unload any --eco-mode residents first ('napkin resident --stop')."
        )

    guarda = caminho_guarda_sistema_benchmark(pasta_dados)
    plat_esperada = "windows" if eh_windows() else "linux"
    guarda_existente: dict[str, Any] | None = None
    if guarda.exists():
        try:
            lido = json.loads(guarda.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as erro:
            raise SystemExit(
                f"Benchmark power manager refused to overwrite unreadable power guard {guarda}: {erro}. "
                f"Restore your system power settings and fix or remove {guarda} before retrying."
            ) from None
        if not isinstance(lido, dict) or lido.get("plataforma") != plat_esperada:
            raise SystemExit(
                f"Benchmark power manager found invalid or cross-platform power guard {guarda} "
                f"(expected platform '{plat_esperada}'). Restore your system power settings and remove {guarda}."
            )
        guarda_existente = lido

    if eh_windows():
        if teto_opcional_w is not None:
            raise SystemExit(
                "--max-watts / --watts is not supported on Windows because Windows Power Mode ('powrprof.dll') does "
                "not enforce a numeric APU watt cap; omit --max-watts to run with Windows 'Best performance'."
            )
        ja_em_max, desc_atual = _ler_plano_desempenho_maximo_windows()
        watts_ghelper = _inspecionar_limite_ghelper_benchmark_windows()
        if ja_em_max and guarda_existente is None:
            print(f"Benchmark maximum system power already active: {desc_atual}", flush=True)
            return {
                "watts": watts_ghelper,
                "descricao": desc_atual,
                "alterou_sistema": False,
            }

        em_bateria_atual = bool(_windows_em_bateria())
        fonte_chave = "dc" if em_bateria_atual else "ac"
        esquema_ativo_agora = _powrprof_ler_esquema_windows()
        esquema_ant = (
            str(guarda_existente["esquema_anterior_guid"])
            if guarda_existente and guarda_existente.get("esquema_anterior_guid")
            else esquema_ativo_agora
        )
        overlay_lido_agora = _powrprof_ler_overlay_windows()
        overlays_salvos: dict[str, str] = {}
        if guarda_existente is not None:
            if isinstance(guarda_existente.get("overlays_anteriores"), dict):
                overlays_salvos = {
                    str(k): str(v)
                    for k, v in guarda_existente["overlays_anteriores"].items()
                    if k in ("ac", "dc") and isinstance(v, str) and v
                }
            elif isinstance(guarda_existente.get("overlay_anterior_guid"), str) and guarda_existente["overlay_anterior_guid"]:
                f_ant = "dc" if bool(guarda_existente.get("em_bateria_anterior", em_bateria_atual)) else "ac"
                overlays_salvos[f_ant] = str(guarda_existente["overlay_anterior_guid"])
        overlay_ant: str | None = overlays_salvos.get(fonte_chave, overlay_lido_agora)
        if not esquema_ant:
            raise SystemExit(
                "Benchmark power manager could not read the active Windows power scheme GUID (powrprof.dll / powercfg)."
            )

        criou_guarda = guarda_existente is None
        adicionou_fonte_guarda = False
        if criou_guarda:
            if overlay_ant is not None:
                overlays_salvos[fonte_chave] = overlay_ant
            _gravar_guarda_atomica(
                guarda,
                {
                    "plataforma": "windows",
                    "esquema_anterior_guid": esquema_ant,
                    "overlay_anterior_guid": overlay_ant,
                    "em_bateria_anterior": em_bateria_atual,
                    "overlays_anteriores": overlays_salvos,
                    "descricao_anterior": desc_atual,
                },
            )
        elif (
            not ja_em_max
            and (
                (overlay_ant is not None and fonte_chave not in overlays_salvos)
                or not guarda_existente.get("esquema_anterior_guid")
            )
        ):
            if overlay_ant is not None and fonte_chave not in overlays_salvos:
                overlays_salvos[fonte_chave] = overlay_ant
            dados_atualizados = dict(guarda_existente)
            dados_atualizados["esquema_anterior_guid"] = esquema_ant
            dados_atualizados["overlays_anteriores"] = dict(overlays_salvos)
            if overlay_ant is not None and not dados_atualizados.get("overlay_anterior_guid"):
                dados_atualizados["overlay_anterior_guid"] = overlay_ant
                dados_atualizados["em_bateria_anterior"] = em_bateria_atual
            _gravar_guarda_atomica(guarda, dados_atualizados)
            adicionou_fonte_guarda = True

        aplicou_win = False
        desc_pos = desc_atual
        try:
            if overlay_ant is not None:
                esquema_base_ok = (
                    (esquema_ativo_agora is not None and esquema_ativo_agora.lower() == GUID_ESQUEMA_EQUILIBRADO_WINDOWS)
                    or _powrprof_definir_esquema_windows(GUID_ESQUEMA_EQUILIBRADO_WINDOWS)
                )
                if esquema_base_ok and _powrprof_definir_overlay_windows(GUID_OVERLAY_MELHOR_DESEMPENHO_WIN11):
                    ok_pos, desc_pos = _ler_plano_desempenho_maximo_windows()
                    if ok_pos:
                        aplicou_win = True
            if not aplicou_win:
                for guid_cand in (GUID_ESQUEMA_DESEMPENHO_MAXIMO_WINDOWS, GUID_ESQUEMA_ALTO_DESEMPENHO_WINDOWS):
                    if _powrprof_definir_esquema_windows(guid_cand):
                        ok_pos, desc_pos = _ler_plano_desempenho_maximo_windows()
                        if ok_pos:
                            aplicou_win = True
                            break
        except BaseException:
            if criou_guarda:
                restaurar_potencia_benchmark(pasta_dados)
            elif adicionou_fonte_guarda and guarda_existente is not None:
                with contextlib.suppress(OSError):
                    _gravar_guarda_atomica(guarda, guarda_existente)
            raise

        if not aplicou_win:
            if criou_guarda:
                restaurar_potencia_benchmark(pasta_dados)
            elif adicionou_fonte_guarda and guarda_existente is not None:
                with contextlib.suppress(OSError):
                    _gravar_guarda_atomica(guarda, guarda_existente)
            raise SystemExit(
                f"Benchmark power manager failed to switch Windows 11 from '{desc_atual}' to maximum performance mode "
                "('Best performance' / 'High performance')."
            )

        print(
            f"Benchmark maximum system power applied: {desc_pos} "
            f"(previous mode saved to {guarda.name} and will be restored on exit)",
            flush=True,
        )
        return {
            "watts": watts_ghelper,
            "descricao": desc_pos,
            "alterou_sistema": True,
        }

    # Linux: descobre perfil atual (`powerprofilesctl` / `platform_profile`), atributos `ppt_*` do chassi e `power1_cap_max`.
    perfil_ppd_atual = _ler_perfil_powerprofilesctl_linux()
    perfil_acpi_atual: str | None = None
    if caminho_perfil_acpi.is_file():
        try:
            perfil_acpi_atual = caminho_perfil_acpi.read_text(encoding="ascii", errors="replace").strip().lower()
        except OSError:
            perfil_acpi_atual = None

    atributos_ppt = _localizar_atributos_ppt_firmware_linux(raiz_firmware=raiz_firmware)
    teto_ppt_chassi_w: int | None = min(a["max_w"] for a in atributos_ppt) if atributos_ppt else None
    if teto_opcional_w is not None and teto_ppt_chassi_w is not None:
        alvo_ppt_w: int | None = min(int(teto_opcional_w), teto_ppt_chassi_w)
    elif teto_ppt_chassi_w is not None:
        alvo_ppt_w = teto_ppt_chassi_w
    else:
        alvo_ppt_w = None

    cap = _localizar_power1_cap_linux(raiz_drm=raiz_drm, raiz_kfd=raiz_kfd)
    if teto_opcional_w is not None and not atributos_ppt and cap is None:
        raise SystemExit(
            f"--max-watts {int(teto_opcional_w)} requested on Linux, but neither firmware PPT attributes nor amdgpu "
            "power1_cap is exposed by the kernel to enforce a numeric watt cap."
        )
    atual_uw = 0
    max_cap_uw = 0
    alvo_cap_uw = 0
    if cap is not None:
        try:
            atual_uw = int(cap.read_text(encoding="ascii").strip())
        except (OSError, ValueError):
            atual_uw = 0
        max_cap_uw = _ler_teto_maximo_power1_cap_uw_linux(cap)
        base_alvo_w: int | None = None
        if max_cap_uw > 0:
            base_alvo_w = max(1, round(max_cap_uw / 1_000_000.0))
        if teto_ppt_chassi_w is not None:
            base_alvo_w = min(base_alvo_w, teto_ppt_chassi_w) if base_alvo_w is not None else teto_ppt_chassi_w
        if teto_opcional_w is not None:
            base_alvo_w = min(base_alvo_w, int(teto_opcional_w)) if base_alvo_w is not None else int(teto_opcional_w)
        if base_alvo_w is not None:
            alvo_cap_uw = _calcular_alvo_uw_power1_cap(cap, base_alvo_w)
            if max_cap_uw > 0:
                alvo_cap_uw = min(alvo_cap_uw, max_cap_uw)

    escolhas_acpi: list[str] = []
    if caminho_perfil_acpi.is_file():
        arq_esc = caminho_perfil_acpi.with_name("platform_profile_choices")
        if arq_esc.is_file():
            try:
                escolhas_acpi = arq_esc.read_text(encoding="ascii", errors="replace").strip().lower().split()
            except OSError:
                escolhas_acpi = []
    acpi_suporta_perf = (not escolhas_acpi) or ("performance" in escolhas_acpi)

    ppd_ja_max = (perfil_ppd_atual is None) or (perfil_ppd_atual == "performance")
    acpi_ja_max = (perfil_acpi_atual is None) or (not acpi_suporta_perf) or (perfil_acpi_atual == "performance")
    ppt_ja_max = (not atributos_ppt) or all(
        a["atual_w"] == (min(a["max_w"], int(teto_opcional_w)) if teto_opcional_w is not None else a["max_w"])
        for a in atributos_ppt
    )
    cap_ja_max = (cap is None) or (alvo_cap_uw <= 0) or (atual_uw == alvo_cap_uw)
    tem_algum_canal = (
        (perfil_ppd_atual is not None)
        or (perfil_acpi_atual is not None)
        or bool(atributos_ppt)
        or (cap is not None and (atual_uw > 0 or alvo_cap_uw > 0))
    )

    if guarda_existente is None and tem_algum_canal and ppd_ja_max and acpi_ja_max and ppt_ja_max and cap_ja_max:
        watts_atuais: int | None = None
        if atributos_ppt:
            watts_atuais = min(int(a["atual_w"]) for a in atributos_ppt)
        if atual_uw > 0:
            w_c = max(1, round(atual_uw / 1_000_000.0))
            watts_atuais = min(watts_atuais, w_c) if watts_atuais is not None else w_c
        partes_ja: list[str] = []
        if perfil_ppd_atual == "performance":
            partes_ja.append("powerprofilesctl='performance'")
        elif perfil_acpi_atual == "performance":
            partes_ja.append("platform_profile='performance'")
        if watts_atuais is not None:
            partes_ja.append(f"{watts_atuais} W")
        desc_ja = ", ".join(partes_ja) or "maximum performance"
        print(f"Benchmark maximum system power already active: {desc_ja}", flush=True)
        return {"watts": watts_atuais, "descricao": desc_ja, "alterou_sistema": False}

    # Salva TODOS os atributos `ppt_*` e `power1_cap` presentes antes de qualquer mutação, pois restaurar
    # `platform_profile` na saída pode redefinir no EC mesmo atributos que já coincidiam com `alvo` no início (A8).
    dados_guarda_lnx: dict[str, Any] = (
        dict(guarda_existente) if guarda_existente is not None else {"plataforma": "linux"}
    )
    criou_guarda_lnx = False
    completou_guarda_lnx = False
    campos_novos_lnx: set[str] = set()
    if "perfil_ppd_anterior" not in dados_guarda_lnx and perfil_ppd_atual and perfil_ppd_atual != "performance":
        dados_guarda_lnx["perfil_ppd_anterior"] = perfil_ppd_atual
        campos_novos_lnx.add("ppd")
    if (
        "perfil_acpi_anterior" not in dados_guarda_lnx
        and perfil_acpi_atual
        and acpi_suporta_perf
        and perfil_acpi_atual != "performance"
    ):
        dados_guarda_lnx["perfil_acpi_anterior"] = perfil_acpi_atual
        dados_guarda_lnx["caminho_perfil_acpi"] = str(caminho_perfil_acpi)
        campos_novos_lnx.add("acpi")
    if "atributos_ppt_anteriores" not in dados_guarda_lnx and atributos_ppt:
        dados_guarda_lnx["atributos_ppt_anteriores"] = [
            {"caminho": str(a["caminho_atual"]), "watts_anterior": int(a["atual_w"])}
            for a in atributos_ppt
        ]
        campos_novos_lnx.add("ppt")
    if "microwatts_anterior" not in dados_guarda_lnx and cap is not None and atual_uw > 0:
        dados_guarda_lnx["microwatts_anterior"] = atual_uw
        dados_guarda_lnx["caminho_power1_cap"] = str(cap)
        campos_novos_lnx.add("cap")

    if guarda_existente is None:
        if len(dados_guarda_lnx) > 1:
            _gravar_guarda_atomica(guarda, dados_guarda_lnx)
            criou_guarda_lnx = True
    elif campos_novos_lnx:
        _gravar_guarda_atomica(guarda, dados_guarda_lnx)
        completou_guarda_lnx = True

    acoes_aplicadas: list[str] = []
    watts_efetivos: int | None = None
    try:
        # 1) Ativa `performance` via `powerprofilesctl` / `platform_profile` ANTES de gravar PPT e `power1_cap`.
        if (
            perfil_ppd_atual is not None
            and perfil_ppd_atual != "performance"
            and _definir_perfil_powerprofilesctl_linux("performance")
        ):
            acoes_aplicadas.append("powerprofilesctl='performance'")
            if caminho_perfil_acpi.is_file():
                with contextlib.suppress(OSError):
                    perfil_acpi_atual = caminho_perfil_acpi.read_text(encoding="ascii", errors="replace").strip().lower()

        if (
            perfil_acpi_atual is not None
            and acpi_suporta_perf
            and perfil_acpi_atual != "performance"
            and caminho_perfil_acpi.is_file()
        ):
            with contextlib.suppress(OSError):
                caminho_perfil_acpi.write_text("performance\n", encoding="ascii")
                perfil_acpi_atual = caminho_perfil_acpi.read_text(encoding="ascii", errors="replace").strip().lower()
                if perfil_acpi_atual == "performance":
                    acoes_aplicadas.append("platform_profile='performance'")

        # 2) Eleva TODOS os atributos `ppt_*` do firmware (`SPL`/`sPPT`/`fPPT`) ao `max_value` do chassi, falhando
        # explicitamente caso algum atributo recuse a escrita ou fique abaixo do alvo (A7).
        ppts_confirmados: list[int] = []
        falhas_ppt: list[str] = []
        mudou_algum_ppt = False
        for attr in atributos_ppt:
            alvo_attr_w = min(attr["max_w"], int(teto_opcional_w)) if teto_opcional_w is not None else attr["max_w"]
            arq_p: Path = attr["caminho_atual"]
            erro_escrita_ppt: str | None = None
            try:
                atual_p = int(arq_p.read_text(encoding="ascii").strip())
            except (OSError, ValueError):
                atual_p = attr["atual_w"]
            if atual_p != alvo_attr_w:
                try:
                    arq_p.write_text(f"{alvo_attr_w}\n", encoding="ascii")
                    atual_p = int(arq_p.read_text(encoding="ascii").strip())
                    mudou_algum_ppt = True
                except (OSError, ValueError) as erro_p:
                    erro_escrita_ppt = str(erro_p)
            if atual_p != alvo_attr_w:
                detalhe_p = f" ({erro_escrita_ppt})" if erro_escrita_ppt else ""
                falhas_ppt.append(f"{attr['nome']} remained at {atual_p} W != target {alvo_attr_w} W on {arq_p}{detalhe_p}")
            else:
                ppts_confirmados.append(atual_p)
        if falhas_ppt:
            raise SystemExit(
                f"Benchmark power manager could not set Linux firmware PPT limits ({'; '.join(falhas_ppt)}). "
                "Run with sudo to grant write access to /sys/class/firmware-attributes."
            )
        if ppts_confirmados:
            watts_efetivos = min(ppts_confirmados)
            if mudou_algum_ppt or attr["atual_w"] != watts_efetivos:
                acoes_aplicadas.append(f"firmware_ppt={watts_efetivos} W")

        # 3) Re-lê e eleva `amdgpu power1_cap` ao máximo da APU (respeitando o teto do chassi `teto_ppt_chassi_w`).
        erro_cap_txt: str | None = None
        if cap is not None:
            try:
                atual_uw = int(cap.read_text(encoding="ascii").strip())
            except (OSError, ValueError):
                atual_uw = 0
            if alvo_cap_uw > 0 and atual_uw != alvo_cap_uw:
                try:
                    cap.write_text(f"{alvo_cap_uw}\n", encoding="ascii")
                    atual_uw = int(cap.read_text(encoding="ascii").strip())
                    if atual_uw == alvo_cap_uw:
                        acoes_aplicadas.append(f"power1_cap={atual_uw // 1_000_000} W")
                except (OSError, ValueError) as erro_c:
                    erro_cap_txt = str(erro_c)
            if alvo_cap_uw > 0 and atual_uw != alvo_cap_uw:
                suf_c = f" ({erro_cap_txt})" if erro_cap_txt else ""
                raise SystemExit(
                    f"Benchmark power manager could not set APU power1_cap to {alvo_cap_uw / 1_000_000.0:.1f} W "
                    f"(remained at {atual_uw / 1_000_000.0:.1f} W on {cap}{suf_c}). Run with sudo."
                )
            if atual_uw > 0:
                w_cap = max(1, round(atual_uw / 1_000_000.0))
                watts_efetivos = min(watts_efetivos, w_cap) if watts_efetivos is not None else w_cap

        perfil_ppd_pos = _ler_perfil_powerprofilesctl_linux()
        em_perf_pos = (
            perfil_ppd_pos == "performance"
            or perfil_acpi_atual == "performance"
            or (cap is not None and alvo_cap_uw > 0 and atual_uw == alvo_cap_uw)
            or (bool(atributos_ppt) and len(ppts_confirmados) == len(atributos_ppt))
        )
        if not em_perf_pos:
            raise SystemExit(
                "Benchmark power manager could not switch Linux to maximum performance mode "
                "(neither 'powerprofilesctl', writable '/sys/firmware/acpi/platform_profile', nor writable 'power1_cap' is available). "
                "Run with sudo or install power-profiles-daemon ('powerprofilesctl')."
            )
    except BaseException:
        if criou_guarda_lnx:
            restaurar_potencia_benchmark(pasta_dados)
        elif completou_guarda_lnx and guarda_existente is not None:
            if "ppd" in campos_novos_lnx and isinstance(dados_guarda_lnx.get("perfil_ppd_anterior"), str):
                _definir_perfil_powerprofilesctl_linux(str(dados_guarda_lnx["perfil_ppd_anterior"]))
            if (
                "acpi" in campos_novos_lnx
                and caminho_perfil_acpi.is_file()
                and isinstance(dados_guarda_lnx.get("perfil_acpi_anterior"), str)
            ):
                with contextlib.suppress(OSError):
                    caminho_perfil_acpi.write_text(f"{dados_guarda_lnx['perfil_acpi_anterior']}\n", encoding="ascii")
            if "ppt" in campos_novos_lnx and isinstance(dados_guarda_lnx.get("atributos_ppt_anteriores"), list):
                for item_p in dados_guarda_lnx["atributos_ppt_anteriores"]:
                    if isinstance(item_p, dict) and isinstance(item_p.get("caminho"), str) and isinstance(item_p.get("watts_anterior"), int):
                        with contextlib.suppress(OSError):
                            Path(item_p["caminho"]).write_text(f"{item_p['watts_anterior']}\n", encoding="ascii")
            if "cap" in campos_novos_lnx and cap is not None and isinstance(dados_guarda_lnx.get("microwatts_anterior"), int):
                with contextlib.suppress(OSError):
                    cap.write_text(f"{dados_guarda_lnx['microwatts_anterior']}\n", encoding="ascii")
            with contextlib.suppress(OSError):
                _gravar_guarda_atomica(guarda, guarda_existente)
        raise

    if not acoes_aplicadas and criou_guarda_lnx:
        guarda.unlink(missing_ok=True)
        criou_guarda_lnx = False

    resumo_acoes = ", ".join(acoes_aplicadas) if acoes_aplicadas else "verified active maximum performance profile"
    if guarda.exists():
        print(
            f"Benchmark maximum system power applied: {resumo_acoes} "
            f"(previous mode saved to {guarda.name} and will be restored on exit)",
            flush=True,
        )
    else:
        print(f"Benchmark maximum system power verified: {resumo_acoes}", flush=True)
    return {
        "watts": watts_efetivos,
        "descricao": resumo_acoes,
        "alterou_sistema": bool(acoes_aplicadas),
    }


def restaurar_potencia_benchmark(pasta_dados: Path | None = None) -> bool:
    """Restaura o estado de energia anterior do SO salvo por `aplicar_modo_desempenho_maximo_sistema`.

    @param pasta_dados Pasta `dados/` ou `dados/residente/`.
    @return bool Verdadeiro quando `energia-benchmark-sistema.json` existia e foi restaurado por completo.
    @llmdoc Simétrico a `restaurar_potencia_eco`: restaura `powerprofilesctl` / `platform_profile` antes de restaurar
            `atributos_ppt_anteriores` e `power1_cap` (evitando que a troca de perfil do EC sobrescreva os Watts), e
            retém na guarda atômica apenas os campos ainda pendentes em caso de falha parcial.
    """
    if pasta_dados is None:
        return False
    guarda = caminho_guarda_sistema_benchmark(pasta_dados)
    if not guarda.exists():
        return False

    try:
        dados = json.loads(guarda.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as erro:
        with contextlib.suppress(OSError, ValueError):
            print(
                f"napkin: warning: could not read {guarda} while restoring benchmark system power mode: {erro}",
                file=sys.stderr,
                flush=True,
            )
        return False

    plat_esperada = "windows" if eh_windows() else "linux"
    if not isinstance(dados, dict) or dados.get("plataforma") != plat_esperada:
        with contextlib.suppress(OSError, ValueError):
            print(
                f"napkin: warning: retained benchmark power guard {guarda} because its platform "
                f"({dados.get('plataforma') if isinstance(dados, dict) else type(dados).__name__!r}) "
                f"does not match current platform '{plat_esperada}'.",
                file=sys.stderr,
                flush=True,
            )
        return False

    erros_rest: list[str] = []
    detalhes_rest: list[str] = []
    dados_pendentes: dict[str, Any] = dict(dados)

    if plat_esperada == "windows":
        fonte_atual = "dc" if _windows_em_bateria() else "ac"
        overlays_map: dict[str, str] = {}
        if isinstance(dados.get("overlays_anteriores"), dict):
            overlays_map = {
                str(k): str(v)
                for k, v in dados["overlays_anteriores"].items()
                if k in ("ac", "dc") and isinstance(v, str) and v
            }
        elif isinstance(dados.get("overlay_anterior_guid"), str) and dados["overlay_anterior_guid"]:
            f_salva = (
                ("dc" if bool(dados["em_bateria_anterior"]) else "ac")
                if "em_bateria_anterior" in dados
                else fonte_atual
            )
            overlays_map[f_salva] = str(dados["overlay_anterior_guid"])

        if fonte_atual in overlays_map:
            ov_ant = overlays_map[fonte_atual]
            esq_agora = _powrprof_ler_esquema_windows()
            ok_base = (
                (esq_agora is not None and esq_agora.lower() == GUID_ESQUEMA_EQUILIBRADO_WINDOWS)
                or _powrprof_definir_esquema_windows(GUID_ESQUEMA_EQUILIBRADO_WINDOWS)
            )
            if not ok_base:
                erros_rest.append("failed to activate Windows Balanced scheme before restoring power overlay")
            elif _powrprof_definir_overlay_windows(ov_ant):
                detalhes_rest.append(f"overlay({fonte_atual.upper()})={ov_ant}")
                overlays_map.pop(fonte_atual, None)
            else:
                erros_rest.append(f"failed to restore Windows {fonte_atual.upper()} power overlay {ov_ant}")

        for outra_fonte, ov_pend in overlays_map.items():
            if outra_fonte != fonte_atual:
                erros_rest.append(
                    f"cannot restore Windows {outra_fonte.upper()} power overlay ({ov_pend}) "
                    f"while running on {fonte_atual.upper()} power"
                )

        if overlays_map:
            dados_pendentes["overlays_anteriores"] = dict(overlays_map)
            prim_f, prim_ov = next(iter(overlays_map.items()))
            dados_pendentes["overlay_anterior_guid"] = prim_ov
            dados_pendentes["em_bateria_anterior"] = prim_f == "dc"
        else:
            dados_pendentes.pop("overlays_anteriores", None)
            dados_pendentes.pop("overlay_anterior_guid", None)
            dados_pendentes.pop("em_bateria_anterior", None)

        esq_ant = dados.get("esquema_anterior_guid")
        if isinstance(esq_ant, str) and esq_ant:
            if _powrprof_definir_esquema_windows(esq_ant):
                detalhes_rest.append(f"scheme={esq_ant}")
                if not overlays_map:
                    dados_pendentes.pop("esquema_anterior_guid", None)
            else:
                erros_rest.append(f"failed to restore Windows power scheme {esq_ant}")
    else:
        ppd_ant = dados.get("perfil_ppd_anterior")
        if isinstance(ppd_ant, str) and ppd_ant:
            if _definir_perfil_powerprofilesctl_linux(ppd_ant) or _ler_perfil_powerprofilesctl_linux() == ppd_ant.lower():
                detalhes_rest.append(f"powerprofilesctl='{ppd_ant}'")
                dados_pendentes.pop("perfil_ppd_anterior", None)
            else:
                erros_rest.append(f"failed to restore powerprofilesctl profile '{ppd_ant}'")

        acpi_ant = dados.get("perfil_acpi_anterior")
        arq_acpi_str = dados.get("caminho_perfil_acpi")
        if isinstance(acpi_ant, str) and acpi_ant and isinstance(arq_acpi_str, str) and arq_acpi_str:
            arq_acpi = Path(arq_acpi_str)
            if not arq_acpi.is_file():
                erros_rest.append(f"missing ACPI profile path {arq_acpi}")
            else:
                ja_acpi = False
                with contextlib.suppress(OSError):
                    ja_acpi = arq_acpi.read_text(encoding="ascii", errors="replace").strip().lower() == acpi_ant.lower()
                if ja_acpi:
                    detalhes_rest.append(f"platform_profile='{acpi_ant}'")
                    dados_pendentes.pop("perfil_acpi_anterior", None)
                    dados_pendentes.pop("caminho_perfil_acpi", None)
                else:
                    try:
                        arq_acpi.write_text(f"{acpi_ant}\n", encoding="ascii")
                        detalhes_rest.append(f"platform_profile='{acpi_ant}'")
                        dados_pendentes.pop("perfil_acpi_anterior", None)
                        dados_pendentes.pop("caminho_perfil_acpi", None)
                    except OSError as erro:
                        erros_rest.append(f"failed to restore {arq_acpi}: {erro}")

        lista_ppt = dados.get("atributos_ppt_anteriores")
        if isinstance(lista_ppt, list) and lista_ppt:
            pendentes_ppt: list[dict[str, Any]] = []
            for item_p in lista_ppt:
                if not (
                    isinstance(item_p, dict)
                    and isinstance(item_p.get("caminho"), str)
                    and item_p["caminho"]
                    and isinstance(item_p.get("watts_anterior"), int)
                    and item_p["watts_anterior"] > 0
                ):
                    continue
                arq_ppt = Path(item_p["caminho"])
                w_ant = int(item_p["watts_anterior"])
                if not arq_ppt.is_file():
                    erros_rest.append(f"missing firmware PPT path {arq_ppt}")
                    pendentes_ppt.append(item_p)
                    continue
                ja_ppt = False
                with contextlib.suppress(OSError, ValueError):
                    ja_ppt = int(arq_ppt.read_text(encoding="ascii").strip()) == w_ant
                if ja_ppt:
                    detalhes_rest.append(f"{arq_ppt.parent.name}={w_ant} W")
                else:
                    try:
                        arq_ppt.write_text(f"{w_ant}\n", encoding="ascii")
                        detalhes_rest.append(f"{arq_ppt.parent.name}={w_ant} W")
                    except OSError as erro:
                        erros_rest.append(f"failed to restore {arq_ppt}: {erro}")
                        pendentes_ppt.append(item_p)
            if pendentes_ppt:
                dados_pendentes["atributos_ppt_anteriores"] = pendentes_ppt
            else:
                dados_pendentes.pop("atributos_ppt_anteriores", None)

        uw_ant = dados.get("microwatts_anterior")
        arq_cap_str = dados.get("caminho_power1_cap")
        if isinstance(uw_ant, int) and uw_ant > 0 and isinstance(arq_cap_str, str) and arq_cap_str:
            arq_cap = Path(arq_cap_str)
            if not arq_cap.is_file():
                erros_rest.append(f"missing power1_cap path {arq_cap}")
            else:
                ja_cap = False
                with contextlib.suppress(OSError, ValueError):
                    ja_cap = int(arq_cap.read_text(encoding="ascii").strip()) == uw_ant
                if ja_cap:
                    detalhes_rest.append(f"power1_cap={uw_ant // 1_000_000} W")
                    dados_pendentes.pop("microwatts_anterior", None)
                    dados_pendentes.pop("caminho_power1_cap", None)
                else:
                    try:
                        arq_cap.write_text(f"{uw_ant}\n", encoding="ascii")
                        detalhes_rest.append(f"power1_cap={uw_ant // 1_000_000} W")
                        dados_pendentes.pop("microwatts_anterior", None)
                        dados_pendentes.pop("caminho_power1_cap", None)
                    except OSError as erro:
                        erros_rest.append(f"failed to restore {arq_cap}: {erro}")

    if not erros_rest and not detalhes_rest:
        erros_rest.append("benchmark power guard contains no restorable state fields")

    if erros_rest:
        if detalhes_rest:
            with contextlib.suppress(OSError):
                _gravar_guarda_atomica(guarda, dados_pendentes)
        parcial_txt = f" (restored so far: {', '.join(detalhes_rest)})" if detalhes_rest else ""
        with contextlib.suppress(OSError, ValueError):
            print(
                f"napkin: warning: incomplete restoration of previous system power profile from {guarda}"
                f"{parcial_txt}: {'; '.join(erros_rest)}. Guard retained for retry.",
                file=sys.stderr,
                flush=True,
            )
        return False

    guarda.unlink(missing_ok=True)
    resumo = ", ".join(detalhes_rest)
    with contextlib.suppress(OSError, ValueError):
        print(f"Restored previous system power profile ({resumo}).", flush=True)
    return True
