"""Controle de teto de potência da APU (`< 40 W`, padrão `36 W` SPL/sPPT/fPPT) para o `--eco-mode` dos motores
`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next` e `Mistral 5 Nano`.

Responsabilidades:
- aplicar o teto de `36 W` (`SPL = sPPT = fPPT = 36 W`) na APU Strix Halo antes da inferência em `--eco-mode`,
  mantendo o consumo total abaixo de `40 W` enquanto a NPU XDNA 2 opera a `100%` (`~1.460 MHz`, `~1 W`) e os `20 WGPs`
  RDNA 3.5 operam no ponto ótimo da curva V/F (`~1.500–1.650 MHz`) com banda `LPDDR5X` (`256 GB/s`) intacta;
- no Windows 11, quando o G-Helper estiver instalado com `auto_apply_power_<modo> = 1`, exigir os 3 limites explícitos
  `limit_total_<modo>`, `limit_slow_<modo>`, `limit_fast_<modo>` (`>= 15 W`, sem inventar valores padrão), persistir o
  estado anterior em `dados/energia-antes-do-eco.json` com reversão automática em falha ou `Ctrl+C`, reiniciar
  `GHelper.exe` na bandeja (`cwd=SystemRoot`) e confirmar as 3 linhas `PowerLimit ... = 36 : OK` novas em
  `%APPDATA%\\GHelper\\log.txt`; em máquinas sem G-Helper (ex.: Lenovo, HP, Framework, Beelink, Minisforum) ou em
  laptops ASUS onde `auto_apply_power_<modo> != 1`, degradar graciosamente com `Warning:` em `stderr` e devolver `None`;
- no Linux, localizar `power1_cap` em `/sys/class/drm/card*/device/hwmon/hwmon*/`, respeitar `power1_cap_min` e
  `power1_cap_max` (limitando `alvo_uw` a `max_uw` e mantendo sem escrita/EINVAL quando `atual_uw <= alvo_uw`) ou
  emitir aviso explícito em inglês caso o sysfs exija `root` ou não exponha `power1_cap` na APU;
- restaurar de forma determinística os limites anteriores do usuário em `napkin resident --stop`, encerramento de
  `--foreground`, `Ctrl+C` do `napkin serve --eco-mode` ou troca de modelo para fora do modo eco, preservando o
  arquivo de guarda caso a restauração não possa ser concluída.

@package napkin
@llmdoc Quando o G-Helper existe no Windows mas está mal-configurado, elevado sem permissão de parada ou sem confirmação
        no log, reverte `config.json` e `energia-antes-do-eco.json` e aborta com `SystemExit` explícito em inglês;
        quando o G-Helper não existe na máquina, emite `Warning:` e devolve `None` para manter o offload NPU eco ativo.
        Identificadores em português e mensagens para o usuário em inglês.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from .plataforma import eh_windows

LIMITE_POTENCIA_ECO_W = 36
"""Teto de potência (`SPL = sPPT = fPPT = 36 W`) que mantém o pacote Strix Halo estritamente abaixo de `40 W`."""

NOME_ARQUIVO_GUARDA_ECO = "energia-antes-do-eco.json"
"""Arquivo JSON em `dados/` que preserva os limites anteriores do usuário enquanto `--eco-mode` está ativo."""


def caminho_guarda_eco(pasta_dados: Path) -> Path:
    """Devolve o caminho do arquivo de guarda dos limites de potência anteriores ao `--eco-mode`.

    @param pasta_dados Pasta `dados/` (ou `dados/residente`, cujo pai `dados/` recebe a guarda compartilhada).
    @return Path Caminho absoluto de `energia-antes-do-eco.json`.
    """
    base = pasta_dados.parent if pasta_dados.name == "residente" else pasta_dados
    return base / NOME_ARQUIVO_GUARDA_ECO


def _gravar_atomico(caminho: Path, texto: str) -> None:
    """Grava `texto` em `caminho` por substituição atômica no mesmo diretório.

    @param caminho Destino final.
    @param texto Conteúdo UTF-8.
    @return None
    """
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_name(f"{caminho.name}.tmp-{os.getpid()}")
    try:
        temporario.write_text(texto, encoding="utf-8")
        os.replace(temporario, caminho)
    finally:
        temporario.unlink(missing_ok=True)


def _procurar_ghelper_windows(executavel_salvo: str | None = None) -> tuple[int | None, Path | None]:
    """Procura o processo `GHelper.exe` em execução e o binário em disco no Windows, sem abortar se ausente.

    @param executavel_salvo Caminho salvo na guarda anterior, usado se o processo estiver fechado ou elevado.
    @return tuple[int | None, Path | None] `(pid_em_execucao, caminho_executavel)`, ou `(None, None)` quando o
            `GHelper.exe` não está instalado nem em execução nesta máquina.
    @throws SystemExit Se `GHelper.exe` estiver em execução (`pid_em_execucao is not None`) sem `ExecutablePath`
            legível nem binário conhecido em disco (processo rodando elevado).
    @llmdoc Distingue máquina não-ASUS sem G-Helper (`(None, None)`) de G-Helper instalado e rodando elevado.
    """
    script = (
        "Get-CimInstance Win32_Process -Filter \"Name='GHelper.exe'\" "
        "| Select-Object -First 1 ProcessId, ExecutablePath | ConvertTo-Json -Compress"
    )
    pasta_sistema = os.environ.get("SystemRoot", r"C:\Windows")
    saida = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
        cwd=pasta_sistema if os.path.isdir(pasta_sistema) else None,
        capture_output=True,
        text=True,
        check=False,
    )
    pid_encontrado: int | None = None
    if saida.returncode == 0 and saida.stdout.strip():
        try:
            info = json.loads(saida.stdout.strip())
            if isinstance(info, list):
                info = info[0] if info else {}
            pid_val = info.get("ProcessId")
            if pid_val is not None:
                pid_encontrado = int(pid_val)
            exe_str = info.get("ExecutablePath")
            if exe_str and Path(exe_str).is_file():
                return pid_encontrado, Path(exe_str)
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
    candidatos: list[Path] = []
    if executavel_salvo:
        candidatos.append(Path(executavel_salvo))
    perfil = os.environ.get("USERPROFILE", "")
    if perfil:
        candidatos.extend([
            Path(perfil) / "OneDrive" / "Documentos" / "Downloads" / "GHelper.exe",
            Path(perfil) / "Downloads" / "GHelper.exe",
            Path(perfil) / "AppData" / "Local" / "Programs" / "GHelper" / "GHelper.exe",
        ])
    candidatos.append(Path(r"C:\Program Files\GHelper\GHelper.exe"))
    for cand in candidatos:
        if cand.is_file():
            return pid_encontrado, cand
    if pid_encontrado is not None:
        raise SystemExit(
            f"--eco-mode detected running GHelper.exe (PID {pid_encontrado}) without a readable ExecutablePath "
            "(likely running elevated); run this terminal as Administrator or restart G-Helper without elevation"
        )
    return None, None


def _localizar_ghelper_windows(executavel_salvo: str | None = None) -> tuple[int | None, Path]:
    """Localiza o processo `GHelper.exe` em execução e o binário em disco, exigindo que o binário exista.

    @param executavel_salvo Caminho salvo na guarda anterior, usado na restauração/rollback.
    @return tuple[int | None, Path] `(pid_em_execucao, caminho_executavel)`.
    @throws SystemExit Se `GHelper.exe` não for encontrado ou estiver rodando elevado sem caminho legível.
    """
    pid_encontrado, exe = _procurar_ghelper_windows(executavel_salvo)
    if exe is not None:
        return pid_encontrado, exe
    raise SystemExit(
        "--eco-mode on Windows requires G-Helper (%APPDATA%\\GHelper\\config.json and GHelper.exe) "
        "to enforce the 36 W (< 40 W) APU power limit"
    )


def _parar_ghelper_windows(pid: int | None) -> None:
    """Encerra a instância atual de `GHelper.exe` e confirma que o processo terminou antes de editar `config.json`.

    @param pid PID obtido de `Win32_Process`, ou None se já fechado.
    @return None
    @throws SystemExit Se `GHelper.exe` continuar vivo após `Stop-Process` (ex.: processo elevado).
    """
    if pid is None:
        return
    pasta_sistema = os.environ.get("SystemRoot", r"C:\Windows")
    script = (
        f"Stop-Process -Id {pid} -Force -ErrorAction SilentlyContinue; "
        f"Wait-Process -Id {pid} -Timeout 10 -ErrorAction SilentlyContinue; "
        f"$p = Get-Process -Id {pid} -ErrorAction SilentlyContinue; "
        f"if ($p -and -not $p.HasExited) {{ exit 3 }}"
    )
    res = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
        cwd=pasta_sistema if os.path.isdir(pasta_sistema) else None,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 3:
        raise SystemExit(
            f"--eco-mode could not stop running GHelper.exe (PID {pid}, likely elevated); "
            "run this terminal as Administrator or restart G-Helper without elevation"
        )


def _iniciar_ghelper_bandeja(executavel: Path) -> None:
    """Inicia `GHelper.exe` em segundo plano na bandeja (`cwd=SystemRoot`).

    @param executavel Caminho de `GHelper.exe`.
    @return None
    """
    pasta_sistema = os.environ.get("SystemRoot", r"C:\Windows")
    flags = getattr(subprocess, "DETACHED_PROCESS", 0x00000008) | getattr(
        subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200
    )
    subprocess.Popen(
        [str(executavel)],
        cwd=pasta_sistema,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
    )


def _aplicar_ghelper_windows(
    caminho_cfg: Path,
    caminho_log: Path,
    executavel: Path,
    pid_atual: int | None,
    chaves_limites: dict[str, int],
    limites_confirmacao: list[int] | None,
    *,
    guarda_criada: Path | None = None,
    guarda_anterior_texto: str | None = None,
    fazer_rollback_config: bool = True,
) -> None:
    """Atualiza `config.json` do G-Helper, reinicia na bandeja e confirma os 3 limites em `log.txt`.

    @param caminho_cfg `%APPDATA%\\GHelper\\config.json`.
    @param caminho_log `%APPDATA%\\GHelper\\log.txt`.
    @param executavel Caminho de `GHelper.exe`.
    @param pid_atual PID vivo de `GHelper.exe` (ou None).
    @param chaves_limites Dicionário `{limit_total_<m>: W, limit_slow_<m>: W, limit_fast_<m>: W}` a gravar.
    @param limites_confirmacao Lista ordenada de 3 valores em Watts a exigir em `log.txt`, ou `None` quando o usuário
           trocou `performance_mode` manualmente para outro perfil sem `auto_apply_power` durante o eco.
    @param guarda_criada Caminho da guarda quando foi criada ou atualizada nesta tentativa.
    @param guarda_anterior_texto Conteúdo anterior da guarda quando ela já existia e foi atualizada (restaurado se o rollback completar).
    @param fazer_rollback_config Verdadeiro na aplicação do eco; falso na restauração (`restaurar_potencia_eco`), onde
           um `Ctrl+C` ou timeout nunca deve regravar `36 W` por cima dos limites restaurados.
    @return None
    @throws SystemExit Se `GHelper.exe` não confirmar os 3 limites em 30 s.
    """
    texto_original = caminho_cfg.read_text(encoding="utf-8")
    dados_cfg = json.loads(texto_original)
    for ch, val in chaves_limites.items():
        dados_cfg[ch] = int(val)

    confirmado = False
    tentou_parar_ghelper = False
    config_gravado = False
    rollback_completo = False
    erro_rollback: BaseException | None = None
    try:
        if pid_atual is not None:
            tentou_parar_ghelper = True
        _parar_ghelper_windows(pid_atual)
        offset_log = caminho_log.stat().st_size if caminho_log.is_file() else 0
        config_gravado = True
        _gravar_atomico(caminho_cfg, json.dumps(dados_cfg, indent=2, ensure_ascii=False))
        _iniciar_ghelper_bandeja(executavel)
        tentou_parar_ghelper = False
        if limites_confirmacao is None:
            confirmado = True
            return

        esperados = sorted(int(v) for v in limites_confirmacao)
        padrao_ok = re.compile(r"PowerLimit\s+\w+\s*=\s*(\d+)\s*:\s*OK\b")
        prazo = time.monotonic() + 30.0
        while time.monotonic() < prazo:
            time.sleep(0.5)
            if not caminho_log.is_file():
                continue
            try:
                with caminho_log.open("rb") as arq:
                    tam = arq.seek(0, os.SEEK_END)
                    inicio = offset_log if offset_log <= tam else 0
                    arq.seek(inicio)
                    trecho = arq.read().decode("utf-8", errors="replace")
            except OSError:
                continue
            achados = [int(m.group(1)) for m in padrao_ok.finditer(trecho)]
            if len(achados) >= 3 and sorted(achados[-3:]) == esperados:
                confirmado = True
                return
    finally:
        if not confirmado:
            if not fazer_rollback_config:
                if tentou_parar_ghelper:
                    try:
                        pid_fim, exe_fim = _localizar_ghelper_windows(str(executavel))
                        if pid_fim is None:
                            if not config_gravado:
                                _gravar_atomico(caminho_cfg, json.dumps(dados_cfg, indent=2, ensure_ascii=False))
                            _iniciar_ghelper_bandeja(exe_fim)
                    except BaseException:
                        pass
                print(
                    "napkin: warning: power limit restoration did not confirm completion; "
                    "run 'napkin resident --stop' to restore your previous power limits.",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                if not config_gravado:
                    try:
                        if tentou_parar_ghelper:
                            pid_fim, exe_fim = _localizar_ghelper_windows(str(executavel))
                            if pid_fim is None:
                                _iniciar_ghelper_bandeja(exe_fim)
                        rollback_completo = True
                    except BaseException as exc_rb:
                        erro_rollback = exc_rb
                else:
                    try:
                        pid_novo, exe_vivo = _localizar_ghelper_windows(str(executavel))
                        _parar_ghelper_windows(pid_novo)
                        _gravar_atomico(caminho_cfg, texto_original)
                        _iniciar_ghelper_bandeja(exe_vivo)
                        rollback_completo = True
                    except BaseException as exc_rb:
                        erro_rollback = exc_rb
                if guarda_criada is not None:
                    if rollback_completo:
                        if guarda_anterior_texto is not None:
                            try:
                                _gravar_atomico(guarda_criada, guarda_anterior_texto)
                            except OSError:
                                pass
                        else:
                            guarda_criada.unlink(missing_ok=True)
                    else:
                        print(
                            f"napkin: warning: rollback of {caminho_cfg} did not complete ({erro_rollback}); "
                            f"keeping {guarda_criada} so 'napkin resident --stop' can restore your previous power limits.",
                            file=sys.stderr,
                            flush=True,
                        )

    alvo_txt = ",".join(str(x) for x in sorted(int(v) for v in (limites_confirmacao or ())))
    if not fazer_rollback_config:
        raise SystemExit(
            f"G-Helper did not confirm restored PowerLimit = {alvo_txt} W in {caminho_log} within 30 s; "
            "guard file kept so 'napkin resident --stop' can retry"
        )
    if rollback_completo:
        raise SystemExit(
            f"G-Helper did not confirm PowerLimit = {alvo_txt} W in {caminho_log} within 30 s; "
            "previous config.json restored"
        )
    raise SystemExit(
        f"G-Helper did not confirm PowerLimit = {alvo_txt} W in {caminho_log} within 30 s and rollback failed "
        f"({erro_rollback}); run 'napkin resident --stop' to restore previous power limits"
    )


def _log_ghelper_confirma_limites(caminho_log: Path, limites_confirmacao: list[int]) -> bool:
    """Verifica se os últimos 3 registros `PowerLimit ... = W : OK` de `log.txt` casam com `limites_confirmacao`.

    @param caminho_log Caminho `%APPDATA%\\GHelper\\log.txt`.
    @param limites_confirmacao Lista de 3 limites em Watts esperados no hardware.
    @return bool Verdadeiro somente quando `log.txt` existe e seus 3 últimos `PowerLimit ... : OK` batem com o alvo.
    """
    if not caminho_log.is_file():
        return False
    try:
        with caminho_log.open("rb") as arq:
            tam = arq.seek(0, os.SEEK_END)
            arq.seek(max(0, tam - 65536))
            trecho = arq.read().decode("utf-8", errors="replace")
    except OSError:
        return False
    padrao_ok = re.compile(r"PowerLimit\s+\w+\s*=\s*(\d+)\s*:\s*OK\b")
    achados = [int(m.group(1)) for m in padrao_ok.finditer(trecho)]
    return len(achados) >= 3 and sorted(achados[-3:]) == sorted(int(v) for v in limites_confirmacao)


def _validar_perfil_ghelper_explicito(dados_cfg: dict, caminho_cfg: Path) -> tuple[int, tuple[str, str, str] | None]:
    """Valida `performance_mode` e, quando `auto_apply_power_<modo> == 1`, exige os 3 `limit_*_<modo>` explícitos.

    @param dados_cfg Conteúdo JSON de `config.json` do G-Helper.
    @param caminho_cfg Caminho do `config.json` para mensagem de erro.
    @return tuple[int, tuple[str, str, str] | None] `(modo, (limit_total_<m>, limit_slow_<m>, limit_fast_<m>))` quando
            `auto_apply_power_<modo> == 1`; ou `(modo, None)` quando `auto_apply_power_<modo> != 1` (para degradação
            graciosa com `Warning:` sem tocar `config.json`).
    @throws SystemExit Se `performance_mode` não for inteiro explícito, ou se `auto_apply_power_<modo> == 1` estiver
            ativo com algum dos 3 limites ausente ou `< 15 W`.
    """
    modo = dados_cfg.get("performance_mode")
    if not isinstance(modo, int) or isinstance(modo, bool):
        raise SystemExit(
            f"G-Helper config {caminho_cfg} has no explicit integer performance_mode; "
            "open G-Helper once and configure your active profile before using --eco-mode"
        )
    chave_auto = f"auto_apply_power_{modo}"
    if dados_cfg.get(chave_auto) != 1:
        return modo, None
    chaves = (f"limit_total_{modo}", f"limit_slow_{modo}", f"limit_fast_{modo}")
    faltando = [
        ch for ch in chaves
        if not isinstance(dados_cfg.get(ch), int) or isinstance(dados_cfg.get(ch), bool) or int(dados_cfg[ch]) < 15
    ]
    if faltando:
        raise SystemExit(
            f"G-Helper profile {modo} in {caminho_cfg} has {chave_auto}=1 without explicit "
            f"{', '.join(chaves)} >= 15 W (missing/invalid: {', '.join(faltando)}); configure all 3 power limits "
            "in G-Helper so your exact previous limits can be restored without guessing defaults"
        )
    return modo, chaves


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
    @llmdoc Quando o KFD enumera a APU RDNA 3.5, aceita exclusivamente o `card*/device` cujo `PCI_SLOT_NAME` casa com
            ela. Sem KFD legível, só aceita quando há um único adaptador AMD `0x1002` (ou o marcado `boot_vga=1` com
            `power1_cap_max < 150 W`).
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


def aplicar_limite_potencia_eco(pasta_dados: Path, watts: int = LIMITE_POTENCIA_ECO_W) -> int | None:
    """Aplica o limite `< 40 W` (`36 W` padrão) para `--eco-mode` e registra os valores anteriores para restauração.

    @param pasta_dados Pasta `dados/` ou `dados/residente/`.
    @param watts Potência alvo em Watts (`15 .. 39`).
    @return int | None Watts efetivamente aplicados no hardware (`36`), ou `None` no Linux sem `power1_cap` gravável.
    @throws SystemExit Em parâmetros inválidos, conflito de modo com guarda existente ou falha do G-Helper/`power1_cap_min`.
    """
    if not (15 <= int(watts) < 40):
        raise SystemExit(f"--eco-mode power cap must be between 15 and 39 W (< 40 W), got {watts} W")

    guarda = caminho_guarda_eco(pasta_dados)
    if eh_windows():
        appdata = os.environ.get("APPDATA", "")
        pasta_gh = Path(appdata) / "GHelper"
        caminho_cfg = pasta_gh / "config.json"
        caminho_log = pasta_gh / "log.txt"
        if not appdata or not caminho_cfg.is_file():
            print(
                f"Warning: OS power cap via G-Helper is not available on this machine ({caminho_cfg} not found); "
                "continuing with eco NPU prefill offload (no OS power cap).",
                file=sys.stderr,
                flush=True,
            )
            return None
        pid_gh, exe_gh_opt = _procurar_ghelper_windows()
        if exe_gh_opt is None:
            print(
                "Warning: OS power cap via G-Helper is not available on this machine (GHelper.exe not found); "
                "continuing with eco NPU prefill offload (no OS power cap).",
                file=sys.stderr,
                flush=True,
            )
            return None
        exe_gh = exe_gh_opt
        dados_cfg = json.loads(caminho_cfg.read_text(encoding="utf-8"))
        modo, chaves_opt = _validar_perfil_ghelper_explicito(dados_cfg, caminho_cfg)
        if chaves_opt is None:
            chave_auto = f"auto_apply_power_{modo}"
            print(
                f"Warning: G-Helper profile {modo} in {caminho_cfg} does not have 'Apply Power Limits' enabled "
                f"({chave_auto}={dados_cfg.get(chave_auto)!r} != 1); continuing with eco NPU prefill offload "
                "(enable 'Apply Power Limits' in G-Helper Fans + Power to enforce the 36 W OS power cap).",
                file=sys.stderr,
                flush=True,
            )
            return None
        chaves = chaves_opt
        guarda_preexistente = guarda.is_file()
        criou_guarda = False
        guarda_ant_txt: str | None = None
        if guarda_preexistente:
            try:
                guarda_ant_txt = guarda.read_text(encoding="utf-8")
                salvo_existente = json.loads(guarda_ant_txt)
            except (OSError, json.JSONDecodeError) as erro:
                raise SystemExit(f"unreadable eco power guard {guarda}: {erro}") from None
            if salvo_existente.get("plataforma") != "windows_ghelper" or salvo_existente.get("modo") != modo:
                raise SystemExit(
                    f"existing eco power guard {guarda} belongs to G-Helper performance_mode="
                    f"{salvo_existente.get('modo')!r} (platform={salvo_existente.get('plataforma')!r}), "
                    f"while G-Helper is currently in performance_mode={modo}; "
                    "run 'napkin resident --stop' to restore it before switching G-Helper profiles"
                )
            lim_salvos = salvo_existente.get("limites_anteriores")
            if not isinstance(lim_salvos, dict) or not all(
                isinstance(lim_salvos.get(ch), int) and not isinstance(lim_salvos.get(ch), bool) for ch in chaves
            ):
                raise SystemExit(f"invalid limites_anteriores in eco power guard {guarda}")
            lim_anteriores_atuais = {ch: int(lim_salvos[ch]) for ch in chaves}
            aplicados_salvos = salvo_existente.get("limites_aplicados")
            if isinstance(aplicados_salvos, dict) and all(
                isinstance(aplicados_salvos.get(ch), int) and not isinstance(aplicados_salvos.get(ch), bool)
                for ch in chaves
            ):
                lim_aplicados_ant = {ch: int(aplicados_salvos[ch]) for ch in chaves}
            else:
                lim_aplicados_ant = {ch: int(watts) for ch in chaves}
            lim_base = {
                ch: (int(dados_cfg[ch]) if int(dados_cfg[ch]) != lim_aplicados_ant[ch] else lim_anteriores_atuais[ch])
                for ch in chaves
            }
            novos = {ch: min(int(watts), lim_base[ch]) for ch in chaves}
            registro_novo = {
                "plataforma": "windows_ghelper",
                "executavel": str(exe_gh),
                "modo": modo,
                "limites_anteriores": lim_base,
                "limites_aplicados": novos,
            }
            if registro_novo != salvo_existente:
                _gravar_atomico(guarda, json.dumps(registro_novo, indent=2, ensure_ascii=False) + "\n")
                criou_guarda = True
            else:
                guarda_ant_txt = None
        else:
            lim_base = {ch: int(dados_cfg[ch]) for ch in chaves}
            novos = {ch: min(int(watts), lim_base[ch]) for ch in chaves}
            registro_ant = {
                "plataforma": "windows_ghelper",
                "executavel": str(exe_gh),
                "modo": modo,
                "limites_anteriores": lim_base,
                "limites_aplicados": novos,
            }
            _gravar_atomico(guarda, json.dumps(registro_ant, indent=2, ensure_ascii=False) + "\n")
            criou_guarda = True

        watts_ef = max(novos.values())
        atuais_cfg = {ch: int(dados_cfg[ch]) for ch in chaves}
        esperados_hw = [novos[ch] for ch in chaves]
        if (
            atuais_cfg == novos
            and pid_gh is not None
            and not guarda_preexistente
            and _log_ghelper_confirma_limites(caminho_log, esperados_hw)
        ):
            print(f"Eco mode power cap active: {watts_ef} W (SPL/sPPT/fPPT < 40 W via G-Helper)", flush=True)
            return watts_ef

        _aplicar_ghelper_windows(
            caminho_cfg,
            caminho_log,
            exe_gh,
            pid_gh,
            novos,
            esperados_hw,
            guarda_criada=guarda if criou_guarda else None,
            guarda_anterior_texto=guarda_ant_txt,
        )
        print(f"Eco mode power cap applied: {watts_ef} W (SPL/sPPT/fPPT < 40 W via G-Helper)", flush=True)
        return watts_ef

    cap = _localizar_power1_cap_linux()
    if cap is None:
        print(
            f"napkin: warning: --eco-mode found no amdgpu power1_cap under /sys/class/drm/card*/device/hwmon/; "
            f"set ACPI platform_profile=low-power or BIOS PPT <= {watts} W to enforce < 40 W. "
            "Continuing with eco NPU prefill offload.",
            file=sys.stderr,
            flush=True,
        )
        return None
    if not os.access(cap, os.W_OK):
        alvo_uw = int(watts) * 1_000_000
        print(
            f"napkin: warning: --eco-mode cannot write {watts} W cap to {cap} (permission denied; "
            f"run: echo {alvo_uw} | sudo tee {cap}). Continuing with eco NPU prefill offload.",
            file=sys.stderr,
            flush=True,
        )
        return None
    cap_min_arq = cap.with_name("power1_cap_min")
    cap_max_arq = cap.with_name("power1_cap_max")
    alvo_uw = int(watts) * 1_000_000
    if cap_min_arq.is_file():
        min_uw = int(cap_min_arq.read_text(encoding="ascii").strip())
        if min_uw >= 40_000_000:
            raise SystemExit(
                f"--eco-mode requires < 40 W, but {cap_min_arq} enforces minimum {min_uw / 1_000_000:.1f} W"
            )
        alvo_uw = max(alvo_uw, min_uw)
    if cap_max_arq.is_file():
        max_uw = int(cap_max_arq.read_text(encoding="ascii").strip())
        if max_uw > 0 and alvo_uw > max_uw:
            alvo_uw = max_uw
    atual_uw = int(cap.read_text(encoding="ascii").strip())
    criou_guarda_lnx = False
    guarda_ant_lnx_txt: str | None = None
    if guarda.is_file():
        try:
            guarda_ant_lnx_txt = guarda.read_text(encoding="utf-8")
            salvo_lnx = json.loads(guarda_ant_lnx_txt)
        except (OSError, json.JSONDecodeError) as erro:
            raise SystemExit(f"unreadable eco power guard {guarda}: {erro}") from None
        if salvo_lnx.get("plataforma") != "linux_hwmon":
            raise SystemExit(
                f"existing eco power guard {guarda} belongs to platform {salvo_lnx.get('plataforma')!r}; "
                "restore or remove it before running --eco-mode on Linux"
            )
        uw_salvo = salvo_lnx.get("microwatts_anterior")
        if not isinstance(uw_salvo, int) or isinstance(uw_salvo, bool):
            raise SystemExit(f"invalid microwatts_anterior in eco power guard {guarda}")
        uw_base = atual_uw if atual_uw != alvo_uw else uw_salvo
        if salvo_lnx.get("arquivo") != str(cap) or uw_base != uw_salvo:
            _gravar_atomico(
                guarda,
                json.dumps(
                    {"plataforma": "linux_hwmon", "arquivo": str(cap), "microwatts_anterior": uw_base},
                    indent=2,
                )
                + "\n",
            )
            criou_guarda_lnx = True
        else:
            guarda_ant_lnx_txt = None
    else:
        _gravar_atomico(
            guarda,
            json.dumps(
                {"plataforma": "linux_hwmon", "arquivo": str(cap), "microwatts_anterior": atual_uw},
                indent=2,
            )
            + "\n",
        )
        criou_guarda_lnx = True
    if atual_uw <= alvo_uw:
        watts_ef = round(atual_uw / 1_000_000)
        print(f"Eco mode power cap active: {watts_ef} W (< 40 W via {cap})", flush=True)
        return watts_ef
    cap_gravado = False
    try:
        cap_gravado = True
        cap.write_text(f"{alvo_uw}\n", encoding="ascii")
        lido_uw = int(cap.read_text(encoding="ascii").strip())
        if lido_uw >= 40_000_000:
            raise SystemExit(f"--eco-mode wrote {alvo_uw} uW to {cap}, but hardware reports {lido_uw} uW (>= 40 W)")
    except BaseException:
        if criou_guarda_lnx:
            revertido_lnx = not cap_gravado
            if cap_gravado:
                try:
                    cap.write_text(f"{atual_uw}\n", encoding="ascii")
                    revertido_lnx = True
                except BaseException as erro_rb:
                    print(
                        f"napkin: warning: could not roll back {cap} ({erro_rb}); keeping {guarda} so "
                        "'napkin resident --stop' can restore the previous power limit.",
                        file=sys.stderr,
                        flush=True,
                    )
            if revertido_lnx:
                if guarda_ant_lnx_txt is not None:
                    try:
                        _gravar_atomico(guarda, guarda_ant_lnx_txt)
                    except OSError:
                        pass
                else:
                    guarda.unlink(missing_ok=True)
        raise
    watts_ef = round(lido_uw / 1_000_000)
    print(f"Eco mode power cap applied: {watts_ef} W (< 40 W via {cap})", flush=True)
    return watts_ef


def restaurar_potencia_eco(pasta_dados: Path) -> bool:
    """Restaura os limites de potência salvos antes do `--eco-mode` e remove a guarda somente após confirmação.

    @param pasta_dados Pasta `dados/` ou `dados/residente/`.
    @return bool Verdadeiro quando uma guarda ativa existia e foi restaurada; falso quando nada havia a restaurar ou falhou.
    """
    guarda = caminho_guarda_eco(pasta_dados)
    if not guarda.is_file():
        return False
    try:
        salvo = json.loads(guarda.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as erro:
        print(f"napkin: warning: could not read eco power guard {guarda} ({erro})", file=sys.stderr, flush=True)
        return False

    plat = salvo.get("plataforma")
    if plat == "windows_ghelper" and eh_windows():
        appdata = os.environ.get("APPDATA", "")
        pasta_gh = Path(appdata) / "GHelper"
        caminho_cfg = pasta_gh / "config.json"
        caminho_log = pasta_gh / "log.txt"
        if not caminho_cfg.is_file():
            raise SystemExit(
                f"cannot restore eco power guard {guarda}: G-Helper config {caminho_cfg} is missing"
            )
        pid_gh, exe_gh = _localizar_ghelper_windows(salvo.get("executavel"))
        dados_atuais = json.loads(caminho_cfg.read_text(encoding="utf-8"))
        modo_salvo = salvo.get("modo")
        modo_atual = dados_atuais.get("performance_mode")
        limites = {k: int(v) for k, v in (salvo.get("limites_anteriores") or {}).items()}
        if not limites:
            raise SystemExit(f"cannot restore eco power guard {guarda}: missing limites_anteriores")
        confirmar: list[int] | None
        if modo_atual == modo_salvo and dados_atuais.get(f"auto_apply_power_{modo_salvo}") == 1:
            confirmar = list(limites.values())
        elif isinstance(modo_atual, int) and not isinstance(modo_atual, bool) and dados_atuais.get(f"auto_apply_power_{modo_atual}") == 1:
            chaves_atuais = (f"limit_total_{modo_atual}", f"limit_slow_{modo_atual}", f"limit_fast_{modo_atual}")
            if all(isinstance(dados_atuais.get(c), int) for c in chaves_atuais):
                confirmar = [int(dados_atuais[c]) for c in chaves_atuais]
            else:
                confirmar = None
        else:
            confirmar = None
        _aplicar_ghelper_windows(
            caminho_cfg,
            caminho_log,
            exe_gh,
            pid_gh,
            limites,
            confirmar,
            fazer_rollback_config=False,
        )
        resumo = ",".join(str(v) for v in limites.values())
        print(f"Restored previous power limits: {resumo} W", flush=True)
        guarda.unlink(missing_ok=True)
        return True

    if plat == "linux_hwmon" and not eh_windows():
        arq = Path(salvo.get("arquivo", ""))
        if not arq.is_file():
            atual_cap = _localizar_power1_cap_linux()
            if atual_cap is not None:
                arq = atual_cap
        uw = salvo.get("microwatts_anterior")
        if not arq.is_file() or not isinstance(uw, int) or isinstance(uw, bool):
            print(
                f"napkin: warning: invalid Linux eco power guard {guarda} (target={arq}, uW={uw!r}); keeping guard file.",
                file=sys.stderr,
                flush=True,
            )
            return False
        if not os.access(arq, os.W_OK):
            print(
                f"napkin: warning: permission denied restoring {uw / 1_000_000:.0f} W to {arq} "
                f"(run: echo {uw} | sudo tee {arq} && rm -f {guarda}); keeping guard file.",
                file=sys.stderr,
                flush=True,
            )
            return False
        try:
            atual_lido = int(arq.read_text(encoding="ascii").strip())
            if atual_lido != uw:
                arq.write_text(f"{uw}\n", encoding="ascii")
        except (OSError, ValueError) as erro:
            print(
                f"napkin: warning: could not restore {arq} ({erro}); keeping guard file {guarda}.",
                file=sys.stderr,
                flush=True,
            )
            return False
        print(f"Restored previous power limit: {uw / 1_000_000:.0f} W", flush=True)
        guarda.unlink(missing_ok=True)
        return True

    print(
        f"napkin: warning: eco power guard {guarda} belongs to platform {plat!r}, which does not match this OS; "
        "keeping guard file.",
        file=sys.stderr,
        flush=True,
    )
    return False


def adquirir_lease_potencia_eco(pasta_dados: Path, modelo_id: str, identidade: dict[str, int],
                                watts: int = LIMITE_POTENCIA_ECO_W) -> int | None:
    """Adquire ou renova um lease refcounted `(PID, criacao_FILETIME)` de `--eco-mode` para um residente co-residente.

    @param pasta_dados Pasta `dados/residente` ou `dados/` onde os leases e a guarda eco residem.
    @param modelo_id Identificador do modelo co-residente.
    @param identidade Dicionário `{"PID": ..., "criacao_FILETIME": ...}` do processo residente.
    @param watts Teto de potência eco desejado (padrão `LIMITE_POTENCIA_ECO_W`).
    @return int | None Teto efetivo aplicado em watts, ou `None` quando o sistema não expõe controle de potência.
    """
    from .coordenador_multimodelo import GerenciadorLeasesEnergia
    return GerenciadorLeasesEnergia(pasta_dados).adquirir_lease(modelo_id, identidade, watts=watts)


def liberar_lease_potencia_eco(pasta_dados: Path, modelo_id: str | None = None,
                               identidade: dict[str, int] | None = None) -> bool:
    """Libera um lease refcounted de `--eco-mode` e restaura o limite original apenas quando o último lease vivo sair.

    @param pasta_dados Pasta `dados/residente` ou `dados/` onde os leases e a guarda eco residem.
    @param modelo_id Identificador opcional do modelo a liberar.
    @param identidade Dicionário opcional `{"PID": ..., "criacao_FILETIME": ...}` do processo encerrado.
    @return bool Verdadeiro quando o limite original de potência foi restaurado (zero leases vivos restantes).
    """
    from .coordenador_multimodelo import GerenciadorLeasesEnergia
    return GerenciadorLeasesEnergia(pasta_dados).liberar_lease(modelo_id, identidade)
