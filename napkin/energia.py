"""Controle de teto de potência da APU (`< 40 W`, padrão `36 W` SPL/sPPT/fPPT) para o `--eco-mode` dos motores
`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next` e `Mistral 5 Nano`.

Responsabilidades:
- aplicar o teto de `36 W` (`SPL = sPPT = fPPT = 36 W`) na APU Strix Halo antes da inferência em `--eco-mode`,
  mantendo o consumo total abaixo de `40 W` enquanto a NPU XDNA 2 opera a `100%` (`~1.460 MHz`, `~1 W`) e os `20 WGPs`
  RDNA 3.5 operam no ponto ótimo da curva V/F (`~1.500–1.650 MHz`) com banda `LPDDR5X` (`256 GB/s`) intacta;
- no Windows 11, exigir perfil explícito do G-Helper (`performance_mode`, `auto_apply_power_<modo> = 1` e os 3 limites
  `limit_total_<modo>`, `limit_slow_<modo>`, `limit_fast_<modo>` sem inventar valores padrão), persistir o estado
  anterior em `dados/energia-antes-do-eco.json` com reversão automática em falha ou `Ctrl+C`, reiniciar `GHelper.exe`
  na bandeja (`cwd=SystemRoot`) e confirmar as 3 linhas `PowerLimit ... = 36 : OK` novas em `%APPDATA%\\GHelper\\log.txt`;
- no Linux, localizar `power1_cap` em `/sys/class/drm/card*/device/hwmon/hwmon*/`, gravar `36000000` µW quando
  gravável (validando `power1_cap_min`) ou emitir aviso explícito em inglês caso o sysfs exija `root` ou não exponha
  `power1_cap` na APU;
- restaurar de forma determinística os limites anteriores do usuário em `napkin resident --stop`, encerramento de
  `--foreground`, `Ctrl+C` do `napkin serve --eco-mode` ou troca de modelo para fora do modo eco, preservando o
  arquivo de guarda caso a restauração não possa ser concluída.

@package napkin
@llmdoc Falhas de configuração no Windows (G-Helper ausente, elevado sem permissão de parada, perfil sem limites
        personalizados ativos ou sem confirmação no log) revertem `config.json` e `energia-antes-do-eco.json` e abortam
        com `SystemExit` explícito em inglês (zero fallback silencioso). Identificadores em português e mensagens para
        o usuário em inglês.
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


def _localizar_ghelper_windows(executavel_salvo: str | None = None) -> tuple[int | None, Path]:
    """Localiza o processo `GHelper.exe` em execução (preservando o PID mesmo se `ExecutablePath` vier omitido) e o binário.

    @param executavel_salvo Caminho salvo na guarda anterior, usado se o processo estiver fechado ou elevado.
    @return tuple[int | None, Path] `(pid_em_execucao, caminho_executavel)`.
    @throws SystemExit Se `GHelper.exe` não for encontrado.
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


def _validar_perfil_ghelper_explicito(dados_cfg: dict, caminho_cfg: Path) -> tuple[int, tuple[str, str, str]]:
    """Exige `performance_mode` inteiro, `auto_apply_power_<modo> == 1` e os 3 `limit_*_<modo>` inteiros explícitos.

    @param dados_cfg Conteúdo JSON de `config.json` do G-Helper.
    @param caminho_cfg Caminho do `config.json` para mensagem de erro.
    @return tuple[int, tuple[str, str, str]] `(modo, (limit_total_<m>, limit_slow_<m>, limit_fast_<m>))`.
    @throws SystemExit Se `performance_mode`, `auto_apply_power_<modo>=1` ou qualquer limite estiver ausente.
    """
    modo = dados_cfg.get("performance_mode")
    if not isinstance(modo, int) or isinstance(modo, bool):
        raise SystemExit(
            f"G-Helper config {caminho_cfg} has no explicit integer performance_mode; "
            "open G-Helper once and configure your active profile before using --eco-mode"
        )
    chaves = (f"limit_total_{modo}", f"limit_slow_{modo}", f"limit_fast_{modo}")
    chave_auto = f"auto_apply_power_{modo}"
    faltando = [
        ch for ch in chaves
        if not isinstance(dados_cfg.get(ch), int) or isinstance(dados_cfg.get(ch), bool) or int(dados_cfg[ch]) < 15
    ]
    if dados_cfg.get(chave_auto) != 1 or faltando:
        raise SystemExit(
            f"G-Helper profile {modo} in {caminho_cfg} must have 'Apply Power Limits' enabled "
            f"({chave_auto}=1 and explicit {', '.join(chaves)} >= 15 W) before using --eco-mode "
            "so your exact previous power limits can be restored without guessing defaults"
        )
    return modo, chaves


def _localizar_power1_cap_linux() -> Path | None:
    """Localiza `power1_cap` do adaptador `amdgpu` (`vendor == 0x1002`) no sysfs Linux.

    @return Path | None Caminho do `power1_cap`, ou None quando o kernel/APU não o expõe.
    """
    for dev in sorted(Path("/sys/class/drm").glob("card*/device")):
        vendor = dev / "vendor"
        if not vendor.is_file():
            continue
        try:
            if vendor.read_text(encoding="ascii", errors="replace").strip().lower() != "0x1002":
                continue
        except OSError:
            continue
        for cap in sorted(dev.glob("hwmon/hwmon*/power1_cap")):
            if cap.is_file():
                return cap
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
            raise SystemExit(
                f"--eco-mode on Windows requires G-Helper config at {caminho_cfg} to enforce {watts} W (< 40 W)"
            )
        pid_gh, exe_gh = _localizar_ghelper_windows()
        dados_cfg = json.loads(caminho_cfg.read_text(encoding="utf-8"))
        modo, chaves = _validar_perfil_ghelper_explicito(dados_cfg, caminho_cfg)
        criou_guarda = False
        guarda_ant_txt: str | None = None
        if guarda.is_file():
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
            lim_mesclados = {
                ch: (int(dados_cfg[ch]) if int(dados_cfg[ch]) != int(watts) else lim_anteriores_atuais[ch])
                for ch in chaves
            }
            if lim_mesclados != lim_anteriores_atuais:
                registro_ant = {
                    "plataforma": "windows_ghelper",
                    "executavel": str(exe_gh),
                    "modo": modo,
                    "limites_anteriores": lim_mesclados,
                }
                _gravar_atomico(guarda, json.dumps(registro_ant, indent=2, ensure_ascii=False) + "\n")
                criou_guarda = True
            else:
                guarda_ant_txt = None
        else:
            registro_ant = {
                "plataforma": "windows_ghelper",
                "executavel": str(exe_gh),
                "modo": modo,
                "limites_anteriores": {ch: int(dados_cfg[ch]) for ch in chaves},
            }
            _gravar_atomico(guarda, json.dumps(registro_ant, indent=2, ensure_ascii=False) + "\n")
            criou_guarda = True

        novos = {ch: int(watts) for ch in chaves}
        _aplicar_ghelper_windows(
            caminho_cfg,
            caminho_log,
            exe_gh,
            pid_gh,
            novos,
            [int(watts), int(watts), int(watts)],
            guarda_criada=guarda if criou_guarda else None,
            guarda_anterior_texto=guarda_ant_txt,
        )
        print(f"Eco mode power cap applied: {watts} W (SPL/sPPT/fPPT < 40 W via G-Helper)", flush=True)
        return int(watts)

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
    alvo_uw = int(watts) * 1_000_000
    if cap_min_arq.is_file():
        min_uw = int(cap_min_arq.read_text(encoding="ascii").strip())
        if min_uw >= 40_000_000:
            raise SystemExit(
                f"--eco-mode requires < 40 W, but {cap_min_arq} enforces minimum {min_uw / 1_000_000:.1f} W"
            )
        alvo_uw = max(alvo_uw, min_uw)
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
            arq.write_text(f"{uw}\n", encoding="ascii")
        except OSError as erro:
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
