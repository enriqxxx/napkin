#!/usr/bin/env python3
"""Suíte oficial unificada de benchmarks HTTP ponta a ponta do NAPKIN para Windows 11 e Linux Nativo.

Responsabilidades:
- detectar e aplicar automaticamente o modo de desempenho/potência máxima do sistema operacional no início da bateria
  via `napkin.energia.aplicar_modo_desempenho_maximo_sistema` (`dados/energia-benchmark-sistema.json`), restaurando
  integralmente o perfil/potência anterior na saída (`finally` e sinais `SIGINT`/`SIGTERM`);
- validar a prontidão do host (`napkin doctor --json`, exigindo Unified Host Memory Mode `2 GB <= UMA <= 4 GB` e NPU
  XDNA 2 acessível) e aguardar CPU ociosa (`< 12%`) antes de cada carga;
- executar exatamente o mesmo mapa sem duplicações em Windows 11 e Linux Nativo (7 cargas por padrão em
  `--modes fast,normal`, ou 4 cargas em `--modes fast`):
  1. `Muse Glimmer 1.5` carrega e mede **uma única vez** (mesmos pesos oficiais QAT `INT4` em `Normal` e `--fast`),
     rodando prefill + decode (`max_tokens = 256`, `cache_prompt = false`) diretamente em `4k` e `8k` (sem `16k`/`32k`);
  2. `Qwen4-35B-A3B` e `Qwen3.8-Flash-Next` (motores com tabela Engram em disco) rodam primeiro uma prévia rápida de
     aquecimento das páginas Engram em `4k, 8k, 16k, 32k` (`max_tokens = 1`, `cache_prompt = false`) e em seguida a
     medição oficial em `4k, 8k, 16k, 32k` (`max_tokens = 256`, `cache_prompt = false`);
  3. `Mistral 5 Nano` (sem tabela Engram) roda diretamente `4k, 8k, 16k, 32k` (`max_tokens = 256`, `cache_prompt = false`);
  4. em todos os 4 motores, mede `B = 1` (`1 × 65,536`) e `B = 4` (`4 × 65,536`, reaproveitando o mesmo
     `napkin-resident` carregado) nos 4 domínios (`json`, `pure code` Java, `math`, `prose`, `max_tokens = 256`) mais o
     lote concorrente `Mixed` (`1` de cada domínio simultaneamente);
- gravar os JSONs da campanha e o CSV
  de telemetria `2 Hz` de potência e temperatura do SoC.

@package napkin.benchmarks
@llmdoc Código e `@llmdoc` 100% em português; textos de CLI, logs e chaves JSON em `en-US`. Nunca ativa `--eco-mode` e
        nunca modifica arquivos do G-Helper.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import platform
import signal
import statistics
import subprocess
import sys
import threading
import time
import tomllib
from typing import Any
import urllib.request

RAIZ_PADRAO = Path(__file__).resolve().parents[1]
if str(RAIZ_PADRAO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PADRAO))

from napkin import energia  # noqa: E402
from napkin.plataforma import eh_windows  # noqa: E402

GIB = float(1 << 30)
"""Fator de conversão de bytes para GiB (`2**30`)."""

MIB = float(1 << 20)
"""Fator de conversão de bytes para MiB (`2**20`)."""

ORDEM_EXECUCAO_PADRAO: tuple[str, ...] = (
    "muse-glimmer-1.5",
    "qwen4-35b-a3b",
    "mistral-5-nano",
    "qwen3.8-flash-next",
)
"""Ordem padrão de execução dos 4 motores (começa pelo `Muse Glimmer 1.5`, que roda 1 única vez para ambos os modos)."""

ORDEM_TABELA_CANONICA: tuple[str, ...] = (
    "Qwen3.8-Flash-Next",
    "Qwen4-35B-A3B",
    "Mistral 5 Nano",
    "Muse Glimmer 1.5",
)
"""Ordem canônica das colunas de modelos nos JSONs publicados e em `README.md` / `BENCHMARKS.md`."""

NOMES_PUBLICOS: dict[str, str] = {
    "qwen3.8-flash-next": "Qwen3.8-Flash-Next",
    "qwen4-35b-a3b": "Qwen4-35B-A3B",
    "mistral-5-nano": "Mistral 5 Nano",
    "muse-glimmer-1.5": "Muse Glimmer 1.5",
}
"""Mapa `id_catalogo -> nome_publico` dos 4 motores de produção."""

TEM_ENGRAM: dict[str, bool] = {
    "qwen3.8-flash-next": True,
    "qwen4-35b-a3b": True,
    "mistral-5-nano": False,
    "muse-glimmer-1.5": False,
}
"""Indica quais motores possuem tabela n-gram Engram em disco e exigem prévia `4k..32k` (`max_tokens=1`)."""

CONTEXTOS_POR_MODELO: dict[str, tuple[int, ...]] = {
    "qwen3.8-flash-next": (4096, 8192, 16384, 32768),
    "qwen4-35b-a3b": (4096, 8192, 16384, 32768),
    "mistral-5-nano": (4096, 8192, 16384, 32768),
    "muse-glimmer-1.5": (4096, 8192),
}
"""Tamanhos nominais de prompt longo por motor (`Muse Glimmer 1.5` mede apenas `4k` e `8k`)."""

PESOS_UNICOS_ENTRE_MODOS: frozenset[str] = frozenset({"muse-glimmer-1.5"})
"""Motores cujos pesos e kernels são idênticos entre `Normal` e `--fast` (medidos 1 única vez sem duplicação)."""

PROMPTS_CURTOS: dict[str, str] = {
    "json": (
        "Return only a JSON array with 12 fictional employees. Each one has id, name, department, email, "
        "salary and start_date."
    ),
    "code": (
        "Return only a Java class file implementing quicksort and mergesort for an integer array, and nothing else."
    ),
    "math": (
        "Solve step by step: a train leaves city A at 80 km/h and another leaves city B, 540 km away, at 100 km/h, "
        "one hour later, toward each other. When and where do they meet? Then check the answer."
    ),
    "prose": "Write a short story about a lighthouse keeper who finds a letter in a bottle.",
}
"""Quatro cargas curtas canônicas para `B = 1` e `B = 4` (`Pure code` em Java)."""

SUFIXO_CONTINUACAO_LONGA = "\n\nContinue this text in the same style. Write at least five paragraphs."
"""Instrução final anexada aos recortes do corpus científico nos prompts de contexto longo."""

MAX_TOKENS_DECODE = 256
"""Janela oficial de tokens gerados nos decodes curtos (`B = 1` / `B = 4`) e após cada prefill longo."""


def registrar_log(mensagem: str) -> None:
    """Imprime uma linha de progresso com carimbo `HH:MM:SS` e `flush` imediato.

    @param mensagem Texto em inglês a exibir no console.
    @return None
    """
    print(f"[{time.strftime('%H:%M:%S')}] {mensagem}", flush=True)


def elevar_memlock_se_posix() -> None:
    """Eleva `RLIMIT_MEMLOCK` ao máximo permitido no Linux antes de iniciar residentes/servidores filhos.

    @return None
    @llmdoc No Windows é um no-op seguro; no Linux tenta `RLIM_INFINITY` quando `uid == 0` e `(hard, hard)` nos demais.
    """
    if eh_windows():
        return
    with contextlib.suppress(ImportError, OSError, ValueError):
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        if soft == resource.RLIM_INFINITY:
            return
        candidatos = (
            [(resource.RLIM_INFINITY, resource.RLIM_INFINITY), (hard, hard)]
            if hasattr(os, "geteuid") and os.geteuid() == 0
            else [(hard, hard)]
        )
        for alvo in candidatos:
            if alvo[0] == soft:
                continue
            with contextlib.suppress(OSError, ValueError):
                resource.setrlimit(resource.RLIMIT_MEMLOCK, alvo)
                break


def localizar_python_ambiente(raiz_napkin: Path) -> Path:
    """Localiza o interpretador Python do `.venv` da instalação NAPKIN em Windows ou Linux.

    @param raiz_napkin Raiz do repositório/instalação NAPKIN.
    @return Path Caminho do executável Python (fallback em `sys.executable`).
    """
    candidato = (
        raiz_napkin / ".venv" / "Scripts" / "python.exe"
        if eh_windows()
        else raiz_napkin / ".venv" / "bin" / "python"
    )
    return candidato if candidato.is_file() else Path(sys.executable)


def resolver_pasta_pesos(raiz_napkin: Path, pasta_cli: str | None) -> Path:
    """Resolve o diretório raiz dos checkpoints (`--weights-dir`, `NAPKIN_WEIGHTS_DIR` ou pasta padrão da instalação).

    @param raiz_napkin Raiz do repositório NAPKIN.
    @param pasta_cli Valor opcional informado em `--weights-dir`.
    @return Path Diretório raiz de pesos resolvido.
    @throws SystemExit Se o diretório resolvido não existir.
    """
    if pasta_cli:
        alvo = Path(pasta_cli).expanduser().resolve()
    elif os.environ.get("NAPKIN_WEIGHTS_DIR"):
        alvo = Path(os.environ["NAPKIN_WEIGHTS_DIR"]).expanduser().resolve()
    else:
        padrao = raiz_napkin / "weights"
        alternativa_win = Path(r"C:\weights")
        alvo = padrao if padrao.is_dir() else (alternativa_win if eh_windows() and alternativa_win.is_dir() else padrao)
    if not alvo.is_dir():
        raise SystemExit(
            f"Weights directory not found: {alvo} (pass --weights-dir <path> or set NAPKIN_WEIGHTS_DIR)"
        )
    return alvo


def descrever_sistema_operacional(relatorio_doctor: dict[str, Any] | None = None) -> str:
    """Monta a string descritiva real do sistema operacional, kernel/build, ROCm e driver/firmware da NPU.

    @param relatorio_doctor Payload opcional retornado por `napkin doctor --json` para extrair versões reais lidas do host.
    @return str Descrição em `en-US` compatível com `classificar_plataforma_json` de `grafico_readme.py`.
    """
    mapa_checks: dict[str, str] = {}
    if isinstance(relatorio_doctor, dict) and isinstance(relatorio_doctor.get("checks"), list):
        for item in relatorio_doctor["checks"]:
            if isinstance(item, dict) and item.get("name") and item.get("message"):
                mapa_checks[str(item["name"]).strip().upper()] = str(item["message"]).strip()

    if eh_windows():
        versao_win = platform.platform()
        partes_win = [versao_win]
        if mapa_checks.get("ROCM"):
            partes_win.append(f"ROCm {mapa_checks['ROCM']}")
        else:
            with contextlib.suppress(Exception):
                from napkin import rocm

                insts = rocm.instalacoes()
                if insts:
                    ver_r = rocm.versao_de(insts[0].raiz)
                    if ver_r:
                        partes_win.append(f"ROCm {ver_r}")
        if mapa_checks.get("NPU"):
            partes_win.append(f"NPU {mapa_checks['NPU']}")
        return f"Windows 11 ({', '.join(partes_win)})"

    distro = "Linux"
    arq_os = Path("/etc/os-release")
    if arq_os.is_file():
        for ln in arq_os.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.startswith("PRETTY_NAME="):
                distro = ln.split("=", 1)[1].strip().strip('"')
                break
    kernel = os.uname().release if hasattr(os, "uname") else platform.release()
    rocm_ver = f"ROCm {mapa_checks['ROCM']}" if mapa_checks.get("ROCM") else "ROCm"
    if rocm_ver == "ROCm":
        for cand_rocm in (Path("/opt/rocm/.info/version"), Path("/opt/rocm/.info/version-dev")):
            if cand_rocm.is_file():
                linhas_r = cand_rocm.read_text(encoding="ascii", errors="replace").strip().splitlines()
                if linhas_r and linhas_r[0].strip():
                    rocm_ver = f"ROCm {linhas_r[0].strip()}"
                    break
    npu_txt = "amdxdna"
    for arq_fw in sorted(Path("/sys/class/accel").glob("accel*/device/fw_version")):
        with contextlib.suppress(OSError):
            fw = arq_fw.read_text(encoding="ascii", errors="replace").strip()
            if fw:
                npu_txt = f"amdxdna fw {fw}"
                break
    return f"{distro} (kernel {kernel}, {rocm_ver}, {npu_txt})"


def descrever_hardware_documento(relatorio_doctor: dict[str, Any] | None, rotulo_watts: str) -> str:
    """Monta a descrição real de hardware (APU, RAM e carveout UMA) a partir do relatório de `napkin doctor --json`.

    @param relatorio_doctor Payload opcional de `napkin doctor --json`.
    @param rotulo_watts Rótulo de potência efetiva (ex.: `'93 W'` ou `'Max System Power'`).
    @return str String descritiva real do hardware medida na máquina.
    """
    nome_gpu = "AMD Ryzen AI APU"
    uma_txt = "Unified Host Memory Mode"
    ram_txt = ""
    if isinstance(relatorio_doctor, dict):
        if isinstance(relatorio_doctor.get("checks"), list):
            for item in relatorio_doctor["checks"]:
                if isinstance(item, dict) and str(item.get("name") or "").upper() == "GPU" and item.get("message"):
                    nome_gpu = str(item["message"]).split(";")[0].strip() or nome_gpu
                    break
        ram_gib = relatorio_doctor.get("ram_gib")
        if isinstance(ram_gib, (int, float)) and ram_gib > 0:
            ram_txt = f", {ram_gib:.0f} GB RAM"
        uma_gib = relatorio_doctor.get("uma_gib")
        if isinstance(uma_gib, (int, float)) and uma_gib > 0:
            uma_fmt = f"{uma_gib:.0f}" if abs(float(uma_gib) - round(float(uma_gib))) < 0.05 else f"{uma_gib:.1f}"
            uma_txt = f"UMA = {uma_fmt} GB Unified Host Memory Mode"
    return f"{nome_gpu}{ram_txt} ({uma_txt}), {rotulo_watts}"


def medir_uso_cpu_host_pct(janela_s: float = 1.0) -> float | None:
    """Mede a utilização agregada de CPU do host em porcentagem (`0.0..100.0`) ao longo de `janela_s`.

    @param janela_s Intervalo de amostragem em segundos.
    @return float | None Percentual de CPU ocupada no host, ou `None` quando os contadores do SO não puderem ser lidos.
    """
    if eh_windows() and hasattr(ctypes, "windll"):
        class _FiletimeWin(ctypes.Structure):
            _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

        def _ler_win() -> tuple[int, int, int] | None:
            ocioso, krn, usr = _FiletimeWin(), _FiletimeWin(), _FiletimeWin()
            if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(ocioso), ctypes.byref(krn), ctypes.byref(usr)):
                return None
            conv = lambda ft: (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)
            return conv(ocioso), conv(krn), conv(usr)

        with contextlib.suppress(Exception):
            am0 = _ler_win()
            if am0 is None:
                return None
            time.sleep(max(0.05, janela_s))
            am1 = _ler_win()
            if am1 is None:
                return None
            di = max(0, am1[0] - am0[0])
            dt = max(1, (am1[1] - am0[1]) + (am1[2] - am0[2]))
            return round(max(0.0, min(100.0, 100.0 * (1.0 - (di / dt)))), 1)
        return None

    arq_stat = Path("/proc/stat")
    if arq_stat.is_file():
        def _ler_lnx() -> tuple[int, int]:
            prim = arq_stat.read_text(encoding="ascii").splitlines()[0].split()
            vals = [int(x) for x in prim[1:]]
            ocioso = vals[3] + (vals[4] if len(vals) > 4 else 0)
            return ocioso, sum(vals)

        with contextlib.suppress(OSError, ValueError, IndexError):
            i0, t0 = _ler_lnx()
            time.sleep(max(0.05, janela_s))
            i1, t1 = _ler_lnx()
            di = max(0, i1 - i0)
            dt = max(1, t1 - t0)
            return round(max(0.0, min(100.0, 100.0 * (1.0 - (di / dt)))), 1)
    return None


def aguardar_cpu_ociosa(limiar_pct: float = 12.0, prazo_s: float = 60.0) -> float | None:
    """Aguarda a utilização de CPU do host cair para `<= limiar_pct` (até `prazo_s`) antes de iniciar uma medição.

    @param limiar_pct Teto desejado de ocupação de CPU em porcentagem (`12.0%` padrão).
    @param prazo_s Tempo máximo de espera em segundos (`60.0 s` padrão).
    @return float | None Última leitura de ocupação de CPU (`<= limiar_pct`), ou `None` se o SO não expuser contadores.
    @throws RuntimeError Se a CPU do host permanecer `> limiar_pct` após `prazo_s`.
    """
    t0 = time.monotonic()
    ultimo = medir_uso_cpu_host_pct(1.0)
    if ultimo is None:
        ram_gib = ler_ram_livre_host_bytes() / GIB
        registrar_log(f"  [cpu-guard] Warning: host CPU utilization counter unavailable; free RAM={ram_gib:.2f} GiB")
        return None
    while ultimo > limiar_pct and (time.monotonic() - t0) < prazo_s:
        registrar_log(f"  [cpu-guard] Host CPU={ultimo:.1f}% (> {limiar_pct:.1f}%); waiting to settle...")
        time.sleep(2.0)
        novo = medir_uso_cpu_host_pct(1.0)
        if novo is None:
            break
        ultimo = novo
    if ultimo > limiar_pct:
        raise RuntimeError(
            f"Host CPU remained busy at {ultimo:.1f}% (> {limiar_pct:.1f}%) after {prazo_s:.0f}s. "
            "Close background workloads before benchmarking or raise --max-idle-cpu-pct."
        )
    ram_gib = ler_ram_livre_host_bytes() / GIB
    registrar_log(f"  [cpu-guard] Host ready: CPU={ultimo:.1f}%, free RAM={ram_gib:.2f} GiB")
    return ultimo


def ler_ram_livre_host_bytes() -> int:
    """Lê a memória RAM disponível no host em bytes (`ullAvailPhys` no Windows, `MemAvailable` no Linux).

    @return int Bytes livres/disponíveis na RAM do sistema (`0` quando indisponível).
    """
    if eh_windows() and hasattr(ctypes, "windll"):
        class _MemoryStatusExWin(ctypes.Structure):
            _fields_ = [
                ("dwLength", wintypes.DWORD),
                ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        st = _MemoryStatusExWin()
        st.dwLength = ctypes.sizeof(st)
        with contextlib.suppress(Exception):
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return int(st.ullAvailPhys)
        return 0

    arq_mem = Path("/proc/meminfo")
    if arq_mem.is_file():
        with contextlib.suppress(OSError, ValueError, IndexError):
            for linha in arq_mem.read_text(encoding="ascii").splitlines():
                if linha.startswith("MemAvailable:"):
                    return int(linha.split()[1]) * 1024
    return 0


def ler_fclk_atual_linux() -> str | None:
    """Lê o modo DPM e o clock ativo do Data Fabric (`pp_dpm_fclk`) no sysfs Linux, se disponível.

    @return str | None Resumo `dpm=<modo>, active=<clock>`, ou `None` fora do Linux / sem sysfs `amdgpu`.
    """
    if eh_windows():
        return None
    for p in sorted(Path("/sys/class/drm").glob("card*/device/pp_dpm_fclk")):
        with contextlib.suppress(OSError):
            dpm = (p.parent / "power_dpm_force_performance_level").read_text(encoding="ascii").strip()
            ativos = [ln.strip() for ln in p.read_text(encoding="ascii").splitlines() if "*" in ln]
            return f"dpm={dpm}, active={','.join(ativos) or 'none'}"
    return None


def coletar_memoria_residente(pid_residente: int | None = None) -> dict[str, Any]:
    """Captura o retrato de memória do `napkin-resident` e do host em Windows 11 ou Linux Nativo.

    @param pid_residente PID opcional do `napkin-resident` ativo.
    @return dict[str, Any] Contadores de memória dedicada (`UMA`/`Segment 0`), compartilhada (`GTT`/`Segment 3`),
            `working_set_gib`/`rss_gib` e `free_ram_gib`.
    """
    ram_livre_gib = round(ler_ram_livre_host_bytes() / GIB, 3)
    if eh_windows():
        filtro_pid = (
            f"$p = Get-Process -Id {int(pid_residente)} -ErrorAction SilentlyContinue; "
            if pid_residente
            else "$procs = @(Get-Process napkin-resident -ErrorAction SilentlyContinue); $p = if ($procs.Count -gt 0) { $procs[0] } else { $null }; "
        )
        script_ps = (
            "$ErrorActionPreference='SilentlyContinue'; "
            + filtro_pid
            + "if (-not $p) { [PSCustomObject]@{alive=$false} | ConvertTo-Json -Compress; exit 0 }; "
            "$id = $p.Id; $ded = 0; $shr = 0; $tot = 0; "
            "try { $ded = ((Get-Counter \"\\GPU Process Memory(pid_${id}_*)\\Dedicated Usage\").CounterSamples | Measure-Object CookedValue -Sum).Sum } catch {}; "
            "try { $shr = ((Get-Counter \"\\GPU Process Memory(pid_${id}_*)\\Shared Usage\").CounterSamples | Measure-Object CookedValue -Sum).Sum } catch {}; "
            "try { $tot = ((Get-Counter \"\\GPU Process Memory(pid_${id}_*)\\Total Committed\").CounterSamples | Measure-Object CookedValue -Sum).Sum } catch {}; "
            "[PSCustomObject]@{ "
            "  alive=$true; pid=$id; "
            "  working_set_gib=[math]::Round($p.WorkingSet64 / 1GB, 3); "
            "  private_gib=[math]::Round($p.PrivateMemorySize64 / 1GB, 3); "
            "  gpu_dedicated_mib=[math]::Round($ded / 1MB, 1); "
            "  gpu_shared_gib=[math]::Round($shr / 1GB, 3); "
            "  gpu_total_committed_gib=[math]::Round($tot / 1GB, 3) "
            "} | ConvertTo-Json -Compress"
        )
        dados_w: dict[str, Any] = {"alive": False}
        with contextlib.suppress(OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
            res = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", script_ps],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=20.0,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                dados_w = json.loads(res.stdout.strip())
        dados_w["free_ram_gib"] = ram_livre_gib
        return dados_w

    dados_l: dict[str, Any] = {"alive": False, "free_ram_gib": ram_livre_gib}
    if pid_residente is not None:
        arq_status = Path(f"/proc/{int(pid_residente)}/status")
        if arq_status.is_file():
            dados_l["alive"] = True
            dados_l["pid"] = int(pid_residente)
            with contextlib.suppress(OSError, ValueError, IndexError):
                for ln in arq_status.read_text(encoding="ascii", errors="replace").splitlines():
                    if ln.startswith("VmRSS:"):
                        dados_l["working_set_gib"] = round((int(ln.split()[1]) * 1024) / GIB, 3)
                        break
    cap_apu = energia._localizar_power1_cap_linux()
    pasta_dev = cap_apu.parents[2] if cap_apu is not None and len(cap_apu.parents) >= 3 else None
    if pasta_dev is None:
        cands_dev = sorted(Path("/sys/class/drm").glob("card*/device"))
        pasta_dev = cands_dev[0] if cands_dev else None
    if pasta_dev is not None:
        arq_vram = pasta_dev / "mem_info_vram_used"
        arq_gtt = pasta_dev / "mem_info_gtt_used"
        with contextlib.suppress(OSError, ValueError):
            if arq_vram.is_file():
                dados_l["gpu_dedicated_mib"] = round(int(arq_vram.read_text(encoding="ascii").strip()) / MIB, 1)
        with contextlib.suppress(OSError, ValueError):
            if arq_gtt.is_file():
                dados_l["gpu_shared_gib"] = round(int(arq_gtt.read_text(encoding="ascii").strip()) / GIB, 3)
    return dados_l


class MonitorTelemetriaHost:
    """Amostra potência (`W`) e temperatura (`°C`) do SoC a `2 Hz` em Windows (`ADL2`) ou Linux (`amdgpu`/`RAPL`).

    @llmdoc Roda em thread daemon leve (`0.5 s` de intervalo), grava CSV contínuo e calcula médias/picos por etapa.
    """

    def __init__(self, caminho_csv: Path) -> None:
        """Inicializa os sensores disponíveis no SO atual e prepara o CSV de saída.

        @param caminho_csv Caminho do arquivo `telemetry_watts_temp.csv`.
        @return None
        """
        self.caminho_csv = caminho_csv
        self._parar = threading.Event()
        self._trava = threading.Lock()
        self._etapa = "idle"
        self._amostras: list[tuple[float, str, float | None, float | None]] = []
        self._arq_power_amdgpu: Path | None = None
        self._arq_rapl: Path | None = None
        self._arqs_temp_lnx: list[Path] = []
        if not eh_windows():
            cap = energia._localizar_power1_cap_linux()
            if cap is not None:
                for nome_p in ("power1_average", "power1_input"):
                    cand = cap.with_name(nome_p)
                    if cand.is_file():
                        self._arq_power_amdgpu = cand
                        break
            cand_rapl = Path("/sys/class/powercap/intel-rapl:0/energy_uj")
            if cand_rapl.is_file():
                self._arq_rapl = cand_rapl
            for p in sorted(Path("/sys/class/hwmon").glob("hwmon*/temp*_input")):
                with contextlib.suppress(OSError):
                    nome_hw = (p.parent / "name").read_text(encoding="ascii", errors="replace").strip().lower()
                    if nome_hw in ("amdgpu", "k10temp", "acpitz"):
                        self._arqs_temp_lnx.append(p)
        self._fio = threading.Thread(target=self._executar_laco, daemon=True)

    def definir_etapa(self, etapa: str) -> None:
        """Atualiza o rótulo da etapa atual associado às próximas amostras.

        @param etapa Nome curto da etapa (ex.: `'qwen4-35b-a3b (fast):long'`).
        @return None
        """
        with self._trava:
            self._etapa = etapa

    def iniciar(self) -> None:
        """Cria o diretório do CSV e inicia a thread de amostragem a `2 Hz`.

        @return None
        """
        self.caminho_csv.parent.mkdir(parents=True, exist_ok=True)
        self._fio.start()

    def encerrar(self) -> None:
        """Sinaliza parada e aguarda o fechamento limpo da thread e do CSV.

        @return None
        """
        self._parar.set()
        self._fio.join(timeout=3.0)

    def _ler_sensores_linux(self, ultimo_uj: int | None, ultimo_t: float | None, agora: float) -> tuple[float | None, float | None, int | None, float | None]:
        """Lê Watts (`amdgpu` ou `RAPL`) e temperatura máxima (`°C`) no sysfs Linux.

        @param ultimo_uj Último contador acumulado de energia `RAPL` em microjoules.
        @param ultimo_t Carimbo monotônico da leitura anterior.
        @param agora Carimbo monotônico atual.
        @return tuple `(watts, max_temp_c, novo_uj, novo_t)`.
        """
        watts: float | None = None
        if self._arq_power_amdgpu is not None:
            with contextlib.suppress(OSError, ValueError):
                uw = int(self._arq_power_amdgpu.read_text(encoding="ascii").strip())
                if uw > 0:
                    watts = round(uw / 1_000_000.0, 2)
        if self._arq_rapl is not None:
            with contextlib.suppress(OSError, ValueError):
                uj = int(self._arq_rapl.read_text(encoding="ascii").strip())
                if watts is None and ultimo_uj is not None and ultimo_t is not None and agora > ultimo_t and uj >= ultimo_uj:
                    watts = round((uj - ultimo_uj) / 1_000_000.0 / (agora - ultimo_t), 2)
                ultimo_uj, ultimo_t = uj, agora
        temps: list[float] = []
        for arq_t in self._arqs_temp_lnx:
            with contextlib.suppress(OSError, ValueError):
                mc = int(arq_t.read_text(encoding="ascii").strip())
                if 5_000 <= mc <= 130_000:
                    temps.append(mc / 1000.0)
        temp_c = round(max(temps), 1) if temps else None
        return watts, temp_c, ultimo_uj, ultimo_t

    def _executar_laco(self) -> None:
        """Laço da thread daemon de telemetria (`2 Hz`), compatível com `TermometroADL` no Windows e sysfs no Linux.

        @return None
        """
        termometro_win = None
        if eh_windows():
            try:
                from napkin.server.metricas import sistema

                termometro_win = sistema.TermometroADL()
            except Exception as erro_adl:
                with contextlib.suppress(OSError, ValueError):
                    print(
                        f"napkin: notice: Windows ADL2 power/temperature telemetry unavailable ({erro_adl}); "
                        "continuing without 2 Hz sensor samples.",
                        file=sys.stderr,
                        flush=True,
                    )

        ultimo_uj: int | None = None
        ultimo_t: float | None = None
        try:
            with open(self.caminho_csv, "w", encoding="utf-8", newline="") as fh:
                escritor = csv.writer(fh)
                escritor.writerow(["timestamp", "stage", "soc_watts", "max_temp_c"])
                while not self._parar.is_set():
                    agora = time.monotonic()
                    watts: float | None = None
                    temp_c: float | None = None
                    if termometro_win is not None:
                        with contextlib.suppress(Exception):
                            amostra = termometro_win.amostrar()
                            if isinstance(amostra, dict):
                                pot_w = amostra.get("power_w")
                                tmp_c = amostra.get("gpu_temp_c")
                                if isinstance(pot_w, (int, float)) and pot_w > 0:
                                    watts = round(float(pot_w), 2)
                                if isinstance(tmp_c, (int, float)) and tmp_c > 0:
                                    temp_c = round(float(tmp_c), 1)
                    elif not eh_windows():
                        watts, temp_c, ultimo_uj, ultimo_t = self._ler_sensores_linux(ultimo_uj, ultimo_t, agora)
                    with self._trava:
                        etapa = self._etapa
                        self._amostras.append((agora, etapa, watts, temp_c))
                    escritor.writerow([time.strftime("%Y-%m-%dT%H:%M:%S"), etapa, watts or "", temp_c or ""])
                    fh.flush()
                    self._parar.wait(0.5)
        finally:
            if termometro_win is not None:
                with contextlib.suppress(Exception):
                    termometro_win.encerrar()

    def resumir_intervalo(self, t_ini: float, t_fim: float) -> dict[str, Any]:
        """Resume as amostras colhidas entre `t_ini` e `t_fim` (`avg_watts`, `median_watts`, `max_temp_c`).

        @param t_ini Instante inicial (`time.monotonic()`).
        @param t_fim Instante final (`time.monotonic()`).
        @return dict[str, Any] Estatísticas agregadas do intervalo.
        """
        with self._trava:
            recorte = [a for a in self._amostras if t_ini <= a[0] <= t_fim]
        watts_validos = [float(a[2]) for a in recorte if a[2] is not None and a[2] > 0]
        temps_validas = [float(a[3]) for a in recorte if a[3] is not None]
        return {
            "samples": len(recorte),
            "avg_watts": round(statistics.mean(watts_validos), 1) if watts_validos else None,
            "median_watts": round(statistics.median(watts_validos), 1) if watts_validos else None,
            "max_temp_c": round(max(temps_validas), 1) if temps_validas else None,
        }


def carregar_tokenizador_modelo(raiz_napkin: Path, modelo_id: str, pasta_pesos: Path):
    """Carrega o codificador/decodificador exato do modelo (`TokenizadorGlimmer15`, `Tekken` ou `tokenizers`).

    @param raiz_napkin Raiz do repositório NAPKIN.
    @param modelo_id Identificador do catálogo.
    @param pasta_pesos Diretório de pesos do modelo.
    @return tuple Par `(encode_fn, decode_fn)`.
    """
    if str(raiz_napkin) not in sys.path:
        sys.path.insert(0, str(raiz_napkin))
    if modelo_id == "muse-glimmer-1.5":
        from napkin.tokenizer_glimmer15 import TokenizadorGlimmer15

        tok = TokenizadorGlimmer15(pasta_pesos)
        return tok.encode, tok.decode
    if (pasta_pesos / "tekken.json").is_file():
        from napkin.server.motor.tokenizador_tekken import TokenizadorTekken

        tok = TokenizadorTekken(pasta_pesos / "tekken.json")
        return tok.encode, tok.decode
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(pasta_pesos / "tokenizer.json"))
    return (lambda s: tok.encode(s, add_special_tokens=False).ids), tok.decode


def construir_recortes_contextos_longos(
    ids_corpus: list[int],
    decodificar_fn,
    contextos: tuple[int, ...],
) -> list[tuple[int, str]]:
    """Monta um recorte distinto do corpus científico para cada tamanho em `contextos` (`4k..32k` ou `4k..8k`).

    @param ids_corpus Lista completa de token IDs do corpus científico.
    @param decodificar_fn Função `decode(list[int]) -> str` do tokenizador do modelo.
    @param contextos Sequência ordenada de comprimentos nominais de prompt.
    @return list[tuple[int, str]] Lista de pares `(contexto_nominal, texto_prompt)`.
    @llmdoc Os mesmos textos construídos aqui são usados tanto na prévia Engram (`max_tokens=1`, `cache_prompt=false`)
            quanto na medição oficial (`max_tokens=256`, `cache_prompt=false`), aquecendo exatamente as páginas `4 KiB`
            consultadas pela medição sem nenhum hit no cache KV.
    """
    recortes: list[tuple[int, str]] = []
    cursor = 0
    for tam in contextos:
        corpo_tokens = max(64, tam - 70)
        inicio = cursor if (cursor + corpo_tokens) <= len(ids_corpus) else max(0, len(ids_corpus) - corpo_tokens)
        prompt = f"Document benchmark-{tam}.\n" + decodificar_fn(ids_corpus[inicio : inicio + corpo_tokens]) + SUFIXO_CONTINUACAO_LONGA
        recortes.append((tam, prompt))
        cursor = inicio + corpo_tokens
    return recortes


def enviar_pedido_http(
    base_url: str,
    api_model: str,
    texto: str,
    max_tokens: int,
    *,
    cache_prompt: bool = False,
) -> dict[str, Any]:
    """Executa uma requisição streaming SSE em `/v1/chat/completions` (`T=0`, `thinking=False`, `cache_prompt=False`).

    @param base_url URL base `http://127.0.0.1:<porta>/v1`.
    @param api_model Identificador do modelo retornado por `/v1/models`.
    @param texto Conteúdo da mensagem do usuário.
    @param max_tokens Limite máximo de tokens de saída (`1` na prévia Engram, `256` nas medições oficiais).
    @param cache_prompt Quando `False` (padrão), força leitura integral do prompt (`cached_tokens == 0`).
    @return dict[str, Any] Métricas medidas (`prompt_tokens`, `cached_tokens`, `output_tokens`, `ttft_s`,
            `prefill_tok_s`, `decode_tok_s`, `start`, `end`).
    """
    corpo = {
        "model": api_model,
        "messages": [{"role": "user", "content": texto}],
        "max_tokens": int(max_tokens),
        "temperature": 0,
        "cache_prompt": bool(cache_prompt),
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        json.dumps(corpo).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    primeiro: float | None = None
    ultimo: float | None = None
    uso: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=1200) as resp:
        for linha in resp:
            if not linha.startswith(b"data: ") or linha.strip() == b"data: [DONE]":
                continue
            ev = json.loads(linha[6:])
            uso = ev.get("usage") or uso
            if ev.get("choices"):
                delta = ev["choices"][0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content") or delta.get("thinking"):
                    agora = time.perf_counter()
                    if primeiro is None:
                        primeiro = agora
                    ultimo = agora
    t_fim = time.perf_counter()
    primeiro = primeiro or t_fim
    ultimo = ultimo or primeiro
    n = int(uso["completion_tokens"])
    p = uso['prompt_tokens']
    detalhes = uso.get('prompt_tokens_details')
    cached = detalhes.get('cached_tokens') if isinstance(detalhes, dict) else None
    if type(p) is not int or p <= 0 or type(cached) is not int or not 0 <= cached < p:
        raise RuntimeError(f'Invalid prefill count: prompt_tokens={p!r}, cached_tokens={cached!r}')
    if not cache_prompt and cached:
        raise RuntimeError(f'Uncached benchmark request reused {cached} prompt tokens')
    ttft = max(1e-6, primeiro - t0)
    dec_t = max(1e-6, ultimo - primeiro)
    return {
        "prompt_tokens": p,
        "cached_tokens": cached,
        "output_tokens": n,
        "ttft_s": round(ttft, 4),
        "prefill_tok_s": round((p - cached) / ttft, 1),
        "decode_tok_s": round((n - 1) / dec_t, 1) if n > 1 and ultimo > primeiro else 0.0,
        "start": t0,
        "end": t_fim,
    }


def executar_lote_b4(base_url: str, api_model: str, textos: list[str], *, max_tokens: int = MAX_TOKENS_DECODE) -> dict[str, Any]:
    """Dispara 4 requisições HTTP concorrentes simultâneas (`B = 4`) e calcula a vazão agregada total e por vaga.

    @param base_url URL base `http://127.0.0.1:<porta>/v1`.
    @param api_model Identificador do modelo retornado por `/v1/models`.
    @param textos Lista com os 4 prompts simultâneos.
    @param max_tokens Limite de tokens gerados por vaga (`256` padrão).
    @return dict[str, Any] Resultado agregado (`output_tokens`, `seconds`, `total_tok_s`, `per_slot_tok_s`).
    @throws RuntimeError Se qualquer uma das 4 requisições concorrentes falhar.
    """
    feitos: list[dict[str, Any] | None] = [None] * len(textos)
    erros: list[BaseException] = []

    def _fazer(idx: int, txt: str) -> None:
        try:
            feitos[idx] = enviar_pedido_http(base_url, api_model, txt, max_tokens, cache_prompt=False)
        except BaseException as exc:
            erros.append(exc)

    fios = [threading.Thread(target=_fazer, args=(i, t)) for i, t in enumerate(textos)]
    for f in fios:
        f.start()
    for f in fios:
        f.join()
    if erros:
        raise RuntimeError(f"B=4 concurrent request failed: {erros[0]}")
    validos = [r for r in feitos if r is not None]
    dur = max(r["end"] for r in validos) - min(r["start"] for r in validos)
    total = sum(int(r["output_tokens"]) for r in validos)
    return {
        "output_tokens": total,
        "prompt_tokens_per_slot": [r['prompt_tokens'] for r in validos],
        "cached_tokens_per_slot": [r['cached_tokens'] for r in validos],
        "seconds": round(dur, 3),
        "total_tok_s": round(total / max(1e-6, dur), 1),
        "per_slot_tok_s": round((total / max(1e-6, dur)) / max(1, len(validos)), 1),
    }


class ServidorHttpNapkin:
    """Gerenciador de contexto multiplataforma que inicia e encerra `napkin serve` sobre o residente já carregado.

    @llmdoc Usa `SIGTERM` no POSIX e `terminate()` no Windows, preservando `napkin-resident` vivo entre `1x65k` e `4x65k`.
    """

    def __init__(
        self,
        raiz_napkin: Path,
        pesos_raiz: Path,
        modelo_id: str,
        vagas: int,
        contexto: int,
        porta: int,
        kv_cache: str | None,
        log_arq: Path,
    ) -> None:
        """Configura os parâmetros do processo `napkin serve`.

        @param raiz_napkin Raiz do repositório/instalação NAPKIN.
        @param pesos_raiz Pasta raiz dos checkpoints.
        @param modelo_id Identificador do modelo.
        @param vagas Quantidade de vagas simultâneas (`1` ou `4`).
        @param contexto Comprimento de contexto por vaga (`65536`).
        @param porta Porta HTTP local (`8397` padrão).
        @param kv_cache Formato opcional de cache KV (`'fp8'` ou `None`).
        @param log_arq Caminho do arquivo de log do servidor HTTP.
        @return None
        """
        self.raiz_napkin = raiz_napkin
        self.pesos_raiz = pesos_raiz
        self.modelo_id = modelo_id
        self.vagas = vagas
        self.contexto = contexto
        self.porta = porta
        self.kv_cache = kv_cache
        self.log_arq = log_arq
        self.base_url = f"http://127.0.0.1:{porta}/v1"
        self.proc: subprocess.Popen[str] | None = None
        self._fh: Any = None
        self.api_id = ""
        self.tempo_abertura_s = 0.0

    def __enter__(self) -> "ServidorHttpNapkin":
        """Sobe `napkin serve` e aguarda `/v1/models` responder `200 OK` (até `300 s`).

        @return ServidorHttpNapkin Instância pronta com `api_id` e `tempo_abertura_s` preenchidos.
        @throws RuntimeError Se o subprocesso encerrar prematuramente.
        @throws TimeoutError Se `/v1/models` não ficar pronto dentro de `300 s`.
        """
        py = localizar_python_ambiente(self.raiz_napkin)
        cmd = [
            str(py),
            "-u",
            "-m",
            "napkin",
            "serve",
            "--model",
            self.modelo_id,
            "--slots",
            str(self.vagas),
            "--context",
            str(self.contexto),
            "--port",
            str(self.porta),
        ]
        if self.kv_cache:
            cmd.extend(["--kv-cache", self.kv_cache])
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["NAPKIN_WEIGHTS_DIR"] = str(self.pesos_raiz)
        env["NAPKIN_PREAQUECER_TABELA_ENGRAM"] = "0"
        self.log_arq.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.log_arq, "w", encoding="utf-8")
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(self.raiz_napkin),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=self._fh,
            stderr=subprocess.STDOUT,
            text=True,
        )
        prazo = time.monotonic() + 300.0
        while time.monotonic() < prazo:
            if self.proc.poll() is not None:
                self._fechar_arquivo_log()
                cauda = self.log_arq.read_text(encoding="utf-8", errors="replace")[-2000:]
                raise RuntimeError(f"napkin serve failed ({self.modelo_id} {self.vagas}x{self.contexto}):\n{cauda}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/models", timeout=3.0) as r:
                    if r.status == 200:
                        dados = json.loads(r.read().decode("utf-8"))
                        if dados.get("data"):
                            self.api_id = str(dados["data"][0]["id"])
                            self.tempo_abertura_s = round(time.perf_counter() - t0, 2)
                            return self
            except Exception:
                time.sleep(0.4)
        self.fechar()
        raise TimeoutError(f"Timeout waiting for napkin serve ({self.modelo_id} {self.vagas}x{self.contexto})")

    def _fechar_arquivo_log(self) -> None:
        """Fecha o descritor do arquivo de log caso esteja aberto.

        @return None
        """
        if self._fh is not None:
            with contextlib.suppress(Exception):
                self._fh.close()
            self._fh = None

    def fechar(self) -> None:
        """Encerra o processo `napkin serve` sem descarregar o `napkin-resident` subjacente.

        @return None
        """
        if self.proc is not None and self.proc.poll() is None:
            try:
                if eh_windows():
                    self.proc.terminate()
                else:
                    self.proc.send_signal(signal.SIGTERM)
                self.proc.wait(timeout=30.0)
            except Exception:
                with contextlib.suppress(Exception):
                    self.proc.kill()
                    self.proc.wait(timeout=10.0)
        self._fechar_arquivo_log()
        time.sleep(1.5)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Garante o fechamento do servidor HTTP ao sair do bloco `with`.

        @return None
        """
        self.fechar()


def parar_residente(raiz_napkin: Path, pesos_raiz: Path) -> None:
    """Executa `napkin resident --stop` para garantir ausência de residentes antes/depois de cada carga.

    @param raiz_napkin Raiz do repositório/instalação NAPKIN.
    @param pesos_raiz Pasta raiz dos checkpoints.
    @return None
    """
    py = localizar_python_ambiente(raiz_napkin)
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["NAPKIN_WEIGHTS_DIR"] = str(pesos_raiz)
    subprocess.run(
        [str(py), "-m", "napkin", "resident", "--stop"],
        cwd=str(raiz_napkin),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )


def validar_doctor_pre_voo(raiz_napkin: Path, pesos_raiz: Path) -> dict[str, Any]:
    """Executa `napkin doctor --json` antes de iniciar a bateria e exige máquina pronta com Memória Unificada ativa.

    @param raiz_napkin Raiz do repositório/instalação NAPKIN.
    @param pesos_raiz Pasta raiz dos checkpoints.
    @return dict[str, Any] Payload JSON retornado por `napkin doctor --json`.
    @throws SystemExit Se `napkin doctor --json` reportar falha ou `unified_memory_ok == False`.
    """
    py = localizar_python_ambiente(raiz_napkin)
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["NAPKIN_WEIGHTS_DIR"] = str(pesos_raiz)
    res = subprocess.run(
        [str(py), "-m", "napkin", "doctor", "--json"],
        cwd=str(raiz_napkin),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        relatorio = json.loads(res.stdout) if res.stdout.strip() else {}
    except json.JSONDecodeError as erro:
        raise SystemExit(f"napkin doctor --json returned invalid JSON: {erro}\n{res.stderr}") from None
    if not relatorio.get("ok") or not relatorio.get("unified_memory_ok", True):
        remediacao = relatorio.get("remediation") or res.stderr.strip() or res.stdout.strip()
        raise SystemExit(f"Pre-flight 'napkin doctor --json' failed:\n{remediacao}")
    return relatorio


def encerrar_residente_em_carga_se_orfao(pasta_pesos: Path) -> None:
    """Encerra eventual `napkin-resident` ainda em carga de `pasta_pesos` antes da gravação de `dados/residente/<id>.json`.

    @param pasta_pesos Diretório de pesos do modelo cuja carga foi interrompida.
    @return None
    @llmdoc Usa `residente.processo_posix_com_pesos` no Linux e busca por `CommandLine` em `Win32_Process` no Windows,
            impedindo que `SIGTERM`/`SIGHUP` durante a carga deixe um daemon `napkin-resident` órfão na GPU (A4).
    """
    if not eh_windows():
        with contextlib.suppress(Exception):
            from napkin import residente as mod_res

            pid_orfao = mod_res.processo_posix_com_pesos(pasta_pesos)
            if isinstance(pid_orfao, int) and pid_orfao > 1:
                with contextlib.suppress(OSError):
                    os.kill(pid_orfao, signal.SIGTERM)
                for _ in range(20):
                    if mod_res.processo_posix_com_pesos(pasta_pesos) != pid_orfao:
                        break
                    time.sleep(0.25)
                if mod_res.processo_posix_com_pesos(pasta_pesos) == pid_orfao:
                    with contextlib.suppress(OSError):
                        os.kill(pid_orfao, signal.SIGKILL)
        return

    alvo_str = str(pasta_pesos.resolve()).replace("'", "''")
    script_ps = (
        "$ErrorActionPreference='SilentlyContinue'; "
        f"$alvo = '{alvo_str}'; "
        "Get-CimInstance Win32_Process -Filter \"Name='napkin-resident.exe'\" | "
        "Where-Object { $_.CommandLine -and $_.CommandLine.IndexOf($alvo, [System.StringComparison]::OrdinalIgnoreCase) -ge 0 } | "
        "ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"
    )
    with contextlib.suppress(OSError, subprocess.TimeoutExpired):
        subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script_ps],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )


def iniciar_residente_seguro(
    cmd_res: list[str],
    raiz_napkin: Path,
    pesos_raiz: Path,
    pasta_pesos_modelo: Path,
    env_res: dict[str, str],
) -> None:
    """Inicia `napkin resident` aguardando limpeza cooperativa em interrupções sem deixar processo órfão na GPU.

    @param cmd_res Linha de comando de `napkin resident --model <id> [--fast]`.
    @param raiz_napkin Raiz do repositório/instalação NAPKIN.
    @param pesos_raiz Pasta raiz dos checkpoints.
    @param pasta_pesos_modelo Pasta `weights/<modelo_id>` para varredura de órfãos caso interrompido na carga.
    @param env_res Ambiente do subprocesso (`NAPKIN_PREAQUECER_TABELA_ENGRAM=0`).
    @return None
    @throws subprocess.CalledProcessError Se `napkin resident` retornar código não-zero.
    """
    proc = subprocess.Popen(
        cmd_res,
        cwd=str(raiz_napkin),
        env=env_res,
        stdin=subprocess.DEVNULL,
    )
    try:
        rc = proc.wait()
    except BaseException:
        if proc.poll() is None:
            with contextlib.suppress(Exception):
                if eh_windows():
                    proc.terminate()
                else:
                    proc.send_signal(signal.SIGINT)
                proc.wait(timeout=20.0)
            if proc.poll() is None:
                with contextlib.suppress(Exception):
                    proc.kill()
                    proc.wait(timeout=5.0)
        encerrar_residente_em_carga_se_orfao(pasta_pesos_modelo)
        parar_residente(raiz_napkin, pesos_raiz)
        raise
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd_res)


def conferir_residente_npu_ativa(raiz_napkin: Path, modelo_id: str) -> dict[str, Any]:
    """Lê `dados/residente/<id>.json` e exige que o residente tenha subido com NPU XDNA 2 ativa (`sem_npu == False`).

    @param raiz_napkin Raiz do repositório/instalação NAPKIN.
    @param modelo_id Identificador do modelo carregado.
    @return dict[str, Any] Metadados do residente (`npu_active`, `pid`, `resident_ready_s`, `fclk_state`).
    @throws RuntimeError Se o residente tiver subido em modo `--no-npu` (`sem_npu == True`).
    """
    arq = raiz_napkin / "dados" / "residente" / f"{modelo_id}.json"
    if not arq.is_file():
        arq = raiz_napkin / "dados" / "residente" / "compartilhado.json"
    dados = json.loads(arq.read_text(encoding="utf-8"))
    est = dados.get("estado") or {}
    sem_npu = bool(dados.get("sem_npu") or est.get("sem_npu") or (est.get("npu_xrt_disponivel") is False))
    if sem_npu:
        raise RuntimeError(
            f"ABORTED: resident for {modelo_id} started WITHOUT XDNA 2 NPU (sem_npu=True in {arq}). "
            "Official NAPKIN benchmarks require XDNA 2 NPU active."
        )
    ident = dados.get("identidade_servidor_controle")
    pid_r: int | None = None
    if isinstance(ident, dict) and isinstance(ident.get("PID"), int):
        pid_r = int(ident["PID"])
    elif isinstance(dados.get("PID"), int):
        pid_r = int(dados["PID"])
    return {
        "npu_active": True,
        "pid": pid_r,
        "fclk_state": ler_fclk_atual_linux(),
        "resident_ready_s": round(float(dados.get("pronto_s", 0.0)), 2),
    }


def planejar_cargas_execucao(
    modos: list[str],
    modelos: list[str],
    *,
    forcar_duplicar_glimmer: bool = False,
) -> list[tuple[str, str, list[str]]]:
    """Monta a agenda de cargas sem duplicação (`Muse Glimmer 1.5` roda 1 única vez e alimenta `fast` e `normal`).

    @param modos Lista ordenada de modos pedidos (`['fast', 'normal']` ou `['fast']`).
    @param modelos Lista ordenada de IDs de modelos a medir.
    @param forcar_duplicar_glimmer Quando `True`, desativa o reúso QAT `INT4` do `Muse Glimmer 1.5`.
    @return list[tuple[str, str, list[str]]] Lista de tuplas `(modelo_id, modo_execucao, modos_destino_json)`.
    """
    modos_limpos: list[str] = []
    for m in modos:
        ml = m.strip().lower()
        if ml not in ("fast", "normal"):
            raise SystemExit(f"Invalid mode {m!r} in --modes (expected 'fast', 'normal', or 'fast,normal')")
        if ml not in modos_limpos:
            modos_limpos.append(ml)
    if not modos_limpos:
        raise SystemExit("--modes requires at least one mode ('fast' or 'normal')")

    if not modelos:
        raise SystemExit('--models requires at least one model')
    agenda: list[tuple[str, str, list[str]]] = []
    for mid in modelos:
        if mid not in NOMES_PUBLICOS:
            raise SystemExit(f"Unknown model {mid!r} in --models (expected one of {list(NOMES_PUBLICOS)})")
        if (not forcar_duplicar_glimmer) and (mid in PESOS_UNICOS_ENTRE_MODOS) and len(modos_limpos) > 1:
            modo_exec = "fast" if "fast" in modos_limpos else modos_limpos[0]
            agenda.append((mid, modo_exec, list(modos_limpos)))
        else:
            for modo in modos_limpos:
                agenda.append((mid, modo, [modo]))
    return agenda


def kv_cache_para_sessao(modelo_id: str, vagas: int) -> str | None:
    """Devolve o formato oficial de cache KV para `B = 1` (`1x65536`) e `B = 4` (`4x65536`) de cada modelo.

    @param modelo_id Identificador do catálogo.
    @param vagas Número de vagas simultâneas (`1` ou `4`).
    @return str | None `'fp8'` quando o perfil oficial usa KV FP8, ou `None` (`bf16` padrão).
    """
    if modelo_id in ("mistral-5-nano", "muse-glimmer-1.5"):
        return "fp8"
    if vagas >= 4 and modelo_id == "qwen3.8-flash-next":
        return "fp8"
    return None


def contextos_para_modelo(modelo_id: str, pedidos: tuple[int, ...] | None) -> tuple[int, ...]:
    if pedidos is None:
        return CONTEXTOS_POR_MODELO[modelo_id]
    aceitos = tuple(c for c in pedidos if modelo_id != 'muse-glimmer-1.5' or c <= 8192)
    if not aceitos:
        raise SystemExit(f'No compatible --contexts for {modelo_id}: {pedidos} (Glimmer maximum: 8192)')
    return aceitos


def medir_carga_modelo(
    raiz_napkin: Path,
    pesos_raiz: Path,
    pasta_logs: Path,
    modelo_id: str,
    *,
    fast: bool,
    porta: int,
    contextos_override: tuple[int, ...] | None,
    limiar_cpu_ociosa_pct: float = 12.0,
    telemetria: MonitorTelemetriaHost,
) -> dict[str, Any]:
    """Executa uma carga completa de `(modelo_id, fast)` seguindo o mapa unificado sem duplicação.

    @param raiz_napkin Raiz do repositório/instalação NAPKIN.
    @param pesos_raiz Pasta raiz dos checkpoints.
    @param pasta_logs Pasta onde os logs do servidor HTTP serão gravados.
    @param modelo_id Identificador do catálogo.
    @param fast Verdadeiro para subir `napkin-resident` com `--fast`.
    @param porta Porta HTTP local.
    @param contextos_override Lista explícita opcional de tamanhos de contexto longo (`None` = mapa oficial por modelo).
    @param limiar_cpu_ociosa_pct Limite máximo de ocupação de CPU antes de carregar o residente (`12.0%` padrão).
    @param telemetria Monitor `2 Hz` de potência e temperatura do SoC.
    @return dict[str, Any] Bloco completo de medições do modelo compatível com `grafico_readme.py`.
    """
    py = localizar_python_ambiente(raiz_napkin)
    pasta_pesos = pesos_raiz / modelo_id
    corpus_arq = raiz_napkin / "benchmarks" / "corpus" / "public_domain_scientific_prose.txt"
    enc, dec = carregar_tokenizador_modelo(raiz_napkin, modelo_id, pasta_pesos)
    ids_corpus = list(enc(corpus_arq.read_text(encoding="utf-8")))

    contextos_modelo = contextos_para_modelo(modelo_id, contextos_override)
    recortes_longos = construir_recortes_contextos_longos(ids_corpus, dec, contextos_modelo)

    parar_residente(raiz_napkin, pesos_raiz)
    cpu_antes = aguardar_cpu_ociosa(limiar_pct=limiar_cpu_ociosa_pct)

    env_res = os.environ.copy()
    env_res["PYTHONUTF8"] = "1"
    env_res["NAPKIN_WEIGHTS_DIR"] = str(pesos_raiz)
    env_res["NAPKIN_PREAQUECER_TABELA_ENGRAM"] = "0"
    cmd_res = [str(py), "-m", "napkin", "resident", "--model", modelo_id]
    if fast:
        cmd_res.append("--fast")

    rotulo = f"{modelo_id} ({'fast' if fast else 'normal'})"
    registrar_log(f"=== Loading resident: {rotulo} (contexts={list(contextos_modelo)}, engram={TEM_ENGRAM[modelo_id]}) ===")
    telemetria.definir_etapa(f"{rotulo}:resident_load")
    t_res_ini = time.perf_counter()
    iniciar_residente_seguro(cmd_res, raiz_napkin, pesos_raiz, pasta_pesos, env_res)
    tempo_carga_s = round(time.perf_counter() - t_res_ini, 2)

    info_npu = conferir_residente_npu_ativa(raiz_napkin, modelo_id)
    pid_res = info_npu.get("pid")
    mem_residente = coletar_memoria_residente(pid_res)
    dados_mod: dict[str, Any] = {
        "npu_active": True,
        "fclk_state": info_npu["fclk_state"],
        "resident_ready_s": info_npu["resident_ready_s"] or tempo_carga_s,
        "host_cpu_before_pct": cpu_antes,
        "startup_s": {"resident_load_s": tempo_carga_s},
        "memory": {"resident_ready": mem_residente},
    }

    t_modelo_ini = time.monotonic()
    try:
        # 1) Sessão B = 1 (1 x 65,536 tokens)
        kv_b1 = kv_cache_para_sessao(modelo_id, 1)
        log_b1 = pasta_logs / f"{modelo_id}-{'fast' if fast else 'norm'}-1x65536.log"
        with ServidorHttpNapkin(raiz_napkin, pesos_raiz, modelo_id, 1, 65536, porta, kv_b1, log_b1) as srv1:
            dados_mod["startup_s"]["http_1x65536_s"] = srv1.tempo_abertura_s
            dados_mod["memory"]["session_1x65536"] = coletar_memoria_residente(pid_res)
            enviar_pedido_http(srv1.base_url, srv1.api_id, "Say hello in one short sentence.", 16, cache_prompt=False)

            if TEM_ENGRAM[modelo_id]:
                telemetria.definir_etapa(f"{rotulo}:engram_preview")
                for tam_p, prompt_p in recortes_longos:
                    r_prev = enviar_pedido_http(srv1.base_url, srv1.api_id, prompt_p, 1, cache_prompt=False)
                    registrar_log(
                        f"  [{rotulo} engram-preview] {tam_p:5d}: prompt={r_prev['prompt_tokens']} "
                        f"ttft={r_prev['ttft_s']:.3f}s (1-tok warmup)"
                    )
                dados_mod["engram_cache_state"] = "pages_warmed_by_1tok_preview"
            else:
                dados_mod["engram_cache_state"] = "no_disk_engram"

            telemetria.definir_etapa(f"{rotulo}:long_contexts")
            t_longos_ini = time.monotonic()
            lista_contextos: list[dict[str, Any]] = []
            for tam_c, prompt_c in recortes_longos:
                r_long = enviar_pedido_http(
                    srv1.base_url,
                    srv1.api_id,
                    prompt_c,
                    MAX_TOKENS_DECODE,
                    cache_prompt=False,
                )
                lista_contextos.append({"context": tam_c, **r_long})
                registrar_log(
                    f"  [{rotulo} long] {tam_c:5d}: prompt={r_long['prompt_tokens']} cached={r_long['cached_tokens']} "
                    f"prefill={r_long['prefill_tok_s']:.1f} tok/s | decode={r_long['decode_tok_s']:.1f} tok/s "
                    f"({r_long['output_tokens']} tok)"
                )
            t_longos_fim = time.monotonic()
            dados_mod["contexts"] = lista_contextos

            telemetria.definir_etapa(f"{rotulo}:short_b1")
            curtos_b1: dict[str, list[dict[str, Any]]] = {}
            for dominio, texto_curto in PROMPTS_CURTOS.items():
                r_b1 = enviar_pedido_http(
                    srv1.base_url,
                    srv1.api_id,
                    texto_curto,
                    MAX_TOKENS_DECODE,
                    cache_prompt=False,
                )
                curtos_b1[dominio] = [r_b1]
                registrar_log(f"  [{rotulo} B=1] {dominio:5s}: {r_b1['decode_tok_s']:.1f} tok/s ({r_b1['output_tokens']} tok)")
            dados_mod["short_prompts"] = curtos_b1

        # 2) Sessão B = 4 (4 x 65,536 tokens, reaproveitando o mesmo napkin-resident carregado)
        kv_b4 = kv_cache_para_sessao(modelo_id, 4)
        log_b4 = pasta_logs / f"{modelo_id}-{'fast' if fast else 'norm'}-4x65536.log"
        t_b4_ini = time.monotonic()
        with ServidorHttpNapkin(raiz_napkin, pesos_raiz, modelo_id, 4, 65536, porta, kv_b4, log_b4) as srv4:
            dados_mod["startup_s"]["http_4x65536_s"] = srv4.tempo_abertura_s
            dados_mod["memory"]["session_4x65536"] = coletar_memoria_residente(pid_res)
            enviar_pedido_http(srv4.base_url, srv4.api_id, "Say hello in one short sentence.", 16, cache_prompt=False)

            telemetria.definir_etapa(f"{rotulo}:b4")
            t_b4_ini = time.monotonic()
            por_dominio_b4: dict[str, list[dict[str, Any]]] = {}
            for dominio, texto_curto in PROMPTS_CURTOS.items():
                g_dom = executar_lote_b4(
                    srv4.base_url,
                    srv4.api_id,
                    [f"(Slot {idx})\n{texto_curto}" for idx in range(1, 5)],
                    max_tokens=MAX_TOKENS_DECODE,
                )
                por_dominio_b4[dominio] = [g_dom]
                registrar_log(
                    f"  [{rotulo} B=4] 4x {dominio:5s}: {g_dom['total_tok_s']:.1f} tok/s total "
                    f"({g_dom['per_slot_tok_s']:.1f}/slot)"
                )

            g_misto = executar_lote_b4(
                srv4.base_url,
                srv4.api_id,
                list(PROMPTS_CURTOS.values()),
                max_tokens=MAX_TOKENS_DECODE,
            )
            registrar_log(
                f"  [{rotulo} B=4] mixed   : {g_misto['total_tok_s']:.1f} tok/s total "
                f"({g_misto['per_slot_tok_s']:.1f}/slot)"
            )
            dados_mod["four_requests_by_text"] = por_dominio_b4
            dados_mod["four_requests"] = [g_misto]
        t_b4_fim = time.monotonic()

        tel_long = telemetria.resumir_intervalo(t_longos_ini, t_longos_fim)
        tel_b4 = telemetria.resumir_intervalo(t_b4_ini, t_b4_fim)
        tel_all = telemetria.resumir_intervalo(t_modelo_ini, t_b4_fim)
        dados_mod["telemetry"] = {
            "long_prompts_avg_watts": tel_long["avg_watts"],
            "four_requests_avg_watts": tel_b4["avg_watts"],
            "overall_avg_watts": tel_all["avg_watts"],
            "max_temp_c": tel_all["max_temp_c"],
        }
        registrar_log(
            f"  [{rotulo} telemetry] long={tel_long['avg_watts']} W | "
            f"B=4={tel_b4['avg_watts']} W | max_temp={tel_all['max_temp_c']} C"
        )
    finally:
        telemetria.definir_etapa("idle")
        parar_residente(raiz_napkin, pesos_raiz)

    return dados_mod


def ordenar_modelos_documento(modelos_dict: dict[str, Any]) -> dict[str, Any]:
    """Reordena as chaves de `models` na ordem canônica `ORDEM_TABELA_CANONICA` (`Flash-Next`, `Qwen4`, `Mistral`, `Glimmer`).

    @param modelos_dict Dicionário `nome_publico -> dados_modelo`.
    @return dict[str, Any] Dicionário ordenado canonicamente.
    """
    ordenado: dict[str, Any] = {}
    for nome in ORDEM_TABELA_CANONICA:
        if nome in modelos_dict:
            ordenado[nome] = modelos_dict[nome]
    for nome, val in modelos_dict.items():
        if nome not in ordenado:
            ordenado[nome] = val
    return ordenado


def construir_nome_arquivo_saida(versao: str, plataforma_curta: str, modo: str, watts: int | None) -> str:
    """Monta o nome padronizado do JSON de saída (`results_<versao>_<win|linux>[_normal]_<watts>w.json`).

    @param versao Tag da versão (ex.: `'v3.0.0'`).
    @param plataforma_curta `'win'` ou `'linux'`.
    @param modo `'fast'` ou `'normal'`.
    @param watts Teto de potência detectado/aplicado em Watts (`None` -> sufixo `_maxpower`).
    @return str Nome do arquivo JSON.
    """
    sufixo_pot = f"_{int(watts)}w" if isinstance(watts, int) and watts > 0 else "_maxpower"
    infixo_modo = "" if modo == "fast" else "_normal"
    return f"results_{versao}_{plataforma_curta}{infixo_modo}{sufixo_pot}.json"


def ler_versao_padrao_napkin(raiz_napkin: Path = RAIZ_PADRAO) -> str:
    """Lê a versão canônica do projeto em `pyproject.toml` e devolve prefixada com `'v'` (ex.: `'v3.0.0'`).

    @param raiz_napkin Raiz do repositório NAPKIN onde `pyproject.toml` reside.
    @return str Tag de versão com prefixo `'v'`.
    @throws SystemExit Se `pyproject.toml` estiver ausente, corrompido ou sem `project.version`.
    """
    arq_toml = raiz_napkin / "pyproject.toml"
    try:
        dados_t = tomllib.loads(arq_toml.read_text(encoding="utf-8"))
        ver = str(dados_t["project"]["version"]).strip()
    except (OSError, tomllib.TOMLDecodeError, KeyError, TypeError) as erro:
        raise SystemExit(
            f"Could not read project.version from {arq_toml}: {erro} (pass --version <tag> explicitly)"
        ) from None
    if not ver:
        raise SystemExit(f"Empty project.version in {arq_toml} (pass --version <tag> explicitly)")
    return ver if ver.startswith("v") else f"v{ver}"


def criar_parser_cli() -> argparse.ArgumentParser:
    """Cria o `ArgumentParser` em inglês da suíte unificada de benchmarks do NAPKIN.

    @return argparse.ArgumentParser Parser configurado.
    """
    ap = argparse.ArgumentParser(
        description=(
            "Unified NAPKIN end-to-end HTTP benchmark suite for Windows 11 and Native Linux. "
            "Automatically switches the host to maximum system performance at startup and restores the previous "
            "power profile on exit."
        )
    )
    ap.add_argument("--napkin-root", default=str(RAIZ_PADRAO), help="Path to the NAPKIN repository/installation root")
    ap.add_argument("--weights-dir", default=None, help="Path to the model weights root (default: NAPKIN_WEIGHTS_DIR or ./weights)")
    ap.add_argument("--out-dir", default=None, help="Output directory for JSON results, logs, and CSV telemetry")
    ap.add_argument("--version", default=None, help="Version tag recorded in JSON (default: read from pyproject.toml)")
    ap.add_argument("--port", type=int, default=8397, help="Local HTTP port used for benchmark sessions (default: 8397)")
    ap.add_argument("--modes", default="fast,normal", help="Comma-separated modes to run: 'fast,normal' (default, 7 loads) or 'fast' (4 loads)")
    ap.add_argument("--models", default=",".join(ORDEM_EXECUCAO_PADRAO), help="Comma-separated catalog model IDs to benchmark")
    ap.add_argument("--contexts", default=None, help="Optional comma-separated long prompt sizes override (Muse Glimmer 1.5 always caps at 8192)")
    ap.add_argument("--max-watts", "--watts", dest="max_watts", type=int, default=None, help="Optional Linux power ceiling in Watts (default: auto-detect hardware maximum)")
    ap.add_argument("--max-idle-cpu-pct", type=float, default=12.0, help="Maximum allowed background host CPU %% before loading each model (default: 12.0)")
    ap.add_argument("--no-system-power", action="store_true", help="Do not switch OS power profile (measure with current host power settings)")
    ap.add_argument("--skip-doctor", action="store_true", help="Skip initial 'napkin doctor --json' pre-flight check")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing results_*.json files in --out-dir instead of aborting")
    ap.add_argument("--force-duplicate-glimmer", action="store_true", help="Measure Muse Glimmer 1.5 twice instead of reusing its identical QAT INT4 run across fast and normal")
    return ap


def principal(argv: list[str] | None = None) -> int:
    """Ponto de entrada principal da suíte unificada de benchmarks para Windows 11 e Linux Nativo.

    @param argv Lista opcional de argumentos de CLI (`None` usa `sys.argv[1:]`).
    @return int Código de saída (`0` em sucesso).
    """
    args = criar_parser_cli().parse_args(argv)
    if args.no_system_power and args.max_watts is not None:
        raise SystemExit("--max-watts cannot be combined with --no-system-power")
    modos = [m.strip().lower() for m in args.modes.split(',') if m.strip()]
    modelos = [m.strip() for m in args.models.split(',') if m.strip()]
    agenda = planejar_cargas_execucao(modos, modelos, forcar_duplicar_glimmer=bool(args.force_duplicate_glimmer))
    contextos_override = None
    if args.contexts is not None:
        try:
            contextos_override = tuple(int(x.strip()) for x in args.contexts.split(','))
        except ValueError:
            raise SystemExit('--contexts requires comma-separated positive integers') from None
        if any(c <= 0 for c in contextos_override):
            raise SystemExit('--contexts requires positive sizes')
        for modelo in modelos:
            contextos_para_modelo(modelo, contextos_override)
    elevar_memlock_se_posix()


    raiz = Path(args.napkin_root).expanduser().resolve()
    versao_alvo = str(args.version).strip() if args.version else ler_versao_padrao_napkin(raiz)
    pesos = resolver_pasta_pesos(raiz, args.weights_dir)
    carimbo = time.strftime("%Y-%m-%d_%H-%M")
    saida_dir = (
        Path(args.out_dir).expanduser().resolve()
        if args.out_dir
        else (raiz / "dados" / "benchmarks" / carimbo)
    )
    if saida_dir.is_dir() and not args.overwrite:
        existentes = sorted(p.name for p in saida_dir.glob("results_*.json") if p.is_file())
        if existentes:
            raise SystemExit(
                f"Output directory {saida_dir} already contains benchmark results ({', '.join(existentes)}): "
                "omit --out-dir to create a timestamped folder, choose a new --out-dir, or pass --overwrite"
            )
    saida_dir.mkdir(parents=True, exist_ok=True)
    pasta_logs = saida_dir / "logs"
    pasta_logs.mkdir(parents=True, exist_ok=True)

    relatorio_doctor: dict[str, Any] | None = None
    if not args.skip_doctor:
        registrar_log("=== [Pre-flight] Running 'napkin doctor --json' ===")
        relatorio_doctor = validar_doctor_pre_voo(raiz, pesos)

    pasta_dados = raiz / "dados"
    pasta_dados.mkdir(parents=True, exist_ok=True)
    aplicou_energia = False
    info_energia: dict[str, Any] = {"watts": None, "descricao": "unchanged (--no-system-power)", "alterou_sistema": False}

    tratadores_anteriores: dict[int, Any] = {}

    def _tratar_sinal_saida(signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt(f"Signal {signum} received; stopping resident and restoring system power...")

    sinais_capturados = [signal.SIGINT, signal.SIGTERM]
    for nome_sig in ("SIGHUP", "SIGBREAK"):
        if hasattr(signal, nome_sig):
            sinais_capturados.append(getattr(signal, nome_sig))
    for sig in sinais_capturados:
        with contextlib.suppress(ValueError, OSError):
            atual_sig = signal.getsignal(sig)
            if atual_sig == signal.SIG_IGN:
                continue
            tratadores_anteriores[sig] = atual_sig
            signal.signal(sig, _tratar_sinal_saida)

    telemetria = MonitorTelemetriaHost(saida_dir / "telemetry_watts_temp.csv")
    telemetria.iniciar()
    try:
        if not args.no_system_power:
            info_energia = energia.aplicar_modo_desempenho_maximo_sistema(
                pasta_dados,
                teto_opcional_w=args.max_watts,
            )
            aplicou_energia = True

        so_real = descrever_sistema_operacional(relatorio_doctor)
        plat_curta = "win" if eh_windows() else "linux"
        watts_doc = info_energia.get("watts")
        rotulo_watts_hw = f"{watts_doc} W" if isinstance(watts_doc, int) and watts_doc > 0 else "Max System Power"
        hw_real = descrever_hardware_documento(relatorio_doctor, rotulo_watts_hw)

        modos_unicos = list(dict.fromkeys(modos))
        documentos: dict[str, tuple[Path, dict[str, Any]]] = {}
        for modo_m in modos_unicos:
            nome_arq = construir_nome_arquivo_saida(versao_alvo, plat_curta, modo_m, watts_doc)
            arq_json = saida_dir / nome_arq
            if arq_json.exists() and not args.overwrite:
                raise SystemExit(
                    f"Output file already exists: {arq_json} (choose a new --out-dir or pass --overwrite)"
                )
            doc_m: dict[str, Any] = {
                "version": versao_alvo,
                "date": time.strftime("%Y-%m-%d"),
                "hardware": hw_real,
                "os": so_real,
                "mode": "--fast" if modo_m == "fast" else "normal",
                "eco_mode": False,
                "power_profile": info_energia.get("descricao"),
                "temperature": 0,
                "thinking": False,
                "http_server": True,
                "max_output_tokens": MAX_TOKENS_DECODE,
                "code_workload": "pure_code",
                "code_prompt": PROMPTS_CURTOS["code"],
                "models": {},
            }
            if isinstance(watts_doc, int) and watts_doc > 0:
                doc_m["watts"] = int(watts_doc)
                doc_m["target_watts"] = int(watts_doc)
            documentos[modo_m] = (arq_json, doc_m)

        registrar_log(
            f"=== Starting unified benchmark map: {len(agenda)} resident loads "
            f"(OS='{so_real}', power='{info_energia.get('descricao')}', out='{saida_dir}') ==="
        )

        for idx_carga, (mid, modo_exec, modos_destino) in enumerate(agenda, start=1):
            registrar_log(f"--- [Load {idx_carga}/{len(agenda)}] {mid} (mode={modo_exec} -> targets={modos_destino}) ---")
            resultado_m = medir_carga_modelo(
                raiz,
                pesos,
                pasta_logs,
                mid,
                fast=(modo_exec == "fast"),
                porta=args.port,
                contextos_override=contextos_override,
                limiar_cpu_ociosa_pct=float(args.max_idle_cpu_pct),
                telemetria=telemetria,
            )
            nome_pub = NOMES_PUBLICOS[mid]
            for modo_d in modos_destino:
                arq_d, doc_d = documentos[modo_d]
                copia_res = copy.deepcopy(resultado_m)
                if modo_d != modo_exec:
                    copia_res["reused_identical_qat_int4"] = True
                doc_d["models"][nome_pub] = copia_res
                doc_d["models"] = ordenar_modelos_documento(doc_d["models"])
                if "watts" not in doc_d:
                    medias_w = [
                        float(m_it["telemetry"]["overall_avg_watts"])
                        for m_it in doc_d["models"].values()
                        if isinstance(m_it, dict)
                        and isinstance((m_it.get("telemetry") or {}).get("overall_avg_watts"), (int, float))
                    ]
                    if medias_w:
                        doc_d["measured_avg_watts"] = round(statistics.mean(medias_w), 1)
                arq_d.write_text(json.dumps(doc_d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                registrar_log(f"  [saved] {nome_pub} ({modo_d}) -> {arq_d}")

        registrar_log(f"=== Unified benchmark completed! Results written to {saida_dir} ===")
    finally:
        # Bloqueia novos sinais durante a limpeza para garantir que `restaurar_potencia_benchmark` SEMPRE execute (A3).
        for sig in tratadores_anteriores:
            with contextlib.suppress(ValueError, OSError):
                signal.signal(sig, signal.SIG_IGN)
        try:
            with contextlib.suppress(BaseException):
                telemetria.encerrar()
            with contextlib.suppress(BaseException):
                parar_residente(raiz, pesos)
            if aplicou_energia:
                with contextlib.suppress(BaseException):
                    energia.restaurar_potencia_benchmark(pasta_dados)
        finally:
            for sig, ant in tratadores_anteriores.items():
                with contextlib.suppress(ValueError, OSError):
                    signal.signal(sig, ant)

    return 0


if __name__ == "__main__":
    raise SystemExit(principal())
