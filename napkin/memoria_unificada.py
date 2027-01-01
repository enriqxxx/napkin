"""Verificação somente-leitura, portão de subida e contabilidade do Modo de Memória Unificado (`100% Host`) do NAPKIN.

Responsabilidades:
- modelar com exatidão a fórmula do kernel `dxgmms2.sys` do Windows 11 para o orçamento compartilhado WDDM
  (`SystemPartitionCommitLimitPercentage`, `SystemPartitionCommitLimitPercentageMax`, `SystemPartitionCpuOnlyMemory` e a
  proteção contra o overflow de 32 bits `shll 0x14` em `PinnedBackingStoreLimit >= 4096`);
- inspecionar no Windows 11 (via `winreg` + `RegQueryInfoKeyW` em `< 0,1 ms`) e no WSL2 (via PowerShell) o Registro
  `HKLM\\SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers` (`HwSchMode = 1`, exigindo Windows Hardware-Accelerated
  GPU Scheduling / HAGS desligado para estabilidade de submissão concorrente GPU RDNA 3.5 + NPU XDNA 2) e
  `HKLM\\SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers\\MemoryManager`, detectando inclusive quando a subchave
  dedicada `MemoryManager` foi gravada após o último boot (`LastWriteTime > BootFileTime`, reboot pendente) e quando o
  carveout estático de VRAM na BIOS (`UMA Frame Buffer Size` / Adrenalin VGM) está fora da faixa `2 GB <= UMA <= 4 GB`
  (`< 2 GB` esgota o `Segment 0` dedicado com tabelas de páginas GPUVM de `4 MiB/GiB`; `> 4 GB` desperdiça RAM fora do
  pool unificado);
- inspecionar no Linux bare-metal (`/dev/kfd`) se o carveout `UMA` está entre `2 GB` e `4 GB`, se o limite `GTT` do driver `amdgpu`
  expõe ao menos `80%` da RAM visível ao sistema (`amdgpu.gttsize` + `ttm.pages_limit`, alvo `90%`) e se
  `RLIMIT_MEMLOCK` permite fixar páginas no pool unificado;
- impor o portão obrigatório na subida de `napkin resident`, `napkin serve` e `napkin doctor`, recusando subir com
  instruções completas (em uma única mensagem, sem etapas ocultas) quando a máquina ainda não está no Modo de Memória
  Unificado.

@package napkin.memoria_unificada
@llmdoc Nunca altera o Registro nem parâmetros do kernel a partir da CLI em tempo de execução (isso cabe exclusivamente
        a `installer/windows-unified-memory.reg`, `installer/install.ps1` e `installer/install.sh`). Identificadores e
        documentação em português; textos exibidos ao usuário em inglês.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .plataforma import eh_windows

RAIZ = Path(__file__).resolve().parent.parent
CAMINHO_ARQUIVO_REG = RAIZ / "installer" / "windows-unified-memory.reg"
"""Arquivo `.reg` versionado que configura `GraphicsDrivers` (`HwSchMode=1`) e `GraphicsDrivers\\MemoryManager` no Windows 11."""

SUBCHAVE_GRAPHICS_DRIVERS = r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers"
"""Subchave HKLM onde `HwSchMode` controla o Windows Hardware-Accelerated GPU Scheduling (HAGS)."""

HWSCH_MODE_DESATIVADO_OBRIGATORIO = 1
"""Valor obrigatório de `HwSchMode` no Windows 11 (`1` = HAGS explicitamente desligado; `2` = HAGS ligado)."""

SUBCHAVE_MEMORY_MANAGER = r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers\MemoryManager"
"""Subchave HKLM lida por `dxgmms2.sys` durante a inicialização do kernel do Windows."""

PERCENTUAL_COMMIT_UNIFICADO_ALVO = 90
"""Percentual configurado por `windows-unified-memory.reg` e `install.sh` (`90%` da RAM visível ao SO)."""

PERCENTUAL_COMMIT_UNIFICADO_MINIMO = 85
"""Piso mínimo aceito pelo portão para `SystemPartitionCommitLimitPercentage` (`>= 85%`)."""

RESERVA_CPU_ONLY_PADRAO_WINDOWS_MIB = 16384
"""Valor padrão interno de `SystemPartitionCpuOnlyMemory` no `dxgmms2.sys` (`0x4000 = 16.384 MiB = 16 GiB`)."""

RESERVA_CPU_ONLY_ALVO_MIB = 8192
"""Reserva exclusiva de CPU gravada por `windows-unified-memory.reg` (`0x2000 = 8.192 MiB = 8 GiB`)."""

LIMITE_OVERFLOW_PINNED_BACKING_STORE_MIB = 4096
"""Em `dxgmms2.sys`, `PinnedBackingStoreLimit` sofre `shll 0x14` em 32 bits e estoura a partir de `4.096 MiB`."""

UMA_DEDICADA_ALVO_UNIFICADA_GB = 2.0
"""Alvo fixo recomendado para o carveout estático `UMA` (`2 GB`: cobre tabelas de páginas GPUVM em `Seg 0` sem desperdiçar RAM)."""

UMA_DEDICADA_MINIMA_UNIFICADA_GB = 1.5
"""Piso mínimo aceito para `UMA` (`>= 2 GB` nominal, tolerando `~178-300 MB` reservados por PSP/display no firmware)."""

UMA_DEDICADA_MAXIMA_UNIFICADA_GB = 4.5
"""Teto aceito para o carveout estático `UMA` (`<= 4 GB`; faixa obrigatória `2 GB <= UMA <= 4 GB`)."""

FRACAO_ORCAMENTO_UNIFICADO_MINIMA = 0.80
"""Fração mínima da RAM visível ao SO que deve estar exposta ao pool unificado WDDM / Linux `GTT` (`>= 80%`)."""

VARIAVEL_PERMITIR_MEMORIA_PENDENTE = "NAPKIN_ALLOW_PENDING_UNIFIED_MEMORY"
"""Usada apenas internamente por `installer/install.ps1` antes do reboot final para concluir `.venv` e `ROCm`."""

GIB = 1 << 30
MIB = 1 << 20


@dataclass(frozen=True)
class EstadoRegistroMemoriaWindows:
    """Valores lidos de `GraphicsDrivers` (`HwSchMode`) e `GraphicsDrivers\\MemoryManager` no Windows.

    @llmdoc `reinicio_pendente` vale `True` exclusivamente quando `LastWriteTime` da subchave dedicada `MemoryManager`
            é posterior ao instante de boot atual do Windows (`> boot + 30 s`, pois `dxgmms2.sys` só lê esses valores na
            partida do kernel, e tanto `windows-unified-memory.reg` quanto `install.ps1` sempre gravam `MemoryManager`);
            o `LastWriteTime` da chave pai compartilhada `GraphicsDrivers` não é usado como indicador de reboot para não
            gerar falsos positivos quando drivers/ferramentas gravam `TdrDelay` ou subchaves após o boot. Na leitura
            real do Windows (`hw_sch_lido=True`) ou quando `hw_sch_mode` é fornecido, exige-se estritamente
            `hw_sch_mode == 1` (HAGS desligado); construtores legados em testes com `hw_sch_lido=False` e
            `hw_sch_mode=None` preservam a retrocompatibilidade dos testes unitários de `MemoryManager`.
    """

    coleta_ok: bool
    pct: int | None = None
    pct_max: int | None = None
    cpu_only_mib: int | None = None
    pinned_limit_mib: int | None = None
    reinicio_pendente: bool = False
    erro_coleta: str = ""
    hw_sch_mode: int | None = None
    hw_sch_lido: bool = False
    hags_ativo_kernel: bool | None = None


@dataclass(frozen=True)
class DiagnosticoMemoriaUnificada:
    """Diagnóstico completo do Modo de Memória Unificado (`100% Host`) na máquina atual.

    @llmdoc `ativo` só vale `True` quando tanto o carveout estático `UMA` (`2 GB <= UMA <= 4 GB`) quanto o orçamento
            compartilhado do SO (`WDDM >= 85%` já reiniciado no Windows; `GTT >= 80%` + `memlock` no Linux) estão em vigor.
    """

    ativo: bool
    plataforma: str
    uma_dedicada_gb: float
    ram_fisica_gb: float
    orcamento_compartilhado_gb: float
    orcamento_unificado_gb: float
    motivo_recusa: str = ""
    correcao: str = ""
    reinicio_pendente: bool = False


def calcular_orcamento_compartilhado_wddm_bytes(
    ram_particao_bytes: int,
    *,
    pct: int | None = None,
    pct_max: int | None = None,
    cpu_only_mib: int | None = None,
) -> int:
    """Reproduz a fórmula exata de `dxgmms2.sys` para o limite de commit de memória compartilhada WDDM.

    @param ram_particao_bytes RAM física visível à partição primária do Windows (`max(0, fisica - uma_dedicada)`), em bytes.
    @param pct `SystemPartitionCommitLimitPercentage` (`None` usa o padrão `50` do Windows).
    @param pct_max `SystemPartitionCommitLimitPercentageMax` (`None` usa o padrão `80` do Windows).
    @param cpu_only_mib `SystemPartitionCpuOnlyMemory` em MiB (`None` usa o padrão `16.384 MiB` do Windows).
    @return int Limite de commit compartilhado WDDM em bytes.
    @llmdoc Em `dxgmms2.sys` (`PAGE+0xcda1..0xce58`): `pct` é limitado a `[5, 100]`, `pct_max` a `[pct, 100]`,
            `cpu_only_bytes = cpu_only_mib << 20` (shift de 64 bits `shlq`), e o limite final vale
            `min(pct_max_bytes, max(pct_bytes, max(0, ram_particao_bytes - cpu_only_bytes)))`.
    """
    if ram_particao_bytes <= 0:
        return 0
    pct_val = 50 if pct is None else int(pct)
    pct_c = min(100, max(5, pct_val))
    pct_max_val = 80 if pct_max is None else int(pct_max)
    pct_max_c = max(pct_c, min(100, pct_max_val))
    cpu_mib = RESERVA_CPU_ONLY_PADRAO_WINDOWS_MIB if cpu_only_mib is None else max(0, int(cpu_only_mib))

    pct_bytes = (int(ram_particao_bytes) * pct_c) // 100
    pct_max_bytes = (int(ram_particao_bytes) * pct_max_c) // 100
    cpu_only_bytes = cpu_mib << 20
    apos_cpu = max(0, int(ram_particao_bytes) - cpu_only_bytes)
    return int(min(pct_max_bytes, max(pct_bytes, apos_cpu)))


def calcular_orcamento_unificado_alvo_gb(
    ram_fisica_gb: float,
    uma_dedicada_gb: float = UMA_DEDICADA_ALVO_UNIFICADA_GB,
) -> float:
    """Calcula o orçamento unificado alvo (`90%` da RAM visível + `UMA` na faixa `2..4 GB`) para planejamento antes do reboot.

    @param ram_fisica_gb RAM física total instalada em GB.
    @param uma_dedicada_gb Carveout `UMA` considerado (`2.0 GB` quando fora da faixa `2..4 GB`).
    @return float Orçamento unificado esperado em GB.
    """
    uma_alvo = (
        float(uma_dedicada_gb)
        if UMA_DEDICADA_MINIMA_UNIFICADA_GB <= float(uma_dedicada_gb) <= UMA_DEDICADA_MAXIMA_UNIFICADA_GB
        else UMA_DEDICADA_ALVO_UNIFICADA_GB
    )
    ram_particao_bytes = int(max(0.0, float(ram_fisica_gb) - uma_alvo) * GIB)
    compartilhado = calcular_orcamento_compartilhado_wddm_bytes(
        ram_particao_bytes,
        pct=PERCENTUAL_COMMIT_UNIFICADO_ALVO,
        pct_max=PERCENTUAL_COMMIT_UNIFICADO_ALVO,
        cpu_only_mib=RESERVA_CPU_ONLY_ALVO_MIB,
    )
    return uma_alvo + (compartilhado / GIB)


def _int_opcional(valor: object) -> int | None:
    """Converte um valor JSON/winreg em `int` (ignorando `bool`/`None`)."""
    if valor is None or isinstance(valor, bool):
        return None
    try:
        return int(valor)
    except (TypeError, ValueError):
        return None


def _ler_registro_memoria_win32_nativo() -> EstadoRegistroMemoriaWindows:
    """Lê `GraphicsDrivers` (`HwSchMode`) e `GraphicsDrivers\\MemoryManager` e compara `LastWriteTime` com o boot atual via Win32 API nativa.

    @return EstadoRegistroMemoriaWindows Valores lidos e flags de reboot pendente.
    @llmdoc Usa margem de `300_000_000` ticks de `100 ns` (`30 s`) após o boot para ignorar escritas de partida do kernel.
    """
    import winreg  # type: ignore[import-not-found]

    boot_ft: int | None = None
    try:
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        agora_ft = ctypes.c_uint64(0)
        kernel32.GetSystemTimeAsFileTime(ctypes.byref(agora_ft))
        kernel32.GetTickCount64.restype = ctypes.c_uint64
        uptime_100ns = int(kernel32.GetTickCount64()) * 10_000
        boot_ft = int(agora_ft.value) - uptime_100ns
    except Exception:
        boot_ft = None

    hw_sch_mode: int | None = None
    try:
        chave_gd = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, SUBCHAVE_GRAPHICS_DRIVERS, 0, winreg.KEY_READ)
    except FileNotFoundError:
        chave_gd = None
    except OSError as erro:
        return EstadoRegistroMemoriaWindows(coleta_ok=False, erro_coleta=str(erro))

    if chave_gd is not None:
        with chave_gd:
            try:
                val_hw, _ = winreg.QueryValueEx(chave_gd, "HwSchMode")
                hw_sch_mode = _int_opcional(val_hw)
                if hw_sch_mode is not None and hw_sch_mode < 0:
                    hw_sch_mode &= 0xFFFFFFFF
            except (FileNotFoundError, OSError):
                hw_sch_mode = None

    try:
        chave = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, SUBCHAVE_MEMORY_MANAGER, 0, winreg.KEY_READ)
    except FileNotFoundError:
        return EstadoRegistroMemoriaWindows(
            coleta_ok=True,
            hw_sch_mode=hw_sch_mode,
            hw_sch_lido=True,
            hags_ativo_kernel=_consultar_hags_ativo_kernel_win32_nativo(),
        )
    except OSError as erro:
        return EstadoRegistroMemoriaWindows(coleta_ok=False, erro_coleta=str(erro))

    with chave:
        def _ler_dword(nome: str) -> int | None:
            try:
                val, _ = winreg.QueryValueEx(chave, nome)
                return _int_opcional(val)
            except FileNotFoundError:
                return None
            except OSError:
                return None

        pct = _ler_dword("SystemPartitionCommitLimitPercentage")
        pct_max = _ler_dword("SystemPartitionCommitLimitPercentageMax")
        cpu_only = _ler_dword("SystemPartitionCpuOnlyMemory")
        pinned = _ler_dword("PinnedBackingStoreLimit")
        if pinned is not None and pinned < 0:
            pinned &= 0xFFFFFFFF

        reinicio_pendente = False
        if boot_ft is not None:
            try:
                # winreg.QueryInfoKey devolve (num_subkeys, num_values, last_modified_100ns_since_1601)
                _, _, escrita_ft = winreg.QueryInfoKey(chave)
                # Margem de 30 s após o boot para ignorar inicializações do próprio kernel na subida.
                if int(escrita_ft) > boot_ft + 300_000_000:
                    reinicio_pendente = True
            except Exception:
                reinicio_pendente = False

    return EstadoRegistroMemoriaWindows(
        coleta_ok=True,
        pct=pct,
        pct_max=pct_max,
        cpu_only_mib=cpu_only,
        pinned_limit_mib=pinned,
        reinicio_pendente=reinicio_pendente,
        hw_sch_mode=hw_sch_mode,
        hw_sch_lido=True,
        hags_ativo_kernel=_consultar_hags_ativo_kernel_win32_nativo(),
    )


def _consultar_hags_ativo_kernel_win32_nativo() -> bool | None:
    """Consulta no kernel WDDM (`gdi32!D3DKMTQueryAdapterInfo`, `KMTQAITYPE_WDDM_2_7_CAPS = 70`) se o HAGS está ativo neste boot.

    @return bool | None `True` se algum adaptador WDDM 2.7+ reportar `HwSchEnabled == 1` no kernel vivo; `False` se ao
            menos um adaptador respondeu `KMTQAITYPE_WDDM_2_7_CAPS` e todos têm `HwSchEnabled == 0`; `None` se `gdi32`
            não estiver disponível (ex.: ambiente de teste com `ctypes.windll` simulado sem `gdi32`).
    @llmdoc Detecta mudanças de `HwSchMode` (`2 -> 1`) feitas via Configurações do Windows ou `regedit` sem tocar em
            `MemoryManager` e sem depender do `LastWriteTime` da chave pai compartilhada `GraphicsDrivers`.
    """
    gdi32 = getattr(getattr(ctypes, "windll", None), "gdi32", None)
    if gdi32 is None or not hasattr(gdi32, "D3DKMTEnumAdapters2") or not hasattr(gdi32, "D3DKMTQueryAdapterInfo"):
        return None

    class _LUID(ctypes.Structure):
        _fields_ = [("LowPart", ctypes.c_uint32), ("HighPart", ctypes.c_int32)]

    class _D3DKMT_ADAPTERINFO(ctypes.Structure):
        _fields_ = [
            ("hAdapter", ctypes.c_uint32),
            ("AdapterLuid", _LUID),
            ("NumOfSources", ctypes.c_uint32),
            ("bPresentMoveRegionsPreferred", ctypes.c_int32),
        ]

    class _D3DKMT_ENUMADAPTERS2(ctypes.Structure):
        _fields_ = [
            ("NumAdapters", ctypes.c_uint32),
            ("pAdapters", ctypes.POINTER(_D3DKMT_ADAPTERINFO)),
        ]

    class _D3DKMT_CLOSEADAPTER(ctypes.Structure):
        _fields_ = [("hAdapter", ctypes.c_uint32)]

    class _D3DKMT_QUERYADAPTERINFO(ctypes.Structure):
        _fields_ = [
            ("hAdapter", ctypes.c_uint32),
            ("Type", ctypes.c_uint32),
            ("pPrivateDriverData", ctypes.c_void_p),
            ("PrivateDriverDataSize", ctypes.c_uint32),
        ]

    try:
        enum_info = _D3DKMT_ENUMADAPTERS2(0, None)
        if int(gdi32.D3DKMTEnumAdapters2(ctypes.byref(enum_info))) != 0 or enum_info.NumAdapters == 0:
            return None
        arr = (_D3DKMT_ADAPTERINFO * int(enum_info.NumAdapters))()
        enum_info.pAdapters = ctypes.cast(arr, ctypes.POINTER(_D3DKMT_ADAPTERINFO))
        if int(gdi32.D3DKMTEnumAdapters2(ctypes.byref(enum_info))) != 0:
            return None
        consultou_algum = False
        algum_ativo = False
        try:
            for idx in range(int(enum_info.NumAdapters)):
                h_adp = int(arr[idx].hAdapter)
                if not h_adp:
                    continue
                caps = ctypes.c_uint32(0)
                q = _D3DKMT_QUERYADAPTERINFO(
                    h_adp,
                    70,  # KMTQAITYPE_WDDM_2_7_CAPS (bit 0 = HwSchSupported, bit 1 = HwSchEnabled)
                    ctypes.addressof(caps),
                    ctypes.sizeof(caps),
                )
                if int(gdi32.D3DKMTQueryAdapterInfo(ctypes.byref(q))) == 0:
                    consultou_algum = True
                    if ((int(caps.value) >> 1) & 1) != 0:
                        algum_ativo = True
        finally:
            if hasattr(gdi32, "D3DKMTCloseAdapter"):
                for idx in range(int(enum_info.NumAdapters)):
                    h_adp = int(arr[idx].hAdapter)
                    if h_adp:
                        cl = _D3DKMT_CLOSEADAPTER(h_adp)
                        gdi32.D3DKMTCloseAdapter(ctypes.byref(cl))
        return algum_ativo if consultou_algum else None
    except Exception:
        return None


_CACHE_REGISTRO_POWERSHELL: tuple[float, EstadoRegistroMemoriaWindows] | None = None


def _ler_registro_memoria_via_powershell() -> EstadoRegistroMemoriaWindows:
    """Lê `GraphicsDrivers` (`HwSchMode`), `GraphicsDrivers\\MemoryManager` e `LastWriteTime` vs `LastBootUpTime` via PowerShell (para WSL2).

    @return EstadoRegistroMemoriaWindows Estado atual lido do host Windows.
    @llmdoc Mantém cache de `2,0 s` para evitar invocações repetidas de `powershell.exe` na mesma verificação.
    """
    global _CACHE_REGISTRO_POWERSHELL
    agora = time.monotonic()
    if _CACHE_REGISTRO_POWERSHELL is not None and (agora - _CACHE_REGISTRO_POWERSHELL[0]) < 2.0:
        return _CACHE_REGISTRO_POWERSHELL[1]
    no_wsl = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
    executavel = shutil.which("powershell") or shutil.which("powershell.exe") or shutil.which(no_wsl)
    if executavel is None:
        return EstadoRegistroMemoriaWindows(coleta_ok=False, erro_coleta="powershell.exe not found")
    script = (
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        "$ErrorActionPreference = 'Stop'; "
        "try { "
        "  if (-not ('Win32.NapkinRegInfo' -as [type])) {\n"
        "    $sig = @'\n"
        "[StructLayout(LayoutKind.Sequential)] private struct LUID { public uint LowPart; public int HighPart; }\n"
        "[StructLayout(LayoutKind.Sequential)] private struct ADAPTERINFO { public uint hAdapter; public LUID AdapterLuid; public uint NumOfSources; public int bPresentMove; }\n"
        "[StructLayout(LayoutKind.Sequential)] private struct ENUMADAPTERS2 { public uint NumAdapters; public IntPtr pAdapters; }\n"
        "[StructLayout(LayoutKind.Sequential)] private struct CLOSEADAPTER { public uint hAdapter; }\n"
        "[StructLayout(LayoutKind.Sequential)] private struct QUERYADAPTERINFO { public uint hAdapter; public uint Type; public IntPtr pData; public uint Size; }\n"
        "[DllImport(\"advapi32.dll\")] public static extern int RegQueryInfoKeyW(IntPtr h, IntPtr c, IntPtr cc, IntPtr r, IntPtr sc, IntPtr msc, IntPtr mc, IntPtr vc, IntPtr mvn, IntPtr mvd, IntPtr sd, out long ft);\n"
        "[DllImport(\"gdi32.dll\")] private static extern int D3DKMTEnumAdapters2(ref ENUMADAPTERS2 p);\n"
        "[DllImport(\"gdi32.dll\")] private static extern int D3DKMTQueryAdapterInfo(ref QUERYADAPTERINFO p);\n"
        "[DllImport(\"gdi32.dll\")] private static extern int D3DKMTCloseAdapter(ref CLOSEADAPTER p);\n"
        "public static object QueryHagsKernelActive() {\n"
        "  ENUMADAPTERS2 e = new ENUMADAPTERS2(); if (D3DKMTEnumAdapters2(ref e) != 0 || e.NumAdapters == 0) return null;\n"
        "  int sz = Marshal.SizeOf(typeof(ADAPTERINFO)); IntPtr buf = Marshal.AllocHGlobal((int)e.NumAdapters * sz);\n"
        "  try {\n"
        "    e.pAdapters = buf; if (D3DKMTEnumAdapters2(ref e) != 0) return null;\n"
        "    bool anyOk = false, anyOn = false; IntPtr capPtr = Marshal.AllocHGlobal(4);\n"
        "    try {\n"
        "      for (int i = 0; i < (int)e.NumAdapters; i++) {\n"
        "        ADAPTERINFO ai = (ADAPTERINFO)Marshal.PtrToStructure(IntPtr.Add(buf, i * sz), typeof(ADAPTERINFO));\n"
        "        if (ai.hAdapter == 0) continue;\n"
        "        try {\n"
        "          Marshal.WriteInt32(capPtr, 0);\n"
        "          QUERYADAPTERINFO q = new QUERYADAPTERINFO { hAdapter = ai.hAdapter, Type = 70u, pData = capPtr, Size = 4u };\n"
        "          if (D3DKMTQueryAdapterInfo(ref q) == 0) { anyOk = true; if (((Marshal.ReadInt32(capPtr) >> 1) & 1) != 0) anyOn = true; }\n"
        "        } finally {\n"
        "          CLOSEADAPTER cl = new CLOSEADAPTER { hAdapter = ai.hAdapter }; D3DKMTCloseAdapter(ref cl);\n"
        "        }\n"
        "      }\n"
        "    } finally { Marshal.FreeHGlobal(capPtr); }\n"
        "    return anyOk ? (object)anyOn : null;\n"
        "  } finally { Marshal.FreeHGlobal(buf); }\n"
        "}\n"
        "'@;\n"
        "    Add-Type -MemberDefinition $sig -Name 'NapkinRegInfo' -Namespace 'Win32' | Out-Null\n"
        "  };\n"
        "  $hagsKernel = [Win32.NapkinRegInfo]::QueryHagsKernelActive(); "
        "  $boot = (Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToFileTimeUtc(); "
        "  $hwSch = $null; "
        "  $gd = [Microsoft.Win32.Registry]::LocalMachine.OpenSubKey('SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers', $false); "
        "  if ($gd) { "
        "    $hwSch = $gd.GetValue('HwSchMode', $null); "
        "    $gd.Close() "
        "  }; "
        "  $sub = 'SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers\\MemoryManager'; "
        "  $k = [Microsoft.Win32.Registry]::LocalMachine.OpenSubKey($sub, $false); "
        "  if (-not $k) { "
        "    [PSCustomObject]@{ColetaOk=$true; Existe=$false; HwSchMode=$hwSch; HagsKernelActive=$hagsKernel} | ConvertTo-Json -Compress; exit 0 "
        "  }; "
        "  $pct = $k.GetValue('SystemPartitionCommitLimitPercentage', $null); "
        "  $pctMax = $k.GetValue('SystemPartitionCommitLimitPercentageMax', $null); "
        "  $cpuOnly = $k.GetValue('SystemPartitionCpuOnlyMemory', $null); "
        "  $pinned = $k.GetValue('PinnedBackingStoreLimit', $null); "
        "  [long]$ft = 0; "
        "  [void][Win32.NapkinRegInfo]::RegQueryInfoKeyW($k.Handle.DangerousGetHandle(), [IntPtr]::Zero, [IntPtr]::Zero, [IntPtr]::Zero, [IntPtr]::Zero, [IntPtr]::Zero, [IntPtr]::Zero, [IntPtr]::Zero, [IntPtr]::Zero, [IntPtr]::Zero, [IntPtr]::Zero, [ref]$ft); "
        "  $k.Close(); "
        "  $pend = ($ft -gt ($boot + 300000000)); "
        "  [PSCustomObject]@{ColetaOk=$true; Existe=$true; Pct=$pct; PctMax=$pctMax; CpuOnly=$cpuOnly; Pinned=$pinned; Pending=$pend; HwSchMode=$hwSch; HagsKernelActive=$hagsKernel} | ConvertTo-Json -Compress "
        "} catch { "
        "  [PSCustomObject]@{ColetaOk=$false; Erro=[string]$_.Exception.Message} | ConvertTo-Json -Compress "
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
    except (subprocess.TimeoutExpired, OSError) as erro:
        return EstadoRegistroMemoriaWindows(coleta_ok=False, erro_coleta=str(erro))
    if res.returncode != 0 or not res.stdout.strip():
        det = (res.stderr or "").strip() or f"exit {res.returncode}"
        return EstadoRegistroMemoriaWindows(coleta_ok=False, erro_coleta=det)
    try:
        dados = json.loads(res.stdout.strip())
    except json.JSONDecodeError as erro:
        return EstadoRegistroMemoriaWindows(coleta_ok=False, erro_coleta=str(erro))
    if not isinstance(dados, dict) or not dados.get("ColetaOk"):
        return EstadoRegistroMemoriaWindows(coleta_ok=False, erro_coleta=str((dados or {}).get("Erro") or "query failed"))
    hw_sch = _int_opcional(dados.get("HwSchMode"))
    if hw_sch is not None and hw_sch < 0:
        hw_sch &= 0xFFFFFFFF
    hags_kernel_raw = dados.get("HagsKernelActive")
    hags_kernel = hags_kernel_raw if isinstance(hags_kernel_raw, bool) else None
    if not dados.get("Existe"):
        vazio = EstadoRegistroMemoriaWindows(
            coleta_ok=True,
            hw_sch_mode=hw_sch,
            hw_sch_lido=True,
            hags_ativo_kernel=hags_kernel,
        )
        _CACHE_REGISTRO_POWERSHELL = (time.monotonic(), vazio)
        return vazio
    pinned = _int_opcional(dados.get("Pinned"))
    if pinned is not None and pinned < 0:
        pinned &= 0xFFFFFFFF
    resultado = EstadoRegistroMemoriaWindows(
        coleta_ok=True,
        pct=_int_opcional(dados.get("Pct")),
        pct_max=_int_opcional(dados.get("PctMax")),
        cpu_only_mib=_int_opcional(dados.get("CpuOnly")),
        pinned_limit_mib=pinned,
        reinicio_pendente=bool(dados.get("Pending")),
        hw_sch_mode=hw_sch,
        hw_sch_lido=True,
        hags_ativo_kernel=hags_kernel,
    )
    _CACHE_REGISTRO_POWERSHELL = (time.monotonic(), resultado)
    return resultado


def ler_registro_memoria_windows() -> EstadoRegistroMemoriaWindows:
    """Lê o estado de `GraphicsDrivers\\MemoryManager` no Windows nativo ou a partir do WSL2.

    @return EstadoRegistroMemoriaWindows Valores atuais e flag `reinicio_pendente`.
    """
    if os.name == "nt":
        return _ler_registro_memoria_win32_nativo()
    return _ler_registro_memoria_via_powershell()


def parametros_gtt_unificado_linux(
    ram_fisica_gb: float,
    vram_uma_gb: float = UMA_DEDICADA_ALVO_UNIFICADA_GB,
) -> tuple[int, int]:
    """Calcula `(amdgpu.gttsize em MiB, ttm.pages_limit em páginas de 4 KiB)` para `90%` da RAM visível no Linux.

    @param ram_fisica_gb RAM física total instalada em GB (incluindo carveout UMA).
    @param vram_uma_gb Carveout UMA atual em GB (ajustado para `2.0 GB` quando fora da faixa `2..4 GB`).
    @return tuple[int, int] `(gttsize_mib, pages_limit_4k)`.
    """
    uma_base = (
        float(vram_uma_gb)
        if UMA_DEDICADA_MINIMA_UNIFICADA_GB <= float(vram_uma_gb) <= UMA_DEDICADA_MAXIMA_UNIFICADA_GB
        else UMA_DEDICADA_ALVO_UNIFICADA_GB
    )
    ram_visivel_mib = max(8192, int(round(max(0.0, float(ram_fisica_gb) - uma_base) * 1024.0)))
    gtt_mib = max(8192, (ram_visivel_mib * PERCENTUAL_COMMIT_UNIFICADO_ALVO) // 100)
    return gtt_mib, gtt_mib * 256


_CACHE_LEITURA_MEMORIA_BOOT: tuple[object, object, object, tuple[float, float]] | None = None


def _ler_memoria_constante_boot(cli_mod: object) -> tuple[float, float] | None:
    """Lê `(uma_gb, ram_fisica_gb)` cacheando por processo enquanto as funções de `cli` não forem substituídas em testes.

    @param cli_mod Módulo `napkin.cli`.
    @return tuple[float, float] | None Par `(gpu_gb, fisica_gb)` ou `None` em falha transitória (não cacheada).
    @llmdoc O carveout `UMA` e a RAM física instalada só mudam com reinício do sistema; indexar o cache pelos objetos
            função `(eh_windows, gpu_do_windows, ler_memoria)` elimina `~1,0 s` de `cli.ler_memoria()` a cada troca de
            perfil no Windows preservando `monkeypatch.setattr` nos testes unitários.
    """
    global _CACHE_LEITURA_MEMORIA_BOOT
    fn_win = getattr(cli_mod, "eh_windows")
    fn_gpu_win = getattr(cli_mod, "gpu_do_windows")
    fn_mem = getattr(cli_mod, "ler_memoria")
    if (
        _CACHE_LEITURA_MEMORIA_BOOT is not None
        and _CACHE_LEITURA_MEMORIA_BOOT[0] is fn_win
        and _CACHE_LEITURA_MEMORIA_BOOT[1] is fn_gpu_win
        and _CACHE_LEITURA_MEMORIA_BOOT[2] is fn_mem
    ):
        return _CACHE_LEITURA_MEMORIA_BOOT[3]
    lido = fn_mem()
    if lido is not None:
        par = (float(lido[0]), float(lido[1]))
        _CACHE_LEITURA_MEMORIA_BOOT = (fn_win, fn_gpu_win, fn_mem, par)
        return par
    return None


def avaliar_modo_memoria_unificada(
    *,
    leituras_memoria: tuple[float, float] | None = None,
    registro_windows: EstadoRegistroMemoriaWindows | None = None,
    vram_uma_linux_gb: float | None = None,
    memlock_linux_bytes: int | None = None,
    memlock_fornecido: bool = False,
) -> DiagnosticoMemoriaUnificada:
    """Avalia se a máquina está operando no Modo de Memória Unificado (`100% Host`, `UMA <= 4 GB` + `>= 85-90%` pool).

    @param leituras_memoria Tupla opcional `(gpu_gb, fisica_gb)` já lida por `cli.ler_memoria()`.
    @param registro_windows Estado injetado do Registro Windows (para testes determinísticos), ou `None` para ler ao vivo.
    @param vram_uma_linux_gb Carveout `UMA` Linux injetado em GB, ou `None` para consultar `cli._vram_uma_apu_linux_gb()`.
    @param memlock_linux_bytes Limite `RLIMIT_MEMLOCK` injetado em bytes, ou `None` quando ilimitado.
    @param memlock_fornecido Verdadeiro quando `memlock_linux_bytes` foi passado explicitamente pelo chamador/teste.
    @return DiagnosticoMemoriaUnificada Resultado consolidado para o portão de `resident`, `serve` e `doctor`.
    """
    from . import cli

    eh_win = cli.eh_windows()
    eh_wsl = (not eh_win) and cli.gpu_do_windows()
    leituras = _ler_memoria_constante_boot(cli) if leituras_memoria is None else leituras_memoria

    if eh_win or eh_wsl:
        plataforma = "windows" if eh_win else "wsl2"
        if leituras is None:
            return DiagnosticoMemoriaUnificada(
                ativo=False,
                plataforma=plataforma,
                uma_dedicada_gb=0.0,
                ram_fisica_gb=0.0,
                orcamento_compartilhado_gb=0.0,
                orcamento_unificado_gb=0.0,
                motivo_recusa="Windows did not report GPU / RAM telemetry",
                correcao=r"Run 'napkin doctor' on Windows 11 and ensure installer\windows-unified-memory.reg is applied.",
            )
        uma_gb, fisica_gb = float(leituras[0]), float(leituras[1])
        reg = ler_registro_memoria_windows() if registro_windows is None else registro_windows
        ram_particao_bytes = int(max(0.0, fisica_gb - uma_gb) * GIB)
        comp_bytes = calcular_orcamento_compartilhado_wddm_bytes(
            ram_particao_bytes,
            pct=reg.pct,
            pct_max=reg.pct_max,
            cpu_only_mib=reg.cpu_only_mib,
        )
        comp_gb = comp_bytes / GIB
        unificado_atual_gb = uma_gb + comp_gb

        problemas: list[str] = []
        passos: list[str] = []
        caminho_reg_win = r"installer\windows-unified-memory.reg"

        if not reg.coleta_ok:
            problemas.append(f"could not read HKLM\\{SUBCHAVE_MEMORY_MANAGER} ({reg.erro_coleta})")
            passos.append(f"import {caminho_reg_win} as Administrator ('reg import {caminho_reg_win}')")
        else:
            falta_chave = (
                reg.pct is None
                or reg.pct < PERCENTUAL_COMMIT_UNIFICADO_MINIMO
                or reg.pct_max is None
                or reg.pct_max < max(PERCENTUAL_COMMIT_UNIFICADO_MINIMO, reg.pct)
            )
            pinned_invalido = (
                reg.pinned_limit_mib is not None
                and reg.pinned_limit_mib >= LIMITE_OVERFLOW_PINNED_BACKING_STORE_MIB
            )
            uma_ref_gb = (
                uma_gb
                if UMA_DEDICADA_MINIMA_UNIFICADA_GB <= uma_gb <= UMA_DEDICADA_MAXIMA_UNIFICADA_GB
                else UMA_DEDICADA_ALVO_UNIFICADA_GB
            )
            ram_visivel_gb = max(1.0, fisica_gb - uma_ref_gb)
            comp_alvo_pos_uma_gb = calcular_orcamento_compartilhado_wddm_bytes(
                int(ram_visivel_gb * GIB),
                pct=reg.pct,
                pct_max=reg.pct_max,
                cpu_only_mib=reg.cpu_only_mib,
            ) / GIB
            cpu_only_excessivo = (not falta_chave) and (comp_alvo_pos_uma_gb < FRACAO_ORCAMENTO_UNIFICADO_MINIMA * ram_visivel_gb)

            if falta_chave:
                atual_pct = f"{reg.pct}%" if reg.pct is not None else "50% default"
                atual_max = f"{reg.pct_max}%" if reg.pct_max is not None else "80% default"
                problemas.append(
                    f"WDDM shared commit limit is {atual_pct} / max {atual_max} "
                    f"(requires >= {PERCENTUAL_COMMIT_UNIFICADO_MINIMO}%, target {PERCENTUAL_COMMIT_UNIFICADO_ALVO}%)"
                )
            if pinned_invalido:
                problemas.append(
                    f"PinnedBackingStoreLimit={reg.pinned_limit_mib} MiB triggers a 32-bit shift overflow in dxgmms2.sys "
                    "(must be removed)"
                )
            if cpu_only_excessivo:
                problemas.append(
                    f"SystemPartitionCpuOnlyMemory={reg.cpu_only_mib or RESERVA_CPU_ONLY_PADRAO_WINDOWS_MIB} MiB "
                    f"caps shared GPU memory to {comp_alvo_pos_uma_gb:.1f} GB (< 80% of {ram_visivel_gb:.0f} GB RAM)"
                )

            avaliar_hags = reg.hw_sch_lido or (reg.hw_sch_mode is not None) or (reg.hags_ativo_kernel is not None)
            hags_invalido = (reg.hw_sch_lido or (reg.hw_sch_mode is not None)) and (
                reg.hw_sch_mode != HWSCH_MODE_DESATIVADO_OBRIGATORIO
            )
            hags_reinicio_pendente = (not hags_invalido) and (reg.hags_ativo_kernel is True)
            if hags_invalido:
                if reg.hw_sch_mode == 2:
                    problemas.append(
                        "Hardware-Accelerated GPU Scheduling / HAGS is enabled (HwSchMode=2; must be disabled with "
                        "HwSchMode=1 in GraphicsDrivers for concurrent RDNA 3.5 GPU + XDNA 2 NPU stability)"
                    )
                elif reg.hw_sch_mode is None:
                    problemas.append(
                        "Hardware-Accelerated GPU Scheduling / HAGS is not explicitly disabled in GraphicsDrivers "
                        "(HwSchMode=1 required)"
                    )
                else:
                    problemas.append(
                        f"Hardware-Accelerated GPU Scheduling / HAGS has HwSchMode={reg.hw_sch_mode} in "
                        "GraphicsDrivers (HwSchMode=1 required)"
                    )
            elif hags_reinicio_pendente:
                problemas.append(
                    "Windows has not been rebooted since Hardware-Accelerated GPU Scheduling / HAGS was disabled "
                    "(HwSchMode=1 is set in GraphicsDrivers, but HAGS is still active in the live WDDM kernel)"
                )

            if falta_chave or pinned_invalido or cpu_only_excessivo or hags_invalido:
                passos.append(
                    f"apply {caminho_reg_win} as Administrator ('reg import {caminho_reg_win}' or run installer\\install.ps1)"
                )

        if uma_gb < UMA_DEDICADA_MINIMA_UNIFICADA_GB:
            problemas.append(
                f"static GPU carveout (BIOS UMA / Adrenalin VGM) is {uma_gb:.1f} GB "
                "(must be between 2 GB and 4 GB, target 2 GB: < 2 GB exhausts dedicated Segment 0 with hardware GPUVM page tables)"
            )
            passos.append(
                r"run installer\install.ps1 -ConfigureMemoryOnly to switch AMD Variable Graphics Memory / UMA "
                "to 2 GB automatically from Windows (or set BIOS UMA Frame Buffer Size to 2 GB if unsupported)"
            )
        elif uma_gb > UMA_DEDICADA_MAXIMA_UNIFICADA_GB:
            problemas.append(
                f"static GPU carveout (BIOS UMA / Adrenalin VGM) is {uma_gb:.1f} GB "
                "(must be between 2 GB and 4 GB, target 2 GB, so RAM is not trapped outside the unified host pool)"
            )
            passos.append(
                r"run installer\install.ps1 -ConfigureMemoryOnly to switch AMD Variable Graphics Memory / UMA "
                "to 2 GB automatically from Windows (or set BIOS UMA Frame Buffer Size to 2 GB if unsupported)"
            )

        reinicio_pendente_total = bool(
            reg.coleta_ok and (reg.reinicio_pendente or ((reg.hw_sch_mode == HWSCH_MODE_DESATIVADO_OBRIGATORIO) and (reg.hags_ativo_kernel is True)))
        )
        if reg.coleta_ok and reg.reinicio_pendente:
            problemas.append("Windows has not been rebooted since GraphicsDrivers\\MemoryManager was updated")

        if problemas:
            passos.append("reboot Windows once to activate Unified Host Memory Mode")
            numerados = "; ".join(f"({idx}) {p}" for idx, p in enumerate(passos, start=1))
            return DiagnosticoMemoriaUnificada(
                ativo=False,
                plataforma=plataforma,
                uma_dedicada_gb=uma_gb,
                ram_fisica_gb=fisica_gb,
                orcamento_compartilhado_gb=comp_gb,
                orcamento_unificado_gb=unificado_atual_gb,
                motivo_recusa="Unified Host Memory Mode is not active: " + "; ".join(problemas),
                correcao=f"Required setup: {numerados}.",
                reinicio_pendente=reinicio_pendente_total,
            )

        return DiagnosticoMemoriaUnificada(
            ativo=True,
            plataforma=plataforma,
            uma_dedicada_gb=uma_gb,
            ram_fisica_gb=fisica_gb,
            orcamento_compartilhado_gb=comp_gb,
            orcamento_unificado_gb=unificado_atual_gb,
        )

    # Linux bare-metal (/dev/kfd)
    if leituras is None:
        return DiagnosticoMemoriaUnificada(
            ativo=False,
            plataforma="linux",
            uma_dedicada_gb=0.0,
            ram_fisica_gb=0.0,
            orcamento_compartilhado_gb=0.0,
            orcamento_unificado_gb=0.0,
            motivo_recusa="could not read Linux amdgpu VRAM+GTT / physical RAM telemetry",
            correcao="Ensure amdgpu (/dev/kfd) is loaded and run './napkin.sh doctor'.",
        )
    vram_mais_gtt_gb, fisica_gb = float(leituras[0]), float(leituras[1])
    uma_lnx_gb = float(cli._vram_uma_apu_linux_gb() if vram_uma_linux_gb is None else vram_uma_linux_gb)
    gtt_total_gb = max(0.0, vram_mais_gtt_gb - uma_lnx_gb)
    ram_visivel_lnx_gb = max(1.0, fisica_gb - uma_lnx_gb)
    memlock_bytes = memlock_linux_bytes if memlock_fornecido else cli._ler_rlimit_memlock_bytes()
    unificado_lnx_gb = min(vram_mais_gtt_gb, max(0.0, fisica_gb - 4.0))

    problemas_lnx: list[str] = []
    passos_lnx: list[str] = []
    gtt_mib, pages_lim = parametros_gtt_unificado_linux(fisica_gb, uma_lnx_gb)

    uma_lnx_fora = (uma_lnx_gb < UMA_DEDICADA_MINIMA_UNIFICADA_GB) or (uma_lnx_gb > UMA_DEDICADA_MAXIMA_UNIFICADA_GB)
    if uma_lnx_fora:
        problemas_lnx.append(
            f"BIOS UMA carveout is {uma_lnx_gb:.1f} GB (must be between 2 GB and 4 GB, target 2 GB)"
        )
        passos_lnx.append("set BIOS UMA Frame Buffer Size to 2 GB (between 2 GB and 4 GB)")

    uma_lnx_ref = uma_lnx_gb if not uma_lnx_fora else UMA_DEDICADA_ALVO_UNIFICADA_GB
    piso_gtt_gb = FRACAO_ORCAMENTO_UNIFICADO_MINIMA * max(1.0, fisica_gb - uma_lnx_ref)
    if gtt_total_gb < piso_gtt_gb:
        problemas_lnx.append(
            f"amdgpu GTT pool is {gtt_total_gb:.1f} GB (< {piso_gtt_gb:.0f} GB required on {fisica_gb:.0f} GB RAM)"
        )
        passos_lnx.append(
            "run 'sudo ./installer/install.sh --configure-unified-memory' "
            f"(sets amdgpu.gttsize={gtt_mib} and ttm.pages_limit={pages_lim})"
        )

    piso_memlock_bytes = int(piso_gtt_gb * GIB)
    if memlock_bytes is not None and memlock_bytes < piso_memlock_bytes:
        atual_mb = max(1, int(round(memlock_bytes / MIB)))
        problemas_lnx.append(f"RLIMIT_MEMLOCK is {atual_mb} MB (< {piso_gtt_gb:.0f} GB unified pool)")
        if not any("--configure-unified-memory" in p for p in passos_lnx):
            passos_lnx.append(
                "set 'ulimit -l unlimited' or run 'sudo ./installer/install.sh --configure-unified-memory' "
                "(/etc/security/limits.d/99-napkin-memlock.conf)"
            )

    if problemas_lnx:
        if uma_lnx_fora or gtt_total_gb < piso_gtt_gb:
            passos_lnx.append("reboot Linux once to activate Unified Host Memory Mode")
        numerados_lnx = "; ".join(f"({idx}) {p}" for idx, p in enumerate(passos_lnx, start=1))
        return DiagnosticoMemoriaUnificada(
            ativo=False,
            plataforma="linux",
            uma_dedicada_gb=uma_lnx_gb,
            ram_fisica_gb=fisica_gb,
            orcamento_compartilhado_gb=gtt_total_gb,
            orcamento_unificado_gb=unificado_lnx_gb,
            motivo_recusa="Unified Host Memory Mode is not active: " + "; ".join(problemas_lnx),
            correcao=f"Required setup: {numerados_lnx}.",
        )

    return DiagnosticoMemoriaUnificada(
        ativo=True,
        plataforma="linux",
        uma_dedicada_gb=uma_lnx_gb,
        ram_fisica_gb=fisica_gb,
        orcamento_compartilhado_gb=gtt_total_gb,
        orcamento_unificado_gb=unificado_lnx_gb,
    )


def exigir_modo_memoria_unificada(*, comando: str = "napkin") -> DiagnosticoMemoriaUnificada:
    """Portão obrigatório na subida (`napkin resident` e `napkin serve`): aborta se o Modo Unificado não estiver ativo.

    @param comando Nome do comando que está subindo (ex.: `'napkin resident'` ou `'napkin serve'`).
    @return DiagnosticoMemoriaUnificada Diagnóstico aprovado quando `ativo == True`.
    @throws SystemExit Quando o Modo de Memória Unificado não está configurado ou falta reiniciar o sistema.
    """
    diag = avaliar_modo_memoria_unificada()
    if diag.ativo:
        return diag
    barra = "=" * 80
    traco = "-" * 80
    msg = (
        f"\n{barra}\n"
        f"ERROR: {comando.upper()} REQUIRES NAPKIN UNIFIED HOST MEMORY MODE\n"
        f"{traco}\n"
        f"{diag.motivo_recusa}.\n"
        f"{diag.correcao}\n"
        f"{barra}"
    )
    raise SystemExit(msg)
