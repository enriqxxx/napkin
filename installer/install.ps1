<#
.SYNOPSIS
  Installs the NAPKIN toolchain on Windows 11, configures Unified Host Memory Mode (90% WDDM + HAGS disabled + 2 GB UMA), and checks the machine.

.DESCRIPTION
  Responsabilidades:
  - conferir o PowerShell, o Windows 11 e (na instalação completa) o Python 3.12 pelo lançador `py`;
  - verificar e aplicar idempotentemente (direto quando elevado ou num único prompt UAC combinando as duas etapas):
    (1) as chaves de Registro do Modo de Memória Unificado (`installer\windows-unified-memory.reg`:
        `HwSchMode = 1` em `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers` para desativar o HAGS, e
        `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers\MemoryManager` com `90%` de commit compartilhado WDDM,
        reserva CPU de `8 GiB` e remoção de `PinnedBackingStoreLimit`);
    (2) quando `UMA < 2 GB` ou `UMA > 4 GB`, a reconfiguração automática de `Variable Graphics Memory / UMA Carveout`
        para `2 GB` via API nativa do driver AMD (`C:\Windows\System32\atiadlxx.dll` ->
        `ADL2_Adapter_GPUUMACarveout_InfoX2_Get` / `ADL2_Adapter_GPUUMACarveoutX2_Set`, sem disparar reboot forçado no
        meio do instalador), garantindo espaço no `Segment 0` dedicado para as tabelas de páginas GPUVM (`4 MiB/GiB`) e
        mantendo instrução manual de BIOS (`UMA Frame Buffer Size = 2 GB`) apenas como fallback se o firmware não
        suportar a API;
  - com `-ConfigureMemoryOnly`, encerrar logo após configurar Registro + UMA `2 GB` (útil quando `.venv` e `ROCm` já
    estão instalados e só falta preparar o único reboot);
  - conferir os pré-requisitos de hardware antes de baixar pacotes (`NAPKIN_ALLOW_PENDING_UNIFIED_MEMORY=1`), criar
    `.venv`, instalar `requirements.txt`, instalar o NAPKIN editável, copiar `napkin.exe`, instalar o `ROCm` e rodar
    `napkin doctor` + `napkin pull --recommend-only`.

  @package napkin.installer
  @llmdoc Textos para a pessoa em inglês; identificadores e documentação em português. Usa `atiadlxx.dll` direto em vez
          de `IADLXVariableGraphicsMemory` (`amdadlx64.dll`), pois `amdadlx64.dll` chama `InitiateSystemShutdownExW` e
          reiniciaria a máquina abruptamente antes do término do script. Não regrava `MemoryManager` quando já conforme,
          preservando `LastWriteTime` para a detecção de reboot pendente em `napkin\memoria_unificada.py`.
#>
[CmdletBinding()]
param(
  # Pasta do repositório (padrão: a pasta acima deste script).
  [string]$Raiz,
  # Pula a configuração de Registro e de UMA/VGM (útil em CI sem UAC).
  [switch]$SkipRegistry,
  # Executa apenas a configuração do Registro (`windows-unified-memory.reg`) e do UMA `2 GB` via driver AMD.
  [switch]$ConfigureMemoryOnly,
  # Uso interno na elevação única via UAC (`Start-Process powershell.exe -Verb RunAs`): grava JSON de retorno e sai.
  [string]$ResultadoElevadoJson
)
$ErrorActionPreference = 'Stop'
if (-not $Raiz) { $Raiz = Split-Path -Parent $PSScriptRoot }

<#
  Interrompe a instalação com uma mensagem.
  @param Mensagem Texto para a pessoa.
  @return Nada (lança).
#>
function Parar([string]$Mensagem) {
  throw "NAPKIN installer: $Mensagem"
}

<#
  Carrega em memória o wrapper C# P/Invoke para `ADL2_Adapter_GPUUMACarveout_*` (`C:\Windows\System32\atiadlxx.dll`).
  @return Nada.
#>
function Garantir-TipoAdlUma {
  if ('NapkinAdlUma' -as [type]) { return }
  $codigoCs = @'
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;

public static class NapkinAdlUma {
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate IntPtr AdlMallocCallback(int size);

    [DllImport("atiadlxx.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int ADL2_Main_Control_Create(AdlMallocCallback callback, int enumConnectedAdapters, out IntPtr context);

    [DllImport("atiadlxx.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int ADL2_Main_Control_Destroy(IntPtr context);

    [DllImport("atiadlxx.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int ADL2_Adapter_NumberOfAdapters_Get(IntPtr context, out int numAdapters);

    [DllImport("atiadlxx.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int ADL2_Adapter_GPUUMACarveout_Get_Version(IntPtr context, int adapterIndex, out int version);

    [DllImport("atiadlxx.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int ADL2_Adapter_GPUUMACarveout_InfoX2_Get(IntPtr context, int adapterIndex, IntPtr infoBuf);

    [DllImport("atiadlxx.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int ADL2_Adapter_GPUUMACarveoutX2_Set(IntPtr context, int adapterIndex, int mode, int optionIndex, out int rebootRequired);

    public sealed class ResultadoUma {
        public bool Suportado;
        public int Adaptador;
        public int ModoAtual;
        public int IndiceAtual;
        public double UmaConfiguradaGb;
        public int ModoAlvo;
        public int IndiceAlvo;
        public double UmaAlvoGb;
        public string NomeAlvo = "";
        public bool Aplicado;
        public bool RebootNecessario;
        public string Erro = "";
    }

    public static ResultadoUma ConsultarOuAplicar(bool aplicarAlvo) {
        var res = new ResultadoUma();
        var alocados = new List<IntPtr>();
        AdlMallocCallback cb = delegate(int tam) {
            int n = Math.Max(64, tam);
            IntPtr p = Marshal.AllocHGlobal(n);
            Marshal.Copy(new byte[n], 0, p, n);
            alocados.Add(p);
            return p;
        };
        IntPtr ctx = IntPtr.Zero;
        IntPtr infoPtr = IntPtr.Zero;
        try {
            int rc = ADL2_Main_Control_Create(cb, 1, out ctx);
            if (rc != 0 || ctx == IntPtr.Zero) {
                res.Erro = "ADL2_Main_Control_Create returned " + rc;
                return res;
            }
            int numAdapters = 0;
            rc = ADL2_Adapter_NumberOfAdapters_Get(ctx, out numAdapters);
            if (rc != 0 || numAdapters <= 0) {
                res.Erro = "ADL2_Adapter_NumberOfAdapters_Get returned " + rc + " (count=" + numAdapters + ")";
                return res;
            }
            const int TAM_BUF = 8192;
            infoPtr = Marshal.AllocHGlobal(TAM_BUF);
            byte[] zeros = new byte[TAM_BUF];
            int limite = Math.Min(numAdapters, 16);
            for (int idx = 0; idx < limite; idx++) {
                int ver = 0;
                if (ADL2_Adapter_GPUUMACarveout_Get_Version(ctx, idx, out ver) != 0 || ver < 2) {
                    continue;
                }
                Marshal.Copy(zeros, 0, infoPtr, TAM_BUF);
                if (ADL2_Adapter_GPUUMACarveout_InfoX2_Get(ctx, idx, infoPtr) != 0) {
                    continue;
                }
                byte[] buf = new byte[TAM_BUF];
                Marshal.Copy(infoPtr, buf, 0, TAM_BUF);
                int isSupported = BitConverter.ToInt32(buf, 0);
                int numOptions = BitConverter.ToInt32(buf, 4);
                if (isSupported == 0 || numOptions <= 0 || (24 + numOptions * 64) > TAM_BUF) {
                    continue;
                }
                int curMode = BitConverter.ToInt32(buf, 16);
                int curIdx = BitConverter.ToInt32(buf, 20);
                double curUmaGb = -1.0;
                if (curIdx >= 0 && curIdx < numOptions) {
                    int offCur = 24 + curIdx * 64;
                    int rawCur = BitConverter.ToInt32(buf, offCur + 32);
                    curUmaGb = (rawCur == 0) ? 0.5 : (double)rawCur;
                }

                // Seleciona em todas as máquinas (48 / 64 / 128 GB) a menor opção na faixa [2 GB .. 4 GB] (alvo fixo 2 GB).
                int bestIdx = -1;
                int bestMode = 0;
                double bestUmaGb = double.MaxValue;
                string bestName = "";
                for (int k = 0; k < numOptions; k++) {
                    int off = 24 + k * 64;
                    int rawVram = BitConverter.ToInt32(buf, off + 32);
                    int modeMask = BitConverter.ToInt32(buf, off + 40);
                    if (rawVram < 0 || (modeMask & 3) == 0) {
                        continue;
                    }
                    double umaGb = (rawVram == 0) ? 0.5 : (double)rawVram;
                    if (umaGb < 1.9 || umaGb > 4.1) {
                        continue;
                    }
                    if (umaGb < bestUmaGb) {
                        bestUmaGb = umaGb;
                        bestIdx = k;
                        bestMode = ((modeMask & 1) != 0) ? 1 : 2;
                        int nlen = 0;
                        while (nlen < 32 && buf[off + nlen] != 0) { nlen++; }
                        bestName = (nlen > 0) ? (Encoding.ASCII.GetString(buf, off, nlen) + " (" + umaGb + " GB)") : (umaGb + " GB");
                    }
                }
                if (bestIdx < 0) {
                    continue;
                }
                res.Suportado = true;
                res.Adaptador = idx;
                res.ModoAtual = curMode;
                res.IndiceAtual = curIdx;
                res.UmaConfiguradaGb = curUmaGb;
                res.ModoAlvo = bestMode;
                res.IndiceAlvo = bestIdx;
                res.UmaAlvoGb = bestUmaGb;
                res.NomeAlvo = bestName;

                if (aplicarAlvo) {
                    int rebootReq = 0;
                    int rcSet = ADL2_Adapter_GPUUMACarveoutX2_Set(ctx, idx, bestMode, bestIdx, out rebootReq);
                    if (rcSet != 0) {
                        res.Erro = "ADL2_Adapter_GPUUMACarveoutX2_Set returned " + rcSet;
                    } else {
                        res.Aplicado = true;
                        res.RebootNecessario = (rebootReq != 0) || (curIdx != bestIdx) || (curMode != bestMode);
                    }
                }
                return res;
            }
            res.Erro = "no AMD adapter reported Variable Graphics Memory (GPUUMACarveout v2) support with a 2-4 GB option";
            return res;
        } catch (DllNotFoundException) {
            res.Erro = "atiadlxx.dll not found";
            return res;
        } catch (EntryPointNotFoundException ep) {
            res.Erro = "ADL2 GPUUMACarveout entry point missing: " + ep.Message;
            return res;
        } catch (Exception ex) {
            res.Erro = ex.Message;
            return res;
        } finally {
            if (infoPtr != IntPtr.Zero) {
                Marshal.FreeHGlobal(infoPtr);
            }
            if (ctx != IntPtr.Zero) {
                try { ADL2_Main_Control_Destroy(ctx); } catch { }
            }
            foreach (IntPtr p in alocados) {
                Marshal.FreeHGlobal(p);
            }
            GC.KeepAlive(cb);
        }
    }
}
'@
  Add-Type -TypeDefinition $codigoCs -Language CSharp
}

<#
  Lê em GB a memória dedicada (`UMA`) atualmente ativa no boot do Windows (via `HardwareInformation.qwMemorySize` 64-bit).
  @return [double] Tamanho da UMA ativa em GB (`0.0` se indisponível).
#>
function Obter-UmaDedicadaBootadaGb {
  $classeDisplay = 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
  if (-not (Test-Path $classeDisplay)) { return 0.0 }
  $maiorBytes = [int64]0
  $subchaves = Get-ChildItem -Path $classeDisplay -ErrorAction SilentlyContinue | Where-Object { $_.PSChildName -match '^\d{4}$' }
  foreach ($sub in $subchaves) {
    $prop = Get-ItemProperty -Path $sub.PSPath -ErrorAction SilentlyContinue
    if (-not $prop) { continue }
    $prov = [string]$prop.ProviderName
    if ($prov -and ($prov -notmatch 'AMD|Advanced Micro Devices|ATI')) { continue }
    $val = $prop.'HardwareInformation.qwMemorySize'
    if ($null -eq $val) { continue }
    $bytes = [int64]0
    if ($val -is [byte[]] -and $val.Length -ge 8) {
      $bytes = [BitConverter]::ToInt64($val, 0)
    } else {
      try { $bytes = [int64]$val } catch { $bytes = 0 }
    }
    if ($bytes -gt $maiorBytes) { $maiorBytes = $bytes }
  }
  return [math]::Round(($maiorBytes / 1GB), 2)
}

<#
  Carrega em memória o wrapper C# P/Invoke para `RegOpenKeyExW` / `RegQueryInfoKeyW` (`advapi32.dll`) para consultar `LastWriteTime` em FILETIME UTC.
  @return Nada.
#>
function Garantir-TipoRegInfoWin32 {
  if ('NapkinRegInfoWin32' -as [type]) { return }
  $codigoRegCs = @'
using System;
using System.Runtime.InteropServices;

public static class NapkinRegInfoWin32 {
    private static readonly IntPtr HKEY_LOCAL_MACHINE = new IntPtr(unchecked((int)0x80000002));
    private const int KEY_READ = 0x20019;

    [DllImport("advapi32.dll", CharSet = CharSet.Unicode, ExactSpelling = true)]
    private static extern int RegOpenKeyExW(
        IntPtr hKey,
        string lpSubKey,
        uint ulOptions,
        int samDesired,
        out IntPtr phkResult
    );

    [DllImport("advapi32.dll", CharSet = CharSet.Unicode, ExactSpelling = true)]
    private static extern int RegQueryInfoKeyW(
        IntPtr hKey,
        IntPtr lpClass,
        IntPtr lpcchClass,
        IntPtr lpReserved,
        IntPtr lpcSubKeys,
        IntPtr lpcbMaxSubKeyLen,
        IntPtr lpcbMaxClassLen,
        IntPtr lpcValues,
        IntPtr lpcbMaxValueNameLen,
        IntPtr lpcbMaxValueLen,
        IntPtr lpcbSecurityDescriptor,
        out long lpftLastWriteTime
    );

    [DllImport("advapi32.dll", ExactSpelling = true)]
    private static extern int RegCloseKey(IntPtr hKey);

    [DllImport("kernel32.dll", ExactSpelling = true)]
    private static extern void GetSystemTimeAsFileTime(out long lpSystemTimeAsFileTime);

    [DllImport("kernel32.dll", ExactSpelling = true)]
    private static extern ulong GetTickCount64();

    [StructLayout(LayoutKind.Sequential)]
    private struct LUID {
        public uint LowPart;
        public int HighPart;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct D3DKMT_ADAPTERINFO {
        public uint hAdapter;
        public LUID AdapterLuid;
        public uint NumOfSources;
        public int bPresentMoveRegionsPreferred;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct D3DKMT_ENUMADAPTERS2 {
        public uint NumAdapters;
        public IntPtr pAdapters;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct D3DKMT_CLOSEADAPTER {
        public uint hAdapter;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct D3DKMT_QUERYADAPTERINFO {
        public uint hAdapter;
        public uint Type;
        public IntPtr pPrivateDriverData;
        public uint PrivateDriverDataSize;
    }

    [DllImport("gdi32.dll", ExactSpelling = true)]
    private static extern int D3DKMTEnumAdapters2(ref D3DKMT_ENUMADAPTERS2 pEnumAdapters);

    [DllImport("gdi32.dll", ExactSpelling = true)]
    private static extern int D3DKMTQueryAdapterInfo(ref D3DKMT_QUERYADAPTERINFO pData);

    [DllImport("gdi32.dll", ExactSpelling = true)]
    private static extern int D3DKMTCloseAdapter(ref D3DKMT_CLOSEADAPTER pClose);

    public static bool TestarHagsAtivoKernelWddm() {
        D3DKMT_ENUMADAPTERS2 e = new D3DKMT_ENUMADAPTERS2();
        if (D3DKMTEnumAdapters2(ref e) != 0 || e.NumAdapters == 0u) {
            return false;
        }
        int sz = Marshal.SizeOf(typeof(D3DKMT_ADAPTERINFO));
        IntPtr buf = Marshal.AllocHGlobal(checked((int)e.NumAdapters * sz));
        try {
            e.pAdapters = buf;
            if (D3DKMTEnumAdapters2(ref e) != 0) {
                return false;
            }
            bool algumAtivo = false;
            IntPtr capPtr = Marshal.AllocHGlobal(4);
            try {
                for (int i = 0; i < (int)e.NumAdapters; i++) {
                    D3DKMT_ADAPTERINFO ai = (D3DKMT_ADAPTERINFO)Marshal.PtrToStructure(
                        IntPtr.Add(buf, i * sz), typeof(D3DKMT_ADAPTERINFO)
                    );
                    if (ai.hAdapter == 0u) {
                        continue;
                    }
                    try {
                        Marshal.WriteInt32(capPtr, 0);
                        D3DKMT_QUERYADAPTERINFO q = new D3DKMT_QUERYADAPTERINFO {
                            hAdapter = ai.hAdapter,
                            Type = 70u, // KMTQAITYPE_WDDM_2_7_CAPS (bit 1 = HwSchEnabled)
                            pPrivateDriverData = capPtr,
                            PrivateDriverDataSize = 4u
                        };
                        if (D3DKMTQueryAdapterInfo(ref q) == 0) {
                            int caps = Marshal.ReadInt32(capPtr);
                            if (((caps >> 1) & 1) != 0) {
                                algumAtivo = true;
                            }
                        }
                    } finally {
                        D3DKMT_CLOSEADAPTER cl = new D3DKMT_CLOSEADAPTER { hAdapter = ai.hAdapter };
                        D3DKMTCloseAdapter(ref cl);
                    }
                }
            } finally {
                Marshal.FreeHGlobal(capPtr);
            }
            return algumAtivo;
        } finally {
            Marshal.FreeHGlobal(buf);
        }
    }

    public static long ObterLastWriteFileTimeHklm(string subchave) {
        IntPtr hk = IntPtr.Zero;
        int rc = RegOpenKeyExW(HKEY_LOCAL_MACHINE, subchave, 0u, KEY_READ, out hk);
        if (rc != 0 || hk == IntPtr.Zero) {
            return 0L;
        }
        try {
            long ft = 0L;
            int rcInfo = RegQueryInfoKeyW(
                hk, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero,
                IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, out ft
            );
            return (rcInfo == 0) ? ft : 0L;
        } finally {
            RegCloseKey(hk);
        }
    }

    public static long EstimarBootFileTimeUtc() {
        long agoraFt = 0L;
        GetSystemTimeAsFileTime(out agoraFt);
        long uptime100ns = unchecked((long)(GetTickCount64() * 10000UL));
        return agoraFt - uptime100ns;
    }
}
'@
  Add-Type -TypeDefinition $codigoRegCs -Language CSharp
}

<#
  Verifica se a subchave dedicada `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers\MemoryManager` foi gravada após `LastBootUpTime + 30s`.
  @return [bool] Verdadeiro quando `MemoryManager` possui `LastWriteTime > LastBootUpTime + 30s` (reinício do Windows ainda pendente).
#>
function Testar-ReinicioPendenteRegistroMemoria {
  try {
    Garantir-TipoRegInfoWin32
    $caminhoGd = 'HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers'
    if (Test-Path $caminhoGd) {
      $propGd = Get-ItemProperty -Path $caminhoGd -ErrorAction SilentlyContinue
      if ($propGd -and $null -ne $propGd.HwSchMode -and [int]$propGd.HwSchMode -eq 1) {
        if ([NapkinRegInfoWin32]::TestarHagsAtivoKernelWddm()) {
          return $true
        }
      }
    }
    $escritaFt = [NapkinRegInfoWin32]::ObterLastWriteFileTimeHklm('SYSTEM\CurrentControlSet\Control\GraphicsDrivers\MemoryManager')
    if ($escritaFt -le 0) { return $false }
    $bootFt = [int64]0
    try {
      $osInfo = Get-CimInstance Win32_OperatingSystem -ErrorAction Stop
      if ($osInfo -and $osInfo.LastBootUpTime) {
        $bootFt = [int64]$osInfo.LastBootUpTime.ToFileTimeUtc()
      }
    } catch {
      $bootFt = [int64]0
    }
    if ($bootFt -le 0) {
      $bootFt = [NapkinRegInfoWin32]::EstimarBootFileTimeUtc()
    }
    return ($escritaFt -gt ($bootFt + 300000000L))
  } catch {
    return $false
  }
}

<#
  Verifica se `GraphicsDrivers` (`HwSchMode == 1`, HAGS desligado) e `GraphicsDrivers\MemoryManager` já atendem ao Modo Unificado.
  @param ExigirAtivoNoBoot Quando verdadeiro, exige também que `MemoryManager` não tenha `LastWriteTime > LastBootUpTime + 30s`.
  @return [bool] Verdadeiro quando `HwSchMode == 1`, `Pct >= 90`, `PctMax >= Pct`, `CpuOnly <= 8192` e sem `PinnedBackingStoreLimit >= 4096` (e já reiniciado se `ExigirAtivoNoBoot`).
#>
function Testar-RegistroMemoriaUnificada([switch]$ExigirAtivoNoBoot) {
  $caminhoGd = 'HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers'
  if (-not (Test-Path $caminhoGd)) { return $false }
  $propGd = Get-ItemProperty -Path $caminhoGd -ErrorAction SilentlyContinue
  if (-not $propGd) { return $false }
  $hwSch = $propGd.HwSchMode
  if ($null -eq $hwSch -or [int]$hwSch -ne 1) { return $false }

  $caminho = 'HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers\MemoryManager'
  if (-not (Test-Path $caminho)) { return $false }
  $prop = Get-ItemProperty -Path $caminho -ErrorAction SilentlyContinue
  if (-not $prop) { return $false }
  $pct = $prop.SystemPartitionCommitLimitPercentage
  $pctMax = $prop.SystemPartitionCommitLimitPercentageMax
  $cpuOnly = $prop.SystemPartitionCpuOnlyMemory
  $pinned = $prop.PinnedBackingStoreLimit
  if ($null -eq $pct -or [int]$pct -lt 90) { return $false }
  if ($null -eq $pctMax -or [int]$pctMax -lt [int]$pct) { return $false }
  if ($null -eq $cpuOnly -or [int]$cpuOnly -gt 8192) { return $false }
  if ($null -ne $pinned -and [uint32]$pinned -ge 4096) { return $false }
  if ($ExigirAtivoNoBoot -and (Testar-ReinicioPendenteRegistroMemoria)) { return $false }
  return $true
}

<#
  Executa no processo elevado (ou já-Admin) a importação do `.reg` e o ajuste de UMA `2 GB` via `atiadlxx.dll`.
  @param CaminhoReg Caminho absoluto de `windows-unified-memory.reg`.
  @return [PSCustomObject] Resumo estruturado da aplicação.
#>
function Executar-AplicacaoMemoriaUnificadaElevada([string]$CaminhoReg) {
  $regJaOk = Testar-RegistroMemoriaUnificada
  $regAlterado = $false
  $erroReg = ''
  if (-not $regJaOk) {
    if (-not (Test-Path $CaminhoReg)) {
      $erroReg = "missing registry file: $CaminhoReg"
    } else {
      & reg.exe import $CaminhoReg 2>&1 | Out-Null
      if ($LASTEXITCODE -ne 0) {
        $erroReg = "reg.exe import exited with code $LASTEXITCODE"
      } elseif (Testar-RegistroMemoriaUnificada) {
        $regAlterado = $true
        $regJaOk = $true
      } else {
        $erroReg = 'registry verification failed after reg.exe import'
      }
    }
  }

  $umaBootGb = Obter-UmaDedicadaBootadaGb
  $umaSuportado = $false
  $umaAlterado = $false
  $umaJaAgendado = $false
  $umaAntesGb = $umaBootGb
  $umaAlvoGb = 2.0
  $umaNomeAlvo = '2 GB'
  $erroUma = ''

  try {
    Garantir-TipoAdlUma
    $info = [NapkinAdlUma]::ConsultarOuAplicar($false)
    $umaSuportado = [bool]$info.Suportado
    if ($info.Suportado) {
      if ($info.UmaConfiguradaGb -gt 0) { $umaAntesGb = [double]$info.UmaConfiguradaGb }
      $umaAlvoGb = [double]$info.UmaAlvoGb
      $umaNomeAlvo = [string]$info.NomeAlvo
      $bootForaFaixa = ($umaBootGb -lt 1.5) -or ($umaBootGb -gt 4.5)
      $cfgForaFaixa = ($info.UmaConfiguradaGb -lt 1.5) -or ($info.UmaConfiguradaGb -gt 4.5)
      if ($bootForaFaixa -or $cfgForaFaixa) {
        if ((-not $cfgForaFaixa) -and $bootForaFaixa) {
          # O driver já está agendado para [2 GB .. 4 GB] no próximo boot; evita escrita redundante.
          $umaJaAgendado = $true
        } else {
          $aplicado = [NapkinAdlUma]::ConsultarOuAplicar($true)
          if ($aplicado.Aplicado) {
            $umaAlterado = $true
          } else {
            $erroUma = [string]$aplicado.Erro
          }
        }
      }
    } else {
      $erroUma = [string]$info.Erro
    }
  } catch {
    $erroUma = [string]$_.Exception.Message
  }

  return [PSCustomObject]@{
    RegOk = $regJaOk
    RegAlterado = $regAlterado
    ErroReg = $erroReg
    UmaBootGb = $umaBootGb
    UmaSuportado = $umaSuportado
    UmaAlterado = $umaAlterado
    UmaJaAgendado = $umaJaAgendado
    UmaAntesGb = $umaAntesGb
    UmaAlvoGb = $umaAlvoGb
    UmaNomeAlvo = $umaNomeAlvo
    ErroUma = $erroUma
  }
}

# Modo filho elevado (`Start-Process -Verb RunAs`): executa `.reg` + UMA `2 GB`, grava JSON UTF-8 e encerra.
if ($ResultadoElevadoJson) {
  $resFilho = Executar-AplicacaoMemoriaUnificadaElevada (Join-Path (Join-Path $Raiz 'installer') 'windows-unified-memory.reg')
  $jsonTexto = $resFilho | ConvertTo-Json -Compress
  [System.IO.File]::WriteAllText($ResultadoElevadoJson, $jsonTexto, (New-Object System.Text.UTF8Encoding($false)))
  if (-not $resFilho.RegOk) { exit 1 }
  exit 0
}

<#
  Orquestra a configuração do Registro (`90%` WDDM) e do UMA (`2 GB` via driver AMD) com no máximo 1 prompt UAC.
  @param CaminhoReg Caminho absoluto do arquivo `.reg`.
  @return [PSCustomObject] Estado consolidado (`PrecisaReboot`, `PrecisaBiosManual`, `TudoProntoParaReboot`).
#>
function Configurar-MemoriaUnificadaWindows([string]$CaminhoReg) {
  if (-not (Test-Path $CaminhoReg)) {
    Parar "missing registry file: $CaminhoReg"
  }
  $regJaOk = Testar-RegistroMemoriaUnificada
  $umaBootGb = Obter-UmaDedicadaBootadaGb
  $infoPrevia = $null
  try {
    Garantir-TipoAdlUma
    $infoPrevia = [NapkinAdlUma]::ConsultarOuAplicar($false)
  } catch {
    $infoPrevia = $null
  }

  $umaCfgGb = if ($infoPrevia -and $infoPrevia.Suportado -and $infoPrevia.UmaConfiguradaGb -gt 0) {
    [double]$infoPrevia.UmaConfiguradaGb
  } else {
    $umaBootGb
  }
  $bootForaFaixa = ($umaBootGb -lt 1.5) -or ($umaBootGb -gt 4.5)
  $cfgForaFaixa = ($umaCfgGb -lt 1.5) -or ($umaCfgGb -gt 4.5)
  $umaJaAgendadaPre = $bootForaFaixa -and ($infoPrevia -and $infoPrevia.Suportado -and (-not $cfgForaFaixa))
  $precisaAplicarUma = ((-not $umaJaAgendadaPre) -and ($bootForaFaixa -or $cfgForaFaixa) -and ($infoPrevia -and $infoPrevia.Suportado))
  $umaSemSuporteAdl = ($bootForaFaixa -and (-not ($infoPrevia -and $infoPrevia.Suportado)))

  $res = $null
  if ((-not $regJaOk) -or $precisaAplicarUma) {
    $identidade = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($identidade)
    $ehAdmin = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)

    if ($ehAdmin) {
      Write-Host 'Configuring Windows Unified Host Memory Mode (90% WDDM registry + 2 GB AMD UMA Carveout)...'
      $res = Executar-AplicacaoMemoriaUnificadaElevada $CaminhoReg
    } else {
      Write-Host 'Requesting Administrator confirmation (UAC) to configure Unified Host Memory Mode (.reg + 2 GB UMA)...'
      $arqTemp = Join-Path ([System.IO.Path]::GetTempPath()) ("napkin-unified-mem-" + [guid]::NewGuid().ToString('N') + ".json")
      try {
        $argsFilho = @(
          '-NoProfile',
          '-ExecutionPolicy', 'Bypass',
          '-File', "`"$PSCommandPath`"",
          '-Raiz', "`"$Raiz`"",
          '-ResultadoElevadoJson', "`"$arqTemp`""
        )
        $proc = Start-Process -FilePath 'powershell.exe' -ArgumentList $argsFilho -Verb RunAs -Wait -PassThru
        if (Test-Path $arqTemp) {
          $bruto = [System.IO.File]::ReadAllText($arqTemp, [System.Text.Encoding]::UTF8)
          $res = $bruto | ConvertFrom-Json
        } elseif ($proc.ExitCode -ne 0) {
          Write-Warning "Elevated helper exited with code $($proc.ExitCode)."
        }
      } catch {
        Write-Warning "Could not elevate automatically: $($_.Exception.Message)"
      } finally {
        if (Test-Path $arqTemp) { Remove-Item -Force $arqTemp -ErrorAction SilentlyContinue }
      }
      # Se o UAC foi recusado mas a API ADL de UMA precisava rodar, tenta também na sessão atual como melhor esforço.
      if ($null -eq $res -and $precisaAplicarUma) {
        try {
          $tentativaUsuario = [NapkinAdlUma]::ConsultarOuAplicar($true)
          if ($tentativaUsuario.Aplicado) {
            $res = $tentativaUsuario
            Write-Host "Configured AMD Variable Graphics Memory / UMA Carveout to $($tentativaUsuario.UmaAlvoGb) GB ($($tentativaUsuario.NomeAlvo)) for next boot."
          }
        } catch { }
      }
    }
  } else {
    $res = [PSCustomObject]@{
      RegOk = $regJaOk
      RegAlterado = $false
      ErroReg = ''
      UmaBootGb = $umaBootGb
      UmaSuportado = [bool]($infoPrevia -and $infoPrevia.Suportado)
      UmaAlterado = $false
      UmaJaAgendado = $umaJaAgendadaPre
      UmaAntesGb = $umaCfgGb
      UmaAlvoGb = if ($infoPrevia -and $infoPrevia.Suportado) { [double]$infoPrevia.UmaAlvoGb } else { 2.0 }
      UmaNomeAlvo = if ($infoPrevia -and $infoPrevia.Suportado) { [string]$infoPrevia.NomeAlvo } else { '2 GB' }
      ErroUma = if ($infoPrevia) { [string]$infoPrevia.Erro } else { '' }
    }
  }

  $regFinalOk = Testar-RegistroMemoriaUnificada
  $regAtivoNoBoot = $regFinalOk -and (-not (Testar-ReinicioPendenteRegistroMemoria))
  $regReinicioPendente = $regFinalOk -and (-not $regAtivoNoBoot)
  $regAlteradoAgora = [bool]($res -and ($res.PSObject.Properties['RegAlterado']) -and $res.RegAlterado)
  $erroRegDet = if ($res -and ($res.PSObject.Properties['ErroReg']) -and $res.ErroReg) { [string]$res.ErroReg } else { '' }
  if ($regAlteradoAgora) {
    Write-Host 'Unified Host Memory registry keys written (90% WDDM shared commit limit, 8 GiB CPU reserve, HAGS disabled / HwSchMode=1).'
  } elseif ($regReinicioPendente) {
    Write-Host 'Unified Host Memory registry keys are already staged (90% WDDM shared commit limit, HAGS disabled / HwSchMode=1; pending Windows reboot).'
  } elseif ($regFinalOk) {
    Write-Host 'Unified Host Memory registry keys are already configured (90% WDDM shared commit limit, HAGS disabled / HwSchMode=1).'
  } else {
    $detReg = if ($erroRegDet) { " ($erroRegDet)" } else { '' }
    Write-Warning "Unified Host Memory registry keys are not active yet$detReg. Import them as Administrator before rebooting:`n  reg import `"$CaminhoReg`""
  }

  $precisaBiosManual = $false
  $umaMudouOuAgendou = $false
  $umaAlteradoRes = [bool](
    $res -and (
      (($res.PSObject.Properties['UmaAlterado']) -and $res.UmaAlterado) -or
      (($res.PSObject.Properties['Aplicado']) -and $res.Aplicado)
    )
  )
  $umaJaAgendadoRes = [bool]($res -and ($res.PSObject.Properties['UmaJaAgendado']) -and $res.UmaJaAgendado)
  if ($umaAlteradoRes) {
    $umaMudouOuAgendou = $true
    $umaAntesExib = if ($res.PSObject.Properties['UmaAntesGb']) { $res.UmaAntesGb } elseif ($res.UmaConfiguradaGb -gt 0) { $res.UmaConfiguradaGb } else { $umaBootGb }
    Write-Host "Configured AMD Variable Graphics Memory / UMA Carveout via driver: $umaAntesExib GB -> $($res.UmaAlvoGb) GB. No BIOS visit required."
  } elseif ($umaJaAgendadoRes) {
    $umaMudouOuAgendou = $true
    Write-Host "AMD Variable Graphics Memory / UMA Carveout is already staged for $($res.UmaAlvoGb) GB on next reboot."
  } elseif ((-not $bootForaFaixa) -and (-not $cfgForaFaixa)) {
    Write-Host "GPU static UMA carveout is already within 2-4 GB ($umaBootGb GB active)."
  } else {
    $precisaBiosManual = $true
    $erroUmaRes = if ($res -and ($res.PSObject.Properties['ErroUma']) -and $res.ErroUma) { [string]$res.ErroUma } elseif ($res -and ($res.PSObject.Properties['Erro']) -and $res.Erro) { [string]$res.Erro } else { '' }
    $motivoFallback = if ($erroUmaRes) { $erroUmaRes } elseif ($umaSemSuporteAdl -and $infoPrevia) { $infoPrevia.Erro } else { 'firmware did not accept automatic VGM change' }
    Write-Warning "Could not switch UMA Carveout to 2 GB automatically ($motivoFallback). Set BIOS UMA Frame Buffer Size to 2 GB (between 2 GB and 4 GB) manually during reboot."
  }

  $precisaReboot = [bool]($regAlteradoAgora -or $regReinicioPendente -or $umaMudouOuAgendou -or $bootForaFaixa)
  return [PSCustomObject]@{
    RegOk = $regFinalOk
    UmaMudouOuAgendou = $umaMudouOuAgendou
    PrecisaBiosManual = $precisaBiosManual
    PrecisaReboot = $precisaReboot
  }
}

if ($PSVersionTable.PSVersion.Major -lt 5) { Parar 'PowerShell 5.1 or newer is required.' }
$so = Get-CimInstance Win32_OperatingSystem
if ([int]$so.BuildNumber -lt 22000) { Parar "Windows 11 is required (found build $($so.BuildNumber))." }

$arquivoReg = Join-Path (Join-Path $Raiz 'installer') 'windows-unified-memory.reg'
$umaInicialBoot = Obter-UmaDedicadaBootadaGb
$regInicialOk = Testar-RegistroMemoriaUnificada
$estadoMem = [PSCustomObject]@{
  RegOk = $regInicialOk
  UmaMudouOuAgendou = $false
  PrecisaBiosManual = (($umaInicialBoot -lt 1.5) -or ($umaInicialBoot -gt 4.5))
  PrecisaReboot = [bool](($regInicialOk -and (Testar-ReinicioPendenteRegistroMemoria)) -or ($umaInicialBoot -lt 1.5) -or ($umaInicialBoot -gt 4.5))
}
if (-not $SkipRegistry) {
  $estadoMem = Configurar-MemoriaUnificadaWindows $arquivoReg
}

if ($ConfigureMemoryOnly) {
  Write-Host ''
  Write-Host '================================================================================'
  if ($estadoMem.RegOk -and (-not $estadoMem.PrecisaBiosManual)) {
    if ($estadoMem.PrecisaReboot) {
      Write-Host 'UNIFIED HOST MEMORY MODE STAGED — REBOOT WINDOWS ONCE NOW:'
      Write-Host '  - Registry (90% WDDM shared commit limit, 8 GiB CPU reserve, HAGS disabled): READY'
      Write-Host '  - AMD Variable Graphics Memory / UMA Carveout (2 GB): READY (no BIOS changes needed)'
      Write-Host "  After Windows boots, verify from ${Raiz}: .\napkin doctor"
    } else {
      Write-Host 'UNIFIED HOST MEMORY MODE IS ALREADY ACTIVE (no reboot required).'
    }
    Write-Host '================================================================================'
    exit 0
  }
  Write-Host 'ACTION STILL REQUIRED BEFORE REBOOTING:'
  if (-not $estadoMem.RegOk) {
    Write-Host "  - Run as Administrator: reg import `"$arquivoReg`""
  }
  if ($estadoMem.PrecisaBiosManual) {
    Write-Host '  - During reboot, set BIOS UMA Frame Buffer Size to 2 GB (between 2 GB and 4 GB).'
  }
  Write-Host '================================================================================'
  exit 1
}

$comoInstalarPython = 'Install it with: winget install -e --id Python.Python.3.12 (then open a new terminal).'
$lancador = Get-Command py -ErrorAction SilentlyContinue
if (-not $lancador) { Parar "Python launcher (py) not found. $comoInstalarPython" }
& py -3.12 -c "import sys" 2>$null
if ($LASTEXITCODE -ne 0) { Parar "Python 3.12 not found. $comoInstalarPython" }

Write-Host 'Checking hardware prerequisites before downloading packages'
Push-Location $Raiz
try {
  $envAnterior = $env:NAPKIN_ALLOW_PENDING_UNIFIED_MEMORY
  $env:NAPKIN_ALLOW_PENDING_UNIFIED_MEMORY = '1'
  try {
    & py -3.12 -m napkin doctor
    $codigoAntes = $LASTEXITCODE
  } finally {
    if ($null -eq $envAnterior) {
      Remove-Item Env:\NAPKIN_ALLOW_PENDING_UNIFIED_MEMORY -ErrorAction SilentlyContinue
    } else {
      $env:NAPKIN_ALLOW_PENDING_UNIFIED_MEMORY = $envAnterior
    }
  }
} finally {
  Pop-Location
}
if ($codigoAntes -ne 0) { Parar 'this machine does not meet the hardware requirements (see the FAIL lines above).' }

$ambiente = Join-Path $Raiz '.venv'
if (-not (Test-Path $ambiente)) {
  Write-Host "Creating $ambiente (Python 3.12)"
  & py -3.12 -m venv $ambiente
  if ($LASTEXITCODE -ne 0) { Parar 'could not create the virtual environment.' }
}
$python = Join-Path $ambiente 'Scripts\python.exe'

Write-Host 'Installing Python dependencies'
& $python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { Parar 'pip upgrade failed.' }
& $python -m pip install -r (Join-Path $Raiz 'requirements.txt')
if ($LASTEXITCODE -ne 0) { Parar 'pip install of requirements.txt failed.' }

Write-Host 'Installing NAPKIN into the environment (editable)'
& $python -m pip install --no-deps --editable $Raiz
if ($LASTEXITCODE -ne 0) { Parar 'pip install of NAPKIN failed.' }

$lancadorPip = Join-Path $ambiente 'Scripts\napkin.exe'
if (-not (Test-Path $lancadorPip)) { Parar "pip did not create $lancadorPip." }
Copy-Item -Force $lancadorPip (Join-Path $Raiz 'napkin.exe')

& $python -m napkin.rocm install
if ($LASTEXITCODE -ne 0) { Parar 'ROCm install failed.' }

Write-Host 'Checking this machine (including Unified Host Memory Mode gate)'
& $python -m napkin doctor
$codigoDoctor = $LASTEXITCODE

Write-Host 'Choosing the largest model that fits'
$envAnteriorPull = $env:NAPKIN_ALLOW_PENDING_UNIFIED_MEMORY
$env:NAPKIN_ALLOW_PENDING_UNIFIED_MEMORY = '1'
try {
  & $python -m napkin pull --recommend-only
  $codigoRec = $LASTEXITCODE
} finally {
  if ($null -eq $envAnteriorPull) {
    Remove-Item Env:\NAPKIN_ALLOW_PENDING_UNIFIED_MEMORY -ErrorAction SilentlyContinue
  } else {
    $env:NAPKIN_ALLOW_PENDING_UNIFIED_MEMORY = $envAnteriorPull
  }
}
if ($codigoRec -ne 0) { Parar 'no model fits this machine (see the doctor output above).' }

if ($estadoMem.PrecisaReboot -or $codigoDoctor -ne 0) {
  Write-Host ''
  Write-Host '================================================================================'
  Write-Host 'ACTION REQUIRED BEFORE RUNNING NAPKIN RESIDENT OR NAPKIN SERVE:'
  if (-not $estadoMem.RegOk) {
    Write-Host '  1. Import registry keys as Administrator: reg import installer\windows-unified-memory.reg'
  }
  if ($estadoMem.PrecisaBiosManual) {
    Write-Host '  - Reboot Windows and set BIOS UMA Frame Buffer Size to 2 GB (between 2 GB and 4 GB).'
  } elseif ($estadoMem.UmaMudouOuAgendou) {
    Write-Host '  - Reboot Windows once now (Registry 90% WDDM limit + 2 GB UMA Carveout are already staged; no BIOS changes needed).'
  } else {
    Write-Host '  - Reboot Windows once now to activate Unified Host Memory Mode.'
  }
  Write-Host "  - After rebooting, run from ${Raiz}: .\napkin doctor && .\napkin pull"
  Write-Host '================================================================================'
} else {
  Write-Host "Installation done. Next step (Quickstart step 2), from ${Raiz}: .\napkin pull"
  Write-Host 'After a git pull, run this installer again: a new version may need new Python packages.'
}
exit $codigoDoctor
