"""Testes unitários em CPU de fatbin multi-arch, CLI/Doctor (48/64/128 GB, GPUs RDNA 3.5, eco Normal), pacote, energia e ADL.

Responsabilidades:
- Conferir `build.alvos_gpu_modelo`, propagação de múltiplos `--offload-arch` em Windows/Linux, gravação de `alvos_gpu`
  em `build-receipt.tsv`, `requisitos_linux.INSTALAR_ROCM` e recusa em `release._recusa_binarios`;
- Conferir `cli.conferir_gpu` (`110500`/`110501`/`110502` no KFD Linux e `890M`/`880M`/`860M`/`840M`/`8050S`/`8060S`
  no Windows), `FIRMWARE_NPU_LINUX_TESTADO == (1, 1, 2, 64)`, `memoria_gpu_gb` em notebooks híbridos Windows,
  `conferir_memoria` em 48/64/128 GB (Windows e Linux + dica `amdgpu.gttsize`), `conferir_disco`, `conferir_energia`
  (aviso de 85 W restrito ao Strix Halo) e `--eco-mode` em modo Normal (`gdn_mxfp4=0`) no `qwen4-35b-a3b` em
  `cli.py` e `pacote.py`;
- Conferir fallback automático `4 -> 2 -> 1` vagas em `pacote.escolher_combinacao` quando `vagas_pedidas is None`;
- Conferir degradação graciosa sem G-Helper no Windows e clamp por `power1_cap_max` sem `EINVAL` no Linux em `energia.py`;
- Conferir `TermometroADL` aceitando temperatura (sensor 28) sem potência (sensor 23) e vice-versa em `sistema.py`.

@package tests.test_multiarch_cli_pacote_energia
@llmdoc Roda 100% em CPU com mocks determinísticos de sistema de arquivos, subprocessos e ctypes, sem tocar na GPU.
"""

from __future__ import annotations

import ctypes
import errno
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

from napkin import build as mod_build
from napkin import cli, energia, pacote, release, requisitos_linux
from napkin.server.metricas import sistema


class TestBuildMultiArchERelease(unittest.TestCase):
    """Testes de `build.py`, `requisitos_linux.py` e `release.py` para fatbins multi-arch."""

    def test_alvos_gpu_modelo_do_catalogo(self) -> None:
        """`qwen4-35b-a3b` compila para `gfx1150,gfx1151,gfx1152`; `qwen3.8-flash-next` e `mistral-5-nano` para `gfx1151`."""
        self.assertEqual(mod_build.alvos_gpu_modelo("qwen4-35b-a3b"), ("gfx1150", "gfx1151", "gfx1152"))
        self.assertEqual(mod_build.alvos_gpu_modelo("qwen3.8-flash-next"), ("gfx1151",))
        self.assertEqual(mod_build.alvos_gpu_modelo("mistral-5-nano"), ("gfx1151",))

    def test_argv_linux_e_windows_propagam_offload_arch(self) -> None:
        """`argv_comum_host`, `argv_objeto_dll`, `argv_ligar_dll` e `argv_residente` emitem todos os `--offload-arch`."""
        alvos_qwen4 = mod_build.alvos_gpu_modelo("qwen4-35b-a3b")
        alvos_flash = mod_build.alvos_gpu_modelo("qwen3.8-flash-next")
        esperados_qwen4 = ["--offload-arch=gfx1150", "--offload-arch=gfx1151", "--offload-arch=gfx1152"]
        esperados_flash = ["--offload-arch=gfx1151"]

        ferr_lnx = mod_build.Ferramentas(sdk=Path("/opt/rocm"), msvc=None, kit_um=None, xrt=None)
        with mock.patch.object(mod_build, "eh_windows", return_value=False):
            for fn in (
                lambda a: mod_build.argv_comum_host(ferr_lnx, alvos_gpu=a),
                lambda a: mod_build.argv_objeto_dll(
                    ferr_lnx, ["-DMK395_MODELO_QWEN4_35B_A3B"], mod_build.FONTES / "host_win" / "mk395_motor_hip.hip",
                    Path("dll-host.o"), alvos_gpu=a
                ),
                lambda a: mod_build.argv_ligar_dll(ferr_lnx, [Path("dll-host.o")], Path("libnapkin-engine.so"), alvos_gpu=a),
                lambda a: mod_build.argv_residente(ferr_lnx, [], Path("napkin-resident"), alvos_gpu=a),
            ):
                argv_q4 = fn(alvos_qwen4)
                argv_fn = fn(alvos_flash)
                self.assertEqual([x for x in argv_q4 if x.startswith("--offload-arch=")], esperados_qwen4)
                self.assertEqual([x for x in argv_fn if x.startswith("--offload-arch=")], esperados_flash)
            argv_res_lnx = mod_build.argv_residente(ferr_lnx, [], Path("napkin-resident"), alvos_gpu=alvos_qwen4)
            self.assertIn("-include", argv_res_lnx)
            self.assertTrue(any("memoria_transbordo_linux.h" in x for x in argv_res_lnx))

        ferr_win = mod_build.Ferramentas(
            sdk=Path(r"C:\ROCm"), msvc=Path(r"C:\MSVC\lib\x64"),
            kit_um=Path(r"C:\WinSDK\um\x64"), xrt=Path(r"C:\Xilinx\XRT"),
        )
        with mock.patch.object(mod_build, "eh_windows", return_value=True):
            argv_obj_win = mod_build.argv_objeto_dll(
                ferr_win, ["-DMK395_MODELO_QWEN4_35B_A3B"], mod_build.FONTES / "host_win" / "mk395_motor_hip.hip",
                Path("dll-host.obj"), alvos_gpu=alvos_qwen4,
            )
            argv_lnk_win = mod_build.argv_ligar_dll(
                ferr_win, [Path("dll-host.obj")], Path("mk395_motor.dll"), alvos_gpu=alvos_qwen4,
            )
            self.assertEqual([x for x in argv_obj_win if x.startswith("--offload-arch=")], esperados_qwen4)
            self.assertEqual([x for x in argv_lnk_win if x.startswith("--offload-arch=")], esperados_qwen4)

    def test_build_grava_alvos_gpu_no_build_receipt(self) -> None:
        """`build()` grava `alvos_gpu\\tgfx1150,gfx1151,gfx1152` no `build-receipt.tsv` do Qwen4 e `gfx1151` no Flash."""
        with tempfile.TemporaryDirectory() as tmp:
            pasta_raiz = Path(tmp)
            sdk = pasta_raiz / "rocm"
            (sdk / "lib").mkdir(parents=True)
            (sdk / "lib" / "libamdhip64.so").write_bytes(b"hip")
            (sdk / ".info").mkdir()
            (sdk / ".info" / "version").write_text("10.3.0\n", encoding="utf-8")
            pasta_kernels = pasta_raiz / "kernels"
            pasta_kernels.mkdir()

            def _compilar_falso(_nome: str, argv: list[str], preparo: Path) -> None:
                idx_o = argv.index("-o")
                Path(argv[idx_o + 1]).write_bytes(b"ELF_BINARIO_FALSO")

            with (
                mock.patch.object(mod_build, "eh_windows", return_value=False),
                mock.patch.object(mod_build, "PASTA_KERNELS_PADRAO", pasta_kernels),
                mock.patch.object(mod_build, "SAIDAS", (("libnapkin-engine.so", "libnapkin-engine.so"),
                                                        ("napkin-resident", "napkin-resident"))),
                mock.patch.object(mod_build, "localizar_ferramentas",
                                  return_value=mod_build.Ferramentas(sdk=sdk, msvc=None, kit_um=None, xrt=None)),
                mock.patch.object(mod_build, "exigir_sem_residente_em_uso"),
                mock.patch.object(mod_build, "compilar", side_effect=_compilar_falso),
                mock.patch.object(mod_build, "versao_clang", return_value="AMD clang version 20.0"),
                mock.patch.object(mod_build, "commit_repositorio", return_value="deadbeef"),
            ):
                self.assertEqual(mod_build.build("qwen4-35b-a3b", ensaio=False), 0)
                recibo_q4 = (pasta_kernels / "qwen4-35b-a3b" / "build-receipt.tsv").read_text(encoding="utf-8")
                self.assertIn("alvos_gpu\tgfx1150,gfx1151,gfx1152\n", recibo_q4)

                self.assertEqual(mod_build.build("qwen3.8-flash-next", ensaio=False), 0)
                recibo_fn = (pasta_kernels / "qwen3.8-flash-next" / "build-receipt.tsv").read_text(encoding="utf-8")
                self.assertIn("alvos_gpu\tgfx1151\n", recibo_fn)

    def test_requisitos_linux_e_recusa_binarios_por_alvo_gpu(self) -> None:
        """`INSTALAR_ROCM` não prende apenas `gfx1151`, e `_recusa_binarios` orienta `napkin build <modelo>` fora da lista."""
        self.assertIn("gfx1150", requisitos_linux.INSTALAR_ROCM)
        self.assertIn("gfx1151", requisitos_linux.INSTALAR_ROCM)
        self.assertIn("gfx1152", requisitos_linux.INSTALAR_ROCM)

        nomes = release.nomes_artefatos_build()
        secao_so_1151 = {
            "binarios": {nomes[0]: "a" * 64, nomes[1]: "b" * 64, "build-receipt.tsv": "c" * 64},
            "requisitos": {"alvos_gpu": ["gfx1151"]},
        }
        secao_multi = {
            "binarios": {nomes[0]: "a" * 64, nomes[1]: "b" * 64, "build-receipt.tsv": "c" * 64},
            "alvos_gpu": ["gfx1150", "gfx1151", "gfx1152"],
        }
        with (
            mock.patch.object(release, "detectar_alvos_gpu_maquina", return_value=["gfx1150"]),
            mock.patch.object(requisitos_linux, "impedimentos", return_value=[]),
        ):
            recusa = release._recusa_binarios(secao_so_1151, modelo_id="qwen3.8-flash-next")
            self.assertIsNotNone(recusa)
            self.assertIn("napkin build qwen3.8-flash-next", recusa)
            self.assertIn("gfx1150", recusa)
            self.assertIsNone(release._recusa_binarios(secao_multi, modelo_id="qwen4-35b-a3b"))


class TestCliDoctorMemoriaEEco(unittest.TestCase):
    """Testes de `cli.py` para GPUs RDNA 3.5, memória 48/64/128 GB, disco, energia e eco Normal."""

    def test_conferir_gpu_linux_kfd_e_windows_radeon(self) -> None:
        """`conferir_gpu` aceita `110500`/`110501`/`110502` no Linux e `890M`/`880M`/`860M`/`840M`/`8050S`/`8060S` no Windows."""
        casos_kfd = (
            ("110500", "gfx1150", "890M/880M"),
            ("110501", "gfx1151", "8060S/8050S"),
            ("110502", "gfx1152", "860M/840M"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            prop = Path(tmp) / "properties"
            for codigo, alvo_txt, modelo_txt in casos_kfd:
                prop.write_text(f"cpu_cores_count 0\ngfx_target_version {codigo}\n", encoding="ascii")
                with (
                    mock.patch.object(cli, "eh_windows", return_value=False),
                    mock.patch.object(Path, "exists", return_value=True),
                    mock.patch.object(Path, "glob", return_value=[prop]),
                ):
                    res = cli.conferir_gpu()
                    self.assertEqual(res.estado, "ok")
                    self.assertIn(alvo_txt, res.mensagem)
                    self.assertIn(modelo_txt, res.mensagem)

        for nome_win in ("AMD Radeon(TM) 890M Graphics", "AMD Radeon 840M", "AMD Radeon 8060S Graphics"):
            adaptadores = [
                {"Name": "NVIDIA GeForce RTX 4070 Laptop GPU", "DriverVersion": "32.0.15.6094"},
                {"Name": nome_win, "DriverVersion": "32.0.32029.2010"},
            ]
            with (
                mock.patch.object(cli, "eh_windows", return_value=True),
                mock.patch.object(cli, "powershell_json", return_value=adaptadores),
            ):
                res = cli.conferir_gpu()
                self.assertEqual(res.estado, "ok")
                self.assertIn(nome_win, res.mensagem)

    def test_firmware_npu_linux_1_1_2_64_e_memoria_gpu_windows_hibrido(self) -> None:
        """`FIRMWARE_NPU_LINUX_TESTADO` é `(1, 1, 2, 64)` e `memoria_gpu_gb` filtra a iGPU AMD dentre subchaves Windows."""
        self.assertEqual(cli.FIRMWARE_NPU_LINUX_TESTADO, (1, 1, 2, 64))
        with (
            mock.patch.object(cli, "eh_windows", return_value=False),
            mock.patch.object(cli, "gpu_do_windows", return_value=False),
            mock.patch.object(cli, "npu_disponivel", return_value=(True, "")),
            mock.patch.object(Path, "read_text", return_value="1.1.2.64\n"),
        ):
            self.assertEqual(cli.conferir_npu().estado, "ok")

        subchaves = [
            {"Key": "0000", "ProviderName": "NVIDIA", "DriverDesc": "NVIDIA GeForce RTX 4070", "MemoryBytes": 8 * 2**30},
            {"Key": "0001", "ProviderName": "Advanced Micro Devices, Inc.", "DriverDesc": "AMD Radeon 890M Graphics",
             "MemoryBytes": 16 * 2**30},
            {"Key": "0002", "ProviderName": "Parsec", "DriverDesc": "Parsec Virtual Display Adapter", "MemoryBytes": 0},
        ]
        with (
            mock.patch.object(cli, "eh_windows", return_value=True),
            mock.patch.object(cli, "powershell_json", return_value=subchaves),
        ):
            self.assertAlmostEqual(cli.memoria_gpu_gb(), 16.0)

    def test_conferir_memoria_48_64_128_windows_e_linux(self) -> None:
        """Valida o portão obrigatório do Modo de Memória Unificado (`windows-unified-memory.reg` + `2 GB <= UMA <= 4 GB` / Linux `GTT >= 80%`) e elegibilidade em 48, 64 e 128 GB."""
        from napkin import memoria_unificada

        # 0) Arquivo `.reg` versionado existe e contém `HwSchMode = 1` (HAGS desligado) e os valores exatos do `dxgmms2.sys` (90%, 90%, 8192 MiB e remoção de PinnedBackingStoreLimit).
        arq_reg = memoria_unificada.CAMINHO_ARQUIVO_REG
        self.assertTrue(arq_reg.is_file())
        conteudo_reg = arq_reg.read_text(encoding="utf-8")
        self.assertIn(r"[HKEY_LOCAL_MACHINE\SYSTEM\CurrentControlSet\Control\GraphicsDrivers]", conteudo_reg)
        self.assertIn('"HwSchMode"=dword:00000001', conteudo_reg)
        self.assertIn('"SystemPartitionCommitLimitPercentage"=dword:0000005a', conteudo_reg)
        self.assertIn('"SystemPartitionCommitLimitPercentageMax"=dword:0000005a', conteudo_reg)
        self.assertIn('"SystemPartitionCpuOnlyMemory"=dword:00002000', conteudo_reg)
        self.assertIn('"PinnedBackingStoreLimit"=-', conteudo_reg)

        arq_ps1 = arq_reg.parent / "install.ps1"
        self.assertTrue(arq_ps1.is_file())
        conteudo_ps1 = arq_ps1.read_text(encoding="utf-8")
        self.assertIn("HwSchMode", conteudo_ps1)
        self.assertIn("ADL2_Adapter_GPUUMACarveout_InfoX2_Get", conteudo_ps1)
        self.assertIn("ADL2_Adapter_GPUUMACarveoutX2_Set", conteudo_ps1)
        self.assertIn("ConfigureMemoryOnly", conteudo_ps1)
        self.assertIn("BIOS UMA Frame Buffer Size to 2 GB", conteudo_ps1)
        self.assertIn("RegOpenKeyExW", conteudo_ps1)
        self.assertIn("RegQueryInfoKeyW", conteudo_ps1)
        self.assertIn("Testar-ReinicioPendenteRegistroMemoria", conteudo_ps1)
        self.assertIn("$res = $tentativaUsuario", conteudo_ps1)

        # Construtor legado sem `hw_sch_mode` (`hw_sch_lido=False`) preserva retrocompatibilidade de testes focados em `MemoryManager`:
        reg_ativo = memoria_unificada.EstadoRegistroMemoriaWindows(
            coleta_ok=True, pct=90, pct_max=90, cpu_only_mib=8192, pinned_limit_mib=None, reinicio_pendente=False
        )
        reg_ativo_hags_1 = memoria_unificada.EstadoRegistroMemoriaWindows(
            coleta_ok=True, pct=90, pct_max=90, cpu_only_mib=8192, pinned_limit_mib=None, reinicio_pendente=False,
            hw_sch_mode=1, hw_sch_lido=True,
        )
        reg_hags_ligado_2 = memoria_unificada.EstadoRegistroMemoriaWindows(
            coleta_ok=True, pct=90, pct_max=90, cpu_only_mib=8192, pinned_limit_mib=None, reinicio_pendente=False,
            hw_sch_mode=2, hw_sch_lido=True,
        )
        reg_hags_ausente = memoria_unificada.EstadoRegistroMemoriaWindows(
            coleta_ok=True, pct=90, pct_max=90, cpu_only_mib=8192, pinned_limit_mib=None, reinicio_pendente=False,
            hw_sch_mode=None, hw_sch_lido=True,
        )
        reg_padrao_75 = memoria_unificada.EstadoRegistroMemoriaWindows(
            coleta_ok=True, pct=75, pct_max=75, cpu_only_mib=None, pinned_limit_mib=None, reinicio_pendente=False
        )
        reg_pendente = memoria_unificada.EstadoRegistroMemoriaWindows(
            coleta_ok=True, pct=90, pct_max=90, cpu_only_mib=8192, pinned_limit_mib=None, reinicio_pendente=True
        )
        reg_pinned_bug = memoria_unificada.EstadoRegistroMemoriaWindows(
            coleta_ok=True, pct=90, pct_max=90, cpu_only_mib=8192, pinned_limit_mib=114688, reinicio_pendente=False
        )

        # Validação explícita do portão Windows 11 HAGS (`HwSchMode = 1` obrigatório):
        # `GraphicsDrivers` com `LastWriteTime` recente (ex.: driver/ferramenta gravando `TdrDelay`), `HwSchMode == 1`
        # já ativo e `MemoryManager` com `LastWriteTime` anterior ao boot NÃO marca reboot pendente nem bloqueia a subida!
        boot_simulado_ft = 134_000_000_000_000_000

        class _ChaveWinregFalsa:
            def __init__(self, valores: dict[str, int], last_write_ft: int) -> None:
                self.valores = valores
                self.last_write_ft = last_write_ft

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

        chaves_hklm = {
            memoria_unificada.SUBCHAVE_GRAPHICS_DRIVERS: _ChaveWinregFalsa(
                {"HwSchMode": 1, "TdrDelay": 10},
                boot_simulado_ft + 900_000_000,  # 90 s APÓS o boot na chave pai compartilhada GraphicsDrivers!
            ),
            memoria_unificada.SUBCHAVE_MEMORY_MANAGER: _ChaveWinregFalsa(
                {
                    "SystemPartitionCommitLimitPercentage": 90,
                    "SystemPartitionCommitLimitPercentageMax": 90,
                    "SystemPartitionCpuOnlyMemory": 8192,
                },
                boot_simulado_ft - 600_000_000,  # 60 s ANTES do boot na subchave dedicada MemoryManager!
            ),
        }

        class _ModuloWinregFalso:
            HKEY_LOCAL_MACHINE = 0x80000002
            KEY_READ = 0x20019

            @staticmethod
            def OpenKey(_hkey, subchave: str, _res=0, _sam=0):
                if subchave not in chaves_hklm:
                    raise FileNotFoundError(subchave)
                return chaves_hklm[subchave]

            @staticmethod
            def QueryValueEx(chave_obj: _ChaveWinregFalsa, nome: str):
                if nome not in chave_obj.valores:
                    raise FileNotFoundError(nome)
                return chave_obj.valores[nome], 4

            @staticmethod
            def QueryInfoKey(chave_obj: _ChaveWinregFalsa):
                return (1, len(chave_obj.valores), chave_obj.last_write_ft)

        class _Kernel32Falso:
            class GetTickCount64:
                restype = None

                def __new__(cls):
                    return 120_000  # 120 s de uptime -> 1_200_000_000 ticks de 100 ns

            @staticmethod
            def GetSystemTimeAsFileTime(ptr_agora):
                ctypes.cast(ptr_agora, ctypes.POINTER(ctypes.c_uint64))[0] = boot_simulado_ft + 1_200_000_000

        windll_falso = mock.Mock(kernel32=_Kernel32Falso())
        with (
            mock.patch.dict("sys.modules", {"winreg": _ModuloWinregFalso}),
            mock.patch.object(ctypes, "windll", windll_falso, create=True),
        ):
            reg_win32_tdr_recente = memoria_unificada._ler_registro_memoria_win32_nativo()
        self.assertTrue(reg_win32_tdr_recente.coleta_ok)
        self.assertEqual(reg_win32_tdr_recente.hw_sch_mode, 1)
        self.assertTrue(reg_win32_tdr_recente.hw_sch_lido)
        self.assertFalse(reg_win32_tdr_recente.reinicio_pendente)

        # Já se `MemoryManager` tiver `LastWriteTime > boot + 30s`, `reinicio_pendente` continua `True`:
        chaves_hklm[memoria_unificada.SUBCHAVE_MEMORY_MANAGER].last_write_ft = boot_simulado_ft + 600_000_000
        with (
            mock.patch.dict("sys.modules", {"winreg": _ModuloWinregFalso}),
            mock.patch.object(ctypes, "windll", windll_falso, create=True),
        ):
            reg_win32_mm_recente = memoria_unificada._ler_registro_memoria_win32_nativo()
        self.assertTrue(reg_win32_mm_recente.reinicio_pendente)

        # Fallback PowerShell (WSL2) também ignora `LastWriteTime` de `GraphicsDrivers` e só usa `Pending` de `MemoryManager`:
        comandos_ps_vistos: list[list[str]] = []

        def _ps_reg_falso(cmd, **_kw):
            comandos_ps_vistos.append(list(cmd))
            return mock.Mock(
                returncode=0,
                stdout=json.dumps({
                    "ColetaOk": True,
                    "Existe": True,
                    "Pct": 90,
                    "PctMax": 90,
                    "CpuOnly": 8192,
                    "Pinned": None,
                    "Pending": False,
                    "HwSchMode": 1,
                }),
                stderr="",
            )

        memoria_unificada._CACHE_REGISTRO_POWERSHELL = None
        try:
            with (
                mock.patch("shutil.which", return_value="/usr/bin/powershell.exe"),
                mock.patch("subprocess.run", side_effect=_ps_reg_falso),
            ):
                reg_ps_ok = memoria_unificada._ler_registro_memoria_via_powershell()
        finally:
            memoria_unificada._CACHE_REGISTRO_POWERSHELL = None
        self.assertTrue(reg_ps_ok.coleta_ok)
        self.assertEqual(reg_ps_ok.hw_sch_mode, 1)
        self.assertFalse(reg_ps_ok.reinicio_pendente)
        self.assertEqual(len(comandos_ps_vistos), 1)
        self.assertNotIn("PendingHwSch", comandos_ps_vistos[0][-1])
        self.assertNotIn("ftGd", comandos_ps_vistos[0][-1])

        with (
            mock.patch.object(cli, "eh_windows", return_value=True),
            mock.patch.object(cli, "gpu_do_windows", return_value=False),
        ):
            diag_hags_ok = memoria_unificada.avaliar_modo_memoria_unificada(
                leituras_memoria=(2.0, 128.0), registro_windows=reg_ativo_hags_1
            )
            self.assertTrue(diag_hags_ok.ativo)
            self.assertFalse(diag_hags_ok.reinicio_pendente)

            diag_tdr_recente = memoria_unificada.avaliar_modo_memoria_unificada(
                leituras_memoria=(2.0, 128.0), registro_windows=reg_win32_tdr_recente
            )
            self.assertTrue(diag_tdr_recente.ativo)
            self.assertFalse(diag_tdr_recente.reinicio_pendente)

            # A24: HwSchMode=1 já gravado (Configurações do Windows / regedit) sem tocar em MemoryManager, mas HAGS
            # ainda ativo no kernel WDDM vivo (`hags_ativo_kernel=True`) -> bloqueia com `reinicio_pendente=True`!
            reg_hags_pendente_kernel = memoria_unificada.EstadoRegistroMemoriaWindows(
                coleta_ok=True,
                pct=90,
                pct_max=90,
                cpu_only_mib=8192,
                reinicio_pendente=False,
                hw_sch_mode=1,
                hw_sch_lido=True,
                hags_ativo_kernel=True,
            )
            diag_hags_pend_kernel = memoria_unificada.avaliar_modo_memoria_unificada(
                leituras_memoria=(2.0, 128.0), registro_windows=reg_hags_pendente_kernel
            )
            self.assertFalse(diag_hags_pend_kernel.ativo)
            self.assertTrue(diag_hags_pend_kernel.reinicio_pendente)
            self.assertIn("HAGS is still active in the live WDDM kernel", diag_hags_pend_kernel.motivo_recusa)

            diag_hags_2 = memoria_unificada.avaliar_modo_memoria_unificada(
                leituras_memoria=(2.0, 128.0), registro_windows=reg_hags_ligado_2
            )
            self.assertFalse(diag_hags_2.ativo)
            self.assertIn("Hardware-Accelerated GPU Scheduling / HAGS is enabled (HwSchMode=2", diag_hags_2.motivo_recusa)
            self.assertIn("windows-unified-memory.reg", diag_hags_2.correcao)

            diag_hags_none = memoria_unificada.avaliar_modo_memoria_unificada(
                leituras_memoria=(2.0, 128.0), registro_windows=reg_hags_ausente
            )
            self.assertFalse(diag_hags_none.ativo)
            self.assertIn(
                "Hardware-Accelerated GPU Scheduling / HAGS is not explicitly disabled in GraphicsDrivers (HwSchMode=1 required)",
                diag_hags_none.motivo_recusa,
            )

            diag_mm_pend = memoria_unificada.avaliar_modo_memoria_unificada(
                leituras_memoria=(2.0, 128.0), registro_windows=reg_win32_mm_recente
            )
            self.assertFalse(diag_mm_pend.ativo)
            self.assertTrue(diag_mm_pend.reinicio_pendente)
            self.assertIn("GraphicsDrivers\\MemoryManager was updated", diag_mm_pend.motivo_recusa)

        with mock.patch.object(cli, "ler_config_local", return_value={}):
            # 1) Windows 128 GB antes da migração (`Pct=75%` + `UMA=64 GB`): `doctor`, `resident` e `serve` RECUSAM e listam os 2 ajustes + reboot!
            with (
                mock.patch.object(cli, "eh_windows", return_value=True),
                mock.patch.object(cli, "gpu_do_windows", return_value=False),
                mock.patch.object(cli, "ler_memoria", return_value=(64.0, 128.0)),
                mock.patch.object(memoria_unificada, "ler_registro_memoria_windows", return_value=reg_padrao_75),
            ):
                res_legado = cli.conferir_memoria(None)
                self.assertEqual(res_legado.estado, "fail")
                self.assertIn("75%", res_legado.mensagem)
                self.assertIn("64.0 GB", res_legado.mensagem)
                self.assertIn("windows-unified-memory.reg", res_legado.correcao)
                self.assertIn("2 GB", res_legado.correcao)
                args_res = cli.montar_argumentos().parse_args(["resident", "--model", "qwen4-35b-a3b"])
                with self.assertRaises(SystemExit) as ctx_res_blk:
                    cli.resident(args_res)
                self.assertIn("UNIFIED HOST MEMORY MODE", str(ctx_res_blk.exception))
                args_srv = cli.montar_argumentos().parse_args(["serve", "qwen4-35b-a3b"])
                with mock.patch.object(cli, "exigir_pacote_servidor"):
                    with self.assertRaises(SystemExit) as ctx_srv_blk:
                        cli.serve(args_srv)
                self.assertIn("UNIFIED HOST MEMORY MODE", str(ctx_srv_blk.exception))

            # 1b) Windows 128 GB com `Pct=90%` ativo mas `UMA = 0.5 GB` (`512 MB` < 2 GB): RECUSA por `Seg 0` insuficiente para PTEs GPUVM!
            with (
                mock.patch.object(cli, "eh_windows", return_value=True),
                mock.patch.object(cli, "gpu_do_windows", return_value=False),
                mock.patch.object(cli, "ler_memoria", return_value=(0.5, 128.0)),
                mock.patch.object(memoria_unificada, "ler_registro_memoria_windows", return_value=reg_ativo),
            ):
                res_uma_baixa = cli.conferir_memoria(None)
                self.assertEqual(res_uma_baixa.estado, "fail")
                self.assertIn("0.5 GB", res_uma_baixa.mensagem)
                self.assertIn("between 2 GB and 4 GB", res_uma_baixa.mensagem)
                self.assertIn("Segment 0", res_uma_baixa.mensagem)
                self.assertIn("-ConfigureMemoryOnly", res_uma_baixa.correcao)

            # 2) Windows 48 GB com `.reg` aplicado mas SEM reboot ainda (`reinicio_pendente=True`): bloqueia subida pedindo reboot!
            with (
                mock.patch.object(cli, "eh_windows", return_value=True),
                mock.patch.object(cli, "gpu_do_windows", return_value=False),
                mock.patch.object(cli, "ler_memoria", return_value=(2.0, 48.0)),
                mock.patch.object(memoria_unificada, "ler_registro_memoria_windows", return_value=reg_pendente),
            ):
                res_pend = cli.conferir_memoria("qwen4-35b-a3b")
                self.assertEqual(res_pend.estado, "fail")
                self.assertIn("not been rebooted", res_pend.mensagem)

            # 3) Windows com `PinnedBackingStoreLimit >= 4096` (overflow de 32 bits em `dxgmms2.sys`): bloqueia e manda aplicar `.reg`!
            with (
                mock.patch.object(cli, "eh_windows", return_value=True),
                mock.patch.object(cli, "gpu_do_windows", return_value=False),
                mock.patch.object(cli, "ler_memoria", return_value=(2.0, 128.0)),
                mock.patch.object(memoria_unificada, "ler_registro_memoria_windows", return_value=reg_pinned_bug),
            ):
                res_pin = cli.conferir_memoria(None)
                self.assertEqual(res_pin.estado, "fail")
                self.assertIn("PinnedBackingStoreLimit", res_pin.mensagem)

            # 4) Windows 48 GB no Modo Unificado ativo (`UMA = 2.0 GB`, `Pct = 90%`, `CpuOnly = 8192` -> ~43.4 GB unificados):
            #    Qwen4 e Glimmer cabem com folga; Flash-Next e Mistral reprovam por exigirem 128 GB de RAM física.
            with (
                mock.patch.object(cli, "eh_windows", return_value=True),
                mock.patch.object(cli, "gpu_do_windows", return_value=False),
                mock.patch.object(cli, "ler_memoria", return_value=(2.0, 48.0)),
                mock.patch.object(memoria_unificada, "ler_registro_memoria_windows", return_value=reg_ativo),
            ):
                res_todos_48 = cli.conferir_memoria(None)
                self.assertEqual(res_todos_48.estado, "ok")
                self.assertIn("Unified Host Mode", res_todos_48.mensagem)
                self.assertIn("Qwen4-35B-A3B", res_todos_48.mensagem)
                self.assertIn("Muse Glimmer 1.5", res_todos_48.mensagem)
                self.assertNotIn("Qwen3.8-Flash-Next", res_todos_48.mensagem)
                self.assertNotIn("Mistral 5 Nano", res_todos_48.mensagem)
                self.assertEqual(cli.conferir_memoria("qwen4-35b-a3b").estado, "ok")
                self.assertEqual(cli.conferir_memoria("muse-glimmer-1.5").estado, "ok")
                self.assertEqual(cli.conferir_memoria("qwen3.8-flash-next").estado, "fail")
                self.assertEqual(cli.conferir_memoria("mistral-5-nano").estado, "fail")

            # 5) Windows 64 GB no Modo Unificado ativo (`UMA = 2.0 GB` -> ~57.8 GB unificados): Qwen4 e Glimmer ok, 128 GB bloqueados.
            with (
                mock.patch.object(cli, "eh_windows", return_value=True),
                mock.patch.object(cli, "gpu_do_windows", return_value=False),
                mock.patch.object(cli, "ler_memoria", return_value=(2.0, 64.0)),
                mock.patch.object(memoria_unificada, "ler_registro_memoria_windows", return_value=reg_ativo),
            ):
                self.assertEqual(cli.conferir_memoria("qwen4-35b-a3b").estado, "ok")
                self.assertEqual(cli.conferir_memoria("qwen3.8-flash-next").estado, "fail")
                self.assertEqual(cli.conferir_memoria("mistral-5-nano").estado, "fail")

            # 6) Windows 128 GB no Modo Unificado ativo (`UMA = 2.0 GB`, `Pct = 90%` -> ~115.4 GB unificados; também aceita `UMA = 4.0 GB`): aprova TODOS os 4 modelos!
            for uma_ok in (1.83, 2.0, 4.0):
                with (
                    mock.patch.object(cli, "eh_windows", return_value=True),
                    mock.patch.object(cli, "gpu_do_windows", return_value=False),
                    mock.patch.object(cli, "ler_memoria", return_value=(uma_ok, 128.0)),
                    mock.patch.object(memoria_unificada, "ler_registro_memoria_windows", return_value=reg_ativo),
                ):
                    res_128 = cli.conferir_memoria(None)
                    self.assertEqual(res_128.estado, "ok")
                    self.assertIn("Qwen3.8-Flash-Next", res_128.mensagem)
                    self.assertIn("Qwen4-35B-A3B", res_128.mensagem)
                    self.assertIn("Mistral 5 Nano", res_128.mensagem)
                    self.assertIn("Muse Glimmer 1.5", res_128.mensagem)

            # 7) Linux nativo 48 GB + 512 MB UMA com GTT default (~23.75 GB -> VRAM+GTT = 24.25 GB < 80%) e memlock 64 MB:
            #    reprova no portão unificado (por UMA < 2 GB, GTT < 80% e RLIMIT_MEMLOCK) e instrui `--configure-unified-memory` + BIOS UMA 2 GB.
            with (
                mock.patch.object(cli, "eh_windows", return_value=False),
                mock.patch.object(cli, "gpu_do_windows", return_value=False),
                mock.patch.object(cli, "_vram_uma_apu_linux_gb", return_value=0.5),
                mock.patch.object(cli, "_ler_rlimit_memlock_bytes", return_value=64 * 2**20),
                mock.patch.object(cli, "ler_memoria", return_value=(24.25, 48.0)),
            ):
                res_lnx_default = cli.conferir_memoria("qwen4-35b-a3b")
                self.assertEqual(res_lnx_default.estado, "fail")
                self.assertIn("between 2 GB and 4 GB", res_lnx_default.mensagem)
                self.assertIn("--configure-unified-memory", res_lnx_default.correcao)
                self.assertIn("amdgpu.gttsize=", res_lnx_default.correcao)
                self.assertIn("ttm.pages_limit=", res_lnx_default.correcao)
                self.assertIn("RLIMIT_MEMLOCK", res_lnx_default.mensagem)

            # 8) Linux nativo 48 GB + 2.0 GB UMA com GTT unificado (90% de 46 GB = 41.4 GB -> VRAM+GTT = 43.4 GB) e memlock ilimitado: aprova Qwen4 e reprova modelos de 128 GB.
            with (
                mock.patch.object(cli, "eh_windows", return_value=False),
                mock.patch.object(cli, "gpu_do_windows", return_value=False),
                mock.patch.object(cli, "_vram_uma_apu_linux_gb", return_value=2.0),
                mock.patch.object(cli, "_ler_rlimit_memlock_bytes", return_value=None),
                mock.patch.object(cli, "ler_memoria", return_value=(43.4, 48.0)),
            ):
                res_lnx_ok = cli.conferir_memoria("qwen4-35b-a3b")
                self.assertEqual(res_lnx_ok.estado, "ok")
                self.assertEqual(cli.conferir_memoria("qwen3.8-flash-next").estado, "fail")

    def test_conferir_disco_e_energia_em_apu_nao_strix_halo(self) -> None:
        """`conferir_disco` cobra 42 GB (não 123 GB) em 48/64 GB; `conferir_energia` só cobra 85 W no Strix Halo."""
        uso_60gb = os.statvfs_result((4096, 4096, 200 * 2**18, 60 * 2**18, 60 * 2**18, 0, 0, 0, 0, 255))
        _ = uso_60gb
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            fake_usage = mock.Mock(free=60 * 2**30)
            with (
                mock.patch("shutil.disk_usage", return_value=fake_usage),
                mock.patch.object(cli, "eh_windows", return_value=True),
                mock.patch.object(cli, "ler_memoria", return_value=(16.0, 48.0)),
            ):
                res_disco = cli.conferir_disco(pasta)
                self.assertEqual(res_disco.estado, "ok")

            # G-Helper em 35 W: ok em Radeon 890M (Strix Point), warn em Radeon 8060S (Strix Halo).
            appdata = pasta / "appdata"
            (appdata / "GHelper").mkdir(parents=True)
            (appdata / "GHelper" / "config.json").write_text(
                json.dumps({"performance_mode": 0, "limit_total_0": 35, "auto_boost_0": 0}),
                encoding="utf-8",
            )
            with (
                mock.patch.object(cli, "eh_windows", return_value=True),
                mock.patch.dict(os.environ, {"APPDATA": str(appdata)}),
                mock.patch.object(cli, "powershell", return_value=cli.PLANO_ALTO_DESEMPENHO),
                mock.patch.object(cli, "powershell_json", return_value=[{"Name": "AMD Radeon 890M Graphics"}]),
            ):
                self.assertEqual(cli.conferir_energia().estado, "ok")
            with (
                mock.patch.object(cli, "eh_windows", return_value=True),
                mock.patch.dict(os.environ, {"APPDATA": str(appdata)}),
                mock.patch.object(cli, "powershell", return_value=cli.PLANO_ALTO_DESEMPENHO),
                mock.patch.object(cli, "powershell_json", return_value=[{"Name": "AMD Radeon 8060S Graphics"}]),
            ):
                res_sh = cli.conferir_energia()
                self.assertEqual(res_sh.estado, "warn")
                self.assertIn("85 W", res_sh.correcao)

            # G-Helper em 85 W no Strix Halo, mas PROCTHROTTLEMIN=100% / PROCTHROTTLEMAX=100% (padrao High performance)
            # -> warn apontando perda de performance por nucleos ociosos presos em 100% + comando powercfg min 5% / max 100%.
            (appdata / "GHelper" / "config.json").write_text(
                json.dumps({"performance_mode": 0, "limit_total_0": 85, "auto_boost_0": 0}),
                encoding="utf-8",
            )
            saida_q_100_100_pt = (
                "  GUID de Configuracao de Energia: 893dee8e-2bef-41e0-89c6-b55d0929964c  (Estado minimo)\n"
                "      Configuracao Minima Possivel: 0x00000000\n"
                "      Configuracao Maxima Possivel: 0x00000064\n"
                "      Incremento: 0x00000001\n"
                "    Indice AC Atual: 0x00000064\n"
                "    Indice DC Atual: 0x00000005\n"
                "  GUID de Configuracao de Energia: bc5038f7-23e0-4960-96da-33abaf5935ec  (Estado maximo)\n"
                "      Configuracao Minima Possivel: 0x00000000\n"
                "      Configuracao Maxima Possivel: 0x00000064\n"
                "      Incremento: 0x00000001\n"
                "    Indice AC Atual: 0x00000064\n"
                "    Indice DC Atual: 0x00000064\n"
                "  GUID de Configuracao de Energia: 75b0ae3f-bce0-45a7-8c89-c9611c25e100  (Frequencia maxima)\n"
                "      Configuracao Minima Possivel: 0x00000000\n"
                "      Configuracao Maxima Possivel: 0xffffffff\n"
                "      Incremento: 0x00000001\n"
                "    Indice AC Atual: 0x00000000\n"
                "    Indice DC Atual: 0x00000000\n"
            )
            with (
                mock.patch.object(cli, "eh_windows", return_value=True),
                mock.patch.dict(os.environ, {"APPDATA": str(appdata)}),
                mock.patch.object(
                    cli,
                    "powershell",
                    side_effect=lambda cmd: cli.PLANO_ALTO_DESEMPENHO if "/getactivescheme" in cmd else saida_q_100_100_pt,
                ),
                mock.patch.object(cli, "powershell_json", return_value=[{"Name": "AMD Radeon 8060S Graphics"}]),
            ):
                res_100 = cli.conferir_energia()
                self.assertEqual(res_100.estado, "warn")
                self.assertIn("100%", res_100.mensagem)
                self.assertIn("PROCTHROTTLEMIN 5", res_100.correcao)

            # Com min=5% e max=100% (0x05 / 0x64) -> ok!
            saida_q_5_100 = saida_q_100_100_pt.replace(
                "Indice AC Atual: 0x00000064\n    Indice DC Atual: 0x00000005",
                "Indice AC Atual: 0x00000005\n    Indice DC Atual: 0x00000005",
            )
            with (
                mock.patch.object(cli, "eh_windows", return_value=True),
                mock.patch.dict(os.environ, {"APPDATA": str(appdata)}),
                mock.patch.object(
                    cli,
                    "powershell",
                    side_effect=lambda cmd: cli.PLANO_ALTO_DESEMPENHO if "/getactivescheme" in cmd else saida_q_5_100,
                ),
                mock.patch.object(cli, "powershell_json", return_value=[{"Name": "AMD Radeon 8060S Graphics"}]),
            ):
                res_ok = cli.conferir_energia()
                self.assertEqual(res_ok.estado, "ok")
                self.assertIn("CPU min 5% / max 100%", res_ok.mensagem)

    def test_eco_mode_em_modo_normal_qwen4_em_cli_e_pacote(self) -> None:
        """`qwen4-35b-a3b` aceita `--eco-mode` em modo Normal (`gdn_mxfp4=0`) e Fast; Flash-Next exige Fast."""
        modelo_q4 = cli.modelo_do_catalogo("qwen4-35b-a3b")
        modelo_fn = cli.modelo_do_catalogo("qwen3.8-flash-next")

        with (
            mock.patch.object(cli, "resolver_pesos", return_value=(modelo_q4, "/pesos/qwen4-35b-a3b")),
            mock.patch.object(cli, "resolver_kernels", return_value="/kernels/qwen4-35b-a3b/napkin-resident"),
        ):
            args_norm = cli.montar_argumentos().parse_args(["resident", "--model", "qwen4-35b-a3b", "--eco-mode", "--dry-run"])
            argv_norm, _, gdn_norm = cli.argv_residente(args_norm)
            self.assertEqual(gdn_norm, 0)
            self.assertFalse(any(a.startswith("gdn_mxfp4=") for a in argv_norm))

            args_fast = cli.montar_argumentos().parse_args(
                ["resident", "--model", "qwen4-35b-a3b", "--fast", "--eco-mode", "--dry-run"]
            )
            argv_fast, _, gdn_fast = cli.argv_residente(args_fast)
            self.assertEqual(gdn_fast, 3)
            self.assertIn("gdn_mxfp4=3", argv_fast)

        with (
            mock.patch.object(cli, "resolver_pesos", return_value=(modelo_fn, "/pesos/qwen3.8-flash-next")),
            mock.patch.object(cli, "resolver_kernels", return_value="/kernels/qwen3.8-flash-next/napkin-resident"),
        ):
            args_fn = cli.montar_argumentos().parse_args(
                ["resident", "--model", "qwen3.8-flash-next", "--eco-mode", "--dry-run"]
            )
            argv_fn, _, gdn_fn = cli.argv_residente(args_fn)
            self.assertEqual(gdn_fn, 6)
            self.assertIn("gdn_mxfp4=6", argv_fn)

        # `pacote.montar_configuracao` aceita `gdn_mxfp4=0` com `modo_eco=True` no Qwen4 e recusa no Flash-Next.
        molde_q4 = dict(pacote.carregar_molde("qwen4-35b-a3b"), visao=None, dflash2=None)
        molde_fn = dict(pacote.carregar_molde("qwen3.8-flash-next"), visao=None, dflash2=None)
        molde_q4["argv"] = [a for a in molde_q4["argv"] if "{visao}" not in a]
        molde_fn["argv"] = [a for a in molde_fn["argv"] if "{visao}" not in a]
        dados_reg = {"contrato_carga": {"pesos": "/pesos/qwen4-35b-a3b"}}
        with tempfile.TemporaryDirectory() as tmp:
            pasta_tmp = Path(tmp)
            cfg_path = pacote.montar_configuracao(
                molde_q4, pasta_tmp / "compartilhado.json", dados_reg, 1, 65536,
                pasta_tmp / "pacote", pasta_tmp / "motor", gdn_mxfp4=0, modo="normal", modo_eco=True,
            )
            self.assertIn("normal-eco-1x65536", cfg_path.name)
            cfg_json = json.loads(cfg_path.read_text(encoding="utf-8"))
            manifesto = json.loads(Path(cfg_json["manifesto_referencia"]).read_text(encoding="utf-8"))
            self.assertIn("gdn_mxfp4=0", manifesto["argumentos_HOST"])
            self.assertIn("prefill_NPU_moe_lotes=eco", manifesto["argumentos_HOST"])

            with self.assertRaises(SystemExit):
                pacote.montar_configuracao(
                    molde_fn, pasta_tmp / "compartilhado.json", dados_reg, 1, 65536,
                    pasta_tmp / "pacote", pasta_tmp / "motor", gdn_mxfp4=0, modo="normal", modo_eco=True,
                )


class TestPacoteFallbackVagas(unittest.TestCase):
    """Testes do fallback automático `4 -> 2 -> 1` em `pacote.escolher_combinacao`."""

    def test_fallback_automatico_4_2_1_e_recusa_com_slots_explicito(self) -> None:
        """Sem `--slots`, recua `4 -> 2 -> 1` conforme a memória livre; com `--slots 4` explícito, mantém a recusa."""
        molde = pacote.carregar_molde("qwen4-35b-a3b")
        gib = pacote.GIB
        ram_ampla = 32 * gib

        # Simula Windows (sem transbordo Linux) para testar estritamente o orçamento de GPU livre:
        # 4x65536 pede 12.07 + 1.0 = 13.07 GiB; 2x131072 pede 12.48 GiB; 2x65536 pede 9.11 GiB;
        # 1x65536 BF16 pede piso do motor de ~7.73 GiB (exigencia_motor + 256 MiB de folga pré-checagem).
        with mock.patch("sys.platform", "win32"):
            self.assertEqual(pacote.escolher_combinacao(molde, None, None, int(35 * gib), ram_ampla), (4, 262144))
            self.assertEqual(pacote.escolher_combinacao(molde, None, None, int(14 * gib), ram_ampla), (4, 65536))
            self.assertEqual(pacote.escolher_combinacao(molde, None, None, int(10 * gib), ram_ampla), (2, 65536))
            self.assertEqual(pacote.escolher_combinacao(molde, None, None, int(8.0 * gib), ram_ampla), (1, 65536))

            with self.assertRaises(SystemExit):
                pacote.escolher_combinacao(molde, 4, None, int(10 * gib), ram_ampla)
            with self.assertRaises(SystemExit):
                pacote.escolher_combinacao(molde, None, None, int(5 * gib), ram_ampla)

    def test_fallback_automatico_kv_fp8_quando_bf16_nao_cabe(self) -> None:
        """`escolher_combinacao_com_kv` mantém BF16 quando cabe e recua a FP8 em 48/64 GB quando `kv_cache is None`."""
        molde = pacote.carregar_molde("qwen4-35b-a3b")
        gib = pacote.GIB
        ram_ampla = 32 * gib

        with mock.patch("sys.platform", "win32"):
            # Com 8.0 GiB livres na GPU, 1x65536 BF16 (~7.73 GiB) cabe -> mantém BF16.
            self.assertEqual(
                pacote.escolher_combinacao_com_kv(molde, None, None, int(8.0 * gib), ram_ampla),
                (1, 65536, "bf16"),
            )
            # Com 7.5 GiB livres (abaixo do piso BF16 de ~7.73 GiB, cenário A2) ou 7.05 GiB (48 GB Windows), recua a FP8 (~7.05 GiB)!
            self.assertEqual(
                pacote.escolher_combinacao_com_kv(molde, None, None, int(7.5 * gib), ram_ampla),
                (1, 65536, "fp8"),
            )
            self.assertEqual(
                pacote.escolher_combinacao_com_kv(molde, None, None, int(7.05 * gib), ram_ampla),
                (1, 65536, "fp8"),
            )
            # Em 64 GB com ~11.8 GiB livres e `--slots 4`, 4x65536 BF16 (13.07 GiB) não cabe, mas 4x65536 FP8 (11.54 GiB) cabe!
            self.assertEqual(
                pacote.escolher_combinacao_com_kv(molde, 4, None, int(11.8 * gib), ram_ampla),
                (4, 65536, "fp8"),
            )
            # Com `--kv-cache bf16` explícito, nunca troca silenciosamente para FP8.
            with self.assertRaises(SystemExit):
                pacote.escolher_combinacao_com_kv(molde, None, None, int(7.05 * gib), ram_ampla, kv_cache="bf16")


class TestEnergiaEcoSomenteLeituraESegurancaNPU(unittest.TestCase):
    """Testes de `energia.py` 100% somente-leitura (`<= 40 W`) e de `seguranca_npu.py` / `--no-npu` / `--force-npu`."""

    def test_windows_eco_somente_leitura_recusa_acima_40w_ou_fora_economia_e_aceita_ate_40w(self) -> None:
        """No Windows, `--eco-mode` nunca escreve em `config.json` nem cria guarda; recusa `> 40 W` / alto desempenho e aceita `<= 40 W` / economia."""
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            appdata = pasta / "appdata"
            gh = appdata / "GHelper"
            gh.mkdir(parents=True)
            cfg = gh / "config.json"

            # Caso 1: G-Helper com Apply Power Limits ativo em 85 W (> 40 W) -> cancela na subida sem tocar no arquivo.
            texto_85w = json.dumps(
                {"performance_mode": 0, "auto_apply_power_0": 1, "limit_total_0": 85, "limit_slow_0": 85, "limit_fast_0": 85}
            )
            cfg.write_text(texto_85w, encoding="utf-8")
            with (
                mock.patch.object(energia, "eh_windows", return_value=True),
                mock.patch.dict(os.environ, {"APPDATA": str(appdata)}),
            ):
                with self.assertRaises(SystemExit) as ctx_85:
                    energia.aplicar_limite_potencia_eco(pasta / "dados")
            self.assertIn("> 40 W", str(ctx_85.exception))
            self.assertEqual(cfg.read_text(encoding="utf-8"), texto_85w)
            self.assertFalse(energia.caminho_guarda_eco(pasta / "dados").exists())

            # Caso 2: G-Helper configurado pelo usuário em 36/36/40 W (<= 40 W) -> aceita em modo somente-leitura sem gravar nada.
            texto_40w = json.dumps(
                {"performance_mode": 2, "auto_apply_power_2": 1, "limit_total_2": 36, "limit_slow_2": 36, "limit_fast_2": 40}
            )
            cfg.write_text(texto_40w, encoding="utf-8")
            with (
                mock.patch.object(energia, "eh_windows", return_value=True),
                mock.patch.dict(os.environ, {"APPDATA": str(appdata)}),
            ):
                ef = energia.verificar_potencia_eco_somente_leitura()
            self.assertEqual(ef, 40)
            self.assertEqual(cfg.read_text(encoding="utf-8"), texto_40w)
            self.assertFalse(energia.caminho_guarda_eco(pasta / "dados").exists())
            self.assertFalse(energia.restaurar_potencia_eco(pasta / "dados"))

            # Caso 3: Sem G-Helper (ou sem auto_apply_power): aceita Power saver / Best power efficiency e recusa High performance / Balanced.
            cfg.unlink()
            with (
                mock.patch.object(energia, "eh_windows", return_value=True),
                mock.patch.dict(os.environ, {"APPDATA": str(appdata)}),
                mock.patch.object(energia, "_ler_plano_economia_windows", return_value=(False, "High performance")),
            ):
                with self.assertRaises(SystemExit) as ctx_hp:
                    energia.verificar_potencia_eco_somente_leitura()
            self.assertIn("not in power-saving mode", str(ctx_hp.exception))

            with (
                mock.patch.object(energia, "eh_windows", return_value=True),
                mock.patch.dict(os.environ, {"APPDATA": str(appdata)}),
                mock.patch.object(
                    energia, "_ler_plano_economia_windows", return_value=(True, "Windows 11 Power Mode: Best power efficiency")
                ),
            ):
                self.assertIsNone(energia.verificar_potencia_eco_somente_leitura())

    def test_linux_eco_somente_leitura_power1_cap_e_platform_profile(self) -> None:
        """No Linux, `--eco-mode` nunca escreve em `power1_cap`: recusa `> 40 W` ou `balanced`/`performance` e aceita `<= 40 W` ou `low-power`."""
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            hwmon = pasta / "hwmon0"
            hwmon.mkdir()
            cap = hwmon / "power1_cap"
            perfil = pasta / "platform_profile"

            orig_write_text = Path.write_text

            def _write_proibido_no_cap(self_path: Path, *args, **kwargs):
                if self_path == cap:
                    raise AssertionError("NAPKIN must never write to power1_cap")
                return orig_write_text(self_path, *args, **kwargs)

            # 1) power1_cap = 28 W (<= 40 W) -> aceita sem escrever nada nem criar guarda.
            cap.write_text("28000000\n", encoding="ascii")
            with (
                mock.patch.object(energia, "eh_windows", return_value=False),
                mock.patch.object(energia, "_localizar_power1_cap_linux", return_value=cap),
                mock.patch.object(Path, "write_text", autospec=True, side_effect=_write_proibido_no_cap),
            ):
                watts = energia.verificar_potencia_eco_somente_leitura()
                self.assertEqual(watts, 28)
                self.assertFalse(energia.caminho_guarda_eco(pasta / "dados").exists())
                self.assertFalse(energia.restaurar_potencia_eco(pasta / "dados"))

            # 2) power1_cap = 85 W (> 40 W) -> cancela na subida sem escrever nada.
            cap.write_text("85000000\n", encoding="ascii")
            with (
                mock.patch.object(energia, "eh_windows", return_value=False),
                mock.patch.object(energia, "_localizar_power1_cap_linux", return_value=cap),
                mock.patch.object(Path, "write_text", autospec=True, side_effect=_write_proibido_no_cap),
            ):
                with self.assertRaises(SystemExit) as ctx_85:
                    energia.verificar_potencia_eco_somente_leitura()
            self.assertIn("> 40 W", str(ctx_85.exception))
            self.assertEqual(cap.read_text(encoding="ascii").strip(), "85000000")

            # 3) Sem power1_cap: lê platform_profile -> recusa 'balanced' e aceita 'low-power'.
            perfil.write_text("balanced\n", encoding="ascii")
            with (
                mock.patch.object(energia, "eh_windows", return_value=False),
                mock.patch.object(energia, "_localizar_power1_cap_linux", return_value=None),
            ):
                with self.assertRaises(SystemExit) as ctx_bal:
                    energia.verificar_potencia_eco_somente_leitura(caminho_perfil_acpi=perfil)
            self.assertIn("balanced", str(ctx_bal.exception))

            perfil.write_text("low-power\n", encoding="ascii")
            with (
                mock.patch.object(energia, "eh_windows", return_value=False),
                mock.patch.object(energia, "_localizar_power1_cap_linux", return_value=None),
            ):
                self.assertIsNone(energia.verificar_potencia_eco_somente_leitura(caminho_perfil_acpi=perfil))

            # 4) A12: power1_cap = 0 (não configurado) cai no fallback de platform_profile em vez de reportar 1 W.
            cap.write_text("0\n", encoding="ascii")
            with (
                mock.patch.object(energia, "eh_windows", return_value=False),
                mock.patch.object(energia, "_localizar_power1_cap_linux", return_value=cap),
            ):
                self.assertIsNone(energia.verificar_potencia_eco_somente_leitura(caminho_perfil_acpi=perfil))

            # 5) A10: restaurar_potencia_eco avisa de forma somente-leitura sobre guarda legada sem apagar nem mutar nada.
            dados_leg = pasta / "dados_leg"
            dados_leg.mkdir(parents=True, exist_ok=True)
            guarda_leg = energia.caminho_guarda_eco(dados_leg)
            guarda_leg.write_text(json.dumps({"microwatts_anterior": 85000000}), encoding="utf-8")
            buf_leg = io.StringIO()
            with redirect_stderr(buf_leg):
                self.assertFalse(energia.restaurar_potencia_eco(dados_leg))
            self.assertTrue(guarda_leg.is_file())
            self.assertIn("legacy eco power guard", buf_leg.getvalue())
            self.assertIn("85 W", buf_leg.getvalue())

            # 6) A11: _ler_plano_economia_windows consulta ActiveOverlayDcPowerScheme na bateria e ActiveOverlayAcPowerScheme na tomada.
            import subprocess
            consultas_reg: list[str] = []

            def _run_win_falso(cmd, **kwargs):
                exe = str(cmd[0]).lower()
                if "powercfg" in exe:
                    return subprocess.CompletedProcess(cmd, 0, stdout="Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced)\n", stderr="")
                consultas_reg.append(str(cmd[-1]))
                return subprocess.CompletedProcess(cmd, 0, stdout=f"    {cmd[-1]}    REG_SZ    {{961cc777-2547-4f9d-8174-7d86181b8a7a}}\n", stderr="")

            with (
                mock.patch.object(energia, "_windows_em_bateria", return_value=True),
                mock.patch.object(subprocess, "run", side_effect=_run_win_falso),
            ):
                ok_dc, txt_dc = energia._ler_plano_economia_windows()
            self.assertTrue(ok_dc)
            self.assertIn("DC/battery", txt_dc)
            self.assertEqual(consultas_reg[-1], "ActiveOverlayDcPowerScheme")

            with (
                mock.patch.object(energia, "_windows_em_bateria", return_value=False),
                mock.patch.object(subprocess, "run", side_effect=_run_win_falso),
            ):
                ok_ac, txt_ac = energia._ler_plano_economia_windows()
            self.assertTrue(ok_ac)
            self.assertIn("AC", txt_ac)
            self.assertEqual(consultas_reg[-1], "ActiveOverlayAcPowerScheme")

    def test_seguranca_npu_bios_agesa_whea_fclk_e_pacote_sem_npu(self) -> None:
        """Valida AGESA `<= 1.0.0.2` vs `1.0.0.2b` (sem WHEA, subindo com NPU + aviso se leitura falhar), Linux PMFW/FCLK e `--no-npu`/`--force-npu`."""
        from napkin import coordenador_multimodelo, seguranca_npu
        from napkin.server.motor.protocolo_lote import ROTA_LOTE_GPU, argv_troca_lote

        # 0) Windows: falha de leitura do SMBIOS/AGESA emite aviso visível e SOBE COM A NPU habilitada (`desativar_npu_automatico=False`).
        diag_falha = seguranca_npu.avaliar_seguranca_npu_windows({
            "ColetaOk": False,
            "ErroColeta": "PowerShell SMBIOS inspection timed out after 15 s",
        })
        self.assertFalse(diag_falha.desativar_npu_automatico)
        self.assertIn("COULD NOT READ STRIX HALO AGESA VERSION", diag_falha.banner_aviso)
        self.assertIn("STARTING WITH NPU ENABLED", diag_falha.banner_aviso)
        buf_falha = io.StringIO()
        with redirect_stderr(buf_falha):
            sem_npu_falha, aviso_falha = seguranca_npu.resolver_modo_sem_npu_subida(
                modo_eco=True, diagnostico=diag_falha
            )
        self.assertFalse(sem_npu_falha)
        self.assertIsNone(aviso_falha)
        self.assertIn("STARTING WITH NPU ENABLED", buf_falha.getvalue())

        # 0b) Windows: AGESA >= 1.0.0.2b mantém a NPU ativa sem consultar WHEA.
        diag_z13_ok = seguranca_npu.avaliar_seguranca_npu_windows({
            "Product": "ROG Flow Z13 GZ302EA",
            "BIOSVersion": "GZ302EA.314",
            "AGESA": "1.0.0.2b",
        })
        self.assertFalse(diag_z13_ok.desativar_npu_automatico)
        self.assertEqual(diag_z13_ok.banner_aviso, "")

        # 0c) A4/A5: CoordenadorMultimodelo com modo_eco=True verifica <= 40 W ANTES de subir residente.
        coord_eco = coordenador_multimodelo.CoordenadorMultimodelo()
        with (
            mock.patch.object(seguranca_npu, "resolver_modo_sem_npu_subida", return_value=(False, None)),
            mock.patch.object(
                coord_eco.gerenciador_energia,
                "verificar_subida_eco",
                side_effect=SystemExit("--eco-mode cancelled: > 40 W"),
            ) as mock_verif_eco,
        ):
            with self.assertRaises(SystemExit):
                coord_eco.iniciar(["Qwen4-35B-A3B"], modo_eco=True)
            self.assertEqual(mock_verif_eco.call_count, 1)

        # 0d) A15: Depois de iniciar(..., modo_eco=True) a <= 40 W, a janela de pré-subida é encerrada para que uma carga
        # posterior revalide a potência atual (cancelando se subiu para 85 W).
        leituras_w = iter([36, SystemExit("--eco-mode cancelled: 85 W > 40 W")])

        def _aplicador_seq(_p, _w):
            val = next(leituras_w)
            if isinstance(val, BaseException):
                raise val
            return val

        ger_janela = coordenador_multimodelo.GerenciadorLeasesEnergia(
            Path(tempfile.gettempdir()),
            aplicador=_aplicador_seq,
            restaurador=lambda _p: False,
        )
        coord_janela = coordenador_multimodelo.CoordenadorMultimodelo(gerenciador_energia=ger_janela)
        with (
            mock.patch.object(seguranca_npu, "resolver_modo_sem_npu_subida", return_value=(False, None)),
            mock.patch.object(coord_janela, "_validar_instalacao_antes_de_carga", return_value={}),
            mock.patch.object(coord_janela, "_garantir_residente_fase1", side_effect=RuntimeError("no weights in this test")),
            self.assertRaises(RuntimeError),
        ):
            coord_janela.iniciar(["Qwen4-35B-A3B"], modo_eco=True)
        with self.assertRaises(RuntimeError) as ctx_tardio:
            ger_janela.verificar_subida_eco()
        self.assertIn("85 W", str(ctx_tardio.exception))

        # 1) Windows: AGESA 1.0.0.3 também mantém NPU ativa sem aviso!
        diag_z13 = seguranca_npu.avaliar_seguranca_npu_windows({
            "Product": "ROG Flow Z13 GZ302EA",
            "BIOSVersion": "GZ302EA.318",
            "AGESA": "1.0.0.3",
        })
        self.assertFalse(diag_z13.desativar_npu_automatico)
        self.assertEqual(diag_z13.banner_aviso, "")

        # 2) Windows: GEEKOM A9 Mega (BIOS 0.13, AGESA 1.0.0.2) e BIOS mais antigas (1.0.0.0c) desativam NPU com banner visível!
        diag_a9 = seguranca_npu.avaliar_seguranca_npu_windows({
            "Product": "GEEKOM A9 Mega",
            "BIOSVersion": "0.13",
            "AGESA": "1.0.0.2",
        })
        self.assertTrue(diag_a9.desativar_npu_automatico)
        self.assertIn("STARTING WITHOUT NPU", diag_a9.banner_aviso)
        self.assertIn("1.0.0.2", diag_a9.motivo_curto)
        diag_antiga = seguranca_npu.avaliar_seguranca_npu_windows({
            "Product": "Early Strix Halo",
            "BIOSVersion": "0.09",
            "AGESA": "1.0.0.0c",
        })
        self.assertTrue(diag_antiga.desativar_npu_automatico)
        diag_2a = seguranca_npu.avaliar_seguranca_npu_windows({
            "Product": "Pre-fix Strix Halo",
            "BIOSVersion": "0.14",
            "AGESA": "1.0.0.2a",
        })
        self.assertTrue(diag_2a.desativar_npu_automatico)
        self.assertIn("< 1.0.0.2b", diag_2a.motivo_curto)

        # 3) Windows: AGESA ausente ou string irreconhecível em SMBIOS -> avisa e SOBE COM A NPU habilitada!
        diag_sem_agesa = seguranca_npu.avaliar_seguranca_npu_windows({
            "Product": "Custom Strix Halo",
            "BIOSVersion": "1.00",
            "AGESA": "",
        })
        self.assertFalse(diag_sem_agesa.desativar_npu_automatico)
        self.assertIn("STARTING WITH NPU ENABLED", diag_sem_agesa.banner_aviso)
        buf_sem_agesa = io.StringIO()
        with redirect_stderr(buf_sem_agesa):
            sem_npu_aus, aviso_aus = seguranca_npu.resolver_modo_sem_npu_subida(diagnostico=diag_sem_agesa)
        self.assertFalse(sem_npu_aus)
        self.assertIsNone(aviso_aus)
        self.assertIn("STARTING WITH NPU ENABLED", buf_sem_agesa.getvalue())

        # 4) Linux gfx1151: PMFW < 10.100.8.0 com FCLK=auto sinaliza `precisa_fixar_fclk_linux=True` (nunca desliga NPU em silêncio!);
        #    na subida trava automaticamente no topo, aguarda `*` estabilizar, preserva trava externa pré-existente, recusa subir se
        #    sysfs não for gravável, e restaura o modo anterior ao descarregar o último residente NPU!
        with tempfile.TemporaryDirectory() as tmp:
            raiz = Path(tmp)
            drm = raiz / "drm"
            kfd = raiz / "kfd"
            pasta_dados_fclk = raiz / "dados" / "residente"
            pasta_dados_fclk.mkdir(parents=True)
            (kfd / "1").mkdir(parents=True)
            (kfd / "1" / "properties").write_text("gfx_target_version 110501\ndomain 0\nlocation_id 50176\n", encoding="ascii")
            c0 = drm / "card0" / "device"
            (c0 / "fw_version").mkdir(parents=True)
            (c0 / "vendor").write_text("0x1002\n", encoding="ascii")
            (c0 / "uevent").write_text("PCI_SLOT_NAME=0000:c4:00.0\n", encoding="ascii")
            (c0 / "fw_version" / "smc_fw_version").write_text("0x0a640700\n", encoding="ascii")
            (c0 / "power_dpm_force_performance_level").write_text("auto\n", encoding="ascii")
            (c0 / "pp_dpm_fclk").write_text("0: 400Mhz \n1: 1200Mhz *\n7: 2000Mhz \n", encoding="ascii")

            diag_lnx_auto = seguranca_npu.avaliar_seguranca_npu_linux(raiz_drm=drm, raiz_kfd=kfd)
            self.assertFalse(diag_lnx_auto.desativar_npu_automatico)
            self.assertTrue(diag_lnx_auto.precisa_fixar_fclk_linux)
            self.assertEqual(diag_lnx_auto.fclk_indice_topo, 7)
            self.assertEqual(diag_lnx_auto.fclk_mhz_topo, 2000)
            self.assertIn("echo manual | sudo tee", diag_lnx_auto.correcao_recomendada)
            self.assertIn("echo 7 | sudo tee", diag_lnx_auto.correcao_recomendada)

            # Simula atraso de hardware no FCLK (item 5): após gravar "7", a 1ª leitura ainda mostra 1600 MHz e a 2ª estabiliza em 2000 MHz *!
            leituras_pos_escrita = [
                ("0x0a640700", "manual\n", "0: 400Mhz \n5: 1600Mhz *\n7: 2000Mhz \n"),
                ("0x0a640700", "manual\n", "0: 400Mhz \n5: 1600Mhz \n7: 2000Mhz *\n"),
            ]
            orig_ler = seguranca_npu._ler_dpm_e_fclk_cartao_linux
            contador_leituras = {"pos": 0, "escreveu": False}

            def _ler_simulado(card_dev):
                if not contador_leituras["escreveu"]:
                    return orig_ler(card_dev)
                idx_l = min(contador_leituras["pos"], len(leituras_pos_escrita) - 1)
                contador_leituras["pos"] += 1
                if idx_l == len(leituras_pos_escrita) - 1:
                    (c0 / "pp_dpm_fclk").write_text("0: 400Mhz \n5: 1600Mhz \n7: 2000Mhz *\n", encoding="ascii")
                return leituras_pos_escrita[idx_l]

            orig_write = Path.write_text

            def _write_rastreado(self_p, data, *a, **kw):
                res_w = orig_write(self_p, data, *a, **kw)
                if self_p.name == "pp_dpm_fclk" and data.strip() == "7":
                    contador_leituras["escreveu"] = True
                return res_w

            buf_aviso_pin = io.StringIO()
            with (
                mock.patch.object(seguranca_npu, "eh_windows", return_value=False),
                mock.patch.object(seguranca_npu, "_ler_dpm_e_fclk_cartao_linux", side_effect=_ler_simulado),
                mock.patch.object(Path, "write_text", _write_rastreado),
                redirect_stderr(buf_aviso_pin),
            ):
                fixou = seguranca_npu.garantir_fclk_npu_subida_linux(
                    pasta_dados_fclk,
                    raiz_drm=drm,
                    raiz_kfd=kfd,
                    prazo_estabilizacao_s=1.0,
                    intervalo_poll_s=0.01,
                )
            self.assertTrue(fixou)
            self.assertIn("FORCED FCLK = 2000 MHz ON LINUX", buf_aviso_pin.getvalue())
            self.assertIn("PMFW 10.100.7.0 (< 10.100.8.0)", buf_aviso_pin.getvalue())
            self.assertGreaterEqual(contador_leituras["pos"], 2)
            self.assertEqual((c0 / "power_dpm_force_performance_level").read_text(encoding="ascii").strip(), "manual")
            guarda_fclk = seguranca_npu.caminho_guarda_fclk_linux(pasta_dados_fclk)
            self.assertTrue(guarda_fclk.is_file())
            self.assertEqual(json.loads(guarda_fclk.read_text(encoding="utf-8"))["dpm_anterior"], "auto")

            # Re-chamada sob `guarda_existente` (co-residente / `serve`) também emite aviso visível e mantém `True`:
            buf_aviso_ja = io.StringIO()
            with (
                mock.patch.object(seguranca_npu, "eh_windows", return_value=False),
                redirect_stderr(buf_aviso_ja),
            ):
                self.assertTrue(
                    seguranca_npu.garantir_fclk_npu_subida_linux(pasta_dados_fclk, raiz_drm=drm, raiz_kfd=kfd)
                )
            self.assertIn("FORCED FCLK = 2000 MHz ON LINUX", buf_aviso_ja.getvalue())

            # Enquanto houver lease NPU vivo, `restaurar_fclk_npu_se_nenhum_vivo` preserva a trava!
            with mock.patch.object(seguranca_npu, "eh_windows", return_value=False):
                id_l = seguranca_npu.gerar_id_instancia_lease_fclk()
                seguranca_npu.registrar_detentor_lease_fclk_linux(pasta_dados_fclk, id_l)
                self.assertFalse(
                    seguranca_npu.restaurar_fclk_npu_se_nenhum_vivo(
                        pasta_dados_fclk, pasta_residente=pasta_dados_fclk
                    )
                )
                self.assertTrue(guarda_fclk.is_file())
                seguranca_npu.remover_detentor_lease_fclk_linux(pasta_dados_fclk, id_l)
                self.assertTrue(
                    seguranca_npu.restaurar_fclk_npu_se_nenhum_vivo(
                        pasta_dados_fclk, pasta_residente=pasta_dados_fclk
                    )
                )
            self.assertFalse(guarda_fclk.exists())
            self.assertEqual((c0 / "power_dpm_force_performance_level").read_text(encoding="ascii").strip(), "auto")

            # Trava pré-existente externa: avisa sobre o firmware antigo mas não cria guarda e não desfaz na saída!
            (c0 / "power_dpm_force_performance_level").write_text("manual\n", encoding="ascii")
            (c0 / "pp_dpm_fclk").write_text("0: 400Mhz \n5: 1600Mhz \n7: 2000Mhz *\n", encoding="ascii")
            diag_lnx_fixo = seguranca_npu.avaliar_seguranca_npu_linux(raiz_drm=drm, raiz_kfd=kfd)
            self.assertFalse(diag_lnx_fixo.desativar_npu_automatico)
            self.assertFalse(diag_lnx_fixo.precisa_fixar_fclk_linux)
            buf_ext_pin = io.StringIO()
            with (
                mock.patch.object(seguranca_npu, "eh_windows", return_value=False),
                redirect_stderr(buf_ext_pin),
            ):
                self.assertFalse(
                    seguranca_npu.garantir_fclk_npu_subida_linux(pasta_dados_fclk, raiz_drm=drm, raiz_kfd=kfd)
                )
                self.assertFalse(guarda_fclk.exists())
                self.assertFalse(
                    seguranca_npu.restaurar_fclk_npu_se_nenhum_vivo(
                        pasta_dados_fclk, pasta_residente=pasta_dados_fclk
                    )
                )
            self.assertIn("already pinned externally", buf_ext_pin.getvalue())
            self.assertEqual((c0 / "power_dpm_force_performance_level").read_text(encoding="ascii").strip(), "manual")

            # Sem permissão direta de escrita em sysfs (`PermissionError`):
            # (4a) Força imediatamente `FCLK = 2000 MHz` via `sudo -n tee` (e fallback `sudo tee` interativo em TTY)
            #      e também restaura via `sudo -n tee` no unload!
            (c0 / "power_dpm_force_performance_level").write_text("auto\n", encoding="ascii")
            (c0 / "pp_dpm_fclk").write_text("0: 400Mhz \n1: 1200Mhz *\n7: 2000Mhz \n", encoding="ascii")

            def _write_negado(self_p, data, *a, **kw):
                if self_p.name in ("power_dpm_force_performance_level", "pp_dpm_fclk"):
                    raise PermissionError("Operation not permitted")
                return orig_write(self_p, data, *a, **kw)

            chamadas_sudo_tee: list[tuple[str, str, bool]] = []

            def _sudo_tee_interativo_simulado(alvo_p: Path, conteudo_s: str, *, interativo: bool = False) -> bool:
                chamadas_sudo_tee.append((alvo_p.name, conteudo_s.strip(), interativo))
                # Simula `sudo -n tee` pedindo senha na subida (False) e `sudo tee` interativo funcionando (True),
                # e no restore (`auto`) `sudo -n tee` funcionando com ticket sudo ativo!
                if not interativo and conteudo_s.strip() != "auto":
                    return False
                if alvo_p.name == "pp_dpm_fclk" and conteudo_s.strip() == "7":
                    orig_write(alvo_p, "0: 400Mhz \n7: 2000Mhz *\n", encoding="ascii")
                else:
                    orig_write(alvo_p, conteudo_s, encoding="ascii")
                return True

            buf_sudo_ok = io.StringIO()
            with (
                mock.patch.object(seguranca_npu, "eh_windows", return_value=False),
                mock.patch.object(Path, "write_text", _write_negado),
                mock.patch.object(seguranca_npu, "_stdin_eh_tty_interativo", return_value=True),
                mock.patch.object(seguranca_npu, "_executar_sudo_tee_linux", side_effect=_sudo_tee_interativo_simulado),
                redirect_stderr(buf_sudo_ok),
            ):
                self.assertTrue(
                    seguranca_npu.garantir_fclk_npu_subida_linux(
                        pasta_dados_fclk,
                        raiz_drm=drm,
                        raiz_kfd=kfd,
                        prazo_estabilizacao_s=0.1,
                    )
                )
                self.assertTrue(guarda_fclk.is_file())
                self.assertIn("FORCED FCLK = 2000 MHz ON LINUX", buf_sudo_ok.getvalue())
                self.assertIn(("power_dpm_force_performance_level", "manual", False), chamadas_sudo_tee)
                self.assertIn(("power_dpm_force_performance_level", "manual", True), chamadas_sudo_tee)
                self.assertIn(("pp_dpm_fclk", "7", True), chamadas_sudo_tee)
                self.assertTrue(
                    seguranca_npu.restaurar_fclk_npu_se_nenhum_vivo(
                        pasta_dados_fclk, pasta_residente=pasta_dados_fclk
                    )
                )
                self.assertIn(("power_dpm_force_performance_level", "auto", False), chamadas_sudo_tee)
                self.assertFalse(guarda_fclk.exists())
                self.assertEqual((c0 / "power_dpm_force_performance_level").read_text(encoding="ascii").strip(), "auto")

            # (4b) Se mesmo após tentativa de elevação `sudo` não for possível gravar (ex.: serviço headless sem `sudo`
            #      e sem regra `udev`), remove a guarda órfã e recusa subir com `SystemExit` (nunca abrindo NPU com FCLK
            #      solto que travaria a máquina e nunca desligando a NPU em silêncio no Linux, salvo `--force-npu`)!
            orig_write(c0 / "pp_dpm_fclk", "0: 400Mhz \n1: 1200Mhz *\n7: 2000Mhz \n", encoding="ascii")
            with (
                mock.patch.object(seguranca_npu, "eh_windows", return_value=False),
                mock.patch.object(Path, "write_text", _write_negado),
                mock.patch.object(seguranca_npu, "_stdin_eh_tty_interativo", return_value=False),
                mock.patch.object(seguranca_npu, "_executar_sudo_tee_linux", return_value=False),
            ):
                id_perm = seguranca_npu.gerar_id_instancia_lease_fclk()
                seguranca_npu.registrar_detentor_lease_fclk_linux(pasta_dados_fclk, id_perm)
                try:
                    with self.assertRaises(SystemExit) as ctx_sem_sudo:
                        seguranca_npu.garantir_fclk_npu_subida_linux(
                            pasta_dados_fclk,
                            instancia_id=id_perm,
                            pasta_residente=pasta_dados_fclk,
                            raiz_drm=drm,
                            raiz_kfd=kfd,
                            prazo_estabilizacao_s=0.05,
                        )
                    self.assertIn("CANNOT FORCE STRIX HALO FCLK = 2000 MHz ON LINUX", str(ctx_sem_sudo.exception))
                    self.assertFalse(guarda_fclk.exists())
                finally:
                    seguranca_npu.remover_detentor_lease_fclk_linux(pasta_dados_fclk, id_perm)

                # Mesmo com outro detentor/co-residente vivo, se `mutou_sysfs=False` a guarda criada nesta tentativa é removida:
                id_outro = seguranca_npu.gerar_id_instancia_lease_fclk()
                id_falho2 = seguranca_npu.gerar_id_instancia_lease_fclk()
                seguranca_npu.registrar_detentor_lease_fclk_linux(pasta_dados_fclk, id_outro)
                seguranca_npu.registrar_detentor_lease_fclk_linux(pasta_dados_fclk, id_falho2)
                try:
                    with self.assertRaises(SystemExit):
                        seguranca_npu.garantir_fclk_npu_subida_linux(
                            pasta_dados_fclk,
                            instancia_id=id_falho2,
                            pasta_residente=pasta_dados_fclk,
                            raiz_drm=drm,
                            raiz_kfd=kfd,
                            prazo_estabilizacao_s=0.05,
                        )
                    self.assertFalse(guarda_fclk.exists())
                finally:
                    seguranca_npu.remover_detentor_lease_fclk_linux(pasta_dados_fclk, id_falho2)
                    seguranca_npu.remover_detentor_lease_fclk_linux(pasta_dados_fclk, id_outro)

                # `resolver_modo_sem_npu_subida` no Linux nunca desliga a NPU automaticamente (`sem_npu == False`):
                diag_lnx_pendente = seguranca_npu.DiagnosticoSegurancaNPU(
                    eh_strix_halo=True,
                    desativar_npu_automatico=False,
                    motivo_curto=diag_lnx_auto.motivo_curto,
                    correcao_recomendada=diag_lnx_auto.correcao_recomendada,
                    precisa_fixar_fclk_linux=True,
                    fclk_gravavel_linux=False,
                )
                sem_npu_lnx, aviso_lnx = seguranca_npu.resolver_modo_sem_npu_subida(diagnostico=diag_lnx_pendente)
                self.assertFalse(sem_npu_lnx)
                self.assertIsNone(aviso_lnx)

                # Com `--no-npu`, ignora trava de FCLK; com `--force-npu`, avisa e segue!
                self.assertFalse(
                    seguranca_npu.garantir_fclk_npu_subida_linux(
                        pasta_dados_fclk, no_npu=True, raiz_drm=drm, raiz_kfd=kfd
                    )
                )
                buf_f_lnx = io.StringIO()
                with redirect_stderr(buf_f_lnx):
                    self.assertFalse(
                        seguranca_npu.garantir_fclk_npu_subida_linux(
                            pasta_dados_fclk, force_npu=True, raiz_drm=drm, raiz_kfd=kfd
                        )
                    )
                self.assertIn("OVERRIDING FAILED LINUX STRIX HALO FCLK PIN", buf_f_lnx.getvalue())

            # Variante com permissão onde `manual` é gravado, mas `*` nunca estabiliza no topo (com lease registrado):
            # o rollback interno ignora o próprio `instancia_id`, restaura `auto`, apaga `fclk-npu-linux.json` e recusa com `SystemExit`.
            def _ler_preso_baixo(_cd):
                dpm_l = (c0 / "power_dpm_force_performance_level").read_text(encoding="ascii")
                return "0x0a640700", dpm_l, "0: 400Mhz \n5: 1600Mhz *\n7: 2000Mhz \n"

            with (
                mock.patch.object(seguranca_npu, "eh_windows", return_value=False),
                mock.patch.object(seguranca_npu, "_ler_dpm_e_fclk_cartao_linux", side_effect=_ler_preso_baixo),
            ):
                id_to = seguranca_npu.gerar_id_instancia_lease_fclk()
                seguranca_npu.registrar_detentor_lease_fclk_linux(pasta_dados_fclk, id_to)
                try:
                    with self.assertRaises(SystemExit) as ctx_timeout:
                        seguranca_npu.garantir_fclk_npu_subida_linux(
                            pasta_dados_fclk,
                            instancia_id=id_to,
                            pasta_residente=pasta_dados_fclk,
                            raiz_drm=drm,
                            raiz_kfd=kfd,
                            prazo_estabilizacao_s=0.03,
                            intervalo_poll_s=0.01,
                        )
                    self.assertIn("FCLK did not settle", str(ctx_timeout.exception))
                finally:
                    seguranca_npu.remover_detentor_lease_fclk_linux(pasta_dados_fclk, id_to)
            self.assertFalse(guarda_fclk.exists())
            self.assertEqual((c0 / "power_dpm_force_performance_level").read_text(encoding="ascii").strip(), "auto")

            # Guarda obsoleta pós-reboot (`boot_id` antigo) e renumeração `card0 -> card1` (`A2`):
            def _write_sysfs_fclk(self_p, data, *a, **kw):
                if self_p.name == "pp_dpm_fclk" and data.strip() == "7":
                    return orig_write(self_p, "0: 400Mhz \n7: 2000Mhz *\n", *a, **kw)
                return orig_write(self_p, data, *a, **kw)

            arq_boot = raiz / "boot_id"
            arq_boot.write_text("boot-antigo-1111\n", encoding="ascii")
            (c0 / "uevent").write_text("PCI_SLOT_NAME=0000:c4:00.0\n", encoding="ascii")
            (c0 / "pp_dpm_fclk").write_text("0: 400Mhz \n5: 1600Mhz *\n7: 2000Mhz \n", encoding="ascii")
            with (
                mock.patch.object(seguranca_npu, "eh_windows", return_value=False),
                mock.patch.object(Path, "write_text", _write_sysfs_fclk),
            ):
                self.assertTrue(
                    seguranca_npu.garantir_fclk_npu_subida_linux(
                        pasta_dados_fclk, raiz_drm=drm, raiz_kfd=kfd, caminho_boot_id=arq_boot
                    )
                )
            self.assertTrue(guarda_fclk.is_file())
            # Simula reboot (`boot-novo-2222`) + serviço externo do usuário travando `manual` em `2000Mhz *`:
            arq_boot.write_text("boot-novo-2222\n", encoding="ascii")
            (c0 / "power_dpm_force_performance_level").write_text("manual\n", encoding="ascii")
            (c0 / "pp_dpm_fclk").write_text("0: 400Mhz \n7: 2000Mhz *\n", encoding="ascii")
            with (
                mock.patch.object(seguranca_npu, "eh_windows", return_value=False),
                mock.patch.object(Path, "write_text", _write_sysfs_fclk),
            ):
                self.assertFalse(
                    seguranca_npu.garantir_fclk_npu_subida_linux(
                        pasta_dados_fclk, raiz_drm=drm, raiz_kfd=kfd, caminho_boot_id=arq_boot
                    )
                )
                self.assertFalse(guarda_fclk.exists())
                # No unload, a trava externa pós-reboot NÃO é desfeita:
                self.assertFalse(
                    seguranca_npu.restaurar_fclk_npu_se_nenhum_vivo(
                        pasta_dados_fclk, pasta_residente=pasta_dados_fclk, caminho_boot_id=arq_boot
                    )
                )
            self.assertEqual((c0 / "power_dpm_force_performance_level").read_text(encoding="ascii").strip(), "manual")

            # Simula renumeração `card0` (outra GPU 0000:03:00.0) / `card1` (APU 0000:c4:00.0) no mesmo boot:
            (c0 / "power_dpm_force_performance_level").write_text("auto\n", encoding="ascii")
            (c0 / "pp_dpm_fclk").write_text("0: 400Mhz \n5: 1600Mhz *\n7: 2000Mhz \n", encoding="ascii")
            with (
                mock.patch.object(seguranca_npu, "eh_windows", return_value=False),
                mock.patch.object(Path, "write_text", _write_sysfs_fclk),
            ):
                self.assertTrue(
                    seguranca_npu.garantir_fclk_npu_subida_linux(
                        pasta_dados_fclk, raiz_drm=drm, raiz_kfd=kfd, caminho_boot_id=arq_boot
                    )
                )
            c1_renum = drm / "card1" / "device"
            c1_renum.mkdir(parents=True)
            (c1_renum / "vendor").write_text("0x1002\n", encoding="ascii")
            (c1_renum / "uevent").write_text("PCI_SLOT_NAME=0000:c4:00.0\n", encoding="ascii")
            (c1_renum / "power_dpm_force_performance_level").write_text("manual\n", encoding="ascii")
            (c1_renum / "pp_dpm_fclk").write_text("0: 400Mhz \n7: 2000Mhz *\n", encoding="ascii")
            (c0 / "uevent").write_text("PCI_SLOT_NAME=0000:03:00.0\n", encoding="ascii")
            (c0 / "power_dpm_force_performance_level").write_text("low\n", encoding="ascii")
            with mock.patch.object(seguranca_npu, "eh_windows", return_value=False):
                self.assertTrue(
                    seguranca_npu.restaurar_fclk_npu_se_nenhum_vivo(
                        pasta_dados_fclk, pasta_residente=pasta_dados_fclk, caminho_boot_id=arq_boot
                    )
                )
            # `card0` (dGPU) permanece intacto em `low`, e `card1` (APU) é restaurado para `auto`!
            self.assertEqual((c0 / "power_dpm_force_performance_level").read_text(encoding="ascii").strip(), "low")
            self.assertEqual((c1_renum / "power_dpm_force_performance_level").read_text(encoding="ascii").strip(), "auto")
            import shutil as _shutil
            _shutil.rmtree(drm / "card1")
            (c0 / "uevent").write_text("PCI_SLOT_NAME=0000:c4:00.0\n", encoding="ascii")

            # Com PMFW >= 10.100.8.0 (0x0a640800), mesmo em auto a NPU permanece habilitada sem mexer no FCLK e SEM emitir aviso!
            (c0 / "fw_version" / "smc_fw_version").write_text("0x0a640800\n", encoding="ascii")
            (c0 / "power_dpm_force_performance_level").write_text("auto\n", encoding="ascii")
            (c0 / "pp_dpm_fclk").write_text("0: 400Mhz \n1: 1200Mhz *\n7: 2000Mhz \n", encoding="ascii")
            diag_lnx_novo = seguranca_npu.avaliar_seguranca_npu_linux(raiz_drm=drm, raiz_kfd=kfd)
            self.assertFalse(diag_lnx_novo.desativar_npu_automatico)
            self.assertFalse(diag_lnx_novo.precisa_fixar_fclk_linux)
            buf_pmfw_ok = io.StringIO()
            with (
                mock.patch.object(seguranca_npu, "eh_windows", return_value=False),
                redirect_stderr(buf_pmfw_ok),
            ):
                self.assertFalse(
                    seguranca_npu.garantir_fclk_npu_subida_linux(pasta_dados_fclk, raiz_drm=drm, raiz_kfd=kfd)
                )
            self.assertEqual(buf_pmfw_ok.getvalue(), "")
            self.assertEqual((c0 / "power_dpm_force_performance_level").read_text(encoding="ascii").strip(), "auto")

            # Sem `smc_fw_version` legível: inspeciona DMI/SMBIOS do Linux (`StrixHaloPI-FP11 <ver>`), distinguindo 3 estados:
            # - AGESA >= 1.0.0.2b -> confirmado corrigido: não força FCLK e não avisa!
            # - AGESA <= 1.0.0.2 -> confirmado defeituoso: força FCLK = 2000 MHz e avisa!
            # - Indeterminado (DMI com `PermissionError` ou sem `StrixHaloPI-FP11`) -> não força FCLK, mas emite WARNING
            #   explícito em `stderr` (e `warn` no `doctor`) quando o FCLK não está travado em `2000 MHz`!
            (c0 / "fw_version" / "smc_fw_version").unlink()
            dmi_dir = raiz / "dmi_id"
            dmi_dir.mkdir()
            dmi_raw = raiz / "dmi_raw_inexistente"

            # DMI vazio / sem string StrixHaloPI-FP11: estado indeterminado (não força FCLK, mas sinaliza `firmware_indeterminado_linux=True`)!
            diag_sem_pmfw_vazio = seguranca_npu.avaliar_seguranca_npu_linux(
                raiz_drm=drm, raiz_kfd=kfd, caminho_dmi_tabela=dmi_raw, raiz_dmi_id=dmi_dir
            )
            self.assertFalse(diag_sem_pmfw_vazio.precisa_fixar_fclk_linux)
            self.assertTrue(diag_sem_pmfw_vazio.firmware_indeterminado_linux)
            self.assertIn("could not read Strix Halo PMFW/AGESA version", diag_sem_pmfw_vazio.motivo_curto)

            # `PermissionError` em `/sys/firmware/dmi/tables/DMI` sem `smc_fw_version` e sem string `StrixHaloPI-FP11` em `dmi/id/*`:
            dmi_restrito = raiz / "DMI_root_only"
            dmi_restrito.write_bytes(b"\x00\x18\x00\x00GEEKOM\x000.13 StrixHaloPI-FP11 1.0.0.2\x00\x00")
            (dmi_dir / "bios_version").write_text("0.13\n", encoding="ascii")
            orig_read_bytes = Path.read_bytes

            def _read_bytes_dmi_negado(self_p: Path, *a, **kw):
                if self_p == dmi_restrito:
                    raise PermissionError(errno.EACCES, "Permission denied", str(self_p))
                return orig_read_bytes(self_p, *a, **kw)

            dev_npu_falso = raiz / "accel0_falso"
            dev_npu_falso.write_bytes(b"")
            fw_npu_falso = raiz / "fw_npu_falso"
            fw_npu_falso.write_text("1.1.2.64\n", encoding="ascii")

            with mock.patch.object(Path, "read_bytes", _read_bytes_dmi_negado):
                # (a) FCLK solto (`auto`, `1200 MHz *`): emite banner WARNING na subida e `warn` no `napkin doctor`!
                diag_perm = seguranca_npu.avaliar_seguranca_npu_linux(
                    raiz_drm=drm, raiz_kfd=kfd, caminho_dmi_tabela=dmi_restrito, raiz_dmi_id=dmi_dir
                )
                self.assertFalse(diag_perm.precisa_fixar_fclk_linux)
                self.assertTrue(diag_perm.firmware_indeterminado_linux)
                self.assertIn("permission denied", diag_perm.motivo_curto)
                self.assertIn(str(dmi_restrito), diag_perm.motivo_curto)
                self.assertIn("1.0.0.2b", diag_perm.correcao_recomendada)
                self.assertIn("2000 MHz", diag_perm.correcao_recomendada)

                buf_perm_warn = io.StringIO()
                with (
                    mock.patch.object(seguranca_npu, "eh_windows", return_value=False),
                    redirect_stderr(buf_perm_warn),
                ):
                    self.assertFalse(
                        seguranca_npu.garantir_fclk_npu_subida_linux(
                            pasta_dados_fclk,
                            raiz_drm=drm,
                            raiz_kfd=kfd,
                            caminho_dmi_tabela=dmi_restrito,
                            raiz_dmi_id=dmi_dir,
                        )
                    )
                saida_perm_warn = buf_perm_warn.getvalue()
                self.assertIn("WARNING: COULD NOT READ STRIX HALO PMFW / AGESA VERSION ON LINUX", saida_perm_warn)
                self.assertIn(str(dmi_restrito), saida_perm_warn)
                self.assertIn("1.0.0.2", saida_perm_warn)
                self.assertIn("99-napkin-fclk.rules", saida_perm_warn)
                self.assertIn("2000 MHz", saida_perm_warn)
                self.assertFalse(guarda_fclk.exists())
                self.assertEqual((c0 / "power_dpm_force_performance_level").read_text(encoding="ascii").strip(), "auto")

                with (
                    mock.patch.object(cli, "eh_windows", return_value=False),
                    mock.patch.object(cli, "gpu_do_windows", return_value=False),
                    mock.patch.object(cli, "_localizar_npu_amdxdna_linux", return_value=(dev_npu_falso, fw_npu_falso)),
                    mock.patch.object(seguranca_npu, "avaliar_seguranca_npu_plataforma", return_value=diag_perm),
                ):
                    res_doc_perm = cli.conferir_npu()
                self.assertEqual(res_doc_perm.estado, "warn")
                self.assertIn("permission denied", res_doc_perm.mensagem)
                self.assertIn("2000 MHz", res_doc_perm.correcao)

                # (b) FCLK já travado em `2000 MHz` (`manual`, `7: 2000Mhz *`): subida silenciosa e `doctor` retorna `ok`!
                (c0 / "power_dpm_force_performance_level").write_text("manual\n", encoding="ascii")
                (c0 / "pp_dpm_fclk").write_text("0: 400Mhz \n7: 2000Mhz *\n", encoding="ascii")
                diag_perm_fixo = seguranca_npu.avaliar_seguranca_npu_linux(
                    raiz_drm=drm, raiz_kfd=kfd, caminho_dmi_tabela=dmi_restrito, raiz_dmi_id=dmi_dir
                )
                self.assertFalse(diag_perm_fixo.precisa_fixar_fclk_linux)
                self.assertTrue(diag_perm_fixo.firmware_indeterminado_linux)
                self.assertEqual(diag_perm_fixo.motivo_curto, "")
                buf_perm_fixo = io.StringIO()
                with (
                    mock.patch.object(seguranca_npu, "eh_windows", return_value=False),
                    redirect_stderr(buf_perm_fixo),
                ):
                    self.assertFalse(
                        seguranca_npu.garantir_fclk_npu_subida_linux(
                            pasta_dados_fclk,
                            raiz_drm=drm,
                            raiz_kfd=kfd,
                            caminho_dmi_tabela=dmi_restrito,
                            raiz_dmi_id=dmi_dir,
                        )
                    )
                self.assertEqual(buf_perm_fixo.getvalue(), "")
                with (
                    mock.patch.object(cli, "eh_windows", return_value=False),
                    mock.patch.object(cli, "gpu_do_windows", return_value=False),
                    mock.patch.object(cli, "_localizar_npu_amdxdna_linux", return_value=(dev_npu_falso, fw_npu_falso)),
                    mock.patch.object(seguranca_npu, "avaliar_seguranca_npu_plataforma", return_value=diag_perm_fixo),
                ):
                    self.assertEqual(cli.conferir_npu().estado, "ok")
                (c0 / "power_dpm_force_performance_level").write_text("auto\n", encoding="ascii")
                (c0 / "pp_dpm_fclk").write_text("0: 400Mhz \n1: 1200Mhz *\n7: 2000Mhz \n", encoding="ascii")

            # DMI com AGESA 1.0.0.2b corrigida: não toca no FCLK e não avisa!
            (dmi_dir / "bios_version").write_text("GZ302EA.314 StrixHaloPI-FP11 1.0.0.2b\n", encoding="ascii")
            diag_dmi_ok = seguranca_npu.avaliar_seguranca_npu_linux(
                raiz_drm=drm, raiz_kfd=kfd, caminho_dmi_tabela=dmi_raw, raiz_dmi_id=dmi_dir
            )
            self.assertFalse(diag_dmi_ok.precisa_fixar_fclk_linux)
            self.assertFalse(diag_dmi_ok.firmware_indeterminado_linux)
            self.assertEqual(diag_dmi_ok.agesa_detectado, "1.0.0.2b")
            buf_dmi_ok = io.StringIO()
            with (
                mock.patch.object(seguranca_npu, "eh_windows", return_value=False),
                redirect_stderr(buf_dmi_ok),
            ):
                self.assertFalse(
                    seguranca_npu.garantir_fclk_npu_subida_linux(
                        pasta_dados_fclk,
                        raiz_drm=drm,
                        raiz_kfd=kfd,
                        caminho_dmi_tabela=dmi_raw,
                        raiz_dmi_id=dmi_dir,
                    )
                )
            self.assertEqual(buf_dmi_ok.getvalue(), "")

            # DMI com AGESA 1.0.0.2 defeituosa: detecta, força FCLK = 2000 MHz, avisa e restaura!
            (dmi_dir / "bios_version").unlink()
            dmi_raw.write_bytes(b"\x00\x18\x00\x00GEEKOM\x000.13 StrixHaloPI-FP11 1.0.0.2\x00\x00")
            diag_dmi_bug = seguranca_npu.avaliar_seguranca_npu_linux(
                raiz_drm=drm, raiz_kfd=kfd, caminho_dmi_tabela=dmi_raw, raiz_dmi_id=dmi_dir
            )
            self.assertTrue(diag_dmi_bug.precisa_fixar_fclk_linux)
            self.assertFalse(diag_dmi_bug.firmware_indeterminado_linux)
            self.assertEqual(diag_dmi_bug.agesa_detectado, "1.0.0.2")
            buf_dmi_bug = io.StringIO()
            with (
                mock.patch.object(seguranca_npu, "eh_windows", return_value=False),
                mock.patch.object(Path, "write_text", _write_sysfs_fclk),
                redirect_stderr(buf_dmi_bug),
            ):
                self.assertTrue(
                    seguranca_npu.garantir_fclk_npu_subida_linux(
                        pasta_dados_fclk,
                        raiz_drm=drm,
                        raiz_kfd=kfd,
                        caminho_dmi_tabela=dmi_raw,
                        raiz_dmi_id=dmi_dir,
                    )
                )
                self.assertIn("AGESA StrixHaloPI-FP11 1.0.0.2", buf_dmi_bug.getvalue())
                self.assertIn("FORCED FCLK = 2000 MHz ON LINUX", buf_dmi_bug.getvalue())
                self.assertTrue(
                    seguranca_npu.restaurar_fclk_npu_se_nenhum_vivo(
                        pasta_dados_fclk, pasta_residente=pasta_dados_fclk
                    )
                )

            # Falha `OSError` ao gravar `fclk-npu-linux.json`:
            # - sem `--force-npu`: levanta `SystemExit` limpo;
            # - com `--force-npu`: emite banner de override no `stderr` e retorna `False`.
            (c0 / "fw_version" / "smc_fw_version").write_text("0x0a640700\n", encoding="ascii")
            (c0 / "power_dpm_force_performance_level").write_text("auto\n", encoding="ascii")
            (c0 / "pp_dpm_fclk").write_text("0: 400Mhz \n1: 1200Mhz *\n7: 2000Mhz \n", encoding="ascii")
            with (
                mock.patch.object(seguranca_npu, "eh_windows", return_value=False),
                mock.patch.object(
                    seguranca_npu,
                    "_gravar_json_atomico_fclk",
                    side_effect=OSError(errno.ENOSPC, "No space left on device"),
                ),
            ):
                with self.assertRaises(SystemExit) as ctx_guarda_io:
                    seguranca_npu.garantir_fclk_npu_subida_linux(
                        pasta_dados_fclk, force_npu=False, raiz_drm=drm, raiz_kfd=kfd
                    )
                self.assertIn("CANNOT FORCE STRIX HALO FCLK = 2000 MHz ON LINUX", str(ctx_guarda_io.exception))
                self.assertIn("could not write FCLK guard", str(ctx_guarda_io.exception))

                buf_guarda_force = io.StringIO()
                with redirect_stderr(buf_guarda_force):
                    self.assertFalse(
                        seguranca_npu.garantir_fclk_npu_subida_linux(
                            pasta_dados_fclk, force_npu=True, raiz_drm=drm, raiz_kfd=kfd
                        )
                    )
                self.assertIn("OVERRIDING FAILED LINUX STRIX HALO FCLK PIN", buf_guarda_force.getvalue())
                self.assertIn("could not write FCLK guard", buf_guarda_force.getvalue())

            # `restaurar_fclk_npu_linux` após expiração do ticket `sudo`:
            # - sem TTY (ou se `sudo` falhar), não bloqueia, preserva a guarda e imprime `echo <dpm> | sudo tee <arq_dpm>`;
            # - num terminal interativo (`_stdin_eh_tty_interativo() == True`), eleva via `sudo tee` interativo e restaura!
            with (
                mock.patch.object(seguranca_npu, "eh_windows", return_value=False),
                mock.patch.object(Path, "write_text", _write_sysfs_fclk),
            ):
                self.assertTrue(
                    seguranca_npu.garantir_fclk_npu_subida_linux(pasta_dados_fclk, raiz_drm=drm, raiz_kfd=kfd)
                )
            self.assertTrue(guarda_fclk.is_file())

            chamadas_restore_sudo: list[tuple[str, str, bool]] = []

            def _sudo_ticket_expirado(alvo_p: Path, conteudo_s: str, *, interativo: bool = False) -> bool:
                chamadas_restore_sudo.append((alvo_p.name, conteudo_s.strip(), interativo))
                if not interativo:
                    return False
                orig_write(alvo_p, conteudo_s, encoding="ascii")
                return True

            # 1) Sem TTY (`_stdin_eh_tty_interativo == False`): não chama `interativo=True` e imprime comando manual exato!
            buf_rest_falha = io.StringIO()
            with (
                mock.patch.object(seguranca_npu, "eh_windows", return_value=False),
                mock.patch.object(Path, "write_text", _write_negado),
                mock.patch.object(seguranca_npu, "_stdin_eh_tty_interativo", return_value=False),
                mock.patch.object(seguranca_npu, "_executar_sudo_tee_linux", side_effect=_sudo_ticket_expirado),
                redirect_stderr(buf_rest_falha),
            ):
                self.assertFalse(seguranca_npu.restaurar_fclk_npu_linux(pasta_dados_fclk))
            self.assertEqual(chamadas_restore_sudo, [("power_dpm_force_performance_level", "auto", False)])
            self.assertTrue(guarda_fclk.is_file())
            self.assertIn(
                f"echo auto | sudo tee {c0 / 'power_dpm_force_performance_level'}",
                buf_rest_falha.getvalue(),
            )

            # 2) Descarga automática do servidor (`permitir_sudo_interativo=False`, padrão) MESMO com TTY aberto:
            # nunca bloqueia esperando senha (A26)!
            chamadas_restore_sudo.clear()
            buf_rest_auto = io.StringIO()
            with (
                mock.patch.object(seguranca_npu, "eh_windows", return_value=False),
                mock.patch.object(Path, "write_text", _write_negado),
                mock.patch.object(seguranca_npu, "_stdin_eh_tty_interativo", return_value=True),
                mock.patch.object(seguranca_npu, "_executar_sudo_tee_linux", side_effect=_sudo_ticket_expirado),
                redirect_stderr(buf_rest_auto),
            ):
                self.assertFalse(seguranca_npu.restaurar_fclk_npu_linux(pasta_dados_fclk))
            self.assertEqual(chamadas_restore_sudo, [("power_dpm_force_performance_level", "auto", False)])
            self.assertTrue(guarda_fclk.is_file())

            # 3) Em `napkin resident --stop` interativo (`permitir_sudo_interativo=True` + TTY): tenta `sudo -n tee`,
            # faz fallback `sudo tee` e restaura!
            chamadas_restore_sudo.clear()
            with (
                mock.patch.object(seguranca_npu, "eh_windows", return_value=False),
                mock.patch.object(Path, "write_text", _write_negado),
                mock.patch.object(seguranca_npu, "_stdin_eh_tty_interativo", return_value=True),
                mock.patch.object(seguranca_npu, "_executar_sudo_tee_linux", side_effect=_sudo_ticket_expirado),
            ):
                self.assertTrue(
                    seguranca_npu.restaurar_fclk_npu_linux(pasta_dados_fclk, permitir_sudo_interativo=True)
                )
            self.assertEqual(
                chamadas_restore_sudo,
                [
                    ("power_dpm_force_performance_level", "auto", False),
                    ("power_dpm_force_performance_level", "auto", True),
                ],
            )
            self.assertFalse(guarda_fclk.exists())
            self.assertEqual((c0 / "power_dpm_force_performance_level").read_text(encoding="ascii").strip(), "auto")

        # 5) Resolução de flags (--no-npu, --force-npu, --eco-mode) e montagem de configuração `sem_npu=True` (`ROTA_LOTE_GPU`).
        with self.assertRaises(SystemExit):
            seguranca_npu.resolver_modo_sem_npu_subida(no_npu=True, force_npu=True, emitir_aviso=False)
        with self.assertRaises(SystemExit):
            seguranca_npu.resolver_modo_sem_npu_subida(no_npu=True, modo_eco=True, emitir_aviso=False)
        buf_warn = io.StringIO()
        with redirect_stderr(buf_warn):
            sem_npu_a9, aviso_a9 = seguranca_npu.resolver_modo_sem_npu_subida(diagnostico=diag_a9)
        self.assertTrue(sem_npu_a9)
        self.assertIsNotNone(aviso_a9)
        self.assertIn("STARTING WITHOUT NPU", buf_warn.getvalue())

        buf_force = io.StringIO()
        with redirect_stderr(buf_force):
            sem_npu_f, aviso_f = seguranca_npu.resolver_modo_sem_npu_subida(force_npu=True, diagnostico=diag_a9)
        self.assertFalse(sem_npu_f)
        self.assertIsNone(aviso_f)
        self.assertIn("--force-npu OVERRIDING", buf_force.getvalue())

        molde_q4 = dict(pacote.carregar_molde("qwen4-35b-a3b"), visao=None, dflash2=None)
        molde_q4["argv"] = [a for a in molde_q4["argv"] if "{visao}" not in a]
        dados_reg_nonpu = {"contrato_carga": {"pesos": "/pesos/qwen4-35b-a3b"}, "sem_npu": True, "estado": {"sem_npu": True}}
        with tempfile.TemporaryDirectory() as tmp_cfg:
            p_tmp = Path(tmp_cfg)
            cfg_nonpu = pacote.montar_configuracao(
                molde_q4, p_tmp / "compartilhado.json", dados_reg_nonpu, 1, 65536,
                p_tmp / "pacote", p_tmp / "motor", gdn_mxfp4=0, modo="normal", sem_npu=True,
            )
            self.assertIn("-nonpu-", cfg_nonpu.name)
            dados_cfg_nonpu = json.loads(cfg_nonpu.read_text(encoding="utf-8"))
            self.assertEqual(dados_cfg_nonpu["perfis_vagas"]["1"]["lote_rota"], ROTA_LOTE_GPU)
            man_nonpu = json.loads(Path(dados_cfg_nonpu["manifesto_referencia"]).read_text(encoding="utf-8"))
            self.assertIn("prefill_NPU=nao", man_nonpu["argumentos_HOST"])
            self.assertFalse(any(a.startswith("prefill_NPU_") for a in man_nonpu["argumentos_HOST"]))
            argv_lote = argv_troca_lote(man_nonpu["argumentos_HOST"], 1, ROTA_LOTE_GPU, 16384, kv_cache="bf16")
            self.assertIn("prefill_NPU=nao", argv_lote)


class TestTermometroADLSensoresParciais(unittest.TestCase):
    """Testes de `TermometroADL` aceitando temperatura (28) sem potência (23) e vice-versa."""

    def _criar_adl_falso(self, *, suporta_temp: bool, suporta_pot: bool):
        """Constrói mocks de `atiadlxx.dll`, `msvcrt` e `WINFUNCTYPE` para instanciar `TermometroADL` em Linux/CPU."""
        destruidos: list[bool] = []

        class _DLLFalsa:
            def ADL2_Main_Control_Create(self, _aloc, _enum_conectados, ptr_ctx):
                ctypes.cast(ptr_ctx, ctypes.POINTER(ctypes.c_void_p))[0] = 0x1234
                return 0

            def ADL2_Adapter_NumberOfAdapters_Get(self, _ctx, ptr_num):
                ctypes.cast(ptr_num, ctypes.POINTER(ctypes.c_int))[0] = 1
                return 0

            def ADL2_New_QueryPMLogData_Get(self, _ctx, _adaptador, ptr_saida):
                saida = ctypes.cast(ptr_saida, ctypes.POINTER(sistema.SaidaPMLogADL)).contents
                saida.sensores[sistema.SENSOR_RELOGIO_GFX_ADL].suportado = 1
                saida.sensores[sistema.SENSOR_RELOGIO_GFX_ADL].valor = 1800
                saida.sensores[sistema.SENSOR_TEMPERATURA_ADL].suportado = int(suporta_temp)
                saida.sensores[sistema.SENSOR_TEMPERATURA_ADL].valor = 61
                saida.sensores[sistema.SENSOR_POTENCIA_ADL].suportado = int(suporta_pot)
                saida.sensores[sistema.SENSOR_POTENCIA_ADL].valor = 27
                return 0

            def ADL2_Main_Control_Destroy(self, _ctx):
                destruidos.append(True)
                return 0

        dll_falsa = _DLLFalsa()
        msvcrt_falso = mock.Mock()
        msvcrt_falso.malloc = mock.Mock(return_value=0)

        def _cdll_falso(nome: str):
            return dll_falsa if nome == "atiadlxx.dll" else msvcrt_falso

        return _cdll_falso, destruidos

    def test_aceita_apenas_temperatura_ou_apenas_potencia_e_recusa_nenhum(self) -> None:
        """`TermometroADL` aceita sensor 28 isolado ou sensor 23 isolado, e falha quando ambos faltam."""
        for sup_temp, sup_pot, esperado in (
            (True, False, {"gpu_temp_c": 61.0}),
            (False, True, {"power_w": 27.0}),
            (True, True, {"gpu_temp_c": 61.0, "power_w": 27.0}),
        ):
            cdll_fn, _ = self._criar_adl_falso(suporta_temp=sup_temp, suporta_pot=sup_pot)
            with (
                mock.patch.object(ctypes, "CDLL", side_effect=cdll_fn),
                mock.patch.object(ctypes, "WINFUNCTYPE", create=True, return_value=lambda fn: fn),
            ):
                term = sistema.TermometroADL()
                self.assertEqual(term.amostrar(), esperado)

        cdll_nenhum, destruidos = self._criar_adl_falso(suporta_temp=False, suporta_pot=False)
        with (
            mock.patch.object(ctypes, "CDLL", side_effect=cdll_nenhum),
            mock.patch.object(ctypes, "WINFUNCTYPE", create=True, return_value=lambda fn: fn),
        ):
            with self.assertRaises(RuntimeError):
                sistema.TermometroADL()
            self.assertEqual(len(destruidos), 1)


class TestRegressoesReviewMultiarch(unittest.TestCase):
    """Cobre achados A1, A10, A11, A12, A13 e A14 do review multi-arch / v2."""

    def test_release_legada_sem_alvos_gpu_assume_apenas_gfx1151(self) -> None:
        """Seção `release` legada sem `alvos_gpu` continua aceita em `gfx1151` e é recusada em `gfx1150`/`gfx1152`."""
        secao_legada = {
            "binarios": {nome: {"partes": ["x"], "sha256": "0" * 64, "bytes": 1} for nome in release.nomes_artefatos_build()},
            "requisitos": {},
        }
        with (
            mock.patch.object(release, "eh_windows", return_value=True),
            mock.patch.object(release, "detectar_alvos_gpu_maquina", return_value=["gfx1151"]),
        ):
            self.assertIsNone(release._recusa_binarios(secao_legada, "qwen4-35b-a3b"))
        with (
            mock.patch.object(release, "eh_windows", return_value=True),
            mock.patch.object(release, "detectar_alvos_gpu_maquina", return_value=["gfx1150"]),
        ):
            recusa = release._recusa_binarios(secao_legada, "qwen4-35b-a3b")
            self.assertIsNotNone(recusa)
            self.assertIn("gfx1151", recusa)
            self.assertIn("napkin build qwen4-35b-a3b", recusa)

    def test_perguntar_vagas_e_perguntar_kv_cache_em_48gb_usam_fp8_automatico(self) -> None:
        """No menu interativo onde só `1 x 65536 FP8` cabe, `perguntar_vagas` oferece `1` e `perguntar_kv_cache` escolhe `fp8`."""
        with tempfile.TemporaryDirectory() as tmp:
            pasta_res = Path(tmp)
            # No Windows (sem transbordo Linux), 1x65536 BF16 exige 7.13 GiB e 1x65536 FP8 exige 7.01 GiB:
            # com 7.05 GiB livres na GPU, BF16 não cabe e FP8 cabe!
            (pasta_res / "compartilhado.json").write_text(
                json.dumps({"estado": {"pronto": {"livre_GPU": int(7.05 * (1024 ** 3))}}}),
                encoding="utf-8",
            )
            with (
                mock.patch("sys.platform", "win32"),
                mock.patch.object(cli, "PASTA_DADOS_RESIDENTE", pasta_res),
                mock.patch.object(cli, "memoria_host_livre", return_value=int(8.0 * (1024 ** 3))),
                mock.patch("builtins.input", return_value="1"),
            ):
                vagas = cli.perguntar_vagas("qwen4-35b-a3b")
                self.assertEqual(vagas, 1)
                kv = cli.perguntar_kv_cache("qwen4-35b-a3b", vagas=vagas)
                self.assertEqual(kv, "fp8")

    def test_windows_eco_mode_nao_eleva_perfil_ghelper_abaixo_de_40w(self) -> None:
        """Se o perfil atual do G-Helper já estiver em 25/28 W (<= 40 W), `verificar_potencia_eco_somente_leitura` devolve 28 W sem tocar no arquivo."""
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            appdata = pasta / "AppData"
            gh = appdata / "GHelper"
            gh.mkdir(parents=True)
            cfg = gh / "config.json"
            texto_cfg = json.dumps(
                {
                    "performance_mode": 2,
                    "auto_apply_power_2": 1,
                    "limit_total_2": 25,
                    "limit_slow_2": 25,
                    "limit_fast_2": 28,
                }
            )
            cfg.write_text(texto_cfg, encoding="utf-8")
            with (
                mock.patch.object(energia, "eh_windows", return_value=True),
                mock.patch.dict(os.environ, {"APPDATA": str(appdata)}),
            ):
                ef = energia.verificar_potencia_eco_somente_leitura()
            self.assertEqual(ef, 28)
            self.assertEqual(cfg.read_text(encoding="utf-8"), texto_cfg)
            self.assertFalse(energia.caminho_guarda_eco(pasta / "dados").exists())

    def test_multiarch_radeon_8040s_filtro_gpu_targets_e_dica_gtt_visivel(self) -> None:
        """Cobre Radeon 8040S (`gfx1151`), bloqueio de modelos `gfx1151`-only em `gfx1150` e desconto do carveout UMA no GTT."""
        # 1) Radeon 8040S reconhecida como gfx1151 no Windows (sem vazar nome comercial em detectar_alvos_gpu_maquina).
        with (
            mock.patch.object(cli, "eh_windows", return_value=True),
            mock.patch.object(release, "eh_windows", return_value=True),
            mock.patch.object(
                cli,
                "powershell_json",
                return_value=[{"Name": "AMD Radeon(TM) 8040S Graphics", "DriverVersion": "32.0.32029.2010"}],
            ),
        ):
            self.assertEqual(cli.conferir_gpu().estado, "ok")
            self.assertEqual(release.detectar_alvos_gpu_maquina(), ["gfx1151"])
            self.assertTrue(cli._gpu_eh_strix_halo())

        # 2) Em gfx1150 com 128 GB (Modo Unificado Linux: 2.0 GB UMA + 113.4 GB GTT), `conferir_memoria` e `build.build` recusam `qwen3.8-flash-next` (`gfx1151`-only) e aprovam `qwen4-35b-a3b`.
        with (
            mock.patch.object(cli, "ler_config_local", return_value={}),
            mock.patch.object(cli, "eh_windows", return_value=False),
            mock.patch.object(cli, "gpu_do_windows", return_value=False),
            mock.patch.object(cli, "_vram_uma_apu_linux_gb", return_value=2.0),
            mock.patch.object(cli, "_ler_rlimit_memlock_bytes", return_value=None),
            mock.patch.object(cli, "ler_memoria", return_value=(115.4, 128.0)),
            mock.patch.object(release, "detectar_alvos_gpu_maquina", return_value=["gfx1150"]),
        ):
            res_todos = cli.conferir_memoria(None)
            self.assertEqual(res_todos.estado, "ok")
            self.assertIn("Qwen4-35B-A3B", res_todos.mensagem)
            self.assertNotIn("Qwen3.8-Flash-Next", res_todos.mensagem)
            self.assertEqual(cli.conferir_memoria("qwen3.8-flash-next").estado, "fail")
            from napkin import build as modulo_build
            with self.assertRaises(SystemExit):
                modulo_build.build("qwen3.8-flash-next", ensaio=False)

        # 3) `_dica_gtt_linux` e `_correcao_falta_memoria` usam 90% da RAM visível (ex.: 48 GB física com 16 GB UMA -> 32 GB visível -> 90% = 29491 MiB; 128 GB com 2 GB UMA -> 116121 MiB = `install.sh`).
        with (
            mock.patch.object(cli, "eh_windows", return_value=False),
            mock.patch.object(cli, "gpu_do_windows", return_value=False),
            mock.patch.object(cli, "_vram_uma_apu_linux_gb", return_value=16.0),
        ):
            dica = cli._dica_gtt_linux(cli.modelo_por_id("qwen4-35b-a3b")["memory"], gpu=20.0, fisica=48.0)
            self.assertIn("amdgpu.gttsize=29491", dica)
        with (
            mock.patch.object(cli, "eh_windows", return_value=False),
            mock.patch.object(cli, "gpu_do_windows", return_value=False),
            mock.patch.object(cli, "_vram_uma_apu_linux_gb", return_value=2.0),
        ):
            corr_128 = cli._correcao_falta_memoria(
                "Qwen4-35B-A3B", cli.modelo_por_id("qwen4-35b-a3b")["memory"], gpu=64.0, fisica=128.0
            )
            self.assertIn("amdgpu.gttsize=116121", corr_128)
            self.assertNotIn("sudo ./installer/install.sh", corr_128)

        # 4) `_selecionar_cartao_apu_drm_linux` ignora dGPU discreta `card0` quando KFD aponta `card1` como APU RDNA 3.5.
        with tempfile.TemporaryDirectory() as tmp:
            raiz = Path(tmp)
            drm = raiz / "drm"
            kfd = raiz / "kfd"
            (kfd / "1").mkdir(parents=True)
            (kfd / "1" / "properties").write_text("gfx_target_version 110500\ndomain 0\nlocation_id 50176\n", encoding="ascii")
            c0 = drm / "card0" / "device"
            c0.mkdir(parents=True)
            (c0 / "vendor").write_text("0x1002\n", encoding="ascii")
            (c0 / "uevent").write_text("PCI_SLOT_NAME=0000:03:00.0\n", encoding="ascii")
            (c0 / "mem_info_vram_total").write_text(str(16 * 2**30), encoding="ascii")
            c1 = drm / "card1" / "device"
            c1.mkdir(parents=True)
            (c1 / "vendor").write_text("0x1002\n", encoding="ascii")
            (c1 / "uevent").write_text("PCI_SLOT_NAME=0000:c4:00.0\n", encoding="ascii")
            (c1 / "mem_info_vram_total").write_text(str(4 * 2**30), encoding="ascii")
            self.assertEqual(cli._selecionar_cartao_apu_drm_linux(drm, kfd), c1)
            self.assertAlmostEqual(cli._vram_uma_apu_linux_gb(drm, kfd), 4.0)

        # 5) Em `pull`, visão + `shared_expert` pendentes juntos:
        #    - `< 3 GB` (ex.: `2.4 GB`): nem a visão cabe -> `SystemExit` (`does not fit`);
        #    - `3..5 GB` (ex.: `4.2 GB`): a visão (`3 GB`) cabe e a migração opcional `shared_expert` (`5 GB` somados) é
        #      adiada sem bloquear o download da visão!
        #    - `>= 5 GB` (ex.: `5.1 GB`): ambos cabem e `shared_expert` fica ativo para migração.
        with tempfile.TemporaryDirectory() as tmp_pull:
            raiz_pesos = Path(tmp_pull)
            (raiz_pesos / "qwen4-35b-a3b").mkdir()
            modelo_q4_cat = [dict(cli.modelo_por_id("qwen4-35b-a3b"))]
            for gb_livres, deve_caber, texto_esp in (
                (2.4, False, "does not fit"),
                (4.2, True, "shared_expert BF16 update deferred: needs 5 GB free"),
                (5.1, True, "shared_expert BF16 update available"),
            ):
                uso_falso = mock.Mock(free=int(gb_livres * 1024**3))
                args_pull = cli.montar_argumentos().parse_args(
                    ["pull", "qwen4-35b-a3b", "--weights-root", str(raiz_pesos), "--recommend-only"]
                )
                buf_out = io.StringIO()
                with (
                    mock.patch.object(cli, "carregar_catalogo", return_value=modelo_q4_cat),
                    mock.patch.object(cli, "modelo_do_catalogo", return_value=modelo_q4_cat[0]),
                    mock.patch.object(cli, "pesos_prontos", return_value=True),
                    mock.patch.object(cli, "_visao_pendente_no_pull", return_value=True),
                    mock.patch.object(cli, "_mtp_pendente_no_pull", return_value=False),
                    mock.patch.object(cli, "_shared_expert_pendente_no_pull", return_value=True),
                    mock.patch.object(cli, "ler_memoria", return_value=(64.0, 128.0)),
                    mock.patch("napkin.release.detectar_alvos_gpu_maquina", return_value=["gfx1151"]),
                    mock.patch("shutil.disk_usage", return_value=uso_falso),
                    mock.patch("sys.stdout", buf_out),
                ):
                    if deve_caber:
                        self.assertEqual(cli.pull(args_pull), 0)
                    else:
                        with self.assertRaises(SystemExit):
                            cli.pull(args_pull)
                self.assertIn(texto_esp, buf_out.getvalue())

            # 6) Com visão JÁ presente (`_visao_pendente_no_pull == False`) e `< 4 GB` livres (ex.: `2.5 GB`), a pasta `v1`
            #    já é funcional: `pull` adia apenas a migração opcional `shared_expert` sem bloquear `qwen4-35b-a3b` com `does not fit`!
            uso_2_5gb = mock.Mock(free=int(2.5 * 1024**3))
            args_pull_v1_ok = cli.montar_argumentos().parse_args(
                ["pull", "qwen4-35b-a3b", "--weights-root", str(raiz_pesos), "--recommend-only"]
            )
            with (
                mock.patch.object(cli, "carregar_catalogo", return_value=modelo_q4_cat),
                mock.patch.object(cli, "modelo_do_catalogo", return_value=modelo_q4_cat[0]),
                mock.patch.object(cli, "pesos_prontos", return_value=True),
                mock.patch.object(cli, "_visao_pendente_no_pull", return_value=False),
                mock.patch.object(cli, "_mtp_pendente_no_pull", return_value=False),
                mock.patch.object(cli, "_shared_expert_pendente_no_pull", return_value=True),
                mock.patch.object(cli, "ler_memoria", return_value=(64.0, 128.0)),
                mock.patch("napkin.release.detectar_alvos_gpu_maquina", return_value=["gfx1151"]),
                mock.patch("shutil.disk_usage", return_value=uso_2_5gb),
            ):
                self.assertEqual(cli.pull(args_pull_v1_ok), 0)

            # 7) Em `pull all`, Qwen4 `v1` já completo com visão + modelo novo de `123 GB` + Mistral com pasta já criada
            #    em retomada (`pesos_prontos == False`, não está em `novos`), com `125 GB` livres:
            #    adia a migração opcional `shared_expert` do Qwen4 (`123 + 4 = 127 > 125`), baixa o Flash-Next novo E
            #    retoma o Mistral sem descartá-lo!
            (raiz_pesos / "mistral-5-nano").mkdir(exist_ok=True)
            modelo_fn_cat = dict(cli.modelo_por_id("qwen3.8-flash-next"))
            modelo_m5_cat = dict(cli.modelo_por_id("mistral-5-nano"))
            tres_modelos = [modelo_fn_cat, modelo_m5_cat, modelo_q4_cat[0]]
            uso_125gb = mock.Mock(free=int(125.0 * 1024**3))
            args_pull_all = cli.montar_argumentos().parse_args(
                ["pull", "all", "--weights-root", str(raiz_pesos), "--yes"]
            )
            chamados_baixar: list[str] = []
            with (
                mock.patch.object(cli, "carregar_catalogo", return_value=tres_modelos),
                mock.patch.object(cli, "pesos_prontos", side_effect=lambda p, m: m["id"] == "qwen4-35b-a3b"),
                mock.patch.object(cli, "_visao_pendente_no_pull", return_value=False),
                mock.patch.object(cli, "_mtp_pendente_no_pull", return_value=False),
                mock.patch.object(cli, "_shared_expert_pendente_no_pull", side_effect=lambda p, m: m["id"] == "qwen4-35b-a3b"),
                mock.patch.object(cli, "ler_memoria", return_value=(64.0, 128.0)),
                mock.patch("napkin.release.detectar_alvos_gpu_maquina", return_value=["gfx1151"]),
                mock.patch("napkin.release.garantir_pacote"),
                mock.patch.object(cli, "preparar_rocm"),
                mock.patch.object(cli, "avisar_hf_token"),
                mock.patch.object(cli, "baixar_modelo", side_effect=lambda m, *a, **kw: chamados_baixar.append(m["id"]) or None),
                mock.patch("shutil.disk_usage", return_value=uso_125gb),
            ):
                self.assertEqual(cli.pull(args_pull_all), 0)
            self.assertEqual(sorted(chamados_baixar), ["mistral-5-nano", "qwen3.8-flash-next"])

    def test_linux_localizar_power1_cap_ignora_dgpu_quando_kfd_aponta_igpu_sem_cap(self) -> None:
        """Em sistema híbrido APU RDNA 3.5 + dGPU AMD discreta, não retorna `power1_cap` da dGPU se a APU não o expuser."""
        with tempfile.TemporaryDirectory() as tmp:
            raiz = Path(tmp)
            drm = raiz / "drm"
            kfd = raiz / "kfd_nodes"
            # Nó KFD da APU gfx1150 em 0000:c4:00.0 -> location_id = (0xc4 << 8) | (0 << 3) = 0xc400 = 50176
            n1 = kfd / "1"
            n1.mkdir(parents=True)
            (n1 / "properties").write_text("gfx_target_version 110500\ndomain 0\nlocation_id 50176\n", encoding="ascii")

            # card0 = dGPU discreta em 0000:03:00.0 COM power1_cap
            c0 = drm / "card0" / "device"
            (c0 / "hwmon" / "hwmon0").mkdir(parents=True)
            (c0 / "vendor").write_text("0x1002\n", encoding="ascii")
            (c0 / "uevent").write_text("PCI_SLOT_NAME=0000:03:00.0\n", encoding="ascii")
            (c0 / "hwmon" / "hwmon0" / "power1_cap").write_text("180000000\n", encoding="ascii")

            # card1 = iGPU APU em 0000:c4:00.0 SEM power1_cap -> deve devolver None!
            c1 = drm / "card1" / "device"
            c1.mkdir(parents=True)
            (c1 / "vendor").write_text("0x1002\n", encoding="ascii")
            (c1 / "uevent").write_text("PCI_SLOT_NAME=0000:c4:00.0\n", encoding="ascii")
            self.assertIsNone(energia._localizar_power1_cap_linux(drm, kfd))

            # Quando a iGPU expõe power1_cap, seleciona card1 (iGPU) mesmo com card0 (dGPU) enumerado antes!
            (c1 / "hwmon" / "hwmon1").mkdir(parents=True)
            cap_apu = c1 / "hwmon" / "hwmon1" / "power1_cap"
            cap_apu.write_text("35000000\n", encoding="ascii")
            self.assertEqual(energia._localizar_power1_cap_linux(drm, kfd), cap_apu)

    def test_windows_gpu_amd_fora_da_lista_rdna35_recusada_no_pull_release_e_build(self) -> None:
        """GPU Radeon incompatível no Windows (ex.: RX 9070 XT sem iGPU RDNA 3.5) é devolvida e recusada antes de baixar ou compilar."""
        from napkin import build as modulo_build
        from napkin import release as modulo_release

        with (
            mock.patch.object(modulo_release, "eh_windows", return_value=True),
            mock.patch.object(cli, "powershell_json", return_value=[{"Name": "AMD Radeon RX 9070 XT"}]),
        ):
            alvos = modulo_release.detectar_alvos_gpu_maquina()
            self.assertEqual(alvos, ["AMD Radeon RX 9070 XT"])

            # 1) `_recusa_binarios` recusa explicitamente o pacote pré-compilado
            secao_rel = {
                "alvos_gpu": ["gfx1151", "gfx1150", "gfx1152"],
                "binarios": {n: {} for n in modulo_release.nomes_artefatos_build()},
            }
            recusa = modulo_release._recusa_binarios(secao_rel, "qwen4-35b-a3b")
            self.assertIsNotNone(recusa)
            self.assertIn("AMD Radeon RX 9070 XT", str(recusa))

            # 2) `modelo_suporta_gpu_maquina` recusa o modelo antes do download no `pull`
            ok_gpu, alvos_mod, alvos_det = cli.modelo_suporta_gpu_maquina(
                cli.modelo_por_id("qwen4-35b-a3b"), alvos
            )
            self.assertFalse(ok_gpu)
            self.assertIn("gfx1151", alvos_mod)
            self.assertEqual(alvos_det, ["AMD Radeon RX 9070 XT"])

            # 3) `napkin build qwen4-35b-a3b` recusa explicitamente antes de invocar o compilador
            with self.assertRaises(SystemExit) as ctx_b:
                modulo_build.build("qwen4-35b-a3b", ensaio=False, sem_perguntar=True)
            self.assertIn("AMD Radeon RX 9070 XT", str(ctx_b.exception))


class TestRyzenAI300PnpDeviceIdGttDflash2EMtp8(unittest.TestCase):
    """Cobre `PNPDeviceID` OEM genérico, `/sys/class/accel` `amdxdna`, GTT livre real, `dflash2_pesos` 1/2/4, híbridos ADL/LUID e `LIMITE_MTP_LOTE == 8`."""

    def test_pnp_device_id_radeon_generico_e_npu_windows_e_amdxdna_linux(self) -> None:
        """`AMD Radeon(TM) Graphics` genérico é resolvido por `PNPDeviceID` (`1586`/`150E`/`1114`), NPU `17F0` e `/sys/class/accel` `amdxdna`."""
        casos_pci = (
            ("PCI\\VEN_1002&DEV_1586&SUBSYS_12341043&REV_C1\\4&111", "gfx1151", True),
            ("PCI\\VEN_1002&DEV_150E&SUBSYS_1A2B17AA&REV_C2\\4&222", "gfx1150", False),
            ("PCI\\VEN_1002&DEV_1114&SUBSYS_3C4D103C&REV_C4\\4&333", "gfx1152", False),
        )
        for pnp_id, alvo_esp, eh_halo in casos_pci:
            adaptadores_oem = [
                {
                    "Name": "NVIDIA GeForce RTX 4060 Laptop GPU",
                    "DriverVersion": "32.0.15.6094",
                    "PNPDeviceID": "PCI\\VEN_10DE&DEV_28E0&SUBSYS_0000\\4&999",
                },
                {
                    "Name": "AMD Radeon(TM) Graphics",
                    "DriverVersion": "32.0.32029.2010",
                    "PNPDeviceID": pnp_id,
                },
            ]
            with (
                mock.patch.object(cli, "eh_windows", return_value=True),
                mock.patch.object(release, "eh_windows", return_value=True),
                mock.patch.object(cli, "powershell_json", return_value=adaptadores_oem),
            ):
                res_gpu = cli.conferir_gpu()
                self.assertEqual(res_gpu.estado, "ok")
                self.assertIn(alvo_esp, res_gpu.mensagem)
                self.assertEqual(release.detectar_alvos_gpu_maquina(), [alvo_esp])
                self.assertEqual(cli._gpu_eh_strix_halo(), eh_halo)

        # NPU Windows com nome OEM localizado/genérico mas PCI ID `VEN_1022&DEV_17F0`.
        with tempfile.TemporaryDirectory() as tmp:
            sysroot = Path(tmp)
            xrt_exe = sysroot / "System32" / "AMD" / "xrt-smi.exe"
            xrt_exe.parent.mkdir(parents=True)
            xrt_exe.write_bytes(b"MZ")
            drivers_npu = [
                {
                    "DeviceName": "AMD IPU Device",
                    "DriverVersion": "32.0.20102.4480",
                    "DeviceID": "PCI\\VEN_1022&DEV_17F0&SUBSYS_12341043&REV_11\\4&ABC",
                }
            ]
            with (
                mock.patch.object(cli, "eh_windows", return_value=True),
                mock.patch.dict(os.environ, {"SystemRoot": str(sysroot)}),
                mock.patch.object(cli, "powershell_json", return_value=drivers_npu),
            ):
                self.assertEqual(cli.conferir_npu().estado, "ok")

        # Linux `/sys/class/accel/accel*`: ignora `accel0` de outro driver e seleciona `accel1` com symlink `amdxdna`.
        with tempfile.TemporaryDirectory() as tmp_acc:
            raiz_acc = Path(tmp_acc)
            sys_acc = raiz_acc / "sys_accel"
            dev_acc = raiz_acc / "dev_accel"
            drv_outro = raiz_acc / "drivers" / "ivpu"
            drv_xdna = raiz_acc / "drivers" / "amdxdna"
            drv_outro.mkdir(parents=True)
            drv_xdna.mkdir(parents=True)
            dev_acc.mkdir(parents=True)

            a0 = sys_acc / "accel0" / "device"
            a0.mkdir(parents=True)
            (a0 / "driver").symlink_to(drv_outro)
            (dev_acc / "accel0").write_bytes(b"")

            a1 = sys_acc / "accel1" / "device"
            a1.mkdir(parents=True)
            (a1 / "driver").symlink_to(drv_xdna)
            (a1 / "fw_version").write_text("1.1.2.64\n", encoding="ascii")
            (dev_acc / "accel1").write_bytes(b"")

            achado = cli._localizar_npu_amdxdna_linux(sys_acc, dev_acc)
            self.assertIsNotNone(achado)
            assert achado is not None
            self.assertEqual(achado[0], dev_acc / "accel1")
            with (
                mock.patch.object(cli, "eh_windows", return_value=False),
                mock.patch.object(cli, "gpu_do_windows", return_value=False),
                mock.patch.object(cli, "_localizar_npu_amdxdna_linux", return_value=achado),
            ):
                disp_ok, motivo_npu = cli.npu_disponivel()
                self.assertTrue(disp_ok, motivo_npu)
                res_npu_lnx = cli.conferir_npu()
                self.assertEqual(res_npu_lnx.estado, "ok")
                self.assertIn("accel1", res_npu_lnx.mensagem)

    def test_pacote_transbordo_linux_limitado_por_gtt_livre_real(self) -> None:
        """No Linux, `escolher_combinacao` limita o transbordo de VRAM para RAM pelo `GTT` livre real (`gtt_total - gtt_used`)."""
        molde = pacote.carregar_molde("qwen4-35b-a3b")
        gib = pacote.GIB
        # 1x65536 BF16 pede 7.13 + 1.0 = 8.13 GiB de GPU. Com `livre_gpu = 0.375 GiB` (carveout 512 MB), `transborda = ~7.76 GiB`.
        # Mesmo com `livre_host = 24 GiB`, se `gtt_livre` real for só `4.0 GiB` (23.75 - 19.75 GiB já usados pelos pesos), deve recusar!
        with (
            mock.patch("sys.platform", "linux"),
            mock.patch.object(pacote, "_gtt_livre_apu_linux", return_value=int(4.0 * gib)),
        ):
            with self.assertRaises(SystemExit) as ctx_gtt:
                pacote.escolher_combinacao(molde, 1, 65536, int(0.375 * gib), int(24 * gib), kv_cache="bf16")
            self.assertIn("free GTT", str(ctx_gtt.exception))

        # Com `gtt_livre = 16.0 GiB` (após `amdgpu.gttsize` / `ttm.pages_limit` ampliados), o transbordo cabe!
        with (
            mock.patch("sys.platform", "linux"),
            mock.patch.object(pacote, "_gtt_livre_apu_linux", return_value=int(16.0 * gib)),
        ):
            self.assertEqual(
                pacote.escolher_combinacao(molde, 1, 65536, int(0.375 * gib), int(24 * gib), kv_cache="bf16"),
                (1, 65536),
            )

    def test_pacote_dflash2_pesos_em_1_2_4_vagas_e_guarda_48gb(self) -> None:
        """`montar_configuracao` habilita `dflash2_pesos` em `1`, `2` e `4` vagas (exceto `<= 52 GB` RAM com `vagas >= 2` e VRAM apertada)."""
        molde_q4 = dict(pacote.carregar_molde("qwen4-35b-a3b"), visao=None)
        molde_q4["argv"] = [a for a in molde_q4["argv"] if "{visao}" not in a]
        self.assertTrue(bool(molde_q4.get("dflash2")))

        with tempfile.TemporaryDirectory() as tmp:
            pasta_tmp = Path(tmp)
            # Em host >= 64 GB (`ram > 52 GB`), `dflash2_pesos` entra em `"1"`, `"2"` e `"4"` vagas!
            dados_64 = {
                "contrato_carga": {"pesos": "/pesos/qwen4-35b-a3b"},
                "estado": {"pronto": {"livre_GPU": int(30 * pacote.GIB)}},
            }
            with mock.patch.object(pacote, "_ram_fisica_host_gb_pacote", return_value=64.0):
                for vagas_teste in (1, 2, 4):
                    cfg_p = pacote.montar_configuracao(
                        molde_q4, pasta_tmp / "compartilhado.json", dados_64, vagas_teste, 65536,
                        pasta_tmp / "pacote", pasta_tmp / "motor", gdn_mxfp4=3, modo="fast",
                    )
                    cfg_obj = json.loads(cfg_p.read_text(encoding="utf-8"))
                    perfil = cfg_obj["perfis_vagas"][str(vagas_teste)]
                    self.assertIn("dflash2_pesos", perfil)

            # Em host 48 GB (`ram <= 52 GB`) com VRAM apertada (`livre_GPU = 9.2 GiB`): entra em `1` vaga e omite em `2` vagas.
            dados_48_apertado = {
                "contrato_carga": {"pesos": "/pesos/qwen4-35b-a3b"},
                "estado": {"pronto": {"livre_GPU": int(9.2 * pacote.GIB)}},
            }
            with mock.patch.object(pacote, "_ram_fisica_host_gb_pacote", return_value=48.0):
                cfg_1 = pacote.montar_configuracao(
                    molde_q4, pasta_tmp / "compartilhado.json", dados_48_apertado, 1, 65536,
                    pasta_tmp / "pacote", pasta_tmp / "motor", gdn_mxfp4=3, modo="fast", kv_cache="fp8",
                )
                self.assertIn(
                    "dflash2_pesos",
                    json.loads(cfg_1.read_text(encoding="utf-8"))["perfis_vagas"]["1"],
                )
                cfg_2 = pacote.montar_configuracao(
                    molde_q4, pasta_tmp / "compartilhado.json", dados_48_apertado, 2, 65536,
                    pasta_tmp / "pacote", pasta_tmp / "motor", gdn_mxfp4=3, modo="fast", kv_cache="fp8",
                )
                self.assertNotIn(
                    "dflash2_pesos",
                    json.loads(cfg_2.read_text(encoding="utf-8"))["perfis_vagas"]["2"],
                )

    def test_sistema_prioriza_apu_rdna35_sobre_dgpu_em_luid_e_adl(self) -> None:
        """`classificar_adaptadores` e `TermometroADL` escolhem a APU RDNA 3.5 integrada mesmo quando uma dGPU discreta vem antes ou tem mais motores."""
        luid_dgpu = "0x00000000_0x00010001"
        luid_apu = "0x00000000_0x00020002"
        descritores = [
            {"objeto": "GPU Engine", "contador": "Utilization Percentage", "luid": luid_dgpu, "motor": i, "tipo_motor": t}
            for i, t in enumerate(("3D", "Copy", "Compute_0", "Compute_1", "Video Decode", "Video Codec", "Security"))
        ] + [
            {"objeto": "GPU Engine", "contador": "Utilization Percentage", "luid": luid_apu, "motor": i, "tipo_motor": t}
            for i, t in enumerate(("3D", "Copy", "Compute 0", "Compute 1", "High Priority Compute"))
        ]
        # Tanto com LUID explícito do registro quanto pela assinatura WDDM AMD (`Compute 0` vs `Compute_0`), a APU vence a dGPU!
        self.assertEqual(
            sistema.classificar_adaptadores(descritores, luids_apu_rdna35={luid_apu})["gpu"],
            luid_apu,
        )
        self.assertEqual(sistema.classificar_adaptadores(descritores)["gpu"], luid_apu)

        # `TermometroADL`: adaptador 0 é dGPU discreta Radeon RX 7600M XT (75 °C, 90 W) e adaptador 1 é APU Radeon 890M (`DEV_150E`, 54 °C, 22 W).
        class _DLLHibridaADL:
            def ADL2_Main_Control_Create(self, _aloc, _enum_conectados, ptr_ctx):
                ctypes.cast(ptr_ctx, ctypes.POINTER(ctypes.c_void_p))[0] = 0x5678
                return 0

            def ADL2_Adapter_NumberOfAdapters_Get(self, _ctx, ptr_num):
                ctypes.cast(ptr_num, ctypes.POINTER(ctypes.c_int))[0] = 2
                return 0

            def ADL2_Adapter_AdapterInfo_Get(self, _ctx, ptr_arr, tam_bytes):
                arr = ctypes.cast(ptr_arr, ctypes.POINTER(sistema.AdapterInfoADL * 2)).contents
                self.assertGreaterEqual = tam_bytes
                arr[0].iAdapterIndex = 0
                arr[0].strAdapterName = b"AMD Radeon RX 7600M XT"
                arr[0].strPNPString = b"PCI\\VEN_1002&DEV_7480&SUBSYS_1234"
                arr[1].iAdapterIndex = 1
                arr[1].strAdapterName = b"AMD Radeon(TM) Graphics"
                arr[1].strPNPString = b"PCI\\VEN_1002&DEV_150E&SUBSYS_5678"
                return 0

            def ADL2_New_QueryPMLogData_Get(self, _ctx, idx_adaptador, ptr_saida):
                saida = ctypes.cast(ptr_saida, ctypes.POINTER(sistema.SaidaPMLogADL)).contents
                saida.sensores[sistema.SENSOR_RELOGIO_GFX_ADL].suportado = 1
                saida.sensores[sistema.SENSOR_RELOGIO_GFX_ADL].valor = 2000
                saida.sensores[sistema.SENSOR_TEMPERATURA_ADL].suportado = 1
                saida.sensores[sistema.SENSOR_TEMPERATURA_ADL].valor = 54 if idx_adaptador == 1 else 75
                saida.sensores[sistema.SENSOR_POTENCIA_ADL].suportado = 1
                saida.sensores[sistema.SENSOR_POTENCIA_ADL].valor = 22 if idx_adaptador == 1 else 90
                return 0

            def ADL2_Main_Control_Destroy(self, _ctx):
                return 0

        dll_hib = _DLLHibridaADL()
        msvcrt_falso = mock.Mock()
        msvcrt_falso.malloc = mock.Mock(return_value=0)
        with (
            mock.patch.object(ctypes, "CDLL", side_effect=lambda n: dll_hib if n == "atiadlxx.dll" else msvcrt_falso),
            mock.patch.object(ctypes, "WINFUNCTYPE", create=True, return_value=lambda fn: fn),
        ):
            term = sistema.TermometroADL()
            self.assertEqual(term.amostrar(), {"gpu_temp_c": 54.0, "power_w": 22.0})

    def test_limite_mtp_lote_igual_a_8_no_protocolo_e_condutor(self) -> None:
        """`LIMITE_MTP_LOTE == 8` permite `1..8` tokens aceitos num único passo `T = 8` sem round-trip extra."""
        from napkin.server.motor import condutor_lote, protocolo_lote

        self.assertEqual(protocolo_lote.LIMITE_MTP_LOTE, 8)
        entradas = [(0, 42, 128, 8)]
        self.assertEqual(protocolo_lote.linha_mtp_lote(entradas), "mtp_lote 0 42 128 8")
        self.assertEqual(
            protocolo_lote.ler_aceitos_lote("aceitos_lote 0 8 10 11 12 13 14 15 16 17", entradas),
            [[10, 11, 12, 13, 14, 15, 16, 17]],
        )
        with self.assertRaises(ValueError):
            protocolo_lote.linha_mtp_lote([(0, 42, 128, 9)])

        comandos_vistos: list[str] = []

        def _canal_t8(linha: str) -> str:
            comandos_vistos.append(linha)
            partes = linha.split()
            if partes[0] == "entrar":
                return f"entrou {partes[1]}"
            if partes[0] in ("bloco", "passo"):
                return f"argmax {partes[1]} 100"
            if partes[0] == "mtp_lote":
                return "aceitos_lote 0 8 101 102 103 104 105 106 107 2"
            if partes[0] == "fim":
                return f"fim {partes[1]}"
            raise AssertionError(f"unexpected line: {linha}")

        cond = condutor_lote.CondutorLote(_canal_t8, 1, {2}, capacidade_linha=4096, lugares_radix=0)
        try:
            seq = cond.admitir("req-t8", [10, 20, 30], 16)
            itens = []
            while True:
                item = seq.caixa.get(timeout=5.0)
                itens.append(item)
                if item[0] in ("concluida", "erro", "recusa"):
                    break
            self.assertEqual(itens[-1][0], "concluida")
            metricas_fim = itens[-1][1]
            self.assertLessEqual(metricas_fim["mtp_acceptance"], 1.0)
            self.assertTrue(any(c == "mtp_lote 0 100 3 8" for c in comandos_vistos), comandos_vistos)
        finally:
            cond.parar(5.0)


class TestApplySystemPowerEco(unittest.TestCase):
    """Testes de `--apply-system-power` (Windows sem G-Helper, Linux `powerprofilesctl`/`sysfs`, CLI e leases)."""

    def test_cli_recusa_apply_system_power_sem_eco_mode_e_sem_alias(self) -> None:
        """`--apply-system-power` exige `--eco-mode` em `resident` e `serve`, e `--apply-systemwide` não existe."""
        parser = cli.montar_argumentos()
        with self.assertRaises(SystemExit):
            parser.parse_args(["resident", "--eco-mode", "--apply-systemwide"])

        args_res = parser.parse_args(["resident", "--model", "qwen4-35b-a3b", "--apply-system-power"])
        with self.assertRaises(SystemExit) as ctx_res:
            cli.resident(args_res)
        self.assertIn("--apply-system-power requires --eco-mode", str(ctx_res.exception))

        args_srv = parser.parse_args(["serve", "qwen4-35b-a3b", "--apply-system-power", "--dry-run"])
        with self.assertRaises(SystemExit) as ctx_srv:
            cli.serve(args_srv)
        self.assertIn("--apply-system-power requires --eco-mode", str(ctx_srv.exception))

    def test_windows_apply_system_power_sem_ghelper_aplica_e_restaura_modo_anterior(self) -> None:
        """No Windows 11 sem G-Helper, `--apply-system-power` grava guarda atômica, ativa `Best power efficiency` e restaura na saída."""
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp) / "dados" / "residente"
            pasta.mkdir(parents=True)
            appdata = Path(tmp) / "appdata_sem_ghelper"
            appdata.mkdir()

            estado_win = {
                "esquema": energia.GUID_ESQUEMA_ALTO_DESEMPENHO_WINDOWS,
                "overlay": energia.GUID_OVERLAY_MELHOR_DESEMPENHO_WIN11,
            }

            def _ler_econ_falso() -> tuple[bool, str]:
                if estado_win["esquema"] == energia.GUID_ESQUEMA_ECONOMIA_WINDOWS:
                    return True, "Power saver"
                if (
                    estado_win["esquema"] == energia.GUID_ESQUEMA_EQUILIBRADO_WINDOWS
                    and estado_win["overlay"] == energia.GUID_OVERLAY_MELHOR_EFICIENCIA_WIN11
                ):
                    return True, "Windows 11 Power Mode (AC): Best power efficiency"
                return False, f"scheme={estado_win['esquema']} overlay={estado_win['overlay']}"

            def _set_esq(g: str) -> bool:
                estado_win["esquema"] = g.lower()
                return True

            def _set_ov(g: str) -> bool:
                estado_win["overlay"] = g.lower()
                return True

            with (
                mock.patch.object(energia, "eh_windows", return_value=True),
                mock.patch.dict(os.environ, {"APPDATA": str(appdata)}),
                mock.patch.object(energia, "_ler_plano_economia_windows", side_effect=_ler_econ_falso),
                mock.patch.object(energia, "_powrprof_ler_esquema_windows", side_effect=lambda: estado_win["esquema"]),
                mock.patch.object(energia, "_powrprof_ler_overlay_windows", side_effect=lambda: estado_win["overlay"]),
                mock.patch.object(energia, "_powrprof_definir_esquema_windows", side_effect=_set_esq),
                mock.patch.object(energia, "_powrprof_definir_overlay_windows", side_effect=_set_ov),
            ):
                self.assertIsNone(energia.aplicar_limite_potencia_eco(pasta, aplicar_no_host=True))
                self.assertEqual(estado_win["esquema"], energia.GUID_ESQUEMA_EQUILIBRADO_WINDOWS)
                self.assertEqual(estado_win["overlay"], energia.GUID_OVERLAY_MELHOR_EFICIENCIA_WIN11)
                arq_guarda = energia.caminho_guarda_sistema_eco(pasta)
                self.assertTrue(arq_guarda.is_file())
                salvo = json.loads(arq_guarda.read_text(encoding="utf-8"))
                self.assertEqual(salvo["esquema_anterior_guid"], energia.GUID_ESQUEMA_ALTO_DESEMPENHO_WINDOWS)
                self.assertEqual(salvo["overlay_anterior_guid"], energia.GUID_OVERLAY_MELHOR_DESEMPENHO_WIN11)

                # Segunda chamada co-residente (1 -> 2) preserva os GUIDs originais do usuário na guarda!
                self.assertIsNone(energia.aplicar_limite_potencia_eco(pasta, aplicar_no_host=True))
                salvo2 = json.loads(arq_guarda.read_text(encoding="utf-8"))
                self.assertEqual(salvo2["esquema_anterior_guid"], energia.GUID_ESQUEMA_ALTO_DESEMPENHO_WINDOWS)

                # Ao descarregar, restaura exatamente o esquema e o overlay anteriores e remove a guarda.
                self.assertTrue(energia.restaurar_potencia_eco(pasta))
                self.assertFalse(arq_guarda.exists())
                self.assertEqual(estado_win["esquema"], energia.GUID_ESQUEMA_ALTO_DESEMPENHO_WINDOWS)
                self.assertEqual(estado_win["overlay"], energia.GUID_OVERLAY_MELHOR_DESEMPENHO_WIN11)

    def test_linux_apply_system_power_powerprofilesctl_e_sysfs_com_rollback_em_pre_subida(self) -> None:
        """No Linux, `--apply-system-power` alterna `powerprofilesctl` / `platform_profile` / `power1_cap` e faz rollback se a carga cancelar."""
        from napkin.coordenador_multimodelo import GerenciadorLeasesEnergia

        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp) / "dados"
            pasta.mkdir(parents=True)
            cap = Path(tmp) / "power1_cap"
            cap_min = Path(tmp) / "power1_cap_min"
            cap_max = Path(tmp) / "power1_cap_max"
            perfil_acpi = Path(tmp) / "platform_profile"
            escolhas_acpi = Path(tmp) / "platform_profile_choices"

            cap.write_text("85000000\n", encoding="ascii")
            cap_min.write_text("15000000\n", encoding="ascii")
            cap_max.write_text("93000000\n", encoding="ascii")
            perfil_acpi.write_text("performance\n", encoding="ascii")
            escolhas_acpi.write_text("low-power balanced performance\n", encoding="ascii")

            estado_ppd = {"perfil": "performance"}

            def _set_ppd(novo: str) -> bool:
                estado_ppd["perfil"] = novo
                perfil_acpi.write_text("low-power\n" if novo == "power-saver" else f"{novo}\n", encoding="ascii")
                return True

            with (
                mock.patch.object(energia, "eh_windows", return_value=False),
                mock.patch.object(energia, "_localizar_power1_cap_linux", return_value=cap),
                mock.patch.object(energia, "_ler_perfil_powerprofilesctl_linux", side_effect=lambda: estado_ppd["perfil"]),
                mock.patch.object(energia, "_definir_perfil_powerprofilesctl_linux", side_effect=_set_ppd),
            ):
                vivos_pid: set[tuple[int, int]] = set()
                ger = GerenciadorLeasesEnergia(
                    pasta,
                    leitor_identidade_pid=lambda p: {"PID": p, "criacao_FILETIME": 777}
                    if (p, 777) in vivos_pid
                    else (_ for _ in ()).throw(OSError("dead")),
                )

                # 1) Carga cancelada antes de adquirir_lease -> limpar_pre_subida_eco restaura imediatamente!
                watts_pre = ger.verificar_subida_eco(aplicar_no_host=True)
                self.assertEqual(watts_pre, 36)
                self.assertEqual(estado_ppd["perfil"], "power-saver")
                self.assertEqual(cap.read_text(encoding="ascii").strip(), "36000000")
                ger.limpar_pre_subida_eco()
                self.assertEqual(estado_ppd["perfil"], "performance")
                self.assertEqual(cap.read_text(encoding="ascii").strip(), "85000000")
                self.assertFalse(energia.caminho_guarda_sistema_eco(pasta).exists())

                # 2) Co-residência real 0 -> 1 -> 2 -> 1 -> 0: só restaura quando o último modelo sai!
                vivos_pid.update({(101, 777), (202, 777)})
                ger.verificar_subida_eco(aplicar_no_host=True)
                ger.adquirir_lease("qwen4-35b-a3b", {"PID": 101, "criacao_FILETIME": 777}, aplicar_no_host=True)
                ger.adquirir_lease("muse-glimmer-1.5", {"PID": 202, "criacao_FILETIME": 777}, aplicar_no_host=True)
                self.assertFalse(ger.liberar_lease("qwen4-35b-a3b", {"PID": 101, "criacao_FILETIME": 777}))
                self.assertEqual(estado_ppd["perfil"], "power-saver")
                self.assertTrue(ger.liberar_lease("muse-glimmer-1.5", {"PID": 202, "criacao_FILETIME": 777}))
                self.assertEqual(estado_ppd["perfil"], "performance")
                self.assertEqual(cap.read_text(encoding="ascii").strip(), "85000000")

    def test_regressao_achados_review_apply_system_power_a1_a16(self) -> None:
        """Cobre integralmente os cenários A1..A16: rollback Linux parcial, restauração parcial, guarda corrompida/cruzada, AC/DC, overlay=None, leases compartilhados e co-residência."""
        from napkin import coordenador_multimodelo, residente, seguranca_npu

        # A1) Linux falha parcial (`powerprofilesctl` aplica `power-saver`, mas `power1_cap` = 85 W dá EACCES):
        #     desfaz `powerprofilesctl` de volta para `performance` e remove a guarda temporária!
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp) / "dados"
            pasta.mkdir(parents=True)
            cap = Path(tmp) / "power1_cap"
            cap.write_text("85000000\n", encoding="ascii")
            estado_ppd = {"perfil": "performance"}

            def _set_ppd(novo: str) -> bool:
                estado_ppd["perfil"] = novo
                return True

            orig_write = Path.write_text

            def _write_bloqueia_cap(self_p: Path, texto: str, *a, **kw):
                if self_p == cap:
                    raise PermissionError("EACCES on power1_cap")
                return orig_write(self_p, texto, *a, **kw)

            with (
                mock.patch.object(energia, "eh_windows", return_value=False),
                mock.patch.object(energia, "_localizar_power1_cap_linux", return_value=cap),
                mock.patch.object(energia, "_ler_perfil_powerprofilesctl_linux", side_effect=lambda: estado_ppd["perfil"]),
                mock.patch.object(energia, "_definir_perfil_powerprofilesctl_linux", side_effect=_set_ppd),
                mock.patch.object(Path, "write_text", _write_bloqueia_cap),
            ):
                with self.assertRaises(SystemExit):
                    energia.aplicar_modo_economia_sistema(pasta, caminho_perfil_acpi=Path(tmp) / "inexistente")
                self.assertEqual(estado_ppd["perfil"], "performance")
                self.assertFalse(energia.caminho_guarda_sistema_eco(pasta).exists())

        # A2) Falha parcial na restauração (`powerprofilesctl` restaura, mas `power1_cap` permanece 36 W com EACCES):
        #     devolve `False`, NÃO apaga `energia-eco-sistema.json` e retém apenas `microwatts_anterior` pendente!
        with tempfile.TemporaryDirectory() as tmp2:
            pasta2 = Path(tmp2) / "dados"
            pasta2.mkdir(parents=True)
            cap2 = Path(tmp2) / "power1_cap"
            cap2.write_text("36000000\n", encoding="ascii")
            guarda2 = energia.caminho_guarda_sistema_eco(pasta2)
            guarda2.write_text(
                json.dumps({
                    "plataforma": "linux",
                    "perfil_ppd_anterior": "performance",
                    "microwatts_anterior": 85000000,
                    "caminho_power1_cap": str(cap2),
                }),
                encoding="utf-8",
            )
            estado_ppd2 = {"perfil": "power-saver"}
            orig_w2 = Path.write_text

            def _write_falha_cap2(self_p: Path, texto: str, *a, **kw):
                if self_p == cap2:
                    raise PermissionError("EACCES")
                return orig_w2(self_p, texto, *a, **kw)

            with (
                mock.patch.object(energia, "eh_windows", return_value=False),
                mock.patch.object(energia, "_definir_perfil_powerprofilesctl_linux", side_effect=lambda p: estado_ppd2.update(perfil=p) or True),
                mock.patch.object(Path, "write_text", _write_falha_cap2),
            ):
                self.assertFalse(energia.restaurar_potencia_eco(pasta2))
                self.assertEqual(estado_ppd2["perfil"], "performance")
                self.assertTrue(guarda2.is_file())
                retido = json.loads(guarda2.read_text(encoding="utf-8"))
                self.assertNotIn("perfil_ppd_anterior", retido)
                self.assertEqual(retido["microwatts_anterior"], 85000000)

        # A3, A6, A7, A8) Windows:
        # - `_powrprof_ler_overlay_windows() -> None` não inventa `00000000-...` e usa fallback de esquema `Power saver`;
        # - falha de `_powrprof_definir_overlay_windows` ou troca AC -> DC preserva a guarda e devolve `False`;
        # - `guarda_existente` com `Balanced` enquanto o esquema ativo real é `High performance` força ativar `Balanced`.
        with tempfile.TemporaryDirectory() as tmp3:
            pasta3 = Path(tmp3) / "dados"
            pasta3.mkdir(parents=True)
            appdata3 = Path(tmp3) / "appdata"
            appdata3.mkdir()
            est_w = {
                "esquema": energia.GUID_ESQUEMA_EQUILIBRADO_WINDOWS,
                "overlay": energia.GUID_OVERLAY_MELHOR_DESEMPENHO_WIN11,
                "bateria": False,
                "falhar_set_overlay": False,
            }

            def _ler_econ_w() -> tuple[bool, str]:
                if est_w["esquema"] == energia.GUID_ESQUEMA_ECONOMIA_WINDOWS:
                    return True, "Power saver"
                if est_w["esquema"] == energia.GUID_ESQUEMA_EQUILIBRADO_WINDOWS and est_w["overlay"] == energia.GUID_OVERLAY_MELHOR_EFICIENCIA_WIN11:
                    return True, "Best power efficiency"
                return False, "Best performance"

            def _set_ov_w(g: str) -> bool:
                if est_w["falhar_set_overlay"]:
                    return False
                est_w["overlay"] = g.lower()
                return True

            with (
                mock.patch.object(energia, "eh_windows", return_value=True),
                mock.patch.dict(os.environ, {"APPDATA": str(appdata3)}),
                mock.patch.object(energia, "_windows_em_bateria", side_effect=lambda: est_w["bateria"]),
                mock.patch.object(energia, "_ler_plano_economia_windows", side_effect=_ler_econ_w),
                mock.patch.object(energia, "_powrprof_ler_esquema_windows", side_effect=lambda: est_w["esquema"]),
                mock.patch.object(energia, "_powrprof_ler_overlay_windows", return_value=None),
                mock.patch.object(energia, "_powrprof_definir_esquema_windows", side_effect=lambda g: est_w.update(esquema=g.lower()) or True),
                mock.patch.object(energia, "_powrprof_definir_overlay_windows", side_effect=_set_ov_w),
            ):
                # Com overlay=None, não mexe no overlay (`Best performance` intacto) e cai para esquema `Power saver`!
                energia.aplicar_modo_economia_sistema(pasta3)
                self.assertEqual(est_w["esquema"], energia.GUID_ESQUEMA_ECONOMIA_WINDOWS)
                self.assertEqual(est_w["overlay"], energia.GUID_OVERLAY_MELHOR_DESEMPENHO_WIN11)
                g_lido = json.loads(energia.caminho_guarda_sistema_eco(pasta3).read_text(encoding="utf-8"))
                self.assertIsNone(g_lido["overlay_anterior_guid"])
                self.assertTrue(energia.restaurar_potencia_eco(pasta3))
                self.assertEqual(est_w["esquema"], energia.GUID_ESQUEMA_EQUILIBRADO_WINDOWS)

            # Agora com overlay válido na tomada (AC), depois descarrega na bateria (DC): preserva guarda AC!
            with (
                mock.patch.object(energia, "eh_windows", return_value=True),
                mock.patch.dict(os.environ, {"APPDATA": str(appdata3)}),
                mock.patch.object(energia, "_windows_em_bateria", side_effect=lambda: est_w["bateria"]),
                mock.patch.object(energia, "_ler_plano_economia_windows", side_effect=_ler_econ_w),
                mock.patch.object(energia, "_powrprof_ler_esquema_windows", side_effect=lambda: est_w["esquema"]),
                mock.patch.object(energia, "_powrprof_ler_overlay_windows", side_effect=lambda: est_w["overlay"]),
                mock.patch.object(energia, "_powrprof_definir_esquema_windows", side_effect=lambda g: est_w.update(esquema=g.lower()) or True),
                mock.patch.object(energia, "_powrprof_definir_overlay_windows", side_effect=_set_ov_w),
            ):
                energia.aplicar_modo_economia_sistema(pasta3)
                self.assertEqual(est_w["overlay"], energia.GUID_OVERLAY_MELHOR_EFICIENCIA_WIN11)
                est_w["bateria"] = True
                self.assertFalse(energia.restaurar_potencia_eco(pasta3))
                self.assertTrue(energia.caminho_guarda_sistema_eco(pasta3).is_file())
                # Ao voltar à tomada (AC), se `PowerSetActiveOverlayScheme` falhar (A3), também retém a guarda!
                est_w["bateria"] = False
                est_w["falhar_set_overlay"] = True
                self.assertFalse(energia.restaurar_potencia_eco(pasta3))
                self.assertTrue(energia.caminho_guarda_sistema_eco(pasta3).is_file())
                # Com `PowerSetActiveOverlayScheme` funcionando na tomada (AC), restaura e apaga a guarda!
                est_w["falhar_set_overlay"] = False
                self.assertTrue(energia.restaurar_potencia_eco(pasta3))
                self.assertFalse(energia.caminho_guarda_sistema_eco(pasta3).exists())
                self.assertEqual(est_w["overlay"], energia.GUID_OVERLAY_MELHOR_DESEMPENHO_WIN11)

        # A4, A5, A10) Guarda de outra plataforma ou com bytes UTF-8 inválidos:
        #     `aplicar_modo_economia_sistema` recusa sobrescrever (`SystemExit`), e `restaurar_potencia_eco` preserva a
        #     guarda sem exceção mesmo com `stderr` fechado!
        with tempfile.TemporaryDirectory() as tmp4:
            pasta4 = Path(tmp4) / "dados"
            pasta4.mkdir(parents=True)
            g4 = energia.caminho_guarda_sistema_eco(pasta4)
            g4.write_text(json.dumps({"plataforma": "windows", "esquema_anterior_guid": "abc"}), encoding="utf-8")
            with mock.patch.object(energia, "eh_windows", return_value=False):
                self.assertFalse(energia.restaurar_potencia_eco(pasta4))
                self.assertTrue(g4.is_file())
                with self.assertRaises(SystemExit):
                    energia.aplicar_modo_economia_sistema(pasta4)

            g4.write_bytes(b"\xff\xfecorrompido")
            stderr_fechado = io.StringIO()
            stderr_fechado.close()
            with (
                mock.patch.object(energia, "eh_windows", return_value=False),
                mock.patch("sys.stderr", stderr_fechado),
            ):
                self.assertFalse(energia.restaurar_potencia_eco(pasta4))
                self.assertTrue(g4.is_file())
                with self.assertRaises(SystemExit):
                    energia.aplicar_modo_economia_sistema(pasta4)

        # A9) `adquirir_lease_potencia_eco` e `liberar_lease_potencia_eco` compartilham o mesmo `GerenciadorLeasesEnergia`!
        with tempfile.TemporaryDirectory() as tmp9:
            pasta9 = Path(tmp9) / "dados"
            pasta9.mkdir(parents=True)
            ident_atual = residente.obter_identidade_pid(os.getpid())
            est_ppd9 = {"perfil": "performance"}
            with (
                mock.patch.object(energia, "eh_windows", return_value=False),
                mock.patch.object(energia, "_localizar_power1_cap_linux", return_value=None),
                mock.patch.object(energia, "_ler_perfil_powerprofilesctl_linux", side_effect=lambda: est_ppd9["perfil"]),
                mock.patch.object(energia, "_definir_perfil_powerprofilesctl_linux", side_effect=lambda p: est_ppd9.update(perfil=p) or True),
            ):
                energia.adquirir_lease_potencia_eco(pasta9, "qwen4-35b-a3b", ident_atual, aplicar_no_host=True)
                self.assertEqual(est_ppd9["perfil"], "power-saver")
                self.assertTrue(energia.liberar_lease_potencia_eco(pasta9, "qwen4-35b-a3b", ident_atual))
                self.assertEqual(est_ppd9["perfil"], "performance")

        # A11, A12, A13, A14) CoordenadorMultimodelo & residente:
        # - A11: falha em `_validar_instalacao_antes_de_carga` faz rollback da pré-subida eco;
        # - A12: `napkin resident --stop --model outro` NÃO restaura energia enquanto `serve` segura lease em `leases-eco.json`;
        # - A13: `limpar_pre_subida_eco` NÃO desfaz guarda pré-existente de outro residente eco vivo;
        # - A14: reaproveitar residente `modo_eco=True, aplicar_potencia_sistema=True` propaga `aplicar_no_host=True`.
        with tempfile.TemporaryDirectory() as tmp11:
            pasta_res11 = Path(tmp11) / "dados" / "residente"
            pasta_res11.mkdir(parents=True)
            eventos11: list[tuple[str, bool]] = []

            def _aplic11(p: Path, _w: int, *, aplicar_no_host: bool = False):
                eventos11.append(("aplicar", aplicar_no_host))
                if aplicar_no_host:
                    energia._gravar_guarda_atomica(
                        energia.caminho_guarda_sistema_eco(p),
                        {"plataforma": "linux", "perfil_ppd_anterior": "performance"},
                    )
                return 36

            def _rest11(p: Path) -> bool:
                eventos11.append(("restaurar", True))
                energia.caminho_guarda_sistema_eco(p).unlink(missing_ok=True)
                return True

            ger11 = coordenador_multimodelo.GerenciadorLeasesEnergia(
                pasta_res11, aplicador=_aplic11, restaurador=_rest11
            )
            coord11 = coordenador_multimodelo.CoordenadorMultimodelo(
                pasta_dados_residente=pasta_res11,
                pasta_dados_motor=Path(tmp11) / "dados" / "motor",
                gerenciador_energia=ger11,
            )
            with (
                mock.patch.object(seguranca_npu, "resolver_modo_sem_npu_subida", return_value=(False, None)),
                mock.patch.object(coord11, "_validar_instalacao_antes_de_carga", side_effect=RuntimeError("missing weights")),
            ):
                with self.assertRaises(RuntimeError):
                    coord11.iniciar(["Qwen4-35B-A3B"], modo_eco=True, aplicar_potencia_sistema=True)
            self.assertEqual(eventos11, [("aplicar", True), ("restaurar", True)])
            self.assertFalse(energia.caminho_guarda_sistema_eco(pasta_res11).exists())

            # A12: Com lease ativo de `ger11`, `residente._restaurar_eco_se_nenhum_vivo` vê `leases-eco.json` vivo e NÃO restaura!
            eventos11.clear()
            ident_self = residente.obter_identidade_pid(os.getpid())
            ger11.adquirir_lease("qwen4-35b-a3b", ident_self, aplicar_no_host=True)
            with mock.patch.object(energia, "restaurar_potencia_eco") as mock_rest_ext:
                residente._restaurar_eco_se_nenhum_vivo(pasta_res11, restaurar_energia_eco=True)
                mock_rest_ext.assert_not_called()
            ger11.liberar_lease("qwen4-35b-a3b", ident_self)
            self.assertIn(("restaurar", True), eventos11)

            # A13: Com outro residente eco VIVO registrado em disco (`modo_eco=True`), `limpar_pre_subida_eco` NÃO restaura a guarda dele!
            eventos11.clear()
            reg_eco_alheio = pasta_res11 / "muse-glimmer-1.5.json"
            reg_eco_alheio.write_text(
                json.dumps({
                    "modelo": "muse-glimmer-1.5",
                    "modo_eco": True,
                    "aplicar_potencia_sistema": True,
                    "identidade_servidor_controle": ident_self,
                }),
                encoding="utf-8",
            )
            energia._gravar_guarda_atomica(
                energia.caminho_guarda_sistema_eco(pasta_res11),
                {"plataforma": "linux", "perfil_ppd_anterior": "performance"},
            )
            ger13 = coordenador_multimodelo.GerenciadorLeasesEnergia(
                pasta_res11, aplicador=_aplic11, restaurador=_rest11
            )
            ger13.verificar_subida_eco(aplicar_no_host=True)
            ger13.limpar_pre_subida_eco()
            self.assertNotIn(("restaurar", True), eventos11)
            self.assertTrue(energia.caminho_guarda_sistema_eco(pasta_res11).is_file())

            # A18 & A19: Já com guarda ÓRFÃ (0 residentes eco vivos), falha de pré-subida FAZ rollback e restaura o host!
            reg_eco_alheio.unlink()
            eventos11.clear()
            ger13.verificar_subida_eco(aplicar_no_host=True)
            ger13.limpar_pre_subida_eco()
            self.assertIn(("restaurar", True), eventos11)
            self.assertFalse(energia.caminho_guarda_sistema_eco(pasta_res11).exists())

            # A17: Guarda Linux parcial (só `microwatts_anterior` retido após restauração incompleta) é completada com
            #      `perfil_ppd_anterior` na subida seguinte para que o próximo `--stop` restaure AMBOS!
            cap17 = Path(tmp11) / "power1_cap_17"
            cap17.write_text("36000000\n", encoding="ascii")
            est_ppd17 = {"perfil": "performance"}
            energia._gravar_guarda_atomica(
                energia.caminho_guarda_sistema_eco(pasta_res11),
                {"plataforma": "linux", "microwatts_anterior": 85000000, "caminho_power1_cap": str(cap17)},
            )
            with (
                mock.patch.object(energia, "eh_windows", return_value=False),
                mock.patch.object(energia, "_localizar_power1_cap_linux", return_value=cap17),
                mock.patch.object(energia, "_ler_perfil_powerprofilesctl_linux", side_effect=lambda: est_ppd17["perfil"]),
                mock.patch.object(energia, "_definir_perfil_powerprofilesctl_linux", side_effect=lambda p: est_ppd17.update(perfil=p) or True),
            ):
                energia.aplicar_modo_economia_sistema(pasta_res11, caminho_perfil_acpi=Path(tmp11) / "sem_acpi")
                self.assertEqual(est_ppd17["perfil"], "power-saver")
                salvo17 = json.loads(energia.caminho_guarda_sistema_eco(pasta_res11).read_text(encoding="utf-8"))
                self.assertEqual(salvo17["perfil_ppd_anterior"], "performance")
                self.assertEqual(salvo17["microwatts_anterior"], 85000000)
                self.assertTrue(energia.restaurar_potencia_eco(pasta_res11))
                self.assertEqual(est_ppd17["perfil"], "performance")
                self.assertEqual(cap17.read_text(encoding="ascii").strip(), "85000000")
                self.assertFalse(energia.caminho_guarda_sistema_eco(pasta_res11).exists())

            # A20: Enquanto `napkin resident --eco-mode --apply-system-power` está carregando pesos (antes de gravar
            #      `<modelo>.json`), seu lease transitório em `leases-eco.json` impede que o rollback de uma 2ª subida
            #      concorrente que falha restaure o host!
            id_carga_res1 = energia.gerar_id_instancia_lease_eco()
            energia.registrar_detentor_lease_eco(pasta_res11, id_carga_res1)
            energia._gravar_guarda_atomica(
                energia.caminho_guarda_sistema_eco(pasta_res11),
                {"plataforma": "linux", "perfil_ppd_anterior": "performance"},
            )
            eventos11.clear()
            ger20 = coordenador_multimodelo.GerenciadorLeasesEnergia(
                pasta_res11, aplicador=_aplic11, restaurador=_rest11
            )
            ger20.verificar_subida_eco(aplicar_no_host=True)
            ger20.limpar_pre_subida_eco()
            self.assertNotIn(("restaurar", True), eventos11)
            self.assertTrue(energia.caminho_guarda_sistema_eco(pasta_res11).is_file())
            energia.remover_detentor_lease_eco(pasta_res11, id_carga_res1)
            energia.caminho_guarda_sistema_eco(pasta_res11).unlink(missing_ok=True)

            # Item 2: `_ler_rlimit_memlock_bytes` eleva automaticamente `RLIMIT_MEMLOCK` no Linux quando `geteuid() == 0` ou `hard > soft`.
            import resource

            chamadas_setrlimit: list[tuple[int, int]] = []
            estado_rlim = {"atual": (16 * 1024 * 1024, resource.RLIM_INFINITY)}

            def _getrlim_falso(_res):
                return estado_rlim["atual"]

            def _setrlim_falso(_res, par):
                chamadas_setrlimit.append(par)
                estado_rlim["atual"] = par

            with (
                mock.patch.object(cli, "eh_windows", return_value=False),
                mock.patch.object(cli, "gpu_do_windows", return_value=False),
                mock.patch.object(os, "geteuid", return_value=1000),
                mock.patch.object(resource, "getrlimit", side_effect=_getrlim_falso),
                mock.patch.object(resource, "setrlimit", side_effect=_setrlim_falso),
            ):
                self.assertIsNone(cli._ler_rlimit_memlock_bytes())
                self.assertEqual(chamadas_setrlimit, [(resource.RLIM_INFINITY, resource.RLIM_INFINITY)])

            # Item 14: `pacote.instalar_pacote` emite quebra de linha (`\n`) após `\r` de progresso antes de abortar com `SystemExit`.
            with tempfile.TemporaryDirectory() as tmp_p14:
                p14 = Path(tmp_p14)
                src14 = p14 / "src"
                dst14 = p14 / "dst"
                src14.mkdir()
                (src14 / "a.bin").write_bytes(b"ok")
                (src14 / "b.bin").write_bytes(b"adulterado")
                molde14 = {
                    "versao": 1,
                    "modelo": "qwen4-35b-a3b",
                    "programas": {"65536": {}},
                    "artefatos": [
                        {"caminho": "a.bin", "bytes": 2, "sha256": pacote.sha256_arquivo(src14 / "a.bin")},
                        {"caminho": "b.bin", "bytes": 10, "sha256": "0" * 64},
                    ],
                    "npu_e3": [],
                    "visao": None,
                }
                saida14 = io.StringIO()
                with (
                    mock.patch.object(pacote, "carregar_molde", return_value=molde14),
                    mock.patch("sys.stdout", saida14),
                ):
                    with self.assertRaises(SystemExit):
                        pacote.instalar_pacote("qwen4-35b-a3b", src14, dst14, p14 / "pesos", com_visao=False)
                self.assertTrue(saida14.getvalue().endswith("\n"))

            # A8: root sem `CAP_SYS_RESOURCE` (`RLIM_INFINITY` recusado com `PermissionError`) faz fallback para `(hard, hard)`.
            tentativas_root: list[tuple[int, int]] = []
            hard_finito = 120 * 2**30
            estado_root = {"atual": (8 * 2**20, hard_finito)}

            def _getrlim_root(_which):
                return estado_root["atual"]

            def _setrlim_root(_which, par):
                tentativas_root.append(par)
                if par[0] == resource.RLIM_INFINITY:
                    raise PermissionError("CAP_SYS_RESOURCE required")
                estado_root["atual"] = par

            with (
                mock.patch.object(cli, "eh_windows", return_value=False),
                mock.patch.object(cli, "gpu_do_windows", return_value=False),
                mock.patch.object(os, "geteuid", return_value=0),
                mock.patch.object(resource, "getrlimit", side_effect=_getrlim_root),
                mock.patch.object(resource, "setrlimit", side_effect=_setrlim_root),
            ):
                self.assertEqual(cli._ler_rlimit_memlock_bytes(), hard_finito)
                self.assertEqual(
                    tentativas_root,
                    [(resource.RLIM_INFINITY, resource.RLIM_INFINITY), (hard_finito, hard_finito)],
                )

            # A9: `grafico_readme.py` roteia Linux para `speed` e Windows para `speed_win`, nunca sobrescrevendo o outro SO.
            import importlib.util as _ilu

            espec_gr = _ilu.spec_from_file_location(
                "grafico_readme_teste", Path(cli.RAIZ) / "benchmarks" / "grafico_readme.py"
            )
            assert espec_gr is not None and espec_gr.loader is not None
            mod_gr = _ilu.module_from_spec(espec_gr)
            espec_gr.loader.exec_module(mod_gr)
            self.assertEqual(
                mod_gr.classificar_plataforma_json({"os": "Ubuntu 24.04.5 LTS"}, Path("lnx.json")), "speed"
            )
            self.assertEqual(
                mod_gr.classificar_plataforma_json({"os": "Windows 11"}, Path("win.json")), "speed_win"
            )
            with self.assertRaises(SystemExit):
                mod_gr.classificar_plataforma_json({"os": ""}, Path("sem_so.json"))

            # A10: `validar_contrato_llm_http_server` falha antes de carregar pesos se `MultiEngineRouter` for antigo (1.4.0).
            from napkin import coordenador_multimodelo as cm_mod

            cm_mod.validar_contrato_llm_http_server()

            class _RoteadorLegado140:
                def __init__(self, engines, registry):
                    pass

            with mock.patch.object(cm_mod, "MultiEngineRouter", _RoteadorLegado140):
                with self.assertRaises(RuntimeError) as ctx_ver:
                    cm_mod.validar_contrato_llm_http_server()
                self.assertIn("llm-http-server >= 1.5.0", str(ctx_ver.exception))

            # A13: `rocm._bases_compartilhadas_busca` inclui `~SUDO_USER/.local/share/napkin` sob `sudo` no Linux.
            from napkin import rocm as mod_rocm
            import pwd

            pw_falso = mock.Mock(pw_dir="/home/usuarioteste")
            with (
                mock.patch.object(mod_rocm, "eh_windows", return_value=False),
                mock.patch.dict(os.environ, {"SUDO_USER": "usuarioteste"}, clear=False),
                mock.patch.object(os, "geteuid", return_value=0),
                mock.patch.object(pwd, "getpwnam", return_value=pw_falso),
            ):
                os.environ.pop("XDG_DATA_HOME", None)
                bases_rocm = mod_rocm._bases_compartilhadas_busca()
                self.assertIn(Path("/home/usuarioteste/.local/share/napkin"), bases_rocm)

            # A13 + A19: `.fclk-npu-linux.lock` somente-leitura (`0444`, simulando arquivo criado antes por `root`) não
            # levanta `PermissionError` em `open(..., 'a+b')`, e `preservar_dono_arvore_sudo_linux` devolve `uid 0` a `SUDO_USER`.
            with tempfile.TemporaryDirectory() as tmp_lock:
                p_lock_dir = Path(tmp_lock) / "dados"
                p_lock_dir.mkdir(parents=True)
                arq_trava = seguranca_npu.caminho_trava_fclk_linux(p_lock_dir)
                arq_trava.write_bytes(b"")
                arq_trava.chmod(0o444)
                orig_open = open

                def _open_sem_escrita_no_lock(caminho_ab, modo="r", *a, **kw):
                    if Path(caminho_ab) == arq_trava and any(ch in modo for ch in ("w", "a", "+")):
                        raise PermissionError("read-only root lock file")
                    return orig_open(caminho_ab, modo, *a, **kw)

                with (
                    mock.patch.object(seguranca_npu, "eh_windows", return_value=False),
                    mock.patch("builtins.open", side_effect=_open_sem_escrita_no_lock),
                ):
                    id_ro = seguranca_npu.gerar_id_instancia_lease_fclk()
                    seguranca_npu.registrar_detentor_lease_fclk_linux(p_lock_dir, id_ro)
                    seguranca_npu.remover_detentor_lease_fclk_linux(p_lock_dir, id_ro)
                    self.assertFalse(seguranca_npu.restaurar_fclk_npu_se_nenhum_vivo(p_lock_dir))

                (p_lock_dir / "residente").mkdir()
                (p_lock_dir / "residente" / "reg.json").write_text("{}", encoding="utf-8")
                chowns: list[tuple[Path, int, int]] = []
                pw_sudo = mock.Mock(pw_uid=1000, pw_gid=1000)
                st_real = os.lstat(p_lock_dir)
                st_root = mock.Mock(st_uid=0, st_gid=0, st_mode=st_real.st_mode)
                with (
                    mock.patch.object(seguranca_npu, "eh_windows", return_value=False),
                    mock.patch.dict(os.environ, {"SUDO_USER": "usuarioteste"}, clear=False),
                    mock.patch.object(os, "geteuid", return_value=0),
                    mock.patch.object(pwd, "getpwnam", return_value=pw_sudo),
                    mock.patch.object(os, "lstat", return_value=st_root),
                    mock.patch.object(os, "chown", side_effect=lambda p, u, g: chowns.append((Path(p), u, g))),
                ):
                    seguranca_npu.preservar_dono_arvore_sudo_linux(p_lock_dir)
                caminhos_chown = {c[0] for c in chowns}
                self.assertIn(p_lock_dir, caminhos_chown)
                self.assertIn(p_lock_dir / "residente", caminhos_chown)
                self.assertIn(p_lock_dir / "residente" / "reg.json", caminhos_chown)


class TestSuiteBenchmarkUnificadaEPotenciaMaxima(unittest.TestCase):
    """Valida a detecção/restauração de carga máxima do host (`energia.py`) e o mapa unificado de `run_benchmarks.py`."""

    def test_potencia_maxima_benchmark_linux_firmware_ppt_e_power1_cap(self) -> None:
        """Verifica no Linux a detecção de `max_value` do firmware (`93 W`) + `power1_cap_max` e restauração atômica."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            pasta_dados = base / "dados"
            pasta_dados.mkdir()

            # Topologia KFD + DRM da APU gfx1151 (`110501`) com `power1_cap_max = 120 W`, atual `85 W`
            kfd = base / "kfd_nodes"
            (kfd / "1").mkdir(parents=True)
            (kfd / "1" / "properties").write_text(
                "gfx_target_version 110501\ndomain 0\nlocation_id 50432\n", encoding="ascii"
            )
            drm = base / "drm"
            hw = drm / "card0" / "device" / "hwmon" / "hwmon0"
            hw.mkdir(parents=True)
            (drm / "card0" / "device" / "vendor").write_text("0x1002\n", encoding="ascii")
            (drm / "card0" / "device" / "uevent").write_text("PCI_SLOT_NAME=0000:c5:00.0\n", encoding="ascii")
            (hw / "power1_cap").write_text("85000000\n", encoding="ascii")
            (hw / "power1_cap_min").write_text("15000000\n", encoding="ascii")
            (hw / "power1_cap_max").write_text("120000000\n", encoding="ascii")

            # Firmware attributes do chassi (`asus-armoury`) limitando o chassi a `max_value = 93 W` (atual `85 W`)
            fw = base / "firmware-attributes" / "asus-armoury" / "attributes"
            for attr in ("ppt_pl1_spl", "ppt_pl2_sppt", "ppt_fppt"):
                p_a = fw / attr
                p_a.mkdir(parents=True)
                (p_a / "current_value").write_text("85\n", encoding="ascii")
                (p_a / "max_value").write_text("93\n", encoding="ascii")

            acpi = base / "platform_profile"
            acpi.write_text("balanced\n", encoding="ascii")
            (base / "platform_profile_choices").write_text("quiet balanced performance\n", encoding="ascii")

            # Recusa se houver guarda `--eco-mode` ativa
            guarda_eco = energia.caminho_guarda_sistema_eco(pasta_dados)
            guarda_eco.write_text('{"plataforma": "linux"}\n', encoding="utf-8")
            with mock.patch.object(energia, "eh_windows", return_value=False):
                with self.assertRaises(SystemExit):
                    energia.aplicar_modo_desempenho_maximo_sistema(
                        pasta_dados, raiz_drm=drm, raiz_kfd=kfd, raiz_firmware=base / "firmware-attributes", caminho_perfil_acpi=acpi
                    )
            guarda_eco.unlink()

            estado_ppd = {"atual": "balanced"}

            def _definir_ppd(novo: str) -> bool:
                estado_ppd["atual"] = novo
                return True

            with (
                mock.patch.object(energia, "eh_windows", return_value=False),
                mock.patch.object(energia, "_ler_perfil_powerprofilesctl_linux", side_effect=lambda: estado_ppd["atual"]),
                mock.patch.object(energia, "_definir_perfil_powerprofilesctl_linux", side_effect=_definir_ppd),
            ):
                res = energia.aplicar_modo_desempenho_maximo_sistema(
                    pasta_dados,
                    raiz_drm=drm,
                    raiz_kfd=kfd,
                    raiz_firmware=base / "firmware-attributes",
                    caminho_perfil_acpi=acpi,
                )
                self.assertEqual(res["watts"], 93)
                self.assertTrue(res["alterou_sistema"])
                self.assertEqual(estado_ppd["atual"], "performance")
                self.assertEqual(acpi.read_text(encoding="ascii").strip(), "performance")
                # `power1_cap` respeitou o teto do chassi (`93 W`) em vez de estourar para `120 W`!
                self.assertEqual(int((hw / "power1_cap").read_text(encoding="ascii").strip()), 93_000_000)
                for attr in ("ppt_pl1_spl", "ppt_pl2_sppt", "ppt_fppt"):
                    self.assertEqual(int((fw / attr / "current_value").read_text(encoding="ascii").strip()), 93)

                guarda_bench = energia.caminho_guarda_sistema_benchmark(pasta_dados)
                self.assertTrue(guarda_bench.is_file())

                # Restauração completa devolve `balanced` e `85 W` em todos os canais e apaga a guarda
                self.assertTrue(energia.restaurar_potencia_benchmark(pasta_dados))
                self.assertFalse(guarda_bench.exists())
                self.assertEqual(estado_ppd["atual"], "balanced")
                self.assertEqual(acpi.read_text(encoding="ascii").strip(), "balanced")
                self.assertEqual(int((hw / "power1_cap").read_text(encoding="ascii").strip()), 85_000_000)
                for attr in ("ppt_pl1_spl", "ppt_pl2_sppt", "ppt_fppt"):
                    self.assertEqual(int((fw / attr / "current_value").read_text(encoding="ascii").strip()), 85)

    def test_potencia_maxima_benchmark_windows_overlay_e_aviso_ghelper(self) -> None:
        """Verifica no Windows 11 a troca para `Best performance`, aviso somente-leitura do G-Helper e restauração."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            pasta_dados = base / "dados"
            pasta_dados.mkdir()
            pasta_gh = base / "AppData" / "GHelper"
            pasta_gh.mkdir(parents=True)
            arq_gh = pasta_gh / "config.json"
            conteudo_gh_orig = json.dumps(
                {
                    "performance_mode": 1,
                    "auto_apply_power_1": 1,
                    "limit_total_1": 85,
                    "limit_slow_1": 85,
                    "limit_fast_1": 85,
                    "limit_total_0": 93,
                    "limit_slow_0": 93,
                    "limit_fast_0": 93,
                }
            )
            arq_gh.write_text(conteudo_gh_orig, encoding="utf-8")

            estado_win = {
                "esquema": energia.GUID_ESQUEMA_EQUILIBRADO_WINDOWS,
                "overlay": energia.GUID_OVERLAY_EQUILIBRADO_WIN11,
                "dc": False,
            }

            def _ler_max_win() -> tuple[bool, str]:
                if estado_win["overlay"] == energia.GUID_OVERLAY_MELHOR_DESEMPENHO_WIN11:
                    return True, "Windows 11 Power Mode (AC): Best performance"
                return False, "Balanced"

            buf_err = io.StringIO()
            with (
                mock.patch.object(energia, "eh_windows", return_value=True),
                mock.patch.dict(os.environ, {"APPDATA": str(base / "AppData")}, clear=False),
                mock.patch.object(energia, "_windows_em_bateria", side_effect=lambda: estado_win["dc"]),
                mock.patch.object(energia, "_ler_plano_desempenho_maximo_windows", side_effect=_ler_max_win),
                mock.patch.object(energia, "_powrprof_ler_esquema_windows", side_effect=lambda: estado_win["esquema"]),
                mock.patch.object(
                    energia,
                    "_powrprof_definir_esquema_windows",
                    side_effect=lambda g: estado_win.__setitem__("esquema", g) is None,
                ),
                mock.patch.object(energia, "_powrprof_ler_overlay_windows", side_effect=lambda: estado_win["overlay"]),
                mock.patch.object(
                    energia,
                    "_powrprof_definir_overlay_windows",
                    side_effect=lambda g: estado_win.__setitem__("overlay", g) is None,
                ),
                redirect_stderr(buf_err),
            ):
                res = energia.aplicar_modo_desempenho_maximo_sistema(pasta_dados)
                self.assertEqual(res["watts"], 85)
                self.assertTrue(res["alterou_sistema"])
                self.assertEqual(estado_win["overlay"], energia.GUID_OVERLAY_MELHOR_DESEMPENHO_WIN11)
                self.assertIn("85 W < 93 W", buf_err.getvalue())
                # Confirma que o arquivo do G-Helper jamais foi alterado
                self.assertEqual(arq_gh.read_text(encoding="utf-8"), conteudo_gh_orig)

                # Mudança AC -> DC retém a guarda sem aplicar o overlay AC na bateria
                estado_win["dc"] = True
                self.assertFalse(energia.restaurar_potencia_benchmark(pasta_dados))
                self.assertTrue(energia.caminho_guarda_sistema_benchmark(pasta_dados).is_file())

                # Retorno para AC restaura o overlay original e remove a guarda
                estado_win["dc"] = False
                self.assertTrue(energia.restaurar_potencia_benchmark(pasta_dados))
                self.assertFalse(energia.caminho_guarda_sistema_benchmark(pasta_dados).exists())
                self.assertEqual(estado_win["overlay"], energia.GUID_OVERLAY_EQUILIBRADO_WIN11)

                # A2: `--max-watts` no Windows é recusado explicitamente para não gravar potência falsa no JSON
                with self.assertRaises(SystemExit):
                    energia.aplicar_modo_desempenho_maximo_sistema(pasta_dados, teto_opcional_w=93)

    def test_mapa_execucao_unificado_e_grafico_parcial_glimmer(self) -> None:
        """Verifica as 7 cargas sem duplicação, prévia Engram `max_tokens=1`, Glimmer `4k/8k` e `grafico_readme.py`."""
        import importlib.util

        spec_rb = importlib.util.spec_from_file_location(
            "run_benchmarks_unificado",
            Path(__file__).resolve().parents[1] / "benchmarks" / "run_benchmarks.py",
        )
        assert spec_rb is not None and spec_rb.loader is not None
        rb = importlib.util.module_from_spec(spec_rb)
        spec_rb.loader.exec_module(rb)
        args_padrao = rb.criar_parser_cli().parse_args([])
        self.assertIsNone(args_padrao.version)
        self.assertEqual(rb.ler_versao_padrao_napkin(), "v3.0.0")
        self.assertEqual(args_padrao.modes, "fast,normal")
        with tempfile.TemporaryDirectory() as tmp_sem_toml:
            with self.assertRaises(SystemExit):
                rb.ler_versao_padrao_napkin(Path(tmp_sem_toml))

        # 1) Agenda padrão (`fast,normal` nos 4 motores) = 7 cargas (Muse Glimmer 1.5 roda 1 única vez!)
        agenda_7 = rb.planejar_cargas_execucao(["fast", "normal"], list(rb.ORDEM_EXECUCAO_PADRAO))
        self.assertEqual(len(agenda_7), 7)
        self.assertEqual(agenda_7[0], ("muse-glimmer-1.5", "fast", ["fast", "normal"]))
        self.assertEqual([item[0] for item in agenda_7].count("muse-glimmer-1.5"), 1)
        self.assertEqual([item[0] for item in agenda_7].count("qwen4-35b-a3b"), 2)
        self.assertEqual([item[0] for item in agenda_7].count("mistral-5-nano"), 2)
        self.assertEqual([item[0] for item in agenda_7].count("qwen3.8-flash-next"), 2)

        # Agenda `--modes fast` = 4 cargas
        agenda_4 = rb.planejar_cargas_execucao(["fast"], list(rb.ORDEM_EXECUCAO_PADRAO))
        self.assertEqual(len(agenda_4), 4)

        # 2) Contextos por modelo: Muse Glimmer 1.5 só tem 4k e 8k (sem 16k nem 32k); os demais têm 4k, 8k, 16k, 32k
        self.assertEqual(rb.CONTEXTOS_POR_MODELO["muse-glimmer-1.5"], (4096, 8192))
        for outro_m in ("qwen3.8-flash-next", "qwen4-35b-a3b", "mistral-5-nano"):
            self.assertEqual(rb.CONTEXTOS_POR_MODELO[outro_m], (4096, 8192, 16384, 32768))
        self.assertEqual(rb.MAX_TOKENS_DECODE, 256)

        # 3) Execução ponta a ponta mockada de `medir_carga_modelo` para `qwen4-35b-a3b` (COM Engram) e `muse-glimmer-1.5` (SEM Engram)
        with tempfile.TemporaryDirectory() as tmp:
            raiz_falsa = Path(tmp) / "napkin"
            (raiz_falsa / "benchmarks" / "corpus").mkdir(parents=True)
            (raiz_falsa / "benchmarks" / "corpus" / "public_domain_scientific_prose.txt").write_text(
                "relativity light clock frame " * 12000, encoding="utf-8"
            )
            (raiz_falsa / "dados" / "residente").mkdir(parents=True)
            pesos_falso = Path(tmp) / "weights"
            for mid in rb.ORDEM_EXECUCAO_PADRAO:
                (pesos_falso / mid).mkdir(parents=True)
                (raiz_falsa / "dados" / "residente" / f"{mid}.json").write_text(
                    json.dumps(
                        {
                            "identidade_servidor_controle": {"PID": 1234, "criacao_FILETIME": 1},
                            "sem_npu": False,
                            "pronto_s": 12.5,
                            "estado": {"sem_npu": False},
                        }
                    ),
                    encoding="utf-8",
                )
            self.assertEqual(rb.conferir_residente_npu_ativa(raiz_falsa, "qwen4-35b-a3b")["pid"], 1234)

            pedidos_http: list[tuple[int, bool]] = []

            def _http_falso(_url: str, _api: str, texto: str, max_toks: int, *, cache_prompt: bool = False):
                pedidos_http.append((max_toks, cache_prompt))
                n_prompt = max(32, len(texto.split()))
                return {
                    "prompt_tokens": n_prompt,
                    "cached_tokens": 0,
                    "output_tokens": max_toks,
                    "ttft_s": 0.25,
                    "prefill_tok_s": 2500.0,
                    "decode_tok_s": 120.0 if max_toks > 1 else 0.0,
                    "start": 1.0,
                    "end": 3.0,
                }

            class _SrvFalso:
                def __init__(self, *_a, **_kw):
                    self.base_url = "http://127.0.0.1:8397/v1"
                    self.api_id = "mock"
                    self.tempo_abertura_s = 2.0

                def __enter__(self):
                    return self

                def __exit__(self, *_a):
                    return None

            tel_falsa = rb.MonitorTelemetriaHost(Path(tmp) / "tel.csv")
            with (
                mock.patch.object(rb, "carregar_tokenizador_modelo", return_value=(lambda s: [1] * 40000, lambda ids: "w " * len(ids))),
                mock.patch.object(rb, "parar_residente"),
                mock.patch.object(rb, "aguardar_cpu_ociosa", return_value=3.0),
                mock.patch.object(rb, "coletar_memoria_residente", return_value={"alive": True, "free_ram_gib": 80.0}),
                mock.patch.object(rb, "iniciar_residente_seguro"),
                mock.patch.object(rb, "ServidorHttpNapkin", _SrvFalso),
                mock.patch.object(rb, "enviar_pedido_http", side_effect=_http_falso),
            ):
                res_q4 = rb.medir_carga_modelo(
                    raiz_falsa, pesos_falso, Path(tmp) / "logs", "qwen4-35b-a3b",
                    fast=True, porta=8397, contextos_override=None, telemetria=tel_falsa,
                )
                # Qwen4 (com Engram): 1 warmup(16) + 4 prévias(max_tokens=1) + 4 longos(256) + 4 curtos B1(256) + 1 warmup B4(16) + 20 slots B4(256)
                self.assertEqual([p[0] for p in pedidos_http[:13]], [16, 1, 1, 1, 1, 256, 256, 256, 256, 256, 256, 256, 256])
                self.assertTrue(all(p[1] is False for p in pedidos_http))
                self.assertEqual([c["context"] for c in res_q4["contexts"]], [4096, 8192, 16384, 32768])

                pedidos_http.clear()
                res_gl = rb.medir_carga_modelo(
                    raiz_falsa, pesos_falso, Path(tmp) / "logs", "muse-glimmer-1.5",
                    fast=True, porta=8397, contextos_override=None, telemetria=tel_falsa,
                )
                # Muse Glimmer 1.5 (sem Engram): ZERO prévia `max_tokens=1`, apenas 2 contextos longos (4k e 8k, 256 tok) + 4 curtos B1 (256 tok)
                self.assertNotIn(1, [p[0] for p in pedidos_http])
                self.assertEqual([p[0] for p in pedidos_http[:7]], [16, 256, 256, 256, 256, 256, 256])
                self.assertEqual([c["context"] for c in res_gl["contexts"]], [4096, 8192])

            # 4) Compatibilidade direta com `benchmarks/grafico_readme.py` quando Glimmer tem apenas `4k` e `8k`
            import sys

            bench_dir = str(Path(__file__).resolve().parents[1] / "benchmarks")
            if bench_dir not in sys.path:
                sys.path.insert(0, bench_dir)
            import grafico_readme as gr

            doc_teste = {
                "version": "v3.0.0",
                "os": "Ubuntu 24.04.5 LTS (Native Linux)",
                "mode": "--fast",
                "eco_mode": False,
                "watts": 93,
                "code_workload": "pure_code",
                "models": {
                    "Qwen3.8-Flash-Next": res_q4,
                    "Qwen4-35B-A3B": res_q4,
                    "Mistral 5 Nano": res_q4,
                    "Muse Glimmer 1.5": res_gl,
                },
            }
            resumos_gr = gr.extrair_resumos_medicoes(doc_teste, Path("results_v3.0.0_linux_93w.json"))
            tabelas_gr = gr.montar_tabelas(resumos_gr, textos=gr.rotulos_textos(doc_teste))
            self.assertIn("Pure code", tabelas_gr["writing"])
            self.assertIn("16k tokens | 2,500 | 2,500 | 2,500 | — |", tabelas_gr["reading"])
            self.assertIn("32k tokens | 2,500 | 2,500 | 2,500 | — |", tabelas_gr["reading"])
            png_teste = Path(tmp) / "chart_parcial.png"
            gerado = gr.desenhar("v3.0.0 (Native Linux)", resumos_gr, textos=gr.rotulos_textos(doc_teste), saida=png_teste)
            if gerado is not None:
                self.assertTrue(png_teste.is_file())

            # 5) A15, A16 e A17: preserva SIG_IGN herdado de `nohup` em SIGHUP e recusa reutilizar `--out-dir` com `results_*.json` sem `--overwrite`
            (raiz_falsa / "pyproject.toml").write_text('[project]\nname = "napkin"\nversion = "3.0.0"\n', encoding="utf-8")
            pasta_colisao = Path(tmp) / "out_existente"
            pasta_colisao.mkdir(parents=True)
            nome_arq_saida = rb.construir_nome_arquivo_saida("v3.0.0", "win" if rb.eh_windows() else "linux", "fast", None)
            arq_antigo = pasta_colisao / nome_arq_saida
            arq_antigo.write_text(json.dumps({"version": "v3.0.0", "date": "2026-01-01", "models": {"Old": {}}}), encoding="utf-8")
            with self.assertRaises(SystemExit) as ctx_colisao:
                rb.principal(
                    [
                        "--napkin-root", str(raiz_falsa),
                        "--weights-dir", str(pesos_falso),
                        "--out-dir", str(pasta_colisao),
                        "--no-system-power",
                        "--skip-doctor",
                    ]
                )
            self.assertIn("already contains benchmark results", str(ctx_colisao.exception))
            if hasattr(rb.signal, "SIGHUP"):
                ant_hup = rb.signal.getsignal(rb.signal.SIGHUP)
                rb.signal.signal(rb.signal.SIGHUP, rb.signal.SIG_IGN)
                try:
                    with (
                        mock.patch.object(rb, "medir_carga_modelo", return_value=res_gl),
                        mock.patch.object(rb, "parar_residente"),
                    ):
                        rc = rb.principal(
                            [
                                "--napkin-root", str(raiz_falsa),
                                "--weights-dir", str(pesos_falso),
                                "--out-dir", str(pasta_colisao),
                                "--overwrite",
                                "--modes", "fast",
                                "--models", "muse-glimmer-1.5",
                                "--no-system-power",
                                "--skip-doctor",
                            ]
                        )
                        self.assertEqual(rc, 0)
                    # Confirma que SIGHUP permaneceu em SIG_IGN (compatível com `nohup`)
                    self.assertEqual(rb.signal.getsignal(rb.signal.SIGHUP), rb.signal.SIG_IGN)
                    # Confirma que `--overwrite` sobrescreveu o MESMO arquivo `nome_arq_saida` sem resquício de `Old` nem data antiga
                    novo_doc = json.loads(arq_antigo.read_text(encoding="utf-8"))
                    self.assertNotIn("Old", novo_doc["models"])
                    self.assertIn("Muse Glimmer 1.5", novo_doc["models"])
                    self.assertNotEqual(novo_doc["date"], "2026-01-01")
                finally:
                    rb.signal.signal(rb.signal.SIGHUP, ant_hup)


if __name__ == "__main__":
    unittest.main()
