"""Testes unitários em CPU de fatbin multi-arch, CLI/Doctor (48/64/128 GB, GPUs RDNA 3.5, eco Normal), pacote, energia e ADL.

Responsabilidades:
- Conferir `build.alvos_gpu_modelo`, propagação de múltiplos `--offload-arch` em Windows/Linux, gravação de `alvos_gpu`
  em `build-receipt.tsv`, `requisitos_linux.INSTALAR_ROCM` e recusa em `release._recusa_binarios`;
- Conferir `cli.conferir_gpu` (`110500`/`110501`/`110502` no KFD Linux e `890M`/`880M`/`860M`/`840M`/`8050S`/`8060S`
  no Windows), `FIRMWARE_NPU_LINUX_TESTADO == (1, 1, 2, 64)`, `memoria_gpu_gb` em notebooks híbridos Windows,
  `conferir_memoria` em 48/64/128 GB (Windows e Linux + dica `amdgpu.gttsize`), `conferir_disco`, `conferir_energia`
  (aviso de 85 W restrito ao Strix Halo) e `--eco-mode` em modo Normal (`gdn_mxfp4=0`) no `qwen4-35b-a3b` em
  `cli.py`, `pacote.py` e `troca.py`;
- Conferir fallback automático `4 -> 2 -> 1` vagas em `pacote.escolher_combinacao` quando `vagas_pedidas is None`;
- Conferir degradação graciosa sem G-Helper no Windows e clamp por `power1_cap_max` sem `EINVAL` no Linux em `energia.py`;
- Conferir `TermometroADL` aceitando temperatura (sensor 28) sem potência (sensor 23) e vice-versa em `sistema.py`.

@package tests.test_multiarch_cli_pacote_energia
@llmdoc Roda 100% em CPU com mocks determinísticos de sistema de arquivos, subprocessos e ctypes, sem tocar na GPU.
"""

from __future__ import annotations

import argparse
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
from napkin import cli, energia, pacote, release, requisitos_linux, troca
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
    """Testes de `cli.py` e `troca.py` para GPUs RDNA 3.5, memória 48/64/128 GB, disco, energia e eco Normal."""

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
        """Testa elegibilidade de memória em 48, 64 e 128 GB no Windows (WDDM) e no Linux (transbordo + dica GTT)."""
        with mock.patch.object(cli, "ler_config_local", return_value={}):
            # Windows 48 GB com 8 GB UMA -> alocável 8 + 20 = 28 GB: Qwen4 cabe, Flash-Next e Mistral bloqueados.
            with (
                mock.patch.object(cli, "eh_windows", return_value=True),
                mock.patch.object(cli, "gpu_do_windows", return_value=False),
                mock.patch.object(cli, "ler_memoria", return_value=(8.0, 48.0)),
            ):
                res_todos = cli.conferir_memoria(None)
                self.assertEqual(res_todos.estado, "ok")
                self.assertIn("Qwen4-35B-A3B", res_todos.mensagem)
                self.assertNotIn("Qwen3.8-Flash-Next", res_todos.mensagem)
                self.assertNotIn("Mistral 5 Nano", res_todos.mensagem)
                self.assertEqual(cli.conferir_memoria("qwen4-35b-a3b").estado, "ok")
                self.assertEqual(cli.conferir_memoria("qwen3.8-flash-next").estado, "fail")
                self.assertEqual(cli.conferir_memoria("mistral-5-nano").estado, "fail")

            # Windows 48 GB com apenas 4 GB UMA -> alocável 4 + 22 = 26 GB (< 28 GB): Qwen4 reprovado com dica VGM / >= 8 GB UMA (não 24 GB).
            with (
                mock.patch.object(cli, "eh_windows", return_value=True),
                mock.patch.object(cli, "gpu_do_windows", return_value=False),
                mock.patch.object(cli, "ler_memoria", return_value=(4.0, 48.0)),
            ):
                res_win_48_4 = cli.conferir_memoria("qwen4-35b-a3b")
                self.assertEqual(res_win_48_4.estado, "fail")
                self.assertIn("Variable Graphics Memory (VGM)", res_win_48_4.correcao)
                self.assertIn(">= 8 GB", res_win_48_4.correcao)
                self.assertNotIn("24 GB", res_win_48_4.correcao)
                res_win_todos_fail = cli.conferir_memoria(None)
                self.assertEqual(res_win_todos_fail.estado, "fail")
                self.assertIn(">= 8 GB", res_win_todos_fail.correcao)

            # Windows 64 GB com 4 GB UMA -> alocável 4 + 30 = 34 GB: Qwen4 cabe, 128 GB bloqueados.
            with (
                mock.patch.object(cli, "eh_windows", return_value=True),
                mock.patch.object(cli, "gpu_do_windows", return_value=False),
                mock.patch.object(cli, "ler_memoria", return_value=(4.0, 64.0)),
            ):
                self.assertEqual(cli.conferir_memoria("qwen4-35b-a3b").estado, "ok")
                self.assertEqual(cli.conferir_memoria("qwen3.8-flash-next").estado, "fail")
                self.assertEqual(cli.conferir_memoria("mistral-5-nano").estado, "fail")

            # Windows 128 GB: 32 GB UMA continua reprovando Flash-Next/Mistral; 64 GB UMA aprova os 3 modelos.
            with (
                mock.patch.object(cli, "eh_windows", return_value=True),
                mock.patch.object(cli, "gpu_do_windows", return_value=False),
                mock.patch.object(cli, "ler_memoria", return_value=(32.0, 128.0)),
            ):
                self.assertEqual(cli.conferir_memoria("qwen4-35b-a3b").estado, "ok")
                self.assertEqual(cli.conferir_memoria("qwen3.8-flash-next").estado, "fail")
                self.assertEqual(cli.conferir_memoria("mistral-5-nano").estado, "fail")

            with (
                mock.patch.object(cli, "eh_windows", return_value=True),
                mock.patch.object(cli, "gpu_do_windows", return_value=False),
                mock.patch.object(cli, "ler_memoria", return_value=(64.0, 128.0)),
            ):
                res_128 = cli.conferir_memoria(None)
                self.assertEqual(res_128.estado, "ok")
                self.assertIn("Qwen3.8-Flash-Next", res_128.mensagem)
                self.assertIn("Qwen4-35B-A3B", res_128.mensagem)
                self.assertIn("Mistral 5 Nano", res_128.mensagem)

            # Linux nativo 48 GB + 512 MB UMA com GTT default (~23.75 GB -> VRAM+GTT = 24.25 GB < 28 GB):
            # reprova (`hipHostMalloc` não passa do teto GTT/ttm.pages_limit!) e instrui `amdgpu.gttsize` + `ttm.pages_limit` + `RLIMIT_MEMLOCK`.
            with (
                mock.patch.object(cli, "eh_windows", return_value=False),
                mock.patch.object(cli, "gpu_do_windows", return_value=False),
                mock.patch.object(cli, "_vram_uma_apu_linux_gb", return_value=0.5),
                mock.patch.object(cli, "_ler_rlimit_memlock_bytes", return_value=64 * 2**20),
                mock.patch.object(cli, "ler_memoria", return_value=(24.25, 48.0)),
            ):
                res_lnx_default = cli.conferir_memoria("qwen4-35b-a3b")
                self.assertEqual(res_lnx_default.estado, "fail")
                self.assertIn("amdgpu.gttsize=", res_lnx_default.correcao)
                self.assertIn("ttm.pages_limit=", res_lnx_default.correcao)
                self.assertIn("RLIMIT_MEMLOCK", res_lnx_default.correcao)

            # Linux nativo 48 GB com GTT ampliado (VRAM+GTT = 32 GB >= 28 GB): aprova Qwen4 e reprova modelos de 128 GB.
            with (
                mock.patch.object(cli, "eh_windows", return_value=False),
                mock.patch.object(cli, "gpu_do_windows", return_value=False),
                mock.patch.object(cli, "_vram_uma_apu_linux_gb", return_value=0.5),
                mock.patch.object(cli, "_ler_rlimit_memlock_bytes", return_value=None),
                mock.patch.object(cli, "ler_memoria", return_value=(32.0, 48.0)),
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

    def test_eco_mode_em_modo_normal_qwen4_em_cli_pacote_e_troca(self) -> None:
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

        # `troca._carregar` preserva `eco_mode=True` em `qwen4-35b-a3b` no modo `normal` (sem `--fast`) e no `fast`.
        chamadas_resident: list[argparse.Namespace] = []

        def _falso_resident(ns: argparse.Namespace) -> int:
            chamadas_resident.append(ns)
            return 0

        args_serve = argparse.Namespace(
            eco_mode=True, kv_cache=None, modelo_servido="qwen4-35b-a3b", kv_pool=None,
            yarn=False, no_memory_check=False, vagas=1, contexto=65536, motor_configuracao=None,
        )
        with (
            mock.patch.object(cli, "validar_politica_npu_modelo"),
            mock.patch.object(troca, "modelo_carregado", return_value=("qwen3.8-flash-next", "fast")),
            mock.patch("napkin.residente.parar_residente", return_value=0),
            mock.patch.object(cli, "resident", side_effect=_falso_resident),
            mock.patch.object(cli, "configuracao_do_modelo", return_value=(Path("/tmp/cfg.json"), 1)),
        ):
            troca._carregar(None, "qwen4-35b-a3b", "normal", 1, 65536, args_serve)
            self.assertTrue(args_serve.eco_mode)
            self.assertTrue(chamadas_resident[-1].eco_mode)
            self.assertFalse(chamadas_resident[-1].fast)

            args_serve.eco_mode = True
            troca._carregar(None, "qwen4-35b-a3b", "fast", 1, 65536, args_serve)
            self.assertTrue(args_serve.eco_mode)
            self.assertTrue(chamadas_resident[-1].eco_mode)
            self.assertTrue(chamadas_resident[-1].fast)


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


class TestEnergiaEcoDegradacaoEClamp(unittest.TestCase):
    """Testes de `energia.py` no Windows sem G-Helper e no Linux com `power1_cap_max`."""

    def test_windows_sem_ghelper_emite_warning_e_retorna_none(self) -> None:
        """Sem `config.json` ou sem `GHelper.exe`, emite `Warning:` em `stderr` e retorna `None` sem `SystemExit`."""
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            appdata = pasta / "appdata"
            appdata.mkdir()

            # Caso 1: `%APPDATA%\GHelper\config.json` ausente.
            buf_err = io.StringIO()
            with (
                mock.patch.object(energia, "eh_windows", return_value=True),
                mock.patch.dict(os.environ, {"APPDATA": str(appdata)}),
                redirect_stderr(buf_err),
            ):
                res = energia.aplicar_limite_potencia_eco(pasta / "dados")
            self.assertIsNone(res)
            self.assertIn("Warning:", buf_err.getvalue())
            self.assertFalse(energia.caminho_guarda_eco(pasta / "dados").exists())

            # Caso 2: `config.json` existe, mas `GHelper.exe` não está instalado nem em execução.
            (appdata / "GHelper").mkdir()
            (appdata / "GHelper" / "config.json").write_text(
                json.dumps({"performance_mode": 0, "auto_apply_power_0": 1,
                            "limit_total_0": 54, "limit_slow_0": 54, "limit_fast_0": 54}),
                encoding="utf-8",
            )
            buf_err2 = io.StringIO()
            with (
                mock.patch.object(energia, "eh_windows", return_value=True),
                mock.patch.dict(os.environ, {"APPDATA": str(appdata), "USERPROFILE": str(pasta / "perfil_vazio")}),
                mock.patch("subprocess.run", return_value=mock.Mock(returncode=0, stdout="")),
                mock.patch.object(Path, "is_file", autospec=True,
                                  side_effect=lambda p: p == (appdata / "GHelper" / "config.json")),
                redirect_stderr(buf_err2),
            ):
                res2 = energia.aplicar_limite_potencia_eco(pasta / "dados")
            self.assertIsNone(res2)
            self.assertIn("Warning:", buf_err2.getvalue())

            # Caso 3: ASUS com `GHelper.exe` instalado mas `auto_apply_power_0 != 1` (0 ou ausente) -> degrada com `Warning:` e `None`!
            exe_falso = pasta / "GHelper.exe"
            exe_falso.write_bytes(b"MZ")
            for cfg_sem_auto in (
                {"performance_mode": 0, "auto_apply_power_0": 0},
                {"performance_mode": 0},
            ):
                (appdata / "GHelper" / "config.json").write_text(json.dumps(cfg_sem_auto), encoding="utf-8")
                buf_err3 = io.StringIO()
                with (
                    mock.patch.object(energia, "eh_windows", return_value=True),
                    mock.patch.dict(os.environ, {"APPDATA": str(appdata)}),
                    mock.patch.object(energia, "_procurar_ghelper_windows", return_value=(1234, exe_falso)),
                    redirect_stderr(buf_err3),
                ):
                    res3 = energia.aplicar_limite_potencia_eco(pasta / "dados")
                self.assertIsNone(res3)
                self.assertIn("Warning:", buf_err3.getvalue())
                self.assertFalse(energia.caminho_guarda_eco(pasta / "dados").exists())

            # Caso 4: `auto_apply_power_0 == 1` ativo mas sem os 3 `limit_*_0` explícitos -> mantém `SystemExit` explícito!
            (appdata / "GHelper" / "config.json").write_text(
                json.dumps({"performance_mode": 0, "auto_apply_power_0": 1}),
                encoding="utf-8",
            )
            with (
                mock.patch.object(energia, "eh_windows", return_value=True),
                mock.patch.dict(os.environ, {"APPDATA": str(appdata)}),
                mock.patch.object(energia, "_procurar_ghelper_windows", return_value=(None, exe_falso)),
            ):
                with self.assertRaises(SystemExit):
                    energia.aplicar_limite_potencia_eco(pasta / "dados")

    def test_linux_clamp_power1_cap_max_e_sem_einval(self) -> None:
        """No Linux, limita `alvo_uw` por `power1_cap_max` e evita escrita/`EINVAL` quando `atual_uw <= alvo_uw`."""
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            hwmon = pasta / "hwmon0"
            hwmon.mkdir()
            cap = hwmon / "power1_cap"
            cap_min = hwmon / "power1_cap_min"
            cap_max = hwmon / "power1_cap_max"
            cap_min.write_text("15000000\n", encoding="ascii")
            cap_max.write_text("28000000\n", encoding="ascii")
            cap.write_text("28000000\n", encoding="ascii")

            orig_write_text = Path.write_text

            def _write_proibido_no_cap(self_path: Path, *args, **kwargs):
                if self_path == cap:
                    raise OSError(errno.EINVAL, "Invalid argument")
                return orig_write_text(self_path, *args, **kwargs)

            with (
                mock.patch.object(energia, "eh_windows", return_value=False),
                mock.patch.object(energia, "_localizar_power1_cap_linux", return_value=cap),
                mock.patch.object(Path, "write_text", autospec=True, side_effect=_write_proibido_no_cap),
            ):
                watts = energia.aplicar_limite_potencia_eco(pasta / "dados", watts=36)
                self.assertEqual(watts, 28)
                self.assertTrue(energia.caminho_guarda_eco(pasta / "dados").is_file())
                self.assertTrue(energia.restaurar_potencia_eco(pasta / "dados"))
                self.assertFalse(energia.caminho_guarda_eco(pasta / "dados").exists())

            # Quando `atual_uw > max_uw` (ex.: 35 W -> clamp 30 W), grava exatamente `max_uw` (30_000_000) e restaura 35 W.
            cap_max.write_text("30000000\n", encoding="ascii")
            cap.write_text("35000000\n", encoding="ascii")
            with (
                mock.patch.object(energia, "eh_windows", return_value=False),
                mock.patch.object(energia, "_localizar_power1_cap_linux", return_value=cap),
            ):
                watts2 = energia.aplicar_limite_potencia_eco(pasta / "dados", watts=36)
                self.assertEqual(watts2, 30)
                self.assertEqual(cap.read_text(encoding="ascii").strip(), "30000000")
                self.assertTrue(energia.restaurar_potencia_eco(pasta / "dados"))
                self.assertEqual(cap.read_text(encoding="ascii").strip(), "35000000")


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

    def test_troca_preserva_kv_none_para_fallback_automatico_fp8(self) -> None:
        """`troca._carregar` mantém `kv_cache=None` quando o usuário não fixou `--kv-cache`, permitindo fallback FP8."""
        from napkin import troca

        args = argparse.Namespace(
            kv_cache=None,
            modelo_servido="qwen4-35b-a3b",
            kv_pool=None,
            yarn=False,
            no_memory_check=False,
            eco_mode=False,
            motor_configuracao=None,
            vagas=None,
            contexto=None,
        )
        capturado: dict[str, object] = {}

        def _cfg_falsa(modelo_id, vagas, contexto, conf_mem, **kwargs):
            capturado.update(kwargs)
            return Path("/tmp/cfg.json"), 1

        with (
            mock.patch.object(cli, "validar_politica_npu_modelo"),
            mock.patch.object(troca, "modelo_carregado", return_value=("qwen4-35b-a3b", "normal")),
            mock.patch.object(troca, "_gravar_fase"),
            mock.patch.object(cli, "configuracao_do_modelo", side_effect=_cfg_falsa),
        ):
            troca._carregar({}, "qwen4-35b-a3b", "normal", 1, 65536, args)
        self.assertIsNone(capturado.get("kv_cache"))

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

    def test_windows_eco_mode_nao_eleva_perfil_ghelper_abaixo_de_36w(self) -> None:
        """Se o perfil atual do G-Helper já estiver em 25/28 W (< 36 W), `aplicar_limite_potencia_eco` preserva 25/28 W e exige processo vivo + log."""
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            appdata = pasta / "AppData"
            gh = appdata / "GHelper"
            gh.mkdir(parents=True)
            cfg = gh / "config.json"
            log_gh = gh / "log.txt"
            cfg.write_text(
                json.dumps(
                    {
                        "performance_mode": 2,
                        "auto_apply_power_2": 1,
                        "limit_total_2": 25,
                        "limit_slow_2": 25,
                        "limit_fast_2": 28,
                    }
                ),
                encoding="utf-8",
            )
            log_gh.write_text(
                "PowerLimit STAPM = 25 : OK\nPowerLimit Slow = 25 : OK\nPowerLimit Fast = 28 : OK\n",
                encoding="utf-8",
            )
            exe_falso = pasta / "GHelper.exe"
            exe_falso.write_bytes(b"MZ")
            # Caso A: GHelper.exe rodando (pid=1234) + log.txt confirmando 25/25/28 -> não reinicia nem sobe para 36 W.
            with (
                mock.patch.object(energia, "eh_windows", return_value=True),
                mock.patch.dict(os.environ, {"APPDATA": str(appdata)}),
                mock.patch.object(energia, "_procurar_ghelper_windows", return_value=(1234, exe_falso)),
                mock.patch.object(energia, "_aplicar_ghelper_windows", side_effect=AssertionError("should not restart active confirmed 25/28W")),
            ):
                ef = energia.aplicar_limite_potencia_eco(pasta / "dados", watts=36)
            self.assertEqual(ef, 28)
            guarda = json.loads(energia.caminho_guarda_eco(pasta / "dados").read_text(encoding="utf-8"))
            self.assertEqual(guarda["limites_anteriores"]["limit_total_2"], 25)
            self.assertEqual(guarda["limites_aplicados"]["limit_total_2"], 25)

            # Caso B: GHelper.exe fechado (pid=None) -> chama `_aplicar_ghelper_windows` aplicando 25/25/28 W (sem subir a 36 W!).
            energia.caminho_guarda_eco(pasta / "dados").unlink()
            chamadas_ap: list[dict] = []
            with (
                mock.patch.object(energia, "eh_windows", return_value=True),
                mock.patch.dict(os.environ, {"APPDATA": str(appdata)}),
                mock.patch.object(energia, "_procurar_ghelper_windows", return_value=(None, exe_falso)),
                mock.patch.object(
                    energia,
                    "_aplicar_ghelper_windows",
                    side_effect=lambda _c, _l, _e, _p, novos, conf, **kw: chamadas_ap.append({"novos": novos, "conf": conf}),
                ),
            ):
                ef2 = energia.aplicar_limite_potencia_eco(pasta / "dados", watts=36)
            self.assertEqual(ef2, 28)
            self.assertEqual(len(chamadas_ap), 1)
            self.assertEqual(
                chamadas_ap[0]["novos"],
                {"limit_total_2": 25, "limit_slow_2": 25, "limit_fast_2": 28},
            )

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

        # 2) Em gfx1150 com 128 GB, `conferir_memoria` e `build.build` recusam `qwen3.8-flash-next` (`gfx1151`-only) e aprovam `qwen4-35b-a3b`.
        with (
            mock.patch.object(cli, "ler_config_local", return_value={}),
            mock.patch.object(cli, "eh_windows", return_value=False),
            mock.patch.object(cli, "gpu_do_windows", return_value=False),
            mock.patch.object(cli, "ler_memoria", return_value=(64.0, 128.0)),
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

        # 3) `_dica_gtt_linux` desconta o carveout UMA (ex.: 48 GB física com 16 GB UMA -> 32 GB visível -> sugere <= 26 GB = 26624 MB, não 42 GB).
        with (
            mock.patch.object(cli, "eh_windows", return_value=False),
            mock.patch.object(cli, "gpu_do_windows", return_value=False),
            mock.patch.object(cli, "_vram_uma_apu_linux_gb", return_value=16.0),
        ):
            dica = cli._dica_gtt_linux(cli.modelo_por_id("qwen4-35b-a3b")["memory"], gpu=20.0, fisica=48.0)
            self.assertIn("amdgpu.gttsize=26624", dica)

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


if __name__ == "__main__":
    unittest.main()
