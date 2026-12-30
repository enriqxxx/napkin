"""Suíte pytest de Co-Residência e Execução Simultânea Multi-Modelo (`128 GB`) no NAPKIN.

Valida:
- `napkin/residente.py`: registros escopados por modelo (`dados/residente/<modelo_id>.json`) + espelho legado
  `compartilhado.json`, subida/consulta/parada independente de múltiplos residentes simultâneos sem sobrescrever o JSON
  do modelo irmão;
- `napkin/server/motor/bancada_windows.py` e `napkin/server/motor/real.py`: travas de posse parametrizadas por modelo
  (`Global\\MK395.RESIDENT.<modelo_id>` / lock POSIX por modelo, mantendo `NOME_PEDIDO` global e default
  retrocompatível), instanciação de `2+` objetos `MotorReal` reais no mesmo processo Python sem `BancadaOcupada` e
  repasse de `orcamento_gpu_mb`, `orcamento_ram_gb` e `multi_residente` ao `argv` da `SessaoTroca`;
- `napkin/server/catalogo_modelos.py`: `openai_models` listando todos os modelos co-residentes com `active=True` e
  `loaded=True` e `recusa_modelo_nao_servido` recusando com `404` modelos catalogados não carregados mesmo quando o
  catálogo de troca existe em disco (com `--auto-load-lru` desligado);
- `napkin/coordenador_multimodelo.py`: Boot em 2 Fases (degrau `64 GB` = `4,77 GiB` BOs XRT por modelo em host `128 GB`,
  partição determinística de `orcamento_gpu_mb`, `lote_kv_paginas` e `quente_linhas`), roteamento HTTP simultâneo via
  `MultiEngineRouter`, hot-load / evicção LRU protegendo `in_flight > 0` e leases refcounted `(PID, criacao_FILETIME)`
  de energia `--eco-mode`;
- `kernels/native/gfx1151/npu_e3/arbitro_npu_multiprocesso.h`: compilação C++20 limpa (`-Wall -Wextra -Werror`) e
  serialização multiprocesso real via `flock` para `M8B >= 2048` com custo zero para `m_tokens < 2048` / modelo único.

@package tests.test_multimodelo_coordenador
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any
from unittest import mock

import pytest

_RAIZ_NAPKIN = Path(__file__).resolve().parents[1]
if importlib.util.find_spec("napkin") is None and str(_RAIZ_NAPKIN) not in sys.path:
    sys.path.insert(0, str(_RAIZ_NAPKIN))
if importlib.util.find_spec("llm_http_server") is None:
    _REPO_HTTP = _RAIZ_NAPKIN.parent / "llm-http-server"
    if _REPO_HTTP.is_dir() and str(_REPO_HTTP) not in sys.path:
        sys.path.insert(0, str(_REPO_HTTP))
_PASTA_TESTS = Path(__file__).resolve().parent
if str(_PASTA_TESTS) not in sys.path:
    sys.path.insert(0, str(_PASTA_TESTS))

from llm_http_server.contract import Brand
from llm_http_server.core.security import Policy
from llm_http_server.core.server import create_server
from llm_http_server.metrics.registry import Registry

from napkin import coordenador_multimodelo as cm
from napkin import residente as mod_residente
from napkin.server import catalogo_modelos
from napkin.server.motor import bancada_windows
from napkin.server.motor.real import BancadaOcupada, MotorReal, opcoes_argv


def _criar_checkpoint_falso(pasta: Path, familia: str) -> Path:
    """Cria um diretório mínimo de pesos com `config.json` válido para instanciar `MotorReal` em CPU."""
    pasta.mkdir(parents=True, exist_ok=True)
    if familia == "qwen4-35b-a3b":
        cfg = {
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {
                "num_hidden_layers": 40,
                "hidden_size": 2048,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "max_position_embeddings": 1048576,
            },
        }
    elif familia == "qwen3.8-flash-next":
        cfg = {
            "model_type": "qwen4_exp",
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "text_config": {
                "num_hidden_layers": 48,
                "hidden_size": 2560,
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "max_position_embeddings": 262144,
            },
        }
    else:
        cfg = {
            "model_type": "nemochonk",
            "architectures": ["NemoChonkForCausalLM"],
            "num_hidden_layers": 44,
            "hidden_size": 3072,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "max_position_embeddings": 262144,
        }
    (pasta / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return pasta


class _TokenizadorFalso:
    """Tokenizador determinístico leve para validar `MotorReal` em CPU sem carregar `tokenizer.json`."""

    eos = {2}

    def __init__(self, fator: int = 1) -> None:
        self.fator = fator

    def raciocinio_ligado(self, variaveis_template: dict | None) -> bool:
        return bool((variaveis_template or {}).get("enable_thinking", False))

    def ids_prompt(self, mensagens: list[dict], **_opcoes: Any) -> list[int]:
        palavras = sum(len(str(m.get("content", "")).split()) for m in mensagens)
        return [10 + i for i in range(max(1, palavras * self.fator))]

    def decodificar(self, ids: list[int]) -> str:
        return " ".join(f"tok{i}" for i in ids)

    def decodificar_sem_especiais(self, ids: list[int]) -> str:
        return self.decodificar(ids)

    def ids_texto(self, texto: str) -> list[int]:
        return [10 + i for i in range(max(1, len(texto.split()) * self.fator))]

    def tamanho_vocabulario(self) -> int:
        return 65536


def test_residente_registros_por_modelo_e_espelho_legado(tmp_path: Path) -> None:
    """Subir/consultar/parar múltiplos residentes preserva `<modelo_id>.json` individuais e espelha `compartilhado.json`."""
    pasta_res = tmp_path / "residente"
    pasta_res.mkdir(parents=True)
    exe_falso = tmp_path / "napkin-resident"
    exe_falso.write_bytes(b"fake-resident-binary")

    pids_vivos: dict[int, int] = {1001: 500001, 1002: 500002}
    encerrados: list[str] = []

    class _ProcFalso:
        def __init__(self, pid: int) -> None:
            self.pid = pid

        def poll(self) -> None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def kill(self) -> None:
            pids_vivos.pop(self.pid, None)

    def _falso_subir(argv: list[str], controle: str, _amb: dict, log: Path, **_kw: Any) -> mod_residente.ResidenteVivo:
        pid = 1001 if "qwen4" in controle else 1002
        ft = pids_vivos[pid]
        log.write_text("bancos alocados=40\nRESIDENTE pronto ok\n", encoding="utf-8")
        return mod_residente.ResidenteVivo(
            processo=_ProcFalso(pid),  # type: ignore[arg-type]
            controle=controle,
            identidade={"PID": pid, "criacao_FILETIME": ft},
            estado={"manter_vivo": True, "contaminado": False, "mxfp4_delta_e8m0": True, "gdn_mxfp4_modo": 3,
                    "pronto": {"livre_GPU": 30 * (1 << 30)}},
            pronto_s=1.2,
            log=log,
        )

    def _falso_identidade(pid: int) -> dict[str, int]:
        if pid not in pids_vivos:
            raise ProcessLookupError(f"pid {pid} dead")
        return {"PID": pid, "criacao_FILETIME": pids_vivos[pid]}

    def _falso_cmd_controle(controle: str, ident: dict, payload: dict, prazo: float = 20.0) -> dict:
        if payload.get("comando") == "encerrar":
            encerrados.append(controle)
            pids_vivos.pop(int(ident["PID"]), None)
        return {"ok": True}

    with (
        mock.patch.object(mod_residente, "pastas_rocm_runtime", return_value=[]),
        mock.patch.object(mod_residente, "subir_residente", side_effect=_falso_subir),
        mock.patch.object(mod_residente, "obter_identidade_pid", side_effect=_falso_identidade),
        mock.patch.object(mod_residente, "pid_listado", side_effect=lambda p: p in pids_vivos),
        mock.patch.object(mod_residente, "comando_controle_residente", side_effect=_falso_cmd_controle),
        mock.patch("napkin.energia.restaurar_potencia_eco", return_value=False),
    ):
        rc1 = mod_residente.rodar_residente(
            [str(exe_falso), "pesos=/w/qwen4", "controle=pipe-qwen4", "contexto=262144"],
            modelo={"id": "qwen4-35b-a3b", "name": "Qwen4-35B-A3B"},
            pasta_dados=pasta_res,
            motor_dll="/k/qwen4/libnapkin-engine.so",
            gdn_mxfp4=3,
            primeiro_plano=False,
        )
        rc2 = mod_residente.rodar_residente(
            [str(exe_falso), "pesos=/w/mistral5", "controle=pipe-mistral5", "contexto=262144"],
            modelo={"id": "mistral-5-nano", "name": "Mistral-5-Nano"},
            pasta_dados=pasta_res,
            motor_dll="/k/mistral5/libnapkin-engine.so",
            gdn_mxfp4=6,
            primeiro_plano=False,
        )
        assert (rc1, rc2) == (0, 0)
        assert (pasta_res / "qwen4-35b-a3b.json").is_file()
        assert (pasta_res / "mistral-5-nano.json").is_file()
        assert (pasta_res / "compartilhado.json").is_file()

        # Subir o MESMO modelo duas vezes ainda falha alto sem tocar o outro residente.
        with pytest.raises(SystemExit):
            mod_residente.rodar_residente(
                [str(exe_falso), "pesos=/w/qwen4", "controle=pipe-qwen4-dup", "contexto=262144"],
                modelo={"id": "qwen4-35b-a3b", "name": "Qwen4-35B-A3B"},
                pasta_dados=pasta_res,
                motor_dll="/k/qwen4/libnapkin-engine.so",
                gdn_mxfp4=3,
                primeiro_plano=False,
            )

        todos = mod_residente.consultar_residentes_vivos(pasta_res)
        assert set(todos.keys()) == {"qwen4-35b-a3b", "mistral-5-nano"}

        # Parar APENAS mistral-5-nano mantém qwen4-35b-a3b vivo e reconcilia `compartilhado.json` para qwen4-35b-a3b!
        assert mod_residente.parar_residente(pasta_res, modelo_id="mistral-5-nano") == 0
        assert not (pasta_res / "mistral-5-nano.json").exists()
        assert (pasta_res / "qwen4-35b-a3b.json").is_file()
        espelho = json.loads((pasta_res / "compartilhado.json").read_text(encoding="utf-8"))
        assert espelho["modelo"] == "qwen4-35b-a3b"
        assert espelho["identidade_servidor_controle"]["PID"] == 1001

        # Parada legada sem `modelo_id` descarrega os residentes restantes e limpa tudo.
        assert mod_residente.parar_residente(pasta_res) == 0
        assert not (pasta_res / "qwen4-35b-a3b.json").exists()
        assert not (pasta_res / "compartilhado.json").exists()


def test_dois_motores_reais_no_mesmo_processo_sem_bancada_ocupada(tmp_path: Path, monkeypatch) -> None:
    """Dois objetos `MotorReal` com `identificador_posse` distintos coexistem no mesmo processo e repassam orçamentos ao `argv`."""
    rt_dir = tmp_path / "rt"
    rt_dir.mkdir(parents=True)
    monkeypatch.setenv("NAPKIN_RUNTIME_DIR", str(rt_dir))

    assert bancada_windows.nome_posse_modelo(None) == bancada_windows.NOME_GPU
    assert bancada_windows.nome_posse_modelo("qwen4-35b-a3b") == r"Global\MK395.RESIDENT.qwen4-35b-a3b"
    assert bancada_windows.NOME_PEDIDO == r"Global\MK395.PedidoGPU"

    def _preparar_artefatos_modelo(slug: str, familia: str, pid: int, gdn: int) -> tuple[Path, Path, dict]:
        pesos = _criar_checkpoint_falso(tmp_path / "weights" / slug, familia)
        dll = tmp_path / "kernels" / slug / "libnapkin-engine.so"
        dll.parent.mkdir(parents=True, exist_ok=True)
        dll.write_bytes(b"fake-so")
        reg = tmp_path / "residente" / f"{slug}.json"
        reg.parent.mkdir(parents=True, exist_ok=True)
        reg.write_text(
            json.dumps({
                "controle": f"ctrl-{slug}",
                "identidade_servidor_controle": {"PID": pid, "criacao_FILETIME": 900000 + pid},
                "contrato_carga": {"pesos": str(pesos), "contexto": "262144"},
                "modelo": slug,
            }),
            encoding="utf-8",
        )
        manifesto = tmp_path / "motor" / f"{slug}-manifest.json"
        manifesto.parent.mkdir(parents=True, exist_ok=True)
        argv_host = [
            str(dll),
            f"pesos={pesos}",
            "modo=serve",
            "contexto=131072",
            "quente_linhas=16000000",
            "prefill_grande=2048",
            "prefill_M8B=sim",
            f"prefill_NPU=entrada",
            "prefill_NPU_camadas=0",
            f"prefill_NPU_diretorio={dll.parent / 'npu'}",
            f"gdn_mxfp4={gdn}",
            "mxfp4_delta_e8m0=sim",
        ]
        manifesto.write_text(json.dumps({"argumentos_HOST": argv_host}), encoding="utf-8")
        perfis = {
            "2": {
                "motor_dll": str(dll),
                "manifesto_referencia": str(manifesto),
                "lote_rota": "NPU_entrada",
                "lote_pedaco_M8B": 8192,
                "lote_prefixo_reaproveitado": "vaga",
                "kv_cache": "fp8",
                "lote_kv_paginas": 16384,
                "quente_linhas": 4096000,
            }
        }
        return reg, tmp_path / "trocas", perfis

    reg1, dir_trocas, perfis1 = _preparar_artefatos_modelo("qwen4-35b-a3b", "qwen4-35b-a3b", 2101, 3)
    reg2, _, perfis2 = _preparar_artefatos_modelo("qwen3.8-flash-next", "qwen3.8-flash-next", 2102, 6)

    motor1 = MotorReal(
        registro_residente=str(reg1),
        identificador_posse="qwen4-35b-a3b",
        orcamento_gpu_mb=12288,
        orcamento_ram_gb=64,
        multi_residente=True,
        diretorio_trocas=str(dir_trocas),
        liberar_apos_ocioso_s=None,
        vagas=2,
        perfis_vagas=perfis1,
        tokenizador=_TokenizadorFalso(1),
    )
    motor2 = MotorReal(
        registro_residente=str(reg2),
        identificador_posse="qwen3.8-flash-next",
        orcamento_gpu_mb=14336,
        orcamento_ram_gb=64,
        multi_residente=True,
        diretorio_trocas=str(dir_trocas),
        liberar_apos_ocioso_s=None,
        vagas=2,
        perfis_vagas=perfis2,
        tokenizador=_TokenizadorFalso(2),
    )
    try:
        op1 = opcoes_argv(motor1.argv_lote)
        op2 = opcoes_argv(motor2.argv_lote)
        assert (op1["orcamento_gpu_mb"], op1["orcamento_ram_gb"], op1["multi_residente"]) == ("12288", "64", "1")
        assert op1["quente_linhas"] == "4096000"
        assert (op2["orcamento_gpu_mb"], op2["orcamento_ram_gb"], op2["multi_residente"]) == ("14336", "64", "1")
        assert motor1.state()["real_engine"]["lock_id"] == r"Global\MK395.RESIDENT.qwen4-35b-a3b"
        assert motor2.state()["real_engine"]["lock_id"] == r"Global\MK395.RESIDENT.qwen3.8-flash-next"

        # Um terceiro MotorReal tentando tomar o MESMO identificador_posse ainda falha com BancadaOcupada!
        with pytest.raises(BancadaOcupada):
            MotorReal(
                registro_residente=str(reg1),
                identificador_posse="qwen4-35b-a3b",
                diretorio_trocas=str(dir_trocas),
                liberar_apos_ocioso_s=None,
                vagas=2,
                perfis_vagas=perfis1,
                tokenizador=_TokenizadorFalso(1),
            )
    finally:
        motor1.shut_down()
        motor2.shut_down()


def test_planejador_boot_duas_fases_128gb_coordenador_lru_e_leases_energia(tmp_path: Path, monkeypatch) -> None:
    """Valida Boot em 2 Fases (degrau `64 GB` = `4,77 GiB` BOs XRT), catálogo co-residente, hot-load LRU e leases eco."""
    rt_dir = tmp_path / "rt2"
    rt_dir.mkdir(parents=True)
    monkeypatch.setenv("NAPKIN_RUNTIME_DIR", str(rt_dir))

    pasta_res = tmp_path / "dados" / "residente"
    pasta_motor = tmp_path / "dados" / "motor"
    pasta_kernels = tmp_path / "kernels"

    # Prepara checkpoints, pacotes mínimos falsos e moldes reais do repositório NAPKIN.
    pesos_por_mod: dict[str, Path] = {}
    for mod_id in ("qwen4-35b-a3b", "mistral-5-nano", "qwen3.8-flash-next"):
        pesos_por_mod[mod_id] = _criar_checkpoint_falso(tmp_path / "weights" / mod_id, mod_id)
        vis_dir = pasta_kernels / mod_id / "vision"
        vis_dir.mkdir(parents=True, exist_ok=True)
        (pasta_kernels / mod_id / "libnapkin-engine.so").write_bytes(b"fake-so")

    # Simula estado físico de uma máquina Ryzen AI Max+ 395 de 128 GB (116 GiB UMA/GTT alocáveis na GPU).
    pesos_gpu_gib = {
        "qwen4-35b-a3b": 19.7,
        "mistral-5-nano": 49.23,
        "qwen3.8-flash-next": 63.24,
    }
    gpu_total_bytes = int(116.0 * cm.GIB)
    residentes_vivos: dict[str, dict[str, Any]] = {}
    seq_pid = 3000
    eventos_energia: list[tuple[str, Any]] = []

    def _gpu_livre_atual(_regs: Any = None) -> int:
        usado = sum(int(pesos_gpu_gib[mid] * cm.GIB) for mid in residentes_vivos)
        return max(0, gpu_total_bytes - usado)

    def _identidade_pid(pid: int) -> dict[str, int]:
        for info in residentes_vivos.values():
            ident = info["identidade_servidor_controle"]
            if ident["PID"] == pid:
                return dict(ident)
        raise ProcessLookupError(f"dead pid {pid}")

    def _subir_falso(espec: cm.EspecificacaoModeloPedido, pasta: Path) -> dict[str, Any]:
        nonlocal seq_pid
        seq_pid += 1
        ident = {"PID": seq_pid, "criacao_FILETIME": 700000 + seq_pid}
        livre_apos = _gpu_livre_atual() - int(pesos_gpu_gib[espec.modelo_id] * cm.GIB)
        if livre_apos < int(4.0 * cm.GIB):
            raise RuntimeError(f"simulated GPU OOM loading {espec.modelo_id}")
        reg = {
            "controle": f"ctrl-{espec.modelo_id}-{seq_pid}",
            "identidade_servidor_controle": ident,
            "contrato_carga": {"pesos": str(pesos_por_mod[espec.modelo_id]), "contexto": "262144"},
            "motor_dll": str(pasta_kernels / espec.modelo_id / "libnapkin-engine.so"),
            "modelo": espec.modelo_id,
            "modo_eco": espec.modo_eco,
            "estado": {
                "manter_vivo": True,
                "contaminado": False,
                "mxfp4_delta_e8m0": True,
                "gdn_mxfp4_modo": espec.gdn_mxfp4,
                "pronto": {"livre_GPU": livre_apos},
            },
        }
        residentes_vivos[espec.modelo_id] = reg
        arq = mod_residente.caminho_registro_modelo(pasta, espec.modelo_id)
        mod_residente.gravar_texto_atomico(arq, json.dumps(reg, indent=2) + "\n")
        return reg

    def _parar_falso(pasta: Path, modelo_id: str) -> int:
        residentes_vivos.pop(modelo_id, None)
        mod_residente.caminho_registro_modelo(pasta, modelo_id).unlink(missing_ok=True)
        return 0

    def _consultar_falso(_pasta: Path, modelo_id: str) -> dict[str, Any] | None:
        info = residentes_vivos.get(modelo_id)
        return dict(info) if info is not None else None

    def _carregar_molde_sem_visao(modelo_id: str) -> dict[str, Any]:
        from napkin import pacote

        molde = dict(pacote.carregar_molde(modelo_id))
        molde.pop("visao", None)
        molde["argv"] = [a for a in molde["argv"] if "{visao}" not in a and not a.startswith("imagem_linhas_max=")]
        return molde

    ger_energia = cm.GerenciadorLeasesEnergia(
        pasta_res,
        aplicador=lambda _p, w: (eventos_energia.append(("aplicar", w)) or w),
        restaurador=lambda _p: (eventos_energia.append(("restaurar", None)) or True),
        leitor_identidade_pid=_identidade_pid,
    )

    coordenador = cm.CoordenadorMultimodelo(
        pasta_dados_residente=pasta_res,
        pasta_dados_motor=pasta_motor,
        pasta_kernels=pasta_kernels,
        carregador_molde=_carregar_molde_sem_visao,
        subidor_residente=_subir_falso,
        parador_residente=_parar_falso,
        consultor_residente=_consultar_falso,
        fabrica_motor=lambda cfg, _plano, _reg: MotorReal(str(cfg), tokenizador=_TokenizadorFalso(1)),
        medidor_gpu_livre=_gpu_livre_atual,
        medidor_ram_livre=lambda: int(98.0 * cm.GIB),
        medidor_ram_total_gb=lambda: 128.0,
        gerenciador_energia=ger_energia,
    )

    roteador = coordenador.iniciar(
        ["Qwen4-35B-A3B-fast", "Mistral-5-Nano-fast"],
        modo_eco=True,
        auto_load_lru=False,
        max_modelos_carregados=2,
    )
    try:
        plano = coordenador.ultimo_plano
        assert plano is not None and len(plano.modelos) == 2
        p_qwen, p_mistral = plano.modelos
        # Em host 128 GB com 2 modelos co-residentes, ambos recebem orcamento_ram_gb=64 (4,77 GiB BOs XRT no Qwen4, mais
        # 1,1 GiB da sessão)!
        assert p_qwen.orcamento_ram_gb == 64
        assert p_qwen.bos_xrt_estimados_gib == pytest.approx(5.87)
        assert p_qwen.lote_kv_paginas is not None and p_qwen.lote_kv_paginas >= 4096
        assert p_qwen.quente_linhas is not None and 0 <= p_qwen.quente_linhas <= 16000000
        assert p_qwen.multi_residente is True
        assert p_mistral.orcamento_ram_gb == 64
        assert p_mistral.kv_cache == "fp8"
        assert p_qwen.orcamento_gpu_mb + p_mistral.orcamento_gpu_mb <= (plano.livre_gpu_pos_pesos_bytes // cm.MIB)

        # Leases refcounted (PID, FILETIME): 2 modelos eco subiram, mas o aplicador de 36 W só rodou 1 vez (0 -> 1)!
        assert eventos_energia == [("aplicar", 36)]
        assert len(ger_energia.leases_ativos()) == 2

        # Valida `ControladorTrocaModelo.openai_models` e `recusa_modelo_nao_servido` com catálogo público no disco!
        cat_troca = tmp_path / "catalogo-troca.json"
        cat_troca.write_text(
            json.dumps({
                "formato": "napkin-troca-publica-1",
                "producoes": {
                    "qwen4-35b-a3b:fast:2x131072": {
                        "familia": "qwen4-35b-a3b", "modo": "fast", "vagas": 2, "contexto": 131072,
                        "motor_dll": "/k/q4/libnapkin-engine.so", "cabe": True, "motivo": None,
                    },
                    "mistral-5-nano:fast:1x65536": {
                        "familia": "mistral-5-nano", "modo": "fast", "vagas": 1, "contexto": 65536,
                        "motor_dll": "/k/m5/libnapkin-engine.so", "cabe": True, "motivo": None,
                    },
                    "qwen3.8-flash-next:fast:1x65536": {
                        "familia": "qwen3.8-flash-next", "modo": "fast", "vagas": 1, "contexto": 65536,
                        "motor_dll": "/k/q38/libnapkin-engine.so", "cabe": True, "motivo": None,
                    },
                },
                "padroes": {
                    "qwen4-35b-a3b:fast": "qwen4-35b-a3b:fast:2x131072",
                    "mistral-5-nano:fast": "mistral-5-nano:fast:1x65536",
                    "qwen3.8-flash-next:fast": "qwen3.8-flash-next:fast:1x65536",
                },
            }),
            encoding="utf-8",
        )
        ctrl = catalogo_modelos.ControladorTrocaModelo(
            caminho_catalogo=cat_troca,
            caminho_estado=tmp_path / "troca-estado.json",
            habilitar_troca=True,
        )
        estado_rot = roteador.state()
        lista_oai = ctrl.openai_models(estado_rot)
        ativos_oai = [item for item in lista_oai if item["active"] and item["loaded"]]
        assert [item["id"] for item in ativos_oai] == ["Qwen4-35B-A3B-fast", "Mistral-5-Nano-fast"]

        # Mesmo com `catalogo-troca.json` existente, modelo catalogado não carregado é recusado quando auto_load_lru=False!
        assert catalogo_modelos.recusa_modelo_nao_servido("Qwen4-35B-A3B-fast", estado_rot, ctrl) is None
        assert catalogo_modelos.recusa_modelo_nao_servido("Mistral-5-Nano-fast", estado_rot, ctrl) is None
        recusa_q38 = catalogo_modelos.recusa_modelo_nao_servido("Qwen3.8-Flash-Next-fast", estado_rot, ctrl)
        assert recusa_q38 is not None and "not currently loaded" in recusa_q38

        # Sobe servidor HTTP real com `ControladorTrocaModelo` e testa count_tokens, 404 e depois auto_load_lru!
        registry = Registry(str(tmp_path / "m.sqlite"), automatic_writes=False)
        marca = Brand(name="NAPKIN", letter="N", storage_prefix="mk395", extension_key="x_napkin")
        servidor = create_server("127.0.0.1", 0, engine=roteador, registry=registry, switch=ctrl,
                                 brand=marca, policy=Policy.create("127.0.0.1"), quiet=True)
        fio_http = threading.Thread(target=servidor.serve_forever, daemon=True)
        fio_http.start()
        try:
            import http.client

            porta = servidor.server_address[1]

            def _req(metodo: str, rota: str, corpo: dict | None = None, cab: dict | None = None) -> tuple[int, dict]:
                con = http.client.HTTPConnection("127.0.0.1", porta, timeout=10)
                dados = json.dumps(corpo).encode() if corpo is not None else None
                con.request(metodo, rota, body=dados, headers={"Content-Type": "application/json", **(cab or {})})
                r = con.getresponse()
                txt = r.read().decode("utf-8")
                con.close()
                return r.status, json.loads(txt)

            st_v1, v1_models = _req("GET", "/v1/models")
            assert st_v1 == 200
            carregados_v1 = [m["id"] for m in v1_models["data"] if m["active"] and m["loaded"]]
            assert carregados_v1 == ["Qwen4-35B-A3B-fast", "Mistral-5-Nano-fast"]

            # 404 com auto_load_lru=False para Qwen3.8-Flash-Next-fast.
            st_404, err_404 = _req(
                "POST",
                "/v1/messages/count_tokens",
                {"model": "Qwen3.8-Flash-Next-fast", "messages": [{"role": "user", "content": "hello"}]},
            )
            assert st_404 == 404
            assert "Qwen3.8-Flash-Next-fast" in err_404["error"]["message"]

            # Toca Qwen4-35B-A3B-fast para que Mistral-5-Nano-fast vire o candidato LRU mais antigo (49,23 GiB).
            st_cnt, body_cnt = _req(
                "POST",
                "/v1/messages/count_tokens",
                {"model": "Qwen4-35B-A3B-fast", "messages": [{"role": "user", "content": "one two three four"}]},
            )
            assert (st_cnt, body_cnt["input_tokens"]) == (200, 4)

            # Liga `--auto-load-lru`: pedir Qwen3.8-Flash-Next-fast (63,24 GiB) evicta Mistral-5-Nano-fast (in_flight==0),
            # mantém o lease eco ativo (transição 2 -> 1 -> 2 sem restaurar 36 W!) e carrega Qwen3.8-Flash-Next-fast!
            roteador.set_auto_load_lru(True)
            st_hot, body_hot = _req(
                "POST",
                "/v1/messages/count_tokens",
                {"model": "Qwen3.8-Flash-Next-fast", "messages": [{"role": "user", "content": "hot loaded model"}]},
            )
            assert (st_hot, body_hot["input_tokens"]) == (200, 3)
            assert roteador.loaded_models == ["Qwen4-35B-A3B-fast", "Qwen3.8-Flash-Next-fast"]
            assert "mistral-5-nano" not in residentes_vivos
            assert "qwen3.8-flash-next" in residentes_vivos
            # Nenhum `restaurar` foi disparado durante a evicção LRU porque o lease eco de Qwen4 permaneceu vivo!
            assert ("restaurar", None) not in eventos_energia
            assert len(ger_energia.leases_ativos()) == 2
        finally:
            servidor.shutdown()
            servidor.server_close()
            registry.close()
    finally:
        coordenador.encerrar(parar_residentes=True)

    # Após encerrar todos os residentes, o último lease eco caiu (2 -> 1 -> 0) e restaurou o limite de potência!
    assert ("restaurar", None) in eventos_energia
    assert ger_energia.leases_ativos() == []


def test_arbitro_npu_multiprocesso_cpp_compila_e_serializa_m8b_entre_processos(tmp_path: Path) -> None:
    """Compila `arbitro_npu_multiprocesso.h` com `-Wall -Wextra -Werror` e valida serialização multiprocesso `M8B >= 2048`."""
    compilador = shutil.which("g++") or shutil.which("clang++")
    assert compilador is not None, "C++ compiler required to validate arbitro_npu_multiprocesso.h"

    header = _RAIZ_NAPKIN / "kernels" / "native" / "gfx1151" / "npu_e3" / "arbitro_npu_multiprocesso.h"
    assert header.is_file()
    fonte = tmp_path / "prova_arbitro_npu.cpp"
    binario = tmp_path / "prova_arbitro_npu"
    lock_arq = tmp_path / "mk395-npu-prefill-test.lock"

    fonte.write_text(
        f"""
#include "{header}"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <thread>

int main(int argc, char** argv) {{
    using Mapa = std::map<std::string, uint32_t>;
    const auto qos_single = cadeia_NPU_E3::selecionar_qos_hw_context_E3<Mapa>(false);
    const auto qos_multi = cadeia_NPU_E3::selecionar_qos_hw_context_E3<Mapa>(true);
    if (qos_single.size() != 1u || qos_single.at("gops") != 50000u || !qos_multi.empty()) {{
        return 2;
    }}
    const char* caminho = (argc > 1) ? argv[1] : "/tmp/mk395-npu-prefill.lock";
    const int modo = (argc > 2) ? std::atoi(argv[2]) : 0;
    const int hold_ms = (argc > 3) ? std::atoi(argv[3]) : 120;

    cadeia_NPU_E3::ArbitroNPUMultiprocesso arb(caminho);
    if (modo == 0) {{
        // Decode / passo curto (< 2048 tokens) NUNCA bloqueia mesmo com multi_residente=true!
        cadeia_NPU_E3::GuardaPrefillNPUMultiprocesso g_curto(true, 128u, arb, 50u);
        if (g_curto.ativa() || arb.fatias_adquiridas() != 0ull) return 3;
        return 0;
    }}
    if (modo == 2) {{
        cadeia_NPU_E3::ArbitroNPUMultiprocesso padrao;
        std::printf("%s\\n", padrao.caminho_posix().c_str());
        return 0;
    }}
    cadeia_NPU_E3::GuardaPrefillNPUMultiprocesso g_m8b(true, 2048u, arb, 5000u);
    if (!g_m8b.ativa()) return 4;
    std::printf("ENTER\\n");
    std::fflush(stdout);
    std::this_thread::sleep_for(std::chrono::milliseconds(hold_ms));
    std::printf("EXIT\\n");
    std::fflush(stdout);
    return 0;
}}
""",
        encoding="utf-8",
    )

    subprocess.run(
        [compilador, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(fonte), "-o", str(binario), "-pthread"],
        check=True,
    )

    # 1) Passo curto / decode (< 2048) + QoS check retornam 0 imediatamente.
    subprocess.run([str(binario), str(lock_arq), "0"], check=True)

    # 2) Dois processos independentes pedindo M8B=2048 simultaneamente: P2 espera P1 soltar o flock e decode passa livre!
    p1 = subprocess.Popen(
        [str(binario), str(lock_arq), "1", "180"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert p1.stdout is not None
    assert p1.stdout.readline().strip() == "ENTER"
    t_inicio_p2 = time.monotonic()
    p2 = subprocess.Popen(
        [str(binario), str(lock_arq), "1", "20"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    # Enquanto P1 segura o prefill NPU, um passo de decode (< 2048 tokens) em outro processo NÃO bloqueia!
    t_dec = time.monotonic()
    subprocess.run([str(binario), str(lock_arq), "0"], check=True)
    assert time.monotonic() - t_dec < 0.08

    out1, _ = p1.communicate(timeout=5.0)
    out2, _ = p2.communicate(timeout=5.0)
    duracao_p2 = time.monotonic() - t_inicio_p2
    assert p1.returncode == 0 and "EXIT" in out1
    assert p2.returncode == 0 and "ENTER" in out2 and "EXIT" in out2
    assert duracao_p2 >= 0.14

    # 3) A45: caminho padrão da trava POSIX é único no host e não diverge entre sessões com/sem XDG_RUNTIME_DIR ou NAPKIN_RUNTIME_DIR!
    env_a = {k: v for k, v in os.environ.items() if k != "NAPKIN_NPU_PREFILL_LOCK_PATH"}
    env_a["XDG_RUNTIME_DIR"] = str(tmp_path / "xdg_a")
    env_a["NAPKIN_RUNTIME_DIR"] = str(tmp_path / "rt_a")
    env_b = {k: v for k, v in os.environ.items() if k not in ("NAPKIN_NPU_PREFILL_LOCK_PATH", "XDG_RUNTIME_DIR", "NAPKIN_RUNTIME_DIR")}
    cam_a = subprocess.run([str(binario), "", "2"], env=env_a, capture_output=True, text=True, check=True).stdout.strip()
    cam_b = subprocess.run([str(binario), "", "2"], env=env_b, capture_output=True, text=True, check=True).stdout.strip()
    assert cam_a == cam_b
    assert cam_a in ("/sys/class/accel/accel0/device/uevent", "/tmp/mk395-npu-prefill.lock")
