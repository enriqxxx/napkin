"""Testes unitários em CPU pura da integração completa do NAPKIN com o Lemonade SDK (`lemonade-sdk/lemonade`).

Responsabilidades:
- validar a resolução determinística de todos os identificadores e apelidos do Lemonade (`server_models.json`,
  `user_models.json` com e sem prefixo `user.`, checkpoints Hugging Face e modos `-fast`) na CLI e no
  `CoordenadorMultimodelo`;
- validar `--stop-resident-on-exit` e `--lemonade` em `napkin serve`, `napkin.server.__main__` e
  `CoordenadorMultimodelo.encerrar(parar_residentes=True)` (retorno normal, exceção e `SIGTERM`), garantindo liberação
  integral dos residentes e preservação do comportamento padrão quando a flag não é passada;
- validar `--auto-pull` quando pesos/pacotes faltam e quando já estão prontos em disco;
- validar o contrato JSON determinístico de `napkin doctor --json` (com e sem Modo de Memória Unificado ativo);
- validar `napkin lemonade models-json`, `napkin lemonade install-user-models` (preservação de modelos do usuário e
  recusa de JSON corrompido), `napkin lemonade status --json` e a paridade com os artefatos upstream em
  `integrations/lemonade/`;
- validar os achados `A7` (recusa de subida e `encerrar_para_atualizacao` preservando residentes), `A8` (bloqueio de
  descarga de `fora` com outro servidor HTTP ativo), `A9` (preservação de `--stop-resident-on-exit`, `--lemonade` e
  `--auto-pull` em `registrar_servidor` e `_escolhas`), `A11` (`SIGTERM` ignorado durante a limpeza e restaurado ao
  fim) e `A13` (nomes canônicos de `executar_conferencias_doctor` em exceções e `unified_memory_ok == False`);
- validar os achados da conferência HTTP `A4` (preservação de texto `<atem:` em `to=user`/`to=commentary` sem `tools`
  ou com prosa posterior e sinalização de defeito sob política estrita), `A5` (validação antecipada e estrita de
  `modelo_alvo` sem `compartilhado.json` nem `parar_residente(..., modelo_id=None)`), `A6` (propagação fail-loud de
  falha de `parar_residente` em `stderr` e código não-zero), `A7` (respostas diretas do Glimmer 1.5 sem `to=self`
  isentas de `thinking_budget`) e `A9` (`SIG_IGN` em `SIGTERM` e `SIGINT` durante a limpeza com restauração integral).

@package tests.test_lemonade
@llmdoc Executa 100% em CPU pura com dependências injetadas/mockadas, sem tocar GPU, NPU, rede ou processos externos.
        Compatível tanto com `pytest` quanto com `python -m unittest tests.test_lemonade` (via `load_tests`).
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import re
import signal
import sys
import tempfile
from typing import Any, NamedTuple
import unittest

_RAIZ_NAPKIN = Path(__file__).resolve().parents[1]
if str(_RAIZ_NAPKIN) not in sys.path:
    sys.path.insert(0, str(_RAIZ_NAPKIN))
try:
    _TEM_ROUTER_HTTP = importlib.util.find_spec("llm_http_server.core.router_engine") is not None
except ModuleNotFoundError:
    _TEM_ROUTER_HTTP = False
if not _TEM_ROUTER_HTTP:
    _REPO_HTTP = _RAIZ_NAPKIN.parent / "llm-http-server"
    if _REPO_HTTP.is_dir() and str(_REPO_HTTP) not in sys.path:
        sys.path.insert(0, str(_REPO_HTTP))
        for _mod_http in [m for m in sys.modules if m == "llm_http_server" or m.startswith("llm_http_server.")]:
            sys.modules.pop(_mod_http, None)

from llm_http_server.contract import Capabilities
from llm_http_server.mock import SimulatedEngine

try:
    import pytest  # type: ignore[import-not-found]
except ModuleNotFoundError:  # pragma: no cover - fallback para ambientes `.venv` sem pytest instalado
    class _ModuloPytestFallback:
        """Substituto mínimo de `pytest.raises` baseado na biblioteca padrão para execução via `python -m unittest`.

        @llmdoc Fornece `raises(tipo, match=...)` e anotações `MonkeyPatch`/`CaptureFixture` quando `pytest` não existe.
        """

        MonkeyPatch = Any
        CaptureFixture = Any

        @staticmethod
        @contextlib.contextmanager
        def raises(tipo_esperado: type[BaseException], match: str | None = None):
            """Verifica que o bloco levanta `tipo_esperado` (e casa `match`, quando informado).

            @param tipo_esperado Classe de exceção esperada.
            @param match Expressão regular opcional verificada contra `str(erro)`.
            @return Any Gerenciador de contexto.
            @llmdoc Falha com `AssertionError` caso a exceção não ocorra ou a mensagem não case.
            """
            try:
                yield
            except tipo_esperado as erro:
                if match is not None and re.search(match, str(erro)) is None:
                    raise AssertionError(f"mensagem {str(erro)!r} nao casa com {match!r}") from erro
                return
            raise AssertionError(f"excecao esperada {tipo_esperado.__name__} nao foi levantada")

    pytest = _ModuloPytestFallback()  # type: ignore[assignment]

from napkin import cli
from napkin import coordenador_multimodelo as coord_mod
from napkin import estado_atualizacao as est_mod
from napkin import lemonade as lem_mod
from napkin import memoria_unificada as mem_mod
from napkin.server import __main__ as srv_main


def _registro_residente_falso(pasta: Path, modelo_id: str, gdn_modo: int) -> dict[str, Any]:
    """Cria em `pasta` um registro sintético de residente para testes determinísticos de `CoordenadorMultimodelo`.

    @param pasta Pasta temporária `dados/residente`.
    @param modelo_id Identificador base do modelo no catálogo.
    @param gdn_modo Modo `gdn_mxfp4` ativo (`0` ou `fast_mode`).
    @return dict[str, Any] Conteúdo do registro gravado.
    @llmdoc Preenche `identidade_servidor_controle`, `contrato_carga` e `estado.pronto.livre_GPU` para dimensionamento em CPU.
    """
    pasta.mkdir(parents=True, exist_ok=True)
    pesos_dir = pasta.parent / "weights" / modelo_id
    pesos_dir.mkdir(parents=True, exist_ok=True)
    kernels_dir = pasta.parent / "kernels" / modelo_id
    kernels_dir.mkdir(parents=True, exist_ok=True)
    dll_motor = kernels_dir / cli.NOME_DLL_MOTOR
    dll_motor.write_bytes(b"fake-dll")
    exe_res = kernels_dir / cli.NOME_EXECUTAVEL_RESIDENTE
    exe_res.write_bytes(b"fake-resident")
    dados: dict[str, Any] = {
        "modelo": modelo_id,
        "controle": f"napkin-test-{modelo_id}",
        "motor_dll": str(dll_motor),
        "residente_exe": str(exe_res),
        "identidade_servidor_controle": {"PID": 42000 + abs(hash(modelo_id)) % 1000, "criacao_FILETIME": 123456789},
        "contrato_carga": {"pesos": str(pesos_dir), "contexto": "1048576"},
        "modo_eco": False,
        "sem_npu": True,
        "estado": {
            "manter_vivo": True,
            "mxfp4_delta_e8m0": True,
            "gdn_mxfp4_modo": gdn_modo,
            "npu_xrt_disponivel": False,
            "pronto": {"livre_GPU": 90 * (1 << 30)},
        },
    }
    arq = pasta / f"{modelo_id}.json"
    arq.write_text(json.dumps(dados), encoding="utf-8")
    return dados


def test_traduzir_identificador_lemonade_todos_modelos() -> None:
    """Confere a tradução exata de todos os aliases Lemonade, entradas `user.NAPKIN-*`, checkpoints HF e sufixo `-fast`.

    @return None
    @llmdoc Garante cobertura dos 4 modelos híbridos de `models/catalog.json` e retorno `None` para nomes desconhecidos.
    """
    casos = {
        "Qwen4-35B-A3B-NAPKIN": "qwen4-35b-a3b",
        "qwen4-35b-a3b-napkin": "qwen4-35b-a3b",
        "user.NAPKIN-Qwen4-35B-A3B": "qwen4-35b-a3b",
        "NAPKIN-Qwen4-35B-A3B": "qwen4-35b-a3b",
        "amd/Qwen4-35B-A3B-Quark-MXFP4": "qwen4-35b-a3b",
        "Qwen3.8-Flash-Next-NAPKIN": "qwen3.8-flash-next",
        "user.NAPKIN-Qwen3.8-Flash-Next": "qwen3.8-flash-next",
        "amd/Qwen3.8-Flash-Next-Quark-MXFP4-PLEFP8": "qwen3.8-flash-next",
        "Mistral-5-Nano-NAPKIN": "mistral-5-nano",
        "user.NAPKIN-Mistral-5-Nano": "mistral-5-nano",
        "mistralai/NemoChonk-Nano-95B-A7B-Preview": "mistral-5-nano",
        "Muse-Glimmer-1.5-30B-INT4-NAPKIN": "muse-glimmer-1.5",
        "user.NAPKIN-Muse-Glimmer-1.5-30B-INT4": "muse-glimmer-1.5",
        "NAPKIN-Muse-Glimmer-1.5-30B-INT4": "muse-glimmer-1.5",
        "meta-models/Muse-Glimmer-1.5-30B-INT4": "muse-glimmer-1.5",
        "Qwen4-35B-A3B-NAPKIN-fast": "Qwen4-35B-A3B-fast",
        "user.NAPKIN-Mistral-5-Nano-fast": "Mistral-5-Nano-fast",
    }
    for entrada, esperado in casos.items():
        assert lem_mod.traduzir_identificador_lemonade(entrada) == esperado
    assert lem_mod.traduzir_identificador_lemonade("unknown-nonexistent-model") is None
    assert lem_mod.traduzir_identificador_lemonade("") is None


def test_normalizar_especificacao_e_encerrar_coordenador_lemonade(tmp_path: Path) -> None:
    """Valida que `CoordenadorMultimodelo` aceita aliases Lemonade, registra aliases HTTP e para residentes quando pedido.

    @param tmp_path Diretório temporário do pytest.
    @return None
    @llmdoc Compara `encerrar(parar_residentes=False)` (mantém residente vivo) contra `encerrar(parar_residentes=True)`
            (encerra todos os residentes ativos e presos e solta travas).
    """
    espec_q4 = coord_mod.normalizar_especificacao_modelo("Qwen4-35B-A3B-NAPKIN")
    assert espec_q4.modelo_id == "qwen4-35b-a3b"
    assert espec_q4.api_id == "Qwen4-35B-A3B-fast"
    assert espec_q4.rapido is True

    espec_g15 = coord_mod.normalizar_especificacao_modelo("user.NAPKIN-Muse-Glimmer-1.5-30B-INT4")
    assert espec_g15.modelo_id == "muse-glimmer-1.5"
    assert espec_g15.api_id == "Muse-Glimmer-1.5-30B-fast"

    pasta_res = tmp_path / "dados" / "residente"
    pasta_mot = tmp_path / "dados" / "motor"
    pasta_ker = tmp_path / "kernels"
    pasta_pes = tmp_path / "weights"

    vivos: dict[str, dict[str, Any]] = {}
    parados: list[str] = []

    def _subir(espec: coord_mod.EspecificacaoModeloPedido, pasta: Path) -> dict[str, Any]:
        reg = _registro_residente_falso(pasta, espec.modelo_id, espec.gdn_mxfp4)
        vivos[espec.modelo_id] = reg
        return reg

    def _consultar(_pasta: Path, modelo_id: str) -> dict[str, Any] | None:
        return vivos.get(modelo_id)

    def _parar(_pasta: Path, modelo_id: str) -> int:
        parados.append(modelo_id)
        vivos.pop(modelo_id, None)
        return 0

    def _criar_motor_falso(_cfg: Path, plano: coord_mod.PlanoModeloCoResidente, _reg: dict[str, Any]) -> SimulatedEngine:
        return SimulatedEngine(
            capabilities=Capabilities(slots=plano.vagas, max_context=plano.contexto),
            model=plano.api_id,
        )

    def _carregar_molde_sem_visao(modelo_id: str) -> dict[str, Any]:
        from napkin import pacote

        molde = dict(pacote.carregar_molde(modelo_id))
        molde.pop("visao", None)
        molde["argv"] = [a for a in molde["argv"] if "{visao}" not in a and not a.startswith("imagem_linhas_max=")]
        return molde

    def _criar_coordenador() -> coord_mod.CoordenadorMultimodelo:
        return coord_mod.CoordenadorMultimodelo(
            pasta_dados_residente=pasta_res,
            pasta_dados_motor=pasta_mot,
            pasta_kernels=pasta_ker,
            pasta_pesos=pasta_pes,
            carregador_molde=_carregar_molde_sem_visao,
            subidor_residente=_subir,
            parador_residente=_parar,
            consultor_residente=_consultar,
            fabrica_motor=_criar_motor_falso,
            medidor_memoria_livre=lambda: coord_mod.MemoriaLivre(90 << 30, 100 << 30, 80 << 30),
            medidor_ram_total_gb=lambda: 128.0,
            validador_instalacao=lambda _esp: None,
        )

    # 1) Modo padrão (parar_residentes=False): residente continua vivo após encerrar HTTP.
    coord_padrao = _criar_coordenador()
    roteador = coord_padrao.iniciar(["Qwen4-35B-A3B-NAPKIN"], no_npu=True)
    aliases_registrados = coord_padrao._aliases_catalogo(list(coord_padrao._planos_ativos.values()))
    assert aliases_registrados["qwen4-35b-a3b-napkin"] == "Qwen4-35B-A3B-fast"
    assert aliases_registrados["user.napkin-qwen4-35b-a3b"] == "Qwen4-35B-A3B-fast"
    assert "Qwen4-35B-A3B-fast" in roteador.loaded_queues()
    coord_padrao.encerrar(parar_residentes=False)
    assert parados == []
    assert "qwen4-35b-a3b" in vivos

    # 2) Modo Lemonade / --stop-resident-on-exit (parar_residentes=True): para todos os residentes e motores presos.
    coord_lem = _criar_coordenador()
    coord_lem.iniciar(["Qwen4-35B-A3B-NAPKIN", "Muse-Glimmer-1.5-30B-INT4-NAPKIN"], no_npu=True)

    class _MotorPresoFalso:
        """Simula um motor anterior com trava retida aguardando término do residente."""

        def __init__(self) -> None:
            """Inicializa estado da trava simulada."""
            self.trava_solta = False

        def soltar_trava_residente_parado(self) -> None:
            """Registra liberação da trava após parada do residente."""
            self.trava_solta = True

    preso = _MotorPresoFalso()
    coord_lem._motores_presos["mistral-5-nano"] = preso  # type: ignore[assignment]
    coord_lem.encerrar(parar_residentes=True)

    assert set(parados) == {"qwen4-35b-a3b", "muse-glimmer-1.5", "mistral-5-nano"}
    assert vivos == {}
    assert preso.trava_solta is True


def test_cli_serve_lemonade_e_stop_resident_on_exit_ciclo_completo(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verifica `napkin serve --lemonade` e `--stop-resident-on-exit` em saída normal, exceção e sinal `SIGTERM`.

    @param monkeypatch Fixture de monkeypatch do pytest.
    @param tmp_path Diretório temporário do pytest.
    @return None
    @llmdoc Confirma também que residente órfão de outro modelo é descarregado automaticamente no modo `--lemonade`,
            enquanto `napkin serve` padrão preserva `parar_residentes=False`.
    """
    parser = cli.montar_argumentos()
    args_lem = parser.parse_args(
        ["serve", "Qwen4-35B-A3B-NAPKIN", "--lemonade", "--port", "18999", "--context", "131072", "--auto-pull"]
    )
    assert args_lem.lemonade is True
    assert args_lem.auto_pull is True
    assert args_lem.endereco == "127.0.0.1"
    assert args_lem.porta == 18999
    assert args_lem.contexto == 131072

    monkeypatch.setattr(cli, "RAIZ", tmp_path)
    monkeypatch.setattr(cli, "PASTA_DADOS_RESIDENTE", tmp_path / "residente")
    monkeypatch.setattr(cli, "PASTA_DADOS_MOTOR", tmp_path / "motor")
    monkeypatch.setattr(cli, "exigir_pacote_servidor", lambda: None)
    monkeypatch.setattr(mem_mod, "exigir_modo_memoria_unificada", lambda comando="napkin": None)
    monkeypatch.setattr(cli.variantes, "escrever_variantes", lambda: tmp_path / "variantes.json")

    auto_pulls: list[list[str]] = []
    monkeypatch.setattr(lem_mod, "garantir_modelos_auto_pull", lambda mods: auto_pulls.append(list(mods)) or [])

    import napkin.residente as mod_res

    paradas_residente: list[tuple[Path, str | None]] = []
    monkeypatch.setattr(mod_res, "consultar_residentes_vivos", lambda _p: {"mistral-5-nano": {"modelo": "mistral-5-nano"}})
    monkeypatch.setattr(
        mod_res,
        "parar_residente",
        lambda pasta, modelo_id=None, **kw: paradas_residente.append((pasta, modelo_id)) or 0,
    )

    encerramentos_coord: list[bool] = []

    class _RoteadorFalso:
        """Dublê leve do `MultiEngineRouter` para testar `_servir_modelos` sem subir sockets reais."""

        def stop_loads(self) -> bool:
            """Aceita bloqueio de novas cargas."""
            return True

    class _CoordenadorFalso:
        """Dublê leve de `CoordenadorMultimodelo` que grava chamadas a `iniciar` e `encerrar`."""

        def __init__(self, **_kwargs: Any) -> None:
            """Inicializa o dublê."""
            self.modelos_iniciados: list[str] = []

        def iniciar(self, modelos: list[str], **_kwargs: Any) -> _RoteadorFalso:
            """Registra os modelos recebidos."""
            self.modelos_iniciados = list(modelos)
            return _RoteadorFalso()

        def perfis_catalogo(self, _cache: bool = False) -> dict[str, Any]:
            """Devolve mapa vazio de perfis."""
            return {}

        def receitas(self) -> list[tuple[str, list[str]]]:
            """Devolve lista vazia de receitas."""
            return []

        def encerrar(self, *, parar_residentes: bool = False) -> None:
            """Grava o valor de `parar_residentes` recebido no `finally`."""
            encerramentos_coord.append(parar_residentes)

    monkeypatch.setattr(coord_mod, "CoordenadorMultimodelo", _CoordenadorFalso)

    import llm_http_server.app as app_http

    # Caso A: retorno normal com --lemonade -> descarrega órfão antes e para residentes ativos pelo coordenador.
    monkeypatch.setattr(app_http, "run", lambda _comp, _opts: 0)
    codigo = cli.serve(args_lem)
    assert codigo == 0
    assert auto_pulls == [["Qwen4-35B-A3B-NAPKIN"]]
    assert encerramentos_coord == [True]
    assert paradas_residente == [(tmp_path / "residente", "mistral-5-nano")]

    # Caso B: SIGTERM recebido antes do bind do controle HTTP -> retorna 0 e executa limpeza pelo coordenador no finally.
    encerramentos_coord.clear()
    paradas_residente.clear()
    monkeypatch.setattr(mod_res, "consultar_residentes_vivos", lambda _p: {})

    def _run_dispara_sigterm(_comp: Any, _opts: Any) -> int:
        """Simula entrega de `SIGTERM` ao tratador instalado antes do bind HTTP.

        @param _comp Composição HTTP ignorada.
        @param _opts Opções HTTP ignoradas.
        @return int `0`.
        @llmdoc Invoca diretamente o handler registrado em `signal.SIGTERM`.
        """
        tratador = signal.getsignal(signal.SIGTERM)
        assert callable(tratador)
        tratador(signal.SIGTERM, None)
        return 0

    monkeypatch.setattr(app_http, "run", _run_dispara_sigterm)
    args_stop = parser.parse_args(["serve", "qwen4-35b-a3b", "--stop-resident-on-exit"])
    assert cli.serve(args_stop) == 0
    assert encerramentos_coord == [True]
    assert paradas_residente == []

    # Caso C: exceção em run() com --stop-resident-on-exit -> finally descarrega os residentes do coordenador.
    encerramentos_coord.clear()
    paradas_residente.clear()

    def _run_explode(_comp: Any, _opts: Any) -> int:
        """Simula falha inesperada dentro de `llm_http_server.app.run`.

        @param _comp Composição HTTP ignorada.
        @param _opts Opções HTTP ignoradas.
        @return int Nunca retorna.
        @llmdoc Levanta `RuntimeError` para exercitar o bloco `finally` de `_servir_modelos`.
        """
        raise RuntimeError("simulated server crash")

    monkeypatch.setattr(app_http, "run", _run_explode)
    args_crash = parser.parse_args(["serve", "Qwen4-35B-A3B-NAPKIN", "--stop-resident-on-exit"])
    with pytest.raises(RuntimeError, match="simulated server crash"):
        cli.serve(args_crash)
    assert encerramentos_coord == [True]
    assert paradas_residente == []

    # Caso D: sem --lemonade e sem --stop-resident-on-exit -> mantém residentes vivos (parar_residentes=False).
    encerramentos_coord.clear()
    paradas_residente.clear()
    monkeypatch.setattr(app_http, "run", lambda _comp, _opts: 0)
    args_normal = parser.parse_args(["serve", "qwen4-35b-a3b"])
    assert cli.serve(args_normal) == 0
    assert encerramentos_coord == [False]
    assert paradas_residente == []


def test_server_main_stop_resident_on_exit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Confirma que `python -m napkin.server --stop-resident-on-exit` exige modelo identificável e para só ele.

    @param monkeypatch Fixture de monkeypatch do pytest.
    @param tmp_path Diretório temporário do pytest.
    @return None
    @llmdoc Valida que configuração vazia/ambígua (`{}`) falha na largada com `SystemExit` antes de abrir o motor e
            jamais chama `parar_residente(..., modelo_id=None)`, enquanto configuração com `manifesto_referencia`
            encerra exclusivamente o `modelo_id` resolvido na abertura.
    """
    fechados: list[bool] = []
    parados: list[tuple[Path, str | None]] = []

    class _MotorSimples:
        """Motor mínimo que registra `shut_down()`.

        @llmdoc Dublê de `Engine` sem GPU para testar o ciclo de vida de `napkin.server.__main__.principal`.
        """

        def shut_down(self) -> None:
            """Registra desligamento.

            @return None
            @llmdoc Acrescenta marcador em `fechados`.
            """
            fechados.append(True)

    monkeypatch.setattr(srv_main, "criar_motor", lambda *_a, **_kw: _MotorSimples())
    monkeypatch.setattr(srv_main, "run", lambda _comp, _opts: 0)
    monkeypatch.setattr(
        srv_main.modulo_residente,
        "parar_residente",
        lambda p, modelo_id=None: parados.append((p, modelo_id)) or 0,
    )

    cfg = tmp_path / "engine.json"
    cfg.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="--stop-resident-on-exit requires --engine-config"):
        srv_main.principal(["--engine-config", str(cfg), "--stop-resident-on-exit"])
    assert fechados == []
    assert parados == []

    manifesto = tmp_path / "qwen4-manifest.json"
    manifesto.write_text(json.dumps({"modelo": "qwen4-35b-a3b"}), encoding="utf-8")
    cfg_modelo = tmp_path / "engine-qwen4.json"
    cfg_modelo.write_text(
        json.dumps({"manifesto_referencia": str(manifesto), "compartilhado": str(tmp_path / "compartilhado.json")}),
        encoding="utf-8",
    )
    assert srv_main.principal(["--engine-config", str(cfg_modelo), "--stop-resident-on-exit"]) == 0
    assert fechados == [True]
    assert len(parados) == 1
    assert parados[0][1] == "qwen4-35b-a3b"


def test_auto_pull_baixa_somente_quando_ausente(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verifica que `garantir_modelos_auto_pull` baixa pesos ausentes e não rebaixa modelos já prontos.

    @param monkeypatch Fixture de monkeypatch do pytest.
    @param tmp_path Diretório temporário do pytest.
    @return None
    @llmdoc Exercita os dois ramos: modelo ausente acionando `executor_pull` e modelo pronto sendo ignorado.
    """
    pulls_chamados: list[str] = []

    monkeypatch.setattr(cli, "pesos_prontos", lambda pasta, _mod: pasta.name == "muse-glimmer-1.5")
    monkeypatch.setattr(cli, "_visao_pendente_no_pull", lambda _p, _m: False)
    monkeypatch.setattr(cli, "_dflash2_pendente_no_pull", lambda _p, _m: False)
    monkeypatch.setattr(
        lem_mod,
        "_modelo_pronto_para_servir",
        lambda mod, _rp, _rk: mod["id"] == "muse-glimmer-1.5",
    )

    acionados = lem_mod.garantir_modelos_auto_pull(
        ["Qwen4-35B-A3B-NAPKIN", "Muse-Glimmer-1.5-30B-INT4-NAPKIN"],
        raiz_pesos=tmp_path / "weights",
        pasta_kernels=tmp_path / "kernels",
        executor_pull=lambda mid: pulls_chamados.append(mid) or 0,
    )
    assert acionados == ["qwen4-35b-a3b"]
    assert pulls_chamados == ["qwen4-35b-a3b"]


def test_doctor_json_modo_unificado_ativo_e_inativo(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Valida o esquema JSON e os códigos de saída de `napkin doctor --json` nos estados pronto e bloqueado.

    @param monkeypatch Fixture de monkeypatch do pytest.
    @param capsys Captura de `stdout`/`stderr` do pytest.
    @param tmp_path Diretório temporário do pytest.
    @return None
    @llmdoc Garante todas as chaves contratuais (`ok`, `platform`, `unified_memory_ok`, `uma_gib`, `rocm_ok`, `npu_ok`,
            `models_ready`, `remediation`).
    """
    diag_ok = mem_mod.DiagnosticoMemoriaUnificada(
        ativo=True,
        plataforma="windows",
        uma_dedicada_gb=2.0,
        ram_fisica_gb=128.0,
        orcamento_compartilhado_gb=113.4,
        orcamento_unificado_gb=115.4,
    )
    monkeypatch.setattr(mem_mod, "avaliar_modo_memoria_unificada", lambda **_kw: diag_ok)
    monkeypatch.setattr(
        cli,
        "executar_conferencias_doctor",
        lambda weights_root=None, modelo_pedido=None: [
            cli.Resultado("Windows", "ok", "Windows 11 build 26100"),
            cli.Resultado("GPU", "ok", "AMD Radeon 8060S, driver 32.0.32029.2010"),
            cli.Resultado("NPU", "ok", "driver 32.0.20102.4480, XRT present"),
            cli.Resultado("Memory", "ok", "Unified Host Mode (UMA 2.0 GB, 115 GB unified pool of 128 GB RAM)"),
            cli.Resultado("Power", "ok", "High performance plan"),
            cli.Resultado("Page file", "ok", "64 GB"),
            cli.Resultado("Disk", "ok", "500 GB free"),
            cli.Resultado("Python/ROCm", "ok", "Python 3.12.8, ROCm 10.3"),
            cli.Resultado("Build tools", "warn", "missing (only needed for 'napkin build')"),
        ],
    )
    monkeypatch.setattr(cli, "pesos_prontos", lambda pasta, _m: pasta.name == "qwen4-35b-a3b")
    monkeypatch.setattr(lem_mod, "_modelo_pronto_para_servir", lambda mod, _rp, _rk: mod["id"] == "qwen4-35b-a3b")

    args_ok = cli.montar_argumentos().parse_args(["doctor", "--json", "--weights-root", str(tmp_path)])
    assert cli.doctor(args_ok) == 0
    payload_ok = json.loads(capsys.readouterr().out)
    assert payload_ok["ok"] is True
    assert payload_ok["platform"] == "windows"
    assert payload_ok["unified_memory_ok"] is True
    assert payload_ok["uma_gib"] == 2.0
    assert payload_ok["rocm_ok"] is True
    assert payload_ok["npu_ok"] is True
    assert payload_ok["models_ready"] == ["qwen4-35b-a3b"]
    assert payload_ok["remediation"] == ""

    # Cenário sem Unified Host Memory Mode (UMA = 0.5 GiB, WDDM 50% padrão):
    diag_falha = mem_mod.DiagnosticoMemoriaUnificada(
        ativo=False,
        plataforma="windows",
        uma_dedicada_gb=0.5,
        ram_fisica_gb=128.0,
        orcamento_compartilhado_gb=63.75,
        orcamento_unificado_gb=64.25,
        motivo_recusa="Unified Host Memory Mode is not active: static GPU carveout is 0.5 GB",
        correcao=r"Required setup: (1) run installer\install.ps1 -ConfigureMemoryOnly; (2) reboot Windows once.",
    )
    monkeypatch.setattr(mem_mod, "avaliar_modo_memoria_unificada", lambda **_kw: diag_falha)
    monkeypatch.setattr(
        cli,
        "executar_conferencias_doctor",
        lambda weights_root=None, modelo_pedido=None: [
            cli.Resultado("Windows", "ok", "Windows 11 build 26100"),
            cli.Resultado("GPU", "ok", "AMD Radeon 8060S"),
            cli.Resultado("NPU", "fail", "NPU unavailable", "Install the AMD NPU driver."),
            cli.Resultado("Memory", "fail", diag_falha.motivo_recusa, diag_falha.correcao),
            cli.Resultado("Python/ROCm", "ok", "Python 3.12.8, ROCm 10.3"),
        ],
    )
    assert cli.doctor(args_ok) == 1
    payload_falha = json.loads(capsys.readouterr().out)
    assert payload_falha["ok"] is False
    assert payload_falha["unified_memory_ok"] is False
    assert payload_falha["uma_gib"] == 0.5
    assert payload_falha["npu_ok"] is False
    assert "ConfigureMemoryOnly" in payload_falha["remediation"]


def test_lemonade_models_json_e_paridade_upstream(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Confere `napkin lemonade models-json` contra `models/catalog.json` e `integrations/lemonade/`.

    @param capsys Captura de `stdout`/`stderr` do pytest.
    @param tmp_path Diretório temporário do pytest.
    @return None
    @llmdoc Garante que `integrations/lemonade/server_models.napkin.json` nunca diverja do gerador da CLI e que os
            arquivos C++ upstream existam e estejam completos.
    """
    parser = cli.montar_argumentos()
    args_stdout = parser.parse_args(["lemonade", "models-json"])
    assert args_stdout.funcao(args_stdout) == 0
    manifesto = json.loads(capsys.readouterr().out)

    esperados = {
        "Qwen4-35B-A3B-NAPKIN": ("amd/Qwen4-35B-A3B-Quark-MXFP4", 42.0),
        "Qwen3.8-Flash-Next-NAPKIN": ("amd/Qwen3.8-Flash-Next-Quark-MXFP4-PLEFP8", 123.0),
        "Mistral-5-Nano-NAPKIN": ("mistralai/NemoChonk-Nano-95B-A7B-Preview", 65.0),
        "Muse-Glimmer-1.5-30B-INT4-NAPKIN": ("meta-models/Muse-Glimmer-1.5-30B-INT4", 18.0),
    }
    assert set(manifesto.keys()) == set(esperados.keys())
    for nome_lem, (ckpt_esperado, tam_esperado) in esperados.items():
        item = manifesto[nome_lem]
        assert item["checkpoint"] == ckpt_esperado
        assert item["recipe"] == "napkin"
        assert item["suggested"] is True
        assert item["labels"] == ["hot", "hybrid", "vision", "reasoning", "tool-calling"]
        assert item["size"] == tam_esperado

    arq_saida = tmp_path / "gerado.json"
    args_arq = parser.parse_args(["lemonade", "models-json", "--output", str(arq_saida)])
    assert args_arq.funcao(args_arq) == 0
    capsys.readouterr()
    assert json.loads(arq_saida.read_text(encoding="utf-8")) == manifesto

    pasta_integracao = cli.RAIZ / "integrations" / "lemonade"
    arq_upstream_models = pasta_integracao / "server_models.napkin.json"
    arq_upstream_versions = pasta_integracao / "backend_versions.napkin.json"
    assert json.loads(arq_upstream_models.read_text(encoding="utf-8")) == manifesto
    versoes = json.loads(arq_upstream_versions.read_text(encoding="utf-8"))
    assert "napkin" in versoes
    assert (pasta_integracao / "napkin_server.h").is_file()
    assert (pasta_integracao / "napkin_server.cpp").is_file()
    assert (pasta_integracao / "README.md").is_file()


def test_lemonade_install_user_models_preserva_existentes_e_status_json(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Valida a mesclagem segura de `user_models.json`, recusa de arquivo corrompido e `napkin lemonade status --json`.

    @param monkeypatch Fixture de monkeypatch do pytest.
    @param capsys Captura de `stdout`/`stderr` do pytest.
    @param tmp_path Diretório temporário do pytest.
    @return None
    @llmdoc Garante que modelos `llamacpp`/`flm` existentes do usuário permaneçam intocados e que entradas antigas
            `user.NAPKIN-*` da própria recipe `napkin` sejam normalizadas sem duplicação.
    """
    cache_lem = tmp_path / "lemonade-cache"
    cache_lem.mkdir(parents=True)
    arq_user = cache_lem / "user_models.json"
    existente_usuario = {
        "MyCustomLlama": {
            "checkpoint": "unsloth/Llama-3.3-70B-GGUF:Q4_K_M.gguf",
            "recipe": "llamacpp",
            "size": 40.0,
            "labels": ["tool-calling"],
        },
        "user.NAPKIN-Qwen4-35B-A3B": {
            "checkpoint": "old/checkpoint",
            "recipe": "napkin",
        },
    }
    arq_user.write_text(json.dumps(existente_usuario, indent=2), encoding="utf-8")

    parser = cli.montar_argumentos()
    args_install = parser.parse_args(["lemonade", "install-user-models", "--lemonade-cache", str(cache_lem)])
    assert args_install.funcao(args_install) == 0
    saida_install = capsys.readouterr().out
    assert "user.NAPKIN-Qwen4-35B-A3B" in saida_install
    assert "user.NAPKIN-Muse-Glimmer-1.5-30B-INT4" in saida_install

    gravado = json.loads(arq_user.read_text(encoding="utf-8"))
    assert gravado["MyCustomLlama"] == existente_usuario["MyCustomLlama"]
    assert "user.NAPKIN-Qwen4-35B-A3B" not in gravado
    for chave_esperada in (
        "NAPKIN-Qwen4-35B-A3B",
        "NAPKIN-Qwen3.8-Flash-Next",
        "NAPKIN-Mistral-5-Nano",
        "NAPKIN-Muse-Glimmer-1.5-30B-INT4",
    ):
        assert chave_esperada in gravado
        assert gravado[chave_esperada]["recipe"] == "napkin"
        assert gravado[chave_esperada]["suggested"] is True

    # Verifica `napkin lemonade status --json` lendo o cache recém-atualizado:
    diag_ok = mem_mod.DiagnosticoMemoriaUnificada(
        ativo=True,
        plataforma="linux",
        uma_dedicada_gb=2.0,
        ram_fisica_gb=128.0,
        orcamento_compartilhado_gb=113.4,
        orcamento_unificado_gb=115.4,
    )
    monkeypatch.setattr(mem_mod, "avaliar_modo_memoria_unificada", lambda **_kw: diag_ok)
    monkeypatch.setattr(
        cli,
        "executar_conferencias_doctor",
        lambda weights_root=None, modelo_pedido=None: [
            cli.Resultado("OS", "ok", "Linux"),
            cli.Resultado("GPU", "ok", "AMD gfx1151 via /dev/kfd"),
            cli.Resultado("NPU", "ok", "/dev/accel/accel0, firmware 1.1.2.65"),
            cli.Resultado("Memory", "ok", "Unified Host Mode (UMA 2.0 GB, 115 GB unified pool of 128 GB RAM)"),
            cli.Resultado("Python/ROCm", "ok", "Python 3.12.8, ROCm 10.3"),
        ],
    )
    monkeypatch.setattr(cli, "pesos_prontos", lambda _p, _m: False)
    monkeypatch.setattr(lem_mod.shutil, "which", lambda _cmd: None)

    args_status = parser.parse_args(
        ["lemonade", "status", "--json", "--lemonade-cache", str(cache_lem), "--weights-root", str(tmp_path)]
    )
    assert args_status.funcao(args_status) == 0
    status_json = json.loads(capsys.readouterr().out)
    assert status_json["ok"] is True
    assert status_json["lemonade_detected"] is False
    assert status_json["napkin"]["unified_memory_ok"] is True
    assert len(status_json["registered_user_models"]) == 4
    assert "user.NAPKIN-Qwen4-35B-A3B" in status_json["registered_user_models"]

    # Arquivo corrompido nunca deve ser sobrescrito silenciosamente:
    arq_corrompido = tmp_path / "broken_user_models.json"
    arq_corrompido.write_text("{corrupted json", encoding="utf-8")
    args_broken = parser.parse_args(["lemonade", "install-user-models", "--lemonade-cache", str(arq_corrompido)])
    with pytest.raises(SystemExit, match="could not read existing Lemonade user models file"):
        args_broken.funcao(args_broken)
    assert arq_corrompido.read_text(encoding="utf-8") == "{corrupted json"


def test_a7_recusa_subida_e_encerrar_para_atualizacao_preservam_residentes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Valida A7: recusa por `fora=[B]` e `encerrar_para_atualizacao()` jamais matam residentes vivos.

    @param monkeypatch Fixture de monkeypatch do pytest.
    @param tmp_path Diretório temporário do pytest.
    @return None
    @llmdoc Cobre `_servir_modelos` (recusa por residente estrangeiro `B` e parada somente do HTTP via `napkin update`),
            `napkin.server.__main__.principal` (falha antes de abrir motor e `encerrar_para_atualizacao`) e
            `_servir_um_motor` (sem chamada cega a `parar_residente(None)` no processo pai).
    """
    import llm_http_server.app as app_http
    import napkin.residente as mod_res

    monkeypatch.setattr(cli, "RAIZ", tmp_path)
    monkeypatch.setattr(cli, "PASTA_DADOS_RESIDENTE", tmp_path / "residente")
    monkeypatch.setattr(cli, "PASTA_DADOS_MOTOR", tmp_path / "motor")
    monkeypatch.setattr(cli, "exigir_pacote_servidor", lambda: None)
    monkeypatch.setattr(mem_mod, "exigir_modo_memoria_unificada", lambda comando="napkin": None)
    monkeypatch.setattr(cli.variantes, "escrever_variantes", lambda: tmp_path / "variantes.json")

    paradas_residente: list[tuple[Path, str | None]] = []
    monkeypatch.setattr(
        mod_res,
        "parar_residente",
        lambda pasta, modelo_id=None, **_kw: paradas_residente.append((pasta, modelo_id)) or 0,
    )

    # 1) Recusa de subida por `fora=[mistral-5-nano]` com `--stop-resident-on-exit`: `mistral-5-nano` NÃO é parado!
    monkeypatch.setattr(
        mod_res,
        "consultar_residentes_vivos",
        lambda _p: {"mistral-5-nano": {"modelo": "mistral-5-nano"}},
    )
    parser = cli.montar_argumentos()
    args_recusa = parser.parse_args(["serve", "qwen4-35b-a3b", "--stop-resident-on-exit"])
    with pytest.raises(SystemExit, match="mistral-5-nano is also in memory"):
        cli.serve(args_recusa)
    assert paradas_residente == []

    # 2) `encerrar_para_atualizacao()` em `_servir_modelos` (ex.: `napkin update` com `somente_servidor=True`):
    #    o controlador aceita parada e `coordenador.encerrar` recebe `parar_residentes=False`!
    monkeypatch.setattr(mod_res, "consultar_residentes_vivos", lambda _p: {})
    encerramentos_coord: list[bool] = []

    class _ControleHTTPFalso:
        """Dublê do controle HTTP vinculado que registra `request_stop`.

        @llmdoc Simula `self._controle` preenchido pelo `llm_http_server`.
        """

        server_address = ("127.0.0.1", 18990)

        def __init__(self) -> None:
            """Inicializa lista de códigos de parada solicitados.

            @return None
            @llmdoc Guarda argumentos recebidos em `request_stop`.
            """
            self.codigos_parada: list[int] = []

        def request_stop(self, codigo: int) -> None:
            """Registra pedido de parada graciosa.

            @param codigo Código de saída solicitado.
            @return None
            @llmdoc Armazena `codigo` para conferência nos asserts.
            """
            self.codigos_parada.append(codigo)

    class _RoteadorUpdateFalso:
        """Dublê de roteador multi-modelo que aceita bloqueio de novas cargas.

        @llmdoc Permite `ControladorAtualizavel.encerrar_para_atualizacao()` prosseguir com `request_stop(0)`.
        """

        def stop_loads(self) -> bool:
            """Autoriza parada de cargas para atualização.

            @return bool `True`.
            @llmdoc Simula ausência de carga de modelo em andamento.
            """
            return True

    class _CoordenadorUpdateFalso:
        """Dublê de `CoordenadorMultimodelo` para inspecionar `parar_residentes` após `encerrar_para_atualizacao`.

        @llmdoc Não sobe processos nem toca disco.
        """

        def __init__(self, **_kw: Any) -> None:
            """Inicializa dublê.

            @param _kw Argumentos ignorados.
            @return None
            @llmdoc Construtor compatível com `CoordenadorMultimodelo`.
            """

        def iniciar(self, _modelos: list[str], **_kw: Any) -> _RoteadorUpdateFalso:
            """Devolve roteador falso pronto.

            @param _modelos Lista de modelos ignorada.
            @param _kw Opções ignoradas.
            @return _RoteadorUpdateFalso Roteador simulado.
            @llmdoc Simula inicialização bem-sucedida.
            """
            return _RoteadorUpdateFalso()

        def perfis_catalogo(self, _cache: bool = False) -> dict[str, Any]:
            """Devolve catálogo de perfis vazio.

            @param _cache Flag de cache ignorada.
            @return dict[str, Any] Dicionário vazio.
            @llmdoc Satisfaz callback de `ControladorAtualizavel`.
            """
            return {}

        def receitas(self) -> list[tuple[str, list[str]]]:
            """Devolve receita única para registro de atualização.

            @return list[tuple[str, list[str]]] Receita sintética de `qwen4-35b-a3b`.
            @llmdoc Evita impedimento por zero modelos carregados.
            """
            return [("qwen4-35b-a3b", ["Qwen4-35B-A3B-fast", "--slots", "1", "--context", "131072", "--kv-cache", "bf16"])]

        def encerrar(self, *, parar_residentes: bool = False) -> None:
            """Registra o flag `parar_residentes` efetivamente repassado pelo `finally`.

            @param parar_residentes Valor calculado por `_servir_modelos`.
            @return None
            @llmdoc Grava em `encerramentos_coord`.
            """
            encerramentos_coord.append(parar_residentes)

    monkeypatch.setattr(coord_mod, "CoordenadorMultimodelo", _CoordenadorUpdateFalso)

    def _run_simula_update(comp: Any, _opts: Any) -> int:
        """Simula `napkin update` acionando `encerrar_para_atualizacao()` com o servidor vinculado.

        @param comp `Composition` contendo `switch` (`ControladorAtualizavel`).
        @param _opts Opções HTTP ignoradas.
        @return int `0`.
        @llmdoc Vincula `_ControleHTTPFalso` e confirma que `encerrado_para_atualizacao` passa a `True`.
        """
        ctrl = _ControleHTTPFalso()
        comp.switch._controle = ctrl
        assert comp.switch.encerrar_para_atualizacao() is True
        assert comp.switch.encerrado_para_atualizacao is True
        assert ctrl.codigos_parada == [0]
        return 0

    monkeypatch.setattr(app_http, "run", _run_simula_update)
    args_lem_upd = parser.parse_args(["serve", "Qwen4-35B-A3B-NAPKIN", "--lemonade"])
    assert cli.serve(args_lem_upd) == 0
    assert encerramentos_coord == [False]
    assert paradas_residente == []

    # 3) `napkin.server.__main__.principal`: falha em `criar_motor` (`instancia is None`) NÃO para residentes,
    #    e `encerrar_para_atualizacao()` fecha a sessão do motor sem parar o residente!
    cfg_q4 = tmp_path / "cfg-q4.json"
    cfg_q4.write_text(
        json.dumps({"compartilhado": str(tmp_path / "residente" / "qwen4-35b-a3b.json")}),
        encoding="utf-8",
    )

    def _criar_motor_falha(*_a: Any, **_kw: Any) -> Any:
        """Simula falha na abertura do motor antes de devolver instância.

        @param _a Posicionais ignorados.
        @param _kw Nomeados ignorados.
        @return Any Nunca retorna.
        @llmdoc Deixa `instancia is None` em `srv_main.principal`.
        """
        raise RuntimeError("engine config failed before opening session")

    monkeypatch.setattr(srv_main, "criar_motor", _criar_motor_falha)
    with pytest.raises(RuntimeError, match="engine config failed"):
        srv_main.principal(["--engine-config", str(cfg_q4), "--stop-resident-on-exit"])
    assert paradas_residente == []

    shut_downs_srv: list[bool] = []

    class _MotorSrvFalso:
        """Motor falso para verificar `shut_down` durante parada para atualização.

        @llmdoc Registra fechamento da sessão sem tocar processos externos.
        """

        def shut_down(self) -> None:
            """Marca fechamento da sessão do motor.

            @return None
            @llmdoc Registra `True` em `shut_downs_srv`.
            """
            shut_downs_srv.append(True)

    monkeypatch.setattr(srv_main, "criar_motor", lambda *_a, **_kw: _MotorSrvFalso())
    monkeypatch.setattr(srv_main, "run", _run_simula_update)
    assert srv_main.principal(["--engine-config", str(cfg_q4), "--stop-resident-on-exit"]) == 0
    assert shut_downs_srv == [True]
    assert paradas_residente == []

    # 4) `_servir_um_motor`: repassa `--stop-resident-on-exit` ao filho e não chama `parar_residente(None)` no pai.
    argvs_filho: list[list[str]] = []
    monkeypatch.setattr(
        cli,
        "executar_ou_mostrar",
        lambda argv, *_a, **_kw: argvs_filho.append(list(argv)) or 0,
    )
    args_engine_cfg = parser.parse_args(["serve", "--engine-config", str(cfg_q4), "--stop-resident-on-exit"])
    assert cli.serve(args_engine_cfg) == 0
    assert len(argvs_filho) == 1
    assert "--stop-resident-on-exit" in argvs_filho[0]
    assert paradas_residente == []


def test_a8_lemonade_recusa_descarregar_residente_com_outro_http_ativo(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Valida A8: `--lemonade` recusa derrubar residente `fora` quando há outro servidor HTTP vivo ou em subida.

    @param monkeypatch Fixture de monkeypatch do pytest.
    @param tmp_path Diretório temporário do pytest.
    @return None
    @llmdoc Testa `estado_atualizacao.servidores_http_ativos` (`http-*.json` vivo, `serve-*.json` vivo, exclusão do
            próprio PID e propagação fail-loud de registro corrompido) e a recusa em `cli.serve --lemonade`.
    """
    import napkin.residente as mod_res

    monkeypatch.setattr(cli, "RAIZ", tmp_path)
    monkeypatch.setattr(cli, "PASTA_DADOS_RESIDENTE", tmp_path / "residente")
    monkeypatch.setattr(cli, "PASTA_DADOS_MOTOR", tmp_path / "motor")
    monkeypatch.setattr(cli, "exigir_pacote_servidor", lambda: None)
    monkeypatch.setattr(mem_mod, "exigir_modo_memoria_unificada", lambda comando="napkin": None)
    monkeypatch.setattr(cli.variantes, "escrever_variantes", lambda: tmp_path / "variantes.json")

    paradas_residente: list[tuple[Path, str | None]] = []
    monkeypatch.setattr(
        mod_res,
        "parar_residente",
        lambda pasta, modelo_id=None, **_kw: paradas_residente.append((pasta, modelo_id)) or 0,
    )
    monkeypatch.setattr(
        mod_res,
        "consultar_residentes_vivos",
        lambda _p: {"mistral-5-nano": {"modelo": "mistral-5-nano"}},
    )

    ident_outro_http = {"PID": 777001, "criacao_FILETIME": 987654321}
    ident_outro_serve = {"PID": 777002, "criacao_FILETIME": 987654322}
    pids_vivos_simulados = {
        (777001, 987654321),
        (777002, 987654322),
    }

    def _vivo_simulado(identidade: dict[str, Any]) -> bool:
        """Valida identidade simulada ou delega para o próprio PID corrente.

        @param identidade Par `{PID, criacao_FILETIME}`.
        @return bool Verdadeiro para os PIDs simulados vivos e para o processo de teste atual.
        @llmdoc Evita depender de subprocessos reais para simular outro servidor HTTP concorrente.
        """
        pid = int(identidade["PID"])
        if pid == os.getpid():
            return True
        return (pid, int(identidade["criacao_FILETIME"])) in pids_vivos_simulados

    monkeypatch.setattr(est_mod, "_vivo", _vivo_simulado)

    pasta_upd = est_mod._pasta(tmp_path.resolve())
    pasta_upd.mkdir(mode=0o700, parents=True, exist_ok=True)
    boot_atual = est_mod._boot()

    # 1) `http-777001.json` vivo é detectado por `servidores_http_ativos` (ignorando `anunciar_subida` do próprio PID)
    #    e bloqueia `napkin serve Qwen4-35B-A3B-NAPKIN --lemonade` sem parar `mistral-5-nano`.
    arq_http = pasta_upd / "http-777001.json"
    arq_http.write_text(
        json.dumps({"identidade": ident_outro_http, "dono": None, "boot": boot_atual, "porta": 8080}),
        encoding="utf-8",
    )
    with est_mod.anunciar_subida(tmp_path):
        ativos = est_mod.servidores_http_ativos(tmp_path, ignorar_pid=os.getpid())
    assert len(ativos) == 1
    assert ativos[0]["identidade"]["PID"] == 777001

    parser = cli.montar_argumentos()
    args_lem = parser.parse_args(["serve", "Qwen4-35B-A3B-NAPKIN", "--lemonade"])
    with pytest.raises(SystemExit, match=r"refusing to unload mistral-5-nano.*777001"):
        cli.serve(args_lem)
    assert paradas_residente == []

    # 2) `serve-777002.json` de outra subida em andamento também bloqueia descarga concorrente.
    arq_http.unlink()
    arq_serve = pasta_upd / "serve-777002.json"
    arq_serve.write_text(json.dumps({"dono": ident_outro_serve, "boot": boot_atual}), encoding="utf-8")
    ativos_subida = est_mod.servidores_http_ativos(tmp_path, ignorar_pid=os.getpid())
    assert len(ativos_subida) == 1
    assert ativos_subida[0]["dono"]["PID"] == 777002
    with pytest.raises(SystemExit, match=r"refusing to unload mistral-5-nano.*777002"):
        cli.serve(args_lem)
    assert paradas_residente == []

    # 3) Registro `http-*.json` corrompido falha de forma explícita (fail-loud), sem descarregar `mistral-5-nano`.
    arq_serve.unlink()
    arq_corrompido = pasta_upd / "http-999999.json"
    arq_corrompido.write_text("{json invalido", encoding="utf-8")
    with pytest.raises(est_mod.EstadoIndeterminado):
        est_mod.servidores_http_ativos(tmp_path, ignorar_pid=os.getpid())
    with pytest.raises(SystemExit, match="cannot verify active NAPKIN HTTP servers"):
        cli.serve(args_lem)
    assert paradas_residente == []


def test_a9_registrar_servidor_e_escolhas_preservam_lemonade_e_stop_resident_on_exit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Valida A9: `registrar_servidor` e `_escolhas` preservam `--stop-resident-on-exit`, `--lemonade` e `--auto-pull`.

    @param monkeypatch Fixture de monkeypatch do pytest.
    @param tmp_path Diretório temporário do pytest.
    @return None
    @llmdoc Confere o JSON `http-<pid>.json` gravado durante `_servir_modelos` e a igualdade exata de `_escolhas`
            com e sem `--stop-resident-on-exit` redundante quando `--lemonade` está presente.
    """
    import llm_http_server.app as app_http
    import napkin.residente as mod_res

    monkeypatch.setattr(cli, "RAIZ", tmp_path)
    monkeypatch.setattr(cli, "PASTA_DADOS_RESIDENTE", tmp_path / "residente")
    monkeypatch.setattr(cli, "PASTA_DADOS_MOTOR", tmp_path / "motor")
    monkeypatch.setattr(cli, "exigir_pacote_servidor", lambda: None)
    monkeypatch.setattr(mem_mod, "exigir_modo_memoria_unificada", lambda comando="napkin": None)
    monkeypatch.setattr(cli.variantes, "escrever_variantes", lambda: tmp_path / "variantes.json")
    monkeypatch.setattr(lem_mod, "garantir_modelos_auto_pull", lambda _mods: [])
    monkeypatch.setattr(mod_res, "consultar_residentes_vivos", lambda _p: {})

    class _RoteadorA9:
        """Dublê de roteador para captura da receita de atualização.

        @llmdoc Fornece `stop_loads()` para `ControladorAtualizavel`.
        """

        def stop_loads(self) -> bool:
            """Permite parada graciosa.

            @return bool `True`.
            @llmdoc Sem cargas ativas.
            """
            return True

    class _CoordenadorA9:
        """Dublê de coordenador com uma receita ativa (`qwen4-35b-a3b`).

        @llmdoc Emite a receita no mesmo formato de `CoordenadorMultimodelo.receitas()`.
        """

        def __init__(self, **_kw: Any) -> None:
            """Inicializa dublê.

            @param _kw Argumentos ignorados.
            @return None
            @llmdoc Compatível com `CoordenadorMultimodelo`.
            """

        def iniciar(self, _modelos: list[str], **_kw: Any) -> _RoteadorA9:
            """Retorna roteador falso.

            @param _modelos Modelos ignorados.
            @param _kw Opções ignoradas.
            @return _RoteadorA9 Instância simulada.
            @llmdoc Simula subida de 1 modelo.
            """
            return _RoteadorA9()

        def perfis_catalogo(self, _cache: bool = False) -> dict[str, Any]:
            """Devolve perfis vazios.

            @param _cache Ignorado.
            @return dict[str, Any] Mapa vazio.
            @llmdoc Satisfaz `ControladorAtualizavel`.
            """
            return {}

        def receitas(self) -> list[tuple[str, list[str]]]:
            """Devolve a receita de 1 modelo carregado para `_servico`.

            @return list[tuple[str, list[str]]] Receita de `Qwen4-35B-A3B-fast`.
            @llmdoc Permite que `registrar_servidor` monte `receita['argv']` completa sem impedimento.
            """
            return [("qwen4-35b-a3b", ["Qwen4-35B-A3B-fast", "--slots", "1", "--context", "131072", "--kv-cache", "bf16"])]

        def encerrar(self, *, parar_residentes: bool = False) -> None:
            """Encerramento no-op do dublê.

            @param parar_residentes Ignorado.
            @return None
            @llmdoc Não há processos reais a encerrar.
            """

    monkeypatch.setattr(coord_mod, "CoordenadorMultimodelo", _CoordenadorA9)

    registros_capturados: list[dict[str, Any]] = []

    def _run_captura_registro(_comp: Any, _opts: Any) -> int:
        """Lê `http-<pid>.json` enquanto `registrar_servidor` está ativo dentro do `ExitStack`.

        @param _comp Composição HTTP ignorada.
        @param _opts Opções HTTP ignoradas.
        @return int `0`.
        @llmdoc Verifica o arquivo real escrito em `_pasta(tmp_path)`.
        """
        arq = est_mod._pasta(tmp_path.resolve()) / f"http-{os.getpid()}.json"
        registros_capturados.append(json.loads(arq.read_text(encoding="utf-8")))
        return 0

    monkeypatch.setattr(app_http, "run", _run_captura_registro)
    parser = cli.montar_argumentos()

    # 1) `--stop-resident-on-exit` sem `--lemonade`:
    args_stop = parser.parse_args(["serve", "qwen4-35b-a3b", "--stop-resident-on-exit", "--port", "18101"])
    assert cli.serve(args_stop) == 0
    reg_stop = registros_capturados.pop()
    argv_stop = reg_stop["receita"]["argv"]
    assert "--stop-resident-on-exit" in argv_stop
    assert "--lemonade" not in argv_stop
    (opcoes_stop, modelos_stop), _, _ = est_mod._escolhas(reg_stop)  # type: ignore[misc]
    assert opcoes_stop["stop_resident_on_exit"] is True
    assert opcoes_stop["lemonade"] is False
    assert modelos_stop == ["qwen4-35b-a3b"]
    assert est_mod._escolhas(reg_stop) != est_mod._escolhas({
        "receita": {"argv": [a for a in argv_stop if a != "--stop-resident-on-exit"]},
        "token": reg_stop.get("token"),
        "configuracao": reg_stop.get("configuracao"),
    })

    # 2) `--lemonade --auto-pull`:
    args_lem = parser.parse_args(["serve", "Qwen4-35B-A3B-NAPKIN", "--lemonade", "--auto-pull", "--port", "18102"])
    assert cli.serve(args_lem) == 0
    reg_lem = registros_capturados.pop()
    argv_lem = reg_lem["receita"]["argv"]
    assert "--lemonade" in argv_lem
    assert "--auto-pull" in argv_lem
    (opcoes_lem, modelos_lem), _, _ = est_mod._escolhas(reg_lem)  # type: ignore[misc]
    assert opcoes_lem["lemonade"] is True
    assert opcoes_lem["auto_pull"] is True
    assert opcoes_lem["stop_resident_on_exit"] is True
    assert modelos_lem == ["qwen4-35b-a3b"]

    # Mesmo que outra versão grave explícito `--stop-resident-on-exit` ao lado de `--lemonade`, `_escolhas` bate 100%:
    reg_lem_explicito = {
        "receita": {"argv": [*argv_lem, "--stop-resident-on-exit"]},
        "token": reg_lem.get("token"),
        "configuracao": reg_lem.get("configuracao"),
    }
    assert est_mod._escolhas(reg_lem) == est_mod._escolhas(reg_lem_explicito)


def test_a11_sigterm_ignorado_durante_limpeza_e_restaurado_ao_final(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Valida A11: `SIGTERM` fica em `SIG_IGN` durante a limpeza dos residentes e o handler anterior é restaurado ao fim.

    @param monkeypatch Fixture de monkeypatch do pytest.
    @param tmp_path Diretório temporário do pytest.
    @return None
    @llmdoc Envia `os.kill(os.getpid(), signal.SIGTERM)` real (em POSIX) durante `coordenador.encerrar` e durante
            `parar_residente` em `napkin.server.__main__.principal` para provar que um segundo `SIGTERM` do supervisor
            não interrompe a descarga nem vaza `SIG_IGN` após o retorno.
    """
    import llm_http_server.app as app_http
    import napkin.residente as mod_res

    sinais_recebidos_fora: list[int] = []

    def _handler_sentinela(num_sinal: int, _quadro: Any) -> None:
        """Handler sentinela prévio para confirmar restauração exata ao final do `finally`.

        @param num_sinal Número do sinal entregue.
        @param _quadro Quadro ignorado.
        @return None
        @llmdoc Se fosse chamado durante a limpeza, registraria o sinal indevidamente em `sinais_recebidos_fora`.
        """
        sinais_recebidos_fora.append(num_sinal)

    anterior_real = signal.signal(signal.SIGTERM, _handler_sentinela)
    try:
        # 1) `_servir_modelos` (`cli.serve`):
        monkeypatch.setattr(cli, "RAIZ", tmp_path)
        monkeypatch.setattr(cli, "PASTA_DADOS_RESIDENTE", tmp_path / "residente")
        monkeypatch.setattr(cli, "PASTA_DADOS_MOTOR", tmp_path / "motor")
        monkeypatch.setattr(cli, "exigir_pacote_servidor", lambda: None)
        monkeypatch.setattr(mem_mod, "exigir_modo_memoria_unificada", lambda comando="napkin": None)
        monkeypatch.setattr(cli.variantes, "escrever_variantes", lambda: tmp_path / "variantes.json")
        monkeypatch.setattr(mod_res, "consultar_residentes_vivos", lambda _p: {})

        handlers_durante_coord: list[Any] = []

        class _RoteadorA11:
            """Dublê de roteador para o teste de `SIGTERM`.

            @llmdoc Implementa `stop_loads()`.
            """

            def stop_loads(self) -> bool:
                """Aceita bloqueio de cargas.

                @return bool `True`.
                @llmdoc Sem cargas pendentes.
                """
                return True

        class _CoordenadorA11:
            """Dublê de coordenador que dispara um segundo `SIGTERM` no meio de `encerrar()`.

            @llmdoc Confirma que `signal.getsignal(signal.SIGTERM)` é `signal.SIG_IGN` durante toda a descarga.
            """

            def __init__(self, **_kw: Any) -> None:
                """Inicializa dublê.

                @param _kw Ignorado.
                @return None
                @llmdoc Compatível com `CoordenadorMultimodelo`.
                """

            def iniciar(self, _modelos: list[str], **_kw: Any) -> _RoteadorA11:
                """Devolve roteador falso.

                @param _modelos Ignorado.
                @param _kw Ignorado.
                @return _RoteadorA11 Roteador falso.
                @llmdoc Simula subida.
                """
                return _RoteadorA11()

            def perfis_catalogo(self, _cache: bool = False) -> dict[str, Any]:
                """Devolve mapa vazio.

                @param _cache Ignorado.
                @return dict[str, Any] Vazio.
                @llmdoc Satisfaz controlador.
                """
                return {}

            def receitas(self) -> list[tuple[str, list[str]]]:
                """Devolve lista vazia de receitas.

                @return list[tuple[str, list[str]]] Lista vazia.
                @llmdoc Satisfaz registro.
                """
                return []

            def encerrar(self, *, parar_residentes: bool = False) -> None:
                """Verifica `SIG_IGN` e emite `SIGTERM` ao próprio processo durante a limpeza.

                @param parar_residentes Deve ser `True`.
                @return None
                @llmdoc Em POSIX envia `os.kill(os.getpid(), signal.SIGTERM)` para provar imunidade real ao sinal.
                """
                assert parar_residentes is True
                atual = signal.getsignal(signal.SIGTERM)
                handlers_durante_coord.append(atual)
                if os.name != "nt":
                    os.kill(os.getpid(), signal.SIGTERM)

        monkeypatch.setattr(coord_mod, "CoordenadorMultimodelo", _CoordenadorA11)
        monkeypatch.setattr(app_http, "run", lambda _comp, _opts: 0)

        args_serve = cli.montar_argumentos().parse_args(["serve", "qwen4-35b-a3b", "--stop-resident-on-exit"])
        assert cli.serve(args_serve) == 0
        assert handlers_durante_coord == [signal.SIG_IGN]
        assert sinais_recebidos_fora == []
        assert signal.getsignal(signal.SIGTERM) is _handler_sentinela

        # 2) `napkin.server.__main__.principal`:
        handlers_durante_srv: list[Any] = []

        class _MotorA11:
            """Dublê de motor que inspeciona `signal.SIGTERM` durante `shut_down()`.

            @llmdoc Confirma `SIG_IGN` já ativo antes de fechar a sessão.
            """

            def shut_down(self) -> None:
                """Registra o tratador de `SIGTERM` vigente em `shut_down()`.

                @return None
                @llmdoc Adiciona tratador observado em `handlers_durante_srv`.
                """
                handlers_durante_srv.append(signal.getsignal(signal.SIGTERM))

        def _parar_residente_a11(_pasta: Path, modelo_id: str | None = None) -> int:
            """Verifica `SIG_IGN` e dispara segundo `SIGTERM` durante `parar_residente`.

            @param _pasta Pasta de residente ignorada.
            @param modelo_id Modelo alvo esperado (`'qwen4-35b-a3b'`).
            @return int `0`.
            @llmdoc Em POSIX envia `os.kill(os.getpid(), signal.SIGTERM)` durante a descarga do residente.
            """
            assert modelo_id == "qwen4-35b-a3b"
            handlers_durante_srv.append(signal.getsignal(signal.SIGTERM))
            if os.name != "nt":
                os.kill(os.getpid(), signal.SIGTERM)
            return 0

        monkeypatch.setattr(srv_main, "criar_motor", lambda *_a, **_kw: _MotorA11())
        monkeypatch.setattr(srv_main, "run", lambda _comp, _opts: 0)
        monkeypatch.setattr(srv_main.modulo_residente, "parar_residente", _parar_residente_a11)

        cfg_a11 = tmp_path / "cfg-a11.json"
        cfg_a11.write_text(json.dumps({"modelo": "qwen4-35b-a3b"}), encoding="utf-8")
        assert srv_main.principal(["--engine-config", str(cfg_a11), "--stop-resident-on-exit"]) == 0
        assert handlers_durante_srv == [signal.SIG_IGN, signal.SIG_IGN]
        assert sinais_recebidos_fora == []
        assert signal.getsignal(signal.SIGTERM) is _handler_sentinela
    finally:
        signal.signal(signal.SIGTERM, anterior_real)


def test_a13_doctor_excecoes_preservam_nomes_canonicos_e_unified_memory_false(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Valida A13: exceções em `executar_conferencias_doctor` mantêm nomes canônicos e `unified_memory_ok == False`.

    @param monkeypatch Fixture de monkeypatch do pytest.
    @param tmp_path Diretório temporário do pytest.
    @return None
    @llmdoc Verifica que falhas por exceção em `conferir_memoria`, `conferir_python_rocm`, `conferir_ferramentas_build`,
            `_conferir_disco_configurado` e `conferir_paginacao` nunca produzem `"<lambda>"` nem `"python_rocm"`, e que
            `montar_relatorio_doctor_json` força `unified_memory_ok == False` sempre que `Memory` falha.
    """
    def _explodir(*_a: Any, **_kw: Any) -> cli.Resultado:
        """Simula exceção de leitura do sistema operacional numa conferência do `doctor`.

        @param _a Posicionais ignorados.
        @param _kw Nomeados ignorados.
        @return cli.Resultado Nunca retorna.
        @llmdoc Levanta `RuntimeError` capturada por `executar_conferencias_doctor`.
        """
        raise RuntimeError("probe crashed")

    monkeypatch.setattr(cli, "eh_windows", lambda: False)
    monkeypatch.setattr(cli, "conferir_windows", _explodir)
    monkeypatch.setattr(cli, "conferir_gpu", lambda: cli.Resultado("GPU", "ok", "gfx1151"))
    monkeypatch.setattr(cli, "conferir_npu", lambda: cli.Resultado("NPU", "ok", "amdxdna"))
    monkeypatch.setattr(cli, "conferir_memoria", _explodir)
    monkeypatch.setattr(cli, "conferir_energia", _explodir)
    monkeypatch.setattr(cli, "conferir_paginacao", _explodir)
    monkeypatch.setattr(cli, "_conferir_disco_configurado", _explodir)
    monkeypatch.setattr(cli, "conferir_python_rocm", _explodir)
    monkeypatch.setattr(cli, "conferir_ferramentas_build", _explodir)
    monkeypatch.setattr(cli, "pesos_prontos", lambda _p, _m: False)

    resultados_linux = cli.executar_conferencias_doctor(tmp_path, None)
    nomes_linux = [r.nome for r in resultados_linux]
    assert nomes_linux == [
        "OS",
        "GPU",
        "NPU",
        "Memory",
        "Power",
        "Swap",
        "Disk",
        "Python/ROCm",
        "Build tools",
    ]
    assert "<lambda>" not in nomes_linux
    assert "python_rocm" not in nomes_linux
    por_nome = {r.nome: r for r in resultados_linux}
    assert por_nome["Memory"].estado == "fail"
    assert "could not check: probe crashed" in por_nome["Memory"].mensagem
    assert por_nome["Python/ROCm"].estado == "fail"

    # Mesmo que `avaliar_modo_memoria_unificada` devolva `ativo=True`, `Memory == fail` obriga `unified_memory_ok=False`:
    diag_ativo = mem_mod.DiagnosticoMemoriaUnificada(
        ativo=True,
        plataforma="linux",
        uma_dedicada_gb=2.0,
        ram_fisica_gb=128.0,
        orcamento_compartilhado_gb=113.4,
        orcamento_unificado_gb=115.4,
    )
    relatorio = lem_mod.montar_relatorio_doctor_json(
        resultados_linux,
        weights_root=tmp_path,
        avaliador_memoria_unificada=lambda: diag_ativo,
    )
    assert relatorio["ok"] is False
    assert relatorio["unified_memory_ok"] is False
    assert relatorio["rocm_ok"] is False

    # Confere também os rótulos canônicos específicos de Windows (`"Windows"` e `"Page file"`):
    monkeypatch.setattr(cli, "eh_windows", lambda: True)
    resultados_win = cli.executar_conferencias_doctor(tmp_path, None)
    assert [r.nome for r in resultados_win] == [
        "Windows",
        "GPU",
        "NPU",
        "Memory",
        "Power",
        "Page file",
        "Disk",
        "Python/ROCm",
        "Build tools",
    ]


def test_conferencia_a4_glimmer15_atem_sem_ferramentas_e_com_prosa_posterior(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valida A4: `traduzir_eventos_glimmer15` nunca descarta texto em silêncio em `to=user`/`to=commentary`.

    @param monkeypatch Fixture de monkeypatch do pytest.
    @return None
    @llmdoc Cobre: (1) pedidos sem `tools` (`not schemas`) com exemplos `<atem:function_calls>` seguidos de explicação
            ou sem fechamento em `to=user`/`to=commentary`, além de canal `to=<ferramenta>` alucinado em `strict`,
            `recover` e `compat`; (2) pedidos com `tools` presentes quando `to=user`/`to=commentary` contém
            `<atem:function_calls>...` seguido de prosa ou malformado, tanto em chunk único quanto token a token, sob
            `recover`, `strict` e `compat`.
    """
    from dataclasses import replace as dc_replace
    from llm_http_server.tools import parse_events
    from napkin.tokenizer_glimmer15 import preparar_ferramentas_glimmer15, traduzir_eventos_glimmer15

    def _executar_fluxo(deltas: list[str], pedido: dict[str, Any], motivo: str = "end_turn") -> list[dict[str, Any]]:
        """Executa `traduzir_eventos_glimmer15` encadeado com `parse_events` sobre `deltas`.

        @param deltas Fragmentos textuais entregues pelo motor.
        @param pedido Dicionário da requisição (`tools` opcional).
        @param motivo Motivo terminal do evento `end`.
        @return list[dict[str, Any]] Eventos processados por `parse_events`.
        @llmdoc Reproduz exatamente o pipeline de `MotorReal.generate` para o formato `glimmer`.
        """
        prep = preparar_ferramentas_glimmer15(pedido)
        brutos = iter(
            [{"type": "text", "delta": d} for d in deltas]
            + [{"type": "end", "reason": motivo, "output_tokens": 32, "metrics": {}}]
        )
        return list(
            parse_events(
                traduzir_eventos_glimmer15(brutos, prep),
                dc_replace(prep, prefix=""),
                False,
                format_="qwen",
            )
        )

    monkeypatch.delenv("LLM_HTTP_TOOL_POLICY", raising=False)
    monkeypatch.delenv("LLM_HTTP_TOOL_VALIDATION", raising=False)
    monkeypatch.delenv("LLM_HTTP_TOOL_ERROR_POLICY", raising=False)

    # 1) Pedido SEM `tools` (`schemas == {}`) no ambiente padrão (`recover`):
    resposta_exemplo = (
        "Exemplo:\n<atem:function_calls>\n<atem:invoke name=\"exemplo\">\n"
        "<atem:parameter name=\"x\">1</atem:parameter>\n</atem:invoke>\n"
        "</atem:function_calls>\nExplicação longa sobre o bloco acima."
    )
    for modo_deltas in (
        [f" to=user<|message|>{resposta_exemplo}<|eot|>"],
        [" to=", "user", "<|message|>", "Exemplo:\n", "<atem:function", "_calls>\n...\n</atem:function_calls>", "\nExplicação longa.<|eot|>"],
    ):
        esperado_txt = (
            resposta_exemplo
            if len(modo_deltas) == 1
            else "Exemplo:\n<atem:function_calls>\n...\n</atem:function_calls>\nExplicação longa."
        )
        evs_sem_tools = _executar_fluxo(modo_deltas, {})
        texto_obtido = "".join(e["delta"] for e in evs_sem_tools if e["type"] == "text")
        assert texto_obtido == esperado_txt
        assert evs_sem_tools[-1]["type"] == "end"
        assert evs_sem_tools[-1]["reason"] == "end_turn"
        assert "tool_diagnostics" not in evs_sem_tools[-1]

    # Bloco `<atem:function_calls>` sem fechamento em `to=commentary` sem `tools` também sai integralmente como texto:
    aberto_sem_fecho = "Veja: <atem:function_calls>\n<atem:invoke name=\"demo\">incompleto"
    evs_aberto = _executar_fluxo([f" to=commentary<|message|>{aberto_sem_fecho}<|eom|>"], {})
    assert "".join(e["delta"] for e in evs_aberto if e["type"] == "text") == aberto_sem_fecho
    assert evs_aberto[-1]["type"] == "end"

    # Canal `to=<tool>` alucinado sem `tools`: falha alto em `strict` (e quando há `<atem:` em `recover`), e cai para texto em `compat`:
    alucinado_atem = ' to=ler_sensor<|message|><atem:function_calls><atem:invoke name="ler_sensor"></atem:invoke></atem:function_calls><|eot|>'
    monkeypatch.setenv("LLM_HTTP_TOOL_POLICY", "strict")
    evs_aluc_strict = _executar_fluxo([alucinado_atem], {})
    assert evs_aluc_strict[-1]["type"] == "error"
    assert evs_aluc_strict[-1]["reason"] == "invalid_tool_call"
    assert evs_aluc_strict[-1]["tool_diagnostics"] == ["disallowed_function"]

    evs_aluc_prosa_strict = _executar_fluxo([" to=ler_sensor<|message|>texto alucinado<|eot|>"], {})
    assert evs_aluc_prosa_strict[-1]["type"] == "error"
    assert evs_aluc_prosa_strict[-1]["reason"] == "invalid_tool_call"

    monkeypatch.setenv("LLM_HTTP_TOOL_POLICY", "recover")
    evs_aluc_prosa_rec = _executar_fluxo([" to=canal_extra<|message|>Resposta útil sem ATEM<|eot|>"], {})
    assert "".join(e["delta"] for e in evs_aluc_prosa_rec if e["type"] == "text") == "Resposta útil sem ATEM"
    assert evs_aluc_prosa_rec[-1]["type"] == "end"

    monkeypatch.setenv("LLM_HTTP_TOOL_POLICY", "compat")
    evs_aluc_compat = _executar_fluxo([alucinado_atem], {})
    assert "ler_sensor" in "".join(e["delta"] for e in evs_aluc_compat if e["type"] == "text")
    assert evs_aluc_compat[-1]["type"] == "end"
    assert evs_aluc_compat[-1].get("tool_diagnostics")

    # 2) Pedido COM `tools` declaradas (`schemas` não vazio):
    pedido_com_tools = {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "ler_sensor_npu",
                    "parameters": {
                        "type": "object",
                        "properties": {"coluna": {"type": "integer"}},
                        "required": ["coluna"],
                    },
                },
            }
        ]
    }
    exemplo_com_prosa = "Exemplo:\n<atem:function_calls>...</atem:function_calls>\nExplicação detalhada."

    # Em `recover`, preserva o texto completo (tanto em lote quanto token a token):
    monkeypatch.setenv("LLM_HTTP_TOOL_POLICY", "recover")
    for deltas_rec in (
        [f" to=user<|message|>{exemplo_com_prosa}<|eot|>"],
        [" to=user<|message|>", "Exemplo:\n", "<atem:function_calls>", "...", "</atem:function_calls>", "\nExplicação detalhada.<|eot|>"],
    ):
        evs_rec = _executar_fluxo(deltas_rec, pedido_com_tools)
        assert "".join(e["delta"] for e in evs_rec if e["type"] == "text") == exemplo_com_prosa
        assert evs_rec[-1]["type"] == "end"
        assert evs_rec[-1]["reason"] == "end_turn"

    # Em `recover`, um bloco `<atem:function_calls>` quebrado isolado (sem prosa alguma, inclusive com `\n` inicial
    # fragmentado em token separado — A10) aciona `invalid_tool_call` sem vazar `<atem:` como texto:
    for deltas_isolado in (
        [" to=user<|message|><atem:function_calls>quebrado</atem:function_calls><|eot|>"],
        [" to=user<|message|>", "\n", "<atem:function_calls>", "quebrado", "</atem:function_calls><|eot|>"],
    ):
        evs_rec_isolado = _executar_fluxo(deltas_isolado, pedido_com_tools)
        assert [e for e in evs_rec_isolado if e["type"] == "text"] == []
        assert evs_rec_isolado[-1]["type"] == "error"
        assert evs_rec_isolado[-1]["reason"] == "invalid_tool_call"

    # Em `strict`, bloco isolado quebrado falha alto com `invalid_tool_call`, e bloco com prosa adjacente registra defeito
    # e preserva a explicação posterior sem descartá-la em silêncio:
    monkeypatch.setenv("LLM_HTTP_TOOL_POLICY", "strict")
    evs_strict_isolado = _executar_fluxo([" to=user<|message|><atem:function_calls>quebrado</atem:function_calls><|eot|>"], pedido_com_tools)
    assert evs_strict_isolado[-1]["type"] == "error"
    assert evs_strict_isolado[-1]["reason"] == "invalid_tool_call"
    assert evs_strict_isolado[-1]["tool_validation"]["rejected"] == 1

    for deltas_strict in (
        [f" to=user<|message|>{exemplo_com_prosa}<|eot|>"],
        [" to=user<|message|>Exemplo:\n", "<atem:function_calls>...</atem:function_calls>\nExplicação detalhada.<|eot|>"],
    ):
        evs_strict_prosa = _executar_fluxo(deltas_strict, pedido_com_tools)
        txt_strict = "".join(e["delta"] for e in evs_strict_prosa if e["type"] == "text")
        assert "Exemplo:" in txt_strict
        assert "Explicação detalhada." in txt_strict
        assert "<atem:function_calls>" not in txt_strict
        assert evs_strict_prosa[-1]["tool_validation"]["rejected"] == 1
        assert evs_strict_prosa[-1].get("tool_diagnostics")


def test_conferencia_a5_escopo_parada_residente_validado_na_largada(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Valida A5: `--stop-resident-on-exit` resolve `modelo_alvo` na largada, ignora `compartilhado.json` e nunca passa `None`.

    @param monkeypatch Fixture de monkeypatch do pytest.
    @param tmp_path Diretório temporário do pytest.
    @return None
    @llmdoc Garante recusa imediata com `SystemExit` antes de `criar_motor` quando `--engine-config` está ausente,
            corrompido, sem modelo ou apontando apenas ao espelho mutável `compartilhado.json`, e comprova que apagar ou
            sobrescrever o arquivo de configuração durante `run()` não altera o `modelo_alvo` parado no `finally`.
    """
    aberturas_motor: list[Any] = []
    paradas: list[tuple[Path, str | None]] = []

    class _MotorA5:
        """Dublê de motor real para verificar ordem de validação em `principal`.

        @llmdoc Registra abertura e desligamento sem tocar GPU.
        """

        def shut_down(self) -> None:
            """No-op no encerramento.

            @return None
            @llmdoc Satisfaz contrato opcional `shut_down`.
            """

    def _criar_motor_a5(*args: Any, **kwargs: Any) -> _MotorA5:
        """Registra tentativa de criação do motor.

        @param args Argumentos posicionais.
        @param kwargs Argumentos nomeados.
        @return _MotorA5 Instância simulada.
        @llmdoc Nunca deve ser chamado quando `--engine-config` falha na validação de `A5`.
        """
        aberturas_motor.append((args, kwargs))
        return _MotorA5()

    monkeypatch.setattr(srv_main, "criar_motor", _criar_motor_a5)
    monkeypatch.setattr(
        srv_main.modulo_residente,
        "parar_residente",
        lambda pasta, modelo_id=None: paradas.append((pasta, modelo_id)) or 0,
    )

    # 1) Arquivo inexistente ou JSON corrompido -> falha na largada sem abrir motor nem parar residente:
    with pytest.raises(SystemExit, match="cannot determine target model"):
        srv_main.principal(["--engine-config", str(tmp_path / "nao-existe.json"), "--stop-resident-on-exit"])
    cfg_invalido = tmp_path / "broken.json"
    cfg_invalido.write_text("{json quebrado", encoding="utf-8")
    with pytest.raises(SystemExit, match="cannot determine target model"):
        srv_main.principal(["--engine-config", str(cfg_invalido), "--stop-resident-on-exit"])
    assert aberturas_motor == []
    assert paradas == []

    # 2) Config manual que só aponta `compartilhado.json` (mesmo que `compartilhado.json` exista com outro modelo B!)
    #    é recusada na largada e jamais derruba B nem `modelo_id=None`:
    espelho_mutavel = tmp_path / "compartilhado.json"
    espelho_mutavel.write_text(json.dumps({"modelo": "mistral-5-nano"}), encoding="utf-8")
    cfg_so_espelho = tmp_path / "manual-shared.json"
    cfg_so_espelho.write_text(json.dumps({"compartilhado": str(espelho_mutavel)}), encoding="utf-8")
    with pytest.raises(SystemExit, match="compartilhado.json"):
        srv_main.principal(["--engine-config", str(cfg_so_espelho), "--stop-resident-on-exit"])
    assert aberturas_motor == []
    assert paradas == []

    # 3) Config válida identificada na largada, mas apagada/alterada para outro modelo enquanto `run()` executa:
    #    o `finally` usa o `modelo_alvo` imutável capturado antes de `run()` e nunca relê o disco!
    cfg_mutada = tmp_path / "engine-a.json"
    cfg_mutada.write_text(json.dumps({"identificador_posse": "qwen4-35b-a3b"}), encoding="utf-8")

    def _run_apaga_e_troca_cfg(_comp: Any, _opts: Any) -> int:
        """Simula mutação externa e remoção de `--engine-config` durante a vida do servidor HTTP.

        @param _comp Composição ignorada.
        @param _opts Opções ignoradas.
        @return int `0`.
        @llmdoc Sobrescreve com outro modelo e depois remove o arquivo antes do `finally`.
        """
        cfg_mutada.write_text(json.dumps({"modelo": "mistral-5-nano"}), encoding="utf-8")
        cfg_mutada.unlink()
        return 0

    monkeypatch.setattr(srv_main, "run", _run_apaga_e_troca_cfg)
    assert srv_main.principal(["--engine-config", str(cfg_mutada), "--stop-resident-on-exit"]) == 0
    assert len(aberturas_motor) == 1
    assert len(paradas) == 1
    assert paradas[0][1] == "qwen4-35b-a3b"


def test_conferencia_a6_falha_parar_residente_propaga_stderr_e_codigo_nao_zero(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Valida A6: falha em `parar_residente` escreve em `sys.stderr` e propaga código não-zero em `principal()`.

    @param monkeypatch Fixture de monkeypatch do pytest.
    @param capsys Captura de `stdout`/`stderr`.
    @param tmp_path Diretório temporário do pytest.
    @return None
    @llmdoc Verifica `SystemExit` com mensagem textual, `SystemExit` com código inteiro e `RuntimeError` inesperada,
            garantindo que o supervisor (`Lemonade`) nunca receba código `0` quando o residente permanece vivo.
    """
    class _MotorA6:
        """Dublê de motor para exercitar o encerramento de `principal`.

        @llmdoc Implementa `shut_down()` sem efeitos externos.
        """

        def shut_down(self) -> None:
            """No-op de desligamento.

            @return None
            @llmdoc Mantém foco na falha de `parar_residente`.
            """

    cfg = tmp_path / "cfg-a6.json"
    cfg.write_text(json.dumps({"modelo": "qwen4-35b-a3b"}), encoding="utf-8")
    monkeypatch.setattr(srv_main, "criar_motor", lambda *_a, **_kw: _MotorA6())
    monkeypatch.setattr(srv_main, "run", lambda _comp, _opts: 0)

    # 1) `SystemExit("the resident (PID 9999) is still running after the stop")` -> stderr + retorno 1:
    def _falhar_str(_pasta: Path, modelo_id: str | None = None) -> int:
        """Simula `SystemExit` com mensagem string levantada por `residente.parar_residente`.

        @param _pasta Pasta ignorada.
        @param modelo_id Modelo alvo.
        @return int Nunca retorna.
        @llmdoc Reproduz falha verificada de término do processo residente.
        """
        assert modelo_id == "qwen4-35b-a3b"
        raise SystemExit("the resident (PID 9999) is still running after the stop")

    monkeypatch.setattr(srv_main.modulo_residente, "parar_residente", _falhar_str)
    rc_str = srv_main.principal(["--engine-config", str(cfg), "--stop-resident-on-exit"])
    err_str = capsys.readouterr().err
    assert rc_str == 1
    assert "the resident (PID 9999) is still running after the stop" in err_str

    # 2) `SystemExit(4)` -> propaga código 4:
    def _falhar_cod(_pasta: Path, modelo_id: str | None = None) -> int:
        """Simula `SystemExit` com código numérico específico.

        @param _pasta Pasta ignorada.
        @param modelo_id Modelo alvo.
        @return int Nunca retorna.
        @llmdoc Confirma preservação do código inteiro não-zero.
        """
        assert modelo_id == "qwen4-35b-a3b"
        raise SystemExit(4)

    monkeypatch.setattr(srv_main.modulo_residente, "parar_residente", _falhar_cod)
    assert srv_main.principal(["--engine-config", str(cfg), "--stop-resident-on-exit"]) == 4
    capsys.readouterr()

    # 3) Exceção inesperada (`RuntimeError`) -> escreve em `stderr` e retorna `1`:
    def _falhar_exc(_pasta: Path, modelo_id: str | None = None) -> int:
        """Simula falha de E/S ao tentar parar o residente.

        @param _pasta Pasta ignorada.
        @param modelo_id Modelo alvo.
        @return int Nunca retorna.
        @llmdoc Exercita o ramo genérico fail-loud de `Exception`.
        """
        assert modelo_id == "qwen4-35b-a3b"
        raise RuntimeError("control pipe hung")

    monkeypatch.setattr(srv_main.modulo_residente, "parar_residente", _falhar_exc)
    rc_exc = srv_main.principal(["--engine-config", str(cfg), "--stop-resident-on-exit"])
    err_exc = capsys.readouterr().err
    assert rc_exc == 1
    assert "failed to stop resident for qwen4-35b-a3b: control pipe hung" in err_exc


def test_conferencia_a7_glimmer15_resposta_direta_nao_consome_thinking_budget() -> None:
    """Glimmer conta o corpo de self, nunca o cabeçalho ou a resposta pública."""
    import queue as fila_mod
    from napkin.server.motor.condutor_lote import OrcamentoRaciocinio, conduzir_sequencia
    from napkin.tokenizer_glimmer15 import ID_EOM, ID_MESSAGE, ID_START

    class _TokenizadorTabela:
        """Tokenizador determinístico por tabela de strings para testes unitários de `conduzir_sequencia`.

        @llmdoc Mapeia cada ID inteiro para um fragmento textual fixo, com `0` reservado para `<|eot|>` (EOS).
        """

        def __init__(self, fragmentos: list[str]) -> None:
            """Registra os fragmentos na ordem dos IDs `1..N`.

            @param fragmentos Lista de pedaços de texto gerados token a token.
            @return None
            @llmdoc O token `0` representa `<|eot|>` em `self.eos`.
            """
            self._mapa = {idx + 1: frag for idx, frag in enumerate(fragmentos)}
            self.eos = {0}

        def decodificar(self, ids: list[int]) -> str:
            """Concatena os fragmentos correspondentes a `ids`.

            @param ids Sequência de IDs gerados.
            @return str Texto decodificado.
            @llmdoc Simula `decodificar` com tokens especiais preservados (`<|message|>`, `<|eom|>`).
            """
            return "".join(self._mapa.get(int(i), "") for i in ids)

    class _SequenciaFalsa:
        """Sequência mínima compatível com `conduzir_sequencia`.

        @llmdoc Contém `caixa`, `vaga`, `maximo`, `ignorar_eos`, `logprobs`, `publicar` e `concluida`.
        """

        def __init__(self, ids: list[int], maximo: int = 512) -> None:
            """Entrega os IDs já selecionados pelo produtor, depois o EOS."""
            self.vaga = 0
            self.maximo = maximo
            self.ignorar_eos = False
            self.logprobs = 0
            self.publicar = None
            self.concluida = False
            self.caixa: fila_mod.Queue[Any] = fila_mod.Queue()
            self.caixa.put(("tokens", ids + [0], None))

    class _CondutorFalso:
        """Dublê de `CondutorLote` que publica o item terminal `concluida` ao encerrar a sequência.

        @llmdoc Evita threads em segundo plano nos testes unitários de `conduzir_sequencia`.
        """

        def encerrar(self, seq: _SequenciaFalsa) -> None:
            """Marca a sequência como concluída e deposita o evento `concluida` na caixa dela.

            @param seq Sequência sendo encerrada.
            @return None
            @llmdoc Idempotente caso chamado mais de uma vez no `finally`.
            """
            if not seq.concluida:
                seq.concluida = True
                seq.caixa.put(("concluida", {}, {"slot": 0}))

    def _rodar_glimmer(fragmentos: list[str], budget: int) -> tuple[str, dict[str, Any]]:
        """Exercita os mesmos IDs de controle do tokenizador real."""
        tok = _TokenizadorTabela(fragmentos)
        marcas = {'<|message|>': ID_MESSAGE, '<|start|>': ID_START, '<|eom|>': ID_EOM}
        tok._mapa.update({v: k for k, v in marcas.items()})
        controle = OrcamentoRaciocinio(budget, ID_EOM, glimmer=tok.decodificar)
        ids = [controle.consumir(marcas.get(frag, i)) for i, frag in enumerate(fragmentos, 1)]
        seq = _SequenciaFalsa(ids)
        cond = _CondutorFalso()
        evs = list(conduzir_sequencia(cond, seq, tok, []))
        texto = "".join(e["delta"] for e in evs if e["type"] == "text")
        fim = next(e for e in evs if e["type"] == "end")
        return texto, fim

    # 1) Resposta direta `to=user<|message|>` de 40 tokens com `thinking_budget=16` e `thinking_budget=2`:
    corpo_40 = [f" palavra{i}" for i in range(40)]
    for budget_teste in (16, 2):
        txt_user, fim_user = _rodar_glimmer([" to", "=user", "<|message|>"] + corpo_40, budget=budget_teste)
        assert fim_user["reason"] == "end_turn"
        assert "raciocinio_truncado" not in fim_user["metrics"]
        assert txt_user == " to=user<|message|>" + "".join(corpo_40)

    # 2) Resposta direta `to=commentary<|message|>` e `<|message|>` sem `to=`:
    for cab_tokens, prefixo_esp in (
        ([" to", "=commentary", "<|message|>"], " to=commentary<|message|>"),
        (["<|", "message|>"], "<|message|>"),
    ):
        txt_vis, fim_vis = _rodar_glimmer(cab_tokens + corpo_40, budget=8)
        assert fim_vis["reason"] == "end_turn"
        assert "raciocinio_truncado" not in fim_vis["metrics"]
        assert txt_vis == prefixo_esp + "".join(corpo_40)

    # 3) Pensamento real `to=self<|message|>` longo sem `<|eom|>` continua respeitando `thinking_budget=16`:
    pensamento_longo = [" to", "=self", "<|message|>"] + [f" p{i}" for i in range(16)]
    resposta = ['<|start|>', 'assistant to=user', '<|message|>', 'Answer']
    txt, fim = _rodar_glimmer(pensamento_longo + ['discarded'] + resposta, budget=16)
    assert fim['reason'] == 'end_turn'
    assert txt == ''.join(pensamento_longo) + '<|eom|>' + ''.join(resposta)

    # 4) Pensamento curto `to=self<|message|>...<|eom|>` seguido de resposta longa `to=user` de 40 tokens não trunca a resposta:
    fluxo_misto = (
        [" to", "=self", "<|message|>", " breve", "<|eom|>", "<|start|>", "assistant", " to=user", "<|message|>"]
        + corpo_40
    )
    txt_misto, fim_misto = _rodar_glimmer(fluxo_misto, budget=16)
    assert fim_misto["reason"] == "end_turn"
    assert "raciocinio_truncado" not in fim_misto["metrics"]
    assert txt_misto.endswith("".join(corpo_40))


def test_conferencia_a9_sigint_e_sigterm_ignorados_durante_limpeza(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Valida A9: tanto `SIGINT` quanto `SIGTERM` ficam em `SIG_IGN` durante a limpeza e são restaurados ao final.

    @param monkeypatch Fixture de monkeypatch do pytest.
    @param tmp_path Diretório temporário do pytest.
    @return None
    @llmdoc Envia `SIGINT` e `SIGTERM` reais ao próprio processo durante `coordenador.encerrar` (em `cli.serve`) e
            durante `shut_down`/`parar_residente` (em `napkin.server.__main__.principal`), provando que um segundo
            `Ctrl+C` jamais interrompe a descarga do residente nem deixa `SIG_IGN` vazado após o retorno.
    """
    import llm_http_server.app as app_http
    import napkin.residente as mod_res

    sinais_fora: list[int] = []

    def _sentinela_sigterm(num: int, _quadro: Any) -> None:
        """Handler sentinela de `SIGTERM` anterior à chamada.

        @param num Número do sinal.
        @param _quadro Quadro ignorado.
        @return None
        @llmdoc Verifica restauração exata ao final.
        """
        sinais_fora.append(num)

    def _sentinela_sigint(num: int, _quadro: Any) -> None:
        """Handler sentinela de `SIGINT` anterior à chamada.

        @param num Número do sinal.
        @param _quadro Quadro ignorado.
        @return None
        @llmdoc Levantaria falha se fosse invocado durante a limpeza.
        """
        sinais_fora.append(num)
        raise KeyboardInterrupt("unexpected SIGINT during cleanup")

    ant_term = signal.signal(signal.SIGTERM, _sentinela_sigterm)
    ant_int = signal.signal(signal.SIGINT, _sentinela_sigint)
    try:
        # 1) `cli.serve` (`_servir_modelos`):
        monkeypatch.setattr(cli, "RAIZ", tmp_path)
        monkeypatch.setattr(cli, "PASTA_DADOS_RESIDENTE", tmp_path / "residente")
        monkeypatch.setattr(cli, "PASTA_DADOS_MOTOR", tmp_path / "motor")
        monkeypatch.setattr(cli, "exigir_pacote_servidor", lambda: None)
        monkeypatch.setattr(mem_mod, "exigir_modo_memoria_unificada", lambda comando="napkin": None)
        monkeypatch.setattr(cli.variantes, "escrever_variantes", lambda: tmp_path / "variantes.json")
        monkeypatch.setattr(mod_res, "consultar_residentes_vivos", lambda _p: {})

        observados_cli: list[tuple[Any, Any]] = []

        class _RoteadorA9Sig:
            """Dublê mínimo de roteador multi-modelo.

            @llmdoc Implementa `stop_loads()` para `ControladorAtualizavel`.
            """

            def stop_loads(self) -> bool:
                """Permite bloqueio de cargas.

                @return bool `True`.
                @llmdoc Sem carga ativa.
                """
                return True

        class _CoordenadorA9Sig:
            """Dublê de coordenador que dispara `SIGINT` e `SIGTERM` durante `encerrar()`.

            @llmdoc Comprova `SIG_IGN` nos dois sinais durante toda a limpeza.
            """

            def __init__(self, **_kw: Any) -> None:
                """Inicializa dublê.

                @param _kw Ignorado.
                @return None
                @llmdoc Construtor compatível.
                """

            def iniciar(self, _modelos: list[str], **_kw: Any) -> _RoteadorA9Sig:
                """Retorna roteador simulado.

                @param _modelos Ignorado.
                @param _kw Ignorado.
                @return _RoteadorA9Sig Roteador falso.
                @llmdoc Simula subida.
                """
                return _RoteadorA9Sig()

            def perfis_catalogo(self, _cache: bool = False) -> dict[str, Any]:
                """Devolve mapa vazio.

                @param _cache Ignorado.
                @return dict[str, Any] Mapa vazio.
                @llmdoc Satisfaz controlador.
                """
                return {}

            def receitas(self) -> list[tuple[str, list[str]]]:
                """Devolve lista vazia de receitas.

                @return list[tuple[str, list[str]]] Vazia.
                @llmdoc Satisfaz registro.
                """
                return []

            def encerrar(self, *, parar_residentes: bool = False) -> None:
                """Verifica `SIG_IGN` em `SIGTERM` e `SIGINT` e dispara ambos os sinais ao processo atual.

                @param parar_residentes Deve ser `True`.
                @return None
                @llmdoc Em POSIX envia `SIGINT` e `SIGTERM` reais via `os.kill`.
                """
                assert parar_residentes is True
                observados_cli.append((signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)))
                if os.name != "nt":
                    os.kill(os.getpid(), signal.SIGINT)
                    os.kill(os.getpid(), signal.SIGTERM)

        monkeypatch.setattr(coord_mod, "CoordenadorMultimodelo", _CoordenadorA9Sig)
        monkeypatch.setattr(app_http, "run", lambda _comp, _opts: 0)
        args_cli = cli.montar_argumentos().parse_args(["serve", "qwen4-35b-a3b", "--stop-resident-on-exit"])
        assert cli.serve(args_cli) == 0
        assert observados_cli == [(signal.SIG_IGN, signal.SIG_IGN)]
        assert sinais_fora == []
        assert signal.getsignal(signal.SIGTERM) is _sentinela_sigterm
        assert signal.getsignal(signal.SIGINT) is _sentinela_sigint

        # 2) `napkin.server.__main__.principal`:
        observados_srv: list[tuple[Any, Any]] = []

        class _MotorA9Sig:
            """Dublê de motor que inspeciona `SIGTERM` e `SIGINT` durante `shut_down()`.

            @llmdoc Confirma proteção ativa antes mesmo de `parar_residente`.
            """

            def shut_down(self) -> None:
                """Registra tratadores vigentes durante `shut_down()`.

                @return None
                @llmdoc Guarda par `(SIGTERM, SIGINT)` em `observados_srv`.
                """
                observados_srv.append((signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)))

        def _parar_residente_a9(_pasta: Path, modelo_id: str | None = None) -> int:
            """Verifica `SIG_IGN` e envia `SIGINT` + `SIGTERM` durante `parar_residente`.

            @param _pasta Pasta ignorada.
            @param modelo_id Modelo esperado (`'qwen4-35b-a3b'`).
            @return int `0`.
            @llmdoc Prova que segundo Ctrl+C não interrompe `parar_residente`.
            """
            assert modelo_id == "qwen4-35b-a3b"
            observados_srv.append((signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)))
            if os.name != "nt":
                os.kill(os.getpid(), signal.SIGINT)
                os.kill(os.getpid(), signal.SIGTERM)
            return 0

        monkeypatch.setattr(srv_main, "criar_motor", lambda *_a, **_kw: _MotorA9Sig())
        monkeypatch.setattr(srv_main, "run", lambda _comp, _opts: 0)
        monkeypatch.setattr(srv_main.modulo_residente, "parar_residente", _parar_residente_a9)
        cfg_srv = tmp_path / "cfg-a9-sig.json"
        cfg_srv.write_text(json.dumps({"modelo": "qwen4-35b-a3b"}), encoding="utf-8")
        assert srv_main.principal(["--engine-config", str(cfg_srv), "--stop-resident-on-exit"]) == 0
        assert observados_srv == [(signal.SIG_IGN, signal.SIG_IGN), (signal.SIG_IGN, signal.SIG_IGN)]
        assert sinais_fora == []
        assert signal.getsignal(signal.SIGTERM) is _sentinela_sigterm
        assert signal.getsignal(signal.SIGINT) is _sentinela_sigint
    finally:
        signal.signal(signal.SIGINT, ant_int)
        signal.signal(signal.SIGTERM, ant_term)


class _SaidaCapturada(NamedTuple):
    """Par `(out, err)` retornado por `_CapsysUnittest.readouterr()`.

    @llmdoc Espelha `pytest.CaptureResult` para execução sob `python -m unittest`.
    """

    out: str
    err: str


class _CapsysUnittest:
    """Captura `sys.stdout` e `sys.stderr` em memória durante um teste executado via `unittest`.

    @llmdoc Substitui `capsys` do pytest sem dependências externas.
    """

    def __init__(self) -> None:
        """Inicia os buffers e redireciona `sys.stdout`/`sys.stderr`.

        @return None
        @llmdoc Salva os streams originais para restauração determinística em `fechar()`.
        """
        self._stdout_original = sys.stdout
        self._stderr_original = sys.stderr
        self._buf_out = io.StringIO()
        self._buf_err = io.StringIO()
        sys.stdout = self._buf_out
        sys.stderr = self._buf_err

    def readouterr(self) -> _SaidaCapturada:
        """Lê e esvazia o conteúdo acumulado em `stdout` e `stderr`.

        @return _SaidaCapturada Tupla `(out, err)`.
        @llmdoc Reinicia os buffers internos a cada leitura, igual ao `capsys.readouterr()`.
        """
        saida = _SaidaCapturada(self._buf_out.getvalue(), self._buf_err.getvalue())
        self._buf_out = io.StringIO()
        self._buf_err = io.StringIO()
        sys.stdout = self._buf_out
        sys.stderr = self._buf_err
        return saida

    def fechar(self) -> None:
        """Restaura `sys.stdout` e `sys.stderr` originais.

        @return None
        @llmdoc Chamado no `finally` de cada caso adaptado para `unittest`.
        """
        sys.stdout = self._stdout_original
        sys.stderr = self._stderr_original


class _MonkeyPatchUnittest:
    """Substituto leve de `pytest.MonkeyPatch` para execução via `python -m unittest`.

    @llmdoc Empilha alterações de atributos e variáveis de ambiente e desfaz todas em ordem reversa ao final do teste.
    """

    def __init__(self) -> None:
        """Inicializa a pilha de reversões.

        @return None
        @llmdoc Guarda callables sem argumentos executados em `desfazer()`.
        """
        self._reversoes: list[Any] = []

    def setattr(self, alvo: Any, nome: str, valor: Any) -> None:
        """Substitui `getattr(alvo, nome)` por `valor`, registrando a restauração.

        @param alvo Objeto ou módulo a modificar.
        @param nome Nome do atributo.
        @param valor Novo valor temporário.
        @return None
        @llmdoc Restaura o atributo original (ou `delattr` se não existia) em `desfazer()`.
        """
        tinha = hasattr(alvo, nome)
        anterior = getattr(alvo, nome, None)
        setattr(alvo, nome, valor)
        self._reversoes.append(lambda: setattr(alvo, nome, anterior) if tinha else delattr(alvo, nome))

    def setenv(self, nome: str, valor: str) -> None:
        """Define variável de ambiente temporária.

        @param nome Nome da variável.
        @param valor Valor em string.
        @return None
        @llmdoc Restaura valor prévio ou remove a variável em `desfazer()`.
        """
        anterior = os.environ.get(nome)
        os.environ[nome] = str(valor)
        self._reversoes.append(
            lambda: os.environ.__setitem__(nome, anterior) if anterior is not None else os.environ.pop(nome, None)
        )

    def delenv(self, nome: str, raising: bool = True) -> None:
        """Remove variável de ambiente temporariamente.

        @param nome Nome da variável.
        @param raising Quando verdadeiro, levanta `KeyError` se ausente.
        @return None
        @llmdoc Restaura o valor original em `desfazer()`.
        """
        if nome not in os.environ:
            if raising:
                raise KeyError(nome)
            return
        anterior = os.environ.pop(nome)
        self._reversoes.append(lambda: os.environ.__setitem__(nome, anterior))

    def desfazer(self) -> None:
        """Reverte todas as modificações registradas em ordem LIFO.

        @return None
        @llmdoc Executado sempre no `finally` do adaptador `unittest`.
        """
        while self._reversoes:
            self._reversoes.pop()()


def load_tests(
    _loader: unittest.TestLoader,
    _standard_tests: unittest.TestSuite,
    _pattern: str | None,
) -> unittest.TestSuite:
    """Protocolo padrão do `unittest` para descobrir e rodar todas as funções `test_*` deste módulo sem `pytest`.

    @param _loader Carregador do `unittest` (ignorado).
    @param _standard_tests Suíte padrão inicial (ignorada).
    @param _pattern Padrão de filtro (ignorado).
    @return unittest.TestSuite Suíte contendo todos os testes `test_*` deste arquivo injetados com fixtures equivalentes.
    @llmdoc Ignorado pelo `pytest` (que usa seu próprio coletor) e acionado automaticamente por
            `python -m unittest tests.test_lemonade`.
    """
    suite = unittest.TestSuite()
    modulo_atual = sys.modules[__name__]
    for nome_attr, obj in sorted(vars(modulo_atual).items()):
        if not (nome_attr.startswith("test_") and callable(obj)):
            continue
        parametros = tuple(inspect.signature(obj).parameters)

        def _criar_execucao(funcao: Any, nomes_params: tuple[str, ...]):
            """Cria wrapper sem argumentos que injeta `monkeypatch`, `capsys` e `tmp_path` para `FunctionTestCase`.

            @param funcao Função `test_*` alvo.
            @param nomes_params Nomes dos parâmetros declarados na assinatura de `funcao`.
            @return Any Função `() -> None` pronta para `unittest.FunctionTestCase`.
            @llmdoc Garante isolamento de diretório temporário e reversão completa de mocks por teste.
            """
            def _rodar() -> None:
                """Executa `funcao` com recursos temporários isolados.

                @return None
                @llmdoc Limpa `capsys`, `monkeypatch` e `TemporaryDirectory` em `finally`.
                """
                with tempfile.TemporaryDirectory() as dir_tmp:
                    mp = _MonkeyPatchUnittest()
                    cap = _CapsysUnittest() if "capsys" in nomes_params else None
                    try:
                        disponiveis: dict[str, Any] = {
                            "monkeypatch": mp,
                            "tmp_path": Path(dir_tmp),
                            "capsys": cap,
                        }
                        kwargs = {p: disponiveis[p] for p in nomes_params}
                        funcao(**kwargs)
                    finally:
                        if cap is not None:
                            cap.fechar()
                        mp.desfazer()

            _rodar.__name__ = funcao.__name__
            return _rodar

        suite.addTest(unittest.FunctionTestCase(_criar_execucao(obj, parametros)))
    return suite
