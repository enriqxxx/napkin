"""Ponto de entrada do servidor HTTP do NAPKIN.

Responsabilidades:
- Ler as opções do motor e somar a elas as do servidor (`llm_http_server.app.add_options`).
- Montar o motor, a troca de modelo e os leitores de métricas numa `Composition` e entregá-la ao `llm_http_server`, que
  abre a sessão do motor antes de atender e serve até Ctrl+C, SIGTERM ou uma troca de modelo.

Uso: `python -m napkin.server --engine-config <JSON>` ou `python -m napkin.server --simulated`.

@package napkin.server.__main__
@llmdoc O `napkin serve` executa este módulo como processo filho e lê o código de saída: CODIGO_SAIDA_TROCA pede a troca
        de modelo gravada no arquivo de estado.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import threading
from pathlib import Path

from llm_http_server.app import add_options, options_from, run
from llm_http_server.contract import Brand, Composition, MetricsReader, ModelSwitchError

from ..estado_atualizacao import EstadoIndeterminado, registrar_servidor
from .catalogo_modelos import ControladorTrocaModelo
from .motor import VAGAS_START, criar_motor

BANCO_PADRAO = os.path.join("dados", "metricas.sqlite")
MARCA = Brand(name="NAPKIN", letter="N", storage_prefix="mk395", extension_key="x_napkin",
              token_variables=("NAPKIN_API_TOKEN",))
"""O prefixo é o das conversas e do tema que os navegadores já guardam."""


class ControladorAtualizavel(ControladorTrocaModelo):
    """Exclui a troca de modelo enquanto o servidor está sendo drenado para atualizar."""

    def __init__(self):
        super().__init__()
        self._trava_atualizacao = threading.Lock()
        self._encerrando = False

    def request_switch(self, body: dict) -> tuple[int, dict]:
        with self._trava_atualizacao:
            if self._encerrando:
                raise ModelSwitchError(409, "The server is shutting down for an update.")
            return super().request_switch(body)

    def endereco_atualizacao(self) -> tuple[str, int] | None:
        if self._controle is None:
            return None
        host, porta = self._controle.server_address[:2]
        return host, porta

    def encerrar_para_atualizacao(self) -> bool:
        with self._trava_atualizacao:
            if self._controle is None:
                return False
            estado = self.switch_state(self._controle.state())
            if (estado.get("in_progress")
                    or (estado.get("phase") in ("error", "expired") and not estado.get("production"))):
                return False
            self._encerrando = True
            self._controle.request_stop(0)
            return True


def leitores_de_metricas() -> tuple[MetricsReader, ...]:
    """Leitores das métricas da máquina: typeperf e ADL no Windows, `/proc` e sysfs no Linux."""
    if sys.platform == "win32":
        from .metricas.sistema import LeitorWindows

        return (LeitorWindows(),)
    from llm_http_server.metrics.linux_readers import AmdSysfsReader, LinuxHostReader

    return AmdSysfsReader(), LinuxHostReader()


def principal(argumentos: list[str] | None = None) -> int:
    """Monta as peças e serve.

    @param argumentos Lista de argumentos (None usa `sys.argv`).
    @return Código de saída do processo (`llm_http_server.app.run`).
    @throws SystemExit Opção inválida.
    @llmdoc Sem `--slots`, o motor real usa a chave `vagas` da configuração (ausente, 1) e o simulado atende uma
            requisição por vez.
    """
    analisador = argparse.ArgumentParser(prog="python -m napkin.server", description="HTTP server of the NAPKIN engine.")
    motor = analisador.add_mutually_exclusive_group(required=True)
    motor.add_argument("--engine-config", metavar="FILE", help="engine configuration JSON: serve the real engine")
    motor.add_argument("--simulated", action="store_true", help="serve the simulated engine (no GPU)")
    analisador.add_argument("--slots", type=int, choices=VAGAS_START,
                            help="concurrent requests: with the real engine, overrides the configuration and picks its slot "
                                 "profile; with the simulated one, 2 or 4 starts the batched simulator")
    add_options(analisador, BANCO_PADRAO)
    opcoes = analisador.parse_args(argumentos)
    if opcoes.simulated:
        instancia = criar_motor("simulado", opcoes.slots)
    else:
        instancia = criar_motor("real", opcoes.slots, configuracao=opcoes.engine_config)
    controlador = ControladorAtualizavel()
    with contextlib.ExitStack() as pilha:
        try:
            pilha.enter_context(registrar_servidor(Path(__file__).resolve().parents[2],
                                                  sys.argv[1:] if argumentos is None else argumentos,
                                                  opcoes, controlador))
        except (EstadoIndeterminado, OSError, ValueError, KeyError) as erro:
            print(f"napkin: could not register HTTP for automatic updates: {erro}", file=sys.stderr, flush=True)
        return run(Composition(brand=MARCA, engine=instancia, switch=controlador,
                               readers=leitores_de_metricas()), options_from(opcoes))


if __name__ == "__main__":
    sys.exit(principal())
