"""Ponto de entrada do servidor HTTP do NAPKIN.

Responsabilidades:
- Ler as opções do motor e somar a elas as do servidor (`llm_http_server.app.add_options`).
- Montar o motor, o catálogo dos modelos e os leitores de métricas numa `Composition` e entregá-la ao `llm_http_server`, que
  abre a sessão do motor antes de atender e serve até Ctrl+C ou SIGTERM.

Uso: `python -m napkin.server --engine-config <JSON>` ou `python -m napkin.server --simulated`.

@package napkin.server.__main__
@llmdoc O `napkin serve` só executa este módulo, como processo filho, com `--engine-config` ou `--simulated`; o serviço
        que carrega e troca modelos roda no processo da CLI.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import sys
from pathlib import Path
from typing import Callable

from llm_http_server.app import add_options, options_from, run
from llm_http_server.contract import Brand, Composition, MetricsReader

from .. import residente as modulo_residente
from ..estado_atualizacao import EstadoIndeterminado, registrar_servidor
from .catalogo_modelos import ControladorCatalogo
from .motor import VAGAS_START, criar_motor

BANCO_PADRAO = os.path.join("dados", "metricas.sqlite")
MARCA = Brand(name="NAPKIN", letter="N", storage_prefix="mk395", extension_key="x_napkin",
              token_variables=("NAPKIN_API_TOKEN",))
"""O prefixo é o das conversas e do tema que os navegadores já guardam."""


class _SinalEncerramentoServidor(BaseException):
    """Interrupção controlada de `SIGTERM` antes da abertura do laço HTTP, garantindo a execução do `finally`.

    @llmdoc Capturada exclusivamente na fronteira de `principal` para devolver saída limpa `0` após parar o residente.
    """


class ControladorAtualizavel(ControladorCatalogo):
    """Catálogo dos modelos que também encerra o servidor para o `napkin update`.

    @llmdoc Expõe o endereço vinculado e o pedido gracioso de parada ao vigia de `estado_atualizacao.registrar_servidor`.
    """

    def __init__(self, perfis_vivos: Callable | None = None, parar_cargas: Callable[[], bool] | None = None) -> None:
        """Guarda como recusar cargas novas.

        @param perfis_vivos O de `ControladorCatalogo`.
        @param parar_cargas `MultiEngineRouter.stop_loads`: falso com uma carga em curso; None no servidor de um motor só.
        @return None
        @llmdoc Repassa `perfis_vivos` à classe base, retém `parar_cargas` para bloquear novas cargas durante update e
                inicia `encerrado_para_atualizacao = False`.
        """
        super().__init__(perfis_vivos)
        self._parar_cargas = parar_cargas
        self.encerrado_para_atualizacao = False

    def endereco_atualizacao(self) -> tuple[str, int] | None:
        """Informa o par `(host, porta)` em que o servidor HTTP está escutando.

        @return tuple[str, int] | None Endereço ativo, ou `None` antes do bind.
        @llmdoc Consultado periodicamente pelo vigia de atualização para publicar a porta viva.
        """
        if self._controle is None:
            return None
        host, porta = self._controle.server_address[:2]
        return host, porta

    def encerrar_para_atualizacao(self) -> bool:
        """Solicita o encerramento gracioso do servidor HTTP para atualização, quando não há carga em andamento.

        @return bool Verdadeiro quando o pedido de parada foi aceito; falso antes do bind ou durante uma carga.
        @llmdoc Marca `encerrado_para_atualizacao = True` antes de invocar `request_stop(0)` no controle vinculado do
                `llm_http_server`, preservando o residente vivo durante paradas somente do HTTP (`napkin update`).
        """
        if self._controle is None or (self._parar_cargas is not None and not self._parar_cargas()):
            return False
        self.encerrado_para_atualizacao = True
        self._controle.request_stop(0)
        return True

    def atendeu(self, codigo: int | None) -> bool:
        """Diz se o servidor chegou a atender.

        @param codigo Código devolvido por `llm_http_server.app.run`; None se uma exceção ou um sinal o interrompeu.
        @return bool Falso com a porta em uso, a configuração recusada ou a sessão do motor que não abriu.
        @llmdoc O `run` só devolve 0 depois de abrir a porta: toda recusa de subida sai com outro código.
        """
        return codigo == 0 or (codigo is None and self._controle is not None)


def _extrair_modelo_configuracao(caminho_config: str | None) -> str | None:
    """Extrai o `modelo_id` confiável associado ao JSON de `--engine-config` para parada escopada do residente.

    @param caminho_config Caminho do arquivo JSON passado em `--engine-config`, ou `None`.
    @return str | None Identificador validado do modelo (`modelo_id`), ou `None` quando a configuração não o declara.
    @throws ValueError Se o arquivo `--engine-config` não puder ser lido, não contiver objeto JSON válido ou apresentar
            manifestos/registros específicos corrompidos ou conflitantes.
    @llmdoc Consulta na ordem: chaves diretas (`modelo`, `identificador_posse`), `manifesto_referencia` gravado por
            `pacote.montar_configuracao` (`cli.configuracao_do_modelo`) e o registro por modelo `<modelo_id>.json`
            apontado por `registro_residente` / `compartilhado`. Ignora deliberadamente o espelho global mutável
            `compartilhado.json`, que pode ser reconciliado para outro residente durante a execução.
    """
    if not caminho_config:
        return None
    arq_cfg = Path(caminho_config)
    try:
        dados_cfg = json.loads(arq_cfg.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as erro:
        raise ValueError(f"cannot read engine configuration {arq_cfg}: {erro}") from erro
    if not isinstance(dados_cfg, dict):
        raise ValueError(f"engine configuration {arq_cfg} must contain a JSON object")

    def _validar_id(valor: object) -> str | None:
        """Valida `valor` como identificador de registro de modelo do residente.

        @param valor Candidato lido da configuração, manifesto ou registro.
        @return str | None Identificador limpo ou `None` quando inválido.
        @llmdoc Reutiliza `modulo_residente.validar_identificador_registro_modelo` sem propagar `ValueError`.
        """
        if not isinstance(valor, str):
            return None
        try:
            return modulo_residente.validar_identificador_registro_modelo(valor)
        except ValueError:
            return None

    erros_fontes: list[str] = []
    for chave_direta in ("modelo", "identificador_posse"):
        bruto_direto = dados_cfg.get(chave_direta)
        if bruto_direto is None:
            continue
        if (validado := _validar_id(bruto_direto)) is not None:
            return validado
        erros_fontes.append(f"invalid {chave_direta}={bruto_direto!r}")

    candidatos_manifesto: list[str] = []
    if isinstance(dados_cfg.get("manifesto_referencia"), str):
        candidatos_manifesto.append(dados_cfg["manifesto_referencia"])
    perfis_vagas = dados_cfg.get("perfis_vagas")
    if isinstance(perfis_vagas, dict):
        for entrada_perfil in perfis_vagas.values():
            if isinstance(entrada_perfil, dict) and isinstance(entrada_perfil.get("manifesto_referencia"), str):
                candidatos_manifesto.append(entrada_perfil["manifesto_referencia"])
    for ref_man in candidatos_manifesto:
        arq_man = Path(ref_man)
        if not arq_man.is_absolute():
            arq_man = arq_cfg.parent / arq_man
        try:
            dados_man = json.loads(arq_man.read_text(encoding="utf-8"))
        except (OSError, ValueError) as erro:
            erros_fontes.append(f"manifest {arq_man}: {erro}")
            continue
        if isinstance(dados_man, dict) and (validado := _validar_id(dados_man.get("modelo"))) is not None:
            return validado

    for chave_reg in ("registro_residente", "compartilhado"):
        ref_reg = dados_cfg.get(chave_reg)
        if not isinstance(ref_reg, str) or not ref_reg.strip():
            continue
        arq_reg = Path(ref_reg)
        if not arq_reg.is_absolute():
            arq_reg = arq_cfg.parent / arq_reg
        if arq_reg.name.lower() == modulo_residente.NOME_REGISTRO.lower():
            continue
        stem_id = _validar_id(arq_reg.stem) if arq_reg.suffix.lower() == ".json" else None
        if arq_reg.is_file():
            try:
                dados_reg = json.loads(arq_reg.read_text(encoding="utf-8"))
            except (OSError, ValueError) as erro:
                erros_fontes.append(f"resident registry {arq_reg}: {erro}")
                continue
            if isinstance(dados_reg, dict) and (validado := _validar_id(dados_reg.get("modelo"))) is not None:
                if stem_id is not None and stem_id.lower() != validado.lower():
                    raise ValueError(
                        f"resident registry {arq_reg} stem {stem_id!r} conflicts with field modelo={validado!r}"
                    )
                return validado
        if not arq_reg.exists() and stem_id is not None:
            return stem_id

    if erros_fontes:
        raise ValueError("; ".join(erros_fontes))
    return None


def leitores_de_metricas() -> tuple[MetricsReader, ...]:
    """Leitores das métricas da máquina: typeperf e ADL no Windows, `/proc` e sysfs no Linux.

    @return tuple[MetricsReader, ...] Leitores compatíveis com o sistema operacional corrente.
    @llmdoc Importa o leitor específico da plataforma sob demanda para não carregar dependências de outro SO.
    """
    if sys.platform == "win32":
        from .metricas.sistema import LeitorWindows

        return (LeitorWindows(),)
    from llm_http_server.metrics.linux_readers import AmdSysfsReader, LinuxHostReader

    return AmdSysfsReader(), LinuxHostReader()


def principal(argumentos: list[str] | None = None) -> int:
    """Monta as peças e serve.

    @param argumentos Lista de argumentos (None usa `sys.argv`).
    @return int Código de saída do processo (`llm_http_server.app.run`, ou código não-zero se `parar_residente` falhar).
    @throws SystemExit Opção inválida ou `--stop-resident-on-exit` sem `modelo_id` identificável em `--engine-config`.
    @llmdoc Sem `--slots`, o motor real usa a chave `vagas` da configuração (ausente, 1) e o simulado atende uma
            requisição por vez. Com `--stop-resident-on-exit`, valida e fixa `modelo_alvo` na largada antes de abrir o
            motor, protege a limpeza no `finally` com `SIG_IGN` tanto em `SIGTERM` quanto em `SIGINT`, nunca invoca
            `parar_residente(..., modelo_id=None)` e propaga falha de descarga em `sys.stderr` com código não-zero. O
            residente já estava na memória antes deste servidor, que só o para se chegou a atender.
    """
    analisador = argparse.ArgumentParser(prog="python -m napkin.server", description="HTTP server of the NAPKIN engine.")
    motor = analisador.add_mutually_exclusive_group(required=True)
    motor.add_argument("--engine-config", metavar="FILE", help="engine configuration JSON: serve the real engine")
    motor.add_argument("--simulated", action="store_true", help="serve the simulated engine (no GPU)")
    analisador.add_argument("--slots", type=int, choices=VAGAS_START,
                            help="concurrent requests: with the real engine, overrides the configuration and picks its slot "
                                 "profile; with the simulated one, 2 or 4 starts the batched simulator")
    analisador.add_argument("--stop-resident-on-exit", dest="stop_resident_on_exit", action="store_true", default=False,
                            help="stop running napkin-resident process(es) and release all GPU/NPU memory when the server exits")
    add_options(analisador, BANCO_PADRAO)
    opcoes = analisador.parse_args(argumentos)
    raiz_projeto = Path(__file__).resolve().parents[2]
    parar_na_saida = bool(opcoes.stop_resident_on_exit and not opcoes.simulated)
    modelo_alvo: str | None = None
    if parar_na_saida:
        try:
            modelo_alvo = _extrair_modelo_configuracao(opcoes.engine_config)
        except (OSError, ValueError, TypeError) as erro:
            raise SystemExit(
                f"--stop-resident-on-exit cannot determine target model from --engine-config: {erro}"
            ) from None
        if modelo_alvo is None:
            raise SystemExit(
                f"--stop-resident-on-exit requires --engine-config ({opcoes.engine_config}) to identify a specific "
                "model (via 'modelo', 'identificador_posse', 'manifesto_referencia', or a per-model resident "
                "registry '<model>.json'; the mutable shared mirror 'compartilhado.json' is not sufficient)"
            )

    controlador = ControladorAtualizavel()
    sigterm_anterior = None
    instalou_sigterm = False
    if parar_na_saida and hasattr(signal, "SIGTERM"):
        try:
            def _tratar_sigterm(_sinal, _quadro) -> None:
                """Solicita parada graciosa ao laço HTTP ou interrompe a inicialização antes do bind.

                @param _sinal Número do sinal recebido (`SIGTERM`).
                @param _quadro Quadro de execução atual (ignorado).
                @return None
                @throws _SinalEncerramentoServidor Quando o controle HTTP ainda não foi vinculado.
                @llmdoc Garante que o bloco `finally` de `principal` sempre execute ao receber `SIGTERM`.
                """
                if controlador._controle is not None:
                    controlador._controle.request_stop(0)
                    return
                raise _SinalEncerramentoServidor()

            sigterm_anterior = signal.signal(signal.SIGTERM, _tratar_sigterm)
            instalou_sigterm = True
        except ValueError:
            instalou_sigterm = False

    instancia = None
    codigo_saida: int | None = None
    falha_parada_codigo: int | None = None
    try:
        if opcoes.simulated:
            instancia = criar_motor("simulado", opcoes.slots)
        else:
            instancia = criar_motor("real", opcoes.slots, configuracao=opcoes.engine_config)
        with contextlib.ExitStack() as pilha:
            try:
                pilha.enter_context(registrar_servidor(raiz_projeto,
                                                      sys.argv[1:] if argumentos is None else argumentos,
                                                      opcoes, controlador))
            except (EstadoIndeterminado, OSError, ValueError, KeyError) as erro:
                print(f"napkin: could not register HTTP for automatic updates: {erro}", file=sys.stderr, flush=True)
            codigo_saida = run(Composition(brand=MARCA, engine=instancia, switch=controlador,
                                           readers=leitores_de_metricas()), options_from(opcoes))
    except _SinalEncerramentoServidor:
        pass
    except SystemExit as saida_explicita:
        cod_s = saida_explicita.code
        if not (cod_s is None or (isinstance(cod_s, int) and not isinstance(cod_s, bool) and cod_s == 0)):
            raise
    finally:
        protegeu_sigterm = False
        if instalou_sigterm:
            try:
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                protegeu_sigterm = True
            except ValueError:
                protegeu_sigterm = False
        elif parar_na_saida and hasattr(signal, "SIGTERM"):
            try:
                sigterm_anterior = signal.signal(signal.SIGTERM, signal.SIG_IGN)
                protegeu_sigterm = True
            except ValueError:
                protegeu_sigterm = False
        sigint_anterior = None
        protegeu_sigint = False
        if parar_na_saida and hasattr(signal, "SIGINT"):
            try:
                sigint_anterior = signal.signal(signal.SIGINT, signal.SIG_IGN)
                protegeu_sigint = True
            except ValueError:
                protegeu_sigint = False
        try:
            if parar_na_saida and instancia is not None:
                if hasattr(instancia, "shut_down"):
                    with contextlib.suppress(Exception):
                        instancia.shut_down()
                if (controlador.atendeu(codigo_saida) and not controlador.encerrado_para_atualizacao
                        and modelo_alvo is not None):
                    try:
                        modulo_residente.parar_residente(
                            raiz_projeto / "dados" / "residente",
                            modelo_id=modelo_alvo,
                        )
                    except SystemExit as erro_parada:
                        cod = erro_parada.code
                        if isinstance(cod, str):
                            if cod:
                                print(cod, file=sys.stderr, flush=True)
                            falha_parada_codigo = 1
                        elif isinstance(cod, int) and not isinstance(cod, bool):
                            falha_parada_codigo = cod if cod != 0 else 1
                        elif cod is None:
                            falha_parada_codigo = 1
                        else:
                            print(str(cod), file=sys.stderr, flush=True)
                            falha_parada_codigo = 1
                    except Exception as erro_parada:
                        print(
                            f"napkin: failed to stop resident for {modelo_alvo}: {erro_parada}",
                            file=sys.stderr,
                            flush=True,
                        )
                        falha_parada_codigo = 1
        finally:
            if protegeu_sigint:
                signal.signal(signal.SIGINT, sigint_anterior)
            if protegeu_sigterm or instalou_sigterm:
                with contextlib.suppress(ValueError):
                    signal.signal(signal.SIGTERM, sigterm_anterior)
    if falha_parada_codigo is not None and not codigo_saida:
        return falha_parada_codigo
    return codigo_saida or 0


if __name__ == "__main__":
    sys.exit(principal())
