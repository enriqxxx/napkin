"""Troca de modelo pública do `napkin serve`: o catálogo que o servidor oferece e a troca pedida pelo `/chat`.

Responsabilidades:
- Gravar o catálogo da troca (`dados\\motor\\catalogo-troca.json`): os modelos baixados com o motor instalado, cada
  um nos modos do catálogo dos modelos, com as combinações medidas no molde; no modelo carregado, só as que cabem na
  memória livre ficam trocáveis.
- Fazer a troca quando o servidor sai com CODIGO_SAIDA_TROCA: ler o destino do arquivo de estado, parar e subir o
  residente quando o modelo ou o modo mudam, montar a configuração do perfil e devolver ao `napkin serve` o que ele
  precisa para subir o servidor de novo, gravando as fases no mesmo arquivo que o modal do `/chat` acompanha.
- Voltar à origem, com o erro gravado, quando a troca falha (por exemplo um perfil que não cabe depois da carga).

100% Windows: nada de WSL nem roteiro; é o próprio processo do `napkin serve`, no console de quem o abriu.

@package napkin.troca
@llmdoc As constantes do protocolo entre a CLI e o servidor (código de saída, variável do lançador, formato do
        catálogo e arquivos) moram aqui, num módulo sem dependências pesadas, e o servidor as importa daqui.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import variantes
from .plataforma import memoria_host_livre

RAIZ = Path(__file__).resolve().parent.parent
CODIGO_SAIDA_TROCA = 75
"""Código de saída do servidor que pede ao `napkin serve` a troca gravada no arquivo de estado."""
VARIAVEL_LANCADOR = "NAPKIN_SWITCH_LAUNCHER"
"""Variável de ambiente que o `napkin serve` põe em 1 para o servidor: ele roda sob o `napkin serve`."""
VARIAVEL_CATALOGO = "NAPKIN_CATALOG_PATH"
"""Variável de ambiente com o caminho do catálogo da troca, lida pelo servidor (`catalogo_modelos`)."""
FORMATO_CATALOGO_PUBLICO = "napkin-troca-publica-1"
"""Valor de `formato` do catálogo da troca pública."""
CAMINHO_CATALOGO = RAIZ / "dados" / "motor" / "catalogo-troca.json"
"""Catálogo da troca, regravado a cada subida do servidor pelo `napkin serve`."""
CAMINHO_ESTADO = RAIZ / "dados" / "troca-modelo-estado.json"
"""Estado da troca: o servidor grava o pedido, o `napkin serve` grava as fases."""


def codigo_producao(modelo_id: str, modo: str, vagas: int, contexto: int) -> str:
    """Código de uma combinação no catálogo da troca.

    @param modelo_id Id do catálogo dos modelos. @param modo `normal` ou `fast`.
    @param vagas Vagas. @param contexto Tokens por vaga.
    @return str `<id>:<modo>:<vagas>x<contexto>`.
    """
    return f"{modelo_id}:{modo}:{vagas}x{contexto}"


def ler_codigo_producao(codigo: Any) -> tuple[str, str, int, int]:
    """Lê um código de `codigo_producao`.

    @param codigo Código gravado no arquivo de estado.
    @return tuple `(modelo_id, modo, vagas, contexto)`.
    @throws SystemExit Código fora da forma.
    """
    partes = str(codigo).split(":")
    perfil = partes[2].split("x") if len(partes) == 3 else []
    if len(perfil) != 2 or partes[1] not in ("normal", "fast") or not all(p.isdigit() for p in perfil):
        raise SystemExit(f"the switch state has an unknown target {codigo!r}")
    return partes[0], partes[1], int(perfil[0]), int(perfil[1])


def modelo_carregado() -> tuple[str, str] | None:
    """Modelo e modo do residente vivo.

    @return tuple `(modelo_id, modo)` ou None sem residente vivo.
    @throws SystemExit Registro sem `gdn_mxfp4_modo` (residente de outra versão).
    """
    from . import cli
    from . import residente as modulo_residente
    registro = cli.PASTA_DADOS_RESIDENTE / modulo_residente.NOME_REGISTRO
    if modulo_residente.residente_registrado_vivo(registro) is None:
        return None
    dados = json.loads(registro.read_text(encoding="utf-8"))
    estado = dados.get("estado") or {}
    if "gdn_mxfp4_modo" not in estado:
        raise SystemExit(f"the registry {registro} has no gdn_mxfp4_modo: restart the resident with this version")
    return dados["modelo"], ("normal" if estado["gdn_mxfp4_modo"] == 0 else "fast")


def escrever_catalogo(vagas_atuais: int, *, kv_cache: str | None = None, kv_pool: int | None = None,
                      usar_yarn: bool = False, livre_host: int | None = None) -> Path:
    """Grava o catálogo da troca para o servidor que vai subir.

    @param vagas_atuais Vagas do servidor que vai subir: o perfil padrão de cada modelo é o de mesmas vagas com o maior
           contexto (sem ele, o de mais vagas que houver, com o maior contexto).
    @param kv_cache Formato do KV cache da sessão viva (`"bf16"`/`"fp8"` ou None = padrão de cada molde).
    @param kv_pool Capacidade do pool KV da sessão viva em tokens (`--kv-pool`), aplicada apenas ao modelo carregado.
    @param usar_yarn Verdadeiro quando `--yarn` está ativo na sessão viva, aplicado apenas ao modelo carregado.
    @param livre_host RAM livre antes de o motor subir; None mede agora.
    @return Path CAMINHO_CATALOGO.
    @throws SystemExit Sem residente vivo, ou registro sem a memória livre da GPU.
    @llmdoc Entra cada modelo, do catálogo ou importado, com os pesos em `weights\\<id>`, o molde e o motor instalado
            completo (`pacote.conferir_pacote`), nos modos `normal` e, com `fast_mode` no catálogo, `fast`. No modelo e modo
            carregados, cada combinação medida leva `cabe` pelo mesmo critério do `serve` (`pacote.escolher_combinacao`
            com a GPU livre do registro, a RAM livre agora e as flags ativas de KV/pool/YaRN) e, sem caber, o motivo;
            nos outros, `cabe` fica None (e `--kv-pool`/`--yarn` do modelo carregado não vazam para outros modelos): a
            memória deles só se sabe depois da carga, e a troca confere de novo (`configuracao_do_modelo`). `kv_caches` são os
            formatos com que a combinação pode subir, na ordem em que são tentados: um só quando já se sabe qual, e o padrão
            seguido de `fp8` quando depende da memória que sobrar depois da carga.
    """
    from . import cli, pacote
    from . import residente as modulo_residente
    carregado = modelo_carregado()
    if carregado is None:
        raise SystemExit("no resident is running: the switch catalog needs the loaded model")
    registro = json.loads((cli.PASTA_DADOS_RESIDENTE / modulo_residente.NOME_REGISTRO).read_text(encoding="utf-8"))
    livre_gpu = ((registro.get("estado") or {}).get("pronto") or {}).get("livre_GPU")
    if not isinstance(livre_gpu, int):
        raise SystemExit("the resident registry has no free GPU memory (estado.pronto.livre_GPU): restart the "
                         "resident with this version")
    livre_host = memoria_host_livre() if livre_host is None else livre_host
    producoes: dict[str, dict[str, Any]] = {}
    padroes: dict[str, str] = {}
    raiz_pesos = cli.pasta_pesos_raiz()
    variantes_oferecidas: list[dict[str, str]] = []
    for modelo in cli.todos_modelos():
        modelo_id, motor_id = modelo["id"], variantes.id_motor(modelo)
        if not (raiz_pesos / modelo_id).is_dir() or not pacote.caminho_molde(motor_id).is_file():
            continue
        molde = pacote.molde_do_modelo(modelo)
        pasta_pacote = cli.PASTA_KERNELS_PADRAO / motor_id
        if pacote.conferir_pacote(molde, pasta_pacote):
            continue
        bloqueio_npu: str | None = None
        try:
            cli.validar_politica_npu_modelo(modelo, molde,
                                            estado_residente=registro.get("estado") if modelo_id == carregado[0] else None)
        except SystemExit as erro_npu:
            bloqueio_npu = str(erro_npu)
        if modelo.get("base"):
            variantes_oferecidas.append({"id": modelo_id, "api_id": modelo["api_id"], "base": motor_id,
                                         "pasta": str(raiz_pesos / modelo_id)})
        suportados = pacote.kv_caches_suportados(molde)
        kv_auto = kv_cache if (kv_cache is not None and kv_cache in suportados) else None
        kv_efetivo = kv_auto if kv_auto is not None else pacote.kv_cache_padrao(molde)
        eh_modelo_carregado = (modelo_id == carregado[0])
        pool_efetivo = kv_pool if eh_modelo_carregado else None
        yarn_efetivo = bool(usar_yarn) if eh_modelo_carregado else False
        for modo in ("normal", "fast") if modelo.get("fast_mode") is not None else ("normal",):
            oferecidas = []
            for vagas, contexto in pacote.combinacoes_medidas(molde, kv_cache=kv_efetivo,
                                                              kv_pool_tokens=pool_efetivo,
                                                              incluir_yarn=yarn_efetivo):
                cabe, motivo = None, None
                kv_caches = list(pacote.kv_caches_possiveis(molde, kv_auto))
                if bloqueio_npu is not None:
                    cabe, motivo = False, bloqueio_npu
                elif carregado == (modelo_id, modo):
                    try:
                        kv_caches = [pacote.escolher_combinacao_com_kv(
                            molde, vagas, contexto, livre_gpu, livre_host, kv_cache=kv_auto,
                            kv_pool_tokens=pool_efetivo, incluir_yarn=yarn_efetivo)[2]]
                        cabe = True
                    except SystemExit as erro:
                        cabe, motivo = False, str(erro)
                codigo = codigo_producao(modelo_id, modo, vagas, contexto)
                producoes[codigo] = {"familia": modelo_id, "modo": modo, "vagas": vagas, "contexto": contexto,
                                     "motor_dll": str(pasta_pacote / pacote.NOME_DLL_MOTOR), "cabe": cabe,
                                     "motivo": motivo, "kv_caches": kv_caches}
                if cabe is not False:
                    oferecidas.append((vagas, contexto, codigo))
            if oferecidas:
                mesmas = [o for o in oferecidas if o[0] == vagas_atuais]
                padroes[f"{modelo_id}:{modo}"] = max(mesmas or oferecidas, key=lambda o: (o[1], o[0]))[2]
    pacote.gravar_json(CAMINHO_CATALOGO, {"formato": FORMATO_CATALOGO_PUBLICO, "producoes": producoes,
                                          "padroes": padroes, "variantes": variantes_oferecidas,
                                          "sessao": {"vagas": vagas_atuais, "kv_cache": kv_cache, "kv_pool": kv_pool,
                                                     "yarn": usar_yarn, "livre_host": livre_host}})
    return CAMINHO_CATALOGO


def atualizar_catalogo() -> bool:
    """Regrava o catálogo da troca com as opções da sessão que o gravou, para o servidor no ar ver os modelos de agora.

    @return bool Falso quando não há o que atualizar: sem residente vivo ou sem catálogo com a sessão.
    @throws SystemExit As de `escrever_catalogo`.
    @llmdoc O servidor relê o arquivo quando ele muda, então a variante recém-importada aparece no menu sem reinício. A RAM livre é
            a medida antes de o motor subir: a de agora já desconta o motor, que a troca devolve.
    """
    if not CAMINHO_CATALOGO.is_file() or modelo_carregado() is None:
        return False
    sessao = json.loads(CAMINHO_CATALOGO.read_text(encoding="utf-8")).get("sessao")
    if not isinstance(sessao, dict):
        return False
    escrever_catalogo(sessao["vagas"], kv_cache=sessao["kv_cache"], kv_pool=sessao["kv_pool"], usar_yarn=sessao["yarn"],
                      livre_host=sessao["livre_host"])
    return True


def _gravar_fase(estado: dict[str, Any] | None, fase: str, **campos: Any) -> None:
    """Grava uma fase da troca no arquivo de estado, que o modal do `/chat` acompanha.

    @param estado Registro da troca lido do arquivo (alterado aqui), ou None na volta à origem (nada é gravado).
    @param fase Fase (`preparando`, `pausando_atual`, `instalando_destino`, `subindo_destino`, `erro`).
    @param campos Outros campos a regravar (`em_andamento`, `erro`).
    @return None
    @llmdoc `atualizado_em` renova a cada fase: a expiração do servidor (600 s) conta da última.
    """
    if estado is None:
        return
    from . import pacote
    estado.update(campos, fase=fase, atualizado_em=datetime.now(timezone.utc).isoformat())
    pacote.gravar_json(CAMINHO_ESTADO, estado)


def _carregar(estado: dict[str, Any] | None, modelo_id: str, modo: str, vagas: int | None, contexto: int | None,
              argumentos: argparse.Namespace, *, posse_energia_eco: bool = False,
              watts_serve_eco: int | None = None) -> tuple[bool, int | None]:
    """Põe no ar o modelo, o modo e o perfil pedidos e atualiza as opções do `napkin serve`.

    @param estado Registro da troca (as fases são gravadas nele) ou None na volta à origem.
    @param modelo_id Id do catálogo dos modelos. @param modo `normal` ou `fast`.
    @param vagas Vagas (None = as do molde). @param contexto Tokens por vaga (None = o maior que cabe).
    @param argumentos Opções do `napkin serve`: `modelo_servido`, `motor_configuracao`, `vagas` e `contexto` saem
           atualizados; `kv_cache` e `no_memory_check` são mantidos (quando o modelo destino não aceita o
           `kv_cache` da sessão, aplica `kv_cache_padrao` do molde destino sem alterar `argumentos.kv_cache`).
    @param posse_energia_eco Verdadeiro quando o processo `napkin serve` (e não o residente) detém o teto de potência eco.
    @param watts_serve_eco Watts aplicados pelo `napkin serve` quando `posse_energia_eco` é verdadeiro.
    @return tuple[bool, int | None] Novo par `(posse_energia_eco, watts_serve_eco)` após a troca.
    @throws SystemExit Falha ao parar ou subir o residente, ou combinação que não cabe (`configuracao_do_modelo`).
    @llmdoc O residente só é parado e subido quando o modelo ou o modo mudam, ou quando ele não aceita mais sessões
            (`residente.motivo_inutilizado`); a troca de perfil do mesmo modelo só monta a configuração nova. Sem
            contexto pedido, as vagas que não couberem com nenhum contexto dão lugar às menores, e a `producao` do estado
            passa a ser a do perfil que subiu, que é o que o servidor de destino compara para concluir a troca. Quando um
            novo residente sobe com `--eco-mode`, a posse do teto passa a ele.
    """
    from . import cli, pacote
    from . import residente as modulo_residente
    modelo_alvo = cli.modelo_por_id(modelo_id)
    molde_destino = pacote.molde_do_modelo(modelo_alvo)
    cli.validar_politica_npu_modelo(modelo_alvo, molde_destino)
    eco_atual = bool(getattr(argumentos, "eco_mode", False))
    eco_destino = bool(
        eco_atual
        and cli.variantes.id_motor(modelo_alvo) in cli.MODELOS_MODO_ECO
        and (modo == "fast" or cli.eco_aceita_modo_normal(modelo_alvo))
    )
    watts_troca_eco: int | None = None
    recarregar = modelo_carregado() != (modelo_id, modo)
    if not recarregar and (vivo := modulo_residente.consultar_residente(cli.PASTA_DADOS_RESIDENTE)) is not None:
        inutilizado = modulo_residente.motivo_inutilizado(cli.PASTA_DADOS_RESIDENTE, vivo)
        if inutilizado is not None:
            print(f"napkin: notice: the resident of {modelo_id} accepts no new session after an engine error "
                  f"({inutilizado}); loading it again.", file=sys.stderr, flush=True)
            recarregar = True
    if recarregar:
        _gravar_fase(estado, "pausando_atual")
        if modulo_residente.parar_residente(cli.PASTA_DADOS_RESIDENTE) != 0:
            raise SystemExit("the resident did not stop")
        posse_energia_eco = False
        watts_serve_eco = None
        _gravar_fase(estado, "instalando_destino")
        flag_modo = (["--fast"] if modo == "fast" else []) + (["--eco-mode"] if eco_destino else [])
        opcoes = ["resident", "--model", modelo_id] + flag_modo
        codigo = cli.resident(cli.montar_argumentos().parse_args(opcoes))
        if codigo != 0:
            raise SystemExit(f"the resident of {modelo_id} did not start (code {codigo})")
    elif eco_destino:
        from . import energia as modulo_energia
        guarda_ativa = modulo_energia.caminho_guarda_eco(cli.PASTA_DADOS_RESIDENTE).is_file()
        if posse_energia_eco and guarda_ativa:
            watts_troca_eco = watts_serve_eco
        else:
            registro_atual = cli.PASTA_DADOS_RESIDENTE / modulo_residente.NOME_REGISTRO
            residente_tem_eco = bool(
                registro_atual.is_file()
                and json.loads(registro_atual.read_text(encoding="utf-8")).get("modo_eco")
            )
            if not residente_tem_eco and not guarda_ativa:
                watts_troca_eco = modulo_energia.aplicar_limite_potencia_eco(cli.PASTA_DADOS_RESIDENTE)
                posse_energia_eco = watts_troca_eco is not None
                watts_serve_eco = watts_troca_eco
    _gravar_fase(estado, "subindo_destino")
    suportados = pacote.kv_caches_suportados(molde_destino)
    padrao_destino = pacote.kv_cache_padrao(molde_destino)
    if argumentos.kv_cache is not None and argumentos.kv_cache not in suportados:
        aviso_kv = (f"napkin: notice: {modelo_id} only supports {', '.join(suportados)} KV cache; "
                    f"using {padrao_destino} instead of {argumentos.kv_cache} for this model.")
        print(aviso_kv, file=sys.stderr, flush=True)
        _gravar_fase(estado, "subindo_destino", kv_cache_adaptado=padrao_destino)
        kv_destino = padrao_destino
    else:
        kv_destino = argumentos.kv_cache
    mesmo_modelo = (modelo_id == getattr(argumentos, "modelo_servido", None))
    kv_pool_atual = getattr(argumentos, "kv_pool", None)
    yarn_atual = bool(getattr(argumentos, "yarn", False))
    if mesmo_modelo:
        kv_pool_destino = kv_pool_atual
        yarn_destino = yarn_atual
    else:
        kv_pool_destino = None
        yarn_destino = False
        if kv_pool_atual is not None or yarn_atual:
            descartadas = []
            if kv_pool_atual is not None:
                descartadas.append(f"--kv-pool {kv_pool_atual}")
            if yarn_atual:
                descartadas.append("--yarn")
            print(f"napkin: notice: dropping {', '.join(descartadas)} when switching to {modelo_id} "
                  "(model-specific options are not carried across different models).",
                  file=sys.stderr, flush=True)
    if eco_atual and not eco_destino:
        from . import energia as modulo_energia
        print(
            f"napkin: notice: leaving --eco-mode when switching to {modelo_id} ({modo} mode).",
            file=sys.stderr,
            flush=True,
        )
        modulo_energia.restaurar_potencia_eco(cli.PASTA_DADOS_RESIDENTE)
        posse_energia_eco = False
        watts_serve_eco = None
    tentativas = [vagas]
    if contexto is None and vagas is not None:
        tentativas += sorted((v for v in map(int, molde_destino["opcoes_por_vagas"]) if v < vagas), reverse=True)
    for vagas_tentadas in tentativas:
        try:
            configuracao, vagas_servidas = cli.configuracao_do_modelo(
                modelo_id, vagas_tentadas, contexto, not argumentos.no_memory_check, kv_cache=kv_destino,
                kv_pool=kv_pool_destino,
                usar_yarn=yarn_destino,
                modo_eco=eco_destino,
                limite_potencia_eco_w=watts_troca_eco)
            break
        except SystemExit as erro:
            if vagas_tentadas == tentativas[-1] or "no slots x context fits this machine" not in str(erro):
                raise
    if contexto is None:
        manifesto = json.loads(configuracao.read_text(encoding="utf-8"))["manifesto_referencia"]
        contexto = json.loads(Path(manifesto).read_text(encoding="utf-8"))["contexto"]
        _gravar_fase(estado, "subindo_destino", producao=codigo_producao(modelo_id, modo, vagas_servidas, contexto),
                     perfil=f"{vagas_servidas}x{contexto}", perfil_escolhido=True)
    argumentos.modelo_servido = modelo_id
    argumentos.motor_configuracao = configuracao
    argumentos.vagas = vagas_servidas
    argumentos.contexto = contexto
    argumentos.kv_pool = kv_pool_destino
    argumentos.yarn = yarn_destino
    argumentos.eco_mode = eco_destino
    return posse_energia_eco, watts_serve_eco


def _modo_origem_config(configuracao: Path) -> str:
    """Recupera o modo (`normal` ou `fast`) da configuração atual quando o residente morreu antes da troca.

    @param configuracao Configuração do servidor que acabou de sair (`pacote.montar_configuracao`).
    @return str `"fast"` ou `"normal"`.
    @throws SystemExit Configuração ou manifesto ausente, ilegível ou sem `gdn_mxfp4=`.
    @llmdoc Lê `gdn_mxfp4=` do manifesto referenciado (`0` é normal). Todo molde tem essa opção.
    """
    from .residente import opcoes_argv
    try:
        manifesto = json.loads(configuracao.read_text(encoding="utf-8"))["manifesto_referencia"]
        argv = json.loads(Path(manifesto).read_text(encoding="utf-8"))["argumentos_HOST"]
        gdn = opcoes_argv(argv)["gdn_mxfp4"]
    except (OSError, ValueError, KeyError) as erro:
        raise SystemExit(f"cannot tell the mode of the model being replaced from {configuracao}: "
                         f"{type(erro).__name__}: {erro}") from None
    return "normal" if gdn == "0" else "fast"


def executar_troca(argumentos: argparse.Namespace, *, posse_energia_eco: bool = False,
                   watts_serve_eco: int | None = None) -> tuple[bool, int | None]:
    """Faz a troca pedida pelo `/chat` depois que o servidor saiu com CODIGO_SAIDA_TROCA.

    @param argumentos Opções do `napkin serve`, atualizadas para subir o servidor de novo (destino, ou a origem
           quando a troca falha).
    @param posse_energia_eco Verdadeiro quando o `napkin serve` detém o teto de potência eco antes da troca.
    @param watts_serve_eco Watts aplicados pelo `napkin serve` quando `posse_energia_eco` é verdadeiro.
    @return tuple[bool, int | None] Novo par `(posse_energia_eco, watts_serve_eco)` após concluir a troca ou o rollback.
    @throws SystemExit Arquivo de estado sem troca em andamento; residente morto e modo de origem ilegível; troca e volta
            à origem que falham as duas.
    @llmdoc A troca que falha grava `fase="erro"` com o motivo e sem `em_andamento` (o modal mostra o erro quando o
            servidor volta) e põe de volta o modelo, o modo e o perfil de origem; só a volta que também falha encerra o
            `napkin serve`. O servidor de destino dá a troca por concluída quando o motor vivo é o destino
            (`ControladorTrocaModelo.estado_troca`).
    """
    if not CAMINHO_ESTADO.is_file():
        raise SystemExit(f"the server stopped for a model switch, but {CAMINHO_ESTADO} does not exist")
    estado = json.loads(CAMINHO_ESTADO.read_text(encoding="utf-8"))
    if not isinstance(estado, dict) or not estado.get("em_andamento"):
        raise SystemExit(f"the server stopped for a model switch, but {CAMINHO_ESTADO} has none in progress")
    modelo_id, modo, vagas, contexto = ler_codigo_producao(estado.get("producao"))
    if not estado["perfil_escolhido"]:
        contexto = None
    carregado = modelo_carregado()
    modo_origem = carregado[1] if carregado else _modo_origem_config(argumentos.motor_configuracao)
    origem = (argumentos.modelo_servido, modo_origem, argumentos.vagas, argumentos.contexto)
    eco_origem = bool(getattr(argumentos, "eco_mode", False))
    tamanho = f"{contexto:,} tokens" if contexto is not None else "the largest context that fits"
    print(f"Switching to {modelo_id} ({modo} mode, {vagas} slot{'s' if vagas > 1 else ''} of {tamanho}), "
          "requested from the chat ...", flush=True)
    try:
        _gravar_fase(estado, "preparando")
        return _carregar(
            estado, modelo_id, modo, vagas, contexto, argumentos,
            posse_energia_eco=posse_energia_eco,
            watts_serve_eco=watts_serve_eco,
        )
    except (SystemExit, Exception) as erro:
        motivo = str(erro) or type(erro).__name__
        _gravar_fase(estado, "erro", em_andamento=False, erro=motivo)
        argumentos.eco_mode = eco_origem
        print(f"The switch failed: {motivo}\nGoing back to {origem[0]} ({origem[1]} mode) ...", flush=True)
        return _carregar(
            None, origem[0], origem[1], origem[2], origem[3], argumentos,
            posse_energia_eco=posse_energia_eco,
            watts_serve_eco=watts_serve_eco,
        )
