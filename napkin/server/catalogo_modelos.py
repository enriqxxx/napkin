"""Catálogo dos modelos que o servidor conhece e dos perfis de vagas e contexto de cada um.

Responsabilidades:
- Fixar os nomes/IDs reais dos modelos servidos (cada um também no modo `-fast`, com o `gdn_mxfp4_mode` dele), eliminando
  `mk395` como identificador de modelo em `/v1/models`, `/api/state`, `/api/models` e respostas da API.
- Somar a eles as variantes importadas, relidas quando o arquivo delas muda (`modelos_catalogo`).
- Recusar o id antigo `mk395` quando um cliente o pede em `model` (`recusa_modelo_legado`): os tradutores devolvem
  404 com a lista dos ids válidos, em inglês, sem mapeamento silencioso para o modelo ativo.
- No servidor de um motor só, recusar com 404 o pedido de outro modelo (`recusa_modelo_nao_servido`).
- Dizer o modelo, o modo e o perfil vivos pelo estado do motor, sem número fixo no código.
- Listar os modelos e os perfis de cada um para `/api/models` e `/v1/models`. Quem carrega, troca e descarrega é o
  roteador do `llm_http_server` com o `CoordenadorMultimodelo`, que também diz os perfis possíveis agora.
- Explicar a recusa por estouro de contexto (`context_hint`): o limite do perfil ativo e o perfil do mesmo modelo que
  caberia ou, sem nenhum dele que caiba, o perfil de outro modelo que caberia, em inglês.

@package napkin.server.catalogo_modelos
@llmdoc Os perfis chegam por função injetada, o que permite validação completa em CPU.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

from llm_http_server.contract import ModelSwitchError, NoSwitch, ServerControl, profile_label

from ..variantes import VARIAVEL_CATALOGO
from .motor.base import MODELO_PADRAO, id_no_modo_gdn, interpretar_modo_gdn_mxfp4

_MODELOS_CATALOGO_PRODUCAO: tuple[dict[str, Any], ...] = (
    {
        "id": "Qwen3.8-Flash-Next",
        "name": "Qwen3.8-Flash-Next",
        "family": "qwen3.8-flash-next",
        "owned_by": "qwen",
        "description": "48 layers · hidden 2560 · 512 experts top-10 · batch 4×65k · NPU input",
        "layers": 48,
        "hidden": 2560,
        "experts": 512,
        "top_k": 10,
        "max_context": 65536,
        "slots": 4,
        "gdn_mxfp4_mode": 0,
        "aliases": ("qwen3.8-flash-next", "flash-next"),
    },
    {
        "id": "Qwen3.8-Flash-Next-fast",
        "name": "Qwen3.8-Flash-Next-fast",
        "family": "qwen3.8-flash-next",
        "owned_by": "qwen",
        "description": "Fast mode (gdn_mxfp4=6): GDN sem_ab + QSA + MTP dense in MXFP4 W4A16 · Delta-E8M0 · batch 4×65k · NPU input",
        "layers": 48,
        "hidden": 2560,
        "experts": 512,
        "top_k": 10,
        "max_context": 65536,
        "slots": 4,
        "gdn_mxfp4_mode": 1,
        "gdn_mxfp4_modes": (1, 6),
        "aliases": ("qwen3.8-flash-next-fast", "flash-next-fast"),
    },
    {
        "id": "Qwen4-35B-A3B",
        "name": "Qwen4-35B-A3B",
        "family": "qwen4-35b-a3b",
        "owned_by": "qwen",
        "description": "40 layers · hidden 2048 · 256 experts top-8 · batch 4×131k · pruned3 · NPU input · M8C=0",
        "layers": 40,
        "hidden": 2048,
        "experts": 256,
        "top_k": 8,
        "max_context": 131072,
        "slots": 4,
        "gdn_mxfp4_mode": 0,
        "aliases": ("qwen4-35b-a3b", "qwen4"),
    },
    {
        "id": "Qwen4-35B-A3B-fast",
        "name": "Qwen4-35B-A3B-fast",
        "family": "qwen4-35b-a3b",
        "owned_by": "qwen",
        "description": "Fast mode (gdn_mxfp4=3): GDN out_proj L00..L39 in MXFP4 W4A16 · batch 4×131k · pruned3 · NPU input",
        "layers": 40,
        "hidden": 2048,
        "experts": 256,
        "top_k": 8,
        "max_context": 131072,
        "slots": 4,
        "gdn_mxfp4_mode": 3,
        "aliases": ("qwen4-35b-a3b-fast", "qwen4-fast"),
    },
    {
        "id": "Mistral-5-Nano",
        "name": "Mistral-5-Nano",
        "family": "mistral-5-nano",
        "owned_by": "mistral",
        "description": "44 physical blocks (32 GDP + 8 DSA + 28 Latent MoE + 4 Dense) · hidden 3072 · 512 experts top-10 · FP8 KV · Pixtral 30L vision",
        "layers": 44,
        "hidden": 3072,
        "experts": 512,
        "top_k": 10,
        "max_context": 65536,
        "slots": 1,
        "gdn_mxfp4_mode": 0,
        "aliases": ("mistral-5-nano", "nemochonk", "nemochonk-nano"),
    },
    {
        "id": "Mistral-5-Nano-fast",
        "name": "Mistral-5-Nano-fast",
        "family": "mistral-5-nano",
        "owned_by": "mistral",
        "description": "Fast mode (gdn_mxfp4=6): GDP/DSA/FFN/Shared in MXFP4 W4A16 + lm_head INT8 · Delta-E8M0 · FP8 KV · Pixtral 30L vision",
        "layers": 44,
        "hidden": 3072,
        "experts": 512,
        "top_k": 10,
        "max_context": 65536,
        "slots": 1,
        "gdn_mxfp4_mode": 6,
        "gdn_mxfp4_modes": (6,),
        "aliases": ("mistral-5-nano-fast", "nemochonk-fast"),
    },
    {
        "id": "Muse-Glimmer-1.5-30B",
        "name": "Muse-Glimmer-1.5-30B",
        "family": "muse-glimmer-1.5",
        "owned_by": "muse",
        "description": "52 dense hybrid SWA/Global layers (Meta QAT INT4) · hidden 6656 · DFlash2 T=16 · FP8 KV · ViT-G/14 vision · 100% NPU E3",
        "layers": 52,
        "hidden": 6656,
        "experts": 0,
        "top_k": 0,
        "max_context": 131072,
        "slots": 4,
        "gdn_mxfp4_mode": 0,
        "aliases": ("muse-glimmer-1.5", "muse-glimmer-1.5-30b", "glimmer-1.5", "glimmer"),
    },
    {
        "id": "Muse-Glimmer-1.5-30B-fast",
        "name": "Muse-Glimmer-1.5-30B-fast",
        "family": "muse-glimmer-1.5",
        "owned_by": "muse",
        "description": "Fast mode (gdn_mxfp4=6): 52 dense layers in Meta QAT INT4 · DFlash2 T=16 · FP8 KV · ViT-G/14 vision · 100% NPU E3",
        "layers": 52,
        "hidden": 6656,
        "experts": 0,
        "top_k": 0,
        "max_context": 131072,
        "slots": 4,
        "gdn_mxfp4_mode": 6,
        "gdn_mxfp4_modes": (1, 6),
        "aliases": ("muse-glimmer-1.5-fast", "muse-glimmer-1.5-30b-fast", "glimmer-1.5-fast", "glimmer-fast"),
    },
)

_MODELOS_CATALOGO_EXPERIMENTAL: tuple[dict[str, Any], ...] = ()

MODELOS_CATALOGO: tuple[dict[str, Any], ...] = (
    _MODELOS_CATALOGO_PRODUCAO + _MODELOS_CATALOGO_EXPERIMENTAL
    if os.environ.get("NAPKIN_ENABLE_EXPERIMENTAL") == "1"
    else _MODELOS_CATALOGO_PRODUCAO
)

_variantes_lidas: tuple[Any, tuple[dict[str, Any], ...]] = (None, ())
"""Última leitura das variantes importadas: marca do arquivo (caminho, `mtime`) e entradas."""


def _entradas_de_variantes(variantes: Any) -> tuple[dict[str, Any], ...]:
    """Entradas públicas das variantes importadas, uma por modo do modelo base.

    @param variantes Lista `variantes` de `escrever_variantes`: `{id, api_id, base, pasta}` de cada uma.
    @return tuple[dict] Cópias das entradas do modelo base com o id, o nome e a família da variante, e `base` com a família
            do modelo que dá o motor.
    @throws ValueError Variante fora da forma ou de um modelo base desconhecido.
    """
    entradas: list[dict[str, Any]] = []
    for variante in variantes or ():
        if not isinstance(variante, dict) or not all(isinstance(variante.get(c), str)
                                                     for c in ("id", "api_id", "base", "pasta")):
            raise ValueError(f"imported model is malformed: {variante!r}")
        moldes = [m for m in MODELOS_CATALOGO if m["family"] == variante["base"]]
        if not moldes:
            raise ValueError(f"unknown base model {variante['base']!r}")
        for molde in moldes:
            identificador = id_no_modo_gdn(variante["api_id"], molde["gdn_mxfp4_mode"], variante["base"])
            entradas.append(dict(molde, id=identificador, name=identificador, family=variante["id"], base=variante["base"],
                                 pasta=variante["pasta"],
                                 aliases=(identificador.lower(),), description=f"Imported · {molde['description']}"))
    return tuple(entradas)


def modelos_catalogo() -> tuple[dict[str, Any], ...]:
    """Modelos que o servidor conhece: os fixos e as variantes importadas.

    @return tuple[dict] MODELOS_CATALOGO seguido das variantes.
    @llmdoc As variantes são relidas quando o arquivo delas muda, então um `napkin import` com o servidor no ar aparece
            sem reinício, e a que teve a pasta apagada some. Arquivo ilegível mantém a última leitura e o motivo sai no stderr, uma vez por mudança.
    """
    global _variantes_lidas
    caminho = _caminho_variantes()
    try:
        marca = (str(caminho), caminho.stat().st_mtime_ns) if caminho.is_file() else None
    except OSError:
        marca = None
    if marca != _variantes_lidas[0]:
        entradas: tuple[dict[str, Any], ...] = ()
        if marca is not None:
            try:
                entradas = _entradas_de_variantes(json.loads(caminho.read_text(encoding="utf-8")).get("variantes"))
            except (OSError, ValueError, AttributeError) as erro:
                print(f"napkin.server: cannot read the imported models of {caminho}: {erro}", file=sys.stderr, flush=True)
                entradas = _variantes_lidas[1]
        _variantes_lidas = (marca, entradas)
    return MODELOS_CATALOGO + tuple(v for v in _variantes_lidas[1] if Path(v["pasta"]).is_dir())


MODELO_LEGADO = "mk395"
"""Id antigo do servidor, aposentado pela superfície pública NAPKIN; pedido em `model`, é recusado com 404."""


def _modo_pertence_a_entrada(modo: int, entrada: dict[str, Any]) -> bool:
    """Verifica se o código `gdn_mxfp4_mode` vivo pertence à entrada catalogada.

    @param modo Código numérico `gdn_mxfp4_mode` (0..6) reportado pelo estado do motor.
    @param entrada Entrada de `MODELOS_CATALOGO`.
    @return bool True quando `modo` está entre os modos admitidos pela entrada (`gdn_mxfp4_modes` ou `gdn_mxfp4_mode`).
    @llmdoc Permite que tanto o modo 1 quanto o modo 6 (`qsa_sem_ab_moe_int8`) casem com `Qwen3.8-Flash-Next-fast`
            sem duplicar entradas no catálogo.
    """
    modos = entrada.get("gdn_mxfp4_modes")
    if isinstance(modos, tuple):
        return modo in modos
    return modo == entrada["gdn_mxfp4_mode"]


def recusa_modelo_legado(modelo: Any) -> str | None:
    """Diz se o `model` pedido pelo cliente é o id antigo e devolve a mensagem de recusa.

    @param modelo Valor cru do campo `model` do corpo da requisição.
    @return Mensagem em inglês com os ids válidos quando o valor é `mk395` (sem diferença de caixa nem espaços nas
            pontas); None para qualquer outro valor.
    @llmdoc Ponto único da regra de compatibilidade dos tradutores Anthropic e OpenAI: o id antigo não é mapeado em
            silêncio para o modelo ativo; o cliente recebe erro claro e corrige o pedido. Outros nomes seguem a regra
            de cada tradutor (a Anthropic ecoa o nome pedido, a OpenAI responde com o id do modelo ativo).
    """
    if not isinstance(modelo, str) or modelo.strip().lower() != MODELO_LEGADO:
        return None
    validos = ", ".join(item["id"] for item in modelos_catalogo())
    return (f"model: '{modelo}' is a retired model id; use one of the model ids listed by GET /v1/models: "
            f"{validos}")


def _familia_do_id(identificador: str) -> str | None:
    """Família (`familia` de MODELOS_CATALOGO) de um id de modelo, sem diferença de caixa.

    @param identificador Id pedido ou ativo.
    @return str | None Família, ou None para id fora do catálogo.
    """
    alvo = identificador.strip().lower()
    return next((item["family"] for item in modelos_catalogo() if item["id"].lower() == alvo), None)


def _roteador_multimodelo_ativo(estado: Any) -> bool:
    """Diz se `estado` pertence a um `MultiEngineRouter` servindo modelos co-residentes.

    @param estado Dicionário de `state()` ou `model_metadata()`.
    @return bool Verdadeiro quando `multi_engine` é True ou `loaded_models` está presente.
    """
    return isinstance(estado, dict) and (
        estado.get("multi_engine") is True
        or isinstance(estado.get("loaded_models"), (list, tuple, set))
    )


def _carregados_do_estado(estado: dict[str, Any]) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """IDs públicos canônicos dos modelos carregados e o estado de cada um.

    @param estado Dicionário de `state()` ou `model_metadata()` de um motor ou do `MultiEngineRouter`.
    @return tuple[list[str], dict[str, dict[str, Any]]] `(ids_canonicos_em_ordem, estado_por_id_lower)`.
    """
    if not _roteador_multimodelo_ativo(estado):
        ativo = id_modelo_ativo(estado)
        return [ativo], {ativo.lower(): estado}
    brutos = estado.get("loaded_models") or ()
    por_modelo = estado.get("models_state") if isinstance(estado.get("models_state"), dict) else {}
    canonicos: list[str] = []
    mapa_estados: dict[str, dict[str, Any]] = {}
    vistos: set[str] = set()
    for item in brutos:
        if not isinstance(item, str) or not item.strip():
            continue
        sub = por_modelo.get(item)
        if isinstance(sub, dict):
            id_resolvido = id_modelo_ativo(sub)
        else:
            entrada = resolver_entrada_catalogo(item)
            id_resolvido = entrada["id"] if entrada is not None else item.strip()
        chave = id_resolvido.lower()
        if chave not in vistos:
            vistos.add(chave)
            canonicos.append(id_resolvido)
        if isinstance(sub, dict):
            mapa_estados[chave] = sub
    return canonicos, mapa_estados


def recusa_modelo_nao_servido(modelo: Any, estado: dict) -> str | None:
    """Diz se o `model` pedido não é servido por este servidor de modelo único e devolve a recusa 404.

    @param modelo Valor cru do campo `model` do corpo.
    @param estado Estado do motor (ou do `MultiEngineRouter`), ou só os campos de modelo dele.
    @return Mensagem em inglês quando o pedido refere outro modelo do catálogo; None quando aceito.
    @throws o que `id_modelo_ativo` levantar: o servidor nunca responde em nome de um modelo que não sabe qual é.
    @llmdoc No serviço que carrega vários modelos (`_roteador_multimodelo_ativo`), quem recusa o que não está na memória é o
            roteador, ao escolher o motor do pedido.
    """
    if not isinstance(modelo, str) or not modelo.strip():
        return None
    if _roteador_multimodelo_ativo(estado):
        return None
    pedida = _familia_do_id(modelo)
    if pedida is None:
        return None
    ativo = id_modelo_ativo(estado)
    if _familia_do_id(ativo) == pedida:
        return None
    return (f"model: '{modelo}' is not loaded on this server, which serves '{ativo}' (see GET /v1/models). To serve "
            "another model: napkin resident --stop, napkin resident --model <id>, napkin serve --model <id>")


def _caminho_variantes() -> Path:
    """Resolve o caminho das variantes importadas.

    @return Path de `NAPKIN_CATALOG_PATH`, posta pelo `napkin serve`; sem a variável, o diretório corrente, que não é
            arquivo (sem variantes).
    """
    return Path(os.environ.get(VARIAVEL_CATALOGO, "").strip())


def codigo_producao(modelo_id: str, modo: str, vagas: int, contexto: int) -> str:
    """Código de uma combinação de modelo, modo e perfil.

    @param modelo_id Id do catálogo dos modelos. @param modo `normal` ou `fast`.
    @param vagas Vagas. @param contexto Tokens por vaga.
    @return str `<id>:<modo>:<vagas>x<contexto>`.
    """
    return f"{modelo_id}:{modo}:{vagas}x{contexto}"


def id_perfil(vagas: int, contexto: int) -> str:
    """Identificador público de um perfil de vagas, usado pela API e pelo seletor.

    @param vagas Número de vagas (requisições simultâneas).
    @param contexto Contexto por vaga, em tokens.
    @return str no formato `<vagas>x<contexto>` (ex.: `4x131072`).
    @llmdoc É o valor do campo `profile` em `POST /api/model/load`.
    """
    return f"{vagas}x{contexto}"


def rotulo_perfil(vagas: int, contexto: int, kv_caches: list[str] | None) -> str:
    """Rótulo de um perfil com o formato do KV cache, que muda a conta do modelo.

    @param vagas Número de vagas.
    @param contexto Contexto por vaga, em tokens.
    @param kv_caches Formatos com que o perfil pode subir, na ordem em que são tentados, ou None sem essa informação
           (motor simulado).
    @return str por exemplo `4 slots × 262,144 tokens (FP8 KV)`, ou `(BF16 KV, or FP8 if memory is short)` quando o
            formato depende da memória que sobrar depois da carga.
    """
    rotulo = profile_label(vagas, contexto)
    if not kv_caches:
        return rotulo
    primeiro, *recuo = (kv.upper() for kv in kv_caches)
    return f"{rotulo} ({primeiro} KV{f', or {recuo[0]} if memory is short' if recuo else ''})"


def _melhor_perfil(perfis: list[dict[str, Any]]) -> dict[str, Any] | None:
    """O perfil de menor contexto e, no empate, o de mais vagas.

    @param perfis perfis que cabem no pedido.
    @return dict do perfil escolhido, ou None com a lista vazia.
    @llmdoc Critério único das dicas: o menor contexto que cabe deixa mais vagas livres, e no mesmo contexto mais
            vagas servem mais pedidos ao mesmo tempo (o 2 × 262.144 antes do 1 × 262.144).
    """
    return min(perfis, key=lambda p: (p["context"], -p["slots"])) if perfis else None


def chave_dll(motor_dll: str | None) -> tuple[str, str] | None:
    """Chave de comparação de uma DLL do motor: pasta e nome do arquivo, em minúsculas.

    @param motor_dll caminho Windows ou POSIX da DLL, ou None.
    @return tupla `(pasta, nome)` ou None sem caminho.
    @llmdoc A mesma divisão do `active_model` do motor vivo (`dll_dir` e `dll`, por `identificar_modelo_ativo`), que
            não publica o caminho inteiro. Pasta e nome distinguem as builds de produção (cada receita compila numa
            pasta nova).
    """
    if not motor_dll:
        return None
    partes = [p for p in str(motor_dll).replace("\\", "/").split("/") if p]
    if not partes:
        return None
    return (partes[-2].lower() if len(partes) >= 2 else "", partes[-1].lower())


def chave_dll_viva(estado_motor: Any) -> tuple[str, str] | None:
    """DLL do motor vivo, pela `active_model.dll_dir` e `active_model.dll` do estado.

    @param estado_motor dict de `state()` (ou None).
    @return `chave_dll` da DLL viva, ou None quando o motor não a publica (motor simulado ou estado sem `active_model`).
    @llmdoc O `MotorReal` publica a DLL da sessão (a do perfil de lote, inclusive o de uma vaga do perfil "1") por
            `identificar_modelo_ativo`.
    """
    ativo = estado_motor.get("active_model") if isinstance(estado_motor, dict) else None
    if not isinstance(ativo, dict) or not ativo.get("dll"):
        return None
    return chave_dll("%s/%s" % (ativo.get("dll_dir") or "", ativo["dll"]))


def resolver_entrada_catalogo(identificador: str | None) -> dict[str, Any] | None:
    """Procura uma entrada do catálogo real por ID, nome ou alias.

    @param identificador String informada pelo cliente ou pelo estado do motor.
    @return Cópia rasa da entrada de `MODELOS_CATALOGO`, ou None se não corresponder.
    @llmdoc Comparação case-insensitive; nunca resolve `"mk395"` como nome de modelo. O código de uma produção não
            entra aqui.
    """
    chave = str(identificador or "").strip().lower()
    if not chave or chave == "mk395":
        return None
    for item in modelos_catalogo():
        if chave in (item["id"].lower(), item["name"].lower(), *item["aliases"]):
            return dict(item)
    return None


def modo_gdn_mxfp4_do_estado(estado_motor: Any) -> int:
    """Extrai o código `gdn_mxfp4_mode` (0..6) do estado vivo do motor ou de uma instância de motor.

    @param estado_motor Dicionário retornado por `motor.state()`, ou instância com `.state()`.
    @return int Código numérico 0..6 (0 quando ausente e modelo em modo padrão INT8).
    @throws ValueError Se um campo `gdn_mxfp4_mode`/`gdn_mxfp4` explícito contiver valor inválido.
    @llmdoc Usa `active_model.gdn_mxfp4_mode`, depois `gdn_mxfp4_mode` de topo e `gdn_mxfp4` booleano legado.
            Nunca engole erro de valor inválido (fail-loud). Quando nenhum campo explícito está presente mas
            o ID ativo já resolve para uma entrada `-fast` do catálogo, devolve o modo da entrada catalogada.
    """
    estado = estado_motor
    if not isinstance(estado, dict) and hasattr(estado_motor, "state"):
        try:
            estado = estado_motor.state()
        except Exception:
            estado = None
    if isinstance(estado, dict):
        ativo = estado.get("active_model")
        candidatos = [
            ativo.get("gdn_mxfp4_mode") if isinstance(ativo, dict) else None,
            estado.get("gdn_mxfp4_mode"),
            ativo.get("gdn_mxfp4") if isinstance(ativo, dict) else None,
            estado.get("gdn_mxfp4"),
        ]
        for candidato in candidatos:
            if candidato is None or candidato == "":
                continue
            return interpretar_modo_gdn_mxfp4(candidato)
        for texto in (
            ativo.get("id") if isinstance(ativo, dict) else None,
            estado.get("model"),
            estado.get("model_name"),
            ativo.get("name") if isinstance(ativo, dict) else None,
        ):
            entrada = resolver_entrada_catalogo(texto)
            if entrada is not None:
                return entrada["gdn_mxfp4_mode"]
    return 0


def id_modelo_ativo(motor_ou_estado: Any) -> str:
    """Obtém o ID real do modelo ativo a partir de um motor ou dicionário de estado.

    @param motor_ou_estado Instância de `Engine` ou dict retornado por `state()`.
    @return Nome/ID real do modelo ativo (ex.: `Qwen3.8-Flash-Next`, `Qwen3.8-Flash-Next-fast`, `Qwen4-35B-A3B` ou `Qwen4-35B-A3B-fast`).
    @llmdoc Nunca retorna `"mk395"` quando há nome real; prioriza `active_model.id` e tenta resolver todos os
            candidatos no catálogo antes de cair num nome customizado fora do catálogo. Do objeto, lê
            `model_metadata()` quando existir (as chaves de modelo do `state()`, sem montar o estado inteiro:
            o `active_model` do `MotorReal` traz o `gdn_mxfp4_mode`) e `state()` nos demais.
            O erro dessa leitura sobe para quem chama: o ID nunca vira o modelo padrão por causa de uma falha.
    @throws o que `model_metadata()` ou `state()` levantar (por exemplo ValueError de `gdn_mxfp4_mode` inválido);
            ValueError campos do modo `-fast` inválidos no estado (`modo_gdn_mxfp4_do_estado`).
    """
    estado = motor_ou_estado
    if not isinstance(estado, dict):
        obter = getattr(motor_ou_estado, "model_metadata", None)
        if obter is None:
            obter = getattr(motor_ou_estado, "state", None)
        if obter is not None:
            estado = obter()
    modo_gdn = modo_gdn_mxfp4_do_estado(estado)
    if isinstance(estado, dict):
        ativo = estado.get("active_model")
        candidatos = [
            ativo.get("id") if isinstance(ativo, dict) else None,
            estado.get("model"),
            estado.get("model_name"),
            ativo.get("name") if isinstance(ativo, dict) else None,
        ]
        primeiro_fallback: str | None = None
        for candidato in candidatos:
            if not candidato:
                continue
            texto = str(candidato).strip()
            if not texto or texto.lower() == "mk395":
                continue
            if primeiro_fallback is None:
                primeiro_fallback = texto
            entrada = resolver_entrada_catalogo(texto)
            if entrada is not None:
                if modo_gdn != 0 and entrada["gdn_mxfp4_mode"] == 0:
                    return id_no_modo_gdn(entrada["id"], modo_gdn, entrada.get("base") or entrada.get("family"))
                return entrada["id"]
        if primeiro_fallback is not None:
            return primeiro_fallback
    return id_no_modo_gdn(MODELO_PADRAO, modo_gdn) if modo_gdn != 0 else MODELO_PADRAO


class ControladorCatalogo(NoSwitch):
    """Catálogo dos modelos para as rotas do `llm_http_server`.

    @llmdoc O contrato é o do controlador de troca do servidor. Aqui nenhuma troca passa por ele (`NoSwitch`): os modelos
            são carregados e descarregados por `POST /api/model/load` e `/api/model/unload`.
    """

    def __init__(self, perfis_vivos: Callable[[bool], dict[str, dict[str, Any]]] | None = None) -> None:
        """Inicializa o catálogo.

        @param perfis_vivos Perfis que cada modelo pode ter agora (`CoordenadorMultimodelo.perfis_catalogo`, com o parâmetro
               `somente_cache`); None no servidor de um motor só, que lista apenas o modelo dele.
        """
        super().__init__()
        self._perfis_vivos = perfis_vivos
        self._controle: ServerControl | None = None

    def bind(self, control: ServerControl) -> None:
        """Recebe o controle do servidor, uma vez, antes de ele atender.

        @param control Estado do motor e encerramento.
        """
        self._controle = control

    def refuse_model(self, model: str, state: dict[str, Any]) -> str | None:
        """Recusa em inglês do `model` que este servidor não atende, ou None para aceitá-lo.

        @param model Nome pedido pelo cliente.
        @param state Campos de modelo do motor.
        """
        return recusa_modelo_legado(model) or recusa_modelo_nao_servido(model, state)

    def request_switch(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Recusa a troca, com o pedido que a substitui.

        @param body Corpo de `POST /api/model/switch` (não usado).
        @throws ModelSwitchError Sempre, 501.
        """
        if self._perfis_vivos is None:
            return super().request_switch(body)
        raise ModelSwitchError(501, "This server loads models without a switch: send POST /api/model/load with "
                                    "{\"model\": \"<id>\"}, and \"replace\": \"<loaded id>\" to unload that one first.")

    def _perfis(self, somente_cache: bool = False) -> dict[str, dict[str, Any]]:
        """Perfis de cada modelo.

        @param somente_cache True aceita a última leitura, sem medir a memória; usado pelo `/api/state` e pelo SSE, que
               rodam a cada segundo.
        @return dict `{id_modelo: {"profiles": [perfil...], "unavailable": [{"production", "reason"}...],
                "default_production": str | None, "dll_por_producao": dict}}`; cada perfil é `{id, slots, context, label,
                production, switchable, on_trial, default}`, em ordem de contexto crescente. Vazio no servidor de um motor só.
        """
        return self._perfis_vivos(somente_cache) if self._perfis_vivos is not None else {}

    def perfis_do_modelo(self, id_modelo: str, somente_cache: bool = False) -> list[dict[str, Any]]:
        """Perfis de vagas de um modelo do catálogo.

        @param id_modelo ID público do modelo (ex.: `Qwen4-35B-A3B-fast`).
        @param somente_cache repassado a `_perfis`.
        @return list de perfis, vazia para modelo fora do catálogo ou que não pode ser carregado.
        @llmdoc Cópias rasas: quem chama pode marcar `active` sem mexer no cache.
        """
        entrada = self._perfis(somente_cache).get(id_modelo)
        return [dict(p) for p in entrada["profiles"]] if entrada else []

    def active_profile(self, state: dict | None, somente_cache: bool = True) -> dict[str, Any]:
        """Perfil de vagas que o motor vivo está servindo, casado com os do modelo quando existir.

        @param state Dicionário de `state()` (usa `slots`, `max_context` e o `kv_cache` de `active_model`).
        @param somente_cache repassado a `_perfis`: o `/api/state` não mede a memória de novo a cada segundo.
        @return dict `{id, slots, context, label, production, cataloged, matched_by_dll}`; `production` é None e
                `cataloged` False quando nenhum perfil do modelo é o vivo; `matched_by_dll` diz se o motor publicou
                a DLL e o casamento a exigiu; com o estado sem os dois números, os campos numéricos saem None.
        @llmdoc A verdade é o estado do motor, não o catálogo: um perfil que subiu fora do catálogo aparece como
                está, para a interface mostrar e nunca esconder a mudança. A produção viva é a do modelo vivo (que já
                distingue o `-fast` pelo `gdn_mxfp4`) com o mesmo perfil e, quando o motor publica a DLL em
                `active_model` (`dll_dir` e `dll`, o `MotorReal`), a mesma DLL (`chave_dll` do `motor_dll` da
                produção). É identificação, não recusa: sem casamento, `production` sai None. Motor sem DLL
                publicada (simulado) casa só pelo perfil.
        """
        vagas = state.get("slots") if isinstance(state, dict) else None
        contexto = state.get("max_context") if isinstance(state, dict) else None
        if not isinstance(vagas, int) or not isinstance(contexto, int):
            return {"id": None, "slots": None, "context": None, "label": None, "production": None,
                    "cataloged": False, "matched_by_dll": False}
        identificador = id_perfil(vagas, contexto)
        dll_viva = chave_dll_viva(state)
        modelo = id_modelo_ativo(state)
        dados = self._perfis(somente_cache).get(modelo, {})
        dlls = dados.get("dll_por_producao", {})
        casado = next((p for p in dados.get("profiles", [])
                       if p["id"] == identificador and (dll_viva is None or dlls.get(p["production"]) == dll_viva)),
                      None)
        kv_vivo = (state.get("active_model") or {}).get("kv_cache")
        return {"id": identificador, "slots": vagas, "context": contexto,
                "label": rotulo_perfil(vagas, contexto, [kv_vivo] if kv_vivo else None),
                "production": casado["production"] if casado else None, "cataloged": casado is not None,
                "matched_by_dll": dll_viva is not None}

    def context_hint(self, state: dict | None, tokens: int) -> str:
        """Explica, em inglês, o limite do perfil ativo e qual perfil caberia no pedido recusado.

        @param state Dicionário de `state()` do motor vivo.
        @param tokens Contexto que o pedido precisa (prompt mais `max_tokens`).
        @return str com o modelo, o perfil ativo e o tamanho pedido, seguidos do perfil do mesmo modelo que caberia
                (com o pedido que o carrega) ou, sem nenhum, do maior perfil do modelo e do perfil de outro modelo que
                caberia; ou de que nenhum perfil registrado cabe.
        @llmdoc Usada pela fila na recusa `context_exceeded`. Entre os perfis
                trocáveis do mesmo modelo que cabem, aponta o de menor contexto e, no empate, o de mais vagas
                (`_melhor_perfil`). Sem nenhum que caiba, diz o maior perfil do modelo e procura um perfil trocável nos
                outros modelos do catálogo (`_perfil_de_outro_modelo`). Lê os perfis do cache, sem tocar no disco.
        """
        modelo = id_modelo_ativo(state)
        ativo = self.active_profile(state, somente_cache=True)
        partes = [f"Active profile of {modelo}: {ativo['label'] or 'unknown'} per slot; this request needs "
                  f"{tokens:,} tokens."]
        perfis = [p for p in self.perfis_do_modelo(modelo, somente_cache=True) if p["id"] != ativo["id"]]
        cabem = [p for p in perfis if p["context"] >= tokens]
        trocavel = _melhor_perfil([p for p in cabem if p["switchable"]])
        if trocavel is not None:
            partes.append(f"The profile {trocavel['label']} of the same model fits: choose it in the profile "
                          f"selector of /chat or send POST /api/model/load "
                          f"{{\"model\": \"{modelo}\", \"profile\": \"{trocavel['id']}\"}}.")
            return " ".join(partes)
        if perfis:
            maior = max(perfis, key=lambda p: p["context"])
            partes.append(f"No other profile of {modelo} fits it; the largest is {maior['label']}.")
        else:
            partes.append(f"{modelo} has no other profile registered.")
        outro = self._perfil_de_outro_modelo(modelo, tokens)
        if outro is None:
            partes.append("No registered profile of any other model fits it either: shorten the conversation or "
                          "lower max_tokens.")
        else:
            id_outro, perfil = outro
            # Dois modos do mesmo modelo nunca ficam juntos: o outro só entra no lugar deste.
            troca = f", \"replace\": \"{modelo}\"" if _familia_do_id(id_outro) == _familia_do_id(modelo) else ""
            partes.append(f"The profile {perfil['label']} of the model {id_outro} fits: choose that model and "
                          f"profile in /chat or send POST /api/model/load "
                          f"{{\"model\": \"{id_outro}\", \"profile\": \"{perfil['id']}\"{troca}}}.")
        return " ".join(partes)

    def _perfil_de_outro_modelo(self, modelo: str, tokens_necessarios: int) -> tuple[str, dict[str, Any]] | None:
        """Perfil trocável de outro modelo do catálogo em que o pedido recusado caberia.

        @param modelo ID do modelo ativo (fica de fora da busca).
        @param tokens_necessarios Contexto que o pedido precisa.
        @return tupla `(id do modelo, perfil)` ou None quando nenhum perfil trocável de outro modelo cabe.
        @llmdoc Prefere a mesma família (`familia` de MODELOS_CATALOGO, o mesmo modelo no outro modo de pesos, `-fast`
                ou padrão) e, dentro dela e depois nas outras, o perfil de menor contexto que cabe e, no empate, o de
                mais vagas; o empate que sobra fica com a ordem de MODELOS_CATALOGO. Lê os perfis do cache.
        """
        familia = next((m["family"] for m in modelos_catalogo() if m["id"] == modelo), None)
        candidatos: list[tuple[int, int, int, int, str, dict[str, Any]]] = []
        for ordem, base in enumerate(modelos_catalogo()):
            if base["id"] == modelo:
                continue
            for perfil in self.perfis_do_modelo(base["id"], somente_cache=True):
                if perfil["switchable"] and perfil["context"] >= tokens_necessarios:
                    candidatos.append((0 if base["family"] == familia else 1, perfil["context"], -perfil["slots"],
                                       ordem, base["id"], perfil))
        if not candidatos:
            return None
        escolhido = min(candidatos, key=lambda c: c[:4])
        return escolhido[4], escolhido[5]

    def catalog(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        """Monta a lista de modelos, com os carregados na frente, na ordem em que foram carregados.

        @param state Estado do motor ou do `MultiEngineRouter`.
        @return Lista de dicionários de modelos reais; nunca inclui `"mk395"`.
        @llmdoc O servidor de um motor só lista apenas o modelo dele, porque não carrega outro. `available` diz se o modelo
                está carregado ou tem perfil para carregar.
        """
        ids, estados = _carregados_do_estado(state)
        ordem = {i.lower(): n for n, i in enumerate(ids)}
        perfis_por_modelo = self._perfis()
        itens: list[dict[str, Any]] = []
        for base in modelos_catalogo():
            chave = base["id"].lower()
            carregado = chave in ordem
            if not carregado and self._perfis_vivos is None:
                continue
            vivo = estados.get(chave, {})
            modo = modo_gdn_mxfp4_do_estado(vivo) if vivo else base["gdn_mxfp4_mode"]
            perfil_vivo = self.active_profile(vivo, somente_cache=False)["id"] if vivo else None
            dados = perfis_por_modelo.get(base["id"], {"profiles": [], "unavailable": [], "default_production": None})
            perfis = [dict(p, active=carregado and p["id"] == perfil_vivo) for p in dados["profiles"]]
            padrao = next((p for p in perfis if p["default"]), None)
            item: dict[str, Any] = {
                "id": base["id"],
                "name": base["name"],
                "family": base["family"],
                "owned_by": base["owned_by"],
                "production": dados["default_production"],
                "description": base["description"],
                "active": carregado,
                "loaded": carregado,
                "available": carregado or bool(perfis),
                "layers": base["layers"],
                "hidden": base["hidden"],
                "experts": base["experts"],
                "top_k": base["top_k"],
                "max_context": vivo.get("max_context") or (padrao["context"] if padrao else base["max_context"]),
                "slots": vivo.get("slots") or (padrao["slots"] if padrao else base["slots"]),
                "gdn_mxfp4": modo != 0,
                "gdn_mxfp4_mode": modo,
                "profiles": perfis,
                "active_profile": perfil_vivo,
                "unavailable_profiles": [dict(i) for i in dados["unavailable"]],
            }
            if isinstance(vivo.get("active_model"), dict):
                item["active_model"] = dict(vivo["active_model"])
            itens.append(item)

        conhecidos = {item["id"].lower() for item in itens}
        for identificador in ids:
            if identificador.lower() in conhecidos:
                continue
            vivo = estados.get(identificador.lower(), {})
            modo = modo_gdn_mxfp4_do_estado(vivo)
            ativo = vivo.get("active_model")
            itens.append({
                "id": identificador,
                "name": identificador,
                "family": identificador.lower().replace(" ", "-"),
                "owned_by": "qwen",
                "production": None,
                "description": "Active model loaded in the engine",
                "active": True,
                "loaded": True,
                "available": True,
                "max_context": vivo.get("max_context"),
                "slots": vivo.get("slots"),
                "gdn_mxfp4": modo != 0,
                "gdn_mxfp4_mode": modo,
                "active_model": dict(ativo) if isinstance(ativo, dict) else None,
                "profiles": [],
                "active_profile": self.active_profile(vivo, somente_cache=False)["id"],
                "unavailable_profiles": [],
            })
        return sorted(itens, key=lambda m: ordem.get(m["id"].lower(), len(ordem)))

    def openai_models(self, state: dict | None = None) -> list[dict[str, Any]]:
        """Formata o catálogo de modelos reais no esquema da rota `GET /v1/models` da OpenAI.

        @param state Dicionário retornado por `motor.state()` (opcional, modelo único ou `MultiEngineRouter`).
        @return Lista `data` compatível com OpenAI (`id`, `object`, `created`, `owned_by` + `active`, `loaded` e metadados).
        @llmdoc Só os carregados são listados: um pedido de outro é recusado.
        """
        agora = int(time.time())
        saida: list[dict[str, Any]] = []
        for item in self.catalog(state):
            if not item["active"]:
                continue
            entrada = {
                "id": item["id"],
                "object": "model",
                "created": agora,
                "owned_by": item["owned_by"],
                "name": item["name"],
                "active": item["active"],
                "loaded": bool(item.get("loaded", item["active"])),
                "available": item["available"],
                "production": item["production"],
                "max_context": item["max_context"],
                "slots": item["slots"],
                "gdn_mxfp4": item.get("gdn_mxfp4", False),
                "gdn_mxfp4_mode": item.get("gdn_mxfp4_mode", 0),
                "profiles": [{chave: perfil[chave] for chave in ("id", "slots", "context", "production", "active",
                                                               "switchable", "on_trial")} for perfil in item["profiles"]],
                "active_profile": item["active_profile"],
            }
            if item.get("active_model"):
                ativo_limpo = {
                    k: v for k, v in item["active_model"].items()
                    if k not in ("weights_dir", "dll", "dll_dir")
                }
                entrada["active_model"] = ativo_limpo
            saida.append(entrada)
        return saida
