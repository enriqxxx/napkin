"""`napkin import`: converte uma variante de um modelo do catálogo para o formato do motor e a registra.

Responsabilidades:
- Escolher os arquivos da origem (safetensors ou o melhor GGUF) e reconhecer de qual modelo do catálogo ela é variante;
- Montar o plano: o que vem da origem, o que é idêntico ao modelo base e pode ser copiado dele, e o que falta e vem dele;
- Mostrar o plano, pedir confirmação, converter com retomada e publicar a pasta de pesos com o manifesto;
- Avisar o servidor no ar, para a variante aparecer no menu.

@package napkin.importar
@llmdoc A pasta em conversão se chama `<id>.importing` e só ganha o nome final depois de conferida: um modelo pela metade nunca
        aparece. Identificadores em português, mensagens para a pessoa em inglês.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import functools
import json
import math
import os
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import cli, pacote, release, variantes

GIB = 1024**3
PISO_LIVRE = 6 * GIB
"""Espaço que sobra no disco depois da conversão."""
PREFIXOS_VISAO = ("vision:", "model.visual.", "vision_encoder.", "vision_language_adapter.", "patch_merger.",
                  "pre_mm_projector_norm.", "model.vision_tower.", "model.vision_adapter.", "model.vision_projection.")
"""Começo do nome dos tensores de visão, na saída e na origem; `vision:` é o do arquivo separado da torre."""
RE_PARTE_SAFETENSORS = re.compile(r"\.safetensors$")
RE_ACOMPANHANTE = re.compile(r"(^|[/_.-])(mmproj|dflash\d*)([/_.-]|$)|(^|/)(mtp|imatrix|draft|lora|patch)([/_.-]|$)", re.IGNORECASE)
"""GGUF que não é o modelo: visão, rascunhador, matriz de importância, remendo ou só o MTP. As outras palavras no meio do nome são
de um modelo completo: com o MTP dentro, com um LoRA já somado ou quantizado com uma matriz de importância."""
ORDEM_GGUF = ("BF16", "F16", "Q8_K", "Q8_0", "MXFP4", "Q6_K", "Q5_K", "Q5_1", "Q5_0", "Q4_K", "IQ4_NL", "IQ4_XS", "Q4_1", "Q4_0", "Q3_K",
              "IQ3", "Q2_K", "IQ2", "IQ1", "TQ")
"""Formatos no nome de um GGUF, do que perde menos ao que perde mais."""
MENOR_MODELO = 5 * 10**9
"""Bytes abaixo dos quais um GGUF é um LoRA ou um rascunhador: nenhum modelo do catálogo cabe nisso, nem em 1 bit."""
BYTES_NO_GGUF = {b: 256 + i for i, b in enumerate([*range(33), *range(127, 161), 173])}
"""Bytes que o GGUF guarda no texto de um token com outro caractere, na tabela do GPT-2; os demais são os do Latin-1."""
PARAMETROS_DO_MOTOR = ("num_experts_per_tok", "rope_theta", "partial_rotary_factor", "mrope_section", "rope_type", "rms_norm_eps",
                       "norm_eps", "post_norm_eps", "hidden_act", "hidden_activation", "routed_scale", "renorm_strategy",
                       "output_gate_type", "indexer_budget", "indexer_compress_ratio", "topk", "router_bias_space", "lower_bound",
                       "max_forget", "squared_relu_tanh_clamp_scale", "final_logit_softcapping", "output_multiplier",
                       "qk_scale_factor", "sliding_window")
"""Parâmetros fixos no motor que um treino pode mudar sem mudar a forma dos pesos."""
PARAMETROS_GGUF = {
    "nemochonk": {"expert_used_count": "moe.num_experts_per_tok", "rope.freq_base": "rope_theta",
                  "attention.layer_norm_rms_epsilon": "norm_eps", "expert_weights_scale": "moe.routed_scale",
                  "router_bias_space": "moe.router_bias_space"},
    "qwen": {"expert_used_count": "num_experts_per_tok", "rope.freq_base": "rope_parameters.rope_theta",
             "attention.layer_norm_rms_epsilon": "rms_norm_eps"},
    "muse-glimmer": {"rope.freq_base": "rope_parameters.rope_theta", "attention.layer_norm_rms_epsilon": "rms_norm_eps",
                     "attention.sliding_window": "sliding_window", "final_logit_softcapping": "final_logit_softcapping",
                     "logit_scale": "output_multiplier"},
}
"""Metadado do GGUF, sem a arquitetura -> o mesmo parâmetro na configuração do modelo base."""
PARAMETROS_CONFIG_MISTRAL = {"num_experts_per_tok": "moe.num_experts_per_tok", "rope_theta": "rope_theta", "rms_norm_eps": "norm_eps",
                             "routed_scaling_factor": "moe.routed_scale", "index_topk": "dsa.topk",
                             "indexer_norm_eps": "dsa.norm_eps"}
"""Parâmetro no `config.json` do Mistral, o das versões em MLX -> o mesmo no `params.json`."""
RE_SUFIXO_NOME = re.compile(r"[-_.](GGUF|safetensors|BF16|F16|(?:UD-)?I?Q\d\w*|MXFP4\w*)$", re.IGNORECASE)


@dataclass
class Origem:
    """Tensores lidos da origem, já com os acompanhantes."""

    fonte: object
    formato: str
    brutos: dict
    rotulo: str
    nome: str
    metadados: dict = field(default_factory=dict)
    arquivo: str | None = None
    avisos: list[str] = field(default_factory=list)


@dataclass
class Base:
    """Modelo do catálogo que serve de molde: leiaute da saída e onde ler cada tensor dele."""

    modelo: dict
    leiaute: object
    brutos: dict
    texto: dict
    local: Path | None
    a_converter: dict
    """Trechos dos tensores que o repositório do modelo base ainda guarda em BF16, por nome."""
    mtp_novo: object
    """Função que devolve os trechos do MTP que o catálogo pede, ou None quando os de `brutos` já são ele."""
    ler_pequeno: object
    copiar_pequenos: object


def grupos_gguf(fonte) -> dict[str, list[str]]:
    """Modelos em GGUF de uma fonte.

    @param fonte Fonte aberta.
    @return dict[str, list[str]] Primeira parte de cada modelo -> todas as partes, do melhor formato para o pior.
    @llmdoc No mesmo formato, ou sem formato conhecido no nome, o maior vem antes: tem mais bits nos mesmos tensores.
    """
    from .converters.fontes import RE_PARTE_GGUF, partes_do_gguf
    grupos: dict[str, list[str]] = {}
    for nome in sorted(fonte.arquivos):
        parte = RE_PARTE_GGUF.search(nome)
        if not nome.lower().endswith(".gguf") or RE_ACOMPANHANTE.search(nome) or (parte and int(parte.group(1)) != 1):
            continue
        grupos[nome] = partes_do_gguf(nome)

    def posicao(nome: str) -> int:
        folha = nome.rsplit("/", 1)[-1].upper()
        return next((i for i, f in enumerate(ORDEM_GGUF) if re.search(rf"(?<![A-Z0-9]){f}", folha)), len(ORDEM_GGUF))

    return dict(sorted(grupos.items(), key=lambda g: (posicao(g[0]), -_bytes_das_partes(fonte, g[1]), g[0])))


def _bytes_das_partes(fonte, partes: list[str]) -> int:
    """Tamanho de um GGUF dividido. @param fonte Fonte aberta. @param partes Partes. @return int Bytes das que a fonte tem."""
    return sum(fonte.arquivos[p].tamanho for p in partes if p in fonte.arquivos)


def _acompanhante(fonte, tipo: str) -> str | None:
    """Melhor GGUF de MTP ou de visão ao lado do modelo.

    @param fonte Fonte aberta. @param tipo `mtp` ou `mmproj`.
    @return str | None Caminho, ou None.
    """
    from .converters.fontes import RE_PARTE_GGUF
    achados = [n for n in fonte.arquivos if n.lower().endswith(".gguf") and not RE_PARTE_GGUF.search(n)
               and re.search(r"(^|[_.-])mmproj([_.-]|$)" if tipo == "mmproj" else rf"^{tipo}", n.rsplit("/", 1)[-1].lower())
               and "shared" not in n.lower()]
    ordem = [f.lower() for f in ORDEM_GGUF]
    return min(achados, key=lambda n: (next((i for i, f in enumerate(ordem) if f in n.lower()), len(ordem)), n), default=None)


def _recusar_formato(fonte, nomes: list[str]) -> None:
    """Recusa, com o motivo, origens que o conversor não lê.

    @param fonte Fonte aberta. @param nomes Arquivos dela.
    @return None
    @throws SystemExit Formato recusado.
    """
    dica = "Look for the same model in BF16 safetensors, or in GGUF (BF16 or Q8_0 give the best result)."
    config = json.loads(fonte.ler_arquivo("config.json")) if "config.json" in nomes else {}
    metodo = str((config.get("quantization_config") or {}).get("quant_method") or "").lower()
    if metodo == "exl3" or "exl3" in fonte.nome.lower():
        raise SystemExit("EXL3 models cannot be imported: their weights are stored in a rotated, trellis-coded form that only "
                         f"ExLlamaV3 decodes. {dica}")
    pesos = [n for n in nomes if n.endswith((".safetensors", ".gguf"))]
    if not pesos and any(n.endswith((".bin", ".pt", ".pth", ".ckpt")) for n in nomes):
        raise SystemExit("PyTorch .bin files cannot be imported: opening them can run code hidden in the file. " + dica)
    if not pesos:
        raise SystemExit(f"no safetensors or GGUF weights found in {fonte.rotulo}. {dica}")


def ler_origem(texto: str, arquivo_pedido: str | None) -> Origem:
    """Abre a origem e lê os cabeçalhos dos pesos.

    @param texto Origem dada pela pessoa. @param arquivo_pedido `--file`, ou None.
    @return Origem Tensores e metadados.
    @throws SystemExit Origem ilegível, sem pesos ou com um arquivo pedido que não existe.
    @llmdoc Lê apenas cabeçalhos (`safetensors`, `GGUF` ou `adapter_model.safetensors` de LoRA) sem baixar os pesos.
    """
    from .converters.calculados import desquantizar, ler_config
    from .converters.fontes import abrir_fonte, partes_do_gguf
    from .converters.mapa_qwen import VISAO
    from .converters.tensores import ler_gguf, tensores_safetensors
    fonte, apontado = abrir_fonte(texto)
    nomes = list(fonte.arquivos)
    _recusar_formato(fonte, nomes)
    if "adapter_config.json" in nomes and not (arquivo_pedido and arquivo_pedido.lower().endswith(".gguf")):
        return _ler_lora(fonte)
    grupos = grupos_gguf(fonte)
    escolhido = arquivo_pedido or apontado
    pedido = escolhido if escolhido in nomes else None
    if pedido and RE_PARTE_SAFETENSORS.search(pedido):
        escolhido, grupos = None, {}
    elif pedido and pedido.lower().endswith(".gguf") and not any(pedido in partes for partes in grupos.values()):
        partes = partes_do_gguf(pedido)
        grupos[partes[0]] = partes
    inteiros = {g: partes for g, partes in grupos.items() if pedido in partes or
                sum(fonte.arquivos[p].tamanho for p in partes if p in fonte.arquivos) >= MENOR_MODELO}
    grupos = inteiros or grupos
    safetensors = [n for n in nomes if RE_PARTE_SAFETENSORS.search(n) and "/" not in n]
    indice = next((n for n in ("consolidated.safetensors.index.json", "model.safetensors.index.json") if n in nomes), None)
    if indice is not None:
        do_indice = sorted(set(json.loads(fonte.ler_arquivo(indice))["weight_map"].values()))
        faltam = [n for n in do_indice if n not in fonte.arquivos]
        if faltam and escolhido is None and not grupos:
            raise SystemExit(f"the source is incomplete: {faltam[0]} is missing")
        safetensors = [] if faltam else do_indice
    if pedido and escolhido is None and pedido not in safetensors:
        raise SystemExit(f"{pedido} is not part of the main model of {fonte.rotulo}: download it to a folder of its own, with its "
                         "config.json, and import that folder")
    if escolhido is None and safetensors:
        mapa = json.loads(fonte.ler_arquivo(indice))["weight_map"] if indice else None
        brutos = desquantizar(fonte, tensores_safetensors(fonte, safetensors, mapa), ler_config(fonte))
        return Origem(fonte, "safetensors", brutos, fonte.rotulo, fonte.nome)
    if escolhido is not None:
        achados = [g for g, partes in grupos.items() if escolhido in partes or escolhido.lower() in g.lower()]
        exatos = [g for g in achados if escolhido in grupos[g]]
        achados = exatos or achados
        if len(achados) != 1:
            raise SystemExit(f"--file {escolhido!r} matches {len(achados)} GGUF models; choose one of:\n  "
                             + "\n  ".join(achados or grupos))
        escolhido = achados[0]
    elif grupos:
        escolhido = next(iter(grupos))
        if len(grupos) > 1:
            print("GGUF files in the source, best first:\n  " + "\n  ".join(
                f"{_bytes_das_partes(fonte, partes) / 1e9:7.1f} GB  {g}"
                for g, partes in grupos.items()) + "\nUse --file to choose another one.\n", flush=True)
    else:
        raise SystemExit(f"no model weights found in {fonte.rotulo}")
    faltam = [p for p in grupos[escolhido] if p not in fonte.arquivos]
    if faltam:
        raise SystemExit(f"{escolhido} is incomplete in the source: {faltam[0]} is missing")
    origem = Origem(fonte, "gguf", {}, fonte.rotulo, fonte.nome, arquivo=escolhido)
    mtp, visao = _acompanhante(fonte, "mtp"), _acompanhante(fonte, "mmproj")
    arquivos = [*grupos[escolhido], *(a for a in (mtp, visao) if a)]
    with ThreadPoolExecutor(len(arquivos)) as grupo:
        lidos = dict(zip(arquivos, grupo.map(lambda a: ler_gguf(fonte, a), arquivos)))
    for parte in grupos[escolhido]:
        origem.metadados = {**lidos[parte][0], **origem.metadados}
        origem.brutos.update(lidos[parte][1])
    tipo = origem.metadados.get("general.type", "model")
    if tipo != "model":
        raise SystemExit(f"{escolhido} is not a whole model, but a GGUF of type {tipo!r}. A LoRA can be imported in safetensors, with "
                         "its adapter_config.json")
    if mtp and not any(".nextn." in n for n in origem.brutos):
        for nome, bruto in lidos[mtp][1].items():
            origem.brutos.setdefault(nome, bruto)
    if visao:
        origem.brutos.update({VISAO + n: b for n, b in lidos[visao][1].items()})
    return origem


def _nomes_oficiais_lora(modelo: dict) -> set[str]:
    """Nomes aceitos em `base_model_name_or_path` de um `adapter_config.json` para `modelo`.

    @param modelo Entrada de `models/catalog.json`.
    @return set[str] Folhas minúsculas aceitas (ex.: `muse-glimmer-1.5-30b` e `muse-glimmer-1.5-30b-int4`).
    @llmdoc Adaptadores PEFT do Muse Glimmer 1.5 referenciam o checkpoint BF16 (`Muse-Glimmer-1.5-30B`) ou o QAT INT4.
    """
    oficial = modelo["official"]["huggingface"].split("/")[1].lower()
    nomes = {oficial, modelo["huggingface"].split("/")[1].lower()}
    if modelo.get("model_type") == "muse_glimmer":
        nomes.add(oficial.removesuffix("-int4"))
    return nomes


def _ler_lora(fonte) -> Origem:
    """Abre um LoRA e o soma aos pesos oficiais do modelo em que ele foi treinado.

    @param fonte Fonte do adaptador.
    @return Origem Os pesos oficiais, com os tensores do LoRA somados.
    @throws SystemExit LoRA de um modelo que não é do catálogo.
    @llmdoc Reconhece todos os modelos do catálogo (MoE e densos), aplicando `normalizar_glimmer` em `muse_glimmer`.
    """
    from .converters.calculados import ler_config, somar_lora
    from .converters.fontes import FonteHuggingFace
    from .converters.mapa_glimmer import normalizar_glimmer
    from .converters.mapa_qwen import _normalizar
    from .converters.tensores import tensores_safetensors
    if "adapter_model.safetensors" not in fonte.arquivos:
        raise SystemExit(f"{fonte.rotulo} has an adapter_config.json but no adapter_model.safetensors")
    config = ler_config(fonte, "adapter_config.json")
    treinado = str(config.get("base_model_name_or_path") or "")
    folha = treinado.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].lower()
    importaveis = list(cli.carregar_catalogo())
    modelo = next((m for m in importaveis if folha in _nomes_oficiais_lora(m)), None)
    if modelo is None:
        oficiais = ", ".join(m["official"]["huggingface"] for m in importaveis)
        raise SystemExit(f"this LoRA was trained on {treinado or 'an unnamed model'}. Only the ones trained on {oficiais} can be "
                         "imported: merge it into its model and import the result")
    oficial = FonteHuggingFace(modelo["official"]["huggingface"], modelo["official"]["revision"])
    indice = next(n for n in ("consolidated.safetensors.index.json", "model.safetensors.index.json") if n in oficial.arquivos)
    mapa = json.loads(oficial.ler_arquivo(indice))["weight_map"]
    normalizador = (
        str if modelo["model_type"] == "nemochonk"
        else normalizar_glimmer if modelo["model_type"] == "muse_glimmer"
        else _normalizar
    )
    brutos = somar_lora(tensores_safetensors(oficial, sorted(set(mapa.values())), mapa), fonte,
                        tensores_safetensors(fonte, ["adapter_model.safetensors"]), config,
                        normalizador)
    return Origem(oficial, "safetensors", brutos, f"{fonte.rotulo} on {oficial.rotulo}", fonte.nome)


def reconhecer_modelo(origem: Origem) -> dict:
    """Descobre de qual modelo do catálogo a origem é variante, pelas dimensões.

    @param origem Origem lida.
    @return dict Entrada do catálogo.
    @throws SystemExit Arquitetura ou tamanho que nenhum motor instalado atende, com as dimensões achadas.
    @llmdoc Casa modelos MoE por `(layers, hidden, experts)` e modelos densos (`experts` ausente ou `0`) por
            `(layers, hidden, intermediate)`.
    """
    from .converters.mapa_mistral import eh_mlx
    if origem.formato == "gguf":
        arquitetura = origem.metadados.get("general.architecture", "")
        ler = lambda chave: origem.metadados.get(f"{arquitetura}.{chave}")  # noqa: E731
        camadas = (ler("block_count") or 0) - (ler("nextn_predict_layers") or 0)
        achado = {
            "layers": camadas,
            "hidden": ler("embedding_length"),
            "experts": ler("expert_count") or 0,
            "intermediate": ler("feed_forward_length"),
        }
    else:
        numeros, experts, oculto, intermediario = set(), 0, 0, 0
        for nome, bruto in origem.brutos.items():
            eh_visao = "visual" in nome or "vision" in nome
            camada = re.search(r"(?<!visual\.)(?<!mtp\.)\blayers\.(\d+)\.", nome)
            if camada and not eh_visao and not nome.startswith("mtp"):
                numeros.add(int(camada.group(1)))
            if re.search(r"\bmlp\.gate\.weight$|\bffn\.gate\.weight$|\.gate\.weight$", nome) and len(bruto.forma) == 2:
                experts = max(experts, bruto.forma[0])
            if re.search(r"(embed_tokens|tok_embeddings)\.weight$", nome):
                oculto = bruto.forma[-1] * (2 if bruto.tipo == "U8" else 1)
            elif re.search(r"(embed_tokens|tok_embeddings)\.weight_packed$", nome) and bruto.tipo == "U8":
                oculto = bruto.forma[-1] * 2
            if not eh_visao and not nome.startswith("mtp") and len(bruto.forma) == 2:
                if re.search(r"\bmlp\.(gate_proj|up_proj)\.(weight|weight_packed)$", nome):
                    intermediario = max(intermediario, bruto.forma[0])
                elif re.search(r"\bmlp\.gate_up_proj\.(weight|weight_packed)$", nome):
                    intermediario = max(intermediario, bruto.forma[0] // 2)
        achado = {"layers": len(numeros), "hidden": oculto, "experts": experts, "intermediate": intermediario or None}
    juntas = origem.formato == "gguf" or eh_mlx(origem.brutos)
    importaveis = list(cli.carregar_catalogo())
    for modelo in importaveis:
        d = modelo["dimensions"]
        if d.get("experts"):
            medidas = {"hidden": d["hidden"], "experts": d["experts"]}
            achado_moe = {"layers": achado["layers"], "hidden": achado["hidden"], "experts": achado["experts"]}
            if achado_moe == {"layers": d.get("gguf_layers", d["layers"]) if juntas else d["layers"], **medidas}:
                return modelo
            if achado_moe == {"layers": d.get("gguf_layers"), **medidas}:
                raise SystemExit(f"this is {modelo['name']} with tensor names this import does not know. In MLX, it reads the ones "
                                 "of mlx-vlm, used by mlx-community")
        elif not achado["experts"] and (
            achado["layers"] == d["layers"]
            and achado["hidden"] == d["hidden"]
            and achado.get("intermediate") == d.get("intermediate")
        ):
            return modelo
    suportados = "\n  ".join(f"{m['name']}: {_dimensoes(m['dimensions'])}" for m in importaveis)
    raise SystemExit(f"this model has {_dimensoes(achado)}. The engines of NAPKIN are compiled for these sizes only:\n  "
                     f"{suportados}\nA model with another architecture, another size or pruned experts needs its own engine.")


def _dimensoes(d: dict) -> str:
    """Dimensões em texto.

    @param d Dicionário com `layers`, `hidden` e `experts` (MoE) ou `intermediate` (denso).
    @return str Descrição legível em inglês.
    @llmdoc Exibe `dense FFN <intermediate>` quando o modelo é denso (`experts` ausente ou zero).
    """
    if d.get("experts"):
        return f"{d['layers']} layers, hidden size {d['hidden']}, {d['experts']} experts"
    if d.get("intermediate"):
        return f"{d['layers']} layers, hidden size {d['hidden']}, dense FFN {d['intermediate']}"
    return f"{d['layers']} layers, hidden size {d['hidden']}, dense"


def abrir_base(modelo: dict) -> Base:
    """Abre o modelo base: a pasta instalada ou, sem ela, o repositório do catálogo.

    @param modelo Entrada do catálogo.
    @return Base Leiaute da saída com a torre de visão.
    @llmdoc Só lê cabeçalhos. Sem a pasta, o que a variante precisar do modelo base vem do Hugging Face durante a conversão, e o
            modelo base nunca é gravado no disco.
    """
    from .converters import conversor_qwen4 as cq
    from .converters.escritor import Alvo, Trecho, leiaute_da_fonte, montar_leiaute
    from .converters.fontes import FonteHuggingFace, FontePasta
    from .converters.mapa_qwen import VISAO
    from .converters.recibo_qwen4 import mtp_atualizado
    from .converters.tensores import Bruto
    pasta = cli.pasta_pesos_raiz() / modelo["id"]
    local = cli.pesos_prontos(pasta, modelo)
    nome_indice = ("consolidated" if modelo["model_type"] == "nemochonk" else "model") + ".safetensors.index.json"
    plano, a_converter = None, {}
    conversor = modelo.get("converter") or {}
    eh_glimmer = modelo["model_type"] == "muse_glimmer"
    if local:
        fonte = FontePasta(pasta)
        mapa_idx = json.loads(fonte.ler_arquivo(nome_indice))["weight_map"]
        arquivos = {a for n, a in mapa_idx.items() if not (eh_glimmer and n.startswith(pacote.PREFIXOS_VISUAIS_VITG14))}
    else:
        fonte = FonteHuggingFace(modelo["huggingface"], modelo.get("revision") or conversor.get("revision"))
        if conversor:
            plano = cq.planejar(cq.Fonte(fonte.repositorio, fonte.revisao))
        else:
            mapa_idx = json.loads(fonte.ler_arquivo(nome_indice))["weight_map"]
            arquivos = {a for n, a in mapa_idx.items() if not (eh_glimmer and n.startswith(pacote.PREFIXOS_VISUAIS_VITG14))}
    if plano is None:
        leiaute = leiaute_da_fonte(fonte, {a: fonte.arquivos[a].tamanho for a in arquivos})
        brutos = {n: Bruto(fonte, a.arquivo, a.inicio, n, a.dtype, a.forma) for n, a in leiaute.alvos.items()}
    else:
        cabecalhos = {s.arquivo: cq.montar_cabecalho(s) for s in plano.shards}
        tensores: dict[str, list] = {}
        for s in plano.shards:
            posicao = len(cabecalhos[s.arquivo])
            for t in s.tensores:
                tensores.setdefault(s.arquivo, []).append((t.nome, t.dtype, t.forma, posicao))
                posicao += t.bytes
        leiaute = montar_leiaute(cabecalhos, tensores, {s.arquivo: len(cabecalhos[s.arquivo]) + s.bytes_dados
                                                        for s in plano.shards})
        brutos = {t.nome: Bruto(fonte, t.origem.arquivo, t.origem.inicio, t.nome, t.origem.dtype, t.origem.forma)
                  for s in plano.shards for t in s.tensores if t.transformacao == "copia"}
        for t in (t for s in plano.shards for t in s.tensores if t.transformacao in ("mxfp4_peso", "fp8_ngram")):
            bruto = Bruto(fonte, t.origem.arquivo, t.origem.inicio, t.origem.nome, t.origem.dtype, t.origem.forma)
            a_converter[t.nome] = [Trecho(bruto, 0, bruto.linhas, t.nome)]
    molde = pacote.carregar_molde(modelo["id"])
    formato_visao = molde.get("formato_visao", "qwen")
    candidatos_torre = [
        cli.PASTA_KERNELS_PADRAO / modelo["id"] / pacote.SUBPASTA_VISAO_PESOS / pacote.NOME_SHARD_VISAO,
        pasta / pacote.SUBPASTA_VISAO_PESOS / pacote.NOME_SHARD_VISAO,
    ]
    if local and eh_glimmer:
        shard_vit = pacote._shard_visao_vitg14_no_checkpoint(pasta)
        if shard_vit is not None:
            candidatos_torre.append(shard_vit)
    torre = next((t for t in candidatos_torre if pacote.validar_shard_visao(t, formato=formato_visao)[0]), None)
    if torre is not None:
        fonte_visao = FontePasta(torre)
        visao = leiaute_da_fonte(fonte_visao, {torre.name: torre.stat().st_size})
        cabecalho = visao.cabecalhos[torre.name]
        lidos = [
            Bruto(fonte_visao, torre.name, a.inicio, n, a.dtype, a.forma)
            for n, a in sorted(visao.alvos.items(), key=lambda item: item[1].inicio)
        ]
    else:
        cabecalho, lidos = _torre_do_repositorio(modelo, fonte if isinstance(fonte, FonteHuggingFace) else FonteHuggingFace(
            modelo["huggingface"], modelo.get("revision") or conversor.get("revision")))
    destino = f"{pacote.SUBPASTA_VISAO_PESOS}/{pacote.NOME_SHARD_VISAO}"
    tensores_visao: list[tuple[str, str, tuple[int, ...], int]] = []
    posicao = len(cabecalho)
    for b in lidos:
        tensores_visao.append((VISAO + b.nome, b.tipo, b.forma, posicao))
        brutos[VISAO + b.nome] = b
        posicao += b.linhas * b.bytes_linha
    leiaute_visao = montar_leiaute({destino: cabecalho}, {destino: tensores_visao}, {destino: posicao})
    leiaute.alvos.update(leiaute_visao.alvos)
    leiaute.cabecalhos[destino], leiaute.tamanhos[destino] = cabecalho, posicao
    config = "params.json" if modelo["model_type"] == "nemochonk" else "config.json"
    texto = json.loads(fonte.ler_arquivo(config))

    def copiar_pequenos(saida: Path) -> None:
        """Grava os arquivos que não são pesos: índice, configuração, tokenizador e licença.

        @param saida Pasta da variante em conversão.
        @return None
        @llmdoc Em `muse_glimmer`, remove do `model.safetensors.index.json` os tensores visuais movidos para `vision/`.
        """
        if plano is not None:
            cq.copiar_pequenos(cq.Fonte(fonte.repositorio, fonte.revisao), plano, saida)
            cq.gravar_indice(plano, saida)
            return
        for nome in fonte.arquivos:
            if nome.endswith((".safetensors", ".lock")) or nome.startswith((
                "conversao-",
                f"{pacote.SUBPASTA_VISAO_PESOS}/",
                "dflash2/",
            )) or nome in ("README.md", ".gitattributes", variantes.NOME_MANIFESTO, "napkin-glimmer15-int4-receipt.json"):
                continue
            (saida / nome).parent.mkdir(parents=True, exist_ok=True)
            (saida / nome).write_bytes(fonte.ler_arquivo(nome))
        if eh_glimmer:
            if (saida / nome_indice).is_file():
                idx_json = json.loads((saida / nome_indice).read_text(encoding="utf-8"))
                wm = {k: v for k, v in idx_json["weight_map"].items() if not k.startswith(pacote.PREFIXOS_VISUAIS_VITG14)}
                idx_json["weight_map"] = wm
                if isinstance(idx_json.get("metadata"), dict):
                    idx_json["metadata"]["total_size"] = sum(
                        a.linhas * a.bytes_linha for n, a in leiaute.alvos.items() if not n.startswith(VISAO)
                    )
                pacote.gravar_json(saida / nome_indice, idx_json)
            molde_var = pacote.molde_do_modelo(
                {"id": saida.name.removesuffix(variantes.SUFIXO_EM_ANDAMENTO), "base": modelo["id"]}
            )
            _, ok_df2, _ = pacote.resolver_pasta_dflash2(
                molde_var, cli.PASTA_KERNELS_PADRAO / modelo["id"], pasta_pesos=saida
            )
            if not ok_df2:
                def _gravar_arquivo_fonte_df2(src_df2, nome_arq: str, dst_df2: Path) -> None:
                    tam_df2 = int(src_df2.arquivos[nome_arq].tamanho)
                    dst_df2.parent.mkdir(parents=True, exist_ok=True)
                    tmp_df2 = dst_df2.with_name(dst_df2.name + ".parcial")
                    try:
                        with open(tmp_df2, "wb") as arq_out:
                            pos_df2 = 0
                            while pos_df2 < tam_df2:
                                n_ler = min(16 << 20, tam_df2 - pos_df2)
                                arq_out.write(src_df2.ler(nome_arq, pos_df2, n_ler))
                                pos_df2 += n_ler
                            arq_out.flush()
                            os.fsync(arq_out.fileno())
                        if tmp_df2.stat().st_size != tam_df2:
                            raise OSError(
                                f"{dst_df2}: downloaded {tmp_df2.stat().st_size} bytes, expected {tam_df2}"
                            )
                        os.replace(tmp_df2, dst_df2)
                    except BaseException:
                        tmp_df2.unlink(missing_ok=True)
                        raise

                arqs_df2 = sorted(n for n in fonte.arquivos if n.startswith("dflash2/") and not n.endswith(".lock"))
                if arqs_df2:
                    for nome_df2 in arqs_df2:
                        _gravar_arquivo_fonte_df2(fonte, nome_df2, saida / nome_df2)
                    _, ok_df2, _ = pacote.resolver_pasta_dflash2(
                        molde_var, cli.PASTA_KERNELS_PADRAO / modelo["id"], pasta_pesos=saida
                    )
                if not ok_df2:
                    drafter_cfg = modelo.get("drafter")
                    if isinstance(drafter_cfg, dict) and drafter_cfg.get("huggingface"):
                        fonte_df2 = FonteHuggingFace(drafter_cfg["huggingface"], drafter_cfg.get("revision"))
                        arqs_remotos_df2 = sorted(
                            n for n in fonte_df2.arquivos
                            if not n.endswith(".lock") and n not in ("README.md", ".gitattributes")
                        )
                        for nome_df2 in arqs_remotos_df2:
                            _gravar_arquivo_fonte_df2(fonte_df2, nome_df2, saida / "dflash2" / nome_df2)
                _, ok_df2_final, motivo_df2 = pacote.resolver_pasta_dflash2(
                    molde_var, cli.PASTA_KERNELS_PADRAO / modelo["id"], pasta_pesos=saida
                )
                if not ok_df2_final:
                    raise RuntimeError(
                        f"failed to provision DFlash2 drafter for {modelo['id']} ({motivo_df2}); "
                        f"run 'napkin pull {modelo['id']}' to download the official drafter"
                    )

    def ler_pequeno(nome: str) -> bytes:
        """Lê um arquivo do tokenizador como ele fica na pasta de pesos. @param nome Nome. @return bytes Conteúdo."""
        return fonte.ler_arquivo(nome if plano is None else f"tokenizer-compat/{nome}")

    pedido = conversor.get("mtp")
    mtp_novo = functools.cache(lambda: _mtp_do_repositorio(pedido, leiaute)) \
        if pedido and not (local and mtp_atualizado(pasta, repositorio=pedido["huggingface"], revisao=pedido["revision"])) else None
    return Base(modelo, leiaute, brutos, texto.get("text_config", texto), pasta if local else None, a_converter, mtp_novo,
                ler_pequeno, copiar_pequenos)


def _torre_do_repositorio(modelo: dict, fonte) -> tuple[bytes, list]:
    """Monta o cabeçalho da torre de visão a partir dos cabeçalhos do repositório do modelo base.

    @param modelo Entrada do catálogo. @param fonte Repositório dele.
    @return tuple `(cabeçalho do arquivo da torre, tensores no repositório, na ordem do arquivo)`.
    @throws ValueError Repositório sem a torre esperada.
    @llmdoc Suporta `pixtral` (`nemochonk`), `vit_g14` (`muse_glimmer`, `1.309` ou `809` tensores) e `qwen` (`333` tensores).
    """
    from .converters import conversor_mistral5
    from .converters import conversor_qwen4 as cq
    from .converters.mapa_qwen import PREFIXO_VISUAL
    from .converters.tensores import Bruto
    if modelo["model_type"] == "nemochonk":
        plano = conversor_mistral5.planejar_torre_visao_pixtral(conversor_mistral5.FonteMistral5(fonte.repositorio, fonte.revisao))
        cabecalho = len(plano.cabecalho_bytes).to_bytes(8, "little") + plano.cabecalho_bytes
        return cabecalho, [Bruto(fonte, t.shard, t.inicio_arquivo, t.nome, t.dtype, t.shape) for t in plano.tensores]
    if modelo["model_type"] == "muse_glimmer":
        mapa = json.loads(fonte.ler_arquivo("model.safetensors.index.json"))["weight_map"]
        shards_vis = sorted({a for n, a in mapa.items() if n.startswith(pacote.PREFIXOS_VISUAIS_VITG14)})
        tensores = sorted(
            (t for a in shards_vis for t in cq.ler_cabecalho(fonte, a)[1] if t.nome.startswith(pacote.PREFIXOS_VISUAIS_VITG14)),
            key=lambda t: (t.arquivo, t.inicio),
        )
        if len(tensores) not in pacote.TENSORES_TORRE_VISAO_VITG14_ACEITOS or any(
            t.dtype not in pacote.BYTES_POR_ELEMENTO_SAFETENSORS for t in tensores
        ):
            raise ValueError(f"{fonte.rotulo} does not have the ViT-G/14 vision tower of {modelo['id']}")
        cabecalho, _ = cq._montar_cabecalho_torre_visao(tensores, fonte.rotulo)
        return cabecalho, [Bruto(fonte, t.arquivo, t.inicio, t.nome, t.dtype, t.forma) for t in tensores]
    mapa = json.loads(fonte.ler_arquivo("model.safetensors.index.json"))["weight_map"]
    tensores = sorted((t for a in sorted({a for n, a in mapa.items() if n.startswith(PREFIXO_VISUAL)})
                       for t in cq.ler_cabecalho(fonte, a)[1] if t.nome.startswith(PREFIXO_VISUAL)), key=lambda t: t.nome)
    if len(tensores) != pacote.TENSORES_TORRE_VISAO_ESPERADOS or any(t.dtype != "BF16" for t in tensores):
        raise ValueError(f"{fonte.rotulo} does not have the vision tower of {modelo['id']}")
    cabecalho, _ = cq._montar_cabecalho_torre_visao(tensores, fonte.rotulo)
    return cabecalho, [Bruto(fonte, t.arquivo, t.inicio, t.nome, t.dtype, t.forma) for t in tensores]


def _mtp_do_repositorio(mtp: dict, leiaute) -> dict[str, list]:
    """Liga o MTP mais novo, que está noutro repositório, aos tensores da saída.

    @param mtp `converter.mtp` do catálogo. @param leiaute Saída.
    @return dict[str, list[Trecho]] Trechos de cada tensor do MTP.
    @throws ValueError MTP de outro formato.
    """
    from .converters.conversor_qwen4 import PREFIXO_MTP
    from .converters.escritor import Leiaute
    from .converters.fontes import FonteHuggingFace
    from .converters.mapa_qwen import mapear_safetensors
    from .converters.tensores import tensores_safetensors
    fonte = FonteHuggingFace(mtp["huggingface"], mtp["revision"])
    mapa = {n: a for n, a in json.loads(fonte.ler_arquivo("model.safetensors.index.json"))["weight_map"].items()
            if n.startswith(PREFIXO_MTP)}
    brutos = {n: b for n, b in tensores_safetensors(fonte, sorted(set(mapa.values()))).items() if n in mapa}
    trechos, faltam, sobram = mapear_safetensors(brutos, Leiaute({}, {}, {n: a for n, a in leiaute.alvos.items()
                                                                          if n.startswith(PREFIXO_MTP)}))
    if faltam or sobram:
        raise ValueError(f"the MTP of {fonte.rotulo} does not match the engine: {sorted(faltam | sobram)[0]}")
    por_alvo: dict[str, list] = {}
    for t in trechos:
        por_alvo.setdefault(t.alvo, []).append(t)
    return por_alvo


def _acompanhantes_alvo(alvo) -> tuple[str, ...]:
    """Nomes dos tensores auxiliares (`escala` e `deslocamento`) que andam junto com `alvo`.

    @param alvo `Alvo` do leiaute de saída.
    @return tuple[str, ...] Nomes dos tensores auxiliares associados (`0`, `1` ou `2` nomes).
    @llmdoc Cobre pares `MXFP4`/`Int8SymG32` e triplas `FractionalQ4G256`/`Int4AffineG32`.
    """
    return tuple(aux.nome for aux in (alvo.escala, alvo.deslocamento) if aux is not None)


def _da_base(base: Base, nomes) -> list:
    """Trechos que trazem tensores do modelo base.

    @param base Modelo base. @param nomes Tensores principais da saída, sem escalas/offsets auxiliares.
    @return list[Trecho] Cópias diretas, ou a mesma conversão do `napkin pull` no que o repositório guarda em BF16.
    @llmdoc Inclui automaticamente `escala` e `deslocamento` de cada tensor principal copiado do modelo base.
    """
    from .converters.conversor_qwen4 import PREFIXO_MTP
    from .converters.escritor import Trecho
    trechos = []
    for nome in nomes:
        alvo = base.leiaute.alvos[nome]
        if base.mtp_novo is not None and nome.startswith(PREFIXO_MTP):
            trechos += base.mtp_novo()[nome]
        elif nome in base.a_converter:
            trechos += base.a_converter[nome]
        else:
            trechos += [Trecho(base.brutos[n], 0, base.brutos[n].linhas, n) for n in (nome, *_acompanhantes_alvo(alvo))]
    return trechos


def _arquivos_oficiais(origem: Origem, base: Base) -> set[str]:
    """Arquivos da origem com o mesmo SHA-256 dos oficiais, que o modelo base já tem convertidos, no disco ou no repositório dele.

    @param origem Origem lida. @param base Modelo base.
    @return set[str] Caminhos na origem; vazio sem SHA-256 publicado.
    """
    from .converters.fontes import FonteHuggingFace
    oficial = base.modelo.get("official")
    if not oficial or not any(a.sha256 for a in origem.fonte.arquivos.values()):
        return set()
    publicados = {a.sha256 for a in FonteHuggingFace(oficial["huggingface"], oficial["revision"]).arquivos.values() if a.sha256}
    return {n for n, a in origem.fonte.arquivos.items() if a.sha256 in publicados}


def _normas_somadas(trechos: list, base: Base, padrao=None) -> bool:
    """Diz se a origem guarda as normas somadas de 1, como o GGUF.

    @param trechos Plano. @param base Modelo base. @param padrao Regex opcional das normas centradas do modelo.
    @return bool Verdadeiro quando uma norma da origem fica mais perto da do modelo base depois de tirar 1.
    @llmdoc O `mlx-lm` soma, quantizando ou não, e o `mlx-vlm` não, sem nada no arquivo que diga qual foi usado. O treino de uma
            variante muda uma norma muito menos que 1.
    """
    import numpy as np

    from .converters.mapa_qwen import RE_NORMA_SOMADA
    from .converters.tensores import como_f32, decodificar
    re_norma = padrao if padrao is not None else RE_NORMA_SOMADA
    norma = next((t for t in trechos if re_norma.search(t.alvo) and t.alvo in base.brutos), None)
    if norma is None:
        return False
    da_origem, do_base = (como_f32(decodificar(b, b.fonte.ler(b.arquivo, b.inicio, b.linhas * b.bytes_linha), b.linhas))
                          for b in (norma.bruto, base.brutos[norma.alvo]))
    return bool(np.abs(da_origem - 1 - do_base).mean() < np.abs(da_origem - do_base).mean())


def _mtp_antigo(trechos: list, base: Base) -> bool:
    """Diz se o MTP da origem é o que a Qwen trocou depois, sem treino novo da variante.

    @param trechos Plano com o MTP da origem. @param base Modelo base.
    @return bool Verdadeiro quando o roteador do MTP é igual, bit a bit, ao do checkpoint anterior à troca.
    @llmdoc O roteador muda em qualquer treino do MTP e chega sem quantização também no GGUF. O MTP novo aceita mais
            rascunhos, e o texto não depende dele.
    """
    import numpy as np

    from .converters.escritor import Trecho
    from .converters.fontes import FonteHuggingFace
    from .converters.quantizacao_mx import f32_para_bf16_u16
    from .converters.tensores import decodificar, tensores_safetensors
    conversor, nome = base.modelo.get("converter") or {}, "mtp.layers.0.mlp.gate.weight"
    da_origem = [t for t in trechos if t.alvo == nome]
    if not conversor.get("mtp") or len(da_origem) != 1:
        return False
    antigo = FonteHuggingFace(base.modelo["huggingface"], conversor["revision"])
    arquivo = json.loads(antigo.ler_arquivo("model.safetensors.index.json"))["weight_map"][nome]
    bruto = tensores_safetensors(antigo, [arquivo])[nome]

    def bits(t: Trecho):
        b = t.bruto
        valores = decodificar(b, b.fonte.ler(b.arquivo, b.inicio, b.linhas * b.bytes_linha), b.linhas)
        return valores if valores.dtype == np.uint16 else f32_para_bf16_u16(valores)

    return np.array_equal(bits(da_origem[0]), bits(Trecho(bruto, 0, bruto.linhas, nome)))


def planejar(origem: Origem, base: Base) -> tuple[list, dict]:
    """Decide de onde vem cada tensor da saída.

    @param origem Origem lida. @param base Modelo base.
    @return tuple[list, dict] Trechos conferidos e o resumo: `mtp`, `visao`, `ngram` (`source`, `base` ou `none`) e `copiados`,
            bytes da saída que vêm do modelo base por serem idênticos ao oficial.
    @throws SystemExit Tensor que falta, que sobra ou de outro tamanho.
    @llmdoc Roteia `muse_glimmer`, `nemochonk` e os modelos Qwen para seus mapeadores dedicados e valida `conferir_cobertura`.
    """
    from .converters.escritor import conferir_cobertura
    from .converters.mapa_mistral import eh_mlx, mapear_gguf_mistral, mapear_mlx_mistral
    from .converters.mapa_qwen import RE_NGRAM, RE_NORMA_SOMADA, _menos_um, mapear_gguf, mapear_safetensors
    from .converters.tensores import FORMATOS_NGRAM
    alvos = base.leiaute.alvos
    try:
        if base.modelo["model_type"] == "muse_glimmer":
            from .converters.mapa_glimmer import (
                RE_NORMA_CENTRADA_GLIMMER,
                mapear_gguf_glimmer,
                mapear_safetensors_glimmer,
            )
            if origem.formato == "gguf":
                trechos, faltam, sobram = mapear_gguf_glimmer(origem.brutos, base.leiaute, base.texto)
            else:
                trechos, faltam, sobram = mapear_safetensors_glimmer(origem.brutos, base.leiaute)
                if _normas_somadas(trechos, base, RE_NORMA_CENTRADA_GLIMMER):
                    trechos = [
                        replace(t, ajuste=_menos_um) if RE_NORMA_CENTRADA_GLIMMER.search(t.alvo) else t for t in trechos
                    ]
        elif base.modelo["model_type"] == "nemochonk" and eh_mlx(origem.brutos):
            trechos, faltam, sobram = mapear_mlx_mistral(origem.brutos, base.leiaute)
        elif origem.formato != "gguf":
            trechos, faltam, sobram = mapear_safetensors(origem.brutos, base.leiaute)
            if _normas_somadas(trechos, base):
                trechos = [replace(t, ajuste=_menos_um) if RE_NORMA_SOMADA.search(t.alvo) else t for t in trechos]
        elif base.modelo["model_type"] == "nemochonk":
            trechos, faltam, sobram = mapear_gguf_mistral(origem.brutos, base.leiaute, base.texto)
        else:
            trechos, faltam, sobram = mapear_gguf(origem.brutos, base.leiaute, base.texto)
        # O escritor grava a escala da tabela n-gram no fim; a que já está pronta no modelo base serve à tabela copiada dele.
        calculados = {n for n in faltam if n.endswith("ngram_embedding.weight_scale") and n not in base.brutos}
        constantes = {n for n in faltam - calculados if alvos[n].dtype == "I64"
                      or n.endswith(("ngram_embedding.weight_scale", ".qscale_weight"))}
        trechos += _da_base(base, sorted(constantes))
        faltam -= constantes | calculados
        tem_mtp = any(n.startswith(("mtp.", "mtp_")) for n in alvos)
        resumo = {"mtp": "source" if tem_mtp else "none", "visao": "source", "ngram": "source", "copiados": 0}
        d = base.modelo["dimensions"]
        ngram = {n for n in alvos if ".ngram_embedding." in n}
        grupos = {"mtp": {n for n in alvos if n.startswith(("mtp.", "mtp_"))},
                  "visao": {n for n in alvos if n.startswith(PREFIXOS_VISAO)}, "ngram": ngram}
        na_origem = {"mtp": re.compile(rf"(language_model\.)?mtp[._]|blk\.{d.get('gguf_layers', d['layers'])}\."),
                     "visao": re.compile("|".join(map(re.escape, (*PREFIXOS_VISAO, "vision_tower.", "vision_adapter.",
                                                                  "vision_projection.", "multi_modal_projector.")))),
                     "ngram": re.compile(r".*\.ngram_embedding\.|per_layer_token_embd\.")}
        for chave, grupo in grupos.items():
            # A tabela n-gram só passa por treino em variantes raras: a original vale mais que uma cópia dela em 4 bits.
            baixa = chave == "ngram" and any((t.bruto.formato or t.bruto.tipo) not in FORMATOS_NGRAM for t in trechos
                                             if t.alvo in grupo)
            if grupo & faltam or baixa or (chave == "mtp" and _mtp_antigo(trechos, base)):
                resumo[chave] = "base"
                trechos = [t for t in trechos if t.alvo not in grupo]
                # Sem a tabela convertida no disco, a escala dela também sai do escritor.
                escala = {n for n in grupo if n.endswith("ngram_embedding.weight_scale") and n not in base.brutos}
                faltam, calculados = faltam - grupo, calculados - grupo | escala
                sobram = {n for n in sobram if not na_origem[chave].match(n)}
                trechos += _da_base(base, sorted(n for n in grupo - escala if not _escala_de_outro(n, alvos)))
        if faltam:
            raise ValueError(f"the source lacks {len(faltam)} tensors of {base.modelo['name']}, e.g. {sorted(faltam)[0]}")
        if sobram:
            raise ValueError(f"the source has {len(sobram)} tensors that {base.modelo['name']} does not have, e.g. "
                             f"{sorted(sobram)[0]}")
        iguais = _arquivos_oficiais(origem, base)
        por_alvo: dict[str, list] = {}
        for t in trechos:
            por_alvo.setdefault(t.alvo, []).append(t)
        copiar = {n for n, ts in por_alvo.items() if all(t.bruto.fonte is origem.fonte and t.bruto.arquivo in iguais
                                                         for t in ts)}
        copiar = {
            n for n in copiar
            if not _escala_de_outro(n, alvos)
            and all(aux not in por_alvo or aux in copiar for aux in _acompanhantes_alvo(alvos[n]))
        }
        shards = {n for n in alvos if RE_NGRAM.match(n)}
        if not shards <= copiar:
            copiar -= shards
        if copiar:
            prontos = copiar | {aux for n in copiar for aux in _acompanhantes_alvo(alvos[n])}
            trechos = [t for t in trechos if t.alvo not in prontos] + _da_base(base, sorted(copiar))
            resumo["copiados"] = sum(alvos[n].linhas * alvos[n].bytes_linha for n in prontos)
        conferir_cobertura(base.leiaute, trechos, calculados)
    except ValueError as erro:
        raise SystemExit(f"cannot import this model: {erro}") from None
    return trechos, resumo


def _escala_de_outro(nome: str, alvos: dict) -> bool:
    """Diz se `nome` é um tensor auxiliar (`_scale`, `_offset` ou `_min`) que anda junto de um peso quantizado.

    @param nome Nome do tensor no leiaute de saída.
    @param alvos Mapa `nome -> Alvo` da saída.
    @return bool Verdadeiro quando outro `Alvo` traz `nome` em `escala` ou `deslocamento`.
    @llmdoc Reconhece `MXFP4` (`<m>.weight`), `Int8SymG32` (`<m>.weight`) e `FractionalQ4G256`/`Int4AffineG32` (`<m>.weight_packed`).
    """
    if not nome.endswith(("_scale", "_offset", "_min")):
        return False
    base = re.sub(r"_(scale|offset|min)$", "", nome)
    return any(
        cand in alvos and nome in _acompanhantes_alvo(alvos[cand])
        for cand in (base, f"{base}_packed")
        if cand != nome
    )


def conferir_tokenizador(origem: Origem, base: Base) -> list[str]:
    """Confere que a origem usa o vocabulário do modelo base, cujo tokenizador a variante recebe.

    @param origem Origem lida. @param base Modelo base.
    @return list[str] Avisos.
    @throws SystemExit Vocabulário diferente.
    """
    sem_vocabulario = [f"the source has no vocabulary to compare: it is assumed to be the one of {base.modelo['name']}"]
    if base.modelo["model_type"] == "nemochonk":
        textos = origem.metadados.get("tokenizer.ggml.tokens")
        if not textos and "tekken.json" not in origem.fonte.arquivos:
            return sem_vocabulario
        proprio = json.loads(base.ler_pequeno("tekken.json"))
        especiais = [t["token_str"] for t in proprio["special_tokens"]]
        if textos:
            esperados = especiais + [base64.b64decode(t["token_bytes"]).decode("latin-1").translate(BYTES_NO_GGUF) for t in proprio["vocab"]]
            iguais = textos == esperados
        else:
            outro = json.loads(origem.fonte.ler_arquivo("tekken.json"))
            iguais = proprio["vocab"] == outro["vocab"] and especiais == [t["token_str"] for t in outro["special_tokens"]]
        if not iguais:
            raise SystemExit(f"cannot import this model: its vocabulary differs from {base.modelo['name']}")
        return []
    proprio = json.loads(base.ler_pequeno("tokenizer.json"))
    vocabulario = {**proprio["model"]["vocab"], **{t["content"]: t["id"] for t in proprio["added_tokens"]}}
    if origem.formato == "gguf":
        textos = origem.metadados.get("tokenizer.ggml.tokens") or []
        compara = bool(textos)
        diferentes = [t for t, i in vocabulario.items() if i >= len(textos) or textos[i] != t] if textos else []
        template = origem.metadados.get("tokenizer.chat_template")
    else:
        nomes = origem.fonte.arquivos
        arquivo = next((n for n in ("tokenizer-compat/tokenizer.json", "tokenizer.json") if n in nomes), None)
        diferentes, compara = [], arquivo is not None
        if compara:
            outro = json.loads(origem.fonte.ler_arquivo(arquivo))
            novo = {**outro["model"]["vocab"], **{t["content"]: t["id"] for t in outro["added_tokens"]}}
            diferentes = [t for t in vocabulario.keys() | novo.keys() if vocabulario.get(t) != novo.get(t)]
        modelo_chat = next((n for n in ("tokenizer-compat/chat_template.jinja", "chat_template.jinja") if n in nomes), None)
        template = origem.fonte.ler_arquivo(modelo_chat).decode("utf-8") if modelo_chat else None
    if diferentes:
        raise SystemExit(f"cannot import this model: its vocabulary differs from {base.modelo['name']} in {len(diferentes)} "
                         f"tokens, e.g. {sorted(diferentes)[0]!r}")
    avisos = [] if compara else sem_vocabulario
    atual = base.ler_pequeno("chat_template.jinja").decode("utf-8")
    if template is not None and template.strip().splitlines() != atual.strip().splitlines():
        avisos.append(f"the source has its own chat template; the one of {base.modelo['name']} is used, because the server "
                      "knows it")
    return avisos


def conferir_parametros(origem: Origem, base: Base) -> list[str]:
    """Compara os parâmetros que não mudam a forma de nenhum tensor, que o motor traz fixos do modelo base.

    @param origem Origem lida. @param base Modelo base.
    @return list[str] Um aviso com os diferentes, ou nada.
    @llmdoc Consulta `PARAMETROS_GGUF` pela arquitetura do GGUF (`muse-glimmer`, `nemochonk` ou `qwen`).
    """
    def achatar(valor, caminho: str = "") -> dict:
        if not isinstance(valor, dict):
            return {caminho: valor} if caminho.rsplit(".", 1)[-1] in PARAMETROS_DO_MOTOR else {}
        return {k: v for nome, x in valor.items() for k, v in achatar(x, f"{caminho}.{nome}" if caminho else nome).items()}

    def iguais(a, b) -> bool:
        # O GGUF guarda números com 32 bits: 1e-6 volta como 9.99999997e-07.
        numeros = all(isinstance(v, (int, float)) for v in (a, b))
        return math.isclose(a, b, rel_tol=1e-5) if numeros else a == b

    proprio = achatar(base.texto)
    mistral = base.modelo["model_type"] == "nemochonk"
    if origem.formato == "gguf":
        arquitetura = origem.metadados.get("general.architecture", "")
        tabela_gguf = PARAMETROS_GGUF.get(arquitetura) or PARAMETROS_GGUF["nemochonk" if mistral else "qwen"]
        outro = {nome: origem.metadados.get(f"{arquitetura}.{chave}") for chave, nome in tabela_gguf.items()}
    else:
        nome = "params.json" if mistral and "params.json" in origem.fonte.arquivos else "config.json"
        config = json.loads(origem.fonte.ler_arquivo(nome)) if nome in origem.fonte.arquivos else {}
        config = config.get("text_config", config)
        outro = {para: config.get(de) for de, para in PARAMETROS_CONFIG_MISTRAL.items()} if mistral and nome == "config.json" \
            else achatar(config)
    def escrito(v) -> str:
        return f"{v:g}" if isinstance(v, float) else str(v)

    diferentes = [f"{k} {escrito(outro[k])} instead of {escrito(proprio[k])}" for k in sorted(proprio.keys() & outro.keys())
                  if outro[k] is not None and not iguais(outro[k], proprio[k])]
    return [f"the source was made with other settings, which the engine does not follow, so expect worse answers: "
            f"{', '.join(diferentes)}"] if diferentes else []


def avisos_de_perda(trechos: list, alvos: dict, permitir: bool) -> tuple[list[str], dict[str, float]]:
    """Olha em que formato os pesos chegam.

    @param trechos Plano. @param alvos Tensores da saída. @param permitir `--allow-lossy`.
    @return tuple `(avisos, participação de cada formato nos pesos da origem)`.
    @throws SystemExit Pesos de 3 bits ou menos sem `--allow-lossy`.
    """
    from .converters.tensores import FORMATOS_COM_AVISO, FORMATOS_SEM_PERDA
    soma: dict[str, int] = {}
    for t in trechos:
        formato = t.bruto.formato or t.bruto.tipo
        soma[formato] = soma.get(formato, 0) + t.linhas * t.bruto.colunas
    total = sum(soma.values())
    partes = {k: v / total for k, v in sorted(soma.items(), key=lambda p: -p[1])}
    baixos = [k for k in partes if k not in FORMATOS_SEM_PERDA + FORMATOS_COM_AVISO]
    if baixos and not permitir:
        raise SystemExit(f"the source has weights in {', '.join(baixos)} (3 bits or less). The quality already lost does not "
                         "come back, and the imported model takes the same memory as one made from BF16. Prefer a BF16 or "
                         "Q8_0 source, or pass --allow-lossy to import it anyway")
    avisos = []
    if baixos:
        avisos.append(f"{', '.join(baixos)} weights: expect clearly worse answers than from a BF16 source")
    elif medios := [k for k in partes if k in FORMATOS_COM_AVISO]:
        avisos.append(f"{', '.join(medios)} weights: their loss adds to the one of the engine format; BF16 or Q8_0 is better")
    densos = sum(t.linhas * t.bruto.colunas for t in trechos if (t.bruto.formato or t.bruto.tipo) == "MXFP4"
                 and alvos[t.alvo].escala is None)
    if densos:
        avisos.append(f"{100 * densos / total:.0f}% of the weights come in MXFP4 (4 bits), while the engine keeps them in BF16")
    return avisos, partes


def escolher_nome(origem: Origem, pedido: str | None) -> str:
    """Nome da variante na API, que em minúsculas é o id e a pasta.

    @param origem Origem lida. @param pedido `--name`, ou None para tirar do nome da origem.
    @return str Nome.
    @throws SystemExit Nome inválido ou já usado.
    """
    nome = pedido or origem.nome
    while pedido is None and RE_SUFIXO_NOME.search(nome):
        nome = RE_SUFIXO_NOME.sub("", nome)
    if pedido is None:
        nome = re.sub(r"[^A-Za-z0-9._-]+", "-", nome).strip("-._")
    ident = nome.lower()
    if not variantes.RE_ID.fullmatch(ident) or ident.endswith(("-fast", variantes.SUFIXO_EM_ANDAMENTO)):
        raise SystemExit(f"{nome!r} cannot be the name of a model: use letters, digits, '.', '_' and '-', up to 80 characters, "
                         "do not end it with '.' or '-fast', and avoid names Windows reserves, like 'con'. Choose one with --name")
    from .server.catalogo_modelos import MODELO_LEGADO, MODELOS_CATALOGO
    usados = {MODELO_LEGADO, *(m["id"] for m in cli.carregar_catalogo())}
    usados.update(n.lower() for m in MODELOS_CATALOGO for n in (m["id"], *m["aliases"]))
    if ident in usados:
        raise SystemExit(f"{nome} is already a name of a model of the catalog: choose another one with --name")
    pasta = cli.pasta_pesos_raiz() / ident
    if pasta.exists():
        raise SystemExit(f"{pasta} already exists: delete the folder to import the model again, or choose another name with "
                         "--name")
    return nome


def importar(argumentos: argparse.Namespace) -> int:
    """Executa `napkin import`.

    @param argumentos `source`, `name`, `file`, `allow_lossy`, `dry_run` e `yes`.
    @return int 0 com a variante pronta, o plano mostrado (`--dry-run`) ou a pessoa desistindo.
    @throws SystemExit Qualquer recusa ou falha, com o motivo; a conversão interrompida continua na próxima vez.
    @llmdoc Inclui em `avisos_de_perda` tensores derivados da origem via `FonteCalculada`.
    """
    try:
        origem = ler_origem(argumentos.source, argumentos.file)
        modelo = reconhecer_modelo(origem)
        nome = escolher_nome(origem, argumentos.name)
        base = abrir_base(modelo)
        trechos, resumo = planejar(origem, base)
        avisos = origem.avisos + conferir_tokenizador(origem, base) + conferir_parametros(origem, base)
        proprias = {id(b.fonte) for b in origem.brutos.values()} | {
            id(getattr(b.fonte, "fonte", b.fonte)) for b in origem.brutos.values()
        }
        perda, partes = avisos_de_perda(
            [
                t for t in trechos
                if id(t.bruto.fonte) in proprias or id(getattr(t.bruto.fonte, "fonte", None)) in proprias
            ],
            base.leiaute.alvos,
            argumentos.allow_lossy,
        )
        return _converter(argumentos, origem, base, nome, trechos, resumo, avisos + perda, partes)
    except (RuntimeError, ValueError, OSError) as erro:
        raise SystemExit(f"import failed: {erro}") from None
    except ModuleNotFoundError as erro:
        raise SystemExit(f"missing dependency {erro.name!r}: run the installer of NAPKIN again") from None


def _converter(argumentos: argparse.Namespace, origem: Origem, base: Base, nome: str, trechos: list, resumo: dict,
               avisos: list[str], partes: dict[str, float]) -> int:
    """Mostra o plano, confirma, converte e publica.

    @param argumentos Opções do comando. @param origem Origem. @param base Modelo base. @param nome Nome na API.
    @param trechos Plano. @param resumo De `planejar`. @param avisos Avisos. @param partes Formatos da origem.
    @return int 0.
    @throws SystemExit Disco insuficiente ou outra importação da mesma variante em andamento.
    @llmdoc Omite a linha `MTP:` no resumo quando o modelo base não possui tensores MTP (`resumo['mtp'] == 'none'`).
    """
    from .converters.conversor_qwen4 import NOME_TRAVA, _trava_pasta
    from .converters.escritor import NOME_ESTADO, Escritor
    from .converters.mapa_mistral import conferir_escalas
    raiz = cli.pasta_pesos_raiz()
    destino, pasta = raiz / nome.lower(), raiz / (nome.lower() + variantes.SUFIXO_EM_ANDAMENTO)
    escala = base.modelo.get("ngram_scale")
    escritor = Escritor(base.leiaute, trechos, pasta, f"{origem.rotulo}|{origem.arquivo}",
                        int(escala, 16) if escala else 0x3C00)
    print(f"Source:   {origem.rotulo}" + (f" ({origem.arquivo})" if origem.arquivo else ""))
    formatos = ", ".join(f"{k} {100 * v:.0f}%" for k, v in partes.items() if v >= 0.005)
    print(f"Weights:  {formatos or 'all equal to the official ones'}")
    motor_id = base.modelo["id"]
    # A torre de visão do modelo oficial não conta: a variante leva a dela.
    falta_motor = bool(pacote.conferir_pacote({**pacote.carregar_molde(motor_id), "visao": None}, cli.PASTA_KERNELS_PADRAO / motor_id))
    print(f"Engine:   {motor_id}" + (f", {release.situacao_do_motor(motor_id)}" if falta_motor else ", installed"))
    print(f"Model id: {nome}\nFolder:   {destino}")
    if resumo["mtp"] != "none":
        print(f"MTP:      {'from the source' if resumo['mtp'] == 'source' else 'from ' + base.modelo['id']}")
    print(f"Vision:   {'from the source' if resumo['visao'] == 'source' else 'from ' + base.modelo['id']}")
    if resumo["ngram"] == "base":
        print(f"N-gram:   from {base.modelo['id']}, because the source has it with fewer bits or in another layout")
    if resumo["copiados"]:
        lugar = f"copied from {base.local}" if base.local else f"read already converted from {base.modelo['huggingface']}"
        print(f"Reused:   {resumo['copiados'] / GIB:.1f} GiB equal to the official weights, {lugar}")
    print(f"Work:     {escritor.resumo()}" + (" (resuming)" if escritor.estado["feitas"] else ""))
    for aviso in avisos:
        print(f"Warning:  {aviso}")
    raiz.mkdir(parents=True, exist_ok=True)
    livre = shutil.disk_usage(raiz).free
    if livre - escritor.falta_reservar < PISO_LIVRE:
        outra = f". {pasta} holds another import that did not finish: delete it if you do not need it" \
            if pasta.is_dir() and not escritor.estado["feitas"] else ""
        raise SystemExit(f"not enough disk space in {raiz}: {escritor.falta_reservar / GIB:.1f} GiB to write and "
                         f"{PISO_LIVRE // GIB} GiB must stay free, found {livre / GIB:.1f} GiB{outra}")
    if argumentos.dry_run:
        print("\nDry run: nothing was written.")
        return 0
    if not argumentos.yes:
        if not sys.stdin.isatty():
            raise SystemExit("pass --yes to import without a terminal")
        if "huggingface.co" in origem.rotulo:
            cli.avisar_hf_token()
        if input("\nImport this model? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Cancelled.")
            return 0
    if falta_motor:
        cli.instalar_motor(motor_id)
    pasta.mkdir(parents=True, exist_ok=True)
    with _trava_pasta(pasta):
        try:
            escritor.executar()
        except KeyboardInterrupt:
            raise SystemExit("\nimport stopped: run the same command to continue from here") from None
        if base.modelo["model_type"] == "nemochonk":
            conferir_escalas(base.leiaute, pasta)
        base.copiar_pequenos(pasta)
        manifesto = {"formato": variantes.FORMATO_MANIFESTO, "id": nome.lower(), "api_id": nome, "base": base.modelo["id"],
                     "origem": origem.rotulo, "arquivo": origem.arquivo, "pesos": partes, "mtp": resumo["mtp"],
                     "visao": resumo["visao"], "avisos": avisos,
                     "importado_em": datetime.datetime.now().isoformat(timespec="seconds")}
        pacote.gravar_json(pasta / variantes.NOME_MANIFESTO, manifesto)
        cli.conferir_pesos(pasta, "the conversion did not finish")
        ok, motivo = pacote.validar_shard_visao(pasta / pacote.SUBPASTA_VISAO_PESOS / pacote.NOME_SHARD_VISAO,
                                                formato=pacote.carregar_molde(base.modelo["id"]).get("formato_visao", "qwen"))
        if not ok:
            raise SystemExit(f"the converted vision tower is invalid: {motivo}")
    # O estado só sai depois do nome final: se o Windows recusar a troca de nome, rodar de novo não baixa nada outra vez.
    os.replace(pasta, destino)
    for resto in (NOME_ESTADO, NOME_TRAVA):
        (destino / resto).unlink(missing_ok=True)
    print(f"\n{nome} is ready in {destino}")
    try:
        variantes.escrever_variantes()
        print("If NAPKIN is serving, its model menu lists it now.")
    except (SystemExit, OSError, ValueError, KeyError, RuntimeError) as erro:
        print(f"If NAPKIN is serving, it will list the model after a restart ({erro}).")
    print(f"Load it with: napkin resident --fast --model {nome.lower()}")
    return 0
