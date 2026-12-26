"""Correspondência dos tensores dos modelos Qwen (Qwen4-35B-A3B e Qwen3.8-Flash-Next) entre a origem e o motor.

Responsabilidades:
- Ligar os nomes do safetensors, com os experts juntos ou separados, aos tensores da saída;
- Desfazer o que o conversor do llama.cpp muda no GGUF: tensores fundidos, normas somadas de 1, `A_log` em exponencial e a
  ordem das cabeças V da GDN.

@package napkin.converters.mapa_qwen
@llmdoc Conferido tensor a tensor contra os pesos oficiais: a volta é exata em todos os bits do BF16.
"""

from __future__ import annotations

import math
import re
from dataclasses import replace

import numpy as np

from .escritor import Leiaute, Trecho
from .tensores import Bruto

RE_EXPERT = re.compile(r"^(.*\.mlp\.experts\.)(\d+)\.(gate|up|down)_proj\.weight$")
RE_CAMADA = re.compile(r"^(?:model\.language_model\.layers\.(\d+)|mtp\.layers\.(\d+))\.(.+)$")
RE_NGRAM = re.compile(r"^(.*\.ngram_embedding\.)shard_(\d+)\.weight$")
VISAO = "vision:"
"""Prefixo, no plano, dos tensores do arquivo separado da torre de visão e, na origem, dos do GGUF da visão."""
PREFIXO_VISUAL = "model.visual."
VISAO_GGUF = {"pos_embed.weight": "v.position_embd.weight", "patch_embed.proj.bias": "v.patch_embd.bias",
              "merger.norm": "v.post_ln", "merger.linear_fc1": "mm.0", "merger.linear_fc2": "mm.2",
              "norm1": "ln1", "norm2": "ln2", "attn.qkv": "attn_qkv", "attn.proj": "attn_out",
              "mlp.linear_fc1": "ffn_up", "mlp.linear_fc2": "ffn_down"}
"""Nomes da torre de visão no GGUF."""
RE_BLOCO_VISAO = re.compile(r"^blocks\.(\d+)\.(.+)\.(weight|bias)$")
IGNORADOS = re.compile(r"(^|\.)(rotary_emb\.inv_freq|rope_freqs\.weight|token_embd\.img_break)$")
"""Tabelas que o motor calcula sozinho e linhas da tabela de tokens repetidas no GGUF da visão."""


RE_NORMA_SOMADA = re.compile(r"\.(hc_norm|indexer\.[qk]_layernorm|self_attn\.[qk]_norm|ple\.norm_(key|query|conv)|"
                             r"pre_fc_norm_(embedding|hidden))\.weight$")
"""Normas que alguns conversores guardam somadas de 1."""


def _menos_um(x: np.ndarray) -> np.ndarray:
    """Desfaz a soma de 1 das normas do GGUF. @param x Norma. @return np.ndarray `x - 1`."""
    return x - np.float32(1)


def _log_do_oposto(x: np.ndarray) -> np.ndarray:
    """Recupera `A_log` do `-exp(A_log)` do GGUF. @param x Valores negativos. @return np.ndarray `log(-x)`."""
    return np.log(-x.astype(np.float64)).astype(np.float32)


def _normalizar(nome: str) -> str:
    """Leva os prefixos usados em exportações diferentes aos do modelo original.

    @param nome Nome do tensor na origem.
    @return str Nome com `model.language_model.`, `model.visual.`, `mtp.` ou `lm_head.`.
    """
    nome = nome.replace(".mlp.switch_mlp.", ".mlp.experts.")
    for de, para in (("language_model.model.", "model.language_model."), ("language_model.lm_head.", "lm_head."),
                     ("model.language_model.lm_head.", "lm_head."), ("visual.", "model.visual."),
                     ("vision_tower.", "model.visual."), ("model.vision_tower.", "model.visual."), ("model.mtp.", "mtp."), ("language_model.mtp.", "mtp.")):
        if nome.startswith(de):
            return para + nome[len(de):]
    if nome.startswith("model.") and not nome.startswith(("model.language_model.", "model.visual.")):
        return "model.language_model." + nome[len("model."):]
    return nome


def _inteiro(bruto: Bruto, alvo: str, ajuste=None) -> Trecho:
    """Tensor inteiro num tensor inteiro. @param bruto Origem. @param alvo Saída. @param ajuste Conta. @return Trecho."""
    return Trecho(bruto, 0, bruto.linhas, alvo, ajuste=ajuste)


def _parte_de_um_junto(nome: str, alvo, origem: dict[str, Bruto], leiaute: Leiaute) -> tuple[str, int] | None:
    """Acha o tensor da origem que junta vários do motor: a tabela n-gram inteira, ou a conexão com a injeção no fim (MLX).

    @param nome Tensor do motor. @param alvo Saída dele. @param origem Tensores da origem. @param leiaute Saída.
    @return tuple[str, int] | None `(tensor da origem, primeira linha)`, ou None quando a origem o guarda sozinho.
    """
    ngram = RE_NGRAM.match(nome)
    if ngram and nome not in origem and f"{ngram.group(1)}weight" in origem:
        return f"{ngram.group(1)}weight", int(ngram.group(2)) * alvo.linhas
    conexao, _, peca = nome.rpartition("hyper_connection.")
    descida, injecao = (f"{conexao}hyper_connection.{p}.weight" for p in ("input_mix_weight_down", "block_inject_weight"))
    if peca not in ("input_mix_weight_down.weight", "block_inject_weight.weight") or injecao in origem or descida not in origem:
        return None
    linhas = leiaute.alvos[descida].linhas
    if origem[descida].linhas != linhas + leiaute.alvos[injecao].linhas:
        return None
    return descida, 0 if nome == descida else linhas


def mapear_safetensors(brutos: dict[str, Bruto], leiaute: Leiaute) -> tuple[list[Trecho], set[str], set[str]]:
    """Liga os tensores de um safetensors aos da saída.

    @param brutos Tensores da origem.
    @param leiaute Saída.
    @return tuple `(trechos, faltam, sobram)`: nomes da saída sem origem e nomes da origem sem uso.
    """
    origem = {_normalizar(n): b for n, b in brutos.items()}
    if len(origem) != len(brutos):
        raise ValueError("two tensors of the source have the same name")
    origem = {n: b for n, b in origem.items() if not IGNORADOS.search(n)}
    trechos: list[Trecho] = []
    faltam: set[str] = set()
    usados: set[str] = set()
    for nome, alvo in leiaute.alvos.items():
        chave = nome.removeprefix(VISAO)
        # O MLX guarda dimensões 1 noutra posição e achata a convolução dos patches, sem mudar a ordem dos valores.
        if chave in origem and origem[chave].forma != alvo.forma and (
                [d for d in origem[chave].forma if d != 1] == [d for d in alvo.forma if d != 1]
                or chave.endswith("patch_embed.proj.weight") and origem[chave].forma == (alvo.forma[0], math.prod(alvo.forma[1:]))):
            origem[chave] = replace(origem[chave], forma=alvo.forma)
        junto = _parte_de_um_junto(chave, alvo, origem, leiaute)
        if junto is not None:
            bruto, linha = junto
            trechos.append(Trecho(origem[bruto], linha, alvo.linhas, nome))
            usados.add(bruto)
            continue
        if chave in origem and (alvo.escala is None or origem[chave].tipo != "U8" or chave + "_scale" in origem):
            trechos.append(_inteiro(origem[chave], nome))
            usados.add(chave)
            continue
        if nome.endswith(".weight_scale") and nome.removesuffix("_scale") in leiaute.alvos \
                and leiaute.alvos[nome.removesuffix("_scale")].escala is not None:
            continue
        expert = RE_EXPERT.match(nome)
        if expert:
            prefixo, numero, parte = expert.group(1), int(expert.group(2)), expert.group(3)
            opcoes = [(f"{prefixo}{parte}_proj", 1, 0)]
            if parte != "down":
                opcoes.append((f"{prefixo}gate_up_proj", 2, int(parte == "up")))
            achado = next(((n + s, p, q) for n, p, q in opcoes for s in ("", ".weight") if n + s in origem), None)
            if achado is not None:
                bruto, linhas = origem[achado[0]], alvo.linhas
                if len(bruto.forma) == 3 and bruto.forma[1] == achado[1] * linhas and numero < bruto.forma[0]:
                    trechos.append(Trecho(bruto, (numero * achado[1] + achado[2]) * linhas, linhas, nome))
                    usados.add(achado[0])
                    continue
                raise ValueError(f"{bruto.nome} has shape {list(bruto.forma)}, which is not the size of this model")
        faltam.add(nome)
    return trechos, faltam, set(origem) - usados


def _tabela_gguf(texto: dict, brutos: dict[str, Bruto], bloco: str) -> dict[str, tuple[list[str], str | None, int]]:
    """Nomes do GGUF de cada tensor de uma camada, fora os da GDN.

    @param texto `text_config` do modelo.
    @param brutos Tensores do GGUF.
    @param bloco Prefixo `blk.<n>.` da camada.
    @return dict Sufixo no motor -> `(tensores do GGUF em ordem, conta, primeira linha no primeiro deles)`.
    @llmdoc Versões diferentes do conversor do llama.cpp guardam as conexões e a entrada da GDN em tensores separados ou
            fundidos; as duas formas aparecem publicadas.
    """
    posto = texto["hc_lowrank"]
    tabela: dict[str, tuple[list[str], str | None, int]] = {
        "mlp.gate.weight": (["ffn_gate_inp.weight"], None, 0),
        "mlp.shared_expert_gate.weight": (["ffn_gate_inp_shexp.weight"], None, 0),
        "self_attn.indexer.index_qk_proj.weight": (["indexer.q_proj.weight", "indexer.k_proj.weight"], None, 0),
        "self_attn.indexer.q_layernorm.weight": (["indexer.q_norm.weight"], "norma", 0),
        "self_attn.indexer.k_layernorm.weight": (["indexer.k_norm.weight"], "norma", 0),
        "self_attn.q_norm.weight": (["attn_q_norm.weight"], "norma", 0),
        "self_attn.k_norm.weight": (["attn_k_norm.weight"], "norma", 0),
        "ple.key_proj.weight": (["ple_key.weight"], None, 0),
        "ple.value_proj.weight": (["ple_value.weight"], None, 0),
        "ple.conv1d.weight": (["ple_conv1d.weight"], None, 0),
    }
    for motor, gguf in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output")):
        tabela[f"self_attn.{motor}.weight"] = ([f"{gguf}.weight"], None, 0)
    for nome in ("norm_key", "norm_query", "norm_conv"):
        tabela[f"ple.{nome}.weight"] = ([f"ple_{nome}.weight"], "norma", 0)
    for parte in ("gate", "up", "down"):
        tabela[f"mlp.shared_expert.{parte}_proj.weight"] = ([f"ffn_{parte}_shexp.weight"], None, 0)
    for motor, gguf in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
        tabela[f"{motor}.hc_norm.weight"] = ([f"{gguf}_norm.weight"], "norma", 0)
        tabela[f"{motor}.input_mix_weight_up.weight"] = ([f"{gguf}_up.weight"], None, 0)
        separados = f"{bloco}{gguf}_inject.weight" in brutos
        junto = f"{gguf}_down_inject.weight"
        tabela[f"{motor}.input_mix_weight_down.weight"] = ([f"{gguf}_down.weight" if separados else junto], None, 0)
        tabela[f"{motor}.block_inject_weight.weight"] = (([f"{gguf}_inject.weight"], None, 0) if separados
                                                         else ([junto], None, posto))
    return tabela


def _trechos_gdn(sufixo: str, nome: str, bloco: str, brutos: dict[str, Bruto], texto: dict) -> list[Trecho] | None:
    """Trechos de um tensor da GDN, com as cabeças V de volta à ordem do motor.

    @param sufixo Nome do tensor dentro de `linear_attn.`.
    @param nome Nome na saída.
    @param bloco Prefixo `blk.<n>.`.
    @param brutos Tensores do GGUF.
    @param texto `text_config` do modelo.
    @return list[Trecho] | None Trechos, ou None quando a origem não tem o tensor.
    @llmdoc O motor agrupa as cabeças V por cabeça K; o GGUF as intercala. A cabeça `h` do motor está na posição
            `ordem[h]` do GGUF.
    """
    cabecas_k, cabecas_v = texto["linear_num_key_heads"], texto["linear_num_value_heads"]
    dim_k, dim_v = texto["linear_key_head_dim"], texto["linear_value_head_dim"]
    ordem = np.argsort(np.arange(cabecas_v).reshape(cabecas_k, -1).T.ravel())
    qk, v = 2 * cabecas_k * dim_k, cabecas_v * dim_v
    entrada_junta, ba_juntos = f"{bloco}attn_qkv_gate.weight" in brutos, f"{bloco}ssm_beta_alpha.weight" in brutos
    fonte = {"in_proj_qkv.weight": "attn_qkv_gate.weight" if entrada_junta else "attn_qkv.weight",
             "in_proj_z.weight": "attn_qkv_gate.weight" if entrada_junta else "attn_gate.weight",
             "in_proj_b.weight": "ssm_beta_alpha.weight" if ba_juntos else "ssm_beta.weight",
             "in_proj_a.weight": "ssm_beta_alpha.weight" if ba_juntos else "ssm_alpha.weight",
             "conv1d.weight": "ssm_conv1d.weight", "out_proj.weight": "ssm_out.weight", "norm.weight": "ssm_norm.weight",
             "dt_bias": "ssm_dt.bias", "A_log": "ssm_a"}.get(sufixo)
    bruto = brutos.get(f"{bloco}{fonte}") or (brutos.get(f"{bloco}{fonte}.weight") if fonte == "ssm_a" else None)
    if bruto is None:
        return None
    if sufixo == "norm.weight":
        return [_inteiro(bruto, nome)]
    if sufixo in ("dt_bias", "A_log"):
        return [Trecho(bruto, 0, 1, nome, colunas=ordem, ajuste=_log_do_oposto if sufixo == "A_log" else None)]
    if sufixo == "out_proj.weight":
        colunas = (ordem[:, None] * dim_v + np.arange(dim_v)).ravel()
        return [Trecho(bruto, 0, bruto.linhas, nome, colunas=colunas)]
    if sufixo in ("in_proj_b.weight", "in_proj_a.weight"):
        base = cabecas_v if sufixo == "in_proj_a.weight" and ba_juntos else 0
        return [Trecho(bruto, base + int(o), 1, nome, h) for h, o in enumerate(ordem)]
    base_origem, base_alvo = (qk + v if entrada_junta else 0, 0) if sufixo == "in_proj_z.weight" else (qk, qk)
    cabecas = [Trecho(bruto, base_origem + int(o) * dim_v, dim_v, nome, base_alvo + h * dim_v) for h, o in enumerate(ordem)]
    return cabecas if sufixo == "in_proj_z.weight" else [Trecho(bruto, 0, qk, nome), *cabecas]


def _trechos_visao(nome: str, forma: tuple[int, ...], brutos: dict[str, Bruto]) -> list[Trecho] | None:
    """Trechos de um tensor da torre de visão a partir do GGUF da visão.

    @param nome Nome na saída, com ou sem `VISAO`. @param forma Forma na saída. @param brutos Tensores da origem.
    @return list[Trecho] | None Trechos, ou None quando a origem não tem o tensor.
    @llmdoc O GGUF guarda a convolução dos patches em dois tensores, um por quadro; no motor o quadro é a terceira dimensão.
    """
    curto = nome.removeprefix(VISAO).removeprefix(PREFIXO_VISUAL)
    if curto == "patch_embed.proj.weight":
        quadros = [brutos.get(f"{VISAO}v.patch_embd.weight{s}") for s in ("", ".1")]
        if None in quadros:
            return None
        saidas, canais, _, altura, _ = forma
        return [Trecho(quadro, i * altura, altura, nome, (2 * i + q) * altura)
                for q, quadro in enumerate(quadros) for i in range(saidas * canais)]
    bloco = RE_BLOCO_VISAO.match(curto)
    if bloco:
        gguf = f"v.blk.{bloco.group(1)}.{VISAO_GGUF.get(bloco.group(2))}.{bloco.group(3)}"
    else:
        parte, _, tipo = curto.rpartition(".")
        gguf = VISAO_GGUF.get(curto) or f"{VISAO_GGUF.get(parte)}.{tipo}"
    bruto = brutos.get(VISAO + gguf)
    return None if bruto is None else [_inteiro(bruto, nome)]


def mapear_gguf(brutos: dict[str, Bruto], leiaute: Leiaute, texto: dict) -> tuple[list[Trecho], set[str], set[str]]:
    """Liga os tensores de um GGUF aos da saída.

    @param brutos Tensores do GGUF, com os do arquivo do MTP, se houver.
    @param leiaute Saída.
    @param texto `text_config` do modelo base.
    @return tuple `(trechos, faltam, sobram)`, como `mapear_safetensors`.
    @throws ValueError Tensor de tamanho diferente do deste modelo.
    """
    tabelas: dict[str, dict] = {}
    camadas = texto["num_hidden_layers"]
    globais = {"lm_head.weight": ("output.weight", None),
               "model.language_model.embed_tokens.weight": ("token_embd.weight", None)}
    mtp = f"blk.{camadas}.nextn."
    for prefixo, gguf in (("model.language_model.hyper_connection_mixer.", "output_hc_"),
                          ("mtp.hyper_connection_mixer.", f"{mtp}hc_head_")):
        globais[f"{prefixo}hc_norm.weight"] = (f"{gguf}norm.weight", _menos_um)
        globais[f"{prefixo}input_mix_weight_up.weight"] = (f"{gguf}up.weight", None)
        globais[f"{prefixo}input_mix_weight_down.weight"] = (f"{gguf}down.weight", None)
    globais["mtp.pre_fc_norm_embedding.weight"] = (f"{mtp}enorm.weight", _menos_um)
    globais["mtp.pre_fc_norm_hidden.weight"] = (f"{mtp}hnorm.weight", _menos_um)
    trechos: list[Trecho] = []
    faltam: set[str] = set()
    linha_ngram = 0

    def juntar(nome: str, nomes_gguf: list[str], ajuste, linha: int) -> bool:
        """Liga a saída à concatenação de tensores do GGUF, a partir de uma linha do primeiro."""
        if any(n not in brutos for n in nomes_gguf):
            return False
        falta, posicao = leiaute.alvos[nome].linhas, 0
        for n in nomes_gguf:
            linhas = min(falta - posicao, brutos[n].linhas - linha)
            if linhas <= 0:
                raise ValueError(f"{n} has shape {list(brutos[n].forma)}, which is not the size of this model")
            trechos.append(Trecho(brutos[n], linha, linhas, nome, posicao, ajuste=ajuste))
            posicao, linha = posicao + linhas, 0
        return True

    ngram = sorted((n for n in leiaute.alvos if RE_NGRAM.match(n)), key=lambda n: int(RE_NGRAM.match(n).group(2)))
    for nome in ngram:
        if juntar(nome, ["per_layer_token_embd.weight"], None, linha_ngram):
            linha_ngram += leiaute.alvos[nome].linhas
        else:
            faltam.add(nome)
    if linha_ngram and linha_ngram != brutos["per_layer_token_embd.weight"].linhas:
        raise ValueError("the n-gram table of the source is not the size of this model")
    for nome, alvo in leiaute.alvos.items():
        if nome in faltam or RE_NGRAM.match(nome):
            continue
        if nome.endswith(".weight_scale") and nome.removesuffix("_scale") in leiaute.alvos:
            continue
        achou = False
        camada = RE_CAMADA.match(nome)
        expert = RE_EXPERT.match(nome)
        bloco = f"blk.{camada.group(1) or camadas + int(camada.group(2))}." if camada else ""
        if bloco not in tabelas:
            tabelas[bloco] = _tabela_gguf(texto, brutos, bloco)
        tabela = tabelas[bloco]
        if nome.startswith((VISAO, PREFIXO_VISUAL)):
            novos = _trechos_visao(nome, alvo.forma, brutos)
            trechos += novos or []
            achou = novos is not None
        elif nome in globais:
            achou = juntar(nome, [globais[nome][0]], globais[nome][1], 0)
        elif nome in ("mtp.fc_embedding.weight", "mtp.fc_hidden.weight") and f"{mtp}eh_proj.weight" in brutos:
            bruto, largura = brutos[f"{mtp}eh_proj.weight"], texto["hidden_size"]
            colunas = slice(0, largura) if nome == "mtp.fc_embedding.weight" else slice(largura, None)
            trechos.append(Trecho(bruto, 0, bruto.linhas, nome, colunas=colunas))
            achou = True
        elif expert:
            bruto = brutos.get(f"{bloco}ffn_{expert.group(3)}_exps.weight")
            if bruto is not None:
                numero = int(expert.group(2))
                if len(bruto.forma) != 3 or bruto.forma[1] != alvo.linhas or bruto.forma[0] != texto["num_experts"]:
                    raise ValueError(f"{bruto.nome} has shape {list(bruto.forma)}, which is not the size of this model")
                trechos.append(Trecho(bruto, numero * alvo.linhas, alvo.linhas, nome))
                achou = True
        elif camada and camada.group(3).startswith("linear_attn."):
            novos = _trechos_gdn(camada.group(3).removeprefix("linear_attn."), nome, bloco, brutos, texto)
            trechos += novos or []
            achou = novos is not None
        elif camada and camada.group(3) in tabela:
            nomes_gguf, conta, linha = tabela[camada.group(3)]
            achou = juntar(nome, [bloco + n for n in nomes_gguf], _menos_um if conta == "norma" else None, linha)
        if not achou:
            faltam.add(nome)
    usados = {id(t.bruto) for t in trechos}
    return trechos, faltam, {n for n, b in brutos.items() if id(b) not in usados and not IGNORADOS.search(n)}
