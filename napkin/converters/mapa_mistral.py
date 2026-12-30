"""Correspondência dos tensores do Mistral 5 Nano entre o GGUF e o motor, e a conferência das escalas dele.

Responsabilidades:
- Ligar cada bloco do GGUF à camada de atenção e à densa do formato original;
- Desfazer as contas do conversor do llama.cpp: conexões já passadas pela sigmoide, `A_log` em exponencial e a ordem das
  cabeças K, V e beta da GDP;
- Conferir a faixa das escalas que o carregador do motor exige.

@package napkin.converters.mapa_mistral
@llmdoc O formato original em safetensors já é o do motor e passa por `mapa_qwen.mapear_safetensors`, que liga por nome.
"""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import numpy as np

from .escritor import Leiaute, Trecho
from .mapa_qwen import IGNORADOS, VISAO, _inteiro, _log_do_oposto
from .quantizacao_mx import _quantizar_grupos_com_escala, bf16_para_f32, desquantizar_e8m0, expoente_e8m0_teto
from .tensores import Bruto

RE_CAMADA = re.compile(r"^(mtp_layers|layers)\.(\d+)\.(.+)$")
RE_EXPERT = re.compile(r"^experts\.(\d+)\.(w1|w2)\.weight$")
RE_BLOCO_VISAO = re.compile(r"^vision_encoder\.transformer\.layers\.(\d+)\.(.+)\.weight$")
FAIXA_ESCALAS = 15
"""Maior diferença entre os expoentes de um grupo de 32 colunas que o motor aceita nas matrizes `w2`."""
CAMADA = {
    "attention_norm.weight": "attn_norm.weight", "attention.o_norm.weight": "ssm_norm.weight",
    "attention.w_decay.weight": "ssm_alpha.weight", "attention.wq.weight": "attn_q.weight",
    "attention.wo_gate.weight": "attn_gate.weight", "attention.wo.weight": "attn_output.weight",
    "attention.decay.dt_bias": "ssm_dt.bias", "attention.indexer.k_norm.bias": "indexer.k_norm.bias",
    "attention.indexer.k_norm.weight": "indexer.k_norm.weight", "attention.indexer.q_input_norm.weight": "indexer.q_norm.weight",
    "attention.indexer.q_input_norm.bias": "indexer.q_norm.bias", "attention.indexer.weights_proj.weight": "indexer.proj.weight",
    "attention.indexer.wk.weight": "indexer.attn_k.weight", "attention.indexer.wq_b.weight": "indexer.attn_q_b.weight",
    "ffn_norm.weight": "ffn_norm.weight", "ffn.ffn.w1.weight": "ffn_up.weight", "ffn.ffn.w2.weight": "ffn_down.weight",
    "gate.weight": "ffn_gate_inp.weight", "routed_expert_down_proj.weight": "ffn_latent_down.weight",
    "routed_expert_up_proj.weight": "ffn_latent_up.weight", "routed_expert_norm.weight": "ffn_routed_norm.weight",
    "router_biases": "exp_probs_b.bias", "shared_experts.w1.weight": "ffn_up_shexp.weight",
    "shared_experts.w2.weight": "ffn_down_shexp.weight", "shortcut_moe_pre_norm.weight": "ffn_pre_exp_norm.weight",
}
"""Tensores de uma camada que o GGUF só renomeia."""
GLOBAIS = {"tok_embeddings.weight": "token_embd.weight", "output.weight": "output.weight", "norm.weight": "output_norm.weight",
           "mtp_linear.weight": "nextn.eh_proj.weight", "mtp_norm_e.weight": "nextn.enorm.weight",
           "mtp_norm_h.weight": "nextn.hnorm.weight", "mtp_norm.weight": "nextn.shared_head_norm.weight"}
VISAO_GLOBAIS = {"vision_encoder.ln_pre.weight": "v.pre_ln.weight", "vision_encoder.patch_conv.weight": "v.patch_embd.weight",
                 "pre_mm_projector_norm.weight": "mm.input_norm.weight", "patch_merger.merging_layer.weight": "mm.patch_merger.weight",
                 "vision_language_adapter.w_in.weight": "mm.1.weight", "vision_language_adapter.w_out.weight": "mm.2.weight"}
VISAO_BLOCO = {"attention.wq": "attn_q", "attention.wk": "attn_k", "attention.wv": "attn_v", "attention.wo": "attn_out",
               "attention_norm": "ln1", "ffn_norm": "ln2", "feed_forward.w1": "ffn_gate", "feed_forward.w2": "ffn_down",
               "feed_forward.w3": "ffn_up"}


def _logit(p: np.ndarray) -> np.ndarray:
    """Inverso da sigmoide. @param p Valores em (0, 1). @return np.ndarray `float32`, preso a ±100 nas pontas."""
    p = np.asarray(p, np.float64)
    with np.errstate(divide="ignore"):
        return np.clip(np.log(p) - np.log1p(-np.minimum(p, 1 - 1e-16)), -100, 100).astype(np.float32)


def _logit_escrita(x: np.ndarray) -> np.ndarray:
    """Desfaz `2 · sigmoide(logit)` da escrita. @param x Valores do GGUF. @return np.ndarray Logits."""
    return _logit(np.asarray(x, np.float64) / 2)


def _logit_retencao(x: np.ndarray) -> np.ndarray:
    """Desfaz `0,9 + 0,1 · sigmoide(logit)` da retenção. @param x Diagonal da mistura. @return np.ndarray Logits."""
    return _logit(np.clip((np.asarray(x, np.float64) - 0.9) * 10, 1e-9, 1 - 1e-9))


def _trechos_conexao(nome: str, resto: str, bloco: str, brutos: dict[str, Bruto]) -> list[Trecho] | None:
    """Trechos das conexões residuais.

    @param nome Nome na saída. @param resto Nome dentro da camada. @param bloco Prefixo `blk.<n>.`.
    @param brutos Tensores do GGUF.
    @return list[Trecho] | None Trechos, ou None quando a origem não tem o tensor.
    """
    ramo, _, peca = resto.partition("_connection.")
    gguf = f"{bloco}hc_{'attn' if ramo == 'attention' else 'ffn'}"
    if resto == "shortcut_moe_reader.read_logit":
        bruto, ajuste = brutos.get(f"{bloco}hc_moe_read.weight"), _logit
    elif peca == "reader.read_logit":
        bruto, ajuste = brutos.get(f"{gguf}_read.weight"), _logit
    elif peca == "writer.write_logit":
        bruto, ajuste = brutos.get(f"{gguf}_write.weight"), _logit_escrita
    else:
        bruto = brutos.get(f"{gguf}_mix.weight")
        return None if bruto is None else [_diagonal(bruto, nome)]
    return None if bruto is None else [_inteiro(bruto, nome, ajuste)]


def _diagonal(bruto: Bruto, nome: str) -> Trecho:
    """Diagonal de uma mistura 3 × 3, lida como uma linha de 9 valores. @param bruto Mistura. @param nome Saída. @return Trecho"""
    plano = Bruto(bruto.fonte, bruto.arquivo, bruto.inicio, bruto.nome, bruto.tipo, (bruto.forma[0] * bruto.forma[1],))
    return Trecho(plano, 0, 1, nome, colunas=np.arange(bruto.forma[0]) * (bruto.forma[1] + 1), ajuste=_logit_retencao)


def _trechos_gdp(nome: str, resto: str, bloco: str, linhas: int, brutos: dict[str, Bruto], gdp: dict) -> list[Trecho] | None:
    """Trechos de K, V, beta e das convoluções da GDP, com as cabeças de volta à ordem do motor.

    @param nome Nome na saída. @param resto Nome dentro da camada. @param bloco Prefixo `blk.<n>.`.
    @param linhas Linhas do tensor na saída. @param brutos Tensores do GGUF. @param gdp Bloco `gdp` do `params.json`.
    @return list[Trecho] | None Trechos, ou None quando a origem não tem o tensor.
    @llmdoc São `num_householder` reflexões por cabeça: o motor junta as reflexões de cada cabeça, e o GGUF junta as cabeças de
            cada reflexão.
    """
    cabecas, reflexoes = gdp["n_qk_heads"], gdp["num_householder"]
    conv = resto.endswith("_conv1d.weight")
    if resto == "attention.w_beta.weight":
        gguf, base = "ssm_beta.weight", 0
    elif conv:
        gguf = "ssm_conv1d.weight"
        q, k = cabecas * gdp["qk_head_dim"], cabecas * gdp["qk_head_dim"] * reflexoes
        base = {"q": 0, "k": q, "v": q + k}[resto.split(".")[1][0]]
    else:
        gguf, base = {"attention.wk.weight": "attn_k.weight", "attention.wv.weight": "attn_v.weight"}[resto], 0
    bruto = brutos.get(bloco + gguf)
    if bruto is None:
        return None
    if resto == "attention.q_conv1d.weight":
        return [Trecho(bruto, base, linhas, nome)]
    grupo = linhas // (cabecas * reflexoes)
    return [Trecho(bruto, base + (r * cabecas + c) * grupo, grupo, nome, (c * reflexoes + r) * grupo)
            for c in range(cabecas) for r in range(reflexoes)]


def mapear_gguf_mistral(brutos: dict[str, Bruto], leiaute: Leiaute, params: dict) -> tuple[list[Trecho], set[str], set[str]]:
    """Liga os tensores do GGUF aos da saída.

    @param brutos Tensores do GGUF, com os do MTP e da visão, se houver.
    @param leiaute Saída.
    @param params `params.json` do modelo base.
    @return tuple `(trechos, faltam, sobram)`, como `mapa_qwen.mapear_gguf`.
    @throws ValueError Tensor de tamanho diferente do deste modelo.
    """
    com_atencao = _camadas_de_atencao(leiaute)
    bloco_da_camada = {c: i for i, c in enumerate(com_atencao)}
    trechos: list[Trecho] = []
    faltam: set[str] = set()
    for nome, alvo in leiaute.alvos.items():
        if nome.endswith(".weight_scale") and nome.removesuffix("_scale") in leiaute.alvos:
            continue
        novos: list[Trecho] | None = None
        camada, simples = RE_CAMADA.match(nome), nome.removeprefix(VISAO)
        visao = RE_BLOCO_VISAO.match(simples)
        gguf = None
        if visao:
            gguf = f"{VISAO}v.blk.{visao.group(1)}.{VISAO_BLOCO[visao.group(2)]}.weight"
        elif simples in VISAO_GLOBAIS:
            gguf = VISAO + VISAO_GLOBAIS[simples]
        elif nome in GLOBAIS:
            gguf = GLOBAIS[nome] if not nome.startswith("mtp_") else f"blk.{len(com_atencao)}.{GLOBAIS[nome]}"
        elif nome == "wide_residual_readout.read_logit" and "hc_head_read.weight" in brutos:
            novos = [_inteiro(brutos["hc_head_read.weight"], nome, _logit)]
        elif camada:
            numero, resto = int(camada.group(2)), camada.group(3)
            bloco = len(com_atencao) if camada.group(1) == "mtp_layers" else bloco_da_camada.get(
                numero, bloco_da_camada.get(numero - 1))
            prefixo, expert = f"blk.{bloco}.", RE_EXPERT.match(resto)
            gdp = f"{prefixo}ssm_a.weight" in brutos or f"{prefixo}ssm_a" in brutos
            if expert:
                bruto = brutos.get(f"{prefixo}ffn_{'up' if expert.group(2) == 'w1' else 'down'}_exps.weight")
                if bruto is not None:
                    if len(bruto.forma) != 3 or bruto.forma[1] != alvo.linhas:
                        raise ValueError(f"{bruto.nome} has shape {list(bruto.forma)}, which is not the size of this model")
                    novos = [Trecho(bruto, int(expert.group(1)) * alvo.linhas, alvo.linhas, nome)]
            elif "_connection." in resto or resto == "shortcut_moe_reader.read_logit":
                novos = _trechos_conexao(nome, resto, prefixo, brutos)
            elif resto == "attention.decay.A_log":
                bruto = brutos.get(f"{prefixo}ssm_a.weight") or brutos.get(f"{prefixo}ssm_a")
                novos = [_inteiro(bruto, nome, _log_do_oposto)] if bruto is not None else None
            elif resto.endswith("_conv1d.weight") or resto == "attention.w_beta.weight" or (
                    gdp and resto in ("attention.wk.weight", "attention.wv.weight")):
                novos = _trechos_gdp(nome, resto, prefixo, alvo.linhas, brutos, params["gdp"])
            elif resto in ("attention.wk.weight", "attention.wv.weight"):
                gguf = prefixo + {"k": "attn_k.weight", "v": "attn_v.weight"}[resto.split(".")[1][1]]
            elif resto in CAMADA:
                gguf = prefixo + CAMADA[resto]
        if gguf is not None and gguf in brutos:
            novos = [_inteiro(brutos[gguf], nome)]
        if novos is None:
            faltam.add(nome)
        else:
            trechos += novos
    usados = {(id(t.bruto.fonte), t.bruto.arquivo, t.bruto.inicio) for t in trechos}
    sobram = {n for n, b in brutos.items() if (id(b.fonte), b.arquivo, b.inicio) not in usados and not IGNORADOS.search(n)}
    return trechos, faltam, sobram


MLX_GLOBAIS = {
    "tok_embeddings.weight": "language_model.model.embed_tokens.weight", "output.weight": "language_model.lm_head.weight",
    "norm.weight": "language_model.model.norm.weight", "mtp_linear.weight": "language_model.mtp.eagle_linear.weight",
    "wide_residual_readout.read_logit": "language_model.model.wide_residual_readout.read_logit",
    "mtp_norm.weight": "language_model.mtp.norm.weight", "mtp_norm_e.weight": "language_model.mtp.norm_e.weight",
    "mtp_norm_h.weight": "language_model.mtp.norm_h.weight", "pre_mm_projector_norm.weight": "multi_modal_projector.norm.weight",
    "patch_merger.merging_layer.weight": "multi_modal_projector.patch_merger.merging_layer.weight",
    "vision_language_adapter.w_in.weight": "multi_modal_projector.linear_1.weight",
    "vision_language_adapter.w_out.weight": "multi_modal_projector.linear_2.weight",
}
MLX_CAMADA = (("attention_norm.", "input_layernorm."), ("ffn_norm.", "post_attention_layernorm."), ("ffn.ffn.", "mlp."),
              ("shortcut_moe_pre_norm.", "mlp.shortcut_norm."), ("shortcut_moe_reader.", "mlp.shortcut_wide_residual."),
              ("attention_connection.", "attention_wide_residual."), ("ffn_connection.", "ffn_wide_residual."),
              ("attention.wo.", "self_attn.o_proj."), ("attention.decay.", "self_attn."), ("attention.", "self_attn."),
              ("", "mlp."))
"""Começo do nome dentro de uma camada, no motor e no MLX; vale o primeiro que casa."""
MLX_JUNTOS = (("wqkv_gate.weight", ("wq", "wk", "wv", "wo_gate")), ("qkv_proj.weight", ("wq", "wk", "wv")),
              ("conv1d.weight", ("q_conv1d", "k_conv1d", "v_conv1d")), ("w_decay_beta.weight", ("w_decay", "w_beta")))
"""Tensores da atenção que o MLX junta num só, em ordem."""
MLX_VISAO = {"attention.wq": "attention.q_proj", "attention.wk": "attention.k_proj", "attention.wv": "attention.v_proj",
             "attention.wo": "attention.o_proj", "feed_forward.w1": "feed_forward.gate_proj",
             "feed_forward.w2": "feed_forward.down_proj", "feed_forward.w3": "feed_forward.up_proj"}


def eh_mlx(brutos: dict[str, Bruto]) -> bool:
    """Diz se a origem é um Mistral nos nomes do `mlx-vlm`. @param brutos Tensores. @return bool"""
    return any(".mlp.switch_mlp.w1.weight" in n for n in brutos)


def mapear_mlx_mistral(brutos: dict[str, Bruto], leiaute: Leiaute) -> tuple[list[Trecho], set[str], set[str]]:
    """Liga os tensores de um MLX nos nomes do `mlx-vlm` aos da saída.

    @param brutos Tensores da origem, já desquantizados. @param leiaute Saída.
    @return tuple `(trechos, faltam, sobram)`, como `mapa_qwen.mapear_gguf`.
    @llmdoc Como no GGUF, cada camada do MLX junta uma de atenção e a densa seguinte.
    """
    bloco_da_camada = {c: i for i, c in enumerate(_camadas_de_atencao(leiaute))}
    trechos: list[Trecho] = []
    faltam: set[str] = set()
    usados: set[str] = set()
    for nome, alvo in leiaute.alvos.items():
        if nome.endswith(".weight_scale") and nome.removesuffix("_scale") in leiaute.alvos:
            continue
        simples, linha = nome.removeprefix(VISAO), 0
        camada, visao = RE_CAMADA.match(nome), RE_BLOCO_VISAO.match(simples)
        if visao:
            peca = MLX_VISAO.get(visao.group(2), visao.group(2))
            origem = f"vision_tower.transformer.layers.{visao.group(1)}.{peca}.weight"
        elif camada:
            numero, resto = int(camada.group(2)), camada.group(3)
            prefixo = f"language_model.mtp.layers.{numero}." if camada.group(1) == "mtp_layers" else \
                f"language_model.model.layers.{bloco_da_camada.get(numero, bloco_da_camada.get(numero - 1))}."
            expert = RE_EXPERT.match(resto)
            if expert:
                origem, linha = f"{prefixo}mlp.switch_mlp.{expert.group(2)}.weight", int(expert.group(1)) * alvo.linhas
            else:
                de, para = next((d, p) for d, p in MLX_CAMADA if resto.startswith(d))
                origem = prefixo + para + resto[len(de):].replace("reader.", "").replace("writer.discount.", "").replace("writer.", "")
                peca = resto.removeprefix("attention.").removesuffix(".weight")
                for junto, pecas in MLX_JUNTOS:
                    if resto.startswith("attention.") and peca in pecas and f"{prefixo}self_attn.{junto}" in brutos:
                        antes = nome[:-len(f"{peca}.weight")]
                        origem = f"{prefixo}self_attn.{junto}"
                        linha = sum(leiaute.alvos[f"{antes}{p}.weight"].linhas for p in pecas[:pecas.index(peca)])
                        break
        else:
            origem = MLX_GLOBAIS.get(simples, simples.replace("vision_encoder.", "vision_tower."))
        if origem not in brutos:
            faltam.add(nome)
            continue
        bruto = brutos[origem]
        if bruto.colunas == 1 and bruto.forma[-2:-1] == alvo.forma[-1:]:
            bruto = brutos[origem] = replace(bruto, forma=bruto.forma[:-1])
        trechos.append(Trecho(bruto, linha, alvo.linhas, nome))
        usados.add(origem)
    return trechos, faltam, {n for n in brutos if n not in usados and not IGNORADOS.search(n)}


def _camadas_de_atencao(leiaute: Leiaute) -> list[int]:
    """Números das camadas de atenção do motor. @param leiaute Saída. @return list[int] Em ordem."""
    return sorted({int(m.group(2)) for n in leiaute.alvos if (m := RE_CAMADA.match(n)) and m.group(1) == "layers"
                   and m.group(3) == "attention_norm.weight"})


def conferir_escalas(leiaute: Leiaute, pasta: Path) -> None:
    """Confere, nos pesos já convertidos, a faixa de escalas que o carregador do motor exige nas matrizes `w2`.

    @param leiaute Saída. @param pasta Pasta convertida.
    @return None
    @throws ValueError Matriz que o motor recusaria na carga.
    @llmdoc O motor guarda os expoentes das `w2` em 4 bits por grupo de 32 colunas. Nas densas, a escala é a que ele mesmo
            calcula na carga com `--fast`.
    """
    por_arquivo: dict[str, list] = {}
    for nome, alvo in leiaute.alvos.items():
        if nome.endswith(".w2.weight") and "vision" not in nome:
            por_arquivo.setdefault((alvo.escala or alvo).arquivo, []).append(alvo)
    for arquivo, alvos in por_arquivo.items():
        dados = np.memmap(pasta / arquivo, np.uint8, "r")
        for alvo in alvos:
            fonte = alvo.escala or alvo
            bytes_ = dados[fonte.inicio:fonte.inicio + fonte.linhas * fonte.bytes_linha]
            if alvo.escala is not None:
                expoentes = bytes_.reshape(fonte.linhas, -1)
            else:
                if alvo.nome.startswith("mtp_layers."):
                    continue
                grupos = bf16_para_f32(np.frombuffer(bytes_.tobytes(), np.uint16)).reshape(alvo.linhas, -1, 32)
                amax = np.abs(grupos).max(axis=-1)
                nulos = amax < np.float32(1.0e-30)
                tetos = np.where(nulos, np.uint8(0), np.clip(expoente_e8m0_teto(amax), 1, 240).astype(np.uint8))
                cand1 = np.maximum(tetos, np.uint8(2)) - np.uint8(1)
                _, _, deq0 = _quantizar_grupos_com_escala(grupos, tetos)
                _, _, deq1 = _quantizar_grupos_com_escala(grupos, cand1)
                mse0 = np.sum((grupos - deq0) ** 2, axis=-1, dtype=np.float32)
                mse1 = np.sum((grupos - deq1) ** 2, axis=-1, dtype=np.float32)
                elegivel1 = (~nulos) & (tetos > np.uint8(1)) & (amax <= np.float32(7.25) * desquantizar_e8m0(cand1))
                expoentes = np.where(elegivel1 & (mse1 < mse0), cand1, tetos)
                maior_col = expoentes.max(axis=0)
                menor_col = expoentes.min(axis=0)
                estourou = (maior_col.astype(int) - menor_col.astype(int)) > FAIXA_ESCALAS
                if np.any(estourou):
                    reverter = estourou[None, :] & (expoentes < tetos) & (
                        (maior_col.astype(int)[None, :] - expoentes.astype(int)) > FAIXA_ESCALAS
                    )
                    expoentes = np.where(reverter, tetos, expoentes)
            maior_e = expoentes.max(axis=0).astype(int)
            faixa = int((maior_e - expoentes.min(axis=0).astype(int)).max())
            if faixa > FAIXA_ESCALAS or int(maior_e.max()) > 240:
                raise ValueError(f"{alvo.nome} has weights of very different sizes (scale range {faixa}, the engine accepts "
                                 f"{FAIXA_ESCALAS})")
        del dados
