"""Correspondência dos tensores do Muse Glimmer 1.5 30B (`muse_glimmer`) entre GGUF/safetensors/MLX/LoRA e o motor.

Responsabilidades:
- Normalizar prefixos de variantes safetensors (`BF16`, `FractionalQ4G256`, `NVFP4`, `MLX` e `LoRA`) para os nomes
  canônicos do checkpoint oficial `meta-models/Muse-Glimmer-1.5-30B-INT4`;
- Ligar triplas `FractionalQ4G256` (`gs = 256`) do tronco e tensores `Int4AffineG32`/`Int8SymG32`/`BF16` da torre
  `ViT-G/14` tanto por cópia direta quanto a partir de matrizes lineares desquantizadas;
- Desfazer no GGUF (`general.architecture == "muse-glimmer"` e acompanhante `mmproj`) a soma de `+1` nas quatro
  `CenteredRMSNorm` por camada, a intercalação de pares RoPE em `q_proj` e `k_proj` (texto `32×128` / `2×128` e visão
  `16×96`, incluindo `bias` da visão) e a divisão temporal de `patch_embedding` em dois tensores.

@package napkin.converters.mapa_glimmer
@llmdoc As quatro normas por camada (`input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm` e
        `post_feedforward_layernorm`) são centradas (`1 + w`) no motor e vêm somadas de `1` no GGUF, enquanto
        `model.language_model.norm.weight` (`output_norm.weight`) não é centrada e mantém `w` direto.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

from .calculados import Calculo, FonteCalculada, Parte
from .escritor import Alvo, Leiaute, Trecho
from .mapa_qwen import VISAO, _inteiro, _menos_um
from .tensores import Bruto

PREFIXOS_VISAO_GLIMMER = (
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
)
"""Prefixos canônicos dos tensores da torre visual `ViT-G/14`."""

RE_CAMADA_GLIMMER = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")
"""Camada `0..51` do tronco denso de linguagem."""

RE_CAMADA_VISAO_GLIMMER = re.compile(r"^model\.vision_tower\.layers\.(\d+)\.(.+)$")
"""Camada `0..49` do codificador visual `ViT-G/14`."""

RE_NORMA_CENTRADA_GLIMMER = re.compile(
    r"\.(input|post_attention|pre_feedforward|post_feedforward)_layernorm\.weight$"
)
"""Normas centradas (`1 + w`) que conversores GGUF e `mlx-lm` podem guardar somadas de `1`."""

IGNORADOS_GLIMMER = re.compile(
    r"(^|\.)(rotary_emb\.inv_freq|rope_freqs\.weight|token_embd\.img_break|attn_[qk]_norm\.weight)$"
)
"""Tensores sintéticos ou derivados ignorados na origem (`attn_q_norm = 3.87` e `attn_k_norm = 1.0` são fixos no motor)."""

CABECAS_Q_TEXTO = 32
CABECAS_KV_TEXTO = 2
DIM_CABECA_TEXTO = 128
CABECAS_VISAO = 16
DIM_CABECA_VISAO = 96

ORDEM_BIAS_VISAO_96 = np.arange(CABECAS_VISAO * DIM_CABECA_VISAO).reshape(
    CABECAS_VISAO, DIM_CABECA_VISAO // 2, 2
).transpose(0, 2, 1).ravel()
"""Permutação `[16, 48, 2] -> [16, 2, 48]` que devolve `attn_q.bias` e `attn_k.bias` do `mmproj` à ordem `rotate_half`."""

GLOBAIS_TEXTO_GGUF: dict[str, tuple[str, Callable[[np.ndarray], np.ndarray] | None]] = {
    "model.language_model.embed_tokens.weight_packed": ("token_embd.weight", None),
    "lm_head.weight_packed": ("output.weight", None),
    "model.language_model.norm.weight": ("output_norm.weight", None),
}
"""Tensores globais do tronco de linguagem no GGUF."""

CAMADA_TEXTO_GGUF: dict[str, tuple[str, Callable[[np.ndarray], np.ndarray] | None, int | None]] = {
    "input_layernorm.weight": ("attn_norm.weight", _menos_um, None),
    "post_attention_layernorm.weight": ("post_attention_norm.weight", _menos_um, None),
    "pre_feedforward_layernorm.weight": ("ffn_norm.weight", _menos_um, None),
    "post_feedforward_layernorm.weight": ("post_ffw_norm.weight", _menos_um, None),
    "self_attn.q_proj.weight_packed": ("attn_q.weight", None, CABECAS_Q_TEXTO),
    "self_attn.k_proj.weight_packed": ("attn_k.weight", None, CABECAS_KV_TEXTO),
    "self_attn.v_proj.weight_packed": ("attn_v.weight", None, None),
    "self_attn.gate_proj.weight_packed": ("attn_gate.weight", None, None),
    "self_attn.o_proj.weight_packed": ("attn_output.weight", None, None),
    "mlp.gate_proj.weight_packed": ("ffn_gate.weight", None, None),
    "mlp.up_proj.weight_packed": ("ffn_up.weight", None, None),
    "mlp.down_proj.weight_packed": ("ffn_down.weight", None, None),
}
"""Sufixo de tensor de camada no motor -> `(sufixo no GGUF, ajuste escalar, cabeças a desintercalar)`."""

GLOBAIS_VISAO_GGUF: dict[str, str] = {
    "model.vision_tower.patch_embedder.position_embedding_table.weight": "v.position_embd.weight",
    "model.vision_tower.ln_pre.weight": "v.pre_ln.weight",
    "model.vision_tower.ln_pre.bias": "v.pre_ln.bias",
    "model.vision_tower.ln_post.weight": "v.post_ln.weight",
    "model.vision_tower.ln_post.bias": "v.post_ln.bias",
    "model.vision_adapter.fc1.weight": "mm.0.weight",
    "model.vision_adapter.fc2.weight": "mm.1.weight",
    "model.vision_projection.weight": "mm.2.weight",
}
"""Tensores globais da torre `ViT-G/14` no `mmproj` GGUF (exceto `patch_embedding`, fundido de dois quadros)."""

CAMADA_VISAO_GGUF: dict[str, tuple[str, str]] = {
    "norm1.weight": ("ln1.weight", "direto"),
    "norm1.bias": ("ln1.bias", "direto"),
    "norm2.weight": ("ln2.weight", "direto"),
    "norm2.bias": ("ln2.bias", "direto"),
    "attn.q_proj.weight_packed": ("attn_q.weight", "desintercalar_peso"),
    "attn.q_proj.weight": ("attn_q.weight", "desintercalar_peso"),
    "attn.q_proj.bias": ("attn_q.bias", "desintercalar_bias"),
    "attn.k_proj.weight_packed": ("attn_k.weight", "desintercalar_peso"),
    "attn.k_proj.weight": ("attn_k.weight", "desintercalar_peso"),
    "attn.k_proj.bias": ("attn_k.bias", "desintercalar_bias"),
    "attn.v_proj.weight": ("attn_v.weight", "direto"),
    "attn.v_proj.bias": ("attn_v.bias", "direto"),
    "attn.proj.weight_packed": ("attn_out.weight", "direto"),
    "attn.proj.weight": ("attn_out.weight", "direto"),
    "attn.proj.bias": ("attn_out.bias", "direto"),
    "mlp.fc1.weight_packed": ("ffn_up.weight", "direto"),
    "mlp.fc1.weight": ("ffn_up.weight", "direto"),
    "mlp.fc1.bias": ("ffn_up.bias", "direto"),
    "mlp.fc2.weight": ("ffn_down.weight", "direto"),
    "mlp.fc2.bias": ("ffn_down.bias", "direto"),
}
"""Sufixo de camada visual no motor -> `(sufixo em v.blk.<c>., modo de leitura)`."""


@dataclass(frozen=True)
class ParteBlocoLinhas(Parte):
    """Parte de um `Calculo` cuja permutação de linhas é fechada dentro de blocos fixos de `bloco` linhas.

    @llmdoc Alinha `(a, z)` aos múltiplos de `bloco` (dimensão de uma cabeça de atenção), permitindo fatiar matrizes
            grandes como `q_proj [4096, 6656]` em múltiplas janelas sem reler a matriz inteira.
    """

    bloco: int = DIM_CABECA_TEXTO

    def linhas(self, a: int, z: int) -> tuple[int, int]:
        """Devolve a faixa de linhas alinhada ao tamanho da cabeça no tensor bruto de origem.

        @param a Primeira linha solicitada no resultado.
        @param z Linha final exclusiva solicitada no resultado.
        @return tuple[int, int] Faixa `(inicio, fim)` alinhada a `self.bloco`.
        @llmdoc Como a permutação `interleaved -> half-split` ocorre dentro de cada cabeça, o bloco `[inicio:fim]` basta.
        """
        return (a // self.bloco) * self.bloco, -(-z // self.bloco) * self.bloco


def normalizar_glimmer(nome: str) -> str:
    """Converte nomes de tensores de exportações HF/MLX/PEFT para os nomes canônicos do Muse Glimmer 1.5.

    @param nome Nome do tensor na origem safetensors ou no adaptador LoRA.
    @return str Nome canônico com prefixo `model.language_model.`, `lm_head.` ou `model.vision_*`.
    @llmdoc Preserva `vision_tower.*`, `vision_adapter.*` e `vision_projection.*` sob `model.vision_*` (ao contrário
            de `mapa_qwen._normalizar`, que converte `vision_tower.` para `model.visual.`).
    """
    for de, para in (
        ("language_model.model.", "model.language_model."),
        ("language_model.lm_head.", "lm_head."),
        ("model.language_model.lm_head.", "lm_head."),
        ("vision_tower.", "model.vision_tower."),
        ("vision_adapter.", "model.vision_adapter."),
        ("vision_projection.", "model.vision_projection."),
    ):
        if nome.startswith(de):
            return para + nome[len(de):]
    if nome.startswith("model.") and not nome.startswith(("model.language_model.", *PREFIXOS_VISAO_GLIMMER)):
        return "model.language_model." + nome[len("model."):]
    if nome.startswith(("layers.", "embed_tokens.", "norm.")):
        return "model.language_model." + nome
    return nome


def _dono_auxiliar_glimmer(nome: str, alvos: dict[str, Alvo]) -> Alvo | None:
    """Localiza o `Alvo` principal dono de um tensor auxiliar (`_scale`, `_offset` ou `_min`), se existir.

    @param nome Nome do tensor em `leiaute.alvos`.
    @param alvos Dicionário completo `nome -> Alvo` do leiaute de saída.
    @return Alvo | None `Alvo` principal que carrega `nome` em `escala` ou `deslocamento`, ou `None` se `nome` é principal.
    @llmdoc Cobre tanto `<m>.weight_packed` (`FQ4_G256` / `INT4_MIN_G32`) quanto `<m>.weight` (`INT8_G32` / `MXFP4`).
    """
    if not nome.endswith(("_scale", "_offset", "_min")):
        return None
    base = re.sub(r"_(scale|offset|min)$", "", nome)
    for candidato in (f"{base}_packed", base):
        dono = alvos.get(candidato)
        if dono is not None and (
            (dono.escala is not None and dono.escala.nome == nome)
            or (dono.deslocamento is not None and dono.deslocamento.nome == nome)
        ):
            return dono
    return None


def _copia_empacotada_pronta(dono: Alvo, origem: dict[str, Bruto]) -> bool:
    """Indica se a origem já traz o tensor principal e todos os seus auxiliares prontos nos dtypes nativos do motor.

    @param dono `Alvo` principal com `dono.escala` (e opcionalmente `dono.deslocamento`).
    @param origem Mapa normalizado `chave_sem_prefixo_visao -> Bruto` da origem.
    @return bool Verdadeiro quando o peso empacotado e suas escalas/offsets podem ser copiados byte a byte sem quantizar.
    @llmdoc Exige correspondência simultânea de `dtype` e `forma` em todas as partes do grupo quantizado.
    """
    pecas = [dono, *(aux for aux in (dono.escala, dono.deslocamento) if aux is not None)]
    for peca in pecas:
        chave = peca.nome.removeprefix(VISAO)
        bruto = origem.get(chave)
        if bruto is None or bruto.tipo != peca.dtype or bruto.forma != peca.forma:
            return False
    return True


def _conta_transpor_patch_visao(
    forma_origem: tuple[int, ...],
    eixos: tuple[int, ...],
    colunas: int,
) -> Callable[[int, int, list[np.ndarray]], np.ndarray]:
    """Cria a função de transposição para `(O, T=2, C=3, H=14, W=14) -> (O, 1176)` em `patch_embedding.weight`.

    @param forma_origem Forma 5D original do tensor na fonte (`(O, C, T, H, W)` ou `(O, T, H, W, C)`).
    @param eixos Permutação de eixos que leva `forma_origem` para `(O, T, C, H, W)`.
    @param colunas Largura achatada esperada por linha (`2 * 3 * 14 * 14 = 1176`).
    @return Callable[[int, int, list[np.ndarray]], np.ndarray] Função `(a, z, dados) -> float32 [z - a, colunas]`.
    """
    def calcular(a: int, z: int, dados: list[np.ndarray]) -> np.ndarray:
        """Transpõe e achata as linhas `[a:z]` do kernel `Conv3d` visual.

        @param a Primeira linha solicitada.
        @param z Linha final exclusiva solicitada.
        @param dados Lista contendo a fatia `[z - a, ...]` lida da origem.
        @return np.ndarray Matriz `float32 [z - a, colunas]` na ordem `(T, C, H, W)`.
        """
        bloco = dados[0].reshape((z - a, *forma_origem[1:]))
        return np.transpose(bloco, eixos).reshape(z - a, colunas).astype(np.float32, copy=False)

    return calcular


def mapear_safetensors_glimmer(
    brutos: dict[str, Bruto],
    leiaute: Leiaute,
) -> tuple[list[Trecho], set[str], set[str]]:
    """Liga tensores safetensors (`BF16`, `FractionalQ4G256`, `NVFP4`, `MLX` ou `LoRA`) ao leiaute do Muse Glimmer 1.5.

    @param brutos Tensores da origem (já desquantizados quando `MLX`/`NVFP4`, ou com LoRA somado).
    @param leiaute Leiaute de saída do modelo base `muse-glimmer-1.5`.
    @return tuple[list[Trecho], set[str], set[str]] `(trechos, faltam, sobram)` prontos para `conferir_cobertura`.
    @throws ValueError Se dois tensores distintos da origem colidirem após normalização de prefixo ou se
            `patch_embedding.weight` vier com ordem de eixos 5D desconhecida.
    @llmdoc Copia diretamente triplas `FractionalQ4G256` / `Int4AffineG32` e pares `Int8SymG32` já empacotados no formato
            oficial, ou mapeia tensores lineares `.weight` (`BF16`/`F16`/`F32`) para quantização streaming no `Escritor`.
    """
    origem = {normalizar_glimmer(n): b for n, b in brutos.items()}
    if len(origem) != len(brutos):
        raise ValueError("two tensors of the source have the same normalized name")
    origem = {n: b for n, b in origem.items() if not IGNORADOS_GLIMMER.search(n)}

    trechos: list[Trecho] = []
    faltam: set[str] = set()
    usados: set[str] = set()
    calculos_por_fonte: dict[int, tuple[object, dict[str, Calculo]]] = {}
    pendentes_calculados: list[tuple[int, str, str]] = []

    for nome, alvo in leiaute.alvos.items():
        dono_aux = _dono_auxiliar_glimmer(nome, leiaute.alvos)
        if dono_aux is not None:
            if _copia_empacotada_pronta(dono_aux, origem):
                chave_aux = nome.removeprefix(VISAO)
                trechos.append(_inteiro(origem[chave_aux], nome))
                usados.add(chave_aux)
            continue

        chave = nome.removeprefix(VISAO)
        if alvo.escala is not None and _copia_empacotada_pronta(alvo, origem):
            trechos.append(_inteiro(origem[chave], nome))
            usados.add(chave)
            continue

        chave_linear = chave.removesuffix("_packed") if chave.endswith(".weight_packed") else chave
        bruto = origem.get(chave_linear)
        if bruto is not None and (alvo.escala is None or bruto.tipo != alvo.dtype):
            forma_esperada = (alvo.linhas, alvo.colunas) if len(alvo.forma) == 2 else alvo.forma
            if bruto.forma != forma_esperada:
                if chave_linear.endswith("patch_embedding.weight"):
                    lin_esp, col_esp = int(forma_esperada[0]), int(forma_esperada[1])
                    if bruto.forma == (lin_esp, 2, 3, 14, 14):
                        bruto = origem[chave_linear] = replace(bruto, forma=forma_esperada)
                    elif bruto.forma in ((lin_esp, 3, 2, 14, 14), (lin_esp, 2, 14, 14, 3)):
                        eixos = (0, 2, 1, 3, 4) if bruto.forma == (lin_esp, 3, 2, 14, 14) else (0, 1, 4, 2, 3)
                        fid = id(bruto.fonte)
                        if fid not in calculos_por_fonte:
                            calculos_por_fonte[fid] = (bruto.fonte, {})
                        chave_calc = f"calc:{nome}"
                        parte_patch = Parte(replace(bruto, forma=forma_esperada), 1)
                        calculos_por_fonte[fid][1][chave_calc] = Calculo(
                            forma_esperada,
                            bruto.formato or bruto.tipo,
                            (parte_patch,),
                            _conta_transpor_patch_visao(bruto.forma, eixos, col_esp),
                        )
                        pendentes_calculados.append((fid, chave_calc, nome))
                        usados.add(chave_linear)
                        continue
                    else:
                        raise ValueError(
                            f"{bruto.nome} has unsupported patch_embedding shape {list(bruto.forma)}; expected "
                            f"{list(forma_esperada)}, [{lin_esp}, 2, 3, 14, 14], [{lin_esp}, 3, 2, 14, 14] or "
                            f"[{lin_esp}, 2, 14, 14, 3]"
                        )
                elif [d for d in bruto.forma if d != 1] == [d for d in forma_esperada if d != 1]:
                    bruto = origem[chave_linear] = replace(bruto, forma=forma_esperada)
            trechos.append(_inteiro(bruto, nome))
            usados.add(chave_linear)
            continue

        faltam.add(nome)

    fontes_calc = {fid: FonteCalculada(fonte_b, calcs) for fid, (fonte_b, calcs) in calculos_por_fonte.items()}
    for fid, chave_calc, nome_alvo in pendentes_calculados:
        trechos.append(_inteiro(fontes_calc[fid].brutos[chave_calc], nome_alvo))

    return trechos, faltam, set(origem) - usados


def _conta_desintercalar_cabecas(linhas: int, cabecas: int) -> Callable[[int, int, list[np.ndarray]], np.ndarray]:
    """Cria a função de desintercalação RoPE `[cabecas, D/2, 2] -> [cabecas, 2, D/2]` para matrizes `Q` e `K` do GGUF.

    @param linhas Total de linhas da matriz (`cabecas * D`).
    @param cabecas Quantidade de cabeças de atenção (`32` para Q texto, `2` para K texto, `16` para Q/K visão).
    @return Callable[[int, int, list[np.ndarray]], np.ndarray] Função `(a, z, dados) -> float32` compatível com `Calculo`.
    @throws ValueError Se `linhas` não for divisível por `2 * cabecas`.
    @llmdoc Reverte a permutação aplicada por `convert_hf_to_gguf.py` do `llama.cpp`, restaurando a ordem `rotate_half`
            exigida pelos kernels `glimmer15_preparar_qkv_cache_m16` e `vitg15_rope2d_axial_96`.
    """
    if linhas % (2 * cabecas) != 0:
        raise ValueError(f"cannot unpermute {linhas} rows across {cabecas} heads")
    dim_cabeca = linhas // cabecas
    ordem = np.arange(linhas).reshape(cabecas, dim_cabeca // 2, 2).transpose(0, 2, 1).ravel()

    def calcular(a: int, z: int, dados: list[np.ndarray]) -> np.ndarray:
        """Seleciona na fatia alinhada as linhas desintercaladas de `[a:z]`.

        @param a Primeira linha solicitada.
        @param z Linha final exclusiva solicitada.
        @param dados Lista contendo a fatia bruta `[y - x, K]` alinhada a `dim_cabeca`.
        @return np.ndarray Fatia `[z - a, K]` em ordem `rotate_half`.
        @llmdoc Subtrai o deslocamento `base` da primeira cabeça lida.
        """
        base = (a // dim_cabeca) * dim_cabeca
        return dados[0][ordem[a:z] - base]

    return calcular


def mapear_gguf_glimmer(
    brutos: dict[str, Bruto],
    leiaute: Leiaute,
    texto: dict,
) -> tuple[list[Trecho], set[str], set[str]]:
    """Liga os tensores de um GGUF (`muse-glimmer` + `mmproj` opcional) ao leiaute de saída do Muse Glimmer 1.5.

    @param brutos Tensores lidos do GGUF principal e, quando presente, do `mmproj` (`vision:*`).
    @param leiaute Leiaute de saída do modelo base `muse-glimmer-1.5`.
    @param texto `text_config` do `config.json` do modelo base.
    @return tuple[list[Trecho], set[str], set[str]] `(trechos, faltam, sobram)` prontos para `conferir_cobertura`.
    @throws ValueError Se algum tensor do GGUF tiver forma incompatível com as dimensões do modelo.
    @llmdoc Usa `FonteCalculada` apenas para as matrizes que exigem reordenação intra-cabeça (`attn_q`, `attn_k`) ou
            concatenação horizontal dos dois quadros temporais (`v.patch_embd.weight` + `v.patch_embd.weight.1`),
            mantendo um único `Trecho` contíguo por tensor de destino.
    """
    _ = texto
    calculos_por_fonte: dict[int, tuple[object, dict[str, Calculo]]] = {}
    consumidos_em_calculo: set[tuple[int, str, int]] = set()
    pendentes_calculados: list[tuple[int, str, str]] = []

    def registrar_calculo(chave_calc: str, forma: tuple[int, ...], formato: str, partes: tuple[Parte, ...],
                          conta: Callable[[int, int, list[np.ndarray]], np.ndarray], nome_alvo: str) -> None:
        """Registra um tensor virtual em `FonteCalculada` e marca suas partes brutas como consumidas.

        @param chave_calc Chave única do tensor virtual na `FonteCalculada`.
        @param forma Forma 2D `(linhas, colunas)` do tensor resultante.
        @param formato Formato de origem preservado para `avisos_de_perda`.
        @param partes Tupla de `Parte`s lidas da origem.
        @param conta Função `(a, z, dados) -> float32`.
        @param nome_alvo Nome do `Alvo` de destino em `leiaute.alvos`.
        @return None
        @llmdoc Rastreia as partes por `(id(fonte), arquivo, inicio)` para não falhar após `dataclasses.replace`.
        """
        fonte_base = partes[0].bruto.fonte
        fid = id(fonte_base)
        if fid not in calculos_por_fonte:
            calculos_por_fonte[fid] = (fonte_base, {})
        calculos_por_fonte[fid][1][chave_calc] = Calculo(forma, formato, partes, conta)
        for p in partes:
            consumidos_em_calculo.add((id(p.bruto.fonte), p.bruto.arquivo, p.bruto.inicio))
        pendentes_calculados.append((fid, chave_calc, nome_alvo))

    trechos: list[Trecho] = []
    faltam: set[str] = set()

    for nome, alvo in leiaute.alvos.items():
        if _dono_auxiliar_glimmer(nome, leiaute.alvos) is not None:
            continue

        if nome.startswith(VISAO) or nome.startswith(PREFIXOS_VISAO_GLIMMER):
            simples = nome.removeprefix(VISAO)
            if simples == "model.vision_tower.patch_embedder.patch_embedding.weight":
                b0 = brutos.get(f"{VISAO}v.patch_embd.weight")
                b1 = brutos.get(f"{VISAO}v.patch_embd.weight.1")
                if b0 is None or b1 is None:
                    faltam.add(nome)
                    continue
                elem_quadro = alvo.colunas // 2
                if b0.forma[0] != alvo.linhas or math.prod(b0.forma[1:]) != elem_quadro or b1.forma != b0.forma:
                    raise ValueError(f"{b0.nome} has shape {list(b0.forma)}, which does not fit {alvo.forma}")
                p0 = Parte(replace(b0, forma=(alvo.linhas, elem_quadro)), 1)
                p1 = Parte(replace(b1, forma=(alvo.linhas, elem_quadro)), 1)
                registrar_calculo(
                    f"calc:{nome}",
                    (alvo.linhas, alvo.colunas),
                    b0.formato or b0.tipo,
                    (p0, p1),
                    lambda a, z, dados: np.concatenate(dados, axis=1),
                    nome,
                )
                continue

            if simples in GLOBAIS_VISAO_GGUF:
                bruto = brutos.get(VISAO + GLOBAIS_VISAO_GGUF[simples])
                if bruto is None:
                    faltam.add(nome)
                else:
                    trechos.append(_inteiro(bruto, nome))
                continue

            cam_v = RE_CAMADA_VISAO_GLIMMER.match(simples)
            if cam_v and cam_v.group(2) in CAMADA_VISAO_GGUF:
                suf_gguf, modo = CAMADA_VISAO_GGUF[cam_v.group(2)]
                bruto = brutos.get(f"{VISAO}v.blk.{cam_v.group(1)}.{suf_gguf}")
                if bruto is None:
                    faltam.add(nome)
                    continue
                if modo == "desintercalar_bias":
                    if bruto.forma != (CABECAS_VISAO * DIM_CABECA_VISAO,):
                        raise ValueError(f"{bruto.nome} has shape {list(bruto.forma)}, expected [1536]")
                    trechos.append(Trecho(bruto, 0, 1, nome, colunas=ORDEM_BIAS_VISAO_96))
                elif modo == "desintercalar_peso":
                    if bruto.forma != (alvo.linhas, alvo.colunas):
                        raise ValueError(f"{bruto.nome} has shape {list(bruto.forma)}, expected {[alvo.linhas, alvo.colunas]}")
                    registrar_calculo(
                        f"calc:{nome}",
                        (alvo.linhas, alvo.colunas),
                        bruto.formato or bruto.tipo,
                        (ParteBlocoLinhas(bruto, bloco=DIM_CABECA_VISAO),),
                        _conta_desintercalar_cabecas(alvo.linhas, CABECAS_VISAO),
                        nome,
                    )
                else:
                    trechos.append(_inteiro(bruto, nome))
                continue

            faltam.add(nome)
            continue

        if nome in GLOBAIS_TEXTO_GGUF:
            nome_gguf, ajuste = GLOBAIS_TEXTO_GGUF[nome]
            bruto = brutos.get(nome_gguf)
            if bruto is None:
                faltam.add(nome)
            else:
                trechos.append(_inteiro(bruto, nome, ajuste))
            continue

        cam_t = RE_CAMADA_GLIMMER.match(nome)
        if cam_t and cam_t.group(2) in CAMADA_TEXTO_GGUF:
            suf_gguf, ajuste, cabecas_perm = CAMADA_TEXTO_GGUF[cam_t.group(2)]
            bruto = brutos.get(f"blk.{cam_t.group(1)}.{suf_gguf}")
            if bruto is None:
                faltam.add(nome)
                continue
            if cabecas_perm is not None:
                if bruto.forma != (alvo.linhas, alvo.colunas):
                    raise ValueError(f"{bruto.nome} has shape {list(bruto.forma)}, expected {[alvo.linhas, alvo.colunas]}")
                registrar_calculo(
                    f"calc:{nome}",
                    (alvo.linhas, alvo.colunas),
                    bruto.formato or bruto.tipo,
                    (ParteBlocoLinhas(bruto, bloco=DIM_CABECA_TEXTO),),
                    _conta_desintercalar_cabecas(alvo.linhas, cabecas_perm),
                    nome,
                )
            else:
                trechos.append(_inteiro(bruto, nome, ajuste))
            continue

        faltam.add(nome)

    fontes_calc = {fid: FonteCalculada(fonte_b, calcs) for fid, (fonte_b, calcs) in calculos_por_fonte.items()}
    for fid, chave_calc, nome_alvo in pendentes_calculados:
        trechos.append(_inteiro(fontes_calc[fid].brutos[chave_calc], nome_alvo))

    usados = {(id(t.bruto.fonte), t.bruto.arquivo, t.bruto.inicio) for t in trechos} | consumidos_em_calculo
    sobram = {
        n for n, b in brutos.items()
        if (id(b.fonte), b.arquivo, b.inicio) not in usados and not IGNORADOS_GLIMMER.search(n)
    }
    return trechos, faltam, sobram
