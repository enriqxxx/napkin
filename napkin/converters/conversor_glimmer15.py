"""Conversor e extrator streaming sem PyTorch (Python 3.12 + NumPy puro) para os checkpoints oficiais do
Muse Glimmer 1.5 (`meta-models/Muse-Glimmer-1.5-30B*`) e de seu proponente `DFlash2DraftModel` (`-assistant`, `T = 16`).

Responsabilidades:
- Validar `config.json` do tronco `MuseGlimmerForConditionalGeneration` (`52` camadas híbridas `[Local SWA-2048 × 3,
  Global NoPE × 1]`, `hidden_size=6656`, `intermediate_size=19968`, `32 Q / 2 KV`, `head_dim=128`, `vocab_size=202048`,
  `final_logit_softcapping=20.0`, contexto nativo até `1.048.576` tokens e visão `ViT-G/14` `50L × 1536`);
- Ler em streaming (tanto de pasta local quanto via HTTP Range do Hugging Face sem baixar os 59,55 GB brutos para o
  disco) qualquer um dos 3 checkpoints oficiais:
  1) `meta-models/Muse-Glimmer-1.5-30B` (`BF16`, `12` shards, `1.436` tensores: `627` texto + `809` visão);
  2) `meta-models/Muse-Glimmer-1.5-30B-INT4` (`QAT fractional_q4`, `gs = 256`, `4` shards, `2.772` tensores);
  3) `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (`ModelOpt NVFP4`, `gs = 16`, `5` shards, `2.778` tensores);
- Converter os `627` tensores de texto para o leiaute fundido do motor NAPKIN:
  - funde `[q_proj(4096) | gate_proj(4096) | k_proj(256) | v_proj(256)]` -> `self_attn.qkv_gate_proj` (`[8704, 6656]`);
  - funde `[gate_proj(19968) | up_proj(19968)]` -> `mlp.gate_up_proj` (`[39936, 6656]`);
  - quantiza as projeções das `52` camadas em `MXFP4` (`quantizar_mxfp4_bf16_mse`, `modo_saida="mxfp4"`) ou preserva
    `BF16` (`modo_saida="bf16"` para modo Normal `Int8-6b-Patch` `0 ULP`), mantendo `embed_tokens`, `lm_head` e todas as
    `209` normas sempre em `BF16` sem perda;
- Extrair os `809` tensores `BF16` da torre visual `ViT-G/14` para `torre_visao.safetensors` + `torre_visao.json` e
  validar sua integridade (`validar_torre_visao_glimmer15`);
- Extrair e validar o proponente oficial `DFlash2DraftModel` (`meta-models/Muse-Glimmer-1.5-30B-assistant`, `81`
  tensores `BF16`, `block_size = 16`, `target_layer_ids = [1, 13, 25, 37, 49]`, `mask_token_id = 201818`);
- Garantir atomicidade (`.parcial` + `fsync` + `os.replace`), trava exclusiva de diretório e recibo de conclusão.

@package napkin.converters.conversor_glimmer15
@llmdoc Roda em Python 3.12 + NumPy puro (zero PyTorch). Identificadores e `@llmdoc` em português (pt-BR); mensagens
        de erro e logs para o usuário em inglês (en-US).
"""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import shutil
import struct
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import quote, urlsplit

import numpy as np

from .quantizacao_mx import (
    E2M1_MODULOS,
    bf16_para_f32,
    f32_para_bf16_u16,
    quantizar_mxfp4_bf16_mse,
)

# Repositórios e revisões SHA-1 auditados no Hugging Face em 29/12/2026.
REPOSITORIO_GLIMMER15_BF16 = "meta-models/Muse-Glimmer-1.5-30B"
REVISAO_GLIMMER15_BF16 = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"

REPOSITORIO_GLIMMER15_DRAFTER_BF16 = "meta-models/Muse-Glimmer-1.5-30B-assistant"
REVISAO_GLIMMER15_DRAFTER_BF16 = "f8417c127ef82fd30337acd210ea2a89c9f9f65c"

REPOSITORIO_GLIMMER15_INT4 = "meta-models/Muse-Glimmer-1.5-30B-INT4"
REVISAO_GLIMMER15_INT4 = "a40eef960bfbb0afd41ced4ba1fc168f46d968bf"

REPOSITORIO_GLIMMER15_NVFP4 = "meta-models/Muse-Glimmer-1.5-30B-NVFP4"
REVISAO_GLIMMER15_NVFP4 = "10be8b0abc62ea899ac715f7d9ad29517b203604"

VERSAO_CONVERSOR_GLIMMER15 = "muse-glimmer-1.5-napkin/v1"

# Geometria fixa compilada em `muse_glimmer_1_5.h`.
CAMADAS_TEXTO = 52
OCULTO_TEXTO = 6656
INTERMEDIARIO_TEXTO = 19968
CABECAS_Q = 32
CABECAS_KV = 2
DIM_CABECA = 128
VOCABULARIO = 202048
JANELA_SWA = 2048
SOFTCAP_FINAL = 20.0
CONTEXTO_NATIVO_1M = 1_048_576

TENSORES_VISAO_VITG14_ESPERADOS = 809
PREFIXOS_VISAO_VITG14 = (
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
)

DF2_CAMADAS = 5
DF2_BLOCO_T = 16
DF2_MASK_TOKEN_ID = 201818
DF2_TARGET_LAYERS = [1, 13, 25, 37, 49]
TENSORES_DF2_BF16_ESPERADOS = 81

NOME_SHARD_VISAO = "torre_visao.safetensors"
NOME_RECIBO_VISAO = "torre_visao.json"
NOME_RECIBO_CONVERSAO = "napkin-glimmer15-receipt.json"
NOME_TRAVA_CONVERSOR = "conversor-glimmer15.lock"
LIMITE_CABECALHO_BYTES = 64 * 1024 * 1024
LIMITE_SHARD_SAIDA_BYTES = int(3.8 * (1024**3))


class _RedirecionadorSemAuthG15(urllib.request.HTTPRedirectHandler):
    """Remove `Authorization` ao redirecionar para outro domínio/CDN assinado do Hugging Face."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """Preserva cabeçalho `Authorization` somente na mesma origem."""
        novo = super().redirect_request(req, fp, code, msg, headers, newurl)
        if novo is None:
            return None
        if (urlsplit(req.full_url).scheme, urlsplit(req.full_url).netloc) != (
            urlsplit(newurl).scheme,
            urlsplit(newurl).netloc,
        ):
            novo.remove_header("Authorization")
            novo.unredirected_hdrs.pop("Authorization", None)
        return novo


@dataclass(frozen=True)
class MetaTensorOrigemG15:
    """Metadado indexado de um tensor dentro de um shard `.safetensors` local ou remoto."""

    nome: str
    shard: str
    dtype: str
    shape: tuple[int, ...]
    offset_absoluto: int
    tamanho_bytes: int


class FonteCheckpointGlimmer15:
    """Abstração unificada de leitura streaming sobre uma pasta local ou repositório Hugging Face via HTTP Range.

    @llmdoc Lê apenas os primeiros `8 + tam_cab` bytes de cada shard para montar o catálogo completo de tensores sem
            baixar dezenas de gigabytes antes da validação.
    """

    def __init__(
        self,
        *,
        pasta_local: Path | None = None,
        repositorio: str | None = None,
        revisao: str = "main",
        token_hf: str | None = None,
    ) -> None:
        """Inicializa a fonte local ou HTTP Range."""
        if (pasta_local is None) == (repositorio is None):
            raise ValueError("Specify exactly one of pasta_local or repositorio")
        self.pasta_local = Path(pasta_local) if pasta_local is not None else None
        self.repositorio = repositorio
        self.revisao = revisao
        self._token = token_hf or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        self._opener = urllib.request.build_opener(_RedirecionadorSemAuthG15())

    def _url_arquivo(self, nome_rel: str) -> str:
        assert self.repositorio is not None
        repo_q = "/".join(quote(p, safe="") for p in self.repositorio.split("/"))
        rev_q = quote(self.revisao, safe="")
        arq_q = "/".join(quote(p, safe="") for p in nome_rel.split("/"))
        return f"https://huggingface.co/{repo_q}/resolve/{rev_q}/{arq_q}"

    def ler_bytes(self, nome_rel: str, inicio: int = 0, tamanho: int | None = None) -> bytes:
        """Lê um arquivo completo ou intervalo `[inicio, inicio + tamanho)` da fonte local ou HTTP Range.

        @param nome_rel Caminho relativo dentro do checkpoint.
        @param inicio Deslocamento inicial em bytes.
        @param tamanho Quantidade exata de bytes (`None` = até o fim do arquivo).
        @return bytes Bytes lidos.
        """
        if tamanho == 0:
            return b""
        if self.pasta_local is not None:
            caminho = self.pasta_local / nome_rel
            if not caminho.is_file():
                raise FileNotFoundError(f"Missing file in local checkpoint: {caminho}")
            with caminho.open("rb") as f:
                if inicio > 0:
                    f.seek(inicio)
                dados = f.read() if tamanho is None else f.read(tamanho)
            if tamanho is not None and len(dados) != tamanho:
                raise IOError(f"Truncated read from {caminho}: got {len(dados)} B, expected {tamanho} B")
            return dados

        cabecalhos = {"User-Agent": "napkin-glimmer15-converter/1.0"}
        if self._token:
            cabecalhos["Authorization"] = f"Bearer {self._token}"
        if tamanho is not None:
            fim_inc = inicio + tamanho - 1
            cabecalhos["Range"] = f"bytes={inicio}-{fim_inc}"
        elif inicio > 0:
            cabecalhos["Range"] = f"bytes={inicio}-"

        ultimo_erro: BaseException | None = None
        for tentativa in range(5):
            try:
                req = urllib.request.Request(self._url_arquivo(nome_rel), headers=cabecalhos)
                with self._opener.open(req, timeout=120) as resp:
                    dados = resp.read()
                if tamanho is not None and len(dados) > tamanho and inicio == 0:
                    dados = dados[:tamanho]
                if tamanho is not None and len(dados) != tamanho:
                    raise IOError(
                        f"HTTP Range read size mismatch for {nome_rel} [{inicio}..+{tamanho}): got {len(dados)} B"
                    )
                return dados
            except urllib.error.HTTPError as erro:
                if erro.code not in (408, 429, 500, 502, 503, 504):
                    raise
                ultimo_erro = erro
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, OSError) as erro:
                ultimo_erro = erro
            if tentativa < 4:
                time.sleep(min(8.0, 0.5 * (2 ** tentativa)))
        assert ultimo_erro is not None
        raise ultimo_erro

    def tentar_ler_opcional(self, nome_rel: str) -> bytes | None:
        """Tenta ler um arquivo auxiliar opcional (`chat_template.jinja`, etc.), retornando `None` apenas se ausente (404)."""
        try:
            return self.ler_bytes(nome_rel)
        except FileNotFoundError:
            return None
        except urllib.error.HTTPError as erro:
            if erro.code == 404:
                return None
            raise

    def ler_json(self, nome_rel: str) -> dict[str, Any]:
        """Lê e decodifica um arquivo JSON obrigatório da fonte."""
        obj = json.loads(self.ler_bytes(nome_rel).decode("utf-8"))
        if not isinstance(obj, dict):
            raise ValueError(f"{nome_rel}: expected JSON object at root")
        return obj

    def indexar_safetensors(self) -> dict[str, MetaTensorOrigemG15]:
        """Lê os cabeçalhos `.safetensors` de todos os shards e monta o mapa `nome -> MetaTensorOrigemG15`."""
        shards: list[str] = []
        try:
            idx = self.ler_json("model.safetensors.index.json")
            wm = idx.get("weight_map")
            if not isinstance(wm, dict) or not wm:
                raise ValueError("model.safetensors.index.json has invalid weight_map")
            vistos: set[str] = set()
            for sh in wm.values():
                s = str(sh)
                if s not in vistos:
                    vistos.add(s)
                    shards.append(s)
        except FileNotFoundError:
            shards = ["model.safetensors"]
        except urllib.error.HTTPError as e:
            if e.code == 404:
                shards = ["model.safetensors"]
            else:
                raise

        catalogo: dict[str, MetaTensorOrigemG15] = {}
        for sh in shards:
            prefixo8 = self.ler_bytes(sh, 0, 8)
            tam_cab = struct.unpack("<Q", prefixo8)[0]
            if tam_cab <= 0 or tam_cab > LIMITE_CABECALHO_BYTES:
                raise ValueError(f"{sh}: invalid safetensors header size {tam_cab}")
            cab = json.loads(self.ler_bytes(sh, 8, tam_cab).decode("utf-8"))
            if not isinstance(cab, dict):
                raise ValueError(f"{sh}: safetensors header is not a JSON object")
            base = 8 + tam_cab
            for nome, val in cab.items():
                if nome == "__metadata__":
                    continue
                if not isinstance(val, dict):
                    raise ValueError(f"{sh}:{nome}: invalid metadata entry")
                dtype = str(val.get("dtype", ""))
                shape = tuple(int(d) for d in (val.get("shape") or []))
                offs = val.get("data_offsets")
                if not isinstance(offs, list) or len(offs) != 2:
                    raise ValueError(f"{sh}:{nome}: invalid data_offsets")
                ini, fim = int(offs[0]), int(offs[1])
                if fim < ini:
                    raise ValueError(f"{sh}:{nome}: negative byte span")
                if nome in catalogo:
                    raise ValueError(f"Duplicate tensor {nome!r} across shards")
                catalogo[nome] = MetaTensorOrigemG15(
                    nome=nome,
                    shard=sh,
                    dtype=dtype,
                    shape=shape,
                    offset_absoluto=base + ini,
                    tamanho_bytes=fim - ini,
                )
        return catalogo


@contextmanager
def _trava_diretorio(pasta: Path, nome_trava: str = NOME_TRAVA_CONVERSOR) -> Iterator[None]:
    """Adquire trava atômica `O_CREAT | O_EXCL` na pasta de destino para impedir conversões concorrentes."""
    pasta.mkdir(parents=True, exist_ok=True)
    trava = pasta / nome_trava
    try:
        fd = os.open(str(trava), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        raise RuntimeError(f"Another Muse Glimmer 1.5 conversion is already locked on {trava}") from None
    try:
        os.write(fd, f"pid={os.getpid()}\n".encode("ascii"))
        os.close(fd)
        yield
    finally:
        trava.unlink(missing_ok=True)


def _gravar_bytes_atomico(destino: Path, conteudo: bytes) -> None:
    """Grava `conteudo` de forma atômica via `<destino>.parcial` + `fsync` + `os.replace`."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    parcial = destino.with_name(destino.name + ".parcial")
    try:
        with parcial.open("wb") as f:
            f.write(conteudo)
            f.flush()
            os.fsync(f.fileno())
        os.replace(parcial, destino)
    except BaseException:
        parcial.unlink(missing_ok=True)
        raise


def eh_tensor_visao_glimmer15(nome: str) -> bool:
    """Informa se `nome` pertence à torre visual `ViT-G/14` + adaptador + projetor (`809` tensores BF16)."""
    return nome.startswith(PREFIXOS_VISAO_VITG14)


def classificar_tensor_glimmer15(nome: str) -> tuple[str, int]:
    """Classifica um tensor oficial (`BF16`, `INT4`, `NVFP4` ou `NAPKIN MXFP4`) do Muse Glimmer 1.5.

    @param nome Chave exata do tensor no índice safetensors.
    @return tuple[str, int] `(grupo, camada)` onde `grupo ∈ {"visao", "embed_tokens", "lm_head", "norm_final",
            "norm_camada", "atencao", "mlp"}` e `camada ∈ {-1, 0..51}`.
    @throws ValueError Se o tensor não pertencer ao contrato do Muse Glimmer 1.5 (fail-loud!).
    """
    if eh_tensor_visao_glimmer15(nome):
        return ("visao", -1)
    if nome.startswith("model.language_model.embed_tokens."):
        return ("embed_tokens", -1)
    if nome.startswith("lm_head."):
        return ("lm_head", -1)
    if nome == "model.language_model.norm.weight":
        return ("norm_final", -1)
    pfx = "model.language_model.layers."
    if nome.startswith(pfx):
        resto = nome[len(pfx):]
        idx_str, sep, sub = resto.partition(".")
        if sep and idx_str.isdigit():
            camada = int(idx_str)
            if 0 <= camada < CAMADAS_TEXTO:
                if sub in (
                    "input_layernorm.weight",
                    "post_attention_layernorm.weight",
                    "pre_feedforward_layernorm.weight",
                    "post_feedforward_layernorm.weight",
                ):
                    return ("norm_camada", camada)
                if sub.startswith((
                    "self_attn.q_proj.",
                    "self_attn.gate_proj.",
                    "self_attn.k_proj.",
                    "self_attn.v_proj.",
                    "self_attn.o_proj.",
                    "self_attn.qkv_gate_proj.",
                )):
                    return ("atencao", camada)
                if sub.startswith((
                    "mlp.gate_proj.",
                    "mlp.up_proj.",
                    "mlp.down_proj.",
                    "mlp.gate_up_proj.",
                )):
                    return ("mlp", camada)
    raise ValueError(f"Unrecognized tensor key in Muse Glimmer 1.5 checkpoint: {nome!r}")


def validar_config_glimmer15(config: dict[str, Any], *, exigir_visao: bool = False) -> dict[str, Any]:
    """Valida `config.json` do Muse Glimmer 1.5 contra as dimensões compiladas do motor e promove contexto nativo `1M`.

    @param config Dicionário `config.json` do checkpoint.
    @param exigir_visao Quando verdadeiro, exige presença e geometria exata de `vision_config` (`ViT-G/14` `50L`).
    @return dict[str, Any] Cópia normalizada de `config` com `max_position_embeddings = 1048576` explícito.
    @throws ValueError Em qualquer divergência arquitetural.
    """
    tc = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    esperados = {
        "hidden_size": OCULTO_TEXTO,
        "intermediate_size": INTERMEDIARIO_TEXTO,
        "num_hidden_layers": CAMADAS_TEXTO,
        "num_attention_heads": CABECAS_Q,
        "num_key_value_heads": CABECAS_KV,
        "head_dim": DIM_CABECA,
        "vocab_size": VOCABULARIO,
        "sliding_window": JANELA_SWA,
    }
    for chave, esp in esperados.items():
        atual = tc.get(chave)
        if atual != esp:
            raise ValueError(f"Muse Glimmer 1.5 text_config.{chave} mismatch: expected {esp}, got {atual!r}")

    if float(tc.get("final_logit_softcapping", 0.0)) != SOFTCAP_FINAL:
        raise ValueError(
            f"Expected final_logit_softcapping={SOFTCAP_FINAL}, got {tc.get('final_logit_softcapping')!r}"
        )

    tipos = tc.get("layer_types")
    if not isinstance(tipos, list) or len(tipos) != CAMADAS_TEXTO:
        raise ValueError("Muse Glimmer 1.5 text_config.layer_types must list 52 layers")
    for c, tp in enumerate(tipos):
        esp_tp = "full_attention" if (c % 4 == 3) else "sliding_attention"
        if tp != esp_tp:
            raise ValueError(f"Layer {c} type mismatch: expected {esp_tp!r}, got {tp!r}")

    vc = config.get("vision_config")
    if exigir_visao and not isinstance(vc, dict):
        raise ValueError("Muse Glimmer 1.5 config.json is missing vision_config")
    if isinstance(vc, dict):
        esp_vis = {
            "hidden_size": 1536,
            "intermediate_size": 8960,
            "num_hidden_layers": 50,
            "num_attention_heads": 16,
            "patch_size": 14,
            "patch_temporal": 2,
            "merge_size": 2,
        }
        for chave, esp in esp_vis.items():
            if vc.get(chave) != esp:
                raise ValueError(f"Muse Glimmer 1.5 vision_config.{chave} mismatch: expected {esp}, got {vc.get(chave)!r}")

    novo = json.loads(json.dumps(config))
    if isinstance(novo.get("text_config"), dict):
        novo["text_config"]["max_position_embeddings"] = max(
            int(novo["text_config"].get("max_position_embeddings", CONTEXTO_NATIVO_1M)),
            CONTEXTO_NATIVO_1M,
        )
    else:
        novo["max_position_embeddings"] = max(
            int(novo.get("max_position_embeddings", CONTEXTO_NATIVO_1M)),
            CONTEXTO_NATIVO_1M,
        )
    return novo


def _fp8_e4m3_para_f32_np(bytes_u8: np.ndarray) -> np.ndarray:
    """Decodifica array `uint8` em `FP8 OCP E4M3FN` para `float32` exato em NumPy vetorizado."""
    u = bytes_u8.astype(np.uint32)
    sinal = (u & np.uint32(0x80)) << np.uint32(24)
    exp = (u >> np.uint32(3)) & np.uint32(0x0F)
    man = u & np.uint32(0x07)

    # Normal: exp in 1..15 (exceto exp=15, man=7 = NaN)
    bits_norm = sinal | ((exp + np.uint32(120)) << np.uint32(23)) | (man << np.uint32(20))
    val_norm = bits_norm.view(np.float32)

    # Subnormal: exp == 0 -> (-1)^s * man * 2^-9
    val_sub = man.astype(np.float32) * np.float32(1.0 / 512.0)
    val_sub = np.where((u & np.uint32(0x80)) != 0, -val_sub, val_sub)

    eh_nan = (exp == 15) & (man == 7)
    saida = np.where(exp == 0, val_sub, val_norm)
    if np.any(eh_nan):
        saida = np.where(eh_nan, np.float32(np.nan), saida)
    return saida


def ler_matriz_bf16_streaming_g15(
    fonte: FonteCheckpointGlimmer15,
    catalogo: dict[str, MetaTensorOrigemG15],
    prefixo: str,
    linhas: int,
    colunas: int,
) -> np.ndarray:
    """Lê e reconstrói uma matriz `BF16` (`np.uint16 [linhas, colunas]`) de checkpoint `BF16`, `INT4` ou `NVFP4`.

    @param fonte Fonte local ou HTTP Range.
    @param catalogo Catálogo safetensors indexado.
    @param prefixo Prefixo sem `.weight` (ex.: `"model.language_model.layers.0.self_attn.q_proj"`).
    @param linhas Dimensão `N` esperada.
    @param colunas Dimensão `K` esperada.
    @return np.ndarray Array contíguo `np.uint16 [linhas, colunas]` com os padrões de bits BF16.
    """
    ch_w = f"{prefixo}.weight"
    ch_p = f"{prefixo}.weight_packed"

    if ch_w in catalogo and catalogo[ch_w].dtype == "BF16":
        m = catalogo[ch_w]
        if m.shape != (linhas, colunas) or m.tamanho_bytes != linhas * colunas * 2:
            raise ValueError(f"{ch_w}: expected BF16 shape {(linhas, colunas)}, got {m.shape}")
        bruto = fonte.ler_bytes(m.shard, m.offset_absoluto, m.tamanho_bytes)
        return np.frombuffer(bruto, dtype="<u2").reshape(linhas, colunas).copy()

    if ch_p in catalogo:
        # QAT fractional_q4 (group_size = 256): ((q + offset_f16) * scale_f16) -> BF16
        mp = catalogo[ch_p]
        ms = catalogo[f"{prefixo}.weight_scale"]
        mo = catalogo[f"{prefixo}.weight_offset"]
        ng = colunas // 256
        if mp.shape != (linhas, colunas // 2) or ms.shape != (linhas, ng) or mo.shape != (linhas, ng):
            raise ValueError(f"{prefixo}: unexpected INT4 shapes {mp.shape} / {ms.shape} / {mo.shape}")
        pk = np.frombuffer(fonte.ler_bytes(mp.shard, mp.offset_absoluto, mp.tamanho_bytes), dtype=np.uint8).reshape(
            linhas, colunas // 2
        )
        sc = (
            np.frombuffer(fonte.ler_bytes(ms.shard, ms.offset_absoluto, ms.tamanho_bytes), dtype="<f2")
            .reshape(linhas, ng)
            .astype(np.float32)
        )
        of = (
            np.frombuffer(fonte.ler_bytes(mo.shard, mo.offset_absoluto, mo.tamanho_bytes), dtype="<f2")
            .reshape(linhas, ng)
            .astype(np.float32)
        )
        q = np.empty((linhas, colunas), dtype=np.float32)
        q[:, 0::2] = (pk & np.uint8(0x0F)).astype(np.float32)
        q[:, 1::2] = ((pk >> np.uint8(4)) & np.uint8(0x0F)).astype(np.float32)
        q_grp = q.reshape(linhas, ng, 256)
        deq = (q_grp + of[:, :, None]) * sc[:, :, None]
        return f32_para_bf16_u16(deq.reshape(linhas, colunas))

    if ch_w in catalogo and catalogo[ch_w].dtype == "U8" and f"{prefixo}.weight_scale_2" in catalogo:
        # ModelOpt NVFP4 (group_size = 16, F8_E4M3 block scale * F32 global scale_2)
        mw = catalogo[ch_w]
        ms = catalogo[f"{prefixo}.weight_scale"]
        ms2 = catalogo[f"{prefixo}.weight_scale_2"]
        ng = colunas // 16
        if mw.shape != (linhas, colunas // 2) or ms.shape != (linhas, ng):
            raise ValueError(f"{prefixo}: unexpected NVFP4 shapes {mw.shape} / {ms.shape}")
        pk = np.frombuffer(fonte.ler_bytes(mw.shard, mw.offset_absoluto, mw.tamanho_bytes), dtype=np.uint8).reshape(
            linhas, colunas // 2
        )
        sc_u8 = np.frombuffer(fonte.ler_bytes(ms.shard, ms.offset_absoluto, ms.tamanho_bytes), dtype=np.uint8).reshape(
            linhas, ng
        )
        sc2 = float(np.frombuffer(fonte.ler_bytes(ms2.shard, ms2.offset_absoluto, ms2.tamanho_bytes), dtype="<f4")[0])
        esc = _fp8_e4m3_para_f32_np(sc_u8) * np.float32(sc2)

        n0 = pk & np.uint8(0x0F)
        n1 = (pk >> np.uint8(4)) & np.uint8(0x0F)
        v0 = np.where((n0 & 8) != 0, -E2M1_MODULOS[n0 & 7], E2M1_MODULOS[n0 & 7])
        v1 = np.where((n1 & 8) != 0, -E2M1_MODULOS[n1 & 7], E2M1_MODULOS[n1 & 7])
        mat = np.empty((linhas, colunas), dtype=np.float32)
        mat[:, 0::2] = v0
        mat[:, 1::2] = v1
        deq = mat.reshape(linhas, ng, 16) * esc[:, :, None]
        return f32_para_bf16_u16(deq.reshape(linhas, colunas))

    raise KeyError(f"Required Muse Glimmer 1.5 matrix not found in checkpoint: {prefixo}")


def ler_vetor_bf16_streaming_g15(
    fonte: FonteCheckpointGlimmer15,
    catalogo: dict[str, MetaTensorOrigemG15],
    nome: str,
    tamanho_esperado: int,
) -> np.ndarray:
    """Lê um tensor `BF16` unidimensional/plano exigindo contagem exata de elementos."""
    if nome not in catalogo:
        raise KeyError(f"Required BF16 tensor missing: {nome}")
    m = catalogo[nome]
    if m.dtype != "BF16" or math.prod(m.shape) != tamanho_esperado or m.tamanho_bytes != tamanho_esperado * 2:
        raise ValueError(f"{nome}: expected BF16 with {tamanho_esperado} elements, got {m.dtype} {m.shape}")
    bruto = fonte.ler_bytes(m.shard, m.offset_absoluto, m.tamanho_bytes)
    if np.any((np.frombuffer(bruto, dtype="<u2") & np.uint16(0x7F80)) == np.uint16(0x7F80)):
        raise ValueError(f"{nome}: contains Inf/NaN BF16 values")
    return np.frombuffer(bruto, dtype="<u2").reshape(m.shape).copy()


class _EscritorShardsSafetensorsG15:
    """Gravador streaming multi-shard `.safetensors` com flush imediato em disco e escrita atômica."""

    def __init__(
        self,
        pasta_destino: Path,
        *,
        limite_shard_bytes: int = LIMITE_SHARD_SAIDA_BYTES,
        metadados: dict[str, str] | None = None,
        preservar_em_excecao: bool = False,
    ) -> None:
        self.pasta = pasta_destino
        self.pasta.mkdir(parents=True, exist_ok=True)
        self.limite = max(16 * 1024 * 1024, int(limite_shard_bytes))
        self._metadados: dict[str, str] = dict(metadados) if metadados else {}
        self._preservar_em_excecao = bool(preservar_em_excecao)
        self._caminho_estado_parcial = self.pasta / ".napkin-glimmer15-staging.state.json"
        self._shards_staging: list[tuple[Path, list[str]]] = []
        self._tensores_ja_despejados: set[str] = set()
        self._atual: list[tuple[str, str, tuple[int, ...], bytes]] = []
        self._bytes_atual = 0
        self.total_bytes_dados = 0
        if self._preservar_em_excecao:
            self._carregar_estado_parcial()

    def _carregar_estado_parcial(self) -> None:
        """Restaura shards `.parcial` já concluídos com `fsync` em execução anterior interrompida por rede."""
        if not self._caminho_estado_parcial.is_file():
            return
        try:
            est = json.loads(self._caminho_estado_parcial.read_text(encoding="utf-8"))
            if not isinstance(est, dict) or est.get("metadados") != self._metadados:
                self.limpar_parciais()
                return
            lista = est.get("shards")
            if not isinstance(lista, list):
                self.limpar_parciais()
                return
            restaurados: list[tuple[Path, list[str]]] = []
            tensores_vistos: set[str] = set()
            bytes_acc = 0
            for item in lista:
                if not isinstance(item, dict):
                    return
                arq = self.pasta / str(item.get("arquivo") or "")
                nomes = item.get("nomes")
                tam_esp = int(item.get("bytes_arquivo") or 0)
                bytes_dados = int(item.get("bytes_dados") or 0)
                if (
                    not arq.is_file()
                    or arq.stat().st_size != tam_esp
                    or not isinstance(nomes, list)
                    or not all(isinstance(n, str) for n in nomes)
                ):
                    return
                restaurados.append((arq, list(nomes)))
                tensores_vistos.update(nomes)
                bytes_acc += bytes_dados
            self._shards_staging = restaurados
            self._tensores_ja_despejados = tensores_vistos
            self.total_bytes_dados = bytes_acc
        except Exception:
            return

    def _salvar_estado_parcial(self, registros: list[dict[str, Any]]) -> None:
        """Persiste atomicamente o manifesto dos shards `.parcial` já sincronizados em disco."""
        if not self._preservar_em_excecao:
            return
        corpo = {"metadados": self._metadados, "shards": registros}
        _gravar_bytes_atomico(
            self._caminho_estado_parcial,
            (json.dumps(corpo, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
        )

    def ja_despejado(self, nome: str) -> bool:
        """Informa se `nome` já pertence a um shard `.parcial` validado de tentativa anterior."""
        return nome in self._tensores_ja_despejados

    def __enter__(self) -> "_EscritorShardsSafetensorsG15":
        """Entra no escopo gerenciado de escrita streaming."""
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Remove todos os shards `.parcial` em falha (ou preserva os já concluídos quando `preservar_em_excecao=True`)."""
        if exc_type is not None:
            if self._preservar_em_excecao:
                self._atual.clear()
                self._bytes_atual = 0
            else:
                self.limpar_parciais()

    def limpar_parciais(self) -> None:
        """Apaga do disco todos os arquivos `.parcial` ainda não promovidos e esvazia o buffer em memória."""
        for staging, _ in self._shards_staging:
            staging.unlink(missing_ok=True)
        for orfao in self.pasta.glob(".shard_g15_*.parcial"):
            orfao.unlink(missing_ok=True)
        self._caminho_estado_parcial.unlink(missing_ok=True)
        self._shards_staging.clear()
        self._tensores_ja_despejados.clear()
        self._atual.clear()
        self._bytes_atual = 0

    def _despejar_lote_atual(self) -> None:
        """Grava o shard aberto em arquivo `.staging.parcial` com `fsync` e libera os bytes da RAM imediatamente."""
        if not self._atual:
            return
        idx = len(self._shards_staging) + 1
        staging = self.pasta / f".shard_g15_{idx:05d}.safetensors.parcial"
        cab: dict[str, Any] = {}
        if self._metadados:
            cab["__metadata__"] = dict(self._metadados)
        nomes_lote: list[str] = []
        cursor = 0
        for nome, dtype, shape, dados in self._atual:
            fim = cursor + len(dados)
            cab[nome] = {"dtype": dtype, "shape": list(shape), "data_offsets": [cursor, fim]}
            nomes_lote.append(nome)
            cursor = fim
        cab_bytes = json.dumps(cab, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        pad = (8 - (len(cab_bytes) % 8)) % 8
        if pad:
            cab_bytes += b" " * pad
        try:
            with staging.open("wb") as f:
                f.write(struct.pack("<Q", len(cab_bytes)))
                f.write(cab_bytes)
                for _, _, _, dados in self._atual:
                    f.write(dados)
                f.flush()
                os.fsync(f.fileno())
        except BaseException:
            staging.unlink(missing_ok=True)
            if not self._preservar_em_excecao:
                for ant, _ in self._shards_staging:
                    ant.unlink(missing_ok=True)
            raise
        self._shards_staging.append((staging, nomes_lote))
        self._tensores_ja_despejados.update(nomes_lote)
        if self._preservar_em_excecao:
            regs = []
            for st_arq, st_nomes in self._shards_staging:
                tam_f = st_arq.stat().st_size
                with st_arq.open("rb") as fh_st:
                    tam_c = struct.unpack("<Q", fh_st.read(8))[0]
                regs.append({
                    "arquivo": st_arq.name,
                    "nomes": st_nomes,
                    "bytes_arquivo": tam_f,
                    "bytes_dados": max(0, tam_f - 8 - tam_c),
                })
            self._salvar_estado_parcial(regs)
        self._atual.clear()
        self._bytes_atual = 0

    @staticmethod
    def _reescrever_metadados_shard_streaming(origem: Path, destino_parcial: Path, metadados: dict[str, str]) -> None:
        """Atualiza `__metadata__` copiando os blocos de tensores em fatias de 16 MiB sem carregar o shard na RAM."""
        with origem.open("rb") as fi:
            tam_cab = struct.unpack("<Q", fi.read(8))[0]
            cab = json.loads(fi.read(tam_cab).decode("utf-8"))
            if metadados:
                cab["__metadata__"] = dict(metadados)
            else:
                cab.pop("__metadata__", None)
            cab_bytes = json.dumps(cab, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            pad = (8 - (len(cab_bytes) % 8)) % 8
            if pad:
                cab_bytes += b" " * pad
            with destino_parcial.open("wb") as fo:
                fo.write(struct.pack("<Q", len(cab_bytes)))
                fo.write(cab_bytes)
                while True:
                    bloco = fi.read(16 * 1024 * 1024)
                    if not bloco:
                        break
                    fo.write(bloco)
                fo.flush()
                os.fsync(fo.fileno())

    def adicionar(self, nome: str, dtype: str, shape: tuple[int, ...], dados: bytes) -> None:
        """Enfileira um tensor no shard aberto, despejando o shard anterior para o disco ao atingir `self.limite`."""
        if self._atual and (self._bytes_atual + len(dados) > self.limite):
            self._despejar_lote_atual()
        self._atual.append((nome, dtype, shape, dados))
        self._bytes_atual += len(dados)
        self.total_bytes_dados += len(dados)

    def adicionar_grupo_atomico(self, itens: list[tuple[str, str, tuple[int, ...], bytes]]) -> None:
        """Enfileira um grupo indivisível de tensores (ex.: `.weight` + `.weight_scale`) no mesmo shard `.parcial`."""
        if not itens:
            return
        bytes_grupo = sum(len(dados) for _, _, _, dados in itens)
        if self._atual and (self._bytes_atual + bytes_grupo > self.limite):
            self._despejar_lote_atual()
        for nome, dtype, shape, dados in itens:
            self._atual.append((nome, dtype, shape, dados))
            self._bytes_atual += len(dados)
            self.total_bytes_dados += len(dados)

    def finalizar(self, metadados: dict[str, str] | None = None) -> dict[str, str]:
        """Promove atomicamente todos os shards `.safetensors` e grava `model.safetensors.index.json` quando multi-shard."""
        meta_ef = dict(metadados) if metadados is not None else dict(self._metadados)
        if not self._shards_staging and meta_ef != self._metadados:
            self._metadados = meta_ef
        if self._atual:
            self._despejar_lote_atual()
        total_shards = len(self._shards_staging)
        if total_shards == 0:
            raise RuntimeError("No tensors queued for safetensors output")

        weight_map: dict[str, str] = {}
        try:
            for idx, (staging, nomes_lote) in enumerate(self._shards_staging, start=1):
                nome_arq = (
                    "model.safetensors"
                    if total_shards == 1
                    else f"model-{idx:05d}-of-{total_shards:05d}.safetensors"
                )
                destino = self.pasta / nome_arq
                if meta_ef != self._metadados:
                    reescrito = destino.with_name(destino.name + ".meta.parcial")
                    try:
                        self._reescrever_metadados_shard_streaming(staging, reescrito, meta_ef)
                        staging.unlink(missing_ok=True)
                        os.replace(reescrito, destino)
                    except BaseException:
                        reescrito.unlink(missing_ok=True)
                        raise
                else:
                    os.replace(staging, destino)
                for nome in nomes_lote:
                    weight_map[nome] = nome_arq
        finally:
            for rem, _ in self._shards_staging:
                rem.unlink(missing_ok=True)
            self._caminho_estado_parcial.unlink(missing_ok=True)
            self._shards_staging.clear()
            self._tensores_ja_despejados.clear()

        if total_shards == 1:
            (self.pasta / "model.safetensors.index.json").unlink(missing_ok=True)
        else:
            indice = {
                "metadata": {"total_size": self.total_bytes_dados, **meta_ef},
                "weight_map": weight_map,
            }
            _gravar_bytes_atomico(
                self.pasta / "model.safetensors.index.json",
                (json.dumps(indice, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
            )
        return weight_map


def validar_torre_visao_glimmer15(caminho_shard: Path) -> tuple[bool, str]:
    """Valida em modo somente-leitura o cabeçalho e o tamanho contíguo de `torre_visao.safetensors` (`809` tensores BF16).

    @param caminho_shard Caminho de `torre_visao.safetensors`.
    @return tuple[bool, str] `(True, "")` quando íntegro; `(False, motivo)` em caso de erro.
    """
    caminho = Path(caminho_shard)
    if not caminho.is_file():
        return False, "file not found"
    try:
        tam_total = caminho.stat().st_size
        if tam_total < 16:
            return False, "truncated safetensors file"
        with caminho.open("rb") as f:
            tam_cab = struct.unpack("<Q", f.read(8))[0]
            if tam_cab <= 0 or tam_cab > LIMITE_CABECALHO_BYTES or 8 + tam_cab > tam_total:
                return False, f"invalid header length {tam_cab}"
            cab = json.loads(f.read(tam_cab).decode("utf-8"))
    except Exception as erro:
        return False, f"unreadable safetensors header: {erro}"

    if not isinstance(cab, dict):
        return False, "header root is not a JSON object"
    itens = [(k, v) for k, v in cab.items() if k != "__metadata__"]
    if len(itens) != TENSORES_VISAO_VITG14_ESPERADOS:
        return False, f"expected {TENSORES_VISAO_VITG14_ESPERADOS} vision tensors, found {len(itens)}"

    intervalos: list[tuple[int, int]] = []
    for nome, meta in itens:
        if not eh_tensor_visao_glimmer15(nome):
            return False, f"unexpected non-vision tensor {nome!r}"
        if not isinstance(meta, dict) or meta.get("dtype") != "BF16":
            return False, f"{nome}: expected BF16 dtype"
        shape = meta.get("shape")
        offs = meta.get("data_offsets")
        if not isinstance(shape, list) or not shape or not isinstance(offs, list) or len(offs) != 2:
            return False, f"{nome}: malformed shape/data_offsets"
        ini, fim = int(offs[0]), int(offs[1])
        esp = 2 * math.prod(int(d) for d in shape)
        if fim - ini != esp:
            return False, f"{nome}: byte span {fim - ini} != expected {esp}"
        intervalos.append((ini, fim))

    intervalos.sort()
    cursor = 0
    for ini, fim in intervalos:
        if ini != cursor:
            return False, f"non-contiguous offsets at {ini} (expected {cursor})"
        cursor = fim
    if tam_total != 8 + tam_cab + cursor:
        return False, f"file size {tam_total} != {8 + tam_cab + cursor}"
    return True, ""


def extrair_torre_visao_glimmer15(
    pasta_destino_visao: Path,
    *,
    origem_local: Path | None = None,
    repositorio: str | None = None,
    revisao: str = REVISAO_GLIMMER15_BF16,
    token_hf: str | None = None,
) -> Path:
    """Extrai em streaming todos os `809` tensores `BF16` da torre `ViT-G/14` para `torre_visao.safetensors`.

    @param pasta_destino_visao Diretório onde `torre_visao.safetensors` e `torre_visao.json` serão gravados.
    @param origem_local Pasta local do checkpoint (opcional).
    @param repositorio Repositório Hugging Face (padrão `meta-models/Muse-Glimmer-1.5-30B` quando `origem_local` é `None`).
    @param revisao Revisão/SHA no Hugging Face.
    @param token_hf Token opcional do Hugging Face.
    @return Path Caminho final validado de `torre_visao.safetensors`.
    """
    pasta_visao = Path(pasta_destino_visao)
    shard_final = pasta_visao / NOME_SHARD_VISAO
    ok_existente, _ = validar_torre_visao_glimmer15(shard_final)
    if ok_existente and (pasta_visao / NOME_RECIBO_VISAO).is_file():
        return shard_final

    repo_ef = repositorio if (origem_local is None and repositorio is not None) else (
        REPOSITORIO_GLIMMER15_BF16 if origem_local is None else None
    )
    fonte = FonteCheckpointGlimmer15(
        pasta_local=origem_local, repositorio=repo_ef, revisao=revisao, token_hf=token_hf
    )
    validar_config_glimmer15(fonte.ler_json("config.json"), exigir_visao=True)
    catalogo = fonte.indexar_safetensors()

    tensores_visao = sorted(
        (m for nome, m in catalogo.items() if eh_tensor_visao_glimmer15(nome)),
        key=lambda x: x.nome,
    )
    if len(tensores_visao) != TENSORES_VISAO_VITG14_ESPERADOS:
        raise ValueError(
            f"Expected {TENSORES_VISAO_VITG14_ESPERADOS} ViT-G/14 vision tensors, found {len(tensores_visao)}"
        )
    for m in tensores_visao:
        if m.dtype != "BF16":
            raise ValueError(f"Vision tensor {m.nome} must be BF16, got {m.dtype}")

    with _trava_diretorio(pasta_visao, "torre-visao-glimmer15.lock"):
        cab: dict[str, Any] = {
            "__metadata__": {
                "format": "pt",
                "extractor": VERSAO_CONVERSOR_GLIMMER15,
                "vision_architecture": "MuseGlimmerVisionTower_ViT_G14_50L",
            }
        }
        cursor = 0
        for m in tensores_visao:
            cab[m.nome] = {
                "dtype": "BF16",
                "shape": list(m.shape),
                "data_offsets": [cursor, cursor + m.tamanho_bytes],
            }
            cursor += m.tamanho_bytes
        cab_bytes = json.dumps(cab, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        pad = (8 - (len(cab_bytes) % 8)) % 8
        if pad:
            cab_bytes += b" " * pad

        parcial = shard_final.with_name(shard_final.name + ".parcial")
        sha = hashlib.sha256()
        try:
            with parcial.open("wb") as f:
                pre8 = struct.pack("<Q", len(cab_bytes))
                f.write(pre8)
                sha.update(pre8)
                f.write(cab_bytes)
                sha.update(cab_bytes)
                for m in tensores_visao:
                    dados = fonte.ler_bytes(m.shard, m.offset_absoluto, m.tamanho_bytes)
                    f.write(dados)
                    sha.update(dados)
                f.flush()
                os.fsync(f.fileno())
            os.replace(parcial, shard_final)
        except BaseException:
            parcial.unlink(missing_ok=True)
            raise

        ok, motivo = validar_torre_visao_glimmer15(shard_final)
        if not ok:
            raise RuntimeError(f"Extracted ViT-G/14 vision shard failed validation: {motivo}")

        recibo = {
            "formato": "vit_g14",
            "extrator": VERSAO_CONVERSOR_GLIMMER15,
            "tensores": len(tensores_visao),
            "bytes_arquivo": shard_final.stat().st_size,
            "sha256": sha.hexdigest(),
            "repositorio": repo_ef or str(origem_local),
            "revisao": revisao,
        }
        _gravar_bytes_atomico(
            pasta_visao / NOME_RECIBO_VISAO,
            (json.dumps(recibo, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
        )
    return shard_final


def extrair_drafter_dflash2_glimmer15(
    pasta_destino_df2: Path,
    *,
    origem_local: Path | None = None,
    repositorio: str | None = None,
    revisao: str = REVISAO_GLIMMER15_DRAFTER_BF16,
    token_hf: str | None = None,
) -> Path:
    """Baixa/converte em streaming e valida o proponente oficial `DFlash2DraftModel` (`block_size = 16`, `5` camadas).

    @param pasta_destino_df2 Pasta de saída (`dflash2/`) onde `config.json` e `model.safetensors` serão gravados.
    @param origem_local Pasta local do drafter (`BF16`, `INT4` ou `NVFP4`, opcional).
    @param repositorio Repositório Hugging Face (padrão `meta-models/Muse-Glimmer-1.5-30B-assistant`).
    @param revisao Revisão/SHA no Hugging Face.
    @param token_hf Token opcional do Hugging Face.
    @return Path Caminho final de `model.safetensors` do drafter.
    """
    pasta_df2 = Path(pasta_destino_df2)
    repo_ef = repositorio if (origem_local is None and repositorio is not None) else (
        REPOSITORIO_GLIMMER15_DRAFTER_BF16 if origem_local is None else None
    )
    fonte = FonteCheckpointGlimmer15(
        pasta_local=origem_local, repositorio=repo_ef, revisao=revisao, token_hf=token_hf
    )
    cfg = fonte.ler_json("config.json")
    dfc = cfg.get("dflash_config") or {}
    if (
        cfg.get("hidden_size") != OCULTO_TEXTO
        or cfg.get("intermediate_size") != INTERMEDIARIO_TEXTO
        or cfg.get("num_hidden_layers") != DF2_CAMADAS
        or dfc.get("block_size") != DF2_BLOCO_T
        or dfc.get("mask_token_id") != DF2_MASK_TOKEN_ID
        or list(dfc.get("target_layer_ids") or []) != DF2_TARGET_LAYERS
    ):
        raise ValueError("DFlash2DraftModel config.json does not match Muse Glimmer 1.5 T=16 contract")

    cat = fonte.indexar_safetensors()
    with _trava_diretorio(pasta_df2, "dflash2-glimmer15.lock"), _EscritorShardsSafetensorsG15(
        pasta_df2, limite_shard_bytes=16 * (1024**3), metadados={"format": "pt", "converter": VERSAO_CONVERSOR_GLIMMER15}
    ) as esc:

        def add_bf16(chave: str, shape: tuple[int, ...], arr_u16: np.ndarray) -> None:
            esc.adicionar(chave, "BF16", shape, np.ascontiguousarray(arr_u16, dtype="<u2").tobytes())

        add_bf16(
            "fc.weight",
            (OCULTO_TEXTO, 5 * OCULTO_TEXTO),
            ler_matriz_bf16_streaming_g15(fonte, cat, "fc", OCULTO_TEXTO, 5 * OCULTO_TEXTO),
        )
        add_bf16("hidden_norm.weight", (OCULTO_TEXTO,), ler_vetor_bf16_streaming_g15(fonte, cat, "hidden_norm.weight", OCULTO_TEXTO))
        add_bf16("norm.weight", (OCULTO_TEXTO,), ler_vetor_bf16_streaming_g15(fonte, cat, "norm.weight", OCULTO_TEXTO))
        add_bf16(
            "candidate_selector.hidden_projection.weight",
            (256, OCULTO_TEXTO),
            ler_matriz_bf16_streaming_g15(fonte, cat, "candidate_selector.hidden_projection", 256, OCULTO_TEXTO),
        )
        add_bf16(
            "candidate_selector.predecessor_codebook",
            (VOCABULARIO, 256),
            ler_vetor_bf16_streaming_g15(fonte, cat, "candidate_selector.predecessor_codebook", VOCABULARIO * 256),
        )
        add_bf16(
            "candidate_selector.successor_codebook",
            (VOCABULARIO, 256),
            ler_vetor_bf16_streaming_g15(fonte, cat, "candidate_selector.successor_codebook", VOCABULARIO * 256),
        )

        for c in range(DF2_CAMADAS):
            p = f"layers.{c}."
            add_bf16(f"{p}input_layernorm.weight", (OCULTO_TEXTO,), ler_vetor_bf16_streaming_g15(fonte, cat, f"{p}input_layernorm.weight", OCULTO_TEXTO))
            add_bf16(f"{p}post_attention_layernorm.weight", (OCULTO_TEXTO,), ler_vetor_bf16_streaming_g15(fonte, cat, f"{p}post_attention_layernorm.weight", OCULTO_TEXTO))
            add_bf16(f"{p}attention_conv.base_kernel", (2, 2, OCULTO_TEXTO), ler_vetor_bf16_streaming_g15(fonte, cat, f"{p}attention_conv.base_kernel", 4 * OCULTO_TEXTO))
            add_bf16(f"{p}attention_conv.kernel_projection.weight", (1664, OCULTO_TEXTO), ler_matriz_bf16_streaming_g15(fonte, cat, f"{p}attention_conv.kernel_projection", 1664, OCULTO_TEXTO))
            add_bf16(f"{p}mlp_conv.base_kernel", (2, 2, OCULTO_TEXTO), ler_vetor_bf16_streaming_g15(fonte, cat, f"{p}mlp_conv.base_kernel", 4 * OCULTO_TEXTO))
            add_bf16(f"{p}mlp_conv.kernel_projection.weight", (1664, OCULTO_TEXTO), ler_matriz_bf16_streaming_g15(fonte, cat, f"{p}mlp_conv.kernel_projection", 1664, OCULTO_TEXTO))
            add_bf16(f"{p}self_attn.q_proj.weight", (4096, OCULTO_TEXTO), ler_matriz_bf16_streaming_g15(fonte, cat, f"{p}self_attn.q_proj", 4096, OCULTO_TEXTO))
            add_bf16(f"{p}self_attn.k_proj.weight", (1024, OCULTO_TEXTO), ler_matriz_bf16_streaming_g15(fonte, cat, f"{p}self_attn.k_proj", 1024, OCULTO_TEXTO))
            add_bf16(f"{p}self_attn.v_proj.weight", (1024, OCULTO_TEXTO), ler_matriz_bf16_streaming_g15(fonte, cat, f"{p}self_attn.v_proj", 1024, OCULTO_TEXTO))
            add_bf16(f"{p}self_attn.o_proj.weight", (OCULTO_TEXTO, 4096), ler_matriz_bf16_streaming_g15(fonte, cat, f"{p}self_attn.o_proj", OCULTO_TEXTO, 4096))
            add_bf16(f"{p}self_attn.q_norm.weight", (128,), ler_vetor_bf16_streaming_g15(fonte, cat, f"{p}self_attn.q_norm.weight", 128))
            add_bf16(f"{p}self_attn.k_norm.weight", (128,), ler_vetor_bf16_streaming_g15(fonte, cat, f"{p}self_attn.k_norm.weight", 128))
            add_bf16(f"{p}mlp.gate_proj.weight", (INTERMEDIARIO_TEXTO, OCULTO_TEXTO), ler_matriz_bf16_streaming_g15(fonte, cat, f"{p}mlp.gate_proj", INTERMEDIARIO_TEXTO, OCULTO_TEXTO))
            add_bf16(f"{p}mlp.up_proj.weight", (INTERMEDIARIO_TEXTO, OCULTO_TEXTO), ler_matriz_bf16_streaming_g15(fonte, cat, f"{p}mlp.up_proj", INTERMEDIARIO_TEXTO, OCULTO_TEXTO))
            add_bf16(f"{p}mlp.down_proj.weight", (OCULTO_TEXTO, INTERMEDIARIO_TEXTO), ler_matriz_bf16_streaming_g15(fonte, cat, f"{p}mlp.down_proj", OCULTO_TEXTO, INTERMEDIARIO_TEXTO))

        wm = esc.finalizar({"format": "pt", "converter": VERSAO_CONVERSOR_GLIMMER15})
        if len(wm) != TENSORES_DF2_BF16_ESPERADOS:
            raise RuntimeError(f"Expected {TENSORES_DF2_BF16_ESPERADOS} DFlash2 tensors, wrote {len(wm)}")
        _gravar_bytes_atomico(
            pasta_df2 / "config.json",
            (json.dumps(cfg, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
        )
    return pasta_df2 / "model.safetensors"


def converter_glimmer15(
    pasta_destino: Path,
    *,
    origem_local: Path | None = None,
    repositorio: str | None = None,
    revisao: str = REVISAO_GLIMMER15_BF16,
    modo_saida: str = "mxfp4",
    extrair_visao: bool = True,
    origem_drafter_local: Path | None = None,
    repositorio_drafter: str | None = None,
    revisao_drafter: str = REVISAO_GLIMMER15_DRAFTER_BF16,
    token_hf: str | None = None,
    limite_shard_bytes: int = LIMITE_SHARD_SAIDA_BYTES,
) -> dict[str, Any]:
    """Converte em streaming o checkpoint oficial do Muse Glimmer 1.5 (`30B`) para a pasta de pesos do NAPKIN.

    @param pasta_destino Diretório final dos pesos (`weights/muse-glimmer-1.5`).
    @param origem_local Diretório local de origem (`BF16`, `INT4` ou `NVFP4`), ou `None` para streaming HTTP Range.
    @param repositorio Repositório Hugging Face quando `origem_local is None`.
    @param revisao Revisão/SHA do tronco.
    @param modo_saida `"mxfp4"` (quantiza as 52 camadas fundidas para OCP MXFP4 MSE, compatível com `--fast` e Normal)
           ou `"bf16"` (preserva as 52 camadas fundidas em BF16 para `Int8-6b-Patch` `0 ULP`).
    @param extrair_visao Quando verdadeiro, extrai `vision/torre_visao.safetensors` (`809` tensores BF16) se presente.
    @param origem_drafter_local Pasta local opcional do drafter `DFlash2DraftModel`.
    @param repositorio_drafter Repositório HF opcional do drafter `DFlash2DraftModel`.
    @param revisao_drafter Revisão/SHA do drafter.
    @param token_hf Token opcional do Hugging Face.
    @param limite_shard_bytes Tamanho máximo por shard `.safetensors` gerado.
    @return dict[str, Any] Recibo completo gravado em `napkin-glimmer15-receipt.json`.
    """
    if modo_saida not in ("mxfp4", "bf16"):
        raise ValueError(f"modo_saida must be 'mxfp4' or 'bf16', got {modo_saida!r}")

    destino = Path(pasta_destino)
    repo_ef = repositorio if (origem_local is None and repositorio is not None) else (
        REPOSITORIO_GLIMMER15_BF16 if origem_local is None else None
    )
    fonte = FonteCheckpointGlimmer15(
        pasta_local=origem_local, repositorio=repo_ef, revisao=revisao, token_hf=token_hf
    )
    cfg_norm = validar_config_glimmer15(fonte.ler_json("config.json"), exigir_visao=False)
    cat = fonte.indexar_safetensors()

    tem_visao_na_fonte = False
    for nome in cat:
        grupo, _ = classificar_tensor_glimmer15(nome)
        if grupo == "visao":
            tem_visao_na_fonte = True

    origem_id_meta = (
        str(repo_ef)
        if repo_ef is not None
        else (str(Path(origem_local).resolve()) if origem_local is not None else "")
    )
    meta_out = {
        "format": "pt",
        "converter": VERSAO_CONVERSOR_GLIMMER15,
        "output_mode": modo_saida,
        "source": origem_id_meta,
        "revision": str(revisao if repo_ef is not None else ""),
    }
    with _trava_diretorio(destino), _EscritorShardsSafetensorsG15(
        destino,
        limite_shard_bytes=limite_shard_bytes,
        metadados=meta_out,
        preservar_em_excecao=(origem_local is None),
    ) as esc:

        def gravar_bf16(chave: str, arr_u16: np.ndarray) -> None:
            esc.adicionar(chave, "BF16", tuple(int(d) for d in arr_u16.shape), np.ascontiguousarray(arr_u16, dtype="<u2").tobytes())

        def gravar_projecao(prefixo_saida: str, mat_u16: np.ndarray) -> None:
            if modo_saida == "bf16":
                gravar_bf16(f"{prefixo_saida}.weight", mat_u16)
            else:
                u4, e8 = quantizar_mxfp4_bf16_mse(mat_u16)
                esc.adicionar_grupo_atomico([
                    (f"{prefixo_saida}.weight", "U8", tuple(int(d) for d in u4.shape), np.ascontiguousarray(u4).tobytes()),
                    (f"{prefixo_saida}.weight_scale", "U8", tuple(int(d) for d in e8.shape), np.ascontiguousarray(e8).tobytes()),
                ])

        def chave_proj_pronta(prefixo_saida: str) -> bool:
            if modo_saida == "bf16":
                return esc.ja_despejado(f"{prefixo_saida}.weight")
            return esc.ja_despejado(f"{prefixo_saida}.weight") and esc.ja_despejado(f"{prefixo_saida}.weight_scale")

        # 1) Globais sempre preservados em BF16 sem perda (quantizados em Int8-6b-Patch 0 ULP pelo residente!)
        if not esc.ja_despejado("model.language_model.norm.weight"):
            gravar_bf16(
                "model.language_model.norm.weight",
                ler_vetor_bf16_streaming_g15(fonte, cat, "model.language_model.norm.weight", OCULTO_TEXTO),
            )
        if not esc.ja_despejado("model.language_model.embed_tokens.weight"):
            gravar_bf16(
                "model.language_model.embed_tokens.weight",
                ler_matriz_bf16_streaming_g15(fonte, cat, "model.language_model.embed_tokens", VOCABULARIO, OCULTO_TEXTO),
            )
        if not esc.ja_despejado("lm_head.weight"):
            gravar_bf16(
                "lm_head.weight",
                ler_matriz_bf16_streaming_g15(fonte, cat, "lm_head", VOCABULARIO, OCULTO_TEXTO),
            )

        # 2) 52 camadas híbridas convertidas uma por vez em streaming (memória constante < 1,2 GiB!)
        for c in range(CAMADAS_TEXTO):
            p = f"model.language_model.layers.{c}."
            for nm in (
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
            ):
                if not esc.ja_despejado(f"{p}{nm}"):
                    gravar_bf16(f"{p}{nm}", ler_vetor_bf16_streaming_g15(fonte, cat, f"{p}{nm}", OCULTO_TEXTO))

            if not chave_proj_pronta(f"{p}self_attn.qkv_gate_proj"):
                q = ler_matriz_bf16_streaming_g15(fonte, cat, f"{p}self_attn.q_proj", 4096, OCULTO_TEXTO)
                g = ler_matriz_bf16_streaming_g15(fonte, cat, f"{p}self_attn.gate_proj", 4096, OCULTO_TEXTO)
                k = ler_matriz_bf16_streaming_g15(fonte, cat, f"{p}self_attn.k_proj", 256, OCULTO_TEXTO)
                v = ler_matriz_bf16_streaming_g15(fonte, cat, f"{p}self_attn.v_proj", 256, OCULTO_TEXTO)
                qkvg = np.concatenate((q, g, k, v), axis=0)
                del q, g, k, v
                gravar_projecao(f"{p}self_attn.qkv_gate_proj", qkvg)
                del qkvg

            if not chave_proj_pronta(f"{p}self_attn.o_proj"):
                o = ler_matriz_bf16_streaming_g15(fonte, cat, f"{p}self_attn.o_proj", OCULTO_TEXTO, 4096)
                gravar_projecao(f"{p}self_attn.o_proj", o)
                del o

            if not chave_proj_pronta(f"{p}mlp.gate_up_proj"):
                ga = ler_matriz_bf16_streaming_g15(fonte, cat, f"{p}mlp.gate_proj", INTERMEDIARIO_TEXTO, OCULTO_TEXTO)
                up = ler_matriz_bf16_streaming_g15(fonte, cat, f"{p}mlp.up_proj", INTERMEDIARIO_TEXTO, OCULTO_TEXTO)
                gu = np.concatenate((ga, up), axis=0)
                del ga, up
                gravar_projecao(f"{p}mlp.gate_up_proj", gu)
                del gu

            if not chave_proj_pronta(f"{p}mlp.down_proj"):
                dn = ler_matriz_bf16_streaming_g15(fonte, cat, f"{p}mlp.down_proj", OCULTO_TEXTO, INTERMEDIARIO_TEXTO)
                gravar_projecao(f"{p}mlp.down_proj", dn)
                del dn

        wm = esc.finalizar(meta_out)
        _gravar_bytes_atomico(
            destino / "config.json",
            (json.dumps(cfg_norm, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
        )

        # `tokenizer.json` é obrigatório para servir o modelo: qualquer falha (404, 5xx, timeout) aborta fail-loud.
        _gravar_bytes_atomico(destino / "tokenizer.json", fonte.ler_bytes("tokenizer.json"))

        for arq_aux in ("tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
            dados_aux = fonte.tentar_ler_opcional(arq_aux)
            if dados_aux is not None:
                _gravar_bytes_atomico(destino / arq_aux, dados_aux)

        caminho_visao_gerado: str | None = None
        if extrair_visao and tem_visao_na_fonte:
            sh_vis = extrair_torre_visao_glimmer15(
                destino / "vision",
                origem_local=origem_local,
                repositorio=repo_ef,
                revisao=revisao,
                token_hf=token_hf,
            )
            caminho_visao_gerado = str(sh_vis.relative_to(destino).as_posix())

        caminho_df2_gerado: str | None = None
        if origem_drafter_local is not None or repositorio_drafter is not None:
            sh_df2 = extrair_drafter_dflash2_glimmer15(
                destino / "dflash2",
                origem_local=origem_drafter_local,
                repositorio=repositorio_drafter,
                revisao=revisao_drafter,
                token_hf=token_hf,
            )
            caminho_df2_gerado = str(sh_df2.relative_to(destino).as_posix())

        recibo = {
            "versao_conversor": VERSAO_CONVERSOR_GLIMMER15,
            "modelo": "muse-glimmer-1.5",
            "modo_saida": modo_saida,
            "contexto_max_nativo": CONTEXTO_NATIVO_1M,
            "tensores_texto_gravados": len(wm),
            "bytes_dados_texto": esc.total_bytes_dados,
            "visao": caminho_visao_gerado,
            "dflash2": caminho_df2_gerado,
            "origem": repo_ef or str(origem_local),
            "revisao": revisao,
        }
        _gravar_bytes_atomico(
            destino / NOME_RECIBO_CONVERSAO,
            (json.dumps(recibo, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
        )
        return recibo
