"""Tensores da origem do `napkin import` e a leitura deles em qualquer formato, linha a linha.

Responsabilidades:
- Ler cabeçalhos safetensors e GGUF de uma fonte, sem baixar os pesos;
- Decodificar uma faixa de linhas de um tensor: BF16 exato em `uint16`, os demais em `float32`.

@package napkin.converters.tensores
@llmdoc Um tensor é visto como matriz `[linhas, colunas]`, com `colunas` na última dimensão: os formatos de bloco do GGUF
        nunca atravessam uma linha, então qualquer faixa de linhas se lê sozinha. A desquantização é a do pacote `gguf`, do
        llama.cpp.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

import numpy as np

from .conversor_qwen4 import TAMANHO_DTYPE, ler_cabecalho
from .quantizacao_mx import bf16_para_f32

LIMITE_CABECALHO_GGUF = 512 * 1024**2
FORMATOS_SEM_PERDA = ("BF16", "F16", "F32", "F64", "Q8_0", "F8_E4M3", "MXFP4", "MLX8", "U8", "I8", "I32", "I64")
"""Formatos que chegam ao do motor sem perda relevante além da do próprio motor."""
FORMATOS_NGRAM = ("BF16", "F16", "F32", "F64", "Q8_0", "F8_E4M3", "MLX8")
"""Formatos em que a tabela n-gram da origem serve: 8 bits ou mais, como a do motor."""
FORMATOS_COM_AVISO = ("Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q4_K", "Q5_K", "Q6_K", "IQ4_NL", "IQ4_XS", "NVFP4", "INT4",
                      "MLX4", "MLX5", "MLX6")
"""Formatos de 4 a 6 bits: a perda deles se soma à do MXFP4."""
_SIMPLES_GGUF = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


@dataclass(frozen=True)
class Bruto:
    """Tensor de uma fonte: onde está e em que formato."""

    fonte: object
    arquivo: str
    inicio: int
    nome: str
    tipo: str
    forma: tuple[int, ...]
    formato: str | None = None
    """Formato em que a origem guarda os pesos, quando não é `tipo`: o de um tensor calculado."""

    @property
    def colunas(self) -> int:
        """Elementos por linha. @return int Última dimensão."""
        return self.forma[-1] if self.forma else 1

    @property
    def linhas(self) -> int:
        """Linhas da matriz. @return int Produto das outras dimensões."""
        return math.prod(self.forma[:-1])

    @property
    def bytes_linha(self) -> int:
        """Bytes de uma linha no arquivo. @return int Conforme o formato."""
        if self.tipo in TAMANHO_DTYPE:
            return self.colunas * TAMANHO_DTYPE[self.tipo]
        elementos, tamanho = _bloco_gguf(self.tipo)
        if self.colunas % elementos:
            raise ValueError(f"{self.nome}: {self.colunas} columns do not fit {self.tipo} blocks")
        return self.colunas // elementos * tamanho


def _gguf():
    """Pacote `gguf`.

    @return module O pacote.
    @throws RuntimeError Pacote não instalado.
    """
    try:
        import gguf
        import gguf.quants  # noqa: F401
    except ModuleNotFoundError as erro:
        raise RuntimeError(f"missing dependency {erro.name!r}, needed to read GGUF files: run the installer of NAPKIN "
                           "again") from None
    return gguf


def _bloco_gguf(tipo: str) -> tuple[int, int]:
    """Tamanho do bloco de um formato do GGUF.

    @param tipo Nome do formato.
    @return tuple[int, int] `(elementos, bytes)`.
    """
    gguf = _gguf()
    return gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[tipo]]


def decodificar(bruto: Bruto, dados: bytes, linhas: int) -> np.ndarray:
    """Decodifica linhas inteiras de um tensor.

    @param bruto Tensor.
    @param dados Bytes das linhas.
    @param linhas Quantidade de linhas.
    @return np.ndarray `[linhas, colunas]`: `uint16` com os bits de um BF16, `float32` dos outros formatos.
    @throws ValueError Formato que não é de pesos.
    """
    forma = (linhas, bruto.colunas)
    if bruto.tipo == "BF16":
        return np.frombuffer(dados, "<u2").reshape(forma)
    diretos = {"F16": "<f2", "F32": "<f4", "F64": "<f8"}
    if bruto.tipo in diretos:
        return np.frombuffer(dados, diretos[bruto.tipo]).astype(np.float32).reshape(forma)
    if bruto.tipo in TAMANHO_DTYPE:
        raise ValueError(f"{bruto.nome} is {bruto.tipo}, which is not a weight format this import knows")
    gguf = _gguf()
    blocos = np.frombuffer(dados, np.uint8).reshape(linhas, bruto.bytes_linha)
    return gguf.quants.dequantize(blocos, gguf.GGMLQuantizationType[bruto.tipo]).astype(np.float32).reshape(forma)


def como_f32(valores: np.ndarray) -> np.ndarray:
    """Valores de `decodificar` em `float32`.

    @param valores Saída de `decodificar`.
    @return np.ndarray `float32` com a mesma forma.
    """
    return bf16_para_f32(valores) if valores.dtype == np.uint16 else valores


def tensores_safetensors(fonte, arquivos: list[str], mapa: dict[str, str] | None = None) -> dict[str, Bruto]:
    """Lê os cabeçalhos de arquivos safetensors.

    @param fonte Fonte dos arquivos.
    @param arquivos Caminhos dos `.safetensors`.
    @param mapa Arquivo de cada tensor no índice; decide entre dois arquivos com o mesmo nome de tensor.
    @return dict[str, Bruto] Tensores por nome.
    @throws ValueError Cabeçalho inválido ou nome repetido.
    """
    from concurrent.futures import ThreadPoolExecutor
    brutos: dict[str, Bruto] = {}
    with ThreadPoolExecutor(8) as grupo:
        for arquivo, (_, tensores, fim) in zip(arquivos, grupo.map(lambda a: ler_cabecalho(fonte, a), arquivos)):
            if fim > fonte.arquivos[arquivo].tamanho:
                raise ValueError(f"{arquivo} is truncated: it has {fonte.arquivos[arquivo].tamanho} of {fim} bytes")
            for t in tensores:
                if mapa and mapa.get(t.nome, t.arquivo) != t.arquivo:
                    continue
                if t.nome in brutos:
                    raise ValueError(f"tensor {t.nome} appears in two files")
                brutos[t.nome] = Bruto(fonte, t.arquivo, t.inicio, t.nome, t.dtype, t.forma)
    return brutos


def ler_gguf(fonte, arquivo: str) -> tuple[dict, dict[str, Bruto]]:
    """Lê o cabeçalho de um arquivo GGUF, recusando com mensagem o que vier malformado.

    @param fonte Fonte do arquivo. @param arquivo Caminho do `.gguf`.
    @return tuple[dict, dict[str, Bruto]] O de `_ler_gguf`.
    @throws ValueError Arquivo que não é GGUF, truncado, malformado ou com um formato desconhecido.
    """
    try:
        return _ler_gguf(fonte, arquivo)
    except (struct.error, OverflowError, TypeError, KeyError, RecursionError, MemoryError):
        raise ValueError(f"{arquivo} is truncated or has an invalid GGUF header") from None


def _ler_gguf(fonte, arquivo: str) -> tuple[dict, dict[str, Bruto]]:
    """Lê o cabeçalho de um arquivo GGUF.

    @param fonte Fonte do arquivo.
    @param arquivo Caminho do `.gguf`.
    @return tuple[dict, dict[str, Bruto]] Metadados e tensores por nome, com a forma na ordem do safetensors.
    @throws ValueError Arquivo que não é GGUF, truncado ou com um formato desconhecido.
    @llmdoc Lê em pedaços de 8 MiB até o fim do cabeçalho, que traz o vocabulário inteiro. Dimensões finais iguais a 1, que
            alguns conversores acrescentam, saem da forma.
    """
    gguf = _gguf()
    total = fonte.arquivos[arquivo].tamanho
    dados, posicao = bytearray(), 0

    def pegar(quantidade: int) -> bytes:
        nonlocal posicao
        if posicao + quantidade > min(total, LIMITE_CABECALHO_GGUF):
            raise ValueError(f"{arquivo} is truncated or has an invalid GGUF header")
        while len(dados) < posicao + quantidade:
            pedaco = min(8 << 20, total - len(dados))
            dados.extend(fonte.ler(arquivo, len(dados), pedaco))
        posicao += quantidade
        return bytes(dados[posicao - quantidade:posicao])

    def numero(formato: str):
        return struct.unpack("<" + formato, pegar(struct.calcsize(formato)))[0]

    def texto() -> str:
        return pegar(numero("Q")).decode("utf-8", "replace")

    def valor(tipo: int):
        if tipo == 8:
            return texto()
        if tipo == 9:
            interno, quantidade = numero("I"), numero("Q")
            if interno in _SIMPLES_GGUF:
                formato = f"{quantidade}{_SIMPLES_GGUF[interno]}"
                return list(struct.unpack("<" + formato, pegar(struct.calcsize("<" + formato))))
            return [valor(interno) for _ in range(quantidade)]
        if tipo not in _SIMPLES_GGUF:
            raise ValueError(f"{arquivo} has metadata of unknown type {tipo}")
        return numero(_SIMPLES_GGUF[tipo])

    if pegar(4) != b"GGUF":
        raise ValueError(f"{arquivo} is not a GGUF file")
    versao = numero("I")
    if versao not in (2, 3):
        raise ValueError(f"{arquivo} is GGUF version {versao}; versions 2 and 3 are supported")
    quantos_tensores, quantas_chaves = numero("Q"), numero("Q")
    metadados = {}
    for _ in range(quantas_chaves):
        chave = texto()
        metadados[chave] = valor(numero("I"))
    crus = []
    for _ in range(quantos_tensores):
        nome = texto()
        dimensoes = [numero("Q") for _ in range(numero("I"))]
        crus.append((nome, dimensoes, numero("I"), numero("Q")))
    alinhamento = metadados.get("general.alignment", 32)
    if not isinstance(alinhamento, int) or alinhamento < 1:
        raise ValueError(f"{arquivo} has an invalid alignment: {alinhamento!r}")
    base = -(-posicao // alinhamento) * alinhamento
    nomes = {t.value: t.name for t in gguf.GGMLQuantizationType}
    brutos: dict[str, Bruto] = {}
    for nome, dimensoes, tipo, deslocamento in crus:
        if tipo not in nomes:
            raise ValueError(f"{nome} uses GGUF format {tipo}, which this version does not know")
        while len(dimensoes) > 1 and dimensoes[-1] == 1:
            dimensoes.pop()
        bruto = Bruto(fonte, arquivo, base + deslocamento, nome, nomes[tipo], tuple(reversed(dimensoes)))
        if bruto.inicio + bruto.linhas * bruto.bytes_linha > total:
            raise ValueError(f"{arquivo} is truncated: {nome} ends past the file")
        brutos[nome] = bruto
    return metadados, brutos
