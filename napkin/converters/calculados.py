"""Tensores que a origem guarda em partes, vistos como um tensor `F32` só: NVFP4, FP8 com escala, INT4, AWQ, MLX e LoRA.

Responsabilidades:
- Reconhecer pelos nomes, tipos e formas as partes de cada peso quantizado e juntá-las num tensor;
- Calcular só as linhas pedidas, lendo da origem só os bytes delas;
- Somar um LoRA aos pesos oficiais.

@package napkin.converters.calculados
@llmdoc O resto do conversor não distingue um tensor calculado de um lido: `FonteCalculada` responde a `ler` com os valores já
        em `float32`, em arquivos virtuais na mesma ordem dos da origem, para as leituras continuarem contíguas.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

from .fontes import Arquivo
from .tensores import Bruto, como_f32, decodificar

FOLGA_LEITURA = 1024**2
"""Maior buraco entre duas partes lidas de uma vez."""
LEITURA_LORA = 16 * 1024**2
"""Bytes de cada leitura do arquivo do LoRA, que é lido inteiro."""
VALORES_FP4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)
"""Valor de cada código FP4 E2M1."""
ORDEM_AWQ = (0, 2, 4, 6, 1, 3, 5, 7)
"""Coluna, dentro de cada oito, do nibble `i` de um inteiro empacotado pelo AutoAWQ (`gemm`) e pelo Quark (`reorder`)."""
SEM_USO = re.compile(r"\.(input_scale|input_global_scale|output_scale|weight_shape)$")
"""Escalas das ativações e formas: não fazem parte do peso."""
RE_QK_VISAO = re.compile(r"^vision_tower\.transformer\.layers\.\d+\.attention\.[qk]_proj\.weight$")
"""Q e K da torre de visão do Mistral, nos nomes do Hugging Face."""
RE_LORA = re.compile(r"^(?:base_model\.model\.)?(.+?)\.lora_([AB])(?:\.default)?\.weight$")


def _valores_fp8() -> np.ndarray:
    """Valor de cada código FP8 E4M3. @return np.ndarray 256 valores `float32`, com NaN nos dois códigos reservados."""
    codigos = np.arange(256)
    expoente, fracao = (codigos >> 3) & 15, codigos & 7
    valores = np.where(expoente == 0, fracao / 8 * 2.0**-6, (1 + fracao / 8) * 2.0 ** (expoente - 7.0))
    valores[(codigos & 127) == 127] = np.nan
    return np.where(codigos & 128, -valores, valores).astype(np.float32)


VALORES_FP8 = _valores_fp8()


@dataclass(frozen=True)
class Parte:
    """Tensor da origem que entra na conta. `razao` diz quantas linhas do resultado cada linha dele atende; 0 lê sempre tudo."""

    bruto: Bruto
    razao: int = 1

    def linhas(self, a: int, z: int) -> tuple[int, int]:
        """Linhas necessárias. @param a Primeira linha do resultado. @param z Linha final. @return tuple[int, int] Faixa na parte."""
        return (a // self.razao, -(-z // self.razao)) if self.razao else (0, self.bruto.linhas)


@dataclass(frozen=True)
class Calculo:
    """Conta de um tensor: as partes, a forma e o formato original, e a função `(a, z, dados das partes) -> float32`."""

    forma: tuple[int, ...]
    formato: str
    partes: tuple[Parte, ...]
    calcular: Callable[[int, int, list[np.ndarray]], np.ndarray]


class FonteCalculada:
    """Fonte de tensores calculados sobre outra fonte."""

    def __init__(self, fonte, calculos: dict[str, Calculo]) -> None:
        """Dá a cada tensor um lugar num arquivo virtual, na ordem em que as partes estão na origem.

        @param fonte Fonte das partes. @param calculos Conta de cada tensor, por nome.
        @return None
        """
        self.fonte, self.rotulo = fonte, fonte.rotulo + "|computed"
        self.brutos: dict[str, Bruto] = {}
        self._usados: dict[str, set[str]] = {}
        for c in calculos.values():
            self._usados.setdefault(c.partes[0].bruto.arquivo, set()).update(p.bruto.arquivo for p in c.partes)
        self.arquivos = self._descrever(self._usados, fonte.arquivos)
        self._itens: dict[str, list[tuple[int, Bruto, Calculo]]] = {}
        fim: dict[str, int] = {}
        for nome, c in sorted(calculos.items(), key=lambda p: (p[1].partes[0].bruto.arquivo, p[1].partes[0].bruto.inicio)):
            arquivo = c.partes[0].bruto.arquivo
            bruto = Bruto(self, arquivo, fim.get(arquivo, 0), nome, "F32", c.forma, c.formato)
            fim[arquivo] = bruto.inicio + bruto.linhas * bruto.bytes_linha
            self.brutos[nome] = bruto
            self._itens.setdefault(arquivo, []).append((bruto.inicio, bruto, c))

    def _descrever(self, nomes, reais: dict[str, Arquivo]) -> dict[str, Arquivo]:
        """Descreve arquivos virtuais pelo conteúdo dos arquivos reais de que dependem.

        @param nomes Arquivos virtuais. @param reais Arquivos da fonte das partes.
        @return dict[str, Arquivo] Os que ainda têm todas as partes.
        """
        return {a: Arquivo(0, versao="|".join(reais[u].conteudo for u in sorted(self._usados[a])))
                for a in nomes if self._usados[a] <= reais.keys()}

    def atuais(self, nomes) -> dict[str, Arquivo]:
        """Arquivos virtuais como estão agora na origem. @param nomes Arquivos virtuais. @return dict[str, Arquivo] Descrição."""
        return self._descrever(nomes, self.fonte.atuais(sorted(set().union(*(self._usados[a] for a in nomes)))))

    def _pedidos(self, arquivo: str, inicio: int, tamanho: int) -> list[tuple[Calculo, int, int]]:
        """Tensores e linhas de uma faixa do arquivo virtual.

        @param arquivo Arquivo virtual. @param inicio Byte inicial. @param tamanho Bytes.
        @return list `(conta, primeira linha, linha final)`.
        """
        itens, fim, pedidos = self._itens[arquivo], inicio + tamanho, []
        i = bisect.bisect_right(itens, inicio, key=lambda t: t[0]) - 1
        while i < len(itens) and itens[i][0] < fim:
            comeco, bruto, conta = itens[i]
            a = max(0, inicio - comeco) // bruto.bytes_linha
            z = min(bruto.linhas, (fim - comeco) // bruto.bytes_linha)
            pedidos.append((conta, a, z))
            i += 1
        return pedidos

    @staticmethod
    def _faixas(pedidos: list[tuple[Calculo, int, int]]) -> list[tuple[str, int, int]]:
        """Bytes da origem de cada parte dos pedidos. @param pedidos De `_pedidos`. @return list `(arquivo, início, fim)` em ordem."""
        faixas = []
        for conta, a, z in pedidos:
            for parte in conta.partes:
                b, (x, y) = parte.bruto, parte.linhas(a, z)
                faixas.append((b.arquivo, b.inicio + x * b.bytes_linha, b.inicio + y * b.bytes_linha))
        return faixas

    def custo(self, arquivo: str, inicio: int, tamanho: int) -> int:
        """Bytes que uma leitura busca na origem.

        @param arquivo Arquivo virtual. @param inicio Byte inicial. @param tamanho Bytes.
        @return int Soma das partes.
        """
        return sum(z - a for _, a, z in self._faixas(self._pedidos(arquivo, inicio, tamanho)))

    def ler(self, arquivo: str, inicio: int, tamanho: int) -> bytes:
        """Calcula uma faixa de linhas inteiras.

        @param arquivo Arquivo virtual. @param inicio Byte inicial. @param tamanho Bytes.
        @return bytes Valores `float32`.
        @llmdoc Coalesce leituras contíguas separadas por até `FOLGA_LEITURA` e decodifica `I8`/`U8`/`F8_E4M3` sem cópia extra.
        """
        pedidos = self._pedidos(arquivo, inicio, tamanho)
        faixas = self._faixas(pedidos)
        blocos: list[list] = []
        for nome, a, z in sorted(set(faixas)):
            if blocos and blocos[-1][0] == nome and a - blocos[-1][2] <= FOLGA_LEITURA:
                blocos[-1][2] = max(blocos[-1][2], z)
            else:
                blocos.append([nome, a, z])
        lidos = [(nome, a, z, memoryview(self.fonte.ler(nome, a, z - a))) for nome, a, z in blocos]

        def pegar(nome: str, a: int, z: int):
            return next(dados[a - x:z - x] for n, x, y, dados in lidos if n == nome and x <= a and z <= y)

        saida, posicao = [], 0
        for conta, a, z in pedidos:
            dados = []
            for parte in conta.partes:
                bruto, (x, y) = parte.bruto, parte.linhas(a, z)
                cru = pegar(*faixas[posicao])
                posicao += 1
                dados.append(np.frombuffer(cru, np.int8 if bruto.tipo == "I8" else np.uint8).reshape(y - x, -1)
                             if bruto.tipo in ("U8", "I8", "I32", "U32", "F8_E4M3")
                             else como_f32(decodificar(bruto, cru, y - x)))
            saida.append(np.ascontiguousarray(conta.calcular(a, z, dados), np.float32).tobytes())
        return b"".join(saida)


def _nibbles(dados: np.ndarray) -> np.ndarray:
    """Separa os nibbles, o baixo antes. @param dados `uint8`. @return np.ndarray O dobro da última dimensão."""
    return np.stack([dados & 15, dados >> 4], axis=-1).reshape(*dados.shape[:-1], -1)


def _grupos(valores: np.ndarray, escalas: np.ndarray) -> np.ndarray:
    """Vista `[linhas, grupos, colunas do grupo]`. @param valores Valores por linha. @param escalas Uma por grupo. @return np.ndarray"""
    return valores.reshape(valores.shape[0], escalas.shape[1], -1)


def _nvfp4(inverso: bool) -> Callable:
    """Conta do NVFP4: código FP4 × escala FP8 do grupo × escala do tensor.

    @param inverso A escala do tensor divide (compressed-tensors) em vez de multiplicar (ModelOpt).
    @return Callable Conta.
    """
    def calcular(a: int, z: int, dados: list[np.ndarray]) -> np.ndarray:
        unica = dados[2].reshape(-1)[0]
        escalas = VALORES_FP8[dados[1]] * (1 / unica if inverso else unica)
        return _grupos(VALORES_FP4[_nibbles(dados[0])], escalas) * escalas[..., None]
    return calcular


def _fp8(a: int, z: int, dados: list[np.ndarray]) -> np.ndarray:
    """Conta do FP8 com escala por linha ou única. @param a, z Linhas. @param dados Códigos e escala. @return np.ndarray Pesos."""
    return VALORES_FP8[dados[0]] * dados[1]


def _fp8_em_blocos(linhas: int, colunas: int) -> Callable:
    """Conta do FP8 com uma escala por bloco de linhas e colunas, como a Qwen publica.

    @param linhas Linhas de cada bloco. @param colunas Colunas de cada bloco.
    @return Callable Conta.
    @llmdoc O nome `weight_scale_inv` é o inverso da escala usada para quantizar: na volta ele multiplica o código.
    """
    def calcular(a: int, z: int, dados: list[np.ndarray]) -> np.ndarray:
        escalas = np.repeat(dados[1][np.arange(a, z) // linhas - a // linhas], colunas, axis=1)
        return VALORES_FP8[dados[0]] * escalas[:, :dados[0].shape[1]]
    return calcular


def _mxfp8(a: int, z: int, dados: list[np.ndarray]) -> np.ndarray:
    """Conta do MXFP8 (`F8_E4M3` + escala `E8M0` `U8` por grupo de 32 colunas, usado na torre visual de checkpoints ModelOpt).

    @param a Primeira linha da fatia.
    @param z Linha final exclusiva da fatia.
    @param dados `[codigos_fp8_u8, escalas_e8m0_u8]`.
    @return np.ndarray Pesos desquantizados em `float32`.
    @llmdoc Reproduz `2^(e - 127)` com subnormal `2^-127` quando `e == 0`.
    """
    _ = a, z
    exp = dados[1].astype(np.int32)
    escalas = np.where(exp == 0, np.float32(2.0**-127), np.ldexp(np.float32(1.0), exp - 127))
    return _grupos(VALORES_FP8[dados[0]], escalas) * escalas[..., None]


def _int4_por_linha(a: int, z: int, dados: list[np.ndarray]) -> np.ndarray:
    """Conta do INT4 do compressed-tensors.

    @param a Primeira linha. @param z Linha final.
    @param dados Pesos em nibbles, escala por grupo e, no assimétrico, o zero de cada grupo, empacotado de oito em oito linhas.
    @return np.ndarray Pesos.
    """
    escalas, zeros = dados[1], np.float32(8)
    if len(dados) > 2:
        juntos = _nibbles(dados[2].reshape(dados[2].shape[0], -1, 4))
        zeros = juntos.transpose(0, 2, 1).reshape(-1, escalas.shape[1])[a % 8:a % 8 + z - a].astype(np.float32)[..., None]
    return (_grupos(_nibbles(dados[0]).astype(np.float32), escalas) - zeros) * escalas[..., None]


def _awq(a: int, z: int, dados: list[np.ndarray]) -> np.ndarray:
    """Conta do AWQ guardado por coluna: `[entradas, saídas]`, com a escala e o zero de cada grupo de entradas.

    @param a Primeira linha. @param z Linha final. @param dados Pesos, zeros e escalas inteiros.
    @return np.ndarray Pesos `[saídas, entradas]`.
    """
    def abrir(x: np.ndarray) -> np.ndarray:
        juntos = _nibbles(x.reshape(x.shape[0], -1, 4))
        saida = np.empty_like(juntos)
        saida[..., list(ORDEM_AWQ)] = juntos
        return saida.reshape(x.shape[0], -1).astype(np.float32)

    grupo = dados[0].shape[0] // dados[2].shape[0]
    zeros, escalas = (np.repeat(x, grupo, axis=0) for x in (abrir(dados[1]), dados[2]))
    return ((abrir(dados[0]) - zeros) * escalas).T[a:z]


def _mlx(bits: int, com_base: bool) -> Callable:
    """Conta do MLX `affine`: inteiro sem sinal × escala + base.

    @param bits Bits por peso. @param com_base Há `biases`.
    @return Callable Conta.
    """
    def calcular(a: int, z: int, dados: list[np.ndarray]) -> np.ndarray:
        if bits == 4:
            inteiros = _nibbles(dados[0])
        elif bits == 8:
            inteiros = dados[0]
        else:
            soltos = np.unpackbits(dados[0], axis=-1, bitorder="little")
            inteiros = np.packbits(soltos.reshape(z - a, -1, bits), axis=-1, bitorder="little")[..., 0]
        valores = _grupos(inteiros.astype(np.float32), dados[1]) * dados[1][..., None]
        return valores + dados[2][..., None] if com_base else valores
    return calcular


def _mlx_mxfp4(a: int, z: int, dados: list[np.ndarray]) -> np.ndarray:
    """Conta do MLX `mxfp4`: código FP4 × potência de 2 do grupo. @param a, z Linhas. @param dados Partes. @return np.ndarray Pesos."""
    escalas = np.ldexp(np.float32(1), dados[1].astype(np.int32) - 127)
    return _grupos(VALORES_FP4[_nibbles(dados[0])], escalas) * escalas[..., None]


def _canais_no_fim(forma: tuple[int, ...]) -> Callable:
    """Convolução dos patches da visão, que o MLX guarda com os canais na última dimensão.

    @param forma `[saídas, (quadros,) altura, largura, canais]`.
    @return Callable Conta que devolve linhas de `[saídas, canais, (quadros,) altura, largura]`.
    """
    def calcular(a: int, z: int, dados: list[np.ndarray]) -> np.ndarray:
        return np.moveaxis(dados[0].reshape(forma), -1, 1).reshape(-1, forma[-2])[a:z]
    return calcular


def _ordem_do_rope(linhas: int, cabecas: int) -> Callable:
    """Linhas de Q ou K da visão de volta aos pares do RoPE, que o formato do Hugging Face separa em duas metades por cabeça.

    @param linhas Linhas do peso. @param cabecas Cabeças da visão.
    @return Callable Conta.
    """
    ordem = np.arange(linhas).reshape(cabecas, 2, -1).transpose(0, 2, 1).ravel()

    def calcular(a: int, z: int, dados: list[np.ndarray]) -> np.ndarray:
        return dados[0][ordem[a:z]]
    return calcular


def desquantizar(fonte, brutos: dict[str, Bruto], config: dict) -> dict[str, Bruto]:
    """Troca as partes de cada peso quantizado por um tensor só, com o nome do peso.

    @param fonte Fonte dos tensores. @param brutos Tensores da origem. @param config `config.json` da origem.
    @return dict[str, Bruto] Os tensores comuns e os calculados.
    @throws ValueError Formato que o conversor não lê.
    @llmdoc Preserva intocadas triplas `FractionalQ4G256`/`Int4AffineG32`, pares `Int8SymG32` e pares `MXFP4` nativos
            do motor para cópia direta, desquantizando `NVFP4`, `FP8`/`MXFP8`, `INT4` `compressed-tensors`/`AWQ`/`Quark` e `MLX`.
    """
    quant = config.get("quantization_config") or config.get("quantization") or {}
    metodo = str(quant.get("quant_method") or "").lower()
    if metodo in ("gptq", "bitsandbytes", "autoround", "auto-round", "aqlm", "hqq", "torchao", "higgs", "vptq", "spqr"):
        raise ValueError(f"{metodo} weights are not supported")
    if metodo == "awq" and str(quant.get("version") or "gemm").lower() != "gemm":
        raise ValueError(f"AWQ weights of version {quant['version']} are not supported, only gemm")
    if metodo == "quark" and (quant.get("export") or {}).get("pack_method") not in (None, "reorder"):
        raise ValueError(f"Quark weights packed as {quant['export']['pack_method']} are not supported, only reorder")
    comuns = {n: b for n, b in brutos.items() if not SEM_USO.search(n)}
    calculos: dict[str, Calculo] = {}

    def parte(nome: str, razao: int = 1) -> Parte:
        return Parte(comuns.pop(nome), razao)

    def incluir(modulo: str, formato: str, colunas: int, partes: list[Parte], conta: Callable, forma=None) -> None:
        calculos[f"{modulo}.weight"] = Calculo(forma or (*partes[0].bruto.forma[:-1], colunas), formato, tuple(partes), conta)

    for nome in list(comuns):
        if nome not in comuns:
            continue
        modulo, _, peca = nome.rpartition(".")
        bruto = comuns[nome]
        if nome.endswith(("patch_embed.proj.weight", "patch_conv.weight")) and len(bruto.forma) > 3 and bruto.forma[-1] == 3:
            incluir(modulo, bruto.tipo, 0, [parte(nome, 0)], _canais_no_fim(bruto.forma), (bruto.forma[0], 3, *bruto.forma[1:-1]))
            continue
        if RE_QK_VISAO.search(nome):
            cabecas = (config.get("vision_config") or {}).get("num_attention_heads")
            if not cabecas or bruto.tipo not in ("BF16", "F16", "F32"):
                raise ValueError(f"{nome} cannot be put back in order: the config.json has no number of vision heads")
            incluir(modulo, bruto.tipo, bruto.colunas, [parte(nome, 0)], _ordem_do_rope(bruto.linhas, int(cabecas)))
            continue
        tem = lambda p: f"{modulo}.{p}" in comuns  # noqa: B023,E731
        if peca in ("weight", "weight_packed") and bruto.tipo == "U8" and tem("weight_scale") \
                and comuns[f"{modulo}.weight_scale"].tipo == "F8_E4M3":
            unica = next((p for p in (f"{modulo}.weight_scale_2", f"{modulo}.weight_global_scale",
                                      f"{modulo.rpartition('.')[0]}.weight_scale_2") if p in brutos), None)
            if unica is None:
                raise ValueError(f"{nome} is NVFP4 without the scale of the whole tensor")
            _conferir_grupos(bruto, bruto.colunas * 2, comuns[f"{modulo}.weight_scale"], 16)
            comuns.pop(unica, None)
            incluir(modulo, "NVFP4", bruto.colunas * 2, [parte(nome), parte(f"{modulo}.weight_scale"), Parte(brutos[unica], 0)],
                    _nvfp4(unica.endswith("global_scale")))
        elif peca == "weight" and bruto.tipo == "F8_E4M3" and tem("weight_scale"):
            escala = comuns.pop(f"{modulo}.weight_scale")
            quantas = escala.linhas * escala.colunas
            if quantas not in (1, bruto.linhas):
                raise ValueError(f"{nome} has a scale of shape {list(escala.forma)}, which is not supported")
            escala = Parte(replace(escala, forma=(quantas, 1)), int(quantas > 1))
            incluir(modulo, "F8_E4M3", bruto.colunas, [parte(nome), escala], _fp8)
        elif peca == "weight" and bruto.tipo == "F8_E4M3" and tem("weight_scale_inv"):
            escala, bloco = comuns[f"{modulo}.weight_scale_inv"], quant.get("weight_block_size")
            if escala.tipo == "U8" and not bloco:
                _conferir_grupos(bruto, bruto.colunas, escala, 32)
                incluir(modulo, "F8_E4M3", bruto.colunas, [parte(nome), parte(f"{modulo}.weight_scale_inv")], _mxfp8)
                continue
            if not bloco:
                raise ValueError(f"{nome} is FP8 with one scale per block, and the config.json has no weight_block_size")
            linhas, colunas = map(int, bloco)
            if escala.forma != (-(-bruto.linhas // linhas), -(-bruto.colunas // colunas)):
                raise ValueError(f"{nome} has shape {list(bruto.forma)} and scales of shape {list(escala.forma)}, which do not "
                                 f"fit blocks of {linhas} x {colunas}")
            incluir(modulo, "F8_E4M3", bruto.colunas, [parte(nome), parte(f"{modulo}.weight_scale_inv", linhas)],
                    _fp8_em_blocos(linhas, colunas))
        elif peca == "weight_packed" and bruto.tipo == "I32":
            bits = {(g.get("weights") or {}).get("num_bits") for g in (quant.get("config_groups") or {}).values()
                    if (g.get("format") or quant.get("format")) == "pack-quantized"}
            if bits != {4}:
                raise ValueError(f"{nome} has {sorted(map(str, bits))} bits: only 4-bit packed integers are supported")
            escala = comuns[f"{modulo}.weight_scale"]
            _conferir_grupos(bruto, bruto.colunas * 8, escala, None)
            zeros = [parte(f"{modulo}.weight_zero_point", 8)] if tem("weight_zero_point") else []
            if zeros and (zeros[0].bruto.tipo, zeros[0].bruto.linhas, zeros[0].bruto.colunas) != (
                    "I32", -(-bruto.linhas // 8), escala.colunas):
                raise ValueError(f"{nome} has zero points {zeros[0].bruto.tipo} {list(zeros[0].bruto.forma)}, which are not "
                                 "supported")
            incluir(modulo, "INT4", bruto.colunas * 8, [parte(nome), parte(f"{modulo}.weight_scale"), *zeros], _int4_por_linha)
        elif bruto.tipo == "I32" and peca in ("qweight", "weight"):
            if (metodo, peca) not in (("awq", "qweight"), ("quark", "weight")):
                raise ValueError(f"{nome} is packed in a way this import does not know ({metodo or 'no quant_method'})")
            escala, zeros = ("scales", "qzeros") if peca == "qweight" else ("weight_scale", "weight_zero_point")
            if not (tem(escala) and tem(zeros)):
                raise ValueError(f"{nome} has no scales or zero points")
            escalas, pontos = comuns[f"{modulo}.{escala}"], comuns[f"{modulo}.{zeros}"]
            if bruto.linhas % escalas.linhas or escalas.colunas != bruto.colunas * 8 \
                    or (pontos.linhas, pontos.colunas) != (escalas.linhas, bruto.colunas):
                raise ValueError(f"{nome} has scales {list(escalas.forma)} and zero points {list(pontos.forma)}, which do not fit "
                                 f"its shape {list(bruto.forma)}")
            incluir(modulo, "INT4", 0, [parte(nome, 0), parte(f"{modulo}.{zeros}", 0), parte(f"{modulo}.{escala}", 0)], _awq,
                    (bruto.colunas * 8, bruto.linhas))
        elif peca == "weight" and bruto.tipo == "U32" and tem("scales"):
            regra = {**{k: v for k, v in quant.items() if k in ("bits", "group_size", "mode")},
                     **(quant.get(modulo) if isinstance(quant.get(modulo), dict) else {})}
            if "bits" not in regra or "group_size" not in regra:
                raise ValueError(f"{nome} is quantized, and the source has no config.json that says how: import the whole folder")
            bits, modo = int(regra["bits"]), regra.get("mode") or "affine"
            if modo not in ("affine", "mxfp4") or bruto.colunas * 32 % bits:
                raise ValueError(f"{nome} uses the MLX mode {modo} with {bits} bits, which is not supported")
            colunas = bruto.colunas * 32 // bits
            _conferir_grupos(bruto, colunas, comuns[f"{modulo}.scales"], int(regra["group_size"]))
            if tem("biases") and comuns[f"{modulo}.biases"].forma != comuns[f"{modulo}.scales"].forma:
                raise ValueError(f"{nome} has biases and scales of different shapes")
            base = [parte(f"{modulo}.biases")] if tem("biases") else []
            incluir(modulo, f"MLX{bits}" if modo == "affine" else "MXFP4", colunas, [parte(nome), parte(f"{modulo}.scales"), *base],
                    _mlx(bits, bool(base)) if modo == "affine" else _mlx_mxfp4)
    if not calculos:
        return comuns
    return {**comuns, **FonteCalculada(fonte, calculos).brutos}


def _conferir_grupos(peso: Bruto, colunas: int, escala: Bruto, grupo: int | None) -> None:
    """Confere que há escalas para cada linha e que elas dividem as colunas em grupos iguais.

    @param peso Peso empacotado. @param colunas Colunas dele depois de aberto. @param escala Escalas. @param grupo Tamanho esperado do grupo, ou None.
    @return None
    @throws ValueError Escalas de outro tamanho.
    """
    if escala.linhas != peso.linhas or colunas % escala.colunas or (grupo is not None and colunas // escala.colunas != grupo):
        raise ValueError(f"{peso.nome} has {peso.linhas} rows of {colunas} weights and scales of shape {list(escala.forma)}, which "
                         "is not a known layout")


def _soma_lora(a_matriz: np.ndarray, b_matriz: np.ndarray, escala: float, experts: int, posto: int) -> Callable:
    """Conta de um peso com LoRA: `peso + escala · B · A`.

    @param a_matriz `lora_A`, `[experts · posto, entradas]`. @param b_matriz `lora_B`, `[saídas, posto · experts]`.
    @param escala `alpha / posto`. @param experts Matrizes juntas no tensor; 1 num peso comum. @param posto Posto por matriz.
    @return Callable Conta.
    @llmdoc Nos experts juntos, o PEFT guarda A por expert e B com os experts intercalados.
    """
    saidas = b_matriz.shape[0]
    a_por_expert = a_matriz.reshape(experts, posto, -1)
    b_por_expert = b_matriz.reshape(saidas, posto, experts).transpose(2, 0, 1)

    def calcular(a: int, z: int, dados: list[np.ndarray]) -> np.ndarray:
        saida = dados[0].copy()
        for e in range(a // saidas, -(-z // saidas)):
            x, y = max(a, e * saidas), min(z, (e + 1) * saidas)
            saida[x - a:y - a] += escala * (b_por_expert[e, x - e * saidas:y - e * saidas] @ a_por_expert[e])
        return saida
    return calcular


def _soma_lora_empacotado(
    a_matriz: np.ndarray,
    b_matriz: np.ndarray,
    escala: float,
    esquema: str,
) -> Callable[[int, int, list[np.ndarray]], np.ndarray]:
    """Desquantiza uma fatia oficial empacotada (`fq4`, `int4_min` ou `int8_sim`) e soma `escala · B · A`.

    @param a_matriz Matriz `lora_A` `[posto, entradas]` em `float32`.
    @param b_matriz Matriz `lora_B` `[saidas, posto]` em `float32`.
    @param escala Fator `lora_alpha / divisor`.
    @param esquema `"fq4"` (`(q + offset) * scale`), `"int4_min"` (`q * scale + min`) ou `"int8_sim"` (`w_i8 * scale`).
    @return Callable[[int, int, list[np.ndarray]], np.ndarray] Função `(a, z, dados) -> float32`.
    @llmdoc Permite aplicar adaptadores LoRA diretamente sobre `meta-models/Muse-Glimmer-1.5-30B-INT4`, mantendo os
            demais módulos QAT INT4 intocados e copiados sem re-quantização.
    """
    def calcular(a: int, z: int, dados: list[np.ndarray]) -> np.ndarray:
        if esquema == "fq4":
            q = _grupos(_nibbles(dados[0]).astype(np.float32), dados[1])
            base = ((q + dados[2][..., None]) * dados[1][..., None]).reshape(z - a, -1)
        elif esquema == "int4_min":
            q = _grupos(_nibbles(dados[0]).astype(np.float32), dados[1])
            base = (q * dados[1][..., None] + dados[2][..., None]).reshape(z - a, -1)
        else:
            q = _grupos(dados[0].astype(np.float32), dados[1])
            base = (q * dados[1][..., None]).reshape(z - a, -1)
        return base + np.float32(escala) * (b_matriz[a:z] @ a_matriz)

    return calcular


def somar_lora(oficial: dict[str, Bruto], adaptador, lora: dict[str, Bruto], config: dict,
               normalizar: Callable[[str], str]) -> dict[str, Bruto]:
    """Soma um LoRA aos pesos oficiais.

    @param oficial Tensores do modelo oficial. @param adaptador Fonte do LoRA. @param lora Tensores dele.
    @param config `adapter_config.json`. @param normalizar Leva o nome de um tensor ao do modelo oficial.
    @return dict[str, Bruto] Os tensores oficiais, com os alterados pelo LoRA calculados.
    @throws ValueError LoRA de um tipo que o conversor não soma, de outro modelo ou com um alvo desconhecido.
    @llmdoc Suporta pesos oficiais tanto em `BF16`/`F16`/`F32` quanto empacotados em `FractionalQ4G256` (`gs = 256`) e
            `Int4AffineG32`/`Int8SymG32` (`gs = 32`), substituindo apenas os módulos tocados pelo adaptador.
    """
    if str(config.get("peft_type") or "LORA").upper() != "LORA":
        raise ValueError(f"{config['peft_type']} adapters are not supported, only LoRA")
    for opcao, valor in (("use_dora", config.get("use_dora")), ("fan_in_fan_out", config.get("fan_in_fan_out")),
                         ("modules_to_save", config.get("modules_to_save")), ("lora_bias", config.get("lora_bias")),
                         ("bias", config.get("bias") not in (None, "none"))):
        if valor:
            raise ValueError(f"LoRA adapters with {opcao} are not supported")
    nomes = {normalizar(n): n for n in oficial}
    pares: dict[str, dict[str, Bruto]] = {}
    for nome, bruto in lora.items():
        achado = RE_LORA.match(nome)
        if not achado:
            raise ValueError(f"the adapter has {nome}, which is not a LoRA weight this import knows")
        pares.setdefault(achado.group(1), {})[achado.group(2)] = bruto
    comeco = min(x.inicio for x in lora.values())
    fim = max(x.inicio + x.linhas * x.bytes_linha for x in lora.values())
    arquivo = next(iter(lora.values())).arquivo
    faixas = [(i, min(LEITURA_LORA, fim - i)) for i in range(comeco, fim, LEITURA_LORA)]
    with ThreadPoolExecutor(8) as grupo:
        dados = memoryview(b"".join(grupo.map(lambda f: adaptador.ler(arquivo, *f), faixas)))
    matrizes = {n: como_f32(decodificar(x, dados[x.inicio - comeco:x.inicio - comeco + x.linhas * x.bytes_linha], x.linhas))
                for n, x in lora.items()}
    saida_oficial = dict(oficial)
    calculos: dict[str, Calculo] = {}
    fontes = set()
    for modulo, par in sorted(pares.items()):
        if set(par) != {"A", "B"}:
            raise ValueError(f"the LoRA of {modulo} lacks one of its two matrices")
        a, b = matrizes[par["A"].nome], matrizes[par["B"].nome]
        entradas, saidas, junto = a.shape[1], b.shape[0], a.shape[0]
        limpo = normalizar(modulo.replace(".base_layer", "") + ".weight").removesuffix(".weight")
        alfa = _do_padrao(config.get("alpha_pattern"), modulo, config.get("lora_alpha"))
        if alfa is None:
            raise ValueError("the adapter_config.json has no lora_alpha")
        chave_w = f"{limpo}.weight"
        chave_pk = f"{limpo}.weight_packed"
        chave_sc = f"{limpo}.weight_scale"
        chave_of = f"{limpo}.weight_offset"
        chave_mn = f"{limpo}.weight_min"
        if chave_w not in nomes and chave_pk in nomes and chave_sc in nomes and (chave_of in nomes or chave_mn in nomes):
            pk = oficial[nomes[chave_pk]]
            sc = oficial[nomes[chave_sc]]
            eh_fq4 = chave_of in nomes
            aux = oficial[nomes[chave_of if eh_fq4 else chave_mn]]
            gs_esp = 256 if eh_fq4 else 32
            if (
                pk.tipo != "U8" or sc.tipo != "F16" or aux.tipo != "F16"
                or (pk.linhas, pk.colunas * 2) != (saidas, entradas)
                or entradas % gs_esp != 0
                or sc.forma != (saidas, entradas // gs_esp)
                or aux.forma != sc.forma
            ):
                raise ValueError(f"the LoRA changes {modulo} ({saidas} x {entradas}), which does not fit {pk.nome}")
            if b.shape[1] != junto:
                raise ValueError(f"the LoRA of {modulo} has mismatched rank ({junto} vs {b.shape[1]})")
            divisor = junto**0.5 if config.get("use_rslora") else junto
            if chave_w in calculos:
                raise ValueError(f"the LoRA changes {chave_w} twice")
            for ch_rem in (chave_pk, chave_sc, chave_of if eh_fq4 else chave_mn):
                saida_oficial.pop(nomes[ch_rem], None)
            calculos[chave_w] = Calculo(
                (saidas, entradas), "INT4", (Parte(pk), Parte(sc), Parte(aux)),
                _soma_lora_empacotado(a, b, alfa / divisor, "fq4" if eh_fq4 else "int4_min"),
            )
            fontes.update((id(pk.fonte), id(sc.fonte), id(aux.fonte)))
            continue
        if chave_w in nomes and oficial[nomes[chave_w]].tipo == "I8" and chave_sc in nomes:
            pw = oficial[nomes[chave_w]]
            sc = oficial[nomes[chave_sc]]
            if sc.tipo != "F16" or pw.forma != (saidas, entradas) or entradas % 32 != 0 or sc.forma != (saidas, entradas // 32):
                raise ValueError(f"the LoRA changes {modulo} ({saidas} x {entradas}), which does not fit {pw.nome}")
            if b.shape[1] != junto:
                raise ValueError(f"the LoRA of {modulo} has mismatched rank ({junto} vs {b.shape[1]})")
            divisor = junto**0.5 if config.get("use_rslora") else junto
            if chave_w in calculos:
                raise ValueError(f"the LoRA changes {chave_w} twice")
            saida_oficial.pop(nomes[chave_w], None)
            saida_oficial.pop(nomes[chave_sc], None)
            calculos[chave_w] = Calculo(
                (saidas, entradas), "I8", (Parte(pw), Parte(sc)),
                _soma_lora_empacotado(a, b, alfa / divisor, "int8_sim"),
            )
            fontes.update((id(pw.fonte), id(sc.fonte)))
            continue
        candidatos = [chave_w] if chave_w in nomes else [
            n for n in nomes if n.startswith(limpo + ".") and len(oficial[nomes[n]].forma) == 3]
        alvos = [n for n in candidatos if oficial[nomes[n]].forma[-2:] == (saidas, entradas)]
        if len(alvos) != 1:
            raise ValueError(f"the LoRA changes {modulo} ({saidas} x {entradas}), which the official model does not have")
        peso = oficial[nomes[alvos[0]]]
        if peso.tipo not in ("BF16", "F16", "F32"):
            raise ValueError(f"the LoRA changes {modulo}, which the official model only has in {peso.tipo}")
        experts = peso.forma[0] if len(peso.forma) == 3 else 1
        if junto % experts or b.shape[1] != junto:
            raise ValueError(f"the LoRA of {modulo} has rank {junto}, which does not fit {experts} experts")
        posto = junto // experts
        divisor = posto**0.5 if config.get("use_rslora") else posto
        if nomes[alvos[0]] in calculos:
            raise ValueError(f"the LoRA changes {alvos[0]} twice")
        calculos[nomes[alvos[0]]] = Calculo(peso.forma, peso.tipo, (Parte(peso),), _soma_lora(a, b, alfa / divisor, experts, posto))
        fontes.add(id(peso.fonte))
    if not calculos:
        raise ValueError(f"no LoRA weights found in {adaptador.rotulo}")
    if len(fontes) != 1:
        raise ValueError("the official weights come from more than one place")
    calculada = FonteCalculada(next(iter(calculos.values())).partes[0].bruto.fonte, calculos)
    calculada.rotulo += f"|{adaptador.rotulo}|{hashlib.sha256(dados).hexdigest()}|{json.dumps(config, sort_keys=True)}"
    return {**saida_oficial, **calculada.brutos}


def _do_padrao(padroes: dict | None, modulo: str, comum):
    """Valor de `alpha_pattern` para um módulo.

    @param padroes Expressão -> valor, como no PEFT. @param modulo Nome do módulo. @param comum Valor dos demais.
    @return Valor do primeiro padrão que casa com o fim do nome, ou `comum`.
    """
    return next((v for k, v in (padroes or {}).items() if re.match(rf"(.*\.)?({k})$", modulo)), comum)


def ler_config(fonte, nome: str = "config.json") -> dict:
    """Lê um arquivo de configuração. @param fonte Fonte. @param nome Arquivo. @return dict Conteúdo, vazio sem o arquivo."""
    return json.loads(fonte.ler_arquivo(nome)) if nome in fonte.arquivos else {}

