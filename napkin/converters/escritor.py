"""Escrita dos pesos do `napkin import` no leiaute exato do modelo base.

Responsabilidades:
- Tirar do modelo base o leiaute da saída: arquivos, cabeçalhos, e nome, tipo, forma e posição de cada tensor;
- Conferir que os trechos do plano cobrem cada tensor da saída uma vez só;
- Ler a origem em janelas contíguas, converter e gravar cada trecho no lugar, em paralelo e com retomada;
- Escolher a escala única da tabela n-gram.

@package napkin.converters.escritor
@llmdoc A conversão anda na ordem da origem, não na da saída: cada janela é uma leitura só, e os pedaços dela vão para as
        posições finais de arquivos já criados com o tamanho certo. Toda conversão é por linha, então uma janela não depende
        de outra.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import threading
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .conversor_qwen4 import E8M0_MAXIMO_KERNEL, GIB, Progresso, ler_cabecalho
from .quantizacao_mx import (FP8_E4M3_MAXIMO, bf16_para_f32, bf16_tem_nao_finito, construir_lut_fp8_bf16,
                             escala_fp8_por_tensor_u16, f32_para_bf16_u16, quantizar_mxfp4_f32)
from .tensores import Bruto, como_f32, decodificar

ELEMENTOS_JANELA = 32 * 1024**2
"""Elementos de um pedaço decodificado de uma vez (128 MiB em `float32`)."""
BYTES_JANELA = 64 * 1024**2
"""Bytes de uma leitura da origem."""
FOLGA_JANELA = 1024**2
"""Maior buraco entre dois tensores lidos na mesma janela."""
TRABALHADORES = 8
INTERVALO_ESTADO_S = 20.0
NOME_ESTADO = "napkin-import.state.json"


@dataclass(frozen=True)
class Alvo:
    """Tensor da saída."""

    nome: str
    dtype: str
    forma: tuple[int, ...]
    arquivo: str
    inicio: int
    escala: "Alvo | None" = None

    @property
    def linhas(self) -> int:
        """Linhas da matriz. @return int Produto das dimensões menos a última."""
        return math.prod(self.forma[:-1])

    @property
    def colunas(self) -> int:
        """Pesos por linha. @return int Última dimensão, ou o dobro dela no MXFP4, que guarda dois por byte."""
        return self.forma[-1] * (2 if self.escala is not None else 1)

    @property
    def bytes_linha(self) -> int:
        """Bytes de uma linha gravada. @return int Conforme o tipo."""
        return self.forma[-1] * {"BF16": 2, "F32": 4, "I64": 8}.get(self.dtype, 1)


@dataclass(frozen=True)
class Trecho:
    """Linhas de um tensor da origem que viram linhas de um tensor da saída."""

    bruto: Bruto
    linha: int
    linhas: int
    alvo: str
    alvo_linha: int = 0
    colunas: object = None
    ajuste: Callable[[np.ndarray], np.ndarray] | None = None


@dataclass
class Leiaute:
    """Saída a gravar, igual à do modelo base."""

    cabecalhos: dict[str, bytes]
    tamanhos: dict[str, int]
    alvos: dict[str, Alvo]

    @property
    def total(self) -> int:
        """Bytes de todos os arquivos. @return int Soma dos tamanhos."""
        return sum(self.tamanhos.values())


def montar_leiaute(cabecalhos: dict[str, bytes], tensores: dict[str, list[tuple[str, str, tuple[int, ...], int]]],
                   tamanhos: dict[str, int]) -> Leiaute:
    """Monta o leiaute a partir dos cabeçalhos do modelo base.

    @param cabecalhos Cabeçalho completo de cada arquivo.
    @param tensores `(nome, dtype, forma, início absoluto)` dos tensores de cada arquivo.
    @param tamanhos Bytes de cada arquivo.
    @return Leiaute O tensor `U8` com um par `<nome>_scale` é MXFP4 e leva a escala consigo.
    """
    planos = {n: Alvo(n, d, f, arquivo, i) for arquivo, lista in tensores.items() for n, d, f, i in lista}
    alvos = {n: Alvo(a.nome, a.dtype, a.forma, a.arquivo, a.inicio, planos[n + "_scale"])
             if a.dtype == "U8" and n + "_scale" in planos else a for n, a in planos.items()}
    return Leiaute(cabecalhos, tamanhos, alvos)


def leiaute_da_fonte(fonte, arquivos: dict[str, int]) -> Leiaute:
    """Leiaute de um modelo base já no formato do motor.

    @param fonte Pasta local ou repositório do modelo base.
    @param arquivos Tamanho de cada `.safetensors` dele.
    @return Leiaute Os mesmos cabeçalhos, byte a byte.
    """
    def ler(nome: str):
        tensores = ler_cabecalho(fonte, nome)[1]
        inicio = min(t.inicio for t in tensores)
        return nome, fonte.ler(nome, 0, inicio), [(t.nome, t.dtype, t.forma, t.inicio) for t in tensores]

    with ThreadPoolExecutor(TRABALHADORES) as grupo:
        lidos = list(grupo.map(ler, sorted(arquivos)))
    return montar_leiaute({n: c for n, c, _ in lidos}, {n: t for n, _, t in lidos}, arquivos)


def conferir_cobertura(leiaute: Leiaute, trechos: list[Trecho], calculados: set[str]) -> None:
    """Confere que os trechos gravam cada linha de cada tensor da saída exatamente uma vez.

    @param leiaute Saída.
    @param trechos Plano.
    @param calculados Tensores que o escritor calcula no fim, sem trecho.
    @return None
    @throws ValueError Tensor sem origem, linha repetida ou faltando, largura diferente, ou linha da origem sem uso.
    @llmdoc A escala do MXFP4 é gravada junto com o peso, menos quando a origem já traz os dois prontos (`U8`). Linha da origem
            sem uso é sinal de um modelo maior, como um vocabulário estendido.
    """
    por_alvo: dict[str, list[tuple[int, int]]] = {}
    lidas: dict[int, tuple[Bruto, list[tuple[int, int]]]] = {}
    for t in trechos:
        lidas.setdefault(id(t.bruto), (t.bruto, []))[1].append((t.linha, t.linha + t.linhas))
        alvo = leiaute.alvos[t.alvo]
        copia = t.bruto.tipo == alvo.dtype and t.colunas is None and t.ajuste is None
        largura = t.bruto.colunas if t.colunas is None else len(range(t.bruto.colunas)[t.colunas]) \
            if isinstance(t.colunas, slice) else len(t.colunas)
        if largura != (alvo.forma[-1] if copia else alvo.colunas) or t.linha + t.linhas > t.bruto.linhas:
            raise ValueError(f"{t.bruto.nome} {t.bruto.forma} does not match {alvo.nome} {alvo.forma}")
        por_alvo.setdefault(t.alvo, []).append((t.alvo_linha, t.linhas))
        if alvo.escala is not None and not copia:
            por_alvo.setdefault(alvo.escala.nome, []).append((t.alvo_linha, t.linhas))
    for nome, alvo in leiaute.alvos.items():
        if nome in calculados:
            continue
        posicao = 0
        for inicio, linhas in sorted(por_alvo.get(nome, ())):
            if inicio != posicao:
                raise ValueError(f"{nome}: rows {posicao} to {inicio} come from nowhere or twice")
            posicao += linhas
        if posicao != alvo.linhas:
            raise ValueError(f"{nome} is missing in the source" if not posicao else
                             f"{nome} gets {posicao} of {alvo.linhas} rows from the source")
    for bruto, faixas in lidas.values():
        posicao = 0
        for inicio, fim in sorted(faixas):
            if inicio > posicao:
                break
            posicao = max(posicao, fim)
        if posicao < bruto.linhas:
            raise ValueError(f"{bruto.nome} has {bruto.linhas} rows and this model uses only {posicao} of them")


def _dimensionar(arquivo, tamanho: int) -> None:
    """Dá o tamanho final a um arquivo sem escrever o miolo.

    @param arquivo Arquivo aberto para escrita. @param tamanho Bytes.
    @return None
    @throws OSError Recusa do sistema.
    @llmdoc O `truncate` do Python no Windows grava zeros até o fim. Lá o arquivo vira esparso antes de crescer, e só o que a
            conversão grava ocupa o disco. Num disco sem arquivos esparsos (exFAT), o tamanho final é reservado de uma vez.
    """
    arquivo.flush()
    if os.name != "nt":
        arquivo.truncate(tamanho)
        return
    import ctypes
    import msvcrt
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.LPVOID,
                                       wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
    kernel.SetFilePointerEx.argtypes = [wintypes.HANDLE, ctypes.c_longlong, wintypes.LPVOID, wintypes.DWORD]
    kernel.SetEndOfFile.argtypes = [wintypes.HANDLE]
    handle, devolvidos, tornar_esparso = msvcrt.get_osfhandle(arquivo.fileno()), wintypes.DWORD(), 0x900C4
    sem_suporte = (1, 50)  # ERROR_INVALID_FUNCTION e ERROR_NOT_SUPPORTED
    if not kernel.DeviceIoControl(handle, tornar_esparso, None, 0, None, 0, ctypes.byref(devolvidos), None) \
            and ctypes.get_last_error() not in sem_suporte:
        raise ctypes.WinError(ctypes.get_last_error())
    if not (kernel.SetFilePointerEx(handle, tamanho, None, 0) and kernel.SetEndOfFile(handle)):
        raise ctypes.WinError(ctypes.get_last_error())


def _desempacotar_mxfp4(dados: bytes, linhas: int, colunas: int) -> tuple[np.ndarray, np.ndarray]:
    """Rearruma linhas MXFP4 do GGUF para o par peso e escala do motor, sem mudar valor nenhum.

    @param dados Blocos de 17 bytes: o expoente e 16 bytes com os elementos 0..15 no nibble baixo e 16..31 no alto.
    @param linhas Linhas. @param colunas Pesos por linha.
    @return tuple[np.ndarray, np.ndarray] Peso `[linhas, colunas/2]` com vizinhos no mesmo byte, e escala `[linhas, colunas/32]`.
    @llmdoc O zero negativo vira zero, como na receita do motor.
    """
    blocos = np.frombuffer(dados, np.uint8).reshape(linhas, colunas // 32, 17)
    codigos = np.concatenate([blocos[..., 1:] & 15, blocos[..., 1:] >> 4], axis=-1)
    codigos[codigos == 8] = 0
    return (codigos[..., 0::2] | (codigos[..., 1::2] << 4)).reshape(linhas, colunas // 2), blocos[..., 0].copy()


class Escritor:
    """Executa um plano numa pasta, com retomada."""

    def __init__(self, leiaute: Leiaute, trechos: list[Trecho], pasta: Path, identidade: str, escala_ngram: int) -> None:
        """Prepara as janelas e lê o estado de uma execução anterior.

        @param leiaute Saída.
        @param trechos Plano já conferido.
        @param pasta Pasta da importação em andamento.
        @param identidade Texto que identifica a origem; com o plano, diz se dá para retomar.
        @param escala_ngram Bits BF16 da escala da tabela n-gram do modelo base, a primeira tentada.
        @return None
        """
        self.leiaute, self.pasta = leiaute, pasta
        self._por_bruto: dict[int, list[Trecho]] = {}
        brutos: dict[int, Bruto] = {}
        for t in trechos:
            self._por_bruto.setdefault(id(t.bruto), []).append(t)
            brutos[id(t.bruto)] = t.bruto
        self.janelas = self._montar_janelas(list(brutos.values()))
        self._custos = [self._custo(janela) for janela in self.janelas]
        resumo = hashlib.sha256(identidade.encode())
        for janela in self.janelas:
            resumo.update(repr([(b.fonte.rotulo, b.arquivo, b.fonte.arquivos[b.arquivo].conteudo, b.inicio, b.tipo, a, z, [
                (t.linha, t.linhas, t.alvo, t.alvo_linha) for t in self._por_bruto[id(b)]]) for b, a, z in janela]).encode())
        self.assinatura = resumo.hexdigest()
        self._caminho_estado = pasta / NOME_ESTADO
        self._escala_inicial = escala_ngram
        self._ler_estado()
        self._trava = threading.Lock()
        self._locais = threading.local()
        self._abertos: list = []
        self._parar = threading.Event()

    def _ler_estado(self) -> None:
        """Retoma o estado que está na pasta, se ele for desta mesma conversão, ou começa um novo.

        @return None
        @throws ValueError Estado ilegível.
        """
        self.estado = {"assinatura": self.assinatura, "feitas": [], "amax": 0.0, "escala": self._escala_inicial,
                       "reservado": False}
        if not self._caminho_estado.is_file():
            return
        try:
            anterior = json.loads(self._caminho_estado.read_text(encoding="utf-8"))
        except ValueError:
            raise ValueError(f"{self._caminho_estado} is damaged: delete {self.pasta} and start again") from None
        if anterior.get("assinatura") == self.assinatura:
            self.estado = anterior

    def _montar_janelas(self, brutos: list[Bruto]) -> list[list[tuple[Bruto, int, int]]]:
        """Divide a leitura em janelas de tensores vizinhos.

        @param brutos Tensores usados.
        @return list Cada janela é uma lista de `(tensor, primeira linha, linha final)` contíguos no arquivo.
        """
        pedacos = []
        for b in brutos:
            usados = self._por_bruto[id(b)]
            inicio, fim = min(t.linha for t in usados), max(t.linha + t.linhas for t in usados)
            passo = max(1, min(ELEMENTOS_JANELA // max(b.colunas, 1), BYTES_JANELA // max(b.bytes_linha, 1)))
            pedacos += [(b, a, min(a + passo, fim)) for a in range(inicio, fim, passo)]
        # A ordem entra na assinatura e nos índices do estado, então não pode mudar de uma execução para outra.
        pedacos.sort(key=lambda p: (p[0].fonte.rotulo, p[0].arquivo, p[0].inicio + p[1] * p[0].bytes_linha, p[0].nome))
        janelas: list[list[tuple[Bruto, int, int]]] = []
        fonte_arquivo, comeco, ultimo = None, 0, 0
        for b, a, z in pedacos:
            de, ate = b.inicio + a * b.bytes_linha, b.inicio + z * b.bytes_linha
            if fonte_arquivo == (id(b.fonte), b.arquivo) and de - ultimo <= FOLGA_JANELA and ate - comeco <= BYTES_JANELA:
                janelas[-1].append((b, a, z))
            else:
                janelas.append([(b, a, z)])
                fonte_arquivo, comeco = (id(b.fonte), b.arquivo), de
            ultimo = ate
        return janelas

    @staticmethod
    def _faixa(janela: list[tuple[Bruto, int, int]]) -> tuple[int, int]:
        """Bytes de uma janela no arquivo. @param janela Janela. @return tuple[int, int] `(início, tamanho)`."""
        primeiro, ultimo = janela[0], janela[-1]
        inicio = primeiro[0].inicio + primeiro[1] * primeiro[0].bytes_linha
        return inicio, ultimo[0].inicio + ultimo[2] * ultimo[0].bytes_linha - inicio

    def _custo(self, janela: list[tuple[Bruto, int, int]]) -> int:
        """Bytes que uma janela lê da origem. @param janela Janela. @return int Menos que a faixa, num tensor calculado."""
        inicio, tamanho = self._faixa(janela)
        custo = getattr(janela[0][0].fonte, "custo", None)
        return tamanho if custo is None else custo(janela[0][0].arquivo, inicio, tamanho)

    def criar_arquivos(self) -> None:
        """Cria os arquivos da saída com o cabeçalho e o tamanho final.

        @return None
        @llmdoc Sem o estado de uma execução igual, recomeça do zero. O estado de outra conversão sai antes de os arquivos dela
                serem zerados, para nunca descrever dados que não existem mais. O estado guarda se o disco, sem arquivos
                esparsos, já reservou o tamanho final, porque esse espaço não falta mais na retomada.
        """
        novo = not self.estado["feitas"]
        if novo:
            self._caminho_estado.unlink(missing_ok=True)
            for nome in self.leiaute.cabecalhos:
                (self.pasta / nome).unlink(missing_ok=True)
            livre = shutil.disk_usage(self.pasta).free
        for nome, cabecalho in self.leiaute.cabecalhos.items():
            caminho = self.pasta / nome
            if not novo and caminho.is_file() and caminho.stat().st_size == self.leiaute.tamanhos[nome]:
                continue
            if not novo:
                raise RuntimeError(f"{caminho} changed since the import stopped: delete {self.pasta} and start again")
            caminho.parent.mkdir(parents=True, exist_ok=True)
            with caminho.open("wb") as arquivo:
                arquivo.write(cabecalho)
                _dimensionar(arquivo, self.leiaute.tamanhos[nome])
        if novo:
            self.estado["reservado"] = livre - shutil.disk_usage(self.pasta).free > self.leiaute.total // 2
            self._gravar_estado()

    def _gravar(self, arquivo: str, inicio: int, dados) -> None:
        """Grava bytes numa posição.

        @param arquivo Arquivo da saída. @param inicio Posição. @param dados Bytes ou array contíguo.
        @return None
        @llmdoc Cada thread tem os próprios arquivos abertos, porque a posição de escrita é do arquivo aberto.
        """
        abertos = getattr(self._locais, "abertos", None)
        if abertos is None:
            abertos = self._locais.abertos = {}
        if arquivo not in abertos:
            abertos[arquivo] = (self.pasta / arquivo).open("r+b", buffering=0)
            with self._trava:
                self._abertos.append(abertos[arquivo])
        saida, vista = abertos[arquivo], memoryview(dados).cast("B")
        saida.seek(inicio)
        while len(vista):
            vista = vista[saida.write(vista):]

    def _converter(self, janela: list[tuple[Bruto, int, int]], lut: np.ndarray) -> float:
        """Lê uma janela e grava todos os trechos dela.

        @param janela Janela. @param lut Tabela BF16 -> FP8 da escala atual.
        @return float Maior módulo da tabela n-gram visto, ou 0.
        @throws ValueError Peso não finito, ou escala fora do que o motor aceita.
        """
        inicio, tamanho = self._faixa(janela)
        dados = memoryview(janela[0][0].fonte.ler(janela[0][0].arquivo, inicio, tamanho))
        amax = 0.0
        for bruto, a, z in janela:
            de = bruto.inicio + a * bruto.bytes_linha - inicio
            fatia = dados[de:de + (z - a) * bruto.bytes_linha]
            valores = None
            for t in self._por_bruto[id(bruto)]:
                x, y = max(a, t.linha), min(z, t.linha + t.linhas)
                if x >= y:
                    continue
                alvo = self.leiaute.alvos[t.alvo]
                linha, linhas = t.alvo_linha + x - t.linha, y - x
                posicao = alvo.inicio + linha * alvo.bytes_linha
                simples = t.colunas is None and t.ajuste is None
                cru = fatia[(x - a) * bruto.bytes_linha:(y - a) * bruto.bytes_linha]
                if simples and bruto.tipo == alvo.dtype:
                    if alvo.dtype == "BF16" and bf16_tem_nao_finito(np.frombuffer(cru, np.uint16)):
                        raise ValueError(f"{bruto.nome} has a value that is not finite")
                    if alvo.dtype == "U8" and alvo.nome.endswith("_scale") and max(cru) > E8M0_MAXIMO_KERNEL:
                        raise ValueError(f"{bruto.nome} has scales the engine does not accept")
                    self._gravar(alvo.arquivo, posicao, cru)
                    continue
                if simples and bruto.tipo == "MXFP4" and alvo.escala is not None:
                    self._gravar_mxfp4(alvo, linha, *_desempacotar_mxfp4(cru, linhas, alvo.colunas), bruto.nome)
                    continue
                if valores is None:
                    valores = decodificar(bruto, fatia, z - a)
                parte = valores[x - a:y - a]
                if t.colunas is not None:
                    parte = parte[:, t.colunas]
                if t.ajuste is not None:
                    parte = t.ajuste(como_f32(parte))
                if alvo.escala is not None:
                    self._gravar_mxfp4(alvo, linha, *quantizar_mxfp4_f32(np.ascontiguousarray(como_f32(parte))), bruto.nome)
                    continue
                bits = np.ascontiguousarray(parte if parte.dtype == np.uint16 else f32_para_bf16_u16(parte))
                if bf16_tem_nao_finito(bits):
                    raise ValueError(f"{bruto.nome} has a value that is not finite")
                if alvo.dtype == "BF16":
                    self._gravar(alvo.arquivo, posicao, bits)
                elif alvo.dtype == "F8_E4M3":
                    maior = (bits & np.uint16(0x7FFF)).max(initial=0)
                    amax = max(amax, float(bf16_para_f32(np.array([maior], np.uint16))[0]))
                    self._gravar(alvo.arquivo, posicao, lut[bits])
                else:
                    raise ValueError(f"{bruto.nome} ({bruto.tipo}) cannot become {alvo.nome} ({alvo.dtype})")
        return amax

    def _gravar_mxfp4(self, alvo: Alvo, linha: int, peso: np.ndarray, escala: np.ndarray, nome: str) -> None:
        """Grava linhas MXFP4 e a escala delas.

        @param alvo Tensor de peso. @param linha Primeira linha. @param peso Bytes dos pesos. @param escala Expoentes.
        @param nome Tensor de origem, para o erro.
        @return None
        @throws ValueError Expoente acima do que os kernels aceitam.
        """
        if int(escala.max(initial=0)) > E8M0_MAXIMO_KERNEL:
            raise ValueError(f"{nome} has weights too large for the engine (E8M0 above {E8M0_MAXIMO_KERNEL})")
        self._gravar(alvo.arquivo, alvo.inicio + linha * alvo.bytes_linha, np.ascontiguousarray(peso))
        self._gravar(alvo.escala.arquivo, alvo.escala.inicio + linha * alvo.escala.bytes_linha, np.ascontiguousarray(escala))

    def _gravar_estado(self) -> None:
        """Põe os dados no disco e depois o estado, para o estado nunca prometer o que não foi gravado.

        @return None
        @llmdoc Copia o estado antes de descarregar os arquivos: o que as outras threads terminarem no meio fica para a próxima.
        """
        with self._trava:
            copia = json.dumps(self.estado)
            por_arquivo = {aberto.name: aberto for aberto in self._abertos}
        for aberto in por_arquivo.values():
            os.fsync(aberto.fileno())
        provisorio = self._caminho_estado.with_suffix(".tmp")
        with provisorio.open("w", encoding="utf-8") as arquivo:
            arquivo.write(copia)
            arquivo.flush()
            os.fsync(arquivo.fileno())
        os.replace(provisorio, self._caminho_estado)

    def _rodar(self, indices: list[int], rotulo: str) -> None:
        """Executa janelas em paralelo.

        @param indices Janelas a fazer. @param rotulo Texto da barra.
        @return None
        @throws Exception O primeiro erro de uma janela, com o estado das outras gravado.
        """
        progresso = Progresso(rotulo, sum(self._custos[i] for i in indices))
        lut = construir_lut_fp8_bf16(self.estado["escala"])

        def uma(indice: int) -> None:
            if self._parar.is_set():
                return
            amax = self._converter(self.janelas[indice], lut)
            with self._trava:
                self.estado["feitas"].append(indice)
                self.estado["amax"] = max(self.estado["amax"], amax)
            progresso.avancar(self._custos[indice])

        acabou = threading.Event()

        def registrar() -> None:
            while not acabou.wait(INTERVALO_ESTADO_S):
                self._gravar_estado()

        registro = threading.Thread(target=registrar, daemon=True)
        registro.start()
        try:
            with ThreadPoolExecutor(TRABALHADORES) as grupo:
                futuros = [grupo.submit(uma, i) for i in indices]
                try:
                    # No Windows, uma espera sem prazo não deixa o Ctrl+C chegar.
                    faltam = futuros
                    while faltam:
                        prontos, faltam = wait(faltam, timeout=0.5, return_when=FIRST_EXCEPTION)
                        if any(f.exception() for f in prontos):
                            break
                finally:
                    if any(not f.done() for f in futuros) or any(f.done() and f.exception() for f in futuros):
                        self._parar.set()
        finally:
            acabou.set()
            registro.join()
            self._gravar_estado()
        progresso.terminar()
        for f in futuros:
            f.result()

    def executar(self) -> None:
        """Converte tudo o que falta e grava a escala da tabela n-gram.

        @return None
        @throws ValueError Origem que mudou durante a conversão.
        @throws Exception O primeiro erro; rodar de novo continua de onde parou.
        @llmdoc Chamado com a trava da pasta: relê o estado, que outra importação pode ter avançado depois do plano. A tabela é
                convertida com a escala do modelo base numa leitura só. Se o maior valor dela não couber nessa
                escala, ou a desperdiçar pela metade, a tabela é refeita com a escala da receita.
        """
        self._ler_estado()
        self.criar_arquivos()
        ngram = [i for i, janela in enumerate(self.janelas) if any(
            self.leiaute.alvos[t.alvo].dtype == "F8_E4M3" and b.tipo != "F8_E4M3" for b, _, _ in janela
            for t in self._por_bruto[id(b)])]
        try:
            feitas = set(self.estado["feitas"])
            self._rodar([i for i in range(len(self.janelas)) if i not in feitas], "converting")
            if ngram:
                valor = float(bf16_para_f32(np.array([self.estado["escala"]], np.uint16))[0])
                uso = self.estado["amax"] / float(FP8_E4M3_MAXIMO) / valor
                if not 0.5 <= uso <= 1.01:
                    refazer = set(ngram)
                    self.estado["escala"] = escala_fp8_por_tensor_u16(self.estado["amax"])
                    self.estado["feitas"] = [i for i in self.estado["feitas"] if i not in refazer]
                    self._rodar(ngram, "n-gram table with its own scale")
                alvo = next(a for n, a in self.leiaute.alvos.items() if n.endswith("ngram_embedding.weight_scale"))
                self._gravar(alvo.arquivo, alvo.inicio, np.array([self.estado["escala"]], np.uint16))
                self._gravar_estado()
            self._conferir_origem()
        finally:
            for aberto in self._abertos:
                aberto.close()

    def _conferir_origem(self) -> None:
        """Confere que os arquivos lidos ainda são os do plano: um que mudou no meio deixaria tensores de duas versões.

        @return None
        @throws ValueError Arquivo que mudou ou sumiu; rodar de novo recomeça, porque a assinatura é outra.
        """
        usados: dict[int, tuple[object, set[str]]] = {}
        for janela in self.janelas:
            fonte, arquivo = janela[0][0].fonte, janela[0][0].arquivo
            usados.setdefault(id(fonte), (fonte, set()))[1].add(arquivo)
        for fonte, nomes in usados.values():
            atuais = fonte.atuais(sorted(nomes))
            for nome in sorted(nomes):
                if nome not in atuais or atuais[nome].conteudo != fonte.arquivos[nome].conteudo:
                    raise ValueError(f"{nome} changed in {fonte.rotulo.split('|')[0]} during the import: run the same command to "
                                     "convert it again")

    @property
    def falta(self) -> int:
        """Bytes da origem que faltam ler. @return int Soma das janelas não feitas."""
        feitas = set(self.estado["feitas"])
        return sum(c for i, c in enumerate(self._custos) if i not in feitas)

    @property
    def falta_gravar(self) -> int:
        """Bytes da saída que faltam gravar.

        @return int O total menos o que as janelas feitas gravaram.
        @llmdoc O tamanho dos arquivos não serve: eles nascem esparsos, já com o tamanho final.
        """
        gravados = 0
        for i in self.estado["feitas"]:
            for bruto, a, z in self.janelas[i]:
                for t in self._por_bruto[id(bruto)]:
                    alvo, linhas = self.leiaute.alvos[t.alvo], max(0, min(z, t.linha + t.linhas) - max(a, t.linha))
                    junto = alvo.escala is not None and bruto.tipo != alvo.dtype
                    gravados += linhas * (alvo.bytes_linha + (alvo.escala.bytes_linha if junto else 0))
        return self.leiaute.total - gravados

    @property
    def falta_reservar(self) -> int:
        """Espaço livre que a conversão ainda vai ocupar. @return int Zero se o disco já reservou o tamanho final."""
        return 0 if self.estado["reservado"] else self.falta_gravar

    def resumo(self) -> str:
        """Texto com o tamanho do trabalho. @return str Em inglês."""
        return f"{self.falta / GIB:.1f} GiB to read, {self.falta_gravar / GIB:.1f} GiB to write"
