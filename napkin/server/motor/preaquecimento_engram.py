"""Pré-aquecimento, pelo servidor, do cache de arquivos com as páginas Engram dos pedaços do prompt (frente E16).

Responsabilidades:
- Ler do checkpoint (índice safetensors, cabeçalhos dos shards e `config.json`) o mapa da tabela n-gram FP8 da PLE: as
  constantes do hash, o EOS do n-grama e a faixa de cada shard no arquivo, com as mesmas conferências da `TabelaPLE`
  do HOST (engram_sincrono.h).
- Calcular os ids n-gram de um trecho do prompt com a conta do `ids_ngram` do HOST (tokens anteriores reais e o
  contexto {EOS, EOS} antes do token 0, que é o `contexto_` inicial da requisição no modo serve).
- Converter os ids em faixas de páginas de 4 KiB dos shards e pedir essas páginas ao sistema, sem copiar nada:
  `PrefetchVirtualMemory` sobre uma vista só leitura no Windows (o mesmo pedido de `TabelaPLE::pre_carregar`) e
  `posix_fadvise(WILLNEED)` fora dele, em até 16 fatias paralelas com prioridade abaixo do normal.
- Conduzir, numa thread por requisição, o pré-aquecimento pedaço a pedaço: o pedaço i só começa quando o servidor
  libera, ao enviar a linha do pedaço i − ADIANTE_PEDACOS (ou na abertura, para os pedaços 0..ADIANTE_PEDACOS), e
  devolver um recibo por pedaço.

@package napkin.server.motor
@llmdoc Frente E16-ENGRAM-PREAQUECIMENTO (26/11/2026), fase 2 da E12-ENGRAM-FRIO. Com o cache de arquivos frio, cada
        linha Engram (ex.: 128 B no Qwen4-35B-A3B, 160 B no Qwen3.8-Flash-Next) custa cerca de 4,6 a 5 µs contra cerca de
        1 µs quente [M, E12], e o HOST só conhece os
        tokens de um pedaço de 8192 quando a linha `bloco` dele chega; o sub-bloco 0 de cada pedaço fica frio e no
        caminho crítico. O servidor conhece o prompt inteiro desde a tokenização, então esta thread pede ao sistema as
        páginas do pedaço seguinte enquanto o atual roda na GPU (e as dos primeiros pedaços durante o preparo da
        troca). O processo do servidor não é o processo que lê (o residente carrega a DLL), mas a vista de dados de
        um arquivo é a mesma para todos os processos que o mapeiam: a página trazida aqui é achada em memória pelo
        `TabelaPLE::ler_linhas` da DLL. Nada aqui escreve em arquivo, em pipe ou no protocolo: tokens, plano, argv e
        linhas enviadas não mudam, então os bits são iguais por construção. Os ids pedidos são todos os do pedaço (um
        superconjunto das faltas: o nível quente da GPU não é visível ao servidor). Falha de E/S do pedido é
        consultiva, como no HOST, e vai contada no recibo; erro de lógica (id fora da tabela, token inválido) encerra
        a thread e vai no recibo como `erro`, sem tocar a requisição.
"""

from __future__ import annotations

from array import array
import concurrent.futures
import json
import os
import struct
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

CABECAS = 16
CABECAS_POR_ORDEM = 8
ALINHAMENTO_LARGURA = 16
NGRAM = 3
PAGINA = 4096
PREFIXO = "model.language_model.layers.1.ple.ple_embedding."
CABECALHO_MAXIMO = 64 << 20
MASCARA_64 = (1 << 64) - 1
TOKENS_SUBBLOCO = 2048
FATIAS_MAXIMAS = 16
FAIXAS_MINIMAS_POR_FATIA = 256
MARGEM_LIVRE_TABELA_INTEIRA_BYTES = 12 << 30
BLOCO_TABELA_FUNDO_BYTES = 32 << 20
PEDIDO_POSIX_BYTES = 128 << 10  # a menor janela de leitura antecipada usual do Linux (read_ahead_kb = 128)
PAUSA_OCUPADO_FUNDO_S = 0.05
VAR_PREAQUECER_TABELA_ENGRAM = "NAPKIN_PREAQUECER_TABELA_ENGRAM"
# @llmdoc Pedaços pré-aquecidos à frente do pedaço que a GPU está rodando. Com 1, na abertura da troca os pedaços 0 e 1
#   são liberados (o preparo da troca, de 16 a 30 s [M, SERVIDOR-HTTP-1170], cobre os dois) e, ao enviar a linha do
#   pedaço i, o pedaço i + 1 é liberado. Um pedaço de 8192 tokens pede no máximo 131.072 ids, cerca de 512 MiB de
#   páginas na lista standby; mais adiante, as páginas ficariam expostas por mais tempo ao despejo que a E12 mediu
#   entre trocas longas.
ADIANTE_PEDACOS = 1


class ConstantesPLE:
    """Constantes do hash n-gram lidas do checkpoint.

    @llmdoc Espelho do `ConstantesPLE` do HOST: 3 multiplicadores, 16 tamanhos e 16 deslocamentos (contíguos) e a soma
            dos tamanhos, que é o número de linhas lógicas.
    """

    def __init__(self, multiplicadores: list[int], tamanhos: list[int], deslocamentos: list[int]):
        """Confere e guarda as constantes.

        @param multiplicadores 3 inteiros I64.
        @param tamanhos 16 tamanhos de vocabulário por cabeça.
        @param deslocamentos 16 deslocamentos por cabeça.
        @return None
        @throws ValueError quantidade errada, tamanho não positivo ou deslocamento não contíguo (a mesma recusa de
                `TabelaPLE::abrir`).
        @llmdoc Os deslocamentos têm de ser a soma dos tamanhos anteriores.
        """
        if len(multiplicadores) != NGRAM or len(tamanhos) != CABECAS or len(deslocamentos) != CABECAS:
            raise ValueError("PLE constants with a count outside the contract")
        linhas = 0
        for cabeca in range(CABECAS):
            if tamanhos[cabeca] <= 0 or deslocamentos[cabeca] != linhas:
                raise ValueError("inconsistent PLE constants (size or offset) in head %d" % cabeca)
            linhas += tamanhos[cabeca]
        self.multiplicadores = list(multiplicadores)
        self.tamanhos = list(tamanhos)
        self.deslocamentos = list(deslocamentos)
        self.linhas = linhas


def pode_preaquecer(pasta: str | os.PathLike) -> bool:
    """Diz se há o que pré-aquecer: o checkpoint tem a tabela n-gram da PLE e o NumPy está instalado.

    @param pasta pasta do checkpoint.
    @return bool falso no Mistral 5, que não tem Engram, em pasta sem índice, que o motor recusa ao carregar, e sem NumPy.
    @throws OSError índice ilegível.
    @llmdoc Procura o nome do shard 0 no texto do índice, sem interpretar o JSON. O NumPy só é importado nos modelos com a
            tabela, e aqui, para o caminho de texto carregar sem ele. Sem NumPy, avisa no stderr: o motor lê as mesmas
            linhas sozinho, só que mais tarde.
    """
    indice = Path(pasta) / "model.safetensors.index.json"
    if not indice.is_file() or PREFIXO + "ngram_embedding.shard_0.weight" not in indice.read_text(encoding="utf-8"):
        return False
    try:
        import numpy  # noqa: F401
    except ImportError as erro:
        print("napkin: Engram prewarm is off because NumPy cannot be imported (%s); long new prompts may start slower"
              % erro, file=sys.stderr, flush=True)
        return False
    return True


def _com_sinal(valor: int) -> int:
    """Lê 64 bits sem sinal como inteiro com sinal (complemento de dois).

    @param valor inteiro em [0, 2^64).
    @return int em [−2^63, 2^63).
    @llmdoc O `std::memcpy(&com_sinal, &misto, 8)` do HOST.
    """
    return valor - (1 << 64) if valor >> 63 else valor


def ids_ngram_token(k: ConstantesPLE, anterior2: int, anterior1: int, token: int, eos: int) -> list[int]:
    """Os 16 ids n-gram de um token, na ordem das cabeças.

    @param k constantes do hash.
    @param anterior2 token duas posições antes (ou o contexto mais antigo).
    @param anterior1 token imediatamente anterior (ou o contexto mais novo).
    @param token token da posição.
    @param eos token que interrompe o n-grama.
    @return list[int] ids globais das cabeças 0..15 (cabeça = (ordem − 1)·8 + h).
    @throws ValueError token ou anterior negativo.
    @llmdoc Conta do `ids_ngram` do HOST: misto = token·m0 ⊕ anterior1·m1, ids das cabeças 0..7; depois
            misto ⊕= anterior2·m2 (EOS se anterior1 ou anterior2 for EOS), ids das cabeças 8..15; produtos e ⊕ em 64
            bits sem sinal, e id = (misto com sinal) mod tamanho (resto não negativo, o mesmo do `%` do Python) +
            deslocamento. Quando anterior1 é EOS, o termo de ordem 1 já vale EOS·m1, como no HOST.
    """
    if token < 0 or anterior1 < 0 or anterior2 < 0:
        raise ValueError("negative n-gram token")
    m0, m1, m2 = (m & MASCARA_64 for m in k.multiplicadores)
    misto = (token * m0) & MASCARA_64
    misto ^= (anterior1 * m1) & MASCARA_64
    sinal = _com_sinal(misto)
    ids = [sinal % k.tamanhos[h] + k.deslocamentos[h] for h in range(CABECAS_POR_ORDEM)]
    vivo = anterior1 != eos and anterior2 != eos
    misto ^= ((anterior2 if vivo else eos) * m2) & MASCARA_64
    sinal = _com_sinal(misto)
    ids.extend(sinal % k.tamanhos[c] + k.deslocamentos[c] for c in range(CABECAS_POR_ORDEM, CABECAS))
    return ids


def ids_ngram_trecho(k: ConstantesPLE, tokens: list[int] | array | np.ndarray, inicio: int, fim: int,
                     eos: int) -> np.ndarray:
    """Ids n-gram distintos, em ordem crescente, dos tokens [inicio, fim) do prompt.

    @param k constantes do hash.
    @param tokens prompt inteiro (`list[int]`, `array('q')` ou `np.ndarray`).
    @param inicio primeiro token do trecho.
    @param fim um depois do último token do trecho.
    @param eos token que interrompe o n-grama.
    @return np.ndarray ids I64 distintos ordenados.
    @throws ValueError trecho vazio ou fora do prompt, ou token negativo.
    @llmdoc A conta de ids_ngram_token no trecho inteiro de uma vez: aceita buffer C contíguo (`array('q')` ou
            `np.ndarray`) para evitar conversão de `PyLong` sob o GIL durante o prefill. Os anteriores vêm do próprio
            prompt; antes do token 0 o contexto é `{EOS, EOS}` (`contexto_` inicial do `modo_serve.h`), de modo que o
            resultado é idêntico à partição do HOST em linhas, sub-blocos e recortes de 64.
    """
    import numpy as np

    if not 0 <= inicio < fim <= len(tokens):
        raise ValueError("n-gram span outside the prompt: [%d, %d) of %d" % (inicio, fim, len(tokens)))
    faltam_eos = max(0, 2 - inicio)
    fatia_ini = max(0, inicio - 2)
    if isinstance(tokens, np.ndarray) and tokens.dtype == np.int64:
        corpo = tokens[fatia_ini:fim]
        trecho = np.concatenate((np.full(faltam_eos, eos, dtype=np.int64), corpo)) if faltam_eos else corpo
    elif isinstance(tokens, array) and tokens.typecode == "q":
        vista = np.frombuffer(tokens, dtype=np.int64)[fatia_ini:fim]
        trecho = np.concatenate((np.full(faltam_eos, eos, dtype=np.int64), vista)) if faltam_eos else vista
    else:
        trecho = np.array([eos] * faltam_eos + list(tokens[fatia_ini:fim]), dtype=np.int64)
    if trecho.min() < 0:
        raise ValueError("negative n-gram token")
    anterior2, anterior1, token = (trecho[d:d + fim - inicio].astype(np.uint64) for d in range(3))
    m0, m1, m2 = (np.uint64(m & MASCARA_64) for m in k.multiplicadores)
    tamanhos = getattr(k, "_tamanhos_np", None)
    deslocamentos = getattr(k, "_deslocamentos_np", None)
    if tamanhos is None or deslocamentos is None:
        tamanhos, deslocamentos = np.array(k.tamanhos, np.int64), np.array(k.deslocamentos, np.int64)
        k._tamanhos_np, k._deslocamentos_np = tamanhos, deslocamentos
    bigrama = token * m0 ^ anterior1 * m1
    vivo = (anterior1 != eos) & (anterior2 != eos)
    trigrama = bigrama ^ np.where(vivo, anterior2, np.uint64(eos)) * m2
    ids = [misto.view(np.int64)[:, None] % tamanhos[parte] + deslocamentos[parte]
           for misto, parte in ((bigrama, slice(CABECAS_POR_ORDEM)), (trigrama, slice(CABECAS_POR_ORDEM, CABECAS)))]
    return np.unique(np.concatenate(ids, axis=None))


def ler_cabecalho_shard(caminho: Path) -> dict:
    """Cabeçalho de um shard safetensors.

    @param caminho arquivo do shard.
    @return dict nome -> {"dtype", "forma", "inicio", "bytes"} (sem `__metadata__`); inicio é absoluto no arquivo.
    @throws ValueError cabeçalho vazio, acima de 64 MiB, truncado ou com data_offsets inválidos; OSError arquivo
            ilegível.
    @llmdoc Mesmo formato e mesmas recusas do `ler_cabecalho_shard` do HOST: 8 bytes do tamanho (u64 little-endian), o
            JSON, e data_offsets relativos ao fim do cabeçalho.
    """
    with open(caminho, "rb") as arquivo:
        bruto = arquivo.read(8)
        if len(bruto) != 8:
            raise ValueError("invalid safetensors header: %s" % caminho)
        tamanho = struct.unpack("<Q", bruto)[0]
        if not tamanho or tamanho > CABECALHO_MAXIMO:
            raise ValueError("invalid safetensors header: %s" % caminho)
        texto = arquivo.read(tamanho)
        if len(texto) != tamanho:
            raise ValueError("truncated safetensors header: %s" % caminho)
    tensores = {}
    for nome, valor in json.loads(texto).items():
        if nome == "__metadata__":
            continue
        deslocamentos = valor["data_offsets"]
        if len(deslocamentos) != 2 or deslocamentos[0] < 0 or deslocamentos[1] < deslocamentos[0]:
            raise ValueError("invalid data_offsets: %s" % nome)
        tensores[nome] = {"dtype": valor["dtype"], "forma": [int(d) for d in valor["shape"]],
                          "inicio": 8 + tamanho + deslocamentos[0], "bytes": deslocamentos[1] - deslocamentos[0]}
    return tensores


class MapaTabelaPLE:
    """Mapa da tabela n-gram FP8 da PLE nos arquivos do checkpoint (sem mapear nem ler as linhas).

    @llmdoc Espelho de `TabelaPLE::abrir` do HOST: shards `ngram_embedding.shard_<s>.weight` numerados de 0 sem buraco,
            FP8 E4M3 [L, W] (com W > 0 múltiplo de 16 lido do shard 0 e idêntico em todos os shards, ex.: 128 no
            Qwen4-35B-A3B e 160 no Qwen3.8-Flash-Next), intermediários com o L do shard 0, o último com no máximo esse
            L, e Σ L ≥ linhas lógicas; o id global r está no shard r // L, linha r % L.
    """

    def __init__(self, pasta: str | os.PathLike):
        """Lê índice, constantes, EOS e faixas dos shards.

        @param pasta pasta do checkpoint (C:\\mk395\\pesos no Windows).
        @return None
        @throws ValueError índice, cabeçalho, constantes, shard ou EOS fora do contrato; OSError arquivo ilegível.
        @llmdoc Lê só o índice, os cabeçalhos, os três vetores I64 das constantes e o `config.json`. O EOS do n-grama é
                o `text_config.eos_token_id`, o mesmo `eos_token_id` do config que o HOST passa à PLE.
        """
        self.pasta = Path(pasta)
        mapa = json.loads((self.pasta / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        cabecalhos = {}

        def tensor(nome: str) -> tuple[str, dict]:
            """Arquivo e metadados de um tensor, com a faixa conferida contra o tamanho do arquivo.

            @param nome nome do tensor no índice.
            @return tuple[str, dict] arquivo (relativo à pasta) e metadados.
            @throws ValueError tensor ausente do índice ou do cabeçalho, ou faixa além do fim do arquivo.
            @llmdoc Confere primeiro o início e depois os bytes restantes, como o HOST.
            """
            if nome not in mapa:
                raise ValueError("tensor missing from the index: %s" % nome)
            arquivo = mapa[nome]
            if arquivo not in cabecalhos:
                cabecalhos[arquivo] = (ler_cabecalho_shard(self.pasta / arquivo),
                                       os.path.getsize(self.pasta / arquivo))
            tensores, tamanho = cabecalhos[arquivo]
            if nome not in tensores:
                raise ValueError("tensor missing from the header of %s: %s" % (arquivo, nome))
            meta = tensores[nome]
            if meta["inicio"] > tamanho or meta["bytes"] > tamanho - meta["inicio"]:
                raise ValueError("tensor past the end of the file: %s" % nome)
            return arquivo, meta

        def vetor(sufixo: str, n: int) -> list[int]:
            """Vetor I64 das constantes.

            @param sufixo nome do tensor depois do PREFIXO.
            @param n quantidade esperada.
            @return list[int]
            @throws ValueError tipo ou forma fora do contrato.
            @llmdoc Leitura bufferizada de 8·n bytes.
            """
            arquivo, meta = tensor(PREFIXO + sufixo)
            if meta["dtype"] != "I64" or meta["forma"] != [n] or meta["bytes"] != 8 * n:
                raise ValueError("PLE constant outside the contract: %s" % sufixo)
            with open(self.pasta / arquivo, "rb") as leitor:
                leitor.seek(meta["inicio"])
                return list(struct.unpack("<%dq" % n, leitor.read(8 * n)))

        self.constantes = ConstantesPLE(vetor("layer_multipliers", NGRAM), vetor("ngram_heads_vocab_sizes", CABECAS),
                                        vetor("ngram_heads_offsets", CABECAS))
        self.arquivos: list[Path] = []
        self.tamanhos_arquivos: list[int] = []
        self.shards: list[tuple[int, int, int]] = []
        self.largura: int = 0
        indice_arquivo = {}
        cobertas = 0
        base = PREFIXO + "ngram_embedding.shard_"
        while base + "%d.weight" % len(self.shards) in mapa:
            indice_shard = len(self.shards)
            arquivo, meta = tensor(base + "%d.weight" % indice_shard)
            forma = meta["forma"]
            if meta["dtype"] != "F8_E4M3" or len(forma) != 2 or forma[0] <= 0 or forma[1] <= 0:
                raise ValueError("PLE shard %d outside FP8 E4M3 [L, W]" % indice_shard)
            largura_shard = forma[1]
            if not self.largura:
                if largura_shard % ALINHAMENTO_LARGURA != 0:
                    raise ValueError(
                        "PLE shard 0 width %d is not a multiple of %d" % (largura_shard, ALINHAMENTO_LARGURA)
                    )
                self.largura = largura_shard
            elif largura_shard != self.largura:
                raise ValueError(
                    "PLE shard %d width %d differs from shard 0 width %d"
                    % (indice_shard, largura_shard, self.largura)
                )
            if meta["bytes"] != forma[0] * self.largura:
                raise ValueError("PLE shard %d outside FP8 E4M3 [L, %d]" % (indice_shard, self.largura))
            if arquivo not in indice_arquivo:
                indice_arquivo[arquivo] = len(self.arquivos)
                self.arquivos.append(self.pasta / arquivo)
                self.tamanhos_arquivos.append(int(cabecalhos[arquivo][1]))
            self.shards.append((indice_arquivo[arquivo], meta["inicio"], forma[0]))
            cobertas += forma[0]
        if not self.shards or not self.largura:
            raise ValueError("PLE table without shards")
        self.linhas_shard = self.shards[0][2]
        if any(linhas != self.linhas_shard for _, _, linhas in self.shards[:-1]):
            raise ValueError("unequal intermediate PLE shards")
        if self.shards[-1][2] > self.linhas_shard or cobertas < self.constantes.linhas:
            raise ValueError("PLE shards do not cover the logical rows")
        configuracao = json.loads((self.pasta / "config.json").read_text(encoding="utf-8"))
        eos = configuracao.get("text_config", {}).get("eos_token_id")
        if not isinstance(eos, int) or isinstance(eos, bool) or eos < 0:
            raise ValueError("config.json without a non-negative integer text_config.eos_token_id")
        self.eos = eos

    def localizar(self, identificador: int) -> tuple[int, int]:
        """Arquivo e deslocamento absoluto da linha de um id.

        @param identificador id global.
        @return tuple[int, int] índice em `arquivos` e deslocamento em bytes.
        @throws ValueError id fora das linhas lógicas ou além do shard (a recusa de `TabelaPLE::shard`).
        @llmdoc Mesma conta de `TabelaPLE::localizar`.
        """
        if identificador < 0 or identificador >= self.constantes.linhas:
            raise ValueError("PLE id outside the logical rows: %d" % identificador)
        shard, linha = divmod(identificador, self.linhas_shard)
        if shard >= len(self.shards) or linha >= self.shards[shard][2]:
            raise ValueError("PLE id past the shards: %d" % identificador)
        arquivo, inicio, _ = self.shards[shard]
        return arquivo, inicio + linha * self.largura

    def faixas(self, ids: np.ndarray) -> tuple[np.ndarray, int]:
        """Faixas de páginas de 4 KiB que contêm as linhas dos ids.

        @param ids ids globais (I64).
        @return tuple (I64 [faixas][3] de arquivo, deslocamento da primeira página e bytes, em ordem; páginas distintas).
        @throws ValueError id fora das linhas lógicas ou além do shard, como em localizar.
        @llmdoc Uma linha de `self.largura` bytes que cruza bordas de página leva todas as páginas abrangidas, como em
                `TabelaPLE::pre_carregar`; páginas repetidas saem uma vez e páginas vizinhas do mesmo arquivo viram uma
                faixa só.
        """
        import numpy as np

        ids = np.asarray(ids, np.int64)
        for extremo in (ids.min(), ids.max()):
            self.localizar(int(extremo))
        shards_np = getattr(self, "_shards_np", None)
        if shards_np is None:
            shards_np = np.array(self.shards, np.int64)
            self._shards_np = shards_np
        arquivo, inicio, _ = shards_np[ids // self.linhas_shard].T
        deslocamento = inicio + ids % self.linhas_shard * self.largura
        primeira, ultima = deslocamento // PAGINA, (deslocamento + self.largura - 1) // PAGINA
        # Arquivo nos bits altos, com um vão entre arquivos: páginas de arquivos diferentes nunca são vizinhas.
        chaves = np.unique(np.concatenate([(arquivo << 40 | primeira + d)[primeira + d <= ultima]
                                           for d in range(int((ultima - primeira).max()) + 1)]))
        comecos = np.flatnonzero(np.diff(chaves, prepend=-2) != 1)
        quantidades = np.diff(comecos, append=len(chaves))
        faixas = np.stack([chaves[comecos] >> 40, (chaves[comecos] & (1 << 40) - 1) * PAGINA, quantidades * PAGINA], 1)
        return faixas, len(chaves)

    def bytes_totais(self) -> int:
        """Total lógico em bytes de todos os shards `fp8_ngram` da tabela PLE.

        @return int soma de `linhas * largura` nos shards mapeados.
        @llmdoc No Qwen4-35B-A3B vale ~20,48 GB (`33` shards); usado para decidir o aquecimento sequencial em fundo.
        """
        return sum(int(linhas) * int(self.largura) for _, _, linhas in self.shards)

    def faixas_sequenciais_tabela(self, bloco_bytes: int = BLOCO_TABELA_FUNDO_BYTES) -> list[np.ndarray]:
        """Divide toda a tabela PLE em blocos sequenciais alinhados a 4 KiB dentro dos limites reais de cada arquivo.

        @param bloco_bytes tamanho máximo (múltiplo de `PAGINA`) de cada pedido sequencial ao sistema.
        @return list[np.ndarray] lista de matrizes I64 `[1, 3]` `(arquivo, deslocamento, bytes)` em ordem física.
        @throws ValueError `bloco_bytes` menor que uma página de 4 KiB.
        @llmdoc Garante `deslocamento + bytes <= tamanho_do_arquivo` na última página de cada shard, evitando faixa fora
                da vista mapeada em `MapViewOfFile` / `PrefetchVirtualMemory` e permitindo cancelamento cooperativo a
                cada `bloco_bytes` (~32 MiB = ~5–8 ms em NVMe).
        """
        import numpy as np

        if bloco_bytes < PAGINA:
            raise ValueError("bloco_bytes must be at least one 4 KiB page: %d" % bloco_bytes)
        passo = (int(bloco_bytes) // PAGINA) * PAGINA
        intervalos_por_arq: dict[int, list[tuple[int, int]]] = {}
        for arq_idx, inicio, linhas in self.shards:
            tam_tensor = int(linhas) * int(self.largura)
            if tam_tensor <= 0:
                continue
            ini_alinhado = (int(inicio) // PAGINA) * PAGINA
            fim_bruto = ((int(inicio) + tam_tensor + PAGINA - 1) // PAGINA) * PAGINA
            fim_alinhado = min(fim_bruto, int(self.tamanhos_arquivos[arq_idx]))
            if fim_alinhado > ini_alinhado:
                intervalos_por_arq.setdefault(int(arq_idx), []).append((ini_alinhado, fim_alinhado))

        blocos: list[np.ndarray] = []
        for arq_idx in sorted(intervalos_por_arq):
            intervalos = sorted(intervalos_por_arq[arq_idx])
            fundidos: list[tuple[int, int]] = []
            for ini, fim in intervalos:
                if fundidos and ini <= fundidos[-1][1]:
                    fundidos[-1] = (fundidos[-1][0], max(fundidos[-1][1], fim))
                else:
                    fundidos.append((ini, fim))
            for ini, fim in fundidos:
                cursor = ini
                while cursor < fim:
                    tam = min(passo, fim - cursor)
                    blocos.append(np.array([[arq_idx, cursor, tam]], dtype=np.int64))
                    cursor += tam
        return blocos


class PedidoPaginasWin32:
    """Pede páginas ao Windows por PrefetchVirtualMemory sobre vistas só leitura dos shards.

    @llmdoc Mesma abertura de `mapear` do HOST (CreateFileW com acesso aleatório e FILE_SHARE_READ, CreateFileMappingW
            PAGE_READONLY, MapViewOfFile FILE_MAP_READ): o pedido traz as páginas para a memória (lista standby) sem
            pô-las no conjunto de trabalho deste processo e sem escrever nada. As vistas ficam abertas até `fechar`.
    """

    def __init__(self, arquivos: list[Path]):
        """Abre e mapeia os arquivos.

        @param arquivos shards da tabela, na ordem do mapa.
        @return None
        @throws RuntimeError fora do Windows; OSError abertura ou mapeamento recusado (o que já foi aberto é fechado).
        @llmdoc HANDLE e ponteiros declarados com 64 bits em todas as assinaturas.
        """
        if os.name != "nt":
            raise RuntimeError("PedidoPaginasWin32 requires the Windows Python")
        import ctypes
        from ctypes import wintypes

        class FaixaMemoria(ctypes.Structure):
            """WIN32_MEMORY_RANGE_ENTRY.

            @llmdoc Endereço virtual e bytes de uma faixa.
            """

            _fields_ = [("VirtualAddress", ctypes.c_void_p), ("NumberOfBytes", ctypes.c_size_t)]

        self._ctypes, self._FaixaMemoria = ctypes, FaixaMemoria
        api = ctypes.WinDLL("kernel32", use_last_error=True)
        contratos = {
            "CreateFileW": ([wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                             wintypes.DWORD, wintypes.HANDLE], wintypes.HANDLE),
            "CreateFileMappingW": ([wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                                    wintypes.LPCWSTR], wintypes.HANDLE),
            "MapViewOfFile": ([wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t],
                              ctypes.c_void_p),
            "UnmapViewOfFile": ([ctypes.c_void_p], wintypes.BOOL),
            "CloseHandle": ([wintypes.HANDLE], wintypes.BOOL),
            "GetCurrentProcess": ([], wintypes.HANDLE),
            "GetCurrentThread": ([], wintypes.HANDLE),
            "SetThreadPriority": ([wintypes.HANDLE, ctypes.c_int], wintypes.BOOL),
            "PrefetchVirtualMemory": ([wintypes.HANDLE, ctypes.c_size_t, ctypes.POINTER(FaixaMemoria), wintypes.ULONG],
                                      wintypes.BOOL),
        }
        for nome, (argumentos, retorno) in contratos.items():
            funcao = getattr(api, nome)
            funcao.argtypes, funcao.restype = argumentos, retorno
        self._api = api
        self._vistas: list[tuple[int, int, int]] = []
        invalido = ctypes.c_void_p(-1).value
        try:
            for caminho in arquivos:
                arquivo = api.CreateFileW(str(caminho), 0x80000000, 0x1, None, 3, 0x80 | 0x10000000, None)
                if arquivo is None or arquivo == invalido:
                    raise OSError(ctypes.get_last_error(), "CreateFileW %s" % caminho)
                mapa = api.CreateFileMappingW(arquivo, None, 0x02, 0, 0, None)
                if not mapa:
                    codigo = ctypes.get_last_error()
                    api.CloseHandle(arquivo)
                    raise OSError(codigo, "CreateFileMappingW %s" % caminho)
                base = api.MapViewOfFile(mapa, 0x0004, 0, 0, 0)
                if not base:
                    codigo = ctypes.get_last_error()
                    api.CloseHandle(mapa)
                    api.CloseHandle(arquivo)
                    raise OSError(codigo, "MapViewOfFile %s" % caminho)
                self._vistas.append((arquivo, mapa, base))
            import numpy as np
            self._bases_np: np.ndarray | None = np.array([b for _a, _m, b in self._vistas], np.int64)
        except BaseException:
            self.fechar()
            raise

    def baixar_prioridade(self) -> None:
        """Baixa a prioridade da thread atual para abaixo do normal.

        @return None
        @throws OSError prioridade recusada pelo Windows.
        @llmdoc A prioridade das leitoras de `TabelaPLE::ler_linhas`. Não usa o modo de fundo, que baixaria também a
                prioridade das páginas trazidas e as deixaria mais expostas ao despejo.
        """
        if not self._api.SetThreadPriority(self._api.GetCurrentThread(), -1):
            raise OSError(self._ctypes.get_last_error(), "SetThreadPriority")

    def pedir(self, faixas: np.ndarray) -> int:
        """Pede ao sistema as páginas das faixas numa chamada só.

        @param faixas I64 [n][3] de arquivo, deslocamento e bytes.
        @return int 0 com o pedido aceito, ou o código Win32 da recusa (consultiva, como no HOST).
        @llmdoc Uma chamada de PrefetchVirtualMemory por fatia, como a de `TabelaPLE::pre_carregar`.
        """
        import numpy as np

        bases = self._bases_np
        if bases is None or not len(bases):
            raise RuntimeError("PLE shard views are already closed")
        # WIN32_MEMORY_RANGE_ENTRY são dois inteiros de 64 bits: endereço e bytes.
        entradas = np.stack([bases[faixas[:, 0]] + faixas[:, 1], faixas[:, 2]], 1)
        ponteiro = entradas.ctypes.data_as(self._ctypes.POINTER(self._FaixaMemoria))
        if self._api.PrefetchVirtualMemory(self._api.GetCurrentProcess(), len(faixas), ponteiro, 0):
            return 0
        return self._ctypes.get_last_error() or -1

    def fechar(self) -> None:
        """Desfaz as vistas e fecha os HANDLEs.

        @return None
        @llmdoc Idempotente.
        """
        vistas, self._vistas = self._vistas, []
        self._bases_np = None
        for arquivo, mapa, base in vistas:
            self._api.UnmapViewOfFile(base)
            self._api.CloseHandle(mapa)
            self._api.CloseHandle(arquivo)


class PedidoPaginasPOSIX:
    """Pede páginas ao kernel por posix_fadvise(WILLNEED).

    @llmdoc Mesmo contrato do PedidoPaginasWin32; só os descritores ficam abertos até `fechar`. Cada faixa são uma ou mais
            chamadas ao sistema, que retomam o GIL ao sair: `pedir_em_fatias` usa uma fatia só com esta classe.
    """

    def __init__(self, arquivos: list[Path]):
        """Abre os arquivos só para leitura.

        @param arquivos shards da tabela, na ordem do mapa.
        @return None
        @throws OSError abertura recusada (o que já foi aberto é fechado).
        @llmdoc Nenhum mapeamento.
        """
        self._descritores: list[int] = []
        try:
            for caminho in arquivos:
                self._descritores.append(os.open(caminho, os.O_RDONLY))
        except BaseException:
            self.fechar()
            raise

    def baixar_prioridade(self) -> None:
        """Sem efeito fora do Windows (a prioridade POSIX é do processo inteiro).

        @return None
        @llmdoc Mantém a interface.
        """

    def pedir(self, faixas: np.ndarray) -> int:
        """Pede as páginas das faixas.

        @param faixas I64 [n][3] de arquivo, deslocamento e bytes.
        @return int 0, ou o errno da primeira recusa (consultiva).
        @llmdoc Uma chamada de posix_fadvise por PEDIDO_POSIX_BYTES: o kernel descarta, sem erro, o que passa da janela de
                leitura antecipada do disco.
        """
        for arquivo, deslocamento, tamanho in faixas.tolist():
            for parte in range(0, tamanho, PEDIDO_POSIX_BYTES):
                try:
                    os.posix_fadvise(self._descritores[arquivo], deslocamento + parte,
                                     min(PEDIDO_POSIX_BYTES, tamanho - parte), os.POSIX_FADV_WILLNEED)
                except OSError as erro:
                    return erro.errno or -1
        return 0

    def fechar(self) -> None:
        """Fecha os descritores.

        @return None
        @llmdoc Idempotente.
        """
        descritores, self._descritores = self._descritores, []
        for descritor in descritores:
            os.close(descritor)


def fatias_pedido(n: int) -> int:
    """Quantidade de fatias paralelas para n faixas.

    @param n faixas a pedir.
    @return int min(16, ⌈n/256⌉); 0 com n = 0.
    @llmdoc Com 16 pedidos juntos o NVMe já chega perto do limite dele; mais threads só disputariam o GIL.
    """
    if n <= 0:
        return 0
    return min(FATIAS_MAXIMAS, -(-n // FAIXAS_MINIMAS_POR_FATIA))


def pedir_em_fatias(pedido, faixas: np.ndarray,
                    executor: concurrent.futures.ThreadPoolExecutor | None = None,
                    fios_prioridade: set[int] | None = None,
                    trava_prioridade: threading.Lock | None = None) -> tuple[int, int, int]:
    """Pede as faixas em fatias contíguas paralelas e espera todas.

    @param pedido PedidoPaginasWin32 ou PedidoPaginasPOSIX.
    @param faixas faixas em ordem.
    @param executor pool persistente opcional (`PreaquecimentoEngram`), evitando `CreateThread` a cada sub-bloco.
    @param fios_prioridade conjunto de `ident` de threads do pool que já baixaram prioridade.
    @param trava_prioridade trava para `fios_prioridade`.
    @return tuple (fatias, fatias recusadas, último código de recusa ou 0).
    @throws OSError prioridade recusada numa fatia (o primeiro erro, depois de juntar todas as threads).
    @llmdoc A fatia 0 roda na thread chamadora (que já está abaixo do normal); as demais no pool persistente (quando
            fornecido) ou em threads próprias que baixam a prioridade antes de pedir. Com PedidoPaginasPOSIX é uma
            fatia só: são milhares de chamadas curtas, e várias threads disputariam o GIL entre si e com o servidor.
    """
    n = len(faixas)
    total = min(n, 1) if isinstance(pedido, PedidoPaginasPOSIX) else fatias_pedido(n)
    codigos = [0] * total
    erros: list[BaseException | None] = [None] * total

    def fatia(f: int) -> None:
        """Pede as faixas da fatia f.

        @param f índice da fatia.
        @return None
        @llmdoc Não lança: o erro vai para erros[f].
        """
        try:
            if f:
                if fios_prioridade is not None and trava_prioridade is not None:
                    ident = threading.get_ident()
                    if ident not in fios_prioridade:
                        pedido.baixar_prioridade()
                        with trava_prioridade:
                            fios_prioridade.add(ident)
                else:
                    pedido.baixar_prioridade()
            codigos[f] = pedido.pedir(faixas[n * f // total:n * (f + 1) // total])
        except BaseException as erro:
            erros[f] = erro

    if executor is not None and total > 1:
        futuros: list[concurrent.futures.Future] = []
        try:
            for f in range(1, total):
                futuros.append(executor.submit(fatia, f))
            fatia(0)
        finally:
            for fut in futuros:
                fut.result()
    else:
        threads = [threading.Thread(target=fatia, args=(f,), daemon=True) for f in range(1, total)]
        iniciadas: list[threading.Thread] = []
        try:
            for thread in threads:
                thread.start()
                iniciadas.append(thread)
            if total:
                fatia(0)
        finally:
            for thread in iniciadas:
                thread.join()
    for erro in erros:
        if erro is not None:
            raise erro
    recusas = [c for c in codigos if c]
    return total, len(recusas), recusas[-1] if recusas else 0


def pedacos_do_plano(plano: list[int]) -> list[tuple[int, int]]:
    """Pedaços do prompt, na ordem das linhas `bloco` do plano.

    @param plano tamanhos dos comandos de prefill (1 = `passo`, maior que 1 = `bloco`).
    @return list[tuple[int, int]] [inicio, fim) de cada linha `bloco`; os passos M1 depois dela vão junto do último
            pedaço. Sem nenhuma linha `bloco` (prompt menor que 16 tokens), lista vazia.
    @llmdoc O índice do pedaço é o índice da linha `bloco` que o servidor envia (`_enviar_proximo_prefill`).
    """
    pedacos: list[tuple[int, int]] = []
    posicao = 0
    for tamanho in plano:
        if tamanho > 1:
            pedacos.append((posicao, posicao + tamanho))
        elif pedacos:
            pedacos[-1] = (pedacos[-1][0], posicao + tamanho)
        posicao += tamanho
    return pedacos


class PreaquecimentoRequisicao:
    """Thread de uma requisição que pré-aquece os pedaços na ordem, até o pedaço liberado pelo servidor.

    @llmdoc Criada por PreaquecimentoEngram.iniciar. O servidor chama `liberar_para_envio(i)` ao enviar a linha `bloco`
            do pedaço i e `encerrar()` depois do prefill (ou em qualquer saída da requisição). A thread nunca toca o
            protocolo, a sessão ou o estado do motor.
    """

    def __init__(self, mapa: MapaTabelaPLE, pedido, tokens: list[int], pedacos: list[tuple[int, int]],
                 adiante: int = ADIANTE_PEDACOS,
                 executor: concurrent.futures.ThreadPoolExecutor | None = None,
                 fios_prioridade: set[int] | None = None,
                 trava_prioridade: threading.Lock | None = None):
        """Prepara sem criar a thread.

        @param mapa mapa da tabela.
        @param pedido PedidoPaginasWin32 ou PedidoPaginasPOSIX.
        @param tokens prompt inteiro (copiado em `array('q')` C-contíguo).
        @param pedacos [inicio, fim) de cada pedaço.
        @param adiante pedaços liberados à frente do enviado.
        @param executor pool persistente opcional para as fatias paralelas.
        @param fios_prioridade conjunto opcional de threads já rebaixadas no pool.
        @param trava_prioridade trava de `fios_prioridade`.
        @return None
        @throws ValueError adiante negativo ou lista de pedaços vazia.
        @llmdoc Na criação os pedaços 0..adiante já ficam liberados (o preparo da troca roda antes do primeiro envio).
        """
        if adiante < 0 or not pedacos:
            raise ValueError("prewarming requires adiante >= 0 and at least one chunk")
        self._mapa, self._pedido = mapa, pedido
        try:
            self._tokens: list[int] | array = array("q", tokens)
        except (OverflowError, TypeError):
            self._tokens = list(tokens)
        self._pedacos, self._adiante = list(pedacos), adiante
        self._executor = executor
        self._fios_prioridade = fios_prioridade
        self._trava_prioridade = trava_prioridade
        self._condicao = threading.Condition()
        self._liberado = adiante
        self._cancelado = False
        self._origem = time.perf_counter()
        self._liberacoes_ms = {i: 0.0 for i in range(min(adiante + 1, len(pedacos)))}
        self._recibos: list[dict] = []
        self._erro: str | None = None
        self._fio = threading.Thread(target=self._executar, name="preaquecimento-engram", daemon=True)

    def _agora_ms(self) -> float:
        """Milissegundos desde a criação.

        @return float
        @llmdoc Só instrumentação.
        """
        return (time.perf_counter() - self._origem) * 1000

    def iniciar(self) -> "PreaquecimentoRequisicao":
        """Cria a thread.

        @return PreaquecimentoRequisicao o próprio objeto.
        @throws RuntimeError segunda chamada (a do threading).
        @llmdoc Chamado logo depois da criação.
        """
        self._fio.start()
        return self

    def liberar_para_envio(self, indice: int) -> None:
        """Avisa que a linha do pedaço `indice` vai ser enviada: libera até o pedaço indice + adiante.

        @param indice índice da linha `bloco` que o servidor vai enviar.
        @return None
        @llmdoc Nunca bloqueia o servidor: só atualiza o limite e acorda a thread.
        """
        with self._condicao:
            limite = min(indice + self._adiante, len(self._pedacos) - 1)
            agora = self._agora_ms()
            for i in range(self._liberado + 1, limite + 1):
                self._liberacoes_ms[i] = agora
            self._liberado = max(self._liberado, limite)
            self._condicao.notify_all()

    def encerrar(self) -> dict:
        """Cancela o que falta, junta a thread e devolve o recibo.

        @return dict pedaços, pedaços feitos, cancelado, erro e o recibo de cada pedaço feito.
        @llmdoc Idempotente. A junta espera no máximo o pedido de páginas em curso.
        """
        with self._condicao:
            self._cancelado = True
            self._condicao.notify_all()
        if self._fio.is_alive():
            self._fio.join()
        return {"chunks": len(self._pedacos), "chunks_done": len(self._recibos),
                "cancelled": len(self._recibos) < len(self._pedacos) and self._erro is None, "error": self._erro,
                "ahead": self._adiante, "per_chunk": list(self._recibos)}

    def _executar(self) -> None:
        """Corpo da thread: espera a liberação de cada pedaço, calcula os ids e pede as páginas.

        @return None
        @llmdoc Não lança: o erro fica em `erro` do recibo e a thread termina. Pede um sub-bloco de 2.048 tokens por
                vez, na ordem em que o motor lê, e o recibo soma os sub-blocos do pedaço.
        """
        try:
            self._pedido.baixar_prioridade()
            for indice, (inicio, fim) in enumerate(self._pedacos):
                with self._condicao:
                    while not self._cancelado and indice > self._liberado:
                        self._condicao.wait()
                    if self._cancelado:
                        return
                recibo = {"index": indice, "start": inicio, "end": fim, "distinct_ids": 0, "pages": 0, "ranges": 0,
                          "slices": 0, "refused_slices": 0, "refusal_code": 0,
                          "released_ms": round(self._liberacoes_ms[indice], 3), "start_ms": round(self._agora_ms(), 3),
                          "ids_ms": 0.0}
                for parte in range(inicio, fim, TOKENS_SUBBLOCO):
                    if self._cancelado:
                        return
                    comeco = self._agora_ms()
                    ids = ids_ngram_trecho(self._mapa.constantes, self._tokens, parte, min(fim, parte + TOKENS_SUBBLOCO),
                                           self._mapa.eos)
                    faixas, paginas = self._mapa.faixas(ids)
                    recibo["ids_ms"] = round(recibo["ids_ms"] + self._agora_ms() - comeco, 3)
                    fatias, recusadas, codigo = pedir_em_fatias(
                        self._pedido, faixas,
                        executor=self._executor,
                        fios_prioridade=self._fios_prioridade,
                        trava_prioridade=self._trava_prioridade,
                    )
                    for campo, valor in (("distinct_ids", len(ids)), ("pages", paginas), ("ranges", len(faixas)),
                                         ("slices", fatias), ("refused_slices", recusadas)):
                        recibo[campo] += valor
                    recibo["refusal_code"] = codigo or recibo["refusal_code"]
                self._recibos.append({**recibo, "end_ms": round(self._agora_ms(), 3)})
        except Exception as erro:
            self._erro = "%s: %s" % (type(erro).__name__, erro)


def aquecimento_tabela_habilitado_env() -> bool:
    """Informa se o aquecimento sequencial da tabela Engram inteira em fundo está habilitado no ambiente.

    @return bool falso apenas quando `NAPKIN_PREAQUECER_TABELA_ENGRAM` vale `0`, `false`, `off` ou `no`.
    @llmdoc Ligado por padrão em produção; desligável em microbenchmarks sintéticos de NVMe frio vs quente.
    """
    bruto = os.environ.get(VAR_PREAQUECER_TABELA_ENGRAM, "1").strip().lower()
    return bruto not in ("0", "false", "off", "no", "nao")


def deve_aquecer_tabela_inteira(bytes_tabela: int, ram_livre_bytes: int,
                                margem_livre_bytes: int = MARGEM_LIVRE_TABELA_INTEIRA_BYTES) -> bool:
    """Decide se a tabela Engram inteira cabe com folga na RAM livre do host após a subida do motor.

    @param bytes_tabela bytes totais dos shards `fp8_ngram` (`MapaTabelaPLE.bytes_totais()`).
    @param ram_livre_bytes RAM física disponível no host após alocar pesos, BOs XRT e arenas da sessão.
    @param margem_livre_bytes folga mínima preservada para SO, Python e picos transitórios (padrão 12 GiB).
    @return bool verdadeiro somente quando `ram_livre_bytes >= bytes_tabela + margem_livre_bytes`.
    @llmdoc Em Strix Halo 128 GB sobram ~70–85 GiB após subir o motor (~20,5 GB da tabela cabem com >50 GiB livres);
            em Strix/Krackan 48 GB e 64 GB sobram ~8–22 GiB (< 32,5 GiB) e o aquecimento integral é pulado sozinho.
    """
    return bytes_tabela > 0 and ram_livre_bytes >= bytes_tabela + max(0, int(margem_livre_bytes))


class PreaquecimentoEngram:
    """Pré-aquecimento Engram do servidor: mapa da tabela e vistas abertas uma vez, uma thread por requisição.

    @llmdoc Criado uma vez pelo MotorReal quando o checkpoint tem a tabela; as vistas ficam abertas até `fechar` (no fim
            do processo, se ninguém chamar). Também oferece aquecimento sequencial único da tabela inteira em segundo
            plano quando houver RAM física livre suficiente após a abertura da troca.
    """

    def __init__(self, pasta_pesos: str | os.PathLike, pedido=None):
        """Lê o mapa da tabela e abre as vistas.

        @param pasta_pesos pasta do checkpoint.
        @param pedido injeção para provas; padrão PedidoPaginasWin32 no Windows e PedidoPaginasPOSIX fora dele.
        @return None
        @throws os de MapaTabelaPLE e do pedido de páginas.
        @llmdoc A falha sobe para o MotorReal, que desliga o pré-aquecimento e segue com a requisição.
        """
        self.mapa = MapaTabelaPLE(pasta_pesos)
        if pedido is not None:
            self.pedido = pedido
        elif os.name == "nt":
            self.pedido = PedidoPaginasWin32(self.mapa.arquivos)
        else:
            self.pedido = PedidoPaginasPOSIX(self.mapa.arquivos)

        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, FATIAS_MAXIMAS - 1),
            thread_name_prefix="preaquecimento-fatia",
        )
        self._fios_prioridade: set[int] = set()
        self._trava_prioridade = threading.Lock()
        self._trava_fundo = threading.Lock()
        self._evento_parar_fundo = threading.Event()
        self._fio_fundo: threading.Thread | None = None
        self._recibo_fundo: dict | None = None
        self._fechado = False

    def iniciar(self, tokens: list[int], plano: list[int], *, base: int = 0) -> PreaquecimentoRequisicao | None:
        """Começa o pré-aquecimento dos pedaços de uma requisição.

        @param tokens prompt inteiro, incluindo os dois tokens anteriores à base quando houver KV reaproveitado.
        @param plano plano de prefill do sufixo, a partir da base.
        @param base posição absoluta do primeiro token ainda não calculado.
        @return PreaquecimentoRequisicao já iniciada, ou None sem linha `bloco` no plano.
        @throws ValueError base fora do prompt ou plano que não cobre o sufixo.
        @llmdoc As faixas usam posições absolutas para preservar o contexto do n-grama na fronteira do KV.
                Os pedaços 0..ADIANTE_PEDACOS são liberados de imediato, antes do primeiro `bloco`.
        """
        if not 0 <= base < len(tokens) or sum(plano) != len(tokens) - base:
            raise ValueError("prefill plan does not cover the suffix from base %d" % base)
        pedacos = [(base + inicio, base + fim) for inicio, fim in pedacos_do_plano(plano)]
        if not pedacos:
            return None
        return PreaquecimentoRequisicao(
            self.mapa, self.pedido, tokens, pedacos,
            executor=getattr(self, "_executor", None),
            fios_prioridade=getattr(self, "_fios_prioridade", None),
            trava_prioridade=getattr(self, "_trava_prioridade", None),
        ).iniciar()

    def iniciar_aquecimento_tabela_em_fundo(
        self,
        *,
        ram_livre_bytes: int,
        esta_ocupado=None,
        margem_livre_bytes: int = MARGEM_LIVRE_TABELA_INTEIRA_BYTES,
        bloco_bytes: int = BLOCO_TABELA_FUNDO_BYTES,
    ) -> dict:
        """Dispara uma única leitura sequencial em segundo plano de toda a tabela Engram para a lista standby do SO,
        somente quando `ram_livre_bytes >= bytes_tabela + margem_livre_bytes` e `NAPKIN_PREAQUECER_TABELA_ENGRAM != 0`.

        @param ram_livre_bytes RAM física disponível no host medida após a sessão do motor subir.
        @param esta_ocupado callback opcional `() -> bool`; quando verdadeiro, a thread cede o NVMe até o motor ociosar.
        @param margem_livre_bytes margem mínima de RAM física livre preservada além da tabela inteira (padrão 12 GiB).
        @param bloco_bytes granularidade sequencial de cada pedido ao SO (padrão 32 MiB).
        @return dict estado inicial ou final (`started`, `already_running`, `already_done`, `disabled_env`,
                `skipped_low_ram`, `closed`).
        @llmdoc Leitura sequencial de 20,48 GB em NVMe PCIe 4.0 leva ~3–4 s contra ~220k faltas aleatórias de 4 KiB
                no 1º prefill frio (-700+ tok/s). Idempotente: nunca relança se já concluído ou em andamento.
        """
        bytes_tab = self.mapa.bytes_totais()
        with self._trava_fundo:
            if self._fechado:
                return {"status": "closed", "table_bytes": bytes_tab, "free_ram_bytes": int(ram_livre_bytes)}
            if not aquecimento_tabela_habilitado_env():
                recibo = {"status": "disabled_env", "table_bytes": bytes_tab, "free_ram_bytes": int(ram_livre_bytes)}
                self._recibo_fundo = recibo
                return dict(recibo)
            if self._fio_fundo is not None and self._fio_fundo.is_alive():
                return {"status": "already_running", "table_bytes": bytes_tab, "free_ram_bytes": int(ram_livre_bytes)}
            if self._recibo_fundo is not None and self._recibo_fundo.get("status") == "done":
                return {**self._recibo_fundo, "status": "already_done"}
            if not deve_aquecer_tabela_inteira(bytes_tab, int(ram_livre_bytes), margem_livre_bytes):
                recibo = {
                    "status": "skipped_low_ram",
                    "table_bytes": bytes_tab,
                    "free_ram_bytes": int(ram_livre_bytes),
                    "required_ram_bytes": bytes_tab + max(0, int(margem_livre_bytes)),
                }
                self._recibo_fundo = recibo
                return dict(recibo)

            blocos = self.mapa.faixas_sequenciais_tabela(bloco_bytes=bloco_bytes)
            self._evento_parar_fundo.clear()
            self._recibo_fundo = {
                "status": "running",
                "table_bytes": bytes_tab,
                "free_ram_bytes": int(ram_livre_bytes),
                "blocks_total": len(blocos),
                "blocks_done": 0,
            }

            def _rodar_fundo() -> None:
                t0 = time.perf_counter()
                feitos = 0
                bytes_pedidos = 0
                recusas = 0
                ultimo_cod = 0
                erro_txt: str | None = None
                try:
                    self.pedido.baixar_prioridade()
                    for faixa in blocos:
                        while not self._evento_parar_fundo.is_set() and esta_ocupado is not None and esta_ocupado():
                            self._evento_parar_fundo.wait(PAUSA_OCUPADO_FUNDO_S)
                        if self._evento_parar_fundo.is_set():
                            break
                        cod = self.pedido.pedir(faixa)
                        feitos += 1
                        bytes_pedidos += int(faixa[0, 2])
                        if cod:
                            recusas += 1
                            ultimo_cod = int(cod)
                except Exception as erro:
                    erro_txt = "%s: %s" % (type(erro).__name__, erro)
                dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                estado_fim = (
                    "error" if erro_txt is not None
                    else ("cancelled" if feitos < len(blocos) else "done")
                )
                with self._trava_fundo:
                    self._recibo_fundo = {
                        "status": estado_fim,
                        "table_bytes": bytes_tab,
                        "prefetched_bytes": bytes_pedidos,
                        "free_ram_bytes": int(ram_livre_bytes),
                        "blocks_total": len(blocos),
                        "blocks_done": feitos,
                        "refused_blocks": recusas,
                        "refusal_code": ultimo_cod,
                        "duration_ms": dur_ms,
                        "error": erro_txt,
                    }

            self._fio_fundo = threading.Thread(
                target=_rodar_fundo,
                name="preaquecimento-engram-tabela-fundo",
                daemon=True,
            )
            self._fio_fundo.start()
            return {
                "status": "started",
                "table_bytes": bytes_tab,
                "free_ram_bytes": int(ram_livre_bytes),
                "blocks_total": len(blocos),
            }

    def esperar_aquecimento_tabela_em_fundo(self, prazo_s: float | None = None) -> dict | None:
        """Espera opcionalmente o término da thread de aquecimento integral em fundo e devolve o recibo atual.

        @param prazo_s tempo máximo de espera em segundos (`None` espera sem limite).
        @return dict | None cópia do último recibo registrado ou `None` se nunca iniciado.
        @llmdoc Usado em testes determinísticos e diagnósticos; nunca bloqueia `fechar()` além do bloco em curso.
        """
        with self._trava_fundo:
            fio = self._fio_fundo
        if fio is not None and fio.is_alive():
            fio.join(timeout=prazo_s)
        with self._trava_fundo:
            return dict(self._recibo_fundo) if self._recibo_fundo is not None else None

    def fechar(self) -> None:
        """Cancela e junta eventual aquecimento em fundo, encerra o pool de fatias e fecha as vistas.

        @return None
        @llmdoc Idempotente; junta `_fio_fundo` ANTES de `self.pedido.fechar()` para nunca desmapear vistas em uso.
        """
        with self._trava_fundo:
            self._fechado = True
            self._evento_parar_fundo.set()
            fio_fundo = self._fio_fundo
            self._fio_fundo = None
        if fio_fundo is not None and fio_fundo.is_alive():
            fio_fundo.join()
        executor = getattr(self, "_executor", None)
        if executor is not None:
            executor.shutdown(wait=True)
        self.pedido.fechar()
