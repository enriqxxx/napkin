"""Tokenizador Tekken v15 puro Python para Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`), sem PyTorch.

Responsabilidades:
- Carregar `tekken.json` (`version: v15`, 1.000 tokens especiais de controle `0..999` + 261.144 tokens BPE em base64
  deslocados em `+1000`, vocabulário total `262.144`) em Python puro;
- Pré-tokenizar exatamente conforme o `pattern` do `tekken.json`, pelo pacote `regex`;
- Codificar (`encode`) e decodificar (`decode`) texto UTF-8 com BPE exato por ranking de fusão;
- Codificar conversas com segurança contra injeção de tokens de controle (`codificar_conversa` -> `list[int]`): emite
  IDs de controle diretamente na lista e codifica todo conteúdo de usuário, sistema, assistente e ferramenta com
  `reconhecer_especiais=False` (idêntico ao `mistral-common`), aceitando tanto o contrato interno do NAPKIN
  (`papel`/`conteudo`/`chamadas`/`id_chamada`/`raciocinio`) quanto o formato OpenAI (`role`/`content`/`tool_calls`/
  `tool_call_id`/`reasoning_content`) e falhando alto em blocos estruturados desconhecidos;
- Montar o prompt na ordem e com o JSON do `InstructTokenizerV15` do `mistral-common`: cada mensagem de sistema na
  posição dela, ferramentas e `[MODEL_SETTINGS]` antes do primeiro `[INST]`, chamadas sem `[CALL_ID]` e resultados sem
  `[TOOL_CONTENT]`.

@package napkin.server.motor
@llmdoc Roda em Python puro (zero PyTorch e zero `mistral-common` obrigatório). Para inferência/produção, use sempre
        `codificar_conversa(...)` para impedir injeção de marcas como `[/INST]` ou `[SYSTEM_PROMPT]` em texto livre.
"""

from __future__ import annotations

import base64
import heapq
import json
import re
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from typing import Any

import regex

from .cache_trechos import CacheTrechos

# IDs especiais canônicos auditados diretamente no tekken.json v15 oficial.
ID_BOS = 1
ID_EOS = 2
ID_INST = 3
ID_FIM_INST = 4
ID_FERRAMENTAS = 5
ID_FIM_FERRAMENTAS = 6
ID_RESULTADOS_FERRAMENTA = 7
ID_FIM_RESULTADOS_FERRAMENTA = 8
ID_CHAMADAS_FERRAMENTA = 9
ID_IMG = 10
ID_IMG_QUEBRA = 12
ID_IMG_FIM = 13
ID_SISTEMA = 17
ID_FIM_SISTEMA = 18
ID_ARGS = 32
ID_PENSAR = 34
ID_FIM_PENSAR = 35
ID_CONFIG_MODELO = 36
ID_FIM_CONFIG_MODELO = 37


def _extrair_campo_mensagem(msg: dict[str, Any], chave_pt: str, chave_en: str) -> Any:
    """Lê um campo aceitando o contrato interno NAPKIN (`chave_pt`) ou OpenAI (`chave_en`).

    @param msg dicionário de mensagem.
    @param chave_pt nome no contrato interno (ex.: `"papel"`, `"conteudo"`).
    @param chave_en nome no contrato OpenAI (ex.: `"role"`, `"content"`).
    @return Any valor encontrado ou `None`.
    @llmdoc Prioriza `chave_pt` quando presente e não-nulo para manter consistência com `validar_historico`.
    """
    if chave_pt in msg and msg[chave_pt] is not None:
        return msg[chave_pt]
    return msg.get(chave_en)


def _normalizar_blocos_conteudo(conteudo: Any, permitir_imagens: bool) -> list[tuple[str, Any]]:
    """Normaliza `conteudo` (str, None ou lista de blocos estruturados) em uma sequência de `("texto"|"imagem", val)`.

    @param conteudo conteúdo da mensagem (`str`, `None` ou `list[dict]`).
    @param permitir_imagens verdadeiro apenas para mensagens `user`.
    @return list[tuple[str, Any]] segmentos validados (para `"imagem"`, `val` é o objeto `bloco.get("imagem")` ou None).
    @throws ValueError se encontrar bloco desconhecido, não-dicionário ou imagem fora de mensagem `user`.
    @llmdoc Falha alto em blocos não previstos em vez de descartar conteúdo em silêncio.
    """
    if conteudo is None:
        return []
    if isinstance(conteudo, str):
        return [("texto", conteudo)] if conteudo else []
    if not isinstance(conteudo, list):
        raise ValueError(f"message content must be a string, list or None, got {type(conteudo).__name__}")

    segmentos: list[tuple[str, Any]] = []
    for idx, bloco in enumerate(conteudo):
        if not isinstance(bloco, dict):
            raise ValueError(f"content block {idx} must be a JSON object, got {type(bloco).__name__}")
        tipo = bloco.get("type") or bloco.get("tipo")
        if tipo in ("text", "input_text", "texto"):
            txt = bloco.get("text") if "text" in bloco else bloco.get("texto", "")
            if not isinstance(txt, str):
                raise ValueError(f"block {idx} ({tipo}): text must be a string")
            if txt:
                segmentos.append(("texto", txt))
        elif tipo in ("image", "image_url", "imagem"):
            if not permitir_imagens:
                raise ValueError(f"block {idx} ({tipo}): images are allowed only in user messages")
            segmentos.append(("imagem", bloco.get("imagem")))
        else:
            raise ValueError(f"block {idx}: content type not supported in Tekken v15: {tipo!r}")
    return segmentos


def _juntar_mensagens(mensagens: list[dict[str, Any]], permitir_imagens: bool) -> list[tuple[str, Any]]:
    """Junta o conteúdo de mensagens seguidas do mesmo papel, com os textos vizinhos num segmento só.

    @param mensagens mensagens seguidas do mesmo papel.
    @param permitir_imagens verdadeiro apenas para mensagens `user`.
    @return list[tuple[str, Any]] segmentos `("texto"|"imagem"|"raciocinio", val)` sem dois textos vizinhos; o
            raciocínio de uma mensagem `assistant` vem antes do texto dela.
    @throws ValueError os de `_normalizar_blocos_conteudo`.
    @llmdoc Regra do `InstructRequestNormalizerV15`: blocos da mesma mensagem se juntam sem separador, e textos de
            mensagens diferentes, com uma linha em branco. A divisão muda os tokens, por isso o texto é juntado antes.
    """
    segmentos: list[tuple[str, Any]] = []
    for msg in mensagens:
        separador = "\n\n"
        raciocinio = msg.get("raciocinio") or msg.get("reasoning_content") or msg.get("thinking")
        if isinstance(raciocinio, str) and raciocinio:
            segmentos.append(("raciocinio", raciocinio))
        for tipo, val in _normalizar_blocos_conteudo(_extrair_campo_mensagem(msg, "conteudo", "content"),
                                                     permitir_imagens):
            if tipo == "texto" and segmentos and segmentos[-1][0] == "texto":
                segmentos[-1] = ("texto", segmentos[-1][1] + separador + val)
            else:
                segmentos.append((tipo, val))
            separador = ""
    return segmentos


def _definicao_ferramenta(ferramenta: dict[str, Any]) -> dict[str, Any]:
    """Ferramenta com os campos e a ordem que o `mistral-common` escreve no prompt.

    @param ferramenta definição `{"type": "function", "function": {...}}`.
    @return dict[str, Any] `type` e `function` com `name`, `description` e `parameters`.
    """
    funcao = ferramenta["function"]
    return {"type": "function", "function": {"name": funcao["name"], "description": funcao.get("description") or "",
                                             "parameters": funcao.get("parameters") or {}}}


def _argumentos_chamada(argumentos: Any) -> str:
    """Argumentos de uma chamada no JSON do `mistral-common`.

    @param argumentos mapeamento, ou texto JSON do formato OpenAI.
    @return str JSON com espaço depois de `,` e de `:`; texto que não é JSON vira uma string JSON.
    """
    if isinstance(argumentos, str):
        try:
            argumentos = json.loads(argumentos or "{}")
        except json.JSONDecodeError:
            pass
    return json.dumps(argumentos, ensure_ascii=False)


class TokenizadorTekken:
    """Tokenizador BPE Tekken v15 carregado diretamente de `tekken.json` sem dependências externas obrigatórias.

    @llmdoc Os 1.000 primeiros IDs (`0..999`) pertencem a `special_tokens`; o vocabulário BPE ocupa
            `[num_special_tokens .. default_vocab_size - 1]` onde `id = num_special_tokens + rank` e o rank define a
            prioridade de fusão BPE (menor rank funde primeiro).
    """

    def __init__(self, caminho_tekken: str | Path) -> None:
        """Carrega e valida `tekken.json`.

        @param caminho_tekken caminho do arquivo `tekken.json` (ou da pasta de pesos contendo `tekken.json`).
        @return None
        @throws FileNotFoundError se `tekken.json` não existir.
        @throws ValueError se a estrutura de `config`/`vocab`/`special_tokens` estiver inválida ou sem `config.pattern`.
        @llmdoc Constrói as tabelas `bytes -> rank` (O(1)) e `id -> bytes` na abertura, com cache LRU de peças BPE.
        """
        caminho = Path(caminho_tekken)
        if caminho.is_dir():
            caminho = caminho / "tekken.json"
        if not caminho.is_file():
            raise FileNotFoundError(f"tekken.json not found at {caminho}")

        dados = json.loads(caminho.read_text(encoding="utf-8"))
        cfg = dados.get("config")
        vocab = dados.get("vocab")
        especiais = dados.get("special_tokens")
        if not isinstance(cfg, dict) or not isinstance(vocab, list) or not isinstance(especiais, list):
            raise ValueError(f"{caminho}: invalid Tekken structure (missing config/vocab/special_tokens)")

        self.num_especiais: int = int(cfg.get("default_num_special_tokens", 1000))
        self.tamanho_vocabulario: int = int(cfg.get("default_vocab_size", self.num_especiais + len(vocab)))
        if not cfg.get("pattern"):
            raise ValueError(f"{caminho}: invalid Tekken structure (missing config.pattern)")
        self._padrao_regex: Any = regex.compile(str(cfg["pattern"]))
        try:
            self.esforco_padrao: str = dados["model_settings_builder"]["reasoning_effort"]["default"]
        except (KeyError, TypeError):
            raise ValueError(f"{caminho}: missing model_settings_builder.reasoning_effort.default") from None
        self.bos_id: int = ID_BOS

        self.especial_para_id: dict[str, int] = {}
        self.id_para_especial: dict[int, str] = {}
        self._especiais_ordenados: list[str] = []
        for item in especiais:
            rank = int(item["rank"])
            tok_str = str(item["token_str"])
            self.id_para_especial[rank] = tok_str
            if not tok_str.startswith("<SPECIAL_"):
                self.especial_para_id[tok_str] = rank

        self._especiais_ordenados = sorted(self.especial_para_id.keys(), key=len, reverse=True)
        self._re_especiais = (
            re.compile("|".join(re.escape(t) for t in self._especiais_ordenados))
            if self._especiais_ordenados
            else None
        )

        # Vocabulário BPE: id = num_especiais + rank
        self._bytes_para_rank: dict[bytes, int] = {}
        self._id_para_bytes: dict[int, bytes] = {}
        limite_bpe = self.tamanho_vocabulario - self.num_especiais
        for item in vocab:
            rank = int(item["rank"])
            if rank >= limite_bpe:
                continue
            bruto = base64.b64decode(item["token_bytes"])
            self._bytes_para_rank[bruto] = rank
            self._id_para_bytes[self.num_especiais + rank] = bruto

        # Os 256 bytes individuais precisam existir na base do BPE para garantia de cobertura UTF-8 100%.
        for b in range(256):
            if bytes([b]) not in self._bytes_para_rank:
                raise ValueError(f"{caminho}: base byte 0x{b:02x} missing from the Tekken BPE vocabulary")

        self._codificar_peca_cached = lru_cache(maxsize=65536)(self._codificar_peca_bpe)
        self._cache_peca_str: dict[str, tuple[int, ...]] = {}
        self._trechos = CacheTrechos(self._codificar_trecho)

    def _pre_tokenizar(self, texto: str) -> list[str]:
        """Divide `texto` em peças de acordo com o padrão exato do Tekken v15.

        @param texto trecho livre sem tokens especiais.
        @return list[str] peças na ordem de ocorrência.
        """
        return self._padrao_regex.findall(texto)

    def _codificar_peca_bpe(self, peca: bytes) -> tuple[int, ...]:
        """Executa a fusão BPE exata por menor rank sobre uma peça de bytes em `O(n log n)`.

        @param peca sequência não vazia de bytes UTF-8 produzida pelo pré-tokenizador.
        @return tuple[int, ...] sequência de IDs finais (já deslocados por `num_especiais`).
        @llmdoc Usa lista duplamente encadeada + min-heap `(rank, pos)` em `O(n log n)` para peças longas (imune a
                DoS `O(n²)` em payloads adversariais de pontuação/espaços na thread HTTP), mantendo 100% de paridade
                com a ordem canônica de fusão da esquerda para a direita por menor rank.
        """
        bytes_para_rank = self._bytes_para_rank
        rank_direto = bytes_para_rank.get(peca)
        if rank_direto is not None:
            return (self.num_especiais + rank_direto,)
        n = len(peca)
        if n == 1:
            return (self.num_especiais + bytes_para_rank[peca],)

        partes: list[bytes] = [bytes([b]) for b in peca]
        ant = list(range(-1, n - 1))
        prox = list(range(1, n)) + [-1]
        vivo = [True] * n
        versao = [0] * n

        fila: list[tuple[int, int, int, int]] = []
        for i in range(n - 1):
            r = bytes_para_rank.get(partes[i] + partes[i + 1])
            if r is not None:
                fila.append((r, i, 0, 0))
        heapq.heapify(fila)

        while fila:
            r, i, vi, vj = heapq.heappop(fila)
            if not vivo[i] or versao[i] != vi:
                continue
            j = prox[i]
            if j < 0 or not vivo[j] or versao[j] != vj:
                continue
            novo = partes[i] + partes[j]
            if bytes_para_rank.get(novo) != r:
                continue
            partes[i] = novo
            versao[i] += 1
            vivo[j] = False
            k = prox[j]
            prox[i] = k
            if k >= 0:
                ant[k] = i
                rk = bytes_para_rank.get(partes[i] + partes[k])
                if rk is not None:
                    heapq.heappush(fila, (rk, i, versao[i], versao[k]))
            p = ant[i]
            if p >= 0:
                rp = bytes_para_rank.get(partes[p] + partes[i])
                if rp is not None:
                    heapq.heappush(fila, (rp, p, versao[p], versao[i]))

        offset = self.num_especiais
        out: list[int] = []
        cur = 0
        while cur >= 0:
            out.append(offset + bytes_para_rank[partes[cur]])
            cur = prox[cur]
        return tuple(out)

    def _codificar_peca(self, peca: bytes) -> tuple[int, ...]:
        """Despacha peças curtas (`<= 64 B`) pelo `lru_cache` e peças longas direto no BPE `O(n log n)`.

        @param peca sequência de bytes UTF-8.
        @return tuple[int, ...] token IDs.
        @llmdoc Evita que peças gigantes de payloads adversariais ocupem memória no `lru_cache`.
        """
        if len(peca) <= 64:
            return self._codificar_peca_cached(peca)
        return self._codificar_peca_bpe(peca)

    def _codificar_trecho(self, trecho: str) -> list[int]:
        """Codifica um texto livre, sem procurar tokens especiais.

        @param trecho texto; vazio não gera IDs.
        @return list[int] IDs Tekken v15.
        @llmdoc Cache direto por `str` para peças de até `64` bytes UTF-8 elimina `encode("utf-8")` repetido por palavra
                preservando o teto de memória contra entradas adversariais longas.
        """
        ids: list[int] = []
        cache_str = self._cache_peca_str
        estender = ids.extend
        for pedaco in self._pre_tokenizar(trecho):
            if not pedaco:
                continue
            guardado = cache_str.get(pedaco)
            if guardado is not None:
                estender(guardado)
                continue
            bruto = pedaco.encode("utf-8")
            codificado = self._codificar_peca(bruto)
            if len(bruto) <= 64:
                if len(cache_str) >= 65536:
                    cache_str.clear()
                cache_str[pedaco] = codificado
            estender(codificado)
        return ids

    def encode(self, texto: str, adicionar_bos: bool = False, reconhecer_especiais: bool = False) -> list[int]:
        """Codifica uma string UTF-8 em IDs Tekken v15.

        @param texto texto de entrada.
        @param adicionar_bos quando verdadeiro, prefixa `ID_BOS` (`1`).
        @param reconhecer_especiais padrão `False` (seguro contra injeção de controle); quando `True`, converte
               marcas literais como `[INST]` ou `[THINK]` para seus IDs `0..999`, menos `[IMG]`.
        @return list[int] sequência de token IDs.
        @llmdoc `[IMG]` escrito num texto é texto em qualquer modo: o motor só aceita o token dele dentro de uma imagem.
                Padrão seguro (`reconhecer_especiais=False`): conteúdo não confiável nunca vira token de controle. Nesse
                modo o texto é uma mensagem da conversa, que volta igual no pedido seguinte: os IDs dela ficam guardados.
        """
        ids: list[int] = [self.bos_id] if adicionar_bos else []
        if not texto:
            return ids

        if not reconhecer_especiais or self._re_especiais is None:
            ids.extend(self._trechos.ids(texto))
            return ids

        pos = 0
        for m in self._re_especiais.finditer(texto):
            especial = self.especial_para_id[m.group(0)]
            if especial == ID_IMG:
                continue
            ids.extend(self._codificar_trecho(texto[pos:m.start()]))
            ids.append(especial)
            pos = m.end()
        ids.extend(self._codificar_trecho(texto[pos:]))
        return ids

    def decode(self, ids: list[int] | tuple[int, ...], pular_especiais: bool = False) -> str:
        """Decodifica uma sequência de IDs Tekken v15 de volta para string UTF-8.

        @param ids lista ou tupla de token IDs.
        @param pular_especiais quando verdadeiro, omite tokens especiais (`0..999`).
        @return str texto UTF-8 decodificado (com `errors="replace"` apenas em sequências parciais de streaming).
        @throws ValueError se algum ID estiver fora de `0..tamanho_vocabulario-1`.
        @llmdoc Acumula bytes contíguos antes de decodificar UTF-8 para preservar caracteres multi-byte divididos entre
                dois tokens consecutivos.
        """
        saida: list[str] = []
        buf = bytearray()

        def descarregar() -> None:
            if buf:
                saida.append(buf.decode("utf-8", errors="replace"))
                buf.clear()

        for tid in ids:
            if tid < 0 or tid >= self.tamanho_vocabulario:
                raise ValueError(f"token ID outside the Tekken vocabulary: {tid} (limit {self.tamanho_vocabulario})")
            if tid < self.num_especiais:
                if not pular_especiais:
                    descarregar()
                    saida.append(self.id_para_especial.get(tid, f"<SPECIAL_{tid}>"))
                continue
            bruto = self._id_para_bytes.get(tid)
            if bruto is None:
                raise ValueError(f"BPE token without a bytes entry in tekken.json: {tid}")
            buf.extend(bruto)

        descarregar()
        return "".join(saida)

    def codificar_conversa(
        self,
        mensagens: list[dict[str, Any]],
        ferramentas: list[dict[str, Any]] | None = None,
        habilitar_pensamento: bool = False,
        esforco_raciocinio: str | None = None,
        prefixo_forcado: str = "",
        adicionar_bos: bool = True,
    ) -> list[int]:
        """Codifica uma conversa de texto puro diretamente para `list[int]` Tekken v15 sem permitir injeção de controle.

        @param mensagens lista de mensagens no contrato interno ou OpenAI.
        @param ferramentas lista opcional de definições `{"type": "function", "function": {...}}`.
        @param habilitar_pensamento quando verdadeiro, adiciona `ID_PENSAR` (`34`) ao final do prompt.
        @param esforco_raciocinio opcional (`"low"`, `"high"`, `"max"`).
        @param prefixo_forcado prefixo estrutural opcional (`"[TOOL_CALLS]"` ou `"[TOOL_CALLS]<nome>[ARGS]"`).
        @param adicionar_bos prefixa `ID_BOS` (`1`).
        @return list[int] sequência final de token IDs pronta para o motor.
        @throws ValueError quando há bloco de imagem sem expansão Pixtral, `mensagens` vazio ou formato inválido.
        @llmdoc Mantém o contrato somente-texto fail-loud; prompts com imagens usam `codificar_conversa_multimodal`.
        """
        ids, imagens = self.codificar_conversa_multimodal(
            mensagens,
            ferramentas=ferramentas,
            habilitar_pensamento=habilitar_pensamento,
            esforco_raciocinio=esforco_raciocinio,
            prefixo_forcado=prefixo_forcado,
            adicionar_bos=adicionar_bos,
            permitir_imagens=False,
        )
        if imagens:
            raise ValueError("Mistral 5 Nano image blocks require Pixtral patch expansion (never silently dropped)")
        return ids

    def codificar_conversa_multimodal(
        self,
        mensagens: list[dict[str, Any]],
        ferramentas: list[dict[str, Any]] | None = None,
        habilitar_pensamento: bool = False,
        esforco_raciocinio: str | None = None,
        prefixo_forcado: str = "",
        adicionar_bos: bool = True,
        permitir_imagens: bool = True,
    ) -> tuple[list[int], list[Any]]:
        """Codifica uma conversa multimodal Tekken v15 expandindo cada imagem Pixtral em `[IMG]`/`[IMG_BREAK]`/`[IMG_END]`.

        @param mensagens lista de mensagens no contrato interno ou OpenAI (blocos de imagem devem carregar
               `ImagemPreparada` na chave `"imagem"`).
        @param ferramentas lista opcional de definições de função.
        @param habilitar_pensamento quando verdadeiro, adiciona `ID_PENSAR` (`34`) ao final do prompt.
        @param esforco_raciocinio `"low"`, `"high"` ou `"max"`; None com o raciocínio ligado usa o padrão do
               `tekken.json`.
        @param prefixo_forcado prefixo estrutural opcional (`"[TOOL_CALLS]"` ou `"[TOOL_CALLS]<nome>[ARGS]"`).
        @param adicionar_bos prefixa `ID_BOS` (`1`).
        @param permitir_imagens falso recusa qualquer bloco de imagem (usado por `codificar_conversa`).
        @return tuple[list[int], list[ImagemNoPrompt]] `(ids, imagens_no_prompt)` com `ImagemPreparada` convertida
                para formato `"pixtral"` e `comprimento = h_m * (w_m + 1)`.
        @throws ValueError quando `mensagens` está vazio, papel desconhecido, imagem sem `ImagemPreparada` ou
                `prefixo_forcado` fora do formato canônico.
        @llmdoc Cada imagem de grade pós-merge `(1, h_m, w_m)` emite `h_m` linhas contendo `w_m` tokens `ID_IMG` (`10`)
                seguidas por `ID_IMG_QUEBRA` (`12`) nas linhas `0..h_m-2` e `ID_IMG_FIM` (`13`) na última linha.
                Ferramentas e `[MODEL_SETTINGS]` ficam antes do primeiro `[INST]`; numa conversa sem mensagem do
                usuário, que o formato oficial não prevê, ficam depois das mensagens de sistema do começo.
        """
        if not mensagens:
            raise ValueError("message list cannot be empty")

        ids: list[int] = [ID_BOS] if adicionar_bos else []
        imagens_prompt: list[Any] = []

        def texto_comum(txt: str) -> None:
            ids.extend(self.encode(txt, reconhecer_especiais=False))

        def cabecalho() -> None:
            if ferramentas:
                ids.append(ID_FERRAMENTAS)
                texto_comum(json.dumps([_definicao_ferramenta(f) for f in ferramentas], ensure_ascii=False))
                ids.append(ID_FIM_FERRAMENTAS)
            esforco = esforco_raciocinio or (self.esforco_padrao if habilitar_pensamento else None)
            if esforco:
                ids.append(ID_CONFIG_MODELO)
                texto_comum(json.dumps({"reasoning_effort": esforco}, ensure_ascii=False))
                ids.append(ID_FIM_CONFIG_MODELO)

        grupos = [(papel, list(grupo)) for papel, grupo in
                  groupby(mensagens, key=lambda m: str(_extrair_campo_mensagem(m, "papel", "role") or ""))]
        papeis = [papel for papel, _ in grupos]
        if "user" in papeis:
            posicao_cabecalho = papeis.index("user")
        else:
            posicao_cabecalho = 1 if papeis[0] == "system" else 0
        ordem_chamadas: dict[str, int] = {}

        for indice, (papel, grupo) in enumerate(grupos):
            if indice == posicao_cabecalho:
                cabecalho()
            if papel == "system":
                for msg in grupo:
                    ids.append(ID_SISTEMA)
                    for _, txt in _juntar_mensagens([msg], permitir_imagens=False):
                        texto_comum(txt)
                    ids.append(ID_FIM_SISTEMA)
            elif papel == "user":
                segmentos = _juntar_mensagens(grupo, permitir_imagens=True)
                if [tipo for tipo, _ in segmentos] == ["texto", "imagem"]:
                    segmentos.reverse()
                ids.append(ID_INST)
                for tipo_seg, val_seg in segmentos:
                    if tipo_seg == "texto":
                        texto_comum(val_seg)
                    else:
                        if not permitir_imagens:
                            raise ValueError("Mistral 5 Nano image blocks require Pixtral patch expansion (never silently dropped)")
                        from .visao import ImagemNoPrompt, ImagemPreparada, converter_para_pixtral

                        if not isinstance(val_seg, ImagemPreparada):
                            raise ValueError("Mistral 5 Nano image block without ImagemPreparada object")
                        img_pix = converter_para_pixtral(val_seg)
                        _t, h_m, w_m = img_pix.grade_llm
                        inicio_img = len(ids)
                        for linha in range(h_m):
                            ids.extend([ID_IMG] * w_m)
                            ids.append(ID_IMG_QUEBRA if linha + 1 < h_m else ID_IMG_FIM)
                        imagens_prompt.append(
                            ImagemNoPrompt(img_pix, inicio_img, comprimento=h_m * (w_m + 1))
                        )
                ids.append(ID_FIM_INST)
            elif papel == "assistant":
                segmentos = _juntar_mensagens(grupo, permitir_imagens=False)
                for tipo_seg, txt in segmentos:
                    if tipo_seg == "raciocinio":
                        ids.append(ID_PENSAR)
                        texto_comum(txt)
                        ids.append(ID_FIM_PENSAR)
                    else:
                        texto_comum(txt.rstrip(" ") if len(segmentos) == 1 else txt)
                # O contrato vincula os resultados ao último assistente, inclusive em
                # grupos contíguos. Um system tardio não encerra as chamadas pendentes.
                vigentes = _extrair_campo_mensagem(grupo[-1], 'chamadas', 'tool_calls') or []
                ordem_chamadas = {str(ch['id']): i for i, ch in enumerate(vigentes)
                                  if isinstance(ch, dict) and 'id' in ch}
                for ch in [c for msg in grupo for c in _extrair_campo_mensagem(msg, "chamadas", "tool_calls") or []]:
                    if not isinstance(ch, dict):
                        raise ValueError("assistant call must be a JSON object")
                    fn = ch.get("function") if isinstance(ch.get("function"), dict) else ch
                    nome = str(fn.get("name") or fn.get("nome") or "")
                    if not nome:
                        raise ValueError("assistant call without a function name")
                    ids.append(ID_CHAMADAS_FERRAMENTA)
                    texto_comum(nome)
                    ids.append(ID_ARGS)
                    texto_comum(_argumentos_chamada(fn.get("arguments") if "arguments" in fn
                                                    else fn.get("argumentos", {})))
                ids.append(ID_EOS)
            elif papel == "tool":
                # Sem o id no prompt, o modelo liga cada resultado à chamada só pela ordem.
                for msg in sorted(grupo, key=lambda m: ordem_chamadas.get(
                        str(_extrair_campo_mensagem(m, "id_chamada", "tool_call_id")), len(ordem_chamadas))):
                    ids.append(ID_RESULTADOS_FERRAMENTA)
                    for _, txt in _juntar_mensagens([msg], permitir_imagens=False):
                        texto_comum(txt)
                    ids.append(ID_FIM_RESULTADOS_FERRAMENTA)
            else:
                raise ValueError(f"message role not supported in Tekken v15: {papel!r}")
        if posicao_cabecalho == len(grupos):
            cabecalho()

        if habilitar_pensamento:
            ids.append(ID_PENSAR)
        elif not prefixo_forcado:
            # Pré-fecha o bloco de raciocínio quando enable_thinking=False (análogo a <think>\n\n</think> no Qwen)
            ids.append(ID_PENSAR)
            ids.append(ID_FIM_PENSAR)

        if prefixo_forcado:
            if prefixo_forcado == "[TOOL_CALLS]":
                ids.append(ID_CHAMADAS_FERRAMENTA)
            elif prefixo_forcado.startswith("[TOOL_CALLS]") and prefixo_forcado.endswith("[ARGS]"):
                nome_forcado = prefixo_forcado[len("[TOOL_CALLS]"):-len("[ARGS]")]
                if not nome_forcado or "[" in nome_forcado or "]" in nome_forcado:
                    raise ValueError(f"invalid prefixo_forcado for a specific call: {prefixo_forcado!r}")
                ids.append(ID_CHAMADAS_FERRAMENTA)
                ids.extend(self.encode(nome_forcado, reconhecer_especiais=False))
                ids.append(ID_ARGS)
            else:
                raise ValueError(f"prefixo_forcado outside the supported Tekken v15 format: {prefixo_forcado!r}")

        return ids, imagens_prompt
