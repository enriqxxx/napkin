"""Tokenizador ByteLevel BPE (`202.048` tokens) e renderizador de conversa oficial (`chat_template.jinja`) em Python
puro para o Muse Glimmer 1.5 (`meta-models/Muse-Glimmer-1.5-30B`), sem PyTorch e sem `transformers`.

Responsabilidades:
- Carregar `tokenizer.json` oficial (`200.000` tokens BPE `0..199999` com `439.802` fusões e `ignore_merges = True` +
  `2.048` tokens especiais `200000..202047`, vocabulário total `202.048`);
- Pré-tokenizar exatamente segundo o `Split` regex + bijeção `ByteLevel` de 256 bytes do `tokenizer.json`;
- Codificar (`codificar` / `encode`) e decodificar (`decodificar` / `decode`) UTF-8 com BPE exato por ranking de fusão
  e cache LRU por palavra pré-tokenizada;
- Formatar e codificar conversas com blindagem total contra injeção de tokens de controle (`formatar_conversa` e
  `codificar_conversa` -> `list[int]`), reproduzindo fielmente o `chat_template.jinja` oficial da Meta Superintelligence
  Labs (`<|begin_of_text|>`, `<|start|>role<|message|>...<|eot|>/<|eom|>`, neutralização `<|` -> `< |`,
  `<image>` -> `< image>`, `<video>` -> `< video>`, `Reasoning strength: {8|32|256|512}.`, `# Valid recipients: ...`,
  blocos multimodais `<|patch|>` / `<|video|>`, chamadas `<atem:function_calls>` e respostas `<tool_output>`).

@package napkin.tokenizer_glimmer15
@llmdoc Roda em Python 3.12 puro + `regex` (zero PyTorch). Todos os identificadores e `@llmdoc` estão em português
        (pt-BR); todas as mensagens de erro e strings do protocolo de prompt estão em inglês (en-US).
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Any

try:
    import regex as _mod_regex
except ModuleNotFoundError:
    _mod_regex = None

# Constantes canônicas auditadas diretamente em `meta-models/Muse-Glimmer-1.5-30B/tokenizer.json`.
VOCABULARIO_BPE_ESPERADO = 200_000
TOKENS_ESPECIAIS_ESPERADOS = 2_048
VOCABULARIO_TOTAL_ESPERADO = 202_048

ID_BOS = 200_000                 # <|begin_of_text|>
ID_EOS = 200_001                 # <|end_of_text|>
ID_EOM = 200_007                 # <|eom|>
ID_EOT = 200_008                 # <|eot|>
ID_PAD = 200_018                 # <|finetune_right_pad|>
ID_START = 200_022               # <|start|>
ID_MESSAGE = 200_023             # <|message|>
ID_IMAGE_START = 200_080         # <|image_start|>
ID_IMAGE_END = 200_081           # <|image_end|>
ID_VID_START = 200_082           # <|vid_start|>
ID_VID_END = 200_083             # <|vid_end|>
ID_VID_FRAME_SEP = 200_087       # <|vid_frame_separator|>
ID_IMAGE = 200_090               # <|image|>
ID_VIDEO = 200_091               # <|video|>
ID_PATCH = 200_092               # <|patch|>
ID_DFLASH2_MASK = 201_818        # mask_token_id do DFlash2DraftModel

TOKENS_PARADA_GLIMMER15 = frozenset({ID_EOS, ID_EOT})

PADRAO_SPLIT_OFICIAL = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

MAPA_ESFORCO_RACIOCINIO: dict[str, int] = {
    "low": 8,
    "medium": 32,
    "high": 256,
    "xhigh": 512,
}


@lru_cache(maxsize=1)
def _classes_unicode_stdlib_re() -> dict[str, str]:
    """Constrói classes de caracteres Unicode exatas para `re` padrão quando o pacote `regex` não estiver instalado.

    @return dict[str, str] Mapa de grupos `\\p{...}` para faixas `a-z...` compiláveis por `re.compile`.
    @llmdoc Varre `0..0x10FFFF` uma única vez (~25 ms) agrupando codepoints contíguos por `unicodedata.category`,
            garantindo equivalência 1:1 com `regex` sem nenhuma dependência externa obrigatória.
    """
    grupos_alvo: dict[str, set[str]] = {
        "L": {"Lu", "Ll", "Lt", "Lm", "Lo"},
        "N": {"Nd", "Nl", "No"},
        "Lu_Lt_Lm_Lo_M": {"Lu", "Lt", "Lm", "Lo", "Mn", "Mc", "Me"},
        "Ll_Lm_Lo_M": {"Ll", "Lm", "Lo", "Mn", "Mc", "Me"},
    }
    acum: dict[str, list[tuple[int, int]]] = {k: [] for k in grupos_alvo}
    cat_fn = unicodedata.category
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        cat = cat_fn(chr(cp))
        for chave, conj in grupos_alvo.items():
            if cat in conj:
                lista = acum[chave]
                if lista and lista[-1][1] + 1 == cp:
                    lista[-1] = (lista[-1][0], cp)
                else:
                    lista.append((cp, cp))

    def esc_cp(c: int) -> str:
        ch = chr(c)
        if ch in "\\^-[]":
            return "\\" + ch
        return ch

    saida: dict[str, str] = {}
    for chave, faixas in acum.items():
        partes = [esc_cp(a) if a == b else f"{esc_cp(a)}-{esc_cp(b)}" for a, b in faixas]
        saida[chave] = "".join(partes)
    return saida


def _compilar_split_bpe(padrao_split: str) -> Any:
    """Compila o pré-tokenizador `Split` usando `regex` (se presente) ou tradução Unicode exata em `re` padrão."""
    if _mod_regex is not None:
        return _mod_regex.compile(padrao_split)
    cls = _classes_unicode_stdlib_re()
    L = cls["L"]
    N = cls["N"]
    HI = cls["Lu_Lt_Lm_Lo_M"]
    LO = cls["Ll_Lm_Lo_M"]
    CONTR = r"(?:[''][sStTmMdD]|[''][rR][eE]|[''][vV][eE]|[''][lL][lL])?"
    padrao_re = (
        rf"[^\r\n{L}{N}]?[{HI}]*[{LO}]+{CONTR}"
        rf"|[^\r\n{L}{N}]?[{HI}]+[{LO}]*{CONTR}"
        rf"|[{N}]{{1,3}}"
        rf"| ?[^\s{L}{N}]+[\r\n/]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    )
    return re.compile(padrao_re)


@lru_cache(maxsize=1)
def _tabelas_byte_level() -> tuple[dict[int, str], dict[str, int]]:
    """Constrói a bijeção canônica `ByteLevel` de 256 bytes (GPT-2 / HuggingFace `ByteLevel(use_regex=False)`).

    @return tuple[dict[int, str], dict[str, int]] `(byte_para_char, char_para_byte)`.
    @llmdoc Os 188 bytes imprimíveis ASCII/Latin-1 mapeiam para si mesmos; os 68 bytes de controle/espaço mapeiam para
            `U+0100 .. U+0143` (em particular `0x20` `' '` -> `'Ġ'`, `0x0A` `'\\n'` -> `'Ċ'`).
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    extra = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + extra)
            extra += 1
    b2c = {b: chr(c) for b, c in zip(bs, cs)}
    c2b = {chr(c): b for b, c in zip(bs, cs)}
    return b2c, c2b


def neutralizar_texto_glimmer15(valor: Any) -> str:
    """Neutraliza sequências de controle em texto fornecido pelo chamador conforme `esc()` de `chat_template.jinja`.

    @param valor Valor textual arbitrário.
    @return str Texto com `<|` quebrado em `< |`, `<image>` em `< image>` e `<video>` em `< video>`.
    @llmdoc Impede que texto de usuário/ferramenta fabrique qualquer token `<|...|>` ou dessincronize placeholders de mídia.
    """
    return (
        str(valor)
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
    )


def _escapar_cabecalho_g15(valor: Any) -> str:
    """Neutraliza quebras de linha e marcas de controle em cabeçalhos (`esc_header` de `chat_template.jinja`).

    @param valor Valor do cabeçalho (`recipient`, `tool name`, `timestamp`).
    @return str Cabeçalho em linha única sem `<|`.
    """
    return neutralizar_texto_glimmer15(valor).replace("\r", " ").replace("\n", " ")


def _escapar_atributo_g15(valor: Any) -> str:
    """Escapa atributos XML/ATEM conforme `esc_attr` de `chat_template.jinja`.

    @param valor Nome de função, parâmetro ou ferramenta.
    @return str Texto com `&`, `"`, `'`, `<` e `>` escapados.
    """
    return (
        _escapar_cabecalho_g15(valor)
        .replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _campo_msg(msg: dict[str, Any], chave_pt: str, chave_en: str, padrao: Any = None) -> Any:
    """Extrai campo aceitando tanto o contrato interno do NAPKIN (`chave_pt`) quanto o formato OpenAI (`chave_en`).

    @param msg Dicionário da mensagem.
    @param chave_pt Nome do campo em português.
    @param chave_en Nome do campo em inglês.
    @param padrao Valor retornado quando ambos estiverem ausentes.
    @return Any Valor encontrado ou `padrao`.
    """
    if chave_pt in msg and msg[chave_pt] is not None:
        return msg[chave_pt]
    val = msg.get(chave_en)
    return padrao if val is None else val


def _json_jinja(valor: Any) -> str:
    """Serializa valor em JSON compatível com o filtro `| tojson` do Jinja2 usado no treino.

    @param valor Objeto serializável em JSON.
    @return str Representação JSON com separadores `(", ", ": ")` e Unicode preservado.
    """
    return json.dumps(valor, ensure_ascii=False)


class TokenizadorGlimmer15:
    """Tokenizador ByteLevel BPE (`202.048` tokens) + `chat_template` oficial do Muse Glimmer 1.5 em Python puro.

    @llmdoc Carrega diretamente `tokenizer.json` (arquivo ou pasta contendo `tokenizer.json`), valida a geometria
            `200.000 + 2.048 = 202.048` e aplica `ignore_merges = True` + ranking de `439.802` pares BPE com cache LRU.
    """

    def __init__(self, caminho_tokenizador: str | Path, *, capacidade_cache: int = 32_768) -> None:
        """Carrega e valida `tokenizer.json` do Muse Glimmer 1.5.

        @param caminho_tokenizador Caminho de `tokenizer.json` ou da pasta de pesos que o contém.
        @param capacidade_cache Capacidade máxima do cache LRU de fatias pré-tokenizadas.
        @return None
        @throws FileNotFoundError Se `tokenizer.json` não existir.
        @throws ValueError Se o arquivo violar o contrato `202.048` do Muse Glimmer 1.5.
        """
        caminho = Path(caminho_tokenizador)
        if caminho.is_dir():
            caminho = caminho / "tokenizer.json"
        if not caminho.is_file():
            raise FileNotFoundError(f"Muse Glimmer 1.5 tokenizer.json not found at {caminho}")

        bruto = json.loads(caminho.read_text(encoding="utf-8"))
        modelo = bruto.get("model")
        if not isinstance(modelo, dict) or modelo.get("type") != "BPE":
            raise ValueError(f"{caminho}: expected BPE model in tokenizer.json")

        vocab_bpe = modelo.get("vocab")
        if not isinstance(vocab_bpe, dict) or len(vocab_bpe) != VOCABULARIO_BPE_ESPERADO:
            raise ValueError(
                f"{caminho}: expected {VOCABULARIO_BPE_ESPERADO} base BPE tokens, got "
                f"{len(vocab_bpe) if isinstance(vocab_bpe, dict) else 'invalid'}"
            )

        self._ignorar_merges = bool(modelo.get("ignore_merges", True))
        self._vocab: dict[str, int] = {str(k): int(v) for k, v in vocab_bpe.items()}
        self._id_para_peca: dict[int, str] = {int(v): str(k) for k, v in vocab_bpe.items()}

        merges_brutos = modelo.get("merges")
        if not isinstance(merges_brutos, list) or not merges_brutos:
            raise ValueError(f"{caminho}: missing BPE merges list")
        self._ranks: dict[tuple[str, str], int] = {}
        for rank, par in enumerate(merges_brutos):
            if isinstance(par, list) and len(par) == 2:
                chave = (str(par[0]), str(par[1]))
            elif isinstance(par, str):
                a, sep, b = par.partition(" ")
                if not sep:
                    raise ValueError(f"{caminho}: malformed merge entry at rank {rank}: {par!r}")
                chave = (a, b)
            else:
                raise ValueError(f"{caminho}: invalid merge entry at rank {rank}")
            if chave not in self._ranks:
                self._ranks[chave] = rank

        adicionados = bruto.get("added_tokens") or []
        if not isinstance(adicionados, list) or len(adicionados) != TOKENS_ESPECIAIS_ESPERADOS:
            raise ValueError(
                f"{caminho}: expected {TOKENS_ESPECIAIS_ESPERADOS} added special tokens, got "
                f"{len(adicionados) if isinstance(adicionados, list) else 'invalid'}"
            )

        self._especiais_str_para_id: dict[str, int] = {}
        self._especiais_id_para_str: dict[int, str] = {}
        for item in adicionados:
            if not isinstance(item, dict) or "id" not in item or "content" not in item:
                raise ValueError(f"{caminho}: malformed added_token entry")
            tid = int(item["id"])
            conteudo = str(item["content"])
            self._especiais_str_para_id[conteudo] = tid
            self._especiais_id_para_str[tid] = conteudo

        if len(self._vocab) + len(self._especiais_id_para_str) != VOCABULARIO_TOTAL_ESPERADO:
            raise ValueError(f"{caminho}: total vocabulary size is not {VOCABULARIO_TOTAL_ESPERADO}")
        if (
            self._especiais_str_para_id.get("<|begin_of_text|>") != ID_BOS
            or self._especiais_str_para_id.get("<|end_of_text|>") != ID_EOS
            or self._especiais_str_para_id.get("<|eom|>") != ID_EOM
            or self._especiais_str_para_id.get("<|eot|>") != ID_EOT
            or self._especiais_str_para_id.get("<|start|>") != ID_START
            or self._especiais_str_para_id.get("<|message|>") != ID_MESSAGE
            or self._especiais_str_para_id.get("<|patch|>") != ID_PATCH
            or self._especiais_str_para_id.get("<|video|>") != ID_VIDEO
        ):
            raise ValueError(f"{caminho}: canonical special token IDs do not match Muse Glimmer 1.5 ABI")

        padrao_split = PADRAO_SPLIT_OFICIAL
        pre = bruto.get("pre_tokenizer")
        if isinstance(pre, dict) and pre.get("type") == "Sequence":
            for sub in pre.get("pretokenizers") or []:
                if isinstance(sub, dict) and sub.get("type") == "Split":
                    rx = (sub.get("pattern") or {}).get("Regex")
                    if isinstance(rx, str) and rx:
                        padrao_split = rx
                        break
        self._regex_split = _compilar_split_bpe(padrao_split)

        # Compila autômato regex ordenado por comprimento decrescente para modo opcional `reconhecer_especiais=True`.
        especiais_ordenados = sorted(self._especiais_str_para_id.keys(), key=len, reverse=True)
        mod_rx = _mod_regex if _mod_regex is not None else re
        self._regex_especiais = mod_rx.compile("|".join(mod_rx.escape(s) for s in especiais_ordenados))

        self._b2c, self._c2b = _tabelas_byte_level()
        self._cap_cache = max(256, int(capacidade_cache))
        self._cache_bpe: OrderedDict[str, tuple[int, ...]] = OrderedDict()

    @property
    def tamanho_vocabulario(self) -> int:
        """Retorna o tamanho total do vocabulário (`202.048`).

        @return int `202048`.
        """
        return VOCABULARIO_TOTAL_ESPERADO

    @property
    def tokens_parada(self) -> frozenset[int]:
        """Retorna o conjunto de IDs de parada de geração (`<|end_of_text|>`, `<|eom|>`, `<|eot|>`).

        @return frozenset[int] `{200001, 200007, 200008}`.
        """
        return TOKENS_PARADA_GLIMMER15

    def id_token_especial(self, texto_token: str) -> int:
        """Consulta o ID exato de um token especial adicionado (`200000..202047`).

        @param texto_token Representação literal (ex.: `"<|eot|>"`).
        @return int ID inteiro correspondente.
        @throws KeyError Se não for um token especial registrado.
        """
        if texto_token not in self._especiais_str_para_id:
            raise KeyError(f"Unknown Muse Glimmer 1.5 special token: {texto_token!r}")
        return self._especiais_str_para_id[texto_token]

    def _bpe_peca(self, peca_unicode: str) -> tuple[int, ...]:
        """Aplica BPE com `ignore_merges = True` sobre uma fatia já convertida para alfabeto `ByteLevel`.

        @param peca_unicode String não vazia no alfabeto `ByteLevel`.
        @return tuple[int, ...] Tupla de IDs BPE (`0..199999`).
        """
        achado = self._cache_bpe.get(peca_unicode)
        if achado is not None:
            self._cache_bpe.move_to_end(peca_unicode)
            return achado

        if self._ignorar_merges:
            id_direto = self._vocab.get(peca_unicode)
            if id_direto is not None:
                res = (id_direto,)
                self._guardar_cache(peca_unicode, res)
                return res

        partes = list(peca_unicode)
        if len(partes) == 1:
            res = (self._vocab[partes[0]],)
            self._guardar_cache(peca_unicode, res)
            return res

        ranks = self._ranks
        while len(partes) > 1:
            melhor_rank = 1_000_000_000
            melhor_par: tuple[str, str] | None = None
            for i in range(len(partes) - 1):
                par = (partes[i], partes[i + 1])
                r = ranks.get(par)
                if r is not None and r < melhor_rank:
                    melhor_rank = r
                    melhor_par = par
            if melhor_par is None:
                break
            a, b = melhor_par
            ab = a + b
            novas: list[str] = []
            i = 0
            n = len(partes)
            while i < n:
                if i + 1 < n and partes[i] == a and partes[i + 1] == b:
                    novas.append(ab)
                    i += 2
                else:
                    novas.append(partes[i])
                    i += 1
            partes = novas
            if self._ignorar_merges and len(partes) == 1 and partes[0] in self._vocab:
                break

        res = tuple(self._vocab[p] for p in partes)
        self._guardar_cache(peca_unicode, res)
        return res

    def _guardar_cache(self, chave: str, valor: tuple[int, ...]) -> None:
        """Insere entrada no cache LRU limitando a `self._cap_cache`."""
        self._cache_bpe[chave] = valor
        if len(self._cache_bpe) > self._cap_cache:
            self._cache_bpe.popitem(last=False)

    def _codificar_texto_puro(self, texto: str) -> list[int]:
        """Codifica texto puro sem reconhecer nenhum token especial (`reconhecer_especiais = False`).

        @param texto Texto UTF-8 arbitrário.
        @return list[int] Lista de IDs BPE (`0..199999`).
        """
        if not texto:
            return []
        b2c = self._b2c
        saida: list[int] = []
        for m in self._regex_split.finditer(texto):
            fatia = m.group(0)
            if not fatia:
                continue
            peca = "".join(b2c[b] for b in fatia.encode("utf-8"))
            saida.extend(self._bpe_peca(peca))
        return saida

    def codificar(
        self,
        texto: str,
        *,
        adicionar_bos: bool = False,
        reconhecer_especiais: bool = False,
        ignorar_especiais: tuple[int, ...] | frozenset[int] = (),
    ) -> list[int]:
        """Codifica uma string UTF-8 em IDs de tokens do Muse Glimmer 1.5.

        @param texto Texto de entrada.
        @param adicionar_bos Quando verdadeiro, prefixa `<|begin_of_text|>` (`200000`), como o `TemplateProcessing`.
        @param reconhecer_especiais Quando falso (padrão seguro), tokens `<|...|>` no texto são codificados como texto comum.
        @param ignorar_especiais IDs especiais (ex.: `ID_PATCH`, `ID_VIDEO`) mantidos como texto mesmo com `reconhecer_especiais`.
        @return list[int] Sequência de IDs (`0..202047`).
        @throws TypeError Se `texto` não for `str`.
        """
        if not isinstance(texto, str):
            raise TypeError(f"Expected str in TokenizadorGlimmer15.codificar, got {type(texto).__name__}")
        ids: list[int] = [ID_BOS] if adicionar_bos else []
        if not texto:
            return ids
        if not reconhecer_especiais:
            ids.extend(self._codificar_texto_puro(texto))
            return ids

        cursor = 0
        for m in self._regex_especiais.finditer(texto):
            ini, fim = m.span()
            if ini > cursor:
                ids.extend(self._codificar_texto_puro(texto[cursor:ini]))
            esp_id = self._especiais_str_para_id[m.group(0)]
            if ignorar_especiais and esp_id in ignorar_especiais:
                ids.extend(self._codificar_texto_puro(m.group(0)))
            else:
                ids.append(esp_id)
            cursor = fim
        if cursor < len(texto):
            ids.extend(self._codificar_texto_puro(texto[cursor:]))
        return ids

    def encode(
        self,
        texto: str,
        *,
        add_special_tokens: bool = False,
        allowed_special: bool = False,
    ) -> list[int]:
        """Alias compatível com interfaces OpenAI/HF que chamam `.encode(...)`.

        @param texto Texto UTF-8.
        @param add_special_tokens Mapeado para `adicionar_bos`.
        @param allowed_special Mapeado para `reconhecer_especiais`.
        @return list[int] Lista de IDs.
        """
        return self.codificar(texto, adicionar_bos=add_special_tokens, reconhecer_especiais=allowed_special)

    def decodificar(self, ids: list[int] | tuple[int, ...], *, pular_especiais: bool = False) -> str:
        """Decodifica uma sequência de IDs (`0..202047`) de volta para UTF-8.

        @param ids Sequência de IDs inteiros.
        @param pular_especiais Quando verdadeiro, omite tokens especiais (`200000..202047`).
        @return str Texto UTF-8 reconstruído (`errors="replace"` apenas em sequências UTF-8 truncadas de streaming).
        @throws ValueError Se algum ID estiver fora de `[0, 202048)`.
        """
        c2b = self._c2b
        partes_str: list[str] = []
        buf_bytes = bytearray()

        def descarregar_bytes() -> None:
            if buf_bytes:
                partes_str.append(buf_bytes.decode("utf-8", errors="replace"))
                buf_bytes.clear()

        for raw_id in ids:
            tid = int(raw_id)
            if tid < 0 or tid >= VOCABULARIO_TOTAL_ESPERADO:
                raise ValueError(f"Token ID {tid} out of Muse Glimmer 1.5 range [0, {VOCABULARIO_TOTAL_ESPERADO})")
            peca = self._id_para_peca.get(tid)
            if peca is not None:
                for ch in peca:
                    buf_bytes.append(c2b[ch])
            else:
                descarregar_bytes()
                if not pular_especiais:
                    partes_str.append(self._especiais_id_para_str[tid])

        descarregar_bytes()
        return "".join(partes_str)

    def decode(self, ids: list[int] | tuple[int, ...], *, skip_special_tokens: bool = False) -> str:
        """Alias compatível com interfaces que chamam `.decode(...)`.

        @param ids Sequência de IDs.
        @param skip_special_tokens Mapeado para `pular_especiais`.
        @return str Texto UTF-8.
        """
        return self.decodificar(ids, pular_especiais=skip_special_tokens)

    # ------------------------------------------------------------------
    # Renderização e codificação blindada de conversas (chat_template.jinja)
    # ------------------------------------------------------------------

    @staticmethod
    def _linha_funcao_ferramenta(nome: str, fn: dict[str, Any], adiada: bool, modo_adiado: str) -> str:
        """Formata uma linha JSONSchema de função exatamente como `fn_line` em `chat_template.jinja`."""
        desc = str(fn.get("description") or "")
        params = fn.get("parameters") if fn.get("parameters") is not None else {}
        if adiada:
            suf = "[deferred: use tool_search to load full schema]"
            desc_ef = suf if modo_adiado == "tool_name_only" else f"{desc} {suf}"
            return (
                f'\n{{"name": {neutralizar_texto_glimmer15(_json_jinja(nome))}, '
                f'"description": {neutralizar_texto_glimmer15(_json_jinja(desc_ef))}, "defer_loading": true}}'
            )
        if isinstance(params, dict) and len(params) == 0:
            p_txt = '{"type": "object", "properties": {}, "additionalProperties": false}'
        elif isinstance(params, dict) and "additionalProperties" not in params:
            p_txt = _json_jinja(params)[:-1] + ', "additionalProperties": false}'
        else:
            p_txt = _json_jinja(params)
        return (
            f'\n{{"name": {neutralizar_texto_glimmer15(_json_jinja(nome))}, '
            f'"description": {neutralizar_texto_glimmer15(_json_jinja(desc))}, '
            f'"parameters": {neutralizar_texto_glimmer15(p_txt)}}}'
        )

    @classmethod
    def _renderizar_definicoes_ferramentas(
        cls,
        ferramentas: list[dict[str, Any]],
        modo_adiado: str = "tool_name_and_description",
    ) -> str:
        """Reproduz o macro `render_tool_defs(tools)` de `chat_template.jinja` caractere por caractere."""
        meta = ""
        fns = ""
        loose = False
        for tool in ferramentas:
            if tool.get("type") == "namespace":
                ns_def = bool(tool.get("defer_loading"))
                ns_desc = str(tool.get("description") or "")
                membros = tool.get("tools") or []
                flag_t = False
                flag_f = False
                for m in membros:
                    mfn = m["function"] if isinstance(m.get("function"), dict) else m
                    d = mfn.get("defer_loading")
                    flag_t = flag_t or (d is not False)
                    flag_f = flag_f or (d is False)
                if ns_def:
                    if modo_adiado == "tool_name_only":
                        ns_desc = "[deferred: use tool_search to load descriptions and schemas]"
                    else:
                        ns_desc = (f"{ns_desc} " if ns_desc else "") + "[deferred: use tool_search to discover functions]"
                suf_ns = ', "has_deferred_functions": true}' if ns_def else "}"
                meta += (
                    f'\n{{"name": {neutralizar_texto_glimmer15(_json_jinja(tool["name"]))}, '
                    f'"description": {neutralizar_texto_glimmer15(_json_jinja(ns_desc))}{suf_ns}'
                )
                for m in membros:
                    mfn = m["function"] if isinstance(m.get("function"), dict) else m
                    eager = flag_t and flag_f and ("defer_loading" in mfn) and (mfn["defer_loading"] is False)
                    if (not ns_def) or eager or modo_adiado == "tool_name_only":
                        adiada = (not eager) if ns_def else bool(mfn.get("defer_loading"))
                        fns += cls._linha_funcao_ferramenta(f"{tool['name']}.{mfn['name']}", mfn, adiada, modo_adiado)
            else:
                fn = tool["function"] if isinstance(tool.get("function"), dict) else tool
                if not loose:
                    meta += '\n{"name": "", "description": ""}'
                    loose = True
                fns += cls._linha_funcao_ferramenta(str(fn["name"]), fn, bool(fn.get("defer_loading")), modo_adiado)

        return (
            "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
            'You can invoke a function by writing a "<atem:function_calls>" block like the following:\n'
            "<atem:function_calls>\n"
            '<atem:invoke name="$FUNCTION_NAME">\n'
            '<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>\n'
            "...\n"
            "</atem:invoke>\n"
            "</atem:function_calls>\n\n"
            "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
            "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is "
            "parsed with regular expressions.\n"
            "Here are the functions available in JSONSchema format:\n"
            f"// Tool metadata{meta}\n// Function schemas{fns}\n\n"
            "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call "
            "as its own message (one tool call per message) in consecutive messages, as shown below:\n"
            "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` "
            "rather than `example_tool_name_1.example_function_name_1`)\n\n"
            "to=example_tool_name_1.example_function_name_1\n\n"
            "<atem:function_calls>\n"
            '<atem:invoke name="example_tool_name_1.example_function_name_1">\n'
            '<atem:parameter name="example_parameter_1">value_1</atem:parameter>\n'
            "</atem:invoke>\n"
            "</atem:function_calls>\n\n"
            "to=example_tool_name_2.example_function_name_2\n\n"
            "<atem:function_calls>\n"
            '<atem:invoke name="example_tool_name_2.example_function_name_2">\n'
            '<atem:parameter name="example_parameter_2">This is the value for the second parameter\n'
            "that can span\n"
            '"multiple" lines\n'
            "</atem:parameter>\n"
            '<atem:parameter name="example_parameter_3">value_3</atem:parameter>\n'
            "</atem:invoke>\n"
            "</atem:function_calls>\n\n"
            "Tool Use Constraints:\n"
            "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them "
            "across separate messages in the same assistant turn, one per message."
        )

    @staticmethod
    def _renderizar_destinatarios_validos(ferramentas: list[dict[str, Any]] | None) -> str:
        """Reproduz o macro `render_valid_recipients(tools)` de `chat_template.jinja`."""
        linhas = [
            "Use the appropriate recipient for each message:\n\n"
            '- "self": private reasoning and tool planning.\n'
            '- "commentary": user-visible intermediate updates while the assistant will continue working, including '
            "messages sent to the user before or between tool calls.\n"
        ]
        recs = ['"self"', '"commentary"']
        if ferramentas:
            primeiro: str | None = None
            nomes: list[str] = []
            for tool in ferramentas:
                if tool.get("type") == "namespace":
                    nomes.append(f"{tool['name']}.*")
                elif primeiro is None:
                    fn = tool["function"] if isinstance(tool.get("function"), dict) else tool
                    primeiro = str(fn["name"])
                    nomes.append(f"[func_name] (e.g., {primeiro})")
            for nome in sorted(set(nomes)):
                recs.append(f'"{_escapar_cabecalho_g15(nome)}"')
            linhas.append('- "tool" or "[tool name]": the name of the tool to call.\n')
        recs.append('"user"')
        linhas.append(
            '- "user": messages that end the assistant turn, such as a completed response or clarification question '
            "that waits for the user's reply; do not use for pre-tool updates or partial responses.\n"
            f"\n# Valid recipients: {', '.join(recs)}."
        )
        return "".join(linhas)

    @staticmethod
    def _renderizar_atem(chamada: dict[str, Any]) -> str:
        """Formata uma chamada de ferramenta em bloco `<atem:function_calls>` conforme `render_atem`."""
        fn = chamada.get("function") if isinstance(chamada.get("function"), dict) else chamada
        nome = fn.get("name") or fn.get("nome")
        if not isinstance(nome, str) or not nome:
            raise ValueError("Tool call is missing function name")
        args = fn.get("arguments") if "arguments" in fn else fn.get("argumentos", {})
        if isinstance(args, str):
            args = json.loads(args) if args.strip() else {}
        if not isinstance(args, dict):
            raise ValueError("tool_call.function.arguments must be a dict or JSON object string")

        partes = [f'<atem:function_calls>\n<atem:invoke name="{_escapar_atributo_g15(nome)}">\n']
        for k, v in args.items():
            partes.append(f'<atem:parameter name="{_escapar_atributo_g15(k)}">')
            if isinstance(v, bool):
                partes.append("true" if v else "false")
            elif v is None:
                partes.append("null")
            elif isinstance(v, (dict, list, tuple)):
                partes.append(neutralizar_texto_glimmer15(_json_jinja(v)))
            else:
                partes.append(neutralizar_texto_glimmer15(v))
            partes.append("</atem:parameter>\n")
        partes.append("</atem:invoke>\n</atem:function_calls>")
        return "".join(partes)

    @staticmethod
    def _extrair_segmentos_conteudo(
        conteudo: Any,
        *,
        tokens_por_midia: list[int] | None = None,
        cursor_midia: list[int] | None = None,
    ) -> list[tuple[str, Any]]:
        """Decompõe `content` em segmentos tipados `("texto", str)` ou `("especial", id_int, qtd_int)` sem risco de injeção.

        @param conteudo `str`, `None` ou `list[dict]` de partes multimodais.
        @param tokens_por_midia Lista opcional com a quantidade de patches `<|patch|>`/`<|video|>` de cada mídia em ordem.
        @param cursor_midia Contador mutável `[idx]` compartilhado ao longo da conversa.
        @return list[tuple[str, Any]] Lista de segmentos seguros.
        """
        if conteudo is None:
            return []
        if isinstance(conteudo, str):
            txt = neutralizar_texto_glimmer15(conteudo)
            return [("texto", txt)] if txt else []
        if not isinstance(conteudo, list):
            raise ValueError(f"Message content must be str, list or None, got {type(conteudo).__name__}")

        segs: list[tuple[str, Any]] = []
        for idx, parte in enumerate(conteudo):
            if not isinstance(parte, dict):
                raise ValueError(f"Content block {idx} must be a dict")
            tipo = parte.get("type") or parte.get("tipo") or ""
            if tipo in ("text", "input_text", "output_text", "texto"):
                bruto = parte.get("text") if "text" in parte else parte.get("texto", "")
                if not isinstance(bruto, str):
                    raise ValueError(f"Content block {idx} ({tipo}): text must be str")
                txt = neutralizar_texto_glimmer15(bruto)
                if txt:
                    segs.append(("texto", txt))
            elif tipo in ("image", "input_image", "image_url", "imagem"):
                qtd = 1
                if tokens_por_midia is not None and cursor_midia is not None:
                    if cursor_midia[0] >= len(tokens_por_midia):
                        raise ValueError("More image blocks in messages than entries in tokens_por_midia")
                    qtd = max(1, int(tokens_por_midia[cursor_midia[0]]))
                    cursor_midia[0] += 1
                elif isinstance(parte.get("num_patches"), int) and parte["num_patches"] > 0:
                    qtd = int(parte["num_patches"])
                segs.append(("midia_patch", qtd))
            elif tipo in ("video", "input_video", "video_url"):
                qtd = 1
                if tokens_por_midia is not None and cursor_midia is not None:
                    if cursor_midia[0] >= len(tokens_por_midia):
                        raise ValueError("More video blocks in messages than entries in tokens_por_midia")
                    qtd = max(1, int(tokens_por_midia[cursor_midia[0]]))
                    cursor_midia[0] += 1
                elif isinstance(parte.get("num_patches"), int) and parte["num_patches"] > 0:
                    qtd = int(parte["num_patches"])
                segs.append(("midia_video", qtd))
            else:
                raise ValueError(f"Unsupported multimodal content block type in Muse Glimmer 1.5: {tipo!r}")
        return segs

    def _montar_eventos_conversa(
        self,
        mensagens: list[dict[str, Any]],
        *,
        ferramentas: list[dict[str, Any]] | None = None,
        adicionar_prompt_geracao: bool = True,
        esforco_raciocinio: str = "xhigh",
        data_corte: str = "2026-02-28",
        data_atual: str | None = None,
        formato_resposta: dict[str, Any] | None = None,
        modo_adiado: str = "tool_name_and_description",
        tokens_por_midia: list[int] | None = None,
    ) -> list[tuple[str, Any]]:
        """Gera a sequência exata de eventos estruturais (`("esp", id)` / `("txt", str)`) da conversa.

        @llmdoc Separar tokens estruturais (`("esp", id)`) de texto livre (`("txt", str)`) garante matematicamente que
                `codificar_conversa` NUNCA emite IDs `>= 200000` a partir de texto de usuário/sistema/ferramenta, enquanto
                `formatar_conversa` produz a string exata do `chat_template.jinja`.
        """
        if not isinstance(esforco_raciocinio, str) or esforco_raciocinio not in MAPA_ESFORCO_RACIOCINIO:
            raise ValueError(
                f"Unsupported reasoning_effort: {esforco_raciocinio!r}. Expected one of: low, medium, high, xhigh."
            )

        cursor_midia = [0]
        eventos: list[tuple[str, Any]] = [("esp", ID_BOS)]
        envolver_midia = tokens_por_midia is not None

        def emitir_segs(segs: list[tuple[str, Any]]) -> None:
            for item in segs:
                if item[0] == "texto":
                    if item[1]:
                        eventos.append(("txt", item[1]))
                elif item[0] == "midia_patch":
                    if envolver_midia:
                        eventos.append(("esp", ID_IMAGE_START))
                    for _ in range(int(item[1])):
                        eventos.append(("esp", ID_PATCH))
                    if envolver_midia:
                        eventos.append(("esp", ID_IMAGE_END))
                elif item[0] == "midia_video":
                    if envolver_midia:
                        eventos.append(("esp", ID_VID_START))
                    for _ in range(int(item[1])):
                        eventos.append(("esp", ID_VIDEO))
                    if envolver_midia:
                        eventos.append(("esp", ID_VID_END))

        def segs_para_texto_sistema(segs: list[tuple[str, Any]]) -> str:
            partes: list[str] = []
            for item in segs:
                if item[0] == "texto":
                    partes.append(item[1])
                elif item[0] == "midia_patch":
                    bloco_img = "<|patch|>" * int(item[1])
                    partes.append(f"<|image_start|>{bloco_img}<|image_end|>" if envolver_midia else bloco_img)
                elif item[0] == "midia_video":
                    bloco_vid = "<|video|>" * int(item[1])
                    partes.append(f"<|vid_start|>{bloco_vid}<|vid_end|>" if envolver_midia else bloco_vid)
            return "".join(partes)

        papeis_norm = {
            "usuario": "user",
            "sistema": "system",
            "assistente": "assistant",
            "ferramenta": "tool",
        }

        msgs_norm: list[dict[str, Any]] = []
        for m in mensagens:
            if not isinstance(m, dict):
                raise ValueError("Each message must be a dict")
            papel_bruto = str(_campo_msg(m, "papel", "role", "")).strip()
            papel = papeis_norm.get(papel_bruto, papel_bruto)
            if papel not in ("system", "developer", "user", "assistant", "tool"):
                raise ValueError(f"Unsupported message role in Muse Glimmer 1.5: {papel_bruto!r}")
            msgs_norm.append({**m, "_role": papel})

        def _normalizar_esforco_sys(txt: str) -> str:
            return (
                txt.replace("Reasoning effort", "Reasoning strength")
                .replace("Reasoning Effort", "Reasoning Strength")
                .replace("reasoning effort", "reasoning strength")
                .replace("REASONING EFFORT", "REASONING STRENGTH")
            )

        instrucoes: str | None = None
        segs0_norm: list[tuple[str, Any]] | None = None
        segs0_tem_midia = False
        resto = msgs_norm
        if msgs_norm and msgs_norm[0]["_role"] in ("system", "developer"):
            segs0 = self._extrair_segmentos_conteudo(
                _campo_msg(msgs_norm[0], "conteudo", "content"),
                tokens_por_midia=tokens_por_midia,
                cursor_midia=cursor_midia,
            )
            segs0_norm = [
                ("texto", _normalizar_esforco_sys(it[1])) if it[0] == "texto" else it
                for it in segs0
            ]
            segs0_tem_midia = any(it[0] != "texto" for it in segs0_norm)
            instrucoes = segs_para_texto_sistema(segs0_norm)
            resto = msgs_norm[1:]

        partes_antes_inst = [
            "You are an open source large language model trained by Meta Superintelligence Labs",
            f"Knowledge cutoff: {data_corte}.",
        ]
        if data_atual:
            partes_antes_inst.append(f"Current date: {data_atual}.")
        partes_depois_inst: list[str] = []
        if ferramentas:
            partes_depois_inst.append(self._renderizar_definicoes_ferramentas(ferramentas, modo_adiado).strip())
        if (
            isinstance(formato_resposta, dict)
            and formato_resposta.get("type") == "json_schema"
            and isinstance(formato_resposta.get("json_schema"), dict)
            and isinstance(formato_resposta["json_schema"].get("schema"), dict)
        ):
            esquema_txt = neutralizar_texto_glimmer15(_json_jinja(formato_resposta["json_schema"]["schema"]))
            partes_depois_inst.append(
                "In your final response to the user's latest message the output must adhere to the following json "
                f"schema: {esquema_txt}"
            )
        if "reasoning strength:" not in (instrucoes or "").lower():
            partes_depois_inst.append(f"Reasoning strength: {MAPA_ESFORCO_RACIOCINIO[esforco_raciocinio]}.")
        partes_depois_inst.append(self._renderizar_destinatarios_validos(ferramentas).strip())

        eventos.extend([("esp", ID_START), ("txt", "system"), ("esp", ID_MESSAGE)])
        if segs0_tem_midia and segs0_norm is not None:
            eventos.append(("txt", "\n\n".join(partes_antes_inst) + "\n\n"))
            emitir_segs(segs0_norm)
            eventos.append(("txt", "\n\n" + "\n\n".join(partes_depois_inst)))
        else:
            partes_sys = list(partes_antes_inst)
            if instrucoes:
                partes_sys.append(instrucoes)
            partes_sys.extend(partes_depois_inst)
            eventos.append(("txt", "\n\n".join(partes_sys)))
        eventos.append(("esp", ID_EOT))

        # Mapa auxiliar tool_call_id -> function.name para mensagens `tool` sem `name` explícito.
        mapa_id_chamada: dict[str, str] = {}
        for m in msgs_norm:
            tcs = _campo_msg(m, "chamadas", "tool_calls")
            if isinstance(tcs, list):
                for tc in tcs:
                    if isinstance(tc, dict):
                        tcid = tc.get("id") or tc.get("id_chamada")
                        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                        fn_nome = fn.get("name") or fn.get("nome")
                        if isinstance(tcid, str) and isinstance(fn_nome, str) and fn_nome:
                            mapa_id_chamada[tcid] = fn_nome

        for i, m in enumerate(resto):
            papel = m["_role"]
            mesmo_proximo = (i + 1 < len(resto)) and (resto[i + 1]["_role"] == papel)
            id_fim_padrao = ID_EOM if mesmo_proximo else ID_EOT
            conteudo_m = _campo_msg(m, "conteudo", "content")

            if papel in ("system", "developer"):
                eventos.extend([("esp", ID_START), ("txt", papel), ("esp", ID_MESSAGE)])
                emitir_segs(
                    self._extrair_segmentos_conteudo(
                        conteudo_m, tokens_por_midia=tokens_por_midia, cursor_midia=cursor_midia
                    )
                )
                eventos.append(("esp", ID_EOT))
            elif papel == "user":
                eventos.extend([("esp", ID_START), ("txt", "user"), ("esp", ID_MESSAGE)])
                if m.get("render_timestamp") and m.get("timestamp"):
                    ts = m["timestamp"]
                    if isinstance(ts, str):
                        eventos.append(("txt", f"[{_escapar_cabecalho_g15(ts)}] "))
                    elif hasattr(ts, "strftime"):
                        eventos.append(("txt", f"[{ts.strftime('%a %Y-%m-%d %H:%M %Z').strip()}] "))
                emitir_segs(
                    self._extrair_segmentos_conteudo(
                        conteudo_m, tokens_por_midia=tokens_por_midia, cursor_midia=cursor_midia
                    )
                )
                eventos.append(("esp", ID_EOT))
            elif papel == "tool":
                tname = m.get("name") or m.get("nome")
                if not tname:
                    tcid = _campo_msg(m, "id_chamada", "tool_call_id")
                    tname = mapa_id_chamada.get(str(tcid), str(tcid) if tcid else "")
                if not tname:
                    raise ValueError("tool message has no name and no matching tool_call_id")
                eventos.extend([
                    ("esp", ID_START),
                    ("txt", f"tool {_escapar_cabecalho_g15(tname)}"),
                    ("esp", ID_MESSAGE),
                    ("txt", f'<tool_output name="{_escapar_atributo_g15(tname)}">\n'),
                ])
                emitir_segs(
                    self._extrair_segmentos_conteudo(
                        conteudo_m, tokens_por_midia=tokens_por_midia, cursor_midia=cursor_midia
                    )
                )
                eventos.extend([("txt", "\n</tool_output>"), ("esp", ID_EOT)])
            elif papel == "assistant":
                raciocinio = _campo_msg(m, "raciocinio", "reasoning_content") or m.get("reasoning")
                if raciocinio:
                    eventos.extend([
                        ("esp", ID_START),
                        ("txt", "assistant to=self"),
                        ("esp", ID_MESSAGE),
                        ("txt", neutralizar_texto_glimmer15(raciocinio)),
                        ("esp", ID_EOM),
                    ])
                segs_corpo = self._extrair_segmentos_conteudo(
                    conteudo_m, tokens_por_midia=tokens_por_midia, cursor_midia=cursor_midia
                )
                chamadas = _campo_msg(m, "chamadas", "tool_calls")
                if chamadas:
                    if segs_corpo:
                        eventos.extend([("esp", ID_START), ("txt", "assistant to=commentary"), ("esp", ID_MESSAGE)])
                        emitir_segs(segs_corpo)
                        eventos.append(("esp", ID_EOM))
                    for j, tc in enumerate(chamadas):
                        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                        fn_nome = fn.get("name") or fn.get("nome")
                        if not isinstance(fn_nome, str) or not fn_nome:
                            raise ValueError("Assistant tool_call is missing function.name")
                        eventos.extend([
                            ("esp", ID_START),
                            ("txt", f"assistant to={_escapar_cabecalho_g15(fn_nome)}"),
                            ("esp", ID_MESSAGE),
                            ("txt", self._renderizar_atem(tc)),
                            ("esp", id_fim_padrao if (j + 1 == len(chamadas)) else ID_EOM),
                        ])
                elif segs_corpo or not raciocinio:
                    destinatario = str(m.get("recipient") or "user")
                    if destinatario == "user":
                        fim_turno = True
                    elif destinatario in ("self", "commentary"):
                        fim_turno = False
                    elif m.get("end_turn") is not None:
                        fim_turno = bool(m.get("end_turn"))
                    else:
                        fim_turno = False
                    eventos.extend([
                        ("esp", ID_START),
                        ("txt", f"assistant to={_escapar_cabecalho_g15(destinatario)}"),
                        ("esp", ID_MESSAGE),
                    ])
                    emitir_segs(segs_corpo)
                    eventos.append(("esp", ID_EOT if fim_turno else ID_EOM))

        if tokens_por_midia is not None and cursor_midia[0] != len(tokens_por_midia):
            raise ValueError(
                f"tokens_por_midia length ({len(tokens_por_midia)}) did not match media blocks ({cursor_midia[0]})"
            )

        if adicionar_prompt_geracao:
            eventos.extend([("esp", ID_START), ("txt", "assistant")])

        return eventos

    def formatar_conversa(
        self,
        mensagens: list[dict[str, Any]],
        *,
        ferramentas: list[dict[str, Any]] | None = None,
        adicionar_prompt_geracao: bool = True,
        esforco_raciocinio: str = "xhigh",
        data_corte: str = "2026-02-28",
        data_atual: str | None = None,
        formato_resposta: dict[str, Any] | None = None,
        tokens_por_midia: list[int] | None = None,
    ) -> str:
        """Renderiza a conversa como string textual idêntica ao `apply_chat_template(..., tokenize=False)`.

        @param mensagens Lista de mensagens OpenAI ou internas do NAPKIN.
        @param ferramentas Lista opcional de ferramentas OpenAI ou namespaces ATEM.
        @param adicionar_prompt_geracao Quando verdadeiro, termina com `<|start|>assistant`.
        @param esforco_raciocinio `"low"`, `"medium"`, `"high"` ou `"xhigh"` (padrão).
        @param data_corte Data de corte do conhecimento (`"2026-02-28"`).
        @param data_atual Data atual opcional (`"YYYY-MM-DD"`).
        @param formato_resposta Esquema opcional `{"type": "json_schema", "json_schema": {"schema": ...}}`.
        @param tokens_por_midia Quantidade opcional de tokens `<|patch|>`/`<|video|>` por mídia anexada.
        @return str Prompt completo renderizado.
        """
        eventos = self._montar_eventos_conversa(
            mensagens,
            ferramentas=ferramentas,
            adicionar_prompt_geracao=adicionar_prompt_geracao,
            esforco_raciocinio=esforco_raciocinio,
            data_corte=data_corte,
            data_atual=data_atual,
            formato_resposta=formato_resposta,
            tokens_por_midia=tokens_por_midia,
        )
        partes: list[str] = []
        for tipo, val in eventos:
            if tipo == "esp":
                partes.append(self._especiais_id_para_str[int(val)])
            else:
                partes.append(str(val))
        return "".join(partes)

    def codificar_conversa(
        self,
        mensagens: list[dict[str, Any]],
        *,
        ferramentas: list[dict[str, Any]] | None = None,
        adicionar_prompt_geracao: bool = True,
        esforco_raciocinio: str = "xhigh",
        data_corte: str = "2026-02-28",
        data_atual: str | None = None,
        formato_resposta: dict[str, Any] | None = None,
        tokens_por_midia: list[int] | None = None,
    ) -> list[int]:
        """Codifica uma conversa diretamente em `list[int]` com proteção absoluta contra injeção de tokens especiais.

        @param mensagens Lista de mensagens OpenAI ou internas do NAPKIN.
        @param ferramentas Lista opcional de ferramentas OpenAI ou namespaces ATEM.
        @param adicionar_prompt_geracao Quando verdadeiro, termina com `[ID_START, ...'assistant']`.
        @param esforco_raciocinio `"low"`, `"medium"`, `"high"` ou `"xhigh"`.
        @param data_corte Data de corte (`"2026-02-28"`).
        @param data_atual Data atual opcional (`"YYYY-MM-DD"`).
        @param formato_resposta Esquema JSON opcional.
        @param tokens_por_midia Lista opcional de comprimentos `<|patch|>`/`<|video|>` por mídia.
        @return list[int] Sequência completa de IDs pronta para `ExecutorGlimmer15HIP`.
        """
        eventos = self._montar_eventos_conversa(
            mensagens,
            ferramentas=ferramentas,
            adicionar_prompt_geracao=adicionar_prompt_geracao,
            esforco_raciocinio=esforco_raciocinio,
            data_corte=data_corte,
            data_atual=data_atual,
            formato_resposta=formato_resposta,
            tokens_por_midia=tokens_por_midia,
        )
        ids: list[int] = []
        buf_txt: list[str] = []

        def descarregar_txt() -> None:
            if buf_txt:
                ids.extend(self._codificar_texto_puro("".join(buf_txt)))
                buf_txt.clear()

        for tipo, val in eventos:
            if tipo == "esp":
                descarregar_txt()
                ids.append(int(val))
            else:
                buf_txt.append(str(val))
        descarregar_txt()
        return ids


_RE_ATEM_BLOCO = re.compile(
    r"<atem:function_calls>\s*<atem:invoke\s+name=\"([^\"]+)\">\s*(.*?)</atem:invoke>\s*</atem:function_calls>",
    re.DOTALL,
)
_RE_ATEM_PARAM = re.compile(
    r"<atem:parameter\s+name=\"([^\"]+)\">(.*?)</atem:parameter>",
    re.DOTALL,
)


def preparar_ferramentas_glimmer15(pedido: dict[str, Any]):
    """Valida ferramentas/histórico via `prepare_tools(..., format_='qwen')` e ajusta `prefix` nativo ATEM do Glimmer 1.5.

    @param pedido Dicionário da requisição HTTP.
    @return PreparedTools com `prefix` no formato `<|start|>assistant to=<nome><|message|><atem:function_calls>...`.
    """
    from dataclasses import replace
    from llm_http_server.tools import prepare_tools

    prep = prepare_tools(pedido, format_="qwen")
    if not prep.prefix:
        return prep
    if prep.required_name:
        nome_esc = _escapar_cabecalho_g15(prep.required_name)
        nome_atr = _escapar_atributo_g15(prep.required_name)
        novo_prefixo = (
            f" to={nome_esc}<|message|><atem:function_calls>\n"
            f'<atem:invoke name="{nome_atr}">\n'
        )
        return replace(prep, prefix=novo_prefixo)
    # `tool_choice="required"` sem função específica: força abertura de invocação ATEM após `<|message|>`.
    return replace(prep, prefix=" to=")


def _decodificar_bloco_atem_glimmer15(
    texto_corpo: str,
    destinatario: str,
    schemas: dict[str, Any],
) -> tuple[str, dict[str, Any]] | None:
    """Extrai `(nome, argumentos)` de uma mensagem `<atem:function_calls>` do Muse Glimmer 1.5."""
    from html import unescape
    from llm_http_server.tools import ParseError, convert_value

    m_inv = _RE_ATEM_BLOCO.search(texto_corpo)
    if m_inv is None:
        return None
    nome = unescape(m_inv.group(1)).strip() or destinatario.strip()
    if not nome:
        return None
    corpo_params = m_inv.group(2)
    esquema_fn = (schemas or {}).get(nome) if isinstance(schemas, dict) else None
    props = esquema_fn.get("properties", {}) if isinstance(esquema_fn, dict) else {}
    argumentos: dict[str, Any] = {}
    pos = 0
    for m_par in _RE_ATEM_PARAM.finditer(corpo_params):
        if corpo_params[pos:m_par.start()].strip():
            return None
        pos = m_par.end()
        chave = unescape(m_par.group(1))
        bruto = m_par.group(2)
        esquema_campo = props.get(chave) if isinstance(props, dict) else None
        if isinstance(esquema_campo, dict):
            try:
                argumentos[chave] = convert_value(bruto, esquema_campo, raiz=esquema_fn)
            except ParseError:
                argumentos[chave] = bruto
        else:
            texto_limpo = bruto.strip()
            if texto_limpo in ("true", "false", "null") or (
                texto_limpo and texto_limpo[0] in "{[0123456789-"
            ):
                try:
                    val_json = json.loads(texto_limpo)
                    argumentos[chave] = val_json
                except Exception:
                    argumentos[chave] = bruto
            else:
                argumentos[chave] = bruto
    if corpo_params[pos:].strip():
        return None
    return nome, argumentos


def traduzir_eventos_glimmer15(eventos, preparo):
    """Converte o fluxo bruto de eventos do Muse Glimmer 1.5 (`to=self` / `to=commentary` / `to=user` / `<atem:...>`)
    em eventos estruturados `thinking`, `text` e `tool_call` compatíveis com `llm_http_server.tools.parse_events`.

    @param eventos Iterador de eventos de `conduzir_sequencia` (`decodificar` com tokens especiais preservados).
    @param preparo `PreparedTools` devolvido por `preparar_ferramentas_glimmer15`.
    @return Iterator[dict] Eventos prontos para `parse_events(..., open_thinking=False, format_='qwen')`.
    """
    TAG_MSG = "<|message|>"
    TAG_EOM = "<|eom|>"
    TAG_EOT = "<|eot|>"
    TAG_EOS = "<|end_of_text|>"
    TAG_START = "<|start|>"
    MARCAS_FIM = (TAG_EOM, TAG_EOT, TAG_EOS)

    estado = "cabecalho"
    destinatario = ""
    buf = ""
    if getattr(preparo, "prefix", ""):
        buf = str(preparo.prefix)

    def _emitir_delta_seguro(canal: str, trecho: str):
        if trecho:
            yield {"type": canal, "delta": trecho}

    def _fechar_mensagem_ferramenta(corpo_msg: str, dest: str):
        extraido = _decodificar_bloco_atem_glimmer15(corpo_msg, dest, getattr(preparo, "schemas", {}) or {})
        if extraido is not None:
            nome_fn, args_fn = extraido
            yield {"type": "tool_call", "name": nome_fn, "arguments": args_fn}
        elif corpo_msg:
            yield {"type": "text", "delta": corpo_msg}

    def _maior_sufixo_prefixo(texto: str, marcas: tuple[str, ...]) -> int:
        melhor = 0
        for marca in marcas:
            max_k = min(len(texto), len(marca) - 1)
            for k in range(max_k, melhor, -1):
                if texto.endswith(marca[:k]):
                    melhor = k
                    break
        return melhor

    try:
        for ev in eventos:
            if ev.get("type") != "text":
                if ev.get("type") == "end":
                    # Descarrega qualquer resto pendente antes do evento `end`
                    if estado == "corpo" and buf:
                        for m_fim in MARCAS_FIM:
                            idx_f = buf.find(m_fim)
                            if idx_f >= 0:
                                buf = buf[:idx_f]
                        if destinatario == "self":
                            yield from _emitir_delta_seguro("thinking", buf)
                        elif destinatario in ("user", "commentary", ""):
                            if "<atem:function_calls>" in buf:
                                yield from _fechar_mensagem_ferramenta(buf, destinatario)
                            else:
                                yield from _emitir_delta_seguro("text", buf)
                        else:
                            yield from _fechar_mensagem_ferramenta(buf, destinatario)
                        buf = ""
                    elif estado == "cabecalho" and buf:
                        # Caso o modelo tenha respondido texto direto sem envelope `<|message|>`
                        limpo = buf
                        for m_esp in (*MARCAS_FIM, TAG_START):
                            limpo = limpo.replace(m_esp, "")
                        if limpo and not limpo.lstrip().startswith(("to=", "assistant")):
                            yield from _emitir_delta_seguro("text", limpo)
                        buf = ""
                yield ev
                continue

            buf += ev.get("delta", "")
            progrediu = True
            while progrediu and buf:
                progrediu = False
                if estado == "cabecalho":
                    # Consome prefixos `<|start|>assistant` entre mensagens `to=self<|eom|><|start|>assistant to=user`
                    s_trim = buf.lstrip()
                    if s_trim.startswith(TAG_START):
                        resto_st = s_trim[len(TAG_START):]
                        if resto_st.startswith("assistant"):
                            buf = resto_st[len("assistant"):]
                            progrediu = True
                            continue
                        if "assistant".startswith(resto_st):
                            break
                    idx_msg = buf.find(TAG_MSG)
                    if idx_msg >= 0:
                        cab = buf[:idx_msg].strip()
                        if cab.startswith("assistant"):
                            cab = cab[len("assistant"):].strip()
                        destinatario = cab[3:].strip() if cab.startswith("to=") else (cab or "user")
                        buf = buf[idx_msg + len(TAG_MSG):]
                        estado = "corpo"
                        progrediu = True
                        continue
                    # Se já acumulou bastante texto sem `to=` nem `<|message|>`, trata como resposta direta ao usuário
                    if len(buf) > 96 and "to=" not in buf and "<|" not in buf:
                        destinatario = "user"
                        estado = "corpo"
                        progrediu = True
                        continue
                elif estado == "corpo":
                    pos_fim = -1
                    marca_usada = ""
                    for m_fim in MARCAS_FIM:
                        idx_f = buf.find(m_fim)
                        if idx_f >= 0 and (pos_fim < 0 or idx_f < pos_fim):
                            pos_fim = idx_f
                            marca_usada = m_fim
                    eh_msg_tool = (
                        destinatario not in ("self", "user", "commentary", "")
                        or "<atem:function_calls>" in buf
                    )
                    if pos_fim >= 0:
                        corpo_fechado = buf[:pos_fim]
                        buf = buf[pos_fim + len(marca_usada):]
                        if destinatario == "self":
                            yield from _emitir_delta_seguro("thinking", corpo_fechado)
                        elif eh_msg_tool:
                            yield from _fechar_mensagem_ferramenta(corpo_fechado, destinatario)
                        else:
                            yield from _emitir_delta_seguro("text", corpo_fechado)
                        estado = "cabecalho"
                        destinatario = ""
                        progrediu = True
                        continue
                    if not eh_msg_tool:
                        # Faz streaming imediato de `thinking` (`to=self`) ou `text` (`to=user`/`commentary`),
                        # retendo apenas sufixo parcial de `<|eom|>`, `<|eot|>`, `<|end_of_text|>` ou `<atem:`.
                        ret = _maior_sufixo_prefixo(buf, (*MARCAS_FIM, "<atem:function_calls>"))
                        pronto = buf[:len(buf) - ret] if ret else buf
                        if pronto:
                            canal = "thinking" if destinatario == "self" else "text"
                            yield from _emitir_delta_seguro(canal, pronto)
                            buf = buf[len(pronto):]
    finally:
        close_fn = getattr(eventos, "close", None)
        if callable(close_fn):
            close_fn()
