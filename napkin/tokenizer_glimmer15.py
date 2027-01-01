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
    """Compila o pré-tokenizador `Split` usando `regex` (se presente) ou tradução Unicode exata em `re` padrão.

    @param padrao_split Expressão regular `Split` lida de `tokenizer.json`.
    @return Any Objeto de expressão regular compilado com `.finditer(texto)`.
    @llmdoc Usa `regex` nativo quando disponível; caso contrário, traduz as classes `\\p{...}` via `_classes_unicode_stdlib_re`.
    """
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
    @llmdoc Substitui `\\r` e `\\n` por espaço após `neutralizar_texto_glimmer15`, impedindo injeção de linha em cabeçalhos.
    """
    return neutralizar_texto_glimmer15(valor).replace("\r", " ").replace("\n", " ")


def _escapar_atributo_g15(valor: Any) -> str:
    """Escapa atributos XML/ATEM conforme `esc_attr` de `chat_template.jinja`.

    @param valor Nome de função, parâmetro ou ferramenta.
    @return str Texto com `&`, `"`, `'`, `<` e `>` escapados.
    @llmdoc Aplica `_escapar_cabecalho_g15` antes das entidades XML na mesma ordem do macro `esc_attr`.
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
    @llmdoc Prioriza `chave_pt` quando presente e não nulo, caindo para `chave_en` ou `padrao`.
    """
    if chave_pt in msg and msg[chave_pt] is not None:
        return msg[chave_pt]
    val = msg.get(chave_en)
    return padrao if val is None else val


def _json_jinja(valor: Any) -> str:
    """Serializa valor em JSON compatível com o filtro `| tojson` do Jinja2 usado no treino.

    @param valor Objeto serializável em JSON.
    @return str Representação JSON com separadores `(", ", ": ")` e Unicode preservado.
    @llmdoc Mantém `ensure_ascii=False` para paridade caractere por caractere com `jinja2` do checkpoint oficial.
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
        @llmdoc Valida os IDs especiais canônicos da ABI do Muse Glimmer 1.5 na abertura e prepara o autômato de especiais.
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
        @llmdoc Soma exata dos `200.000` tokens BPE (`0..199999`) com os `2.048` tokens especiais (`200000..202047`).
        """
        return VOCABULARIO_TOTAL_ESPERADO

    @property
    def tokens_parada(self) -> frozenset[int]:
        """Retorna o conjunto de IDs de parada de turno (`<|end_of_text|>` e `<|eot|>`).

        @return frozenset[int] `{200001, 200008}`.
        @llmdoc `<|eom|>` (`200007`) fecha apenas mensagens intermediárias (`assistant to=self`, `to=commentary` e
                chamadas paralelas) dentro do mesmo turno do assistente e nunca deve encerrar a geração.
        """
        return TOKENS_PARADA_GLIMMER15

    def id_token_especial(self, texto_token: str) -> int:
        """Consulta o ID exato de um token especial adicionado (`200000..202047`).

        @param texto_token Representação literal (ex.: `"<|eot|>"`).
        @return int ID inteiro correspondente.
        @throws KeyError Se não for um token especial registrado.
        @llmdoc Consulta em `O(1)` a tabela `added_tokens` validada na inicialização.
        """
        if texto_token not in self._especiais_str_para_id:
            raise KeyError(f"Unknown Muse Glimmer 1.5 special token: {texto_token!r}")
        return self._especiais_str_para_id[texto_token]

    def texto_token(self, token: int) -> str:
        """Retorna o texto individual de um ID de token para eventos `logprobs`.

        @param token ID inteiro devolvido pela cabeça do modelo.
        @return str Texto UTF-8 do token, string vazia nos tokens especiais (`200000..202047`) ou `"<id:N>"` fora do vocabulário.
        @llmdoc Mantém o mesmo contrato de `TokenizadorCru.texto_token` para uso direto em `conduzir_sequencia`.
        """
        tid = int(token)
        if tid < 0 or tid >= VOCABULARIO_TOTAL_ESPERADO:
            return f"<id:{tid}>"
        if tid >= VOCABULARIO_BPE_ESPERADO:
            return ""
        return self.decodificar([tid], pular_especiais=True)

    def _bpe_peca(self, peca_unicode: str) -> tuple[int, ...]:
        """Aplica BPE com `ignore_merges = True` sobre uma fatia já convertida para alfabeto `ByteLevel`.

        @param peca_unicode String não vazia no alfabeto `ByteLevel`.
        @return tuple[int, ...] Tupla de IDs BPE (`0..199999`).
        @llmdoc Consulta primeiro o cache LRU e o vocabulário direto (`ignore_merges`), aplicando fusões por menor rank.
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
        """Insere entrada no cache LRU limitando a `self._cap_cache`.

        @param chave Peça no alfabeto `ByteLevel`.
        @param valor Tupla de IDs BPE correspondente.
        @return None
        @llmdoc Descarta a entrada menos recentemente usada quando `len(self._cache_bpe)` ultrapassa `self._cap_cache`.
        """
        self._cache_bpe[chave] = valor
        if len(self._cache_bpe) > self._cap_cache:
            self._cache_bpe.popitem(last=False)

    def _codificar_texto_puro(self, texto: str) -> list[int]:
        """Codifica texto puro sem reconhecer nenhum token especial (`reconhecer_especiais = False`).

        @param texto Texto UTF-8 arbitrário.
        @return list[int] Lista de IDs BPE (`0..199999`).
        @llmdoc Garante que nenhuma sequência textual produza IDs `>= 200000`.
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
        @llmdoc Por padrão (`reconhecer_especiais=False`) todo `<|...|>` é codificado apenas como texto BPE comum.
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
        @llmdoc Mantém assinatura externa compatível com clientes HuggingFace/OpenAI.
        """
        return self.codificar(texto, adicionar_bos=add_special_tokens, reconhecer_especiais=allowed_special)

    def decodificar(self, ids: list[int] | tuple[int, ...], *, pular_especiais: bool = False) -> str:
        """Decodifica uma sequência de IDs (`0..202047`) de volta para UTF-8.

        @param ids Sequência de IDs inteiros.
        @param pular_especiais Quando verdadeiro, omite tokens especiais (`200000..202047`).
        @return str Texto UTF-8 reconstruído (`errors="replace"` apenas em sequências UTF-8 truncadas de streaming).
        @throws ValueError Se algum ID estiver fora de `[0, 202048)`.
        @llmdoc Acumula bytes contíguos antes da decodificação UTF-8 para não quebrar codepoints multibyte entre tokens.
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
        @llmdoc Mantém assinatura externa compatível com clientes HuggingFace/OpenAI.
        """
        return self.decodificar(ids, pular_especiais=skip_special_tokens)

    # ------------------------------------------------------------------
    # Renderização e codificação blindada de conversas (chat_template.jinja)
    # ------------------------------------------------------------------

    @staticmethod
    def _linha_funcao_ferramenta(nome: str, fn: dict[str, Any], adiada: bool, modo_adiado: str) -> str:
        """Formata uma linha JSONSchema de função exatamente como `fn_line` em `chat_template.jinja`.

        @param nome Nome qualificado ou simples da função.
        @param fn Dicionário da função (`description`, `parameters`).
        @param adiada Verdadeiro quando o carregamento do esquema completo é adiado (`defer_loading`).
        @param modo_adiado `"tool_name_and_description"` ou `"tool_name_only"`.
        @return str Linha precedida por `\\n` com o objeto JSON neutralizado.
        @llmdoc Injeta `"additionalProperties": false` quando ausente e expande `{}` para esquema de objeto vazio.
        """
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
        """Reproduz o macro `render_tool_defs(tools)` de `chat_template.jinja` caractere por caractere.

        @param ferramentas Lista de ferramentas OpenAI ou namespaces ATEM.
        @param modo_adiado Modo de renderização de funções adiadas.
        @return str Bloco completo de instruções, metadados, esquemas e exemplos ATEM.
        @llmdoc Mantém paridade exata com `chat_template.jinja` para preservar o cache de prefixo e o formato de treino.
        """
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
        """Reproduz o macro `render_valid_recipients(tools)` de `chat_template.jinja`.

        @param ferramentas Lista opcional de ferramentas declaradas na conversa.
        @return str Bloco de instruções de destinatários terminado em `# Valid recipients: ...`.
        @llmdoc Ordena destinatários de ferramentas por codepoint Unicode, idêntico ao filtro `sort(case_sensitive=true)` do Jinja.
        """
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
        """Formata uma chamada de ferramenta em bloco `<atem:function_calls>` conforme `render_atem`.

        @param chamada Dicionário da chamada (`function.name` e `function.arguments`, ou equivalentes em português).
        @return str Bloco `<atem:function_calls>...</atem:function_calls>` formatado.
        @throws ValueError Se o nome da função estiver ausente ou `arguments` não representar um objeto JSON (`dict`).
        @llmdoc Serializa booleanos (`true`/`false`), `null`, coleções JSON e escalares sem remover espaços de strings.
        """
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
        @throws ValueError Se `conteudo` ou algum bloco multimodal tiver tipo inválido ou exceder `tokens_por_midia`.
        @llmdoc Neutraliza `<|`, `<image>` e `<video>` em todo segmento textual antes da tokenização.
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
        esforco_raciocinio: str | None = "xhigh",
        data_corte: str = "2026-02-28",
        data_atual: str | None = None,
        formato_resposta: dict[str, Any] | None = None,
        modo_adiado: str = "tool_name_and_description",
        tokens_por_midia: list[int] | None = None,
    ) -> list[tuple[str, Any]]:
        """Gera a sequência exata de eventos estruturais (`("esp", id)` / `("txt", str)`) da conversa.

        @param mensagens Lista de mensagens da conversa.
        @param ferramentas Lista opcional de ferramentas ou namespaces ATEM.
        @param adicionar_prompt_geracao Quando verdadeiro, acrescenta `<|start|>assistant` ao final.
        @param esforco_raciocinio `"low"` (`8`), `"medium"` (`32`), `"high"` (`256`) ou `"xhigh"` (`512`); `None` ou `""`
               assumem `"xhigh"` exatamente como `reasoning_effort | default('xhigh', true)` no `chat_template.jinja`.
        @param data_corte Data de corte do conhecimento (`"2026-02-28"`).
        @param data_atual Data atual opcional (`"YYYY-MM-DD"`).
        @param formato_resposta Esquema JSON opcional (`response_format`).
        @param modo_adiado Modo de renderização de ferramentas com `defer_loading`.
        @param tokens_por_midia Lista opcional com a contagem de tokens visuais por mídia anexada.
        @return list[tuple[str, Any]] Sequência de pares `("esp", token_id)` e `("txt", texto_neutralizado)`.
        @throws ValueError Se `esforco_raciocinio`, papéis, mensagens `tool` ou contagens de mídia violarem o template oficial.
        @llmdoc Separar tokens estruturais (`("esp", id)`) de texto livre (`("txt", str)`) garante matematicamente que
                `codificar_conversa` NUNCA emite IDs `>= 200000` a partir de texto de usuário/sistema/ferramenta, enquanto
                `formatar_conversa` produz a string exata do `chat_template.jinja`. O template oficial do Muse Glimmer 1.5
                aceita exclusivamente `low`/`medium`/`high`/`xhigh` (não possui nível `none`/`off` nem pré-fecha `to=self`);
                quando o chamador desliga o pensamento na API (`enable_thinking=False`), o adaptador reduz o esforço para
                `"low"` (`Reasoning strength: 8.`).
        """
        esforco_efetivo = "xhigh" if (esforco_raciocinio is None or esforco_raciocinio == "") else esforco_raciocinio
        if not isinstance(esforco_efetivo, str) or esforco_efetivo not in MAPA_ESFORCO_RACIOCINIO:
            raise ValueError(
                f"Unsupported reasoning_effort: {esforco_efetivo}. Expected one of: low, medium, high, xhigh."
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
            partes_depois_inst.append(f"Reasoning strength: {MAPA_ESFORCO_RACIOCINIO[esforco_efetivo]}.")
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
                    if tcid is not None:
                        tcid_txt = str(tcid)
                        tname = mapa_id_chamada.get(tcid_txt, tcid_txt if tcid else "")
                    else:
                        tname = ""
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
                # Os IDs de chamadas só são únicos na mensagem que abriu o lote.
                mapa_id_chamada.clear()
                raciocinio = (
                    _campo_msg(m, "raciocinio", "reasoning_content")
                    or m.get("reasoning")
                    or m.get("thinking")
                )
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
                        tcid = tc.get('id') or tc.get('id_chamada')
                        if isinstance(tcid, str) and tcid:
                            mapa_id_chamada[tcid] = fn_nome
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
        esforco_raciocinio: str | None = "xhigh",
        data_corte: str = "2026-02-28",
        data_atual: str | None = None,
        formato_resposta: dict[str, Any] | None = None,
        tokens_por_midia: list[int] | None = None,
    ) -> str:
        """Renderiza a conversa como string textual idêntica ao `apply_chat_template(..., tokenize=False)`.

        @param mensagens Lista de mensagens OpenAI ou internas do NAPKIN.
        @param ferramentas Lista opcional de ferramentas OpenAI ou namespaces ATEM.
        @param adicionar_prompt_geracao Quando verdadeiro, termina com `<|start|>assistant`.
        @param esforco_raciocinio `"low"`, `"medium"`, `"high"` ou `"xhigh"` (padrão; `None`/`""` assumem `"xhigh"`).
        @param data_corte Data de corte do conhecimento (`"2026-02-28"`).
        @param data_atual Data atual opcional (`"YYYY-MM-DD"`).
        @param formato_resposta Esquema opcional `{"type": "json_schema", "json_schema": {"schema": ...}}`.
        @param tokens_por_midia Quantidade opcional de tokens `<|patch|>`/`<|video|>` por mídia anexada.
        @return str Prompt completo renderizado.
        @throws ValueError Se algum parâmetro ou mensagem violar o contrato do `chat_template.jinja`.
        @llmdoc Materializa os eventos de `_montar_eventos_conversa` usando as strings literais dos tokens especiais.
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
        esforco_raciocinio: str | None = "xhigh",
        data_corte: str = "2026-02-28",
        data_atual: str | None = None,
        formato_resposta: dict[str, Any] | None = None,
        tokens_por_midia: list[int] | None = None,
    ) -> list[int]:
        """Codifica uma conversa diretamente em `list[int]` com proteção absoluta contra injeção de tokens especiais.

        @param mensagens Lista de mensagens OpenAI ou internas do NAPKIN.
        @param ferramentas Lista opcional de ferramentas OpenAI ou namespaces ATEM.
        @param adicionar_prompt_geracao Quando verdadeiro, termina com `[ID_START, ...'assistant']`.
        @param esforco_raciocinio `"low"`, `"medium"`, `"high"` ou `"xhigh"` (`None`/`""` assumem `"xhigh"`).
        @param data_corte Data de corte (`"2026-02-28"`).
        @param data_atual Data atual opcional (`"YYYY-MM-DD"`).
        @param formato_resposta Esquema JSON opcional.
        @param tokens_por_midia Lista opcional de comprimentos `<|patch|>`/`<|video|>` por mídia.
        @return list[int] Sequência completa de IDs pronta para `ExecutorGlimmer15HIP`.
        @throws ValueError Se algum parâmetro ou mensagem violar o contrato do `chat_template.jinja`.
        @llmdoc Concatena segmentos adjacentes de texto puro antes de `_codificar_texto_puro` para respeitar fronteiras BPE.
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


_RE_ATEM_BLOCO_EXTERNO = re.compile(
    r"<atem:function_calls>\s*(.*?)\s*</atem:function_calls>",
    re.DOTALL,
)
_RE_ATEM_INVOKE = re.compile(
    r"<atem:invoke\b[^>]*?\bname=\"([^\"]+)\"[^>]*?>\s*(.*?)</atem:invoke>(?=\s*(?:<atem:invoke\b|\Z))",
    re.DOTALL,
)
_RE_ATEM_PARAM = re.compile(
    r"<atem:parameter\b[^>]*?\bname=\"([^\"]+)\"[^>]*?>(.*?)</atem:parameter>(?=\s*(?:<atem:parameter\b|\Z))",
    re.DOTALL,
)


def preparar_ferramentas_glimmer15(pedido: dict[str, Any]):
    """Valida ferramentas/histórico via `prepare_tools(..., format_='qwen')` e ajusta `prefix` nativo ATEM do Glimmer 1.5.

    @param pedido Dicionário da requisição HTTP.
    @return PreparedTools com `prefix` no formato ` to=<nome><|message|><atem:function_calls>...` ou ` to=`.
    @throws ValueError Se a lista `tools` ou `tool_choice` for inválida.
    @llmdoc Para escolha específica (`required_name`), força o cabeçalho do destinatário e a abertura `<atem:invoke>`;
            para `tool_choice="required"` genérico, abre ` to=` após `<|start|>assistant`.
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
    # `tool_choice="required"` sem função específica: força abertura de destinatário após `<|start|>assistant`.
    return replace(prep, prefix=" to=")


def _decodificar_argumentos_atem_glimmer15(
    corpo_params: str,
    nome_fn: str,
    schemas: dict[str, Any],
) -> dict[str, Any] | None:
    """Extrai e converte os parâmetros `<atem:parameter>` de um único bloco `<atem:invoke>` do Muse Glimmer 1.5.

    @param corpo_params Trecho interno entre `<atem:invoke ...>` e `</atem:invoke>`.
    @param nome_fn Nome da função invocada.
    @param schemas Mapa `nome -> JSON Schema` das ferramentas do pedido.
    @return dict[str, Any] | None Dicionário de argumentos convertidos, ou `None` se houver texto espúrio fora das tags.
    @llmdoc Respeita `strip: false` de `response_template` em `tokenizer_config.json` (espaços em strings preservados) e
            rejeita floats não finitos (`NaN`/`Infinity`) na inferência JSON sem esquema.
    """
    from html import unescape
    from llm_http_server.tools import ParseError, _defect, convert_value

    esquema_fn = (schemas or {}).get(nome_fn) if isinstance(schemas, dict) else None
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
                    if _defect(val_json, levels_above=1) is None:
                        argumentos[chave] = val_json
                    else:
                        argumentos[chave] = bruto
                except Exception:
                    argumentos[chave] = bruto
            else:
                argumentos[chave] = bruto
    if corpo_params[pos:].strip():
        return None
    return argumentos


def _decodificar_blocos_atem_glimmer15(
    texto_corpo: str,
    destinatario: str,
    schemas: dict[str, Any],
) -> tuple[str, list[tuple[str, dict[str, Any]]], str] | None:
    """Extrai todas as invocações `<atem:invoke>` de um ou mais blocos `<atem:function_calls>` de uma mensagem.

    @param texto_corpo Corpo completo da mensagem do assistente.
    @param destinatario Destinatário declarado no cabeçalho (`to=<dest>`).
    @param schemas Mapa `nome -> JSON Schema` das ferramentas do pedido.
    @return tuple[str, list[tuple[str, dict[str, Any]]], str] | None `(texto_antes, chamadas, texto_depois)`, ou `None`
            quando o bloco ATEM estiver incompleto ou malformado.
    @llmdoc Compatível com `repeats: true` do `response_template` oficial em `tokenizer_config.json` e preserva eventual
            prosa anterior ao primeiro `<atem:function_calls>` para invariância entre streaming token a token e em lote.
    """
    from html import unescape

    blocos = list(_RE_ATEM_BLOCO_EXTERNO.finditer(texto_corpo))
    if not blocos:
        return None
    texto_antes = texto_corpo[:blocos[0].start()]
    texto_depois = texto_corpo[blocos[-1].end():]
    if texto_depois.strip():
        return None
    chamadas: list[tuple[str, dict[str, Any]]] = []
    for idx_b, m_bloco in enumerate(blocos):
        if idx_b > 0 and texto_corpo[blocos[idx_b - 1].end():m_bloco.start()].strip():
            return None
        corpo_bloco = m_bloco.group(1)
        invokes = list(_RE_ATEM_INVOKE.finditer(corpo_bloco))
        if not invokes:
            return None
        pos_inv = 0
        for m_inv in invokes:
            if corpo_bloco[pos_inv:m_inv.start()].strip():
                return None
            pos_inv = m_inv.end()
            nome = unescape(m_inv.group(1)).strip() or destinatario.strip()
            if not nome:
                return None
            argumentos = _decodificar_argumentos_atem_glimmer15(m_inv.group(2), nome, schemas)
            if argumentos is None:
                return None
            chamadas.append((nome, argumentos))
        if corpo_bloco[pos_inv:].strip():
            return None
    return texto_antes, chamadas, texto_depois


def _decodificar_bloco_atem_glimmer15(
    texto_corpo: str,
    destinatario: str,
    schemas: dict[str, Any],
) -> tuple[str, dict[str, Any]] | None:
    """Extrai `(nome, argumentos)` de uma mensagem com uma única invocação `<atem:function_calls>`.

    @param texto_corpo Corpo da mensagem do assistente.
    @param destinatario Destinatário do cabeçalho (`to=<dest>`).
    @param schemas Mapa `nome -> JSON Schema` das ferramentas do pedido.
    @return tuple[str, dict[str, Any]] | None `(nome, argumentos)` quando houver invocação única válida, ou `None`.
    @llmdoc Mantido como atalho unitário sobre `_decodificar_blocos_atem_glimmer15`.
    """
    extraido = _decodificar_blocos_atem_glimmer15(texto_corpo, destinatario, schemas)
    if extraido is None or len(extraido[1]) != 1:
        return None
    return extraido[1][0]


def destinatario_glimmer15(cab_bruto: str) -> str:
    """Interpreta o cabeçalho da mesma forma no controle de orçamento e no fluxo de saída."""
    cab = cab_bruto.strip()
    while cab.startswith(('<|start|>', '<|begin_of_text|>', '<|finetune_right_pad|>')):
        cab = cab.split('>', 1)[1].strip()
    if cab == 'assistant' or cab.startswith(('assistant ', 'assistant\t', 'assistant\n', 'assistant\r')):
        cab = cab[len('assistant'):].strip()
    if cab.startswith('to='):
        return cab[3:].strip() or 'user'
    return cab or 'user'


def traduzir_eventos_glimmer15(eventos, preparo, *, validar_abertura_privada=None, fronteiras=None):
    """Converte o fluxo bruto de eventos do Muse Glimmer 1.5 (`to=self` / `to=commentary` / `to=user` / `<atem:...>`)
    em eventos estruturados `thinking`, `text` e `tool_call` compatíveis com `llm_http_server.tools.parse_events`.

    @param eventos Iterador de eventos de `conduzir_sequencia` (`decodificar` com tokens especiais preservados).
    @param fronteiras fila de posições e comprimentos a consumir dos IDs EOM e START do motor real.
    @param validar_abertura_privada com orçamento, confere o fim do cabeçalho na posição do fluxo gerado, sem prefixo.
    @param preparo `PreparedTools` devolvido por `preparar_ferramentas_glimmer15`.
    @return Iterator[dict] Eventos prontos para `parse_events(..., open_thinking=False, format_='qwen')`.
    @llmdoc Trata todas as transições de canais do protocolo oficial do Muse Glimmer 1.5:
            - `assistant to=self<|message|>...<|eom|>`: streaming incremental em `thinking` (descartando blocos `to=self`
              vazios ou compostos apenas de espaço/quebra de linha);
            - `assistant to=commentary<|message|>...<|eom|>` e `assistant to=user<|message|>...<|eot|>` (bem como
              `assistant<|message|>...<|eot|>` sem `to=` explícito ou quando `thinking` está desligado/ausente): streaming
              incremental em `text`, separando mensagens consecutivas do mesmo canal no mesmo turno sem colar palavras
              e preservando exemplos `<atem:function_calls>` em pedidos sem `tools` ou seguidos de explicação em prosa;
            - `assistant to=<ferramenta><|message|><atem:function_calls>...`: emissão de `tool_call` estruturado sem
              vazar prefixos forçados nem fragmentos ATEM malformados/truncados sob política estrita;
            - fronteiras de controle `<|eom|>`, `<|eot|>`, `<|end_of_text|>` e `<|start|>` tanto no cabeçalho (cabeçalho
              abortado sem `<|message|>`) quanto no corpo (transição sem `<|eom|>` ou com `ignore_eos`), preservando a
              ordem dos eventos `logprobs`, `phase` e `end`.
    """
    from llm_http_server.tools import perfil_ferramentas, politicas_ferramentas

    TAG_MSG = "<|message|>"
    TAG_EOM = "<|eom|>"
    TAG_EOT = "<|eot|>"
    TAG_EOS = "<|end_of_text|>"
    TAG_START = "<|start|>"
    TAG_BOS = "<|begin_of_text|>"
    TAG_PAD = "<|finetune_right_pad|>"
    MARCAS_FIM = (TAG_EOM, TAG_EOT, TAG_EOS)

    schemas = getattr(preparo, "schemas", {}) or {}
    tem_ferramentas = bool(schemas)
    estado = "cabecalho"
    destinatario = ""
    buf = ""
    prefixo_corpo_injetado = ""
    if getattr(preparo, "prefix", ""):
        buf = str(preparo.prefix)
        idx_pref_msg = buf.find(TAG_MSG)
        if idx_pref_msg >= 0:
            prefixo_corpo_injetado = buf[idx_pref_msg + len(TAG_MSG):]
    primeira_msg_com_prefixo = bool(prefixo_corpo_injetado)
    caracteres_gerados = 0

    self_viu_conteudo = False
    canal_emitiu_atual = False
    canal_viu_prosa_atual = False
    ultimo_char_canal = {"thinking": "", "text": ""}
    fechou_bloco_canal = {"thinking": False, "text": False}

    def _emitir_delta_seguro(canal: str, trecho: str):
        """Emite evento incremental `thinking` ou `text`, inserindo separador entre blocos consecutivos sem espaço.

        @param canal Nome do canal de saída (`"thinking"` ou `"text"`).
        @param trecho Texto incremental a emitir.
        @return Iterator[dict] Zero ou um evento `{"type": canal, "delta": ...}`.
        @llmdoc Evita colar palavras quando duas mensagens consecutivas do mesmo canal fecham e reabrem sem espaço.
        """
        nonlocal canal_emitiu_atual, canal_viu_prosa_atual
        if not trecho:
            return
        if fechou_bloco_canal[canal]:
            fechou_bloco_canal[canal] = False
            ult = ultimo_char_canal[canal]
            if ult and not ult.isspace() and not trecho[0].isspace():
                trecho = "\n\n" + trecho
        ultimo_char_canal[canal] = trecho[-1]
        canal_emitiu_atual = True
        if canal == "text" and trecho.strip():
            canal_viu_prosa_atual = True
        yield {"type": canal, "delta": trecho}

    def _eh_cabecalho_truncado(texto: str) -> bool:
        """Indica se `texto` parece apenas um prefixo incompleto de cabeçalho `<|start|>assistant to=...<|message|>`.

        @param texto Conteúdo pendente no estado `"cabecalho"`.
        @return bool Verdadeiro quando `texto` é vazio ou prefixo estrutural de cabeçalho truncado.
        @llmdoc Impede vazar fragmentos de controle como texto visível quando a geração corta antes de `<|message|>`.
        """
        s = texto.strip()
        if not s:
            return True
        if s.endswith("<") or "<|" in s:
            if TAG_START.startswith(s):
                return True
            if s.startswith(TAG_START):
                resto = s[len(TAG_START):].lstrip()
                if not resto or "assistant".startswith(resto):
                    return True
                if resto == "assistant" or resto.startswith(("assistant ", "assistant\t", "assistant\n", "assistant\r")):
                    resto = resto[len("assistant"):].lstrip()
                if not resto or "to=".startswith(resto):
                    return True
                if resto.startswith("to=") and not any(ch.isspace() for ch in resto[3:].strip()):
                    return True
            idx_lt = s.rfind("<")
            if idx_lt >= 0 and (
                TAG_MSG.startswith(s[idx_lt:])
                or TAG_START.startswith(s[idx_lt:])
                or any(m.startswith(s[idx_lt:]) for m in MARCAS_FIM)
            ):
                antes = s[:idx_lt].strip()
                if not antes or _eh_cabecalho_truncado(antes):
                    return True
            return False
        if "to=".startswith(s):
            return True
        if s.startswith("to="):
            rec = s[3:].strip()
            return not any(ch.isspace() for ch in rec)
        return False

    def _fechar_mensagem_ferramenta(corpo_msg: str, dest: str, *, foi_prefixo: bool, truncado: bool):
        """Finaliza uma mensagem candidata a chamada ATEM respeitando `schemas` e a política de ferramentas ativa.

        @param corpo_msg Corpo acumulado da mensagem desde `<|message|>` (ou após os deltas já transmitidos).
        @param dest Destinatário normalizado do cabeçalho (`to=<dest>`).
        @param foi_prefixo Verdadeiro quando o início do corpo veio de `preparo.prefix` (`tool_choice` forçado).
        @param truncado Verdadeiro quando a sequência encerrou em `max_tokens`.
        @return Iterator[dict] Eventos `text` e/ou `tool_call` compatíveis com `llm_http_server.tools.parse_events`.
        @llmdoc Sem `schemas` (`not tem_ferramentas`), canais visíveis (`user`/`commentary`) nunca chegam aqui, e canais
                alucinados `to=<ferramenta>` emitem `tool_call` para `_calls_without_tools` registrar `disallowed_function`
                (falhando alto em `strict` ou caindo para texto em `compat`/`recover` quando não há bloco ATEM). Com
                `schemas` presente, se `_decodificar_blocos_atem_glimmer15` retornar `None` em `user`/`commentary` (ex.:
                `<atem:function_calls>...` seguido de explicação em prosa ou malformado), preserva o texto em `recover`
                quando há prosa fora do bloco e, em `strict`, sinaliza o defeito a `parse_events` sem descartar prosa
                adjacente em silêncio.
        """
        canal_visivel = dest in ("user", "commentary", "")
        extraido = _decodificar_blocos_atem_glimmer15(corpo_msg, dest, schemas)
        if extraido is not None:
            texto_antes, chamadas, _ = extraido
            if canal_visivel and texto_antes.strip():
                yield from _emitir_delta_seguro("text", texto_antes)
            for nome_fn, args_fn in chamadas:
                yield {"type": "tool_call", "name": nome_fn, "arguments": args_fn}
            return

        corpo_restante = corpo_msg
        if foi_prefixo and prefixo_corpo_injetado and corpo_restante.startswith(prefixo_corpo_injetado):
            corpo_restante = corpo_restante[len(prefixo_corpo_injetado):]

        perfil, _ = perfil_ferramentas()
        validar, falhar = politicas_ferramentas()

        if not tem_ferramentas:
            if validar or falhar:
                if perfil == "strict" or "<atem:" in corpo_msg or not corpo_restante.strip():
                    yield {"type": "tool_call", "name": dest or "", "arguments": {}}
                    return
            if corpo_restante:
                yield from _emitir_delta_seguro("text", corpo_restante)
            return

        if canal_visivel and not foi_prefixo:
            if not (validar or falhar):
                if corpo_restante:
                    yield from _emitir_delta_seguro("text", corpo_restante)
                return
            idx_ini = corpo_restante.find("<atem:function_calls>")
            if idx_ini < 0:
                idx_ini = corpo_restante.find("<atem:")
            antes_atem = corpo_restante[:idx_ini] if idx_ini >= 0 else ""
            fecho_tag = "</atem:function_calls>"
            idx_fecho = corpo_restante.rfind(fecho_tag) if idx_ini >= 0 else -1
            depois_atem = (
                corpo_restante[idx_fecho + len(fecho_tag):]
                if (idx_ini >= 0 and idx_fecho >= idx_ini)
                else ""
            )
            tem_prosa_fora = bool(canal_viu_prosa_atual or antes_atem.strip() or depois_atem.strip())
            eh_estrito_sem_recuperacao = falhar and perfil != "recover"
            if not eh_estrito_sem_recuperacao:
                if tem_prosa_fora:
                    if corpo_restante:
                        yield from _emitir_delta_seguro("text", corpo_restante)
                    return
                if not truncado:
                    yield {"type": "tool_call", "name": "", "arguments": {}}
                return
            if antes_atem:
                yield from _emitir_delta_seguro("text", antes_atem)
            if not truncado:
                yield {"type": "tool_call", "name": "", "arguments": {}}
            if depois_atem:
                yield from _emitir_delta_seguro("text", depois_atem)
            return

        parece_chamada = ("<atem:" in corpo_msg) or foi_prefixo or (dest in schemas) or not canal_visivel
        if parece_chamada and (validar or falhar):
            if not truncado:
                yield {"type": "tool_call", "name": "", "arguments": {}}
            return
        if corpo_restante:
            yield from _emitir_delta_seguro("text", corpo_restante)

    def _maior_sufixo_prefixo(texto: str, marcas: tuple[str, ...]) -> int:
        """Calcula quantos caracteres no sufixo de `texto` formam prefixo parcial de alguma entrada em `marcas`.

        @param texto Buffer atual ainda não emitido.
        @param marcas Tupla de marcadores estruturais que não podem ser partidos no streaming.
        @return int Comprimento do maior sufixo retido (`0` quando nenhum marcador começa no fim de `texto`).
        @llmdoc Garante que marcadores como `<|eom|>`, `<|eot|>`, `<|start|>` e `<atem:function_calls>` sejam detectados
                inteiros mesmo quando chegam fragmentados token a token.
        """
        melhor = 0
        for marca in marcas:
            max_k = min(len(texto), len(marca) - 1)
            for k in range(max_k, melhor, -1):
                if texto.endswith(marca[:k]):
                    melhor = k
                    break
        return melhor

    def _primeira_marca_corpo(texto: str) -> tuple[int, int]:
        """Localiza a primeira marca de fechamento ou transição de mensagem dentro de `texto`.

        @param texto Buffer atual do corpo da mensagem.
        @return tuple[int, int] `(posicao, bytes_consumidos)`, ou `(-1, 0)` se nenhuma marca estiver presente.
        @llmdoc Consome `<|eom|>`, `<|eot|>` e `<|end_of_text|>`, mas preserva `<|start|>` (`consumir=0`) para o próximo
                ciclo de cabeçalho.
        """
        if fronteiras is not None:
            inicio = caracteres_gerados - len(texto)
            while fronteiras and fronteiras[0][0] < inicio:
                fronteiras.popleft()
            if fronteiras:
                pos, consumir = fronteiras[0]
                if pos + (consumir or len(TAG_START)) <= caracteres_gerados:
                    return pos - inicio, consumir
            return -1, 0
        pos_melhor = -1
        consumir = 0
        for m_fim in MARCAS_FIM:
            idx_f = texto.find(m_fim)
            if idx_f >= 0 and (pos_melhor < 0 or idx_f < pos_melhor):
                pos_melhor = idx_f
                consumir = len(m_fim)
        idx_st = texto.find(TAG_START)
        if idx_st >= 0 and (pos_melhor < 0 or idx_st < pos_melhor):
            pos_melhor = idx_st
            consumir = 0
        return pos_melhor, consumir

    try:
        for ev in eventos:
            if ev.get("type") != "text":
                if ev.get("type") == "end":
                    truncado = ev.get("reason") == "max_tokens"
                    # Descarrega qualquer resto pendente antes do evento `end`.
                    if estado == "corpo" and buf:
                        if fronteiras is None:
                            for m_fim in (*MARCAS_FIM, TAG_START):
                                idx_f = buf.find(m_fim)
                                if idx_f >= 0:
                                    buf = buf[:idx_f]
                        eh_msg_tool_fim = (destinatario != "self") and (
                            destinatario not in ("user", "commentary", "")
                            or primeira_msg_com_prefixo
                            or (tem_ferramentas and "<atem:function_calls>" in buf)
                        )
                        if destinatario == "self":
                            if self_viu_conteudo or buf.strip():
                                yield from _emitir_delta_seguro("thinking", buf)
                        elif eh_msg_tool_fim:
                            yield from _fechar_mensagem_ferramenta(
                                buf,
                                destinatario,
                                foi_prefixo=primeira_msg_com_prefixo,
                                truncado=truncado,
                            )
                        else:
                            yield from _emitir_delta_seguro("text", buf)
                        primeira_msg_com_prefixo = False
                        buf = ""
                    elif estado == "cabecalho" and buf:
                        # Caso o modelo tenha respondido texto direto sem envelope `<|message|>`.
                        limpo = buf
                        for m_esp in (*MARCAS_FIM, TAG_BOS, TAG_PAD):
                            limpo = limpo.replace(m_esp, "")
                        if limpo and not _eh_cabecalho_truncado(limpo):
                            limpo = limpo.replace(TAG_START, "")
                            if limpo:
                                yield from _emitir_delta_seguro("text", limpo)
                        buf = ""
                yield ev
                continue

            delta = ev.get('delta', '')
            if fronteiras is not None:
                while fronteiras and fronteiras[0][0] < caracteres_gerados - len(buf):
                    fronteiras.popleft()
            caracteres_gerados += len(delta)
            buf += delta
            progrediu = True
            while progrediu and buf:
                progrediu = False
                if estado == "cabecalho":
                    while buf.startswith((TAG_BOS, TAG_PAD)):
                        buf = buf[len(TAG_BOS):] if buf.startswith(TAG_BOS) else buf[len(TAG_PAD):]
                    if not buf:
                        break
                    idx_msg = buf.find(TAG_MSG)
                    pos_fim_cab = -1
                    tam_fim_cab = 0
                    for m_fim in MARCAS_FIM:
                        idx_f = buf.find(m_fim)
                        if idx_f >= 0 and (pos_fim_cab < 0 or idx_f < pos_fim_cab):
                            pos_fim_cab = idx_f
                            tam_fim_cab = len(m_fim)
                    desloc_ws = len(buf) - len(buf.lstrip())
                    busca_st_de = desloc_ws + len(TAG_START) if buf.startswith(TAG_START, desloc_ws) else max(1, desloc_ws)
                    idx_novo_st = buf.find(TAG_START, busca_st_de)
                    if idx_novo_st >= 0 and (pos_fim_cab < 0 or idx_novo_st < pos_fim_cab):
                        pos_fim_cab = idx_novo_st
                        tam_fim_cab = 0

                    # Fronteira `<|eom|>`/`<|eot|>`/`<|start|>` antes de `<|message|>`: cabeçalho abortado ou texto nu.
                    if pos_fim_cab >= 0 and (idx_msg < 0 or pos_fim_cab < idx_msg):
                        trecho_cab = buf[:pos_fim_cab]
                        buf = buf[pos_fim_cab + tam_fim_cab:]
                        if trecho_cab and not _eh_cabecalho_truncado(trecho_cab):
                            limpo_cab = trecho_cab.replace(TAG_START, "")
                            if limpo_cab:
                                yield from _emitir_delta_seguro("text", limpo_cab)
                                fechou_bloco_canal["text"] = True
                        primeira_msg_com_prefixo = False
                        progrediu = True
                        continue

                    if idx_msg >= 0:
                        destinatario = destinatario_glimmer15(buf[:idx_msg])
                        buf = buf[idx_msg + len(TAG_MSG):]
                        if destinatario == 'self' and validar_abertura_privada is not None:
                            validar_abertura_privada(caracteres_gerados - len(buf))
                        estado = "corpo"
                        self_viu_conteudo = False
                        canal_emitiu_atual = False
                        canal_viu_prosa_atual = False
                        progrediu = True
                        continue

                    # Se já acumulou bastante texto sem cabeçalho parcial nem tags `<|`, trata como resposta direta.
                    if len(buf) > 96 and "<|" not in buf and not _eh_cabecalho_truncado(buf):
                        destinatario = "user"
                        estado = "corpo"
                        self_viu_conteudo = False
                        canal_emitiu_atual = False
                        canal_viu_prosa_atual = False
                        progrediu = True
                        continue
                elif estado == "corpo":
                    pos_fim, tam_fim = _primeira_marca_corpo(buf)
                    eh_msg_tool = (destinatario != "self") and (
                        destinatario not in ("user", "commentary", "")
                        or primeira_msg_com_prefixo
                        or (tem_ferramentas and "<atem:function_calls>" in buf)
                    )
                    if pos_fim >= 0:
                        corpo_fechado = buf[:pos_fim]
                        buf = buf[pos_fim + tam_fim:]
                        if destinatario == "self":
                            if self_viu_conteudo or corpo_fechado.strip():
                                self_viu_conteudo = True
                                yield from _emitir_delta_seguro("thinking", corpo_fechado)
                        elif eh_msg_tool:
                            yield from _fechar_mensagem_ferramenta(
                                corpo_fechado,
                                destinatario,
                                foi_prefixo=primeira_msg_com_prefixo,
                                truncado=False,
                            )
                        else:
                            yield from _emitir_delta_seguro("text", corpo_fechado)
                        if canal_emitiu_atual:
                            fechou_bloco_canal["thinking" if destinatario == "self" else "text"] = True
                        primeira_msg_com_prefixo = False
                        estado = "cabecalho"
                        destinatario = ""
                        progrediu = True
                        continue
                    if not eh_msg_tool:
                        # Faz streaming imediato de `thinking` (`to=self`) ou `text` (`to=user`/`commentary`),
                        # retendo apenas sufixo parcial de marcas de fim, `<|start|>` ou `<atem:function_calls>`.
                        marcas_ret = (
                            (*MARCAS_FIM, TAG_START, "<atem:function_calls>")
                            if (tem_ferramentas and destinatario != "self")
                            else (*MARCAS_FIM, TAG_START)
                        )
                        ret = _maior_sufixo_prefixo(buf, marcas_ret)
                        pronto = buf[:len(buf) - ret] if ret else buf
                        if pronto:
                            if destinatario == "self":
                                if self_viu_conteudo or pronto.strip():
                                    self_viu_conteudo = True
                                    yield from _emitir_delta_seguro("thinking", pronto)
                                    buf = buf[len(pronto):]
                            else:
                                if not tem_ferramentas or canal_viu_prosa_atual or pronto.strip():
                                    yield from _emitir_delta_seguro("text", pronto)
                                    buf = buf[len(pronto):]
    finally:
        close_fn = getattr(eventos, "close", None)
        if callable(close_fn):
            close_fn()
