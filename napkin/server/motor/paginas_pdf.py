"""PDF com páginas escaneadas: cada página vira uma imagem do pedido.

Responsabilidades:
- Validar `Media.options` (`min_pixels`, `max_pixels`) para o formato visual servido, escolher o tamanho de cada página
  pelos tokens de imagem que ainda cabem no pedido dentro desses limites e reservá-los antes de converter.
- Converter as páginas no processo de `conversor_pdf.py` e prepará-las no formato do modelo servido.
- Montar o documento na ordem das páginas: o texto das que têm texto e a imagem das escaneadas.

@package napkin.server.motor
@llmdoc O servidor HTTP só entrega aqui o PDF que tem página escaneada (`llm_http_server.contract.Media`). O mesmo arquivo na mesma
        posição da conversa e com as mesmas `Media.options` recebe sempre os mesmos tamanhos, então o prefixo guardado continua
        valendo entre os turnos.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm_http_server.contract import REFUSAL_MEDIA_EXCEEDED, InvalidRequest, Media, MediaBudget

from .visao import (FATOR_DIMENSAO, PIXTRAL_FATOR, PIXTRAL_MAX_LADO, PIXTRAL_PATCH, RAZAO_MAXIMA, TAMANHO_PATCH, ErroImagem,
                    ImagemPreparada, buscar_dimensoes_grade, buscar_preparado, guardar_preparado,
                    intervalo_tokens_grade, preparar_rgb, preparar_rgb_pixtral, preparar_rgb_vitg14,
                    teto_pixels_do_formato, validar_opcoes_midia)

FORMATOS_VISAO_PDF = ("qwen", "pixtral", "vit_g14")

TOKENS_PAGINA_MAXIMO = 1400
"""Tokens de imagem de uma página quando sobra espaço: uma folha A4 fica com cerca de 1.200 pixels de altura."""
TOKENS_PAGINA_MINIMO = 500
"""Menor tamanho padrão aceito: abaixo disso o texto de uma folha A4 deixa de ser legível (salvo override explícito em `Media.options`)."""
PRAZO_CONVERSOR_S = 60.0
"""Prazo de cada execução do conversor."""
AVISO_PAGINA_NAO_LIDA = "[Note: this page is scanned and was not read: the image limit of the request was reached.]"
"""Texto no lugar da página escaneada que não coube, num PDF que também tem páginas de texto."""
AVISO_PAGINA_COM_ERRO = "[Note: this page is scanned and was not read: it could not be converted to an image.]"
"""Texto no lugar da página escaneada que o PDFium não converteu, num PDF que também tem páginas de texto."""
AVISO_PAGINA_EM_FERRAMENTA = "[Note: this page is scanned and was not read: this model takes images only in user messages.]"
"""Texto no lugar da página escaneada de um PDF devolvido por ferramenta, no modelo que não aceita imagem ali."""


@dataclass(frozen=True)
class DocumentoPreparado:
    """Partes de um PDF na ordem das páginas.

    @llmdoc O `repr` traz os textos e o hash de cada imagem, então serve à chave do prompt preparado (`_chave_pedido`).
    """

    partes: tuple[str | ImagemPreparada, ...]

    @property
    def imagens(self) -> tuple[ImagemPreparada, ...]:
        """Imagens das páginas escaneadas convertidas do documento.

        @return tuple[ImagemPreparada, ...] imagens na ordem das páginas.
        @llmdoc Filtra apenas os itens `ImagemPreparada`, omitindo textos e avisos de páginas não convertidas.
        """
        return tuple(parte for parte in self.partes if isinstance(parte, ImagemPreparada))


def _rodar_conversor(dados: bytes, pedidos: list[str]) -> bytes:
    """Executa `conversor_pdf.py` com o PDF na entrada padrão.

    @param dados bytes do PDF.
    @param pedidos argumentos do conversor.
    @return bytes saída padrão.
    @throws ErroImagem PDF que o PDFium não lê ou conversão acima do prazo.
    @llmdoc Isola o PDFium em processo filho (`-I`) porque a biblioteca nativa não é segura para threads concorrentes.
    """
    comando = [sys.executable, "-I", str(Path(__file__).with_name("conversor_pdf.py")), *pedidos]
    try:
        saida = subprocess.run(comando, input=dados, capture_output=True, timeout=PRAZO_CONVERSOR_S)
    except subprocess.TimeoutExpired:
        raise ErroImagem("converting the PDF pages to images took more than %d seconds" % PRAZO_CONVERSOR_S) from None
    if saida.returncode:
        linhas = saida.stderr.decode("utf-8", "replace").strip().splitlines()
        raise ErroImagem("could not convert the PDF pages to images: %s"
                         % (linhas[-1] if linhas else "the converter ended with code %d" % saida.returncode))
    return saida.stdout


def _validar_formato_pdf(formato: str) -> None:
    """Valida que `formato` pertence aos formatos de visão suportados para renderização de PDF.

    @param formato identificador do formato visual (`"qwen"`, `"pixtral"` ou `"vit_g14"`).
    @return None
    @throws ValueError quando `formato` não está em `FORMATOS_VISAO_PDF`.
    @llmdoc Guarda comum chamada no início de todas as funções públicas e auxiliares de preparo de PDF.
    """
    if formato not in FORMATOS_VISAO_PDF:
        raise ValueError("unsupported vision format for PDF rendering: %r" % (formato,))


def _limites_tokens_pagina(
    formato: str,
    opcoes: Mapping[str, Any] | None = None,
) -> tuple[int, int, int | None, int | None]:
    """Calcula o piso e o teto de tokens por página escaneada conforme `formato` e `Media.options`.

    @param formato `"qwen"`, `"pixtral"` ou `"vit_g14"`.
    @param opcoes mapeamento opcional de `Media.options` (`min_pixels`, `max_pixels`), ou None/vazio.
    @return tuple[int, int, int | None, int | None] `(piso_tokens, teto_tokens, min_pixels, max_pixels)`.
    @throws ErroImagem opções inválidas, opção exclusiva de vídeo, `max_pixels` menor que um bloco da grade ou
            intervalo `[min_pixels, max_pixels]` sem tamanho alinhado à grade `bloco×bloco` nos limites da torre.
    @llmdoc Sem opções ativas, preserva `(TOKENS_PAGINA_MINIMO, TOKENS_PAGINA_MAXIMO, None, None)`. Com `max_pixels`
            abaixo do padrão, reduz o teto (e o piso quando necessário) sem inflar páginas acima de
            `TOKENS_PAGINA_MAXIMO`; com `min_pixels` explícito, garante `piso_tokens` igual ao menor produto válido da
            grade `>= min_pixels` e abre margem de aspecto até `maior_tokens` quando `min_pixels` supera o teto padrão.
    """
    _validar_formato_pdf(formato)
    min_px, max_px = validar_opcoes_midia(opcoes, formato=formato)
    if min_px is None and max_px is None:
        return TOKENS_PAGINA_MINIMO, TOKENS_PAGINA_MAXIMO, None, None
    bloco = PIXTRAL_FATOR if formato in ("pixtral", "vit_g14") else FATOR_DIMENSAO
    teto_lado = PIXTRAL_MAX_LADO if formato in ("pixtral", "vit_g14") else None
    teto_formato = teto_pixels_do_formato(formato)
    efetivo_max = teto_formato if max_px is None else min(max_px, teto_formato)
    piso_busca = (bloco * bloco) if min_px is None else min_px
    menor_tokens, maior_tokens = intervalo_tokens_grade(
        bloco, piso_busca, efetivo_max, teto_lado=teto_lado, min_op=min_px, max_op=max_px
    )
    if min_px is not None:
        piso_pagina = menor_tokens
        margem_aspecto = 2 * math.isqrt(menor_tokens) + 2
        alvo = max(TOKENS_PAGINA_MAXIMO, menor_tokens + margem_aspecto)
        teto_pagina = min(maior_tokens, alvo)
    else:
        piso_pagina = min(TOKENS_PAGINA_MINIMO, maior_tokens)
        teto_pagina = min(TOKENS_PAGINA_MAXIMO, maior_tokens)
    return piso_pagina, teto_pagina, min_px, max_px


def tamanho_da_pagina(
    largura_pt: float,
    altura_pt: float,
    tokens: int,
    formato: str,
    opcoes: Mapping[str, Any] | None = None,
) -> tuple[int, int]:
    """Maior tamanho em pixels de uma página que cabe nos tokens dados e respeita `Media.options`.

    @param largura_pt largura em pontos.
    @param altura_pt altura em pontos.
    @param tokens teto de tokens de imagem desta página.
    @param formato `"qwen"`, `"pixtral"` ou `"vit_g14"`.
    @param opcoes mapeamento opcional de `Media.options` (`min_pixels`, `max_pixels`), ou None/vazio.
    @return tuple[int, int] `(largura, altura)` em pixels, múltiplos do bloco de um token (`32` ou `28` pixels).
    @throws ErroImagem página sem área, razão de aspecto acima de `RAZAO_MAXIMA`, opções inválidas ou orçamento de
            `tokens` insuficiente para `min_pixels`; ValueError formato desconhecido.
    @llmdoc Sem `opcoes`, mantém exatamente a conta padrão. Com `min_pixels` e/ou `max_pixels`, garante que
            `largura * altura` nunca ultrapasse `max_pixels` nem `tokens * bloco²` e nunca fique abaixo de `min_pixels`,
            recorrendo a `buscar_dimensoes_grade` quando o truncamento inteiro cair fora de `[min_pixels, efetivo_max]`.
    """
    _validar_formato_pdf(formato)
    _piso_tok, _teto_tok, min_px, max_px = _limites_tokens_pagina(formato, opcoes)
    if min(largura_pt, altura_pt) <= 0 or max(largura_pt, altura_pt) / min(largura_pt, altura_pt) > RAZAO_MAXIMA:
        raise ErroImagem("PDF page of %gx%g points cannot be converted to an image" % (largura_pt, altura_pt))
    if tokens < 1:
        raise ErroImagem("PDF page requires at least 1 image token, got %d" % (tokens,))
    bloco = PIXTRAL_FATOR if formato in ("pixtral", "vit_g14") else FATOR_DIMENSAO
    pixels_por_token = bloco * bloco
    teto_lado = PIXTRAL_MAX_LADO if formato in ("pixtral", "vit_g14") else None
    teto_formato = teto_pixels_do_formato(formato)
    teto_por_tokens = min(teto_formato, tokens * pixels_por_token)
    efetivo_max = teto_por_tokens if max_px is None else min(max_px, teto_por_tokens)
    if min_px is not None and min_px > efetivo_max:
        raise ErroImagem(
            "`min_pixels` (%d) exceeds the page budget of %d tokens (%d pixels)"
            % (min_px, tokens, teto_por_tokens)
        )
    if min_px is None and max_px is None:
        colunas = math.sqrt(tokens * largura_pt / altura_pt)
        linhas = math.sqrt(tokens * altura_pt / largura_pt)
        if teto_lado is not None:
            reducao = min(1.0, teto_lado / bloco / max(colunas, linhas))
            colunas, linhas = colunas * reducao, linhas * reducao
        return max(1, int(colunas)) * bloco, max(1, int(linhas)) * bloco

    ampliou_acima_padrao = min_px is not None and min_px > TOKENS_PAGINA_MAXIMO * pixels_por_token
    if ampliou_acima_padrao:
        altura_g, largura_g = buscar_dimensoes_grade(
            altura_pt, largura_pt, bloco, min_px, efetivo_max,
            teto_lado=teto_lado, preferir_menor_area=True, min_op=min_px, max_op=max_px,
        )
        return largura_g, altura_g

    tokens_alvo = efetivo_max // pixels_por_token
    colunas = math.sqrt(tokens_alvo * largura_pt / altura_pt)
    linhas = math.sqrt(tokens_alvo * altura_pt / largura_pt)
    if teto_lado is not None:
        reducao = min(1.0, teto_lado / bloco / max(colunas, linhas))
        colunas, linhas = colunas * reducao, linhas * reducao
    largura = max(1, int(colunas)) * bloco
    altura = max(1, int(linhas)) * bloco
    area = largura * altura
    if area > efetivo_max or (min_px is not None and area < min_px):
        piso = pixels_por_token if min_px is None else min_px
        altura_g, largura_g = buscar_dimensoes_grade(
            altura_pt, largura_pt, bloco, piso, efetivo_max,
            teto_lado=teto_lado, preferir_menor_area=False, min_op=min_px, max_op=max_px,
        )
        return largura_g, altura_g
    return largura, altura


def _imagem_da_pagina(
    rgb: bytes | None,
    largura: int,
    altura: int,
    formato: str,
    *,
    opcoes_pixels: tuple[int | None, int | None] | None = None,
) -> ImagemPreparada:
    """Imagem de uma página já no tamanho final.

    @param rgb pixels RGB de 8 bits, ou None na contagem de tokens.
    @param largura largura em pixels.
    @param altura altura em pixels.
    @param formato `"qwen"`, `"pixtral"` ou `"vit_g14"`.
    @param opcoes_pixels par opcional `(min_pixels, max_pixels)` aplicado ao tamanho da página.
    @return ImagemPreparada completa, ou só de cabeçalho sem os pixels.
    @throws ValueError formato desconhecido; ErroImagem dimensões fora do múltiplo exigido pelo formato.
    @llmdoc Na contagem (`rgb is None`) devolve apenas a grade sem alocar arrays nem calcular hash; na geração delega ao
            preparador RGB do formato correspondente.
    """
    _validar_formato_pdf(formato)
    if rgb is None:
        patch = PIXTRAL_PATCH if formato in ("pixtral", "vit_g14") else TAMANHO_PATCH
        return ImagemPreparada(
            None, (1, altura // patch, largura // patch), b"", altura, largura,
            formato=formato, opcoes_pixels=opcoes_pixels,
        )
    import numpy as np

    preparar = (
        preparar_rgb_pixtral if formato == "pixtral"
        else (preparar_rgb_vitg14 if formato == "vit_g14" else preparar_rgb)
    )
    return preparar(
        np.frombuffer(rgb, dtype=np.uint8).reshape(altura, largura, 3),
        altura, largura, opcoes_pixels=opcoes_pixels,
    )


def _medir_paginas(dados: bytes) -> list[list[float]]:
    """Tamanho de cada página, pela contagem do PDFium.

    @param dados bytes do PDF.
    @return list[list[float]] `[largura, altura]` em pontos, na ordem das páginas.
    @throws ErroImagem PDF que o PDFium não lê.
    @llmdoc Chama `conversor_pdf.py` sem argumentos de página para extrair apenas as dimensões em pontos.
    """
    return json.loads(_rodar_conversor(dados, []))


def _paginas_que_cabem(
    orcamento: MediaBudget,
    formato: str = "qwen",
    opcoes: Mapping[str, Any] | None = None,
) -> int:
    """Quantas páginas escaneadas cabem nos tokens de imagem ainda livres no pedido respeitando `Media.options`.

    @param orcamento orçamento de mídia do pedido.
    @param formato `"qwen"`, `"pixtral"` ou `"vit_g14"`.
    @param opcoes mapeamento opcional de `Media.options` (`min_pixels`, `max_pixels`), ou None/vazio.
    @return int número máximo de páginas que cabem com pelo menos o piso de tokens por página.
    @throws ErroImagem opções inválidas; ValueError formato desconhecido.
    @llmdoc Usa `TOKENS_PAGINA_MINIMO` sem opções, um piso menor quando `max_pixels` reduz o teto abaixo de 500 tokens
            ou o menor produto válido da grade `>= min_pixels` quando `min_pixels` é informado.
    """
    piso_pagina, _teto_pagina, _min_px, _max_px = _limites_tokens_pagina(formato, opcoes)
    return max(0, orcamento.capabilities.max_media_tokens - orcamento.tokens) // piso_pagina


def _converter_paginas(
    dados: bytes,
    tamanhos: list[list[float]],
    numeros: tuple[int, ...],
    orcamento: MediaBudget,
    formato: str,
    opcoes: Mapping[str, Any] | None = None,
) -> dict[int, ImagemPreparada]:
    """Converte páginas em imagens e reserva os tokens delas.

    @param dados bytes do PDF.
    @param tamanhos tamanhos de `_medir_paginas`.
    @param numeros páginas a converter, a partir de 1; não pode haver mais do que `_paginas_que_cabem`.
    @param orcamento orçamento de mídia do pedido.
    @param formato `"qwen"`, `"pixtral"` ou `"vit_g14"`.
    @param opcoes mapeamento opcional de `Media.options` (`min_pixels`, `max_pixels`), ou None/vazio.
    @return dict[int, ImagemPreparada] imagem de cada página, só de cabeçalho quando o pedido é uma contagem.
    @throws ErroImagem página que não pode ser convertida ou opções inválidas; nesse caso nada foi reservado.
    @llmdoc As páginas dividem por igual os tokens livres, até o teto por página dado por `_limites_tokens_pagina`,
            garantindo `min_pixels <= largura * altura <= max_pixels` em cada página convertida.
    """
    _validar_formato_pdf(formato)
    _piso_pagina, teto_pagina, min_px, max_px = _limites_tokens_pagina(formato, opcoes)
    livres = orcamento.capabilities.max_media_tokens - orcamento.tokens
    teto = min(teto_pagina, livres // len(numeros))
    medidas = {numero: tamanho_da_pagina(*tamanhos[numero - 1], teto, formato, opcoes=opcoes) for numero in numeros}
    pixels = None if orcamento.count_only else _rodar_conversor(
        dados, ["%d:%d:%d" % (numero, *medida) for numero, medida in medidas.items()])
    bloco = PIXTRAL_FATOR if formato in ("pixtral", "vit_g14") else FATOR_DIMENSAO
    limites_guardados = (min_px, max_px) if (min_px is not None or max_px is not None) else None
    paginas, inicio = {}, 0
    for numero, (largura, altura) in medidas.items():
        orcamento.reserve((largura // bloco) * (altura // bloco))
        fim = inicio + largura * altura * 3
        paginas[numero] = _imagem_da_pagina(
            None if pixels is None else pixels[inicio:fim],
            largura,
            altura,
            formato,
            opcoes_pixels=limites_guardados,
        )
        inicio = fim
    return paginas


def preparar_pdf(
    midia: Media,
    orcamento: MediaBudget,
    formato: str,
    opcoes: Mapping[str, Any] | None = None,
) -> DocumentoPreparado:
    """Converte as páginas escaneadas de um PDF respeitando `Media.options` e monta o documento.

    @param midia PDF entregue pelo servidor, com `page_texts` e `scanned_pages` quando também tem páginas de texto.
    @param orcamento orçamento de mídia do pedido, com `max_media_tokens` definido.
    @param formato `"qwen"`, `"pixtral"` ou `"vit_g14"`.
    @param opcoes mapeamento opcional de `Media.options` (`min_pixels`, `max_pixels`); quando None, lê `midia.options`.
    @return DocumentoPreparado com as imagens só de cabeçalho quando o pedido é uma contagem.
    @throws InvalidRequest `media_exceeded` com mais páginas (ou `min_pixels` maior) do que cabe num PDF só de páginas
            escaneadas; ErroImagem opções inválidas, intervalo `[min_pixels, max_pixels]` sem múltiplo da grade ou PDF
            só de páginas escaneadas que não pode ser convertido; ValueError formato desconhecido.
    @llmdoc Valida `opcoes` logo na entrada (antes do cache e fora do fallback de PDF misto, para nunca mascarar opções
            inválidas como erro de PDFium). Num PDF que também tem texto, a página escaneada que não cabe vira
            `AVISO_PAGINA_NAO_LIDA`, e a que o PDFium não converte vira `AVISO_PAGINA_COM_ERRO`: recusar o arquivo
            perderia o texto dele.

            O documento convertido fica no cache de imagens (`visao.guardar_preparado`), porque o cliente reenvia o
            arquivo a cada turno. `(min_px, max_px)` e os tokens livres entram na chave: o tamanho das páginas depende
            deles. Contagem e falha de conversão não são guardadas.
    """
    _validar_formato_pdf(formato)
    opcoes_efetivas = getattr(midia, "options", None) if opcoes is None else opcoes
    _piso_pagina, _teto_pagina, min_px, max_px = _limites_tokens_pagina(formato, opcoes_efetivas)
    chave = (
        "pdf",
        formato,
        (min_px, max_px),
        orcamento.capabilities.max_media_tokens - orcamento.tokens,
        midia.page_texts,
        midia.scanned_pages,
        len(midia.data),
        hashlib.blake2b(midia.data, digest_size=16).digest(),
    )
    if not orcamento.count_only and (pronto := buscar_preparado(chave)) is not None:
        for imagem in pronto.imagens:
            orcamento.reserve(imagem.tokens)
        return pronto
    documento, completo = _montar_documento(midia, orcamento, formato, opcoes=opcoes_efetivas)
    if completo and documento.imagens and not orcamento.count_only:
        guardar_preparado(chave, documento, documento.imagens)
    return documento


def _montar_documento(
    midia: Media,
    orcamento: MediaBudget,
    formato: str,
    opcoes: Mapping[str, Any] | None = None,
) -> tuple[DocumentoPreparado, bool]:
    """Mede e converte as páginas escaneadas e monta o documento na ordem das páginas.

    @param midia PDF entregue pelo servidor.
    @param orcamento orçamento de mídia do pedido, em que os tokens das páginas são reservados.
    @param formato `"qwen"`, `"pixtral"` ou `"vit_g14"`.
    @param opcoes mapeamento opcional de `Media.options` (`min_pixels`, `max_pixels`), já validado em `preparar_pdf`.
    @return tuple[DocumentoPreparado, bool] o documento e se nenhuma conversão falhou.
    @throws InvalidRequest `media_exceeded` quando um PDF puramente escaneado excede o orçamento; ErroImagem falha de
            conversão em PDF puramente escaneado ou opções inválidas.
    @llmdoc Em PDFs mistos (com `page_texts`), páginas escaneadas além de `_paginas_que_cabem` viram
            `AVISO_PAGINA_NAO_LIDA` e falhas do PDFium viram `AVISO_PAGINA_COM_ERRO`, preservando o texto extraído.
    """
    piso_pagina, _teto_pagina, _min_px, _max_px = _limites_tokens_pagina(formato, opcoes)
    cabem = _paginas_que_cabem(orcamento, formato, opcoes)
    if not midia.page_texts:
        tamanhos = _medir_paginas(midia.data)
        numeros = tuple(range(1, len(tamanhos) + 1))
        limite = orcamento.capabilities.max_media_tokens
        if len(numeros) > cabem:
            raise InvalidRequest(REFUSAL_MEDIA_EXCEEDED,
                                 "this PDF has %d scanned pages, and only %d fit in this request: a page takes at least %d image "
                                 "tokens, and %d of the %d of a request are free; send fewer pages"
                                 % (len(numeros), cabem, piso_pagina, limite - orcamento.tokens, limite))
        paginas = _converter_paginas(midia.data, tamanhos, numeros, orcamento, formato, opcoes=opcoes)
        return DocumentoPreparado(tuple(paginas[numero] for numero in numeros)), True
    lidas, aviso = midia.scanned_pages[:cabem], AVISO_PAGINA_NAO_LIDA
    paginas = {}
    if lidas:
        try:
            tamanhos = _medir_paginas(midia.data)
            if len(tamanhos) != len(midia.page_texts):
                raise ErroImagem("the PDF has %d or %d pages" % (len(midia.page_texts), len(tamanhos)))
            paginas = _converter_paginas(midia.data, tamanhos, lidas, orcamento, formato, opcoes=opcoes)
        except ErroImagem as erro:
            print("[NAPKIN] PDF read without its scanned pages: %s" % erro, file=sys.stderr, flush=True)
            aviso = AVISO_PAGINA_COM_ERRO
    partes: list[str | ImagemPreparada] = []
    for numero, texto in enumerate(midia.page_texts, start=1):
        if texto:
            partes.append(texto)
        if numero in midia.scanned_pages:
            partes.append(paginas.get(numero, aviso))
    return DocumentoPreparado(tuple(partes)), aviso != AVISO_PAGINA_COM_ERRO
