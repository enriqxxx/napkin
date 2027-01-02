"""Gera os gráficos e as tabelas oficiais de 93 W a partir dos JSONs de referência.

O gráfico de desempenho padrão é o de Linux. A geração de desempenho Windows
exige um destino próprio; `--memoria-windows` compara o residente em Fast e Normal.
`--tabelas` atualiza apenas as marcas Markdown da plataforma identificada.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
import statistics
from pathlib import Path

PASTA_BENCHMARKS = Path(__file__).resolve().parent
RAIZ_REPO = PASTA_BENCHMARKS.parent
CAMINHO_MEDICOES = PASTA_BENCHMARKS / "results" / "linux" / "results_v3.0.0_linux_93w.json"
REFERENCIA_WINDOWS = PASTA_BENCHMARKS / "results" / "windows" / "results_v3.0.0_win_93w.json"
GRAFICO_LINUX = RAIZ_REPO / "assets" / "charts" / "performance" / "00_tok_s.png"
GRAFICO_MEMORIA_WINDOWS = RAIZ_REPO / "assets" / "charts" / "memory" / "windows_resident.png"
GRAFICO_WINDOWS = GRAFICO_LINUX.with_name("00_tok_s_win.png")
# Os textos e as legendas da release só valem para estas duas medições (UTF-8 com LF).
SHA256_REFERENCIAS = {
    "speed": "fc5f54133a5ff601a27a71ead9d9be66046eab151d1062827cd98e69c41bda5e",
    "speed_win": "a536b2333ae8d6cc2338c2360d40fadfef9b38a617809e51302092b09a6212b9",
}
CORES = {
    "Qwen3.8-Flash-Next": "#338ced",
    "Qwen4-35B-A3B": "#e76624",
    "Mistral 5 Nano": "#9887ef",
    "Muse Glimmer 1.5": "#00a888",
}
"""Modelos na ordem do README e a cor de cada um."""
TEXTOS = (("json", "JSON"), ("code", "Code"), ("math", "Math"), ("prose", "Prose"))
"""Chave e rótulo de cada tipo de texto."""


def resumir(modelo: dict) -> dict:
    """Mediana de cada métrica de um modelo no schema Linux (`models`).

    @param modelo Item de `models` do JSON.
    @return dict Prefill e decode por contexto, decode por tipo de texto e total dos quatro pedidos simultâneos, em tok/s.
    @throws KeyError Se faltar uma medição obrigatória.
    @llmdoc Agrega múltiplas rodadas por ponto usando a mediana (`statistics.median`).
    """
    contextos = sorted({m["context"] for m in modelo["contexts"]})
    por_contexto = {campo: {c: statistics.median(m[campo] for m in modelo["contexts"] if m["context"] == c) for c in contextos}
                    for campo in ("prefill_tok_s", "decode_tok_s")}
    quatro_por_texto = {}
    if "four_requests_by_text" in modelo:
        quatro_por_texto = {t: statistics.median(g["total_tok_s"] for g in modelo["four_requests_by_text"][t]) for t, _ in TEXTOS}
    return {
        "prefill": por_contexto["prefill_tok_s"],
        "decode_contexto": por_contexto["decode_tok_s"],
        "decode": {t: statistics.median(m["decode_tok_s"] for m in modelo["short_prompts"][t]) for t, _ in TEXTOS},
        "quatro": quatro_por_texto,
        "quatro_misto": statistics.median(g["total_tok_s"] for g in modelo["four_requests"]),
    }


def resumir_execucao_windows(execucao: dict) -> dict:
    """Extrai o resumo de um item `modo == 'fast'` do schema `execucoes` de `results_v3.0.0_win_93w.json`.

    @param execucao Item da lista `execucoes` do JSON Windows.
    @return dict Estrutura compatível com `montar_tabelas`, marcando `None` em continuações de 32 tokens sem prosa capturada.
    @throws KeyError Se faltar `prefill_hot`, `short_decode_b1` ou `b4_concorrente`.
    @llmdoc Marca `decode_contexto[c] = None` quando a janela curta (`<= 32` tokens) não chegou a emitir prosa após o raciocínio.
    """
    prefill: dict[int, float] = {}
    decode_ctx: dict[int, float | None] = {}
    amostras_ctx: dict[int, int] = {}
    for chave_c, item_c in sorted(((int(k), v) for k, v in execucao["prefill_hot"].items()), key=lambda par: par[0]):
        prefill[chave_c] = float(item_c["prefill_tok_s"])
        n_out = int(item_c.get("output_tokens") or 0)
        amostras_ctx[chave_c] = n_out
        prev = str(item_c.get("preview") or "").strip()
        decode_ctx[chave_c] = None if (n_out <= 32 and not prev) else float(item_c["decode_tok_s"])
    b4 = execucao["b4_concorrente"]
    por_dom = b4.get("by_domain") or {}
    return {
        "prefill": prefill,
        "decode_contexto": decode_ctx,
        "amostras_contexto": amostras_ctx,
        "decode": {t: float(execucao["short_decode_b1"][t]["decode_tok_s"]) for t, _ in TEXTOS},
        "quatro": {t: float(por_dom[t]["total_tok_s"]) for t, _ in TEXTOS} if por_dom else {},
        "quatro_misto": float(b4["mixed"]["total_tok_s"]),
    }


def classificar_plataforma_json(dados: dict, caminho_json: Path) -> str:
    """Identifica a família de marcas Markdown (`speed` para Linux, `speed_win` para Windows) a partir do campo `os`.

    @param dados Conteúdo desserializado do JSON de benchmark.
    @param caminho_json Caminho do arquivo para mensagens de erro.
    @return str `'speed'` (Linux nativo) ou `'speed_win'` (Windows 11).
    @throws SystemExit Se `os` estiver ausente ou não corresponder claramente a Linux nem a Windows.
    @llmdoc Aceita nomes de distribuições Linux (`ubuntu`, `debian`, `fedora`, `arch`, `rhel`, `suse`) além da palavra `linux`.
    """
    so_bruto = str(dados.get("os") or "").strip()
    so_low = so_bruto.lower()
    eh_win = "windows" in so_low
    eh_lnx = any(tok in so_low for tok in ("linux", "ubuntu", "debian", "fedora", "arch", "rhel", "suse"))
    if eh_win and not eh_lnx:
        return "speed_win"
    if eh_lnx and not eh_win:
        return "speed"
    raise SystemExit(
        f"{caminho_json}: unrecognized or ambiguous 'os' field {so_bruto!r} (expected Windows or Linux)"
    )


def validar_medicoes_fast_93w(dados: dict, caminho_json: Path) -> None:
    """Garante que o JSON corresponde a uma medição `--fast` a `93 W` antes de gerar gráfico ou regravar marcas.

    @param dados Conteúdo desserializado do JSON de benchmark.
    @param caminho_json Caminho do arquivo para diagnóstico em inglês.
    @return None
    @throws SystemExit Se `version` não for `v3.x`/`3.x`, se `eco_mode` for verdadeiro, se `mode` no schema Linux não for `--fast`/`fast`, ou se a potência não for `93 W`.
    @llmdoc Impede que JSONs de versões anteriores (`v2.x`), `Normal` (`results_*_normal_93w.json`) ou `--eco-mode` (`results_*_eco36w.json`) sobrescrevam tabelas `93 W --fast`.
    """
    if bool(dados.get("eco_mode")):
        raise SystemExit(
            f"{caminho_json}: eco_mode benchmark JSON cannot be used for 93 W --fast chart or tables"
        )
    versao_bruta = dados.get("version")
    if versao_bruta is None or not str(versao_bruta).strip():
        raise SystemExit(
            f"{caminho_json}: missing required 'version' field (expected 'v3.x')"
        )
    versao_norm = str(versao_bruta).strip().lower()
    if not (versao_norm.startswith("v3.") or versao_norm.startswith("3.")):
        raise SystemExit(
            f"{caminho_json}: expected v3.x benchmark JSON, got version={versao_bruta!r}"
        )
    if "models" in dados:
        if "mode" not in dados or dados["mode"] is None:
            raise SystemExit(
                f"{caminho_json}: missing required 'mode' field in Linux benchmark JSON (expected '--fast')"
            )
        modo_norm = str(dados["mode"]).strip().lower()
        if modo_norm not in {"--fast", "fast"}:
            raise SystemExit(
                f"{caminho_json}: expected '--fast' mode for 93 W chart or tables, got mode={dados['mode']!r}"
            )
    viu_potencia = False
    for chave_potencia in ("target_watts", "potencia_w", "watts"):
        if chave_potencia in dados and dados[chave_potencia] is not None:
            viu_potencia = True
            valor_potencia = dados[chave_potencia]
            try:
                if isinstance(valor_potencia, bool):
                    raise ValueError("boolean watts")
                potencia_num = float(valor_potencia)
            except (TypeError, ValueError):
                raise SystemExit(
                    f"{caminho_json}: invalid {chave_potencia}={valor_potencia!r} (expected 93 W)"
                ) from None
            if potencia_num != 93.0:
                raise SystemExit(
                    f"{caminho_json}: expected 93 W benchmark results, got {chave_potencia}={valor_potencia!r}"
                )
    if not viu_potencia:
        raise SystemExit(
            f"{caminho_json}: missing required power field ('watts', 'potencia_w', or 'target_watts' == 93)"
        )


def extrair_resumos_medicoes(dados: dict, caminho_json: Path) -> dict[str, dict]:
    """Extrai os resumos na ordem `CORES` tanto do formato Linux (`models`) quanto do formato Windows (`execucoes`).

    @param dados JSON de benchmark carregado.
    @param caminho_json Caminho do JSON para diagnóstico.
    @return dict[str, dict] Mapa `nome_modelo -> resumo`.
    @throws SystemExit Se o JSON violar o contrato `--fast` `93 W` ou se nenhum modelo conhecido for encontrado.
    @llmdoc Valida modo e potência via `validar_medicoes_fast_93w` antes de resumir `models` ou `execucoes`.
    """
    validar_medicoes_fast_93w(dados, caminho_json)
    if "models" in dados and isinstance(dados["models"], dict):
        modelos_presentes = [nome for nome in CORES if nome in dados["models"]]
        if not modelos_presentes:
            raise SystemExit(f"{caminho_json}: none of {list(CORES)} found in models")
        return {nome: resumir(dados["models"][nome]) for nome in modelos_presentes}
    if "execucoes" in dados and isinstance(dados["execucoes"], list):
        por_nome: dict[str, dict] = {}
        for item in dados["execucoes"]:
            if not isinstance(item, dict):
                continue
            if item.get("modo") == "fast" or item.get("fast") is True:
                nome = str(item.get("nome_publico") or "")
                if nome in CORES:
                    por_nome[nome] = resumir_execucao_windows(item)
        modelos_presentes = [nome for nome in CORES if nome in por_nome]
        if not modelos_presentes:
            raise SystemExit(f"{caminho_json}: none of {list(CORES)} (fast mode) found in execucoes")
        return {nome: por_nome[nome] for nome in modelos_presentes}
    raise SystemExit(f"{caminho_json}: expected 'models' or 'execucoes' top-level key")


def validar_campanha(dados: dict) -> bool:
    """Distingue a referência v3.0.0 do coletor atual, que registra a restauração."""
    if "run_complete" not in dados and "power_control" not in dados:
        if str(dados.get("version")).lower() in {"v3.0.0", "3.0.0"}:
            return False
        raise ValueError("missing campaign completion and power restoration records")
    energia = dados.get("power_control")
    if not isinstance(energia, dict):
        energia = {}
    estado = energia.get("estado")
    falhas = []
    if dados.get("run_complete") is not True:
        falhas.append("campaign is incomplete (expected run_complete=true)")
    if (estado != "restored" or any(chave in energia for chave in
                                    ("erro", "erro_confirmacao_final", "erro_registro"))
            or ("limites_finais" in energia and energia["limites_finais"] != energia.get("limites_anteriores"))):
        falhas.append(f"power restoration is not confirmed (state={estado!r})")
    tentados = energia.get('escritas_tentadas')
    anteriores = energia.get('limites_anteriores')
    finais = energia.get('limites_finais')
    detalhes = energia.get('restauracao')
    restaurados = energia.get('limites_restaurados')
    limites = {'stapm', 'fast_ppt', 'slow_ppt'}
    if not isinstance(tentados, list) or not all(isinstance(k, str) and k in limites for k in tentados):
        falhas.append('missing or invalid power write history')
    elif tentados:
        if (not isinstance(anteriores, dict) or set(anteriores) != limites or finais != anteriores
                or not isinstance(detalhes, dict) or not isinstance(restaurados, dict)
                or set(detalhes) != set(tentados) or set(restaurados) != set(tentados)):
            falhas.append('missing or inconsistent final power readback')
        else:
            for chave in limites:
                for leitura in (anteriores, finais):
                    validar_metrica(leitura[chave], chave)
            for chave in tentados:
                if (detalhes[chave] not in ('restored', 'already_original', 'original_on_final_read')
                        or restaurados[chave] != anteriores[chave]):
                    falhas.append(f'unconfirmed restoration of {chave}')
    elif detalhes or restaurados:
        falhas.append('restoration records without attempted writes')
    if falhas:
        raise ValueError("; ".join(falhas))
    return True


def validar_metrica(valor, local: str) -> None:
    """Recusa medidas ausentes, não positivas ou não finitas antes de agregar."""
    if type(valor) not in (int, float) or not math.isfinite(valor) or valor <= 0:
        raise ValueError(f"{local}: expected a finite positive measurement, got {valor!r}")


def validar_amostras(amostras, minimo: int, campos: tuple[str, ...], local: str) -> None:
    if not isinstance(amostras, list) or len(amostras) < minimo:
        raise ValueError(f"{local}: expected at least {minimo} samples")
    for indice, amostra in enumerate(amostras, 1):
        for campo in campos:
            validar_metrica(amostra[campo], f"{local} sample {indice} {campo}")


def validar_modelo_agregado(modelo: dict, nome: str, campanha_atual: bool) -> None:
    if campanha_atual:
        esperados = {4096, 8192} if nome == "Muse Glimmer 1.5" else {4096, 8192, 16384, 32768}
        rodadas = 1
    else:
        esperados = {4096, 8192, 32768}
        rodadas = 3
    contextos: dict[int, list[dict]] = {}
    for amostra in modelo["contexts"]:
        contexto = amostra["context"]
        if type(contexto) is not int:
            raise ValueError(f"invalid context size: {contexto!r}")
        contextos.setdefault(contexto, []).append(amostra)
    if set(contextos) != esperados:
        raise ValueError(f"expected context sizes {sorted(esperados)}, got {sorted(contextos)}")
    for contexto, amostras in contextos.items():
        validar_amostras(amostras, rodadas, ("prefill_tok_s", "decode_tok_s"), f"context {contexto}")
    for texto, _ in TEXTOS:
        validar_amostras(modelo["short_prompts"][texto], rodadas, ("decode_tok_s",), f"B=1 {texto}")
        validar_amostras(modelo["four_requests_by_text"][texto], rodadas, ("total_tok_s",), f"B=4 {texto}")
    validar_amostras(modelo["four_requests"], rodadas, ("total_tok_s",), "B=4 mixed")


def validar_referencia_windows(execucoes: list) -> dict[str, dict[str, dict]]:
    por_modo: dict[str, dict[str, dict]] = {"fast": {}, "normal": {}}
    for item in execucoes:
        nome, modo = item["nome_publico"], item["modo"]
        if nome not in CORES or modo not in por_modo or item["fast"] is not (modo == "fast"):
            raise ValueError(f"unexpected Windows model or mode: {nome!r} ({modo!r})")
        if nome in por_modo[modo]:
            raise ValueError(f"duplicate Windows run: {nome} ({modo})")
        por_modo[modo][nome] = item
    for modo, modelos in por_modo.items():
        faltantes = CORES.keys() - modelos.keys()
        if faltantes:
            raise ValueError(f"missing Windows {modo} models: {', '.join(sorted(faltantes))}")
        for nome, item in modelos.items():
            try:
                prefill = item["prefill_hot"]
                if set(prefill) != {"4096", "8192", "16384", "32768"}:
                    raise ValueError("expected prefill contexts 4096, 8192, 16384 and 32768")
                for contexto, ponto in prefill.items():
                    for campo in ("prefill_tok_s", "decode_tok_s"):
                        validar_metrica(ponto[campo], f"context {contexto} {campo}")
                    if (type(ponto["output_tokens"]) is not int or ponto["output_tokens"] <= 0
                            or not isinstance(ponto["preview"], str)):
                        raise ValueError(f"context {contexto}: invalid output token count or preview")
                for texto, _ in TEXTOS:
                    validar_metrica(item["short_decode_b1"][texto]["decode_tok_s"], f"B=1 {texto}")
                    validar_metrica(item["b4_concorrente"]["by_domain"][texto]["total_tok_s"], f"B=4 {texto}")
                validar_metrica(item["b4_concorrente"]["mixed"]["total_tok_s"], "B=4 mixed")
            except (KeyError, TypeError, ValueError, OverflowError) as erro:
                raise ValueError(f"{nome} ({modo}): missing or invalid measurement: {erro}") from None
    return por_modo


def validar_publicacao(dados: dict, plataforma: str) -> dict[str, dict[str, dict]] | None:
    """Valida a matriz inteira antes que a CLI grave tabelas ou gráficos."""
    campanha_atual = validar_campanha(dados)
    if plataforma == "speed_win" and not campanha_atual:
        if "models" in dados or not isinstance(dados.get("execucoes"), list):
            raise ValueError("expected Windows release runs in 'execucoes'")
        return validar_referencia_windows(dados["execucoes"])
    modelos = dados.get("models")
    if "execucoes" in dados or not isinstance(modelos, dict):
        raise ValueError("expected benchmark results in 'models'")
    faltantes = CORES.keys() - modelos.keys()
    if faltantes:
        raise ValueError(f"missing Fast models: {', '.join(sorted(faltantes))}")
    for nome in CORES:
        try:
            validar_modelo_agregado(modelos[nome], nome, campanha_atual)
        except (KeyError, TypeError, ValueError, OverflowError) as erro:
            raise ValueError(f"{nome}: missing or invalid measurement: {erro}") from None
    return None


def rotulo_contexto(tokens: int) -> str:
    """Tamanho do prompt em milhares.

    @param tokens Tamanho nominal do prompt.
    @return str Por exemplo, `4k`; o maior ponto, 261.600, sai como `256k`.
    @llmdoc Converte contagens nominais de tokens em rótulos compactos de eixo/tabela (`4k`, `8k`, `16k`, `32k`, `256k`).
    """
    return f"{round(tokens / 1024)}k" if tokens < 200000 else "256k"


def rotulos_textos(dados: dict | None = None) -> tuple[tuple[str, str], ...]:
    """Devolve os pares `(chave, rotulo)` dos quatro domínios de escrita, usando `'Pure code'` quando `code_workload == 'pure_code'`.

    @param dados Dicionário do JSON de benchmark carregado (opcional).
    @return tuple[tuple[str, str], ...] Quatro pares `(chave_json, rotulo_exibicao)`.
    @llmdoc Distingue o prompt natural `Pure code` das medições anteriores rotuladas apenas como `Code`.
    """
    eh_pure = isinstance(dados, dict) and str(dados.get("code_workload") or "").strip().lower() == "pure_code"
    return (("json", "JSON"), ("code", "Pure code" if eh_pure else "Code"), ("math", "Math"), ("prose", "Prose"))


def montar_tabelas(resumos: dict[str, dict], *, textos: tuple[tuple[str, str], ...] = TEXTOS) -> dict[str, str]:
    """Monta as tabelas em Markdown, uma coluna por modelo.

    @param resumos Resultado de `resumir` por modelo.
    @param textos Pares `(chave, rotulo)` dos quatro domínios de escrita.
    @return dict Nome da marca e a tabela: `readme`, a resumida, e `reading`, `writing`, `long` e `four`, as completas.
    @llmdoc Omite ou preenche com `—` o ponto de `32k` quando `32768` não estiver presente em `decode_contexto`.
    """
    cabecalho = "| {} | " + " | ".join(resumos) + " |\n| :--- |" + " ---: |" * len(resumos) + "\n"

    def linha(rotulo: str, valor, formato: str = "{:.0f}") -> str:
        """Formata uma linha numérica com o valor de cada modelo.

        @param rotulo Texto da primeira coluna.
        @param valor Função extratora `resumo -> float`.
        @param formato Máscara `str.format` da célula.
        @return str Linha Markdown terminada em `\\n`.
        @llmdoc Auxiliar interno de `montar_tabelas` para métricas presentes em todos os modelos.
        """
        return f"| {rotulo} | " + " | ".join(formato.format(valor(r)) for r in resumos.values()) + " |\n"

    def linha_opcional(rotulo: str, valor, formato: str = "{:.0f}") -> str:
        """Formata uma linha substituindo `None` por `—`.

        @param rotulo Texto da primeira coluna.
        @param valor Função extratora `resumo -> float | None`.
        @param formato Máscara `str.format` quando há valor numérico.
        @return str Linha Markdown terminada em `\\n`.
        @llmdoc Usado em continuações pós-prefill onde um modelo ou contexto pode não ter amostra de prosa (`None`).
        """
        celulas = []
        for r in resumos.values():
            v = valor(r)
            celulas.append("—" if v is None else formato.format(v))
        return f"| {rotulo} | " + " | ".join(celulas) + " |\n"

    def grupo(rotulo: str) -> str:
        """Formata uma linha de subtítulo de seção dentro da tabela.

        @param rotulo Título do agrupamento em negrito.
        @return str Linha Markdown com células vazias para os modelos.
        @llmdoc Auxiliar interno da tabela resumida `readme`.
        """
        return f"| **{rotulo}** |" + " |" * len(resumos) + "\n"

    def leitura(tamanhos) -> str:
        """Gera as linhas de velocidade de prefill para `tamanhos`.

        @param tamanhos Sequência de comprimentos de contexto em tokens.
        @return str Bloco de linhas Markdown de leitura.
        @llmdoc Usa `.get(c)` com `linha_opcional` caso algum modelo não contenha um comprimento específico.
        """
        return "".join(
            linha_opcional(f"{rotulo_contexto(c)}-token prompt", lambda r, c=c: r["prefill"].get(c), "{:,.0f}")
            for c in tamanhos
        )

    primeiro = next(iter(resumos.values()))
    contextos = sorted({c for r in resumos.values() for c in r["prefill"]})
    tem_quatro_por_texto = bool(primeiro["quatro"])
    resumidos = [(t, n) for t, n in textos if t != "math"]
    rotulo_code_curto = dict(textos).get("code", "Code").lower()

    if tem_quatro_por_texto:
        linhas_quatro_readme = "".join(linha(f"Four {n if n == 'JSON' else n.lower()} answers", lambda r, t=t: r["quatro"][t]) for t, n in resumidos)
        linhas_quatro_bench = (
            "".join(linha(f"Four {n if n == 'JSON' else n.lower()} answers", lambda r, t=t: r["quatro"][t], "{:.1f}") for t, n in textos)
            + linha(f"One of each: JSON, {rotulo_code_curto}, math and prose", lambda r: r["quatro_misto"], "{:.1f}")
        )
    else:
        linhas_quatro_readme = linha(f"Four requests (JSON, {rotulo_code_curto}, math, prose)", lambda r: r["quatro_misto"])
        linhas_quatro_bench = (
            linha(f"One of each: JSON, {rotulo_code_curto}, math and prose (total)", lambda r: r["quatro_misto"], "{:.1f}")
            + linha("Average per request (total / 4)", lambda r: r["quatro_misto"] / 4.0, "{:.1f}")
        )

    pontos_readme = [c for c in (4096, 8192, 32768, 261600) if c in contextos]
    if not pontos_readme:
        pontos_readme = [contextos[0], contextos[len(contextos) // 2], contextos[-1]]

    amostras_ctx = primeiro.get("amostras_contexto") or {}
    n_32k = amostras_ctx.get(32768)
    rotulo_32k_readme = (
        f"Prose answer, after a 32k-token prompt ({n_32k}-tok single pass)"
        if n_32k
        else "Prose answer, after a 32k-token prompt"
    )
    tem_32k_todos = 32768 in primeiro["decode_contexto"] and all(
        32768 in r["decode_contexto"] for r in resumos.values()
    )
    tem_32k_algum = tem_32k_todos or any(32768 in r["decode_contexto"] for r in resumos.values())
    linha_32k_readme = (
        linha_opcional(rotulo_32k_readme, lambda r: r["decode_contexto"].get(32768))
        if tem_32k_algum
        else ""
    )

    def rotulo_long_bench(c: int) -> str:
        """Monta o rótulo da linha de continuação longa para o contexto `c`.

        @param c Tamanho nominal do contexto em tokens.
        @return str Rótulo com tamanho da amostra quando informado no JSON.
        @llmdoc Explicita janelas de captura curtas (`32-tok sample`, `192-tok sample`) do schema Windows.
        """
        n_am = amostras_ctx.get(c)
        return f"{rotulo_contexto(c)} tokens ({n_am}-tok sample)" if n_am else f"{rotulo_contexto(c)} tokens"

    return {
        "readme": cabecalho.format("Tokens per second")
        + grupo("Reading the prompt") + leitura(pontos_readme)
        + grupo("Writing, one request")
        + "".join(linha(f"{n} answer", lambda r, t=t: r["decode"][t]) for t, n in resumidos)
        + linha_32k_readme
        + grupo("Writing, four requests at the same time, the four added")
        + linhas_quatro_readme,
        "reading": cabecalho.format("Size of the prompt") + leitura(contextos).replace("-token prompt", " tokens"),
        "writing": cabecalho.format("Kind of answer, after a short prompt")
        + "".join(linha(n, lambda r, t=t: r["decode"][t], "{:.1f}") for t, n in textos),
        "long": cabecalho.format("Prose answer, after a prompt of")
        + "".join(linha_opcional(rotulo_long_bench(c), lambda r, c=c: r["decode_contexto"].get(c), "{:.1f}") for c in contextos),
        "four": cabecalho.format("Four requests at the same time, the four added") + linhas_quatro_bench,
    }


def gravar_tabelas(tabelas: dict[str, str], arquivos: list[Path], *, prefixo_marca: str = "speed") -> None:
    """Troca o conteúdo entre `<!-- <prefixo_marca>:<nome> -->` e `<!-- /<prefixo_marca> -->` em cada arquivo.

    @param tabelas Nome da marca e a tabela dela.
    @param arquivos Arquivos em Markdown com pelo menos uma marca.
    @param prefixo_marca `'speed'` para Linux nativo ou `'speed_win'` para Windows 11.
    @return None
    @throws SystemExit Arquivo sem marca correspondente, ou marca com nome desconhecido.
    @llmdoc Regrava in-place apenas o trecho delimitado pelas marcas da plataforma correspondente ao JSON.
    """
    padrao = re.compile(r'<!-- (speed(?:_win)?):(\w+) -->')
    atualizacoes = []
    for arquivo in arquivos:
        if arquivo.suffix.lower() != '.md' or arquivo.is_symlink() or arquivo.stat().st_nlink != 1:
            raise ValueError(f'{arquivo}: expected an unlinked Markdown file')
        linhas = arquivo.read_text(encoding='utf-8').splitlines(keepends=True)
        aberto = None
        vistos = set()
        blocos = []
        for indice, linha in enumerate(linhas):
            marca = linha.rstrip('\r\n')
            inicio = padrao.fullmatch(marca)
            if inicio:
                plataforma, chave = inicio.groups()
                if aberto or (plataforma, chave) in vistos or chave not in tabelas:
                    raise ValueError(f'{arquivo}:{indice + 1}: nested, duplicate or unknown table marker')
                vistos.add((plataforma, chave))
                aberto = (plataforma, chave, indice)
            elif re.fullmatch(r'<!-- /speed(?:_win)? -->', marca):
                if not aberto or marca != f'<!-- /{aberto[0]} -->':
                    raise ValueError(f'{arquivo}:{indice + 1}: unmatched table closing marker')
                plataforma, chave, primeira = aberto
                if primeira + 1 == indice or any(not l.startswith('|') for l in linhas[primeira + 1:indice]):
                    raise ValueError(f'{arquivo}:{primeira + 1}: expected only table rows inside markers')
                if plataforma == prefixo_marca:
                    blocos.append((primeira + 1, indice, tabelas[chave]))
                aberto = None
            elif re.search(r'<!--\s*/?speed', marca):
                raise ValueError(f'{arquivo}:{indice + 1}: malformed table marker')
        if aberto or not blocos:
            raise ValueError(f'{arquivo}: missing or unclosed {prefixo_marca} table')
        for inicio_linha, fim_linha, tabela in reversed(blocos):
            linhas[inicio_linha:fim_linha] = [tabela]
        atualizacoes.append((arquivo, ''.join(linhas), len(blocos)))
    for arquivo, texto, trocas in atualizacoes:
        arquivo.write_text(texto, encoding="utf-8")
        print(f"{arquivo.name}: {trocas} {prefixo_marca} tables")


def carregar_estilo():
    """Carrega o estilo do arquivo local mesmo sob Python isolado, sem importar pacotes homônimos."""
    caminho = PASTA_BENCHMARKS / "history" / "gerar_graficos.py"
    spec = importlib.util.spec_from_file_location("_napkin_estilo_graficos", caminho)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load chart style from {caminho}")
    estilo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(estilo)
    return estilo


def desenhar(
    versao: str,
    resumos: dict[str, dict],
    *,
    textos: tuple[tuple[str, str], ...] = TEXTOS,
    saida: Path | None = None,
) -> Path | None:
    """Grava a imagem dos três painéis (ou avisa e retorna `None` se `matplotlib` não estiver instalado).

    @param versao Versão medida (com sufixo de plataforma), para o título.
    @param resumos Resultado de `resumir` por modelo.
    @param textos Pares `(chave, rotulo)` dos quatro domínios de escrita.
    @param saida Caminho explícito do PNG de saída, ou `None` para o gráfico padrão de Linux.
    @return Path | None Caminho da imagem gerada, ou `None` quando `matplotlib` está ausente.
    @llmdoc Só propaga `ModuleNotFoundError` quando o módulo ausente não for `matplotlib`.
    """
    oficial = GRAFICO_WINDOWS if 'windows' in versao.lower() else GRAFICO_LINUX
    destino = proteger_saida(saida or oficial, oficial)
    try:
        estilo = carregar_estilo()
    except ModuleNotFoundError as erro:
        if erro.name == "matplotlib":
            return None
        raise
    plt, COR_TEXTO, COR_SUBTEXTO = estilo.plt, estilo.COR_TEXTO, estilo.COR_SUBTEXTO
    estilo.configurar_estilo_base()
    tem_quatro_por_texto = bool(next(iter(resumos.values()))["quatro"])
    razoes = (1.2, 1.2, 1.15) if tem_quatro_por_texto else (1.35, 1.25, 0.85)
    figura, (leitura, um, quatro) = plt.subplots(1, 3, figsize=(16.5, 5.6), dpi=160, width_ratios=razoes)
    figura.subplots_adjust(top=0.79, bottom=0.17, left=0.055, right=0.985, wspace=0.16)
    n_mod = len(resumos)
    largura = 0.19 if n_mod >= 4 else 0.27
    passo_barra = largura + (0.015 if n_mod >= 4 else 0.02)
    fonte_barra = 8.5 if n_mod >= 4 else 10
    contextos = sorted({c for r in resumos.values() for c in r["prefill"]})
    finais = []
    for i, (nome, resumo) in enumerate(resumos.items()):
        desloc = (i - (n_mod - 1) / 2.0) * passo_barra
        xs_mod = [idx_c for idx_c, c in enumerate(contextos) if c in resumo["prefill"]]
        valores = [resumo["prefill"][contextos[idx_c]] for idx_c in xs_mod]
        leitura.plot(xs_mod, valores, color=CORES[nome], marker=("o", "s", "^", "D")[list(CORES).index(nome)],
                     linewidth=2, markersize=6, label=nome, zorder=3)
        finais.append((xs_mod[-1], valores[-1]))
        barras_um = um.bar([x + desloc for x in range(len(textos))], [resumo["decode"][t] for t, _ in textos], width=largura,
                           color=CORES[nome], zorder=3)
        um.bar_label(barras_um, fmt="{:.0f}", padding=3, fontsize=fonte_barra, fontweight="bold", color=COR_TEXTO)
        if tem_quatro_por_texto:
            barras_q = quatro.bar([x + desloc for x in range(len(textos))], [resumo["quatro"][t] for t, _ in textos],
                                  width=largura, color=CORES[nome], zorder=3)
            quatro.bar_label(barras_q, fmt="{:.0f}", padding=3, fontsize=fonte_barra, fontweight="bold", color=COR_TEXTO)

    if not tem_quatro_por_texto:
        nomes_curtos = {
            "Qwen3.8-Flash-Next": "Flash-Next",
            "Qwen4-35B-A3B": "Qwen4-35B",
            "Mistral 5 Nano": "Mistral 5",
            "Muse Glimmer 1.5": "Glimmer 1.5",
        }
        barras_q = quatro.bar(
            range(len(resumos)),
            [r["quatro_misto"] for r in resumos.values()],
            width=0.56,
            color=[CORES[n] for n in resumos],
            zorder=3,
        )
        quatro.bar_label(barras_q, fmt="{:.0f}", padding=4, fontsize=11, fontweight="bold", color=COR_TEXTO)
        quatro.set_xticks(range(len(resumos)), [nomes_curtos[n] for n in resumos], fontsize=10.5, color=COR_TEXTO)
        quatro.set_xlabel(f"4 mixed requests (JSON, {dict(textos).get('code', 'Code').lower()}, math, prose)", fontsize=10)
        teto = max(max(max(r["decode"].values()) for r in resumos.values()), max(r["quatro_misto"] for r in resumos.values())) * 1.15
    else:
        quatro.set_xticks(range(len(textos)), [r for _, r in textos], fontsize=11, color=COR_TEXTO)
        quatro.set_xlabel("kind of answer", fontsize=10.5)
        teto = max(max(r["quatro"].values()) for r in resumos.values()) * 1.12

    maximo_prefill = max(max(r["prefill"].values()) for r in resumos.values())
    alturas = estilo._distribuir_posicoes_y([valor for _, valor in finais], maximo_prefill * 0.065)
    for (x, valor), altura in zip(finais, alturas):
        leitura.annotate(f"{valor:,.0f}", (x, valor), xytext=(x + 0.10, altura),
                         va="center", fontsize=9, color=COR_TEXTO)
    leitura.set_xticks(range(len(contextos)), [rotulo_contexto(c) for c in contextos])
    leitura.set_xlim(-0.25, len(contextos) - 0.50)
    leitura.set_ylim(0, maximo_prefill * 1.14)
    leitura.set_xlabel("tokens in the prompt", fontsize=10.5)
    leitura.set_ylabel("tokens per second", fontsize=11)
    um.set_xticks(range(len(textos)), [r for _, r in textos], fontsize=11, color=COR_TEXTO)
    um.set_xlabel("kind of answer", fontsize=10.5)
    for eixo in (um, quatro):
        eixo.set_ylim(0, teto)
    for eixo, titulo in ((leitura, "Reading the prompt"), (um, "Writing, one request"), (quatro, "Writing, four requests at once, added")):
        estilo.estilizar_eixo(eixo)
        eixo.set_title(titulo, fontsize=12.5, fontweight="bold", pad=10)
        eixo.tick_params(axis="x", length=0)
    figura.suptitle(f"NAPKIN {versao}", fontsize=15, fontweight="bold", x=0.055, y=0.965, ha="left")
    figura.legend(*leitura.get_legend_handles_labels(), loc="upper right", ncol=len(resumos), frameon=False, fontsize=10.5, bbox_to_anchor=(0.985, 0.985))
    rodape_so = (
        "Windows 11 (ROCm 10.3, XRT)"
        if "windows" in str(versao).lower()
        else "Native Linux (ROCm 10.3, amdxdna)"
    )
    figura.text(
        0.5,
        0.02,
        f"AMD Ryzen AI Max+ 395 at 93 W · Unified Host Memory Mode (2 GB UMA) · {rodape_so} · --fast · temperature 0 · HTTP server",
        ha="center",
        fontsize=10,
        color=COR_SUBTEXTO,
    )
    destino.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(destino)
    plt.close(figura)
    return destino


def proteger_saida(destino: Path, oficial: Path) -> Path:
    """Só a própria figura oficial pode ser substituída; exportações usam nomes novos."""
    if destino.suffix.lower() != '.png' or destino.is_symlink():
        raise ValueError(f'{destino}: expected a PNG path without a symbolic link')
    real = destino.resolve()
    if real != oficial:
        if real.is_relative_to(RAIZ_REPO / 'assets' / 'charts') or real.exists():
            raise ValueError(f'{destino}: use {oficial.name} at its official path or a fresh export outside assets/charts')
    elif real.exists() and (not real.is_file() or real.stat().st_nlink != 1):
        raise ValueError(f'{destino}: refusing to overwrite a linked or non-regular file')
    return real


def desenhar_memoria_windows(versao: str, execucoes: dict[str, dict], destino: Path) -> Path:
    """Compara os pesos residentes na memória compartilhada WDDM, em GiB."""
    medidas = {}
    for modo, modelos in execucoes.items():
        for nome in CORES:
            try:
                residente = modelos[nome]["mem_residente_pronto"]
                if residente["vivo"] is not True:
                    raise ValueError("resident process was not alive")
                valor = residente["gpu_shared_gib"]
                validar_metrica(valor, "shared resident memory (GiB)")
                medidas[modo, nome] = valor
            except (KeyError, TypeError, ValueError, OverflowError) as erro:
                raise ValueError(f"{nome} ({modo}): missing or invalid resident memory: {erro}") from None

    estilo = carregar_estilo()
    estilo.configurar_estilo_base()
    figura, eixo = estilo.plt.subplots(figsize=(10.4, 4.7), dpi=160)
    figura.subplots_adjust(left=0.23, right=0.96, bottom=0.20, top=0.78)
    estilo.estilizar_eixo(eixo, grade_x=True, grade_y=False)
    for modo, rotulo, cor, desloc, textura in (
        ("fast", "Fast", CORES["Qwen3.8-Flash-Next"], -0.16, ""),
        ("normal", "Normal", CORES["Qwen4-35B-A3B"], 0.16, "///"),
    ):
        barras = eixo.barh([i + desloc for i in range(len(CORES))], [medidas[modo, nome] for nome in CORES],
                           height=0.27, color=cor, edgecolor=estilo.COR_PAINEL, hatch=textura, label=rotulo, zorder=3)
        eixo.bar_label(barras, fmt="%.3f", color=estilo.COR_TEXTO, padding=5, fontsize=10)
    eixo.set_yticks(range(len(CORES)), list(CORES))
    eixo.invert_yaxis()
    eixo.set_xlim(0, max(medidas.values()) * 1.16)
    eixo.set_xlabel("Shared GPU memory (GiB)")
    eixo.tick_params(axis="y", length=0)
    figura.suptitle(f"NAPKIN {versao} — Shared GPU memory after model load", x=0.04, y=0.95,
                    ha="left", fontsize=15, fontweight="bold")
    figura.legend(*eixo.get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(0.96, 0.89),
                  ncol=2, frameon=False)
    figura.text(0.5, 0.05, "Windows 11 · 93 W release reference · WDDM shared memory (Segment 3) before HTTP sessions",
                ha="center", fontsize=9, color=estilo.COR_SUBTEXTO)
    destino.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(destino)
    estilo.plt.close(figura)
    return destino


def principal() -> None:
    analisador = argparse.ArgumentParser(description="Generate NAPKIN's official 93 W benchmark charts or tables.")
    analisador.add_argument("--json", type=Path, help="benchmark JSON (defaults to the relevant release reference)")
    analisador.add_argument("--output", type=Path, help="output PNG path (required for Windows performance charts)")
    acoes = analisador.add_mutually_exclusive_group()
    acoes.add_argument("--tabelas", type=Path, metavar="MARKDOWN", nargs="*", help="update Markdown benchmark tables")
    acoes.add_argument("--memoria-windows", action="store_true", help="chart Fast and Normal Windows shared resident memory")
    args = analisador.parse_args()
    if args.tabelas is not None and args.output is not None:
        analisador.error("--output cannot be used with --tabelas")

    caminho = args.json or (REFERENCIA_WINDOWS if args.memoria_windows else CAMINHO_MEDICOES)
    try:
        texto_json = caminho.read_text(encoding="utf-8")
        dados = json.loads(texto_json)
        if not isinstance(dados, dict):
            raise ValueError("expected a benchmark JSON object")
        plataforma = classificar_plataforma_json(dados, caminho)
        validar_medicoes_fast_93w(dados, caminho)
        referencia_windows = validar_publicacao(dados, plataforma)
        if hashlib.sha256(texto_json.encode('utf-8')).hexdigest() != SHA256_REFERENCIAS[plataforma]:
            raise ValueError('official charts and tables require the exact published v3.0.0 reference; '
                             'a completed development run is not a release reference')
        if args.memoria_windows:
            if referencia_windows is None:
                raise ValueError("resident memory requires the Windows release format with Fast and Normal runs")
            destino = proteger_saida(args.output or GRAFICO_MEMORIA_WINDOWS, GRAFICO_MEMORIA_WINDOWS)
            print(desenhar_memoria_windows(str(dados["version"]), referencia_windows, destino))
            return

        resumos = extrair_resumos_medicoes(dados, caminho)
        textos = rotulos_textos(dados)
        if args.tabelas is not None:
            gravar_tabelas(montar_tabelas(resumos, textos=textos),
                          args.tabelas or [RAIZ_REPO / "README.md", RAIZ_REPO / "BENCHMARKS.md"],
                          prefixo_marca=plataforma)
            return

        windows = plataforma == "speed_win"
        if windows and args.output is None:
            raise ValueError("Windows performance requires an explicit --output path (e.g. assets/charts/performance/00_tok_s_win.png)")
        rotulo = f"{dados['version']} ({'Windows 11' if windows else 'Native Linux'})"
        gerado = desenhar(rotulo, resumos, textos=textos, saida=args.output)
        if gerado is None:
            raise ModuleNotFoundError(name="matplotlib")
        print(gerado)
    except (KeyError, TypeError, ValueError, OSError) as erro:
        raise SystemExit(f"{caminho}: {erro}") from None
    except ModuleNotFoundError as erro:
        if erro.name != "matplotlib":
            raise
        raise SystemExit("matplotlib is required to generate charts (install it with 'pip install matplotlib').") from None


if __name__ == "__main__":
    principal()
