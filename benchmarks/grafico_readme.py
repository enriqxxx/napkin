"""Gera o gráfico e as tabelas de velocidade da versão atual a partir da medição oficial `--fast` a `93 W`.

Responsabilidades:
- Ler e validar as medições `--fast` a `93 W` de `benchmarks/results_v3.0.0_linux_93w.json` (ou `--json <caminho>`, com suporte opcional
  a `four_requests_by_text` quando existir), recusando JSONs `eco_mode`, `mode != --fast` ou potência diferente de `93 W`;
- Gravar `assets/charts/00_tok_s.png` (ou `--output <caminho>`, obrigatório ao desenhar a partir de JSON Windows para não sobrescrever o
  gráfico Linux padrão), com três painéis: leitura por tamanho de prompt (`4k` a `256k`), escrita com um pedido por tipo de texto
  (`JSON`, `Code`, `Math`, `Prose`) e escrita com quatro pedidos ao mesmo tempo;
- Com `--tabelas`, regravar as tabelas entre as marcas `<!-- speed:... -->` (quando o JSON é de Linux nativo) ou
  `<!-- speed_win:... -->` (quando o JSON é de Windows 11) do README e do BENCHMARKS, recusando JSONs sem SO reconhecido.

@package benchmarks
@llmdoc Executa apenas em CPU com `matplotlib`, no mesmo tema escuro de `gerar_graficos.py`. Rótulos e erros em inglês (`en-US`). O nome
        padrão do gráfico não leva a versão: cada release troca o JSON Linux `93 W` e regrava `assets/charts/00_tok_s.png`.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

RAIZ_REPO = Path(__file__).resolve().parent.parent
CAMINHO_MEDICOES = Path(__file__).resolve().parent / "results_v3.0.0_linux_93w.json"
"""Medição oficial v3.0.0 em Linux nativo (`93 W`, HTTP server, NPU ativa nos quatro modelos, `UMA = 2 GB`)."""
CORES = {
    "Qwen3.8-Flash-Next": "#38bdf8",
    "Qwen4-35B-A3B": "#f59e0b",
    "Mistral 5 Nano": "#a78bfa",
    "Muse Glimmer 1.5": "#34d399",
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
    padrao = rf"(<!-- {re.escape(prefixo_marca)}:(\w+) -->\n).*?(<!-- /{re.escape(prefixo_marca)} -->)"
    for arquivo in arquivos:
        texto, trocas = re.subn(padrao, lambda m: m[1] + tabelas[m[2]] + m[3],
                                arquivo.read_text(encoding="utf-8"), flags=re.S)
        if not trocas:
            raise SystemExit(f"{arquivo}: no {prefixo_marca} table")
        arquivo.write_text(texto, encoding="utf-8")
        print(f"{arquivo.name}: {trocas} {prefixo_marca} tables")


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
    @param saida Caminho explícito do PNG de saída, ou `None` para `assets/charts/00_tok_s.png`.
    @return Path | None Caminho da imagem gerada, ou `None` quando `matplotlib` está ausente.
    @llmdoc Só propaga `ModuleNotFoundError` quando o módulo ausente não for `matplotlib`.
    """
    try:
        from gerar_graficos import COR_SUBTEXTO, COR_TEXTO, PASTA_GRAFICOS, configurar_estilo_base, estilizar_eixo, plt
    except ModuleNotFoundError as erro:
        if erro.name and "matplotlib" in erro.name:
            nome_alvo = saida.name if saida is not None else "00_tok_s.png"
            print(
                f"grafico_readme: matplotlib is not installed; skipping {nome_alvo} chart generation "
                "(install with 'pip install matplotlib' to regenerate charts).",
                file=sys.stderr,
                flush=True,
            )
            return None
        raise
    configurar_estilo_base()
    tem_quatro_por_texto = bool(next(iter(resumos.values()))["quatro"])
    razoes = (1.2, 1.2, 1.15) if tem_quatro_por_texto else (1.35, 1.25, 0.85)
    figura, (leitura, um, quatro) = plt.subplots(1, 3, figsize=(16.5, 5.6), dpi=160, width_ratios=razoes)
    figura.subplots_adjust(top=0.79, bottom=0.17, left=0.055, right=0.985, wspace=0.16)
    n_mod = len(resumos)
    largura = 0.19 if n_mod >= 4 else 0.27
    passo_barra = largura + (0.015 if n_mod >= 4 else 0.02)
    fonte_barra = 8.5 if n_mod >= 4 else 10
    contextos = sorted({c for r in resumos.values() for c in r["prefill"]})
    for i, (nome, resumo) in enumerate(resumos.items()):
        desloc = (i - (n_mod - 1) / 2.0) * passo_barra
        xs_mod = [idx_c for idx_c, c in enumerate(contextos) if c in resumo["prefill"]]
        valores = [resumo["prefill"][contextos[idx_c]] for idx_c in xs_mod]
        leitura.plot(xs_mod, valores, color=CORES[nome], marker="o", linewidth=2.4, markersize=6, label=nome, zorder=3)
        for idx_c, v in zip(xs_mod, valores):
            c_atual = contextos[idx_c]
            embaixo = v == min(r["prefill"][c_atual] for r in resumos.values() if c_atual in r["prefill"])
            leitura.annotate(f"{v:,.0f}", (idx_c, v), textcoords="offset points", xytext=(0, -17 if embaixo else 8), ha="center",
                             fontsize=9.0 if n_mod >= 4 else 9.5, fontweight="bold" if nome == "Qwen4-35B-A3B" else "normal", color=COR_TEXTO)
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

    leitura.set_xticks(range(len(contextos)), [rotulo_contexto(c) for c in contextos])
    leitura.set_xlim(-0.45, len(contextos) - 0.55)
    leitura.set_ylim(0, max(max(r["prefill"].values()) for r in resumos.values()) * 1.16)
    leitura.set_xlabel("tokens in the prompt", fontsize=10.5)
    leitura.set_ylabel("tokens per second", fontsize=11)
    um.set_xticks(range(len(textos)), [r for _, r in textos], fontsize=11, color=COR_TEXTO)
    um.set_xlabel("kind of answer", fontsize=10.5)
    for eixo in (um, quatro):
        eixo.set_ylim(0, teto)
    for eixo, titulo in ((leitura, "Reading the prompt"), (um, "Writing, one request"), (quatro, "Writing, four requests at once, added")):
        estilizar_eixo(eixo)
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
    destino = saida if saida is not None else (PASTA_GRAFICOS / "00_tok_s.png")
    destino.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(destino)
    plt.close(figura)
    return destino


def principal() -> None:
    """Desenha o gráfico (`--output <png>`) ou, com `--tabelas [arquivo...]`, regrava as tabelas Markdown.

    @return None
    @throws SystemExit Se faltarem argumentos de `--json`/`--output`, se o JSON violar `93 W --fast`, ou se um JSON Windows for usado
            sem `--tabelas` nem `--output` explícito.
    @llmdoc Protege `assets/charts/00_tok_s.png` (gráfico Native Linux referenciado no README/BENCHMARKS) contra sobrescrita acidental
            por um JSON de Windows, e rotula a plataforma a partir de `classificar_plataforma_json`.
    """
    brutos = list(sys.argv[1:])
    caminho_json = CAMINHO_MEDICOES
    saida_explicita: Path | None = None
    restantes: list[str] = []
    i = 0
    while i < len(brutos):
        arg = brutos[i]
        if arg == "--json":
            if i + 1 >= len(brutos):
                raise SystemExit("--json requires a file path")
            caminho_json = Path(brutos[i + 1])
            i += 2
        elif arg.startswith("--json="):
            valor_j = arg.split("=", 1)[1].strip()
            if not valor_j:
                raise SystemExit("--json requires a file path")
            caminho_json = Path(valor_j)
            i += 1
        elif arg == "--output":
            if i + 1 >= len(brutos):
                raise SystemExit("--output requires a file path")
            saida_explicita = Path(brutos[i + 1])
            i += 2
        elif arg.startswith("--output="):
            valor_o = arg.split("=", 1)[1].strip()
            if not valor_o:
                raise SystemExit("--output requires a file path")
            saida_explicita = Path(valor_o)
            i += 1
        else:
            restantes.append(arg)
            i += 1

    dados = json.loads(caminho_json.read_text(encoding="utf-8"))
    prefixo_marca = classificar_plataforma_json(dados, caminho_json)
    resumos = extrair_resumos_medicoes(dados, caminho_json)
    textos_ativos = rotulos_textos(dados)
    if "--tabelas" in restantes:
        arquivos = [Path(a) for a in restantes if a != "--tabelas"]
        tabelas = montar_tabelas(resumos, textos=textos_ativos)
        gravar_tabelas(
            tabelas,
            arquivos or [RAIZ_REPO / "README.md", RAIZ_REPO / "BENCHMARKS.md"],
            prefixo_marca=prefixo_marca,
        )
    else:
        if restantes:
            raise SystemExit(f"unrecognized arguments: {' '.join(restantes)}")
        if prefixo_marca == "speed_win" and saida_explicita is None:
            raise SystemExit(
                f"{caminho_json}: Windows benchmark JSON requires an explicit --output <path.png> "
                "to avoid overwriting the default Native Linux chart (assets/charts/00_tok_s.png)"
            )
        rotulo_v = str(dados["version"])
        if prefixo_marca == "speed_win" and "windows" not in rotulo_v.lower():
            rotulo_v = f"{rotulo_v} (Windows 11)"
        elif prefixo_marca == "speed" and "linux" not in rotulo_v.lower():
            rotulo_v = f"{rotulo_v} (Native Linux)"
        gerado = desenhar(rotulo_v, resumos, textos=textos_ativos, saida=saida_explicita)
        if gerado is not None:
            print(gerado)


if __name__ == "__main__":
    principal()
