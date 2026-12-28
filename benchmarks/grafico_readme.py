"""Gera o gráfico e as tabelas de velocidade da versão atual a partir da medição oficial em Linux nativo (`93 W`).

Responsabilidades:
- Ler as medições de `benchmarks/results_v2.9.0_linux.json` (com suporte opcional a `four_requests_by_text` quando existir);
- Gravar `assets/charts/00_tok_s.png`, com três painéis: leitura por tamanho de prompt (`4k` a `256k`), escrita com um pedido por tipo de
  texto (`JSON`, `Code`, `Math`, `Prose`) e escrita com quatro pedidos ao mesmo tempo;
- Com `--tabelas`, regravar as tabelas entre as marcas `<!-- speed:... -->` do README e do BENCHMARKS (ou dos arquivos dados).

@package benchmarks
@llmdoc Executa apenas em CPU com `matplotlib`, no mesmo tema escuro de `gerar_graficos.py`. Rótulos em inglês. O nome do arquivo não
        leva a versão: cada release troca o JSON e regrava a mesma imagem.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

from gerar_graficos import COR_SUBTEXTO, COR_TEXTO, PASTA_GRAFICOS, RAIZ_REPO, configurar_estilo_base, estilizar_eixo, plt

CAMINHO_MEDICOES = Path(__file__).resolve().parent / "results_v2.9.0_linux.json"
"""Medição oficial v2.9.0 em Linux nativo (`93 W`, HTTP server, NPU ativa nos três modelos)."""
CORES = {"Qwen3.8-Flash-Next": "#38bdf8", "Qwen4-35B-A3B": "#f59e0b", "Mistral 5 Nano": "#a78bfa"}
"""Modelos na ordem do README e a cor de cada um."""
TEXTOS = (("json", "JSON"), ("code", "Code"), ("math", "Math"), ("prose", "Prose"))
"""Chave e rótulo de cada tipo de texto."""


def resumir(modelo: dict) -> dict:
    """Mediana de cada métrica de um modelo.

    @param modelo Item de `models` do JSON.
    @return dict Prefill e decode por contexto, decode por tipo de texto e total dos quatro pedidos simultâneos, em tok/s.
    @throws KeyError Se faltar uma medição obrigatória.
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


def rotulo_contexto(tokens: int) -> str:
    """Tamanho do prompt em milhares.

    @param tokens Tamanho nominal do prompt.
    @return str Por exemplo, `4k`; o maior ponto, 261.600, sai como `256k`.
    """
    return f"{round(tokens / 1024)}k" if tokens < 200000 else "256k"


def montar_tabelas(resumos: dict[str, dict]) -> dict[str, str]:
    """Monta as tabelas em Markdown, uma coluna por modelo.

    @param resumos Resultado de `resumir` por modelo.
    @return dict Nome da marca e a tabela: `readme`, a resumida, e `reading`, `writing`, `long` e `four`, as completas.
    """
    cabecalho = "| {} | " + " | ".join(resumos) + " |\n| :--- |" + " ---: |" * len(resumos) + "\n"

    def linha(rotulo: str, valor, formato: str = "{:.0f}") -> str:
        """Uma linha com o valor de cada modelo."""
        return f"| {rotulo} | " + " | ".join(formato.format(valor(r)) for r in resumos.values()) + " |\n"

    def grupo(rotulo: str) -> str:
        """Linha de título dentro da tabela."""
        return f"| **{rotulo}** |" + " |" * len(resumos) + "\n"

    def leitura(tamanhos) -> str:
        """Linhas de velocidade de leitura."""
        return "".join(linha(f"{rotulo_contexto(c)}-token prompt", lambda r, c=c: r["prefill"][c], "{:,.0f}") for c in tamanhos)

    primeiro = next(iter(resumos.values()))
    contextos = list(primeiro["prefill"])
    tem_quatro_por_texto = bool(primeiro["quatro"])
    resumidos = [(t, n) for t, n in TEXTOS if t != "math"]

    if tem_quatro_por_texto:
        linhas_quatro_readme = "".join(linha(f"Four {n if n == 'JSON' else n.lower()} answers", lambda r, t=t: r["quatro"][t]) for t, n in resumidos)
        linhas_quatro_bench = (
            "".join(linha(f"Four {n if n == 'JSON' else n.lower()} answers", lambda r, t=t: r["quatro"][t], "{:.1f}") for t, n in TEXTOS)
            + linha("One of each: JSON, code, math and prose", lambda r: r["quatro_misto"], "{:.1f}")
        )
    else:
        linhas_quatro_readme = linha("Four requests (JSON, code, math, prose)", lambda r: r["quatro_misto"])
        linhas_quatro_bench = (
            linha("One of each: JSON, code, math and prose (total)", lambda r: r["quatro_misto"], "{:.1f}")
            + linha("Average per request (total / 4)", lambda r: r["quatro_misto"] / 4.0, "{:.1f}")
        )

    pontos_readme = [c for c in (4096, 8192, 32768, 261600) if c in contextos]
    if not pontos_readme:
        pontos_readme = [contextos[0], contextos[len(contextos) // 2], contextos[-1]]

    return {
        "readme": cabecalho.format("Tokens per second")
        + grupo("Reading the prompt") + leitura(pontos_readme)
        + grupo("Writing, one request")
        + "".join(linha(f"{n} answer", lambda r, t=t: r["decode"][t]) for t, n in resumidos)
        + linha("Prose answer, after a 32k-token prompt", lambda r: r["decode_contexto"][32768])
        + grupo("Writing, four requests at the same time, the four added")
        + linhas_quatro_readme,
        "reading": cabecalho.format("Size of the prompt") + leitura(contextos).replace("-token prompt", " tokens"),
        "writing": cabecalho.format("Kind of answer, after a short prompt")
        + "".join(linha(n, lambda r, t=t: r["decode"][t], "{:.1f}") for t, n in TEXTOS),
        "long": cabecalho.format("Prose answer, after a prompt of")
        + "".join(linha(f"{rotulo_contexto(c)} tokens", lambda r, c=c: r["decode_contexto"][c], "{:.1f}") for c in contextos),
        "four": cabecalho.format("Four requests at the same time, the four added") + linhas_quatro_bench,
    }


def gravar_tabelas(tabelas: dict[str, str], arquivos: list[Path]) -> None:
    """Troca o conteúdo entre `<!-- speed:<nome> -->` e `<!-- /speed -->` em cada arquivo.

    @param tabelas Nome da marca e a tabela dela.
    @param arquivos Arquivos em Markdown com pelo menos uma marca.
    @throws SystemExit Arquivo sem marca, ou marca com nome desconhecido.
    """
    for arquivo in arquivos:
        texto, trocas = re.subn(r"(<!-- speed:(\w+) -->\n).*?(<!-- /speed -->)", lambda m: m[1] + tabelas[m[2]] + m[3],
                                arquivo.read_text(encoding="utf-8"), flags=re.S)
        if not trocas:
            raise SystemExit(f"{arquivo}: no speed table")
        arquivo.write_text(texto, encoding="utf-8")
        print(f"{arquivo.name}: {trocas} tables")


def desenhar(versao: str, resumos: dict[str, dict]) -> Path:
    """Grava a imagem dos três painéis.

    @param versao Versão medida, para o título.
    @param resumos Resultado de `resumir` por modelo.
    @return Path Caminho da imagem.
    """
    configurar_estilo_base()
    tem_quatro_por_texto = bool(next(iter(resumos.values()))["quatro"])
    razoes = (1.2, 1.2, 1.15) if tem_quatro_por_texto else (1.35, 1.25, 0.85)
    figura, (leitura, um, quatro) = plt.subplots(1, 3, figsize=(16.5, 5.6), dpi=160, width_ratios=razoes)
    figura.subplots_adjust(top=0.79, bottom=0.17, left=0.055, right=0.985, wspace=0.16)
    largura = 0.27
    contextos = list(next(iter(resumos.values()))["prefill"])
    for i, (nome, resumo) in enumerate(resumos.items()):
        valores = list(resumo["prefill"].values())
        leitura.plot(range(len(contextos)), valores, color=CORES[nome], marker="o", linewidth=2.4, markersize=6, label=nome, zorder=3)
        for x, v in enumerate(valores):
            embaixo = v == min(r["prefill"][contextos[x]] for r in resumos.values())
            leitura.annotate(f"{v:,.0f}", (x, v), textcoords="offset points", xytext=(0, -17 if embaixo else 8), ha="center",
                             fontsize=9.5, fontweight="bold" if nome == "Qwen4-35B-A3B" else "normal", color=COR_TEXTO)
        barras_um = um.bar([x + (i - 1) * (largura + 0.02) for x in range(len(TEXTOS))], list(resumo["decode"].values()), width=largura,
                           color=CORES[nome], zorder=3)
        um.bar_label(barras_um, fmt="{:.0f}", padding=3, fontsize=10, fontweight="bold", color=COR_TEXTO)
        if tem_quatro_por_texto:
            barras_q = quatro.bar([x + (i - 1) * (largura + 0.02) for x in range(len(TEXTOS))], list(resumo["quatro"].values()),
                                  width=largura, color=CORES[nome], zorder=3)
            quatro.bar_label(barras_q, fmt="{:.0f}", padding=3, fontsize=10, fontweight="bold", color=COR_TEXTO)

    if not tem_quatro_por_texto:
        nomes_curtos = {"Qwen3.8-Flash-Next": "Flash-Next", "Qwen4-35B-A3B": "Qwen4-35B", "Mistral 5 Nano": "Mistral 5"}
        barras_q = quatro.bar(
            range(len(resumos)),
            [r["quatro_misto"] for r in resumos.values()],
            width=0.56,
            color=[CORES[n] for n in resumos],
            zorder=3,
        )
        quatro.bar_label(barras_q, fmt="{:.0f}", padding=4, fontsize=11, fontweight="bold", color=COR_TEXTO)
        quatro.set_xticks(range(len(resumos)), [nomes_curtos[n] for n in resumos], fontsize=10.5, color=COR_TEXTO)
        quatro.set_xlabel("4 mixed requests (JSON, code, math, prose)", fontsize=10)
        teto = max(max(max(r["decode"].values()) for r in resumos.values()), max(r["quatro_misto"] for r in resumos.values())) * 1.15
    else:
        quatro.set_xticks(range(len(TEXTOS)), [r for _, r in TEXTOS], fontsize=11, color=COR_TEXTO)
        quatro.set_xlabel("kind of answer", fontsize=10.5)
        teto = max(max(r["quatro"].values()) for r in resumos.values()) * 1.12

    leitura.set_xticks(range(len(contextos)), [rotulo_contexto(c) for c in contextos])
    leitura.set_xlim(-0.45, len(contextos) - 0.55)
    leitura.set_ylim(0, max(max(r["prefill"].values()) for r in resumos.values()) * 1.16)
    leitura.set_xlabel("tokens in the prompt", fontsize=10.5)
    leitura.set_ylabel("tokens per second", fontsize=11)
    um.set_xticks(range(len(TEXTOS)), [r for _, r in TEXTOS], fontsize=11, color=COR_TEXTO)
    um.set_xlabel("kind of answer", fontsize=10.5)
    for eixo in (um, quatro):
        eixo.set_ylim(0, teto)
    for eixo, titulo in ((leitura, "Reading the prompt"), (um, "Writing, one request"), (quatro, "Writing, four requests at once, added")):
        estilizar_eixo(eixo)
        eixo.set_title(titulo, fontsize=12.5, fontweight="bold", pad=10)
        eixo.tick_params(axis="x", length=0)
    figura.suptitle(f"NAPKIN {versao}", fontsize=15, fontweight="bold", x=0.055, y=0.965, ha="left")
    figura.legend(*leitura.get_legend_handles_labels(), loc="upper right", ncol=3, frameon=False, fontsize=11.5, bbox_to_anchor=(0.985, 0.985))
    figura.text(
        0.5,
        0.02,
        "AMD Ryzen AI Max+ 395 at 93 W · Native Linux (ROCm 10.3, amdxdna) · --fast · temperature 0 · HTTP server · warm Engram cache",
        ha="center",
        fontsize=10,
        color=COR_SUBTEXTO,
    )
    PASTA_GRAFICOS.mkdir(parents=True, exist_ok=True)
    destino = PASTA_GRAFICOS / "00_tok_s.png"
    figura.savefig(destino)
    plt.close(figura)
    return destino


def principal() -> None:
    """Desenha o gráfico ou, com `--tabelas [arquivo...]`, regrava as tabelas.

    @return None.
    """
    dados = json.loads(CAMINHO_MEDICOES.read_text(encoding="utf-8"))
    resumos = {nome: resumir(dados["models"][nome]) for nome in CORES}
    if "--tabelas" in sys.argv[1:]:
        arquivos = [Path(a) for a in sys.argv[1:] if a != "--tabelas"]
        tabelas = montar_tabelas(resumos)
        gravar_tabelas(tabelas, arquivos or [RAIZ_REPO / "README.md", RAIZ_REPO / "BENCHMARKS.md"])
    else:
        print(desenhar(dados["version"], resumos))


if __name__ == "__main__":
    principal()
