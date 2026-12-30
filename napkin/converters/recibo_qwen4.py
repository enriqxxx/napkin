"""Recibo da conversão do Qwen4 e registro de qual MTP está na pasta de pesos.

Responsabilidades:
- Ler `conversao-qwen4.json`, gravado por `conversor_qwen4.py`;
- Dizer se a pasta já tem o MTP que o catálogo pede e registrar uma troca.

@package napkin.converters.recibo_qwen4
@llmdoc Só biblioteca padrão: o `napkin pull` consulta o recibo antes de saber se o NumPy está instalado.
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path

NOME_RECIBO = "conversao-qwen4.json"
"""Nome do recibo dentro da pasta de pesos."""
NOME_ESTADO = "conversao-qwen4.estado.json"
"""Nome do estado de retomada por shard dentro da pasta de pesos."""
VERSAO_CONVERSOR_ATUAL = "qwen4-35b-a3b/v2"
"""Versão atual do conversor Qwen4 com `shared_expert` preservado em BF16."""
MARCADOR_PROVENIENCIA_NGRAM_DESCONHECIDA = "original LUT provenance not recorded"
"""Subtexto de `receita.tabela_ngram` quando uma pasta BF16 preexistente não tinha recibo nem estado de conversão."""
RECEITA_TABELA_NGRAM_DESCONHECIDA = (
    f"FP8 E4M3FN per-tensor (pre-existing converted shards; {MARCADOR_PROVENIENCIA_NGRAM_DESCONHECIDA})"
)
"""Descrição honesta de `receita.tabela_ngram` para pastas `v2` cujo recibo e estado originais estavam ausentes."""


def conversao_v2_incompleta(pasta: Path) -> bool:
    """Detecta uma conversão completa `qwen4-35b-a3b/v2` interrompida antes de atualizar o índice e o recibo.

    @param pasta Pasta dos pesos convertidos (`<raiz>/qwen4-35b-a3b`).
    @return bool Verdadeiro quando `conversao-qwen4.estado.json` declara `identidade.versao == 'qwen4-35b-a3b/v2'`,
            mas o índice local ainda contém `.shared_expert.*_proj.weight_scale` da `v1` ou algum shard do índice não
            consta pronto no estado com o tamanho atual em disco.
    @llmdoc Impede que um reparo `v1 -> v2` interrompido no meio (após regravar parte dos shards `fp8_ngram` com a LUT
            direta, mas antes de `gravar_indice`) seja confundido com uma pasta `v1` íntegra e desviado para a migração
            no lugar (`atualizar_shared_expert_bf16`), garantindo que `conferir_pesos` / `pesos_prontos` retomem
            `converter_qwen4` até concluir todos os shards `v2`.
    """
    caminho_estado = pasta / NOME_ESTADO
    if not caminho_estado.is_file():
        return False
    try:
        estado = json.loads(caminho_estado.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(estado, dict):
        return False
    if (estado.get("identidade") or {}).get("versao") != VERSAO_CONVERSOR_ATUAL:
        return False
    try:
        indice = json.loads((pasta / "model.safetensors.index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    mapa = indice.get("weight_map") if isinstance(indice, dict) else None
    if not isinstance(mapa, dict) or not mapa:
        return True
    if any(
        isinstance(nome, str) and ".shared_expert." in nome and nome.endswith(".weight_scale")
        for nome in mapa
    ):
        return True
    prontos = estado.get("shards") if isinstance(estado.get("shards"), dict) else {}
    arquivos_indice = {a for a in mapa.values() if isinstance(a, str)}
    for arq in arquivos_indice:
        reg = prontos.get(arq)
        caminho_arq = pasta / arq
        if not isinstance(reg, dict) or not caminho_arq.is_file() or caminho_arq.stat().st_size != reg.get("bytes"):
            return True
    return False


def ler_recibo(pasta: Path) -> dict:
    """Lê o recibo da conversão.

    @param pasta Pasta dos pesos convertidos.
    @return dict Conteúdo do recibo, ou vazio sem o arquivo ou com um JSON inválido.
    @llmdoc Recibo ilegível só faz o MTP ser baixado de novo; os pesos não dependem dele.
    """
    try:
        recibo = json.loads((pasta / NOME_RECIBO).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return recibo if isinstance(recibo, dict) else {}


def mtp_atualizado(pasta: Path, *, repositorio: str, revisao: str) -> bool:
    """Diz se a pasta já tem o MTP da revisão pedida.

    @param pasta Pasta dos pesos convertidos.
    @param repositorio Repositório de onde o MTP deve vir.
    @param revisao Commit SHA de 40 hex.
    @return bool Verdadeiro quando o recibo registra esse MTP.
    @llmdoc Pasta sem o registro tem o MTP que veio no checkpoint da AMD.
    """
    return ler_recibo(pasta).get("mtp") == {"repositorio": repositorio, "revisao": revisao}


def _cabecalho_shared_ja_bf16(pasta: Path, mapa: dict) -> bool:
    """Confere no cabeçalho safetensors local se o `shared_expert` da camada 0 já está gravado em `BF16`."""
    nome_amostra = next(
        (
            nome
            for nome in sorted(k for k in mapa if isinstance(k, str))
            if ".shared_expert.gate_proj.weight" in nome and not nome.endswith("_scale")
        ),
        None,
    )
    arq_shard = mapa.get(nome_amostra) if nome_amostra is not None else None
    if not isinstance(arq_shard, str):
        return False
    try:
        with open(pasta / arq_shard, "rb") as arq:
            prefixo = arq.read(8)
            if len(prefixo) != 8:
                return False
            (tam_cab,) = struct.unpack("<Q", prefixo)
            if tam_cab <= 0 or tam_cab > 64 * 1024 * 1024:
                return False
            cabecalho = json.loads(arq.read(tam_cab).decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return False
    meta = cabecalho.get(nome_amostra) if isinstance(cabecalho, dict) else None
    return isinstance(meta, dict) and meta.get("dtype") == "BF16"


def shared_expert_bf16_atualizado(pasta: Path) -> bool:
    """Diz se a pasta já tem os 120 tensores `shared_expert` do tronco preservados em BF16 (`qwen4-35b-a3b/v2`) e recibo consistente.

    @param pasta Pasta dos pesos convertidos (`<raiz>/qwen4-35b-a3b`).
    @return bool Verdadeiro quando `model.safetensors.index.json` não contém escalas `.shared_expert.*_proj.weight_scale`
            e o recibo registra `qwen4-35b-a3b/v2` de forma consistente com `conversao-qwen4.estado.json` (ou, sem recibo,
            o cabeçalho do shard da camada 0 já declara `BF16`).
    @llmdoc Usa apenas biblioteca padrão (`json` + `struct`) para que `napkin pull` detecte pastas `v1` em MXFP4 antes de
            importar o NumPy, inclusive após migração ou reparo interrompido antes da gravação final do recibo. A migração
            no lugar (`atualizar_shared_expert_bf16`) atualiza os 120 tensores `shared_expert` para BF16 e preserva os
            shards locais `fp8_ngram` da `v1` sem rebaixar ~38 GiB (registrando `preservou_tabela_ngram_v1: true` no recibo).
    """
    caminho_indice = pasta / "model.safetensors.index.json"
    try:
        indice = json.loads(caminho_indice.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    mapa = indice.get("weight_map") if isinstance(indice, dict) else None
    if not isinstance(mapa, dict):
        return False
    if any(
        ".shared_expert." in nome and nome.endswith(".weight_scale")
        for nome in mapa
        if isinstance(nome, str)
    ):
        return False
    recibo = ler_recibo(pasta)
    if (recibo.get("identidade") or {}).get("versao") == VERSAO_CONVERSOR_ATUAL:
        caminho_estado = pasta / NOME_ESTADO
        if caminho_estado.is_file():
            try:
                estado = json.loads(caminho_estado.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                estado = None
            if isinstance(estado, dict) and (estado.get("identidade") or {}).get("versao") == VERSAO_CONVERSOR_ATUAL:
                marca_est = bool(estado.get("preservou_tabela_ngram_v1"))
                marca_rec = bool((recibo.get("shared_expert_bf16") or {}).get("preservou_tabela_ngram_v1"))
                txt_rec = str((recibo.get("receita") or {}).get("tabela_ngram") or "")
                txt_est = str(estado.get("receita_tabela_ngram") or "")
                if marca_est != marca_rec:
                    return False
                if marca_est:
                    if "direct FP32->FP8" in txt_rec or MARCADOR_PROVENIENCIA_NGRAM_DESCONHECIDA in txt_rec:
                        return False
                else:
                    est_desc = MARCADOR_PROVENIENCIA_NGRAM_DESCONHECIDA in txt_est
                    rec_desc = MARCADOR_PROVENIENCIA_NGRAM_DESCONHECIDA in txt_rec
                    if est_desc != rec_desc:
                        return False
                    if not rec_desc and "direct FP32->FP8" not in txt_rec:
                        return False
        return True
    if recibo:
        return False
    return _cabecalho_shared_ja_bf16(pasta, mapa)


def apenas_recibo_v2_pendente(pasta: Path) -> bool:
    """Diz se os shards e o índice já estão em `v2` (`BF16`) e falta apenas sincronizar `conversao-qwen4.json` (0 GB).

    @param pasta Pasta dos pesos convertidos (`<raiz>/qwen4-35b-a3b`).
    @return bool Verdadeiro quando não há `.shared_expert.*_proj.weight_scale` no índice, o shard já é `BF16`, e apenas
            o recibo está desatualizado ou inconsistente com `conversao-qwen4.estado.json`.
    """
    if shared_expert_bf16_atualizado(pasta):
        return False
    try:
        indice = json.loads((pasta / "model.safetensors.index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    mapa = indice.get("weight_map") if isinstance(indice, dict) else None
    if not isinstance(mapa, dict):
        return False
    if any(
        isinstance(nome, str) and ".shared_expert." in nome and nome.endswith(".weight_scale")
        for nome in mapa
    ):
        return False
    return _cabecalho_shared_ja_bf16(pasta, mapa)


def registrar_mtp(pasta: Path, *, repositorio: str, revisao: str) -> None:
    """Registra no recibo o MTP que acabou de ser gravado na pasta.

    @param pasta Pasta dos pesos convertidos.
    @param repositorio Repositório de origem do MTP.
    @param revisao Commit SHA de 40 hex.
    @return None
    @llmdoc Troca atômica do arquivo; o resto do recibo fica como está.
    """
    recibo = ler_recibo(pasta)
    recibo["mtp"] = {"repositorio": repositorio, "revisao": revisao}
    _gravar_recibo(pasta, recibo)


def esquecer_mtp(pasta: Path) -> None:
    """Tira do recibo o registro do MTP, antes de uma gravação que pode mudá-lo.

    @param pasta Pasta dos pesos convertidos.
    @return None
    @llmdoc Se a gravação parar no meio, a pasta conta como desatualizada e o próximo `napkin pull` troca o MTP de novo.
    """
    recibo = ler_recibo(pasta)
    if recibo.pop("mtp", None) is not None:
        _gravar_recibo(pasta, recibo)


def _gravar_recibo(pasta: Path, recibo: dict) -> None:
    """Grava o recibo com troca atômica do arquivo.

    @param pasta Pasta dos pesos convertidos.
    @param recibo Conteúdo inteiro.
    @return None
    @llmdoc Uma queda no meio deixa o recibo anterior.
    """
    provisorio = (pasta / NOME_RECIBO).with_suffix(".tmp")
    provisorio.write_text(json.dumps(recibo, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(provisorio, pasta / NOME_RECIBO)
