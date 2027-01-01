"""Integração completa do NAPKIN com o Lemonade SDK (`lemonade-sdk/lemonade`).

Responsabilidades:
- traduzir identificadores e apelidos do catálogo Lemonade (`Qwen4-35B-A3B-NAPKIN`, `user.NAPKIN-Qwen4-35B-A3B`,
  checkpoints Hugging Face, etc.) para os identificadores canônicos do catálogo e do roteador multi-modelo do NAPKIN;
- montar o relatório JSON determinístico de prontidão da máquina (`napkin doctor --json`) consumido pelo
  `BackendManager` / `NapkinServer` do Lemonade para validar o Modo de Memória Unificado (`2 GB <= UMA <= 4 GB` +
  `90%` WDDM/GTT), ROCm, NPU XDNA 2 e modelos prontos;
- gerar o manifesto dos 4 modelos híbridos GPU+NPU (`gfx1150`/`gfx1151`/`gfx1152` + `XDNA 2`) no esquema exato de
  `server_models.json` e `user_models.json` do Lemonade (`napkin lemonade models-json`);
- mesclar com segurança e escrita atômica as entradas `NAPKIN-*` (`user.NAPKIN-*`) em
  `~/.config/lemonade/user_models.json` preservando todos os modelos existentes do usuário
  (`napkin lemonade install-user-models`);
- inspecionar a prontidão combinada do NAPKIN e da instalação local opcional do `lemond` / `lemonade-server`
  (`napkin lemonade status`);
- garantir o download não-interativo de pesos e pacotes de motor ausentes quando `napkin serve --lemonade --auto-pull`
  é acionado na primeira carga de um modelo pelo Lemonade.

@package napkin.lemonade
@llmdoc Identificadores internos e documentação em português; textos exibidos na CLI e chaves JSON de protocolo externo
        em inglês (`en-US`). Todas as dependências de IO, rede e sistema são injetáveis para testes determinísticos em
        CPU pura.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Callable, Sequence

from . import memoria_unificada
from . import pacote as modulo_pacote
from . import residente as modulo_residente
from . import variantes

RECEITA_LEMONADE = "napkin"
"""Identificador da recipe do NAPKIN no `server_models.json` e `user_models.json` do Lemonade."""

VARIAVEL_CACHE_LEMONADE = "LEMONADE_CACHE_DIR"
"""Variável de ambiente opcional que sobrescreve o diretório de cache `~/.cache/lemonade`, onde as versões antigas do
Lemonade guardavam `user_models.json`."""

NOME_ARQUIVO_USER_MODELS = "user_models.json"
"""Nome do registro local de modelos customizados do usuário no diretório de configuração do Lemonade."""


@dataclass(frozen=True)
class EspecificacaoModeloLemonade:
    """Mapeamento entre um modelo de produção do NAPKIN e suas entradas de catálogo no Lemonade.

    @llmdoc `id_servidor_lemonade` é a chave em `src/cpp/resources/server_models.json`; `chave_modelo_usuario` é a chave
            gravada em `~/.config/lemonade/user_models.json` (sem o prefixo `user.`, que o `ModelManager` do `lemond`
            adiciona automaticamente ao expor `user.NAPKIN-*` na CLI e na API).
    """

    modelo_id: str
    id_servidor_lemonade: str
    chave_modelo_usuario: str
    apelidos_extras: tuple[str, ...] = ()


ESPECIFICACOES_MODELOS_LEMONADE: tuple[EspecificacaoModeloLemonade, ...] = (
    EspecificacaoModeloLemonade(
        modelo_id="qwen4-35b-a3b",
        id_servidor_lemonade="Qwen4-35B-A3B-NAPKIN",
        chave_modelo_usuario="NAPKIN-Qwen4-35B-A3B",
        apelidos_extras=("qwen4-napkin", "napkin-qwen4"),
    ),
    EspecificacaoModeloLemonade(
        modelo_id="qwen3.8-flash-next",
        id_servidor_lemonade="Qwen3.8-Flash-Next-NAPKIN",
        chave_modelo_usuario="NAPKIN-Qwen3.8-Flash-Next",
        apelidos_extras=("flash-next-napkin", "napkin-flash-next"),
    ),
    EspecificacaoModeloLemonade(
        modelo_id="mistral-5-nano",
        id_servidor_lemonade="Mistral-5-Nano-NAPKIN",
        chave_modelo_usuario="NAPKIN-Mistral-5-Nano",
        apelidos_extras=("nemochonk-napkin", "napkin-mistral-5-nano", "napkin-nemochonk"),
    ),
    EspecificacaoModeloLemonade(
        modelo_id="muse-glimmer-1.5",
        id_servidor_lemonade="Muse-Glimmer-1.5-30B-INT4-NAPKIN",
        chave_modelo_usuario="NAPKIN-Muse-Glimmer-1.5-30B-INT4",
        apelidos_extras=(
            "muse-glimmer-1.5-30b-napkin",
            "muse-glimmer-1.5-napkin",
            "napkin-muse-glimmer-1.5-30b",
            "napkin-muse-glimmer-1.5",
        ),
    ),
)
"""Os 4 modelos híbridos GPU+NPU (`gfx1150`/`gfx1151`/`gfx1152` + `XDNA 2`) exportados para o Lemonade."""

_PADRAO_UMA_MENSAGEM = re.compile(r"\bUMA\s+(\d+(?:\.\d+)?)\s*GB\b", re.IGNORECASE)


def apelidos_lemonade_por_familia(modelo_id: str) -> tuple[str, ...]:
    """Devolve todos os apelidos Lemonade (em minúsculas) associados a uma família de modelo do NAPKIN.

    @param modelo_id Identificador da família no catálogo NAPKIN (ex.: `'qwen4-35b-a3b'`).
    @return tuple[str, ...] Apelidos em minúsculas aceitos pelo roteador HTTP e pela CLI.
    @llmdoc Inclui as formas de `server_models.json`, `user_models.json` (com e sem prefixo `user.`) e o repositório
            Hugging Face do catálogo, permitindo que requisições proxied pelo `lemond` resolvam direto para o motor.
    """
    from . import cli

    alvo = str(modelo_id or "").strip().lower()
    if not alvo:
        return ()
    acumulados: list[str] = []
    for espec in ESPECIFICACOES_MODELOS_LEMONADE:
        if espec.modelo_id == alvo:
            srv = espec.id_servidor_lemonade.lower()
            usr = espec.chave_modelo_usuario.lower()
            acumulados.extend((srv, f"user.{srv}", usr, f"user.{usr}", *espec.apelidos_extras))
            acumulados.extend(f"user.{ap}" for ap in espec.apelidos_extras)
    for entrada_cat in cli.todos_modelos():
        if str(entrada_cat.get("id") or "").lower() == alvo:
            api_low = str(entrada_cat.get("api_id") or entrada_cat["id"]).lower()
            acumulados.extend((
                f"{api_low}-napkin",
                f"user.{api_low}-napkin",
                f"napkin-{api_low}",
                f"user.napkin-{api_low}",
            ))
            hf = str(entrada_cat.get("huggingface") or "").strip().lower()
            if hf:
                acumulados.append(hf)
            oficial_hf = str((entrada_cat.get("official") or {}).get("huggingface") or "").strip().lower()
            if oficial_hf:
                acumulados.append(oficial_hf)
    return tuple(dict.fromkeys(a for a in acumulados if a))


def traduzir_identificador_lemonade(identificador: str) -> str | None:
    """Traduz um nome de modelo do Lemonade (ou checkpoint Hugging Face) para um identificador aceito pelo NAPKIN.

    @param identificador Nome recebido na CLI ou API (ex.: `'Qwen4-35B-A3B-NAPKIN'` ou `'user.NAPKIN-Qwen4-35B-A3B'`).
    @return str | None Identificador canônico do NAPKIN (`modelo_id` ou `<api_id>-fast`), ou `None` se desconhecido.
    @llmdoc Preserva o sufixo explícito `-fast` quando fornecido (ex.: `'Qwen4-35B-A3B-NAPKIN-fast'` vira
            `'Qwen4-35B-A3B-fast'`) e suporta também variantes importadas com `napkin import` registradas no Lemonade
            com prefixo `user.` / `NAPKIN-` ou sufixo `-NAPKIN`.
    """
    from . import cli
    from .server import catalogo_modelos

    bruto = str(identificador or "").strip()
    if not bruto:
        return None
    chave = bruto.lower()
    pediu_fast = False
    if chave.endswith("-fast"):
        pediu_fast = True
        chave = chave[:-5].strip()
    if chave.startswith("user."):
        chave_sem_user = chave[5:].strip()
    else:
        chave_sem_user = chave

    modelos_cat = cli.todos_modelos()
    por_id = {str(m["id"]).lower(): m for m in modelos_cat}

    def _formatar_retorno(mod: dict[str, Any]) -> str:
        if pediu_fast:
            api_base = str(mod.get("api_id") or mod["id"])
            return api_base if api_base.lower().endswith("-fast") else f"{api_base}-fast"
        return str(mod["id"])

    for espec in ESPECIFICACOES_MODELOS_LEMONADE:
        candidatos = {
            espec.id_servidor_lemonade.lower(),
            espec.chave_modelo_usuario.lower(),
            *(ap.lower() for ap in espec.apelidos_extras),
        }
        if chave in candidatos or chave_sem_user in candidatos:
            mod = por_id.get(espec.modelo_id)
            return _formatar_retorno(mod) if mod is not None else espec.modelo_id

    for mod in modelos_cat:
        hf = str(mod.get("huggingface") or "").strip().lower()
        oficial_hf = str((mod.get("official") or {}).get("huggingface") or "").strip().lower()
        if (hf and chave_sem_user == hf) or (oficial_hf and chave_sem_user == oficial_hf):
            return _formatar_retorno(mod)

    nucleo = chave_sem_user
    alterou = (nucleo != bruto.lower())
    if nucleo.endswith("-napkin"):
        nucleo = nucleo[:-7].strip()
        alterou = True
    if nucleo.startswith("napkin-"):
        nucleo = nucleo[7:].strip()
        alterou = True
    if not alterou or not nucleo:
        return None

    if nucleo in por_id:
        return _formatar_retorno(por_id[nucleo])
    entrada_srv = catalogo_modelos.resolver_entrada_catalogo(nucleo)
    if entrada_srv is not None:
        familia = str(entrada_srv["family"])
        mod = por_id.get(familia.lower())
        if mod is not None:
            return _formatar_retorno(mod)
        return f"{entrada_srv['id']}-fast" if (pediu_fast and not entrada_srv["id"].endswith("-fast")) else entrada_srv["id"]
    return None


def _plataforma_atual_fallback() -> str:
    """Identifica o rótulo de plataforma (`'windows'`, `'wsl2'` ou `'linux'`) quando a telemetria completa falha.

    @return str Nome curto determinístico da plataforma.
    @llmdoc Mantém a mesma convenção de `DiagnosticoMemoriaUnificada.plataforma`.
    """
    from . import cli

    if cli.eh_windows():
        return "windows"
    if cli.gpu_do_windows():
        return "wsl2"
    if sys.platform.startswith("linux"):
        return "linux"
    return sys.platform


def _modelo_pronto_para_servir(
    modelo: dict[str, Any],
    raiz_pesos: Path,
    pasta_kernels: Path,
) -> bool:
    """Verifica se um modelo tem pesos íntegros e pacote/binários de motor prontos para `napkin serve`.

    @param modelo Entrada de `cli.todos_modelos()`.
    @param raiz_pesos Diretório raiz dos pesos (`weights/`).
    @param pasta_kernels Diretório raiz dos pacotes de motor (`kernels/`).
    @return bool Verdadeiro quando pesos e pacote do motor estão completos em disco.
    @llmdoc Não carrega pesos nem toca GPU; executa apenas validações estruturais rápidas de cabeçalhos e presença de
            artefatos do molde.
    """
    from . import cli

    pasta_pesos = raiz_pesos / str(modelo["id"])
    if not cli.pesos_prontos(pasta_pesos, modelo):
        return False
    motor_id = variantes.id_motor(modelo)
    pasta_pacote = pasta_kernels / motor_id
    if not (pasta_pacote / cli.NOME_DLL_MOTOR).is_file():
        return False
    if not (pasta_pacote / cli.NOME_EXECUTAVEL_RESIDENTE).is_file():
        return False
    try:
        molde = modulo_pacote.molde_do_modelo(modelo)
        faltas = modulo_pacote.conferir_pacote(molde, pasta_pacote, pasta_pesos=pasta_pesos)
    except SystemExit:
        return False
    return not faltas


def montar_relatorio_doctor_json(
    resultados: Sequence[Any],
    *,
    weights_root: Path | None = None,
    pasta_kernels: Path | None = None,
    avaliador_memoria_unificada: Callable[[], memoria_unificada.DiagnosticoMemoriaUnificada] | None = None,
) -> dict[str, Any]:
    """Constrói o objeto JSON determinístico de `napkin doctor --json` a partir dos resultados das conferências.

    @param resultados Lista de objetos `cli.Resultado` produzida pelas conferências do `doctor`.
    @param weights_root Raiz de pesos opcional informada em `--weights-root`.
    @param pasta_kernels Raiz de pacotes do motor (padrão `cli.PASTA_KERNELS_PADRAO`).
    @param avaliador_memoria_unificada Callback opcional para injeção em testes (padrão `avaliar_modo_memoria_unificada`).
    @return dict[str, Any] Dicionário pronto para serialização JSON em `en-US`.
    @llmdoc Emite as chaves contratuais `ok`, `platform`, `unified_memory_ok`, `uma_gib`, `rocm_ok`, `npu_ok`,
            `models_ready` e `remediation` (além de `ram_gib`, `unified_pool_gib`, `weights_ready` e `checks`).
    """
    from . import cli

    por_nome = {str(r.nome): r for r in resultados}
    avaliar = avaliador_memoria_unificada or memoria_unificada.avaliar_modo_memoria_unificada
    diag_unif: memoria_unificada.DiagnosticoMemoriaUnificada | None = None
    try:
        diag_unif = avaliar()
    except (RuntimeError, ValueError, KeyError, OSError, SystemExit):
        diag_unif = None

    res_mem = por_nome.get("Memory")
    res_gpu = por_nome.get("GPU")
    res_rocm = por_nome.get("Python/ROCm")
    res_npu = por_nome.get("NPU")

    plataforma = diag_unif.plataforma if diag_unif is not None else _plataforma_atual_fallback()
    uma_gib = round(float(diag_unif.uma_dedicada_gb), 2) if diag_unif is not None else 0.0
    ram_gib = round(float(diag_unif.ram_fisica_gb), 2) if diag_unif is not None else 0.0
    pool_gib = round(float(diag_unif.orcamento_unificado_gb), 2) if diag_unif is not None else 0.0

    if res_mem is not None and uma_gib == 0.0:
        casamento_uma = _PADRAO_UMA_MENSAGEM.search(str(res_mem.mensagem or ""))
        if casamento_uma is not None:
            uma_gib = round(float(casamento_uma.group(1)), 2)

    if res_mem is not None and res_mem.estado == "fail":
        memoria_unificada_ok = False
    elif diag_unif is not None and avaliador_memoria_unificada is not None:
        memoria_unificada_ok = bool(diag_unif.ativo)
    elif res_mem is not None and "Unified Host Mode" in str(res_mem.mensagem or "") and "[reboot pending]" not in str(res_mem.mensagem or ""):
        memoria_unificada_ok = True
    elif diag_unif is not None:
        memoria_unificada_ok = bool(diag_unif.ativo)
    else:
        memoria_unificada_ok = bool(res_mem is not None and res_mem.estado == "ok")

    rocm_ok = bool(
        (res_gpu is not None and res_gpu.estado != "fail")
        and (res_rocm is not None and res_rocm.estado != "fail")
    )
    msg_npu = str(res_npu.mensagem or "").lower() if res_npu is not None else ""
    npu_ok = bool(
        res_npu is not None
        and (
            res_npu.estado == "ok"
            or (
                res_npu.estado == "warn"
                and "auto-disabled" not in msg_npu
                and "batches fail" not in msg_npu
                and "disabled/absent" not in msg_npu
                and "unavailable" not in msg_npu
            )
        )
    )

    raiz_pesos: Path | None
    try:
        raiz_pesos = weights_root if weights_root is not None else cli.pasta_pesos_raiz()
    except SystemExit:
        raiz_pesos = None
    raiz_kernels = pasta_kernels if pasta_kernels is not None else cli.PASTA_KERNELS_PADRAO

    modelos_prontos: list[str] = []
    pesos_baixados: list[str] = []
    if raiz_pesos is not None:
        habilitar_exp = os.environ.get("NAPKIN_ENABLE_EXPERIMENTAL") == "1"
        for mod in cli.todos_modelos():
            if not habilitar_exp and not mod.get("base") and mod.get("status") != "production":
                continue
            if cli.pesos_prontos(raiz_pesos / str(mod["id"]), mod):
                pesos_baixados.append(str(mod["id"]))
                if _modelo_pronto_para_servir(mod, raiz_pesos, raiz_kernels):
                    modelos_prontos.append(str(mod["id"]))

    correcoes: list[str] = []
    if not memoria_unificada_ok and diag_unif is not None and diag_unif.correcao:
        correcoes.append(diag_unif.correcao)
    for item in resultados:
        if item.estado == "fail":
            texto_corr = str(item.correcao or item.mensagem or "").strip()
            if texto_corr and texto_corr not in correcoes:
                correcoes.append(texto_corr)

    ok_geral = bool(not any(r.estado == "fail" for r in resultados) and memoria_unificada_ok)
    return {
        "ok": ok_geral,
        "platform": plataforma,
        "unified_memory_ok": memoria_unificada_ok,
        "uma_gib": uma_gib,
        "ram_gib": ram_gib,
        "unified_pool_gib": pool_gib,
        "rocm_ok": rocm_ok,
        "npu_ok": npu_ok,
        "models_ready": modelos_prontos,
        "weights_ready": pesos_baixados,
        "remediation": " ".join(correcoes),
        "checks": [
            {
                "name": str(r.nome),
                "status": str(r.estado),
                "message": str(r.mensagem),
                "remediation": str(r.correcao or ""),
            }
            for r in resultados
        ],
    }


def _rotulos_capacidades_modelo(modelo_catalogo: dict[str, Any], molde: dict[str, Any]) -> list[str]:
    """Deriva a lista de `labels` do Lemonade a partir das capacidades reais declaradas no catálogo e no molde.

    @param modelo_catalogo Entrada do modelo em `models/catalog.json`.
    @param molde Molde `models/engines/<id>.json` do modelo.
    @return list[str] Lista ordenada de labels compatíveis com `server_models.json` do Lemonade.
    @llmdoc `chat` é o modo de serviço, que o registro do Lemonade exige em cada modelo. Os 4 motores de produção têm
            torre visual (`vision`), níveis de raciocínio (`reasoning`) e chamadas de ferramentas validadas por schema
            (`tool-calling`).
    """
    rotulos: list[str] = []
    if modelo_catalogo.get("status") == "production":
        rotulos.append("hot")
    rotulos.append("chat")
    if molde.get("visao"):
        rotulos.append("vision")
    rotulos.extend(("reasoning", "tool-calling"))
    return rotulos


def gerar_manifesto_modelos_lemonade(
    *,
    para_user_models: bool = False,
    somente_prontos: bool = False,
) -> dict[str, dict[str, Any]]:
    """Gera o dicionário de modelos híbridos do NAPKIN no esquema de `server_models.json` / `user_models.json`.

    @param para_user_models Quando verdadeiro, usa chaves `NAPKIN-*` (expostas pelo Lemonade como `user.NAPKIN-*`);
           quando falso, usa os identificadores `*-NAPKIN` de `server_models.json`.
    @param somente_prontos Quando verdadeiro, deixa só os modelos com pesos e motor completos no disco.
    @return dict[str, dict[str, Any]] Mapa ordenado `nome_modelo -> {checkpoint, recipe, suggested, labels, size, min_resident_gb}`.
    @throws ValueError Se algum dos 4 modelos esperados estiver ausente de `models/catalog.json`.
    @llmdoc Sem `min_resident_gb`, o Lemonade compara o tamanho em disco com a memória e esconde o Flash Next, cuja
            tabela de n-gramas fica no disco. Lê checkpoints e tamanhos diretamente de `models/catalog.json` e capacidades de `models/engines/<id>.json`
            para manter fonte única de verdade.
    """
    from . import cli

    catalogo_por_id = {str(m["id"]): m for m in cli.carregar_catalogo()}
    manifesto: dict[str, dict[str, Any]] = {}
    for espec in ESPECIFICACOES_MODELOS_LEMONADE:
        modelo_cat = catalogo_por_id.get(espec.modelo_id)
        if modelo_cat is None:
            raise ValueError(f"missing production model {espec.modelo_id!r} in {cli.CATALOGO}")
        if somente_prontos and not _modelo_pronto_para_servir(
            modelo_cat, cli.pasta_pesos_raiz(), cli.PASTA_KERNELS_PADRAO
        ):
            continue
        molde = modulo_pacote.carregar_molde(espec.modelo_id)
        chave = espec.chave_modelo_usuario if para_user_models else espec.id_servidor_lemonade
        manifesto[chave] = {
            "checkpoint": str(modelo_cat["huggingface"]),
            "recipe": RECEITA_LEMONADE,
            "suggested": True,
            "labels": _rotulos_capacidades_modelo(modelo_cat, molde),
            "size": float(modelo_cat["disk_gb"]),
            "min_resident_gb": float(modelo_cat["memory"]["gpu_allocatable_gb"]),
        }
    return manifesto


def resolver_arquivo_user_models(caminho_cache: Path | None = None) -> Path:
    """Resolve o caminho do arquivo `user_models.json` do Lemonade.

    @param caminho_cache Caminho opcional informado em `--lemonade-cache` (diretório de cache ou caminho `.json` direto).
    @return Path Caminho absoluto para `user_models.json`.
    @llmdoc Sem `--lemonade-cache`, usa o diretório de configuração do `lemond` (`$XDG_CONFIG_HOME/lemonade` fora do
            Windows, ou `~/.config/lemonade`). O registro antigo, no cache, só é usado enquanto o novo não existe: o
            `lemond` o migra ao subir, e criar o novo antes disso esconderia os modelos que o usuário já tinha.
    """
    if caminho_cache is not None:
        alvo = Path(caminho_cache).expanduser()
        if alvo.name == NOME_ARQUIVO_USER_MODELS or alvo.suffix.lower() == ".json":
            return alvo.resolve()
        return (alvo / NOME_ARQUIVO_USER_MODELS).resolve()
    xdg = "" if os.name == "nt" else os.environ.get("XDG_CONFIG_HOME", "")
    atual = (Path(xdg) if xdg else Path.home() / ".config") / "lemonade" / NOME_ARQUIVO_USER_MODELS
    cache = os.environ.get(VARIAVEL_CACHE_LEMONADE, "").strip()
    antigo = (Path(cache).expanduser() if cache else Path.home() / ".cache" / "lemonade") / NOME_ARQUIVO_USER_MODELS
    return (antigo if antigo.is_file() and not atual.exists() else atual).resolve()


def instalar_modelos_usuario_lemonade(caminho_cache: Path | None = None) -> tuple[Path, list[str]]:
    """Mescla com segurança as entradas `NAPKIN-*` em `user_models.json`, preservando modelos existentes do usuário.

    @param caminho_cache Diretório de cache do Lemonade (ou caminho direto de `user_models.json`), ou `None` para padrão.
    @return tuple[Path, list[str]] `(caminho_gravado, lista_de_ids_publicos_user_ponto_napkin)`.
    @throws SystemExit Se `user_models.json` já existir e não for um objeto JSON válido (nunca sobrescreve arquivo corrompido).
    @llmdoc No `user_models.json` do Lemonade as chaves ficam sem o prefixo `user.` (`NAPKIN-*`), pois o `ModelManager`
            adiciona `user.` ao expor os modelos (`user.NAPKIN-*`). Remove apenas eventual chave antiga `user.NAPKIN-*`
            da própria recipe `napkin` para evitar duplicação `user.user.NAPKIN-*`.
    """
    arquivo = resolver_arquivo_user_models(caminho_cache)
    existentes: dict[str, Any] = {}
    if arquivo.exists():
        if not arquivo.is_file():
            raise SystemExit(f"{arquivo} exists and is not a regular JSON file")
        try:
            decodificado = json.loads(arquivo.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as erro:
            raise SystemExit(f"could not read existing Lemonade user models file {arquivo}: {erro}") from None
        if not isinstance(decodificado, dict):
            raise SystemExit(f"{arquivo} must contain a JSON object at top level")
        existentes = dict(decodificado)

    entradas_napkin = gerar_manifesto_modelos_lemonade(para_user_models=True)
    for chave_usuario, definicao in entradas_napkin.items():
        chave_prefixada_antiga = f"user.{chave_usuario}"
        antiga = existentes.get(chave_prefixada_antiga)
        if isinstance(antiga, dict) and antiga.get("recipe") == RECEITA_LEMONADE:
            existentes.pop(chave_prefixada_antiga, None)
        existentes[chave_usuario] = definicao

    modulo_residente.gravar_texto_atomico(
        arquivo,
        json.dumps(existentes, indent=2, ensure_ascii=False) + "\n",
    )
    ids_publicos = [f"user.{chave}" for chave in entradas_napkin]
    return arquivo, ids_publicos


def detectar_instalacao_lemonade(
    *,
    caminho_cache: Path | None = None,
    buscador_executavel: Callable[[str], str | None] | None = None,
) -> dict[str, Any]:
    """Inspeciona a presença opcional de `lemond` / `lemonade-server` e os modelos `user.NAPKIN-*` registrados.

    @param caminho_cache Caminho opcional do cache do Lemonade.
    @param buscador_executavel Função `which` injetável para testes (padrão `shutil.which`).
    @return dict[str, Any] Estado da instalação local do Lemonade em chaves `en-US`.
    @llmdoc A ausência do Lemonade na máquina não é erro: clientes podem consultar este status antes de instalar o
            Lemonade SDK.
    """
    procurar = buscador_executavel or shutil.which
    caminho_lemond = procurar("lemond")
    caminho_cli = procurar("lemonade-server") or procurar("lemonade")
    arquivo_user = resolver_arquivo_user_models(caminho_cache)
    registrados: list[str] = []
    if arquivo_user.is_file():
        try:
            dados = json.loads(arquivo_user.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            dados = None
        if isinstance(dados, dict):
            for chave, valor in dados.items():
                if isinstance(valor, dict) and valor.get("recipe") == RECEITA_LEMONADE:
                    nome_limpo = chave[5:] if chave.startswith("user.") else chave
                    registrados.append(f"user.{nome_limpo}")
    return {
        "lemonade_detected": bool(caminho_lemond or caminho_cli),
        "lemond_path": caminho_lemond,
        "lemonade_cli_path": caminho_cli,
        "lemonade_cache_dir": str(arquivo_user.parent),
        "user_models_file": str(arquivo_user),
        "registered_user_models": registrados,
        "supported_models": [e.id_servidor_lemonade for e in ESPECIFICACOES_MODELOS_LEMONADE],
    }


def garantir_modelos_auto_pull(
    modelos: Sequence[str],
    *,
    raiz_pesos: Path | None = None,
    pasta_kernels: Path | None = None,
    executor_pull: Callable[[str], int] | None = None,
    instalador_motor: Callable[[str], None] | None = None,
) -> list[str]:
    """Baixa automaticamente pesos e pacotes de motor ausentes para `napkin serve --auto-pull`.

    @param modelos Nomes ou apelidos dos modelos solicitados na linha de comando de `napkin serve`.
    @param raiz_pesos Pasta raiz de pesos opcional (padrão `cli.pasta_pesos_raiz()`).
    @param pasta_kernels Pasta raiz de motores opcional (padrão `cli.PASTA_KERNELS_PADRAO`).
    @param executor_pull Callback `(modelo_id) -> exit_code` injetável (padrão `cli.pull` não-interativo `--yes`).
    @param instalador_motor Callback `(motor_id) -> None` injetável para quando faltam apenas os binários/pacote do motor.
    @return list[str] Lista dos `modelo_id` que precisaram de download/instalação.
    @throws SystemExit Se um identificador de modelo for inválido ou o download falhar.
    @llmdoc Não rebaixa modelos cujos pesos, visão/DFlash2 obrigatórios e pacote do motor já estão íntegros em disco.
    """
    from . import cli
    from .coordenador_multimodelo import normalizar_especificacao_modelo

    pesos_dir = raiz_pesos if raiz_pesos is not None else cli.pasta_pesos_raiz()
    kernels_dir = pasta_kernels if pasta_kernels is not None else cli.PASTA_KERNELS_PADRAO

    def _pull_padrao(modelo_id_alvo: str) -> int:
        return cli.pull(
            argparse.Namespace(
                model=modelo_id_alvo,
                weights_root=raiz_pesos,
                yes=True,
                recommend_only=False,
            )
        )

    rodar_pull = executor_pull or _pull_padrao
    rodar_instalar_motor = instalador_motor or cli.instalar_motor

    acionados: list[str] = []
    vistos: set[str] = set()
    for item in modelos:
        try:
            espec = normalizar_especificacao_modelo(item)
        except ValueError as erro:
            raise SystemExit(str(erro)) from None
        if espec.modelo_id in vistos:
            continue
        vistos.add(espec.modelo_id)
        modelo_cat = cli.modelo_por_id(espec.modelo_id)
        pasta_mod_pesos = pesos_dir / str(modelo_cat["id"])

        if modelo_cat.get("base"):
            if not _modelo_pronto_para_servir(modelo_cat, pesos_dir, kernels_dir):
                rodar_instalar_motor(str(modelo_cat["base"]))
                acionados.append(str(modelo_cat["id"]))
            continue

        pesos_ok = (
            cli.pesos_prontos(pasta_mod_pesos, modelo_cat)
            and not cli._visao_pendente_no_pull(pasta_mod_pesos, modelo_cat)
            and not cli._dflash2_pendente_no_pull(pasta_mod_pesos, modelo_cat)
        )
        if not pesos_ok:
            codigo = rodar_pull(str(modelo_cat["id"]))
            if codigo not in (0, 1):
                raise SystemExit(f"automatic pull failed for {modelo_cat['id']} (exit code {codigo})")
            acionados.append(str(modelo_cat["id"]))
            continue

        if not _modelo_pronto_para_servir(modelo_cat, pesos_dir, kernels_dir):
            from . import release as modulo_release

            motor_id = variantes.id_motor(modelo_cat)
            if instalador_motor is not None:
                rodar_instalar_motor(motor_id)
            else:
                modulo_release.garantir_pacote(
                    motor_id,
                    kernels_dir / motor_id,
                    pasta_mod_pesos,
                    cli.PASTA_DADOS_DOWNLOADS / motor_id,
                )
                cli.preparar_rocm([motor_id])
            acionados.append(str(modelo_cat["id"]))
    return acionados


def contexto_oferecido(
    modelo_id: str,
    contexto: int,
    *,
    vagas: int | None,
    kv_cache: str | None,
    usar_yarn: bool,
) -> int:
    """Menor contexto medido do modelo que comporta o `ctx_size` pedido pelo Lemonade.

    @param modelo_id Id do modelo no catálogo.
    @param contexto Tokens por vaga pedidos.
    @param vagas Vagas pedidas em `--slots`, ou `None` para qualquer quantidade.
    @param kv_cache Formato do KV cache pedido, ou `None` para o padrão do modelo.
    @param usar_yarn Verdadeiro com `--yarn`.
    @return int Contexto de um perfil do modelo, ou o próprio pedido quando nenhum perfil o comporta.
    @llmdoc O Lemonade aceita qualquer `ctx_size` e o motor só tem contextos fixos. O pedido acima do maior perfil volta
            como veio, e a carga o recusa com a lista dos perfis.
    """
    from . import cli

    molde = modulo_pacote.molde_do_modelo(cli.modelo_por_id(modelo_id))
    oferecidos = modulo_pacote.combinacoes_medidas(
        molde, kv_cache=kv_cache or modulo_pacote.kv_cache_padrao(molde), incluir_yarn=usar_yarn
    )
    return min((c for v, c in oferecidos if c >= contexto and vagas in (None, v)), default=contexto)


def comando_status_lemonade(argumentos: argparse.Namespace) -> int:
    """Executa `napkin lemonade status [--json]`.

    @param argumentos Namespace do argparse (`json`, `lemonade_cache`, `weights_root`).
    @return int `0` quando o NAPKIN está pronto na máquina; `1` quando algum pré-requisito do NAPKIN falha.
    @llmdoc A ausência opcional de `lemond` / `lemonade-server` não torna o código de saída `1`.
    """
    from . import cli

    resultados = cli.executar_conferencias_doctor(
        weights_root=getattr(argumentos, "weights_root", None),
        modelo_pedido=None,
    )
    relatorio_napkin = montar_relatorio_doctor_json(
        resultados,
        weights_root=getattr(argumentos, "weights_root", None),
    )
    info_lemonade = detectar_instalacao_lemonade(
        caminho_cache=getattr(argumentos, "lemonade_cache", None),
    )
    combinado = {
        "ok": bool(relatorio_napkin["ok"]),
        "napkin": relatorio_napkin,
        **info_lemonade,
    }
    if getattr(argumentos, "json", False):
        print(json.dumps(combinado, indent=2), flush=True)
        return 0 if combinado["ok"] else 1

    estado_txt = "READY" if relatorio_napkin["ok"] else "NOT READY"
    mem_txt = (
        f"OK (UMA {relatorio_napkin['uma_gib']:.1f} GiB, pool {relatorio_napkin['unified_pool_gib']:.0f} GiB)"
        if relatorio_napkin["unified_memory_ok"]
        else "FAIL"
    )
    print(f"NAPKIN engine status: {estado_txt} ({relatorio_napkin['platform']})")
    print(f"  Unified Host Memory Mode: {mem_txt}")
    print(f"  GPU / ROCm: {'OK' if relatorio_napkin['rocm_ok'] else 'FAIL'}")
    print(f"  XDNA 2 NPU: {'OK' if relatorio_napkin['npu_ok'] else 'UNAVAILABLE (--no-npu fallback required)'}")
    prontos = ", ".join(relatorio_napkin["models_ready"]) or "none"
    print(f"  Models ready to serve: {prontos}")
    if relatorio_napkin["remediation"]:
        print(f"  Remediation: {relatorio_napkin['remediation']}")
    if info_lemonade["lemonade_detected"]:
        print(
            f"Lemonade installation: detected "
            f"(lemond={info_lemonade['lemond_path'] or 'not in PATH'}, "
            f"cli={info_lemonade['lemonade_cli_path'] or 'not in PATH'})"
        )
    else:
        print("Lemonade installation: not detected in PATH (optional)")
    reg_usr = ", ".join(info_lemonade["registered_user_models"]) or "none"
    print(f"  Registered user models ({info_lemonade['user_models_file']}): {reg_usr}", flush=True)
    return 0 if combinado["ok"] else 1


def comando_models_json_lemonade(argumentos: argparse.Namespace) -> int:
    """Executa `napkin lemonade models-json [--ready] [--output PATH]`.

    @param argumentos Namespace do argparse (`ready`, `output`).
    @return int `0`.
    @llmdoc Sem `--output`, imprime o manifesto `server_models.json` no `stdout`; com `--output`, grava atomicamente no
            caminho informado.
    """
    manifesto = gerar_manifesto_modelos_lemonade(somente_prontos=argumentos.ready)
    texto = json.dumps(manifesto, indent=2, ensure_ascii=False) + "\n"
    saida = getattr(argumentos, "output", None)
    if saida is None:
        print(texto, end="", flush=True)
        return 0
    destino = Path(saida).expanduser()
    modulo_residente.gravar_texto_atomico(destino, texto)
    print(f"Wrote {len(manifesto)} NAPKIN hybrid model entries to {destino}", flush=True)
    return 0


def comando_install_user_models_lemonade(argumentos: argparse.Namespace) -> int:
    """Executa `napkin lemonade install-user-models [--lemonade-cache PATH]`.

    @param argumentos Namespace do argparse (`lemonade_cache`).
    @return int `0`.
    @llmdoc Preserva todos os modelos existentes do usuário em `user_models.json` e imprime os identificadores
            `user.NAPKIN-*` prontos para `lemonade run`.
    """
    arquivo, ids_publicos = instalar_modelos_usuario_lemonade(getattr(argumentos, "lemonade_cache", None))
    print(f"Updated {arquivo} with {len(ids_publicos)} NAPKIN hybrid models:", flush=True)
    for ident in ids_publicos:
        print(f"  {ident}", flush=True)
    return 0


def registrar_subcomando_lemonade(subparsers: argparse._SubParsersAction) -> None:
    """Registra o subcomando `napkin lemonade` e suas ações (`status`, `models-json`, `install-user-models`).

    @param subparsers Subparsers de primeiro nível criados em `cli.montar_argumentos()`.
    @return None
    @llmdoc Mantém `allow_abbrev=False` em todos os subparsers, seguindo a política estrita da CLI pública do NAPKIN.
    """
    lem = subparsers.add_parser(
        "lemonade",
        allow_abbrev=False,
        help="Lemonade SDK integration: readiness status, server_models.json export, and user_models.json registration",
    )
    acoes = lem.add_subparsers(dest="acao_lemonade", required=True, metavar="ACTION")

    st = acoes.add_parser(
        "status",
        allow_abbrev=False,
        help="check NAPKIN + Unified Host Memory Mode readiness and optional local lemond / lemonade-server installation",
    )
    st.add_argument("--json", dest="json", action="store_true", default=False, help="print status as deterministic JSON")
    st.add_argument(
        "--weights-root",
        type=Path,
        default=None,
        help="folder that holds downloaded models (default: NAPKIN_WEIGHTS_DIR, dados/config.json weights_dir, or weights/)",
    )
    st.add_argument(
        "--lemonade-cache",
        dest="lemonade_cache",
        type=Path,
        default=None,
        metavar="PATH",
        help="folder that holds Lemonade's user_models.json, or the file itself (default: ~/.config/lemonade)",
    )
    st.set_defaults(funcao=comando_status_lemonade)

    mj = acoes.add_parser(
        "models-json",
        allow_abbrev=False,
        help="generate the Lemonade server_models.json manifest for all 4 hybrid GPU+NPU NAPKIN models",
    )
    mj.add_argument(
        "--ready",
        dest="ready",
        action="store_true",
        default=False,
        help="list only the models whose weights and engine are complete on this machine",
    )
    mj.add_argument(
        "--output",
        dest="output",
        type=Path,
        default=None,
        metavar="PATH",
        help="write the generated JSON manifest to PATH instead of stdout",
    )
    mj.set_defaults(funcao=comando_models_json_lemonade)

    iu = acoes.add_parser(
        "install-user-models",
        allow_abbrev=False,
        help="safely merge NAPKIN-* entries (exposed as user.NAPKIN-*) into ~/.config/lemonade/user_models.json",
    )
    iu.add_argument(
        "--lemonade-cache",
        dest="lemonade_cache",
        type=Path,
        default=None,
        metavar="PATH",
        help="folder that holds Lemonade's user_models.json, or the file itself (default: ~/.config/lemonade)",
    )
    iu.set_defaults(funcao=comando_install_user_models_lemonade)
