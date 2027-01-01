"""Variantes importadas: modelos de `napkin import`, que rodam no motor de um modelo do catálogo.

Responsabilidades:
- Ler e conferir o `napkin-import.json` da pasta de pesos de uma variante, que é o registro dela;
- Listar as variantes da raiz dos pesos como entradas no formato do catálogo;
- Dizer de qual modelo do catálogo vem o motor de uma entrada;
- Gravar para o servidor as que ele pode oferecer, no arquivo que ele relê quando muda (`escrever_variantes`).

@package napkin.variantes
@llmdoc Não há lista de variantes em outro lugar: a pasta `<raiz dos pesos>/<id>` com o manifesto é a variante, e apagar a
        pasta a tira do menu, do servidor e da API.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

NOME_MANIFESTO = "napkin-import.json"
"""Manifesto gravado pelo `napkin import` na pasta de pesos da variante."""
FORMATO_MANIFESTO = "napkin-import-1"
"""Valor de `formato` do manifesto."""
SUFIXO_EM_ANDAMENTO = ".importing"
"""Sufixo da pasta de uma importação que ainda não terminou."""
VARIAVEL_CATALOGO = "NAPKIN_CATALOG_PATH"
"""Variável de ambiente com o caminho das variantes oferecidas, lida pelo servidor (`catalogo_modelos`)."""
CAMINHO_OFERECIDAS = Path(__file__).resolve().parent.parent / "dados" / "motor" / "variantes-importadas.json"
"""Variantes que o servidor oferece, regravadas pelo `napkin serve` e pelo `napkin import`."""
RE_ID = re.compile(r"(?!(con|prn|aux|nul|com\d|lpt\d)(\.|$))[a-z0-9]([a-z0-9._-]{0,78}[a-z0-9_-])?")
"""Id de uma variante: também é nome de pasta e parte do código de uma produção (`<id>:<modo>:<perfil>`). O Windows tira o ponto
final do nome de uma pasta e reserva nomes como `con`."""


def ler_manifesto(pasta: Path) -> dict | None:
    """Lê o manifesto de uma pasta de pesos.

    @param pasta Pasta de pesos.
    @return dict | None Manifesto conferido, ou None quando a pasta não é de uma variante.
    @throws ValueError Manifesto ilegível, de outro formato ou sem um campo obrigatório.
    """
    caminho = Path(pasta) / NOME_MANIFESTO
    try:
        if not caminho.is_file():
            return None
    except PermissionError:  # pasta do sistema na raiz de um disco, como `lost+found`
        return None
    try:
        dados = json.loads(caminho.read_text(encoding="utf-8"))
    except (OSError, ValueError) as erro:
        raise ValueError(f"cannot read {caminho}: {erro}") from None
    if not isinstance(dados, dict) or dados.get("formato") != FORMATO_MANIFESTO:
        raise ValueError(f"{caminho} is not a {FORMATO_MANIFESTO} manifest")
    for campo in ("id", "api_id", "base", "origem"):
        if not isinstance(dados.get(campo), str) or not dados[campo]:
            raise ValueError(f"{caminho} has no {campo!r}")
    if not RE_ID.fullmatch(dados["id"]) or dados["api_id"].lower() != dados["id"]:
        raise ValueError(f"{caminho} has an invalid id: {dados['id']!r}")
    return dados


def entrada_da_variante(manifesto: dict, base: dict) -> dict:
    """Monta a entrada de catálogo de uma variante.

    @param manifesto Manifesto de `ler_manifesto`.
    @param base Entrada do modelo do catálogo que dá o motor.
    @return dict Entrada da base com a identidade da variante e `base` com o id do modelo do catálogo.
    @throws ValueError Manifesto de outra base.
    @llmdoc Sai sem `converter`, `huggingface` e `notes`, que descrevem o download do modelo do catálogo.
    """
    if manifesto["base"] != base["id"]:
        raise ValueError(f"{manifesto['id']} was imported for {manifesto['base']}, not for {base['id']}")
    herdado = {k: v for k, v in base.items() if k not in ("converter", "huggingface", "revision", "notes")}
    return {**herdado, "id": manifesto["id"], "api_id": manifesto["api_id"], "name": manifesto["api_id"],
            "status": "imported", "base": base["id"]}


def listar_variantes(raiz: Path, catalogo: list[dict]) -> list[dict]:
    """Lista as variantes da raiz dos pesos.

    @param raiz Raiz dos pesos.
    @param catalogo Modelos do catálogo.
    @return list[dict] Entradas de `entrada_da_variante`, em ordem de id.
    @llmdoc Manifesto inválido fica de fora com o motivo no stderr, sem impedir os outros modelos. A pasta precisa ter o nome
            do id, porque o caminho dos pesos sai dele.
    """
    if not raiz.is_dir():
        return []
    bases = {m["id"]: m for m in catalogo}
    variantes = []
    for pasta in sorted(p for p in raiz.iterdir() if p.is_dir() and not p.name.endswith(SUFIXO_EM_ANDAMENTO)):
        try:
            manifesto = ler_manifesto(pasta)
            if manifesto is None:
                continue
            if manifesto["base"] not in bases:
                raise ValueError(f"unknown base model {manifesto['base']!r}")
            if manifesto["id"] != pasta.name or manifesto["id"] in bases:
                raise ValueError(f"the folder must be named after the id {manifesto['id']!r}")
            variantes.append(entrada_da_variante(manifesto, bases[manifesto["base"]]))
        except ValueError as erro:
            print(f"napkin: ignoring the imported model in {pasta}: {erro}", file=sys.stderr, flush=True)
    return variantes


def id_motor(modelo: dict) -> str:
    """Id do modelo do catálogo que dá o motor, o molde e a pasta `kernels/<id>` de uma entrada.

    @param modelo Entrada do catálogo ou de uma variante.
    @return str `base` da variante, ou o próprio id.
    """
    return modelo.get("base") or modelo["id"]


def escrever_variantes() -> Path:
    """Grava as variantes importadas que o servidor oferece, no arquivo que ele relê quando muda.

    @return Path CAMINHO_OFERECIDAS.
    @llmdoc Entra a variante com os pesos na pasta de pesos e o motor do modelo base instalado completo.
    """
    from . import cli, pacote
    raiz_pesos = cli.pasta_pesos_raiz()
    oferecidas = []
    for modelo in cli.todos_modelos():
        motor_id = id_motor(modelo)
        if (not modelo.get("base") or not (raiz_pesos / modelo["id"]).is_dir() or not pacote.caminho_molde(motor_id).is_file()
                or pacote.conferir_pacote(pacote.molde_do_modelo(modelo), cli.PASTA_KERNELS_PADRAO / motor_id)):
            continue
        oferecidas.append({"id": modelo["id"], "api_id": modelo["api_id"], "base": motor_id,
                           "pasta": str(raiz_pesos / modelo["id"])})
    pacote.gravar_json(CAMINHO_OFERECIDAS, {"variantes": oferecidas})
    return CAMINHO_OFERECIDAS
