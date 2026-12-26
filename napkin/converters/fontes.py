"""Fontes do `napkin import`: de onde vêm os arquivos de um modelo, todas lidas por faixa de bytes.

Responsabilidades:
- Reconhecer o que a pessoa passou: pasta, arquivo local, repositório do Hugging Face ou do ModelScope, modelo do Ollama ou
  link direto;
- Listar os arquivos de cada fonte com tamanho e SHA-256, quando ela publica, e ler qualquer faixa deles.

@package napkin.converters.fontes
@llmdoc Uma fonte tem `rotulo` (texto que identifica a origem com a revisão), `nome` (nome do modelo), `arquivos`
        (`{caminho: Arquivo}`), `ler(caminho, inicio, tamanho)`, `ler_arquivo(caminho)` e `atuais(caminhos)`, que lista de novo
        os arquivos, para saber se mudaram durante a leitura. O token do Hugging Face só vai para o Hugging Face.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .conversor_qwen4 import Fonte, FonteHTTP, PastaLocal, token_hugging_face

RE_REPOSITORIO = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+")
RE_PARTE_GGUF = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
"""Sufixo das partes de um GGUF dividido."""
OLLAMA = "https://registry.ollama.ai/v2"
MAGICA_GGUF = b"GGUF"


@dataclass(frozen=True)
class Arquivo:
    """Arquivo de uma fonte."""

    tamanho: int
    sha256: str | None = None
    versao: str = ""
    """Data de modificação ou `ETag`, onde não há SHA-256."""

    @property
    def conteudo(self) -> str:
        """Texto que muda quando o arquivo muda, para a retomada. @return str SHA-256, ou tamanho e versão."""
        return self.sha256 or f"{self.tamanho}:{self.versao}"


class FontePasta(PastaLocal):
    """Pasta local, ou um arquivo só dela."""

    def __init__(self, caminho: Path) -> None:
        """Lista a pasta, ou o arquivo e as outras partes dele.

        @param caminho Pasta ou arquivo existente.
        @return None
        @llmdoc Os modelos do Ollama ficam em arquivos `sha256-...` sem extensão: um arquivo com a assinatura GGUF entra na
                lista como `.gguf`. Link simbólico fica com o nome dele: no cache do Hugging Face o destino é só um hash. Com
                um `.safetensors` sozinho vai o `config.json` ao lado, que descreve a quantização.
        """
        caminho = Path(os.path.abspath(caminho))
        super().__init__(caminho if caminho.is_dir() else caminho.parent)
        self.rotulo, self.nome = str(caminho), caminho.name if caminho.is_dir() else RE_PARTE_GGUF.sub("", caminho.stem)
        self._reais: dict[str, str] = {}
        if caminho.is_dir():
            achados = [p for p in caminho.rglob("*") if p.is_file() and not any(
                parte.startswith(".") for parte in p.relative_to(caminho).parts)]
        else:
            achados = [caminho.parent / nome for nome in partes_do_gguf(caminho.name)]
            if caminho.suffix == ".safetensors" and (caminho.parent / "config.json").is_file():
                achados.append(caminho.parent / "config.json")
        self.arquivos: dict[str, Arquivo] = {}
        for p in achados:
            if not p.is_file():
                raise ValueError(f"missing part of the model: {p}")
            relativo = p.relative_to(self.pasta).as_posix()
            if p.suffix == "" and p.stat().st_size > 1 << 20:
                with p.open("rb") as aberto:
                    if aberto.read(4) == MAGICA_GGUF:
                        self._reais[relativo + ".gguf"] = relativo
                        relativo += ".gguf"
            self.arquivos[relativo] = self._descrever(p)

    @staticmethod
    def _descrever(caminho: Path) -> Arquivo:
        """Tamanho e data de um arquivo. @param caminho Arquivo existente. @return Arquivo Descrição."""
        dados = caminho.stat()
        return Arquivo(dados.st_size, versao=str(dados.st_mtime_ns))

    def atuais(self, nomes) -> dict[str, Arquivo]:
        """Arquivos como estão agora no disco.

        @param nomes Caminhos relativos.
        @return dict[str, Arquivo] Os que ainda existem.
        """
        caminhos = {n: self.pasta / self._reais.get(n, n) for n in nomes}
        return {n: self._descrever(c) for n, c in caminhos.items() if c.is_file()}

    def ler(self, relativo: str, inicio: int, tamanho: int) -> bytes:
        """Lê uma faixa de um arquivo da pasta.

        @param relativo Caminho relativo. @param inicio Byte inicial. @param tamanho Bytes.
        @return bytes Dados lidos.
        """
        return super().ler(self._reais.get(relativo, relativo), inicio, tamanho)

    def ler_arquivo(self, relativo: str) -> bytes:
        """Lê um arquivo inteiro.

        @param relativo Caminho relativo.
        @return bytes Conteúdo.
        """
        return self.ler(relativo, 0, self.arquivos[relativo].tamanho)


class FonteHuggingFace(Fonte):
    """Repositório do Hugging Face numa revisão, com tamanhos e SHA-256."""

    def __init__(self, repositorio: str, revisao: str | None = None) -> None:
        """Resolve a revisão e lista os arquivos.

        @param repositorio `<dono>/<nome>`.
        @param revisao Commit, ramo ou tag; None usa o ramo principal.
        @return None
        @throws urllib.error.HTTPError Repositório inexistente ou sem acesso.
        """
        api = FonteHTTP("https://huggingface.co/api/models", token=token_hugging_face())
        info = json.loads(api._abrir(f"{api.url(repositorio)}/revision/{revisao or 'main'}?blobs=true")[2])
        super().__init__(repositorio, info["sha"])
        self.rotulo = f"https://huggingface.co/{repositorio}/tree/{info['sha']}"
        self.nome = repositorio.split("/")[1]
        self.arquivos = {s["rfilename"]: Arquivo(s.get("size") or 0, (s.get("lfs") or {}).get("sha256"))
                         for s in info["siblings"]}

    def atuais(self, nomes) -> dict[str, Arquivo]:
        """Os mesmos arquivos: a revisão é um commit. @param nomes Caminhos. @return dict[str, Arquivo] Arquivos."""
        return self.arquivos


class FonteModelScope(FonteHTTP):
    """Repositório do ModelScope no ramo principal."""

    def __init__(self, repositorio: str) -> None:
        """Lista os arquivos.

        @param repositorio `<dono>/<nome>`.
        @return None
        @throws ValueError Repositório recusado pelo ModelScope.
        """
        super().__init__(f"https://modelscope.cn/models/{repositorio}/resolve/master")
        self.repositorio = repositorio
        self.rotulo, self.nome = f"https://modelscope.cn/models/{repositorio}", repositorio.split("/")[1]
        self.arquivos = self._listar()

    def _listar(self) -> dict[str, Arquivo]:
        """Pede a lista de arquivos do ramo.

        @return dict[str, Arquivo] Arquivos.
        @throws ValueError Repositório recusado pelo ModelScope.
        """
        _, _, dados = self._abrir(f"https://modelscope.cn/api/v1/models/{self.repositorio}/repo/files?Revision=master&Recursive=true")
        resposta = json.loads(dados)
        if resposta.get("Code") != 200:
            raise ValueError(f"ModelScope refused {self.repositorio}: {resposta.get('Message')}")
        return {f["Path"]: Arquivo(f["Size"], f.get("Sha256") or None)
                for f in resposta["Data"]["Files"] if f.get("Type") != "tree"}

    def atuais(self, nomes) -> dict[str, Arquivo]:
        """Arquivos como estão agora no ramo. @param nomes Caminhos. @return dict[str, Arquivo] A lista inteira."""
        return self._listar()


class FonteOllama(FonteHTTP):
    """Modelo do registro do Ollama: o GGUF e, se houver, o da visão."""

    def __init__(self, modelo: str) -> None:
        """Lê o manifesto do modelo.

        @param modelo `<nome>[:<tag>]` ou `<dono>/<nome>[:<tag>]`.
        @return None
        @throws ValueError Manifesto sem um GGUF.
        """
        nome, _, tag = modelo.partition(":")
        caminho = nome if "/" in nome else f"library/{nome}"
        super().__init__(f"{OLLAMA}/{caminho}/blobs")
        _, _, dados = self._abrir(f"{OLLAMA}/{caminho}/manifests/{tag or 'latest'}",
                                  {"Accept": "application/vnd.docker.distribution.manifest.v2+json"})
        self._digests: dict[str, str] = {}
        self.arquivos = {}
        for camada in json.loads(dados).get("layers", ()):
            destino = {"model": "model.gguf", "projector": "mmproj.gguf"}.get(camada["mediaType"].rsplit(".", 1)[-1])
            if destino:
                self._digests[destino] = camada["digest"]
                self.arquivos[destino] = Arquivo(camada["size"], camada["digest"].removeprefix("sha256:"))
        if "model.gguf" not in self.arquivos:
            raise ValueError(f"the Ollama model {modelo} has no GGUF file")
        self.rotulo = f"ollama:{nome}:{tag or 'latest'}@{self._digests['model.gguf']}"
        self.nome = nome.split("/")[-1] + (f"-{tag}" if tag and tag != "latest" else "")

    def url(self, relativo: str) -> str:
        """URL do blob de um arquivo.

        @param relativo `model.gguf` ou `mmproj.gguf`.
        @return str URL do blob.
        """
        return f"{self.raiz}/{self._digests[relativo]}"

    def atuais(self, nomes) -> dict[str, Arquivo]:
        """Os mesmos arquivos: o endereço é o hash deles. @param nomes Caminhos. @return dict[str, Arquivo] Arquivos."""
        return self.arquivos


class FonteLink(FonteHTTP):
    """Um GGUF num endereço https, com as outras partes dele."""

    def __init__(self, url: str) -> None:
        """Descobre o tamanho de cada parte.

        @param url Endereço do `.gguf`.
        @return None
        @throws ValueError Servidor que não aceita leitura por faixa.
        """
        partes = urlsplit(url)
        pasta, _, nome = partes.path.rpartition("/")
        super().__init__(f"{partes.scheme}://{partes.netloc}{pasta}")
        self._consulta = f"?{partes.query}" if partes.query else ""
        self.rotulo, self.nome = url.split("?")[0], RE_PARTE_GGUF.sub("", unquote(nome)).removesuffix(".gguf")
        self.arquivos = self.atuais(partes_do_gguf(unquote(nome)))

    def atuais(self, nomes) -> dict[str, Arquivo]:
        """Partes como estão agora no servidor.

        @param nomes Nomes das partes.
        @return dict[str, Arquivo] Tamanho e versão de cada uma.
        @throws ValueError Servidor que não aceita leitura por faixa.
        """
        arquivos = {}
        for parte in nomes:
            try:
                _, cabecalhos, _ = self._abrir(self.url(parte), {"Range": "bytes=0-3"}, status_esperado=206, limite_bytes=4)
            except RuntimeError as erro:
                raise ValueError(f"{self.rotulo} does not support reading byte ranges, which the import needs ({erro})") from None
            minusculos = {k.lower(): v for k, v in cabecalhos.items()}
            arquivos[parte] = Arquivo(int(minusculos["content-range"].rsplit("/", 1)[1]),
                                      versao=minusculos.get("etag") or minusculos.get("last-modified") or "")
        return arquivos

    def url(self, relativo: str) -> str:
        """URL de uma parte, com a consulta do link original.

        @param relativo Nome da parte.
        @return str URL.
        """
        return super().url(relativo) + self._consulta


def partes_do_gguf(nome: str) -> list[str]:
    """Nomes de todas as partes de um GGUF.

    @param nome Nome de um arquivo, inteiro ou uma das partes `-00001-of-00003.gguf`.
    @return list[str] As partes em ordem, ou só o nome.
    """
    achado = RE_PARTE_GGUF.search(nome)
    if achado is None:
        return [nome]
    total = int(achado.group(2))
    return [f"{nome[:achado.start()]}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]


def abrir_fonte(origem: str) -> tuple[object, str | None]:
    """Abre a fonte de um texto dado pela pessoa.

    @param origem Pasta, arquivo, `<dono>/<nome>[@<revisão>]`, URL do Hugging Face ou do ModelScope, `modelscope:`,
           `ollama:` ou link `https` de um `.gguf`.
    @return tuple `(fonte, arquivo)`: `arquivo` é o GGUF que a origem já aponta, ou None.
    @throws SystemExit Origem que não existe ou não foi reconhecida, com o motivo.
    @llmdoc Caminho existente ganha de repositório de mesmo nome.
    """
    texto = origem.strip().strip('"')
    try:
        local = Path(texto).expanduser()
        if local.exists():
            fonte = FontePasta(local)
            return fonte, None if local.is_dir() else next(iter(fonte.arquivos))
        if texto.startswith("ollama:"):
            return FonteOllama(texto.removeprefix("ollama:")), "model.gguf"
        if texto.startswith("modelscope:"):
            return FonteModelScope(texto.removeprefix("modelscope:")), None
        if texto.startswith(("https://", "http://")):
            return _abrir_url(texto)
        repositorio, _, revisao = texto.removeprefix("hf:").partition("@")
        if RE_REPOSITORIO.fullmatch(repositorio):
            return FonteHuggingFace(repositorio, revisao or None), None
    except urllib.error.HTTPError as erro:
        motivo = "not found, or it needs a login" if erro.code in (401, 403, 404) else erro.reason
        dica = " (set HF_TOKEN if the model is gated)" if erro.code in (401, 403) else ""
        raise SystemExit(f"cannot open {origem}: HTTP {erro.code}, {motivo}{dica}") from None
    except (OSError, ValueError, RuntimeError) as erro:
        raise SystemExit(f"cannot open {origem}: {erro}") from None
    raise SystemExit(f"cannot open {origem}: it is not a folder or file on this machine, nor a model address. Use a path, "
                     "<owner>/<model>, a Hugging Face or ModelScope URL, modelscope:<owner>/<model>, ollama:<model> or an "
                     "https link to a .gguf file")


def _abrir_url(url: str) -> tuple[object, str | None]:
    """Abre um endereço da web.

    @param url Endereço `https`.
    @return tuple `(fonte, arquivo)`, como `abrir_fonte`.
    @throws ValueError Endereço sem `https` ou que não aponta para um modelo.
    """
    partes = urlsplit(url)
    if partes.scheme != "https":
        raise ValueError("only https links are accepted")
    caminho = [unquote(p) for p in partes.path.split("/") if p]
    servidor = (partes.hostname or "").removeprefix("www.")
    if servidor in ("huggingface.co", "hf.co") and len(caminho) >= 2:
        repositorio = "/".join(caminho[:2])
        if len(caminho) >= 4 and caminho[2] in ("tree", "blob", "resolve"):
            arquivo = "/".join(caminho[4:]) + ("/" if caminho[2] == "tree" and len(caminho) > 4 else "")
            return FonteHuggingFace(repositorio, caminho[3]), arquivo or None
        return FonteHuggingFace(repositorio), None
    if servidor in ("modelscope.cn", "modelscope.ai") and len(caminho) >= 3 and caminho[0] == "models":
        return FonteModelScope("/".join(caminho[1:3])), None
    if partes.path.lower().endswith(".gguf"):
        fonte = FonteLink(url)
        return fonte, next(iter(fonte.arquivos))
    raise ValueError("the link does not point to a model repository or to a .gguf file")
