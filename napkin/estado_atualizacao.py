"""Captura e restituição dos processos da instalação durante `napkin update`.

Responsabilidades:
- registrar de forma privada e atômica os processos residentes e servidores HTTP desta instalação (`http-*.json`,
  `serve-*.json`, `<controle>.json`);
- listar servidores HTTP ativos ou em subida para coordenar instâncias concorrentes (`servidores_http_ativos`);
- capturar, parar cooperativamente (`somente_servidor` ou parada completa) e restaurar residente e servidor HTTP
  comparando as escolhas normalizadas da CLI entre versões.

@package napkin.estado_atualizacao
@llmdoc Qualquer inconsistência de permissão, identidade de PID/FILETIME ou registro corrompido levanta
        `EstadoIndeterminado` de forma explícita, sem presumir ausência de processos.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import http.client
import json
import os
import secrets
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from . import residente

_MARCA = "NAPKIN_UPDATE_RESTORE_ID"
_LANCADOR = "NAPKIN_UPDATE_LAUNCHER"
_TOKEN = "NAPKIN_API_TOKEN"
_PYTHONPATH = "NAPKIN_UPDATE_ORIGINAL_PYTHONPATH"
_VAR = {"PATH", "LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "SYSTEMROOT",
        "HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "XDG_DATA_HOME", "XDG_RUNTIME_DIR", "TMPDIR", "TMP", "TEMP",
        "ROCM_PATH", "XILINX_XRT", "XRT_INI_PATH", "GPU_RESOURCE_CACHE_SIZE", "OMP_NUM_THREADS",
        "NAPKIN_WEIGHTS_DIR", "NAPKIN_RUNTIME_DIR", "NAPKIN_CATALOG_PATH",
        "LLM_HTTP_TOOL_POLICY", "LLM_HTTP_TOOL_RETRIES", "LLM_HTTP_TOOL_VALIDATION", "LLM_HTTP_TOOL_ERROR_POLICY"}
_PREFIXOS = ("ROCM_", "ROCR_", "HIP_", "HSA_", "AMD_", "GPU_", "RCCL_", "XRT_", "OMP_")
_PRAZO_SERVIDOR = 120


class EstadoIndeterminado(RuntimeError):
    """O atualizador não deve presumir a ausência de processos nem avançar com a troca de arquivos.

    @llmdoc Levantada sempre que a identidade ou o estado dos processos do NAPKIN não pode ser provado com segurança.
    """


def _pasta(raiz: Path) -> Path:
    """Resolve e valida o diretório privado dos registros de atualização desta instalação.

    @param raiz Raiz resolvida da instalação do NAPKIN.
    @return Path Caminho do diretório privado de registros.
    @throws EstadoIndeterminado Se o diretório não pertencer ao usuário corrente, tiver permissões abertas ou faltar `LOCALAPPDATA`.
    @llmdoc No POSIX confere `lstat()` (`0700` do mesmo `euid`); no Windows isola por hash SHA-256 sob `LOCALAPPDATA`.
    """
    if os.name != "nt":
        pasta = raiz / "dados" / "atualizacao-processos"
        try:
            info = pasta.lstat()
        except FileNotFoundError:
            return pasta
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise EstadoIndeterminado(f"The NAPKIN update directory must be private and owned by this user: {pasta}")
        return pasta
    local = os.environ.get("LOCALAPPDATA")
    if not local or not Path(local).is_absolute():
        raise EstadoIndeterminado("LOCALAPPDATA is required for private NAPKIN update records.")
    nome = hashlib.sha256(os.fsencode(os.path.normcase(str(raiz)))).hexdigest()
    return Path(local) / "NAPKIN" / "update-processes" / nome


def _escrever(caminho: Path, valor: dict) -> None:
    """Grava `valor` em JSON ASCII de forma atômica com `fsync` e `os.replace`.

    @param caminho Destino final do registro JSON.
    @param valor Dicionário serializável em JSON.
    @return None
    @throws OSError Se a escrita, sincronização ou substituição falhar.
    @llmdoc Cria o diretório pai com modo `0700` e limpa o temporário em caso de falha.
    """
    caminho.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, nome = tempfile.mkstemp(dir=caminho.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as arquivo:
            json.dump(valor, arquivo, ensure_ascii=True)
            arquivo.flush()
            os.fsync(arquivo.fileno())
        os.replace(nome, caminho)
    finally:
        Path(nome).unlink(missing_ok=True)


def _ler(caminho: Path) -> dict | None:
    """Lê um registro JSON de processo ou devolve `None` quando o arquivo não existe.

    @param caminho Caminho do arquivo JSON.
    @return dict | None Objeto lido, ou `None` se ausente.
    @throws EstadoIndeterminado Se o arquivo existir mas não puder ser lido ou não contiver um objeto JSON.
    @llmdoc Nunca mascara arquivo corrompido ou inacessível como inexistente.
    """
    try:
        dados = json.loads(caminho.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as erro:
        raise EstadoIndeterminado(f"Cannot read the NAPKIN process record {caminho}: {erro}") from erro
    if not isinstance(dados, dict):
        raise EstadoIndeterminado(f"Invalid NAPKIN process record: {caminho}")
    return dados


def gravar_estado(raiz: Path, estado: dict) -> Path:
    """Persiste a captura de forma atômica antes do primeiro encerramento.

    @param raiz Raiz da instalação.
    @param estado Plano validado de recuperação.
    @return Path Caminho de `recuperacao.json` gravado.
    @throws EstadoIndeterminado Se `estado` não passar em `_validar` ou o diretório for inseguro.
    @llmdoc Valida o esquema e o boot antes de persistir em `recuperacao.json`.
    """
    raiz = raiz.resolve()
    _validar(raiz, estado)
    caminho = _pasta(raiz) / "recuperacao.json"
    _escrever(caminho, estado)
    return caminho


def ler_estado(raiz: Path) -> dict | None:
    """Lê o plano pendente sem confundir erro de leitura com ausência do plano.

    @param raiz Raiz da instalação.
    @return dict | None Plano validado ou `None` quando não há `recuperacao.json`.
    @throws EstadoIndeterminado Se o arquivo estiver corrompido ou pertencer a outro boot/instalação.
    @llmdoc Revalida o conteúdo lido contra a instalação e o boot atuais.
    """
    raiz = raiz.resolve()
    estado = _ler(_pasta(raiz) / "recuperacao.json")
    if estado is not None:
        _validar(raiz, estado)
    return estado


def limpar_estado(raiz: Path) -> None:
    """Remove o plano quando a restauração já foi confirmada.

    @param raiz Raiz da instalação.
    @return None
    @throws EstadoIndeterminado Se o diretório de atualização for inválido.
    @llmdoc Ignora ausência do arquivo caso já tenha sido removido.
    """
    (_pasta(raiz.resolve()) / "recuperacao.json").unlink(missing_ok=True)


def _variavel_relevante(nome: str) -> bool:
    """Indica se a variável de ambiente `nome` deve ser preservada na receita de restauração.

    @param nome Nome da variável de ambiente.
    @return bool Verdadeiro para variáveis permitidas de runtime/ROCm/XRT sem segredos.
    @llmdoc Exclui variáveis com sufixos/partes de credenciais (`TOKEN`, `SECRET`, `PASS`, `KEY`, etc.).
    """
    nome = nome.upper()
    return nome in _VAR or (nome.startswith(_PREFIXOS) and not any(
        parte in nome for parte in ("TOKEN", "SECRET", "PASS", "CREDENTIAL", "AUTH", "KEY")))


def _token(raiz: Path, ambiente: dict) -> str | None:
    """Calcula o HMAC local de `NAPKIN_API_TOKEN` sem gravar o segredo em texto puro no disco.

    @param raiz Raiz da instalação.
    @param ambiente Mapeamento de variáveis de ambiente.
    @return str | None Digest hexadecimal HMAC-SHA256, ou `None` quando `NAPKIN_API_TOKEN` não está definido.
    @throws EstadoIndeterminado Se a chave local `chave-local` tiver tamanho inválido.
    @llmdoc Gera `chave-local` de 32 bytes com `os.link` atômico na primeira verificação.
    """
    valor = ambiente.get(_TOKEN)
    if valor is None:
        return None
    pasta = _pasta(raiz)
    pasta.mkdir(mode=0o700, parents=True, exist_ok=True)
    caminho = pasta / "chave-local"
    if not caminho.exists():
        fd, nome = tempfile.mkstemp(dir=pasta)
        try:
            with os.fdopen(fd, "wb") as arquivo:
                arquivo.write(secrets.token_bytes(32))
            try:
                os.link(nome, caminho)
            except FileExistsError:
                pass
        finally:
            Path(nome).unlink(missing_ok=True)
    chave = caminho.read_bytes()
    if len(chave) != 32:
        raise EstadoIndeterminado("The local NAPKIN token verification key is invalid.")
    return hmac.digest(chave, valor.encode("utf-8", "surrogatepass"), "sha256").hex()


def _identidade(pid: int) -> dict | None:
    """Obtém `{PID, criacao_FILETIME}` de um processo ativo ou `None` quando o PID não existe mais.

    @param pid Identificador inteiro positivo do processo.
    @return dict | None Identidade temporal do processo vivo, ou `None` se encerrado.
    @throws EstadoIndeterminado Se `pid` for inválido ou a consulta falhar por permissão/erro de SO.
    @llmdoc No Windows confirma ainda `WaitForSingleObject(..., 0) != WAIT_OBJECT_0` para ignorar handles zumbis.
    """
    if type(pid) is not int or pid <= 0:
        raise EstadoIndeterminado("Invalid NAPKIN process PID.")
    try:
        if os.name != "nt":
            return residente.obter_identidade_pid(pid)
        import _winapi

        tr = residente._transporte()
        handle = _winapi.OpenProcess(tr.PROCESSO_CONSULTA_LIMITADA | 0x00100000, False, pid)
        try:
            if _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_OBJECT_0:
                return None
            p, criacao = tr._identidade(handle)
            return {"PID": p, "criacao_FILETIME": criacao}
        finally:
            _winapi.CloseHandle(handle)
    except (FileNotFoundError, ProcessLookupError):
        return None
    except OSError as erro:
        if os.name == "nt" and (getattr(erro, "winerror", None) or erro.errno) == 87:
            return None
        raise EstadoIndeterminado(f"Cannot verify the identity of PID {pid}: {erro}") from erro


def _powershell(comando: str) -> str:
    """Saída de um comando do PowerShell; EstadoIndeterminado se ele falha.

    @param comando Comando PowerShell não-interativo.
    @return str Saída UTF-8 capturada.
    @throws EstadoIndeterminado Se o PowerShell falhar ou exceder o prazo de 30 s.
    @llmdoc Executa sem perfil de usuário e com `$ErrorActionPreference='Stop'`.
    """
    nome = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    try:
        return subprocess.check_output(
            [str(nome), "-NoProfile", "-NonInteractive", "-Command",
             f"$ErrorActionPreference='Stop'; [Console]::OutputEncoding=[Text.Encoding]::UTF8; {comando}"],
            stdin=subprocess.DEVNULL, encoding="utf-8", timeout=30)
    except (OSError, ValueError, subprocess.SubprocessError) as erro:
        raise EstadoIndeterminado(f"Cannot inventory NAPKIN processes: {erro}") from erro


def _vivo(identidade: dict) -> bool:
    """Diz se o processo do registro ainda é o dono do PID.

    @param identidade Par `{PID, criacao_FILETIME}` do registro.
    @return bool Falso também quando o PID passou a outro processo.
    @throws EstadoIndeterminado Não dá para saber de quem é o PID.
    @llmdoc Depois de um reinício, o PID de um registro antigo pode ser de um serviço que este usuário não pode abrir. A hora
            de criação dele vem então do CIM, que a informa sem abrir o processo, com precisão de microssegundos: a mais de
            um segundo da do registro, o processo é outro. PID que nega acesso e não está no CIM é de um processo já encerrado,
            que o Windows ainda não liberou.
    """
    pid = identidade["PID"]
    try:
        return _identidade(pid) == identidade
    except EstadoIndeterminado as erro:
        if os.name != "nt" or not isinstance(erro.__cause__, PermissionError):
            raise
        criacao = _powershell(f"$p = Get-CimInstance Win32_Process -Filter 'ProcessId={pid}'; "
                              "if ($p) { $p.CreationDate.ToFileTimeUtc() }").strip()
        if criacao and abs(int(criacao) - identidade["criacao_FILETIME"]) <= 10_000_000:
            raise
        return False


def _aguardar(predicado, prazo: float, mensagem: str):
    """Aguarda `predicado()` devolver valor verdadeiro até `prazo` segundos.

    @param predicado Função sem argumentos avaliada a cada `0,25 s`.
    @param prazo Tempo máximo de espera em segundos.
    @param mensagem Texto da exceção `EstadoIndeterminado` caso o prazo expire.
    @return object Primeiro valor verdadeiro retornado por `predicado()`.
    @throws EstadoIndeterminado Quando o prazo expira sem confirmação.
    @llmdoc Usa `time.monotonic()` para imunidade a ajustes do relógio de parede.
    """
    limite = time.monotonic() + prazo
    while True:
        resultado = predicado()
        if resultado:
            return resultado
        if time.monotonic() >= limite:
            raise EstadoIndeterminado(mensagem)
        time.sleep(0.25)


def _receita(argv: list[str], ambiente: dict) -> dict:
    """Monta a receita reproduzível de linha de comando, interpretador, diretório e variáveis relevantes.

    @param argv Argumentos do subcomando NAPKIN ou módulo servidor.
    @param ambiente Variáveis de ambiente de origem.
    @return dict Receita serializável para `_iniciar`.
    @llmdoc Filtra o ambiente por `_variavel_relevante` para não persistir credenciais.
    """
    return {"argv": argv, "cwd": str(Path.cwd()), "python": sys.executable,
            "ambiente": {k: v for k, v in ambiente.items() if _variavel_relevante(k)}}


def registrar_residente(raiz: Path, argv: list[str], modelo: dict, argumentos) -> None:
    """Registra a intenção antes da carga, sem substituir o registro de outro residente.

    @param raiz Raiz da instalação.
    @param argv Linha de comando nativa do executável `napkin-resident`.
    @param modelo Entrada do catálogo do modelo.
    @param argumentos Namespace de opções da CLI (`napkin resident`).
    @return None
    @throws EstadoIndeterminado Se o diretório de atualização for inválido.
    @llmdoc Grava `<controle>.json` pareando o canal de controle com a receita pública da CLI.
    """
    raiz = raiz.resolve()
    nativo = residente.opcoes_argv(argv)
    controle = nativo["controle"]
    opcoes = ["resident", "--model", modelo["id"], "--weights", nativo["pesos"],
              "--kernels", str(Path(argv[0]).resolve().parent)]
    comando = [str(Path(argv[0]).resolve()), *(arg for arg in argv[1:] if not arg.startswith("controle="))]
    for chave, flag in ((int(nativo.get("gdn_mxfp4", 0)), "--fast"),
                        (bool(getattr(argumentos, "no_npu", False)), "--no-npu"),
                        (bool(getattr(argumentos, "force_npu", False)), "--force-npu"),
                        (argumentos.eco_mode, "--eco-mode"),
                        (bool(getattr(argumentos, "apply_system_power", False)), "--apply-system-power"),
                        (argumentos.foreground, "--foreground")):
        if chave:
            opcoes.append(flag)
    canal = controle
    if os.name != "nt":
        from .plataforma import caminho_canal_controle

        canal = str(Path(caminho_canal_controle(controle)).absolute())
    _escrever(_pasta(raiz) / f"{controle}.json", {
        "dono": residente.obter_identidade_pid(os.getpid()), "marca": os.environ.get(_MARCA), "boot": _boot(),
        "receita": _receita(opcoes, os.environ), "modelo": modelo["id"], "controle": controle,
        "nativo": comando, "canal": canal,
    })


@contextlib.contextmanager
def anunciar_subida(raiz: Path):
    """Avisa o atualizador de que um `napkin serve` está subindo neste processo, até `registrar_servidor` o registrar.

    @param raiz Raiz da instalação.
    @return Iterator[None] Gerenciador de contexto que mantém `serve-<pid>.json` durante a subida.
    @llmdoc A carga dos pesos leva minutos, e o serviço não aparece no inventário pela linha de comando.
    """
    dono = residente.obter_identidade_pid(os.getpid())
    aviso = _pasta(raiz.resolve()) / f"serve-{dono['PID']}.json"
    _escrever(aviso, {"dono": dono, "boot": _boot()})
    try:
        yield
    finally:
        aviso.unlink(missing_ok=True)


def ambiente_servidor(raiz: Path) -> dict:
    """Marca o servidor filho com o processo do `napkin serve` que o abriu.

    @param raiz Raiz da instalação.
    @return dict Cópia do ambiente enriquecida com `NAPKIN_UPDATE_LAUNCHER`.
    @throws EstadoIndeterminado Se o diretório de atualização não puder ser usado com segurança.
    @llmdoc Grava `serve-<pid>.json` para que o filho valide a identidade do lançador em `registrar_servidor`.
    """
    raiz = raiz.resolve()
    dono = residente.obter_identidade_pid(os.getpid())
    _escrever(_pasta(raiz) / f"serve-{dono['PID']}.json", {"dono": dono, "boot": _boot()})
    return {**os.environ, _LANCADOR: json.dumps(dono)}


def _servico(carregados: list[tuple[str, list[str]]], opcoes_http: list[str]) -> dict:
    """Campos do registro que mudam com os modelos carregados no `napkin serve`.

    @param carregados `(id do catálogo, opções do serve que o recriam)` de cada modelo carregado.
    @param opcoes_http Opções HTTP da linha de comando.
    @return dict `modelo`, `receita` e `impedimento`, o motivo de o atualizador não poder recriar este serviço, ou None.
    @llmdoc Só permite restauração automática quando exatamente um modelo está carregado.
    """
    unico = carregados[0] if len(carregados) == 1 else None
    if unico is not None:
        motivo = None
    elif carregados:
        motivo = (f"{len(carregados)} models are loaded, and the updater restores one: unload the others on the dashboard "
                  "and run the update again.")
    else:
        motivo = "NAPKIN is serving with no model loaded: load one on the dashboard, or stop the server, and run it again."
    return {"modelo": unico[0] if unico else None, "impedimento": motivo,
            "receita": _receita(["serve", *(unico[1] if unico else ()), *opcoes_http], dict(os.environ))}


@contextlib.contextmanager
def registrar_servidor(raiz: Path, argv: list[str], opcoes, controlador, coordenador=None):
    """Publica a configuração efetiva e aceita apenas encerramento endereçado a esta instância.

    @param raiz Raiz da instalação.
    @param argv Opções do servidor na linha de comando; com `coordenador`, só as de HTTP.
    @param opcoes Opções lidas do servidor (`host`, `port`, `allowed_hosts`, `token_file` e, sem `coordenador`,
           `engine_config`).
    @param controlador Controlador com `endereco_atualizacao` e `encerrar_para_atualizacao`.
    @param coordenador Coordenador do `napkin serve`, cujos modelos mudam com o servidor no ar; None no servidor de um motor.
    @return Iterator[None] Contexto que mantém `http-<pid>.json` e a thread vigia de encerramento gracioso.
    @throws EstadoIndeterminado Se a identidade do lançador ou o diretório de atualização não puder ser verificado.
    @llmdoc Mantém `http-<pid>.json` sincronizado com a porta vinculada e os modelos ativos do coordenador, removendo
            os arquivos de controle ao encerrar.
    """
    raiz = raiz.resolve()
    identidade = residente.obter_identidade_pid(os.getpid())
    dono = json.loads(os.environ[_LANCADOR]) if _LANCADOR in os.environ else None
    lancador = _ler(_pasta(raiz) / f"serve-{dono['PID']}.json") if dono else None
    if dono and (not lancador or dono != lancador.get("dono") or lancador["boot"] != _boot() or not _vivo(dono)):
        raise EstadoIndeterminado("The NAPKIN HTTP launcher identity cannot be verified.")
    instancia = secrets.token_hex(16)
    pasta = _pasta(raiz)
    registro = pasta / f"http-{os.getpid()}.json"
    pedido = pasta / f"stop-{instancia}.json"
    resposta = pasta / f"refused-{instancia}.json"
    if coordenador is None:
        servico = {"modelo": None, "impedimento": None,
                   "receita": _receita([*(["serve"] if dono else ["-m", "napkin.server"]), *argv], dict(os.environ))}
    else:
        servico = _servico(coordenador.receitas(), argv)
    dados = {"identidade": identidade, "dono": dono, "instancia": instancia, "marca": os.environ.get(_MARCA),
             **servico, "token": _token(raiz, os.environ) if not opcoes.token_file else None,
             "host": opcoes.host, "porta": opcoes.port, "hosts": opcoes.allowed_hosts,
             "boot": _boot(), "vinculado": False}
    if opcoes.token_file:
        dados["arquivo_token"] = str(Path(opcoes.token_file).resolve())
    if coordenador is None and opcoes.engine_config:
        caminho = Path(opcoes.engine_config).resolve()
        dados["configuracao"] = [str(caminho), hashlib.sha256(caminho.read_bytes()).hexdigest()]
    _escrever(registro, dados)
    if coordenador is not None:
        (pasta / f"serve-{os.getpid()}.json").unlink(missing_ok=True)
    sair = threading.Event()

    def vigiar() -> None:
        """Monitora bind da porta HTTP, mudanças de modelos carregados e pedidos `stop-<instancia>.json`.

        @return None
        @llmdoc Roda em thread daemon a cada `0,25 s` até `sair` ser sinalizado ou `encerrar_para_atualizacao` aceitar.
        """
        while not sair.wait(0.25):
            try:
                if not dados["vinculado"] and (endereco := controlador.endereco_atualizacao()) is not None:
                    dados["endereco"], dados["porta_viva"] = endereco
                    dados["vinculado"] = True
                    _escrever(registro, dados)
                if coordenador is not None:
                    atual = _servico(coordenador.receitas(), argv)
                    if any(dados[chave] != valor for chave, valor in atual.items()):
                        dados.update(atual)
                        _escrever(registro, dados)
                if _ler(pedido) != {"identidade": identidade, "instancia": instancia}:
                    continue
                if controlador.encerrar_para_atualizacao():
                    return
                pedido.unlink(missing_ok=True)
                _escrever(resposta, {"error": "Model load or HTTP startup in progress."})
            except (OSError, EstadoIndeterminado) as erro:
                print(f"napkin: update shutdown request failed: {erro}", file=sys.stderr, flush=True)
                return

    vigia = threading.Thread(target=vigiar, name="napkin-update-shutdown", daemon=True)
    vigia.start()
    try:
        yield
    finally:
        sair.set()
        vigia.join()
        for caminho in (registro, pedido, resposta):
            caminho.unlink(missing_ok=True)


def servidores_http_ativos(raiz: Path, *, ignorar_pid: int | None = None) -> list[dict]:
    """Lista os servidores HTTP NAPKIN vivos ou em fase de subida nesta instalação, exceto `ignorar_pid`.

    @param raiz Raiz da instalação do NAPKIN.
    @param ignorar_pid PID do processo chamador a ignorar (padrão `os.getpid()`).
    @return list[dict] Registros ativos de `http-*.json` e `serve-*.json` pertencentes ao boot atual.
    @throws EstadoIndeterminado Se o diretório de registros for inseguro, algum JSON estiver inválido ou a identidade de
            um PID não puder ser verificada.
    @throws OSError Se a inspeção do diretório ou do identificador de boot falhar.
    @llmdoc Inspeciona `_pasta(raiz.resolve())` verificando `boot == _boot()` e `_vivo(dados["identidade"])` em
            `http-*.json` e `_vivo(dados["dono"])` em `serve-*.json`, sem mascarar falhas de leitura/permissão.
    """
    pid_ignorado = os.getpid() if ignorar_pid is None else int(ignorar_pid)
    pasta = _pasta(raiz.resolve())
    if not pasta.exists():
        return []
    boot = _boot()
    ativos: list[dict] = []
    donos_contabilizados: set[tuple[int, int]] = set()
    for arquivo in sorted(pasta.glob("http-*.json")):
        dados = _ler(arquivo)
        if dados is None:
            continue
        identidade = dados.get("identidade")
        if "boot" not in dados or not isinstance(identidade, dict):
            raise EstadoIndeterminado(f"Invalid NAPKIN HTTP process record: {arquivo}")
        if dados["boot"] != boot:
            continue
        dono = dados.get("dono")
        if identidade.get("PID") == pid_ignorado or (isinstance(dono, dict) and dono.get("PID") == pid_ignorado):
            continue
        try:
            esta_vivo = _vivo(identidade)
        except (KeyError, TypeError, ValueError) as erro:
            raise EstadoIndeterminado(f"Invalid NAPKIN HTTP process identity in {arquivo}: {erro}") from erro
        if esta_vivo:
            ativos.append(dados)
            if isinstance(dono, dict) and "PID" in dono and "criacao_FILETIME" in dono:
                donos_contabilizados.add((int(dono["PID"]), int(dono["criacao_FILETIME"])))
    for arquivo in sorted(pasta.glob("serve-*.json")):
        dados = _ler(arquivo)
        if dados is None:
            continue
        dono = dados.get("dono")
        if "boot" not in dados or not isinstance(dono, dict):
            raise EstadoIndeterminado(f"Invalid NAPKIN HTTP startup record: {arquivo}")
        if dados["boot"] != boot or dono.get("PID") == pid_ignorado:
            continue
        try:
            chave_dono = (int(dono["PID"]), int(dono["criacao_FILETIME"]))
            if chave_dono in donos_contabilizados:
                continue
            esta_vivo = _vivo(dono)
        except (KeyError, TypeError, ValueError) as erro:
            raise EstadoIndeterminado(f"Invalid NAPKIN HTTP launcher identity in {arquivo}: {erro}") from erro
        if esta_vivo:
            donos_contabilizados.add(chave_dono)
            ativos.append(dados)
    return ativos


def _processos(raiz: Path) -> tuple[set[int], set[int]]:
    """Inventário só para recusar processos sem registro, nunca para encerrá-los.

    @param raiz Raiz resolvida da instalação.
    @return tuple[set[int], set[int]] Conjuntos `(pids_residentes_nativos, pids_servidores_http)`.
    @throws EstadoIndeterminado Se a enumeração de processos no Windows falhar.
    @llmdoc Cruza processos vivos do sistema operacional com os registros formais de `_pasta(raiz)`.
    """
    if os.name == "nt":
        try:
            linhas = json.loads(_powershell("@(Get-CimInstance Win32_Process | Select-Object "
                                            "ProcessId,ParentProcessId,Name,CommandLine) | ConvertTo-Json -Compress"))
        except ValueError as erro:
            raise EstadoIndeterminado(f"Cannot inventory NAPKIN processes: {erro}") from erro
        if isinstance(linhas, dict):
            linhas = [linhas]
        http = {p["ProcessId"]: p["ParentProcessId"] for p in linhas if p["Name"].lower().startswith("python")
                and "napkin.server" in (p["CommandLine"] or "").lower()}
        # O python.exe do .venv só abre o Python real, com a mesma linha de comando: o servidor é o filho.
        return ({p["ProcessId"] for p in linhas if p["Name"].lower() == "napkin-resident.exe"},
                http.keys() - http.values())
    nativos, servidores = set(), set()
    for proc in Path("/proc").iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            argv = (proc / "cmdline").read_bytes().split(b"\0")
            if Path(os.fsdecode(argv[0])).name == "napkin-resident":
                nativos.add(int(proc.name))
            if any(argv[i:i + 2] == [b"-m", b"napkin.server"] for i in range(1, len(argv) - 1)):
                if proc.stat().st_uid == os.geteuid() or (proc / "cwd").resolve(strict=True) == raiz:
                    servidores.add(int(proc.name))
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            # Outro usuário pode ter um servidor não inspecionável; não se presume que seja desta instalação.
            continue
    return nativos, servidores


def _dados_residente(raiz: Path) -> dict | None:
    """Lê e valida o registro do residente ativo cruzando `compartilhado.json` com sua receita `<controle>.json`.

    @param raiz Raiz resolvida da instalação.
    @return dict | None Dados consolidados do residente vivo, ou `None` quando não há residente vivo.
    @throws EstadoIndeterminado Se o canal de controle ou a receita de lançamento não puderem ser verificados.
    @llmdoc Garante que o comando nativo em execução corresponde exatamente à receita gravada pela CLI.
    """
    registro = raiz / "dados" / "residente" / residente.NOME_REGISTRO
    dados = _ler(registro)
    if dados is None:
        return None
    identidade = dados["identidade_servidor_controle"]
    if not _vivo(identidade):
        return None
    controle = dados["controle"]
    if not controle.startswith("napkin-") or not _hex(controle[7:]):
        raise EstadoIndeterminado("The running resident does not have a recognized NAPKIN control channel.")
    registro_cli = _ler(_pasta(raiz) / f"{controle}.json")
    if registro_cli is None or registro_cli["boot"] != _boot() or registro_cli["modelo"] != dados["modelo"]:
        raise EstadoIndeterminado("The running resident has no verified launch recipe; stop it manually before updating.")
    comando = dados["comando_residente"]
    if [str((Path(registro_cli["receita"]["cwd"]) / comando[0]).resolve()),
            *(arg for arg in comando[1:] if not arg.startswith("controle="))] != registro_cli["nativo"]:
        raise EstadoIndeterminado("The running resident command does not match its launch recipe.")
    return {**registro_cli, "identidade": identidade, "gdn": int(dados["estado"]["gdn_mxfp4_modo"]),
            "eco": bool(dados["modo_eco"])}


def _saude_residente(dados: dict) -> bool:
    """Verifica pelo canal de controle se o residente está íntegro, persistente e no modo `gdn_mxfp4` esperado.

    @param dados Registro consolidado do residente (`_dados_residente`).
    @return bool Verdadeiro quando o residente responde limpo e pronto para sessões.
    @llmdoc Consulta o comando `estado` com prazo de 8 s antes de capturar ou concluir restauração.
    """
    estado = residente.comando_controle_residente(dados["canal"], dados["identidade"], {"comando": "estado"}, prazo=8)
    return (estado.get("contaminado") is False and estado.get("manter_vivo") is True
            and estado.get("mxfp4_delta_e8m0") is True and estado.get("gdn_mxfp4_modo") == dados["gdn"])


def _saude_servidor(dados: dict) -> bool:
    """Confere `GET /health` e a identidade viva do processo servidor HTTP registrado.

    @param dados Registro `http-<pid>.json` do servidor.
    @return bool Verdadeiro quando vinculado, respondendo `200 {"status": "ok"}` e com o mesmo PID+FILETIME vivo.
    @llmdoc Respeita o primeiro host permitido em `--allowed-hosts` para passar na política de `Host` do servidor.
    """
    if not dados["vinculado"]:
        return False
    host = dados["endereco"]
    alvo = {"0.0.0.0": "127.0.0.1", "::": "::1", "": "127.0.0.1"}.get(host, host)
    permitidos = [item.strip() for item in (dados["hosts"] or "").split(",") if item.strip()]
    host_http = permitidos[0] if permitidos else dados["host"] or alvo
    conexao = http.client.HTTPConnection(alvo, dados["porta_viva"], timeout=2)
    try:
        conexao.request("GET", "/health", headers={"Host": host_http})
        resposta = conexao.getresponse()
        return (resposta.status == 200 and json.loads(resposta.read(65536)).get("status") == "ok"
                and _vivo(dados["identidade"]))
    except (OSError, ValueError, http.client.HTTPException):
        return False
    finally:
        conexao.close()


def _inventario(raiz: Path) -> tuple[dict | None, dict | None]:
    """Inventaria o par `(residente, servidor_http)` único e rastreado desta instalação.

    @param raiz Raiz resolvida da instalação.
    @return tuple[dict | None, dict | None] `(dados_residente, dados_servidor)`.
    @throws EstadoIndeterminado Se houver processos não rastreados, múltiplos servidores/residentes ou subidas em curso.
    @llmdoc Recusa avançar quando qualquer processo ativo da instalação escapa do plano de restauração de 1 modelo.
    """
    nativos, http = _processos(raiz)
    pasta = _pasta(raiz)
    boot = _boot()
    servidores = []
    for arquivo in pasta.glob("http-*.json"):
        dados = _ler(arquivo)
        if dados is not None and dados["boot"] == boot and _vivo(dados["identidade"]):
            servidores.append(dados)
            http.discard(dados["identidade"]["PID"])
    if http or len(servidores) > 1:
        raise EstadoIndeterminado("Found an untracked HTTP server or multiple HTTP servers; no process was selected.")
    servidor = servidores[0] if servidores else None
    if servidor is not None and servidor.get("impedimento"):
        raise EstadoIndeterminado(servidor["impedimento"])
    for arquivo in pasta.glob("serve-*.json"):
        dados = _ler(arquivo)
        if (dados is not None and dados["boot"] == boot and _vivo(dados["dono"])
                and (servidor is None or servidor["dono"] != dados["dono"])):
            raise EstadoIndeterminado("A NAPKIN HTTP server is starting, stopping, or could not register for updates; "
                                      "retry when it is stable, or stop it first.")
    res = _dados_residente(raiz)
    if res is not None:
        nativos.discard(res["identidade"]["PID"])
    if nativos:
        vivos = residente.consultar_residentes_vivos(raiz / "dados" / "residente")
        if len(vivos) > 1:
            raise EstadoIndeterminado(f"{len(vivos)} models are in memory ({', '.join(vivos)}), and the updater restores one: "
                                      "unload the others with 'napkin resident --stop --model <id>' and run the update again.")
        raise EstadoIndeterminado("Found an untracked native resident; no process was selected.")
    for arquivo in pasta.glob("napkin-*.json"):
        dados = _ler(arquivo)
        if (dados is not None and dados["boot"] == boot and _vivo(dados["dono"])
                and (res is None or res["controle"] != dados["controle"])
                and not (servidor and dados["dono"] in (servidor["dono"], servidor["identidade"]))):
            raise EstadoIndeterminado("A NAPKIN resident launch is in progress; retry when stable.")
    return res, servidor


def _verificar_token(raiz: Path, servidor: dict) -> None:
    """Valida que o token HTTP e o arquivo `--engine-config` atuais coincidem com os do servidor capturado.

    @param raiz Raiz resolvida da instalação.
    @param servidor Registro capturado do servidor HTTP.
    @return None
    @throws EstadoIndeterminado Se o arquivo de token estiver vazio, `NAPKIN_API_TOKEN` divergir ou a config tiver mudado.
    @llmdoc Evita restaurar um servidor HTTP com política de autenticação diferente da sessão original.
    """
    if "arquivo_token" in servidor:
        if not Path(servidor["arquivo_token"]).read_text(encoding="utf-8").strip():
            raise EstadoIndeterminado("The HTTP token file is empty.")
    elif servidor["token"] != _token(raiz, os.environ):
        raise EstadoIndeterminado(f"Set {_TOKEN} to the same value as the running server (or unset it if absent).")
    if "configuracao" in servidor:
        caminho, assinatura = servidor["configuracao"]
        if hashlib.sha256(Path(caminho).read_bytes()).hexdigest() != assinatura:
            raise EstadoIndeterminado(f"The HTTP engine configuration changed since launch: {caminho}")


def _boot() -> str:
    """Devolve o identificador do boot atual do SO (`boot_id` no Linux; `'filetime'` no Windows).

    @return str Marcador de boot para invalidar registros de inicializações anteriores.
    @throws OSError Se `/proc/sys/kernel/random/boot_id` não puder ser lido no POSIX.
    @llmdoc No Windows o `FILETIME` absoluto de criação do processo já distingue reinicializações.
    """
    return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip() if os.name != "nt" else "filetime"


def capturar(raiz: Path) -> dict:
    """Obtém o plano verificável e serializável, sem encerrar ou iniciar processos.

    @param raiz Raiz da instalação.
    @return dict Plano de estado pronto para `gravar_estado`, `parar` e `restaurar`.
    @throws EstadoIndeterminado Se algum processo não for saudável, não casar ou mudar durante a captura.
    @llmdoc Faz dupla leitura de `_inventario` antes e depois dos testes de saúde para detectar corridas na captura.
    """
    raiz = raiz.resolve()
    res, servidor = _inventario(raiz)
    if servidor:
        if not _saude_servidor(servidor):
            raise EstadoIndeterminado("The NAPKIN HTTP server is not healthy; no process was stopped.")
        if servidor["modelo"] and (res is None or servidor["modelo"] != res["modelo"]):
            raise EstadoIndeterminado("The HTTP server does not match the running resident.")
        _verificar_token(raiz, servidor)
    if res and not _saude_residente(res):
        raise EstadoIndeterminado("The NAPKIN resident is not healthy; no process was stopped.")
    if _inventario(raiz) != (res, servidor):
        raise EstadoIndeterminado("NAPKIN processes changed during capture; retry the update.")
    return {"versao": 1, "raiz": str(raiz), "plataforma": sys.platform, "boot": _boot(),
            "retorno": secrets.token_hex(16), "residente": res, "servidor": servidor}


def _hex(texto: str) -> bool:
    """Confere se `texto` é uma string hexadecimal minúscula de 32 caracteres (16 bytes).

    @param texto Valor a validar.
    @return bool Verdadeiro apenas para 32 dígitos hexadecimais minúsculos.
    @llmdoc Usado para validar identificadores `instancia`, `retorno`, `marca` e sufixos de controle `napkin-<hex>`.
    """
    return isinstance(texto, str) and len(texto) == 32 and all(c in "0123456789abcdef" for c in texto)


def _validar(raiz: Path, estado: dict) -> None:
    """Valida que `estado` pertence a esta instalação, plataforma, esquema e boot.

    @param raiz Raiz resolvida da instalação.
    @param estado Dicionário de plano de recuperação.
    @return None
    @throws EstadoIndeterminado Se o plano for incompatível ou malformado.
    @llmdoc Impede aplicar um `recuperacao.json` antigo após reboot ou movido de outra pasta.
    """
    if (estado.get("versao"), estado.get("raiz"), estado.get("plataforma"), estado.get("boot")) != (
            1, str(raiz), sys.platform, _boot()) or not _hex(estado.get("retorno")):
        raise EstadoIndeterminado("The recovery plan belongs to another installation, platform, boot, or schema.")
    for chave in ("residente", "servidor"):
        if estado[chave] is not None and not isinstance(estado[chave], dict):
            raise EstadoIndeterminado("Invalid NAPKIN process recovery plan.")


def _parar_http(raiz: Path, http: dict) -> None:
    """Solicita parada graciosa ao servidor HTTP registrado via `stop-<instancia>.json` e aguarda o término.

    @param raiz Raiz resolvida da instalação.
    @param http Registro capturado do servidor HTTP.
    @return None
    @throws EstadoIndeterminado Se o servidor recusar a parada (`refused-<instancia>.json`) ou não sair no prazo.
    @llmdoc Aguarda o encerramento tanto do processo HTTP quanto do lançador `dono`, quando existente.
    """
    if not _hex(http["instancia"]):
        raise EstadoIndeterminado("Invalid HTTP shutdown instance.")
    pasta, codigo = _pasta(raiz), http["instancia"]
    resposta = pasta / f"refused-{codigo}.json"
    resposta.unlink(missing_ok=True)
    _escrever(pasta / f"stop-{codigo}.json", {"identidade": http["identidade"], "instancia": codigo})

    def saiu() -> bool:
        """Confere se o servidor HTTP (e eventual lançador) encerrou sem gravar recusa.

        @return bool Verdadeiro quando ambos não estão mais vivos.
        @throws EstadoIndeterminado Se `refused-<codigo>.json` tiver sido gravado pelo vigia.
        @llmdoc Predicado consultado por `_aguardar` durante a drenagem graciosa do HTTP.
        """
        dados = _ler(resposta)
        if dados:
            raise EstadoIndeterminado(dados["error"])
        return not _vivo(http["identidade"]) and (http["dono"] is None or not _vivo(http["dono"]))

    _aguardar(saiu, _PRAZO_SERVIDOR, "The NAPKIN HTTP server or its launcher did not exit after graceful shutdown.")


def _parar_residente(dados: dict) -> None:
    """Envia `encerrar` ao canal de controle do residente verificado e aguarda sua saída completa.

    @param dados Registro consolidado do residente.
    @return None
    @throws EstadoIndeterminado Se o residente ou seu lançador `--foreground` não encerrar no prazo.
    @llmdoc Confere `_vivo(identidade)` antes e depois do comando para nunca atingir outro processo.
    """
    identidade = dados["identidade"]
    if _vivo(identidade):
        residente.comando_controle_residente(dados["canal"], identidade, {"comando": "encerrar"}, prazo=8)
        _aguardar(lambda: not _vivo(identidade), 75, "The NAPKIN resident did not exit after graceful shutdown.")
    if "--foreground" in dados["receita"]["argv"]:
        _aguardar(lambda: not _vivo(dados["dono"]), 30, "The foreground resident launcher did not exit.")


def _pedido_residente(raiz: Path, estado: dict) -> Path:
    """Caminho do marcador que registra o pedido de parada do residente da rodada `estado['retorno']`.

    @param raiz Raiz resolvida da instalação.
    @param estado Plano de recuperação ativo.
    @return Path Caminho `stop-resident-<retorno>.json`.
    @llmdoc Permite retomar a parada do residente em `restaurar` se a atualização tiver sido interrompida no meio.
    """
    return _pasta(raiz) / f"stop-resident-{estado['retorno']}.json"


def parar(raiz: Path, estado: dict, *, somente_servidor: bool = False) -> None:
    """Drena o HTTP e, salvo quando apenas o HTTP muda, encerra o residente pelo canal verificado.

    @param raiz Raiz da instalação.
    @param estado Plano capturado por `capturar`.
    @param somente_servidor Verdadeiro quando apenas pacotes Python/HTTP mudam, mantendo o residente vivo na GPU.
    @return None
    @throws EstadoIndeterminado Se algum processo tiver mudado desde a captura ou não encerrar de forma limpa.
    @llmdoc Exige que a parada do HTTP preserve o residente intacto antes de decidir mantê-lo ou pará-lo.
    """
    raiz = raiz.resolve()
    _validar(raiz, estado)
    res, servidor = _inventario(raiz)
    for atual, salvo in ((res, estado["residente"]), (servidor, estado["servidor"])):
        if atual is not None and atual != salvo:
            raise EstadoIndeterminado("A NAPKIN process changed since capture; refusing to stop it.")
    if estado["servidor"]:
        _verificar_token(raiz, estado["servidor"])
    if servidor:
        _parar_http(raiz, servidor)
    res_atual, http_atual = _inventario(raiz)
    if http_atual or (res_atual is not None and res_atual != res):
        raise EstadoIndeterminado("NAPKIN processes changed while stopping HTTP; the resident was not stopped.")
    if res_atual and not somente_servidor:
        _escrever(_pedido_residente(raiz, estado), res_atual["identidade"])
        _parar_residente(res_atual)
    if not somente_servidor and estado["residente"]:
        # O registro nativo pode ficar órfão após uma interrupção entre o pedido e a limpeza de energia.
        pasta = raiz / "dados" / "residente"
        reg = _ler(pasta / residente.NOME_REGISTRO)
        if reg is not None and reg["identidade_servidor_controle"] != estado["residente"]["identidade"]:
            raise EstadoIndeterminado("A different resident now owns the registry; refusing to change it.")
        if _inventario(raiz) != (None, None):
            raise EstadoIndeterminado("A NAPKIN process started during shutdown; refusing to modify its state.")
        from .energia import restaurar_potencia_eco

        if estado["residente"]["eco"]:
            restaurar_potencia_eco(pasta)
        _pedido_residente(raiz, estado).unlink(missing_ok=True)


def _iniciar(raiz: Path, dados: dict, marca: str, tipo: str) -> subprocess.Popen:
    """Relança em segundo plano um residente ou servidor HTTP a partir de sua receita salva.

    @param raiz Raiz resolvida da instalação.
    @param dados Registro salvo do processo (`residente` ou `servidor`).
    @param marca Identificador hexadecimal `estado['retorno']` gravado em `NAPKIN_UPDATE_RESTORE_ID`.
    @param tipo `'residente'` ou `'servidor'` (define nome do log e filtragem de `NAPKIN_API_TOKEN`).
    @return subprocess.Popen Processo lançador iniciado em sessão desacoplada.
    @llmdoc Usa `-P -m napkin.estado_atualizacao` para restaurar `PYTHONPATH` com segurança antes de chamar a CLI/servidor.
    """
    receita = dados["receita"]
    ambiente = {k: v for k, v in os.environ.items() if not _variavel_relevante(k) and k != _LANCADOR}
    ambiente.update(receita["ambiente"])
    ambiente[_MARCA] = marca
    ambiente[_PYTHONPATH] = json.dumps(ambiente.get("PYTHONPATH"))
    ambiente["PYTHONPATH"] = str(raiz)
    if tipo == "residente":
        ambiente.pop(_TOKEN, None)
    argv = receita["argv"]
    if os.name == "nt":
        # Com DETACHED_PROCESS, o Python real aberto pelo do .venv ganharia uma janela, e fechá-la derrubaria o servidor.
        opcoes = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
    else:
        opcoes = {"start_new_session": True}
    log = raiz / "dados" / f"update-{tipo}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as saida:
        return subprocess.Popen([receita["python"], "-P", "-m", "napkin.estado_atualizacao", *argv],
                                cwd=receita["cwd"], env=ambiente, stdin=subprocess.DEVNULL, stdout=saida,
                                stderr=subprocess.STDOUT, **opcoes)


def _linha_escolhida(argv: list[str]) -> object:
    """Linha de comando pública numa forma que não depende da versão do NAPKIN que a gravou.

    @param argv Linha gravada na receita de um processo.
    @return object As opções lidas pela CLI, com o modelo pelo id do catálogo, quando é a do `serve`; senão, o próprio `argv`.
    @llmdoc A ordem das opções e o jeito de nomear o modelo mudam entre versões. O modo não entra: é o do residente, conferido
            à parte. Normaliza `stop_resident_on_exit = True` quando `lemonade` está ativo, espelhando `cli.serve`.
    """
    if argv[:1] != ["serve"]:
        return argv
    from .cli import montar_argumentos
    from .server.catalogo_modelos import modelos_catalogo, resolver_entrada_catalogo

    opcoes = {k: v for k, v in vars(montar_argumentos().parse_args(argv)).items() if not k.startswith("_")}
    if opcoes.get("lemonade"):
        opcoes["stop_resident_on_exit"] = True
    familias = {m["family"].lower(): m["family"] for m in modelos_catalogo()}
    nomes = [*opcoes.pop("modelos_posicionais"), opcoes.pop("modelo_servido")]
    modelos = [(resolver_entrada_catalogo(nome) or {}).get("family") or familias.get(nome.lower())
               or nome.lower().removesuffix("-fast") for nome in nomes if nome]
    return opcoes, modelos


def _escolhas(dados: dict) -> tuple:
    """O que a pessoa escolheu num processo: a linha de comando pública, o token e o arquivo de configuração.

    @param dados Registro do residente ou do servidor.
    @return tuple Valores comparáveis entre versões do NAPKIN.
    @llmdoc O comando nativo, o perfil do motor e o ambiente ficam de fora: a versão instalada os monta, e eles podem
            mudar de uma versão para a outra sem que a escolha mude.
    """
    return _linha_escolhida(dados["receita"]["argv"]), dados.get("token"), dados.get("configuracao")


def _restaurado(atual: dict | None, salvo: dict | None, marca: str, tipo: str) -> bool:
    """Confere se o processo `atual` corresponde ao processo `salvo` original ou a uma instância restaurada com `marca`.

    @param atual Registro atualmente vivo, ou `None`.
    @param salvo Registro capturado antes da atualização, ou `None`.
    @param marca Identificador hexadecimal da rodada de restauração.
    @param tipo Rótulo em inglês (`'resident'` ou `'HTTP server'`) para mensagens de erro.
    @return bool Verdadeiro quando o processo já está presente e compatível; falso quando `atual is None`.
    @throws EstadoIndeterminado Se houver um processo vivo incompatível com o plano salvo.
    @llmdoc Compara `_escolhas(atual) == _escolhas(salvo)` para tolerar diferenças internas entre versões do NAPKIN.
    """
    if atual is None:
        return False
    if atual == salvo:
        return True
    if salvo is None or atual["marca"] != marca or _escolhas(atual) != _escolhas(salvo):
        raise EstadoIndeterminado(f"The NAPKIN {tipo} does not match the recovery plan; it was left alone.")
    return True


def restaurar(raiz: Path, estado: dict) -> None:
    """Restaura apenas os processos ausentes do plano e aguarda as verificações de saúde.

    @param raiz Raiz da instalação.
    @param estado Plano de recuperação gravado antes da parada.
    @return None
    @throws EstadoIndeterminado Se um processo inesperado estiver ativo, o lançador falhar ou a saúde não confirmar no prazo.
    @llmdoc Conclui paradas pendentes caso a atualização tenha sido interrompida e só relança o que não ficou vivo.
    """
    raiz = raiz.resolve()
    _validar(raiz, estado)
    res, http = _inventario(raiz)
    marca = estado["retorno"]
    if estado["servidor"]:
        _verificar_token(raiz, estado["servidor"])
    _restaurado(res, estado["residente"], marca, "resident")
    _restaurado(http, estado["servidor"], marca, "HTTP server")
    if http is not None and http == estado["servidor"] and _hex(http["instancia"]):
        pedido_http = _pasta(raiz) / f"stop-{http['instancia']}.json"
        if _ler(pedido_http) == {"identidade": http["identidade"], "instancia": http["instancia"]}:
            _parar_http(raiz, http)
            res, http = _inventario(raiz)
    pedido_res = _ler(_pedido_residente(raiz, estado))
    if estado["residente"] and pedido_res == estado["residente"]["identidade"]:
        parar(raiz, estado)
        res, http = _inventario(raiz)
    for chave, nome, atual, prazo in (("residente", "resident", res, residente.PRAZO_PRONTO_S + 60),
                                     ("servidor", "HTTP server", http, _PRAZO_SERVIDOR)):
        salvo = estado[chave]
        if salvo is None:
            continue
        processo = _iniciar(raiz, salvo, marca, chave) if atual is None else None

        def saudavel() -> bool:
            """Verifica se o processo restaurado para `chave` já registrou identidade compatível e passou no teste de saúde.

            @return bool Verdadeiro quando vivo, validado por `_restaurado` e saudável.
            @throws EstadoIndeterminado Se o subprocesso lançador tiver encerrado prematuramente com erro.
            @llmdoc Predicado avaliado repetidamente por `_aguardar` até o residente ou servidor HTTP ficar pronto.
            """
            if processo is not None and (codigo := processo.poll()) is not None and (codigo != 0 or chave == "servidor"):
                raise EstadoIndeterminado(f"The NAPKIN {nome} launcher exited ({codigo}); see dados/update-{chave}.log.")
            if chave == "residente":
                vivo = _dados_residente(raiz)
                return _restaurado(vivo, salvo, marca, nome) and _saude_residente(vivo)
            for caminho in _pasta(raiz).glob("http-*.json"):
                vivo = _ler(caminho)
                if vivo is not None and _vivo(vivo["identidade"]):
                    return _restaurado(vivo, salvo, marca, nome) and _saude_servidor(vivo)
            return False

        _aguardar(saudavel, prazo, f"The NAPKIN {nome} did not become healthy; see dados/update-{chave}.log.")
        if processo is not None and chave == "servidor":
            print(f"The NAPKIN HTTP server is running in the background: PID {_inventario(raiz)[1]['identidade']['PID']}, "
                  "log in dados/update-servidor.log.", flush=True)


def _executar_restauracao() -> int:
    """Ponto de entrada interno (`python -P -m napkin.estado_atualizacao ...`) que reconstrói `PYTHONPATH` e despacha.

    @return int Código de saída de `napkin.server.__main__.principal` ou `napkin.cli.principal`.
    @throws EstadoIndeterminado Se invocado fora do fluxo autenticado do atualizador.
    @llmdoc Ignora entradas vazias ou `.` ao reaplicar `PYTHONPATH` para evitar importação acidental do diretório atual.
    """
    if not _hex(os.environ.get(_MARCA)) or _PYTHONPATH not in os.environ:
        raise EstadoIndeterminado("Run NAPKIN process recovery through the updater.")
    caminho_python = json.loads(os.environ.pop(_PYTHONPATH))
    if caminho_python is None:
        os.environ.pop("PYTHONPATH", None)
    else:
        os.environ["PYTHONPATH"] = caminho_python
        # Reaplica caminhos explícitos do ambiente original, sem importar módulos arbitrários do diretório atual.
        raiz = Path(__file__).resolve().parent.parent
        caminhos = [str(Path(c).absolute()) for c in caminho_python.split(os.pathsep) if c and c != "."]
        indice = next((i for i, p in enumerate(sys.path) if Path(p) == raiz), 0) + 1
        sys.path[indice:indice] = caminhos
    if sys.argv[1:3] == ["-m", "napkin.server"]:
        from .server.__main__ import principal

        return principal(sys.argv[3:])
    from .cli import principal

    return principal()


if __name__ == "__main__":
    raise SystemExit(_executar_restauracao())
