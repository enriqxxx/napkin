"""Captura e restituição dos processos da instalação durante `napkin update`."""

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
        "NAPKIN_WEIGHTS_DIR", "NAPKIN_RUNTIME_DIR", "NAPKIN_CATALOG_PATH", "NAPKIN_SWITCH_LAUNCHER",
        "LLM_HTTP_TOOL_POLICY", "LLM_HTTP_TOOL_RETRIES", "LLM_HTTP_TOOL_VALIDATION", "LLM_HTTP_TOOL_ERROR_POLICY"}
_PREFIXOS = ("ROCM_", "ROCR_", "HIP_", "HSA_", "AMD_", "GPU_", "RCCL_", "XRT_", "OMP_")
_PRAZO_SERVIDOR = 120


class EstadoIndeterminado(RuntimeError):
    """O atualizador não deve presumir a ausência de processos nem avançar com a troca de arquivos."""


def _pasta(raiz: Path) -> Path:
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
    """Persiste a captura de forma atômica antes do primeiro encerramento."""
    raiz = raiz.resolve()
    _validar(raiz, estado)
    caminho = _pasta(raiz) / "recuperacao.json"
    _escrever(caminho, estado)
    return caminho


def ler_estado(raiz: Path) -> dict | None:
    """Lê o plano pendente sem confundir erro de leitura com ausência do plano."""
    raiz = raiz.resolve()
    estado = _ler(_pasta(raiz) / "recuperacao.json")
    if estado is not None:
        _validar(raiz, estado)
    return estado


def limpar_estado(raiz: Path) -> None:
    """Remove o plano quando a restauração já foi confirmada."""
    (_pasta(raiz.resolve()) / "recuperacao.json").unlink(missing_ok=True)


def _variavel_relevante(nome: str) -> bool:
    nome = nome.upper()
    return nome in _VAR or (nome.startswith(_PREFIXOS) and not any(
        parte in nome for parte in ("TOKEN", "SECRET", "PASS", "CREDENTIAL", "AUTH", "KEY")))


def _token(raiz: Path, ambiente: dict) -> str | None:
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


def _vivo(identidade: dict) -> bool:
    return _identidade(identidade["PID"]) == identidade


def _aguardar(predicado, prazo: float, mensagem: str):
    limite = time.monotonic() + prazo
    while True:
        resultado = predicado()
        if resultado:
            return resultado
        if time.monotonic() >= limite:
            raise EstadoIndeterminado(mensagem)
        time.sleep(0.25)


def _receita(argv: list[str], ambiente: dict) -> dict:
    return {"argv": argv, "cwd": str(Path.cwd()), "python": sys.executable,
            "ambiente": {k: v for k, v in ambiente.items() if _variavel_relevante(k)}}


def registrar_residente(raiz: Path, argv: list[str], modelo: dict, argumentos) -> None:
    """Registra a intenção antes da carga, sem substituir o registro de outro residente."""
    raiz = raiz.resolve()
    nativo = residente.opcoes_argv(argv)
    controle = nativo["controle"]
    opcoes = ["resident", "--model", modelo["id"], "--weights", nativo["pesos"],
              "--kernels", str(Path(argv[0]).resolve().parent)]
    comando = [str(Path(argv[0]).resolve()), *(arg for arg in argv[1:] if not arg.startswith("controle="))]
    for chave, flag in ((int(nativo.get("gdn_mxfp4", 0)), "--fast"),
                        (argumentos.eco_mode, "--eco-mode"), (argumentos.foreground, "--foreground")):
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


def ambiente_servidor(raiz: Path, argumentos, ambiente: dict | None = None) -> dict:
    """Marca cada filho HTTP e guarda as flags que não aparecem no argv interno."""
    raiz = raiz.resolve()
    ambiente = dict(os.environ if ambiente is None else ambiente)
    dono = residente.obter_identidade_pid(os.getpid())
    dados = {"dono": dono, "modelo": argumentos.modelo_servido, "yarn": bool(argumentos.yarn),
             "eco": bool(argumentos.eco_mode), "sem_memoria": bool(argumentos.no_memory_check),
             "pool": argumentos.kv_pool, "boot": _boot()}
    _escrever(_pasta(raiz) / f"serve-{dono['PID']}.json", dados)
    ambiente[_LANCADOR] = json.dumps(dono)
    return ambiente


def _receita_servidor(raiz: Path, argv: list[str], opcoes, lancador: dict | None) -> dict:
    ambiente = dict(os.environ)
    if not lancador:
        return _receita(["-m", "napkin.server", *argv], ambiente)
    if not lancador["modelo"]:
        return _receita(["serve", *argv], ambiente)
    from .cli import montar_argumentos, argv_servidor

    # O mapa público mantém as opções HTTP; o manifesto registra o perfil efetivamente selecionado.
    internos = montar_argumentos().parse_args(["serve", *argv])
    internos.motor_configuracao = None
    internos.vagas = None
    configuracao = _ler(Path(opcoes.engine_config))
    manifesto = _ler(Path(configuracao["manifesto_referencia"]))
    if manifesto["modelo"] != lancador["modelo"] or manifesto["vagas"] != opcoes.slots:
        raise EstadoIndeterminado("The running server profile does not match its launcher.")
    perfil = configuracao["perfis_vagas"][str(opcoes.slots)]
    args = ["serve", *argv_servidor(internos)[3:], "--model", lancador["modelo"], "--slots", str(opcoes.slots),
            "--context", str(manifesto["contexto"]), "--kv-cache", perfil.get("kv_cache", "bf16")]
    if lancador["pool"] is not None:
        args.extend(("--kv-pool", str(lancador["pool"])))
    for chave, flag in ((lancador["yarn"], "--yarn"), (lancador["eco"], "--eco-mode"),
                        (lancador["sem_memoria"], "--no-memory-check")):
        if chave:
            args.append(flag)
    return {**_receita(args, ambiente), "perfil": [opcoes.slots, manifesto["contexto"],
            perfil.get("kv_cache", "bf16"), perfil.get("lote_kv_paginas"), perfil.get("yarn_fator")]}


@contextlib.contextmanager
def registrar_servidor(raiz: Path, argv: list[str], opcoes, controlador):
    """Publica a configuração efetiva e aceita apenas encerramento endereçado a esta instância."""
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
    receita = _receita_servidor(raiz, argv, opcoes, lancador)
    dados = {"identidade": identidade, "dono": dono, "instancia": instancia, "marca": os.environ.get(_MARCA),
             "receita": receita, "token": _token(raiz, os.environ) if not opcoes.token_file else None,
             "host": opcoes.host, "porta": opcoes.port, "hosts": opcoes.allowed_hosts,
             "modelo": lancador["modelo"] if lancador else None, "boot": _boot(), "vinculado": False}
    if opcoes.token_file:
        dados["arquivo_token"] = str(Path(opcoes.token_file).resolve())
    if dados["modelo"] is None and opcoes.engine_config:
        caminho = Path(opcoes.engine_config).resolve()
        dados["configuracao"] = [str(caminho), hashlib.sha256(caminho.read_bytes()).hexdigest()]
    _escrever(registro, dados)
    sair = threading.Event()

    def vigiar() -> None:
        while not sair.wait(0.25):
            try:
                if not dados["vinculado"] and (endereco := controlador.endereco_atualizacao()) is not None:
                    dados["endereco"], dados["porta_viva"] = endereco
                    dados["vinculado"] = True
                    _escrever(registro, dados)
                if _ler(pedido) != {"identidade": identidade, "instancia": instancia}:
                    continue
                if controlador.encerrar_para_atualizacao():
                    return
                pedido.unlink(missing_ok=True)
                _escrever(resposta, {"error": "Model switch or HTTP startup in progress."})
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


def _processos(raiz: Path) -> tuple[set[int], set[int]]:
    """Inventário só para recusar processos sem registro, nunca para encerrá-los."""
    if os.name == "nt":
        nome = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        comando = ("$ErrorActionPreference='Stop'; [Console]::OutputEncoding=[Text.Encoding]::UTF8; "
                   "@(Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,Name,CommandLine) "
                   "| ConvertTo-Json -Compress")
        try:
            linhas = json.loads(subprocess.check_output([str(nome), "-NoProfile", "-NonInteractive", "-Command", comando],
                                                        stdin=subprocess.DEVNULL, encoding="utf-8", timeout=30))
        except (OSError, ValueError, subprocess.SubprocessError) as erro:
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
    estado = residente.comando_controle_residente(dados["canal"], dados["identidade"], {"comando": "estado"}, prazo=8)
    return (estado.get("contaminado") is False and estado.get("manter_vivo") is True
            and estado.get("mxfp4_delta_e8m0") is True and estado.get("gdn_mxfp4_modo") == dados["gdn"])


def _saude_servidor(dados: dict) -> bool:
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
    for arquivo in pasta.glob("serve-*.json"):
        dados = _ler(arquivo)
        if (dados is not None and dados["boot"] == boot and _vivo(dados["dono"])
                and (servidor is None or servidor["dono"] != dados["dono"])):
            raise EstadoIndeterminado("A NAPKIN HTTP launcher is starting, switching models, or exiting; retry when stable.")
    res = _dados_residente(raiz)
    if res is not None:
        nativos.discard(res["identidade"]["PID"])
    if nativos:
        raise EstadoIndeterminado("Found an untracked native resident; no process was selected.")
    for arquivo in pasta.glob("napkin-*.json"):
        dados = _ler(arquivo)
        if (dados is not None and dados["boot"] == boot and _vivo(dados["dono"])
                and (res is None or res["controle"] != dados["controle"])
                and not (servidor and servidor["dono"] == dados["dono"])):
            raise EstadoIndeterminado("A NAPKIN resident launch is in progress; retry when stable.")
    return res, servidor


def _troca_estavel(raiz: Path, servidor: dict | None) -> None:
    """Recusa a atualização enquanto o servidor no ar ainda vai sair para uma troca de modelo.

    @param raiz Raiz da instalação.
    @param servidor Registro do servidor HTTP, ou None sem servidor.
    @return None
    @throws EstadoIndeterminado Troca pedida há menos do que o prazo do servidor, ou estado ilegível.
    @llmdoc A fase `iniciando` é a única gravada com o servidor no ar. As seguintes são do lançador, sem servidor, e
            `_inventario` já recusa um lançador nesse intervalo: com servidor, elas são de uma troca que terminou, que o
            controlador dá por concluída só em memória.
    """
    if servidor is None:
        return
    troca = _ler(raiz / "dados" / "troca-modelo-estado.json")
    if troca is None or troca.get("em_andamento") is False:
        return
    if troca.get("em_andamento") is True:
        if troca.get("fase") != "iniciando":
            return
        from datetime import datetime, timezone

        from .server.catalogo_modelos import EXPIRACAO_TROCA_S, ControladorTrocaModelo

        try:
            pedida = ControladorTrocaModelo._instante_troca(troca.get("atualizado_em"))
        except ValueError as erro:
            raise EstadoIndeterminado(f"The model switch state is unreadable: {erro}") from erro
        if (datetime.now(timezone.utc) - pedida).total_seconds() > EXPIRACAO_TROCA_S:
            return
    raise EstadoIndeterminado("The model switch is pending or its state is unknown; retry when stable.")


def _verificar_token(raiz: Path, servidor: dict) -> None:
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
    return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip() if os.name != "nt" else "filetime"


def capturar(raiz: Path) -> dict:
    """Obtém o plano verificável e serializável, sem encerrar ou iniciar processos."""
    raiz = raiz.resolve()
    res, servidor = _inventario(raiz)
    if servidor:
        if not _saude_servidor(servidor):
            raise EstadoIndeterminado("The NAPKIN HTTP server is not healthy; no process was stopped.")
        if servidor["modelo"] and (res is None or servidor["modelo"] != res["modelo"]):
            raise EstadoIndeterminado("The HTTP server does not match the running resident.")
        _verificar_token(raiz, servidor)
    _troca_estavel(raiz, servidor)
    if res and not _saude_residente(res):
        raise EstadoIndeterminado("The NAPKIN resident is not healthy; no process was stopped.")
    if _inventario(raiz) != (res, servidor):
        raise EstadoIndeterminado("NAPKIN processes changed during capture; retry the update.")
    return {"versao": 1, "raiz": str(raiz), "plataforma": sys.platform, "boot": _boot(),
            "retorno": secrets.token_hex(16), "residente": res, "servidor": servidor}


def _hex(texto: str) -> bool:
    return isinstance(texto, str) and len(texto) == 32 and all(c in "0123456789abcdef" for c in texto)


def _validar(raiz: Path, estado: dict) -> None:
    if (estado.get("versao"), estado.get("raiz"), estado.get("plataforma"), estado.get("boot")) != (
            1, str(raiz), sys.platform, _boot()) or not _hex(estado.get("retorno")):
        raise EstadoIndeterminado("The recovery plan belongs to another installation, platform, boot, or schema.")
    for chave in ("residente", "servidor"):
        if estado[chave] is not None and not isinstance(estado[chave], dict):
            raise EstadoIndeterminado("Invalid NAPKIN process recovery plan.")


def _parar_http(raiz: Path, http: dict) -> None:
    if not _hex(http["instancia"]):
        raise EstadoIndeterminado("Invalid HTTP shutdown instance.")
    pasta, codigo = _pasta(raiz), http["instancia"]
    resposta = pasta / f"refused-{codigo}.json"
    resposta.unlink(missing_ok=True)
    _escrever(pasta / f"stop-{codigo}.json", {"identidade": http["identidade"], "instancia": codigo})

    def saiu() -> bool:
        dados = _ler(resposta)
        if dados:
            raise EstadoIndeterminado(dados["error"])
        return not _vivo(http["identidade"]) and (http["dono"] is None or not _vivo(http["dono"]))

    _aguardar(saiu, _PRAZO_SERVIDOR, "The NAPKIN HTTP server or its launcher did not exit after graceful shutdown.")


def _parar_residente(dados: dict) -> None:
    identidade = dados["identidade"]
    if _vivo(identidade):
        residente.comando_controle_residente(dados["canal"], identidade, {"comando": "encerrar"}, prazo=8)
        _aguardar(lambda: not _vivo(identidade), 75, "The NAPKIN resident did not exit after graceful shutdown.")
    if "--foreground" in dados["receita"]["argv"]:
        _aguardar(lambda: not _vivo(dados["dono"]), 30, "The foreground resident launcher did not exit.")


def _pedido_residente(raiz: Path, estado: dict) -> Path:
    return _pasta(raiz) / f"stop-resident-{estado['retorno']}.json"


def parar(raiz: Path, estado: dict, *, somente_servidor: bool = False) -> None:
    """Drena o HTTP e, salvo quando apenas o HTTP muda, encerra o residente pelo canal verificado."""
    raiz = raiz.resolve()
    _validar(raiz, estado)
    res, servidor = _inventario(raiz)
    for atual, salvo in ((res, estado["residente"]), (servidor, estado["servidor"])):
        if atual is not None and atual != salvo:
            raise EstadoIndeterminado("A NAPKIN process changed since capture; refusing to stop it.")
    if estado["servidor"]:
        _verificar_token(raiz, estado["servidor"])
    _troca_estavel(raiz, servidor or estado["servidor"])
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


def _escolhas(dados: dict) -> tuple:
    """O que a pessoa escolheu num processo: a linha de comando pública, o token e o arquivo de configuração.

    @param dados Registro do residente ou do servidor.
    @return tuple Valores comparáveis entre versões do NAPKIN.
    @llmdoc O comando nativo, o perfil do motor e o ambiente ficam de fora: a versão instalada os monta, e eles podem
            mudar de uma versão para a outra sem que a escolha mude.
    """
    return dados["receita"]["argv"], dados.get("token"), dados.get("configuracao")


def _restaurado(atual: dict | None, salvo: dict | None, marca: str, tipo: str) -> bool:
    if atual is None:
        return False
    if atual == salvo:
        return True
    if salvo is None or atual["marca"] != marca or _escolhas(atual) != _escolhas(salvo):
        raise EstadoIndeterminado(f"The NAPKIN {tipo} does not match the recovery plan; it was left alone.")
    return True


def restaurar(raiz: Path, estado: dict) -> None:
    """Restaura apenas os processos ausentes do plano e aguarda as verificações de saúde."""
    raiz = raiz.resolve()
    _validar(raiz, estado)
    res, http = _inventario(raiz)
    marca = estado["retorno"]
    if estado["servidor"]:
        _verificar_token(raiz, estado["servidor"])
    _troca_estavel(raiz, http or estado["servidor"])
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
