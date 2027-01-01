"""Residente dos pesos no Windows e no Linux: subir, conferir, registrar e encerrar o `napkin-resident`.

Responsabilidades:
- ler a identidade `{PID, criacao_FILETIME}` de um processo e falar com o residente pelo pipe de controle;
- subir o residente com log em arquivo, esperar `RESIDENTE pronto`, conferir o estado vivo (sem contaminação,
  Delta-E8M0 e modo `gdn_mxfp4` pedidos) e derrubar o processo novo se a conferência falhar;
- gravar o registro da carga (`compartilhado.json`) de forma atômica, no formato que `napkin.server.motor.real` lê;
- deixar o residente de `napkin resident` em segundo plano (ou, com `--foreground`, mantê-lo até o Ctrl+C) e
  descarregá-lo pelo pipe (`napkin resident --stop`);
- terminar um processo só depois de reconferir PID e criação, para nunca matar um PID reciclado.

@package napkin
@llmdoc Usa o transporte do servidor de cada sistema (`TransporteWin32` ou `TransportePOSIX`). Textos para a pessoa em
        inglês; identificadores em português.
"""

from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import os
import re
import secrets
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from . import rocm
from .plataforma import (eh_windows, identidade_processo_posix, pid_vivo_posix, terminar_processo_posix)

TASKLIST_WIN = r"C:\Windows\System32\tasklist.exe"
"""Lista de processos do Windows, usada para saber se um PID ainda existe."""

DETACHED_PROCESS = 0x00000008
"""`creationflags` de processo sem console: o residente em segundo plano sobrevive ao fim da CLI."""

CREATE_NEW_PROCESS_GROUP = 0x00000200
"""`creationflags` de grupo próprio: o Ctrl+C do console não chega ao residente, que é encerrado pelo pipe."""

PRAZO_PRONTO_S = 900.0
"""Prazo para o residente carregar os pesos e imprimir `RESIDENTE pronto` (cobre modelos de 60+ GiB em drives USB externos a ~80-90 MiB/s e 9p)."""

MARCA_PRONTO = "RESIDENTE pronto "
"""Linha que o residente imprime quando os pesos estão carregados (`residente_pesos.hip`)."""

MARCA_INUTILIZADO = re.compile(r"RESIDENTE retained (?:contaminated|control interrupted) without a new session motivo=.*")
"""Linha que o residente imprime quando passa a segurar os pesos sem aceitar outra sessão (`residente_pesos.hip`)."""

NOME_REGISTRO = "compartilhado.json"
"""Registro legado/espelhado da carga do residente em `dados\\residente` (mantido compatível com chamadas sem `--model`)."""

PREFIXOS_CARGA = ("bancos alocados=", "carga shards=", "RESULTADO delta_e8m0_residente ")
"""Linhas do log da carga guardadas no registro."""


def validar_identificador_registro_modelo(modelo_id: str) -> str:
    """Valida o identificador de modelo usado para nomear `dados/residente/<modelo_id>.json`.

    @param modelo_id Identificador do modelo (ex.: `qwen4-35b-a3b` ou `mistral-5-nano`).
    @return str Identificador limpo sem espaços nas pontas.
    @throws ValueError Se o identificador for vazio, contiver separadores de caminho/`..` ou colidir com `compartilhado`.
    @llmdoc Garante isolamento por arquivo em `dados/residente/` sem risco de path traversal nem colisão com o espelho
            legado `compartilhado.json`.
    """
    texto = str(modelo_id or "").strip()
    if (not texto or texto.lower() == "compartilhado" or "/" in texto or "\\" in texto
            or ".." in texto or ":" in texto or any(ord(c) < 32 for c in texto)):
        raise ValueError(f"invalid resident model registry identifier: {modelo_id!r}")
    return texto


def caminho_registro_modelo(pasta_dados: Path, modelo_id: str | None = None) -> Path:
    """Resolve o caminho do registro JSON de um residente (por modelo ou `compartilhado.json` legado).

    @param pasta_dados Pasta `dados/residente`.
    @param modelo_id Identificador do modelo; `None` devolve `pasta_dados / "compartilhado.json"`.
    @return Path Caminho do arquivo JSON de registro.
    @throws ValueError Se `modelo_id` for inválido (`validar_identificador_registro_modelo`).
    """
    if modelo_id is None:
        return pasta_dados / NOME_REGISTRO
    return pasta_dados / f"{validar_identificador_registro_modelo(modelo_id)}.json"


def gravar_texto_atomico(destino: Path, conteudo: str) -> None:
    """Grava `conteudo` UTF-8 em `destino` de forma atômica via arquivo temporário irmão, `fsync` e `os.replace`.

    @param destino Caminho final do arquivo a gravar.
    @param conteudo Texto UTF-8 completo a persistir.
    @return None
    @throws OSError Se a criação, sincronização ou substituição falhar no sistema de arquivos.
    @llmdoc Impede truncamento parcial de `compartilhado.json` em caso de interrupção ou leitura concorrente por outro
            processo.
    """
    destino.parent.mkdir(parents=True, exist_ok=True)
    arq_tmp = destino.with_name(f".{destino.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}")
    try:
        with open(arq_tmp, "w", encoding="utf-8", newline="\n") as arq:
            arq.write(conteudo)
            arq.flush()
            os.fsync(arq.fileno())
        os.replace(arq_tmp, destino)
    except BaseException:
        try:
            arq_tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _transporte():
    """Transporte do residente adequado à plataforma (`TransporteWin32` no Windows, `TransportePOSIX` no Linux).

    @return TransporteWin32 | TransportePOSIX Instância nova.
    @llmdoc Importado sob demanda para manter leve o carregamento do módulo.
    """
    if eh_windows():
        from .server.motor.real import TransporteWin32
        return TransporteWin32()
    from .server.motor.real import TransportePOSIX
    return TransportePOSIX()


def obter_identidade_pid(pid: int) -> dict:
    """Lê o par `{PID, criacao_FILETIME}` de um processo (FILETIME no Windows; starttime de `/proc` no POSIX).

    @param pid PID do processo do residente.
    @return dict Dicionário `{"PID": int, "criacao_FILETIME": int}`.
    @llmdoc Garante identidade única do residente no `compartilhado.json` (o PID sozinho pode ser reciclado).
    """
    if not eh_windows():
        return identidade_processo_posix(pid)
    tr = _transporte()
    proc = tr._api.OpenProcess(tr.PROCESSO_CONSULTA_LIMITADA, False, pid)
    if not proc:
        tr._falhar("OpenProcess")
    try:
        p, ft = tr._identidade(proc)
        return {"PID": p, "criacao_FILETIME": ft}
    finally:
        tr._api.CloseHandle(proc)


def comando_controle_residente(controle: str, identidade: dict, payload: dict, prazo: float = 20.0) -> dict:
    """Envia um comando JSON ao pipe de controle do residente e devolve a resposta.

    @param controle Nome lógico do pipe de controle do residente.
    @param identidade Par `{PID, criacao_FILETIME}` esperado.
    @param payload Comando JSON (`{"comando": "estado"}` ou `{"comando": "encerrar"}`).
    @param prazo Timeout em segundos.
    @return dict Resposta JSON do residente.
    @llmdoc Usa o transporte nativo Win32 do servidor HTTP, que confere quem serve o pipe.
    """
    tr = _transporte()
    with tr.abrir_controle(controle, identidade, prazo) as canal:
        canal.write((json.dumps(payload) + "\n").encode("utf-8"))
        buf = bytearray()
        while True:
            b = canal.read(1)
            if not b:
                break
            buf.extend(b)
            if b == b"\n":
                break
    linha = buf.decode("utf-8", errors="replace").strip()
    return json.loads(linha) if linha else {}


def pid_listado(pid: int) -> bool:
    """Diz se um PID está ativo no sistema operacional atual.

    @param pid PID procurado.
    @return bool Verdadeiro com o processo vivo.
    @llmdoc Windows: `tasklist /FI "PID eq N"` com `stdin=DEVNULL`. Linux/POSIX: `/proc/<pid>/stat` (ignora zumbi).
    """
    if not eh_windows():
        return pid_vivo_posix(pid)
    saida = subprocess.check_output([TASKLIST_WIN, "/FI", f"PID eq {int(pid)}", "/FO", "CSV", "/NH"],
                                    stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")
    return any(len(p := [c.strip('"') for c in linha.split('","')]) > 1 and p[1] == str(int(pid))
               for linha in saida.splitlines())


def terminar_pid_verificado(pid: int, filetime_esperado: int) -> None:
    """Termina um processo verificando estritamente sua identidade `(PID, criacao_FILETIME/starttime)`.

    @param pid PID do processo a encerrar.
    @param filetime_esperado Identidade temporal capturada para o mesmo processo antes da chamada.
    @return None
    @throws RuntimeError Se a identidade divergir (PID reciclado) ou o término falhar com o processo ainda vivo.
    @llmdoc Impede encerrar processo errado caso o SO tenha reciclado o PID. Processo que já saiu não é erro.
    """
    if not eh_windows():
        terminar_processo_posix(pid, filetime_esperado)
        return
    tr = _transporte()
    acesso = tr.PROCESSO_CONSULTA_LIMITADA | 0x0001
    proc = tr._api.OpenProcess(acesso, False, int(pid))
    if not proc:
        return
    try:
        p, ft = tr._identidade(proc)
        if p != int(pid) or ft != int(filetime_esperado):
            raise RuntimeError(
                f"PID+FILETIME mismatch while releasing resident: {(p, ft)} != {(int(pid), int(filetime_esperado))}"
            )
        if not tr._api.TerminateProcess(proc, 1):
            if pid_listado(int(pid)):
                tr._falhar("TerminateProcess")
    finally:
        tr._api.CloseHandle(proc)


@dataclass
class ResidenteVivo:
    """Residente recém-subido e conferido.

    @llmdoc `estado` é a resposta do comando `estado` logo depois de `RESIDENTE pronto`.
    """

    processo: subprocess.Popen
    controle: str
    identidade: dict
    estado: dict
    pronto_s: float
    log: Path


def derrubar_residente_novo(processo: subprocess.Popen, controle: str, identidade: dict | None,
                            pronto: bool = False) -> None:
    """Derruba um residente recém-criado que não passou na conferência ou foi interrompido.

    @param processo Processo do residente.
    @param controle Nome do pipe/socket de controle.
    @param identidade Identidade lida (ou None, se nem isso deu).
    @param pronto True somente quando o residente já publicou `MARCA_PRONTO` e abriu o canal de controle.
    @return None
    @llmdoc Quando `pronto=True`, envia `encerrar` cooperativamente pelo canal de controle e aguarda até 15 s pela
            saída ordenada antes de escalar para término forçado. Em `pronto=False` (ainda carregando, sem socket)
            ou diante de `KeyboardInterrupt` repetido, protege o `kill()` contra novas interrupções para garantir que
            nenhum residente órfão fique segurando VRAM.
    """
    if processo.poll() is not None:
        return
    interrompido: BaseException | None = None
    if pronto and identidade is not None:
        try:
            comando_controle_residente(controle, identidade, {"comando": "encerrar"}, prazo=3.0)
            processo.wait(timeout=15.0)
        except KeyboardInterrupt as exc:
            interrompido = exc
        except Exception:
            pass
    if processo.poll() is None:
        try:
            if identidade is not None and interrompido is None:
                terminar_pid_verificado(processo.pid, int(identidade["criacao_FILETIME"]))
            else:
                processo.kill()
        except KeyboardInterrupt as exc:
            interrompido = exc
            try:
                processo.kill()
            except Exception:
                pass
        except Exception:
            try:
                processo.kill()
            except Exception:
                pass
    try:
        processo.wait(timeout=15.0)
    except KeyboardInterrupt as exc:
        interrompido = exc
        if processo.poll() is None:
            try:
                processo.kill()
                processo.wait(timeout=5.0)
            except Exception:
                pass
    except Exception:
        pass
    for _ in range(20):
        if not pid_listado(processo.pid):
            break
        try:
            time.sleep(0.5)
        except KeyboardInterrupt as exc:
            interrompido = exc
            if processo.poll() is None:
                try:
                    processo.kill()
                except Exception:
                    pass
            break
    if interrompido is not None:
        raise interrompido


def subir_residente(argv: list[str], controle: str, ambiente: dict, log: Path, *, creationflags: int,
                    gdn_esperado: int, sem_npu_esperado: bool = False,
                    cancelar: threading.Event | None = None) -> ResidenteVivo:
    """Sobe o residente, espera os pesos carregarem e confere o estado vivo.

    @param argv Argv completo do residente (o executável primeiro, com `controle=<controle>`).
    @param controle Nome do pipe de controle passado em `argv`.
    @param ambiente Ambiente do processo.
    @param log Arquivo do log (stdout e stderr do residente).
    @param creationflags Flags do `Popen` (`DETACHED_PROCESS`, `CREATE_NEW_PROCESS_GROUP`).
    @param gdn_esperado Modo `gdn_mxfp4` exigido no estado.
    @param cancelar Evento que interrompe a espera, ou None.
    @return ResidenteVivo Processo, identidade, estado e tempo até ficar pronto.
    @throws RuntimeError Saída precoce (com a cauda do log), prazo esgotado, carga cancelada, residente contaminado,
            Delta-E8M0 ou modo diferente do pedido. Em qualquer falha (ou Ctrl+C) o processo novo é derrubado antes de relançar.
    @llmdoc Lê o log a cada 0,5 s procurando `MARCA_PRONTO`; o estado vem do pipe de controle, com a identidade lida
            logo depois do `Popen`.
    """
    log.parent.mkdir(parents=True, exist_ok=True)
    inicio = time.perf_counter()
    with open(log, "wb") as arq_log:
        opcoes_popen: dict = dict(stdin=subprocess.DEVNULL, stdout=arq_log, stderr=subprocess.STDOUT,
                                  env=ambiente, close_fds=True)
        if eh_windows():
            opcoes_popen["creationflags"] = creationflags
        else:
            opcoes_popen["start_new_session"] = True
        processo = subprocess.Popen(argv, **opcoes_popen)
    identidade: dict | None = None
    pronto_visto = False
    try:
        try:
            identidade = obter_identidade_pid(processo.pid)
        except (OSError, ProcessLookupError):
            try:
                processo.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
            cauda = log.read_text(encoding="utf-8", errors="replace")[-2500:]
            raise RuntimeError(f"the resident exited prematurely ({processo.returncode}):\n{cauda}") from None
        limite = time.monotonic() + PRAZO_PRONTO_S
        while time.monotonic() < limite:
            if cancelar is not None and cancelar.is_set():
                raise RuntimeError("the load was cancelled because the server is stopping")
            if processo.poll() is not None:
                cauda = log.read_text(encoding="utf-8", errors="replace")[-2500:]
                raise RuntimeError(f"the resident exited prematurely ({processo.returncode}):\n{cauda}")
            if MARCA_PRONTO in log.read_text(encoding="utf-8", errors="replace"):
                pronto_visto = True
                pronto_s = time.perf_counter() - inicio
                estado = comando_controle_residente(controle, identidade, {"comando": "estado"}, prazo=15.0)
                if estado.get("contaminado"):
                    raise RuntimeError(f"the resident started contaminated: {estado}")
                if not estado.get("mxfp4_delta_e8m0"):
                    raise RuntimeError(f"the resident started without mxfp4_delta_e8m0=true: {estado}")
                if "gdn_mxfp4_modo" in estado and estado["gdn_mxfp4_modo"] != gdn_esperado:
                    raise RuntimeError(f"the resident started with gdn_mxfp4_modo={estado.get('gdn_mxfp4_modo')}, "
                                       f"expected {gdn_esperado}")
                if "sem_npu" in estado and bool(estado["sem_npu"]) != bool(sem_npu_esperado):
                    raise RuntimeError(f"the resident started with sem_npu={estado.get('sem_npu')}, "
                                       f"expected {bool(sem_npu_esperado)}")
                return ResidenteVivo(processo, controle, identidade, estado, pronto_s, log)
            time.sleep(0.5)
        raise RuntimeError(f"timed out after {PRAZO_PRONTO_S:.0f} s waiting for the resident to load the weights "
                           f"(log: {log})")
    except BaseException:
        derrubar_residente_novo(processo, controle, identidade, pronto=pronto_visto)
        raise


def linhas_carga(log: Path) -> list[str]:
    """Linhas do log que resumem a carga dos pesos.

    @param log Log do residente.
    @return list[str] Linhas que começam com `PREFIXOS_CARGA`.
    @llmdoc Vão para o registro (`carga_inicial`).
    """
    return [ln.strip() for ln in log.read_text(encoding="utf-8", errors="replace").splitlines()
            if ln.strip().startswith(PREFIXOS_CARGA)]


def opcoes_argv(argv: list[str]) -> dict[str, str]:
    """Mapa `chave -> valor` das opções `chave=valor` do argv do residente.

    @param argv Argv do residente.
    @return dict[str, str] Opções (sem o executável).
    @llmdoc Usado para montar o `contrato_carga` do registro a partir do próprio argv.
    """
    return dict(parte.split("=", 1) for parte in argv[1:] if "=" in parte)


def processo_posix_com_pesos(pesos: Path) -> int | None:
    """PID de um processo vivo que recebeu `pesos` na linha de comando, no Linux.

    @param pesos Pasta de pesos procurada.
    @return int | None PID, ou None sem nenhum; no Windows, sempre None.
    @llmdoc Acha o residente que ainda está carregando: o registro dele só é gravado depois de `RESIDENTE pronto`.
    """
    if eh_windows():
        return None
    alvo = pesos.resolve()
    for linha in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = [os.fsdecode(parte) for parte in linha.read_bytes().split(b"\0")]
            valor = opcoes_argv(argv).get("pesos")
            # `--weights` vai como foi escrito: o caminho relativo parte da pasta de trabalho do residente.
            if valor and Path(os.readlink(linha.with_name("cwd")), valor).resolve() == alvo:
                return int(linha.parent.name)
        except OSError:
            continue
    return None


def pastas_rocm_runtime(residente: Path | None = None) -> list[str]:
    """Pastas com as bibliotecas de runtime do ROCm desta máquina (`amdhip64`, `hiprtc`).

    @param residente `napkin-resident.exe` que vai rodar; no Windows, decide qual ROCm serve. Ignorado no Linux.
    @return list[str] No Windows, a pasta `bin` do ROCm com a `hiprtc` do motor (`rocm.para_rodar_windows`); no Linux,
            a `lib` de cada ROCm de `rocm.instalacoes()`, na ordem de preferência.
    @throws SystemExit No Windows, sem ROCm ou só com ROCm de outra série que não a do motor.
    @llmdoc O residente carrega o HIP do SDK com que foi compilado. No Linux o `rpath` do binário aponta para o ROCm de
            quem compilou; `LD_LIBRARY_PATH` com estas pastas é o que acha o HIP nos binários publicados e o
            `libhiprtc.so` no `dlopen`.
    """
    if not eh_windows():
        return list(dict.fromkeys(str(i.raiz / "lib") for i in rocm.instalacoes()))
    instalacao = rocm.para_rodar_windows(residente)
    if instalacao is not None:
        return [str(instalacao.raiz / "bin")]
    if residente is None or not rocm.instalacoes():
        raise SystemExit("ROCm not found: run installer\\install.ps1")
    versao = rocm.versao_do_motor(residente.parent)
    raise SystemExit(f"the engine in {residente.parent} was compiled with ROCm {versao or 'of another version'} and needs "
                     f"{rocm.hiprtc_do_motor(residente)}, which is not in any ROCm of this machine; "
                     f"{rocm.como_obter(residente.parent)}")


def residente_registrado_vivo(registro: Path) -> dict | None:
    """Lê um registro existente e diz se o residente dele ainda está vivo.

    @param registro Caminho do `compartilhado.json`.
    @return dict | None A identidade do residente vivo, ou None (sem registro ou processo encerrado).
    @throws SystemExit Registro ilegível: dizer que não há residente deixaria os pesos presos na GPU sem dono.
    @llmdoc Vivo = o PID existe e tem a mesma criação gravada (PID reciclado não conta, nem o de um processo que este
            usuário não pode consultar).
    """
    try:
        identidade = json.loads(registro.read_text(encoding="utf-8"))["identidade_servidor_controle"]
        pid = int(identidade["PID"])
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as erro:
        raise SystemExit(f"unreadable resident registry {registro} ({type(erro).__name__}: {erro}): stop the resident "
                         "process, if any, and delete this file") from None
    try:
        return identidade if obter_identidade_pid(pid) == identidade else None
    except OSError:
        return None


def consultar_residentes_vivos(pasta_dados: Path) -> dict[str, dict]:
    """Lista todos os processos `napkin-resident` atualmente vivos registrados em `pasta_dados`.

    @param pasta_dados Pasta `dados/residente`.
    @return dict[str, dict] Mapa `modelo_id -> dados_do_registro` (enriquecido com `caminho_registro`), sem duplicar
            o processo espelhado em `compartilhado.json`.
    @throws SystemExit Se algum arquivo de registro ativo estiver corrompido (`residente_registrado_vivo`).
    @llmdoc Varre primeiro `<modelo_id>.json` e por último `compartilhado.json` (para cargas legadas que ainda não
            gravaram `<modelo_id>.json`), deduplicando por `(PID, criacao_FILETIME)`.
    """
    if not pasta_dados.is_dir():
        return {}
    nomes_auxiliares = {
        NOME_REGISTRO,
        "energia-eco-sistema.json",
        "energia-antes-do-eco.json",
        "leases-eco.json",
        "fclk-npu-linux.json",
        "leases-fclk-npu-linux.json",
    }
    candidatos = sorted(
        arq for arq in pasta_dados.glob("*.json")
        if arq.is_file() and not arq.name.startswith(".") and arq.name not in nomes_auxiliares
    )
    legado = pasta_dados / NOME_REGISTRO
    if legado.is_file():
        candidatos.append(legado)
    vistos: set[tuple[int, int]] = set()
    vivos: dict[str, dict] = {}
    for arq in candidatos:
        identidade = residente_registrado_vivo(arq)
        if identidade is None:
            continue
        chave_proc = (int(identidade["PID"]), int(identidade["criacao_FILETIME"]))
        if chave_proc in vistos:
            continue
        try:
            dados = json.loads(arq.read_text(encoding="utf-8"))
        except (OSError, ValueError) as erro:
            raise SystemExit(f"unreadable resident registry {arq} ({type(erro).__name__}: {erro})") from None
        vistos.add(chave_proc)
        id_mod = str(dados.get("modelo") or arq.stem)
        vivos[id_mod] = {**dados, "caminho_registro": str(arq), "identidade_servidor_controle": identidade}
    return vivos


def consultar_residente(pasta_dados: Path, modelo_id: str | None = None) -> dict | None:
    """Consulta o registro de um residente vivo específico (`modelo_id`) ou o legado (`compartilhado.json`).

    @param pasta_dados Pasta `dados/residente`.
    @param modelo_id Identificador do modelo procurado, ou `None` para consultar o residente padrão/espelhado.
    @return dict | None Dicionário completo do registro vivo, ou `None` se não houver residente ativo para o alvo.
    """
    if modelo_id is not None:
        alvo = validar_identificador_registro_modelo(modelo_id)
        reg_modelo = caminho_registro_modelo(pasta_dados, alvo)
        ident = residente_registrado_vivo(reg_modelo)
        if ident is not None:
            dados = json.loads(reg_modelo.read_text(encoding="utf-8"))
            return {**dados, "caminho_registro": str(reg_modelo), "identidade_servidor_controle": ident}
        legado = pasta_dados / NOME_REGISTRO
        ident_leg = residente_registrado_vivo(legado)
        if ident_leg is not None:
            dados_leg = json.loads(legado.read_text(encoding="utf-8"))
            if str(dados_leg.get("modelo") or "").lower() == alvo.lower():
                return {**dados_leg, "caminho_registro": str(legado), "identidade_servidor_controle": ident_leg}
        return None
    legado = pasta_dados / NOME_REGISTRO
    ident_leg = residente_registrado_vivo(legado)
    if ident_leg is not None:
        dados_leg = json.loads(legado.read_text(encoding="utf-8"))
        return {**dados_leg, "caminho_registro": str(legado), "identidade_servidor_controle": ident_leg}
    todos = consultar_residentes_vivos(pasta_dados)
    return next(iter(todos.values()), None)


def motivo_inutilizado(pasta_dados: Path, dados: dict) -> str | None:
    """Motivo gravado por um residente que segura os pesos mas não aceita mais nenhuma sessão.

    @param pasta_dados Pasta `dados/residente`, onde ficam os logs.
    @param dados Registro do residente vivo.
    @return str | None Motivo, ou None para o residente que aceita sessões ou cujo log não existe mais.
    @llmdoc Depois de um erro de GPU, o processo continua vivo e o canal nunca mais abre, o que visto de fora é igual a um
            residente saudável ocupado por outro servidor. Só o log distingue os dois (`MARCA_INUTILIZADO`), e é achado pelo
            nome do canal, único por carga.
    """
    for log in sorted(pasta_dados.glob(f"resident-{dados['modelo']}-*.log"), reverse=True):
        texto = log.read_text(encoding="utf-8", errors="replace")
        if dados["controle"] in texto:
            return next((linha.partition("motivo=")[2] for linha in texto.splitlines()
                         if MARCA_INUTILIZADO.fullmatch(linha)), None)
    return None


def _sincronizar_espelho_legado(pasta_dados: Path, preferido: dict | None = None) -> None:
    """Mantém `compartilhado.json` sincronizado com um residente vivo ou remove-o quando nenhum resta.

    @param pasta_dados Pasta `dados/residente`.
    @param preferido Conteúdo de registro recém-subido para espelhar diretamente, ou `None` para reconciliar pelos
           `<modelo_id>.json` vivos restantes.
    @return None
    @llmdoc Garante que chamadas legadas sem `--model` sempre enxerguem um `compartilhado.json` válido enquanto houver
            ao menos um residente vivo, sem jamais apagar `<outro_modelo>.json`.
    """
    legado = pasta_dados / NOME_REGISTRO
    if preferido is not None:
        copia = {k: v for k, v in preferido.items() if k != "caminho_registro"}
        gravar_texto_atomico(legado, json.dumps(copia, indent=2, ensure_ascii=False) + "\n")
        return
    if residente_registrado_vivo(legado) is not None:
        return
    vivos = consultar_residentes_vivos(pasta_dados)
    if not vivos:
        legado.unlink(missing_ok=True)
        return
    escolhido = next(iter(vivos.values()))
    copia = {k: v for k, v in escolhido.items() if k != "caminho_registro"}
    gravar_texto_atomico(legado, json.dumps(copia, indent=2, ensure_ascii=False) + "\n")


def rodar_residente(argv: list[str], *, modelo: dict, pasta_dados: Path, motor_dll: str, gdn_mxfp4: int,
                    primeiro_plano: bool, modo_eco: bool = False,
                    aplicar_potencia_sistema: bool = False,
                    limite_potencia_eco_w: int | None = None,
                    instancia_lease_carga_eco: str | None = None,
                    instancia_lease_carga_fclk: str | None = None,
                    sem_npu: bool = False,
                    aviso_sem_npu: str | None = None,
                    atualizar_espelho_legado: bool = True,
                    cancelar: threading.Event | None = None) -> int:
    """Sobe o residente de `napkin resident`, grava `<modelo_id>.json` (e espelha `compartilhado.json`) e o mantém vivo.

    @param argv Argv do residente (de `argv_residente`), com `controle=`, `pesos=` e `contexto=`.
    @param modelo Entrada do catálogo do modelo carregado.
    @param pasta_dados Pasta `dados\\residente` (registros por modelo, espelho legado e logs).
    @param motor_dll DLL do motor do mesmo build (`kernels\\<id>\\napkin-engine.dll`), gravada no registro.
    @param gdn_mxfp4 Modo `gdn_mxfp4` pedido (0 no modo normal).
    @param primeiro_plano Verdadeiro com `--foreground`: a CLI fica com o residente até o Ctrl+C.
    @param modo_eco Verdadeiro quando o residente foi iniciado com `--eco-mode` (`< 40 W`).
    @param aplicar_potencia_sistema Verdadeiro quando `--apply-system-power` alterou o modo de energia do SO.
    @param limite_potencia_eco_w Teto de potência em Watts aplicado para `--eco-mode`, ou None.
    @param instancia_lease_carga_eco Token transitório em `leases-eco.json` removido assim que `<modelo_id>.json` é gravado.
    @param sem_npu Verdadeiro quando o residente sobe em modo somente-GPU (`--no-npu`).
    @param aviso_sem_npu Mensagem opcional do banner de segurança AGESA/PMFW, ou None.
    @param atualizar_espelho_legado Verdadeiro para espelhar este residente em `compartilhado.json`.
    @param cancelar O de `subir_residente`.
    @return int 0 com o residente pronto em segundo plano ou encerrado pelo Ctrl+C; o código do residente se ele sair
            sozinho em primeiro plano.
    @throws SystemExit Residente deste mesmo modelo ainda vivo, ROCm SDK ausente ou falha na subida (com o log).
    @llmdoc Cada modelo grava o seu próprio `dados/residente/<modelo_id>.json`, permitindo múltiplos processos
            `napkin-resident` co-residentes simultâneos sem sobrescrever o JSON dos demais modelos, enquanto
            `compartilhado.json` continua espelhado de forma atômica para compatibilidade com chamadas legadas sem
            `--model`.
    """
    modelo_id = validar_identificador_registro_modelo(str(modelo["id"]))
    registro = caminho_registro_modelo(pasta_dados, modelo_id)
    existente = consultar_residente(pasta_dados, modelo_id)
    if existente is not None:
        ident_exist = existente["identidade_servidor_controle"]
        arq_exist = existente.get("caminho_registro", str(registro))
        raise SystemExit(f"a resident is already running for {modelo_id} (PID {ident_exist['PID']}, "
                         f"registry {arq_exist}): unload it first with 'napkin resident --stop'")
    opcoes = opcoes_argv(argv)
    sem_npu_efetivo = bool(sem_npu or opcoes.get("sem_npu") in ("1", "sim", "true"))
    controle = opcoes["controle"]
    ambiente = os.environ.copy()
    rocm_dirs = pastas_rocm_runtime(Path(argv[0]))
    if eh_windows():
        ambiente["PATH"] = os.pathsep.join(rocm_dirs + [ambiente.get("PATH", "")])
    elif rocm_dirs:
        atual_ld = ambiente.get("LD_LIBRARY_PATH", "")
        ambiente["LD_LIBRARY_PATH"] = os.pathsep.join(rocm_dirs + ([atual_ld] if atual_ld else []))
    ambiente["GPU_RESOURCE_CACHE_SIZE"] = "0"
    log = pasta_dados / f"resident-{modelo_id}-{datetime.datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}.log"
    etiqueta_carga = " (GPU-only, --no-npu)" if sem_npu_efetivo else ""
    print(f"Loading {modelo['name']}{etiqueta_carga} on the GPU (log: {log}) ...", flush=True)
    try:
        flags = CREATE_NEW_PROCESS_GROUP if primeiro_plano else DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
        vivo = subir_residente(argv, controle, ambiente, log, creationflags=flags,
                               gdn_esperado=gdn_mxfp4, sem_npu_esperado=sem_npu_efetivo, cancelar=cancelar)
    except RuntimeError as erro:
        raise SystemExit(f"napkin resident: {erro}") from None
    try:
        conteudo = {
            "controle": controle,
            "identidade_servidor_controle": vivo.identidade,
            "contrato_carga": {"pesos": opcoes["pesos"], "contexto": opcoes["contexto"]},
            "comando_residente": argv,
            "residente_exe": argv[0],
            "residente_exe_sha256": hashlib.sha256(Path(argv[0]).read_bytes()).hexdigest(),
            "motor_dll": motor_dll,
            "modelo": modelo["id"],
            "modo_eco": bool(modo_eco),
            "aplicar_potencia_sistema": bool(aplicar_potencia_sistema),
            "limite_potencia_eco_w": limite_potencia_eco_w,
            "sem_npu": sem_npu_efetivo,
            "aviso_sem_npu": aviso_sem_npu,
            "estado": vivo.estado,
            "pronto_s": vivo.pronto_s,
            "carga_inicial": linhas_carga(log),
        }
        texto_json = json.dumps(conteudo, indent=2, ensure_ascii=False) + "\n"
        gravar_texto_atomico(registro, texto_json)
        if atualizar_espelho_legado:
            _sincronizar_espelho_legado(pasta_dados, conteudo)
        if instancia_lease_carga_eco is not None:
            from . import energia as modulo_energia
            modulo_energia.remover_detentor_lease_eco(pasta_dados, instancia_lease_carga_eco)
        if instancia_lease_carga_fclk is not None:
            from . import seguranca_npu as modulo_seguranca_npu
            modulo_seguranca_npu.remover_detentor_lease_fclk_linux(pasta_dados, instancia_lease_carga_fclk)
    except BaseException:
        registro.unlink(missing_ok=True)
        derrubar_residente_novo(vivo.processo, controle, vivo.identidade, pronto=True)
        raise
    _dizer(f"Resident ready in {vivo.pronto_s:.1f} s (PID {vivo.identidade['PID']}). Registry: {registro}")
    if not primeiro_plano:
        flag_eco = (
            " --eco-mode --apply-system-power"
            if (modo_eco and aplicar_potencia_sistema)
            else (" --eco-mode" if modo_eco else "")
        )
        _dizer("The weights stay on the GPU in the background. Next: napkin serve --model "
               f"{modelo['id']}{flag_eco}   (unload with: napkin resident --stop)")
        return 0
    print("Keep this window open; press Ctrl+C to unload the weights.", flush=True)
    return manter_ate_interromper(vivo, registro, restaurar_eco=bool(modo_eco))


def _dizer(texto: str) -> None:
    """Escreve uma linha no stdout, sem que a saída fechada impeça o residente de parar.

    @param texto Linha.
    """
    with contextlib.suppress(OSError, ValueError):
        print(texto, flush=True)


def _encerrar_processo_residente_registrado(registro: Path, dados: dict, vivo: dict) -> None:
    """Envia `encerrar` pelo canal de controle e garante o término verificado de um único processo residente.

    @param registro Arquivo JSON principal deste residente (removido após confirmação de saída).
    @param dados Conteúdo lido do registro.
    @param vivo Identidade `{PID, criacao_FILETIME}` já validada viva.
    @return None
    @throws SystemExit Se o processo continuar vivo após o encerramento pelo pipe e `terminar_pid_verificado`.
    """
    pid = int(vivo["PID"])
    modelo_nome = dados.get("modelo")
    sufixo_mod = f" [{modelo_nome}]" if modelo_nome else ""
    _dizer(f"Unloading the weights (resident PID {pid}{sufixo_mod}) ...")
    prazo_saida = 60.0
    try:
        resposta = comando_controle_residente(dados["controle"], vivo, {"comando": "encerrar"}, prazo=8.0)
        _dizer(f"Resident reply: {resposta}")
    except Exception as erro:
        _dizer(f"Control pipe unavailable ({erro}); terminating the verified process.")
        prazo_saida = 0.0
    limite = time.monotonic() + prazo_saida
    while pid_listado(pid) and time.monotonic() < limite:
        time.sleep(0.5)
    if pid_listado(pid):
        try:
            terminar_pid_verificado(pid, int(vivo["criacao_FILETIME"]))
        except OSError as erro:
            _dizer(f"TerminateProcess refused ({erro}); waiting for the resident to exit.")
        limite = time.monotonic() + 15.0
        while True:
            try:
                ainda_mesmo = obter_identidade_pid(pid) == vivo
            except OSError:
                ainda_mesmo = False
            if not ainda_mesmo or time.monotonic() >= limite:
                break
            time.sleep(0.5)
        try:
            ainda_vivo = obter_identidade_pid(pid) == vivo
        except OSError:
            ainda_vivo = False
        if ainda_vivo:
            raise SystemExit(f"the resident (PID {pid}) is still running after the stop")
    registro.unlink(missing_ok=True)


def _restaurar_eco_se_nenhum_vivo(pasta_dados: Path, *, restaurar_energia_eco: bool = True) -> None:
    """Restaura limites de potência `--eco-mode` apenas quando nenhum residente nem `serve` co-residente vivo permanece em eco.

    @param pasta_dados Pasta `dados/residente`.
    @param restaurar_energia_eco Falso quando o coordenador externo gerencia leases refcounted de energia.
    @return None
    """
    if not restaurar_energia_eco:
        return
    from . import energia as modulo_energia
    if modulo_energia.algum_detentor_eco_externo_vivo(pasta_dados, pasta_residente=pasta_dados):
        return
    modulo_energia.restaurar_potencia_eco(pasta_dados)


def _restaurar_fclk_npu_se_nenhum_vivo(
    pasta_dados: Path, *, permitir_sudo_interativo: bool = False
) -> None:
    """Restaura o DPM do `FCLK` no Linux quando nenhum residente NPU nem carga NPU concorrente permanece vivo.

    @param pasta_dados Pasta `dados/residente`.
    @param permitir_sudo_interativo Verdadeiro apenas em `napkin resident --stop` interativo.
    @return None
    """
    if eh_windows():
        return
    from . import seguranca_npu as modulo_seguranca_npu
    modulo_seguranca_npu.restaurar_fclk_npu_se_nenhum_vivo(
        pasta_dados,
        pasta_residente=pasta_dados,
        permitir_sudo_interativo=permitir_sudo_interativo,
    )


def parar_residente(pasta_dados: Path, modelo_id: str | None = None, *,
                    restaurar_energia_eco: bool = True,
                    permitir_sudo_interativo: bool = False) -> int:
    """Descarrega um residente específico (`modelo_id`) ou todos os residentes registrados (`modelo_id=None`).

    @param pasta_dados Pasta `dados\\residente`.
    @param modelo_id Identificador opcional do modelo a descarregar sem afetar outros residentes co-residentes; `None`
           encerra todos os residentes registrados (comportamento legado de `napkin resident --stop`).
    @param restaurar_energia_eco Verdadeiro para restaurar o teto de potência `--eco-mode` quando nenhum residente eco
           permanecer ativo.
    @param permitir_sudo_interativo Verdadeiro apenas quando invocado diretamente por `napkin resident --stop` na CLI;
           falso em descargas automáticas de `napkin serve` para nunca bloquear o roteador esperando senha.
    @return int 0 com o(s) residente(s) encerrado(s) ou quando nenhum estava vivo.
    @throws SystemExit Se algum residente alvo continuar vivo depois do encerramento pelo pipe e do término verificado.
    @llmdoc Ao parar um único `modelo_id`, remove apenas `<modelo_id>.json` e reconcilia `compartilhado.json` para
            apontar a outro residente co-residente ainda vivo (ou remove `compartilhado.json` se nenhum restar), sem
            tocar nos processos nem nos registros dos outros modelos.
    """
    legado = pasta_dados / NOME_REGISTRO
    if modelo_id is not None:
        alvo = validar_identificador_registro_modelo(modelo_id)
        reg_modelo = caminho_registro_modelo(pasta_dados, alvo)
        info = consultar_residente(pasta_dados, alvo)
        if info is None:
            reg_modelo.unlink(missing_ok=True)
            _sincronizar_espelho_legado(pasta_dados)
            _restaurar_eco_se_nenhum_vivo(pasta_dados, restaurar_energia_eco=restaurar_energia_eco)
            _restaurar_fclk_npu_se_nenhum_vivo(
                pasta_dados, permitir_sudo_interativo=permitir_sudo_interativo
            )
            _dizer(f"No resident for {alvo} is running.")
            return 0
        ident_alvo = info["identidade_servidor_controle"]
        arq_principal = Path(info.get("caminho_registro", str(reg_modelo)))
        _encerrar_processo_residente_registrado(arq_principal, info, ident_alvo)
        reg_modelo.unlink(missing_ok=True)
        if legado.is_file():
            ident_leg = residente_registrado_vivo(legado)
            if ident_leg is None or ident_leg == ident_alvo:
                legado.unlink(missing_ok=True)
        _sincronizar_espelho_legado(pasta_dados)
        _restaurar_eco_se_nenhum_vivo(pasta_dados, restaurar_energia_eco=restaurar_energia_eco)
        _restaurar_fclk_npu_se_nenhum_vivo(
            pasta_dados, permitir_sudo_interativo=permitir_sudo_interativo
        )
        _dizer("Resident stopped.")
        return 0

    vivos = consultar_residentes_vivos(pasta_dados)
    if pasta_dados.is_dir():
        for arq in pasta_dados.glob("*.json"):
            if arq.is_file() and not arq.name.startswith(".") and residente_registrado_vivo(arq) is None:
                arq.unlink(missing_ok=True)
    if not vivos:
        legado.unlink(missing_ok=True)
        _restaurar_eco_se_nenhum_vivo(pasta_dados, restaurar_energia_eco=restaurar_energia_eco)
        _restaurar_fclk_npu_se_nenhum_vivo(
            pasta_dados, permitir_sudo_interativo=permitir_sudo_interativo
        )
        _dizer("No resident is running.")
        return 0
    for id_mod, info in vivos.items():
        arq_principal = Path(info.get("caminho_registro", str(pasta_dados / f"{id_mod}.json")))
        _encerrar_processo_residente_registrado(arq_principal, info, info["identidade_servidor_controle"])
        (pasta_dados / f"{id_mod}.json").unlink(missing_ok=True)
    legado.unlink(missing_ok=True)
    _restaurar_eco_se_nenhum_vivo(pasta_dados, restaurar_energia_eco=restaurar_energia_eco)
    _restaurar_fclk_npu_se_nenhum_vivo(
        pasta_dados, permitir_sudo_interativo=permitir_sudo_interativo
    )
    _dizer("Resident stopped.")
    return 0


def manter_ate_interromper(vivo: ResidenteVivo, registro: Path, *, restaurar_eco: bool = False) -> int:
    """Espera o residente sair ou o Ctrl+C, encerrando pelo pipe no segundo caso.

    @param vivo Residente subido.
    @param registro Registro `<modelo_id>.json` a apagar na saída.
    @param restaurar_eco Verdadeiro para restaurar o teto de potência anterior ao sair se nenhum outro eco seguir vivo.
    @return int 0 no encerramento pedido; o código do residente se ele sair sozinho.
    @llmdoc Ctrl+C e Ctrl+Break viram KeyboardInterrupt (o Ctrl+Break é o que chega a um console sem foco ou a um
            grupo de processo, como num teste automatizado). Na saída, remove o registro deste modelo e reconcilia o
            espelho `compartilhado.json`.
    """
    def interromper(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, interromper)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, interromper)
    try:
        while True:
            try:
                codigo = vivo.processo.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                continue
            cauda = vivo.log.read_text(encoding="utf-8", errors="replace")[-2500:]
            print(f"napkin resident: the resident exited on its own ({codigo}):\n{cauda}", flush=True)
            return codigo
    except KeyboardInterrupt:
        _dizer("Unloading the weights ...")
        try:
            resposta = comando_controle_residente(vivo.controle, vivo.identidade, {"comando": "encerrar"}, prazo=8.0)
            _dizer(f"Resident reply: {resposta}")
        except Exception as erro:
            _dizer(f"Control pipe unavailable ({erro}); terminating the verified process.")
        try:
            vivo.processo.wait(timeout=60.0)
        except subprocess.TimeoutExpired:
            terminar_pid_verificado(vivo.processo.pid, int(vivo.identidade["criacao_FILETIME"]))
            vivo.processo.wait(timeout=15.0)
        _dizer("Resident stopped.")
        return 0
    finally:
        pasta_dados = registro.parent
        registro.unlink(missing_ok=True)
        legado = pasta_dados / NOME_REGISTRO
        if legado.is_file():
            try:
                ident_leg = residente_registrado_vivo(legado)
            except SystemExit:
                ident_leg = None
            if ident_leg is None or ident_leg == vivo.identidade:
                legado.unlink(missing_ok=True)
        _sincronizar_espelho_legado(pasta_dados)
        if restaurar_eco:
            _restaurar_eco_se_nenhum_vivo(pasta_dados, restaurar_energia_eco=True)
        _restaurar_fclk_npu_se_nenhum_vivo(pasta_dados)
