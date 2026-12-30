"""Atualização seletiva da instalação existente, sem executar o instalador nem baixar pesos.

A preparação ocorre com o servidor de pé. O diário guarda o que precisa voltar antes da parada;
se uma etapa falhar, a próxima execução retoma a atualização em vez de esquecer a sessão.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import urllib.request
from collections.abc import Iterator

from . import pacote, release
from .plataforma import eh_windows, nomes_artefatos_build

RAIZ = Path(__file__).resolve().parent.parent
PASTA = RAIZ / 'dados' / 'update'
REPOSITORIO = 'https://github.com/mavizao/napkin'
API = 'https://api.github.com/repos/mavizao/napkin'
HTTP = 'llm-http-server'


def _versao(texto: str) -> tuple[int, ...]:
    if not re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+', texto):
        raise ValueError(f'Expected a stable release number, got {texto!r}')
    return tuple(map(int, texto.split('.')))


def _json(url: str) -> dict:
    pedido = urllib.request.Request(url, headers={'User-Agent': 'NAPKIN-updater', 'Accept': 'application/json'})
    with urllib.request.urlopen(pedido, timeout=30) as resposta:
        return json.load(resposta)


def _git(*args: str) -> str:
    """O produto usa o Git instalado pelo usuário, sempre no clone que iniciou o comando."""
    ambiente = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    ambiente['GIT_TERMINAL_PROMPT'] = '0'
    retorno = subprocess.run(['git', *args], cwd=RAIZ, env=ambiente, check=True,
                             stdout=subprocess.PIPE, encoding='utf-8', errors='replace')
    return retorno.stdout.strip()


def _base_limpa() -> str:
    if not (RAIZ / '.git').exists() or not shutil.which('git'):
        raise ValueError('Updating NAPKIN source requires a Git clone and Git on PATH. No files were replaced.')
    if Path(_git('rev-parse', '--show-toplevel')).resolve() != RAIZ:
        raise ValueError('Unexpected Git checkout root.')
    if _git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Local changes to tracked files. Commit or move them before updating NAPKIN.')
    return _git('rev-parse', 'HEAD')


def _pip(*args: str) -> None:
    subprocess.run([sys.executable, '-I', '-m', 'pip', '--isolated', '--disable-pip-version-check',
                    '--no-input', *args], cwd=RAIZ, check=True)


def _versao_http() -> str | None:
    try:
        return importlib.metadata.version(HTTP)
    except importlib.metadata.PackageNotFoundError:
        return None


def _projeto(pasta: Path) -> dict:
    with (pasta / 'pyproject.toml').open('rb') as arquivo:
        return tomllib.load(arquivo)


def _codigo(temporaria: Path) -> tuple[dict, Path]:
    """Resolve apenas releases estáveis. Nunca acompanha main nem tags avulsas dos motores."""
    atual = _projeto(RAIZ)['project']['version']
    dados = _json(f'{API}/releases/latest')
    tag = dados['tag_name']
    if dados.get('draft') or dados.get('prerelease') or not tag.startswith('v'):
        raise ValueError('GitHub did not return a stable NAPKIN release.')
    if _versao(tag[1:]) <= _versao(atual):
        print(f'NAPKIN {atual}: up to date')
        return {}, RAIZ
    base = _base_limpa()
    destino = _json(f'{API}/commits/{tag}')['sha']
    if not re.fullmatch(r'[0-9a-f]{40}', destino):
        raise ValueError('Invalid GitHub commit ID.')
    print(f'NAPKIN {atual} -> {tag[1:]} ({destino[:12]})', flush=True)
    # No mutable remote or branch from the clone is used as an update source.
    _git('fetch', '--no-tags', '--no-write-fetch-head', REPOSITORIO + '.git', f'refs/tags/{tag}')
    _git('merge-base', '--is-ancestor', base, destino)
    previa = temporaria / 'metadata'
    for caminho in ['pyproject.toml', 'requirements.txt', 'models/catalog.json']:
        arquivo = previa / caminho
        arquivo.parent.mkdir(parents=True, exist_ok=True)
        arquivo.write_text(_git('show', f'{destino}:{caminho}'), encoding='utf-8')
    if _projeto(previa)['project']['version'] != tag[1:]:
        raise ValueError('GitHub tag and NAPKIN version disagree.')
    return {'base': base, 'destino': destino, 'tag': tag}, previa


def _motores(codigo: dict, previa: Path) -> list[tuple[str, dict]]:
    """Considere só motores instalados, uma vez por família (inclusive as variantes importadas)."""
    motores = []
    catalogo = json.loads((previa / 'models/catalog.json').read_text(encoding='utf-8'))
    for modelo in catalogo['modelos']:
        if modelo.get('status') != 'production':
            continue
        nome = modelo['id']
        if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', nome):
            raise ValueError('Invalid model ID in the release catalog.')
        destino = RAIZ / 'kernels' / nome
        if not any((destino / arq).is_file() for arq in (*nomes_artefatos_build(), pacote.NOME_RECIBO)):
            continue
        if destino.resolve() != destino:
            raise ValueError(f'Refusing to replace a linked engine folder: {destino}')
        molde = (json.loads(_git('show', f"{codigo['destino']}:models/engines/{nome}.json"))
                 if codigo else pacote.carregar_molde(nome))
        if molde['modelo'] != nome:
            raise ValueError(f'Engine manifest mismatch: {nome}')
        alvo = molde.get('release', {}).get(release.sistema_atual())
        if not alvo:
            raise ValueError(f'No prebuilt engine for {nome} on this platform.')
        faltas = pacote.conferir_pacote({**molde, 'visao': None}, destino)
        local = release.build_local(destino)
        # O recibo de build é compartilhado entre plataformas. Compare os executáveis desta plataforma.
        diferentes = not local and any(not (destino / arq).is_file()
                                        or pacote.sha256_arquivo(destino / arq) != alvo['binarios'][arq]
                                        for arq in nomes_artefatos_build())
        if codigo:
            anterior = RAIZ / 'models' / 'engines' / f'{nome}.json'
            if anterior.is_file():
                antigos = json.loads(anterior.read_text(encoding='utf-8')).get('artefatos', [])
                if antigos != molde.get('artefatos', []):
                    faltas.append('updated engine artifacts')
        if not faltas and not diferentes:
            print(f'{nome}: ' + ('keeping local build' if local else 'up to date'))
            continue
        motivo = release._recusa_binarios(alvo, modelo_id=nome)
        if motivo and not local:
            raise ValueError(f'{nome}: {motivo}. The running installation was not changed.')
        print(f"{nome}: {alvo['tag']} ({sum(p['bytes'] for p in alvo['partes']) / 1e6:.1f} MB)")
        motores.append((nome, molde))
    return motores


def _python(previa: Path, temporaria: Path, simular: bool) -> list[str]:
    """Use o resolvedor do pip para respeitar Python, plataforma, restrições e versões retiradas do PyPI."""
    indice = 'https://pypi.org/simple'
    requisitos = previa / 'requirements.txt'
    http = next(l.strip() for l in requisitos.read_text(encoding='utf-8').splitlines()
                if re.match(r'^llm-http-server(?:[<>=!~; ]|$)', l))
    relatorio = temporaria / 'pip.json'
    opcoes = ['install', '--index-url', indice, '--only-binary=:all:', '--dry-run', '--quiet', '--report', str(relatorio)]
    _pip(*opcoes, '--upgrade', '--no-deps', http)
    candidatos = json.loads(relatorio.read_text(encoding='utf-8'))['install']
    versao_http = _versao_http()
    if candidatos:
        nova = candidatos[0]['metadata']['version']
        if versao_http and _versao(nova) < _versao(versao_http):
            raise ValueError('Refusing to downgrade llm-http-server.')
        http = f'{HTTP}=={nova}'
    else:
        print(f'{HTTP} {versao_http}: up to date')
        if previa == RAIZ:
            return []
    _pip(*opcoes, '-r', str(requisitos), http)
    pendentes = []
    for item in json.loads(relatorio.read_text(encoding='utf-8'))['install']:
        meta = item['metadata']
        info = item['download_info']
        sha = info['archive_info']['hashes']['sha256']
        if not re.fullmatch('[0-9a-f]{64}', sha) or not info['url'].startswith('https://files.pythonhosted.org/'):
            raise ValueError('Expected a SHA-256 pinned PyPI wheel.')
        print(f"{meta['name']} -> {meta['version']}", flush=True)
        pendentes.append(f"{meta['name']}=={meta['version']} --hash=sha256:{sha}")
    if not simular:
        rodas = temporaria / 'wheels'
        rodas.mkdir()
        if pendentes:
            fixadas = temporaria / 'requirements.lock'
            fixadas.write_text('\n'.join(pendentes) + '\n', encoding='utf-8')
            _pip('download', '--index-url', indice, '--only-binary=:all:', '--no-deps', '--require-hashes',
                 '-r', str(fixadas), '-d', str(rodas))
        if previa != RAIZ:
            _pip('download', '--index-url', indice, '--only-binary=:all:', '-d', str(rodas),
                 *_projeto(previa)['build-system']['requires'], 'wheel')
    return pendentes


@contextlib.contextmanager
def _trava() -> Iterator[None]:
    PASTA.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (PASTA / 'update.lock').open('a+b') as arq:
        try:
            if eh_windows():
                import msvcrt
                arq.seek(0)
                msvcrt.locking(arq.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(arq.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as erro:
            raise ValueError('Another update is running or the update lock is unavailable.') from erro
        yield


def _preparar(temporaria: Path, simular: bool) -> dict | None:
    codigo, previa = _codigo(temporaria)
    motores = _motores(codigo, previa)
    python = _python(previa, temporaria, simular)
    if not (codigo or motores or python):
        print('Nothing to update. No processes were stopped.')
        return None
    if simular:
        print('Dry run. No packages installed or processes stopped.')
        return None
    for nome, molde in motores:
        alvo = molde['release'][release.sistema_atual()]
        extraido = release._baixar_e_extrair(nome, molde, alvo, PASTA / 'engines' / nome)
        if not release._extraido_integro(extraido, molde, alvo):
            raise ValueError(f'Invalid engine payload for {nome}.')
    if codigo and _base_limpa() != codigo['base']:
        raise ValueError('The installation changed during download. Run napkin update again.')
    return {'codigo': codigo, 'motores': [nome for nome, _ in motores], 'python': python,
            'pasta': temporaria.name, 'fase': 'preparado'}


def _diretorio(plano: dict) -> Path:
    nome = plano['pasta']
    if not re.fullmatch(r'run-[a-zA-Z0-9_-]+', nome) or (PASTA / nome).resolve() != PASTA / nome:
        raise ValueError('Invalid NAPKIN update staging directory.')
    return PASTA / nome


def _aplicar_python(plano: dict) -> None:
    pasta = _diretorio(plano)
    rodas = pasta / 'wheels'
    local = ['install', '--no-index', '--find-links', str(rodas), '--no-deps']
    if plano['python']:
        lista = pasta / 'requirements.lock'
        if lista.read_text(encoding='utf-8').splitlines() != plano['python']:
            raise ValueError('Staged Python dependencies changed after download.')
        _pip(*local, '--require-hashes', '-r', str(lista))
    if plano['codigo']:
        # The root launcher is a copy of the entry point, not pip's executable. Never rewrite a running .exe.
        _pip(*local, '--editable', str(RAIZ))
    _pip('check')


def _instalar_motores(estado: dict) -> None:
    """Reabre os moldes com a CLI nova e usa a instalação transacional já utilizada pelo pull."""
    from . import cli
    from .estado_atualizacao import gravar_estado
    plano = estado['plano']
    while plano['motores']:
        nome = plano['motores'][0]
        if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', nome):
            raise ValueError('Invalid engine name in the update plan.')
        molde = pacote.carregar_molde(nome)
        destino = RAIZ / 'kernels' / nome
        if destino.resolve() != destino:
            raise ValueError(f'Invalid engine directory: {destino}')
        alvo = molde['release'][release.sistema_atual()]
        extraido = PASTA / 'engines' / nome / 'extraido'
        if not release._extraido_integro(extraido, molde, alvo):
            raise ValueError(f'The staged engine package for {nome} changed after verification.')
        local = release.build_local(destino)
        if not local:
            release._instalar_binarios_release(nome, extraido, destino, alvo['binarios'])
        pacote.instalar_pacote(nome, extraido, destino, cli.pasta_pesos_raiz() / nome, com_visao=False)
        cli.preparar_rocm([nome])
        faltas = pacote.conferir_pacote({**molde, 'visao': None}, destino)
        if faltas:
            raise ValueError(f'Incomplete engine {nome}: {faltas[0]}')
        if not release.build_local(destino):
            for arquivo, sha in molde['release'][release.sistema_atual()]['binarios'].items():
                if pacote.sha256_arquivo(destino / arquivo) != sha:
                    raise ValueError(f'Installed binary does not match this release: {nome}/{arquivo}')
        plano['motores'].pop(0)
        gravar_estado(RAIZ, estado)


def _concluir(estado: dict) -> None:
    from . import estado_atualizacao as processos
    plano = estado['plano']
    if plano['fase'] == 'motores':
        _instalar_motores(estado)
        plano['fase'] = 'restaurar'
        processos.gravar_estado(RAIZ, estado)
    if plano['fase'] != 'restaurar':
        raise ValueError('Unexpected NAPKIN update state.')
    processos.restaurar(RAIZ, estado)
    processos.limpar_estado(RAIZ)
    print('Update complete. Previous service state verified.', flush=True)


def _executar(estado: dict) -> None:
    from . import estado_atualizacao as processos
    plano = estado['plano']
    pasta = _diretorio(plano)
    codigo = plano['codigo']
    if plano['fase'] in ('preparado', 'instalar'):
        if codigo and _base_limpa() not in (codigo['base'], codigo['destino']):
            raise ValueError('The Git revision changed since the update was prepared.')
        processos.parar(RAIZ, estado, somente_servidor=not codigo and not plano['motores'])
        plano['fase'] = 'instalar'
        processos.gravar_estado(RAIZ, estado)
        if codigo:
            _git('merge', '--ff-only', '--no-overwrite-ignore', codigo['destino'])
            if _git('rev-parse', 'HEAD') != codigo['destino']:
                raise ValueError('Could not verify the new NAPKIN revision.')
        _aplicar_python(plano)
        plano['fase'] = 'motores'
        processos.gravar_estado(RAIZ, estado)
    # A fresh interpreter must see the new package, CLI, engine manifests and DLL loader.
    subprocess.run([sys.executable, '-I', '-m', 'napkin.atualizar', estado['retorno']], cwd=RAIZ, check=True)
    if pasta.exists():
        shutil.rmtree(pasta)


def atualizar(argumentos: argparse.Namespace) -> int:
    """Planeja, prepara, troca e restaura. Nunca inicia uma sessão que não estivesse ativa."""
    from . import estado_atualizacao as processos
    try:
        if Path(sys.prefix).resolve() != (RAIZ / '.venv').resolve():
            raise ValueError('Run update with the launcher of this NAPKIN installation (.venv).')
        with _trava():
            estado = processos.ler_estado(RAIZ)
            if estado is not None:
                if argumentos.dry_run:
                    raise ValueError('An update was interrupted. Run napkin update to resume it.')
                print('Resuming the interrupted update.', flush=True)
            else:
                temporaria = Path(tempfile.mkdtemp(prefix='run-', dir=PASTA))
                try:
                    plano = _preparar(temporaria, argumentos.dry_run)
                    if plano is None:
                        return 0
                    estado = processos.capturar(RAIZ)
                    estado['plano'] = plano
                    processos.gravar_estado(RAIZ, estado)
                finally:
                    if processos.ler_estado(RAIZ) is None:
                        shutil.rmtree(temporaria)
            try:
                _executar(estado)
            except BaseException:
                print('Update interrupted. Run napkin update again to resume the saved plan.', file=sys.stderr)
                raise
        return 0
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.CalledProcessError) as erro:
        raise SystemExit(f'NAPKIN update failed: {erro}') from erro


if __name__ == '__main__':
    from .estado_atualizacao import ler_estado
    salvo = ler_estado(RAIZ)
    if not salvo or sys.argv[1:] != [salvo['retorno']]:
        raise SystemExit('No matching update in progress.')
    _concluir(salvo)
