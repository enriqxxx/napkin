"""Orçamento com o condutor real e HOST determinístico sem pesos nem aceleradores."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from llm_http_server.contract import Capabilities
from llm_http_server.core.queue import MultiplexedQueue
from llm_http_server.translators import openai, anthropic, responses
from napkin.server.motor.condutor_lote import CondutorLote, OrcamentoRaciocinio, conduzir_sequencia
from napkin.server.motor.real import TokenizadorCheckpoint, TokenizadorTekkenCheckpoint, TokenizadorGlimmer15Checkpoint
from napkin.tokenizer_glimmer15 import ID_MESSAGE, ID_START, ID_EOM, ID_EOT, ID_EOS
from test_integracao_http_contrato import RAIZ_PESOS, TEM_REGEX, TEM_TOKENIZERS, _criar_motor_teste, _contexto_http


class Host:
    """Só produz a resposta esperada se o ID de fechamento realmente entrar na posição correta."""

    def __init__(self, antes, depois, fim, descartado, eos, *, natural=False, log=False):
        self.antes, self.depois = antes, depois
        self.fim, self.descartado, self.eos = fim, descartado, eos
        self.natural, self.log = natural, log
        self.entradas = []
        self.comandos = []
        self.total = 0
        self.fronteira = False
        self.adiantada = None
        self.mistral = False

    def prever(self, entrada):
        i = len(self.entradas)
        esperado = self.antes + [self.fim] + self.depois
        if entrada is not None:
            assert entrada == esperado[i], (entrada, esperado[i], i)
            self.entradas.append(entrada)
        indice = len(self.entradas)
        if indice == len(self.antes) and not self.natural:
            return self.descartado
        return esperado[indice] if indice < len(esperado) else self.eos

    def __call__(self, linha):
        self.comandos.append(linha)
        cmd, vaga, *args = linha.split()
        if cmd == 'entrar':
            self.fronteira = 'fronteira_mensagem=1' in args
            self.total = int(args[0])
            return 'entrou ' + vaga
        if cmd == 'fim':
            return linha
        if cmd == 'mtp_lote':
            ancora, pos, limite = map(int, args)
            assert pos == self.total + len(self.entradas)
            assert self.adiantada is None or ancora == self.adiantada, 'Mismatched queued GDP step'
            lote = []
            for _ in range(limite):
                ancora = self.prever(ancora)
                lote.append(ancora)
                if ancora == self.eos or (self.fronteira and ancora == ID_MESSAGE):
                    break
            self.adiantada = ancora if self.mistral and limite > 1 else None
            return f'aceitos_lote {vaga} {len(lote)} ' + ' '.join(map(str, lote))
        assert cmd in ('bloco', 'passo'), linha
        pos = int(args[0] if cmd == 'bloco' else args[1])
        if pos < self.total:
            if pos + (len(args) - 1 if cmd == 'bloco' else 1) < self.total:
                return f'argmax {vaga} 1'
            token = self.prever(None)
        else:
            assert pos == self.total + len(self.entradas)
            token = self.prever(int(args[0]))
        extra = f' logprobs={token}:-0.1,{token}:-0.1' if self.log else ''
        return f'argmax {vaga} {token}{extra}'


class Texto:
    eos = {0}

    @staticmethod
    def decodificar(ids):
        return ''.join({0: '', 1: 'x', 2: '</think>', 3: 'OK', 4: 'BAD'}[i] for i in ids)


class TesteOrcamento(unittest.TestCase):
    def simular(self, limite, *, maximo=64, natural=False, log=False, paradas=()):
        host = Host([1] * (2 if natural else limite), [3], 2, 4, 0, natural=natural, log=log)
        condutor = CondutorLote(host, 1, {0}, capacidade_linha=2048, lugares_radix=0)
        try:
            seq = condutor.admitir('teste', [11], maximo, orcamento=OrcamentoRaciocinio(limite, 2),
                                   logprobs=int(log))
            evs = list(conduzir_sequencia(condutor, seq, Texto(), list(paradas), logprobs=1 if log else None))
            return host, evs, ''.join(e['delta'] for e in evs if e['type'] == 'text')
        finally:
            condutor.parar(3)

    def test_limite_por_vaga_e_ancora(self):
        for limite in (0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 31):
            with self.subTest(limite=limite):
                host, evs, texto = self.simular(limite)
                self.assertEqual(host.entradas, [1]*limite + [2, 3])
                self.assertEqual(texto, 'x'*limite + '</think>OK')
                self.assertEqual(evs[-1]['reason'], 'end_turn')
                self.assertEqual(evs[-1]['output_tokens'], limite + 2)
                self.assertEqual(evs[-1]['metrics']['reasoning_tokens'], limite)
                self.assertEqual(evs[-1]['metrics']['forced_reasoning_closures'], 1)
                self.assertEqual(sum(x.startswith('entrar ') for x in host.comandos), 1)

    def test_fechamento_natural_logprobs_e_limite_global(self):
        for limite in (2, 7):
            _, evs, texto = self.simular(limite, natural=True)
            self.assertEqual(texto, 'xx</think>OK')
            self.assertEqual(evs[-1]['metrics']['forced_reasoning_closures'], 0)
        _, evs, texto = self.simular(2, log=True)
        self.assertEqual(texto, 'xx</think>OK')
        itens = [e['tokens'][0] for e in evs if e['type'] == 'logprobs']
        self.assertEqual([i['token'] for i in itens], ['x', 'x', '</think>', 'OK', ''])
        self.assertEqual(itens[2], {'token': '</think>', 'logprob': -9999.0, 'top': [], 'forced': True})
        for maximo in (1, 2, 3, 4):
            _, evs, texto = self.simular(2, maximo=maximo)
            self.assertEqual(evs[-1]['reason'], 'max_tokens')
            self.assertEqual(evs[-1]['output_tokens'], maximo)
        _, evs, texto = self.simular(9, paradas=['xx'])
        self.assertEqual(evs[-1]['metrics']['reasoning_tokens'], 2)
        self.assertEqual(evs[-1]['metrics']['forced_reasoning_closures'], 0)
        _, evs, texto = self.simular(2, paradas=['OK'])
        self.assertEqual(evs[-1]['reason'], 'stop_sequence')
        self.assertNotIn('OK', texto)

    def test_utf8_cortado_antes_de_parada(self):
        with patch.object(Texto, 'decodificar', staticmethod(lambda ids: ''.join(
                {1: '\ufffd', 2: '</think>', 3: 'OK'}[i] for i in ids))):
            _, eventos, texto = self.simular(1, paradas=['OK'])
            self.assertEqual(texto, '\ufffd</think>')
            self.assertEqual(eventos[-1]['reason'], 'stop_sequence')
            _, eventos, texto = self.simular(1, maximo=1, paradas=['\ufffd'])
            self.assertEqual((texto, eventos[-1]['reason']), ('', 'stop_sequence'))

    def test_vagas_independentes(self):
        for cancelar in (False, True):
            hosts = [Host([1] * n, [3], 2, 4, 0) for n in (17, 25)]
            lotes = []

            def comando(linha):
                cmd, *args = linha.split()
                if cmd != 'mtp_lote':
                    return hosts[int(args[0])](linha)
                lotes.append(len(args) // 4)
                partes = []
                for i in range(0, len(args), 4):
                    trecho = hosts[int(args[i])]('mtp_lote ' + ' '.join(args[i:i+4]))
                    partes.append(trecho.removeprefix('aceitos_lote '))
                return 'aceitos_lote ' + ' '.join(partes)

            condutor = CondutorLote(comando, 2, {0}, capacidade_linha=2048, lugares_radix=0)
            try:
                with condutor._condicao:
                    vagas = [condutor.admitir(str(n), [11], 64, orcamento=OrcamentoRaciocinio(n, 2))
                             for n in (17, 25)]
                    if cancelar:
                        condutor.encerrar(vagas[0])
                for i, vaga in enumerate(vagas):
                    if cancelar and not i:
                        continue
                    eventos = list(conduzir_sequencia(condutor, vaga, Texto(), []))
                    self.assertEqual(eventos[-1]['metrics']['reasoning_tokens'], len(hosts[i].antes))
                    self.assertEqual(hosts[i].entradas, hosts[i].antes + [2, 3])
                if not cancelar:
                    self.assertIn(2, lotes)
            finally:
                condutor.parar(3)

    def test_glimmer_eos_ignorado_e_cabecalho_longo(self):
        for eos in (ID_EOT, ID_EOS):
            controle = OrcamentoRaciocinio(1, ID_EOM, glimmer=lambda ids: ''.join(
                {1: ' to=self', 2: 'texto', 3: ' '}[i] for i in ids))
            for i in [2] * 1000:
                controle.consumir(i)
            self.assertIsNone(controle.cabecalho)
            for i in [ID_START, 1, eos] + [3] * 128 + [ID_MESSAGE, eos]:
                self.assertEqual(controle.consumir(i), i)
            self.assertTrue(controle.pensando)
            self.assertEqual(controle.consumir(2), ID_EOM)
            self.assertEqual(controle.usados, 1)

    def test_glimmer_varios_canais(self):
        controle = OrcamentoRaciocinio(2, ID_EOM, glimmer=lambda ids: {1:' to=self',2:'assistant to=user',3:'assistant to=commentary'}[ids[0]])
        fluxo = [3,ID_MESSAGE,7,ID_EOM,ID_START,1,ID_MESSAGE,8,ID_EOM,ID_START,1,ID_MESSAGE,9,10,ID_START,2,ID_MESSAGE,11]
        saida = [controle.consumir(i) for i in fluxo]
        self.assertEqual(saida, [ID_EOM if i==10 else i for i in fluxo])
        self.assertEqual((controle.usados, controle.forcados), (2,1))
        transicao = [ID_START, 1, ID_MESSAGE, ID_START, 2, ID_MESSAGE, 11]
        self.assertEqual([controle.consumir(i) for i in transicao], transicao)
        self.assertEqual(controle.forcados, 1)


@contextmanager
def sessao_falsa(motor, host, tok, *, legado=False):
    host.mistral = isinstance(tok, TokenizadorTekkenCheckpoint)
    glimmer = isinstance(tok, TokenizadorGlimmer15Checkpoint)
    limite = 4 if host.mistral else 16 if glimmer else 8
    recursos = '' if legado else 'ancora_substituivel=1' if host.mistral else 'fronteira_mensagem=1' if glimmer else ''
    condutor = CondutorLote(host, 1, tok.eos, capacidade_linha=8192, lugares_radix=0, limite_mtp_lote=limite,
                            recursos_prontidao=frozenset(recursos.split()))
    sessao = SimpleNamespace(tamanho_stderr=lambda: 0, ler_stderr=lambda _: '')
    try:
        with patch.object(motor,'_condutor',condutor), patch.object(motor,'_sessao_lote',sessao), \
             patch.object(motor,'_garantir_lote',return_value=iter(())), patch.object(motor,'_preaquece_engram',False):
            yield
    finally:
        condutor.parar(3)


class TesteTokenizadores(unittest.TestCase):
    @unittest.skipUnless('http_features' in Capabilities.__dataclass_fields__, 'requires independent HTTP capabilities')
    def test_quatro_modelos(self):
        for nome, classe, nativo in [('qwen4-35b-a3b',TokenizadorCheckpoint,None), ('qwen3.8-flash-next',TokenizadorCheckpoint,None),
                                     ('mistral-5-nano',TokenizadorTekkenCheckpoint,'mistral5'), ('muse-glimmer-1.5',TokenizadorGlimmer15Checkpoint,'glimmer15')]:
            pasta = RAIZ_PESOS / nome
            with self.subTest(nome=nome):
                if classe is TokenizadorCheckpoint and not TEM_TOKENIZERS:
                    self.skipTest('Qwen requires tokenizers and jinja2')
                if classe is TokenizadorTekkenCheckpoint and not TEM_REGEX:
                    self.skipTest('Tekken requires regex')
                if not pasta.is_dir():
                    self.skipTest(f'Missing tokenizer: {nome}')
                with tempfile.TemporaryDirectory() as destino:
                    tok = classe(str(pasta), {'enable_thinking': True})
                    motor = _criar_motor_teste(Path(destino), pasta_pesos=str(pasta), tokenizador=tok,
                                               motor_nativo=nativo, variaveis_template={'enable_thinking': True})
                    try:
                        self.conferir(motor, tok, nativo)
                    finally:
                        motor.shut_down()
                del motor, tok

    def conferir(self,motor,tok,nativo):
        def codificar(texto):
            ids=tok.ids_texto(texto)
            return ids[1:] if nativo else ids
        glimmer=nativo=='glimmer15'
        abertura=codificar(' to=self<|message|>') if glimmer else []
        fim=codificar('<|eom|>' if glimmer else '[/THINK]' if nativo else '</think>')
        self.assertEqual(len(fim),1)
        resposta=codificar(('<|start|>assistant to=user<|message|>' if glimmer else '')+'Answer')
        pensamento=codificar('step by step')
        for rota,handler in [('chat',openai.chat_completions),('responses',responses.create_response),('messages',anthropic.handle_messages)]:
            for stream in (False,True):
                with self.subTest(model=motor.modelo,rota=rota,stream=stream):
                    tokens=([pensamento[0]]*1024 if rota=='messages' else pensamento)
                    host=Host(abertura+tokens,resposta,fim[0],codificar('discard')[0],min(tok.eos))
                    body={'model':motor.modelo,'stream':stream,'messages':[{'role':'user','content':'Question'}],
                          'thinking_budget':len(tokens),'max_tokens':2048,'anti_loop':False}
                    if rota=='responses':
                        body['input']=body.pop('messages');body['max_output_tokens']=body.pop('max_tokens')
                    if rota=='messages':
                        body['thinking']={'type':'enabled','budget_tokens':body.pop('thinking_budget')}
                    fila=MultiplexedQueue(motor,Mock())
                    with sessao_falsa(motor,host,tok):
                        resp=handler(_contexto_http(fila,body))
                        self.assertEqual(resp['status'],200,resp)
                        bruto=''.join(resp['sse']) if stream else json.dumps(resp['json'])
                    if not stream and rota != 'messages':
                        campo = 'completion_tokens_details' if rota == 'chat' else 'output_tokens_details'
                        self.assertEqual(resp['json']['usage'][campo], {'reasoning_tokens': len(tokens)})
                    self.assertIn('Answer', bruto)
                    self.assertNotIn('discard', bruto)
                    self.assertNotIn('thinking_budget',str(resp['headers']))
                    self.assertEqual(host.entradas,abertura+tokens+fim+resposta)
                    if glimmer:
                        self.assertTrue(host.fronteira)
                        self.assertEqual([c.split()[-1] for c in host.comandos if c.startswith('mtp_lote ')][-1], '16')

        if nativo:
            host = Host(abertura + pensamento, resposta, fim[0], codificar('discard')[0], min(tok.eos))
            corpo = {'model': motor.modelo, 'thinking_budget': len(pensamento), 'max_tokens': 128,
                     'messages': [{'role': 'user', 'content': 'Question'}]}
            with sessao_falsa(motor, host, tok, legado=True), patch.object(motor, '_falha_lote') as fatal:
                resp = openai.chat_completions(_contexto_http(MultiplexedQueue(motor, Mock()), corpo))
                fatal.assert_not_called()
                if glimmer:
                    self.assertFalse(host.fronteira)
                    self.assertIn('Answer', json.dumps(resp['json']))
                else:
                    self.assertEqual(host.comandos, [])
                    self.assertNotEqual(resp['status'], 200)

        if glimmer:
            for marca in ('<|eom|>', '<|start|>', '<|eot|>', '<|end_of_text|>'):
                corpo_privado = tok._g15.codificar('step ' + marca + ' private tail', adicionar_bos=False,
                                                   reconhecer_especiais=False)
                for limite in (None, len(corpo_privado)):
                    host = Host(abertura + corpo_privado, resposta, fim[0], -1, min(tok.eos), natural=True)
                    pedido = dict(id='literal', model=motor.modelo, max_tokens=128,
                                  messages=[{'role': 'user', 'content': 'Question'}])
                    if limite is not None:
                        pedido['thinking_budget'] = limite
                    with sessao_falsa(motor, host, tok):
                        eventos = list(motor.generate(pedido))
                    self.assertEqual(eventos[-1]['type'], 'end')
                    self.assertEqual(''.join(e['delta'] for e in eventos if e['type'] == 'text'), 'Answer')
                    self.assertIn('private tail', ''.join(e['delta'] for e in eventos if e['type'] == 'thinking'))

            exemplo = '<|start|>assistant to=self<|message|>example<|eom|> public tail'
            publico = codificar(' to=user<|message|>') + tok._g15.codificar(
                exemplo, adicionar_bos=False, reconhecer_especiais=False)
            for limite in (None, 1):
                host = Host([], publico[1:], publico[0], -1, min(tok.eos), natural=True)
                pedido = dict(id='public', model=motor.modelo, max_tokens=128,
                              messages=[{'role': 'user', 'content': 'Question'}])
                if limite is not None:
                    pedido['thinking_budget'] = limite
                with sessao_falsa(motor, host, tok):
                    eventos = list(motor.generate(pedido))
                self.assertEqual(''.join(e['delta'] for e in eventos if e['type'] == 'text'), exemplo)
                self.assertFalse(any(e['type'] == 'thinking' for e in eventos))

            # Uma marca montada com BPE comum não é uma fronteira causal do HOST.
            literal = tok._g15.codificar(' to=self<|message|>private body', adicionar_bos=False,
                                         reconhecer_especiais=False)
            self.assertNotIn(ID_MESSAGE, literal)
            host = Host(literal, resposta, fim[0], -1, min(tok.eos), natural=True)
            pedido = dict(id='malformed', model=motor.modelo, thinking_budget=1, max_tokens=128,
                          messages=[{'role': 'user', 'content': 'Question'}])
            with sessao_falsa(motor, host, tok), patch.object(motor, '_falha_lote') as fatal:
                eventos = list(motor.generate(pedido))
                fatal.assert_not_called()
                self.assertEqual(eventos[-1]['type'], 'error')
                self.assertIn('private channel', eventos[-1]['message'])
                self.assertFalse(any(e['type'] in ('thinking', 'text') for e in eventos))
            historico = []
            for nome in ('lookup', 'search'):
                historico.extend([{'role': 'user', 'content': 'Question'},
                                  {'role': 'assistant', 'content': '', 'tool_calls': [
                                      {'id': 'call_0', 'function': {'name': nome, 'arguments': {}}}]},
                                  {'role': 'tool', 'tool_call_id': 'call_0', 'content': nome + ' result'}])
            renderizado = tok.decodificar(tok.ids_prompt(historico))
            for nome in ('lookup', 'search'):
                self.assertIn(f'<tool_output name="{nome}">\n{nome} result', renderizado)

        if nativo != 'mistral5':
            for chat in (True, False):
                host = Host(abertura + pensamento, resposta, fim[0], codificar('discard')[0], min(tok.eos), log=True)
                corpo = {'model': motor.modelo, 'thinking_budget': len(pensamento), 'top_logprobs': 1}
                if chat:
                    corpo.update(messages=[{'role': 'user', 'content': 'Question'}], logprobs=True)
                else:
                    corpo.update(input='Question', include=['message.output_text.logprobs'])
                with sessao_falsa(motor, host, tok):
                    handler = openai.chat_completions if chat else responses.create_response
                    resp = handler(_contexto_http(MultiplexedQueue(motor, Mock()), corpo))
                    self.assertEqual(resp['status'], 200, resp)
                if chat:
                    itens = resp['json']['choices'][0]['logprobs']['content']
                    self.assertEqual([p['logprob'] for p in itens if p.get('forced')], [-9999.0])
                else:
                    msg = next(x for x in resp['json']['output'] if x['type'] == 'message')
                    itens = msg['content'][0]['logprobs']
                    self.assertEqual(''.join(p['token'] for p in itens), 'Answer')
                    self.assertTrue(all(p['logprob'] == -0.1 for p in itens))

        for cru in (False, True):
            with self.subTest(model=motor.modelo, zero=True, cru=cru):
                corpo = {'model': motor.modelo, 'thinking_budget': 0, 'max_tokens': 128}
                if cru:
                    corpo['prompt'] = 'Question'
                    ids = codificar('Answer')
                    host = Host([], ids[1:], ids[0], -1, min(tok.eos), natural=True)
                else:
                    corpo['messages'] = [{'role': 'user', 'content': 'Question'}]
                    host = (Host(abertura, resposta, fim[0], pensamento[0], min(tok.eos)) if glimmer else
                            Host([], resposta[1:], resposta[0], -1, min(tok.eos), natural=True))
                with sessao_falsa(motor, host, tok):
                    handler = openai.completions if cru else openai.chat_completions
                    resp = handler(_contexto_http(MultiplexedQueue(motor, Mock()), corpo))
                    self.assertEqual(resp['status'], 200, resp)
                    self.assertEqual('thinking_budget' in str(resp['headers']), cru)
                    self.assertIn('Answer', json.dumps(resp['json']))
                    if not cru:
                        self.assertEqual(resp['json']['usage']['completion_tokens_details']['reasoning_tokens'], 0)

        chamada = {
            None: '<tool_call>\n<function=lookup>\n<parameter=key>\nabc\n</parameter>\n</function>\n</tool_call>',
            'mistral5': '[TOOL_CALLS]lookup[CALL_ID]abc123456[ARGS]{"key":"abc"}',
            'glimmer15': '<|start|>assistant to=lookup<|message|><atem:function_calls>\n<atem:invoke name="lookup">\n<atem:parameter name="key">abc</atem:parameter>\n</atem:invoke>\n</atem:function_calls>',
        }[nativo]
        for stream in (False, True):
            with self.subTest(model=motor.modelo, ferramenta=True, stream=stream):
                host = Host(abertura + pensamento, codificar(chamada), fim[0], codificar('discard')[0], min(tok.eos))
                corpo = {'model': motor.modelo, 'stream': stream, 'thinking_budget': len(pensamento),
                         'messages': [{'role': 'user', 'content': 'Question'}], 'max_tokens': 512,
                         'tools': [{'type': 'function', 'function': {'name': 'lookup', 'parameters': {
                             'type': 'object', 'properties': {'key': {'type': 'string'}}, 'required': ['key']}}}]}
                with sessao_falsa(motor, host, tok):
                    resp = openai.chat_completions(_contexto_http(MultiplexedQueue(motor, Mock()), corpo))
                    self.assertEqual(resp['status'], 200, resp)
                    bruto = ''.join(resp['sse']) if stream else json.dumps(resp['json'])
                for esperado in ('tool_calls', 'lookup', 'abc'):
                    self.assertIn(esperado, bruto)
                self.assertNotIn('discard', bruto)

        if not glimmer:
            ids = codificar(chamada.replace('key', 'wrong'))
            host = Host([], ids[1:], ids[0], -1, min(tok.eos), natural=True)
            with sessao_falsa(motor, host, tok):
                fim_invalido = list(motor.generate(dict(corpo, id='invalid', thinking_budget=0)))[-1]
            self.assertEqual(fim_invalido['reason'], 'invalid_tool_call')
            self.assertEqual(fim_invalido['metrics']['reasoning_tokens'], 0)
