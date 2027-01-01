"""Receita paramétrica e montagem explícita das formas densas E3 do prefill.

Responsabilidades:
- declarar as três projeções densas do modelo (K, N do config real) e a divisão
  GPU/NPU padrão de cada uma, com a evidência medida que a sustenta;
- selecionar a forma física densa por M com a mesma regra do owner F3
  (selecionar_forma_densa_E3) e o mesmo nome de contrato (nome_metadados_densa_E3);
- listar as formas sem importar SDK nem escrever nada (ação "listar");
- gerar o MLIR de cada forma pelo gerador canônico gemm_e3_npu.montar,
  em destino C:\\ novo, com recibo e sha256 (ação "gerar", sem compilar);
- compilar e empacotar os contratos densa_*.e3 em destino novo, ou conferir os
  contratos existentes, reusando o montador MoE (ações "compilar"/"verificar");
- emitir contrato v2 de usos HOST após conferir o lowering real.
@package megakernel.gfx1151.NPU.E3
@llmdoc Só a ação explícita compilar chama o compilador. Nenhuma ação executa
    o modelo ou abre runtime de medição; metadados não habilitam a guarda E3.
    Importar este arquivo e listar não importam numpy/IRON. Reusa por import
    montar_programas_moe_e3 sem editá-lo. O gerador canônico grava wrappers ao
    próprio lado: usar cópia isolada dos três fontes, nunca os providers originais.
    K e N das projeções saem do cabeçalho único (kernels/native/gfx1151/dimensoes_modelo.h)
    pelo leitor `dimensoes_modelo.py`. O ladrilho é função de K pela regra
    `ladrilho_por_K` do gerador MoE: B residente `"r"` quando a faixa de B cabe na
    memtile (`K <= 3072`, ex.: `K2560` no Flash-Next e `K2048` no Qwen4), senão sem
    residência com `passos_L2=1` (ex.: `K6144` / `K4096`); K que não é múltiplo de
    128 é recusado. No modo `--universal-rtp --residente-b`, gera e verifica os
    contratos MemTile-residentes `densa_*_lr_urtp.e3` (`plano_densas_lr_urtp.json`)
    carregados por `montador_e3.hip.h` para `entrada_GDN/QSA`, `saida_metade_K`
    (`2 × K=2048` no Qwen4 ou `2 × K=3072` no Flash-Next, `N=2048`/`3072`/`1024`) e
    `shared_gate_up` compartilhando um único `.xclbin`.
"""
import argparse
import hashlib
import importlib.util
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path, PureWindowsPath


def carregar_montador_MoE():
    """Importa o gerador MoE vizinho para reusar suas funções puras.

    @return: módulo montar_programas_moe_e3
    @throws RuntimeError: arquivo vizinho ausente ou sem as funções reusadas
    @llmdoc O módulo MoE só importa a biblioteca padrão no topo; não toca SDK.
    """
    caminho = Path(__file__).resolve().with_name("montar_programas_moe_e3.py")
    especificacao = importlib.util.spec_from_file_location("montar_programas_moe_e3", caminho)
    if especificacao is None or especificacao.loader is None:
        raise RuntimeError(f"não carregou o gerador MoE vizinho: {caminho}")
    modulo = importlib.util.module_from_spec(especificacao)
    especificacao.loader.exec_module(modulo)
    for nome in ("argumentos_gerador", "identidade_fontes", "carregar_gerador", "SHA256_arquivo", "texto_metadados",
                 "forma_E3"):
        if not callable(getattr(modulo, nome, None)):
            raise RuntimeError(f"gerador MoE não expõe {nome}")
    return modulo


MOE = carregar_montador_MoE()
"""Gerador MoE E3 reusado (DRY)."""

LINHAS_MAXIMAS = 32768
"""M máximo aceito pelo gerador."""

FRACAO_NPU_MEDIDA = (6144, 16480)
"""N_npu/N do melhor ponto medido da soma GPU+NPU C BF16 (NPU-E3/RELATORIO.md:119,129).
É medição (6144 de 16480 canais do gdn_in), não dimensão: outro modelo herda a fração até medir a dele."""


def montar_projecoes():
    """As três projeções densas com K e N do cabeçalho único.

    @return: dict nome → {"reducao", "canais", "origem"}
    @llmdoc entrada_GDN K=OCULTO, N=GDN_LINHAS_ENTRADA; entrada_QSA K=OCULTO,
        N=ATENCAO_LINHAS_ENTRADA; saida K=SAIDA_MISTURADOR, N=OCULTO. A projeção "saida"
        serve a GDN e a atenção; o cabeçalho exige GDN_DIM_V == ATENCAO_DIM num static_assert,
        que o leitor Python também confere ao carregar. O texto de origem refaz a conta com as
        bases (citações de linha são do checkpoint atual).
    """
    d = MOE.DIMENSOES.dimensao
    oculto, qk, cabeca, v = d("OCULTO"), d("GDN_CABECAS_QK"), d("GDN_DIM_CABECA"), d("GDN_CABECAS_V")
    q, kv, cabeca_QSA = d("ATENCAO_CABECAS_Q"), d("ATENCAO_CABECAS_KV"), d("ATENCAO_DIM_CABECA")
    indexador, cabeca_indexador = d("INDEXADOR_CABECAS"), d("INDEXADOR_DIM_CABECA")
    inter_moe = d("MOE_INTERMEDIARIO")
    saida_k = d("SAIDA_MISTURADOR")
    fatia_k_saida = 3072 if (saida_k % 3072 == 0) else (2048 if (saida_k % 2048 == 0) else (saida_k // 2))
    fatias_saida = saida_k // fatia_k_saida
    canais_qsa_cauda = 2048 if oculto > 2048 else 1024
    return {
        "entrada_GDN": {"reducao": oculto, "canais": d("GDN_LINHAS_ENTRADA"),
                        "origem": f"linear_attn.in_proj_qkvzba: 2*{qk}*{cabeca} + 2*{v}*{cabeca} + 2*{v} "
                                  "(config.json:79-82); gdn_densa_w8a16.h:1, gdn_recorrencia_w8a16.h:56"},
        "entrada_QSA": {"reducao": oculto, "canais": d("ATENCAO_LINHAS_ENTRADA"),
                        "origem": f"q+porta 2*{q}*{cabeca_QSA}, k e v {kv}*{cabeca_QSA} cada, indexer "
                                  f"{indexador}*{cabeca_indexador}+1*{cabeca_indexador} "
                                  "(config.json:18,24-26,102,106); contratos_w8a16_host.h:56 QH_LINHAS_ENTRADA"},
        "entrada_QSA_cauda": {"reducao": oculto, "canais": canais_qsa_cauda, "integral_npu": True,
                              "origem": f"fatia residual N={canais_qsa_cauda} de entrada_QSA no lookahead denso (K={oculto}); denso_lookahead_e3.hip.h"},
        "saida": {"reducao": saida_k, "canais": oculto,
                  "origem": f"out_proj GDN {v}*{cabeca} e o_proj QSA {q}*{cabeca_QSA} → hidden {oculto} "
                            "(config.json:18,21,81-82,102); contratos_w8a16_host.h:56 QH_DIM_ATENCAO, "
                            "gdn_densa_w8a16.h:1"},
        "saida_metade_K": {"reducao": fatia_k_saida, "canais": oculto, "integral_npu": True,
                           "origem": f"fatia K={fatia_k_saida} de out_proj/o_proj "
                                     f"({fatias_saida} fatias MemTile-residentes → {oculto} canais lógicos / {((oculto + 1023) // 1024) * 1024} físicos NPU); saida_densa_e3.hip.h"},
        "saida_metade_K_parcial": {"reducao": fatia_k_saida,
                                   "canais": max(1024, ((oculto // 2) // 1024) * 1024), "integral_npu": True,
                                   "origem": f"fatia K={fatia_k_saida} de out_proj/o_proj parcial "
                                             f"({max(1024, ((oculto // 2) // 1024) * 1024)} canais NPU); saida_densa_e3.hip.h"},
        "shared_gate_up": {"reducao": oculto, "canais": 2 * inter_moe, "integral_npu": True,
                           "origem": f"mlp.shared_expert.(gate_proj|up_proj) fundidas: K={oculto}, N=2*{inter_moe}"},
        "shared_down": {"reducao": inter_moe, "canais": oculto, "integral_npu": True,
                        "origem": f"mlp.shared_expert.down_proj: K={inter_moe}, N={oculto}"},
        "moe_grouped_gu_8": {"reducao": oculto, "canais": 2 * inter_moe, "integral_npu": True, "grupos_moe": 8,
                             "origem": f"MoE agrupado 8 especialistas (gate|up): G=8, K={oculto}, N=2*{inter_moe}"},
        "moe_grouped_dn_8": {"reducao": inter_moe, "canais": oculto, "integral_npu": True, "grupos_moe": 8,
                             "origem": f"MoE agrupado 8 especialistas (down): G=8, K={inter_moe}, N={oculto}"},
    }


PROJECOES = montar_projecoes()
"""Projeções densas e do shared_expert suportadas pelo gerador E3."""

PROJECOES_PADRAO = ("entrada_GDN", "entrada_QSA", "saida")
"""As três projeções densas padrão quando --projecoes não é especificado."""

M_PADRAO = (256, 2048)
"""Decisão da MAIN: M=256 candidato de prova e 2048 primeiro caso real."""


def canais_NPU_padrao(canais):
    """Divisão padrão: fração medida arredondada ao múltiplo de 1024 mais próximo.

    @param canais: N total da projeção
    @return: canais do complemento NPU, múltiplo de 1024, em [1024, N-1]
    @throws ValueError: projeção estreita demais para ceder 1024 canais
    @llmdoc Convenção declarada: 6144/16480 medido no gdn_in (T=4096) aplicado a todas
        as projeções; só a entrada GDN tem o ponto medido. Múltiplo de 1024 evita
        coluna física ociosa (colunas = ceil(canais_NPU/1024)*1024).
    """
    numerador, denominador = FRACAO_NPU_MEDIDA
    blocos = max(1, (canais * numerador * 2 + denominador * 1024) // (denominador * 2048))
    escolhido = blocos * 1024
    if escolhido >= canais:
        raise ValueError(f"N={canais} não comporta complemento NPU de {escolhido} canais")
    return escolhido


def selecionar_forma_densa(M, reducao, canais_NPU, rtp_universal=False, residente_b=False, grupos_moe=1):
    """Espelha selecionar_forma_densa_E3 do owner F3 na forma do gerador.

    @param M: linhas do bloco por especialista, 1..32768
    @param reducao: K da projeção (hoje 2560/2048 nas entradas, 6144/4096 na saída, 512 em down MoE)
    @param canais_NPU: canais do complemento NPU, > 0
    @param rtp_universal: verdadeiro para fixar o ladrilho universal `64/16x128x128` parametrizado por RTP
    @param residente_b: verdadeiro (com `rtp_universal=True`) para exigir residência de B em MemTile (`passos_L2="r"`, `_lr_urtp`)
    @param grupos_moe: quantidade de especialistas agrupados num único `run` (`>= 1`)
    @return: dicionário de forma E3 aceito por argumentos_gerador
    @throws ValueError: dimensão fora do contrato ou K fora do desenho E3
    @llmdoc Regra MOE.forma_E3 com o ladrilho de MOE.ladrilho_por_K: linhas e colunas
        arredondadas a 4·linhas_C e 8·colunas_unidade; fatia_K 128 fixa. Com `rtp_universal`
        e `residente_b=False`, usa `passos_L2=4` (`_l4_urtp`, K múltiplo de 512). Com
        `rtp_universal` e `residente_b=True`, exige que a faixa de B caiba na MemTile
        (`bytes_memtile_B_residente(K) <= BYTES_MEMTILE`) e fixa `passos_L2="r"` (`_lr_urtp`,
        compartilhando o mesmo `.xclbin` entre formas via RTP + rearm dinâmico de MemTile).
    """
    if residente_b and not rtp_universal:
        raise ValueError("--residente-b exige --universal-rtp")
    if grupos_moe < 1 or (grupos_moe > 1 and not (rtp_universal and residente_b)):
        raise ValueError("grupos_moe > 1 exige --universal-rtp --residente-b")
    if type(M) is not int or not 1 <= M <= LINHAS_MAXIMAS:
        raise ValueError(f"M fora de 1..{LINHAS_MAXIMAS}: {M}")
    if type(canais_NPU) is not int or canais_NPU <= 0:
        raise ValueError(f"canais NPU devem ser positivos: {canais_NPU}")
    forma = MOE.forma_E3(M, reducao, canais_NPU)
    if rtp_universal:
        if residente_b:
            if reducao % 128 != 0 or MOE.bytes_memtile_B_residente(reducao) > MOE.BYTES_MEMTILE:
                raise ValueError(f"K={reducao} não cabe residente em MemTile para --universal-rtp --residente-b")
            passos_l2 = "r"
        else:
            if reducao % (128 * 4) != 0:
                raise ValueError(f"K={reducao} incompatível com --universal-rtp sem residência (exige múltiplo de 512)")
            passos_l2 = 4
        multiplo_linhas = 4 * 64
        multiplo_colunas = 8 * 128
        forma = {
            "modo": "x1bf16",
            "linhas": (M + multiplo_linhas - 1) // multiplo_linhas * multiplo_linhas,
            "reducao": reducao,
            "colunas": (canais_NPU + multiplo_colunas - 1) // multiplo_colunas * multiplo_colunas,
            "linhas_C": 64,
            "linhas_A": 16,
            "fatia_K": 128,
            "colunas_unidade": 128,
            "passos_L2": passos_l2,
        }
        if grupos_moe > 1:
            forma["grupos_moe"] = int(grupos_moe)
    return forma


def nome_metadados_densa(forma, rtp_universal=False):
    """Nome do contrato .e3 denso ou MoE agrupado carregado pelo consumidor C++ em diretorioE3.

    @param forma: forma E3 densa ou MoE agrupada (`grupos_moe > 1`)
    @param rtp_universal: verdadeiro para incluir o sufixo `_lr_urtp` (quando `passos_L2 == "r"`) ou `_urtp`
    @return: `"densa_M<linhas>_K<reducao>_N<colunas>[_lr_urtp|_urtp].e3"` ou `"moe_G<g>_M..._lr_urtp.e3"`
    @llmdoc Casa exatamente com `nome_metadados_entrada_E3` e `nome_metadados_*_urtp_E3` em C++.
    """
    sufixo = ""
    if rtp_universal:
        sufixo = "_lr_urtp" if forma.get("passos_L2") == "r" else "_urtp"
    grupos_moe = int(forma.get("grupos_moe", 1))
    prefixo = f"moe_G{grupos_moe}_" if grupos_moe > 1 else "densa_"
    return f"{prefixo}M{forma['linhas']}_K{forma['reducao']}_N{forma['colunas']}{sufixo}.e3"


def nome_arquivo_plano(plano):
    """Nome do arquivo JSON de plano correspondente ao modo de compilação.

    @param plano: plano retornado por `planejar`
    @return: `"plano_densas_lr_urtp.json"`, `"plano_densas_urtp.json"` ou `"plano_densas.json"`
    @llmdoc Permite coexistência dos contratos base e `_lr_urtp` no mesmo diretório `npu/`.
    """
    if plano.get("rtp_universal"):
        return "plano_densas_lr_urtp.json" if plano.get("residente_b") else "plano_densas_urtp.json"
    return "plano_densas.json"


def planejar(projecoes, valores_M, canais_explicitos, rtp_universal=False, residente_b=False, m_por_projecao=None):
    """Monta o plano de formas densas/MoE, uma por (projeção, M físico).

    @param projecoes: nomes de PROJECOES
    @param valores_M: lista padrão de M de bloco
    @param canais_explicitos: dict projeção → canais NPU que sobrepõe o padrão
    @param rtp_universal: verdadeiro para gerar formas compatíveis com um único `xclbin` universal RTP
    @param residente_b: verdadeiro para fixar residência de B em MemTile (`_lr_urtp`)
    @param m_por_projecao: dict opcional projeção → lista de M específica da projeção
    @return: dict com divisões e formas (únicas por nome) com seus usos
    @throws ValueError: projeção desconhecida, divisão fora de 1..N-1 ou M inválido
    @llmdoc canais_GPU = N - canais_NPU é o valor a pôr em DivisaoDensaE3::canaisGPU
        da receita do adaptador; a forma depende dele.
    """
    if residente_b and not rtp_universal:
        raise ValueError("--residente-b exige --universal-rtp")
    m_por_projecao = m_por_projecao or {}
    divisoes, formas = {}, {}
    for projecao in projecoes:
        if projecao not in PROJECOES:
            raise ValueError(f"projeção desconhecida: {projecao}")
        dados = PROJECOES[projecao]
        integral = bool(dados.get("integral_npu"))
        grupos_moe = int(dados.get("grupos_moe", 1))
        canais_NPU = canais_explicitos.get(projecao)
        if canais_NPU is None:
            canais_NPU = dados["canais"] if integral else canais_NPU_padrao(dados["canais"])
        teto = dados["canais"] if (integral or projecao in canais_explicitos) else dados["canais"] - 1
        if not 1 <= canais_NPU <= teto:
            raise ValueError(f"{projecao}: canais NPU fora de 1..{teto}")
        reg_div = {"K": dados["reducao"], "N": dados["canais"], "canais_NPU": canais_NPU,
                   "canais_GPU": dados["canais"] - canais_NPU,
                   "padrao": projecao not in canais_explicitos, "origem": dados["origem"]}
        if grupos_moe > 1:
            reg_div["grupos_moe"] = grupos_moe
        divisoes[projecao] = reg_div
        lista_m = m_por_projecao.get(projecao, valores_M)
        for M in lista_m:
            forma = selecionar_forma_densa(
                M, dados["reducao"], canais_NPU, rtp_universal=rtp_universal, residente_b=residente_b,
                grupos_moe=grupos_moe
            )
            nome = nome_metadados_densa(forma, rtp_universal=rtp_universal)
            registro = formas.setdefault(nome, {"forma": forma, "usos": []})
            registro["usos"].append({"projecao": projecao, "M": M})
    if not formas:
        raise ValueError("plano vazio: informar projeções e M")
    saida = {"versao": 1, "estado": "planejado", "divisoes": divisoes, "formas": formas}
    if rtp_universal:
        saida["rtp_universal"] = True
    if residente_b:
        saida["residente_b"] = True
    return saida


def validar_destino(texto):
    """Recusa destino UNC, relativo, sem unidade ou já existente.

    @param texto: caminho Windows de saída, ex. C:\\mk395\\npu_e3\\densas_r1
    @return: PureWindowsPath validado
    @throws ValueError: UNC (\\\\servidor\\...), relativo ou sem letra de unidade
    @throws FileExistsError: destino já existe (só checável no Windows)
    @llmdoc Mesmo padrão de drenagem_npu.validar_destino: mkdir em UNC deu WinError5.
        Valida com PureWindowsPath para o --seco no WSL acusar o mesmo erro.
    """
    destino = PureWindowsPath(texto)
    if texto.startswith(("\\\\", "//")) or destino.drive.startswith(("\\\\", "//")):
        raise ValueError(f"destino UNC recusado (mkdir UNC deu WinError5): {texto}")
    if not destino.is_absolute() or len(destino.drive) != 2 or destino.drive[1] != ":":
        raise ValueError(f"destino precisa ser absoluto com unidade nativa (C:\\...): {texto}")
    if sys.platform == "win32" and Path(texto).exists():
        raise FileExistsError(f"destino já existe; sem sobrescrita: {texto}")
    return destino


def exigir_windows():
    """Recusa a geração fora do Windows nativo.

    @return: None
    @throws RuntimeError: plataforma diferente de win32
    @llmdoc Roda antes de qualquer leitura do gerador, import do SDK ou escrita.
    """
    if sys.platform != "win32":
        raise RuntimeError("gerar exige Windows nativo com ironenv")


def gerar_MLIR(plano, gerador):
    """Gera em memória o MLIR de cada forma do plano, sem compilar.

    @param plano: resultado de planejar
    @param gerador: Path de gemm_e3_npu.py
    @return: dict nome-base → texto MLIR
    @throws RuntimeError: fora do Windows/ironenv ou gerador incompatível
    @llmdoc Seleção estática NPU2 de 8 colunas (desenho 4x8, gemm_e3_npu.LINHAS e COLUNAS) antes do
        montar, para get_current_device não abrir runtime XRT. Só generate_mlir; nenhuma
        chamada a compile(). gemm_e3_npu.montar grava mm_e3_<marca>.cc ao lado dele.
    """
    exigir_windows()
    modulo = MOE.carregar_gerador(gerador)
    import aie.iron as iron
    from aie.iron.device import from_name
    iron.set_current_device(from_name("npu2", n_cols=8))
    rtp_univ = bool(plano.get("rtp_universal"))
    textos = {}
    for nome, registro in plano["formas"].items():
        forma_reg = registro["forma"]
        kwargs = {"rtp_universal": True} if rtp_univ else {}
        if int(forma_reg.get("grupos_moe", 1)) > 1:
            kwargs["grupos_moe"] = int(forma_reg["grupos_moe"])
        programa = modulo.montar(*MOE.argumentos_gerador(forma_reg), **kwargs)
        modulo_MLIR = programa.compilable.generate_mlir()
        textos[nome.removesuffix(".e3")] = modulo_MLIR.operation.get_asm(enable_debug_info=True)
    return textos


def gravar_novo(caminho, texto):
    """Grava texto UTF-8 em arquivo novo com LF e devolve o sha256 dos bytes gravados.

    @param caminho: arquivo inexistente
    @param texto: conteúdo
    @return: sha256 hexadecimal, igual ao do arquivo no disco
    @throws FileExistsError: arquivo já existe
    @llmdoc Modo "x" e newline="\\n": no Windows o sha do recibo bate com o disco.
    """
    with open(caminho, "x", encoding="utf-8", newline="\n") as saida:
        saida.write(texto)
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def _remover_loc_mlir(texto):
    """Remove definições `#loc...` de topo e anotações `loc(...)` aninhadas de um texto MLIR.

    @param texto: conteúdo textual de `npu_dma_lowered.mlir`
    @return: texto sem localizações de arquivo/linha dependentes do diretório temporário
    """
    linhas_sem_topo = [ln for ln in texto.splitlines() if not ln.lstrip().startswith("#loc")]
    bruto = "\n".join(linhas_sem_topo)
    partes = []
    i = 0
    n = len(bruto)
    marcador = " loc("
    while i < n:
        pos = bruto.find(marcador, i)
        if pos < 0:
            partes.append(bruto[i:])
            break
        partes.append(bruto[i:pos])
        j = pos + len(marcador)
        prof = 1
        em_aspas = False
        escapado = False
        while j < n and prof > 0:
            ch = bruto[j]
            if em_aspas:
                if escapado:
                    escapado = False
                elif ch == "\\":
                    escapado = True
                elif ch == '"':
                    em_aspas = False
            else:
                if ch == '"':
                    em_aspas = True
                elif ch == "(":
                    prof += 1
                elif ch == ")":
                    prof -= 1
            j += 1
        i = j
    return "".join(partes)


def assinatura_dispositivo_estatico_E3(texto):
    """Extrai a parte estática de dispositivo (`aie.device` + `@ctrl_pkt_overlay`) sem a sequência host de DMA.

    @param texto: conteúdo completo de `npu_dma_lowered.mlir`
    @return: texto canônico do desenho estático (tiles, endereços, RTPs, locks, BDs, rotas e núcleos)
    @throws ValueError: IR sem `aie.device` ou com número de `aie.runtime_sequence` diferente de 1
    @llmdoc No modo `--universal-rtp`, duas formas só podem compartilhar o mesmo `.xclbin` se todo o desenho estático
        de dispositivo (excluídos apenas o bloco `aie.runtime_sequence` e suas tabelas `memref.global` de
        `blockwrite_data_*` emitidas para o `.bin` de instruções) for idêntico caractere por caractere.
    """
    if texto.count("aie.runtime_sequence(") != 1:
        raise ValueError("assinatura estática E3 exige exatamente uma aie.runtime_sequence no IR baixado")
    limpo = _remover_loc_mlir(texto)
    linhas = limpo.splitlines()
    saida = []
    em_seq = False
    prof_seq = 0
    for linha in linhas:
        tira = linha.strip()
        if not em_seq:
            if tira.startswith('memref.global "private" constant @blockwrite_data_'):
                continue
            if "aie.runtime_sequence(" in tira:
                em_seq = True
                prof_seq = linha.count("{") - linha.count("}")
                if prof_seq <= 0:
                    raise ValueError("bloco aie.runtime_sequence malformado no IR baixado")
                continue
            if tira:
                saida.append(linha.rstrip())
        else:
            prof_seq += linha.count("{") - linha.count("}")
            if prof_seq <= 0:
                em_seq = False
    if em_seq:
        raise ValueError("bloco aie.runtime_sequence não fechado no IR baixado")
    corpo = "\n".join(saida)
    if "aie.device(" not in corpo:
        raise ValueError("IR baixado não contém aie.device estático")
    return corpo


def atestar_usos_HOST(texto):
    """Confere o contrato restrito dos patches HOST no lowering textual real.

    @param texto: npu_dma_lowered.mlir preservado pelo compilador
    @return: contagens de patches por argumento HOST 0/1/2
    @throws ValueError: assinatura, operação de patch ou uso extra não reconhecido
    @llmdoc Não interpreta binários nem importa MLIR/SDK. Só reconhece a forma
        textual do lowering E3: runtime_sequence única, três argumentos memref
        arg0/1/2, e address_patch com arg_idx i32. Qualquer uso/forma diferente
        recusa a atestação; não é auditoria universal nem prova de fence.
    """
    sequencias = re.findall(r"^\s*aie\.runtime_sequence\((.*)\) attributes \{scratchpad_parameters = \[\]\} \{$",
                           texto, re.MULTILINE)
    if texto.count("aie.runtime_sequence(") != 1 or len(sequencias) != 1:
        raise ValueError("contrato HOST exige runtime_sequence única reconhecida")
    argumentos = re.findall(r"(%[^\s,:()]+)\s*:\s*memref<", sequencias[0])
    if argumentos != ["%arg0", "%arg1", "%arg2"] or len(re.findall(r"%[^\s,:()]+\s*:", sequencias[0])) != 3:
        raise ValueError("contrato HOST exige exatamente os três primeiros argumentos memref")
    linhas = [linha for linha in texto.splitlines() if "aiex.npu.address_patch" in linha]
    indices = []
    for linha in linhas:
        encontrados = re.findall(r"arg_idx\s*=\s*(\d+)\s*:\s*i32", linha)
        if not re.match(r"^\s*aiex\.npu\.address_patch\(", linha) or len(encontrados) != 1:
            raise ValueError("patch HOST fora da forma reconhecida")
        indices.append(int(encontrados[0]))
    if texto.count("arg_idx") != len(indices) or set(indices) != {0, 1, 2}:
        raise ValueError("lowering contém uso HOST extra ou não declarado")
    return {str(indice): indices.count(indice) for indice in range(3)}


def caminho_local_contrato(texto):
    """Resolve apenas para leitura os caminhos de um contrato Windows preservado.

    @param texto: caminho absoluto nativo gravado no .e3
    @return: Path do mesmo arquivo no host leitor
    @throws ValueError: caminho relativo ou UNC não suportado
    @llmdoc Só é chamada no Windows (montar_densas exige a plataforma antes).
    """
    nativo = PureWindowsPath(texto)
    if not nativo.is_absolute() or len(nativo.drive) != 2 or nativo.drive[1] != ":":
        raise ValueError("contrato exige caminho absoluto sem UNC")
    return Path(texto)


def conferir_metadados_densos(texto, forma, fontes):
    """Confere forma/fontes e integridade dos dois binários no protocolo v1/v2.

    @param texto: contrato já existente, sem executar seu conteúdo
    @param forma: forma esperada do plano denso
    @param fontes: identidade real do gerador/microkernels
    @return: linhas do contrato e caminhos textuais dos dois artefatos
    @throws ValueError: versão, campos, forma, fontes, tamanho ou hash divergente
    @llmdoc Leitor textual pequeno do protocolo existente. Reusa argumentos_gerador
        e SHA256_arquivo; não importa o gerador SDK para conferir metadados.
    """
    linhas = texto.splitlines()
    campos = [shlex.split(linha) for linha in linhas]
    if not campos or campos[0] not in (["E3PROGRAMA", "1"], ["E3PROGRAMA", "2"]):
        raise ValueError("versão de metadados densos desconhecida")
    if len(campos) != (7 if campos[0][1] == "1" else 9) or campos[-1] != ["fim"]:
        raise ValueError("campos de metadados densos incompletos ou extras")
    parametros = MOE.argumentos_gerador(forma)
    if campos[1] != ["modo", "x1bf16"] or campos[2] != ["forma", *(str(valor) for valor in parametros[1:])]:
        raise ValueError("modo/forma dos metadados densos divergentes")
    if campos[3] != ["fontes", fontes]:
        raise ValueError("fontes dos metadados densos divergentes")
    caminhos = []
    for indice, nome in ((4, "xclbin"), (5, "instrucoes")):
        campo = campos[indice]
        if len(campo) != 4 or campo[0] != nome:
            raise ValueError("campo de artefato denso inválido")
        caminho = caminho_local_contrato(campo[1])
        tamanho = caminho.stat().st_size
        if tamanho <= 0 or tamanho != int(campo[2]) or (nome == "instrucoes" and tamanho % 4):
            raise ValueError("tamanho de artefato denso divergente")
        if MOE.SHA256_arquivo(caminho) != campo[3]:
            raise ValueError("hash de artefato denso divergente")
        caminhos.append(campo[1])
    return linhas, caminhos


def texto_metadados_HOST(texto, forma, fontes):
    """Emite v2 somente após conferir binários e usos HOST do IR preservado.

    @param texto: contrato v1/v2 com os caminhos reais, conservados literalmente
    @param forma: forma densa esperada
    @param fontes: identidade do gerador/microkernels conferida pela receita
    @return: par texto v2, evidência de contagens/identidade do IR
    @throws ValueError: integridade, lowering ou contrato incompatível
    @llmdoc A declaração se vincula no mesmo .e3 a modo/fontes/forma, xclbin,
        instruções e IR reais. Novo UUID/timestamp requer metadados novos, não
        pinos ou recompilação do consumidor C++. Não altera xclbin/instruções.
    """
    linhas, caminhos = conferir_metadados_densos(texto, forma, fontes)
    IR_texto = str(PureWindowsPath(caminhos[0]).with_suffix(".prj") / "npu_dma_lowered.mlir")
    IR = caminho_local_contrato(IR_texto)
    dados = IR.read_bytes()
    contagens = atestar_usos_HOST(dados.decode("utf-8"))
    resumo = hashlib.sha256(dados).hexdigest()
    IR_citado = '"' + IR_texto.replace("\\", "\\\\").replace('"', '\\"') + '"'
    contrato = ["E3PROGRAMA 2", *linhas[1:6],
                'usos_HOST "primeiros3_address_patch_v1" 3 0 1 2',
                f"IR_HOST {IR_citado} {len(dados)} {resumo}", "fim"]
    emitido = "\n".join(contrato) + "\n"
    if linhas[0] == "E3PROGRAMA 2" and texto != emitido:
        raise ValueError("contrato v2 não corresponde aos usos HOST/IR reais")
    return emitido, {"IR_HOST": IR_texto, "SHA256_IR": resumo, "patches_HOST": contagens}


def configurar_ambiente_compilacao():
    """Configura ferramentas no próprio Python Windows, antes de importar o SDK.

    @return: dict com ambiente efetivo e ferramentas conferidas no disco
    @throws FileNotFoundError: ferramenta ou diretório do SDK ausente
    @llmdoc Respeita variáveis já definidas pelo usuário (`MLIR_AIE_REPO`, `AIECC_PATH`, `AIE_XCLBINUTIL`,
        `PEANO_INSTALL_DIR`); só deriva padrões de `MLIR_AIE_REPO` quando alguma estiver ausente. PCH desativado
        evita o subprocesso de prazo 120 s; jobs1 serializa objetos e aiecc.
    """
    exigir_windows()
    mlir_aie_env = os.environ.get("MLIR_AIE_REPO", "").strip()
    if not mlir_aie_env:
        raise FileNotFoundError(
            "MLIR_AIE_REPO is not set: point MLIR_AIE_REPO to your local AMD mlir-aie checkout "
            "(containing ironenv/Lib/site-packages and aie_kernels)."
        )
    repo_aie = Path(mlir_aie_env)
    pacote = repo_aie / "ironenv" / "Lib" / "site-packages"
    aiecc = Path(os.environ.get("AIECC_PATH", "").strip() or (pacote / "mlir_aie/bin/aiecc.exe"))
    xclbinutil = Path(os.environ.get("AIE_XCLBINUTIL", "").strip() or r"C:\Xilinx\XRT\xclbinutil.exe")
    peano = Path(os.environ.get("PEANO_INSTALL_DIR", "").strip() or (pacote / "llvm-aie"))
    xrt_dir = xclbinutil.parent
    mlir_bin = aiecc.parent
    mlir_lib = mlir_bin.parent / "lib"
    prefixos = [xrt_dir, mlir_bin, mlir_lib, xrt_dir / "lib"]
    ambiente = {
        "PEANO_INSTALL_DIR": str(peano),
        "AIECC_PATH": str(aiecc),
        "AIE_XCLBINUTIL": str(xclbinutil),
        "MLIR_AIE_REPO": str(repo_aie),
        "AIE_KERNEL_PCH": os.environ.get("AIE_KERNEL_PCH", "0"),
        "AIE_KERNEL_COMPILE_JOBS": os.environ.get("AIE_KERNEL_COMPILE_JOBS", "1"),
        "AIECC_JOBS": os.environ.get("AIECC_JOBS", "1"),
    }
    ferramentas = [aiecc, xclbinutil, peano / "bin" / "clang++.exe"]
    for caminho in [repo_aie, *ferramentas, *[p for p in prefixos if p != xrt_dir / "lib"]]:
        if not caminho.exists():
            raise FileNotFoundError(f"IRON/XRT toolchain path not found: {caminho}")
    os.environ.update(ambiente)
    existentes = [str(p) for p in prefixos if p.exists()]
    os.environ["PATH"] = ";".join([*existentes, os.environ.get("PATH", "")])
    return dict(ambiente, PATH=os.environ["PATH"], ferramentas=[str(p) for p in ferramentas])


def extrair_layout_b_memtile_canonico(ir_canonico):
    """Extrai de `ir_canonico` os canais, `bd_id`, `buffer_offset` e `lock_id` reais de `B_L3L2_{0..7}` nas MemTiles.

    @param ir_canonico: texto `npu_dma_lowered.mlir` da forma canônica que gerou o `.xclbin`
    @return: dict `col (0..7) -> dict` com `offset_32b`, `lock_prod`, `lock_cons`, `s2mm_chan`, `s2mm_bd`, `mm2s_chan`, `mm2s_bd`
    @throws RuntimeError: se qualquer coluna `0..7` não expuser `B_L3L2` unívoco em `S2MM` e `MM2S`
    @llmdoc `aiecc` escolhe livremente qual canal `S2MM` (`0` ou `1`) e qual `bd_id` (`0` vs `24`) atende `B_L3L2`
        conforme `K` (`K=2048` vs `K=2560`). Ler o layout real do IR canônico evita sobrescrever `C_L2L3`.
    """
    layout = {}
    for col in range(8):
        m_buf = re.search(
            rf"%B_L3L2_{col}__cons__buf0\s*=\s*aie\.buffer\(%mem_tile_{col}_1\)\s*\{{[^}}]*address\s*=\s*(\d+)\s*:\s*i32",
            ir_canonico,
        )
        m_pl = re.search(
            rf"%B_L3L2_{col}__cons__prodlock0\s*=\s*aie\.lock\(%mem_tile_{col}_1,\s*(\d+)\)",
            ir_canonico,
        )
        m_cl = re.search(
            rf"%B_L3L2_{col}__cons__conslock0\s*=\s*aie\.lock\(%mem_tile_{col}_1,\s*(\d+)\)",
            ir_canonico,
        )
        m_dma = re.search(
            rf"%memtile_dma_{col}_1\s*=\s*aie\.memtile_dma\(%mem_tile_{col}_1\)\s*\{{(.*?)^\s*\}}",
            ir_canonico,
            flags=re.MULTILINE | re.DOTALL,
        )
        if not (m_buf and m_pl and m_cl and m_dma):
            raise RuntimeError(f"não localizou B_L3L2_{col} ou memtile_dma_{col}_1 no IR canônico")
        addr_bytes = int(m_buf.group(1))
        if addr_bytes % 4 != 0:
            raise RuntimeError(f"endereço de B_L3L2_{col} desalinhado a 4 B: {addr_bytes}")
        corpo_dma = m_dma.group(1)
        starts = {
            bb: (direcao, int(canal))
            for direcao, canal, bb in re.findall(
                r"aie\.dma_start\((S2MM|MM2S),\s*(\d+),\s*(\^bb\d+)", corpo_dma
            )
        }
        blocos = re.split(r"^\s*(\^bb\d+):", corpo_dma, flags=re.MULTILINE)
        achados = {}
        for idx in range(1, len(blocos), 2):
            bb_nome = blocos[idx]
            bb_corpo = blocos[idx + 1]
            if f"%B_L3L2_{col}__cons__buf0" not in bb_corpo:
                continue
            if bb_nome not in starts:
                raise RuntimeError(f"bloco {bb_nome} de B_L3L2_{col} não é alvo direto de aie.dma_start")
            m_bd = re.search(r"bd_id\s*=\s*(\d+)\s*:\s*i32,\s*next_bd_id\s*=\s*(\d+)\s*:\s*i32", bb_corpo)
            if not m_bd or m_bd.group(1) != m_bd.group(2):
                raise RuntimeError(f"BD de B_L3L2_{col} em {bb_nome} fora do contrato auto-encadeado")
            direcao, canal = starts[bb_nome]
            achados[direcao] = (canal, int(m_bd.group(1)))
        if set(achados) != {"S2MM", "MM2S"}:
            raise RuntimeError(f"canais DMA de B_L3L2_{col} incompletos em memtile_dma_{col}_1: {achados}")
        layout[col] = {
            "offset_32b": 131072 + (addr_bytes // 4),
            "lock_prod": 64 + int(m_pl.group(1)),
            "lock_cons": 64 + int(m_cl.group(1)),
            "s2mm_chan": achados["S2MM"][0],
            "s2mm_bd": achados["S2MM"][1],
            "mm2s_chan": achados["MM2S"][0],
            "mm2s_bd": achados["MM2S"][1],
        }
    return layout


def gerar_rearm_memtile_mlir(grupos_linha, k_tot, sufixo, layout_b_memtile):
    """Gera instruções MLIR para reconfigurar dinamicamente `mem_tile_(0..7, 1)` para `(R=grupos_linha, K=k_tot)`.

    @param grupos_linha: repetições `M / (4 * 64)` do broadcast de B da MemTile para as 4 linhas AIE2P (`1..63`)
    @param k_tot: redução K total (`% 128 == 0`)
    @param sufixo: sufixo único de identificadores SSA (`"ini"` ou `"fim"`)
    @param layout_b_memtile: dicionário por coluna `0..7` extraído por `extrair_layout_b_memtile_canonico`
    @return: lista de linhas MLIR para injeção dentro de `aie.runtime_sequence`
    @throws ValueError: `grupos_linha` fora de `1..63` ou `k_tot` não múltiplo de 128
    @llmdoc Em AIE2P (`npu2`, `row=1`), a SRAM local da MemTile começa em `buffer_offset = 131072` palavras de 32 bits
        (`0x80000 / 4`), os semáforos locais somam `64` ao índice `aie.lock`, e `[K, 128]` `v8bfp16ebs8` ocupa
        `K * 36` palavras de 32 bits. Usa exatamente os canais `S2MM/MM2S` e `bd_id` roteados pelo `.xclbin` canônico.
    """
    if not 1 <= grupos_linha <= 63 or k_tot % 128 != 0:
        raise ValueError(f"rearm MemTile fora do contrato: grupos_linha={grupos_linha}, K={k_tot}")
    palavras_32b = k_tot * 36
    linhas = [
        f"      %c_r_{sufixo} = arith.constant {grupos_linha} : i32",
        f"      %c_rm1_{sufixo} = arith.constant {grupos_linha - 1} : i32",
        f"      %c_z_{sufixo} = arith.constant 0 : i32",
    ]
    for col in range(8):
        cfg = layout_b_memtile[col]
        off_32b = cfg["offset_32b"]
        lk_p = cfg["lock_prod"]
        lk_c = cfg["lock_cons"]
        s_ch = cfg["s2mm_chan"]
        s_bd = cfg["s2mm_bd"]
        m_ch = cfg["mm2s_chan"]
        m_bd = cfg["mm2s_bd"]
        linhas.extend([
            f"      %c_bds_{col}_{sufixo} = arith.constant {s_bd} : i32",
            f"      %c_bdm_{col}_{sufixo} = arith.constant {m_bd} : i32",
            f"      aiex.dma_channel_reset(%mem_tile_{col}_1, S2MM, {s_ch})",
            f"      aiex.dma_channel_reset(%mem_tile_{col}_1, MM2S, {m_ch})",
            f"      aiex.npu.writebd {{ bd_id = {s_bd} : i32, buffer_length = {palavras_32b} : i32, buffer_offset = {off_32b} : i32, "
            f"column = {col} : i32, row = 1 : i32, d0_size = 0 : i32, d0_stride = 0 : i32, d0_zero_after = 0 : i32, "
            f"d0_zero_before = 0 : i32, d1_size = 0 : i32, d1_stride = 0 : i32, d1_zero_after = 0 : i32, "
            f"d1_zero_before = 0 : i32, d2_size = 0 : i32, d2_stride = 0 : i32, d2_zero_after = 0 : i32, "
            f"d2_zero_before = 0 : i32, enable_packet = 0 : i32, iteration_current = 0 : i32, "
            f"iteration_size = 0 : i32, iteration_stride = 0 : i32, lock_acq_enable = 1 : i32, "
            f"lock_acq_id = {lk_p} : i32, lock_acq_val = -{grupos_linha} : i32, lock_rel_id = {lk_c} : i32, "
            f"lock_rel_val = {grupos_linha} : i32, next_bd = {s_bd} : i32, out_of_order_id = 0 : i32, "
            f"packet_id = 0 : i32, packet_type = 0 : i32, use_next_bd = 1 : i32, valid_bd = 1 : i32 }}",
            f"      aiex.npu.writebd {{ bd_id = {m_bd} : i32, buffer_length = {palavras_32b} : i32, buffer_offset = {off_32b} : i32, "
            f"column = {col} : i32, row = 1 : i32, d0_size = 0 : i32, d0_stride = 0 : i32, d0_zero_after = 0 : i32, "
            f"d0_zero_before = 0 : i32, d1_size = 0 : i32, d1_stride = 0 : i32, d1_zero_after = 0 : i32, "
            f"d1_zero_before = 0 : i32, d2_size = 0 : i32, d2_stride = 0 : i32, d2_zero_after = 0 : i32, "
            f"d2_zero_before = 0 : i32, enable_packet = 0 : i32, iteration_current = 0 : i32, "
            f"iteration_size = 0 : i32, iteration_stride = 0 : i32, lock_acq_enable = 1 : i32, "
            f"lock_acq_id = {lk_c} : i32, lock_acq_val = -1 : i32, lock_rel_id = {lk_p} : i32, "
            f"lock_rel_val = 1 : i32, next_bd = {m_bd} : i32, out_of_order_id = 0 : i32, "
            f"packet_id = 0 : i32, packet_type = 0 : i32, use_next_bd = 1 : i32, valid_bd = 1 : i32 }}",
            f"      aiex.set_lock(%B_L3L2_{col}__cons__prodlock0, %c_r_{sufixo})",
            f"      aiex.set_lock(%B_L3L2_{col}__cons__conslock0, %c_z_{sufixo})",
            f"      aiex.npu.push_queue({col}, 1, S2MM : {s_ch}) bd_id %c_bds_{col}_{sufixo} repeat %c_z_{sufixo} {{issue_token = false}} : i32, i32",
            f"      aiex.npu.push_queue({col}, 1, MM2S : {m_ch}) bd_id %c_bdm_{col}_{sufixo} repeat %c_rm1_{sufixo} {{issue_token = false}} : i32, i32",
        ])
    return linhas


def _mapear_rotas_shim_E3(ir_texto):
    """Mapeia cada canal Shim DMA `(col, direcao, canal)` ao seu destino lógico (`A`, `B:col` ou `C:col`) no IR baixado.

    @param ir_texto: `npu_dma_lowered.mlir` completo (antes ou depois do rearm)
    @return: dict `(col_shim, "MM2S"|"S2MM", canal_shim) -> str`
    @throws RuntimeError: rota incompleta ou ambígua entre `shim_mux`, `switchbox_0`, `switchbox_1` e `memtile_dma`
    """
    limpo = _remover_loc_mlir(ir_texto)
    mux_mm2s, mux_s2mm = {}, {}
    for m in re.finditer(r"^    %shim_mux_\d+_0\s*=\s*aie\.shim_mux\(%shim_noc_tile_(\d+)_0\)\s*\{(.*?)^    \}", limpo, re.M | re.S):
        c = int(m.group(1))
        for ch, n_p in re.findall(r"aie\.connect<DMA\s*:\s*(\d+),\s*North\s*:\s*(\d+)>", m.group(2)):
            mux_mm2s[(c, int(ch))] = int(n_p)
        for n_p, ch in re.findall(r"aie\.connect<North\s*:\s*(\d+),\s*DMA\s*:\s*(\d+)>", m.group(2)):
            mux_s2mm[(c, int(ch))] = int(n_p)

    sw0 = {}
    for m in re.finditer(r"^    %switchbox_\d+_0\s*=\s*aie\.switchbox\(%shim_noc_tile_(\d+)_0\)\s*\{(.*?)^    \}", limpo, re.M | re.S):
        c = int(m.group(1))
        for d_in, p_in, d_out, p_out in re.findall(
            r"aie\.connect<(South|North|East|West)\s*:\s*(\d+),\s*(South|North|East|West)\s*:\s*(\d+)>", m.group(2)
        ):
            sw0.setdefault((c, d_in, int(p_in)), []).append((d_out, int(p_out)))

    sw1 = {}
    for m in re.finditer(r"^    %switchbox_\d+_1\s*=\s*aie\.switchbox\(%mem_tile_(\d+)_1\)\s*\{(.*?)^    \}", limpo, re.M | re.S):
        c = int(m.group(1))
        for d_in, p_in, d_out, p_out in re.findall(
            r"aie\.connect<(South|North|East|West|DMA)\s*:\s*(\d+),\s*(South|North|East|West|DMA)\s*:\s*(\d+)>",
            m.group(2),
        ):
            sw1.setdefault((c, d_in, int(p_in)), []).append((d_out, int(p_out)))

    mem_s2mm, mem_mm2s = {}, {}
    for m in re.finditer(r"^    %memtile_dma_\d+_1\s*=\s*aie\.memtile_dma\(%mem_tile_(\d+)_1\)\s*\{(.*?)^    \}", limpo, re.M | re.S):
        c = int(m.group(1))
        corpo = m.group(2)
        starts = {
            bb: (direcao, int(ch))
            for direcao, ch, bb in re.findall(r"aie\.dma_start\((S2MM|MM2S),\s*(\d+),\s*(\^bb\d+)", corpo)
        }
        blocos = re.split(r"^\s*(\^bb\d+):", corpo, flags=re.M)
        for idx in range(1, len(blocos), 2):
            bb_nome, bb_corpo = blocos[idx], blocos[idx + 1]
            if bb_nome not in starts:
                continue
            direcao, ch = starts[bb_nome]
            if f"%B_L3L2_{c}__cons__buf0" in bb_corpo and direcao == "S2MM":
                mem_s2mm[(c, ch)] = f"B:{c}"
            elif f"%C_L2L3_{c}__buf0" in bb_corpo and direcao == "MM2S":
                mem_mm2s[(c, ch)] = f"C:{c}"

    oposto = {"North": ("South", 0, 1), "South": ("North", 0, -1), "East": ("West", 1, 0), "West": ("East", -1, 0)}
    rotas = {}

    for (c0, ch), p_mux in mux_mm2s.items():
        fila = [(c0, 0, "South", p_mux)]
        finais = set()
        vistos = set()
        while fila:
            cx, ry, d_in, p_in = fila.pop()
            if (cx, ry, d_in, p_in) in vistos:
                continue
            vistos.add((cx, ry, d_in, p_in))
            tabela = sw0 if ry == 0 else sw1
            for d_out, p_out in tabela.get((cx, d_in, p_in), []):
                if ry == 1 and d_out == "DMA":
                    finais.add(mem_s2mm.get((cx, p_out), f"MEM_DMA:{cx}:{p_out}"))
                elif ry == 1 and d_out == "North":
                    finais.add(f"CORE_NORTH:{cx}:{p_out}")
                elif d_out in oposto:
                    d_prox, dx, dy = oposto[d_out]
                    nx, ny = cx + dx, ry + dy
                    if 0 <= nx < 8 and ny in (0, 1):
                        fila.append((nx, ny, d_prox, p_out))
        if not finais:
            raise RuntimeError(f"rota Shim MM2S ({c0}, {ch}) sem destino no IR baixado")
        rotas[(c0, "MM2S", ch)] = ",".join(sorted(finais))

    sw0_rev, sw1_rev = {}, {}
    for (cx, d_in, p_in), outs in sw0.items():
        for d_out, p_out in outs:
            sw0_rev.setdefault((cx, d_out, p_out), []).append((d_in, p_in))
    for (cx, d_in, p_in), outs in sw1.items():
        for d_out, p_out in outs:
            sw1_rev.setdefault((cx, d_out, p_out), []).append((d_in, p_in))

    for (c0, ch), p_mux in mux_s2mm.items():
        fila = [(c0, 0, "South", p_mux)]
        origens = set()
        vistos = set()
        while fila:
            cx, ry, d_out, p_out = fila.pop()
            if (cx, ry, d_out, p_out) in vistos:
                continue
            vistos.add((cx, ry, d_out, p_out))
            tabela = sw0_rev if ry == 0 else sw1_rev
            for d_in, p_in in tabela.get((cx, d_out, p_out), []):
                if ry == 1 and d_in == "DMA":
                    origens.add(mem_mm2s.get((cx, p_in), f"MEM_DMA:{cx}:{p_in}"))
                elif d_in in oposto:
                    d_ant, dx, dy = oposto[d_in]
                    nx, ny = cx + dx, ry + dy
                    if 0 <= nx < 8 and ny in (0, 1):
                        fila.append((nx, ny, d_ant, p_in))
        if not origens:
            raise RuntimeError(f"rota Shim S2MM ({c0}, {ch}) sem origem no IR baixado")
        rotas[(c0, "S2MM", ch)] = ",".join(sorted(origens))

    return rotas


def _assinatura_nucleos_e_pacotes_E3(ir_texto):
    """Extrai de `assinatura_dispositivo_estatico_E3` todas as operações fora da MemTile (`row != 1`), normalizando ordem.

    @param ir_texto: `npu_dma_lowered.mlir` completo
    @return: lista ordenada `(indice_device, operacao_canonica)` cobrindo os 32 núcleos AIE2P, Shims de controle, fios e overlay
    @throws ValueError: desbalanceamento de chaves no IR estático
    """
    estatico = assinatura_dispositivo_estatico_E3(ir_texto)
    ops_estaticas = []
    prof = 0
    indice_device = 0
    op_atual = []
    for linha in estatico.splitlines():
        s = linha.strip()
        if not s:
            continue
        delta = linha.count("{") - linha.count("}")
        if prof < 2:
            if "aie.device(" in s:
                indice_device += 1
            prof += delta
            continue
        op_atual.append(linha.rstrip())
        prof += delta
        if prof < 2:
            op_atual = []
            continue
        if prof == 2:
            cab = op_atual[0].strip()
            bloco = op_atual
            op_atual = []
            if (
                re.match(r"%(B_L3L2|C_L2L3)_\d+__", cab)
                or "aie.memtile_dma(%mem_tile_" in cab
                or "aie.switchbox(%mem_tile_" in cab
            ):
                continue
            if "aie.shim_mux(%shim_noc_tile_" in cab:
                sem_conn = [ln for ln in bloco if "aie.connect<" not in ln]
                if len(sem_conn) <= 2:
                    continue
                bloco = sem_conn
            elif "aie.switchbox(%shim_noc_tile_" in cab:
                bloco = [ln for ln in bloco if "aie.connect<" not in ln]
            ops_estaticas.append((indice_device, "\n".join(bloco)))
    if prof != 0 or op_atual:
        raise ValueError("desbalanceamento de chaves ao extrair assinatura estática dos núcleos E3")
    return sorted(ops_estaticas)


def validar_compatibilidade_rearm_estatico_E3(ir_orig, ir_can, forma, nome_forma, nome_can):
    """Confere antes de reescrever `npu_dma_lowered.mlir` que o lowering original de `nome_forma` é 100% compatível com `ir_can`.

    @param ir_orig: `npu_dma_lowered.mlir` original produzido por `aiecc` para `nome_forma`
    @param ir_can: `npu_dma_lowered.mlir` da forma canônica `nome_can` dona do `.xclbin`
    @param forma: dicionário da forma rearmada (`reducao` = K, `linhas`, `linhas_C`)
    @param nome_forma: nome do contrato `.e3` rearmado
    @param nome_can: nome do contrato `.e3` canônico
    @return: None
    @throws RuntimeError: qualquer divergência em RTPs/locks/buffers/BDs/ELFs dos 32 núcleos, rotas Shim->FIFO ou colisão SRAM MemTile
    """
    ass_orig = _assinatura_nucleos_e_pacotes_E3(ir_orig)
    ass_can = _assinatura_nucleos_e_pacotes_E3(ir_can)
    if ass_orig != ass_can:
        raise RuntimeError(
            f"--universal-rtp recusado no rearm de {nome_forma} contra {nome_can}: "
            "endereços de RTP, locks, buffers, BDs ou ELFs dos 32 núcleos AIE2P divergem do xclbin canônico"
        )
    rotas_orig = _mapear_rotas_shim_E3(ir_orig)
    rotas_can = _mapear_rotas_shim_E3(ir_can)
    if rotas_orig != rotas_can:
        raise RuntimeError(
            f"--universal-rtp recusado no rearm de {nome_forma} contra {nome_can}: "
            f"mapeamento de canais Shim DMA diverge ({rotas_orig} != {rotas_can})"
        )
    layout_b = extrair_layout_b_memtile_canonico(ir_can)
    bytes_b_rearm = int(forma["reducao"]) * 144
    limpo_can = _remover_loc_mlir(ir_can)
    for col in range(8):
        off_b = (layout_b[col]["offset_32b"] - 131072) * 4
        fim_b = off_b + bytes_b_rearm
        if off_b < 0 or fim_b > 524288:
            raise RuntimeError(
                f"--universal-rtp recusado no rearm de {nome_forma}: B_L3L2_{col} [{off_b}, {fim_b}) excede SRAM MemTile"
            )
        m_c = re.search(
            rf"%C_L2L3_{col}__buf0\s*=\s*aie\.buffer\(%mem_tile_{col}_1\)\s*\{{[^}}]*address\s*=\s*(\d+)\s*:\s*i32[^}}]*\}}\s*:\s*memref<(\d+)xbf16>",
            limpo_can,
        )
        if not m_c:
            raise RuntimeError(f"não localizou C_L2L3_{col}__buf0 no IR canônico {nome_can}")
        off_c = int(m_c.group(1))
        fim_c = off_c + int(m_c.group(2)) * 2
        if max(off_b, off_c) < min(fim_b, fim_c):
            raise RuntimeError(
                f"--universal-rtp recusado no rearm de {nome_forma}: B_L3L2_{col} [{off_b}, {fim_b}) "
                f"sobrepõe C_L2L3_{col} [{off_c}, {fim_c}) na MemTile do canônico {nome_can}"
            )


def _substituir_runtime_sequence_em_canonico(ir_canonico, ir_rearm_lowered):
    """Combina o `aie.device` estático do `.xclbin` canônico com os `@blockwrite_data_*` e `aie.runtime_sequence` baixados.

    @param ir_canonico: `npu_dma_lowered.mlir` da forma canônica que gerou o `.xclbin`
    @param ir_rearm_lowered: IR baixado por `aie-opt` contendo os `@blockwrite_data_*` e `aie.runtime_sequence` da forma rearmada
    @return: texto MLIR completo de `npu_dma_lowered.mlir` correspondente exatamente ao par `(xclbin_canonico, out.bin)`
    """
    bw_novos = [
        ln for ln in ir_rearm_lowered.splitlines()
        if ln.strip().startswith('memref.global "private" constant @blockwrite_data_')
    ]
    m_seq_novo = re.search(
        r"(^\s*aie\.runtime_sequence\([^\n]*\{\n.*?^    \}\s*(?:loc\([^\n]*\))?\n)",
        ir_rearm_lowered,
        flags=re.MULTILINE | re.DOTALL,
    )
    if not m_seq_novo:
        raise RuntimeError("não extraiu aie.runtime_sequence baixada do IR rearmado")
    bloco_novo = ("\n".join(bw_novos) + "\n" if bw_novos else "") + m_seq_novo.group(1)

    linhas_can = [
        ln for ln in ir_canonico.splitlines(keepends=True)
        if not ln.strip().startswith('memref.global "private" constant @blockwrite_data_')
    ]
    sem_bw_can = "".join(linhas_can)
    m_seq_can = re.search(
        r"(^\s*aie\.runtime_sequence\([^\n]*\{\n.*?^    \}\s*(?:loc\([^\n]*\))?\n)",
        sem_bw_can,
        flags=re.MULTILINE | re.DOTALL,
    )
    if not m_seq_can:
        raise RuntimeError("não localizou aie.runtime_sequence no IR canônico")
    return sem_bw_can[:m_seq_can.start()] + bloco_novo + sem_bw_can[m_seq_can.end():]


def compilar_forma_densa(modulo, forma, destino, rtp_universal=False, *, cache_objs=None, canonico_rearm=None):
    """Materializa MLIR, compila objetos e só depois baixa para xclbin/instruções.

    @param modulo: gerador canônico carregado de cópia isolada
    @param forma: especialização exata x1bf16 da projeção
    @param destino: diretório novo da forma
    @param rtp_universal: verdadeiro para compilar variante universal parametrizada por RTP
    @param cache_objs: pasta opcional para reaproveitar objetos `.o` idênticos dos núcleos AIE2P
    @param canonico_rearm: tupla opcional `(xclbin_canonico, ir_canonico_texto, grupos_linha_can, k_can)` para formas
        `_lr_urtp` que compartilham o `.xclbin` canônico com rearm dinâmico de MemTile
    @return: par Path xclbin, Path instruções reais
    @throws Exception: geração, compilação ou saída incompleta
    """
    from aie.utils.compile.utils import compile_mlir_module
    kwargs = {"rtp_universal": True} if rtp_universal else {}
    if int(forma.get("grupos_moe", 1)) > 1:
        kwargs["grupos_moe"] = int(forma["grupos_moe"])
    nome = modulo.nome_artefato(*MOE.argumentos_gerador(forma), **kwargs)
    trabalho = destino / f"{nome}.prj"
    trabalho.mkdir(parents=True, exist_ok=False)
    programa = modulo.montar(*MOE.argumentos_gerador(forma), **kwargs)
    compilavel = programa.compilable
    MLIR = compilavel.generate_mlir()
    texto = MLIR.operation.get_asm(enable_debug_info=True)
    gravar_novo(trabalho / "gerado.mlir", texto)
    gerado = compilavel._generated
    if cache_objs is not None:
        objs = list(cache_objs.glob("*.o")) if cache_objs.is_dir() else []
        if not objs:
            cache_objs.mkdir(parents=True, exist_ok=True)
            compilavel._build_kernels(cache_objs, gerado.external_kernels, {}, gerado.devices)
            objs = list(cache_objs.glob("*.o"))
        for obj in objs:
            shutil.copy2(obj, trabalho / obj.name)
    else:
        compilavel._build_kernels(trabalho, gerado.external_kernels, {}, gerado.devices)

    xclbin, instrucoes = destino / f"{nome}.xclbin", destino / f"{nome}.bin"
    grupos_linha = forma["linhas"] // (4 * forma["linhas_C"])
    precisa_rearm = (
        canonico_rearm is not None
        and forma.get("passos_L2") == "r"
        and (grupos_linha != canonico_rearm[2] or forma["reducao"] != canonico_rearm[3])
    )
    compile_mlir_module(
        texto,
        insts_path=instrucoes,
        xclbin_path=None if canonico_rearm is not None else xclbin,
        work_dir=trabalho,
        options=[*compilavel.aiecc_flags, "--dump-intermediates", "--nthreads=1"],
        use_chess=False,
        device=None,
        build_link_files=None,
        verbose=True,
    )
    if canonico_rearm is not None:
        shutil.copyfile(canonico_rearm[0], xclbin)
    if precisa_rearm:
        ir_low_path = trabalho / "npu_dma_lowered.mlir"
        ir_low = ir_low_path.read_text(encoding="utf-8")
        validar_compatibilidade_rearm_estatico_E3(ir_low, canonico_rearm[1], forma, f"{nome}.e3", canonico_rearm[4])
        gravar_novo(trabalho / "npu_dma_lowered_original.mlir", ir_low)
        layout_b = extrair_layout_b_memtile_canonico(canonico_rearm[1])
        prologo = "\n".join(gerar_rearm_memtile_mlir(grupos_linha, forma["reducao"], "ini", layout_b))
        epilogo = "\n".join(gerar_rearm_memtile_mlir(canonico_rearm[2], canonico_rearm[3], "fim", layout_b))
        m_seq = re.search(r"(^\s*aie\.runtime_sequence\([^\n]*\{\n)", ir_low, flags=re.MULTILINE)
        if not m_seq:
            raise RuntimeError(f"não localizou início de aie.runtime_sequence em {ir_low_path}")
        pos_ini = m_seq.end()
        m_fim = re.search(r"^    \}\s*(?:loc\([^\n]*\))?\n", ir_low[pos_ini:], flags=re.MULTILINE)
        if not m_fim:
            raise RuntimeError(f"não localizou fim de aie.runtime_sequence em {ir_low_path}")
        pos_fim = pos_ini + m_fim.start()
        ir_com_rearm = ir_low[:pos_ini] + prologo + "\n" + ir_low[pos_ini:pos_fim] + epilogo + "\n" + ir_low[pos_fim:]
        ir_in = _substituir_runtime_sequence_em_canonico(canonico_rearm[1], ir_com_rearm)
        arq_in = trabalho / "rearm_input.mlir"
        arq_opt = trabalho / "rearm_lowered.mlir"
        arq_in.write_text(ir_in, encoding="utf-8", newline="\n")
        aie_bin_dir = Path(os.environ["AIECC_PATH"]).parent
        aie_opt = aie_bin_dir / "aie-opt.exe"
        aie_translate = aie_bin_dir / "aie-translate.exe"
        for cmd in (
            [str(aie_opt), "--aie-lower-dma-channel-reset", "--aie-lower-set-lock", "--aie-dma-to-npu",
             "--canonicalize", str(arq_in), "-o", str(arq_opt)],
            [str(aie_translate), "--aie-npu-to-binary", "--aie-output-binary", str(arq_opt), "-o", str(instrucoes)],
        ):
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"falha no rearm MemTile ({' '.join(cmd)}):\n{res.stdout}\n{res.stderr}")
        ir_combinado = _substituir_runtime_sequence_em_canonico(
            canonico_rearm[1], arq_opt.read_text(encoding="utf-8")
        )
        ir_low_path.write_text(ir_combinado, encoding="utf-8", newline="\n")
    if not xclbin.is_file() or not instrucoes.is_file():
        raise RuntimeError(f"compilação sem ambos os artefatos finais: {destino}")
    return xclbin, instrucoes


def montar_densas(plano, gerador, destino, compilar):
    """Compila ou confere contratos densos pelo montador existente, sem executar NPU.

    @param plano: formas e divisões produzidas por planejar
    @param gerador: caminho da cópia isolada de gemm_e3_npu.py e seus microkernels
    @param destino: pasta nativa nova ao compilar, existente ao verificar
    @param compilar: True para compilar; False apenas confere plano e hashes
    @return: None
    @throws Exception: plataforma, identidade, plano, compilação ou contrato divergente
    @llmdoc Reusa o texto E3PROGRAMA1 como base e emite v2 após atestar usos HOST
        no lowering; verificar aceita v1 legado e confere integralmente v2.
        O recibo final só existe após todas as formas; falha preserva parcial.
        Seleção NPU2/8 colunas é estática, antes da compilação; não consulta device.
    """
    exigir_windows()
    if compilar:
        validar_destino(str(destino))
    else:
        caminho = PureWindowsPath(str(destino))
        if str(destino).startswith(("\\\\", "//")) or not caminho.is_absolute() or len(caminho.drive) != 2:
            raise ValueError("verificar exige diretório absoluto com unidade nativa")
        if not destino.is_dir():
            raise FileNotFoundError(f"diretório de contratos ausente: {destino}")
    fontes = MOE.identidade_fontes(gerador)
    plano_identificado = dict(plano, fontes=fontes)
    texto_plano = json.dumps(plano_identificado, ensure_ascii=False, indent=2) + "\n"
    arq_plano = nome_arquivo_plano(plano)
    if compilar:
        ambiente = configurar_ambiente_compilacao()
        destino.mkdir(parents=True, exist_ok=False)
        gravar_novo(destino / "ambiente_compilacao.json", json.dumps(ambiente, ensure_ascii=False, indent=2) + "\n")
        gravar_novo(destino / arq_plano, texto_plano)
        import aie.iron as iron
        from aie.iron.device import from_name
        iron.set_current_device(from_name("npu2", n_cols=8))
        logging.basicConfig(level=logging.DEBUG)
    elif (destino / arq_plano).read_text(encoding="utf-8") != texto_plano:
        raise ValueError(f"plano denso existente ({arq_plano}) diverge de formas, divisões ou fontes")
    programas = {nome: registro["forma"] for nome, registro in plano["formas"].items()}
    rtp_univ = bool(plano.get("rtp_universal"))
    xclbin_canonico_forma = None
    dispositivo_estatico_sha256 = None
    xclbins_originais_sha256 = {}
    if compilar:
        modulo = MOE.carregar_gerador(gerador)
        xclbin_canonico = None
        assinatura_canonica = None
        canonico_rearm = None
        cache_objs = (destino / "_cache_objs") if rtp_univ else None
        for nome, forma in programas.items():
            xclbin, instrucoes = compilar_forma_densa(
                modulo, forma, destino / nome.removesuffix(".e3"),
                rtp_universal=rtp_univ, cache_objs=cache_objs, canonico_rearm=canonico_rearm
            )
            if rtp_univ:
                ir_lowered = xclbin.with_suffix(".prj") / "npu_dma_lowered.mlir"
                if not ir_lowered.is_file():
                    raise FileNotFoundError(f"IR baixado ausente para conferência universal-rtp: {ir_lowered}")
                ir_texto = ir_lowered.read_text(encoding="utf-8")
                assinatura_atual = assinatura_dispositivo_estatico_E3(ir_texto)
                if xclbin_canonico is None:
                    xclbins_originais_sha256[nome] = MOE.SHA256_arquivo(xclbin)
                    xclbin_canonico = xclbin
                    xclbin_canonico_forma = nome
                    assinatura_canonica = assinatura_atual
                    dispositivo_estatico_sha256 = hashlib.sha256(assinatura_canonica.encode("utf-8")).hexdigest()
                    canonico_rearm = (
                        xclbin_canonico,
                        ir_texto,
                        forma["linhas"] // (4 * forma["linhas_C"]),
                        forma["reducao"],
                        xclbin_canonico_forma,
                    )
                else:
                    xclbins_originais_sha256[nome] = f"reuso_canonico:{xclbin_canonico_forma}"
                    if assinatura_atual != assinatura_canonica:
                        raise RuntimeError(
                            f"--universal-rtp recusado: o desenho estático aie.device de {nome} diverge do canônico "
                            f"{xclbin_canonico_forma}; compartilhar o xclbin corromperia endereços de RTP/locks/BDs"
                        )
                    shutil.copyfile(xclbin_canonico, xclbin)
            texto, _ = texto_metadados_HOST(MOE.texto_metadados(forma, fontes, xclbin, instrucoes), forma, fontes)
            MOE.gravar_sem_sobrescrever(destino / nome, texto)
        if cache_objs is not None and cache_objs.is_dir():
            shutil.rmtree(cache_objs)
    else:
        xclbin_sha_esperado = None
        assinatura_ir_esperada = None
        ir_ref_texto = None
        forma_ref = None
        grupos_ref = None
        k_ref = None
        for nome, forma in programas.items():
            texto = (destino / nome).read_text(encoding="utf-8")
            _, caminhos = conferir_metadados_densos(texto, forma, fontes)
            if texto.startswith("E3PROGRAMA 2\n"):
                texto_metadados_HOST(texto, forma, fontes)
            if rtp_univ:
                xcl_path = caminho_local_contrato(caminhos[0])
                ir_path = caminho_local_contrato(str(PureWindowsPath(caminhos[0]).with_suffix(".prj") / "npu_dma_lowered.mlir"))
                xcl_sha = MOE.SHA256_arquivo(xcl_path)
                ir_txt_atual = ir_path.read_text(encoding="utf-8")
                ass_ir = assinatura_dispositivo_estatico_E3(ir_txt_atual)
                grupos_atual = forma["linhas"] // (4 * forma["linhas_C"])
                if xclbin_sha_esperado is None:
                    xclbin_sha_esperado = xcl_sha
                    assinatura_ir_esperada = ass_ir
                    ir_ref_texto = ir_txt_atual
                    forma_ref = nome
                    grupos_ref = grupos_atual
                    k_ref = forma["reducao"]
                else:
                    if xcl_sha != xclbin_sha_esperado:
                        raise ValueError(f"verificar --universal-rtp: hash do xclbin de {nome} diverge de {forma_ref}")
                    if ass_ir != assinatura_ir_esperada:
                        raise ValueError(
                            f"verificar --universal-rtp: desenho estático aie.device de {nome} diverge de {forma_ref}"
                        )
                    eh_rearm = forma.get("passos_L2") == "r" and (grupos_atual != grupos_ref or forma["reducao"] != k_ref)
                    ir_orig_path = ir_path.with_name("npu_dma_lowered_original.mlir")
                    if eh_rearm and not ir_orig_path.is_file():
                        raise FileNotFoundError(
                            f"verificar --universal-rtp: IR original pré-rearm ausente para {nome}: {ir_orig_path}"
                        )
                    if ir_orig_path.is_file():
                        validar_compatibilidade_rearm_estatico_E3(
                            ir_orig_path.read_text(encoding="utf-8"), ir_ref_texto, forma, nome, forma_ref
                        )
    if compilar:
        recibo = {"acao": "compilar", "fontes_E3": fontes, "formas": list(programas),
                  "gerador_densa_sha256": MOE.SHA256_arquivo(Path(__file__).resolve()),
                  "gerador_MoE_sha256": MOE.SHA256_arquivo(Path(MOE.__file__).resolve()),
                  "contratos_sha256": {nome: MOE.SHA256_arquivo(destino / nome) for nome in programas},
                  "hardware_executado": False, "guarda_E3_alterada": False}
        if rtp_univ:
            recibo["rtp_universal"] = {
                "xclbin_canonico_forma": xclbin_canonico_forma,
                "dispositivo_estatico_sha256": dispositivo_estatico_sha256,
                "xclbins_originais_sha256": xclbins_originais_sha256,
            }
        gravar_novo(destino / "recibo_compilacao_densas.json",
                    json.dumps(recibo, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"acao": "compilar" if compilar else "verificar", "formas": len(programas),
                      "fontes_E3": fontes, "destino": str(destino)}, ensure_ascii=False))


def principal():
    """CLI: listar, gerar MLIR, compilar ou verificar as formas densas.

    @return: None
    @throws ValueError: argumento, divisão, K sem forma ou destino inválido
    @throws FileExistsError: destino existente
    @throws Exception: erro do SDK na geração, sem retry
    @llmdoc Gerar cria o diretório depois do MLIR em memória. Compilar exige saída
        nova e preserva parcial em falha; verificar só lê. Arquivos em modo "x";
        recibos finais não são emitidos para compilação incompleta.
    """
    analisador = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    analisador.add_argument("acao", choices=("listar", "gerar", "compilar", "verificar"))
    analisador.add_argument("--projecoes", nargs="+", default=list(PROJECOES_PADRAO), choices=list(PROJECOES))
    analisador.add_argument("--M", nargs="+", type=int, default=list(M_PADRAO), dest="valores_M")
    analisador.add_argument("--M-projecao", action="append", default=[], metavar="PROJECAO=M1,M2,...",
                            help="sobrepõe a lista de M de uma projeção específica")
    analisador.add_argument("--canais-npu", action="append", default=[], metavar="PROJECAO=CANAIS",
                            help="sobrepõe a divisão padrão de uma projeção")
    analisador.add_argument("--gerador", help="cópia isolada de gemm_e3_npu.py (exceto listar)")
    analisador.add_argument("--destino", help="pasta nativa do Windows: nova, ou existente em verificar")
    analisador.add_argument("--universal-rtp", action="store_true",
                            help="gera formas com RTP dinâmico compartilhando um único xclbin canônico")
    analisador.add_argument("--residente-b", action="store_true",
                            help="com --universal-rtp, mantém B residente em MemTile (passos_L2='r', contratos *_lr_urtp.e3)")
    argumentos = analisador.parse_args()
    canais = {}
    for item in argumentos.canais_npu:
        projecao, separador, valor = item.partition("=")
        if not separador or projecao not in PROJECOES or projecao in canais:
            raise ValueError(f"--canais-npu inválido ou repetido: {item}")
        canais[projecao] = int(valor)
    m_por_proj = {}
    for item in argumentos.M_projecao:
        projecao, separador, texto_m = item.partition("=")
        if not separador or projecao not in PROJECOES or projecao in m_por_proj or not texto_m:
            raise ValueError(f"--M-projecao inválido ou repetido: {item}")
        m_por_proj[projecao] = [int(x) for x in texto_m.split(",") if x]
        if not m_por_proj[projecao]:
            raise ValueError(f"--M-projecao vazio: {item}")
    plano = planejar(argumentos.projecoes, argumentos.valores_M, canais,
                     rtp_universal=argumentos.universal_rtp, residente_b=argumentos.residente_b,
                     m_por_projecao=m_por_proj)
    if argumentos.acao == "listar":
        if argumentos.gerador or argumentos.destino:
            raise ValueError("listar não aceita --gerador/--destino")
        print(json.dumps(plano, ensure_ascii=False, indent=2))
        return
    if not argumentos.gerador or not argumentos.destino:
        raise ValueError(f"{argumentos.acao} exige --gerador e --destino")
    if argumentos.acao in ("compilar", "verificar"):
        montar_densas(plano, Path(argumentos.gerador).resolve(), Path(argumentos.destino),
                      argumentos.acao == "compilar")
        return
    validar_destino(argumentos.destino)
    exigir_windows()
    gerador = Path(argumentos.gerador).resolve()
    recibo = {"acao": "gerar", "somente_MLIR": True, "compile_chamado": False, "argv": sys.argv,
              "gerador_densa_sha256": MOE.SHA256_arquivo(Path(__file__).resolve()),
              "gerador_MoE_sha256": MOE.SHA256_arquivo(Path(MOE.__file__).resolve()),
              "gemm_e3_npu_sha256": MOE.SHA256_arquivo(gerador),
              "fontes_E3": MOE.identidade_fontes(gerador)}
    textos = gerar_MLIR(plano, gerador)
    texto_plano = json.dumps(plano, ensure_ascii=False, indent=2) + "\n"
    destino = Path(argumentos.destino)
    destino.mkdir(parents=True, exist_ok=False)
    arq_plano = nome_arquivo_plano(plano)
    arquivos = {arq_plano: gravar_novo(destino / arq_plano, texto_plano)}
    for nome, texto in textos.items():
        arquivos[f"{nome}.mlir"] = gravar_novo(destino / f"{nome}.mlir", texto)
    recibo["arquivos_sha256"] = arquivos
    gravar_novo(destino / "recibo_densas.json", json.dumps(recibo, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"acao": "gerar", "formas": len(textos), "destino": str(destino)}, ensure_ascii=False))


if __name__ == "__main__":
    principal()
