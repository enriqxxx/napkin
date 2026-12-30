"""Testes unitários em CPU da qualidade de conversão (`quantizacao_mx.py` e `conversor_qwen4.py` v2).

Responsabilidades:
- Verificar que `construir_lut_fp8_bf16` elimina por padrão o duplo arredondamento `FP32 -> BF16 -> FP8 E4M3FN`
  (mantendo `arredondar_quociente_bf16=True` para paridade legada Quark 0.13);
- Verificar `quantizar_mxfp4_f32_mse` e `quantizar_mxfp4_bf16_mse` na busca por menor erro quadrático entre
  `{e_ceil, max(0, e_ceil - 1), max(0, e_ceil - 2)}` por grupo de 32 elementos;
- Verificar que `conversor_qwen4` (`qwen4-35b-a3b/v2`) preserva `mlp.shared_expert.{gate,up,down}_proj.weight` em BF16
  cru byte a byte sem gerar `.weight_scale`, e que `cli.conferir_pesos` aceita checkpoints Qwen4 v1 e v2;
- Verificar `atualizar_shared_expert_bf16` migrando um mini-checkpoint sintético v1 para v2 de forma atômica,
  preservando todos os demais tensores byte a byte, atualizando `model.safetensors.index.json` e
  `conversao-qwen4.json`, e retornando `False` sem rede quando a pasta já é v2.

@package tests.test_conversor_qwen4_v2
@llmdoc Roda 100% em CPU sobre arrays e safetensors sintéticos em diretórios temporários, sem rede e sem GPU.
"""

from __future__ import annotations

import json
import shutil
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from napkin import cli
from napkin.converters import conversor_qwen4 as cq
from napkin.converters import quantizacao_mx as qmx


def _montar_safetensors(tensores: list[tuple[str, str, tuple[int, ...], bytes]], metadados: dict | None = None) -> bytes:
    """Serializa uma lista `(nome, dtype, forma, dados)` em um arquivo `.safetensors` válido.

    @param tensores Lista ordenada de tensores e seus bytes brutos.
    @param metadados Dicionário opcional `__metadata__`.
    @return bytes Conteúdo completo do arquivo safetensors.
    """
    cabecalho: dict = {}
    if metadados is not None:
        cabecalho["__metadata__"] = metadados
    cursor = 0
    corpos: list[bytes] = []
    for nome, dtype, forma, bruto in tensores:
        cabecalho[nome] = {"dtype": dtype, "shape": list(forma), "data_offsets": [cursor, cursor + len(bruto)]}
        cursor += len(bruto)
        corpos.append(bruto)
    texto = json.dumps(cabecalho, separators=(",", ":")).encode("utf-8")
    texto += b" " * (-len(texto) % 8)
    return struct.pack("<Q", len(texto)) + texto + b"".join(corpos)


class _FonteMemoria:
    """Fonte HTTP Range simulada em memória com a mesma interface pública de `conversor_qwen4.Fonte`.

    @llmdoc Registra todas as faixas `(arquivo, inicio, tamanho)` lidas para auditar que `atualizar_shared_expert_bf16`
            baixa exclusivamente cabeçalhos e tensores `shared_expert`.
    """

    def __init__(self, arquivos: dict[str, bytes], repositorio: str = "amd/Qwen4-35B-A3B-Quark-MXFP4",
                 revisao: str = "3a6923b99623cdad0d42ad68935a7fbc7d85cce5") -> None:
        """Inicializa o mapa de arquivos em memória."""
        self.arquivos = dict(arquivos)
        self.repositorio = repositorio
        self.revisao = revisao
        self.raiz = f"https://huggingface.co/{repositorio}/resolve/{revisao}"
        self.conexoes = 2
        self.bytes_lidos = 0
        self.leituras_range: list[tuple[str, int, int]] = []

    def listar(self) -> list[str]:
        """Devolve a lista ordenada de arquivos simulados."""
        return sorted(self.arquivos)

    def ler_arquivo(self, relativo: str) -> bytes:
        """Lê um arquivo inteiro da memória."""
        dados = self.arquivos[relativo]
        self.bytes_lidos += len(dados)
        return dados

    def ler(self, relativo: str, inicio: int, tamanho: int, *, cancelar=None) -> bytes:
        """Lê uma faixa exata `[inicio, inicio + tamanho)` da memória."""
        if tamanho == 0:
            return b""
        fatia = self.arquivos[relativo][inicio:inicio + tamanho]
        if len(fatia) != tamanho:
            raise RuntimeError(f"short read on {relativo}: {len(fatia)} != {tamanho}")
        self.bytes_lidos += tamanho
        self.leituras_range.append((relativo, inicio, tamanho))
        return fatia

    def ler_em_blocos(self, relativo: str, inicio: int, tamanho: int, bloco: int, *, cancelar=None):
        """Gera blocos sequenciais a partir de `ler`."""
        for desloc in range(0, tamanho, bloco):
            tam = min(bloco, tamanho - desloc)
            yield self.ler(relativo, inicio + desloc, tam)


def _config_mini_qwen4(camadas: int = 2, oculto: int = 64, inter_comp: int = 32, partes_ngram: int = 2) -> dict:
    """Gera um `config.json` mínimo válido para `conversor_qwen4.conferir_config`."""
    return {
        "model_type": "qwen4_moe",
        "quantization_config": {
            "quant_method": "quark",
            "global_quant_config": {
                "weight": {
                    "dtype": "fp4",
                    "qscheme": "per_group",
                    "group_size": 32,
                    "scale_format": "e8m0",
                    "scale_calculation_mode": "even",
                    "round_method": "half_even",
                    "is_dynamic": False,
                }
            },
            "export": {"weight_format": "real_quantized", "pack_method": "reorder"},
        },
        "text_config": {
            "num_hidden_layers": camadas,
            "hidden_size": oculto,
            "shared_expert_intermediate_size": inter_comp,
            "split_ngram_parts": partes_ngram,
            "ple_embed_dim": 64,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "max_position_embeddings": 1048576,
        },
    }


class TestQuantizacaoMX(unittest.TestCase):
    """Testes unitários de `quantizacao_mx.py` (LUT FP8 direta e busca MSE E8M0)."""

    def test_lut_fp8_direta_evita_duplo_arredondamento_e_preserva_modo_legado(self) -> None:
        """`construir_lut_fp8_bf16` converte `FP32 -> FP8` direto por padrão e mantém paridade Quark com flag legada."""
        # 0x3BA8 é a escala BF16 real da tabela n-gram do Qwen4-35B-A3B em models/catalog.json.
        escala_u16 = 0x3BA8
        fator = qmx.bf16_para_f32(np.array([escala_u16], dtype=np.uint16))[0]

        lut_direta = qmx.construir_lut_fp8_bf16(escala_u16)
        lut_legada = qmx.construir_lut_fp8_bf16(escala_u16, arredondar_quociente_bf16=True)

        todos_u16 = np.arange(65536, dtype=np.uint16)
        finitos = todos_u16[(todos_u16 & np.uint16(0x7F80)) != np.uint16(0x7F80)]
        with np.errstate(over="ignore"):
            quocientes = qmx.bf16_para_f32(finitos) / fator
        esperado_direto = qmx._f32_finito_para_fp8_e4m3fn_u8(
            np.clip(quocientes, -qmx.FP8_E4M3_MAXIMO, qmx.FP8_E4M3_MAXIMO)
        )
        np.testing.assert_array_equal(lut_direta[finitos], esperado_direto)
        divergencias = int(np.sum(lut_direta[finitos] != lut_legada[finitos]))
        self.assertGreater(divergencias, 0)

    def test_quantizar_mxfp4_f32_mse_reduz_erro_com_outlier(self) -> None:
        """Grupo de 32 elementos com 1 outlier e 31 valores finos escolhe escala menor que `e_ceil` e reduz o MSE."""
        # Outlier 1.6 -> e_ceil = 126 (escala 0.5, grade 0.25) e Quark even = 125 (escala 0.25).
        # Com 31 valores em 0.1875 (3 * 0.0625), e = 123 (escala 0.0625) não está nos 3 candidatos {126, 125, 124},
        # enquanto em e = 124 (escala 0.125, max 0.75) 0.1875 vira 0.1875 exato (1.5 * 0.125)!
        # Já com outlier 0.80 (e_ceil = 125, candidatos {125, 124, 123}) e 31 elementos em 0.09375 (1.5 * 0.0625):
        # - e = 125 (s=0.25): 0.80->0.75 (err^2=0.0025), 0.09375->0.125 (31*0.03125^2 = 0.03027) => SSE = 0.03277
        # - e = 124 (s=0.125): 0.80->0.75 (err^2=0.0025), 0.09375->0.0625 (31*0.03125^2 = 0.03027) => SSE = 0.03277
        # - e = 123 (s=0.0625, e_ceil - 2!): 0.80->0.375 (err^2=0.1806) -> maior; mas com outlier 0.42 e 31 x 0.09375:
        #   outlier 1.55 (e_ceil = 126, Quark even = 125) vs outlier 1.80 (Quark even = 126, s=0.5) e 31 x 0.375 (1.5 * 0.25):
        #   - Quark even escolhe e = 126 (s=0.5): 1.80->2.0 (err^2=0.04), 0.375->0.5 (tie 0.75->even 1.0*0.5=0.5, 31*0.125^2=0.484) => SSE=0.524
        #   - MSE escolhe e = 125 (s=0.25, e_ceil - 1): 1.80->1.5 (err^2=0.09), 0.375->0.375 EXATO (err=0) => SSE=0.09!
        grupo = np.full((1, 32), 0.375, dtype=np.float32)
        grupo[0, 0] = -1.80

        peso_even, esc_even = qmx.quantizar_mxfp4_f32(grupo)
        peso_mse, esc_mse = qmx.quantizar_mxfp4_f32_mse(grupo)

        self.assertEqual(int(esc_even[0, 0]), 126)
        self.assertEqual(int(esc_mse[0, 0]), 125)

        deq_even = qmx.desquantizar_mxfp4_f32(peso_even, esc_even)
        deq_mse = qmx.desquantizar_mxfp4_f32(peso_mse, esc_mse)
        sse_even = float(np.sum((grupo - deq_even) ** 2))
        sse_mse = float(np.sum((grupo - deq_mse) ** 2))
        self.assertLess(sse_mse, sse_even * 0.25)

    def test_busca_mse_bate_com_forca_bruta_nos_tres_candidatos(self) -> None:
        """Em grupos aleatórios + zeros + BF16, `quantizar_mxfp4_f32_mse` escolhe sempre o menor MSE dos 3 candidatos."""
        rng = np.random.default_rng(20261229)
        matriz = rng.normal(0.0, 1.0, size=(16, 64)).astype(np.float32)
        matriz[0, :] = 0.0
        matriz[1, :32] *= 1e-38
        matriz[2, 0] = 12.0  # outlier forte no grupo 0 da linha 2

        peso_mse, esc_mse = qmx.quantizar_mxfp4_f32_mse(matriz)
        deq_mse = qmx.desquantizar_mxfp4_f32(peso_mse, esc_mse).reshape(16, 2, 32)
        grupos = matriz.reshape(16, 2, 32)
        amax = np.abs(grupos).max(axis=-1)
        e_ceil = qmx.expoente_e8m0_teto(amax).astype(np.int32)

        for i in range(16):
            for g in range(2):
                bloco_x = grupos[i, g : g + 1, :]
                sse_escolhido = float(np.sum((bloco_x.astype(np.float64) - deq_mse[i, g].astype(np.float64)) ** 2))
                cands = [int(e_ceil[i, g]), max(0, int(e_ceil[i, g]) - 1), max(0, int(e_ceil[i, g]) - 2)]
                self.assertIn(int(esc_mse[i, g]), cands)
                for c in cands:
                    _, _, deq_c = qmx._quantizar_grupos_com_escala(
                        bloco_x, np.array([[c]], dtype=np.uint8)
                    )
                    sse_c = float(np.sum((bloco_x.astype(np.float64) - deq_c.astype(np.float64)) ** 2))
                    self.assertLessEqual(sse_escolhido, sse_c + 1e-18)

        bits_bf16 = qmx.f32_para_bf16_u16(matriz)
        p_bf16, e_bf16 = qmx.quantizar_mxfp4_bf16_mse(bits_bf16)
        p_ref, e_ref = qmx.quantizar_mxfp4_f32_mse(qmx.bf16_para_f32(bits_bf16))
        np.testing.assert_array_equal(p_bf16, p_ref)
        np.testing.assert_array_equal(e_bf16, e_ref)


class TestConversorQwen4V2(unittest.TestCase):
    """Testes de `conversor_qwen4.py` v2 (`shared_expert` em BF16 cru e migração `atualizar_shared_expert_bf16`)."""

    def _construir_fonte_mini(self) -> tuple[_FonteMemoria, dict[str, bytes]]:
        """Cria uma fonte sintética completa de 2 camadas para o conversor Qwen4."""
        rng = np.random.default_rng(42)
        config = _config_mini_qwen4(camadas=2, oculto=64, inter_comp=32, partes_ngram=2)
        bytes_compartilhados: dict[str, bytes] = {}

        # Shard 1: partes n-gram BF16 (largura 64 // ((3-1)*2) = 16) + embed_tokens BF16
        ngram0 = qmx.f32_para_bf16_u16(rng.uniform(-3.0, 3.0, size=(8, 16)).astype(np.float32)).tobytes()
        ngram1 = qmx.f32_para_bf16_u16(rng.uniform(-2.0, 2.0, size=(8, 16)).astype(np.float32)).tobytes()
        embed = qmx.f32_para_bf16_u16(rng.uniform(-1.0, 1.0, size=(16, 64)).astype(np.float32)).tobytes()
        t_shard1 = [
            ("model.language_model.embed_tokens.weight", "BF16", (16, 64), embed),
            ("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", "BF16", (8, 16), ngram0),
            ("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight", "BF16", (8, 16), ngram1),
        ]

        # Shard 2: camadas 0 e 1 (shared_expert BF16 + expert roteado MXFP4 + norma BF16) + lm_head BF16
        t_shard2: list[tuple[str, str, tuple[int, ...], bytes]] = []
        for camada in range(2):
            norma = qmx.f32_para_bf16_u16(np.ones((64,), dtype=np.float32)).tobytes()
            t_shard2.append((f"model.language_model.layers.{camada}.input_layernorm.weight", "BF16", (64,), norma))
            exp_w = rng.integers(0, 255, size=(32, 32), dtype=np.uint8).tobytes()
            exp_s = rng.integers(110, 130, size=(32, 2), dtype=np.uint8).tobytes()
            t_shard2.append((f"model.language_model.layers.{camada}.mlp.experts.0.gate_proj.weight", "U8", (32, 32), exp_w))
            t_shard2.append((f"model.language_model.layers.{camada}.mlp.experts.0.gate_proj.weight_scale", "U8", (32, 2), exp_s))
            for proj, forma in (("gate", (32, 64)), ("up", (32, 64)), ("down", (64, 32))):
                nome = f"model.language_model.layers.{camada}.mlp.shared_expert.{proj}_proj.weight"
                arr = qmx.f32_para_bf16_u16(rng.normal(0.0, 0.5, size=forma).astype(np.float32))
                bruto = arr.tobytes()
                bytes_compartilhados[nome] = bruto
                t_shard2.append((nome, "BF16", forma, bruto))
        lm_head = qmx.f32_para_bf16_u16(rng.normal(0.0, 0.2, size=(16, 64)).astype(np.float32)).tobytes()
        t_shard2.append(("lm_head.weight", "BF16", (16, 64), lm_head))

        shard1_bytes = _montar_safetensors(t_shard1, metadados={"format": "pt"})
        shard2_bytes = _montar_safetensors(t_shard2, metadados={"format": "pt"})

        mapa = {nome: "model-00001-of-00002.safetensors" for nome, _, _, _ in t_shard1}
        mapa.update({nome: "model-00002-of-00002.safetensors" for nome, _, _, _ in t_shard2})
        indice = {"metadata": {"total_size": len(shard1_bytes) + len(shard2_bytes)}, "weight_map": mapa}

        arquivos: dict[str, bytes] = {
            "config.json": json.dumps(config).encode("utf-8"),
            "model.safetensors.index.json": json.dumps(indice).encode("utf-8"),
            "model-00001-of-00002.safetensors": shard1_bytes,
            "model-00002-of-00002.safetensors": shard2_bytes,
            "tokenizer-compat/tokenizer.json": b'{"version":"1.0"}',
            "tokenizer-compat/tokenizer_config.json": b'{"model_max_length":1048576}',
            "tokenizer-compat/chat_template.jinja": b"{{ messages[0]['content'] }}",
            "tokenizer-compat/vocab.json": b"{}",
            "tokenizer-compat/merges.txt": b"#version: 0.2\n",
        }
        return _FonteMemoria(arquivos), bytes_compartilhados

    def test_converter_v2_preserva_shared_expert_em_bf16_e_conferir_pesos_aceita(self) -> None:
        """Conversão nova (`qwen4-35b-a3b/v2`) mantém `shared_expert` em BF16 cru sem `.weight_scale`."""
        fonte, bytes_compartilhados = self._construir_fonte_mini()
        with tempfile.TemporaryDirectory() as tmp:
            destino = Path(tmp) / "qwen4-35b-a3b"
            recibo = cq.converter(fonte, destino, piso_livre=0, bloco=4096, paralelo=2)

            self.assertEqual(cq.VERSAO_CONVERSOR, "qwen4-35b-a3b/v2")
            self.assertEqual(recibo["identidade"]["versao"], "qwen4-35b-a3b/v2")

            indice = json.loads((destino / "model.safetensors.index.json").read_text(encoding="utf-8"))
            mapa = indice["weight_map"]
            self.assertIn(cq.NOME_ESCALA_NGRAM, mapa)
            for nome_se, esperado_bytes in bytes_compartilhados.items():
                self.assertIn(nome_se, mapa)
                self.assertNotIn(f"{nome_se}_scale", mapa)
                _, tensores, _ = cq.ler_cabecalho(cq.PastaLocal(destino), mapa[nome_se])
                tensor = next(t for t in tensores if t.nome == nome_se)
                self.assertEqual(tensor.dtype, "BF16")
                lido = cq.PastaLocal(destino).ler(tensor.arquivo, tensor.inicio, tensor.bytes)
                self.assertEqual(lido, esperado_bytes)

            # `cli.conferir_pesos` deve reconhecer o checkpoint v2 convertido.
            modelo_reconhecido = cli.conferir_pesos(destino, "fix")
            self.assertEqual(modelo_reconhecido["id"], "qwen4-35b-a3b")

            # Já em v2: `atualizar_shared_expert_bf16` retorna False sem instanciar `Fonte`.
            with mock.patch.object(cq, "Fonte", side_effect=AssertionError("network should not be touched")):
                self.assertFalse(cq.atualizar_shared_expert_bf16(destino))

    def test_atualizar_shared_expert_bf16_converte_checkpoint_v1_sintetico_para_v2(self) -> None:
        """Converte pasta v1 (`U8` + `weight_scale`) para v2 (`BF16`), mantendo demais tensores e MTP intactos."""
        fonte_remota, bytes_compartilhados = self._construir_fonte_mini()

        with tempfile.TemporaryDirectory() as tmp:
            pasta_v1 = Path(tmp) / "qwen4-v1"
            pasta_v1.mkdir(parents=True)
            (pasta_v1 / "config.json").write_bytes(fonte_remota.arquivos["config.json"])

            # Shard 1 local (sem shared_expert): apenas n-gram FP8 + weight_scale -> não deve ser reescrito!
            escala_ngram_bytes = struct.pack("<H", 0x3BA8)
            ngram_fp8_0 = bytes(range(128))
            ngram_fp8_1 = bytes(reversed(range(128)))
            embed_local = b"\x11\x22" * (16 * 64)  # propositalmente distinto da fonte remota para provar preservação!
            shard1_local = _montar_safetensors(
                [
                    ("model.language_model.embed_tokens.weight", "BF16", (16, 64), embed_local),
                    ("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", "F8_E4M3", (8, 16), ngram_fp8_0),
                    ("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight", "F8_E4M3", (8, 16), ngram_fp8_1),
                    (cq.NOME_ESCALA_NGRAM, "BF16", (1,), escala_ngram_bytes),
                ],
                metadados={"format": "pt"},
            )
            caminho_s1 = pasta_v1 / "model-00001-of-00002.safetensors"
            caminho_s1.write_bytes(shard1_local)

            # Shard 2 local em formato v1: shared_expert quantizado em MXFP4 (U8 + U8 weight_scale) + outros tensores locais.
            tensores_s2_v1: list[tuple[str, str, tuple[int, ...], bytes]] = []
            preservados_s2: dict[str, bytes] = {}
            for camada in range(2):
                nome_norma = f"model.language_model.layers.{camada}.input_layernorm.weight"
                dados_norma = bytes([(camada + 1) * 7]) * (64 * 2)
                preservados_s2[nome_norma] = dados_norma
                tensores_s2_v1.append((nome_norma, "BF16", (64,), dados_norma))

                nome_exp = f"model.language_model.layers.{camada}.mlp.experts.0.gate_proj.weight"
                nome_exp_s = f"{nome_exp}_scale"
                dados_exp = bytes([(camada + 3) * 13 % 256]) * (32 * 32)
                dados_exp_s = bytes([120 + camada]) * (32 * 2)
                preservados_s2[nome_exp] = dados_exp
                preservados_s2[nome_exp_s] = dados_exp_s
                tensores_s2_v1.append((nome_exp, "U8", (32, 32), dados_exp))
                tensores_s2_v1.append((nome_exp_s, "U8", (32, 2), dados_exp_s))

                for proj, forma_bf16 in (("gate", (32, 64)), ("up", (32, 64)), ("down", (64, 32))):
                    nome_se = f"model.language_model.layers.{camada}.mlp.shared_expert.{proj}_proj.weight"
                    u16 = np.frombuffer(bytes_compartilhados[nome_se], dtype="<u2").reshape(forma_bf16)
                    q_w, q_s = qmx.quantizar_mxfp4_bf16(u16)
                    tensores_s2_v1.append((nome_se, "U8", (forma_bf16[0], forma_bf16[1] // 2), q_w.tobytes()))
                    tensores_s2_v1.append((f"{nome_se}_scale", "U8", (forma_bf16[0], forma_bf16[1] // 32), q_s.tobytes()))

            dados_lm_local = b"\x55\x66" * (16 * 64)
            preservados_s2["lm_head.weight"] = dados_lm_local
            tensores_s2_v1.append(("lm_head.weight", "BF16", (16, 64), dados_lm_local))

            shard2_local_v1 = _montar_safetensors(tensores_s2_v1, metadados={"format": "pt", "origem": "v1"})
            caminho_s2 = pasta_v1 / "model-00002-of-00002.safetensors"
            caminho_s2.write_bytes(shard2_local_v1)

            mapa_v1 = {
                "model.language_model.embed_tokens.weight": caminho_s1.name,
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": caminho_s1.name,
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": caminho_s1.name,
                cq.NOME_ESCALA_NGRAM: caminho_s1.name,
            }
            for nome_t, _, _, _ in tensores_s2_v1:
                mapa_v1[nome_t] = caminho_s2.name
            (pasta_v1 / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": 123}, "weight_map": mapa_v1}, indent=2),
                encoding="utf-8",
            )
            (pasta_v1 / cq.NOME_RECIBO).write_text(
                json.dumps(
                    {
                        "identidade": {"versao": "qwen4-35b-a3b/v1", "fonte": fonte_remota.raiz},
                        "mtp": {"repositorio": "Qwen/Qwen4-35B-A3B", "revisao": "c" * 40},
                        "receita": {"compartilhado": "MXFP4 OCP"},
                        "shards": [
                            {"arquivo": caminho_s1.name, "bytes": len(shard1_local), "intacto": False, "convertidos": []},
                            {
                                "arquivo": caminho_s2.name,
                                "bytes": len(shard2_local_v1),
                                "intacto": False,
                                "convertidos": [{"nome": "x", "transformacao": "mxfp4_peso", "bytes": 1024}],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            # `cli.conferir_pesos` também aceita v1 antes da migração.
            self.assertEqual(cli.conferir_pesos(pasta_v1, "fix")["id"], "qwen4-35b-a3b")
            inode_s1_antes = caminho_s1.stat().st_ino

            with mock.patch.object(cq, "Fonte", return_value=fonte_remota):
                alterado = cq.atualizar_shared_expert_bf16(pasta_v1, bloco=1024)
            self.assertTrue(alterado)

            # Shard 1 não continha shared_expert: permanece exatamente o mesmo arquivo byte a byte e mesmo inode!
            self.assertEqual(caminho_s1.stat().st_ino, inode_s1_antes)
            self.assertEqual(caminho_s1.read_bytes(), shard1_local)

            # Índice atualizado: sem `.shared_expert.*.weight_scale` e com `total_size` exato.
            indice_v2 = json.loads((pasta_v1 / "model.safetensors.index.json").read_text(encoding="utf-8"))
            mapa_v2 = indice_v2["weight_map"]
            for nome_se in bytes_compartilhados:
                self.assertEqual(mapa_v2.get(nome_se), caminho_s2.name)
                self.assertNotIn(f"{nome_se}_scale", mapa_v2)

            # Todos os tensores de shard 2 conferidos byte a byte (shared_expert BF16 da fonte + demais locais intactos).
            leitor_pos = cq.PastaLocal(pasta_v1)
            meta_s2, lista_s2, tam_s2 = cq.ler_cabecalho(leitor_pos, caminho_s2.name)
            self.assertEqual(meta_s2, {"format": "pt", "origem": "v1"})
            self.assertEqual(tam_s2, caminho_s2.stat().st_size)
            por_nome_s2 = {t.nome: t for t in lista_s2}
            for nome_se, bruto_bf16 in bytes_compartilhados.items():
                t = por_nome_s2[nome_se]
                self.assertEqual(t.dtype, "BF16")
                self.assertEqual(leitor_pos.ler(caminho_s2.name, t.inicio, t.bytes), bruto_bf16)
                self.assertNotIn(f"{nome_se}_scale", por_nome_s2)
            for nome_pres, bruto_pres in preservados_s2.items():
                t = por_nome_s2[nome_pres]
                self.assertEqual(leitor_pos.ler(caminho_s2.name, t.inicio, t.bytes), bruto_pres)

            # Soma exata de `total_size` em todos os shards.
            _, lista_s1, _ = cq.ler_cabecalho(leitor_pos, caminho_s1.name)
            self.assertEqual(indice_v2["metadata"]["total_size"], sum(t.bytes for t in lista_s1 + lista_s2))

            # Recibo `conversao-qwen4.json` atualizado para v2 preservando `mtp` e declarando preservação da tabela n-gram v1.
            recibo_v2 = json.loads((pasta_v1 / cq.NOME_RECIBO).read_text(encoding="utf-8"))
            self.assertEqual(recibo_v2["identidade"]["versao"], "qwen4-35b-a3b/v2")
            self.assertEqual(recibo_v2["mtp"], {"repositorio": "Qwen/Qwen4-35B-A3B", "revisao": "c" * 40})
            self.assertEqual(recibo_v2["total_size"], indice_v2["metadata"]["total_size"])
            self.assertTrue(recibo_v2["shared_expert_bf16"]["preservou_tabela_ngram_v1"])
            self.assertIn("preserved in place", recibo_v2["receita"]["tabela_ngram"])
            sh2_rec = next(s for s in recibo_v2["shards"] if s["arquivo"] == caminho_s2.name)
            self.assertEqual(sh2_rec["bytes"], caminho_s2.stat().st_size)
            self.assertEqual(sh2_rec["convertidos"], [])

            # Estado `conversao-qwen4.estado.json` gravado com identidade `v2`, marca `preservou_tabela_ngram_v1` e tamanhos exatos!
            self.assertTrue((pasta_v1 / cq.NOME_ESTADO).is_file())
            estado_pos_v2 = json.loads((pasta_v1 / cq.NOME_ESTADO).read_text(encoding="utf-8"))
            self.assertEqual(estado_pos_v2["identidade"]["versao"], "qwen4-35b-a3b/v2")
            self.assertTrue(estado_pos_v2["preservou_tabela_ngram_v1"])
            self.assertIn("preserved in place", estado_pos_v2["receita_tabela_ngram"])
            self.assertEqual(estado_pos_v2["shards"][caminho_s1.name]["bytes"], caminho_s1.stat().st_size)
            self.assertEqual(estado_pos_v2["shards"][caminho_s2.name]["bytes"], caminho_s2.stat().st_size)

            # Se o recibo for recriado só com `{"mtp": ...}` (ex.: `registrar_mtp` após perda do recibo), a finalização
            # recupera `preservou_tabela_ngram_v1` e `receita_tabela_ngram` do `conversao-qwen4.estado.json`!
            (pasta_v1 / cq.NOME_RECIBO).write_text(
                json.dumps({"mtp": {"repositorio": "Qwen/Qwen4-35B-A3B", "revisao": "c" * 40}}),
                encoding="utf-8",
            )
            with mock.patch.object(cq, "Fonte", side_effect=AssertionError("network should not be called")):
                self.assertTrue(cq.atualizar_shared_expert_bf16(pasta_v1))
            rec_recup = json.loads((pasta_v1 / cq.NOME_RECIBO).read_text(encoding="utf-8"))
            self.assertTrue(rec_recup["shared_expert_bf16"]["preservou_tabela_ngram_v1"])
            self.assertIn("preserved in place", rec_recup["receita"]["tabela_ngram"])
            est_recup = json.loads((pasta_v1 / cq.NOME_ESTADO).read_text(encoding="utf-8"))
            self.assertTrue(est_recup["preservou_tabela_ngram_v1"])
            self.assertIn("preserved in place", est_recup["receita_tabela_ngram"])

            # Segunda chamada é idempotente, mantém `conversao-qwen4.estado.json` e retorna False sem tocar na rede.
            with mock.patch.object(cq, "Fonte", side_effect=AssertionError("network should not be called on v2")):
                self.assertFalse(cq.atualizar_shared_expert_bf16(pasta_v1))
            self.assertTrue((pasta_v1 / cq.NOME_ESTADO).is_file())

            # Se o shard 2 for apagado depois da migração, `converter` repara SOMENTE o shard 2 sem reescrever o shard 1
            # e preserva no recibo e no estado a declaração de que os shards `fp8_ngram` locais vieram da `v1`!
            caminho_s2.unlink()
            fonte_reparo, _ = self._construir_fonte_mini()
            recibo_reparo = cq.converter(fonte_reparo, pasta_v1, piso_livre=0, bloco=1024, paralelo=1)
            self.assertEqual(caminho_s1.stat().st_ino, inode_s1_antes)
            self.assertEqual(caminho_s1.read_bytes(), shard1_local)
            self.assertTrue(caminho_s2.is_file())
            self.assertTrue(recibo_reparo["shared_expert_bf16"]["preservou_tabela_ngram_v1"])
            self.assertIn("preserved in place", recibo_reparo["receita"]["tabela_ngram"])
            self.assertNotIn("direct FP32->FP8", recibo_reparo["receita"]["tabela_ngram"])
            est_pos_rep = json.loads((pasta_v1 / cq.NOME_ESTADO).read_text(encoding="utf-8"))
            self.assertTrue(est_pos_rep["preservou_tabela_ngram_v1"])
            self.assertIn("preserved in place", est_pos_rep["receita_tabela_ngram"])

    def test_reparo_de_um_shard_ngram_apos_migracao_usa_lut_v1_e_detecta_conversao_interrompida(self) -> None:
        """Com 2 shards n-gram separados, apagar 1 deles após migração v1->v2 reconstrói os bytes exatos da LUT v1."""
        config = _config_mini_qwen4(camadas=1, oculto=64, inter_comp=32, partes_ngram=2)
        # Escolhe valores BF16 onde a LUT legada (`arredondar_quociente_bf16=True`) diverge da LUT direta sob `amax=2.296875` (`0x3BA8`).
        escala_u16 = cq.escala_fp8_por_tensor_u16(2.296875)
        lut_direta = qmx.construir_lut_fp8_bf16(escala_u16, arredondar_quociente_bf16=False)
        lut_legada = qmx.construir_lut_fp8_bf16(escala_u16, arredondar_quociente_bf16=True)
        todos_u16 = np.arange(65536, dtype=np.uint16)
        finitos = todos_u16[(todos_u16 & np.uint16(0x7F80)) != np.uint16(0x7F80)]
        divergentes = finitos[lut_direta[finitos] != lut_legada[finitos]]
        self.assertGreater(len(divergentes), 0)

        bloco_u16_0 = np.resize(divergentes[:128], (8, 16)).astype(np.uint16)
        bloco_u16_0[0, 0] = qmx.f32_para_bf16_u16(np.array([2.296875], dtype=np.float32))[0]
        bloco_u16_1 = np.resize(divergentes[128:256] if len(divergentes) >= 256 else divergentes, (8, 16)).astype(np.uint16)
        esperado_fp8_v1_0 = lut_legada[bloco_u16_0].tobytes()
        esperado_fp8_v2_0 = lut_direta[bloco_u16_0].tobytes()
        self.assertNotEqual(esperado_fp8_v1_0, esperado_fp8_v2_0)
        esperado_fp8_v1_1 = lut_legada[bloco_u16_1].tobytes()

        rng = np.random.default_rng(7)
        embed = qmx.f32_para_bf16_u16(rng.uniform(-0.5, 0.5, size=(16, 64)).astype(np.float32)).tobytes()
        norma = qmx.f32_para_bf16_u16(np.ones((64,), dtype=np.float32)).tobytes()
        exp_w = rng.integers(0, 255, size=(32, 32), dtype=np.uint8).tobytes()
        exp_s = rng.integers(115, 125, size=(32, 2), dtype=np.uint8).tobytes()
        lm_head = qmx.f32_para_bf16_u16(rng.normal(0.0, 0.2, size=(16, 64)).astype(np.float32)).tobytes()

        se_bf16: dict[str, bytes] = {}
        t_s3_fonte: list[tuple[str, str, tuple[int, ...], bytes]] = [
            ("model.language_model.embed_tokens.weight", "BF16", (16, 64), embed),
            ("model.language_model.layers.0.input_layernorm.weight", "BF16", (64,), norma),
            ("model.language_model.layers.0.mlp.experts.0.gate_proj.weight", "U8", (32, 32), exp_w),
            ("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale", "U8", (32, 2), exp_s),
        ]
        t_s3_v1 = list(t_s3_fonte)
        for proj, forma in (("gate", (32, 64)), ("up", (32, 64)), ("down", (64, 32))):
            nome = f"model.language_model.layers.0.mlp.shared_expert.{proj}_proj.weight"
            u16 = qmx.f32_para_bf16_u16(rng.normal(0.0, 0.4, size=forma).astype(np.float32))
            se_bf16[nome] = u16.tobytes()
            t_s3_fonte.append((nome, "BF16", forma, se_bf16[nome]))
            qw, qs = qmx.quantizar_mxfp4_bf16(u16)
            t_s3_v1.append((nome, "U8", (forma[0], forma[1] // 2), qw.tobytes()))
            t_s3_v1.append((f"{nome}_scale", "U8", (forma[0], forma[1] // 32), qs.tobytes()))
        t_s3_fonte.append(("lm_head.weight", "BF16", (16, 64), lm_head))
        t_s3_v1.append(("lm_head.weight", "BF16", (16, 64), lm_head))

        n0 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
        n1 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight"
        s1_f = _montar_safetensors([(n0, "BF16", (8, 16), bloco_u16_0.tobytes())])
        s2_f = _montar_safetensors([(n1, "BF16", (8, 16), bloco_u16_1.tobytes())])
        s3_f = _montar_safetensors(t_s3_fonte)
        mapa_f = {n0: "model-00001-of-00003.safetensors", n1: "model-00002-of-00003.safetensors"}
        mapa_f.update({nome: "model-00003-of-00003.safetensors" for nome, _, _, _ in t_s3_fonte})
        fonte = _FonteMemoria({
            "config.json": json.dumps(config).encode("utf-8"),
            "model.safetensors.index.json": json.dumps(
                {"metadata": {"total_size": len(s1_f) + len(s2_f) + len(s3_f)}, "weight_map": mapa_f}
            ).encode("utf-8"),
            "model-00001-of-00003.safetensors": s1_f,
            "model-00002-of-00003.safetensors": s2_f,
            "model-00003-of-00003.safetensors": s3_f,
            "tokenizer-compat/tokenizer.json": b'{"version":"1.0"}',
            "tokenizer-compat/tokenizer_config.json": b'{"model_max_length":1048576}',
            "tokenizer-compat/chat_template.jinja": b"{{ messages[0]['content'] }}",
            "tokenizer-compat/vocab.json": b"{}",
            "tokenizer-compat/merges.txt": b"#version: 0.2\n",
        })

        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp) / "qwen4-3shards"
            pasta.mkdir(parents=True)
            (pasta / "config.json").write_bytes(fonte.arquivos["config.json"])
            esc_bytes = struct.pack("<H", escala_u16)
            s1_v1 = _montar_safetensors([(n0, "F8_E4M3", (8, 16), esperado_fp8_v1_0), (cq.NOME_ESCALA_NGRAM, "BF16", (1,), esc_bytes)])
            s2_v1 = _montar_safetensors([(n1, "F8_E4M3", (8, 16), esperado_fp8_v1_1)])
            s3_v1 = _montar_safetensors(t_s3_v1)
            (pasta / "model-00001-of-00003.safetensors").write_bytes(s1_v1)
            (pasta / "model-00002-of-00003.safetensors").write_bytes(s2_v1)
            (pasta / "model-00003-of-00003.safetensors").write_bytes(s3_v1)
            mapa_v1 = {n0: "model-00001-of-00003.safetensors", cq.NOME_ESCALA_NGRAM: "model-00001-of-00003.safetensors",
                       n1: "model-00002-of-00003.safetensors"}
            mapa_v1.update({nome: "model-00003-of-00003.safetensors" for nome, _, _, _ in t_s3_v1})
            (pasta / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": 1}, "weight_map": mapa_v1}), encoding="utf-8"
            )
            (pasta / cq.NOME_RECIBO).write_text(
                json.dumps({"identidade": {"versao": "qwen4-35b-a3b/v1", "fonte": fonte.raiz}}), encoding="utf-8"
            )

            # 1) Testa conversão `v2` interrompida sobre pasta `v1` (estado `v2` incompleto + índice `v1` ainda com `_scale`):
            #    `pesos_prontos` devolve False e `atualizar_shared_expert_bf16` recusa para não criar tabela mista!
            (pasta / cq.NOME_ESTADO).write_text(
                json.dumps({
                    "identidade": {"versao": "qwen4-35b-a3b/v2", "fonte": fonte.raiz, "fatia_linhas": None, "filtro": None},
                    "shards": {"model-00001-of-00003.safetensors": {"bytes": len(s1_v1)}},
                }),
                encoding="utf-8",
            )
            self.assertFalse(cli.pesos_prontos(pasta, cli.modelo_por_id("qwen4-35b-a3b")))
            with self.assertRaises(RuntimeError):
                cq.atualizar_shared_expert_bf16(pasta)
            (pasta / cq.NOME_ESTADO).unlink()
            self.assertTrue(cli.pesos_prontos(pasta, cli.modelo_por_id("qwen4-35b-a3b")))

            # 2) Migra no lugar para `v2`, apaga o shard 1 (`n0`) mantendo o shard 2 (`n1` v1) intacto, e repara:
            #    o shard 1 reparado deve usar a LUT v1 (`esperado_fp8_v1_0`), não a LUT direta (`esperado_fp8_v2_0`),
            #    o shard 2 (`n1`) deve permanecer intocado byte a byte/inode e `conversao-qwen4.estado.json` deve manter a marca!
            with mock.patch.object(cq, "Fonte", return_value=fonte):
                self.assertTrue(cq.atualizar_shared_expert_bf16(pasta, bloco=1024))
            caminho_s2_ngram = pasta / "model-00002-of-00003.safetensors"
            inode_s2_antes = caminho_s2_ngram.stat().st_ino
            bytes_s2_antes = caminho_s2_ngram.read_bytes()
            (pasta / "model-00001-of-00003.safetensors").unlink()
            fonte_rep = _FonteMemoria(fonte.arquivos)
            rec_rep = cq.converter(fonte_rep, pasta, piso_livre=0, bloco=1024, paralelo=1)
            self.assertTrue(rec_rep["shared_expert_bf16"]["preservou_tabela_ngram_v1"])
            self.assertIn("preserved in place", rec_rep["receita"]["tabela_ngram"])
            est_rep = json.loads((pasta / cq.NOME_ESTADO).read_text(encoding="utf-8"))
            self.assertTrue(est_rep["preservou_tabela_ngram_v1"])
            self.assertIn("preserved in place", est_rep["receita_tabela_ngram"])
            self.assertEqual(caminho_s2_ngram.stat().st_ino, inode_s2_antes)
            self.assertEqual(caminho_s2_ngram.read_bytes(), bytes_s2_antes)
            leitor = cq.PastaLocal(pasta)
            _, lista_s1_rep, _ = cq.ler_cabecalho(leitor, "model-00001-of-00003.safetensors")
            t_n0 = next(t for t in lista_s1_rep if t.nome == n0)
            lido_n0 = leitor.ler("model-00001-of-00003.safetensors", t_n0.inicio, t_n0.bytes)
            self.assertEqual(lido_n0, esperado_fp8_v1_0)
            self.assertNotEqual(lido_n0, esperado_fp8_v2_0)
            _, lista_s2_rep, _ = cq.ler_cabecalho(leitor, "model-00002-of-00003.safetensors")
            t_n1 = next(t for t in lista_s2_rep if t.nome == n1)
            self.assertEqual(leitor.ler("model-00002-of-00003.safetensors", t_n1.inicio, t_n1.bytes), esperado_fp8_v1_1)

            # 3) Testa recibo obsoleto (tanto `v1` quanto `v2` com `preservou_tabela_ngram_v1: true`) sobre pasta
            #    já convertida com LUT direta (`v2` sem `preservou_tabela_ngram_v1` no estado):
            #    - `pesos_prontos` continua `True` (os shards e o índice já são `v2`, exigindo `0 GB` de disco!);
            #    - `_shared_expert_pendente_no_pull` detecta a divergência entre recibo e estado;
            #    - `atualizar_shared_expert_bf16` sincroniza o recibo a partir do estado `v2` direto sem rede, gravando
            #      `preservou_tabela_ngram_v1 == False` e `direct FP32->FP8`!
            pasta_direta = Path(tmp) / "qwen4-direta"
            cq.converter(_FonteMemoria(fonte.arquivos), pasta_direta, piso_livre=0, bloco=1024, paralelo=1)
            for rec_obsoleto in (
                {
                    "identidade": {"versao": "qwen4-35b-a3b/v1", "fonte": fonte.raiz},
                    "receita": {"tabela_ngram": "FP8 E4M3FN per-tensor, 64 KiB BF16->FP8 LUT"},
                },
                {
                    "identidade": {"versao": "qwen4-35b-a3b/v2", "fonte": fonte.raiz},
                    "receita": {"tabela_ngram": "FP8 E4M3FN per-tensor (preserved in place)"},
                    "shared_expert_bf16": {"repositorio": fonte.repositorio, "revisao": fonte.revisao,
                                           "preservou_tabela_ngram_v1": True},
                },
                {
                    "identidade": {"versao": "qwen4-35b-a3b/v2", "fonte": fonte.raiz},
                    "receita": {"tabela_ngram": "FP8 E4M3FN per-tensor (pre-existing converted shards; original LUT provenance not recorded)"},
                    "shared_expert_bf16": {"repositorio": fonte.repositorio, "revisao": fonte.revisao,
                                           "preservou_tabela_ngram_v1": False},
                },
            ):
                (pasta_direta / cq.NOME_RECIBO).write_text(json.dumps(rec_obsoleto), encoding="utf-8")
                self.assertTrue(cli.pesos_prontos(pasta_direta, cli.modelo_por_id("qwen4-35b-a3b")))
                self.assertTrue(cli._shared_expert_pendente_no_pull(pasta_direta, cli.modelo_por_id("qwen4-35b-a3b")))
                self.assertEqual(cli._disco_shared_pendente_gb(pasta_direta, cli.modelo_por_id("qwen4-35b-a3b")), 0)
                with mock.patch.object(cq, "Fonte", side_effect=AssertionError("network not needed")):
                    self.assertTrue(cq.atualizar_shared_expert_bf16(pasta_direta))
                rec_sinc = json.loads((pasta_direta / cq.NOME_RECIBO).read_text(encoding="utf-8"))
                self.assertFalse(rec_sinc["shared_expert_bf16"]["preservou_tabela_ngram_v1"])
                self.assertIn("direct FP32->FP8", rec_sinc["receita"]["tabela_ngram"])
                self.assertFalse(cli._shared_expert_pendente_no_pull(pasta_direta, cli.modelo_por_id("qwen4-35b-a3b")))

            # 4) Pasta `pasta` (migrada de `v1 -> v2`, portanto shards 1 e 2 estão na LUT `v1`!) copiada sem recibo e
            #    sem estado, tocada por `registrar_mtp`:
            #    - `atualizar_shared_expert_bf16` reconstrói recibo e estado em 1 única passada declarando proveniência
            #      não registrada (`original LUT provenance not recorded`, NUNCA `direct FP32->FP8`!) e já ficando pronta;
            #    - Se um shard não-ngram (`model-00003-of-00003.safetensors`) for reparado, mantém a proveniência honesta;
            #    - Se 1 dos 2 shards `fp8_ngram` (`model-00001-of-00003.safetensors`) for perdido, `converter` invalida
            #      AMBOS os shards `fp8_ngram` para nunca misturar LUT `v1` com LUT direta `v2`!
            from napkin.converters import recibo_qwen4 as rq
            pasta_copiada = Path(tmp) / "qwen4-copiada-sem-recibo"
            shutil.copytree(pasta, pasta_copiada)
            (pasta_copiada / cq.NOME_RECIBO).unlink()
            (pasta_copiada / cq.NOME_ESTADO).unlink()

            rq.registrar_mtp(pasta_copiada, repositorio="Qwen/Qwen4-35B-A3B", revisao="a" * 40)
            self.assertFalse(rq.shared_expert_bf16_atualizado(pasta_copiada))
            with mock.patch.object(cq, "Fonte", side_effect=AssertionError("network not needed")):
                self.assertTrue(cq.atualizar_shared_expert_bf16(pasta_copiada))
            self.assertTrue(rq.shared_expert_bf16_atualizado(pasta_copiada))
            with mock.patch.object(cq, "Fonte", side_effect=AssertionError("network not needed")):
                self.assertFalse(cq.atualizar_shared_expert_bf16(pasta_copiada))

            rec_cop = json.loads((pasta_copiada / cq.NOME_RECIBO).read_text(encoding="utf-8"))
            est_cop = json.loads((pasta_copiada / cq.NOME_ESTADO).read_text(encoding="utf-8"))
            self.assertIn(rq.MARCADOR_PROVENIENCIA_NGRAM_DESCONHECIDA, rec_cop["receita"]["tabela_ngram"])
            self.assertIn(rq.MARCADOR_PROVENIENCIA_NGRAM_DESCONHECIDA, est_cop["receita_tabela_ngram"])
            self.assertNotIn("direct FP32->FP8", rec_cop["receita"]["tabela_ngram"])

            (pasta_copiada / "model-00003-of-00003.safetensors").unlink()
            rec_rep_s3 = cq.converter(_FonteMemoria(fonte.arquivos), pasta_copiada, piso_livre=0, bloco=1024, paralelo=1)
            self.assertIn(rq.MARCADOR_PROVENIENCIA_NGRAM_DESCONHECIDA, rec_rep_s3["receita"]["tabela_ngram"])

            (pasta_copiada / "model-00001-of-00003.safetensors").unlink()
            rec_rep_ng = cq.converter(_FonteMemoria(fonte.arquivos), pasta_copiada, piso_livre=0, bloco=1024, paralelo=1)
            self.assertIn("direct FP32->FP8", rec_rep_ng["receita"]["tabela_ngram"])
            for arq_ng in ("model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors"):
                self.assertEqual((pasta_copiada / arq_ng).read_bytes(), (pasta_direta / arq_ng).read_bytes())

    def test_retomada_estado_v1_reaproveita_shards_sem_shared_expert_e_recupera_recibo(self) -> None:
        """Retoma estado parcial `v1` sem rebaixar shards sem `shared_expert` e repara recibo `v1` após migração."""
        fonte_remota, _ = self._construir_fonte_mini()
        with tempfile.TemporaryDirectory() as tmp:
            destino = Path(tmp) / "qwen4-resume"
            cq.converter(fonte_remota, destino, piso_livre=0, bloco=4096, paralelo=1)

            # Simula uma conversão parcial `v1` onde shard 1 (n-gram FP8, que na v1 tinha duplo arredondamento) e
            # shard 2 (shared_expert) estavam no estado `v1`: ambos são invalidados para garantir LUT direta FP32->FP8
            # e shared_expert BF16, enquanto um shard puro de cópia sem n-gram nem shared_expert seria preservado.
            s1 = destino / "model-00001-of-00002.safetensors"
            s2 = destino / "model-00002-of-00002.safetensors"
            estado_v1 = {
                "identidade": {
                    "versao": "qwen4-35b-a3b/v1",
                    "fonte": fonte_remota.raiz,
                    "fatia_linhas": None,
                    "filtro": None,
                },
                "shards": {
                    s1.name: {"bytes": s1.stat().st_size},
                    s2.name: {"bytes": s2.stat().st_size},
                    "shard-copia-pura.safetensors": {"bytes": 12345},
                },
                "amax_ngram": {
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": 2.5,
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": 2.5,
                },
            }
            (destino / cq.NOME_ESTADO).write_text(json.dumps(estado_v1), encoding="utf-8")
            recibo_retomado = cq.converter(fonte_remota, destino, piso_livre=0, bloco=4096, paralelo=1)
            self.assertEqual(recibo_retomado["identidade"]["versao"], "qwen4-35b-a3b/v2")

            # Pasta v2 já convertida mas SEM recibo `conversao-qwen4.json`: `shared_expert_bf16_atualizado` inspeciona o
            # cabeçalho real (`model.language_model.layers.0.mlp.shared_expert.gate_proj.weight` == `BF16`) e devolve True,
            # e `atualizar_shared_expert_bf16` reconstrói o recibo `v2` sem tocar na rede!
            (destino / cq.NOME_RECIBO).unlink()
            self.assertFalse(cli._shared_expert_pendente_no_pull(destino, cli.modelo_por_id("qwen4-35b-a3b")))
            with mock.patch.object(cq, "Fonte", side_effect=AssertionError("network not needed when BF16 already on disk")):
                self.assertTrue(cq.atualizar_shared_expert_bf16(destino))
            self.assertTrue((destino / cq.NOME_RECIBO).is_file())

            # Simula queda de `atualizar_shared_expert_bf16` após atualizar shards/índice mas antes de gravar o recibo
            # e com `conversao-qwen4.estado.json` antigo deixado no disco.
            (destino / cq.NOME_RECIBO).write_text(
                json.dumps(
                    {
                        "identidade": {"versao": "qwen4-35b-a3b/v1", "fonte": fonte_remota.raiz},
                        "shards": [
                            {"arquivo": s1.name, "bytes": 1, "intacto": False, "convertidos": []},
                            {
                                "arquivo": s2.name,
                                "bytes": 1,
                                "intacto": False,
                                "convertidos": [{"nome": "x", "transformacao": "mxfp4_peso", "bytes": 10}],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (destino / cq.NOME_ESTADO).write_text(json.dumps(estado_v1), encoding="utf-8")
            self.assertTrue(cli._shared_expert_pendente_no_pull(destino, cli.modelo_por_id("qwen4-35b-a3b")))
            with mock.patch.object(cq, "Fonte", side_effect=AssertionError("network not needed to finalize receipt")):
                self.assertTrue(cq.atualizar_shared_expert_bf16(destino))
            self.assertTrue((destino / cq.NOME_ESTADO).is_file())
            est_pos = json.loads((destino / cq.NOME_ESTADO).read_text(encoding="utf-8"))
            self.assertEqual(est_pos["identidade"]["versao"], "qwen4-35b-a3b/v2")
            self.assertEqual(est_pos["shards"][s1.name]["bytes"], s1.stat().st_size)
            self.assertEqual(est_pos["shards"][s2.name]["bytes"], s2.stat().st_size)
            self.assertNotIn("shard-copia-pura.safetensors", est_pos["shards"])
            self.assertFalse(cli._shared_expert_pendente_no_pull(destino, cli.modelo_por_id("qwen4-35b-a3b")))
            rec_pos = json.loads((destino / cq.NOME_RECIBO).read_text(encoding="utf-8"))
            self.assertEqual(rec_pos["identidade"]["versao"], "qwen4-35b-a3b/v2")
            self.assertEqual(rec_pos["shards"][0]["bytes"], s1.stat().st_size)
            self.assertEqual(rec_pos["shards"][1]["bytes"], s2.stat().st_size)
            self.assertEqual(rec_pos["shards"][1]["convertidos"], [])


if __name__ == "__main__":
    unittest.main()
