// Propriedades de execução de cada modelo suportado pelo MK395: os caminhos de código que valem para um modelo e não
// para o outro, como constantes do modelo, no lugar de macros de compilação.
//
// Responsabilidades:
//   - dizer, pelo MODELO_ID do arquivo de bases escolhido em `dimensoes_modelo.h`, quais caminhos medidos e
//     promovidos no Qwen3.8-Flash-Next valem no modelo compilado;
//   - ser a única fonte dessas escolhas para os `if constexpr` do motor.
//
// @package megakernel.native.gfx1151.modelos
// @llmdoc Só constantes, sem código, e fora da gramática que o leitor Python de `dimensoes_modelo.h` lê (este arquivo
//     não é lido por ele). Cada propriedade deriva do MODELO_ID; quem escolhe caminho por um bool testa com
//     `if constexpr`, e o caminho desligado não gera código.
#pragma once

#include <cstdint>
#include "../dimensoes_modelo.h"

namespace propriedades_modelo {

/** @llmdoc Verdadeiro no Qwen3.8-Flash-Next, o modelo em que as otimizações abaixo foram medidas e promovidas. */
inline constexpr bool FLASH_NEXT = dimensoes_modelo::MODELO_ID == 1;

/** @llmdoc MoE M8C no prefill M8B: pedaços com mais de 4096 tokens cheios antes da cauda (6144 ou 8192 tokens, 3 ou 4
 *  sub-blocos de 2048) unificam a CSR desses sub-blocos cheios num segmento único (mantendo qualquer cauda parcial < 2048
 *  em segmento próprio e blocos <= 4096 em segmentos de 2048) em ambos os modelos Qwen. */
inline constexpr bool MOE_M8C = true;

/** @llmdoc Verify com 3 e 4 vagas (M = 12 e 16): densas INT8 e HC por WMMA cooperativo em ambos os modelos Qwen
 *  (com V <= 2, M = 4 e 8 permanecem em VALU). */
inline constexpr bool VERIFY_DENSAS_WMMA = true;

/** @llmdoc Modo `gdn_mxfp4` do `--fast` do modelo, o mesmo `fast_mode` de `models/catalog.json`: 6 requantiza a
 *  entrada e a saída inteiras da GDN, a QSA e as densas do MTP (Flash-Next); 3 requantiza seletivamente `GDN v/z` +
 *  `GDN out_proj`, `QSA q_gate/v/o_proj` e as densas do MTP mantendo `GDN q/k/b/a` e `QSA q/k/indexer` em INT8 (Qwen4).
 *  O outro modo aceito é 0. */
inline constexpr int MODO_MXFP4_RAPIDO = FLASH_NEXT ? 6 : 3;

/** @llmdoc O `--fast` do modelo requantiza as entradas inteiras da GDN (camadas >= 1) e da QSA em MXFP4. */
inline constexpr bool ENTRADAS_MXFP4 = MODO_MXFP4_RAPIDO == 6;

/** @llmdoc O `--fast` do modelo requantiza seletivamente `GDN v/z` e `QSA q_gate/v` em MXFP4, preservando `GDN q/k/b/a`
 *  e `QSA q/k/indexer` em INT8. */
inline constexpr bool ENTRADAS_MXFP4_SELETIVO = MODO_MXFP4_RAPIDO == 3;

/** @llmdoc O `--fast` do modelo requantiza `qsa.o_proj` (tronco e MTP) e as densas do MTP (`fc_embedding`, `fc_hidden`,
 *  `mtp.qsa.entrada`, `mtp.qsa.o_proj`) em MXFP4. */
inline constexpr bool DENSAS_MTP_E_QSA_SAIDA_MXFP4 = ENTRADAS_MXFP4 || ENTRADAS_MXFP4_SELETIVO;

/** @llmdoc Máscara padrão de `Bitpack-INT8` sem perda (`δ = 0`): `1u` (`global.lm_head.bitpack`) no Qwen4-35B-A3B
 *  (~18,3 GiB residentes em abertura dedicada de 64 GiB) e `0u` no Qwen3.8-Flash-Next (~62,7 GiB residentes, preservando
 *  integralmente a folga da abertura local dedicada de 64 GiB para as arenas quentes do motor). */
inline constexpr uint32_t BITPACK_INT8_MASCARA_PADRAO = FLASH_NEXT ? 0u : 1u;

/** @llmdoc Em `V = 2` (`M = 8`), `densa_hc_baixo_valu_lote_m16` usa 1 onda por linha no Qwen4-35B-A3B (`HC_LARGURA = 8192`)
 *  e mantém 2 ondas por linha (`128` fios/CTA, `648` ondas na grade) no Qwen3.8-Flash-Next (`HC_LARGURA = 10240`). */
inline constexpr bool HC_BAIXO_V2_UMA_ONDA = !FLASH_NEXT;

/** @llmdoc Linhas INT8 preservadas no início da projeção GDN seletiva (`q | k`: 4096 no Qwen4). */
inline constexpr int GDN_LINHAS_QK_INT8 = int(dimensoes_modelo::GDN_CANAIS_CONV) - int(dimensoes_modelo::GDN_DIM_V);

/** @llmdoc Linhas MXFP4 da projeção GDN seletiva (`v | z`: 8192 no Qwen4). */
inline constexpr int GDN_LINHAS_VZ_MXFP4 = 2 * int(dimensoes_modelo::GDN_DIM_V);

/** @llmdoc Linhas INT8 preservadas na entrada QSA seletiva (`Q_0..15 | k_proj | indexer`: 5248 no Qwen4). */
inline constexpr int QSA_LINHAS_INT8_SELETIVO =
    int(dimensoes_modelo::ATENCAO_DIM) + int(dimensoes_modelo::ATENCAO_DIM_KV) + int(dimensoes_modelo::INDEXADOR_LINHAS);

/** @llmdoc Linhas MXFP4 na entrada QSA seletiva (`gate_0..15 | v_proj`: 4608 no Qwen4). */
inline constexpr int QSA_LINHAS_MXFP4_SELETIVO =
    int(dimensoes_modelo::ATENCAO_DIM) + int(dimensoes_modelo::ATENCAO_DIM_KV);

/**
 * Mapeia uma linha compacta do banco `qsa.entrada_int8` (`0..QSA_LINHAS_INT8_SELETIVO-1`) para a coluna canônica da
 * entrada QSA (`0..ATENCAO_LINHAS_ENTRADA-1`).
 *
 * @param linha_compacta índice da linha em `qsa.entrada_int8`
 * @return int coluna de saída canônica (`Q_h` em `2*DIM*h + [0..DIM)`, `k_proj` em `DESL_K`, `indexer` em `DESL_IDX`)
 * @llmdoc Todos os blocos de `Q_h` e `k_proj` têm largura `ATENCAO_DIM_CABECA` (256), preservando fronteiras de 256.
 */
constexpr int mapear_linha_qsa_int8_seletivo(int linha_compacta) noexcept {
    constexpr int DIM_CAB = int(dimensoes_modelo::ATENCAO_DIM_CABECA);
    constexpr int ATN_DIM = int(dimensoes_modelo::ATENCAO_DIM);
    constexpr int ATN_KV = int(dimensoes_modelo::ATENCAO_DIM_KV);
    constexpr int DESL_K = int(dimensoes_modelo::ATENCAO_LINHAS_Q_PORTA);
    constexpr int DESL_IDX = int(dimensoes_modelo::ATENCAO_DESLOCAMENTO_INDEXADOR);
    if (linha_compacta < ATN_DIM) {
        const int h = linha_compacta / DIM_CAB;
        return h * (2 * DIM_CAB) + (linha_compacta - h * DIM_CAB);
    }
    if (linha_compacta < ATN_DIM + ATN_KV) {
        return DESL_K + (linha_compacta - ATN_DIM);
    }
    return DESL_IDX + (linha_compacta - (ATN_DIM + ATN_KV));
}

/**
 * Mapeia uma linha compacta do banco `qsa.entrada` seletivo MXFP4 (`0..QSA_LINHAS_MXFP4_SELETIVO-1`) para a coluna
 * canônica da entrada QSA (`gate_h` em `2*DIM*h + DIM + [0..DIM)` e `v_proj` em `ATENCAO_DESLOCAMENTO_V`).
 *
 * @param linha_compacta índice da linha em `qsa.entrada` MXFP4 seletivo
 * @return int coluna de saída canônica
 * @llmdoc Todos os blocos têm largura `ATENCAO_DIM_CABECA` (256), preservando fronteiras de 16 e de 256 linhas.
 */
constexpr int mapear_linha_qsa_mxfp4_seletivo(int linha_compacta) noexcept {
    constexpr int DIM_CAB = int(dimensoes_modelo::ATENCAO_DIM_CABECA);
    constexpr int ATN_DIM = int(dimensoes_modelo::ATENCAO_DIM);
    constexpr int DESL_V = int(dimensoes_modelo::ATENCAO_DESLOCAMENTO_V);
    if (linha_compacta < ATN_DIM) {
        const int h = linha_compacta / DIM_CAB;
        return h * (2 * DIM_CAB) + DIM_CAB + (linha_compacta - h * DIM_CAB);
    }
    return DESL_V + (linha_compacta - ATN_DIM);
}

/**
 * Colunas que a triagem de 2 bits das cabeças do alvo e do rascunho soma com o peso exato, em ordem crescente.
 *
 * @tparam MODELO MODELO_ID
 * @llmdoc As de maior energia média nos estados finais capturados do modelo. A lista muda quantas linhas o refino refaz, não o valor
 *   que ele calcula.
 */
template <int MODELO>
struct ColunasExatasCabeca;

/** Colunas do qwen3.8-flash-next. */
template <>
struct ColunasExatasCabeca<1> {
    static constexpr uint16_t LISTA[16] = {88, 181, 490, 634, 723, 1027, 1303, 1391, 1413, 1820, 2028, 2187, 2190, 2213, 2234, 2442};
};

/** Colunas do qwen4-35b-a3b. */
template <>
struct ColunasExatasCabeca<2> {
    static constexpr uint16_t LISTA[16] = {375, 382, 425, 504, 867, 966, 999, 1014, 1031, 1131, 1237, 1343, 1381, 1627, 1728, 1812};
};

}  // namespace propriedades_modelo
