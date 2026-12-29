/**
 * Contratos e contagens exatas dos temporários GDN/QSA do prefill grande.
 * Responsabilidades: separar o tamanho externo do bloco da janela interna,
 * dimensionar buffers e recusar formas fora das primitivas reaproveitadas.
 * @package megakernel.native.gfx1151.prefill_recorrencias
 * @llmdoc Não aloca, não executa GPU e não estima desempenho. Uma sequência
 *   externa inteira percorre cada camada antes da próxima; janelas reutilizam
 *   apenas temporários internos, sem refazer projeções densas.
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include "../dimensoes_modelo.h"

namespace megakernel::prefill_recorrencias {

/** Maior janela interna aceita pelos contratos GDN/QSA: o bloco inteiro (linhas M por lançamento da cadeia QSA). */
constexpr uint32_t JANELA_MAXIMA_BLOCO = 32768;
/** Maior janela com parciais globais da atenção (FP32), as da cadeia QSA de quatro etapas por janela. */
constexpr uint32_t JANELA_MAXIMA_PARCIAIS = 128;
/** Janela da QSA no serve: o bloco inteiro, um lançamento de escores, seleção e atenção fundida por camada. */
constexpr uint32_t JANELA_QSA_PRODUCAO = JANELA_MAXIMA_BLOCO;
/** Maior fim de bloco (posição + tokens) aceito pelos contratos GDN/QSA: o contexto de 1048576 tokens (1M). */
constexpr uint32_t CONTEXTO_MAXIMO_BLOCOS = 1048576;
static_assert(JANELA_QSA_PRODUCAO <= JANELA_MAXIMA_BLOCO, "production QSA window within the block limit");

/** @llmdoc Contagens em elementos, não bytes; todos os buffers pertencem ao executor. */
struct ContratoBloco {
    uint32_t tokens;
    uint32_t posicao;
    uint32_t janela;
    uint32_t partes;
    uint32_t tiles_por_parte;
    uint32_t grupos;
    size_t saida;
    size_t q;
    size_t iq;
    size_t escores;
    size_t ids;
    size_t contagens;
    size_t parciais_o;
    size_t parciais_ml;
    size_t estado_gdn;
    size_t historico_gdn;
};

/**
 * Dimensiona uma camada de uma sequência externa de até 32768 tokens.
 * @param tokens tokens externos, sem dividir a projeção densa
 * @param posicao posição do primeiro token no contexto
 * @param capacidade_tokens capacidade lógica já alocada no cache
 * @param janela tokens por janela dos temporários QSA reutilizados, entre 1 e
 *   JANELA_MAXIMA_BLOCO
 * @param partes partições da atenção, preservadas da referência numérica
 * @param tiles_por_parte tiles de 16 tokens por partição
 * @return contagens de elementos dos buffers
 * @throws std::invalid_argument forma, contexto ou cobertura da atenção inválidos
 * @llmdoc A QSA suporta até CONTEXTO_MAXIMO_BLOCOS / 4 = 262144 grupos completos de quatro tokens, com a
 *   seleção em ladrilhos de selecao_QSA_ladrilhos.h. O consumidor deve preencher comprimentos[r]=posicao+r e usar uma tabela de páginas única.
 *   Partes/tiles não são escolhidos aqui: alterá-los muda a ordem da atenção.
 *   A janela só agrupa linhas M independentes por lançamento e dimensiona os
 *   temporários por janela; não entra na ordem de nenhuma redução. Acima de 32.768 tokens (g > 8192) e com janela de
 *   entrada >= 256, a janela interna j é limitada a max(256, (16777216 / g) & ~15) para manter o banco de escores em
 *   ~64 MiB até 256k e em 256 MiB em 1M (economizando 1,73 GiB de VRAM permanente e eliminando dezenas de GiB de tráfego
 *   DRAM por chamada M8B, com δ = 0 bit-exato), preservando escores >= 16777216 e ids/contagens dimensionados para m
 *   de modo 100% monotônico e idempotente para o planejador de arena. Parciais
 *   globais só existem com janela efetiva ≤ JANELA_MAXIMA_PARCIAIS; acima disso
 *   ficam com zero elementos e a cadeia QSA usa a atenção fundida à combinação
 *   (o executar_qsa_bloco recusa o caminho de quatro etapas sem elas).
 */
inline ContratoBloco montar_contrato_bloco(uint32_t tokens, uint32_t posicao,
                                          uint32_t capacidade_tokens, uint32_t janela,
                                          uint32_t partes, uint32_t tiles_por_parte) {
    const uint64_t fim = uint64_t(posicao) + tokens;
    if (!tokens || tokens > 32768 || !janela || janela > JANELA_MAXIMA_BLOCO || fim > capacidade_tokens ||
        fim > CONTEXTO_MAXIMO_BLOCOS || !partes || partes > 256 || !tiles_por_parte ||
        uint64_t(partes) * tiles_por_parte * 16 < 2051)
        throw std::invalid_argument("invalid GDN/QSA block shape");
    const size_t m = tokens;
    const size_t j_orig = tokens < janela ? tokens : janela;
    const uint32_t grupos = uint32_t(fim / 4);
    // Uma coluna alocada mesmo sem grupo completo: a seleção ignora escores
    // quando todos os tokens cabem no orçamento de atenção.
    const size_t g = grupos ? grupos : 1;
    constexpr size_t ORCAMENTO_ESCORES_JANELA = 16777216u;
    size_t j = j_orig;
    size_t escores_elem = j * g;
    const bool janela_reduzida = (j_orig >= 256u) &&
        (std::max<size_t>(256u, (ORCAMENTO_ESCORES_JANELA / g) & ~size_t(15u)) <= j_orig);
    if (janela_reduzida) {
        j = std::max<size_t>(256u, (ORCAMENTO_ESCORES_JANELA / g) & ~size_t(15u));
        escores_elem = std::max<size_t>(j * g, ORCAMENTO_ESCORES_JANELA);
    }
    const size_t jp = j <= JANELA_MAXIMA_PARCIAIS ? j : 0;
    const size_t j_ids = janela_reduzida ? m : j;
    return {tokens, posicao, uint32_t(j), partes, tiles_por_parte, uint32_t(g),
            m * dimensoes_modelo::SAIDA_MISTURADOR,
            m * dimensoes_modelo::ATENCAO_DIM,
            m * (dimensoes_modelo::INDEXADOR_CABECAS * dimensoes_modelo::INDEXADOR_DIM_CABECA),
            escores_elem, j_ids * 2051, j_ids,
            jp * 2 * partes * dimensoes_modelo::ATENCAO_Q_POR_KV * dimensoes_modelo::ATENCAO_DIM_CABECA,
            jp * 2 * partes * dimensoes_modelo::ATENCAO_Q_POR_KV * 2,
            dimensoes_modelo::GDN_CABECAS_V * dimensoes_modelo::GDN_DIM_CABECA * dimensoes_modelo::GDN_DIM_CABECA,
            dimensoes_modelo::GDN_CANAIS_CONV * 3};
}

/** @llmdoc Controle ReplaySSM de uma única sequência; campos iguais ao controle de produção. */
struct ControleGDN {
    int32_t inicio;
    int32_t registros;
    int32_t modo;
    int32_t historico;
};

/**
 * Valida o estado aceito e calcula o controle depois do prefill completo.
 * @param controle controle que delimita somente registros aceitos
 * @param capacidade capacidade do anel de registros, entre 1 e 16
 * @return controle após publicação do checkpoint final
 * @throws std::invalid_argument controle fora dos anéis físicos
 * @llmdoc Modo 2 deixa zero registros vivos e avança o histórico três posições,
 *   conforme gdn_rec_gravar_anel. O início dos registros é zerado como em
 *   host_win::controle_gdn_depois, mesmo com faixa viva vazia. O executor só
 *   publica o controle após êxito.
 */
inline ControleGDN controle_gdn_final(ControleGDN controle, uint32_t capacidade) {
    if (!capacidade || capacidade > 16 || controle.inicio < 0 ||
        uint32_t(controle.inicio) >= capacidade || controle.registros < 0 ||
        uint32_t(controle.registros) > capacidade || controle.historico < 0 ||
        controle.historico >= 8 || controle.modo < 0 || controle.modo > 2)
        throw std::invalid_argument("invalid ReplaySSM control");
    return {0, 0, 2, (controle.historico + 3) & 7};
}

} // namespace megakernel::prefill_recorrencias
