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
/** Grupos completos por ladrilho da pontuação + seleção top-512 fundidas na LDS (8.192 tokens por ladrilho). */
constexpr uint32_t GRUPOS_LADRILHO_FUSAO_QSA = 2048;
/** Candidatos top-512 entregues por cada ladrilho à fusão multi-ladrilho quando `grupos > GRUPOS_LADRILHO_FUSAO_QSA`. */
constexpr uint32_t CANDIDATOS_LADRILHO_FUSAO_QSA =
    dimensoes_modelo::INDEXADOR_ORCAMENTO / dimensoes_modelo::INDEXADOR_COMPRESSAO;
/** Palavras de 32 bits reservadas por ladrilho no banco de candidatos: 512 chaves seguidas de 512 índices de grupo. */
constexpr uint32_t PALAVRAS_CANDIDATOS_LADRILHO_QSA = 2u * CANDIDATOS_LADRILHO_FUSAO_QSA;
static_assert(JANELA_QSA_PRODUCAO <= JANELA_MAXIMA_BLOCO, "production QSA window within the block limit");

/**
 * Calcula o passo em palavras de 32 bits por linha no banco `escores` para os candidatos dos ladrilhos QSA.
 * @param grupos total de grupos completos do contrato (`>= 1`)
 * @return size_t palavras de 32 bits por linha (`1` quando um único ladrilho publica direto em `ids`; `1024 * ⌈grupos/2048⌉` acima)
 * @throws Não lança.
 * @llmdoc Até `GRUPOS_LADRILHO_FUSAO_QSA` (8.192 tokens) o kernel fundido grava `ids` e `contagem` direto sem tocar
 *   `escores`; acima disso grava apenas os 512 melhores pares `(chave, grupo)` de cada ladrilho de 2.048 grupos.
 */
inline constexpr size_t passo_candidatos_linha_QSA(uint32_t grupos) noexcept {
    if (grupos <= GRUPOS_LADRILHO_FUSAO_QSA) return 1u;
    const size_t ladrilhos = (size_t(grupos) + GRUPOS_LADRILHO_FUSAO_QSA - 1u) / GRUPOS_LADRILHO_FUSAO_QSA;
    return ladrilhos * size_t(PALAVRAS_CANDIDATOS_LADRILHO_QSA);
}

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
 *   pontuação e seleção top-512 fundidas em ladrilhos na LDS de selecao_QSA_ladrilhos.h. O consumidor deve preencher
 *   comprimentos[r]=posicao+r e usar uma tabela de páginas única.
 *   Partes/tiles não são escolhidos aqui: alterá-los muda a ordem da atenção.
 *   A janela só agrupa linhas M independentes por lançamento e dimensiona os
 *   temporários por janela; não entra na ordem de nenhuma redução. Parciais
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
    // Uma coluna mínima alocada mesmo sem escrita em DRAM: até 2.048 grupos o kernel fundido publica direto em `ids`.
    const size_t g = grupos ? grupos : 1;
    const size_t palavras_linha = passo_candidatos_linha_QSA(uint32_t(g));
    // Orçamento alvo de 16M palavras (64 MiB) para o banco temporário de candidatos: no caminho FP32 (`NAPKIN_QSA_INDEXER_WMMA=0`)
    // preserva `janela = 2048` inteira até 65.536 tokens (`8` ladrilhos × 1.024 palavras = 8.192 palavras/linha), reduz
    // `janela` para 1.024 em 131.072 tokens, 512 em 262.144 tokens e piso 256 de > 524.288 até 1.048.576 tokens
    // (`escores_elem = max(j * palavras_linha, 16M)`, até 33.554.432 palavras = 128 MiB em 1M); no caminho WMMA 4-fatias
    // automático acima de 65.536 tokens (`8.192` palavras/linha fixas), `escores_elem >= 16M` e `j_ids = m` permitem que
    // `executar_qsa_bloco` rode `janela_execucao = tokens` (2.048 linhas inteiras sem fatiar) até 1.048.576 tokens.
    constexpr size_t ORCAMENTO_ESCORES_JANELA = 16777216u;
    size_t j = j_orig;
    if ((j_orig >= 256u) && ((ORCAMENTO_ESCORES_JANELA / palavras_linha) < j_orig)) {
        j = std::max<size_t>(256u, (ORCAMENTO_ESCORES_JANELA / palavras_linha) & ~size_t(15u));
    }
    const bool multi_janela_ou_4fatias = (j_orig >= 256u) && ((j < m) || (g > 16384u));
    const size_t escores_elem = multi_janela_ou_4fatias
        ? std::max<size_t>(j * palavras_linha, ORCAMENTO_ESCORES_JANELA)
        : (j * palavras_linha);
    const size_t jp = j <= JANELA_MAXIMA_PARCIAIS ? j : 0;
    const size_t j_ids = multi_janela_ou_4fatias ? m : j;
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
