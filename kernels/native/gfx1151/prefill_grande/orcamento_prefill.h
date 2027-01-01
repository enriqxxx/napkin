/**
 * Orçamento composto dos operadores reais do prefill grande.
 *
 * Responsabilidades:
 * - consumir os planejadores HC, MoE e GDN/QSA sem duplicar suas fórmulas;
 * - somar bancos simultâneos e alinhar cada intervalo a256bytes;
 * - manter o controleFalha MoE fora da arena reutilizável entre classes.
 *
 * @package megakernel.prefill_grande
 * @llmdoc C++ puro. Dimensões são capacidades exigidas pelos algoritmos,
 *   não medições de memória residente, banda, latência ou desempenho.
 */
#pragma once
#include <initializer_list>
#include "contrato_prefill.h"
#include "../prefill_denso/contrato_denso.h"
#include "../f4_moe_grande/interface.h"
#include "../prefill_recorrencias/contrato_blocos.h"
#include "../dimensoes_modelo.h"

namespace megakernel::prefill_grande {

/** Capacidades disjuntas reservadas na cauda da arena do prefill para materialização sem perda de `Int8-6b-Patch`:
 *  Slot A (`43 MiB`: `in_proj + pesoAB` até `40,24 MiB`, `PLE` até `31,25 MiB`, `shared_expert` na cauda `[32..43 MiB)`
 *  sem invalidar `in_proj` `<= 32 MiB`, ou `sorteio`), Slot B (`15,5 MiB`: `out_proj / o_proj` até `15,00 MiB`) e
 *  Slot C (`7,5 MiB` = `2 × 3,75 MiB`: sub-slots disjuntos e cacheados por camada para `HCAtencao.baixo` e `HCMoE.baixo`
 *  até `3,17 MiB` cada), mantendo exatamente `66 MiB` totais na cauda da `ArenaPrefill` e da `ArenaM8B` (`0 B` extras). */
inline constexpr uint64_t BYTES_SCRATCH_P6B_SLOT_A = 43ull << 20;
inline constexpr uint64_t BYTES_SCRATCH_P6B_SLOT_B = (15ull << 20) + (512ull << 10);
inline constexpr uint64_t BYTES_SCRATCH_P6B_SLOT_C_POR_MIXER = (3ull << 20) + (768ull << 10);
inline constexpr uint64_t BYTES_SCRATCH_P6B_SLOT_C = 2ull * BYTES_SCRATCH_P6B_SLOT_C_POR_MIXER;
inline constexpr uint64_t BYTES_SCRATCH_P6B_TOTAL =
    BYTES_SCRATCH_P6B_SLOT_A + BYTES_SCRATCH_P6B_SLOT_B + BYTES_SCRATCH_P6B_SLOT_C;
static_assert(BYTES_SCRATCH_P6B_TOTAL == (66ull << 20), "BYTES_SCRATCH_P6B_TOTAL must remain 66 MiB");

/**
 * Soma capacidades simultâneas com o alinhamento usado no ligador de bancos.
 * @param tamanhos bytes de cada banco
 * @return uint64_t capacidade total alinhada
 * @throws std::runtime_error overflow de capacidade
 * @llmdoc Um tamanho zero não ocupa área; todos os demais começam em múltiplos256.
 */
inline uint64_t somar_bancos(std::initializer_list<uint64_t> tamanhos) {
    uint64_t total = 0;
    for (uint64_t tamanho : tamanhos) total = somar_bytes(total, alinhar_bytes(tamanho));
    return total;
}

/**
 * Dimensiona os bancos MoE que vivem somente durante uma camada.
 * @param o orçamento canônico da F4
 * @return uint64_t bytes privados, sem entrada, saída ou controleFalha
 * @throws std::runtime_error overflow de capacidade
 * @llmdoc Entrada/saída estão nos bancos comuns; erro tem banco próprio vivo até
 *   a conclusão. Agrupamento, roteador e parcelas coexistem dentro desta fase.
 */
inline uint64_t bytes_temporarios_MoE(const moe_grande::Orcamento& o) {
    return somar_bancos({o.indices, o.pesos, o.compartilhado, o.contagens, o.prefixos, o.totais,
        o.deslocamentos, o.tokens, o.coeficientes, o.linhas, o.faixas, o.numero_faixas,
        o.intermediario, o.parcelas, o.trabalho_roteador});
}

/**
 * Compõe as necessidades máximas por classe para um bloco externo.
 * @param contrato contrato causal GDN/QSA com partes e janela explícitas
 * @param blocosCabeca grade da cabeça escolhida pelo executor
 * @return TemporariosPrefill capacidades das cinco classes
 * @throws std::invalid_argument forma inválida nos planejadores dos operadores
 * @throws std::runtime_error overflow de capacidade
 * @llmdoc Q/IQ globais continuam vivos junto dos temporários QSA por janela.
 *   GDN mantém estado plano e dois históricos; lê a projeção do banco comum.
 *   GDN e QSA não coexistem: usa o máximo entre as classes de camada.
 */
inline TemporariosPrefill planejar_temporarios(const prefill_recorrencias::ContratoBloco& contrato,
                                              uint32_t blocosCabeca) {
    const auto HC = prefill_denso::planejar_densa(prefill_denso::ModoSaidaDensa::HC_BAIXO,
                                                 int(contrato.tokens), dimensoes_modelo::HC_LINHAS_BAIXO,
                                                 dimensoes_modelo::HC_LARGURA);
    const auto MoE = moe_grande::orcar(contrato.tokens);
    const auto cabeca = prefill_denso::planejar_cabeca_prompt(int(contrato.tokens), blocosCabeca);
    const uint64_t GDN = somar_bancos({multiplicar_bytes(contrato.estado_gdn, 4),
        multiplicar_bytes(contrato.historico_gdn, 4), multiplicar_bytes(contrato.historico_gdn, 4)});
    const uint64_t QSA = somar_bancos({multiplicar_bytes(contrato.q, 2), multiplicar_bytes(contrato.iq, 4),
        multiplicar_bytes(contrato.escores, 4), multiplicar_bytes(contrato.ids, 4),
        multiplicar_bytes(contrato.contagens, 4), multiplicar_bytes(contrato.parciais_o, 4),
        multiplicar_bytes(contrato.parciais_ml, 4)});
    return TemporariosPrefill(somar_bancos({HC.bytesParciais, HC.bytesContadores}),
        bytes_temporarios_MoE(MoE), GDN > QSA ? GDN : QSA, bytes_temporarios_PLE(contrato.tokens),
        somar_bancos({cabeca.bytesParciais, cabeca.bytesContador, cabeca.bytesSaida}));
}

}  // namespace megakernel::prefill_grande
