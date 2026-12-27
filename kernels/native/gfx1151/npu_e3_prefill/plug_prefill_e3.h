/**
 * Ponto de plug NPU E3 do executor prefill grande, sem dependência de XRT.
 *
 * Responsabilidades:
 * - declarar a interface que o executor chama quando a receita cede a entrada GDN da camada 0 à NPU;
 * - manter o executor compilável sem XRT quando nenhum plug é fornecido;
 * - aceitar uma ação HOST opcional executada entre a submissão densa E3 e a espera;
 * - conferir de uma vez a sequência de sub-blocos de 2048 de uma chamada do executor de prefill M8B.
 *
 * @package megakernel.gfx1151.NPU.E3.prefill
 * @llmdoc Ponteiro nulo de plug = caminho GPU declarado (F3 lancar_densa inalterado). Plug presente que recusa
 *   ou falha lança exceção:
 *   não existe retorno silencioso ao caminho GPU durante a execução. A
 *   implementação concreta é CoordenadorPrefillE3 em adaptador_prefill_e3.hip.h.
 *   O caller vincula cada bloco à requisição e posição admitidas antes de preparar
 *   Engram; a cessão finita nunca autoriza uma segunda requisição ou cauda.
 */
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <hip/hip_runtime.h>
#include "../prefill_denso/contrato_denso.h"
#include "../f4_moe_grande/interface.h"

namespace megakernel::prefill_grande::npu {

/**
 * Interface do plug E3 consumida pelo executor prefill.
 * @llmdoc O executor só chama executar_densa quando usa_NPU devolve verdadeiro para
 *   aquela camada. Cada chamada é bloqueante no host: aguarda a operação
 *   do trabalhador e encadeia sua publicação no fluxo, sem fechar a sessão por
 *   operador. Prova final e fechamento pertencem ao fim da sessão. Em exceção a
 *   sessão prefill é inválida; o HOST conserva seus donos enquanto houver capacidade.
 */
class PlugPrefillE3 {
public:
    /** Destrói a interface sem liberar recursos do owner.
     * @return void
     * @llmdoc Implementações retêm capacidades não fechadas além da própria vida. */
    virtual ~PlugPrefillE3() = default;

    /**
     * Informa se a receita cedeu a entrada densa da camada ao E3.
     * @param camada índice 0..47
     * @return bool verdadeiro = caminho NPU E3 declarado
     * @llmdoc Decisão estática da receita; não depende de M, de ganho estimado nem
     *   de estado do hardware. O caller confere M com validar_forma antes de mutar
     *   a requisição; executar_densa repete as guardas específicas do descritor.
     */
    virtual bool usa_NPU(uint32_t camada) const noexcept = 0;

    /**
     * Confere a forma de bloco antes de abrir, zerar ou avançar a requisição.
     * @param linhas M real do bloco
     * @param posicao primeira posição absoluta
     * @return void
     * @throws std::exception forma não admitida na receita estática
     * @llmdoc Somente metadados, sem alocação, SDK ou consulta de hardware. A ordem
     *   e o teto do contexto são conferidos pelo laço antes desta chamada.
     */
    virtual void validar_forma(uint32_t linhas, int64_t posicao) const = 0;

    /** Vincula o próximo bloco à requisição antes de antecipar Engram.
     * @param requisicao identidade real da requisição
     * @param linhas M real previamente validado
     * @param posicao posição absoluta do bloco
     * @return void
     * @throws std::exception requisição ou sequência não admitida
     * @llmdoc Só metadados de admissão. O vínculo não é prova de quiescência dos
     *   BOs nem licença para repetir o plano após fim. */
    virtual void iniciar_bloco(uint64_t requisicao, uint32_t linhas, int64_t posicao) = 0;

    /**
     * Confere, antes de abrir ou avançar a requisição, que os sub-blocos de 2048 linhas de uma chamada M8B cabem no plano.
     * @param subblocosCheios sub-blocos de 2048 linhas da chamada (os que o executor M8B cede à NPU)
     * @param posicao primeira posição absoluta da chamada
     * @return void
     * @throws std::exception sequência fora do plano finito ou plug inválido
     * @llmdoc Só metadados: confere que a sequência inteira é a próxima do plano, sem vincular nada.
     */
    virtual void validar_sequencia_M8B(uint32_t subblocosCheios, int64_t posicao) const = 0;

    /**
     * Vincula uma chamada M8B inteira, antes do laço externo de camadas do executor M8B.
     * @param requisicao identidade real da requisição
     * @param subblocosCheios quantidade de sub-blocos cheios de 2048 linhas nesta chamada M8B
     * @param posicao primeira posição absoluta da chamada M8B
     * @return void
     * @throws std::exception requisição ou sequência não admitida
     * @llmdoc Cada sub-bloco cheio vale um executar_densa, em ordem crescente de posição.
     */
    virtual void iniciar_chamada_M8B(uint64_t requisicao, uint32_t subblocosCheios, int64_t posicao) = 0;

    /**
     * Quantidade de capacidades E3 retidas sem destruição.
     * @return size_t zero quando nenhuma operação ficou presa
     * @llmdoc Diferente de zero: sessão inválida e arena/pesos cedidos não podem
     *   ser liberados nem reutilizados pelo dono da sessão.
     */
    virtual size_t capacidades_retidas() const noexcept = 0;

    /**
     * Executa uma projeção densa F32 dividida GPU/NPU sob o owner E3.
     * @param camada índice da camada
     * @param dados descritor F3 idêntico ao do caminho GPU (modo F32, sem split-K)
     * @param fluxo stream único do executor
     * @param aposSubmissao ação HOST opcional; quando presente e não vazia, é esvaziada e executada uma única vez
     *   depois da submissão E3 e antes da espera pela operação
     * @return void
     * @throws std::exception forma sem artefato E3, guarda E3, falha, retenção ou falha da ação HOST
     * @llmdoc Ao retornar, saidaF32 está completa e visível ao fluxo seguinte. A ação serve à
     *   zeragem adiada da abertura e não pode tocar regiões
     *   cedidas ao E3; falha dela invalida a sessão depois do join, sem comando em voo.
     */
    virtual void executar_densa(uint32_t camada, const prefill_denso::ParametrosDensos& dados, hipStream_t fluxo,
        std::function<void()>* aposSubmissao) = 0;

    /**
     * Informa se o pipeline zero-drain do `shared_expert` (`GU + SwiGLU + DN`) está ativo para esta chamada/vaga.
     * @return bool verdadeiro quando o `shared_expert` é cedido à NPU XDNA 2 na sessão montada e a vaga detém a requisição NPU aberta
     * @llmdoc No coordenador reflete a sessão montada; na fachada por vaga (`PlugPrefillE3VagaT`) exige também `dono() == vaga_`.
     */
    virtual bool usa_shared_NPU() const noexcept = 0;

    /**
     * Informa se o pipeline zero-drain de especialistas roteados agrupados (`moe_G8_*`) está ativo para esta chamada/vaga.
     * @return bool verdadeiro quando lotes quentes de especialistas roteados são cedidos à NPU XDNA 2 na sessão montada e a vaga detém a requisição NPU aberta
     * @llmdoc No coordenador reflete a sessão montada; na fachada por vaga (`PlugPrefillE3VagaT`) exige também `dono() == vaga_`.
     */
    virtual bool usa_moe_roteado_NPU() const noexcept { return false; }

    /**
     * Devolve `(num_lotes, m_tile)` de especialistas roteados cedidos à NPU para `subblocosCheios` sub-blocos de 2048.
     * @param subblocosCheios quantidade de sub-blocos cheios de 2048 linhas (`1..16`)
     * @return std::pair<uint32_t, uint32_t> par `(lotes_max, m_tile)` com `lotes_max <= moe_grande::MAX_LOTES_MOE_NPU` (`16`) e `m_tile` em `{256, 512}`
     * @llmdoc Consulta pura sem E/S.
     */
    virtual std::pair<uint32_t, uint32_t> plano_lotes_moe_roteado(uint32_t subblocosCheios) const noexcept {
        (void)subblocosCheios;
        return {0u, 512u};
    }

    /**
     * Devolve a máscara de bits dos especialistas pré-sincronizados em `B_pool` para `camada`.
     * @param camada índice da camada (`0 .. CAMADAS - 1`)
     * @return std::array<uint32_t, moe_grande::PALAVRAS_MASCARA_MOE_NPU> máscara (`1` = especialista residente em `B_pool`)
     * @llmdoc Consulta pura sem E/S.
     */
    virtual std::array<uint32_t, moe_grande::PALAVRAS_MASCARA_MOE_NPU> mascara_cache_moe_roteado(
        uint32_t camada) const noexcept {
        (void)camada;
        return {};
    }

    /**
     * Enfileira na GPU a quantização `entradaMoE -> A_gu` do sub-bloco `k` dentro do macro-slot da camada.
     * @param camada índice da camada (`0 .. CAMADAS - 1`)
     * @param k índice do sub-bloco cheio (`0 .. subblocosCheios - 1`)
     * @param subblocosCheios quantidade total de sub-blocos cheios de 2048 linhas na camada
     * @param entradaMoE ativação BF16 contígua `[2048, OCULTO]` produzida por `HCMoE`
     * @param fluxo stream único do executor
     * @return void
     * @throws std::exception sessão inválida, ordem fora do contrato ou erro HIP
     * @llmdoc Agrupa `subblocosCheios` em macro-chamadas `{8192, 4096, 2048}` sem cópia intermediária.
     */
    virtual void enfileirar_preparo_shared_M2048(uint32_t camada, uint32_t k, uint32_t subblocosShared,
        uint32_t mReal, const uint16_t* entradaMoE, hipStream_t fluxo) = 0;

    /**
     * Enfileira após `dispersar_rotas` o preparo dos lotes roteados `moe_G8_*` e submete `ItemFilaMoECamadaE3` à NPU.
     * @param camada índice da camada (`0 .. CAMADAS - 1`)
     * @param subblocosCheios sub-blocos cheios de 2048 linhas na camada
     * @param areas buffers temporários recortados do miolo livre de `Saidas::parcelas`
     * @param entradaMoE ativação BF16 contígua `[tokens, OCULTO]` da camada inteira
     * @param agrup agrupamento CSR com `PlanoMoENPU` preenchido
     * @param fluxo stream único do executor
     * @return void
     * @throws std::exception sessão inválida, descritor inconsistente ou erro HIP
     * @llmdoc Descarrega o stream sem espera antes de notificar o trabalhador XRT zero-drain.
     */
    virtual void enfileirar_preparo_moe_camada(uint32_t camada, uint32_t subblocosCheios,
        const moe_grande::AreasVRAMMoENPU& areas, const uint16_t* entradaMoE,
        const moe_grande::Agrupamento& agrup, hipStream_t fluxo) = 0;

    /**
     * Enfileira no único stream `fluxo` a ponte `C_gu -> SwiGLU -> A_dn` dos macro-slots do `shared_expert`
     * (`mascaraAlvo & 1`) e/ou lotes agrupados `moe_G8_*` (`mascaraAlvo & 2`) da camada e submete a fase `MOE_DN`
     * correspondente à NPU XDNA 2.
     * @param camada índice da camada (`0 .. CAMADAS - 1`)
     * @param erroMoE latch de erro `moe_grande` verificado em `moe_grande::concluir`
     * @param fluxo stream único do executor
     * @param mascaraAlvo máscara de subconjuntos (`1` = `shared_expert`, `2` = `moe_roteado`, `3` = ambos)
     * @return void
     * @throws std::exception camada inconsistente ou erro HIP
     */
    virtual void enfileirar_ponte_swiglu_moe_camada(uint32_t camada, uint32_t* erroMoE, hipStream_t fluxo,
                                                    uint8_t mascaraAlvo = 3u) = 0;

    /**
     * Enfileira na GPU a espera de `seq_vram_pronto` e a soma determinística do `shared_expert` e especialistas NPU.
     * @param camada índice da camada (`0 .. CAMADAS - 1`)
     * @param tokensTotal quantidade total de tokens `n` do bloco MoE
     * @param tokensSharedNPU tokens cobertos pelo `shared_expert` na NPU
     * @param areas buffers em VRAM com `c_dn_shared`, `c_dn_roti`, `pesos_roti`, `plano` e `contadores_gpu`
     * @param compartilhado coeficientes `sigmoid(logit_shared)` por token
     * @param aLinhas mapa `Agrupamento::linhas` com os índices planos `flat_npu_row` nas entradas cedidas
     * @param acumulador destino F32 (`saida` na camada 0 ou `nullptr` quando publica `y_moe_npu` BF16)
     * @param passoAcumulador passo em floats entre linhas de `acumulador`
     * @param erroMoE latch de erro `moe_grande` verificado em `moe_grande::concluir`
     * @param fluxo stream único do executor
     * @param reducaoJaDrenada verdadeiro somente quando `calcular_reducao` da fatia já está separada por barreira no stream
     * @return void
     * @throws std::exception contagem divergente ou erro HIP
     * @llmdoc Sem atômicos FP32; exige barreira de stream quando enfileirado imediatamente após `calcular_reducao`.
     */
    virtual void enfileirar_acumulo_moe_camada(uint32_t camada, uint32_t tokensTotal, uint32_t tokensSharedNPU,
        const moe_grande::AreasVRAMMoENPU& areas, const float* compartilhado, const uint32_t* aLinhas,
        float* acumulador, uint32_t passoAcumulador, uint32_t* erroMoE, hipStream_t fluxo,
        bool reducaoJaDrenada = false) = 0;

    /**
     * Aborta e drena de forma segura quaisquer itens zero-drain pendentes quando o executor falha por exceção.
     * @return void
     * @llmdoc Garante desbloqueio das caixas coerentes antes do desenrolar.
     */
    virtual void abortar_shared_em_erro() noexcept = 0;

    /**
     * Informa se o pipeline lookahead zero-drain de entrada está ativo.
     * @return bool verdadeiro quando as projeções de entrada GDN e QSA elegíveis usam o anel coerente zero-drain
     * @llmdoc No coordenador reflete a sessão montada; na fachada por vaga (`PlugPrefillE3VagaT`) exige também `dono() == vaga_`.
     */
    virtual bool usa_lookahead_denso_NPU() const noexcept { return false; }

    /**
     * Devolve quantas fatias de `4096` canais o sub-bloco `k` cede à NPU XDNA 2 na camada dada.
     * @param ehQSA verdadeiro em camada QSA, falso em camada GDN
     * @param k índice do sub-bloco cheio (`0 .. subblocosCheios - 1`)
     * @param subblocosCheios total de sub-blocos cheios de `2048` linhas na chamada
     * @return uint32_t fatias cedidas (`1..3`)
     */
    virtual uint32_t fatias_lookahead_denso_M2048(bool ehQSA, uint32_t k, uint32_t subblocosCheios) const noexcept {
        (void)ehQSA; (void)k; (void)subblocosCheios;
        return 0u;
    }

    /**
     * Enfileira na GPU a quantização `entradaX -> A[slot]` de um sub-bloco cheio `M = 2048` e despacha ao trabalhador NPU.
     */
    virtual void enfileirar_preparo_lookahead_denso_M2048(
        uint32_t camada, bool ehQSA, uint32_t k, uint32_t subblocosElegiveis, uint32_t mReal,
        const uint16_t* entradaX, uint32_t passoX, hipStream_t fluxo) {
        (void)camada; (void)ehQSA; (void)k; (void)subblocosElegiveis; (void)mReal;
        (void)entradaX; (void)passoX; (void)fluxo;
    }

    /**
     * Enfileira na GPU a espera de `seq_c_pronto` e o desempacotamento das fatias calculadas pela NPU em `saidaProjecao`.
     */
    virtual void enfileirar_consumo_lookahead_denso_M2048(
        uint32_t camada, bool ehQSA, uint32_t k, uint32_t subblocosElegiveis, uint32_t mReal,
        const float* escalaInt8, float* saidaProjecao, uint32_t* erroMoE, hipStream_t fluxo) {
        (void)camada; (void)ehQSA; (void)k; (void)subblocosElegiveis; (void)mReal;
        (void)escalaInt8; (void)saidaProjecao; (void)erroMoE; (void)fluxo;
    }

    /**
     * Conclui a contabilização de `subblocosCheios` blocos `M = 2048` consumidos via pipeline lookahead zero-drain.
     */
    virtual void concluir_lote_lookahead_denso_M2048(uint32_t subblocosCheios) {
        (void)subblocosCheios;
    }

    /**
     * Informa se o pipeline zero-drain de `out_proj` GDN e `o_proj` QSA está ativo.
     * @return bool verdadeiro quando `out_proj / o_proj` usam o anel coerente zero-drain
     * @llmdoc No coordenador reflete a sessão montada; na fachada por vaga (`PlugPrefillE3VagaT`) exige também `dono() == vaga_`.
     */
    virtual bool usa_saida_densa_NPU() const noexcept { return false; }

    /**
     * Devolve o número máximo de ondas de cruzamento M8B (`2` para ping-pong simétrico `M8C`, `3` para 3 ondas).
     */
    virtual uint32_t ondas_maximas_cruzamento_M8B(uint32_t subblocos) const noexcept {
        return subblocos >= 2u ? 2u : 1u;
    }

    /**
     * Devolve quantos canais (`0`, `1024` ou `2048`) de `out_proj` / `o_proj` o sub-bloco `k` cede à NPU XDNA 2.
     */
    virtual uint32_t canais_saida_densa_M2048(bool ehQSA, uint32_t k, uint32_t subblocosElegiveis) const noexcept {
        (void)ehQSA; (void)k; (void)subblocosElegiveis;
        return 0u;
    }

    /**
     * Enfileira na GPU a quantização `atencaoX -> A_out[slot]` (integral `etapaMetade == 0`, ou dividida em 1ª metade
     * `etapaMetade == 1` durante a 2ª metade da GDN e 2ª metade `etapaMetade == 2` logo após) e notifica a NPU.
     */
    virtual void enfileirar_preparo_saida_densa_M2048(
        uint32_t camada, bool ehQSA, uint32_t k, uint32_t subblocosElegiveis, uint32_t mReal,
        const uint16_t* atencaoX, uint32_t passoX, hipStream_t fluxo,
        uint32_t metadeLinhas = 0u, uint8_t etapaMetade = 0u, bool semBarreira = false) {
        (void)camada; (void)ehQSA; (void)k; (void)subblocosElegiveis; (void)mReal;
        (void)atencaoX; (void)passoX; (void)fluxo; (void)metadeLinhas; (void)etapaMetade; (void)semBarreira;
    }

    /**
     * Enfileira na GPU a espera de `seq_c_pronto` e a publicação dos canais `[0, canaisNPU)` em `saidaF32`.
     */
    virtual void enfileirar_consumo_saida_densa_M2048(
        uint32_t camada, bool ehQSA, uint32_t k, uint32_t subblocosElegiveis, uint32_t mReal,
        const float* escalaInt8, float* saidaF32, uint32_t* erroMoE, hipStream_t fluxo) {
        (void)camada; (void)ehQSA; (void)k; (void)subblocosElegiveis; (void)mReal;
        (void)escalaInt8; (void)saidaF32; (void)erroMoE; (void)fluxo;
    }
};

}  // namespace megakernel::prefill_grande::npu
