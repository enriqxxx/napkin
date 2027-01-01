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
#include <stdexcept>
#include <utility>
#include <hip/hip_runtime.h>
#include "../prefill_denso/contrato_denso.h"
#include "../f4_moe_grande/interface.h"

namespace megakernel::prefill_grande::npu {

/** Descritor POD por sub-bloco `k` para leitura direta `8x8` BF16 de `shared.C_dn` em `combinar_residuo_adiado_normar_HC`. */
struct DescritorCombinacaoDiretaSharedE3 {
    const uint16_t* c_dn_shared_8x8 = nullptr;
    const float* compartilhado_shared = nullptr;
    const float* escala_down_shared = nullptr;
    void* caixa_shared = nullptr;
    uint64_t seq_shared = 0ull;
    uint64_t prazo_ciclos_shared = 0ull;
    uint32_t desl_tok_macro = 0u;
    uint32_t tokens_shared_sub = 0u;
    uint32_t ctas_esperadas_macro = 0u;
};

/** Descritor POD por sub-bloco `k` para consumo fundido dos ladrilhos `8x8` BF16 de `saida_densa.C[0..2]` dentro da norma HC adiada de 4 ramos. */
struct DescritorConsumoFundidoSaidaDensaE3 {
    const uint16_t* c_src0 = nullptr;
    const uint16_t* c_src1 = nullptr;
    const uint16_t* c_src2 = nullptr;
    void* caixa = nullptr;
    uint64_t seq = 0ull;
    uint64_t prazo_ciclos = 0ull;
    const float* escala_int8 = nullptr;
};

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

    /** Capacidade ativa de slots do anel `lookahead_denso` (`16` no `Qwen4` e `12` no `Flash-Next` em 128 GB; `8` em 64/48 GB; `4` em `<= 36 GiB`).
     * @return uint32_t slots ativos montados no anel `lookahead_denso`
     * @llmdoc Define o passo máximo de janela sem cruzamento em `executar_prefill_M8B`. */
    virtual uint32_t slots_lookahead_ativos() const noexcept {
        return propriedades_modelo::FLASH_NEXT ? 12u : 16u;
    }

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
     * @param ehQSA verdadeiro quando a camada/janela MoE pertence a uma camada QSA
     * @return std::pair<uint32_t, uint32_t> par `(lotes_max, m_tile)` com `lotes_max <= moe_grande::MAX_LOTES_MOE_NPU` (`16`) e `m_tile` em `{256, 512}`
     * @llmdoc Consulta pura sem E/S.
     */
    virtual std::pair<uint32_t, uint32_t> plano_lotes_moe_roteado(uint32_t subblocosCheios,
                                                                  bool ehQSA) const noexcept {
        (void)subblocosCheios;
        (void)ehQSA;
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
     * @param k índice do sub-bloco (`0 .. subblocosShared - 1`)
     * @param subblocosShared quantidade total de sub-blocos do macro/onda cedidos ao `shared_expert` na camada
     * @param mReal linhas válidas deste sub-bloco (`1 .. 2048`)
     * @param entradaMoE ativação BF16 contígua `[mReal, OCULTO]` produzida por `HCMoE`
     * @param fluxo stream único do executor
     * @param ctasEsperadosMacro total de CTAs produtoras do macro (`0` = padrão automático)
     * @return void
     * @throws std::exception sessão inválida, ordem fora do contrato ou erro HIP
     * @llmdoc Agrupa `subblocosShared` em macro-chamadas `{8192, 4096, 2048}` sem cópia intermediária.
     */
    virtual void enfileirar_preparo_shared_M2048(uint32_t camada, uint32_t k, uint32_t subblocosShared,
        uint32_t mReal, const uint16_t* entradaMoE, hipStream_t fluxo,
        uint32_t ctasEsperadosMacro = 0u) = 0;

    /**
     * Enfileira após `dispersar_rotas` o preparo dos lotes roteados `moe_G8_*` e submete `ItemFilaMoECamadaE3` à NPU.
     * @param camada índice da camada (`0 .. CAMADAS - 1`)
     * @param subblocosCheios sub-blocos cheios de 2048 linhas na camada
     * @param areas buffers temporários recortados do miolo livre de `Saidas::parcelas`
     * @param entradaMoE ativação BF16 contígua `[tokens, OCULTO]` da camada inteira
     * @param agrup agrupamento CSR com `PlanoMoENPU` preenchido
     * @param fluxo stream único do executor
     * @param ponteEntrePortaEReducao verdadeiro quando `ponte_swiglu_persistente_E3` será lançada entre `porta` e `reducao`
     * @param urgenteAntesLookahead verdadeiro quando o consumo GPU de `MOE_GU` precede o consumo do `ENTRADA_LOOKAHEAD` já submetido
     * @return void
     * @throws std::exception sessão inválida, descritor inconsistente ou erro HIP
     * @llmdoc Descarrega o stream sem espera antes de notificar o trabalhador XRT zero-drain.
     */
    virtual void enfileirar_preparo_moe_camada(uint32_t camada, uint32_t subblocosCheios,
        const moe_grande::AreasVRAMMoENPU& areas, const uint16_t* entradaMoE,
        const moe_grande::Agrupamento& agrup, hipStream_t fluxo,
        bool ponteEntrePortaEReducao = false, bool urgenteAntesLookahead = true) = 0;

    /**
     * Enfileira `ponte_swiglu_persistente_E3` (`dim3(40), dim3(128)`) entre `calcular_porta_expansao` e
     * `calcular_reducao` quando a onda foi configurada para ponte inter-estágio (`20/20` WGPs livres em `porta` e `reducao`).
     * @param camada índice da camada (`0 .. CAMADAS - 1`)
     * @param fluxo stream único do executor
     * @return void
     * @throws std::logic_error se o plug concreto não implementar a ponte inter-estágio ou se a onda não estiver aberta
     * @llmdoc Chamado somente quando `ponteEntrePortaEReducao=true` em `enfileirar_preparo_moe_camada`.
     */
    virtual void enfileirar_ponte_moe_entre_porta_e_reducao(uint32_t camada, hipStream_t fluxo) {
        (void)camada; (void)fluxo;
        throw std::logic_error("E3 plug does not implement inter-stage MoE SwiGLU bridge");
    }

    /**
     * Vincula por sub-bloco da onda os descritores de leitura direta `8x8` BF16 de `shared.C_dn` para fusão dentro de
     * `combinar_residuo_adiado_normar_HC` (eliminando `acumular_moe_npu_camada_E3` nas camadas `1..CAMADAS-1`).
     * @param camada índice da camada (`0 .. CAMADAS - 1`)
     * @param subsSharedOnda quantidade de sub-blocos da onda cobertos pelo `shared_expert`
     * @param compartilhado fatores F32 `sigmoid(logit_shared)` da onda
     * @param deslFatiaPorSub deslocamentos em linhas de cada sub-bloco dentro da onda
     * @param linhasPorSub linhas válidas de cada sub-bloco da onda
     * @param ctasMaxPorSub teto de CTAs por sub-bloco de `combinar_residuo_adiado_normar_HC`
     * @param saidaPorSub vetor de saída `[subsSharedOnda]` preenchido com os descritores de leitura direta
     * @return void
     * @throws std::exception se o plug não implementar a fusão direta ou se houver lotes roteados abertos na onda
     * @llmdoc Deve ser seguido por `registrar_quiescencia_moe_direto(fluxo)` após o último sub-bloco da onda.
     */
    virtual void vincular_combinacao_direta_shared_onda(
        uint32_t camada, uint32_t subsSharedOnda, const float* compartilhado,
        const uint32_t* deslFatiaPorSub, const uint32_t* linhasPorSub, uint32_t ctasMaxPorSub,
        DescritorCombinacaoDiretaSharedE3* saidaPorSub) {
        (void)camada; (void)subsSharedOnda; (void)compartilhado;
        (void)deslFatiaPorSub; (void)linhasPorSub; (void)ctasMaxPorSub; (void)saidaPorSub;
        throw std::logic_error("E3 plug does not implement direct shared_expert C_dn combination");
    }

    /**
     * Registra no evento de quiescência MoE o término do último `combinar_residuo_adiado_normar_HC` com leitura direta.
     * @param fluxo stream único do executor
     * @return void
     * @throws std::logic_error se o plug concreto não implementar o rastreio de quiescência direta
     * @llmdoc Garante que os BOs `shared.C_dn` permaneçam vivos até o fim da leitura pela GPU.
     */
    virtual void registrar_quiescencia_moe_direto(hipStream_t fluxo) {
        (void)fluxo;
        throw std::logic_error("E3 plug does not implement direct shared_expert quiescence tracking");
    }

    /**
     * Enfileira na GPU a espera de `seq_vram_pronto` e a soma determinística do `shared_expert` e especialistas NPU
     * (lendo os ladrilhos `8×8` BF16 diretamente de `C_dn` / `C_roti_dn`).
     * @param camada índice da camada (`0 .. CAMADAS - 1`)
     * @param tokensTotal quantidade total de tokens `n` do bloco MoE
     * @param tokensSharedNPU tokens cobertos pelo `shared_expert` na NPU
     * @param areas buffers em VRAM com `y_moe_npu`, `pesos_roti`, `plano` e `contadores_gpu`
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
     * Devolve quantas fatias de entrada o sub-bloco `k` cede à NPU XDNA 2 na camada dada.
     * @param ehQSA verdadeiro em camada QSA, falso em camada GDN
     * @param k índice do sub-bloco (`0 .. subblocosCheios - 1`)
     * @param subblocosCheios total de sub-blocos elegíveis na chamada
     * @return uint32_t fatias cedidas (`0..4`)
     * @llmdoc Consulta pura sem E/S.
     */
    virtual uint32_t fatias_lookahead_denso_M2048(bool ehQSA, uint32_t k, uint32_t subblocosCheios) const noexcept {
        (void)ehQSA; (void)k; (void)subblocosCheios;
        return 0u;
    }

    /**
     * Enfileira na GPU a quantização `entradaX -> A[slot]` de um sub-bloco `M <= 2048` e despacha ao trabalhador NPU.
     * @param camada índice da camada (`0 .. CAMADAS - 1`)
     * @param ehQSA verdadeiro em camada QSA, falso em camada GDN
     * @param k índice do sub-bloco (`0 .. subblocosElegiveis - 1`)
     * @param subblocosElegiveis total de sub-blocos elegíveis do lote M8B
     * @param mReal linhas válidas do sub-bloco (`1 .. 2048`)
     * @param entradaX ativação BF16 `[mReal, passoX]` produzida por `HCAtencao.cima`
     * @param passoX passo em BF16 entre linhas de `entradaX`
     * @param fluxo stream único do executor
     * @return void
     * @throws std::exception se o plug não implementar o lookahead denso, ou em erro de ordem/HIP
     * @llmdoc Quantiza em leituras coalescidas de 256 B e grava em `A[slot]` com escritas não-temporais.
     */
    virtual void enfileirar_preparo_lookahead_denso_M2048(
        uint32_t camada, bool ehQSA, uint32_t k, uint32_t subblocosElegiveis, uint32_t mReal,
        const uint16_t* entradaX, uint32_t passoX, hipStream_t fluxo) {
        (void)camada; (void)ehQSA; (void)k; (void)subblocosElegiveis; (void)mReal;
        (void)entradaX; (void)passoX; (void)fluxo;
        throw std::logic_error("E3 plug does not implement lookahead dense preparation");
    }

    /**
     * Enfileira na GPU a espera de `seq_c_pronto` e o desempacotamento das fatias calculadas pela NPU em `saidaProjecao`.
     * @param camada índice da camada (`0 .. CAMADAS - 1`)
     * @param ehQSA verdadeiro em camada QSA, falso em camada GDN
     * @param k índice do sub-bloco (`0 .. subblocosElegiveis - 1`)
     * @param subblocosElegiveis total de sub-blocos elegíveis do lote M8B
     * @param mReal linhas válidas do sub-bloco (`1 .. 2048`)
     * @param escalaInt8 escalas FP32 por canal para fatias INT8 (ou `nullptr` em fatias MXFP4 puras)
     * @param saidaProjecao buffer `projecao` na VRAM para as fatias calculadas pela NPU
     * @param erroMoE latch de erro do MoE/NPU na VRAM
     * @param fluxo stream único do executor
     * @param escalaAB escalas FP32 das portas GDN `b|a` quando incluídas na última fatia
     * @param semBarreira verdadeiro para lançar com `hipExtAnyOrderLaunch` ao lado do complemento GPU
     * @param metadeLinhas ponto de corte alinhado a 16 linhas para dividir o consumo GDN em duas metades (`0` = integral)
     * @param etapaMetade `0` = integral, `1` = 1ª metade `[0, metadeLinhas)` antes da GDN, `2` = 2ª metade `[metadeLinhas, mReal)` nos 4 WGPs livres
     * @return void
     * @throws std::exception se o sub-bloco não foi preparado na ordem esperada ou se o plug não implementar o consumo
     * @llmdoc Publica diretamente BF16 lossless nas fatias MXFP4 `v/z/gate` e FP32 nas demais fatias.
     */
    virtual void enfileirar_consumo_lookahead_denso_M2048(
        uint32_t camada, bool ehQSA, uint32_t k, uint32_t subblocosElegiveis, uint32_t mReal,
        const float* escalaInt8, float* saidaProjecao, uint32_t* erroMoE, hipStream_t fluxo,
        const float* escalaAB = nullptr, bool semBarreira = true,
        uint32_t metadeLinhas = 0u, uint8_t etapaMetade = 0u) {
        (void)camada; (void)ehQSA; (void)k; (void)subblocosElegiveis; (void)mReal;
        (void)escalaInt8; (void)saidaProjecao; (void)erroMoE; (void)fluxo;
        (void)escalaAB; (void)semBarreira; (void)metadeLinhas; (void)etapaMetade;
        throw std::logic_error("E3 plug does not implement lookahead dense consumption");
    }

    /**
     * Conclui a contabilização de `subblocosCheios` sub-blocos consumidos via pipeline lookahead zero-drain.
     * @param subblocosCheios total de sub-blocos elegíveis concluídos na chamada M8B
     * @return void
     * @throws std::exception se alguma camada ficou pendente, ou em falha de quiescência XRT/HIP
     * @llmdoc Comprova a ociosidade da fila XRT e o consumo GPU antes de liberar o lote vinculado.
     */
    virtual void concluir_lote_lookahead_denso_M2048(uint32_t subblocosCheios) {
        (void)subblocosCheios;
        throw std::logic_error("E3 plug does not implement lookahead dense batch completion");
    }

    /**
     * Informa se o pipeline zero-drain de `out_proj` GDN e `o_proj` QSA está ativo.
     * @return bool verdadeiro quando `out_proj / o_proj` usam o anel coerente zero-drain
     * @llmdoc No coordenador reflete a sessão montada; na fachada por vaga (`PlugPrefillE3VagaT`) exige também `dono() == vaga_`.
     */
    virtual bool usa_saida_densa_NPU() const noexcept { return false; }

    /**
     * Informa se o pipeline zero-drain de `hc_attn.hc_down` / `hc_mlp.hc_down` (`4 × K=2048, N=1024`) está ativo.
     * @return bool verdadeiro quando `hc_down` está montado na sessão
     * @llmdoc No coordenador reflete a sessão montada; na fachada por vaga exige também `dono() == vaga_`.
     */
    virtual bool usa_hc_baixo_NPU() const noexcept { return false; }

    /**
     * Informa se `hc_attn.hc_down` deve ser cedido à NPU para uma meia-onda de uma chamada M8B com `subblocos` sub-blocos.
     * @param subblocos quantidade de sub-blocos da chamada M8B
     * @param ehOndaQSA verdadeiro quando a meia-onda corrente executa recorrência QSA na GPU
     * @return bool verdadeiro quando a política ativa habilita `hc_down` na meia-onda
     * @llmdoc Consulta pura sem E/S.
     */
    virtual bool usa_hc_baixo_subblocos_NPU(uint32_t subblocos, bool ehOndaQSA = false) const noexcept {
        (void)subblocos; (void)ehOndaQSA;
        return usa_hc_baixo_NPU();
    }

    /**
     * Devolve quantos sub-blocos `hc_attn.hc_down` no máximo ceder à NPU na meia-onda corrente (`1` ou `2`).
     * @param ehOndaQSA verdadeiro quando a meia-onda corrente executa recorrência QSA na GPU
     * @return uint32_t teto de sub-blocos `hc_down` por meia-onda
     * @llmdoc Consulta pura sem E/S.
     */
    virtual uint32_t max_subblocos_hc_baixo_onda(bool ehOndaQSA) const noexcept {
        return ehOndaQSA ? 2u : 1u;
    }

    /**
     * Enfileira na GPU a quantização `normado -> A_hc[0..3][slot]` de um `hc_down` (`M <= 2048`) e despacha à NPU.
     * @param camada índice da camada (`0 .. CAMADAS - 1`)
     * @param ehMoE verdadeiro para `hc_mlp.hc_down`, falso para `hc_attn.hc_down`
     * @param mReal linhas válidas do sub-bloco (`1 .. 2048`)
     * @param normadoX entrada BF16 `[mReal, passoX]` normalizada pelos 4 ramos HC
     * @param passoX passo em BF16 entre linhas de `normadoX`
     * @param fluxo stream único do executor
     * @return uint64_t número de sequência `seq` atribuído ao slot preparado
     * @throws std::exception se o plug não implementar `HC_baixo` ou fora de lote vinculado
     * @llmdoc Submete imediatamente o item à fila zero-drain XRT.
     */
    virtual uint64_t enfileirar_preparo_hc_baixo_M2048(
        uint32_t camada, bool ehMoE, uint32_t mReal,
        const uint16_t* normadoX, uint32_t passoX, hipStream_t fluxo) {
        (void)camada; (void)ehMoE; (void)mReal; (void)normadoX; (void)passoX; (void)fluxo;
        throw std::logic_error("E3 plug does not implement HC_baixo preparation");
    }

    /**
     * Enfileira na GPU a espera de `seq_c_pronto`, a soma das 4 fatias `K=2048` e o epílogo `HC_BAIXO`.
     * @param camada índice da camada (`0 .. CAMADAS - 1`)
     * @param mReal linhas válidas do sub-bloco (`1 .. 2048`)
     * @param seq sequência devolvida por `enfileirar_preparo_hc_baixo_M2048`
     * @param escalaBaixo escalas FP32 por canal de `hc_down`
     * @param baixoBF16 saída BF16 `[mReal, HC_RAMOS * HC_RANK]` da projeção baixa
     * @param injecaoF32 saída FP32 `[mReal, HC_RAMOS]` dos logits de injeção HC
     * @param erroMoE latch de erro do MoE/NPU na VRAM
     * @param fluxo stream único do executor
     * @param gravarEvento verdadeiro para registrar o evento de quiescência no fim da onda
     * @param semBarreira verdadeiro para lançar com `hipExtAnyOrderLaunch`, falso para impor barreira de stream prévia
     * @return void
     * @throws std::exception se `seq == 0` ou se o plug não implementar `HC_baixo`
     * @llmdoc Libera o slot coerente após o consumo completo pelos CTAs.
     */
    virtual void enfileirar_consumo_hc_baixo_M2048(
        uint32_t camada, uint32_t mReal, uint64_t seq, const float* escalaBaixo,
        uint16_t* baixoBF16, float* injecaoF32, uint32_t* erroMoE, hipStream_t fluxo,
        bool gravarEvento, bool semBarreira = true) {
        (void)camada; (void)mReal; (void)seq; (void)escalaBaixo;
        (void)baixoBF16; (void)injecaoF32; (void)erroMoE; (void)fluxo;
        (void)gravarEvento; (void)semBarreira;
        throw std::logic_error("E3 plug does not implement HC_baixo consumption");
    }

    /**
     * Devolve o número máximo de ondas de cruzamento M8B (`2` para ping-pong simétrico `M8C`, `3` para 3 ondas).
     * @param subblocos quantidade de sub-blocos da chamada M8B
     * @return uint32_t número máximo de ondas (`1..3`)
     * @llmdoc Consulta pura sem E/S.
     */
    virtual uint32_t ondas_maximas_cruzamento_M8B(uint32_t subblocos) const noexcept {
        return subblocos >= 2u ? 2u : 1u;
    }

    /**
     * Devolve quantos canais (`0 .. OCULTO`) de `out_proj` / `o_proj` o sub-bloco `k` cede à NPU XDNA 2.
     * @param ehQSA verdadeiro em camada QSA, falso em camada GDN
     * @param k índice do sub-bloco (`0 .. subblocosElegiveis - 1`)
     * @param subblocosElegiveis total de sub-blocos elegíveis na chamada M8B
     * @return uint32_t quantidade de canais de saída cedidos à NPU
     * @llmdoc Consulta pura sem E/S.
     */
    virtual uint32_t canais_saida_densa_M2048(bool ehQSA, uint32_t k, uint32_t subblocosElegiveis) const noexcept {
        (void)ehQSA; (void)k; (void)subblocosElegiveis;
        return 0u;
    }

    /**
     * Enfileira na GPU a quantização `atencaoX -> A_out[slot]` (integral `etapaMetade == 0`, ou dividida em 1ª metade
     * `etapaMetade == 1` durante a 2ª metade da GDN e 2ª metade `etapaMetade == 2` logo após) e notifica a NPU.
     * @param camada índice da camada (`0 .. CAMADAS - 1`)
     * @param ehQSA verdadeiro em camada QSA, falso em camada GDN
     * @param k índice do sub-bloco (`0 .. subblocosElegiveis - 1`)
     * @param subblocosElegiveis total de sub-blocos elegíveis na chamada M8B
     * @param mReal linhas válidas do sub-bloco (`1 .. 2048`)
     * @param atencaoX saída BF16 `[mReal, passoX]` da recorrência GDN ou atenção QSA
     * @param passoX passo em BF16 entre linhas de `atencaoX`
     * @param fluxo stream único do executor
     * @param metadeLinhas ponto de corte múltiplo de 16 quando `etapaMetade != 0`
     * @param etapaMetade `0` = bloco inteiro, `1` = primeira metade, `2` = segunda metade e submissão XRT
     * @param semBarreira verdadeiro para lançar com `hipExtAnyOrderLaunch`
     * @return void
     * @throws std::exception se a sessão de saída densa não estiver ativa ou em parâmetros fora do contrato
     * @llmdoc Na etapa `2` (ou `0`) envia o stream sem espera nas primeiras camadas antes de enfileirar no XRT.
     */
    virtual void enfileirar_preparo_saida_densa_M2048(
        uint32_t camada, bool ehQSA, uint32_t k, uint32_t subblocosElegiveis, uint32_t mReal,
        const uint16_t* atencaoX, uint32_t passoX, hipStream_t fluxo,
        uint32_t metadeLinhas = 0u, uint8_t etapaMetade = 0u, bool semBarreira = false) {
        (void)camada; (void)ehQSA; (void)k; (void)subblocosElegiveis; (void)mReal;
        (void)atencaoX; (void)passoX; (void)fluxo; (void)metadeLinhas; (void)etapaMetade; (void)semBarreira;
        throw std::logic_error("E3 plug does not implement output dense preparation");
    }

    /**
     * Enfileira na GPU a espera de `seq_c_pronto` e a publicação dos canais `[0, canaisNPU)` em `saidaF32`.
     * @param camada índice da camada (`0 .. CAMADAS - 1`)
     * @param ehQSA verdadeiro em camada QSA, falso em camada GDN
     * @param k índice do sub-bloco (`0 .. subblocosElegiveis - 1`)
     * @param subblocosElegiveis total de sub-blocos elegíveis na chamada M8B
     * @param mReal linhas válidas do sub-bloco (`1 .. 2048`)
     * @param escalaInt8 escalas FP32 por canal quando `out_proj / o_proj` está em INT8 (`nullptr` em MXFP4)
     * @param saidaF32 destino FP32 `[mReal, OCULTO]` da saída do misturador de atenção
     * @param erroMoE latch de erro do MoE/NPU na VRAM
     * @param fluxo stream único do executor
     * @return void
     * @throws std::exception se o sub-bloco não foi preparado ou se o plug não implementar a saída densa
     * @llmdoc Lê os ladrilhos `8x8` BF16 em transações coalescidas de 512 B e publica `[0, canaisNPU)` em `saidaF32`.
     */
    virtual void enfileirar_consumo_saida_densa_M2048(
        uint32_t camada, bool ehQSA, uint32_t k, uint32_t subblocosElegiveis, uint32_t mReal,
        const float* escalaInt8, float* saidaF32, uint32_t* erroMoE, hipStream_t fluxo) {
        (void)camada; (void)ehQSA; (void)k; (void)subblocosElegiveis; (void)mReal;
        (void)escalaInt8; (void)saidaF32; (void)erroMoE; (void)fluxo;
        throw std::logic_error("E3 plug does not implement output dense consumption");
    }

    /**
     * Vincula e consome o slot preparado `(camada, k)` de `saida_densa` para leitura fundida dentro da norma HC adiada
     * de 4 ramos (`hc_normar_adiando_residuo_4ramos_com_saida_npu`), eliminando a releitura de `saidaN` da DRAM/MALL.
     * @param camada índice da camada (`0 .. CAMADAS - 1`)
     * @param ehQSA verdadeiro em camada QSA, falso em camada GDN
     * @param k índice do sub-bloco (`0 .. subblocosElegiveis - 1`)
     * @param subblocosElegiveis total de sub-blocos elegíveis na chamada M8B
     * @param escalaInt8 escalas FP32 por canal quando `out_proj / o_proj` é INT8 (`nullptr` em MXFP4)
     * @return DescritorConsumoFundidoSaidaDensaE3 ponteiros GPU dos ladrilhos `8x8` BF16, caixa coerente e sequência
     * @throws std::exception se a saída densa não cobrir `OCULTO` canais, não tiver sido preparada ou não for suportada
     * @llmdoc Deve ser acompanhado de `registrar_quiescencia_saida_densa_fundida(fluxo)` ao término do lote M8B.
     */
    virtual DescritorConsumoFundidoSaidaDensaE3 vincular_consumo_fundido_saida_densa_M2048(
        uint32_t camada, bool ehQSA, uint32_t k, uint32_t subblocosElegiveis, const float* escalaInt8) {
        (void)camada; (void)ehQSA; (void)k; (void)subblocosElegiveis; (void)escalaInt8;
        throw std::logic_error("E3 plug does not implement fused output dense consumption");
    }

    /**
     * Registra no evento de quiescência de `saida_densa` o término do último kernel fundido de consumo + norma HC.
     * @param fluxo stream único do executor
     * @return void
     * @throws std::logic_error se o plug concreto não implementar o rastreio de quiescência fundida
     * @llmdoc Garante que os BOs `saida_densa.C` permaneçam vivos até o fim da leitura pela GPU.
     */
    virtual void registrar_quiescencia_saida_densa_fundida(hipStream_t fluxo) {
        (void)fluxo;
        throw std::logic_error("E3 plug does not implement fused output dense quiescence tracking");
    }
};

}  // namespace megakernel::prefill_grande::npu
