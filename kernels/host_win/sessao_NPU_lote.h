/**
 * Sessão E3 única do lote justaposto e fachada do plug E3 por vaga, sem XRT.
 *
 * Responsabilidades:
 * - guardar a vaga dona da requisição NPU aberta na sessão E3 única do lote e abrir, cancelar e concluir essa
 *   requisição no coordenador com o ordinal global dele (SessaoNPULoteT);
 * - dar a cada executor de prefill de vaga uma fachada do plug E3 (PlugPrefillE3VagaT) que só deixa a vaga dona
 *   validar, iniciar e executar blocos NPU e repassa ao coordenador o ordinal global no lugar do contador da vaga;
 * - falhar com ErroIntegracao (modo_serve.h), que o validar_recusavel não converte em recusa, toda vez que uma vaga
 *   que não é a dona chama a NPU.
 *
 * @package megakernel.host_win
 * @llmdoc Os dois tipos são parametrizados sobre `Coordenador` para desacoplar o protocolo por vaga da dependência
 *   direta de XRT: a DLL os instancia com `prefill_grande::npu::CoordenadorPrefillE3` (`servir_lote_justaposto.h`),
 *   exigindo os métodos públicos de ciclo de requisição (`requisicao_atual`, `abrir_requisicao_sessao`,
 *   `cancelar_requisicao_sessao`, `concluir_requisicao_sessao`) e os de `PlugPrefillE3` (`plug_prefill_e3.h`). Como
 *   `PlugPrefillE3` só referencia `hipStream_t`, este cabeçalho compila apenas com os cabeçalhos do ROCm e
 *   `-D__HIP_PLATFORM_AMD__`, sem XRT nem dispositivo.
 */
#pragma once
#include <cstdint>
#include <cstdio>
#include <functional>
#include <optional>
#include <string>
#include "modo_serve.h"
#include "../native/gfx1151/npu_e3_prefill/plug_prefill_e3.h"

namespace megakernel::host_win {

/**
 * Sessão E3 única do lote com a NPU: o coordenador compartilhado pelas vagas e a vaga dona da requisição NPU aberta.
 * @tparam Coordenador `CoordenadorPrefillE3` na DLL (ou substituto compatível com os mesmos métodos públicos)
 * @llmdoc O CoordenadorPrefillE3 em sessão aberta tem uma requisição aberta por vez; o ordinal que ele exige é o global
 *   (requisicao_atual), não o contador de requisições do laço de cada vaga. Os métodos são chamados pelos ganchos do
 *   plano textual (fio do protocolo) e pelas fachadas das vagas (fio da tarefa da vaga), nunca ao mesmo tempo: o
 *   protocolo atende uma linha por vez e a tarefa da vaga roda inteira entre duas linhas, com a passagem pelo
 *   CoordenadorLote ordenando os acessos. Chamada fora da dona é ErroIntegracao, sem caminho alternativo.
 */
template<class Coordenador>
class SessaoNPULoteT {
public:
    /**
     * @param coordenador coordenador E3 montado em sessão aberta (na DLL o dono é o Host, por criar_plug_prefill_E3)
     * @llmdoc Começa sem requisição aberta.
     */
    explicit SessaoNPULoteT(Coordenador& coordenador) : coordenador_(coordenador) {}

    /**
     * Abre a requisição NPU do prompt de uma vaga.
     * @param vaga vaga do prompt
     * @param total fim dos sub-blocos cheios do prompt, os que a NPU recebe
     * @param base prefixo reaproveitado da vaga (múltiplo de 16) ou 0
     * @return void
     * @throws ErroIntegracao outra requisição aberta
     * @throws std::logic_error do coordenador (requisição já aberta, ordinal divergente, plano pendente)
     * @throws std::invalid_argument do coordenador (prefixo fora de 1 a 128 blocos M2048)
     * @llmdoc abrir_requisicao_sessao com o ordinal global: o prefixo NPU vai da base ao fim dado, em blocos de 2048.
     */
    void abrir(uint32_t vaga,uint32_t total,uint32_t base) {
        if(dono_) throw ErroIntegracao("NPU opening of slot "+std::to_string(vaga)+" with the request of slot "+
                                       std::to_string(*dono_)+" open");
        const uint64_t requisicao=coordenador_.requisicao_atual();
        coordenador_.abrir_requisicao_sessao(requisicao,total,base);
        dono_=vaga;
        std::fprintf(stderr,"batch_NPU request=%llu slot=%u total=%u base=%u state=open\n",
                     (unsigned long long)requisicao,vaga,total,base);
        std::fflush(stderr);
    }

    /**
     * Desfaz a abertura da requisição NPU da vaga cuja primeira linha foi recusada.
     * @param vaga vaga dona
     * @return void
     * @throws ErroIntegracao vaga não é a dona
     * @throws std::logic_error do coordenador (comando já submetido)
     * @llmdoc cancelar_requisicao_sessao devolve à capacidade o prefixo do cabeçalho; o ordinal não avança.
     */
    void cancelar(uint32_t vaga) {
        exigir_dono(vaga,"cancellation");
        const uint64_t requisicao=coordenador_.requisicao_atual();
        coordenador_.cancelar_requisicao_sessao(requisicao);
        dono_.reset();
        std::fprintf(stderr,"batch_NPU request=%llu slot=%u state=canceled\n",(unsigned long long)requisicao,vaga);
        std::fflush(stderr);
    }

    /**
     * Conclui a requisição NPU da vaga depois da linha que consumiu a guarda.
     * @param vaga vaga dona
     * @return void
     * @throws ErroIntegracao vaga não é a dona
     * @throws std::logic_error do coordenador (prefixo sem consumo comprovado)
     * @llmdoc concluir_requisicao_sessao confere o consumo e a quiescência e publica `RESULTADO NPU REQUISICAO`.
     */
    void concluir(uint32_t vaga) {
        exigir_dono(vaga,"completion");
        const uint64_t requisicao=coordenador_.requisicao_atual();
        coordenador_.concluir_requisicao_sessao(requisicao);
        dono_.reset();
        std::fprintf(stderr,"batch_NPU request=%llu slot=%u state=completed\n",(unsigned long long)requisicao,vaga);
        std::fflush(stderr);
    }

    /** @return std::optional<uint32_t> vaga dona da requisição NPU aberta, vazio sem nenhuma @llmdoc Só leitura. */
    std::optional<uint32_t> dono() const noexcept { return dono_; }

    /**
     * Exige que a vaga seja a dona da requisição NPU aberta.
     * @param vaga vaga que chama
     * @param operacao rótulo para a mensagem
     * @return void
     * @throws ErroIntegracao sem requisição aberta ou aberta por outra vaga
     * @llmdoc ErroIntegracao atravessa o validar_recusavel: a primeira linha do prompt de uma vaga fora da dona é fatal,
     *   nunca `recusado_seq`.
     */
    void exigir_dono(uint32_t vaga,const char* operacao) const {
        if(dono_!=std::optional<uint32_t>(vaga))
            throw ErroIntegracao(std::string(operacao)+" NPU of slot "+std::to_string(vaga)+" without its NPU request open");
    }

    /** @return Coordenador& coordenador compartilhado @llmdoc Sem cópia. */
    Coordenador& coordenador() const noexcept { return coordenador_; }

private:
    Coordenador& coordenador_;
    std::optional<uint32_t> dono_;  ///< vaga dona da requisição NPU aberta
};

/**
 * Fachada do plug E3 registrada no executor de prefill de uma vaga.
 * @tparam Coordenador o mesmo da SessaoNPULoteT
 * @llmdoc usa_NPU e capacidades_retidas repassam ao coordenador; validar_forma, validar_sequencia_M8B,
 *   iniciar_bloco e executar_densa exigem que a vaga seja a dona da requisição NPU aberta e repassam (iniciar_bloco com
 *   o ordinal global no lugar do contador de requisições do laço da vaga). Fora da dona, ErroIntegracao: o bloco nunca
 *   cai na GPU em silêncio nem vira recusa. Nenhuma mudança de forma, aritmética ou ordem.
 */
template<class Coordenador>
class PlugPrefillE3VagaT final : public prefill_grande::npu::PlugPrefillE3 {
public:
    /**
     * @param sessao sessão E3 única do lote (vive mais que o executor da vaga)
     * @param vaga vaga do executor
     */
    PlugPrefillE3VagaT(SessaoNPULoteT<Coordenador>& sessao,uint32_t vaga) : sessao_(sessao),vaga_(vaga) {}

    /**
     * @copydoc PlugPrefillE3::usa_NPU
     * @param camada índice da camada
     * @return bool decisão estática da receita
     * @llmdoc Repassa: não depende da vaga nem da carga.
     */
    bool usa_NPU(uint32_t camada) const noexcept override {
        return sessao_.coordenador().usa_NPU(camada);
    }

    /**
     * @copydoc PlugPrefillE3::validar_forma
     * @param linhas M real do bloco
     * @param posicao primeira posição absoluta
     * @return void
     * @throws ErroIntegracao vaga sem a requisição NPU aberta; std::invalid_argument do coordenador
     */
    void validar_forma(uint32_t linhas,int64_t posicao) const override {
        sessao_.exigir_dono(vaga_,"validar_forma");
        sessao_.coordenador().validar_forma(linhas,posicao);
    }

    /**
     * @copydoc PlugPrefillE3::iniciar_bloco
     * @param requisicaoVaga contador de requisições do laço da vaga (o coordenador recebe o ordinal global)
     * @param linhas M real previamente validado
     * @param posicao posição absoluta do bloco
     * @return void
     * @throws ErroIntegracao vaga sem a requisição NPU aberta; std::invalid_argument do coordenador
     */
    void iniciar_bloco([[maybe_unused]] uint64_t requisicaoVaga,uint32_t linhas,int64_t posicao) override {
        sessao_.exigir_dono(vaga_,"iniciar_bloco");
        auto& coordenador=sessao_.coordenador();
        coordenador.iniciar_bloco(coordenador.requisicao_atual(),linhas,posicao);
    }

    /**
     * @copydoc PlugPrefillE3::validar_sequencia_M8B
     * @param subblocosCheios sub-blocos de 2048 linhas da chamada M8B
     * @param posicao primeira posição absoluta da chamada
     * @return void
     * @throws ErroIntegracao vaga sem a requisição NPU aberta; std::invalid_argument do coordenador
     */
    void validar_sequencia_M8B(uint32_t subblocosCheios,int64_t posicao) const override {
        sessao_.exigir_dono(vaga_,"validar_sequencia_M8B");
        sessao_.coordenador().validar_sequencia_M8B(subblocosCheios,posicao);
    }

    /**
     * @copydoc PlugPrefillE3::iniciar_chamada_M8B
     * @param requisicaoVaga contador de requisições do laço da vaga (o coordenador recebe o ordinal global)
     * @param subblocosCheios sub-blocos cheios de 2048 linhas da chamada M8B
     * @param posicao primeira posição absoluta da chamada M8B
     * @return void
     * @throws ErroIntegracao vaga sem a requisição NPU aberta; std::invalid_argument do coordenador
     */
    void iniciar_chamada_M8B([[maybe_unused]] uint64_t requisicaoVaga,uint32_t subblocosCheios,
                             int64_t posicao) override {
        sessao_.exigir_dono(vaga_,"iniciar_chamada_M8B");
        auto& coordenador=sessao_.coordenador();
        coordenador.iniciar_chamada_M8B(coordenador.requisicao_atual(),subblocosCheios,posicao);
    }

    /** @return size_t capacidades retidas do coordenador @llmdoc Repassa. */
    size_t capacidades_retidas() const noexcept override { return sessao_.coordenador().capacidades_retidas(); }

    /**
     * @copydoc PlugPrefillE3::executar_densa
     * @param camada índice da camada
     * @param dados descritor F3
     * @param fluxo stream do executor
     * @param aposSubmissao ação HOST opcional entre a submissão e a espera
     * @return void
     * @throws ErroIntegracao vaga sem a requisição NPU aberta; std::exception do coordenador
     */
    void executar_densa(uint32_t camada,const prefill_denso::ParametrosDensos& dados,hipStream_t fluxo,
                        std::function<void()>* aposSubmissao) override {
        sessao_.exigir_dono(vaga_,"executar_densa");
        sessao_.coordenador().executar_densa(camada,dados,fluxo,aposSubmissao);
    }

    /** @copydoc PlugPrefillE3::usa_shared_NPU */
    bool usa_shared_NPU() const noexcept override {
        return sessao_.dono() == std::optional<uint32_t>(vaga_) && sessao_.coordenador().usa_shared_NPU();
    }

    /** @copydoc PlugPrefillE3::usa_moe_roteado_NPU */
    bool usa_moe_roteado_NPU() const noexcept override {
        return sessao_.dono() == std::optional<uint32_t>(vaga_) && sessao_.coordenador().usa_moe_roteado_NPU();
    }

    /** @copydoc PlugPrefillE3::plano_lotes_moe_roteado */
    std::pair<uint32_t,uint32_t> plano_lotes_moe_roteado(uint32_t subblocosCheios,
        bool ehQSA) const noexcept override {
        return sessao_.coordenador().plano_lotes_moe_roteado(subblocosCheios,ehQSA);
    }

    /** @copydoc PlugPrefillE3::mascara_cache_moe_roteado */
    std::array<uint32_t,moe_grande::PALAVRAS_MASCARA_MOE_NPU> mascara_cache_moe_roteado(uint32_t camada) const noexcept override {
        return sessao_.coordenador().mascara_cache_moe_roteado(camada);
    }

    /** @copydoc PlugPrefillE3::enfileirar_preparo_shared_M2048 */
    void enfileirar_preparo_shared_M2048(uint32_t camada,uint32_t k,uint32_t subblocosShared,uint32_t mReal,
        const uint16_t* entradaMoE,hipStream_t fluxo,uint32_t ctasEsperadosMacro = 0u) override {
        sessao_.exigir_dono(vaga_,"enfileirar_preparo_shared_M2048");
        sessao_.coordenador().enfileirar_preparo_shared_M2048(
            camada,k,subblocosShared,mReal,entradaMoE,fluxo,ctasEsperadosMacro);
    }

    /** @copydoc PlugPrefillE3::enfileirar_preparo_moe_camada */
    void enfileirar_preparo_moe_camada(uint32_t camada,uint32_t subblocosCheios,
        const moe_grande::AreasVRAMMoENPU& areas,const uint16_t* entradaMoE,
        const moe_grande::Agrupamento& agrup,hipStream_t fluxo,
        bool ponteEntrePortaEReducao = false,bool urgenteAntesLookahead = true) override {
        sessao_.exigir_dono(vaga_,"enfileirar_preparo_moe_camada");
        sessao_.coordenador().enfileirar_preparo_moe_camada(
            camada,subblocosCheios,areas,entradaMoE,agrup,fluxo,ponteEntrePortaEReducao,urgenteAntesLookahead);
    }

    /** @copydoc PlugPrefillE3::enfileirar_ponte_moe_entre_porta_e_reducao */
    void enfileirar_ponte_moe_entre_porta_e_reducao(uint32_t camada,hipStream_t fluxo) override {
        sessao_.exigir_dono(vaga_,"enfileirar_ponte_moe_entre_porta_e_reducao");
        sessao_.coordenador().enfileirar_ponte_moe_entre_porta_e_reducao(camada,fluxo);
    }

    /** @copydoc PlugPrefillE3::vincular_combinacao_direta_shared_onda */
    void vincular_combinacao_direta_shared_onda(uint32_t camada,uint32_t subsSharedOnda,const float* compartilhado,
        const uint32_t* deslFatiaPorSub,const uint32_t* linhasPorSub,uint32_t ctasMaxPorSub,
        prefill_grande::npu::DescritorCombinacaoDiretaSharedE3* saidaPorSub) override {
        sessao_.exigir_dono(vaga_,"vincular_combinacao_direta_shared_onda");
        sessao_.coordenador().vincular_combinacao_direta_shared_onda(
            camada,subsSharedOnda,compartilhado,deslFatiaPorSub,linhasPorSub,ctasMaxPorSub,saidaPorSub);
    }

    /** @copydoc PlugPrefillE3::registrar_quiescencia_moe_direto */
    void registrar_quiescencia_moe_direto(hipStream_t fluxo) override {
        sessao_.exigir_dono(vaga_,"registrar_quiescencia_moe_direto");
        sessao_.coordenador().registrar_quiescencia_moe_direto(fluxo);
    }

    /** @copydoc PlugPrefillE3::enfileirar_acumulo_moe_camada */
    void enfileirar_acumulo_moe_camada(uint32_t camada,uint32_t tokensTotal,uint32_t tokensSharedNPU,
        const moe_grande::AreasVRAMMoENPU& areas,const float* compartilhado,const uint32_t* aLinhas,
        float* acumulador,uint32_t passoAcumulador,uint32_t* erroMoE,hipStream_t fluxo,
        bool reducaoJaDrenada = false) override {
        sessao_.exigir_dono(vaga_,"enfileirar_acumulo_moe_camada");
        sessao_.coordenador().enfileirar_acumulo_moe_camada(
            camada,tokensTotal,tokensSharedNPU,areas,compartilhado,aLinhas,
            acumulador,passoAcumulador,erroMoE,fluxo,reducaoJaDrenada);
    }

    /** @copydoc PlugPrefillE3::abortar_shared_em_erro */
    void abortar_shared_em_erro() noexcept override {
        if(sessao_.dono()==std::optional<uint32_t>(vaga_))
            sessao_.coordenador().abortar_shared_em_erro();
    }

    /** @copydoc PlugPrefillE3::usa_lookahead_denso_NPU */
    bool usa_lookahead_denso_NPU() const noexcept override {
        return sessao_.dono() == std::optional<uint32_t>(vaga_) && sessao_.coordenador().usa_lookahead_denso_NPU();
    }

    /** @copydoc PlugPrefillE3::slots_lookahead_ativos */
    uint32_t slots_lookahead_ativos() const noexcept override {
        return sessao_.coordenador().slots_lookahead_ativos();
    }

    /** @copydoc PlugPrefillE3::fatias_lookahead_denso_M2048 */
    uint32_t fatias_lookahead_denso_M2048(bool ehQSA,uint32_t k,uint32_t subblocosCheios) const noexcept override {
        return sessao_.coordenador().fatias_lookahead_denso_M2048(ehQSA,k,subblocosCheios);
    }

    /** @copydoc PlugPrefillE3::enfileirar_preparo_lookahead_denso_M2048 */
    void enfileirar_preparo_lookahead_denso_M2048(uint32_t camada,bool ehQSA,uint32_t k,uint32_t subblocosElegiveis,
        uint32_t mReal,const uint16_t* entradaX,uint32_t passoX,hipStream_t fluxo) override {
        sessao_.exigir_dono(vaga_,"enfileirar_preparo_lookahead_denso_M2048");
        sessao_.coordenador().enfileirar_preparo_lookahead_denso_M2048(
            camada,ehQSA,k,subblocosElegiveis,mReal,entradaX,passoX,fluxo);
    }

    /** @copydoc PlugPrefillE3::enfileirar_consumo_lookahead_denso_M2048 */
    void enfileirar_consumo_lookahead_denso_M2048(uint32_t camada,bool ehQSA,uint32_t k,uint32_t subblocosElegiveis,
        uint32_t mReal,const float* escalaInt8,float* saidaProjecao,uint32_t* erroMoE,hipStream_t fluxo,
        const float* escalaAB = nullptr,bool semBarreira = true,
        uint32_t metadeLinhas = 0u,uint8_t etapaMetade = 0u) override {
        sessao_.exigir_dono(vaga_,"enfileirar_consumo_lookahead_denso_M2048");
        sessao_.coordenador().enfileirar_consumo_lookahead_denso_M2048(
            camada,ehQSA,k,subblocosElegiveis,mReal,escalaInt8,saidaProjecao,erroMoE,fluxo,
            escalaAB,semBarreira,metadeLinhas,etapaMetade);
    }

    /** @copydoc PlugPrefillE3::concluir_lote_lookahead_denso_M2048 */
    void concluir_lote_lookahead_denso_M2048(uint32_t subblocosCheios) override {
        sessao_.exigir_dono(vaga_,"concluir_lote_lookahead_denso_M2048");
        sessao_.coordenador().concluir_lote_lookahead_denso_M2048(subblocosCheios);
    }

    /** @copydoc PlugPrefillE3::usa_saida_densa_NPU */
    bool usa_saida_densa_NPU() const noexcept override {
        return sessao_.dono() == std::optional<uint32_t>(vaga_) && sessao_.coordenador().usa_saida_densa_NPU();
    }

    /** @copydoc PlugPrefillE3::usa_hc_baixo_NPU */
    bool usa_hc_baixo_NPU() const noexcept override {
        return sessao_.dono() == std::optional<uint32_t>(vaga_) && sessao_.coordenador().usa_hc_baixo_NPU();
    }

    /** @copydoc PlugPrefillE3::usa_hc_baixo_subblocos_NPU */
    bool usa_hc_baixo_subblocos_NPU(uint32_t subblocos,bool ehOndaQSA = false) const noexcept override {
        return sessao_.dono() == std::optional<uint32_t>(vaga_) &&
               sessao_.coordenador().usa_hc_baixo_subblocos_NPU(subblocos,ehOndaQSA);
    }

    /** @copydoc PlugPrefillE3::max_subblocos_hc_baixo_onda */
    uint32_t max_subblocos_hc_baixo_onda(bool ehOndaQSA) const noexcept override {
        return sessao_.coordenador().max_subblocos_hc_baixo_onda(ehOndaQSA);
    }

    /** @copydoc PlugPrefillE3::enfileirar_preparo_hc_baixo_M2048 */
    uint64_t enfileirar_preparo_hc_baixo_M2048(uint32_t camada,bool ehMoE,uint32_t mReal,
        const uint16_t* normadoX,uint32_t passoX,hipStream_t fluxo) override {
        sessao_.exigir_dono(vaga_,"enfileirar_preparo_hc_baixo_M2048");
        return sessao_.coordenador().enfileirar_preparo_hc_baixo_M2048(camada,ehMoE,mReal,normadoX,passoX,fluxo);
    }

    /** @copydoc PlugPrefillE3::enfileirar_consumo_hc_baixo_M2048 */
    void enfileirar_consumo_hc_baixo_M2048(uint32_t camada,uint32_t mReal,uint64_t seq,const float* escalaBaixo,
        uint16_t* baixoBF16,float* injecaoF32,uint32_t* erroMoE,hipStream_t fluxo,
        bool gravarEvento,bool semBarreira = true) override {
        sessao_.exigir_dono(vaga_,"enfileirar_consumo_hc_baixo_M2048");
        sessao_.coordenador().enfileirar_consumo_hc_baixo_M2048(
            camada,mReal,seq,escalaBaixo,baixoBF16,injecaoF32,erroMoE,fluxo,gravarEvento,semBarreira);
    }

    /** @copydoc PlugPrefillE3::ondas_maximas_cruzamento_M8B */
    uint32_t ondas_maximas_cruzamento_M8B(uint32_t subblocos) const noexcept override {
        return sessao_.coordenador().ondas_maximas_cruzamento_M8B(subblocos);
    }

    /** @copydoc PlugPrefillE3::canais_saida_densa_M2048 */
    uint32_t canais_saida_densa_M2048(bool ehQSA,uint32_t k,uint32_t subblocosElegiveis) const noexcept override {
        return sessao_.coordenador().canais_saida_densa_M2048(ehQSA,k,subblocosElegiveis);
    }

    /** @copydoc PlugPrefillE3::enfileirar_preparo_saida_densa_M2048 */
    void enfileirar_preparo_saida_densa_M2048(uint32_t camada,bool ehQSA,uint32_t k,uint32_t subblocosElegiveis,
        uint32_t mReal,const uint16_t* atencaoX,uint32_t passoX,hipStream_t fluxo,
        uint32_t metadeLinhas = 0u,uint8_t etapaMetade = 0u,bool semBarreira = false) override {
        sessao_.exigir_dono(vaga_,"enfileirar_preparo_saida_densa_M2048");
        sessao_.coordenador().enfileirar_preparo_saida_densa_M2048(
            camada,ehQSA,k,subblocosElegiveis,mReal,atencaoX,passoX,fluxo,
            metadeLinhas,etapaMetade,semBarreira);
    }

    /** @copydoc PlugPrefillE3::enfileirar_consumo_saida_densa_M2048 */
    void enfileirar_consumo_saida_densa_M2048(uint32_t camada,bool ehQSA,uint32_t k,uint32_t subblocosElegiveis,
        uint32_t mReal,const float* escalaInt8,float* saidaF32,uint32_t* erroMoE,hipStream_t fluxo) override {
        sessao_.exigir_dono(vaga_,"enfileirar_consumo_saida_densa_M2048");
        sessao_.coordenador().enfileirar_consumo_saida_densa_M2048(
            camada,ehQSA,k,subblocosElegiveis,mReal,escalaInt8,saidaF32,erroMoE,fluxo);
    }

    /** @copydoc PlugPrefillE3::vincular_consumo_fundido_saida_densa_M2048 */
    prefill_grande::npu::DescritorConsumoFundidoSaidaDensaE3 vincular_consumo_fundido_saida_densa_M2048(
        uint32_t camada,bool ehQSA,uint32_t k,uint32_t subblocosElegiveis,const float* escalaInt8) override {
        sessao_.exigir_dono(vaga_,"vincular_consumo_fundido_saida_densa_M2048");
        return sessao_.coordenador().vincular_consumo_fundido_saida_densa_M2048(
            camada,ehQSA,k,subblocosElegiveis,escalaInt8);
    }

    /** @copydoc PlugPrefillE3::registrar_quiescencia_saida_densa_fundida */
    void registrar_quiescencia_saida_densa_fundida(hipStream_t fluxo) override {
        sessao_.exigir_dono(vaga_,"registrar_quiescencia_saida_densa_fundida");
        sessao_.coordenador().registrar_quiescencia_saida_densa_fundida(fluxo);
    }

private:
    SessaoNPULoteT<Coordenador>& sessao_;
    uint32_t vaga_;
};

}  // namespace megakernel::host_win
