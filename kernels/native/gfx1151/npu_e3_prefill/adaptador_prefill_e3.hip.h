/**
 * Plug concreto da NPU no prefill grande: camadas GDN cedidas (e `shared_expert` opt-in) numa sessão E3 persistente.
 *
 * Responsabilidades:
 * - conferir, antes de alocar e do Engram, que os artefatos E3 exigidos existem e têm a forma do modelo compilado;
 * - manter uma SessaoE3 persistente por serve, com o plano de comandos acrescentado no cabeçalho de cada requisição;
 * - vincular cada bloco ou chamada M8B à próxima posição do plano multi-camada e recusar qualquer outra ordem;
 * - executar a projeção dividida GPU/NPU publicando em `F32_GDN_BLOCADA` e comprovar o consumo antes de avançar;
 * - fechar a sessão ou retê-la com os donos vivos, sem liberar recurso de usuário não comprovado.
 *
 * @package megakernel.gfx1151.NPU.E3.prefill
 * @llmdoc `camadas_.size()` comandos E3 de entrada GDN por sub-bloco cheio de 2048 linhas (em ordem crescente das
 *   camadas cedidas em `prefill_NPU_camadas`). A divisão de canais é a do modelo (`N_FAIXA_GPU_E3` na GPU,
 *   `N_FAIXA_NPU_E3` na NPU). Falha invalida o plug; não há retorno silencioso ao caminho GPU.
 */
#pragma once
#include <cstdio>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "../npu_e3/soma_densa_e3.hip.h"
#include "../dimensoes_modelo.h"
#include "plug_prefill_e3.h"

namespace megakernel::prefill_grande::npu {

namespace e3 = ::cadeia_NPU_E3;

/** @llmdoc Bytes que o host reserva na sessão HIP (mk_alocar) para a palavra de erro E3, alinhados a 256. */
inline constexpr size_t BYTES_RESERVA_E3 = 256;

/**
 * Particiona `subblocosCheios` em macro-chamadas gulosas `{4, 2, 1}` (`8192, 4096, 2048` linhas) e localiza `k`.
 * @param k índice do sub-bloco cheio (`0 .. subblocosCheios - 1`)
 * @param subblocosCheios total de sub-blocos cheios de 2048 linhas (`1..16`)
 * @param idxMacro saída: índice do macro-item na camada (`0 .. slotsAnelShared - 1`)
 * @param inicioSub saída: primeiro sub-bloco pertencente ao macro-item de `k`
 * @param subsDoMacro saída: quantidade de sub-blocos neste macro-item (`1`, `2` ou `4`)
 * @param slotsAnelShared capacidade ativa do anel de macro-slots do `shared_expert`
 * @return void
 * @throws std::invalid_argument `k >= subblocosCheios` ou excesso de macro-slots
 * @llmdoc Para qualquer `subblocosCheios` em `1..16`, a partição gulosa `{4, 2, 1}` gera no máximo `5` macro-slots.
 */
inline void resolver_macro_subbloco_shared_E3(
    uint32_t k, uint32_t subblocosCheios,
    uint32_t& idxMacro, uint32_t& inicioSub, uint32_t& subsDoMacro,
    uint32_t slotsAnelShared = e3::SLOTS_ANEL_SHARED_E3) {
    uint32_t cur = 0u;
    uint32_t mIdx = 0u;
    while (cur < subblocosCheios) {
        const uint32_t rest = subblocosCheios - cur;
        const uint32_t tam = (rest >= 4u) ? 4u : ((rest >= 2u) ? 2u : 1u);
        if (k >= cur && k < cur + tam) {
            if (mIdx >= slotsAnelShared)
                throw std::invalid_argument("shared_expert E3 macro-slots in layer exceed ring capacity");
            idxMacro = mIdx;
            inicioSub = cur;
            subsDoMacro = tam;
            return;
        }
        cur += tam;
        ++mIdx;
    }
    throw std::invalid_argument("shared_expert E3 sub-block index out of subblocosCheios range");
}

/**
 * Confere os artefatos E3 exigidos pela configuração sem tocar dispositivos, para o host recusar antes de alocar e do Engram.
 * @param diretorio pasta dos artefatos `.e3`
 * @param num_camadas quantidade de camadas GDN cedidas à entrada E3
 * @param com_shared verdadeiro quando o pipeline `shared_expert` `GU + DN` está habilitado
 * @param com_lookahead verdadeiro quando o pipeline lookahead denso de `in_proj` está habilitado
 * @param com_saida verdadeiro quando o pipeline zero-drain de `out_proj / o_proj` está habilitado
 * @param com_moe_roti verdadeiro quando os lotes agrupados `moe_G8_*` de especialistas roteados estão habilitados
 * @param com_hc_baixo verdadeiro quando o pipeline zero-drain de `hc_down` (`4 × K=2048, N=1024`) está habilitado
 * @param roti_so_qsa verdadeiro quando `B_pool` de especialistas roteados é montado apenas nas camadas que alimentam janelas QSA
 * @param orc orçamento adaptativo de cache e anéis pela RAM física do host
 * @return size_t bytes totais dos BOs XRT que a montagem vai adquirir
 * @throws std::exception artefato ausente, ilegível, de outra forma ou com `.xclbin` divergente do canônico `_lr_urtp`
 * @llmdoc Lê os metadados e os binários inteiros; `montar()` lê de novo e conserva os bytes então lidos.
 */
inline size_t conferir_artefato_entrada_E3(const std::filesystem::path& diretorio, size_t num_camadas = 1,
                                           bool com_shared = false, bool com_lookahead = false,
                                           bool com_saida = false, bool com_moe_roti = false,
                                           bool com_hc_baixo = false, bool roti_so_qsa = false,
                                           const e3::OrcamentoBOE3& orc = e3::calcular_orcamento_bo_E3()) {
    const bool precisa_urtp = ((com_shared || com_moe_roti) && e3::MODELO_SUPORTA_SHARED_E3) ||
                              (com_saida && e3::MODELO_SUPORTA_SAIDA_DENSA_E3) ||
                              (com_hc_baixo && e3::MODELO_SUPORTA_HC_BAIXO_E3) ||
                              (com_lookahead && (propriedades_modelo::ENTRADAS_MXFP4 || e3::TEM_FATIA3_QSA_SELETIVO_E3));
    const auto nome_ent = precisa_urtp ? e3::nome_metadados_entrada_urtp_E3() : e3::nome_metadados_entrada_E3();
    const auto caminho = diretorio / nome_ent;
    std::error_code erro;
    if (!std::filesystem::is_regular_file(caminho, erro))
        throw std::runtime_error("missing E3 artifacts: " + nome_ent);
    const auto artefato = e3::carregar_artefato_E3(caminho);
    e3::exigir_forma_entrada_E3(artefato.forma);
    size_t total = e3::bytes_BO_E3(artefato.forma, num_camadas);
    if (com_lookahead && e3::MODELO_SUPORTA_LOOKAHEAD_DENSO_E3) {
        if constexpr (propriedades_modelo::ENTRADAS_MXFP4) {
            const auto cam_g3 = diretorio / e3::nome_metadados_lookahead_gdn3_urtp_E3();
            const auto cam_q3 = diretorio / e3::nome_metadados_lookahead_qsa3_urtp_E3();
            if (!std::filesystem::is_regular_file(cam_g3, erro))
                throw std::runtime_error("missing E3 GDN 3rd-slice artifact: " + e3::nome_metadados_lookahead_gdn3_urtp_E3());
            if (!std::filesystem::is_regular_file(cam_q3, erro))
                throw std::runtime_error("missing E3 QSA 3rd-slice artifact: " + e3::nome_metadados_lookahead_qsa3_urtp_E3());
            const auto art_g3 = e3::carregar_artefato_E3(cam_g3);
            const auto art_q3 = e3::carregar_artefato_E3(cam_q3);
            e3::exigir_forma_lookahead_extra_E3(art_g3.forma, e3::N_FATIA3_GDN_MX_E3, e3::nome_metadados_lookahead_gdn3_urtp_E3());
            e3::exigir_forma_lookahead_extra_E3(art_q3.forma, e3::N_FATIA3_QSA_MX_E3, e3::nome_metadados_lookahead_qsa3_urtp_E3());
            if (art_g3.binario != artefato.binario || art_q3.binario != artefato.binario)
                throw std::runtime_error("lookahead extra E3 artifacts do not share the universal _lr_urtp xclbin");
        } else if constexpr (e3::TEM_FATIA3_QSA_SELETIVO_E3) {
            const auto cam_q3 = diretorio / e3::nome_metadados_lookahead_qsa3_urtp_E3();
            if (!std::filesystem::is_regular_file(cam_q3, erro))
                throw std::runtime_error("missing E3 QSA 3rd-slice artifact: " + e3::nome_metadados_lookahead_qsa3_urtp_E3());
            const auto art_q3 = e3::carregar_artefato_E3(cam_q3);
            e3::exigir_forma_lookahead_extra_E3(art_q3.forma, e3::N_FATIA3_QSA_MX_E3, e3::nome_metadados_lookahead_qsa3_urtp_E3());
            if (art_q3.binario != artefato.binario)
                throw std::runtime_error("selective QSA 3rd-slice E3 artifact does not share the universal _lr_urtp xclbin");
        }
        const size_t gdn_compartilhadas =
            (propriedades_modelo::ENTRADAS_MXFP4_SELETIVO && e3::DESL_CANAL_NPU_E3 == 0)
                ? std::min<size_t>(num_camadas ? num_camadas : 1u, size_t(e3::CAMADAS_GDN_MODELO))
                : 0u;
        total += e3::bytes_BO_lookahead_denso_E3(artefato.forma, orc.slots_lookahead, gdn_compartilhadas);
    }
    if (com_saida && e3::MODELO_SUPORTA_SAIDA_DENSA_E3) {
        const auto cam_s_met = diretorio / e3::nome_metadados_saida_metade_urtp_E3();
        const auto cam_s_tot = diretorio / e3::nome_metadados_saida_total_urtp_E3();
        if (!std::filesystem::is_regular_file(cam_s_met, erro))
            throw std::runtime_error("missing E3 output 1024 artifact: " + e3::nome_metadados_saida_metade_urtp_E3());
        if (!std::filesystem::is_regular_file(cam_s_tot, erro))
            throw std::runtime_error("missing E3 output 2048 artifact: " + e3::nome_metadados_saida_total_urtp_E3());
        const auto art_s_met = e3::carregar_artefato_E3(cam_s_met);
        const auto art_s_tot = e3::carregar_artefato_E3(cam_s_tot);
        e3::exigir_forma_saida_E3(art_s_met.forma, e3::N_SAIDA_METADE_E3, e3::nome_metadados_saida_metade_urtp_E3());
        e3::exigir_forma_saida_E3(art_s_tot.forma, e3::N_SAIDA_TOTAL_E3, e3::nome_metadados_saida_total_urtp_E3());
        if (art_s_met.binario != artefato.binario || art_s_tot.binario != artefato.binario)
            throw std::runtime_error("output E3 artifacts do not share the universal RTP xclbin");
        total += e3::bytes_BO_saida_densa_E3(art_s_tot.forma, orc.slots_saida);
    }
    if (com_shared && e3::MODELO_SUPORTA_SHARED_E3) {
        static constexpr int MS_SH[3] = {2048, 4096, 8192};
        for (const int m_sh : MS_SH) {
            const auto n_gu = e3::nome_metadados_densa_lr_urtp_E3(m_sh, e3::K_SHARED_GU_E3, e3::N_SHARED_GU_E3);
            const auto n_dn = e3::nome_metadados_densa_lr_urtp_E3(m_sh, e3::K_SHARED_DN_E3, e3::N_SHARED_DN_E3);
            if (!std::filesystem::is_regular_file(diretorio / n_gu, erro))
                throw std::runtime_error("missing E3 shared_expert GU artifact: " + n_gu);
            if (!std::filesystem::is_regular_file(diretorio / n_dn, erro))
                throw std::runtime_error("missing E3 shared_expert DN artifact: " + n_dn);
            const auto a_gu = e3::carregar_artefato_E3(diretorio / n_gu);
            const auto a_dn = e3::carregar_artefato_E3(diretorio / n_dn);
            e3::exigir_forma_moe_E3(a_gu.forma, m_sh, e3::K_SHARED_GU_E3, e3::N_SHARED_GU_E3, n_gu);
            e3::exigir_forma_moe_E3(a_dn.forma, m_sh, e3::K_SHARED_DN_E3, e3::N_SHARED_DN_E3, n_dn);
            if (a_gu.binario != artefato.binario || a_dn.binario != artefato.binario)
                throw std::runtime_error("shared_expert E3 GU/DN artifacts do not share the universal _lr_urtp xclbin");
        }
    }
    if (com_moe_roti && e3::MODELO_SUPORTA_SHARED_E3) {
        static constexpr int MS_RT[2] = {256, 512};
        for (const int m_rt : MS_RT) {
            if (m_rt > int(orc.m_max_roti)) continue;
            const auto n_gu = e3::nome_metadados_moe_lr_urtp_E3(m_rt, e3::K_SHARED_GU_E3, e3::N_SHARED_GU_E3);
            const auto n_dn = e3::nome_metadados_moe_lr_urtp_E3(m_rt, e3::K_SHARED_DN_E3, e3::N_SHARED_DN_E3);
            if (!std::filesystem::is_regular_file(diretorio / n_gu, erro))
                throw std::runtime_error("missing E3 routed MoE GU artifact: " + n_gu);
            if (!std::filesystem::is_regular_file(diretorio / n_dn, erro))
                throw std::runtime_error("missing E3 routed MoE DN artifact: " + n_dn);
            const auto a_gu = e3::carregar_artefato_E3(diretorio / n_gu);
            const auto a_dn = e3::carregar_artefato_E3(diretorio / n_dn);
            e3::exigir_forma_moe_E3(a_gu.forma, m_rt, e3::K_SHARED_GU_E3, e3::N_SHARED_GU_E3, n_gu);
            e3::exigir_forma_moe_E3(a_dn.forma, m_rt, e3::K_SHARED_DN_E3, e3::N_SHARED_DN_E3, n_dn);
            if (a_gu.binario != artefato.binario || a_dn.binario != artefato.binario)
                throw std::runtime_error("routed MoE E3 GU/DN artifacts do not share the universal _lr_urtp xclbin");
        }
    }
    if ((com_shared || com_moe_roti) && e3::MODELO_SUPORTA_SHARED_E3) {
        total += e3::bytes_BO_moe_E3(size_t(dimensoes_modelo::CAMADAS), com_shared, com_moe_roti, roti_so_qsa, orc);
    }
    if (com_hc_baixo && e3::MODELO_SUPORTA_HC_BAIXO_E3) {
        const auto cam_hc = diretorio / e3::nome_metadados_saida_metade_urtp_E3();
        if (!std::filesystem::is_regular_file(cam_hc, erro))
            throw std::runtime_error("missing E3 HC_baixo 1024 artifact: " + e3::nome_metadados_saida_metade_urtp_E3());
        const auto art_hc = e3::carregar_artefato_E3(cam_hc);
        e3::exigir_forma_saida_E3(art_hc.forma, e3::N_FISICO_HC_BAIXO_E3, e3::nome_metadados_saida_metade_urtp_E3());
        if (art_hc.binario != artefato.binario)
            throw std::runtime_error("HC_baixo E3 artifact does not share the universal _lr_urtp xclbin");
        total += e3::bytes_BO_hc_baixo_E3(art_hc.forma);
    }
    return total;
}

/**
 * Converte o estado do owner em texto de diagnóstico.
 * @param estado estado lógico E3
 * @return const char* nome estável
 * @llmdoc Só para mensagens; não decide liberação.
 */
inline const char* nome_estado_E3(e3::EstadoOperacaoE3 estado) noexcept {
    using E = e3::EstadoOperacaoE3;
    switch (estado) {
        case E::VAZIO: return "VAZIO"; case E::MONTAGEM: return "MONTAGEM";
        case E::PREPARO_GPU: return "PREPARO_GPU"; case E::PUBLICACAO_XRT: return "PUBLICACAO_XRT";
        case E::SUBMETENDO: return "SUBMETENDO"; case E::NPU_EM_VOO: return "NPU_EM_VOO";
        case E::PUBLICACAO_C: return "PUBLICACAO_C"; case E::CONSUMO_GPU: return "CONSUMO_GPU";
        case E::QUIESCENTE: return "QUIESCENTE"; case E::QUIESCENTE_COM_FALHA: return "QUIESCENTE_COM_FALHA";
        case E::INDETERMINADO: return "INDETERMINADO"; case E::LIBERANDO: return "LIBERANDO";
        case E::FALHA_LIBERACAO: return "FALHA_LIBERACAO";
    }
    return "DESCONHECIDO";
}

/**
 * Lança runtime_error aninhando a causa original da sessão, quando houver.
 * @param mensagem contexto do adaptador
 * @param causa primeira falha capturada pela sessão
 * @return não retorna
 * @throws std::runtime_error sempre, com std::nested_exception quando há causa
 * @llmdoc Preserva a exceção original para o CicloPrefill::erroOriginal.
 */
[[noreturn]] inline void lancar_com_causa_E3(const std::string& mensagem, std::exception_ptr causa) {
    if (causa) {
        try { std::rethrow_exception(causa); }
        catch (...) { std::throw_with_nested(std::runtime_error(mensagem)); }
    }
    throw std::runtime_error(mensagem);
}

/**
 * Plug concreto: uma SessaoE3 persistente por sessão de prefill, com trabalhador dedicado.
 * @llmdoc Serial, chamado só pelo fio despachante do executor. Construir → montar() antes do Engram → operações →
 *   encerrar() (ou destrutor). Falha comum: drenar() se INDETERMINADO não fatal, depois encerrar_sessao_E3; o plug fica
 *   inválido. INDETERMINADO fatal, dreno sem prova ou fechamento não DESTRUIDA: sessão retida (nunca destruída aqui),
 *   leases seguram o dono das alocações.
 */
class CoordenadorPrefillE3 final : public PlugPrefillE3 {
    std::vector<e3::DonoAlocacaoE3> alocacoes_;
    std::vector<e3::EntradaCamadaBMontagemE3> camadas_;
    std::array<int32_t, dimensoes_modelo::CAMADAS> slotPorCamada_{};
    unsigned* erroE3_ = nullptr;
    e3::SessaoE3* sessao_ = nullptr;
    bool montada_ = false;
    bool invalida_ = false;
    bool retida_ = false;
    uint32_t blocosConcluidos_ = 0;          ///< blocos M2048 concluídos na sessão
    uint32_t comandosConcluidos_ = 0;        ///< comandos E3 concluídos na sessão (= identidade_comando da SessaoE3)
    uint32_t blocosLoteAtual_ = 0;           ///< blocos M2048 vinculados na chamada/bloco corrente
    uint32_t comandosLoteFeitos_ = 0;        ///< comandos E3 já executados no lote vinculado corrente
    uint32_t comandosVinculados_ = 0;        ///< comandos E3 pendentes no vínculo atual
    uint32_t requisicaoAtual_ = 0;           ///< ordinal da requisição, avançado só no fim
    uint32_t inicioRequisicao_ = 0;          ///< blocosConcluidos_ no começo da requisição atual
    uint32_t inicioComandosRequisicao_ = 0;  ///< comandosConcluidos_ no começo da requisição atual
    std::optional<e3::TerminoSessaoE3> ultimoTermino_;  ///< diagnóstico copiado antes de esvaziar a capacidade
    std::shared_ptr<e3::AdmissaoNormalEntradaE3> admissaoSessao_;  ///< capacidade ampliável por requisição
    std::optional<uint32_t> prefixoSessao_;  ///< blocos M2048 da requisição aberta na sessão (0 = só GPU)
    uint32_t baseSessao_ = 0;  ///< posição do primeiro bloco NPU da requisição aberta (prefixo reaproveitado)
    uint64_t proximoSeqLookahead_ = 0;       ///< contador monotônico de sub-blocos do lookahead denso na sessão
    std::array<std::array<uint64_t, e3::SLOTS_ANEL_LOOKAHEAD_DENSO_E3>, dimensoes_modelo::CAMADAS>
        seqLookaheadPorCamadaSub_{};         ///< `seq` por `(camada, k)` no pipeline multi-onda
    std::array<uint32_t, dimensoes_modelo::CAMADAS> preparadosPorCamadaLookahead_{}; ///< sub-blocos preparados por camada
    std::array<uint32_t, dimensoes_modelo::CAMADAS> consumidosPorCamadaLookahead_{}; ///< sub-blocos consumidos por camada
    uint32_t camadasConcluidasLoteLookahead_ = 0; ///< camadas concluídas na chamada M8B/M2048 atual
    uint64_t proximoSeqSaida_ = 0;           ///< contador monotônico de sub-blocos cedidos em `out_proj / o_proj`
    std::array<std::array<uint64_t, e3::SLOTS_ANEL_SAIDA_DENSA_E3>, dimensoes_modelo::CAMADAS>
        seqSaidaPorCamadaSub_{};             ///< `seq` por `(camada, k)` em `out_proj / o_proj`
    uint64_t proximoSeqHCBaixo_ = 0;         ///< contador monotônico de misturadores `hc_down` cedidos à NPU
    uint64_t proximoSeqShared_ = 0;  ///< contador monotônico de macro-itens `shared_expert` na sessão
    uint64_t seqBaseCamadaShared_ = 0;  ///< `seq` do primeiro macro-item preparado na camada atual
    uint32_t preparadosSubShared_ = 0;  ///< sub-blocos de 2048 preparados na camada atual
    uint32_t numMacrosCamadaShared_ = 0;  ///< quantidade de macro-itens `{2048,4096,8192}` na camada atual
    int32_t camadaPreparoShared_ = -1;  ///< camada com preparo `shared_expert` aberto (`-1` = nenhuma)
    std::array<e3::ItemFilaSharedE3, e3::SLOTS_ANEL_SHARED_E3> macrosCamadaShared_{};  ///< macro-itens preparados na camada
    uint64_t proximoSeqRoTi_ = 0;  ///< contador monotônico de lotes agrupados `moe_G8_*` na sessão
    uint64_t seqBaseCamadaRoTi_ = 0;  ///< `seq` do primeiro lote roteado na camada atual
    uint32_t numLotesCamadaRoTi_ = 0;  ///< quantidade de lotes roteados submetidos na camada atual
    uint32_t mTileCamadaRoTi_ = 256;   ///< altura `M_tile` (`256` ou `512`) dos lotes roteados da camada atual
    int32_t camadaMoEAberta_ = -1;  ///< camada com fase MoE submetida aguardando `enfileirar_acumulo_moe_camada`
    bool guMoESubmetido_ = false;  ///< verdadeiro quando `MOE_GU` da onda corrente já entrou em `fila_moe_urgente_`
    bool ponteMoEEntrePortaEReducao_ = false;  ///< verdadeiro quando `ponte_swiglu` roda entre `porta` e `reducao`
    e3::ItemFilaMoECamadaE3 itemMoEAberto_{};  ///< descritor corrente da fase MoE submetida
    uint32_t wgpsDispositivo_ = 20u;  ///< WGPs ativos da GPU HIP (`< 20` desativa `hipExtAnyOrderLaunch` em consumidores spin)
    bool modoEco_ = false;            ///< verdadeiro quando `lotesMoERoti == -2` (`--eco-mode`, pula `xrt-smi --pmode turbo`)

    /**
     * Despacha `SessaoE3::lancar_consumo_saida_densa_M2048`, propagando `semBarreira` quando a assinatura de `SessaoE3`
     * aceita o 9º parâmetro booleano.
     *
     * @tparam SessaoT tipo da sessão E3 (`e3::SessaoE3`)
     * @param sessao instância ativa da sessão E3
     * @param camada índice da camada (`0 .. CAMADAS-1`)
     * @param canais canais cedidos à NPU (`1024` ou `OCULTO`)
     * @param mReal linhas reais do sub-bloco (`768..2048`)
     * @param seq número de sequência preparado no anel
     * @param escalaInt8 escalas FP32 por canal
     * @param saidaF32 destino FP32 da projeção de saída
     * @param erroMoE palavra de erro coerente na GPU
     * @param fluxo stream HIP do prefill
     * @param semBarreira `true` somente com `>= 20` WGPs; `false` força barreira AQL para evitar spin-wait com deadlock
     * @return void
     * @llmdoc Compatível em compilação tanto com `SessaoE3::lancar_consumo_saida_densa_M2048` de 9 argumentos quanto de 8.
     */
    template <typename SessaoT>
    static void despachar_consumo_saida_densa_M2048(
        SessaoT& sessao, uint32_t camada, uint32_t canais, uint32_t mReal, uint64_t seq,
        const float* escalaInt8, float* saidaF32, uint32_t* erroMoE, hipStream_t fluxo,
        bool semBarreira) {
        if constexpr (requires {
            sessao.lancar_consumo_saida_densa_M2048(
                camada, canais, mReal, seq, escalaInt8, saidaF32, erroMoE, fluxo, semBarreira);
        }) {
            sessao.lancar_consumo_saida_densa_M2048(
                camada, canais, mReal, seq, escalaInt8, saidaF32, erroMoE, fluxo, semBarreira);
        } else {
            sessao.lancar_consumo_saida_densa_M2048(
                camada, canais, mReal, seq, escalaInt8, saidaF32, erroMoE, fluxo);
        }
    }

    /** Fecha o trabalhador e a sessão; marca retenção se não destruir.
     * @return void
     * @llmdoc noexcept: encerrar_sessao_E3 só lança com ponteiro nulo (excluído). */
    void fechar_sessao() noexcept {
        invalida_ = true;
        for (auto& s : seqLookaheadPorCamadaSub_) s.fill(0ull);
        preparadosPorCamadaLookahead_.fill(0u);
        consumidosPorCamadaLookahead_.fill(0u);
        camadasConcluidasLoteLookahead_ = 0u;
        for (auto& s : seqSaidaPorCamadaSub_) s.fill(0ull);
        preparadosSubShared_ = 0u;
        numMacrosCamadaShared_ = 0u;
        camadaPreparoShared_ = -1;
        numLotesCamadaRoTi_ = 0u;
        camadaMoEAberta_ = -1;
        guMoESubmetido_ = false;
        ponteMoEEntrePortaEReducao_ = false;
        itemMoEAberto_ = {};
        if (!sessao_) return;
        if (sessao_->tem_lookahead_denso() || sessao_->tem_saida_densa() || sessao_->tem_hc_baixo())
            sessao_->abortar_e_aguardar_lookahead_denso();
        if (sessao_->tem_shared_expert() || sessao_->tem_moe_roteado()) sessao_->abortar_e_aguardar_shared();
        if (!sessao_->encerrar_trabalhador()) { reter(); return; }
        try {
            ultimoTermino_ = e3::encerrar_sessao_E3(sessao_);
            if (ultimoTermino_->desfecho != e3::DesfechoFechamentoE3::DESTRUIDA) reter();
        } catch (...) {
            reter();
        }
    }

    /** Transfere a sessão que não terminou ao dono persistente do HOST (RegistroRetencaoE3).
     * @return void
     * @llmdoc O registro (nunca destruído) passa a possuí-la. Se a transferência for recusada (trabalhador com operação
     *   não aguardada), sessao_ continua no plug, que nunca a destrói. Retenção não é sucesso. */
    void reter() noexcept {
        retida_ = true;
        if (!sessao_) return;
        try { e3::registro_retencao_E3().reter(sessao_); }
        catch (...) { /* sessao_ fica no plug; o destrutor tenta de novo e nunca a solta */ }
    }

    /** Trata um estado não QUIESCENTE de operação ou montagem e lança.
     * @param estado estado devolvido pela sessão
     * @param contexto rótulo da operação
     * @return não retorna
     * @throws std::runtime_error sempre, aninhando obter_resultado().falha
     * @llmdoc INDETERMINADO não fatal → um drenar() explícito; QUIESCENTE_COM_FALHA → fechar. INDETERMINADO fatal ou que
     *   segue INDETERMINADO → reter. A operação não é repetida. */
    [[noreturn]] void falhar(e3::EstadoOperacaoE3 estado, const std::string& contexto) {
        invalida_ = true;
        const bool fatal = sessao_->obter_falha_fatal();
        if (estado == e3::EstadoOperacaoE3::INDETERMINADO && !fatal) estado = sessao_->drenar();
        const e3::ResultadoOperacaoE3 resultado = sessao_->obter_resultado();
        if (estado == e3::EstadoOperacaoE3::QUIESCENTE_COM_FALHA) fechar_sessao();
        else reter();
        lancar_com_causa_E3(contexto + " state " + nome_estado_E3(estado) + (fatal ? " (fatal)" : "") +
                            (retida_ ? ": E3 session retained, arena and weights cannot be released" : ": E3 session closed"),
                            resultado.falha);
    }

    /** Confere que os próximos blocos são os seguintes do plano da requisição aberta.
     * @param blocos blocos de 2048 linhas a vincular
     * @param posicao primeira posição absoluta
     * @return void
     * @throws std::invalid_argument requisição fechada, vínculo pendente, posição ou total fora do plano
     * @llmdoc Só metadados. A posição conta a partir da base da requisição. */
    void exigir_proximos(uint32_t blocos, int64_t posicao) const {
        if (!prefixoSessao_) throw std::invalid_argument("E3 input without an open request in the session");
        const uint32_t feitos = blocosConcluidos_ - inicioRequisicao_;
        if (invalida_ || retida_ || comandosVinculados_ || !blocos || blocos > *prefixoSessao_ - feitos ||
            posicao != int64_t(baseSessao_) + int64_t(feitos) * e3::LINHAS_BLOCO_E3)
            throw std::invalid_argument("E3 input outside the next position of the finite M2048 plan");
    }

    /** Vincula os próximos blocos à requisição aberta.
     * @param requisicao ordinal da requisição
     * @param blocos blocos de 2048 linhas
     * @param posicao primeira posição absoluta
     * @return void
     * @throws std::invalid_argument identidade ou sequência não admitida
     * @llmdoc Cada bloco executa `camadas_.size()` comandos E3 na ordem crescente das camadas cedidas. */
    void vincular(uint64_t requisicao, uint32_t blocos, int64_t posicao) {
        exigir_proximos(blocos, posicao);
        if (requisicao != requisicaoAtual_)
            throw std::invalid_argument("E3 input outside the expected request identity");
        blocosLoteAtual_ = blocos;
        comandosLoteFeitos_ = 0;
        comandosVinculados_ = blocos * uint32_t(camadas_.size());
    }

    /** Diz se a sessão aceita abrir, cancelar ou concluir a requisição dada.
     * @param requisicao ordinal da requisição
     * @return bool sessão montada e válida, sem vínculo pendente, no ordinal atual
     * @llmdoc Só leitura. */
    bool entre_blocos(uint64_t requisicao) const noexcept {
        return sessao_ && montada_ && !invalida_ && !retida_ && !comandosVinculados_ && requisicao == requisicaoAtual_;
    }

    /**
     * Indica se o sub-bloco `k` (`0 .. subblocosElegiveis - 1`) encerra o laço corrente de despacho lógico GPU→NPU
     * (`cruzamentoTresOndas`, `cruzamentoDuasOndas` ou janela `slots_lookahead_ativos()`), momento exato em que um
     * único `enviar_fluxo_sem_espera(fluxo)` submete ao WDDM todos os kernels `preparar_*` acumulados na onda.
     *
     * @param k índice do sub-bloco preparado na camada (`0 .. subblocosElegiveis - 1`)
     * @param subblocosElegiveis quantidade total de sub-blocos elegíveis na chamada M8B
     * @return bool verdadeiro exclusivamente no último sub-bloco do despacho lógico corrente
     * @llmdoc Evita retenção user-space do PAL Windows (`HAGS = OFF`) em todas as camadas `0 .. CAMADAS - 1` sem
     *   emitir `hipStreamQuery` nos sub-blocos intermediários de uma mesma onda.
     */
    bool fim_despacho_subbloco_npu(uint32_t k, uint32_t subblocosElegiveis) const noexcept {
        if (k + 1u >= subblocosElegiveis) return true;
        const uint32_t ondas = ondas_maximas_cruzamento_M8B(subblocosElegiveis);
        if (usa_lookahead_denso_NPU() && usa_saida_densa_NPU() && ondas >= 2u && subblocosElegiveis >= 2u) {
            if (ondas >= 3u && subblocosElegiveis >= 3u) {
                const uint32_t nOndas = std::min<uint32_t>(subblocosElegiveis, ondas);
                const uint32_t qBase = subblocosElegiveis / nOndas;
                const uint32_t rem = subblocosElegiveis % nOndas;
                uint32_t cur = 0u;
                for (uint32_t w = 0u; w < nOndas; ++w) {
                    cur += qBase + (w < rem ? 1u : 0u);
                    if (k + 1u == cur) return true;
                }
                return false;
            }
            const uint32_t corte = subblocosElegiveis / 2u;
            return (k + 1u == corte);
        }
        const uint32_t passoJanela = std::max<uint32_t>(1u, slots_lookahead_ativos());
        return ((k + 1u) % passoJanela) == 0u;
    }

public:
    /**
     * Cria o plug multi-camada e a capacidade da sessão E3, sem montar.
     * @param diretorio pasta dos artefatos .e3
     * @param camadas descritores de pesos das camadas GDN cedidas em ordem crescente, já na GPU
     * @param alocacoes donos fortes da arena, da reserva E3 e dos bancos de pesos
     * @param reserva início da reserva E3 do host (BYTES_RESERVA_E3), alinhado a 256
     * @throws std::exception artefato, camadas, alocações ou reserva inválidos
     */
    CoordenadorPrefillE3(const std::filesystem::path& diretorio,
                         std::vector<e3::EntradaCamadaBMontagemE3> camadas,
                         std::vector<e3::DonoAlocacaoE3> alocacoes, void* reserva,
                         std::vector<e3::EntradaCamadaSharedMontagemE3> camadasShared = {},
                         e3::ModoLookaheadDensoE3 modoLookahead = e3::ModoLookaheadDensoE3::DESLIGADO,
                         std::vector<e3::EntradaCamadaLookaheadDensoMontagemE3> camadasLookahead = {},
                         e3::ModoSaidaDensaE3 modoSaida = e3::ModoSaidaDensaE3::DESLIGADO,
                         std::vector<e3::EntradaCamadaSaidaDensaMontagemE3> camadasSaida = {},
                         bool habilitarShared = false,
                         int32_t lotesMoERoti = 0,
                         std::vector<e3::EntradaCamadaHCBaixoMontagemE3> camadasHCBaixo = {},
                         bool habilitarHCBaixo = false)
        : alocacoes_(std::move(alocacoes)), camadas_(std::move(camadas)), erroE3_(static_cast<unsigned*>(reserva)) {
        slotPorCamada_.fill(-1);
        if (camadas_.empty() || camadas_.size() > e3::CAMADAS_GDN_MODELO)
            throw std::invalid_argument("invalid list of ceded GDN layers for E3 session");
        for (size_t s = 0; s < camadas_.size(); ++s) {
            const uint32_t c = camadas_[s].camada;
            if (c >= dimensoes_modelo::CAMADAS || ((c + 1u) % dimensoes_modelo::INTERVALO_ATENCAO == 0u) ||
                !camadas_[s].peso_int8 || (s > 0 && c <= camadas_[s - 1].camada))
                throw std::invalid_argument("ceded E3 layer out of range, non-GDN, unsorted or missing INT8 weights");
            slotPorCamada_[c] = int32_t(s);
        }
        const bool comSharedEfetivo = !camadasShared.empty() && habilitarShared;
        const bool comMoERoTiEfetivo = !camadasShared.empty() && (lotesMoERoti != 0);
        const bool comLookahead = (modoLookahead != e3::ModoLookaheadDensoE3::DESLIGADO && !camadasLookahead.empty());
        const bool comSaida = (modoSaida != e3::ModoSaidaDensaE3::DESLIGADO && !camadasSaida.empty());
        const bool comHCBaixoEfetivo = comLookahead && comSaida && !camadasHCBaixo.empty() && habilitarHCBaixo;
        const auto orc = e3::calcular_orcamento_bo_E3();
        wgpsDispositivo_ = orc.wgps_dispositivo;
        modoEco_ = (lotesMoERoti == -2);
        const bool rotiSoQSA = e3::usar_roti_so_qsa_padrao_E3(lotesMoERoti);
        (void)conferir_artefato_entrada_E3(
            diretorio, camadas_.size(), comSharedEfetivo, comLookahead, comSaida, comMoERoTiEfetivo,
            comHCBaixoEfetivo, rotiSoQSA, orc);
        if (!reserva || reinterpret_cast<uintptr_t>(reserva) % 256)
            throw std::invalid_argument("host E3 reservation missing or misaligned");
        (void)e3::arrendar_regiao_E3(alocacoes_, reserva, BYTES_RESERVA_E3);
        admissaoSessao_.reset(new e3::AdmissaoNormalEntradaE3(alocacoes_));
        sessao_ = e3::SessaoE3::criar(diretorio, camadas_, admissaoSessao_, std::move(camadasShared),
                                      modoLookahead, std::move(camadasLookahead),
                                      modoSaida, std::move(camadasSaida),
                                      comSharedEfetivo, comMoERoTiEfetivo ? lotesMoERoti : 0,
                                      std::move(camadasHCBaixo), comHCBaixoEfetivo);
    }

    /** Compatibilidade para criação com apenas a camada 0. */
    CoordenadorPrefillE3(const std::filesystem::path& diretorio, const int8_t* peso,
                         std::vector<e3::DonoAlocacaoE3> alocacoes, void* reserva)
        : CoordenadorPrefillE3(diretorio, std::vector<e3::EntradaCamadaBMontagemE3>{{0u, peso, nullptr}},
                               std::move(alocacoes), reserva) {}

    CoordenadorPrefillE3(const CoordenadorPrefillE3&) = delete;
    CoordenadorPrefillE3& operator=(const CoordenadorPrefillE3&) = delete;

    /**
     * Monta a sessão uma vez e inicia o trabalhador dedicado.
     * @return void
     * @throws std::runtime_error montagem falhou (sessão fechada ou retida)
     * @throws std::exception falha ao iniciar o trabalhador
     * @llmdoc Chamado pelo host antes do Engram: device, xclbin, contexto, instruções, BOs e o preparo de B.
     */
    void montar() {
        if (!sessao_ || montada_ || invalida_) throw std::logic_error("E3 assembly repeated or without session");
        e3::EscopoModoEcoEnergiaE3 guardaEco(modoEco_);
        const auto estado = sessao_->montar();
        if (estado != e3::EstadoOperacaoE3::QUIESCENTE) falhar(estado, "E3 assembly");
        wgpsDispositivo_ = sessao_->orcamento_bo().wgps_dispositivo;
        sessao_->iniciar_trabalhador();
        montada_ = true;
    }

    /**
     * Fecha trabalhador e sessão no fim do serve.
     * @return bool true quando a sessão foi destruída (ou nunca existiu)
     * @llmdoc false = sessão retida (no RegistroRetencaoE3 do HOST ou, se a transferência foi recusada, no plug); os
     *   leases seguram h.dono.
     */
    bool encerrar() noexcept {
        if (sessao_ && !retida_) fechar_sessao();
        return !sessao_ && !retida_;
    }

    /** Fecha a sessão normal; a que não termina vai ao registro persistente do HOST.
     * @return void
     * @llmdoc Nunca descarta retenção: encerrar() → se sobrar sessão, reter(). */
    ~CoordenadorPrefillE3() override {
        if (!encerrar() && sessao_) reter();
    }

    /** @copydoc PlugPrefillE3::usa_NPU
     * @param camada índice da camada
     * @return bool verdadeiro nas camadas GDN cedidas pela receita */
    bool usa_NPU(uint32_t camada) const noexcept override {
        return camada < dimensoes_modelo::CAMADAS && slotPorCamada_[camada] >= 0;
    }

    /** @copydoc PlugPrefillE3::validar_forma
     * @param linhas M real do bloco
     * @param posicao primeira posição absoluta
     * @return void
     * @throws std::invalid_argument bloco fora do plano finito ou M diferente de 2048
     * @llmdoc Chamado antes da abertura e da zeragem no HOST. */
    void validar_forma(uint32_t linhas, int64_t posicao) const override {
        if (linhas != uint32_t(e3::LINHAS_BLOCO_E3))
            throw std::invalid_argument("E3 GDN input requires a full M2048 block");
        exigir_proximos(1, posicao);
    }

    /** @copydoc PlugPrefillE3::validar_sequencia_M8B
     * @param subblocosCheios sub-blocos de 2048 linhas
     * @param posicao primeira posição absoluta
     * @return void
     * @throws std::invalid_argument sequência fora do plano
     * @llmdoc Só metadados. */
    void validar_sequencia_M8B(uint32_t subblocosCheios, int64_t posicao) const override {
        exigir_proximos(subblocosCheios, posicao);
    }

    /** @copydoc PlugPrefillE3::iniciar_bloco
     * @param requisicao ordinal da requisição
     * @param linhas M real do bloco
     * @param posicao posição absoluta
     * @return void
     * @throws std::invalid_argument identidade, forma ou sequência não admitida
     * @llmdoc Vincula um bloco. */
    void iniciar_bloco(uint64_t requisicao, uint32_t linhas, int64_t posicao) override {
        validar_forma(linhas, posicao);
        vincular(requisicao, 1, posicao);
    }

    /** @copydoc PlugPrefillE3::iniciar_chamada_M8B
     * @param requisicao ordinal da requisição
     * @param subblocosCheios sub-blocos de 2048 linhas
     * @param posicao primeira posição absoluta
     * @return void
     * @throws std::invalid_argument identidade ou sequência não admitida
     * @llmdoc Vincula todos os sub-blocos cheios da chamada. */
    void iniciar_chamada_M8B(uint64_t requisicao, uint32_t subblocosCheios, int64_t posicao) override {
        vincular(requisicao, subblocosCheios, posicao);
    }

    /** Ordinal da requisição atual. @return uint64_t @llmdoc Avança em concluir_requisicao_sessao. */
    uint64_t requisicao_atual() const noexcept { return requisicaoAtual_; }

    /**
     * Abre uma requisição e acrescenta os blocos dela à capacidade.
     * @param requisicao ordinal esperado
     * @param tokensPrompt fim do prefixo que a NPU pode receber
     * @param base prefixo reaproveitado, múltiplo de 16 abaixo do fim
     * @return void
     * @throws std::logic_error fora de ordem ou com plano pendente
     * @throws std::invalid_argument prompt vazio ou base inválida
     * @llmdoc Os blocos de 2048 são contados da base. Prompt com menos de 2048 tokens novos abre com prefixo zero: tudo na GPU.
     */
    void abrir_requisicao_sessao(uint64_t requisicao, uint32_t tokensPrompt, uint32_t base) {
        if (!entre_blocos(requisicao) || prefixoSessao_ || blocosConcluidos_ != inicioRequisicao_ ||
            comandosConcluidos_ != inicioComandosRequisicao_ ||
            comandosConcluidos_ != admissaoSessao_->obter_comandos_previstos())
            throw std::logic_error("E3 request opening outside the open session or with a pending plan");
        constexpr uint32_t LINHAS = uint32_t(e3::LINHAS_BLOCO_E3);
        if (!tokensPrompt) throw std::invalid_argument("E3 session request without prompt");
        if (base % 16 || base >= tokensPrompt)
            throw std::invalid_argument("E3 session request base not a multiple of 16 below the prompt");
        const uint32_t prefixo = (tokensPrompt - base) / LINHAS;
        if (prefixo > e3::BLOCOS_ENTRADA_E3_MAX)
            throw std::invalid_argument("E3 session request exceeds " + std::to_string(e3::BLOCOS_ENTRADA_E3_MAX) +
                                        " M2048 blocks");
        if (prefixo) admissaoSessao_->ampliar_sessao(prefixo * uint32_t(camadas_.size()));
        prefixoSessao_ = prefixo;
        baseSessao_ = base;
    }

    /**
     * Desfaz a abertura de uma requisição sem nenhum bloco executado.
     * @param requisicao ordinal da requisição aberta
     * @return void
     * @throws std::logic_error bloco vinculado ou comando já submetido
     * @llmdoc Devolve à capacidade os comandos do cabeçalho; o ordinal não avança.
     */
    void cancelar_requisicao_sessao(uint64_t requisicao) {
        if (!entre_blocos(requisicao) || !prefixoSessao_ || blocosConcluidos_ != inicioRequisicao_ ||
            comandosConcluidos_ != inicioComandosRequisicao_ ||
            sessao_->obter_resultado().identidade_comando != comandosConcluidos_)
            throw std::logic_error("E3 cancellation of a session request with a started block or submitted command");
        if (*prefixoSessao_) admissaoSessao_->recolher_sessao(*prefixoSessao_ * uint32_t(camadas_.size()));
        prefixoSessao_.reset();
        baseSessao_ = 0;
    }

    /**
     * Conclui a requisição aberta depois de comprovar o consumo do prefixo inteiro.
     * @param requisicao ordinal da requisição aberta
     * @return void
     * @throws std::logic_error prefixo não consumido ou sem quiescência comprovada
     * @llmdoc Publica `RESULTADO NPU REQUISICAO` e avança o ordinal.
     */
    void concluir_requisicao_sessao(uint64_t requisicao) {
        if (!entre_blocos(requisicao) || !prefixoSessao_)
            throw std::logic_error("E3 end outside the session's open request");
        const uint32_t comandosReq = (*prefixoSessao_) * uint32_t(camadas_.size());
        if (blocosConcluidos_ != inicioRequisicao_ + *prefixoSessao_ ||
            comandosConcluidos_ != inicioComandosRequisicao_ + comandosReq ||
            comandosConcluidos_ != admissaoSessao_->obter_comandos_previstos())
            throw std::logic_error("E3 end with the session request prefix not consumed");
        if (comandosReq) {
            if (sessao_->tem_lookahead_denso()) {
                try { sessao_->aguardar_lookahead_denso_ocioso(); }
                catch (...) {
                    invalida_ = true;
                    if (sessao_->obter_falha_fatal() || sessao_->obter_estado() == e3::EstadoOperacaoE3::INDETERMINADO)
                        reter();
                    else
                        fechar_sessao();
                    throw;
                }
                if (!sessao_->comprovar_quiescencia_gpu_lookahead_denso())
                    falhar(sessao_->obter_estado(), "E3 lookahead dense GPU stream quiescence proof");
            }
            if (sessao_->tem_saida_densa()) {
                try { sessao_->aguardar_lookahead_denso_ocioso(); }
                catch (...) {
                    invalida_ = true;
                    if (sessao_->obter_falha_fatal() || sessao_->obter_estado() == e3::EstadoOperacaoE3::INDETERMINADO)
                        reter();
                    else
                        fechar_sessao();
                    throw;
                }
                if (!sessao_->comprovar_quiescencia_gpu_saida_densa())
                    falhar(sessao_->obter_estado(), "E3 output dense GPU stream quiescence proof");
            }
            if (sessao_->tem_hc_baixo()) {
                try { sessao_->aguardar_lookahead_denso_ocioso(); }
                catch (...) {
                    invalida_ = true;
                    if (sessao_->obter_falha_fatal() || sessao_->obter_estado() == e3::EstadoOperacaoE3::INDETERMINADO)
                        reter();
                    else
                        fechar_sessao();
                    throw;
                }
                if (!sessao_->comprovar_quiescencia_gpu_hc_baixo())
                    falhar(sessao_->obter_estado(), "E3 HC_baixo GPU stream quiescence proof");
            }
            if (sessao_->tem_shared_expert() || sessao_->tem_moe_roteado()) {
                try { sessao_->aguardar_shared_ocioso(); }
                catch (...) {
                    invalida_ = true;
                    if (sessao_->obter_falha_fatal() || sessao_->obter_estado() == e3::EstadoOperacaoE3::INDETERMINADO)
                        reter();
                    else
                        fechar_sessao();
                    throw;
                }
                if (!sessao_->comprovar_quiescencia_gpu_shared())
                    falhar(sessao_->obter_estado(), "E3 MoE GPU stream quiescence proof");
            }
            const auto estComp = sessao_->comprovar_consumo_pendente();
            if (estComp != e3::EstadoOperacaoE3::QUIESCENTE)
                falhar(estComp, "E3 pending consumption proof");
            const auto resultado = sessao_->obter_resultado();
            if (resultado.estado != e3::EstadoOperacaoE3::QUIESCENTE || resultado.estado_ERT != ERT_CMD_STATE_COMPLETED ||
                resultado.identidade_comando != comandosConcluidos_ || resultado.comandos_consumidos != comandosConcluidos_ ||
                resultado.falha || resultado.falha_diagnostico || !sessao_->trabalhador_ocioso())
                throw std::logic_error("session E3 end without consumed plan and proven quiescence");
        }
        std::fprintf(stderr, "RESULTADO NPU REQUISICAO requisicao=%llu comandos_requisicao=%u comandos_consumidos=%u base=%u sincronizacoes_B=%llu estado=QUIESCENTE contexto_vivo=sim BOs_reusados=sim fechamento=adiado_ao_fim_sessao\n",
            (unsigned long long)requisicao, comandosReq, comandosConcluidos_, baseSessao_,
            (unsigned long long)sessao_->obter_sincronizacoes_B());
        std::fflush(stderr);
        inicioRequisicao_ = blocosConcluidos_;
        inicioComandosRequisicao_ = comandosConcluidos_;
        ++requisicaoAtual_;
        prefixoSessao_.reset();
        baseSessao_ = 0;
    }

    /** Confere, no fim do serve, que nada ficou aberto.
     * @return void
     * @throws std::logic_error requisição ou comando pendente
     * @llmdoc Só leitura. */
    void conferir_sessao_consumida() const {
        if (prefixoSessao_ || comandosVinculados_ || invalida_ || retida_ ||
            comandosConcluidos_ != admissaoSessao_->obter_comandos_previstos())
            throw std::logic_error("open E3 session closed with pending request or command");
    }

    /** @copydoc PlugPrefillE3::capacidades_retidas
     * @return size_t 1 quando a sessão não pode ser destruída
     * @llmdoc Diferente de zero: arena e pesos cedidos não podem ser liberados. */
    size_t capacidades_retidas() const noexcept override { return retida_ ? 1 : 0; }

    /** Último fechamento, sem tocar uma capacidade já destruída.
     * @return std::optional<e3::TerminoSessaoE3> ausente antes de fechar
     * @llmdoc Uso serial pelo dono HOST. */
    std::optional<e3::TerminoSessaoE3> obter_ultimo_termino() const { return ultimoTermino_; }

    /** Informa capacidade ainda viva, mesmo quando a transferência foi recusada.
     * @return bool sessão local ou retida no registro
     * @llmdoc O HOST mantém o coordenador forte desde antes da montagem até DESTRUIDA. */
    bool possui_sessao() const noexcept { return sessao_ || retida_; }

    /** @copydoc PlugPrefillE3::executar_densa
     * @param camada índice da camada GDN cedida (`usa_NPU(camada) == true`, na ordem contratada do plano)
     * @param dados descritor F3 da entrada GDN (`F32_GDN_BLOCADA`, com peso INT8 completo ou par seletivo INT8 `q|k` + MXFP4 `v|z`)
     * @param fluxo stream do executor
     * @param aposSubmissao ação HOST opcional, executada uma vez entre a submissão e a espera
     * @return void
     * @throws std::invalid_argument projeção incompatível
     * @throws std::exception HIP, XRT, falha, retenção ou falha da ação HOST (relançada após a espera)
     * @llmdoc COMPLETED, FROM_DEVICE e consumo HIP são comprovados na sessão antes de avançar o ordinal. A ação não toca
     *   regiões cedidas; falha dela invalida a sessão sem comando em voo. */
    void executar_densa(uint32_t camada, const prefill_denso::ParametrosDensos& dados, hipStream_t fluxo,
        std::function<void()>* aposSubmissao) override {
        if (!sessao_ || !montada_ || invalida_ || retida_)
            throw std::logic_error("E3 plug without a valid assembled session: invalid prefill session");
        if (!usa_NPU(camada)) throw std::logic_error("prefill operator not handed to E3 by the recipe");
        e3::exigir_dados_entrada_E3(dados);
        if (!comandosVinculados_ || !blocosLoteAtual_)
            throw std::logic_error("E3 dense without block or M8B call bound to the finite plan");
        const uint32_t slotEsperado = comandosLoteFeitos_ / blocosLoteAtual_;
        const uint32_t subblocoNoLote = comandosLoteFeitos_ % blocosLoteAtual_;
        if (slotEsperado >= camadas_.size() || camadas_[slotEsperado].camada != camada)
            throw std::logic_error("E3 dense layer executed out of the contracted order");
        if (sessao_->tem_shared_expert() || sessao_->tem_moe_roteado()) {
            try {
                prefill_denso::enviar_fluxo_sem_espera(fluxo);
                sessao_->aguardar_shared_ocioso();
            } catch (...) {
                invalida_ = true;
                if (sessao_->obter_falha_fatal() || sessao_->obter_estado() == e3::EstadoOperacaoE3::INDETERMINADO)
                    reter();
                else
                    fechar_sessao();
                throw;
            }
        }
        if (!sessao_->trabalhador_ocioso())
            throw std::logic_error("persistent E3 worker is not idle before submission");
        auto leases = e3::montar_leases_densa_E3(alocacoes_, dados, erroE3_);
        auto estado = e3::submeter_soma_densa_E3(*sessao_, size_t(slotEsperado), camada, fluxo, dados, erroE3_,
                                                 std::move(leases));
        std::exception_ptr falhaAcao;
        if (aposSubmissao && *aposSubmissao) {
            try { std::exchange(*aposSubmissao, nullptr)(); }
            catch (...) { falhaAcao = std::current_exception(); }
        }
        if (estado == e3::EstadoOperacaoE3::SUBMETENDO) estado = sessao_->aguardar_operacao(fluxo);
        if (estado != e3::EstadoOperacaoE3::QUIESCENTE)
            falhar(estado, "E3 dense layer " + std::to_string(camada));
        if (falhaAcao) {
            invalida_ = true;
            std::rethrow_exception(falhaAcao);
        }
        const auto resultado = sessao_->obter_resultado();
        if (resultado.identidade_comando != uint64_t(comandosConcluidos_) + 1 ||
            resultado.comandos_consumidos + 1 < resultado.identidade_comando ||
            resultado.comandos_consumidos > resultado.identidade_comando ||
            resultado.estado_ERT != ERT_CMD_STATE_COMPLETED) {
            invalida_ = true;
            throw std::logic_error("E3 block without proven ordinal and published consumer");
        }
        ++comandosConcluidos_;
        ++comandosLoteFeitos_;
        --comandosVinculados_;
        if (slotEsperado + 1u == uint32_t(camadas_.size())) {
            const uint32_t posicao = baseSessao_ +
                (blocosConcluidos_ - inicioRequisicao_ + subblocoNoLote) * uint32_t(e3::LINHAS_BLOCO_E3);
            std::fprintf(stderr, "RESULTADO NPU BLOCO camada=%u operador=entrada_GDN M=%d p=%u commandID=%llu estado_ERT=COMPLETED FROM_DEVICE=concluido consumidor_HIP=concluido trabalhador=persistente sincronizacoes_B=%llu comandos_previstos=%llu intervencao_multibloco=1\n",
                camada, e3::LINHAS_BLOCO_E3, posicao, (unsigned long long)resultado.identidade_comando,
                (unsigned long long)resultado.sincronizacoes_B, (unsigned long long)resultado.comandos_previstos);
            if (comandosVinculados_ == 0u) std::fflush(stderr);
        }
        if (comandosVinculados_ == 0u) {
            blocosConcluidos_ += blocosLoteAtual_;
            blocosLoteAtual_ = 0u;
            comandosLoteFeitos_ = 0u;
        }
    }

    /** @copydoc PlugPrefillE3::usa_shared_NPU */
    bool usa_shared_NPU() const noexcept override {
        return sessao_ && montada_ && !invalida_ && !retida_ && sessao_->tem_shared_expert();
    }

    /** @copydoc PlugPrefillE3::usa_moe_roteado_NPU */
    bool usa_moe_roteado_NPU() const noexcept override {
        return sessao_ && montada_ && !invalida_ && !retida_ && sessao_->tem_moe_roteado();
    }

    /** @copydoc PlugPrefillE3::plano_lotes_moe_roteado */
    std::pair<uint32_t, uint32_t> plano_lotes_moe_roteado(uint32_t subblocosCheios,
                                                          bool ehQSA) const noexcept override {
        if (!usa_moe_roteado_NPU()) return {0u, 512u};
        return sessao_->plano_lotes_moe_roteado(subblocosCheios, ehQSA);
    }

    /** @copydoc PlugPrefillE3::mascara_cache_moe_roteado */
    std::array<uint32_t, moe_grande::PALAVRAS_MASCARA_MOE_NPU> mascara_cache_moe_roteado(
        uint32_t camada) const noexcept override {
        if (!usa_moe_roteado_NPU()) return {};
        return sessao_->mascara_cache_moe_roteado(camada);
    }

    /** @copydoc PlugPrefillE3::enfileirar_preparo_shared_M2048 */
    void enfileirar_preparo_shared_M2048(uint32_t camada, uint32_t k, uint32_t subblocosShared, uint32_t mReal,
                                         const uint16_t* entradaMoE, hipStream_t fluxo,
                                         uint32_t ctasEsperadosMacro = 0u) override {
        if (!usa_shared_NPU())
            throw std::logic_error("shared_expert E3 preparation called without an active shared_expert NPU session");
        if (!subblocosShared || k >= subblocosShared || k != preparadosSubShared_)
            throw std::invalid_argument("shared_expert E3 sub-block prepared out of sequential order");
        if (k == 0u) {
            if (camadaPreparoShared_ != -1 || camadaMoEAberta_ != -1)
                throw std::logic_error("shared_expert E3 preparation switched layers before MoE accumulation");
            camadaPreparoShared_ = int32_t(camada);
            numMacrosCamadaShared_ = 0u;
            seqBaseCamadaShared_ = proximoSeqShared_ + 1ull;
        } else if (camadaPreparoShared_ != int32_t(camada)) {
            throw std::logic_error("shared_expert E3 preparation switched layers mid-batch");
        }
        const uint32_t slotsSharedAtivos = sessao_->slots_anel_shared_ativos();
        uint32_t idxMacro = 0u, inicioSub = 0u, subsDoMacro = 0u;
        resolver_macro_subbloco_shared_E3(k, subblocosShared, idxMacro, inicioSub, subsDoMacro, slotsSharedAtivos);
        if (k == inicioSub) {
            const uint64_t seqMacro = ++proximoSeqShared_;
            const uint32_t slotMacro = static_cast<uint32_t>((seqMacro - 1ull) % slotsSharedAtivos);
            macrosCamadaShared_[idxMacro] = {
                camada, slotMacro, subsDoMacro * uint32_t(e3::LINHAS_BLOCO_E3), seqMacro
            };
            numMacrosCamadaShared_ = idxMacro + 1u;
        }
        const auto& mItem = macrosCamadaShared_[idxMacro];
        sessao_->lancar_preparo_subbloco_shared_M2048(
            camada, k, mReal, entradaMoE, mItem.slot, k - inicioSub, subsDoMacro, mItem.seq, fluxo,
            ctasEsperadosMacro);
        ++preparadosSubShared_;
    }

    /** @copydoc PlugPrefillE3::enfileirar_preparo_moe_camada */
    void enfileirar_preparo_moe_camada(uint32_t camada, uint32_t subblocosCheios,
        const moe_grande::AreasVRAMMoENPU& areas, const uint16_t* entradaMoE,
        const moe_grande::Agrupamento& agrup, hipStream_t fluxo,
        bool ponteEntrePortaEReducao = false, bool urgenteAntesLookahead = true) override {
        if (camadaMoEAberta_ != -1)
            throw std::logic_error("MoE E3 layer preparation called while previous layer accumulation is still open");
        e3::ItemFilaMoECamadaE3 item{};
        item.camada = camada;
        item.erro_moe_vram = agrup.erro;
        item.urgente_antes_lookahead = urgenteAntesLookahead;
        if (usa_shared_NPU() && subblocosCheios > 0u) {
            if (camadaPreparoShared_ != int32_t(camada) || preparadosSubShared_ != subblocosCheios ||
                !numMacrosCamadaShared_)
                throw std::logic_error("shared_expert E3 MoE layer preparation missing prepared sub-blocks");
            for (uint32_t j = 0u; j < numMacrosCamadaShared_; ++j) {
                item.macros_shared[j] = macrosCamadaShared_[j];
            }
            item.num_macro_shared = numMacrosCamadaShared_;
        } else {
            numMacrosCamadaShared_ = 0u;
        }
        const uint32_t lotesRoTi = (usa_moe_roteado_NPU() && agrup.plano_moe_npu != nullptr)
            ? agrup.lotes_max_moe_npu : 0u;
        if (lotesRoTi > 0u) {
            seqBaseCamadaRoTi_ = proximoSeqRoTi_ + 1ull;
            proximoSeqRoTi_ += uint64_t(lotesRoTi);
            numLotesCamadaRoTi_ = lotesRoTi;
            mTileCamadaRoTi_ = agrup.m_tile_moe_npu;
            sessao_->lancar_preparo_moe_roteado_camada(
                camada, lotesRoTi, seqBaseCamadaRoTi_, areas.plano, entradaMoE,
                agrup.tokens, agrup.coeficientes, agrup.erro, areas.pesos_roti, agrup.m_tile_moe_npu, fluxo);
            item.num_lotes_roti = lotesRoTi;
            item.m_tile_roti = agrup.m_tile_moe_npu;
            item.seq_base_roti = seqBaseCamadaRoTi_;
            item.plano_vram = areas.plano;
        } else {
            numLotesCamadaRoTi_ = 0u;
            mTileCamadaRoTi_ = 256u;
            seqBaseCamadaRoTi_ = 0ull;
        }
        itemMoEAberto_ = item;
        camadaMoEAberta_ = int32_t(camada);
        ponteMoEEntrePortaEReducao_ = ponteEntrePortaEReducao;
        if (!ponteEntrePortaEReducao) {
            sessao_->lancar_ponte_moe_camada(itemMoEAberto_, seqBaseCamadaShared_, fluxo, false);
        }
#if defined(_WIN32)
        prefill_denso::enviar_fluxo_sem_espera(fluxo);
#else
        if (camada <= 2u) {
            prefill_denso::enviar_fluxo_sem_espera(fluxo);
        }
#endif
        sessao_->submeter_item_moe_gu(itemMoEAberto_);
        guMoESubmetido_ = true;
    }

    /** @copydoc PlugPrefillE3::enfileirar_ponte_moe_entre_porta_e_reducao */
    void enfileirar_ponte_moe_entre_porta_e_reducao(uint32_t camada, hipStream_t fluxo) override {
        if (camadaMoEAberta_ != int32_t(camada) || !ponteMoEEntrePortaEReducao_)
            throw std::logic_error("MoE E3 inter-stage SwiGLU bridge requires open MoE wave configured for inter-stage bridge");
        sessao_->lancar_ponte_moe_camada(itemMoEAberto_, seqBaseCamadaShared_, fluxo, true);
#if defined(_WIN32)
        prefill_denso::enviar_fluxo_sem_espera(fluxo);
#endif
    }

    /** @copydoc PlugPrefillE3::vincular_combinacao_direta_shared_onda */
    void vincular_combinacao_direta_shared_onda(
        uint32_t camada, uint32_t subsSharedOnda, const float* compartilhado,
        const uint32_t* deslFatiaPorSub, const uint32_t* linhasPorSub, uint32_t ctasMaxPorSub,
        DescritorCombinacaoDiretaSharedE3* saidaPorSub) override {
        if (camadaMoEAberta_ != int32_t(camada))
            throw std::logic_error("direct shared_expert C_dn combination requires open MoE wave");
        if (!usa_shared_NPU() || !subsSharedOnda || !compartilhado || !deslFatiaPorSub || !linhasPorSub ||
            !ctasMaxPorSub || !saidaPorSub)
            throw std::invalid_argument("invalid direct shared_expert C_dn combination descriptor arguments");
        const uint64_t prazo = sessao_->prazo_ciclos_shared();
        const uint32_t slotsSharedAtivos = sessao_->slots_anel_shared_ativos();
        for (uint32_t s = 0u; s < subsSharedOnda; ++s) {
            uint32_t idxMacro = 0u, inicioSub = 0u, subsDoMacro = 0u;
            resolver_macro_subbloco_shared_E3(s, subsSharedOnda, idxMacro, inicioSub, subsDoMacro, slotsSharedAtivos);
            if (idxMacro >= numMacrosCamadaShared_)
                throw std::logic_error("direct shared_expert C_dn combination macro index out of bounds");
            const auto& mItem = macrosCamadaShared_[idxMacro];
            uint32_t ctasMacro = 0u;
            for (uint32_t u = inicioSub; u < inicioSub + subsDoMacro; ++u) {
                const uint32_t b8 = (linhasPorSub[u] + 7u) >> 3;
                ctasMacro += (b8 < ctasMaxPorSub) ? b8 : ctasMaxPorSub;
            }
            uint32_t deslMacro = 0u;
            for (uint32_t u = inicioSub; u < s; ++u) {
                deslMacro += linhasPorSub[u];
            }
            DescritorCombinacaoDiretaSharedE3 d{};
            d.c_dn_shared_8x8 = sessao_->ponteiro_c_dn_shared_gpu(mItem.slot);
            d.compartilhado_shared = compartilhado + deslFatiaPorSub[s];
            d.escala_down_shared = sessao_->escala_down_shared_gpu(camada);
            d.caixa_shared = sessao_->caixa_shared_slot(mItem.slot);
            d.seq_shared = mItem.seq;
            d.prazo_ciclos_shared = prazo;
            d.desl_tok_macro = deslMacro;
            d.tokens_shared_sub = linhasPorSub[s];
            d.ctas_esperadas_macro = ctasMacro;
            saidaPorSub[s] = d;
        }
        preparadosSubShared_ = 0u;
        numMacrosCamadaShared_ = 0u;
        camadaPreparoShared_ = -1;
        if (numLotesCamadaRoTi_ == 0u) {
            camadaMoEAberta_ = -1;
            guMoESubmetido_ = false;
            ponteMoEEntrePortaEReducao_ = false;
            itemMoEAberto_ = {};
        }
    }

    /** @copydoc PlugPrefillE3::registrar_quiescencia_moe_direto */
    void registrar_quiescencia_moe_direto(hipStream_t fluxo) override {
        if (sessao_ && montada_ && !invalida_ && !retida_ && sessao_->tem_shared_expert()) {
            sessao_->registrar_quiescencia_consumo_direto_shared(fluxo);
        }
    }

    /** @copydoc PlugPrefillE3::enfileirar_acumulo_moe_camada */
    void enfileirar_acumulo_moe_camada(uint32_t camada, uint32_t tokensTotal, uint32_t tokensSharedNPU,
        const moe_grande::AreasVRAMMoENPU& areas, const float* compartilhado, const uint32_t* aLinhas,
        float* acumulador, uint32_t passoAcumulador, uint32_t* erroMoE, hipStream_t fluxo,
        bool reducaoJaDrenada = false) override {
        if (camadaMoEAberta_ != int32_t(camada))
            throw std::logic_error("MoE E3 layer accumulation does not match open MoE layer");
        const uint32_t tokShared = usa_shared_NPU() ? tokensSharedNPU : 0u;
        const bool gravarEv = (camada + 1u == uint32_t(dimensoes_modelo::CAMADAS));
        uint16_t* const yMoEBF16 = (acumulador == nullptr) ? areas.y_moe_npu : nullptr;
        sessao_->lancar_acumulo_moe_camada(
            tokensTotal, tokShared,
            macrosCamadaShared_.data(), numMacrosCamadaShared_, seqBaseCamadaShared_, compartilhado,
            (numLotesCamadaRoTi_ > 0u ? areas.plano : nullptr), numLotesCamadaRoTi_, mTileCamadaRoTi_, seqBaseCamadaRoTi_,
            (numLotesCamadaRoTi_ > 0u ? areas.c_dn_roti : nullptr), areas.pesos_roti,
            aLinhas, areas.contadores_gpu,
            acumulador, passoAcumulador, erroMoE, fluxo, gravarEv, yMoEBF16, reducaoJaDrenada);
        preparadosSubShared_ = 0u;
        numMacrosCamadaShared_ = 0u;
        camadaPreparoShared_ = -1;
        numLotesCamadaRoTi_ = 0u;
        camadaMoEAberta_ = -1;
        guMoESubmetido_ = false;
        ponteMoEEntrePortaEReducao_ = false;
        itemMoEAberto_ = {};
    }

    /** @copydoc PlugPrefillE3::abortar_shared_em_erro */
    void abortar_shared_em_erro() noexcept override {
        invalida_ = true;
        for (auto& s : seqLookaheadPorCamadaSub_) s.fill(0ull);
        preparadosPorCamadaLookahead_.fill(0u);
        consumidosPorCamadaLookahead_.fill(0u);
        camadasConcluidasLoteLookahead_ = 0u;
        for (auto& s : seqSaidaPorCamadaSub_) s.fill(0ull);
        preparadosSubShared_ = 0u;
        numMacrosCamadaShared_ = 0u;
        camadaPreparoShared_ = -1;
        numLotesCamadaRoTi_ = 0u;
        camadaMoEAberta_ = -1;
        guMoESubmetido_ = false;
        ponteMoEEntrePortaEReducao_ = false;
        itemMoEAberto_ = {};
        if (!sessao_) return;
        if (sessao_->tem_lookahead_denso() || sessao_->tem_saida_densa() || sessao_->tem_hc_baixo()) {
            sessao_->abortar_e_aguardar_lookahead_denso();
        }
        if (sessao_->tem_shared_expert() || sessao_->tem_moe_roteado()) {
            sessao_->abortar_e_aguardar_shared();
        }
        if (sessao_->obter_falha_fatal() || sessao_->obter_estado() == e3::EstadoOperacaoE3::INDETERMINADO) {
            reter();
        }
    }

    /** @copydoc PlugPrefillE3::slots_lookahead_ativos */
    uint32_t slots_lookahead_ativos() const noexcept override {
        return sessao_ ? sessao_->slots_anel_lookahead_ativos() : e3::TETO_SLOTS_ANEL_DENSO_E3;
    }

    /** @copydoc PlugPrefillE3::usa_lookahead_denso_NPU */
    bool usa_lookahead_denso_NPU() const noexcept override {
        return sessao_ && montada_ && !invalida_ && !retida_ && sessao_->tem_lookahead_denso();
    }

    /** @copydoc PlugPrefillE3::fatias_lookahead_denso_M2048 */
    uint32_t fatias_lookahead_denso_M2048(bool ehQSA, uint32_t k, uint32_t subblocosCheios) const noexcept override {
        if (!usa_lookahead_denso_NPU()) return 0u;
        const uint32_t slotsLook = sessao_->slots_anel_lookahead_ativos();
        if (subblocosCheios > 2u * slotsLook || subblocosCheios > e3::SLOTS_ANEL_LOOKAHEAD_DENSO_E3) {
            return 0u;
        }
        if (subblocosCheios > slotsLook) {
            const bool janelasCobertas =
                usa_saida_densa_NPU() &&
                (sessao_->slots_anel_saida_ativos() >= slotsLook);
            if (!janelasCobertas) return 0u;
        }
        return e3::fatias_lookahead_denso_E3(sessao_->modo_lookahead_denso(), ehQSA, k, subblocosCheios);
    }

    /** @copydoc PlugPrefillE3::enfileirar_preparo_lookahead_denso_M2048 */
    void enfileirar_preparo_lookahead_denso_M2048(
        uint32_t camada, bool ehQSA, uint32_t k, uint32_t subblocosElegiveis, uint32_t mReal,
        const uint16_t* entradaX, uint32_t passoX, hipStream_t fluxo) override {
        if (!usa_lookahead_denso_NPU() || !comandosVinculados_ || subblocosElegiveis < blocosLoteAtual_)
            throw std::logic_error("lookahead dense E3 preparation called outside an active bound batch");
        if (subblocosElegiveis < 2u || subblocosElegiveis > e3::SLOTS_ANEL_LOOKAHEAD_DENSO_E3 ||
            k >= subblocosElegiveis || camada >= uint32_t(dimensoes_modelo::CAMADAS))
            throw std::invalid_argument("lookahead dense E3 sub-block index out of ring range");
        if (preparadosPorCamadaLookahead_[camada] != k ||
            (camada > 0u && preparadosPorCamadaLookahead_[camada - 1u] == 0u))
            throw std::logic_error("lookahead dense E3 sub-block prepared out of sequential order");
        const uint32_t fatias = fatias_lookahead_denso_M2048(ehQSA, k, subblocosElegiveis);
        const uint64_t seq = ++proximoSeqLookahead_;
        seqLookaheadPorCamadaSub_[camada][k] = seq;
        const auto item = sessao_->lancar_preparo_lookahead_denso_M2048(
            camada, fatias, mReal, entradaX, passoX, seq, fluxo);
#if defined(_WIN32)
        if (fim_despacho_subbloco_npu(k, subblocosElegiveis)) {
            prefill_denso::enviar_fluxo_sem_espera(fluxo);
        }
#else
        if (camada <= 2u) {
            prefill_denso::enviar_fluxo_sem_espera(fluxo);
        }
#endif
        sessao_->submeter_item_lookahead_denso(item);
        ++preparadosPorCamadaLookahead_[camada];
    }

    /** @copydoc PlugPrefillE3::enfileirar_consumo_lookahead_denso_M2048 */
    void enfileirar_consumo_lookahead_denso_M2048(
        uint32_t camada, bool ehQSA, uint32_t k, uint32_t subblocosElegiveis, uint32_t mReal,
        const float* escalaInt8, float* saidaProjecao, uint32_t* erroMoE, hipStream_t fluxo,
        const float* escalaAB = nullptr, bool semBarreira = true,
        uint32_t metadeLinhas = 0u, uint8_t etapaMetade = 0u) override {
        if (!usa_lookahead_denso_NPU() || subblocosElegiveis < 2u || k >= subblocosElegiveis ||
            camada >= uint32_t(dimensoes_modelo::CAMADAS) ||
            preparadosPorCamadaLookahead_[camada] <= k ||
            preparadosPorCamadaLookahead_[camada] > subblocosElegiveis ||
            consumidosPorCamadaLookahead_[camada] != k ||
            seqLookaheadPorCamadaSub_[camada][k] == 0ull)
            throw std::logic_error("lookahead dense E3 consumption out of sequential order");
        const uint32_t fatias = fatias_lookahead_denso_M2048(ehQSA, k, subblocosElegiveis);
        const bool semBarreiraEfetiva = (wgpsDispositivo_ >= 20u) ? semBarreira : false;
        if (etapaMetade == 0u) {
            const uint64_t seq = seqLookaheadPorCamadaSub_[camada][k];
            seqLookaheadPorCamadaSub_[camada][k] = 0ull;
            sessao_->lancar_consumo_lookahead_denso_M2048(
                camada, fatias, mReal, seq, ehQSA, escalaInt8, saidaProjecao, erroMoE, fluxo, escalaAB,
                semBarreiraEfetiva);
        } else {
            constexpr uint32_t CTAS_GX_METADE0 = 40u;
            constexpr uint32_t CTAS_GX_METADE1 = 12u; // 36 CTAs (3 fatias) nos 4 WGPs livres durante krnCompact(0, metade)
            const uint32_t bMeio = metadeLinhas >> 4;
            const uint32_t bFim = (mReal + 15u) >> 4;
            if (ehQSA || (etapaMetade != 1u && etapaMetade != 2u) ||
                bMeio == 0u || bMeio >= bFim || (metadeLinhas & 15u) != 0u)
                throw std::invalid_argument("lookahead dense E3 split consumption requires GDN and 16-row aligned midpoint");
            const uint32_t ctasTot = (CTAS_GX_METADE0 + CTAS_GX_METADE1) * fatias;
            if (etapaMetade == 1u) {
                const uint64_t seq = seqLookaheadPorCamadaSub_[camada][k];
                sessao_->lancar_consumo_lookahead_denso_M2048(
                    camada, fatias, mReal, seq, false, escalaInt8, saidaProjecao, erroMoE, fluxo, escalaAB,
                    semBarreiraEfetiva, 0u, bMeio, CTAS_GX_METADE0, ctasTot, /*fechar_camada_ev=*/false);
                return;
            }
            const uint64_t seq = seqLookaheadPorCamadaSub_[camada][k];
            seqLookaheadPorCamadaSub_[camada][k] = 0ull;
            sessao_->lancar_consumo_lookahead_denso_M2048(
                camada, fatias, mReal, seq, false, escalaInt8, saidaProjecao, erroMoE, fluxo, escalaAB,
                semBarreiraEfetiva, bMeio, bFim, CTAS_GX_METADE1, ctasTot, /*fechar_camada_ev=*/true);
        }
        ++consumidosPorCamadaLookahead_[camada];
        if (consumidosPorCamadaLookahead_[camada] == subblocosElegiveis) {
            if (preparadosPorCamadaLookahead_[camada] != subblocosElegiveis ||
                camada != camadasConcluidasLoteLookahead_)
                throw std::logic_error("lookahead dense E3 layer closed out of sequential order");
            ++camadasConcluidasLoteLookahead_;
        }
    }

    /** @copydoc PlugPrefillE3::concluir_lote_lookahead_denso_M2048 */
    void concluir_lote_lookahead_denso_M2048(uint32_t subblocosElegiveis) override {
        if (!usa_lookahead_denso_NPU() || subblocosElegiveis < 2u || !comandosVinculados_ ||
            subblocosElegiveis < blocosLoteAtual_ ||
            camadasConcluidasLoteLookahead_ != uint32_t(dimensoes_modelo::CAMADAS))
            throw std::logic_error("lookahead dense E3 batch closed without completing all model layers");
        try {
            sessao_->aguardar_lookahead_denso_ocioso();
        } catch (...) {
            invalida_ = true;
            if (sessao_->obter_falha_fatal() || sessao_->obter_estado() == e3::EstadoOperacaoE3::INDETERMINADO)
                reter();
            else
                fechar_sessao();
            throw;
        }
        const auto estComp = sessao_->comprovar_consumo_pendente();
        if (estComp != e3::EstadoOperacaoE3::QUIESCENTE)
            falhar(estComp, "E3 pending consumption proof before lookahead batch completion");
        try {
            sessao_->registrar_lote_lookahead_concluido(comandosVinculados_);
        } catch (...) {
            invalida_ = true;
            fechar_sessao();
            throw;
        }
        comandosConcluidos_ += comandosVinculados_;
        blocosConcluidos_ += blocosLoteAtual_;
        comandosVinculados_ = 0u;
        blocosLoteAtual_ = 0u;
        comandosLoteFeitos_ = 0u;
        for (auto& s : seqLookaheadPorCamadaSub_) s.fill(0ull);
        preparadosPorCamadaLookahead_.fill(0u);
        consumidosPorCamadaLookahead_.fill(0u);
        camadasConcluidasLoteLookahead_ = 0u;
        for (auto& s : seqSaidaPorCamadaSub_) s.fill(0ull);
    }

    /** @copydoc PlugPrefillE3::usa_saida_densa_NPU */
    bool usa_saida_densa_NPU() const noexcept override {
        return sessao_ && montada_ && !invalida_ && !retida_ && sessao_->tem_saida_densa();
    }

    /** @copydoc PlugPrefillE3::usa_hc_baixo_NPU */
    bool usa_hc_baixo_NPU() const noexcept override {
        return sessao_ && montada_ && !invalida_ && !retida_ && sessao_->tem_hc_baixo();
    }

    /** @copydoc PlugPrefillE3::usa_hc_baixo_subblocos_NPU
     * @llmdoc Em `prefill_NPU_hc_baixo=auto` (ou `nao`), `usarHCBaixo` é falso na montagem (preservando a localidade do
     *   MALL de 32 MB na GPU); quando `prefill_NPU_hc_baixo=sim`, o pipeline `hc_down` na NPU fica ativo para os
     *   sub-blocos cedidos. */
    bool usa_hc_baixo_subblocos_NPU(uint32_t subblocos, bool ehOndaQSA = false) const noexcept override {
        (void)subblocos;
        (void)ehOndaQSA;
        return usa_hc_baixo_NPU();
    }

    /** @copydoc PlugPrefillE3::max_subblocos_hc_baixo_onda */
    uint32_t max_subblocos_hc_baixo_onda(bool ehOndaQSA) const noexcept override {
        (void)ehOndaQSA;
        return 2u;
    }

    /** @copydoc PlugPrefillE3::enfileirar_preparo_hc_baixo_M2048 */
    uint64_t enfileirar_preparo_hc_baixo_M2048(
        uint32_t camada, bool ehMoE, uint32_t mReal,
        const uint16_t* normadoX, uint32_t passoX, hipStream_t fluxo) override {
        if (!usa_hc_baixo_NPU() || !comandosVinculados_)
            throw std::logic_error("HC_baixo E3 preparation called outside an active bound batch");
        const uint64_t seq = ++proximoSeqHCBaixo_;
        const auto item = sessao_->lancar_preparo_hc_baixo_M2048(camada, ehMoE, mReal, normadoX, passoX, seq, fluxo);
#if !defined(_WIN32)
        if (camada <= 2u) {
            prefill_denso::enviar_fluxo_sem_espera(fluxo);
        }
#endif
        sessao_->submeter_item_hc_baixo(item);
        return seq;
    }

    /** @copydoc PlugPrefillE3::enfileirar_consumo_hc_baixo_M2048 */
    void enfileirar_consumo_hc_baixo_M2048(
        uint32_t camada, uint32_t mReal, uint64_t seq, const float* escalaBaixo,
        uint16_t* baixoBF16, float* injecaoF32, uint32_t* erroMoE, hipStream_t fluxo,
        bool gravarEvento, bool semBarreira = true) override {
        if (!usa_hc_baixo_NPU() || seq == 0ull)
            throw std::logic_error("HC_baixo E3 consumption called without an active prepared sequence");
        const bool semBarreiraEfetiva = (wgpsDispositivo_ >= 20u) ? semBarreira : false;
        sessao_->lancar_consumo_hc_baixo_M2048(
            camada, mReal, seq, escalaBaixo, baixoBF16, injecaoF32, erroMoE, fluxo, gravarEvento, semBarreiraEfetiva);
    }

    /** @copydoc PlugPrefillE3::ondas_maximas_cruzamento_M8B */
    uint32_t ondas_maximas_cruzamento_M8B(uint32_t subblocos) const noexcept override {
        if (subblocos < 2u) return 1u;
        if (sessao_) {
            const auto m = sessao_->modo_lookahead_denso();
            if (m == e3::ModoLookaheadDensoE3::MAXIMO) return 1u;
            if (m == e3::ModoLookaheadDensoE3::CRUZADO && subblocos >= 3u &&
                subblocos <= sessao_->slots_anel_lookahead_ativos()) return 3u;
        }
        return 2u;
    }

    /** @copydoc PlugPrefillE3::canais_saida_densa_M2048 */
    uint32_t canais_saida_densa_M2048(bool ehQSA, uint32_t k, uint32_t subblocosElegiveis) const noexcept override {
        if (!usa_saida_densa_NPU()) return 0u;
        return e3::canais_saida_densa_E3(sessao_->modo_saida_densa(), ehQSA, k, subblocosElegiveis);
    }

    /** @copydoc PlugPrefillE3::enfileirar_preparo_saida_densa_M2048 */
    void enfileirar_preparo_saida_densa_M2048(
        uint32_t camada, bool ehQSA, uint32_t k, uint32_t subblocosElegiveis, uint32_t mReal,
        const uint16_t* atencaoX, uint32_t passoX, hipStream_t fluxo,
        uint32_t metadeLinhas = 0u, uint8_t etapaMetade = 0u, bool semBarreira = false) override {
        if (!usa_saida_densa_NPU())
            throw std::logic_error("output dense E3 preparation called without an active output dense NPU session");
        if (subblocosElegiveis < 2u || subblocosElegiveis > e3::SLOTS_ANEL_SAIDA_DENSA_E3 ||
            k >= subblocosElegiveis || camada >= uint32_t(dimensoes_modelo::CAMADAS))
            throw std::invalid_argument("output dense E3 sub-block index out of ring range");
        if (k == 0u && etapaMetade <= 1u) {
            seqSaidaPorCamadaSub_[camada].fill(0ull);
        }
        const uint32_t canais = canais_saida_densa_M2048(ehQSA, k, subblocosElegiveis);
        if (canais == 0u) {
            seqSaidaPorCamadaSub_[camada][k] = 0ull;
#if defined(_WIN32)
            if (k > 0u && fim_despacho_subbloco_npu(k, subblocosElegiveis) &&
                seqSaidaPorCamadaSub_[camada][k - 1u] != 0ull) {
                prefill_denso::enviar_fluxo_sem_espera(fluxo);
            }
#endif
            return;
        }
        const bool semBarreiraEfetiva = (wgpsDispositivo_ >= 20u) ? semBarreira : false;
        if (etapaMetade == 0u) {
            const uint64_t seq = ++proximoSeqSaida_;
            seqSaidaPorCamadaSub_[camada][k] = seq;
            const auto item = sessao_->lancar_preparo_saida_densa_M2048(
                camada, canais, mReal, atencaoX, passoX, seq, fluxo, 0u, 0u, 80u, 0u, semBarreiraEfetiva);
#if defined(_WIN32)
            if (fim_despacho_subbloco_npu(k, subblocosElegiveis)) {
                prefill_denso::enviar_fluxo_sem_espera(fluxo);
            }
#else
            if (camada <= 2u) {
                prefill_denso::enviar_fluxo_sem_espera(fluxo);
            }
#endif
            sessao_->submeter_item_saida_densa(item);
            return;
        }
        constexpr uint32_t CTAS_GX_METADE0 = 16u; // 32 CTAs (2 metades K) nos 4 WGPs ociosos da 2ª metade GDN
        constexpr uint32_t CTAS_GX_METADE1 = 64u; // 128 CTAs na 2ª metade, total = 160 CTAs
        constexpr uint32_t CTAS_TOTAIS_DIV = (CTAS_GX_METADE0 + CTAS_GX_METADE1) * e3::METADES_K_SAIDA_DENSA_E3;
        const uint32_t bMeio = metadeLinhas >> 4;
        const uint32_t bTotal = uint32_t(e3::LINHAS_BLOCO_E3) >> 4;
        if (bMeio == 0u || bMeio >= bTotal || (metadeLinhas & 15u) != 0u)
            throw std::invalid_argument("output dense E3 split preparation requires 16-row aligned midpoint");
        if (etapaMetade == 1u) {
            const uint64_t seq = ++proximoSeqSaida_;
            seqSaidaPorCamadaSub_[camada][k] = seq;
            (void)sessao_->lancar_preparo_saida_densa_M2048(
                camada, canais, mReal, atencaoX, passoX, seq, fluxo,
                0u, bMeio, CTAS_GX_METADE0, CTAS_TOTAIS_DIV, semBarreiraEfetiva);
            return;
        }
        const uint64_t seq = seqSaidaPorCamadaSub_[camada][k];
        if (seq == 0ull)
            throw std::logic_error("output dense E3 second-half preparation called without first half");
        const auto item = sessao_->lancar_preparo_saida_densa_M2048(
            camada, canais, mReal, atencaoX, passoX, seq, fluxo,
            bMeio, bTotal, CTAS_GX_METADE1, CTAS_TOTAIS_DIV, semBarreiraEfetiva);
#if defined(_WIN32)
        if (fim_despacho_subbloco_npu(k, subblocosElegiveis)) {
            prefill_denso::enviar_fluxo_sem_espera(fluxo);
        }
#else
        if (camada <= 2u) {
            prefill_denso::enviar_fluxo_sem_espera(fluxo);
        }
#endif
        sessao_->submeter_item_saida_densa(item);
    }

    /** @copydoc PlugPrefillE3::enfileirar_consumo_saida_densa_M2048 */
    void enfileirar_consumo_saida_densa_M2048(
        uint32_t camada, bool ehQSA, uint32_t k, uint32_t subblocosElegiveis, uint32_t mReal,
        const float* escalaInt8, float* saidaF32, uint32_t* erroMoE, hipStream_t fluxo) override {
        if (!usa_saida_densa_NPU())
            throw std::logic_error("output dense E3 consumption called without an active output dense NPU session");
        if (subblocosElegiveis < 2u || k >= subblocosElegiveis || camada >= uint32_t(dimensoes_modelo::CAMADAS))
            throw std::logic_error("output dense E3 consumption out of sequential order");
        const uint32_t canais = canais_saida_densa_M2048(ehQSA, k, subblocosElegiveis);
        if (canais == 0u) return;
        const uint64_t seq = seqSaidaPorCamadaSub_[camada][k];
        if (seq == 0ull)
            throw std::logic_error("output dense E3 consumption requested for unprepared sub-block");
        const bool semBarreira = (wgpsDispositivo_ >= 20u);
        despachar_consumo_saida_densa_M2048(
            *sessao_, camada, canais, mReal, seq, escalaInt8, saidaF32, erroMoE, fluxo, semBarreira);
        seqSaidaPorCamadaSub_[camada][k] = 0ull;
    }

    /** @copydoc PlugPrefillE3::vincular_consumo_fundido_saida_densa_M2048 */
    DescritorConsumoFundidoSaidaDensaE3 vincular_consumo_fundido_saida_densa_M2048(
        uint32_t camada, bool ehQSA, uint32_t k, uint32_t subblocosElegiveis, const float* escalaInt8) override {
        if (!usa_saida_densa_NPU())
            throw std::logic_error("fused output dense E3 consumption called without an active output dense NPU session");
        if (subblocosElegiveis < 2u || k >= subblocosElegiveis || camada >= uint32_t(dimensoes_modelo::CAMADAS))
            throw std::logic_error("fused output dense E3 consumption out of sequential order");
        const uint32_t canais = canais_saida_densa_M2048(ehQSA, k, subblocosElegiveis);
        if (canais != uint32_t(dimensoes_modelo::OCULTO))
            throw std::logic_error("fused output dense E3 consumption requires full OCULTO channels on NPU");
        const uint64_t seq = seqSaidaPorCamadaSub_[camada][k];
        if (seq == 0ull)
            throw std::logic_error("fused output dense E3 consumption requested for unprepared sub-block");
        const auto slotInfo = sessao_->obter_slot_saida_densa_fundida_M2048(camada, canais, seq);
        seqSaidaPorCamadaSub_[camada][k] = 0ull;
        DescritorConsumoFundidoSaidaDensaE3 d{};
        d.c_src0 = slotInfo.c_src0;
        d.c_src1 = slotInfo.c_src1;
        d.c_src2 = slotInfo.c_src2;
        d.caixa = slotInfo.caixa;
        d.seq = seq;
        d.prazo_ciclos = slotInfo.prazo_ciclos;
        d.escala_int8 = escalaInt8;
        return d;
    }

    /** @copydoc PlugPrefillE3::registrar_quiescencia_saida_densa_fundida */
    void registrar_quiescencia_saida_densa_fundida(hipStream_t fluxo) override {
        if (sessao_ && montada_ && !invalida_ && !retida_ && sessao_->tem_saida_densa()) {
            sessao_->registrar_quiescencia_consumo_fundido_saida_densa(fluxo);
        }
    }
};

}  // namespace megakernel::prefill_grande::npu
