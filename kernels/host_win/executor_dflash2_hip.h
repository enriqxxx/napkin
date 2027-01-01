/**
 * Executor HIP + `hipGraph_t` nativo do proponente paralelo **DFlash2** multi-vaga (`V = 1..4` quando `B_ativo == 1`),
 * com recursos compartilhados (`~389 MiB` de pesos e buffers temporários alocados `1×` por sessão), SWA-2048 privado por
 * vaga (`~10,31 MiB`/vaga), seletor dinâmico de árvore `M = 8` (`top-2`) e encadeamento GPU pós-verify (`0,00 ms`).
 *
 * Responsabilidades:
 * - manter em `RecursosCompartilhadosDFlash2HIP` uma única cópia na VRAM dos pesos `BancoPesosDFlash2GPU` e dos buffers
 *   temporários de prefill/decode (`ctx_fc`, `ctx_norm`, `kv_ctx`, `taps_prefill`, `residual`, `normado`, `qkv`, `mlp_h`,
 *   `parc_ids`, `parc_vals`, `propostas_dev`), compartilhados no stream padrão FIFO entre todas as vagas;
 * - isolar em cada instância `ExecutorDFlash2HIP` (uma por vaga `k = 0..N-1`) seu anel KV circular SWA-2048
 *   (`k_cache_dev_[5]`, `v_cache_dev_[5]`), seu buffer contínuo `taps_brutos_dev_` (`[8, 5*H]`), sua janela preguiçosa
 *   privada `taps_pendentes_dev_` (`[64, 5*H]`), seus controles/saídas de árvore `M = 8` e seus dois `hipGraphExec_t`
 *   vinculados à cauda privada INT8 da vaga `k`;
 * - propor árvores dinâmicas `M = 8` (`1×8` linear em alta confiança/código, `5+2` bifurcada ou `4+2+2` `top-2` em
 *   prosa/baixa margem) via `dflash2_seletor_arvore_m8_w32` (verificadas com `δ = 0` sobre a avaliação da cabeça do alvo);
 * - encadear na GPU (`encadear_pos_verify_gpu`) a ponte `ponte_verify_t8_para_dflash2_t8` + `grafo_ctx_exec_` +
 *   `grafo_propor_exec_` antes da espera de CPU/IPC Python, eliminando o vão host-GPU entre passos consecutivos.
 *
 * @package megakernel.host_win
 * @llmdoc Quando `dflash2_pesos` está vazio, nenhum recurso DFlash2 é instanciado (`0 B` de VRAM).
 */
#pragma once

#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include "modo_serve.h"
#include "carregador_dflash2.h"
#include "../native/gfx1151/prefill_denso/envio_fluxo.h"
#include "../native/gfx1151/dflash2/contratos_dflash2.h"
#include "../native/gfx1151/dflash2/kernels_dflash2.h"

namespace megakernel::host_win {

/**
 * Converte erro HIP em exceção explícita com contexto do DFlash2.
 *
 * @param err código HIP
 * @param etapa descrição em inglês (`en-US`) da operação
 * @return void
 * @throws std::runtime_error quando `err != hipSuccess`
 * @llmdoc Centraliza a verificação fail-loud das chamadas HIP do proponente DFlash2.
 */
inline void exigir_hip_dflash2(hipError_t err, const char* etapa) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("DFlash2 (") + etapa + "): " + hipGetErrorString(err));
    }
}

/** Vínculos residentes da cabeça MXFP4 comum + cauda privada INT8 do prompt da vaga para `ExecutorDFlash2HIP`. */
struct VinculosCabecaMXFP4DFlash2 {
    const uint8_t* peso_mx = nullptr;
    const uint8_t* escala_e8m0 = nullptr;
    const int32_t* mapa_mx = nullptr;
    int32_t linhas_mx = 0;
    const int8_t* cauda_peso = nullptr;
    const float* cauda_escala = nullptr;
    const int32_t* cauda_mapa = nullptr;
    int32_t cauda_linhas = 0;
};

/**
 * Recursos imutáveis de pesos e scratch de prefill/decode do DFlash2 alocados uma única vez e compartilhados entre as vagas.
 *
 * @llmdoc Todos os lançamentos das vagas ocorrem em série FIFO no stream padrão (`nullptr`), permitindo reutilizar os
 *   buffers temporários sem colisão entre vagas, enquanto SWA-2048 e taps ficam privados em cada `ExecutorDFlash2HIP`.
 */
struct RecursosCompartilhadosDFlash2HIP {
    BancoPesosDFlash2GPU banco_pesos{};

    uint16_t* ctx_fc_dev = nullptr;
    uint16_t* ctx_norm_dev = nullptr;
    uint16_t* kv_ctx_proj_dev = nullptr;
    uint16_t* taps_prefill_dev = nullptr;
    uint16_t* ctx_fc_prefill_dev = nullptr;
    uint16_t* kv_ctx_prefill_dev = nullptr;

    uint16_t* residual_dev = nullptr;
    uint16_t* normado_dev = nullptr;
    uint16_t* conv_din_dev = nullptr;
    uint16_t* conv_pre_dev = nullptr;
    uint16_t* qkv_dev = nullptr;
    uint16_t* attn_out_dev = nullptr;
    uint16_t* sub_out_dev = nullptr;
    uint16_t* mlp_h_dev = nullptr;

    uint16_t* seletor_h_dev = nullptr;
    int32_t* parc_ids_dev = nullptr;
    float* parc_vals_dev = nullptr;
    int32_t* propostas_dev = nullptr;

    /**
     * Carrega os pesos MXFP4 do DFlash2 e aloca uma única vez todos os buffers temporários compartilhados.
     *
     * @param dir_checkpoint pasta com `manifest.json` / `config.json` e `model.safetensors`
     * @param embed_peso `embed_tokens` INT8 residente do modelo alvo
     * @param embed_escala `embed_tokens` F32 residente do modelo alvo
     * @throws std::runtime_error erro de leitura do checkpoint ou de alocação HIP
     * @llmdoc Desfaz todas as alocações parciais via `liberar()` caso qualquer etapa falhe.
     */
    RecursosCompartilhadosDFlash2HIP(const std::filesystem::path& dir_checkpoint,
                                     const int8_t* embed_peso,
                                     const float* embed_escala) {
        using namespace dflash2;
        banco_pesos.carregar(dir_checkpoint, embed_peso, embed_escala);
        auto alloc = [](void** p, size_t bytes, const char* nome) {
            exigir_hip_dflash2(hipMalloc(p, bytes), nome);
        };
        try {
            alloc(reinterpret_cast<void**>(&ctx_fc_dev), size_t(BLOCO_T_DF2) * size_t(OCULTO_DF2) * 2u, "ctx_fc");
            alloc(reinterpret_cast<void**>(&ctx_norm_dev), size_t(BLOCO_T_DF2) * size_t(OCULTO_DF2) * 2u, "ctx_norm");
            alloc(reinterpret_cast<void**>(&kv_ctx_proj_dev),
                  size_t(CAMADAS_DF2) * size_t(BLOCO_T_DF2) * size_t(DIM_KV_CTX_DF2) * 2u, "kv_ctx");

            alloc(reinterpret_cast<void**>(&taps_prefill_dev),
                  size_t(JANELA_SWA_DF2) * size_t(DIM_CONTEXTO_DF2) * 2u, "taps_prefill");
            alloc(reinterpret_cast<void**>(&ctx_fc_prefill_dev),
                  size_t(JANELA_SWA_DF2) * size_t(OCULTO_DF2) * 2u, "ctx_fc_prefill");
            alloc(reinterpret_cast<void**>(&kv_ctx_prefill_dev),
                  size_t(JANELA_SWA_DF2) * size_t(DIM_KV_CTX_DF2) * 2u, "kv_ctx_prefill");

            alloc(reinterpret_cast<void**>(&residual_dev), size_t(BLOCO_T_DF2) * size_t(OCULTO_DF2) * 2u, "residual");
            alloc(reinterpret_cast<void**>(&normado_dev), size_t(BLOCO_T_DF2) * size_t(OCULTO_DF2) * 2u, "normed");
            alloc(reinterpret_cast<void**>(&conv_din_dev), size_t(BLOCO_T_DF2) * size_t(CONV_PROJ_N_DF2) * 2u,
                  "conv_din");
            alloc(reinterpret_cast<void**>(&conv_pre_dev), size_t(BLOCO_T_DF2) * size_t(OCULTO_DF2) * 2u, "conv_pre");
            alloc(reinterpret_cast<void**>(&qkv_dev), size_t(BLOCO_T_DF2) * size_t(DIM_QKV_DF2) * 2u, "qkv");
            alloc(reinterpret_cast<void**>(&attn_out_dev), size_t(BLOCO_T_DF2) * size_t(DIM_Q_DF2) * 2u, "attn_out");
            alloc(reinterpret_cast<void**>(&sub_out_dev), size_t(BLOCO_T_DF2) * size_t(OCULTO_DF2) * 2u, "sub_out");
            alloc(reinterpret_cast<void**>(&mlp_h_dev), size_t(BLOCO_T_DF2) * size_t(INTERMEDIARIA_DF2) * 2u, "mlp_h");

            alloc(reinterpret_cast<void**>(&seletor_h_dev), size_t(BLOCO_T_DF2) * size_t(SELETOR_RANK_DF2) * 2u,
                  "sel_h");
            alloc(reinterpret_cast<void**>(&parc_ids_dev),
                  size_t(DF2_CABECA_BLOCOS_MAX_MX) * size_t(GAMMA_DF2) * size_t(SELETOR_TOPK_DF2) * sizeof(int32_t),
                  "parc_ids");
            alloc(reinterpret_cast<void**>(&parc_vals_dev),
                  size_t(DF2_CABECA_BLOCOS_MAX_MX) * size_t(GAMMA_DF2) * size_t(SELETOR_TOPK_DF2) * sizeof(float),
                  "parc_vals");
            alloc(reinterpret_cast<void**>(&propostas_dev), size_t(GAMMA_DF2) * sizeof(int32_t), "proposals_dev");
        } catch (...) {
            liberar();
            throw;
        }
    }

    RecursosCompartilhadosDFlash2HIP(const RecursosCompartilhadosDFlash2HIP&) = delete;
    RecursosCompartilhadosDFlash2HIP& operator=(const RecursosCompartilhadosDFlash2HIP&) = delete;

    /**
     * Libera os buffers temporários compartilhados; `banco_pesos` libera seus pesos no destrutor próprio.
     *
     * @llmdoc Destrutor RAII sem exceções.
     */
    ~RecursosCompartilhadosDFlash2HIP() { liberar(); }

    /**
     * Libera idempotentemente os buffers device compartilhados.
     *
     * @return void
     * @llmdoc Zera cada ponteiro após `hipFree` para permitir chamada tanto em erro de construção quanto no destrutor.
     */
    void liberar() noexcept {
        auto free_dev = [](auto*& p) noexcept {
            if (p) {
                (void)hipFree(p);
                p = nullptr;
            }
        };
        free_dev(ctx_fc_dev);
        free_dev(ctx_norm_dev);
        free_dev(kv_ctx_proj_dev);
        free_dev(taps_prefill_dev);
        free_dev(ctx_fc_prefill_dev);
        free_dev(kv_ctx_prefill_dev);
        free_dev(residual_dev);
        free_dev(normado_dev);
        free_dev(conv_din_dev);
        free_dev(conv_pre_dev);
        free_dev(qkv_dev);
        free_dev(attn_out_dev);
        free_dev(sub_out_dev);
        free_dev(mlp_h_dev);
        free_dev(seletor_h_dev);
        free_dev(parc_ids_dev);
        free_dev(parc_vals_dev);
        free_dev(propostas_dev);
    }
};

/**
 * Executor HIP por vaga do proponente DFlash2 com SWA-2048 privado, proposta de árvore `M = 8` (`top-2`) e
 * encadeamento GPU pós-verify (`0,00 ms` de vão host-GPU).
 *
 * @llmdoc Cada vaga possui sua própria instância de `ExecutorDFlash2HIP` com caches SWA-2048, espelhos fixados
 *   (`hipHostMalloc`) e grafos HIP privados, compartilhando apenas `RecursosCompartilhadosDFlash2HIP`.
 */
class ExecutorDFlash2HIP final : public ExecutorDFlash2Serve {
    /// Capacidade por vaga para acumular taps brutos preguiçosos durante `MTP3_AGUARDANDO` sem colidir entre vagas (`512` linhas <= `JANELA_SWA_DF2`, `~10 MiB`, evitando descarregar `grafo_ctx` no meio de decodes `B=1..B=4`).
    static constexpr int32_t JANELA_PENDENTE_MTP3 = 512;
    /// Capacidade do anel fixado (`hipHostMalloc`) de snapshots `EstadoSWADeviceDF2` desta vaga (`8 × 12 B = 96 B`).
    static constexpr size_t ANEL_SWA_HOST = 8u;

    /**
     * Devolve a política `ConfigHistereseDFlash2` calibrada pelo breakeven físico medido do modelo alvo.
     *
     * @return dflash2::ConfigHistereseDFlash2 política reativa `DFlash2 ↔ MTP3`
     * @llmdoc No Qwen4-35B-A3B, o MTP3 nativo co-treinado (`100% MXFP4 + Delta-E8M0` + `ABERTURA-ANTECIPADA`) entrega
     *   `~3,23 tok/passo` (`74,4%` em código) num passo `M=4`, enquanto o passo `M=8` DFlash2 + re-draft MTP custa
     *   `~1,80×` por passo (`breakeven ≈ 5,81 tok/passo`); por isso exige rajada `3×(3/3)` para sondar e `AL >= 6,00`
     *   (`>= 6` tokens na sonda inicial) para permanecer ativo sem jamais desacelerar código geral ou prosa.
     */
    static dflash2::ConfigHistereseDFlash2 config_histerese_dflash2_modelo() noexcept {
        dflash2::ConfigHistereseDFlash2 cfg{};
#if defined(MK395_MODELO_QWEN4_35B_A3B)
        cfg.al_min = 6.00f;
        cfg.janela_min = 3;
        cfg.baixos_saida = 1;
        cfg.cooldown_base = 24;
        cfg.cooldown_max = 128;
        cfg.streak_abertura = 3;
        cfg.streak_reentrada = 4;
        cfg.piso_sonda_inicial = 5;
        cfg.piso_passo_baixo = 4;
#endif
        return cfg;
    }

public:
    /**
     * Constrói o executor privado de uma vaga reutilizando `RecursosCompartilhadosDFlash2HIP`.
     *
     * @param recursos pesos e buffers compartilhados do DFlash2
     * @param cab_mx vínculos da base MXFP4 (65.536 linhas) e da cauda privada INT8 do prompt desta vaga
     * @throws std::runtime_error falha de alocação ou captura de grafo HIP
     * @llmdoc Aloca todos os espelhos de controle em memória fixada (`hipHostMalloc`) — incluindo `swa_host_` —
     *   e captura antecipadamente os dois grafos HIP da vaga.
     */
    ExecutorDFlash2HIP(std::shared_ptr<RecursosCompartilhadosDFlash2HIP> recursos,
                       const VinculosCabecaMXFP4DFlash2& cab_mx)
        : rec_(std::move(recursos)), cab_mx_(cab_mx) {
        using namespace dflash2;
        if (!rec_) throw std::runtime_error("DFlash2: null shared resources");

        auto alloc = [](void** p, size_t bytes, const char* nome) {
            exigir_hip_dflash2(hipMalloc(p, bytes), nome);
        };

        try {
            // Buffer privado de captura contínua dos 5 taps HC [8, 5*H] BF16 desta vaga (160–200 KiB).
            alloc(reinterpret_cast<void**>(&taps_brutos_dev_), size_t(BLOCO_T_DF2) * size_t(DIM_CONTEXTO_DF2) * 2u,
                  "slot_taps");
            // Janela preguiçosa privada para acumular taps MTP3 sem interferência de outras vagas em B2..B4.
            alloc(reinterpret_cast<void**>(&taps_pendentes_dev_),
                  size_t(JANELA_PENDENTE_MTP3) * size_t(DIM_CONTEXTO_DF2) * 2u, "slot_pending_taps");

            // Cache KV circular SWA-2048 privado nas 5 camadas (~10,31 MiB por vaga).
            const size_t bytes_kv_cam = size_t(ANEL_SWA_DF2) * size_t(CABECAS_KV_DF2) * size_t(HEAD_DIM_DF2) * 2u;
            for (int c = 0; c < CAMADAS_DF2; ++c) {
                alloc(reinterpret_cast<void**>(&k_cache_dev_[c]), bytes_kv_cam, "slot_k_cache");
                alloc(reinterpret_cast<void**>(&v_cache_dev_[c]), bytes_kv_cam, "slot_v_cache");
            }

            alloc(reinterpret_cast<void**>(&ctrl_ctx_dev_), sizeof(ControlePassoDFlash2Dev), "ctrl_ctx_dev");
            alloc(reinterpret_cast<void**>(&ctrl_propor_dev_), sizeof(ControlePassoDFlash2Dev), "ctrl_propose_dev");
            alloc(reinterpret_cast<void**>(&swa_dev_), sizeof(EstadoSWADeviceDF2), "swa_dev");
            alloc(reinterpret_cast<void**>(&arvore_dev_), sizeof(SaidaArvoreDFlash2Dev), "tree_dev");

            exigir_hip_dflash2(hipHostMalloc(reinterpret_cast<void**>(&ctrl_ctx_host_), sizeof(ControlePassoDFlash2Dev)),
                               "ctrl_ctx_host");
            exigir_hip_dflash2(
                hipHostMalloc(reinterpret_cast<void**>(&ctrl_propor_host_), sizeof(ControlePassoDFlash2Dev)),
                "ctrl_propose_host");
            exigir_hip_dflash2(
                hipHostMalloc(reinterpret_cast<void**>(&swa_host_),
                              ANEL_SWA_HOST * sizeof(EstadoSWADeviceDF2)),
                "swa_host");
            exigir_hip_dflash2(
                hipHostMalloc(reinterpret_cast<void**>(&propostas_host_), size_t(GAMMA_DF2) * sizeof(int32_t)),
                "proposals_host");
            exigir_hip_dflash2(
                hipHostMalloc(reinterpret_cast<void**>(&arvore_host_), sizeof(SaidaArvoreDFlash2Dev)),
                "tree_host");
            exigir_hip_dflash2(hipEventCreateWithFlags(&ev_encadeado_, hipEventDisableTiming), "chained_event");

            std::memset(ctrl_ctx_host_, 0, sizeof(ControlePassoDFlash2Dev));
            std::memset(ctrl_propor_host_, 0, sizeof(ControlePassoDFlash2Dev));
            std::memset(swa_host_, 0, ANEL_SWA_HOST * sizeof(EstadoSWADeviceDF2));
            std::memset(arvore_host_, 0, sizeof(SaidaArvoreDFlash2Dev));
            cauda_linhas_ativas_ = cab_mx_.cauda_linhas;
            ctrl_propor_host_->cauda_linhas = cauda_linhas_ativas_;
            exigir_hip_dflash2(hipMemcpy(ctrl_ctx_dev_, ctrl_ctx_host_, sizeof(ControlePassoDFlash2Dev),
                                         hipMemcpyHostToDevice),
                               "ctrl_ctx_init");
            exigir_hip_dflash2(hipMemcpy(ctrl_propor_dev_, ctrl_propor_host_, sizeof(ControlePassoDFlash2Dev),
                                         hipMemcpyHostToDevice),
                               "ctrl_propose_init");
            sincronizar_swa_device_();

            capturar_grafos();
        } catch (...) {
            liberar_recursos();
            throw;
        }
    }

    /**
     * Construtor de conveniência para instância única (aloca internamente `RecursosCompartilhadosDFlash2HIP`).
     *
     * @param dir_checkpoint pasta do checkpoint DFlash2
     * @param embed_peso `embed_tokens` INT8 residente do alvo
     * @param embed_escala `embed_tokens` F32 residente do alvo
     * @param cab_mx vínculos da cabeça MXFP4 + cauda privada INT8
     * @llmdoc Delega integralmente ao construtor principal criando um `RecursosCompartilhadosDFlash2HIP` dedicado.
     */
    ExecutorDFlash2HIP(const std::filesystem::path& dir_checkpoint,
                       const int8_t* embed_peso,
                       const float* embed_escala,
                       const VinculosCabecaMXFP4DFlash2& cab_mx)
        : ExecutorDFlash2HIP(
              std::make_shared<RecursosCompartilhadosDFlash2HIP>(dir_checkpoint, embed_peso, embed_escala), cab_mx) {}

    ExecutorDFlash2HIP(const ExecutorDFlash2HIP&) = delete;
    ExecutorDFlash2HIP& operator=(const ExecutorDFlash2HIP&) = delete;

    /**
     * Libera grafos, memória fixada e VRAM privada desta vaga.
     *
     * @llmdoc Sincroniza o fluxo padrão antes de liberar os espelhos fixados e os buffers device da vaga.
     */
    ~ExecutorDFlash2HIP() override { liberar_recursos(); }

    /**
     * Ponteiro device privado `[8, 5*H]` BF16 onde verify T=4 e verify T=8 gravam os 5 taps HC desta vaga.
     *
     * @return uint16_t* buffer device privado desta vaga
     * @llmdoc Isolado por vaga para que capturas concorrentes em `B = 2..4` nunca sobrescrevam outra sequência.
     */
    uint16_t* buffer_taps_brutos() const noexcept { return taps_brutos_dev_; }

    /**
     * Ponteiro device compartilhado `[2048, 5*H]` BF16 onde o prefill grande grava a cauda `<= 2048` dos 5 taps HC.
     *
     * @return uint16_t* buffer device compartilhado de taps do prefill
     * @llmdoc Consumido imediatamente por `injetar_contexto_prefill` no mesmo fluxo FIFO antes de outra vaga prefillar.
     */
    uint16_t* buffer_taps_prefill() const noexcept { return rec_ ? rec_->taps_prefill_dev : nullptr; }

    /**
     * Acesso mutável ao controlador de histerese `DFlash2 ↔ MTP3` e cursor SWA-2048 desta vaga.
     *
     * @return dflash2::ControladorHistereseDFlash2& controlador da vaga
     * @llmdoc Estado lógico em CPU espelhado em `swa_dev_` por `sincronizar_swa_device_`.
     */
    dflash2::ControladorHistereseDFlash2& histerese() noexcept { return histerese_; }

    /**
     * Acesso constante ao controlador de histerese `DFlash2 ↔ MTP3` e cursor SWA-2048 desta vaga.
     *
     * @return const dflash2::ControladorHistereseDFlash2& controlador da vaga
     * @llmdoc Consulta sem efeitos colaterais.
     */
    const dflash2::ControladorHistereseDFlash2& histerese() const noexcept { return histerese_; }

    /**
     * Reinicia estado lógico e zera o anel SWA-2048 desta vaga para abertura a partir da posição 0.
     *
     * @return void
     * @llmdoc Descarta proposta encadeada pendente e publica o cursor zerado em `swa_dev_` via `swa_host_`.
     */
    void resetar_requisicao() override {
        descartar_proposta_encadeada();
        histerese_.resetar_requisicao();
        pos_pendente_ini_ = 0;
        pendentes_mtp3_ = 0;
        sincronizar_swa_device_();
    }

    /**
     * Encerra a requisição corrente descarregando eventuais taps MTP3 pendentes e voltando a `MTP3_AGUARDANDO`
     * sem descartar o prefixo SWA-2048 válido (para `retomar_prefixo(G)` reaproveitar em O(1)).
     *
     * @return void
     * @llmdoc Preserva o histórico KV já projetado no anel circular privado da vaga.
     */
    void encerrar_requisicao() override {
        descartar_proposta_encadeada();
        if (pendentes_mtp3_ > 0 && histerese_.pos_ctx_valido() > 0) descarregar_taps_pendentes();
        histerese_.encerrar_requisicao();
        pos_pendente_ini_ = 0;
        pendentes_mtp3_ = 0;
        sincronizar_swa_device_();
    }

    /**
     * Aplica rewind O(1) no cursor lógico do anel SWA-2048 e ajusta o buffer lazy de taps pendentes.
     *
     * @param nova_pos nova posição absoluta válida
     * @return bool true se o histórico anterior segue intacto no anel SWA-2048
     * @llmdoc Ajusta primeiro a janela preguiçosa `taps_pendentes_dev_` quando `nova_pos` cai dentro dela.
     */
    bool recuar_swa(int32_t nova_pos) override {
        descartar_proposta_encadeada();
        if (pendentes_mtp3_ > 0) {
            if (nova_pos >= pos_pendente_ini_ && nova_pos <= pos_pendente_ini_ + pendentes_mtp3_) {
                pendentes_mtp3_ = nova_pos - pos_pendente_ini_;
                sincronizar_swa_device_();
                return true;
            }
            pendentes_mtp3_ = 0;
            pos_pendente_ini_ = 0;
        }
        const bool ok = histerese_.recuar_swa(nova_pos);
        sincronizar_swa_device_();
        return ok;
    }

    /** @copydoc ExecutorDFlash2Serve::usar_dflash2 */
    bool usar_dflash2() const override { return histerese_.usar_dflash2(); }

    /** @copydoc ExecutorDFlash2Serve::pode_ativar_passo */
    bool pode_ativar_passo(int32_t streak_alta) const override { return histerese_.pode_ativar_passo(streak_alta); }

    /** @copydoc ExecutorDFlash2Serve::ativar_por_streak */
    void ativar_por_streak() override {
        if (!histerese_.pode_ativar_por_streak()) return;
        descarregar_taps_pendentes();
        histerese_.ativar_por_streak();
    }

    /** @copydoc ExecutorDFlash2Serve::contexto_alinhado */
    bool contexto_alinhado(int32_t pos_esperada) const override {
        if (pos_esperada <= 0) return false;
        if (pendentes_mtp3_ > 0) {
            if (histerese_.pos_ctx_valido() > 0 && pos_pendente_ini_ > histerese_.pos_ctx_valido()) return false;
            return (pos_pendente_ini_ + pendentes_mtp3_) == pos_esperada;
        }
        return histerese_.pos_ctx_valido() == pos_esperada && histerese_.pos_ctx_valido() > histerese_.pos_ctx_base();
    }

    /** @copydoc ExecutorDFlash2Serve::sair_ativo_sem_penalidade */
    void sair_ativo_sem_penalidade() override {
        descartar_proposta_encadeada();
        histerese_.sair_ativo_sem_penalidade();
    }

    /**
     * Descarrega em um único lote GEMM MXFP4 os taps brutos acumulados em `taps_pendentes_dev_` durante `MTP3_AGUARDANDO`.
     *
     * @return void
     * @throws std::runtime_error erro HIP
     * @llmdoc Amortiza a projeção `fc` + `kv_ctx` dos passos MTP3 em um único despacho de prefill quando o DFlash2 reativa.
     */
    void descarregar_taps_pendentes() override {
        if (pendentes_mtp3_ <= 0) return;
        const int32_t pos = pos_pendente_ini_;
        const int32_t n = pendentes_mtp3_;
        pos_pendente_ini_ = 0;
        pendentes_mtp3_ = 0;
        injetar_contexto_de_fonte_(taps_pendentes_dev_, pos, n);
    }

    /**
     * Registra os `n_acc` tokens comprometidos após verify: injeta via HIP Graph quando `DFLASH2_ATIVO` ou
     * acumula no buffer privado `taps_pendentes_dev_` da vaga durante `MTP3_AGUARDANDO`.
     *
     * @param pos_ctx posição absoluta do primeiro token comprometido
     * @param n_acc quantidade de tokens comprometidos (`1..8`)
     * @return void
     * @llmdoc Descarrega automaticamente a janela preguiçosa se houver descontinuidade de posição ou se exceder 64 tokens.
     */
    void injetar_contexto_pos_verify(int32_t pos_ctx, int32_t n_acc) override {
        using namespace dflash2;
        if (n_acc <= 0) return;
        const int32_t n_ef = std::min(n_acc, int32_t(BLOCO_T_DF2));
        if (histerese_.usar_dflash2()) {
            if (pendentes_mtp3_ > 0) descarregar_taps_pendentes();
            enfileirar_injecao_contexto(pos_ctx, n_ef, nullptr);
            return;
        }
        if (pendentes_mtp3_ > 0 &&
            (pos_ctx != pos_pendente_ini_ + pendentes_mtp3_ || pendentes_mtp3_ + n_ef > JANELA_PENDENTE_MTP3)) {
            descarregar_taps_pendentes();
        }
        if (pendentes_mtp3_ == 0) pos_pendente_ini_ = pos_ctx;
        uint16_t* dst = taps_pendentes_dev_ + size_t(pendentes_mtp3_) * size_t(DIM_CONTEXTO_DF2);
        const size_t bytes = size_t(n_ef) * size_t(DIM_CONTEXTO_DF2) * sizeof(uint16_t);
        exigir_hip_dflash2(hipMemcpyAsync(dst, taps_brutos_dev_, bytes, hipMemcpyDeviceToDevice, nullptr),
                           "accumulate mtp3 taps D2D");
        pendentes_mtp3_ += n_ef;
    }

    /**
     * Semeia o anel SWA-2048 privado da vaga com até `JANELA_SWA_DF2` (2048) tokens da cauda do prefill já capturados
     * em `rec_->taps_prefill_dev`.
     *
     * @param pos_inicio posição absoluta do primeiro token presente em `taps_prefill_dev`
     * @param n_tokens número de tokens da cauda (`1..2048`)
     * @return void
     * @llmdoc Chamado ao concluir o prefill grande da vaga antes do primeiro passo especulativo.
     */
    void injetar_contexto_prefill(int32_t pos_inicio, int32_t n_tokens) override {
        if (n_tokens <= 0) return;
        injetar_contexto_de_fonte_(rec_->taps_prefill_dev, pos_inicio, n_tokens);
    }

    /** @copydoc ExecutorDFlash2Serve::registrar_passo_dflash2 */
    void registrar_passo_dflash2(int32_t tokens_comprometidos) override {
        (void)histerese_.registrar_passo_dflash2(tokens_comprometidos);
    }

    /** @copydoc ExecutorDFlash2Serve::registrar_passo_mtp3 */
    void registrar_passo_mtp3() override { (void)histerese_.registrar_passo_mtp3(); }

    /** @copydoc ExecutorDFlash2Serve::propor_bloco_t8 */
    void propor_bloco_t8(int32_t ancora_id, int32_t pos_bloco, int32_t* propostas_out,
                         const std::function<void()>& durante_gpu = {}) override {
        TopologiaArvoreM8Serve topo{};
        propor_arvore_t8(ancora_id, pos_bloco, propostas_out, topo, durante_gpu);
    }

    /** @copydoc ExecutorDFlash2Serve::propor_arvore_t8 */
    void propor_arvore_t8(int32_t ancora_id, int32_t pos_bloco, int32_t* propostas_out,
                          TopologiaArvoreM8Serve& topologia_out,
                          const std::function<void()>& durante_gpu = {}) override {
        propor_arvore_t8_fluxo(ancora_id, pos_bloco, propostas_out, topologia_out, nullptr, durante_gpu);
    }

    /** @copydoc ExecutorDFlash2Serve::encadear_pos_verify_gpu */
    bool encadear_pos_verify_gpu(int32_t pos_verify, const void* sai_verify_dev) override {
        if (!sai_verify_dev) return false;
        descartar_proposta_encadeada();
        if (pendentes_mtp3_ > 0) descarregar_taps_pendentes();
        hipLaunchKernelGGL(
            dflash2::ponte_verify_t8_para_dflash2_t8, dim3(1u), dim3(32u), 0, nullptr, pos_verify,
            static_cast<const lote_real_m16::SaidasVerifyAdaptativoB1*>(sai_verify_dev),
            swa_dev_, ctrl_ctx_dev_, ctrl_propor_dev_);
        exigir_hip_dflash2(hipGetLastError(), "verify_t8_to_dflash2_t8 bridge");
        exigir_hip_dflash2(hipGraphLaunch(grafo_ctx_exec_, nullptr), "chain ctx graph launch");
        exigir_hip_dflash2(hipGraphLaunch(grafo_propor_exec_, nullptr), "chain propose graph launch");
        exigir_hip_dflash2(
            hipMemcpyAsync(arvore_host_, arvore_dev_, sizeof(dflash2::SaidaArvoreDFlash2Dev),
                           hipMemcpyDeviceToHost, nullptr),
            "chain tree D2H");
        exigir_hip_dflash2(hipEventRecord(ev_encadeado_, nullptr), "chain event record");
        proposta_encadeada_pendente_ = true;
        ancora_encadeada_ = -1;
        pos_encadeada_ = -1;
        return true;
    }

    /** @copydoc ExecutorDFlash2Serve::confirmar_injecao_encadeada */
    void confirmar_injecao_encadeada(int32_t pos_ctx, int32_t n_acc, int32_t prox_ancora) override {
        if (n_acc <= 0) return;
        const int32_t n_ef = std::min(n_acc, int32_t(dflash2::BLOCO_T_DF2));
        histerese_.registrar_injecao_ctx(pos_ctx, n_ef);
        if (proposta_encadeada_pendente_) {
            ancora_encadeada_ = prox_ancora;
            pos_encadeada_ = pos_ctx + n_ef;
        }
    }

    /** @copydoc ExecutorDFlash2Serve::coletar_arvore_encadeada_t8 */
    bool coletar_arvore_encadeada_t8(int32_t ancora_id, int32_t pos_bloco, int32_t* propostas_out,
                                     TopologiaArvoreM8Serve& topologia_out,
                                     const std::function<void()>& durante_gpu = {}) override {
        if (!proposta_encadeada_pendente_ || ancora_encadeada_ != ancora_id || pos_encadeada_ != pos_bloco ||
            !propostas_out || pendentes_mtp3_ > 0 || histerese_.pos_ctx_valido() != pos_bloco) {
            return false;
        }
        proposta_encadeada_pendente_ = false;
        ancora_encadeada_ = -1;
        pos_encadeada_ = -1;
        if (durante_gpu) durante_gpu();
        aguardar_evento_dflash2_("collect chained tree");
        std::memcpy(propostas_out, arvore_host_->propostas, size_t(dflash2::GAMMA_DF2) * sizeof(int32_t));
        copiar_topologia_para_serve_(arvore_host_->topologia, topologia_out);
        return true;
    }

    /** @copydoc ExecutorDFlash2Serve::descartar_proposta_encadeada */
    void descartar_proposta_encadeada() noexcept override {
        if (!proposta_encadeada_pendente_) return;
        proposta_encadeada_pendente_ = false;
        ancora_encadeada_ = -1;
        pos_encadeada_ = -1;
    }

    /** @copydoc ExecutorDFlash2Serve::topologia_garante_saida */
    bool topologia_garante_saida(const TopologiaArvoreM8Serve& topologia) const noexcept override {
        int32_t max_prof = 0;
        for (int32_t d : topologia.profundidade) {
            if (d > max_prof) max_prof = d;
        }
        return histerese_.garante_saida_por_teto(max_prof + 1, topologia.eh_arvore != 0);
    }

    /**
     * Injeta no anel KV SWA-2048 privado da vaga os `n_acc` (`1..8`) tokens comprometidos cujos 5 taps foram gravados em
     * `buffer_taps_brutos()` durante o verify anterior.
     *
     * @param pos_ctx posição absoluta do primeiro token comprometido no verify anterior
     * @param n_acc quantidade de tokens comprometidos (`1..8`)
     * @param fluxo stream HIP (`nullptr` = fluxo padrão)
     * @return void
     * @llmdoc Usa exclusivamente espelhos fixados (`ctrl_ctx_host_` e `swa_host_`) para as cópias assíncronas H2D.
     */
    void enfileirar_injecao_contexto(int32_t pos_ctx, int32_t n_acc, hipStream_t fluxo = nullptr) {
        if (n_acc <= 0) return;
        descartar_proposta_encadeada();
        const int32_t n_ef = std::min(n_acc, int32_t(dflash2::BLOCO_T_DF2));
        ctrl_ctx_host_->pos_ctx = pos_ctx;
        ctrl_ctx_host_->n_acc = n_ef;
        histerese_.registrar_injecao_ctx(pos_ctx, n_ef);
        ctrl_ctx_host_->pos_ctx_validos = histerese_.pos_ctx_valido();
        ctrl_ctx_host_->pos_ctx_base = histerese_.pos_ctx_base();
        exigir_hip_dflash2(hipMemcpyAsync(ctrl_ctx_dev_, ctrl_ctx_host_, sizeof(dflash2::ControlePassoDFlash2Dev),
                                          hipMemcpyHostToDevice, fluxo),
                           "inject_ctx ctrl H2D");
        sincronizar_swa_device_(fluxo);
        exigir_hip_dflash2(hipGraphLaunch(grafo_ctx_exec_, fluxo), "inject_ctx graph launch");
    }

    /**
     * Executa 1 passo completo do proponente DFlash2 (`T = 8`, corpo MXFP4 + cabeça podada + `dflash2_seletor_arvore_m8_w32`)
     * em 1 `hipGraphLaunch` e devolve os 7 IDs propostos + topologia dinâmica de árvore `M = 8`.
     *
     * @param ancora_id token âncora na posição `pos_bloco`
     * @param pos_bloco posição absoluta da âncora
     * @param propostas_out saída de 7 IDs propostos `int32_t[7]`
     * @param topologia_out saída da topologia DFS (`1×8`, `5+2` ou `4+2+2` `top-2`)
     * @param fluxo stream HIP (`nullptr` = fluxo padrão)
     * @param durante_gpu trabalho opcional de CPU executado entre o envio à GPU e a espera
     * @return void
     * @throws std::runtime_error buffer de saída nulo, anel SWA desalinhado ou erro HIP
     * @llmdoc Sincroniza `fluxo` antes de retornar (inclusive no caminho de exceção de `durante_gpu`).
     */
    void propor_arvore_t8_fluxo(int32_t ancora_id, int32_t pos_bloco, int32_t* propostas_out,
                                TopologiaArvoreM8Serve& topologia_out,
                                hipStream_t fluxo = nullptr, const std::function<void()>& durante_gpu = {}) {
        if (!propostas_out) throw std::runtime_error("DFlash2: null proposals output buffer");
        descartar_proposta_encadeada();
        if (pendentes_mtp3_ > 0) descarregar_taps_pendentes();
        if (histerese_.pos_ctx_valido() != pos_bloco || histerese_.pos_ctx_valido() <= histerese_.pos_ctx_base()) {
            throw std::runtime_error(
                "DFlash2: tree proposal called with the SWA ring misaligned with block position");
        }
        ctrl_propor_host_->ancora_id = ancora_id;
        ctrl_propor_host_->pos_bloco = pos_bloco;
        ctrl_propor_host_->pos_ctx_validos = histerese_.pos_ctx_valido();
        ctrl_propor_host_->pos_ctx_base = histerese_.pos_ctx_base();
        ctrl_propor_host_->cauda_linhas = cauda_linhas_ativas_;

        exigir_hip_dflash2(hipMemcpyAsync(ctrl_propor_dev_, ctrl_propor_host_, sizeof(dflash2::ControlePassoDFlash2Dev),
                                          hipMemcpyHostToDevice, fluxo),
                           "propose ctrl H2D");
        exigir_hip_dflash2(hipGraphLaunch(grafo_propor_exec_, fluxo), "propose graph launch");
        exigir_hip_dflash2(hipMemcpyAsync(arvore_host_, arvore_dev_, sizeof(dflash2::SaidaArvoreDFlash2Dev),
                                          hipMemcpyDeviceToHost, fluxo),
                           "propose tree D2H");
        exigir_hip_dflash2(hipEventRecord(ev_encadeado_, fluxo), "propose event record");
        prefill_denso::enviar_fluxo_sem_espera(fluxo);
        if (durante_gpu) {
            try {
                durante_gpu();
            } catch (...) {
                (void)hipStreamSynchronize(fluxo);
                throw;
            }
        }
        aguardar_evento_dflash2_("propose tree");
        std::memcpy(propostas_out, arvore_host_->propostas, size_t(dflash2::GAMMA_DF2) * sizeof(int32_t));
        copiar_topologia_para_serve_(arvore_host_->topologia, topologia_out);
    }

    /**
     * Bytes de pesos residentes do DFlash2 (alocados uma única vez em `RecursosCompartilhadosDFlash2HIP`).
     *
     * @return size_t total de bytes de pesos na GPU
     * @llmdoc Valor compartilhado entre todas as vagas da sessão.
     */
    size_t bytes_pesos_gpu() const noexcept { return rec_ ? rec_->banco_pesos.bytes_gpu() : 0u; }

private:
    /**
     * Aguarda a conclusão de `ev_encadeado_` via `hipEventSynchronize` limpo, sem busy-spin em user-space nem
     * contenção de `hipEventQuery` no mutex interno de `amdhip64.dll` com a thread de submissão/progresso do ROCr.
     *
     * @param etapa rótulo em inglês (`en-US`) para diagnóstico de erro HIP
     * @return void
     * @throws std::runtime_error erro retornado por `hipEventSynchronize`
     * @llmdoc Preserva `0` alterações nos grafos GPU (`δ = 0`) e cobre tanto propostas encadeadas quanto entradas frias.
     */
    void aguardar_evento_dflash2_(const char* etapa) {
        exigir_hip_dflash2(hipEventSynchronize(ev_encadeado_), etapa);
    }
    /**
     * Copia `TopologiaArvoreM8` do espelho fixado para o descritor C++ puro `TopologiaArvoreM8Serve`.
     *
     * @param src topologia produzida na GPU
     * @param dst descritor de protocolo do host
     * @return void
     * @llmdoc Cópia campo a campo sem dependência de layout binário entre headers device e host.
     */
    static void copiar_topologia_para_serve_(const lote_real_m16::TopologiaArvoreM8& src,
                                             TopologiaArvoreM8Serve& dst) noexcept {
        for (size_t i = 0; i < 8u; ++i) {
            dst.pai[i] = src.pai[i];
            dst.profundidade[i] = src.profundidade[i];
            for (size_t r = 0; r < 8u; ++r) dst.anc_prof[i][r] = src.anc_prof[i][r];
            dst.slot_pilha_gdn[i] = src.slot_pilha_gdn[i];
            dst.fonte_pilha_gdn[i] = src.fonte_pilha_gdn[i];
        }
        dst.eh_arvore = src.eh_arvore;
    }

    /**
     * Mantém o espelho `swa_dev_` sincronizado com `histerese_` para a ponte `ponte_verify_t8_para_dflash2_t8`,
     * gravando o snapshot no buffer fixado (`hipHostMalloc`) `swa_host_` desta vaga (nunca em variável local na pilha).
     *
     * @param fluxo stream HIP (`nullptr` = fluxo padrão)
     * @return void
     * @throws std::runtime_error espelho fixado não alocado ou erro em `hipMemcpyAsync`
     * @llmdoc Avança circularmente entre `ANEL_SWA_HOST` slots de `swa_host_` para impedir uso de memória paginável de
     *   pilha e evitar sobrescrita de slot ainda em voo quando múltiplas atualizações SWA são enfileiradas no fluxo.
     */
    void sincronizar_swa_device_(hipStream_t fluxo = nullptr) {
        if (!swa_dev_) return;
        if (!swa_host_) throw std::runtime_error("DFlash2: pinned swa_host mirror not allocated");
        dflash2::EstadoSWADeviceDF2& snap = swa_host_[cursor_swa_host_];
        cursor_swa_host_ = (cursor_swa_host_ + 1u) % ANEL_SWA_HOST;
        snap.pos_ctx_valido = histerese_.pos_ctx_valido();
        snap.pos_ctx_base = histerese_.pos_ctx_base();
        snap.cauda_linhas = cauda_linhas_ativas_;
        exigir_hip_dflash2(
            hipMemcpyAsync(swa_dev_, &snap, sizeof(snap), hipMemcpyHostToDevice, fluxo),
            "sync swa_dev H2D");
    }

    /**
     * Projeta até `JANELA_SWA_DF2` tokens de `taps_fonte` (seja `rec_->taps_prefill_dev` ou `taps_pendentes_dev_`)
     * para o anel SWA-2048 privado desta vaga.
     *
     * @param taps_fonte ponteiro device `[n_tokens, 5*H]` BF16
     * @param pos_inicio posição absoluta do primeiro token
     * @param n_tokens número de tokens a projetar (`1..2048`)
     * @return void
     * @llmdoc Atualiza `histerese_` e publica o novo cursor em `swa_dev_` via `swa_host_` fixado.
     */
    void injetar_contexto_de_fonte_(const uint16_t* taps_fonte, int32_t pos_inicio, int32_t n_tokens) {
        using namespace dflash2;
        if (n_tokens <= 0 || !taps_fonte) return;
        descartar_proposta_encadeada();
        const int32_t n_ef = std::min(n_tokens, int32_t(JANELA_SWA_DF2));
        const uint32_t blocos_m = uint32_t((n_ef + 15) / 16);
        const auto& p = rec_->banco_pesos.pesos();
        auto blocos_n = [](int N, int ondas) -> uint32_t {
            return uint32_t((N + 16 * ondas - 1) / (16 * ondas));
        };

        hipLaunchKernelGGL((dflash2_gemm_mxfp4_prefill_w32<DIM_CONTEXTO_DF2, 8>),
                           dim3(blocos_n(OCULTO_DF2, 8), blocos_m), dim3(256), 0, nullptr,
                           p.fc_mxfp4.dados_u4, p.fc_mxfp4.escalas_e8m0, taps_fonte, OCULTO_DF2, n_ef,
                           rec_->ctx_fc_prefill_dev);
        hipLaunchKernelGGL(dflash2_rmsnorm_prefill_bf16_w32, dim3(uint32_t(n_ef)), dim3(256), 0, nullptr,
                           rec_->ctx_fc_prefill_dev, p.hidden_norm, rec_->ctx_fc_prefill_dev, n_ef);
        for (int c = 0; c < CAMADAS_DF2; ++c) {
            const auto& cam = p.camadas[c];
            hipLaunchKernelGGL((dflash2_gemm_mxfp4_prefill_w32<OCULTO_DF2, 4>),
                               dim3(blocos_n(DIM_KV_CTX_DF2, 4), blocos_m), dim3(128), 0, nullptr,
                               cam.kv_ctx_mxfp4.dados_u4, cam.kv_ctx_mxfp4.escalas_e8m0, rec_->ctx_fc_prefill_dev,
                               DIM_KV_CTX_DF2, n_ef, rec_->kv_ctx_prefill_dev);
            hipLaunchKernelGGL(dflash2_kv_ctx_prefill_norm_rope_scatter_w32,
                               dim3(uint32_t(n_ef), uint32_t(CABECAS_KV_DF2)), dim3(32), 0, nullptr,
                               rec_->kv_ctx_prefill_dev, cam.k_norm, k_cache_dev_[c], v_cache_dev_[c], pos_inicio,
                               n_ef);
        }
        exigir_hip_dflash2(hipGetLastError(), "inject prefill context");
        histerese_.registrar_injecao_ctx(pos_inicio, n_ef);
        sincronizar_swa_device_();
    }

    /**
     * Libera idempotentemente todos os grafos, eventos, memória fixada e VRAM privada desta vaga.
     *
     * @return void
     * @llmdoc Sincroniza o stream padrão antes de `hipHostFree`/`hipFree` para garantir que nenhum DMA assíncrono
     *   pendente leia `swa_host_` ou `ctrl_*_host_` durante a destruição.
     */
    void liberar_recursos() noexcept {
        descartar_proposta_encadeada();
        (void)hipStreamSynchronize(nullptr);
        auto destruir = [](hipGraph_t& g, hipGraphExec_t& ge) noexcept {
            if (ge) (void)hipGraphExecDestroy(ge);
            if (g) (void)hipGraphDestroy(g);
            ge = nullptr;
            g = nullptr;
        };
        destruir(grafo_ctx_, grafo_ctx_exec_);
        destruir(grafo_propor_, grafo_propor_exec_);
        if (ev_encadeado_) {
            (void)hipEventDestroy(ev_encadeado_);
            ev_encadeado_ = nullptr;
        }
        if (ctrl_ctx_host_) {
            (void)hipHostFree(ctrl_ctx_host_);
            ctrl_ctx_host_ = nullptr;
        }
        if (ctrl_propor_host_) {
            (void)hipHostFree(ctrl_propor_host_);
            ctrl_propor_host_ = nullptr;
        }
        if (swa_host_) {
            (void)hipHostFree(swa_host_);
            swa_host_ = nullptr;
        }
        cursor_swa_host_ = 0u;
        if (propostas_host_) {
            (void)hipHostFree(propostas_host_);
            propostas_host_ = nullptr;
        }
        if (arvore_host_) {
            (void)hipHostFree(arvore_host_);
            arvore_host_ = nullptr;
        }
        for (int c = 0; c < dflash2::CAMADAS_DF2; ++c) {
            if (k_cache_dev_[c]) {
                (void)hipFree(k_cache_dev_[c]);
                k_cache_dev_[c] = nullptr;
            }
            if (v_cache_dev_[c]) {
                (void)hipFree(v_cache_dev_[c]);
                v_cache_dev_[c] = nullptr;
            }
        }
        auto free_dev = [](auto*& p) noexcept {
            if (p) {
                (void)hipFree(p);
                p = nullptr;
            }
        };
        free_dev(taps_brutos_dev_);
        free_dev(taps_pendentes_dev_);
        free_dev(ctrl_ctx_dev_);
        free_dev(ctrl_propor_dev_);
        free_dev(swa_dev_);
        free_dev(arvore_dev_);
    }

    /**
     * Captura os grafos HIP privados desta vaga (`grafo_ctx_exec_` e `grafo_propor_exec_`).
     *
     * @return void
     * @throws std::runtime_error falha de captura ou instanciação HIP
     * @llmdoc Vincula nos nós capturados o anel SWA-2048 e a cauda privada INT8 pertencentes a esta vaga.
     */
    void capturar_grafos() {
        using namespace dflash2;
        const auto& p = rec_->banco_pesos.pesos();

        hipStream_t cap = nullptr;
        exigir_hip_dflash2(hipStreamCreateWithFlags(&cap, hipStreamNonBlocking), "create capture stream");
        bool em_captura = false;
        auto destruir_stream = [&]() {
            if (em_captura && cap) {
                hipGraph_t parcial = nullptr;
                (void)hipStreamEndCapture(cap, &parcial);
                if (parcial) (void)hipGraphDestroy(parcial);
                em_captura = false;
            }
            if (cap) (void)hipStreamDestroy(cap);
            cap = nullptr;
        };

        auto blocos_mxfp4 = [](int N, int ondas = 8) -> uint32_t {
            return uint32_t((N + 16 * ondas - 1) / (16 * ondas));
        };

        try {
            DescritorKvCtx5CamadasDF2 desc_ctx{};
            for (int c = 0; c < CAMADAS_DF2; ++c) {
                desc_ctx.w_u4[c] = p.camadas[c].kv_ctx_mxfp4.dados_u4;
                desc_ctx.esc_e8m0[c] = p.camadas[c].kv_ctx_mxfp4.escalas_e8m0;
                desc_ctx.k_norm[c] = p.camadas[c].k_norm;
                desc_ctx.k_cache[c] = k_cache_dev_[c];
                desc_ctx.v_cache[c] = v_cache_dev_[c];
            }

            // --- Grafo 1: Injeção dos 5 taps HC da vaga no seu anel SWA-2048 privado ---
            exigir_hip_dflash2(hipStreamBeginCapture(cap, hipStreamCaptureModeThreadLocal), "begin cap ctx");
            em_captura = true;
            hipLaunchKernelGGL((dflash2_gemm_mxfp4_splitk4_bf16_w32<DIM_CONTEXTO_DF2>),
                               dim3(uint32_t(OCULTO_DF2 / 16)), dim3(128), 0, cap,
                               p.fc_mxfp4.dados_u4, p.fc_mxfp4.escalas_e8m0, taps_brutos_dev_, OCULTO_DF2,
                               rec_->ctx_fc_dev, &ctrl_ctx_dev_->n_acc);
            hipLaunchKernelGGL(dflash2_rmsnorm_bf16_w32, dim3(uint32_t(BLOCO_T_DF2)), dim3(256), 0, cap,
                               rec_->ctx_fc_dev, p.hidden_norm, rec_->ctx_norm_dev, &ctrl_ctx_dev_->n_acc);
            hipLaunchKernelGGL((dflash2_gemm_kv_ctx_5camadas_splitk4_bf16_w32<OCULTO_DF2>),
                               dim3(uint32_t(DIM_KV_CTX_DF2 / 16), uint32_t(CAMADAS_DF2)), dim3(128), 0, cap,
                               desc_ctx, rec_->ctx_norm_dev, rec_->kv_ctx_proj_dev, &ctrl_ctx_dev_->n_acc);
            hipLaunchKernelGGL(dflash2_kv_ctx_norm_rope_scatter_5camadas_w32,
                               dim3(uint32_t(BLOCO_T_DF2), uint32_t(CABECAS_KV_DF2), uint32_t(CAMADAS_DF2)), dim3(32),
                               0, cap, rec_->kv_ctx_proj_dev, desc_ctx, ctrl_ctx_dev_);
            exigir_hip_dflash2(hipStreamEndCapture(cap, &grafo_ctx_), "end cap ctx");
            em_captura = false;
            exigir_hip_dflash2(hipGraphInstantiate(&grafo_ctx_exec_, grafo_ctx_, nullptr, nullptr, 0),
                               "inst cap ctx");

            // --- Grafo 2: Proposta completa DFlash2 T = 8 vinculada à cauda privada INT8 da vaga + seletor de árvore M=8 ---
            exigir_hip_dflash2(hipStreamBeginCapture(cap, hipStreamCaptureModeThreadLocal), "begin cap propose");
            em_captura = true;
            hipLaunchKernelGGL(dflash2_preparar_entrada_rmsnorm_bloco_w32, dim3(uint32_t(BLOCO_T_DF2)), dim3(256), 0,
                               cap, ctrl_propor_dev_, p.embed_peso_int8, p.embed_escala_f32,
                               p.camadas[0].input_layernorm, rec_->residual_dev, rec_->normado_dev);

            for (int c = 0; c < CAMADAS_DF2; ++c) {
                const auto& cam = p.camadas[c];
                hipLaunchKernelGGL(dflash2_conv_proj_pre_splitk4_bf16_w32,
                                   dim3(uint32_t(CONV_PROJ_N_DF2 / 16)), dim3(128), 0, cap,
                                   cam.attn_conv_proj.dados_u4, cam.attn_conv_proj.escalas_e8m0, rec_->normado_dev,
                                   cam.attn_conv_base, rec_->conv_din_dev, rec_->conv_pre_dev);
                hipLaunchKernelGGL((dflash2_gemm_mxfp4_bf16_w32<OCULTO_DF2, 4>),
                                   dim3(blocos_mxfp4(DIM_QKV_DF2, 4)), dim3(128), 0, cap,
                                   cam.qkv_mxfp4.dados_u4, cam.qkv_mxfp4.escalas_e8m0, rec_->conv_pre_dev,
                                   DIM_QKV_DF2, rec_->qkv_dev, nullptr);
                hipLaunchKernelGGL(dflash2_qkv_rope_attn_swa_w32,
                                   dim3(uint32_t(CABECAS_Q_DF2), uint32_t(BLOCO_T_DF2)), dim3(128), 0, cap,
                                   rec_->qkv_dev, cam.q_norm, cam.k_norm, k_cache_dev_[c], v_cache_dev_[c],
                                   rec_->attn_out_dev, ctrl_propor_dev_);
                hipLaunchKernelGGL((dflash2_gemm_mxfp4_splitk4_bf16_w32<DIM_Q_DF2>),
                                   dim3(uint32_t(OCULTO_DF2 / 16)), dim3(128), 0, cap,
                                   cam.o_mxfp4.dados_u4, cam.o_mxfp4.escalas_e8m0, rec_->attn_out_dev, OCULTO_DF2,
                                   rec_->sub_out_dev, nullptr);
                hipLaunchKernelGGL(dflash2_conv_pos_add_rmsnorm_bf16_w32, dim3(uint32_t(BLOCO_T_DF2)), dim3(256), 0,
                                   cap, rec_->sub_out_dev, rec_->conv_din_dev,
                                   cam.attn_conv_base + size_t(2 * OCULTO_DF2), rec_->residual_dev,
                                   cam.post_attn_layernorm, rec_->normado_dev);

                hipLaunchKernelGGL(dflash2_conv_proj_pre_splitk4_bf16_w32,
                                   dim3(uint32_t(CONV_PROJ_N_DF2 / 16)), dim3(128), 0, cap,
                                   cam.mlp_conv_proj.dados_u4, cam.mlp_conv_proj.escalas_e8m0, rec_->normado_dev,
                                   cam.mlp_conv_base, rec_->conv_din_dev, rec_->conv_pre_dev);
                hipLaunchKernelGGL((dflash2_gemm_mxfp4_gate_up_swiglu_bf16_w32<OCULTO_DF2, 6>),
                                   dim3(blocos_mxfp4(INTERMEDIARIA_DF2, 6)), dim3(192), 0, cap,
                                   cam.gate_mxfp4.dados_u4, cam.gate_mxfp4.escalas_e8m0, cam.up_mxfp4.dados_u4,
                                   cam.up_mxfp4.escalas_e8m0, rec_->conv_pre_dev, INTERMEDIARIA_DF2, rec_->mlp_h_dev);
                hipLaunchKernelGGL((dflash2_gemm_mxfp4_splitk4_bf16_w32<INTERMEDIARIA_DF2>),
                                   dim3(uint32_t(OCULTO_DF2 / 16)), dim3(128), 0, cap,
                                   cam.down_mxfp4.dados_u4, cam.down_mxfp4.escalas_e8m0, rec_->mlp_h_dev, OCULTO_DF2,
                                   rec_->sub_out_dev, nullptr);

                const uint16_t* prox_norm = (c + 1 < CAMADAS_DF2) ? p.camadas[c + 1].input_layernorm : p.norm_final;
                hipLaunchKernelGGL(dflash2_conv_pos_add_rmsnorm_bf16_w32, dim3(uint32_t(BLOCO_T_DF2)), dim3(256), 0,
                                   cap, rec_->sub_out_dev, rec_->conv_din_dev,
                                   cam.mlp_conv_base + size_t(2 * OCULTO_DF2), rec_->residual_dev, prox_norm,
                                   rec_->normado_dev);
            }

            constexpr int32_t n_blocos_cab = DF2_CABECA_BLOCOS_MAX_MX;
            hipLaunchKernelGGL(dflash2_cabeca_mxfp4_topk16_fase1_w32,
                               dim3(uint32_t(n_blocos_cab + DF2_SELETOR_H_BLOCOS_MX)), dim3(256), 0, cap,
                               rec_->normado_dev, cab_mx_.peso_mx, cab_mx_.escala_e8m0, cab_mx_.mapa_mx,
                               cab_mx_.linhas_mx, cab_mx_.cauda_peso, cab_mx_.cauda_escala, cab_mx_.cauda_mapa,
                               ctrl_propor_dev_, rec_->parc_ids_dev, rec_->parc_vals_dev, n_blocos_cab,
                               p.seletor_h_proj_mxfp4.dados_u4, p.seletor_h_proj_mxfp4.escalas_e8m0,
                               rec_->seletor_h_dev);
            hipLaunchKernelGGL(dflash2_seletor_arvore_m8_w32, dim3(1u), dim3(256), 0, cap,
                               ctrl_propor_dev_, rec_->parc_ids_dev, rec_->parc_vals_dev, n_blocos_cab,
                               rec_->seletor_h_dev, p.seletor_pred_codebook, p.seletor_succ_codebook,
                               rec_->propostas_dev, arvore_dev_);

            exigir_hip_dflash2(hipStreamEndCapture(cap, &grafo_propor_), "end cap propose");
            em_captura = false;
            exigir_hip_dflash2(hipGraphInstantiate(&grafo_propor_exec_, grafo_propor_, nullptr, nullptr, 0),
                               "inst cap propose");
        } catch (...) {
            destruir_stream();
            throw;
        }
        destruir_stream();
    }

    std::shared_ptr<RecursosCompartilhadosDFlash2HIP> rec_;
    VinculosCabecaMXFP4DFlash2 cab_mx_{};
    dflash2::ControladorHistereseDFlash2 histerese_{config_histerese_dflash2_modelo()};
    int32_t pos_pendente_ini_ = 0;
    int32_t pendentes_mtp3_ = 0;
    int32_t cauda_linhas_ativas_ = 0;

    uint16_t* taps_brutos_dev_ = nullptr;
    uint16_t* taps_pendentes_dev_ = nullptr;
    std::array<uint16_t*, dflash2::CAMADAS_DF2> k_cache_dev_{};
    std::array<uint16_t*, dflash2::CAMADAS_DF2> v_cache_dev_{};

    dflash2::ControlePassoDFlash2Dev* ctrl_ctx_dev_ = nullptr;
    dflash2::ControlePassoDFlash2Dev* ctrl_propor_dev_ = nullptr;
    dflash2::EstadoSWADeviceDF2* swa_dev_ = nullptr;
    dflash2::SaidaArvoreDFlash2Dev* arvore_dev_ = nullptr;

    dflash2::ControlePassoDFlash2Dev* ctrl_ctx_host_ = nullptr;
    dflash2::ControlePassoDFlash2Dev* ctrl_propor_host_ = nullptr;
    dflash2::EstadoSWADeviceDF2* swa_host_ = nullptr;
    size_t cursor_swa_host_ = 0u;
    int32_t* propostas_host_ = nullptr;
    dflash2::SaidaArvoreDFlash2Dev* arvore_host_ = nullptr;

    hipEvent_t ev_encadeado_ = nullptr;
    bool proposta_encadeada_pendente_ = false;
    int32_t ancora_encadeada_ = -1;
    int32_t pos_encadeada_ = -1;

    hipGraph_t grafo_ctx_ = nullptr;
    hipGraphExec_t grafo_ctx_exec_ = nullptr;
    hipGraph_t grafo_propor_ = nullptr;
    hipGraphExec_t grafo_propor_exec_ = nullptr;
};

}  // namespace megakernel::host_win
