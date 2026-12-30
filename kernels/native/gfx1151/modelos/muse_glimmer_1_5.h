/**
 * Dimensões e topologia física do modelo Muse Glimmer 1.5 (`meta-models/Muse-Glimmer-1.5-30B`, 30B denso + ViT-G/14)
 * e de seu proponente oficial `DFlash2DraftModel` (`meta-models/Muse-Glimmer-1.5-30B-assistant`, `block_size = 16`).
 *
 * Responsabilidades:
 * - declarar todas as constantes exatas auditadas diretamente em `config.json`, `tokenizer.json`,
 *   `model.safetensors.index.json` (`12` shards BF16, `1.436` tensores: `627` texto + `809` visão; `4` shards QAT INT4,
 *   `2.772` tensores; `5` shards ModelOpt NVFP4, `2.778` tensores) e no drafter oficial `DFlash2DraftModel` (`81`
 *   tensores BF16 / `153` tensores INT4/NVFP4);
 * - descrever em tempo de compilação as 52 camadas híbridas `[Local SWA-2048 × 3, Global NoPE × 1] × 13`, os 5 taps
 *   do DFlash2 (`[1, 13, 25, 37, 49]`) e a decomposição exata `K = 6656 = 3 × 2048 + 512` e
 *   `I = 19968 = 9 × 2048 + 1024 + 512` para a NPU XDNA 2 (`50 TOPS` `bfp16ebs8`);
 * - validar divisibilidades e alinhamentos WMMA/MXFP4/Delta-E8M0/Int8-6b-Patch/E3 por `static_assert`.
 *
 * @package megakernel.native.gfx1151.modelos
 * @llmdoc Namespace dedicado `dimensoes_glimmer15` 100% isolado dos modelos Qwen e Mistral 5. Compilável em host C++20
 *   e em device HIP multi-arch (`gfx1150`, `gfx1151`, `gfx1152`).
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace dimensoes_glimmer15 {

// ---------------------------------------------------------------------------------------------------------------
// Revisões oficiais auditadas no Hugging Face
// ---------------------------------------------------------------------------------------------------------------
inline constexpr const char* REPO_OFICIAL_BF16 = "meta-models/Muse-Glimmer-1.5-30B";
inline constexpr const char* REVISAO_OFICIAL_BF16 = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa";
inline constexpr const char* REPO_OFICIAL_INT4 = "meta-models/Muse-Glimmer-1.5-30B-INT4";
inline constexpr const char* REVISAO_OFICIAL_INT4 = "a40eef960bfbb0afd41ced4ba1fc168f46d968bf";
inline constexpr const char* REPO_OFICIAL_NVFP4 = "meta-models/Muse-Glimmer-1.5-30B-NVFP4";
inline constexpr const char* REVISAO_OFICIAL_NVFP4 = "10be8b0abc62ea899ac715f7d9ad29517b203604";
inline constexpr const char* REPO_DRAFTER_BF16 = "meta-models/Muse-Glimmer-1.5-30B-assistant";
inline constexpr const char* REVISAO_DRAFTER_BF16 = "f8417c127ef82fd30337acd210ea2a89c9f9f65c";
inline constexpr const char* REPO_DRAFTER_INT4 = "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant";
inline constexpr const char* REVISAO_DRAFTER_INT4 = "1966a87abdb368b106ae19d1382667ecf6d0b928";
inline constexpr const char* REPO_DRAFTER_NVFP4 = "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant";
inline constexpr const char* REVISAO_DRAFTER_NVFP4 = "29586efd3008f8df8f0c6fd573ec283e3cd85e43";

// ---------------------------------------------------------------------------------------------------------------
// Geometria do tronco denso de linguagem (MuseGlimmerTextModel)
// ---------------------------------------------------------------------------------------------------------------
inline constexpr int OCULTO = 6656;                     ///< text_config.hidden_size (26 * 256 = 3 * 2048 + 512)
inline constexpr int INTERMEDIARIO = 19968;             ///< text_config.intermediate_size (3 * 6656 = 78 * 256)
inline constexpr int CAMADAS = 52;                      ///< text_config.num_hidden_layers
inline constexpr int INTERVALO_GLOBAL = 4;              ///< padrão [Local, Local, Local, Global] repetido 13 vezes
inline constexpr int CAMADAS_GLOBAIS = 13;              ///< camadas 3, 7, 11, ..., 51 (full_attention, NoPE)
inline constexpr int CAMADAS_LOCAIS = 39;               ///< demais 39 camadas (sliding_attention, SWA-2048, RoPE)

inline constexpr int CABECAS_Q = 32;                    ///< text_config.num_attention_heads
inline constexpr int CABECAS_KV = 2;                    ///< text_config.num_key_value_heads
inline constexpr int DIM_CABECA = 128;                  ///< text_config.head_dim
inline constexpr int Q_POR_KV = CABECAS_Q / CABECAS_KV; ///< 16 (preenche 100% do WMMA 16x16x16 em M = 1!)
inline constexpr int DIM_Q = CABECAS_Q * DIM_CABECA;    ///< 4096
inline constexpr int DIM_GATE = CABECAS_Q * DIM_CABECA; ///< 4096 (self_attn.gate_proj, sigmoid gate)
inline constexpr int DIM_KV = CABECAS_KV * DIM_CABECA;  ///< 256
inline constexpr int DIM_QKV_GATE = DIM_Q + DIM_GATE + 2 * DIM_KV; ///< 8704 = [q(4096) | gate(4096) | k(256) | v(256)]
inline constexpr int DIM_GATE_UP = 2 * INTERMEDIARIO;   ///< 39936 = [gate_proj(19968) | up_proj(19968)]

inline constexpr int JANELA_SWA = 2048;                 ///< text_config.sliding_window
inline constexpr int BLOCO_PREFILL_MAX = 2048;          ///< altura máxima M de onda no prefill (NPU XDNA 2 + GPU)
inline constexpr int CAPACIDADE_ANEL_SWA = JANELA_SWA + BLOCO_PREFILL_MAX; ///< 4096 slots (potência de 2 exata: & 4095u)
inline constexpr int ANEL_SWA = CAPACIDADE_ANEL_SWA;    ///< 4096 slots: zero sobrescrita da janela 2048 em onda M <= 2048
inline constexpr int PAGINA_KV_TOKENS = 16;             ///< grânulo de página do pool KV global (alinhado ao WMMA 16)

// Bytes exatos do KV cache:
// - Anel local fixo: 39 camadas * 4096 slots * 2 KV * 2 (K+V) * 128 * 2 B (BF16) = 163.577.856 B (156,00 MiB fixos)
// - Pool global paginado: 13 camadas * 2 KV * 2 (K+V) * 128 = 6.656 B/token em FP8 (6,50 KiB/token -> 131k = 832 MiB)
inline constexpr uint64_t BYTES_ANEL_LOCAL_BF16 =
    uint64_t(CAMADAS_LOCAIS) * uint64_t(ANEL_SWA) * uint64_t(2 * DIM_KV) * 2ull;
inline constexpr uint32_t BYTES_KV_GLOBAL_POR_TOKEN_FP8 = uint32_t(CAMADAS_GLOBAIS) * uint32_t(2 * DIM_KV);      ///< 6656 B (6,5 KiB)
inline constexpr uint32_t BYTES_KV_GLOBAL_POR_TOKEN_BF16 = uint32_t(CAMADAS_GLOBAIS) * uint32_t(2 * DIM_KV) * 2u; ///< 13312 B (13,0 KiB)

// Parâmetros numéricos exatos de modeling_muse_glimmer.py
inline constexpr float RMS_NORM_EPS = 1.0e-5f;          ///< text_config.rms_norm_eps (embed, input, pre_ffn, qk_norm, final)
inline constexpr float POST_NORM_EPS = 1.0e-8f;         ///< text_config.post_norm_eps (post_attn, post_ffn centered)
inline constexpr float QK_SCALE_FACTOR = 3.87f;         ///< text_config.qk_scale_factor (aplicado a Q após qk_norm)
inline constexpr float ESCALA_ATENCAO = 0.08838834764831845f; ///< 1 / sqrt(128)
inline constexpr float ROPE_THETA_LOCAL = 500000.0f;    ///< rope_theta das 39 camadas locais (0.0f nas 13 globais)
inline constexpr float MULTIPLICADOR_SAIDA = 0.19611613513818404f; ///< text_config.output_multiplier = 1 / sqrt(26)
inline constexpr float SOFTCAP_LOGIT_FINAL = 20.0f;     ///< text_config.final_logit_softcapping

// Vocabulário e tokens especiais canônicos (200.000 BPE + 2.048 especiais)
inline constexpr int VOCABULARIO = 202048;              ///< text_config.vocab_size
inline constexpr int VOCABULARIO_BPE = 200000;          ///< IDs 0..199999
inline constexpr int NUM_TOKENS_ESPECIAIS = 2048;       ///< IDs 200000..202047
inline constexpr int32_t TOKEN_BOS = 200000;            ///< <|begin_of_text|>
inline constexpr int32_t TOKEN_EOS = 200001;            ///< <|end_of_text|>
inline constexpr int32_t TOKEN_EOM = 200007;            ///< <|eom|>
inline constexpr int32_t TOKEN_EOT = 200008;            ///< <|eot|> (2º eos_token_id em generation_config.json)
inline constexpr int32_t TOKEN_PAD = 200018;            ///< <|finetune_right_pad|>
inline constexpr int32_t TOKEN_START = 200022;          ///< <|start|>
inline constexpr int32_t TOKEN_MESSAGE = 200023;        ///< <|message|>
inline constexpr int32_t TOKEN_IMAGE_START = 200080;    ///< <|image_start|>
inline constexpr int32_t TOKEN_IMAGE_END = 200081;      ///< <|image_end|>
inline constexpr int32_t TOKEN_VID_START = 200082;      ///< <|vid_start|>
inline constexpr int32_t TOKEN_VID_END = 200083;        ///< <|vid_end|>
inline constexpr int32_t TOKEN_VID_SEP = 200087;        ///< <|vid_frame_separator|>
inline constexpr int32_t TOKEN_IMAGE = 200090;          ///< <|image|>
inline constexpr int32_t TOKEN_VIDEO = 200091;          ///< <|video|> (video_token_id)
inline constexpr int32_t TOKEN_PATCH = 200092;          ///< <|patch|> (image_token_id em config.json)
inline constexpr int CONTEXTO_MAX_NATIVO = 1048576;     ///< text_config.max_position_embeddings (1M tokens)

// Contagens exatas de tensores no checkpoint BF16 oficial (12 shards)
inline constexpr int TENSORES_TEXTO_BF16 = 2 + 1 + CAMADAS * 12; ///< 627 tensores (embed + lm_head + norm + 52 * 12)
inline constexpr int TENSORES_VISAO_BF16 = 2 + 4 + 50 * 16 + 3;  ///< 809 tensores (patch_emb:2 + ln_pre/post:4 + 50*16 + adapter/proj:3)
inline constexpr int TENSORES_TOTAL_BF16 = TENSORES_TEXTO_BF16 + TENSORES_VISAO_BF16; ///< 1436 tensores

// ---------------------------------------------------------------------------------------------------------------
// Geometria do Perception Encoder ViT-G/14 (50 camadas, 1536 -> 6144 -> 4096 -> 6656)
// ---------------------------------------------------------------------------------------------------------------
inline constexpr int VISAO_CAMADAS = 50;                ///< vision_config.num_hidden_layers
inline constexpr int VISAO_OCULTO = 1536;               ///< vision_config.hidden_size
inline constexpr int VISAO_INTERMEDIARIO = 8960;        ///< vision_config.intermediate_size
inline constexpr int VISAO_CABECAS = 16;                ///< vision_config.num_attention_heads
inline constexpr int VISAO_DIM_CABECA = VISAO_OCULTO / VISAO_CABECAS; ///< 96
inline constexpr int VISAO_PATCH = 14;                  ///< vision_config.patch_size
inline constexpr int VISAO_TEMPORAL = 2;                ///< vision_config.patch_temporal
inline constexpr int VISAO_CANAIS = 3;                  ///< RGB
inline constexpr int VISAO_ENTRADA_PATCH = VISAO_TEMPORAL * VISAO_CANAIS * VISAO_PATCH * VISAO_PATCH; ///< 1176
inline constexpr int VISAO_POS_LADO = 32;               ///< pos_emb_height = pos_emb_width = 32
inline constexpr int VISAO_POS_TABELA = VISAO_POS_LADO * VISAO_POS_LADO; ///< 1024
inline constexpr int VISAO_MERGE = 2;                   ///< vision_config.merge_size (2x2 pixel_shuffle)
inline constexpr int VISAO_PATCHES_POR_TOKEN = VISAO_MERGE * VISAO_MERGE; ///< 4
inline constexpr int VISAO_OUT_HIDDEN = VISAO_OCULTO * VISAO_PATCHES_POR_TOKEN; ///< 6144 (out_hidden_size)
inline constexpr int VISAO_PROJETOR_INTER = 4096;       ///< projector_hidden_size (fc1: 6144->4096, fc2: 4096->4096, proj: 4096->6656)
inline constexpr int VISAO_MAX_TOKENS_IMAGEM = 4096;    ///< processor_config.max_image_tokens
inline constexpr float VISAO_LN_EPS = 1.0e-5f;          ///< vision_config.layer_norm_eps
inline constexpr float VISAO_ROPE_THETA = 10000.0f;     ///< vision_config.rope_parameters.rope_theta

// ---------------------------------------------------------------------------------------------------------------
// Geometria do Drafter Oficial DFlash2DraftModel (meta-models/Muse-Glimmer-1.5-30B-assistant, block_size = 16)
// ---------------------------------------------------------------------------------------------------------------
inline constexpr int DF2_CAMADAS = 5;                   ///< num_hidden_layers = 5 (todas sliding_attention 2048)
inline constexpr int DF2_BLOCO_T = 16;                  ///< dflash_config.block_size = 16 (1 âncora + 15 paralelos)
inline constexpr int DF2_GAMMA = DF2_BLOCO_T - 1;       ///< 15 tokens propostos em paralelo por passo
inline constexpr int DF2_NUM_TAPS = 5;                  ///< len(target_layer_ids)
inline constexpr std::array<int, DF2_NUM_TAPS> DF2_CAMADAS_TAP = {1, 13, 25, 37, 49};
inline constexpr int DF2_DIM_CONTEXTO = DF2_NUM_TAPS * OCULTO; ///< 33280 (fc.weight [6656, 33280])
inline constexpr int DF2_CABECAS_Q = 32;                ///< num_attention_heads = 32
inline constexpr int DF2_CABECAS_KV = 8;                ///< num_key_value_heads = 8 (GQA 4:1)
inline constexpr int DF2_DIM_CABECA = 128;              ///< head_dim = 128
inline constexpr int DF2_DIM_Q = DF2_CABECAS_Q * DF2_DIM_CABECA;   ///< 4096
inline constexpr int DF2_DIM_KV = DF2_CABECAS_KV * DF2_DIM_CABECA; ///< 1024
inline constexpr int DF2_DIM_QKV = DF2_DIM_Q + 2 * DF2_DIM_KV;     ///< 6144
inline constexpr int DF2_DIM_KV_CTX = 2 * DF2_DIM_KV;              ///< 2048
inline constexpr int DF2_CONV_K = 2;                    ///< conv_kernel_size = 2
inline constexpr int DF2_CONV_GRUPO = 16;               ///< conv_group_size = 16
inline constexpr int DF2_CONV_GRUPOS = OCULTO / DF2_CONV_GRUPO;    ///< 416
inline constexpr int DF2_CONV_PROJ_N = 2 * DF2_CONV_K * DF2_CONV_GRUPOS; ///< 1664 (múltiplo de 16!)
inline constexpr int DF2_SELETOR_RANK = 256;            ///< selector_rank = 256
inline constexpr int DF2_SELETOR_TOPK = 16;             ///< selector_top_k = 16
inline constexpr int32_t DF2_MASK_TOKEN_ID = 201818;    ///< mask_token_id = 201818
inline constexpr float DF2_ROPE_THETA = 500000.0f;      ///< rope_theta = 500000.0
inline constexpr float DF2_RMS_EPS = 1.0e-5f;           ///< rms_norm_eps = 1e-5
inline constexpr bool DF2_BLOCO_CAUSAL = false;         ///< is_causal = false dentro do bloco T=16
inline constexpr int DF2_TENSORES_BF16 = 81;            ///< 6 globais + 5 * 15 por camada = 81 tensores

// ---------------------------------------------------------------------------------------------------------------
// Decomposição exata K / N para 100% da capacidade da NPU XDNA 2 (.xclbin universal 8 colunas)
// ---------------------------------------------------------------------------------------------------------------
inline constexpr int NPU_K_GRANDE = 2048;               ///< fatia K principal (densa_M{2048,4096,8192}_K2048_N*)
inline constexpr int NPU_K_CAUDA = 512;                 ///< fatia K residual (densa_M{2048,4096,8192}_K512_N2048)
inline constexpr int NPU_FATIAS_K2048_OCULTO = 3;       ///< 3 * 2048 = 6144
inline constexpr int NPU_FATIAS_K512_OCULTO = 1;        ///< 1 * 512 = 512 -> 6144 + 512 = 6656 exato!
inline constexpr int NPU_FATIAS_K2048_OPROJ = 2;        ///< 2 * 2048 = 4096 exato!
inline constexpr int NPU_FATIAS_K2048_DOWN = 9;         ///< 9 * 2048 = 18432
inline constexpr int NPU_FATIAS_K512_DOWN = 3;          ///< 3 * 512 = 1536 -> 18432 + 1536 = 19968 exato!

// MXFP4 & Int8-6b-Patch
inline constexpr int MXFP4_GRUPO = 32;
inline constexpr int INT8_6B_GRUPO = 64;

/** Tipo de mecanismo de atenção de cada camada do tronco Muse Glimmer 1.5. */
enum class TipoAtencaoGlimmer15 : uint8_t {
    LOCAL_SWA = 0,   ///< sliding_attention (janela 2048, RoPE theta = 500.000, anel circular BF16 fixo)
    GLOBAL_NOPE = 1, ///< full_attention (contexto até 1M, NoPE theta = 0, pool paginado FP8/BF16)
};

/** Descritor constexpr de uma camada `0..51` do tronco Muse Glimmer 1.5. */
struct DescricaoCamadaGlimmer15 {
    uint8_t indice_camada;        ///< 0..51
    TipoAtencaoGlimmer15 tipo;    ///< LOCAL_SWA (39) ou GLOBAL_NOPE (13)
    int8_t indice_local;          ///< 0..38 se LOCAL_SWA, -1 caso contrário
    int8_t indice_global;         ///< 0..12 se GLOBAL_NOPE, -1 caso contrário
    int8_t indice_tap_df2;        ///< 0..4 se em {1, 13, 25, 37, 49}, -1 caso contrário
};

/**
 * Indica se a camada `c` (`0..51`) do tronco usa atenção global NoPE (`full_attention`).
 *
 * @param c índice zero-based da camada (`0..51`)
 * @return bool verdadeiro nas 13 camadas `c % 4 == 3` (`3, 7, 11, ..., 51`)
 */
constexpr bool eh_camada_global(int c) noexcept {
    return (c >= 0 && c < CAMADAS) && ((c % INTERVALO_GLOBAL) == (INTERVALO_GLOBAL - 1));
}

/**
 * Retorna o índice denso `0..38` no anel circular local SWA-2048, ou `-1` para camadas globais.
 *
 * @param c índice zero-based da camada (`0..51`)
 * @return int índice `0..38` ou `-1`
 */
constexpr int indice_camada_local(int c) noexcept {
    if (c < 0 || c >= CAMADAS || eh_camada_global(c)) return -1;
    return c - (c / INTERVALO_GLOBAL);
}

/**
 * Retorna o índice denso `0..12` no pool paginado global NoPE, ou `-1` para camadas locais.
 *
 * @param c índice zero-based da camada (`0..51`)
 * @return int índice `0..12` ou `-1`
 */
constexpr int indice_camada_global(int c) noexcept {
    if (!eh_camada_global(c)) return -1;
    return c / INTERVALO_GLOBAL;
}

/**
 * Retorna o índice `0..4` do tap DFlash2 capturado na saída da camada `c`, ou `-1` se não capturada.
 *
 * @param c índice zero-based da camada (`0..51`)
 * @return int índice `0..4` para `{1, 13, 25, 37, 49}` ou `-1`
 */
constexpr int indice_tap_dflash2(int c) noexcept {
    for (int i = 0; i < DF2_NUM_TAPS; ++i) {
        if (DF2_CAMADAS_TAP[size_t(i)] == c) return i;
    }
    return -1;
}

/**
 * Indica se a camada `c` (`0..49`) da torre visual ViT-G/14 usa `full_attention` em vez de `window_attention`.
 *
 * @param c índice zero-based da camada visual (`0..49`)
 * @return bool verdadeiro em `c % 4 == 3` e na última camada `c == 49` (13 full + 37 window = 50 camadas)
 * @llmdoc Auditado diretamente no array `vision_config.layer_types` de `meta-models/Muse-Glimmer-1.5-30B`.
 */
constexpr bool eh_camada_visao_global(int c) noexcept {
    return (c >= 0 && c < VISAO_CAMADAS) && (((c % 4) == 3) || (c == 49));
}

/** Constrói em tempo de compilação a tabela descritora das 52 camadas do tronco. */
constexpr std::array<DescricaoCamadaGlimmer15, CAMADAS> construir_tabela_camadas() noexcept {
    std::array<DescricaoCamadaGlimmer15, CAMADAS> tab{};
    for (int c = 0; c < CAMADAS; ++c) {
        tab[size_t(c)] = DescricaoCamadaGlimmer15{
            static_cast<uint8_t>(c),
            eh_camada_global(c) ? TipoAtencaoGlimmer15::GLOBAL_NOPE : TipoAtencaoGlimmer15::LOCAL_SWA,
            static_cast<int8_t>(indice_camada_local(c)),
            static_cast<int8_t>(indice_camada_global(c)),
            static_cast<int8_t>(indice_tap_dflash2(c)),
        };
    }
    return tab;
}

/** Tabela estática das 52 camadas do Muse Glimmer 1.5. */
inline constexpr std::array<DescricaoCamadaGlimmer15, CAMADAS> TABELA_CAMADAS = construir_tabela_camadas();

/** Quantidade de colunas exatas na triagem estatística da `lm_head`. */
inline constexpr int CABECA_EXATAS = 64;

/** 64 colunas espaçadas uniformemente sobre `OCULTO = 6656` (passo 104) para o termo exato da triagem da `lm_head`. */
constexpr std::array<uint16_t, CABECA_EXATAS> construir_colunas_exatas_padrao() noexcept {
    std::array<uint16_t, CABECA_EXATAS> cols{};
    for (int i = 0; i < CABECA_EXATAS; ++i) {
        cols[size_t(i)] = static_cast<uint16_t>(i * (OCULTO / CABECA_EXATAS) + 51);
    }
    return cols;
}

inline constexpr std::array<uint16_t, CABECA_EXATAS> CABECA_COLUNAS_EXATAS = construir_colunas_exatas_padrao();

/** Verifica se `tok` é um dos dois tokens oficiais de parada (`<|end_of_text|>` = 200001 ou `<|eot|>` = 200008). */
constexpr bool eh_token_fim_glimmer15(int32_t tok) noexcept {
    return tok == TOKEN_EOS || tok == TOKEN_EOT;
}

// ---------------------------------------------------------------------------------------------------------------
// Invariantes estáticos de compilação
// ---------------------------------------------------------------------------------------------------------------
static_assert(OCULTO % 256 == 0, "OCULTO (6656) must be a multiple of 256 for WMMA, MXFP4 and Int8-6b-Patch");
static_assert(INTERMEDIARIO % 256 == 0, "INTERMEDIARIO (19968) must be a multiple of 256");
static_assert(OCULTO == NPU_FATIAS_K2048_OCULTO * NPU_K_GRANDE + NPU_FATIAS_K512_OCULTO * NPU_K_CAUDA,
              "OCULTO (6656) must decompose exactly into 3*2048 + 1*512 for XDNA 2 NPU E3");
static_assert(DIM_Q == NPU_FATIAS_K2048_OPROJ * NPU_K_GRANDE,
              "DIM_Q (4096) must decompose exactly into 2*2048 for XDNA 2 NPU o_proj");
static_assert(INTERMEDIARIO == NPU_FATIAS_K2048_DOWN * NPU_K_GRANDE + NPU_FATIAS_K512_DOWN * NPU_K_CAUDA,
              "INTERMEDIARIO (19968) must decompose exactly into 9*2048 + 3*512 for XDNA 2 NPU down_proj");
static_assert(Q_POR_KV == 16, "GQA 16:1 (32 Q / 2 KV) must fill 100% of WMMA 16x16x16");
static_assert(VOCABULARIO % 64 == 0, "VOCABULARIO (202048) must be a multiple of 64 for lm_head triage/MXFP4");
static_assert(CAMADAS_LOCAIS + CAMADAS_GLOBAIS == CAMADAS, "Local (39) + Global (13) layers must sum to 52");
static_assert(BYTES_KV_GLOBAL_POR_TOKEN_FP8 == 6656u, "Global FP8 KV cache must be exactly 6.5 KiB/token");
static_assert((ANEL_SWA & (ANEL_SWA - 1)) == 0 && ANEL_SWA >= JANELA_SWA + BLOCO_PREFILL_MAX,
              "ANEL_SWA (4096) must be a power of two >= JANELA_SWA + BLOCO_PREFILL_MAX");
static_assert(DF2_CONV_PROJ_N % 16 == 0, "DFlash2 conv projection (1664) must align to WMMA N16 tiles");

}  // namespace dimensoes_glimmer15
