/**
 * Carregador streaming multi-formato dos checkpoints oficiais do Muse Glimmer 1.5 (`30B`, Meta) e de seu proponente
 * oficial `DFlash2DraftModel` (`block_size = 16`) para a GPU HIP, com compressão sem perda `Int8-6b-Patch` (`0 ULP`)
 * e `Delta-E8M0` SMEM (`δ = 0`).
 *
 * Responsabilidades:
 * - classificar e validar determinística e exaustivamente todos os tensores dos checkpoints oficiais:
 *   1) `meta-models/Muse-Glimmer-1.5-30B` (`BF16`, `12` shards, `1.436` tensores: `627` texto + `809` visão);
 *   2) pasta convertida pelo NAPKIN (`conversor_glimmer15.py`: `MXFP4 W4A16` + `BF16`);
 *   3) `meta-models/Muse-Glimmer-1.5-30B-INT4` (`QAT fractional_q4`, `gs = 256`, `4` shards, `2.772` tensores);
 *   4) `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (`ModelOpt NVFP4`, `gs = 16`, `5` shards, `2.778` tensores);
 * - fundir em streaming na carga:
 *   - `[q_proj(4096) | gate_proj(4096) | k_proj(256) | v_proj(256)]` -> `qkv_gate [8704, 6656]`;
 *   - `[gate_proj(19968) | up_proj(19968)]` -> `gate_up [39936, 6656]`;
 * - quantizar/empacotar sem duplicar o checkpoint na RAM:
 *   - `NormalINT8`: `INT8` simétrico por canal comprimido sem perda (`0 ULP`) em **`Int8-6b-Patch`** (`48 B / 64` pesos
 *     + patch `1 B`, `int8_6b_patch_lossless.h`);
 *   - `FastMXFP4` (`--fast`, `fast_mode = 6`): `MXFP4 W4A16` (`uint8_t[N, K/2]`) com escalas comprimidas sem perda
 *     (`δ = 0`) em **`Delta-E8M0` SMEM** (`mxfp4_delta_e8m0.h`) em todas as `52` camadas densas, mantendo
 *     `embed_tokens` e `lm_head` em `Int8-6b-Patch` (`0 ULP`) e as `209` normas em `BF16` exato;
 * - carregar também o drafter `DFlash2DraftModel` (`meta-models/Muse-Glimmer-1.5-30B-assistant`, `81` tensores BF16).
 *
 * @package megakernel.host_win.glimmer15
 * @llmdoc Portável Windows/Linux (C++20 + HIP runtime + `json_minimo.h`). Gerenciamento 100% RAII em `PesosGlimmer15GPU`.
 */
#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../native/gfx1151/mxfp4_delta_e8m0.h"
#include "../native/gfx1151/modelos/muse_glimmer_1_5.h"
#include "../native/gfx1151/glimmer15/int8_6b_patch_g15.h"
#include "../native/gfx1151/glimmer15/dflash2_t16_g15.h"
#include "../native/gfx1151/glimmer15/gemm_denso_g15.h"
#include "json_minimo.h"

namespace megakernel::host_win::glimmer15 {

/** Modo de armazenamento residente das projeções lineares densas do Muse Glimmer 1.5. */
enum class ModoCargaGlimmer15 : uint8_t {
    NormalINT8 = 0, ///< `Int8-6b-Patch` lossless (`0 ULP`) sobre `INT8` simétrico por canal
    FastMXFP4 = 6,  ///< `MXFP4 W4A16` + `Delta-E8M0` SMEM lossless (`δ = 0`) nas 52 camadas (`--fast`)
};

/** Grupos funcionais de tensores nos checkpoints oficiais do Muse Glimmer 1.5. */
enum class GrupoTensorGlimmer15 : uint8_t {
    Desconhecido = 0,
    EmbedTokens,
    LMHead,
    NormaFinal,
    NormaCamada,
    AtencaoProj,
    MLPProj,
    VisaoViTG14,
};

/** Classificação determinística de um nome de tensor de `model.safetensors.index.json`. */
struct ClassificacaoTensorGlimmer15 {
    GrupoTensorGlimmer15 grupo = GrupoTensorGlimmer15::Desconhecido;
    int camada = -1;
    std::string_view subnome{};
    bool vai_no_residente_texto = true;
};

/** Verifica prefixo `string_view` sem alocação. */
constexpr bool comeca_com_g15(std::string_view s, std::string_view p) noexcept {
    return s.size() >= p.size() && s.substr(0u, p.size()) == p;
}

/**
 * Classifica qualquer chave de tensor dos checkpoints oficiais `BF16`, `MXFP4`, `INT4` e `NVFP4` do Muse Glimmer 1.5.
 *
 * @param nome chave exata do tensor
 * @return ClassificacaoTensorGlimmer15 grupo funcional e índice de camada (`Desconhecido` causa falha explícita)
 */
inline ClassificacaoTensorGlimmer15 classificar_tensor_glimmer15(std::string_view nome) noexcept {
    ClassificacaoTensorGlimmer15 r{};
    if (comeca_com_g15(nome, "model.vision_tower.") ||
        comeca_com_g15(nome, "model.vision_adapter.") ||
        comeca_com_g15(nome, "model.vision_projection.")) {
        r.grupo = GrupoTensorGlimmer15::VisaoViTG14;
        r.vai_no_residente_texto = false;
        return r;
    }
    if (comeca_com_g15(nome, "model.language_model.embed_tokens.")) {
        r.grupo = GrupoTensorGlimmer15::EmbedTokens;
        r.subnome = nome.substr(34u);
        return r;
    }
    if (comeca_com_g15(nome, "lm_head.")) {
        r.grupo = GrupoTensorGlimmer15::LMHead;
        r.subnome = nome.substr(8u);
        return r;
    }
    if (nome == "model.language_model.norm.weight") {
        r.grupo = GrupoTensorGlimmer15::NormaFinal;
        r.subnome = "weight";
        return r;
    }
    constexpr std::string_view PFX = "model.language_model.layers.";
    if (comeca_com_g15(nome, PFX)) {
        const size_t pos_ponto = nome.find('.', PFX.size());
        if (pos_ponto == std::string_view::npos || pos_ponto == PFX.size() || (pos_ponto - PFX.size()) > 2u) {
            return r;
        }
        int idx = 0;
        for (size_t i = PFX.size(); i < pos_ponto; ++i) {
            const char c = nome[i];
            if (c < '0' || c > '9') return r;
            idx = idx * 10 + (c - '0');
        }
        if (idx < 0 || idx >= dimensoes_glimmer15::CAMADAS) return r;
        r.camada = idx;
        const std::string_view resto = nome.substr(pos_ponto + 1u);
        if (resto == "input_layernorm.weight" ||
            resto == "post_attention_layernorm.weight" ||
            resto == "pre_feedforward_layernorm.weight" ||
            resto == "post_feedforward_layernorm.weight") {
            r.grupo = GrupoTensorGlimmer15::NormaCamada;
            r.subnome = resto;
            return r;
        }
        if (comeca_com_g15(resto, "self_attn.q_proj.") ||
            comeca_com_g15(resto, "self_attn.gate_proj.") ||
            comeca_com_g15(resto, "self_attn.k_proj.") ||
            comeca_com_g15(resto, "self_attn.v_proj.") ||
            comeca_com_g15(resto, "self_attn.o_proj.") ||
            comeca_com_g15(resto, "self_attn.qkv_gate_proj.")) {
            r.grupo = GrupoTensorGlimmer15::AtencaoProj;
            r.subnome = resto.substr(10u);
            return r;
        }
        if (comeca_com_g15(resto, "mlp.gate_proj.") ||
            comeca_com_g15(resto, "mlp.up_proj.") ||
            comeca_com_g15(resto, "mlp.down_proj.") ||
            comeca_com_g15(resto, "mlp.gate_up_proj.")) {
            r.grupo = GrupoTensorGlimmer15::MLPProj;
            r.subnome = resto.substr(4u);
            return r;
        }
    }
    return r;
}

/** Pesos residentes C-POD de uma das `52` camadas do tronco Muse Glimmer 1.5 (`30B`). */
struct PesosCamadaGlimmer15GPU {
    uint16_t* input_layernorm = nullptr;            ///< BF16 [6656] (centrada, eps=1e-5)
    uint16_t* post_attention_layernorm = nullptr;   ///< BF16 [6656] (centrada, eps=1e-8)
    uint16_t* pre_feedforward_layernorm = nullptr;  ///< BF16 [6656] (centrada, eps=1e-5)
    uint16_t* post_feedforward_layernorm = nullptr; ///< BF16 [6656] (centrada, eps=1e-8)
    megakernel::glimmer15::MatrizDensaGlimmer15GPU qkv_gate{}; ///< [8704, 6656] fundida [q|gate|k|v]
    megakernel::glimmer15::MatrizDensaGlimmer15GPU o_proj{};   ///< [6656, 4096]
    megakernel::glimmer15::MatrizDensaGlimmer15GPU gate_up{};  ///< [39936, 6656] fundida [gate|up]
    megakernel::glimmer15::MatrizDensaGlimmer15GPU down_proj{};///< [6656, 19968]

    /** @return bool verdadeiro se todas as 4 normas e 4 projeções fundidas da camada estiverem prontas. */
    bool completa() const noexcept {
        return input_layernorm != nullptr &&
               post_attention_layernorm != nullptr &&
               pre_feedforward_layernorm != nullptr &&
               post_feedforward_layernorm != nullptr &&
               qkv_gate.pronta() && o_proj.pronta() && gate_up.pronta() && down_proj.pronta();
    }
};
static_assert(std::is_trivially_copyable_v<PesosCamadaGlimmer15GPU>,
              "PesosCamadaGlimmer15GPU must be trivially copyable for C-POD ABI");

/**
 * Contêiner RAII completo dos pesos residentes do Muse Glimmer 1.5 (`30B`) na GPU HIP.
 *
 * @llmdoc Quando construído por `importar_abi_glimmer15` na DLL do motor, `alocacoes_` fica vazio e o destrutor não
 *   chama `hipFree` sobre os ponteiros pertencentes ao processo residente.
 */
struct PesosGlimmer15GPU {
    ModoCargaGlimmer15 modo = ModoCargaGlimmer15::NormalINT8;
    bool delta_e8m0 = true;
    bool int8_6b_patch = true;
    uint64_t bytes_alocados_total = 0ull;
    uint64_t bytes_economizados_lossless = 0ull;

    uint16_t* embed_tokens_bf16 = nullptr;                       ///< BF16 [202048, 6656] opcional (nullptr quando INT8/6b)
    megakernel::glimmer15::MatrizDensaGlimmer15GPU embed_tokens{}; ///< INT8 / Int8-6b-Patch [202048, 6656]
    uint16_t* lm_head_bf16 = nullptr;                            ///< BF16 [202048, 6656] opcional
    megakernel::glimmer15::MatrizDensaGlimmer15GPU lm_head{};    ///< INT8 / Int8-6b-Patch [202048, 6656]
    uint16_t* norm_final = nullptr;                              ///< BF16 [6656] (MuseGlimmerRMSNorm não-centrada!)

    std::array<PesosCamadaGlimmer15GPU, dimensoes_glimmer15::CAMADAS> camadas{};
    std::vector<void*> alocacoes_;

    PesosGlimmer15GPU() = default;
    PesosGlimmer15GPU(const PesosGlimmer15GPU&) = delete;
    PesosGlimmer15GPU& operator=(const PesosGlimmer15GPU&) = delete;

    PesosGlimmer15GPU(PesosGlimmer15GPU&& o) noexcept { *this = std::move(o); }
    PesosGlimmer15GPU& operator=(PesosGlimmer15GPU&& o) noexcept {
        if (this != &o) {
            liberar();
            modo = o.modo;
            delta_e8m0 = o.delta_e8m0;
            int8_6b_patch = o.int8_6b_patch;
            bytes_alocados_total = o.bytes_alocados_total;
            bytes_economizados_lossless = o.bytes_economizados_lossless;
            embed_tokens_bf16 = o.embed_tokens_bf16;
            embed_tokens = o.embed_tokens;
            lm_head_bf16 = o.lm_head_bf16;
            lm_head = o.lm_head;
            norm_final = o.norm_final;
            camadas = o.camadas;
            alocacoes_ = std::move(o.alocacoes_);
            o.alocacoes_.clear();
            o.zerar_campos_();
        }
        return *this;
    }

    ~PesosGlimmer15GPU() { liberar(); }

    /** Libera todas as alocações HIP registradas em `alocacoes_`. */
    void liberar() noexcept {
        for (void* p : alocacoes_) {
            if (p != nullptr) (void)hipFree(p);
        }
        alocacoes_.clear();
        zerar_campos_();
    }

    /** Aloca `bytes` na GPU HIP e registra em `alocacoes_` para rollback automático em exceção. */
    void* alocar_gpu(size_t bytes, const char* contexto) {
        void* p = nullptr;
        const hipError_t err = hipMalloc(&p, std::max<size_t>(bytes, 16u));
        if (err != hipSuccess || p == nullptr) {
            throw std::runtime_error(std::string("PesosGlimmer15GPU::alocar_gpu (") + contexto + "): " +
                                     hipGetErrorString(err));
        }
        alocacoes_.push_back(p);
        bytes_alocados_total += bytes;
        return p;
    }

    /** Valida que 100% dos ponteiros obrigatórios das 52 camadas, embeddings, `norm` e `lm_head` estão prontos. */
    void validar_completude() const {
        const bool tem_emb = (embed_tokens_bf16 != nullptr) || embed_tokens.pronta();
        const bool tem_lm = (lm_head_bf16 != nullptr) || lm_head.pronta();
        if (!tem_emb) throw std::runtime_error("PesosGlimmer15GPU: embed_tokens is missing");
        if (!tem_lm) throw std::runtime_error("PesosGlimmer15GPU: lm_head is missing");
        if (norm_final == nullptr) throw std::runtime_error("PesosGlimmer15GPU: model.language_model.norm is missing");
        for (int c = 0; c < dimensoes_glimmer15::CAMADAS; ++c) {
            if (!camadas[size_t(c)].completa()) {
                throw std::runtime_error("PesosGlimmer15GPU: incomplete weights at layer " + std::to_string(c));
            }
        }
    }

private:
    void zerar_campos_() noexcept {
        bytes_alocados_total = 0ull;
        bytes_economizados_lossless = 0ull;
        embed_tokens_bf16 = nullptr;
        embed_tokens = {};
        lm_head_bf16 = nullptr;
        lm_head = {};
        norm_final = nullptr;
        camadas = {};
    }
};

namespace detalhe_carga_g15 {

/** Converte `FP16` (`uint16_t` IEEE-754 binary16) em `FP32` na CPU (para checkpoints QAT INT4). */
inline float fp16_para_f32_cpu(uint16_t h) noexcept {
    const uint32_t s = uint32_t(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t bits = 0u;
    if (e == 0u) {
        if (m == 0u) bits = s;
        else {
            const float v = float(m) * std::ldexp(1.0f, -24);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + (127u - 15u)) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

/** Quantiza nibble E2M1 (`0..15`, ties-to-even, `+0` canônico) na CPU. */
inline uint8_t quantizar_nibble_e2m1_cpu(float v) noexcept {
    const uint8_t s = (v < 0.0f) ? 8u : 0u;
    const float a = std::fabs(v);
    uint8_t m = 7u;
    if (a < 0.25f || a == 0.25f) m = 0u;
    else if (a < 0.75f) m = 1u;
    else if (a <= 1.25f) m = 2u;
    else if (a < 1.75f) m = 3u;
    else if (a <= 2.5f) m = 4u;
    else if (a < 3.5f) m = 5u;
    else if (a <= 5.0f) m = 6u;
    return (m == 0u) ? 0u : uint8_t(s | m);
}

/**
 * Comprime em CPU de forma 100% determinística e bit-exata (`δ = 0`) um vetor de escalas `E8M0` no formato binário
 * `Delta-E8M0` v2 (`CabecalhoBancoDeltaE8M0` + `cabecalhos` + `planos_b0` + `fluxo_exc`) lido por `mxfp4_delta_e8m0.h`!
 */
inline std::vector<uint8_t> comprimir_delta_e8m0_cpu(const uint8_t* escalas, uint32_t bytes_brutos) {
    using namespace mxfp4_delta_e8m0;
    const uint32_t num_sb = contar_superblocos_delta_e8m0(bytes_brutos);
    std::vector<uint64_t> cab_sb(num_sb, 0ull);
    std::vector<uint32_t> planos(size_t(num_sb) * 8u, 0u);
    std::vector<uint8_t> fluxo;
    fluxo.reserve(bytes_brutos / 8u + 64u);

    for (uint32_t sb = 0u; sb < num_sb; ++sb) {
        uint8_t blk[256] = {};
        const uint32_t ini = sb * 256u;
        const uint32_t qtd = std::min<uint32_t>(256u, bytes_brutos - ini);
        std::memcpy(blk, escalas + ini, qtd);

        // Escolhe base0 (0..127) e base1 (128..255) maximizando cobertura {base, base + 1}
        auto melhor_base = [&](const uint8_t* p128) -> uint8_t {
            uint32_t freq[256] = {};
            for (int i = 0; i < 128; ++i) ++freq[p128[i]];
            uint8_t best_b = p128[0];
            uint32_t best_c = 0u;
            for (int b = 0; b < 255; ++b) {
                const uint32_t c = freq[b] + freq[b + 1];
                if (c > best_c) { best_c = c; best_b = static_cast<uint8_t>(b); }
            }
            return best_b;
        };
        const uint8_t b0 = melhor_base(blk);
        const uint8_t b1 = melhor_base(blk + 128);

        uint16_t masc16 = 0u;
        uint16_t em16_por_g[16] = {};
        std::vector<uint8_t> bytes_exc_sb;

        for (uint32_t g = 0u; g < 16u; ++g) {
            const uint8_t base = (g < 8u) ? b0 : b1;
            uint16_t em16 = 0u;
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint32_t idx = g * 16u + j;
                const uint8_t v = blk[idx];
                if (v == base) {
                    // bit 0 no plano_b0
                } else if (v == uint8_t(base + 1u)) {
                    planos[size_t(sb) * 8u + (idx >> 5)] |= (1u << (idx & 31u));
                } else {
                    em16 |= uint16_t(1u << j);
                    bytes_exc_sb.push_back(v);
                }
            }
            if (em16 != 0u) {
                masc16 |= uint16_t(1u << g);
                em16_por_g[g] = em16;
            }
        }

        const uint32_t off_exc = static_cast<uint32_t>(fluxo.size());
        if (masc16 != 0u) {
            uint32_t kc = 0u;
            for (uint32_t g = 0u; g < 16u; ++g) if ((masc16 >> g) & 1u) ++kc;
            uint32_t desl_raw = kc * 4u;
            for (uint32_t g = 0u; g < 16u; ++g) {
                if (((masc16 >> g) & 1u) == 0u) continue;
                const uint32_t desc = (desl_raw << 16) | uint32_t(em16_por_g[g]);
                const uint8_t db[4] = {
                    uint8_t(desc), uint8_t(desc >> 8), uint8_t(desc >> 16), uint8_t(desc >> 24)
                };
                fluxo.insert(fluxo.end(), db, db + 4);
                desl_raw += static_cast<uint32_t>(__builtin_popcount(uint32_t(em16_por_g[g])));
            }
            fluxo.insert(fluxo.end(), bytes_exc_sb.begin(), bytes_exc_sb.end());
            while ((fluxo.size() & 3u) != 0u) fluxo.push_back(0u);
        }

        cab_sb[sb] = uint64_t(off_exc) |
                     (uint64_t(b0) << 32) |
                     (uint64_t(b1) << 40) |
                     (uint64_t(masc16) << 48);
    }

    const size_t total_bytes = calcular_bytes_banco_delta_e8m0(num_sb, static_cast<uint32_t>(fluxo.size()));
    std::vector<uint8_t> banco(total_bytes, 0u);
    CabecalhoBancoDeltaE8M0 cab{MAGICA_DELTA_E8M0, bytes_brutos, num_sb, static_cast<uint32_t>(fluxo.size())};
    std::memcpy(banco.data(), &cab, 16u);
    if (num_sb > 0u) {
        std::memcpy(banco.data() + 16u, cab_sb.data(), size_t(num_sb) * 8u);
        std::memcpy(banco.data() + 16u + size_t(num_sb) * 8u, planos.data(), size_t(num_sb) * 32u);
        if (!fluxo.empty()) {
            std::memcpy(banco.data() + 16u + size_t(num_sb) * 40u, fluxo.data(), fluxo.size());
        }
    }
    return banco;
}

/**
 * Comprime em CPU de forma 100% sem perda (`0 ULP`) uma matriz `int8_t[N, K]` (`K % 64 == 0`) no formato binário
 * `Int8-6b-Patch` (`CabecalhoBancoInt8Fixo6bPatch` de `int8_6b_patch_lossless.h`)!
 */
inline std::vector<uint8_t> comprimir_int8_6b_patch_cpu(const int8_t* dados_i8, uint32_t linhas, uint32_t colunas) {
    using namespace megakernel::glimmer15::p6b_g15;
    if ((colunas % 64u) != 0u) {
        throw std::invalid_argument("Int8-6b-Patch requires columns divisible by 64");
    }
    const uint64_t total_pesos = uint64_t(linhas) * uint64_t(colunas);
    const uint64_t num_pac16 = total_pesos / 16ull;
    const uint32_t num_grupos64 = static_cast<uint32_t>(total_pesos / 64ull);
    const uint32_t num_sb512 = (num_grupos64 + 7u) / 8u;

    std::vector<uint32_t> base6b(size_t(num_pac16) * 3u, 0u);
    for (uint64_t p = 0ull; p < num_pac16; ++p) {
        const int8_t* q = dados_i8 + p * 16ull;
        uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
        for (int i = 0; i < 5; ++i) {
            w0 |= (uint32_t(uint8_t(q[i]) & 0x3Fu) << (6 * i));
            w1 |= (uint32_t(uint8_t(q[5 + i]) & 0x3Fu) << (6 * i));
            w2 |= (uint32_t(uint8_t(q[10 + i]) & 0x3Fu) << (6 * i));
        }
        const uint32_t u15 = uint32_t(uint8_t(q[15]) & 0x3Fu);
        w0 |= ((u15 & 3u) << 30);
        w1 |= (((u15 >> 2) & 3u) << 30);
        w2 |= (((u15 >> 4) & 3u) << 30);
        base6b[size_t(p) * 3u + 0u] = w0;
        base6b[size_t(p) * 3u + 1u] = w1;
        base6b[size_t(p) * 3u + 2u] = w2;
    }

    std::vector<uint32_t> sb_ptr(size_t(num_sb512) + 1u, 0u);
    std::vector<uint64_t> sb_marcos(num_sb512, 0ull);
    std::vector<uint8_t> patch1b;
    patch1b.reserve(size_t(total_pesos / 16ull));

    for (uint32_t sb = 0u; sb < num_sb512; ++sb) {
        const uint32_t base_sb = static_cast<uint32_t>(patch1b.size());
        sb_ptr[sb] = base_sb;
        uint64_t marcos = 0ull;
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint32_t grp_idx = sb * 8u + g;
            if (grp_idx < num_grupos64) {
                const int8_t* qg = dados_i8 + uint64_t(grp_idx) * 64ull;
                for (uint32_t col6 = 0u; col6 < 64u; ++col6) {
                    const int8_t v = qg[col6];
                    if (v < -32 || v > 31) {
                        const uint8_t cod = static_cast<uint8_t>((col6 << 2) | ((uint8_t(v) >> 6) & 3u));
                        patch1b.push_back(cod);
                    }
                }
            }
            if (g < 7u) {
                const uint64_t acum = uint64_t(patch1b.size() - base_sb);
                marcos |= ((acum & 0x1FFull) << (9u * g));
            }
        }
        sb_marcos[sb] = marcos;
    }
    const uint32_t total_outliers = static_cast<uint32_t>(patch1b.size());
    sb_ptr[num_sb512] = total_outliers;
    patch1b.resize(patch1b.size() + BYTES_GUARDA_PATCH, 0u);

    const size_t off_base6b = 256u;
    const size_t bytes_base6b = base6b.size() * sizeof(uint32_t);
    const size_t off_sb_ptr = alinhar_bytes_p6b(off_base6b + bytes_base6b, 16u);
    const size_t off_sb_marcos = alinhar_bytes_p6b(off_sb_ptr + sb_ptr.size() * sizeof(uint32_t), 16u);
    const size_t off_patch1b = alinhar_bytes_p6b(off_sb_marcos + sb_marcos.size() * sizeof(uint64_t), 16u);
    const size_t bytes_totais = alinhar_bytes_p6b(off_patch1b + patch1b.size(), 64u);

    std::vector<uint8_t> banco(bytes_totais, 0u);
    CabecalhoBancoInt8Fixo6bPatch cab{};
    cab.magica0 = MAGICA_INT8_6B_PATCH_W0;
    cab.magica1 = MAGICA_INT8_6B_PATCH_W1;
    cab.linhas = linhas;
    cab.colunas = colunas;
    cab.num_grupos64 = num_grupos64;
    cab.num_sb512 = num_sb512;
    cab.total_outliers = total_outliers;
    cab.off_base6b = static_cast<uint32_t>(off_base6b);
    cab.off_sb_ptr = static_cast<uint32_t>(off_sb_ptr);
    cab.off_sb_marcos = static_cast<uint32_t>(off_sb_marcos);
    cab.off_patch1b = static_cast<uint32_t>(off_patch1b);
    cab.bytes_totais = bytes_totais;
    cab.bytes_logicos = total_pesos;

    std::memcpy(banco.data(), &cab, sizeof(cab));
    std::memcpy(banco.data() + off_base6b, base6b.data(), bytes_base6b);
    std::memcpy(banco.data() + off_sb_ptr, sb_ptr.data(), sb_ptr.size() * sizeof(uint32_t));
    std::memcpy(banco.data() + off_sb_marcos, sb_marcos.data(), sb_marcos.size() * sizeof(uint64_t));
    std::memcpy(banco.data() + off_patch1b, patch1b.data(), patch1b.size());
    return banco;
}

/** Sobe uma matriz `BF16 [N, K]` em CPU para `MatrizDensaGlimmer15GPU` (`Int8-6b-Patch` ou `MXFP4 + Delta-E8M0`). */
inline megakernel::glimmer15::MatrizDensaGlimmer15GPU subir_matriz_bf16_para_gpu(
    PesosGlimmer15GPU& dono,
    const uint16_t* bf16,
    uint32_t N,
    uint32_t K,
    bool usar_mxfp4,
    bool usar_delta_e8m0,
    bool usar_int8_6b_patch,
    const char* rotulo
) {
    using megakernel::glimmer15::FormatoMatrizGlimmer15;
    using megakernel::glimmer15::MatrizDensaGlimmer15GPU;
    MatrizDensaGlimmer15GPU m{};
    m.linhas = N;
    m.colunas = K;

    if (!usar_mxfp4) {
        std::vector<int8_t> q_i8(size_t(N) * size_t(K), 0);
        std::vector<float> esc(N, 1.0f);
        uint64_t outliers_i8 = 0ull;
        for (uint32_t r = 0u; r < N; ++r) {
            const uint16_t* lin = bf16 + uint64_t(r) * K;
            float amax = 0.0f;
            for (uint32_t c = 0u; c < K; ++c) {
                const float v = megakernel::glimmer15::bf16_para_f32_g15(lin[c]);
                if (!std::isfinite(v)) throw std::runtime_error(std::string("non-finite BF16 weight in ") + rotulo);
                const float a = std::fabs(v);
                if (a > amax) amax = a;
            }
            const float s = (amax > 1.0e-30f) ? (amax / 127.0f) : 1.0f;
            const float inv = (amax > 1.0e-30f) ? (127.0f / amax) : 0.0f;
            esc[r] = s;
            int8_t* dst = q_i8.data() + uint64_t(r) * K;
            for (uint32_t c = 0u; c < K; ++c) {
                const float qf = std::nearbyint(megakernel::glimmer15::bf16_para_f32_g15(lin[c]) * inv);
                const int8_t qi = static_cast<int8_t>(std::clamp(qf, -127.0f, 127.0f));
                dst[c] = qi;
                if (qi < -32 || qi > 31) ++outliers_i8;
            }
        }
        m.escalas_f32 = static_cast<float*>(dono.alocar_gpu(size_t(N) * sizeof(float), rotulo));
        if (hipMemcpy(m.escalas_f32, esc.data(), size_t(N) * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
            throw std::runtime_error(std::string("H2D INT8 scales failed: ") + rotulo);
        }
        const uint64_t total_pesos_i8 = uint64_t(N) * uint64_t(K);
        if (usar_int8_6b_patch && (K % 64u) == 0u && (outliers_i8 * 64ull <= total_pesos_i8)) {
            const auto comp = comprimir_int8_6b_patch_cpu(q_i8.data(), N, K);
            if (comp.size() < q_i8.size()) {
                m.formato = FormatoMatrizGlimmer15::Int8Fixo6bPatch;
                m.dados = static_cast<uint8_t*>(dono.alocar_gpu(comp.size(), rotulo));
                if (hipMemcpy(m.dados, comp.data(), comp.size(), hipMemcpyHostToDevice) != hipSuccess) {
                    throw std::runtime_error(std::string("H2D Int8-6b-Patch failed: ") + rotulo);
                }
                dono.bytes_economizados_lossless += (q_i8.size() - comp.size());
                return m;
            }
        }
        m.formato = FormatoMatrizGlimmer15::INT8PorCanal;
        m.dados = static_cast<uint8_t*>(dono.alocar_gpu(q_i8.size(), rotulo));
        if (hipMemcpy(m.dados, q_i8.data(), q_i8.size(), hipMemcpyHostToDevice) != hipSuccess) {
            throw std::runtime_error(std::string("H2D INT8 weights failed: ") + rotulo);
        }
        return m;
    }

    // MXFP4 W4A16 (bloco 32) + Delta-E8M0 lossless SMEM
    if ((K % 32u) != 0u) throw std::invalid_argument("MXFP4 requires K divisible by 32");
    const uint32_t gk = K / 32u;
    std::vector<uint8_t> u4(size_t(N) * size_t(K / 2u), 0u);
    std::vector<uint8_t> e8(size_t(N) * size_t(gk), 0u);

    for (uint32_t r = 0u; r < N; ++r) {
        const uint16_t* lin = bf16 + uint64_t(r) * K;
        for (uint32_t g = 0u; g < gk; ++g) {
            float vals[32];
            float amax = 0.0f;
            for (uint32_t j = 0u; j < 32u; ++j) {
                const float v = megakernel::glimmer15::bf16_para_f32_g15(lin[g * 32u + j]);
                if (!std::isfinite(v)) throw std::runtime_error(std::string("non-finite BF16 weight in ") + rotulo);
                vals[j] = v;
                const float a = std::fabs(v);
                if (a > amax) amax = a;
            }
            uint8_t cod_e = 0u;
            float inv_e = 0.0f;
            if (amax > 0.0f) {
                uint32_t bm = 0u;
                std::memcpy(&bm, &amax, sizeof(uint32_t));
                const int exp_m = int((bm >> 23) & 0xFFu) - 127;
                const int exp_s = (amax > 6.0f * std::ldexp(1.0f, exp_m - 2)) ? (exp_m - 1) : (exp_m - 2);
                const int clamped = std::clamp(exp_s + 127, 0, 240);
                cod_e = static_cast<uint8_t>(clamped);
                inv_e = std::ldexp(1.0f, 127 - clamped);
            }
            e8[uint64_t(r) * gk + g] = cod_e;
            uint8_t* dst = u4.data() + uint64_t(r) * (K / 2u) + g * 16u;
            for (uint32_t b = 0u; b < 16u; ++b) {
                const uint8_t n0 = quantizar_nibble_e2m1_cpu(vals[2u * b] * inv_e);
                const uint8_t n1 = quantizar_nibble_e2m1_cpu(vals[2u * b + 1u] * inv_e);
                dst[b] = static_cast<uint8_t>((n0 & 0x0Fu) | ((n1 & 0x0Fu) << 4));
            }
        }
    }

    m.dados = static_cast<uint8_t*>(dono.alocar_gpu(u4.size(), rotulo));
    if (hipMemcpy(m.dados, u4.data(), u4.size(), hipMemcpyHostToDevice) != hipSuccess) {
        throw std::runtime_error(std::string("H2D MXFP4 data failed: ") + rotulo);
    }
    if (usar_delta_e8m0) {
        const auto delta = comprimir_delta_e8m0_cpu(e8.data(), static_cast<uint32_t>(e8.size()));
        m.formato = FormatoMatrizGlimmer15::MXFP4DeltaE8M0;
        m.superblocos_delta = mxfp4_delta_e8m0::contar_superblocos_delta_e8m0(static_cast<uint32_t>(e8.size()));
        m.escalas_e8m0 = static_cast<uint8_t*>(dono.alocar_gpu(delta.size(), rotulo));
        if (hipMemcpy(m.escalas_e8m0, delta.data(), delta.size(), hipMemcpyHostToDevice) != hipSuccess) {
            throw std::runtime_error(std::string("H2D Delta-E8M0 failed: ") + rotulo);
        }
        if (e8.size() > delta.size()) dono.bytes_economizados_lossless += (e8.size() - delta.size());
    } else {
        m.formato = FormatoMatrizGlimmer15::MXFP4Bloco32;
        m.escalas_e8m0 = static_cast<uint8_t*>(dono.alocar_gpu(e8.size(), rotulo));
        if (hipMemcpy(m.escalas_e8m0, e8.data(), e8.size(), hipMemcpyHostToDevice) != hipSuccess) {
            throw std::runtime_error(std::string("H2D MXFP4 scales failed: ") + rotulo);
        }
    }
    return m;
}

/** Metadado indexado de um tensor dentro de um arquivo `.safetensors`. */
struct MetaTensorShardG15 {
    std::filesystem::path arquivo;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t offset_absoluto = 0ull;
    uint64_t bytes = 0ull;
};

/** Abre o índice `model.safetensors.index.json` (ou `model.safetensors` único) de uma pasta de checkpoint. */
inline std::unordered_map<std::string, MetaTensorShardG15> indexar_pasta_safetensors_g15(
    const std::filesystem::path& pasta
) {
    std::vector<std::filesystem::path> shards;
    const auto idx_path = pasta / "model.safetensors.index.json";
    if (std::filesystem::is_regular_file(idx_path)) {
        std::ifstream fi(idx_path, std::ios::binary);
        if (!fi) throw std::runtime_error("glimmer15 loader: failed to open " + idx_path.string());
        const std::string txt((std::istreambuf_iterator<char>(fi)), std::istreambuf_iterator<char>());
        const auto raiz = json::analisar(txt);
        const auto& wm = raiz["weight_map"];
        if (wm.tipo != json::Valor::Tipo::OBJETO) {
            throw std::runtime_error("glimmer15 loader: weight_map must be a JSON object");
        }
        std::unordered_map<std::string, bool> vistos;
        for (size_t idx = 0u; idx < wm.chaves.size(); ++idx) {
            const std::string s = wm.valores[idx].str();
            if (!vistos[s]) {
                vistos[s] = true;
                shards.push_back(pasta / s);
            }
        }
    } else if (std::filesystem::is_regular_file(pasta / "model.safetensors")) {
        shards.push_back(pasta / "model.safetensors");
    } else {
        throw std::runtime_error("glimmer15 loader: neither model.safetensors.index.json nor model.safetensors found in " +
                                 pasta.string());
    }

    std::unordered_map<std::string, MetaTensorShardG15> catalogo;
    for (const auto& sh : shards) {
        std::ifstream fs(sh, std::ios::binary | std::ios::ate);
        if (!fs) throw std::runtime_error("glimmer15 loader: failed to open shard " + sh.string());
        const uint64_t tam = static_cast<uint64_t>(fs.tellg());
        if (tam < 16ull) throw std::runtime_error("glimmer15 loader: truncated shard " + sh.string());
        fs.seekg(0);
        uint64_t tam_cab = 0ull;
        fs.read(reinterpret_cast<char*>(&tam_cab), 8);
        if (tam_cab == 0ull || tam_cab > (64ull << 20) || 8ull + tam_cab > tam) {
            throw std::runtime_error("glimmer15 loader: invalid safetensors header in " + sh.string());
        }
        std::string cab(static_cast<size_t>(tam_cab), '\0');
        fs.read(cab.data(), static_cast<std::streamsize>(tam_cab));
        const auto r = json::analisar(cab);
        if (r.tipo != json::Valor::Tipo::OBJETO) {
            throw std::runtime_error("glimmer15 loader: safetensors header root must be a JSON object in " + sh.string());
        }
        const uint64_t base = 8ull + tam_cab;
        for (size_t idx = 0u; idx < r.chaves.size(); ++idx) {
            const auto& nome = r.chaves[idx];
            const auto& val = r.valores[idx];
            if (nome == "__metadata__") continue;
            MetaTensorShardG15 m{};
            m.arquivo = sh;
            m.dtype = val["dtype"].str();
            for (const auto& d : val["shape"].lista) m.shape.push_back(d.inteiro());
            const auto& offs = val["data_offsets"].lista;
            if (offs.size() != 2u) {
                throw std::runtime_error("glimmer15 loader: invalid data_offsets for " + nome);
            }
            const uint64_t ini = static_cast<uint64_t>(offs[0].inteiro());
            const uint64_t fim = static_cast<uint64_t>(offs[1].inteiro());
            if (fim < ini || base + fim > tam) {
                throw std::runtime_error("glimmer15 loader: corrupted tensor offsets for " + nome);
            }
            m.offset_absoluto = base + ini;
            m.bytes = fim - ini;
            if (!catalogo.emplace(nome, std::move(m)).second) {
                throw std::runtime_error("glimmer15 loader: duplicate tensor key " + nome);
            }
        }
    }
    return catalogo;
}

/** Lê os bytes exatos de um `MetaTensorShardG15` sob demanda. */
inline std::vector<uint8_t> ler_bytes_tensor_g15(const MetaTensorShardG15& m) {
    std::ifstream f(m.arquivo, std::ios::binary);
    if (!f) throw std::runtime_error("glimmer15 loader: failed to reopen shard " + m.arquivo.string());
    f.seekg(static_cast<std::streamoff>(m.offset_absoluto));
    std::vector<uint8_t> out(static_cast<size_t>(m.bytes));
    if (m.bytes > 0ull && !f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(m.bytes))) {
        throw std::runtime_error("glimmer15 loader: incomplete read from " + m.arquivo.string());
    }
    return out;
}

/**
 * Reconstrói uma matriz `BF16 [N, K]` em memória host a partir de qualquer um dos 3 formatos oficiais no disco:
 * - `BF16` direto (`<prefixo>.weight`);
 * - `QAT INT4` (`<prefixo>.weight_packed` U8 + `.weight_scale` F16 `[N, K/256]` + `.weight_offset` F16 `[N, K/256]`);
 * - `ModelOpt NVFP4` (`<prefixo>.weight` U8 `[N, K/2]` + `.weight_scale` F8_E4M3 `[N, K/16]` + `.weight_scale_2` F32).
 */
inline std::vector<uint16_t> ler_matriz_como_bf16_g15(
    const std::unordered_map<std::string, MetaTensorShardG15>& cat,
    const std::string& prefixo,
    uint32_t N,
    uint32_t K
) {
    std::vector<uint16_t> out(size_t(N) * size_t(K), 0u);
    const auto it_w = cat.find(prefixo + ".weight");
    const auto it_p = cat.find(prefixo + ".weight_packed");

    if (it_w != cat.end() && it_w->second.dtype == "BF16") {
        if (it_w->second.bytes != uint64_t(N) * uint64_t(K) * 2ull) {
            throw std::runtime_error("glimmer15 loader: BF16 byte size mismatch for " + prefixo);
        }
        const auto raw = ler_bytes_tensor_g15(it_w->second);
        std::memcpy(out.data(), raw.data(), raw.size());
        return out;
    }

    if (it_p != cat.end()) {
        // QAT INT4 fractional_q4 (group_size = 256): dequant = ((q + offset) * scale).to(bf16)
        const auto it_sc = cat.find(prefixo + ".weight_scale");
        const auto it_of = cat.find(prefixo + ".weight_offset");
        if (it_sc == cat.end() || it_of == cat.end()) {
            throw std::runtime_error("glimmer15 loader: missing INT4 scale/offset for " + prefixo);
        }
        const uint32_t gs = 256u;
        if ((K % gs) != 0u) {
            throw std::runtime_error("glimmer15 loader: INT4 K must be divisible by 256 for " + prefixo);
        }
        const uint32_t ng = K / gs;
        const auto pk = ler_bytes_tensor_g15(it_p->second);
        const auto sc_b = ler_bytes_tensor_g15(it_sc->second);
        const auto of_b = ler_bytes_tensor_g15(it_of->second);
        const uint64_t bytes_pk_esp = uint64_t(N) * uint64_t(K / 2u);
        const uint64_t bytes_sc_esp = uint64_t(N) * uint64_t(ng) * sizeof(uint16_t);
        if (pk.size() != bytes_pk_esp || sc_b.size() != bytes_sc_esp || of_b.size() != bytes_sc_esp) {
            throw std::runtime_error("glimmer15 loader: INT4 packed/scale/offset size mismatch for " + prefixo);
        }
        const auto* sc_f16 = reinterpret_cast<const uint16_t*>(sc_b.data());
        const auto* of_f16 = reinterpret_cast<const uint16_t*>(of_b.data());
        for (uint32_t r = 0u; r < N; ++r) {
            for (uint32_t g = 0u; g < ng; ++g) {
                const float s = fp16_para_f32_cpu(sc_f16[uint64_t(r) * ng + g]);
                const float o = fp16_para_f32_cpu(of_f16[uint64_t(r) * ng + g]);
                const uint8_t* p_row = pk.data() + uint64_t(r) * (K / 2u) + g * 128u;
                uint16_t* dst = out.data() + uint64_t(r) * K + g * 256u;
                for (uint32_t b = 0u; b < 128u; ++b) {
                    const float q0 = float(p_row[b] & 0x0Fu);
                    const float q1 = float((p_row[b] >> 4) & 0x0Fu);
                    dst[2u * b]      = megakernel::glimmer15::f32_para_bf16_g15((q0 + o) * s);
                    dst[2u * b + 1u] = megakernel::glimmer15::f32_para_bf16_g15((q1 + o) * s);
                }
            }
        }
        return out;
    }

    if (it_w != cat.end() && it_w->second.dtype == "U8") {
        // Verifica se é MXFP4 pré-convertido pelo conversor_glimmer15.py (.weight_scale U8 E8M0, sem .weight_scale_2)
        // ou ModelOpt NVFP4 (.weight_scale F8_E4M3 gs=16 + .weight_scale_2 F32)
        const auto it_sc = cat.find(prefixo + ".weight_scale");
        const auto it_sc2 = cat.find(prefixo + ".weight_scale_2");
        if (it_sc == cat.end()) {
            throw std::runtime_error("glimmer15 loader: missing weight_scale for U8 tensor " + prefixo);
        }
        static constexpr float MAG_E2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        const auto pk = ler_bytes_tensor_g15(it_w->second);
        const auto sc_b = ler_bytes_tensor_g15(it_sc->second);

        const uint64_t bytes_pk_esp = uint64_t(N) * uint64_t(K / 2u);
        if ((K % 2u) != 0u || pk.size() != bytes_pk_esp) {
            throw std::runtime_error("glimmer15 loader: U8 packed byte size mismatch for " + prefixo);
        }

        if (it_sc2 != cat.end()) {
            // NVFP4: group_size = 16, F8_E4M3 block scale * F32 weight_scale_2
            if ((K % 16u) != 0u) {
                throw std::runtime_error("glimmer15 loader: NVFP4 K must be divisible by 16 for " + prefixo);
            }
            const auto sc2_b = ler_bytes_tensor_g15(it_sc2->second);
            const uint32_t ng = K / 16u;
            if (sc_b.size() != uint64_t(N) * uint64_t(ng) || sc2_b.size() != sizeof(float)) {
                throw std::runtime_error("glimmer15 loader: NVFP4 scale/scale_2 size mismatch for " + prefixo);
            }
            float s_global = 1.0f;
            std::memcpy(&s_global, sc2_b.data(), sizeof(float));
            for (uint32_t r = 0u; r < N; ++r) {
                for (uint32_t g = 0u; g < ng; ++g) {
                    const float s = megakernel::glimmer15::fp8_e4m3_para_f32_g15(sc_b[uint64_t(r) * ng + g]) * s_global;
                    const uint8_t* p_row = pk.data() + uint64_t(r) * (K / 2u) + g * 8u;
                    uint16_t* dst = out.data() + uint64_t(r) * K + g * 16u;
                    for (uint32_t b = 0u; b < 8u; ++b) {
                        const uint8_t n0 = p_row[b] & 0x0Fu;
                        const uint8_t n1 = (p_row[b] >> 4) & 0x0Fu;
                        const float v0 = ((n0 & 8u) ? -MAG_E2M1[n0 & 7u] : MAG_E2M1[n0 & 7u]) * s;
                        const float v1 = ((n1 & 8u) ? -MAG_E2M1[n1 & 7u] : MAG_E2M1[n1 & 7u]) * s;
                        dst[2u * b]      = megakernel::glimmer15::f32_para_bf16_g15(v0);
                        dst[2u * b + 1u] = megakernel::glimmer15::f32_para_bf16_g15(v1);
                    }
                }
            }
            return out;
        }

        // MXFP4 OCP (group_size = 32, E8M0 U8)
        if ((K % 32u) != 0u) {
            throw std::runtime_error("glimmer15 loader: MXFP4 K must be divisible by 32 for " + prefixo);
        }
        const uint32_t ng = K / 32u;
        if (sc_b.size() != uint64_t(N) * uint64_t(ng)) {
            throw std::runtime_error("glimmer15 loader: MXFP4 weight_scale size mismatch for " + prefixo);
        }
        for (uint32_t r = 0u; r < N; ++r) {
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint8_t e8 = sc_b[uint64_t(r) * ng + g];
                const float s = (e8 == 0u) ? std::ldexp(1.0f, -127) : std::ldexp(1.0f, int(e8) - 127);
                const uint8_t* p_row = pk.data() + uint64_t(r) * (K / 2u) + g * 16u;
                uint16_t* dst = out.data() + uint64_t(r) * K + g * 32u;
                for (uint32_t b = 0u; b < 16u; ++b) {
                    const uint8_t n0 = p_row[b] & 0x0Fu;
                    const uint8_t n1 = (p_row[b] >> 4) & 0x0Fu;
                    const float v0 = ((n0 & 8u) ? -MAG_E2M1[n0 & 7u] : MAG_E2M1[n0 & 7u]) * s;
                    const float v1 = ((n1 & 8u) ? -MAG_E2M1[n1 & 7u] : MAG_E2M1[n1 & 7u]) * s;
                    dst[2u * b]      = megakernel::glimmer15::f32_para_bf16_g15(v0);
                    dst[2u * b + 1u] = megakernel::glimmer15::f32_para_bf16_g15(v1);
                }
            }
        }
        return out;
    }

    throw std::runtime_error("glimmer15 loader: required matrix not found: " + prefixo);
}

/** Sobe diretamente uma matriz `MXFP4` já empacotada no disco (`U8 + E8M0`) comprimindo escalas em `Delta-E8M0` SMEM. */
inline bool tentar_subir_mxfp4_direto_g15(
    PesosGlimmer15GPU& dono,
    const std::unordered_map<std::string, MetaTensorShardG15>& cat,
    const std::string& prefixo,
    uint32_t N,
    uint32_t K,
    bool delta_e8m0,
    megakernel::glimmer15::MatrizDensaGlimmer15GPU& out_mat
) {
    const auto it_w = cat.find(prefixo + ".weight");
    const auto it_s = cat.find(prefixo + ".weight_scale");
    const auto it_s2 = cat.find(prefixo + ".weight_scale_2");
    if (it_w == cat.end() || it_s == cat.end() || it_s2 != cat.end() ||
        it_w->second.dtype != "U8" || it_s->second.dtype != "U8") {
        return false;
    }
    const auto u4 = ler_bytes_tensor_g15(it_w->second);
    const auto e8 = ler_bytes_tensor_g15(it_s->second);
    if (u4.size() != size_t(N) * size_t(K / 2u) || e8.size() != size_t(N) * size_t(K / 32u)) {
        throw std::runtime_error("glimmer15 loader: pre-packed MXFP4 shape mismatch for " + prefixo);
    }
    out_mat = {};
    out_mat.linhas = N;
    out_mat.colunas = K;
    out_mat.dados = static_cast<uint8_t*>(dono.alocar_gpu(u4.size(), prefixo.c_str()));
    if (hipMemcpy(out_mat.dados, u4.data(), u4.size(), hipMemcpyHostToDevice) != hipSuccess) {
        throw std::runtime_error("glimmer15 loader: H2D pre-packed MXFP4 data failed");
    }
    if (delta_e8m0) {
        const auto delta = comprimir_delta_e8m0_cpu(e8.data(), static_cast<uint32_t>(e8.size()));
        out_mat.formato = megakernel::glimmer15::FormatoMatrizGlimmer15::MXFP4DeltaE8M0;
        out_mat.superblocos_delta = mxfp4_delta_e8m0::contar_superblocos_delta_e8m0(static_cast<uint32_t>(e8.size()));
        out_mat.escalas_e8m0 = static_cast<uint8_t*>(dono.alocar_gpu(delta.size(), prefixo.c_str()));
        if (hipMemcpy(out_mat.escalas_e8m0, delta.data(), delta.size(), hipMemcpyHostToDevice) != hipSuccess) {
            throw std::runtime_error("glimmer15 loader: H2D pre-packed Delta-E8M0 failed");
        }
        if (e8.size() > delta.size()) dono.bytes_economizados_lossless += (e8.size() - delta.size());
    } else {
        out_mat.formato = megakernel::glimmer15::FormatoMatrizGlimmer15::MXFP4Bloco32;
        out_mat.escalas_e8m0 = static_cast<uint8_t*>(dono.alocar_gpu(e8.size(), prefixo.c_str()));
        if (hipMemcpy(out_mat.escalas_e8m0, e8.data(), e8.size(), hipMemcpyHostToDevice) != hipSuccess) {
            throw std::runtime_error("glimmer15 loader: H2D pre-packed MXFP4 scales failed");
        }
    }
    return true;
}

/** Sobe um vetor `BF16 [D]` exigindo tamanho exato. */
inline uint16_t* subir_vetor_bf16_g15(
    PesosGlimmer15GPU& dono,
    const std::unordered_map<std::string, MetaTensorShardG15>& cat,
    const std::string& chave,
    uint32_t D
) {
    const auto it = cat.find(chave);
    if (it == cat.end() || it->second.dtype != "BF16" || it->second.bytes != uint64_t(D) * 2ull) {
        throw std::runtime_error("glimmer15 loader: missing or invalid BF16 vector " + chave);
    }
    const auto raw = ler_bytes_tensor_g15(it->second);
    auto* ptr = static_cast<uint16_t*>(dono.alocar_gpu(raw.size(), chave.c_str()));
    if (hipMemcpy(ptr, raw.data(), raw.size(), hipMemcpyHostToDevice) != hipSuccess) {
        throw std::runtime_error("glimmer15 loader: H2D BF16 vector failed: " + chave);
    }
    return ptr;
}

}  // namespace detalhe_carga_g15

/**
 * Carrega em streaming todos os pesos residentes de texto do Muse Glimmer 1.5 (`30B`) para a GPU HIP.
 *
 * @param pasta_pesos diretório com `config.json` e os shards `.safetensors` (`BF16`, `NAPKIN MXFP4`, `INT4` ou `NVFP4`)
 * @param modo `ModoCargaGlimmer15::NormalINT8` (`Int8-6b-Patch` `0 ULP`) ou `FastMXFP4` (`MXFP4 + Delta-E8M0` `δ = 0`)
 * @param delta_e8m0 habilita compressão `Delta-E8M0` SMEM lossless nos bancos MXFP4 (`true` por padrão)
 * @param int8_6b_patch habilita compressão `Int8-6b-Patch` lossless nos bancos INT8 (`true` por padrão)
 * @return PesosGlimmer15GPU contêiner RAII completo e validado
 */
inline PesosGlimmer15GPU carregar_pesos_glimmer15_gpu(
    const std::filesystem::path& pasta_pesos,
    ModoCargaGlimmer15 modo = ModoCargaGlimmer15::NormalINT8,
    bool delta_e8m0 = true,
    bool int8_6b_patch = true
) {
    using namespace detalhe_carga_g15;
    const auto cat = indexar_pasta_safetensors_g15(pasta_pesos);

    // Recusa qualquer tensor de texto desconhecido antes de alocar VRAM (fail-loud!)
    for (const auto& [nome, _] : cat) {
        const auto cl = classificar_tensor_glimmer15(nome);
        if (cl.grupo == GrupoTensorGlimmer15::Desconhecido) {
            throw std::runtime_error("glimmer15 loader: unrecognized tensor in checkpoint: " + nome);
        }
    }

    PesosGlimmer15GPU p{};
    p.modo = modo;
    p.delta_e8m0 = delta_e8m0;
    p.int8_6b_patch = int8_6b_patch;

    constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);
    constexpr uint32_t I = uint32_t(dimensoes_glimmer15::INTERMEDIARIO);
    constexpr uint32_t V = uint32_t(dimensoes_glimmer15::VOCABULARIO);
    const bool mxfp4_camadas = (modo == ModoCargaGlimmer15::FastMXFP4);
    if (!mxfp4_camadas) {
        // Recusa fail-loud modo Normal INT8 quando o checkpoint em disco já está pré-reduzido a 4 bits (MXFP4/INT4/NVFP4):
        // re-quantizar MXFP4 -> BF16 -> INT8 consumiria ~25 GiB de VRAM em vez de ~15,8 GiB sem recuperar precisão.
        const bool camada0_ja_4bits =
            cat.count("model.language_model.layers.0.self_attn.qkv_gate_proj.weight_scale") > 0u ||
            cat.count("model.language_model.layers.0.self_attn.q_proj.weight_scale") > 0u ||
            cat.count("model.language_model.layers.0.self_attn.o_proj.weight_scale") > 0u;
        if (camada0_ja_4bits) {
            throw std::runtime_error(
                "muse-glimmer-1.5: Normal INT8 mode requires BF16 layer weights on disk, but this checkpoint was "
                "converted in 4-bit MXFP4 (--fast) format; start the resident with --fast or convert weights in bf16 mode");
        }
    }

    // 1) Globais: norm, embed_tokens (sempre Int8-6b-Patch 0 ULP), lm_head (sempre Int8-6b-Patch 0 ULP)
    p.norm_final = subir_vetor_bf16_g15(p, cat, "model.language_model.norm.weight", H);
    {
        const auto emb = ler_matriz_como_bf16_g15(cat, "model.language_model.embed_tokens", V, H);
        p.embed_tokens = subir_matriz_bf16_para_gpu(p, emb.data(), V, H, false, delta_e8m0, int8_6b_patch, "embed_tokens");
    }
    {
        const auto lm = ler_matriz_como_bf16_g15(cat, "lm_head", V, H);
        p.lm_head = subir_matriz_bf16_para_gpu(p, lm.data(), V, H, false, delta_e8m0, int8_6b_patch, "lm_head");
    }

    // 2) 52 camadas híbridas [Local SWA-2048 x 3, Global NoPE x 1]
    for (int c = 0; c < dimensoes_glimmer15::CAMADAS; ++c) {
        const std::string pfx = "model.language_model.layers." + std::to_string(c) + ".";
        auto& L = p.camadas[size_t(c)];
        L.input_layernorm            = subir_vetor_bf16_g15(p, cat, pfx + "input_layernorm.weight", H);
        L.post_attention_layernorm   = subir_vetor_bf16_g15(p, cat, pfx + "post_attention_layernorm.weight", H);
        L.pre_feedforward_layernorm  = subir_vetor_bf16_g15(p, cat, pfx + "pre_feedforward_layernorm.weight", H);
        L.post_feedforward_layernorm = subir_vetor_bf16_g15(p, cat, pfx + "post_feedforward_layernorm.weight", H);

        // qkv_gate [8704, 6656] = [q(4096) | gate(4096) | k(256) | v(256)]
        if (!(mxfp4_camadas && tentar_subir_mxfp4_direto_g15(
                p, cat, pfx + "self_attn.qkv_gate_proj", dimensoes_glimmer15::DIM_QKV_GATE, H, delta_e8m0, L.qkv_gate))) {
            std::vector<uint16_t> qkvg(size_t(dimensoes_glimmer15::DIM_QKV_GATE) * H);
            if (cat.count(pfx + "self_attn.qkv_gate_proj.weight")) {
                qkvg = ler_matriz_como_bf16_g15(cat, pfx + "self_attn.qkv_gate_proj", dimensoes_glimmer15::DIM_QKV_GATE, H);
            } else {
                const auto q = ler_matriz_como_bf16_g15(cat, pfx + "self_attn.q_proj", 4096u, H);
                const auto g = ler_matriz_como_bf16_g15(cat, pfx + "self_attn.gate_proj", 4096u, H);
                const auto k = ler_matriz_como_bf16_g15(cat, pfx + "self_attn.k_proj", 256u, H);
                const auto v = ler_matriz_como_bf16_g15(cat, pfx + "self_attn.v_proj", 256u, H);
                std::memcpy(qkvg.data(),                        q.data(), q.size() * 2u);
                std::memcpy(qkvg.data() + size_t(4096u) * H,    g.data(), g.size() * 2u);
                std::memcpy(qkvg.data() + size_t(8192u) * H,    k.data(), k.size() * 2u);
                std::memcpy(qkvg.data() + size_t(8448u) * H,    v.data(), v.size() * 2u);
            }
            L.qkv_gate = subir_matriz_bf16_para_gpu(
                p, qkvg.data(), dimensoes_glimmer15::DIM_QKV_GATE, H, mxfp4_camadas, delta_e8m0, int8_6b_patch, "qkv_gate");
        }

        // o_proj [6656, 4096]
        if (!(mxfp4_camadas && tentar_subir_mxfp4_direto_g15(
                p, cat, pfx + "self_attn.o_proj", H, 4096u, delta_e8m0, L.o_proj))) {
            const auto o = ler_matriz_como_bf16_g15(cat, pfx + "self_attn.o_proj", H, 4096u);
            L.o_proj = subir_matriz_bf16_para_gpu(
                p, o.data(), H, 4096u, mxfp4_camadas, delta_e8m0, int8_6b_patch, "o_proj");
        }

        // gate_up [39936, 6656] = [gate(19968) | up(19968)]
        if (!(mxfp4_camadas && tentar_subir_mxfp4_direto_g15(
                p, cat, pfx + "mlp.gate_up_proj", 2u * I, H, delta_e8m0, L.gate_up))) {
            std::vector<uint16_t> gu(size_t(2u * I) * H);
            if (cat.count(pfx + "mlp.gate_up_proj.weight")) {
                gu = ler_matriz_como_bf16_g15(cat, pfx + "mlp.gate_up_proj", 2u * I, H);
            } else {
                const auto ga = ler_matriz_como_bf16_g15(cat, pfx + "mlp.gate_proj", I, H);
                const auto up = ler_matriz_como_bf16_g15(cat, pfx + "mlp.up_proj", I, H);
                std::memcpy(gu.data(),                ga.data(), ga.size() * 2u);
                std::memcpy(gu.data() + size_t(I) * H, up.data(), up.size() * 2u);
            }
            L.gate_up = subir_matriz_bf16_para_gpu(
                p, gu.data(), 2u * I, H, mxfp4_camadas, delta_e8m0, int8_6b_patch, "gate_up");
        }

        // down_proj [6656, 19968]
        if (!(mxfp4_camadas && tentar_subir_mxfp4_direto_g15(
                p, cat, pfx + "mlp.down_proj", H, I, delta_e8m0, L.down_proj))) {
            const auto dn = ler_matriz_como_bf16_g15(cat, pfx + "mlp.down_proj", H, I);
            L.down_proj = subir_matriz_bf16_para_gpu(
                p, dn.data(), H, I, mxfp4_camadas, delta_e8m0, int8_6b_patch, "down_proj");
        }
    }

    p.validar_completude();
    return p;
}

/**
 * Contêiner RAII dos pesos residentes do proponente oficial `DFlash2DraftModel` (`Muse-Glimmer-1.5-30B-assistant`).
 */
struct DonoPesosDFlash2G15GPU {
    megakernel::glimmer15::PesosDFlash2G15GPU pesos{};
    PesosGlimmer15GPU arena_raii{};

    /** Carrega e valida `config.json` + `model.safetensors` (`BF16` 81 tensores, `INT4` ou `NVFP4` 153 tensores). */
    void carregar(const std::filesystem::path& pasta_df2) {
        using namespace detalhe_carga_g15;
        const auto cfg_path = pasta_df2 / "config.json";
        std::ifstream fc(cfg_path, std::ios::binary);
        if (!fc) throw std::runtime_error("DFlash2 Glimmer 1.5: missing config.json in " + pasta_df2.string());
        const std::string txt((std::istreambuf_iterator<char>(fc)), std::istreambuf_iterator<char>());
        const auto cfg = json::analisar(txt);

        if (cfg["hidden_size"].inteiro() != dimensoes_glimmer15::OCULTO ||
            cfg["intermediate_size"].inteiro() != dimensoes_glimmer15::INTERMEDIARIO ||
            cfg["num_hidden_layers"].inteiro() != dimensoes_glimmer15::DF2_CAMADAS ||
            cfg["dflash_config"]["block_size"].inteiro() != dimensoes_glimmer15::DF2_BLOCO_T ||
            cfg["dflash_config"]["mask_token_id"].inteiro() != dimensoes_glimmer15::DF2_MASK_TOKEN_ID) {
            throw std::runtime_error("DFlash2 Glimmer 1.5: config.json geometry mismatch against compiled T=16 contract");
        }

        const auto cat = indexar_pasta_safetensors_g15(pasta_df2);
        constexpr uint32_t H = uint32_t(dimensoes_glimmer15::OCULTO);
        constexpr uint32_t I = uint32_t(dimensoes_glimmer15::INTERMEDIARIO);
        constexpr uint32_t V = uint32_t(dimensoes_glimmer15::VOCABULARIO);

        auto mat_mx = [&](const std::string& pfx, uint32_t N, uint32_t K) {
            const auto bf = ler_matriz_como_bf16_g15(cat, pfx, N, K);
            return subir_matriz_bf16_para_gpu(arena_raii, bf.data(), N, K, true, true, false, pfx.c_str());
        };

        pesos.fc             = mat_mx("fc", H, dimensoes_glimmer15::DF2_DIM_CONTEXTO);
        pesos.hidden_norm    = subir_vetor_bf16_g15(arena_raii, cat, "hidden_norm.weight", H);
        pesos.norm_final     = subir_vetor_bf16_g15(arena_raii, cat, "norm.weight", H);
        pesos.seletor_h_proj = mat_mx("candidate_selector.hidden_projection", 256u, H);
        pesos.pred_codebook  = subir_vetor_bf16_g15(arena_raii, cat, "candidate_selector.predecessor_codebook", V * 256u);
        pesos.succ_codebook  = subir_vetor_bf16_g15(arena_raii, cat, "candidate_selector.successor_codebook", V * 256u);

        for (int c = 0; c < dimensoes_glimmer15::DF2_CAMADAS; ++c) {
            const std::string pfx = "layers." + std::to_string(c) + ".";
            auto& L = pesos.camadas[c];
            L.input_layernorm     = subir_vetor_bf16_g15(arena_raii, cat, pfx + "input_layernorm.weight", H);
            L.post_attn_layernorm = subir_vetor_bf16_g15(arena_raii, cat, pfx + "post_attention_layernorm.weight", H);
            L.attn_conv_base      = subir_vetor_bf16_g15(arena_raii, cat, pfx + "attention_conv.base_kernel", 4u * H);
            L.attn_conv_proj      = mat_mx(pfx + "attention_conv.kernel_projection", 1664u, H);
            L.mlp_conv_base       = subir_vetor_bf16_g15(arena_raii, cat, pfx + "mlp_conv.base_kernel", 4u * H);
            L.mlp_conv_proj       = mat_mx(pfx + "mlp_conv.kernel_projection", 1664u, H);
            L.q_proj              = mat_mx(pfx + "self_attn.q_proj", 4096u, H);
            L.k_proj              = mat_mx(pfx + "self_attn.k_proj", 1024u, H);
            L.v_proj              = mat_mx(pfx + "self_attn.v_proj", 1024u, H);
            L.o_proj              = mat_mx(pfx + "self_attn.o_proj", H, 4096u);
            L.q_norm              = subir_vetor_bf16_g15(arena_raii, cat, pfx + "self_attn.q_norm.weight", 128u);
            L.k_norm              = subir_vetor_bf16_g15(arena_raii, cat, pfx + "self_attn.k_norm.weight", 128u);
            L.gate_proj           = mat_mx(pfx + "mlp.gate_proj", I, H);
            L.up_proj             = mat_mx(pfx + "mlp.up_proj", I, H);
            L.down_proj           = mat_mx(pfx + "mlp.down_proj", H, I);
        }
    }
};

}  // namespace megakernel::host_win::glimmer15
