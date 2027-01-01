/**
 * Atenção Híbrida `[Local SWA-2048 × 3, Global NoPE × 1]` Gated `GQA 16:1` (`32 Q / 2 KV`, `head_dim = 128`) em
 * WMMA `16×16×16` RDNA 3.5 (`gfx1150`, `gfx1151`, `gfx1152`) para o Muse Glimmer 1.5 (`30B`).
 *
 * Responsabilidades:
 * - manter o KV cache híbrido ultra-enxuto:
 *   1) `39` camadas locais `sliding_attention` (`c % 4 != 3`, `RoPE theta = 500.000`): anel circular fixo BF16
 *      `[39, 4096, 2, 2, 128]` = `163.577.856 B` (`156,00 MiB` fixos totais mesmo em `1M` de contexto, zero sobrescrita
 *      em ondas de prefill `M <= 2048` e rewind `O(1)` sem cópia em rejeições especulativas `DFlash2 T = 16`);
 *   2) `13` camadas globais `full_attention` (`c % 4 == 3`, `NoPE theta = 0`): pool paginado dinâmico (`16` tokens por
 *      página) em `FP8 OCP E4M3FN` (**`6,50 KiB/token`** -> `131.072` tokens custam exatos **`832,00 MiB`**!) ou `BF16`
 *      (`13,00 KiB/token`);
 * - `glimmer15_preparar_qkv_cache_m16`: aplica `qk_norm` sem escala (`eps = 1e-5`, `* 3.87` em `Q`), `RoPE` NeoX
 *   `theta = 500.000` exclusivamente nas `39` camadas locais (`NoPE` nas `13` globais) e grava `(K, V)` no anel
 *   circular SWA-2048 ou na tabela de páginas do pool global;
 * - `glimmer15_atencao_gqa16_wmma_m16`: atenção FlashAttention-2 online-softmax usando `wmma_f32_16x16x16_bf16_w32`
 *   com **100% de ocupação matricial mesmo em `M = 1`** (as `16` cabeças `Q` de cada cabeça `KV` formam uma matriz
 *   `16 × 128` exata!), fundida no epílogo com a porta `sigmoid(gate_proj)` (ou gravando `attn_out` puro quando
 *   `qkv_gate_in == nullptr` para permitir `100%` de sobreposição paralela de `attn_gate` na NPU XDNA 2);
 * - `glimmer15_atencao_gqa16_wmma_d128_q4_esp`, `glimmer15_atencao_gqa16_wmma_d128_esp` e `lancar_atencao_gqa16_wmma_g15`:
 *   kernels `Full-D128` (`Q_POR_CTA = 4` com `13,3 KiB <= 16 KiB` LDS -> `4` CTAs/WGP = `80` CTAs simultâneos para lotes
 *   médios e caudas `17 <= tokens <= 256`, e `Q_POR_CTA = 8` com `8` cabeças Q × `16` tokens = `128` consultas/CTA em `2`
 *   barreiras LDS para `tokens > 256`), com desempacotamento vetorial bitwise branchless `FP8 E4M3 -> BF16` em pacotes
 *   `uint4`, pré-carregamento em registradores de `V[k0]` (`ptr_k + 256`) e `K[k0 + 32]`, `V^T` transposta via
 *   `v_permlane16_b32`/`v_permlanex16_b32` sem conflito de bancos, elisão `100%` de máscara nos ladrilhos interiores e
 *   zig-zag de Weyl (`φ`);
 * - `glimmer15_aplicar_porta_atencao_m16`: kernel vetorizado (`uint4`, `0 B/lane` scratch) que aplica
 *   `attn_inout[t, d] *= sigmoid(qkv_gate_in[t, 4096 + d])` após a conclusão concorrente de `attn_gate` na NPU XDNA 2;
 * - `MapaPrefillLoteG15`, `glimmer15_atencao_gqa16_wmma_d128_q4_prefill_lote_esp`,
 *   `glimmer15_atencao_gqa16_wmma_d128_prefill_lote_esp` e `lancar_atencao_gqa16_wmma_prefill_lote_g15`: atenção
 *   `Full-D128` multi-vaga (`bloco_lote`, `2 <= K <= 4`, `M_total <= 2048`) sem vazamento de KV entre vagas e com
 *   paridade exata `0 ULP` frente ao prefill individual `B = 1`.
 *
 * @package megakernel.native.gfx1151.glimmer15
 * @llmdoc Todos os kernels compilam com `0 B/lane` de Scratch, VGPR e SGPR spill em `gfx1150`, `gfx1151` e `gfx1152`.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "../modelos/muse_glimmer_1_5.h"
#include "auxiliares_g15.h"
#include "gemm_denso_g15.h"

namespace megakernel::glimmer15 {

/** Formato de armazenamento das 13 camadas globais NoPE no pool paginado. */
enum class FormatoKVGlobalGlimmer15 : uint8_t {
    FP8_E4M3 = 0, ///< 6,50 KiB/token nas 13 camadas globais (padrão de produção)
    BF16 = 1,     ///< 13,00 KiB/token nas 13 camadas globais
};

/**
 * Descritor device do cache KV híbrido de uma vaga (`39` anéis locais BF16 contíguos + tabela de páginas do pool global).
 *
 * @llmdoc Layout físico:
 *   - `anel_local_bf16`: `[39][ANEL_SWA=4096][2 (K=0, V=1)][2 (KV heads)][128]` contíguo (`156,00 MiB` fixos, `0` branch
 *     em todos os kernels de atenção e preparo KV);
 *   - `pool_global_bytes`: `[max_paginas][13][PAGINA=16][2 (K=0, V=1)][2 (KV heads)][128]` em `uint8_t` (FP8) ou
 *     `uint16_t` (BF16);
 *   - `tabela_paginas_vaga`: `int32_t[max_paginas_vaga]` mapeando `pagina_logica = pos / 16` -> `pagina_fisica`.
 */
struct VisaoKVHibridoG15Dev {
    uint16_t* anel_local_bf16 = nullptr;
    uint8_t* pool_global_bytes = nullptr;
    const int32_t* tabela_paginas_vaga = nullptr;
    uint32_t max_paginas_vaga = 0u;
    FormatoKVGlobalGlimmer15 formato_global = FormatoKVGlobalGlimmer15::FP8_E4M3;
};

/** Máximo de vagas simultâneas unificadas num único passo especulativo `mtp_lote` (`B <= 4`). */
inline constexpr uint32_t MAX_VAGAS_LOTE_G15 = 4u;

/** Largura máxima de linhas concatenadas `M_total = sum_{b=0}^{B-1} T_b` no verify conjunto (`4 × 16 = 64`). */
inline constexpr uint32_t M_VERIFY_LOTE_MAX_G15 =
    MAX_VAGAS_LOTE_G15 * uint32_t(dimensoes_glimmer15::DF2_BLOCO_T);

/**
 * Descritor C-POD leve passado por valor aos kernels vetorizados de atenção híbrida e preparo QKV do verify conjunto
 * (`B = 2..4`, `M_total <= 64`), isolando estritamente posições e caches KV de cada vaga sem ternário de struct.
 *
 * @llmdoc `m_offset[0 .. n_vagas]` particiona `[0 .. M_total)` em faixas contíguas por vaga `b`:
 *   cada linha `r ∈ [m_offset[b], m_offset[b + 1])` possui `r_local = r - m_offset[b]`, posição absoluta
 *   `pos_base[b] + r_local`, anel `SWA-2048` `anel_local_bf16[b]` (`K` e `V`) e tabela `Global NoPE` `tabela_paginas[b]`.
 */
struct MapaLoteVerifyG15 {
    uint32_t n_vagas = 0u;
    uint32_t m_offset[MAX_VAGAS_LOTE_G15 + 1u] = {};
    uint32_t pos_base[MAX_VAGAS_LOTE_G15] = {};
    uint16_t* anel_local_bf16[MAX_VAGAS_LOTE_G15] = {};
    const int32_t* tabela_paginas[MAX_VAGAS_LOTE_G15] = {};
    uint32_t max_paginas_vaga[MAX_VAGAS_LOTE_G15] = {};
    uint8_t* pool_global_bytes = nullptr;
    FormatoKVGlobalGlimmer15 formato_global = FormatoKVGlobalGlimmer15::FP8_E4M3;
};

/**
 * Resolve em registradores escalares/vetoriais (`0 B` de scratch, zero indexação dinâmica de array local e zero ternário
 * de struct!) a posição absoluta `pos_abs` e a `VisaoKVHibridoG15Dev` correspondentes à linha concatenada `r`.
 *
 * @param mapa descritor do lote passado por valor
 * @param r linha concatenada `0 .. M_total - 1`
 * @param pos_abs_out recebe `pos_base[b] + (r - m_offset[b])`
 * @param kv_out recebe campo a campo a `VisaoKVHibridoG15Dev` isolada da vaga `b`
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc O `#pragma unroll` sobre `k = 1..3` emite `s_cselect`/`v_cndmask` puros sem alocar frame de pilha privada.
 */
__device__ __forceinline__ void resolver_vaga_verify_g15(
    const MapaLoteVerifyG15& mapa,
    uint32_t r,
    uint32_t& pos_abs_out,
    VisaoKVHibridoG15Dev& kv_out
) noexcept {
    uint32_t m_ini = mapa.m_offset[0];
    uint32_t p_base = mapa.pos_base[0];
    uint16_t* anel = mapa.anel_local_bf16[0];
    const int32_t* tab = mapa.tabela_paginas[0];
    uint32_t max_pags = mapa.max_paginas_vaga[0];

    #pragma unroll
    for (uint32_t k = 1u; k < MAX_VAGAS_LOTE_G15; ++k) {
        if (k < mapa.n_vagas && r >= mapa.m_offset[k]) {
            m_ini = mapa.m_offset[k];
            p_base = mapa.pos_base[k];
            anel = mapa.anel_local_bf16[k];
            tab = mapa.tabela_paginas[k];
            max_pags = mapa.max_paginas_vaga[k];
        }
    }
    pos_abs_out = p_base + (r - m_ini);
    kv_out.anel_local_bf16 = anel;
    kv_out.pool_global_bytes = mapa.pool_global_bytes;
    kv_out.tabela_paginas_vaga = tab;
    kv_out.max_paginas_vaga = max_pags;
    kv_out.formato_global = mapa.formato_global;
}

/**
 * Descritor C-POD leve passado por valor aos kernels `Full-D128` de atenção de prefill curto coalescido (`bloco_lote`,
 * `2 <= K <= 4`, `M_total <= 2048`), mapeando cada bloco de `BQ = 16` consultas para sua vaga isolada.
 *
 * @llmdoc `bloco_q_offset[0 .. n_vagas]` particiona os blocos `BQ = 16` das vagas com `tokens_vaga[b] > 16` (vagas com
 *   `tokens_vaga[b] <= 16` têm `bloco_q_offset[b + 1] == bloco_q_offset[b]` e rodam `glimmer15_atencao_gqa16_wmma_m16`
 *   sobre sua fatia `[m_ini[b], m_ini[b] + tokens_vaga[b])`, preservando `0 ULP` em `100%` dos comprimentos).
 */
struct MapaPrefillLoteG15 {
    uint32_t n_vagas = 0u;
    uint32_t bloco_q_offset[MAX_VAGAS_LOTE_G15 + 1u] = {};
    uint32_t m_ini[MAX_VAGAS_LOTE_G15] = {};
    uint32_t tokens_vaga[MAX_VAGAS_LOTE_G15] = {};
    uint32_t pos_inicial[MAX_VAGAS_LOTE_G15] = {};
    uint16_t* anel_local_bf16[MAX_VAGAS_LOTE_G15] = {};
    const int32_t* tabela_paginas[MAX_VAGAS_LOTE_G15] = {};
    uint32_t max_paginas_vaga[MAX_VAGAS_LOTE_G15] = {};
    uint8_t* pool_global_bytes = nullptr;
    FormatoKVGlobalGlimmer15 formato_global = FormatoKVGlobalGlimmer15::FP8_E4M3;
};

/**
 * Resolve em `3` comparações escalares desenroladas (`0 B/lane` de scratch, zero indexação dinâmica de array local) a
 * fatia de consultas `[m_ini, m_ini + tokens)`, o índice local `bx_local` do bloco `BQ = 16`, a posição base `pos_inicial`
 * e o cache KV híbrido isolado da vaga dona de `bx_global`.
 *
 * @param mapa descritor do prefill em lote passado por valor
 * @param bx_global índice global `blockIdx.x` em `[0, bloco_q_offset[n_vagas])`
 * @param bx_local_out recebe `bx_global - bloco_q_offset[b]`
 * @param num_blocos_q_out recebe `bloco_q_offset[b + 1] - bloco_q_offset[b]`
 * @param m_ini_out recebe o deslocamento inicial `m_ini[b]` da vaga nos buffers concatenados `[M_total, ...]`
 * @param tokens_out recebe `tokens_vaga[b]`
 * @param pos_inicial_out recebe `pos_inicial[b]`
 * @param kv_out recebe campo a campo a `VisaoKVHibridoG15Dev` isolada da vaga `b`
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Todos os registradores de `mapa` morrem imediatamente após ajustar os ponteiros base no prólogo do CTA.
 */
__device__ __forceinline__ void resolver_bloco_q_prefill_lote_g15(
    const MapaPrefillLoteG15& mapa,
    uint32_t bx_global,
    uint32_t& bx_local_out,
    uint32_t& num_blocos_q_out,
    uint32_t& m_ini_out,
    uint32_t& tokens_out,
    uint32_t& pos_inicial_out,
    VisaoKVHibridoG15Dev& kv_out
) noexcept {
    uint32_t bq_ini = mapa.bloco_q_offset[0];
    uint32_t bq_fim = mapa.bloco_q_offset[1];
    uint32_t m_ini = mapa.m_ini[0];
    uint32_t toks = mapa.tokens_vaga[0];
    uint32_t p_ini = mapa.pos_inicial[0];
    uint16_t* anel = mapa.anel_local_bf16[0];
    const int32_t* tab = mapa.tabela_paginas[0];
    uint32_t max_pags = mapa.max_paginas_vaga[0];

    #pragma unroll
    for (uint32_t k = 1u; k < MAX_VAGAS_LOTE_G15; ++k) {
        if (k < mapa.n_vagas && bx_global >= mapa.bloco_q_offset[k]) {
            bq_ini = mapa.bloco_q_offset[k];
            bq_fim = mapa.bloco_q_offset[k + 1u];
            m_ini = mapa.m_ini[k];
            toks = mapa.tokens_vaga[k];
            p_ini = mapa.pos_inicial[k];
            anel = mapa.anel_local_bf16[k];
            tab = mapa.tabela_paginas[k];
            max_pags = mapa.max_paginas_vaga[k];
        }
    }
    bx_local_out = bx_global - bq_ini;
    num_blocos_q_out = bq_fim - bq_ini;
    m_ini_out = m_ini;
    tokens_out = toks;
    pos_inicial_out = p_ini;
    kv_out.anel_local_bf16 = anel;
    kv_out.pool_global_bytes = mapa.pool_global_bytes;
    kv_out.tabela_paginas_vaga = tab;
    kv_out.max_paginas_vaga = max_pags;
    kv_out.formato_global = mapa.formato_global;
}

/**
 * Calcula o deslocamento linear em elementos (`128` por cabeça) dentro do anel local `[39, 4096, 2, 2, 128]`.
 *
 * @param idx_local índice denso da camada local (`0..38`)
 * @param slot_anel posição no anel circular (`0..4095`)
 * @param eh_v `0` para `K`, `1` para `V`
 * @param h_kv índice da cabeça KV (`0` ou `1`)
 * @return uint64_t deslocamento em elementos BF16
 * @throws Não lança (`noexcept`).
 * @llmdoc Alinhado a `128` elementos (`256 B`) para acessos vetorizados `uint4`.
 */
__host__ __device__ __forceinline__ uint64_t offset_anel_local_g15(
    uint32_t idx_local, uint32_t slot_anel, uint32_t eh_v, uint32_t h_kv) noexcept {
    constexpr uint64_t A = uint64_t(dimensoes_glimmer15::ANEL_SWA);
    constexpr uint64_t D = uint64_t(dimensoes_glimmer15::DIM_CABECA);
    return ((((uint64_t(idx_local) * A + uint64_t(slot_anel)) * 2ull + uint64_t(eh_v)) * 2ull + uint64_t(h_kv)) * D);
}

/**
 * Resolve diretamente sem desvios o ponteiro `BF16` de `(idx_local, slot_anel, eh_v, h_kv)` no anel local `SWA-2048`.
 *
 * @param kv visão device do cache KV híbrido
 * @param idx_local índice denso da camada local (`0..38`)
 * @param slot_anel posição no anel circular (`0..4095`)
 * @param eh_v `0` para `K`, `1` para `V`
 * @param h_kv índice da cabeça KV (`0` ou `1`)
 * @return uint16_t* ponteiro alinhado a `256 B` para os `128` elementos `BF16` da cabeça
 * @throws Não lança (`noexcept`).
 * @llmdoc Aritmética linear pura sem ramificação (`0` branch, `0` VGPRs extras).
 */
__host__ __device__ __forceinline__ uint16_t* ptr_anel_local_g15(
    const VisaoKVHibridoG15Dev& kv,
    uint32_t idx_local,
    uint32_t slot_anel,
    uint32_t eh_v,
    uint32_t h_kv
) noexcept {
    return kv.anel_local_bf16 + offset_anel_local_g15(idx_local, slot_anel, eh_v, h_kv);
}

/**
 * Calcula o deslocamento linear em elementos dentro do pool global `[P, 13, 16, 2, 2, 128]`.
 *
 * @param pag_fisica índice da página física no pool
 * @param idx_global índice denso da camada global (`0..12`)
 * @param off_na_pag deslocamento do token dentro da página (`0..15`)
 * @param eh_v `0` para `K`, `1` para `V`
 * @param h_kv índice da cabeça KV (`0` ou `1`)
 * @return uint64_t deslocamento em elementos (`uint8_t` em FP8 ou `uint16_t` em BF16)
 * @throws Não lança (`noexcept`).
 * @llmdoc Alinhado a `128` elementos (`>= 128 B`) para acessos vetorizados `uint4`.
 */
__host__ __device__ __forceinline__ uint64_t offset_pool_global_g15(
    uint32_t pag_fisica, uint32_t idx_global, uint32_t off_na_pag, uint32_t eh_v, uint32_t h_kv) noexcept {
    constexpr uint64_t G = uint64_t(dimensoes_glimmer15::CAMADAS_GLOBAIS);
    constexpr uint64_t PG = uint64_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);
    constexpr uint64_t D = uint64_t(dimensoes_glimmer15::DIM_CABECA);
    return (((((uint64_t(pag_fisica) * G + uint64_t(idx_global)) * PG + uint64_t(off_na_pag)) * 2ull + uint64_t(eh_v)) * 2ull +
             uint64_t(h_kv)) * D);
}

/**
 * Normaliza `Q` (`qk_norm` sem peso, `eps = 1e-5`, `* 3.87`) e `K` (`qk_norm` sem peso, `eps = 1e-5`), aplica `RoPE`
 * NeoX (`theta = 500.000`) apenas nas `39` camadas locais e grava `(K, V)` no cache híbrido da vaga.
 *
 * @param qkv_gate_in `[M, 8704]` BF16 buffer fundido `[q(4096) | gate(4096) | k(256) | v(256)]`
 * @param q_norm_out `[M, 4096]` BF16 `Q` normalizado, escalado por `3.87` e rotacionado (se local)
 * @param kv visão device do cache KV híbrido
 * @param tokens quantidade `M` de tokens deste passo/bloco
 * @param pos_inicial posição absoluta do token `t = 0` na sequência
 * @param eh_global verdadeiro nas 13 camadas globais (`NoPE` + pool paginado), falso nas 39 locais (`RoPE` + anel SWA)
 * @param idx_subtipo `0..12` se `eh_global`, ou `0..38` se local
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(34, tokens)` (`0..31` = 32 cabeças Q; `32..33` = 2 cabeças KV + gravação V), Block: `(64)` (`1` par
 *   NeoX `(i, i + 64)` por thread, `0 B/lane` spill).
 */
__global__ __launch_bounds__(64, 8)
inline void glimmer15_preparar_qkv_cache_m16(
    const uint16_t* __restrict__ qkv_gate_in,
    uint16_t* __restrict__ q_norm_out,
    VisaoKVHibridoG15Dev kv,
    uint32_t tokens,
    uint32_t pos_inicial,
    bool eh_global,
    uint32_t idx_subtipo
) {
    const uint32_t item = blockIdx.x;  // 0..31 = Q heads, 32..33 = KV heads 0..1
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;  // 0..63 (pares i e i+64 de head_dim=128)
    if (t >= tokens || item >= 34u) return;

    constexpr uint32_t STRIDE_IN = uint32_t(dimensoes_glimmer15::DIM_QKV_GATE);
    constexpr uint32_t OFF_K = uint32_t(dimensoes_glimmer15::DIM_Q + dimensoes_glimmer15::DIM_GATE);
    constexpr uint32_t OFF_V = OFF_K + uint32_t(dimensoes_glimmer15::DIM_KV);

    const uint16_t* base_tok = qkv_gate_in + uint64_t(t) * STRIDE_IN;
    const uint32_t pos_abs = pos_inicial + t;

    const bool eh_q = (item < 32u);
    const uint32_t h_idx = eh_q ? item : (item - 32u);
    const uint16_t* vetor_in = eh_q ? (base_tok + h_idx * 128u) : (base_tok + OFF_K + h_idx * 128u);

    const float x0 = bf16_para_f32_g15(vetor_in[tid]);
    const float x1 = bf16_para_f32_g15(vetor_in[tid + 64u]);
    float s2 = fmaf(x0, x0, x1 * x1);
    s2 = somar_onda32_g15(s2);

    __shared__ float lds_s2[2];
    if ((tid & 31u) == 0u) lds_s2[tid >> 5] = s2;
    __syncthreads();
    const float inv_rms = rsqrtf((lds_s2[0] + lds_s2[1]) * (1.0f / 128.0f) + dimensoes_glimmer15::RMS_NORM_EPS);
    const float ganho = eh_q ? (inv_rms * dimensoes_glimmer15::QK_SCALE_FACTOR) : inv_rms;

    float y0 = x0 * ganho;
    float y1 = x1 * ganho;

    // RoPE NeoX half-split aplicado apenas nas 39 camadas locais SWA-2048 (theta = 500000.0)
    if (!eh_global) {
        constexpr float LOG2_ROPE_THETA_LOCAL = 18.931568569324174f;
        const float inv_freq = exp2f(-float(2u * tid) * (LOG2_ROPE_THETA_LOCAL * (1.0f / 128.0f)));
        const float ang = float(pos_abs) * inv_freq;
        float s = 0.0f;
        float c = 0.0f;
        __sincosf(ang, &s, &c);
        const float r0 = fmaf(y0, c, -y1 * s);
        const float r1 = fmaf(y1, c,  y0 * s);
        y0 = r0;
        y1 = r1;
    }

    if (eh_q) {
        uint16_t* q_dst = q_norm_out + uint64_t(t) * uint64_t(dimensoes_glimmer15::DIM_Q) + h_idx * 128u;
        q_dst[tid]       = f32_para_bf16_g15(y0);
        q_dst[tid + 64u] = f32_para_bf16_g15(y1);
        return;
    }

    // Grava K (y0, y1) e V (copiado direto de OFF_V) no anel SWA-2048 ou no pool paginado global
    const uint16_t* v_in = base_tok + OFF_V + h_idx * 128u;
    const uint16_t v0_bf16 = v_in[tid];
    const uint16_t v1_bf16 = v_in[tid + 64u];

    if (!eh_global) {
        const uint32_t slot_anel = pos_abs % uint32_t(dimensoes_glimmer15::ANEL_SWA);
        uint16_t* k_dst = ptr_anel_local_g15(kv, idx_subtipo, slot_anel, 0u, h_idx);
        uint16_t* v_dst = ptr_anel_local_g15(kv, idx_subtipo, slot_anel, 1u, h_idx);
        k_dst[tid]       = f32_para_bf16_g15(y0);
        k_dst[tid + 64u] = f32_para_bf16_g15(y1);
        v_dst[tid]       = v0_bf16;
        v_dst[tid + 64u] = v1_bf16;
    } else {
        const uint32_t pag_log = pos_abs / uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);
        const uint32_t off_pag = pos_abs % uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);
        if (pag_log >= kv.max_paginas_vaga) return;
        const int32_t pag_fis = kv.tabela_paginas_vaga[pag_log];
        if (pag_fis < 0) return;
        const uint64_t off_k = offset_pool_global_g15(uint32_t(pag_fis), idx_subtipo, off_pag, 0u, h_idx);
        const uint64_t off_v = offset_pool_global_g15(uint32_t(pag_fis), idx_subtipo, off_pag, 1u, h_idx);
        if (kv.formato_global == FormatoKVGlobalGlimmer15::FP8_E4M3) {
            kv.pool_global_bytes[off_k + tid]       = f32_para_fp8_e4m3_g15(y0);
            kv.pool_global_bytes[off_k + tid + 64u] = f32_para_fp8_e4m3_g15(y1);
            kv.pool_global_bytes[off_v + tid]       = f32_para_fp8_e4m3_g15(bf16_para_f32_g15(v0_bf16));
            kv.pool_global_bytes[off_v + tid + 64u] = f32_para_fp8_e4m3_g15(bf16_para_f32_g15(v1_bf16));
        } else {
            auto* pool_bf16 = reinterpret_cast<uint16_t*>(kv.pool_global_bytes);
            pool_bf16[off_k + tid]       = f32_para_bf16_g15(y0);
            pool_bf16[off_k + tid + 64u] = f32_para_bf16_g15(y1);
            pool_bf16[off_v + tid]       = v0_bf16;
            pool_bf16[off_v + tid + 64u] = v1_bf16;
        }
    }
}

/**
 * Converte um byte `FP8 OCP E4M3FN` (`0x00..0xFF`) diretamente para os `16` bits de `BF16` com `0 ULP` e `0` desvios.
 *
 * @param b código de `8` bits em `FP8 E4M3FN`
 * @return uint16_t representação `BF16` bit a bit idêntica a `f32_para_bf16_g15(fp8_e4m3_para_f32_g15(uint8_t(b)))`
 * @throws Não lança (`noexcept`).
 * @llmdoc Todo valor finito de `FP8 E4M3FN` (`3` bits de mantissa, subnormais `m * 2^-9`) cabe sem arredondamento nos
 *   `7` bits de mantissa do `BF16`: normais (`8 <= a <= 126`) somam o viés `(a << 4) + 0x3C00u`, subnormais (`1..7`)
 *   usam a tabela de nibbles em registrador `0xBA986400u`, `a == 0` preserva `±0` e `a == 0x7Fu` produz `NaN` canônico `0x7FC0u`.
 */
__host__ __device__ __forceinline__ uint16_t fp8_e4m3_byte_para_bf16_bits_g15(uint32_t b) noexcept {
    const uint32_t s = (b & 0x80u) << 8;
    const uint32_t a = b & 0x7Fu;
    const uint32_t norm = (a << 4) + 0x3C00u;
    const uint32_t sub_nz = 0x3B00u + (((0xBA986400u >> ((a << 2) & 31u)) & 0xFu) << 5);
    const uint32_t mag = (a >= 8u) ? norm : ((a == 0u) ? 0u : sub_nz);
    return static_cast<uint16_t>((a == 0x7Fu) ? 0x7FC0u : (s | mag));
}

/**
 * Converte uma palavra `uint32_t` contendo `4` bytes `FP8 OCP E4M3FN` em duas palavras `uint32_t` (`2 × bf16x2`) sem desvios.
 *
 * @param pal pacote de `4` bytes `FP8 E4M3FN` little-endian
 * @param par01 recebe `bf16x2(byte0, byte1)`
 * @param par23 recebe `bf16x2(byte2, byte3)`
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Puramente ALU inteira branchless (`v_cndmask_b32`), `0` LUT em LDS e `0 ULP`.
 */
__host__ __device__ __forceinline__ void fp8x4_para_bf16x4_u32_g15(
    uint32_t pal,
    uint32_t& par01,
    uint32_t& par23
) noexcept {
    const uint16_t b0 = fp8_e4m3_byte_para_bf16_bits_g15(pal & 0xFFu);
    const uint16_t b1 = fp8_e4m3_byte_para_bf16_bits_g15((pal >> 8) & 0xFFu);
    const uint16_t b2 = fp8_e4m3_byte_para_bf16_bits_g15((pal >> 16) & 0xFFu);
    const uint16_t b3 = fp8_e4m3_byte_para_bf16_bits_g15(pal >> 24);
    par01 = empacotar_bf16x2_g15(b0, b1);
    par23 = empacotar_bf16x2_g15(b2, b3);
}

/**
 * Desempacota `16` elementos `FP8 OCP E4M3FN` (`1 × uint4` = `16 B`) em `16` elementos `BF16` (`2 × uint4` = `32 B`)
 * de forma vetorial, bitwise e 100% branchless em registradores.
 *
 * @param vf pacote alinhado de `16` bytes `FP8 E4M3FN`
 * @param out_lo recebe os primeiros `8` elementos `BF16` (`16 B`)
 * @param out_hi recebe os últimos `8` elementos `BF16` (`16 B`)
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Elimina todas as ramificações divergentes `exp == 0` / `man == 0` / `NaN` e arredondamentos RNE do laço quente de KV.
 */
__host__ __device__ __forceinline__ void desempacotar_fp8x16_para_bf16x16_g15(
    const uint4& vf,
    uint4& out_lo,
    uint4& out_hi
) noexcept {
    uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u, p5 = 0u, p6 = 0u, p7 = 0u;
    fp8x4_para_bf16x4_u32_g15(vf.x, p0, p1);
    fp8x4_para_bf16x4_u32_g15(vf.y, p2, p3);
    fp8x4_para_bf16x4_u32_g15(vf.z, p4, p5);
    fp8x4_para_bf16x4_u32_g15(vf.w, p6, p7);
    out_lo = make_uint4(p0, p1, p2, p3);
    out_hi = make_uint4(p4, p5, p6, p7);
}

/**
 * Mapeia bijetivamente o índice de bloco `bx ∈ [0, num_blocos)` em ordem zig-zag quasi-aleatória de Weyl (`φ`),
 * despachando primeiro as linhas pesadas `32k+` e alternando pares `(pesado, leve)` com discrepância `O(1/K)` sem
 * ressonância com contagens pares de WGPs/CUs (`8`, `12`, `16`, `20`, `40`).
 *
 * @param bx índice linear `blockIdx.x` (`0 .. num_blocos - 1`)
 * @param num_blocos total de blocos de consulta na dimensão `x`
 * @return uint32_t índice real do bloco de consulta `b_q ∈ [0, num_blocos)`
 * @throws Não lança (`noexcept`).
 * @llmdoc Bijeção exata para qualquer `num_blocos >= 1`; elimina a cauda ociosa dos WGPs finais em prefill triangular `32k+`.
 */
__host__ __device__ __forceinline__ uint32_t mapear_bloco_zigzag_g15(uint32_t bx, uint32_t num_blocos) noexcept {
    const uint32_t par = bx >> 1;
    if ((par * 2u + 1u) >= num_blocos) return par;
    const uint32_t bit_phi = (par * 2654435761u) >> 31;
    const uint32_t usar_cauda = ((bx & 1u) ^ 1u) ^ bit_phi;
    return usar_cauda ? (num_blocos - 1u - par) : par;
}

/**
 * Reconstrói um fragmento `v16bf16_g15` (`16` canais `BF16`) de `Q` combinando os `8` elementos da metade `metade == 0`
 * com os `8` elementos da metade `metade == 1` da mesma `wave32` via `v_permlanex16_b32` (`4` VGPRs por sub-bloco!).
 *
 * @param q_par `4` palavras `uint32_t` (`8` elementos `BF16`) pertencentes à metade atual da onda
 * @param metade `lane >> 4` (`0` ou `1`)
 * @return v16bf16_g15 operando `A` completo (`16` elementos `BF16`) pronto para `wmma_f32_16x16x16_bf16_w32`
 * @throws Não lança (`noexcept`).
 * @llmdoc Compartilhado entre `glimmer15_atencao_gqa16_wmma_m16` (`Q` `100%` em `16` VGPRs, `0 B` de LDS!) e
 *   `glimmer15_atencao_gqa16_wmma_d128_esp` (`Full-D128`, `Q` `100%` em `32` VGPRs, `0 B` de LDS!).
 */
__device__ __forceinline__ v16bf16_g15 permutar_q16_metade_g15(
    const uint32_t (&q_par)[4],
    uint32_t metade
) noexcept {
    uint32_t u[8];
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t meu = q_par[w];
        const uint32_t outro = __builtin_amdgcn_permlanex16(
            meu, meu, 0x76543210u, 0xfedcba98u, false, false);
        u[w]     = (metade == 0u) ? meu : outro;
        u[w + 4] = (metade == 0u) ? outro : meu;
    }
    return __builtin_bit_cast(v16bf16_g15, u);
}

/**
 * Calcula o índice físico bijetivo (`0..7`) do pacote `uint2` (`4` elementos `BF16` = `8 B`) na linha `d` de
 * `lds_vt_u2[128][8]`, garantindo `0` conflitos de banco tanto na escrita transposta (`ds_write_b64`) quanto na
 * leitura por coluna do WMMA (`ds_read_b64`).
 *
 * @param d canal da dimensão da cabeça (`0..127`)
 * @param p4_log pacote lógico de `4` posições KV (`0..7`, cobrindo os `32` tokens do ladrilho `BKV = 32`)
 * @return uint32_t índice físico `0..7` em `lds_vt_u2[d]`
 * @throws Não lança (`noexcept`).
 * @llmdoc Cada par de linhas `lds_vt_u2[2k .. 2k+1]` tem `16 × 8 B = 128 B` (`32` bancos exatos); `((d & 1) * 16) + 2 * p4_fis`
 *   varre os `32` bancos distintos em `1` ciclo tanto para `d = base16 + lane16` (WMMA) quanto para cada meia-onda de escrita.
 */
__device__ __forceinline__ uint32_t swizzle_vt_32_g15(uint32_t d, uint32_t p4_log) noexcept {
    return p4_log ^ ((d >> 1) & 7u) ^ ((d >> 4) & 7u);
}

/**
 * Transpõe em registradores (`v_permlane16_b32` / `v_perm_b32` / `v_permlanex16_b32`) um meio-ladrilho `[16, 128]` de `V`
 * já pré-carregado nas `128` threads (`4` ondas) e grava em `lds_vt_u2[128][8]` (`V^T[128, 32]`) com `0` conflitos de banco.
 *
 * @param out0 primeiros `8` elementos `BF16` da linha `passo * 16 + (tid >> 3)` e coluna `(tid & 7) * 16`
 * @param out1 últimos `8` elementos `BF16` da mesma fatia de `16` canais
 * @param lds_vt_u2 buffer LDS destino `[128][8]` `uint2` (`8.192 B`)
 * @param tid índice da thread no CTA (`0..127`)
 * @param passo metade de linhas KV dentro de `BKV = 32` (`0` -> `0..15`, `1` -> `16..31`)
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Elimina `100%` de leituras escalares `ds_load_u16` em `P @ V` mantendo `vt` em apenas `8.192 B` de LDS.
 */
__device__ __forceinline__ void transpor_gravar_vt_16x128_bloco4_g15(
    const uint4& out0,
    const uint4& out1,
    uint2 (&lds_vt_u2)[128][8],
    uint32_t tid,
    uint32_t passo
) noexcept {
    const uint32_t onda = tid >> 5;            // 0..3
    const uint32_t lane = tid & 31u;           // 0..31
    const uint32_t sub_r = lane >> 3;          // 0..3
    const uint32_t c_grp = lane & 7u;          // 0..7
    const bool r_impar = (sub_r & 1u) != 0u;
    const bool r_alto = (sub_r >= 2u);
    const uint32_t w[8] = {out0.x, out0.y, out0.z, out0.w, out1.x, out1.y, out1.z, out1.w};
    const uint32_t p4_log = passo * 4u + onda;

    #pragma unroll
    for (uint32_t blk4 = 0u; blk4 < 4u; ++blk4) {
        const uint32_t h0 = w[2u * blk4 + 0u];
        const uint32_t h1 = w[2u * blk4 + 1u];
        const uint32_t p0 = __builtin_amdgcn_permlane16(h0, h0, 0xfedcba98u, 0x76543210u, false, false);
        const uint32_t p1 = __builtin_amdgcn_permlane16(h1, h1, 0xfedcba98u, 0x76543210u, false, false);
        const uint32_t a0 = r_impar
            ? __builtin_amdgcn_perm(h0, p0, 0x07060302u)
            : __builtin_amdgcn_perm(p0, h0, 0x05040100u);
        const uint32_t a1 = r_impar
            ? __builtin_amdgcn_perm(h1, p1, 0x07060302u)
            : __builtin_amdgcn_perm(p1, h1, 0x05040100u);
        const uint32_t env = r_alto ? a0 : a1;
        const uint32_t rec = __builtin_amdgcn_permlanex16(env, env, 0x76543210u, 0xfedcba98u, false, false);
        const uint32_t lo_r01 = r_alto ? rec : a0;
        const uint32_t hi_r23 = r_alto ? a1 : rec;
        const uint32_t col_out = c_grp * 16u + blk4 * 4u + sub_r;
        lds_vt_u2[col_out][swizzle_vt_32_g15(col_out, p4_log)] = make_uint2(lo_r01, hi_r23);
    }
}

/**
 * Layout LDS enxuto (`13.248 B <= 16.384 B`, `4` CTAs/CU = `8` CTAs/WGP = `32` ondas/WGP!) de
 * `glimmer15_atencao_gqa16_wmma_m16` (`BKV = 32`), alinhado a `16 B` e com `V^T` swizzled sem conflitos de banco.
 *
 * @llmdoc `Q[16, 128]` reside inteiramente em `16` VGPRs por lane (`Split-D64` + `permutar_q16_metade_g15`, `0 B` de LDS);
 *   `kv.k` (`K[32, 136]`) é disjunto de `kv.vt` (`V^T[128, 32]` em `uint2[128][8]`), e `sp.s_hi` é separado de `sp.p`
 *   pelas barreiras LDS do online-softmax.
 */
struct alignas(16) LDSAtencaoM16G15 {
    union alignas(16) {
        alignas(16) uint16_t k[32][136];
        alignas(16) uint2 vt[128][8];
    } kv;
    alignas(16) float s[16][36];
    union alignas(16) {
        float s_hi[2][8][32];
        alignas(16) uint16_t p[16][40];
    } sp;
    float m[16];
    float l[16];
    float reescala[16];
};
static_assert(sizeof(LDSAtencaoM16G15) <= 16384u,
              "LDSAtencaoM16G15 must stay <= 16 KiB for 4 CTAs/CU (32 waves/WGP) occupancy");

/**
 * Atenção FlashAttention-2 Gated `GQA 16:1` em WMMA `16×16×16` (`100%` de preenchimento do ladrilho WMMA mesmo em `M = 1`!).
 *
 * @param q_norm `[M, 4096]` BF16 consultas já normalizadas (`* 3.87`) e rotacionadas (se local)
 * @param qkv_gate_in `[M, 8704]` BF16 usado para ler `gate_proj` em `[4096 .. 8192)` no epílogo fundido (`nullptr`
 *   grava `attn_out = acc_o * inv_l` puro sem aplicar `sigmoid(gate)`)
 * @param kv visão device do cache KV híbrido
 * @param attn_gated_out `[M, 4096]` BF16 saída `attn_out * sigmoid(gate)` (ou `attn_out` puro se `qkv_gate_in == nullptr`)
 * @param tokens quantidade `M` de tokens
 * @param pos_inicial posição absoluta do primeiro token `t = 0`
 * @param eh_global verdadeiro nas 13 camadas globais (varre `[0 .. pos_q]`), falso nas 39 locais (varre janela `2048`)
 * @param idx_subtipo `0..12` se `eh_global`, `0..38` se local
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(2, tokens)` (`blockIdx.x = h_kv ∈ {0, 1}`, `blockIdx.y = t ∈ [0, M)`), Block: `(128)` (`4` ondas
 *   `wave32`), passo `BKV = 32` chaves/iteração (`13.248 B <= 16.384 B` LDS/CTA -> `4` CTAs/CU = `32` ondas/WGP, `4×`
 *   mais ocupação que `BKV = 64`). Mantém `Q` em `16` VGPRs (`Split-D64`), pré-carrega `V` (`ptr_k + 256`) em
 *   registradores durante `Q @ K^T` + online-softmax, transpõe `V^T` swizzled com `0` conflitos de banco e preserva
 *   paridade exata `0 ULP` entre `M = 1` e `M = 2..16` com **`0 B/lane` de spill** em `gfx1150`, `gfx1151` e `gfx1152`.
 */
__global__ __launch_bounds__(128, 8)
inline void glimmer15_atencao_gqa16_wmma_m16(
    const uint16_t* __restrict__ q_norm,
    const uint16_t* __restrict__ qkv_gate_in,
    VisaoKVHibridoG15Dev kv,
    uint16_t* __restrict__ attn_gated_out,
    uint32_t tokens,
    uint32_t pos_inicial,
    bool eh_global,
    uint32_t idx_subtipo
) {
    const uint32_t h_kv = blockIdx.x;  // 0 ou 1
    const uint32_t t = blockIdx.y;     // 0 .. tokens-1
    if (h_kv >= 2u || t >= tokens) return;

    const uint32_t tid = threadIdx.x;       // 0..127
    const uint32_t onda = tid >> 5;         // 0..3
    const uint32_t kv_meia = onda & 1u;     // 0 (K[0..15]) ou 1 (K[16..31])
    const uint32_t d_meia = onda >> 1;      // 0 (D[0..63]) ou 1 (D[64..127])
    const uint32_t lane = tid & 31u;        // 0..31
    const uint32_t lane16 = lane & 15u;     // 0..15
    const uint32_t metade = lane >> 4;      // 0..1
    const uint32_t r_sub = tid >> 3;        // 0..15
    const uint32_t c0 = (tid & 7u) * 16u;   // 0, 16, ..., 112

    const uint32_t pos_q = pos_inicial + t;
    const uint32_t kv_ini = (!eh_global && pos_q >= uint32_t(dimensoes_glimmer15::JANELA_SWA))
        ? (pos_q + 1u - uint32_t(dimensoes_glimmer15::JANELA_SWA))
        : 0u;
    const uint32_t kv_fim = pos_q + 1u;  // exclusivo
    const bool kv_eh_fp8 = eh_global && (kv.formato_global == FormatoKVGlobalGlimmer15::FP8_E4M3);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    __shared__ LDSAtencaoM16G15 lds;

    // Carrega Q[16, d_meia*64 .. +63] diretamente em 16 VGPRs por lane (0 B de LDS e 0 ds_read de Q no laço KV!)
    uint32_t q_par[4][4];
    {
        const uint16_t* q_row = q_norm + uint64_t(t) * uint64_t(dimensoes_glimmer15::DIM_Q) +
                                (h_kv * 16u + lane16) * 128u + d_meia * 64u + metade * 8u;
        #pragma unroll
        for (uint32_t sb = 0u; sb < 4u; ++sb) {
            const uint4 vq = *reinterpret_cast<const uint4*>(q_row + sb * 16u);
            q_par[sb][0] = vq.x;
            q_par[sb][1] = vq.y;
            q_par[sb][2] = vq.z;
            q_par[sb][3] = vq.w;
        }
    }
    if (tid < 16u) {
        lds.m[tid] = -INFINITY;
        lds.l[tid] = 0.0f;
    }
    barreira_lds_g15();

    // Cada onda acumula 2 subtiles 16x16 de O[16, 128]: col_d0 = onda*32, col_d1 = onda*32 + 16
    v8f32_g15 acc_o0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32_g15 acc_o1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t s0 = kv_ini; s0 < kv_fim; s0 += 32u) {
        const bool tile_interior = (s0 + 32u <= kv_fim);

        // 1) Resolve os 2 ponteiros de linha uma única vez, carrega K_tile[32, 128] em lds.kv.k e pré-carrega V (ptr + 256)
        const uint8_t* ptr_v_fp8[2] = {nullptr, nullptr};
        const uint16_t* ptr_v_bf16[2] = {nullptr, nullptr};
        #pragma unroll
        for (uint32_t passo = 0u; passo < 2u; ++passo) {
            const uint32_t r = passo * 16u + r_sub;
            const uint32_t pos_kv = s0 + r;
            uint4 out0 = zero4;
            uint4 out1 = zero4;
            if (pos_kv < kv_fim) {
                if (!eh_global) {
                    const uint32_t slot = pos_kv & (uint32_t(dimensoes_glimmer15::ANEL_SWA) - 1u);
                    const uint16_t* src_k = ptr_anel_local_g15(kv, idx_subtipo, slot, 0u, h_kv) + c0;
                    out0 = *reinterpret_cast<const uint4*>(src_k);
                    out1 = *reinterpret_cast<const uint4*>(src_k + 8u);
                    ptr_v_bf16[passo] = src_k + 256u;
                } else {
                    const uint32_t pag_log = pos_kv / uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);
                    const uint32_t off_pag = pos_kv % uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);
                    const int32_t pag_fis = (pag_log < kv.max_paginas_vaga) ? kv.tabela_paginas_vaga[pag_log] : -1;
                    if (pag_fis >= 0) {
                        const uint64_t off = offset_pool_global_g15(uint32_t(pag_fis), idx_subtipo, off_pag, 0u, h_kv) + c0;
                        if (kv_eh_fp8) {
                            const uint8_t* src_k8 = kv.pool_global_bytes + off;
                            desempacotar_fp8x16_para_bf16x16_g15(*reinterpret_cast<const uint4*>(src_k8), out0, out1);
                            ptr_v_fp8[passo] = src_k8 + 256u;
                        } else {
                            const uint16_t* src_k16 = reinterpret_cast<const uint16_t*>(kv.pool_global_bytes) + off;
                            out0 = *reinterpret_cast<const uint4*>(src_k16);
                            out1 = *reinterpret_cast<const uint4*>(src_k16 + 8u);
                            ptr_v_bf16[passo] = src_k16 + 256u;
                        }
                    }
                }
            }
            uint16_t* dst_k = &lds.kv.k[r][c0];
            *reinterpret_cast<uint4*>(dst_k)      = out0;
            *reinterpret_cast<uint4*>(dst_k + 8u) = out1;
        }
        barreira_lds_g15();

        uint4 v_pf0[2] = {zero4, zero4};
        uint4 v_pf1[2] = {zero4, zero4};
        if (kv_eh_fp8) {
            if (ptr_v_fp8[0] != nullptr) v_pf0[0] = *reinterpret_cast<const uint4*>(ptr_v_fp8[0]);
            if (ptr_v_fp8[1] != nullptr) v_pf0[1] = *reinterpret_cast<const uint4*>(ptr_v_fp8[1]);
        } else {
            if (ptr_v_bf16[0] != nullptr) {
                v_pf0[0] = *reinterpret_cast<const uint4*>(ptr_v_bf16[0]);
                v_pf1[0] = *reinterpret_cast<const uint4*>(ptr_v_bf16[0] + 8u);
            }
            if (ptr_v_bf16[1] != nullptr) {
                v_pf0[1] = *reinterpret_cast<const uint4*>(ptr_v_bf16[1]);
                v_pf1[1] = *reinterpret_cast<const uint4*>(ptr_v_bf16[1] + 8u);
            }
        }

        // 2) Split-D64 cooperativo nas 4 ondas: 4 WMMAs/onda para S[16, 32] = Q[16, 128] @ K_tile[32, 128]^T
        v8f32_g15 acc_s = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        {
            const uint32_t kv_onda = kv_meia * 16u;
            const uint32_t d_base = d_meia * 64u;
            #pragma unroll
            for (uint32_t sb = 0u; sb < 4u; ++sb) {
                const uint32_t k0 = d_base + sb * 16u;
                const v16bf16_g15 fa = permutar_q16_metade_g15(q_par[sb], metade);
                const uint4 kb[2] = {
                    *reinterpret_cast<const uint4*>(&lds.kv.k[kv_onda + lane16][k0]),
                    *reinterpret_cast<const uint4*>(&lds.kv.k[kv_onda + lane16][k0 + 8u]),
                };
                const auto fb = __builtin_bit_cast(v16bf16_g15, kb);
                acc_s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa, fb, acc_s);
            }
            if (d_meia != 0u) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    lds.sp.s_hi[kv_meia][i][lane] = acc_s[i];
                }
            }
        }
        barreira_lds_g15();

        if (d_meia == 0u) {
            const uint32_t kv_col = kv_meia * 16u + lane16;
            if (tile_interior) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t q_row = uint32_t(2 * i) + metade;
                    lds.s[q_row][kv_col] =
                        (acc_s[i] + lds.sp.s_hi[kv_meia][i][lane]) * dimensoes_glimmer15::ESCALA_ATENCAO;
                }
            } else {
                const bool valido = (s0 + kv_col) < kv_fim;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t q_row = uint32_t(2 * i) + metade;
                    lds.s[q_row][kv_col] = valido
                        ? ((acc_s[i] + lds.sp.s_hi[kv_meia][i][lane]) * dimensoes_glimmer15::ESCALA_ATENCAO)
                        : -INFINITY;
                }
            }
        }
        barreira_lds_g15();

        // 3) Online-softmax paralelo nas 128 threads (8 lanes/cabeça, 4 colunas/lane) + escrita transposta de V^T
        {
            const uint32_t q = tid >> 3;           // 0..15
            const uint32_t sub = tid & 7u;         // 0..7
            const uint32_t c_base = sub * 4u;      // 0, 4, ..., 28 (alinhado a 16 B em lds.s e 8 B em lds.sp.p)
            const float m_ant = lds.m[q];

            const float4 sv = *reinterpret_cast<const float4*>(&lds.s[q][c_base]);
            const float sc[4] = {sv.x, sv.y, sv.z, sv.w};
            float m_sub = m_ant;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (sc[j] > m_sub) m_sub = sc[j];
            }
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                const float outro = __shfl_xor(m_sub, off, 32);
                if (outro > m_sub) m_sub = outro;
            }
            const float m_novo = m_sub;
            const float reesc = (m_ant == -INFINITY) ? 0.0f : expf(m_ant - m_novo);

            float l_parcial = 0.0f;
            uint16_t p_loc[4];
            if (tile_interior) {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const float p = expf(sc[j] - m_novo);
                    l_parcial += p;
                    p_loc[j] = f32_para_bf16_g15(p);
                }
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const float p = (sc[j] == -INFINITY) ? 0.0f : expf(sc[j] - m_novo);
                    l_parcial += p;
                    p_loc[j] = f32_para_bf16_g15(p);
                }
            }
            *reinterpret_cast<uint2*>(&lds.sp.p[q][c_base]) = make_uint2(
                empacotar_bf16x2_g15(p_loc[0], p_loc[1]),
                empacotar_bf16x2_g15(p_loc[2], p_loc[3]));
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                l_parcial += __shfl_xor(l_parcial, off, 32);
            }
            if (sub == 0u) {
                lds.m[q] = m_novo;
                lds.l[q] = lds.l[q] * reesc + l_parcial;
                lds.reescala[q] = reesc;
            }
        }

        // 4) Desempacota (se FP8) e grava V_tile^T[128, 32] pré-carregado em lds.kv.vt com 0 conflitos de banco
        #pragma unroll
        for (uint32_t passo = 0u; passo < 2u; ++passo) {
            uint4 vb0 = v_pf0[passo];
            uint4 vb1 = v_pf1[passo];
            if (kv_eh_fp8) {
                desempacotar_fp8x16_para_bf16x16_g15(vb0, vb0, vb1);
            }
            transpor_gravar_vt_16x128_bloco4_g15(vb0, vb1, lds.kv.vt, tid, passo);
        }
        barreira_lds_g15();

        // 5) Re-escala acumuladores O uma vez e acumula os 2 subtiles P[16, 32] @ V[32, 32_da_onda] sem bank conflicts
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float r_q = lds.reescala[uint32_t(2 * i) + metade];
            acc_o0[i] *= r_q;
            acc_o1[i] *= r_q;
        }
        const uint32_t col_d0 = onda * 32u + lane16;
        const uint32_t col_d1 = onda * 32u + 16u + lane16;
        #pragma unroll
        for (uint32_t sub_kv = 0u; sub_kv < 2u; ++sub_kv) {
            const uint32_t kv_base = sub_kv * 16u;
            const uint32_t p4_base = sub_kv * 4u;
            const uint4 pa[2] = {
                *reinterpret_cast<const uint4*>(&lds.sp.p[lane16][kv_base]),
                *reinterpret_cast<const uint4*>(&lds.sp.p[lane16][kv_base + 8u]),
            };
            const uint2 v0_u2[4] = {
                lds.kv.vt[col_d0][swizzle_vt_32_g15(col_d0, p4_base + 0u)],
                lds.kv.vt[col_d0][swizzle_vt_32_g15(col_d0, p4_base + 1u)],
                lds.kv.vt[col_d0][swizzle_vt_32_g15(col_d0, p4_base + 2u)],
                lds.kv.vt[col_d0][swizzle_vt_32_g15(col_d0, p4_base + 3u)],
            };
            const uint2 v1_u2[4] = {
                lds.kv.vt[col_d1][swizzle_vt_32_g15(col_d1, p4_base + 0u)],
                lds.kv.vt[col_d1][swizzle_vt_32_g15(col_d1, p4_base + 1u)],
                lds.kv.vt[col_d1][swizzle_vt_32_g15(col_d1, p4_base + 2u)],
                lds.kv.vt[col_d1][swizzle_vt_32_g15(col_d1, p4_base + 3u)],
            };
            const auto fp  = __builtin_bit_cast(v16bf16_g15, pa);
            const auto fv0 = __builtin_bit_cast(v16bf16_g15, v0_u2);
            const auto fv1 = __builtin_bit_cast(v16bf16_g15, v1_u2);
            acc_o0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fp, fv0, acc_o0);
            acc_o1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fp, fv1, acc_o1);
        }
        barreira_lds_g15();
    }

    // 5) Epílogo: normaliza por lds.l[q16] e aplica porta sigmoid(gate_proj) quando qkv_gate_in != nullptr
    uint16_t* out_tok = attn_gated_out + uint64_t(t) * uint64_t(dimensoes_glimmer15::DIM_Q) + h_kv * 16u * 128u;

    const uint32_t d0 = onda * 32u + lane16;
    const uint32_t d1 = onda * 32u + 16u + lane16;
    if (qkv_gate_in != nullptr) {
        const uint16_t* gate_tok = qkv_gate_in + uint64_t(t) * uint64_t(dimensoes_glimmer15::DIM_QKV_GATE) +
                                   uint64_t(dimensoes_glimmer15::DIM_Q) + h_kv * 16u * 128u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q16 = uint32_t(2 * i) + metade;
            const float inv_l = (lds.l[q16] > 0.0f) ? (1.0f / lds.l[q16]) : 0.0f;

            const float g0 = bf16_para_f32_g15(gate_tok[q16 * 128u + d0]);
            const float g1 = bf16_para_f32_g15(gate_tok[q16 * 128u + d1]);
            const float sig0 = 1.0f / (1.0f + expf(-g0));
            const float sig1 = 1.0f / (1.0f + expf(-g1));

            out_tok[q16 * 128u + d0] = f32_para_bf16_g15((acc_o0[i] * inv_l) * sig0);
            out_tok[q16 * 128u + d1] = f32_para_bf16_g15((acc_o1[i] * inv_l) * sig1);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q16 = uint32_t(2 * i) + metade;
            const float inv_l = (lds.l[q16] > 0.0f) ? (1.0f / lds.l[q16]) : 0.0f;
            out_tok[q16 * 128u + d0] = f32_para_bf16_g15(acc_o0[i] * inv_l);
            out_tok[q16 * 128u + d1] = f32_para_bf16_g15(acc_o1[i] * inv_l);
        }
    }
}

/**
 * Barreira de grupo de trabalho restrita exclusivamente ao espaço de memória `local` (LDS), permitindo que cargas
 * globais de pré-busca (`V[k0]` e `K[k0 + 32]` em registradores privados) permaneçam em voo sem esperar `vmcnt(0)`.
 *
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Delega diretamente a `barreira_lds_g15()` (`auxiliares_g15.h`).
 */
__device__ __forceinline__ void sincronizar_lds_g15() noexcept {
    barreira_lds_g15();
}

/**
 * Resolve uma única vez por ladrilho `k0` o ponteiro global `FP8 E4M3FN` de `K[k0 + r, c0 .. c0 + 15]` no pool paginado
 * (`V[k0 + r, c0 .. c0 + 15]` reside sempre no deslocamento constante `ptr_k + 256 B` dentro da mesma página física).
 *
 * @param kv visão device do cache KV híbrido global em `FP8_E4M3`
 * @param tid índice da thread no CTA (`0..255`)
 * @param k0 posição inicial do ladrilho de `32` tokens KV
 * @param k_fim_cta limite exclusivo de posições válidas do CTA
 * @param idx_subtipo índice denso da camada global (`0..12`)
 * @param h_kv cabeça KV (`0` ou `1`)
 * @return const uint8_t* ponteiro alinhado a `16 B` para `K` (`nullptr` fora de faixa)
 * @throws Não lança (`noexcept`).
 * @llmdoc Elimina `50%` das consultas globais à tabela de páginas e da aritmética de `64` bits no laço quente `32k+`.
 */
__device__ __forceinline__ const uint8_t* resolver_ptr_k_fp8_global_g15(
    const VisaoKVHibridoG15Dev& kv,
    uint32_t tid,
    uint32_t k0,
    uint32_t k_fim_cta,
    uint32_t idx_subtipo,
    uint32_t h_kv
) noexcept {
    const uint32_t r = tid >> 3;
    const uint32_t c0 = (tid & 7u) * 16u;
    const uint32_t pos_kv = k0 + r;
    if (pos_kv < k_fim_cta) {
        const uint32_t pag_log = pos_kv / uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);
        const uint32_t off_pag = pos_kv % uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);
        const int32_t pag_fis = (pag_log < kv.max_paginas_vaga) ? kv.tabela_paginas_vaga[pag_log] : -1;
        if (pag_fis >= 0) {
            return kv.pool_global_bytes + offset_pool_global_g15(uint32_t(pag_fis), idx_subtipo, off_pag, 0u, h_kv) + c0;
        }
    }
    return nullptr;
}

/**
 * Resolve uma única vez por ladrilho `k0` o ponteiro `BF16` de `K[k0 + r, c0 .. c0 + 15]` no anel local `SWA-2048`
 * (`!EH_GLOBAL`) ou no pool paginado global `BF16` (`EH_GLOBAL`), onde `V` reside sempre em `ptr_k + 256` elementos.
 *
 * @tparam EH_GLOBAL verdadeiro para pool global paginado `BF16`, falso para anel circular local `SWA-2048`
 * @param kv visão device do cache KV híbrido
 * @param tid índice da thread no CTA (`0..255`)
 * @param k0 posição inicial do ladrilho de `32` tokens KV
 * @param k_fim_cta limite exclusivo de posições válidas do CTA
 * @param idx_subtipo índice denso da subcamada
 * @param h_kv cabeça KV (`0` ou `1`)
 * @return const uint16_t* ponteiro alinhado a `16 B` para `K` (`nullptr` fora de faixa)
 * @throws Não lança (`noexcept`).
 * @llmdoc Permite reutilizar `ptr_k + 256` na pré-carga de `V[k0]` sem recalcular slot/página.
 */
template <bool EH_GLOBAL>
__device__ __forceinline__ const uint16_t* resolver_ptr_k_bf16_g15(
    const VisaoKVHibridoG15Dev& kv,
    uint32_t tid,
    uint32_t k0,
    uint32_t k_fim_cta,
    uint32_t idx_subtipo,
    uint32_t h_kv
) noexcept {
    const uint32_t r = tid >> 3;
    const uint32_t c0 = (tid & 7u) * 16u;
    const uint32_t pos_kv = k0 + r;
    if (pos_kv < k_fim_cta) {
        if constexpr (!EH_GLOBAL) {
            const uint32_t slot = pos_kv & (uint32_t(dimensoes_glimmer15::ANEL_SWA) - 1u);
            return ptr_anel_local_g15(kv, idx_subtipo, slot, 0u, h_kv) + c0;
        } else {
            const uint32_t pag_log = pos_kv / uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);
            const uint32_t off_pag = pos_kv % uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);
            const int32_t pag_fis = (pag_log < kv.max_paginas_vaga) ? kv.tabela_paginas_vaga[pag_log] : -1;
            if (pag_fis >= 0) {
                return reinterpret_cast<const uint16_t*>(kv.pool_global_bytes) +
                       offset_pool_global_g15(uint32_t(pag_fis), idx_subtipo, off_pag, 0u, h_kv) + c0;
            }
        }
    }
    return nullptr;
}

/**
 * Desempacota o `uint4` `FP8 E4M3FN` pré-carregado para `BF16` branchless em duas metades `ds_write_b128` e grava em
 * `lds_kv[32][128]` com swizzle XOR de `16` colunas (`c16_phys = (tid & 7u) ^ (r & 7u)`), reduzindo pela metade o pico
 * de VGPRs temporários e garantindo `0` conflitos de banco em LDS.
 *
 * @param pf pacote `uint4` (`16` bytes `FP8 E4M3FN`) pré-carregado em registradores
 * @param lds_kv buffer LDS `[32][128]` BF16 (`8.192 B`)
 * @param tid índice da thread no CTA (`0..255`)
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Mantém o pico de registradores do kernel `<= 91` VGPRs (`16` ondas/SIMD em `gfx1151`, `10` em `gfx1150`/`1152`).
 */
__device__ __forceinline__ void gravar_kv_32x128_fp8_lds_swizzle_g15(
    const uint4& pf,
    uint16_t (&lds_kv)[32][128],
    uint32_t tid
) noexcept {
    const uint32_t r = tid >> 3;
    const uint32_t c16_phys = (tid & 7u) ^ (r & 7u);
    uint16_t* dst = &lds_kv[r][c16_phys * 16u];
    {
        uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
        fp8x4_para_bf16x4_u32_g15(pf.x, p0, p1);
        fp8x4_para_bf16x4_u32_g15(pf.y, p2, p3);
        *reinterpret_cast<uint4*>(dst) = make_uint4(p0, p1, p2, p3);
    }
    __asm__ volatile("" ::: "memory");
    {
        uint32_t p4 = 0u, p5 = 0u, p6 = 0u, p7 = 0u;
        fp8x4_para_bf16x4_u32_g15(pf.z, p4, p5);
        fp8x4_para_bf16x4_u32_g15(pf.w, p6, p7);
        *reinterpret_cast<uint4*>(dst + 8u) = make_uint4(p4, p5, p6, p7);
    }
}

/**
 * Grava um par `(out0, out1)` de `16` elementos `BF16` pré-carregados em `lds_kv[32][128]` com swizzle XOR sem conflitos.
 *
 * @param out0 primeiros `8` elementos `BF16`
 * @param out1 últimos `8` elementos `BF16`
 * @param lds_kv buffer LDS `[32][128]` BF16 (`8.192 B`)
 * @param tid índice da thread no CTA (`0..255`)
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Emite `2 × ds_write_b128` alinhados a `16 B` com `c16_phys = (tid & 7u) ^ (r & 7u)`.
 */
__device__ __forceinline__ void gravar_kv_32x128_bf16_lds_swizzle_g15(
    const uint4& out0,
    const uint4& out1,
    uint16_t (&lds_kv)[32][128],
    uint32_t tid
) noexcept {
    const uint32_t r = tid >> 3;
    const uint32_t c16_phys = (tid & 7u) ^ (r & 7u);
    uint16_t* dst = &lds_kv[r][c16_phys * 16u];
    *reinterpret_cast<uint4*>(dst)      = out0;
    *reinterpret_cast<uint4*>(dst + 8u) = out1;
}

/**
 * Transpõe em registradores via `v_permlane16_b32` + `v_permlanex16_b32` (`0` LGKM) `4 × 16` elementos `BF16` de `V`
 * pertencentes a `4` linhas consecutivas `r = onda * 4 + (lane >> 3)` e grava `4 × ds_write_b64` sem conflito de bancos
 * em `lds_vt[128][40]` (`stride = 80 B = 20` dwords, `0` conflitos de banco em `ds_read_b128` durante `P @ V`).
 *
 * @param w pares `uint32_t[8]` (`16` canais `BF16`) da linha `r = tid >> 3` e grupo `c_grp = tid & 7`
 * @param lds_vt buffer LDS transposto `[128][40]` BF16 (`10.240 B`)
 * @param tid índice da thread no CTA (`0..255`)
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Converte `64` leituras escalares `ds_load_u16` por onda em `P @ V` em leituras vetoriais `ds_read_b128` puras.
 */
__device__ __forceinline__ void gravar_vt_128x32_pares_lds_g15(
    const uint32_t (&w)[8],
    uint16_t (&lds_vt)[128][40],
    uint32_t tid
) noexcept {
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t sub_r = lane >> 3;   // 0..3
    const uint32_t c_grp = lane & 7u;   // 0..7
    const bool r_impar = (sub_r & 1u) != 0u;
    const bool r_alto = (sub_r >= 2u);

    #pragma unroll
    for (uint32_t blk4 = 0u; blk4 < 4u; ++blk4) {
        const uint32_t h0 = w[2u * blk4 + 0u];
        const uint32_t h1 = w[2u * blk4 + 1u];
        const uint32_t p0 = __builtin_amdgcn_permlane16(h0, h0, 0xfedcba98u, 0x76543210u, false, false);
        const uint32_t p1 = __builtin_amdgcn_permlane16(h1, h1, 0xfedcba98u, 0x76543210u, false, false);
        const uint32_t a0 = r_impar
            ? __builtin_amdgcn_perm(h0, p0, 0x07060302u)
            : __builtin_amdgcn_perm(p0, h0, 0x05040100u);
        const uint32_t a1 = r_impar
            ? __builtin_amdgcn_perm(h1, p1, 0x07060302u)
            : __builtin_amdgcn_perm(p1, h1, 0x05040100u);
        const uint32_t env = r_alto ? a0 : a1;
        const uint32_t rec = __builtin_amdgcn_permlanex16(env, env, 0x76543210u, 0xfedcba98u, false, false);
        const uint32_t lo_r01 = r_alto ? rec : a0;
        const uint32_t hi_r23 = r_alto ? a1 : rec;
        const uint32_t col_out = c_grp * 16u + blk4 * 4u + sub_r;
        *reinterpret_cast<uint2*>(&lds_vt[col_out][onda * 4u]) = make_uint2(lo_r01, hi_r23);
    }
}

/**
 * Desempacota `uint4` `FP8 E4M3FN` pré-carregado de `V` para `BF16` e grava transposto em `lds_vt[128][40]`.
 *
 * @param pf pacote `uint4` (`16` bytes `FP8 E4M3FN`) de `V`
 * @param lds_vt buffer LDS transposto `[128][40]` BF16
 * @param tid índice da thread no CTA (`0..255`)
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Usa `fp8x4_para_bf16x4_u32_g15` + `gravar_vt_128x32_pares_lds_g15` sem conflito de bancos.
 */
__device__ __forceinline__ void gravar_vt_128x32_fp8_lds_g15(
    const uint4& pf,
    uint16_t (&lds_vt)[128][40],
    uint32_t tid
) noexcept {
    uint32_t w[8];
    fp8x4_para_bf16x4_u32_g15(pf.x, w[0], w[1]);
    fp8x4_para_bf16x4_u32_g15(pf.y, w[2], w[3]);
    fp8x4_para_bf16x4_u32_g15(pf.z, w[4], w[5]);
    fp8x4_para_bf16x4_u32_g15(pf.w, w[6], w[7]);
    gravar_vt_128x32_pares_lds_g15(w, lds_vt, tid);
}

/**
 * Grava `(out0, out1)` `BF16` pré-carregados de `V` diretamente transpostos em `lds_vt[128][40]`.
 *
 * @param out0 primeiros `8` elementos `BF16`
 * @param out1 últimos `8` elementos `BF16`
 * @param lds_vt buffer LDS transposto `[128][40]` BF16
 * @param tid índice da thread no CTA (`0..255`)
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Encaminha os `8` pares `BF16x2` para `gravar_vt_128x32_pares_lds_g15`.
 */
__device__ __forceinline__ void gravar_vt_128x32_bf16_lds_g15(
    const uint4& out0,
    const uint4& out1,
    uint16_t (&lds_vt)[128][40],
    uint32_t tid
) noexcept {
    const uint32_t w[8] = {out0.x, out0.y, out0.z, out0.w, out1.x, out1.y, out1.z, out1.w};
    gravar_vt_128x32_pares_lds_g15(w, lds_vt, tid);
}

/**
 * Layout LDS de `28.672 B` (`28 KiB <= 32 KiB`, `0` conflitos de banco) para o kernel FlashAttention-2 `GQA 16:1`
 * `Full-D128` (`8` cabeças Q × `16` tokens = `128` consultas por CTA compartilhando o mesmo ladrilho `KV[32, 128]`
 * com `lds.k` e `lds.vt` desacoplados para apenas `2` barreiras LDS por `32` tokens KV!).
 *
 * @llmdoc `stride = 40` (`80 B = 20` dwords, `mdc(20, 32) = 4`) garante alinhamento `16 B` (`ds_read_b128`) em todas as
 *   linhas e `0` conflitos de banco nas `8` lanes consecutivas de cada transação LDS.
 */
struct alignas(16) LDSAtencaoFullD128G15 {
    alignas(16) uint16_t k[32][128];     ///< `8.192 B` (`K[32, 128]` com swizzle XOR `c16 ^ (r & 7)`)
    alignas(16) uint16_t vt[128][40];    ///< `10.240 B` (`V^T[128, 32]` alinhado a `16 B` sem conflito de bancos)
    alignas(16) uint16_t p[8][16][40];   ///< `10.240 B` (`P[onda][16, 32]` alinhado a `16 B` sem conflito de bancos)
};
static_assert(sizeof(LDSAtencaoFullD128G15) <= 32768u,
              "LDSAtencaoFullD128G15 must stay <= 32 KiB for 2+ CTAs/CU occupancy");

/**
 * Atenção FlashAttention-2 Gated `GQA 16:1` WMMA `16×16×16` `Full-D128` de alta densidade (`32` WMMAs por onda para
 * apenas `2` barreiras LDS = `16` WMMAs/barreira vs `1,6` no `Split-D32`, reúso `4×` maior de `KV` com `8` cabeças Q ×
 * `16` tokens por CTA, `100%` das ondas ativas no online-softmax em registradores e `V^T` transposta para `ds_read_b128`).
 *
 * @tparam EH_GLOBAL verdadeiro nas `13` camadas globais NoPE paginadas, falso nas `39` camadas locais `SWA-2048`
 * @tparam KV_FP8_ESTRITO verdadeiro quando `EH_GLOBAL && formato_global == FP8_E4M3`
 * @param q_norm `[tokens, 4096]` BF16 consultas normalizadas (`* 3.87`) e rotacionadas
 * @param qkv_gate_in `[tokens, 8704]` BF16 (`nullptr` grava `attn_out` puro)
 * @param kv visão device do cache KV híbrido
 * @param attn_gated_out `[tokens, 4096]` BF16 saída
 * @param tokens quantidade `M` de tokens
 * @param pos_inicial posição absoluta do primeiro token `t = 0`
 * @param idx_subtipo `0..12` (global) ou `0..38` (local)
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `((tokens + 15) / 16, 4)` (`2` cabeças KV × `2` fatias de `8` cabeças Q), Block: `(256)` (`28 KiB` LDS,
 *   `__launch_bounds__(256, 2)`, `0 B/lane` de Scratch/spill em `gfx1150`, `gfx1151` e `gfx1152`).
 */
/**
 * Corpo compartilhado `0 ULP` de um CTA `Full-D128` (`Q_POR_CTA = 8`, `Block = 256`, `2` barreiras LDS por `32` tokens KV)
 * usado tanto por `glimmer15_atencao_gqa16_wmma_d128_esp` (`B = 1`) quanto por
 * `glimmer15_atencao_gqa16_wmma_d128_prefill_lote_esp` (`bloco_lote`, `2 <= K <= 4`).
 *
 * @tparam EH_GLOBAL verdadeiro nas `13` camadas globais NoPE paginadas, falso nas `39` camadas locais `SWA-2048`
 * @tparam KV_FP8_ESTRITO verdadeiro quando `EH_GLOBAL && formato_global == FP8_E4M3`
 * @param q_norm `[tokens, 4096]` BF16 início da fatia da vaga
 * @param qkv_gate_in `[tokens, 8704]` BF16 início da fatia da vaga (`nullptr` grava `attn_out` puro)
 * @param kv visão device do cache KV híbrido da vaga
 * @param attn_gated_out `[tokens, 4096]` BF16 início da fatia de saída da vaga
 * @param tokens quantidade `M` de tokens da vaga
 * @param pos_inicial posição absoluta do primeiro token `t = 0` da vaga
 * @param idx_subtipo `0..12` (global) ou `0..38` (local)
 * @param bx_local índice local do bloco `BQ = 16` dentro da vaga (`0 .. num_blocos_q - 1`)
 * @param num_blocos_q total de blocos `BQ = 16` da vaga
 * @param lds referência à LDS `LDSAtencaoFullD128G15` do CTA
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Garante ordem de acumulação WMMA e online-softmax `100%` idêntica (`0 ULP`) entre `B = 1` e `bloco_lote`.
 */
template <bool EH_GLOBAL, bool KV_FP8_ESTRITO>
__device__ __forceinline__ void executar_cta_atencao_full_d128_g15(
    const uint16_t* __restrict__ q_norm,
    const uint16_t* __restrict__ qkv_gate_in,
    VisaoKVHibridoG15Dev kv,
    uint16_t* __restrict__ attn_gated_out,
    uint32_t tokens,
    uint32_t pos_inicial,
    uint32_t idx_subtipo,
    uint32_t bx_local,
    uint32_t num_blocos_q,
    LDSAtencaoFullD128G15& lds
) noexcept {
    constexpr uint32_t BQ = 16u;
    constexpr uint32_t Q_POR_CTA = 8u;
    constexpr uint32_t FATIAS_Q = 16u / Q_POR_CTA;  // 2
    constexpr uint32_t GRUPOS_Y = 2u * FATIAS_Q;    // 4
    constexpr uint32_t JANELA_SWA_U = uint32_t(dimensoes_glimmer15::JANELA_SWA);

    if (bx_local >= num_blocos_q || blockIdx.y >= GRUPOS_Y) return;

    const uint32_t b_q = (EH_GLOBAL || pos_inicial < JANELA_SWA_U)
        ? mapear_bloco_zigzag_g15(bx_local, num_blocos_q)
        : bx_local;
    const uint32_t t_base = b_q * BQ;
    if (t_base >= tokens) return;

    const uint32_t h_kv = blockIdx.y / FATIAS_Q;
    const uint32_t q_fatia = blockIdx.y % FATIAS_Q;

    const uint32_t tid = threadIdx.x;         // 0..255
    const uint32_t onda = tid >> 5;           // 0..7 (1 cabeça Q inteira D=128 × 16 tokens por onda!)
    const uint32_t lane = tid & 31u;          // 0..31
    const uint32_t lane16 = lane & 15u;       // 0..15
    const uint32_t metade = lane >> 4;        // 0..1
    const uint32_t h_q = h_kv * 16u + q_fatia * Q_POR_CTA + onda;

    const uint32_t t_fim_cta = ((tokens < (t_base + BQ)) ? tokens : (t_base + BQ)) - 1u;
    const uint32_t pos_min_cta = pos_inicial + t_base;
    const uint32_t pos_max_cta = pos_inicial + t_fim_cta;
    const uint32_t k_fim_cta = pos_max_cta + 1u;
    const uint32_t k_ini_cta = EH_GLOBAL
        ? 0u
        : ((pos_min_cta + 1u > JANELA_SWA_U) ? (pos_min_cta + 1u - JANELA_SWA_U) : 0u);

    // Carrega Q[16, 128] inteira da cabeça h_q em 32 VGPRs por lane (reconstruída on-the-fly via v_permlanex16_b32!)
    uint32_t q_par[8][4];
    {
        const uint32_t t_a = t_base + lane16;
        const uint32_t off_m = metade * 8u;
        if (t_a < tokens) {
            const uint16_t* q_src =
                q_norm + uint64_t(t_a) * uint64_t(dimensoes_glimmer15::DIM_Q) + uint64_t(h_q) * 128ull + off_m;
            #pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                const uint4 v = *reinterpret_cast<const uint4*>(q_src + s * 16u);
                q_par[s][0] = v.x;
                q_par[s][1] = v.y;
                q_par[s][2] = v.z;
                q_par[s][3] = v.w;
            }
        } else {
            #pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                q_par[s][0] = 0u;
                q_par[s][1] = 0u;
                q_par[s][2] = 0u;
                q_par[s][3] = 0u;
            }
        }
    }

    v8f32_g15 acc_o[8];
    float m_row[8];
    float l_row[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc_o[i] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        m_row[i] = -INFINITY;
        l_row[i] = 0.0f;
    }

    const uint8_t* ptr_k_fp8 = nullptr;
    const uint16_t* ptr_k_bf16 = nullptr;
    uint4 pf_fp8 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pf_bf0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pf_bf1 = make_uint4(0u, 0u, 0u, 0u);
    if (k_ini_cta < k_fim_cta) {
        if constexpr (KV_FP8_ESTRITO) {
            ptr_k_fp8 = resolver_ptr_k_fp8_global_g15(kv, tid, k_ini_cta, k_fim_cta, idx_subtipo, h_kv);
            if (ptr_k_fp8 != nullptr) pf_fp8 = *reinterpret_cast<const uint4*>(ptr_k_fp8);
        } else {
            ptr_k_bf16 = resolver_ptr_k_bf16_g15<EH_GLOBAL>(kv, tid, k_ini_cta, k_fim_cta, idx_subtipo, h_kv);
            if (ptr_k_bf16 != nullptr) {
                pf_bf0 = *reinterpret_cast<const uint4*>(ptr_k_bf16);
                pf_bf1 = *reinterpret_cast<const uint4*>(ptr_k_bf16 + 8u);
            }
        }
    }

    #pragma unroll 1
    for (uint32_t k0 = k_ini_cta; k0 < k_fim_cta; k0 += 32u) {
        // 1) Desempacota K[k0] em lds.k[32][128]; Barreira #1 confirma lds.k pronto e leitura anterior de lds.vt concluída
        if constexpr (KV_FP8_ESTRITO) {
            gravar_kv_32x128_fp8_lds_swizzle_g15(pf_fp8, lds.k, tid);
        } else {
            gravar_kv_32x128_bf16_lds_swizzle_g15(pf_bf0, pf_bf1, lds.k, tid);
        }
        sincronizar_lds_g15();

        // 2) Dispara pré-carga global de V[k0] (ptr_k + 256) que corre em paralelo durante os 16 WMMAs de Q @ K^T e o Softmax!
        if constexpr (KV_FP8_ESTRITO) {
            pf_fp8 = (ptr_k_fp8 != nullptr)
                ? (*reinterpret_cast<const uint4*>(ptr_k_fp8 + 256u))
                : make_uint4(0u, 0u, 0u, 0u);
        } else {
            if (ptr_k_bf16 != nullptr) {
                pf_bf0 = *reinterpret_cast<const uint4*>(ptr_k_bf16 + 256u);
                pf_bf1 = *reinterpret_cast<const uint4*>(ptr_k_bf16 + 264u);
            } else {
                pf_bf0 = make_uint4(0u, 0u, 0u, 0u);
                pf_bf1 = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        // 3) Q[16, 128] @ K[32, 128]^T completo na própria onda (16 WMMAs sem Split-D!)
        v8f32_g15 acc_s0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        v8f32_g15 acc_s1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint32_t r_k0 = lane16;
        const uint32_t r_k1 = 16u + lane16;
        #pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const v16bf16_g15 fq = permutar_q16_metade_g15(q_par[s], metade);
            const uint32_t c0_phys = s ^ (r_k0 & 7u);
            const uint4 k0_a = *reinterpret_cast<const uint4*>(&lds.k[r_k0][c0_phys * 16u]);
            const uint4 k0_b = *reinterpret_cast<const uint4*>(&lds.k[r_k0][c0_phys * 16u + 8u]);
            const uint32_t uk0[8] = {k0_a.x, k0_a.y, k0_a.z, k0_a.w, k0_b.x, k0_b.y, k0_b.z, k0_b.w};
            acc_s0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fq, __builtin_bit_cast(v16bf16_g15, uk0), acc_s0);

            const uint32_t c1_phys = s ^ (r_k1 & 7u);
            const uint4 k1_a = *reinterpret_cast<const uint4*>(&lds.k[r_k1][c1_phys * 16u]);
            const uint4 k1_b = *reinterpret_cast<const uint4*>(&lds.k[r_k1][c1_phys * 16u + 8u]);
            const uint32_t uk1[8] = {k1_a.x, k1_a.y, k1_a.z, k1_a.w, k1_b.x, k1_b.y, k1_b.z, k1_b.w};
            acc_s1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fq, __builtin_bit_cast(v16bf16_g15, uk1), acc_s1);
        }

        // 4) Online Softmax 100% em registradores nas 8 ondas simultaneamente + publicação de P[onda][16][32]
        const bool tile_interior = ((k0 + 31u) <= pos_min_cta) &&
                                   (EH_GLOBAL || (pos_max_cta < (k0 + JANELA_SWA_U)));
        const uint32_t k_pos0 = k0 + r_k0;
        const uint32_t k_pos1 = k0 + r_k1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q16 = uint32_t(2 * i) + metade;
            float s0;
            float s1;
            if (tile_interior) {
                s0 = acc_s0[i] * dimensoes_glimmer15::ESCALA_ATENCAO;
                s1 = acc_s1[i] * dimensoes_glimmer15::ESCALA_ATENCAO;
            } else {
                const uint32_t t_r = t_base + q16;
                const uint32_t pos_q_r = pos_inicial + ((t_r < tokens) ? t_r : (tokens - 1u));
                const bool v0 = (k_pos0 <= pos_q_r) && (EH_GLOBAL || ((pos_q_r - k_pos0) < JANELA_SWA_U));
                const bool v1 = (k_pos1 <= pos_q_r) && (EH_GLOBAL || ((pos_q_r - k_pos1) < JANELA_SWA_U));
                s0 = v0 ? (acc_s0[i] * dimensoes_glimmer15::ESCALA_ATENCAO) : -INFINITY;
                s1 = v1 ? (acc_s1[i] * dimensoes_glimmer15::ESCALA_ATENCAO) : -INFINITY;
            }

            float m_loc = fmaxf(s0, s1);
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                const float outro = __shfl_xor(m_loc, off, 32);
                if (outro > m_loc) m_loc = outro;
            }

            const float m_ant = m_row[i];
            const float m_novo = fmaxf(m_ant, m_loc);
            const float reesc = (m_ant == -INFINITY) ? 0.0f : expf(m_ant - m_novo);
            m_row[i] = m_novo;
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                acc_o[d][i] *= reesc;
            }

            const float p0 = tile_interior ? expf(s0 - m_novo) : ((s0 == -INFINITY) ? 0.0f : expf(s0 - m_novo));
            const float p1 = tile_interior ? expf(s1 - m_novo) : ((s1 == -INFINITY) ? 0.0f : expf(s1 - m_novo));
            float soma_p = p0 + p1;
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                soma_p += __shfl_xor(soma_p, off, 32);
            }
            l_row[i] = l_row[i] * reesc + soma_p;

            lds.p[onda][q16][r_k0] = f32_para_bf16_g15(p0);
            lds.p[onda][q16][r_k1] = f32_para_bf16_g15(p1);
        }

        // 5) Desempacota e transpõe V[k0] em lds.vt[128][40]; Barreira #2 publica lds.vt + lds.p e libera lds.k!
        if constexpr (KV_FP8_ESTRITO) {
            gravar_vt_128x32_fp8_lds_g15(pf_fp8, lds.vt, tid);
        } else {
            gravar_vt_128x32_bf16_lds_g15(pf_bf0, pf_bf1, lds.vt, tid);
        }
        sincronizar_lds_g15();

        // 6) Dispara pré-carga global de K[k0 + 32] que atravessa os 16 WMMAs de P @ V e a Barreira #1 seguinte!
        const uint32_t k_prox = k0 + 32u;
        if (k_prox < k_fim_cta) {
            if constexpr (KV_FP8_ESTRITO) {
                ptr_k_fp8 = resolver_ptr_k_fp8_global_g15(kv, tid, k_prox, k_fim_cta, idx_subtipo, h_kv);
                pf_fp8 = (ptr_k_fp8 != nullptr)
                    ? (*reinterpret_cast<const uint4*>(ptr_k_fp8))
                    : make_uint4(0u, 0u, 0u, 0u);
            } else {
                ptr_k_bf16 = resolver_ptr_k_bf16_g15<EH_GLOBAL>(kv, tid, k_prox, k_fim_cta, idx_subtipo, h_kv);
                if (ptr_k_bf16 != nullptr) {
                    pf_bf0 = *reinterpret_cast<const uint4*>(ptr_k_bf16);
                    pf_bf1 = *reinterpret_cast<const uint4*>(ptr_k_bf16 + 8u);
                } else {
                    pf_bf0 = make_uint4(0u, 0u, 0u, 0u);
                    pf_bf1 = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }

        // 7) P[16, 32] @ V[32, 128] com ds_read_b128 sem conflito de bancos sobre lds.p e lds.vt (16 WMMAs costas-com-costas!)
        const uint4 p0_a = *reinterpret_cast<const uint4*>(&lds.p[onda][lane16][0]);
        const uint4 p0_b = *reinterpret_cast<const uint4*>(&lds.p[onda][lane16][8]);
        const uint32_t up0[8] = {p0_a.x, p0_a.y, p0_a.z, p0_a.w, p0_b.x, p0_b.y, p0_b.z, p0_b.w};
        const v16bf16_g15 fp0 = __builtin_bit_cast(v16bf16_g15, up0);

        const uint4 p1_a = *reinterpret_cast<const uint4*>(&lds.p[onda][lane16][16]);
        const uint4 p1_b = *reinterpret_cast<const uint4*>(&lds.p[onda][lane16][24]);
        const uint32_t up1[8] = {p1_a.x, p1_a.y, p1_a.z, p1_a.w, p1_b.x, p1_b.y, p1_b.z, p1_b.w};
        const v16bf16_g15 fp1 = __builtin_bit_cast(v16bf16_g15, up1);

        #pragma unroll
        for (uint32_t d = 0u; d < 8u; ++d) {
            const uint32_t col_d = d * 16u + lane16;
            const uint4 v0_a = *reinterpret_cast<const uint4*>(&lds.vt[col_d][0]);
            const uint4 v0_b = *reinterpret_cast<const uint4*>(&lds.vt[col_d][8]);
            const uint32_t uv0[8] = {v0_a.x, v0_a.y, v0_a.z, v0_a.w, v0_b.x, v0_b.y, v0_b.z, v0_b.w};
            acc_o[d] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fp0, __builtin_bit_cast(v16bf16_g15, uv0), acc_o[d]);

            const uint4 v1_a = *reinterpret_cast<const uint4*>(&lds.vt[col_d][16]);
            const uint4 v1_b = *reinterpret_cast<const uint4*>(&lds.vt[col_d][24]);
            const uint32_t uv1[8] = {v1_a.x, v1_a.y, v1_a.z, v1_a.w, v1_b.x, v1_b.y, v1_b.z, v1_b.w};
            acc_o[d] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fp1, __builtin_bit_cast(v16bf16_g15, uv1), acc_o[d]);
        }
    }

    // 8) Epílogo: normaliza por l_row[i] e aplica sigmoid(gate_proj) quando qkv_gate_in != nullptr
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t q16 = uint32_t(2 * i) + metade;
        const uint32_t t_out = t_base + q16;
        if (t_out >= tokens) continue;

        const float l_tot = l_row[i];
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        uint16_t* out_head = attn_gated_out + uint64_t(t_out) * uint64_t(dimensoes_glimmer15::DIM_Q) +
                             uint64_t(h_q) * 128ull;
        if (qkv_gate_in != nullptr) {
            const uint16_t* gate_head = qkv_gate_in + uint64_t(t_out) * uint64_t(dimensoes_glimmer15::DIM_QKV_GATE) +
                                        uint64_t(dimensoes_glimmer15::DIM_Q) + uint64_t(h_q) * 128ull;
            #pragma unroll
            for (uint32_t d = 0u; d < 8u; ++d) {
                const uint32_t col_d = d * 16u + lane16;
                const float g = bf16_para_f32_g15(gate_head[col_d]);
                out_head[col_d] = f32_para_bf16_g15((acc_o[d][i] * inv_l) / (1.0f + expf(-g)));
            }
        } else {
            #pragma unroll
            for (uint32_t d = 0u; d < 8u; ++d) {
                out_head[d * 16u + lane16] = f32_para_bf16_g15(acc_o[d][i] * inv_l);
            }
        }
    }
}

template <bool EH_GLOBAL, bool KV_FP8_ESTRITO>
__global__ __launch_bounds__(256, 2)
inline void glimmer15_atencao_gqa16_wmma_d128_esp(
    const uint16_t* __restrict__ q_norm,
    const uint16_t* __restrict__ qkv_gate_in,
    VisaoKVHibridoG15Dev kv,
    uint16_t* __restrict__ attn_gated_out,
    uint32_t tokens,
    uint32_t pos_inicial,
    uint32_t idx_subtipo
) {
    __shared__ LDSAtencaoFullD128G15 lds;
    const uint32_t num_blocos_q = (tokens + 15u) / 16u;
    executar_cta_atencao_full_d128_g15<EH_GLOBAL, KV_FP8_ESTRITO>(
        q_norm, qkv_gate_in, kv, attn_gated_out, tokens, pos_inicial, idx_subtipo,
        blockIdx.x, num_blocos_q, lds);
}

/**
 * Kernel `Full-D128` (`Q_POR_CTA = 8`, `Block = 256`, `28 KiB` LDS) para prefill curto coalescido (`bloco_lote`,
 * `2 <= K <= 4`, `total_blocos_q > 16`), isolando cada bloco `BQ = 16` na fatia e no cache KV híbrido da sua vaga.
 *
 * @tparam EH_GLOBAL verdadeiro nas `13` camadas globais NoPE paginadas, falso nas `39` camadas locais `SWA-2048`
 * @tparam KV_FP8_ESTRITO verdadeiro quando `EH_GLOBAL && formato_global == FP8_E4M3`
 * @param q_norm `[M_total, 4096]` BF16 consultas concatenadas normalizadas (`* 3.87`) e rotacionadas
 * @param qkv_gate_in `[M_total, 8704]` BF16 concatenado (`nullptr` grava `attn_out` puro para sobrepor `attn_gate` na NPU)
 * @param mapa descritor leve por valor particionando os blocos `BQ = 16` por vaga
 * @param attn_gated_out `[M_total, 4096]` BF16 saída concatenada
 * @param idx_subtipo `0..12` (global) ou `0..38` (local)
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(bloco_q_offset[n_vagas], 4)`, Block: `(256)` (`0 ULP` e `0 B/lane` de Scratch/spill nas 3 ISAs).
 */
template <bool EH_GLOBAL, bool KV_FP8_ESTRITO>
__global__ __launch_bounds__(256, 2)
inline void glimmer15_atencao_gqa16_wmma_d128_prefill_lote_esp(
    const uint16_t* __restrict__ q_norm,
    const uint16_t* __restrict__ qkv_gate_in,
    MapaPrefillLoteG15 mapa,
    uint16_t* __restrict__ attn_gated_out,
    uint32_t idx_subtipo
) {
    const uint32_t total_blocos = (mapa.n_vagas <= MAX_VAGAS_LOTE_G15) ? mapa.bloco_q_offset[mapa.n_vagas] : 0u;
    if (blockIdx.x >= total_blocos) return;

    uint32_t bx_local = 0u;
    uint32_t num_blocos_q = 0u;
    uint32_t m_ini = 0u;
    uint32_t tokens = 0u;
    uint32_t pos_inicial = 0u;
    VisaoKVHibridoG15Dev kv{};
    resolver_bloco_q_prefill_lote_g15(
        mapa, blockIdx.x, bx_local, num_blocos_q, m_ini, tokens, pos_inicial, kv);

    __shared__ LDSAtencaoFullD128G15 lds;
    const uint16_t* q_vaga = q_norm + uint64_t(m_ini) * uint64_t(dimensoes_glimmer15::DIM_Q);
    const uint16_t* qkv_vaga = (qkv_gate_in != nullptr)
        ? (qkv_gate_in + uint64_t(m_ini) * uint64_t(dimensoes_glimmer15::DIM_QKV_GATE))
        : nullptr;
    uint16_t* out_vaga = attn_gated_out + uint64_t(m_ini) * uint64_t(dimensoes_glimmer15::DIM_Q);

    executar_cta_atencao_full_d128_g15<EH_GLOBAL, KV_FP8_ESTRITO>(
        q_vaga, qkv_vaga, kv, out_vaga, tokens, pos_inicial, idx_subtipo,
        bx_local, num_blocos_q, lds);
}

/**
 * Multiplica in-place a saída pura da atenção `attn_inout [tokens, 4096]` BF16 pela porta
 * `sigmoid(qkv_gate_in[t, 4096 + d])` para `d ∈ [0, 4096)`, após o cálculo paralelo de `attn_gate` na NPU XDNA 2.
 *
 * @param attn_inout `[tokens, 4096]` BF16 saída da atenção atualizada in-place com `attn * sigmoid(gate)`
 * @param qkv_gate_in `[tokens, 8704]` BF16 buffer fundido contendo `attn_gate` em `[4096 .. 8192)`
 * @param tokens quantidade `M` de tokens ativos
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(2, tokens)` (ou `(1, tokens)`), Block: `(256)`. Leituras e escritas 100% vetorizadas `uint4`
 *   (`8` elementos BF16 = `16 B` por transação), `0` LDS e `0 B/lane` de Scratch/spill em `gfx1150`, `gfx1151` e `gfx1152`.
 */
__global__ __launch_bounds__(256, 4)
inline void glimmer15_aplicar_porta_atencao_m16(
    uint16_t* __restrict__ attn_inout,
    const uint16_t* __restrict__ qkv_gate_in,
    uint32_t tokens
) {
    const uint32_t t = blockIdx.y;
    if (t >= tokens) return;
    constexpr uint32_t D_Q = uint32_t(dimensoes_glimmer15::DIM_Q);
    constexpr uint32_t STRIDE_QKVG = uint32_t(dimensoes_glimmer15::DIM_QKV_GATE);

    uint16_t* attn_tok = attn_inout + uint64_t(t) * D_Q;
    const uint16_t* gate_tok = qkv_gate_in + uint64_t(t) * STRIDE_QKVG + D_Q;

    for (uint32_t d8 = (blockIdx.x * 256u + threadIdx.x) * 8u;
         d8 < D_Q;
         d8 += gridDim.x * 256u * 8u) {
        const uint4 av = *reinterpret_cast<const uint4*>(attn_tok + d8);
        const uint4 gv = *reinterpret_cast<const uint4*>(gate_tok + d8);
        const uint32_t pa[4] = {av.x, av.y, av.z, av.w};
        const uint32_t pg[4] = {gv.x, gv.y, gv.z, gv.w};
        uint32_t po[4];
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float a0 = bf16_para_f32_g15(uint16_t(pa[w]));
            const float a1 = bf16_para_f32_g15(uint16_t(pa[w] >> 16));
            const float g0 = bf16_para_f32_g15(uint16_t(pg[w]));
            const float g1 = bf16_para_f32_g15(uint16_t(pg[w] >> 16));
            const float s0 = 1.0f / (1.0f + expf(-g0));
            const float s1 = 1.0f / (1.0f + expf(-g1));
            po[w] = empacotar_bf16x2_g15(f32_para_bf16_g15(a0 * s0), f32_para_bf16_g15(a1 * s1));
        }
        *reinterpret_cast<uint4*>(attn_tok + d8) = make_uint4(po[0], po[1], po[2], po[3]);
    }
}

/**
 * Layout LDS enxuto de `13.312 B` (`13,0 KiB <= 16 KiB` -> `4` CTAs/WGP = `80` CTAs simultâneos nos `20` WGPs da
 * `gfx1151`, `0` conflitos de banco) para `glimmer15_atencao_gqa16_wmma_d128_q4_esp` (`Q_POR_CTA = 4`, `17 <= tokens <= 256`).
 *
 * @llmdoc Compartilha `kv.k` (`K[32, 128]` XOR-swizzled) e `kv.vt_u2` (`V^T[128, 32]` swizzled por `swizzle_vt_32_g15`)
 *   em união disjunta de `8.192 B` + `p[4][16][40]` (`5.120 B`), preservando `Full-D128` com `0 ULP`.
 */
struct alignas(16) LDSAtencaoFullD128Q4G15 {
    union alignas(16) {
        alignas(16) uint16_t k[32][128];
        alignas(16) uint2 vt_u2[128][8];
    } kv;
    alignas(16) uint16_t p[4][16][40];
};
static_assert(sizeof(LDSAtencaoFullD128Q4G15) <= 16384u,
              "LDSAtencaoFullD128Q4G15 must stay <= 16 KiB for 4 CTAs/WGP (80 simultaneous CTAs)");

/**
 * Especialização `Full-D128` de alta ocupação (`Q_POR_CTA = 4`, `Block = 128`, `13,0 KiB <= 16 KiB` LDS -> `4` CTAs/WGP
 * = `80` CTAs simultâneos, `GRUPOS_Y = 8`) para prompts curtos (`M = 17..256`) e caudas de prefill longo (`m_onda = 72..88`
 * em `4k/8k/32k`), mantendo paridade `0 ULP` bit a bit com `glimmer15_atencao_gqa16_wmma_d128_esp` e `0 B/lane` de spill.
 *
 * @tparam EH_GLOBAL verdadeiro nas `13` camadas globais NoPE paginadas, falso nas `39` camadas locais `SWA-2048`
 * @tparam KV_FP8_ESTRITO verdadeiro quando `EH_GLOBAL && formato_global == FP8_E4M3`
 * @param q_norm `[tokens, 4096]` BF16 consultas normalizadas (`* 3.87`) e rotacionadas
 * @param qkv_gate_in `[tokens, 8704]` BF16 (`nullptr` grava `attn_out` puro)
 * @param kv visão device do cache KV híbrido
 * @param attn_gated_out `[tokens, 4096]` BF16 saída
 * @param tokens quantidade `M` de tokens (`17 .. 256`)
 * @param pos_inicial posição absoluta do primeiro token `t = 0`
 * @param idx_subtipo `0..12` (global) ou `0..38` (local)
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `((tokens + 15) / 16, 8)` (`2` cabeças KV × `4` fatias de `4` cabeças Q), Block: `(128)` (`0` spill).
 */
/**
 * Corpo compartilhado `0 ULP` de um CTA `Full-D128` de alta ocupação (`Q_POR_CTA = 4`, `Block = 128`, `13,0 KiB <= 16 KiB`
 * LDS -> `4` CTAs/WGP = `80` CTAs simultâneos) usado tanto por `glimmer15_atencao_gqa16_wmma_d128_q4_esp` (`B = 1`)
 * quanto por `glimmer15_atencao_gqa16_wmma_d128_q4_prefill_lote_esp` (`bloco_lote`).
 *
 * @tparam EH_GLOBAL verdadeiro nas `13` camadas globais NoPE paginadas, falso nas `39` camadas locais `SWA-2048`
 * @tparam KV_FP8_ESTRITO verdadeiro quando `EH_GLOBAL && formato_global == FP8_E4M3`
 * @param q_norm `[tokens, 4096]` BF16 início da fatia da vaga
 * @param qkv_gate_in `[tokens, 8704]` BF16 início da fatia da vaga (`nullptr` grava `attn_out` puro)
 * @param kv visão device do cache KV híbrido da vaga
 * @param attn_gated_out `[tokens, 4096]` BF16 início da fatia de saída da vaga
 * @param tokens quantidade `M` de tokens da vaga
 * @param pos_inicial posição absoluta do primeiro token `t = 0` da vaga
 * @param idx_subtipo `0..12` (global) ou `0..38` (local)
 * @param bx_local índice local do bloco `BQ = 16` dentro da vaga (`0 .. num_blocos_q - 1`)
 * @param num_blocos_q total de blocos `BQ = 16` da vaga
 * @param lds referência à LDS `LDSAtencaoFullD128Q4G15` do CTA
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Paridade exata `0 ULP` com `executar_cta_atencao_full_d128_g15` e `0 B/lane` de Scratch/spill.
 */
template <bool EH_GLOBAL, bool KV_FP8_ESTRITO>
__device__ __forceinline__ void executar_cta_atencao_full_d128_q4_g15(
    const uint16_t* __restrict__ q_norm,
    const uint16_t* __restrict__ qkv_gate_in,
    VisaoKVHibridoG15Dev kv,
    uint16_t* __restrict__ attn_gated_out,
    uint32_t tokens,
    uint32_t pos_inicial,
    uint32_t idx_subtipo,
    uint32_t bx_local,
    uint32_t num_blocos_q,
    LDSAtencaoFullD128Q4G15& lds
) noexcept {
    constexpr uint32_t BQ = 16u;
    constexpr uint32_t Q_POR_CTA = 4u;
    constexpr uint32_t FATIAS_Q = 16u / Q_POR_CTA;  // 4
    constexpr uint32_t GRUPOS_Y = 2u * FATIAS_Q;    // 8
    constexpr uint32_t JANELA_SWA_U = uint32_t(dimensoes_glimmer15::JANELA_SWA);

    if (bx_local >= num_blocos_q || blockIdx.y >= GRUPOS_Y) return;

    const uint32_t b_q = (EH_GLOBAL || pos_inicial < JANELA_SWA_U)
        ? mapear_bloco_zigzag_g15(bx_local, num_blocos_q)
        : bx_local;
    const uint32_t t_base = b_q * BQ;
    if (t_base >= tokens) return;

    const uint32_t h_kv = blockIdx.y / FATIAS_Q;
    const uint32_t q_fatia = blockIdx.y % FATIAS_Q;

    const uint32_t tid = threadIdx.x;         // 0..127
    const uint32_t onda = tid >> 5;           // 0..3
    const uint32_t lane = tid & 31u;          // 0..31
    const uint32_t lane16 = lane & 15u;       // 0..15
    const uint32_t metade = lane >> 4;        // 0..1
    const uint32_t h_q = h_kv * 16u + q_fatia * Q_POR_CTA + onda;

    const uint32_t t_fim_cta = ((tokens < (t_base + BQ)) ? tokens : (t_base + BQ)) - 1u;
    const uint32_t pos_min_cta = pos_inicial + t_base;
    const uint32_t pos_max_cta = pos_inicial + t_fim_cta;
    const uint32_t k_fim_cta = pos_max_cta + 1u;
    const uint32_t k_ini_cta = EH_GLOBAL
        ? 0u
        : ((pos_min_cta + 1u > JANELA_SWA_U) ? (pos_min_cta + 1u - JANELA_SWA_U) : 0u);

    uint32_t q_par[8][4];
    {
        const uint32_t t_a = t_base + lane16;
        const uint32_t off_m = metade * 8u;
        if (t_a < tokens) {
            const uint16_t* q_src =
                q_norm + uint64_t(t_a) * uint64_t(dimensoes_glimmer15::DIM_Q) + uint64_t(h_q) * 128ull + off_m;
            #pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                const uint4 v = *reinterpret_cast<const uint4*>(q_src + s * 16u);
                q_par[s][0] = v.x;
                q_par[s][1] = v.y;
                q_par[s][2] = v.z;
                q_par[s][3] = v.w;
            }
        } else {
            #pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                q_par[s][0] = 0u;
                q_par[s][1] = 0u;
                q_par[s][2] = 0u;
                q_par[s][3] = 0u;
            }
        }
    }

    v8f32_g15 acc_o[8];
    float m_row[8];
    float l_row[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc_o[i] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        m_row[i] = -INFINITY;
        l_row[i] = 0.0f;
    }

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const uint8_t* ptr_k_fp8[2] = {nullptr, nullptr};
    const uint16_t* ptr_k_bf16[2] = {nullptr, nullptr};
    uint4 pf_fp8[2] = {zero4, zero4};
    uint4 pf_bf0[2] = {zero4, zero4};
    uint4 pf_bf1[2] = {zero4, zero4};
    if (k_ini_cta < k_fim_cta) {
        #pragma unroll
        for (uint32_t passo = 0u; passo < 2u; ++passo) {
            const uint32_t tid_v = tid + passo * 128u;
            if constexpr (KV_FP8_ESTRITO) {
                ptr_k_fp8[passo] = resolver_ptr_k_fp8_global_g15(kv, tid_v, k_ini_cta, k_fim_cta, idx_subtipo, h_kv);
                if (ptr_k_fp8[passo] != nullptr) pf_fp8[passo] = *reinterpret_cast<const uint4*>(ptr_k_fp8[passo]);
            } else {
                ptr_k_bf16[passo] = resolver_ptr_k_bf16_g15<EH_GLOBAL>(kv, tid_v, k_ini_cta, k_fim_cta, idx_subtipo, h_kv);
                if (ptr_k_bf16[passo] != nullptr) {
                    pf_bf0[passo] = *reinterpret_cast<const uint4*>(ptr_k_bf16[passo]);
                    pf_bf1[passo] = *reinterpret_cast<const uint4*>(ptr_k_bf16[passo] + 8u);
                }
            }
        }
    }

    #pragma unroll 1
    for (uint32_t k0 = k_ini_cta; k0 < k_fim_cta; k0 += 32u) {
        // 1) Publica K[k0] nas 32 linhas swizzled de lds.kv.k
        #pragma unroll
        for (uint32_t passo = 0u; passo < 2u; ++passo) {
            const uint32_t tid_v = tid + passo * 128u;
            if constexpr (KV_FP8_ESTRITO) {
                gravar_kv_32x128_fp8_lds_swizzle_g15(pf_fp8[passo], lds.kv.k, tid_v);
            } else {
                gravar_kv_32x128_bf16_lds_swizzle_g15(pf_bf0[passo], pf_bf1[passo], lds.kv.k, tid_v);
            }
        }
        sincronizar_lds_g15();

        // 2) Dispara pré-carga global de V[k0] (ptr_k + 256) durante os 16 WMMAs de Q @ K^T e o Softmax
        uint4 v_fp8[2] = {zero4, zero4};
        uint4 v_bf0[2] = {zero4, zero4};
        uint4 v_bf1[2] = {zero4, zero4};
        #pragma unroll
        for (uint32_t passo = 0u; passo < 2u; ++passo) {
            if constexpr (KV_FP8_ESTRITO) {
                if (ptr_k_fp8[passo] != nullptr) v_fp8[passo] = *reinterpret_cast<const uint4*>(ptr_k_fp8[passo] + 256u);
            } else {
                if (ptr_k_bf16[passo] != nullptr) {
                    v_bf0[passo] = *reinterpret_cast<const uint4*>(ptr_k_bf16[passo] + 256u);
                    v_bf1[passo] = *reinterpret_cast<const uint4*>(ptr_k_bf16[passo] + 264u);
                }
            }
        }

        // 3) Q[16, 128] @ K[32, 128]^T completo na própria onda (16 WMMAs sem Split-D)
        v8f32_g15 acc_s0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        v8f32_g15 acc_s1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint32_t r_k0 = lane16;
        const uint32_t r_k1 = 16u + lane16;
        #pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const v16bf16_g15 fq = permutar_q16_metade_g15(q_par[s], metade);
            const uint32_t c0_phys = s ^ (r_k0 & 7u);
            const uint4 k0_a = *reinterpret_cast<const uint4*>(&lds.kv.k[r_k0][c0_phys * 16u]);
            const uint4 k0_b = *reinterpret_cast<const uint4*>(&lds.kv.k[r_k0][c0_phys * 16u + 8u]);
            const uint32_t uk0[8] = {k0_a.x, k0_a.y, k0_a.z, k0_a.w, k0_b.x, k0_b.y, k0_b.z, k0_b.w};
            acc_s0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fq, __builtin_bit_cast(v16bf16_g15, uk0), acc_s0);

            const uint32_t c1_phys = s ^ (r_k1 & 7u);
            const uint4 k1_a = *reinterpret_cast<const uint4*>(&lds.kv.k[r_k1][c1_phys * 16u]);
            const uint4 k1_b = *reinterpret_cast<const uint4*>(&lds.kv.k[r_k1][c1_phys * 16u + 8u]);
            const uint32_t uk1[8] = {k1_a.x, k1_a.y, k1_a.z, k1_a.w, k1_b.x, k1_b.y, k1_b.z, k1_b.w};
            acc_s1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fq, __builtin_bit_cast(v16bf16_g15, uk1), acc_s1);
        }

        // 4) Online Softmax em registradores + publicação de P[onda][16][32]
        const bool tile_interior = ((k0 + 31u) <= pos_min_cta) &&
                                   (EH_GLOBAL || (pos_max_cta < (k0 + JANELA_SWA_U)));
        const uint32_t k_pos0 = k0 + r_k0;
        const uint32_t k_pos1 = k0 + r_k1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q16 = uint32_t(2 * i) + metade;
            float s0;
            float s1;
            if (tile_interior) {
                s0 = acc_s0[i] * dimensoes_glimmer15::ESCALA_ATENCAO;
                s1 = acc_s1[i] * dimensoes_glimmer15::ESCALA_ATENCAO;
            } else {
                const uint32_t t_r = t_base + q16;
                const uint32_t pos_q_r = pos_inicial + ((t_r < tokens) ? t_r : (tokens - 1u));
                const bool v0 = (k_pos0 <= pos_q_r) && (EH_GLOBAL || ((pos_q_r - k_pos0) < JANELA_SWA_U));
                const bool v1 = (k_pos1 <= pos_q_r) && (EH_GLOBAL || ((pos_q_r - k_pos1) < JANELA_SWA_U));
                s0 = v0 ? (acc_s0[i] * dimensoes_glimmer15::ESCALA_ATENCAO) : -INFINITY;
                s1 = v1 ? (acc_s1[i] * dimensoes_glimmer15::ESCALA_ATENCAO) : -INFINITY;
            }

            float m_loc = fmaxf(s0, s1);
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                const float outro = __shfl_xor(m_loc, off, 32);
                if (outro > m_loc) m_loc = outro;
            }

            const float m_ant = m_row[i];
            const float m_novo = fmaxf(m_ant, m_loc);
            const float reesc = (m_ant == -INFINITY) ? 0.0f : expf(m_ant - m_novo);
            m_row[i] = m_novo;
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                acc_o[d][i] *= reesc;
            }

            const float p0 = tile_interior ? expf(s0 - m_novo) : ((s0 == -INFINITY) ? 0.0f : expf(s0 - m_novo));
            const float p1 = tile_interior ? expf(s1 - m_novo) : ((s1 == -INFINITY) ? 0.0f : expf(s1 - m_novo));
            float soma_p = p0 + p1;
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                soma_p += __shfl_xor(soma_p, off, 32);
            }
            l_row[i] = l_row[i] * reesc + soma_p;

            lds.p[onda][q16][r_k0] = f32_para_bf16_g15(p0);
            lds.p[onda][q16][r_k1] = f32_para_bf16_g15(p1);
        }
        sincronizar_lds_g15();

        // 5) Transpõe V[k0] em lds.kv.vt_u2[128][8] swizzled sem conflitos de banco
        #pragma unroll
        for (uint32_t passo = 0u; passo < 2u; ++passo) {
            uint4 vb0 = v_bf0[passo];
            uint4 vb1 = v_bf1[passo];
            if constexpr (KV_FP8_ESTRITO) {
                desempacotar_fp8x16_para_bf16x16_g15(v_fp8[passo], vb0, vb1);
            }
            transpor_gravar_vt_16x128_bloco4_g15(vb0, vb1, lds.kv.vt_u2, tid, passo);
        }
        sincronizar_lds_g15();

        // 6) Pré-carrega K[k0 + 32] enquanto os 16 WMMAs de P @ V consomem lds.p e lds.kv.vt_u2
        const uint32_t k_prox = k0 + 32u;
        if (k_prox < k_fim_cta) {
            #pragma unroll
            for (uint32_t passo = 0u; passo < 2u; ++passo) {
                const uint32_t tid_v = tid + passo * 128u;
                if constexpr (KV_FP8_ESTRITO) {
                    ptr_k_fp8[passo] = resolver_ptr_k_fp8_global_g15(kv, tid_v, k_prox, k_fim_cta, idx_subtipo, h_kv);
                    pf_fp8[passo] = (ptr_k_fp8[passo] != nullptr)
                        ? (*reinterpret_cast<const uint4*>(ptr_k_fp8[passo]))
                        : zero4;
                } else {
                    ptr_k_bf16[passo] = resolver_ptr_k_bf16_g15<EH_GLOBAL>(kv, tid_v, k_prox, k_fim_cta, idx_subtipo, h_kv);
                    if (ptr_k_bf16[passo] != nullptr) {
                        pf_bf0[passo] = *reinterpret_cast<const uint4*>(ptr_k_bf16[passo]);
                        pf_bf1[passo] = *reinterpret_cast<const uint4*>(ptr_k_bf16[passo] + 8u);
                    } else {
                        pf_bf0[passo] = zero4;
                        pf_bf1[passo] = zero4;
                    }
                }
            }
        }

        // 7) P[16, 32] @ V[32, 128] na exata ordem 0 ULP de d128_esp
        const uint4 p0_a = *reinterpret_cast<const uint4*>(&lds.p[onda][lane16][0]);
        const uint4 p0_b = *reinterpret_cast<const uint4*>(&lds.p[onda][lane16][8]);
        const uint32_t up0[8] = {p0_a.x, p0_a.y, p0_a.z, p0_a.w, p0_b.x, p0_b.y, p0_b.z, p0_b.w};
        const v16bf16_g15 fp0 = __builtin_bit_cast(v16bf16_g15, up0);

        const uint4 p1_a = *reinterpret_cast<const uint4*>(&lds.p[onda][lane16][16]);
        const uint4 p1_b = *reinterpret_cast<const uint4*>(&lds.p[onda][lane16][24]);
        const uint32_t up1[8] = {p1_a.x, p1_a.y, p1_a.z, p1_a.w, p1_b.x, p1_b.y, p1_b.z, p1_b.w};
        const v16bf16_g15 fp1 = __builtin_bit_cast(v16bf16_g15, up1);

        #pragma unroll
        for (uint32_t d = 0u; d < 8u; ++d) {
            const uint32_t col_d = d * 16u + lane16;
            const uint2 v0_u2[4] = {
                lds.kv.vt_u2[col_d][swizzle_vt_32_g15(col_d, 0u)],
                lds.kv.vt_u2[col_d][swizzle_vt_32_g15(col_d, 1u)],
                lds.kv.vt_u2[col_d][swizzle_vt_32_g15(col_d, 2u)],
                lds.kv.vt_u2[col_d][swizzle_vt_32_g15(col_d, 3u)],
            };
            acc_o[d] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                fp0, __builtin_bit_cast(v16bf16_g15, v0_u2), acc_o[d]);

            const uint2 v1_u2[4] = {
                lds.kv.vt_u2[col_d][swizzle_vt_32_g15(col_d, 4u)],
                lds.kv.vt_u2[col_d][swizzle_vt_32_g15(col_d, 5u)],
                lds.kv.vt_u2[col_d][swizzle_vt_32_g15(col_d, 6u)],
                lds.kv.vt_u2[col_d][swizzle_vt_32_g15(col_d, 7u)],
            };
            acc_o[d] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                fp1, __builtin_bit_cast(v16bf16_g15, v1_u2), acc_o[d]);
        }

        if (k_prox < k_fim_cta) {
            sincronizar_lds_g15();
        }
    }

    // 8) Epílogo idêntico (0 ULP)
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t q16 = uint32_t(2 * i) + metade;
        const uint32_t t_out = t_base + q16;
        if (t_out >= tokens) continue;

        const float l_tot = l_row[i];
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        uint16_t* out_head = attn_gated_out + uint64_t(t_out) * uint64_t(dimensoes_glimmer15::DIM_Q) +
                             uint64_t(h_q) * 128ull;
        if (qkv_gate_in != nullptr) {
            const uint16_t* gate_head = qkv_gate_in + uint64_t(t_out) * uint64_t(dimensoes_glimmer15::DIM_QKV_GATE) +
                                        uint64_t(dimensoes_glimmer15::DIM_Q) + uint64_t(h_q) * 128ull;
            #pragma unroll
            for (uint32_t d = 0u; d < 8u; ++d) {
                const uint32_t col_d = d * 16u + lane16;
                const float g = bf16_para_f32_g15(gate_head[col_d]);
                out_head[col_d] = f32_para_bf16_g15((acc_o[d][i] * inv_l) / (1.0f + expf(-g)));
            }
        } else {
            #pragma unroll
            for (uint32_t d = 0u; d < 8u; ++d) {
                out_head[d * 16u + lane16] = f32_para_bf16_g15(acc_o[d][i] * inv_l);
            }
        }
    }
}

template <bool EH_GLOBAL, bool KV_FP8_ESTRITO>
__global__ __launch_bounds__(128, 4)
inline void glimmer15_atencao_gqa16_wmma_d128_q4_esp(
    const uint16_t* __restrict__ q_norm,
    const uint16_t* __restrict__ qkv_gate_in,
    VisaoKVHibridoG15Dev kv,
    uint16_t* __restrict__ attn_gated_out,
    uint32_t tokens,
    uint32_t pos_inicial,
    uint32_t idx_subtipo
) {
    __shared__ LDSAtencaoFullD128Q4G15 lds;
    const uint32_t num_blocos_q = (tokens + 15u) / 16u;
    executar_cta_atencao_full_d128_q4_g15<EH_GLOBAL, KV_FP8_ESTRITO>(
        q_norm, qkv_gate_in, kv, attn_gated_out, tokens, pos_inicial, idx_subtipo,
        blockIdx.x, num_blocos_q, lds);
}

/**
 * Kernel `Full-D128` de alta ocupação (`Q_POR_CTA = 4`, `Block = 128`, `13,0 KiB <= 16 KiB` LDS -> `4` CTAs/WGP = `80`
 * CTAs simultâneos) para prefill curto coalescido (`bloco_lote`, `2 <= K <= 4`, `total_blocos_q <= 16`).
 *
 * @tparam EH_GLOBAL verdadeiro nas `13` camadas globais NoPE paginadas, falso nas `39` camadas locais `SWA-2048`
 * @tparam KV_FP8_ESTRITO verdadeiro quando `EH_GLOBAL && formato_global == FP8_E4M3`
 * @param q_norm `[M_total, 4096]` BF16 consultas concatenadas normalizadas (`* 3.87`) e rotacionadas
 * @param qkv_gate_in `[M_total, 8704]` BF16 concatenado (`nullptr` grava `attn_out` puro para sobrepor `attn_gate` na NPU)
 * @param mapa descritor leve por valor particionando os blocos `BQ = 16` por vaga
 * @param attn_gated_out `[M_total, 4096]` BF16 saída concatenada
 * @param idx_subtipo `0..12` (global) ou `0..38` (local)
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(bloco_q_offset[n_vagas], 8)`, Block: `(128)` (`0 ULP` e `0 B/lane` de Scratch/spill nas 3 ISAs).
 */
template <bool EH_GLOBAL, bool KV_FP8_ESTRITO>
__global__ __launch_bounds__(128, 4)
inline void glimmer15_atencao_gqa16_wmma_d128_q4_prefill_lote_esp(
    const uint16_t* __restrict__ q_norm,
    const uint16_t* __restrict__ qkv_gate_in,
    MapaPrefillLoteG15 mapa,
    uint16_t* __restrict__ attn_gated_out,
    uint32_t idx_subtipo
) {
    const uint32_t total_blocos = (mapa.n_vagas <= MAX_VAGAS_LOTE_G15) ? mapa.bloco_q_offset[mapa.n_vagas] : 0u;
    if (blockIdx.x >= total_blocos) return;

    uint32_t bx_local = 0u;
    uint32_t num_blocos_q = 0u;
    uint32_t m_ini = 0u;
    uint32_t tokens = 0u;
    uint32_t pos_inicial = 0u;
    VisaoKVHibridoG15Dev kv{};
    resolver_bloco_q_prefill_lote_g15(
        mapa, blockIdx.x, bx_local, num_blocos_q, m_ini, tokens, pos_inicial, kv);

    __shared__ LDSAtencaoFullD128Q4G15 lds;
    const uint16_t* q_vaga = q_norm + uint64_t(m_ini) * uint64_t(dimensoes_glimmer15::DIM_Q);
    const uint16_t* qkv_vaga = (qkv_gate_in != nullptr)
        ? (qkv_gate_in + uint64_t(m_ini) * uint64_t(dimensoes_glimmer15::DIM_QKV_GATE))
        : nullptr;
    uint16_t* out_vaga = attn_gated_out + uint64_t(m_ini) * uint64_t(dimensoes_glimmer15::DIM_Q);

    executar_cta_atencao_full_d128_q4_g15<EH_GLOBAL, KV_FP8_ESTRITO>(
        q_vaga, qkv_vaga, kv, out_vaga, tokens, pos_inicial, idx_subtipo,
        bx_local, num_blocos_q, lds);
}

/**
 * Seleciona e despacha o kernel ótimo de atenção híbrida Gated `GQA 16:1` WMMA conforme o lote `tokens`.
 *
 * @param q_norm_in `[tokens, 4096]` BF16 consultas normalizadas (`* 3.87`) e rotacionadas
 * @param qkv_gate_in `[tokens, 8704]` BF16 buffer contendo `gate_proj` em `[4096 .. 8192)` (`nullptr` para gravar
 *   `attn_out` puro sem aplicar `sigmoid(gate)`)
 * @param kv descritor device do cache KV híbrido da vaga
 * @param attn_gated_out `[tokens, 4096]` BF16 saída `attn_out * sigmoid(gate)` (ou `attn_out` puro se `qkv_gate_in == nullptr`)
 * @param tokens quantidade `M` de tokens de consulta
 * @param pos_inicial posição absoluta na sequência do token `t = 0`
 * @param eh_global verdadeiro nas 13 camadas globais NoPE, falso nas 39 camadas locais SWA-2048
 * @param idx_sub índice denso da subcamada (`0..12` global ou `0..38` local)
 * @param stream stream HIP de execução
 * @return void
 * @throws std::runtime_error em inglês caso `hipGetLastError()` acuse erro no lançamento
 * @llmdoc Usa `glimmer15_atencao_gqa16_wmma_m16` para `tokens <= 16`, `glimmer15_atencao_gqa16_wmma_d128_q4_esp`
 *   (`Q_POR_CTA = 4`, `13,0 KiB <= 16 KiB` LDS -> `4` CTAs/WGP = `80` CTAs simultâneos) para `17 <= tokens <= 256`
 *   (saturando todos os `20` WGPs em prompts curtos e caudas `32k+`) e `glimmer15_atencao_gqa16_wmma_d128_esp`
 *   (`Q_POR_CTA = 8`, `2` barreiras LDS por `32` tokens KV) para `tokens > 256`, mantendo `0 ULP` entre os 3 caminhos.
 */
inline void lancar_atencao_gqa16_wmma_g15(
    const uint16_t* q_norm_in,
    const uint16_t* qkv_gate_in,
    VisaoKVHibridoG15Dev kv,
    uint16_t* attn_gated_out,
    uint32_t tokens,
    uint32_t pos_inicial,
    bool eh_global,
    uint32_t idx_sub,
    hipStream_t stream
) {
    if (tokens == 0u) return;
    if (tokens <= 16u) {
        glimmer15_atencao_gqa16_wmma_m16<<<dim3(2u, tokens), dim3(128u), 0u, stream>>>(
            q_norm_in, qkv_gate_in, kv, attn_gated_out, tokens, pos_inicial, eh_global, idx_sub);
    } else if (tokens <= 256u) {
        const dim3 grade((tokens + 15u) / 16u, 8u);
        if (eh_global) {
            if (kv.formato_global == FormatoKVGlobalGlimmer15::FP8_E4M3) {
                glimmer15_atencao_gqa16_wmma_d128_q4_esp<true, true><<<grade, dim3(128u), 0u, stream>>>(
                    q_norm_in, qkv_gate_in, kv, attn_gated_out, tokens, pos_inicial, idx_sub);
            } else {
                glimmer15_atencao_gqa16_wmma_d128_q4_esp<true, false><<<grade, dim3(128u), 0u, stream>>>(
                    q_norm_in, qkv_gate_in, kv, attn_gated_out, tokens, pos_inicial, idx_sub);
            }
        } else {
            glimmer15_atencao_gqa16_wmma_d128_q4_esp<false, false><<<grade, dim3(128u), 0u, stream>>>(
                q_norm_in, qkv_gate_in, kv, attn_gated_out, tokens, pos_inicial, idx_sub);
        }
    } else {
        const dim3 grade((tokens + 15u) / 16u, 4u);
        if (eh_global) {
            if (kv.formato_global == FormatoKVGlobalGlimmer15::FP8_E4M3) {
                glimmer15_atencao_gqa16_wmma_d128_esp<true, true><<<grade, dim3(256u), 0u, stream>>>(
                    q_norm_in, qkv_gate_in, kv, attn_gated_out, tokens, pos_inicial, idx_sub);
            } else {
                glimmer15_atencao_gqa16_wmma_d128_esp<true, false><<<grade, dim3(256u), 0u, stream>>>(
                    q_norm_in, qkv_gate_in, kv, attn_gated_out, tokens, pos_inicial, idx_sub);
            }
        } else {
            glimmer15_atencao_gqa16_wmma_d128_esp<false, false><<<grade, dim3(256u), 0u, stream>>>(
                q_norm_in, qkv_gate_in, kv, attn_gated_out, tokens, pos_inicial, idx_sub);
        }
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        throw std::runtime_error(
            std::string("Failed to launch GQA16 WMMA attention kernel: ") + hipGetErrorString(err));
    }
}

/**
 * Despacha a atenção híbrida Gated `GQA 16:1` WMMA para prefill curto coalescido (`bloco_lote`, `2 <= K <= 4`,
 * `M_total <= 2048`), preservando `16×` de reúso KV em LDS para vagas com `tokens_b > 16` e paridade exata `0 ULP`
 * frente ao prefill individual `lancar_atencao_gqa16_wmma_g15` em todos os comprimentos.
 *
 * @param q_norm_in `[M_total, 4096]` BF16 consultas concatenadas normalizadas (`* 3.87`) e rotacionadas
 * @param qkv_gate_in `[M_total, 8704]` BF16 concatenado (`nullptr` grava `attn_out` puro para overlap de `attn_gate` na NPU)
 * @param mapa descritor leve por valor mapeando os blocos `BQ = 16` e fatias de cada vaga
 * @param attn_gated_out `[M_total, 4096]` BF16 saída concatenada
 * @param eh_global verdadeiro nas 13 camadas globais NoPE, falso nas 39 camadas locais SWA-2048
 * @param idx_sub índice denso da subcamada (`0..12` global ou `0..38` local)
 * @param stream stream HIP de execução
 * @return void
 * @throws std::runtime_error em inglês caso `hipGetLastError()` acuse erro no lançamento
 * @llmdoc Vagas eventuais com `tokens_b <= 16` executam `glimmer15_atencao_gqa16_wmma_m16` sobre sua fatia; vagas com
 *   `tokens_b > 16` são fundidas em um único lançamento `d128_q4_prefill_lote_esp` (`total_blocos_q <= 16`) ou
 *   `d128_prefill_lote_esp` (`total_blocos_q > 16`).
 */
inline void lancar_atencao_gqa16_wmma_prefill_lote_g15(
    const uint16_t* q_norm_in,
    const uint16_t* qkv_gate_in,
    const MapaPrefillLoteG15& mapa,
    uint16_t* attn_gated_out,
    bool eh_global,
    uint32_t idx_sub,
    hipStream_t stream
) {
    if (mapa.n_vagas == 0u || mapa.n_vagas > MAX_VAGAS_LOTE_G15) return;

    for (uint32_t b = 0u; b < mapa.n_vagas; ++b) {
        const uint32_t tok_b = mapa.tokens_vaga[b];
        if (tok_b > 0u && tok_b <= 16u) {
            const uint32_t m_off = mapa.m_ini[b];
            const VisaoKVHibridoG15Dev kv_b{
                mapa.anel_local_bf16[b],
                mapa.pool_global_bytes,
                mapa.tabela_paginas[b],
                mapa.max_paginas_vaga[b],
                mapa.formato_global,
            };
            const uint16_t* q_b = q_norm_in + uint64_t(m_off) * uint64_t(dimensoes_glimmer15::DIM_Q);
            const uint16_t* qkv_b = (qkv_gate_in != nullptr)
                ? (qkv_gate_in + uint64_t(m_off) * uint64_t(dimensoes_glimmer15::DIM_QKV_GATE))
                : nullptr;
            uint16_t* out_b = attn_gated_out + uint64_t(m_off) * uint64_t(dimensoes_glimmer15::DIM_Q);
            glimmer15_atencao_gqa16_wmma_m16<<<dim3(2u, tok_b), dim3(128u), 0u, stream>>>(
                q_b, qkv_b, kv_b, out_b, tok_b, mapa.pos_inicial[b], eh_global, idx_sub);
        }
    }

    const uint32_t total_blocos_q = mapa.bloco_q_offset[mapa.n_vagas];
    if (total_blocos_q > 0u) {
        if (total_blocos_q <= 16u) {
            const dim3 grade(total_blocos_q, 8u);
            if (eh_global) {
                if (mapa.formato_global == FormatoKVGlobalGlimmer15::FP8_E4M3) {
                    glimmer15_atencao_gqa16_wmma_d128_q4_prefill_lote_esp<true, true><<<grade, dim3(128u), 0u, stream>>>(
                        q_norm_in, qkv_gate_in, mapa, attn_gated_out, idx_sub);
                } else {
                    glimmer15_atencao_gqa16_wmma_d128_q4_prefill_lote_esp<true, false><<<grade, dim3(128u), 0u, stream>>>(
                        q_norm_in, qkv_gate_in, mapa, attn_gated_out, idx_sub);
                }
            } else {
                glimmer15_atencao_gqa16_wmma_d128_q4_prefill_lote_esp<false, false><<<grade, dim3(128u), 0u, stream>>>(
                    q_norm_in, qkv_gate_in, mapa, attn_gated_out, idx_sub);
            }
        } else {
            const dim3 grade(total_blocos_q, 4u);
            if (eh_global) {
                if (mapa.formato_global == FormatoKVGlobalGlimmer15::FP8_E4M3) {
                    glimmer15_atencao_gqa16_wmma_d128_prefill_lote_esp<true, true><<<grade, dim3(256u), 0u, stream>>>(
                        q_norm_in, qkv_gate_in, mapa, attn_gated_out, idx_sub);
                } else {
                    glimmer15_atencao_gqa16_wmma_d128_prefill_lote_esp<true, false><<<grade, dim3(256u), 0u, stream>>>(
                        q_norm_in, qkv_gate_in, mapa, attn_gated_out, idx_sub);
                }
            } else {
                glimmer15_atencao_gqa16_wmma_d128_prefill_lote_esp<false, false><<<grade, dim3(256u), 0u, stream>>>(
                    q_norm_in, qkv_gate_in, mapa, attn_gated_out, idx_sub);
            }
        }
    }

    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        throw std::runtime_error(
            std::string("Failed to launch batched prefill GQA16 WMMA attention kernel: ") + hipGetErrorString(err));
    }
}

/**
 * Versão vetorizada multi-vaga (`B = 2..4`, `M_total <= 2048`) de `glimmer15_preparar_qkv_cache_m16`: aplica `qk_norm`
 * (`eps = 1e-5`, `* 3.87` em `Q`), `RoPE` NeoX (`theta = 500.000`) com a posição absoluta exata da vaga `b` nas `39`
 * camadas locais e grava `(K, V)` estritamente no anel `SWA-2048` ou nas páginas `Global NoPE` da vaga `b`.
 *
 * @param qkv_gate_in `[m_total, 8704]` BF16 buffer fundido concatenado
 * @param q_norm_out `[m_total, 4096]` BF16 consultas normalizadas e rotacionadas
 * @param mapa descritor leve por valor mapeando cada linha `r` para sua vaga `b`
 * @param eh_global verdadeiro nas 13 camadas globais (`NoPE`), falso nas 39 locais (`RoPE` + `SWA-2048`)
 * @param idx_subtipo `0..12` se `eh_global`, `0..38` se local
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(34, m_total)`, Block: `(64)` (`0 ULP` bit a bit idêntico ao caminho `B = 1`, `0 B/lane` scratch/spill).
 */
__global__ __launch_bounds__(64, 8)
inline void glimmer15_preparar_qkv_cache_lote_g15(
    const uint16_t* __restrict__ qkv_gate_in,
    uint16_t* __restrict__ q_norm_out,
    MapaLoteVerifyG15 mapa,
    bool eh_global,
    uint32_t idx_subtipo
) {
    const uint32_t item = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t m_total = (mapa.n_vagas <= MAX_VAGAS_LOTE_G15) ? mapa.m_offset[mapa.n_vagas] : 0u;
    if (r >= m_total || item >= 34u) return;

    uint32_t pos_abs = 0u;
    VisaoKVHibridoG15Dev kv{};
    resolver_vaga_verify_g15(mapa, r, pos_abs, kv);

    constexpr uint32_t STRIDE_IN = uint32_t(dimensoes_glimmer15::DIM_QKV_GATE);
    constexpr uint32_t OFF_K = uint32_t(dimensoes_glimmer15::DIM_Q + dimensoes_glimmer15::DIM_GATE);
    constexpr uint32_t OFF_V = OFF_K + uint32_t(dimensoes_glimmer15::DIM_KV);

    const uint16_t* base_tok = qkv_gate_in + uint64_t(r) * STRIDE_IN;
    const bool eh_q = (item < 32u);
    const uint32_t h_idx = eh_q ? item : (item - 32u);
    const uint16_t* vetor_in = eh_q ? (base_tok + h_idx * 128u) : (base_tok + OFF_K + h_idx * 128u);

    const float x0 = bf16_para_f32_g15(vetor_in[tid]);
    const float x1 = bf16_para_f32_g15(vetor_in[tid + 64u]);
    float s2 = fmaf(x0, x0, x1 * x1);
    s2 = somar_onda32_g15(s2);

    __shared__ float lds_s2[2];
    if ((tid & 31u) == 0u) lds_s2[tid >> 5] = s2;
    __syncthreads();
    const float inv_rms = rsqrtf((lds_s2[0] + lds_s2[1]) * (1.0f / 128.0f) + dimensoes_glimmer15::RMS_NORM_EPS);
    const float ganho = eh_q ? (inv_rms * dimensoes_glimmer15::QK_SCALE_FACTOR) : inv_rms;

    float y0 = x0 * ganho;
    float y1 = x1 * ganho;

    if (!eh_global) {
        constexpr float LOG2_ROPE_THETA_LOCAL = 18.931568569324174f;
        const float inv_freq = exp2f(-float(2u * tid) * (LOG2_ROPE_THETA_LOCAL * (1.0f / 128.0f)));
        const float ang = float(pos_abs) * inv_freq;
        float s = 0.0f;
        float c = 0.0f;
        __sincosf(ang, &s, &c);
        const float r0 = fmaf(y0, c, -y1 * s);
        const float r1 = fmaf(y1, c,  y0 * s);
        y0 = r0;
        y1 = r1;
    }

    if (eh_q) {
        uint16_t* q_dst = q_norm_out + uint64_t(r) * uint64_t(dimensoes_glimmer15::DIM_Q) + h_idx * 128u;
        q_dst[tid]       = f32_para_bf16_g15(y0);
        q_dst[tid + 64u] = f32_para_bf16_g15(y1);
        return;
    }

    const uint16_t* v_in = base_tok + OFF_V + h_idx * 128u;
    const uint16_t v0_bf16 = v_in[tid];
    const uint16_t v1_bf16 = v_in[tid + 64u];

    if (!eh_global) {
        const uint32_t slot_anel = pos_abs % uint32_t(dimensoes_glimmer15::ANEL_SWA);
        uint16_t* k_dst = ptr_anel_local_g15(kv, idx_subtipo, slot_anel, 0u, h_idx);
        uint16_t* v_dst = ptr_anel_local_g15(kv, idx_subtipo, slot_anel, 1u, h_idx);
        k_dst[tid]       = f32_para_bf16_g15(y0);
        k_dst[tid + 64u] = f32_para_bf16_g15(y1);
        v_dst[tid]       = v0_bf16;
        v_dst[tid + 64u] = v1_bf16;
    } else {
        const uint32_t pag_log = pos_abs / uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);
        const uint32_t off_pag = pos_abs % uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);
        if (pag_log >= kv.max_paginas_vaga) return;
        const int32_t pag_fis = kv.tabela_paginas_vaga[pag_log];
        if (pag_fis < 0) return;
        const uint64_t off_k = offset_pool_global_g15(uint32_t(pag_fis), idx_subtipo, off_pag, 0u, h_idx);
        const uint64_t off_v = offset_pool_global_g15(uint32_t(pag_fis), idx_subtipo, off_pag, 1u, h_idx);
        if (kv.formato_global == FormatoKVGlobalGlimmer15::FP8_E4M3) {
            kv.pool_global_bytes[off_k + tid]       = f32_para_fp8_e4m3_g15(y0);
            kv.pool_global_bytes[off_k + tid + 64u] = f32_para_fp8_e4m3_g15(y1);
            kv.pool_global_bytes[off_v + tid]       = f32_para_fp8_e4m3_g15(bf16_para_f32_g15(v0_bf16));
            kv.pool_global_bytes[off_v + tid + 64u] = f32_para_fp8_e4m3_g15(bf16_para_f32_g15(v1_bf16));
        } else {
            auto* pool_bf16 = reinterpret_cast<uint16_t*>(kv.pool_global_bytes);
            pool_bf16[off_k + tid]       = f32_para_bf16_g15(y0);
            pool_bf16[off_k + tid + 64u] = f32_para_bf16_g15(y1);
            pool_bf16[off_v + tid]       = v0_bf16;
            pool_bf16[off_v + tid + 64u] = v1_bf16;
        }
    }
}

/**
 * Atenção FlashAttention-2 Gated `GQA 16:1` WMMA `16×16×16` multi-vaga (`B = 2..4`, `M_total <= 64`), onde cada CTA
 * `(h_kv, r)` preenche `100%` do ladrilho WMMA com as `16` cabeças `Q` da cabeça `KV` `h_kv` da linha `r` e atende
 * estritamente ao cache KV `[kv_ini .. pos_base[b] + r_local]` da vaga `b` (zero vazamento entre vagas, `0 ULP`
 * bit a bit idêntico ao caminho `B = 1` `glimmer15_atencao_gqa16_wmma_m16`!).
 *
 * @param q_norm `[m_total, 4096]` BF16 consultas normalizadas (`* 3.87`) e rotacionadas
 * @param qkv_gate_in `[m_total, 8704]` BF16 usado para ler `gate_proj` em `[4096 .. 8192)` no epílogo fundido
 * @param mapa descritor leve por valor mapeando cada linha `r` para sua vaga `b`
 * @param attn_gated_out `[m_total, 4096]` BF16 saída `attn_out * sigmoid(gate)`
 * @param eh_global verdadeiro nas 13 camadas globais, falso nas 39 camadas locais `SWA-2048`
 * @param idx_subtipo `0..12` se `eh_global`, `0..38` se local
 * @return void
 * @throws Não lança (kernel `__global__`).
 * @llmdoc Grid: `(2, m_total)` (`<= 128` CTAs <= `160` slots simultâneos em `20` WGPs, pois `LDS = 13.248 B <= 16 KiB` ->
 *   `1` única onda de hardware mesmo em `M_total = 64`!), Block: `(128)`, `0 ULP` e `0 B/lane` scratch/spill nas 3 ISAs.
 */
__global__ __launch_bounds__(128, 8)
inline void glimmer15_atencao_gqa16_wmma_lote_g15(
    const uint16_t* __restrict__ q_norm,
    const uint16_t* __restrict__ qkv_gate_in,
    MapaLoteVerifyG15 mapa,
    uint16_t* __restrict__ attn_gated_out,
    bool eh_global,
    uint32_t idx_subtipo
) {
    const uint32_t h_kv = blockIdx.x;
    const uint32_t r_tok = blockIdx.y;
    const uint32_t m_total = (mapa.n_vagas <= MAX_VAGAS_LOTE_G15) ? mapa.m_offset[mapa.n_vagas] : 0u;
    if (h_kv >= 2u || r_tok >= m_total) return;

    uint32_t pos_q = 0u;
    VisaoKVHibridoG15Dev kv{};
    resolver_vaga_verify_g15(mapa, r_tok, pos_q, kv);

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t kv_meia = onda & 1u;
    const uint32_t d_meia = onda >> 1;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t metade = lane >> 4;
    const uint32_t r_sub = tid >> 3;
    const uint32_t c0 = (tid & 7u) * 16u;

    const uint32_t kv_ini = (!eh_global && pos_q >= uint32_t(dimensoes_glimmer15::JANELA_SWA))
        ? (pos_q + 1u - uint32_t(dimensoes_glimmer15::JANELA_SWA))
        : 0u;
    const uint32_t kv_fim = pos_q + 1u;
    const bool kv_eh_fp8 = eh_global && (kv.formato_global == FormatoKVGlobalGlimmer15::FP8_E4M3);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    __shared__ LDSAtencaoM16G15 lds;

    uint32_t q_par[4][4];
    {
        const uint16_t* q_row = q_norm + uint64_t(r_tok) * uint64_t(dimensoes_glimmer15::DIM_Q) +
                                (h_kv * 16u + lane16) * 128u + d_meia * 64u + metade * 8u;
        #pragma unroll
        for (uint32_t sb = 0u; sb < 4u; ++sb) {
            const uint4 vq = *reinterpret_cast<const uint4*>(q_row + sb * 16u);
            q_par[sb][0] = vq.x;
            q_par[sb][1] = vq.y;
            q_par[sb][2] = vq.z;
            q_par[sb][3] = vq.w;
        }
    }
    if (tid < 16u) {
        lds.m[tid] = -INFINITY;
        lds.l[tid] = 0.0f;
    }
    barreira_lds_g15();

    v8f32_g15 acc_o0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32_g15 acc_o1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t s0 = kv_ini; s0 < kv_fim; s0 += 32u) {
        const bool tile_interior = (s0 + 32u <= kv_fim);

        const uint8_t* ptr_v_fp8[2] = {nullptr, nullptr};
        const uint16_t* ptr_v_bf16[2] = {nullptr, nullptr};
        #pragma unroll
        for (uint32_t passo = 0u; passo < 2u; ++passo) {
            const uint32_t r = passo * 16u + r_sub;
            const uint32_t pos_kv = s0 + r;
            uint4 out0 = zero4;
            uint4 out1 = zero4;
            if (pos_kv < kv_fim) {
                if (!eh_global) {
                    const uint32_t slot = pos_kv & (uint32_t(dimensoes_glimmer15::ANEL_SWA) - 1u);
                    const uint16_t* src_k = ptr_anel_local_g15(kv, idx_subtipo, slot, 0u, h_kv) + c0;
                    out0 = *reinterpret_cast<const uint4*>(src_k);
                    out1 = *reinterpret_cast<const uint4*>(src_k + 8u);
                    ptr_v_bf16[passo] = src_k + 256u;
                } else {
                    const uint32_t pag_log = pos_kv / uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);
                    const uint32_t off_pag = pos_kv % uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);
                    const int32_t pag_fis = (pag_log < kv.max_paginas_vaga) ? kv.tabela_paginas_vaga[pag_log] : -1;
                    if (pag_fis >= 0) {
                        const uint64_t off = offset_pool_global_g15(uint32_t(pag_fis), idx_subtipo, off_pag, 0u, h_kv) + c0;
                        if (kv_eh_fp8) {
                            const uint8_t* src_k8 = kv.pool_global_bytes + off;
                            desempacotar_fp8x16_para_bf16x16_g15(*reinterpret_cast<const uint4*>(src_k8), out0, out1);
                            ptr_v_fp8[passo] = src_k8 + 256u;
                        } else {
                            const uint16_t* src_k16 = reinterpret_cast<const uint16_t*>(kv.pool_global_bytes) + off;
                            out0 = *reinterpret_cast<const uint4*>(src_k16);
                            out1 = *reinterpret_cast<const uint4*>(src_k16 + 8u);
                            ptr_v_bf16[passo] = src_k16 + 256u;
                        }
                    }
                }
            }
            uint16_t* dst_k = &lds.kv.k[r][c0];
            *reinterpret_cast<uint4*>(dst_k)      = out0;
            *reinterpret_cast<uint4*>(dst_k + 8u) = out1;
        }
        barreira_lds_g15();

        uint4 v_pf0[2] = {zero4, zero4};
        uint4 v_pf1[2] = {zero4, zero4};
        if (kv_eh_fp8) {
            if (ptr_v_fp8[0] != nullptr) v_pf0[0] = *reinterpret_cast<const uint4*>(ptr_v_fp8[0]);
            if (ptr_v_fp8[1] != nullptr) v_pf0[1] = *reinterpret_cast<const uint4*>(ptr_v_fp8[1]);
        } else {
            if (ptr_v_bf16[0] != nullptr) {
                v_pf0[0] = *reinterpret_cast<const uint4*>(ptr_v_bf16[0]);
                v_pf1[0] = *reinterpret_cast<const uint4*>(ptr_v_bf16[0] + 8u);
            }
            if (ptr_v_bf16[1] != nullptr) {
                v_pf0[1] = *reinterpret_cast<const uint4*>(ptr_v_bf16[1]);
                v_pf1[1] = *reinterpret_cast<const uint4*>(ptr_v_bf16[1] + 8u);
            }
        }

        v8f32_g15 acc_s = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        {
            const uint32_t kv_onda = kv_meia * 16u;
            const uint32_t d_base = d_meia * 64u;
            #pragma unroll
            for (uint32_t sb = 0u; sb < 4u; ++sb) {
                const uint32_t k0 = d_base + sb * 16u;
                const v16bf16_g15 fa = permutar_q16_metade_g15(q_par[sb], metade);
                const uint4 kb[2] = {
                    *reinterpret_cast<const uint4*>(&lds.kv.k[kv_onda + lane16][k0]),
                    *reinterpret_cast<const uint4*>(&lds.kv.k[kv_onda + lane16][k0 + 8u]),
                };
                const auto fb = __builtin_bit_cast(v16bf16_g15, kb);
                acc_s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa, fb, acc_s);
            }
            if (d_meia != 0u) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    lds.sp.s_hi[kv_meia][i][lane] = acc_s[i];
                }
            }
        }
        barreira_lds_g15();

        if (d_meia == 0u) {
            const uint32_t kv_col = kv_meia * 16u + lane16;
            if (tile_interior) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t q_row = uint32_t(2 * i) + metade;
                    lds.s[q_row][kv_col] =
                        (acc_s[i] + lds.sp.s_hi[kv_meia][i][lane]) * dimensoes_glimmer15::ESCALA_ATENCAO;
                }
            } else {
                const bool valido = (s0 + kv_col) < kv_fim;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t q_row = uint32_t(2 * i) + metade;
                    lds.s[q_row][kv_col] = valido
                        ? ((acc_s[i] + lds.sp.s_hi[kv_meia][i][lane]) * dimensoes_glimmer15::ESCALA_ATENCAO)
                        : -INFINITY;
                }
            }
        }
        barreira_lds_g15();

        {
            const uint32_t q = tid >> 3;
            const uint32_t sub = tid & 7u;
            const uint32_t c_base = sub * 4u;
            const float m_ant = lds.m[q];

            const float4 sv = *reinterpret_cast<const float4*>(&lds.s[q][c_base]);
            const float sc[4] = {sv.x, sv.y, sv.z, sv.w};
            float m_sub = m_ant;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (sc[j] > m_sub) m_sub = sc[j];
            }
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                const float outro = __shfl_xor(m_sub, off, 32);
                if (outro > m_sub) m_sub = outro;
            }
            const float m_novo = m_sub;
            const float reesc = (m_ant == -INFINITY) ? 0.0f : expf(m_ant - m_novo);

            float l_parcial = 0.0f;
            uint16_t p_loc[4];
            if (tile_interior) {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const float p = expf(sc[j] - m_novo);
                    l_parcial += p;
                    p_loc[j] = f32_para_bf16_g15(p);
                }
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const float p = (sc[j] == -INFINITY) ? 0.0f : expf(sc[j] - m_novo);
                    l_parcial += p;
                    p_loc[j] = f32_para_bf16_g15(p);
                }
            }
            *reinterpret_cast<uint2*>(&lds.sp.p[q][c_base]) = make_uint2(
                empacotar_bf16x2_g15(p_loc[0], p_loc[1]),
                empacotar_bf16x2_g15(p_loc[2], p_loc[3]));
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                l_parcial += __shfl_xor(l_parcial, off, 32);
            }
            if (sub == 0u) {
                lds.m[q] = m_novo;
                lds.l[q] = lds.l[q] * reesc + l_parcial;
                lds.reescala[q] = reesc;
            }
        }

        #pragma unroll
        for (uint32_t passo = 0u; passo < 2u; ++passo) {
            uint4 vb0 = v_pf0[passo];
            uint4 vb1 = v_pf1[passo];
            if (kv_eh_fp8) {
                desempacotar_fp8x16_para_bf16x16_g15(vb0, vb0, vb1);
            }
            transpor_gravar_vt_16x128_bloco4_g15(vb0, vb1, lds.kv.vt, tid, passo);
        }
        barreira_lds_g15();

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float r_q = lds.reescala[uint32_t(2 * i) + metade];
            acc_o0[i] *= r_q;
            acc_o1[i] *= r_q;
        }
        const uint32_t col_d0 = onda * 32u + lane16;
        const uint32_t col_d1 = onda * 32u + 16u + lane16;
        #pragma unroll
        for (uint32_t sub_kv = 0u; sub_kv < 2u; ++sub_kv) {
            const uint32_t kv_base = sub_kv * 16u;
            const uint32_t p4_base = sub_kv * 4u;
            const uint4 pa[2] = {
                *reinterpret_cast<const uint4*>(&lds.sp.p[lane16][kv_base]),
                *reinterpret_cast<const uint4*>(&lds.sp.p[lane16][kv_base + 8u]),
            };
            const uint2 v0_u2[4] = {
                lds.kv.vt[col_d0][swizzle_vt_32_g15(col_d0, p4_base + 0u)],
                lds.kv.vt[col_d0][swizzle_vt_32_g15(col_d0, p4_base + 1u)],
                lds.kv.vt[col_d0][swizzle_vt_32_g15(col_d0, p4_base + 2u)],
                lds.kv.vt[col_d0][swizzle_vt_32_g15(col_d0, p4_base + 3u)],
            };
            const uint2 v1_u2[4] = {
                lds.kv.vt[col_d1][swizzle_vt_32_g15(col_d1, p4_base + 0u)],
                lds.kv.vt[col_d1][swizzle_vt_32_g15(col_d1, p4_base + 1u)],
                lds.kv.vt[col_d1][swizzle_vt_32_g15(col_d1, p4_base + 2u)],
                lds.kv.vt[col_d1][swizzle_vt_32_g15(col_d1, p4_base + 3u)],
            };
            const auto fp  = __builtin_bit_cast(v16bf16_g15, pa);
            const auto fv0 = __builtin_bit_cast(v16bf16_g15, v0_u2);
            const auto fv1 = __builtin_bit_cast(v16bf16_g15, v1_u2);
            acc_o0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fp, fv0, acc_o0);
            acc_o1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fp, fv1, acc_o1);
        }
        barreira_lds_g15();
    }

    uint16_t* out_tok = attn_gated_out + uint64_t(r_tok) * uint64_t(dimensoes_glimmer15::DIM_Q) + h_kv * 16u * 128u;
    const uint32_t d0 = onda * 32u + lane16;
    const uint32_t d1 = onda * 32u + 16u + lane16;
    if (qkv_gate_in != nullptr) {
        const uint16_t* gate_tok = qkv_gate_in + uint64_t(r_tok) * uint64_t(dimensoes_glimmer15::DIM_QKV_GATE) +
                                   uint64_t(dimensoes_glimmer15::DIM_Q) + h_kv * 16u * 128u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q16 = uint32_t(2 * i) + metade;
            const float inv_l = (lds.l[q16] > 0.0f) ? (1.0f / lds.l[q16]) : 0.0f;
            const float g0 = bf16_para_f32_g15(gate_tok[q16 * 128u + d0]);
            const float g1 = bf16_para_f32_g15(gate_tok[q16 * 128u + d1]);
            const float sig0 = 1.0f / (1.0f + expf(-g0));
            const float sig1 = 1.0f / (1.0f + expf(-g1));
            out_tok[q16 * 128u + d0] = f32_para_bf16_g15((acc_o0[i] * inv_l) * sig0);
            out_tok[q16 * 128u + d1] = f32_para_bf16_g15((acc_o1[i] * inv_l) * sig1);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q16 = uint32_t(2 * i) + metade;
            const float inv_l = (lds.l[q16] > 0.0f) ? (1.0f / lds.l[q16]) : 0.0f;
            out_tok[q16 * 128u + d0] = f32_para_bf16_g15(acc_o0[i] * inv_l);
            out_tok[q16 * 128u + d1] = f32_para_bf16_g15(acc_o1[i] * inv_l);
        }
    }
}

/**
 * Despacha a atenção híbrida Gated `GQA 16:1` WMMA multi-vaga (`B = 2..4`, `M_total <= 64`).
 *
 * @param q_norm_in `[m_total, 4096]` BF16 consultas normalizadas (`* 3.87`) e rotacionadas
 * @param qkv_gate_in `[m_total, 8704]` BF16 buffer contendo `gate_proj` em `[4096 .. 8192)`
 * @param mapa descritor por valor mapeando cada linha para sua vaga
 * @param attn_gated_out `[m_total, 4096]` BF16 saída `attn_out * sigmoid(gate)`
 * @param eh_global verdadeiro nas 13 camadas globais NoPE, falso nas 39 locais SWA-2048
 * @param idx_sub índice denso da subcamada (`0..12` global ou `0..38` local)
 * @param stream stream HIP de execução
 * @return void
 * @throws std::runtime_error em inglês caso `hipGetLastError()` acuse erro no lançamento
 * @llmdoc Roda em `1` única onda de hardware (`<= 128` CTAs) nos `20` WGPs da `gfx1151` com paridade `0 ULP`.
 */
inline void lancar_atencao_gqa16_wmma_lote_g15(
    const uint16_t* q_norm_in,
    const uint16_t* qkv_gate_in,
    const MapaLoteVerifyG15& mapa,
    uint16_t* attn_gated_out,
    bool eh_global,
    uint32_t idx_sub,
    hipStream_t stream
) {
    if (mapa.n_vagas == 0u || mapa.n_vagas > MAX_VAGAS_LOTE_G15) return;
    const uint32_t m_total = mapa.m_offset[mapa.n_vagas];
    if (m_total == 0u) return;
    glimmer15_atencao_gqa16_wmma_lote_g15<<<dim3(2u, m_total), dim3(128u), 0u, stream>>>(
        q_norm_in, qkv_gate_in, mapa, attn_gated_out, eh_global, idx_sub);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        throw std::runtime_error(
            std::string("Failed to launch batched GQA16 WMMA attention kernel: ") + hipGetErrorString(err));
    }
}

}  // namespace megakernel::glimmer15
