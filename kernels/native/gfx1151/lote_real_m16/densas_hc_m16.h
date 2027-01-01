/**
 * Kernels dedicados de embedding, normas HC, projeções densas W8A16/W4A16 e cabeça lm_head/argmax/MTP para lote M = 4·V.
 *
 * Responsabilidades:
 * - expandir embedding INT8 das V vagas em paralelo para o resíduo HC F32 [4·V][10240] (δ = 0);
 * - executar combinação HC + norma RMS/Gemma por ramo em lançamento único (δ = 0), incluindo gravação direta do
 *   resíduo final da camada 47 no buffer global.hyper_connection_mixer.hyper_input de cada vaga;
 * - executar projeções densas W8A16 de GDN, PLE, QSA e HC com leitura única de pesos para todos os M = 4·V tokens via
 *   streaming de ativação na LDS (δ = 0 em VALU, com uma ordem fixa de acumulação FP32);
 * - executar projeções densas W4A16 (MXFP4 linear K32 + escala E8M0) da GDN em VALU FP32 com leitura única de pesos
 *   para M = 4·V tokens (e versão M = 1 para cauda);
 * - executar lm_head INT8 por faixas P4 com leitura única de pesos para as V vagas e fusão de argmax + verificação MTP.
 *
 * @package megakernel.native.gfx1151.lote_real_m16
 * @llmdoc δ = 0 aqui compara cada rota VALU com a primitiva de uma vaga; as rotas WMMA somam em outra ordem.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include "aquecer_codigo.h"
#include "lancamento_m16.h"
#include "memoria_m16.h"
#include "../argmax_chave.h"
#include "../bitpack_int8_lossless.h"
#include "../int8_6b_patch_lossless.h"
#include "../leiaute_densas.h"
#include "../mxfp4_delta_e8m0.h"
#include "../f3_gdn/gdn_w8a16.h"
#include "../f3_moe/moe_w4a16_device.h"
#include "../f3_qsahc/qsahc_device.h"
#include "../f3_saida/w8a16_device.h"
#include "../f3_saida/cabeca_w8a16.h"
#include "../modelos/propriedades_modelo.h"

namespace megakernel::lote_real_m16 {

/**
 * @llmdoc Número máximo de vagas cujas instâncias de cabeca_faixa_lote_m16 copiam x_f16 para a LDS uma vez por grupo e
 *   leem a ativação dali, em vez de relê-la do L2: V ≤ 2, até 40 KiB de LDS no Flash-Next. Com 3 ou 4 vagas a ativação
 *   não cabe nos 64 KiB do grupo.
 */
inline constexpr int VAGAS_ATIVACAO_CABECA_LDS = 2;

/**
 * Expande os tokens de entrada das V vagas (4 tokens por vaga) em resíduo HC F32 [4·V][4][2560].
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @param banco ponteiros das vagas (token_entrada I32)
 * @param peso tabela global.embed_tokens.peso INT8 [248320][2560]
 * @param escala vetor global.embed_tokens.escala F32 [248320]
 * @param residuo saída F32 [4·V][10240]
 * @return void
 * @llmdoc Grid (4·V) × 128. Mesma conta de executar_embedding_int8: __fmul_rn(float(q), s) seguido de RNE BF16 em F32.
 */
template <int V>
__global__ void __launch_bounds__(128) embedding_lote_m16(BancoVagasVerifyM16<V> banco,
                                                          const int8_t* __restrict__ peso,
                                                          const float* __restrict__ escala,
                                                          float* __restrict__ residuo) {
    const uint32_t linha = blockIdx.x;
    const uint32_t v = linha / uint32_t(TOKENS_POR_VAGA);
    const uint32_t t = linha % uint32_t(TOKENS_POR_VAGA);
    const uint64_t id = uint64_t(banco.vagas[v].token_entrada[t]);
    const char4* w = reinterpret_cast<const char4*>(peso + id * dimensoes_modelo::OCULTO);
    const float s = escala[id];
    float4* y = reinterpret_cast<float4*>(residuo + uint64_t(linha) * dimensoes_modelo::HC_LARGURA);
    auto conv = [s](signed char q) {
        return f3_qsahc::bf16_para_f32(f3_qsahc::f32_para_bf16(__fmul_rn(float(q), s)));
    };
    for (uint32_t g = threadIdx.x; g < uint32_t(dimensoes_modelo::OCULTO / 4); g += blockDim.x) {
        const char4 q = w[g];
        const float4 val = make_float4(conv(q.x), conv(q.y), conv(q.z), conv(q.w));
#pragma unroll
        for (uint32_t r = 0; r < uint32_t(dimensoes_modelo::HC_RAMOS); ++r)
            y[r * uint32_t(dimensoes_modelo::OCULTO / 4) + g] = val;
    }
}

/**
 * Combinação HC opcional + norma RMS/Gemma por ramo (f3_qsahc::hc_normar_ramo<COMBINAR, 256, true>).
 *
 * @tparam COMBINAR true = funde HC_injetar + grava x_saida + norma; false = apenas norma
 * @param p parâmetros de f3_qsahc::ParamHCNorma
 * @return void
 * @llmdoc Grid (4, 4·V) × 256. Reutiliza integralmente hc_normar_ramo com PESOS_ANTECIPADOS = true (δ = 0); com
 *   COMBINAR, isso também lê x e y_bloco da thread antes da primeira gravação de x_saida (ver hc_normar_ramo).
 */
template <bool COMBINAR>
__global__ void __launch_bounds__(256) hc_normar_lote_m16(f3_qsahc::ParamHCNorma p) {
    __shared__ float parciais[8];
    f3_qsahc::hc_normar_ramo<COMBINAR, 256, true>(p, parciais, int(blockIdx.x), int(blockIdx.y));
}

/**
 * Soma ordenada das parcelas do MoE de um token (k = 0..n_lin-1) nas POR colunas d = t + 256·e da thread.
 *
 * @tparam POR colunas por thread (HIDDEN / 256)
 * @param y_slot parcelas F32 [n_compactos][2560] quentes no L2
 * @param lin_tok linhas compactas do token na LDS [LINHAS_TOKEN] (só as n_lin primeiras são válidas)
 * @param n_lin parcelas do token (1..LINHAS_TOKEN)
 * @param t índice da thread no bloco de 256
 * @param soma saída: soma das parcelas por coluna
 * @return void
 * @llmdoc As LINHAS_TOKEN cargas de cada coluna saem sem condição (a linha k >= n_lin vira a linha 0 de y_slot, sempre
 *   alocada) e a soma escolhe por seleção: acc = (k < n_lin) ? acc + parcela : acc. É o mesmo resultado do laço
 *   condicional anterior, parcela a parcela e na mesma ordem (bits iguais por construção); o que muda é que as cargas
 *   não ficam presas atrás de um desvio por parcela, que deixava cada uma em série com a soma da anterior. Usada pela
 *   fusão pós-MoE do draft (draft_hc_combinar_normar_pos_moe_m16).
 */
template <int POR>
__device__ __forceinline__ void somar_parcelas_moe_m16(const float* __restrict__ y_slot,
                                                       const uint32_t* lin_tok,
                                                       uint32_t n_lin,
                                                       int t,
                                                       float (&soma)[POR]) {
#pragma unroll
    for (int e = 0; e < POR; ++e) {
        const int d = t + 256 * e;
        float parcela[f3moe::LINHAS_TOKEN];
#pragma unroll
        for (uint32_t k = 0; k < f3moe::LINHAS_TOKEN; ++k) {
            const uint32_t linha = (k < n_lin) ? lin_tok[k] : 0u;
            parcela[k] = y_slot[size_t(linha) * f3_qsahc::HIDDEN + d];
        }
        float acc = 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < f3moe::LINHAS_TOKEN; ++k) acc = (k < n_lin) ? acc + parcela[k] : acc;
        soma[e] = acc;
    }
}

/**
 * Funde a redução ordenada do MoE (k = 0..10 em L2, sem moe_combinar nem bloco_saida) com HC_combine e RMSNorm.
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @tparam MODO 0 = apenas HC_combine (L00 pré-PLE), 1 = HC_combine + RMSNorm (L01..L46), 2 = L47 final (+ hyper_input_saida)
 * @param banco ponteiros das vagas (usado somente em MODO == 2)
 * @param tab TabelaSlots unificada (ordem crescente de expert + compartilhado no fim, δ = 0)
 * @param y_slot parcelas F32 [n_compactos][2560] quentes no cache L2
 * @param x resíduo pré-combinação F32 [4·V][10240]
 * @param inject logits de injeção do MoE F32 [4·V][4]
 * @param x_saida destino do resíduo combinado F32 [4·V][10240] (usado em MODO 0 e 1)
 * @param w_norma peso norma_hc F32 [10240] (usado em MODO 1 e 2)
 * @param normado saída normada BF16 [4·V][10240] (usado em MODO 1 e 2)
 * @return void
 * @llmdoc Grid (4, 4·V) × 256 (1 bloco por par (ramo r, token m)), com y_slot quente no GL2/MALL e a mesma soma de
 *   somar_parcelas_moe_m16: parcela a parcela, na ordem k = 0..n_lin-1 (δ = 0 bit a bit). As linhas do token na tabela
 *   são iguais para o bloco inteiro e saem por carga escalar, sem LDS nem barreira. Cada parcela tem uma base escalar, e
 *   todas dividem o deslocamento da via. A única barreira é a da soma dos quadrados. O próprio código entra na L2 no
 *   início (CodigoAquecido): são de 3 a 5 KiB para poucos microssegundos de execução.
 */
template <int V, int MODO>
__global__ void __launch_bounds__(256) hc_combinar_normar_pos_moe_lote_m16(BancoVagasVerifyM16<V> banco,
                                                                           const f3moe::TabelaSlots* __restrict__ tab,
                                                                           const float* __restrict__ y_slot,
                                                                           const float* __restrict__ x,
                                                                           const float* __restrict__ inject,
                                                                           float* __restrict__ x_saida,
                                                                           const float* __restrict__ w_norma,
                                                                           uint16_t* __restrict__ normado) {
    __shared__ float parciais[8];
    constexpr int POR = f3_qsahc::HIDDEN / 256;
    const CodigoAquecido<(POR > 8) ? 2 : 1> codigo;

    const int r = int(blockIdx.x);
    const int m = int(blockIdx.y);
    const int t = int(threadIdx.x);
    const size_t base_m = (size_t(m) * f3_qsahc::HC + r) * f3_qsahc::HIDDEN;

    // Deslocamento em bytes por via, um para cada oito colunas, no meio do alcance do imediato da carga (-4096 a 4095).
    // Opaco para o compilador, que senão calcula um endereço escalar por parcela e coluna e derrama SGPRs.
    uint32_t meio[2] = {uint32_t(t) * 4u + 4096u, uint32_t(t) * 4u + 4096u + 8192u};
    asm volatile("" : "+v"(meio[0]));
    if constexpr (POR > 8) asm volatile("" : "+v"(meio[1]));
    const auto coluna = [&](const float* base, int e) {
        return *reinterpret_cast<const float*>(reinterpret_cast<const char*>(base) + size_t(meio[e >> 3]) +
                                               ((e & 7) * 1024 - 4096));
    };

    const uint32_t n_lin = tab->n_linhas[m];
    const float porta = inject[m * f3_qsahc::HC + r];
    float parcela[f3moe::LINHAS_TOKEN][POR];
#pragma unroll
    for (uint32_t k = 0; k < f3moe::LINHAS_TOKEN; ++k) {
        const uint32_t linha = tab->linha[m][k];
        const float* base = y_slot + size_t(k < n_lin ? linha : 0u) * f3_qsahc::HIDDEN;
#pragma unroll
        for (int e = 0; e < POR; ++e) parcela[k][e] = coluna(base, e);
    }
    float w_reg[POR], x_reg[POR];
#pragma unroll
    for (int e = 0; e < POR; ++e) {
        if constexpr (MODO != 0) w_reg[e] = coluna(w_norma + r * f3_qsahc::HIDDEN, e);
        x_reg[e] = coluna(x + base_m, e);
    }

    const float fator = 2.0f / (1.0f + expf(-porta * (1.0f / f3_qsahc::HC)));
    float* destino = x_saida + base_m;
    if constexpr (MODO == 2) {
        destino = banco.vagas[m / TOKENS_POR_VAGA].hyper_input_saida +
                  (size_t(m % TOKENS_POR_VAGA) * f3_qsahc::HC + r) * f3_qsahc::HIDDEN;
    }
    float val[POR];
    float s = 0.0f;
#pragma unroll
    for (int e = 0; e < POR; ++e) {
        float acc = 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < f3moe::LINHAS_TOKEN; ++k) acc = (k < n_lin) ? acc + parcela[k][e] : acc;
        val[e] = fmaf(acc, fator, x_reg[e]);
        destino[t + 256 * e] = val[e];
        if constexpr (MODO != 0) s += val[e] * val[e];
    }
    if constexpr (MODO != 0) {
        s = f3_qsahc::soma_wave32(s);
        if ((t & 31) == 0) parciais[t >> 5] = s;
        __syncthreads();

        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += parciais[w];
        const float rr = rsqrtf(total / float(f3_qsahc::HIDDEN) + f3_qsahc::EPS);
#pragma unroll
        for (int e = 0; e < POR; ++e)
            normado[base_m + t + 256 * e] = f3_qsahc::f32_para_bf16(val[e] * rr * (1.0f + w_reg[e]));
    }
    codigo.soltar();
}

/** @llmdoc Códigos de mapeamento de coluna de saída para projeções densas seletivas do decode M16. */
inline constexpr uint8_t MAPA_SAIDA_LINEAR = 0u;
inline constexpr uint8_t MAPA_SAIDA_QSA_INT8_SELETIVO = 1u;
inline constexpr uint8_t MAPA_SAIDA_QSA_MXFP4_SELETIVO = 2u;

/**
 * Resolve a coluna final de escrita de uma projeção densa M16 a partir de `mapa_saida` e `deslocamento_saida`,
 * abortando a wave (`__builtin_trap`) se um código desconhecido for informado.
 *
 * @param linha_compacta linha `0..N-1` calculada pelo kernel
 * @param deslocamento_saida deslocamento aditivo usado em `MAPA_SAIDA_LINEAR` (`0` por padrão)
 * @param mapa_saida código `MAPA_SAIDA_*` (`0` = linear, `1` = QSA INT8 seletivo, `2` = QSA MXFP4 seletivo)
 * @return int coluna destino na linha do token em `saida`
 */
__device__ __forceinline__ int resolver_coluna_saida_densa_m16(int linha_compacta,
                                                               int deslocamento_saida,
                                                               uint8_t mapa_saida) {
    if (mapa_saida == MAPA_SAIDA_LINEAR) return deslocamento_saida + linha_compacta;
    if (mapa_saida == MAPA_SAIDA_QSA_INT8_SELETIVO)
        return propriedades_modelo::mapear_linha_qsa_int8_seletivo(linha_compacta);
    if (mapa_saida == MAPA_SAIDA_QSA_MXFP4_SELETIVO)
        return propriedades_modelo::mapear_linha_qsa_mxfp4_seletivo(linha_compacta);
    __builtin_trap();
}

/** Marcador vazio de zero bytes usado quando `P6B == false` para eliminar estado vivo em VGPRs/SGPRs. */
struct EstadoVazioP6BDensaM16 {};

/**
 * Projeção densa W8A16 VALU sem LDS e sem barreiras para lote M = 4·V (`100% δ = 0` / `0 ULP`, `0` spill).
 *
 * @tparam V número de vagas do conjunto (`1..2`)
 * @tparam K largura de redução (múltiplo de `512`)
 * @tparam R linhas de saída acumuladas por onda (`2` em `M <= 8`)
 * @tparam ONDAS_BLK ondas por CTA (`8` = `256` threads)
 * @tparam M_ATIVOS tokens ativos processados no lote (`1 .. 4·V`)
 * @tparam P6B verdadeiro apenas quando `W` está comprimido em `Int8-6b-Patch` (resolvido no host na subida, `0` carga de cabeçalho em `P6B == false`)
 * @param W banco INT8 `[N, K]` bruto ou `CabecalhoBancoInt8Fixo6bPatch`
 * @param escala banco FP32 `[N]` de escalas por canal
 * @param x ativação BF16 `[M_ATIVOS, K]`
 * @param N quantidade de linhas de saída
 * @param saida destino FP32 `[M_ATIVOS, ld_saida]`
 * @param passo_saida passo entre linhas de tokens consecutivos (`0` usa `N`)
 * @param mapa_saida remapeamento opcional de colunas de saída (`MAPA_SAIDA_LINEAR` por padrão)
 * @return void
 * @llmdoc Elimina 100% da LDS, todas as `2·(K/512)` barreiras `__syncthreads()`, o vetor `ptr_x[M]` em VGPRs e, no
 *   caminho canônico `P6B == false`, toda a leitura global de cabeçalho e os registradores `VisaoInt8Fixo6bPatch` /
 *   `PacoteBase16Int8P6B`, elevando a ocupação física em `M = 8` de `8` para `12 waves/SIMD` (`+50%` em `gfx1151`)
 *   enquanto preserva a mesma ordem `fi = 0..FATIAS-1, j = 0..15` e `soma_wave32` (`100% δ = 0` bit a bit).
 */
template <int V, int K, int R, int ONDAS_BLK, int M_ATIVOS = TOKENS_POR_VAGA * V, bool P6B = false>
__global__ void __launch_bounds__(ONDAS_BLK * 32) densa_w8a16_valu_sem_lds_lote_m16(
    const int8_t* __restrict__ W,
    const float* __restrict__ escala,
    const uint16_t* __restrict__ x,
    int N,
    float* __restrict__ saida,
    int passo_saida = 0,
    uint8_t mapa_saida = MAPA_SAIDA_LINEAR) {
    static_assert(K % 512 == 0, "K must be a multiple of 512");
    static_assert(M_ATIVOS >= 1 && M_ATIVOS <= TOKENS_POR_VAGA * V, "M_ATIVOS out of range");
    constexpr int M = M_ATIVOS;
    constexpr int FATIAS = K / 512;
    constexpr bool ATIVACAO_ANTES = M <= 8;

    using VisaoT = std::conditional_t<P6B, int8_6b_patch_lossless::VisaoInt8Fixo6bPatch, EstadoVazioP6BDensaM16>;
    using PacoteT = std::conditional_t<P6B, int8_6b_patch_lossless::PacoteBase16Int8P6B, EstadoVazioP6BDensaM16>;
    using PesoBrutoT = std::conditional_t<P6B, EstadoVazioP6BDensaM16, f3_gdn::v4i32>;
    using PtrPesoT = std::conditional_t<P6B, uint32_t, const f3_gdn::v4i32*>;

    VisaoT vis_p6b{};
    if constexpr (P6B) {
        vis_p6b = int8_6b_patch_lossless::abrir_visao_int8_6b_patch(W);
    }

    const int tid = int(threadIdx.x);
    const int onda = tid >> 5;
    const int lane = tid & 31;
    const int linha0 = (int(blockIdx.x) * ONDAS_BLK + onda) * R;
    if (linha0 >= N) return;

    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;

    float esc_linha[R];
    PtrPesoT end_w[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int ln = min(linha0 + r, N - 1);
        if constexpr (P6B) {
            end_w[r] = uint32_t(ln) * uint32_t(K >> 4) + uint32_t(lane);
        } else {
            end_w[r] = reinterpret_cast<const f3_gdn::v4i32*>(W + size_t(ln) * leiaute_densas::passo_linha_int8(K)) + lane;
        }
    }
    PesoBrutoT w_prox[R]{};
    PacoteT pct_prox[R]{};
    if constexpr (P6B) {
#pragma unroll
        for (int r = 0; r < R; ++r)
            pct_prox[r] = int8_6b_patch_lossless::pedir_base16_int8_6b_patch<true>(vis_p6b, end_w[r]);
    } else {
#pragma unroll
        for (int r = 0; r < R; ++r) w_prox[r] = f3_gdn::carregar_peso<true>(end_w[r]);
    }
    if constexpr (ATIVACAO_ANTES) {
#pragma unroll
        for (int r = 0; r < R; ++r) esc_linha[r] = escala[min(linha0 + r, N - 1)];
        __builtin_amdgcn_sched_barrier(0);
    }

    const auto executar_fatia_w8 = [&](int fi, auto pedir_prox_tag) __attribute__((always_inline)) {
        constexpr bool PEDIR_PROX = decltype(pedir_prox_tag)::value;
        const int desl_x = fi * 64 + 2 * lane;
        uint4 x_fatia[M][2];
        const auto pedir_ativacao = [&]() {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4* px = reinterpret_cast<const uint4*>(x + size_t(m) * size_t(K)) + desl_x;
                x_fatia[m][0] = px[0];
                x_fatia[m][1] = px[1];
            }
        };
        if constexpr (ATIVACAO_ANTES) {
            pedir_ativacao();
            __builtin_amdgcn_sched_barrier(0);
        }
        PesoBrutoT wv[R]{};
        PacoteT pct_cur[R]{};
        if constexpr (P6B) {
#pragma unroll
            for (int r = 0; r < R; ++r) pct_cur[r] = pct_prox[r];
        } else {
#pragma unroll
            for (int r = 0; r < R; ++r) wv[r] = w_prox[r];
        }
        if constexpr (PEDIR_PROX) {
            const int desl_w = (fi + 1) * 32;
            if constexpr (P6B) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    pct_prox[r] = int8_6b_patch_lossless::pedir_base16_int8_6b_patch<true>(
                        vis_p6b, end_w[r] + uint32_t(desl_w));
                }
            } else {
#pragma unroll
                for (int r = 0; r < R; ++r) w_prox[r] = f3_gdn::carregar_peso<true>(end_w[r] + desl_w);
            }
        }
        if constexpr (ATIVACAO_ANTES) __builtin_amdgcn_sched_barrier(0);
        else pedir_ativacao();
        float wf[R][16];
        if constexpr (P6B) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int8_6b_patch_lossless::reconstruir_fatia16_f32_int8_6b_patch(
                    vis_p6b, pct_cur[r], end_w[r] + uint32_t(fi * 32), wf[r]);
            }
        } else {
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    wf[r][j] = float(int32_t(uint32_t(wv[r][j >> 2]) << (24 - 8 * (j & 3))) >> 24);
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float xf[16];
            f3_qsahc::bf16x8_para_f32(x_fatia[m][0], xf);
            f3_qsahc::bf16x8_para_f32(x_fatia[m][1], xf + 8);
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int j = 0; j < 16; ++j) acc[r][m] = __builtin_fmaf(wf[r][j], xf[j], acc[r][m]);
            }
        }
    };

    if constexpr (FATIAS > 1) {
#pragma unroll 1
        for (int fi = 0; fi < FATIAS - 1; ++fi) executar_fatia_w8(fi, std::true_type{});
    }
    executar_fatia_w8(FATIAS - 1, std::false_type{});

    const int ld_saida = (passo_saida > 0) ? passo_saida : N;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int ln = linha0 + r;
        if (ln >= N) continue;
        const int col_out = resolver_coluna_saida_densa_m16(ln, 0, mapa_saida);
        const float esc = ATIVACAO_ANTES ? esc_linha[r] : escala[ln];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float s = f3_qsahc::soma_wave32(acc[r][m]);
            if (lane == 0) saida[size_t(m) * size_t(ld_saida) + size_t(col_out)] = s * esc;
        }
    }
}

/**
 * Despacha no host a especialização estática `P6B = false` ou `P6B = true` de `densa_w8a16_valu_sem_lds_lote_m16`
 * sem tocar memória device durante captura de `hipGraph_t`.
 *
 * @tparam V número de vagas do conjunto (`1..2`)
 * @tparam K largura de redução (múltiplo de `512`)
 * @tparam R linhas de saída acumuladas por onda
 * @tparam ONDAS_BLK ondas por CTA
 * @tparam M_ATIVOS tokens ativos processados no lote
 * @param ordem `OrdemM16::DEPOIS` (lançamento padrão) ou `OrdemM16::JUNTO` (`hipExtAnyOrderLaunch`)
 * @param grade dimensão da grade em CTAs
 * @param fluxo stream HIP alvo (nulo ou em captura)
 * @param eh_p6b flag booleana pré-resolvida na subida dos pesos
 * @param W banco INT8 bruto ou `Int8-6b-Patch`
 * @param escala banco FP32 de escalas
 * @param x ativação BF16 `[M_ATIVOS, K]`
 * @param N linhas de saída
 * @param saida destino FP32
 * @param passo_saida passo entre linhas de saída (`0` usa `N`)
 * @param mapa_saida remapeamento opcional de colunas de saída
 * @return hipError_t código de retorno do lançamento HIP
 * @llmdoc Preserva compatibilidade total com `hipStreamBeginCapture` e seleciona `P6B = false` em `100%` dos bancos
 *   brutos sem overhead em runtime.
 */
template <int V, int K, int R, int ONDAS_BLK, int M_ATIVOS = TOKENS_POR_VAGA * V>
inline hipError_t lancar_densa_w8a16_valu_sem_lds_lote_m16(
    OrdemM16 ordem,
    dim3 grade,
    hipStream_t fluxo,
    bool eh_p6b,
    const int8_t* W,
    const float* escala,
    const uint16_t* x,
    int N,
    float* saida,
    int passo_saida = 0,
    uint8_t mapa_saida = MAPA_SAIDA_LINEAR) {
    constexpr dim3 bloco(uint32_t(ONDAS_BLK * 32));
    if (eh_p6b) {
        return lancar_kernel_m16(
            ordem, densa_w8a16_valu_sem_lds_lote_m16<V, K, R, ONDAS_BLK, M_ATIVOS, true>,
            grade, bloco, fluxo, W, escala, x, N, saida, passo_saida, mapa_saida);
    }
    return lancar_kernel_m16(
        ordem, densa_w8a16_valu_sem_lds_lote_m16<V, K, R, ONDAS_BLK, M_ATIVOS, false>,
        grade, bloco, fluxo, W, escala, x, N, saida, passo_saida, mapa_saida);
}

/**
 * Soma cruzada de dois valores por linha de 16 vias: um passo da redução em árvore que serve a dois resultados.
 *
 * @tparam D distância em vias (1, 2, 4 ou 8)
 * @param a parcela cujo resultado fica nas vias com o bit D em zero
 * @param b parcela cujo resultado fica nas vias com o bit D em um
 * @return a[l] + a[l ^ D] nas vias com o bit D em zero, b[l] + b[l ^ D] nas demais
 * @llmdoc Encadeada com D = 1, 2, 4 e 8, reduz 16 valores com 15 somas e deixa um em cada via, no lugar de quatro somas
 *   por valor. A soma de dois FP32 é comutativa: cada resultado tem os bits que f3_qsahc::soma_linha16 daria.
 */
template <int D>
__device__ __forceinline__ float somar_cruzado_m16(float a, float b) {
    static_assert(D == 1 || D == 2 || D == 4 || D == 8, "cross sum inside a 16-lane row");
    constexpr uint32_t VIAS_B = D == 1 ? 0xaaaaaaaau : D == 2 ? 0xccccccccu : D == 4 ? 0xf0f0f0f0u : 0xff00ff00u;
    const bool via_b = __builtin_amdgcn_inverse_ballot_w32(VIAS_B);
    const float fica = via_b ? b : a;
    const float vai = via_b ? a : b;
    return fica + f3_qsahc::trocar_xor<D>(vai);
}

/** @llmdoc Linhas de peso por grupo de densa_hc_baixo_valu_lote_m16. */
inline constexpr int LINHAS_GRUPO_HC_BAIXO = 2;
static_assert(f3_qsahc::LINHAS_HC_BAIXO % LINHAS_GRUPO_HC_BAIXO == 0 && f3_qsahc::LOWRANK % LINHAS_GRUPO_HC_BAIXO == 0,
              "the HC down groups must hold whole rows");

/**
 * Threads por grupo de trabalho de densa_hc_baixo_valu_lote_m16.
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @return uint32_t threads do bloco (1 onda por linha em V=1 e em V=2 quando HC_BAIXO_V2_UMA_ONDA; V ondas por linha nos demais)
 */
template <int V>
constexpr uint32_t fios_hc_baixo_valu_m16() {
    constexpr int ONDAS_POR_LINHA = (V == 1 || (V == 2 && propriedades_modelo::HC_BAIXO_V2_UMA_ONDA)) ? 1 : V;
    return uint32_t(LINHAS_GRUPO_HC_BAIXO * ONDAS_POR_LINHA * 32);
}

/** @llmdoc Ocupa o lugar de CodigoAquecido nos lançamentos em que aquecer o código não compensa. */
struct CodigoSemAquecer {
    /** @return void @llmdoc Nada a esperar. */
    __device__ __forceinline__ void soltar() const {}
};

/**
 * Blocos de lançamento de `densa_hc_baixo_valu_lote_m16<V, M_ATIVOS>`.
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @tparam M_ATIVOS linhas ativas (`1` no decode `M = 1`, `4 * V` no verify padrão)
 * @param n linhas de saída (`HC_LINHAS_BAIXO` ou `HC_POSTO`)
 * @return uint32_t grupos de trabalho na grade (`(n + 3) / 4` em `M_ATIVOS == 1` com `R = 2` linhas/onda; `n / 2` nos demais)
 */
template <int V, int M_ATIVOS = TOKENS_POR_VAGA * V>
constexpr uint32_t blocos_hc_baixo_valu_m16(int n) {
    return (V == 1 && M_ATIVOS == 1) ? uint32_t((n + 3) / 4) : uint32_t(n / LINHAS_GRUPO_HC_BAIXO);
}

/**
 * Projeção HC_down + inject (HC_LINHAS_BAIXO × HC_LARGURA) em VALU sem LDS (δ = 0, compatível com `Int8-6b-Patch` 0 ULP).
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @tparam M_ATIVOS linhas ativas (`4 * V` no verify padrão; `1` no decode `M = 1` real com `R = 2` linhas/onda)
 * @param W peso INT8 ou `Int8-6b-Patch` [N][HC_LARGURA]
 * @param escala escala FP32 [N]
 * @param x ativação BF16 [M_ATIVOS][HC_LARGURA] (hc_norm)
 * @param N linhas de saída (HC_LINHAS_BAIXO, ou HC_POSTO no misturador final)
 * @param saida_f32 logits do inject F32 [M_ATIVOS][4] (só as linhas depois de HC_POSTO; nulo no misturador final)
 * @param saida_bf16 hc_silu BF16 [M_ATIVOS][HC_POSTO]
 * @return void
 * @llmdoc Grid `blocos_hc_baixo_valu_m16<V, M_ATIVOS>(N)` × `fios_hc_baixo_valu_m16<V>()`. Em `V == 1 && M_ATIVOS == 1`,
 *   cada onda processa `R = 2` linhas de peso simultaneamente reutilizando a ativação do único token e reduzindo ambas
 *   na mesma árvore `D = 1 -> 2 -> 4 -> 8 -> 16` via `somar_cruzado_m16<1>` (`0 ULP`, `δ = 0`).
 */
template <int V, int M_ATIVOS = TOKENS_POR_VAGA * V>
__global__ void __launch_bounds__(fios_hc_baixo_valu_m16<V>()) densa_hc_baixo_valu_lote_m16(
    const int8_t* __restrict__ W,
    const float* __restrict__ escala,
    const uint16_t* __restrict__ x,
    int N,
    float* __restrict__ saida_f32,
    uint16_t* __restrict__ saida_bf16) {
    constexpr int K = dimensoes_modelo::HC_LARGURA;
    static_assert(K % 512 == 0, "K must be a multiple of 512");
    static_assert(M_ATIVOS == TOKENS_POR_VAGA * V || (V == 1 && M_ATIVOS == 1), "supported M_ATIVOS");
    constexpr int M = TOKENS_POR_VAGA;
    constexpr int FATIAS = K / 512;
    const std::conditional_t<V == 1, CodigoAquecido<1>, CodigoSemAquecer> codigo{};
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;

    const bool eh_p6b = int8_6b_patch_lossless::eh_banco_int8_6b_patch(W);
    const auto vis_p6b = eh_p6b ? int8_6b_patch_lossless::abrir_visao_int8_6b_patch(W)
                                : int8_6b_patch_lossless::VisaoInt8Fixo6bPatch{};

    if constexpr (V == 1 && M_ATIVOS == 1) {
        constexpr int R = 2;
        const int linha0 = (int(blockIdx.x) * LINHAS_GRUPO_HC_BAIXO + (tid >> 5)) * R;
        if (linha0 >= N) return;

        float acc[R] = {0.0f, 0.0f};
        float esc[R];
        const f3_gdn::v4i32* ptr_w[R];
        uint32_t idx16_base[R];
        f3_gdn::v4i32 w_prox[R];
        int8_6b_patch_lossless::PacoteBase16Int8P6B pct_prox[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int ln = min(linha0 + r, N - 1);
            esc[r] = escala[ln];
            idx16_base[r] = uint32_t(ln) * uint32_t(K >> 4) + uint32_t(lane);
            ptr_w[r] = reinterpret_cast<const f3_gdn::v4i32*>(W + size_t(ln) * leiaute_densas::passo_linha_int8(K)) + lane;
            if (eh_p6b) pct_prox[r] = int8_6b_patch_lossless::pedir_base16_int8_6b_patch<true>(vis_p6b, idx16_base[r]);
            else w_prox[r] = f3_gdn::carregar_peso<true>(ptr_w[r]);
        }
        const uint4* ptr_x = reinterpret_cast<const uint4*>(x) + 2 * lane;
        __builtin_amdgcn_sched_barrier(0);

        const auto executar_fatia_hcb_m1 = [&](int fi, auto pedir_prox_tag) __attribute__((always_inline)) {
            constexpr bool PEDIR_PROX = decltype(pedir_prox_tag)::value;
            const uint4* px = ptr_x + fi * 64;
            const uint4 xa = px[0];
            const uint4 xb = px[1];
            __builtin_amdgcn_sched_barrier(0);
            f3_gdn::v4i32 wv[R];
            int8_6b_patch_lossless::PacoteBase16Int8P6B pct_cur[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                wv[r] = w_prox[r];
                pct_cur[r] = pct_prox[r];
            }
            if constexpr (PEDIR_PROX) {
                const int desl_w = (fi + 1) * 32;
                if (eh_p6b) {
#pragma unroll
                    for (int r = 0; r < R; ++r)
                        pct_prox[r] = int8_6b_patch_lossless::pedir_base16_int8_6b_patch<true>(
                            vis_p6b, idx16_base[r] + uint32_t(desl_w));
                } else {
#pragma unroll
                    for (int r = 0; r < R; ++r) w_prox[r] = f3_gdn::carregar_peso<true>(ptr_w[r] + desl_w);
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            float wf[R][16];
            if (eh_p6b) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int8_6b_patch_lossless::reconstruir_fatia16_f32_int8_6b_patch(
                        vis_p6b, pct_cur[r], idx16_base[r] + uint32_t(fi * 32), wf[r]);
                }
            } else {
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int j = 0; j < 16; ++j)
                        wf[r][j] = float(int32_t(uint32_t(wv[r][j >> 2]) << (24 - 8 * (j & 3))) >> 24);
                }
            }
            float xf[16];
            f3_qsahc::bf16x8_para_f32(xa, xf);
            f3_qsahc::bf16x8_para_f32(xb, xf + 8);
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int j = 0; j < 16; ++j) acc[r] = __builtin_fmaf(wf[r][j], xf[j], acc[r]);
            }
        };

        if constexpr (FATIAS > 1) {
#pragma unroll 1
            for (int fi = 0; fi < FATIAS - 1; ++fi) executar_fatia_hcb_m1(fi, std::true_type{});
        }
        executar_fatia_hcb_m1(FATIAS - 1, std::false_type{});

        float s = somar_cruzado_m16<1>(acc[0], acc[1]);
        s += f3_qsahc::trocar_xor<2>(s);
        s += f3_qsahc::trocar_xor<4>(s);
        s += f3_qsahc::trocar_xor<8>(s);
        const float soma = s + f3_qsahc::outra_linha16(s);
        if (lane < R) {
            const int ln_out = linha0 + lane;
            if (ln_out < N) {
                const float v = soma * (lane == 0 ? esc[0] : esc[1]);
                if (ln_out < f3_qsahc::LOWRANK) {
                    const float u = v * (1.0f / f3_qsahc::HC);
                    saida_bf16[ln_out] = f3_qsahc::f32_para_bf16(u / (1.0f + expf(-u)));
                } else if (saida_f32) {
                    saida_f32[ln_out - f3_qsahc::LOWRANK] = v;
                }
            }
        }
        codigo.soltar();
        return;
    }

    if constexpr (V == 2 && propriedades_modelo::HC_BAIXO_V2_UMA_ONDA) {
        const int ln = int(blockIdx.x) * LINHAS_GRUPO_HC_BAIXO + (tid >> 5);
        if (ln >= N) return;

        float acc0[M] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[M] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float esc = escala[ln];
        const uint4* ptr_x0 = reinterpret_cast<const uint4*>(x) + 2 * lane;
        const uint4* ptr_x1 = reinterpret_cast<const uint4*>(x + size_t(M) * K) + 2 * lane;

        const uint32_t idx16_base = uint32_t(ln) * uint32_t(K >> 4) + uint32_t(lane);
        const f3_gdn::v4i32* ptr_w =
            reinterpret_cast<const f3_gdn::v4i32*>(W + size_t(ln) * leiaute_densas::passo_linha_int8(K)) + lane;
        f3_gdn::v4i32 w_prox{};
        int8_6b_patch_lossless::PacoteBase16Int8P6B pct_prox{};
        if (eh_p6b) pct_prox = int8_6b_patch_lossless::pedir_base16_int8_6b_patch<true>(vis_p6b, idx16_base);
        else w_prox = f3_gdn::carregar_peso<true>(ptr_w);
        __builtin_amdgcn_sched_barrier(0);

        const auto executar_fatia_hcb_v2 = [&](int fi, auto pedir_prox_tag) __attribute__((always_inline)) {
            constexpr bool PEDIR_PROX = decltype(pedir_prox_tag)::value;
            uint4 x0_fatia[M][2];
            uint4 x1_fatia[M][2];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4* px0 = ptr_x0 + size_t(m) * (K / 8) + fi * 64;
                x0_fatia[m][0] = px0[0];
                x0_fatia[m][1] = px0[1];
                const uint4* px1 = ptr_x1 + size_t(m) * (K / 8) + fi * 64;
                x1_fatia[m][0] = px1[0];
                x1_fatia[m][1] = px1[1];
            }
            __builtin_amdgcn_sched_barrier(0);
            const f3_gdn::v4i32 wv = w_prox;
            const auto pct_cur = pct_prox;
            if constexpr (PEDIR_PROX) {
                if (eh_p6b)
                    pct_prox = int8_6b_patch_lossless::pedir_base16_int8_6b_patch<true>(
                        vis_p6b, idx16_base + uint32_t((fi + 1) * 32));
                else
                    w_prox = f3_gdn::carregar_peso<true>(ptr_w + (fi + 1) * 32);
            }
            __builtin_amdgcn_sched_barrier(0);
            float wf[16];
            if (eh_p6b) {
                int8_6b_patch_lossless::reconstruir_fatia16_f32_int8_6b_patch(
                    vis_p6b, pct_cur, idx16_base + uint32_t(fi * 32), wf);
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j) wf[j] = float(int32_t(uint32_t(wv[j >> 2]) << (24 - 8 * (j & 3))) >> 24);
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float xf0[16];
                f3_qsahc::bf16x8_para_f32(x0_fatia[m][0], xf0);
                f3_qsahc::bf16x8_para_f32(x0_fatia[m][1], xf0 + 8);
#pragma unroll
                for (int j = 0; j < 16; ++j) acc0[m] = __builtin_fmaf(wf[j], xf0[j], acc0[m]);
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float xf1[16];
                f3_qsahc::bf16x8_para_f32(x1_fatia[m][0], xf1);
                f3_qsahc::bf16x8_para_f32(x1_fatia[m][1], xf1 + 8);
#pragma unroll
                for (int j = 0; j < 16; ++j) acc1[m] = __builtin_fmaf(wf[j], xf1[j], acc1[m]);
            }
        };

        if constexpr (FATIAS > 1) {
#pragma unroll 1
            for (int fi = 0; fi < FATIAS - 1; ++fi) executar_fatia_hcb_v2(fi, std::true_type{});
        }
        executar_fatia_hcb_v2(FATIAS - 1, std::false_type{});

        const float s0 = somar_cruzado_m16<2>(somar_cruzado_m16<1>(acc0[0], acc0[1]), somar_cruzado_m16<1>(acc0[2], acc0[3]));
        const float s1 = somar_cruzado_m16<2>(somar_cruzado_m16<1>(acc1[0], acc1[1]), somar_cruzado_m16<1>(acc1[2], acc1[3]));
        float s = somar_cruzado_m16<4>(s0, s1);
        s += f3_qsahc::trocar_xor<8>(s);
        const float v = (s + f3_qsahc::outra_linha16(s)) * esc;
        if (lane < 2 * M) {
            if (ln < f3_qsahc::LOWRANK) {
                const float u = v * (1.0f / f3_qsahc::HC);
                saida_bf16[lane * f3_qsahc::LOWRANK + ln] = f3_qsahc::f32_para_bf16(u / (1.0f + expf(-u)));
            } else {
                saida_f32[lane * f3_qsahc::HC + (ln - f3_qsahc::LOWRANK)] = v;
            }
        }
        codigo.soltar();
        return;
    }

    const int onda = int(blockIdx.x) * LINHAS_GRUPO_HC_BAIXO * V + (tid >> 5);
    const int ln = onda / V;
    const int m0 = onda % V * M;
    if (ln >= N) return;

    float acc[M] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float esc = escala[ln];
    const uint4* ptr_x = reinterpret_cast<const uint4*>(x + size_t(m0) * K) + 2 * lane;

    const uint32_t idx16_base = uint32_t(ln) * uint32_t(K >> 4) + uint32_t(lane);
    const f3_gdn::v4i32* ptr_w =
        reinterpret_cast<const f3_gdn::v4i32*>(W + size_t(ln) * leiaute_densas::passo_linha_int8(K)) + lane;
    f3_gdn::v4i32 w_prox{};
    int8_6b_patch_lossless::PacoteBase16Int8P6B pct_prox{};
    if (eh_p6b) pct_prox = int8_6b_patch_lossless::pedir_base16_int8_6b_patch<true>(vis_p6b, idx16_base);
    else w_prox = f3_gdn::carregar_peso<true>(ptr_w);
    __builtin_amdgcn_sched_barrier(0);

    const auto executar_fatia_hcb = [&](int fi, auto pedir_prox_tag) __attribute__((always_inline)) {
        constexpr bool PEDIR_PROX = decltype(pedir_prox_tag)::value;
        uint4 x_fatia[M][2];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4* px = ptr_x + size_t(m) * (K / 8) + fi * 64;
            x_fatia[m][0] = px[0];
            x_fatia[m][1] = px[1];
        }
        __builtin_amdgcn_sched_barrier(0);
        const f3_gdn::v4i32 wv = w_prox;
        const auto pct_cur = pct_prox;
        if constexpr (PEDIR_PROX) {
            if (eh_p6b)
                pct_prox = int8_6b_patch_lossless::pedir_base16_int8_6b_patch<true>(
                    vis_p6b, idx16_base + uint32_t((fi + 1) * 32));
            else
                w_prox = f3_gdn::carregar_peso<true>(ptr_w + (fi + 1) * 32);
        }
        __builtin_amdgcn_sched_barrier(0);
        float wf[16];
        if (eh_p6b) {
            int8_6b_patch_lossless::reconstruir_fatia16_f32_int8_6b_patch(
                vis_p6b, pct_cur, idx16_base + uint32_t(fi * 32), wf);
        } else {
#pragma unroll
            for (int j = 0; j < 16; ++j) wf[j] = float(int32_t(uint32_t(wv[j >> 2]) << (24 - 8 * (j & 3))) >> 24);
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float xf[16];
            f3_qsahc::bf16x8_para_f32(x_fatia[m][0], xf);
            f3_qsahc::bf16x8_para_f32(x_fatia[m][1], xf + 8);
#pragma unroll
            for (int j = 0; j < 16; ++j) acc[m] = __builtin_fmaf(wf[j], xf[j], acc[m]);
        }
    };

    if constexpr (FATIAS > 1) {
#pragma unroll 1
        for (int fi = 0; fi < FATIAS - 1; ++fi) executar_fatia_hcb(fi, std::true_type{});
    }
    executar_fatia_hcb(FATIAS - 1, std::false_type{});

    // A soma do token m0 + i fica nas vias com lane % 4 == i.
    float s = somar_cruzado_m16<2>(somar_cruzado_m16<1>(acc[0], acc[1]), somar_cruzado_m16<1>(acc[2], acc[3]));
    s += f3_qsahc::trocar_xor<4>(s);
    s += f3_qsahc::trocar_xor<8>(s);
    const float v = (s + f3_qsahc::outra_linha16(s)) * esc;
    if (lane < M) {
        const int m = m0 + lane;
        if (ln < f3_qsahc::LOWRANK) {
            const float u = v * (1.0f / f3_qsahc::HC);
            saida_bf16[m * f3_qsahc::LOWRANK + ln] = f3_qsahc::f32_para_bf16(u / (1.0f + expf(-u)));
        } else {
            saida_f32[m * f3_qsahc::HC + (ln - f3_qsahc::LOWRANK)] = v;
        }
    }
    codigo.soltar();
}

/**
 * Blocos de 256 threads de densa_hc_cima_valu_lote_m16.
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @return uint32_t blocos do lançamento
 * @llmdoc HC_POSTO = 256: cada onda faz dois `d` de uma vaga. HC_POSTO = 320: cada onda faz um `d` de todas as vagas.
 */
template <int V>
constexpr uint32_t blocos_hc_cima_valu_m16() {
    return uint32_t(f3_qsahc::LOWRANK == 256 ? f3_qsahc::HIDDEN / 2 * V / 8 : f3_qsahc::HIDDEN / 8);
}

/**
 * Projeção HC_up + mistura dos 4 ramos (HC_LARGURA × HC_POSTO) em VALU para M = 4·V tokens (δ = 0), com captura opcional
 * de tap DFlash2 no epílogo quando CAPTURAR_TAP = true.
 *
 * @tparam V número de vagas do conjunto (1..4 com HC_POSTO = 256; 1..2 com 320)
 * @tparam CAPTURAR_TAP quando true, grava o tap DFlash2 (média FP32 dos 4 ramos de tap_res_hc ou cópia de misturado)
 * @param W peso INT8 [HC_LARGURA][HC_POSTO] permutado d*4 + r
 * @param escala escala FP32 [HC_LARGURA]
 * @param x ativação BF16 [4·V][HC_POSTO] (hc_silu)
 * @param normado entrada BF16 [4·V][HC_LARGURA] (hc_norm)
 * @param misturado saída BF16 [4·V][OCULTO] (hc_mix)
 * @param tap_res_hc resíduo pós-MoE FP32 [M][4][OCULTO] da camada anterior (Flash-Next; nullptr no Qwen4)
 * @param tap_dst destino BF16 da fatia do tap em taps_brutos + tap_idx * OCULTO (passo 5 * OCULTO por linha m)
 * @param tap_m_max número de linhas iniciais capturadas no tap (4 no verify M16 multi-vaga, 8 no verify_t8)
 * @return void
 * @llmdoc Grid blocos_hc_cima_valu_m16<V>() × 256, sem LDS nem barreira. Tudo o que vem da memória (os pesos dos quatro
 *   ramos, a escala, o normado e as ativações) é pedido antes da primeira espera.
 *   HC_POSTO = 256 (Qwen4): cada linha de 16 vias trata um `d`, com os quatro tokens de uma vaga. As ativações são abertas
 *   em FP32 uma vez e servem aos quatro ramos; somar_cruzado_m16 deixa a soma do par (ramo r, token m) na via r*4 + m, e
 *   uma só avaliação da sigmoide atende as 32 vias. A mistura passa de um ramo ao seguinte por DPP row_ror, na ordem
 *   r = 0..3. V ondas vizinhas leem os mesmos pesos, uma por vaga. O laço dos ramos não é desenrolado: os pesos e as
 *   somas andam uma posição por volta, e o código fica em 2 KB, que cada lançamento busca de novo na memória.
 *   HC_POSTO = 320 (Flash-Next): cada onda trata um `d`, com V ≤ 2, no máximo 96 VGPRs e a ordem de FMA j = 0..15.
 *   Com CAPTURAR_TAP = false não há instrução a mais; com true, dispensa os 5 kernels separados de tap por passo.
 */
#if defined(__gfx1151__)
inline constexpr int MIN_BLOCOS_HC_CIMA_320_M16 = 16;
#else
inline constexpr int MIN_BLOCOS_HC_CIMA_320_M16 = 12;
#endif

template <int V, bool CAPTURAR_TAP = false>
__global__ void __launch_bounds__(256, (f3_qsahc::LOWRANK == 256) ? 1 : MIN_BLOCOS_HC_CIMA_320_M16) densa_hc_cima_valu_lote_m16(
    const int8_t* __restrict__ W,
    const float* __restrict__ escala,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ normado,
    uint16_t* __restrict__ misturado,
    const float* __restrict__ tap_res_hc = nullptr,
    BancoTapsVerifyM16<V> taps = {}) {
    constexpr int M = TOKENS_POR_VAGA * V;
    constexpr int K = f3_qsahc::LOWRANK;
    constexpr int PEDACOS = K / 16;
    static_assert(PEDACOS == 16 || (V <= 2 && PEDACOS <= 32), "rank 256 with up to 4 slots, or one wave32 row with up to 2");

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int onda = int(blockIdx.x) * 8 + (tid >> 5);

    if constexpr (PEDACOS == 16) {
        const int l16 = lane & 15;
        const int d = onda / V * 2 + (lane >> 4);
        const int m0 = onda % V * TOKENS_POR_VAGA;
        const int m_via = m0 + (l16 & 3);
        const int r_via = l16 >> 2;

        f3_gdn::v4i32 wv[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            wv[r] = f3_gdn::carregar_peso<true>(
                reinterpret_cast<const f3_gdn::v4i32*>(W + size_t(d * 4 + r) * leiaute_densas::passo_linha_int8(K)) + l16);
        }
        const float esc = escala[d * 4 + r_via];
        const uint16_t norm = normado[size_t(m_via) * f3_qsahc::LINHAS_HC_CIMA + r_via * f3_qsahc::HIDDEN + d];
        uint4 xa[TOKENS_POR_VAGA], xb[TOKENS_POR_VAGA];
#pragma unroll
        for (int m = 0; m < TOKENS_POR_VAGA; ++m) {
            const uint4* px = reinterpret_cast<const uint4*>(x + size_t(m0 + m) * K) + 2 * l16;
            xa[m] = px[0];
            xb[m] = px[1];
        }
        __builtin_amdgcn_sched_barrier(0);

        float xf[TOKENS_POR_VAGA][16];
#pragma unroll
        for (int m = 0; m < TOKENS_POR_VAGA; ++m) {
            f3_qsahc::bf16x8_para_f32(xa[m], xf[m]);
            f3_qsahc::bf16x8_para_f32(xb[m], xf[m] + 8);
        }
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll 1
        for (int r = 0; r < 4; ++r) {
            float wf[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) wf[j] = float(int32_t(uint32_t(wv[0][j >> 2]) << (24 - 8 * (j & 3))) >> 24);
            wv[0] = wv[1];
            wv[1] = wv[2];
            wv[2] = wv[3];
            float acc[TOKENS_POR_VAGA] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < 16; ++j)
#pragma unroll
                for (int m = 0; m < TOKENS_POR_VAGA; ++m) acc[m] = __builtin_fmaf(wf[j], xf[m][j], acc[m]);
            s0 = s1;
            s1 = s2;
            s2 = s3;
            s3 = somar_cruzado_m16<2>(somar_cruzado_m16<1>(acc[0], acc[1]), somar_cruzado_m16<1>(acc[2], acc[3]));
        }
        const float g = somar_cruzado_m16<8>(somar_cruzado_m16<4>(s0, s1), somar_cruzado_m16<4>(s2, s3)) * esc;
        const float sig = 1.0f / (1.0f + expf(-g));
        const float nb = f3_qsahc::bf16_para_f32(norm);
        // Depois do passo r, as vias do ramo r têm a mistura dos ramos 0..r; row_ror:4 leva o valor ao ramo seguinte.
        constexpr int ROW_ROR_4 = 0x124;
        float soma = __builtin_fmaf(nb, sig, 0.0f);
#pragma unroll
        for (int r = 1; r < 4; ++r) {
            const int anterior = __builtin_amdgcn_mov_dpp(__float_as_int(soma), ROW_ROR_4, 0xf, 0xf, true);
            soma = __builtin_fmaf(nb, sig, __int_as_float(anterior));
        }
        if (r_via == 3) {
            const uint16_t mix_bf16 = f3_qsahc::f32_para_bf16(soma * (1.0f / f3_qsahc::HC));
            misturado[size_t(m_via) * f3_qsahc::HIDDEN + d] = mix_bf16;
            if constexpr (CAPTURAR_TAP) {
                uint16_t* dst_v = taps.dst[m_via / TOKENS_POR_VAGA];
                if (dst_v != nullptr) {
                    const int m_loc = m_via % TOKENS_POR_VAGA;
                    uint16_t tap = mix_bf16;
                    if (tap_res_hc != nullptr) {
                        const float* base = tap_res_hc + size_t(m_via) * size_t(f3_qsahc::HC * f3_qsahc::HIDDEN) + d;
                        const float s_tap = base[0] + base[f3_qsahc::HIDDEN] + base[2 * f3_qsahc::HIDDEN] +
                                            base[3 * f3_qsahc::HIDDEN];
                        tap = f3_qsahc::f32_para_bf16(s_tap * 0.25f);
                    }
                    dst_v[size_t(m_loc) * size_t(5 * f3_qsahc::HIDDEN) + size_t(d)] = tap;
                }
            }
        }
    } else {
        const int d = onda;
        if (d >= f3_qsahc::HIDDEN) return;
        f3_gdn::v4i32 wv[4];
        if (lane < PEDACOS) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                wv[r] = f3_gdn::carregar_peso<true>(
                    reinterpret_cast<const f3_gdn::v4i32*>(W + size_t(d * 4 + r) * leiaute_densas::passo_linha_int8(K)) + lane);
            }
        }
        const float4 esc4 = *reinterpret_cast<const float4*>(escala + d * 4);
        float norm_meu = 0.0f;
        if (lane < 4 * M) {
            const int r_n = lane / M;
            const int m_n = lane - r_n * M;
            norm_meu = f3_qsahc::bf16_para_f32(
                normado[size_t(m_n) * f3_qsahc::LINHAS_HC_CIMA + r_n * f3_qsahc::HIDDEN + d]);
        }
        float soma[M];
#pragma unroll
        for (int m = 0; m < M; ++m) soma[m] = 0.0f;

        // V = 1..2 (M = 4 ou 8): lê px[0..1] por m direto do L1 (2,56–5,12 KiB) com r em #pragma unroll 1, mantendo <= 76 VGPRs, Occ = 16 e 0 spill.
#pragma unroll 1
        for (int r = 0; r < 4; ++r) {
            const f3_gdn::v4i32 wvr = (r == 0) ? wv[0] : (r == 1) ? wv[1] : (r == 2) ? wv[2] : wv[3];
            float acc[M];
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] = 0.0f;
            if (lane < PEDACOS) {
                float wf[16];
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    wf[j] = float(int32_t(uint32_t(wvr[j >> 2]) << (24 - 8 * (j & 3))) >> 24);
#pragma unroll 1
                for (int m = 0; m < M; ++m) {
                    const uint4* px = reinterpret_cast<const uint4*>(x + size_t(m) * K) + 2 * lane;
                    const uint4 a = px[0];
                    const uint4 b = px[1];
                    float xf[16];
                    f3_qsahc::bf16x8_para_f32(a, xf);
                    f3_qsahc::bf16x8_para_f32(b, xf + 8);
#pragma unroll
                    for (int j = 0; j < 16; ++j) acc[m] = __builtin_fmaf(wf[j], xf[j], acc[m]);
                }
            }
            const float esc_r = (r == 0) ? esc4.x : (r == 1) ? esc4.y : (r == 2) ? esc4.z : esc4.w;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float sr = f3_qsahc::soma_wave32(acc[m]);
                const float nb = __shfl(norm_meu, r * M + m, 32);
                if (lane == 0) {
                    const float g = sr * esc_r;
                    soma[m] += nb * (1.0f / (1.0f + expf(-g)));
                }
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint16_t mix_bf16 = f3_qsahc::f32_para_bf16(soma[m] * (1.0f / f3_qsahc::HC));
                misturado[size_t(m) * f3_qsahc::HIDDEN + d] = mix_bf16;
                if constexpr (CAPTURAR_TAP) {
                    uint16_t* dst_v = taps.dst[m / TOKENS_POR_VAGA];
                    if (dst_v != nullptr && tap_res_hc == nullptr) {
                        dst_v[size_t(m % TOKENS_POR_VAGA) * size_t(5 * f3_qsahc::HIDDEN) + size_t(d)] = mix_bf16;
                    }
                }
            }
        }
        if constexpr (CAPTURAR_TAP) {
            if (tap_res_hc != nullptr && lane < M) {
                uint16_t* dst_v = taps.dst[lane / TOKENS_POR_VAGA];
                if (dst_v != nullptr) {
                    const float* base = tap_res_hc + size_t(lane) * size_t(f3_qsahc::HC * f3_qsahc::HIDDEN);
                    const float s_tap = base[d] + base[f3_qsahc::HIDDEN + d] +
                                        base[2 * f3_qsahc::HIDDEN + d] + base[3 * f3_qsahc::HIDDEN + d];
                    dst_v[size_t(lane % TOKENS_POR_VAGA) * size_t(5 * f3_qsahc::HIDDEN) + size_t(d)] =
                        f3_qsahc::f32_para_bf16(s_tap * 0.25f);
                }
            }
        }
    }
}

/**
 * Blocos de 256 threads para `densa_hc_cima_valu_m1_m16`.
 *
 * @return uint32_t blocos na grade (`HIDDEN / 16` em `HC_POSTO == 256`, `HIDDEN / 8` em `HC_POSTO == 320`)
 */
constexpr uint32_t blocos_hc_cima_valu_m1_m16() {
    return uint32_t(f3_qsahc::LOWRANK == 256 ? f3_qsahc::HIDDEN / 16 : f3_qsahc::HIDDEN / 8);
}

/**
 * Projeção HC_up + mistura dos 4 ramos (HC_LARGURA × HC_POSTO) dedicada ao decode `M = 1` real (`__launch_bounds__(256, 2)`,
 * `0` LDS, `0` barreiras, `100% δ = 0` contra o token `0` de `densa_hc_cima_valu_lote_m16<1>`).
 *
 * @tparam CAPTURAR_TAP quando `true`, grava o tap DFlash2 do token `0` em `taps.dst[0]`
 * @param W peso INT8 ou `Int8-6b-Patch` `[HC_LARGURA][HC_POSTO]` permutado `d * 4 + r`
 * @param escala escala FP32 `[HC_LARGURA]`
 * @param x ativação BF16 `[1][HC_POSTO]` (`hc_silu`)
 * @param normado entrada BF16 `[1][HC_LARGURA]` (`hc_norm`)
 * @param misturado saída BF16 `[1][OCULTO]` (`hc_mix`)
 * @param tap_res_hc resíduo pós-MoE FP32 `[1][4][OCULTO]` da camada anterior (`nullptr` no Qwen4)
 * @param taps ponteiro opcional `taps.dst[0]` para captura DFlash2
 * @return void
 * @llmdoc Preserva bit a bit a árvore de redução `D = 1 -> 2 -> 4 -> 8` (e `16` em `LOWRANK == 320`) e a cadeia de
 *   mistura dos 4 ramos de `densa_hc_cima_valu_lote_m16<1>`.
 */
template <bool CAPTURAR_TAP = false>
__global__ void __launch_bounds__(256, 2) densa_hc_cima_valu_m1_m16(
    const int8_t* __restrict__ W,
    const float* __restrict__ escala,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ normado,
    uint16_t* __restrict__ misturado,
    const float* __restrict__ tap_res_hc = nullptr,
    BancoTapsVerifyM16<1> taps = {}) {
    constexpr int K = f3_qsahc::LOWRANK;
    constexpr int PEDACOS = K / 16;
    static_assert(PEDACOS == 16 || PEDACOS <= 32, "LOWRANK must fit in one wave32");

    const bool eh_p6b = int8_6b_patch_lossless::eh_banco_int8_6b_patch(W);
    const auto vis_p6b = eh_p6b ? int8_6b_patch_lossless::abrir_visao_int8_6b_patch(W)
                                : int8_6b_patch_lossless::VisaoInt8Fixo6bPatch{};

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int onda = int(blockIdx.x) * 8 + (tid >> 5);

    if constexpr (PEDACOS == 16) {
        const int l16 = lane & 15;
        const int d = onda * 2 + (lane >> 4);
        if (d >= f3_qsahc::HIDDEN) return;
        const int r_via = l16 & 3;

        f3_gdn::v4i32 wv[4];
        int8_6b_patch_lossless::PacoteBase16Int8P6B pct[4];
        if (eh_p6b) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                pct[r] = int8_6b_patch_lossless::pedir_base16_int8_6b_patch<true>(
                    vis_p6b, uint32_t(d * 4 + r) * uint32_t(PEDACOS) + uint32_t(l16));
            }
        } else {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                wv[r] = f3_gdn::carregar_peso<true>(
                    reinterpret_cast<const f3_gdn::v4i32*>(W + size_t(d * 4 + r) * leiaute_densas::passo_linha_int8(K)) + l16);
            }
        }
        const float esc = escala[d * 4 + r_via];
        const uint16_t norm = normado[r_via * f3_qsahc::HIDDEN + d];
        const uint4* px = reinterpret_cast<const uint4*>(x) + 2 * l16;
        const uint4 xa = px[0];
        const uint4 xb = px[1];
        __builtin_amdgcn_sched_barrier(0);

        float xf[16];
        f3_qsahc::bf16x8_para_f32(xa, xf);
        f3_qsahc::bf16x8_para_f32(xb, xf + 8);

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float wf[16];
            if (eh_p6b) {
                int8_6b_patch_lossless::reconstruir_fatia16_f32_int8_6b_patch(
                    vis_p6b, pct[r], uint32_t(d * 4 + r) * uint32_t(PEDACOS) + uint32_t(l16), wf);
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    wf[j] = float(int32_t(uint32_t(wv[r][j >> 2]) << (24 - 8 * (j & 3))) >> 24);
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) acc[r] = __builtin_fmaf(wf[j], xf[j], acc[r]);
        }

        float s = somar_cruzado_m16<2>(somar_cruzado_m16<1>(acc[0], acc[1]), somar_cruzado_m16<1>(acc[2], acc[3]));
        s += f3_qsahc::trocar_xor<4>(s);
        s += f3_qsahc::trocar_xor<8>(s);
        const float g = s * esc;
        const float sig = 1.0f / (1.0f + expf(-g));
        const float nb = f3_qsahc::bf16_para_f32(norm);
        constexpr int ROW_ROR_1 = 0x121;
        float soma = __builtin_fmaf(nb, sig, 0.0f);
#pragma unroll
        for (int r = 1; r < 4; ++r) {
            const int anterior = __builtin_amdgcn_mov_dpp(__float_as_int(soma), ROW_ROR_1, 0xf, 0xf, true);
            soma = __builtin_fmaf(nb, sig, __int_as_float(anterior));
        }
        if (l16 == 3) {
            const uint16_t mix_bf16 = f3_qsahc::f32_para_bf16(soma * (1.0f / f3_qsahc::HC));
            misturado[d] = mix_bf16;
            if constexpr (CAPTURAR_TAP) {
                uint16_t* dst_v = taps.dst[0];
                if (dst_v != nullptr) {
                    uint16_t tap = mix_bf16;
                    if (tap_res_hc != nullptr) {
                        const float* base = tap_res_hc + d;
                        const float s_tap = base[0] + base[f3_qsahc::HIDDEN] + base[2 * f3_qsahc::HIDDEN] +
                                            base[3 * f3_qsahc::HIDDEN];
                        tap = f3_qsahc::f32_para_bf16(s_tap * 0.25f);
                    }
                    dst_v[d] = tap;
                }
            }
        }
    } else {
        const int d = onda;
        if (d >= f3_qsahc::HIDDEN) return;
        f3_gdn::v4i32 wv[4];
        int8_6b_patch_lossless::PacoteBase16Int8P6B pct[4];
        uint4 xa{}, xb{};
        if (lane < PEDACOS) {
            const uint4* px = reinterpret_cast<const uint4*>(x) + 2 * lane;
            xa = px[0];
            xb = px[1];
            if (eh_p6b) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    pct[r] = int8_6b_patch_lossless::pedir_base16_int8_6b_patch<true>(
                        vis_p6b, uint32_t(d * 4 + r) * uint32_t(PEDACOS) + uint32_t(lane));
                }
            } else {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    wv[r] = f3_gdn::carregar_peso<true>(
                        reinterpret_cast<const f3_gdn::v4i32*>(W + size_t(d * 4 + r) * leiaute_densas::passo_linha_int8(K)) + lane);
                }
            }
        }
        const float4 esc4 = *reinterpret_cast<const float4*>(escala + d * 4);
        float norm_meu = 0.0f;
        if (lane < 4) {
            norm_meu = f3_qsahc::bf16_para_f32(normado[lane * f3_qsahc::HIDDEN + d]);
        }
        float xf[16];
        if (lane < PEDACOS) {
            f3_qsahc::bf16x8_para_f32(xa, xf);
            f3_qsahc::bf16x8_para_f32(xb, xf + 8);
        }
        float soma = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float acc = 0.0f;
            if (lane < PEDACOS) {
                float wf[16];
                if (eh_p6b) {
                    int8_6b_patch_lossless::reconstruir_fatia16_f32_int8_6b_patch(
                        vis_p6b, pct[r], uint32_t(d * 4 + r) * uint32_t(PEDACOS) + uint32_t(lane), wf);
                } else {
#pragma unroll
                    for (int j = 0; j < 16; ++j)
                        wf[j] = float(int32_t(uint32_t(wv[r][j >> 2]) << (24 - 8 * (j & 3))) >> 24);
                }
#pragma unroll
                for (int j = 0; j < 16; ++j) acc = __builtin_fmaf(wf[j], xf[j], acc);
            }
            const float esc_r = (r == 0) ? esc4.x : (r == 1) ? esc4.y : (r == 2) ? esc4.z : esc4.w;
            const float sr = f3_qsahc::soma_wave32(acc);
            const float nb = __shfl(norm_meu, r, 32);
            if (lane == 0) {
                const float g = sr * esc_r;
                soma += nb * (1.0f / (1.0f + expf(-g)));
            }
        }
        if (lane == 0) {
            const uint16_t mix_bf16 = f3_qsahc::f32_para_bf16(soma * (1.0f / f3_qsahc::HC));
            misturado[d] = mix_bf16;
            if constexpr (CAPTURAR_TAP) {
                uint16_t* dst_v = taps.dst[0];
                if (dst_v != nullptr) {
                    if (tap_res_hc != nullptr) {
                        const float s_tap = tap_res_hc[d] + tap_res_hc[f3_qsahc::HIDDEN + d] +
                                            tap_res_hc[2 * f3_qsahc::HIDDEN + d] + tap_res_hc[3 * f3_qsahc::HIDDEN + d];
                        dst_v[d] = f3_qsahc::f32_para_bf16(s_tap * 0.25f);
                    } else {
                        dst_v[d] = mix_bf16;
                    }
                }
            }
        }
    }
}

/**
 * Converte a ativação BF16 [4·V][2560] para o leiaute F16 permutado exigido por f3s::calcular_unidade_int8.
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @param x ativação BF16 [4·V][2560] (hc_mix final)
 * @param x_f16 saída U32 [4·V][1280] (pares F16 no leiaute SUB = 16)
 * @return void
 * @llmdoc Grid (4·V) × 256. Reproduz exatamente a permutação de f3s::carregar_ativacao_linhas<M, 2560, 16> para que
 *   lm_head_faixa_lote_m16 leia os 80 KiB direto do L2 sem recomputar a conversão em 320 blocos.
 */
template <int V>
__global__ void __launch_bounds__(256) cabeca_converter_x_f16_lote_m16(const uint16_t* __restrict__ x,
                                                                       uint32_t* __restrict__ x_f16) {
    constexpr int K = dimensoes_modelo::OCULTO;
    constexpr int SUB = 16;
    const int m = int(blockIdx.x);
    const uint32_t* xm = reinterpret_cast<const uint32_t*>(x + size_t(m) * K);
    uint32_t* ym = x_f16 + size_t(m) * (K / 2);
    for (int i = int(threadIdx.x); i < K / 2; i += 256) {
        const uint32_t par = xm[i];
        const float a = __uint_as_float(par << 16);
        const float b = __uint_as_float(par & 0xFFFF0000u);
        const f3s::meio2 h = {(_Float16)a, (_Float16)b};
        const int k = 2 * i;
        const int c = k / SUB;
        const int j = (k % SUB) / 8;
        ym[(j * (K / SUB) + c) * 4 + (k % 8) / 2] = __builtin_bit_cast(uint32_t, h);
    }
}

/**
 * Copia a ativação F16 permutada das V vagas para a LDS do grupo e devolve o endereço da cópia.
 *
 * @tparam V número de vagas do conjunto (1..VAGAS_ATIVACAO_CABECA_LDS)
 * @param x_f16 ativação F16 permutada [4·V][OCULTO/2] (cabeca_converter_x_f16_lote_m16)
 * @return endereço da cópia na LDS, com o mesmo leiaute [4·V][OCULTO/2]
 * @llmdoc Cópia palavra a palavra em cargas de 16 B, terminada por __syncthreads; os valores lidos depois são os
 *   mesmos bits de x_f16, que nenhum kernel grava enquanto a cabeça roda. É o contrato de calcular_unidade_int8
 *   (ativação na LDS), o mesmo que draft_cabeca_base_comum_lote_m16 já segue.
 */
template <int V, int M_VAGA = TOKENS_POR_VAGA>
__device__ __forceinline__ const uint32_t* copiar_ativacao_cabeca_lds(const uint32_t* __restrict__ x_f16) {
    constexpr int PALAVRAS = V * M_VAGA * (dimensoes_modelo::OCULTO / 2);
    static_assert(PALAVRAS % 4 == 0, "the copy advances in 16 B words");
    __shared__ __attribute__((aligned(16))) uint32_t x_lds[PALAVRAS];
    const uint4* origem = reinterpret_cast<const uint4*>(x_f16);
    uint4* destino = reinterpret_cast<uint4*>(x_lds);
    for (int i = int(threadIdx.x); i < PALAVRAS / 4; i += int(blockDim.x)) destino[i] = origem[i];
    __syncthreads();
    return x_lds;
}

/**
 * Faixa P4 da cabeça lm_head INT8 para as V vagas com leitura única dos pesos: grava os logits F32 completos do sorteio.
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @tparam BITPACK falso para `global.lm_head.peso` INT8 bruto `[VOCAB][OCULTO]`; verdadeiro para banco `U8_BITPACK_I8` (`global.lm_head.bitpack`)
 * @param x_f16 ativação F16 permutada [4·V][1280] (cabeca_converter_x_f16_lote_m16)
 * @param peso `global.lm_head.peso` INT8 `[VOCAB][OCULTO]` quando `BITPACK=false`, ou banco `U8_BITPACK_I8` com cabeçalho quando `BITPACK=true`
 * @param escala global.lm_head.escala F32 [248320]
 * @param logits_saida logits F32 [4·V][VOCABULARIO]
 * @return void
 * @llmdoc Grid (320) × 128. Cada faixa percorre suas 832 (faixa < 40) ou 768 (faixa >= 40) colunas em unidades de 2
 *   linhas; cada unidade de peso INT8 é pedida uma vez em anel (pedir_unidade_int8) e aplicada às V vagas por
 *   calcular_unidade_int8<2560, 2, 4> + reduzir_borboleta<8>.
 *   Sem spill: dois valores ficam opacos ao compilador por um asm volátil vazio,
 *   que não muda bit nenhum. A ativação recebe um deslocamento zero opaco a cada unidade, e o compilador deixa de içar
 *   para fora do laço de unidades as 80 cargas de 16 B da ativação (invariantes com V = 1), que não cabem nos 256 VGPR
 *   e iam para o scratch. Com V > 1, os pesos da unidade (qv) ficam opacos a cada vaga, e o compilador deixa de içar
 *   para fora do laço de vagas as 80 conversões INT8 → F16 dos pesos; cada vaga converte de novo os mesmos pesos. Só
 *   muda onde os valores moram: as mesmas cargas, as mesmas conversões e as mesmas contas na mesma ordem.
 *   Com V ≤ VAGAS_ATIVACAO_CABECA_LDS, a ativação é lida de uma cópia na LDS
 *   (copiar_ativacao_cabeca_lds).
 */
template <int V, bool BITPACK = false, int M_ATIVOS = TOKENS_POR_VAGA * V>
__global__ void __launch_bounds__(128) cabeca_faixa_lote_m16(const uint32_t* __restrict__ x_f16,
                                                             const uint8_t* __restrict__ peso,
                                                             const float* __restrict__ escala,
                                                             float* __restrict__ logits_saida) {
    static_assert(M_ATIVOS == TOKENS_POR_VAGA * V || (V == 1 && M_ATIVOS == 1), "supported M_ATIVOS");
    constexpr int K = dimensoes_modelo::OCULTO;
    constexpr int M_VAGA = (V == 1 && M_ATIVOS == 1) ? 1 : TOKENS_POR_VAGA;
    constexpr int V_BORB = 2 * M_VAGA;
    constexpr int NL = f3s::cargas_unidade_int8<K, 2>();

    const uint32_t faixa = blockIdx.x;
    const uint32_t col_ini = (faixa < 40u) ? (faixa * 832u) : (40u * 832u + (faixa - 40u) * 768u);
    const uint32_t largura = (faixa < 40u) ? 832u : 768u;
    const uint32_t unidades = largura / 2u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t onda = threadIdx.x >> 5;

    const int idx_b = f3s::indice_borboleta<V_BORB>(int(lane));
    const uint32_t r_lane = uint32_t(idx_b / M_VAGA);
    const uint32_t t_lane = uint32_t(idx_b - int(r_lane) * M_VAGA);
    const bool unica = (lane & uint32_t((f3s::ONDA / V_BORB) - 1)) == 0u;

    const uint32_t* x_origem = x_f16;
    if constexpr (V <= VAGAS_ATIVACAO_CABECA_LDS) x_origem = copiar_ativacao_cabeca_lds<V, M_VAGA>(x_f16);

    bitpack_int8_lossless::VisaoBitpackInt8 vis_bp{};
    if constexpr (BITPACK) vis_bp = bitpack_int8_lossless::abrir_visao_bitpack_int8(peso);

    uint4 qv[NL];
#pragma unroll 1
    for (uint32_t u = onda; u < unidades; u += 4u) {
        const uint32_t base = col_ini + 2u * u;
        if constexpr (BITPACK) {
            const uint32_t sb0 = uint32_t((uint64_t(base) * uint64_t(K)) >> 9);
            bitpack_int8_lossless::PacoteFatia16Bitpack pct[NL];
#pragma unroll
            for (int i = 0; i < NL; ++i) {
                pct[i] = bitpack_int8_lossless::pedir_fatia16_onda_bitpack<false>(
                    vis_bp, sb0 + uint32_t(i), lane);
            }
#pragma unroll
            for (int i = 0; i < NL; ++i) {
                qv[i] = __builtin_bit_cast(uint4, bitpack_int8_lossless::desempacotar_fatia16_v4i32_bitpack(pct[i]));
            }
        } else {
            f3s::pedir_unidade_int8<K, 2>(peso + uint64_t(base) * K, int(lane), qv);
        }
        const uint32_t col = base + r_lane;
        const float esc_col = escala[col];
        uint32_t deslocamento_x = 0u;
        asm volatile("" : "+s"(deslocamento_x));  // zero que o compilador não enxerga: as cargas de x ficam na unidade
        const uint32_t* x_unidade = x_origem + deslocamento_x;
#pragma unroll 1
        for (int v = 0; v < V; ++v) {
            float acc[V_BORB];
            if constexpr (V > 1) {
#pragma unroll
                for (int i = 0; i < NL; ++i)  // mesmos bits; só impede içar a conversão dos pesos para fora das vagas
                    asm volatile("" : "+v"(qv[i].x), "+v"(qv[i].y), "+v"(qv[i].z), "+v"(qv[i].w));
            }
            f3s::calcular_unidade_int8<K, 2, M_VAGA>(qv, x_unidade + size_t(v * M_VAGA) * (K / 2), int(lane), acc);
            f3s::reduzir_borboleta<V_BORB>(acc, int(lane));
            const float val = acc[0] * esc_col;
            if (unica) logits_saida[size_t(v * M_VAGA + int(t_lane)) * dimensoes_modelo::VOCABULARIO + col] = val;
        }
    }
}

/**
 * Carrega uma fatia [M][KT] de ativações BF16 na LDS com passo (KT + 8) para evitar conflitos de banco (WMMA).
 *
 * @tparam M linhas de ativação (8, 12 ou 16)
 * @tparam KT largura da fatia em BF16 (múltiplo de 32)
 * @tparam THREADS threads do bloco (múltiplo de 32)
 * @param x ativação BF16 global [M][K]
 * @param K largura total de x
 * @param k_ini deslocamento inicial da fatia
 * @param dst buffer destino em LDS [M][KT + 8]
 * @return void
 */
template <int M, int KT, int THREADS>
__device__ __forceinline__ void carregar_fatia_x_wmma_m16(const uint16_t* __restrict__ x,
                                                          int K,
                                                          int k_ini,
                                                          uint16_t* dst) {
    constexpr int PASSO = KT + 8;
    constexpr int Q_LINHA = KT / 8;
    for (int idx = int(threadIdx.x); idx < M * Q_LINHA; idx += THREADS) {
        const int m = idx / Q_LINHA;
        const int q = idx - m * Q_LINHA;
        *reinterpret_cast<uint4*>(dst + m * PASSO + q * 8) =
            reinterpret_cast<const uint4*>(x + size_t(m) * K + k_ini)[q];
    }
}

/**
 * Corpo da projeção HC_down (324 × 10240 ou 320 × 10240) por WMMA 16×16×16 com Split-K S = 8 intra-bloco, comum ao
 * verify (densa_hc_baixo_wmma_s8_lote_m16) e ao draft (draft_hc_baixo_wmma_s8_m16).
 *
 * @tparam M linhas de ativação simultâneas (1..16)
 * @param W peso INT8 [N][10240]
 * @param escala escala FP32 [N]
 * @param x ativação BF16 [M][10240] (hc_norm)
 * @param N linhas de saída (324 com inject ou 320 no hc_final)
 * @param saida_inject destino FP32 [M][4] (nulo no hc_final)
 * @param saida_silu destino BF16 [M][320] (hc_silu)
 * @return void
 * @llmdoc Grid (ceil(N / 16)) × 256 (8 waves = S = 8 por bloco). A wave w cobre as colunas [64w, 64w + 64) de cada
 *   fatia KT = 512 (20 fatias): 64 B contíguos de peso por linha (metade 0 lê [0..31], metade 1 lê [32..63]) e os
 *   quatro fragmentos A de 16 BF16 da linha min(l16, M - 1), lidos direto da ativação no L2 (os 320 KiB de hc_norm são
 *   lidos por todos os blocos, como antes eram copiados para a LDS por todos eles). Sem LDS de ativação não há barreira
 *   por fatia: no gfx11 em modo WGP cada __syncthreads espera vmcnt(0), e a barreira por fatia deixava a latência de
 *   uma ida à memória exposta 20 vezes por wave. Aqui os pesos e fragmentos da fatia f + 1 saem antes dos quatro WMMA
 *   da fatia f (pré-carga de um passo em registradores). Os operandos e a ordem dos WMMA (k + 0, k + 32, k + 16, k + 48)
 *   são os mesmos do texto anterior com a LDS, assim como a redução acc0 + acc1 + ... + acc7 em ordem fixa pela LDS
 *   (bits iguais por construção; nunca S = 5 B6.3a). A única barreira é a da redução.
 */
template <int M>
__device__ __forceinline__ void corpo_hc_baixo_wmma_s8_m16(const int8_t* __restrict__ W,
                                                           const float* __restrict__ escala,
                                                           const uint16_t* __restrict__ x,
                                                           int N,
                                                           float* __restrict__ saida_inject,
                                                           uint16_t* __restrict__ saida_silu) {
    static_assert(M >= 1 && M <= 16, "corpo_hc_baixo_wmma_s8_m16: M in 1..16");
    constexpr int K = dimensoes_modelo::HC_LARGURA;  // 10240
    constexpr int KT = 512;                          // 8 waves × 64 colunas (1 linha de cache inteira por wave)
    constexpr int NFATIAS = K / KT;                  // 20
    static_assert(K % KT == 0, "HC_LARGURA multiple of 512");

    __shared__ float red[7 * 8 * 32];

    const int lane = int(threadIdx.x & 31u);
    const int onda = int(threadIdx.x >> 5);
    const int l16 = lane & 15;
    const int metade = lane >> 4;
    const int m_linha = min(l16, M - 1);
    const int n0 = int(blockIdx.x) * 16;
    const int n_clamp = min(n0 + l16, N - 1);
    const uint16_t* pa = x + size_t(m_linha) * K + onda * 64;

    f3_gdn::v16i16 a0 = f3_gdn::ler_fragmento(pa + 0);
    f3_gdn::v16i16 a1 = f3_gdn::ler_fragmento(pa + 16);
    f3_gdn::v16i16 a2 = f3_gdn::ler_fragmento(pa + 32);
    f3_gdn::v16i16 a3 = f3_gdn::ler_fragmento(pa + 48);

    const bool eh_p6b = int8_6b_patch_lossless::eh_banco_int8_6b_patch(W);
    const auto vis_p6b = eh_p6b ? int8_6b_patch_lossless::abrir_visao_int8_6b_patch(W)
                                : int8_6b_patch_lossless::VisaoInt8Fixo6bPatch{};

    f3_gdn::v8f32 acc = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t idx16_base = uint32_t(n_clamp) * uint32_t(K >> 4) + uint32_t(onda * 4 + 2 * metade);
    const int8_t* pl = W + size_t(n_clamp) * leiaute_densas::passo_linha_int8(K) + onda * 64 + 32 * metade;
    f3_gdn::v4i32 m0{}, m1{};
    int8_6b_patch_lossless::PacotePar32Int8P6B pct_prox{};
    if (eh_p6b) {
        pct_prox = int8_6b_patch_lossless::pedir_par32_int8_6b_patch<false>(vis_p6b, idx16_base);
    } else {
        m0 = f3_gdn::carregar_peso<false>(reinterpret_cast<const f3_gdn::v4i32*>(pl) + 0);
        m1 = f3_gdn::carregar_peso<false>(reinterpret_cast<const f3_gdn::v4i32*>(pl) + 1);
    }
#pragma unroll 1
    for (int f = 0; f < NFATIAS; ++f) {
        f3_gdn::v4i32 c0 = m0;
        f3_gdn::v4i32 c1 = m1;
        const auto pct_cur = pct_prox;
        const f3_gdn::v16i16 b0 = a0;
        const f3_gdn::v16i16 b1 = a1;
        const f3_gdn::v16i16 b2 = a2;
        const f3_gdn::v16i16 b3 = a3;
        if (f + 1 < NFATIAS) {
            const int kf = (f + 1) * KT;
            if (eh_p6b) {
                pct_prox = int8_6b_patch_lossless::pedir_par32_int8_6b_patch<false>(
                    vis_p6b, idx16_base + uint32_t(kf >> 4));
            } else {
                const auto* p64 = reinterpret_cast<const f3_gdn::v4i32*>(pl + kf);
                m0 = f3_gdn::carregar_peso<false>(p64 + 0);
                m1 = f3_gdn::carregar_peso<false>(p64 + 1);
            }
            a0 = f3_gdn::ler_fragmento(pa + kf + 0);
            a1 = f3_gdn::ler_fragmento(pa + kf + 16);
            a2 = f3_gdn::ler_fragmento(pa + kf + 32);
            a3 = f3_gdn::ler_fragmento(pa + kf + 48);
        }
        if (eh_p6b) {
            int8_6b_patch_lossless::i32x4_p6b u0{}, u1{};
            int8_6b_patch_lossless::reconstruir_par32_v4i32_int8_6b_patch(
                vis_p6b, pct_cur, idx16_base + uint32_t((f * KT) >> 4), u0, u1);
            c0 = __builtin_bit_cast(f3_gdn::v4i32, u0);
            c1 = __builtin_bit_cast(f3_gdn::v4i32, u1);
        }
        f3_gdn::v4i32 o0;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            o0[i] = __builtin_amdgcn_permlanex16(c0[i], c0[i], 0x76543210u, 0xfedcba98u, false, false);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, f3_gdn::int8_para_bf16(metade ? o0 : c0), acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b2, f3_gdn::int8_para_bf16(metade ? c0 : o0), acc);
        f3_gdn::v4i32 o1;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            o1[i] = __builtin_amdgcn_permlanex16(c1[i], c1[i], 0x76543210u, 0xfedcba98u, false, false);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, f3_gdn::int8_para_bf16(metade ? o1 : c1), acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b3, f3_gdn::int8_para_bf16(metade ? c1 : o1), acc);
    }

    if (onda > 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) red[((onda - 1) * 8 + i) * 32 + lane] = acc[i];
    }
    __syncthreads();

    if (onda == 0) {
        const int n = n0 + l16;
        if (n >= N) return;
        const float e = escala[n];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float s = acc[i];
#pragma unroll
            for (int w = 0; w < 7; ++w) s += red[(w * 8 + i) * 32 + lane];
            const int m = 2 * i + metade;
            if (m < M) {
                const float v = s * e;
                if (n < f3_qsahc::LOWRANK) {
                    const float u = v * (1.0f / f3_qsahc::HC);
                    saida_silu[m * f3_qsahc::LOWRANK + n] = f3_qsahc::f32_para_bf16(u / (1.0f + expf(-u)));
                } else if (saida_inject) {
                    saida_inject[m * f3_qsahc::HC + (n - f3_qsahc::LOWRANK)] = v;
                }
            }
        }
    }
}

/**
 * Corpo da projeção HC_up + mistura dos 4 ramos (10240 × 320) por WMMA 16×16×16 com K = 320 inteiro na LDS, comum ao
 * verify (densa_hc_cima_wmma_lote_m16) e ao draft (draft_hc_cima_wmma_m16).
 *
 * @tparam M linhas de ativação simultâneas (1..16)
 * @tparam CAPTURAR_TAP quando true, grava também o tap DFlash2 no epílogo (média FP32 dos 4 ramos ou cópia de misturado)
 * @param W peso INT8 [10240][320] permutado d*4 + r
 * @param escala escala FP32 [10240]
 * @param x ativação BF16 [M][320] (hc_silu)
 * @param normado entrada BF16 [M][10240] (hc_norm)
 * @param misturado saída BF16 [M][2560] (hc_mix)
 * @param tap_res_hc resíduo pós-MoE FP32 [M][4][2560] da camada anterior (Flash-Next; nullptr no Qwen4)
 * @param tap_dst destino BF16 da fatia do tap em taps_brutos + tap_idx * OCULTO
 * @param tap_m_max número de linhas iniciais capturadas no tap
 * @return void
 * @llmdoc Grid (80) × 256 (8 waves × 16 linhas = 128 linhas/bloco = 32 dims d). Antes da cópia de hc_silu para a LDS e
 *   da barreira, cada lane já pede os 5 × 64 B de peso da sua linha, a escala e os oito normado do epílogo; antes, os
 *   pesos saíam um passo de 64 por vez depois da barreira (cinco idas à memória em série) e os normado só no epílogo.
 *   O laço dos cinco passos fica todo em registradores. Operandos, ordem dos WMMA, epílogo e redução trocar_xor 1, 2
 *   são os mesmos do texto anterior: bits iguais por construção.
 */
template <int M, bool CAPTURAR_TAP = false>
__device__ __forceinline__ void corpo_hc_cima_wmma_m16(const int8_t* __restrict__ W,
                                                       const float* __restrict__ escala,
                                                       const uint16_t* __restrict__ x,
                                                       const uint16_t* __restrict__ normado,
                                                       uint16_t* __restrict__ misturado,
                                                       const float* __restrict__ tap_res_hc = nullptr,
                                                       BancoTapsVerifyM16<(M + TOKENS_POR_VAGA - 1) / TOKENS_POR_VAGA> taps = {}) {
    static_assert(M >= 1 && M <= 16, "corpo_hc_cima_wmma_m16: M in 1..16");
    constexpr int K = f3_qsahc::LOWRANK;  // 320
    constexpr int PASSO = K + 8;          // 328
    constexpr int BLOCOS64 = K / 64;      // 5
    static_assert(K % 64 == 0, "LOWRANK multiple of 64");

    const bool eh_p6b = int8_6b_patch_lossless::eh_banco_int8_6b_patch(W);
    const auto vis_p6b = eh_p6b ? int8_6b_patch_lossless::abrir_visao_int8_6b_patch(W)
                                : int8_6b_patch_lossless::VisaoInt8Fixo6bPatch{};

    __shared__ __attribute__((aligned(16))) uint16_t lds_x[M * PASSO];

    const int lane = int(threadIdx.x & 31u);
    const int onda = int(threadIdx.x >> 5);
    const int l16 = lane & 15;
    const int metade = lane >> 4;
    const int m_linha = min(l16, M - 1);
    const int n0 = (int(blockIdx.x) * 8 + onda) * 16;
    const bool ativa = n0 < f3_qsahc::LINHAS_HC_CIMA;
    const int n = ativa ? n0 + l16 : 0;
    const int d = n >> 2;
    const int r = n & 3;

    f3_gdn::v4i32 w0[BLOCOS64];
    f3_gdn::v4i32 w1[BLOCOS64];
    float esc = 0.0f;
    float nv[8];
    if (ativa) {
        if (eh_p6b) {
            const uint32_t idx16_base = uint32_t(n) * uint32_t(K >> 4) + uint32_t(2 * metade);
            int8_6b_patch_lossless::PacotePar32Int8P6B pct[BLOCOS64];
#pragma unroll
            for (int b = 0; b < BLOCOS64; ++b) {
                pct[b] = int8_6b_patch_lossless::pedir_par32_int8_6b_patch<false>(
                    vis_p6b, idx16_base + uint32_t(b * 4));
            }
#pragma unroll
            for (int b = 0; b < BLOCOS64; ++b) {
                int8_6b_patch_lossless::i32x4_p6b u0{}, u1{};
                int8_6b_patch_lossless::reconstruir_par32_v4i32_int8_6b_patch(
                    vis_p6b, pct[b], idx16_base + uint32_t(b * 4), u0, u1);
                w0[b] = __builtin_bit_cast(f3_gdn::v4i32, u0);
                w1[b] = __builtin_bit_cast(f3_gdn::v4i32, u1);
            }
        } else {
            const int8_t* pl = W + size_t(n) * leiaute_densas::passo_linha_int8(K) + 32 * metade;
#pragma unroll
            for (int b = 0; b < BLOCOS64; ++b) {
                const auto* p64 = reinterpret_cast<const f3_gdn::v4i32*>(pl + b * 64);
                w0[b] = f3_gdn::carregar_peso<false>(p64 + 0);
                w1[b] = f3_gdn::carregar_peso<false>(p64 + 1);
            }
        }
        esc = escala[n];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = 2 * i + metade;
            nv[i] = (m < M) ? f3_qsahc::bf16_para_f32(
                                  normado[size_t(m) * f3_qsahc::LINHAS_HC_CIMA + r * f3_qsahc::HIDDEN + d])
                            : 0.0f;
        }
    }
    carregar_fatia_x_wmma_m16<M, K, 256>(x, K, 0, lds_x);
    __syncthreads();
    if (!ativa) return;

    f3_gdn::v8f32 acc = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int b = 0; b < BLOCOS64; ++b) {
        const int k0 = b * 64;
        f3_gdn::v4i32 o0;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            o0[i] = __builtin_amdgcn_permlanex16(w0[b][i], w0[b][i], 0x76543210u, 0xfedcba98u, false, false);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            f3_gdn::ler_fragmento(lds_x + m_linha * PASSO + k0 + 0),
            f3_gdn::int8_para_bf16(metade ? o0 : w0[b]), acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            f3_gdn::ler_fragmento(lds_x + m_linha * PASSO + k0 + 32),
            f3_gdn::int8_para_bf16(metade ? w0[b] : o0), acc);
        f3_gdn::v4i32 o1;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            o1[i] = __builtin_amdgcn_permlanex16(w1[b][i], w1[b][i], 0x76543210u, 0xfedcba98u, false, false);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            f3_gdn::ler_fragmento(lds_x + m_linha * PASSO + k0 + 16),
            f3_gdn::int8_para_bf16(metade ? o1 : w1[b]), acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            f3_gdn::ler_fragmento(lds_x + m_linha * PASSO + k0 + 48),
            f3_gdn::int8_para_bf16(metade ? w1[b] : o1), acc);
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = 2 * i + metade;
        float termo = 0.0f;
        if (m < M) {
            const float val = acc[i] * esc;
            termo = nv[i] * (1.0f / (1.0f + expf(-val)));
        }
        termo += f3_qsahc::trocar_xor<1>(termo);
        termo += f3_qsahc::trocar_xor<2>(termo);
        if (r == 0 && m < M) {
            const uint16_t mix_bf16 = f3_qsahc::f32_para_bf16(termo * (1.0f / f3_qsahc::HC));
            misturado[size_t(m) * f3_qsahc::HIDDEN + d] = mix_bf16;
            if constexpr (CAPTURAR_TAP) {
                uint16_t* dst_v = taps.dst[m / TOKENS_POR_VAGA];
                if (dst_v != nullptr) {
                    const int m_loc = m % TOKENS_POR_VAGA;
                    if (tap_res_hc != nullptr) {
                        const float* base = tap_res_hc + size_t(m) * size_t(f3_qsahc::HC * f3_qsahc::HIDDEN);
                        const float s_tap = base[d] + base[f3_qsahc::HIDDEN + d] +
                                            base[2 * f3_qsahc::HIDDEN + d] + base[3 * f3_qsahc::HIDDEN + d];
                        dst_v[size_t(m_loc) * size_t(5 * f3_qsahc::HIDDEN) + size_t(d)] =
                            f3_qsahc::f32_para_bf16(s_tap * 0.25f);
                    } else {
                        dst_v[size_t(m_loc) * size_t(5 * f3_qsahc::HIDDEN) + size_t(d)] = mix_bf16;
                    }
                }
            }
        }
    }
}

/**
 * Projeção densa W8A16 por WMMA 16×16×16 BF16→FP32 sem LDS de ativação, com pré-carga de um passo K64 (V ∈ 1..4).
 *
 * @tparam V número de vagas do conjunto (1..4 -> M = 4, 8, 12 ou 16)
 * @tparam K largura da entrada (múltiplo de 64)
 * @tparam KT mantido na assinatura por compatibilidade dos chamadores (múltiplo de 64)
 * @tparam ONDAS_BLK waves por bloco (4 ou 8)
 * @tparam NTIL tiles de 16 linhas por wave (1 ou 2)
 * @param W peso INT8 [N][K]
 * @param escala escala FP32 [N]
 * @param x ativação BF16 [4·V][K]
 * @param N linhas de saída
 * @param saida destino FP32 [4·V][passo_saida > 0 ? passo_saida : N]
 * @param passo_saida passo entre linhas de saída em elementos FP32 (0 = usa N)
 * @param mapa_saida código `MAPA_SAIDA_*` (`MAPA_SAIDA_LINEAR` ou `MAPA_SAIDA_QSA_INT8_SELETIVO`)
 * @return void
 * @llmdoc Grid (ceil(N / (16·ONDAS_BLK·NTIL))) × (32·ONDAS_BLK). Zero LDS e zero barreiras no laço K: lê x direto do
 *   L1/L2 (20–80 KiB) e antecipa pesos e fragmentos A do bloco K64 seguinte antes dos 4 WMMA do atual (δ = 0 contra a
 *   versão com LDS).
 */
template <int V, int K, int KT, int ONDAS_BLK, int NTIL, int M_ATIVOS = TOKENS_POR_VAGA * V>
__global__ void __launch_bounds__(ONDAS_BLK * 32) densa_w8a16_wmma_lote_m16(const int8_t* __restrict__ W,
                                                                            const float* __restrict__ escala,
                                                                            const uint16_t* __restrict__ x,
                                                                            int N,
                                                                            float* __restrict__ saida,
                                                                            int passo_saida = 0,
                                                                            uint8_t mapa_saida = MAPA_SAIDA_LINEAR) {
    static_assert(K % KT == 0 && KT % 64 == 0, "KT must divide K and be a multiple of 64 (cache line)");
    constexpr int M = M_ATIVOS;
    constexpr int M_PARES = (M + 1) / 2;
    constexpr int NBLOCOS64 = K / 64;

    const bool eh_p6b = int8_6b_patch_lossless::eh_banco_int8_6b_patch(W);
    const auto vis_p6b = eh_p6b ? int8_6b_patch_lossless::abrir_visao_int8_6b_patch(W)
                                : int8_6b_patch_lossless::VisaoInt8Fixo6bPatch{};

    const int lane = int(threadIdx.x & 31u);
    const int onda = int(threadIdx.x >> 5);
    const int l16 = lane & 15;
    const int metade = lane >> 4;
    const int m_linha = min(l16, M - 1);
    const int n0_base = (int(blockIdx.x) * ONDAS_BLK + onda) * (16 * NTIL);

    if (n0_base >= N) return;

    f3_gdn::v8f32 acc[NTIL];
    bool ativa[NTIL];
#pragma unroll
    for (int t = 0; t < NTIL; ++t) {
        acc[t] = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
        const int n0 = n0_base + t * 16;
        ativa[t] = (n0 < N);
    }
    const uint16_t* pa = x + size_t(m_linha) * K;
    f3_gdn::v16i16 a0 = f3_gdn::ler_fragmento(pa + 0);
    f3_gdn::v16i16 a1 = f3_gdn::ler_fragmento(pa + 16);
    f3_gdn::v16i16 a2 = f3_gdn::ler_fragmento(pa + 32);
    f3_gdn::v16i16 a3 = f3_gdn::ler_fragmento(pa + 48);

    const int8_t* pl[NTIL];
    uint32_t idx16_base[NTIL];
#pragma unroll
    for (int t = 0; t < NTIL; ++t) {
        const int n_clamp = min(n0_base + t * 16 + l16, N - 1);
        idx16_base[t] = uint32_t(n_clamp) * uint32_t(K >> 4) + uint32_t(2 * metade);
        pl[t] = W + size_t(n_clamp) * leiaute_densas::passo_linha_int8(K) + 32 * metade;
    }
    f3_gdn::v4i32 m0[NTIL], m1[NTIL];
    int8_6b_patch_lossless::PacotePar32Int8P6B pct_prox[NTIL];
    if (eh_p6b) {
#pragma unroll
        for (int t = 0; t < NTIL; ++t) {
            pct_prox[t] = int8_6b_patch_lossless::pedir_par32_int8_6b_patch<false>(vis_p6b, idx16_base[t]);
        }
    } else {
#pragma unroll
        for (int t = 0; t < NTIL; ++t) {
            const auto* p64 = reinterpret_cast<const f3_gdn::v4i32*>(pl[t]);
            m0[t] = f3_gdn::carregar_peso<false>(p64 + 0);
            m1[t] = f3_gdn::carregar_peso<false>(p64 + 1);
        }
    }

#pragma unroll 1
    for (int g64 = 0; g64 < NBLOCOS64; ++g64) {
        f3_gdn::v4i32 c0[NTIL], c1[NTIL];
        int8_6b_patch_lossless::PacotePar32Int8P6B pct_cur[NTIL];
#pragma unroll
        for (int t = 0; t < NTIL; ++t) {
            c0[t] = m0[t];
            c1[t] = m1[t];
            pct_cur[t] = pct_prox[t];
        }
        const f3_gdn::v16i16 b0 = a0;
        const f3_gdn::v16i16 b1 = a1;
        const f3_gdn::v16i16 b2 = a2;
        const f3_gdn::v16i16 b3 = a3;
        if (g64 + 1 < NBLOCOS64) {
            const int kf = (g64 + 1) * 64;
            if (eh_p6b) {
#pragma unroll
                for (int t = 0; t < NTIL; ++t) {
                    pct_prox[t] = int8_6b_patch_lossless::pedir_par32_int8_6b_patch<false>(
                        vis_p6b, idx16_base[t] + uint32_t(kf >> 4));
                }
            } else {
#pragma unroll
                for (int t = 0; t < NTIL; ++t) {
                    const auto* p64 = reinterpret_cast<const f3_gdn::v4i32*>(pl[t] + kf);
                    m0[t] = f3_gdn::carregar_peso<false>(p64 + 0);
                    m1[t] = f3_gdn::carregar_peso<false>(p64 + 1);
                }
            }
            a0 = f3_gdn::ler_fragmento(pa + kf + 0);
            a1 = f3_gdn::ler_fragmento(pa + kf + 16);
            a2 = f3_gdn::ler_fragmento(pa + kf + 32);
            a3 = f3_gdn::ler_fragmento(pa + kf + 48);
        }
        if (eh_p6b) {
#pragma unroll
            for (int t = 0; t < NTIL; ++t) {
                int8_6b_patch_lossless::i32x4_p6b u0{}, u1{};
                int8_6b_patch_lossless::reconstruir_par32_v4i32_int8_6b_patch(
                    vis_p6b, pct_cur[t], idx16_base[t] + uint32_t(g64 * 4), u0, u1);
                c0[t] = __builtin_bit_cast(f3_gdn::v4i32, u0);
                c1[t] = __builtin_bit_cast(f3_gdn::v4i32, u1);
            }
        }
#pragma unroll
        for (int t = 0; t < NTIL; ++t) {
            f3_gdn::v4i32 o0;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                o0[i] = __builtin_amdgcn_permlanex16(c0[t][i], c0[t][i], 0x76543210u, 0xfedcba98u, false, false);
            acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, f3_gdn::int8_para_bf16(metade ? o0 : c0[t]), acc[t]);
            acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b2, f3_gdn::int8_para_bf16(metade ? c0[t] : o0), acc[t]);
        }
#pragma unroll
        for (int t = 0; t < NTIL; ++t) {
            f3_gdn::v4i32 o1;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                o1[i] = __builtin_amdgcn_permlanex16(c1[t][i], c1[t][i], 0x76543210u, 0xfedcba98u, false, false);
            acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, f3_gdn::int8_para_bf16(metade ? o1 : c1[t]), acc[t]);
            acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b3, f3_gdn::int8_para_bf16(metade ? c1[t] : o1), acc[t]);
        }
    }

    const int ld_saida_w8 = (passo_saida > 0) ? passo_saida : N;
#pragma unroll
    for (int t = 0; t < NTIL; ++t) {
        if (!ativa[t]) continue;
        const int n = n0_base + t * 16 + l16;
        if (n >= N) continue;
        const int col_out = resolver_coluna_saida_densa_m16(n, 0, mapa_saida);
        const float e = escala[n];
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) {
            const int m = 2 * i + metade;
            if (m < M) saida[size_t(m) * size_t(ld_saida_w8) + size_t(col_out)] = acc[t][i] * e;
        }
    }
}

/**
 * Projeção densa W8A16 WMMA 16×16×16 com Split-K S = 4 determinístico sem LDS de ativação e com pré-carga f + 1.
 *
 * @tparam V número de vagas do conjunto (1..4 -> M = 4, 8, 12 ou 16)
 * @tparam K largura da entrada (múltiplo de 256: 6144 em gdn_out, 4096 em qsa_out, 2560 em ple_val)
 * @param W peso INT8 [N][K]
 * @param escala escala FP32 [N]
 * @param x ativação BF16 [4·V][K]
 * @param N linhas de saída (2560 -> 160 blocos = 4 blocos/CU exatos em 40 CUs)
 * @param saida destino FP32 [4·V][N]
 * @return void
 * @llmdoc Grid (ceil(N/16)) × 128 (4 waves = Split-K S = 4). Usa apenas 768–3.072 B de LDS para a redução final
 *   acc0+acc1+acc2+acc3 (uma única barreira no kernel), antecipando pesos e fragmentos A da fatia f + 1 (δ = 0).
 */
template <int V, int K, int M_ATIVOS = TOKENS_POR_VAGA * V>
__global__ void __launch_bounds__(128) densa_w8a16_wmma_splitk4_lote_m16(const int8_t* __restrict__ W,
                                                                         const float* __restrict__ escala,
                                                                         const uint16_t* __restrict__ x,
                                                                         int N,
                                                                         float* __restrict__ saida) {
    static_assert(K % 256 == 0, "K must be a multiple of 256 for Split-K S = 4 with 64 B/wave");
    constexpr int M = M_ATIVOS;
    constexpr int M_PARES = (M + 1) / 2;
    constexpr int KT = 256;
    constexpr int NFATIAS = K / KT;

    const bool eh_p6b = int8_6b_patch_lossless::eh_banco_int8_6b_patch(W);
    const auto vis_p6b = eh_p6b ? int8_6b_patch_lossless::abrir_visao_int8_6b_patch(W)
                                : int8_6b_patch_lossless::VisaoInt8Fixo6bPatch{};

    __shared__ float red[3 * M_PARES * 32];

    const int lane = int(threadIdx.x & 31u);
    const int onda = int(threadIdx.x >> 5);
    const int l16 = lane & 15;
    const int metade = lane >> 4;
    const int m_linha = min(l16, M - 1);
    const int n0 = int(blockIdx.x) * 16;
    const int n_clamp = min(n0 + l16, N - 1);
    // Cada wave cobre 64 B contíguos da fatia KT = 256: metade 0 lê [0..31], metade 1 lê [32..63].
    const uint32_t idx16_base = uint32_t(n_clamp) * uint32_t(K >> 4) + uint32_t(onda * 4 + 2 * metade);
    const int8_t* pl = W + size_t(n_clamp) * leiaute_densas::passo_linha_int8(K) + onda * 64 + 32 * metade;
    const uint16_t* pa = x + size_t(m_linha) * K + onda * 64;

    f3_gdn::v4i32 m0{}, m1{};
    int8_6b_patch_lossless::PacotePar32Int8P6B pct_prox{};
    if (eh_p6b) {
        pct_prox = int8_6b_patch_lossless::pedir_par32_int8_6b_patch<false>(vis_p6b, idx16_base);
    } else {
        m0 = f3_gdn::carregar_peso<false>(reinterpret_cast<const f3_gdn::v4i32*>(pl) + 0);
        m1 = f3_gdn::carregar_peso<false>(reinterpret_cast<const f3_gdn::v4i32*>(pl) + 1);
    }
    f3_gdn::v16i16 a0 = f3_gdn::ler_fragmento(pa + 0);
    f3_gdn::v16i16 a1 = f3_gdn::ler_fragmento(pa + 16);
    f3_gdn::v16i16 a2 = f3_gdn::ler_fragmento(pa + 32);
    f3_gdn::v16i16 a3 = f3_gdn::ler_fragmento(pa + 48);

    f3_gdn::v8f32 acc = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (int f = 0; f < NFATIAS; ++f) {
        f3_gdn::v4i32 c0 = m0;
        f3_gdn::v4i32 c1 = m1;
        const auto pct_cur = pct_prox;
        const f3_gdn::v16i16 b0 = a0;
        const f3_gdn::v16i16 b1 = a1;
        const f3_gdn::v16i16 b2 = a2;
        const f3_gdn::v16i16 b3 = a3;
        if (f + 1 < NFATIAS) {
            const int kf = (f + 1) * KT;
            if (eh_p6b) {
                pct_prox = int8_6b_patch_lossless::pedir_par32_int8_6b_patch<false>(
                    vis_p6b, idx16_base + uint32_t(kf >> 4));
            } else {
                const auto* p64 = reinterpret_cast<const f3_gdn::v4i32*>(pl + kf);
                m0 = f3_gdn::carregar_peso<false>(p64 + 0);
                m1 = f3_gdn::carregar_peso<false>(p64 + 1);
            }
            a0 = f3_gdn::ler_fragmento(pa + kf + 0);
            a1 = f3_gdn::ler_fragmento(pa + kf + 16);
            a2 = f3_gdn::ler_fragmento(pa + kf + 32);
            a3 = f3_gdn::ler_fragmento(pa + kf + 48);
        }
        if (eh_p6b) {
            int8_6b_patch_lossless::i32x4_p6b u0{}, u1{};
            int8_6b_patch_lossless::reconstruir_par32_v4i32_int8_6b_patch(
                vis_p6b, pct_cur, idx16_base + uint32_t(f * 16), u0, u1);
            c0 = __builtin_bit_cast(f3_gdn::v4i32, u0);
            c1 = __builtin_bit_cast(f3_gdn::v4i32, u1);
        }
        f3_gdn::v4i32 o0;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            o0[i] = __builtin_amdgcn_permlanex16(c0[i], c0[i], 0x76543210u, 0xfedcba98u, false, false);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, f3_gdn::int8_para_bf16(metade ? o0 : c0), acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b2, f3_gdn::int8_para_bf16(metade ? c0 : o0), acc);
        f3_gdn::v4i32 o1;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            o1[i] = __builtin_amdgcn_permlanex16(c1[i], c1[i], 0x76543210u, 0xfedcba98u, false, false);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, f3_gdn::int8_para_bf16(metade ? o1 : c1), acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b3, f3_gdn::int8_para_bf16(metade ? c1 : o1), acc);
    }

    if (onda > 0) {
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) red[((onda - 1) * M_PARES + i) * 32 + lane] = acc[i];
    }
    __syncthreads();

    if (onda == 0) {
        const int n = n0 + l16;
        if (n >= N) return;
        const float e = escala[n];
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) {
            float s = acc[i];
            s += red[(0 * M_PARES + i) * 32 + lane];
            s += red[(1 * M_PARES + i) * 32 + lane];
            s += red[(2 * M_PARES + i) * 32 + lane];
            const int m = 2 * i + metade;
            if (m < M) saida[size_t(m) * N + n] = s * e;
        }
    }
}

/** @llmdoc Bytes entre ladrilhos de 16 linhas de 4 bits da base da cabeça podada do draft. */
inline constexpr size_t PASSO_LADRILHO_CABECA = size_t(leiaute_densas::passo_ladrilho_mxfp4(dimensoes_modelo::OCULTO));

/**
 * Converte 2 palavras MXFP4 (16 nibbles E2M1 em ordem linear) em 1 fragmento WMMA BF16 escalado por 2^-14 (δ = 0).
 *
 * @param w0 primeiros 8 nibbles (elementos k = 0..7)
 * @param w1 segundos 8 nibbles (elementos k = 8..15)
 * @return f3_gdn::v16i16 fragmento de 16 BF16 pronto para __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32
 * @llmdoc Usa tabela de 8 bytes em SGPR via v_perm_b32 (LUT_LO = 0xE3E2E000, LUT_HI = 0xE7E6E5E4, pois todo BF16
 *   E2M1·2^-14 tem 6 bits baixos nulos e cabe em 1 byte após >> 6) + v_lshl_or_b32 com sinais em bits 15/31 (zero
 *   v_cvt_f32_f16 e zero máscara opaca, bit a bit idêntico nas 2^32 palavras incluindo -0,0). O fator 2^14·2^(e8m0-127)
 *   é aplicado uma única vez por grupo K32 no acumulador FP32 do WMMA (f3moe::escala_grupo).
 */
__device__ __forceinline__ f3_gdn::v16i16 e2m1_16_para_bf16(uint32_t w0, uint32_t w1) {
    constexpr uint32_t LUT_LO = 0xE3E2E000u;
    constexpr uint32_t LUT_HI = 0xE7E6E5E4u;
    constexpr uint32_t SEL_M[4] = {0x0C040C00u, 0x0C050C01u, 0x0C060C02u, 0x0C070C03u};
    constexpr uint32_t SEL_S[4] = {0x040C000Cu, 0x050C010Cu, 0x060C020Cu, 0x070C030Cu};
    uint32_t d[8];
    auto conv = [&](uint32_t w, int base) {
        const uint32_t b_par = __builtin_amdgcn_perm(LUT_HI, LUT_LO, w & 0x07070707u);
        const uint32_t b_imp = __builtin_amdgcn_perm(LUT_HI, LUT_LO, (w >> 4) & 0x07070707u);
        const uint32_t s_par = (w << 4) & 0x80808080u;
        const uint32_t s_imp = w & 0x80808080u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t mag = __builtin_amdgcn_perm(b_imp, b_par, SEL_M[i]);
            const uint32_t sig = __builtin_amdgcn_perm(s_imp, s_par, SEL_S[i]);
            d[base + i] = (mag << 6) | sig;
        }
    };
    conv(w0, 0);
    conv(w1, 4);
    return __builtin_bit_cast(f3_gdn::v16i16, d);
}

/**
 * Projeção densa W4A16 (GDN/QSA MXFP4 ladrilhado N16×K32) por WMMA 16×16×16 sem LDS de ativação e com pré-carga K64,
 * com fusão opcional dos CTAs de cauda INT8 das portas b|a em V ∈ 1..4 (δ = 0).
 *
 * @tparam V número de vagas do conjunto (1..4 -> M ∈ {4, 8, 12, 16})
 * @tparam K largura da entrada BF16 (múltiplo de KT)
 * @tparam KT mantido na assinatura por compatibilidade dos chamadores (múltiplo de 64)
 * @tparam ONDAS_BLK ondas por CTA (padrão 8 -> 256 threads; 4 em gdn_in -> 128 threads)
 * @tparam NTIL tiles de 16 linhas por wave (padrão 1; 2 em gdn_in)
 * @tparam TEM_CAUDA_AB quando true, os CTAs com blockIdx.x >= blocos_mxfp4 calculam as N_ab portas INT8 b|a
 * @param W peso U8_MXFP4_DENSA ladrilhado [N/16][K/32][16][16 B]
 * @param escala_e8m0 escala E8M0_DENSA ladrilhada [N/16][K/32][16 B]
 * @param x ativação BF16 [4·V][K]
 * @param N número de linhas de saída MXFP4 calculadas (múltiplo de 16)
 * @param saida destino FP32 [4·V][passo_saida > 0 ? passo_saida : N]
 * @param passo_saida passo entre linhas de saída em elementos FP32 (0 = usa N; acomoda portas a/b INT8 em [N, N+N_ab))
 * @param W_ab peso INT8 das portas GDN b|a [N_ab][K] (usado apenas quando TEM_CAUDA_AB = true)
 * @param escala_ab escala FP32 das portas GDN b|a [N_ab] (usado apenas quando TEM_CAUDA_AB = true)
 * @param N_ab quantidade de linhas INT8 da cauda b|a (0 quando ausente ou TEM_CAUDA_AB = false)
 * @param deslocamento_saida deslocamento inicial de coluna em `saida` usado em `MAPA_SAIDA_LINEAR` (ex.: fatia GDN `v|z`)
 * @param mapa_saida código `MAPA_SAIDA_*` (`MAPA_SAIDA_LINEAR` ou `MAPA_SAIDA_QSA_MXFP4_SELETIVO`)
 * @return void
 * @llmdoc Zero LDS e zero barreiras. Com TEM_CAUDA_AB = true em V ∈ 1..4 funde os CTAs MXFP4 e os 16–24 CTAs INT8 b|a
 *   num único lançamento com 0 B/lane de spill, eliminando 47 lançamentos separados por passo de verify em Flash-Next
 *   (36 em Qwen4) e preservando 100% da ordem de FMA e soma_wave32 (δ = 0).
 */
template <int V, int K, int KT, int ONDAS_BLK = 8, int NTIL = 1, bool TEM_CAUDA_AB = false, int M_ATIVOS = TOKENS_POR_VAGA * V>
__global__ void __launch_bounds__(ONDAS_BLK * 32) densa_w4a16_wmma_lote_m16(const uint8_t* __restrict__ W,
                                                                            const uint8_t* __restrict__ escala_e8m0,
                                                                            const uint16_t* __restrict__ x,
                                                                            int N,
                                                                            float* __restrict__ saida,
                                                                            int passo_saida = 0,
                                                                            const int8_t* __restrict__ W_ab = nullptr,
                                                                            const float* __restrict__ escala_ab = nullptr,
                                                                            int N_ab = 0,
                                                                            int deslocamento_saida = 0,
                                                                            uint8_t mapa_saida = MAPA_SAIDA_LINEAR) {
    static_assert(V >= 1 && V <= VAGAS_MAXIMAS, "V must be in 1..4");
    static_assert(K % KT == 0 && KT % 64 == 0, "KT must divide K and be a multiple of 64");
    static_assert(!TEM_CAUDA_AB || (K % 512 == 0), "TEM_CAUDA_AB requires K multiple of 512");
    constexpr int M = M_ATIVOS;
    constexpr int M_PARES = (M + 1) / 2;
    constexpr int NBLOCOS64 = K / 64;
    constexpr size_t GRUPOS_K = size_t(K / 32);

    const int lane = int(threadIdx.x & 31u);
    const int onda = int(threadIdx.x >> 5);
    const int l16 = lane & 15;
    const int metade = lane >> 4;
    const int m_linha = min(l16, M - 1);
    const int num_tiles = (N + 15) >> 4;
    const int ld_saida = (passo_saida > 0) ? passo_saida : N;

    if (N <= 0) return;
    if constexpr (TEM_CAUDA_AB) {
        const int blocos_mxfp4 = (num_tiles + (ONDAS_BLK * NTIL) - 1) / (ONDAS_BLK * NTIL);
        if (int(blockIdx.x) >= blocos_mxfp4) {
            if (N_ab <= 0 || W_ab == nullptr || escala_ab == nullptr) return;
            const int ln_ab = (int(blockIdx.x) - blocos_mxfp4) * ONDAS_BLK + onda;
            if (ln_ab >= N_ab) return;
            constexpr int FATIAS = K / 512;
            const bool eh_p6b_ab = int8_6b_patch_lossless::eh_banco_int8_6b_patch(W_ab);
            const auto vis_ab = eh_p6b_ab ? int8_6b_patch_lossless::abrir_visao_int8_6b_patch(W_ab)
                                          : int8_6b_patch_lossless::VisaoInt8Fixo6bPatch{};
            const uint32_t idx16_ab = uint32_t(ln_ab) * uint32_t(K >> 4) + uint32_t(lane);
            float acc_ab[M];
#pragma unroll
            for (int m = 0; m < M; ++m) acc_ab[m] = 0.0f;
            const float esc = escala_ab[ln_ab];
            const f3_gdn::v4i32* ptr_w = reinterpret_cast<const f3_gdn::v4i32*>(W_ab + size_t(ln_ab) * leiaute_densas::passo_linha_int8(K)) + lane;
            f3_gdn::v4i32 w_prox{};
            int8_6b_patch_lossless::PacoteBase16Int8P6B pct_prox{};
            if (eh_p6b_ab) pct_prox = int8_6b_patch_lossless::pedir_base16_int8_6b_patch<true>(vis_ab, idx16_ab);
            else w_prox = f3_gdn::carregar_peso<true>(ptr_w);
            __builtin_amdgcn_sched_barrier(0);
            const auto executar_fatia_ab = [&](int fi, auto pedir_prox_tag) __attribute__((always_inline)) {
                constexpr bool PEDIR_PROX = decltype(pedir_prox_tag)::value;
                const int desl_x = fi * 64 + 2 * lane;
                if constexpr (M <= 8) {
                    uint4 x_ab[M][2];
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        const uint4* px = reinterpret_cast<const uint4*>(x + size_t(m) * K) + desl_x;
                        x_ab[m][0] = px[0];
                        x_ab[m][1] = px[1];
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    const f3_gdn::v4i32 wv = w_prox;
                    const auto pct_cur = pct_prox;
                    if constexpr (PEDIR_PROX) {
                        if (eh_p6b_ab)
                            pct_prox = int8_6b_patch_lossless::pedir_base16_int8_6b_patch<true>(
                                vis_ab, idx16_ab + uint32_t((fi + 1) * 32));
                        else
                            w_prox = f3_gdn::carregar_peso<true>(ptr_w + (fi + 1) * 32);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    float wf[16];
                    if (eh_p6b_ab) {
                        int8_6b_patch_lossless::reconstruir_fatia16_f32_int8_6b_patch(
                            vis_ab, pct_cur, idx16_ab + uint32_t(fi * 32), wf);
                    } else {
#pragma unroll
                        for (int j = 0; j < 16; ++j)
                            wf[j] = float(int32_t(uint32_t(wv[j >> 2]) << (24 - 8 * (j & 3))) >> 24);
                    }
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        float xf[16];
                        f3_qsahc::bf16x8_para_f32(x_ab[m][0], xf);
                        f3_qsahc::bf16x8_para_f32(x_ab[m][1], xf + 8);
#pragma unroll
                        for (int j = 0; j < 16; ++j) acc_ab[m] = __builtin_fmaf(wf[j], xf[j], acc_ab[m]);
                    }
                } else {
                    const f3_gdn::v4i32 wv = w_prox;
                    const auto pct_cur = pct_prox;
                    float wf[16];
                    if (eh_p6b_ab) {
                        int8_6b_patch_lossless::reconstruir_fatia16_f32_int8_6b_patch(
                            vis_ab, pct_cur, idx16_ab + uint32_t(fi * 32), wf);
                    } else {
#pragma unroll
                        for (int j = 0; j < 16; ++j)
                            wf[j] = float(int32_t(uint32_t(wv[j >> 2]) << (24 - 8 * (j & 3))) >> 24);
                    }
                    uint4 x_ultimo_a{}, x_ultimo_b{};
#pragma unroll 2
                    for (int m = 0; m < M - 1; ++m) {
                        const uint4* px = reinterpret_cast<const uint4*>(x + size_t(m) * K) + desl_x;
                        const uint4 a = px[0];
                        const uint4 b = px[1];
                        float xf[16];
                        f3_qsahc::bf16x8_para_f32(a, xf);
                        f3_qsahc::bf16x8_para_f32(b, xf + 8);
#pragma unroll
                        for (int j = 0; j < 16; ++j) acc_ab[m] = __builtin_fmaf(wf[j], xf[j], acc_ab[m]);
                    }
                    {
                        const uint4* px_last = reinterpret_cast<const uint4*>(x + size_t(M - 1) * K) + desl_x;
                        x_ultimo_a = px_last[0];
                        x_ultimo_b = px_last[1];
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    if constexpr (PEDIR_PROX) {
                        if (eh_p6b_ab)
                            pct_prox = int8_6b_patch_lossless::pedir_base16_int8_6b_patch<true>(
                                vis_ab, idx16_ab + uint32_t((fi + 1) * 32));
                        else
                            w_prox = f3_gdn::carregar_peso<true>(ptr_w + (fi + 1) * 32);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    {
                        float xf[16];
                        f3_qsahc::bf16x8_para_f32(x_ultimo_a, xf);
                        f3_qsahc::bf16x8_para_f32(x_ultimo_b, xf + 8);
#pragma unroll
                        for (int j = 0; j < 16; ++j) acc_ab[M - 1] = __builtin_fmaf(wf[j], xf[j], acc_ab[M - 1]);
                    }
                }
            };
            if constexpr (FATIAS > 1) {
#pragma unroll 1
                for (int fi = 0; fi < FATIAS - 1; ++fi) executar_fatia_ab(fi, std::true_type{});
            }
            executar_fatia_ab(FATIAS - 1, std::false_type{});
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float s = f3_qsahc::soma_wave32(acc_ab[m]);
                if (lane == 0) saida[size_t(m) * size_t(ld_saida) + size_t(deslocamento_saida + N + ln_ab)] = s * esc;
            }
            return;
        }
    }

    const int tile0_base = (int(blockIdx.x) * ONDAS_BLK + onda) * NTIL;
    if (tile0_base >= num_tiles) return;

    const bool eh_delta = (*reinterpret_cast<const uint32_t*>(escala_e8m0) == mxfp4_delta_e8m0::MAGICA_DELTA_E8M0);
    const auto vis_delta = eh_delta ? mxfp4_delta_e8m0::abrir_visao_delta_e8m0(escala_e8m0)
                                    : mxfp4_delta_e8m0::VisaoDeltaE8M0{};

    f3_gdn::v8f32 acc[NTIL];
    const uint8_t* pw[NTIL];
    const uint8_t* pe[NTIL];
    uint32_t w32_base[NTIL];
    bool ativa[NTIL];
#pragma unroll
    for (int t = 0; t < NTIL; ++t) {
        acc[t] = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
        const int tile = tile0_base + t;
        ativa[t] = (tile < num_tiles);
        const size_t ladrilho = size_t(min(tile, num_tiles - 1));
        const size_t no_ladrilho = size_t(metade) * 16u + size_t(l16);
        pw[t] = W + ladrilho * leiaute_densas::passo_ladrilho_mxfp4(K) + no_ladrilho * 16u;
        pe[t] = escala_e8m0 + ladrilho * GRUPOS_K * 16u + no_ladrilho;
        w32_base[t] = uint32_t(ladrilho * (GRUPOS_K >> 1));
    }
    const uint16_t* pa = x + size_t(m_linha) * K;

    uint4 w_meu[NTIL];
    uint32_t e_meu[NTIL];
#pragma unroll
    for (int t = 0; t < NTIL; ++t) {
        w_meu[t] = f3moe::carregar_peso<true>(pw[t]);
        e_meu[t] = eh_delta
                       ? mxfp4_delta_e8m0::ler_escala_onda32_visao_delta_e8m0(vis_delta, w32_base[t], uint32_t(lane))
                       : f3moe::carregar_escala<false>(pe[t]);
    }
    f3_gdn::v16i16 a0 = f3_gdn::ler_fragmento(pa + 0);
    f3_gdn::v16i16 a1 = f3_gdn::ler_fragmento(pa + 16);
    f3_gdn::v16i16 a2 = f3_gdn::ler_fragmento(pa + 32);
    f3_gdn::v16i16 a3 = f3_gdn::ler_fragmento(pa + 48);

#pragma unroll 1
    for (int g64 = 0; g64 < NBLOCOS64; ++g64) {
        uint4 wc[NTIL];
        uint32_t ec[NTIL];
#pragma unroll
        for (int t = 0; t < NTIL; ++t) {
            wc[t] = w_meu[t];
            ec[t] = e_meu[t];
        }
        const f3_gdn::v16i16 b0 = a0;
        const f3_gdn::v16i16 b1 = a1;
        const f3_gdn::v16i16 b2 = a2;
        const f3_gdn::v16i16 b3 = a3;
        if (g64 + 1 < NBLOCOS64) {
            const size_t off_g = size_t(g64 + 1) * 32u;
#pragma unroll
            for (int t = 0; t < NTIL; ++t) {
                w_meu[t] = f3moe::carregar_peso<true>(pw[t] + off_g * 16u);
                e_meu[t] = eh_delta
                               ? mxfp4_delta_e8m0::ler_escala_onda32_visao_delta_e8m0(
                                     vis_delta, w32_base[t] + uint32_t(g64 + 1), uint32_t(lane))
                               : f3moe::carregar_escala<false>(pe[t] + off_g);
            }
            const int kf = (g64 + 1) * 64;
            a0 = f3_gdn::ler_fragmento(pa + kf + 0);
            a1 = f3_gdn::ler_fragmento(pa + kf + 16);
            a2 = f3_gdn::ler_fragmento(pa + kf + 32);
            a3 = f3_gdn::ler_fragmento(pa + kf + 48);
        }
#pragma unroll
        for (int t = 0; t < NTIL; ++t) {
            const uint4 w_outro = make_uint4(
                __builtin_amdgcn_permlanex16(wc[t].x, wc[t].x, 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(wc[t].y, wc[t].y, 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(wc[t].z, wc[t].z, 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(wc[t].w, wc[t].w, 0x76543210u, 0xfedcba98u, false, false));
            const uint32_t e_outro =
                __builtin_amdgcn_permlanex16(ec[t], ec[t], 0x76543210u, 0xfedcba98u, false, false);
            const uint4 w0 = metade ? w_outro : wc[t];
            const uint4 w1 = metade ? wc[t] : w_outro;
            const float esc0 = f3moe::escala_grupo(metade ? e_outro : ec[t]);
            const float esc1 = f3moe::escala_grupo(metade ? ec[t] : e_outro);

            f3_gdn::v8f32 ag0 = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
            ag0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, e2m1_16_para_bf16(w0.x, w0.y), ag0);
            ag0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, e2m1_16_para_bf16(w0.z, w0.w), ag0);
#pragma unroll
            for (int i = 0; i < M_PARES; ++i) acc[t][i] = __builtin_fmaf(ag0[i], esc0, acc[t][i]);

            f3_gdn::v8f32 ag1 = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
            ag1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b2, e2m1_16_para_bf16(w1.x, w1.y), ag1);
            ag1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b3, e2m1_16_para_bf16(w1.z, w1.w), ag1);
#pragma unroll
            for (int i = 0; i < M_PARES; ++i) acc[t][i] = __builtin_fmaf(ag1[i], esc1, acc[t][i]);
        }
    }

#pragma unroll
    for (int t = 0; t < NTIL; ++t) {
        if (!ativa[t]) continue;
        const int n = (tile0_base + t) * 16 + l16;
        if (n >= N) continue;
        const int col_out = resolver_coluna_saida_densa_m16(n, deslocamento_saida, mapa_saida);
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) {
            const int m = 2 * i + metade;
            if (m < M) saida[size_t(m) * size_t(ld_saida) + size_t(col_out)] = acc[t][i];
        }
    }
}

/**
 * Projeção densa W4A16 (GDN MXFP4 ladrilhado N16×K32) por WMMA Split-K S = 4 sem LDS de ativação e com pré-carga f + 1.
 *
 * @tparam V número de vagas do conjunto (1..4 -> M ∈ {4, 8, 12, 16})
 * @tparam K largura da entrada BF16 (múltiplo de 256: 4096 ou 6144 em gdn_out)
 * @param W peso U8_MXFP4_DENSA ladrilhado [N/16][K/32][16][16 B]
 * @param escala_e8m0 escala E8M0_DENSA ladrilhada [N/16][K/32][16 B]
 * @param x ativação BF16 [4·V][K]
 * @param N linhas de saída (múltiplo de 16: 2048 -> 128 blocos; 2560 -> 160 blocos = 4 blocos/CU)
 * @param saida destino FP32 [4·V][N]
 * @return void
 * @llmdoc Grid (N/16) × 128 (4 waves = Split-K S = 4). Usa apenas 768–3.072 B de LDS para a redução final
 *   onda 0+1+2+3 (uma única barreira no kernel), streaming não temporal nos pesos MXFP4 (carregar_peso<true>) e escalas
 *   cacheáveis (carregar_escala<false>, δ = 0). O próprio código entra na L2 no início (CodigoAquecido).
 */
template <int V, int K, int M_ATIVOS = TOKENS_POR_VAGA * V>
__global__ void __launch_bounds__(128) densa_w4a16_wmma_splitk4_lote_m16(const uint8_t* __restrict__ W,
                                                                         const uint8_t* __restrict__ escala_e8m0,
                                                                         const uint16_t* __restrict__ x,
                                                                         int N,
                                                                         float* __restrict__ saida) {
    static_assert(V >= 1 && V <= VAGAS_MAXIMAS, "V must be in 1..4");
    static_assert(K % 256 == 0, "K must be a multiple of 256 for Split-K S = 4");
    constexpr int M = M_ATIVOS;
    constexpr int M_PARES = (M + 1) / 2;
    constexpr int KT = 256;
    constexpr int NFATIAS = K / KT;
    constexpr size_t GRUPOS_K = size_t(K / 32);

    const bool eh_delta = (*reinterpret_cast<const uint32_t*>(escala_e8m0) == mxfp4_delta_e8m0::MAGICA_DELTA_E8M0);
    const auto vis_delta = eh_delta ? mxfp4_delta_e8m0::abrir_visao_delta_e8m0(escala_e8m0)
                                    : mxfp4_delta_e8m0::VisaoDeltaE8M0{};

    __shared__ float red[3 * M_PARES * 32];
    const CodigoAquecido<1> codigo;

    const int lane = int(threadIdx.x & 31u);
    const int onda = int(threadIdx.x >> 5);
    const int l16 = lane & 15;
    const int metade = lane >> 4;
    const int m_linha = min(l16, M - 1);
    const int tile = int(blockIdx.x);
    const int num_tiles = N >> 4;
    const size_t ladrilho = size_t(min(tile, num_tiles - 1));
    const size_t no_ladrilho = size_t(onda * 2 + metade) * 16u + size_t(l16);
    const uint8_t* pw = W + ladrilho * leiaute_densas::passo_ladrilho_mxfp4(K) + no_ladrilho * 16u;
    const uint8_t* pe = escala_e8m0 + ladrilho * GRUPOS_K * 16u + no_ladrilho;
    const uint32_t w32_base = uint32_t(ladrilho * (GRUPOS_K >> 1) + size_t(onda));
    const uint16_t* pa = x + size_t(m_linha) * K + onda * 64;

    uint4 w_meu = f3moe::carregar_peso<true>(pw);
    uint32_t e_meu = eh_delta
                         ? mxfp4_delta_e8m0::ler_escala_onda32_visao_delta_e8m0(vis_delta, w32_base, uint32_t(lane))
                         : f3moe::carregar_escala<false>(pe);
    f3_gdn::v16i16 a0 = f3_gdn::ler_fragmento(pa + 0);
    f3_gdn::v16i16 a1 = f3_gdn::ler_fragmento(pa + 16);
    f3_gdn::v16i16 a2 = f3_gdn::ler_fragmento(pa + 32);
    f3_gdn::v16i16 a3 = f3_gdn::ler_fragmento(pa + 48);

    f3_gdn::v8f32 acc = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (int f = 0; f < NFATIAS; ++f) {
        const uint4 wc = w_meu;
        const uint32_t ec = e_meu;
        const f3_gdn::v16i16 b0 = a0;
        const f3_gdn::v16i16 b1 = a1;
        const f3_gdn::v16i16 b2 = a2;
        const f3_gdn::v16i16 b3 = a3;
        if (f + 1 < NFATIAS) {
            const size_t off_g = size_t((f + 1) * 8) * 16u;
            w_meu = f3moe::carregar_peso<true>(pw + off_g * 16u);
            e_meu = eh_delta
                        ? mxfp4_delta_e8m0::ler_escala_onda32_visao_delta_e8m0(
                              vis_delta, w32_base + uint32_t((f + 1) * 4), uint32_t(lane))
                        : f3moe::carregar_escala<false>(pe + off_g);
            const int kf = (f + 1) * KT;
            a0 = f3_gdn::ler_fragmento(pa + kf + 0);
            a1 = f3_gdn::ler_fragmento(pa + kf + 16);
            a2 = f3_gdn::ler_fragmento(pa + kf + 32);
            a3 = f3_gdn::ler_fragmento(pa + kf + 48);
        }

        const uint4 w_outro = make_uint4(
            __builtin_amdgcn_permlanex16(wc.x, wc.x, 0x76543210u, 0xfedcba98u, false, false),
            __builtin_amdgcn_permlanex16(wc.y, wc.y, 0x76543210u, 0xfedcba98u, false, false),
            __builtin_amdgcn_permlanex16(wc.z, wc.z, 0x76543210u, 0xfedcba98u, false, false),
            __builtin_amdgcn_permlanex16(wc.w, wc.w, 0x76543210u, 0xfedcba98u, false, false));
        const uint32_t e_outro = __builtin_amdgcn_permlanex16(ec, ec, 0x76543210u, 0xfedcba98u, false, false);
        const uint4 w0 = metade ? w_outro : wc;
        const uint4 w1 = metade ? wc : w_outro;
        const float esc0 = f3moe::escala_grupo(metade ? e_outro : ec);
        const float esc1 = f3moe::escala_grupo(metade ? ec : e_outro);

        f3_gdn::v8f32 ag0 = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
        ag0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, e2m1_16_para_bf16(w0.x, w0.y), ag0);
        ag0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, e2m1_16_para_bf16(w0.z, w0.w), ag0);
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) acc[i] = __builtin_fmaf(ag0[i], esc0, acc[i]);

        f3_gdn::v8f32 ag1 = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
        ag1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b2, e2m1_16_para_bf16(w1.x, w1.y), ag1);
        ag1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b3, e2m1_16_para_bf16(w1.z, w1.w), ag1);
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) acc[i] = __builtin_fmaf(ag1[i], esc1, acc[i]);
    }

    if (onda > 0) {
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) red[((onda - 1) * M_PARES + i) * 32 + lane] = acc[i];
    }
    codigo.soltar();
    __syncthreads();

    if (onda == 0) {
        const int n = tile * 16 + l16;
        if (n >= N) return;
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) {
            float s = acc[i];
            s += red[(0 * M_PARES + i) * 32 + lane];
            s += red[(1 * M_PARES + i) * 32 + lane];
            s += red[(2 * M_PARES + i) * 32 + lane];
            const int m = 2 * i + metade;
            if (m < M) saida[size_t(m) * N + n] = s;
        }
    }
}

/**
 * Projeção HC_down (324 × 10240 ou 320 × 10240) por WMMA 16×16×16 com Split-K S = 8 intra-bloco determinístico.
 *
 * @tparam V número de vagas do conjunto (2, 3 ou 4 -> M = 8, 12 ou 16)
 * @param W peso INT8 [N][10240]
 * @param escala escala FP32 [N]
 * @param x ativação BF16 [4·V][10240] (hc_norm)
 * @param N linhas de saída (324 com inject ou 320 no hc_final)
 * @param saida_inject destino FP32 [4·V][4] (nulo no hc_final)
 * @param saida_silu destino BF16 [4·V][320] (hc_silu)
 * @return void
 * @llmdoc Grid (ceil(N / 16)) × 256 (8 waves = S = 8 por bloco). Corpo em corpo_hc_baixo_wmma_s8_m16 (o mesmo do draft):
 *   sem LDS de ativação e sem barreira por fatia, com a fatia seguinte pedida antes dos WMMA da corrente.
 */
template <int V>
__global__ void __launch_bounds__(256) densa_hc_baixo_wmma_s8_lote_m16(const int8_t* __restrict__ W,
                                                                       const float* __restrict__ escala,
                                                                       const uint16_t* __restrict__ x,
                                                                       int N,
                                                                       float* __restrict__ saida_inject,
                                                                       uint16_t* __restrict__ saida_silu) {
    corpo_hc_baixo_wmma_s8_m16<TOKENS_POR_VAGA * V>(W, escala, x, N, saida_inject, saida_silu);
}

/**
 * Projeção HC_up + mistura dos 4 ramos (10240 × 320) por WMMA 16×16×16 com K = 320 inteiro na LDS,
 * com captura opcional de tap DFlash2 no epílogo quando CAPTURAR_TAP = true.
 *
 * @tparam V número de vagas do conjunto (2, 3 ou 4 -> M = 8, 12 ou 16)
 * @tparam CAPTURAR_TAP quando true, grava também o tap DFlash2 no epílogo
 * @param W peso INT8 [10240][320] permutado d*4 + r
 * @param escala escala FP32 [10240]
 * @param x ativação BF16 [4·V][320] (hc_silu)
 * @param normado entrada BF16 [4·V][10240] (hc_norm)
 * @param misturado saída BF16 [4·V][2560] (hc_mix)
 * @param tap_res_hc resíduo pós-MoE FP32 [M][4][2560] da camada anterior (Flash-Next; nullptr no Qwen4)
 * @param tap_dst destino BF16 da fatia do tap em taps_brutos + tap_idx * OCULTO
 * @param tap_m_max número de linhas iniciais capturadas no tap
 * @return void
 * @llmdoc Grid (80) × 256 (8 waves × 16 linhas = 128 linhas/bloco = 32 dims d). Corpo em corpo_hc_cima_wmma_m16 (o mesmo
 *   do draft): pesos, escala e normado da thread pedidos antes da barreira da LDS.
 */
template <int V, bool CAPTURAR_TAP = false>
__global__ void __launch_bounds__(256) densa_hc_cima_wmma_lote_m16(const int8_t* __restrict__ W,
                                                                   const float* __restrict__ escala,
                                                                   const uint16_t* __restrict__ x,
                                                                   const uint16_t* __restrict__ normado,
                                                                   uint16_t* __restrict__ misturado,
                                                                   const float* __restrict__ tap_res_hc = nullptr,
                                                                   BancoTapsVerifyM16<V> taps = {}) {
    corpo_hc_cima_wmma_m16<TOKENS_POR_VAGA * V, CAPTURAR_TAP>(
        W, escala, x, normado, misturado, tap_res_hc, taps);
}

/**
 * Cabeça lm_head INT8 [248320][H] por faixas em WMMA 16×16×16 BF16→FP32, sem LDS, sem barreiras e com pré-carga de
 * pesos K64: grava os logits F32 completos do sorteio.
 *
 * @tparam V número de vagas do conjunto (1..4 -> M = 4, 8, 12 ou 16)
 * @tparam BITPACK falso para `global.lm_head.peso` INT8 bruto `[VOCAB][OCULTO]`; verdadeiro para banco `U8_BITPACK_I8` (`global.lm_head.bitpack`)
 * @param x ativação BF16 direta [4·V][H] (hc_mix final, sem conversão F16 prévia)
 * @param peso `global.lm_head.peso` INT8 `[VOCAB][OCULTO]` quando `BITPACK=false`, ou banco `U8_BITPACK_I8` com cabeçalho quando `BITPACK=true`
 * @param escala global.lm_head.escala FP32 [248320]
 * @param logits_saida logits F32 [4·V][VOCABULARIO]
 * @return void
 * @llmdoc Grid (320) × 256 (8 waves × TV = 2 tiles = 256 linhas/rodada). Elimina as 30–40 recargas de x na LDS e as
 *   30–40 barreiras __syncthreads() por CTA lendo x (20–80 KiB) direto do L1/L2, antecipando os pesos do bloco K64
 *   seguinte e mantendo a exata ordem de acumulação sub = 0, 1, 2, 3 (k+0, k+16, k+32, k+48) e a partição K7c (δ = 0).
 */
template <int V, bool BITPACK = false, int M_ATIVOS = TOKENS_POR_VAGA * V>
__global__ void __launch_bounds__(256) cabeca_faixa_wmma_lote_m16(const uint16_t* __restrict__ x,
                                                                  const uint8_t* __restrict__ peso,
                                                                  const float* __restrict__ escala,
                                                                  float* __restrict__ logits_saida) {
    constexpr int M = M_ATIVOS;
    constexpr int M_PARES = (M + 1) / 2;
    constexpr int K = dimensoes_modelo::OCULTO;  // 2560 ou 2048
    constexpr int NBLOCOS64 = K / 64;            // 40 ou 32
    constexpr int TV = 2;                        // 2 tiles de 16 linhas por wave (256 linhas/rodada no bloco)
    static_assert(K % 64 == 0, "OCULTO must be a multiple of 64");

    const uint32_t faixa = blockIdx.x;
    constexpr uint32_t FAIXAS_LARGAS = 10u;    // 64 ladrilhos = 4 rodadas de 16
    constexpr uint32_t LADRILHOS_LARGA = 64u;
    constexpr uint32_t LADRILHOS_ESTREITA = 48u;  // 3 rodadas de 16
    static_assert(FAIXAS_LARGAS * LADRILHOS_LARGA + (uint32_t(CABECA_FAIXAS_P4) - FAIXAS_LARGAS) * LADRILHOS_ESTREITA ==
                      uint32_t(dimensoes_modelo::VOCABULARIO) / 16u,
                  "the full ranges must cover the vocabulary tiles");
    static_assert(LADRILHOS_LARGA % (8u * TV) == 0 && LADRILHOS_ESTREITA % (8u * TV) == 0,
                  "every round of 8 waves x TV tiles is full");
    const int tile_ini = (faixa < FAIXAS_LARGAS)
                             ? int(faixa * LADRILHOS_LARGA)
                             : int(FAIXAS_LARGAS * LADRILHOS_LARGA + (faixa - FAIXAS_LARGAS) * LADRILHOS_ESTREITA);
    const int tile_fim = tile_ini + int((faixa < FAIXAS_LARGAS) ? LADRILHOS_LARGA : LADRILHOS_ESTREITA);

    const int lane = int(threadIdx.x & 31u);
    const int onda = int(threadIdx.x >> 5);
    const int l16 = lane & 15;
    const int metade = lane >> 4;
    const int m_linha = min(l16, M - 1);
    const uint16_t* pa = x + size_t(m_linha) * K;

    const int8_t* W = reinterpret_cast<const int8_t*>(peso);
    bitpack_int8_lossless::VisaoBitpackInt8 vis_bp{};
    if constexpr (BITPACK) vis_bp = bitpack_int8_lossless::abrir_visao_bitpack_int8(peso);

#pragma unroll 1
    for (int t_base = tile_ini; t_base < tile_fim; t_base += 8 * TV) {
        const int t0 = t_base + onda * TV;
        f3_gdn::v8f32 acc[TV];
        const int8_t* pl[TV];
        uint64_t idx32_base[TV];
        bool ativa[TV];
#pragma unroll
        for (int tv = 0; tv < TV; ++tv) {
            acc[tv] = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
            const int tile = t0 + tv;
            ativa[tv] = (tile < tile_fim);
            const int n_clamp = min(tile * 16 + l16, int(dimensoes_modelo::VOCABULARIO) - 1);
            pl[tv] = W + size_t(n_clamp) * K + 32 * metade;
            idx32_base[tv] = uint64_t(n_clamp) * uint64_t(K) + uint64_t(32 * metade);
        }

        if (ativa[0]) {
            f3_gdn::v4i32 m0[TV], m1[TV];
            bitpack_int8_lossless::PacoteSubbloco32Bitpack pct_prox[TV];
            if constexpr (BITPACK) {
#pragma unroll
                for (int tv = 0; tv < TV; ++tv) {
                    pct_prox[tv] = bitpack_int8_lossless::pedir_subbloco32_linear_bitpack<false>(
                        vis_bp, idx32_base[tv]);
                }
            } else {
#pragma unroll
                for (int tv = 0; tv < TV; ++tv) {
                    const auto* p64 = reinterpret_cast<const f3_gdn::v4i32*>(pl[tv]);
                    m0[tv] = f3_gdn::carregar_peso<false>(p64 + 0);
                    m1[tv] = f3_gdn::carregar_peso<false>(p64 + 1);
                }
            }

#pragma unroll 1
            for (int g64 = 0; g64 < NBLOCOS64; ++g64) {
                f3_gdn::v4i32 c0[TV], c1[TV];
                if constexpr (BITPACK) {
                    bitpack_int8_lossless::PacoteSubbloco32Bitpack pct_cur[TV];
#pragma unroll
                    for (int tv = 0; tv < TV; ++tv) pct_cur[tv] = pct_prox[tv];
                    if (g64 + 1 < NBLOCOS64) {
                        const int kf_prox = (g64 + 1) * 64;
#pragma unroll
                        for (int tv = 0; tv < TV; ++tv) {
                            pct_prox[tv] = bitpack_int8_lossless::pedir_subbloco32_linear_bitpack<false>(
                                vis_bp, idx32_base[tv] + uint64_t(kf_prox));
                        }
                    }
#pragma unroll
                    for (int tv = 0; tv < TV; ++tv) {
                        bitpack_int8_lossless::i32x4_bitpack u0{}, u1{};
                        bitpack_int8_lossless::desempacotar_subbloco32_v4i32_bitpack(pct_cur[tv], u0, u1);
                        c0[tv] = __builtin_bit_cast(f3_gdn::v4i32, u0);
                        c1[tv] = __builtin_bit_cast(f3_gdn::v4i32, u1);
                    }
                } else {
#pragma unroll
                    for (int tv = 0; tv < TV; ++tv) {
                        c0[tv] = m0[tv];
                        c1[tv] = m1[tv];
                    }
                    if (g64 + 1 < NBLOCOS64) {
                        const int kf_prox = (g64 + 1) * 64;
#pragma unroll
                        for (int tv = 0; tv < TV; ++tv) {
                            const auto* p64 = reinterpret_cast<const f3_gdn::v4i32*>(pl[tv] + kf_prox);
                            m0[tv] = f3_gdn::carregar_peso<false>(p64 + 0);
                            m1[tv] = f3_gdn::carregar_peso<false>(p64 + 1);
                        }
                    }
                }
                const int kf = g64 * 64;
                auto perm_c = [](const f3_gdn::v4i32& v) {
                    f3_gdn::v4i32 o;
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        o[i] = __builtin_amdgcn_permlanex16(v[i], v[i], 0x76543210u, 0xfedcba98u, false, false);
                    return o;
                };
                {
                    const f3_gdn::v16i16 a0 = f3_gdn::ler_fragmento(pa + kf + 0);
#pragma unroll
                    for (int tv = 0; tv < TV; ++tv) {
                        const f3_gdn::v4i32 o0 = perm_c(c0[tv]);
                        acc[tv] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                            a0, f3_gdn::int8_para_bf16(metade ? o0 : c0[tv]), acc[tv]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                {
                    const f3_gdn::v16i16 a1 = f3_gdn::ler_fragmento(pa + kf + 16);
#pragma unroll
                    for (int tv = 0; tv < TV; ++tv) {
                        const f3_gdn::v4i32 o1 = perm_c(c1[tv]);
                        acc[tv] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                            a1, f3_gdn::int8_para_bf16(metade ? o1 : c1[tv]), acc[tv]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                {
                    const f3_gdn::v16i16 a2 = f3_gdn::ler_fragmento(pa + kf + 32);
#pragma unroll
                    for (int tv = 0; tv < TV; ++tv) {
                        const f3_gdn::v4i32 o0 = perm_c(c0[tv]);
                        acc[tv] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                            a2, f3_gdn::int8_para_bf16(metade ? c0[tv] : o0), acc[tv]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                {
                    const f3_gdn::v16i16 a3 = f3_gdn::ler_fragmento(pa + kf + 48);
#pragma unroll
                    for (int tv = 0; tv < TV; ++tv) {
                        const f3_gdn::v4i32 o1 = perm_c(c1[tv]);
                        acc[tv] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                            a3, f3_gdn::int8_para_bf16(metade ? c1[tv] : o1), acc[tv]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }

#pragma unroll
        for (int tv = 0; tv < TV; ++tv) {
            if (!ativa[tv]) continue;
            const uint32_t col_vocab = uint32_t((t0 + tv) * 16 + l16);
            const float esc = escala[col_vocab];
#pragma unroll
            for (int i = 0; i < M_PARES; ++i) {
                const int m = 2 * i + metade;
                if (m < M) logits_saida[size_t(m) * dimensoes_modelo::VOCABULARIO + col_vocab] = acc[tv][i] * esc;
            }
        }
    }
}

}  // namespace megakernel::lote_real_m16
