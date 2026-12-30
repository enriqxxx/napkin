/**
 * Kernels dedicados HIP para verificação MTP adaptativa B1 (`V = 1`, `T = 8` linear ou `Tree Verify M = 8` `top-2`,
 * com verificação `δ = 0` exata em relação aos logits avaliados da cabeça do modelo alvo).
 *
 * Responsabilidades:
 * - executar PLE conv+residual `M = 8` com convolução dilatada (`dilation = 3`: `d - 9, d - 6, d - 3, d`) pela
 *   ancestralidade da árvore e publicação seletiva pelos nós de `caminho_vencedor`;
 * - executar recorrência GDN ReplaySSM `M = 8` com convolução contígua `k = 4` pela ancestralidade, pilha `S[32]`
 *   (`4` slots de ramificação, `0` VGPR extra) e compactação pós-verify de `(kreg, dreg, ereg)` e `anel` ao longo de
 *   `caminho_vencedor`;
 * - executar cadeia QSA `M = 8` em slots físicos temporários `pos0 + 0..7` com RoPE em `pos0 + profundidade[m]`,
 *   pontuação intra-árvore por ramo e remapeamento `anc_prof[m][r]` nos `qsa_ids` (mantendo `qsa_atender_lote_m16<2>`
 *   100% bit-exato `δ = 0`), seguida de `compactar_qsa_arvore_adaptativo_b1` pós-verify (incluindo compactação de
 *   `hyper_input_t8` e `taps_dflash2`);
 * - executar caminhada de verificação em árvore `argmax_verificar_arvore_adaptativo_b1` e variante estocástica `T > 0`
 *   `consolidar_verificar_arvore_estocastico_adaptativo_b1` (`δ = 0` exato sobre a avaliação da cabeça do alvo),
 *   degenerando identicamente para cadeia linear quando `pai[i] == i - 1`.
 *
 * @package megakernel.native.gfx1151.lote_real_m16
 * @llmdoc Só a unidade `tu/tu_adaptativo_dflash2.hip` lança estes kernels. O forward das camadas (`PLE`, `GDN`, `QSA`
 *   e `MoE`), a compactação pós-verify e o algoritmo de verificação linear/árvore com amostragem por rejeição preservam
 *   `δ = 0` matematicamente exato sobre os logits/escolhas avaliados pela cabeça do alvo: com cortes `top_p`/`top_k`
 *   ativos a cabeça avalia a matriz `lm_head` inteira (`cabeca_faixa_lote_m16`), enquanto no caminho de triagem (`T = 0`
 *   ou Gumbel-max sem cortes) a própria cabeça do alvo aplica a triagem estatística de 2 bits `CABECA_Z_ALVO = 8`
 *   (`cabeca_dois_bits_m16.h:74-79`, cota `8σ` sem perda medida em 43.884 passos de referência, estatística e não
 *   Cauchy-Schwarz determinístico) seguida de refino INT8 exato.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "memoria_m16.h"
#include "densas_hc_m16.h"
#include "recorrencias_m16.h"
#include "moe_m16.h"
#include "cabeca_triagem_m16.h"
#include "draft_m16.h"
#include "../dflash2/contratos_dflash2.h"

namespace megakernel::lote_real_m16 {

/** Quantidade de tokens verificados no modo adaptativo B1 (âncora + 7 propostas). */
inline constexpr int ADAPT_T8 = ADAPT_ARVORE_NOS;
/** Quantidade de linhas de entradas brutas de conv GDN guardadas por camada (cobre u = 0..7 na árvore e u = 5..7 linear). */
inline constexpr int ADAPT_GDN_CAUDA_U = ADAPT_T8;

/**
 * Entradas por passo do verify adaptativo B1 (`M = 8` linear ou árvore `top-2`), gravadas no device antes do grafo.
 *
 * @llmdoc O bloco que vem do HOST fica contíguo de `tokens` até `fonte_pilha_gdn` e sobe numa única cópia H2D de
 *   `offsetof(EntradasVerifyAdaptativoB1, engram_slots)` bytes; `engram_slots` fica no final e é preenchido na GPU.
 */
struct EntradasVerifyAdaptativoB1 {
    int32_t tokens[ADAPT_T8];                       ///< âncora + 7 propostas em ordem topológica/DFS
    int32_t comprimentos[ADAPT_T8];                 ///< slots físicos temporários pos0 + 0..7 na QSA
    int32_t gdn_controle[CAMADAS_GDN][4];           ///< {ini, w, modo, p} para cada camada GDN
    int32_t limite_n;                               ///< máximo de tokens a comprometer neste passo (1..8)
    int32_t pos0;                                   ///< posição lógica da âncora (raiz da árvore)
    int32_t eh_arvore;                              ///< 0 = cadeia linear 1×8; 1 = árvore ramificada M = 8
    int32_t pai[ADAPT_T8];                          ///< pai[0] = -1; 0 <= pai[m] < m
    int32_t profundidade[ADAPT_T8];                 ///< distância lógica da raiz (0..7)
    int32_t anc_prof[ADAPT_T8][ADAPT_T8];           ///< anc_prof[m][r] = índice 0..7 do ancestral de m na prof r
    int32_t slot_pilha_gdn[ADAPT_T8];               ///< slot 0..3 onde salvar S[32] pós-passo u (-1 = não salvar)
    int32_t fonte_pilha_gdn[ADAPT_T8];              ///< slot 0..3 de onde restaurar S[32] antes de u (-1 = manter S)
    int32_t engram_slots[ADAPT_T8 * 16];            ///< 8 × 16 slots Engram resolvidos
};
using EntradasAdaptativoB1GPU = EntradasVerifyAdaptativoB1;

/** Saídas do verify adaptativo B1 (`M = 8` linear ou árvore `top-2`), lidas de volta ao HOST ou encadeadas na GPU. */
struct SaidasVerifyAdaptativoB1 {
    int32_t argmax[ADAPT_T8];                       ///< escolha do alvo (argmax T=0 ou sorteio T>0) nos 8 nós
    int32_t mtp_tokens[ADAPT_T8];                   ///< tokens emitidos ao longo do caminho vencedor (-1 após o fim)
    int32_t num_bonus;                              ///< 0..7 propostas aceitas
    int32_t comprometidos;                          ///< min(num_bonus + 1, limite_n) em 1..8
    int32_t caminho_vencedor[ADAPT_T8];             ///< índices 0..7 dos nós aceitos (caminho_vencedor[0] = 0)
    int32_t proximo_ancora;                         ///< mtp_tokens[comprometidos - 1]
};
using SaidasAdaptativoB1GPU = SaidasVerifyAdaptativoB1;

/** Pesos `ik_norm` e `frequencias` das camadas QSA necessários para compressão intra-árvore e pós-verify (`δ = 0`). */
struct PesosCompactarQSAAdaptativoB1 {
    const float* w_iknorm[CAMADAS_QSA]{};
    const float* frequencias[CAMADAS_QSA]{};
};

/** Descritor imutável do verify adaptativo B1 (`V = 1`, `M = 8`) passado por valor aos kernels capturados no grafo. */
struct BancoAdaptativoB1 {
    PonteirosVagaVerifyM16 vaga;                    ///< caches KV/GDN/PLE da vaga
    const uint8_t* nivel_quente;                    ///< global.engram.nivel_quente FP8
    float escala_engram;                            ///< global.engram.escala F32
    int32_t cap_gdn;                                ///< CAP ReplaySSM (16)
    int32_t grupos_max_qsa;                         ///< contexto / 4
    const EntradasVerifyAdaptativoB1* ent;          ///< buffer device de entradas do passo
    SaidasVerifyAdaptativoB1* sai;                  ///< buffer device de saídas do passo
    float* ple_conv_entrada_t8;                     ///< buffer device dedicado F32 [8][HC_LARGURA]
    float* hyper_input_t8;                          ///< buffer device dedicado F32 [8][HC_LARGURA]
    float* gdn_cauda_anel;                          ///< buffer device dedicado F32 [CAMADAS_GDN][8][GDN_CANAIS_CONV]
    float* gdn_pilha_arvore = nullptr;              ///< pilha device F32 [GDN_CABECAS_V][4][32][512] (0 VGPR extra)
    uint16_t* qsa_raw_t8 = nullptr;                 ///< chaves raw BF16 temporárias [CAMADAS_QSA][8][128] na árvore
    uint16_t* taps_dflash2 = nullptr;               ///< taps brutos DFlash2 BF16 [8][5*OCULTO] (compactados pós-verify)
    float mscale_yarn = 1.0f;                       ///< fator atenção YaRN em cos/sin rotacionados (1.0f = nativo δ = 0)
};

/**
 * Seleciona entre 3 escalares em registradores (`v_cndmask_b32`) sem arranjo local (`0 B/lane` scratch).
 *
 * @tparam T tipo escalar
 * @param idx seletor em `0..2`
 * @param a0 valor para `idx == 0`
 * @param a1 valor para `idx == 1`
 * @param a2 valor para `idx == 2`
 * @return T escalar selecionado
 * @llmdoc Evita indexação dinâmica de array local que forçaria spill para scratch no RDNA 3.5.
 */
template <typename T>
__device__ __forceinline__ T selecionar3_b1(int idx, T a0, T a1, T a2) {
    T v = a0;
    if (idx == 1) v = a1;
    if (idx == 2) v = a2;
    return v;
}

/**
 * Seleciona entre 8 escalares em registradores (`v_cndmask_b32`) sem arranjo local (`0 B/lane` scratch).
 *
 * @tparam T tipo escalar
 * @param idx seletor em `0..7`
 * @param a0..a7 valores candidatos
 * @return T escalar selecionado
 * @llmdoc Mantém os 8 nós da árvore em VGPRs puros durante as convoluções PLE e GDN.
 */
template <typename T>
__device__ __forceinline__ T selecionar8_b1(int idx, T a0, T a1, T a2, T a3, T a4, T a5, T a6, T a7) {
    T v = a0;
    if (idx == 1) v = a1;
    if (idx == 2) v = a2;
    if (idx == 3) v = a3;
    if (idx == 4) v = a4;
    if (idx == 5) v = a5;
    if (idx == 6) v = a6;
    if (idx == 7) v = a7;
    return v;
}

/**
 * Seleciona entre 9 escalares em registradores (`v_cndmask_b32`) sem arranjo local (`0 B/lane` scratch).
 *
 * @tparam T tipo escalar
 * @param idx seletor em `0..8`
 * @param a0..a8 valores candidatos
 * @return T escalar selecionado
 * @llmdoc Usado na janela histórica de 9 posições da convolução dilatada PLE.
 */
template <typename T>
__device__ __forceinline__ T selecionar9_b1(int idx, T a0, T a1, T a2, T a3, T a4, T a5, T a6, T a7, T a8) {
    T v = selecionar8_b1(idx, a0, a1, a2, a3, a4, a5, a6, a7);
    if (idx == 8) v = a8;
    return v;
}

/**
 * Convolução dilatada `M = 8` da PLE (`dilation = 3`: `d - 9, d - 6, d - 3, d` pela ancestralidade) fundida com
 * `PLE_RESIDUAL` a16 (`δ = 0`).
 *
 * @param banco descritor da vaga e buffers dedicados T = 8
 * @param peso_conv L01.ple.conv1d BF16 [HC_LARGURA][4]
 * @param residuo_ent resíduo HC antes da PLE F32 [8][HC_LARGURA]
 * @param ple_gated saída do gate PLE F32 [8][HC_LARGURA]
 * @param residuo_sai resíduo HC após a PLE F32 [8][HC_LARGURA]
 * @return void
 * @llmdoc Grid `(HC_LARGURA / 256)` × `256`. Quando `eh_arvore == 0`, `profundidade[j] == j` e `anc_prof[j][r] == r`,
 *   reduzindo bit a bit à convolução linear de 8 tokens consecutivos.
 */
__global__ void __launch_bounds__(256) ple_conv_residual_adaptativo_b1(BancoAdaptativoB1 banco,
                                                                       const uint16_t* __restrict__ peso_conv,
                                                                       const float* __restrict__ residuo_ent,
                                                                       const float* __restrict__ ple_gated,
                                                                       float* __restrict__ residuo_sai) {
    constexpr uint32_t CANAIS = uint32_t(dimensoes_modelo::HC_LARGURA);
    const uint32_t ch = blockIdx.x * 256u + threadIdx.x;
    if (ch >= CANAIS) return;
    const uint16_t* hi = banco.vaga.ple_conv_estado + uint64_t(ch) * PLE_JANELA_HIST;
    const float* x = banco.ple_conv_entrada_t8 + ch;
    const uint2 w = reinterpret_cast<const uint2*>(peso_conv)[ch];
    const float w0 = f3_qsahc::bf16_para_f32(w.x & 0xffffu);
    const float w1 = f3_qsahc::bf16_para_f32(w.x >> 16);
    const float w2 = f3_qsahc::bf16_para_f32(w.y & 0xffffu);
    const float w3 = f3_qsahc::bf16_para_f32(w.y >> 16);

    const uint32_t h0 = hi[0], h1 = hi[1], h2 = hi[2], h3 = hi[3], h4 = hi[4],
                   h5 = hi[5], h6 = hi[6], h7 = hi[7], h8 = hi[8];
    const float xv0 = x[0ull * CANAIS], xv1 = x[1ull * CANAIS], xv2 = x[2ull * CANAIS], xv3 = x[3ull * CANAIS],
                xv4 = x[4ull * CANAIS], xv5 = x[5ull * CANAIS], xv6 = x[6ull * CANAIS], xv7 = x[7ull * CANAIS];
    const uint32_t eb0 = uint32_t(f3_qsahc::f32_para_bf16(xv0));
    const uint32_t eb1 = uint32_t(f3_qsahc::f32_para_bf16(xv1));
    const uint32_t eb2 = uint32_t(f3_qsahc::f32_para_bf16(xv2));
    const uint32_t eb3 = uint32_t(f3_qsahc::f32_para_bf16(xv3));
    const uint32_t eb4 = uint32_t(f3_qsahc::f32_para_bf16(xv4));
    const uint32_t eb5 = uint32_t(f3_qsahc::f32_para_bf16(xv5));
    const uint32_t eb6 = uint32_t(f3_qsahc::f32_para_bf16(xv6));
    const uint32_t eb7 = uint32_t(f3_qsahc::f32_para_bf16(xv7));
    const bool arvore = (banco.ent->eh_arvore != 0);
#pragma unroll
    for (int j = 0; j < ADAPT_T8; ++j) {
        const int d = arvore ? banco.ent->profundidade[j] : j;
        const uint32_t t0 = selecionar9_b1(d, h0, h1, h2, h3, h4, h5, h6, h7, h8);
        const uint32_t t1 = (d < 6)
            ? selecionar9_b1(d + 3, h0, h1, h2, h3, h4, h5, h6, h7, h8)
            : selecionar8_b1(arvore ? banco.ent->anc_prof[j][d - 6] : (j - 6),
                             eb0, eb1, eb2, eb3, eb4, eb5, eb6, eb7);
        const uint32_t t2 = (d < 3)
            ? selecionar9_b1(d + 6, h0, h1, h2, h3, h4, h5, h6, h7, h8)
            : selecionar8_b1(arvore ? banco.ent->anc_prof[j][d - 3] : (j - 3),
                             eb0, eb1, eb2, eb3, eb4, eb5, eb6, eb7);
        const float xvj = selecionar8_b1(j, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7);
        float soma = 0.0f;
        soma = ple_soma(soma, ple_mul(f3_qsahc::bf16_para_f32(t0), w0));
        soma = ple_soma(soma, ple_mul(f3_qsahc::bf16_para_f32(t1), w1));
        soma = ple_soma(soma, ple_mul(f3_qsahc::bf16_para_f32(t2), w2));
        soma = ple_soma(soma, ple_mul(xvj, w3));
        const float cy = ple_div(soma, ple_soma(1.0f, exp2f(ple_mul(-soma, PLE_LOG2E))));
        const uint64_t pos = uint64_t(j) * CANAIS + ch;
        residuo_sai[pos] = ple_rne_f32(ple_soma(residuo_ent[pos], ple_soma(ple_gated[pos], cy)));
    }
}

/** Registros que o passo de oito tokens pode achar no anel: w + ADAPT_T8 <= CAP. */
inline constexpr int ADAPT_GDN_REGISTROS = 8;

/**
 * Rascunho LDS de 32 colunas V na recorrência GDN de oito tokens.
 *
 * @llmdoc parcial_kv alterna entre duas cópias: a do token u só é regravada em u + 2, depois da barreira de u + 1, a que
 *   toda onda chega já tendo lido a do token u.
 */
struct GdnColunasAdaptT8 {
    float parcial_kv[2][4][32];
    float parcial_o[ADAPT_T8][4][32];
    float v_soma[ADAPT_T8][32];
    float v_porta[ADAPT_T8][32];
};

/** Rascunho LDS da recorrência GDN de oito tokens: q e k da cabeça e os quatro grupos de 32 colunas V (37.248 B). */
struct alignas(16) GdnCabecaLDSAdaptT8 {
    float q_tok[ADAPT_T8][128];
    float k_tok[ADAPT_T8][128];
    float red_tok[ADAPT_T8][8];
    float soma_o[ADAPT_T8][GDN_GRUPOS_POR_CABECA];
    GdnColunasAdaptT8 col[GDN_GRUPOS_POR_CABECA];
};

/**
 * Recorrência GDN para `M = 8` (`V = 1`, `δ = 0`, linear ou árvore `top-2`): convolução `k = 4` pela ancestralidade,
 * regra delta ReplaySSM com pilha `S[32]` (`4` slots de ramificação, `0` VGPR extra) e porta da cabeça V.
 *
 * @param banco descritor da vaga e buffers dedicados T = 8
 * @param camada_gdn índice compacto da camada GDN (0..35)
 * @param proj saída in_proj F32 [8][GDN_LINHAS_ENTRADA]
 * @param peso_conv L<LL>.gdn.conv_w F32 [GDN_CANAIS_CONV][4]
 * @param a_log_peso L<LL>.gdn.a_log F32 [GDN_CABECAS_V]
 * @param dt_bias_peso L<LL>.gdn.dt_bias F32 [GDN_CABECAS_V]
 * @param normw_peso L<LL>.gdn.norma F32 [128]
 * @param saida destino BF16 [8][GDN_DIM_V]
 * @return void
 * @llmdoc Grid `(GDN_CABECAS_V)` × `512`. Em modo linear (`eh_arvore == 0`), grava `u = 0..4` direto no anel de 8 e
 *   `u = 5..7` em `gdn_cauda_anel` sem nenhum acesso à pilha `gdn_pilha_arvore`. Em modo árvore (`eh_arvore != 0`),
 *   preserva o anel intacto durante o forward (gravando `u = 0..7` em `gdn_cauda_anel`) e salva/restaura `S[32]`
 *   coalescido em `gdn_pilha_arvore` conforme `slot_pilha_gdn` / `fonte_pilha_gdn`.
 */
__global__ void __launch_bounds__(512) gdn_recorrencia_adaptativo_b1(BancoAdaptativoB1 banco,
                                                                     int camada_gdn,
                                                                     const float* __restrict__ proj,
                                                                     const float* __restrict__ peso_conv,
                                                                     const float* __restrict__ a_log_peso,
                                                                     const float* __restrict__ dt_bias_peso,
                                                                     const float* __restrict__ normw_peso,
                                                                     uint16_t* __restrict__ saida) {
    using namespace ::f3_gdn;
    constexpr int CANAIS = dimensoes_modelo::GDN_CANAIS_CONV;
    __shared__ GdnCabecaLDSAdaptT8 lds;
    const int h = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int l = tid & 31;
    const int parte = (tid >> 5) & 3;
    const int g = tid >> 7;
    const int canal_k = tid & 127;
    const int j = 32 * g + l;
    GdnColunasAdaptT8& col = lds.col[g];
    const int cap = banco.cap_gdn;
    const int32_t* cv = banco.ent->gdn_controle[camada_gdn];
    const int ini = cv[0], w = cv[1], modo = cv[2], p = cv[3];
    const bool arvore = (banco.ent->eh_arvore != 0);

    const int kh = h / dimensoes_modelo::GDN_V_POR_QK;
    float* kreg = banco.vaga.gdn_kreg[camada_gdn] + size_t(kh) * cap * 128;
    const size_t rg = size_t(h) * GDN_GRUPOS_POR_CABECA + g;
    float* ckpt = banco.vaga.gdn_ckpt[camada_gdn] + rg * 128 * 32 + size_t(parte * 32) * 32 + l;
    float* ereg = banco.vaga.gdn_erro[camada_gdn] + rg * cap * 32;
    float* dreg = banco.vaga.gdn_decai[camada_gdn] + size_t(__builtin_amdgcn_readfirstlane(int(rg))) * cap;
    const int canal_v = 2 * DK + h * DIM + j;
    float* anel = banco.vaga.gdn_anel[camada_gdn];
    float* cauda = banco.gdn_cauda_anel + size_t(camada_gdn) * ADAPT_GDN_CAUDA_U * CANAIS;
    float* pilha_cta = banco.gdn_pilha_arvore
        ? (banco.gdn_pilha_arvore + size_t(h) * size_t(ADAPT_GDN_PILHA_SLOTS) * 32u * 512u)
        : nullptr;

    float S[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) S[i] = __builtin_nontemporal_load(ckpt + i * 32);
    float erro_reg[ADAPT_GDN_REGISTROS];
#pragma unroll
    for (int r = 0; r < ADAPT_GDN_REGISTROS; ++r) erro_reg[r] = ereg[gdn_pos_m16(ini, r < w ? r : 0, cap) * 32 + l];

    const int u0 = 2 * parte;
    const float4 w4_v = *reinterpret_cast<const float4*>(peso_conv + size_t(canal_v) * 4);
    const float a_ent = proj[size_t(l & 7) * GDN_LINHAS_ENTRADA + GDN_LINHA_A + h];
    const float b_ent = proj[size_t(l & 7) * GDN_LINHAS_ENTRADA + GDN_LINHA_B + h];
    const float a_log = a_log_peso[h];
    const float dtb = dt_bias_peso[h];
    const float normw = normw_peso[j];
    float z_ent[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) z_ent[i] = proj[size_t(u0 + i) * GDN_LINHAS_ENTRADA + GDN_LINHA_Z + h * DIM + j];

    const int pos_base = gdn_pos_m16(ini, w, cap);
    if (g < 2) {
        const bool grava = h % dimensoes_modelo::GDN_V_POR_QK == 0;
        const int canal = g * DK + kh * DIM + canal_k;
        const float4 w4 = *reinterpret_cast<const float4*>(peso_conv + size_t(canal) * 4);
        const float wc_qk[4] = {w4.x, w4.y, w4.z, w4.w};
        const float hb0 = anel[indice_anel_conv(canal, p + 0)];
        const float hb1 = anel[indice_anel_conv(canal, p + 1)];
        const float hb2 = anel[indice_anel_conv(canal, p + 2)];
        const float eq0 = proj[0ull * GDN_LINHAS_ENTRADA + canal];
        const float eq1 = proj[1ull * GDN_LINHAS_ENTRADA + canal];
        const float eq2 = proj[2ull * GDN_LINHAS_ENTRADA + canal];
        const float eq3 = proj[3ull * GDN_LINHAS_ENTRADA + canal];
        const float eq4 = proj[4ull * GDN_LINHAS_ENTRADA + canal];
        const float eq5 = proj[5ull * GDN_LINHAS_ENTRADA + canal];
        const float eq6 = proj[6ull * GDN_LINHAS_ENTRADA + canal];
        const float eq7 = proj[7ull * GDN_LINHAS_ENTRADA + canal];
        if (!arvore) {
            float hist_qk[3] = {hb0, hb1, hb2};
#pragma unroll
            for (int u = 0; u < ADAPT_T8; ++u) {
                const float eu = selecionar8_b1(u, eq0, eq1, eq2, eq3, eq4, eq5, eq6, eq7);
                const float x = gdn_conv_m16(hist_qk, wc_qk, eu);
                (g ? lds.k_tok : lds.q_tok)[u][canal_k] = x;
                const float s = somar_onda(gdn_quadrado_m16(x));
                if (!l) lds.red_tok[u][2 * parte + g] = s;
                if (grava && g) kreg[gdn_pos_m16(pos_base, u, cap) * 128 + canal_k] = x;
            }
            if (grava) {
                anel[indice_anel_conv(canal, p + 3 + 0)] = eq0;
                anel[indice_anel_conv(canal, p + 3 + 1)] = eq1;
                anel[indice_anel_conv(canal, p + 3 + 2)] = eq2;
                anel[indice_anel_conv(canal, p + 3 + 3)] = eq3;
                anel[indice_anel_conv(canal, p + 3 + 4)] = eq4;
                cauda[0ull * CANAIS + canal] = eq5;
                cauda[1ull * CANAIS + canal] = eq6;
                cauda[2ull * CANAIS + canal] = eq7;
            }
        } else {
#pragma unroll
            for (int u = 0; u < ADAPT_T8; ++u) {
                const int d = banco.ent->profundidade[u];
                float hist_qk[3];
#pragma unroll
                for (int r = 0; r < 3; ++r) {
                    const int rel = d - 3 + r;
                    hist_qk[r] = (rel < 0)
                        ? selecionar3_b1(3 + rel, hb0, hb1, hb2)
                        : selecionar8_b1(banco.ent->anc_prof[u][rel], eq0, eq1, eq2, eq3, eq4, eq5, eq6, eq7);
                }
                const float eu = selecionar8_b1(u, eq0, eq1, eq2, eq3, eq4, eq5, eq6, eq7);
                const float x = gdn_conv_m16(hist_qk, wc_qk, eu);
                (g ? lds.k_tok : lds.q_tok)[u][canal_k] = x;
                const float s = somar_onda(gdn_quadrado_m16(x));
                if (!l) lds.red_tok[u][2 * parte + g] = s;
                if (grava && g) kreg[gdn_pos_m16(pos_base, u, cap) * 128 + canal_k] = x;
            }
            if (grava) {
                cauda[0ull * CANAIS + canal] = eq0;
                cauda[1ull * CANAIS + canal] = eq1;
                cauda[2ull * CANAIS + canal] = eq2;
                cauda[3ull * CANAIS + canal] = eq3;
                cauda[4ull * CANAIS + canal] = eq4;
                cauda[5ull * CANAIS + canal] = eq5;
                cauda[6ull * CANAIS + canal] = eq6;
                cauda[7ull * CANAIS + canal] = eq7;
            }
        }
    }
    {
        const float wc[4] = {w4_v.x, w4_v.y, w4_v.z, w4_v.w};
        if (!arvore) {
            float v_ent[5];
#pragma unroll
            for (int i = 0; i < 5; ++i) {
                const int u = u0 - 3 + i;
                const float* de = u < 0 ? anel + indice_anel_conv(canal_v, p + 3 + u)
                                        : proj + size_t(u) * GDN_LINHAS_ENTRADA + canal_v;
                v_ent[i] = *de;
            }
            float hist[3] = {v_ent[0], v_ent[1], v_ent[2]};
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int u = u0 + i;
                float soma, porta;
                gdn_conv_fatores_m16(hist, wc, v_ent[3 + i], soma, porta);
                col.v_soma[u][l] = soma;
                col.v_porta[u][l] = porta;
                float* para = u < 5 ? anel + indice_anel_conv(canal_v, p + 3 + u)
                                    : cauda + size_t(u - 5) * CANAIS + canal_v;
                *para = v_ent[3 + i];
            }
        } else {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int u = u0 + i;
                const int d = banco.ent->profundidade[u];
                float hist[3];
#pragma unroll
                for (int r = 0; r < 3; ++r) {
                    const int rel = d - 3 + r;
                    hist[r] = (rel < 0)
                        ? anel[indice_anel_conv(canal_v, p + 3 + rel)]
                        : proj[size_t(banco.ent->anc_prof[u][rel]) * GDN_LINHAS_ENTRADA + canal_v];
                }
                const float novo = proj[size_t(u) * GDN_LINHAS_ENTRADA + canal_v];
                float soma, porta;
                gdn_conv_fatores_m16(hist, wc, novo, soma, porta);
                col.v_soma[u][l] = soma;
                col.v_porta[u][l] = porta;
                cauda[size_t(u) * CANAIS + canal_v] = novo;
            }
        }
    }

    gdn_refazer_registros_m16(S, kreg, dreg, erro_reg, ini, w, cap, parte);
    if (modo == 1) {
#pragma unroll
        for (int i = 0; i < 32; ++i) __builtin_nontemporal_store(S[i], ckpt + i * 32);
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    float2 n2 = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        n2.x += lds.red_tok[l & 7][2 * i];
        n2.y += lds.red_tok[l & 7][2 * i + 1];
    }
    const float escala_q = 0.08838834764831845f / sqrtf(n2.x + 1e-6f);
    const float escala_k_via = 1.f / sqrtf(n2.y + 1e-6f);
    const float decaimento_base = -__expf(a_log);
    const float gg = decaimento_base * softplus(a_ent + dtb);
    const float decai_via = __expf(gg);
    const float beta_via = sigmoide(b_ent);
    if (!parte && l < ADAPT_T8) dreg[gdn_pos_m16(pos_base, l, cap)] = decai_via;
    const auto da_via = [](float x, int i) {
        return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), i));
    };

#pragma unroll 1
    for (int u = 0; u < ADAPT_T8; ++u) {
        if (arvore && pilha_cta != nullptr) {
            const int src_slot = banco.ent->fonte_pilha_gdn[u];
            if (src_slot >= 0) {
                const float* base_s = pilha_cta + size_t(src_slot) * 32u * 512u + size_t(tid);
#pragma unroll
                for (int i = 0; i < 32; ++i) S[i] = base_s[size_t(i) * 512u];
            }
        }
        const float decai = da_via(decai_via, u), beta = da_via(beta_via, u), escala_k = da_via(escala_k_via, u);
        const float v_soma = col.v_soma[u][l], v_porta = col.v_porta[u][l];
        const float4* kf4 = reinterpret_cast<const float4*>(lds.k_tok[u] + parte * 32);
        const float4* qf4 = reinterpret_cast<const float4*>(lds.q_tok[u] + parte * 32);
        float4 k4[8], q4[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) k4[q] = kf4[q];
#pragma unroll
        for (int q = 0; q < 8; ++q) q4[q] = qf4[q];
        float kv = 0.f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            S[4 * q + 0] *= decai;
            kv = __builtin_fmaf(S[4 * q + 0], k4[q].x, kv);
            S[4 * q + 1] *= decai;
            kv = __builtin_fmaf(S[4 * q + 1], k4[q].y, kv);
            S[4 * q + 2] *= decai;
            kv = __builtin_fmaf(S[4 * q + 2], k4[q].z, kv);
            S[4 * q + 3] *= decai;
            kv = __builtin_fmaf(S[4 * q + 3], k4[q].w, kv);
        }
        col.parcial_kv[u & 1][parte][l] = kv;
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
        kv = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) kv += col.parcial_kv[u & 1][i][l];
        const float erro_k = __builtin_fmaf(v_soma, v_porta, -ple_mul(kv, escala_k)) * beta * escala_k;
        if (!parte) ereg[gdn_pos_m16(pos_base, u, cap) * 32 + l] = erro_k;
        float o = 0.f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            S[4 * q + 0] = __builtin_fmaf(k4[q].x, erro_k, S[4 * q + 0]);
            o = __builtin_fmaf(S[4 * q + 0], q4[q].x, o);
            S[4 * q + 1] = __builtin_fmaf(k4[q].y, erro_k, S[4 * q + 1]);
            o = __builtin_fmaf(S[4 * q + 1], q4[q].y, o);
            S[4 * q + 2] = __builtin_fmaf(k4[q].z, erro_k, S[4 * q + 2]);
            o = __builtin_fmaf(S[4 * q + 2], q4[q].z, o);
            S[4 * q + 3] = __builtin_fmaf(k4[q].w, erro_k, S[4 * q + 3]);
            o = __builtin_fmaf(S[4 * q + 3], q4[q].w, o);
        }
        col.parcial_o[u][parte][l] = o;
        if (arvore && pilha_cta != nullptr) {
            const int dst_slot = banco.ent->slot_pilha_gdn[u];
            if (dst_slot >= 0) {
                float* base_s = pilha_cta + size_t(dst_slot) * 32u * 512u + size_t(tid);
#pragma unroll
                for (int i = 0; i < 32; ++i) base_s[size_t(i) * 512u] = S[i];
            }
        }
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    float o_tok[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int u = u0 + i;
        float o = 0.f;
#pragma unroll
        for (int q = 0; q < 4; ++q) o += col.parcial_o[u][q][l];
        o *= da_via(escala_q, __builtin_amdgcn_readfirstlane(u));
        o_tok[i] = o;
        const float s = somar_onda(gdn_quadrado_m16(o));
        if (!l) lds.soma_o[u][g] = s;
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int u = u0 + i;
        float media = 0.f;
#pragma unroll
        for (int q = 0; q < 4; ++q) media += lds.soma_o[u][q];
        media *= 1.f / DIM;
        const float val = o_tok[i] * rsqrtf(media + 1e-6f) * normw * sigmoide(z_ent[i]);
        saida[size_t(u) * dimensoes_modelo::GDN_DIM_V + h * DIM + j] = f32_para_bf16(val);
    }
}

/**
 * Preparação QSA para `M = 8` (linear ou árvore `top-2`, `δ = 0`): slots físicos temporários `pos0 + 0..7` com RoPE na
 * profundidade lógica `pos0 + profundidade[m]`.
 *
 * @param banco descritor da vaga e entradas T = 8
 * @param camada_qsa índice compacto da camada QSA (0..11)
 * @param pesos_base pesos imutáveis da preparação QSA
 * @param qsa_entrada entrada F32 [8][LINHAS_ENTRADA]
 * @param qsa_q destino Q BF16 [8][DIM_ATENCAO]
 * @param qsa_iq destino IQ F32 [8][CAB_IDX * DIM_IDX]
 * @return void
 * @llmdoc Grid `(33, 8)` × `32`. Em modo árvore (`eh_arvore != 0`), o item `32` (`raw_key`) grava em `banco.qsa_raw_t8`
 *   sem poluir `cache_raw`/`cache_comp` com ramos descartados; a publicação final ocorre em
 *   `compactar_qsa_arvore_adaptativo_b1`.
 */
__global__ void __launch_bounds__(32) qsa_preparar_adaptativo_b1(BancoAdaptativoB1 banco,
                                                                 int camada_qsa,
                                                                 f3_qsahc::ParamPreparar pesos_base,
                                                                 const float* __restrict__ qsa_entrada,
                                                                 uint16_t* __restrict__ qsa_q,
                                                                 float* __restrict__ qsa_iq) {
    const int item = int(blockIdx.x);
    const int m = int(blockIdx.y);
    const bool arvore = (banco.ent->eh_arvore != 0);
    if (arvore && item == (f3_qsahc::CAB_Q + 2 * f3_qsahc::CAB_KV + f3_qsahc::CAB_IDX)) {
        const int lane = int(threadIdx.x & 31u);
        const float* ent = qsa_entrada + size_t(m) * f3_qsahc::LINHAS_ENTRADA +
                           f3_qsahc::DESL_IDX + f3_qsahc::CAB_IDX * f3_qsahc::DIM_IDX + lane * 4;
        uint16_t* dst = banco.qsa_raw_t8 + (size_t(camada_qsa) * size_t(ADAPT_T8) + size_t(m)) * f3_qsahc::DIM_IDX +
                        lane * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) dst[e] = f3_qsahc::f32_para_bf16(ent[e]);
        return;
    }
    f3_qsahc::ParamPreparar p = pesos_base;
    p.entrada = qsa_entrada;
    p.comprimentos = banco.ent->comprimentos;
    p.tabela = banco.vaga.qsa_tabela;
    p.passo_tabela = 0;
    p.cache_k = banco.vaga.qsa_k_cache[camada_qsa];
    p.cache_v = banco.vaga.qsa_v_cache[camada_qsa];
    p.escala_k = banco.vaga.qsa_k_escala[camada_qsa];
    p.escala_v = banco.vaga.qsa_v_escala[camada_qsa];
    p.mscale_yarn = banco.mscale_yarn;
    p.cache_raw = banco.vaga.qsa_raw_cache[camada_qsa];
    p.cache_comp = banco.vaga.qsa_comp_cache[camada_qsa];
    p.q = qsa_q;
    p.iq = qsa_iq;
    p.deslocamento_rope = arvore ? (banco.ent->profundidade[m] - m) : 0;
    preparar_item_QSA_lote(p, item, m);
}

/**
 * Pontuação paralela do indexador QSA para `M = 8` (linear ou árvore `top-2`, `100% δ = 0`).
 *
 * @param banco descritor adaptativo B1
 * @param camada_qsa índice compacto da camada QSA (0..11)
 * @param w_iknorm peso Gemma `ik_norm` F32 [128]
 * @param frequencias frequências RoPE F32 [32]
 * @param qsa_iq consultas do indexador F32 [8][512]
 * @param qsa_escores destino F32 [8][grupos_max_qsa]
 * @return void
 * @llmdoc Grid `(qsa_blocos_pontuacao_atual_m16<2>(), 2)` × `256`. Em modo linear (`eh_arvore == 0`), pontua todos os
 *   grupos diretamente de `cache_comp` (4 tokens por metade, igual a `qsa_pontuar_lote_m16<2>`). Em modo árvore
 *   (`eh_arvore != 0`), pontua os grupos históricos `< pos0 / 4` lendo `cache_comp` uma vez para os 8 nós, e calcula os
 *   até 2 grupos intra-árvore `>= pos0 / 4` por ramo com a mesma compressão BF16 + `normar_rope<4, true>` + FMA `δ = 0`.
 */
__global__ void __launch_bounds__(256) qsa_pontuar_adaptativo_b1(BancoAdaptativoB1 banco,
                                                                 int camada_qsa,
                                                                 const float* __restrict__ w_iknorm,
                                                                 const float* __restrict__ frequencias,
                                                                 const float* __restrict__ qsa_iq,
                                                                 float* __restrict__ qsa_escores) {
    namespace q3 = ::megakernel::f3_qsahc;
    const bool arvore = (banco.ent->eh_arvore != 0);
    const int pos0 = banco.ent->pos0;
    const size_t passo_esc = size_t(banco.grupos_max_qsa);

    if (!arvore) {
        const int v = int(blockIdx.y);
        int grupos[4];
        int grupos_max_v = 0;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            grupos[t] = (banco.ent->comprimentos[v * 4 + t] + 1) / q3::COMPRESSAO;
            if (grupos[t] > grupos_max_v) grupos_max_v = grupos[t];
        }
        if (grupos_max_v <= q3::GRUPOS_ORCAMENTO) return;
        const float* iq_v = qsa_iq + size_t(v * 4) * (q3::CAB_IDX * q3::DIM_IDX);
        float* esc_v = qsa_escores + size_t(v * 4) * passo_esc;
        const int stride = int(gridDim.x) * 256;
        for (int g = int(blockIdx.x) * 256 + int(threadIdx.x); g < grupos_max_v; g += stride) {
            float escore[4];
            qsa_escores_grupo_m16<4, false>(banco.vaga.qsa_tabela, banco.vaga.qsa_comp_cache[camada_qsa], iq_v, g, escore);
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (grupos[t] > q3::GRUPOS_ORCAMENTO && g < grupos[t]) esc_v[size_t(t) * passo_esc + g] = escore[t];
            }
        }
        return;
    }

    int grupos_m[ADAPT_T8];
    int grupos_max_all = 0;
#pragma unroll
    for (int m = 0; m < ADAPT_T8; ++m) {
        grupos_m[m] = (pos0 + banco.ent->profundidade[m] + 1) / q3::COMPRESSAO;
        if (grupos_m[m] > grupos_max_all) grupos_max_all = grupos_m[m];
    }
    if (grupos_max_all <= q3::GRUPOS_ORCAMENTO) return;

    const int g_hist = pos0 / q3::COMPRESSAO;
    const int v = int(blockIdx.y);
    const float* iq_v = qsa_iq + size_t(v * 4) * (q3::CAB_IDX * q3::DIM_IDX);
    float* esc_v = qsa_escores + size_t(v * 4) * passo_esc;
    const int stride = int(gridDim.x) * 256;
    for (int g = int(blockIdx.x) * 256 + int(threadIdx.x); g < g_hist; g += stride) {
        float escore[4];
        qsa_escores_grupo_m16<4, false>(banco.vaga.qsa_tabela, banco.vaga.qsa_comp_cache[camada_qsa], iq_v, g, escore);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int m = v * 4 + t;
            if (grupos_m[m] > q3::GRUPOS_ORCAMENTO && g < grupos_m[m]) esc_v[size_t(t) * passo_esc + g] = escore[t];
        }
    }

    // Até 2 grupos intra-árvore `g in {g_hist, g_hist + 1}` por nó `m = 0..7` (16 pares -> 2 CTAs × 8 ondas).
    __shared__ uint16_t s_comp[8][q3::DIM_IDX];
    __shared__ float s_prod[8][q3::CAB_IDX];
    if (blockIdx.x == 0u) {
        const int onda = int(threadIdx.x >> 5);
        const int lane = int(threadIdx.x & 31u);
        const int par = v * 8 + onda;  // 0..15 -> m = par >> 1, dg = par & 1
        const int m = par >> 1;
        const int g = g_hist + (par & 1);
        if (m < ADAPT_T8 && grupos_m[m] > q3::GRUPOS_ORCAMENTO && g < grupos_m[m]) {
            const uint16_t* raw_ring = banco.vaga.qsa_raw_cache[camada_qsa];
            const uint16_t* raw_t8_cam = banco.qsa_raw_t8 + size_t(camada_qsa) * size_t(ADAPT_T8) * q3::DIM_IDX;
            float soma[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int r = 0; r < q3::COMPRESSAO; ++r) {
                const int p_tok = g * q3::COMPRESSAO + r;
                const uint16_t* src = (p_tok < pos0)
                    ? (raw_ring + size_t(p_tok & q3::ANEL_RAW_MASCARA) * q3::DIM_IDX + lane * 4)
                    : (raw_t8_cam + size_t(banco.ent->anc_prof[m][p_tok - pos0]) * q3::DIM_IDX + lane * 4);
#pragma unroll
                for (int e = 0; e < 4; ++e) soma[e] += q3::bf16_para_f32(src[e]);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) soma[e] *= (1.0f / float(q3::COMPRESSAO));
            q3::normar_rope<4, true>(soma, w_iknorm, frequencias, g * q3::COMPRESSAO, banco.mscale_yarn);
#pragma unroll
            for (int e = 0; e < 4; ++e) s_comp[onda][lane * 4 + e] = q3::f32_para_bf16(soma[e]);
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            if (lane < q3::CAB_IDX) {
                const float* iq_h = qsa_iq + (size_t(m) * q3::CAB_IDX + size_t(lane)) * q3::DIM_IDX;
                float prod = 0.0f;
                for (int idx = 0; idx < q3::DIM_IDX; ++idx) {
                    prod = fmaf(iq_h[idx], q3::bf16_para_f32(s_comp[onda][idx]), prod);
                }
                s_prod[onda][lane] = prod;
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            if (lane == 0) {
                float tot = 0.0f;
#pragma unroll
                for (int h = 0; h < q3::CAB_IDX; ++h) tot += fmaxf(s_prod[onda][h], 0.0f);
                qsa_escores[size_t(m) * passo_esc + size_t(g)] = tot;
            }
        }
    }
}

/**
 * Seleção top-512 do indexador QSA para `M = 8` (linear ou árvore `top-2`, `100% δ = 0`) com remapeamento automático
 * de posições intra-árvore `pos0 + r` para o slot físico temporário `pos0 + anc_prof[m][r]`.
 *
 * @param banco descritor adaptativo B1
 * @param qsa_escores escores F32 [8][grupos_max_qsa]
 * @param qsa_ids destino IDs I32 [8][TOKENS_MAX]
 * @param qsa_contagem destino contagem I32 [8]
 * @return void
 * @llmdoc Grid `(4, 2)` × `1024`. Mantém `qsa_atender_lote_m16<2>` 100% inalterado e bit-exato (`δ = 0`).
 */
__global__ void __launch_bounds__(32 * ONDAS_SELECAO_M16) qsa_selecionar_adaptativo_b1(
    BancoAdaptativoB1 banco,
    const float* __restrict__ qsa_escores,
    int32_t* __restrict__ qsa_ids,
    int32_t* __restrict__ qsa_contagem) {
    __shared__ uint32_t chaves[GRUPOS_SELECAO_LDS_M16];
    __shared__ f3_qsahc::TrabalhoSelecaoQSA area;
    const int m = int(blockIdx.y) * TOKENS_POR_VAGA + int(blockIdx.x);
    const bool arvore = (banco.ent->eh_arvore != 0);
    const int pos0 = banco.ent->pos0;
    const int tamanho = arvore ? (pos0 + banco.ent->profundidade[m] + 1) : (banco.ent->comprimentos[m] + 1);
    int32_t* ids_m = qsa_ids + size_t(m) * f3_qsahc::TOKENS_MAX;
    selecionar_grupos_QSA_m16(qsa_escores + size_t(m) * size_t(banco.grupos_max_qsa),
                              tamanho, ids_m, qsa_contagem + m, chaves, area);
    if (arvore) {
        __syncthreads();
        const int n_sel = qsa_contagem[m];
        for (int i = int(threadIdx.x); i < n_sel; i += int(blockDim.x)) {
            const int id = ids_m[i];
            if (id >= pos0) {
                ids_m[i] = pos0 + banco.ent->anc_prof[m][id - pos0];
            }
        }
    }
}

/**
 * Implementação device da caminhada de verificação em árvore (`T = 0` ou Gumbel-max na triagem), `δ = 0` exato sobre os
 * resultados avaliados pela cabeça do alvo (`saida[0..7]`).
 *
 * @param banco descritor com `ent` (`tokens`, `pai`, `limite_n`) e `sai`
 * @param saida resultados `[8]` gravados por `cabeca_refino_valu_lote_m16<2>` (após a triagem `8σ` de 2 bits de `cabeca_dois_bits_m16.h`)
 * @return void
 * @llmdoc Aceita exatamente o prefixo da árvore onde cada proposta coincide com a escolha avaliada pela cabeça do alvo.
 */
__device__ __forceinline__ void argmax_verificar_arvore_device_b1(
    BancoAdaptativoB1 banco,
    const f3s::ResultadoCabeca* __restrict__ saida) {
    const uint32_t lane = threadIdx.x;
    if (lane < uint32_t(ADAPT_T8)) {
        banco.sai->argmax[lane] = u6_coluna_finita(saida[lane].chave, saida[lane].id);
    }
    if (lane == 0u) {
        const int32_t* entrada = banco.ent->tokens;
        const bool arvore = (banco.ent->eh_arvore != 0);
        int32_t argm[ADAPT_T8];
        for (int p = 0; p < ADAPT_T8; ++p) {
            argm[p] = u6_coluna_finita(saida[p].chave, saida[p].id);
            banco.sai->mtp_tokens[p] = -1;
            banco.sai->caminho_vencedor[p] = -1;
        }
        int u = 0;
        int d = 0;
        banco.sai->caminho_vencedor[0] = 0;
        while (d + 1 < ADAPT_T8) {
            const int32_t alvo = argm[u];
            banco.sai->mtp_tokens[d] = alvo;
            int filho = -1;
            if (!arvore) {
                if (entrada[u + 1] == alvo) filho = u + 1;
            } else {
                for (int v = u + 1; v < ADAPT_T8; ++v) {
                    if (banco.ent->pai[v] == u && entrada[v] == alvo) {
                        filho = v;
                        break;
                    }
                }
            }
            if (filho < 0) break;
            u = filho;
            ++d;
            banco.sai->caminho_vencedor[d] = u;
            if (d + 1 == ADAPT_T8) {
                banco.sai->mtp_tokens[d] = argm[u];
            }
        }
        banco.sai->num_bonus = d;
        int32_t comp = d + 1;
        if (comp > banco.ent->limite_n) comp = banco.ent->limite_n;
        if (comp < 1) comp = 1;
        banco.sai->comprometidos = comp;
        banco.sai->proximo_ancora = banco.sai->mtp_tokens[comp - 1];
    }
}

/**
 * Caminhada de verificação em árvore (`T = 0` ou Gumbel-max na triagem), `δ = 0` exato sobre os 8 resultados avaliados
 * pela cabeça do alvo (`cabeca_triagem_wmma_lote_m16<2>` com `CABECA_Z_ALVO = 8` + `cabeca_refino_valu_lote_m16<2>`).
 *
 * @param banco descritor com `ent` (`tokens`, `pai`, `limite_n`) e `sai`
 * @param saida resultados `[8]` gravados por `cabeca_refino_valu_lote_m16<2>`
 * @return void
 * @llmdoc Grid `(1)` × `32`. Percorre da raiz `u = 0` enquanto existir filho `v` com `pai[v] == u` cujo token proposto
 *   `tokens[v]` coincida com a escolha avaliada pela cabeça do alvo `argm[u]` (a qual aplica a triagem estatística `8σ`
 *   de 2 bits de `cabeca_dois_bits_m16.h`), gravando `caminho_vencedor[0..comp-1]`, `mtp_tokens`, `num_bonus`,
 *   `comprometidos` e `proximo_ancora`. Degenera identicamente para linear quando `pai[i] == i - 1`.
 */
__global__ void __launch_bounds__(32) argmax_verificar_arvore_adaptativo_b1(
    BancoAdaptativoB1 banco,
    const f3s::ResultadoCabeca* __restrict__ saida) {
    argmax_verificar_arvore_device_b1(banco, saida);
}

/**
 * Alias de compatibilidade para chamadas existentes da verificação gulosa/triagem `T = 8`.
 *
 * @param banco descritor com `ent` e `sai`
 * @param saida resultados `[8]` do refino da cabeça do alvo
 * @return void
 * @llmdoc Delega diretamente a `argmax_verificar_arvore_device_b1`.
 */
__global__ void __launch_bounds__(32) argmax_verificar_mtp_triagem_adaptativo_b1(
    BancoAdaptativoB1 banco,
    const f3s::ResultadoCabeca* __restrict__ saida) {
    argmax_verificar_arvore_device_b1(banco, saida);
}

/**
 * Implementação device da caminhada de verificação estocástica em árvore (`top_p` / `top_k` com `T > 0`), `δ = 0` exato
 * sobre os tokens amostrados dos logits completos da cabeça do alvo.
 *
 * @param banco descritor com `ent` (`tokens`, `pai`, `limite_n`) e `sai`
 * @param saida_tokens tokens `[8]` amostrados da avaliação completa da cabeça do alvo por `sorteio_escolher_m16`
 * @return void
 * @llmdoc Avança pela árvore seguindo o único filho `v` com `tokens[v] == saida_tokens[u]` (filhos de um mesmo pai têm propostas distintas).
 */
__device__ __forceinline__ void consolidar_verificar_arvore_estocastico_device_b1(
    BancoAdaptativoB1 banco,
    const int32_t* __restrict__ saida_tokens) {
    const uint32_t lane = threadIdx.x;
    if (lane < uint32_t(ADAPT_T8)) {
        banco.sai->argmax[lane] = saida_tokens[lane];
    }
    if (lane == 0u) {
        const int32_t* entrada = banco.ent->tokens;
        const bool arvore = (banco.ent->eh_arvore != 0);
        int32_t argm[ADAPT_T8];
        for (int p = 0; p < ADAPT_T8; ++p) {
            argm[p] = saida_tokens[p];
            banco.sai->mtp_tokens[p] = -1;
            banco.sai->caminho_vencedor[p] = -1;
        }
        int u = 0;
        int d = 0;
        banco.sai->caminho_vencedor[0] = 0;
        while (d + 1 < ADAPT_T8) {
            const int32_t alvo = argm[u];
            banco.sai->mtp_tokens[d] = alvo;
            int filho = -1;
            if (!arvore) {
                if (entrada[u + 1] == alvo) filho = u + 1;
            } else {
                for (int v = u + 1; v < ADAPT_T8; ++v) {
                    if (banco.ent->pai[v] == u && entrada[v] == alvo) {
                        filho = v;
                        break;
                    }
                }
            }
            if (filho < 0) break;
            u = filho;
            ++d;
            banco.sai->caminho_vencedor[d] = u;
            if (d + 1 == ADAPT_T8) {
                banco.sai->mtp_tokens[d] = argm[u];
            }
        }
        banco.sai->num_bonus = d;
        int32_t comp = d + 1;
        if (comp > banco.ent->limite_n) comp = banco.ent->limite_n;
        if (comp < 1) comp = 1;
        banco.sai->comprometidos = comp;
        banco.sai->proximo_ancora = banco.sai->mtp_tokens[comp - 1];
    }
}

/**
 * Caminhada de verificação estocástica em árvore (`top_p` / `top_k` com `T > 0`, `δ = 0` exato sobre os logits
 * avaliados pela cabeça do alvo).
 *
 * @param banco descritor com `ent` (`tokens`, `pai`, `limite_n`) e `sai`
 * @param saida_tokens tokens `[8]` amostrados dos logits completos da cabeça do alvo por `sorteio_escolher_m16`
 * @return void
 * @llmdoc Grid `(1)` × `32`. Como cada nó `u` já amostrou `Y_u` dos logits avaliados da cabeça do alvo na posição lógica
 *   exata `pos0 + profundidade[u]`, avançar ao filho `v` (`pai[v] == u`) com proposta distinta `tokens[v] == Y_u` ou
 *   parar emitindo `Y_u` preserva `δ = 0` exato marginal e conjuntamente sobre a avaliação da cabeça do alvo.
 */
__global__ void __launch_bounds__(32) consolidar_verificar_arvore_estocastico_adaptativo_b1(
    BancoAdaptativoB1 banco,
    const int32_t* __restrict__ saida_tokens) {
    consolidar_verificar_arvore_estocastico_device_b1(banco, saida_tokens);
}

/**
 * Alias de compatibilidade para chamadas existentes da verificação estocástica `T = 8`.
 *
 * @param banco descritor com `ent` e `sai`
 * @param saida_tokens tokens `[8]` amostrados pela cabeça do alvo
 * @return void
 * @llmdoc Delega diretamente a `consolidar_verificar_arvore_estocastico_device_b1`.
 */
__global__ void __launch_bounds__(32) consolidar_verificar_estocastico_adaptativo_b1(
    BancoAdaptativoB1 banco,
    const int32_t* __restrict__ saida_tokens) {
    consolidar_verificar_arvore_estocastico_device_b1(banco, saida_tokens);
}

/**
 * Publicação variável do histórico BF16 `[HC_LARGURA][9]` da convolução PLE para `comprometidos ∈ 1..8` (`δ = 0`),
 * publicando seletivamente os nós de `caminho_vencedor` quando `eh_arvore != 0`.
 *
 * @param banco descritor com `ple_conv_entrada_t8`, `vaga.ple_conv_estado`, `sai->comprometidos` e `caminho_vencedor`
 * @return void
 * @llmdoc Grid `(HC_LARGURA / 256)` × `256`.
 */
__global__ void __launch_bounds__(256) publicar_ple_adaptativo_b1(BancoAdaptativoB1 banco) {
    constexpr uint32_t CANAIS = uint32_t(dimensoes_modelo::HC_LARGURA);
    const uint32_t canal = blockIdx.x * 256u + threadIdx.x;
    if (canal >= CANAIS) return;
    const uint32_t p = uint32_t(banco.sai->comprometidos);
    uint16_t* h = const_cast<uint16_t*>(banco.vaga.ple_conv_estado) + uint64_t(canal) * uint32_t(PLE_JANELA_HIST);
    const float* x = banco.ple_conv_entrada_t8 + canal;
    if (banco.ent->eh_arvore == 0) {
        switch (p) {
            case 1u: publicar_ple_canal_m16<1u>(h, x); break;
            case 2u: publicar_ple_canal_m16<2u>(h, x); break;
            case 3u: publicar_ple_canal_m16<3u>(h, x); break;
            case 4u: publicar_ple_canal_m16<4u>(h, x); break;
            case 5u: publicar_ple_canal_m16<5u>(h, x); break;
            case 6u: publicar_ple_canal_m16<6u>(h, x); break;
            case 7u: publicar_ple_canal_m16<7u>(h, x); break;
            default: publicar_ple_canal_m16<8u>(h, x); break;
        }
        return;
    }
    const uint32_t manter = uint32_t(PLE_JANELA_HIST) - p;
    for (uint32_t k = 0u; k < manter; ++k) h[k] = h[k + p];
    for (uint32_t d = 0u; d < p; ++d) {
        const int no = banco.sai->caminho_vencedor[d];
        h[manter + d] = f3_qsahc::f32_para_bf16(x[uint64_t(uint32_t(no)) * CANAIS]);
    }
}

/**
 * Publica o anel da conv GDN pós-verify (`u = 5..n-1` em modo linear quando `n >= 6`; `d = 0..n-1` ao longo de
 * `caminho_vencedor` em modo árvore, `δ = 0`).
 *
 * @param banco descritor com `gdn_cauda_anel`, `vaga.gdn_anel`, `sai->comprometidos` e `sai->caminho_vencedor`
 * @return void
 * @llmdoc Grid `(GDN_CANAIS_CONV / 256, CAMADAS_GDN)` × `256`.
 */
__global__ void __launch_bounds__(256) publicar_gdn_anel_adaptativo_b1(BancoAdaptativoB1 banco) {
    constexpr uint32_t CANAIS = uint32_t(dimensoes_modelo::GDN_CANAIS_CONV);
    const int n = banco.sai->comprometidos;
    const bool arvore = (banco.ent->eh_arvore != 0);
    if (!arvore && n <= 5) return;
    const uint32_t canal = blockIdx.x * 256u + threadIdx.x;
    if (canal >= CANAIS) return;
    const int ig = int(blockIdx.y);
    const int p = banco.ent->gdn_controle[ig][3];
    float* anel = banco.vaga.gdn_anel[ig];
    const float* cauda = banco.gdn_cauda_anel + size_t(ig) * ADAPT_GDN_CAUDA_U * CANAIS;
    if (!arvore) {
        for (int u = 5; u < n; ++u) {
            anel[f3_gdn::indice_anel_conv(int(canal), p + 3 + u)] = cauda[size_t(u - 5) * CANAIS + canal];
        }
    } else {
        for (int d = 0; d < n; ++d) {
            const int no = banco.sai->caminho_vencedor[d];
            anel[f3_gdn::indice_anel_conv(int(canal), p + 3 + d)] = cauda[size_t(no) * CANAIS + canal];
        }
    }
}

/**
 * Compacta pós-verify os registros `(kreg, dreg, ereg)` da GDN ao longo de `caminho_vencedor[0..comp-1]` quando
 * `eh_arvore != 0` (retorna imediatamente em 1 instrução quando `eh_arvore == 0`).
 *
 * @param banco descritor adaptativo B1
 * @return void
 * @llmdoc Grid `(GDN_CABECAS_V, CAMADAS_GDN)` × `128`. Como `0 <= d < caminho_vencedor[d] < 8` e `w + 8 <= cap`,
 *   iterar `d = 1 .. comp - 1` nunca sobrescreve uma fonte futura.
 */
__global__ void __launch_bounds__(128) compactar_gdn_arvore_adaptativo_b1(BancoAdaptativoB1 banco) {
    if (banco.ent->eh_arvore == 0) return;
    const int comp = banco.sai->comprometidos;
    if (comp <= 1) return;

    const int h = int(blockIdx.x);
    const int ig = int(blockIdx.y);
    const int tid = int(threadIdx.x);  // 0..127 -> g = tid >> 5 (0..3), l = tid & 31 (0..31)
    const int g = tid >> 5;
    const int l = tid & 31;
    const int cap = banco.cap_gdn;
    const int32_t* cv = banco.ent->gdn_controle[ig];
    const int pos_base = gdn_pos_m16(cv[0], cv[1], cap);
    const int kh = h / dimensoes_modelo::GDN_V_POR_QK;
    const bool grava_k = (h % dimensoes_modelo::GDN_V_POR_QK) == 0;
    float* kreg = banco.vaga.gdn_kreg[ig] + size_t(kh) * cap * 128;
    const size_t rg = size_t(h) * GDN_GRUPOS_POR_CABECA + size_t(g);
    float* ereg = banco.vaga.gdn_erro[ig] + rg * cap * 32;
    float* dreg = banco.vaga.gdn_decai[ig] + rg * cap;

    for (int d = 1; d < comp; ++d) {
        const int src = banco.sai->caminho_vencedor[d];
        if (src == d) continue;
        const int p_dst = gdn_pos_m16(pos_base, d, cap);
        const int p_src = gdn_pos_m16(pos_base, src, cap);
        if (grava_k) kreg[p_dst * 128 + tid] = kreg[p_src * 128 + tid];
        ereg[p_dst * 32 + l] = ereg[p_src * 32 + l];
        if (l == 0) dreg[p_dst] = dreg[p_src];
    }
}

/**
 * Compacta pós-verify os caches QSA (`k_cache`, `v_cache`, `escala_k`/`escala_v` FP8, `cache_raw` e `cache_comp`),
 * além de `hyper_input_t8` e `taps_dflash2`, ao longo de `caminho_vencedor[0..comp-1]` quando `eh_arvore != 0`.
 *
 * @param banco descritor adaptativo B1
 * @param pesos_qsa pesos `w_iknorm` e `frequencias` das `CAMADAS_QSA` camadas
 * @return void
 * @llmdoc Grid `(64)` × `256`:
 *   - Blocos `0..CAMADAS_QSA-1`: compactam `k_cache`, `v_cache`, `escala_k`/`escala_v` (onda `cab` por cabeça KV) e
 *     publicam `cache_raw` + `cache_comp` exato (`δ = 0`) dos grupos fechados em `[pos0, pos0 + comp - 1]`;
 *   - Blocos `CAMADAS_QSA..63`: compactam `hyper_input_t8` (`[8][HC_LARGURA]`) e `taps_dflash2` (`[8][5*OCULTO]`) em
 *     paralelo por canal para que o re-draft MTP e o `grafo_ctx_exec_` do DFlash2 leiam `[0..comp-1]` contíguos.
 */
__global__ void __launch_bounds__(256) compactar_qsa_arvore_adaptativo_b1(
    BancoAdaptativoB1 banco,
    PesosCompactarQSAAdaptativoB1 pesos_qsa) {
    namespace q3 = ::megakernel::f3_qsahc;
    if (banco.ent->eh_arvore == 0) return;
    const int comp = banco.sai->comprometidos;
    const int pos0 = banco.ent->pos0;
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int onda = tid >> 5;
    const int lane = tid & 31;

    if (blk < CAMADAS_QSA) {
        const int iq = blk;
        const int* tabela = banco.vaga.qsa_tabela;
        uint16_t* k_cache = banco.vaga.qsa_k_cache[iq];
        uint16_t* v_cache = banco.vaga.qsa_v_cache[iq];
        float* esc_k = banco.vaga.qsa_k_escala[iq];
        float* esc_v = banco.vaga.qsa_v_escala[iq];

        if (onda < q3::CAB_KV && comp > 1) {
            const int cab = onda;
            for (int d = 1; d < comp; ++d) {
                const int src = banco.sai->caminho_vencedor[d];
                if (src == d) continue;
                const size_t idx_dst = size_t(q3::slot_fisico(tabela, pos0 + d)) * q3::CAB_KV + size_t(cab);
                const size_t idx_src = size_t(q3::slot_fisico(tabela, pos0 + src)) * q3::CAB_KV + size_t(cab);
                if (esc_k != nullptr) {
                    uint8_t* ku8 = reinterpret_cast<uint8_t*>(k_cache);
                    uint8_t* vu8 = reinterpret_cast<uint8_t*>(v_cache);
                    reinterpret_cast<uint2*>(ku8 + idx_dst * q3::DIM)[lane] =
                        reinterpret_cast<const uint2*>(ku8 + idx_src * q3::DIM)[lane];
                    reinterpret_cast<uint2*>(vu8 + idx_dst * q3::DIM)[lane] =
                        reinterpret_cast<const uint2*>(vu8 + idx_src * q3::DIM)[lane];
                    if (lane == 0) {
                        esc_k[idx_dst] = esc_k[idx_src];
                        esc_v[idx_dst] = esc_v[idx_src];
                    }
                } else {
                    reinterpret_cast<uint4*>(k_cache + idx_dst * q3::DIM)[lane] =
                        reinterpret_cast<const uint4*>(k_cache + idx_src * q3::DIM)[lane];
                    reinterpret_cast<uint4*>(v_cache + idx_dst * q3::DIM)[lane] =
                        reinterpret_cast<const uint4*>(v_cache + idx_src * q3::DIM)[lane];
                }
            }
        }

        // Onda 0 publica `cache_raw` em ordem `d = 0..comp-1` e comprime grupos fechados `(pos0 + d + 1) % 4 == 0`.
        if (onda == 0) {
            uint16_t* cache_raw = banco.vaga.qsa_raw_cache[iq];
            uint16_t* cache_comp = banco.vaga.qsa_comp_cache[iq];
            const uint16_t* raw_t8_cam = banco.qsa_raw_t8 + size_t(iq) * size_t(ADAPT_T8) * q3::DIM_IDX;
            for (int d = 0; d < comp; ++d) {
                const int no = banco.sai->caminho_vencedor[d];
                const int pos = pos0 + d;
                uint16_t* dst_raw = cache_raw + size_t(pos & q3::ANEL_RAW_MASCARA) * q3::DIM_IDX + lane * 4;
                const uint16_t* src_raw = raw_t8_cam + size_t(no) * q3::DIM_IDX + lane * 4;
#pragma unroll
                for (int e = 0; e < 4; ++e) dst_raw[e] = src_raw[e];

                const int tamanho = pos + 1;
                if ((tamanho % q3::COMPRESSAO) == 0) {
                    float soma[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int j = q3::COMPRESSAO - 1; j >= 1; --j) {
                        const uint16_t* ant =
                            cache_raw + size_t((pos - j) & q3::ANEL_RAW_MASCARA) * q3::DIM_IDX + lane * 4;
#pragma unroll
                        for (int e = 0; e < 4; ++e) soma[e] += q3::bf16_para_f32(ant[e]);
                    }
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        soma[e] = (soma[e] + q3::bf16_para_f32(src_raw[e])) * (1.0f / float(q3::COMPRESSAO));
                    }
                    q3::normar_rope<4, true>(soma, pesos_qsa.w_iknorm[iq], pesos_qsa.frequencias[iq],
                                             pos - q3::COMPRESSAO + 1, banco.mscale_yarn);
                    const int grupo = tamanho / q3::COMPRESSAO - 1;
                    const int pag = tabela[(grupo * q3::COMPRESSAO) / q3::PAGINA];
                    const int off = ((grupo * q3::COMPRESSAO) % q3::PAGINA) / q3::COMPRESSAO;
                    uint16_t* dst_comp =
                        cache_comp + (size_t(pag) * (q3::PAGINA / q3::COMPRESSAO) + size_t(off)) * q3::DIM_IDX +
                        lane * 4;
#pragma unroll
                    for (int e = 0; e < 4; ++e) dst_comp[e] = q3::f32_para_bf16(soma[e]);
                }
            }
        }
        return;
    }

    if (comp <= 1) return;
    const int sub_blk = blk - CAMADAS_QSA;
    const int n_sub = int(gridDim.x) - CAMADAS_QSA;
    const int stride = n_sub * 256;

    constexpr int CANAIS_HC = int(dimensoes_modelo::HC_LARGURA);
    for (int ch = sub_blk * 256 + tid; ch < CANAIS_HC; ch += stride) {
        for (int d = 1; d < comp; ++d) {
            const int src = banco.sai->caminho_vencedor[d];
            if (src != d) {
                banco.hyper_input_t8[size_t(d) * CANAIS_HC + size_t(ch)] =
                    banco.hyper_input_t8[size_t(src) * CANAIS_HC + size_t(ch)];
            }
        }
    }

    if (banco.taps_dflash2 != nullptr) {
        constexpr int CANAIS_TAP = dflash2::DIM_CONTEXTO_DF2;
        for (int ch = sub_blk * 256 + tid; ch < CANAIS_TAP; ch += stride) {
            for (int d = 1; d < comp; ++d) {
                const int src = banco.sai->caminho_vencedor[d];
                if (src != d) {
                    banco.taps_dflash2[size_t(d) * CANAIS_TAP + size_t(ch)] =
                        banco.taps_dflash2[size_t(src) * CANAIS_TAP + size_t(ch)];
                }
            }
        }
    }
}

}  // namespace megakernel::lote_real_m16
