/**
 * Pontuação e seleção top-512 fundidas em LDS do indexador QSA: FP32 VOPD (`δ = 0`) até `65.536` tokens e WMMA BF16
 * automático acima de `65.536` tokens (com override explícito estrito `NAPKIN_QSA_INDEXER_WMMA=0|1`).
 *
 * Responsabilidades:
 * - até `65.536` tokens (`grupos_contrato <= 16.384`, ou em qualquer comprimento com `NAPKIN_QSA_INDEXER_WMMA=0`), ler
 *   `IQ` uniforme no CTA pelo cache escalar `K$` em vetores `s_load_b256` explícitos (`PtrOctetoIQSMEM`, `8` cargas por
 *   par de linhas = `64` SGPRs, `0` spill de SGPR) e escalonar as 4 cabeças com defasagem `e = t - h` (`t = 0..10`) para
 *   maximizar `v_dual_fmac_f32` (VOPD dual-issue sem conflito de banco `vsrc1` nem `VALU_DEP`), reutilizando cada leitura
 *   `global_load_b128` de `cache_comp` entre `LINHAS_CTA_FUSAO_QSA = 24` linhas vizinhas (`+50%` de reúso sobre `16`, `δ = 0`);
 * - acima de `65.536` tokens (`grupos_contrato > 16.384`), pontuar e selecionar em `4` fatias streaming paralelas por
 *   linha (`pontuar_selecionar_4fatias_wmma_QSA_prefill` + `fundir_4fatias_QSA_prefill`, `175` VGPRs, `29,1 KiB` de LDS,
 *   `8` ondas/SIMD no `gfx1151`, `0 B/lane` de scratch e `0` spill em `gfx1150`, `gfx1151` e `gfx1152`), mantendo `janela = 2.048`
 *   inteira sem fatiar até `1.048.576` tokens dentro dos `64 MiB` existentes de `contrato.escores`, filtrando sub-ladrilhos
 *   de `2.048` grupos em `O(1)` contra o limiar mínimo corrente dos `512` campeões da fatia e reduzindo a fusão final
 *   para `<= 2.048` candidatos em uma única passada em LDS (com `NAPKIN_QSA_INDEXER_WMMA=1` até `65.536` tokens, usa o
 *   ladrilho WMMA direto `pontuar_selecionar_ladrilho_wmma_QSA_prefill`);
 * - manter `<= 176` VGPRs (`<= 192`) e `32,0 KiB` de LDS (`32.760 B <= 32 KiB`), rodando `2` CTAs simultâneos por WGP (`32`
 *   ondas/WGP = `8` ondas/SIMD) no `gfx1151` com `0 B/lane` de scratch e `0` spill de VGPR e SGPR em `gfx1150`, `gfx1151` e `gfx1152`;
 * - selecionar na LDS os 512 melhores grupos de cada ladrilho de `2.048` grupos usando `3` equipes paralelas de `5` ondas
 *   (`160` threads por linha, `3` linhas simultâneas), ranking direto `O(1)` livre de corridas no balde fronteira `<= 64`
 *   após 16 bits (`<= 256` na fusão CTA-inteira) e compactação telescópica em 1 única varredura de prefixo (`δ = 0`), sem
 *   gravar nem reler a matriz global `M × G` de escores em DRAM;
 * - publicar `ids`, cauda causal e `contagem` direto do kernel fundido até `8.192` tokens (`1` único lançamento e `0` bytes
 *   em `p.escores`), ou gravar apenas os `<= 512` candidatos vencedores por ladrilho e fundi-los `100%` em LDS até `1.048.576`
 *   tokens (`1M`) em `fundir_candidatos_linha_QSA_prefill` por redução incremental em ondas de `8.192` candidatos (`δ = 0`);
 * - publicar todos os tokens sem pontuar quando toda a janela tem até `512` grupos (`preencher_atalho_direto_QSA`).
 *
 * @package megakernel.native.gfx1151.prefill_recorrencias
 * @llmdoc Política híbrida: no caminho FP32 (`grupos_contrato <= 16.384` ou `NAPKIN_QSA_INDEXER_WMMA=0`), cada par
 *   `(linha, grupo)` executa exatamente a mesma cadeia `fmaf` em `d = 0..127` por cabeça `h = 0..3`, a mesma soma `ReLU`
 *   e `chave_escore` (`δ = 0`). Acima de `65.536` tokens (`grupos_contrato > 16.384`), ativa automaticamente o caminho
 *   `WMMA BF16` com acumulador `FP32`.
 */
#pragma once
#include "contrato_blocos.h"
#include "../dimensoes_modelo.h"
#include "../f3_qsahc/qsahc_device.h"
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace megakernel::prefill_recorrencias {

/** @llmdoc Orçamento de grupos do indexador derivado de dimensoes_modelo::* (2048 / 4 = 512 em Qwen3.8 e Qwen4). */
constexpr uint32_t ORCAMENTO_GRUPOS_QSA =
    dimensoes_modelo::INDEXADOR_ORCAMENTO / dimensoes_modelo::INDEXADOR_COMPRESSAO;
static_assert(ORCAMENTO_GRUPOS_QSA == uint32_t(f3_qsahc::GRUPOS_ORCAMENTO),
              "ORCAMENTO_GRUPOS_QSA must match f3_qsahc::GRUPOS_ORCAMENTO");
static_assert(CANDIDATOS_LADRILHO_FUSAO_QSA == ORCAMENTO_GRUPOS_QSA,
              "tile candidate budget must match QSA group budget");

/** @llmdoc Ondas por CTA do indexador fundido e da fusão multi-ladrilho (`16` ondas = `512` threads). */
constexpr int ONDAS_SELECAO_QSA = 16;
/** @llmdoc Linhas M vizinhas pontuadas por cada CTA (`24` linhas = `8` lotes de `3`, `+50%` reúso de `cache_comp`, `0` spill). */
constexpr uint32_t LINHAS_CTA_FUSAO_QSA = 24;
/** @llmdoc Equipes paralelas de seleção radix dentro do CTA (`3` equipes × `5` ondas = `15` ondas ativas, `3` linhas/lote). */
constexpr int EQUIPES_RADIX_FUSAO_QSA = 3;
/** @llmdoc Ondas por equipe paralela de seleção radix (`5` ondas = `160` threads por linha). */
constexpr int ONDAS_POR_EQUIPE_RADIX_QSA = 5;
/** @llmdoc Threads por equipe paralela de seleção radix (`160` threads). */
constexpr int VIAS_POR_EQUIPE_RADIX_QSA = 32 * ONDAS_POR_EQUIPE_RADIX_QSA;
/** @llmdoc Fatias de `512` grupos por ladrilho de `2.048` grupos (`4` fatias × `512` threads = `2.048` grupos). */
constexpr int FATIAS_LADRILHO_FUSAO_QSA = int(GRUPOS_LADRILHO_FUSAO_QSA) / (32 * ONDAS_SELECAO_QSA);
/** @llmdoc Capacidade do filtro O(1) de fronteira no CTA de fusão (`256` chaves). */
constexpr int CAPACIDADE_FRONTEIRA_RADIX_QSA = 256;
/** @llmdoc Capacidade do filtro O(1) de fronteira por equipe de 5 ondas (`64` chaves -> `sizeof(AreaLDSFusaoQSA) = 32.760 B <= 32 KiB`). */
constexpr int CAPACIDADE_FRONTEIRA_EQUIPE_QSA = 64;
/** @llmdoc Candidatos máximos por onda em LDS na fusão multi-ladrilho (`8.192` candidatos/onda, `100%` em LDS até `1M`). */
constexpr int CANDIDATOS_LDS_FUSAO_MAX = 8192;
/** @llmdoc Candidatos entregues por ladrilho à fusão multi-ladrilho (`512`). */
constexpr int CANDIDATOS_LADRILHO = f3_qsahc::GRUPOS_ORCAMENTO;
/** @llmdoc Palavras de 32 bits por ladrilho no banco de candidatos (`512` chaves + `512` índices de grupo). */
constexpr int PALAVRAS_CANDIDATOS_LADRILHO = 2 * CANDIDATOS_LADRILHO;
/** @llmdoc Linhas M vizinhas pontuadas por CTA no caminho WMMA BF16 (`16` linhas = `4` quadras × `4` cabeças). */
constexpr uint32_t LINHAS_CTA_WMMA_QSA = 16;
/** @llmdoc Passo em `uint16_t` de `iq_wmma` na LDS (`128 + 8 = 136` BF16 = `272 B`, evitando conflitos de banco 16-way). */
constexpr int PASSO_IQ_WMMA_QSA = f3_qsahc::DIM_IDX + 8;
/** @llmdoc Limiar automático em grupos para ativar WMMA BF16 no indexador QSA (`65.536` tokens / `4` = `16.384` grupos). */
constexpr uint32_t LIMIAR_GRUPOS_AUTO_WMMA_QSA = 65536u / dimensoes_modelo::INDEXADOR_COMPRESSAO;
static_assert(LIMIAR_GRUPOS_AUTO_WMMA_QSA == 16384u,
              "automatic WMMA QSA threshold must match 65536 tokens (16384 groups)");
/** @llmdoc Fatias paralelas por linha do indexador WMMA streaming para `> 65.536` tokens (`4` fatias × `2.048` palavras = `8.192` palavras/linha). */
constexpr uint32_t FATIAS_STREAM_WMMA_QSA = 4u;
/** @llmdoc Palavras de 32 bits reservadas por `(linha, fatia)` em `p.escores` (`512` chaves + `512` grupos + `680` sobreviventes + metadado). */
constexpr uint32_t PALAVRAS_REG_FATIA_QSA = 2048u;
/** @llmdoc Palavras de 32 bits por linha no modo WMMA 4-fatias (`8.192` palavras = `32 KiB`/linha; `M = 2.048` cabe em `16.777.216` palavras = `64 MiB`). */
constexpr uint32_t PALAVRAS_LINHA_4FATIAS_WMMA_QSA = FATIAS_STREAM_WMMA_QSA * PALAVRAS_REG_FATIA_QSA;
/** @llmdoc Capacidade do buffer L2 de sobreviventes por `(linha, fatia)` antes de acionar redução radix (`1024 + 680 + 340 = 2044 <= 2047`). */
constexpr int CAP_SOBREVIVENTES_FATIA_QSA = 680;
/** @llmdoc Limiar de sobreviventes acumulados que agenda descarga radix coalescida ao fim do sub-ladrilho (`512 + 680 = 1192 <= 1365`). */
constexpr int LIMIAR_GATILHO_DESCARGA_QSA = 512;
/** @llmdoc Limiar mínimo para aproveitar uma descarga radix já engatilhada por outra linha do CTA. */
constexpr int LIMIAR_COALESCER_DESCARGA_QSA = 160;
/** @llmdoc Limite de entradas de 32 bits na fusão `chaves + offs16` dentro de `lds.chaves[eq][2048]` (`1365 * 6 B = 8190 B <= 8192 B`). */
constexpr int MAX_FUSAO_LDS_FATIA_QSA = 1365;

/**
 * Calcula a quantidade de grupos atribuída a cada uma das `4` fatias streaming do indexador WMMA, arredondada a múltiplo de `2.048`.
 * @param grupos_contrato total de grupos completos do contrato (`fim / 4`)
 * @return uint32_t grupos por fatia (`<= 65.536` até `1.048.576` tokens, cabendo deslocamento local sem perda em `uint16_t`)
 * @throws Não lança.
 */
inline constexpr uint32_t grupos_por_fatia_wmma_QSA(uint32_t grupos_contrato) noexcept {
    const uint32_t bruto = (grupos_contrato + FATIAS_STREAM_WMMA_QSA - 1u) / FATIAS_STREAM_WMMA_QSA;
    return (bruto + GRUPOS_LADRILHO_FUSAO_QSA - 1u) & ~(GRUPOS_LADRILHO_FUSAO_QSA - 1u);
}
static_assert(grupos_por_fatia_wmma_QSA(CONTEXTO_MAXIMO_BLOCOS / dimensoes_modelo::INDEXADOR_COMPRESSAO) <= 65536u,
              "4-slice WMMA QSA slice size must fit uint16_t local offsets up to 1M context");

static_assert(ONDAS_SELECAO_QSA == 16, "fused QSA indexer uses 16 waves (512 threads)");
static_assert(EQUIPES_RADIX_FUSAO_QSA * ONDAS_POR_EQUIPE_RADIX_QSA <= ONDAS_SELECAO_QSA, "teams fit in 16 waves");
static_assert(LINHAS_CTA_FUSAO_QSA == 8u * uint32_t(EQUIPES_RADIX_FUSAO_QSA), "24 rows divide into 8 batches of 3");
static_assert(FATIAS_LADRILHO_FUSAO_QSA == 4, "2048-group tile consists of four 512-group slices");

/** @llmdoc Ponteiro `address_space(1)` para vetor de 16 B (`v4u`), garantindo emissão de `global_load_b128`. */
using PtrU4GlobalQSA = const __attribute__((address_space(1))) f3_qsahc::v4u*;
/** @llmdoc Vetor escalar de 8 FP32 (`32 B`) em `address_space(4)`, garantindo `s_load_b256` direto em SGPRs. */
typedef float OctetoIQSMEM __attribute__((ext_vector_type(8)));
using PtrOctetoIQSMEM = const __attribute__((address_space(4))) OctetoIQSMEM*;
/** @llmdoc Octeto contíguo de 8 VGPRs FP32 (`[par, ímpar] × 4`) para garantir paridade de destino e bancos `vsrc1` no VOPD. */
typedef float OctetoVGPRQSA __attribute__((ext_vector_type(8)));

/** @llmdoc Área de trabalho estendida do radix CTA-inteiro (`16` ondas) com filtro O(1) de fronteira (`δ = 0`). */
struct TrabalhoSelecaoRapidaQSA {
    f3_qsahc::TrabalhoSelecaoQSA base;
    uint32_t chave_front[CAPACIDADE_FRONTEIRA_RADIX_QSA];
    int qtd_balde;
    int n_front;
    int restante_novo;
};

/**
 * Fecha uma passada do radix CTA-inteiro registrando também o tamanho `qtd_balde` do balde fronteira escolhido.
 * @param desloc deslocamento em bits do byte atual (`24, 16, 8, 0`)
 * @param area estado compartilhado do radix CTA-inteiro
 * @return void
 * @throws Nenhuma.
 */
__device__ __forceinline__ void fechar_passada_rapida_QSA(int desloc, TrabalhoSelecaoRapidaQSA& area) noexcept {
    const int lane = int(threadIdx.x & 31u);
    const int primeiro = 255 - 8 * lane;
    const uint32_t prefixo = area.base.prefixo, mascara = area.base.mascara;
    int s = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += area.base.hist[primeiro - j];
    const int inc = f3_qsahc::prefixo_wave32(s), exc = inc - s, k = area.base.restante;
    if (exc < k && k <= inc) {
        int acum = exc;
        for (int j = 0; j < 8; ++j) {
            const int b = primeiro - j;
            const int hb = area.base.hist[b];
            if (acum + hb >= k) {
                area.base.prefixo = prefixo | (uint32_t(b) << desloc);
                area.base.mascara = mascara | (255u << desloc);
                area.base.restante = k - acum;
                area.qtd_balde = hb;
                break;
            }
            acum += hb;
        }
    }
}

/**
 * Escolhe as 512 maiores chaves de uma lista cooperativa no CTA de 16 ondas (`δ = 0`), resolvendo o balde fronteira
 * `<= 256` em `O(1)` numa única barreira após 16 bits e compactando em 1 única varredura de prefixo telescópica.
 * @tparam Ler chamável `uint32_t(int i)`
 * @tparam Publicar chamável `void(int destino, int i)`
 * @param ler leitor de chaves
 * @param n total de candidatos (`> 512`)
 * @param area scratch em LDS do radix rápido
 * @param publicar escritor de candidatos escolhidos em ordem crescente de `i`
 * @return int quantidade total escolhida (`512`)
 * @throws Nenhuma.
 */
template <class Ler, class Publicar>
__device__ __forceinline__ int escolher_melhores_rapido_QSA(
    Ler ler, int n, TrabalhoSelecaoRapidaQSA& area, Publicar publicar) {
    constexpr int VIAS = 32 * ONDAS_SELECAO_QSA;
    const int t = int(threadIdx.x);
    const int lane = t & 31;
    if (t == 0) {
        f3_qsahc::iniciar_radix_QSA(area.base);
        area.qtd_balde = n;
        area.n_front = 0;
        area.restante_novo = 0;
    }
    __syncthreads();

    for (int desloc = 24; desloc >= 16; desloc -= 8) {
        if (area.qtd_balde <= area.base.restante) break;
        if (t < 256) area.base.hist[t] = 0;
        __syncthreads();
        const uint32_t prefixo = area.base.prefixo, mascara = area.base.mascara;
        if (desloc == 24) {
            for (int base_i = (t & ~31); base_i < n; base_i += VIAS) {
                const int i = base_i + lane;
                const bool dentro = (i < n);
                const uint32_t c = dentro ? ler(i) : 0u;
                uint32_t ativos = __builtin_amdgcn_ballot_w32(dentro && ((c & mascara) == prefixo));
                const uint32_t balde = (c >> 24) & 255u;
                while (ativos != 0u) {
                    const int lider = __ffs(int(ativos)) - 1;
                    const uint32_t alvo = uint32_t(__builtin_amdgcn_readlane(int(balde), lider));
                    const uint32_t iguais_b = __builtin_amdgcn_ballot_w32(balde == alvo) & ativos;
                    if (lane == lider) atomicAdd(&area.base.hist[alvo], __popc(iguais_b));
                    ativos &= ~iguais_b;
                }
            }
        } else {
            for (int i = t; i < n; i += VIAS) {
                const uint32_t c = ler(i);
                if ((c & mascara) == prefixo) {
                    atomicAdd(&area.base.hist[(c >> 16) & 255u], 1);
                }
            }
        }
        __syncthreads();
        if (t < 32) fechar_passada_rapida_QSA(desloc, area);
        __syncthreads();
    }

    const int qb16 = area.qtd_balde;
    bool usou_fronteira = false;
    if (qb16 > area.base.restante) {
        if (qb16 <= CAPACIDADE_FRONTEIRA_RADIX_QSA) {
            usou_fronteira = true;
            if (t == 0) area.restante_novo = area.base.restante;
            const uint32_t pref16 = area.base.prefixo, masc16 = area.base.mascara;
            for (int i = t; i < n; i += VIAS) {
                const uint32_t c = ler(i);
                if ((c & masc16) == pref16) {
                    const int slot = atomicAdd(&area.n_front, 1);
                    if (slot < CAPACIDADE_FRONTEIRA_RADIX_QSA) area.chave_front[slot] = c;
                }
            }
            __syncthreads();
            const int nf = area.n_front;
            const int k_alvo = area.base.restante;
            if (t < nf) {
                const uint32_t meu = area.chave_front[t];
                int maiores_f = 0, iguais_antes_f = 0;
                for (int j = 0; j < nf; ++j) {
                    const uint32_t cj = area.chave_front[j];
                    maiores_f += (cj > meu);
                    if (j < t) iguais_antes_f += (cj == meu);
                }
                if (maiores_f + iguais_antes_f == k_alvo - 1) {
                    area.base.prefixo = meu;
                    area.base.mascara = 0xFFFFFFFFu;
                    area.restante_novo = k_alvo - maiores_f;
                }
            }
            __syncthreads();
        } else {
            for (int desloc = 8; desloc >= 0; desloc -= 8) {
                if (area.qtd_balde <= area.base.restante) break;
                if (t < 256) area.base.hist[t] = 0;
                __syncthreads();
                const uint32_t prefixo = area.base.prefixo, mascara = area.base.mascara;
                for (int base_i = (t & ~31); base_i < n; base_i += VIAS) {
                    const int i = base_i + lane;
                    const bool dentro = (i < n);
                    const uint32_t c = dentro ? ler(i) : 0u;
                    uint32_t ativos = __builtin_amdgcn_ballot_w32(dentro && ((c & mascara) == prefixo));
                    const uint32_t balde = (c >> desloc) & 255u;
                    while (ativos != 0u) {
                        const int lider = __ffs(int(ativos)) - 1;
                        const uint32_t alvo = uint32_t(__builtin_amdgcn_readlane(int(balde), lider));
                        const uint32_t iguais_b = __builtin_amdgcn_ballot_w32(balde == alvo) & ativos;
                        if (lane == lider) atomicAdd(&area.base.hist[alvo], __popc(iguais_b));
                        ativos &= ~iguais_b;
                    }
                }
                __syncthreads();
                if (t < 32) fechar_passada_rapida_QSA(desloc, area);
                __syncthreads();
            }
        }
    }

    const uint32_t limiar = area.base.prefixo;
    const uint32_t masc_final = area.base.mascara;
    const int tomar = usou_fronteira ? area.restante_novo : area.base.restante;
    const int por_via = (n + VIAS - 1) / VIAS;
    const int ini = min(n, t * por_via), fim = min(n, ini + por_via);
    int iguais = 0, maiores = 0;
    for (int i = ini; i < fim; ++i) {
        const uint32_t cm = ler(i) & masc_final;
        iguais += (cm == limiar);
        maiores += (cm > limiar);
    }
    int rank = 0, destino = 0, total = 0;
    if (n < 32768) {
        int total_pac = 0;
        const int exc_pac = f3_qsahc::prefixo_bloco<ONDAS_SELECAO_QSA>((maiores << 15) | iguais, area.base.trabalho, total_pac);
        rank = exc_pac & 0x7FFFu;
        destino = (exc_pac >> 15) + min(rank, tomar);
        total = (total_pac >> 15) + min(total_pac & 0x7FFFu, tomar);
    } else {
        rank = f3_qsahc::prefixo_bloco<ONDAS_SELECAO_QSA>(iguais, area.base.trabalho, total);
        destino = f3_qsahc::prefixo_bloco<ONDAS_SELECAO_QSA>(
            maiores + max(0, min(iguais, tomar - rank)), area.base.trabalho, total);
    }
    for (int i = ini; i < fim; ++i) {
        const uint32_t cm = ler(i) & masc_final;
        if (cm > limiar || (cm == limiar && rank++ < tomar)) publicar(destino++, i);
    }
    return total;
}

/** @llmdoc Área de trabalho de uma equipe de `5` ondas (`160` threads) para o radix top-512 rápido em LDS (`δ = 0`). */
struct EstadoEquipeRadixQSA {
    int hist[256];
    uint32_t chave_front[CAPACIDADE_FRONTEIRA_EQUIPE_QSA];
    int trabalho[ONDAS_POR_EQUIPE_RADIX_QSA + 1];
    uint32_t prefixo;
    uint32_t mascara;
    int restante;
    int restante_novo;
    int qtd_balde;
    int n_front;
};

/** @llmdoc LDS de `32.760 B` (`<= 32 KiB` -> `2` CTAs residentes/WGP = `32` ondas/WGP = `8` ondas/SIMD no `gfx1151`):
 *   `chaves[3][2048]` (`24 KiB`, em `union` temporalmente disjunta com `iq_wmma[64][136]` de `17 KiB` no caminho WMMA)
 *   + `ch_extra[2][512]` (`4 KiB`) + `radix[3]` (`3.984 B`) + `meta_n_lad[26]`. */
struct AreaLDSFusaoQSA {
    union {
        uint32_t chaves[EQUIPES_RADIX_FUSAO_QSA][GRUPOS_LADRILHO_FUSAO_QSA];
        uint16_t iq_wmma[LINHAS_CTA_WMMA_QSA * f3_qsahc::CAB_IDX][PASSO_IQ_WMMA_QSA];
    };
    uint32_t ch_extra[2][32 * ONDAS_SELECAO_QSA];
    EstadoEquipeRadixQSA radix[EQUIPES_RADIX_FUSAO_QSA];
    int meta_n_lad[26];
};
static_assert(sizeof(AreaLDSFusaoQSA) <= 32768u, "AreaLDSFusaoQSA must stay <= 32 KiB for 2 CTAs/WGP on gfx1151");

/**
 * Soma de prefixo exclusiva dentro de uma equipe de `5` ondas (`160` threads), sincronizada pelo CTA de `512` threads.
 * @param v valor inteiro da via
 * @param tid_eq índice da thread dentro da equipe (`0..159`)
 * @param ativo verdadeiro se a equipe participa da redução
 * @param lds_trab buffer de `6` inteiros na LDS da equipe
 * @return int soma exclusiva das vias `0..tid_eq-1` da equipe
 * @throws Nenhuma.
 */
__device__ __forceinline__ int prefixo_equipe5_QSA(int v, int tid_eq, bool ativo,
                                                   int (&lds_trab)[ONDAS_POR_EQUIPE_RADIX_QSA + 1]) noexcept {
    const int lane = tid_eq & 31;
    const int onda_eq = tid_eq >> 5;
    const int inc = f3_qsahc::prefixo_wave32(ativo ? v : 0);
    if (ativo && lane == 31) lds_trab[onda_eq] = inc;
    __syncthreads();
    if (ativo && onda_eq == 0) {
        const int s = (lane < ONDAS_POR_EQUIPE_RADIX_QSA) ? lds_trab[lane] : 0;
        const int si = f3_qsahc::prefixo_wave32(s);
        if (lane < ONDAS_POR_EQUIPE_RADIX_QSA) lds_trab[lane] = si - s;
        if (lane == 31) lds_trab[ONDAS_POR_EQUIPE_RADIX_QSA] = si;
    }
    __syncthreads();
    return ativo ? (lds_trab[onda_eq] + inc - v) : 0;
}

/**
 * Fecha uma passada do radix de uma equipe de `5` ondas (`tid_eq < 32`), registrando `qtd_balde`.
 * @param desloc deslocamento em bits do byte avaliado
 * @param lane via `0..31` da onda 0 da equipe
 * @param est estado em LDS da equipe
 * @return void
 * @throws Nenhuma.
 */
__device__ __forceinline__ void fechar_passada_equipe5_QSA(int desloc, int lane, EstadoEquipeRadixQSA& est) noexcept {
    const int primeiro = 255 - 8 * lane;
    const uint32_t prefixo = est.prefixo, mascara = est.mascara;
    int s = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += est.hist[primeiro - j];
    const int inc = f3_qsahc::prefixo_wave32(s), exc = inc - s, k = est.restante;
    if (exc < k && k <= inc) {
        int acum = exc;
        for (int j = 0; j < 8; ++j) {
            const int b = primeiro - j;
            const int hb = est.hist[b];
            if (acum + hb >= k) {
                est.prefixo = prefixo | (uint32_t(b) << desloc);
                est.mascara = mascara | (255u << desloc);
                est.restante = k - acum;
                est.qtd_balde = hb;
                break;
            }
            acum += hb;
        }
    }
}

/**
 * Seleciona simultaneamente nas `3` equipes de `160` threads os 512 melhores grupos de até `3` linhas (`δ = 0`), com
 * ranking O(1) livre de corridas do balde fronteira `<= 64` em 1 barreira e compactação telescópica em 1 única varredura de prefixo.
 * @tparam Publicar chamável `void(int equipe, int destino, int idx_local)`
 * @param chaves_eq buffer de `2.048` chaves da equipe em LDS
 * @param n_eq grupos válidos desta linha no ladrilho (`0..2048`)
 * @param equipe_valida verdadeiro para as `480` threads das `3` equipes
 * @param equipe índice da equipe (`0..2`)
 * @param tid_eq índice da thread na equipe (`0..159`)
 * @param est estado do radix da equipe em LDS
 * @param flag_fallback_cta flag compartilhada na LDS para sincronizar eventual fallback `> 64`
 * @param publicar escritor dos `512` (ou `n_eq`) grupos escolhidos
 * @return void
 * @throws Nenhuma.
 */
template <class Publicar>
__device__ __forceinline__ void selecionar_lote_equipes_QSA(
    const uint32_t (&chaves_eq)[GRUPOS_LADRILHO_FUSAO_QSA],
    int n_eq, bool equipe_valida, int equipe, int tid_eq, EstadoEquipeRadixQSA& est, int& flag_fallback_cta,
    Publicar publicar) {
    constexpr int VIAS_EQ = VIAS_POR_EQUIPE_RADIX_QSA;
    const int lane = tid_eq & 31;
    const bool precisa_radix = equipe_valida && (n_eq > CANDIDATOS_LADRILHO);

    if (equipe_valida && n_eq > 0 && !precisa_radix) {
        for (int i = tid_eq; i < n_eq; i += VIAS_EQ) {
            publicar(equipe, i, i);
        }
    }

    if (equipe_valida && tid_eq == 0) {
        if (equipe == 0) flag_fallback_cta = 0;
        if (precisa_radix) {
            est.prefixo = 0u;
            est.mascara = 0u;
            est.restante = CANDIDATOS_LADRILHO;
            est.restante_novo = CANDIDATOS_LADRILHO;
            est.qtd_balde = n_eq;
            est.n_front = 0;
        }
    }
    __syncthreads();

    // Passada desloc = 24 (expoente concentrado em 3-4 baldes: coalescimento wave32 por ballot).
    {
        const bool ativa24 = precisa_radix && (est.qtd_balde > est.restante);
        if (ativa24) {
            for (int h = tid_eq; h < 256; h += VIAS_EQ) est.hist[h] = 0;
        }
        __syncthreads();
        if (ativa24) {
            for (int base_i = (tid_eq & ~31); base_i < n_eq; base_i += VIAS_EQ) {
                const int i = base_i + lane;
                const bool dentro = (i < n_eq);
                const uint32_t c = dentro ? chaves_eq[i] : 0u;
                uint32_t ativos = __builtin_amdgcn_ballot_w32(dentro);
                const uint32_t balde = (c >> 24) & 255u;
                while (ativos != 0u) {
                    const int lider = __ffs(int(ativos)) - 1;
                    const uint32_t alvo = uint32_t(__builtin_amdgcn_readlane(int(balde), lider));
                    const uint32_t iguais_b = __builtin_amdgcn_ballot_w32(balde == alvo) & ativos;
                    if (lane == lider) atomicAdd(&est.hist[alvo], __popc(iguais_b));
                    ativos &= ~iguais_b;
                }
            }
        }
        __syncthreads();
        if (ativa24 && tid_eq < 32) fechar_passada_equipe5_QSA(24, lane, est);
        __syncthreads();
    }

    // Passada desloc = 16 (mantissa espalhada nos 32 bancos LDS: `ds_add_u32` direto em 1 instrução, sem laço serial!).
    {
        const bool ativa16 = precisa_radix && (est.qtd_balde > est.restante);
        if (ativa16) {
            for (int h = tid_eq; h < 256; h += VIAS_EQ) est.hist[h] = 0;
        }
        __syncthreads();
        if (ativa16) {
            const uint32_t prefixo = est.prefixo, mascara = est.mascara;
            for (int i = tid_eq; i < n_eq; i += VIAS_EQ) {
                const uint32_t c = chaves_eq[i];
                if ((c & mascara) == prefixo) {
                    atomicAdd(&est.hist[(c >> 16) & 255u], 1);
                }
            }
        }
        __syncthreads();
        if (ativa16 && tid_eq < 32) fechar_passada_equipe5_QSA(16, lane, est);
        __syncthreads();
    }

    const bool precisa_baixas = precisa_radix && (est.qtd_balde > est.restante);
    const bool usar_front = precisa_baixas && (est.qtd_balde <= CAPACIDADE_FRONTEIRA_EQUIPE_QSA);
    const bool precisa_fallback = precisa_baixas && !usar_front;
    if (precisa_fallback && tid_eq == 0) atomicExch(&flag_fallback_cta, 1);
    if (usar_front) {
        if (tid_eq == 0) est.restante_novo = est.restante;
        const uint32_t pref16 = est.prefixo, masc16 = est.mascara;
        for (int i = tid_eq; i < n_eq; i += VIAS_EQ) {
            const uint32_t c = chaves_eq[i];
            if ((c & masc16) == pref16) {
                const int slot = atomicAdd(&est.n_front, 1);
                if (slot < CAPACIDADE_FRONTEIRA_EQUIPE_QSA) est.chave_front[slot] = c;
            }
        }
    }
    __syncthreads();

    if (usar_front) {
        const int nf_eq = est.n_front;
        const int k_alvo = est.restante;
        if (tid_eq < nf_eq) {
            const uint32_t meu = est.chave_front[tid_eq];
            int maiores_f = 0, iguais_antes_f = 0;
            for (int j = 0; j < nf_eq; ++j) {
                const uint32_t cj = est.chave_front[j];
                maiores_f += (cj > meu);
                if (j < tid_eq) iguais_antes_f += (cj == meu);
            }
            if (maiores_f + iguais_antes_f == k_alvo - 1) {
                est.prefixo = meu;
                est.mascara = 0xFFFFFFFFu;
                est.restante_novo = k_alvo - maiores_f;
            }
        }
    }
    const bool algum_fallback_cta = (flag_fallback_cta != 0);
    __syncthreads();

    if (__builtin_expect(algum_fallback_cta, 0)) {
        for (int desloc = 8; desloc >= 0; desloc -= 8) {
            const bool ativa_passada = precisa_fallback && (est.qtd_balde > est.restante);
            if (ativa_passada) {
                for (int h = tid_eq; h < 256; h += VIAS_EQ) est.hist[h] = 0;
            }
            __syncthreads();
            if (ativa_passada) {
                const uint32_t prefixo = est.prefixo, mascara = est.mascara;
                for (int i = tid_eq; i < n_eq; i += VIAS_EQ) {
                    const uint32_t c = chaves_eq[i];
                    if ((c & mascara) == prefixo) {
                        atomicAdd(&est.hist[(c >> desloc) & 255u], 1);
                    }
                }
            }
            __syncthreads();
            if (ativa_passada && tid_eq < 32) fechar_passada_equipe5_QSA(desloc, lane, est);
            __syncthreads();
        }
    }

    const uint32_t limiar = precisa_radix ? est.prefixo : 0u;
    const uint32_t masc_final = precisa_radix ? est.mascara : 0xFFFFFFFFu;
    const int tomar = precisa_radix ? (usar_front ? est.restante_novo : est.restante) : 0;
    const int por_via = precisa_radix ? ((n_eq + VIAS_EQ - 1) / VIAS_EQ) : 0;
    const int ini = precisa_radix ? min(n_eq, tid_eq * por_via) : 0;
    const int fim = precisa_radix ? min(n_eq, ini + por_via) : 0;
    int iguais = 0, maiores = 0;
    for (int i = ini; i < fim; ++i) {
        const uint32_t cm = chaves_eq[i] & masc_final;
        iguais += (cm == limiar);
        maiores += (cm > limiar);
    }
    const int exc_pac = prefixo_equipe5_QSA((maiores << 15) | iguais, tid_eq, precisa_radix, est.trabalho);
    int rank = exc_pac & 0x7FFFu;
    int destino = (exc_pac >> 15) + min(rank, tomar);
    if (precisa_radix) {
        for (int i = ini; i < fim; ++i) {
            const uint32_t cm = chaves_eq[i] & masc_final;
            if (cm > limiar || (cm == limiar && rank++ < tomar)) {
                publicar(equipe, destino++, i);
            }
        }
    }
}

/**
 * Pontua um grupo comprimido (`comprimida`, 256 B BF16 em `address_space(1)`) contra `24` consultas consecutivas em
 * `iq_cta` (`SMEM K$`), agrupando `96` cabeças em `12` cláusulas `s_load_b256` de `8` cabeças (`64` SGPRs -> `TotalSGPRs <= 86`,
 * `0` spill de SGPR/VGPR, `0` scratch) e defasando `k[e]` (`e = t - (j & 3)`) para dual-issue VOPD (`δ = 0`).
 */
__device__ __forceinline__ void pontuar_fatia24_vopd_QSA(
    PtrU4GlobalQSA comprimida, bool valido, f3_qsahc::LinhaIQ iq_cta,
    uint32_t (&lds_chaves)[EQUIPES_RADIX_FUSAO_QSA][GRUPOS_LADRILHO_FUSAO_QSA], int desl_lds,
    uint32_t& r3, uint32_t& r4, uint32_t& r5,
    uint32_t& r6, uint32_t& r7, uint32_t& r8, uint32_t& r9, uint32_t& r10, uint32_t& r11,
    uint32_t& r12, uint32_t& r13, uint32_t& r14, uint32_t& r15, uint32_t& r16, uint32_t& r17,
    uint32_t& r18, uint32_t& r19, uint32_t& r20, uint32_t& r21, uint32_t& r22, uint32_t& r23) noexcept {
    using namespace f3_qsahc;
    constexpr int TOTAL_CAB = 24 * CAB_IDX; // 96 cabeças (12 × 8 exatas!)
    constexpr int LOTE_CAB = 8;             // 8 × s_load_b256 = 64 SGPRs -> TotalSGPRs <= 86 (0 spill!)
    float prod[TOTAL_CAB];
#pragma unroll
    for (int i = 0; i < TOTAL_CAB; ++i) prod[i] = 0.0f;

    if (valido) {
#pragma unroll 1
        for (int c = 0; c < DIM_IDX / 8; ++c) {
            const v4u rv = comprimida[c];
            float k[8];
            bf16x8_para_f32(make_uint4(rv.x, rv.y, rv.z, rv.w), k);
            const PtrOctetoIQSMEM iq8 = (PtrOctetoIQSMEM)(iq_cta + c * 8);
#pragma unroll
            for (int b = 0; b < TOTAL_CAB; b += LOTE_CAB) {
                if (b > 0) __builtin_amdgcn_sched_barrier(0);
                OctetoIQSMEM q[LOTE_CAB];
#pragma unroll
                for (int j = 0; j < LOTE_CAB; ++j) {
                    q[j] = iq8[(b + j) * (DIM_IDX / 8)];
                }
#pragma unroll
                for (int t = 0; t < 8 + 3; ++t) {
#pragma unroll
                    for (int j = 0; j < LOTE_CAB; ++j) {
                        const int e = t - (j & 3);
                        if (e >= 0 && e < 8) {
                            prod[b + j] = fmaf(q[j][e], k[e], prod[b + j]);
                        }
                    }
                }
            }
        }
    }

    const auto fechar_linha = [&](int r) __attribute__((always_inline)) -> uint32_t {
        if (!valido) return 0u;
        float soma = 0.0f;
#pragma unroll
        for (int h = 0; h < CAB_IDX; ++h) soma += fmaxf(prod[r * CAB_IDX + h], 0.0f);
        return chave_escore(soma);
    };
#pragma unroll
    for (int eq = 0; eq < EQUIPES_RADIX_FUSAO_QSA; ++eq) lds_chaves[eq][desl_lds] = fechar_linha(eq);
    r3 = fechar_linha(3);   r4 = fechar_linha(4);   r5 = fechar_linha(5);
    r6 = fechar_linha(6);   r7 = fechar_linha(7);   r8 = fechar_linha(8);
    r9 = fechar_linha(9);   r10 = fechar_linha(10); r11 = fechar_linha(11);
    r12 = fechar_linha(12); r13 = fechar_linha(13); r14 = fechar_linha(14);
    r15 = fechar_linha(15); r16 = fechar_linha(16); r17 = fechar_linha(17);
    r18 = fechar_linha(18); r19 = fechar_linha(19); r20 = fechar_linha(20);
    r21 = fechar_linha(21); r22 = fechar_linha(22); r23 = fechar_linha(23);
}

/**
 * Pontua em FP32 VOPD (`δ = 0`, `24` linhas, `<= 180` VGPRs, `32,0 KiB` LDS -> `2` CTAs/WGP = `8` ondas/SIMD no `gfx1151`,
 * `0` scratch, `0` spill VGPR/SGPR) e seleciona top-512 em `3` equipes paralelas (`0` releituras LDS no radix!).
 * @tparam LINHAS_CTA especialização `24` (`linhas >= 24`) ou `1` (`linhas < 24`)
 * @param p parâmetros do indexador da janela
 * @param linhas quantidade de linhas M na janela
 * @return void
 * @throws Nenhuma.
 */
template <int LINHAS_CTA>
static __global__ __launch_bounds__(32 * ONDAS_SELECAO_QSA)
#if defined(__gfx1151__)
    __attribute__((amdgpu_waves_per_eu(8, 8)))
#else
    __attribute__((amdgpu_waves_per_eu(5, 5)))
#endif
    void pontuar_selecionar_ladrilho_QSA_prefill(
    const f3_qsahc::ParamIndexador p, const uint32_t linhas) {
    using namespace f3_qsahc;
    static_assert(LINHAS_CTA == int(LINHAS_CTA_FUSAO_QSA) || LINHAS_CTA == 1,
                  "LINHAS_CTA specialization must be 24 or 1");
    constexpr int VIAS = 32 * ONDAS_SELECAO_QSA; // 512 threads
    __shared__ alignas(16) AreaLDSFusaoQSA lds;

    const int tid = int(threadIdx.x);
    const int onda = tid >> 5;
    const int lane = tid & 31;
    const uint32_t blocos_linhas = (linhas + uint32_t(LINHAS_CTA) - 1u) / uint32_t(LINHAS_CTA);
    const int primeira_unica = int(blocos_linhas - 1u - blockIdx.x) * LINHAS_CTA;
    const int limite_unica = min(int(linhas), primeira_unica + LINHAS_CTA);
    const int base_iq = min(primeira_unica, int(linhas) - LINHAS_CTA);
    const int inicio_ladrilho = int(blockIdx.y) * int(GRUPOS_LADRILHO_FUSAO_QSA);
    const bool unico_ladrilho_janela = (p.grupos_max <= int(GRUPOS_LADRILHO_FUSAO_QSA));

    if (blockIdx.y == 0u) {
        for (int m_r = primeira_unica + onda; m_r < limite_unica; m_r += ONDAS_SELECAO_QSA) {
            const int tam_r = p.comprimentos[m_r] + 1;
            const int grp_r = tam_r / COMPRESSAO;
            if (grp_r <= GRUPOS_ORCAMENTO) {
                int* const ids_r = p.ids + size_t(m_r) * TOKENS_MAX;
                for (int i = lane; i < tam_r; i += 32) ids_r[i] = i;
                if (lane == 0) p.contagem[m_r] = tam_r;
            }
        }
    }

    if (tid < 32) {
        int n_lad = 0;
        if (tid < LINHAS_CTA) {
            const int m_r = base_iq + tid;
            if (m_r >= primeira_unica && m_r < limite_unica) {
                const int grp_r = (p.comprimentos[m_r] + 1) / COMPRESSAO;
                if (grp_r > GRUPOS_ORCAMENTO && inicio_ladrilho < grp_r) {
                    n_lad = min(int(GRUPOS_LADRILHO_FUSAO_QSA), grp_r - inicio_ladrilho);
                }
            }
        }
        if (tid < 24) lds.meta_n_lad[tid] = n_lad;
        int mx = n_lad;
#pragma unroll
        for (int d = 16; d >= 1; d >>= 1) mx = max(mx, __shfl_xor(mx, d, 32));
        if (tid == 0) lds.meta_n_lad[24] = mx;
    }
    __syncthreads();

    const int n_lad_cta_max = lds.meta_n_lad[24];
    if (n_lad_cta_max <= 0) return;

    const PtrU4GlobalQSA base_comp_global = (PtrU4GlobalQSA)(p.cache_comp);
    const bool val_s0 = (0 * VIAS + tid < n_lad_cta_max);
    const bool val_s1 = (1 * VIAS + tid < n_lad_cta_max);
    const bool val_s2 = (2 * VIAS + tid < n_lad_cta_max);
    const bool val_s3 = (3 * VIAS + tid < n_lad_cta_max);
    const PtrU4GlobalQSA comp_s0 = val_s0
        ? (PtrU4GlobalQSA)(enderecar_chave_comprimida(p.tabela, p.cache_comp, inicio_ladrilho + 0 * VIAS + tid))
        : base_comp_global;
    const PtrU4GlobalQSA comp_s1 = val_s1
        ? (PtrU4GlobalQSA)(enderecar_chave_comprimida(p.tabela, p.cache_comp, inicio_ladrilho + 1 * VIAS + tid))
        : base_comp_global;
    const PtrU4GlobalQSA comp_s2 = val_s2
        ? (PtrU4GlobalQSA)(enderecar_chave_comprimida(p.tabela, p.cache_comp, inicio_ladrilho + 2 * VIAS + tid))
        : base_comp_global;
    const PtrU4GlobalQSA comp_s3 = val_s3
        ? (PtrU4GlobalQSA)(enderecar_chave_comprimida(p.tabela, p.cache_comp, inicio_ladrilho + 3 * VIAS + tid))
        : base_comp_global;

    const LinhaIQ iq_cta = enderecar_IQ_linha(p.iq, base_iq);
    const bool equipe_valida = (tid < EQUIPES_RADIX_FUSAO_QSA * VIAS_POR_EQUIPE_RADIX_QSA);
    const int equipe = equipe_valida ? (tid / VIAS_POR_EQUIPE_RADIX_QSA) : 0;
    const int tid_eq = equipe_valida ? (tid - equipe * VIAS_POR_EQUIPE_RADIX_QSA) : 0;
    const size_t passo_banco = passo_candidatos_linha_QSA(uint32_t(p.grupos_max));
    const size_t desl_lad = size_t(blockIdx.y) * size_t(PALAVRAS_CANDIDATOS_LADRILHO);

    const auto publicar_lote_equipe = [&](int r_meu) {
        const int n_eq = (equipe_valida && r_meu < LINHAS_CTA) ? lds.meta_n_lad[r_meu] : 0;
        const int m_eq = base_iq + r_meu;
        if (unico_ladrilho_janela) {
            int* const ids_eq = (n_eq > 0) ? (p.ids + size_t(m_eq) * TOKENS_MAX) : nullptr;
            selecionar_lote_equipes_QSA(
                lds.chaves[equipe], n_eq, equipe_valida, equipe, tid_eq, lds.radix[equipe], lds.meta_n_lad[25],
                [&](int, int destino, int idx_local) {
                    const int grupo_esc = inicio_ladrilho + idx_local;
#pragma unroll
                    for (int j = 0; j < COMPRESSAO; ++j) {
                        ids_eq[destino * COMPRESSAO + j] = grupo_esc * COMPRESSAO + j;
                    }
                });
            if (n_eq > 0) {
                const int tam_eq = p.comprimentos[m_eq] + 1;
                const int grp_eq = tam_eq / COMPRESSAO;
                const int cauda_eq = tam_eq - grp_eq * COMPRESSAO;
                if (tid_eq < cauda_eq) {
                    ids_eq[GRUPOS_ORCAMENTO * COMPRESSAO + tid_eq] = grp_eq * COMPRESSAO + tid_eq;
                }
                if (tid_eq == 0) {
                    p.contagem[m_eq] = GRUPOS_ORCAMENTO * COMPRESSAO + cauda_eq;
                }
            }
        } else {
            uint32_t* const area_lad = (n_eq > 0)
                ? (reinterpret_cast<uint32_t*>(p.escores) + size_t(m_eq) * passo_banco + desl_lad)
                : nullptr;
            selecionar_lote_equipes_QSA(
                lds.chaves[equipe], n_eq, equipe_valida, equipe, tid_eq, lds.radix[equipe], lds.meta_n_lad[25],
                [&](int, int destino, int idx_local) {
                    area_lad[destino] = lds.chaves[equipe][idx_local];
                    area_lad[CANDIDATOS_LADRILHO + destino] = uint32_t(inicio_ladrilho + idx_local);
                });
        }
    };

    if constexpr (LINHAS_CTA == 1) {
        const auto pontuar_um = [&](PtrU4GlobalQSA comp_s, bool val_s, int s_idx) {
            uint32_t ch0 = 0u;
            if (val_s) {
                float esc[1];
                calcular_escores_grupo_QSA<1>((const uint4*)(comp_s), iq_cta, esc);
                ch0 = chave_escore(esc[0]);
            }
            lds.chaves[0][s_idx * VIAS + tid] = ch0;
        };
        pontuar_um(comp_s0, val_s0, 0);
        pontuar_um(comp_s1, val_s1, 1);
        pontuar_um(comp_s2, val_s2, 2);
        pontuar_um(comp_s3, val_s3, 3);
        __syncthreads();
        publicar_lote_equipe(equipe);
    } else {
        uint32_t s0_3_lds, s0_4_lds, s0_5, s0_6, s0_7, s0_8, s0_9, s0_10, s0_11;
        uint32_t s0_12, s0_13, s0_14, s0_15, s0_16, s0_17, s0_18, s0_19, s0_20, s0_21, s0_22, s0_23;
        pontuar_fatia24_vopd_QSA(comp_s0, val_s0, iq_cta, lds.chaves, 0 * VIAS + tid,
                                 s0_3_lds, s0_4_lds, s0_5, s0_6, s0_7, s0_8, s0_9, s0_10, s0_11,
                                 s0_12, s0_13, s0_14, s0_15, s0_16, s0_17, s0_18, s0_19, s0_20, s0_21, s0_22, s0_23);
        lds.ch_extra[0][tid] = s0_3_lds;
        lds.ch_extra[1][tid] = s0_4_lds;

        uint32_t s1_3, s1_4, s1_5, s1_6, s1_7, s1_8, s1_9, s1_10, s1_11;
        uint32_t s1_12, s1_13, s1_14, s1_15, s1_16, s1_17, s1_18, s1_19, s1_20, s1_21, s1_22, s1_23;
        pontuar_fatia24_vopd_QSA(comp_s1, val_s1, iq_cta, lds.chaves, 1 * VIAS + tid,
                                 s1_3, s1_4, s1_5, s1_6, s1_7, s1_8, s1_9, s1_10, s1_11,
                                 s1_12, s1_13, s1_14, s1_15, s1_16, s1_17, s1_18, s1_19, s1_20, s1_21, s1_22, s1_23);

        uint32_t s2_3, s2_4, s2_5, s2_6, s2_7, s2_8, s2_9, s2_10, s2_11;
        uint32_t s2_12, s2_13, s2_14, s2_15, s2_16, s2_17, s2_18, s2_19, s2_20, s2_21, s2_22, s2_23;
        pontuar_fatia24_vopd_QSA(comp_s2, val_s2, iq_cta, lds.chaves, 2 * VIAS + tid,
                                 s2_3, s2_4, s2_5, s2_6, s2_7, s2_8, s2_9, s2_10, s2_11,
                                 s2_12, s2_13, s2_14, s2_15, s2_16, s2_17, s2_18, s2_19, s2_20, s2_21, s2_22, s2_23);

        uint32_t s3_3, s3_4, s3_5, s3_6, s3_7, s3_8, s3_9, s3_10, s3_11;
        uint32_t s3_12, s3_13, s3_14, s3_15, s3_16, s3_17, s3_18, s3_19, s3_20, s3_21, s3_22, s3_23;
        pontuar_fatia24_vopd_QSA(comp_s3, val_s3, iq_cta, lds.chaves, 3 * VIAS + tid,
                                 s3_3, s3_4, s3_5, s3_6, s3_7, s3_8, s3_9, s3_10, s3_11,
                                 s3_12, s3_13, s3_14, s3_15, s3_16, s3_17, s3_18, s3_19, s3_20, s3_21, s3_22, s3_23);

#pragma nounroll
        for (int lote = 0; lote < LINHAS_CTA / EQUIPES_RADIX_FUSAO_QSA; ++lote) {
            if (lote > 0) {
                __syncthreads();
                const auto sel7 = [](int l, uint32_t v1, uint32_t v2, uint32_t v3, uint32_t v4,
                                     uint32_t v5, uint32_t v6, uint32_t v7) __attribute__((always_inline)) -> uint32_t {
                    uint32_t r = v7;
                    if (l == 6) r = v6;
                    asm("" : "+v"(r));
                    if (l == 5) r = v5;
                    if (l == 4) r = v4;
                    asm("" : "+v"(r));
                    if (l == 3) r = v3;
                    if (l == 2) r = v2;
                    asm("" : "+v"(r));
                    if (l == 1) r = v1;
                    return r;
                };
                const uint32_t e0 = lds.ch_extra[0][tid];
                const uint32_t e1 = lds.ch_extra[1][tid];
                lds.chaves[0][0 * VIAS + tid] = sel7(lote, e0,   s0_6, s0_9,  s0_12, s0_15, s0_18, s0_21);
                lds.chaves[0][1 * VIAS + tid] = sel7(lote, s1_3, s1_6, s1_9,  s1_12, s1_15, s1_18, s1_21);
                lds.chaves[0][2 * VIAS + tid] = sel7(lote, s2_3, s2_6, s2_9,  s2_12, s2_15, s2_18, s2_21);
                lds.chaves[0][3 * VIAS + tid] = sel7(lote, s3_3, s3_6, s3_9,  s3_12, s3_15, s3_18, s3_21);
                lds.chaves[1][0 * VIAS + tid] = sel7(lote, e1,   s0_7, s0_10, s0_13, s0_16, s0_19, s0_22);
                lds.chaves[1][1 * VIAS + tid] = sel7(lote, s1_4, s1_7, s1_10, s1_13, s1_16, s1_19, s1_22);
                lds.chaves[1][2 * VIAS + tid] = sel7(lote, s2_4, s2_7, s2_10, s2_13, s2_16, s2_19, s2_22);
                lds.chaves[1][3 * VIAS + tid] = sel7(lote, s3_4, s3_7, s3_10, s3_13, s3_16, s3_19, s3_22);
                lds.chaves[2][0 * VIAS + tid] = sel7(lote, s0_5, s0_8, s0_11, s0_14, s0_17, s0_20, s0_23);
                lds.chaves[2][1 * VIAS + tid] = sel7(lote, s1_5, s1_8, s1_11, s1_14, s1_17, s1_20, s1_23);
                lds.chaves[2][2 * VIAS + tid] = sel7(lote, s2_5, s2_8, s2_11, s2_14, s2_17, s2_20, s2_23);
                lds.chaves[2][3 * VIAS + tid] = sel7(lote, s3_5, s3_8, s3_11, s3_14, s3_17, s3_20, s3_23);
            }
            __syncthreads();
            publicar_lote_equipe(lote * 3 + equipe);
        }
    }
}

/** @llmdoc Banco escalar de 16 chaves de escore por quadra de consultas (`8` etapas × `2` chaves/via, `0` scratch). */
struct BancoChavesWMMA16 {
    uint32_t k0, k1, k2, k3, k4, k5, k6, k7, k8, k9, k10, k11, k12, k13, k14, k15;
};

/**
 * Lê `uint4` (`8` BF16) de uma lane arbitrária da wave32 por `ds_bpermute` para alimentar o operando `A` do WMMA.
 * @param indice_bytes `lane_origem << 2`
 * @param v vetor `v4u` da própria lane
 * @return uint4 vetor `8` BF16 vindo de `lane_origem`
 * @throws Nenhuma.
 */
__device__ __forceinline__ uint4 buscar_lane_wmma_QSA(int indice_bytes, f3_qsahc::v4u v) noexcept {
    return make_uint4(
        uint32_t(__builtin_amdgcn_ds_bpermute(indice_bytes, int(v.x))),
        uint32_t(__builtin_amdgcn_ds_bpermute(indice_bytes, int(v.y))),
        uint32_t(__builtin_amdgcn_ds_bpermute(indice_bytes, int(v.z))),
        uint32_t(__builtin_amdgcn_ds_bpermute(indice_bytes, int(v.w))));
}

/**
 * Pontua `16` grupos comprimidos de uma onda contra todas as `16` linhas de consulta do CTA via WMMA BF16 (`16x16x16`),
 * somando `ReLU` nas 4 cabeças por DPP (`trocar_xor<1>` + `trocar_xor<2>`) e retendo `2` chaves por quadra `qb`.
 * @param ptr_g endereço global do grupo `g_onda + linha`
 * @param g_valido verdadeiro se `g_onda + linha < n_lad_cta_max`
 * @param linha `lane & 15`
 * @param metade `lane >> 4` (`0` ou `1`)
 * @param h_lane `linha & 3` (`0..3`)
 * @param iq_wmma consultas `[16 * 4][136]` BF16 na LDS
 * @param out_q0_0..out_q3_1 chaves calculadas para os grupos `4*h_lane + metade` e `4*h_lane + 2 + metade` nas 4 quadras
 * @return void
 * @throws Nenhuma.
 */
__device__ __forceinline__ void pontuar_etapa_wmma_QSA(
    PtrU4GlobalQSA ptr_g, bool g_valido, int linha, int metade, int h_lane,
    const uint16_t (&iq_wmma)[LINHAS_CTA_WMMA_QSA * f3_qsahc::CAB_IDX][PASSO_IQ_WMMA_QSA],
    uint32_t& out_q0_0, uint32_t& out_q0_1,
    uint32_t& out_q1_0, uint32_t& out_q1_1,
    uint32_t& out_q2_0, uint32_t& out_q2_1,
    uint32_t& out_q3_0, uint32_t& out_q3_1) noexcept {
    const int idx_prim = linha << 2;
    const int idx_seg  = (16 + linha) << 2;
    f3_qsahc::v8f acc0 = {}, acc1 = {}, acc2 = {}, acc3 = {};
    const auto passo_dc = [&](int dc, f3_qsahc::v4u k_dc) {
        __builtin_amdgcn_sched_barrier(0);
        union { uint4 u[2]; f3_qsahc::v16s v; } a, b0, b1;
        a.u[0] = buscar_lane_wmma_QSA(idx_prim, k_dc);
        a.u[1] = buscar_lane_wmma_QSA(idx_seg,  k_dc);
        const uint4* const q0 = reinterpret_cast<const uint4*>(&iq_wmma[0  + linha][dc * 16]);
        const uint4* const q1 = reinterpret_cast<const uint4*>(&iq_wmma[16 + linha][dc * 16]);
        const uint4* const q2 = reinterpret_cast<const uint4*>(&iq_wmma[32 + linha][dc * 16]);
        const uint4* const q3 = reinterpret_cast<const uint4*>(&iq_wmma[48 + linha][dc * 16]);
        b0.u[0] = q0[0]; b0.u[1] = q0[1];
        b1.u[0] = q1[0]; b1.u[1] = q1[1];
        __builtin_amdgcn_sched_barrier(0);
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a.v, b0.v, acc0);
        b0.u[0] = q2[0]; b0.u[1] = q2[1];
        __builtin_amdgcn_sched_barrier(0);
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a.v, b1.v, acc1);
        b1.u[0] = q3[0]; b1.u[1] = q3[1];
        __builtin_amdgcn_sched_barrier(0);
        acc2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a.v, b0.v, acc2);
        acc3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a.v, b1.v, acc3);
    };
    {
        f3_qsahc::v4u k0 = {0u, 0u, 0u, 0u}, k1 = k0, k2 = k0, k3 = k0;
        if (g_valido) {
            k0 = ptr_g[0 + metade]; k1 = ptr_g[2 + metade];
            k2 = ptr_g[4 + metade]; k3 = ptr_g[6 + metade];
        }
        passo_dc(0, k0); passo_dc(1, k1); passo_dc(2, k2); passo_dc(3, k3);
    }
    {
        f3_qsahc::v4u k4 = {0u, 0u, 0u, 0u}, k5 = k4, k6 = k4, k7 = k4;
        if (g_valido) {
            k4 = ptr_g[8  + metade]; k5 = ptr_g[10 + metade];
            k6 = ptr_g[12 + metade]; k7 = ptr_g[14 + metade];
        }
        passo_dc(4, k4); passo_dc(5, k5); passo_dc(6, k6); passo_dc(7, k7);
    }
    __builtin_amdgcn_sched_barrier(0);

    const auto somar_relu4 = [](float v) __attribute__((always_inline)) -> float {
        float r = fmaxf(v, 0.0f);
        r += f3_qsahc::trocar_xor<1>(r);
        r += f3_qsahc::trocar_xor<2>(r);
        return r;
    };
    const auto reduzir_qb = [&](const f3_qsahc::v8f& acc, uint32_t& out0, uint32_t& out1) {
        const float r00 = somar_relu4(acc[0]), r01 = somar_relu4(acc[1]);
        const float r10 = somar_relu4(acc[2]), r11 = somar_relu4(acc[3]);
        const float r20 = somar_relu4(acc[4]), r21 = somar_relu4(acc[5]);
        const float r30 = somar_relu4(acc[6]), r31 = somar_relu4(acc[7]);
        float par0 = (h_lane == 0) ? r00 : r10;
        float par1 = (h_lane == 0) ? r01 : r11;
        asm("" : "+v"(par0), "+v"(par1));
        if (h_lane == 2) { par0 = r20; par1 = r21; }
        if (h_lane == 3) { par0 = r30; par1 = r31; }
        out0 = f3_qsahc::chave_escore(par0);
        out1 = f3_qsahc::chave_escore(par1);
    };
    reduzir_qb(acc0, out_q0_0, out_q0_1);
    reduzir_qb(acc1, out_q1_0, out_q1_1);
    reduzir_qb(acc2, out_q2_0, out_q2_1);
    reduzir_qb(acc3, out_q3_0, out_q3_1);
}

/**
 * Grava as 16 chaves de uma quadra `qb` de uma via nos respectivos slots `[0..2047]` do buffer `lds.chaves[eq]`.
 * @param dst linha `lds.chaves[eq]` de `2.048` entradas
 * @param base_lane `onda * 16 + 4 * h_lane + metade`
 * @param b banco escalar de 16 chaves da quadra `qb`
 * @return void
 * @throws Nenhuma.
 */
__device__ __forceinline__ void despejar_banco_wmma_QSA(
    uint32_t (&dst)[GRUPOS_LADRILHO_FUSAO_QSA], int base_lane, const BancoChavesWMMA16& b) noexcept {
    dst[0 * 256 + base_lane]     = b.k0;  dst[0 * 256 + base_lane + 2] = b.k1;
    dst[1 * 256 + base_lane]     = b.k2;  dst[1 * 256 + base_lane + 2] = b.k3;
    dst[2 * 256 + base_lane]     = b.k4;  dst[2 * 256 + base_lane + 2] = b.k5;
    dst[3 * 256 + base_lane]     = b.k6;  dst[3 * 256 + base_lane + 2] = b.k7;
    dst[4 * 256 + base_lane]     = b.k8;  dst[4 * 256 + base_lane + 2] = b.k9;
    dst[5 * 256 + base_lane]     = b.k10; dst[5 * 256 + base_lane + 2] = b.k11;
    dst[6 * 256 + base_lane]     = b.k12; dst[6 * 256 + base_lane + 2] = b.k13;
    dst[7 * 256 + base_lane]     = b.k14; dst[7 * 256 + base_lane + 2] = b.k15;
}

/**
 * Indexador QSA WMMA BF16 (ativo automaticamente para `grupos_contrato > 16.384` ou com `NAPKIN_QSA_INDEXER_WMMA=1`):
 * pontua `16` linhas × `2.048` grupos com `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32` e seleciona os `512` melhores
 * grupos por ladrilho na LDS com as mesmas 3 equipes paralelas (`0 B/lane` scratch e `0` spill em `gfx1150/1151/1152`).
 * @param p parâmetros do indexador da janela
 * @param linhas total de linhas M da janela
 * @return void
 * @throws Nenhuma.
 */
static __global__ __launch_bounds__(32 * ONDAS_SELECAO_QSA)
#if defined(__gfx1151__)
    __attribute__((amdgpu_waves_per_eu(8, 8)))
#else
    __attribute__((amdgpu_waves_per_eu(5, 5)))
#endif
    void pontuar_selecionar_ladrilho_wmma_QSA_prefill(
    const f3_qsahc::ParamIndexador p, const uint32_t linhas) {
    using namespace f3_qsahc;
    constexpr int LINHAS_CTA = int(LINHAS_CTA_WMMA_QSA);
    constexpr int VIAS = 32 * ONDAS_SELECAO_QSA;
    __shared__ alignas(16) AreaLDSFusaoQSA lds;

    const int tid = int(threadIdx.x);
    const int onda = tid >> 5;
    const int lane = tid & 31;
    const int linha = lane & 15;
    const int metade = lane >> 4;
    const int qr = linha >> 2;
    const int h_lane = linha & 3;

    const uint32_t blocos_linhas = (linhas + uint32_t(LINHAS_CTA) - 1u) / uint32_t(LINHAS_CTA);
    const int primeira_unica = int(blocos_linhas - 1u - blockIdx.x) * LINHAS_CTA;
    const int limite_unica = min(int(linhas), primeira_unica + LINHAS_CTA);
    const int base_iq = max(0, min(primeira_unica, int(linhas) - LINHAS_CTA));
    const int inicio_ladrilho = int(blockIdx.y) * int(GRUPOS_LADRILHO_FUSAO_QSA);
    const bool unico_ladrilho_janela = (p.grupos_max <= int(GRUPOS_LADRILHO_FUSAO_QSA));

    if (blockIdx.y == 0u) {
        for (int m_r = primeira_unica + onda; m_r < limite_unica; m_r += ONDAS_SELECAO_QSA) {
            const int tam_r = p.comprimentos[m_r] + 1;
            const int grp_r = tam_r / COMPRESSAO;
            if (grp_r <= GRUPOS_ORCAMENTO) {
                int* const ids_r = p.ids + size_t(m_r) * TOKENS_MAX;
                for (int i = lane; i < tam_r; i += 32) ids_r[i] = i;
                if (lane == 0) p.contagem[m_r] = tam_r;
            }
        }
    }

    if (tid < 32) {
        int n_lad = 0;
        if (tid < LINHAS_CTA) {
            const int m_r = base_iq + tid;
            if (m_r >= primeira_unica && m_r < limite_unica) {
                const int grp_r = (p.comprimentos[m_r] + 1) / COMPRESSAO;
                if (grp_r > GRUPOS_ORCAMENTO && inicio_ladrilho < grp_r) {
                    n_lad = min(int(GRUPOS_LADRILHO_FUSAO_QSA), grp_r - inicio_ladrilho);
                }
            }
        }
        if (tid < 24) lds.meta_n_lad[tid] = n_lad;
        int mx = n_lad;
#pragma unroll
        for (int d = 16; d >= 1; d >>= 1) mx = max(mx, __shfl_xor(mx, d, 32));
        if (tid == 0) lds.meta_n_lad[24] = mx;
    }
    __syncthreads();

    const int n_lad_cta_max = lds.meta_n_lad[24];
    if (n_lad_cta_max <= 0) return;

    // Converte as 16 linhas × 4 cabeças × 128 dims de IQ (FP32 -> BF16 RNE) para `lds.iq_wmma[64][136]`.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx4 = tid + i * VIAS;
        const int rh = idx4 >> 5;
        const int d4 = (idx4 & 31) << 2;
        const int m_r = base_iq + (rh >> 2);
        uint2 pac = make_uint2(0u, 0u);
        if (m_r < int(linhas)) {
            const float* const src = p.iq + (size_t(m_r) * CAB_IDX + (rh & 3)) * DIM_IDX + d4;
            const uint32_t b0 = f32_para_bf16(src[0]);
            const uint32_t b1 = f32_para_bf16(src[1]);
            const uint32_t b2 = f32_para_bf16(src[2]);
            const uint32_t b3 = f32_para_bf16(src[3]);
            pac = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
        }
        *reinterpret_cast<uint2*>(&lds.iq_wmma[rh][d4]) = pac;
    }
    __syncthreads();

    const PtrU4GlobalQSA base_comp_global = (PtrU4GlobalQSA)(p.cache_comp);
    BancoChavesWMMA16 b_q0{}, b_q1{}, b_q2{}, b_q3{};

#pragma nounroll
    for (int etapa = 0; etapa < 8; ++etapa) {
        const int g_local = etapa * 256 + onda * 16 + linha;
        const bool g_valido = (g_local < n_lad_cta_max);
        const PtrU4GlobalQSA ptr_g = g_valido
            ? (PtrU4GlobalQSA)(enderecar_chave_comprimida(p.tabela, p.cache_comp, inicio_ladrilho + g_local))
            : base_comp_global;
        uint32_t q0_0, q0_1, q1_0, q1_1, q2_0, q2_1, q3_0, q3_1;
        pontuar_etapa_wmma_QSA(ptr_g, g_valido, linha, metade, h_lane, lds.iq_wmma,
                               q0_0, q0_1, q1_0, q1_1, q2_0, q2_1, q3_0, q3_1);
        if (etapa == 0) { b_q0.k0  = q0_0; b_q0.k1  = q0_1; b_q1.k0  = q1_0; b_q1.k1  = q1_1; b_q2.k0  = q2_0; b_q2.k1  = q2_1; b_q3.k0  = q3_0; b_q3.k1  = q3_1; }
        if (etapa == 1) { b_q0.k2  = q0_0; b_q0.k3  = q0_1; b_q1.k2  = q1_0; b_q1.k3  = q1_1; b_q2.k2  = q2_0; b_q2.k3  = q2_1; b_q3.k2  = q3_0; b_q3.k3  = q3_1; }
        if (etapa == 2) { b_q0.k4  = q0_0; b_q0.k5  = q0_1; b_q1.k4  = q1_0; b_q1.k5  = q1_1; b_q2.k4  = q2_0; b_q2.k5  = q2_1; b_q3.k4  = q3_0; b_q3.k5  = q3_1; }
        if (etapa == 3) { b_q0.k6  = q0_0; b_q0.k7  = q0_1; b_q1.k6  = q1_0; b_q1.k7  = q1_1; b_q2.k6  = q2_0; b_q2.k7  = q2_1; b_q3.k6  = q3_0; b_q3.k7  = q3_1; }
        if (etapa == 4) { b_q0.k8  = q0_0; b_q0.k9  = q0_1; b_q1.k8  = q1_0; b_q1.k9  = q1_1; b_q2.k8  = q2_0; b_q2.k9  = q2_1; b_q3.k8  = q3_0; b_q3.k9  = q3_1; }
        if (etapa == 5) { b_q0.k10 = q0_0; b_q0.k11 = q0_1; b_q1.k10 = q1_0; b_q1.k11 = q1_1; b_q2.k10 = q2_0; b_q2.k11 = q2_1; b_q3.k10 = q3_0; b_q3.k11 = q3_1; }
        if (etapa == 6) { b_q0.k12 = q0_0; b_q0.k13 = q0_1; b_q1.k12 = q1_0; b_q1.k13 = q1_1; b_q2.k12 = q2_0; b_q2.k13 = q2_1; b_q3.k12 = q3_0; b_q3.k13 = q3_1; }
        if (etapa == 7) { b_q0.k14 = q0_0; b_q0.k15 = q0_1; b_q1.k14 = q1_0; b_q1.k15 = q1_1; b_q2.k14 = q2_0; b_q2.k15 = q2_1; b_q3.k14 = q3_0; b_q3.k15 = q3_1; }
    }

    const bool equipe_valida = (tid < EQUIPES_RADIX_FUSAO_QSA * VIAS_POR_EQUIPE_RADIX_QSA);
    const int equipe = equipe_valida ? (tid / VIAS_POR_EQUIPE_RADIX_QSA) : 0;
    const int tid_eq = equipe_valida ? (tid - equipe * VIAS_POR_EQUIPE_RADIX_QSA) : 0;
    const size_t passo_banco = passo_candidatos_linha_QSA(uint32_t(p.grupos_max));
    const size_t desl_lad = size_t(blockIdx.y) * size_t(PALAVRAS_CANDIDATOS_LADRILHO);
    const int base_lane = onda * 16 + 4 * h_lane + metade;

    const auto publicar_lote_equipe = [&](int r_meu) {
        const int n_eq = (equipe_valida && r_meu < LINHAS_CTA) ? lds.meta_n_lad[r_meu] : 0;
        const int m_eq = base_iq + r_meu;
        if (unico_ladrilho_janela) {
            int* const ids_eq = (n_eq > 0) ? (p.ids + size_t(m_eq) * TOKENS_MAX) : nullptr;
            selecionar_lote_equipes_QSA(
                lds.chaves[equipe], n_eq, equipe_valida, equipe, tid_eq, lds.radix[equipe], lds.meta_n_lad[25],
                [&](int, int destino, int idx_local) {
                    const int grupo_esc = inicio_ladrilho + idx_local;
#pragma unroll
                    for (int j = 0; j < COMPRESSAO; ++j) {
                        ids_eq[destino * COMPRESSAO + j] = grupo_esc * COMPRESSAO + j;
                    }
                });
            if (n_eq > 0) {
                const int tam_eq = p.comprimentos[m_eq] + 1;
                const int grp_eq = tam_eq / COMPRESSAO;
                const int cauda_eq = tam_eq - grp_eq * COMPRESSAO;
                if (tid_eq < cauda_eq) {
                    ids_eq[GRUPOS_ORCAMENTO * COMPRESSAO + tid_eq] = grp_eq * COMPRESSAO + tid_eq;
                }
                if (tid_eq == 0) {
                    p.contagem[m_eq] = GRUPOS_ORCAMENTO * COMPRESSAO + cauda_eq;
                }
            }
        } else {
            uint32_t* const area_lad = (n_eq > 0)
                ? (reinterpret_cast<uint32_t*>(p.escores) + size_t(m_eq) * passo_banco + desl_lad)
                : nullptr;
            selecionar_lote_equipes_QSA(
                lds.chaves[equipe], n_eq, equipe_valida, equipe, tid_eq, lds.radix[equipe], lds.meta_n_lad[25],
                [&](int, int destino, int idx_local) {
                    area_lad[destino] = lds.chaves[equipe][idx_local];
                    area_lad[CANDIDATOS_LADRILHO + destino] = uint32_t(inicio_ladrilho + idx_local);
                });
        }
    };

#pragma nounroll
    for (int lote = 0; lote < 6; ++lote) {
        __syncthreads();
        const int r0 = lote * 3 + 0;
        const int r1 = lote * 3 + 1;
        const int r2 = lote * 3 + 2;
        const auto sel_banco = [&](int qb) __attribute__((always_inline)) -> BancoChavesWMMA16 {
            BancoChavesWMMA16 r = (qb == 0) ? b_q0 : b_q1;
            asm("" : "+v"(r.k0));
            if (qb == 2) r = b_q2;
            if (qb == 3) r = b_q3;
            return r;
        };
        if (r0 < LINHAS_CTA && qr == (r0 & 3)) despejar_banco_wmma_QSA(lds.chaves[0], base_lane, sel_banco(r0 >> 2));
        if (r1 < LINHAS_CTA && qr == (r1 & 3)) despejar_banco_wmma_QSA(lds.chaves[1], base_lane, sel_banco(r1 >> 2));
        if (r2 < LINHAS_CTA && qr == (r2 & 3)) despejar_banco_wmma_QSA(lds.chaves[2], base_lane, sel_banco(r2 >> 2));
        __syncthreads();
        publicar_lote_equipe(lote * 3 + equipe);
    }
}

/** @llmdoc Área em LDS (`29.060 B <= 32 KiB`, `2` CTAs/WGP = `8` ondas/SIMD no `gfx1151`) do indexador WMMA 4-fatias. */
struct AreaLDS4FatiasWMMAQSA {
    union {
        uint32_t chaves[EQUIPES_RADIX_FUSAO_QSA][GRUPOS_LADRILHO_FUSAO_QSA];
        uint16_t iq_wmma[LINHAS_CTA_WMMA_QSA * f3_qsahc::CAB_IDX][PASSO_IQ_WMMA_QSA];
    };
    uint32_t limiar_min[LINHAS_CTA_WMMA_QSA];
    int n_surv[LINHAS_CTA_WMMA_QSA];
    int meta[28];
    EstadoEquipeRadixQSA radix[EQUIPES_RADIX_FUSAO_QSA];
};
static_assert(sizeof(AreaLDS4FatiasWMMAQSA) <= 32768u,
              "AreaLDS4FatiasWMMAQSA must stay <= 32 KiB for 2 CTAs/WGP on gfx1151");

/**
 * Seleciona nas `3` equipes paralelas de `5` ondas (`160` threads) os `512` melhores itens de `chaves_eq[0..n_eq-1]`,
 * preservando ordem crescente de índice em empates e entregando também a chave mínima selecionada (`destino == -1`)
 * para atualizar o limiar `O(1)` da fatia sem varredura extra.
 * @tparam Publicar chamável `void(int eq, int destino, int idx_origem, uint32_t chave)` (`destino == -1` reporta mínimo por onda)
 * @param chaves_eq vetor de chaves na LDS da equipe
 * @param n_eq quantidade de itens válidos (`0..2048`)
 * @param equipe_valida verdadeiro para `tid < 480`
 * @param eq índice da equipe (`0..2`)
 * @param tid_eq índice da thread na equipe (`0..159`)
 * @param est estado radix da equipe na LDS
 * @param lds_qualquer flag compartilhada na LDS indicando se ao menos uma equipe tem `n_eq > 512`
 * @param publicar escritor de campeões e do mínimo por onda
 * @return void
 * @throws Nenhuma.
 */
template <class Publicar>
__device__ __forceinline__ void selecionar_equipe5_com_min_QSA(
    const uint32_t* chaves_eq, int n_eq, bool equipe_valida, int eq, int tid_eq,
    EstadoEquipeRadixQSA& est, int& lds_qualquer, Publicar publicar) noexcept {
    constexpr int VIAS_EQ = VIAS_POR_EQUIPE_RADIX_QSA;
    const bool ativa = equipe_valida && (n_eq > 0);
    const bool trabalha = equipe_valida && (n_eq > CANDIDATOS_LADRILHO);
    // Barreira opaca sem custo evita que o LICM eleve `(255 - 8*lane - j) << desloc` para antes do laço WMMA (`0` spill).
    int tid_opaco = tid_eq;
    asm("" : "+v"(tid_opaco));
    const int lane = tid_opaco & 31;

    if (tid_eq == 0 && equipe_valida) {
        est.prefixo = 0u;
        est.mascara = 0u;
        est.restante = CANDIDATOS_LADRILHO;
        est.restante_novo = 0;
        est.qtd_balde = trabalha ? n_eq : 0;
        est.n_front = 0;
    }
    if (tid_eq == 0 && eq == 0 && equipe_valida) lds_qualquer = 0;
    __syncthreads();

    if (ativa && !trabalha) {
        uint32_t min_via = 0xFFFFFFFFu;
        for (int i = tid_eq; i < n_eq; i += VIAS_EQ) {
            const uint32_t ch = chaves_eq[i];
            publicar(eq, i, i, ch);
            min_via = min(min_via, ch);
        }
#pragma unroll
        for (int d = 16; d >= 1; d >>= 1) min_via = min(min_via, __shfl_xor(min_via, d, 32));
        if (lane == 0 && n_eq == CANDIDATOS_LADRILHO && min_via != 0xFFFFFFFFu) {
            publicar(eq, -1, -1, min_via);
        }
    }
    if (trabalha && tid_eq == 0) atomicOr(&lds_qualquer, 1);
    __syncthreads();
    if (lds_qualquer == 0) return;

    for (int desloc = 24; desloc >= 16; desloc -= 8) {
        const bool precisa = trabalha && (est.qtd_balde > est.restante);
        if (precisa) {
            for (int b = tid_eq; b < 256; b += VIAS_EQ) est.hist[b] = 0;
        }
        __syncthreads();
        if (precisa) {
            const uint32_t pref = est.prefixo, masc = est.mascara;
            if (desloc == 24) {
                for (int base_i = (tid_eq & ~31); base_i < n_eq; base_i += VIAS_EQ) {
                    const int i = base_i + lane;
                    const bool dentro = (i < n_eq);
                    const uint32_t c = dentro ? chaves_eq[i] : 0u;
                    uint32_t ativos = __builtin_amdgcn_ballot_w32(dentro && ((c & masc) == pref));
                    const uint32_t balde = (c >> 24) & 255u;
                    while (ativos != 0u) {
                        const int lider = __ffs(int(ativos)) - 1;
                        const uint32_t alvo = uint32_t(__builtin_amdgcn_readlane(int(balde), lider));
                        const uint32_t iguais_b = __builtin_amdgcn_ballot_w32(balde == alvo) & ativos;
                        if (lane == lider) atomicAdd(&est.hist[alvo], __popc(iguais_b));
                        ativos &= ~iguais_b;
                    }
                }
            } else {
                for (int i = tid_eq; i < n_eq; i += VIAS_EQ) {
                    const uint32_t c = chaves_eq[i];
                    if ((c & masc) == pref) atomicAdd(&est.hist[(c >> 16) & 255u], 1);
                }
            }
        }
        __syncthreads();
        if (precisa && tid_eq < 32) fechar_passada_equipe5_QSA(desloc, lane, est);
        __syncthreads();
    }

    const bool pend16 = trabalha && (est.qtd_balde > est.restante);
    const bool usa_front = pend16 && (est.qtd_balde <= CAPACIDADE_FRONTEIRA_EQUIPE_QSA);
    if (usa_front) {
        if (tid_eq == 0) est.restante_novo = est.restante;
        const uint32_t pref16 = est.prefixo, masc16 = est.mascara;
        for (int i = tid_eq; i < n_eq; i += VIAS_EQ) {
            const uint32_t c = chaves_eq[i];
            if ((c & masc16) == pref16) {
                const int slot = atomicAdd(&est.n_front, 1);
                if (slot < CAPACIDADE_FRONTEIRA_EQUIPE_QSA) est.chave_front[slot] = c;
            }
        }
    }
    __syncthreads();
    if (usa_front) {
        const int nf = est.n_front, k_alvo = est.restante;
        if (tid_eq < nf) {
            const uint32_t meu = est.chave_front[tid_eq];
            int maiores_f = 0, iguais_antes_f = 0;
            for (int j = 0; j < nf; ++j) {
                const uint32_t cj = est.chave_front[j];
                maiores_f += (cj > meu);
                if (j < tid_eq) iguais_antes_f += (cj == meu);
            }
            if (maiores_f + iguais_antes_f == k_alvo - 1) {
                est.prefixo = meu;
                est.mascara = 0xFFFFFFFFu;
                est.restante_novo = k_alvo - maiores_f;
            }
        }
    }
    __syncthreads();

    for (int desloc = 8; desloc >= 0; desloc -= 8) {
        const bool precisa = pend16 && !usa_front && (est.qtd_balde > est.restante);
        if (precisa) {
            for (int b = tid_eq; b < 256; b += VIAS_EQ) est.hist[b] = 0;
        }
        __syncthreads();
        if (precisa) {
            const uint32_t pref = est.prefixo, masc = est.mascara;
            for (int base_i = (tid_eq & ~31); base_i < n_eq; base_i += VIAS_EQ) {
                const int i = base_i + lane;
                const bool dentro = (i < n_eq);
                const uint32_t c = dentro ? chaves_eq[i] : 0u;
                uint32_t ativos = __builtin_amdgcn_ballot_w32(dentro && ((c & masc) == pref));
                const uint32_t balde = (c >> desloc) & 255u;
                while (ativos != 0u) {
                    const int lider = __ffs(int(ativos)) - 1;
                    const uint32_t alvo = uint32_t(__builtin_amdgcn_readlane(int(balde), lider));
                    const uint32_t iguais_b = __builtin_amdgcn_ballot_w32(balde == alvo) & ativos;
                    if (lane == lider) atomicAdd(&est.hist[alvo], __popc(iguais_b));
                    ativos &= ~iguais_b;
                }
            }
        }
        __syncthreads();
        if (precisa && tid_eq < 32) fechar_passada_equipe5_QSA(desloc, lane, est);
        __syncthreads();
    }

    int ini = 0, fim = 0, iguais = 0, maiores = 0, tomar = 0;
    uint32_t limiar = 0u, masc_final = 0u;
    if (trabalha) {
        limiar = est.prefixo;
        masc_final = est.mascara;
        tomar = usa_front ? est.restante_novo : est.restante;
        const int por_via = (n_eq + VIAS_EQ - 1) / VIAS_EQ;
        ini = min(n_eq, tid_eq * por_via);
        fim = min(n_eq, ini + por_via);
        for (int i = ini; i < fim; ++i) {
            const uint32_t cm = chaves_eq[i] & masc_final;
            iguais += (cm == limiar);
            maiores += (cm > limiar);
        }
    }
    const int exc_pac = prefixo_equipe5_QSA(trabalha ? ((maiores << 15) | iguais) : 0, tid_eq, trabalha, est.trabalho);
    if (trabalha) {
        int rank = exc_pac & 0x7FFFu;
        int destino = (exc_pac >> 15) + min(rank, tomar);
        uint32_t min_via = 0xFFFFFFFFu;
        for (int i = ini; i < fim; ++i) {
            const uint32_t ch = chaves_eq[i];
            const uint32_t cm = ch & masc_final;
            if (cm > limiar || (cm == limiar && rank++ < tomar)) {
                publicar(eq, destino++, i, ch);
                min_via = min(min_via, ch);
            }
        }
#pragma unroll
        for (int d = 16; d >= 1; d >>= 1) min_via = min(min_via, __shfl_xor(min_via, d, 32));
        if (lane == 0 && min_via != 0xFFFFFFFFu) publicar(eq, -1, -1, min_via);
    }
    __syncthreads();
}

/**
 * Indexador QSA WMMA BF16 em `4` fatias streaming paralelas (`grupos_contrato > 16.384`, `janela = 2.048` sem fatiar até `1M`):
 * varre todos os sub-ladrilhos de `2.048` grupos da fatia `blockIdx.y` com `8` etapas WMMA sem barreiras internas,
 * filtra sobreviventes `> limiar_min` em `O(1)` num acumulador de `680` vagas dentro dos `64 MiB` existentes de `p.escores`
 * e só aciona o radix de `5` ondas quando `n_surv > 512`, mantendo `175` VGPRs, `0 B/lane` scratch e `0` spill em
 * `gfx1150`, `gfx1151` e `gfx1152`.
 * @param p parâmetros do indexador da janela
 * @param linhas linhas M da janela (até `2.048` sem fatiar)
 * @param grupos_por_fatia grupos atribuídos a cada uma das `4` fatias (`<= 65.536`)
 * @return void
 * @throws Nenhuma.
 */
static __global__ __launch_bounds__(32 * ONDAS_SELECAO_QSA)
#if defined(__gfx1151__)
    __attribute__((amdgpu_waves_per_eu(8, 8)))
#else
    __attribute__((amdgpu_waves_per_eu(5, 5)))
#endif
void pontuar_selecionar_4fatias_wmma_QSA_prefill(
    const f3_qsahc::ParamIndexador p, const uint32_t linhas, const uint32_t grupos_por_fatia) {
    using namespace f3_qsahc;
    constexpr int LINHAS_CTA = int(LINHAS_CTA_WMMA_QSA);
    constexpr int VIAS = 32 * ONDAS_SELECAO_QSA;
    __shared__ alignas(16) AreaLDS4FatiasWMMAQSA lds;

    const int tid = int(threadIdx.x);
    const uint32_t blocos_linhas = (linhas + uint32_t(LINHAS_CTA) - 1u) / uint32_t(LINHAS_CTA);
    const int primeira_unica = int(blocos_linhas - 1u - blockIdx.x) * LINHAS_CTA;
    const int limite_unica = min(int(linhas), primeira_unica + LINHAS_CTA);
    const int base_iq = __builtin_amdgcn_readfirstlane(max(0, min(primeira_unica, int(linhas) - LINHAS_CTA)));
    const uint32_t fatia_y = __builtin_amdgcn_readfirstlane(blockIdx.y);
    const int inicio_fatia = __builtin_amdgcn_readfirstlane(int(fatia_y * grupos_por_fatia));

    if (fatia_y == 0u) {
        const int onda = tid >> 5;
        const int lane = tid & 31;
        for (int m_r = primeira_unica + onda; m_r < limite_unica; m_r += ONDAS_SELECAO_QSA) {
            const int tam_r = p.comprimentos[m_r] + 1;
            const int grp_r = tam_r / COMPRESSAO;
            if (grp_r <= GRUPOS_ORCAMENTO) {
                int* const ids_r = p.ids + size_t(m_r) * TOKENS_MAX;
                for (int i = lane; i < tam_r; i += 32) ids_r[i] = i;
                if (lane == 0) p.contagem[m_r] = tam_r;
            }
        }
    }

    if (tid < 32) {
        int n_fat = 0;
        if (tid < LINHAS_CTA) {
            const int m_r = base_iq + tid;
            if (m_r >= primeira_unica && m_r < limite_unica) {
                const int grp_r = (p.comprimentos[m_r] + 1) / COMPRESSAO;
                if (grp_r > GRUPOS_ORCAMENTO) {
                    if (inicio_fatia < grp_r) {
                        n_fat = min(int(grupos_por_fatia), grp_r - inicio_fatia);
                    }
                    uint32_t* const reg_r = reinterpret_cast<uint32_t*>(p.escores)
                        + (size_t(m_r) * FATIAS_STREAM_WMMA_QSA + size_t(fatia_y)) * PALAVRAS_REG_FATIA_QSA;
                    reg_r[2047] = uint32_t(min(CANDIDATOS_LADRILHO, n_fat));
                }
            }
            lds.meta[tid] = n_fat;
            lds.limiar_min[tid] = 0xFFFFFFFFu;
            lds.n_surv[tid] = 0;
        }
        const uint32_t masc_ativas = __builtin_amdgcn_ballot_w32(n_fat > 0) & 0xFFFFu;
        int mx = n_fat;
#pragma unroll
        for (int d = 16; d >= 1; d >>= 1) mx = max(mx, __shfl_xor(mx, d, 32));
        if (tid == 0) {
            lds.meta[16] = mx;
            lds.meta[17] = 0;
            lds.meta[18] = 0;
            lds.meta[19] = 0;
            lds.meta[20] = 0;
            lds.meta[21] = int(masc_ativas);
        }
    }
    __syncthreads();

    const int n_fat_max = __builtin_amdgcn_readfirstlane(lds.meta[16]);
    if (n_fat_max <= 0) return;

    const auto carregar_iq_lds = [&]() {
        const int t = int(threadIdx.x);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx4 = t + i * VIAS;
            const int rh = idx4 >> 5, d4 = (idx4 & 31) << 2;
            const int m_r = base_iq + (rh >> 2);
            uint2 pac = make_uint2(0u, 0u);
            if (m_r < int(linhas)) {
                const float* const src = p.iq + (size_t(m_r) * CAB_IDX + (rh & 3)) * DIM_IDX + d4;
                pac = make_uint2(f32_para_bf16(src[0]) | (f32_para_bf16(src[1]) << 16),
                                 f32_para_bf16(src[2]) | (f32_para_bf16(src[3]) << 16));
            }
            *reinterpret_cast<uint2*>(&lds.iq_wmma[rh][d4]) = pac;
        }
        __syncthreads();
    };

    const auto reg_linha = [&](int r) -> uint32_t* {
        return reinterpret_cast<uint32_t*>(p.escores)
            + (size_t(base_iq + r) * FATIAS_STREAM_WMMA_QSA + size_t(fatia_y)) * PALAVRAS_REG_FATIA_QSA;
    };

    const int n_sub = __builtin_amdgcn_readfirstlane(
        (n_fat_max + int(GRUPOS_LADRILHO_FUSAO_QSA) - 1) / int(GRUPOS_LADRILHO_FUSAO_QSA));

#pragma nounroll
    for (int sub_i = 0; sub_i <= n_sub; ++sub_i) {
        const int sub = __builtin_amdgcn_readfirstlane(sub_i);
        if (sub < n_sub) {
            carregar_iq_lds();
            const int g_sub_base = __builtin_amdgcn_readfirstlane(sub * int(GRUPOS_LADRILHO_FUSAO_QSA));
            uint32_t q0k0=0,q0k1=0,q0k2=0,q0k3=0,q0k4=0,q0k5=0,q0k6=0,q0k7=0,q0k8=0,q0k9=0,q0k10=0,q0k11=0,q0k12=0,q0k13=0,q0k14=0,q0k15=0;
            uint32_t q1k0=0,q1k1=0,q1k2=0,q1k3=0,q1k4=0,q1k5=0,q1k6=0,q1k7=0,q1k8=0,q1k9=0,q1k10=0,q1k11=0,q1k12=0,q1k13=0,q1k14=0,q1k15=0;
            uint32_t q2k0=0,q2k1=0,q2k2=0,q2k3=0,q2k4=0,q2k5=0,q2k6=0,q2k7=0,q2k8=0,q2k9=0,q2k10=0,q2k11=0,q2k12=0,q2k13=0,q2k14=0,q2k15=0;
            uint32_t q3k0=0,q3k1=0,q3k2=0,q3k3=0,q3k4=0,q3k5=0,q3k6=0,q3k7=0,q3k8=0,q3k9=0,q3k10=0,q3k11=0,q3k12=0,q3k13=0,q3k14=0,q3k15=0;

#pragma nounroll
            for (int etapa = 0; etapa < 8; ++etapa) {
                const int t_w = int(threadIdx.x);
                const int linha_w = t_w & 15;
                const int g_local = g_sub_base + etapa * 256 + ((t_w >> 5) << 4) + linha_w;
                const bool g_valido = (g_local < n_fat_max);
                const PtrU4GlobalQSA ptr_g = g_valido
                    ? (PtrU4GlobalQSA)(enderecar_chave_comprimida(p.tabela, p.cache_comp, inicio_fatia + g_local))
                    : (PtrU4GlobalQSA)(p.cache_comp);
                uint32_t q0_0, q0_1, q1_0, q1_1, q2_0, q2_1, q3_0, q3_1;
                pontuar_etapa_wmma_QSA(ptr_g, g_valido, linha_w, (t_w >> 4) & 1, linha_w & 3, lds.iq_wmma,
                                       q0_0, q0_1, q1_0, q1_1, q2_0, q2_1, q3_0, q3_1);
                if (etapa == 0) { q0k0  = q0_0; q0k1  = q0_1; q1k0  = q1_0; q1k1  = q1_1; q2k0  = q2_0; q2k1  = q2_1; q3k0  = q3_0; q3k1  = q3_1; }
                if (etapa == 1) { q0k2  = q0_0; q0k3  = q0_1; q1k2  = q1_0; q1k3  = q1_1; q2k2  = q2_0; q2k3  = q2_1; q3k2  = q3_0; q3k3  = q3_1; }
                if (etapa == 2) { q0k4  = q0_0; q0k5  = q0_1; q1k4  = q1_0; q1k5  = q1_1; q2k4  = q2_0; q2k5  = q2_1; q3k4  = q3_0; q3k5  = q3_1; }
                if (etapa == 3) { q0k6  = q0_0; q0k7  = q0_1; q1k6  = q1_0; q1k7  = q1_1; q2k6  = q2_0; q2k7  = q2_1; q3k6  = q3_0; q3k7  = q3_1; }
                if (etapa == 4) { q0k8  = q0_0; q0k9  = q0_1; q1k8  = q1_0; q1k9  = q1_1; q2k8  = q2_0; q2k9  = q2_1; q3k8  = q3_0; q3k9  = q3_1; }
                if (etapa == 5) { q0k10 = q0_0; q0k11 = q0_1; q1k10 = q1_0; q1k11 = q1_1; q2k10 = q2_0; q2k11 = q2_1; q3k10 = q3_0; q3k11 = q3_1; }
                if (etapa == 6) { q0k12 = q0_0; q0k13 = q0_1; q1k12 = q1_0; q1k13 = q1_1; q2k12 = q2_0; q2k13 = q2_1; q3k12 = q3_0; q3k13 = q3_1; }
                if (etapa == 7) { q0k14 = q0_0; q0k15 = q0_1; q1k14 = q1_0; q1k15 = q1_1; q2k14 = q2_0; q2k15 = q2_1; q3k14 = q3_0; q3k15 = q3_1; }
            }

            __builtin_amdgcn_sched_barrier(0);
            int t_s = int(threadIdx.x);
            asm("" : "+v"(t_s));
            const int lane = t_s & 31;
            const int linha = lane & 15;
            const int metade = lane >> 4;
            const int qr = linha >> 2;
            const int h_lane = linha & 3;
            const int base_lane = ((t_s >> 5) << 4) + 4 * h_lane + metade;

            const auto carregar_16 = [&](int qb,
                                         uint32_t& bk0,  uint32_t& bk1,  uint32_t& bk2,  uint32_t& bk3,
                                         uint32_t& bk4,  uint32_t& bk5,  uint32_t& bk6,  uint32_t& bk7,
                                         uint32_t& bk8,  uint32_t& bk9,  uint32_t& bk10, uint32_t& bk11,
                                         uint32_t& bk12, uint32_t& bk13, uint32_t& bk14, uint32_t& bk15) __attribute__((always_inline)) {
                bk0  = (qb == 0) ? q0k0  : q1k0;  bk1  = (qb == 0) ? q0k1  : q1k1;
                bk2  = (qb == 0) ? q0k2  : q1k2;  bk3  = (qb == 0) ? q0k3  : q1k3;
                bk4  = (qb == 0) ? q0k4  : q1k4;  bk5  = (qb == 0) ? q0k5  : q1k5;
                bk6  = (qb == 0) ? q0k6  : q1k6;  bk7  = (qb == 0) ? q0k7  : q1k7;
                bk8  = (qb == 0) ? q0k8  : q1k8;  bk9  = (qb == 0) ? q0k9  : q1k9;
                bk10 = (qb == 0) ? q0k10 : q1k10; bk11 = (qb == 0) ? q0k11 : q1k11;
                bk12 = (qb == 0) ? q0k12 : q1k12; bk13 = (qb == 0) ? q0k13 : q1k13;
                bk14 = (qb == 0) ? q0k14 : q1k14; bk15 = (qb == 0) ? q0k15 : q1k15;
                asm("" : "+v"(bk0));
                if (qb == 2) {
                    bk0 = q2k0; bk1 = q2k1; bk2 = q2k2; bk3 = q2k3; bk4 = q2k4; bk5 = q2k5; bk6 = q2k6; bk7 = q2k7;
                    bk8 = q2k8; bk9 = q2k9; bk10 = q2k10; bk11 = q2k11; bk12 = q2k12; bk13 = q2k13; bk14 = q2k14; bk15 = q2k15;
                }
                if (qb == 3) {
                    bk0 = q3k0; bk1 = q3k1; bk2 = q3k2; bk3 = q3k3; bk4 = q3k4; bk5 = q3k5; bk6 = q3k6; bk7 = q3k7;
                    bk8 = q3k8; bk9 = q3k9; bk10 = q3k10; bk11 = q3k11; bk12 = q3k12; bk13 = q3k13; bk14 = q3k14; bk15 = q3k15;
                }
            };

            uint32_t m_pend = 0u;
            if (sub == 0) {
                m_pend = uint32_t(__builtin_amdgcn_readfirstlane(lds.meta[21]));
            } else {
                uint32_t m_loc = 0u;
#pragma nounroll
                for (int qb = 0; qb < 4; ++qb) {
                    const int r = qb * 4 + qr;
                    const int n_sub_r = min(int(GRUPOS_LADRILHO_FUSAO_QSA), max(0, lds.meta[r] - g_sub_base));
                    if (n_sub_r > 0) {
                        const uint32_t lim = lds.limiar_min[r];
                        uint32_t bk0,bk1,bk2,bk3,bk4,bk5,bk6,bk7,bk8,bk9,bk10,bk11,bk12,bk13,bk14,bk15;
                        carregar_16(qb, bk0,bk1,bk2,bk3,bk4,bk5,bk6,bk7,bk8,bk9,bk10,bk11,bk12,bk13,bk14,bk15);
                        bool hit = false;
                        if (n_sub_r == int(GRUPOS_LADRILHO_FUSAO_QSA)) {
                            hit = (bk0 > lim) | (bk1 > lim) | (bk2 > lim) | (bk3 > lim) |
                                  (bk4 > lim) | (bk5 > lim) | (bk6 > lim) | (bk7 > lim) |
                                  (bk8 > lim) | (bk9 > lim) | (bk10 > lim) | (bk11 > lim) |
                                  (bk12 > lim) | (bk13 > lim) | (bk14 > lim) | (bk15 > lim);
                        } else {
                            const auto ck = [&](int et, uint32_t a, uint32_t c) -> bool {
                                const int gp = et * 256 + base_lane;
                                return (gp < n_sub_r && a > lim) || (gp + 2 < n_sub_r && c > lim);
                            };
                            hit = ck(0, bk0, bk1) || ck(1, bk2, bk3) || ck(2, bk4, bk5) || ck(3, bk6, bk7) ||
                                  ck(4, bk8, bk9) || ck(5, bk10, bk11) || ck(6, bk12, bk13) || ck(7, bk14, bk15);
                        }
                        if (hit) m_loc |= (1u << r);
                    }
                }
#pragma unroll
                for (int d = 16; d >= 1; d >>= 1) m_loc |= __shfl_xor(m_loc, d, 32);
                if (lane == 0 && m_loc != 0u) atomicOr(reinterpret_cast<uint32_t*>(&lds.meta[17]), m_loc);
                __syncthreads();
                m_pend = uint32_t(__builtin_amdgcn_readfirstlane(lds.meta[17]));
                __syncthreads();
                if (t_s == 0) lds.meta[17] = 0;
                __syncthreads();
            }

            const bool equipe_valida = (t_s < EQUIPES_RADIX_FUSAO_QSA * VIAS_POR_EQUIPE_RADIX_QSA);
            const int equipe = equipe_valida ? (t_s / VIAS_POR_EQUIPE_RADIX_QSA) : 0;
            const int tid_eq = equipe_valida ? (t_s - equipe * VIAS_POR_EQUIPE_RADIX_QSA) : 0;

#pragma nounroll
            while (m_pend != 0u) {
                const int r0 = __ffs(int(m_pend)) - 1;
                m_pend &= (m_pend - 1u);
                const int r1 = (m_pend != 0u) ? (__ffs(int(m_pend)) - 1) : -1;
                if (r1 >= 0) m_pend &= (m_pend - 1u);
                const int r2 = (m_pend != 0u) ? (__ffs(int(m_pend)) - 1) : -1;
                if (r2 >= 0) m_pend &= (m_pend - 1u);

                __syncthreads();
#pragma nounroll
                for (int eq_d = 0; eq_d < 3; ++eq_d) {
                    const int r_d = (eq_d == 0) ? r0 : (eq_d == 1) ? r1 : r2;
                    if (r_d >= 0 && qr == (r_d & 3)) {
                        uint32_t bk0,bk1,bk2,bk3,bk4,bk5,bk6,bk7,bk8,bk9,bk10,bk11,bk12,bk13,bk14,bk15;
                        carregar_16(r_d >> 2, bk0,bk1,bk2,bk3,bk4,bk5,bk6,bk7,bk8,bk9,bk10,bk11,bk12,bk13,bk14,bk15);
                        uint32_t* const dst = lds.chaves[eq_d];
                        dst[0 * 256 + base_lane] = bk0;  dst[0 * 256 + base_lane + 2] = bk1;
                        dst[1 * 256 + base_lane] = bk2;  dst[1 * 256 + base_lane + 2] = bk3;
                        dst[2 * 256 + base_lane] = bk4;  dst[2 * 256 + base_lane + 2] = bk5;
                        dst[3 * 256 + base_lane] = bk6;  dst[3 * 256 + base_lane + 2] = bk7;
                        dst[4 * 256 + base_lane] = bk8;  dst[4 * 256 + base_lane + 2] = bk9;
                        dst[5 * 256 + base_lane] = bk10; dst[5 * 256 + base_lane + 2] = bk11;
                        dst[6 * 256 + base_lane] = bk12; dst[6 * 256 + base_lane + 2] = bk13;
                        dst[7 * 256 + base_lane] = bk14; dst[7 * 256 + base_lane + 2] = bk15;
                    }
                }
                __syncthreads();

                const int r_eq = (equipe == 0) ? r0 : (equipe == 1) ? r1 : r2;
                const bool eq_ativa = equipe_valida && (r_eq >= 0);
                const int n_sub_eq = eq_ativa ? min(int(GRUPOS_LADRILHO_FUSAO_QSA), max(0, lds.meta[r_eq] - g_sub_base)) : 0;
                uint32_t* const reg = (eq_ativa && n_sub_eq > 0) ? reg_linha(r_eq) : nullptr;

                int modo_eq = 0;
                const int n_ant = eq_ativa ? lds.n_surv[r_eq] : 0;
                if (sub == 0) {
                    modo_eq = (eq_ativa && n_sub_eq > 0) ? 1 : 0;
                } else {
                    const uint32_t lim_eq = eq_ativa ? lds.limiar_min[r_eq] : 0xFFFFFFFFu;
                    const int ini_eq = min(n_sub_eq, tid_eq * 13);
                    const int fim_eq = min(n_sub_eq, ini_eq + 13);
                    int cnt_via = 0;
                    for (int i = ini_eq; i < fim_eq; ++i) cnt_via += (lds.chaves[equipe][i] > lim_eq);
                    const int exc_via = prefixo_equipe5_QSA(cnt_via, tid_eq, eq_ativa, lds.radix[equipe].trabalho);
                    const int tot_sub = eq_ativa ? lds.radix[equipe].trabalho[ONDAS_POR_EQUIPE_RADIX_QSA] : 0;
                    if (eq_ativa && tot_sub > 0) {
                        if (n_ant + tot_sub <= CAP_SOBREVIVENTES_FATIA_QSA) {
                            uint32_t* const sk = reg + 1024;
                            uint16_t* const so = reinterpret_cast<uint16_t*>(reg + 1704);
                            int pos = n_ant + exc_via;
                            for (int i = ini_eq; i < fim_eq; ++i) {
                                const uint32_t ch = lds.chaves[equipe][i];
                                if (ch > lim_eq) {
                                    sk[pos] = ch;
                                    so[pos] = uint16_t(g_sub_base + i);
                                    ++pos;
                                }
                            }
                            if (tid_eq == 0) {
                                lds.n_surv[r_eq] = n_ant + tot_sub;
                                if (n_ant + tot_sub > LIMIAR_GATILHO_DESCARGA_QSA) {
                                    atomicOr(reinterpret_cast<uint32_t*>(&lds.meta[19]), 1u << r_eq);
                                }
                            }
                        } else if (n_ant > 0) {
                            modo_eq = 2;
                        } else {
                            modo_eq = 3;
                        }
                    }
                }

                if (__syncthreads_or(modo_eq != 0)) {
                    uint16_t* const offs_lds = reinterpret_cast<uint16_t*>(&lds.chaves[equipe][MAX_FUSAO_LDS_FATIA_QSA]);
                    if (modo_eq == 2) {
                        for (int i = tid_eq; i < CANDIDATOS_LADRILHO; i += VIAS_POR_EQUIPE_RADIX_QSA) {
                            lds.chaves[equipe][i] = reg[i];
                            offs_lds[i] = uint16_t(int(reg[CANDIDATOS_LADRILHO + i]) - inicio_fatia);
                        }
                        const uint32_t* const sk = reg + 1024;
                        const uint16_t* const so = reinterpret_cast<const uint16_t*>(reg + 1704);
                        for (int i = tid_eq; i < n_ant; i += VIAS_POR_EQUIPE_RADIX_QSA) {
                            lds.chaves[equipe][CANDIDATOS_LADRILHO + i] = sk[i];
                            offs_lds[CANDIDATOS_LADRILHO + i] = so[i];
                        }
                        if (tid_eq == 0) {
                            lds.limiar_min[r_eq] = 0xFFFFFFFFu;
                            atomicOr(reinterpret_cast<uint32_t*>(&lds.meta[20]), 1u << r_eq);
                        }
                    }
                    __syncthreads();

                    const int n_radix = (modo_eq == 2) ? (CANDIDATOS_LADRILHO + n_ant)
                                      : ((modo_eq != 0) ? n_sub_eq : 0);
                    selecionar_equipe5_com_min_QSA(
                        lds.chaves[equipe], n_radix, equipe_valida, equipe, tid_eq,
                        lds.radix[equipe], lds.meta[18],
                        [&](int, int destino, int idx_m, uint32_t ch) {
                            if (destino < 0) {
                                if (modo_eq == 1 || modo_eq == 2) atomicMin(&lds.limiar_min[r_eq], ch);
                                return;
                            }
                            if (modo_eq == 1) {
                                reg[destino] = ch;
                                reg[CANDIDATOS_LADRILHO + destino] = uint32_t(inicio_fatia + idx_m);
                            } else if (modo_eq == 2) {
                                reg[destino] = ch;
                                reg[CANDIDATOS_LADRILHO + destino] = uint32_t(inicio_fatia + int(offs_lds[idx_m]));
                            } else if (modo_eq == 3) {
                                reg[1024 + destino] = ch;
                                reinterpret_cast<uint16_t*>(reg + 1704)[destino] = uint16_t(g_sub_base + idx_m);
                            }
                        });

                    if (tid_eq == 0) {
                        if (modo_eq == 2) {
                            lds.n_surv[r_eq] = 0;
                        } else if (modo_eq == 3) {
                            lds.n_surv[r_eq] = min(CANDIDATOS_LADRILHO, n_sub_eq);
                            atomicOr(reinterpret_cast<uint32_t*>(&lds.meta[19]), 1u << r_eq);
                        }
                    }
                    __syncthreads();
                    const uint32_t retry = uint32_t(__builtin_amdgcn_readfirstlane(lds.meta[20]));
                    __syncthreads();
                    if (tid == 0) lds.meta[20] = 0;
                    __syncthreads();
                    m_pend |= retry;
                }
            }
        }

        int t_fl = int(threadIdx.x);
        asm("" : "+v"(t_fl));
        const bool equipe_valida = (t_fl < EQUIPES_RADIX_FUSAO_QSA * VIAS_POR_EQUIPE_RADIX_QSA);
        const int equipe = equipe_valida ? (t_fl / VIAS_POR_EQUIPE_RADIX_QSA) : 0;
        const int tid_eq = equipe_valida ? (t_fl - equipe * VIAS_POR_EQUIPE_RADIX_QSA) : 0;
        uint32_t masc_fl = 0u;
        if (sub == n_sub) {
            if (t_fl < LINHAS_CTA && lds.n_surv[t_fl] > 0) {
                atomicOr(reinterpret_cast<uint32_t*>(&lds.meta[19]), 1u << t_fl);
            }
            __syncthreads();
            masc_fl = uint32_t(lds.meta[19]);
        } else {
            __syncthreads();
            const uint32_t gatilho = uint32_t(lds.meta[19]);
            if (gatilho != 0u) {
                if (t_fl < LINHAS_CTA && lds.n_surv[t_fl] >= LIMIAR_COALESCER_DESCARGA_QSA) {
                    atomicOr(reinterpret_cast<uint32_t*>(&lds.meta[19]), 1u << t_fl);
                }
                __syncthreads();
                masc_fl = uint32_t(lds.meta[19]);
            }
        }
        __syncthreads();
        if (t_fl == 0) lds.meta[19] = 0;
        __syncthreads();

        while (masc_fl != 0u) {
            const int r0 = __ffs(int(masc_fl)) - 1;
            masc_fl &= (masc_fl - 1u);
            const int r1 = (masc_fl != 0u) ? (__ffs(int(masc_fl)) - 1) : -1;
            if (r1 >= 0) masc_fl &= (masc_fl - 1u);
            const int r2 = (masc_fl != 0u) ? (__ffs(int(masc_fl)) - 1) : -1;
            if (r2 >= 0) masc_fl &= (masc_fl - 1u);

            const int r_eq = (equipe == 0) ? r0 : (equipe == 1) ? r1 : r2;
            const bool eq_fl = equipe_valida && (r_eq >= 0);
            int ns_eq = 0;
            uint32_t* reg = nullptr;
            uint16_t* const offs_lds = reinterpret_cast<uint16_t*>(&lds.chaves[equipe][MAX_FUSAO_LDS_FATIA_QSA]);
            if (eq_fl) {
                ns_eq = lds.n_surv[r_eq];
                if (ns_eq > 0) {
                    reg = reg_linha(r_eq);
                    for (int i = tid_eq; i < CANDIDATOS_LADRILHO; i += VIAS_POR_EQUIPE_RADIX_QSA) {
                        lds.chaves[equipe][i] = reg[i];
                        offs_lds[i] = uint16_t(int(reg[CANDIDATOS_LADRILHO + i]) - inicio_fatia);
                    }
                    const uint32_t* const sk = reg + 1024;
                    const uint16_t* const so = reinterpret_cast<const uint16_t*>(reg + 1704);
                    for (int i = tid_eq; i < ns_eq; i += VIAS_POR_EQUIPE_RADIX_QSA) {
                        lds.chaves[equipe][CANDIDATOS_LADRILHO + i] = sk[i];
                        offs_lds[CANDIDATOS_LADRILHO + i] = so[i];
                    }
                    if (tid_eq == 0) lds.limiar_min[r_eq] = 0xFFFFFFFFu;
                }
            }
            __syncthreads();

            const int n_merge = (eq_fl && ns_eq > 0) ? (CANDIDATOS_LADRILHO + ns_eq) : 0;
            selecionar_equipe5_com_min_QSA(
                lds.chaves[equipe], n_merge, equipe_valida, equipe, tid_eq,
                lds.radix[equipe], lds.meta[18],
                [&](int, int destino, int idx_m, uint32_t ch) {
                    if (destino < 0) {
                        atomicMin(&lds.limiar_min[r_eq], ch);
                        return;
                    }
                    reg[destino] = ch;
                    reg[CANDIDATOS_LADRILHO + destino] = uint32_t(inicio_fatia + int(offs_lds[idx_m]));
                });
            if (eq_fl && ns_eq > 0 && tid_eq == 0) lds.n_surv[r_eq] = 0;
            __syncthreads();
        }
    }
}

/**
 * Funde em uma única passada 100% em LDS os `<= 2.048` campeões (`4` fatias × `<= 512`) produzidos por
 * `pontuar_selecionar_4fatias_wmma_QSA_prefill` e publica `ids`, cauda causal e `contagem` (`32` VGPRs, `0` scratch, `16` ondas/SIMD).
 * @param p parâmetros do indexador da janela
 * @return void
 * @throws Nenhuma.
 */
static __global__ __launch_bounds__(32 * ONDAS_SELECAO_QSA, 2)
void fundir_4fatias_QSA_prefill(const f3_qsahc::ParamIndexador p) {
    using namespace f3_qsahc;
    constexpr int VIAS = 32 * ONDAS_SELECAO_QSA;
    constexpr int CAP = int(FATIAS_STREAM_WMMA_QSA) * CANDIDATOS_LADRILHO;
    __shared__ TrabalhoSelecaoRapidaQSA area;
    __shared__ alignas(16) uint32_t chaves_lds[CAP];
    __shared__ alignas(16) uint32_t grupos_lds[CAP];
    __shared__ int base_fatia[5];

    const int m = int(blockIdx.x), t = int(threadIdx.x);
    const int tamanho = p.comprimentos[m] + 1;
    const int grupos = tamanho / COMPRESSAO;
    const int cauda = tamanho - grupos * COMPRESSAO;
    if (grupos <= GRUPOS_ORCAMENTO) return;

    const uint32_t* const reg0 = reinterpret_cast<const uint32_t*>(p.escores)
        + size_t(m) * FATIAS_STREAM_WMMA_QSA * PALAVRAS_REG_FATIA_QSA;
    if (t == 0) {
        int acc = 0;
        base_fatia[0] = 0;
#pragma unroll
        for (int y = 0; y < int(FATIAS_STREAM_WMMA_QSA); ++y) {
            acc += int(reg0[size_t(y) * PALAVRAS_REG_FATIA_QSA + 2047u]);
            base_fatia[y + 1] = acc;
        }
    }
    __syncthreads();

    const int total_cand = base_fatia[4];
#pragma unroll
    for (int y = 0; y < int(FATIAS_STREAM_WMMA_QSA); ++y) {
        const int b = base_fatia[y];
        const int cnt_y = base_fatia[y + 1] - b;
        if (t < cnt_y) {
            const uint32_t* const ry = reg0 + size_t(y) * PALAVRAS_REG_FATIA_QSA;
            chaves_lds[b + t] = ry[t];
            grupos_lds[b + t] = ry[CANDIDATOS_LADRILHO + t];
        }
    }
    __syncthreads();

    int* const ids = p.ids + size_t(m) * TOKENS_MAX;
    const auto publicar_grupo = [ids](int destino, int grupo) {
#pragma unroll
        for (int j = 0; j < COMPRESSAO; ++j) ids[destino * COMPRESSAO + j] = grupo * COMPRESSAO + j;
    };

    if (total_cand <= CANDIDATOS_LADRILHO) {
        for (int i = t; i < total_cand; i += VIAS) publicar_grupo(i, int(grupos_lds[i]));
        if (t < cauda) ids[total_cand * COMPRESSAO + t] = grupos * COMPRESSAO + t;
        if (t == 0) p.contagem[m] = total_cand * COMPRESSAO + cauda;
        return;
    }

    const int escolhidos = escolher_melhores_rapido_QSA(
        [&](int i) { return chaves_lds[i]; }, total_cand, area,
        [&](int destino, int i) { publicar_grupo(destino, int(grupos_lds[i])); });
    if (t < cauda) ids[escolhidos * COMPRESSAO + t] = grupos * COMPRESSAO + t;
    if (t == 0) p.contagem[m] = escolhidos * COMPRESSAO + cauda;
}

/**
 * Funde `100%` em LDS os candidatos top-512 pré-selecionados pelos ladrilhos de `2.048` grupos quando `p.grupos_max > 2.048`
 * (`> 8.192` até `1.048.576` tokens) por redução incremental em ondas de `CAP_LDS` candidatos (`δ = 0`, zero releitura DRAM),
 * e publica `ids`, cauda causal e `contagem`.
 * @tparam CAP_LDS capacidade da LDS por onda (`4096` até 64k com 2 CTAs/WGP; `8192` de >64k até 1M com 63,6 KiB <= 64 KiB)
 * @param p parâmetros do indexador da janela
 * @return void
 * @throws Nenhuma.
 */
template <int CAP_LDS>
static __global__ __launch_bounds__(32 * ONDAS_SELECAO_QSA, (CAP_LDS <= 4096 ? 2 : 1)) void fundir_candidatos_linha_QSA_prefill(
    const f3_qsahc::ParamIndexador p) {
    using namespace f3_qsahc;
    constexpr int VIAS = 32 * ONDAS_SELECAO_QSA;
    constexpr bool MULTI_ONDA = (CAP_LDS > 4096);
    __shared__ TrabalhoSelecaoRapidaQSA area;
    __shared__ alignas(16) uint32_t chaves_lds[CAP_LDS];
    __shared__ alignas(16) uint16_t grupos_lo_lds[CAP_LDS];
    __shared__ alignas(16) uint8_t grupos_hi_lds[MULTI_ONDA ? CAP_LDS : 16];
    __shared__ alignas(16) uint32_t camp_chaves_lds[MULTI_ONDA ? CANDIDATOS_LADRILHO : 4];
    __shared__ alignas(16) uint32_t camp_grupos_lds[MULTI_ONDA ? CANDIDATOS_LADRILHO : 4];

    const int m = int(blockIdx.x), t = int(threadIdx.x);
    const int tamanho = p.comprimentos[m] + 1;
    const int grupos = tamanho / COMPRESSAO;
    const int cauda = tamanho - grupos * COMPRESSAO;
    if (grupos <= GRUPOS_ORCAMENTO) return;

    int* const ids = p.ids + size_t(m) * TOKENS_MAX;
    const auto publicar_grupo = [ids](int destino, int grupo) {
#pragma unroll
        for (int j = 0; j < COMPRESSAO; ++j) ids[destino * COMPRESSAO + j] = grupo * COMPRESSAO + j;
    };

    const size_t passo_banco = passo_candidatos_linha_QSA(uint32_t(p.grupos_max));
    const uint32_t* const banco = reinterpret_cast<const uint32_t*>(p.escores) + size_t(m) * passo_banco;

    if (grupos <= int(GRUPOS_LADRILHO_FUSAO_QSA)) {
        if (t < CANDIDATOS_LADRILHO) {
            publicar_grupo(t, int(banco[CANDIDATOS_LADRILHO + t]));
        }
        if (t < cauda) ids[CANDIDATOS_LADRILHO * COMPRESSAO + t] = grupos * COMPRESSAO + t;
        if (t == 0) p.contagem[m] = CANDIDATOS_LADRILHO * COMPRESSAO + cauda;
        return;
    }

    const int num_lad = (grupos + int(GRUPOS_LADRILHO_FUSAO_QSA) - 1) / int(GRUPOS_LADRILHO_FUSAO_QSA);
    const int resto_ult = grupos - (num_lad - 1) * int(GRUPOS_LADRILHO_FUSAO_QSA);
    const int candidatos = (num_lad - 1) * CANDIDATOS_LADRILHO + min(CANDIDATOS_LADRILHO, resto_ult);

    const auto palavra = [](int i) {
        return size_t(i / CANDIDATOS_LADRILHO) * PALAVRAS_CANDIDATOS_LADRILHO + i % CANDIDATOS_LADRILHO;
    };
    const auto gravar_grupo_lds = [&](int slot, uint32_t grp) {
        grupos_lo_lds[slot] = uint16_t(grp & 0xFFFFu);
        if constexpr (MULTI_ONDA) grupos_hi_lds[slot] = uint8_t(grp >> 16);
    };
    const auto ler_grupo_lds = [&](int slot) -> uint32_t {
        uint32_t grp = uint32_t(grupos_lo_lds[slot]);
        if constexpr (MULTI_ONDA) grp |= (uint32_t(grupos_hi_lds[slot]) << 16);
        return grp;
    };

    int n_onda = min(candidatos, CAP_LDS);
    for (int i = t; i < n_onda; i += VIAS) {
        const size_t idx_p = palavra(i);
        chaves_lds[i] = banco[idx_p];
        gravar_grupo_lds(i, banco[idx_p + CANDIDATOS_LADRILHO]);
    }
    __syncthreads();

    int cursor = n_onda;
    if constexpr (MULTI_ONDA) {
        constexpr int PASSO_NOVOS = CAP_LDS - CANDIDATOS_LADRILHO;
        while (cursor < candidatos) {
            escolher_melhores_rapido_QSA(
                [&](int i) { return chaves_lds[i]; }, n_onda, area,
                [&](int destino, int i) {
                    camp_chaves_lds[destino] = chaves_lds[i];
                    camp_grupos_lds[destino] = ler_grupo_lds(i);
                });
            __syncthreads();
            if (t < CANDIDATOS_LADRILHO) {
                chaves_lds[t] = camp_chaves_lds[t];
                gravar_grupo_lds(t, camp_grupos_lds[t]);
            }
            const int novos = min(PASSO_NOVOS, candidatos - cursor);
            for (int j = t; j < novos; j += VIAS) {
                const size_t idx_p = palavra(cursor + j);
                const int slot = CANDIDATOS_LADRILHO + j;
                chaves_lds[slot] = banco[idx_p];
                gravar_grupo_lds(slot, banco[idx_p + CANDIDATOS_LADRILHO]);
            }
            cursor += novos;
            n_onda = CANDIDATOS_LADRILHO + novos;
            __syncthreads();
        }
    }

    const int escolhidos = escolher_melhores_rapido_QSA(
        [&](int i) { return chaves_lds[i]; }, n_onda, area,
        [&](int destino, int i) { publicar_grupo(destino, int(ler_grupo_lds(i))); });
    if (t < cauda) ids[escolhidos * COMPRESSAO + t] = grupos * COMPRESSAO + t;
    if (t == 0) p.contagem[m] = escolhidos * COMPRESSAO + cauda;
}

/**
 * Resolve a seleção do kernel de pontuação do indexador QSA: FP32 VOPD (`δ = 0`) até `65.536` tokens
 * (`grupos_contrato <= 16.384`) e WMMA BF16 automático acima de `65.536` tokens, respeitando override explícito
 * estrito `NAPKIN_QSA_INDEXER_WMMA=0` ou `1`.
 * @param grupos_contrato total de grupos completos do contrato (`fim / 4`)
 * @return bool verdadeiro para usar `pontuar_selecionar_ladrilho_wmma_QSA_prefill`, falso para FP32 `δ = 0`
 * @throws std::invalid_argument se `NAPKIN_QSA_INDEXER_WMMA` estiver definido com valor diferente de `""`, `"0"` ou `"1"`
 */
inline bool usar_wmma_indexador_QSA(uint32_t grupos_contrato) {
    const char* const env_wmma = std::getenv("NAPKIN_QSA_INDEXER_WMMA");
    if (env_wmma == nullptr || env_wmma[0] == '\0') {
        return grupos_contrato > LIMIAR_GRUPOS_AUTO_WMMA_QSA;
    }
    if (env_wmma[0] == '0' && env_wmma[1] == '\0') {
        return false;
    }
    if (env_wmma[0] == '1' && env_wmma[1] == '\0') {
        return true;
    }
    throw std::invalid_argument(
        std::string("invalid NAPKIN_QSA_INDEXER_WMMA value (expected '0' or '1'): ") + env_wmma);
}

/**
 * Lança a pontuação + seleção top-512 fundidas do indexador QSA: FP32 VOPD (`<24>` para `linhas >= 24` ou
 * `<1>` abaixo, `δ = 0`) até `65.536` tokens (`grupos_contrato <= 16.384`), e WMMA BF16 em `4` fatias streaming
 * (`pontuar_selecionar_4fatias_wmma_QSA_prefill` + `fundir_4fatias_QSA_prefill`) automaticamente acima de `65.536`
 * tokens (respeitando override estrito `NAPKIN_QSA_INDEXER_WMMA=0|1`).
 * @param indice parâmetros do indexador da janela
 * @param linhas linhas M da janela
 * @param grupos_contrato total de grupos completos do contrato
 * @param fluxo stream HIP da cadeia
 * @param escores_disponiveis capacidade em palavras de 32 bits do banco `indice.escores` (`>= linhas * 8.192` habilita 4-fatias streaming)
 * @return uint32_t total de kernels lançados (`1` até 8.192 tokens; `2` acima)
 * @throws std::invalid_argument valor inválido em `NAPKIN_QSA_INDEXER_WMMA`
 * @throws std::runtime_error erro imediato de lançamento HIP
 */
inline uint32_t lancar_indexador_fundido_QSA(const f3_qsahc::ParamIndexador& indice, uint32_t linhas,
                                             uint32_t grupos_contrato, hipStream_t fluxo,
                                             size_t escores_disponiveis = 0) {
    const uint32_t ladrilhos_grupos =
        (grupos_contrato + GRUPOS_LADRILHO_FUSAO_QSA - 1u) / GRUPOS_LADRILHO_FUSAO_QSA;
    const bool usar_wmma = usar_wmma_indexador_QSA(grupos_contrato);
    if (usar_wmma && grupos_contrato > LIMIAR_GRUPOS_AUTO_WMMA_QSA &&
        escores_disponiveis >= size_t(linhas) * size_t(PALAVRAS_LINHA_4FATIAS_WMMA_QSA)) {
        const uint32_t blocos_linhas = (linhas + LINHAS_CTA_WMMA_QSA - 1u) / LINHAS_CTA_WMMA_QSA;
        const uint32_t grupos_por_fatia = grupos_por_fatia_wmma_QSA(grupos_contrato);
        hipLaunchKernelGGL(pontuar_selecionar_4fatias_wmma_QSA_prefill,
                           dim3(blocos_linhas, FATIAS_STREAM_WMMA_QSA), dim3(32 * ONDAS_SELECAO_QSA), 0, fluxo,
                           indice, linhas, grupos_por_fatia);
        if (const hipError_t e = hipGetLastError(); e != hipSuccess)
            throw std::runtime_error(std::string("QSA 4-slice WMMA score and select: ") + hipGetErrorString(e));
        hipLaunchKernelGGL(fundir_4fatias_QSA_prefill,
                           dim3(linhas), dim3(32 * ONDAS_SELECAO_QSA), 0, fluxo, indice);
        if (const hipError_t e = hipGetLastError(); e != hipSuccess)
            throw std::runtime_error(std::string("QSA 4-slice WMMA merge: ") + hipGetErrorString(e));
        return 2u;
    }
    if (usar_wmma) {
        const uint32_t blocos_linhas = (linhas + LINHAS_CTA_WMMA_QSA - 1u) / LINHAS_CTA_WMMA_QSA;
        hipLaunchKernelGGL(pontuar_selecionar_ladrilho_wmma_QSA_prefill,
                           dim3(blocos_linhas, ladrilhos_grupos), dim3(32 * ONDAS_SELECAO_QSA), 0, fluxo,
                           indice, linhas);
    } else if (linhas >= LINHAS_CTA_FUSAO_QSA) {
        const uint32_t blocos_linhas = (linhas + LINHAS_CTA_FUSAO_QSA - 1u) / LINHAS_CTA_FUSAO_QSA;
        hipLaunchKernelGGL((pontuar_selecionar_ladrilho_QSA_prefill<int(LINHAS_CTA_FUSAO_QSA)>),
                           dim3(blocos_linhas, ladrilhos_grupos), dim3(32 * ONDAS_SELECAO_QSA), 0, fluxo,
                           indice, linhas);
    } else {
        hipLaunchKernelGGL((pontuar_selecionar_ladrilho_QSA_prefill<1>),
                           dim3(linhas, ladrilhos_grupos), dim3(32 * ONDAS_SELECAO_QSA), 0, fluxo,
                           indice, linhas);
    }
    if (const hipError_t e = hipGetLastError(); e != hipSuccess)
        throw std::runtime_error(std::string("QSA fused tile score and select: ") + hipGetErrorString(e));
    uint32_t lancados = 1u;
    if (ladrilhos_grupos > 1u) {
        if (ladrilhos_grupos <= 8u) {
            hipLaunchKernelGGL((fundir_candidatos_linha_QSA_prefill<4096>),
                               dim3(linhas), dim3(32 * ONDAS_SELECAO_QSA), 0, fluxo, indice);
        } else {
            hipLaunchKernelGGL((fundir_candidatos_linha_QSA_prefill<CANDIDATOS_LDS_FUSAO_MAX>),
                               dim3(linhas), dim3(32 * ONDAS_SELECAO_QSA), 0, fluxo, indice);
        }
        if (const hipError_t e = hipGetLastError(); e != hipSuccess)
            throw std::runtime_error(std::string("QSA merge tile candidates: ") + hipGetErrorString(e));
        ++lancados;
    }
    return lancados;
}

/**
 * Preenche diretamente ids[0..tamanho-1] e contagem[m] quando a janela tem até ORCAMENTO_GRUPOS_QSA grupos.
 * @param p parâmetros do indexador da janela
 * @return void
 * @throws Nenhuma.
 */
static __global__ __launch_bounds__(256) void preencher_atalho_direto_QSA(const f3_qsahc::ParamIndexador p) {
    using namespace f3_qsahc;
    const int m = int(blockIdx.x);
    const int t = int(threadIdx.x);
    const int tamanho = p.comprimentos[m] + 1;
    int* __restrict__ ids = p.ids + size_t(m) * TOKENS_MAX;
    const uintptr_t desalinhamento = reinterpret_cast<uintptr_t>(ids) & 15u;
    const int ate_16b = (desalinhamento == 0u) ? 0 : int((16u - desalinhamento) >> 2);
    const int prefixo = (tamanho < ate_16b) ? tamanho : ate_16b;
    if (t < prefixo) ids[t] = t;
    const int restante = tamanho - prefixo;
    const int quadras = restante >> 2;
    int4* __restrict__ ids4 = reinterpret_cast<int4*>(ids + prefixo);
    for (int q = t; q < quadras; q += 256) {
        const int b = prefixo + (q << 2);
        ids4[q] = make_int4(b, b + 1, b + 2, b + 3);
    }
    const int base_cauda = prefixo + (quadras << 2);
    if (base_cauda + t < tamanho) ids[base_cauda + t] = base_cauda + t;
    if (t == 0) p.contagem[m] = tamanho;
}

} // namespace megakernel::prefill_recorrencias
