/**
 * Sorteio com temperatura comum aos três motores, por linha de logits e independente dos rascunhos (`< 0,12 ms`,
 * `0 B/lane` spill e `δ = 0` por semente Philox):
 * - `LinhasSorteio` e `SorteioDaLinha`: dono, semente e posição de cada linha de um lançamento;
 * - `pontos_sorteio`: pontuação de um token (Gumbel-Max), usada também pela triagem e pelo refino da cabeça;
 * - `sorteio_maior_m16`, `sorteio_candidatos_m16`, `sorteio_refinar_limiar_m16`, `sorteio_pontuar_final_m16` e
 *   `sorteio_escolher_m16`: escolha sobre os logits do vocabulário inteiro com fusão do byte 24 (`shift = 24`) nas 40 CUs,
 *   empacotamento contíguo `(tk, ch)` sem gathers aleatórios, caminho rápido em LDS (`<= 2048` candidatos, descascamento
 *   intra-wave `ballot_w32` sem `atomicAdd` colidente) e caminho multi-CTA `Grid(32, M)` para `> 2048` candidatos.
 *
 * Responsabilidades: sortear cada posição só com `(semente, posição, logits)`. O rascunho é aceito quando é igual ao token
 * sorteado, o que tem a chance `p(rascunho)`, a mesma da amostragem por rejeição com proposta determinística, sem precisar da soma
 * das probabilidades. Por isso, com os mesmos logits, a escolha não muda com a quantidade de rascunhos nem com os outros pedidos do
 * passo. Os logits, porém, podem mudar no arredondamento: nos Qwen, a quantidade de vagas do passo e, com até duas vagas, o `top_p`
 * ou `top_k` de qualquer uma escolhem o kernel da cabeça, e com ele a ordem das somas.
 *
 * @package megakernel.native.gfx1151
 * @llmdoc Com `top_p < 1`, a massa de cada token entra em ponto fixo de `2^-24`: abaixo de `17,33 T` do maior logit ela é zero e o
 *   token não muda corte nem sorteio. Com `top_k`, a lista serve quando tem ao menos `top_k` tokens; senão vale o vocabulário inteiro.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>
#include <stdexcept>

#include "amostragem_estocastica_m16.h"

namespace megakernel::amostragem {

constexpr uint32_t SORTEIO_POR_THREAD = 8u;           ///< logits por thread
constexpr uint32_t SORTEIO_POR_GRUPO = 256u * SORTEIO_POR_THREAD;  ///< logits por grupo de trabalho
constexpr uint32_t SORTEIO_LIMIAR_LDS = 2048u;        ///< até 2048 candidatos resolve inteiramente em LDS de 1 CTA
constexpr uint32_t SORTEIO_CTAS_REFINO = 32u;         ///< CTAs por linha no caminho multi-CTA (`candidatos > 2048`)
constexpr uint32_t SORTEIO_VOCAB_CHAVE_INLINE = 262144u; ///< até 262144 guarda `ch` contíguo na metade alta de `lista`
constexpr float SORTEIO_ESCALA_MASSA = 16777216.0f;   ///< escala `2^24` determinística para soma inteira `uint64_t`
constexpr float SORTEIO_JANELA_TOP_P = 17.5f;         ///< em unidades de `T`; a massa em ponto fixo zera em `25 ln 2 = 17,33`
constexpr float SORTEIO_JANELA_TOP_K = 13.0f;         ///< janela mínima, em logits, da lista com `top_k`

/** @param vocab tamanho do vocabulário @return uint32_t grupos de trabalho por linha */
constexpr uint32_t blocos_sorteio(uint32_t vocab) { return (vocab + SORTEIO_POR_GRUPO - 1u) / SORTEIO_POR_GRUPO; }

/** Redução de uma linha do sorteio; `sorteio_escolher_m16` a deixa integralmente zerada para o passo seguinte. */
struct EstadoSorteio {
    unsigned int chave_maior;                 ///< `chave_ord_u32_amostragem` do maior logit
    unsigned int nao_finito;                  ///< diferente de zero se algum logit não é finito
    unsigned int candidatos;                  ///< tokens na lista
    unsigned int limiar_final;                ///< chave de corte final resolvida no caminho multi-CTA (`> 2048`)
    unsigned long long melhor;                ///< chave da maior pontuação `<< 32 | ~token`
    unsigned long long z_tot_u64;             ///< massa total em ponto fixo `2^24` (`top_k == 0 && top_p < 1`)
    unsigned long long chave_argmax;          ///< `(uint64_t(chave_maior) << 32) | ~token_argmax` (desempate menor ID)
    unsigned int ticket;                      ///< contador de CTAs concluídas em `sorteio_refinar_limiar_m16`
    unsigned int reservado;                   ///< preenchimento de alinhamento a 8 bytes
    unsigned int hist_k_b24[256];             ///< histograma do byte 24 (`ch >> 24`) fundido em `sorteio_candidatos_m16`
    unsigned long long massa_b24[256];        ///< massa `2^24` por byte 24 (`ch >> 24`) fundida em `sorteio_candidatos_m16`
    unsigned int hist_extra[256];             ///< scratch multi-CTA para refino paralelo de `top_k` (`shift = 16`)
    unsigned long long massa_extra[256];      ///< scratch multi-CTA para refino paralelo de `top_p` (`shift = 16`)
};

/** Como pontuar os tokens de uma linha sem cortes: `z * escala + ruído`; com `escala = 1` e sem ruído, é o próprio logit. */
struct SorteioDaLinha {
    uint64_t semente;
    uint64_t posicao;   ///< posição absoluta da linha
    float escala;       ///< `1 / T`, ou `1` no modo guloso
    bool ativo;         ///< verdadeiro com temperatura
};

/** Escolha do maior logit, sem sorteio. */
constexpr SorteioDaLinha SEM_SORTEIO{0ull, 0ull, 1.0f, false};

/**
 * Como pontuar uma linha, sem levar em conta `top_p` nem `top_k`.
 *
 * @param p parâmetros do pedido
 * @param deslocamento linhas depois da posição `p.pos_base`
 * @return SorteioDaLinha guloso com `temperature` zero ou `top_k = 1`
 */
__host__ __device__ __forceinline__ SorteioDaLinha sorteio_da_linha(const ParamAmostragemDev& p, uint32_t deslocamento) {
    const bool ativo = p.inv_temp > 0.0f && p.top_k != 1u;
    return {p.seed, p.pos_base + uint64_t(deslocamento), ativo ? p.inv_temp : 1.0f, ativo};
}

/** @param s sorteio da linha @param token token @return float ruído de Gumbel do token, `0` no modo guloso */
__device__ __forceinline__ float ruido_sorteio(const SorteioDaLinha& s, uint32_t token) {
    return s.ativo ? -logf(-logf(philox_u01(s.semente, s.posicao, 0u, token))) : 0.0f;
}

/** @param s sorteio da linha @param z logit @param ruido saída de `ruido_sorteio` @return float pontuação do token */
__device__ __forceinline__ float pontos_sorteio(const SorteioDaLinha& s, float z, float ruido) { return fmaf(z, s.escala, ruido); }

/** Pedidos donos das linhas de um lançamento, com linhas seguidas para cada um; sem nenhum pedido, todas são gulosas. */
struct LinhasSorteio {
    static constexpr uint32_t PEDIDOS = 4u;
    const ParamAmostragemDev* param[PEDIDOS];  ///< parâmetros de cada pedido, na GPU
    uint32_t primeira[PEDIDOS];                ///< primeira linha de cada pedido
    uint32_t pedidos;                          ///< pedidos válidos
    uint32_t total;                            ///< linhas somadas

    /**
     * Acrescenta um pedido depois dos que já entraram.
     *
     * @param p parâmetros na GPU; `pos_base` é a posição da primeira linha do pedido
     * @param linhas linhas do pedido
     * @return void
     * @throws std::logic_error com mais de `PEDIDOS` pedidos
     */
    void acrescentar(const ParamAmostragemDev* p, uint32_t linhas) {
        if (pedidos >= PEDIDOS) throw std::logic_error("LinhasSorteio: more than 4 requests in one sampling launch");
        param[pedidos] = p;
        primeira[pedidos] = total;
        total += linhas;
        ++pedidos;
    }

    /** @param m linha de logits @return uint32_t pedido dono dela */
    __device__ __forceinline__ uint32_t dono(uint32_t m) const {
        uint32_t i = 0u;
        #pragma unroll
        for (uint32_t j = 1u; j < PEDIDOS; ++j) {
            if (j < pedidos && m >= primeira[j]) i = j;
        }
        return i;
    }

    /** @param m linha de logits @return SorteioDaLinha como pontuar os tokens dela, sem `top_p` nem `top_k` */
    __device__ __forceinline__ SorteioDaLinha sorteio(uint32_t m) const {
        if (pedidos == 0u) return {0ull, 0ull, 1.0f, false};
        const uint32_t i = dono(m);
        return sorteio_da_linha(*param[i], m - primeira[i]);
    }
};

/**
 * Sorteio de uma linha igual em toda a onda, em registradores escalares.
 *
 * @param linhas donos das linhas
 * @param m linha, a mesma em todas as vias da onda
 * @return SorteioDaLinha como pontuar os tokens dela
 */
__device__ __forceinline__ SorteioDaLinha sorteio_da_onda(const LinhasSorteio& linhas, uint32_t m) {
    const SorteioDaLinha s = linhas.sorteio(m);
    auto escalar = [](uint32_t v) __attribute__((always_inline)) { return uint32_t(__builtin_amdgcn_readfirstlane(v)); };
    auto escalar64 = [&](uint64_t v) __attribute__((always_inline)) {
        return (uint64_t(escalar(uint32_t(v >> 32))) << 32) | uint64_t(escalar(uint32_t(v)));
    };
    return {escalar64(s.semente), escalar64(s.posicao), __uint_as_float(escalar(__float_as_uint(s.escala))), escalar(s.ativo ? 1u : 0u) != 0u};
}

/** @param p parâmetros @param vocab tamanho do vocabulário @return bool verdadeiro se `top_p` ou `top_k` tiram tokens do sorteio */
__host__ __device__ inline bool tem_cortes_sorteio(const ParamAmostragemDev& p, uint32_t vocab) {
    if (!(p.inv_temp > 0.0f) || p.top_k == 1u) return false;
    return (p.top_p < 1.0f && p.top_p > 0.0f) || (p.top_k != 0u && p.top_k < vocab);
}

/** @param chave saída de `chave_ord_u32_amostragem` @return float valor original */
__device__ __forceinline__ float valor_da_chave_sorteio(uint32_t chave) {
    return __uint_as_float((chave & 0x80000000u) ? (chave ^ 0x80000000u) : ~chave);
}

/**
 * Indica se `top_k` exige varredura do vocabulário inteiro por ter coletado menos de `top_k` candidatos na janela
 * heurística inicial (`max(17,5 * T, 13)` logits abaixo do máximo).
 *
 * @param e estado parcial da linha após `sorteio_candidatos_m16`
 * @param p parâmetros de amostragem da linha
 * @param vocab tamanho do vocabulário
 * @return bool verdadeiro somente quando `top_k` estourou a janela e `top_p` não corta estritamente dentro dela
 * @llmdoc Com `0 < top_p < 1` ativo, `isfinite(p.inv_temp)`, `e.nao_finito == 0` e `e.candidatos > 0`, ao menos o token
 *   `argmax` (`z == max_z`) está na janela com massa `exp(0) * 2^24 = 16.777.216 > 0`, logo `z_tot_u64 > 0` em
 *   `sorteio_escolher_m16`/`sorteio_refinar_limiar_m16`; todo token fora da janela `>= 17,5 * T` tem massa em ponto fixo
 *   `2^-24` identicamente zero (`exp(-17,5) * 2^24 < 0,5`), não altera `z_tot_u64` nem pode vencer
 *   `escolher_balde_topp_sorteio`, de modo que `max(limiar_k, limiar_p) == limiar_p` fica 100% determinado pelos
 *   candidatos da lista (`δ = 0`). Quando `top_p == 1` (ou inativo), tokens fora da janela exigem varredura de `VOCAB`.
 */
__host__ __device__ __forceinline__ bool topk_exige_vocab_inteiro_sorteio(const EstadoSorteio& e,
                                                                          const ParamAmostragemDev& p,
                                                                          uint32_t vocab) {
    if (!(p.top_k > 1u && p.top_k < vocab && e.candidatos < p.top_k)) return false;
    const bool topp_corta_janela =
        (p.top_p < 1.0f && p.top_p > 0.0f) && isfinite(p.inv_temp) && (e.candidatos > 0u) && (e.nao_finito == 0u);
    return !topp_corta_janela;
}

/**
 * Indica se a linha `e` exige o caminho multi-CTA (`Grid(32, M)`) em vez do caminho rápido em LDS (`<= 2048`).
 *
 * @param e estado parcial da linha após `sorteio_candidatos_m16`
 * @param p parâmetros de amostragem da linha
 * @param vocab tamanho do vocabulário
 * @return bool verdadeiro quando `candidatos > 2048` ou quando `top_k` sem corte `top_p` estourou a janela inicial
 */
__device__ __forceinline__ bool usa_caminho_multi_cta_sorteio(const EstadoSorteio& e,
                                                              const ParamAmostragemDev& p,
                                                              uint32_t vocab) {
    if (e.nao_finito != 0u || !tem_cortes_sorteio(p, vocab)) return false;
    if (topk_exige_vocab_inteiro_sorteio(e, p, vocab)) return true;
    if (vocab <= SORTEIO_VOCAB_CHAVE_INLINE && e.candidatos > (vocab / 2u)) return true;
    return e.candidatos > SORTEIO_LIMIAR_LDS;
}

/**
 * Escolhe o balde `0..255` de `top_k` (do maior para o menor) e atualiza `rest` com a contagem remanescente.
 *
 * @param hist histograma de 256 baldes
 * @param rest entrada/saída: `k` restante
 * @return uint32_t balde vencedor (`0..255`)
 */
__device__ __forceinline__ uint32_t escolher_balde_topk_sorteio(const unsigned int* hist, uint32_t& rest) {
    uint32_t escolhido = 0u;
    for (int b = 255; b >= 0; --b) {
        const uint32_t c = hist[b];
        if (c >= rest) {
            escolhido = uint32_t(b);
            break;
        }
        rest -= c;
    }
    return escolhido;
}

/**
 * Escolhe o balde `0..255` de `top_p` (do maior para o menor) e atualiza `rest_p` com a massa remanescente.
 *
 * @param massa vetor de 256 massas em ponto fixo `2^24`
 * @param rest_p entrada/saída: massa alvo restante
 * @return uint32_t balde vencedor (`0..255`)
 */
__device__ __forceinline__ uint32_t escolher_balde_topp_sorteio(const unsigned long long* massa, uint64_t& rest_p) {
    uint32_t escolhido = 0u;
    int ultimo_nao_zero = -1;
    bool achou = false;
    for (int b = 255; b >= 0; --b) {
        const uint64_t mb = uint64_t(massa[b]);
        if (mb > 0ull) ultimo_nao_zero = b;
        if (mb >= rest_p) {
            escolhido = uint32_t(b);
            achou = true;
            break;
        }
        rest_p -= mb;
    }
    if (!achou && ultimo_nao_zero >= 0) {
        escolhido = uint32_t(ultimo_nao_zero);
        rest_p = 1ull;
    }
    return escolhido;
}

/**
 * Maior logit de cada linha (com `chave_argmax` desempatando pelo menor ID).
 *
 * @tparam VOCAB tamanho do vocabulário
 * @param logits `[M, VOCAB]` FP32
 * @param estado `[M]` zerado; recebe `chave_maior`, `chave_argmax` e `nao_finito`
 * @return void
 * @llmdoc Grid: `(blocos_sorteio(VOCAB), M)`, Block: `(256)`.
 */
template <uint32_t VOCAB>
__global__ __launch_bounds__(256)
void sorteio_maior_m16(const float* __restrict__ logits, EstadoSorteio* estado) {
    const float* z = logits + uint64_t(blockIdx.y) * VOCAB;
    const uint32_t tok0 = blockIdx.x * SORTEIO_POR_GRUPO + threadIdx.x;
    uint32_t maior = 0u, melhor_inv = 0u, ruim = 0u;
    #pragma unroll
    for (uint32_t j = 0u; j < SORTEIO_POR_THREAD; ++j) {
        const uint32_t tk = tok0 + j * 256u;
        if (VOCAB % SORTEIO_POR_GRUPO != 0u && tk >= VOCAB) break;
        const float v = z[tk];
        if (!isfinite(v)) {
            ruim = 1u;
            continue;
        }
        const uint32_t ch = chave_ord_u32_amostragem(v);
        const uint32_t inv = ~tk;
        if (ch > maior || (ch == maior && inv > melhor_inv)) {
            maior = ch;
            melhor_inv = inv;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t oc = __shfl_xor(maior, off, 32);
        const uint32_t oi = __shfl_xor(melhor_inv, off, 32);
        if (oc > maior || (oc == maior && oi > melhor_inv)) {
            maior = oc;
            melhor_inv = oi;
        }
    }
    const uint32_t algum = __builtin_amdgcn_ballot_w32(ruim != 0u);
    if ((threadIdx.x & 31u) == 0u) {
        if (maior != 0u || melhor_inv != 0u) {
            atomicMax(&estado[blockIdx.y].chave_maior, maior);
            atomicMax(&estado[blockIdx.y].chave_argmax,
                      (static_cast<unsigned long long>(maior) << 32) | static_cast<unsigned long long>(melhor_inv));
        }
        if (algum != 0u) atomicOr(&estado[blockIdx.y].nao_finito, 1u);
    }
}

/**
 * Sem cortes, pontua todos os tokens e guarda o melhor; com cortes, lista `(tk, ch)` contíguos e já funde a redução
 * do byte 24 (`shift = 24`) de `top_k` ou `top_p` nas 40 CUs sem `atomicAdd` de LDS.
 *
 * @tparam VOCAB tamanho do vocabulário
 * @param logits `[M, VOCAB]` FP32
 * @param linhas donos das linhas
 * @param estado `[M]` saída de `sorteio_maior_m16`; recebe `melhor` ou `candidatos` + `hist_k_b24` / (`z_tot_u64`, `massa_b24`)
 * @param lista `[M, VOCAB]` uint32 (`[0, VOCAB/2)` = `tk`, `[VOCAB/2, VOCAB)` = `ch` quando `VOCAB <= 262144`)
 * @return void
 * @llmdoc Grid: `(blocos_sorteio(VOCAB), M)`, Block: `(256)`.
 */
template <uint32_t VOCAB>
__global__ __launch_bounds__(256)
void sorteio_candidatos_m16(const float* __restrict__ logits, LinhasSorteio linhas, EstadoSorteio* estado, uint32_t* __restrict__ lista) {
    constexpr bool PARCIAL = VOCAB % SORTEIO_POR_GRUPO != 0u;
    constexpr bool CHAVE_INLINE = (VOCAB <= SORTEIO_VOCAB_CHAVE_INLINE);
    constexpr uint32_t METADE_LISTA = VOCAB / 2u;
    const uint32_t m = blockIdx.y;
    EstadoSorteio& e = estado[m];
    if (e.nao_finito != 0u) return;
    const ParamAmostragemDev p = *linhas.param[linhas.dono(m)];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t tok0 = blockIdx.x * SORTEIO_POR_GRUPO + threadIdx.x;
    const float* z = logits + uint64_t(m) * VOCAB;
    if (!tem_cortes_sorteio(p, VOCAB)) {
        const SorteioDaLinha s = linhas.sorteio(m);
        uint32_t melhor_ch = 0u, melhor_tk = 0u;
        #pragma unroll 1
        for (uint32_t j = 0u; j < SORTEIO_POR_THREAD; ++j) {
            const uint32_t tk = tok0 + j * 256u;
            if (PARCIAL && tk >= VOCAB) break;
            const uint32_t ch = chave_ord_u32_amostragem(pontos_sorteio(s, z[tk], ruido_sorteio(s, tk)));
            if (ch > melhor_ch) {
                melhor_ch = ch;
                melhor_tk = tk;
            }
        }
        uint32_t inv = ~melhor_tk;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint32_t oc = __shfl_xor(melhor_ch, off, 32), oi = __shfl_xor(inv, off, 32);
            if (oc > melhor_ch || (oc == melhor_ch && oi > inv)) {
                melhor_ch = oc;
                inv = oi;
            }
        }
        if (lane == 0u && melhor_ch != 0u) atomicMax(&e.melhor, (static_cast<unsigned long long>(melhor_ch) << 32) | inv);
        return;
    }
    const float max_z = valor_da_chave_sorteio(e.chave_maior);
    const bool tem_topk = (p.top_k > 1u && p.top_k < VOCAB);
    const bool so_topp = (!tem_topk && p.top_p < 1.0f && p.top_p > 0.0f);
    const float janela_p = SORTEIO_JANELA_TOP_P / p.inv_temp;
    const float corte = max_z - (tem_topk ? fmaxf(janela_p, SORTEIO_JANELA_TOP_K) : janela_p);
    float zv[SORTEIO_POR_THREAD];
    uint32_t vivos[SORTEIO_POR_THREAD], total = 0u;
    #pragma unroll
    for (uint32_t j = 0u; j < SORTEIO_POR_THREAD; ++j) {
        const uint32_t tk = tok0 + j * 256u;
        const bool existe = !PARCIAL || tk < VOCAB;
        const float val = existe ? z[tk] : -INFINITY;
        zv[j] = val;
        vivos[j] = __builtin_amdgcn_ballot_w32(existe && val >= corte);
        total += uint32_t(__builtin_popcount(vivos[j]));
    }
    if (total == 0u) return;
    uint32_t base = (lane == 0u) ? atomicAdd(&e.candidatos, total) : 0u;
    base = __builtin_amdgcn_readfirstlane(base);
    uint32_t* const lista_m = lista + uint64_t(m) * VOCAB;
    uint64_t soma_onda_p = 0ull;
    #pragma unroll
    for (uint32_t j = 0u; j < SORTEIO_POR_THREAD; ++j) {
        const uint32_t mascara = vivos[j];
        if (mascara != 0u) {
            const bool passou = ((mascara >> lane) & 1u) != 0u;
            const uint32_t idx = base + __builtin_amdgcn_mbcnt_lo(mascara, 0u);
            const uint32_t ch = passou ? chave_ord_u32_amostragem(zv[j]) : 0u;
            if (passou) {
                if constexpr (CHAVE_INLINE) {
                    if (idx < METADE_LISTA) {
                        lista_m[idx] = tok0 + j * 256u;
                        lista_m[METADE_LISTA + idx] = ch;
                    }
                } else if (idx < VOCAB) {
                    lista_m[idx] = tok0 + j * 256u;
                }
            }
            if constexpr (CHAVE_INLINE) {
                if (tem_topk) {
                    acumular_hist_onda_sorteio(e.hist_k_b24, ch >> 24u, passou);
                } else if (so_topp) {
                    const uint64_t q = passou
                        ? uint64_t(expf((zv[j] - max_z) * p.inv_temp) * SORTEIO_ESCALA_MASSA + 0.5f)
                        : 0ull;
                    soma_onda_p += q;
                    acumular_massa_onda_sorteio(e.massa_b24, ch >> 24u, q, passou && q > 0ull);
                }
            }
            base += uint32_t(__builtin_popcount(mascara));
        }
    }
    if constexpr (CHAVE_INLINE) {
        if (so_topp) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const uint32_t lo = __shfl_xor(uint32_t(soma_onda_p & 0xFFFFFFFFull), off, 32);
                const uint32_t hi = __shfl_xor(uint32_t(soma_onda_p >> 32u), off, 32);
                soma_onda_p += (uint64_t(hi) << 32u) | uint64_t(lo);
            }
            if (lane == 0u && soma_onda_p > 0ull) {
                atomicAdd(&e.z_tot_u64, static_cast<unsigned long long>(soma_onda_p));
            }
        }
    }
}

/**
 * Caminho multi-CTA (`Grid(32, M) × Block(256)`): retorna imediatamente quando `candidatos <= 2048`; quando
 * `candidatos > 2048` (ou fallback de vocabulário inteiro), refina o limiar radix exato (`top_k` e/ou `top_p`) e grava
 * `e.limiar_final` no último CTA.
 *
 * @tparam VOCAB tamanho do vocabulário
 * @param logits `[M, VOCAB]` FP32
 * @param linhas donos das linhas
 * @param estado `[M]` estado parcial da linha
 * @param lista `[M, VOCAB]` uint32 (`tk` + `ch` contíguo na metade alta quando `candidatos <= VOCAB / 2`)
 * @return void
 */
template <uint32_t VOCAB>
__global__ __launch_bounds__(256)
void sorteio_refinar_limiar_m16(const float* __restrict__ logits,
                                LinhasSorteio linhas,
                                EstadoSorteio* estado,
                                const uint32_t* __restrict__ lista) {
    constexpr bool CHAVE_INLINE = (VOCAB <= SORTEIO_VOCAB_CHAVE_INLINE);
    constexpr uint32_t METADE_LISTA = VOCAB / 2u;
    const uint32_t m = blockIdx.y;
    EstadoSorteio& e = estado[m];
    const uint32_t dono = linhas.dono(m);
    const ParamAmostragemDev p = *linhas.param[dono];
    if (!usa_caminho_multi_cta_sorteio(e, p, VOCAB)) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t cand = e.candidatos;
    const uint32_t chave_max = e.chave_maior;
    const float max_z = valor_da_chave_sorteio(chave_max);
    const float inv_t = p.inv_temp;
    const bool tem_topk = (p.top_k > 1u && p.top_k < VOCAB);
    const bool precisa_topp = (p.top_p < 1.0f && p.top_p > 0.0f);
    const bool vocab_inteiro = topk_exige_vocab_inteiro_sorteio(e, p, VOCAB) || (CHAVE_INLINE && cand > METADE_LISTA);
    const bool tem_ch_contiguo = CHAVE_INLINE && !vocab_inteiro && (cand <= METADE_LISTA);
    const float* const z = logits + uint64_t(m) * VOCAB;
    const uint32_t* const lista_m = lista + uint64_t(m) * VOCAB;
    const uint32_t total = vocab_inteiro ? VOCAB : cand;
    const uint32_t passo_grade = gridDim.x * 256u;
    const uint32_t idx0 = blockIdx.x * 256u + tid;

    auto ler_chave = [&](uint32_t i) __attribute__((always_inline)) -> uint32_t {
        if (vocab_inteiro) return chave_ord_u32_amostragem(z[i]);
        if (tem_ch_contiguo) return lista_m[METADE_LISTA + i];
        return chave_ord_u32_amostragem(z[lista_m[i]]);
    };

    uint32_t pref_b24_k = 0u, rest_k_16 = 0u;
    uint32_t pref_b24_p = 0u;
    uint64_t rest_p_16 = 0ull;
    const bool paralelo_topk_16 = CHAVE_INLINE && !vocab_inteiro && tem_topk;
    const bool paralelo_topp_16 = CHAVE_INLINE && !vocab_inteiro && !tem_topk && precisa_topp && (e.z_tot_u64 > 0ull);

    if (paralelo_topk_16) {
        uint32_t rest = p.top_k;
        const uint32_t b24 = escolher_balde_topk_sorteio(e.hist_k_b24, rest);
        pref_b24_k = b24 << 24u;
        rest_k_16 = rest;
        for (uint32_t i = idx0; i < total; i += passo_grade) {
            const uint32_t ch = ler_chave(i);
            acumular_hist_onda_sorteio(e.hist_extra, (ch >> 16u) & 0xFFu, (ch & 0xFF000000u) == pref_b24_k);
        }
    } else if (paralelo_topp_16) {
        const uint64_t z_tot = uint64_t(e.z_tot_u64);
        const double alvo_d = double(p.top_p) * double(z_tot);
        const uint64_t alvo_u = (alvo_d < 1.0) ? 1ull : uint64_t(alvo_d);
        uint64_t rest_p = (alvo_u > z_tot) ? z_tot : alvo_u;
        const uint32_t b24 = escolher_balde_topp_sorteio(e.massa_b24, rest_p);
        pref_b24_p = b24 << 24u;
        rest_p_16 = rest_p;
        for (uint32_t i = idx0; i < total; i += passo_grade) {
            const uint32_t ch = ler_chave(i);
            const bool ok = ((ch & 0xFF000000u) == pref_b24_p);
            const uint64_t q = ok
                ? uint64_t(expf((valor_da_chave_sorteio(ch) - max_z) * inv_t) * SORTEIO_ESCALA_MASSA + 0.5f)
                : 0ull;
            acumular_massa_onda_sorteio(e.massa_extra, (ch >> 16u) & 0xFFu, q, ok);
        }
    }

    __threadfence();
    __syncthreads();
    __shared__ uint32_t lds_ultimo;
    if (tid == 0u) {
        __threadfence();
        const uint32_t t = atomicAdd(&e.ticket, 1u) + 1u;
        if (t == gridDim.x) {
            __threadfence();
            e.ticket = 0u;
            lds_ultimo = 1u;
        } else {
            lds_ultimo = 0u;
        }
    }
    __syncthreads();
    if (lds_ultimo == 0u) return;

    __shared__ union {
        unsigned int hist[256];
        unsigned long long massa_u64[256];
    } lds_balde;
    __shared__ unsigned long long lds_u64[8];
    __shared__ uint32_t lds_limiar;
    __shared__ uint32_t lds_rest;
    __shared__ unsigned long long lds_alvo_u64;

    uint32_t limiar_k = 0u;
    if (tem_topk) {
        int shift_ini = 24;
        if (paralelo_topk_16) {
            if (tid == 0u) {
                uint32_t rest = rest_k_16;
                const uint32_t b16 = escolher_balde_topk_sorteio(e.hist_extra, rest);
                lds_limiar = pref_b24_k | (b16 << 16u);
                lds_rest = rest;
            }
            __syncthreads();
            shift_ini = 8;
        } else {
            if (tid == 0u) {
                lds_limiar = 0u;
                lds_rest = p.top_k;
            }
            __syncthreads();
        }
        for (int shift = shift_ini; shift >= 0; shift -= 8) {
            lds_balde.hist[tid] = 0u;
            __syncthreads();
            const uint32_t pref = lds_limiar;
            const uint32_t masc = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
            for (uint32_t i = tid; i < total; i += 256u) {
                const uint32_t ch = ler_chave(i);
                acumular_hist_onda_sorteio(lds_balde.hist, (ch >> shift) & 0xFFu, (ch & masc) == pref);
            }
            __syncthreads();
            if (tid == 0u) {
                uint32_t rest = lds_rest;
                const uint32_t escolhido = escolher_balde_topk_sorteio(lds_balde.hist, rest);
                lds_limiar = pref | (escolhido << shift);
                lds_rest = rest;
            }
            __syncthreads();
        }
        limiar_k = lds_limiar;
        if (limiar_k > chave_max) limiar_k = chave_max;
    }

    uint32_t limiar_final = limiar_k;
    if (precisa_topp) {
        if (paralelo_topp_16) {
            if (tid == 0u) {
                uint64_t rest_p = rest_p_16;
                const uint32_t b16 = escolher_balde_topp_sorteio(e.massa_extra, rest_p);
                lds_limiar = pref_b24_p | (b16 << 16u);
                lds_alvo_u64 = static_cast<unsigned long long>(rest_p);
            }
            __syncthreads();
            for (int shift = 8; shift >= 0; shift -= 8) {
                lds_balde.massa_u64[tid] = 0ull;
                __syncthreads();
                const uint32_t pref = lds_limiar;
                const uint32_t masc = (0xFFFFFFFFu << (shift + 8));
                for (uint32_t i = tid; i < total; i += 256u) {
                    const uint32_t ch = ler_chave(i);
                    const bool ok = ((ch & masc) == pref);
                    const uint64_t q = ok
                        ? uint64_t(expf((valor_da_chave_sorteio(ch) - max_z) * inv_t) * SORTEIO_ESCALA_MASSA + 0.5f)
                        : 0ull;
                    acumular_massa_onda_sorteio(lds_balde.massa_u64, (ch >> shift) & 0xFFu, q, ok);
                }
                __syncthreads();
                if (tid == 0u) {
                    uint64_t rest_p = uint64_t(lds_alvo_u64);
                    const uint32_t escolhido = escolher_balde_topp_sorteio(lds_balde.massa_u64, rest_p);
                    lds_limiar = pref | (escolhido << shift);
                    lds_alvo_u64 = static_cast<unsigned long long>(rest_p);
                }
                __syncthreads();
            }
            if (lds_limiar > limiar_final) limiar_final = lds_limiar;
            if (limiar_final > chave_max) limiar_final = chave_max;
        } else {
            uint64_t soma_loc = 0ull;
            for (uint32_t i = tid; i < total; i += 256u) {
                const uint32_t ch = ler_chave(i);
                if (ch >= limiar_k) {
                    soma_loc += uint64_t(expf((valor_da_chave_sorteio(ch) - max_z) * inv_t) * SORTEIO_ESCALA_MASSA + 0.5f);
                }
            }
            const uint64_t z_tot_u64 = reduzir_soma_u64_cta_256(soma_loc, lds_u64);
            if (z_tot_u64 > 0ull) {
                if (tid == 0u) {
                    lds_limiar = 0u;
                    const double alvo_d = double(p.top_p) * double(z_tot_u64);
                    const uint64_t alvo_u = (alvo_d < 1.0) ? 1ull : uint64_t(alvo_d);
                    lds_alvo_u64 = static_cast<unsigned long long>((alvo_u > z_tot_u64) ? z_tot_u64 : alvo_u);
                }
                __syncthreads();
                for (int shift = 24; shift >= 0; shift -= 8) {
                    lds_balde.massa_u64[tid] = 0ull;
                    __syncthreads();
                    const uint32_t pref = lds_limiar;
                    const uint32_t masc = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
                    for (uint32_t i = tid; i < total; i += 256u) {
                        const uint32_t ch = ler_chave(i);
                        const bool ok = (ch >= limiar_k) && ((ch & masc) == pref);
                        const uint64_t q = ok
                            ? uint64_t(expf((valor_da_chave_sorteio(ch) - max_z) * inv_t) * SORTEIO_ESCALA_MASSA + 0.5f)
                            : 0ull;
                        acumular_massa_onda_sorteio(lds_balde.massa_u64, (ch >> shift) & 0xFFu, q, ok);
                    }
                    __syncthreads();
                    if (tid == 0u) {
                        uint64_t rest_p = uint64_t(lds_alvo_u64);
                        const uint32_t escolhido = escolher_balde_topp_sorteio(lds_balde.massa_u64, rest_p);
                        lds_limiar = pref | (escolhido << shift);
                        lds_alvo_u64 = static_cast<unsigned long long>(rest_p);
                    }
                    __syncthreads();
                }
                if (lds_limiar > limiar_final) limiar_final = lds_limiar;
                if (limiar_final > chave_max) limiar_final = chave_max;
            }
        }
    }
    if (tid == 0u) {
        e.limiar_final = limiar_final;
    }
}

/**
 * Caminho multi-CTA (`Grid(32, M) × Block(256)`): retorna imediatamente quando `candidatos <= 2048`; quando
 * `candidatos > 2048` (ou fallback de vocabulário inteiro), pontua Gumbel em paralelo para `ch >= e.limiar_final` e
 * reduz em `e.melhor` via `atomicMax` com desempate estrito pelo menor token (`~tk`).
 *
 * @tparam VOCAB tamanho do vocabulário
 * @param logits `[M, VOCAB]` FP32
 * @param linhas donos das linhas
 * @param estado `[M]` estado com `limiar_final` pronto
 * @param lista `[M, VOCAB]` uint32 (`tk` + `ch` contíguo na metade alta)
 * @return void
 */
template <uint32_t VOCAB>
__global__ __launch_bounds__(256)
void sorteio_pontuar_final_m16(const float* __restrict__ logits,
                               LinhasSorteio linhas,
                               EstadoSorteio* estado,
                               const uint32_t* __restrict__ lista) {
    constexpr bool CHAVE_INLINE = (VOCAB <= SORTEIO_VOCAB_CHAVE_INLINE);
    constexpr uint32_t METADE_LISTA = VOCAB / 2u;
    const uint32_t m = blockIdx.y;
    EstadoSorteio& e = estado[m];
    const uint32_t dono = linhas.dono(m);
    const ParamAmostragemDev p = *linhas.param[dono];
    if (!usa_caminho_multi_cta_sorteio(e, p, VOCAB)) return;

    const uint32_t cand = e.candidatos;
    const uint32_t limiar = e.limiar_final;
    const bool vocab_inteiro = topk_exige_vocab_inteiro_sorteio(e, p, VOCAB) || (CHAVE_INLINE && cand > METADE_LISTA);
    const bool tem_ch_contiguo = CHAVE_INLINE && !vocab_inteiro && (cand <= METADE_LISTA);
    const float* const z = logits + uint64_t(m) * VOCAB;
    const uint32_t* const lista_m = lista + uint64_t(m) * VOCAB;
    const uint32_t total = vocab_inteiro ? VOCAB : cand;
    const uint64_t pos_abs = p.pos_base + uint64_t(m - linhas.primeira[dono]);
    const float inv_t = p.inv_temp;

    uint32_t melhor_ch = 0u, melhor_inv = 0u;
    bool tem_cand = false;
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < total; i += gridDim.x * 256u) {
        const uint32_t tk = vocab_inteiro ? i : lista_m[i];
        const uint32_t ch = vocab_inteiro
            ? chave_ord_u32_amostragem(z[tk])
            : (tem_ch_contiguo ? lista_m[METADE_LISTA + i] : chave_ord_u32_amostragem(z[tk]));
        if (ch < limiar) continue;
        const float z_val = valor_da_chave_sorteio(ch);
        const float u = philox_u01(p.seed, pos_abs, 0u, tk);
        const float sc = fmaf(z_val, inv_t, -logf(-logf(u)));
        const uint32_t ch_gumbel = chave_ord_u32_amostragem(sc);
        const uint32_t inv = ~tk;
        if (!tem_cand || ch_gumbel > melhor_ch || (ch_gumbel == melhor_ch && inv > melhor_inv)) {
            melhor_ch = ch_gumbel;
            melhor_inv = inv;
            tem_cand = true;
        }
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t ativos = __builtin_amdgcn_ballot_w32(tem_cand);
    if (ativos != 0u) {
        if (!tem_cand) {
            melhor_ch = 0u;
            melhor_inv = 0u;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint32_t oc = __shfl_xor(melhor_ch, off, 32);
            const uint32_t oi = __shfl_xor(melhor_inv, off, 32);
            if (oc > melhor_ch || (oc == melhor_ch && oi > melhor_inv)) {
                melhor_ch = oc;
                melhor_inv = oi;
            }
        }
        if (lane == 0u) {
            atomicMax(&e.melhor, (static_cast<unsigned long long>(melhor_ch) << 32) |
                                 static_cast<unsigned long long>(melhor_inv));
        }
    }
}

/**
 * Fecha a escolha de cada linha (resolvendo `candidatos <= 2048` inteiramente em LDS de `~18 KiB` sem `atomicAdd`
 * colidente nem releitura de `logits[tk]`, ou colhendo `e.melhor` do caminho multi-CTA) e zera `estado[m]`.
 *
 * @tparam VOCAB tamanho do vocabulário
 * @param logits `[M, VOCAB]` FP32
 * @param linhas donos das linhas
 * @param estado `[M]` redução das etapas anteriores
 * @param lista `[M, VOCAB]` uint32 tokens e chaves listados
 * @param token_out `[M]` int32 token escolhido; `-1` com logit não finito
 * @return void
 * @llmdoc Grid: `(M)`, Block: `(256)`.
 */
template <uint32_t VOCAB>
__global__ __launch_bounds__(256)
void sorteio_escolher_m16(const float* __restrict__ logits, LinhasSorteio linhas, EstadoSorteio* estado,
                          const uint32_t* __restrict__ lista, int32_t* __restrict__ token_out) {
    constexpr bool CHAVE_INLINE = (VOCAB <= SORTEIO_VOCAB_CHAVE_INLINE);
    constexpr uint32_t METADE_LISTA = VOCAB / 2u;
    __shared__ uint32_t s_tk[SORTEIO_LIMIAR_LDS];
    __shared__ uint32_t s_ch[SORTEIO_LIMIAR_LDS];
    __shared__ union {
        unsigned int hist[256];
        unsigned long long massa_u64[256];
    } lds_balde;
    __shared__ float lds_v[8];
    __shared__ int32_t lds_id[8];
    __shared__ unsigned long long lds_u64[8];
    __shared__ uint32_t lds_limiar;
    __shared__ uint32_t lds_rest;
    __shared__ unsigned long long lds_alvo_u64;

    const uint32_t tid = threadIdx.x;
    const uint32_t m = blockIdx.x;
    EstadoSorteio& e = estado[m];
    const uint32_t dono = linhas.dono(m);
    const ParamAmostragemDev p = *linhas.param[dono];
    const uint64_t pos_abs = p.pos_base + uint64_t(m - linhas.primeira[dono]);
    int32_t tok = -1;

    if (e.nao_finito == 0u) {
        const int32_t argmax_id = int32_t(~uint32_t(e.chave_argmax));
        if (!tem_cortes_sorteio(p, VOCAB)) {
            tok = int32_t(~uint32_t(e.melhor));
        } else if (usa_caminho_multi_cta_sorteio(e, p, VOCAB)) {
            const unsigned long long mel = e.melhor;
            tok = (mel != 0ull) ? int32_t(~uint32_t(mel)) : argmax_id;
        } else {
            const uint32_t cand = e.candidatos;
            const uint32_t chave_max = e.chave_maior;
            const float max_z = valor_da_chave_sorteio(chave_max);
            const float inv_t = p.inv_temp;
            const float* const z = logits + uint64_t(m) * VOCAB;
            const uint32_t* const lista_m = lista + uint64_t(m) * VOCAB;

            for (uint32_t i = tid; i < cand; i += 256u) {
                const uint32_t tk = lista_m[i];
                s_tk[i] = tk;
                s_ch[i] = CHAVE_INLINE ? lista_m[METADE_LISTA + i] : chave_ord_u32_amostragem(z[tk]);
            }
            __syncthreads();

            const bool tem_topk = (p.top_k > 1u && p.top_k < VOCAB);
            const bool precisa_topp = (p.top_p < 1.0f && p.top_p > 0.0f);
            uint32_t limiar_k = 0u;

            if (tem_topk) {
                int shift_ini = 24;
                if constexpr (CHAVE_INLINE) {
                    if (tid == 0u) {
                        uint32_t rest = p.top_k;
                        const uint32_t b24 = escolher_balde_topk_sorteio(e.hist_k_b24, rest);
                        lds_limiar = b24 << 24u;
                        lds_rest = rest;
                    }
                    __syncthreads();
                    shift_ini = 16;
                } else {
                    if (tid == 0u) {
                        lds_limiar = 0u;
                        lds_rest = p.top_k;
                    }
                    __syncthreads();
                }
                for (int shift = shift_ini; shift >= 0; shift -= 8) {
                    lds_balde.hist[tid] = 0u;
                    __syncthreads();
                    const uint32_t pref = lds_limiar;
                    const uint32_t masc = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
                    for (uint32_t i = tid; i < cand; i += 256u) {
                        const uint32_t ch = s_ch[i];
                        acumular_hist_onda_sorteio(lds_balde.hist, (ch >> shift) & 0xFFu, (ch & masc) == pref);
                    }
                    __syncthreads();
                    if (tid == 0u) {
                        uint32_t rest = lds_rest;
                        const uint32_t escolhido = escolher_balde_topk_sorteio(lds_balde.hist, rest);
                        lds_limiar = pref | (escolhido << shift);
                        lds_rest = rest;
                    }
                    __syncthreads();
                }
                limiar_k = lds_limiar;
                if (limiar_k > chave_max) limiar_k = chave_max;
            }

            uint32_t limiar_final = limiar_k;
            if (precisa_topp) {
                const bool usar_b24_fundido = CHAVE_INLINE && !tem_topk;
                uint64_t z_tot_u64 = 0ull;
                if (usar_b24_fundido) {
                    z_tot_u64 = uint64_t(e.z_tot_u64);
                } else {
                    uint64_t soma_loc = 0ull;
                    for (uint32_t i = tid; i < cand; i += 256u) {
                        const uint32_t ch = s_ch[i];
                        if (ch >= limiar_k) {
                            soma_loc += uint64_t(expf((valor_da_chave_sorteio(ch) - max_z) * inv_t) * SORTEIO_ESCALA_MASSA + 0.5f);
                        }
                    }
                    z_tot_u64 = reduzir_soma_u64_cta_256(soma_loc, lds_u64);
                }
                if (z_tot_u64 > 0ull) {
                    int shift_ini = 24;
                    if (usar_b24_fundido) {
                        if (tid == 0u) {
                            const double alvo_d = double(p.top_p) * double(z_tot_u64);
                            const uint64_t alvo_u = (alvo_d < 1.0) ? 1ull : uint64_t(alvo_d);
                            uint64_t rest_p = (alvo_u > z_tot_u64) ? z_tot_u64 : alvo_u;
                            const uint32_t b24 = escolher_balde_topp_sorteio(e.massa_b24, rest_p);
                            lds_limiar = b24 << 24u;
                            lds_alvo_u64 = static_cast<unsigned long long>(rest_p);
                        }
                        __syncthreads();
                        shift_ini = 16;
                    } else {
                        if (tid == 0u) {
                            lds_limiar = 0u;
                            const double alvo_d = double(p.top_p) * double(z_tot_u64);
                            const uint64_t alvo_u = (alvo_d < 1.0) ? 1ull : uint64_t(alvo_d);
                            lds_alvo_u64 = static_cast<unsigned long long>((alvo_u > z_tot_u64) ? z_tot_u64 : alvo_u);
                        }
                        __syncthreads();
                    }
                    for (int shift = shift_ini; shift >= 0; shift -= 8) {
                        lds_balde.massa_u64[tid] = 0ull;
                        __syncthreads();
                        const uint32_t pref = lds_limiar;
                        const uint32_t masc = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
                        for (uint32_t i = tid; i < cand; i += 256u) {
                            const uint32_t ch = s_ch[i];
                            const bool ok = (ch >= limiar_k) && ((ch & masc) == pref);
                            const uint64_t q = ok
                                ? uint64_t(expf((valor_da_chave_sorteio(ch) - max_z) * inv_t) * SORTEIO_ESCALA_MASSA + 0.5f)
                                : 0ull;
                            acumular_massa_onda_sorteio(lds_balde.massa_u64, (ch >> shift) & 0xFFu, q, ok);
                        }
                        __syncthreads();
                        if (tid == 0u) {
                            uint64_t rest_p = uint64_t(lds_alvo_u64);
                            const uint32_t escolhido = escolher_balde_topp_sorteio(lds_balde.massa_u64, rest_p);
                            lds_limiar = pref | (escolhido << shift);
                            lds_alvo_u64 = static_cast<unsigned long long>(rest_p);
                        }
                        __syncthreads();
                    }
                    if (lds_limiar > limiar_final) limiar_final = lds_limiar;
                    if (limiar_final > chave_max) limiar_final = chave_max;
                }
            }

            float best_s = -INFINITY;
            int32_t best_i = -1;
            for (uint32_t i = tid; i < cand; i += 256u) {
                const uint32_t ch = s_ch[i];
                if (ch < limiar_final) continue;
                const uint32_t tk = s_tk[i];
                const float z_val = valor_da_chave_sorteio(ch);
                const float u = philox_u01(p.seed, pos_abs, 0u, tk);
                const float sc = fmaf(z_val, inv_t, -logf(-logf(u)));
                if (sc > best_s || (sc == best_s && (best_i < 0 || int32_t(tk) < best_i))) {
                    best_s = sc;
                    best_i = int32_t(tk);
                }
            }
            const int32_t esc = reduzir_max_cta_256(best_s, best_i, lds_v, lds_id);
            tok = (esc >= 0) ? esc : argmax_id;
        }
    }
    __syncthreads();
    e.hist_k_b24[tid] = 0u;
    e.massa_b24[tid] = 0ull;
    e.hist_extra[tid] = 0u;
    e.massa_extra[tid] = 0ull;
    if (tid == 0u) {
        token_out[m] = tok;
        e.chave_maior = 0u;
        e.nao_finito = 0u;
        e.candidatos = 0u;
        e.limiar_final = 0u;
        e.melhor = 0ull;
        e.z_tot_u64 = 0ull;
        e.chave_argmax = 0ull;
        e.ticket = 0u;
        e.reservado = 0u;
    }
}

/**
 * Enfileira o sorteio de todas as linhas de `linhas` sobre os logits do vocabulário inteiro.
 *
 * @tparam VOCAB tamanho do vocabulário
 * @tparam Checar `void(const char*)`
 * @param logits `[linhas.total, VOCAB]` FP32
 * @param linhas donos das linhas, com ao menos um pedido
 * @param estado `[linhas.total]` zerado antes do primeiro uso
 * @param lista `[linhas.total, VOCAB]` uint32 de rascunho
 * @param token_out `[linhas.total]` int32 tokens escolhidos
 * @param fluxo fluxo HIP, em execução ou em captura
 * @param checar confere o lançamento que acabou de sair
 * @return void
 */
template <uint32_t VOCAB, class Checar>
inline void lancar_sorteio(const float* logits, const LinhasSorteio& linhas, EstadoSorteio* estado, uint32_t* lista,
                           int32_t* token_out, hipStream_t fluxo, Checar&& checar) {
    const dim3 grade(blocos_sorteio(VOCAB), linhas.total);
    const dim3 grade_refino(SORTEIO_CTAS_REFINO, linhas.total);
    hipLaunchKernelGGL((sorteio_maior_m16<VOCAB>), grade, dim3(256u), 0, fluxo, logits, estado);
    checar("sorteio_maior_m16");
    hipLaunchKernelGGL((sorteio_candidatos_m16<VOCAB>), grade, dim3(256u), 0, fluxo, logits, linhas, estado, lista);
    checar("sorteio_candidatos_m16");
    hipLaunchKernelGGL((sorteio_refinar_limiar_m16<VOCAB>), grade_refino, dim3(256u), 0, fluxo, logits, linhas, estado, lista);
    checar("sorteio_refinar_limiar_m16");
    hipLaunchKernelGGL((sorteio_pontuar_final_m16<VOCAB>), grade_refino, dim3(256u), 0, fluxo, logits, linhas, estado, lista);
    checar("sorteio_pontuar_final_m16");
    hipLaunchKernelGGL((sorteio_escolher_m16<VOCAB>), dim3(linhas.total), dim3(256u), 0, fluxo, logits, linhas, estado, lista,
                       token_out);
    checar("sorteio_escolher_m16");
}

}  // namespace megakernel::amostragem
