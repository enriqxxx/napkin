/**
 * Log-probabilidades dos tokens mais prováveis de uma posição, calculadas 100% na GPU (`184 B` D2H) ou em referência
 * no HOST a partir dos logits do alvo.
 *
 * Responsabilidades:
 * - normalizar os logits (`log-softmax` IEEE-754 em `double`, sem temperatura nem cortes);
 * - escolher os `k` (`1..20`) maiores, com desempate estrito pelo menor ID `(z_a > z_b) || (z_a == z_b && id_a < id_b)`,
 *   a mesma regra do argmax da cabeça;
 * - consolidar o resultado na GPU em `PacoteLogprobsGPU` (`184 B`) via `lancar_logprobs_topk_gpu_m16<VOCAB>` (`80` CTAs
 *   × `256` threads, último CTA por `ticket_dev` zerado ao final) e formatar o campo ` logprobs=<id>:<valor>,...`
 *   no HOST por `formatar_pacote_logprobs_gpu` sem copiar `VOCAB * 4 B` (`~1 MB`) por token.
 *
 * @package megakernel.host_win
 * @llmdoc Os tipos POD (`PacoteLogprobsGPU`, `ParcialLogprobsGPU`, `BLOCOS_LOGPROBS_GPU`), `formatar_pacote_logprobs_gpu`
 *   e `montar_campo_logprobs` compilam em C++ puro; o kernel e `lancar_logprobs_topk_gpu_m16` são expostos sob
 *   `#if defined(__HIPCC__)`.
 */
#pragma once

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace megakernel::host_win {

/** Quantidade fixa de CTAs (`2` por WGP em `gfx1151`) para redução `log-softmax` FP64 + `top-k` na GPU. */
inline constexpr uint32_t BLOCOS_LOGPROBS_GPU = 80u;

/** Pacote compacto de `184 B` produzido na GPU com o normalizador FP64, o logit escolhido e os até `20` maiores logits. */
struct alignas(8) PacoteLogprobsGPU {
    double normalizador;
    float logit_escolhido;
    uint32_t nao_finito;
    int32_t top_ids[20];
    float top_logits[20];
    uint32_t k_calculado;
    uint32_t pad_;
};
static_assert(sizeof(PacoteLogprobsGPU) == 184u, "PacoteLogprobsGPU must have 184 bytes");

/** Resultado parcial por CTA de `lancar_logprobs_topk_gpu_m16` (`BLOCOS_LOGPROBS_GPU` entradas em VRAM). */
struct alignas(8) ParcialLogprobsGPU {
    double soma_exp;
    float max_z;
    uint32_t nao_finito;
    int32_t top_ids[20];
    float top_logits[20];
};

/**
 * Formata um `PacoteLogprobsGPU` (`184 B` copiados da GPU) no campo ` logprobs=<escolhido>:<lp>,<id1>:<lp1>,...`.
 *
 * @param pct pacote de `184 B` produzido por `lancar_logprobs_topk_gpu_m16`
 * @param escolhido ID do token devolvido na resposta
 * @param k quantidade dos mais prováveis solicitada (`1..20` e `<= vocabulario`)
 * @param vocabulario tamanho do vocabulário
 * @return std::string campo ` logprobs=...` pronto para anexar à linha do protocolo
 * @throws std::runtime_error parâmetros fora do contrato ou logits não finitos sinalizados pela GPU
 * @llmdoc Preserva exatamente a formatação `%.9g` sobre `double(logit) - pct.normalizador` de `montar_campo_logprobs`.
 */
inline std::string formatar_pacote_logprobs_gpu(const PacoteLogprobsGPU& pct,
                                                int32_t escolhido,
                                                uint32_t k,
                                                size_t vocabulario) {
    if (escolhido < 0 || size_t(escolhido) >= vocabulario || k < 1u || k > 20u || k > vocabulario ||
        pct.k_calculado < k) {
        throw std::runtime_error("logprobs request outside the contract");
    }
    if (pct.nao_finito != 0u || !std::isfinite(pct.normalizador) || !std::isfinite(pct.logit_escolhido)) {
        throw std::runtime_error("non-finite logits while computing logprobs");
    }
    std::string campo = " logprobs=";
    const auto acrescentar = [&](int32_t id, float logit) {
        if (id < 0 || size_t(id) >= vocabulario || !std::isfinite(logit)) {
            throw std::runtime_error("non-finite or invalid top-k entry while formatting GPU logprobs");
        }
        char texto[48];
        std::snprintf(texto, sizeof(texto), "%d:%.9g", id, double(logit) - pct.normalizador);
        campo += texto;
    };
    acrescentar(escolhido, pct.logit_escolhido);
    for (uint32_t i = 0u; i < k; ++i) {
        campo += ',';
        acrescentar(pct.top_ids[i], pct.top_logits[i]);
    }
    return campo;
}

#if defined(__HIPCC__)

/**
 * Compara dois pares `(logit, id)` pela ordem estrita `(z_a > z_b) || (z_a == z_b && id_a < id_b)`.
 *
 * @param z_a logit candidato
 * @param id_a ID candidato (`< 0` representa vazio)
 * @param z_b logit atual
 * @param id_b ID atual (`< 0` representa vazio)
 * @return bool verdadeiro se `(z_a, id_a)` precede estritamente `(z_b, id_b)`
 */
__device__ __forceinline__ bool melhor_par_logprobs_gpu(float z_a, int32_t id_a, float z_b, int32_t id_b) {
    if (id_a < 0) return false;
    if (id_b < 0) return true;
    return (z_a > z_b) || (z_a == z_b && id_a < id_b);
}

/**
 * Reduz o melhor par `(z, id)` entre as 256 threads do CTA em LDS com desempate pelo menor ID.
 *
 * @param z_loc melhor logit da thread
 * @param id_loc melhor ID da thread (`-1` se vazia)
 * @param lds_z scratch LDS `float[8]`
 * @param lds_id scratch LDS `int32_t[8]`
 * @param z_out recebe o maior logit reduzido
 * @param id_out recebe o ID vencedor (`-1` se todos vazios)
 * @return void
 */
__device__ __forceinline__ void reduzir_max_par_logprobs_cta_256(float z_loc,
                                                                 int32_t id_loc,
                                                                 float (&lds_z)[8],
                                                                 int32_t (&lds_id)[8],
                                                                 float& z_out,
                                                                 int32_t& id_out) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float oz = __shfl_xor(z_loc, off, 32);
        const int32_t oid = __shfl_xor(id_loc, off, 32);
        if (melhor_par_logprobs_gpu(oz, oid, z_loc, id_loc)) {
            z_loc = oz;
            id_loc = oid;
        }
    }
    if (lane == 0u) {
        lds_z[wave] = z_loc;
        lds_id[wave] = id_loc;
    }
    __syncthreads();
    if (tid == 0u) {
        float bz = -INFINITY;
        int32_t bid = -1;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (melhor_par_logprobs_gpu(lds_z[w], lds_id[w], bz, bid)) {
                bz = lds_z[w];
                bid = lds_id[w];
            }
        }
        lds_z[0] = bz;
        lds_id[0] = bid;
    }
    __syncthreads();
    z_out = lds_z[0];
    id_out = lds_id[0];
    __syncthreads();
}

/**
 * Reduz uma soma FP64 IEEE-754 determinística entre as 256 threads do CTA em ordem fixa de lanes/waves.
 *
 * @param val parcela FP64 da thread
 * @param lds_d scratch LDS `double[8]`
 * @return double soma reduzida (válida em `threadIdx.x == 0`)
 */
__device__ __forceinline__ double reduzir_soma_fp64_logprobs_cta_256(double val, double (&lds_d)[8]) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const int lo = __shfl_xor(__double2loint(val), off, 32);
        const int hi = __shfl_xor(__double2hiint(val), off, 32);
        val += __hiloint2double(hi, lo);
    }
    if (lane == 0u) lds_d[wave] = val;
    __syncthreads();
    double soma = 0.0;
    if (tid == 0u) {
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) soma += lds_d[w];
    }
    __syncthreads();
    return soma;
}

/**
 * Kernel `Grid(BLOCOS_LOGPROBS_GPU) × Block(256)` que calcula `log-softmax` IEEE-754 em FP64 + `top-k` (`k <= 20`)
 * com desempate estrito pelo menor ID e consolida `PacoteLogprobsGPU` (`184 B`) no último CTA.
 *
 * @tparam VOCAB tamanho do vocabulário
 * @param logits_dev `[VOCAB]` FP32 na GPU
 * @param token_escolhido_dev ponteiro opcional `int32_t` na GPU (tem precedência quando não nulo)
 * @param token_escolhido_fixo ID do token escolhido no host quando `token_escolhido_dev == nullptr`
 * @param k quantidade de maiores logits (`1..20`)
 * @param parcial_dev `[BLOCOS_LOGPROBS_GPU]` scratch em VRAM
 * @param ticket_dev contador atômico `uint32_t` pré-zerado (deixado em `0` pelo último CTA)
 * @param out_dev destino `PacoteLogprobsGPU` (`184 B`)
 * @return void
 */
template <uint32_t VOCAB>
__global__ __launch_bounds__(256)
void calcular_logprobs_topk_gpu_m16_kernel(const float* __restrict__ logits_dev,
                                           const int32_t* __restrict__ token_escolhido_dev,
                                           int32_t token_escolhido_fixo,
                                           uint32_t k,
                                           ParcialLogprobsGPU* __restrict__ parcial_dev,
                                           uint32_t* __restrict__ ticket_dev,
                                           PacoteLogprobsGPU* __restrict__ out_dev) {
    __shared__ float lds_z[8];
    __shared__ int32_t lds_id[8];
    __shared__ double lds_d[8];
    __shared__ uint32_t lds_nfin;
    __shared__ uint32_t lds_ultimo;

    const uint32_t tid = threadIdx.x;
    const uint32_t cta = blockIdx.x;
    const uint32_t passo_cta = BLOCOS_LOGPROBS_GPU * 256u;
    const uint32_t ini_thread = cta * 256u + tid;
    const uint32_t k_ef = (k > 20u) ? 20u : ((k > VOCAB) ? VOCAB : k);

    if (tid == 0u) lds_nfin = 0u;
    __syncthreads();

    // Passada 1 sobre a partição disjunta da thread: maior logit local + detecção de não-finito.
    float best_z = -INFINITY;
    int32_t best_id = -1;
    uint32_t nfin_loc = 0u;
    for (uint32_t idx = ini_thread; idx < VOCAB; idx += passo_cta) {
        const float z = logits_dev[idx];
        if (!isfinite(z)) {
            nfin_loc = 1u;
        } else if (melhor_par_logprobs_gpu(z, int32_t(idx), best_z, best_id)) {
            best_z = z;
            best_id = int32_t(idx);
        }
    }
    if (nfin_loc != 0u) atomicOr(&lds_nfin, 1u);
    float max_cta = -INFINITY;
    int32_t argmax_cta = -1;
    reduzir_max_par_logprobs_cta_256(best_z, best_id, lds_z, lds_id, max_cta, argmax_cta);

    ParcialLogprobsGPU& parc = parcial_dev[cta];
    if (lds_nfin != 0u || argmax_cta < 0 || !isfinite(max_cta)) {
        if (tid == 0u) {
            parc.soma_exp = 0.0;
            parc.max_z = -INFINITY;
            parc.nao_finito = 1u;
            for (uint32_t r = 0u; r < 20u; ++r) {
                parc.top_ids[r] = -1;
                parc.top_logits[r] = -INFINITY;
            }
        }
    } else {
        // Passada 2: soma FP64 IEEE-754 de exp(double(z) - double(max_cta)).
        const double max_cta_d = double(max_cta);
        double soma_loc = 0.0;
        for (uint32_t idx = ini_thread; idx < VOCAB; idx += passo_cta) {
            soma_loc += exp(double(logits_dev[idx]) - max_cta_d);
        }
        const double soma_cta = reduzir_soma_fp64_logprobs_cta_256(soma_loc, lds_d);
        if (tid == 0u) {
            parc.soma_exp = soma_cta;
            parc.max_z = max_cta;
            parc.nao_finito = 0u;
        }

        // Extração exata dos k_ef maiores na união das 256 partições disjuntas: a cada passo apenas a única thread
        // dona de win_id recalcula seu próximo máximo estritamente após (win_z, win_id).
        for (uint32_t r = 0u; r < k_ef; ++r) {
            float win_z = -INFINITY;
            int32_t win_id = -1;
            if (r == 0u) {
                win_z = max_cta;
                win_id = argmax_cta;
            } else {
                reduzir_max_par_logprobs_cta_256(best_z, best_id, lds_z, lds_id, win_z, win_id);
            }
            if (tid == 0u) {
                parc.top_ids[r] = win_id;
                parc.top_logits[r] = win_z;
            }
            if (win_id >= 0 && best_id == win_id) {
                float prox_z = -INFINITY;
                int32_t prox_id = -1;
                for (uint32_t idx = ini_thread; idx < VOCAB; idx += passo_cta) {
                    const float z = logits_dev[idx];
                    const int32_t id = int32_t(idx);
                    if (melhor_par_logprobs_gpu(win_z, win_id, z, id) &&
                        melhor_par_logprobs_gpu(z, id, prox_z, prox_id)) {
                        prox_z = z;
                        prox_id = id;
                    }
                }
                best_z = prox_z;
                best_id = prox_id;
            }
            __syncthreads();
        }
        if (tid == 0u) {
            for (uint32_t r = k_ef; r < 20u; ++r) {
                parc.top_ids[r] = -1;
                parc.top_logits[r] = -INFINITY;
            }
        }
    }

    __threadfence();
    if (tid == 0u) {
        const uint32_t t = atomicAdd(ticket_dev, 1u) + 1u;
        if (t == BLOCOS_LOGPROBS_GPU) {
            *ticket_dev = 0u;
            lds_ultimo = 1u;
        } else {
            lds_ultimo = 0u;
        }
    }
    __syncthreads();
    if (lds_ultimo == 0u) return;

    // Último CTA: verifica finitude de todos os 80 parciais, combina log-sum-exp FP64 e faz merge 80-way do top-k.
    const bool ativo_80 = (tid < BLOCOS_LOGPROBS_GPU);
    const uint32_t nfin_b = ativo_80 ? parcial_dev[tid].nao_finito : 0u;
    if (tid == 0u) lds_nfin = 0u;
    __syncthreads();
    if (nfin_b != 0u) atomicOr(&lds_nfin, 1u);
    __syncthreads();

    const int32_t esc = token_escolhido_dev ? token_escolhido_dev[0] : token_escolhido_fixo;
    const bool esc_valido = (esc >= 0 && uint32_t(esc) < VOCAB);
    if (lds_nfin != 0u || !esc_valido || k_ef == 0u) {
        if (tid == 0u) {
            out_dev->normalizador = NAN;
            out_dev->logit_escolhido = NAN;
            out_dev->nao_finito = 1u;
            for (uint32_t r = 0u; r < 20u; ++r) {
                out_dev->top_ids[r] = -1;
                out_dev->top_logits[r] = -INFINITY;
            }
            out_dev->k_calculado = 0u;
            out_dev->pad_ = 0u;
        }
        return;
    }

    float max_global = -INFINITY;
    int32_t cta_dummy = -1;
    reduzir_max_par_logprobs_cta_256(
        ativo_80 ? parcial_dev[tid].max_z : -INFINITY,
        ativo_80 ? int32_t(tid) : -1,
        lds_z, lds_id, max_global, cta_dummy);

    const double parcela_s = ativo_80
        ? (parcial_dev[tid].soma_exp * exp(double(parcial_dev[tid].max_z) - double(max_global)))
        : 0.0;
    const double soma_global = reduzir_soma_fp64_logprobs_cta_256(parcela_s, lds_d);

    uint32_t cursor = 0u;
    for (uint32_t r = 0u; r < k_ef; ++r) {
        float cand_z = -INFINITY;
        int32_t cand_id = -1;
        if (ativo_80 && cursor < k_ef) {
            cand_id = parcial_dev[tid].top_ids[cursor];
            cand_z = parcial_dev[tid].top_logits[cursor];
        }
        float win_z = -INFINITY;
        int32_t win_id = -1;
        reduzir_max_par_logprobs_cta_256(cand_z, cand_id, lds_z, lds_id, win_z, win_id);
        if (tid == 0u) {
            out_dev->top_ids[r] = win_id;
            out_dev->top_logits[r] = win_z;
        }
        if (ativo_80 && win_id >= 0 && cand_id == win_id) {
            ++cursor;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        const float z_esc = logits_dev[uint32_t(esc)];
        const double norm = double(max_global) + log(soma_global);
        const bool ok_final = isfinite(z_esc) && isfinite(norm) && (soma_global > 0.0);
        out_dev->normalizador = norm;
        out_dev->logit_escolhido = z_esc;
        out_dev->nao_finito = ok_final ? 0u : 1u;
        for (uint32_t r = k_ef; r < 20u; ++r) {
            out_dev->top_ids[r] = -1;
            out_dev->top_logits[r] = -INFINITY;
        }
        out_dev->k_calculado = ok_final ? k_ef : 0u;
        out_dev->pad_ = 0u;
    }
}

/**
 * Enfileira `calcular_logprobs_topk_gpu_m16_kernel<VOCAB>` (`Grid(80) × Block(256)`) em `fluxo` (compatível com
 * captura em `hipGraph_t`).
 *
 * @tparam VOCAB tamanho do vocabulário
 * @param logits_dev `[VOCAB]` FP32 na GPU
 * @param token_escolhido_dev ponteiro opcional `int32_t` na GPU (ou `nullptr` para usar `token_escolhido_fixo`)
 * @param token_escolhido_fixo ID do token escolhido quando `token_escolhido_dev == nullptr`
 * @param k quantidade de maiores logits (`1..20`)
 * @param parcial_dev `[BLOCOS_LOGPROBS_GPU]` scratch em VRAM
 * @param ticket_dev `uint32_t*` pré-zerado em VRAM (deixado zerado ao final)
 * @param out_dev `PacoteLogprobsGPU*` (`184 B`) em VRAM
 * @param fluxo stream HIP
 * @return void
 */
template <uint32_t VOCAB>
inline void lancar_logprobs_topk_gpu_m16(const float* logits_dev,
                                         const int32_t* token_escolhido_dev,
                                         int32_t token_escolhido_fixo,
                                         uint32_t k,
                                         ParcialLogprobsGPU* parcial_dev,
                                         uint32_t* ticket_dev,
                                         PacoteLogprobsGPU* out_dev,
                                         hipStream_t fluxo) {
    hipLaunchKernelGGL((calcular_logprobs_topk_gpu_m16_kernel<VOCAB>),
                       dim3(BLOCOS_LOGPROBS_GPU), dim3(256u), 0, fluxo,
                       logits_dev, token_escolhido_dev, token_escolhido_fixo, k,
                       parcial_dev, ticket_dev, out_dev);
}

#endif  // defined(__HIPCC__)

/**
 * Monta o campo de log-probabilidades de uma resposta `argmax`.
 * @param logits logits F32 da posição, um por ID do vocabulário
 * @param vocabulario quantidade de logits
 * @param escolhido ID do token devolvido na resposta
 * @param k quantidade dos mais prováveis (>= 1)
 * @return std::string ` logprobs=<escolhido>:<lp>,<id1>:<lp1>,...,<idk>:<lpk>`: primeiro o token devolvido, depois os
 *   `k` mais prováveis em ordem decrescente (o devolvido se repete entre eles quando é um dos `k`)
 * @throws std::runtime_error escolhido fora do vocabulário, `k` fora de 1..vocabulario ou logit não finito
 * @llmdoc `%.9g` preserva os 24 bits significativos de um F32. A soma parte do maior logit para não estourar.
 */
inline std::string montar_campo_logprobs(const float* logits, size_t vocabulario, int32_t escolhido, uint32_t k) {
    if (!logits || escolhido < 0 || size_t(escolhido) >= vocabulario || k < 1u || k > vocabulario)
        throw std::runtime_error("logprobs request outside the contract");
    float maximo = logits[0];
    for (size_t i = 0; i < vocabulario; ++i) {
        if (!std::isfinite(logits[i])) throw std::runtime_error("non-finite logits while computing logprobs");
        maximo = std::max(maximo, logits[i]);
    }
    double soma = 0.0;
    for (size_t i = 0; i < vocabulario; ++i) soma += std::exp(double(logits[i]) - double(maximo));
    const double normalizador = double(maximo) + std::log(soma);
    std::vector<int32_t> ids(vocabulario);
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + std::ptrdiff_t(k), ids.end(), [&](int32_t a, int32_t b) {
        return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
    });
    std::string campo = " logprobs=";
    const auto acrescentar = [&](int32_t id) {
        char texto[48];
        std::snprintf(texto, sizeof(texto), "%d:%.9g", id, double(logits[id]) - normalizador);
        campo += texto;
    };
    acrescentar(escolhido);
    for (uint32_t i = 0; i < k; ++i) {
        campo += ',';
        acrescentar(ids[i]);
    }
    return campo;
}

}  // namespace megakernel::host_win
