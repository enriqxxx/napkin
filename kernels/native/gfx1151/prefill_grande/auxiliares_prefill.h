/**
 * Adaptadores dos auxiliares HC existentes para o prefill grande do Ryzen 395.
 *
 * Responsabilidades:
 * - admitir os spans de resíduos, norma e injeção antes do lançamento;
 * - enfileirar a primitiva HC já usada pelo porte, sem duplicar sua aritmética;
 * - zerar, na mesma norma, os contadores split-K do HC baixo que vem logo depois (sai o hipMemsetAsync);
 * - fundir a soma das parcelas MoE, a combinação HC e a norma HC seguinte num kernel só, sem gravar a saída F32 do
 *   MoE nem reler o resíduo novo da DRAM;
 * - preservar a ordem de um único stream sem sincronizações entre operadores;
 * - adiar o resíduo da atenção para a combinação MoE: a norma da atenção não grava x' e guarda só os fatores da
 *   injeção, e a combinação refaz x' em registrador a partir de x, da saída da atenção e desses fatores, gravando o
 *   resíduo novo no lugar de x;
 * - antecipar as cargas de peso das duas normas HC de um despacho por bloco (esta norma sem combinação e a entrada
 *   normada de entrada_norma_fundida.h);
 * - oferecer a instância da norma aos pares que lê o resíduo da entrada só do ramo 0.
 *
 * @package megakernel.prefill_grande
 * @llmdoc O eixo M do kernel HC é o eixo y da grade e independe do limite das
 *   recorrências GDN. A norma mantém as mesmas oito somas de wave da primitiva.
 *   A extensão a M grande ainda exige validação GPU; este adaptador não a aprova.
 *   A zeragem dos contadores dentro da norma só vale com os contadores disjuntos de todo span que a norma lê ou
 *   grava; enfileirar_norma confere isso no HOST e lança se não for. A combinação fundida
 *   (combinar_residuo_adiado_normar_HC) tem a mesma exigência de disjunção.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string>
#include "contrato_prefill.h"
#include "../f3_gdn/gdn_w8a16.h"
#include "../f3_qsahc/qsahc_device.h"
#include "../f4_moe_grande/roteamento.h"
#include "../f4_moe_grande/reducao.h"
#include "../dimensoes_modelo.h"
#include "../topologia_wgp.h"
#include "../int8_6b_patch_lossless.h"

namespace megakernel::prefill_grande {

/** @llmdoc Capacidades em bytes dos buffers fornecidos pelo chamador, sem alocação implícita. */
struct CapacidadesHC {
    uint64_t residuo;
    uint64_t saidaBloco;
    uint64_t injecao;
    uint64_t novoResiduo;
    uint64_t norma;
    uint64_t normado;
};

/**
 * Confere a ligação da norma HC antes de capturá-la no stream.
 * @tparam COMBINAR aplica o resíduo do operador anterior quando verdadeiro
 * @param parametros ponteiros da primitiva existente
 * @param tokens linhas do bloco externo
 * @param capacidades bytes efetivamente reservados por ponteiro
 * @return void
 * @throws std::runtime_error forma inválida, ponteiro nulo ou capacidade insuficiente
 * @llmdoc Não desreferencia memória device. Capacidades não utilizadas pelo modo
 *   sem combinação podem ser zero. O chamador garante spans não graváveis sem
 *   sobreposição com saídas, salvo resíduo in-place aceito pela própria primitiva.
 */
template <bool COMBINAR>
inline void conferir_norma(const f3_qsahc::ParamHCNorma& parametros, uint32_t tokens,
                          const CapacidadesHC& capacidades) {
    conferir_quantidade_prefill(tokens);
    const uint64_t residuo = multiplicar_bytes(tokens, dimensoes_modelo::HC_LARGURA * 4);
    const uint64_t normado = multiplicar_bytes(tokens, dimensoes_modelo::PASSO_NORMADO * 2);
    if (!parametros.x || !parametros.w_norma || !parametros.normado ||
        capacidades.residuo < residuo || capacidades.norma < dimensoes_modelo::HC_LARGURA * 4 ||
        capacidades.normado < normado)
        throw std::runtime_error("HC norm buffers missing or short");
    if constexpr (COMBINAR) {
        if (!parametros.y_bloco || !parametros.inject || !parametros.x_saida ||
            capacidades.saidaBloco < multiplicar_bytes(tokens, dimensoes_modelo::OCULTO * 4) ||
            capacidades.injecao < multiplicar_bytes(tokens, dimensoes_modelo::HC_RAMOS * 4) ||
            capacidades.novoResiduo < residuo)
            throw std::runtime_error("HC combination buffers missing or short");
    }
}

/**
 * Norma HC do prefill sem combinação (f3_qsahc::hc_normar_ramo<false, 256>) que também zera os contadores do HC baixo
 * seguinte.
 * @param p parâmetros da primitiva (ver f3_qsahc::ParamHCNorma)
 * @param contadores contadores de chegada split-K do HC baixo que o stream lança logo depois desta norma
 * @param quantidadeContadores quantos contadores zerar (um por ladrilho do HC baixo)
 * @return void
 * @throws Não lança no device; o HOST confere forma e disjunção antes do lançamento.
 * @llmdoc LDS de 8 parciais e hc_normar_ramo<false, 256>, com
 *   uma gravação atômica relaxada de 0 por contador feita pelas threads do bloco (0,0), de 256 em 256. A fronteira de
 *   kernel no mesmo stream publica os zeros para o HC baixo, como fazia o hipMemsetAsync que esta norma substitui.
 *   A aritmética da norma e a ordem das somas não mudam; os contadores não são lidos aqui. Motivo: no runtime HIP
 *   do Windows o hipMemsetAsync fecha a submissão e a fila só envia a seguinte depois de a GPU terminar a norma
 *   (~0,44 ms de GPU parada por HC baixo nas filas das capturas 760/763).
 *   hc_normar_ramo vai com PESOS_ANTECIPADOS: os dez w_norma da thread saem antes da barreira, em vez de um depois de cada gravação BF16 do
 *   normado. enfileirar_norma exige w_norma disjunto de normado.
 */
static __global__ void __launch_bounds__(256, 1) hc_normar_zerando_contadores(const f3_qsahc::ParamHCNorma p,
    uint32_t* contadores, uint32_t quantidadeContadores) {
    if (blockIdx.x == 0 && blockIdx.y == 0)
        for (uint32_t i = threadIdx.x; i < quantidadeContadores; i += 256)
            __hip_atomic_store(&contadores[i], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __shared__ float parciais[8];
    f3_qsahc::hc_normar_ramo<false, 256, true, dimensoes_modelo::PASSO_NORMADO>(p, parciais, blockIdx.x, blockIdx.y);
}

/**
 * Indica se dois intervalos de bytes do device se sobrepõem.
 * @param a início do primeiro
 * @param bytesA extensão do primeiro
 * @param b início do segundo
 * @param bytesB extensão do segundo
 * @return bool verdadeiro se houver ao menos um byte comum
 * @throws Não lança.
 * @llmdoc Intervalos semiabertos; ponteiro nulo ou extensão zero nunca sobrepõe.
 */
inline bool intervalos_sobrepostos(const void* a, uint64_t bytesA, const void* b, uint64_t bytesB) {
    if (!a || !b || !bytesA || !bytesB) return false;
    const uint64_t inicioA = reinterpret_cast<uintptr_t>(a), inicioB = reinterpret_cast<uintptr_t>(b);
    return inicioA < somar_bytes(inicioB, bytesB) && inicioB < somar_bytes(inicioA, bytesA);
}

/**
 * Fator da injeção HC de um ramo.
 * @param logit logit da injeção do ramo
 * @return 2*sigmoid(logit/4) em F32
 * @throws Não lança.
 * @llmdoc Fonte única do fator de combinar_HC_prefill, das normas aos pares e de combinar_residuo_adiado_normar_HC. Mesma expansão de expf e da divisão que o hc_normar_ramo<true> do f3_qsahc (ISA conferido na r45).
 */
__device__ __forceinline__ float fator_injecao_HC(float logit) {
    return 2.0f / (1.0f + expf(-logit * 0.25f));
}

/**
 * Combina e normaliza dois ramos HC que leem a mesma projeção F32.
 * @param p Bancos canônicos de projeção, resíduo, injeção, pesos e normado.
 * @param contadores Contadores split-K do HC baixo consumidor.
 * @param quantidadeContadores Quantidade de contadores reservados.
 * @return Nada.
 * @throws Não lança no dispositivo; o mesmo lançador valida forma e bancos.
 * @llmdoc Cada CTA calcula dois ramos consecutivos, com 256 vias virtuais por
 *   ramo. Para cada e, a mesma projeção F32 alimenta as duas FMAs. Cada ramo
 *   preserva a ordem dos dez quadrados por via, a redução wave32 e a soma das
 *   oito parcelas em ordem crescente. A barreira RMS é comum aos dois ramos.
 *   Os contadores continuam exclusivos do CTA (0,0) e o stream publica tudo.
 *   A thread lê para registradores as suas dez projeções, os seus vinte x e os seus vinte w_norma (dois ramos × POR)
 *   antes da primeira gravação de x'. x_saida, x, y_bloco e w_norma são ponteiros sem garantia de disjunção no
 *   device: sem essa leitura antecipada explícita, o compilador não adiantaria as cargas de x e y sobre a gravação de
 *   x' anterior, nem as de w_norma sobre a gravação BF16 anterior do normado. Na rota produtiva x_saida e x são bancos distintos (outro e atual), w_norma é
 *   banco de pesos só de leitura, e cada posição de x e x_saida é lida e gravada só pela sua thread: com x_saida
 *   igual a x a ordem também não muda o resultado. Os mesmos F32 entram na mesma fmaf(projecao, fator, x), nas mesmas
 *   somas na mesma ordem e na mesma expressão valor · inversoRMS · (1 + w): bits iguais por construção.
 *   O kernel é template de RESIDUO_RAMO_UNICO; a instância verdadeira (só a
 *   chamada da camada 0 depois da expansão normada em ramo único) lê x do ramo 0 do token para os dois ramos da CTA
 *   (início do token e passo de ramo zero); a falsa é o corpo de sempre. x' continua gravado nos quatro ramos. A
 *   instância verdadeira exige x_saida disjunto de x (enfileirar_norma confere), porque a CTA dos ramos 2 e 3 lê o
 *   ramo 0 que a CTA dos ramos 0 e 1 grava quando x_saida é x.
 */
template <bool RESIDUO_RAMO_UNICO>
__global__ void __launch_bounds__(256, 1) hc_normar_reusando_projecao_pares(
    const f3_qsahc::ParamHCNorma p, uint32_t* contadores, uint32_t quantidadeContadores) {
    constexpr int RAMOS = 2;
    constexpr int LARGURA = f3_qsahc::HIDDEN;
    constexpr int VIAS = 256;
    constexpr int POR = LARGURA / VIAS;
    static_assert(f3_qsahc::HC == 4 && LARGURA == dimensoes_modelo::OCULTO);
    const int via = int(threadIdx.x), token = int(blockIdx.y), primeiroRamo = int(blockIdx.x) * RAMOS;
    if (blockIdx.x == 0 && blockIdx.y == 0)
        for (uint32_t i = threadIdx.x; i < quantidadeContadores; i += VIAS)
            __hip_atomic_store(&contadores[i], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __shared__ float parciais[RAMOS][8];
    float valores[RAMOS][POR], fatores[RAMOS], somas[RAMOS] = {};
    const size_t inicio = (size_t(token) * f3_qsahc::HC + primeiroRamo) * LARGURA;
    // Na entrada em ramo único, x é lido do ramo 0 do token para os dois ramos da CTA: início do token, passo zero.
    const size_t inicioResiduo = RESIDUO_RAMO_UNICO ? size_t(token) * f3_qsahc::HC * LARGURA : inicio;
    constexpr int PASSO_RAMO_RESIDUO = RESIDUO_RAMO_UNICO ? 0 : LARGURA;
#pragma unroll
    for (int ramo = 0; ramo < RAMOS; ++ramo)
        fatores[ramo] = fator_injecao_HC(p.inject[token * f3_qsahc::HC + primeiroRamo + ramo]);
    float projecoes[POR], residuos[RAMOS][POR], pesos[RAMOS][POR];
#pragma unroll
    for (int e = 0; e < POR; ++e) {
        const int d = via + VIAS * e;
        projecoes[e] = p.y_bloco[size_t(token) * LARGURA + d];
#pragma unroll
        for (int ramo = 0; ramo < RAMOS; ++ramo) residuos[ramo][e] = p.x[inicioResiduo + ramo * PASSO_RAMO_RESIDUO + d];
    }
#pragma unroll
    for (int ramo = 0; ramo < RAMOS; ++ramo)
#pragma unroll
        for (int e = 0; e < POR; ++e) pesos[ramo][e] = p.w_norma[(primeiroRamo + ramo) * LARGURA + via + VIAS * e];
#pragma unroll
    for (int e = 0; e < POR; ++e) {
        const int d = via + VIAS * e;
#pragma unroll
        for (int ramo = 0; ramo < RAMOS; ++ramo) {
            const float valor = fmaf(projecoes[e], fatores[ramo], residuos[ramo][e]);
            p.x_saida[inicio + ramo * LARGURA + d] = valor;
            valores[ramo][e] = valor;
            somas[ramo] += valor * valor;
        }
    }
#pragma unroll
    for (int ramo = 0; ramo < RAMOS; ++ramo) {
        const float soma = f3_qsahc::soma_wave32(somas[ramo]);
        if ((via & 31) == 0) parciais[ramo][via >> 5] = soma;
    }
    __syncthreads();
#pragma unroll
    for (int ramo = 0; ramo < RAMOS; ++ramo) {
        float soma = 0.0f;
#pragma unroll
        for (int onda = 0; onda < 8; ++onda) soma += parciais[ramo][onda];
        const float inversoRMS = rsqrtf(soma / float(LARGURA) + f3_qsahc::EPS);
#pragma unroll
        for (int e = 0; e < POR; ++e) {
            const int d = via + VIAS * e;
            const size_t indice = size_t(token) * dimensoes_modelo::PASSO_NORMADO + (primeiroRamo + ramo) * LARGURA + d;
            p.normado[indice] = f3_qsahc::f32_para_bf16(valores[ramo][e] * inversoRMS * (1.0f + pesos[ramo][e]));
        }
    }
}

/**
 * Enfileira norma HC e, opcionalmente, a combinação residual precedente, zerando os contadores do HC baixo seguinte.
 * @tparam COMBINAR aplica a combinação residual na mesma primitiva
 * @param parametros ponteiros de entrada e saída estáveis durante a execução
 * @param tokens linhas do bloco externo
 * @param capacidades capacidades reais dos spans
 * @param contadoresHCBaixo contadores split-K do HC baixo que o chamador enfileira logo depois desta norma
 * @param quantidadeContadores quantidade de contadores (pelo menos 1)
 * @param stream stream único da cadeia de prefill
 * @param residuoRamoUnico verdadeiro na norma combinada da camada 0 depois da expansão normada que gravou só o ramo 0
 *   do resíduo
 * @return void
 * @throws std::runtime_error contrato inválido, contadores ausentes ou sobrepostos a um span da norma, w_norma
 *   sobreposto ao normado sem combinação, ou erro imediato de lançamento HIP
 * @throws std::logic_error residuoRamoUnico na norma sem combinação, ou com x_saida sobreposto a x
 * @llmdoc Com combinação, grade (2,M) e dois ramos por CTA; sem, grade (4,M). Os contadores precisam ser disjuntos de
 *   x, y_bloco, inject, x_saida e normado (a norma os lê/grava enquanto o bloco (0,0) zera os contadores). Não sincroniza nem aloca; verificar
 *   erros assíncronos na fronteira do bloco antes de publicar tokens ou estado de host.
 *   residuoRamoUnico escolhe a instância de
 *   hc_normar_reusando_projecao_pares que lê o ramo 0 (os ramos 1 a 3 do resíduo não foram gravados) e exige
 *   x_saida disjunto de x.
 */
template <bool COMBINAR>
inline void enfileirar_norma(const f3_qsahc::ParamHCNorma& parametros, uint32_t tokens,
                            const CapacidadesHC& capacidades, uint32_t* contadoresHCBaixo,
                            uint32_t quantidadeContadores, hipStream_t stream,
                            bool residuoRamoUnico = false) {
    conferir_norma<COMBINAR>(parametros, tokens, capacidades);
    if (!contadoresHCBaixo || !quantidadeContadores)
        throw std::runtime_error("low HC counters missing in the norm");
    const uint64_t bytesContadores = uint64_t(quantidadeContadores) * sizeof(uint32_t);
    const uint64_t residuo = multiplicar_bytes(tokens, dimensoes_modelo::HC_LARGURA * 4);
    if (intervalos_sobrepostos(contadoresHCBaixo, bytesContadores, parametros.x, residuo) ||
        intervalos_sobrepostos(contadoresHCBaixo, bytesContadores, parametros.normado,
                               multiplicar_bytes(tokens, dimensoes_modelo::PASSO_NORMADO * 2)) ||
        intervalos_sobrepostos(contadoresHCBaixo, bytesContadores, parametros.y_bloco,
                               multiplicar_bytes(tokens, dimensoes_modelo::OCULTO * 4)) ||
        intervalos_sobrepostos(contadoresHCBaixo, bytesContadores, parametros.inject,
                               multiplicar_bytes(tokens, dimensoes_modelo::HC_RAMOS * 4)) ||
        intervalos_sobrepostos(contadoresHCBaixo, bytesContadores, parametros.x_saida, residuo) ||
        intervalos_sobrepostos(contadoresHCBaixo, bytesContadores, parametros.w_norma,
                               dimensoes_modelo::HC_LARGURA * 4))
        throw std::runtime_error("low HC counters overlap an HC norm span");
    if (!COMBINAR &&
        intervalos_sobrepostos(parametros.w_norma, dimensoes_modelo::HC_LARGURA * 4, parametros.normado,
                               multiplicar_bytes(tokens, dimensoes_modelo::PASSO_NORMADO * 2)))
        throw std::runtime_error("HC norm with early weights: w_norma overlaps the normed");
    if (residuoRamoUnico && !COMBINAR)
        throw std::logic_error("input residual in single branch without the combined norm that reads it");
    if (residuoRamoUnico && intervalos_sobrepostos(parametros.x, residuo, parametros.x_saida, residuo))
        throw std::logic_error("input residual in single branch with x_saida overlapping x");
    if constexpr (COMBINAR) {
        if (residuoRamoUnico)
            hipLaunchKernelGGL((hc_normar_reusando_projecao_pares<true>), dim3(2, tokens), dim3(256), 0, stream,
                               parametros, contadoresHCBaixo, quantidadeContadores);
        else
            hipLaunchKernelGGL((hc_normar_reusando_projecao_pares<false>), dim3(2, tokens), dim3(256), 0, stream,
                               parametros, contadoresHCBaixo, quantidadeContadores);
    } else {
        hipLaunchKernelGGL(hc_normar_zerando_contadores, dim3(dimensoes_modelo::HC_RAMOS, tokens), dim3(256), 0, stream,
                           parametros, contadoresHCBaixo, quantidadeContadores);
    }
    const hipError_t erro = hipGetLastError();
    if (erro != hipSuccess)
        throw std::runtime_error(std::string("prefill HC norm launch: ") + hipGetErrorString(erro));
}

/** @llmdoc Intervalo de bytes de um banco device lido ou gravado por um kernel das fusões de resíduo e normas. */
struct IntervaloFusaoHC {
    const void* inicio;
    uint64_t bytes;
};

/**
 * Exige intervalos dois a dois disjuntos e não nulos.
 * @param intervalos bancos do lançamento
 * @param quantidade quantos intervalos
 * @param onde nome do lançamento para a mensagem
 * @return void
 * @throws std::runtime_error ponteiro nulo ou dois intervalos com um byte comum
 * @llmdoc Mais estrito que a disjunção da combinação fundida do controle: também os lidos entre si, o que o plano
 *   por fases garante para todos os bancos destes lançamentos.
 */
inline void exigir_intervalos_disjuntos(const IntervaloFusaoHC* intervalos, size_t quantidade, const char* onde) {
    for (size_t i = 0; i < quantidade; ++i) {
        if (!intervalos[i].inicio || !intervalos[i].bytes)
            throw std::runtime_error(std::string(onde) + ": missing pointer");
        for (size_t j = 0; j < i; ++j)
            if (intervalos_sobrepostos(intervalos[i].inicio, intervalos[i].bytes, intervalos[j].inicio, intervalos[j].bytes))
                throw std::runtime_error(std::string(onde) + ": overlapping banks");
    }
}

/**
 * Norma HC unificada dos 4 ramos da combinação da atenção que adia o resíduo, zerando os contadores do HC baixo
 * seguinte em uma única leitura de `y_bloco`.
 *
 * @param p `x` (resíduo antes da atenção), `y_bloco` (saída F32 da atenção), `inject` (logits da injeção da atenção),
 *   `w_norma` e `normado`; `x_saida` não é usado
 * @param fatoresAtencao destino F32 `[M][4]` dos fatores `2*sigmoid(inject/4)` da injeção da atenção
 * @param contadores contadores split-K do HC baixo consumidor, zerados pelo CTA 0
 * @param quantidadeContadores quantidade de contadores reservados
 * @return void
 * @throws Não lança no device; o HOST confere forma e disjunção antes do lançamento.
 * @llmdoc Grade `dim3(tokens)` de `256` threads (`12..16` ondas/SIMD, `128 B` de LDS, apenas uma barreira de bloco):
 *   lê `y_bloco` residente no MALL de `32 MiB` uma única vez por token para alimentar os 4 ramos HC, pré-carrega `w_norma`
 *   uma única vez por CTA em VGPRs, difunde os 4 fatores de injeção por `readlane` sem LDS intermediária (`δ = 0` frente à
 *   expansão VALU) e empacota pares BF16 vizinhos em escritas coalescidas `uint32_t` (`global_store_b32`) em `normado`.
 */
#if defined(__gfx1151__)
constexpr int ONDAS_SIMD_HC_NORMAR_4RAMOS = 12;
#else
constexpr int ONDAS_SIMD_HC_NORMAR_4RAMOS = 8;
#endif
static __global__ void __launch_bounds__(256, ONDAS_SIMD_HC_NORMAR_4RAMOS) hc_normar_adiando_residuo_4ramos(
    const f3_qsahc::ParamHCNorma p, float* __restrict__ fatoresAtencao,
    uint32_t* contadores, uint32_t quantidadeContadores, uint32_t tokens) {
    using f3_qsahc::HIDDEN;
    using f3_qsahc::HC;
    constexpr int POR = HIDDEN / 256;
    static_assert(HC == 4 && POR * 256 == HIDDEN && (dimensoes_modelo::PASSO_NORMADO % 2) == 0,
                  "4-branch deferred HC norm requires HIDDEN multiple of 256 and even PASSO_NORMADO");

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (blockIdx.x == 0u) {
        for (uint32_t i = tid; i < quantidadeContadores; i += 256u) {
            __hip_atomic_store(&contadores[i], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    float w_pre[HC][POR];
    const float* __restrict__ const w_norma = p.w_norma;
#pragma unroll
    for (int r = 0; r < HC; ++r)
#pragma unroll
        for (int e = 0; e < POR; ++e)
            w_pre[r][e] = w_norma[size_t(r) * size_t(HIDDEN) + size_t(tid + 256u * uint32_t(e))];

    __shared__ float parciais[HC][8];
    uint16_t* __restrict__ const normado = p.normado;
    for (uint32_t token = blockIdx.x; token < tokens; token += gridDim.x) {
        if (token != blockIdx.x) __syncthreads();
        float logit = p.inject[size_t(token) * size_t(HC) + size_t(lane & 3u)];
        asm volatile("" : "+v"(logit));
        const float fat_lane = fator_injecao_HC(logit);
        if (tid < uint32_t(HC)) {
            fatoresAtencao[size_t(token) * size_t(HC) + size_t(tid)] = fat_lane;
        }
        const float fatores[HC] = {
            __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(fat_lane), 0)),
            __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(fat_lane), 1)),
            __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(fat_lane), 2)),
            __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(fat_lane), 3)),
        };

        float v[HC][POR];
        float soma[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
        const size_t base_x = size_t(token) * size_t(HC) * size_t(HIDDEN);
        const size_t base_y = size_t(token) * size_t(HIDDEN);
#pragma unroll
        for (int e = 0; e < POR; ++e) {
            const size_t col = size_t(tid + 256u * uint32_t(e));
            const float proj = p.y_bloco[base_y + col];
#pragma unroll
            for (int r = 0; r < HC; ++r) {
                const float x_ant = __builtin_nontemporal_load(&p.x[base_x + size_t(r) * size_t(HIDDEN) + col]);
                const float val = fmaf(proj, fatores[r], x_ant);
                v[r][e] = val;
                soma[r] += val * val;
            }
        }
#pragma unroll
        for (int r = 0; r < HC; ++r) {
            const float s = f3_qsahc::soma_wave32(soma[r]);
            if (lane == 0u) parciais[r][onda] = s;
        }
        __syncthreads();

#pragma unroll
        for (int r = 0; r < HC; ++r) {
            const size_t base_n = size_t(token) * dimensoes_modelo::PASSO_NORMADO + size_t(r) * size_t(HIDDEN);
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) s += parciais[r][w];
            const float rr = rsqrtf(s / float(HIDDEN) + f3_qsahc::EPS);
#pragma unroll
            for (int e = 0; e < POR; ++e) {
                const size_t col = size_t(tid + 256u * uint32_t(e));
                const uint32_t proprio = uint32_t(f3_qsahc::f32_para_bf16(v[r][e] * rr * (1.0f + w_pre[r][e])));
                const uint32_t viz = __shfl_xor(proprio, 1, 32);
                if ((lane & 1u) == 0u) {
                    *reinterpret_cast<uint32_t*>(&normado[base_n + col]) = proprio | (viz << 16);
                }
            }
        }
    }
}

/**
 * Enfileira a norma HC de 4 ramos da combinação da atenção que adia o resíduo, zerando os contadores do HC baixo
 * seguinte.
 * @param parametros x, y_bloco, inject, w_norma e normado; x_saida tem de ser nulo
 * @param fatoresAtencao destino F32 [M][4] dos fatores da injeção da atenção
 * @param tokens linhas do bloco externo
 * @param capacidades capacidades reais dos spans HC
 * @param contadoresHCBaixo contadores split-K do HC baixo que o chamador enfileira logo depois
 * @param quantidadeContadores quantidade de contadores (pelo menos 1)
 * @param stream stream único da cadeia de prefill
 * @return void
 * @throws std::runtime_error ponteiro ausente ou indevido, capacidade curta, bancos sobrepostos ou erro imediato de
 *   lançamento
 * @llmdoc Grade persistente `dim3(min(tokens, 40))` (`2` CTAs/WGP × `20` WGPs) de 256 threads cobrindo os 4 ramos em
 *   passada única com `w_norma` pré-carregado 1× por CTA e `normado` retido no MALL de `32 MiB`. Exige todos os bancos
 *   dois a dois disjuntos. Quem chama tem de enfileirar `combinar_residuo_adiado_normar_HC` na mesma camada, com os
 *   mesmos x, y e fatores vivos até lá.
 */
inline void enfileirar_norma_adiando_residuo(const f3_qsahc::ParamHCNorma& parametros, float* fatoresAtencao,
    uint32_t tokens, const CapacidadesHC& capacidades, uint32_t* contadoresHCBaixo, uint32_t quantidadeContadores,
    hipStream_t stream) {
    conferir_quantidade_prefill(tokens);
    const uint64_t residuo = multiplicar_bytes(tokens, dimensoes_modelo::HC_LARGURA * 4);
    const uint64_t injecao = multiplicar_bytes(tokens, dimensoes_modelo::HC_RAMOS * 4);
    if (parametros.x_saida || !quantidadeContadores)
        throw std::runtime_error("deferred prefill norm: x_saida or stamps not null or counters empty");
    if (capacidades.residuo < residuo ||
        capacidades.saidaBloco < multiplicar_bytes(tokens, dimensoes_modelo::OCULTO * 4) ||
        capacidades.injecao < injecao || capacidades.norma < dimensoes_modelo::HC_LARGURA * 4 ||
        capacidades.normado < multiplicar_bytes(tokens, dimensoes_modelo::PASSO_NORMADO * 2))
        throw std::runtime_error("deferred prefill norm: short HC buffers");
    const IntervaloFusaoHC intervalos[] = {
        {parametros.x, residuo}, {parametros.y_bloco, multiplicar_bytes(tokens, dimensoes_modelo::OCULTO * 4)},
        {parametros.inject, injecao}, {parametros.w_norma, dimensoes_modelo::HC_LARGURA * 4},
        {parametros.normado, multiplicar_bytes(tokens, dimensoes_modelo::PASSO_NORMADO * 2)}, {fatoresAtencao, injecao},
        {contadoresHCBaixo, uint64_t(quantidadeContadores) * sizeof(uint32_t)}};
    exigir_intervalos_disjuntos(intervalos, std::size(intervalos), "deferred prefill norm");
    const uint32_t wgps = megakernel::topologia_wgp::wgps_dispositivo_atual();
    const uint32_t tetoCTAs = (wgps < 20u) ? std::max(1u, 2u * wgps) : 40u;
    const uint32_t ctas = std::min<uint32_t>(tokens, tetoCTAs);
    hipLaunchKernelGGL(hc_normar_adiando_residuo_4ramos, dim3(ctas), dim3(256), 0, stream,
                       parametros, fatoresAtencao, contadoresHCBaixo, quantidadeContadores, tokens);
    const hipError_t erroHIP = hipGetLastError();
    if (erroHIP != hipSuccess)
        throw std::runtime_error(std::string("deferred prefill norm: ") + hipGetErrorString(erroHIP));
}

/** @llmdoc Vista POD de 64 B idêntica a `cadeia_NPU_E3::CaixaSinalLookaheadDensoE3` (compilável em ELF e COFF sem XRT). */
struct alignas(64) CaixaSaidaDensaDiretaVista {
    uint64_t seq_a_pronto;
    uint64_t seq_c_pronto;
    uint64_t seq_slot_livre;
    uint32_t ctas_preparo;
    uint32_t ctas_consumo;
    uint32_t erro_preparo;
    uint32_t erro_npu;
    uint32_t reservado[6];
};
static_assert(sizeof(CaixaSaidaDensaDiretaVista) == 64u, "CaixaSaidaDensaDiretaVista must match 64 B cache line");

/** @llmdoc Descritor de leitura direta dos ladrilhos `8x8` BF16 de `saida_densa.C[0..2]` dentro da norma HC adiada. */
struct SaidaDensaNPUAdiada {
    const uint16_t* c_src0 = nullptr;
    const uint16_t* c_src1 = nullptr;
    const uint16_t* c_src2 = nullptr;
    void* caixa = nullptr;
    uint64_t seq = 0ull;
    uint64_t prazo_ciclos = 0ull;
    const float* escala_int8 = nullptr;
    uint32_t* erro_moe = nullptr;
};

/**
 * Desempacota `8` valores BF16 de `uint4` em `8` valores FP32 exatos bit a bit.
 * @param pacote quatro palavras de 32 bits com pares BF16 empacotados
 * @param saida vetor de 8 floats resultantes
 * @return void
 * @llmdoc Preserva subnormais, ±0, ±Inf e NaN idêntico a `cadeia_NPU_E3::desempacotar_C_u4_em_f32`.
 */
__device__ __forceinline__ void desempacotar_bf16x8_saida_npu_HC(uint4 pacote, float (&saida)[8]) noexcept {
    const uint32_t palavras[4] = {pacote.x, pacote.y, pacote.z, pacote.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        saida[2 * i] = __uint_as_float(palavras[i] << 16);
        saida[2 * i + 1] = __uint_as_float(palavras[i] & 0xFFFF0000u);
    }
}

/**
 * Consome diretamente `saida_densa.C[0..METADES-1]` (`8x8` BF16) da NPU XDNA 2, transmite `p.y_bloco` (`saidaN`) com
 * escritas não-temporais coalescidas sem poluir o MALL de `32 MiB`, calcula os 4 ramos da norma HC adiada em passada
 * única (`δ = 0`) e libera `seq_slot_livre` do anel E3.
 *
 * @param p `x` (resíduo antes da atenção), `y_bloco` (destino F32 `[tokens][HIDDEN]` para a combinação MoE futura),
 *   `inject` (logits da injeção da atenção), `w_norma` e `normado`; `x_saida` tem de ser nulo
 * @param fatoresAtencao destino F32 `[tokens][4]` dos fatores `2*sigmoid(inject/4)`
 * @param contadores contadores split-K do `HCMoE.baixo` seguinte, zerados pelo CTA 0
 * @param quantidadeContadores quantidade de contadores a zerar
 * @param tokens linhas válidas do sub-bloco (`1 .. 2048`)
 * @param saidaNPU ponteiros GPU `C_out[0..2]`, caixa coerente, sequência, escala INT8 opcional e latch `erro_moe`
 * @return void
 * @llmdoc `lds_y[2][HIDDEN + 4]` (`16,4 KiB` no Qwen4, `20,5 KiB` no Flash-Next `<= 32 KiB`/CU -> `4` CTAs/WGP = `8`
 *   ondas/SIMD): `4` vias consecutivas (`r4 = tid & 3u`) buscam cada linha de cache `64 B` (`4` linhas do ladrilho `8x8`)
 *   uma única vez pelo Infinity Fabric com `__builtin_nontemporal_load` (`100%` de aproveitamento de linha de cache) e
 *   entregam os pares `sub_q = 0, 1` pela LDS preservando `δ = 0` e `0` spill.
 */
static __global__ void __launch_bounds__(256, 2) hc_normar_adiando_residuo_4ramos_com_saida_npu(
    const f3_qsahc::ParamHCNorma p, float* __restrict__ fatoresAtencao,
    uint32_t* contadores, uint32_t quantidadeContadores, uint32_t tokens,
    const SaidaDensaNPUAdiada saidaNPU) {
    using f3_qsahc::HIDDEN;
    using f3_qsahc::HC;
    constexpr int POR = HIDDEN / 256;
    constexpr uint32_t K_FATIA_SAIDA = propriedades_modelo::FLASH_NEXT ? 3072u : 2048u;
    constexpr uint32_t METADES_K_SAIDA = uint32_t(dimensoes_modelo::SAIDA_MISTURADOR) / K_FATIA_SAIDA;
    constexpr uint32_t N_FISICO_C = (uint32_t(HIDDEN) + 1023u) & ~1023u;
    constexpr size_t GRUPOS_CANAIS_C = size_t(N_FISICO_C >> 3);
    constexpr uint32_t TILES8_HIDDEN = uint32_t(HIDDEN) >> 3;
    constexpr uint32_t PASSES_TILES = (TILES8_HIDDEN + 63u) / 64u;
    using VecU4SaidaNT = uint32_t __attribute__((ext_vector_type(4)));
    static_assert((METADES_K_SAIDA == 2u || METADES_K_SAIDA == 3u) &&
                  HC == 4 && POR * 256 == HIDDEN && (dimensoes_modelo::PASSO_NORMADO % 2) == 0,
                  "fused NPU output + 4-branch HC norm geometry contract");

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (blockIdx.x == 0u) {
        for (uint32_t i = tid; i < quantidadeContadores; i += 256u) {
            __hip_atomic_store(&contadores[i], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    float w_pre[HC][POR];
    const float* __restrict__ const w_norma = p.w_norma;
#pragma unroll
    for (int r = 0; r < HC; ++r)
#pragma unroll
        for (int e = 0; e < POR; ++e)
            w_pre[r][e] = w_norma[size_t(r) * size_t(HIDDEN) + size_t(tid + 256u * uint32_t(e))];

    __shared__ alignas(16) float lds_y[2][HIDDEN + 4];
    __shared__ float parciais[2][HC][8];
    __shared__ uint32_t lds_ok;

    auto* const cx = static_cast<CaixaSaidaDensaDiretaVista*>(saidaNPU.caixa);
    if (tid == 0u) {
        uint32_t ok = 1u;
        if (*saidaNPU.erro_moe) {
            ok = 0u;
        } else {
            const uint64_t t0 = __builtin_readsteadycounter();
            uint64_t lido = __scoped_atomic_load_n(&cx->seq_c_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            while (lido < saidaNPU.seq) {
                if (__builtin_readsteadycounter() - t0 > saidaNPU.prazo_ciclos) break;
                __builtin_amdgcn_s_sleep(8);
                lido = __scoped_atomic_load_n(&cx->seq_c_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            }
            const uint32_t ep = __scoped_atomic_load_n(&cx->erro_preparo, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            const uint32_t en = __scoped_atomic_load_n(&cx->erro_npu, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            if (lido < saidaNPU.seq || lido == ~uint64_t(0) || ep != 0u || en != 0u) {
                atomicOr(saidaNPU.erro_moe, uint32_t(moe_grande::SAIDA_DENSA_NPU_FALHOU));
                ok = 0u;
            }
        }
        lds_ok = ok;
    }
    __syncthreads();

    if (lds_ok) {
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        const uint32_t r4 = tid & 3u;
        const uint32_t t_slot4 = tid >> 2;
        const uint32_t blocos_m8 = (tokens + 7u) >> 3;
        uint16_t* __restrict__ const normado = p.normado;

        for (uint32_t b8 = blockIdx.x; b8 < blocos_m8; b8 += gridDim.x) {
            const uint32_t m_base = b8 << 3;
#pragma unroll 1
            for (uint32_t q_half = 0u; q_half < 2u; ++q_half) {
                const uint32_t tok_half = m_base + (q_half << 2);
                if (tok_half >= tokens) break;

                float vals_reg[PASSES_TILES][8];
                const uint32_t r_tile = (q_half << 2) + r4;
#pragma unroll
                for (uint32_t ps = 0u; ps < PASSES_TILES; ++ps) {
                    const uint32_t tile_col = ps * 64u + t_slot4;
                    if (tile_col < TILES8_HIDDEN) {
                        const size_t off_c =
                            (size_t(b8) * GRUPOS_CANAIS_C + size_t(tile_col)) * 64u + size_t(r_tile) * 8u;
                        const VecU4SaidaNT v0_nt = __builtin_nontemporal_load(
                            reinterpret_cast<const VecU4SaidaNT*>(saidaNPU.c_src0 + off_c));
                        const VecU4SaidaNT v1_nt = __builtin_nontemporal_load(
                            reinterpret_cast<const VecU4SaidaNT*>(saidaNPU.c_src1 + off_c));
                        const uint4 raw0 = make_uint4(v0_nt[0], v0_nt[1], v0_nt[2], v0_nt[3]);
                        const uint4 raw1 = make_uint4(v1_nt[0], v1_nt[1], v1_nt[2], v1_nt[3]);
                        {
#pragma clang fp contract(off)
                            float vals0[8], vals1[8];
                            desempacotar_bf16x8_saida_npu_HC(raw0, vals0);
                            desempacotar_bf16x8_saida_npu_HC(raw1, vals1);
                            if constexpr (METADES_K_SAIDA >= 3u) {
                                const VecU4SaidaNT v2_nt = __builtin_nontemporal_load(
                                    reinterpret_cast<const VecU4SaidaNT*>(saidaNPU.c_src2 + off_c));
                                const uint4 raw2 = make_uint4(v2_nt[0], v2_nt[1], v2_nt[2], v2_nt[3]);
                                float vals2[8];
                                desempacotar_bf16x8_saida_npu_HC(raw2, vals2);
#pragma unroll
                                for (uint32_t i = 0u; i < 8u; ++i) vals_reg[ps][i] = (vals0[i] + vals1[i]) + vals2[i];
                            } else {
#pragma unroll
                                for (uint32_t i = 0u; i < 8u; ++i) vals_reg[ps][i] = vals0[i] + vals1[i];
                            }
                            const uint32_t col0 = tile_col << 3;
                            if (saidaNPU.escala_int8 != nullptr) {
                                const auto* e = reinterpret_cast<const float4*>(saidaNPU.escala_int8 + col0);
                                const float4 e0 = e[0], e1 = e[1];
                                vals_reg[ps][0] *= e0.x; vals_reg[ps][1] *= e0.y; vals_reg[ps][2] *= e0.z; vals_reg[ps][3] *= e0.w;
                                vals_reg[ps][4] *= e1.x; vals_reg[ps][5] *= e1.y; vals_reg[ps][6] *= e1.z; vals_reg[ps][7] *= e1.w;
                            }
                        }
                    }
                }

#pragma unroll 1
                for (uint32_t sub_q = 0u; sub_q < 2u; ++sub_q) {
                    const uint32_t tok0 = tok_half + (sub_q << 1);
                    if (tok0 >= tokens) break;
                    if (b8 != blockIdx.x || q_half != 0u || sub_q != 0u) __syncthreads();

                    if ((r4 >> 1) == sub_q) {
                        const uint32_t row_lds = r4 & 1u;
#pragma unroll
                        for (uint32_t ps = 0u; ps < PASSES_TILES; ++ps) {
                            const uint32_t tile_col = ps * 64u + t_slot4;
                            if (tile_col < TILES8_HIDDEN) {
                                auto* dst_lds = reinterpret_cast<float4*>(&lds_y[row_lds][tile_col << 3]);
                                dst_lds[0] = make_float4(vals_reg[ps][0], vals_reg[ps][1], vals_reg[ps][2], vals_reg[ps][3]);
                                dst_lds[1] = make_float4(vals_reg[ps][4], vals_reg[ps][5], vals_reg[ps][6], vals_reg[ps][7]);
                            }
                        }
                    }
                    __syncthreads();

#pragma unroll 1
                    for (uint32_t s_par = 0u; s_par < 2u; ++s_par) {
                        const uint32_t token = tok0 + s_par;
                        if (token >= tokens) break;

                        float logit = p.inject[size_t(token) * size_t(HC) + size_t(lane & 3u)];
                        asm volatile("" : "+v"(logit));
                        const float fat_lane = fator_injecao_HC(logit);
                        if (tid < uint32_t(HC)) {
                            fatoresAtencao[size_t(token) * size_t(HC) + size_t(tid)] = fat_lane;
                        }
                        const float fatores[HC] = {
                            __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(fat_lane), 0)),
                            __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(fat_lane), 1)),
                            __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(fat_lane), 2)),
                            __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(fat_lane), 3)),
                        };

                        float v[HC][POR];
                        float soma[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
                        const size_t base_x = size_t(token) * size_t(HC) * size_t(HIDDEN);
                        const size_t base_y = size_t(token) * size_t(HIDDEN);
#pragma unroll
                        for (int e = 0; e < POR; ++e) {
                            const size_t col = size_t(tid + 256u * uint32_t(e));
                            const float proj = lds_y[s_par][col];
                            __builtin_nontemporal_store(proj, &p.y_bloco[base_y + col]);
#pragma unroll
                            for (int r = 0; r < HC; ++r) {
                                const float x_ant =
                                    __builtin_nontemporal_load(&p.x[base_x + size_t(r) * size_t(HIDDEN) + col]);
                                const float val = fmaf(proj, fatores[r], x_ant);
                                v[r][e] = val;
                                soma[r] += val * val;
                            }
                        }
#pragma unroll
                        for (int r = 0; r < HC; ++r) {
                            const float s = f3_qsahc::soma_wave32(soma[r]);
                            if (lane == 0u) parciais[s_par][r][onda] = s;
                        }
                        __syncthreads();

#pragma unroll
                        for (int r = 0; r < HC; ++r) {
                            const size_t base_n =
                                size_t(token) * dimensoes_modelo::PASSO_NORMADO + size_t(r) * size_t(HIDDEN);
                            float s = 0.0f;
#pragma unroll
                            for (int w = 0; w < 8; ++w) s += parciais[s_par][r][w];
                            const float rr = rsqrtf(s / float(HIDDEN) + f3_qsahc::EPS);
#pragma unroll
                            for (int e = 0; e < POR; ++e) {
                                const size_t col = size_t(tid + 256u * uint32_t(e));
                                const uint32_t proprio =
                                    uint32_t(f3_qsahc::f32_para_bf16(v[r][e] * rr * (1.0f + w_pre[r][e])));
                                const uint32_t viz = __shfl_xor(proprio, 1, 32);
                                if ((lane & 1u) == 0u) {
                                    *reinterpret_cast<uint32_t*>(&normado[base_n + col]) = proprio | (viz << 16);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    __syncthreads();
    if (tid == 0u) {
        const uint32_t feitos =
            __scoped_atomic_fetch_add(&cx->ctas_consumo, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_SYSTEM) + 1u;
        if (feitos == gridDim.x) {
            cx->ctas_consumo = 0u;
            __scoped_atomic_store_n(&cx->seq_slot_livre, saidaNPU.seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }
    }
}

/**
 * Enfileira o consumo fundido de `saida_densa` da NPU XDNA 2 + norma HC adiada de 4 ramos, zerando os contadores de
 * `HCMoE.baixo` e retendo `normado` quente no MALL de `32 MiB`.
 * @param parametros `x`, `y_bloco`, `inject`, `w_norma` e `normado`; `x_saida` tem de ser nulo
 * @param fatoresAtencao destino F32 `[tokens][4]` dos fatores da injeção da atenção
 * @param tokens linhas válidas do sub-bloco
 * @param capacidades capacidades reais dos spans HC
 * @param contadoresHCBaixo contadores split-K de `HCMoE.baixo`
 * @param quantidadeContadores quantidade de contadores (`>= 1`)
 * @param saidaNPU descritor do slot preparado de `saida_densa`
 * @param stream stream ordenado do executor
 * @return void
 * @throws std::runtime_error ponteiro ausente ou indevido, capacidade curta, bancos sobrepostos ou erro HIP
 * @llmdoc Grade ordenada `dim3(min(ceil(tokens / 8), 60)), dim3(256)` sem `hipExtAnyOrderLaunch` (`3` CTAs/WGP × `20` WGPs).
 */
inline void enfileirar_norma_adiando_residuo_com_saida_npu(
    const f3_qsahc::ParamHCNorma& parametros, float* fatoresAtencao,
    uint32_t tokens, const CapacidadesHC& capacidades, uint32_t* contadoresHCBaixo, uint32_t quantidadeContadores,
    const SaidaDensaNPUAdiada& saidaNPU, hipStream_t stream) {
    conferir_quantidade_prefill(tokens);
    const uint64_t residuo = multiplicar_bytes(tokens, dimensoes_modelo::HC_LARGURA * 4);
    const uint64_t injecao = multiplicar_bytes(tokens, dimensoes_modelo::HC_RAMOS * 4);
    constexpr uint32_t K_FATIA_SAIDA = propriedades_modelo::FLASH_NEXT ? 3072u : 2048u;
    constexpr uint32_t METADES_K_SAIDA = uint32_t(dimensoes_modelo::SAIDA_MISTURADOR) / K_FATIA_SAIDA;
    if (parametros.x_saida || !quantidadeContadores || !saidaNPU.c_src0 || !saidaNPU.c_src1 ||
        (METADES_K_SAIDA >= 3u && !saidaNPU.c_src2) ||
        !saidaNPU.caixa || !saidaNPU.erro_moe || saidaNPU.seq == 0ull)
        throw std::runtime_error("fused NPU output + deferred prefill norm: invalid descriptor or counters");
    if (capacidades.residuo < residuo ||
        capacidades.saidaBloco < multiplicar_bytes(tokens, dimensoes_modelo::OCULTO * 4) ||
        capacidades.injecao < injecao || capacidades.norma < dimensoes_modelo::HC_LARGURA * 4 ||
        capacidades.normado < multiplicar_bytes(tokens, dimensoes_modelo::PASSO_NORMADO * 2))
        throw std::runtime_error("fused NPU output + deferred prefill norm: short HC buffers");
    const IntervaloFusaoHC intervalos[] = {
        {parametros.x, residuo}, {parametros.y_bloco, multiplicar_bytes(tokens, dimensoes_modelo::OCULTO * 4)},
        {parametros.inject, injecao}, {parametros.w_norma, dimensoes_modelo::HC_LARGURA * 4},
        {parametros.normado, multiplicar_bytes(tokens, dimensoes_modelo::PASSO_NORMADO * 2)}, {fatoresAtencao, injecao},
        {contadoresHCBaixo, uint64_t(quantidadeContadores) * sizeof(uint32_t)}};
    exigir_intervalos_disjuntos(intervalos, std::size(intervalos), "fused NPU output + deferred prefill norm");
    const uint32_t blocosM8 = (tokens + 7u) >> 3;
    const uint32_t wgps = megakernel::topologia_wgp::wgps_dispositivo_atual();
    const uint32_t tetoCTAs = (wgps < 20u) ? std::max(1u, 3u * wgps) : 60u;
    const uint32_t ctas = std::min<uint32_t>(blocosM8, tetoCTAs);
    hipLaunchKernelGGL(hc_normar_adiando_residuo_4ramos_com_saida_npu, dim3(ctas), dim3(256), 0, stream,
                       parametros, fatoresAtencao, contadoresHCBaixo, quantidadeContadores, tokens, saidaNPU);
    const hipError_t erroHIP = hipGetLastError();
    if (erroHIP != hipSuccess)
        throw std::runtime_error(std::string("fused NPU output + deferred prefill norm: ") + hipGetErrorString(erroHIP));
}

/**
 * Combina um resíduo HC sem calcular uma norma que não terá consumidor.
 * @param parametros resíduos, saída do bloco e logits da injeção
 * @param elementos elementos F32 dos quatro ramos
 * @return void
 * @throws Não lança no device; a fronteira HIP confere o lançamento.
 * @llmdoc Mesmo fmaf de hc_normar_ramo<true>: x+y*2*sigmoid(inject/4).
 */
static __global__ void combinar_HC_prefill(f3_qsahc::ParamHCNorma parametros, uint64_t elementos) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elementos) return;
    const uint64_t token = i / dimensoes_modelo::HC_LARGURA;
    const uint32_t ramo = uint32_t(i / dimensoes_modelo::OCULTO) & 3u;
    const float fator = fator_injecao_HC(parametros.inject[token * dimensoes_modelo::HC_RAMOS + ramo]);
    parametros.x_saida[i] = fmaf(parametros.y_bloco[token * dimensoes_modelo::OCULTO + i % dimensoes_modelo::OCULTO],
                                 fator, parametros.x[i]);
}

/** @llmdoc Threads da CTA de combinar_residuo_adiado_normar_HC: as 256 threads virtuais do hc_normar_ramo<·,256>. */
constexpr uint32_t THREADS_COMBINACAO_FUNDIDA = 256;
/**
 * @llmdoc Ondas por SIMD de combinar_residuo_adiado_normar_HC, mínimo e máximo do
 *   amdgpu_waves_per_eu: 6 ondas/SIMD no Flash-Next (3 CTAs/WGP × 36,7 KiB de LDS <= 128 KiB/WGP para o cache de 9
 *   fatias de `shared.C_dn` + 4 escalares `uint32_t` da 10ª fatia + `w_reg[4][10]` + `v[4][10]` dentro do teto de 256
 *   VGPRs, 0 B/lane de spill) e 8 ondas/SIMD no Qwen4 (4 CTAs/WGP, acomodando 29,2 KiB de LDS/CTA <= 32 KiB/CU
 *   para o cache de 7 fatias de shared.C_dn + 4 escalares uint32_t da 8ª fatia + `w_reg[4][8]` em ~95 VGPRs, 0 B/lane
 *   de spill e rajada contínua de 40 cargas não-temporais em RESIDUO_A).
 */
#if defined(__gfx1151__)
constexpr int ONDAS_SIMD_COMBINACAO_FUNDIDA = propriedades_modelo::FLASH_NEXT ? 6 : 8;
#else
constexpr int ONDAS_SIMD_COMBINACAO_FUNDIDA = 4;
#endif
/**
 * @llmdoc CTAs de combinar_residuo_adiado_normar_HC: uma por WGP, 160 das 1.280 vagas de onda da placa. A combinação é
 *   limitada pela banda e já enche o barramento com elas; as vagas que sobram recebem o GEMM que o executor M8B lança ao
 *   lado, sem bit de barreira.
 */
constexpr uint32_t CTAS_COMBINACAO_FUNDIDA = 20;
/**
 * @llmdoc CTAs de `combinar_residuo_adiado_normar_HC` no pipeline NPU zero-drain (`2` CTAs/WGP × `20` WGPs = `40`
 *   CTAs sequenciais, saturando a banda LPDDR5X com cargas não-temporais enquanto retém `p.normado` no MALL de 32 MiB
 *   para `HCAtencao.baixo` invertido).
 */
constexpr uint32_t CTAS_COMBINACAO_FUNDIDA_DIRETA = 40;

/**
 * CTAs padrão de `combinar_residuo_adiado_normar_HC` dimensionadas aos WGPs ativos (`1` CTA por WGP).
 * @return uint32_t `CTAS_COMBINACAO_FUNDIDA` (`20`) quando `wgps >= 20`, ou `wgps` quando `wgps < 20`
 * @throws std::invalid_argument se `NAPKIN_SIMULAR_WGPS` for inválida
 * @throws std::runtime_error se a consulta HIP falhar
 * @llmdoc Mantém `20` CTAs idênticas no `gfx1151` (`wgps == 20`) e evita ondas ociosas em `gfx1150` (`8`) e `gfx1152` (`2`).
 */
inline uint32_t ctas_combinacao_fundida_atual() {
    const uint32_t wgps = megakernel::topologia_wgp::wgps_dispositivo_atual();
    return (wgps < 20u) ? std::max(1u, wgps) : CTAS_COMBINACAO_FUNDIDA;
}

/**
 * CTAs diretas de `combinar_residuo_adiado_normar_HC` dimensionadas aos WGPs ativos (`2` CTAs por WGP).
 * @return uint32_t `CTAS_COMBINACAO_FUNDIDA_DIRETA` (`40`) quando `wgps >= 20`, ou `2 * wgps` quando `wgps < 20`
 * @throws std::invalid_argument se `NAPKIN_SIMULAR_WGPS` for inválida
 * @throws std::runtime_error se a consulta HIP falhar
 * @llmdoc Usada em conjunto por `vincular_combinacao_direta_shared_onda` e `combinar_MoE` para manter `ctas_esperadas_macro` consistente.
 */
inline uint32_t ctas_combinacao_fundida_direta_atual() {
    const uint32_t wgps = megakernel::topologia_wgp::wgps_dispositivo_atual();
    return (wgps < 20u) ? std::max(1u, 2u * wgps) : CTAS_COMBINACAO_FUNDIDA_DIRETA;
}

/** @llmdoc Vista POD de 64 B idêntica a `cadeia_NPU_E3::CaixaSinalSharedE3` (compilável em ELF e COFF sem cabeçalhos XRT). */
struct alignas(64) CaixaSharedDiretaVista {
    uint64_t seq_a_pronto;
    uint64_t seq_c_gu_pronto;
    uint64_t seq_a_dn_pronto;
    uint64_t seq_vram_pronto;
    uint64_t seq_slot_livre;
    uint32_t ctas_preparo;
    uint32_t ctas_ponte;
    uint32_t erro_preparo;
    uint32_t erro_npu;
    uint32_t ctas_consumo;
    uint32_t reservado[1];
};
static_assert(sizeof(CaixaSharedDiretaVista) == 64u, "CaixaSharedDiretaVista must match 64 B cache line");

/** @llmdoc Parcela opcional produzida pelo pipeline MoE da NPU XDNA 2 (via `y_bf16` no MALL ou leitura direta dos ladrilhos
 *  `8x8` BF16 de `shared.C_dn`) para soma direta dentro de `combinar_residuo_adiado_normar_HC`, eliminando o RMW de
 *  `acumulador` e o lançamento intermediário de `acumular_moe_npu_camada_E3` nas camadas `1..39`. */
struct ParcelaMoENPUCombinacao {
    const uint16_t* y_bf16 = nullptr;
    const uint32_t* contadores_gpu = nullptr;
    const uint16_t* c_dn_shared_8x8 = nullptr;   ///< ponteiro GPU mapeado de `shared.C_dn[slot]` (ladrilhos `8x8` BF16)
    const float* compartilhado_shared = nullptr; ///< `sigmoid(logit_shared)` calculado por `projetar_roteador`
    const float* escala_down_shared = nullptr;   ///< escala por canal FP32 `[OCULTO]` de `shared_down_proj` (v2 INT8) ou `nullptr` (v1 MXFP4)
    void* caixa_shared = nullptr;                ///< `CaixaSinalSharedE3*` do `slot`
    uint64_t seq_shared = 0ull;                  ///< sequência monotônica esperada em `seq_vram_pronto`
    uint64_t prazo_ciclos_shared = 0ull;         ///< prazo em ciclos `__builtin_readsteadycounter`
    uint32_t desl_tok_macro = 0u;                ///< deslocamento de linhas deste sub-bloco dentro do macro `C_dn[slot]`
    uint32_t tokens_shared_sub = 0u;             ///< linhas cobertas pelo `shared_expert` neste sub-bloco (`0..tokens`)
    uint32_t ctas_esperadas_macro = 0u;          ///< total de CTAs que consomem este macro antes de liberar `seq_slot_livre`
};

/**
 * Resíduo da atenção adiado + acumulador MoE + combinação HC + norma HC seguinte de um token, num kernel só.
 * @param p x (resíduo antes da atenção, regravado no lugar), y_bloco (saída F32 da atenção), inject (logits da
 *   injeção do MoE), x_saida (o mesmo endereço de x), w_norma (peso da norma seguinte) e normado; carimbos não é lido
 * @param fatoresAtencao fatores F32 [M][4] da injeção da atenção gravados por hc_normar_adiando_residuo_4ramos
 * @param parcelas acumulador F32 [M][PASSO_ACUMULADOR] no começo da área de parcelas do MoE
 * @param erro latch de erro de dado do MoE
 * @param tokens linhas a tratar, a partir da primeira de cada banco
 * @param contadores contadores split-K do HC baixo do misturador seguinte, zerados pelo bloco 0
 * @param quantidadeContadores quantos contadores zerar
 * @param moeNPU parcela BF16 opcional calculada na NPU XDNA 2 (`y_bf16` ou leitura direta `8x8` de `c_dn_shared_8x8`)
 * @return void
 * @throws Não lança no device; o HOST confere forma e disjunção antes do lançamento.
 * @llmdoc Grade de até CTAS_COMBINACAO_FUNDIDA CTAs de 256 threads percorrendo blocos contíguos de 8 linhas (`b8 * 8 + sub`).
 *   A thread t trata as colunas d = t + 256e dos 4 ramos do token. Primeiro refaz x' = fmaf(yAtencao, fatorAtencao, x),
 *   e depois combina o MoE (incluindo leitura não-temporal coalescida `512 B` por onda dos ladrilhos `8x8` BF16 de
 *   `shared.C_dn` transposta via LDS uma única vez por bloco `b8` quando `c_dn_shared_8x8` está presente) e normaliza
 *   no lugar sobre `normado`.
 */
static __global__ void __launch_bounds__(THREADS_COMBINACAO_FUNDIDA)
__attribute__((amdgpu_waves_per_eu(ONDAS_SIMD_COMBINACAO_FUNDIDA, ONDAS_SIMD_COMBINACAO_FUNDIDA)))
combinar_residuo_adiado_normar_HC(
    const f3_qsahc::ParamHCNorma p, const float* __restrict__ fatoresAtencao, const float* __restrict__ parcelas,
    uint32_t* erro, uint32_t tokens, uint32_t* contadores, uint32_t quantidadeContadores,
    ParcelaMoENPUCombinacao moeNPU) {
    using f3_qsahc::HIDDEN;
    using f3_qsahc::HC;
    constexpr int POR = HIDDEN / int(THREADS_COMBINACAO_FUNDIDA);
    constexpr uint32_t N_DN_PAD = (uint32_t(HIDDEN) + 1023u) & ~1023u;
    constexpr size_t GRUPOS_CANAIS_C = size_t(N_DN_PAD >> 3);
    static_assert(POR * int(THREADS_COMBINACAO_FUNDIDA) == HIDDEN && THREADS_COMBINACAO_FUNDIDA == 256,
                  "the virtual threads of hc_normar_ramo<·,256>");
    if (blockIdx.x == 0)
        for (uint32_t i = threadIdx.x; i < quantidadeContadores; i += THREADS_COMBINACAO_FUNDIDA)
            __hip_atomic_store(&contadores[i], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (*erro) return;
    __shared__ float parciais[2][HC][8];
    const int t = int(threadIdx.x);
    float w_reg[HC][POR];
    const float* __restrict__ const w_norma = p.w_norma;
#pragma unroll
    for (int r = 0; r < HC; ++r)
#pragma unroll
        for (int e = 0; e < POR; ++e)
            w_reg[r][e] = w_norma[r * HIDDEN + t + 256 * e];

    constexpr int FATIAS_LDS_SH = (POR > 1) ? (POR - 1) : 1;
    static_assert(POR <= 10, "direct shared.C_dn path expects POR <= 10");
    __shared__ float lds_fat_at_b8[8][HC];
    __shared__ float lds_fat_moe_b8[8][HC];
    __shared__ float lds_w_sh_b8[8];
    __shared__ uint16_t lds_sh_cache[8][FATIAS_LDS_SH * 256 + 8];
    __shared__ uint32_t lds_ok;

    if (moeNPU.c_dn_shared_8x8 != nullptr) {
        if (threadIdx.x == 0u) {
            auto* cx = static_cast<CaixaSharedDiretaVista*>(moeNPU.caixa_shared);
            uint32_t ok = 1u;
            const uint64_t t0 = __builtin_readsteadycounter();
            uint64_t lido = __scoped_atomic_load_n(&cx->seq_vram_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            while (lido < moeNPU.seq_shared) {
                if (__builtin_readsteadycounter() - t0 > moeNPU.prazo_ciclos_shared) break;
                __builtin_amdgcn_s_sleep(8);
                lido = __scoped_atomic_load_n(&cx->seq_vram_pronto, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            }
            const uint32_t ep = __scoped_atomic_load_n(&cx->erro_preparo, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            const uint32_t en = __scoped_atomic_load_n(&cx->erro_npu, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            if (lido < moeNPU.seq_shared || lido == ~uint64_t(0) || ep != 0u || en != 0u) {
                atomicOr(erro, uint32_t(moe_grande::SHARED_NPU_FALHOU));
                ok = 0u;
            }
            lds_ok = ok;
        }
        __syncthreads();
        if (!lds_ok) return;
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
    }

    typedef uint32_t VecU4Sh __attribute__((ext_vector_type(4)));
    const uint32_t onda = uint32_t(t) >> 5;
    const uint32_t lane = uint32_t(t) & 31u;
    const uint32_t g_sub = lane >> 3;
    const uint32_t r_in = lane & 7u;
    const uint32_t blocos_m8 = (tokens + 7u) >> 3;
    for (uint32_t b8 = blockIdx.x; b8 < blocos_m8; b8 += gridDim.x) {
        const uint32_t m_base = b8 << 3;
        __syncthreads();
        if (t < 32) {
            const uint32_t s_loc = uint32_t(t) >> 2;
            const uint32_t r_loc = uint32_t(t) & 3u;
            const uint32_t m_loc = m_base + s_loc;
            if (m_loc < tokens) {
                lds_fat_at_b8[s_loc][r_loc] = fatoresAtencao[m_loc * HC + r_loc];
                float logit = p.inject[m_loc * HC + r_loc];
                // O logit é uniforme na linha: preserva a expansão VALU do expf bit a bit.
                asm volatile("" : "+v"(logit));
                lds_fat_moe_b8[s_loc][r_loc] = fator_injecao_HC(logit);
            }
        } else if (t < 40 && moeNPU.c_dn_shared_8x8 != nullptr) {
            const uint32_t s_loc = uint32_t(t - 32);
            const uint32_t m_loc = m_base + s_loc;
            if (m_loc < tokens && m_loc < moeNPU.tokens_shared_sub) {
                lds_w_sh_b8[s_loc] = moeNPU.compartilhado_shared[m_loc];
            }
        }

        uint32_t sh_ult0 = 0u, sh_ult1 = 0u, sh_ult2 = 0u, sh_ult3 = 0u;
        const bool b8_tem_sh = (moeNPU.c_dn_shared_8x8 != nullptr && m_base < moeNPU.tokens_shared_sub);
        if (b8_tem_sh) {
            const uint32_t b8_macro = (moeNPU.desl_tok_macro + m_base) >> 3;
            const uint16_t* const base_b8_ptr =
                moeNPU.c_dn_shared_8x8 + size_t(b8_macro) * GRUPOS_CANAIS_C * 64u;
            if constexpr (POR > FATIAS_LDS_SH) {
                const uint32_t qg_ult = uint32_t(FATIAS_LDS_SH) * 8u + onda;
                const VecU4Sh v_ult = __builtin_nontemporal_load(
                    reinterpret_cast<const VecU4Sh*>(base_b8_ptr + size_t(qg_ult) * 256u + size_t(lane) * 8u));
                *reinterpret_cast<uint4*>(&lds_sh_cache[r_in][onda * 32u + g_sub * 8u]) =
                    make_uint4(v_ult[0], v_ult[1], v_ult[2], v_ult[3]);
                __syncthreads();
                sh_ult0 = uint32_t(lds_sh_cache[0][t]) | (uint32_t(lds_sh_cache[1][t]) << 16);
                sh_ult1 = uint32_t(lds_sh_cache[2][t]) | (uint32_t(lds_sh_cache[3][t]) << 16);
                sh_ult2 = uint32_t(lds_sh_cache[4][t]) | (uint32_t(lds_sh_cache[5][t]) << 16);
                sh_ult3 = uint32_t(lds_sh_cache[6][t]) | (uint32_t(lds_sh_cache[7][t]) << 16);
                __syncthreads();
            }
#pragma unroll
            for (int e = 0; e < FATIAS_LDS_SH; ++e) {
                const uint32_t qg = uint32_t(e) * 8u + onda;
                const VecU4Sh v_nt = __builtin_nontemporal_load(
                    reinterpret_cast<const VecU4Sh*>(base_b8_ptr + size_t(qg) * 256u + size_t(lane) * 8u));
                *reinterpret_cast<uint4*>(&lds_sh_cache[r_in][uint32_t(e) * 256u + onda * 32u + g_sub * 8u]) =
                    make_uint4(v_nt[0], v_nt[1], v_nt[2], v_nt[3]);
            }
        }
        __syncthreads();
        for (uint32_t sub = 0u; sub < 8u; ++sub) {
            const uint32_t m = m_base + sub;
            if (m >= tokens) break;
            const uint32_t buf_p = sub & 1u;
            const bool tem_sh_m = (moeNPU.c_dn_shared_8x8 != nullptr && m < moeNPU.tokens_shared_sub);
            float v[HC][POR];
#pragma unroll
            for (int e = 0; e < POR; ++e) {
                const float a_e = __builtin_nontemporal_load(&p.y_bloco[size_t(m) * HIDDEN + t + 256 * e]);
#pragma unroll
                for (int r = 0; r < HC; ++r) {
                    const float x_ant = __builtin_nontemporal_load(&p.x[(size_t(m) * HC + r) * HIDDEN + t + 256 * e]);
                    v[r][e] = fmaf(a_e, lds_fat_at_b8[sub][r], x_ant);
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            const bool ler_gpu = !moeNPU.contadores_gpu ||
                (moeNPU.contadores_gpu[size_t(m) * moe_grande::BLOCOS_ACUMULADOR] != 0u);
            const float w_sh_m = tem_sh_m ? lds_w_sh_b8[sub] : 0.0f;
            float soma[HC];
#pragma unroll
            for (int r = 0; r < HC; ++r) soma[r] = 0.0f;
#pragma unroll
            for (int e = 0; e < POR; ++e) {
                const size_t col = size_t(t + 256 * e);
                float y_e = ler_gpu ? __builtin_nontemporal_load(&parcelas[size_t(m) * moe_grande::PASSO_ACUMULADOR + col]) : 0.0f;
                if (tem_sh_m) {
                    uint32_t raw_sh = 0u;
                    if (e < FATIAS_LDS_SH) {
                        raw_sh = uint32_t(lds_sh_cache[sub][e * 256 + t]);
                    } else {
                        const uint32_t par01 = (sub & 2u) ? sh_ult1 : sh_ult0;
                        const uint32_t par23 = (sub & 2u) ? sh_ult3 : sh_ult2;
                        const uint32_t par = (sub & 4u) ? par23 : par01;
                        raw_sh = (sub & 1u) ? (par >> 16) : (par & 0xFFFFu);
                    }
                    float val_sh = __uint_as_float(raw_sh << 16);
                    if (moeNPU.escala_down_shared != nullptr) {
                        val_sh *= moeNPU.escala_down_shared[col];
                    }
                    y_e = fmaf(val_sh, w_sh_m, y_e);
                } else if (moeNPU.y_bf16) {
                    y_e += __uint_as_float(uint32_t(moeNPU.y_bf16[size_t(m) * HIDDEN + col]) << 16);
                }
#pragma unroll
                for (int r = 0; r < HC; ++r) {
                    const size_t base = (size_t(m) * HC + r) * HIDDEN;
                    v[r][e] = fmaf(y_e, lds_fat_moe_b8[sub][r], v[r][e]);
                    __builtin_nontemporal_store(v[r][e], &p.x_saida[base + t + 256 * e]);
                    soma[r] += v[r][e] * v[r][e];
                }
            }
#pragma unroll
            for (int r = 0; r < HC; ++r) {
                const float s = f3_qsahc::soma_wave32(soma[r]);
                if ((t & 31) == 0) parciais[buf_p][r][t >> 5] = s;
            }
            __syncthreads();
            uint16_t* __restrict__ const normado = p.normado;
#pragma unroll
            for (int r = 0; r < HC; ++r) {
                const size_t base = size_t(m) * dimensoes_modelo::PASSO_NORMADO + r * HIDDEN;
                float s = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) s += parciais[buf_p][r][w];
                const float rr = rsqrtf(s / float(HIDDEN) + f3_qsahc::EPS);
#pragma unroll
                for (int e = 0; e < POR; ++e) {
                    const uint32_t proprio = uint32_t(f3_qsahc::f32_para_bf16(v[r][e] * rr * (1.0f + w_reg[r][e])));
                    const uint32_t viz = __shfl_xor(proprio, 1, 32);
                    if ((lane & 1u) == 0u) {
                        *reinterpret_cast<uint32_t*>(&normado[base + t + 256 * e]) = proprio | (viz << 16);
                    }
                }
            }
        }
    }

    if (moeNPU.c_dn_shared_8x8 != nullptr) {
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        __syncthreads();
        if (threadIdx.x == 0u) {
            auto* cx = static_cast<CaixaSharedDiretaVista*>(moeNPU.caixa_shared);
            const uint32_t feitos =
                __scoped_atomic_fetch_add(&cx->ctas_consumo, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_SYSTEM) + 1u;
            if (feitos == moeNPU.ctas_esperadas_macro) {
                cx->ctas_consumo = 0u;
                __scoped_atomic_store_n(&cx->seq_slot_livre, moeNPU.seq_shared, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
            }
        }
    }
}

/**
 * Enfileira a combinação com o resíduo da atenção adiado, zerando os contadores do HC baixo seguinte.
 * @param parametros x (= x_saida), y_bloco (saída da atenção), inject (logits do MoE), w_norma (norma seguinte) e
 *   normado; carimbos tem de ser nulo
 * @param fatoresAtencao fatores da injeção da atenção gravados pela norma adiada da mesma camada
 * @param tokens linhas do bloco externo
 * @param capacidades capacidades reais dos spans HC
 * @param parcelas área de parcelas do MoE, com o acumulador [M][PASSO_ACUMULADOR] no começo
 * @param erro latch de erro de dado do MoE
 * @param contadoresHCBaixo contadores split-K do HC baixo que o chamador enfileira logo depois
 * @param quantidadeContadores quantidade de contadores (pelo menos 1)
 * @param stream stream único da cadeia de prefill
 * @param moeNPU parcela opcional calculada na NPU XDNA 2
 * @param maxCTAs teto de CTAs do lançamento (`CTAS_COMBINACAO_FUNDIDA` com GEMM ao lado, `CTAS_COMBINACAO_FUNDIDA_DIRETA` sozinho)
 * @return void
 * @throws std::runtime_error x_saida diferente de x, ponteiro ausente, capacidade curta, bancos sobrepostos ou erro
 *   imediato de lançamento
 * @llmdoc Só na camada em que a norma adiada rodou. O resíduo
 *   novo é gravado exatamente sobre x (único alias aceito); os demais bancos, inclusive a área inteira de parcelas
 *   que o controle confere, são dois a dois disjuntos.
 */
inline void enfileirar_combinacao_residuo_adiado_normar_HC(const f3_qsahc::ParamHCNorma& parametros,
    const float* fatoresAtencao, uint32_t tokens, const CapacidadesHC& capacidades, const float* parcelas,
    uint32_t* erro, uint32_t* contadoresHCBaixo, uint32_t quantidadeContadores, hipStream_t stream,
    ParcelaMoENPUCombinacao moeNPU = {}, uint32_t maxCTAs = ctas_combinacao_fundida_atual()) {
    conferir_quantidade_prefill(tokens);
    const uint64_t residuo = multiplicar_bytes(tokens, dimensoes_modelo::HC_LARGURA * 4);
    const uint64_t injecao = multiplicar_bytes(tokens, dimensoes_modelo::HC_RAMOS * 4);
    if (parametros.x_saida != parametros.x || !quantidadeContadores)
        throw std::runtime_error("deferred prefill combination: x_saida different from x, empty stamps or counters");
    if (capacidades.residuo < residuo || capacidades.novoResiduo < residuo ||
        capacidades.saidaBloco < multiplicar_bytes(tokens, dimensoes_modelo::OCULTO * 4) ||
        capacidades.injecao < injecao || capacidades.norma < dimensoes_modelo::HC_LARGURA * 4 ||
        capacidades.normado < multiplicar_bytes(tokens, dimensoes_modelo::PASSO_NORMADO * 2))
        throw std::runtime_error("deferred prefill combination: short HC buffers");
    const bool usaMoENPU = (moeNPU.y_bf16 != nullptr || moeNPU.c_dn_shared_8x8 != nullptr);
    const uint64_t bytesParcelasConferidas = usaMoENPU
        ? multiplicar_bytes(tokens, uint64_t(moe_grande::PASSO_ACUMULADOR) * sizeof(float))
        : multiplicar_bytes(multiplicar_bytes(tokens, moe_grande::LINHAS_ARENA_PARCELAS), uint64_t(moe_grande::OCULTO) * 4);
    IntervaloFusaoHC intervalos[12] = {
        {parametros.x, residuo}, {parametros.y_bloco, multiplicar_bytes(tokens, dimensoes_modelo::OCULTO * 4)},
        {fatoresAtencao, injecao}, {parametros.inject, injecao},
        {parametros.w_norma, dimensoes_modelo::HC_LARGURA * 4},
        {parcelas, bytesParcelasConferidas},
        {erro, sizeof(uint32_t)}, {parametros.normado, multiplicar_bytes(tokens, dimensoes_modelo::PASSO_NORMADO * 2)},
        {contadoresHCBaixo, uint64_t(quantidadeContadores) * sizeof(uint32_t)}};
    size_t numIntervalos = 9u;
    if (moeNPU.y_bf16) {
        intervalos[numIntervalos++] = {moeNPU.y_bf16, multiplicar_bytes(tokens, uint64_t(dimensoes_modelo::OCULTO) * 2)};
    }
    if (moeNPU.contadores_gpu) {
        intervalos[numIntervalos++] = {
            moeNPU.contadores_gpu, multiplicar_bytes(tokens, uint64_t(moe_grande::BLOCOS_ACUMULADOR) * 4)};
    }
    if (moeNPU.c_dn_shared_8x8 && moeNPU.compartilhado_shared && moeNPU.tokens_shared_sub > 0u) {
        intervalos[numIntervalos++] = {
            moeNPU.compartilhado_shared, multiplicar_bytes(moeNPU.tokens_shared_sub, sizeof(float))};
    }
    exigir_intervalos_disjuntos(intervalos, numIntervalos, "deferred prefill combination");
    const uint32_t blocos_m8 = (tokens + 7u) >> 3;
    const uint32_t ctas = std::min(blocos_m8, maxCTAs);
    hipLaunchKernelGGL(combinar_residuo_adiado_normar_HC, dim3(ctas),
                       dim3(THREADS_COMBINACAO_FUNDIDA), 0, stream, parametros, fatoresAtencao, parcelas, erro, tokens,
                       contadoresHCBaixo, quantidadeContadores, moeNPU);
    const hipError_t erroHIP = hipGetLastError();
    if (erroHIP != hipSuccess)
        throw std::runtime_error(std::string("deferred prefill combination: ") + hipGetErrorString(erroHIP));
}

/**
 * Enfileira somente a combinação depois do MoE.
 * @param parametros buffers do contrato HC
 * @param tokens linhas do bloco externo
 * @param capacidades capacidades reais dos spans
 * @param stream stream único da cadeia
 * @return void
 * @throws std::runtime_error contrato ou lançamento inválido
 * @llmdoc Evita normalizar antes da PLE da camada1; a próxima norma ocorre
 *   sobre o resíduo efetivamente consumido pelo próximo mixer.
 */
inline void enfileirar_combinacao(const f3_qsahc::ParamHCNorma& parametros, uint32_t tokens,
                                 const CapacidadesHC& capacidades, hipStream_t stream) {
    conferir_quantidade_prefill(tokens);
    if (!parametros.x || !parametros.y_bloco ||
        !parametros.inject || !parametros.x_saida ||
        capacidades.residuo < uint64_t(tokens) * dimensoes_modelo::HC_LARGURA * 4 ||
        capacidades.novoResiduo < uint64_t(tokens) * dimensoes_modelo::HC_LARGURA * 4 ||
        capacidades.saidaBloco < uint64_t(tokens) * dimensoes_modelo::OCULTO * 4 ||
        capacidades.injecao < uint64_t(tokens) * dimensoes_modelo::HC_RAMOS * 4)
        throw std::runtime_error("invalid prefill HC combination buffers");
    const uint64_t elementos = uint64_t(tokens) * dimensoes_modelo::HC_LARGURA;
    hipLaunchKernelGGL(combinar_HC_prefill, dim3(unsigned((elementos + 255) / 256)), dim3(256), 0, stream,
                      parametros, elementos);
    const hipError_t erro = hipGetLastError();
    if (erro != hipSuccess)
        throw std::runtime_error(std::string("prefill HC combination: ") + hipGetErrorString(erro));
}

/**
 * Calcula `shared_gate_proj` e `shared_up_proj` em INT8 W8A16 via WMMA `16×16×16` BF16→FP32 para `qtd_tok` tokens do
 * prefill, aplica `SwiGLU` em FP32 e grava a decomposição exata em 2 BF16 (`sw_hi`, `sw_lo`) sem spill.
 *
 * @param gate_peso banco INT8 `[MOE_INTERMEDIARIO, OCULTO]` contíguo
 * @param gate_escala banco FP32 `[MOE_INTERMEDIARIO]`
 * @param up_peso banco INT8 `[MOE_INTERMEDIARIO, OCULTO]` contíguo
 * @param up_escala banco FP32 `[MOE_INTERMEDIARIO]`
 * @param x ativação BF16 `[qtd_tok, OCULTO]` com passo `OCULTO`
 * @param qtd_tok quantidade de tokens (`>= 1`)
 * @param sw_hi destino BF16 `[qtd_tok, MOE_INTERMEDIARIO]` da parte alta do `SwiGLU`
 * @param sw_lo destino BF16 `[qtd_tok, MOE_INTERMEDIARIO]` do resíduo `sw - bf16(sw_hi)`
 * @return void
 * @llmdoc Grade `(MOE_INTERMEDIARIO / 32, ceil(qtd_tok / 32)) × 128` (`4` ondas wave32: ladrilho `32×32` por CTA).
 *   Converte `INT8 -> BF16` sem perda (`|int8| <= 127`) e preserva ~16 bits de mantissa do `SwiGLU` FP32 no par
 *   `(sw_hi, sw_lo)` para consumo em WMMA pela redução.
 */
static __global__ void __launch_bounds__(128) shared_porta_expansao_wmma_prefill_w8a16(
    const int8_t* __restrict__ gate_peso, const float* __restrict__ gate_escala,
    const int8_t* __restrict__ up_peso, const float* __restrict__ up_escala,
    const uint16_t* __restrict__ x, uint32_t qtd_tok,
    uint16_t* __restrict__ sw_hi, uint16_t* __restrict__ sw_lo) {
    constexpr int K = int(dimensoes_modelo::OCULTO);
    constexpr int N = int(dimensoes_modelo::MOE_INTERMEDIARIO);
    static_assert(K % 64 == 0 && N % 32 == 0, "prefill shared_expert gate/up requires K % 64 == 0 and INTER % 32 == 0");

    alignas(16) __shared__ uint16_t s_x[32][72];

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t metade = lane >> 4;
    const uint32_t onda_m = onda >> 1;
    const uint32_t onda_n = onda & 1u;

    const uint32_t base_m = blockIdx.y * 32u;
    const uint32_t base_n = blockIdx.x * 32u + onda_n * 16u;
    const uint32_t col_n = base_n + l16;

    const int8_t* const pg_linha = gate_peso + size_t(col_n) * size_t(K) + size_t(metade) * 32u;
    const int8_t* const pu_linha = up_peso + size_t(col_n) * size_t(K) + size_t(metade) * 32u;

    f3_gdn::v8f32 acc_g = {0, 0, 0, 0, 0, 0, 0, 0};
    f3_gdn::v8f32 acc_u = {0, 0, 0, 0, 0, 0, 0, 0};

    auto perm_c = [](const f3_gdn::v4i32& v) __attribute__((always_inline)) {
        f3_gdn::v4i32 o;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            o[i] = __builtin_amdgcn_permlanex16(v[i], v[i], 0x76543210u, 0xfedcba98u, false, false);
        return o;
    };

    for (int k0 = 0; k0 < K; k0 += 64) {
#pragma unroll
        for (uint32_t c = 0u; c < 2u; ++c) {
            const uint32_t idx_u4 = tid + c * 128u;
            const uint32_t r_loc = idx_u4 >> 3;
            const uint32_t k_u4 = idx_u4 & 7u;
            const uint32_t tok = base_m + r_loc;
            const uint4 val = (tok < qtd_tok)
                ? *reinterpret_cast<const uint4*>(x + size_t(tok) * size_t(K) + size_t(k0) + size_t(k_u4) * 8u)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_x[r_loc][k_u4 * 8u]) = val;
        }
        __syncthreads();

        const auto* pg64 = reinterpret_cast<const f3_gdn::v4i32*>(pg_linha + k0);
        const auto* pu64 = reinterpret_cast<const f3_gdn::v4i32*>(pu_linha + k0);
        const f3_gdn::v4i32 g0 = f3_gdn::carregar_peso<false>(pg64 + 0);
        const f3_gdn::v4i32 g1 = f3_gdn::carregar_peso<false>(pg64 + 1);
        const f3_gdn::v4i32 u0 = f3_gdn::carregar_peso<false>(pu64 + 0);
        const f3_gdn::v4i32 u1 = f3_gdn::carregar_peso<false>(pu64 + 1);
        const f3_gdn::v4i32 go0 = perm_c(g0), go1 = perm_c(g1);
        const f3_gdn::v4i32 uo0 = perm_c(u0), uo1 = perm_c(u1);

        const uint16_t* const pa = &s_x[onda_m * 16u + l16][0];
        const auto a0 = f3_gdn::ler_fragmento(pa + 0);
        const auto a1 = f3_gdn::ler_fragmento(pa + 16);
        const auto a2 = f3_gdn::ler_fragmento(pa + 32);
        const auto a3 = f3_gdn::ler_fragmento(pa + 48);

        acc_g = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, f3_gdn::int8_para_bf16(metade ? go0 : g0), acc_g);
        acc_u = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, f3_gdn::int8_para_bf16(metade ? uo0 : u0), acc_u);
        acc_g = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, f3_gdn::int8_para_bf16(metade ? go1 : g1), acc_g);
        acc_u = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, f3_gdn::int8_para_bf16(metade ? uo1 : u1), acc_u);
        acc_g = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a2, f3_gdn::int8_para_bf16(metade ? g0 : go0), acc_g);
        acc_u = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a2, f3_gdn::int8_para_bf16(metade ? u0 : uo0), acc_u);
        acc_g = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a3, f3_gdn::int8_para_bf16(metade ? g1 : go1), acc_g);
        acc_u = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a3, f3_gdn::int8_para_bf16(metade ? u1 : uo1), acc_u);
        __syncthreads();
    }

    const float esc_g = gate_escala[col_n];
    const float esc_u = up_escala[col_n];
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t tok = base_m + onda_m * 16u + 2u * i + metade;
        if (tok < qtd_tok) {
            const float g = acc_g[i] * esc_g;
            const float u = acc_u[i] * esc_u;
            const float sw = (g / (1.0f + expf(-g))) * u;
            const uint16_t hi = f3_qsahc::f32_para_bf16(sw);
            const float rem = isfinite(sw) ? (sw - f3_qsahc::bf16_para_f32(hi)) : 0.0f;
            const uint16_t lo = (fabsf(rem) > 0.0f) ? f3_qsahc::f32_para_bf16(rem) : uint16_t(0u);
            const size_t pos = size_t(tok) * size_t(N) + size_t(col_n);
            sw_hi[pos] = hi;
            sw_lo[pos] = lo;
        }
    }
}

/**
 * Calcula `shared_down_proj` em INT8 W8A16 via WMMA `16×16×16` BF16→FP32 sobre `(sw_hi, sw_lo)` e soma a parcela
 * ponderada por `compartilhado[tok_ini + t]` diretamente no acumulador do MoE (`parcelas` ou `saida`).
 *
 * @param down_peso banco INT8 `[OCULTO, MOE_INTERMEDIARIO]` contíguo
 * @param down_escala banco FP32 `[OCULTO]`
 * @param sw_hi parte alta BF16 `[qtd_tok, MOE_INTERMEDIARIO]` do `SwiGLU`
 * @param sw_lo resíduo BF16 `[qtd_tok, MOE_INTERMEDIARIO]` do `SwiGLU`
 * @param compartilhado pesos `sigmoid(portaCompartilhada · x)` da fatia completa
 * @param tok_ini primeiro token da subfaixa GPU na fatia
 * @param qtd_tok quantidade de tokens da subfaixa GPU (`>= 1`)
 * @param dst_acum acumulador FP32 da fatia completa (`parcelas` ou `saida`)
 * @param passo_acum passo em floats entre linhas de `dst_acum` (`PASSO_ACUMULADOR` ou `OCULTO`)
 * @param contadores contadores GPU opcionais `[tokens_fatia, BLOCOS_ACUMULADOR]` (somente leitura)
 * @return void
 * @llmdoc Carrega `down_peso` uma única vez da VRAM e acumula `WMMA(sw_hi, W) + WMMA(sw_lo, W)` em FP32. Quando
 *   `contadores` indica `0` parcelas GPU anteriores no bloco de 64 canais (todos os roteados cedidos ao RoTi NPU),
 *   inicializa `dst_acum = parcela` sem ler lixo anterior; caso contrário soma `dst_acum += parcela`.
 */
static __global__ void __launch_bounds__(128) shared_reducao_wmma_prefill_w8a16(
    const int8_t* __restrict__ down_peso, const float* __restrict__ down_escala,
    const uint16_t* __restrict__ sw_hi, const uint16_t* __restrict__ sw_lo,
    const float* __restrict__ compartilhado, uint32_t tok_ini, uint32_t qtd_tok,
    float* __restrict__ dst_acum, uint32_t passo_acum, const uint32_t* __restrict__ contadores) {
    constexpr int K = int(dimensoes_modelo::MOE_INTERMEDIARIO);
    constexpr int N = int(dimensoes_modelo::OCULTO);
    static_assert(K % 64 == 0 && N % 32 == 0, "prefill shared_expert down requires INTER % 64 == 0 and OCULTO % 32 == 0");

    alignas(16) __shared__ uint16_t s_hi[32][72];
    alignas(16) __shared__ uint16_t s_lo[32][72];

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t metade = lane >> 4;
    const uint32_t onda_m = onda >> 1;
    const uint32_t onda_n = onda & 1u;

    const uint32_t base_m = blockIdx.y * 32u;
    const uint32_t base_n = blockIdx.x * 32u + onda_n * 16u;
    const uint32_t col_n = base_n + l16;

    const int8_t* const pd_linha = down_peso + size_t(col_n) * size_t(K) + size_t(metade) * 32u;
    f3_gdn::v8f32 acc = {0, 0, 0, 0, 0, 0, 0, 0};

    auto perm_c = [](const f3_gdn::v4i32& v) __attribute__((always_inline)) {
        f3_gdn::v4i32 o;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            o[i] = __builtin_amdgcn_permlanex16(v[i], v[i], 0x76543210u, 0xfedcba98u, false, false);
        return o;
    };

    for (int k0 = 0; k0 < K; k0 += 64) {
#pragma unroll
        for (uint32_t c = 0u; c < 2u; ++c) {
            const uint32_t idx_u4 = tid + c * 128u;
            const uint32_t r_loc = idx_u4 >> 3;
            const uint32_t k_u4 = idx_u4 & 7u;
            const uint32_t tok = base_m + r_loc;
            const size_t off = size_t(tok) * size_t(K) + size_t(k0) + size_t(k_u4) * 8u;
            const uint4 v_hi = (tok < qtd_tok) ? *reinterpret_cast<const uint4*>(sw_hi + off) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 v_lo = (tok < qtd_tok) ? *reinterpret_cast<const uint4*>(sw_lo + off) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_hi[r_loc][k_u4 * 8u]) = v_hi;
            *reinterpret_cast<uint4*>(&s_lo[r_loc][k_u4 * 8u]) = v_lo;
        }
        __syncthreads();

        const auto* pd64 = reinterpret_cast<const f3_gdn::v4i32*>(pd_linha + k0);
        const f3_gdn::v4i32 d0 = f3_gdn::carregar_peso<false>(pd64 + 0);
        const f3_gdn::v4i32 d1 = f3_gdn::carregar_peso<false>(pd64 + 1);
        const f3_gdn::v4i32 do0 = perm_c(d0), do1 = perm_c(d1);
        const auto b0 = f3_gdn::int8_para_bf16(metade ? do0 : d0);
        const auto b1 = f3_gdn::int8_para_bf16(metade ? do1 : d1);
        const auto b2 = f3_gdn::int8_para_bf16(metade ? d0 : do0);
        const auto b3 = f3_gdn::int8_para_bf16(metade ? d1 : do1);

        const uint16_t* const p_hi = &s_hi[onda_m * 16u + l16][0];
        const uint16_t* const p_lo = &s_lo[onda_m * 16u + l16][0];
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(f3_gdn::ler_fragmento(p_hi + 0), b0, acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(f3_gdn::ler_fragmento(p_lo + 0), b0, acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(f3_gdn::ler_fragmento(p_hi + 16), b1, acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(f3_gdn::ler_fragmento(p_lo + 16), b1, acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(f3_gdn::ler_fragmento(p_hi + 32), b2, acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(f3_gdn::ler_fragmento(p_lo + 32), b2, acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(f3_gdn::ler_fragmento(p_hi + 48), b3, acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(f3_gdn::ler_fragmento(p_lo + 48), b3, acc);
        __syncthreads();
    }

    const float esc_d = down_escala[col_n];
    const uint32_t bloco_c = col_n / moe_grande::CANAIS_ITEM_REDUCAO;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t t_loc = base_m + onda_m * 16u + 2u * i + metade;
        if (t_loc < qtd_tok) {
            const uint32_t tok_global = tok_ini + t_loc;
            const float w_sh = compartilhado[tok_global];
            const float parcela = (acc[i] * esc_d) * w_sh;
            const bool tem_ant = (contadores == nullptr) ||
                (contadores[size_t(tok_global) * moe_grande::BLOCOS_ACUMULADOR + bloco_c] != 0u);
            float& cel = dst_acum[size_t(tok_global) * size_t(passo_acum) + size_t(col_n)];
            cel = tem_ant ? (cel + parcela) : parcela;
        }
    }
}

/**
 * Soma `+1` em `contadores_gpu` nos tokens `[tok_ini, tok_ini + qtd_tok)` após a redução INT8 do `shared_expert` na GPU,
 * preservando o invariante `contadores_gpu == k_roti_gpu + 1` consumido por `acumular_roti_esparso_em_parcelas_E3`,
 * `acumular_moe_npu_camada_E3` e `combinar_residuo_adiado_normar_HC`.
 *
 * @param contadores contadores `[tokens_fatia, BLOCOS_ACUMULADOR]`
 * @param tok_ini primeiro token coberto pelo `shared_expert` INT8 na GPU
 * @param qtd_tok quantidade de tokens cobertos
 * @return void
 * @llmdoc Lançado em sequência após `shared_reducao_wmma_prefill_w8a16`, sem corrida entre CTAs.
 */
static __global__ void __launch_bounds__(256) somar_contadores_shared_int8_prefill(
    uint32_t* __restrict__ contadores, uint32_t tok_ini, uint32_t qtd_tok) {
    const size_t total = size_t(qtd_tok) * size_t(moe_grande::BLOCOS_ACUMULADOR);
    const size_t base = size_t(tok_ini) * size_t(moe_grande::BLOCOS_ACUMULADOR);
    for (size_t idx = size_t(blockIdx.x) * 256u + size_t(threadIdx.x); idx < total; idx += size_t(gridDim.x) * 256u) {
        contadores[base + idx] += 1u;
    }
}

/**
 * Enfileira a execução W8A16 INT8 do `shared_expert` para os tokens `[tok_ini, tok_ini + qtd_tok)` do prefill GPU.
 *
 * @param gate_peso `shared_gate_proj.peso` INT8 `[MOE_INTERMEDIARIO, OCULTO]`
 * @param gate_escala `shared_gate_proj.escala` FP32 `[MOE_INTERMEDIARIO]`
 * @param up_peso `shared_up_proj.peso` INT8 `[MOE_INTERMEDIARIO, OCULTO]`
 * @param up_escala `shared_up_proj.escala` FP32 `[MOE_INTERMEDIARIO]`
 * @param down_peso `shared_down_proj.peso` INT8 `[OCULTO, MOE_INTERMEDIARIO]`
 * @param down_escala `shared_down_proj.escala` FP32 `[OCULTO]`
 * @param x_fatia ativação BF16 `[tokens_fatia, OCULTO]` da fatia MoE
 * @param compartilhado_fatia coeficientes `sigmoid(portaCompartilhada · x)` `[tokens_fatia]`
 * @param tok_ini primeiro token a processar na GPU (`tokensSharedNPU`)
 * @param qtd_tok quantidade de tokens a processar (`tokens_fatia - tok_ini`)
 * @param rascunho_intermediario área `trabalho.saidas.intermediario` já livre após `calcular_reducao` (`>= 4 * qtd_tok * INTER` B)
 * @param dst_acum acumulador FP32 da fatia (`trabalho.saidas.parcelas` ou `trabalho.saidas.saida`)
 * @param passo_acum passo em floats de `dst_acum` (`PASSO_ACUMULADOR` ou `OCULTO`)
 * @param contadores_gpu contadores `[tokens_fatia, BLOCOS_ACUMULADOR]` de `s.parcelas`
 * @param fluxo stream ordenado do prefill
 * @param scratch_p6b scratch opcional para descompactar `Int8-6b-Patch`
 * @param bytes_scratch_p6b capacidade em bytes de `scratch_p6b`
 * @param somar_contadores verdadeiro somente quando há lotes roteados cedidos à NPU que leem `contadores_gpu` depois
 * @return void
 * @throws std::runtime_error falha imediata de lançamento HIP
 * @llmdoc Reutiliza `trabalho.saidas.intermediario` (ocioso após a redução dos roteados) com `0` bytes extras de arena,
 *   e só incrementa `contadores_gpu` em `+1` quando `somar_contadores` é verdadeiro (`lotesRoTi > 0`).
 */
inline void enfileirar_shared_int8_prefill(
    const int8_t* gate_peso, const float* gate_escala,
    const int8_t* up_peso, const float* up_escala,
    const int8_t* down_peso, const float* down_escala,
    const uint16_t* x_fatia, const float* compartilhado_fatia,
    uint32_t tok_ini, uint32_t qtd_tok,
    uint16_t* rascunho_intermediario,
    float* dst_acum, uint32_t passo_acum,
    uint32_t* contadores_gpu,
    hipStream_t fluxo,
    int8_t* scratch_p6b = nullptr,
    size_t bytes_scratch_p6b = 0,
    bool somar_contadores = true) {
    if (qtd_tok == 0u) return;
    constexpr uint32_t INTER = uint32_t(dimensoes_modelo::MOE_INTERMEDIARIO);
    constexpr uint32_t OCULTO = uint32_t(dimensoes_modelo::OCULTO);
    constexpr size_t BYTES_MAT_SH =
        int8_6b_patch_lossless::alinhar_bytes_p6b(size_t(INTER) * size_t(OCULTO), 256u);
    const uint32_t blocos_m = (qtd_tok + 31u) / 32u;
    uint16_t* const sw_hi = rascunho_intermediario;
    uint16_t* const sw_lo = rascunho_intermediario + size_t(qtd_tok) * size_t(INTER);
    const uint16_t* const x_sub = x_fatia + size_t(tok_ini) * size_t(OCULTO);

    int8_t* base_p6b = scratch_p6b;
    size_t cap_p6b = bytes_scratch_p6b;
    if (!base_p6b && (int8_6b_patch_lossless::eh_banco_int8_6b_patch(gate_peso) ||
                      int8_6b_patch_lossless::eh_banco_int8_6b_patch(up_peso) ||
                      int8_6b_patch_lossless::eh_banco_int8_6b_patch(down_peso))) {
        const uintptr_t apos_sw = reinterpret_cast<uintptr_t>(sw_lo + size_t(qtd_tok) * size_t(INTER));
        const uintptr_t ini_alinhado = (apos_sw + 255u) & ~uintptr_t(255u);
        const size_t total_inter = 16u * size_t(qtd_tok) * size_t(INTER);
        const uintptr_t lim_inter = reinterpret_cast<uintptr_t>(rascunho_intermediario) + total_inter;
        if (ini_alinhado < lim_inter) {
            base_p6b = reinterpret_cast<int8_t*>(ini_alinhado);
            cap_p6b = size_t(lim_inter - ini_alinhado);
        }
    }
    const int8_t* const gate_mat = int8_6b_patch_lossless::materializar_int8_6b_patch_se_comprimido(
        gate_peso, base_p6b, cap_p6b, INTER, OCULTO, OCULTO, fluxo);
    int8_t* const base_up = (base_p6b && cap_p6b > BYTES_MAT_SH) ? (base_p6b + BYTES_MAT_SH) : nullptr;
    const size_t cap_up = (base_p6b && cap_p6b > BYTES_MAT_SH) ? (cap_p6b - BYTES_MAT_SH) : 0u;
    const int8_t* const up_mat = int8_6b_patch_lossless::materializar_int8_6b_patch_se_comprimido(
        up_peso, base_up, cap_up, INTER, OCULTO, OCULTO, fluxo);

    hipLaunchKernelGGL(shared_porta_expansao_wmma_prefill_w8a16, dim3(INTER / 32u, blocos_m), dim3(128), 0, fluxo,
                       gate_mat, gate_escala, up_mat, up_escala, x_sub, qtd_tok, sw_hi, sw_lo);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess)
        throw std::runtime_error(std::string("prefill INT8 shared_expert gate/up: ") + hipGetErrorString(err));

    const int8_t* const down_mat = int8_6b_patch_lossless::materializar_int8_6b_patch_se_comprimido(
        down_peso, base_p6b, cap_p6b, OCULTO, INTER, INTER, fluxo);

    hipLaunchKernelGGL(shared_reducao_wmma_prefill_w8a16, dim3(OCULTO / 32u, blocos_m), dim3(128), 0, fluxo,
                       down_mat, down_escala, sw_hi, sw_lo, compartilhado_fatia, tok_ini, qtd_tok,
                       dst_acum, passo_acum, contadores_gpu);
    err = hipGetLastError();
    if (err != hipSuccess)
        throw std::runtime_error(std::string("prefill INT8 shared_expert down: ") + hipGetErrorString(err));

    if (contadores_gpu != nullptr && somar_contadores) {
        const uint32_t total_cnt = qtd_tok * moe_grande::BLOCOS_ACUMULADOR;
        const uint32_t ctas_cnt = std::min<uint32_t>((total_cnt + 255u) / 256u, 64u);
        hipLaunchKernelGGL(somar_contadores_shared_int8_prefill, dim3(std::max(1u, ctas_cnt)), dim3(256), 0, fluxo,
                           contadores_gpu, tok_ini, qtd_tok);
        err = hipGetLastError();
        if (err != hipSuccess)
            throw std::runtime_error(std::string("prefill INT8 shared_expert counters: ") + hipGetErrorString(err));
    }
}

}  // namespace megakernel::prefill_grande
