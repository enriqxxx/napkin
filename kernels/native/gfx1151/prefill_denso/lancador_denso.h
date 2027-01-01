/**
 * Lançador HIP dos GEMMs densos/HC de bloco grande do porte Windows 395.
 *
 * Responsabilidades:
 * - consumir o contrato C++ puro do executor, sem alocar ou carregar pesos;
 * - lançar somente variantes de produção, com os contadores S8 do HC baixo já zerados pelo kernel anterior do stream;
 * - devolver falhas HIP por exceção explícita, sem sincronização global implícita;
 * - selecionar as representações privadas GDN/QSA pelo mesmo plano F32 integral;
 * - em lançamentos MXFP4 com cauda INT8 de portas GDN b|a (pesoAB), restringir a grade MXFP4 às colunas
 *   [0, inicioAB) e enfileirar sobrescrever_portas_ab_denso_w8a16 em [inicioAB, inicioAB + linhasAB) com
 *   hipExtAnyOrderLaunch (memória disjunta, preservando a sobreposição com a recorrência GDN);
 * - lançar a saída GDN K64 por faixa de linhas, com ou sem bit de barreira, para sobrepô-la à recorrência;
 * - lançar a entrada GDN N256 blocada por faixa de linhas, com ou sem bit de barreira, na mesma instância da rota
 *   inteira, aceitando blocos de 256 a 2048 linhas e a última faixa com cauda não múltipla de 128;
 * - lançar a última linha incompleta (resto de 1 a 64 tokens, como a cauda M1856) com ladrilho 64x128 logo depois
 *   do lançamento principal, no mesmo stream;
 * - lançar o HC baixo no ladrilho 128x336 S8 quando o plano o pede e, no M2048, como 15 linhas 128x336 mais a
 *   última linha em 64x336 sobre fatias disjuntas de parciais/contadores (hipExtAnyOrderLaunch na 2ª etapa), para
 *   fechar as rodadas de CTAs nos 20 WGPs sem barreira intermediária;
 * - lançar o HC baixo do modelo com 260 linhas de peso, acima de 96 tokens, nos ladrilhos próprios de gemm_hc_baixo.h:
 *   K inteiro com uma CTA por WGP a partir de 640 tokens e uma parte de K por CTA abaixo;
 * - lançar a entrada QSA elegível (m >= 256 múltiplo de 256) e o HC cima com m >= 128 no ladrilho 128x256
 *   (instâncias blocada QSA N256 e HC cima N256), com cauda 64x128 apenas quando sobra resto de 1 a 64 tokens;
 * - lançar os blocos de até 96 tokens em ladrilhos com uma linha só (lancar_densa_poucos_tokens e o HC baixo 96x48);
 * - lançar as saídas de K grande (out_proj GDN e o_proj QSA) em rodadas cheias de 128x256 mais a sobra em ladrilhos
 *   menores, sem barreira entre as peças (lancar_saida_dividida);
 * - exigir no HC cima N256 normado e saidaBF16 disjuntos, condição do epílogo que pede o normado antes de gravar.
 *
 * @package megakernel.native.gfx1151.prefill_denso
 * @llmdoc O consumidor é o executor prefill_grande: reserva os bancos pelo PlanoDenso,
 *   chama lancar_densa em ordem no stream e só reutiliza scratch após a dependência
 *   de execução correspondente.
 *   F32_GDN_BLOCADA é selecionado pelo executor somente em GDN integral M2048/N16480/K2560
 *   não cedida à NPU, junto do leitor correspondente; a faixa E3 permanece textual e nominalmente original.
 *   O GEMM de entrada GDN blocado usa o passo interno K64 (etapa dupla em LDS).
 *   F32_QSA_BLOCADA é selecionado conjuntamente com a preparação Q/K somente na
 *   QSA integral M2048/M1856/N13952/K2560.
 */
#pragma once
#include <cstdio>
#include <string>
#ifdef MK395_SO_DECLARAR_LANCADOR_DENSO
#include <hip/hip_runtime.h>
#include "contrato_denso.h"
#else
#include "gemm_denso.h"
#include "gemm_hc_baixo.h"
#endif
#include "../dimensoes_modelo.h"
#include "../topologia_wgp.h"
#include "envio_fluxo.h"
#include <hip/hip_ext.h>

namespace megakernel::prefill_denso {

/**
 * Confere o retorno de uma chamada HIP sem esperar pela execução da GPU.
 * @param erro código da chamada.
 * @param operacao nome da operação para diagnóstico.
 * @return Nada quando a chamada foi aceita.
 * @throws std::runtime_error Falha HIP.
 * @llmdoc Erros assíncronos posteriores pertencem à fronteira de espera do executor.
 */
inline void exigir_densa_hip(hipError_t erro, const char* operacao) {
    if (erro != hipSuccess) throw std::runtime_error(std::string(operacao) + ": " + hipGetErrorString(erro));
}

#ifdef MK395_SO_DECLARAR_LANCADOR_DENSO

void lancar_densa(const ParametrosDensos& entrada, ModoSaidaDensa modo,
                  uint64_t capacidadeParciais, uint64_t capacidadeContadores, hipStream_t fluxo);
void lancar_densa_primeiras_linhas_entrada_QSA(const ParametrosDensos& entrada, int quantidadeM, hipStream_t fluxo);
void lancar_densa_saida_QSA_N256(const ParametrosDensos& entrada, hipStream_t fluxo);
void lancar_densa_saida_GDN_linhas(const ParametrosDensos& entrada, int inicioM, int quantidadeM,
                                   bool semBarreira, hipStream_t fluxo);
void lancar_densa_entrada_GDN_linhas(const ParametrosDensos& entrada, int inicioM, int quantidadeM,
                                     bool semBarreira, hipStream_t fluxo);
void lancar_densa_faixa_INT8(const ParametrosDensos& entrada, int quantidadeN, hipStream_t fluxo);
void lancar_densa_faixa_GPU_E3(const ParametrosDensos& entrada, bool blocada, hipStream_t fluxo);
void lancar_densa_complemento_lookahead_E3(const ParametrosDensos& entrada, bool ehQSA, uint32_t fatiasNPU,
                                           hipStream_t fluxo, bool semBarreiraPrimeiro = false);
void lancar_densa_complemento_GDN_linhas_lookahead_E3(const ParametrosDensos& entrada, uint32_t fatiasNPU,
                                                      int inicioM, int quantidadeM, bool semBarreira,
                                                      hipStream_t fluxo);
void lancar_densa_complemento_saida_linhas_E3(const ParametrosDensos& entrada, uint32_t canaisNPU,
                                              int inicioM, int quantidadeM, bool semBarreira,
                                              hipStream_t fluxo);

#else

#ifdef MK395_DEFINIR_LANCADOR_DENSO
#define MK395_LINK_LANCADOR_DENSO
#else
#define MK395_LINK_LANCADOR_DENSO inline
#endif

/**
 * Devolve o total efetivo de colunas N calculadas pelo GEMM MXFP4 antes da cauda INT8 de portas GDN b|a.
 *
 * @param dados parâmetros do lançamento denso.
 * @return dados.inicioAB quando pesoMXFP4 e pesoAB estão presentes; caso contrário dados.n.
 * @throws Não lança.
 * @llmdoc Alinha a grade do host ao nEfetivo interno de gemm_denso_blocos: quando pesoAB cobre [inicioAB, n),
 *   o GEMM MXFP4 calcula e publica apenas [0, inicioAB), evitando a coluna extra de ladrilhos N256/N128 e
 *   tornando as gravações de gemm_denso_blocos e sobrescrever_portas_ab_denso_w8a16 estritamente disjuntas.
 */
inline int colunas_efetivas_mxfp4(const ParametrosDensos& dados) {
    return (dados.pesoMXFP4 && dados.pesoAB) ? dados.inicioAB : dados.n;
}

/**
 * Preenche as colunas das portas GDN b|a em FP32 usando os pesos INT8 dedicados (modo gdn_mxfp4=sem_ab).
 *
 * @tparam BLOCADA true para escrita na bijeção F32_GDN_BLOCADA; false para F32 linear.
 * @param p parâmetros densos (usa x, m, n, k, saidaF32, passoSaidaF32, pesoAB, escalaAB, inicioAB, linhasAB).
 * @return void
 * @llmdoc Grid (ceil(m/16), ceil(linhasAB/16)), bloco 256 threads (8 ondas de 32) com mínimo de 12 ondas/SIMD no
 *   `gfx1151` (`1536` VGPRs/SIMD) e 8 ondas/SIMD em `gfx1150`/`gfx1152` (`1024` VGPRs/SIMD, `0` spill).
 *   Cada onda processa NL = 2 linhas de pesoAB (16 colunas por CTA) contra 16 tokens carregados em fatias de
 *   K=256 na LDS (8 KiB), cortando pela metade as releituras globais e de LDS de x e preservando exatamente a
 *   mesma cadeia __builtin_fmaf e redução __shfl_xor (δ = 0, 0 spill).
 */
template <bool BLOCADA>
static __global__ void
#if defined(__gfx1151__)
__launch_bounds__(256, 12)
#else
__launch_bounds__(256, 8)
#endif
sobrescrever_portas_ab_denso_w8a16(ParametrosDensos p) {
    constexpr int TM = 16;
    constexpr int NL = 2;
    constexpr int U4_FATIA = 32;  // 32 uint4 = 256 BF16 por fatia de K
    __shared__ uint4 x_lds[TM][U4_FATIA];

    const int tid = int(threadIdx.x);
    const int onda = tid >> 5;
    const int lane = tid & 31;
    const int tok0 = int(blockIdx.x) * TM;
    const int ab0 = (int(blockIdx.y) * 8 + onda) * NL;
    const int ab1 = ab0 + 1;
    const bool ativa0 = ab0 < p.linhasAB;
    const bool ativa1 = ab1 < p.linhasAB;
    const int fatias = p.k >> 8;

    float acc0[TM], acc1[TM];
#pragma unroll
    for (int t = 0; t < TM; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    const size_t passoLinha = leiaute_densas::passo_linha_int8(uint64_t(p.k));
    const uint2* ptr_w0 = ativa0 ? reinterpret_cast<const uint2*>(p.pesoAB + size_t(ab0) * passoLinha) : nullptr;
    const uint2* ptr_w1 = ativa1 ? reinterpret_cast<const uint2*>(p.pesoAB + size_t(ab1) * passoLinha) : ptr_w0;

#pragma unroll 1
    for (int fi = 0; fi < fatias; ++fi) {
        const int col_u4 = fi * U4_FATIA;
        for (int idx = tid; idx < TM * U4_FATIA; idx += 256) {
            const int t = idx >> 5;
            const int q = idx & 31;
            const int tok = tok0 + t;
            x_lds[t][q] = (tok < p.m) ? reinterpret_cast<const uint4*>(p.x + size_t(tok) * size_t(p.passoX))[col_u4 + q]
                                      : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        if (ativa0) {
            const uint2 wv0 = ptr_w0[fi * 32 + lane];
            const uint2 wv1 = ptr_w1[fi * 32 + lane];
            float wf0[8], wf1[8];
            wf0[0] = float(int32_t(wv0.x << 24) >> 24);
            wf0[1] = float(int32_t(wv0.x << 16) >> 24);
            wf0[2] = float(int32_t(wv0.x << 8) >> 24);
            wf0[3] = float(int32_t(wv0.x) >> 24);
            wf0[4] = float(int32_t(wv0.y << 24) >> 24);
            wf0[5] = float(int32_t(wv0.y << 16) >> 24);
            wf0[6] = float(int32_t(wv0.y << 8) >> 24);
            wf0[7] = float(int32_t(wv0.y) >> 24);
            wf1[0] = float(int32_t(wv1.x << 24) >> 24);
            wf1[1] = float(int32_t(wv1.x << 16) >> 24);
            wf1[2] = float(int32_t(wv1.x << 8) >> 24);
            wf1[3] = float(int32_t(wv1.x) >> 24);
            wf1[4] = float(int32_t(wv1.y << 24) >> 24);
            wf1[5] = float(int32_t(wv1.y << 16) >> 24);
            wf1[6] = float(int32_t(wv1.y << 8) >> 24);
            wf1[7] = float(int32_t(wv1.y) >> 24);

#pragma unroll
            for (int t = 0; t < TM; ++t) {
                const uint4 xv = x_lds[t][lane];
                const float x0 = __uint_as_float((xv.x & 0xFFFFu) << 16);
                const float x1 = __uint_as_float(xv.x & 0xFFFF0000u);
                const float x2 = __uint_as_float((xv.y & 0xFFFFu) << 16);
                const float x3 = __uint_as_float(xv.y & 0xFFFF0000u);
                const float x4 = __uint_as_float((xv.z & 0xFFFFu) << 16);
                const float x5 = __uint_as_float(xv.z & 0xFFFF0000u);
                const float x6 = __uint_as_float((xv.w & 0xFFFFu) << 16);
                const float x7 = __uint_as_float(xv.w & 0xFFFF0000u);
                float a0 = acc0[t];
                a0 = __builtin_fmaf(wf0[0], x0, a0);
                a0 = __builtin_fmaf(wf0[1], x1, a0);
                a0 = __builtin_fmaf(wf0[2], x2, a0);
                a0 = __builtin_fmaf(wf0[3], x3, a0);
                a0 = __builtin_fmaf(wf0[4], x4, a0);
                a0 = __builtin_fmaf(wf0[5], x5, a0);
                a0 = __builtin_fmaf(wf0[6], x6, a0);
                a0 = __builtin_fmaf(wf0[7], x7, a0);
                acc0[t] = a0;
                float a1 = acc1[t];
                a1 = __builtin_fmaf(wf1[0], x0, a1);
                a1 = __builtin_fmaf(wf1[1], x1, a1);
                a1 = __builtin_fmaf(wf1[2], x2, a1);
                a1 = __builtin_fmaf(wf1[3], x3, a1);
                a1 = __builtin_fmaf(wf1[4], x4, a1);
                a1 = __builtin_fmaf(wf1[5], x5, a1);
                a1 = __builtin_fmaf(wf1[6], x6, a1);
                a1 = __builtin_fmaf(wf1[7], x7, a1);
                acc1[t] = a1;
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        __syncthreads();
    }

    if (!ativa0) return;
    const int col0 = p.inicioAB + ab0;
    const float esc0 = p.escalaAB[ab0];
#pragma unroll
    for (int t = 0; t < TM; ++t) {
        float s0 = acc0[t];
        s0 += __shfl_xor(s0, 16, 32);
        s0 += __shfl_xor(s0, 8, 32);
        s0 += __shfl_xor(s0, 4, 32);
        s0 += __shfl_xor(s0, 2, 32);
        s0 += __shfl_xor(s0, 1, 32);
        const int tok = tok0 + t;
        if (lane == 0 && tok < p.m) {
            const float v0 = s0 * esc0;
            if constexpr (BLOCADA) {
                p.saidaF32[posicao_projecao_GDN_blocada(uint32_t(tok), uint32_t(col0), uint32_t(p.n))] = v0;
            } else {
                p.saidaF32[size_t(tok) * size_t(p.passoSaidaF32) + size_t(col0)] = v0;
            }
        }
    }
    if (!ativa1) return;
    const int col1 = p.inicioAB + ab1;
    const float esc1 = p.escalaAB[ab1];
#pragma unroll
    for (int t = 0; t < TM; ++t) {
        float s1 = acc1[t];
        s1 += __shfl_xor(s1, 16, 32);
        s1 += __shfl_xor(s1, 8, 32);
        s1 += __shfl_xor(s1, 4, 32);
        s1 += __shfl_xor(s1, 2, 32);
        s1 += __shfl_xor(s1, 1, 32);
        const int tok = tok0 + t;
        if (lane == 0 && tok < p.m) {
            const float v1 = s1 * esc1;
            if constexpr (BLOCADA) {
                p.saidaF32[posicao_projecao_GDN_blocada(uint32_t(tok), uint32_t(col1), uint32_t(p.n))] = v1;
            } else {
                p.saidaF32[size_t(tok) * size_t(p.passoSaidaF32) + size_t(col1)] = v1;
            }
        }
    }
}

/**
 * Lança o preenchimento INT8 das portas GDN b|a sem bit de barreira (hipExtAnyOrderLaunch) junto do GEMM MXFP4.
 *
 * @param dados parâmetros já ajustados (m, x, saidaF32, passoSaidaF32).
 * @param blocada true para F32_GDN_BLOCADA, false para F32 linear.
 * @param fluxo stream HIP de execução.
 * @param semBarreira true para despacho ao lado (`hipExtAnyOrderLaunch`).
 * @return void
 * @throws std::runtime_error falha HIP no lançamento.
 * @llmdoc Usado exclusivamente no modo `--fast` (`gdn_mxfp4 != 0`, quando `pesoMXFP4` substitui `v|z` e `pesoAB` retém
 *   as `64` ou `96` linhas INT8 de `b|a`): converte `INT8 -> BF16` sem perda (`|int8| <= 127` exato em BF16) e acumula
 *   em FP32 via WMMA `16×16×16` (`128` threads/CTA tanto em `NT=64, FN=2` quanto em `NT=128, FN=4`), preservando
 *   paridade determinística entre qualquer `M >= 1` dentro do modo `--fast`. Como `gemm_denso_blocos` MXFP4 restringe
 *   `nEfetivo` a `[0, inicioAB)`, os dois kernels gravam regiões disjuntas de `saidaF32`; o despacho com
 *   `hipExtAnyOrderLaunch` drena as CTAs de `b|a` junto da última onda do GEMM MXFP4.
 */
inline void lancar_sobrescrever_portas_ab(const ParametrosDensos& dados, bool blocada, hipStream_t fluxo,
                                          bool semBarreira = true) {
    if (!dados.pesoAB) return;
    if (dados.m >= 1 && (dados.k % 32 == 0) && (dados.linhasAB == 64 || dados.linhasAB == 96) && (dados.inicioAB >= 0)) {
        ParametrosDensos wmma{};
        wmma.peso = dados.pesoAB;
        wmma.escala = dados.escalaAB;
        wmma.x = dados.x;
        wmma.passoX = dados.passoX;
        wmma.m = dados.m;
        wmma.n = dados.linhasAB;
        wmma.k = dados.k;
        wmma.saidaF32 = dados.saidaF32;
        wmma.passoSaidaF32 = dados.passoSaidaF32 > 0 ? dados.passoSaidaF32 : dados.n;
        wmma.deslocamentoColunaSaida = dados.inicioAB;
        wmma.mapaColunaSaida = 0u;
        wmma.grupoM = 1;
        wmma = completar_passos_densa(wmma);
        void* argumentosW[] = {&wmma};
        const dim3 gradeW(uint32_t((dados.m + 63) / 64));
        const void* fnW = (dados.linhasAB == 64)
            ? (blocada
                ? reinterpret_cast<const void*>(gemm_denso_blocos<64, 64, 32, 2, 1, ModoSaidaDensa::F32_GDN_BLOCADA>)
                : reinterpret_cast<const void*>(gemm_denso_blocos<64, 64, 32, 2, 1, ModoSaidaDensa::F32>))
            : (blocada
                ? reinterpret_cast<const void*>(gemm_denso_blocos<64, 128, 32, 4, 1, ModoSaidaDensa::F32_GDN_BLOCADA>)
                : reinterpret_cast<const void*>(gemm_denso_blocos<64, 128, 32, 4, 1, ModoSaidaDensa::F32>));
        exigir_densa_hip(hipExtLaunchKernel(fnW, gradeW, dim3(128u), argumentosW, 0, fluxo,
                                            nullptr, nullptr, semBarreira ? hipExtAnyOrderLaunch : 0),
                         "launch GDN INT8 b/a gates WMMA");
        exigir_densa_hip(hipGetLastError(), "launch GDN INT8 b/a gates WMMA");
        return;
    }
    ParametrosDensos copia = dados;
    void* argumentos[] = {&copia};
    const dim3 grade(uint32_t((dados.m + 15) / 16), uint32_t((dados.linhasAB + 15) / 16));
    const void* funcao = blocada
        ? reinterpret_cast<const void*>(sobrescrever_portas_ab_denso_w8a16<true>)
        : reinterpret_cast<const void*>(sobrescrever_portas_ab_denso_w8a16<false>);
    exigir_densa_hip(hipExtLaunchKernel(funcao, grade, dim3(256), argumentos, 0, fluxo,
                                        nullptr, nullptr, semBarreira ? hipExtAnyOrderLaunch : 0),
                     "launch GDN INT8 b/a gates");
    exigir_densa_hip(hipGetLastError(), "launch GDN INT8 b/a gates");
}

/**
 * Lança a cauda de 1 a 64 tokens separada do lançamento principal de 128 tokens.
 * @param dados parâmetros completos já ajustados pelo lançador (passoSaidaF32 e grupoM).
 * @param modo epílogo pedido, inclusive as representações blocadas.
 * @param modoContrato epílogo validado pelo contrato (F32 para as blocadas).
 * @param principais tokens já cobertos pelo lançamento de 128, múltiplo de 128.
 * @param fluxo o mesmo stream do lançamento principal, logo depois dele.
 * @return Nada; a cauda é publicada pela GPU após a execução no stream.
 * @throws std::invalid_argument Modo fora da divisão ou cauda fora de 1..64 tokens.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc Desloca x, saídas e normado pelas `principais` linhas, de modo que o token local τ da
 *   cauda é o token global principais+τ. Como principais é múltiplo de 16, as bijeções GDN/QSA
 *   blocadas do token global ficam iguais ao deslocamento principais*N mais a bijeção do token
 *   local, no mesmo banco. Cada elemento continua com a mesma cadeia de WMMA em K, a mesma escala
 *   e o mesmo epílogo; só a CTA que o calcula muda.
 */
inline void lancar_cauda_densa(const ParametrosDensos& dados, ModoSaidaDensa modo, ModoSaidaDensa modoContrato,
                               int principais, hipStream_t fluxo) {
    const PlanoDenso plano = planejar_cauda_densa(modoContrato, dados.m - principais, dados.n, dados.k);
    ParametrosDensos cauda = dados;
    cauda.m = dados.m - principais;
    cauda.x += size_t(principais) * size_t(dados.passoX);
    cauda.grupoM = plano.grupoM;
    switch (modo) {
    case ModoSaidaDensa::HC_CIMA:
        if (cauda.pesoMXFP4) throw std::invalid_argument("HC_CIMA dense tail does not support MXFP4 weight");
        cauda.saidaBF16 += size_t(principais) * size_t(dados.passoSaidaBF16);
        cauda.normado += size_t(principais) * dimensoes_modelo::PASSO_NORMADO;
        gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 32, 4, 1, ModoSaidaDensa::HC_CIMA>
            <<<plano.blocos, plano.threads, 0, fluxo>>>(cauda);
        break;
    case ModoSaidaDensa::F32_GDN_BLOCADA:
        cauda.saidaF32 += size_t(principais) * size_t(dados.passoSaidaF32);
        if (cauda.pesoMXFP4) {
            const uint32_t blocosMX = uint32_t((colunas_efetivas_mxfp4(cauda) + 127) / 128);
            gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 32, 4, 1, ModoSaidaDensa::F32_GDN_BLOCADA, false, true>
                <<<blocosMX, plano.threads, 0, fluxo>>>(cauda);
        } else {
            gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 32, 4, 1, ModoSaidaDensa::F32_GDN_BLOCADA>
                <<<plano.blocos, plano.threads, 0, fluxo>>>(cauda);
        }
        break;
    case ModoSaidaDensa::F32_QSA_BLOCADA:
        if (cauda.pesoMXFP4) throw std::invalid_argument("F32_QSA_BLOCADA dense tail does not support MXFP4 weight");
        cauda.saidaF32 += size_t(principais) * size_t(dados.passoSaidaF32);
        gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 32, 4, 1, ModoSaidaDensa::F32_QSA_BLOCADA>
            <<<plano.blocos, plano.threads, 0, fluxo>>>(cauda);
        break;
    case ModoSaidaDensa::F32:
        cauda.saidaF32 += size_t(principais) * size_t(dados.passoSaidaF32);
        if (cauda.pesoMXFP4) {
            const uint32_t blocosMX = uint32_t((colunas_efetivas_mxfp4(cauda) + 127) / 128);
            gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 32, 4, 1, ModoSaidaDensa::F32, false, true>
                <<<blocosMX, plano.threads, 0, fluxo>>>(cauda);
        } else {
            gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 32, 4, 1, ModoSaidaDensa::F32>
                <<<plano.blocos, plano.threads, 0, fluxo>>>(cauda);
        }
        break;
    default: throw std::invalid_argument("dense tail without a 64x128 instance for the epilogue");
    }
    exigir_densa_hip(hipGetLastError(), "launch 64x128 tail of the dense GEMM");
}

/**
 * Lança o HC baixo M2048 como 15 linhas de ladrilho 128x336 seguidas da última linha em dois ladrilhos 64x336.
 * @tparam COLUNAS_HC_BAIXO linhas de peso do ladrilho.
 * @param dados parâmetros completos já validados por lancar_densa (M2048, N320/N324, K10240, S8, ladrilho 128).
 * @param fluxo stream do lançamento; a 1ª etapa leva barreira padrão e a 2ª usa hipExtAnyOrderLaunch.
 * @return Nada; as saídas são publicadas pela GPU após a execução no stream.
 * @throws std::invalid_argument Forma fora de M2048.
 * @throws std::runtime_error Falha HIP em um dos dois lançamentos.
 * @llmdoc O 128x336 tem 28 ondas por CTA e cabe uma CTA por WGP: 128 CTAs nos 20 WGPs dão 7 rodadas, a
 *   última com 8 CTAs. Aqui o principal cobre os tokens 0..1919 (120 CTAs, 6 rodadas cheias, parciais[0..14] e
 *   contadores[0..14]) e a última linha (tokens 1920..2047) vai à instância 64x336 da produção (16 CTAs de 14 ondas)
 *   sobre a 16ª fatia reservada de dados.parciais (2 * PARTES * fiosUltima * 48 == PARTES * fiosPrincipal * 48) e
 *   contadores[15..16], com x, saidaBF16 e saidaF32 deslocados de 1920 linhas. Cada elemento mantém o ladrilho de
 *   onda 32x48, as fronteiras S8 de K, a cadeia de WMMA e a soma p0+...+p7 (δ = 0). Como parciais, contadores e saídas
 *   são disjuntos entre principal e última, a 1ª etapa espera a norma HC anterior com barreira padrão (flags = 0) e a
 *   2ª entra com hipExtAnyOrderLaunch nas vagas que a 1ª libera; o kernel seguinte do fluxo espera ambas. Com
 *   linhasInvertidas (HC baixo do misturador MoE ou da atenção) a última linha vai primeiro.
 */
template <int COLUNAS_HC_BAIXO>
inline void lancar_HC_baixo_ultima_linha_64(const ParametrosDensos& dados, hipStream_t fluxo) {
    constexpr int LINHAS_PRINCIPAL = 128, LINHAS_ULTIMA = 64, PARTES = 8, LINHAS_BLOCO = 2048;
    if (dados.m != LINHAS_BLOCO) throw std::invalid_argument("last 64x336 row of the low HC only applies in M2048");
    const int principais = LINHAS_BLOCO - LINHAS_PRINCIPAL;
    constexpr int ONDAS_N_HC_BAIXO = COLUNAS_HC_BAIXO / 48;
    const uint32_t ladrilhosPrincipal = uint32_t(principais / LINHAS_PRINCIPAL);
    const uint32_t blocosPrincipal = ladrilhosPrincipal * PARTES;
    const uint32_t blocosUltima = uint32_t(LINHAS_PRINCIPAL / LINHAS_ULTIMA) * PARTES;
    const uint32_t fiosPrincipal = uint32_t(ONDAS_N_HC_BAIXO * LINHAS_PRINCIPAL);
    const uint32_t fiosUltima = uint32_t(ONDAS_N_HC_BAIXO * LINHAS_ULTIMA);
    ParametrosDensos principal = dados;
    principal.m = principais;
    ParametrosDensos ultima = dados;
    ultima.m = LINHAS_PRINCIPAL;
    ultima.x += size_t(principais) * dimensoes_modelo::PASSO_NORMADO;
    ultima.saidaBF16 += size_t(principais) * dimensoes_modelo::HC_POSTO;
    if (dados.n == dimensoes_modelo::HC_LINHAS_BAIXO)
        ultima.saidaF32 += size_t(principais) * dimensoes_modelo::HC_RAMOS;
    ultima.parciais = dados.parciais + size_t(ladrilhosPrincipal) * size_t(PARTES) * size_t(fiosPrincipal) * 48u;
    ultima.contadores = dados.contadores + ladrilhosPrincipal;
    const bool ultimaPrimeiro = dados.linhasInvertidas;
    for (int etapa = 0; etapa < 2; ++etapa) {
        const uint32_t flags = (etapa == 0) ? 0u : uint32_t(hipExtAnyOrderLaunch);
        if ((etapa == 0) == ultimaPrimeiro) {
            void* argumentos[] = {&ultima};
            const void* funcao = reinterpret_cast<const void*>(
                gemm_denso_blocos<LINHAS_ULTIMA, COLUNAS_HC_BAIXO, 32, 3, PARTES, ModoSaidaDensa::HC_BAIXO, true>);
            exigir_densa_hip(hipExtLaunchKernel(funcao, dim3(blocosUltima), dim3(fiosUltima), argumentos, 0, fluxo,
                                                nullptr, nullptr, flags),
                             "launch the last 64xCOLUNAS row of HC low");
            exigir_densa_hip(hipGetLastError(), "launch the last 64xCOLUNAS row of HC low");
        } else {
            void* argumentos[] = {&principal};
            const void* funcao = reinterpret_cast<const void*>(
                gemm_denso_blocos<LINHAS_PRINCIPAL, COLUNAS_HC_BAIXO, 32, 3, PARTES, ModoSaidaDensa::HC_BAIXO, true>);
            exigir_densa_hip(hipExtLaunchKernel(funcao, dim3(blocosPrincipal), dim3(fiosPrincipal), argumentos, 0, fluxo,
                                                nullptr, nullptr, flags),
                             "launch the 128xCOLUNAS rows of HC low");
            exigir_densa_hip(hipGetLastError(), "launch the 128xCOLUNAS rows of HC low");
        }
    }
}

/**
 * Lança o HC baixo nos ladrilhos próprios de gemm_hc_baixo.h.
 * @tparam JOGOS passos de K que o kernel repartido pede adiante.
 * @param dados parâmetros já validados por lancar_densa.
 * @param fluxo stream dos lançamentos, todos com a barreira padrão.
 * @return Nada; as saídas são publicadas pela GPU após a execução no stream.
 * @throws std::runtime_error Falha HIP em um dos lançamentos.
 * @llmdoc O bloco vai em pedaços de até MAIOR_HC_BAIXO_REPARTIDO tokens; o de 2.048 cabe num só. forma_HC_baixo escolhe o
 *   kernel do pedaço. No repartido, grupoM leva as filas fixas por CTA: a parte inteira de F / 20, com F fragmentos de 16
 *   tokens. É template para só gerar os kernels no modelo que os usa.
 */
template <int JOGOS>
inline void lancar_HC_baixo_proprio(const ParametrosDensos& dados, hipStream_t fluxo) {
    const uint32_t wgps = megakernel::topologia_wgp::wgps_dispositivo_atual();
    const bool permiteKInteiro = megakernel::topologia_wgp::tem_mall_32mb_atual() &&
                                 wgps >= uint32_t(CTAS_HC_BAIXO_REPARTIDO);
    for (int inicio = 0; inicio < dados.m; inicio += MAIOR_HC_BAIXO_REPARTIDO) {
        ParametrosDensos parte = dados;
        parte.m = dados.m - inicio < MAIOR_HC_BAIXO_REPARTIDO ? dados.m - inicio : MAIOR_HC_BAIXO_REPARTIDO;
        parte.x += size_t(inicio) * dimensoes_modelo::PASSO_NORMADO;
        parte.saidaBF16 += size_t(inicio) * dimensoes_modelo::HC_POSTO;
        if (parte.saidaF32) parte.saidaF32 += size_t(inicio) * dimensoes_modelo::HC_RAMOS;
        switch (forma_HC_baixo(parte.m, permiteKInteiro, wgps)) {
        case FormaHCBaixo::PARTES_64:
            gemm_denso_blocos_HC_baixo_partes<64>
                <<<(parte.m + 63) / 64 * PARTES_HC_BAIXO, 64 * COLUNAS_ONDA_HC_BAIXO_PARTES, 0, fluxo>>>(parte);
            break;
        case FormaHCBaixo::PARTES_128:
            gemm_denso_blocos_HC_baixo_partes<128>
                <<<(parte.m + 127) / 128 * PARTES_HC_BAIXO, 128 * COLUNAS_ONDA_HC_BAIXO_PARTES, 0, fluxo>>>(parte);
            break;
        case FormaHCBaixo::INTEIRO:
            gemm_denso_blocos_HC_baixo_inteiro<LINHAS_HC_BAIXO_INTEIRO>
                <<<(parte.m + LINHAS_HC_BAIXO_INTEIRO - 1) / LINHAS_HC_BAIXO_INTEIRO,
                   LINHAS_HC_BAIXO_INTEIRO * COLUNAS_ONDA_HC_BAIXO_INTEIRO, 0, fluxo>>>(parte);
            break;
        case FormaHCBaixo::REPARTIDO:
            parte.grupoM = (parte.m + 15) / 16 / CTAS_HC_BAIXO_REPARTIDO;
            gemm_denso_blocos_HC_baixo_repartido<JOGOS>
                <<<CTAS_HC_BAIXO_REPARTIDO, 32 * ONDAS_HC_BAIXO_REPARTIDO, 0, fluxo>>>(parte);
            break;
        }
        exigir_densa_hip(hipGetLastError(), "launch HC low");
    }
}

/**
 * Lança a projeção de entrada QSA elegível (m >= 256 múltiplo de 256) inteira no ladrilho 128x256.
 * @param dados parâmetros já ajustados por lancar_densa (passoSaidaF32 = n e grupoM do plano F32).
 * @param plano plano F32 conferido por validar_densa para a mesma forma.
 * @param fluxo stream de execução.
 * @return Nada; não sincroniza.
 * @throws std::invalid_argument Forma fora da entrada QSA elegível / N13952 / K2560 ou plano sem S1 e sem contadores.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc Instância gemm_denso_blocos<128,256,64,4,1,F32_QSA_BLOCADA>, com o laço da
 *   entrada GDN N256: no M2048 são 16 linhas × 55 colunas de ladrilhos = 880 CTAs de 512 threads, com a ordem de grade
 *   do grupoM do plano, como na GDN N256, cobrindo o bloco num lançamento único (22 rodadas exatas nas 40 vagas). Cada
 *   elemento recebe os mesmos WMMA na mesma ordem em K, o mesmo produto pela escala e a mesma posição blocada da
 *   128x128x32 (δ = 0). O chamador (lancar_densa) só pede esta rota com o modo F32_QSA_BLOCADA, que o executor escolhe
 *   fora da cessão NPU.
 */
inline void lancar_entrada_QSA_N256(const ParametrosDensos& dados, const PlanoDenso& plano, hipStream_t fluxo) {
    const int passoEsperado = int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA);
    const bool formaQSA = (dados.n == passoEsperado && dados.mapaColunaSaida == 0u) ||
        (dados.n == passoEsperado - int(dimensoes_modelo::ATENCAO_LINHAS_Q_PORTA) &&
         dados.deslocamentoColunaSaida == int(dimensoes_modelo::ATENCAO_LINHAS_Q_PORTA) &&
         dados.mapaColunaSaida == 0u) ||
        (dados.n == propriedades_modelo::QSA_LINHAS_INT8_SELETIVO && dados.deslocamentoColunaSaida == 0 &&
         dados.mapaColunaSaida == 1u) ||
        (dados.n == propriedades_modelo::QSA_LINHAS_INT8_SELETIVO - int(dimensoes_modelo::ATENCAO_DIM) &&
         dados.deslocamentoColunaSaida == int(dimensoes_modelo::ATENCAO_DIM) && dados.mapaColunaSaida == 1u);
    if (!bloco_m_elegivel_mod256(dados.m) || !formaQSA ||
        dados.k != int(dimensoes_modelo::OCULTO) || dados.passoSaidaF32 != passoEsperado)
        throw std::invalid_argument("QSA N256 input outside the model's contracted shape");
    if (plano.partesK != 1 || plano.bytesContadores || dados.k % 64)
        throw std::invalid_argument("QSA N256 input plan without S1, without K multiple of 64 or with counters");
    constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
    constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
    const int blocos = (dados.m / LINHAS) * ((dados.n + COLUNAS - 1) / COLUNAS);
    gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32_QSA_BLOCADA>
        <<<blocos, FIOS, 0, fluxo>>>(dados);
    exigir_densa_hip(hipGetLastError(), "launch QSA N256 input");
}

/**
 * Lança o HC cima com m >= 128 no ladrilho 128x256 (K64, δ = 0).
 * @param dados parâmetros já ajustados por lancar_densa (forma conferida por validar_densa no modo HC_CIMA).
 * @param plano plano HC cima conferido para a mesma forma (128x128x32, S1, sem contadores).
 * @param fluxo stream de execução.
 * @return Nada; não sincroniza.
 * @throws std::invalid_argument Forma fora do HC cima m >= 128 / N10240 / K320, plano com split-K ou contadores, ou
 *   normado e saidaBF16 com intervalos sobrepostos (o epílogo pede o normado antes de gravar).
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc Instância gemm_denso_blocos<128,256,64,4,1,HC_CIMA>, com o laço da entrada GDN
 *   N256. Cobre qualquer m >= 128 (inclusive principal = 1792 na cauda M = 1841, ou resto 65..127 no último ladrilho): os
 *   descritores de buffer terminam no último token, e além dele a carga devolve zero e a gravação é descartada. Os WMMA são
 *   os mesmos, na mesma ordem em K, e o epílogo do quarteto é o mesmo (δ = 0). Os bancos (peso, escala, x, normado e saidaBF16) são os mesmos e não há área temporária.
 */
inline void lancar_HC_cima_N256(const ParametrosDensos& dados, const PlanoDenso& plano, hipStream_t fluxo) {
    if (dados.m < 128 || dados.n != int(dimensoes_modelo::HC_LARGURA) ||
        dados.k != int(dimensoes_modelo::HC_POSTO))
        throw std::invalid_argument("HC up N256 outside the model's contracted shape");
    if (plano.partesK != 1 || plano.bytesContadores || dados.k % 64)
        throw std::invalid_argument("HC up N256 plan without S1, without K multiple of 64 or with counters");
    {
        // O epílogo com o normado antecipado lê o normado antes de gravar saidaBF16: os bancos têm de ser disjuntos.
        const uintptr_t inicioNormado = reinterpret_cast<uintptr_t>(dados.normado);
        const uintptr_t fimNormado = inicioNormado + size_t(dados.m) * dimensoes_modelo::PASSO_NORMADO * sizeof(uint16_t);
        const uintptr_t inicioSaida = reinterpret_cast<uintptr_t>(dados.saidaBF16);
        const uintptr_t fimSaida = inicioSaida + size_t(dados.m) * size_t(dados.passoSaidaBF16) * sizeof(uint16_t);
        if (inicioNormado < fimSaida && inicioSaida < fimNormado)
            throw std::invalid_argument("HC up N256 with early normalized requires disjoint normalized and saidaBF16");
    }
    constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
    constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
    static_assert(dimensoes_modelo::HC_LARGURA % COLUNAS == 0 && 2048 % LINHAS == 0,
                  "HC up M2048/N10240 closes in 128x256 tiles");
    const int blocos = ((dados.m + LINHAS - 1) / LINHAS) * (dados.n / COLUNAS);
    gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::HC_CIMA><<<blocos, FIOS, 0, fluxo>>>(dados);
    exigir_densa_hip(hipGetLastError(), "launch HC up N256");
}

/**
 * Lança uma projeção F32 ou o HC cima de um bloco de poucos tokens no ladrilho feito para ele, se houver um.
 * @param dados parâmetros já ajustados e conferidos por lancar_densa.
 * @param modo epílogo pedido.
 * @param passoK passo de K do plano da projeção (32 ou 64).
 * @param fluxo stream de execução.
 * @return verdadeiro se lançou; falso quando o bloco ou a forma seguem pelo ladrilho de 128 tokens.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc Uma linha de ladrilhos cobre o bloco e a grade só percorre N. As entradas INT8 de passo K32 saem, até 96
 *   tokens, em 96x64x32 acima de LIMIAR_COLUNAS_POUCOS_TOKENS linhas de peso e em 96x128x32 abaixo. O HC cima
 *   (32x128x32) e as saídas de passo K64, INT8 ou MXFP4 (32x32x64 com duas colunas de fragmentos), só mudam até 32
 *   tokens. Cada elemento recebe os mesmos WMMA na mesma ordem em K e o mesmo epílogo do ladrilho de 128: bits iguais.
 */
inline bool lancar_densa_poucos_tokens(const ParametrosDensos& dados, ModoSaidaDensa modo, int passoK, hipStream_t fluxo) {
    if (dados.m > LINHAS_POUCOS_TOKENS || dados.pesoAB) return false;
    const auto blocos = [&](int colunas) { return uint32_t((dados.n + colunas - 1) / colunas); };
    const bool umaOnda = dados.m <= LINHAS_UMA_ONDA;
    if (modo == ModoSaidaDensa::HC_CIMA && umaOnda) {
        gemm_denso_blocos<LINHAS_UMA_ONDA, 128, 32, 4, 1, ModoSaidaDensa::HC_CIMA><<<blocos(128), 64, 0, fluxo>>>(dados);
    } else if (modo == ModoSaidaDensa::F32 && passoK == 64 && umaOnda) {
        if (dados.pesoMXFP4)
            gemm_denso_blocos<LINHAS_UMA_ONDA, 32, 64, 2, 1, ModoSaidaDensa::F32, false, true>
                <<<blocos(32), 32, 0, fluxo>>>(dados);
        else
            gemm_denso_blocos<LINHAS_UMA_ONDA, 32, 64, 2, 1, ModoSaidaDensa::F32><<<blocos(32), 32, 0, fluxo>>>(dados);
    } else if (modo == ModoSaidaDensa::F32 && passoK == 32 && !dados.pesoMXFP4) {
        if (dados.n > LIMIAR_COLUNAS_POUCOS_TOKENS)
            gemm_denso_blocos<LINHAS_POUCOS_TOKENS, 64, 32, 4, 1, ModoSaidaDensa::F32><<<blocos(64), 96, 0, fluxo>>>(dados);
        else
            gemm_denso_blocos<LINHAS_POUCOS_TOKENS, 128, 32, 4, 1, ModoSaidaDensa::F32><<<blocos(128), 192, 0, fluxo>>>(dados);
    } else {
        return false;
    }
    exigir_densa_hip(hipGetLastError(), "launch dense GEMM for few tokens");
    return true;
}

/**
 * Lança uma peça de uma saída F32 linear num só ladrilho.
 * @tparam LINHAS tokens do ladrilho.
 * @tparam COLUNAS canais do ladrilho.
 * @tparam PASSO colunas de K por passo, 64 ou 32.
 * @param dados parâmetros da saída inteira, com passoSaidaF32 e grupoM já preenchidos.
 * @param inicio primeiro token da peça.
 * @param quantidade tokens da peça; zero não lança nada.
 * @param semBarreira verdadeiro para enfileirar sem bit de barreira (hipExtAnyOrderLaunch).
 * @param fluxo stream de execução.
 * @return Nada; não sincroniza.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc Quatro fragmentos de canais e K inteiro. Desloca x e saidaF32 por `inicio` linhas e escolhe a
 *   instância INT8 ou MXFP4 pelo peso.
 */
template <int LINHAS, int COLUNAS, int PASSO>
inline void lancar_peca_saida(const ParametrosDensos& dados, int inicio, int quantidade, bool semBarreira,
                              hipStream_t fluxo) {
    if (!quantidade) return;
    constexpr int FRAGMENTOS_N = 4, FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
    ParametrosDensos peca = dados;
    peca.x += size_t(inicio) * size_t(dados.passoX);
    peca.saidaF32 += size_t(inicio) * size_t(dados.passoSaidaF32);
    peca.m = quantidade;
    void* argumentos[] = {&peca};
    const void* funcao = peca.pesoMXFP4 ?
        reinterpret_cast<const void*>(gemm_denso_blocos<LINHAS, COLUNAS, PASSO, FRAGMENTOS_N, 1, ModoSaidaDensa::F32,
                                                        false, true>) :
        reinterpret_cast<const void*>(gemm_denso_blocos<LINHAS, COLUNAS, PASSO, FRAGMENTOS_N, 1, ModoSaidaDensa::F32>);
    const int blocos = ((quantidade + LINHAS - 1) / LINHAS) * ((peca.n + COLUNAS - 1) / COLUNAS);
    exigir_densa_hip(hipExtLaunchKernel(funcao, dim3(blocos), dim3(FIOS), argumentos, 0, fluxo, nullptr, nullptr,
                                        semBarreira ? hipExtAnyOrderLaunch : 0), "launch dense output piece");
    exigir_densa_hip(hipGetLastError(), "launch dense output piece");
}

/**
 * Lança uma saída densa de K grande (out_proj GDN ou o_proj QSA) em rodadas cheias mais a sobra.
 * @param dados parâmetros já conferidos, com passoSaidaF32 e grupoM preenchidos.
 * @param semBarreira verdadeiro para a primeira peça também ir sem bit de barreira.
 * @param fluxo stream de execução.
 * @return Nada; não sincroniza.
 * @throws std::invalid_argument Plano sem K64 ou com menos de 128 tokens.
 * @throws std::runtime_error Falha HIP num dos lançamentos.
 * @llmdoc As peças de dividir_saida_densa gravam linhas disjuntas e leem o mesmo x, completo antes da primeira. Por isso
 *   a segunda e a terceira vão sempre sem barreira e ocupam os WGPs que a primeira libera. O consumidor seguinte do
 *   fluxo tem barreira e espera todas.
 */
inline void lancar_saida_dividida(const ParametrosDensos& dados, bool semBarreira, hipStream_t fluxo) {
    if (dados.m < 128 || dados.k % 64 || dados.pesoAB)
        throw std::invalid_argument("divided dense output outside the K64 shape");
    const DivisaoSaidaDensa d = dividir_saida_densa(dados.m, dados.n, dados.pesoMXFP4 != nullptr);
    lancar_peca_saida<128, 256, 64>(dados, 0, d.grandes, semBarreira, fluxo);
    lancar_peca_saida<128, 128, 64>(dados, d.grandes, d.medias, semBarreira || d.grandes, fluxo);
    const bool finasSemBarreira = semBarreira || d.grandes || d.medias;
    if (d.finasK32) lancar_peca_saida<64, 128, 32>(dados, d.grandes + d.medias, d.finas, finasSemBarreira, fluxo);
    else lancar_peca_saida<64, 128, 64>(dados, d.grandes + d.medias, d.finas, finasSemBarreira, fluxo);
}

/**
 * Lança uma projeção densa, sem alocação e sem sincronização global.
 * @param entrada bancos e forma do lançamento.
 * @param modo epílogo contratado pelo consumidor.
 * @param capacidadeParciais bytes reservados para dados.parciais.
 * @param capacidadeContadores bytes reservados para dados.contadores.
 * @param fluxo stream de execução ou captura.
 * @return Nada; saídas são publicadas pela GPU após a execução no stream.
 * @throws std::invalid_argument Violação do contrato de bancos/forma.
 * @throws std::runtime_error Falha na preparação ou lançamento HIP.
 * @llmdoc HC baixo S8 mantém a soma da produção, inclusive o final N320 sem inject,
 *   no ladrilho de linhas_ladrilho_HC_baixo(m): 128x336 com m >= 128 (no M2048, por
 *   lancar_HC_baixo_ultima_linha_64), 64x336 de 97 a 127 e 96x48 até 96, com as mesmas partes e a mesma soma. Os contadores já chegam
 *   zerados pelo kernel que grava o normado (norma HC, expansão normada ou combinação fundida), no mesmo stream.
 *   HC cima faz o quarteto na lane e usa a ordem natural de ladrilhos (grupoM1).
 *   F32 com m >= 128, n >= 256, k >= 128, k múltiplo de 64, S1 e sem contadores sai no ladrilho
 *   gemm_denso_blocos<128,256,64,4,1,F32> (MXFP4 ou não, pelo peso); o resto do F32 lança a instância
 *   128x128 K64 quando o plano pede passoK 64 (saídas de K grande com menos de 128 tokens) e K32 nas demais.
 *   Todos recebem em dados.grupoM a ordem da grade escolhida pelo plano (grupoM8 nos pesos acima do limiar de MALL).
 *   Não se usa esta rota de WMMA para substituir o verify/redraft M1..4 VALU existente.
 *   F32_GDN_BLOCADA reutiliza validar_densa no modo F32. O executor o seleciona apenas na entrada GDN
 *   integral não cedida e liga o leitor da mesma representação. Com m >= 128 na forma N16480/K2560 a entrada
 *   GDN sai no ladrilho N256 (gemm_denso_blocos<128,256,64,4,1,F32_GDN_BLOCADA>, etapa dupla K64, última volta do
 *   laço K sem recarga nem barreira final), com o agrupamento M, a publicação blocada e as formas de exceção do
 *   contrato; as demais formas são recusadas.
 *   F32_QSA_BLOCADA também reutiliza o contrato F32; o executor exclui cessão NPU e formas fora de
 *   M2048/M1856/N13952/K2560 e seleciona a mesma representação na preparação, sem lançamento extra.
 *   F32/HC cima/blocadas com resto de 1 a 64 tokens sobre pelo menos uma linha completa lançam o principal
 *   até o múltiplo de 128 e, em seguida, a cauda por lancar_cauda_densa.
 *   A entrada QSA (F32_QSA_BLOCADA) e o HC cima com m elegível (bloco_m_elegivel_mod256, como M2048) saem inteiros por
 *   lancar_entrada_QSA_N256 e lancar_HC_cima_N256; os demais blocos (como o M1856, a cauda M1841 do 8k e o misturador
 *   final restrito ao último ladrilho) seguem pelo principal (128x256 em m >= 128) e, com resto 1..64, por
 *   lancar_cauda_densa.
 *   As saídas de K grande (passo K64 no plano) com pelo menos 128 tokens saem por lancar_saida_dividida.
 *   A entrada GDN INT8 de 97 a 255 tokens, que não é blocada, sai inteira em 128x128x64: com uma ou duas linhas de
 *   ladrilho, o 128x256 e o 128x128x32 deixam a segunda rodada quase vazia.
 */
MK395_LINK_LANCADOR_DENSO void lancar_densa(const ParametrosDensos& entrada, ModoSaidaDensa modo,
                         uint64_t capacidadeParciais, uint64_t capacidadeContadores, hipStream_t fluxo) {
    ParametrosDensos dados = completar_passos_densa(entrada);
    if (dados.passoSaidaF32 == 0) dados.passoSaidaF32 = dados.n;
    if (dados.passoSaidaF32 < dados.n)
        throw std::invalid_argument("dense output F32 stride shorter than the row");
    if (dados.peso && dados.pesoMXFP4) {
        (void)validar_densa(dados,
            (modo == ModoSaidaDensa::F32_GDN_BLOCADA || modo == ModoSaidaDensa::F32_QSA_BLOCADA) ?
                ModoSaidaDensa::F32 : modo,
            capacidadeParciais, capacidadeContadores);
        if (dados.n == int(dimensoes_modelo::GDN_LINHAS_ENTRADA) &&
            (modo == ModoSaidaDensa::F32 || modo == ModoSaidaDensa::F32_GDN_BLOCADA)) {
            ParametrosDensos sInt8 = entrada;
            sInt8.pesoMXFP4 = nullptr; sInt8.escalaE8M0 = nullptr;
            sInt8.pesoAB = nullptr; sInt8.escalaAB = nullptr; sInt8.inicioAB = 0; sInt8.linhasAB = 0;
            sInt8.n = propriedades_modelo::GDN_LINHAS_QK_INT8;
            sInt8.passoSaidaF32 = int(dimensoes_modelo::GDN_LINHAS_ENTRADA);
            sInt8.deslocamentoColunaSaida = 0; sInt8.mapaColunaSaida = 0;
            lancar_densa(sInt8, modo, capacidadeParciais, capacidadeContadores, fluxo);

            ParametrosDensos sMX = entrada;
            sMX.peso = nullptr; sMX.escala = nullptr;
            sMX.pesoAB = nullptr; sMX.escalaAB = nullptr; sMX.inicioAB = 0; sMX.linhasAB = 0;
            sMX.n = propriedades_modelo::GDN_LINHAS_VZ_MXFP4;
            sMX.passoSaidaF32 = int(dimensoes_modelo::GDN_LINHAS_ENTRADA);
            sMX.deslocamentoColunaSaida = propriedades_modelo::GDN_LINHAS_QK_INT8; sMX.mapaColunaSaida = 0;
            if (sMX.m >= 128 && (sMX.m % 128 == 0) && sMX.k >= 128 && (sMX.k % 64 == 0)) {
                ParametrosDensos dMX = completar_passos_densa(sMX);
                const PlanoDenso pMX = validar_densa(dMX, ModoSaidaDensa::F32, capacidadeParciais, capacidadeContadores);
                if (pMX.partesK == 1 && !pMX.bytesContadores) {
                    dMX.grupoM = pMX.grupoM;
                    constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
                    constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
                    const int blocosMX = (dMX.m / LINHAS) * ((colunas_efetivas_mxfp4(dMX) + COLUNAS - 1) / COLUNAS);
                    void* argumentosMX[] = {&dMX};
                    const void* fnMX = (modo == ModoSaidaDensa::F32_GDN_BLOCADA)
                        ? reinterpret_cast<const void*>(
                              gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32_GDN_BLOCADA, false, true>)
                        : reinterpret_cast<const void*>(
                              gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32, false, true>);
                    exigir_densa_hip(hipExtLaunchKernel(fnMX, dim3(blocosMX), dim3(FIOS), argumentosMX, 0, fluxo,
                                                        nullptr, nullptr, hipExtAnyOrderLaunch),
                                     "launch selective MXFP4 GDN slice without barrier");
                    exigir_densa_hip(hipGetLastError(), "launch selective MXFP4 GDN slice without barrier");
                } else {
                    lancar_densa(sMX, modo, capacidadeParciais, capacidadeContadores, fluxo);
                }
            } else {
                lancar_densa(sMX, modo, capacidadeParciais, capacidadeContadores, fluxo);
            }

            if (dados.pesoAB) {
                lancar_sobrescrever_portas_ab(dados, modo == ModoSaidaDensa::F32_GDN_BLOCADA, fluxo);
            }
            return;
        }
        if (dados.n == int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) && !dados.pesoAB &&
            (modo == ModoSaidaDensa::F32 || modo == ModoSaidaDensa::F32_QSA_BLOCADA)) {
            ParametrosDensos sInt8 = entrada;
            sInt8.pesoMXFP4 = nullptr; sInt8.escalaE8M0 = nullptr;
            sInt8.n = propriedades_modelo::QSA_LINHAS_INT8_SELETIVO;
            sInt8.passoSaidaF32 = int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA);
            sInt8.deslocamentoColunaSaida = 0; sInt8.mapaColunaSaida = 1;
            lancar_densa(sInt8, modo, capacidadeParciais, capacidadeContadores, fluxo);

            ParametrosDensos sMX = entrada;
            sMX.peso = nullptr; sMX.escala = nullptr;
            sMX.n = propriedades_modelo::QSA_LINHAS_MXFP4_SELETIVO;
            sMX.passoSaidaF32 = int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA);
            sMX.deslocamentoColunaSaida = 0; sMX.mapaColunaSaida = 2;
            if (sMX.m >= 128 && (sMX.m % 128 == 0) && sMX.k >= 128 && (sMX.k % 64 == 0)) {
                ParametrosDensos dMX = completar_passos_densa(sMX);
                const PlanoDenso pMX = validar_densa(dMX, ModoSaidaDensa::F32, capacidadeParciais, capacidadeContadores);
                if (pMX.partesK == 1 && !pMX.bytesContadores) {
                    dMX.grupoM = pMX.grupoM;
                    constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
                    constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
                    const int blocosMX = (dMX.m / LINHAS) * ((dMX.n + COLUNAS - 1) / COLUNAS);
                    void* argumentosMX[] = {&dMX};
                    const void* fnMX = reinterpret_cast<const void*>(
                        gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32, false, true>);
                    exigir_densa_hip(hipExtLaunchKernel(fnMX, dim3(blocosMX), dim3(FIOS), argumentosMX, 0, fluxo,
                                                        nullptr, nullptr, hipExtAnyOrderLaunch),
                                     "launch selective MXFP4 QSA slice without barrier");
                    exigir_densa_hip(hipGetLastError(), "launch selective MXFP4 QSA slice without barrier");
                    return;
                }
            }
            lancar_densa(sMX, ModoSaidaDensa::F32, capacidadeParciais, capacidadeContadores, fluxo);
            return;
        }
        throw std::invalid_argument("selective MXFP4 dense launch outside GDN/QSA input contracts");
    }
    const PlanoDenso p = validar_densa(dados,
        (modo == ModoSaidaDensa::F32_GDN_BLOCADA || modo == ModoSaidaDensa::F32_QSA_BLOCADA) ?
            ModoSaidaDensa::F32 : modo,
        capacidadeParciais, capacidadeContadores);
    if (dados.pesoMXFP4 && modo != ModoSaidaDensa::F32 && modo != ModoSaidaDensa::F32_GDN_BLOCADA)
        throw std::invalid_argument("dense MXFP4 weight accepts only modes F32 and F32_GDN_BLOCADA");
    dados.grupoM = p.grupoM;
    if (modo == ModoSaidaDensa::F32 && p.passoK == 64 && dados.m >= 128 && !dados.pesoAB) {
        lancar_saida_dividida(dados, false, fluxo);
        return;
    }
    if (modo == ModoSaidaDensa::F32 && dados.n == int(dimensoes_modelo::GDN_LINHAS_ENTRADA) && !dados.pesoMXFP4 &&
        dados.m > 96 && dados.m < 256) {
        gemm_denso_blocos<128, 128, 64, 4, 1, ModoSaidaDensa::F32>
            <<<((dados.m + 127) / 128) * ((dados.n + 127) / 128), 256, 0, fluxo>>>(dados);
        exigir_densa_hip(hipGetLastError(), "launch small GDN input");
        return;
    }
    if (modo == ModoSaidaDensa::F32_QSA_BLOCADA && bloco_m_elegivel_mod256(dados.m)) {
        lancar_entrada_QSA_N256(dados, p, fluxo);
        return;
    }
    if (modo == ModoSaidaDensa::HC_CIMA && bloco_m_elegivel_mod256(dados.m)) {
        lancar_HC_cima_N256(dados, p, fluxo);
        return;
    }
    if (lancar_densa_poucos_tokens(dados, modo, p.passoK, fluxo)) return;
    const int principais = linhas_principais_cauda_densa(modo, dados.m);
    ParametrosDensos principal = dados;
    PlanoDenso planoPrincipal = p;
    if (principais != dados.m) {
        principal.m = principais;
        planoPrincipal = planejar_densa(p.modo, principais, dados.n, dados.k);
    }
    switch (modo) {
    case ModoSaidaDensa::HC_BAIXO: {
        constexpr int COLUNAS_HC_BAIXO = ((int(dimensoes_modelo::HC_LINHAS_BAIXO) + 47) / 48) * 48;
        if (p.linhasLadrilho != linhas_ladrilho_HC_baixo(dados.m) ||
            p.colunasLadrilho != colunas_ladrilho_HC_baixo(dados.m) ||
            p.passoK != 32 || p.fragmentosN != 3 || p.partesK != 8)
            throw std::invalid_argument("HC low plan without a 96x48x32, 64x336x32 or 128x336x32 S8 instance");
        if (p.linhasLadrilho == LINHAS_POUCOS_TOKENS) {
            gemm_denso_blocos<LINHAS_POUCOS_TOKENS, 48, 32, 3, 8, ModoSaidaDensa::HC_BAIXO, true>
                <<<p.blocos, p.threads, 0, fluxo>>>(dados);
            break;
        }
        if constexpr (HC_baixo_proprio()) {
            lancar_HC_baixo_proprio<2>(dados, fluxo);
        } else if (p.linhasLadrilho == 128) {
            if (dados.m == 2048 && megakernel::topologia_wgp::wgps_dispositivo_atual() >= 20u) {
                lancar_HC_baixo_ultima_linha_64<COLUNAS_HC_BAIXO>(dados, fluxo);
                break;
            }
            gemm_denso_blocos<128, COLUNAS_HC_BAIXO, 32, 3, 8, ModoSaidaDensa::HC_BAIXO, true>
                <<<p.blocos, p.threads, 0, fluxo>>>(dados);
        } else {
            gemm_denso_blocos<64, COLUNAS_HC_BAIXO, 32, 3, 8, ModoSaidaDensa::HC_BAIXO, true>
                <<<p.blocos, p.threads, 0, fluxo>>>(dados);
        }
        break;
    }
    case ModoSaidaDensa::HC_CIMA:
        if (principal.m >= 128 && principal.n == int(dimensoes_modelo::HC_LARGURA) &&
            principal.k == int(dimensoes_modelo::HC_POSTO)) {
            lancar_HC_cima_N256(principal, planoPrincipal, fluxo);
            break;
        }
        gemm_denso_blocos<128, 128, 32, 4, 1, ModoSaidaDensa::HC_CIMA>
            <<<planoPrincipal.blocos, planoPrincipal.threads, 0, fluxo>>>(principal);
        break;
    case ModoSaidaDensa::F32_GDN_BLOCADA: {
            const int passoEsperado = int(dimensoes_modelo::GDN_LINHAS_ENTRADA);
            const int complementoNPU = passoEsperado - int(dimensoes_modelo::GDN_DIM_V);
            const bool formaGDN =
                (principal.n == passoEsperado && principal.deslocamentoColunaSaida == 0) ||
                (principal.n == int(dimensoes_modelo::GDN_CANAIS_CONV) && principal.deslocamentoColunaSaida == 0) ||
                (principal.n == complementoNPU &&
                 (principal.deslocamentoColunaSaida == 0 ||
                  principal.deslocamentoColunaSaida == propriedades_modelo::GDN_LINHAS_QK_INT8)) ||
                (principal.n == propriedades_modelo::GDN_LINHAS_QK_INT8 && principal.deslocamentoColunaSaida == 0) ||
                (principal.n == propriedades_modelo::GDN_LINHAS_VZ_MXFP4 &&
                 principal.deslocamentoColunaSaida == propriedades_modelo::GDN_LINHAS_QK_INT8) ||
                (principal.n == propriedades_modelo::GDN_LINHAS_VZ_MXFP4 - int(dimensoes_modelo::GDN_DIM_V) &&
                 principal.deslocamentoColunaSaida ==
                     propriedades_modelo::GDN_LINHAS_QK_INT8 + int(dimensoes_modelo::GDN_DIM_V));
            if (principal.m < 128 || !formaGDN || principal.passoSaidaF32 != passoEsperado ||
                principal.k != int(dimensoes_modelo::OCULTO))
                throw std::invalid_argument("blocked GDN input outside the 128x256 tile shape");
            constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
            constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
            const int nLanc = colunas_efetivas_mxfp4(principal);
            const int blocos = ((principal.m + LINHAS - 1) / LINHAS) * ((nLanc + COLUNAS - 1) / COLUNAS);
            if (principal.pesoMXFP4)
                gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32_GDN_BLOCADA,
                                  false, true><<<blocos, FIOS, 0, fluxo>>>(principal);
            else
                gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32_GDN_BLOCADA>
                    <<<blocos, FIOS, 0, fluxo>>>(principal);
            break;
        }
    case ModoSaidaDensa::F32_QSA_BLOCADA: {
            const int passoEsperado = int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA);
            const bool formaQSA =
                (principal.n == passoEsperado && principal.mapaColunaSaida == 0u) ||
                (principal.n == passoEsperado - int(dimensoes_modelo::ATENCAO_LINHAS_Q_PORTA) &&
                 principal.deslocamentoColunaSaida == int(dimensoes_modelo::ATENCAO_LINHAS_Q_PORTA) &&
                 principal.mapaColunaSaida == 0u) ||
                (principal.n == propriedades_modelo::QSA_LINHAS_INT8_SELETIVO &&
                 principal.deslocamentoColunaSaida == 0 && principal.mapaColunaSaida == 1u) ||
                (principal.n == propriedades_modelo::QSA_LINHAS_INT8_SELETIVO - int(dimensoes_modelo::ATENCAO_DIM) &&
                 principal.deslocamentoColunaSaida == int(dimensoes_modelo::ATENCAO_DIM) &&
                 principal.mapaColunaSaida == 1u);
            if (principal.m < 128 || !formaQSA || principal.passoSaidaF32 != passoEsperado ||
                principal.k != int(dimensoes_modelo::OCULTO) || planoPrincipal.partesK != 1 ||
                planoPrincipal.bytesContadores || principal.k % 64)
                throw std::invalid_argument("blocked QSA input outside the 128x256 tile shape");
            constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
            constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
            const int blocos = ((principal.m + LINHAS - 1) / LINHAS) * ((principal.n + COLUNAS - 1) / COLUNAS);
            gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32_QSA_BLOCADA>
                <<<blocos, FIOS, 0, fluxo>>>(principal);
            break;
        }
    case ModoSaidaDensa::F32:
        if (principal.m >= 128 && colunas_efetivas_mxfp4(principal) >= 256 && principal.k >= 128 &&
            (principal.k % 64 == 0) && planoPrincipal.partesK == 1 && !planoPrincipal.bytesContadores) {
            constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
            constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
            const int nLanc = colunas_efetivas_mxfp4(principal);
            const int blocos = ((principal.m + LINHAS - 1) / LINHAS) * ((nLanc + COLUNAS - 1) / COLUNAS);
            if (principal.pesoMXFP4)
                gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32, false, true>
                    <<<blocos, FIOS, 0, fluxo>>>(principal);
            else
                gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32>
                    <<<blocos, FIOS, 0, fluxo>>>(principal);
            break;
        }
        if (principal.pesoMXFP4) {
            const uint32_t blocosMX = uint32_t(((principal.m + 127) / 128) *
                                               ((colunas_efetivas_mxfp4(principal) + 127) / 128));
            if (p.passoK == 64)
                gemm_denso_blocos<128, 128, 64, 4, 1, ModoSaidaDensa::F32, false, true>
                    <<<blocosMX, planoPrincipal.threads, 0, fluxo>>>(principal);
            else
                gemm_denso_blocos<128, 128, 32, 4, 1, ModoSaidaDensa::F32, false, true>
                    <<<blocosMX, planoPrincipal.threads, 0, fluxo>>>(principal);
        } else {
            if (p.passoK == 64)
                gemm_denso_blocos<128, 128, 64, 4, 1, ModoSaidaDensa::F32>
                    <<<planoPrincipal.blocos, planoPrincipal.threads, 0, fluxo>>>(principal);
            else
                gemm_denso_blocos<128, 128, 32, 4, 1, ModoSaidaDensa::F32>
                    <<<planoPrincipal.blocos, planoPrincipal.threads, 0, fluxo>>>(principal);
        }
        break;
    default: throw std::invalid_argument("unknown dense epilogue");
    }
    exigir_densa_hip(hipGetLastError(), "launch dense block GEMM");
    if (principais != dados.m) lancar_cauda_densa(dados, modo, p.modo, principais, fluxo);
    if (dados.pesoAB) {
        lancar_sobrescrever_portas_ab(dados, modo == ModoSaidaDensa::F32_GDN_BLOCADA, fluxo);
    }
}

/**
 * Lança as primeiras linhas da entrada QSA ao lado do lançamento anterior, sem bit de barreira.
 * @param entrada bancos e forma do bloco inteiro (N da entrada QSA, K OCULTO), como em lancar_densa.
 * @param quantidadeM linhas a lançar, a partir da primeira, múltiplas de 128 e menos que o bloco.
 * @param fluxo stream de execução.
 * @return Nada; não sincroniza.
 * @throws std::invalid_argument Forma fora da entrada QSA, faixa inválida, cauda pesoAB presente ou plano sem S1.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc A mesma instância 128x256 K64 que lancar_densa usa nessa forma: F32_QSA_BLOCADA com peso INT8 e F32 com peso
 *   MXFP4. A soma em K de cada elemento não depende de M nem da ordem da grade, então os bits são os da rota inteira. O
 *   resto do bloco sai por lancar_densa com x e saidaF32 avançados. Quem chama garante que o kernel anterior não lê nem
 *   grava estas linhas de x ou saidaF32; o lançamento seguinte com barreira espera os dois.
 */
MK395_LINK_LANCADOR_DENSO void lancar_densa_primeiras_linhas_entrada_QSA(const ParametrosDensos& entrada, int quantidadeM,
                                                                         hipStream_t fluxo) {
    const int passoTotal = int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA);
    const bool formaQSA =
        (entrada.n == passoTotal && entrada.mapaColunaSaida == 0u) ||
        (entrada.n == propriedades_modelo::QSA_LINHAS_INT8_SELETIVO && entrada.mapaColunaSaida == 1u) ||
        (entrada.n == propriedades_modelo::QSA_LINHAS_MXFP4_SELETIVO && entrada.mapaColunaSaida == 2u);
    if (!formaQSA || entrada.k != int(dimensoes_modelo::OCULTO) ||
        quantidadeM < 128 || quantidadeM % 128 || quantidadeM >= entrada.m || entrada.pesoAB || entrada.escalaAB)
        throw std::invalid_argument("first rows of the QSA input outside the contract");
    if (entrada.peso && entrada.pesoMXFP4) {
        ParametrosDensos sInt8 = entrada;
        sInt8.pesoMXFP4 = nullptr; sInt8.escalaE8M0 = nullptr;
        sInt8.n = propriedades_modelo::QSA_LINHAS_INT8_SELETIVO;
        sInt8.passoSaidaF32 = passoTotal;
        sInt8.deslocamentoColunaSaida = 0; sInt8.mapaColunaSaida = 1;
        lancar_densa_primeiras_linhas_entrada_QSA(sInt8, quantidadeM, fluxo);

        ParametrosDensos sMX = entrada;
        sMX.peso = nullptr; sMX.escala = nullptr;
        sMX.n = propriedades_modelo::QSA_LINHAS_MXFP4_SELETIVO;
        sMX.passoSaidaF32 = passoTotal;
        sMX.deslocamentoColunaSaida = 0; sMX.mapaColunaSaida = 2;
        lancar_densa_primeiras_linhas_entrada_QSA(sMX, quantidadeM, fluxo);
        return;
    }
    ParametrosDensos dados = completar_passos_densa(entrada);
    dados.m = quantidadeM;
    dados.passoSaidaF32 = passoTotal;
    const PlanoDenso p = validar_densa(dados, ModoSaidaDensa::F32, 0, 0);
    if (p.partesK != 1 || p.bytesContadores || dados.k % 64)
        throw std::invalid_argument("first rows of the QSA input plan without S1");
    dados.grupoM = p.grupoM;
    constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
    constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
    const int blocos = (dados.m / LINHAS) * ((dados.n + COLUNAS - 1) / COLUNAS);
    void* argumentos[] = {&dados};
    const void* funcao = dados.pesoMXFP4 ?
        reinterpret_cast<const void*>(gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1,
                                                        ModoSaidaDensa::F32, false, true>) :
        reinterpret_cast<const void*>(gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1,
                                                        ModoSaidaDensa::F32_QSA_BLOCADA>);
    exigir_densa_hip(hipExtLaunchKernel(funcao, dim3(blocos), dim3(FIOS), argumentos, 0, fluxo, nullptr, nullptr,
                                        hipExtAnyOrderLaunch), "launch first rows of the QSA input");
    exigir_densa_hip(hipGetLastError(), "launch first rows of the QSA input");
}

/**
 * Lança a projeção de saída QSA (o_proj) de um bloco múltiplo de 256 tokens.
 * @param entrada bancos e forma do bloco (N2560, K6144, M2048), como em lancar_densa F32.
 * @param fluxo stream de execução.
 * @return Nada; não sincroniza.
 * @throws std::invalid_argument Forma fora do o_proj elegível, cauda pesoAB presente ou plano sem K64/S1.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc Mesmo plano conferido de lancar_densa F32 (K64, S1, sem
 *   contadores) e mesma divisão em peças (lancar_saida_dividida), na ordem da grade do plano.
 *   Cada elemento recebe os mesmos WMMA na mesma ordem em K e o mesmo produto pela escala da 128x128x64, então os
 *   bits são os dela. O chamador só pede esta rota fora da cessão NPU.
 */
MK395_LINK_LANCADOR_DENSO void lancar_densa_saida_QSA_N256(const ParametrosDensos& entrada, hipStream_t fluxo) {
    if (!bloco_m_elegivel_mod256(entrada.m) || entrada.n != int(dimensoes_modelo::OCULTO) ||
        entrada.k != int(dimensoes_modelo::SAIDA_MISTURADOR))
        throw std::invalid_argument("QSA N256 output outside the model contracted shape");
    if (entrada.pesoAB || entrada.escalaAB)
        throw std::invalid_argument("QSA N256 output does not support INT8 pesoAB tail");
    ParametrosDensos dados = completar_passos_densa(entrada);
    dados.passoSaidaF32 = dados.n;
    const PlanoDenso p = validar_densa(dados, ModoSaidaDensa::F32, 0, 0);
    if (p.passoK != 64 || p.partesK != 1 || p.bytesContadores)
        throw std::invalid_argument("QSA N256 output plan without K64/S1");
    dados.grupoM = p.grupoM;
    lancar_saida_dividida(dados, false, fluxo);
}

/**
 * Lança a projeção de saída GDN F32 K64 só para uma faixa de linhas (tokens) do bloco.
 * @param entrada bancos e forma do bloco inteiro (out_proj GDN: N2560, K6144).
 * @param inicioM primeira linha da faixa, múltipla de 128.
 * @param quantidadeM linhas da faixa, múltipla de 128.
 * @param semBarreira verdadeiro para enfileirar sem bit de barreira (hipExtAnyOrderLaunch).
 * @param fluxo stream de execução.
 * @return Nada; não sincroniza.
 * @throws std::invalid_argument Forma fora do out_proj GDN, cauda pesoAB presente ou faixa fora do bloco.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc Saída GDN sobreposta à recorrência. A faixa sai pelas mesmas peças da rota inteira
 *   (lancar_saida_dividida), com o mesmo plano (S1). x e saidaF32 avançam
 *   inicioM linhas, m vira quantidadeM. A soma em K de cada elemento não depende de M nem do ladrilho N, então os
 *   bits publicados são os da rota inteira. Sem barreira, o pacote só é processado depois de o pacote
 *   anterior do fluxo começar (despacho em ordem); quem chama garante que esse anterior tem barreira e que
 *   as linhas lidas já estavam completas quando ele começou, e que nada concorrente lê ou grava a faixa.
 */
MK395_LINK_LANCADOR_DENSO void lancar_densa_saida_GDN_linhas(const ParametrosDensos& entrada, int inicioM, int quantidadeM,
                                          bool semBarreira, hipStream_t fluxo) {
    if (entrada.n != int(dimensoes_modelo::OCULTO) || entrada.k != int(dimensoes_modelo::GDN_DIM_V) ||
        inicioM < 0 || quantidadeM < 128 ||
        inicioM % 128 || quantidadeM % 128 || inicioM > entrada.m - quantidadeM)
        throw std::invalid_argument("GDN output row range outside the contract");
    if (entrada.pesoAB || entrada.escalaAB)
        throw std::invalid_argument("row-wise GDN output does not support INT8 pesoAB tail");
    ParametrosDensos dados = completar_passos_densa(entrada);
    dados.x += size_t(inicioM) * size_t(dados.passoX);
    dados.saidaF32 += size_t(inicioM) * size_t(entrada.n);
    dados.m = quantidadeM;
    dados.passoSaidaF32 = dados.n;
    const PlanoDenso p = validar_densa(dados, ModoSaidaDensa::F32, 0, 0);
    if (p.passoK != 64 || p.partesK != 1 || p.bytesContadores)
        throw std::invalid_argument("GDN output by rows plan without K64/S1");
    dados.grupoM = p.grupoM;
    lancar_saida_dividida(dados, semBarreira, fluxo);
}

/**
 * Lança a cauda de 1 a 64 linhas da última faixa da entrada GDN blocada, com ou sem bit de barreira.
 * @param dados parâmetros da faixa já ajustados por lancar_densa_entrada_GDN_linhas (x e saidaF32 na primeira linha
 *   da faixa, m = linhas da faixa, passoSaidaF32 = N).
 * @param principais linhas da faixa já cobertas pelo lançamento principal, múltiplo de 128.
 * @param semBarreira verdadeiro para enfileirar sem bit de barreira (hipExtAnyOrderLaunch), como o principal da faixa.
 * @param fluxo o mesmo stream do principal, logo depois dele.
 * @return Nada; não sincroniza.
 * @throws std::invalid_argument cauda fora de 1..64 linhas.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc O caso F32_GDN_BLOCADA de lancar_cauda_densa (mesmo plano planejar_cauda_densa no contrato F32, mesmos
 *   deslocamentos de x e saidaF32 por principais linhas e a mesma instância gemm_denso_blocos<64,128,32,4,1,
 *   F32_GDN_BLOCADA>, ou a de peso MXFP4 no modo -fast), lançado por hipExtLaunchKernel para
 *   poder ir sem barreira. A cauda grava linhas disjuntas das do
 *   principal e só lê o x da faixa, completo antes do pacote anterior com barreira; o consumidor seguinte do fluxo (a
 *   faixa 1 compactada) tem barreira e espera os dois.
 */
inline void lancar_cauda_entrada_GDN_linhas(const ParametrosDensos& dados, int principais, bool semBarreira,
                                            hipStream_t fluxo) {
    const PlanoDenso plano = planejar_cauda_densa(ModoSaidaDensa::F32, dados.m - principais, dados.n, dados.k);
    ParametrosDensos cauda = dados;
    cauda.m = dados.m - principais;
    cauda.x += size_t(principais) * size_t(dados.passoX);
    cauda.saidaF32 += size_t(principais) * size_t(dados.passoSaidaF32);
    cauda.grupoM = plano.grupoM;
    void* argumentos[] = {&cauda};
    // Mesmas instâncias de lancar_cauda_densa no caso F32_GDN_BLOCADA, inclusive as do peso MXFP4 do modo -fast.
    static_assert(dimensoes_modelo::OCULTO != dimensoes_modelo::GDN_DIM_V &&
                  dimensoes_modelo::OCULTO != dimensoes_modelo::ATENCAO_DIM, "the GDN input always uses the K32 step");
    const void* funcao = !cauda.pesoMXFP4 ?
        reinterpret_cast<const void*>(gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 32, 4, 1,
                                                        ModoSaidaDensa::F32_GDN_BLOCADA>) :
        reinterpret_cast<const void*>(gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 32, 4, 1,
                                                        ModoSaidaDensa::F32_GDN_BLOCADA, false, true>);
    const uint32_t blocos = cauda.pesoMXFP4
        ? uint32_t((colunas_efetivas_mxfp4(cauda) + 127) / 128)
        : plano.blocos;
    exigir_densa_hip(hipExtLaunchKernel(
        funcao,
        dim3(blocos), dim3(plano.threads), argumentos, 0, fluxo, nullptr, nullptr,
        semBarreira ? hipExtAnyOrderLaunch : 0), "launch GDN input tail by rows");
    exigir_densa_hip(hipGetLastError(), "launch GDN input tail by rows");
}

/**
 * Lança a entrada GDN F32 blocada N256 só para uma faixa de linhas (tokens) do bloco.
 * @param entrada bancos e forma do bloco inteiro (entrada GDN: M de 256 a 2048, N16480, K2560).
 * @param inicioM primeira linha da faixa, múltipla de 128.
 * @param quantidadeM linhas da faixa, múltipla de 128 (na última faixa do bloco, qualquer valor >= 128).
 * @param semBarreira verdadeiro para enfileirar sem bit de barreira (hipExtAnyOrderLaunch).
 * @param fluxo stream de execução.
 * @return Nada; não sincroniza.
 * @throws std::invalid_argument Forma fora da entrada GDN ou faixa fora do bloco.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc Mesma instância gemm_denso_blocos<128,256,64,4,1,F32_GDN_BLOCADA> e mesmas threads de lancar_densa
 *   (nenhuma instância nova). x avança inicioM linhas; saidaF32 avança inicioM·N, que é o deslocamento da
 *   bijeção blocada para tokens múltiplos de 16 (posicao_projecao_GDN_blocada(t + inicioM, c, N) =
 *   posicao_projecao_GDN_blocada(t, c, N) + inicioM·N); m vira quantidadeM. A soma em K de cada elemento não
 *   depende de M nem da ordem da grade (grupoM do plano da faixa), então os bits publicados são os da rota
 *   inteira. Sem barreira, o pacote só é processado depois de o anterior do fluxo começar; quem chama garante que
 *   nada concorrente lê ou grava a faixa nem o x dela.
 *   O bloco pode ter de 256 a 2048 linhas e a
 *   última faixa do bloco pode ter quantidade não múltipla de 128 (linhas_principais_entrada_GDN_faixa): o principal
 *   cobre ⌈principais/128⌉ linhas de ladrilho na mesma instância e, com resto de 1 a 64 linhas, a cauda vai a
 *   lancar_cauda_entrada_GDN_linhas com o mesmo bit de barreira. É a divisão que lancar_densa faz no bloco inteiro,
 *   então cada linha sai da mesma instância que a calcularia na rota inteira.
 */
MK395_LINK_LANCADOR_DENSO void lancar_densa_entrada_GDN_linhas(const ParametrosDensos& entrada, int inicioM, int quantidadeM,
                                            bool semBarreira, hipStream_t fluxo) {
    const int passoTotal = int(dimensoes_modelo::GDN_LINHAS_ENTRADA);
    const bool formaGDN =
        (entrada.n == passoTotal && entrada.deslocamentoColunaSaida == 0) ||
        (entrada.n == int(dimensoes_modelo::GDN_CANAIS_CONV) && entrada.deslocamentoColunaSaida == 0) ||
        (entrada.n == propriedades_modelo::GDN_LINHAS_QK_INT8 && entrada.deslocamentoColunaSaida == 0) ||
        (entrada.n == propriedades_modelo::GDN_LINHAS_VZ_MXFP4 &&
         entrada.deslocamentoColunaSaida == propriedades_modelo::GDN_LINHAS_QK_INT8) ||
        (entrada.n == propriedades_modelo::GDN_LINHAS_VZ_MXFP4 - int(dimensoes_modelo::GDN_DIM_V) &&
         entrada.deslocamentoColunaSaida ==
             propriedades_modelo::GDN_LINHAS_QK_INT8 + int(dimensoes_modelo::GDN_DIM_V));
    if (!formaGDN || entrada.k != int(dimensoes_modelo::OCULTO))
        throw std::invalid_argument("GDN input row range outside the contract");
    if (entrada.peso && entrada.pesoMXFP4) {
        ParametrosDensos sInt8 = entrada;
        sInt8.pesoMXFP4 = nullptr; sInt8.escalaE8M0 = nullptr;
        sInt8.pesoAB = nullptr; sInt8.escalaAB = nullptr; sInt8.inicioAB = 0; sInt8.linhasAB = 0;
        sInt8.n = propriedades_modelo::GDN_LINHAS_QK_INT8;
        sInt8.passoSaidaF32 = passoTotal;
        sInt8.deslocamentoColunaSaida = 0; sInt8.mapaColunaSaida = 0;
        lancar_densa_entrada_GDN_linhas(sInt8, inicioM, quantidadeM, semBarreira, fluxo);

        ParametrosDensos sMX = entrada;
        sMX.peso = nullptr; sMX.escala = nullptr;
        sMX.pesoAB = nullptr; sMX.escalaAB = nullptr; sMX.inicioAB = 0; sMX.linhasAB = 0;
        sMX.n = propriedades_modelo::GDN_LINHAS_VZ_MXFP4;
        sMX.passoSaidaF32 = passoTotal;
        sMX.deslocamentoColunaSaida = propriedades_modelo::GDN_LINHAS_QK_INT8; sMX.mapaColunaSaida = 0;
        lancar_densa_entrada_GDN_linhas(sMX, inicioM, quantidadeM, true, fluxo);

        if (entrada.pesoAB) {
            ParametrosDensos dadosAB = completar_passos_densa(entrada);
            dadosAB.x += size_t(inicioM) * size_t(dadosAB.passoX);
            dadosAB.saidaF32 += size_t(inicioM) * size_t(passoTotal);
            dadosAB.m = quantidadeM;
            dadosAB.passoSaidaF32 = passoTotal;
            lancar_sobrescrever_portas_ab(dadosAB, true, fluxo);
        }
        return;
    }
    const int principais = linhas_principais_entrada_GDN_faixa(entrada.m, inicioM, quantidadeM);
    ParametrosDensos dados = completar_passos_densa(entrada);
    dados.x += size_t(inicioM) * size_t(dados.passoX);
    dados.saidaF32 += size_t(inicioM) * size_t(passoTotal);
    dados.m = quantidadeM;
    dados.passoSaidaF32 = passoTotal;
    const PlanoDenso p = validar_densa(dados, ModoSaidaDensa::F32, 0, 0);
    if (p.partesK != 1 || p.bytesContadores)
        throw std::invalid_argument("GDN input by rows plan without S1");
    dados.grupoM = p.grupoM;
    constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
    constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
    ParametrosDensos principal = dados;
    principal.m = principais;
    const int nLanc = colunas_efetivas_mxfp4(principal);
    const int blocos = ((principal.m + LINHAS - 1) / LINHAS) * ((nLanc + COLUNAS - 1) / COLUNAS);
    void* argumentos[] = {&principal};
    const void* funcao = dados.pesoMXFP4 ?
        reinterpret_cast<const void*>(gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1,
                                                        ModoSaidaDensa::F32_GDN_BLOCADA, false, true>) :
        reinterpret_cast<const void*>(gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1,
                                                        ModoSaidaDensa::F32_GDN_BLOCADA>);
    exigir_densa_hip(hipExtLaunchKernel(
        funcao,
        dim3(blocos), dim3(FIOS), argumentos, 0, fluxo, nullptr, nullptr,
        semBarreira ? hipExtAnyOrderLaunch : 0), "launch GDN input by rows");
    exigir_densa_hip(hipGetLastError(), "launch GDN input by rows");
    if (principais != dados.m) lancar_cauda_entrada_GDN_linhas(dados, principais, semBarreira, fluxo);
    if (dados.pesoAB) {
        lancar_sobrescrever_portas_ab(dados, true, fluxo);
    }
}

/**
 * Produz os primeiros canais FP32 da cadeia mista GPU/NPU, com peso INT8.
 * @param entrada bancos completos; n é Ntotal e saidaF32 é a base de Y.
 * @param quantidadeN canais [0, quantidadeN) calculados na GPU, abaixo de Ntotal.
 * @param fluxo stream de execução.
 * @return Nada; não sincroniza a NPU nem as gravações da outra faixa.
 * @throws std::invalid_argument Forma, banco ou intervalo inválidos.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc O consumidor NPU possui a faixa complementar e faz a dependência explícita antes de consumir Y completo.
 *   A saída conserva o passo Ntotal. Usa a instância F32 N256.
 */
MK395_LINK_LANCADOR_DENSO void lancar_densa_faixa_INT8(const ParametrosDensos& entrada, int quantidadeN, hipStream_t fluxo) {
    validar_densa(entrada, ModoSaidaDensa::F32, 0, 0);
    constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
    constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
    if (entrada.pesoMXFP4 || entrada.m < LINHAS || entrada.k % 64 || quantidadeN < COLUNAS || quantidadeN >= entrada.n)
        throw std::invalid_argument("dense range outside the bank channels");
    const PlanoDenso plano = planejar_densa(ModoSaidaDensa::F32, entrada.m, entrada.n, entrada.k);
    ParametrosDensos dados = completar_passos_densa(entrada);
    dados.n = quantidadeN;
    dados.passoSaidaF32 = entrada.n;
    dados.grupoM = plano.grupoM;
    const int blocos = ((dados.m + LINHAS - 1) / LINHAS) * ((dados.n + COLUNAS - 1) / COLUNAS);
    gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32><<<blocos, FIOS, 0, fluxo>>>(dados);
    exigir_densa_hip(hipGetLastError(), "launch GPU dense range");
}

/**
 * Produz os canais complementares da projeção GDN na GPU enquanto a NPU calcula a faixa cedida, em modo linear ou
 * F32_GDN_BLOCADA, suportando tanto o modo seletivo MXFP4 (`v|z` MXFP4 + `b|a` INT8) quanto o modo INT8 normal.
 *
 * @param entrada bancos completos da entrada GDN (`m = 2048`, `n = GDN_LINHAS_ENTRADA`, `k = OCULTO`).
 * @param blocada verdadeiro para publicar em `ModoSaidaDensa::F32_GDN_BLOCADA`, falso para `ModoSaidaDensa::F32`.
 * @param fluxo stream GPU paralelo à NPU (`fluxo_GPU`).
 * @return Nada; não sincroniza.
 * @throws std::invalid_argument Forma ou bancos fora do contrato da entrada GDN híbrida.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc Quando `ENTRADAS_MXFP4_SELETIVO` está ativo (Qwen4), a NPU produz `[0, GDN_DIM_V)` (`q|k` = 4096) e a GPU
 *   produz `[GDN_DIM_V, GDN_LINHAS_ENTRADA)` (`v|z` = 8192 + `b|a` = 64). Nos demais modelos (Flash-Next), a GPU
 *   produz `[0, GDN_LINHAS_ENTRADA - GDN_DIM_V)` e a NPU produz o complemento final.
 */
MK395_LINK_LANCADOR_DENSO void lancar_densa_faixa_GPU_E3(const ParametrosDensos& entrada, bool blocada, hipStream_t fluxo) {
    const int nTotal = int(dimensoes_modelo::GDN_LINHAS_ENTRADA);
    const int nNPU = int(dimensoes_modelo::GDN_DIM_V);
    const int nGPU = nTotal - nNPU;
    const ModoSaidaDensa modo = blocada ? ModoSaidaDensa::F32_GDN_BLOCADA : ModoSaidaDensa::F32;
    if (entrada.n != nTotal || entrada.k != int(dimensoes_modelo::OCULTO) || entrada.m < 128 || (entrada.k % 64 != 0))
        throw std::invalid_argument("hybrid GPU/NPU GDN range outside contracted shape");
    if (entrada.peso && entrada.pesoMXFP4) {
        if constexpr (!propriedades_modelo::ENTRADAS_MXFP4_SELETIVO)
            throw std::invalid_argument("selective MXFP4 hybrid GDN range is disabled for this model");
        ParametrosDensos sMX = entrada;
        sMX.peso = nullptr;
        sMX.escala = nullptr;
        sMX.pesoAB = nullptr;
        sMX.escalaAB = nullptr;
        sMX.inicioAB = 0;
        sMX.linhasAB = 0;
        sMX.n = propriedades_modelo::GDN_LINHAS_VZ_MXFP4;
        sMX.passoSaidaF32 = nTotal;
        sMX.deslocamentoColunaSaida = propriedades_modelo::GDN_LINHAS_QK_INT8;
        sMX.mapaColunaSaida = 0;
        lancar_densa(sMX, modo, 0, 0, fluxo);
        if (entrada.pesoAB) {
            ParametrosDensos dadosAB = completar_passos_densa(entrada);
            dadosAB.passoSaidaF32 = nTotal;
            lancar_sobrescrever_portas_ab(dadosAB, blocada, fluxo);
        }
        return;
    }
    if (!entrada.peso || !entrada.escala || entrada.pesoMXFP4)
        throw std::invalid_argument("INT8 hybrid GDN range requires INT8 weight and scale without MXFP4");
    const int deslGPU = propriedades_modelo::ENTRADAS_MXFP4_SELETIVO ? nNPU : 0;
    const size_t passoPeso = leiaute_densas::passo_linha_int8(uint64_t(entrada.k));
    ParametrosDensos sInt8 = entrada;
    sInt8.peso = entrada.peso + size_t(deslGPU) * passoPeso;
    sInt8.escala = entrada.escala + deslGPU;
    sInt8.n = nGPU;
    sInt8.passoSaidaF32 = nTotal;
    sInt8.deslocamentoColunaSaida = deslGPU;
    sInt8.mapaColunaSaida = 0;
    lancar_densa(sInt8, modo, 0, 0, fluxo);
}

/**
 * Lança por faixa de linhas `[inicioM, inicioM + quantidadeM)` o complemento GDN (`v|z` quando `fatiasNPU == 1`, ou
 * `z` quando `fatiasNPU == 2`, mais as `64` portas `b|a` INT8) do pipeline lookahead zero-drain da NPU XDNA 2,
 * permitindo sobrepor a segunda metade de `M` à primeira metade da recorrência GDN (`dividirEntradaGDN`).
 *
 * @param entrada descritor completo da entrada GDN seletiva ou INT8 monolítica (`m` em `768..2048`, `k = OCULTO`, `n = GDN_LINHAS_ENTRADA`).
 * @param fatiasNPU fatias de `4096` canais cedidas à NPU (`1..3` no `Qwen4`, `1..2` no `Flash-Next`).
 * @param inicioM primeira linha da faixa (`0` ou `metadeEntradaGDN`, múltipla de `128` ou `16` quando `fatiasNPU == 3`).
 * @param quantidadeM quantidade de linhas da faixa (`>= 128`).
 * @param semBarreira verdadeiro para despachar a fatia complementar com `hipExtAnyOrderLaunch`.
 * @param fluxo stream único do executor de prefill.
 * @return Nada; não sincroniza.
 * @throws std::invalid_argument Modelo incompatível ou parâmetros fora do contrato `M768..2048`.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc Precondição de `semBarreira = true`: a ativação `entrada.x` já deve estar concluída por um pacote anterior
 *   com barreira na mesma `fluxo`, e as regiões escritas em `saidaF32` devem ser disjuntas dos pacotes concorrentes.
 */
MK395_LINK_LANCADOR_DENSO void lancar_densa_complemento_GDN_linhas_lookahead_E3(
    const ParametrosDensos& entrada, uint32_t fatiasNPU, int inicioM, int quantidadeM, bool semBarreira,
    hipStream_t fluxo) {
    if constexpr (!propriedades_modelo::ENTRADAS_MXFP4_SELETIVO && !propriedades_modelo::ENTRADAS_MXFP4) {
        (void)entrada; (void)fatiasNPU; (void)inicioM; (void)quantidadeM; (void)semBarreira; (void)fluxo;
        throw std::invalid_argument("lookahead E3 row-wise GDN complementary range requires MXFP4 prefill model");
    } else if constexpr (propriedades_modelo::ENTRADAS_MXFP4) {
        const int nTotal = int(dimensoes_modelo::GDN_LINHAS_ENTRADA);
        const int nFatia = int(dimensoes_modelo::GDN_DIM_V);
        const bool temMX = (entrada.pesoMXFP4 != nullptr && entrada.escalaE8M0 != nullptr);
        const bool temI8 = (entrada.peso != nullptr && entrada.escala != nullptr);
        if ((temMX == temI8) || (temMX && (!entrada.pesoAB || !entrada.escalaAB)) ||
            entrada.m < 768 || entrada.m > 2048 || entrada.n != nTotal ||
            entrada.k != int(dimensoes_modelo::OCULTO) || fatiasNPU < 1u || fatiasNPU > 2u ||
            inicioM < 0 || quantidadeM < 128 || (inicioM % 128) != 0 || inicioM > entrada.m - quantidadeM)
            throw std::invalid_argument("lookahead E3 row-wise GDN complementary range outside ENTRADAS_MXFP4 contract");
        ParametrosDensos sPrefixo = entrada;
        sPrefixo.pesoAB = nullptr;
        sPrefixo.escalaAB = nullptr;
        sPrefixo.inicioAB = 0;
        sPrefixo.linhasAB = 0;
        sPrefixo.n = int(dimensoes_modelo::GDN_LINHA_PORTAS) - int(fatiasNPU) * nFatia;
        sPrefixo.passoSaidaF32 = nTotal;
        sPrefixo.deslocamentoColunaSaida = 0;
        sPrefixo.mapaColunaSaida = 0u;
        lancar_densa_entrada_GDN_linhas(sPrefixo, inicioM, quantidadeM, semBarreira, fluxo);

        ParametrosDensos dadosAB = completar_passos_densa(entrada);
        if (!dadosAB.pesoAB) {
            const size_t passoI8 = leiaute_densas::passo_linha_int8(uint64_t(entrada.k));
            dadosAB.pesoAB = entrada.peso + size_t(dimensoes_modelo::GDN_LINHA_PORTAS) * passoI8;
            dadosAB.escalaAB = entrada.escala + size_t(dimensoes_modelo::GDN_LINHA_PORTAS);
            dadosAB.inicioAB = int(dimensoes_modelo::GDN_LINHA_PORTAS);
            dadosAB.linhasAB = 2 * int(dimensoes_modelo::GDN_CABECAS_V);
        }
        dadosAB.x += size_t(inicioM) * size_t(dadosAB.passoX);
        dadosAB.saidaF32 += size_t(inicioM) * size_t(nTotal);
        dadosAB.m = quantidadeM;
        dadosAB.passoSaidaF32 = nTotal;
        lancar_sobrescrever_portas_ab(dadosAB, true, fluxo, true);
    } else {
        const int nTotal = int(dimensoes_modelo::GDN_LINHAS_ENTRADA);
        const int nFatia = int(dimensoes_modelo::GDN_DIM_V);
        const int alinhamentoM = (fatiasNPU == 3u) ? 16 : 128;
        const bool temMX = (entrada.pesoMXFP4 != nullptr || entrada.escalaE8M0 != nullptr);
        if (!entrada.peso || !entrada.escala ||
            (temMX && (!entrada.pesoMXFP4 || !entrada.escalaE8M0 || !entrada.pesoAB || !entrada.escalaAB)) ||
            entrada.m < 768 || entrada.m > 2048 ||
            entrada.n != nTotal || entrada.k != int(dimensoes_modelo::OCULTO) ||
            fatiasNPU < 1u || fatiasNPU > 3u || inicioM < 0 || quantidadeM < 128 ||
            (inicioM % alinhamentoM) != 0 || inicioM > entrada.m - quantidadeM)
            throw std::invalid_argument("lookahead E3 row-wise GDN complementary range outside contract");
        const size_t passoI8 = leiaute_densas::passo_linha_int8(uint64_t(entrada.k));
        if (fatiasNPU < 3u) {
            if (temMX) {
                const size_t passoMX = leiaute_densas::passo_ladrilho_mxfp4(uint64_t(entrada.k));
                const int pularMX = (fatiasNPU == 2u) ? nFatia : 0;
                ParametrosDensos sMX = entrada;
                sMX.peso = nullptr;
                sMX.escala = nullptr;
                sMX.pesoAB = nullptr;
                sMX.escalaAB = nullptr;
                sMX.inicioAB = 0;
                sMX.linhasAB = 0;
                sMX.pesoMXFP4 = entrada.pesoMXFP4 + (size_t(pularMX) / 16u) * passoMX;
                sMX.escalaE8M0 = entrada.escalaE8M0 + size_t(pularMX) * size_t(entrada.k / 32);
                sMX.linhasPuladasMXFP4 = pularMX;
                sMX.n = propriedades_modelo::GDN_LINHAS_VZ_MXFP4 - pularMX;
                sMX.passoSaidaF32 = nTotal;
                sMX.deslocamentoColunaSaida = propriedades_modelo::GDN_LINHAS_QK_INT8 + pularMX;
                sMX.mapaColunaSaida = 0u;
                lancar_densa_entrada_GDN_linhas(sMX, inicioM, quantidadeM, semBarreira, fluxo);
            } else {
                const int deslI8 = int(fatiasNPU) * nFatia;
                ParametrosDensos sI8 = entrada;
                sI8.pesoAB = nullptr;
                sI8.escalaAB = nullptr;
                sI8.inicioAB = 0;
                sI8.linhasAB = 0;
                sI8.peso = entrada.peso + size_t(deslI8) * passoI8;
                sI8.escala = entrada.escala + deslI8;
                sI8.n = int(dimensoes_modelo::GDN_LINHA_PORTAS) - deslI8;
                sI8.passoSaidaF32 = nTotal;
                sI8.deslocamentoColunaSaida = deslI8;
                sI8.mapaColunaSaida = 0u;
                lancar_densa_entrada_GDN_linhas(sI8, inicioM, quantidadeM, semBarreira, fluxo);
            }
        }

        ParametrosDensos dadosAB = completar_passos_densa(entrada);
        if (!dadosAB.pesoAB) {
            dadosAB.pesoAB = entrada.peso + size_t(dimensoes_modelo::GDN_LINHA_PORTAS) * passoI8;
            dadosAB.escalaAB = entrada.escala + size_t(dimensoes_modelo::GDN_LINHA_PORTAS);
            dadosAB.inicioAB = int(dimensoes_modelo::GDN_LINHA_PORTAS);
            dadosAB.linhasAB = 2 * int(dimensoes_modelo::GDN_CABECAS_V);
        }
        dadosAB.x += size_t(inicioM) * size_t(dadosAB.passoX);
        dadosAB.saidaF32 += size_t(inicioM) * size_t(nTotal);
        dadosAB.m = quantidadeM;
        dadosAB.passoSaidaF32 = nTotal;
        lancar_sobrescrever_portas_ab(dadosAB, true, fluxo, (fatiasNPU < 3u) ? true : semBarreira);
    }
}

/**
 * Lança na GPU apenas os canais `[canaisNPU, OCULTO)` para a faixa de linhas `[inicioM, inicioM + quantidadeM)` de
 * `out_proj` GDN ou `o_proj` QSA quando os primeiros `canaisNPU` (`1024` ou `2048`) são calculados no pipeline
 * zero-drain da NPU XDNA 2.
 *
 * @param entrada descritor completo da saída densa (`n = OCULTO`, `k = SAIDA_MISTURADOR`).
 * @param canaisNPU canais calculados pela NPU (`1024` ou `OCULTO`).
 * @param inicioM primeira linha da faixa (`0` ou `metadeSaidaGDN`, múltipla de 128).
 * @param quantidadeM linhas da faixa (`0` não lança nada).
 * @param semBarreira verdadeiro para enfileirar sem bit de barreira (`hipExtAnyOrderLaunch`).
 * @param fluxo stream único do executor de prefill.
 * @return Nada; não sincroniza.
 * @throws std::invalid_argument `canaisNPU` diferente de `1024`/`OCULTO`, forma fora do contrato ou plano sem `K64/S1`.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc Precondição de `semBarreira = true`: o pacote anterior que produziu a faixa `[inicioM, inicioM + quantidadeM)`
 *   de `entrada.x` deve ter saído com barreira em `fluxo`, e os canais `[0, canaisNPU)` de `saidaF32` pertencem
 *   disjuntamente ao consumidor `consumir_saida_densa_E3`.
 */
MK395_LINK_LANCADOR_DENSO void lancar_densa_complemento_saida_linhas_E3(
    const ParametrosDensos& entrada, uint32_t canaisNPU, int inicioM, int quantidadeM, bool semBarreira,
    hipStream_t fluxo) {
    const int nTotal = int(dimensoes_modelo::OCULTO);
    if (quantidadeM <= 0 || int(canaisNPU) >= nTotal) return;
    if ((canaisNPU != 1024u && canaisNPU != 2048u) || entrada.n != nTotal ||
        entrada.k != int(dimensoes_modelo::SAIDA_MISTURADOR) ||
        entrada.pesoAB || entrada.escalaAB || inicioM < 0 || (inicioM % 128) != 0 ||
        inicioM > entrada.m - quantidadeM)
        throw std::invalid_argument("E3 complementary dense output range outside contract");
    ParametrosDensos comp = completar_passos_densa(entrada);
    if (comp.pesoMXFP4) {
        const size_t passoMX = leiaute_densas::passo_ladrilho_mxfp4(uint64_t(comp.k));
        comp.pesoMXFP4 += (size_t(canaisNPU) / 16u) * passoMX;
        comp.escalaE8M0 += size_t(canaisNPU) * size_t(comp.k / 32);
        comp.linhasPuladasMXFP4 = int(canaisNPU);
    } else {
        if (!comp.peso || !comp.escala)
            throw std::invalid_argument("E3 INT8 complementary dense output missing weight or scale");
        const size_t passoI8 = leiaute_densas::passo_linha_int8(uint64_t(comp.k));
        comp.peso += size_t(canaisNPU) * passoI8;
        comp.escala += canaisNPU;
    }
    comp.x += size_t(inicioM) * size_t(comp.passoX);
    comp.saidaF32 += size_t(inicioM) * size_t(nTotal);
    comp.m = quantidadeM;
    comp.n = nTotal - int(canaisNPU);
    comp.passoSaidaF32 = nTotal;
    comp.deslocamentoColunaSaida = int(canaisNPU);
    comp.mapaColunaSaida = 0u;
    if (quantidadeM >= 128) {
        const PlanoDenso p = validar_densa(comp, ModoSaidaDensa::F32, 0, 0);
        if (p.passoK != 64 || p.partesK != 1 || p.bytesContadores)
            throw std::invalid_argument("E3 complementary dense output plan without K64/S1");
        comp.grupoM = p.grupoM;
        lancar_saida_dividida(comp, semBarreira, fluxo);
    } else {
        lancar_densa(comp, ModoSaidaDensa::F32, 0, 0, fluxo);
    }
}

/**
 * Produz na GPU apenas as colunas complementares às `fatiasNPU` (`1..3` na GDN, `1..4` na QSA) cedidas ao pipeline
 * lookahead zero-drain da NPU XDNA 2 nos modos seletivo MXFP4, INT8 monolítico (`gdn_mxfp4 == 0`) e `ENTRADAS_MXFP4`.
 *
 * @param entrada bancos completos da camada (`m` em `768..2048`, `k = OCULTO`, `peso` INT8 e/ou `pesoMXFP4` MXFP4).
 * @param ehQSA verdadeiro em camada QSA (`n = ATENCAO_LINHAS_ENTRADA`), falso em camada GDN (`n = GDN_LINHAS_ENTRADA`).
 * @param fatiasNPU fatias calculadas pela NPU (`1..3` na GDN; `1..4` na QSA do `Qwen4`, `1..3` no `Flash-Next`).
 * @param fluxo stream único do executor de prefill.
 * @param semBarreiraPrimeiro verdadeiro para despachar o primeiro kernel complementar com `hipExtAnyOrderLaunch`
 *   (inclusive `lancar_sobrescrever_portas_ab` quando `fatiasNPU == 3` na GDN), sobrepondo-o a `consumir_fatias_lookahead_denso_E3`
 *   em faixas disjuntas de `PROJECAO`.
 * @return Nada; não sincroniza.
 * @throws std::invalid_argument Forma, modelo ou número de fatias fora do contrato `M768..2048`.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc Precondição de `semBarreiraPrimeiro = true`: `entrada.x` já deve estar concluído por um pacote anterior com
 *   barreira em `fluxo` (ex.: `HCAtencao` ou `consumir_fatias_lookahead_denso_E3` emitido com barreira), e o banco
 *   `PROJECAO` não pode ter leitor pendente do sub-bloco anterior sem barreira intermediária.
 */
MK395_LINK_LANCADOR_DENSO void lancar_densa_complemento_lookahead_E3(
    const ParametrosDensos& entrada, bool ehQSA, uint32_t fatiasNPU, hipStream_t fluxo, bool semBarreiraPrimeiro) {
    if constexpr (!propriedades_modelo::ENTRADAS_MXFP4_SELETIVO && !propriedades_modelo::ENTRADAS_MXFP4) {
        (void)entrada; (void)ehQSA; (void)fatiasNPU; (void)fluxo; (void)semBarreiraPrimeiro;
        throw std::invalid_argument("lookahead E3 complementary dense range requires MXFP4 prefill model");
    } else if constexpr (propriedades_modelo::ENTRADAS_MXFP4) {
        if (entrada.m < 768 || entrada.m > 2048 || entrada.k != int(dimensoes_modelo::OCULTO))
            throw std::invalid_argument("lookahead E3 complementary dense range outside M768..2048 ENTRADAS_MXFP4 contract");
        const size_t passoMX = leiaute_densas::passo_ladrilho_mxfp4(uint64_t(entrada.k));
        constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
        constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));

        if (!ehQSA) {
            const int nTotal = int(dimensoes_modelo::GDN_LINHAS_ENTRADA);
            const int nFatia = int(dimensoes_modelo::GDN_DIM_V);
            const bool temMX = (entrada.pesoMXFP4 != nullptr && entrada.escalaE8M0 != nullptr);
            const bool temI8 = (entrada.peso != nullptr && entrada.escala != nullptr);
            if (entrada.n != nTotal || fatiasNPU < 1u || fatiasNPU > 3u || (temMX == temI8) ||
                (temMX && (!entrada.pesoAB || !entrada.escalaAB)))
                throw std::invalid_argument("lookahead E3 GDN complementary range received invalid ENTRADAS_MXFP4 descriptors");
            if (fatiasNPU == 3u) {
                return;
            }
            ParametrosDensos dadosAB = completar_passos_densa(entrada);
            if (!dadosAB.pesoAB) {
                const size_t passoI8 = leiaute_densas::passo_linha_int8(uint64_t(entrada.k));
                dadosAB.pesoAB = entrada.peso + size_t(dimensoes_modelo::GDN_LINHA_PORTAS) * passoI8;
                dadosAB.escalaAB = entrada.escala + size_t(dimensoes_modelo::GDN_LINHA_PORTAS);
                dadosAB.inicioAB = int(dimensoes_modelo::GDN_LINHA_PORTAS);
                dadosAB.linhasAB = 2 * int(dimensoes_modelo::GDN_CABECAS_V);
            }
            dadosAB.passoSaidaF32 = nTotal;
            ParametrosDensos sPrefixo = entrada;
            sPrefixo.pesoAB = nullptr;
            sPrefixo.escalaAB = nullptr;
            sPrefixo.inicioAB = 0;
            sPrefixo.linhasAB = 0;
            sPrefixo.n = int(dimensoes_modelo::GDN_LINHA_PORTAS) - int(fatiasNPU) * nFatia;
            sPrefixo.passoSaidaF32 = nTotal;
            sPrefixo.deslocamentoColunaSaida = 0;
            sPrefixo.mapaColunaSaida = 0u;
            ParametrosDensos dPref = completar_passos_densa(sPrefixo);
            const PlanoDenso pPref = validar_densa(dPref, ModoSaidaDensa::F32, 0, 0);
            if (semBarreiraPrimeiro && pPref.partesK == 1 && !pPref.bytesContadores && (dPref.k % 64 == 0) &&
                linhas_principais_cauda_densa(ModoSaidaDensa::F32_GDN_BLOCADA, dPref.m) == dPref.m) {
                dPref.grupoM = pPref.grupoM;
                const int blocosPref = ((dPref.m + LINHAS - 1) / LINHAS) * ((dPref.n + COLUNAS - 1) / COLUNAS);
                void* argumentosPref[] = {&dPref};
                const void* fnPref = temMX
                    ? reinterpret_cast<const void*>(
                          gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32_GDN_BLOCADA, false, true>)
                    : reinterpret_cast<const void*>(
                          gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32_GDN_BLOCADA>);
                exigir_densa_hip(hipExtLaunchKernel(fnPref, dim3(blocosPref), dim3(FIOS), argumentosPref, 0, fluxo,
                                                    nullptr, nullptr, hipExtAnyOrderLaunch),
                                 "launch lookahead ENTRADAS_MXFP4 GDN prefix without barrier");
                exigir_densa_hip(hipGetLastError(), "launch lookahead ENTRADAS_MXFP4 GDN prefix without barrier");
            } else {
                lancar_densa(sPrefixo, ModoSaidaDensa::F32_GDN_BLOCADA, 0, 0, fluxo);
            }
            lancar_sobrescrever_portas_ab(dadosAB, true, fluxo, true);
            return;
        }

        const int nTotalQSA = int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA);
        const int nFatiaQSA = int(dimensoes_modelo::GDN_DIM_V);
        const bool temMX = (entrada.pesoMXFP4 != nullptr && entrada.escalaE8M0 != nullptr);
        const bool temI8 = (entrada.peso != nullptr && entrada.escala != nullptr);
        if (entrada.n != nTotalQSA || fatiasNPU < 1u || fatiasNPU > 3u || (temMX == temI8) ||
            (temMX && (entrada.peso != nullptr || entrada.escala != nullptr)) ||
            (!temMX && (entrada.pesoMXFP4 != nullptr || entrada.escalaE8M0 != nullptr)) ||
            entrada.pesoAB || entrada.escalaAB)
            throw std::invalid_argument("lookahead E3 QSA complementary range received invalid ENTRADAS_MXFP4 descriptors");
        if (fatiasNPU == 3u) {
            return;
        }
        const int pularQSA = int(fatiasNPU) * nFatiaQSA;
        ParametrosDensos sQSA = entrada;
        if (temMX) {
            sQSA.pesoMXFP4 = entrada.pesoMXFP4 + (size_t(pularQSA) / 16u) * passoMX;
            sQSA.escalaE8M0 = entrada.escalaE8M0 + size_t(pularQSA) * size_t(entrada.k / 32);
            sQSA.linhasPuladasMXFP4 = pularQSA;
        } else {
            const size_t passoI8 = leiaute_densas::passo_linha_int8(uint64_t(entrada.k));
            sQSA.peso = entrada.peso + size_t(pularQSA) * passoI8;
            sQSA.escala = entrada.escala + pularQSA;
        }
        sQSA.n = nTotalQSA - pularQSA;
        sQSA.passoSaidaF32 = nTotalQSA;
        sQSA.deslocamentoColunaSaida = pularQSA;
        sQSA.mapaColunaSaida = 0u;
        ParametrosDensos dQSA = completar_passos_densa(sQSA);
        const PlanoDenso pQSA = validar_densa(dQSA, ModoSaidaDensa::F32, 0, 0);
        if (semBarreiraPrimeiro && dQSA.n >= COLUNAS && pQSA.partesK == 1 && !pQSA.bytesContadores && (dQSA.k % 64 == 0) &&
            linhas_principais_cauda_densa(ModoSaidaDensa::F32, dQSA.m) == dQSA.m) {
            dQSA.grupoM = pQSA.grupoM;
            const int blocosQSA = ((dQSA.m + LINHAS - 1) / LINHAS) * ((dQSA.n + COLUNAS - 1) / COLUNAS);
            void* argumentosQSA[] = {&dQSA};
            const void* fnQSA = temMX
                ? reinterpret_cast<const void*>(
                      gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32, false, true>)
                : reinterpret_cast<const void*>(
                      gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32>);
            exigir_densa_hip(hipExtLaunchKernel(fnQSA, dim3(blocosQSA), dim3(FIOS), argumentosQSA, 0, fluxo,
                                                nullptr, nullptr, hipExtAnyOrderLaunch),
                             "launch lookahead ENTRADAS_MXFP4 QSA tail without barrier");
            exigir_densa_hip(hipGetLastError(), "launch lookahead ENTRADAS_MXFP4 QSA tail without barrier");
        } else {
            lancar_densa(sQSA, ModoSaidaDensa::F32, 0, 0, fluxo);
        }
    } else {
        const bool temMX = (entrada.pesoMXFP4 != nullptr || entrada.escalaE8M0 != nullptr);
        if (!entrada.peso || !entrada.escala ||
            (temMX && (!entrada.pesoMXFP4 || !entrada.escalaE8M0)) ||
            entrada.m < 768 || entrada.m > 2048 || entrada.k != int(dimensoes_modelo::OCULTO))
            throw std::invalid_argument("lookahead E3 complementary dense range outside M768..2048 selective/INT8 contract");
        const size_t passoI8 = leiaute_densas::passo_linha_int8(uint64_t(entrada.k));
        const size_t passoMX = leiaute_densas::passo_ladrilho_mxfp4(uint64_t(entrada.k));
        constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
        constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));

        if (!ehQSA) {
            const int nTotal = int(dimensoes_modelo::GDN_LINHAS_ENTRADA);
            const int nFatia = int(dimensoes_modelo::GDN_DIM_V);
            if (entrada.n != nTotal || fatiasNPU < 1u || fatiasNPU > 3u ||
                (temMX && (!entrada.pesoAB || !entrada.escalaAB)))
                throw std::invalid_argument("lookahead E3 GDN complementary range received invalid slice count or descriptors");
            ParametrosDensos dadosAB = completar_passos_densa(entrada);
            if (!dadosAB.pesoAB) {
                dadosAB.pesoAB = entrada.peso + size_t(dimensoes_modelo::GDN_LINHA_PORTAS) * passoI8;
                dadosAB.escalaAB = entrada.escala + size_t(dimensoes_modelo::GDN_LINHA_PORTAS);
                dadosAB.inicioAB = int(dimensoes_modelo::GDN_LINHA_PORTAS);
                dadosAB.linhasAB = 2 * int(dimensoes_modelo::GDN_CABECAS_V);
            }
            dadosAB.passoSaidaF32 = nTotal;
            if (fatiasNPU <= 2u) {
                if (temMX) {
                    const int pularMX = (fatiasNPU == 2u) ? nFatia : 0;
                    ParametrosDensos sMX = entrada;
                    sMX.peso = nullptr;
                    sMX.escala = nullptr;
                    sMX.pesoAB = nullptr;
                    sMX.escalaAB = nullptr;
                    sMX.inicioAB = 0;
                    sMX.linhasAB = 0;
                    sMX.pesoMXFP4 = entrada.pesoMXFP4 + (size_t(pularMX) / 16u) * passoMX;
                    sMX.escalaE8M0 = entrada.escalaE8M0 + size_t(pularMX) * size_t(entrada.k / 32);
                    sMX.linhasPuladasMXFP4 = pularMX;
                    sMX.n = propriedades_modelo::GDN_LINHAS_VZ_MXFP4 - pularMX;
                    sMX.passoSaidaF32 = nTotal;
                    sMX.deslocamentoColunaSaida = propriedades_modelo::GDN_LINHAS_QK_INT8 + pularMX;
                    sMX.mapaColunaSaida = 0u;
                    ParametrosDensos dMX = completar_passos_densa(sMX);
                    const PlanoDenso pMX = validar_densa(dMX, ModoSaidaDensa::F32, 0, 0);
                    if (semBarreiraPrimeiro && pMX.partesK == 1 && !pMX.bytesContadores && (dMX.k % 64 == 0) &&
                        linhas_principais_cauda_densa(ModoSaidaDensa::F32_GDN_BLOCADA, dMX.m) == dMX.m) {
                        dMX.grupoM = pMX.grupoM;
                        const int blocosMX = ((dMX.m + LINHAS - 1) / LINHAS) * ((dMX.n + COLUNAS - 1) / COLUNAS);
                        void* argumentosMX[] = {&dMX};
                        const void* fnMX = reinterpret_cast<const void*>(
                            gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32_GDN_BLOCADA,
                                              false, true>);
                        exigir_densa_hip(hipExtLaunchKernel(fnMX, dim3(blocosMX), dim3(FIOS), argumentosMX, 0, fluxo,
                                                            nullptr, nullptr, hipExtAnyOrderLaunch),
                                         "launch lookahead selective MXFP4 GDN slice without barrier");
                        exigir_densa_hip(hipGetLastError(), "launch lookahead selective MXFP4 GDN slice without barrier");
                    } else {
                        lancar_densa(sMX, ModoSaidaDensa::F32_GDN_BLOCADA, 0, 0, fluxo);
                    }
                } else {
                    const int deslI8 = int(fatiasNPU) * nFatia;
                    ParametrosDensos sI8 = entrada;
                    sI8.pesoAB = nullptr;
                    sI8.escalaAB = nullptr;
                    sI8.inicioAB = 0;
                    sI8.linhasAB = 0;
                    sI8.peso = entrada.peso + size_t(deslI8) * passoI8;
                    sI8.escala = entrada.escala + deslI8;
                    sI8.n = int(dimensoes_modelo::GDN_LINHA_PORTAS) - deslI8;
                    sI8.passoSaidaF32 = nTotal;
                    sI8.deslocamentoColunaSaida = deslI8;
                    sI8.mapaColunaSaida = 0u;
                    ParametrosDensos dI8 = completar_passos_densa(sI8);
                    const PlanoDenso pI8 = validar_densa(dI8, ModoSaidaDensa::F32, 0, 0);
                    if (semBarreiraPrimeiro && pI8.partesK == 1 && !pI8.bytesContadores && (dI8.k % 64 == 0) &&
                        linhas_principais_cauda_densa(ModoSaidaDensa::F32_GDN_BLOCADA, dI8.m) == dI8.m) {
                        dI8.grupoM = pI8.grupoM;
                        const int blocosI8 = ((dI8.m + LINHAS - 1) / LINHAS) * ((dI8.n + COLUNAS - 1) / COLUNAS);
                        void* argumentosI8[] = {&dI8};
                        const void* fnI8 = reinterpret_cast<const void*>(
                            gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32_GDN_BLOCADA>);
                        exigir_densa_hip(hipExtLaunchKernel(fnI8, dim3(blocosI8), dim3(FIOS), argumentosI8, 0, fluxo,
                                                            nullptr, nullptr, hipExtAnyOrderLaunch),
                                         "launch lookahead monolithic INT8 GDN slice without barrier");
                        exigir_densa_hip(hipGetLastError(), "launch lookahead monolithic INT8 GDN slice without barrier");
                    } else {
                        lancar_densa(sI8, ModoSaidaDensa::F32_GDN_BLOCADA, 0, 0, fluxo);
                    }
                }
                lancar_sobrescrever_portas_ab(dadosAB, true, fluxo, true);
            } else {
                lancar_sobrescrever_portas_ab(dadosAB, true, fluxo, semBarreiraPrimeiro);
            }
            return;
        }

        const int nTotalQSA = int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA);
        const int nFatiaQ = int(dimensoes_modelo::ATENCAO_DIM);
        if (entrada.n != nTotalQSA || fatiasNPU < 1u || fatiasNPU > 4u || entrada.pesoAB || entrada.escalaAB)
            throw std::invalid_argument("lookahead E3 QSA complementary range received invalid slice count or descriptors");
        if (fatiasNPU == 4u) {
            return;
        }

        if (!temMX) {
            const int deslCauda = (fatiasNPU == 3u)
                ? int(dimensoes_modelo::ATENCAO_DESLOCAMENTO_INDEXADOR)
                : int(dimensoes_modelo::ATENCAO_LINHAS_Q_PORTA);
            const ModoSaidaDensa modoCauda = (fatiasNPU == 3u)
                ? ModoSaidaDensa::F32
                : ModoSaidaDensa::F32_QSA_BLOCADA;
            ParametrosDensos sCauda = entrada;
            sCauda.peso = entrada.peso + size_t(deslCauda) * passoI8;
            sCauda.escala = entrada.escala + deslCauda;
            sCauda.n = nTotalQSA - deslCauda;
            sCauda.passoSaidaF32 = nTotalQSA;
            sCauda.deslocamentoColunaSaida = deslCauda;
            sCauda.mapaColunaSaida = 0u;
            ParametrosDensos dCauda = completar_passos_densa(sCauda);
            const PlanoDenso pCauda = validar_densa(dCauda, ModoSaidaDensa::F32, 0, 0);
            if (semBarreiraPrimeiro && pCauda.partesK == 1 && !pCauda.bytesContadores && (dCauda.k % 64 == 0) &&
                linhas_principais_cauda_densa(modoCauda, dCauda.m) == dCauda.m) {
                dCauda.grupoM = pCauda.grupoM;
                const int blocosCauda = ((dCauda.m + LINHAS - 1) / LINHAS) * ((dCauda.n + COLUNAS - 1) / COLUNAS);
                void* argumentosCauda[] = {&dCauda};
                const void* fnCauda = (fatiasNPU == 3u)
                    ? reinterpret_cast<const void*>(
                          gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32>)
                    : reinterpret_cast<const void*>(
                          gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32_QSA_BLOCADA>);
                exigir_densa_hip(hipExtLaunchKernel(fnCauda, dim3(blocosCauda), dim3(FIOS), argumentosCauda, 0, fluxo,
                                                    nullptr, nullptr, hipExtAnyOrderLaunch),
                                 "launch lookahead monolithic INT8 QSA tail without barrier");
                exigir_densa_hip(hipGetLastError(), "launch lookahead monolithic INT8 QSA tail without barrier");
            } else {
                lancar_densa(sCauda, modoCauda, 0, 0, fluxo);
            }
            if (fatiasNPU == 1u) {
                constexpr int CAB_Q = int(dimensoes_modelo::ATENCAO_CABECAS_Q);
                constexpr int DIM_CAB = int(dimensoes_modelo::ATENCAO_DIM_CABECA);
                static_assert(DIM_CAB == COLUNAS, "monolithic QSA gate slice per head must match N256 tile");
                ParametrosDensos dBase = completar_passos_densa(entrada);
                const int principais = linhas_principais_cauda_densa(ModoSaidaDensa::F32, dBase.m);
                for (int h = 0; h < CAB_Q; ++h) {
                    const int linPorta = h * (2 * DIM_CAB) + DIM_CAB;
                    ParametrosDensos dPorta = dBase;
                    dPorta.m = principais;
                    dPorta.n = DIM_CAB;
                    dPorta.peso = entrada.peso + size_t(linPorta) * passoI8;
                    dPorta.escala = entrada.escala + linPorta;
                    dPorta.passoSaidaF32 = nTotalQSA;
                    dPorta.deslocamentoColunaSaida = linPorta;
                    dPorta.mapaColunaSaida = 0u;
                    dPorta.grupoM = 1;
                    const int blocosP = (principais + LINHAS - 1) / LINHAS;
                    void* argsP[] = {&dPorta};
                    const void* fnP = reinterpret_cast<const void*>(
                        gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32>);
                    exigir_densa_hip(hipExtLaunchKernel(fnP, dim3(blocosP), dim3(FIOS), argsP, 0, fluxo,
                                                        nullptr, nullptr, hipExtAnyOrderLaunch),
                                     "launch lookahead monolithic INT8 QSA gate head");
                    exigir_densa_hip(hipGetLastError(), "launch lookahead monolithic INT8 QSA gate head");
                    if (principais != dBase.m) {
                        const PlanoDenso pTail = planejar_cauda_densa(
                            ModoSaidaDensa::F32, dBase.m - principais, DIM_CAB, dBase.k);
                        ParametrosDensos dTail = dPorta;
                        dTail.m = dBase.m - principais;
                        dTail.x += size_t(principais) * size_t(dBase.passoX);
                        dTail.saidaF32 += size_t(principais) * size_t(nTotalQSA);
                        dTail.grupoM = pTail.grupoM;
                        void* argsT[] = {&dTail};
                        const void* fnT = reinterpret_cast<const void*>(
                            gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 32, 4, 1, ModoSaidaDensa::F32>);
                        exigir_densa_hip(hipExtLaunchKernel(fnT, dim3(pTail.blocos), dim3(pTail.threads), argsT, 0,
                                                            fluxo, nullptr, nullptr, hipExtAnyOrderLaunch),
                                         "launch lookahead monolithic INT8 QSA gate tail");
                        exigir_densa_hip(hipGetLastError(), "launch lookahead monolithic INT8 QSA gate tail");
                    }
                }
            }
            return;
        }

        const int deslI8 = (fatiasNPU == 3u)
            ? (nFatiaQ + int(dimensoes_modelo::ATENCAO_DIM_KV))
            : nFatiaQ;
        const ModoSaidaDensa modoI8 = (fatiasNPU == 3u)
            ? ModoSaidaDensa::F32
            : ModoSaidaDensa::F32_QSA_BLOCADA;
        ParametrosDensos sInt8 = entrada;
        sInt8.pesoMXFP4 = nullptr;
        sInt8.escalaE8M0 = nullptr;
        sInt8.peso = entrada.peso + size_t(deslI8) * passoI8;
        sInt8.escala = entrada.escala + deslI8;
        sInt8.n = propriedades_modelo::QSA_LINHAS_INT8_SELETIVO - deslI8;
        sInt8.passoSaidaF32 = nTotalQSA;
        sInt8.deslocamentoColunaSaida = (fatiasNPU == 3u)
            ? int(dimensoes_modelo::ATENCAO_DESLOCAMENTO_INDEXADOR)
            : deslI8;
        sInt8.mapaColunaSaida = (fatiasNPU == 3u) ? 0u : 1u;
        ParametrosDensos dI8 = completar_passos_densa(sInt8);
        const PlanoDenso pI8 = validar_densa(dI8, ModoSaidaDensa::F32, 0, 0);
        if (semBarreiraPrimeiro && pI8.partesK == 1 && !pI8.bytesContadores && (dI8.k % 64 == 0) &&
            linhas_principais_cauda_densa(modoI8, dI8.m) == dI8.m) {
            dI8.grupoM = pI8.grupoM;
            const int blocosI8 = ((dI8.m + LINHAS - 1) / LINHAS) * ((dI8.n + COLUNAS - 1) / COLUNAS);
            void* argumentosI8[] = {&dI8};
            const void* fnI8 = (fatiasNPU == 3u)
                ? reinterpret_cast<const void*>(
                      gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32>)
                : reinterpret_cast<const void*>(
                      gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32_QSA_BLOCADA>);
            exigir_densa_hip(hipExtLaunchKernel(fnI8, dim3(blocosI8), dim3(FIOS), argumentosI8, 0, fluxo,
                                                nullptr, nullptr, hipExtAnyOrderLaunch),
                             "launch lookahead selective INT8 QSA slice without barrier");
            exigir_densa_hip(hipGetLastError(), "launch lookahead selective INT8 QSA slice without barrier");
        } else {
            lancar_densa(sInt8, modoI8, 0, 0, fluxo);
        }

        if (fatiasNPU < 3u) {
            const int pularMX = (fatiasNPU == 2u) ? nFatiaQ : 0;
            ParametrosDensos sMX = entrada;
            sMX.peso = nullptr;
            sMX.escala = nullptr;
            sMX.pesoMXFP4 = entrada.pesoMXFP4 + (size_t(pularMX) / 16u) * passoMX;
            sMX.escalaE8M0 = entrada.escalaE8M0 + size_t(pularMX) * size_t(entrada.k / 32);
            sMX.linhasPuladasMXFP4 = pularMX;
            sMX.n = propriedades_modelo::QSA_LINHAS_MXFP4_SELETIVO - pularMX;
            sMX.passoSaidaF32 = nTotalQSA;
            sMX.deslocamentoColunaSaida = pularMX;
            sMX.mapaColunaSaida = 2u;
            ParametrosDensos dMX = completar_passos_densa(sMX);
            const PlanoDenso pMX = validar_densa(dMX, ModoSaidaDensa::F32, 0, 0);
            if (pMX.partesK == 1 && !pMX.bytesContadores && (dMX.k % 64 == 0) &&
                linhas_principais_cauda_densa(ModoSaidaDensa::F32, dMX.m) == dMX.m) {
                dMX.grupoM = pMX.grupoM;
                const int blocosMX = ((dMX.m + LINHAS - 1) / LINHAS) * ((dMX.n + COLUNAS - 1) / COLUNAS);
                void* argumentosMX[] = {&dMX};
                const void* fnMX = reinterpret_cast<const void*>(
                    gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32, false, true>);
                exigir_densa_hip(hipExtLaunchKernel(fnMX, dim3(blocosMX), dim3(FIOS), argumentosMX, 0, fluxo,
                                                    nullptr, nullptr, hipExtAnyOrderLaunch),
                                 "launch lookahead selective MXFP4 QSA slice without barrier");
                exigir_densa_hip(hipGetLastError(), "launch lookahead selective MXFP4 QSA slice without barrier");
            } else {
                lancar_densa(sMX, ModoSaidaDensa::F32, 0, 0, fluxo);
            }
        }
    }
}

#undef MK395_LINK_LANCADOR_DENSO
#endif  // MK395_SO_DECLARAR_LANCADOR_DENSO

}  // namespace megakernel::prefill_denso
