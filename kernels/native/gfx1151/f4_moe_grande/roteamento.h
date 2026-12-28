/**
 * Agrupamento GPU estável de rotas MoE sem limite de máscara de 64 tokens.
 *
 * Responsabilidades: contar por ladrilho, construir CSR, dispersar coeficientes
 * e emitir faixas; conservar a ordem inteira token/especialista da referência;
 * prefixar e emitir as faixas num único lançamento paralelo, com uma segunda lista na ordem que a porta segue; no executor de prefill M8B, emitir as faixas por
 * segmento de tokens, com o bit pequeno decidido pela contagem do especialista no segmento.
 * @package megakernel.native.gfx1151.f4_moe_grande
 * @llmdoc Kernels em sequência no mesmo stream, sem espera entre CTAs. Atômicos
 *   operam somente sobre inteiros (histograma, máscaras e código de erro).
 */
#pragma once
#include <hip/hip_runtime.h>
#include "interface.h"
#include "../dimensoes_modelo.h"

namespace moe_grande {
enum Erro : uint32_t {
    ID_INVALIDO = 1,
    ID_REPETIDO = 2,
    PESO_INVALIDO = 4,
    CAPACIDADE_INVALIDA = 8,
    SHARED_NPU_FALHOU = 16,
    LOOKAHEAD_DENSO_NPU_FALHOU = 32,
    SAIDA_DENSA_NPU_FALHOU = 64,
    MOE_ROTEADO_NPU_FALHOU = 128,
    HC_BAIXO_NPU_FALHOU = 256
};

/**
 * Conta as rotas de 128 tokens, incluindo o compartilhado.
 * @param e entradas top-k já completas
 * @param a agrupamento com erro inicialmente zero
 * @return void
 * @throws Nenhuma; kernel sinaliza erros no latch inteiro existente.
 * @llmdoc Cada bloco grava uma linha completa do histograma, inclusive zeros.
 *   IDs/pesos inválidos são sinalizados, nunca substituídos por especialista zero.
 */
static __global__ __launch_bounds__(TAMANHO_BLOCO) void contar_rotas(Entrada e, Agrupamento a) {
    __shared__ uint32_t contagens[ESPECIALISTAS];
    for(uint32_t i = threadIdx.x; i < ESPECIALISTAS; i += TAMANHO_BLOCO) contagens[i] = 0;
    __syncthreads();
    const uint32_t token = blockIdx.x * TOKENS_POR_GRUPO + threadIdx.x;
    if(token < e.tokens) {
        uint32_t erro = 0;
        for(uint32_t k = 0; k < ESCOLHAS; ++k) {
            const int32_t especialista = e.indices[size_t(token) * ESCOLHAS + k];
            const float peso = e.pesos[size_t(token) * ESCOLHAS + k];
            if(especialista < 0 || especialista >= int32_t(ROTEADOS)) erro |= ID_INVALIDO;
            if(!isfinite(peso) || peso < 0.f) erro |= PESO_INVALIDO;
            for(uint32_t j = 0; j < k; ++j)
                if(especialista == e.indices[size_t(token) * ESCOLHAS + j]) erro |= ID_REPETIDO;
        }
        const float compartilhado = e.compartilhado[token];
        if(!isfinite(compartilhado) || compartilhado < 0.f || compartilhado > 1.f) erro |= PESO_INVALIDO;
        if(erro) atomicOr(a.erro, erro);
        else {
            for(uint32_t k = 0; k < ESCOLHAS; ++k)
                atomicAdd(&contagens[e.indices[size_t(token) * ESCOLHAS + k]], 1u);
            if(token >= e.inicio_compartilhado_gpu)
                atomicAdd(&contagens[ROTEADOS], 1u);
        }
    }
    __syncthreads();
    for(uint32_t i = threadIdx.x; i < ESPECIALISTAS; i += TAMANHO_BLOCO)
        a.contagens[size_t(blockIdx.x) * ESPECIALISTAS + i] = contagens[i];
}

/** Threads da CTA única de prefixar_grupos_preparar_faixas: uma por especialista, em ondas inteiras. */
constexpr uint32_t TAMANHO_BLOCO_FAIXAS = (ESPECIALISTAS + 31) / 32 * 32;
/** Ondas wave32 dessa CTA. */
constexpr uint32_t ONDAS_BLOCO_FAIXAS = TAMANHO_BLOCO_FAIXAS / 32;
static_assert(ONDAS_BLOCO_FAIXAS <= 32, "per-wave totals fit in a single scan wave");

/** Ladrilhos de contagem pedidos juntos por cada thread das faixas. */
constexpr uint32_t LOTE_CONTAGENS = 16;

/**
 * Prefixa as contagens dos ladrilhos do especialista da thread.
 * @tparam Visitar functor (grupo, quantidade antes do grupo)
 * @param a contagens de contar_rotas; recebe prefixos e totais
 * @param especialista especialista da thread (< ESPECIALISTAS)
 * @param grupos ladrilhos de 128 tokens do bloco
 * @param visitar chamado uma vez por grupo, em ordem crescente
 * @return tokens do especialista no bloco
 * @throws Nenhuma; só inteiros.
 * @llmdoc As contagens são pedidas em lotes de LOTE_CONTAGENS: uma espera de memória por lote, não por ladrilho. Os
 *   pedidos além do último grupo releem o último e não contam.
 */
template <typename Visitar>
__device__ __forceinline__ uint32_t prefixar_contagens(const Agrupamento& a, uint32_t especialista, uint32_t grupos,
    Visitar visitar) {
    uint32_t quantidade = 0;
    for(uint32_t inicio = 0; inicio < grupos; inicio += LOTE_CONTAGENS) {
        uint32_t contagens[LOTE_CONTAGENS];
        #pragma unroll
        for(uint32_t i = 0; i < LOTE_CONTAGENS; ++i)
            contagens[i] = a.contagens[size_t(min(inicio + i, grupos - 1)) * ESPECIALISTAS + especialista];
        #pragma unroll
        for(uint32_t i = 0; i < LOTE_CONTAGENS; ++i)
            if(inicio + i < grupos) {
                visitar(inicio + i, quantidade);
                a.prefixos[size_t(inicio + i) * ESPECIALISTAS + especialista] = quantidade;
                quantidade += contagens[i];
            }
    }
    a.totais[especialista] = quantidade;
    return quantidade;
}

/** Valores somados pela varredura das faixas: quantidade, faixas e especialistas curtos. */
constexpr uint32_t VALORES_VARREDURA = 3;

/**
 * Varredura inclusiva inteira de três valores dentro da onda wave32.
 * @param valores (quantidade, faixas, curtos) da lane; recebe a soma inclusiva das lanes 0..lane
 * @param lane via de 0 a 31
 * @return void
 * @throws Nenhuma; somente inteiros sem sinal e trocas entre vias.
 * @llmdoc Adição uint32_t é associativa (inclusive módulo 2^32), logo o resultado
 *   é exatamente o da soma serial em ordem crescente de via. Todas as 32 vias
 *   participam de cada __shfl_up; a via abaixo de d só não acumula.
 */
__device__ __forceinline__ void varrer_onda_faixas(uint32_t (&valores)[VALORES_VARREDURA], uint32_t lane) {
    #pragma unroll
    for(uint32_t d = 1; d < 32; d <<= 1)
        #pragma unroll
        for(uint32_t i = 0; i < VALORES_VARREDURA; ++i) {
            const uint32_t anterior = __shfl_up(valores[i], d, 32);
            if(lane >= d) valores[i] += anterior;
        }
}

/**
 * Varredura das threads da CTA de faixas: prefixos exclusivos do especialista e totais da lista.
 * @llmdoc faixas_compartilhado é a quantidade de faixas do especialista ROTEADOS.
 */
struct PrefixosFaixas {
    uint32_t base, numero, curtos_antes;
    uint32_t base_total, faixas_total, curtos_total, faixas_compartilhado;
};

/**
 * Soma quantidade, faixas e curtos dos especialistas anteriores.
 * @param somas_ondas LDS dos totais por onda
 * @param faixas_compartilhado LDS com as faixas do compartilhado
 * @param quantidade tokens do especialista da thread (0 fora do contrato)
 * @param faixas faixas do especialista da thread
 * @param curto 1 se o especialista é uma faixa curta só (faixa_curta)
 * @return PrefixosFaixas da thread
 * @throws Nenhuma; só inteiros.
 * @llmdoc Varredura por onda, totais das ondas na LDS e varredura deles pela onda 0. Duas barreiras, tomadas por todas
 *   as threads da CTA.
 */
__device__ __forceinline__ PrefixosFaixas prefixar_faixas(uint32_t (&somas_ondas)[VALORES_VARREDURA][ONDAS_BLOCO_FAIXAS],
    uint32_t& faixas_compartilhado, uint32_t quantidade, uint32_t faixas, uint32_t curto) {
    const uint32_t onda = threadIdx.x / 32, lane = threadIdx.x % 32;
    uint32_t inclusivos[VALORES_VARREDURA] = {quantidade, faixas, curto};
    varrer_onda_faixas(inclusivos, lane);
    if(lane == 31)
        #pragma unroll
        for(uint32_t i = 0; i < VALORES_VARREDURA; ++i) somas_ondas[i][onda] = inclusivos[i];
    if(threadIdx.x == ROTEADOS) faixas_compartilhado = faixas;
    __syncthreads();
    if(onda == 0) {
        uint32_t totais[VALORES_VARREDURA];
        #pragma unroll
        for(uint32_t i = 0; i < VALORES_VARREDURA; ++i) totais[i] = lane < ONDAS_BLOCO_FAIXAS ? somas_ondas[i][lane] : 0u;
        varrer_onda_faixas(totais, lane);
        if(lane < ONDAS_BLOCO_FAIXAS)
            #pragma unroll
            for(uint32_t i = 0; i < VALORES_VARREDURA; ++i) somas_ondas[i][lane] = totais[i];
    }
    __syncthreads();
    const auto anteriores = [&](uint32_t i, uint32_t proprio) {
        return (onda ? somas_ondas[i][onda - 1] : 0u) + inclusivos[i] - proprio;
    };
    constexpr uint32_t ULTIMA = ONDAS_BLOCO_FAIXAS - 1;
    return {anteriores(0, quantidade), anteriores(1, faixas), anteriores(2, curto),
            somas_ondas[0][ULTIMA], somas_ondas[1][ULTIMA], somas_ondas[2][ULTIMA], faixas_compartilhado};
}

/**
 * Diz se o especialista roteado é uma faixa pequena só.
 * @param especialista especialista da thread
 * @param quantidade tokens dele no bloco
 * @param faixas faixas dele na lista
 * @return 1 ou 0
 * @throws Nenhuma.
 * @llmdoc O compartilhado nunca é curto: ele abre a lista da porta.
 */
__device__ __forceinline__ uint32_t faixa_curta(uint32_t especialista, uint32_t quantidade, uint32_t faixas) {
    return especialista < ROTEADOS && faixas == 1 && quantidade <= 8 ? 1u : 0u;
}

/**
 * Índice da primeira faixa do especialista na lista da porta.
 * @param especialista especialista da thread
 * @param curto faixa_curta do especialista
 * @param p prefixos e totais
 * @return posição na lista: compartilhado, roteados por ID crescente, últimos FAIXAS_CURTAS_NO_FIM curtos
 * @throws Nenhuma.
 * @llmdoc É uma permutação da lista da redução. A porta não soma nada entre faixas, então a ordem dela não muda bits. O
 *   compartilhado faz só conta, com os pesos já na L2, e no fim da lista deixaria as CTAs terminarem desencontradas; os
 *   itens curtos no fim encolhem essa espera. A redução continua na lista por ID crescente, de que a vez de cada token
 *   depende.
 */
__device__ __forceinline__ uint32_t posicao_porta(uint32_t especialista, uint32_t curto, const PrefixosFaixas& p) {
    if(especialista == ROTEADOS) return 0u;
    const uint32_t movidas = p.curtos_total < FAIXAS_CURTAS_NO_FIM ? p.curtos_total : FAIXAS_CURTAS_NO_FIM;
    const uint32_t primeira = p.curtos_total - movidas;
    if(curto && p.curtos_antes >= primeira) return p.faixas_total - (p.curtos_total - p.curtos_antes);
    return p.faixas_compartilhado + p.numero - (p.curtos_antes > primeira ? p.curtos_antes - primeira : 0u);
}

/** Estado LDS temporário da seleção gulosa de especialistas roteados quentes para a NPU XDNA 2. */
struct SelecaoMoENPULDS {
    uint32_t qtd_ou_base[ROTEADOS];
    uint32_t masc_npu[PALAVRAS_MASCARA_MOE_NPU];
    uint32_t slot_base[ROTEADOS];
    SlotMoENPU slots[MAX_SLOTS_MOE_NPU];
    uint32_t num_lotes_ativos;
    uint32_t num_slots_ativos;
    uint32_t pares_cedidos;
};

/**
 * Seleciona na onda 0 os especialistas roteados de maior densidade `q / ceil(q / m_tile)` que cabem em
 * `lotes_max_moe_npu * 8` slots da NPU XDNA 2.
 * @param a agrupamento contendo `plano_moe_npu`, `lotes_max_moe_npu` e `m_tile_moe_npu`
 * @param especialista índice da thread (`0 .. TAMANHO_BLOCO_FAIXAS - 1`)
 * @param quantidade tokens roteados ao especialista desta thread
 * @param sel área LDS compartilhada pela CTA
 * @return bool verdadeiro se `especialista < ROTEADOS` foi cedido integralmente à NPU
 * @llmdoc Especialista cedido mantém `quantidade` intacta para `a.deslocamentos`, mas emite `0` faixas na GPU.
 */
__device__ __forceinline__ bool selecionar_especialistas_moe_npu_cta(
    const Agrupamento& a, uint32_t especialista, uint32_t quantidade, uint32_t faixas_gpu, SelecaoMoENPULDS& sel) {
    if (!a.plano_moe_npu || a.lotes_max_moe_npu == 0u) return false;
    static_assert(ROTEADOS <= 1024u && (ROTEADOS % 32u) == 0u, "ROTEADOS must be a multiple of 32 <= 1024");
    const uint32_t m_tile = (a.m_tile_moe_npu == 256u) ? 256u : 512u;
    const uint32_t cap_lotes = a.lotes_max_moe_npu < MAX_LOTES_MOE_NPU ? a.lotes_max_moe_npu : MAX_LOTES_MOE_NPU;
    const uint32_t cap_slots = cap_lotes * SLOTS_POR_LOTE_MOE_NPU;
    const uint32_t piso_tps = (m_tile == 256u) ? 16u : 32u;

    if (especialista < ROTEADOS) {
        const bool em_cache =
            ((a.mascara_cache_moe_npu[especialista >> 5] >> (especialista & 31u)) & 1u) != 0u;
        const uint32_t f_cap = faixas_gpu < 65535u ? faixas_gpu : 65535u;
        sel.qtd_ou_base[especialista] = (em_cache && quantidade > 0u) ? ((f_cap << 16) | (quantidade & 0xFFFFu)) : 0u;
        sel.slot_base[especialista] = 0u;
    }
    if (threadIdx.x < PALAVRAS_MASCARA_MOE_NPU) sel.masc_npu[threadIdx.x] = 0u;
    __syncthreads();

    if (threadIdx.x < 32u) {
        const uint32_t lane = threadIdx.x;
        uint32_t slots_usados = 0u;
        uint32_t pares_tot = 0u;
        while (slots_usados < cap_slots) {
            uint32_t melhor = 0u;
            #pragma unroll
            for (uint32_t g = 0u; g < PALAVRAS_MASCARA_MOE_NPU; ++g) {
                const uint32_t e_id = lane + g * 32u;
                const uint32_t pacote = sel.qtd_ou_base[e_id];
                const uint32_t q = pacote & 0xFFFFu;
                if (q > 0u) {
                    const uint32_t f_e = pacote >> 16;
                    const uint32_t ns = (q + m_tile - 1u) / m_tile;
                    const uint32_t tps = q / ns;
                    if (slots_usados + ns <= cap_slots && tps >= piso_tps) {
                        const uint32_t ganho = (f_e * 32u + q) / ns;
                        const uint32_t prio_ns = 15u - (ns < 15u ? ns : 15u);
                        const uint32_t chave = (ganho << 14) | (prio_ns << 10) | ((uint32_t(ROTEADOS) - 1u) - e_id);
                        if (chave > melhor) melhor = chave;
                    }
                }
            }
            #pragma unroll
            for (uint32_t d = 16u; d >= 1u; d >>= 1) {
                const uint32_t outro = __shfl_xor(melhor, int(d), 32);
                if (outro > melhor) melhor = outro;
            }
            if (melhor == 0u) break;
            const uint32_t win_e = (uint32_t(ROTEADOS) - 1u) - (melhor & 0x3FFu);
            const uint32_t q_win = sel.qtd_ou_base[win_e] & 0xFFFFu;
            const uint32_t ns_win = (q_win + m_tile - 1u) / m_tile;
            if (lane == 0u) {
                uint32_t idx_pool = 0u;
                const uint32_t w_win = win_e >> 5;
                #pragma unroll
                for (uint32_t w = 0u; w < PALAVRAS_MASCARA_MOE_NPU; ++w) {
                    if (w < w_win) {
                        idx_pool += __popc(a.mascara_cache_moe_npu[w]);
                    } else if (w == w_win) {
                        idx_pool += __popc(a.mascara_cache_moe_npu[w] & ((1u << (win_e & 31u)) - 1u));
                    }
                }
                sel.qtd_ou_base[win_e] = 0u;
                sel.masc_npu[win_e >> 5] |= (1u << (win_e & 31u));
                sel.slot_base[win_e] = slots_usados;
                for (uint32_t u = 0u; u < ns_win; ++u) {
                    const uint32_t off_rel = u * m_tile;
                    const uint32_t q_sub = (q_win - off_rel < m_tile) ? (q_win - off_rel) : m_tile;
                    sel.slots[slots_usados + u] = {win_e, off_rel, q_sub, idx_pool};
                }
            }
            slots_usados += ns_win;
            pares_tot += q_win;
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
        }
        if (lane == 0u) {
            const uint32_t lotes_ativos = (slots_usados + SLOTS_POR_LOTE_MOE_NPU - 1u) / SLOTS_POR_LOTE_MOE_NPU;
            const uint32_t slots_finais = lotes_ativos * SLOTS_POR_LOTE_MOE_NPU;
            for (uint32_t s = slots_usados; s < slots_finais; ++s) {
                sel.slots[s] = {0u, 0u, 0u, 0u};
            }
            sel.num_lotes_ativos = lotes_ativos;
            sel.num_slots_ativos = slots_usados;
            sel.pares_cedidos = pares_tot;
        }
    }
    __syncthreads();
    return (especialista < ROTEADOS) && (((sel.masc_npu[especialista >> 5] >> (especialista & 31u)) & 1u) != 0u);
}

/**
 * Publica `PlanoMoENPU` em VRAM somando `p.base` (`a.deslocamentos[e]`) ao deslocamento relativo de cada slot.
 */
__device__ __forceinline__ void publicar_plano_moe_npu_cta(
    const Agrupamento& a, uint32_t especialista, uint32_t base_csr, SelecaoMoENPULDS& sel) {
    if (!a.plano_moe_npu || a.lotes_max_moe_npu == 0u) return;
    if (especialista < ROTEADOS) sel.qtd_ou_base[especialista] = base_csr;
    __syncthreads();
    const uint32_t m_tile = (a.m_tile_moe_npu == 256u) ? 256u : 512u;
    if (threadIdx.x < PALAVRAS_MASCARA_MOE_NPU) a.plano_moe_npu->mascara_roti[threadIdx.x] = sel.masc_npu[threadIdx.x];
    if (threadIdx.x < uint32_t(ROTEADOS)) a.plano_moe_npu->slot_base_exp[threadIdx.x] = sel.slot_base[threadIdx.x];
    const uint32_t slots_finais = sel.num_lotes_ativos * SLOTS_POR_LOTE_MOE_NPU;
    for (uint32_t s = threadIdx.x; s < MAX_SLOTS_MOE_NPU; s += TAMANHO_BLOCO_FAIXAS) {
        SlotMoENPU sl = (s < slots_finais) ? sel.slots[s] : SlotMoENPU{0u, 0u, 0u, 0u};
        if (sl.quantidade > 0u) sl.csr_inicio += sel.qtd_ou_base[sl.especialista];
        a.plano_moe_npu->slots[s] = sl;
    }
    if (threadIdx.x == 0u) {
        a.plano_moe_npu->num_lotes_ativos = sel.num_lotes_ativos;
        a.plano_moe_npu->num_slots_ativos = sel.num_slots_ativos;
        a.plano_moe_npu->m_tile = m_tile;
        a.plano_moe_npu->pares_cedidos = sel.pares_cedidos;
    }
}

/**
 * Prefixa ladrilhos e especialistas e emite as faixas num único lançamento.
 * @param e quantidade de tokens
 * @param a histogramas completos de contar_rotas, saídas e capacidade contratada
 * @return void
 * @throws Nenhuma; capacidade inconsistente vira CAPACIDADE_INVALIDA no latch inteiro.
 * @llmdoc Uma CTA de TAMANHO_BLOCO_FAIXAS threads, thread t = especialista t. Cada
 *   thread percorre as contagens dos ladrilhos do seu especialista (prefixo exclusivo
 *   por ladrilho em a.prefixos e total), depois a CTA calcula os prefixos exclusivos da
 *   quantidade (deslocamentos) e da quantidade de faixas, ceil(q/64), de cada
 *   especialista: varredura por onda, totais das ondas na LDS e varredura deles pela
 *   onda 0. Cada especialista grava as suas faixas a partir do seu índice, em ordem
 *   crescente de especialista (o compartilhado por último), cortadas em
 *   TOKENS_POR_FAIXA, com o bit pequeno quando o especialista tem até 8 tokens, e grava as
 *   mesmas faixas na lista da porta a partir de posicao_porta, se houver lista. Tudo é
 *   inteiro: o resultado não depende da ordem das threads. No ramo de erro: deslocamentos[e]
 *   só se o índice da primeira faixa de e não passa da capacidade, faixa só com índice
 *   abaixo dela, e sem deslocamentos[513] nem numero_faixas quando a soma das faixas a
 *   excede; o teste base == 11M e a publicação final ficam com a thread 0. O latch é
 *   lido uma vez por todas as threads antes de qualquer barreira e nenhuma thread o
 *   escreve antes da última barreira: o retorno antecipado é uniforme na CTA.
 */
static __global__ __launch_bounds__(TAMANHO_BLOCO_FAIXAS) void prefixar_grupos_preparar_faixas(Entrada e, Agrupamento a) {
    if(*a.erro) return;
    __shared__ uint32_t somas_ondas[VALORES_VARREDURA][ONDAS_BLOCO_FAIXAS];
    __shared__ uint32_t faixas_compartilhado;
    __shared__ SelecaoMoENPULDS sel_npu;
    const uint32_t especialista = threadIdx.x;
    uint32_t quantidade = 0;
    if(especialista < ESPECIALISTAS) {
        const uint32_t grupos = (e.tokens + TOKENS_POR_GRUPO - 1) / TOKENS_POR_GRUPO;
        quantidade = prefixar_contagens(a, especialista, grupos, [](uint32_t, uint32_t) {});
    }
    const uint32_t faixas_brutas = quantidade / TOKENS_POR_FAIXA + (quantidade % TOKENS_POR_FAIXA != 0u);
    const bool cedido_npu = selecionar_especialistas_moe_npu_cta(a, especialista, quantidade, faixas_brutas, sel_npu);
    const uint32_t faixas = cedido_npu ? 0u : faixas_brutas;
    const uint32_t curto = cedido_npu ? 0u : faixa_curta(especialista, quantidade, faixas);
    const PrefixosFaixas p = prefixar_faixas(somas_ondas, faixas_compartilhado, quantidade, faixas, curto);
    const uint32_t base_total = p.base_total, faixas_total = p.faixas_total;
    if(especialista < ESPECIALISTAS) {
        if(p.numero <= a.capacidade_faixas) a.deslocamentos[especialista] = p.base;
        const uint32_t porta = posicao_porta(especialista, curto, p);
        for(uint32_t j = 0; j < faixas; ++j) {
            const uint32_t inicio = j * TOKENS_POR_FAIXA, restante = quantidade - inicio;
            const FaixaEspecialista f{especialista, p.base + inicio,
                restante < TOKENS_POR_FAIXA ? restante : TOKENS_POR_FAIXA, quantidade <= 8 ? 1u : 0u};
            if(p.numero + j < a.capacidade_faixas) a.faixas[p.numero + j] = f;
            if(a.faixas_porta && porta + j < a.capacidade_faixas) a.faixas_porta[porta + j] = f;
        }
    }
    publicar_plano_moe_npu_cta(a, especialista, p.base, sel_npu);
    if(threadIdx.x) return;
    if(faixas_total > a.capacidade_faixas) {
        atomicOr(a.erro, uint32_t(CAPACIDADE_INVALIDA));
        return;
    }
    a.deslocamentos[ESPECIALISTAS] = base_total;
    const uint32_t esperado = e.tokens * PARCELAS - min(e.inicio_compartilhado_gpu, e.tokens);
    if(base_total != esperado) {
        atomicOr(a.erro, uint32_t(CAPACIDADE_INVALIDA));
        return;
    }
    *a.numero_faixas = faixas_total;
}

/** Maior contagem de faixa pequena: o "quantidade <= 8" de prefixar_grupos_preparar_faixas, aplicado aqui ao segmento. */
constexpr uint32_t TOKENS_FAIXA_PEQUENA = 8;
/** Maior número de segmentos de um bloco (32.768 tokens em segmentos de 2.048). */
constexpr uint32_t SEGMENTOS_MAXIMOS = 16;
/** Tokens do especialista antes de cada segmento, e o total no fim: [fronteira][thread]. */
using FronteirasSegmentos = uint32_t[SEGMENTOS_MAXIMOS + 1][TAMANHO_BLOCO_FAIXAS];

/**
 * Conta ou grava as faixas de um especialista com o bit pequeno decidido por segmento de tokens.
 * @tparam GRAVAR falso só conta; verdadeiro grava as faixas a partir de numero (até a capacidade)
 * @param a capacidade da lista
 * @param lista destino das faixas (a.faixas ou a.faixas_porta); só usada com GRAVAR
 * @param especialista especialista desta thread, de 0 a 512
 * @param fronteiras LDS com os tokens do especialista antes de cada segmento, na coluna da thread
 * @param segmentos segmentos do bloco
 * @param base primeira linha compacta do especialista (deslocamentos[especialista]); só lida com GRAVAR
 * @param numero índice da primeira faixa do especialista na lista; só lido com GRAVAR
 * @return quantidade de faixas do especialista (a mesma nas duas instâncias)
 * @throws Nenhuma; só inteiros.
 * @llmdoc As linhas compactas do especialista seguem a ordem dos tokens (dispersar_rotas: prefixo por ladrilho e
 *   posição dentro dele), e o segmento é múltiplo de 128 tokens: as linhas de cada segmento são contíguas e vêm em
 *   ordem de segmento. Segmento com quantidade q entre 1 e TOKENS_FAIXA_PEQUENA vira uma faixa pequena de q linhas
 *   (o bloco daquele segmento sozinho teria o especialista inteiro com q tokens, pequeno = 1); segmento com mais
 *   entra numa corrida larga, cortada em faixas de TOKENS_POR_FAIXA como em prefixar_grupos_preparar_faixas,
 *   com pequeno = 0.
 *   Segmentos largos seguidos do mesmo especialista ficam na mesma corrida (faixas que cruzam a fronteira entre
 *   segmentos: a via larga não depende da composição da faixa, medido no ensaio focal M4096 e no M8B de 25/11/2026);
 *   a corrida fecha antes de uma faixa pequena e no fim, e segmento vazio não a fecha (as linhas dos vizinhos seguem
 *   contíguas). Faixas de índice a partir da capacidade não são gravadas, como em prefixar_grupos_preparar_faixas.
 */
template <bool GRAVAR>
__device__ __forceinline__ uint32_t percorrer_faixas_segmentos(const Agrupamento& a, FaixaEspecialista* lista,
    uint32_t especialista, const FronteirasSegmentos& fronteiras, uint32_t segmentos, uint32_t base, uint32_t numero) {
    uint32_t faixas = 0, consumidas = 0, corrida = 0;
    const auto gravar = [&](uint32_t primeira, uint32_t quantidade, uint32_t pequeno) {
        if constexpr (GRAVAR) {
            const uint32_t indice = numero + faixas;
            if(indice < a.capacidade_faixas) lista[indice] = {especialista, primeira, quantidade, pequeno};
        }
        ++faixas;
    };
    const auto fechar_corrida = [&]() {
        for(uint32_t inicio = 0; inicio < corrida; inicio += TOKENS_POR_FAIXA) {
            const uint32_t restante = corrida - inicio;
            gravar(base + consumidas - corrida + inicio, restante < TOKENS_POR_FAIXA ? restante : TOKENS_POR_FAIXA, 0u);
        }
        corrida = 0;
    };
    for(uint32_t segmento = 0; segmento < segmentos; ++segmento) {
        const uint32_t quantidade = fronteiras[segmento + 1][threadIdx.x] - fronteiras[segmento][threadIdx.x];
        if(!quantidade) continue;
        if(quantidade > TOKENS_FAIXA_PEQUENA) {
            corrida += quantidade;
            consumidas += quantidade;
            continue;
        }
        fechar_corrida();
        gravar(base + consumidas, quantidade, 1u);
        consumidas += quantidade;
    }
    fechar_corrida();
    return faixas;
}

/**
 * Prefixa ladrilhos e especialistas e emite as faixas por segmento de tokens num único lançamento.
 * @param e quantidade de tokens
 * @param a histogramas completos de contar_rotas, saídas e capacidade (capacidade_faixas_segmentos)
 * @param gruposSegmento ladrilhos de 128 tokens por segmento (16 para segmentos de 2048), não nulo
 * @return void
 * @throws Nenhuma; segmento nulo, mais de SEGMENTOS_MAXIMOS segmentos ou capacidade insuficiente vira
 *   CAPACIDADE_INVALIDA no latch inteiro.
 * @llmdoc Mesmo texto de prefixar_grupos_preparar_faixas (CTA única, thread t = especialista t, prefixos por
 *   ladrilho, totais, deslocamentos e as duas varreduras de onda), com a contagem e a gravação das faixas de cada
 *   especialista feitas por percorrer_faixas_segmentos. prefixos, totais e deslocamentos saem idênticos aos da
 *   versão de produção (só dependem das contagens); as faixas mudam só no corte e no bit pequeno, decididos por
 *   segmento, e continuam em ordem crescente de especialista (o compartilhado por último), o que preserva a
 *   indução de progresso da espera da vez na redução (a parcela anterior de um token é de especialista de ID menor,
 *   logo de faixa de índice menor). A lista da porta recebe as mesmas faixas na ordem de posicao_porta. Ramo de erro como na versão de produção; o teste do segmento nulo é uniforme
 *   (argumento do kernel) e vem antes de qualquer barreira. Texto do modo 1 da candidata
 *   MOE-M4096-BITS-IGUAIS-20261125, sem o argumento do modo 2.
 */
static __global__ __launch_bounds__(TAMANHO_BLOCO_FAIXAS) void prefixar_grupos_preparar_faixas_segmentos(Entrada e,
    Agrupamento a, uint32_t gruposSegmento) {
    if(*a.erro) return;
    const uint32_t grupos = (e.tokens + TOKENS_POR_GRUPO - 1) / TOKENS_POR_GRUPO;
    const uint32_t segmentos = gruposSegmento ? (grupos + gruposSegmento - 1) / gruposSegmento : 0u;
    if(!segmentos || segmentos > SEGMENTOS_MAXIMOS) {
        if(!threadIdx.x) atomicOr(a.erro, uint32_t(CAPACIDADE_INVALIDA));
        return;
    }
    __shared__ uint32_t somas_ondas[VALORES_VARREDURA][ONDAS_BLOCO_FAIXAS];
    __shared__ uint32_t faixas_compartilhado;
    __shared__ FronteirasSegmentos fronteiras;
    __shared__ SelecaoMoENPULDS sel_npu;
    const uint32_t especialista = threadIdx.x;
    uint32_t quantidade = 0, faixas = 0;
    if(especialista < ESPECIALISTAS) {
        quantidade = prefixar_contagens(a, especialista, grupos, [&](uint32_t grupo, uint32_t antes) {
            if(grupo % gruposSegmento == 0) fronteiras[grupo / gruposSegmento][especialista] = antes;
        });
        fronteiras[segmentos][especialista] = quantidade;
        faixas = percorrer_faixas_segmentos<false>(a, nullptr, especialista, fronteiras, segmentos, 0u, 0u);
    }
    const bool cedido_npu = selecionar_especialistas_moe_npu_cta(a, especialista, quantidade, faixas, sel_npu);
    if (cedido_npu) faixas = 0u;
    const uint32_t curto = cedido_npu ? 0u : faixa_curta(especialista, quantidade, faixas);
    const PrefixosFaixas p = prefixar_faixas(somas_ondas, faixas_compartilhado, quantidade, faixas, curto);
    const uint32_t base_total = p.base_total, faixas_total = p.faixas_total;
    if(especialista < ESPECIALISTAS) {
        if(p.numero <= a.capacidade_faixas) a.deslocamentos[especialista] = p.base;
        if (!cedido_npu) {
            (void)percorrer_faixas_segmentos<true>(a, a.faixas, especialista, fronteiras, segmentos, p.base, p.numero);
            if(a.faixas_porta)
                (void)percorrer_faixas_segmentos<true>(a, a.faixas_porta, especialista, fronteiras, segmentos, p.base,
                    posicao_porta(especialista, curto, p));
        }
    }
    publicar_plano_moe_npu_cta(a, especialista, p.base, sel_npu);
    if(threadIdx.x) return;
    if(faixas_total > a.capacidade_faixas) {
        atomicOr(a.erro, uint32_t(CAPACIDADE_INVALIDA));
        return;
    }
    a.deslocamentos[ESPECIALISTAS] = base_total;
    const uint32_t esperado = e.tokens * PARCELAS - min(e.inicio_compartilhado_gpu, e.tokens);
    if(base_total != esperado) {
        atomicOr(a.erro, uint32_t(CAPACIDADE_INVALIDA));
        return;
    }
    *a.numero_faixas = faixas_total;
}

/**
 * Dispersa tokens e coeficientes na CSR, com posição estável em cada especialista.
 * @param e entradas válidas
 * @param a prefixos, deslocamentos e saídas
 * @return void
 * @throws Nenhuma; erro anterior no latch inteiro encerra o kernel sem escrita.
 * @llmdoc Máscara de 128 bits por especialista representa apenas este ladrilho;
 *   popcounts anteriores dão a posição por token, independente da ordem de CTAs.
 *   linhas[token][0..9] é ordenado por ID, não por probabilidade; shared ocupa 10.
 */
static __global__ __launch_bounds__(TAMANHO_BLOCO) void dispersar_rotas(Entrada e, Agrupamento a) {
    if(blockIdx.x == 0 && threadIdx.x == 0 && a.bilhete_porta) {  // a CSR para a NPU não tem porta na GPU
        __hip_atomic_store(a.bilhete_porta, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(a.bilhete_porta + 1, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(a.bilhete_porta + 2, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    if(*a.erro) return;
    __shared__ uint32_t mascaras[ESPECIALISTAS][4];
    __shared__ uint32_t lds_masc_npu[PALAVRAS_MASCARA_MOE_NPU];
    __shared__ uint32_t lds_m_tile_npu;
    for(uint32_t i = threadIdx.x; i < ESPECIALISTAS * 4; i += TAMANHO_BLOCO)
        reinterpret_cast<uint32_t*>(mascaras)[i] = 0;
    if(threadIdx.x < PALAVRAS_MASCARA_MOE_NPU)
        lds_masc_npu[threadIdx.x] = (a.plano_moe_npu && a.lotes_max_moe_npu > 0u)
            ? a.plano_moe_npu->mascara_roti[threadIdx.x] : 0u;
    if(threadIdx.x == 0u)
        lds_m_tile_npu = (a.plano_moe_npu && a.lotes_max_moe_npu > 0u) ? a.plano_moe_npu->m_tile : 512u;
    __syncthreads();
    const uint32_t token = blockIdx.x * TOKENS_POR_GRUPO + threadIdx.x;
    const uint32_t onda = threadIdx.x / 32, lane = threadIdx.x % 32;
    const bool tem_compartilhado = token >= e.inicio_compartilhado_gpu;
    uint32_t ids_tok[ESCOLHAS];
    uint32_t k_roti_gpu = 0u;
    if(token < e.tokens) {
        #pragma unroll
        for(uint32_t k = 0; k < ESCOLHAS; ++k) {
            const uint32_t id_k = uint32_t(e.indices[size_t(token) * ESCOLHAS + k]);
            ids_tok[k] = id_k;
            atomicOr(&mascaras[id_k][onda], 1u << lane);
            const bool k_npu = ((lds_masc_npu[id_k >> 5] >> (id_k & 31u)) & 1u) != 0u;
            k_roti_gpu += !k_npu;
        }
        if(tem_compartilhado)
            atomicOr(&mascaras[ROTEADOS][onda], 1u << lane);
    }
    __syncthreads();
    if(token < e.tokens) {
        const uint32_t parcelas_tok = tem_compartilhado ? PARCELAS : ESCOLHAS;
        for(uint32_t k = 0; k < parcelas_tok; ++k) {
            const uint32_t especialista = k == ESCOLHAS ? ROTEADOS : ids_tok[k];
            uint32_t posicao = __popc(mascaras[especialista][onda] & ((1u << lane) - 1u));
            for(uint32_t anterior = 0; anterior < onda; ++anterior) posicao += __popc(mascaras[especialista][anterior]);
            const uint32_t base_exp = a.deslocamentos[especialista];
            const uint32_t linha = base_exp +
                a.prefixos[size_t(blockIdx.x) * ESPECIALISTAS + especialista] + posicao;
            const bool eh_npu = (k < ESCOLHAS) && (((lds_masc_npu[especialista >> 5] >> (especialista & 31u)) & 1u) != 0u);
            if (!eh_npu) {
                uint32_t ordem = k_roti_gpu;
                if(k < ESCOLHAS) {
                    ordem = 0u;
                    #pragma unroll
                    for(uint32_t j = 0; j < ESCOLHAS; ++j) {
                        const uint32_t ej = ids_tok[j];
                        const bool ej_npu = ((lds_masc_npu[ej >> 5] >> (ej & 31u)) & 1u) != 0u;
                        ordem += (!ej_npu && ej < especialista);
                    }
                }
                a.tokens[linha] = empacotar_entrada_csr(token, ordem);
                a.coeficientes[linha] = k == ESCOLHAS ? e.compartilhado[token] : e.pesos[size_t(token) * ESCOLHAS + k];
                a.linhas[size_t(token) * PARCELAS + (k == ESCOLHAS ? ESCOLHAS : ordem)] = linha;
            } else {
                uint32_t idx_npu = 0u;
                #pragma unroll
                for(uint32_t j = 0; j < ESCOLHAS; ++j) {
                    const uint32_t ej = ids_tok[j];
                    const bool ej_npu = ((lds_masc_npu[ej >> 5] >> (ej & 31u)) & 1u) != 0u;
                    idx_npu += (ej_npu && ej < especialista);
                }
                const uint32_t rel = linha - base_exp;
                const uint32_t flat_npu_row = a.plano_moe_npu->slot_base_exp[especialista] * lds_m_tile_npu + rel;
                a.tokens[linha] = empacotar_entrada_csr(token, 0u);
                a.coeficientes[linha] = e.pesos[size_t(token) * ESCOLHAS + k];
                a.linhas[size_t(token) * PARCELAS + k_roti_gpu + idx_npu] = flat_npu_row;
            }
        }
    }
}
} // namespace moe_grande
