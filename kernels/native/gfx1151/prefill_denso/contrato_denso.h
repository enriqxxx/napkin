/**
 * Contratos e planejamento dos GEMMs densos/HC de bloco grande do porte Windows 395.
 *
 * Responsabilidades:
 * - fixar os formatos INT8 por canal, ativações BF16 e epílogos de produção;
 * - selecionar variantes e dimensionar grade, parciais e contadores;
 * - escolher a ordem da grade (grupoM) que lê da DRAM uma vez os pesos maiores que o MALL;
 * - recusar formas inválidas antes de qualquer lançamento ou alocação GPU;
 * - distinguir as representações privadas F32 de GDN e QSA sem mudar os modos lineares;
 * - transportar o campo linhasInvertidas, com que o HC baixo do misturador HC do MoE e o HC baixo do misturador HC
 *   da atenção percorrem as linhas de ladrilho do último token para o primeiro;
 * - separar a última linha incompleta de ladrilhos de 128 tokens (resto de 1 a 64 tokens, como a cauda M1856) para
 *   ladrilhos de 64 tokens num segundo lançamento;
 * - escolher o ladrilho do HC baixo pelo tamanho do bloco (128, 64 ou 96 tokens), com as mesmas partes S8;
 * - admitir as projeções blocadas e o ladrilho N256 em todo bloco de m >= 256 múltiplo de 256;
 * - dizer quantas linhas de uma faixa da entrada GDN blocada vão ao ladrilho de 128 tokens, também nos blocos
 *   diferentes de 2048 linhas (linhas_principais_entrada_GDN_faixa);
 * - dividir as saídas de K grande (out_proj GDN e o_proj QSA) em rodadas cheias de `vagas_n256_denso()` grupos 128x256
 *   (`2 * wgps_dispositivo_atual()`) e uma sobra em ladrilhos menores, para os WGPs ativos terminarem juntos
 *   (dividir_saida_densa).
 *
 * @package megakernel.native.gfx1151.prefill_denso
 * @llmdoc Cabeçalho de contrato e planejamento para o executor F2: consulta `topologia_wgp.h` apenas no host para
 *   dimensionar `limiar_peso_grupo_m_denso()`, `vagas_n256_denso()` e `linhas_ladrilho_HC_baixo()`, sem carregar pesos
 *   nem alocar bancos (os bancos pertencem ao chamador).
 *   F32_GDN_BLOCADA identifica somente uma representação privada do prefill integral:
 *   o lançador reutiliza o contrato F32, e produtor e leitor preservam o banco sem padding.
 *   F32_QSA_BLOCADA identifica somente a transposição local de Q/K no prefill QSA
 *   integral M2048/M1856/N13952/K2560; gates, V, IQ e raw conservam posições lineares.
 *   A ordem invertida das linhas do HC baixo (HC_MoE e HC_atencao) só muda qual CTA calcula cada ladrilho:
 *   operandos, ordem FP, split-K e escritores por elemento são os mesmos. Ela existe porque a combinação fundida
 *   grava o normado em ordem crescente de token e o HC cima o relê em ordem crescente; com 41,9 MB de normado
 *   contra 32 MB de MALL, o HC baixo invertido começa pelo que a combinação acabou de gravar e termina onde o HC
 *   cima começa. O HC cima e o misturador final seguem em ordem crescente.
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include "../dimensoes_modelo.h"
#include "../leiaute_densas.h"
#include "../modelos/propriedades_modelo.h"
#include "../topologia_wgp.h"

namespace megakernel::prefill_denso {

/** Epílogos da cadeia densa.
 * @llmdoc Os dois modos blocados alteram somente a posição em que o mesmo valor F32 é gravado. */
enum class ModoSaidaDensa : uint32_t { F32, HC_BAIXO, HC_CIMA, F32_GDN_BLOCADA, F32_QSA_BLOCADA };

/** Dados de um lançamento; todos os ponteiros referem-se a bancos distintos da GPU. */
struct ParametrosDensos {
    const int8_t* peso = nullptr;       ///< INT8 [N][K], uma linha a cada passo_linha_int8(K) bytes, alinhado a 16 B.
    const float* escala = nullptr;      ///< F32 [N], imutável durante a execução.
    const uint16_t* x = nullptr;        ///< BF16 [M][K], com alinhamento de 16 bytes.
    int m = 0, n = 0, k = 0;
    float* saidaF32 = nullptr;          ///< F32 [M][N] ou logits do HC baixo [M][4].
    uint16_t* saidaBF16 = nullptr;      ///< BF16: HC baixo [M][320] ou cima [M][2560].
    const uint16_t* normado = nullptr;  ///< HC cima: BF16, quatro ramos por token a cada PASSO_NORMADO elementos.
    float* parciais = nullptr;          ///< F32 [ladrilho][S][threads * FM * FN * 8].
    uint32_t* contadores = nullptr;     ///< Um por ladrilho M,N; o kernel anterior do mesmo stream já os zerou.
    int passoSaidaF32 = 0;              ///< Preenchido pelo lançador: Ntotal.
    int passoX = 0;                     ///< BF16 entre linhas de x fora do HC baixo; o lançador troca 0 por k (linhas seguidas).
    int passoSaidaBF16 = 0;             ///< HC cima: BF16 entre linhas da saída; o lançador troca 0 por OCULTO (linhas seguidas).
    int grupoM = 1;                     ///< Preenchido pelo lançador: linhas de ladrilho por grupo da grade (PlanoDenso::grupoM).
    bool linhasInvertidas = false;  ///< HC baixo/cima: linha de ladrilho percorrida do último token ao primeiro (HC baixo do HC_MoE e do HC_atencao)
    const uint8_t* pesoMXFP4 = nullptr;   ///< U8_MXFP4_DENSA em ladrilhos [K/32][16][16 B] a cada passo_ladrilho_mxfp4(K) bytes, alinhado a 16 B (nulo no INT8).
    const uint8_t* escalaE8M0 = nullptr;  ///< E8M0_DENSA ladrilhada N16×K32 [N/16][K/32][16 B], imutável durante a execução (nulo no INT8).
    const int8_t* pesoAB = nullptr;       ///< INT8 [linhasAB][K], com o passo de peso, para portas GDN b|a em modo sem_ab (nulo nos demais).
    const float* escalaAB = nullptr;      ///< F32 [linhasAB] das portas GDN b|a em modo sem_ab (nulo nos demais).
    int inicioAB = 0;                     ///< Primeira coluna de saída (GDN_LINHA_PORTAS) sobrescrita por pesoAB.
    int linhasAB = 0;                     ///< Quantidade de colunas (2 * GDN_CABECAS_V) sobrescritas por pesoAB.
    int deslocamentoColunaSaida = 0;      ///< Coluna inicial somada a `n` quando `mapaColunaSaida == 0` (0 = identidade).
    uint8_t mapaColunaSaida = 0;          ///< 0 = `deslocamentoColunaSaida + n`, 1 = `mapear_linha_qsa_int8_seletivo`, 2 = `mapear_linha_qsa_mxfp4_seletivo`.
    const int8_t* pesoGPUComplemento = nullptr;    ///< Cópia materializada de `peso` (`Int8-6b-Patch` -> `I8`) para a faixa complementar GPU da sessão E3 (`peso` preserva o banco residente conferido pela NPU).
    const int8_t* pesoABGPUComplemento = nullptr;  ///< Cópia materializada de `pesoAB` (`Int8-6b-Patch` -> `I8`) para a faixa complementar GPU da sessão E3.
    int linhasPuladasMXFP4 = 0;           ///< Linhas do banco MXFP4 antes de `pesoMXFP4`/`escalaE8M0` (múltiplo de 16). Quem desloca os ponteiros preenche: o banco `Delta-E8M0` só se lê a partir do começo.
};

/**
 * Completa os passos de linha que o chamador omitiu.
 * @param dados parâmetros do lançamento.
 * @return Os mesmos parâmetros, com passoX = k e passoSaidaBF16 = OCULTO onde vieram zero.
 * @throws std::invalid_argument Passo menor que a linha ou fora do alinhamento de 16 bytes de x.
 * @llmdoc Todo lançador público passa por aqui antes de deslocar x ou a saída. O HC baixo não usa nenhum dos dois.
 */
inline ParametrosDensos completar_passos_densa(ParametrosDensos dados) {
    if (dados.passoX == 0) dados.passoX = dados.k;
    if (dados.passoSaidaBF16 == 0) dados.passoSaidaBF16 = int(dimensoes_modelo::OCULTO);
    if (dados.passoX < dados.k || dados.passoX % 8 || dados.passoSaidaBF16 < int(dimensoes_modelo::OCULTO))
        throw std::invalid_argument("dense row stride shorter than the row or misaligned");
    return dados;
}

/** Plano sem ponteiros, consumível pelo orçamento do executor antes de reservar bancos. */
struct PlanoDenso {
    ModoSaidaDensa modo;
    int m, n, k;
    int linhasLadrilho, colunasLadrilho, passoK, fragmentosN, partesK, grupoM;
    uint32_t threads, ladrilhos, blocos;
    uint64_t bytesParciais, bytesContadores;
};

/**
 * Reconhece as projeções densas W8A16 dos bancos atuais de produção para o modelo compilado.
 *
 * @param n linhas de peso.
 * @param k colunas de peso.
 * @return Verdadeiro para GDN, QSA e PLE; HC tem validação própria por epílogo.
 * @throws Não lança.
 * @llmdoc Formas derivadas integralmente de dimensoes_modelo::* (compatível com Qwen3.8 e Qwen4),
 *   sem peso pré-transformado adicional.
 */
inline bool forma_densa_existente(int n, int k) {
    return ((n == int(dimensoes_modelo::GDN_LINHAS_ENTRADA) ||
             n == int(dimensoes_modelo::GDN_LINHAS_ENTRADA) - int(dimensoes_modelo::GDN_DIM_V) ||
             n == int(dimensoes_modelo::GDN_CANAIS_CONV) ||
             n == int(dimensoes_modelo::GDN_DIM_V) ||
             n == int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) ||
             n == int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) - int(dimensoes_modelo::GDN_DIM_V) ||
             (int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) > 2 * int(dimensoes_modelo::GDN_DIM_V) &&
              n == int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) - 2 * int(dimensoes_modelo::GDN_DIM_V)) ||
             (int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) > 2 * int(dimensoes_modelo::GDN_DIM_V) + 1024 &&
              n == int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) - 2 * int(dimensoes_modelo::GDN_DIM_V) - 1024) ||
             n == int(dimensoes_modelo::HC_LARGURA) ||
             n == propriedades_modelo::GDN_LINHAS_QK_INT8 ||
             n == propriedades_modelo::GDN_LINHAS_VZ_MXFP4 ||
             n == propriedades_modelo::GDN_LINHAS_VZ_MXFP4 - int(dimensoes_modelo::GDN_DIM_V) ||
             n == propriedades_modelo::QSA_LINHAS_INT8_SELETIVO ||
             n == propriedades_modelo::QSA_LINHAS_INT8_SELETIVO - int(dimensoes_modelo::ATENCAO_DIM) ||
             n == int(dimensoes_modelo::INDEXADOR_LINHAS) ||
             n == propriedades_modelo::QSA_LINHAS_MXFP4_SELETIVO ||
             n == propriedades_modelo::QSA_LINHAS_MXFP4_SELETIVO - int(dimensoes_modelo::ATENCAO_DIM)) &&
            k == int(dimensoes_modelo::OCULTO)) ||
           (n == int(dimensoes_modelo::OCULTO) &&
            (k == int(dimensoes_modelo::SAIDA_MISTURADOR) ||
             k == int(dimensoes_modelo::GDN_DIM_V) ||
             k == int(dimensoes_modelo::ATENCAO_DIM) ||
             k == int(dimensoes_modelo::OCULTO))) ||
           (int(dimensoes_modelo::OCULTO) > 1024 && n == int(dimensoes_modelo::OCULTO) - 1024 &&
            (k == int(dimensoes_modelo::SAIDA_MISTURADOR) ||
             k == int(dimensoes_modelo::GDN_DIM_V) ||
             k == int(dimensoes_modelo::ATENCAO_DIM))) ||
           (int(dimensoes_modelo::OCULTO) > 2048 && n == int(dimensoes_modelo::OCULTO) - 2048 &&
            (k == int(dimensoes_modelo::SAIDA_MISTURADOR) ||
             k == int(dimensoes_modelo::GDN_DIM_V) ||
             k == int(dimensoes_modelo::ATENCAO_DIM)));
}

/**
 * Informa se m é elegível às projeções blocadas e ao ladrilho N256.
 * @param m tokens do bloco.
 * @return Verdadeiro para m == 2048 e para todo m >= 256 múltiplo de 256.
 * @throws Não lança.
 * @llmdoc Admite projecaoGDNBlocada, projecaoQSABlocada e saidaQSAN256. Todos os ladrilhos envolvidos têm
 *   altura BM = 128, logo todo m múltiplo de 256 fecha em número inteiro par de linhas de ladrilho sem cauda
 *   parcial, preservando δ = 0.
 */
constexpr bool bloco_m_elegivel_mod256(int m) {
    return m == 2048 || (m >= 256 && (m % 256 == 0));
}

/** Linhas de ladrilho de 128 tokens percorridas por coluna de peso antes da próxima coluna.
 * @llmdoc Com 80 CTAs residentes (quatro por WGP), oito linhas dão dez colunas de peso
 *   por rodada: cada fatia de peso é dividida por oito CTAs e cada fatia de ativação
 *   por dez no L2. Faltas no L2 por camada do in_proj GDN M2048 [E]: ativação
 *   1,35 GB*8/80 + peso 42 MB*16/8 = 219 MB (16 linhas: 312 MB; ordem natural: ~690 MB,
 *   675 MB de peso vindo da DRAM). O grupo de ativação ocupa 8*128*K*2 bytes (5,2 MB
 *   com K2560) e fica no MALL de 32 MB enquanto as colunas passam. */
constexpr int GRUPO_M_DENSO = 8;

/** Bytes de peso INT8 a partir dos quais a grade agrupa linhas de M por coluna de N com MALL de 32 MiB (`gfx1151`).
 * @llmdoc Abaixo disso no `gfx1151` (out_proj 15,7 MB, densa 2560x2560 6,5 MB) o peso inteiro
 *   permanece no MALL entre linhas de M e a ordem natural relê a ativação menos vezes. */
constexpr uint64_t LIMIAR_PESO_GRUPO_M_DENSO = 20ull << 20;

/** Bytes de peso INT8 a partir dos quais a grade agrupa linhas de M por coluna de N sem MALL de 32 MiB (`gfx1150`/`gfx1152`).
 * @llmdoc Sem Infinity Cache de 32 MiB (L2 de 2..4 MiB em Strix Point / Krackan Point), qualquer projeção acima de
 *   1 MiB (inclusive out_proj e o_proj) transborda o L2 entre linhas de M e ganha com `GRUPO_M_DENSO = 8`. */
constexpr uint64_t LIMIAR_PESO_GRUPO_M_SEM_MALL_DENSO = 1ull << 20;

/**
 * Retorna o limiar efetivo de bytes de peso INT8 acima do qual `planejar_densa` ativa `grupoM = GRUPO_M_DENSO`.
 *
 * @return uint64_t `20 MiB` quando `tem_mall_32mb_atual()` é verdadeiro; `1 MiB` caso contrário
 * @throws std::runtime_error quando a consulta de propriedades HIP falha no host
 * @llmdoc Adapta o agrupamento de grade L2/MALL em tempo de execução para toda a família RDNA 3.5.
 */
inline uint64_t limiar_peso_grupo_m_denso() {
    return megakernel::topologia_wgp::tem_mall_32mb_atual()
        ? LIMIAR_PESO_GRUPO_M_DENSO
        : LIMIAR_PESO_GRUPO_M_SEM_MALL_DENSO;
}

/** Maior bloco atendido pelos ladrilhos de poucos tokens, com uma linha de ladrilhos só.
 * @llmdoc Nesses blocos o tempo é o de ler o peso uma vez. O ladrilho de 128 tokens gasta LDS e ondas com linhas que
 *   não existem, e as CTAs não cabem todas de uma vez na placa. */
constexpr int LINHAS_POUCOS_TOKENS = 96;

/** Maior bloco atendido pelos ladrilhos de uma onda de tokens (HC cima e saídas de passo K64). */
constexpr int LINHAS_UMA_ONDA = 32;

/** Linhas de peso acima das quais, até LINHAS_POUCOS_TOKENS tokens, o ladrilho 96x64 troca o 96x128.
 * @llmdoc Cabem 80 CTAs de 28 KiB de LDS (96x128x32) nos 20 WGPs: acima de 80 ladrilhos sobra uma segunda rodada quase
 *   vazia, e o 96x64, de 20 KiB, sai mais rápido (entrada GDN). Abaixo, o 96x128 lê a ativação metade das vezes. */
constexpr int LIMIAR_COLUNAS_POUCOS_TOKENS = 80 * 128;

/** Fragmentos de 16 linhas de peso do HC baixo que existem de fato (N arredondado a 16). */
inline constexpr int FRAGMENTOS_HC_BAIXO = (int(dimensoes_modelo::HC_LINHAS_BAIXO) + 15) / 16;

/**
 * Diz se o HC baixo do modelo compilado usa os ladrilhos próprios de gemm_hc_baixo.h.
 * @return verdadeiro com 17 fragmentos de peso (260 linhas), a forma que aqueles ladrilhos repartem.
 * @throws Não lança.
 * @llmdoc Fonte única da condição do plano e do lançador; os outros modelos seguem em gemm_denso_blocos.
 */
constexpr bool HC_baixo_proprio() { return FRAGMENTOS_HC_BAIXO == 17; }

/**
 * Escolhe as linhas de token do ladrilho do HC baixo para um bloco.
 * @param m tokens do bloco.
 * @return No `gfx1151` e, em qualquer placa, no modelo com ladrilhos próprios: `128` quando `m >= 128`, `64` de `97` a
 *   `127`, `LINHAS_POUCOS_TOKENS` até `96`. Nos outros modelos fora do `gfx1151` (`gfx1150`/`gfx1152`, `1024`
 *   VGPRs/SIMD): `64` para `m > LINHAS_POUCOS_TOKENS` e `LINHAS_POUCOS_TOKENS` até `96`.
 * @throws std::runtime_error se a consulta de topologia HIP falhar no host.
 * @llmdoc O ladrilho `128x336` (`896` threads = `28` ondas = `7` ondas/SIMD) exige o arquivo de `1536` VGPRs/SIMD do
 *   `gfx1151`; em `gfx1150`/`gfx1152` (`1024` VGPRs/SIMD), `m > 96` usa `64xCOLUNAS` (`14` ondas/CTA, `0` spill e
 *   mesma soma `p0+...+p7`, `δ = 0`). Os ladrilhos próprios (`HC_baixo_proprio`) cabem nas três placas, e
 *   `forma_HC_baixo` lança `PARTES_128` em todo `m >= 128` fora do `gfx1151`: o plano segue essa altura, porque é ele
 *   que dimensiona os parciais. No device usa `#if defined(__gfx1151__)` e no host consulta o ISA físico
 *   `obter_topologia_dispositivo_atual().eh_gfx1151` (pois `__gfx1151__` não é definida na passada de host do HIP).
 */
inline int linhas_ladrilho_HC_baixo(int m) {
    if constexpr (HC_baixo_proprio()) return m >= 128 ? 128 : m > LINHAS_POUCOS_TOKENS ? 64 : LINHAS_POUCOS_TOKENS;
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx1151__)
    return m >= 128 ? 128 : m > LINHAS_POUCOS_TOKENS ? 64 : LINHAS_POUCOS_TOKENS;
#else
    return m > LINHAS_POUCOS_TOKENS ? 64 : LINHAS_POUCOS_TOKENS;
#endif
#else
    if (!megakernel::topologia_wgp::obter_topologia_dispositivo_atual().eh_gfx1151) {
        return m > LINHAS_POUCOS_TOKENS ? 64 : LINHAS_POUCOS_TOKENS;
    }
    return m >= 128 ? 128 : m > LINHAS_POUCOS_TOKENS ? 64 : LINHAS_POUCOS_TOKENS;
#endif
}

/**
 * Escolhe as linhas de peso do ladrilho do HC baixo para um bloco.
 * @param m tokens do bloco.
 * @return uma onda (48) até LINHAS_POUCOS_TOKENS tokens; senão todas as linhas do HC baixo, em múltiplo de 48.
 * @throws Não lança.
 */
constexpr int colunas_ladrilho_HC_baixo(int m) {
    return m <= LINHAS_POUCOS_TOKENS ? 48 : ((int(dimensoes_modelo::HC_LINHAS_BAIXO) + 47) / 48) * 48;
}

/** Contadores reservados ao HC baixo em qualquer bloco.
 * @llmdoc Cobre as três divisões do lançador: um por ladrilho; no M2048, 15 da parte principal e 2 da última linha em
 *   64x336; e, com K inteiro por CTA, um por fragmento de 16 tokens da sobra de 20 (gemm_hc_baixo.h). */
constexpr uint32_t CONTADORES_HC_BAIXO = 20;

/**
 * Planeja um GEMM de bloco, inclusive seus bancos temporários exatos.
 *
 * @param modo epílogo requerido pelo consumidor.
 * @param m tokens do bloco, de 1 a 32768.
 * @param n linhas de peso.
 * @param k dimensão reduzida.
 * @return Plano para as variantes instanciadas em lancador_denso.h.
 * @throws std::invalid_argument Forma, epílogo ou quantidade de tokens inválidos.
 * @llmdoc HC baixo conserva S8/U4 da primitiva de produção, com o ladrilho de tokens de
 *   linhas_ladrilho_HC_baixo e colunas_ladrilho_HC_baixo (128x336 com m >= 128, 64x336 de 97 a 127, 96x48 até 96) e a
 *   mesma ordem FP32 por elemento (p0+...+p7). HC cima usa quarteto na lane, 128x128x32, S1 e grupoM1.
 *   F32 usa K32, exceto K=6144 (out_proj GDN e o_proj QSA), que usa K64: o
 *   K32 desses dois rodou 3,2–3,8 ms por camada contra 2,4–3,0 ms com K64 no RGP do
 *   prefill (capturas 611 × 599), apesar das oito ondas por SIMD. A cadeia de WMMA de
 *   cada acumulador percorre K de 16 em 16 na mesma ordem com qualquer passo, então
 *   os bits publicados são os mesmos nos dois passos.
 *   Peso acima de LIMIAR_PESO_GRUPO_M_DENSO (in_proj GDN 42 MB, QSA 35,7 MB, chave
 *   PLE 26,2 MB) recebe grupoM8: as CTAs residentes dividem poucas colunas de peso
 *   e o peso sai da DRAM uma vez por grupo de oito linhas, em vez de uma vez por linha de M.
 *   Não há seleção adaptativa por tempo nem inferência de ganho pelo planejamento.
 *   No HC baixo M2048 o ladrilho 128x336 dá 896 threads, 16 ladrilhos e 128 blocos;
 *   bytesParciais sai da mesma fórmula abaixo e bytesContadores reserva pelo menos CONTADORES_HC_BAIXO contadores.
 */
inline PlanoDenso planejar_densa(ModoSaidaDensa modo, int m, int n, int k) {
    if (m < 1 || m > 32768) throw std::invalid_argument("dense block outside 1..32768 tokens");
    PlanoDenso p{modo, m, n, k, 128, 128, 32, 4, 1, 1, 0, 0, 0, 0, 0};
    switch (modo) {
    case ModoSaidaDensa::F32:
        if (!forma_densa_existente(n, k)) throw std::invalid_argument("dense shape without production contract");
        if (k == int(dimensoes_modelo::SAIDA_MISTURADOR) || k == int(dimensoes_modelo::GDN_DIM_V) ||
            k == int(dimensoes_modelo::ATENCAO_DIM)) p.passoK = 64;
        if (uint64_t(n) * uint64_t(k) > limiar_peso_grupo_m_denso()) p.grupoM = GRUPO_M_DENSO;
        break;
    case ModoSaidaDensa::HC_BAIXO:
        if ((n != int(dimensoes_modelo::HC_LINHAS_BAIXO) && n != int(dimensoes_modelo::HC_POSTO)) ||
            k != int(dimensoes_modelo::HC_LARGURA))
            throw std::invalid_argument("HC down requires N = HC_LINHAS_BAIXO or HC_POSTO and K = HC_LARGURA");
        p.linhasLadrilho = linhas_ladrilho_HC_baixo(m);
        p.colunasLadrilho = colunas_ladrilho_HC_baixo(m);
        p.fragmentosN = 3;
        p.partesK = 8;
        break;
    case ModoSaidaDensa::HC_CIMA:
        if (n != int(dimensoes_modelo::HC_LARGURA) || k != int(dimensoes_modelo::HC_POSTO))
            throw std::invalid_argument("HC up requires N = HC_LARGURA and K = HC_POSTO");
        break;
    default: throw std::invalid_argument("unknown dense epilogue");
    }
    const uint64_t linhas = uint64_t((m + p.linhasLadrilho - 1) / p.linhasLadrilho);
    const uint64_t colunas = uint64_t((n + p.colunasLadrilho - 1) / p.colunasLadrilho);
    p.threads = uint32_t(32 * (p.linhasLadrilho / 32) * (p.colunasLadrilho / (16 * p.fragmentosN)));
    p.ladrilhos = uint32_t(linhas * colunas);
    p.blocos = p.ladrilhos * uint32_t(p.partesK);
    if (p.partesK > 1) {
        const uint64_t valoresPorThread = uint64_t(2 * p.fragmentosN * 8);
        p.bytesParciais = uint64_t(p.ladrilhos) * uint64_t(p.partesK) * p.threads * valoresPorThread * sizeof(float);
        p.bytesContadores = uint64_t(p.ladrilhos > CONTADORES_HC_BAIXO ? p.ladrilhos : CONTADORES_HC_BAIXO) * sizeof(uint32_t);
    }
    return p;
}

/** Tokens do ladrilho da cauda separada do lançamento principal de 128 tokens.
 * @llmdoc Metade do ladrilho de 128: o resto M1856 = 14*128 + 64 enche exatamente uma linha. */
constexpr int LINHAS_CAUDA_DENSA = 64;

/**
 * Decide quantos tokens o lançamento principal de 128 tokens cobre quando a cauda é separada.
 * @param modo epílogo pedido ao lançador, inclusive as representações blocadas.
 * @param m tokens do bloco.
 * @return m quando a cauda fica no lançamento único; senão o maior múltiplo de 128 abaixo de m.
 * @throws Não lança.
 * @llmdoc Só separa em F32, HC cima e nas blocadas GDN/QSA,
 *   com pelo menos uma linha completa e resto de 1 a 64 tokens. O HC baixo usa ladrilho de 128 em m >= 128 (com a
 *   última linha 64x336 no M2048) e de 64 abaixo disso.
 *   O principal termina num múltiplo de 128, portanto de 16: nenhum grupo de 16 tokens das
 *   bijeções blocadas atravessa a fronteira, e as guardas da cauda valem sobre os mesmos grupos.
 */
inline int linhas_principais_cauda_densa(ModoSaidaDensa modo, int m) {
    const bool modoAdmitido = modo == ModoSaidaDensa::F32 || modo == ModoSaidaDensa::HC_CIMA ||
        modo == ModoSaidaDensa::F32_GDN_BLOCADA || modo == ModoSaidaDensa::F32_QSA_BLOCADA;
    const int resto = m % 128;
    if (modoAdmitido && m > 128 && resto >= 1 && resto <= LINHAS_CAUDA_DENSA) return m - resto;
    return m;
}

/**
 * Confere uma faixa de linhas da entrada GDN blocada e diz quantas dela vão ao ladrilho de 128 tokens.
 * @param linhasBloco linhas do bloco inteiro (m da entrada GDN), de 256 a 2048.
 * @param inicioM primeira linha da faixa, múltipla de 128.
 * @param quantidadeM linhas da faixa, pelo menos 128; múltipla de 128, salvo se a faixa termina no fim do bloco.
 * @return linhas da faixa cobertas pelo lançamento principal; o resto (1 a 64 linhas) vai à cauda 64x128.
 * @throws std::invalid_argument bloco ou faixa fora desse contrato.
 * @llmdoc Mesma regra de lancar_densa sobre o bloco inteiro (linhas_principais_cauda_densa no modo F32_GDN_BLOCADA),
 *   aplicada à faixa. Como inicioM é múltiplo de 128, a faixa tem o mesmo resto módulo 128 que o bloco quando termina
 *   no fim dele, e com quantidadeM >= 128 o principal da faixa termina na mesma linha global que o da rota inteira:
 *   cada linha cai no mesmo ladrilho (mesma instância, mesmas fronteiras de 128 e de 16 da bijeção blocada).
 *   Os executores (executor_prefill.h e executor_prefill_M8B.h) dividem a entrada GDN blocada em
 *   qualquer bloco do recorte dos extremos fundidos (m >= 256, como a cauda M = 1841 do 8k), com a primeira metade de
 *   metade_sobreposicao_saida_gdn(m) linhas (896 no M1841, não m/2), e lancar_densa_entrada_GDN_linhas aceita a
 *   última faixa do bloco com quantidade não múltipla de 128, lançando a cauda de 1 a 64 linhas no ladrilho 64x128 da
 *   rota inteira, sem barreira.
 */
inline int linhas_principais_entrada_GDN_faixa(int linhasBloco, int inicioM, int quantidadeM) {
    const bool terminaNoFim = inicioM >= 0 && quantidadeM >= 0 && inicioM + quantidadeM == linhasBloco;
    if (linhasBloco < 256 || linhasBloco > 2048 || inicioM < 0 || quantidadeM < 128 || inicioM % 128 ||
        (quantidadeM % 128 && !terminaNoFim) || inicioM > linhasBloco - quantidadeM)
        throw std::invalid_argument("GDN input row range outside the contract");
    return linhas_principais_cauda_densa(ModoSaidaDensa::F32_GDN_BLOCADA, quantidadeM);
}

/**
 * Planeja o lançamento da cauda com ladrilho de 64 tokens e as demais dimensões do principal.
 * @param modo epílogo de contrato (F32 para as blocadas), validado por planejar_densa.
 * @param linhas tokens da cauda, de 1 a 64.
 * @param n linhas de peso.
 * @param k dimensão reduzida.
 * @return Plano com ladrilho 64x128, quatro ondas, grupoM1 e uma linha de ladrilhos.
 * @throws std::invalid_argument Forma sem contrato ou cauda fora de 1..64 tokens.
 * @llmdoc Conserva passoK, fragmentosN, partesK e as escalas do principal; não pede scratch.
 */
inline PlanoDenso planejar_cauda_densa(ModoSaidaDensa modo, int linhas, int n, int k) {
    if (linhas < 1 || linhas > LINHAS_CAUDA_DENSA) throw std::invalid_argument("dense tail outside 1..64 tokens");
    PlanoDenso p = planejar_densa(modo, linhas, n, k);
    if (p.partesK != 1 || p.colunasLadrilho != 128 || p.fragmentosN != 4)
        throw std::invalid_argument("dense tail only replaces 128x128 S1 tiles");
    p.linhasLadrilho = LINHAS_CAUDA_DENSA;
    p.grupoM = 1;
    p.threads = uint32_t(32 * (p.linhasLadrilho / 32) * (p.colunasLadrilho / (16 * p.fragmentosN)));
    p.ladrilhos = uint32_t((n + p.colunasLadrilho - 1) / p.colunasLadrilho);
    p.blocos = p.ladrilhos;
    return p;
}

/** Constante de referência de vagas 128x256x64 no Strix Halo completo (20 WGPs × 2 grupos de 64 KiB LDS), mantida
 * para o escalonamento de prioridade `BLOCOS_DEFASADOS` no device (`gemm_denso.h`). */
constexpr int VAGAS_N256_DENSO = 40;

/**
 * Retorna a quantidade real de grupos `128x256x64` co-residentes (`2` por WGP ativo do dispositivo HIP).
 *
 * @return int `2 * wgps_dispositivo_atual()` (ex.: `40` em `20` WGPs, `32` em `16` WGPs, `16` em `8` WGPs, `4` em `2` WGPs)
 * @throws std::runtime_error quando a consulta de topologia HIP falha no host
 * @llmdoc Escala as rodadas cheias de `dividir_saida_densa` para evitar caudas ociosas em GPUs com `< 20` WGPs.
 */
inline int vagas_n256_denso() {
    return 2 * int(megakernel::topologia_wgp::wgps_dispositivo_atual());
}

/** Tokens de uma saída densa que vão a cada ladrilho, nesta ordem a partir do primeiro token.
 * @llmdoc `grandes` e `medias` são múltiplos de 128, salvo a peça que termina no fim do bloco. As peças cobrem o bloco
 *   sem sobreposição, então cada elemento tem um só escritor. */
struct DivisaoSaidaDensa {
    int grandes = 0;  ///< 128x256 com passo K64.
    int medias = 0;   ///< 128x128 com passo K64.
    int finas = 0;    ///< 64x128, com passo K64 ou K32.
    bool finasK32 = false;  ///< Passo K32 nas finas: cinco grupos por WGP em vez de dois.
};

/**
 * Divide uma saída densa de K grande em rodadas cheias de 128x256 e uma sobra em ladrilhos menores.
 * @param m tokens do lançamento, pelo menos 128.
 * @param n canais da saída.
 * @param mxfp4 verdadeiro quando o peso é MXFP4.
 * @return tokens de cada peça; a soma é m.
 * @throws std::runtime_error se a consulta de topologia HIP falhar no host.
 * @llmdoc Dimensiona cada rodada cheia por `vagas = vagas_n256_denso()` (`2 * wgps_dispositivo_atual()`). Com `20` WGPs
 *   (`vagas = 40`) preserva exatamente `5` linhas em `2048` canais, `4` linhas em `2560` canais, o corte `91..100`
 *   grupos finos `K32` do MXFP4 (`5 * wgps`) e o corte `<= 120` grupos finos (`3 * vagas`); em `< 20` WGPs escala
 *   proporcionalmente aos WGPs ativos. A cadeia de WMMA em K de cada elemento é idêntica em todos os ladrilhos (`δ = 0`).
 */
inline DivisaoSaidaDensa dividir_saida_densa(int m, int n, bool mxfp4) {
    const int vagas = vagas_n256_denso();
    const int wgps = vagas / 2;
    const int colunas = (n + 255) / 256;
    const int tokensRodada = vagas % colunas ? m : (vagas / colunas) * 128;
    const int cheias = (tokensRodada > 0) ? (m / tokensRodada * tokensRodada) : 0;
    const int sobra = m - cheias, meias = (sobra + 63) / 64;
    const int gruposFinos = meias * 2 * colunas;
    const int tetoFinosK32 = 5 * wgps;
    if (mxfp4 && tetoFinosK32 > 10 && gruposFinos > tetoFinosK32 - 10 && gruposFinos <= tetoFinosK32)
        return {cheias, 0, sobra, true};
    if (meias <= 2) return {cheias, 0, sobra, false};
    if (gruposFinos <= 3 * vagas) {
        const int linhas = (meias < 4 ? 1 : 2) * 128, medias = sobra < linhas ? sobra : linhas;
        return {cheias, medias, sobra - medias, false};
    }
    const int largas = meias % 2 ? meias / 2 * 128 : sobra;
    return {cheias + largas, 0, sobra - largas, false};
}

/**
 * Confere presença, alinhamento e capacidades dos bancos de um lançamento.
 *
 * @param dados parâmetros a lançar (INT8 por canal ou MXFP4 denso com escala E8M0).
 * @param modo epílogo contratado.
 * @param capacidadeParciais bytes reservados para dados.parciais.
 * @param capacidadeContadores bytes reservados para dados.contadores.
 * @return Plano validado, sem ler memória apontada pelos bancos.
 * @throws std::invalid_argument Ponteiro, alinhamento, forma MXFP4 ou capacidade inválidos.
 * @llmdoc O executor valida a extensão dos demais bancos no seu próprio manifesto;
 *   esta fronteira impede scratch insuficiente e bancos obrigatórios ausentes.
 *   Quando dados.pesoMXFP4 não é nulo, exige escalaE8M0 não nula, alinhamento de 16 B em pesoMXFP4 e x,
 *   n múltiplo de 16, k múltiplo de 32, S == 1 e modo F32 (incluindo F32_GDN_BLOCADA validado sob o contrato F32);
 *   quando dados.pesoAB também está presente, exige inicioAB > 0 múltiplo de 16, linhasAB > 0,
 *   inicioAB + linhasAB == n e k múltiplo de 256.
 */
inline PlanoDenso validar_densa(const ParametrosDensos& dados, ModoSaidaDensa modo,
                               uint64_t capacidadeParciais, uint64_t capacidadeContadores) {
    const PlanoDenso p = planejar_densa(modo, dados.m, dados.n, dados.k);
    if (dados.pesoMXFP4 && dados.peso) {
        if (!dados.escala || !dados.escalaE8M0 || !dados.x ||
            ((reinterpret_cast<uintptr_t>(dados.peso) | reinterpret_cast<uintptr_t>(dados.pesoMXFP4) |
              reinterpret_cast<uintptr_t>(dados.x)) & 15u) ||
            (reinterpret_cast<uintptr_t>(dados.escala) & 3u) ||
            (dados.n % 16 != 0) || (dados.k % 32 != 0) || p.partesK != 1 ||
            (modo != ModoSaidaDensa::F32 && modo != ModoSaidaDensa::F32_GDN_BLOCADA))
            throw std::invalid_argument("selective MXFP4 dense input missing, misaligned or outside the S1/F32/N16 contract");
        if (dados.pesoAB) {
            if (!dados.escalaAB || (reinterpret_cast<uintptr_t>(dados.pesoAB) & 15u) ||
                (reinterpret_cast<uintptr_t>(dados.escalaAB) & 3u) || dados.linhasAB <= 0 ||
                dados.inicioAB <= 0 || (dados.inicioAB % 16 != 0) ||
                dados.inicioAB + dados.linhasAB != dados.n || (dados.k % 256 != 0))
                throw std::invalid_argument("invalid INT8 tail of b/a gates in the selective MXFP4 launch");
        } else if (dados.escalaAB) {
            throw std::invalid_argument("escalaAB without pesoAB in the selective MXFP4 launch");
        }
    } else if (dados.pesoMXFP4) {
        if (!dados.escalaE8M0 || !dados.x ||
            ((reinterpret_cast<uintptr_t>(dados.pesoMXFP4) | reinterpret_cast<uintptr_t>(dados.x)) & 15u) ||
            (dados.n % 16 != 0) || (dados.k % 32 != 0) || p.partesK != 1 ||
            (modo != ModoSaidaDensa::F32 && modo != ModoSaidaDensa::F32_GDN_BLOCADA))
            throw std::invalid_argument("MXFP4 dense input missing, misaligned or outside the S1/F32/N16 contract");
        if (dados.pesoAB) {
            if (!dados.escalaAB || (reinterpret_cast<uintptr_t>(dados.pesoAB) & 15u) ||
                (reinterpret_cast<uintptr_t>(dados.escalaAB) & 3u) || dados.linhasAB <= 0 ||
                dados.inicioAB <= 0 || (dados.inicioAB % 16 != 0) ||
                dados.inicioAB + dados.linhasAB != dados.n || (dados.k % 256 != 0))
                throw std::invalid_argument("invalid INT8 tail of b/a gates in the MXFP4 launch");
        } else if (dados.escalaAB) {
            throw std::invalid_argument("escalaAB without pesoAB in the MXFP4 launch");
        }
    } else {
        if (dados.escalaE8M0 || dados.pesoAB || dados.escalaAB || !dados.peso || !dados.escala || !dados.x ||
            ((reinterpret_cast<uintptr_t>(dados.peso) | reinterpret_cast<uintptr_t>(dados.x)) & 15u) ||
            (reinterpret_cast<uintptr_t>(dados.escala) & 3u))
            throw std::invalid_argument("dense input missing or misaligned");
    }
    if ((modo == ModoSaidaDensa::F32 || (modo == ModoSaidaDensa::HC_BAIXO && dados.n == int(dimensoes_modelo::HC_LINHAS_BAIXO))) &&
        (!dados.saidaF32 || (reinterpret_cast<uintptr_t>(dados.saidaF32) & 3u)))
        throw std::invalid_argument("dense F32 output missing or misaligned");
    if (modo != ModoSaidaDensa::F32 &&
        (!dados.saidaBF16 || (reinterpret_cast<uintptr_t>(dados.saidaBF16) & 1u)))
        throw std::invalid_argument("dense BF16 output missing or misaligned");
    if (modo == ModoSaidaDensa::HC_CIMA &&
        (!dados.normado || (reinterpret_cast<uintptr_t>(dados.normado) & 1u)))
        throw std::invalid_argument("HC up normed missing or misaligned");
    if (p.bytesParciais && (!dados.parciais || (reinterpret_cast<uintptr_t>(dados.parciais) & 15u) ||
        capacidadeParciais < p.bytesParciais || !dados.contadores ||
        (reinterpret_cast<uintptr_t>(dados.contadores) & 3u) || capacidadeContadores < p.bytesContadores))
        throw std::invalid_argument("dense temporary area missing, misaligned or insufficient");
    return p;
}

/** Cabeça do prompt: trabalho M1, independentemente da quantidade de tokens do bloco. */
struct PlanoCabecaPrompt {
    int tokens;
    uint32_t blocos;
    uint64_t bytesParciais, bytesContador, bytesSaida;
};

/**
 * Dimensiona a cabeça somente da última posição válida de um prompt.
 * @param tokens tokens do bloco, de 1 a 32768.
 * @param blocos blocos escolhidos pelo chamador para o GEMV de vocabulário.
 * @return Trabalho de argmax M1: oito bytes por bloco e um contador de quatro bytes.
 * @throws std::invalid_argument Quantidade de tokens ou de blocos inválida.
 * @llmdoc O núcleo existente usa K2560 e V248320; não reserva logits M*V nem
 *   multiplica a cabeça pelo número de posições do prefill.
 */
inline PlanoCabecaPrompt planejar_cabeca_prompt(int tokens, uint32_t blocos) {
    if (tokens < 1 || tokens > 32768 || blocos < 1 || blocos > 4096)
        throw std::invalid_argument("invalid shape of the prompt final head");
    return PlanoCabecaPrompt{tokens, blocos, uint64_t(blocos) * 8, 4, 8};
}

}  // namespace megakernel::prefill_denso
