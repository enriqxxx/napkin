/**
 * MOTOR-RESIDENTE (opção 1 da motor-residente-r1): processo residente dono dos pesos na GPU, que troca o motor
 * (mk395_motor.dll) entre capturas SEMRGP sem recarregar os 71,7 GB.
 *
 * Responsabilidades:
 * - carregar os pesos uma vez com o plano e o carregador de produção (leiaute_pesos.h, carregador_pesos.h r77) sobre o
 *   Pool Host Unificado (`pool_host_unificado.h`, `UMA = 2 GB` + `90%` WDDM `Seg 3` no Windows e `90%` GTT no Linux),
 *   zeragem e carga dos arquivos de pesos (sem módulo HSACO externo: todos os kernels residem na biblioteca compartilhada do motor);
 * - atender o canal de controle (pipe nomeado \\.\pipe\<controle>, uma linha JSON por pedido e por resposta):
 *   `estado`, `motor` (uma troca) e `encerrar`;
 * - em cada troca: memória antes, pipes nomeados da entrada e da saída do protocolo e o arquivo de stderr da captura
 *   como descritores padrão do motor, o ciclo da DLL (rodar_motor_dll de troca_win32.h) e memória depois;
 * - recusar toda troca seguinte depois de um erro real (motor com código ≠ 0, falha do ciclo da DLL, DLL que não
 *   descarrega, erro HIP): o residente fica "contaminado" e só aceita `encerrar`;
 * - com manter_vivo=1, preservar os bancos entre sessões normais de controle, aceitando somente um cliente
 *   por vez no mesmo pipe. Fechar uma sessão não limpa contaminação nem equivale a encerrar o processo.
 *
 * Uso: residente_pesos.exe controle=<nome do pipe> pesos=<dir> [cabecalhos=<dir>] [config=<config.json>]
 *                          [contexto=32768] [lote=1] [m=4] [manter_vivo=0|1] [gdn_mxfp4=0|3|6] [mxfp4_delta_e8m0=0|1|nao|sim]
 *
 * @package megakernel.host_win
 * @llmdoc Compilado por `napkin build`, do mesmo commit e com o mesmo SDK da DLL do motor. O residente prende a DLL obrigatória de
 *   DLL_PRESAS (o hiprtc do SDK da compilação, NOME_DLL_HIPRTC; LoadLibrary sem FreeLibrary) para não ser descarregada
 *   e recarregada a cada troca, e no Windows exige e prende obrigatoriamente `xrt_coreutil.dll` (NPU obrigatória no
 *   Windows, sem fallback para GPU pura); o amdhip64 já é importado pelo próprio residente.
 *   O contexto e os BOs da NPU são do motor e morrem com ele.
 *   Pesos: só os bancos de classe peso (o serve não aloca outros). Estado, KV, nível quente do Engram, arenas,
 *   streams, eventos, grafos e módulos são do motor e nascem e morrem em cada troca. O residente nunca escreve nem lê
 *   os bancos depois da carga. Saída: linhas chave=valor no stdout (o chamador grava em residente.log).
 */
#if defined(_WIN32)
#include "troca_win32.h"
#include "memoria_processo.h"
#else
#include "troca_posix.h"
#include "memoria_processo_posix.h"
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#endif
#include <hip/hip_runtime.h>
#include <hip/hip_version.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>
#include "pesos_residentes.h"
#include "pool_host_unificado.h"
#include "../native/gfx1151/mxfp4_delta_e8m0.h"
#if defined(MK395_MODELO_MISTRAL5_NANO)
#include "interface_mistral5_abi.h"
#elif defined(MK395_MODELO_MUSE_GLIMMER_1_5)
#include "interface_glimmer15_abi.h"
#include "carregador_pesos_glimmer15.h"
#else
#define MK395_INCLUIR_COMPRESSOR_BITPACK_INT8 1
#define MK395_INCLUIR_COMPRESSOR_INT8_6B_PATCH 1
#include "../native/gfx1151/bitpack_int8_lossless.h"
#include "../native/gfx1151/int8_6b_patch_lossless.h"
#endif

using namespace megakernel::host_win;

namespace {

/** Prazo para o cliente abrir os dois pipes/sockets da troca depois da resposta `conectar`. */
constexpr uint32_t PRAZO_CONEXAO_MS=60000;
#if defined(_WIN32)
static_assert(HIP_VERSION_MAJOR>=0 && HIP_VERSION_MAJOR<100 && HIP_VERSION_MINOR>=0 && HIP_VERSION_MINOR<100,
              "the hiprtc DLL name uses two digits for the HIP major version and two for the minor");
/** Nome da DLL do hiprtc do SDK com que se compila: hiprtc + versão maior e menor do HIP com dois dígitos cada
 *  (hip/hip_version.h; HIP 7.16 do ROCm 10.1.0 dá hiprtc0716.dll, HIP 7.17 do 10.2.0 dá hiprtc0717.dll). É o mesmo
 *  nome que o hiprtc.lib desse SDK grava na tabela de importações da mk395_motor.dll. */
constexpr wchar_t NOME_DLL_HIPRTC[]={L'h',L'i',L'p',L'r',L't',L'c',
                                     static_cast<wchar_t>(L'0'+HIP_VERSION_MAJOR/10),
                                     static_cast<wchar_t>(L'0'+HIP_VERSION_MAJOR%10),
                                     static_cast<wchar_t>(L'0'+HIP_VERSION_MINOR/10),
                                     static_cast<wchar_t>(L'0'+HIP_VERSION_MINOR%10),
                                     L'.',L'd',L'l',L'l',L'\0'};
/** DLLs obrigatórias importadas pelo motor e não pelo residente, presas no processo para não serem descarregadas e
 *  recarregadas a cada troca. O hiprtc preso é o do SDK desta compilação. Nada no residente nem na troca confere que
 *  o motor importa esse mesmo hiprtc: o motor o importa estaticamente, então, se o nome que ele importa não puder ser
 *  achado na busca de DLLs, a carga dele falha no próprio carregador do Windows (LoadLibraryExW de troca_win32.h);
 *  se um hiprtc de outra versão estiver acessível, ele carrega ao lado do preso. A garantia de que os dois batem vem
 *  de compilar residente e motor pela receita com o mesmo SDK. */
constexpr const wchar_t* DLL_PRESAS[]={NOME_DLL_HIPRTC};
/** DLL do runtime XRT da NPU no Windows: obrigatória e presa no processo em todos os modelos suportados no Windows
 *  (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next` e `Mistral 5 Nano`; a subida falha alto com `falha_win32` se
 *  `xrt_coreutil.dll` não carregar). */
constexpr wchar_t NOME_DLL_XRT[]=L"xrt_coreutil.dll";
#endif

/** @return unsigned long PID do processo atual @llmdoc Abstração Win32/POSIX para logs e nomes de canais. */
inline unsigned long pid_processo_atual() {
#if defined(_WIN32)
    return static_cast<unsigned long>(GetCurrentProcessId());
#else
    return static_cast<unsigned long>(getpid());
#endif
}

#if !defined(_WIN32)
volatile sig_atomic_t g_sinal_encerrar_residente=0;
volatile sig_atomic_t g_em_troca_ativa_residente=0;
int g_pipe_sinal_residente[2]={-1,-1};
char g_sock_controle_residente[256]={};
char g_lock_controle_residente[256]={};

/**
 * Trata sinais POSIX de encerramento (`SIGTERM` e `SIGINT`) de forma async-signal-safe.
 *
 * @param sig número do sinal recebido
 * @return void
 * @throws Não lança (`noexcept`).
 * @llmdoc Notifica o self-pipe para despertar `poll()`/`accept4()`; durante troca ativa limpa os sockets de controle e
 *   propaga o sinal padrão imediatamente.
 */
void tratar_sinal_encerrar_residente(int sig) noexcept {
    g_sinal_encerrar_residente=1;
    if(g_pipe_sinal_residente[1]>=0) {
        const char b=1;
        (void)::write(g_pipe_sinal_residente[1],&b,1);
    }
    if(g_em_troca_ativa_residente) {
        // Durante troca ativa o motor bloqueia a thread principal: remove async-signal-safe o .sock/.lock do controle
        // (os .sock da troca já foram removidos após accept4) e restaura SIG_DFL para encerrar imediatamente.
        if(g_sock_controle_residente[0]) (void)::unlink(g_sock_controle_residente);
        if(g_lock_controle_residente[0]) (void)::unlink(g_lock_controle_residente);
        struct sigaction dfl{};
        dfl.sa_handler=SIG_DFL;
        sigemptyset(&dfl.sa_mask);
        (void)::sigaction(sig,&dfl,nullptr);
        (void)::raise(sig);
    }
}

/**
 * Instala os tratadores de sinais POSIX (`SIGTERM`, `SIGINT` e `SIGPIPE`) e inicializa o self-pipe do residente.
 *
 * @param caminho_sock caminho absoluto do socket UNIX de controle
 * @return void
 * @throws std::runtime_error se `pipe2` ou `sigaction(SIGPIPE)` falhar
 * @llmdoc Ignora `SIGPIPE` para que desconexões do cliente retornem `EPIPE` na troca sem derrubar o processo residente.
 */
void instalar_tratadores_sinais_posix(const std::string& caminho_sock) {
    if(g_pipe_sinal_residente[0]<0) {
        if(::pipe2(g_pipe_sinal_residente,O_NONBLOCK|O_CLOEXEC)!=0)
            falha_posix("pipe2(signal self-pipe)");
    }
    std::strncpy(g_sock_controle_residente,caminho_sock.c_str(),sizeof(g_sock_controle_residente)-1);
    const std::string lock_path=caminho_sock+".lock";
    std::strncpy(g_lock_controle_residente,lock_path.c_str(),sizeof(g_lock_controle_residente)-1);
    struct sigaction sa{};
    sa.sa_handler=tratar_sinal_encerrar_residente;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags=0;  // sem SA_RESTART para interromper accept4/read imediatamente
    (void)::sigaction(SIGTERM,&sa,nullptr);
    (void)::sigaction(SIGINT,&sa,nullptr);
    // O motor roda neste processo e escreve no socket do protocolo: com o servidor morto, a escrita tem de voltar com
    // EPIPE (erro da troca) em vez de matar o residente e perder os pesos.
    struct sigaction ignorar{};
    ignorar.sa_handler=SIG_IGN;
    sigemptyset(&ignorar.sa_mask);
    if(::sigaction(SIGPIPE,&ignorar,nullptr)!=0) falha_posix("sigaction(SIGPIPE)");
}
#endif

/** @return void @llmdoc Mantém o processo residente retido após contaminação até término externo; no POSIX aguarda o self-pipe de sinal via poll() (100% multithread-safe, sem corrida de despertar perdido mesmo com threads do runtime HIP/ROCr). */
inline void reter_processo_indefinidamente() {
#if defined(_WIN32)
    Sleep(INFINITE);
    std::abort();
#else
    while(!g_sinal_encerrar_residente) {
        if(g_pipe_sinal_residente[0]>=0) {
            pollfd pfd{};
            pfd.fd=g_pipe_sinal_residente[0];
            pfd.events=POLLIN;
            (void)::poll(&pfd,1,-1);
        } else {
            ::pause();
        }
    }
#endif
}

/**
 * Falha explícita de chamada HIP.
 *
 * @param r código devolvido
 * @param onde texto da chamada
 * @return void
 * @throws std::runtime_error: r != hipSuccess
 * @llmdoc Nenhum erro HIP vira resultado ou valor padrão.
 */
void hip_ok(hipError_t r,const char* onde) {
    if(r!=hipSuccess) throw std::runtime_error(std::string(onde)+": "+hipGetErrorString(r));
}
#define HIPR(x) hip_ok((x),#x)

/** Opções da linha de comando do residente (chave=valor). */
struct OpcoesResidente {
    std::string controle,pesos,cabecalhos,config;
    uint32_t contexto=32768,lote=1,m=4;
    bool manter_vivo=false;   ///< mantém os bancos entre sessões limpas; erros retêm o processo sem nova sessão
    /// 0 = normal; senão, o modo --fast do modelo (`fast_mode` de models/catalog.json): 3 no Qwen4, 6 nos outros
    int gdn_mxfp4=0;
    bool sem_npu=false;   ///< modo 100% GPU (`--no-npu` ou fallback BIOS/FCLK): não carrega XRT nem abre `/dev/accel/*`
#if defined(MK395_MODELO_MISTRAL5_NANO) || defined(MK395_MODELO_MUSE_GLIMMER_1_5)
    bool mxfp4_delta_e8m0=true;   ///< padrão ativo em Mistral 5 Nano e Muse Glimmer 1.5
#else
    bool mxfp4_delta_e8m0=false;  ///< comprime in-place os bancos MoE E8M0 em Delta-E8M0 e libera os brutos (-2,88 GiB VRAM)
#endif
};

/**
 * Lê as opções.
 *
 * @param argumentos argumentos chave=valor, em UTF-8 no Windows
 * @return OpcoesResidente opções
 * @throws std::runtime_error: argumento sem '=', chave desconhecida ou repetida, controle ou pesos ausentes,
 *   manter_vivo fora de 0/1, gdn_mxfp4 fora de 0, 3 e 6
 * @throws std::invalid_argument: mxfp4_delta_e8m0 fora de sim|nao|1|0
 * @llmdoc Sem as opções, cabecalhos = pesos e config = <pesos>/config.json.
 */
OpcoesResidente ler_opcoes(const std::vector<std::string>& argumentos) {
    OpcoesResidente o;
    std::vector<std::string> vistas;
    for(const std::string& a:argumentos) {
        const auto p=a.find('=');
        if(p==std::string::npos || !p) throw std::runtime_error("argument without key=value: "+a);
        const std::string k=a.substr(0,p),v=a.substr(p+1);
        if(std::find(vistas.begin(),vistas.end(),k)!=vistas.end()) throw std::runtime_error("repeated option: "+k);
        vistas.push_back(k);
        if(k=="controle") o.controle=v; else if(k=="pesos") o.pesos=v; else if(k=="cabecalhos") o.cabecalhos=v;
        else if(k=="config") o.config=v; else if(k=="contexto") o.contexto=uint32_t(std::stoul(v));
        else if(k=="lote") o.lote=uint32_t(std::stoul(v)); else if(k=="m") o.m=uint32_t(std::stoul(v));
        else if(k=="manter_vivo") {
            if(v!="0" && v!="1") throw std::runtime_error("manter_vivo= accepts 0 or 1: "+v);
            o.manter_vivo=v=="1";
        }
        else if(k=="gdn_mxfp4") o.gdn_mxfp4=interpretar_gdn_mxfp4(v);
        else if(k=="sem_npu") {
            if(v=="1" || v=="sim" || v=="true") o.sem_npu=true;
            else if(v=="0" || v=="nao" || v=="false") o.sem_npu=false;
            else throw std::runtime_error("sem_npu= accepts 0, 1, nao or sim: "+v);
        }
        else if(k=="mxfp4_delta_e8m0") o.mxfp4_delta_e8m0=mxfp4_delta_e8m0::interpretar_delta_e8m0_texto(v.c_str(),"mxfp4_delta_e8m0");
        else throw std::runtime_error("unknown option: "+k);
    }
    if(o.controle.empty() || o.pesos.empty())
        throw std::runtime_error("controle= and pesos= are required");
    if(o.cabecalhos.empty()) o.cabecalhos=o.pesos;
    if(o.config.empty()) o.config=(std::filesystem::path(o.pesos)/"config.json").string();
    return o;
}

/** Alinhamento de página grande (`2 MiB`) para `SuperSlab`s residentes no WDDM (`Seg 3` / `UTCL2`) e no TTM/GTT Linux. */
inline constexpr uint64_t ALINHAMENTO_ARENA_RESIDENTE_2M = 2ull << 20;
/** Teto de `SuperSlab` contíguo (`512 MiB` alinhado a `2 MiB`) para empacotamento direto no `Segment 3` sem tocar o `Segment 0`. */
inline constexpr uint64_t FATIA_ARENA_RESIDENTE_GERAL = 512ull << 20;
/** Piso mínimo de `SuperSlab` contíguo (`256 MiB` alinhado a `2 MiB`) nas arenas permanentes do `Segment 3` (funde caudas `< 256 MiB`). */
inline constexpr uint64_t PISO_SUPERFATIA_SEG3_RESIDENTE = 256ull << 20;
/** Teto lógico por fatia quente (`46 MiB`, de modo que `46 MiB + 2 MiB` de alinhamento = `48 MiB <= 64 MiB` no `(hipMalloc)`) no `Segment 0` WDDM. */
inline constexpr uint64_t FATIA_QUENTE_SEG0_RESIDENTE =
    uint64_t(FATIA_MAX_SEGMENTO0_WDDM) - ALINHAMENTO_ARENA_RESIDENTE_2M;
static_assert(FATIA_QUENTE_SEG0_RESIDENTE == (46ull << 20),
              "logical Segment 0 hot slice must be 46 MiB so gross hipMalloc stays <= 48 MiB (<= 64 MiB PAL localHeap)");
/** Quantidade máxima de fatias quentes de `46 MiB` lógicos no `Segment 0` WDDM (`8` fatias = `368 MiB` em modelos sem rascunhador `DFlash2` separado como `Qwen4`; `4` fatias = `184 MiB` no `Flash-Next`, preservando `~176 MiB` do `Segment 0` para o `DFlash2`). */
inline constexpr size_t MAX_FATIAS_QUENTES_SEG0_RESIDENTE = (dimensoes_modelo::OCULTO <= 2048) ? 8u : 4u;
/** Orçamento lógico máximo acumulado (`368 MiB` no `Qwen4`, `184 MiB` no `Flash-Next`) de pesos residentes quentes no `Segment 0` WDDM. */
inline constexpr uint64_t ORCAMENTO_MAX_PESOS_SEG0_RESIDENTE =
    uint64_t(MAX_FATIAS_QUENTES_SEG0_RESIDENTE) * FATIA_QUENTE_SEG0_RESIDENTE;
/** Teto máximo individual de micro-tensor elegível às fatias quentes de `46 MiB` do `Segment 0` (`32 MiB`, cobrindo `.gdn.in_proj`). */
inline constexpr uint64_t TETO_BANCO_INDIVIDUAL_SEG0_RESIDENTE = 32ull << 20;

/**
 * Calcula deterministicamente o orçamento em bytes de pesos residentes quentes a fixar no `Segment 0` (`GPU Dedicated`
 * carveout), limitado a **no máximo `MAX_FATIAS_QUENTES_SEG0_RESIDENTE` fatias quentes de `46 MiB` lógicos (`<= 48 MiB`
 * brutos no `(hipMalloc)`, `368 MiB` no `Qwen4` e `184 MiB` no `Flash-Next`)** para que cada pedido bruto fique
 * estritamente abaixo do corte `<= 64 MiB` (`67.108.864 B`) do sub-alocador `localHeap` em `Device::chooseHeap` do PAL
 * Windows ROCm 10.3.
 *
 * @return uint64_t orçamento líquido em bytes (`0 .. ORCAMENTO_MAX_PESOS_SEG0_RESIDENTE`, múltiplo de `2 MiB`) para as fatias do `Segment 0`
 * @llmdoc Consulta `DedicatedAdapterMemory` (DXCore) e `BytesCommitted` do `Segment 0` (`D3DKMTQueryStatistics`) no
 *   Windows WDDM para preservar a reserva da sessão (`~116 MiB`), do `DFlash2` quando presente (`~176 MiB` no
 *   `Flash-Next`) e das filas AQL/contextos (`~144 MiB`), concedendo até `368 MiB` (`8 × 46 MiB`) no `Qwen4` e
 *   `184 MiB` (`4 × 46 MiB`) no `Flash-Next` em `UMA >= 768 MiB`, e `0` em carveouts menores.
 */
inline uint64_t calcular_orcamento_pesos_seg0_residente() noexcept {
#if defined(_WIN32)
    constexpr uint64_t RESERVA_SESSAO_E_FILAS_SEG0 = 260ull << 20;
    constexpr uint64_t RESERVA_BASE_ESTIMADA_SEG0 = 220ull << 20;
    constexpr uint64_t PISO_DEDICADA_HABILITAR_SEG0 = 768ull << 20;
    constexpr uint64_t TETO_PESOS_SEG0 = ORCAMENTO_MAX_PESOS_SEG0_RESIDENTE;
    try {
        const LUID luid = luid_do_dispositivo();
        uint64_t dedicada = 0ull;
        IDXCoreAdapterFactory* fabrica = nullptr;
        if(SUCCEEDED(DXCoreCreateAdapterFactory(&fabrica)) && fabrica != nullptr) {
            IDXCoreAdapter* adaptador = nullptr;
            const HRESULT hr = fabrica->GetAdapterByLuid(luid, &adaptador);
            fabrica->Release();
            if(SUCCEEDED(hr) && adaptador != nullptr) {
                if(FAILED(adaptador->GetProperty(
                       DXCoreAdapterProperty::DedicatedAdapterMemory, sizeof dedicada, &dedicada))) {
                    dedicada = 0ull;
                }
                adaptador->Release();
            }
        }
        if(dedicada == 0ull) {
            std::fprintf(stderr,
                         "resident warning: DXCore DedicatedAdapterMemory query returned 0; disabling Segment 0 weight pre-reservation\n");
            std::fflush(stderr);
            return 0ull;
        }
        if(dedicada < PISO_DEDICADA_HABILITAR_SEG0) return 0ull;

        uint64_t comprometido_seg0 = 0ull;
        D3DKMT_QUERYSTATISTICS q{};
        q.Type = D3DKMT_QUERYSTATISTICS_ADAPTER;
        q.AdapterLuid = luid;
        if(D3DKMTQueryStatistics(&q) == 0 && q.QueryResult.AdapterInformation.NbSegments > 0u) {
            D3DKMT_QUERYSTATISTICS qs{};
            qs.Type = D3DKMT_QUERYSTATISTICS_SEGMENT;
            qs.AdapterLuid = luid;
            qs.QuerySegment.SegmentId = 0u;
            if(D3DKMTQueryStatistics(&qs) == 0) {
                const uint64_t lido = qs.QueryResult.SegmentInformation.BytesCommitted;
                if(lido > 0ull && lido < dedicada) {
                    comprometido_seg0 = lido;
                }
            }
        }
        const uint64_t usado_base = (comprometido_seg0 > 0ull) ? comprometido_seg0 : RESERVA_BASE_ESTIMADA_SEG0;
        const uint64_t reserva_total = usado_base + RESERVA_SESSAO_E_FILAS_SEG0;
        if(dedicada <= reserva_total) return 0ull;
        const uint64_t orcamento = std::min<uint64_t>(dedicada - reserva_total, TETO_PESOS_SEG0);
        return (orcamento / ALINHAMENTO_ARENA_RESIDENTE_2M) * ALINHAMENTO_ARENA_RESIDENTE_2M;
    } catch(...) {
        std::fprintf(stderr,
                     "resident warning: exception querying DXCore Segment 0 budget; disabling Segment 0 weight pre-reservation\n");
        std::fflush(stderr);
        return 0ull;
    }
#else
    return ORCAMENTO_MAX_PESOS_SEG0_RESIDENTE;
#endif
}

/**
 * Arredonda um tamanho em bytes para múltiplo de `2 MiB` quando `>= 2 MiB`, ou `4 KiB` abaixo disso.
 *
 * @param n tamanho lógico em bytes
 * @return uint64_t tamanho arredondado
 * @llmdoc Garante que grandes fatias residentes terminem em fronteira limpa de `2 MiB` sem desperdiçar páginas em buffers minúsculos.
 */
inline uint64_t alinhar_tamanho_arena_residente(uint64_t n) noexcept {
    if(n >= ALINHAMENTO_ARENA_RESIDENTE_2M) {
        return (n + (ALINHAMENTO_ARENA_RESIDENTE_2M - 1ull)) & ~(ALINHAMENTO_ARENA_RESIDENTE_2M - 1ull);
    }
    return (n + 4095ull) & ~4095ull;
}

/**
 * Aloca uma arena no Pool Host Unificado garantindo alinhamento de `2 MiB` em `ptr_gpu` para `bytes >= 2 MiB`
 * (preservando large pages de `2 MiB` na GPU/IOMMU) e `256 B` para blocos menores.
 *
 * @param bytes tamanho solicitado em bytes (`> 0`)
 * @param contexto rótulo descritivo para diagnóstico fail-loud
 * @param preferirSegmento0 verdadeiro para fatias quentes `<= 64 MiB` destinadas ao `Segment 0` WDDM
 * @return BlocoPoolHostUnificado bloco ativo com `ptr_gpu` alinhado (`2 MiB` ou `256 B`)
 * @throws std::invalid_argument se `bytes == 0`
 * @throws std::runtime_error se a alocação falhar no runtime HIP
 * @llmdoc Preserva `ptr_base` original para liberação determinística por `liberar_pool_host_unificado`.
 */
BlocoPoolHostUnificado alocar_arena_residente_256(size_t bytes,const char* contexto,bool preferirSegmento0=false) {
    const auto alocar_base = [&](size_t n) -> BlocoPoolHostUnificado {
        if(preferirSegmento0) {
            return alocar_preferindo_segmento0_pool_host_unificado(n, contexto);
        }
        return alocar_pool_host_unificado(n, contexto);
    };
    constexpr size_t ALIN_2M = size_t(ALINHAMENTO_ARENA_RESIDENTE_2M);
    if(bytes >= ALIN_2M && bytes <= SIZE_MAX - ALIN_2M) {
        const size_t tam2m = (bytes + (ALIN_2M - 1u)) & ~(ALIN_2M - 1u);
        BlocoPoolHostUnificado bloco = alocar_base(tam2m);
        if((reinterpret_cast<uintptr_t>(bloco.ptr_gpu) & (ALIN_2M - 1u)) != 0u) {
            liberar_pool_host_unificado(bloco);
            if(tam2m <= SIZE_MAX - ALIN_2M) {
                bloco = alocar_base(tam2m + ALIN_2M);
                const uintptr_t alinhado =
                    (reinterpret_cast<uintptr_t>(bloco.ptr_gpu) + (ALIN_2M - 1u)) & ~uintptr_t(ALIN_2M - 1u);
                bloco.ptr_gpu = reinterpret_cast<void*>(alinhado);
            } else {
                bloco = alocar_base(bytes);
            }
        }
        if((reinterpret_cast<uintptr_t>(bloco.ptr_gpu) & 255u) == 0u) return bloco;
        liberar_pool_host_unificado(bloco);
    }
    BlocoPoolHostUnificado bloco=alocar_base(bytes);
    if((reinterpret_cast<uintptr_t>(bloco.ptr_gpu)&255u)!=0u) {
        liberar_pool_host_unificado(bloco);
        bloco=alocar_base(bytes+256u);
        const uintptr_t alinhado=(reinterpret_cast<uintptr_t>(bloco.ptr_gpu)+255u)&~uintptr_t(255u);
        bloco.ptr_gpu=reinterpret_cast<void*>(alinhado);
    }
    return bloco;
}

/**
 * Guardião RAII para um conjunto de fatias de arena temporária de carga no Pool Host Unificado.
 *
 * @llmdoc Garante liberação determinística na ordem inversa em caso de exceção durante a carga/compressão; `liberar()` é idempotente.
 */
struct GuardiaoArenasPoolResidente {
    std::vector<BlocoPoolHostUnificado> blocos;
    std::vector<size_t> bytes_alocados;

    /** @return bool verdadeiro quando há ao menos uma fatia ativa. */
    bool ativo() const noexcept { return !blocos.empty(); }

    /** @return void @llmdoc Libera explicitamente todas as fatias temporárias na ordem inversa. */
    void liberar() noexcept {
        for(auto it = blocos.rbegin(); it != blocos.rend(); ++it) {
            liberar_pool_host_unificado(*it);
        }
        blocos.clear();
        bytes_alocados.clear();
    }

    /** @return void @llmdoc Libera automaticamente no destrutor caso ainda ativo. */
    ~GuardiaoArenasPoolResidente() noexcept { liberar(); }
};

/**
 * Empacota uma lista ordenada de bancos alinhados a `256 B` em `SuperSlab`s contíguos de até `512 MiB` alinhados a
 * `2 MiB` (preservando entradas `UTCL2` de página grande de `2 MiB` sem chamadas espúrias de `hipMalloc`/`hipFree`),
 * garantindo que nenhum banco individual seja partido entre duas fatias.
 *
 * @param ordens índices dos itens a empacotar na ordem desejada de alocação física
 * @param tamanhos256 tamanho físico alinhado a `256 B` de cada item (`0` ignora o item)
 * @param contexto rótulo base de diagnóstico para `alocar_arena_residente_256`
 * @param destinoBlocos vetor onde as fatias alocadas são anexadas somente após sucesso completo
 * @param destinoBytesAlocados vetor opcional paralelo a `destinoBlocos` com o tamanho arredondado de cada fatia
 * @param enderecosSaida saída indexada pelo item (`0 .. tamanhos256.size() - 1`) recebendo o endereço device de cada item
 * @param bytesAcumuladosPool contador acumulado de bytes físicos alocados no conjunto de arenas
 * @param tetoFatiaBytes teto nominal em bytes por `SuperSlab` (`FATIA_ARENA_RESIDENTE_GERAL` = `512 MiB` por padrão; `<= 46 MiB` no prefixo quente do `Segment 0`)
 * @param pisoFatiaMinimaBytes piso opcional em bytes por `SuperSlab` para arenas frias (`512 MiB` funde qualquer cauda `< 512 MiB` na fatia anterior, garantindo que nenhuma cauda fria caiba na janela livre do `Segment 0`)
 * @param preferirSegmento0 verdadeiro para exigir fatias quentes (`<= 64 MiB` brutos) via `alocar_preferindo_segmento0_pool_host_unificado`
 * @param pisoAlocacaoFatiaBytes piso mínimo físico de alocação HIP por fatia (`160 MiB` em arenas frias/staging no Windows WDDM para forçar `Segment 3` sem tocar o `Segment 0`)
 * @return void
 * @throws std::runtime_error falha de alocação HIP em qualquer fatia (desfazendo fatias parciais via RAII)
 * @llmdoc Bancos individuais maiores que o teto da fatia (ex.: `embed_tokens` ou `lm_head` de `606 MiB`) recebem fatia
 *   própria contígua alinhada a `2 MiB`. Totalmente transacional em caso de exceção.
 */
inline void empacotar_fatias_arena_residente(const std::vector<size_t>& ordens,
                                             const std::vector<uint64_t>& tamanhos256,
                                             const char* contexto,
                                             std::vector<BlocoPoolHostUnificado>& destinoBlocos,
                                             std::vector<size_t>* destinoBytesAlocados,
                                             std::vector<uint64_t>& enderecosSaida,
                                             uint64_t& bytesAcumuladosPool,
                                             uint64_t tetoFatiaBytes = FATIA_ARENA_RESIDENTE_GERAL,
                                             uint64_t pisoFatiaMinimaBytes = 0ull,
                                             bool preferirSegmento0 = false,
                                             uint64_t pisoAlocacaoFatiaBytes = 0ull) {
    enderecosSaida.assign(tamanhos256.size(), 0ull);
    std::vector<uint64_t> sufixoBytes(ordens.size() + 1u, 0ull);
    for(size_t k = ordens.size(); k > 0u; --k) {
        sufixoBytes[k - 1u] = sufixoBytes[k] + tamanhos256[ordens[k - 1u]];
    }
    GuardiaoArenasPoolResidente novas;
    uint64_t acumLocal = bytesAcumuladosPool;
    size_t cursor = 0u;
    while(cursor < ordens.size()) {
        while(cursor < ordens.size() && tamanhos256[ordens[cursor]] == 0ull) ++cursor;
        if(cursor >= ordens.size()) break;
        const uint64_t tetoBase = tetoFatiaBytes ? tetoFatiaBytes : FATIA_ARENA_RESIDENTE_GERAL;
        uint64_t somaFatia = 0ull;
        size_t fim = cursor;
        while(fim < ordens.size()) {
            const uint64_t tamItem = tamanhos256[ordens[fim]];
            if(tamItem == 0ull) { ++fim; continue; }
            const bool estouraTetoBase =
                somaFatia > 0ull &&
                (somaFatia + tamItem > tetoBase ||
                 alinhar_tamanho_arena_residente(somaFatia + tamItem) > tetoBase);
            if(estouraTetoBase) {
                const uint64_t restoAposFim = sufixoBytes[fim];
                const bool fundirCaudaFria =
                    (pisoFatiaMinimaBytes > 0ull) && (restoAposFim > 0ull) && (restoAposFim < pisoFatiaMinimaBytes);
                if(!fundirCaudaFria) break;
            }
            somaFatia += tamItem;
            ++fim;
            if(somaFatia >= tetoBase) {
                const uint64_t restoAposFim = sufixoBytes[fim];
                const bool fundirCaudaFria =
                    (pisoFatiaMinimaBytes > 0ull) && (restoAposFim > 0ull) && (restoAposFim < pisoFatiaMinimaBytes);
                if(!fundirCaudaFria) break;
            }
        }
        const uint64_t tamUtil64 = alinhar_tamanho_arena_residente(somaFatia);
        const uint64_t tamAloc64 = (pisoAlocacaoFatiaBytes > tamUtil64)
            ? alinhar_tamanho_arena_residente(pisoAlocacaoFatiaBytes)
            : tamUtil64;
        if(tamUtil64 == 0ull || tamAloc64 == 0ull || tamAloc64 > SIZE_MAX) {
            throw std::runtime_error(std::string(contexto) + ": invalid resident arena slab size");
        }
        const BlocoPoolHostUnificado fatia = alocar_arena_residente_256(
            size_t(tamAloc64), contexto, preferirSegmento0);
        novas.blocos.push_back(fatia);
        novas.bytes_alocados.push_back(size_t(tamUtil64));
        acumLocal += tamUtil64;
        uint64_t desl = 0ull;
        const uint64_t baseEnd = reinterpret_cast<uint64_t>(fatia.ptr_gpu);
        for(size_t k = cursor; k < fim; ++k) {
            const size_t idxItem = ordens[k];
            const uint64_t tamItem = tamanhos256[idxItem];
            if(tamItem == 0ull) continue;
            enderecosSaida[idxItem] = baseEnd + desl;
            desl += tamItem;
        }
        cursor = fim;
    }
    for(size_t i = 0u; i < novas.blocos.size(); ++i) {
        destinoBlocos.push_back(novas.blocos[i]);
        if(destinoBytesAlocados) destinoBytesAlocados->push_back(novas.bytes_alocados[i]);
    }
    novas.blocos.clear();
    novas.bytes_alocados.clear();
    bytesAcumuladosPool = acumLocal;
}

/**
 * Particiona uma lista de candidatos já ordenada por prioridade entre as fatias quentes restantes do `Segment 0`
 * (no máximo `MAX_FATIAS_QUENTES_SEG0_RESIDENTE` = `4` blocos de `<= 46 MiB` lógicos / `<= 48 MiB` brutos no
 * `(hipMalloc)`, limitados por `tetoBytesSeg0`) e o vetor de transbordo para super-fatias `256..512 MiB` no `Segment 3`.
 *
 * @tparam PredicadoElegivel functor `(size_t idx) -> bool` indicando se o item é elegível por classe de prioridade
 * @param candidatos índices candidatos já ordenados por prioridade quente crescente
 * @param tamanhos256 tamanho alinhado a `256 B` de cada candidato
 * @param elegivel predicado de elegibilidade por prioridade
 * @param tetoBytesSeg0 orçamento total máximo em bytes lógicos alinhados a `2 MiB` no `Segment 0`
 * @param fatiasUsadasSeg0 quantidade de fatias `Segment 0` já alocadas em etapas anteriores (`0..4`)
 * @param bytesUsadosSeg0 bytes lógicos alinhados já comprometidos nas fatias `Segment 0` anteriores
 * @param escolhidosSeg0 saída: itens aceitos que cabem em `<= 4 - fatiasUsadasSeg0` fatias de `46 MiB`
 * @param transbordoSeg3 saída: demais itens encaminhados às super-fatias de `256..512 MiB` do `Segment 3`
 * @return void
 * @llmdoc Simula exatamente os cortes de fatia de `empacotar_fatias_arena_residente(..., FATIA_QUENTE_SEG0_RESIDENTE)`
 *   para garantir que o arredondamento de `2 MiB` por fatia nunca gere um 5º bloco nem ultrapasse `46 MiB` lógicos.
 */
template <class PredicadoElegivel>
inline void particionar_candidatos_seg0_residente(
    const std::vector<size_t>& candidatos,
    const std::vector<uint64_t>& tamanhos256,
    PredicadoElegivel&& elegivel,
    uint64_t tetoBytesSeg0,
    size_t fatiasUsadasSeg0,
    uint64_t bytesUsadosSeg0,
    std::vector<size_t>& escolhidosSeg0,
    std::vector<size_t>& transbordoSeg3) {
    escolhidosSeg0.clear();
    transbordoSeg3.clear();
    escolhidosSeg0.reserve(candidatos.size());
    transbordoSeg3.reserve(candidatos.size());
    size_t fatiasFechadas = fatiasUsadasSeg0;
    uint64_t bytesFechados = bytesUsadosSeg0;
    uint64_t somaFatiaAtual = 0ull;
    for(size_t idx : candidatos) {
        const uint64_t tam = tamanhos256[idx];
        if(tam > 0ull && tam <= TETO_BANCO_INDIVIDUAL_SEG0_RESIDENTE && elegivel(idx)) {
            if(somaFatiaAtual > 0ull) {
                const uint64_t novaSoma = somaFatiaAtual + tam;
                const uint64_t novoUtil = alinhar_tamanho_arena_residente(novaSoma);
                if(novaSoma <= FATIA_QUENTE_SEG0_RESIDENTE &&
                   novoUtil <= FATIA_QUENTE_SEG0_RESIDENTE &&
                   bytesFechados + novoUtil <= tetoBytesSeg0) {
                    escolhidosSeg0.push_back(idx);
                    somaFatiaAtual = novaSoma;
                    continue;
                }
            }
            const size_t proxFechadas = fatiasFechadas + (somaFatiaAtual > 0ull ? 1u : 0u);
            const uint64_t proxBytes = bytesFechados +
                (somaFatiaAtual > 0ull ? alinhar_tamanho_arena_residente(somaFatiaAtual) : 0ull);
            const uint64_t utilNovo = alinhar_tamanho_arena_residente(tam);
            if(proxFechadas < MAX_FATIAS_QUENTES_SEG0_RESIDENTE &&
               tam <= FATIA_QUENTE_SEG0_RESIDENTE &&
               utilNovo <= FATIA_QUENTE_SEG0_RESIDENTE &&
               proxBytes + utilNovo <= tetoBytesSeg0) {
                fatiasFechadas = proxFechadas;
                bytesFechados = proxBytes;
                somaFatiaAtual = tam;
                escolhidosSeg0.push_back(idx);
                continue;
            }
        }
        transbordoSeg3.push_back(idx);
    }
}

/** Estado do residente: plano, bancos e contas das trocas. */
struct Residente {
    OpcoesResidente o;
    Plano plano;
    std::vector<BancoResidente> bancos;                ///< bancos de peso na ordem do plano (fatias alinhadas a 256 B das arenas)
    std::vector<BlocoPoolHostUnificado> arenas;        ///< alocações raiz do Pool Host Unificado donas das fatias em `bancos`
    uint32_t trocas=0;
    bool contaminado=false;
    bool npu_xrt_disponivel=false;  ///< true se a NPU pode ser usada: xrt_coreutil.dll presa no processo (Windows) ou /dev/accel/accel0 acessível (Linux)
    std::string motivo;
    LUID luid{};             ///< adaptador do dispositivo HIP 0 (medidas DXCore/D3DKMT)
    MemoriaProcesso pronto;  ///< memória quando o residente ficou pronto (antes da primeira troca)
#if defined(MK395_MODELO_MISTRAL5_NANO)
    std::unique_ptr<megakernel::host_win::mistral5::PesosMistral5GPU> pesos_mistral5;
    megakernel::host_win::mistral5::TabelaPesosMistral5ABI tabela_mistral5_abi{};
#elif defined(MK395_MODELO_MUSE_GLIMMER_1_5)
    std::unique_ptr<megakernel::host_win::glimmer15::PesosGlimmer15GPU> pesos_glimmer15;
    megakernel::host_win::glimmer15::TabelaPesosGlimmer15ABI tabela_glimmer15_abi{};
#endif
    /**
     * Marca o residente como contaminado (só aceita `encerrar` daqui em diante).
     *
     * @param m motivo
     * @return void
     * @llmdoc Guarda o primeiro motivo.
     */
    void contaminar(const std::string& m) { if(!contaminado) { contaminado=true;motivo=m; } }
    /**
     * Libera os bancos de peso residentes.
     *
     * @return void
     * @llmdoc Chamado no encerramento normal e pelo destrutor; idempotente.
     */
    void liberar() {
#if defined(MK395_MODELO_MISTRAL5_NANO)
        bancos.clear();
        pesos_mistral5.reset();
#elif defined(MK395_MODELO_MUSE_GLIMMER_1_5)
        bancos.clear();
        pesos_glimmer15.reset();
#else
        for(auto& a:arenas) liberar_pool_host_unificado(a);
        arenas.clear();
        for(auto& b:bancos) b.endereco=0;
#endif
    }
    /** @return void @llmdoc Libera o que ainda estiver alocado. */
    ~Residente() { liberar(); }
};

#if !defined(MK395_MODELO_MISTRAL5_NANO) && !defined(MK395_MODELO_MUSE_GLIMMER_1_5)
/**
 * Comprime um banco `E8M0_DENSA` de tamanho arbitrário em `Delta-E8M0` na GPU e verifica roundtrip bit a bit (`δ = 0`).
 * Se o tamanho comprimido alinhado a `256 B` não for estritamente menor que `bytes_fisicos_atuais`, libera o temporário
 * e devolve `ptr_dev = nullptr` para preservar o banco bruto sem expansão.
 *
 * @param bruto_ptr ponteiro GPU para o banco `E8M0_DENSA` carregado
 * @param bytes_brutos tamanho em bytes do banco bruto (`<= UINT32_MAX`)
 * @param bytes_fisicos_atuais tamanho físico atual em VRAM (`alinhar256(b.bytes)`)
 * @param nome_banco nome do banco para diagnóstico
 * @return mxfp4_delta_e8m0::BancoComprimidoDeltaE8M0 buffer comprimido validado ou `ptr_dev = nullptr`
 * @throws std::runtime_error banco nulo/vazio, overflow de 4 GiB, falha HIP ou divergência de roundtrip
 * @llmdoc Executa análise, empacotamento e verificação bit a bit na GPU antes de devolver o bloco comprimido.
 */
mxfp4_delta_e8m0::BancoComprimidoDeltaE8M0 comprimir_um_banco_densa_delta_e8m0_hip(const uint8_t* bruto_ptr,
                                                                                   uint32_t bytes_brutos,
                                                                                   uint64_t bytes_fisicos_atuais,
                                                                                   const std::string& nome_banco) {
    using namespace mxfp4_delta_e8m0;
    auto checar_hip=[&](hipError_t err,const char* etapa) {
        if(err!=hipSuccess)
            throw std::runtime_error("Delta-E8M0 ("+nome_banco+" / "+etapa+"): "+hipGetErrorString(err));
    };
    if(!bruto_ptr || bytes_brutos==0u)
        throw std::runtime_error("Delta-E8M0: raw dense bank null or empty: "+nome_banco);
    const uint32_t num_sb=contar_superblocos_delta_e8m0(bytes_brutos);
    uint32_t* hi_dev=nullptr;
    uint32_t* bexc_dev=nullptr;
    uint32_t* off_dev=nullptr;
    uint32_t* err_dev=nullptr;
    uint8_t* dst_dev=nullptr;
    auto limpar_temp=[&]() noexcept {
        if(err_dev) { (void)hipFree(err_dev); err_dev=nullptr; }
        if(off_dev) { (void)hipFree(off_dev); off_dev=nullptr; }
        if(bexc_dev) { (void)hipFree(bexc_dev); bexc_dev=nullptr; }
        if(hi_dev) { (void)hipFree(hi_dev); hi_dev=nullptr; }
    };
    try {
        checar_hip(hipMalloc(reinterpret_cast<void**>(&hi_dev),size_t(num_sb)*sizeof(uint32_t)),"alloc hi");
        checar_hip(hipMalloc(reinterpret_cast<void**>(&bexc_dev),size_t(num_sb)*sizeof(uint32_t)),"alloc bexc");
        const uint32_t blocos=(num_sb+7u)/8u;
        hipLaunchKernelGGL(analisar_superblocos_delta_e8m0_kernel,dim3(blocos),dim3(256u),0,nullptr,
                           bruto_ptr,bytes_brutos,num_sb,hi_dev,bexc_dev);
        checar_hip(hipGetLastError(),"analisar");

        std::vector<uint32_t> bexc_host(num_sb,0u);
        checar_hip(hipMemcpy(bexc_host.data(),bexc_dev,size_t(num_sb)*sizeof(uint32_t),hipMemcpyDeviceToHost),"D2H bexc");
        std::vector<uint32_t> off_host(num_sb,0u);
        uint64_t acum=0u;
        for(uint32_t s=0u;s<num_sb;++s) {
            off_host[s]=uint32_t(acum);
            acum+=bexc_host[s];
        }
        if(acum>UINT32_MAX) throw std::runtime_error("Delta-E8M0: fluxo_exc exceeded 4 GiB in "+nome_banco);
        const uint32_t bytes_fluxo_exc=uint32_t(acum);
        const size_t bytes_c=calcular_bytes_banco_delta_e8m0(num_sb,bytes_fluxo_exc);
        if(bytes_c>UINT32_MAX) throw std::runtime_error("Delta-E8M0: compressed bank exceeded 4 GiB in "+nome_banco);
        const size_t bytes_alinhados=((bytes_c+255u)/256u)*256u;
        if(uint64_t(bytes_alinhados)>=bytes_fisicos_atuais) {
            limpar_temp();
            return BancoComprimidoDeltaE8M0{nullptr,uint32_t(bytes_c),bytes_alinhados};
        }

        checar_hip(hipMalloc(reinterpret_cast<void**>(&off_dev),size_t(num_sb)*sizeof(uint32_t)),"alloc off");
        checar_hip(hipMalloc(reinterpret_cast<void**>(&err_dev),sizeof(uint32_t)),"alloc err");
        checar_hip(hipMemsetAsync(err_dev,0,sizeof(uint32_t),nullptr),"zero err");
        checar_hip(hipMalloc(reinterpret_cast<void**>(&dst_dev),bytes_alinhados),"alloc dst");
        checar_hip(hipMemsetAsync(dst_dev,0,bytes_alinhados,nullptr),"zero dst");
        checar_hip(hipMemcpyAsync(off_dev,off_host.data(),size_t(num_sb)*sizeof(uint32_t),hipMemcpyHostToDevice,nullptr),"H2D off");

        hipLaunchKernelGGL(empacotar_superblocos_delta_e8m0_kernel,dim3(blocos),dim3(256u),0,nullptr,
                           bruto_ptr,bytes_brutos,num_sb,bytes_fluxo_exc,hi_dev,off_dev,dst_dev);
        checar_hip(hipGetLastError(),"empacotar");

        hipLaunchKernelGGL(verificar_roundtrip_delta_e8m0_kernel,dim3(num_sb),dim3(256u),0,nullptr,
                           bruto_ptr,dst_dev,bytes_brutos,err_dev);
        checar_hip(hipGetLastError(),"roundtrip view");

        uint32_t erros=0u;
        checar_hip(hipMemcpy(&erros,err_dev,sizeof(uint32_t),hipMemcpyDeviceToHost),"D2H err");
        if(erros!=0u) {
            throw std::runtime_error("Delta-E8M0: roundtrip failure ("+std::to_string(erros)+" mismatches) in "+nome_banco);
        }
        limpar_temp();
        return BancoComprimidoDeltaE8M0{dst_dev,uint32_t(bytes_c),bytes_alinhados};
    } catch(...) {
        limpar_temp();
        if(dst_dev) (void)hipFree(dst_dev);
        throw;
    }
}
#endif

/**
 * Carga única: plano, alocação, zeragem, carga dos pesos e compressão in-place `Int8-6b-Patch` + `Delta-E8M0`.
 *
 * @param r residente (opções preenchidas)
 * @return void
 * @throws std::runtime_error: falha HIP, shard de pesos ausente, truncado ou ilegível, erro de roundtrip
 *   Delta-E8M0 ou ausência de redução líquida de bytes em banco MoE comprimido
 * @llmdoc A linha `carga` sai no formato da do mk395_host, para a mesma leitura. A carga lê os arquivos de pesos e
 *   não relê nem confere o que subiu: shard que falta ou não se lê é erro. Sem módulo HSACO externo (todos os kernels
 *   do NAPKIN residem na biblioteca compartilhada do motor). Com `mxfp4_delta_e8m0=1`, os `3 * CAMADAS` bancos MoE
 *   `E8M0` são comprimidos na GPU após a carga, trocam de dono para novos buffers compactos estritamente menores
 *   (`bytes_alinhados256 < b.bytes`) e liberam os buffers brutos por `hipFree` (-2,88 GiB reais de VRAM livre).
 */
void carregar(Residente& r) {
    const auto t0=std::chrono::steady_clock::now();
    HIPR(hipSetDevice(0));
    hipDeviceProp_t prop{};HIPR(hipGetDeviceProperties(&prop,0));
    size_t livre0=0,total=0;HIPR(hipMemGetInfo(&livre0,&total));
    const uint64_t livre_unif0=consultar_livre_pool_host_unificado();
    std::printf("device=%s arch=%s memory_free=%.2fGiB total=%.2fGiB unified_free=%.2fGiB\n",prop.name,prop.gcnArchName,
                livre0/1073741824.0,total/1073741824.0,livre_unif0/1073741824.0);
#if defined(MK395_MODELO_MISTRAL5_NANO)
    {
        using namespace megakernel::host_win::mistral5;
        const ModoCargaMistral5 modo_m5=(r.o.gdn_mxfp4!=0)
            ? ModoCargaMistral5::FastMXFP4
            : ModoCargaMistral5::NormalINT8;
        r.pesos_mistral5=std::make_unique<PesosMistral5GPU>(
            carregar_pesos_mistral5_gpu(r.o.pesos,modo_m5,r.o.mxfp4_delta_e8m0));
        r.tabela_mistral5_abi=exportar_abi_mistral5(*r.pesos_mistral5);
        r.bancos.clear();
        r.bancos.push_back({reinterpret_cast<uint64_t>(&r.tabela_mistral5_abi),
                            uint64_t(sizeof(r.tabela_mistral5_abi))});
        const double seg=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
        std::printf("RESULTADO load modelo=mistral-5-nano modo=%s delta_e8m0=%d bancos_alocados=%zu "
                    "bancos_bytes=%llu delta_economizado_gib=%.3f tempo_total=%.1fs\n",
                    (modo_m5==ModoCargaMistral5::FastMXFP4) ? "fast_mxfp4" : "normal_int8",
                    int(r.o.mxfp4_delta_e8m0),r.pesos_mistral5->alocacoes_.size(),
                    (unsigned long long)r.pesos_mistral5->bytes_alocados_total,
                    r.pesos_mistral5->bytes_economizados_delta/1073741824.0,seg);
        std::fflush(stdout);
        return;
    }
#elif defined(MK395_MODELO_MUSE_GLIMMER_1_5)
    {
        using namespace megakernel::host_win::glimmer15;
        const ModoCargaGlimmer15 modo_g15=(r.o.gdn_mxfp4!=0)
            ? ModoCargaGlimmer15::FastMXFP4
            : ModoCargaGlimmer15::NormalINT8;
        r.pesos_glimmer15=std::make_unique<PesosGlimmer15GPU>(
            carregar_pesos_glimmer15_gpu(std::filesystem::path(r.o.pesos),modo_g15,r.o.mxfp4_delta_e8m0,true));
        r.tabela_glimmer15_abi=exportar_abi_glimmer15(*r.pesos_glimmer15);
        r.bancos.clear();
        r.bancos.push_back({reinterpret_cast<uint64_t>(&r.tabela_glimmer15_abi),
                            uint64_t(sizeof(r.tabela_glimmer15_abi))});
        const auto fmt_cam0=r.pesos_glimmer15->camadas[0].qkv_gate.formato;
        const bool eh_int8_cam0=(fmt_cam0==megakernel::glimmer15::FormatoMatrizGlimmer15::INT8PorCanal ||
                                 fmt_cam0==megakernel::glimmer15::FormatoMatrizGlimmer15::Int8Fixo6bPatch ||
                                 fmt_cam0==megakernel::glimmer15::FormatoMatrizGlimmer15::BitpackInt8);
        const bool eh_mxfp4_cam0=(fmt_cam0==megakernel::glimmer15::FormatoMatrizGlimmer15::MXFP4Bloco32 ||
                                  fmt_cam0==megakernel::glimmer15::FormatoMatrizGlimmer15::MXFP4DeltaE8M0);
        const char* rotulo_modo_g15=eh_mxfp4_cam0
            ? "fast_mxfp4"
            : (eh_int8_cam0 ? "normal_int8" : "fractional_q4_g256");
        const double seg=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
        std::printf("RESULTADO load modelo=muse-glimmer-1.5 modo=%s delta_e8m0=%d bancos_peso=1 "
                    "bancos_bytes=%llu lossless_saved_bytes=%llu tempo_total=%.1fs\n",
                    rotulo_modo_g15,
                    int(r.o.mxfp4_delta_e8m0),
                    (unsigned long long)r.pesos_glimmer15->bytes_alocados_total,
                    (unsigned long long)r.pesos_glimmer15->bytes_economizados_lossless,seg);
        std::fflush(stdout);
        return;
    }
#else
    const json::Valor cfg=ler_config(r.o.config);
    r.plano=montar_plano(r.o.cabecalhos,cfg,r.o.contexto,r.o.lote,r.o.m,r.o.gdn_mxfp4);
    const auto indices=indices_bancos_peso(r.plano);
    std::printf("plan bancos=%zu banks_weight=%zu tensors_gpu=%zu gdn_mxfp4=%d\n",r.plano.bancos.size(),indices.size(),
                r.plano.tensores.size(),int(r.o.gdn_mxfp4));
    const auto a0=std::chrono::steady_clock::now();
    auto alinhar256=[](uint64_t n) -> uint64_t { return (n+255ull)&~255ull; };
    auto eh_moe_delta=[&](const Banco& b) -> bool {
        return r.o.mxfp4_delta_e8m0 && b.classe=="peso" && b.dtype=="E8M0" &&
               b.camada>=0 && b.camada<=int(dimensoes_modelo::CAMADA_MTP);
    };
    auto eh_densa_delta=[&](const Banco& b) -> bool {
#if defined(MK395_MODELO_QWEN4_35B_A3B)
        // No Qwen4-35B-A3B, manter as escalas E8M0 das densas brutas (+17,2 MiB em --fast) evita o desvio/espera
        // de decodificação Delta-E8M0 na pré-carga dos kernels densos e do MTP, preservando o Flash-Next intocado.
        (void)b;
        return false;
#else
        return r.o.mxfp4_delta_e8m0 && b.classe=="peso" && b.dtype=="E8M0_DENSA";
#endif
    };
    auto eh_alvo_delta=[&](const Banco& b) -> bool {
        return eh_moe_delta(b) || eh_densa_delta(b);
    };
    auto eh_i8_p6b=[](const Banco& b) -> bool {
        uint32_t lin=0u,col=0u,passo=0u;
        return descrever_banco_int8_6b_patch(b,lin,col,passo);
    };
    auto eh_bitpack_int8=[](const Banco& b) -> bool {
        return b.classe=="peso" && b.dtype=="U8_BITPACK_I8";
    };
    uint64_t total_perm_quente=0,total_perm_frio=0,total_moe_bruto=0,total_i8_bruto=0,bytes=0;
    const size_t qtd_indices=indices.size();
    std::vector<uint64_t> tam_perm256(qtd_indices,0ull);
    std::vector<uint64_t> tam_i8_bruto256(qtd_indices,0ull);
    std::vector<uint64_t> tam_moe_bruto256(qtd_indices,0ull);
    std::vector<size_t> ordens_perm_quentes;
    std::vector<size_t> ordens_perm_frios;
    std::vector<size_t> ordens_perm_frios_globais;
    std::vector<size_t> ordens_i8_bruta;
    std::vector<size_t> ordens_moe_bruto;
    ordens_perm_quentes.reserve(qtd_indices);
    ordens_perm_frios.reserve(qtd_indices);
    auto eh_especialista_moe_roteado=[](const Banco& b) -> bool {
        return b.nome.find(".moe.")!=std::string::npos && b.nome.find("shared")==std::string::npos &&
               b.nome.find("router")==std::string::npos && b.nome.find("gate.peso")==std::string::npos;
    };
    // Empacota primeiro os micro-tensores universais por-token lidos em todas as camadas (normas, escalas, hc_up, conv,
    // MTP e roteadores) em até 4 fatias quentes de 46 MiB lógicos (<= 48 MiB brutos no hipMalloc <= 64 MiB do localHeap
    // PAL Segment 0), mantendo especialistas MoE roteados, embed/lm_head e matrizes grandes em super-fatias contíguas
    // de 256..512 MiB alinhadas a 2 MiB no Segment 3 (UTCL2 limpo).
    for(size_t pos=0u;pos<qtd_indices;++pos) {
        const auto& b=r.plano.bancos[indices[pos]];
        if(eh_bitpack_int8(b)) continue;
        const uint64_t tam256=alinhar256(b.bytes);
        if(eh_alvo_delta(b)) {
            tam_moe_bruto256[pos]=tam256;
            ordens_moe_bruto.push_back(pos);
            total_moe_bruto+=tam256;
        } else if(eh_i8_p6b(b)) {
            tam_i8_bruto256[pos]=tam256;
            ordens_i8_bruta.push_back(pos);
            total_i8_bruto+=tam256;
        } else {
            tam_perm256[pos]=tam256;
            if(!eh_especialista_moe_roteado(b) &&
               (b.camada>=0 || tam256<=TETO_BANCO_INDIVIDUAL_SEG0_RESIDENTE)) {
                ordens_perm_quentes.push_back(pos);
                total_perm_quente+=tam256;
            } else if(b.camada>=0) {
                ordens_perm_frios.push_back(pos);
                total_perm_frio+=tam256;
            } else {
                ordens_perm_frios_globais.push_back(pos);
                total_perm_frio+=tam256;
            }
        }
        bytes+=b.bytes;
    }
    ordens_perm_frios.insert(ordens_perm_frios.end(),
                             ordens_perm_frios_globais.begin(),ordens_perm_frios_globais.end());
    uint64_t bytes_acum_perm=0ull;
    uint64_t bytes_alocados_seg0=0ull;
    size_t fatias_seg0_usadas=0u;
    std::vector<size_t> bytes_fatias_perm;
    std::vector<uint64_t> end_perm(qtd_indices,0ull),end_i8_bruta(qtd_indices,0ull),end_moe_bruto;
    GuardiaoArenasPoolResidente arena_i8_bruta{};
    GuardiaoArenasPoolResidente arena_moe{};
    const uint64_t orcamento_pesos_seg0 = calcular_orcamento_pesos_seg0_residente();
    constexpr uint64_t FATIA_QUENTE_SEG0 = FATIA_QUENTE_SEG0_RESIDENTE; // 46 MiB lógicos (<= 48 MiB brutos no hipMalloc)
    constexpr uint64_t PISO_SUPERFATIA_SEG3 = PISO_SUPERFATIA_SEG3_RESIDENTE; // 256 MiB (super-fatias 256..512 MiB no Seg 3)
#if defined(_WIN32)
    constexpr uint64_t PISO_ALOCACAO_STAGING_SEG3 = uint64_t(PISO_ALOCACAO_SEGMENTO3_WDDM); // >= 160 MiB nos temporários
#else
    constexpr uint64_t PISO_ALOCACAO_STAGING_SEG3 = 0ull;
#endif
    const uint64_t teto_perm_seg0 = std::min<uint64_t>(orcamento_pesos_seg0, ORCAMENTO_MAX_PESOS_SEG0_RESIDENTE);
    if(total_perm_quente) {
        auto prioridade_quente_perm_residente = [&](size_t posIdx) noexcept -> int {
            const auto& b = r.plano.bancos[indices[posIdx]];
            const std::string& nm = b.nome;
            if(nm.find("hc_up.") != std::string::npos || nm.find("norm") != std::string::npos ||
               nm.find(".escala") != std::string::npos || nm.find("conv") != std::string::npos ||
               nm == "global.rope_freq") return 0;
            if(b.camada == int(dimensoes_modelo::CAMADA_MTP)) return 1;
            if(nm.find("router") != std::string::npos || nm.find("gate.peso") != std::string::npos ||
               nm.find("shared_gate") != std::string::npos) return 2;
            if(nm.find("hc_down.") != std::string::npos || nm.find(".moe.shared_") != std::string::npos) return 3;
            if(nm.find(".out_proj.") != std::string::npos || nm.find(".o_proj.") != std::string::npos) return 4;
            if(nm.find(".qsa.") != std::string::npos) return 5;
            if(nm.find(".gdn.in_proj") != std::string::npos) return 6;
            return 7;
        };
        std::stable_sort(ordens_perm_quentes.begin(), ordens_perm_quentes.end(), [&](size_t a, size_t b) {
            return prioridade_quente_perm_residente(a) < prioridade_quente_perm_residente(b);
        });
        std::vector<size_t> ordens_perm_seg0;
        std::vector<size_t> ordens_perm_transbordo_seg3;
        constexpr int PRIO_MAX_PERM_SEG0 = (dimensoes_modelo::OCULTO <= 2048) ? 5 : 3;
        particionar_candidatos_seg0_residente(
            ordens_perm_quentes, tam_perm256,
            [&](size_t idx) noexcept { return prioridade_quente_perm_residente(idx) <= PRIO_MAX_PERM_SEG0; },
            teto_perm_seg0, fatias_seg0_usadas, bytes_alocados_seg0,
            ordens_perm_seg0, ordens_perm_transbordo_seg3);
        if(!ordens_perm_seg0.empty()) {
            std::vector<uint64_t> end_quentes;
            const size_t arenas_antes = r.arenas.size();
            const uint64_t acum_antes = bytes_acum_perm;
            empacotar_fatias_arena_residente(ordens_perm_seg0,tam_perm256,"residente:arena_perm_seg0",
                                             r.arenas,&bytes_fatias_perm,end_quentes,bytes_acum_perm,
                                             FATIA_QUENTE_SEG0,0ull,/*preferirSegmento0=*/true,0ull);
            fatias_seg0_usadas += (r.arenas.size() - arenas_antes);
            bytes_alocados_seg0 += (bytes_acum_perm - acum_antes);
            for(size_t idx:ordens_perm_seg0) end_perm[idx]=end_quentes[idx];
        }
        if(!ordens_perm_transbordo_seg3.empty()) {
            for(size_t idx : ordens_perm_transbordo_seg3) {
                total_perm_frio += tam_perm256[idx];
            }
            ordens_perm_transbordo_seg3.insert(ordens_perm_transbordo_seg3.end(),
                                               ordens_perm_frios.begin(), ordens_perm_frios.end());
            ordens_perm_frios = std::move(ordens_perm_transbordo_seg3);
        }
    }
    GuardiaoArenasPoolResidente pre_reserva_seg0_p6b{};
    if(total_i8_bruto > 0ull && fatias_seg0_usadas < MAX_FATIAS_QUENTES_SEG0_RESIDENTE &&
       bytes_alocados_seg0 < teto_perm_seg0) {
        // Pré-fixa as fatias quentes restantes de `46 MiB` (`<= 48 MiB` brutos) no `localHeap` do `Segment 0` ANTES
        // das dezenas de GiB do `Segment 3` (`arena_perm_fria`, `arena_i8_staging_seg3` e `arena_moe`), liberando-as
        // imediatamente antes de `arena_i8_p6b_seg0` para reutilização determinística pelo sub-alocador PAL.
        const size_t fatias_faltantes = MAX_FATIAS_QUENTES_SEG0_RESIDENTE - fatias_seg0_usadas;
        uint64_t orc_rest = teto_perm_seg0 - bytes_alocados_seg0;
        for(size_t f = 0u; f < fatias_faltantes && orc_rest >= ALINHAMENTO_ARENA_RESIDENTE_2M; ++f) {
            const uint64_t tam_res = std::min<uint64_t>(FATIA_QUENTE_SEG0, orc_rest);
            pre_reserva_seg0_p6b.blocos.push_back(
                alocar_arena_residente_256(size_t(tam_res), "residente:pre_reserva_seg0_p6b", /*preferirSegmento0=*/true));
            pre_reserva_seg0_p6b.bytes_alocados.push_back(size_t(tam_res));
            orc_rest -= tam_res;
        }
    }
    if(total_perm_frio) {
        std::vector<uint64_t> end_frios;
        empacotar_fatias_arena_residente(ordens_perm_frios,tam_perm256,"residente:arena_perm_fria",
                                         r.arenas,&bytes_fatias_perm,end_frios,bytes_acum_perm,
                                         FATIA_ARENA_RESIDENTE_GERAL,PISO_SUPERFATIA_SEG3,
                                         /*preferirSegmento0=*/false,0ull);
        for(size_t idx:ordens_perm_frios) end_perm[idx]=end_frios[idx];
    }
    if(total_i8_bruto) {
        // Estagia `arena_i8_bruta` integralmente no `Segment 3` durante a carga e a compressão in-place `Int8-6b-Patch`,
        // compactando em seguida os bancos comprimidos em super-fatias contíguas de `256..512 MiB` no `Segment 3`.
        uint64_t acum_tmp_i8=0ull;
        empacotar_fatias_arena_residente(ordens_i8_bruta,tam_i8_bruto256,"residente:arena_i8_staging_seg3",
                                         arena_i8_bruta.blocos,&arena_i8_bruta.bytes_alocados,end_i8_bruta,
                                         acum_tmp_i8,FATIA_ARENA_RESIDENTE_GERAL,PISO_SUPERFATIA_SEG3,
                                         /*preferirSegmento0=*/false,PISO_ALOCACAO_STAGING_SEG3);
    }
    if(total_moe_bruto) {
        uint64_t acum_tmp_moe=0ull;
        empacotar_fatias_arena_residente(ordens_moe_bruto,tam_moe_bruto256,"residente:arena_moe",
                                         arena_moe.blocos,&arena_moe.bytes_alocados,end_moe_bruto,
                                         acum_tmp_moe,FATIA_ARENA_RESIDENTE_GERAL,PISO_SUPERFATIA_SEG3,
                                         /*preferirSegmento0=*/false,PISO_ALOCACAO_STAGING_SEG3);
    }
    r.bancos.reserve(qtd_indices);
    for(size_t pos=0u;pos<qtd_indices;++pos) {
        auto& b=r.plano.bancos[indices[pos]];
        if(eh_bitpack_int8(b)) {
            r.bancos.push_back({0ull,0ull});
            b.endereco=0;
            continue;
        }
        uint64_t end=0ull;
        if(eh_alvo_delta(b)) end=end_moe_bruto[pos];
        else if(eh_i8_p6b(b)) end=end_i8_bruta[pos];
        else end=end_perm[pos];
        if(!end) throw std::runtime_error("residente: unassigned bank address for "+b.nome);
        r.bancos.push_back({end,b.bytes});
        b.endereco=end;
    }
    const auto a1=std::chrono::steady_clock::now();
    bool enfileirou_zero=false;
    for(size_t s=0u;s<r.arenas.size();++s) {
        HIPR(hipMemsetAsync(r.arenas[s].ptr_gpu,0,bytes_fatias_perm[s],nullptr));
        enfileirou_zero=true;
    }
    for(size_t s=0u;s<arena_i8_bruta.blocos.size();++s) {
        HIPR(hipMemsetAsync(arena_i8_bruta.blocos[s].ptr_gpu,0,arena_i8_bruta.bytes_alocados[s],nullptr));
        enfileirou_zero=true;
    }
    for(size_t s=0u;s<arena_moe.blocos.size();++s) {
        HIPR(hipMemsetAsync(arena_moe.blocos[s].ptr_gpu,0,arena_moe.bytes_alocados[s],nullptr));
        enfileirou_zero=true;
    }
    if(enfileirou_zero) {
        HIPR(hipDeviceSynchronize());
    }
    const auto a2=std::chrono::steady_clock::now();
    const size_t arenas_iniciais=r.arenas.size()+arena_i8_bruta.blocos.size()+arena_moe.blocos.size();
    std::printf("bancos alocados=%zu arenas=%zu bytes=%llu (%.2f GiB) alocacao=%.0fms zerar=%.0fms\n",r.bancos.size(),
                arenas_iniciais,(unsigned long long)bytes,bytes/1073741824.0,
                std::chrono::duration<double,std::milli>(a1-a0).count(),
                std::chrono::duration<double,std::milli>(a2-a1).count());
    const auto c=carregar_pesos(r.plano,r.o.pesos);
    std::printf("carga shards=%llu tensores=%llu (int8=%llu mxfp4=%llu mxfp4_densa=%llu bruto=%llu) ausentes=%llu sem_banco=%llu lidos=%.3fGB "
                "gpu=%.3fGB tempo=%.1fs (%.2f GB/s read)\n",(unsigned long long)c.shards,(unsigned long long)c.tensores,
                (unsigned long long)c.int8,(unsigned long long)c.mxfp4,(unsigned long long)c.mxfp4_densa,(unsigned long long)c.bruto,
                (unsigned long long)c.tensores_ausentes,(unsigned long long)c.tensores_sem_banco,c.bytes_lidos/1e9,
                c.bytes_gpu/1e9,c.segundos,c.segundos>0 ? c.bytes_lidos/1e9/c.segundos : 0.0);
    if(c.tensores_ausentes) throw std::runtime_error("load: "+std::to_string(c.tensores_ausentes)+
                                                     " tensors in missing or truncated shards in "+r.o.pesos);
    {
        struct ItemBitpack {
            size_t pos=0;
            uint32_t bytes_comp=0;
            uint64_t bytes_alinhados256=0;
            void* tmp_dev=nullptr;
        };
        std::vector<ItemBitpack> itens_bp;
        size_t qtd_bp=0u;
        uint64_t logico_bp=0u,comp_bp=0u,aloc_bp=0u;
        try {
            for(size_t pos=0;pos<indices.size();++pos) {
                auto& b=r.plano.bancos[indices[pos]];
                if(!eh_bitpack_int8(b)) continue;
                if(b.nome.size()<=8 || b.nome.compare(b.nome.size()-8,8,".bitpack")!=0)
                    throw std::runtime_error("bitpack_int8_residente: unexpected bank name "+b.nome);
                const std::string nome_orig=b.nome.substr(0,b.nome.size()-8)+".peso";
                const auto& b_orig=r.plano.bancos.at(r.plano.exigir(nome_orig));
                uint32_t lin_bp=0u,col_bp=0u,passo_bp=0u,cls_bp=0u;
                if(!descrever_banco_bitpack_int8(b_orig,lin_bp,col_bp,passo_bp,cls_bp) || !b_orig.endereco)
                    throw std::runtime_error("bitpack_int8_residente: invalid INT8 source bank "+nome_orig);
                auto comp=bitpack_int8_lossless::comprimir_um_banco_bitpack_int8_hip(
                    reinterpret_cast<const int8_t*>(b_orig.endereco),lin_bp,col_bp,passo_bp,b.nome);
                itens_bp.push_back({pos,comp.bytes_comp,uint64_t(comp.bytes_alinhados256),comp.ptr_dev});
                logico_bp+=uint64_t(lin_bp)*uint64_t(col_bp);
                comp_bp+=comp.bytes_comp;
                aloc_bp+=uint64_t(comp.bytes_alinhados256);
                ++qtd_bp;
            }
            if(aloc_bp) {
                std::vector<size_t> ord_bp(itens_bp.size());
                std::vector<uint64_t> tam_bp(itens_bp.size());
                for(size_t k=0u;k<itens_bp.size();++k) { ord_bp[k]=k; tam_bp[k]=itens_bp[k].bytes_alinhados256; }
                std::vector<uint64_t> end_bp;
                empacotar_fatias_arena_residente(ord_bp,tam_bp,"residente:arena_bp",
                                                 r.arenas,nullptr,end_bp,bytes_acum_perm,
                                                 FATIA_ARENA_RESIDENTE_GERAL,PISO_SUPERFATIA_SEG3,
                                                 /*preferirSegmento0=*/false,0ull);
                for(size_t k=0u;k<itens_bp.size();++k) {
                    auto& it=itens_bp[k];
                    auto& b=r.plano.bancos[indices[it.pos]];
                    const uint64_t novo_end=end_bp[k];
                    HIPR(hipMemcpy(reinterpret_cast<void*>(novo_end),it.tmp_dev,size_t(it.bytes_alinhados256),hipMemcpyDefault));
                    HIPR(hipFree(it.tmp_dev));
                    it.tmp_dev=nullptr;
                    r.bancos[it.pos]={novo_end,it.bytes_alinhados256};
                    b.endereco=novo_end;
                    b.bytes_bitpack_int8=it.bytes_comp;
                    bytes+=it.bytes_alinhados256;
                }
                HIPR(hipDeviceSynchronize());
                std::printf("RESULTADO bitpack_int8_residente bancos=%zu logico_bytes=%llu comp_bytes=%llu "
                            "alocado_bytes=%llu bpw=%.3f erros_roundtrip=0\n",
                            qtd_bp,(unsigned long long)logico_bp,(unsigned long long)comp_bp,(unsigned long long)aloc_bp,
                            logico_bp ? (8.0*double(comp_bp)/double(logico_bp)) : 0.0);
            }
        } catch(...) {
            for(auto& it:itens_bp) if(it.tmp_dev) (void)hipFree(it.tmp_dev);
            throw;
        }
    }
    if(r.o.mxfp4_delta_e8m0) {
        constexpr uint64_t BYTES_BRUTOS_MOE =
            uint64_t(dimensoes_modelo::MOE_LINHAS_ROTEADOR) *
            (uint64_t(dimensoes_modelo::MOE_INTERMEDIARIO) * uint64_t(dimensoes_modelo::OCULTO) / 32ull);
        constexpr uint32_t NUM_SB_MOE_ESPERADO =
            mxfp4_delta_e8m0::contar_superblocos_delta_e8m0(uint32_t(BYTES_BRUTOS_MOE));
        struct ItemComp {
            size_t pos=0;
            uint32_t bytes_comp=0;
            uint64_t bytes_alinhados256=0;
            bool comprimido=false;
        };
        std::vector<ItemComp> itens;
        size_t qtd_moe=0u,qtd_densa_comp=0u,qtd_densa_bruta=0u;
        uint64_t bruto_moe=0u,comp_moe=0u,aloc_moe=0u;
        for(size_t pos=0;pos<indices.size();++pos) {
            auto& b=r.plano.bancos[indices[pos]];
            if(eh_moe_delta(b)) {
                auto comp=mxfp4_delta_e8m0::comprimir_um_banco_moe_delta_e8m0_hip<NUM_SB_MOE_ESPERADO>(
                    reinterpret_cast<const uint8_t*>(b.endereco),uint32_t(b.bytes),b.nome);
                if(comp.bytes_alinhados256>=b.bytes) {
                    (void)hipFree(comp.ptr_dev);
                    throw std::runtime_error("delta_e8m0_residente: MoE bank without a net byte reduction ("+
                                             std::to_string(comp.bytes_alinhados256)+" >= "+std::to_string(b.bytes)+
                                             "): "+b.nome);
                }
                void* ptr_tmp=comp.ptr_dev;
                try {
                    HIPR(hipMemcpy(reinterpret_cast<void*>(b.endereco),ptr_tmp,size_t(comp.bytes_alinhados256),
                                   hipMemcpyDeviceToDevice));
                    HIPR(hipFree(ptr_tmp));
                } catch(...) {
                    (void)hipFree(ptr_tmp);
                    throw;
                }
                itens.push_back({pos,comp.bytes_comp,comp.bytes_alinhados256,true});
                bruto_moe+=b.bytes;
                comp_moe+=comp.bytes_comp;
                aloc_moe+=comp.bytes_alinhados256;
                ++qtd_moe;
            } else if(eh_densa_delta(b)) {
                const uint64_t fisicos_atuais=alinhar256(b.bytes);
                auto comp=comprimir_um_banco_densa_delta_e8m0_hip(
                    reinterpret_cast<const uint8_t*>(b.endereco),uint32_t(b.bytes),fisicos_atuais,b.nome);
                bruto_moe+=fisicos_atuais;
                if(comp.ptr_dev!=nullptr) {
                    void* ptr_tmp=comp.ptr_dev;
                    try {
                        HIPR(hipMemcpy(reinterpret_cast<void*>(b.endereco),ptr_tmp,size_t(comp.bytes_alinhados256),
                                       hipMemcpyDeviceToDevice));
                        HIPR(hipFree(ptr_tmp));
                    } catch(...) {
                        (void)hipFree(ptr_tmp);
                        throw;
                    }
                    itens.push_back({pos,comp.bytes_comp,comp.bytes_alinhados256,true});
                    comp_moe+=comp.bytes_comp;
                    aloc_moe+=comp.bytes_alinhados256;
                    ++qtd_densa_comp;
                } else {
                    itens.push_back({pos,uint32_t(b.bytes),fisicos_atuais,false});
                    comp_moe+=b.bytes;
                    aloc_moe+=fisicos_atuais;
                    ++qtd_densa_bruta;
                }
            }
        }
        if(aloc_moe) {
            std::vector<size_t> ord_comp(itens.size());
            std::vector<uint64_t> tam_comp(itens.size());
            for(size_t k=0u;k<itens.size();++k) { ord_comp[k]=k; tam_comp[k]=itens[k].bytes_alinhados256; }
            std::vector<uint64_t> end_comp;
            empacotar_fatias_arena_residente(ord_comp,tam_comp,"residente:arena_comp_seg3",
                                             r.arenas,nullptr,end_comp,bytes_acum_perm,
                                             FATIA_ARENA_RESIDENTE_GERAL,PISO_SUPERFATIA_SEG3,
                                             /*preferirSegmento0=*/false,0ull);
            for(size_t k=0u;k<itens.size();++k) {
                auto& it=itens[k];
                auto& b=r.plano.bancos[indices[it.pos]];
                const uint64_t novo_end=end_comp[k];
                HIPR(hipMemcpy(reinterpret_cast<void*>(novo_end),reinterpret_cast<const void*>(b.endereco),
                               size_t(it.bytes_alinhados256),hipMemcpyDeviceToDevice));
                if(it.comprimido) {
                    r.bancos[it.pos]={novo_end,it.bytes_alinhados256};
                    b.endereco=novo_end;
                    b.bytes_delta_e8m0=it.bytes_comp;
                    bytes-=b.bytes;
                    bytes+=it.bytes_alinhados256;
                } else {
                    r.bancos[it.pos]={novo_end,b.bytes};
                    b.endereco=novo_end;
                    b.bytes_delta_e8m0=0u;
                }
            }
            HIPR(hipDeviceSynchronize());
        }
        arena_moe.liberar();
        std::printf("RESULTADO delta_e8m0_residente bancos=%zu bancos_densos_comp=%zu bancos_densos_brutos=%zu "
                    "bruto_bytes=%llu comp_bytes=%llu alocado_bytes=%llu vram_liberada_gib=%.3f erros_roundtrip=0\n",
                    qtd_moe,qtd_densa_comp,qtd_densa_bruta,(unsigned long long)bruto_moe,(unsigned long long)comp_moe,
                    (unsigned long long)aloc_moe,(double(bruto_moe)-double(aloc_moe))/1073741824.0);
    }
    if(total_i8_bruto) {
        struct ItemP6B {
            size_t pos=0;
            uint64_t bytes_comp=0;
            uint64_t bytes_alinhados256=0;
            bool comprimido=false;
        };
        std::vector<ItemP6B> itens_p6b;
        size_t qtd_p6b_comp=0u,qtd_p6b_bruto=0u;
        uint64_t bruto_p6b=0u,comp_p6b=0u,aloc_p6b=0u;
        for(size_t pos=0;pos<indices.size();++pos) {
            auto& b=r.plano.bancos[indices[pos]];
            uint32_t lin=0u,col=0u,passo=0u;
            if(!descrever_banco_int8_6b_patch(b,lin,col,passo)) continue;
            const uint64_t fisicos_atuais=alinhar256(b.bytes);
            auto comp=int8_6b_patch_lossless::comprimir_um_banco_int8_6b_patch_hip(
                reinterpret_cast<const int8_t*>(b.endereco),lin,col,passo,fisicos_atuais,b.nome);
            bruto_p6b+=fisicos_atuais;
            if(comp.ptr_dev!=nullptr) {
                void* ptr_tmp=comp.ptr_dev;
                try {
                    HIPR(hipMemcpy(reinterpret_cast<void*>(b.endereco),ptr_tmp,size_t(comp.bytes_alinhados256),
                                   hipMemcpyDeviceToDevice));
                    HIPR(hipFree(ptr_tmp));
                } catch(...) {
                    (void)hipFree(ptr_tmp);
                    throw;
                }
                itens_p6b.push_back({pos,comp.bytes_comp,comp.bytes_alinhados256,true});
                comp_p6b+=comp.bytes_comp;
                aloc_p6b+=comp.bytes_alinhados256;
                ++qtd_p6b_comp;
            } else {
                itens_p6b.push_back({pos,b.bytes,fisicos_atuais,false});
                comp_p6b+=b.bytes;
                aloc_p6b+=fisicos_atuais;
                ++qtd_p6b_bruto;
            }
        }
        auto prioridade_quente_p6b = [&](size_t idxItem) noexcept -> int {
            const std::string& nm = r.plano.bancos[indices[itens_p6b[idxItem].pos]].nome;
            if(nm.find("hc_down.") != std::string::npos) return 0;
            if(nm.find(".moe.shared_") != std::string::npos) return 1;
            if(nm.find(".out_proj.") != std::string::npos || nm.find(".o_proj.") != std::string::npos) return 2;
            if(nm.find(".qsa.") != std::string::npos) return 3;
            if(nm.find(".gdn.in_proj") != std::string::npos) return 4;
            return 5;
        };
        if(qtd_p6b_comp == 0u) {
            if(!itens_p6b.empty() && fatias_seg0_usadas < MAX_FATIAS_QUENTES_SEG0_RESIDENTE &&
               bytes_alocados_seg0 < teto_perm_seg0) {
                std::vector<size_t> ord_p6b(itens_p6b.size());
                std::vector<uint64_t> tam_p6b(itens_p6b.size());
                for(size_t k=0u;k<itens_p6b.size();++k) { ord_p6b[k]=k; tam_p6b[k]=itens_p6b[k].bytes_alinhados256; }
                std::stable_sort(ord_p6b.begin(), ord_p6b.end(), [&](size_t a, size_t b) {
                    return prioridade_quente_p6b(a) < prioridade_quente_p6b(b);
                });
                std::vector<size_t> ord_p6b_seg0, ord_p6b_resto;
                constexpr int PRIO_MAX_P6B_SEG0 = (dimensoes_modelo::OCULTO <= 2048) ? 4 : 1;
                particionar_candidatos_seg0_residente(
                    ord_p6b, tam_p6b,
                    [&](size_t k) noexcept { return prioridade_quente_p6b(k) <= PRIO_MAX_P6B_SEG0; },
                    teto_perm_seg0, fatias_seg0_usadas, bytes_alocados_seg0,
                    ord_p6b_seg0, ord_p6b_resto);
                if(!ord_p6b_seg0.empty()) {
                    pre_reserva_seg0_p6b.liberar();
                    std::vector<uint64_t> end_p6b_seg0;
                    const size_t arenas_antes = r.arenas.size();
                    const uint64_t acum_antes = bytes_acum_perm;
                    empacotar_fatias_arena_residente(ord_p6b_seg0,tam_p6b,"residente:arena_i8_seg0",
                                                     r.arenas,nullptr,end_p6b_seg0,bytes_acum_perm,
                                                     FATIA_QUENTE_SEG0,0ull,/*preferirSegmento0=*/true,0ull);
                    fatias_seg0_usadas += (r.arenas.size() - arenas_antes);
                    bytes_alocados_seg0 += (bytes_acum_perm - acum_antes);
                    for(size_t k : ord_p6b_seg0) {
                        auto& it = itens_p6b[k];
                        auto& b = r.plano.bancos[indices[it.pos]];
                        const uint64_t novo_end = end_p6b_seg0[k];
                        HIPR(hipMemcpy(reinterpret_cast<void*>(novo_end),reinterpret_cast<const void*>(b.endereco),
                                       size_t(it.bytes_alinhados256),hipMemcpyDeviceToDevice));
                        r.bancos[it.pos] = {novo_end, b.bytes};
                        b.endereco = novo_end;
                        b.bytes_int8_p6b = 0u;
                    }
                    HIPR(hipDeviceSynchronize());
                }
            }
            pre_reserva_seg0_p6b.liberar();
            for(size_t s=0u;s<arena_i8_bruta.blocos.size();++s) {
                r.arenas.push_back(arena_i8_bruta.blocos[s]);
                bytes_acum_perm+=arena_i8_bruta.bytes_alocados[s];
            }
            arena_i8_bruta.blocos.clear();
            arena_i8_bruta.bytes_alocados.clear();
        } else if(aloc_p6b) {
            std::vector<size_t> ord_p6b(itens_p6b.size());
            std::vector<uint64_t> tam_p6b(itens_p6b.size());
            for(size_t k=0u;k<itens_p6b.size();++k) { ord_p6b[k]=k; tam_p6b[k]=itens_p6b[k].bytes_alinhados256; }
            std::stable_sort(ord_p6b.begin(), ord_p6b.end(), [&](size_t a, size_t b) {
                return prioridade_quente_p6b(a) < prioridade_quente_p6b(b);
            });
            std::vector<size_t> ord_p6b_seg0, ord_p6b_seg3;
            if(fatias_seg0_usadas < MAX_FATIAS_QUENTES_SEG0_RESIDENTE && bytes_alocados_seg0 < teto_perm_seg0) {
                constexpr int PRIO_MAX_P6B_SEG0 = (dimensoes_modelo::OCULTO <= 2048) ? 4 : 1;
                particionar_candidatos_seg0_residente(
                    ord_p6b, tam_p6b,
                    [&](size_t k) noexcept { return prioridade_quente_p6b(k) <= PRIO_MAX_P6B_SEG0; },
                    teto_perm_seg0, fatias_seg0_usadas, bytes_alocados_seg0,
                    ord_p6b_seg0, ord_p6b_seg3);
            } else {
                ord_p6b_seg3 = ord_p6b;
            }
            pre_reserva_seg0_p6b.liberar();
            std::vector<uint64_t> end_p6b(itens_p6b.size(), 0ull);
            if(!ord_p6b_seg0.empty()) {
                std::vector<uint64_t> end_p6b_seg0;
                const size_t arenas_antes = r.arenas.size();
                const uint64_t acum_antes = bytes_acum_perm;
                empacotar_fatias_arena_residente(ord_p6b_seg0,tam_p6b,"residente:arena_i8_p6b_seg0",
                                                 r.arenas,nullptr,end_p6b_seg0,bytes_acum_perm,
                                                 FATIA_QUENTE_SEG0,0ull,/*preferirSegmento0=*/true,0ull);
                fatias_seg0_usadas += (r.arenas.size() - arenas_antes);
                bytes_alocados_seg0 += (bytes_acum_perm - acum_antes);
                for(size_t k : ord_p6b_seg0) end_p6b[k] = end_p6b_seg0[k];
            }
            if(!ord_p6b_seg3.empty()) {
                std::vector<uint64_t> end_p6b_seg3;
                empacotar_fatias_arena_residente(ord_p6b_seg3,tam_p6b,"residente:arena_i8_p6b_seg3",
                                                 r.arenas,nullptr,end_p6b_seg3,bytes_acum_perm,
                                                 FATIA_ARENA_RESIDENTE_GERAL,PISO_SUPERFATIA_SEG3,
                                                 /*preferirSegmento0=*/false,0ull);
                for(size_t k : ord_p6b_seg3) end_p6b[k] = end_p6b_seg3[k];
            }
            for(size_t k=0u;k<itens_p6b.size();++k) {
                auto& it=itens_p6b[k];
                auto& b=r.plano.bancos[indices[it.pos]];
                const uint64_t novo_end=end_p6b[k];
                HIPR(hipMemcpy(reinterpret_cast<void*>(novo_end),reinterpret_cast<const void*>(b.endereco),
                               size_t(it.bytes_alinhados256),hipMemcpyDeviceToDevice));
                if(it.comprimido) {
                    r.bancos[it.pos]={novo_end,it.bytes_alinhados256};
                    b.endereco=novo_end;
                    b.bytes_int8_p6b=it.bytes_comp;
                    bytes-=b.bytes;
                    bytes+=it.bytes_alinhados256;
                } else {
                    r.bancos[it.pos]={novo_end,b.bytes};
                    b.endereco=novo_end;
                    b.bytes_int8_p6b=0u;
                }
            }
            HIPR(hipDeviceSynchronize());
            arena_i8_bruta.liberar();
        }
        arena_i8_bruta.liberar();
        std::printf("RESULTADO int8_6b_patch_residente bancos_comp=%zu bancos_brutos=%zu bruto_bytes=%llu "
                    "comp_bytes=%llu alocado_bytes=%llu vram_liberada_mib=%.2f erros_roundtrip=0\n",
                    qtd_p6b_comp,qtd_p6b_bruto,(unsigned long long)bruto_p6b,(unsigned long long)comp_p6b,
                    (unsigned long long)aloc_p6b,(double(bruto_p6b)-double(aloc_p6b))/1048576.0);
    }
    std::printf("RESULTADO seg0_residente orcamento_mib=%.1f pesos_alocados_mib=%.1f fatia_max_mib=%.1f\n",
                double(orcamento_pesos_seg0)/1048576.0,double(bytes_alocados_seg0)/1048576.0,
                double(FATIA_QUENTE_SEG0)/1048576.0);
    std::printf("RESULTADO load bancos_peso=%zu bancos_bytes=%llu tempo_total=%.1fs\n",r.bancos.size(),
                (unsigned long long)bytes,std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count());
    std::fflush(stdout);
#endif
}

/**
 * Uma troca do motor (pedido `motor`): pipes, ciclo da DLL e memória.
 *
 * @param r residente
 * @param pedido {"comando":"motor","dll":…,"argv":[dll,chave=valor…],"erros":<stderr da captura>,"rotulo":…}
 * @param canal canal de controle (respostas `recusa`, `conectar` e `fim`)
 * @return bool true se o canal de controle seguiu aberto após a resposta; false se o cliente fechou o canal ao final
 * @throws std::runtime_error: falha de preparação (pipes, arquivo, conexão) ou de SetStdHandle; quem chama
 *   responde `erro` e contamina o residente
 * @llmdoc O arquivo de stderr já existe (o medidor o cria, como no processo novo) e é aberto para escrita com
 *   compartilhamento de leitura e escrita. argv[0] do pedido vira o caminho da DLL. Erro real (falha do ciclo da DLL,
 *   motor com código ≠ 0, DLL que não descarrega, erro HIP) contamina o residente. A resposta `fim` leva a lista "memoria" com as medidas de memoria_processo.h em
 *   antes_troca, antes_carregar_dll, apos_motor (motor retornou, DLL carregada), apos_descarregar_dll e depois_troca;
 *   o motor escreve as fronteiras internas (MEMORIA_TROCA) no stderr da captura. O juiz faz as diferenças.
 *   Se o cliente fechar o canal de controle depois de a troca já concluir limpa (`!r.contaminado`), devolve `false`
 *   sem contaminar os pesos para que o laço principal reabra o canal em `manter_vivo=1`.
 */
bool atender_motor(Residente& r,const json::Valor& pedido,CanalControle& canal) {
    const uint32_t troca=++r.trocas;
    const auto recusar=[&](const std::string& motivo,const std::string& extra) {
        canal.escrever("{\"etapa\":\"recusa\",\"troca\":"+std::to_string(troca)+",\"motivo\":"+texto_JSON(motivo)+extra+"}");
    };
    if(r.contaminado) { recusar("resident contaminated: "+r.motivo,""); return true; }
    const std::string dll=pedido["dll"].str(),erros=pedido["erros"].str(),rotulo=pedido["rotulo"].str();
    const auto& lista=pedido["argv"];
    if(lista.tipo!=json::Valor::Tipo::LISTA || lista.lista.size()<2) { recusar("request without argv",""); return true; }
    std::vector<std::string> argumentos{dll};
    for(size_t i=1;i<lista.lista.size();++i) argumentos.push_back(lista.lista[i].str());
    if(r.o.mxfp4_delta_e8m0) {
        const auto tem=[&](const char* prefixo) {
            return std::any_of(argumentos.begin()+1,argumentos.end(),[&](const std::string& a) { return a.rfind(prefixo,0)==0; });
        };
        if(!tem("serve_lote=") || !(tem("mxfp4_delta_e8m0=sim") || tem("mxfp4_delta_e8m0=1"))) {
            recusar("resident loaded with mxfp4_delta_e8m0=1 requires a serve_lote engine with mxfp4_delta_e8m0=sim","");
            return true;
        }
    }
    if(r.o.sem_npu) {
        if(std::find(argumentos.begin()+1,argumentos.end(),"prefill_NPU=nao")==argumentos.end()) {
            recusar("resident loaded with sem_npu=1 requires prefill_NPU=nao for every engine","");
            return true;
        }
        const bool tem_extra_npu=std::any_of(argumentos.begin()+1,argumentos.end(),[](const std::string& a) {
            return a.rfind("prefill_NPU_",0)==0 || a=="eco_mode=sim" || a=="eco_mode=1" || a=="eco_mode=true";
        });
        if(tem_extra_npu) {
            recusar("resident loaded with sem_npu=1 forbids prefill_NPU_* and eco_mode options","");
            return true;
        }
    } else {
        if(std::find(argumentos.begin()+1,argumentos.end(),"prefill_NPU=entrada")==argumentos.end()) {
            recusar("resident requires prefill_NPU=entrada for every engine","");
            return true;
        }
    }
    std::printf("EXCHANGE %u start label=%s dll=%s arguments=%zu\n",troca,rotulo.c_str(),dll.c_str(),argumentos.size());
    std::fflush(stdout);
    std::string memoria="["+memoria_JSON("antes_troca",medir_memoria_processo(r.luid));
    const auto medir=[&](const char* etapa) { memoria+=","+memoria_JSON(etapa,medir_memoria_processo(r.luid)); };
    std::vector<char*> argv;
    for(auto& a:argumentos) argv.push_back(a.data());
    argv.push_back(nullptr);
    const InterfaceMotor i{uint32_t(r.bancos.size()),r.bancos.data(),int32_t(argumentos.size()),argv.data(),0,0,0};
#if defined(_WIN32)
    const std::wstring base=L"\\\\.\\pipe\\mk395-residente-"+std::to_wstring(GetCurrentProcessId())+L"-"+std::to_wstring(troca);
    PipeTroca entrada(base+L"-entrada",PIPE_ACCESS_INBOUND),saida(base+L"-saida",PIPE_ACCESS_OUTBOUND);
    HANDLE arquivo=CreateFileW(largo(erros).c_str(),GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE,nullptr,OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL,nullptr);
    if(arquivo==INVALID_HANDLE_VALUE) falha_win32("CreateFileW(exchange stderr "+erros+")");
    const std::unique_ptr<void,decltype(&CloseHandle)> arquivo_dono(arquivo,&CloseHandle);
    LARGE_INTEGER tamanho{};
    if(!GetFileSizeEx(arquivo,&tamanho) || tamanho.QuadPart!=0) throw std::runtime_error("exchange stderr is not empty: "+erros);
    canal.escrever("{\"etapa\":\"conectar\",\"troca\":"+std::to_string(troca)+",\"entrada\":"+texto_JSON(entrada.nome())+
                   ",\"saida\":"+texto_JSON(saida.nome())+"}");
    entrada.conectar(PRAZO_CONEXAO_MS);
    saida.conectar(PRAZO_CONEXAO_MS);
    const HANDLE copias[3]={duplicar(entrada.handle()),duplicar(saida.handle()),duplicar(arquivo)};
    const ResultadoDLL d=rodar_motor_dll(largo(dll),copias,i,medir);
#else
    const std::string base=(diretorio_runtime_napkin()/("mk395-residente-"+std::to_string(pid_processo_atual())+"-"+std::to_string(troca))).string();
    PipeTroca entrada(base+"-entrada.sock"),saida(base+"-saida.sock");
    const int arq_fd=::open(erros.c_str(),O_WRONLY|O_CLOEXEC);
    if(arq_fd<0) falha_posix("open(exchange stderr "+erros+")");
    struct FecharFd { int fd; ~FecharFd() { if(fd>=0) ::close(fd); } } arquivo_dono{arq_fd};
    struct stat st{};
    if(::fstat(arq_fd,&st)!=0 || st.st_size!=0) throw std::runtime_error("exchange stderr is not empty: "+erros);
    canal.escrever("{\"etapa\":\"conectar\",\"troca\":"+std::to_string(troca)+",\"entrada\":"+texto_JSON(entrada.nome())+
                   ",\"saida\":"+texto_JSON(saida.nome())+"}");
    entrada.conectar(PRAZO_CONEXAO_MS);
    saida.conectar(PRAZO_CONEXAO_MS);
    const int copias[3]={duplicar(entrada.fd()),duplicar(saida.fd()),duplicar(arq_fd)};
    struct GuardaTrocaAtiva {
        GuardaTrocaAtiva() noexcept { g_em_troca_ativa_residente=1; }
        ~GuardaTrocaAtiva() noexcept { g_em_troca_ativa_residente=0; }
    } guarda_troca_ativa;
    const ResultadoDLL d=rodar_motor_dll(dll,copias,i,medir);
#endif
    const hipError_t sincronizacao=hipDeviceSynchronize();
    if(sincronizacao!=hipSuccess) {  // sem medir com o dispositivo em erro
        r.contaminar(std::string("HIP error after the exchange: ")+hipGetErrorString(sincronizacao));
        try {
            canal.escrever("{\"etapa\":\"fim\",\"troca\":"+std::to_string(troca)+",\"rotulo\":"+texto_JSON(rotulo)+
                           ",\"codigo\":"+std::to_string(d.codigo)+",\"falha\":"+texto_JSON(d.falha)+
                           ",\"contaminado\":true,\"motivo\":"+texto_JSON(r.motivo)+"}");
        } catch(const std::exception&) {
            return false;
        }
        return true;
    }
    medir("depois_troca");
    memoria+="]";
    // `CODIGO_ERRO_HOST_LIMPO` já garante verificação HIP/sessão/E3 na thread do motor e `hipDeviceSynchronize()`
    // acima confirmou a saúde global do dispositivo sem consultar `hipGetLastError()` thread-local desta thread.
    const bool erro_host_limpo=(d.codigo==CODIGO_ERRO_HOST_LIMPO && d.falha.empty() && d.descarregado);
    if(!d.falha.empty()) r.contaminar("exchange "+std::to_string(troca)+": "+d.falha);
    if(!d.executou && d.falha.empty()) r.contaminar("exchange "+std::to_string(troca)+" without engine execution");
    if(d.codigo!=0 && !erro_host_limpo) r.contaminar("engine of exchange "+std::to_string(troca)+" ended with code "+std::to_string(d.codigo));
    if(!d.descarregado) r.contaminar("engine DLL still loaded after FreeLibrary");
    if(erro_host_limpo) {
        std::printf("EXCHANGE %u host-only failure (code=%d), GPU healthy, resident weights kept\n",troca,d.codigo);
        std::fflush(stdout);
    }
    char numeros[400];
    std::snprintf(numeros,sizeof numeros,"\"codigo\":%d,\"executou\":%s,\"descarregado\":%s,\"s_carregar_dll\":%.3f,"
                  "\"s_motor\":%.3f,\"s_descarregar_dll\":%.3f",
                  d.codigo,d.executou ? "true" : "false",d.descarregado ? "true" : "false",d.s_carregar,d.s_motor,
                  d.s_descarregar);
    const std::string resposta_fim=
        "{\"etapa\":\"fim\",\"troca\":"+std::to_string(troca)+",\"rotulo\":"+texto_JSON(rotulo)+","+numeros+
        ",\"memoria\":"+memoria+",\"pronto\":"+memoria_JSON("pronto",r.pronto)+
        ",\"falha\":"+texto_JSON(d.falha)+",\"contaminado\":"+(r.contaminado ? "true" : "false")+
        ",\"motivo\":"+texto_JSON(r.motivo)+"}";
    if(!r.contaminado) {
        try {
            canal.escrever(resposta_fim);
        } catch(const std::exception& e) {
            // A troca já concluiu limpa (hipDeviceSynchronize OK, DLL descarregada e !r.contaminado):
            // desconexão tardia do cliente no canal de controle (ex.: EPIPE no POSIX) não corrompe os pesos.
            std::printf("EXCHANGE %u finished cleanly (client closed control before final reply: %s); resident weights kept\n",
                        troca,e.what());
            std::fflush(stdout);
            return false;
        }
        return true;
    }
    try {
        canal.escrever(resposta_fim);
    } catch(const std::exception&) {
        return false;
    }
    return true;
}

/**
 * Resposta do pedido `estado`.
 *
 * @param r residente
 * @return std::string linha JSON
 * @llmdoc Trocas, regime (manter_vivo, gdn_mxfp4, mxfp4_delta_e8m0,
 *   npu_xrt_disponivel), contaminação e a memória de quando o residente ficou pronto.
 */
std::string estado_JSON(const Residente& r) {
    return "{\"etapa\":\"estado\",\"trocas\":"+std::to_string(r.trocas)+",\"manter_vivo\":"+(r.o.manter_vivo ? "true" : "false")+
           ",\"gdn_mxfp4\":"+(r.o.gdn_mxfp4 ? "true" : "false")+",\"gdn_mxfp4_modo\":"+std::to_string(r.o.gdn_mxfp4)+",\"mxfp4_delta_e8m0\":"+(r.o.mxfp4_delta_e8m0 ? "true" : "false")+",\"sem_npu\":"+(r.o.sem_npu ? "true" : "false")+",\"npu_xrt_disponivel\":"+(r.npu_xrt_disponivel ? "true" : "false")+",\"contaminado\":"+(r.contaminado ? "true" : "false")+",\"pronto\":"+
           memoria_JSON("pronto",r.pronto)+"}";
}

}  // namespace

/**
 * Residente: carga única e trocas em uma sessão normal ou em sessões sucessivas explicitamente persistentes.
 *
 * @param argc número de argumentos
 * @param argv ver o cabeçalho
 * @return int 0 = encerrado limpo; 1 = encerrado contaminado; 2 = erro (carga, canal ou exceção)
 * @llmdoc O canal só é criado depois da carga: o cliente que consegue abri-lo já tem o residente pronto.
 *   Pedido malformado ou falha de preparação de uma troca contamina o residente e responde `erro`, sem sair do laço.
 *   Sem manter_vivo, fechar o canal preserva o encerramento histórico. Com manter_vivo=1, EOF entre operações
 *   concluídas mantém os bancos e reabre o mesmo canal para uma sessão. Erro, contaminação ou interrupção de
 *   protocolo retêm o processo sem aceitar sessão nova; somente recuperação explícita pode liberá-lo.
 */
int main(int argc,char** argv) {
    try {
#if defined(_WIN32)
        (void)argc;(void)argv;
        if(!CRT_em_UTF8()) throw std::runtime_error("the C runtime does not support the UTF-8 locale");
        const auto o=ler_opcoes(argumentos_UTF8());
#else
        const auto o=ler_opcoes({argv+1,argv+argc});
#endif
        Residente r;
        r.o=o;
        std::printf("resident start pid=%lu controle=%s pesos=%s cabecalhos=%s gdn_mxfp4=%d mxfp4_delta_e8m0=%d sem_npu=%d\n",pid_processo_atual(),
                    o.controle.c_str(),o.pesos.c_str(),o.cabecalhos.c_str(),int(o.gdn_mxfp4),int(o.mxfp4_delta_e8m0),int(o.sem_npu));
        std::fflush(stdout);
#if defined(_WIN32)
        for(const wchar_t* presa:DLL_PRESAS)
            if(!LoadLibraryW(presa)) falha_win32("LoadLibraryW("+estreito(presa)+") to pin the DLL between exchanges");
        if(o.sem_npu) {
            r.npu_xrt_disponivel=false;
        } else {
            if(!LoadLibraryW(NOME_DLL_XRT))
                falha_win32("LoadLibraryW("+estreito(NOME_DLL_XRT)+"): NPU XRT runtime is mandatory on Windows (or pass --no-npu)");
            r.npu_xrt_disponivel=true;
        }
#else
        {
            const std::string soname_hip="libhiprtc.so."+std::to_string(HIP_VERSION_MAJOR);
            const char* candidatos[]={soname_hip.c_str(),"libhiprtc.so.7","libhiprtc.so.6","libhiprtc.so"};
            void* hiprtc_h=nullptr;
            for(const char* cand:candidatos) {
                hiprtc_h=::dlopen(cand,RTLD_NOW|RTLD_GLOBAL);
                if(hiprtc_h) break;
            }
            if(!hiprtc_h) {
                const char* err=::dlerror();
                throw std::runtime_error(std::string("dlopen(")+soname_hip+"/libhiprtc.so) to pin between exchanges failed: "+(err ? err : "unknown error"));
            }
        }
        if(o.sem_npu) {
            r.npu_xrt_disponivel=false;
        } else {
            const int npu=::open("/dev/accel/accel0",O_RDWR|O_CLOEXEC);
            if(npu<0) throw std::runtime_error(std::string("NPU required: cannot open /dev/accel/accel0 (or pass --no-npu): ")+std::strerror(errno));
            ::close(npu);
            r.npu_xrt_disponivel=true;
        }
#endif
        carregar(r);
        auto canal=std::make_unique<CanalControle>(o.controle);
#if !defined(_WIN32)
        instalar_tratadores_sinais_posix(canal->caminho());
#endif
        r.luid=luid_do_dispositivo();
        r.pronto=medir_memoria_processo(r.luid);
#if defined(_WIN32)
        const std::string controle_log="\\\\.\\pipe\\"+o.controle;
#else
        const std::string controle_log=canal->caminho();
#endif
        std::printf("RESIDENTE pronto controle=%s gdn_mxfp4=%d mxfp4_delta_e8m0=%d npu_xrt=%d %s\n",controle_log.c_str(),
                    int(o.gdn_mxfp4),int(o.mxfp4_delta_e8m0),int(r.npu_xrt_disponivel),memoria_linha("pronto",r.pronto).c_str());
        std::fflush(stdout);
        bool encerrar=false;
        bool encerrar_por_sinal=false;
        try {
            do {
#if defined(_WIN32)
                canal->aceitar();
                for(std::string linha;!encerrar && canal->ler_linha(linha);) {
#else
                if(!canal->aceitar(&g_sinal_encerrar_residente)) { encerrar=true; encerrar_por_sinal=true; break; }
                for(std::string linha;!encerrar && !g_sinal_encerrar_residente && canal->ler_linha(linha,&g_sinal_encerrar_residente);) {
#endif
                    std::printf("controle <- %s\n",linha.c_str());std::fflush(stdout);
                    try {
                        const json::Valor pedido=json::analisar(linha);
                        const std::string comando=pedido["comando"].str();
                        if(comando=="estado") canal->escrever(estado_JSON(r));
                        else if(comando=="motor") {
                            if(!atender_motor(r,pedido,*canal)) break;
                        }
                        else if(comando=="encerrar") encerrar=true;
                        else throw std::runtime_error("unknown command: "+comando);
                    } catch(const std::exception& e) {
                        r.contaminar(std::string("request failed: ")+e.what());
                        try {
                            canal->escrever("{\"etapa\":\"erro\",\"motivo\":"+texto_JSON(e.what())+"}");
                        } catch(const std::exception&) {
                            break;
                        }
                    }
                }
#if !defined(_WIN32)
                if(g_sinal_encerrar_residente) { encerrar=true; encerrar_por_sinal=true; }
#endif
                if(o.manter_vivo && !encerrar) {
                    if(r.contaminado) {
                        std::printf("RESIDENTE retained contaminated without a new session motivo=%s\n",r.motivo.c_str());
                        std::fflush(stdout);
                        reter_processo_indefinidamente();
                        encerrar=true; encerrar_por_sinal=true;
                        break;
                    }
                    canal.reset();
                    canal=std::make_unique<CanalControle>(o.controle);
                    std::printf("RESIDENTE clean session ended weights kept trocas=%u\n",r.trocas);
                    std::fflush(stdout);
                }
            } while(o.manter_vivo && !encerrar);
        } catch(const std::exception& e) {
            if(o.manter_vivo) {
                r.contaminar(std::string("control interrupted: ")+e.what());
                std::printf("RESIDENTE retained control interrupted without a new session motivo=%s\n",r.motivo.c_str());
                std::fflush(stdout);
                reter_processo_indefinidamente();
                encerrar=true; encerrar_por_sinal=true;
            } else {
                throw;
            }
        }
        const uint32_t trocas=r.trocas;
        const bool contaminado=r.contaminado;
        r.liberar();
        std::printf("RESIDENTE ended trocas=%u contaminado=%d motivo=%s pedido_encerrar=%d\n",trocas,int(contaminado),
                    r.motivo.c_str(),int(encerrar));
        std::fflush(stdout);
        if(encerrar && !encerrar_por_sinal) canal->escrever("{\"etapa\":\"encerrado\",\"trocas\":"+std::to_string(trocas)+",\"contaminado\":"+
                                    (contaminado ? "true" : "false")+"}");
        return contaminado ? 1 : 0;
    } catch(const std::exception& e) {
        std::printf("RESULTADO resident failed with exception: %s\n",e.what());
        std::fflush(stdout);
        return 2;
    }
}
