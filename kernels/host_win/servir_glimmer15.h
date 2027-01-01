/**
 * Laço de atendimento `LOTE-MUX v1` (`serve_lote`) isolado para o Muse Glimmer 1.5 (`30B`, Meta), com suporte a
 * `1.048.576` (`1M`) tokens de contexto nativo, `100%` da NPU XDNA 2 (`--eco-mode` e co-processamento NPU+GPU),
 * proponente especulativo `DFlash2 T = 16` (`block_size = 16`), visão `ViT-G/14` (`50` camadas), `logprobs` FP64 GPU e
 * reaproveitamento de prefixo KV por vaga.
 *
 * Responsabilidades:
 * - separar o descritor de protocolo (`stdout`) dos logs de diagnóstico (`stderr`) sem poluir `LOTE-MUX v1`;
 * - analisar estritamente `argv` em modo fail-loud (`contexto=`, `serve_lote=`, `gdn_mxfp4=`, `mxfp4_delta_e8m0=`,
 *   `kv_cache=`, `lote_kv_paginas=`, `dflash2_pesos=`, `prefill_NPU_diretorio=`, `eco_mode=`, `torre_visao=`,
 *   `imagem_linhas_max=`, `lote_prefixo_reaproveitado=vaga`), validando `inspecionar_cabecalho_torre_vitg14_g15` já na
 *   partida e reservando `pesos_vit + scratch_pico_vit` na contabilidade própria da sessão (`orcamento_gpu_mb` e
 *   `consultar_livre_pool_host_unificado`);
 * - atender `entrar`, `imagem`, `bloco`, `bloco_lote` (`bloco_lote=1` -> `argmax_lote`), `passo`, `mtp_lote` (`1..16`
 *   tokens por passo!) e `fim` mantendo compatibilidade total com `napkin/server/motor/protocolo_lote.py` e propagando
 *   erros fatais do runtime HIP sem mascará-los.
 *
 * @package megakernel.host_win.glimmer15
 * @llmdoc Incluído por `tu_glimmer15.hip` (ou por `mk395_host.cpp` sob `-DMK395_MODELO_MUSE_GLIMMER_1_5`).
 */
#pragma once

#include "executor_glimmer15_hip.h"
#include "interface_glimmer15_abi.h"
#include "interface_motor.h"
#include "secao_pixels.h"

#if !defined(__HIP_DEVICE_COMPILE__)
#if defined(_WIN32)
#include "memoria_processo.h"
#include "secao_pixels_win32.h"
#else
#include "memoria_processo_posix.h"
#include "secao_pixels_posix.h"
#endif
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace megakernel::host_win::glimmer15 {

/** Opções validadas de `argv` do motor Muse Glimmer 1.5. */
struct OpcoesGlimmer15 {
    std::string pesos;
    std::string modo = "serve";
    uint32_t contexto = 131072u;
    uint32_t vagas = 1u;
    uint32_t gdn_mxfp4 = 0u;
    bool gdn_mxfp4_explicito = false;
    bool delta_e8m0 = true;
    bool delta_e8m0_explicito = false;
    std::string kv_cache = "fp8";
    uint32_t lote_kv_paginas = 0u;
    std::string dflash2_pesos;
    std::string torre_visao;
    uint32_t imagem_linhas_max = 0u;
    bool prefixo_por_vaga = false;
    bool prefill_npu = false;
    std::string prefill_npu_diretorio;
    uint64_t npu_mascara_camadas = (1ull << dimensoes_glimmer15::CAMADAS) - 1ull;
    bool modo_eco = false;
    uint64_t orcamento_gpu_mb = 0ull;
    double orcamento_ram_gb = 0.0;
    bool multi_residente = false;
};

/** Converte decimal sem sinal estrito em `uint64_t`. */
inline bool analisar_u64_g15(const std::string& s, uint64_t& out) noexcept {
    if (s.empty()) return false;
    uint64_t acc = 0ull;
    for (const char c : s) {
        if (c < '0' || c > '9') return false;
        const uint64_t d = uint64_t(c - '0');
        if (acc > (UINT64_MAX - d) / 10ull) return false;
        acc = acc * 10ull + d;
    }
    out = acc;
    return true;
}

/** Converte inteiro com sinal estrito em `int64_t`. */
inline bool analisar_i64_g15(const std::string& s, int64_t& out) noexcept {
    if (s.empty()) return false;
    const bool neg = (s[0] == '-');
    const size_t i = neg ? 1u : 0u;
    if (i >= s.size()) return false;
    uint64_t mag = 0ull;
    if (!analisar_u64_g15(s.substr(i), mag)) return false;
    if (neg) {
        if (mag > uint64_t(INT64_MAX) + 1ull) return false;
        out = (mag == uint64_t(INT64_MAX) + 1ull) ? INT64_MIN : -int64_t(mag);
    } else {
        if (mag > uint64_t(INT64_MAX)) return false;
        out = int64_t(mag);
    }
    return true;
}

/** Converte hexadecimal 64-bit estrito em `uint64_t`. */
inline bool analisar_hex64_g15(const std::string& s, uint64_t& out) noexcept {
    if (s.empty() || s.size() > 16u) return false;
    uint64_t acc = 0ull;
    for (const char c : s) {
        uint64_t d = 0ull;
        if (c >= '0' && c <= '9') d = uint64_t(c - '0');
        else if (c >= 'a' && c <= 'f') d = 10ull + uint64_t(c - 'a');
        else if (c >= 'A' && c <= 'F') d = 10ull + uint64_t(c - 'A');
        else return false;
        acc = (acc << 4) | d;
    }
    out = acc;
    return true;
}

/**
 * Testa se um caractere é espaço ASCII reconhecido pelo protocolo textual (`' '`, `'\t'`, `'\n'`, `'\v'`, `'\f'`, `'\r'`).
 *
 * @param c caractere a testar
 * @return bool verdadeiro se `c` for espaço em branco ASCII
 * @throws Não lança (`noexcept`).
 * @llmdoc Paridade exata com o separador padrão de `std::istringstream` na localidade `"C"`.
 */
inline constexpr bool eh_espaco_ascii_g15(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r';
}

/**
 * Extrai sem alocações o próximo inteiro sem sinal `uint64_t` de `[p, fim)`, avançando `p`.
 *
 * @param p cursor atual no buffer (avançado até o fim do token lido)
 * @param fim limite exclusivo do buffer
 * @param out recebe o valor `uint64_t` convertido
 * @return bool verdadeiro se havia um token decimal estrito sem overflow
 * @throws Não lança (`noexcept`).
 * @llmdoc Rejeita sinais `+`/`-`, caracteres não-dígitos e overflow de `uint64_t`, idêntico a `iss >> s` + `analisar_u64_g15`.
 */
inline bool ler_u64_cursor_g15(const char*& p, const char* fim, uint64_t& out) noexcept {
    while (p < fim && eh_espaco_ascii_g15(*p)) ++p;
    if (p >= fim) return false;
    uint64_t acc = 0ull;
    const char* ini = p;
    while (p < fim && !eh_espaco_ascii_g15(*p)) {
        const char c = *p;
        if (c < '0' || c > '9') return false;
        const uint64_t d = uint64_t(c - '0');
        if (acc > (UINT64_MAX - d) / 10ull) return false;
        acc = acc * 10ull + d;
        ++p;
    }
    if (p == ini) return false;
    out = acc;
    return true;
}

/**
 * Extrai sem alocações os IDs de tokens `[0, VOCABULARIO)` restantes de uma linha `bloco` para `ids_out` pré-reservado.
 *
 * @param p cursor posicionado logo após `<pos>`
 * @param fim limite exclusivo da linha
 * @param max_restante quantidade máxima de tokens restantes no prompt (`s.total_prompt - s.recebidos`)
 * @param ids_out vetor reutilizado que recebe os IDs válidos
 * @return bool verdadeiro se `1 <= ids_out.size() <= max_restante` e todos os tokens estão em `[0, VOCABULARIO)`
 * @throws std::bad_alloc apenas se `ids_out` precisar crescer acima da reserva inicial
 * @llmdoc Elimina `2.050+` alocações/extrações `std::istringstream >> std::string` por onda de `2.048` tokens (`< 0,03 ms`).
 */
inline bool extrair_ids_bloco_rapido_g15(
    const char* p,
    const char* fim,
    uint32_t max_restante,
    std::vector<int32_t>& ids_out
) {
    ids_out.clear();
    while (true) {
        while (p < fim && eh_espaco_ascii_g15(*p)) ++p;
        if (p >= fim) break;
        if (ids_out.size() >= max_restante || *p == '-') return false;
        uint64_t tid = 0ull;
        if (!ler_u64_cursor_g15(p, fim, tid) || tid >= uint64_t(dimensoes_glimmer15::VOCABULARIO)) {
            return false;
        }
        ids_out.push_back(static_cast<int32_t>(tid));
    }
    return !ids_out.empty();
}

/**
 * Extrai sem alocações exatamente `qtd_exata` IDs de tokens só-texto (`[0, VOCABULARIO)`, sem `<|patch|>`/`<|video|>`)
 * após o separador `':'` de um comando `bloco_lote`, rejeitando sobra ou falta de tokens.
 *
 * @param p cursor posicionado logo após o separador `':'`
 * @param fim limite exclusivo da linha
 * @param qtd_exata soma exata `sum(n_b)` declarada no cabeçalho de `bloco_lote`
 * @param ids_out vetor pré-reservado que recebe os `qtd_exata` IDs concatenados
 * @return bool verdadeiro se havia exatamente `qtd_exata` tokens válidos de texto
 * @throws std::bad_alloc apenas se `ids_out` precisar crescer acima da reserva inicial
 * @llmdoc Valida todo o corpo de tokens antes de mutar qualquer vaga (`estado=sem_mudanca` em caso de recusa).
 */
inline bool extrair_ids_exatos_bloco_lote_g15(
    const char* p,
    const char* fim,
    uint32_t qtd_exata,
    std::vector<int32_t>& ids_out
) {
    ids_out.clear();
    if (qtd_exata == 0u) return false;
    while (ids_out.size() < qtd_exata) {
        while (p < fim && eh_espaco_ascii_g15(*p)) ++p;
        if (p >= fim || *p == '-') return false;
        uint64_t tid = 0ull;
        if (!ler_u64_cursor_g15(p, fim, tid) || tid >= uint64_t(dimensoes_glimmer15::VOCABULARIO)) {
            return false;
        }
        const int32_t id32 = static_cast<int32_t>(tid);
        if (id32 == dimensoes_glimmer15::TOKEN_PATCH || id32 == dimensoes_glimmer15::TOKEN_VIDEO) {
            return false;
        }
        ids_out.push_back(id32);
    }
    while (p < fim && eh_espaco_ascii_g15(*p)) ++p;
    return p == fim;
}

/**
 * Calcula o menor índice absoluto de token cujo tap `DFlash2` (`SWA-2048`) poderá ser consultado ao final do prompt ou
 * em uma retomada futura de prefixo salvo (`fina = total - 16` ou `grossa_teto = (fina / 2048) * 2048`).
 *
 * @param total_prompt comprimento total do prompt anunciado em `entrar`
 * @param prefixo_por_vaga verdadeiro quando `--lote-prefixo-reaproveitado=vaga` está habilitado
 * @return uint32_t piso absoluto `[0 .. total_prompt]` abaixo do qual todo tap `DFlash2` seria `100%` sobrescrito
 * @throws Não lança (`noexcept`).
 * @llmdoc Preserva paridade `0 ULP` tanto na geração imediata quanto em `recuar_swa(fina)` e `recuar_swa(grossa_teto)`.
 */
inline constexpr uint32_t calcular_piso_taps_prompt_g15(uint32_t total_prompt, bool prefixo_por_vaga) noexcept {
    constexpr uint32_t JANELA = uint32_t(dimensoes_glimmer15::JANELA_SWA);
    constexpr uint32_t ANEL = uint32_t(dimensoes_glimmer15::ANEL_SWA);
    uint32_t piso = (total_prompt > JANELA) ? (total_prompt - JANELA) : 0u;
    if (prefixo_por_vaga && total_prompt >= 32u) {
        const uint32_t fina = total_prompt - 16u;
        const uint32_t piso_fina = (fina > JANELA) ? (fina - JANELA) : 0u;
        if (piso_fina < piso) piso = piso_fina;
        const uint32_t grossa_teto = (fina / 2048u) * 2048u;
        if (grossa_teto > 0u) {
            const uint32_t piso_grossa = (grossa_teto > JANELA) ? (grossa_teto - JANELA) : 0u;
            if ((total_prompt - piso_grossa) <= ANEL && piso_grossa < piso) {
                piso = piso_grossa;
            }
        }
    }
    return piso;
}

/** Calcula hash FNV-1a de 64 bits sobre bytes arbitrários (mesmo contrato de `prefixo_kv._fnv1a64_bytes`). */
inline uint64_t fnv1a_bytes_g15(uint64_t h_atual, const void* dados, size_t n_bytes) noexcept {
    const auto* p = static_cast<const uint8_t*>(dados);
    for (size_t i = 0u; i < n_bytes; ++i) {
        h_atual ^= uint64_t(p[i]);
        h_atual *= 1099511628211ull;
    }
    return h_atual;
}

/** Calcula hash FNV-1a de 64 bits sobre tokens `int32_t` little-endian (mesmo contrato de `prefixo_kv.py`). */
inline uint64_t fnv1a_tokens_g15(uint64_t h_atual, const int32_t* ids, uint32_t n) noexcept {
    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t u = static_cast<uint32_t>(ids[i]);
        for (int b = 0; b < 4; ++b) {
            h_atual ^= uint64_t((u >> (8 * b)) & 0xFFu);
            h_atual *= 1099511628211ull;
        }
    }
    return h_atual;
}

/** Analisa `argv` do motor Muse Glimmer 1.5 em modo fail-loud. */
inline OpcoesGlimmer15 ler_opcoes_glimmer15(int argc, char** argv) {
    OpcoesGlimmer15 o{};
    bool viu_prefill_npu = false;
    bool viu_npu_dir = false;
    bool viu_npu_cam = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i] ? argv[i] : "";
        const size_t eq = arg.find('=');
        if (eq == std::string::npos || eq == 0u) {
            throw std::runtime_error("glimmer15: invalid argument without '=': " + arg);
        }
        const std::string k = arg.substr(0u, eq);
        const std::string v = arg.substr(eq + 1u);
        if (k == "pesos") {
            if (v.empty()) throw std::runtime_error("glimmer15: empty pesos=");
            o.pesos = v;
        } else if (k == "modo") {
            if (v != "serve") throw std::runtime_error("glimmer15: unsupported modo=" + v);
            o.modo = v;
        } else if (k == "contexto") {
            uint64_t c = 0ull;
            if (!analisar_u64_g15(v, c) || c < 1024ull || c > uint64_t(dimensoes_glimmer15::CONTEXTO_MAX_NATIVO)) {
                throw std::runtime_error("glimmer15: invalid contexto=" + v);
            }
            o.contexto = static_cast<uint32_t>(c);
        } else if (k == "serve_lote") {
            uint64_t l = 0ull;
            if (!analisar_u64_g15(v, l) || l < 1ull || l > 8ull) {
                throw std::runtime_error("glimmer15: serve_lote accepts 1..8: " + v);
            }
            o.vagas = static_cast<uint32_t>(l);
        } else if (k == "gdn_mxfp4") {
            uint64_t m = 0ull;
            if (!analisar_u64_g15(v, m) || (m != 0ull && m != 6ull)) {
                throw std::runtime_error("glimmer15: gdn_mxfp4 accepts 0 (Normal) or 6 (--fast): " + v);
            }
            o.gdn_mxfp4 = static_cast<uint32_t>(m);
            o.gdn_mxfp4_explicito = true;
        } else if (k == "mxfp4_delta_e8m0") {
            o.delta_e8m0 = mxfp4_delta_e8m0::interpretar_delta_e8m0_texto(v.c_str(), "mxfp4_delta_e8m0");
            o.delta_e8m0_explicito = true;
        } else if (k == "kv_cache") {
            if (v != "fp8" && v != "bf16") throw std::runtime_error("glimmer15: kv_cache accepts fp8|bf16: " + v);
            o.kv_cache = v;
        } else if (k == "lote_kv_paginas") {
            uint64_t p = 0ull;
            if (!analisar_u64_g15(v, p) || p < 256ull || p > 524288ull) {
                throw std::runtime_error("glimmer15: invalid lote_kv_paginas=" + v);
            }
            o.lote_kv_paginas = static_cast<uint32_t>(p);
        } else if (k == "dflash2_pesos") {
            o.dflash2_pesos = v;
        } else if (k == "torre_visao") {
            o.torre_visao = v;
        } else if (k == "imagem_linhas_max") {
            uint64_t im = 0ull;
            if (!analisar_u64_g15(v, im) || im > 16384ull) {
                throw std::runtime_error("glimmer15: invalid imagem_linhas_max=" + v);
            }
            o.imagem_linhas_max = static_cast<uint32_t>(im);
        } else if (k == "lote_prefixo_reaproveitado") {
            if (v != "vaga") throw std::runtime_error("glimmer15: invalid lote_prefixo_reaproveitado=" + v);
            o.prefixo_por_vaga = true;
        } else if (k == "prefill_NPU") {
            if (viu_prefill_npu) throw std::runtime_error("glimmer15: repeated prefill_NPU=");
            if (v == "entrada") {
                o.prefill_npu = true;
            } else if (v == "nao") {
                o.prefill_npu = false;
            } else {
                throw std::runtime_error("glimmer15: prefill_NPU accepts only 'entrada' or 'nao': " + v);
            }
            viu_prefill_npu = true;
        } else if (k == "prefill_NPU_diretorio") {
            if (viu_npu_dir || v.empty()) {
                throw std::runtime_error("glimmer15: repeated or empty prefill_NPU_diretorio=");
            }
            o.prefill_npu_diretorio = v;
            viu_npu_dir = true;
        } else if (k == "prefill_NPU_camadas") {
            if (viu_npu_cam || v.empty()) {
                throw std::runtime_error("glimmer15: repeated or empty prefill_NPU_camadas=");
            }
            viu_npu_cam = true;
            if (v == "todas") {
                o.npu_mascara_camadas = (1ull << dimensoes_glimmer15::CAMADAS) - 1ull;
            } else {
                uint64_t masc = 0ull;
                std::stringstream ss(v);
                std::string item;
                while (std::getline(ss, item, ',')) {
                    uint64_t c = 0ull;
                    if (!analisar_u64_g15(item, c) || c >= uint64_t(dimensoes_glimmer15::CAMADAS)) {
                        throw std::runtime_error("glimmer15: invalid layer in prefill_NPU_camadas: " + item);
                    }
                    masc |= (1ull << c);
                }
                if (masc == 0ull) {
                    throw std::runtime_error("glimmer15: prefill_NPU_camadas cannot select 0 layers");
                }
                o.npu_mascara_camadas = masc;
            }
        } else if (k == "eco_mode" || k == "prefill_NPU_eco") {
            if (v == "1" || v == "sim" || v == "true" || v == "eco") {
                o.modo_eco = true;
            } else if (v == "0" || v == "nao" || v == "false") {
                o.modo_eco = false;
            } else {
                throw std::runtime_error("glimmer15: invalid " + k + "=" + v);
            }
        } else if (k == "orcamento_gpu_mb") {
            uint64_t mb = 0ull;
            if (!analisar_u64_g15(v, mb) || mb == 0ull) {
                throw std::runtime_error("glimmer15: invalid orcamento_gpu_mb=" + v);
            }
            o.orcamento_gpu_mb = mb;
        } else if (k == "orcamento_ram_gb") {
            char* fim = nullptr;
            const double rg = std::strtod(v.c_str(), &fim);
            if (!fim || *fim != '\0' || !(rg > 0.0)) {
                throw std::runtime_error("glimmer15: invalid orcamento_ram_gb=" + v);
            }
            o.orcamento_ram_gb = rg;
        } else if (k == "multi_residente") {
            if (v != "0" && v != "1" && v != "nao" && v != "sim") {
                throw std::runtime_error("glimmer15: multi_residente accepts 0|1|nao|sim: " + v);
            }
            o.multi_residente = (v == "1" || v == "sim");
        } else if (k == "prefill_grande" || k == "prefill_M8B" || k == "prefill_pedaco_M8B" ||
                   k == "lote_pedaco_M8B" || k == "lote_adaptativo_streak" || k == "lote_rota") {
            // Opções compatíveis compartilhadas do molde NAPKIN
        } else {
            throw std::runtime_error("glimmer15: unknown option: " + k);
        }
    }
    if (!viu_prefill_npu) {
        throw std::runtime_error("glimmer15: missing required option prefill_NPU=entrada|nao");
    }
    if (!o.prefill_npu) {
        if (viu_npu_dir || viu_npu_cam) {
            throw std::runtime_error("glimmer15: prefill_NPU=nao forbids prefill_NPU_diretorio and prefill_NPU_camadas");
        }
        if (o.modo_eco) {
            throw std::runtime_error("glimmer15: eco_mode requires prefill_NPU=entrada (--eco-mode is incompatible with --no-npu)");
        }
        o.npu_mascara_camadas = 0ull;
    } else if (o.prefill_npu_diretorio.empty()) {
        throw std::runtime_error(
            "glimmer15: prefill_NPU=entrada requires prefill_NPU_diretorio=");
    }
    return o;
}

/** Separa o descritor 1 (canal de protocolo `LOTE-MUX v1`) e redireciona `stdout` para `stderr`. */
inline std::FILE* separar_protocolo_g15() {
    std::fflush(stdout);
#if defined(_WIN32)
    const int fd_prot = _dup(1);
    if (fd_prot < 0) throw std::runtime_error("separar_protocolo_g15: _dup(1) failed");
    if (_dup2(2, 1) < 0) { _close(fd_prot); throw std::runtime_error("separar_protocolo_g15: _dup2(2,1) failed"); }
    (void)_setmode(fd_prot, _O_BINARY);
    std::FILE* f = _fdopen(fd_prot, "wb");
    if (!f) { _close(fd_prot); throw std::runtime_error("separar_protocolo_g15: _fdopen failed"); }
    return f;
#else
    const int fd_prot = ::fcntl(1, F_DUPFD_CLOEXEC, 0);
    if (fd_prot < 0) throw std::runtime_error("separar_protocolo_g15: fcntl(F_DUPFD_CLOEXEC) failed");
    if (::dup2(2, 1) < 0) { ::close(fd_prot); throw std::runtime_error("separar_protocolo_g15: dup2(2,1) failed"); }
    std::FILE* f = ::fdopen(fd_prot, "wb");
    if (!f) { ::close(fd_prot); throw std::runtime_error("separar_protocolo_g15: fdopen failed"); }
    return f;
#endif
}

/** Registro de uma imagem/vídeo ativo na requisição corrente de uma vaga. */
struct ImagemAtivaG15 {
    uint32_t inicio = 0u;
    uint32_t grade_t = 1u;
    uint32_t h_m = 0u;
    uint32_t w_m = 0u;
    uint32_t off_emb = 0u;
    uint64_t hash = 0ull;

    uint32_t total_tokens() const noexcept { return grade_t * h_m * w_m; }
};

/** Estado de protocolo por vaga de atendimento. */
struct SessaoVagaGlimmer15 {
    EstadoVagaGlimmer15HIP vaga{};
    bool ativa = false;
    uint32_t paginas_comprometidas = 0u;
    uint32_t total_prompt = 0u;
    uint32_t recebidos = 0u;
    uint32_t base_reaproveitada = 0u;
    uint32_t max_saida = 0u;
    int32_t ultimo_token = -1;
    uint64_t fnv_ids_acumulado = 14695981039346656037ull;
    std::vector<ImagemAtivaG15> imagens{};
    uint32_t linhas_visao_usadas = 0u;

    // Dois bancos de prefixo guardado por vaga (grossa múltipla de 2048 e fina `total - 16`, espelhando `guardas_no_bloco`)
    uint32_t prefixo_grossa_pos = 0u;
    uint64_t prefixo_grossa_fnv = 0ull;
    uint64_t prefixo_grossa_fnv_ids = 0ull;
    std::vector<ImagemAtivaG15> imagens_guardadas{};
};

/**
 * Calcula `fnv1a64_prefixo_com_ids` idêntico a `prefixo_kv.py`: sem imagens na requisição, devolve `fnv_ids`;
 * com imagens na requisição, acrescenta `0xFFFFFFFF` + `<q deslocamento` + `<IIIIQ` das imagens com `inicio < pos_guarda`.
 */
inline uint64_t fnv1a_prefixo_com_imagens_g15(
    uint64_t fnv_ids,
    const std::vector<ImagemAtivaG15>& imagens,
    uint32_t pos_guarda
) noexcept {
    if (imagens.empty()) return fnv_ids;
    int64_t desl = 0;
    for (const auto& img : imagens) {
        const int64_t hm = int64_t(img.h_m);
        const int64_t wm = int64_t(img.w_m);
        desl += hm * wm - std::max(hm, wm);
    }
    uint64_t h = fnv_ids;
    const uint32_t marca_ff = 0xFFFFFFFFu;
    h = fnv1a_bytes_g15(h, &marca_ff, sizeof(marca_ff));
    uint8_t buf_desl[8];
    const uint64_t u_desl = static_cast<uint64_t>(desl);
    for (int b = 0; b < 8; ++b) buf_desl[b] = uint8_t((u_desl >> (8 * b)) & 0xFFu);
    h = fnv1a_bytes_g15(h, buf_desl, sizeof(buf_desl));

    for (const auto& img : imagens) {
        if (img.inicio >= pos_guarda) continue;
        uint8_t rec[24];
        auto put32 = [&](size_t off, uint32_t v) {
            for (int b = 0; b < 4; ++b) rec[off + size_t(b)] = uint8_t((v >> (8 * b)) & 0xFFu);
        };
        put32(0u, img.inicio);
        put32(4u, img.grade_t);
        put32(8u, img.h_m);
        put32(12u, img.w_m);
        for (int b = 0; b < 8; ++b) rec[16u + size_t(b)] = uint8_t((img.hash >> (8 * b)) & 0xFFu);
        h = fnv1a_bytes_g15(h, rec, sizeof(rec));
    }
    return h;
}

/** Espelho exato de `prefixo_kv.ultima_fronteira_prefixo` para `guardas_no_bloco`. */
inline uint32_t ultima_fronteira_grossa_g15(uint32_t inicio, uint32_t fim, uint32_t base, uint32_t guarda_grossa) noexcept {
    constexpr uint32_t SUB = 2048u;
    constexpr uint32_t MAX_G = 4u;
    if (guarda_grossa <= base) return 0u;
    uint32_t pos = (std::min(fim, guarda_grossa) / SUB) * SUB;
    const uint32_t blocos_2k = (guarda_grossa - base) / SUB;
    const uint32_t passo_blocos = std::max<uint32_t>(1u, (blocos_2k + MAX_G - 1u) / MAX_G);
    const uint32_t passo_tok = passo_blocos * SUB;
    while (pos > inicio) {
        if (pos > base && pos <= guarda_grossa && (pos % SUB) == 0u) {
            if (pos == guarda_grossa || ((pos - base) % passo_tok) == 0u) return pos;
        }
        if (pos < SUB) break;
        pos -= SUB;
    }
    return 0u;
}

/**
 * Converte string UTF-8 em `std::filesystem::path` sem usar `std::filesystem::u8path` depreciado no C++20.
 *
 * @param s caminho codificado em UTF-8
 * @return std::filesystem::path caminho nativo equivalente
 * @llmdoc Compatível com Windows (`wchar_t` via `std::u8string`) e Linux POSIX sem avisos `-Wdeprecated-declarations`.
 */
inline std::filesystem::path caminho_utf8_g15(const std::string& s) {
    return std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}

/**
 * Confere que o stream e o contexto HIP da sessão continuam íntegros após uma falha recuperável de imagem/alocação;
 * caso detecte erro fatal do runtime HIP (`hipErrorLaunchFailure`, `hipErrorIllegalAddress`, etc.), propaga exceção
 * fatal imediatamente para encerrar/contaminar o motor (`Auditoria 148 / ND-3`).
 *
 * @param st stream HIP da vaga (`nullptr` para verificar apenas o erro pendente da thread)
 * @param onde contexto textual do diagnóstico
 * @return void
 * @throws std::runtime_error se o runtime HIP ou `hipStreamSynchronize` reportar erro fatal de dispositivo
 * @llmdoc Limpa apenas `hipErrorOutOfMemory` recuperável; qualquer outro erro de dispositivo interrompe o servidor.
 */
inline void exigir_gpu_integra_pos_falha_visao_g15(hipStream_t st, const char* onde) {
    const hipError_t pend = hipPeekAtLastError();
    if (pend == hipErrorOutOfMemory) {
        (void)hipGetLastError();
    } else if (pend != hipSuccess) {
        throw std::runtime_error(
            std::string("glimmer15 fatal HIP device error during ") + (onde ? onde : "ViT-G/14") + ": " +
            hipGetErrorString(pend));
    }
    if (st != nullptr) {
        const hipError_t e_sync = hipStreamSynchronize(st);
        if (e_sync != hipSuccess) {
            throw std::runtime_error(
                std::string("glimmer15 fatal HIP stream failure after ") + (onde ? onde : "ViT-G/14") + ": " +
                hipGetErrorString(e_sync));
        }
    }
}

/**
 * Estima em bytes o banco de pesos BF16 máximo da torre de visão `ViT-G/14` (`~3,58 GiB`; em `INT4/INT8` `inspecionar_cabecalho_torre_vitg14_g15` devolve `~1,54 GiB`).
 *
 * @return uint64_t bytes dos `809` tensores BF16 de `ViT-G/14`
 * @llmdoc Mantido como referência estática; na sessão real `inspecionar_cabecalho_torre_vitg14_g15` mede o shard configurado.
 */
constexpr uint64_t estimar_bytes_pesos_vitg14_glimmer15() noexcept {
    constexpr uint64_t H = uint64_t(dimensoes_glimmer15::OCULTO);
    constexpr uint64_t VH = uint64_t(dimensoes_glimmer15::VISAO_OCULTO);
    constexpr uint64_t VI = uint64_t(dimensoes_glimmer15::VISAO_INTERMEDIARIO);
    constexpr uint64_t ELEM_VITG14_CAMADA = 4ull * VH * VH + 2ull * VI * VH + 9ull * VH + VI;
    constexpr uint64_t ELEM_VITG14_GLOBAL =
        VH * uint64_t(dimensoes_glimmer15::VISAO_ENTRADA_PATCH) +
        uint64_t(dimensoes_glimmer15::VISAO_POS_TABELA) * VH + 4ull * VH +
        uint64_t(dimensoes_glimmer15::VISAO_PROJETOR_INTER) * uint64_t(dimensoes_glimmer15::VISAO_OUT_HIDDEN) +
        uint64_t(dimensoes_glimmer15::VISAO_PROJETOR_INTER) * uint64_t(dimensoes_glimmer15::VISAO_PROJETOR_INTER) +
        H * uint64_t(dimensoes_glimmer15::VISAO_PROJETOR_INTER);
    return (uint64_t(dimensoes_glimmer15::VISAO_CAMADAS) * ELEM_VITG14_CAMADA + ELEM_VITG14_GLOBAL) * 2ull;
}

/**
 * Estima deterministicamente o piso em bytes dos buffers fixos pós-pesos da sessão do Muse Glimmer 1.5
 * (sem contar o `PoolPaginasKVGlobalG15HIP` nem a torre `ViT-G/14`, reservada separadamente a partir do cabeçalho real).
 *
 * @param o opções de inicialização da sessão
 * @param com_dflash2 verdadeiro quando `DFlash2` está ativo
 * @param cabeca_qat_wmma verdadeiro quando `lm_head` reside em `FractionalQ4G256` QAT (`inicializar_cabeca_2bits_()` omitido)
 * @return uint64_t piso de memória do Pool Host Unificado consumido pelos buffers fixos iniciais da sessão
 * @llmdoc Soma o plano de triagem de 2 bits da `lm_head` (`G15_PALAVRAS_2B_LINHA = 412`, `G15_EXATAS = 64`,
 *   `sizeof(MetaLinhaCabecaG15)`) exclusivamente quando `!cabeca_qat_wmma`, espelhando o construtor de `ExecutorGlimmer15HIP`.
 */
inline uint64_t estimar_bytes_fixos_sessao_glimmer15(
    const OpcoesGlimmer15& o,
    bool com_dflash2,
    bool cabeca_qat_wmma
) noexcept {
    constexpr uint64_t H = uint64_t(dimensoes_glimmer15::OCULTO);
    constexpr uint64_t I = uint64_t(dimensoes_glimmer15::INTERMEDIARIO);
    constexpr uint64_t QKVG = uint64_t(dimensoes_glimmer15::DIM_QKV_GATE);
    constexpr uint64_t M_PRE = uint64_t(ExecutorGlimmer15HIP::M_ONDA_PREFILL_PADRAO);
    constexpr uint64_t M64 = uint64_t(ExecutorGlimmer15HIP::M_VERIFY_LOTE_MAX);
    const uint64_t max_pags = (uint64_t(o.contexto) + uint64_t(dimensoes_glimmer15::PAGINA_KV_TOKENS) - 1ull) /
                              uint64_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);
    auto alinhar256 = [](uint64_t b) constexpr noexcept -> uint64_t { return (b + 255ull) & ~uint64_t(255ull); };
    const uint64_t scr_qat_h = alinhar256(
        uint64_t(megakernel::glimmer15::bytes_scratch_qat_int8_g15(uint32_t(M_PRE), uint32_t(H))));
    const uint64_t scr_qat_i = alinhar256(
        uint64_t(megakernel::glimmer15::bytes_scratch_qat_int8_g15(uint32_t(M_PRE), uint32_t(I))));
    const uint64_t bytes_scr_qat = (scr_qat_i > 3ull * scr_qat_h) ? scr_qat_i : (3ull * scr_qat_h);
    const uint64_t bytes_scr_qat_m64 = alinhar256(
        uint64_t(megakernel::glimmer15::bytes_scratch_qat_int8_g15(uint32_t(M64), uint32_t(I))));

    // 1) ExecutorGlimmer15HIP: plano 2-bit lm_head (apenas !cabeca_qat_wmma) + arena M=2048 + sub-arena quente M=64 (Segment 0) + d_cotas_2b_ + d_lista_sorteio_
    uint64_t bytes = 0ull;
    if (!cabeca_qat_wmma) {
        using namespace megakernel::glimmer15;
        bytes += alinhar256(sizeof(MapaColunasCabecaG15)) +
                 alinhar256(uint64_t(G15_VOCAB) * uint64_t(G15_PALAVRAS_2B_LINHA) * sizeof(uint32_t)) +
                 alinhar256(uint64_t(G15_VOCAB) * uint64_t(G15_EXATAS)) +
                 alinhar256(uint64_t(G15_VOCAB) * sizeof(MetaLinhaCabecaG15));
    }
    bytes += M_PRE * (8ull + (3ull * H + QKVG + 2ull * 4096ull + 3ull * I) * 2ull) + bytes_scr_qat;
    bytes += M64 * uint64_t(dimensoes_glimmer15::VOCABULARIO) * 8ull;
    bytes += M64 * ((4ull * H + QKVG + 2ull * 4096ull + 3ull * I +
                     uint64_t(dimensoes_glimmer15::DF2_CAMADAS) * 2048ull +
                     uint64_t(dimensoes_glimmer15::DF2_DIM_CONTEXTO) + 1664ull + 256ull) * 2ull + 20480ull) +
             bytes_scr_qat_m64;
    if (com_dflash2) {
        bytes += uint64_t(dimensoes_glimmer15::JANELA_SWA) *
                 uint64_t(dimensoes_glimmer15::DF2_DIM_CONTEXTO) * 2ull;
    }

    // 2) Pesos DFlash2 (~1.550 MiB reais em GPU: 2,668B pesos MXFP4 + codebooks/normas BF16)
    if (com_dflash2) {
        constexpr uint64_t ELEM_MX_DF2 =
            H * uint64_t(dimensoes_glimmer15::DF2_DIM_CONTEXTO) +
            uint64_t(dimensoes_glimmer15::DF2_CAMADAS) *
                (2ull * uint64_t(dimensoes_glimmer15::DF2_CONV_PROJ_N) * H +
                 2ull * 4096ull * H + 2ull * 1024ull * H + 3ull * I * H) +
            uint64_t(dimensoes_glimmer15::DF2_SELETOR_RANK) * H;
        constexpr uint64_t BYTES_BF16_DF2 =
            (2ull * uint64_t(dimensoes_glimmer15::VOCABULARIO) * uint64_t(dimensoes_glimmer15::DF2_SELETOR_RANK) +
             2ull * H + uint64_t(dimensoes_glimmer15::DF2_CAMADAS) * (4ull * H + 2ull * 128ull)) * 2ull;
        bytes += (ELEM_MX_DF2 / 2ull) + (ELEM_MX_DF2 / 32ull) + BYTES_BF16_DF2;
    }

    // 3) Buffers fixos por vaga: anel SWA-2048 (156 MiB) + tabela de páginas + anel DFlash2 + buf_visao_emb
    uint64_t por_vaga = dimensoes_glimmer15::BYTES_ANEL_LOCAL_BF16 + max_pags * sizeof(int32_t);
    if (com_dflash2) {
        por_vaga += uint64_t(dimensoes_glimmer15::DF2_CAMADAS) * 2ull *
                    uint64_t(dimensoes_glimmer15::ANEL_SWA) * uint64_t(dimensoes_glimmer15::DF2_DIM_KV) * 2ull;
    }
    if (o.imagem_linhas_max > 0u && !o.torre_visao.empty()) {
        por_vaga += uint64_t(o.imagem_linhas_max) * H * 2ull;
    }
    bytes += uint64_t(o.vagas) * por_vaga;
    return bytes;
}

/** Valida os tokens `<|patch|>` (`200092`) / `<|video|>` (`200091`) de um bloco contra as imagens registradas. */
inline int mapear_visao_bloco_g15(
    const SessaoVagaGlimmer15& s,
    uint32_t pos_base,
    const int32_t* ids,
    uint32_t n_tokens,
    std::vector<int32_t>& out_idx,
    std::string& erro
) {
    out_idx.assign(n_tokens, -1);
    bool achou = false;
    for (uint32_t i = 0u; i < n_tokens; ++i) {
        const uint32_t pos = pos_base + i;
        bool dentro = false;
        for (const auto& img : s.imagens) {
            const uint32_t fim = img.inicio + img.total_tokens();
            if (pos >= img.inicio && pos < fim) {
                dentro = true;
                if (ids[i] != dimensoes_glimmer15::TOKEN_PATCH && ids[i] != dimensoes_glimmer15::TOKEN_VIDEO) {
                    erro = "expected <|patch|> (200092) or <|video|> (200091) at multimodal slot " + std::to_string(pos);
                    return -1;
                }
                out_idx[i] = static_cast<int32_t>(img.off_emb + (pos - img.inicio));
                achou = true;
                break;
            }
        }
        if (!dentro && (ids[i] == dimensoes_glimmer15::TOKEN_PATCH || ids[i] == dimensoes_glimmer15::TOKEN_VIDEO)) {
            erro = "unexpected <|patch|>/<|video|> placeholder outside registered media at slot " + std::to_string(pos);
            return -1;
        }
    }
    return achou ? 1 : 0;
}

/**
 * Atualiza incrementalmente o acumulador `FNV-1a` de 64 bits, as guardas de prefixo (`grossa` múltipla de `2048` e `fina`
 * em `total_prompt - 16`) e `s.recebidos` ao concluir um bloco de prefill (`bloco` individual ou fatia de `bloco_lote`).
 *
 * @param s sessão ativa da vaga
 * @param ids_bloco ponteiro para os `m_bloco` tokens consumidos pela vaga
 * @param pos_antes posição `s.recebidos` imediatamente antes do bloco
 * @param m_bloco quantidade de tokens consumidos neste bloco
 * @param prefixo_por_vaga verdadeiro quando `lote_prefixo_reaproveitado=vaga` está ativo na troca
 * @return void
 * @throws std::bad_alloc apenas ao copiar metadados `s.imagens` quando houver imagens ativas
 * @llmdoc Compartilhado entre `bloco` e `bloco_lote` para garantir paridade bit a bit de `FNV-1a` e guardas por vaga.
 */
inline void atualizar_fnv_e_guardas_bloco_g15(
    SessaoVagaGlimmer15& s,
    const int32_t* ids_bloco,
    uint32_t pos_antes,
    uint32_t m_bloco,
    bool prefixo_por_vaga
) {
    const uint32_t pos_depois = pos_antes + m_bloco;
    if (prefixo_por_vaga && m_bloco >= 16u && s.total_prompt >= 32u) {
        const uint32_t fina = s.total_prompt - 16u;
        const uint32_t grossa_teto = (fina / 2048u) * 2048u;
        const uint32_t grossa = ultima_fronteira_grossa_g15(pos_antes, pos_depois, s.base_reaproveitada, grossa_teto);
        uint32_t cur = pos_antes;
        auto avancar_ate = [&](uint32_t alvo) {
            if (alvo > cur) {
                s.fnv_ids_acumulado = fnv1a_tokens_g15(
                    s.fnv_ids_acumulado, ids_bloco + (cur - pos_antes), alvo - cur);
                cur = alvo;
            }
        };
        if (grossa > pos_antes && grossa <= pos_depois && grossa != fina) {
            avancar_ate(grossa);
            s.prefixo_grossa_pos = grossa;
            s.prefixo_grossa_fnv_ids = s.fnv_ids_acumulado;
            s.prefixo_grossa_fnv = fnv1a_prefixo_com_imagens_g15(s.fnv_ids_acumulado, s.imagens, grossa);
            s.imagens_guardadas = s.imagens;
        }
        if (fina > pos_antes && fina <= pos_depois) {
            avancar_ate(fina);
            s.vaga.prefixo_guardado_pos = fina;
            s.vaga.prefixo_guardado_fnv_ids = s.fnv_ids_acumulado;
            s.vaga.prefixo_guardado_fnv = fnv1a_prefixo_com_imagens_g15(s.fnv_ids_acumulado, s.imagens, fina);
            s.imagens_guardadas = s.imagens;
        }
        avancar_ate(pos_depois);
    } else {
        s.fnv_ids_acumulado = fnv1a_tokens_g15(s.fnv_ids_acumulado, ids_bloco, m_bloco);
    }
    s.recebidos = pos_depois;
}

/**
 * Executa o servidor `LOTE-MUX v1` completo do Muse Glimmer 1.5 sobre `InterfaceMotor`.
 *
 * @return int `0` em encerramento limpo, `2` em falha fatal GPU/NPU (`npu_limpa_out` recebe status do XRT)
 */
inline int executar_motor_glimmer15(
    int argc,
    char** argv,
    const megakernel::host_win::InterfaceMotor& residentes,
    bool& npu_limpa_out
) {
    npu_limpa_out = true;
    try {
        std::FILE* protocolo = separar_protocolo_g15();
#if !defined(_WIN32)
        struct FecharProt {
            std::FILE* f;
            ~FecharProt() { if (f) { std::fflush(f); std::fclose(f); } }
        } guarda_prot{protocolo};
#endif
        const OpcoesGlimmer15 o = ler_opcoes_glimmer15(argc, argv);
        if (hipSetDevice(0) != hipSuccess) throw std::runtime_error("glimmer15: hipSetDevice(0) failed");

        if (residentes.quantidade_bancos != 1u || residentes.bancos == nullptr ||
            residentes.bancos[0].endereco == 0ull ||
            residentes.bancos[0].bytes != uint64_t(sizeof(TabelaPesosGlimmer15ABI))) {
            throw std::runtime_error("glimmer15: BancoResidente[0] incompatible with TabelaPesosGlimmer15ABI");
        }
        const PesosGlimmer15GPU pesos =
            importar_abi_glimmer15(*reinterpret_cast<const TabelaPesosGlimmer15ABI*>(residentes.bancos[0].endereco));

        if (o.gdn_mxfp4_explicito) {
            const auto esp = (o.gdn_mxfp4 != 0u) ? ModoCargaGlimmer15::FastMXFP4 : ModoCargaGlimmer15::NormalINT8;
            if (pesos.modo != esp) {
                throw std::runtime_error("glimmer15: argv gdn_mxfp4 differs from mode loaded in resident");
            }
        }

        // Review LidIA A5: inspeciona e valida o cabeçalho de torre_visao já na partida (sem carregar os pesos na GPU!),
        // falhando alto antes de anunciar prontidão e obtendo o tamanho exato dos pesos (1,54 GiB INT4/INT8 ou 3,58 GiB BF16).
        const bool visao_habilitada = (!o.torre_visao.empty() && o.imagem_linhas_max > 0u);
        const uint64_t bytes_pesos_vit_inspecionados = visao_habilitada
            ? megakernel::glimmer15::inspecionar_cabecalho_torre_vitg14_g15(caminho_utf8_g15(o.torre_visao))
            : 0ull;
        const uint64_t bytes_scratch_pico_vit = visao_habilitada
            ? megakernel::glimmer15::bytes_scratch_pico_vitg14_g15(o.imagem_linhas_max)
            : 0ull;
        const uint64_t reserva_visao_orcamento = bytes_pesos_vit_inspecionados + bytes_scratch_pico_vit;

        const bool cabeca_qat_wmma =
            (pesos.lm_head_bf16 == nullptr) && megakernel::glimmer15::eh_matriz_fq4_qat_g15(pesos.lm_head);
        const uint64_t orcamento_sessao_bytes = (o.orcamento_gpu_mb > 0ull) ? (o.orcamento_gpu_mb << 20) : 0ull;
        if (orcamento_sessao_bytes > 0ull) {
            const uint64_t piso_fixo_est =
                estimar_bytes_fixos_sessao_glimmer15(o, !o.dflash2_pesos.empty(), cabeca_qat_wmma) +
                reserva_visao_orcamento;
            if (piso_fixo_est >= orcamento_sessao_bytes) {
                throw std::runtime_error(
                    "glimmer15: fixed session buffers plus ViT-G/14 reservation (" +
                    std::to_string(piso_fixo_est >> 20) +
                    " MiB) exceed orcamento_gpu_mb=" + std::to_string(o.orcamento_gpu_mb));
            }
        }

        ExecutorGlimmer15HIP executor(pesos);
        if (!o.dflash2_pesos.empty()) {
            executor.carregar_dflash2(caminho_utf8_g15(o.dflash2_pesos));
            std::fprintf(stderr, "DFLASH2_GLIMMER15 drafter_carregado bloco_t=16 pasta=%s\n", o.dflash2_pesos.c_str());
            std::fflush(stderr);
        }

        // Torre ViT-G/14 é carregada sob demanda apenas no 1º comando `imagem` (`pixels`), economizando ~1,54..3,58 GiB em sessões texto!
        std::unique_ptr<megakernel::glimmer15::ExecutorTorreViTG14HIP> torre_visao;

        const auto fmt_kv = (o.kv_cache == "bf16")
            ? megakernel::glimmer15::FormatoKVGlobalGlimmer15::BF16
            : megakernel::glimmer15::FormatoKVGlobalGlimmer15::FP8_E4M3;
        const uint64_t bytes_por_pagina_kv = uint64_t(dimensoes_glimmer15::PAGINA_KV_TOKENS) *
            ((fmt_kv == megakernel::glimmer15::FormatoKVGlobalGlimmer15::FP8_E4M3)
                 ? uint64_t(dimensoes_glimmer15::BYTES_KV_GLOBAL_POR_TOKEN_FP8)
                 : uint64_t(dimensoes_glimmer15::BYTES_KV_GLOBAL_POR_TOKEN_BF16));
        const uint32_t pags_por_vaga = (o.contexto + uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS) - 1u) /
                                       uint32_t(dimensoes_glimmer15::PAGINA_KV_TOKENS);

        // Declara `pool_kv` antes de `sessoes` e `guarda_vagas` para que o destrutor de `pool_kv` rode por último!
        PoolPaginasKVGlobalG15HIP pool_kv;
        std::vector<SessaoVagaGlimmer15> sessoes(o.vagas);
        struct GuardaVagas {
            std::vector<SessaoVagaGlimmer15>& s;
            PoolPaginasKVGlobalG15HIP& p;
            ~GuardaVagas() { for (auto& x : s) x.vaga.liberar(&p); }
        } guarda_vagas{sessoes, pool_kv};

        const uint32_t linhas_visao_vaga = visao_habilitada ? o.imagem_linhas_max : 0u;
        for (auto& s : sessoes) {
            s.vaga.inicializar(o.contexto, linhas_visao_vaga, executor.tem_dflash2());
        }

        // Auditoria 146 (ND-1): contabilidade determinística pelos bytes efetivamente alocados pela própria sessão
        // (sem usar delta global de MemAvailable/DXCore que penalizava o Glimmer por alocações de outros processos).
        auto bytes_alocados_sessao_propria = [&]() noexcept -> uint64_t {
            uint64_t total = executor.bytes_alocados_gpu() + pool_kv.bytes_alocados();
            for (const auto& sv : sessoes) {
                total += sv.vaga.bytes_alocados_gpu();
            }
            if (torre_visao) {
                total += torre_visao->bytes_alocados_gpu();
            }
            return total;
        };

        uint32_t total_pags = (o.lote_kv_paginas > 0u) ? o.lote_kv_paginas : (o.vagas * pags_por_vaga);
        if (orcamento_sessao_bytes > 0ull) {
            const uint64_t consumo_fixo_proprio = bytes_alocados_sessao_propria();
            const uint64_t consumo_comprometido = consumo_fixo_proprio + reserva_visao_orcamento;
            if (consumo_comprometido >= orcamento_sessao_bytes) {
                throw std::runtime_error(
                    "glimmer15: post-weights fixed GPU allocations plus ViT-G/14 reservation (" +
                    std::to_string(consumo_comprometido >> 20) +
                    " MiB) exceed orcamento_gpu_mb=" + std::to_string(o.orcamento_gpu_mb));
            }
            // Reviews LidIA A3 e A4: reserva pesos_vit + scratch_pico_vit em folga_kv e na validação de lote_kv_paginas
            const uint64_t folga_kv = orcamento_sessao_bytes - consumo_comprometido;
            if (o.lote_kv_paginas > 0u) {
                if (uint64_t(o.lote_kv_paginas) * bytes_por_pagina_kv > folga_kv) {
                    throw std::runtime_error(
                        "glimmer15: explicit lote_kv_paginas=" + std::to_string(o.lote_kv_paginas) +
                        " exceeds remaining orcamento_gpu_mb (" + std::to_string(folga_kv >> 20) +
                        " MiB available after ViT-G/14 reservation)");
                }
            } else {
                const uint64_t max_pags_orc = folga_kv / bytes_por_pagina_kv;
                const uint32_t piso_pags = std::max<uint32_t>(256u, pags_por_vaga);
                if (max_pags_orc < uint64_t(piso_pags)) {
                    throw std::runtime_error(
                        "glimmer15: remaining orcamento_gpu_mb (" + std::to_string(folga_kv >> 20) +
                        " MiB after ViT-G/14 reservation) cannot fit minimum KV pool for contexto=" +
                        std::to_string(o.contexto));
                }
                total_pags = static_cast<uint32_t>(
                    std::min<uint64_t>(uint64_t(total_pags), std::min<uint64_t>(max_pags_orc, 524288ull)));
            }
        }
        pool_kv.inicializar(total_pags, fmt_kv);

        struct GuardaNPU {
            ExecutorGlimmer15HIP& ex;
            bool& limpo;
            ~GuardaNPU() { if (!ex.encerrar_sessao_npu()) limpo = false; }
        } guarda_npu{executor, npu_limpa_out};

        cadeia_NPU_E3::EscopoMultiResidenteE3 escopo_multi_residente(o.multi_residente);
        cadeia_NPU_E3::EscopoOrcamentoRamE3 escopo_orcamento_ram(o.orcamento_ram_gb);
        cadeia_NPU_E3::EscopoModoEcoEnergiaE3 escopo_eco_npu(o.modo_eco);
        if (o.prefill_npu) {
            executor.montar_sessao_npu(caminho_utf8_g15(o.prefill_npu_diretorio),
                                       o.npu_mascara_camadas, o.modo_eco);
        }

        if (orcamento_sessao_bytes > 0ull) {
            const uint64_t alocado_final_proprio = bytes_alocados_sessao_propria() + reserva_visao_orcamento;
            if (alocado_final_proprio > orcamento_sessao_bytes) {
                throw std::runtime_error(
                    "glimmer15: total tracked session GPU usage (" + std::to_string(alocado_final_proprio >> 20) +
                    " MiB, excluding " + std::to_string(executor.bytes_anel_npu_registrados_hip() >> 20) +
                    " MiB host-pinned XRT NPU A/C rings) exceeds orcamento_gpu_mb=" +
                    std::to_string(o.orcamento_gpu_mb));
            }
        }

#if !defined(__HIP_DEVICE_COMPILE__)
        try {
            const auto mem_pronta = medir_memoria_processo(luid_do_dispositivo());
            std::fprintf(stderr, "%s\n", memoria_linha("troca_pronta", mem_pronta).c_str());
        } catch (const std::exception& e) {
            std::fprintf(stderr, "MEMORIA_TROCA_AVISO erro=%s\n", e.what());
        }
#endif

        const uint32_t k_anunciado = executor.tem_dflash2() ? 15u : 7u;
        const uint32_t total_pags_pronto = std::max<uint32_t>(256u, total_pags);
        if (o.prefixo_por_vaga) {
            std::fprintf(stderr,
                         "serve MTP pronto k=3 drf_k=%u modelo=muse-glimmer-1.5 fronteira_mensagem=1 bloco_lote=1 contexto=%u kv_cache=%s delta_e8m0=%d kv_pool_paginas=%u lote=%u prefixo=vaga\n",
                         k_anunciado, o.contexto, o.kv_cache.c_str(), int(pesos.delta_e8m0), total_pags_pronto, o.vagas);
        } else {
            std::fprintf(stderr,
                         "serve MTP pronto k=3 drf_k=%u modelo=muse-glimmer-1.5 fronteira_mensagem=1 bloco_lote=1 contexto=%u kv_cache=%s delta_e8m0=%d kv_pool_paginas=%u lote=%u\n",
                         k_anunciado, o.contexto, o.kv_cache.c_str(), int(pesos.delta_e8m0), total_pags_pronto, o.vagas);
        }
        std::fflush(stderr);

        auto responder_recusado = [&](const std::string& motivo) {
            std::fprintf(stderr, "recusa_protocolo estado=sem_mudanca motivo=%s\n", motivo.c_str());
            std::fflush(stderr);
            std::fprintf(protocolo, "recusado %s\n", motivo.c_str());
            std::fflush(protocolo);
        };
        auto responder_recusado_seq = [&](uint32_t slot, const std::string& motivo) {
            std::fprintf(stderr, "recusa_protocolo estado=sem_mudanca seq=%u motivo=%s\n", slot, motivo.c_str());
            std::fflush(stderr);
            std::fprintf(protocolo, "recusado_seq %u %s\n", slot, motivo.c_str());
            std::fflush(protocolo);
        };

        std::string linha;
        std::vector<int32_t> ids_bloco_reuso;
        ids_bloco_reuso.reserve(4096u);
        while (std::getline(std::cin, linha)) {
            if (!linha.empty() && linha.back() == '\r') linha.pop_back();
            const char* p_lin = linha.data();
            const char* const fim_lin = p_lin + linha.size();
            while (p_lin < fim_lin && eh_espaco_ascii_g15(*p_lin)) ++p_lin;
            if (p_lin >= fim_lin) continue;
            const char* ini_cmd = p_lin;
            while (p_lin < fim_lin && !eh_espaco_ascii_g15(*p_lin)) ++p_lin;
            const std::string_view cmd_sv(ini_cmd, static_cast<size_t>(p_lin - ini_cmd));

            if (cmd_sv == "bloco") {
                uint64_t slot = 0ull, pos = 0ull;
                const char* p_apos_slot = p_lin;
                const bool leu_slot = ler_u64_cursor_g15(p_apos_slot, fim_lin, slot);
                while (p_lin < fim_lin && eh_espaco_ascii_g15(*p_lin)) ++p_lin;
                if (p_lin >= fim_lin) { responder_recusado("malformed bloco"); continue; }
                const char* tok1_fim = p_lin;
                while (tok1_fim < fim_lin && !eh_espaco_ascii_g15(*tok1_fim)) ++tok1_fim;
                const char* tok2_ini = tok1_fim;
                while (tok2_ini < fim_lin && eh_espaco_ascii_g15(*tok2_ini)) ++tok2_ini;
                if (tok2_ini >= fim_lin) { responder_recusado("malformed bloco"); continue; }
                if (!leu_slot || slot >= o.vagas) {
                    responder_recusado("invalid slot in bloco"); continue;
                }
                auto& s = sessoes[size_t(slot)];
                if (!s.ativa) { responder_recusado_seq(uint32_t(slot), "free slot"); continue; }
                const char* p_cursor = p_apos_slot;
                if (!ler_u64_cursor_g15(p_cursor, fim_lin, pos) || pos != uint64_t(s.recebidos)) {
                    s.ativa = false; s.paginas_comprometidas = 0u;
                    responder_recusado_seq(uint32_t(slot), "invalid position in bloco"); continue;
                }
                const uint32_t rest = s.total_prompt - s.recebidos;
                if (!extrair_ids_bloco_rapido_g15(p_cursor, fim_lin, rest, ids_bloco_reuso)) {
                    s.ativa = false; s.paginas_comprometidas = 0u;
                    responder_recusado_seq(uint32_t(slot), "invalid tokens in bloco"); continue;
                }
                std::vector<int32_t> vis_idx;
                std::string err_v;
                const int map_rc = mapear_visao_bloco_g15(
                    s, s.recebidos, ids_bloco_reuso.data(), uint32_t(ids_bloco_reuso.size()), vis_idx, err_v);
                if (map_rc < 0) {
                    s.ativa = false; s.paginas_comprometidas = 0u;
                    responder_recusado_seq(uint32_t(slot), err_v); continue;
                }

                const uint32_t pos_antes = s.recebidos;
                const uint32_t m_bloco = uint32_t(ids_bloco_reuso.size());
                const uint32_t pos_depois = pos_antes + m_bloco;
                const bool eh_fim = (pos_depois == s.total_prompt);
                const uint32_t piso_taps = calcular_piso_taps_prompt_g15(s.total_prompt, o.prefixo_por_vaga);
                s.ultimo_token = executor.executar_prefill_bloco(
                    s.vaga, pool_kv, ids_bloco_reuso.data(), m_bloco, eh_fim,
                    (map_rc > 0) ? vis_idx.data() : nullptr, piso_taps);
                atualizar_fnv_e_guardas_bloco_g15(s, ids_bloco_reuso.data(), pos_antes, m_bloco, o.prefixo_por_vaga);
                if (eh_fim) {
                    std::fprintf(protocolo, "argmax %u %d%s\n", uint32_t(slot), s.ultimo_token,
                                 s.vaga.ultimo_campo_logprobs.c_str());
                } else {
                    std::fprintf(protocolo, "argmax %u omitido\n", uint32_t(slot));
                }
                std::fflush(protocolo);
                continue;
            }

            if (cmd_sv == "bloco_lote") {
                const char* p_cur = p_lin;
                uint64_t k_u64 = 0ull;
                if (!ler_u64_cursor_g15(p_cur, fim_lin, k_u64) ||
                    k_u64 < 2ull ||
                    k_u64 > uint64_t(ExecutorGlimmer15HIP::MAX_VAGAS_LOTE) ||
                    k_u64 > uint64_t(o.vagas)) {
                    responder_recusado("invalid slot count in bloco_lote");
                    continue;
                }
                const size_t k_vagas = static_cast<size_t>(k_u64);
                std::array<uint32_t, ExecutorGlimmer15HIP::MAX_VAGAS_LOTE> slots_lote{};
                std::array<uint32_t, ExecutorGlimmer15HIP::MAX_VAGAS_LOTE> comprimentos{};
                std::array<uint32_t, ExecutorGlimmer15HIP::MAX_VAGAS_LOTE> pisos_taps{};
                std::array<EstadoVagaGlimmer15HIP*, ExecutorGlimmer15HIP::MAX_VAGAS_LOTE> vagas_ptr{};
                uint32_t soma_n = 0u;
                bool cabecalho_ok = true;
                for (size_t b = 0u; b < k_vagas; ++b) {
                    uint64_t slot_u64 = 0ull;
                    uint64_t n_u64 = 0ull;
                    if (!ler_u64_cursor_g15(p_cur, fim_lin, slot_u64) ||
                        !ler_u64_cursor_g15(p_cur, fim_lin, n_u64) ||
                        slot_u64 >= uint64_t(o.vagas) ||
                        n_u64 < 1ull ||
                        n_u64 > uint64_t(ExecutorGlimmer15HIP::M_ONDA_PREFILL_PADRAO) ||
                        uint64_t(soma_n) + n_u64 > uint64_t(ExecutorGlimmer15HIP::M_ONDA_PREFILL_PADRAO)) {
                        cabecalho_ok = false;
                        break;
                    }
                    const uint32_t slot32 = static_cast<uint32_t>(slot_u64);
                    for (size_t j = 0u; j < b; ++j) {
                        if (slots_lote[j] == slot32) {
                            cabecalho_ok = false;
                            break;
                        }
                    }
                    if (!cabecalho_ok) break;
                    auto& s = sessoes[size_t(slot32)];
                    if (!s.ativa ||
                        !s.imagens.empty() ||
                        s.vaga.amostragem.logprobs != 0u ||
                        uint64_t(s.recebidos) + n_u64 != uint64_t(s.total_prompt)) {
                        cabecalho_ok = false;
                        break;
                    }
                    slots_lote[b] = slot32;
                    comprimentos[b] = static_cast<uint32_t>(n_u64);
                    pisos_taps[b] = calcular_piso_taps_prompt_g15(s.total_prompt, o.prefixo_por_vaga);
                    vagas_ptr[b] = &s.vaga;
                    soma_n += static_cast<uint32_t>(n_u64);
                }
                if (!cabecalho_ok) {
                    responder_recusado("invalid header or slot state in bloco_lote");
                    continue;
                }
                while (p_cur < fim_lin && eh_espaco_ascii_g15(*p_cur)) ++p_cur;
                if (p_cur >= fim_lin || *p_cur != ':' ||
                    ((p_cur + 1) < fim_lin && !eh_espaco_ascii_g15(p_cur[1]))) {
                    responder_recusado("missing colon separator in bloco_lote");
                    continue;
                }
                ++p_cur;
                if (!extrair_ids_exatos_bloco_lote_g15(p_cur, fim_lin, soma_n, ids_bloco_reuso)) {
                    responder_recusado("invalid tokens in bloco_lote");
                    continue;
                }

                std::array<int32_t, ExecutorGlimmer15HIP::MAX_VAGAS_LOTE> tokens_saida{};
                executor.executar_prefill_lote_curto(
                    pool_kv,
                    std::span<EstadoVagaGlimmer15HIP*>(vagas_ptr.data(), k_vagas),
                    ids_bloco_reuso.data(),
                    std::span<const uint32_t>(comprimentos.data(), k_vagas),
                    std::span<const uint32_t>(pisos_taps.data(), k_vagas),
                    std::span<int32_t>(tokens_saida.data(), k_vagas));

                std::string resp = "argmax_lote " + std::to_string(k_vagas);
                uint32_t off_tok = 0u;
                for (size_t b = 0u; b < k_vagas; ++b) {
                    auto& s = sessoes[size_t(slots_lote[b])];
                    const uint32_t n_b = comprimentos[b];
                    const uint32_t pos_antes = s.recebidos;
                    s.ultimo_token = tokens_saida[b];
                    atualizar_fnv_e_guardas_bloco_g15(
                        s, ids_bloco_reuso.data() + off_tok, pos_antes, n_b, o.prefixo_por_vaga);
                    off_tok += n_b;
                    resp += " " + std::to_string(slots_lote[b]) + " " + std::to_string(s.ultimo_token);
                }
                std::fprintf(protocolo, "%s\n", resp.c_str());
                std::fflush(protocolo);
                continue;
            }

            std::istringstream iss(linha);
            std::string cmd;
            if (!(iss >> cmd)) continue;

            if (cmd == "entrar") {
                std::string s_slot, s_tot, s_max, extra;
                if (!(iss >> s_slot >> s_tot >> s_max)) { responder_recusado("malformed entrar"); continue; }
                uint64_t slot = 0ull, total = 0ull, maximo = 0ull;
                if (!analisar_u64_g15(s_slot, slot) || slot >= o.vagas) {
                    responder_recusado("invalid slot in entrar"); continue;
                }
                megakernel::amostragem::ConfigAmostragemReq cfg_am{};
                uint32_t masc_am = 0u;
                bool erro_ext = false;
                std::string msg_err;
                bool fronteira_mensagem = false;
                std::vector<std::string> extras_reap;
                while (iss >> extra) {
                    if (extra == "fronteira_mensagem=1" && !fronteira_mensagem) {
                        fronteira_mensagem = true;
                        continue;
                    }
                    std::string err_c;
                    if (megakernel::amostragem::analisar_campo_amostragem(extra, cfg_am, masc_am, err_c)) continue;
                    if (!err_c.empty()) { erro_ext = true; msg_err = err_c; break; }
                    extras_reap.push_back(extra);
                }
                uint64_t base_reap = 0ull, fnv_reap = 0ull;
                if (!erro_ext && !extras_reap.empty()) {
                    if (!o.prefixo_por_vaga || extras_reap.size() != 2u ||
                        extras_reap[0].rfind("reaproveitar=", 0) != 0 ||
                        extras_reap[1].rfind("fnv=", 0) != 0 ||
                        !analisar_u64_g15(extras_reap[0].substr(13u), base_reap) || base_reap == 0ull ||
                        extras_reap[1].size() != 20u || !analisar_hex64_g15(extras_reap[1].substr(4u), fnv_reap)) {
                        erro_ext = true;
                        msg_err = "invalid prefix reuse arguments in entrar";
                    }
                }
                if (erro_ext || !analisar_u64_g15(s_tot, total) || !analisar_u64_g15(s_max, maximo) ||
                    total < 1ull || maximo < 1ull ||
                    total > uint64_t(o.contexto) || maximo > uint64_t(o.contexto) ||
                    total + maximo > uint64_t(o.contexto)) {
                    responder_recusado_seq(uint32_t(slot), msg_err.empty() ? "invalid parameters in entrar" : msg_err);
                    continue;
                }
                auto& s = sessoes[size_t(slot)];
                if (s.ativa) { responder_recusado_seq(uint32_t(slot), "slot occupied"); continue; }

                // Validação do prefixo salvo (`guardas_no_bloco`: fina `total - 16` ou grossa múltipla de `2048`) +
                // integridade da janela deslizante SWA-2048 (`ANEL_SWA = 4096`) ANTES de modificar o pool ou a vaga
                uint64_t fnv_ids_base_reap = 14695981039346656037ull;
                if (base_reap > 0ull) {
                    const bool casa_fina = (base_reap == s.vaga.prefixo_guardado_pos);
                    const bool casa_grossa = (base_reap == s.prefixo_grossa_pos);
                    const bool pos_valida = (base_reap <= uint64_t(s.vaga.posicao_atual));
                    const bool swa_ok = pos_valida && s.vaga.prefixo_swa_intacto(static_cast<uint32_t>(base_reap));
                    if (base_reap >= total || (!casa_fina && !casa_grossa) || !swa_ok) {
                        if (!swa_ok) {
                            s.vaga.esquecer_prefixo_guardado();
                            s.prefixo_grossa_pos = 0u;
                            s.prefixo_grossa_fnv = 0ull;
                            s.prefixo_grossa_fnv_ids = 0ull;
                            s.imagens_guardadas.clear();
                        }
                        responder_recusado_seq(uint32_t(slot), "reaproveitar outside the saved prefix");
                        continue;
                    }
                    const uint64_t fnv_esp = casa_fina ? s.vaga.prefixo_guardado_fnv : s.prefixo_grossa_fnv;
                    if (fnv_reap != fnv_esp) {
                        responder_recusado_seq(uint32_t(slot), "fnv differs from the saved prefix");
                        continue;
                    }
                    fnv_ids_base_reap = casa_fina ? s.vaga.prefixo_guardado_fnv_ids : s.prefixo_grossa_fnv_ids;
                }

                // Reserva antecipada de páginas do pool KV global (`pool_kv_cheio` limpo, nunca exceção fatal no meio da geração!)
                const uint32_t pags_req = static_cast<uint32_t>(
                    (total + maximo + uint64_t(dimensoes_glimmer15::PAGINA_KV_TOKENS) - 1ull) /
                    uint64_t(dimensoes_glimmer15::PAGINA_KV_TOKENS));
                if (pags_req > pool_kv.total_paginas()) {
                    responder_recusado_seq(uint32_t(slot), "request exceeds global KV page pool capacity");
                    continue;
                }
                uint64_t comprometidas_ativas = 0ull;
                uint64_t retidas_inativas_outras = 0ull;
                for (size_t k = 0u; k < sessoes.size(); ++k) {
                    if (k == size_t(slot)) continue;
                    if (sessoes[k].ativa) {
                        comprometidas_ativas += std::max<uint64_t>(
                            sessoes[k].paginas_comprometidas, sessoes[k].vaga.paginas_alocadas);
                    } else {
                        retidas_inativas_outras += sessoes[k].vaga.paginas_alocadas;
                    }
                }
                if (comprometidas_ativas + uint64_t(pags_req) > uint64_t(pool_kv.total_paginas())) {
                    responder_recusado_seq(uint32_t(slot), "pool_kv_cheio");
                    continue;
                }
                if (comprometidas_ativas + retidas_inativas_outras + uint64_t(pags_req) >
                    uint64_t(pool_kv.total_paginas())) {
                    for (size_t k = 0u; k < sessoes.size(); ++k) {
                        if (k == size_t(slot) || sessoes[k].ativa || sessoes[k].vaga.paginas_alocadas == 0u) continue;
                        retidas_inativas_outras -= sessoes[k].vaga.paginas_alocadas;
                        sessoes[k].vaga.truncar_para(pool_kv, 0u);
                        sessoes[k].vaga.esquecer_prefixo_guardado();
                        sessoes[k].prefixo_grossa_pos = 0u;
                        sessoes[k].prefixo_grossa_fnv = 0ull;
                        sessoes[k].prefixo_grossa_fnv_ids = 0ull;
                        sessoes[k].imagens_guardadas.clear();
                        if (comprometidas_ativas + retidas_inativas_outras + uint64_t(pags_req) <=
                            uint64_t(pool_kv.total_paginas())) {
                            break;
                        }
                    }
                }

                if (base_reap > 0ull) {
                    const uint32_t base32 = static_cast<uint32_t>(base_reap);
                    if (s.vaga.prefixo_guardado_pos > base32) {
                        s.vaga.esquecer_prefixo_guardado();
                    }
                    if (s.prefixo_grossa_pos > base32) {
                        s.prefixo_grossa_pos = 0u;
                        s.prefixo_grossa_fnv = 0ull;
                        s.prefixo_grossa_fnv_ids = 0ull;
                    }
                    std::erase_if(s.imagens_guardadas,
                                  [base32](const ImagemAtivaG15& im) { return im.inicio >= base32; });
                    s.vaga.truncar_para(pool_kv, base32);
                    s.fnv_ids_acumulado = fnv_ids_base_reap;
                } else {
                    s.vaga.truncar_para(pool_kv, 0u);
                    s.vaga.esquecer_prefixo_guardado();
                    s.prefixo_grossa_pos = 0u;
                    s.prefixo_grossa_fnv = 0ull;
                    s.prefixo_grossa_fnv_ids = 0ull;
                    s.imagens_guardadas.clear();
                    s.fnv_ids_acumulado = 14695981039346656037ull;
                }
                s.vaga.histerese_df2.encerrar_requisicao();
                s.vaga.amostragem = cfg_am;
                s.imagens.clear();
                s.linhas_visao_usadas = 0u;
                s.paginas_comprometidas = pags_req;
                s.total_prompt = static_cast<uint32_t>(total);
                s.base_reaproveitada = static_cast<uint32_t>(base_reap);
                s.recebidos = static_cast<uint32_t>(base_reap);
                s.max_saida = static_cast<uint32_t>(maximo);
                s.ultimo_token = -1;
                s.vaga.fronteira_mensagem = fronteira_mensagem;
                s.ativa = true;
                std::fprintf(protocolo, "entrou %u\n", uint32_t(slot));
                std::fflush(protocolo);
            } else if (cmd == "imagem") {
                std::string s_slot, s_ini, s_t, s_h, s_w, s_hash, s_fonte;
                if (!(iss >> s_slot >> s_ini >> s_t >> s_h >> s_w >> s_hash >> s_fonte)) {
                    responder_recusado("malformed imagem"); continue;
                }
                uint64_t slot = 0ull, ini = 0ull, gt = 0ull, gh = 0ull, gw = 0ull, hash_u64 = 0ull;
                if (!analisar_u64_g15(s_slot, slot) || slot >= o.vagas) {
                    responder_recusado("invalid slot in imagem"); continue;
                }
                auto& s = sessoes[size_t(slot)];
                if (!s.ativa) { responder_recusado_seq(uint32_t(slot), "free slot"); continue; }
                auto recusar_img = [&](const std::string& m) {
                    s.ativa = false; s.paginas_comprometidas = 0u; s.imagens.clear(); s.linhas_visao_usadas = 0u;
                    responder_recusado_seq(uint32_t(slot), m);
                };
                if (o.torre_visao.empty() || o.imagem_linhas_max == 0u) {
                    recusar_img("ViT-G/14 vision tower not configured"); continue;
                }
                if (!analisar_u64_g15(s_ini, ini) || !analisar_u64_g15(s_t, gt) ||
                    !analisar_u64_g15(s_h, gh) || !analisar_u64_g15(s_w, gw) ||
                    !analisar_hex64_g15(s_hash, hash_u64) || gt == 0ull || gh == 0ull || gw == 0ull ||
                    gt > uint64_t(o.imagem_linhas_max) || gh > uint64_t(o.imagem_linhas_max) ||
                    gw > uint64_t(o.imagem_linhas_max) ||
                    gt > uint64_t(o.imagem_linhas_max) / gh ||
                    (gt * gh) > uint64_t(o.imagem_linhas_max) / gw) {
                    if (gt > 0ull && gh > 0ull && gw > 0ull &&
                        (gt > uint64_t(o.imagem_linhas_max) || gh > uint64_t(o.imagem_linhas_max) ||
                         gw > uint64_t(o.imagem_linhas_max) || gt > uint64_t(o.imagem_linhas_max) / gh ||
                         (gt * gh) > uint64_t(o.imagem_linhas_max) / gw)) {
                        recusar_img("media tokens above imagem_linhas_max");
                    } else {
                        recusar_img("invalid geometry or hash in imagem");
                    }
                    continue;
                }
                const uint64_t n_tok64 = gt * gh * gw;
                if (n_tok64 > uint64_t(o.imagem_linhas_max - s.linhas_visao_usadas)) {
                    recusar_img("media tokens above imagem_linhas_max"); continue;
                }
                if (ini > uint64_t(s.total_prompt) || n_tok64 > uint64_t(s.total_prompt) - ini) {
                    recusar_img("media tokens exceed prompt length"); continue;
                }
                if (s_fonte == "prefixo") {
                    std::string extra_p;
                    if ((iss >> extra_p) || ini > uint64_t(s.base_reaproveitada) ||
                        n_tok64 > uint64_t(s.base_reaproveitada) - ini ||
                        std::any_of(s.imagens.begin(), s.imagens.end(),
                                    [](const ImagemAtivaG15& im) { return im.off_emb != UINT32_MAX; })) {
                        recusar_img("invalid imagem prefixo outside reused prefix"); continue;
                    }
                    const auto it_g = std::find_if(
                        s.imagens_guardadas.begin(), s.imagens_guardadas.end(),
                        [&](const ImagemAtivaG15& im) {
                            return im.inicio == uint32_t(ini) && im.grade_t == uint32_t(gt) &&
                                   im.h_m == uint32_t(gh) && im.w_m == uint32_t(gw) && im.hash == hash_u64;
                        });
                    if (it_g == s.imagens_guardadas.end()) {
                        recusar_img("imagem prefixo does not match saved prefix"); continue;
                    }
                    s.imagens.push_back({uint32_t(ini), uint32_t(gt), uint32_t(gh), uint32_t(gw), UINT32_MAX, hash_u64});
                    s.linhas_visao_usadas += uint32_t(n_tok64);
                    std::fprintf(protocolo, "imagem %u %u\n", uint32_t(slot), s.linhas_visao_usadas);
                    std::fflush(protocolo);
                    continue;
                }
                if (s_fonte != "pixels") { recusar_img("unsupported media source in glimmer15"); continue; }
                std::string s_sec, s_off, s_bytes, extra;
                uint64_t off_b = 0ull, tam_b = 0ull;
                if (!(iss >> s_sec >> s_off >> s_bytes) || (iss >> extra) ||
                    !analisar_u64_g15(s_off, off_b) || !analisar_u64_g15(s_bytes, tam_b)) {
                    recusar_img("malformed pixels section in imagem"); continue;
                }
                const uint64_t esp_b = n_tok64 * 4ull * uint64_t(dimensoes_glimmer15::VISAO_ENTRADA_PATCH) * 2ull;
                if (tam_b != esp_b) { recusar_img("pixel byte count mismatch for ViT-G/14"); continue; }

                // 1) Valida seção compartilhada de pixels e CRC-32 na CPU antes de alocar/executar na GPU
                std::vector<uint16_t> pixels;
                try {
                    pixels = megakernel::host_win::ler_secao_pixels(s_sec, off_b, tam_b);
                } catch (const std::exception& e) {
                    recusar_img(std::string("pixel section read failed: ") + e.what());
                    continue;
                }
                if (megakernel::glimmer15::crc32_pixels_glimmer15(pixels.data(), pixels.size() * 2u) != uint32_t(hash_u64)) {
                    recusar_img("CRC-32 mismatch in ViT-G/14 pixels");
                    continue;
                }

                // 2) Review LidIA A4 + Auditoria 146/147 (ND-1/ND-2): checa orçamento próprio da sessão e folga real do
                //    Pool Host Unificado incluindo bytes_scratch_vit_esta_imagem em TODAS as imagens (1ª e seguintes)!
                const uint64_t bytes_scratch_vit_esta_imagem =
                    megakernel::glimmer15::bytes_scratch_pico_vitg14_g15(uint32_t(n_tok64));
                const uint64_t bytes_pesos_faltantes_vit = torre_visao ? 0ull : bytes_pesos_vit_inspecionados;
                const uint64_t bytes_necessarios_vit = bytes_pesos_faltantes_vit + bytes_scratch_vit_esta_imagem;

                if (orcamento_sessao_bytes > 0ull) {
                    const uint64_t alocado_sessao = bytes_alocados_sessao_propria();
                    if (alocado_sessao + bytes_necessarios_vit > orcamento_sessao_bytes) {
                        recusar_img("ViT-G/14 rejected: image scratch above the tower reserved memory in orcamento_gpu_mb");
                        continue;
                    }
                }
                const uint64_t livre_pool_unificado = megakernel::host_win::consultar_livre_pool_host_unificado();
                if (livre_pool_unificado < bytes_necessarios_vit) {
                    recusar_img("ViT-G/14 rejected: insufficient free unified host/GPU pool memory");
                    continue;
                }

                // 3) Carrega a torre sob demanda na 1ª imagem válida (Auditoria 148 / ND-3: propaga erro fatal HIP!)
                if (!torre_visao) {
                    try {
                        torre_visao = std::make_unique<megakernel::glimmer15::ExecutorTorreViTG14HIP>(
                            caminho_utf8_g15(o.torre_visao), o.imagem_linhas_max);
                        std::fprintf(stderr, "VISAO_VITG14 torre_carregada linhas_max=%u bytes_pesos=%llu quant=%d shard=%s\n",
                                     o.imagem_linhas_max,
                                     static_cast<unsigned long long>(torre_visao->bytes_alocados_gpu()),
                                     int(torre_visao->quantizada_int4_int8()),
                                     o.torre_visao.c_str());
                        std::fflush(stderr);
                    } catch (const megakernel::glimmer15::ErroFatalHIPViTG14G15&) {
                        torre_visao.reset();
                        throw;
                    } catch (const std::exception& e) {
                        torre_visao.reset();
                        exigir_gpu_integra_pos_falha_visao_g15(s.vaga.stream_exec, "ViT-G/14 load");
                        recusar_img(std::string("ViT-G/14 load failed: ") + e.what());
                        continue;
                    }
                }

                // 4) Executa a torre (Auditoria 148 / ND-3: erro fatal HIP encerra/contamina; pré-condição/OOM recusa vaga)
                const uint32_t off_emb = s.linhas_visao_usadas;
                try {
                    torre_visao->executar(
                        pixels, uint32_t(gt), uint32_t(gh), uint32_t(gw),
                        s.vaga.buf_visao_emb + uint64_t(off_emb) * uint64_t(dimensoes_glimmer15::OCULTO),
                        s.vaga.stream_exec);
                } catch (const megakernel::glimmer15::ErroFatalHIPViTG14G15&) {
                    throw;
                } catch (const std::exception& e) {
                    exigir_gpu_integra_pos_falha_visao_g15(s.vaga.stream_exec, "ViT-G/14 execute");
                    recusar_img(std::string("ViT-G/14 execution failed: ") + e.what());
                    continue;
                }
                exigir_gpu_integra_pos_falha_visao_g15(nullptr, "ViT-G/14 post-execute");
                s.imagens.push_back({uint32_t(ini), uint32_t(gt), uint32_t(gh), uint32_t(gw), off_emb, hash_u64});
                s.linhas_visao_usadas += uint32_t(n_tok64);
                std::fprintf(protocolo, "imagem %u %u\n", uint32_t(slot), s.linhas_visao_usadas);
                std::fflush(protocolo);
            } else if (cmd == "passo") {
                std::string s_slot, s_id, s_pos, extra;
                if (!(iss >> s_slot >> s_id >> s_pos) || (iss >> extra)) {
                    responder_recusado("malformed passo"); continue;
                }
                uint64_t slot = 0ull, pos = 0ull;
                int64_t tid = 0;
                if (!analisar_u64_g15(s_slot, slot) || slot >= o.vagas) {
                    responder_recusado("invalid slot in passo"); continue;
                }
                auto& s = sessoes[size_t(slot)];
                if (!s.ativa) { responder_recusado_seq(uint32_t(slot), "free slot"); continue; }
                const bool ids_validos =
                    analisar_i64_g15(s_id, tid) && tid >= 0 && tid < dimensoes_glimmer15::VOCABULARIO &&
                    analisar_u64_g15(s_pos, pos);
                const bool em_prompt = (s.recebidos < s.total_prompt);
                const uint32_t dec_atual = em_prompt ? 0u : (s.vaga.posicao_atual - s.total_prompt);
                const bool pos_valida = ids_validos && (em_prompt
                    ? (pos == uint64_t(s.recebidos))
                    : (pos == uint64_t(s.vaga.posicao_atual) && (dec_atual + 1u) < s.max_saida &&
                       s.vaga.posicao_atual < o.contexto));
                if (!pos_valida) {
                    s.ativa = false; s.paginas_comprometidas = 0u;
                    responder_recusado_seq(uint32_t(slot), "invalid parameters in passo"); continue;
                }
                const int32_t id32 = static_cast<int32_t>(tid);
                std::vector<int32_t> vis_idx;
                std::string err_v;
                int map_rc = 0;
                if (em_prompt) {
                    map_rc = mapear_visao_bloco_g15(s, s.recebidos, &id32, 1u, vis_idx, err_v);
                    if (map_rc < 0) {
                        s.ativa = false; s.paginas_comprometidas = 0u;
                        responder_recusado_seq(uint32_t(slot), err_v); continue;
                    }
                }
                s.ultimo_token = executor.executar_passo_alvo(
                    s.vaga, pool_kv, &id32, 1u, (map_rc > 0) ? vis_idx.data() : nullptr);
                if (em_prompt) {
                    s.fnv_ids_acumulado = fnv1a_tokens_g15(s.fnv_ids_acumulado, &id32, 1u);
                    s.recebidos += 1u;
                }
                std::fprintf(protocolo, "argmax %u %d%s\n", uint32_t(slot), s.ultimo_token,
                             s.vaga.ultimo_campo_logprobs.c_str());
                std::fflush(protocolo);
            } else if (cmd == "mtp_lote") {
                std::vector<EstadoVagaGlimmer15HIP*> vagas_ptr;
                std::vector<uint32_t> slots_lote;
                std::vector<int32_t> ancoras;
                std::vector<uint32_t> limites;
                std::vector<bool> vista(o.vagas, false);
                std::string s_slot, s_anc, s_pos, s_lim;
                bool ok = true;
                while (iss >> s_slot) {
                    if (!(iss >> s_anc >> s_pos >> s_lim)) { ok = false; break; }
                    uint64_t slot = 0ull, pos = 0ull, lim = 0ull;
                    int64_t anc = 0;
                    if (!analisar_u64_g15(s_slot, slot) || slot >= o.vagas || vista[size_t(slot)] ||
                        !analisar_i64_g15(s_anc, anc) || anc < 0 || anc >= dimensoes_glimmer15::VOCABULARIO ||
                        !analisar_u64_g15(s_pos, pos) || !analisar_u64_g15(s_lim, lim) ||
                        lim < 1ull || lim > uint64_t(dimensoes_glimmer15::DF2_BLOCO_T)) {
                        ok = false; break;
                    }
                    auto& s = sessoes[size_t(slot)];
                    const uint32_t dec = s.vaga.posicao_atual - s.total_prompt;
                    if (!s.ativa || s.recebidos != s.total_prompt || pos != uint64_t(s.vaga.posicao_atual) ||
                        dec + 1u >= s.max_saida || s.vaga.posicao_atual >= o.contexto) {
                        ok = false; break;
                    }
                    vista[size_t(slot)] = true;
                    const uint32_t lim_ef = static_cast<uint32_t>(std::min<uint64_t>(lim, s.max_saida - 1u - dec));
                    slots_lote.push_back(static_cast<uint32_t>(slot));
                    vagas_ptr.push_back(&s.vaga);
                    ancoras.push_back(static_cast<int32_t>(anc));
                    limites.push_back(lim_ef);
                }
                if (!ok || vagas_ptr.empty()) { responder_recusado("invalid mtp_lote"); continue; }

                std::vector<ResultadoEspeculativoG15> saidas(vagas_ptr.size());
                executor.executar_passo_conjunto(pool_kv, vagas_ptr, ancoras, limites, saidas);

                std::string resp = "aceitos_lote";
                std::string campo_prop = " propostos=";
                for (size_t i = 0u; i < slots_lote.size(); ++i) {
                    const auto& r = saidas[i];
                    sessoes[slots_lote[i]].ultimo_token = r.ids[r.comprometidos - 1u];
                    resp += " " + std::to_string(slots_lote[i]) + " " + std::to_string(r.comprometidos);
                    for (uint32_t k = 0u; k < r.comprometidos; ++k) {
                        resp += " " + std::to_string(r.ids[k]);
                    }
                    if (i > 0u) campo_prop += ',';
                    campo_prop += std::to_string(r.propostos);
                }
                resp += campo_prop;
                std::fprintf(protocolo, "%s\n", resp.c_str());
                std::fflush(protocolo);
            } else if (cmd == "fim") {
                std::string s_slot, extra;
                if (!(iss >> s_slot)) break;
                if (iss >> extra) { responder_recusado("malformed fim"); continue; }
                uint64_t slot = 0ull;
                if (!analisar_u64_g15(s_slot, slot) || slot >= o.vagas) {
                    responder_recusado("invalid slot in fim"); continue;
                }
                auto& s = sessoes[size_t(slot)];
                if (!s.ativa) { responder_recusado_seq(uint32_t(slot), "free slot"); continue; }
                if (s.recebidos < s.total_prompt) {
                    responder_recusado_seq(uint32_t(slot), "fim before consuming prompt"); continue;
                }
                if (o.prefixo_por_vaga) {
                    if (s.vaga.prefixo_guardado_pos > 0u &&
                        !s.vaga.prefixo_swa_intacto(s.vaga.prefixo_guardado_pos)) {
                        s.vaga.esquecer_prefixo_guardado();
                    }
                    if (s.prefixo_grossa_pos > 0u &&
                        !s.vaga.prefixo_swa_intacto(s.prefixo_grossa_pos)) {
                        s.prefixo_grossa_pos = 0u;
                        s.prefixo_grossa_fnv = 0ull;
                        s.prefixo_grossa_fnv_ids = 0ull;
                    }
                    const uint32_t maior_guarda = std::max(s.vaga.prefixo_guardado_pos, s.prefixo_grossa_pos);
                    if (maior_guarda > 0u) {
                        s.vaga.truncar_para(pool_kv, maior_guarda);
                        std::erase_if(s.imagens_guardadas, [maior_guarda](const ImagemAtivaG15& im) {
                            return im.inicio >= maior_guarda;
                        });
                    } else {
                        s.vaga.truncar_para(pool_kv, 0u);
                        s.imagens_guardadas.clear();
                    }
                } else {
                    s.vaga.truncar_para(pool_kv, 0u);
                    s.vaga.esquecer_prefixo_guardado();
                    s.prefixo_grossa_pos = 0u;
                    s.prefixo_grossa_fnv = 0ull;
                    s.prefixo_grossa_fnv_ids = 0ull;
                    s.imagens_guardadas.clear();
                }
                s.vaga.histerese_df2.encerrar_requisicao();
                s.ativa = false;
                s.paginas_comprometidas = 0u;
                s.imagens.clear();
                s.linhas_visao_usadas = 0u;
                s.total_prompt = s.recebidos = s.base_reaproveitada = s.max_saida = 0u;
                s.ultimo_token = -1;
                std::fprintf(protocolo, "fim %u\n", uint32_t(slot));
                std::fflush(protocolo);
            } else {
                responder_recusado("unknown command: " + cmd);
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "RESULTADO glimmer15 failed with exception: %s\n", e.what());
        std::fflush(stderr);
        return 2;
    } catch (...) {
        std::fprintf(stderr, "RESULTADO glimmer15 failed non_standard_exception=yes\n");
        std::fflush(stderr);
        return 2;
    }
}

}  // namespace megakernel::host_win::glimmer15
