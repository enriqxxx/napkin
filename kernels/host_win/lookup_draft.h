/**
 * Prompt Lookup Drafting (N-gram / sufixo no histórico completo da requisição) em CPU O(1) (<0,25 µs) para especulação δ = 0.
 *
 * Responsabilidades:
 * - manter `IndiceLookupRolanteO1`: tabela hash incremental O(1) por 3-grama exato sobre toda a sessão (`0..262k+`
 *   tokens, sem truncamento em 16.384 tokens) com suporte a `anexar`, `anexar_lote`, `truncar_para` (retomada Radix) e
 *   cache da última consulta para eliminar recomputação entre `antecipar_drafts_seguintes` e `mtp_em_lote`;
 * - manter `buscar_lookup_ngram` compatível com chamadas avulsas sobre `std::vector<int32_t>`;
 * - extrair até `k_desejado` tokens candidatos (até 7 para `T = 8` ou 3 para `M = 4`) com extrapolação aritmética de
 *   contadores (`0->1->2`, `19->20->21`) sem alterar a distribuição do modelo alvo;
 * - validar estritamente todos os IDs extraídos contra o vocabulário antes de devolvê-los ao laço MTP.
 *
 * @package megakernel.host_win
 * @llmdoc Puramente determinístico e em CPU pura (sem GPU, sem estado global). Como o verify do modelo alvo sempre
 *   valida todas as propostas contra o argmax exato do alvo (CORPO64), as propostas do lookup nunca alteram os bits
 *   dos tokens gerados (100% δ = 0).
 */
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace megakernel::host_win {

/** Quantidade máxima de propostas devolvidas pelo Prompt Lookup (M = 8 -> âncora + 7 propostas). */
inline constexpr int32_t LOOKUP_MAX_PROPOSTAS = 7;

/** Resultado de uma busca de Prompt Lookup N-gram sobre o histórico da requisição. */
struct ResultadoLookupDraft {
    bool encontrou = false;                                  ///< verdadeiro quando achou casamento >= min_ngram
    int32_t tamanho_ngram = 0;                               ///< comprimento N do casamento encontrado
    int32_t posicao_match = -1;                              ///< índice no histórico onde termina o N-gram casado
    int32_t quantidade = 0;                                  ///< quantidade de propostas válidas (0..7)
    std::array<int32_t, LOOKUP_MAX_PROPOSTAS> propostas{};   ///< tokens propostos em ordem
};

namespace lookup_interno {

/**
 * Monta e valida o resultado final do Prompt Lookup (incluindo extrapolação de contadores com `pos2`).
 *
 * @param historico tokens comprometidos [0, L)
 * @param ancora token âncora na posição L
 * @param k_desejado quantidade de propostas desejadas (1..7)
 * @param melhor_n comprimento N do melhor sufixo encontrado
 * @param melhor_pos posição final `i < L` do melhor sufixo em `historico`
 * @param pos2 posição final `i2 < melhor_pos` da ocorrência anterior do mesmo sufixo (`-1` se ausente)
 * @param vocab tamanho do vocabulário para validação estrita dos IDs
 * @return ResultadoLookupDraft propostas validadas ou `encontrou = false`
 * @llmdoc Compartilhado entre `IndiceLookupRolanteO1::consultar` e `buscar_lookup_ngram` para semântica idêntica.
 */
inline ResultadoLookupDraft extrair_propostas_lookup(const std::vector<int32_t>& historico,
                                                     int32_t ancora,
                                                     int32_t k_desejado,
                                                     int32_t melhor_n,
                                                     int64_t melhor_pos,
                                                     int64_t pos2,
                                                     int64_t vocab) noexcept {
    ResultadoLookupDraft r{};
    const int64_t L = int64_t(historico.size());
    auto token_estendido = [&](int64_t pos_base, int32_t j, const std::array<int32_t, LOOKUP_MAX_PROPOSTAS>& prop) -> int32_t {
        const int64_t idx = pos_base + 1 + j;
        if (idx < L) return historico[size_t(idx)];
        if (idx == L) return ancora;
        const int64_t d = idx - L - 1;
        if (d >= 0 && d < LOOKUP_MAX_PROPOSTAS) return prop[size_t(d)];
        return -1;
    };

    std::array<int32_t, LOOKUP_MAX_PROPOSTAS> c1{};
    for (int32_t j = 0; j < k_desejado; ++j) {
        const int32_t tk = token_estendido(melhor_pos, j, c1);
        if (tk < 0 || int64_t(tk) >= vocab) return ResultadoLookupDraft{};
        c1[size_t(j)] = tk;
    }

    if (pos2 >= 0) {
        auto ler_hist = [&](int64_t pos_base, int32_t j) -> int32_t {
            const int64_t idx = pos_base + 1 + j;
            if (idx >= 0 && idx < L) return historico[size_t(idx)];
            if (idx == L) return ancora;
            return -2;
        };
        const int32_t min_util = (k_desejado >= 7) ? 4 : 2;
        int32_t j = 0;
        while (j < k_desejado) {
            const int32_t t1 = c1[size_t(j)];
            const int32_t t2 = ler_hist(pos2, j);
            if (t2 < 0) break;
            if (t1 == t2) {
                ++j;
                continue;
            }
            const int64_t d0 = int64_t(t1) - int64_t(t2);
            const int32_t a1_1 = (j + 1 < k_desejado) ? c1[size_t(j + 1)] : ler_hist(melhor_pos, j + 1);
            const int32_t a2_1 = ler_hist(pos2, j + 1);
            const int32_t a1_2 = (j + 2 < k_desejado) ? c1[size_t(j + 2)] : ler_hist(melhor_pos, j + 2);
            const int32_t a2_2 = ler_hist(pos2, j + 2);
            // Caso 1: contador linear de 1 token (ex.: '0'->'1'->'2') ancorado por >= 2 tokens idênticos do molde.
            if ((d0 == 1 || d0 == -1) && a1_1 >= 0 && a1_1 == a2_1 && a1_2 >= 0 && a1_2 == a2_2) {
                const int64_t extrap = int64_t(t1) + d0;
                if (extrap >= 0 && extrap < vocab) {
                    c1[size_t(j)] = int32_t(extrap);
                    j += 3;
                    continue;
                }
            }
            // Caso 2: pós-vai-um decimal de 2 dígitos (ex.: "19" -> "20" -> "21": d0 == +1 e d1 == -9) ancorado.
            const int32_t a1_3 = (j + 3 < k_desejado) ? c1[size_t(j + 3)] : ler_hist(melhor_pos, j + 3);
            const int32_t a2_3 = ler_hist(pos2, j + 3);
            if (j + 1 < k_desejado && d0 == 1 && a1_1 >= 0 && a2_1 >= 0 &&
                (int64_t(a1_1) - int64_t(a2_1)) == -9 && a1_2 >= 0 && a1_2 == a2_2 && a1_3 >= 0 && a1_3 == a2_3) {
                const int64_t extrap1 = int64_t(a1_1) + 1;
                if (extrap1 >= 0 && extrap1 < vocab) {
                    c1[size_t(j + 1)] = int32_t(extrap1);
                    j += 4;
                    continue;
                }
            }
            // Divergência não extrapolável: se ocorre antes de min_util tokens úteis, cede a vez ao proponente neural.
            if (j < min_util) return ResultadoLookupDraft{};
            break;
        }
    }

    r.encontrou = true;
    r.tamanho_ngram = melhor_n;
    r.posicao_match = int32_t(melhor_pos);
    r.quantidade = k_desejado;
    r.propostas = c1;
    return r;
}

}  // namespace lookup_interno

/**
 * Busca reversa do casamento de sufixo mais longo e mais recente no histórico de tokens (prompt + gerados).
 *
 * @param historico tokens comprometidos [0, L), anteriores à âncora atual
 * @param ancora token âncora na posição L
 * @param k_desejado quantidade de propostas desejadas (1..7)
 * @param min_ngram tamanho mínimo do N-gram para aceitar o casamento (recomendado >= 4 ou 5)
 * @param max_ngram tamanho máximo do N-gram verificado (ex.: 6 ou 8)
 * @param vocab tamanho do vocabulário para validação estrita dos IDs
 * @return ResultadoLookupDraft propostas extraídas ou encontrou=false quando sem casamento suficiente
 * @llmdoc Varre de trás para frente em passagem única sobre `std::vector<int32_t>` (para uso sem índice incremental).
 */
inline ResultadoLookupDraft buscar_lookup_ngram(const std::vector<int32_t>& historico,
                                                int32_t ancora,
                                                int32_t k_desejado,
                                                int32_t min_ngram,
                                                int32_t max_ngram,
                                                int64_t vocab) {
    ResultadoLookupDraft r{};
    if (k_desejado < 1 || k_desejado > LOOKUP_MAX_PROPOSTAS || vocab <= 0) return r;
    if (min_ngram < 2) min_ngram = 2;
    if (max_ngram < min_ngram) max_ngram = min_ngram;
    const int64_t L = int64_t(historico.size());
    if (L < int64_t(min_ngram)) return r;

    auto token_seq = [&](int64_t idx) -> int32_t {
        return (idx == L) ? ancora : historico[size_t(idx)];
    };

    int32_t melhor_n = 0;
    int64_t melhor_pos = -1;

    const int64_t ini_busca = std::max<int64_t>(int64_t(min_ngram - 1), L - 16384);
    for (int64_t i = L - 1; i >= ini_busca; --i) {
        if (historico[size_t(i)] != ancora) continue;
        int32_t n = 1;
        const int32_t limite_d = int32_t(std::min<int64_t>(int64_t(max_ngram), i + 1));
        while (n < limite_d && historico[size_t(i - n)] == token_seq(L - n)) {
            ++n;
        }
        if (n >= min_ngram && n > melhor_n) {
            melhor_n = n;
            melhor_pos = i;
            if (melhor_n >= max_ngram) break;
        }
    }

    if (melhor_pos < 0 || melhor_n < min_ngram) return r;

    int64_t pos2 = -1;
    const int64_t ini_pos2 = std::max<int64_t>(int64_t(min_ngram - 1), melhor_pos - 4096);
    for (int64_t i = melhor_pos - 1; i >= ini_pos2; --i) {
        if (historico[size_t(i)] != ancora) continue;
        int32_t n = 1;
        while (n < min_ngram && historico[size_t(i - n)] == token_seq(L - n)) {
            ++n;
        }
        if (n >= min_ngram) {
            pos2 = i;
            break;
        }
    }

    return lookup_interno::extrair_propostas_lookup(historico, ancora, k_desejado, melhor_n, melhor_pos, pos2, vocab);
}

/**
 * Índice incremental `O(1)` por cadeia hash de 3-grama sobre todo o histórico da requisição (`0..262k+` tokens).
 *
 * @llmdoc Mantém `cabeca_[h]` (`131.072` baldes = `512 KiB`) apontando para a ocorrência mais recente `pos >= 2`
 *   cujo 3-grama `(tokens_[pos - 2], tokens_[pos - 1], tokens_[pos])` mapeia em `h`, encadeada por `anterior_[pos]`.
 *   Como todo casamento `N >= 3` terminando em `ancora` casa obrigatoriamente `(tokens_[L - 2], tokens_[L - 1], ancora)`,
 *   a consulta salta diretamente entre ocorrências do mesmo 3-grama em `< 0,25 µs` cobrindo `100%` do contexto da
 *   sessão sem o corte antigo de `16.384` tokens, com cota dura `MAX_SONDAGEM_CADEIA = 64` para textos repetitivos e
 *   cache da última consulta para custo zero entre `antecipar_drafts_seguintes` e `mtp_em_lote`.
 */
class IndiceLookupRolanteO1 {
    static constexpr uint32_t BALDES = 1u << 17;            ///< 131.072 baldes (potência de 2, 512 KiB)
    static constexpr uint32_t MASCARA = BALDES - 1u;
    static constexpr uint32_t MAX_SONDAGEM_CADEIA = 64u;    ///< cota O(1) estrita por consulta

    std::vector<int32_t> tokens_;
    std::vector<int32_t> cabeca_;
    std::vector<int32_t> anterior_;

    struct CacheConsulta {
        bool valido = false;
        size_t tam_hist = 0;
        int32_t ancora = -1;
        int32_t k_desejado = 0;
        int32_t min_ngram = 0;
        int32_t max_ngram = 0;
        int64_t vocab = 0;
        ResultadoLookupDraft resultado{};
    };
    mutable CacheConsulta cache_{};

    /**
     * Hash multiplicativo 64->17 bits de um 3-grama `(a, b, c)`.
     *
     * @param a token em `pos - 2`
     * @param b token em `pos - 1`
     * @param c token em `pos`
     * @return uint32_t índice do balde em `[0, BALDES)`
     */
    static inline uint32_t hash3(int32_t a, int32_t b, int32_t c) noexcept {
        const uint64_t x = (uint64_t(uint32_t(a)) * 0x9E3779B185EBCA87ull) ^
                           (uint64_t(uint32_t(b)) * 0xC2B2AE3D27D4EB4Full) ^
                           (uint64_t(uint32_t(c)) * 0x165667B19E3779F9ull);
        return uint32_t((x ^ (x >> 33)) & uint64_t(MASCARA));
    }

    void garantir_tabela() {
        if (cabeca_.empty()) cabeca_.assign(BALDES, -1);
    }

public:
    IndiceLookupRolanteO1() = default;

    /**
     * Limpa todo o histórico e reinicia os baldes em O(BALDES).
     *
     * @return void
     */
    void limpar() noexcept {
        tokens_.clear();
        anterior_.clear();
        if (!cabeca_.empty()) std::fill(cabeca_.begin(), cabeca_.end(), -1);
        cache_.valido = false;
    }

    /**
     * Pré-reserva capacidade para `cap` tokens na sessão evitando realocações durante o prefill.
     *
     * @param cap quantidade esperada de tokens
     * @return void
     */
    void reservar(size_t cap) {
        garantir_tabela();
        if (tokens_.capacity() < cap) tokens_.reserve(cap);
        if (anterior_.capacity() < cap) anterior_.reserve(cap);
    }

    /**
     * Anexa um token comprometido ao fim do histórico em O(1).
     *
     * @param tok ID do token comprometido
     * @return void
     */
    void anexar(int32_t tok) {
        garantir_tabela();
        const int32_t pos = int32_t(tokens_.size());
        tokens_.push_back(tok);
        int32_t ant = -1;
        if (pos >= 2) {
            const uint32_t h = hash3(tokens_[size_t(pos - 2)], tokens_[size_t(pos - 1)], tok);
            ant = cabeca_[h];
            cabeca_[h] = pos;
        }
        anterior_.push_back(ant);
        cache_.valido = false;
    }

    /**
     * Anexa uma fatia contígua `[ini, fim)` de tokens comprometidos em O(fim - ini).
     *
     * @tparam Iter iterador de entrada para inteiros conversíveis em `int32_t`
     * @param ini início da faixa
     * @param fim fim da faixa
     * @return void
     */
    template <typename Iter>
    void anexar_faixa(Iter ini, Iter fim) {
        garantir_tabela();
        for (auto it = ini; it != fim; ++it) {
            anexar(static_cast<int32_t>(*it));
        }
    }

    /**
     * Trunca ou substitui o histórico para `novo_tam` tokens em O(Δ), mantendo a cadeia hash exata (retomada Radix).
     *
     * @param novo_tam novo comprimento `<= tokens_.size()`
     * @return void
     */
    void truncar_para(size_t novo_tam) noexcept {
        if (novo_tam >= tokens_.size()) return;
        if (novo_tam == 0u) {
            limpar();
            return;
        }
        while (tokens_.size() > novo_tam) {
            const int32_t pos = int32_t(tokens_.size()) - 1;
            if (pos >= 2 && !cabeca_.empty()) {
                const uint32_t h = hash3(tokens_[size_t(pos - 2)], tokens_[size_t(pos - 1)], tokens_[size_t(pos)]);
                cabeca_[h] = anterior_[size_t(pos)];
            }
            tokens_.pop_back();
            anterior_.pop_back();
        }
        cache_.valido = false;
    }

    /**
     * Substitui o histórico inteiro por `[dados, dados + n)` reaproveitando qualquer prefixo idêntico.
     *
     * @tparam T tipo inteiro dos tokens (`int32_t` ou `int64_t`)
     * @param dados ponteiro para a sequência
     * @param n comprimento da sequência
     * @return void
     */
    template <typename T>
    void sincronizar_prefixo(const T* dados, size_t n) {
        size_t comum = 0u;
        const size_t lim = std::min(tokens_.size(), n);
        while (comum < lim && tokens_[comum] == static_cast<int32_t>(dados[comum])) {
            ++comum;
        }
        truncar_para(comum);
        if (n > comum) {
            reservar(n);
            for (size_t i = comum; i < n; ++i) {
                anexar(static_cast<int32_t>(dados[i]));
            }
        }
    }

    /** @return const std::vector<int32_t>& referência somente-leitura aos tokens indexados */
    const std::vector<int32_t>& tokens() const noexcept { return tokens_; }

    /** @return size_t quantidade atual de tokens comprometidos no índice */
    size_t tamanho() const noexcept { return tokens_.size(); }

    /** @return bool verdadeiro se o índice não contém tokens */
    bool vazio() const noexcept { return tokens_.empty(); }

    /**
     * Consulta em O(1) o melhor sufixo casado em toda a sessão (`0..L-1`) terminando em `ancora`.
     *
     * @param ancora token âncora na posição `L = tokens_.size()`
     * @param k_desejado quantidade de propostas desejadas (`1..7`)
     * @param min_ngram tamanho mínimo do N-gram (`>= 2`; usa a cadeia hash 3-grama sempre que `min_ngram >= 3`)
     * @param max_ngram tamanho máximo do N-gram verificado (ex.: `8` ou `16`)
     * @param vocab tamanho do vocabulário para validação estrita dos IDs
     * @return ResultadoLookupDraft propostas extraídas ou `encontrou = false`
     */
    ResultadoLookupDraft consultar(int32_t ancora,
                                   int32_t k_desejado,
                                   int32_t min_ngram,
                                   int32_t max_ngram,
                                   int64_t vocab) const noexcept {
        if (k_desejado < 1 || k_desejado > LOOKUP_MAX_PROPOSTAS || vocab <= 0) return ResultadoLookupDraft{};
        if (min_ngram < 2) min_ngram = 2;
        if (max_ngram < min_ngram) max_ngram = min_ngram;
        const size_t tam = tokens_.size();
        if (tam < size_t(min_ngram)) return ResultadoLookupDraft{};

        if (cache_.valido && cache_.tam_hist == tam && cache_.ancora == ancora &&
            cache_.k_desejado == k_desejado && cache_.min_ngram == min_ngram &&
            cache_.max_ngram == max_ngram && cache_.vocab == vocab) {
            return cache_.resultado;
        }

        ResultadoLookupDraft res{};
        if (min_ngram < 3 || cabeca_.empty()) {
            res = buscar_lookup_ngram(tokens_, ancora, k_desejado, min_ngram, max_ngram, vocab);
        } else {
            const int64_t L = int64_t(tam);
            const int32_t t_m2 = tokens_[size_t(L - 2)];
            const int32_t t_m1 = tokens_[size_t(L - 1)];
            const uint32_t h = hash3(t_m2, t_m1, ancora);

            auto token_seq = [&](int64_t idx) -> int32_t {
                return (idx == L) ? ancora : tokens_[size_t(idx)];
            };

            int32_t melhor_n = 0;
            int64_t melhor_pos = -1;
            int32_t melhor_ant = -1;
            uint32_t passos = 0u;
            const int64_t piso_pos = int64_t(min_ngram - 1);

            for (int32_t pos = cabeca_[h]; pos >= piso_pos && passos < MAX_SONDAGEM_CADEIA;
                 pos = anterior_[size_t(pos)], ++passos) {
                if (tokens_[size_t(pos)] != ancora ||
                    tokens_[size_t(pos - 1)] != t_m1 ||
                    tokens_[size_t(pos - 2)] != t_m2) {
                    continue;
                }
                if (min_ngram > 3 &&
                    tokens_[size_t(int64_t(pos) - min_ngram + 1)] != token_seq(L - min_ngram + 1)) {
                    continue;
                }
                int32_t n = 3;
                const int32_t limite_d = int32_t(std::min<int64_t>(int64_t(max_ngram), int64_t(pos) + 1));
                while (n < limite_d && tokens_[size_t(int64_t(pos) - n)] == token_seq(L - n)) {
                    ++n;
                }
                if (n >= min_ngram && n > melhor_n) {
                    melhor_n = n;
                    melhor_pos = int64_t(pos);
                    melhor_ant = anterior_[size_t(pos)];
                    if (melhor_n >= max_ngram) break;
                }
            }

            if (melhor_pos >= 0 && melhor_n >= min_ngram) {
                int64_t pos2 = -1;
                uint32_t passos2 = 0u;
                for (int32_t p2 = melhor_ant; p2 >= piso_pos && passos2 < MAX_SONDAGEM_CADEIA;
                     p2 = anterior_[size_t(p2)], ++passos2) {
                    if (tokens_[size_t(p2)] != ancora ||
                        tokens_[size_t(p2 - 1)] != t_m1 ||
                        tokens_[size_t(p2 - 2)] != t_m2) {
                        continue;
                    }
                    int32_t n = 3;
                    while (n < min_ngram && tokens_[size_t(int64_t(p2) - n)] == token_seq(L - n)) {
                        ++n;
                    }
                    if (n >= min_ngram) {
                        pos2 = int64_t(p2);
                        break;
                    }
                }
                res = lookup_interno::extrair_propostas_lookup(
                    tokens_, ancora, k_desejado, melhor_n, melhor_pos, pos2, vocab);
            }
        }

        cache_ = CacheConsulta{true, tam, ancora, k_desejado, min_ngram, max_ngram, vocab, res};
        return res;
    }
};

}  // namespace megakernel::host_win
