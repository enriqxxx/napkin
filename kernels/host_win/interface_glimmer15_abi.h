/**
 * Contrato ABI C-POD para transferência segura dos ponteiros device dos pesos do Muse Glimmer 1.5 (`30B`) entre o
 * processo residente (`residente_pesos.exe` / `napkin-resident`) e a biblioteca do motor (`mk395_motor.dll` /
 * `libnapkin-engine.so`).
 *
 * Responsabilidades:
 * - definir `TabelaPesosGlimmer15ABI` estritamente `std::is_trivially_copyable`, sem `std::vector`, `std::string` nem
 *   alocadores de CRT, permitindo travessia segura da fronteira DLL no Windows (CRTs estáticas separadas) e `.so` no Linux;
 * - converter `PesosGlimmer15GPU` (dono RAII no residente) para `TabelaPesosGlimmer15ABI` (`exportar_abi_glimmer15`) e
 *   reconstruir uma visão somente-leitura sem posse (`importar_abi_glimmer15`) dentro da biblioteca do motor, conferindo
 *   `magica`, `versao`, `tamanho_bytes` e `validar_completude()` em modo fail-loud.
 *
 * @package megakernel.host_win.glimmer15
 * @llmdoc Espelha `interface_mistral5_abi.h`: o residente entrega `&tabela_glimmer15_abi` dentro de
 *   `InterfaceMotor.bancos[0]` (`{endereco, sizeof(TabelaPesosGlimmer15ABI)}`) sem alterar `InterfaceMotor`.
 */
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "carregador_pesos_glimmer15.h"

namespace megakernel::host_win::glimmer15 {

/** Assinatura mágica ("G15NAPKN") para conferência da ABI entre residente e biblioteca do motor. */
inline constexpr uint64_t MAGICA_ABI_GLIMMER15 = 0x4731354E41504B4EULL;
/** Versão vigente da estrutura `TabelaPesosGlimmer15ABI` (`v4`: super-slabs `512 MiB` alinhados a páginas `2 MiB` sem reserva ociosa). */
inline constexpr uint32_t VERSAO_ABI_GLIMMER15 = 4u;

/**
 * Estrutura C-POD com todos os ponteiros device dos pesos residentes do Muse Glimmer 1.5 (`30B`).
 *
 * @llmdoc Nenhum campo possui destrutor nem depende de CRT: a DLL lê apenas os ponteiros GPU e nunca chama `hipFree`.
 */
struct TabelaPesosGlimmer15ABI {
    uint64_t magica = MAGICA_ABI_GLIMMER15;
    uint32_t versao = VERSAO_ABI_GLIMMER15;
    uint32_t tamanho_bytes = 0u;
    uint32_t modo = 0u;
    uint32_t delta_e8m0 = 1u;
    uint32_t int8_6b_patch = 1u;
    uint32_t reservado = 0u;
    uint64_t bytes_alocados_total = 0ull;
    uint64_t bytes_economizados_lossless = 0ull;

    uint16_t* embed_tokens_bf16 = nullptr;
    megakernel::glimmer15::MatrizDensaGlimmer15GPU embed_tokens{};
    uint16_t* lm_head_bf16 = nullptr;
    megakernel::glimmer15::MatrizDensaGlimmer15GPU lm_head{};
    uint16_t* norm_final = nullptr;

    PesosCamadaGlimmer15GPU camadas[dimensoes_glimmer15::CAMADAS]{};
};

static_assert(std::is_trivially_copyable_v<TabelaPesosGlimmer15ABI>,
              "TabelaPesosGlimmer15ABI must be trivially copyable to cross the DLL/CRT boundary");

/**
 * Exporta os ponteiros device de um `PesosGlimmer15GPU` já validado para `TabelaPesosGlimmer15ABI`.
 *
 * @param pesos contêiner RAII dono dos pesos no processo residente
 * @return TabelaPesosGlimmer15ABI tabela C-POD pronta para entrega via `InterfaceMotor`
 * @throws std::runtime_error se `pesos` não passar em `validar_completude()`
 */
inline TabelaPesosGlimmer15ABI exportar_abi_glimmer15(const PesosGlimmer15GPU& pesos) {
    pesos.validar_completude();
    TabelaPesosGlimmer15ABI abi{};
    abi.magica = MAGICA_ABI_GLIMMER15;
    abi.versao = VERSAO_ABI_GLIMMER15;
    abi.tamanho_bytes = uint32_t(sizeof(TabelaPesosGlimmer15ABI));
    abi.modo = uint32_t(pesos.modo);
    abi.delta_e8m0 = pesos.delta_e8m0 ? 1u : 0u;
    abi.int8_6b_patch = pesos.int8_6b_patch ? 1u : 0u;
    abi.bytes_alocados_total = pesos.bytes_alocados_total;
    abi.bytes_economizados_lossless = pesos.bytes_economizados_lossless;
    abi.embed_tokens_bf16 = pesos.embed_tokens_bf16;
    abi.embed_tokens = pesos.embed_tokens;
    abi.lm_head_bf16 = pesos.lm_head_bf16;
    abi.lm_head = pesos.lm_head;
    abi.norm_final = pesos.norm_final;
    for (int i = 0; i < dimensoes_glimmer15::CAMADAS; ++i) {
        abi.camadas[i] = pesos.camadas[size_t(i)];
    }
    return abi;
}

/**
 * Importa `TabelaPesosGlimmer15ABI` em um `PesosGlimmer15GPU` somente-leitura (sem posse das alocações do pool unificado).
 *
 * @param abi tabela entregue pelo residente em `InterfaceMotor.bancos[0]`
 * @return PesosGlimmer15GPU visão validada com `alocacoes_pool_` vazio (o destrutor não libera a memória do residente)
 * @throws std::runtime_error se `magica`, `versao`, `tamanho_bytes`, `modo` ou `validar_completude()` falharem
 * @llmdoc Preserva isolamento estrito de CRT/alocador entre o processo residente e a biblioteca compartilhada do motor.
 */
inline PesosGlimmer15GPU importar_abi_glimmer15(const TabelaPesosGlimmer15ABI& abi) {
    if (abi.magica != MAGICA_ABI_GLIMMER15) {
        throw std::runtime_error("TabelaPesosGlimmer15ABI: invalid magic signature");
    }
    if (abi.versao != VERSAO_ABI_GLIMMER15 || abi.tamanho_bytes != uint32_t(sizeof(TabelaPesosGlimmer15ABI))) {
        throw std::runtime_error("TabelaPesosGlimmer15ABI: version or size mismatch between resident and engine");
    }
    if (abi.modo != uint32_t(ModoCargaGlimmer15::NormalINT8) &&
        abi.modo != uint32_t(ModoCargaGlimmer15::FastMXFP4)) {
        throw std::runtime_error("TabelaPesosGlimmer15ABI: invalid load mode (" + std::to_string(abi.modo) + ")");
    }
    PesosGlimmer15GPU pesos{};
    pesos.modo = (abi.modo == uint32_t(ModoCargaGlimmer15::FastMXFP4))
        ? ModoCargaGlimmer15::FastMXFP4
        : ModoCargaGlimmer15::NormalINT8;
    pesos.delta_e8m0 = (abi.delta_e8m0 != 0u);
    pesos.int8_6b_patch = (abi.int8_6b_patch != 0u);
    pesos.bytes_alocados_total = abi.bytes_alocados_total;
    pesos.bytes_economizados_lossless = abi.bytes_economizados_lossless;
    pesos.embed_tokens_bf16 = abi.embed_tokens_bf16;
    pesos.embed_tokens = abi.embed_tokens;
    pesos.lm_head_bf16 = abi.lm_head_bf16;
    pesos.lm_head = abi.lm_head;
    pesos.norm_final = abi.norm_final;
    for (int i = 0; i < dimensoes_glimmer15::CAMADAS; ++i) {
        pesos.camadas[size_t(i)] = abi.camadas[i];
    }
    pesos.validar_completude();
    return pesos;
}

}  // namespace megakernel::host_win::glimmer15
