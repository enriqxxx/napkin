/**
 * Recursos compartilhados pertencentes ao grafo proprietário E3.
 * Responsabilidades: separar aquisição de construção, preservar registro parcial
 * e verificar desregistro antes de liberar o BO pai.
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc Nenhum destrutor tenta confirmar quiescência ou desregistrar memória.
 *   O owner integral mantém estes objetos até fechamento explícito confirmado.
 */
#pragma once
#include "programa_e3.hip.h"
#include "api_xrt_e3.h"
#include <memory>

namespace cadeia_NPU_E3 {

/** BO e registro HIP sob fechamento explícito do owner integral.
 * @llmdoc O objeto vazio entra no owner antes de adquirir BO/registro. Se
 *   GetDevicePointer falhar, registrado continua verdadeiro e o pai permanece. */
struct BufferCompartilhado {
  std::unique_ptr<xrt::bo> buffer;
  void *host = nullptr;
  void *GPU = nullptr;
  size_t capacidade = 0;
  bool registrado = false;

  /** Constrói somente estado host vazio.
   * @return BufferCompartilhado sem BO ou registro
   * @llmdoc Nenhuma API HIP/XRT chamada pelo construtor. */
  BufferCompartilhado() = default;
  BufferCompartilhado(const BufferCompartilhado &) = delete;
  BufferCompartilhado &operator=(const BufferCompartilhado &) = delete;

  /** Adquire BO e registro depois de o objeto já pertencer à operação.
   * @param dispositivo dispositivo conservado pela base
   * @param grupo grupo do argumento no kernel
   * @param bytes tamanho útil positivo
   * @param admissao capacidade privada do owner qualificado
   * @return void
   * @throws std::exception falha XRT/HIP ou contrato inválido
   * @llmdoc Recusa sem capacidade antes de qualquer recurso. Uma falha parcial
   *   não chama unregister escondido nem destrói o armazenamento adquirido. */
  void montar(xrt::device &dispositivo, int grupo, size_t bytes,
      const AdmissaoNormalEntradaE3 *admissao) {
    exigir_admissao_normal_E3(admissao);
    if (buffer || !bytes || bytes > SIZE_MAX - 65535)
      throw std::invalid_argument("invalid E3 BO assembly");
    capacidade = ((bytes + 65535) / 65536) * 65536;
    buffer = std::make_unique<xrt::bo>(dispositivo, capacidade, xrt::bo::flags::host_only, grupo);
    host = buffer->map<void *>();
    // Mantém registro fino (hipHostRegisterMapped sem CoarseGrained) para coerência NPU→GPU.
    verificar_orquestracao_HIP(hipHostRegister(host, capacidade, hipHostRegisterMapped));
    registrado = true;
    verificar_orquestracao_HIP(hipHostGetDevicePointer(&GPU, host, 0));
    if ((reinterpret_cast<uintptr_t>(GPU) & 15u) != 0u) {
      throw ErroIntegracao("E3 BO GPU pointer misaligned for 16 B dwordx4 loads");
    }
  }

  /** Desregistra e libera somente depois da quiescência comprovada pelo owner.
   * @return void
   * @throws std::runtime_error erro HIP, conservando BO/registro ainda ativos
   * @llmdoc O retorno de unregister é condição obrigatória para reset do BO.
   *   Não há destrutor com cleanup automático que contorne essa ordem. */
  void fechar() {
    if (registrado) {
      verificar_orquestracao_HIP(hipHostUnregister(host));
      registrado = false;
      GPU = nullptr;
    }
    buffer.reset();
    host = nullptr;
    capacidade = 0;
  }
};

/** BO XRT `host_only` exclusivo para ponte host CPU↔NPU (`C_gu` e `A_dn`), sem registro HIP na GPU.
 * @llmdoc Elimina `hipHostRegister` nos buffers intermediários que a GPU nunca lê nem escreve, habilitando leitura e
 *   escrita WB cacheada L1/L2/L3 em AVX2 com coerência oficial XRT (`FROM_DEVICE` / `TO_DEVICE`). */
struct BufferCacheavelHostE3 {
  std::unique_ptr<xrt::bo> buffer;
  void *host = nullptr;
  size_t capacidade = 0;

  /** Constrói estado vazio sem invocar APIs de driver.
   * @return BufferCacheavelHostE3 vazio */
  BufferCacheavelHostE3() = default;
  BufferCacheavelHostE3(const BufferCacheavelHostE3 &) = delete;
  BufferCacheavelHostE3 &operator=(const BufferCacheavelHostE3 &) = delete;

  /** Aloca, zera e sincroniza um BO XRT `host_only` arredondado a `64 KiB` e alinhado a `32 B` para AVX2.
   * @param dispositivo dispositivo XRT aberto pela sessão E3
   * @param grupo grupo de memória do argumento do kernel NPU
   * @param bytes tamanho útil positivo em bytes
   * @param admissao capacidade privada qualificada da sessão E3
   * @return void
   * @throws std::exception falha XRT ou ponteiro desalinhado */
  void montar(xrt::device &dispositivo, int grupo, size_t bytes,
              const AdmissaoNormalEntradaE3 *admissao) {
    exigir_admissao_normal_E3(admissao);
    if (buffer || !bytes || bytes > SIZE_MAX - 65535)
      throw std::invalid_argument("invalid E3 host-bridge BO assembly");
    capacidade = ((bytes + 65535) / 65536) * 65536;
    buffer = std::make_unique<xrt::bo>(dispositivo, capacidade, xrt::bo::flags::host_only, grupo);
    host = buffer->map<void *>();
    if (!host || (reinterpret_cast<uintptr_t>(host) & 31u) != 0u) {
      throw ErroIntegracao("E3 host-bridge BO host pointer misaligned for 32 B AVX2 transfers");
    }
    std::memset(host, 0, capacidade);
    buffer->sync(XCL_BO_SYNC_BO_TO_DEVICE, capacidade, 0);
  }

  /** Libera o BO após quiescência comprovada do trabalhador XRT e do pool AVX2.
   * @return void */
  void fechar() noexcept {
    buffer.reset();
    host = nullptr;
    capacidade = 0;
  }
};
} // namespace cadeia_NPU_E3
