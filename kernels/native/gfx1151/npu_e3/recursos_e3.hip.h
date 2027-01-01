/**
 * Recursos compartilhados e buffers zero-pin pertencentes ao grafo proprietário E3.
 * Responsabilidades: separar aquisição de construção, preservar registro parcial
 * e verificar desregistro antes de liberar o BO pai nos anéis ativos (`BufferCompartilhado`),
 * prover buffers WB cacheáveis para pontes host CPU↔NPU (`BufferCacheavelHostE3`) e
 * prover BOs `host_only` zero-pin com registro GPU `CoarseGrained` estritamente efêmero
 * durante a montagem para todos os pesos imutáveis `B` da NPU (`BufferPesoSomenteNPUE3`).
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc Nenhum destrutor de `BufferCompartilhado` tenta confirmar quiescência ou desregistrar memória.
 *   O owner integral mantém estes objetos até fechamento explícito confirmado.
 */
#pragma once
#include "programa_e3.hip.h"
#include "api_xrt_e3.h"
#include "../../../host_win/pool_host_unificado.h"
#include <cstring>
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
   * @return BufferCacheavelHostE3 vazio
   * @llmdoc Nenhuma alocação XRT ocorre na construção. */
  BufferCacheavelHostE3() = default;
  BufferCacheavelHostE3(const BufferCacheavelHostE3 &) = delete;
  BufferCacheavelHostE3 &operator=(const BufferCacheavelHostE3 &) = delete;

  /** Aloca, zera e sincroniza um BO XRT `host_only` arredondado a `64 KiB` e alinhado a `32 B` para AVX2.
   * @param dispositivo dispositivo XRT aberto pela sessão E3
   * @param grupo grupo de memória do argumento do kernel NPU
   * @param bytes tamanho útil positivo em bytes
   * @param admissao capacidade privada qualificada da sessão E3
   * @return void
   * @throws std::exception falha XRT ou ponteiro desalinhado
   * @llmdoc Sincroniza a área zerada inicial para a NPU antes do primeiro uso pelo trabalhador ERT. */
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
   * @return void
   * @llmdoc Seguro para chamadas repetidas no fechamento ordenado da sessão. */
  void fechar() noexcept {
    buffer.reset();
    host = nullptr;
    capacidade = 0;
  }
};

/** BO XRT `host_only` exclusivo para pesos imutáveis `B` da NPU E3, sem `hipHostRegister` permanente (Zero-Pin).
 * @llmdoc Durante `SessaoE3::montar()`, o chamador obtém um `RegistroEfemeroCoarseNPU` por
 *   `registrar_coarse_efemero_gpu()`, formata `B` diretamente na GPU a `~211,5 GB/s` (`CoarseGrained`), comprova a
 *   conclusão do stream, desregistra imediatamente (`hipHostUnregister`) e executa `sincronizar_para_npu()`,
 *   mantendo `0 B` de `DXCore` GPU commit, `0 B` de PTEs `Seg 0` e `0 B` do teto `ExistingSysMem` de `56 GiB`. */
struct BufferPesoSomenteNPUE3 {
  std::shared_ptr<xrt::bo> buffer;
  void *host = nullptr;
  size_t capacidade = 0;
  bool compartilhado = false;

  /** Constrói estado vazio sem invocar APIs HIP ou XRT.
   * @return BufferPesoSomenteNPUE3 vazio
   * @llmdoc Permite pré-alocar vetores e arranjos no owner antes de `montar()`. */
  BufferPesoSomenteNPUE3() = default;
  BufferPesoSomenteNPUE3(const BufferPesoSomenteNPUE3 &) = delete;
  BufferPesoSomenteNPUE3 &operator=(const BufferPesoSomenteNPUE3 &) = delete;

  /** Transfere a posse do BO `host_only` sem duplicar ponteiros mapeados.
   * @param outro instância de origem a esvaziar
   * @llmdoc Usado apenas pelo redimensionamento de contêineres host antes de vincular `xrt::run`. */
  BufferPesoSomenteNPUE3(BufferPesoSomenteNPUE3 &&outro) noexcept
      : buffer(std::move(outro.buffer)),
        host(outro.host),
        capacidade(outro.capacidade),
        compartilhado(outro.compartilhado) {
    outro.host = nullptr;
    outro.capacidade = 0;
    outro.compartilhado = false;
  }

  /** Transfere a posse do BO `host_only` por atribuição de movimento.
   * @param outro instância de origem a esvaziar
   * @return BufferPesoSomenteNPUE3& referência para `*this`
   * @llmdoc Zera `outro.host` e `outro.capacidade` deterministicamente. */
  BufferPesoSomenteNPUE3 &operator=(BufferPesoSomenteNPUE3 &&outro) noexcept {
    if (this != &outro) {
      buffer = std::move(outro.buffer);
      host = outro.host;
      capacidade = outro.capacidade;
      compartilhado = outro.compartilhado;
      outro.host = nullptr;
      outro.capacidade = 0;
      outro.compartilhado = false;
    }
    return *this;
  }

  /** Compartilha sem cópia nem realocação um BO `B` já montado, formatado e sincronizado (ex.: `denso.B[s]`).
   * @param origem banco `B` imutável já preparado em `ProgramaDensoE3`
   * @return void
   * @throws std::invalid_argument se este slot já possuir BO ou se `origem` estiver vazio
   * @llmdoc Elimina a duplicação de `~270..324 MiB` entre `ProgramaDensoE3` e a fatia `0` de `ProgramaLookaheadDensoE3`. */
  void compartilhar_de(const BufferPesoSomenteNPUE3 &origem) {
    if (buffer || !origem.buffer || !origem.host || !origem.capacidade)
      throw std::invalid_argument("invalid E3 NPU-only weight BO sharing");
    buffer = origem.buffer;
    host = origem.host;
    capacidade = origem.capacidade;
    compartilhado = true;
  }

  /** Aloca, mapeia e pré-zera um BO XRT `host_only` arredondado a `64 KiB` sem registrar páginas na GPU.
   * @param dispositivo dispositivo XRT aberto pela sessão E3
   * @param grupo grupo de memória do argumento `B` no kernel NPU
   * @param bytes tamanho útil positivo em bytes do banco `B`
   * @param admissao capacidade privada qualificada da sessão E3
   * @return void
   * @throws std::exception falha XRT, argumentos inválidos ou ponteiro host desalinhado
   * @llmdoc Pré-zera `capacidade` inteira em WB cacheável para garantir `0` determinístico em colunas de padding e cauda. */
  void montar(xrt::device &dispositivo, int grupo, size_t bytes,
              const AdmissaoNormalEntradaE3 *admissao) {
    exigir_admissao_normal_E3(admissao);
    if (buffer || !bytes || bytes > SIZE_MAX - 65535u)
      throw std::invalid_argument("invalid E3 NPU-only weight BO assembly");
    capacidade = ((bytes + 65535u) / 65536u) * 65536u;
    buffer = std::make_shared<xrt::bo>(dispositivo, capacidade, xrt::bo::flags::host_only, grupo);
    host = buffer->map<void *>();
    if (!host || (reinterpret_cast<uintptr_t>(host) & 63u) != 0u) {
      throw ErroIntegracao("E3 NPU-only weight BO host pointer misaligned (< 64 B)");
    }
    std::memset(host, 0, capacidade);
    compartilhado = false;
  }

  /** Registra temporariamente `host` na GPU com `hipHostRegisterMapped | hipExtHostRegisterCoarseGrained`.
   * @param contexto rótulo descritivo incluído em exceções fail-loud
   * @return megakernel::host_win::RegistroEfemeroCoarseNPU guardião RAII com `ptr_gpu()` alinhado a `16 B`
   * @throws std::logic_error se o BO não estiver montado
   * @throws std::exception se `hipHostRegister` ou `hipHostGetDevicePointer` falhar
   * @llmdoc Deve ser desregistrado logo após comprovar a conclusão do stream de formatação na GPU. */
  megakernel::host_win::RegistroEfemeroCoarseNPU registrar_coarse_efemero_gpu(
      const char *contexto = "BufferPesoSomenteNPUE3") const {
    if (!buffer || !host || !capacidade)
      throw std::logic_error("E3 NPU-only weight BO not assembled before ephemeral GPU registration");
    megakernel::host_win::RegistroEfemeroCoarseNPU reg;
    (void)reg.registrar(host, capacidade, contexto);
    return reg;
  }

  /** Sincroniza `capacidade` inteira do BO `host_only` para DMA da NPU XDNA 2 (`XCL_BO_SYNC_BO_TO_DEVICE`).
   * @return void
   * @throws std::logic_error se o BO não estiver montado
   * @throws std::exception falha XRT durante `sync`
   * @llmdoc Descarrega todas as linhas de cache da capacidade alinhada a `64 KiB` para leitura direta do Shim DMA. */
  void sincronizar_para_npu() const {
    if (!buffer || !capacidade)
      throw std::logic_error("E3 NPU-only weight BO not assembled before NPU sync");
    buffer->sync(XCL_BO_SYNC_BO_TO_DEVICE, capacidade, 0);
  }

  /** Sincroniza `capacidade` inteira para a NPU sob o latch `transferencia_pendente` de `ControleSessaoE3`.
   * @param grafo controlador da sessão E3 ativa em escopo de montagem
   * @return void
   * @throws std::logic_error se o BO não estiver montado ou fora do escopo do owner
   * @throws std::exception falha XRT durante `sync` (classificada como fatal pelo controle)
   * @llmdoc Encaminha para `grafo.sincronizar(*buffer, XCL_BO_SYNC_BO_TO_DEVICE, capacidade)`. */
  void sincronizar_para_npu(ControleSessaoE3 &grafo) const {
    if (!buffer || !capacidade)
      throw std::logic_error("E3 NPU-only weight BO not assembled before tracked NPU sync");
    grafo.sincronizar(*buffer, XCL_BO_SYNC_BO_TO_DEVICE, capacidade);
  }

  /** Libera o BO `host_only` após quiescência comprovada dos comandos XRT da sessão E3.
   * @return void
   * @llmdoc Não invoca APIs HIP pois o registro GPU já foi encerrado na montagem. */
  void fechar() noexcept {
    buffer.reset();
    host = nullptr;
    capacidade = 0;
    compartilhado = false;
  }
};
} // namespace cadeia_NPU_E3
