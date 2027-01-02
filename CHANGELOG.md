# Changelog

Versions up to 2.2.0 are described in the [releases page](https://github.com/mavizao/napkin/releases).

## Unreleased

- **Evidence and documentation.** Separated [published measurements](BENCHMARKS.md), [supplemental Windows results](benchmarks/results/windows/supplemental-93w/README.md), [historical campaigns](benchmarks/history/HISTORY.md) and [quality evidence](docs/QUALITY.md). Rendering now checks workload coverage and completion before updating official outputs. Clarified the Apache 2.0 engine license and per-model RAM requirements, including 64 GB Strix Halo systems.
- **Benchmark collection.** Reject empty model selections, incompatible context selections and unexpected prefix reuse. Preserve per-slot cache counts and identify the original Glimmer sample independently of mode order.

## 3.2.0 (2027-01-01)

- **`Muse Glimmer 1.5` (`30B`) support in `napkin import`:** added `napkin/converters/mapa_glimmer.py` and extended `napkin import` to convert `Muse Glimmer 1.5` fine-tunes, merges, and LoRA adapters from GGUF (with optional `mmproj` `ViT-G/14` vision companion), Hugging Face `safetensors` (`BF16`, `F16`, `FractionalQ4G256`, `NVFP4`, `FP8`/`MXFP8`), and `mlx-vlm` (`MLX`) into the exact `FractionalQ4G256` (`gs = 256`) + `ViT-G/14` (`Int4AffineG32` / `Int8SymG32`) layout consumed by the `v3.0.0` `engine-muse-glimmer-1.5-v1` native binary without engine recompilation, sharing or provisioning the official `DFlash2` (`T = 16`) drafter automatically.

## 3.0.0 (2027-01-01)

Unified Host Memory Mode (`2 GB <= UMA <= 4 GB`, target **`2 GB`** + **`90%`** WDDM / Linux `GTT` shared pool across all four models,
reserving only `~1.6%` of RAM for static UMA and leaving `~105–108 GiB` of host RAM free on `128 GB` Windows 11 when idle), **`Muse Glimmer 1.5` (`30B` dense hybrid SWA/Global, Meta QAT `INT4` + `DFlash2 T = 16`)**
in production on `48–128 GB` APUs, wide MemTile-resident **`K = 3,072` XDNA 2 NPU** contracts & Zen 5 **`AVX-512`** bridges, native
multi-model co-residency in every `napkin serve`, **Lemonade Server** integration (`napkin lemonade` / `--lemonade`), read-only `--eco-mode` (`<= 40 W`, with opt-in `--apply-system-power` automatic OS profile switching & restoration), automatic Linux `FCLK = 2,000 MHz` pinning + `--no-npu` firmware safety guard, and full HTTP engine-contract parity (`thinking_history`, official
`sampling_defaults`, `chat_logprobs`, `add_vision_id`, and per-media pixel options).

### Before you update

- **Unified Host Memory Mode (`UMA = 2 GB`), Windows 11 HAGS disabled (`HwSchMode = 1`), and `llm-http-server >= 1.5.0` are now required at startup:** stop `napkin serve` and
  `napkin resident --stop`, run `git pull` (or `napkin update`), and run the installer (`.\installer\install.ps1` on Windows 11 — which
  also sets `HwSchMode = 1` under `GraphicsDrivers` — or `./installer/install.sh --configure-unified-memory` — without leading `sudo`, so
  `.venv` stays owned by your user while the script prompts `sudo` only for `/etc/modprobe.d`, `/etc/security/limits.d`, and
  `/etc/udev/rules.d/99-napkin-fclk.rules` — plus BIOS `UMA Frame Buffer Size = 2 GB` on native Linux) followed by **one system reboot**
  so `2 GB <= UMA <= 4 GB`, `HwSchMode = 1`, the `90%` WDDM / `amdgpu` `GTT` commit limit, and `llm-http-server >= 1.5.0` take effect. Then run `napkin update` (or `napkin pull <model-id>` for each model you already have installed; note that `napkin pull all` downloads and updates every catalog model compatible with your machine's memory).
- **`--eco-mode` is read-only by default (opt-in OS switch via `--apply-system-power`):** without `--apply-system-power`, NAPKIN never
  modifies G-Helper `config.json`, Windows power plans, or Linux `power1_cap` (set your system power limit to `<= 40 W` first, or pass
  `--eco-mode --apply-system-power` to switch your Windows 11 / Linux power profile automatically and restore the previous mode on unload).

### Features & engine evolution

- **Unified Host Memory Mode (`100%` Host pool, `2 GB <= UMA <= 4 GB` target `2 GB`, `90%` WDDM / Linux `GTT` commit limit & `SuperSlabPoolHostUnificado`):**
  - Added `installer/windows-unified-memory.reg` (automatically imported by `installer/install.ps1` and `installer/install.ps1 -ConfigureMemoryOnly`),
    automatic Windows AMD Variable Graphics Memory / UMA Carveout switching to `2 GB` via native `atiadlxx.dll`
    (`ADL2_Adapter_GPUUMACarveoutX2_Set`, requiring no BIOS visit on VGM-capable APUs and falling back to BIOS `UMA = 2 GB` only if
    unsupported), `installer/install.sh --configure-unified-memory`, and `napkin/memoria_unificada.py`: configures Windows 11
    `GraphicsDrivers` (`HwSchMode = 1`, disabling Windows Hardware-Accelerated GPU Scheduling for concurrent RDNA 3.5 GPU + XDNA 2 NPU
    command submission stability) and `GraphicsDrivers\MemoryManager` (`SystemPartitionCommitLimitPercentage = 90`,
    `SystemPartitionCommitLimitPercentageMax = 90`, `SystemPartitionCpuOnlyMemory = 8192`, clearing `PinnedBackingStoreLimit`) and Linux
    `amdgpu` `gttsize` / `ttm` `pages_limit` (`90%` of RAM) + `memlock unlimited` with `UMA = 2 GB` (comfortably housing `4 MiB/GiB`
    non-evictable GPUVM page tables in dedicated `Segment 0` while reserving only `~1.6%` of RAM for static UMA and leaving `~105–108 GiB` of host RAM free on `128 GB` Windows 11 when idle).
  - `napkin resident`, `napkin serve`, and `napkin doctor` enforce Unified Host Memory Mode (and Windows 11 `HwSchMode = 1` HAGS
    disabled) at startup, rejecting missing registry/GTT limits, `HwSchMode != 1`, `UMA < 2 GB` or `UMA > 4 GB` carveouts, and pending
    Windows reboots after registry import.
  - Added `kernels/host_win/pool_host_unificado.h` across all four engines: `512 MiB` `SuperSlabPoolHostUnificado` slabs aligned to `2 MiB`
    huge-page boundaries in `Segment 3`, deterministic `Segment 0` pre-reservation (`<= 64 MiB` WDDM local-heap chunks) for hot per-token
    norms, routers, `Int8-6b-Patch` projections, MTP dense layers, and small KV/attention banks, zero-pin NPU `B` weight formatting via
    `RegistroEfemeroCoarseNPU` (`0 B` permanently committed in `DXCore` / `Segment 0`), and post-weights free-RAM budgeting for
    XRT buffers (adaptive on Qwen and Glimmer; fixed eight-slot rings on Nano) (`0 B/lane` scratch and `0` VGPR spills across every Windows COFF and Linux ELF
    embedded kernel instance).

- **Unified `B = 4` concurrent multi-slot speculative execution & `bloco_lote` batched short prefill (`Muse Glimmer 1.5` & `Mistral 5 Nano`):**
  - **`Muse Glimmer 1.5`:** replaced per-slot serial `mtp_lote` loops with a single unified multi-slot speculative pass
    (`executar_passo_conjunto_sublote_`, `M_total <= 64` across `B = 2..4` slots, reading the `13.67 GB` QAT `INT4` target weights,
    `DFlash2`, and `lm_head` `1.0×` per batch step with a single CPU-GPU sync and batch-aware `T = 8 / T = 16` roofline selection),
    expanded the `Segment 0` hot decode arena to `M <= 64` (`13.9 MiB`), added register-`B` `permlanex16` QAT `INT4w × INT8a` WMMA kernels
    for `BM ∈ {32, 64}` (`0 B` `lds_b`) and single-pass `M <= 64` WMMA `lm_head` argmax/Top-16, and added `bloco_lote` coalesced short
    prefill (`executar_prefill_lote_curto`, `2 <= K <= 4`, `0 ULP`).
  - **`Mistral 5 Nano`:** expanded multi-slot verification capacity from `LINHAS = 4` to `LINHAS = 16` over a single shared step arena
    (`ArenaPassoMistral5HIP`, unlocking `MTP depth = 1..3` and `Prompt Lookup` across all `4` concurrent slots), extended
    `moe_latente_w1_m5<4>` (`16` waves/SIMD, `5`-word ballot deduplication up to `160` `(token, slot)` pairs) and
    `moe_latente_w2_esparso_m5<true>` (`10` waves/SIMD) plus L2-cached `GEMV <4, true>` (`0 ULP` across `2 <= M <= 16`), and calibrated
    batch-aware `EscolhaProfundidadeMTP` cost curves with synchronized `M = 2` probing.
  - **Batch scheduler (`condutor_lote.py`) & Pure code benchmark methodology:** enabled reactive burst coalescing of concurrent short
    prefills (`<= 512` tokens) before the first `mtp_lote` step, aligned `Mistral 5 Nano` chunked prefill slicing to `2,048` tokens, and
    updated the short `Code` decode benchmark workload (**Pure code**) to natural algorithmic code generation without meta-instructions
    requesting or forbidding documentation.

- **Muse Glimmer 1.5 (`muse-glimmer-1.5`, `30B` dense hybrid SWA/Global) enabled in production:**
  - Tri-arch RDNA 3.5 fatbin (`gfx1150`, `gfx1151`, `gfx1152`, `48–128 GB` APUs, `0 B/lane` scratch and `0` VGPR spills) + full-layer
    zero-drain XDNA 2 NPU E3 co-processing using `7` universal MemTile-resident `_lr_urtp` contracts (`K = 3,072` with `N = 16,384 / 8,192 / 4,096`
    cutting ERT dispatches from `21` to `8` runs/layer in Normal & `--fast`, plus `K = 2,048 / 512` and `100%` `o_proj` offload in `< 40 W`
    `--eco-mode` over a single universal 8-column `.xclbin`), single-pass fused `RMSNorm + QAT INT8` / `SwiGLU + QAT INT8` / attention-gate
    quantization, `GQA 16:1` WMMA prefill/verify attention, and direct `Top-16` WMMA QAT `lm_head` selection over raw logits (`z_raw`, `0 ULP`)
    for the `DFlash2` drafter.
  - Native `1,048,576` (`1M`) context (`6.50 KiB/token` FP8 KV across the 13 Global NoPE layers + fixed `156 MiB` BF16 ring across the 39 Local
    SWA-2048 layers), 50-layer `ViT-G/14` WMMA vision (`4,096` image tokens), official 5-layer `DFlash2 T = 16` drafter, pure-Python `202,048`-token
    BPE + ATEM tool-call tokenizer (`tokenizer_glimmer15.py`), and direct download of Meta's official quantization-aware-trained `INT4` checkpoint
    (`meta-models/Muse-Glimmer-1.5-30B-INT4` + `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`, `18 GB` total on disk, zero conversion).

- **Wide `K = 3,072` XDNA 2 NPU contracts, GPU→NPU desaturation & Zen 5 `AVX-512` bridges on Qwen & Mistral 5 Nano:**
  - **`Qwen3.8-Flash-Next`:** unified the 36-layer GDN `out_proj` / QSA `o_proj` NPU contracts from `3 × K = 2,048` to `2 × K = 3,072`
    (`densa_M2048_K3072_N3072_lr_urtp` and `N1024_lr_urtp`, `0 ULP`), cutting session startup time by `-29.0%` (`22.19 s -> 15.75 s`) and
    reducing pinned session memory while preserving exact greedy output.
  - **`Qwen4-35B-A3B` & `Qwen3.8-Flash-Next`:** promoted `PonteSwiGLUCPUAVX2E3` to native 512-bit Zen 5 `AVX-512` (`2` rows/iteration +
    `9 × _mm512_stream_si512` non-temporal stores with runtime CPUID+XGETBV detection and automatic AVX2 fallback, `0 ULP`), added
    asynchronous Layer-0 Engram pre-warming in `M8B`, and added per-wave WDDM stream flushing (`enviar_fluxo_sem_espera`).
  - **`Mistral 5 Nano`:** expanded XDNA 2 NPU offload over its universal `K = 3,072` `.xclbin` across all 44 physical blocks — `100%` of
    `GDP_MOE w_in_proj` (`18,432` channels), `100%` of `MoE shared_w1` + `MoE shared_w2` via a 4-thread Zen 5 `AVX-512` `SqReLU` bridge
    (`PonteSqReLUCPUAVX512M5E3`, `0 ULP` BF16, zero GPU bridge launches), `100%` of `DSA wq` (`4,096` channels) and `DSA wo`, `8,192 / 9,216`
    channels of `GDP_PURO w_in_proj`, and `50%` of `DENSA_PURA w1` + `1,024` channels of `DENSA_PURA w2` (`4 × K = 3,072` FP32 accumulation =
    `0 ULP`) — alongside bank-conflict-free WMMA `moe_latente_w2_prefill_m5`, register-epilogue `2×4` WMMA `moe_latente_w1_wmma_m5`, and
    calibrated MTP depth hysteresis (`0 ULP`).

- **Fused LDS QSA prefill indexer (`δ = 0` up to `64k`, automatic 4-slice `WMMA BF16` above `64k`) & `--kv-cache fp8` paired sparse attention:**
  - Replaced the global `M × G` DRAM score matrix in `selecao_QSA_ladrilhos.h` with tile-fused scoring + 3-team parallel LDS top-512 radix selection
    and streaming 4-slice LDS candidate merging (`janela = 2,048` without sub-window slicing up to `1,048,576` tokens, `0` DRAM fallback, `0 B/lane` scratch).
  - Adopted a hybrid precision policy framed around bounded perplexity: exact `FP32` VOPD scoring (`δ = 0`) up to `65,536` tokens
    (`grupos_contrato <= 16,384`) and automatic 4-slice `WMMA BF16` scoring above `65,536` tokens (`+57.4%` prefill throughput at `700k` tokens:
    `1,553 → 2,445 tok/s` instantaneous, `3,086 tok/s` at `256k`, and `318.8 s → 244.8 s` = `2,878 tok/s` cumulative `0 → 700k` at `93 W`,
    strict `NAPKIN_QSA_INDEXER_WMMA=0|1` override). The 704,512-token document was populated incrementally with prefix reuse. The hybrid candidate recovered one code near the middle of that document.
  - **Measurement clarification:** the forced FP32 and BF16 WMMA prototypes each returned 12/12 exact codes at nominal 36k and 64k combined. The first-token KL values compare those prototypes on renormalized top-5 support: `0.004095` nats averaged over 16 prompts and `0.004556` on a separate 704,512-token case. They are not a KL range for the final hybrid implementation. See [methods and scope](docs/QUALITY.md).
  - Extended `atender_QSA_par_prefill<true>` (`LINHAS = 2` ordered top-512 union) to `--kv-cache fp8` above `2,048` tokens on `Qwen4-35B-A3B`
    and batched `Delta-E8M0` SMEM outlier loads in MoE decode (`mxfp4_delta_e8m0.h`).

- **Lemonade Server integration (`napkin/lemonade.py`, `integrations/lemonade/`):**
  - Added `napkin doctor --json`, `napkin lemonade status [--json]`, `napkin lemonade models-json [--ready] [--output]`, and
    `napkin lemonade install-user-models [--lemonade-cache]` (merging `user.NAPKIN-*` hybrid GPU+NPU entries into Lemonade's
    `user_models.json` without overwriting existing user models).
  - Added `napkin serve --lemonade`, `--auto-pull`, and `--stop-resident-on-exit` (clean `SIGTERM`/`SIGINT` teardown unloading only the
    managed residents, propagating non-zero exit codes on teardown failure, preserving live residents across `napkin update`, and recording
    `--lemonade` / `--auto-pull` / `--stop-resident-on-exit` in `napkin update` server state), plus upstream-ready C++ `NapkinServer`
    connector files in `integrations/lemonade/`, built and tested against Lemonade commit `15ca4b4`.
  - With `--lemonade`, `--context N` loads the smallest context profile that holds `N` tokens. `napkin pull` also accepts the Lemonade model
    name and the Hugging Face repository.

- **Automatic Linux `FCLK = 2,000 MHz` forcing on defective firmware, GPU-only `--no-npu` mode (`--no-npu` / `--force-npu`), firmware guard (`ROCm/TheRock #8709`) & Windows CPU throttle diagnostics:**
  - On native Linux (`gfx1151`), **only** when defective Strix Halo firmware is detected (`smc_fw_version < 10.100.8.0`, or DMI
    `AGESA StrixHaloPI-FP11 <= 1.0.0.2` when `smc_fw_version` is unavailable; fixed `PMFW >= 10.100.8.0` skips `FCLK` pinning and prints no
    warning), `napkin resident` and `napkin serve` (with the NPU active) print a prominent startup `WARNING` banner on `stderr`, atomically
    record the previous DPM state in `dados/fclk-npu-linux.json` (with co-resident `(PID, FILETIME)` lease tracking, `boot_id` / PCI-slot
    safety, and external-pin preservation), **force `FCLK = 2,000 MHz`** (`power_dpm_force_performance_level = manual` and top
    `pp_dpm_fclk` index via direct `sysfs` write or automatic `sudo -n tee` / interactive `sudo tee` elevation), wait for the active `*`
    clock marker to settle, refuse unsafe unpinned NPU startup rather than risking a whole-PC freeze or silently disabling the NPU if
    elevation still fails, and restore the saved DPM state when the last NPU resident unloads.
  - `installer/install.sh --configure-unified-memory` now configures `memlock unlimited` for both `*` and `root`, installs
    `/etc/udev/rules.d/99-napkin-fclk.rules` so users in the `render` group can pin/restore `FCLK` without `sudo` (while dropping
    privileges to `$SUDO_USER` for `.venv` and ROCm wheels if invoked via `sudo`, and locating `~SUDO_USER/.local/share/napkin` ROCm
    wheels when `napkin` runs under `sudo`), matches the integrated RDNA 3.5 APU PCI address via KFD topology so discrete AMD GPUs do
    not skew `amdgpu.gttsize`, computes `amdgpu.gttsize` / `ttm.pages_limit` identically to `napkin doctor`, and handles pre-reboot
    `napkin doctor` validation cleanly.
  - Added 100% GPU execution (`--no-npu`, `sem_npu=1` / `prefill_NPU=nao`) across all four engines, completely skipping XRT / `amdxdna`
    initialization, plus boot-time and `napkin doctor` SMBIOS firmware inspection (`napkin/seguranca_npu.py`) for affected Windows Strix
    Halo BIOS (`AGESA StrixHaloPI-FP11 <= 1.0.0.2`, `--force-npu` overrides).
  - `napkin doctor` on Windows now inspects active power-plan `PROCTHROTTLEMIN`, `PROCTHROTTLEMAX`, and `PROCFREQMAX` (warning with exact
    `powercfg` commands when `100%/100%` High Performance minimum CPU state wastes APU package watts on idle Zen 5 cores) and matches OEM
    RDNA 3.5 / XDNA 2 devices by PCI ID.

- **Read-only `--eco-mode` (`<= 40 W` verification) & opt-in `--apply-system-power` automatic OS switching:**
  - By default, `--eco-mode` in `napkin/energia.py` never edits G-Helper `config.json`, never restarts `GHelper.exe`, and never writes
    `power1_cap`, verifying in read-only mode at startup that the active power limit is `<= 40 W` (or that the OS is in `Best power
    efficiency` / `Power saver` / `low-power` mode) and cancelling startup if `> 40 W`.
  - Added `--apply-system-power` (valid only with `--eco-mode` on `napkin resident` and `napkin serve`): atomically records the host's
    previous power mode in `dados/energia-eco-sistema.json`, switches any Windows 11 PC (via native `powrprof.dll` `Best power efficiency`
    overlay / `Power saver` scheme without needing G-Helper or Administrator rights) or any Linux machine (via `powerprofilesctl`,
    `/sys/firmware/acpi/platform_profile`, and writable `amdgpu` `power1_cap`) to power-saving mode, and restores the previous OS power
    profile when the last `--eco-mode` resident unloads.

- **Several models in every `napkin serve` (`--auto-load-lru` removed) & full HTTP engine-contract parity:**
  - The dashboard and the chat load a model next to the loaded ones, replace one, change its slots and context, or unload it (`POST /api/model/load`
    and `POST /api/model/unload`), without restarting the server; `GET /v1/models` lists only loaded models, and requests naming an unloaded
    catalog model return HTTP 404.
  - Enabled multi-turn reasoning preservation (`thinking_history=True` + chronological `thinking -> reasoning_content` mapping in
    `mensagens_chatml`, respecting `preserve_thinking=False` and `thinking_budget=0`), aligned `sampling_defaults` to official model
    `generation_config.json` files (`Qwen 1.0/0.95/20`, `Glimmer 1.0/0.95/64`, `Mistral 1.0/1.0`) with deterministic greedy collapse at
    `top_p = 0`, added `chat_logprobs` (`texto_token`) across Qwen and Glimmer 1.5, neutralized literal `<|im_end|>` and added-token strings
    in user/tool data (`_ProtecaoTokensEspeciais`), fixed `add_vision_id` placement on `Qwen3.8-Flash-Next`, added per-item `min_pixels` /
    `max_pixels` (`Media.options`) across images and scanned PDFs, and fixed `napkin update` on Windows when old server PIDs were recycled
    by system services.

### Measured `3.0.0` performance (`UMA = 2 GB` Unified Host Memory Mode, HTTP server)

**Native Linux** (`Ubuntu 24.04.5 LTS`, kernel `7.4`, ROCm `10.3`, `amdxdna` fw `1.1.2.65`, `FCLK = 2,000 MHz`, `93 W` & `36 W` Eco, `tok/s`):

| Native Linux (`Normal` / **`--fast`**) | Qwen3.8-Flash-Next | Qwen4-35B-A3B (`v2`) | Mistral 5 Nano | Muse Glimmer 1.5 |
| :--- | :---: | :---: | :---: | :---: |
| **Prefill Hot `8k / 32k` (`93 W`)** | **`2,259 / 2,205`** · `2,212 / 1,972` | **`4,568`** `/ 4,365` · `4,553 /` **`4,371`** | `2,658 / 2,615` · **`2,703 / 2,635`** | `748 / 685` · **`748 / 686`** |
| **`B = 1` Decode JSON / Code (`93 W`)** | `105.9 / 73.8` · **`116.6 / 87.0`** | `169.5 / 156.6` · **`180.1 / 171.7`** | `107.8 / 83.7` · **`137.1 / 106.5`** | `105.0 / 45.4` · **`105.3 / 45.5`** |
| **`B = 4` Total 4×JSON / 4×Code (`93 W`)** | `153.4 / 123.4` · **`182.6 / 140.3`** | `338.8 / 304.1` · **`359.4 / 314.6`** | `134.8 / 129.8` · **`168.2 / 165.9`** | `92.0 / 42.3` · **`92.1 / 42.3`** |
| **Eco `36 W` (`8k` Prefill / `B=1` Code, `--fast`)** | `969` / `63.2` (`54 °C`) | **`2,000` / `137.6`** (`53 °C`) | `1,403` / `73.8` (`54 °C`) | `315` / `30.2` (`55 °C`) |

**Windows 11** (`ROCm 10.3`, XRT `32.0.20102.4480`, `HwSchMode = 1` HAGS disabled, `93 W`, one sample per point, collected in stages, `tok/s`; **Pure code** requests only a Java class implementing quicksort and mergesort; see the [release protocol](BENCHMARKS.md#published-windows-results)):

| Windows 11 (`Normal` / **`--fast`**) | Qwen3.8-Flash-Next | Qwen4-35B-A3B (`v2`) | Mistral 5 Nano | Muse Glimmer 1.5 |
| :--- | :---: | :---: | :---: | :---: |
| **Prefill Hot `8k / 32k` (`93 W`)** | **`1,892`** `/ 1,821` · `1,884 /` **`1,856`** | `4,151 / 4,043` · **`4,296 / 4,099`** | `2,508 /` **`2,468`** · **`2,516`** `/ 2,438` | `736 / 662` · **`740 / 666`** |
| **`B = 1` Decode JSON / Pure code (`93 W`)** | `97.0 / 90.5` · **`113.5 / 104.9`** | `165.7 /` **`179.8`** · **`168.5`** `/ 173.7` | `96.6 / 97.4` · **`119.2 / 122.8`** | **`108.9`** `/ 58.9` · `108.8 /` **`59.6`** |
| **`B = 4` Total 4×JSON / 4×Pure code (`93 W`)** | `124.6 / 148.5` · **`170.1 / 193.9`** | `299.5 / 330.8` · **`329.9 / 375.4`** | `182.2 / 182.1` · **`221.5 / 221.2`** | `176.7 /` **`126.4`** · `176.7 / 124.6` |
| **`B = 4` Total Mixed / 4×Prose (`93 W`)** | `92.5 / 76.1` · **`110.3 / 97.8`** | **`225.6`** `/ 180.5` · `212.4 /` **`194.6`** | `124.1 / 112.3` · **`139.0 / 151.0`** | **`62.1 / 62.1`** · `61.8 / 62.0` |

## 2.10.0 (2026-12-30)

Multi-arch RDNA 3.5 + XDNA 2 APU support (`gfx1150` Strix Point, `gfx1151` Strix Halo, `gfx1152` Krackan Point, `48–128 GB`),
multi-model co-residency (`napkin serve <model1> <model2>` and `--auto-load-lru`), **`Qwen4-35B-A3B v2`** numerical & HumanEval
upgrades (`95.12%` Normal / `93.29%` `--fast`) with full-layer zero-drain XDNA 2 NPU prefill in Normal mode, **`DFlash2 T = 8`
`Tree Verify M = 8`** + GPU-fused `M = 1 / logprobs`, `napkin update`, `llm-http-server 1.4.0` (`recover` tool-call policy), and
full codebase audit fixes across all three engines.

### Before you update

- **Stop `napkin serve` and `napkin resident --stop`, then run `git pull`, the installer (`installer\install.ps1` or
  `./installer/install.sh`, which upgrades `llm-http-server` to `1.4.0+`) and `napkin pull all`, and load the weights again.**
  On existing `Qwen4-35B-A3B` folders, `napkin pull` upgrades the 40-layer `shared_expert` to `v2` (`BF16` on disk) in place by
  streaming ~240 MiB without re-downloading the checkpoint.
- **Tool-call policy (`llm-http-server 1.4.0`):** the default policy is now `recover` (up to one automatic regeneration within the same
  output budget on invalid/missing required tool calls, returning HTTP 422 or a terminal stream error if still invalid instead of raw text).
  Set `LLM_HTTP_TOOL_POLICY=compat` before `napkin serve` if you need the `2.9.1` pass-through behavior.

### Features & engine evolution

- **Qwen4-35B-A3B v2 numerical quality & HumanEval (`95.12%` Normal / `93.29%` `--fast`):**
  - Converter `v2` (`conversor_qwen4.py`) preserves the 40-layer `shared_expert` in raw `BF16` on disk (`napkin pull` upgrades existing
    `v1` folders in place by streaming ~240 MiB without re-downloading text weights) and loads it into per-channel `INT8` on the GPU and
    lossless `bfp16ebs8` (`δ_W = 0`) on the XDNA 2 NPU.
  - Eliminated intermediate `FP32 -> BF16 -> FP8` double rounding in the 64 KiB Engram/PLE LUT (`quantizacao_mx.py`) and replaced max-abs
    RTN with MSE-optimal `E8M0` exponent selection on `--fast` MXFP4 dense projections.
  - Official `164`-problem **HumanEval** (`temperature = 0`, clean resident): **Normal** reaches **`156 / 164` (`95.12%`, `294.5 tok/s`
    across 4 slots, up from `154 / 164` = `93.90%`)** and **`--fast`** reaches **`153 / 164` (`93.29%`, `308.3 tok/s`, up from
    `151 / 164` = `92.07%`)**.
- **Full-layer zero-drain XDNA 2 NPU in Normal mode (`gdn_mxfp4=0`) & adaptive XRT BO budget (`−8.44 GiB`):**
  - Enabled all 5 zero-drain NPU prefill pipelines (`lookahead_denso`, `saida_densa`, `shared_expert`, `moe_roteado`, `hc_baixo`) and
    `--eco-mode` in Normal mode on `Qwen4-35B-A3B` directly from monolithic INT8 weight banks (`3,618–4,039 tok/s` Cold and
    `4,213–4,577 tok/s` Hot prefill at 93 W on Windows 11).
  - Activated QSA-window `B_pool` routing (`roti_so_qsa=auto`), cutting pinned XRT host RAM on 128 GB systems from `20.93` to **`12.49 GiB`**
    (`−8.44 GiB`) and scaling XRT ring budgets dynamically to **`4.77 GiB`** on `64 GB` hosts and **`3.72 GiB`** on `48 GB` hosts.
- **Lossless (`δ = 0`) decode, speculative verification & storage:**
  - Single-active-row `M = 1` MoE (`ExecutorVerifyLoteHIP<1>`), fused GPU FP64 `logsumexp` + top-20 `logprobs` (`184 B` D2H, skipping
    draft KV when speculation is off), lifting `M = 1 / logprobs` throughput by **`+40.2%`** in Normal (`41.86 → 58.68 tok/s`,
    `61.31 tok/s` Code) and **`+35.4%`** in `--fast` (`45.13 → 61.10 tok/s`, `63.69 tok/s` Code).
  - Cooperative LDS radix/histogram `top_p`/`top_k` stochastic sampling (`< 0.15 ms`, exact target distribution), `O(1)` rolling-hash
    Prompt Lookup, `DFlash2 T = 8` (`RadixArk/Qwen4-35B-A3B-Dflash2`) with **`Tree Verify M = 8`** (`top-2` branching on uncertain nodes,
    8×8 causal QSA mask and GDN/PLE parent selection, `100% δ = 0`), and `0.00 ms` GPU post-verify chaining. Imported Qwen variants
    automatically share the base engine package's DFlash2 drafter when their weights folder does not carry a dedicated copy.
  - Promoted all MTP weights to `MXFP4 + Delta-E8M0` in both Normal and `--fast` (`−400 MiB` resident VRAM: `19.53 → 19.14 GiB` Normal,
    `19.02 → 18.63 GiB` `--fast`, `0%` target loss), extended `Delta-E8M0` to MXFP4 dense scales, added bit-exact **`Int8-6b-Patch`**
    (`0 ULP`, fixed 48 B/64-weight base plane + sparse outlier patches with `<= 1/64` density gate), and added automatic RAM-aware
    background Engram warmup (`>= table + 12 GiB` free RAM, yielding NVMe whenever requests are active).
- **Multi-arch RDNA 3.5 portability (`gfx1150` Strix Point, `gfx1151` Strix Halo, `gfx1152` Krackan Point) for `48 GB` & `64 GB` APUs:**
  - Runtime topology (`topologia_wgp.h`) querying real WGP count, `1,536` vs `1,024` VGPRs/SIMD, 32 MiB MALL presence, and physical host
    RAM; tri-arch fatbin compilation on `Qwen4-35B-A3B` (`0 B/lane` scratch/VGPR spill across all `3,317` Linux ELF + `3,317` Windows COFF
    embedded kernels across the three engines); automatic `4 → 2 → 1` slot and `FP8` KV fallback aligned with exact C++ engine opening
    headroom; hybrid APU + dGPU filtering; and graceful `--eco-mode` degradation without G-Helper or on Linux `power1_cap_max`.
- **Multi-model co-residency on 128 GB (`napkin serve <model1> <model2>`, `--auto-load-lru`) & `napkin update`:**
  - Isolated `napkin-resident` processes and registries (`dados/residente/<model>.json`), two-phase post-weights GPU/RAM budgeting
    (`orcamento_gpu_mb`, `orcamento_ram_gb`) covering full pre-check session host RAM and GPU allocations without double-counting shared host
    RAM, on-demand unloading of idle residents when both models do not fit, dynamic per-session budget recomputation from live free memory,
    exact Normal vs `--fast` alias restoration after unloading, official `api_id` model reporting across engines, cross-process NPU prefill
    arbiter (`qos={}`, `GuardaPrefillNPUMultiprocesso`), refcounted `(PID, FILETIME)` power leases, and `MultiEngineRouter` +
    `GPUExecutionArbiter` in `llm-http-server 1.4.0`.
  - Added `napkin update` to stop a running server/resident cleanly, update code/packages/engines, and restore the previous resident and
    server configuration (including `LLM_HTTP_TOOL_*` variables) without opening stray console windows on Windows.
- **Tool calls, new default of `llm-http-server` 1.4.0:** the policy is now `recover`. When the model writes an invalid tool call, or skips
  a required one, the server can ask it once more, within the same output limit. When nothing usable is left, the client gets HTTP 422, or
  an error at the end of the stream, instead of the raw call as text. Clients must handle that error. To keep the behavior of 2.9.1, set
  `LLM_HTTP_TOOL_POLICY=compat` before `napkin serve`.

### Fixes

- **Mistral 5 Nano prompt format, images, rounding & `--fast` scales:**
  - Prompt formatting now follows the official Tekken v15 instruct layout (system prompt position preserved, tool definitions and
    reasoning setting placed before the first user turn, tool results ordered by call, default reasoning effort applied when omitted).
  - Image preprocessing matches `mistral-common`: dimensions round instead of truncating, bicubic resize runs without antialiasing, and
    transparent regions composite onto a white background.
  - Wide Residual stream read weights and stream mixing round to BF16 as in Mistral's reference implementation, while `--fast` dense MXFP4
    requantization selects the lower-MSE E8M0 exponent across adjacent candidates within the 15-exponent column window.
  - New images in an ongoing conversation preserve the KV prefix prior to the image; concurrent prefill slices to `4,096`-token chunks
    while another slot is generating; literal `[IMG]` in `/v1/completions` text is treated as plain text (while raw image token IDs return
    HTTP 400 before prefill starts); the Pixtral vision tower extracts directly from local weights when present (`65 GB` total on disk);
    and `napkin import` warns when a variant uses unsupported `router_bias_space`, `lower_bound`, `max_forget` or
    `squared_relu_tanh_clamp_scale` parameters.
- **Shared Radix KV prefix tree, `--kv-cache fp8` prefill & `logprobs`:** fixed the 2-slot `V` prefetch stride (`LOTE_V_FP8_PREFILL = 2`) in
  `atender_QSA_onda_prefill<true>` (`qsa_blocos.h`) for `--kv-cache fp8` on `Qwen4-35B-A3B` and `Qwen3.8-Flash-Next`; requests with
  `logprobs` no longer publish prefixes without draft KV into the shared Radix tree (nor hold concurrent requests waiting for them); and
  when the Radix tree is full a single-child node merges into its child instead of dropping prefix reuse.
- **Multimodal & PDF caching across models:** converted pages of scanned PDFs stay in the image cache across follow-up turns; transparent
  images in Qwen models composite onto a white background; and PNG EXIF orientation reads `info["exif"]` without triggering premature full
  image decoding.
- **`napkin import`, `napkin pull`, `napkin doctor` & UTF-8 paths:**
  - `napkin import` supports official `Qwen/Qwen4-35B-A3B-FP8` and `Qwen/Qwen3.8-Flash-Next-FP8` checkpoints (`weight_scale_inv`) and picks
    the largest GGUF file of the selected quantization when a repository contains several shards/variants.
  - `napkin pull` refuses in-place weight upgrades while a resident is serving that folder, and `Ctrl+C` aborts Qwen conversions
    immediately.
  - `napkin doctor` on Windows tolerates unreadable registry subkeys when querying GPU adapter memory.
  - Folders with accents or other non-ASCII characters work end-to-end on Windows and in the resident JSON control channel (`\uXXXX`
    decoding + UTF-8 CRT locale and wide command-line parsing).
- **Live switching, resident recovery & Linux Engram warmup:**
  - Model switches from `/chat` without an explicit profile select the largest context (and automatic slot count) that fits in memory.
  - Out-of-memory errors during session opening abort cleanly without marking the resident GPU weights as contaminated, and `napkin serve`
    gives an actionable error (while `/chat` reloads automatically) if a resident was halted by an earlier hardware fault.
  - Linux Engram file-cache warmup issues `posix_fadvise` in `128 KiB` windows so the kernel does not silently truncate large readahead
    ranges, and `napkin-resident` ignores `SIGPIPE` on POSIX control sockets.

## 2.9.1 (2026-12-29)

Patch release fixing the `128 × M2048` (`262,144`-token) NPU E3 session admission cap, bounding the QSA prefill indexer score window
up to `1M` tokens (`1,048,576` tokens = `512` `M2048` blocks), and unlocking `1M`-token context serving across all three models
(`engine-qwen4-35b-a3b-v10`, `engine-qwen3.8-flash-next-v10` and `engine-mistral-5-nano-v10`).

### Before you update

- **Stop `napkin serve` and `napkin resident --stop`, then run `git pull` and `napkin pull all`, and load the weights again.**
  `napkin pull` downloads only the updated engine packages (`engine-qwen4-35b-a3b-v10`, `engine-qwen3.8-flash-next-v10` and
  `engine-mistral-5-nano-v10`); no model weights are downloaded again.

### Fixes

- **NPU E3 session admission up to 1M tokens (`Qwen4-35B-A3B` and `Qwen3.8-Flash-Next`):** raised `BLOCOS_ENTRADA_E3_MAX` from `128`
  (`262,144` tokens) to `512` (`512 × 2,048 = 1,048,576` tokens) in `programa_e3.hip.h` and updated the `CoordenadorPrefillE3` error
  message in `adaptador_prefill_e3.hip.h`, fixing the `"E3 session request exceeds 128 M2048 blocks"` failure on prompts longer than
  `262,144` tokens.
- **Bit-exact (`δ = 0`) QSA prefill score-window cap above 32k up to 1M tokens:** bounded the internal QSA scoring/selection window
  `j` in `montar_contrato_bloco` (`contrato_blocos.h`) above `32,768` tokens (`g > 8,192` compressed groups) to
  `max(256, (16,777,216 / g) & ~15)` with monotonic/idempotent arena reservation (`0` change up to `32k`), saving `1.73 GiB` of
  permanent prefill arena VRAM at `1M` context and eliminating multi-tens-of-GiB per-chunk score-buffer DRAM spill at `256k..1M`.
- **1M context profiles across all three models:** added the `1048576` (`yarn_fator = 4.0`, `quente_linhas = 2,000,000`) profile and
  tuned `524288` (`quente_linhas = 6,000,000`) in `models/engines/qwen3.8-flash-next.json` (for opt-in `--yarn`), added native `524288`
  and `1048576` profiles to `models/engines/mistral-5-nano.json`, set `"context_max": 1048576` across `models/catalog.json`, and taught
  `max_posicoes_dos_pesos` to read `params.json` (`max_position_embeddings` / `max_seq_len`, with `1048576` native fallback for
  Tekken/Mistral 5 checkpoints).

## 2.9.0 (2026-12-28)

Full-layer zero-drain XDNA 2 NPU prefill across **all three engines** (Windows 11 and native Linux), **`--eco-mode`** (< 40 W on Windows 11)
with 27–30 °C lower GPU temperatures, `−7.07 GiB` lower host memory on Qwen3.8-Flash-Next, low-latency HTTP serving, and `napkin import`
to convert fine-tunes, merges and LoRAs of the three models. The three engine packages are new: `engine-qwen4-35b-a3b-v9`,
`engine-qwen3.8-flash-next-v9` and `engine-mistral-5-nano-v9`.

### Before you update

- **Stop the resident, then run `git pull`, the installer and `napkin pull all`, and load the weights again.** The installer adds one
  Python package, `gguf`. The weights are not downloaded again. See [Install](README.md#install).
- **Every model requires the XDNA 2 NPU**, including imported variants. Windows needs the AMD NPU driver (tested with `32.0.20102.4480`).
  Native Linux needs kernel `7.0+`, `amdxdna`, access to `/dev/accel/accel0`, IOMMU enabled, and **NPU firmware `1.1.2.65` or later**
  for this release. Run `napkin doctor` before loading a model. There is no GPU-only mode in this release.
- **Qwen4-35B-A3B with `--fast` writes a different text than 2.8.0**, because more dense layers moved from INT8 to a 4-bit format.
  The list is under [Engine](#engine). We have not measured the accuracy of the model with this change. The normal mode keeps these
  layers in INT8.
- **Mistral 5 Nano refuses `logprobs`**, with an error that says so.

### Speed

Tokens per second at **93 W**, `--fast`, `temperature 0`, thinking off, measured end-to-end through the HTTP server against the
published **v2.8.0** HTTP `93 W` baseline, which ran on Windows 11 with the GPU only (`--no-npu`) and the Engram table out of the file
cache. The first rows compare the Qwen models in that same cold state. The warm rows have no 2.8.0 value: a warm Engram cache alone makes the
prefill faster. Mistral 5 Nano has no Engram table. The conditions and the historical `+100` follow-ups are in the [v2.9.0 Windows archive](benchmarks/history/results/results_v2.9.0_93w.json):

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano |
|---|---|---|---|
| Prefill, 4k prompt, cold Engram (Win) | 1,682 → **1,877** | 3,417 → **3,598** | 2,462 → **2,900** (**3,107** Linux) |
| Prefill, 8k prompt, cold Engram (Win) | 1,726 → **2,008** | 3,500 → **3,896** | 2,414 → **2,852** (**3,043** Linux) |
| Prefill, 32k prompt, cold Engram (Win) | 1,749 → **2,085** | 3,507 → **4,075** | 2,363 → **2,755** (**2,934** Linux) |
| Prefill, 4k prompt, warm Engram | 2,004 Linux (2,090 Win) | 4,505 Linux (4,454 Win) | — |
| Prefill, 8k prompt, warm Engram | 2,168 Linux (2,243 Win) | 4,596 Linux (4,583 Win) | — |
| Prefill, 32k prompt, warm Engram | 2,094 Linux (2,122 Win) | 4,333 Linux (4,282 Win) | — |
| Prefill, 256k prompt (Linux) | 1,524 → **1,777** | 2,986 → **3,392** | 1,907 → **2,218** |
| Decode, code (`B=1`) | 75.7 → **77.9** Linux (**79.1** Win) | 183.4 → 182.7 Linux (176.6 Win) | 105.7 → **106.2** Linux (**109.8** Win) |
| Decode, prose (`B=1`) | 50.9 → **51.8** Linux (**58.5** Win) | 108.7 → 92.7 Linux (**123.1** Win) | 87.5 → 87.1 Linux (**92.2** Win) |
| Four requests together, mixed | 103.1 → 103.3 Linux (**109.7** Win) | 231.1 → 222.4 Linux (**259.0** Win) | 150.7 → **152.2** Linux (**153.5** Win) |
| Follow-up `+100` TTFT (4k–32k, Win) | `238–275 ms` | **`109–148 ms`** | `182–235 ms` |

### Eco mode (`--eco-mode`)

- `napkin resident --fast --eco-mode`, followed by `napkin serve`, offloads additional MoE and dense prefill projections to the ~0.5 W
  XDNA 2 NPU across all three models. On Windows 11 it also caps APU package power to **36 W** (**35.0 W** sustained median, **−62% power**),
  which needs G-Helper with **Apply Power Limits** enabled in the active profile. On native Linux there is no cap: `amdgpu` does not offer
  `power1_cap` on this APU. Without the cap, NAPKIN prints a warning and continues with the additional NPU work only.
- **Thermals & acoustics (Windows 11, 16k–32k sustained prefill):** GPU temperature drops **27–30 °C** (`56–58 °C` vs `83–89 °C` at
  93 W), SoC drops `18–22 °C` (`53–55 °C`), and fan speed drops from `2,975 RPM` to `2,045–2,361 RPM`.
- **Throughput at 35 W (Windows 11):** up to **2,429 tok/s** prefill and **130.2 tok/s** code decode on Qwen4-35B-A3B, **1,443 tok/s** prefill on
  Mistral 5 Nano, and **1,115 tok/s** prefill on Qwen3.8-Flash-Next.
- On Windows 11, it records the active power limits of G-Helper and restores them on exit or `napkin resident --stop`.

### Importing models

- `napkin import <source>` shows the plan, asks and converts. The result has the same formats as its base model, and uses the same
  engine and the same options. It appears in `napkin serve`, in the chat and in the API.
- The source can be a folder or a file on this machine, a repository of Hugging Face or ModelScope, a model of Ollama or an https
  link to a `.gguf` file.
- It reads safetensors in BF16, FP8, MXFP4, NVFP4, AWQ and packed INT4, and also GGUF, MLX and LoRA. A source with 3 bits or less
  needs `--allow-lossy`. EXL3, GPTQ, bitsandbytes and PyTorch `.bin` are refused, with the reason.
- The official model does not have to be on the disk. The import installs the engine if it is missing, and reads from Hugging Face
  only what the source lacks or shares with the official model. If the official model is there, those parts are copied from it.
- An interrupted import continues when you run the same command again.
- `napkin pull <variant id>` updates the engine of an imported model and downloads no weights.
- A variant takes as much disk space as its base model. A pruned model or one with another vocabulary does not work.
- `napkin import --help` has examples, and every option and format is in
  [the guide](docs/GUIDE.md#importing-other-versions-of-the-models).

### Engine & HTTP server

- **Full-layer zero-drain NPU on both Qwen models (`--fast`):** the NPU computes input projections, the shared expert (via an
  `xrt::bo::flags::host_only` AVX2 SwiGLU bridge fused directly into `combinar_residuo_adiado_normar_HC`), and routed MoE batches across
  every layer while the GPU runs the rest. All shapes share one `.xclbin` per model. Normal mode keeps only layer 0 on the NPU.
- **Qwen4-35B-A3B (`--fast`):** the `v` and `z` rows of GDN input, the gate, `v` and output projections of QSA, and the dense layers of
  the MTP moved to MXFP4; `q`, `k`, `b`, `a` of GDN and `q`, `k` and the indexer of QSA stay in INT8. `lm_head` is losslessly bitpacked
  for decode, and `HC_baixo` runs on the GPU to preserve 32 MB MALL locality.
- **Qwen3.8-Flash-Next (`−7.07 GiB` pinned host RAM):** ring-buffer sizing and QSA-window-only routed-MoE `B_pool` allocation cut
  `BO_XRT_E3` from `19.12` to `12.05 GiB` with `100%` identical scheduling, enabling native `4 × 65,536` BF16 concurrent serving.
- **Mistral 5 Nano:** zero-drain `_lr_urtp` NPU pipeline with lock-free Wave-576 quantizer, VecU4 non-temporal loads/stores, 24-slice
  batched B-matrix formatting, balanced 2-wave NPU coverage on `2,049–2,815`-token blocks, and 75% DSA `wq` offload (`100%` in `--eco-mode`).
- **Native Linux NPU & VRAM overflow:** `xrt_linux.h` allocates `COMPARTILHADO` BOs from process memory (`userptr`) accepted by both
  `amdgpu` and `amdxdna`; `residente_pesos.hip` and `memoria_transbordo_linux.h` spill large GPU allocations to `hipHostMalloc` RAM on
  Linux when dedicated 64 GB VRAM fills, unlocking Flash-Next 256k and `4 × 65k` on native Linux.
- **Low-latency HTTP serving:** `TCP_NODELAY` + SSE flush in `llm-http-server`, persistent Engram prewarm pool, cached Tekken
  tokenization, and single-pass vision markers trim client TTFT overhead.

### Fixes

- **Native Linux:** `napkin doctor` now checks the `amdxdna` firmware version (`1.1.2.65`+ required) and reports installed memory
  accurately on 128 GB systems.
- Nested E3/HIP exceptions in `mk395_host.cpp` now unwrap and print the underlying root cause instead of hiding it.
- When Hugging Face limits requests, `napkin pull` for Qwen4-35B-A3B honors the server retry delay instead of failing early.

## 2.8.0 (2026-12-25)

Qwen4-35B-A3B decodes faster with the MTP weights that Qwen published on December 7 and 8. The engines are the ones of 2.7.0,
and the other two models do not change.

### Before you update

- **Run `napkin pull all`, or `napkin pull qwen4-35b-a3b`, after `git pull`.** It downloads only the new MTP weights, 1.7 GB, and
  writes them over the old ones. Stop `napkin serve` and run `napkin resident --stop` first, and load the weights again
  afterwards. Without this step, the model works as in 2.7.0.

### Speed

Decode of Qwen4-35B-A3B in tokens per second, on Windows 11, `--fast`, `temperature 0`, 93 W. The rows with one request have one
slot of 262,144 tokens, and the last row has four slots of 65,536:

| | Old MTP | New MTP |
|---|---|---|
| JSON | 151.0 | 189.8 |
| Code | 144.3 | 180.1 |
| Math | 144.0 | 167.9 |
| Prose | 96.0 | 103.7 |
| After a 32k prompt | 96.5 | 103.0 |
| Four requests together, total | 200.6 | 226.0 |

A second test, with four slots, 85 W and alternated runs, also gives more speed in every row: 146.0 → 174.4 in JSON and 91.0 → 94.3 in
prose. The engine accepts 1.51 drafted tokens per step instead of 1.24, and the 112 answers with one request had the same text
with both weights. The prefill does not change. Both tests are in the
[benchmark history](benchmarks/history/HISTORY.md#v280-the-new-mtp-weights-of-qwen4-35b-a3b).

The table of the README is now measured at 93 W, the limit of the machine of the tests. The table of 2.7.0 was at 85 W, so part
of the difference between the two comes from the power and from the variation between runs.

### Download

- `napkin pull` takes the MTP of Qwen4-35B-A3B from `Qwen/Qwen4-35B-A3B`, because the checkpoint of AMD is from December 4 and has
  the earlier one. Everything else still comes from the checkpoint of AMD.
- On a model that is already downloaded, `napkin pull` says `MTP update available` and downloads only that part.
- If only this update fails, `napkin pull` finishes the rest, gives the reason at the end and exits with code 1. The model works
  with the MTP weights that it already has.

## 2.7.0 (2026-12-25)

The two Qwen models read and write faster. No weight, quantization or number of experts changed. Two engine packages are
new: `engine-qwen4-35b-a3b-v8` and `engine-qwen3.8-flash-next-v8`. Mistral 5 Nano keeps `engine-mistral-5-nano-v8` and its
speed.

### Before you update

- **Stop the resident, then run `git pull`, the installer and `napkin pull all`, and load the weights again.** Qwen4-35B-A3B
  has a new order of the expert weights in GPU memory, and the new engine refuses weights loaded by an older resident. The
  weights are not downloaded again. See [Install](README.md#install).

### Speed

Tokens per second on Windows 11, `--fast`, 4 slots, `temperature 0`, 85 W, one request, against 2.6.1 in alternated runs.
Each number is the median of two runs:

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| Prefill, 4k prompt | 1,345 → 1,602 | 2,717 → 3,306 |
| Prefill, longer prompt | 1,443 → 1,637 (32k, with the NPU) | 2,881 → 3,334 (8k) |
| Decode, new text | 46.6 → 54.3 | 76.7 → 101.8 |
| Decode, text that repeats the prompt | 124.1 → 133.8 | 226.4 → 280.9 |

With `logprobs`, Qwen4-35B-A3B decodes at 43.3 tokens per second, and 2.6.1 at 29.6. Every case, with its conditions, is in
the [benchmark history](benchmarks/history/HISTORY.md#v270-compared-with-v261-the-two-qwen-models-at-85-w).

In the tests, both models wrote the same text as 2.6.1, at `temperature 0` and at `temperature 0.7` with four seeds. The
exception is Qwen4-35B-A3B with `logprobs`: 2.6.1 could write a text different from the one without `logprobs`. Now the two
are the same.

### Engine

- **Prefill of the Qwen models:** new kernels for the experts, the GDN recurrence and the attention, dense tiles split by size,
  and more kernels that run at the same time.
- **Decode of the Qwen models:** the products of the experts run in one kernel. The `lm_head` triage reads 1-bit and then 2-bit
  weights before the exact logits. With one request, the step that checks the drafts waits on the GPU queue before the
  drafts end.
- **The CPU watches the end of each decode step** instead of sleeping, so the next one starts sooner. This keeps one CPU core
  busy for about 5% of the time while a request decodes.

### Server

- On the Qwen models, the server always asks the system for the Engram pages of a new prompt before the engine needs them. If
  the table cannot be opened, the server prints a warning and the request goes on.

## 2.6.1 (2026-12-24)

Scanned PDF files and the right thinking levels for each model. The engines did not change: the engine packages of 2.6.0
are still the current ones, and the weights stay as they are.

To update, run `git pull` and the installer, which adds `pypdfium2`, and start `napkin serve` again. The resident can stay
loaded.

- **The three models read scanned PDF files.** Each scanned page becomes an image. A file can have up to four scanned
  pages, and more pages means less detail in each one; the [guide](docs/GUIDE.md#api-details) has the limits. Before,
  NAPKIN refused these files.
- **The chat shows only the thinking levels that the model has**: `low`, `medium` and `xhigh` on Qwen3.8-Flash-Next, `low`,
  `high` and `xhigh` on Qwen4-35B-A3B, `low`, `high` and `max` on Mistral 5 Nano. In the OpenAI APIs, a
  `reasoning_effort` that the model does not have becomes the closest one.
- **Mistral 5 Nano can use the `max` level.** NAPKIN changed it to `high`.
- **Qwen4-35B-A3B can use the `high` level**, and `medium`, which it does not have, no longer ends in an error.

## 2.6.0 (2026-12-24)

The three models are faster, above all in long conversations and in decode. No weight and no quantization changed. The
kernels, options and probes that the engines did not use are gone: about 79,000 lines removed and 12,000 added. All three
engine packages are new: `engine-mistral-5-nano-v8`, `engine-qwen4-35b-a3b-v7` and `engine-qwen3.8-flash-next-v7`.

### Before you update

- **Stop the resident, run the installer after `git pull`, then `napkin pull all`, and load the weights again.** This version
  needs `llm-http-server` 1.3.0, which the installer adds. On the Qwen models the weights have a new layout in GPU memory,
  and the new engine refuses weights loaded by the 2.5.0 resident with an error. See [Install](README.md#install).
- `napkin serve --model` writes the engine configuration again. A configuration file that you keep by hand needs the new
  template of `models/engines/`, which has fewer keys.

### Speed

Tokens per second on Windows 11, `--fast`, 4 slots, `temperature 0.7`, 85 W, against 2.5.0 in alternated runs:

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano |
|---|---|---|---|
| Prefill, new 32k prompt | 1,462 → 1,495 | 2,640 → 2,852 | no proven change |
| Prefill, new 4k prompt (code) | not measured | 2,661 → 2,781 | no proven change |
| Prefill, turn of a 38k conversation | 1,199 → 1,301 | 2,174 → 2,541 | no proven change |
| Decode, after a new 4k prompt (code) | not measured | 67.1 → 84.9 | 78.3 → 88.8 |
| Decode, in a 35k conversation | 37.0 → 45.1 | 56.5 → 78.1 | 66.8 → 80.0 |
| Four requests together, total | no proven change | 98.1 → 112.8 | 81.3 → 110.3 |

In a conversation, each turn also reads fewer old tokens again, on the three models. Every case, with its interval and
conditions, is in the [benchmark history](benchmarks/history/HISTORY.md#v260-compared-with-v250-the-three-models-at-85-w).

### HTTP server

With `llm-http-server` [1.3.0](https://github.com/mavizao/llm-http-server/blob/main/CHANGELOG.md):

- `POST /v1/responses`, the OpenAI Responses API, without stored responses.
- The `x-ignored-parameters` header names the parameters of a request that NAPKIN does not support.
- The dashboard shows the versions of NAPKIN and of the HTTP server.
- A PDF that mixes pages with text and scanned pages says which pages were not read, instead of losing them in silence.

### Output that can change

- **With `temperature` above 0, the same `seed` can give another text than 2.5.0.** The sampler is new; the
  distribution is the same.
- **On the Qwen models, a request that reuses the start of an earlier prompt can give another text than 2.5.0.** The
  prompt is split at another point, so the sums are rounded in another order.
- **On Mistral 5 Nano, a new prompt that leaves 1 to 15 tokens in its last 4,096-token block can change a word**, for
  the same reason.
- In our tests at `temperature = 0`, all the other requests gave the same text as 2.5.0, except requests that run at the
  same time on Qwen3.8-Flash-Next, which could already change from one run to the next in 2.5.0.

### Fixes

- **The Qwen engines no longer stop when the Engram hot tier fills the GPU memory and a conversation needs more.** The
  hot tier now gives memory back.
- When there is not enough memory to start, the message says how much the engine needs, how much is free and what to
  do.
- The server and the engine now keep the same list of saved prefixes. Before, with more than six long prompts, the
  server could ask for a prefix that the engine had already dropped, and the prompt was read again.

### Documentation

- The README is new and short. What it had on requirements, Linux, ROCm, memory, network and Claude Code is in
  [docs/GUIDE.md](docs/GUIDE.md), and the build instructions are in [docs/BUILDING.md](docs/BUILDING.md).

### Removed

- `napkin resident`: `--no-keep-alive` and `--no-delta-e8m0`, which the server refused, and `--control`, `--headers`,
  `--model-config`, `--context`, `--batch` and `--tokens-per-step`, which repeated what the catalog decides.
- `napkin config --show`: use `napkin config`.
- The live runner of `benchmarks/run_benchmarks.py`, which needed a private folder. The script now only renders the
  report from the recorded results.
- The command lines of the weight converters. `napkin pull` still converts the weights.
- Environment variables that switched kernels or turned on profiles inside the engines.

### Known limits

- The engine does not see GPU memory in use by other programs on Windows. On Qwen4-35B-A3B it can start with less free
  memory than it needs. 2.5.0 has the same limit.

## 2.5.0 (2026-12-23)

Mistral 5 Nano decodes 42 to 95% faster, reads prompts faster, and serves up to four requests at the same time. The
Qwen models now fail with a clear error on logits that are not finite. All three engine packages are new:
`engine-mistral-5-nano-v7`, `engine-qwen4-35b-a3b-v6` and `engine-qwen3.8-flash-next-v6`.

### Before you update

- **Run `napkin pull all` after `git pull`**, with the resident stopped. The server and the Mistral 5 Nano engine changed
  together: do not keep the 2.4.0 engine with this version. If you compile the engine yourself, run `napkin build`
  again. See [Install](README.md#install).
- Coming from 2.4.0, there are no new Python packages and no new ROCm.

### Mistral 5 Nano

Windows 11, one slot, default mode, 85 W, against 2.4.0 in alternated runs:

| | 512 tokens | 4,096 tokens | 8,192 tokens |
|---|---|---|---|
| Cold prefill, `--fast` | 1,286 → 1,607 tok/s | 1,966 → 2,232 tok/s | 1,935 → 2,254 tok/s |
| Cold prefill, Normal | 1,126 → 1,448 tok/s | 1,734 → 2,183 tok/s | 1,704 → 2,174 tok/s |
| Decode, `--fast` | 63.3 → 90.2 tok/s | 54.7 → 84.4 tok/s | 59.7 → 85.2 tok/s |
| Decode, Normal | 36.6 → 71.3 tok/s | 35.8 → 62.4 tok/s | 35.9 → 62.2 tok/s |

- **Requests in different slots now run together** instead of taking turns. Four requests reach 141 tok/s in total in
  `--fast` (76 before) and 110 tok/s in Normal (47 before).
- Decode with `temperature` is 37 to 70% faster in the default mode.
- Saving the prompt for the next turn no longer adds a block to the prefill.
- **The weights take more GPU memory**: 49.23 GiB in `--fast` (48.56 before) and 51.01 GiB in Normal (50.58 before).
- Greedy output can differ from 2.4.0 in some words, because the order of the floating-point sums changed. Within 2.5.0
  it is the same with and without speculative decoding, and with other requests running.
- **With `temperature` above 0 and speculative decoding, the same `seed` can give another text when other requests run
  at the same time.** The number of drafts now depends on how many requests are active.

### Qwen models

- A request whose logits are not finite (NaN or infinity) fails with an error that says so, in prefill and in decode.
  Nothing of that request stays in the prefix cache.

### HTTP server

- When the engine stops with an error, the message now includes the cause.

## 2.4.0 (2026-12-23)

Log probabilities, raw prompts and fixed-length output for benchmarks, prompt reuse between turns on Mistral 5 Nano, and
ROCm 10.3 installed once per user. All three engine packages are new: `engine-qwen3.8-flash-next-v5`,
`engine-qwen4-35b-a3b-v5` and `engine-mistral-5-nano-v6`.

### Before you update

- **Run the installer again after `git pull`, then `napkin pull all`.** This version needs `llm-http-server` 1.2.0 and,
  on Windows, ROCm 10.3, which the installer adds. See [Install](README.md#install).

### ROCm and builds

- **ROCm is installed once per user, outside the clone.** A new clone or a recreated `.venv` no longer downloads it
  again. `ROCM_PATH` is now accepted on Windows as on Linux, and a ROCm already inside `.venv` keeps working. See
  [Which ROCm NAPKIN uses](docs/GUIDE.md#which-rocm-napkin-uses).
- **ROCm 10.3 is the default on Windows too**, and the Windows engines are now compiled with it.
- **The installers no longer install the ROCm development files.** `napkin build` asks before installing what it needs;
  `napkin build <model id> --yes` installs without asking.
- `napkin build` gives the same binaries in any folder, so you can compare your build with the SHA-256 of the release.

### Mistral 5 Nano

- **A follow-up in the same conversation reuses the prompt already computed**, in steps of 2,048 tokens. With a prompt of
  3,486 tokens, the first token came in 0.9 s instead of 2.0 s (Windows, `--fast`), with the same text as a full prefill.
- This uses about 30 MiB more GPU memory per slot. In exchange, a new prompt of about 3,400 tokens is read 5% slower than
  in 2.3.0 (2,021 → 1,914 tok/s on Linux); at 7,700 tokens the speed is the same.
- The generated text did not change from 2.3.0 in the prompts compared.

### Qwen models

- The Engram table is read from the SSD with up to 64 threads instead of 16.

### HTTP server

- `POST /v1/completions` sends the prompt to the model as written, without the chat template, and accepts it as text or
  as a list of token ids. Special tokens are left out of the returned text.
- `ignore_eos: true` generates up to `max_tokens` on both `/v1/completions` and `/v1/chat/completions`.
- `cache_prompt: false` computes the whole prompt instead of reusing a cached prefix.
- `/v1/completions` returns log probabilities with `logprobs: N`, or `logprobs: true` and `top_logprobs: N`, up to 20 per
  token, on Qwen4-35B-A3B and Qwen3.8-Flash-Next. They come from the model logits before temperature, `top_p` and
  `top_k`. These requests decode one token at a time, without speculative decoding.

## 2.3.0 (2026-12-22)

Mistral 5 Nano reads prompts about twice as fast and decodes 10 to 27% faster per step. Its engine package is new
(`engine-mistral-5-nano-v5`); the Qwen packages did not change.

### Mistral 5 Nano

Windows 11, `--fast`, one slot, 85 W, against 2.2.0 in the same session:

| | 512 tokens | 4,096 tokens | 8,192 tokens |
|---|---|---|---|
| Cold prefill | 555 → 1,225 tok/s | 875 → 1,804 tok/s | 846 → 1,750 tok/s |
| Decode, default mode | 34.6 → 30.5 ms/step | 35.2 → 30.1 ms/step | 35.5 → 30.7 ms/step |

- Prefill runs in blocks of 4,096 tokens. This uses about 0.38 GiB more GPU memory, already counted when NAPKIN picks
  slots and context.
- Greedy output can differ from 2.2.0 in some words, because the order of the floating-point sums changed. Within 2.3.0
  it is the same with and without speculative decoding.

### HTTP server

The HTTP server, the dashboard and the web chat now come from the `llm-http-server` package, shared with REDLINE.
`napkin serve` keeps its command, its options, the metrics history and the conversations saved in the browser.

#### Before you update

- **Run the installer again after `git pull`.** It adds the new package to `.venv`; without it, `napkin serve` stops and
  says what to run. See [Install](README.md#install).
- **Network access now needs a token.** If you start the server with `--host 0.0.0.0`, or any address outside
  `127.0.0.1`, it is refused until you also pass `--allow-external`, `--allowed-hosts` with the names or addresses the
  clients use, and a token in `--token-file` or `NAPKIN_API_TOKEN`. On an isolated machine, `--allow-no-token` replaces
  the token. The default, `127.0.0.1`, needs nothing.
- Behind a reverse proxy, list its host name in `--allowed-hosts`: a request with another `Host` header is refused.
- `python -m napkin.server`, if you call it directly, has English options only, the same as `napkin serve`.
- **The metrics file and the saved conversations are converted once.** It happens on the first start and on the
  first visit of each browser, and nothing is lost. An older version of NAPKIN cannot read them afterwards: keep a
  copy of the metrics file if you may go back.
- **The routes under `/api/` have English names**, and so do their fields. The OpenAI and Anthropic APIs did not
  change. If you have a script that calls the dashboard routes, use the table below.

#### New

- The chat accepts images when the loaded model reads them.
- Both APIs accept PDF files with a text layer.
- The Anthropic API accepts `search_result`, `tool_reference` and `compaction` blocks.
- The dashboard and the chat ask for the token on a login page when the server has one.
- `reasoning_effort` accepts `max`, the same as `xhigh`.

#### Changed

- System messages sent in the middle of a conversation keep their position.
- Attached text is no longer cut at 400,000 characters.
- Stopping the server waits up to 30 seconds for the responses in progress.
- A request must arrive within 60 seconds, and at most 256 connections are open at a time.
- Fields of the wrong type are refused with status 400 instead of being ignored.
- During a model switch, a streamed request gets status 503 (OpenAI) or 529 (Anthropic), not an error inside a 200.
- A client that disconnects while waiting leaves the queue.
- After a long cancelled request, the GPU is released when the idle time ends, even with the queue probe off.
- `run_benchmarks.py --manage-http-8080` no longer stops a server whose state it cannot read, for example one that asks
  for a token.

#### Renamed routes

| Before | Now |
|---|---|
| `GET /api/estado` | `GET /api/state` |
| `GET /api/metricas` (events `metricas` and `fim`) | `GET /api/metrics` (events `metrics` and `end`) |
| `GET /api/historico?janela=` | `GET /api/history?window=` |
| `GET /api/requisicoes?limite=` | `GET /api/requests?limit=` |
| `GET /api/modelos` | `GET /api/models` |
| `GET /api/modelo/troca` | `GET /api/model/switch` |
| `POST /api/modelo/trocar` (`modelo`, `perfil`) | `POST /api/model/switch` (`model`, `profile`) |
| `POST /api/motor/iniciar` | `POST /api/engine/start` |
| `POST /api/anexos/extrair` (`nome`, `conteudo_base64`, `tipo_mime`) | `POST /api/attachments/extract` (`name`, `content_base64`, `mime_type`) |
| header `X-Solicitacao-Local` | header `X-Local-Request` |

The changelog of the `llm-http-server` package has the complete list, with the renamed fields.
