# NAPKIN Guide

Everything the [README](../README.md) leaves out. The commands are for Windows PowerShell; on Linux and WSL2, use `./napkin.sh`
instead of `.\napkin`.

- [Requirements](#requirements)
- [Linux and WSL2](#linux-and-wsl2)
- [Which ROCm NAPKIN uses](#which-rocm-napkin-uses)
- [Downloading models](#downloading-models)
- [Loading and serving](#loading-and-serving)
- [Slots, context and memory](#slots-context-and-memory)
- [Loading and changing models](#loading-and-changing-models)
- [API details](#api-details)
- [Network access](#network-access)
- [Claude Code](#claude-code)
- [Lemonade Server](#lemonade-server)
- [Updating from an old clone](#updating-from-an-old-clone)

## Requirements

NAPKIN is [open source under Apache 2.0](../LICENSE). The [native code](../kernels/) can be [built locally](BUILDING.md); prebuilt engine packages are a convenience, not a separate edition. Model checkpoints and third-party software have their own license terms.

### Which models fit my APU?

**A 64 GB Strix Halo (`gfx1151`) supports Qwen4 and Glimmer individually.** 128 GB is not a platform requirement. The same per-model limits apply on Windows and native Linux.

| Model | GPU target | Installed RAM minimum | Required allocatable GPU pool | Model download |
|---|---|---:|---:|---:|
| Qwen4-35B-A3B | `gfx1150`, `gfx1151`, `gfx1152` | 48 GB | 28 GB | 42 GB |
| Muse Glimmer 1.5 | `gfx1150`, `gfx1151`, `gfx1152` | 48 GB | 28 GB | 18 GB |
| Mistral 5 Nano | `gfx1151` | 128 GB | 80 GB | 65 GB |
| Qwen3.8-Flash-Next | `gfx1151` | 128 GB | 96 GB | 123 GB |

The [catalog](../models/catalog.json) checks installed RAM and the allocatable pool separately. **Do not add the two columns**: the integrated GPU shares system memory. The 2 GB UMA reservation is a firmware setting, not the size of this pool. Downloads consume disk space. Available RAM after other applications, KV cache, session buffers and NPU allocations determines whether a particular profile or combination fits. Start with one model and automatic slots on a 48 or 64 GB machine. The 128 GB benchmark configuration is not a minimum for the engine.

### Windows checklist

Run `napkin doctor` for hardware and setup diagnostics before loading weights.

| Component | Windows 11 |
| :--- | :--- |
| **Processor** | AMD Ryzen AI with RDNA 3.5: Strix Halo (`gfx1151`, e.g. Max+ 395), Strix Point (`gfx1150`, Radeon 890M/880M) or Krackan Point (`gfx1152`, Radeon 860M/840M). See [model eligibility](#which-models-fit-my-apu) above. |
| **Windows** | Windows 11, build 22000 or later |
| **Unified memory mode & HAGS** | **Required (`napkin resident` / `serve` / `doctor` gate, `2 GB <= UMA <= 4 GB` + `HwSchMode = 1`):** **`installer\install.ps1`** (or **`installer\install.ps1 -ConfigureMemoryOnly`**) configures **both** `installer\windows-unified-memory.reg` (`90%` WDDM commit limit, `8 GiB` CPU reserve, and **`HwSchMode = 1`** under `GraphicsDrivers` disabling Windows **Hardware-Accelerated GPU Scheduling / HAGS** for concurrent RDNA 3.5 GPU + XDNA 2 NPU submission stability) **and** switches AMD **Variable Graphics Memory / UMA Carveout** to **`2 GB`** automatically from Windows via `atiadlxx.dll` (`ADL2_Adapter_GPUUMACarveoutX2_Set`) before a single Windows reboot (manual BIOS `UMA Frame Buffer Size = 2 GB` is only needed as a fallback if firmware lacks VGM). `< 2 GB` (`512 MB` / `1 GB`) is rejected because RDNA 3.5 allocates `4 MiB` of non-evictable GPUVM page tables per mapped GiB in dedicated `Segment 0`; `2 GB` fits `> 300 GiB` of multi-process mappings while exposing `~115 GB` on `128 GB`, `~58 GB` on `64 GB`, and `~43 GB` on `48 GB` and reserving only `~1.6%` of RAM for static UMA (`~105–108 GiB` of host RAM free on `128 GB` Windows 11 when idle) |
| **Page file** | 64 GB or more recommended on 128 GB systems |
| **Graphics driver** | AMD Adrenalin `32.0.32029.2010` or later |
| **NPU driver** | Used by default on every model (required for `--eco-mode`; skipped in `--no-npu` GPU-only mode). Tested with AMD XRT driver `32.0.20102.4480` |
| **Disk** | 123 GB for Qwen3.8-Flash-Next, 42 GB for Qwen4-35B-A3B, 65 GB for Mistral 5 Nano, 18 GB for Muse Glimmer 1.5 |
| **Python** | 3.12 (`winget install -e --id Python.Python.3.12`) |
| **Power & CPU throttle**, for full speed | 93 W for SPL, sPPT and fPPT when repeating our 93 W benchmarks (`85 W` default daily limit), and Windows active power-plan minimum processor state **`PROCTHROTTLEMIN <= 5%`** with **`PROCTHROTTLEMAX = 100%`** (`PROCFREQMAX = 0`). The Windows *High performance* plan defaults to `100% / 100%`, keeping idle Zen 5 cores at full base clock and stealing package watts from the GPU and NPU; `napkin doctor` detects this and prints the exact `powercfg` commands to restore `5% / 100%` |

`installer\install.ps1` installs the rest: the Python packages inside `.venv`, and ROCm 10.3 once per user, in a folder that all the
clones share. You can run it again at any time.

Keep the Windows session unlocked while you measure: a locked session makes the GPU about 3.7 times slower.

## Linux and WSL2

By default, all models use the XDNA 2 NPU (`--no-npu` switches to 100% GPU mode). On native Linux the engine uses the `amdxdna` driver directly, without the XRT SDK.
**Keep the IOMMU enabled** when using the NPU: the driver needs it to access the NPU on the Ryzen AI Max+ 395. Check `cat /proc/cmdline` for
`iommu=off` or `amd_iommu=off`. If either is present, remove it from the kernel boot options and reboot.

Run `./napkin.sh doctor` and check the NPU line. To use NPU acceleration, the user running the engine needs read and write access to `/dev/accel/accel0` (or the `amdxdna` `/dev/accel/accel*` node).
In a container, the host must expose this device as well as the GPU (otherwise pass `--no-npu`). WSL2 only exposes the GPU, so WSL2 runs require `--no-npu`; for full GPU + NPU throughput, use native Windows or Linux.

| Component | Requirement |
| :--- | :--- |
| **ROCm & Unified GTT** | 10.3: `amdrocm-core-sdk10.3` (`gfx1150` / `gfx1151` / `gfx1152`) in `/opt/rocm`, from the AMD [release-candidate repository](https://rc.repo.amd.com/rocm/core/packages/), or the wheels of `./installer/install.sh --install-rocm-wheel`. **Unified Host Memory Mode is required:** set BIOS `UMA Frame Buffer Size` to `2 GB` (`2 GB <= UMA <= 4 GB`) and run `./installer/install.sh --configure-unified-memory` (without leading `sudo` — the script invokes `sudo` internally only for `90%` `amdgpu.gttsize` + `ttm.pages_limit`, `RLIMIT_MEMLOCK=unlimited`, and `/etc/udev/rules.d/99-napkin-fclk.rules` `render`-group FCLK permissions, keeping `.venv` owned by your user) followed by 1 reboot. Do not use 10.2 on WSL2: it hangs with several kernels queued ([TheRock#10097](https://github.com/ROCm/TheRock/issues/10097)) |
| **System libraries** | glibc 2.38 and the libstdc++ of GCC 13.2, or later (Ubuntu 24.04 has both). On an older system, [compile the engine](BUILDING.md) |
| **Kernel** | 7.0 or later on native Linux: older ones do not load the current NPU firmware |
| **NPU firmware** | Minimum tested version on native Linux: `1.1.2.64` (`17f0_10`/`17f0_11`/`17f0_20`). See [compatibility check](#npu-firmware-on-linux). |
| **Python** | 3.12 or later |

`napkin pull` installs the engine of the system it runs on. When the published engine cannot run on your machine, it says why, installs
the other files and points to `napkin build`.

For file access and development on WSL2 (not a substitute for NPU access):

- If the weights folder is on a Windows drive, such as `G:\NAPKIN\weights`, NAPKIN finds it as `/mnt/g/NAPKIN/weights`.
- For the large models, set `memory=96GB` under `[wsl2]` in `%USERPROFILE%\.wslconfig` and run `wsl --shutdown`.

### NPU firmware on Linux

`./napkin.sh doctor` reads the version reported by the `amdxdna` driver and compares it with the minimum tested version, `1.1.2.64`. If the version is older or cannot be determined, consult your hardware manufacturer or Linux distribution for compatibility information.

NAPKIN does not download, install or update NPU firmware. The engine packages contain inference kernels, not device firmware.

## Which ROCm NAPKIN uses

The default is ROCm 10.3 on both systems. If `ROCM_PATH` is set, NAPKIN uses that folder. Otherwise it looks in these places, and a
ROCm 10.3 in any of them comes before another version:

1. `/opt/rocm`, on Linux.
2. The ROCm wheels inside `.venv`, where old versions of the installer put them.
3. The shared folder: `%LOCALAPPDATA%\NAPKIN\rocm-<version>` on Windows, and `~/.local/share/napkin/rocm-<version>` on Linux (or
   `$XDG_DATA_HOME/napkin/rocm-<version>`).

On Windows, an engine only runs with the ROCm series that compiled it, so `napkin resident` skips the folders of other series. You can
delete the folder of a version you no longer use.

## Downloading models

```powershell
.\napkin pull                     # menu: Enter = the recommended model, a number = one model, a = all
.\napkin pull qwen4-35b-a3b       # one model by id
.\napkin pull all                 # every model that fits this machine
```

`pull` downloads the weights from Hugging Face and the engine from [GitHub Releases](https://github.com/mavizao/napkin/releases), and
checks every engine file by SHA-256. It continues an interrupted download, and it does not download again what you already have. The
Qwen4-35B-A3B weights are converted in streaming during the download, with NumPy only (zero PyTorch), while `napkin pull muse-glimmer-1.5`
downloads Meta's official quantization-aware-trained `INT4` checkpoint (`meta-models/Muse-Glimmer-1.5-30B-INT4`) and official `INT4`
`DFlash2` assistant (`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`) directly as published (`18 GB` total on disk, zero conversion).

When a release uses newer MTP weights, the list of `pull` says `MTP update available`, and `pull` downloads only them (1.7 GB on
Qwen4-35B-A3B). Load the weights again to use them. The MTP proposes the drafted tokens, and the model still checks each one.

The weights can be on another drive:

```powershell
.\napkin config --weights-dir G:\NAPKIN\weights
.\napkin config                                    # shows the folder in use
.\napkin config --reset                            # back to weights\ in the repository
```

The environment variable `NAPKIN_WEIGHTS_DIR` comes before this setting.

## Importing other versions of the models

`napkin import` takes another version of Qwen3.8-Flash-Next, Qwen4-35B-A3B, Mistral 5 Nano or Muse Glimmer 1.5, such as a fine-tune, a merge or a LoRA, and converts it to the exact
format of the engine. The variant runs on the engine of its base model, with the same speed features.

```powershell
.\napkin import <owner>/<model> --dry-run             # shows the plan and writes nothing
.\napkin import <owner>/<model>                       # asks before it starts
.\napkin import <owner>/<model> --file Q8_0           # one of the GGUF files of the source, by part of its name
.\napkin import D:\models\my-finetune --name My-Model
```

You do not need to download the official model. The import installs the engine if it is missing, and the plan shows its size. If the
official model is on the disk, everything the source shares with it is copied from there. If not, the import reads those parts from Hugging
Face while it converts, and does not keep the official model.

The source can be:

- a Hugging Face repository, as `<owner>/<model>`, `<owner>/<model>@<revision>` or its URL;
- a folder, a `.safetensors` file or a `.gguf` file on this machine;
- `modelscope:<owner>/<model>`, `ollama:<model>`, or an https link to a `.gguf` file.

| Format of the source | Result |
| :--- | :--- |
| BF16 or F16, in safetensors or GGUF | The best: the same conversion as the official weights |
| GGUF Q8_0, FP8, MXFP4, MLX with 8 bits | Practically the same |
| GGUF with 4 to 6 bits, NVFP4, AWQ, packed INT4, MLX with 4 to 6 bits | Works, with a warning: the loss of the source adds to the one of the engine format |
| 3 bits or less | Refused, unless you pass `--allow-lossy` |
| LoRA in safetensors, trained on the official model | Added to the official BF16 weights |
| EXL3, PyTorch `.bin`, GPTQ, bitsandbytes, LoRA in GGUF, DoRA | Refused, with the reason |

A variant takes the same disk space and the same GPU memory as its base model, whatever the size of the source. The number of layers, the
hidden size and, on MoE models, the number of experts (or the dense FFN size on Muse Glimmer 1.5) must be the ones of the base model, so a pruned model does not work. Neither does a changed vocabulary.
Settings such as the RoPE base or the number of active experts are fixed in the engine: the import warns when the source has other ones.
In MLX, Mistral 5 Nano and Muse Glimmer 1.5 are read with the tensor names of `mlx-vlm`, which `mlx-community` uses.

The plan says where shared parts come from. The MTP weights (or the DFlash2 drafter on Muse Glimmer 1.5), the vision tower and the n-gram table come from the source when it has them in good
condition, and from the base model when it does not. The chat template is always the one of the base model, because the server knows it.

An interrupted import continues when you run the same command again. The result is the folder `<weights folder>\<variant id>`, and the variant
appears in `napkin serve`, in the chat and in the API, even with the server running. To remove a variant, unload it and delete its folder.

After an update of NAPKIN, `napkin pull <variant id>` updates the engine of the variant and downloads no weights. `napkin pull all` would also
download the official models.

## Loading and serving

```powershell
.\napkin serve                                     # asks for the model, the mode, the slots and the KV cache
```

Or in two steps, without questions:

```powershell
.\napkin resident --fast --model qwen3.8-flash-next
.\napkin serve --model qwen3.8-flash-next --slots 2 --context 131072
```

- `resident` loads the weights and leaves them in GPU memory, in the background. `resident --stop` frees them.
- `serve` starts the HTTP server. Ctrl+C stops the server; the weights stay loaded. It takes the mode, normal or `--fast`, from the
  resident. A model that is not in memory yet is loaded by `serve` itself, in the fast mode (write `Qwen4-35B-A3B`, the name of the
  normal one, to load that).
- By default, all four engines use the XDNA 2 NPU for large-prompt prefill while the GPU decodes tokens and handles short prompts. On Qwen,
  `--fast` offloads projections, shared experts and routed MoE across every layer for long prompts (and Normal mode does the same on
  Qwen4-35B-A3B, while offloading part of layer 0 on Qwen3.8-Flash-Next). Mistral 5 Nano and Muse Glimmer 1.5 run their own full-layer
  zero-drain NPU pipelines.
- **GPU-only mode (`--no-npu`) & Strix Halo BIOS / FCLK protection (`ROCm/TheRock #8709`):** pass `--no-npu` to `napkin resident` (or
  to `napkin serve`, when it loads the model) to run 100% on the GPU without touching XRT or `/dev/accel/accel*`. On Strix Halo (`gfx1151`) machines,
  NAPKIN checks firmware safety once at startup and in `napkin doctor`:
  - **Windows 11:** if SMBIOS reports `AGESA StrixHaloPI-FP11 <= 1.0.0.2` (before `1.0.0.2b`, `PMFW < 10.100.8.0`, e.g. GEEKOM A9 Mega
    BIOS `0.13`), NAPKIN displays a prominent warning banner and automatically starts in `--no-npu` mode so concurrent GPU + NPU traffic
    cannot hard-reset the PC. (If the AGESA version cannot be read from SMBIOS, NAPKIN prints a warning and starts with the NPU enabled.)
    The compatibility threshold is `PMFW >= 10.100.8.0` (`AGESA >= 1.0.0.2b`). Consult your system manufacturer about BIOS compatibility.
  - **Native Linux:** NAPKIN reads `fw_version/smc_fw_version` (`PMFW`) directly from `sysfs`. When `smc_fw_version` is not exposed by the kernel,
    the fallback reads the `AGESA` (`StrixHaloPI-FP11`) version via Linux DMI (`/sys/class/dmi/id` and `/sys/firmware/dmi/tables/DMI`; note that
    `/sys/firmware/dmi/tables/DMI` has `0400 root:root` permissions). Machines confirmed on fixed firmware (`PMFW >= 10.100.8.0` or
    `AGESA >= 1.0.0.2b`) skip `FCLK` pinning and print no warning. If neither `PMFW` nor `AGESA` can be read without `root` privileges (and `FCLK`
    is not already locked at `2,000 MHz`), NAPKIN emits an explicit startup `WARNING` banner instructing you to verify your BIOS version
    (`PMFW >= 10.100.8.0` / `AGESA >= 1.0.0.2b`) and configure the `udev` `FCLK` rule (`./installer/install.sh --configure-unified-memory`). When
    defective Strix Halo firmware **is** detected (`PMFW < 10.100.8.0`, or DMI `AGESA StrixHaloPI-FP11 <= 1.0.0.2`) and the NPU is enabled
    (`not --no-npu`), NAPKIN displays a prominent `WARNING` banner on `stderr`, saves the active DPM mode in `dados/fclk-npu-linux.json` (unless
    `FCLK` was already pinned externally), **forces `FCLK = 2,000 MHz`** (`power_dpm_force_performance_level = manual` and top `pp_dpm_fclk` index
    — writing directly to `sysfs` when `/etc/udev/rules.d/99-napkin-fclk.rules` from `./installer/install.sh --configure-unified-memory` is
    installed, or elevating automatically via `sudo tee` when direct `sysfs` permission is missing), waits for the active `*` clock marker to
    settle, and restores your previous DPM mode when the last NPU resident unloads. If `FCLK` still cannot be pinned on confirmed defective
    firmware even after `sudo tee` (for example, an unprivileged headless service without the `udev` rule or `sudo`), NAPKIN refuses to start
    rather than risking a whole-PC freeze or silently disabling the NPU (pass `--no-npu` for GPU-only mode, or `--force-npu` to override).

### Eco mode (`--eco-mode` and `--apply-system-power`)

`--eco-mode` shifts additional prefill work of any of the four models (`qwen4-35b-a3b`, `qwen3.8-flash-next`, `mistral-5-nano`, `muse-glimmer-1.5`) onto the
XDNA 2 NPU (incompatible with `--no-npu`). The reported SoC power is not a measurement of the NPU alone.

- **Default Eco check:** without `--apply-system-power`, the Eco check does not change the OS power plan or package limits. The independent NPU safety mechanism on affected native Linux Strix Halo systems can still set DPM to manual and pin FCLK, including via `sudo tee`, then restore DPM on unload (see [loading and serving](#loading-and-serving)).
  Eco startup checks that the machine is already configured at **`<= 40 W`** (or in an OS power-saving plan) and
  **cancels startup if power is `> 40 W`**, asking you to lower your system power limit or pass `--apply-system-power`:

  ```powershell
  .\napkin resident --fast --eco-mode --model qwen4-35b-a3b
  .\napkin serve --model qwen4-35b-a3b
  ```

- **Automatic host switch & restore (`--apply-system-power`):** add `--apply-system-power` alongside `--eco-mode` (on `napkin resident` or
  `napkin serve`) to let NAPKIN switch your OS power profile automatically while the model is loaded and **restore your previous OS power mode
  when the resident unloads** (works on any Windows 11 PC without G-Helper or Administrator rights, and on any Linux system):

  ```powershell
  .\napkin resident --fast --eco-mode --apply-system-power --model qwen4-35b-a3b
  # or directly in one command:
  .\napkin serve qwen4-35b-a3b --eco-mode --apply-system-power
  ```

- `--fast` is an option of `resident`, not of `serve`. Qwen3.8-Flash-Next and Mistral 5 Nano need it in eco mode; **Qwen4-35B-A3B and Muse Glimmer 1.5 run `--eco-mode` in both Normal and `--fast` modes**. `serve` follows the mode of the resident (`--apply-system-power` requires `--eco-mode`).
- **How `--eco-mode` verifies or applies `<= 40 W`:**

  | System | Without `--apply-system-power` (read-only) | With `--apply-system-power` (applies & restores on unload) |
  | :--- | :--- | :--- |
  | Windows 11 | If [G-Helper](https://github.com/seerge/g-helper) has **Apply Power Limits** enabled, checks SPL/sPPT/fPPT `<= 40 W`; otherwise checks Windows **Best power efficiency** or **Power saver** | Saves your active scheme & overlay GUIDs (`dados\energia-eco-sistema.json`), switches Windows 11 via `powrprof.dll` to **Best power efficiency** (or **Power saver**), and restores your previous mode on unload |
  | Native Linux | If APU `amdgpu` `hwmon/power1_cap` is present, checks `<= 40 W`; otherwise checks `/sys/firmware/acpi/platform_profile` is `low-power` or `quiet` | Saves your active profile (`dados/energia-eco-sistema.json`), switches via `powerprofilesctl set power-saver` (no `sudo` needed on desktop) or `/sys/firmware/acpi/platform_profile` + `power1_cap` (`36 W` when writable), and restores on unload |

- **Thermals and throughput (at `<= 40 W`):** in `v3.0.0` (`2 GB` UMA) on Native Linux at a `36 W` package cap, peak SoC temperature drops by
  **37–43 °C** (`53–56 °C` vs `90–98 °C` at `93 W`), while `Qwen4-35B-A3B --fast` still sustains **`2,000 tok/s`** prefill and
  **`137.6 tok/s`** code decode (`255.2 tok/s` `4`-slot JSON) and `Mistral 5 Nano --fast` sustains **`1,403 tok/s`** prefill. See
  [BENCHMARKS.md](../BENCHMARKS.md#eco-mode---eco-mode--40-w----apply-system-power-native-linux-36-w-speed--thermals).

## Slots, context and memory

A slot is one request in progress. `--slots` is 1, 2 or 4 (4 by default on the Qwen models and Muse Glimmer 1.5, 1 on Mistral 5 Nano), and `--context` is the
number of tokens of each slot. Without `--context`, NAPKIN takes the largest that fits the free memory. A combination that does not fit is
refused, with the numbers.

These are **session budgets** from the [engine manifests](../models/engines/), with weights already loaded and the default KV type. They are neither total system requirements nor observed process memory. Flash Next includes a safety allowance. For measured resident memory see the [Windows snapshots](../BENCHMARKS.md#windows-11-memory-footprint--startup-latency-normal-vs---fast).

The [individual profile check](../napkin/pacote.py) uses 1 GiB margins for GPU and host RAM. The [multi-model planner](../napkin/coordenador_multimodelo.py) instead reserves 1.5 GiB of GPU capacity and 4 GiB of host RAM globally and accounts for host-backed GPU allocations and XRT buffers. Do not sum individual margins to predict multi-model capacity.

| Slots × context | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano | Muse Glimmer 1.5 |
| :--- | ---: | ---: | ---: | ---: |
| `1 × 65,536` | 17.6 GiB GPU, 10.7 GiB RAM | 6.1 GiB GPU, 0.7 GiB RAM | 6.1 GiB GPU, 3.23 GiB RAM | 6.6 GiB GPU, 1.1 GiB RAM |
| `1 × 131,072` | 22.0 GiB GPU, 12.7 GiB RAM | 7.9 GiB GPU, 0.6 GiB RAM | 6.1 GiB GPU, 3.23 GiB RAM | 7.0 GiB GPU, 1.1 GiB RAM |
| `1 × 262,144` | 28.3 GiB GPU, 16.7 GiB RAM | 11.5 GiB GPU, 0.5 GiB RAM | 6.9 GiB GPU, 3.23 GiB RAM | 7.8 GiB GPU, 1.1 GiB RAM |
| `1 × 524,288` | see *Longer contexts* | see *Longer contexts* | 8.3 GiB GPU, 3.23 GiB RAM | 9.5 GiB GPU, 1.1 GiB RAM |
| `1 × 1,048,576` | see *Longer contexts* | see *Longer contexts* | 11.2 GiB GPU, 3.23 GiB RAM | 13.0 GiB GPU, 1.1 GiB RAM |
| `2 × 131,072` | 29.6 GiB GPU, 16.9 GiB RAM | 11.5 GiB GPU, 0.7 GiB RAM | 7.0 GiB GPU, 3.63 GiB RAM | 8.1 GiB GPU, 1.2 GiB RAM |
| `4 × 65,536` | 29.4 GiB GPU, 16.9 GiB RAM | 12.1 GiB GPU, 0.9 GiB RAM | 7.3 GiB GPU, 3.63 GiB RAM | 8.5 GiB GPU, 1.3 GiB RAM |
| `4 × 131,072` | `fp8` recommended; `bf16` subject to memory budget | 18.6 GiB GPU, 0.7 GiB RAM | 9.1 GiB GPU, 3.63 GiB RAM | 10.2 GiB GPU, 1.3 GiB RAM |
| `4 × 262,144` | `fp8` recommended; `bf16` subject to memory budget | 31.7 GiB GPU, 0.7 GiB RAM | 12.0 GiB GPU, 3.63 GiB RAM | 13.6 GiB GPU, 1.3 GiB RAM |

**XDNA 2 NPU host buffers and background Engram warmup.** While an engine session with NPU acceleration is open, XRT/amdxdna buffers live in host RAM (immutable `B` weight slabs use zero-pin `host_only` buffers formatted at session startup without consuming `Segment 0` VRAM or permanent `DXCore` commit, while small activation/output rings are shared coherently):
- Qwen and Glimmer adapt NPU buffer budgets to available memory. **Mistral 5 Nano has fixed eight-slot XRT rings**, independent of the HTTP slot count. Its planner reserves the maximum host budget from the manifest with the NPU enabled; the engine rejects an explicit budget that cannot cover the session instead of shrinking those rings. `--no-npu` skips the NPU buffers.
- On `128 GB` / `96 GB` machines where at least `table_bytes + 12 GiB` of RAM remains free after session startup, NAPKIN also warms the Qwen Engram table sequentially into the OS standby file cache in a low-priority background thread (pausing automatically whenever a request is active; disable with `NAPKIN_PREAQUECER_TABELA_ENGRAM=0`).

**KV cache & automatic 48/64 GB fallback.** `--kv-cache bf16` is the default of the Qwen models when it fits, and `napkin serve` automatically falls back `4 → 2 → 1` slots and `bf16 → fp8` KV cache on 48 GB and 64 GB machines when `--slots` / `--kv-cache` are not fixed. Mistral 5 Nano (`5.09 KiB/token`) and Muse Glimmer 1.5 (`6.50 KiB/token` across its 13 global layers) default to `fp8`. On the Qwen models, the QSA prefill indexer runs exact `FP32` up to `65,536` tokens and switches automatically to `WMMA BF16` above `65,536` tokens (`NAPKIN_QSA_INDEXER_WMMA=0` forces `FP32` up to `1M`; `=1` forces `WMMA BF16` at all lengths).

**Longer contexts (up to `1,048,576` tokens).** On engines with a shared KV pool, `--kv-pool` sets the total tokens shared across slots. **Mistral 5 Nano rejects `--kv-pool`**: each slot has its own dedicated FP8 DSA cache. For Flash Next at four slots of 131,072 or 262,144 tokens, the planner can calculate a BF16 budget even without a fixed manifest entry. That does not guarantee the profile fits. `Qwen4-35B-A3B`, `Mistral 5 Nano` and `Muse Glimmer 1.5` support **`1,048,576` (`1M`) tokens natively**; `Qwen3.8-Flash-Next` reaches `524,288` or `1,048,576` with `--yarn`:

```powershell
.\napkin serve --model qwen4-35b-a3b --slots 4 --context 1048576 --kv-cache fp8 --kv-pool 2097152
.\napkin serve --model mistral-5-nano --slots 1 --context 1048576
.\napkin serve --model muse-glimmer-1.5 --slots 1 --context 1048576
.\napkin serve --model qwen3.8-flash-next --slots 1 --context 1048576 --kv-cache fp8 --yarn
```

## Loading and changing models

The server keeps as many models loaded as the memory allows, on the same HTTP port. Choose one in the model selector of the dashboard or of
the chat page, which list the models you have downloaded:

- **Load alongside** keeps the models that are loaded. If the new one does not fit, the page says so and nothing is unloaded.
- **Replace** unloads the model you choose and then loads the new one. If the load fails, the previous model comes back.
- The profile selector changes the slots and the context of a loaded model. The weights stay in memory.
- **Unload**, on the dashboard, frees the memory of a model.

A model that is answering a request is never unloaded. The normal and the `-fast` mode of the same model cannot be loaded together.

You can also start with more than one:

```powershell
.\napkin serve qwen4-35b-a3b muse-glimmer-1.5
```

A model that is alone uses the whole machine. When another one is loaded next to it, it keeps its slots and context, its cached prefixes are
dropped, and the memory is divided. For two models to fit, load the first one with a context that leaves room (`--context`, or the profile
selector). `--context`, `--kv-pool`, `--yarn` and `--no-memory-check` apply to the models of the command line; `--slots` and
`--kv-cache` also to the ones loaded later, when they fit and accept them. While two or more are loaded, `--kv-pool` gives way to the division.

A request is answered by the model in its `model` field, and a model that is not loaded gets an HTTP 404: a request never loads one. Write
the ID as in `GET /v1/models`, which lists the loaded models. A name without the mode (`qwen4-35b-a3b`) goes to the mode that is loaded.
A name that NAPKIN does not know, such as `gpt-4o`, is answered by the loaded model when there is only one, so programs that send a name
of their own keep working; with two or more, it gets the 404. The routes are `POST /api/model/load` and `POST /api/model/unload`, described in the
[engine interface](https://github.com/mavizao/llm-http-server/blob/main/docs/ENGINE-INTERFACE.md#multi-model-routing) of `llm-http-server`.

`napkin update` restores one model: with more loaded, it asks you to unload the others first.

## API details

The server is [`llm-http-server`](https://github.com/mavizao/llm-http-server). Its README describes the routes and the parameters. On
NAPKIN:

- `temperature`, `top_p`, `top_k` and `seed` work on the GPU. When omitted, NAPKIN applies each model family's official `generation_config.json` defaults (`temperature: 1.0, top_p: 0.95, top_k: 20` on the Qwen models; `temperature: 1.0, top_p: 0.95, top_k: 64` on Muse Glimmer 1.5; `temperature: 1.0, top_p: 1.0` on Mistral 5 Nano), always preserving explicit client values. With `temperature: 0` (or `top_p: 0`), output is deterministic greedy.
- The same `seed` gives the same text only when the other requests in progress are also the same. The distribution does not depend on them.
- **Thinking levels & multi-turn reasoning history.** The chat shows only the levels that the model has: `low`, `medium` and `xhigh` on Qwen3.8-Flash-Next, `low`, `high`
  and `xhigh` on Qwen4-35B-A3B, `low`, `high` and `max` on Mistral 5 Nano, and `low`, `medium`, `high` and `xhigh` on Muse Glimmer 1.5. In the OpenAI APIs,
  a `reasoning_effort` that the model does not have becomes the closest one; inside `chat_template_kwargs` it is an error. The Anthropic API
  maps `output_config.effort` to the model's supported thinking levels, and multi-turn conversations preserve prior assistant reasoning blocks (`thinking_history`, controllable via `preserve_thinking`).
- **Images and scanned PDF files.** A request takes up to 2,048 image tokens on the Qwen models and Mistral 5 Nano (and up to 4,096 image tokens on Muse Glimmer 1.5), for all the images of the conversation together, and honors per-item `min_pixels` / `max_pixels` options on both images and scanned PDFs (plus `chat_template_kwargs.add_vision_id` on `Qwen3.8-Flash-Next`). Each scanned
  page of a PDF becomes an image, which takes up to 1,400 tokens and at least about 500. Four pages fit when they come in the same file, with
  less detail in each one. Sent one at a time, a page has more detail, but only two fit in a conversation. In a PDF that also has pages with
  text, the text is always read, and a note tells the model which scanned pages it did not get. Mistral 5 Nano takes images only in user
  messages: in the result of a tool, a scanned page becomes a note.
- **Tool calls.** The server checks the arguments of each call against the schema of the tool. If the model writes an invalid call, or skips
  a required one, the server can ask it once more before it answers. Both attempts share the output limit of the request, and the server
  never runs tools. When nothing usable is left, the client gets HTTP 422, or an error at the end of the stream. To go back to the earlier
  behavior, without the extra attempt, set `LLM_HTTP_TOOL_POLICY=compat` before `napkin serve` (in PowerShell,
  `$env:LLM_HTTP_TOOL_POLICY = "compat"`).
- **Reasoning budget.** With a server advertising `thinking_budget`, set it to a non-negative integer on Chat Completions, Responses or Messages. For example, use `"reasoning_effort": "high", "thinking_budget": 512` on Qwen4. A positive budget caps thinking when enabled; it does not turn it on. Zero disables the private body. Do not combine zero with an explicit request to enable thinking or a nonzero reasoning effort; the API rejects that conflict. Messages also accepts `thinking: {"type": "enabled", "budget_tokens": 1024}`. Omit the budget for unrestricted thinking within the output limit.
  At the cap the engine feeds the native closing token back into the same sequence. Glimmer counts only `to=self` bodies across channels. The model can then answer or call a tool. The closing token and response still need room in the total output limit; stops and EOS still apply.
  Mistral requires a native engine that advertises safe anchor replacement (`ancora_substituivel=1`) for budgeted thinking. Older engines reject that request before slot admission. Glimmer engines with `fronteira_mensagem=1` can use the full speculative width outside thinking; older builds use shorter steps with a budget. A forced closing token has no measured log probability and is reported as `-9999` with no alternatives.
- `n` (multiple choices), `anti_loop`, `ignore_eos`, `preserve_thinking`, and `cache_prompt` are supported. `cache_prompt: false` reads the whole prompt again.
- The Qwen models and Muse Glimmer 1.5 support `logprobs` (up to `20` alternatives per token) on `/v1/chat/completions`, `/v1/responses` and raw `/v1/completions`. Requests with scores use single-token `M = 1` decoding without speculation. On Mistral 5 Nano, Chat and Responses report unsupported scores in `x-ignored-parameters`; raw Completions returns HTTP 400. With tools and the default `recover` policy, Chat and Responses omit scores and report the ignored options on every model.
- The answer lists in the `x-ignored-parameters` header the parameters that NAPKIN does not support, such as `min_p`.

## Network access

The server listens on `127.0.0.1`. To reach it from other machines, name the hosts that clients use and set a token:

```powershell
.\napkin serve --host 0.0.0.0 --allow-external --allowed-hosts localhost,192.168.0.10 --token-file token.txt
```

The token can also be in the `NAPKIN_API_TOKEN` variable. The chat and the dashboard ask for it once. Traffic is plain HTTP: on a network you
do not trust, put a TLS proxy in front.

## Claude Code

`claude-wrapper.ps1` (Windows) and `claude-wrapper.sh` (Linux) start [Claude Code](https://claude.com/claude-code) on your local model:

```powershell
.\claude-wrapper.ps1                                                  # Qwen3.8-Flash-Next, 262,144 tokens of context
.\claude-wrapper.ps1 -Model Mistral-5-Nano -ContextTokens 65536
.\claude-wrapper.ps1 -Thinking -p "Summarize the modules of this repository."
```

```bash
./claude-wrapper.sh --model Qwen4-35B-A3B --context-tokens 131072
```

- **Give it the context of your slots.** Claude Code compacts the conversation at 80% of `-ContextTokens`. With the default of 262,144, start
  the server with `--slots 1`; with `4 × 65,536`, pass `-ContextTokens 65536`.
- The wrapper requests thinking off by default. `-Thinking` requests it on.
- Every other option goes to Claude Code as you typed it.
- The wrapper sets its variables only for the program it starts. Your Claude account and your other sessions do not change.

## Lemonade Server

NAPKIN integrates with [Lemonade Server (`lemonade-sdk/lemonade`)](https://github.com/lemonade-sdk/lemonade) as a native hybrid RDNA 3.5 GPU + XDNA 2 NPU backend (`recipe: "napkin"`):

```powershell
.\napkin doctor --json                             # structured readiness JSON for Lemonade's BackendManager
.\napkin lemonade status                           # checks NAPKIN + Unified Host Memory Mode + local lemond
.\napkin lemonade install-user-models              # merges user.NAPKIN-* into ~/.config/lemonade/user_models.json
.\napkin lemonade models-json --output models.json # exports the 4 hybrid entries for server_models.json
```

- **Registering models in Lemonade.** `napkin lemonade install-user-models` safely merges `user.NAPKIN-Qwen4-35B-A3B`, `user.NAPKIN-Qwen3.8-Flash-Next`, `user.NAPKIN-Mistral-5-Nano`, and `user.NAPKIN-Muse-Glimmer-1.5-30B-INT4` into `~/.config/lemonade/user_models.json` (or `--lemonade-cache <path>`), preserving every existing custom model in the file.
- **Managed subprocess lifecycle (`--lemonade` and `--stop-resident-on-exit`).** Standalone `napkin serve` keeps `napkin-resident` loaded in the background when you stop the HTTP server. When `lemond` starts NAPKIN as a managed backend subprocess:

  ```powershell
  .\napkin serve Qwen4-35B-A3B-NAPKIN --lemonade --host 127.0.0.1 --port 8080 --context 131072
  ```

  `--lemonade` automatically turns on `--stop-resident-on-exit`, binds to `127.0.0.1` by default, accepts Lemonade catalog aliases (`Qwen4-35B-A3B-NAPKIN`, `Qwen3.8-Flash-Next-NAPKIN`, `Mistral-5-Nano-NAPKIN`, `Muse-Glimmer-1.5-30B-INT4-NAPKIN`, and `user.NAPKIN-*`), and accepts optional `--auto-pull` to download missing weights and engine binaries on first load. When `lemond` unloads the model, `napkin serve` closes its sessions and attempts to stop managed residents. This is not a system-wide stop or a guarantee of immediate memory reclamation. The connector's explicit `napkin pull` download operation is separate from `--auto-pull`. `napkin update` preserves `--lemonade`, `--auto-pull`, and `--stop-resident-on-exit` across automatic restarts without unloading live weights during the HTTP swap. If a model cannot be unloaded, `napkin serve` still unloads the others, prints the error, and exits with code `1`. If the server never starts serving (the port is in use, for example), only the models that this command loaded are unloaded: the ones already in memory stay there.
- **Upstream C++ connector.** [`integrations/lemonade/`](../integrations/lemonade/README.md) holds `napkin.h`, `napkin_server.h`, `napkin_server.cpp`, `server_models.napkin.json`, and `lemonade.patch` ready for a pull request to `lemonade-sdk/lemonade`.

## Updating from an old clone

If an old clone reports “refusing to merge unrelated histories”, preserve the old directory and its local changes. Follow the [installation instructions](../README.md#install) in a new, empty directory, then migrate only the local settings and weights you need. Do not overwrite an existing checkout.

If `napkin serve` says that `llm-http-server` is not installed, run the installer again.
