<p align="center">
  <img src="brand/napkin-logo.png" alt="NAPKIN" width="260">
</p>

<h1 align="center">NAPKIN</h1>

<p align="center">
  <strong>Run large language models on AMD Ryzen AI RDNA 3.5 + XDNA 2 APUs, on Windows 11 or Linux.</strong><br>
  A native GPU + NPU inference engine for Strix Halo (<code>gfx1151</code>, 128 GB) and Strix Point / Krackan Point (<code>gfx1150</code> / <code>gfx1152</code>, 48–64 GB).
</p>

<p align="center">
  <a href="https://github.com/mavizao/napkin/releases/latest"><img src="https://img.shields.io/github/v/release/mavizao/napkin?label=release&color=f59e0b" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-475569" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/Windows%2011%20%C2%B7%20Linux-475569" alt="Windows 11 and Linux">
</p>

<p align="center">
  <a href="#speed">Speed</a> ·
  <a href="#install">Install</a> ·
  <a href="#models">Models</a> ·
  <a href="#use-it">Use it</a> ·
  <a href="docs/GUIDE.md">Guide</a> ·
  <a href="BENCHMARKS.md">Benchmarks</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

---

NAPKIN downloads a model, loads it into GPU memory and serves it on your machine, with an **OpenAI and Anthropic compatible
API**, a web chat and a live dashboard. It does not wrap llama.cpp, vLLM or PyTorch: the GPU kernels, the weight loader and the
scheduler are its own.

- **GPU and NPU on the same prompt (with automatic Linux `FCLK` forcing on older firmware and `--no-npu` GPU-only mode).** By default, all four models run zero-drain XDNA 2 NPU pipelines during prefill (full-layer across Normal and `--fast` on Qwen4-35B-A3B, Mistral 5 Nano and Muse Glimmer 1.5, and full-layer in `--fast` plus Layer-0 / `K = 3,072` `out_proj` in Normal on Qwen3.8-Flash-Next) while the GPU runs the rest. Pass `--no-npu` to run 100% on the GPU without touching XRT/`amdxdna`. On Strix Halo (`gfx1151`) machines affected by `ROCm/TheRock #8709`: on **native Linux**, **only** when defective firmware is detected (`PMFW < 10.100.8.0`, or DMI `AGESA StrixHaloPI-FP11 <= 1.0.0.2` if `smc_fw_version` is absent; fixed `PMFW >= 10.100.8.0` skips pinning and prints no warning), NAPKIN prints a visible startup warning, forces the Data Fabric clock (`FCLK`) to `2,000 MHz` automatically (directly via `sysfs` with the installer's `udev` rule, or via automatic `sudo tee` elevation), waits for `pp_dpm_fclk` to settle, and restores your previous DPM mode on unload; on **Windows 11**, if SMBIOS reports `AGESA StrixHaloPI-FP11 <= 1.0.0.2`, NAPKIN warns and boots in `--no-npu` mode (`--force-npu` overrides; if SMBIOS AGESA cannot be read, NAPKIN warns and starts with the NPU enabled).
- **Eco mode (`--eco-mode`, read-only `<= 40 W` check or automatic OS switch via `--apply-system-power`).** Pushes extra prefill onto the ~0.5 W NPU (available in both Normal and `--fast` on Qwen4-35B-A3B and Muse Glimmer 1.5, and in `--fast` on Qwen3.8-Flash-Next and Mistral 5 Nano). By default, startup verifies in read-only mode that your machine is `<= 40 W` (or in an OS power-saving plan); add `--apply-system-power` to let NAPKIN switch Windows 11 (`Best power efficiency` / `Power saver`, no G-Helper needed) or Linux (`powerprofilesctl` / `platform_profile` / `power1_cap`) automatically and restore your previous power mode on unload, running **37–43 °C cooler** (`53–56 °C` peak SoC at `36 W` vs `90–98 °C` at `93 W` on Native Linux) ([details](docs/GUIDE.md#eco-mode---eco-mode-and---apply-system-power)).
- **Fast in long conversations, up to 1M context.** Native `1,048,576`-token (`1M`) context on Qwen4-35B-A3B, Mistral 5 Nano and Muse Glimmer 1.5 (and `1M` via `--yarn` on Qwen3.8-Flash-Next). Each turn reads only what is new (`163–355 ms` time to first token for a +100-token follow-up after 32k tokens on Qwen and Mistral, `~1.0 s` on `30B` dense Glimmer 1.5), with automatic RAM-aware background Engram warmup on systems with spare RAM and a hybrid QSA prefill indexer (`FP32` up to `64k`, automatic `WMMA BF16` above `64k` within measured perplexity bounds).
- **Several models in one server.** Load a model next to another, replace it or unload it on the dashboard while the server runs, or start with two (`napkin serve qwen4-35b-a3b muse-glimmer-1.5`). A request goes to the model it names, and is never answered by another one. How many fit depends on the memory of the machine.
- **Up to four requests at the same time**, in one engine that shares weight reads and speculative verification across all active slots (`B = 1..4` static HIP Graphs on Qwen; unified `LINHAS = 16` batch-aware `MTP depth = 1..3` + `Prompt Lookup` on Mistral 5 Nano; unified `M_total <= 64` `DFlash2 T = 16` + coalesced `bloco_lote` short prefill on Muse Glimmer 1.5).
- **Text and images**, scanned PDFs, tool calls and thinking, across all four models.
- **Your own fine-tunes.** `napkin import` converts a fine-tune, a merge or a LoRA of Qwen3.8-Flash-Next, Qwen4-35B-A3B or Mistral 5 Nano to the format of the engine.
- **Works with Claude Code, Lemonade Server**, and any client of the two APIs (`.\napkin lemonade install-user-models` registers all four hybrid GPU+NPU models in Lemonade; `.\napkin serve <model> --lemonade` manages the resident lifecycle automatically).

## Speed

<p align="center">
  <img src="assets/charts/00_tok_s.png" alt="Three panels in tokens per second: reading the prompt by its size, writing with one request, and writing with four requests at the same time, by kind of answer" width="100%">
</p>

### Native Linux (`93 W`, `--fast`, `2 GB` UMA + `90%` `amdgpu` `GTT`)

<!-- speed:readme -->
| Tokens per second | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano | Muse Glimmer 1.5 |
| :--- | ---: | ---: | ---: | ---: |
| **Reading the prompt** | | | | |
| 4k-token prompt | 1,989 | 4,478 | 2,718 | 746 |
| 8k-token prompt | 2,212 | 4,553 | 2,703 | 748 |
| 32k-token prompt | 1,972 | 4,371 | 2,635 | 686 |
| **Writing, one request** | | | | |
| JSON answer | 117 | 180 | 137 | 105 |
| Code answer | 87 | 172 | 106 | 46 |
| Prose answer | 55 | 103 | 87 | 22 |
| Prose answer, after a 32k-token prompt | 57 | 115 | 84 | 17 |
| **Writing, four requests at the same time, the four added** | | | | |
| Four JSON answers | 183 | 359 | 168 | 92 |
| Four code answers | 140 | 315 | 166 | 42 |
| Four prose answers | 103 | 216 | 159 | 21 |
<!-- /speed -->

<sub>NAPKIN v3.0.0 on a Ryzen AI Max+ 395 at 93 W in Unified Host Memory Mode (<code>2 GB</code> UMA + <code>90%</code> <code>amdgpu</code> <code>GTT</code> pool), Ubuntu 24.04.5 LTS (kernel 7.4, ROCm 10.3, <code>amdxdna</code> fw <code>1.1.2.65</code>, <code>FCLK = 2,000 MHz</code>), <code>--fast</code>, <code>temperature 0</code>, thinking off (<code>low</code> on Muse Glimmer 1.5), warm Engram cache, measured end-to-end through the HTTP server (<a href="benchmarks/results_v3.0.0_linux_93w.json">results_v3.0.0_linux_93w.json</a>; in Normal mode at 91 W sustained, <code>Qwen3.8-Flash-Next</code> reaches <code>2,064 / 2,259 / 2,205 tok/s</code> at <code>4k / 8k / 32k</code>).</sub>

### Windows 11 (`93 W`, `--fast`, `2 GB` UMA + `90%` WDDM `Segment 3`)

<!-- speed_win:readme -->
| Tokens per second | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano | Muse Glimmer 1.5 |
| :--- | ---: | ---: | ---: | ---: |
| **Reading the prompt** | | | | |
| 4k-token prompt | 1,748 | 4,022 | 2,455 | 746 |
| 8k-token prompt | 1,884 | 4,296 | 2,516 | 740 |
| 32k-token prompt | 1,856 | 4,099 | 2,438 | 666 |
| **Writing, one request** | | | | |
| JSON answer | 113 | 169 | 119 | 109 |
| Pure code answer | 105 | 174 | 123 | 60 |
| Prose answer | 51 | 88 | 75 | 22 |
| Prose answer, after a 32k-token prompt (192-tok single pass) | 50 | 91 | 147 | 14 |
| **Writing, four requests at the same time, the four added** | | | | |
| Four JSON answers | 170 | 330 | 222 | 177 |
| Four pure code answers | 194 | 375 | 221 | 125 |
| Four prose answers | 98 | 195 | 151 | 62 |
<!-- /speed_win -->

<sub>NAPKIN v3.0.0 on the same Ryzen AI Max+ 395 at 93 W in Unified Host Memory Mode (<code>2 GB</code> UMA + <code>90%</code> WDDM <code>Segment 3</code> shared pool, HAGS disabled <code>HwSchMode = 1</code>), Windows 11 (ROCm 10.3, XRT), <code>--fast</code>, <code>temperature 0</code>, thinking off (<code>low</code> on Muse Glimmer 1.5), warm Engram cache, measured end-to-end through the HTTP server in a single pass per point (<a href="benchmarks/results_v3.0.0_win_93w.json">results_v3.0.0_win_93w.json</a>; <strong>Pure code</strong> measures natural algorithmic code generation without requesting or forbidding documentation, whereas the Native Linux <code>Code</code> rows above reflect the earlier docstring-annotated module prompt; short <code>B=1</code> and <code>B=4</code> runs generate up to <code>256</code> output tokens/slot (<code>max_tokens = 256</code>, stopping earlier on natural EOS; e.g. Mistral 5 Nano prose), and the post-<code>32k</code> continuation generates <code>192</code> tokens vs <code>256</code> tokens and 3-round median on Native Linux). Four requests: the tokens of the four answers divided by the time of the group, so divide by four for the speed of each one. <a href="BENCHMARKS.md">BENCHMARKS.md</a> has complete separate Native Linux and Windows 11 tables (Normal vs <code>--fast</code>, Cold/Hot/Follow-up, HumanEval accuracy, and Native Linux <code>--eco-mode</code> <code>36 W</code> speeds and temperatures).</sub>

## Install

You need an **AMD Ryzen AI APU with RDNA 3.5 GPU** (and **XDNA 2 NPU** for default hybrid prefill and `--eco-mode`; optional 100% GPU mode via `--no-npu`) — **Ryzen AI Max+ 395 / 390 / 385 (`gfx1151`, 128 GB RAM in Unified Host Memory Mode — `2 GB` UMA — for all four models)**, or **Ryzen AI 9 / 7 / 5 Strix Point (`gfx1150`) and Krackan Point (`gfx1152`) with 48 GB or 64 GB RAM** (for `Qwen4-35B-A3B` and `Muse Glimmer 1.5`) — plus **Python 3.12** and Git. NAPKIN runs in **Unified Host Memory Mode** (`90%` OS shared GPU/NPU pool + `2 GB <= UMA <= 4 GB`, target `2 GB`, plus Windows 11 HAGS disabled via `HwSchMode = 1`), keeping hardware GPUVM page tables (`4 MiB/GiB`) inside dedicated `Segment 0` while reserving only `~1.6%` of RAM for static UMA (`~105–108 GiB` of host RAM free on `128 GB` Windows 11 when no model is loaded); `napkin resident`, `napkin serve`, and `napkin doctor` enforce both at startup. By default, every model uses an accessible XDNA 2 NPU
and its [driver](docs/GUIDE.md#requirements) (or runs 100% on the GPU with `--no-npu`, enabled automatically on affected Windows Strix Halo firmware). On native Linux, **keep the IOMMU enabled** and
**use the current NPU firmware**, `1.1.2.64` or later: the one in Ubuntu 24.04 (`1.0.0.166`) is too old and [requests fail](docs/GUIDE.md#npu-firmware-on-linux).

**Windows 11** (PowerShell)

```powershell
git clone https://github.com/mavizao/napkin.git C:\NAPKIN
cd C:\NAPKIN
.\installer\install.ps1        # applies installer\windows-unified-memory.reg (disables HAGS HwSchMode=1 + 90% WDDM) + switches AMD UMA/VGM to 2 GB, installs Python & ROCm (reboot Windows once)
.\napkin doctor                # checks the machine; fix every FAIL line
.\napkin pull                  # choose a model and download it
.\napkin serve                 # choose the mode and the slots, and start
```

**Native Linux**

```bash
git clone https://github.com/mavizao/napkin.git ~/napkin && cd ~/napkin
./installer/install.sh --configure-unified-memory        # prompts sudo only for /etc/modprobe.d, limits.d & udev FCLK rule, then sets up .venv as your user (reboot once with BIOS UMA = 2 GB)
./installer/install.sh --install-rocm-wheel              # installs shared ROCm 10.3 wheels if /opt/rocm is not present (or combine both flags in one command)
./napkin.sh doctor                                       # checks the machine; fix every FAIL line
./napkin.sh pull                                         # choose a model and download it
./napkin.sh serve                                        # on older PMFW < 10.100.8.0 / AGESA <= 1.0.0.2, warns and forces FCLK = 2,000 MHz (via udev or sudo tee) and restores on unload
```

*(If you skipped `--configure-unified-memory` on Strix Halo with `PMFW < 10.100.8.0`, `./napkin.sh serve` automatically elevates `FCLK = 2,000 MHz` via `sudo tee`, or you can pre-pin `FCLK` once in sysfs / pass `--no-npu`; see [Linux and WSL2](docs/GUIDE.md#linux-and-wsl2).)*

Then open the chat at **<http://127.0.0.1:8080/chat>** or the dashboard at **<http://127.0.0.1:8080>**.

If PowerShell says that running scripts is disabled, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

**To update**, run `.\napkin update` (which updates the repository, packages and already-installed engines in place while keeping your loaded model warm), or update manually:

```powershell
.\napkin resident --stop
git pull
.\installer\install.ps1
.\napkin pull <model-id>       # updates the engine (and any changed weights) for each model you already have installed
```

On Linux, use `./napkin.sh` and `./installer/install.sh`. Note that `napkin pull all` downloads or updates every catalog model compatible with your machine's memory, not only the ones already installed. If you only use imported models, `napkin pull <variant id>` updates the engine and
downloads no weights. The [changelog](CHANGELOG.md) says what changes in each version.

## Models

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano | Muse Glimmer 1.5 |
| :--- | :---: | :---: | :---: | :---: |
| **Id in the commands** | `qwen3.8-flash-next` | `qwen4-35b-a3b` | `mistral-5-nano` | `muse-glimmer-1.5` |
| **APU targets (`RAM`)** | `gfx1151` (`128 GB`) | `gfx1150/1151/1152` (`48–128 GB`) | `gfx1151` (`128 GB`) | `gfx1150/1151/1152` (`48–128 GB`) |
| **Download** | 123 GB | 42 GB | 65 GB | 18 GB (Meta QAT `INT4`) |
| **Weights in GPU memory (`2 GB` UMA)** | **61.8 GiB** (`--fast`) / **63.0 GiB** (Normal) | **18.5 GiB** (`--fast`) / **19.1 GiB** (Normal) | **49.5 GiB** (`--fast`) / **51.2 GiB** (Normal) | **13.5 GiB** (Normal & `--fast`) |
| **Longest context (`1` slot)** | 1,048,576 (`--yarn`) / 262,144 native | **1,048,576 tokens** | **1,048,576 tokens** | **1,048,576 tokens** |
| **Images and scanned PDF files** | yes | yes | yes | yes |
| **Thinking levels** | low, medium, xhigh | low, high, xhigh | low, high, max | low, medium, high, xhigh |
| **XDNA 2 NPU** | default (`--no-npu` optional) | default (`--no-npu` optional) | default (`--no-npu` optional) | default (`--no-npu` optional) |

`Qwen4-35B-A3B` and `Muse Glimmer 1.5` compile as tri-arch fatbins (`gfx1150`, `gfx1151`, `gfx1152`) and fit on 48 GB and 64 GB unified-memory laptops and mini-PCs (automatically adapting slot count `4 → 2 → 1`, FP8 KV cache, and XRT NPU ring budgets).

- **Bounded perplexity & verified HumanEval accuracy.** NAPKIN pairs bit-preserving structural mechanisms (lossless `Delta-E8M0` scale compression, `0 ULP` `Int8-6b-Patch` / `bfp16ebs8` over INT8 weights, and exact speculative verification) with controlled numerical approximations (`INT8` / MSE-optimal `MXFP4` dense projections, direct `FP32 → FP8` Engram LUT, opt-in `FP8` KV cache, and automatic `WMMA BF16` QSA indexing above `65,536` tokens) validated against perplexity (`ΔNLL`/`KL`), needle retrieval, and HumanEval. On `Qwen4-35B-A3B v2`, the 40-layer `shared_expert` is preserved in BF16 on disk and runs in per-channel INT8 (`0 ULP` `Int8-6b-Patch` on GPU and `bfp16ebs8` on NPU) in **both** modes:
  - **Normal mode** keeps all dense trunk layers in INT8 with **100% full-layer zero-drain XDNA 2 NPU prefill** (**`4,568 tok/s`** Hot prefill and **`338.8 tok/s`** `4`-slot JSON on Native Linux; `3,300–3,873 tok/s` Cold / **`4,186 tok/s`** Hot prefill and **`299.5 tok/s`** `4`-slot JSON on Windows 11, both in `2 GB` UMA Unified Host Memory Mode at 93 W) and scores **`156 / 164` (`95.12%`)** on official HumanEval *(measured in `v2.10.0`)*.
  - **`--fast` mode** moves selected dense layers to MSE-optimal 4-bit MXFP4 (`18.54 GiB` shared GPU memory, **`4,553 tok/s`** Hot prefill and **`359.4 tok/s`** `4`-slot JSON on Native Linux; **`4,296 tok/s`** Hot prefill and **`329.9 tok/s`** `4`-slot JSON on Windows 11, at 93 W in `2 GB` UMA) and scores **`153 / 164` (`93.29%`)** on HumanEval *(measured in `v2.10.0`)*.
- **Muse Glimmer 1.5 (`30B` dense hybrid SWA/Global).** Runs Meta's 52-layer `[Local SWA-2048 × 3, Global NoPE × 1]` multimodal architecture (`6.50 KiB/token` FP8 global KV = `6.50 GiB` at full `1M` context plus a fixed `156 MiB` SWA ring), 50-layer `ViT-G/14` vision (`4,096` image tokens), official 5-layer `DFlash2 T = 16` drafter, and full-layer MemTile-resident `K = 3,072` XDNA 2 NPU prefill (`8` ERT dispatches/layer across `attn_gate`, `N = 16,384` `gate_up` and `down_proj`, plus `100%` `o_proj` offload in `--eco-mode`). `napkin pull muse-glimmer-1.5` downloads Meta's official quantization-aware-trained `INT4` checkpoint (`meta-models/Muse-Glimmer-1.5-30B-INT4`) and official `INT4` `DFlash2` assistant (`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`) directly as published (`18 GB` total on disk, zero conversion).
- **1M context & multi-model co-residency.** See [Slots, context and memory](docs/GUIDE.md#slots-context-and-memory) for `--kv-cache fp8`, `--kv-pool` up to `1,048,576` tokens, and serving multiple models simultaneously on 128 GB (`napkin serve qwen4-35b-a3b mistral-5-nano` or `napkin serve qwen4-35b-a3b muse-glimmer-1.5`).

## Use it

**From any OpenAI client**

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "Qwen4-35B-A3B", "messages": [{"role": "user", "content": "Hello!"}]}'
```

| Address | What it is |
| :--- | :--- |
| `/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/models` | OpenAI API |
| `/v1/messages`, `/v1/messages/count_tokens` | Anthropic API |
| `/chat` | Web chat, where you can also load another model |
| `/` | Dashboard with live speed, memory and history |

**From Claude Code**, on the local model:

```powershell
.\claude-wrapper.ps1 -Model Qwen4-35B-A3B -ContextTokens 131072      # Linux: ./claude-wrapper.sh --model ...
```

**From Lemonade Server**, as a native hybrid RDNA 3.5 GPU + XDNA 2 NPU backend ([details](docs/GUIDE.md#lemonade-server)):

```powershell
.\napkin lemonade install-user-models                                 # registers user.NAPKIN-* in Lemonade
.\napkin serve Qwen4-35B-A3B-NAPKIN --lemonade --port 8080            # managed subprocess mode (unloads resident on exit)
```

**Load a model without the questions**

```powershell
.\napkin resident --fast --model mistral-5-nano                       # the weights stay loaded in the background
.\napkin serve --model mistral-5-nano --slots 4 --context 131072      # Ctrl+C stops the server, not the weights
.\napkin resident --stop                                              # unloads the weights and frees GPU memory
```

In [eco mode](docs/GUIDE.md#eco-mode---eco-mode-and---apply-system-power) (requires your OS power plan or G-Helper cap already set to `<= 40 W`, or pass `--apply-system-power` to switch and restore automatically), the resident takes `--eco-mode` and `serve` follows it:

```powershell
.\napkin resident --fast --eco-mode --model qwen4-35b-a3b             # verifies <= 40 W (read-only) and shifts more work to the NPU
.\napkin serve --model qwen4-35b-a3b
```

**Import a fine-tune, a merge or a LoRA** of Qwen3.8-Flash-Next, Qwen4-35B-A3B or Mistral 5 Nano. The official model does not have to be downloaded:

```powershell
.\napkin import <owner>/<model> --dry-run                             # shows the plan and writes nothing
.\napkin import <owner>/<model>                                       # converts it; then choose it in napkin serve
```

It reads safetensors, GGUF, NVFP4, AWQ and MLX, from Hugging Face, ModelScope, Ollama or a folder. See
[Importing other versions](docs/GUIDE.md#importing-other-versions-of-the-models).

The API, the chat and the dashboard come from [`llm-http-server`](https://github.com/mavizao/llm-http-server), our HTTP server for
local engines. It listens on this machine only; [the guide](docs/GUIDE.md#network-access) shows how to open it to your network.

## How it works

| Part | What it does |
| :--- | :--- |
| **Resident** | A small process loads the weights once and keeps them in GPU memory. The engine can restart or change its slots without reading them from disk again. |
| **GPU** | Hand-tuned Wave32 RDNA 3.5 kernels (`gfx1150`, `gfx1151`, `gfx1152`) compiled ahead of time, in two native binaries per model with `0 B/lane` scratch spill. |
| **NPU** | Runs zero-drain layer pipelines across the whole prompt by default (forcing Linux `FCLK` to `2,000 MHz` with a visible warning only on older `PMFW < 10.100.8.0` / `AGESA <= 1.0.0.2` firmware and restoring on unload, and offloading even more work in `--eco-mode`), or stays completely powered down in `--no-npu` GPU-only mode (enabled automatically on affected Windows Strix Halo `AGESA <= 1.0.0.2`). |
| **Speculative decoding** | Prompt lookup, the model's own MTP layers and `DFlash2` block-diffusion drafters (`T = 8` with `Tree Verify M = 8` on the Qwen models; `T = 16` on Muse Glimmer 1.5) propose tokens. The target model checks each one, so the distribution of the loaded engine does not change. |
| **Prefix cache** | The state of earlier prompts stays in memory, and slots share it. A new turn, or a second request with the same start, continues from there. |
| **Memory** | The scales of the experts are compressed without loss, which frees 2.9 GiB on Qwen3.8-Flash-Next. |

## Documentation

| | |
| :--- | :--- |
| [Guide](docs/GUIDE.md) | Requirements, Linux, importing models, slots and memory, network, API details, Claude Code, Lemonade Server |
| [Benchmarks](BENCHMARKS.md) | Every speed, how it was measured, and the [history](benchmarks/HISTORY.md) of the earlier versions |
| [Changelog](CHANGELOG.md) | What changed in each version |
| [Architecture](ARCHITECTURE.md) | The parts of the engine and the precision of each layer |
| [Building](docs/BUILDING.md) | Compile the engine yourself and run the tests |
| [Contributing](CONTRIBUTING.md) | Bug reports, ideas and pull requests |

## License

[Apache-2.0](LICENSE). The model weights have the licenses of their authors. The Qwen DFlash2 drafters in the engine packages are the work of
other authors, also under Apache-2.0: [their sources](tools/README.md#3-auxiliary-trained-weights-dflash2).
