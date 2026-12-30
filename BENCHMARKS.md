# NAPKIN benchmarks

How fast NAPKIN reads a prompt and writes an answer on an AMD Ryzen AI Max+ 395, in **tokens per second**.
This page covers **`Qwen4-35B-A3B v2` in v2.10.0** (Windows 11 `93 W` symmetric `A-B-B-A` Normal vs `--fast` and official `HumanEval`), alongside the full three-model **v2.9.0** suites on native Linux (`93 W`), Windows 11 (`93 W` Cold, Hot and Follow-up) and
**`--eco-mode` (`< 40 W`) with live GPU/SoC temperatures and fan speed**, plus what changed from `v2.8.0`.
The earlier versions are in the [history](benchmarks/HISTORY.md).

- [Qwen4-35B-A3B v2 (Windows 11, 93 W A-B-B-A & HumanEval): Normal vs `--fast`](#qwen4-35b-a3b-v2-windows-11-93-w-a-b-b-a--humaneval-normal-vs---fast)
- [Speed of v2.9.0 (Native Linux, 93 W)](#speed-of-v290-native-linux-93-w)
- [Windows 11 (93 W): Cold, Hot, Follow-up (+100 tokens) and B=4](#windows-11-93-w-cold-hot-follow-up-100-tokens-and-b4)
- [Eco mode (`--eco-mode`, 36 W cap): Speed, Thermals & Acoustics](#eco-mode---eco-mode-36-w-cap-speed-thermals--acoustics)
- [What changed from v2.8.0](#what-changed-from-v280)
- [How the numbers were measured](#how-the-numbers-were-measured)

---

## Qwen4-35B-A3B v2 (Windows 11, 93 W A-B-B-A & HumanEval): Normal vs `--fast`

Measured on **Windows 11** (`93 W` SPL/sPPT/fPPT via `com_93w.sh`, Ryzen AI Max+ 395 128 GB / 64 GB UMA, ROCm 10.3, XRT `32.0.20102.4480`, **XDNA 2 NPU active on all 40 layers in both modes**) over the **`v2` checkpoint** (`shared_expert` preserved in BF16 on disk and run in per-channel `INT8` on GPU / lossless `bfp16ebs8` on NPU, direct `FP32 -> FP8` Engram LUT, `100% MXFP4 + Delta-E8M0` MTP, `Int8-6b-Patch` `0 ULP` in Normal and MSE-optimal `E8M0` in `--fast`).

Each throughput cell below is the median of two symmetric **4-leg `A-B-B-A`** runs (`A1 -> B1 -> B2 -> A2`, comparing the Frentes 1–4 `v2` baseline against the complete Frente 5 `δ = 0` engine, with `NAPKIN_PREAQUECER_TABELA_ENGRAM=0` so **Cold** and **Hot** Engram states are measured independently without background prefetch):

- **Prefill Cold:** Windows file cache purged before resident load (`cached_tokens = 0`, Engram read from NVMe).
- **Prefill Hot:** Engram pages warm in Windows standby RAM, **no KV prefix reuse** (`cached_tokens = 0`).
- **100% `δ = 0` greedy parity:** both Normal and `--fast` matched token-for-token (`SHA-256` identical) across intra-arm and inter-arm `T = 0` Prose, `T = 0` Code, and `M = 1 / logprobs` checks.

### Symmetric 4-Leg `A-B-B-A` Summary (`93 W`, Windows 11, `Qwen4-35B-A3B v2`)

| Metric (mean of Prose & Code unless noted) | Normal (`gdn_mxfp4=0`, 100% NPU INT8)<br>v2 Base → **v2 + Frente 5** | `--fast` (`gdn_mxfp4=3`, 100% NPU)<br>v2 Base → **v2 + Frente 5** |
| :--- | :---: | :---: |
| **Resident GPU weights (`VRAM`)** | 19.53 → **19.14 GiB** (`−2.00%` / `−400 MiB`) | 19.02 → **18.63 GiB** (`−2.05%` / `−400 MiB`) |
| **Pinned XRT NPU host RAM (`BO_XRT_E3`, 128 GB)** | **12.49 GiB** (`4.77 GiB` on 64 GB · `3.72 GiB` on 48 GB) | **12.49 GiB** (`−8.44 GiB` vs v2.9.0 `20.93 GiB`) |
| **Prefill Cold · 4,096 tokens** (`Prose / Code`) | 3,475 → **3,618 tok/s** (`+4.10%`; `3,490 / 3,745`) | 3,590 → **3,617 tok/s** (`+0.74%`; `3,530 / 3,703`) |
| **Prefill Cold · 8,192 tokens** (`Prose / Code`) | 3,771 → **3,906 tok/s** (`+3.57%`; `3,772 / 4,040`) | 3,883 → **3,917 tok/s** (`+0.86%`; `3,786 / 4,048`) |
| **Prefill Cold · 16,384 tokens** (`Prose / Code`) | 3,977 → **4,039 tok/s** (`+1.56%`; `4,024 / 4,054`) | 4,006 → **3,989 tok/s** (`−0.41%`; `3,962 / 4,016`) |
| **Prefill Cold · 32,768 tokens** (`Prose / Code`) | 3,906 → **4,025 tok/s** (`+3.04%`; `4,014 / 4,036`) | 3,981 → **3,992 tok/s** (`+0.27%`; `3,966 / 4,017`) |
| **Prefill Hot · 4,096 tokens** (`Prose / Code`) | 4,224 → **4,418 tok/s** (`+4.59%`; `4,449 / 4,386`) | 4,352 → **4,390 tok/s** (`+0.86%`; `4,424 / 4,356`) |
| **Prefill Hot · 8,192 tokens** (`Prose / Code`) | 4,478 → **4,577 tok/s** (`+2.20%`; **`4,583`** `/ 4,571`) | 4,499 → **4,550 tok/s** (`+1.14%`; **`4,560`** `/ 4,540`) |
| **Prefill Hot · 16,384 tokens** (`Prose / Code`) | 4,362 → **4,432 tok/s** (`+1.61%`; `4,440 / 4,425`) | 4,410 → **4,376 tok/s** (`−0.78%`; `4,346 / 4,405`) |
| **Prefill Hot · 32,768 tokens** (`Prose / Code`) | 4,140 → **4,213 tok/s** (`+1.75%`; `4,249 / 4,176`) | 4,252 → **4,199 tok/s** (`−1.23%`; `4,228 / 4,170`) |
| **Follow-up `+100` after `32k` (`client / engine TTFT`)** | `154.8 →` **`146.9 ms`** (`112.1 ms` engine) | **`144.2 ms`** (`111.5 ms` engine) |
| **`M = 1 / logprobs` (`top_logprobs=5`, `Prose / Code`)** | 41.86 → **58.68 tok/s** (**`+40.18%`**; `56.03 /` **`61.31`**) | 45.13 → **61.10 tok/s** (**`+35.39%`**; `58.51 /` **`63.69`**) |
| **`B = 1` Decode `T = 0` (`Prose / Code`)** | **119.91 / 172.79 tok/s** (`146.34` mean) | **126.44 / 173.57 tok/s** (`150.00` mean) |
| **`B = 1` Decode `T = 0.7, top_p = 0.95` (`Prose / Code`)** | **96.66 / 140.17 tok/s** (`118.41` mean) | **111.25 / 151.01 tok/s** (`131.13` mean) |
| **`B = 4` Concurrent (`2 Prose + 2 Code`, total)** | **205.72 tok/s** (`215.66` peak leg) | **225.80 tok/s** (`236.34` peak leg) |

### Official `HumanEval` Accuracy (`164` Problems, `temperature = 0`, Clean Resident)

| Configuration (`Qwen4-35B-A3B`, `max_tokens = 2048`, thinking off) | Passed / 164 | Pass@1 (`%`) | Aggregate `4`-Slot Throughput |
| :--- | :---: | :---: | :---: |
| `v2.9.0 --fast` (`shared_expert` MXFP4, double-rounded Engram LUT, max-abs E8M0) | `151 / 164` | `92.07%` | — |
| **`v2 + Frente 5 --fast`** (`shared_expert` INT8 + direct `FP32->FP8` Engram + MSE `E8M0`) | **`153 / 164`** (`+2`) | **`93.29%`** | **`308.3 tok/s`** (`130.7 s`, `0` truncated) |
| `v2.9.0 Normal` (`shared_expert` MXFP4, double-rounded Engram LUT) | `154 / 164` | `93.90%` | — |
| **`v2 + Frente 5 Normal`** (`shared_expert` INT8 + direct `FP32->FP8` Engram + `Int8-6b-Patch` `0 ULP`) | **`156 / 164`** (`+2`) | **`95.12%`** | **`294.5 tok/s`** (`140.5 s`, `0` truncated) |

---

## Speed of v2.9.0 (Native Linux, 93 W)

The three models answer the same prompts on **native Linux** (Ubuntu 24.04.5, kernel 7.4, ROCm 10.3.0, `amdxdna` firmware `1.1.2.65`),
with `--fast`, `temperature 0`, thinking off, NPU active on all three engines, warm Engram cache, and the power limit at 93 W,
measured end-to-end by the client through the HTTP server.

<p align="center">
  <img src="assets/charts/00_tok_s.png" alt="Three panels in tokens per second: reading the prompt by its size, writing with one request, and writing with four requests at the same time, by kind of answer" width="100%">
</p>

### Reading the prompt (prefill)

<!-- speed:reading -->
| Size of the prompt | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano |
| :--- | ---: | ---: | ---: |
| 4k tokens | 2,004 | 4,505 | 3,107 |
| 8k tokens | 2,168 | 4,596 | 3,043 |
| 32k tokens | 2,094 | 4,333 | 2,934 |
| 64k tokens | 2,036 | 4,125 | 2,855 |
| 128k tokens | 1,932 | 3,821 | 2,592 |
| 256k tokens | 1,777 | 3,392 | 2,218 |
<!-- /speed -->

With a cold USB SSD file cache on the first pass, the Qwen models read Engram rows from disk (`3,142 / 3,304 / 4,024 tok/s` at `4k / 8k / 32k` on Qwen4-35B-A3B, and `1,628 / 1,793 / 2,107 tok/s` on Qwen3.8-Flash-Next); from `64k` up the numbers converge (`4,097 / 3,835 / 3,395 tok/s` on Qwen4). Mistral 5 Nano has no Engram table.

### Writing the answer, one request (decode)

<!-- speed:writing -->
| Kind of answer, after a short prompt | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano |
| :--- | ---: | ---: | ---: |
| JSON | 111.4 | 188.7 | 137.1 |
| Code | 77.9 | 182.7 | 106.2 |
| Math | 76.0 | 174.0 | 107.4 |
| Prose | 51.8 | 92.7 | 87.1 |
<!-- /speed -->

The speed depends on the text. JSON and code repeat patterns, so more of the drafted tokens are right and each step writes more of them.

After a long prompt, the model continues the text of the prompt, which is scientific prose:

<!-- speed:long -->
| Prose answer, after a prompt of | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano |
| :--- | ---: | ---: | ---: |
| 4k tokens | 53.1 | 126.1 | 101.0 |
| 8k tokens | 53.6 | 121.6 | 88.9 |
| 32k tokens | 47.4 | 109.2 | 89.5 |
| 64k tokens | 47.2 | 96.0 | 96.2 |
| 128k tokens | 46.9 | 98.1 | 82.5 |
| 256k tokens | 45.8 | 88.6 | 78.2 |
<!-- /speed -->

### Writing, four requests at the same time

The tokens of the four answers added, divided by the time from the first request to the last token. Reading the four prompts is included.
Divide by four for the speed that each request sees.

<!-- speed:four -->
| Four requests at the same time, the four added | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano |
| :--- | ---: | ---: | ---: |
| One of each: JSON, code, math and prose (total) | 103.3 | 222.4 | 152.2 |
| Average per request (total / 4) | 25.8 | 55.6 | 38.0 |
<!-- /speed -->

---

## Windows 11 (93 W): Cold, Hot, Follow-up (+100 tokens) and B=4

Measured on **Windows 11** (`93 W` SPL/sPPT/fPPT, `--fast`, `temperature 0`, thinking off, through the HTTP server) across `4,096`, `8,192`, `16,384` and `32,768` tokens in **English prose** and **Code**:

- **Cold:** Windows file cache purged before loading weights (`cached_tokens = 0`).
- **Hot:** Engram pages warm in RAM, **no KV prefix reuse** (`cached_tokens = 0`).
- **Follow-up (+100 tokens):** second turn of a real conversation adding 100 user tokens and reusing the full `4k / 8k / 16k / 32k` Radix KV prefix, reported as client **time to first token (TTFT in ms)**.

### Prefill (Cold / Hot) & Follow-up TTFT (`+100` tokens)

| Prompt size & domain | Qwen3.8-Flash-Next<br>Cold / Hot (`tok/s`) · Follow-up | Qwen4-35B-A3B<br>Cold / Hot (`tok/s`) · Follow-up | Mistral 5 Nano<br>Cold / Hot (`tok/s`) · Follow-up |
| :--- | :---: | :---: | :---: |
| **4,096 · English prose** | 1,877 / **2,090** · `238 ms` | 3,598 / **4,454** · `109 ms` | 2,949 / **2,900** · `196 ms` |
| **4,096 · Code** | 1,912 / **2,007** · `267 ms` | 3,878 / **4,311** · `123 ms` | 2,827 / **2,801** · `199 ms` |
| **8,192 · English prose** | 2,008 / **2,243** · `267 ms` | 3,896 / **4,583** · `111 ms` | 2,834 / **2,852** · `182 ms` |
| **8,192 · Code** | 2,030 / **2,221** · `244 ms` | 4,065 / **4,540** · `137 ms` | 2,744 / **2,781** · `186 ms` |
| **16,384 · English prose** | 2,097 / **2,187** · `270 ms` | 4,114 / **4,429** · `135 ms` | 2,847 / **2,858** · `194 ms` |
| **16,384 · Code** | 2,093 / **2,193** · `261 ms` | 4,198 / **4,481** · `148 ms` | 2,740 / **2,755** · `200 ms` |
| **32,768 · English prose** | 2,085 / **2,122** · `270 ms` | 4,075 / **4,282** · `118 ms` | 2,770 / **2,755** · `212 ms` |
| **32,768 · Code** | 2,067 / **2,102** · `275 ms` | 4,166 / **4,266** · `145 ms` | 2,669 / **2,670** · `235 ms` |

### Short decode (`B=1`) & Four concurrent requests (`B=4`, `4 × 65,536` default KV)

| Workload (`tok/s`) | Qwen3.8-Flash-Next (`4×65k` BF16) | Qwen4-35B-A3B (`4×65k` BF16) | Mistral 5 Nano (`4×65k` FP8) |
| :--- | ---: | ---: | ---: |
| **B=1 · English prose** | 58.5 | **123.1** | 92.2 |
| **B=1 · Code** | 79.1 | **176.6** | 109.8 |
| **B=4 · Four prose answers (total / per slot)** | 106.2 (`26.6`) | **229.2** (`57.3`) | 155.7 (`38.9`) |
| **B=4 · Four code answers (total / per slot)** | 129.0 (`32.2`) | **314.1** (`78.5`) | 156.1 (`39.0`) |
| **B=4 · Mixed 2 prose + 2 code (total / per slot)** | 109.7 (`27.4`) | **259.0** (`64.8`) | 153.5 (`38.4`) |

---

## Eco mode (`--eco-mode`, 36 W cap): Speed, Thermals & Acoustics

On Windows 11 with G-Helper, `--eco-mode` caps package power under 40 W (**36 W** SPL/sPPT/fPPT, **35.0 W** sustained median — **−62% power** vs 93 W) while shifting extra MoE and dense projections onto the **~0.5 W XDNA 2 NPU** across all three engines. On native Linux it only shifts the work, with no power cap ([requirements](docs/GUIDE.md#eco-mode---eco-mode)). Measured on Windows 11 with live ADL2 PMLog and `xrt-smi` telemetry during sustained 16k and 32k prefill:

### Thermals, Power & Acoustics (`93 W` vs `--eco-mode 36 W`)

| Metric (median, 16k / 32k sustained) | Qwen3.8-Flash-Next<br>93 W → **Eco 36 W** | Qwen4-35B-A3B<br>93 W → **Eco 36 W** | Mistral 5 Nano<br>93 W → **Eco 36 W** |
| :--- | :---: | :---: | :---: |
| **APU package power** | 92.0 W → **35.0 W** (−62%) | 92.0 W → **35.0 W** (−62%) | 92.0 W → **35.0 W** (−62%) |
| **NPU power (active prefill)** | 1.17 W → **0.49 W** | 1.11 W → **0.62 W** | 1.11 W → **0.44 W** |
| **GPU temperature (16k / 32k)** | 88 / 89 °C → **58 / 59 °C** (**−30 °C**) | 83 / 86 °C → **56 / 57 °C** (**−27 to −29 °C**) | 85 / 89 °C → **57 / 58 °C** (**−28 to −31 °C**) |
| **SoC temperature (16k)** | 77 °C → **55 °C** (−22 °C) | 71 °C → **53 °C** (−18 °C) | 73 °C → **54 °C** (−19 °C) |
| **Fan speed (16k / 32k)** | 2,975 → **2,142 / 2,045 RPM** | 2,975 → **2,163 / 2,052 RPM** | 2,975 → **2,361 / 2,227 RPM** |

### Throughput in `--eco-mode` (`36 W` cap, Windows 11, HTTP server)

| Workload | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano |
| :--- | :---: | :---: | :---: |
| **4,096 · Hot prefill (Prose / Code)** | 1,115 / 1,065 tok/s | 2,031 / 2,013 tok/s | **1,443** / 1,388 tok/s |
| **8,192 · Hot prefill (Prose / Code)** | 1,105 / 1,104 tok/s | **2,418 / 2,429 tok/s** | 1,413 / 1,357 tok/s |
| **16,384 · Hot prefill (Prose / Code)** | 1,094 / 1,098 tok/s | 2,326 / 2,375 tok/s | 1,349 / 1,315 tok/s |
| **32,768 · Hot prefill (Prose / Code)** | 1,048 / 1,060 tok/s | 2,224 / 2,234 tok/s | 1,227 / 1,271 tok/s |
| **Follow-up `+100` TTFT (4k–32k)** | `387–453 ms` | **`176–221 ms`** | `329–364 ms` |
| **B=1 Decode (Prose / Code)** | 41.5 / 54.8 tok/s | **87.9 / 130.2 tok/s** | 62.8 / 71.4 tok/s |

At **38% of the power**, Qwen4-35B-A3B still sustains **2,429 tok/s** prefill (**69 tok/s per watt**), **130 tok/s** code decode, and **56–57 °C** GPU temperature.

---

## What changed from v2.8.0

Comparison against the published **v2.8.0** HTTP `93 W` baseline ([benchmark history](benchmarks/HISTORY.md#v280-the-three-models-at-93-w)), in **tokens per second**. The two sides of the prefill rows ran like this:

| | v2.8.0 | v2.9.0 |
| :--- | :--- | :--- |
| **System** | Windows 11 | Windows 11 and native Linux |
| **NPU** | Not used (`--fast --no-npu`) | Active |
| **Engram table (Qwen models)** | Cold: out of the Windows file cache before the model loads | Cold in the `4k`, `8k` and `32k` rows; warm in the `256k` row |
| **Runs, `4k` to `32k`** | Median of three prompts | One run on Windows, median of three on Linux |

A warm Engram cache alone makes the prefill of the Qwen models faster, so the warm numbers of the sections above have no gain against v2.8.0. On Linux the cold rows read the Engram table from a USB SSD, and a cold run depends on the disk and the system, so they have no gain either. At `256k` the state of the cache hardly matters: Qwen4-35B-A3B reads `3,392` warm and `3,395` cold. Mistral 5 Nano has no Engram table.

**Qwen3.8-Flash-Next**

| Metric | v2.8.0 (Win 93 W) | v2.9.0 (Win 93 W) | v2.9.0 (Linux 93 W) | Gain vs v2.8.0 |
| :--- | ---: | ---: | ---: | :---: |
| Reading, 4k prompt, cold Engram | 1,682 | **1,877** | 1,628 | +12% Win |
| Reading, 8k prompt, cold Engram | 1,726 | **2,008** | 1,793 | +16% Win |
| Reading, 32k prompt, cold Engram | 1,749 | **2,085** | 2,107 | +19% Win |
| Reading, 256k prompt | 1,524 | — | **1,777** | +17% Linux |
| Decode, prose (`B=1`) | 50.9 | **58.5** | 51.8 | +15% Win / +2% Linux |
| Decode, code (`B=1`) | 75.7 | **79.1** | **77.9** | +4% Win / +3% Linux |
| Four requests together, mixed | 103.1 | **109.7** | 103.3 | +6% Win / same Linux |

**Qwen4-35B-A3B**

| Metric | v2.8.0 (Win 93 W) | v2.9.0 (Win 93 W) | v2.9.0 (Linux 93 W) | Gain vs v2.8.0 |
| :--- | ---: | ---: | ---: | :---: |
| Reading, 4k prompt, cold Engram | 3,417 | **3,598** | 3,142 | +5% Win |
| Reading, 8k prompt, cold Engram | 3,500 | **3,896** | 3,304 | +11% Win |
| Reading, 32k prompt, cold Engram | 3,507 | **4,075** | 4,024 | +16% Win |
| Reading, 256k prompt | 2,986 | — | **3,392** | +14% Linux |
| Decode, prose (`B=1`) | 108.7 | **123.1** | 92.7 | +13% Win |
| Decode, code (`B=1`) | 183.4 | 176.6 | 182.7 | −4% Win / same Linux |
| Four requests together, mixed | 231.1 | **259.0** | 222.4 | +12% Win |

**Mistral 5 Nano**

| Metric | v2.8.0 (Win 93 W) | v2.9.0 (Win 93 W) | v2.9.0 (Linux 93 W) | Gain vs v2.8.0 |
| :--- | ---: | ---: | ---: | :---: |
| Reading, 4k prompt | 2,462 | **2,900** | **3,107** | +18% Win / +26% Linux |
| Reading, 8k prompt | 2,414 | **2,852** | **3,043** | +18% Win / +26% Linux |
| Reading, 32k prompt | 2,363 | **2,755** | **2,934** | +17% Win / +24% Linux |
| Reading, 256k prompt | 1,907 | — | **2,218** | +16% Linux |
| Decode, prose (`B=1`) | 87.5 | **92.2** | 87.1 | +5% Win / same Linux |
| Decode, code (`B=1`) | 105.7 | **109.8** | 106.2 | +4% Win / same Linux |
| Four requests together, mixed | 150.7 | **153.5** | **152.2** | +2% Win / +1% Linux |

- **Where the gain comes from:**
  - **All three models now run full-layer zero-drain XDNA 2 NPU pipelines during prefill.** In v2.8.0 the NPU only covered part of layer 0 on Qwen and was unused on Mistral, and the baseline above ran with `--no-npu`. In v2.9.0, Qwen4-35B-A3B and Qwen3.8-Flash-Next offload dense input projections, shared experts and QSA-window routed MoE batches across every layer; Mistral 5 Nano runs a Wave-576 lock-free quantizer and zero-drain NPU pipeline covering GDP, dense FFN, shared experts and 75% of DSA `wq` (100% in `--eco-mode`).
  - **Flash-Next host memory optimization (`−7.07 GiB`):** sizing the shared/routed rings to the exact working window and allocating routed-MoE NPU pools only on QSA-active layers cut `BO_XRT_E3` from `19.12` to `12.05 GiB`, unlocking native `4 × 65,536` BF16 concurrent serving.
  - **Low-latency HTTP serving:** `TCP_NODELAY` + SSE flush in `llm-http-server`, persistent Engram prewarm pool, and fast Tekken/vision paths trimmed client-side TTFT overhead.
  - **Native Linux NPU support:** `amdxdna` userptr shared buffers (`xrt_linux.h`), firmware `1.1.2.65` support, and automatic VRAM→RAM overflow (`memoria_transbordo_linux.h`) bring full NPU prefill to native Linux.
- **Output parity notes:**
  - **Qwen4-35B-A3B** with `--fast` writes different text than v2.8.0 because additional dense projections moved from INT8 to MXFP4 ([layer layout](ARCHITECTURE.md#3-weight-precision-layout-normal-vs---fast)); Normal mode keeps those layers in INT8. Official `164`-problem HumanEval accuracy for both modes in `v2.10.0` (`v2`) is reported in the [first section above](#official-humaneval-accuracy-164-problems-temperature--0-clean-resident).
  - Note that the Windows `v2.9.0` `B=1`/`B=4` battery uses English prose and Code prompts only, while the `v2.8.0` and Linux `v2.9.0` suites include JSON, Code, Math and Prose.

---

## How the numbers were measured

| | Native Linux (`results_v2.9.0_linux.json`) | Windows 11 (`results_v2.9.0_93w.json`) |
| :--- | :--- | :--- |
| **Machine** | Ryzen AI Max+ 395, 128 GB (64 GB UMA), 93 W, turbo & SMT off | Ryzen AI Max+ 395, 128 GB (64 GB UMA), 93 W & 36 W (`--eco-mode`) |
| **OS & Stack** | Ubuntu 24.04.5, kernel 7.4, ROCm 10.3.0, `amdxdna` fw `1.1.2.65` | Windows 11, Adrenalin, ROCm 10.3, XRT `32.0.20102.4480` |
| **Mode** | `--fast`, `temperature 0`, thinking off, NPU active | `--fast`, `temperature 0`, thinking off, NPU active (`+ --eco-mode`) |
| **Where** | End-to-end on the HTTP client through `llm-http-server` | End-to-end on the HTTP client through `llm-http-server` |
| **Slots** | `1 × 262,144` (`1 × 65,536` for Flash-Next 4k–32k); `4 × 65,536` for `B=4` | `1 × 262,144` (Qwen4/Mistral), `1 × 65,536` (Flash-Next); `4 × 65,536` default KV for `B=4` |
| **Reading** | Prompt tokens / client TTFT, `cached_tokens = 0`, median of 3 (1 at 64k–256k) | Cold (cache purged), Hot (warm pages, `cached_tokens = 0`) and Follow-up (`+100` tokens with full Radix prefix reuse) |
| **Writing** | `(output_tokens - 1) / decode_time`, up to 256 output tokens | `(output_tokens - 1) / decode_time`, up to 256 output tokens, median of 3 |
| **Raw data** | [benchmarks/results_v2.9.0_linux.json](benchmarks/results_v2.9.0_linux.json) | [benchmarks/results_v2.9.0_93w.json](benchmarks/results_v2.9.0_93w.json) |
