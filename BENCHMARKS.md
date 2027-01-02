# NAPKIN benchmarks

How fast NAPKIN reads a prompt and writes an answer on an AMD Ryzen AI Max+ 395 (`128 GB` LPDDR5X), in **tokens per second**.
This page covers **v3.0.0** across all **four engines** (`Qwen3.8-Flash-Next`, `Qwen4-35B-A3B v2`, `Mistral 5 Nano`, and `Muse Glimmer 1.5 30B`) in **Unified Host Memory Mode (`UMA = 2 GB` + `90%` shared pool)** — separated into dedicated **Native Linux** and **Windows 11** sections at **`93 W`** (both **`--fast`** and **`Normal`** modes) and **`--eco-mode` (`<= 40 W` / `36 W`)**, alongside the official `0`-shot `164`-problem `HumanEval` accuracy reference for `Qwen4-35B-A3B v2` (measured in `v2.10.0`).
**Release reference:** [Linux Fast](benchmarks/results/linux/results_v3.0.0_linux_93w.json) · [Linux Normal](benchmarks/results/linux/results_v3.0.0_linux_normal_93w.json) · [Linux Eco](benchmarks/results/linux/results_v3.0.0_linux_eco36w.json) · [Windows, both modes](benchmarks/results/windows/results_v3.0.0_win_93w.json).

[Windows follow-up campaign (incomplete)](benchmarks/results/windows/supplemental-93w/README.md) · [Quality and retrieval](docs/QUALITY.md) · [Earlier releases](benchmarks/history/HISTORY.md) · [Reproduction and data policy](benchmarks/README.md).

The tables below retain the published numbers. The release measured models separately, not while two models were generating together. Long-prompt prefill excludes prefix reuse; this does not mean every short decode request started with an empty cache. Code prompts differ by platform. Do not interpret the tables as an OS speedup experiment.

See the [runner instructions](benchmarks/README.md#running-the-suite) before measuring. The published tables used platform-specific protocols, not a single invocation of the unified runner.

- [Native Linux — Speed of v3.0.0 (`93 W`, `2 GB` UMA + `90%` `amdgpu` `GTT`)](#native-linux--speed-of-v300-93-w-2-gb-uma--90-amdgpu-gtt)
- [Native Linux — `Normal` vs `--fast` (`93 W`, All Four Engines)](#native-linux--normal-vs---fast-93-w-all-four-engines)
- [Windows 11 — Speed of v3.0.0 (`93 W`, `2 GB` UMA + `90%` WDDM `Segment 3`)](#windows-11--speed-of-v300-93-w-2-gb-uma--90-wddm-segment-3)
- [Windows 11 — `Normal` vs `--fast` (`93 W`, All Four Engines)](#windows-11--normal-vs---fast-93-w-all-four-engines)
- [Official `HumanEval` Accuracy (`Qwen4-35B-A3B v2`)](#official-humaneval-accuracy-qwen4-35b-a3b-v2)
- [Eco mode (`--eco-mode`, `<= 40 W` / `--apply-system-power`): Native Linux `36 W` Speed & Thermals](#eco-mode---eco-mode--40-w----apply-system-power-native-linux-36-w-speed--thermals)
- [How the numbers were measured](#how-the-numbers-were-measured)

---

## Native Linux — Speed of v3.0.0 (`93 W`, `2 GB` UMA + `90%` `amdgpu` `GTT`)

All four models answer the same prompts on **Native Linux** (`Ubuntu 24.04.5 LTS`, kernel `7.4`, ROCm `10.3`, `amdxdna` firmware `1.1.2.65`, Data Fabric `FCLK = 2,000 MHz`, `93 W` PPT) in **Unified Host Memory Mode** (`UMA = 2 GB` + `90%` `amdgpu` `GTT` pool), with `--fast`, `temperature 0`, thinking off (`low` on `Muse Glimmer 1.5`), XDNA 2 NPU active on all four engines, and warm Engram cache, measured end-to-end through the HTTP server (`benchmarks/results/linux/results_v3.0.0_linux_93w.json`, median of 3 rounds):

<p align="center">
  <img src="assets/charts/performance/00_tok_s.png" alt="Three panels in tokens per second on Native Linux at 93 W: reading the prompt by its size, writing with one request, and writing with four requests at the same time, by kind of answer" width="100%">
</p>

### Reading the prompt on Native Linux (`--fast`, `93 W`, prefill)

<!-- speed:reading -->
| Size of the prompt | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano | Muse Glimmer 1.5 |
| :--- | ---: | ---: | ---: | ---: |
| 4k tokens | 1,989 | 4,478 | 2,718 | 746 |
| 8k tokens | 2,212 | 4,553 | 2,703 | 748 |
| 32k tokens | 1,972 | 4,371 | 2,635 | 686 |
<!-- /speed -->

### Writing the answer on Native Linux, one request (`--fast`, `93 W`, decode)

<!-- speed:writing -->
| Kind of answer, after a short prompt | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano | Muse Glimmer 1.5 |
| :--- | ---: | ---: | ---: | ---: |
| JSON | 116.6 | 180.1 | 137.1 | 105.3 |
| Code | 87.0 | 171.7 | 106.5 | 45.5 |
| Math | 89.4 | 163.2 | 104.2 | 57.5 |
| Prose | 55.2 | 103.0 | 87.1 | 22.0 |
<!-- /speed -->

After a long prompt on Native Linux, the model continues the scientific prose excerpt:

<!-- speed:long -->
| Prose answer, after a prompt of | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano | Muse Glimmer 1.5 |
| :--- | ---: | ---: | ---: | ---: |
| 4k tokens | 59.6 | 119.5 | 106.2 | 21.8 |
| 8k tokens | 57.6 | 105.5 | 93.4 | 22.4 |
| 32k tokens | 57.1 | 115.4 | 83.6 | 17.1 |
<!-- /speed -->

### Writing on Native Linux, four requests at the same time (`--fast`, `93 W`)

The tokens of the four answers added, divided by the wall-clock time from the first request to the last token (`4 × 65,536` configured context):

<!-- speed:four -->
| Four requests at the same time, the four added | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano | Muse Glimmer 1.5 |
| :--- | ---: | ---: | ---: | ---: |
| Four JSON answers | 182.6 | 359.4 | 168.2 | 92.1 |
| Four code answers | 140.3 | 314.6 | 165.9 | 42.3 |
| Four math answers | 145.9 | 333.1 | 165.4 | 49.0 |
| Four prose answers | 103.3 | 216.3 | 159.1 | 20.9 |
| One of each: JSON, code, math and prose | 106.9 | 240.6 | 151.3 | 41.6 |
<!-- /speed -->

---

## Native Linux — `Normal` vs `--fast` (`93 W`, All Four Engines)

End-to-end HTTP comparison of **`Normal`** (`benchmarks/results/linux/results_v3.0.0_linux_normal_93w.json`) vs **`--fast`** (`benchmarks/results/linux/results_v3.0.0_linux_93w.json`) on **Native Linux** (`UMA = 2 GB` + `90%` `amdgpu` `GTT`, `FCLK = 2,000 MHz`, median of 3 rounds, `tok/s` unless noted, with live `2 Hz` SoC power and temperature telemetry):

| Workload (`Normal` / **`--fast`**) | Qwen3.8-Flash-Next<br>Normal / **`--fast`** | Qwen4-35B-A3B (`v2`)<br>Normal / **`--fast`** | Mistral 5 Nano<br>Normal / **`--fast`** | Muse Glimmer 1.5 (`QAT INT4`)<br>Normal / **`--fast`** |
| :--- | :---: | :---: | :---: | :---: |
| **Prefill Hot · 4,096 tokens** | **`2,064.0`** / `1,988.9` | `4,468.0` / **`4,478.4`** | `2,675.0` / **`2,717.9`** | **`746.7`** / `746.2` |
| **Prefill Hot · 8,192 tokens** | **`2,258.9`** / `2,212.3` | **`4,568.2`** / `4,552.7` | `2,658.1` / **`2,703.0`** | `747.7` / **`748.4`** |
| **Prefill Hot · 32,768 tokens** | **`2,204.7`** / `1,972.3` | `4,365.1` / **`4,371.4`** | `2,614.6` / **`2,635.2`** | `685.4` / **`685.7`** |
| **Decode after 4k / 8k / 32k** | **`60.0`** `/ 48.6 / 45.7` · `59.6 /` **`57.6 / 57.1`** | `109.9 /` **`107.4`** `/ 98.6` · **`119.5`** `/ 105.5 /` **`115.4`** | `82.4 / 62.4 / 62.7` · **`106.2 / 93.4 / 83.6`** | `21.8 / 22.4 / 17.1` · `21.8 / 22.4 / 17.1` |
| **`B = 1` Decode · JSON (`up to 256` tok)** | `105.9` / **`116.6`** | `169.5` / **`180.1`** | `107.8` / **`137.1`** | `105.0` / **`105.3`** |
| **`B = 1` Decode · Code (`up to 256` tok)** | `73.8` / **`87.0`** | `156.6` / **`171.7`** | `83.7` / **`106.5`** | `45.4` / **`45.5`** |
| **`B = 1` Decode · Math (`up to 256` tok)** | `68.4` / **`89.4`** | `149.5` / **`163.2`** | `84.9` / **`104.2`** | `57.4` / **`57.5`** |
| **`B = 1` Decode · Prose (`up to 256` tok)** | `39.8` / **`55.2`** | `94.6` / **`103.0`** | `64.3` / **`87.1`** | `21.9` / **`22.0`** |
| **`B = 4` Concurrent · Mixed (`total`)** | `94.0` / **`106.9`** | `227.2` / **`240.6`** | `126.0` / **`151.3`** | `41.5` / **`41.6`** |
| **`B = 4` Concurrent · 4 × JSON (`total`)** | `153.4` / **`182.6`** | `338.8` / **`359.4`** | `134.8` / **`168.2`** | `92.0` / **`92.1`** |
| **`B = 4` Concurrent · 4 × Code (`total`)** | `123.4` / **`140.3`** | `304.1` / **`314.6`** | `129.8` / **`165.9`** | `42.3` / `42.3` |
| **`B = 4` Concurrent · 4 × Math (`total`)** | `123.0` / **`145.9`** | `310.1` / **`333.1`** | `130.7` / **`165.4`** | `49.0` / `49.0` |
| **`B = 4` Concurrent · 4 × Prose (`total`)** | `86.1` / **`103.3`** | `199.4` / **`216.3`** | `129.5` / **`159.1`** | `20.8` / **`20.9`** |
| **Measured SoC power (long / `B = 4`)** | `91 W / 90 W` · `86 W / 90 W` | `91 W / 92 W` · `91 W / 92 W` | `89 W / 93 W` · `88 W / 93 W` | `92 W / 91 W` · `92 W / 92 W` |
| **Peak SoC temperature (`°C`)** | `94 °C` / `96 °C` | `91 °C` / `90 °C` | `95 °C` / `94 °C` | `98 °C` / `98 °C` |

*(Note: on `Qwen3.8-Flash-Next --fast` at 93 W, the long-prompt sweep ran before manual full-speed fan override and averaged `86 W` SoC power due to thermal ramp at `96 °C`, whereas `Normal` ran with full fan speed at `91 W` sustained.)*

---

## Windows 11 — Speed of v3.0.0 (`93 W`, `2 GB` UMA + `90%` WDDM `Segment 3`)

All four models answer the same prompts on **Windows 11** (`93 W` SPL/sPPT/fPPT via `com_93w.sh`, ROCm `10.3`, XRT `32.0.20102.4480`, `PROCTHROTTLEMIN = 5%`) in **Unified Host Memory Mode** (`UMA = 2 GB` dedicated `Segment 0` + `90%` WDDM `Segment 3` shared pool, leaving `~105–108 GiB` of host RAM free when idle), measured end-to-end through the HTTP server in a single pass per point (`benchmarks/results/windows/results_v3.0.0_win_93w.json`):

### Published Windows results

![Windows 11 release: warm prefill, single-request decode and aggregate four-request throughput](assets/charts/performance/00_tok_s_win.png)

**One measurement per point, collected in stages.** The Windows archive retained the original long prompts and follow-ups. For both Qwens, the Java single-request, four-way Java and mixed results were remeasured. For Nano and Glimmer, short decode, four-way workloads, startup and memory were refreshed. This is not one uninterrupted run of the current suite. See the [separate follow-up](benchmarks/results/windows/supplemental-93w/README.md) for the subsequent campaign.

### Reading the prompt on Windows 11 (`--fast`, `93 W`, prefill)

<!-- speed_win:reading -->
| Size of the prompt | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano | Muse Glimmer 1.5 |
| :--- | ---: | ---: | ---: | ---: |
| 4k tokens | 1,748 | 4,022 | 2,455 | 746 |
| 8k tokens | 1,884 | 4,296 | 2,516 | 740 |
| 16k tokens | 1,874 | 4,247 | 2,469 | 715 |
| 32k tokens | 1,856 | 4,099 | 2,438 | 666 |
<!-- /speed_win -->

The Windows archive calls the first pass `Cold`. Its preparation opened and closed files with `FILE_FLAG_NO_BUFFERING`. This bypasses buffering for that handle, **not** a verified eviction of resident pages. `cached_tokens = 0` excludes KV prefix reuse only. The actual Engram page residency and physical disk traffic were not measured. The two Qwen models recorded the following first-pass rates (`3,200 / 3,694 / 3,890 / 3,902 tok/s` at `4k / 8k / 16k / 32k` on `Qwen4-35B-A3B --fast`, and `1,635 / 1,784 / 1,823 / 1,821 tok/s` on `Qwen3.8-Flash-Next --fast`). `Mistral 5 Nano` and `Muse Glimmer 1.5` have no disk Engram table.

### Writing the answer on Windows 11, one request (`--fast`, `93 W`, decode)

<!-- speed_win:writing -->
| Kind of answer, after a short prompt | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano | Muse Glimmer 1.5 |
| :--- | ---: | ---: | ---: | ---: |
| JSON | 113.5 | 168.5 | 119.2 | 108.8 |
| Pure code | 104.9 | 173.7 | 122.8 | 59.6 |
| Math | 84.4 | 152.0 | 93.2 | 53.2 |
| Prose | 51.5 | 88.0 | 74.7 | 21.6 |
<!-- /speed_win -->

Warm-pass continuation captured right after each prefill on Windows 11 (`32` output tokens after `4k / 8k / 16k`, `192` output tokens after `32k`, vs `256` output tokens and 3-round median on Native Linux; on `Muse Glimmer 1.5`, mandatory `low` reasoning occupies the `32`-token window before prose begins, so only the `192`-token `32k` point emits prose):

<!-- speed_win:long -->
| Prose answer, after a prompt of | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano | Muse Glimmer 1.5 |
| :--- | ---: | ---: | ---: | ---: |
| 4k tokens (32-tok sample) | 43.0 | 90.7 | 98.4 | — |
| 8k tokens (32-tok sample) | 48.1 | 121.6 | 72.9 | — |
| 16k tokens (32-tok sample) | 48.9 | 72.0 | 81.0 | — |
| 32k tokens (192-tok sample) | 50.4 | 91.2 | 146.7 | 14.4 |
<!-- /speed_win -->

### Writing on Windows 11, four requests at the same time (`--fast`, `93 W`)

<!-- speed_win:four -->
| Four requests at the same time, the four added | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano | Muse Glimmer 1.5 |
| :--- | ---: | ---: | ---: | ---: |
| Four JSON answers | 170.1 | 329.9 | 221.5 | 176.7 |
| Four pure code answers | 193.9 | 375.4 | 221.2 | 124.6 |
| Four math answers | 135.3 | 302.6 | 169.8 | 109.7 |
| Four prose answers | 97.8 | 194.6 | 151.0 | 62.0 |
| One of each: JSON, pure code, math and prose | 110.3 | 212.4 | 139.0 | 61.8 |
<!-- /speed_win -->

---

## Windows 11 — `Normal` vs `--fast` (`93 W`, All Four Engines)

Complete end-to-end HTTP comparison of **`Normal`** vs **`--fast`** measured on **Windows 11** (`benchmarks/results/windows/results_v3.0.0_win_93w.json`, `UMA = 2 GB` + `90%` WDDM `Segment 3`, `HwSchMode = 1` HAGS disabled, `93 W` SPL/sPPT/fPPT, `NAPKIN_PREAQUECER_TABELA_ENGRAM=0` to disable background Engram warmup, `cached_tokens = 0` on all Cold/Hot prefill runs). Dedicated `Segment 0` consumption stays between **`196.2 MiB` and `574.3 MiB`** across every engine and batch configuration, keeping all `4 MiB/GiB` GPUVM page tables resident in `Segment 0` without eviction:

### Windows 11 Memory Footprint & Startup Latency (`Normal` vs `--fast`)

| Metric | Qwen3.8-Flash-Next<br>Normal / **`--fast`** | Qwen4-35B-A3B (`v2`)<br>Normal / **`--fast`** | Mistral 5 Nano<br>Normal / **`--fast`** | Muse Glimmer 1.5 (`QAT INT4`)<br>Normal / **`--fast`** |
| :--- | :---: | :---: | :---: | :---: |
| **Resident load time** | `61.3 s` / **`55.3 s`** | **`23.3 s`** / `24.8 s` | `39.7 s` / **`39.1 s`** | `17.3 s` / **`17.2 s`** |
| **HTTP `1 × 65,536` session open** | `26.8 s` / **`18.3 s`** | `17.0 s` / **`16.9 s`** | `14.0 s` / `14.0 s` | `14.0 s` / `14.0 s` |
| **Dedicated `Segment 0` (`residente` / `4×65k`)** | `486 / 573 MiB` · **`481 / 574 MiB`** | `243 / 341 MiB` · **`244 / 361 MiB`** | `393 / 462 MiB` · **`386 / 473 MiB`** | `196 / 295 MiB` · **`196 / 295 MiB`** |
| **Shared `Segment 3` weights (`residente`)** | `62.99 GiB` / **`61.76 GiB`** | `19.12 GiB` / **`18.54 GiB`** | `51.21 GiB` / **`49.46 GiB`** | **`13.52 GiB`** / **`13.52 GiB`** |
| **Free host RAM after `4 × 65,536` open** | `19.09 GiB` / **`20.53 GiB`** | `62.56 GiB` / **`64.01 GiB`** | `29.26 GiB` / **`31.64 GiB`** | `75.77 GiB` / **`75.87 GiB`** |

![Resident shared GPU memory in GiB on Windows 11, by model and mode](assets/charts/memory/windows_resident.png)

These are process allocations, not checkpoint sizes, free RAM or the static UMA reservation. The follow-up test appended the same question after a nominal 32K conversation. The historical label `+100` is not a count of uncached tokens. The API reported the following token counts:

| Model | Total prompt, Normal / Fast | Cached prefix, Normal / Fast |
|---|---:|---:|
| Flash Next | 32,839 / 32,837 | 32,656 / 32,656 |
| Qwen4 | 32,851 / 32,844 | 32,672 / 32,672 |
| Nano | 32,825 / 32,822 | 32,703 / 32,703 |
| Glimmer | 33,117 / 33,117 | 32,839 / 32,839 |

### Windows 11 Throughput & Follow-up Latency (`Normal` vs `--fast`, `93 W`, `tok/s` unless noted)

| Workload | Qwen3.8-Flash-Next<br>Normal / **`--fast`** | Qwen4-35B-A3B (`v2`)<br>Normal / **`--fast`** | Mistral 5 Nano<br>Normal / **`--fast`** | Muse Glimmer 1.5 (`QAT INT4`)<br>Normal / **`--fast`** |
| :--- | :---: | :---: | :---: | :---: |
| **Prefill Cold · 4k / 8k** (`cached=0`) | `1,619 / 1,776` · **`1,635 / 1,784`** | **`3,300`** `/ 3,673` · `3,200 /` **`3,694`** | — *(no Engram)* | — *(no Engram)* |
| **Prefill Cold · 16k / 32k** (`cached=0`) | `1,804 / 1,777` · **`1,823 / 1,821`** | `3,842 / 3,873` · **`3,890 / 3,902`** | — *(no Engram)* | — *(no Engram)* |
| **Prefill Hot · 4,096 tokens** (`cached=0`) | `1,740` / **`1,748`** | `3,982` / **`4,022`** | **`2,470`** / `2,455` | `705` / **`746`** |
| **Prefill Hot · 8,192 tokens** (`cached=0`) | **`1,892`** / `1,884` | `4,151` / **`4,296`** | `2,508` / **`2,516`** | `736` / **`740`** |
| **Prefill Hot · 16,384 tokens** (`cached=0`) | `1,857` / **`1,874`** | `4,186` / **`4,247`** | **`2,494`** / `2,469` | `713` / **`715`** |
| **Prefill Hot · 32,768 tokens** (`cached=0`) | `1,821` / **`1,856`** | `4,043` / **`4,099`** | **`2,468`** / `2,438` | `662` / **`666`** |
| **Follow-up after a 32K conversation (`client TTFT`)** | `366.4 ms` / **`354.7 ms`** | `163.2 ms` / **`162.8 ms`** | `200.5 ms` / **`195.8 ms`** | **`996.6 ms`** / `1,012.2 ms` |
| **`B = 1` Decode · JSON (`up to 256` tok)** | `97.0` / **`113.5`** | `165.7` / **`168.5`** | `96.6` / **`119.2`** | **`108.9`** / `108.8` |
| **`B = 1` Decode · Pure code (`up to 256` tok)** | `90.5` / **`104.9`** | **`179.8`** / `173.7` | `97.4` / **`122.8`** | `58.9` / **`59.6`** |
| **`B = 1` Decode · Math (`up to 256` tok)** | `66.4` / **`84.4`** | `143.6` / **`152.0`** | `75.6` / **`93.2`** | `53.2` / `53.2` |
| **`B = 1` Decode · Prose (`up to 256` tok)** | `46.6` / **`51.5`** | **`94.6`** / `88.0` | `53.9` / **`74.7`** | `21.6` / `21.6` |
| **`B = 4` Concurrent · Mixed (`total`)** | `92.5` / **`110.3`** | **`225.6`** / `212.4` | `124.1` / **`139.0`** | **`62.1`** / `61.8` |
| **`B = 4` Concurrent · 4 × JSON (`total`)** | `124.6` / **`170.1`** | `299.5` / **`329.9`** | `182.2` / **`221.5`** | `176.7` / `176.7` |
| **`B = 4` Concurrent · 4 × Pure code (`total`)** | `148.5` / **`193.9`** | `330.8` / **`375.4`** | `182.1` / **`221.2`** | **`126.4`** / `124.6` |
| **`B = 4` Concurrent · 4 × Math (`total`)** | `110.6` / **`135.3`** | `296.7` / **`302.6`** | `158.7` / **`169.8`** | **`110.5`** / `109.7` |
| **`B = 4` Concurrent · 4 × Prose (`total`)** | `76.1` / **`97.8`** | `180.5` / **`194.6`** | `112.3` / **`151.0`** | **`62.1`** / `62.0` |

Glimmer loads the same official QAT INT4 weights without requantization in both modes. The release measured separate runs; the development suite reuses one run by default. Timing differences alone do not establish a change in numerical output.

---

## Official `HumanEval` Accuracy (`Qwen4-35B-A3B v2`)

Official `0`-shot, `164`-problem `HumanEval` evaluation of `Qwen4-35B-A3B v2`, **measured in release `v2.10.0`** (`temperature = 0`, `max_tokens = 2048`, thinking off, clean resident; `v3.0.0` retains the identical `v2` checkpoint and weight quantization, and the aggregate `4`-slot throughput column below comes from that `v2.10.0` evaluation run):

| Configuration (`Qwen4-35B-A3B v2`, measured in `v2.10.0`) | Passed / 164 | Pass@1 (`%`) | Aggregate `4`-Slot Throughput (`v2.10.0` run) |
| :--- | :---: | :---: | :---: |
| **`v2` `--fast`** (`shared_expert` INT8 + direct `FP32->FP8` Engram + MSE `E8M0` MXFP4) | **`153 / 164`** | **`93.29%`** | **`308.3 tok/s`** (`130.7 s`, `0` truncated) |
| **`v2` Normal** (`shared_expert` INT8 + direct `FP32->FP8` Engram + `Int8-6b-Patch` `0 ULP`) | **`156 / 164`** | **`95.12%`** | **`294.5 tok/s`** (`140.5 s`, `0` truncated) |

---

## Eco mode (`--eco-mode`, `<= 40 W` / `--apply-system-power`): Native Linux `36 W` Speed & Thermals

`--eco-mode` shifts additional MoE and dense prefill projections onto the **XDNA 2 NPU** across all four engines (`Qwen4-35B-A3B` and `Muse Glimmer 1.5` in both Normal and `--fast`, including `100%` `o_proj` offload on Glimmer 1.5; `Qwen3.8-Flash-Next` and `Mistral 5 Nano` in `--fast`). By default, startup verifies in **read-only mode** that the host is configured at `<= 40 W` (or in an OS power-saving profile); passing **`--eco-mode --apply-system-power`** switches the host OS power profile automatically (`powrprof.dll` `Best power efficiency` / `Power saver` on any Windows 11 PC without G-Helper, or `powerprofilesctl` / `platform_profile` / `power1_cap` on Linux) and restores the previous OS profile when the resident unloads ([requirements](docs/GUIDE.md#eco-mode---eco-mode-and---apply-system-power)).

### Native Linux `--eco-mode` (`36 W` cap, all four engines, `benchmarks/results/linux/results_v3.0.0_linux_eco36w.json`)

Measured end-to-end over HTTP on Native Linux (`2 GB` UMA + `90%` `amdgpu` `GTT`, `FCLK = 2,000 MHz`, `36 W` average SoC power across every run, **`53–56 °C` peak SoC temperature** vs `90–98 °C` at `93 W`, mean of 2 rounds, `tok/s` unless noted):

| Workload | Qwen3.8-Flash-Next<br>**`--fast`** | Qwen4-35B-A3B (`v2`)<br>Normal / **`--fast`** | Mistral 5 Nano<br>**`--fast`** | Muse Glimmer 1.5 (`QAT INT4`)<br>Normal / **`--fast`** |
| :--- | :---: | :---: | :---: | :---: |
| **Prefill Hot · 4,096 tokens** | `948.5` | `1,814.7` / **`1,835.8`** | **`1,373.8`** | `308.1` / **`309.4`** |
| **Prefill Hot · 8,192 tokens** | `969.0` | `1,990.8` / **`1,999.9`** | **`1,403.2`** | `312.0` / **`315.4`** |
| **Decode after 4k / 8k** | `47.5 / 41.5` | `77.3 / 76.8` · **`82.4 / 92.2`** | **`91.3 / 80.8`** | `19.6 / 16.1` · `19.0 / 16.2` |
| **`B = 1` Decode · JSON (`up to 256` tok)** | `83.0` | `134.6` / **`145.2`** | `98.3` | **`78.5`** / `75.8` |
| **`B = 1` Decode · Code (`up to 256` tok)** | `63.2` | `122.7` / **`137.6`** | `73.8` | `29.8` / **`30.2`** |
| **`B = 1` Decode · Math (`up to 256` tok)** | `62.2` | `119.0` / **`128.8`** | `74.2` | **`42.5`** / `40.2` |
| **`B = 1` Decode · Prose (`up to 256` tok)** | `36.7` | `75.4` / **`79.8`** | `64.1` | `15.2` / **`15.4`** |
| **`B = 4` Concurrent · Mixed (`total`)** | `80.9` | `165.6` / **`174.6`** | `107.4` | `27.2` / `27.2` |
| **`B = 4` Concurrent · 4 × JSON (`total`)** | `125.6` | `236.9` / **`255.2`** | `129.1` | **`49.7`** / `49.5` |
| **`B = 4` Concurrent · 4 × Code (`total`)** | `110.4` | `214.1` / **`228.8`** | `116.1` | `26.8` / `26.8` |
| **`B = 4` Concurrent · 4 × Math (`total`)** | `108.2` | `223.3` / **`233.4`** | `123.7` | `30.5` / **`30.7`** |
| **`B = 4` Concurrent · 4 × Prose (`total`)** | `74.9` | `144.9` / **`149.4`** | `115.1` | `14.3` / **`14.4`** |
| **Measured SoC power / Peak temp** | `36 W` / **`54 °C`** | `36 W` / **`53 °C`** · `36 W` / **`53 °C`** | `36 W` / **`54 °C`** | `36 W` / **`56 °C`** · `36 W` / **`55 °C`** |

*(Windows 11 `v3.0.0` was benchmarked at `93 W` in `benchmarks/results/windows/results_v3.0.0_win_93w.json`; earlier `v2.9.0` Windows 11 `35–36 W` thermal, acoustic, and throughput notes measured prior to `2 GB` UMA Unified Host Memory Mode are recorded in [CHANGELOG.md (`2.9.0`)](CHANGELOG.md#290-2026-12-28).)*

---

## How the numbers were measured

These settings describe the **release**, not the development tree. `256` is a ceiling, not a guarantee: Nano's Linux Fast prose samples contained 186, 184 and 224 output tokens. Four-request throughput divides total output by group wall time; one quarter of it is a group average, not a measurement of any individual stream.

| | Native Linux (`results_v3.0.0_linux_93w.json`, `results_v3.0.0_linux_normal_93w.json`, `results_v3.0.0_linux_eco36w.json`) | Windows 11 (`results_v3.0.0_win_93w.json`) |
| :--- | :--- | :--- |
| **Machine & Memory Mode** | Ryzen AI Max+ 395, 128 GB, **Unified Host Memory Mode (`UMA = 2 GB` + `90%` `amdgpu` `GTT`)**, `93 W` & `36 W` Eco, `FCLK = 2,000 MHz` | Ryzen AI Max+ 395, 128 GB, **Unified Host Memory Mode (`UMA = 2 GB` + `90%` WDDM `Segment 3`)**, `93 W` (`com_93w.sh`), `PROCTHROTTLEMIN = 5%` |
| **OS & Stack** | Ubuntu 24.04.5 LTS, kernel 7.4, ROCm 10.3, `amdxdna` fw `1.1.2.65` | Windows 11 (`HwSchMode = 1`, HAGS disabled), ROCm 10.3, XRT `32.0.20102.4480` |
| **Modes & NPU** | Both `Normal` and `--fast` across all four engines, XDNA 2 NPU active | Both `Normal` and `--fast` across all four engines, XDNA 2 NPU active |
| **Short Decode Workloads (up to `256` tokens/slot)** | `JSON`, `Code` *(earlier module-with-docstrings prompt in `results_v3.0.0_linux_*.json`)*, `Math`, and `Prose` (`B = 1` single request and `B = 4` four simultaneous requests) | `JSON`, **`Pure code`** *(Java class only: quicksort and mergesort on an integer array)*, `Math`, and `Prose` (`B = 1` single request and `B = 4` four simultaneous requests) |
| **Interface & Settings** | End-to-end HTTP client (`/v1/chat/completions`, `stream: true`), `temperature 0`, thinking off (`low` on Glimmer 1.5), up to `256` output tokens/slot (`max_tokens = 256`, stopping earlier on natural EOS; e.g. Mistral 5 Nano prose) across all prefill, `B=1` and `B=4` runs (median of 3 rounds at `93 W`; mean of 2 rounds at `36 W` Eco) | End-to-end HTTP client (`/v1/chat/completions`, `stream: true`), `temperature 0`, thinking off (`low` on Glimmer 1.5), single pass per point: up to `256` output tokens/slot (`max_tokens = 256`, stopping earlier on natural EOS; e.g. Mistral 5 Nano prose) on short `B=1` & `B=4` decode, `32` output tokens on `4k/8k/16k` and on the Qwen `32k` first pass (`Cold`), `192` on the `32k` warm pass only, and `64` output tokens on the follow-up request |
