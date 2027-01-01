---
license: apache-2.0
library_name: napkin
tags:
  - amd
  - ryzen-ai
  - strix-halo
  - strix-point
  - krackan-point
  - gfx1151
  - gfx1150
  - gfx1152
  - xdna2
  - npu
  - rocm
  - inference-engine
  - qwen
  - mistral
  - muse
  - lemonade
  - multimodal
---

# NAPKIN — Native GPU + XDNA 2 NPU Inference Engine for AMD Ryzen AI APUs

**NAPKIN** (`v3.0.0`) is a standalone native C++/HIP + MLIR-AIE inference engine (zero PyTorch, zero llama.cpp, zero vLLM) written specifically for **AMD Ryzen AI RDNA 3.5 GPUs + XDNA 2 NPUs** on **Windows 11** and **native Linux**:

- **Strix Halo (`gfx1151`, 128 GB RAM in Unified Host Memory Mode — `2 GB` UMA + `90%` shared pool):** runs all four models (`Qwen3.8-Flash-Next`, `Qwen4-35B-A3B v2`, `Mistral 5 Nano`, and `Muse Glimmer 1.5 30B`), reserving only `~1.6%` of RAM for static UMA (`~105–108 GiB` of host RAM free on `128 GB` Windows 11 when idle) and serving **more than one model at a time** when they fit in memory (`napkin serve qwen4-35b-a3b muse-glimmer-1.5`, or load the second one on the dashboard).
- **Strix Point (`gfx1150`, Radeon 890M/880M) & Krackan Point (`gfx1152`, Radeon 860M/840M) with 48 GB or 64 GB RAM:** runs **`Qwen4-35B-A3B v2`** and **`Muse Glimmer 1.5 30B`** via tri-arch fatbins (`0 B/lane` scratch/VGPR spill across every Linux ELF and Windows COFF compiled kernel instance), automatic `4 → 2 → 1` slot & FP8 KV fallback, and adaptive XRT NPU buffer budgets.
- **Lemonade Server integration:** native hybrid GPU+NPU backend (`napkin lemonade install-user-models`, `napkin serve <model> --lemonade --auto-pull`, and upstream C++ connector in `integrations/lemonade/`).

---

## Supported Models (`1,048,576`-Token Context)

| Model (`napkin pull <id>`) | APU Targets (`RAM`) | Disk | Resident Weights (`2 GB` UMA) | Max Context | Speculative Drafter (exact target verify) | Vision & PDFs |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **`qwen4-35b-a3b`** (`v2`) | `gfx1150/1151/1152` (`48–128 GB`) | `42 GB` | `18.54 GiB` (`--fast`) / `19.12 GiB` (Normal) | **1,048,576** native | Prompt Lookup + `DFlash2 T=8` Tree Verify + `MTP3` | Qwen ViT (`333` BF16 tensors) |
| **`muse-glimmer-1.5`** (`30B`) | `gfx1150/1151/1152` (`48–128 GB`) | `18 GB` (Meta QAT `INT4`) | **`13.52 GiB`** (Normal & `--fast`) | **1,048,576** native | Official `DFlash2 T=16` (`5` layers) | `ViT-G/14` 50L (`1,309` QAT INT4/INT8/BF16 tensors) |
| **`qwen3.8-flash-next`** | `gfx1151` (`128 GB`) | `123 GB` | `61.76 GiB` (`--fast`) / `62.99 GiB` (Normal) | **1,048,576** (`--yarn`) / `262,144` native | Prompt Lookup + `DFlash2 T=8` + `MTP3` | Qwen ViT (`333` BF16 tensors) |
| **`mistral-5-nano`** (`95B-A7B`) | `gfx1151` (`128 GB`) | `65 GB` | `49.46 GiB` (`--fast`) / `51.21 GiB` (Normal) | **1,048,576** native | Prompt Lookup + adaptive `MTP depth=1..3` | Pixtral 30L WMMA |

---

## Measured `v3.0.0` Speed — Native Linux (`2 GB` UMA + `90%` `amdgpu` `GTT`, `93 W`, HTTP Server)

End-to-end client throughput on **Native Linux** (`Ubuntu 24.04.5 LTS`, kernel `7.4`, ROCm `10.3`, `amdxdna` fw `1.1.2.65`, `FCLK = 2,000 MHz` auto-pinned, `temperature = 0`, thinking off / `low` on Glimmer 1.5, XDNA 2 NPU active on all four engines, `Normal / --fast`):

| Native Linux Workload (`Normal` / **`--fast`**) | Qwen3.8-Flash-Next | Qwen4-35B-A3B (`v2`) | Mistral 5 Nano | Muse Glimmer 1.5 (`QAT INT4`) |
| :--- | :---: | :---: | :---: | :---: |
| **Prefill Hot (`4k / 8k` `tok/s`)** | **`2,064 / 2,259`** · `1,989 / 2,212` | `4,468 /` **`4,568`** · **`4,478`** `/ 4,553` | `2,675 / 2,658` · **`2,718 / 2,703`** | **`747`** `/ 748` · `746 /` **`748`** |
| **Prefill Hot (`32k` `tok/s`)** | **`2,205`** / `1,972` | `4,365` / **`4,371`** | `2,615` / **`2,635`** | `685` / **`686`** |
| **`B = 1` Decode · JSON / Code (`tok/s`)** | `105.9 / 73.8` · **`116.6 / 87.0`** | `169.5 / 156.6` · **`180.1 / 171.7`** | `107.8 / 83.7` · **`137.1 / 106.5`** | `105.0 / 45.4` · **`105.3 / 45.5`** |
| **`B = 1` Decode · Math / Prose (`tok/s`)** | `68.4 / 39.8` · **`89.4 / 55.2`** | `149.5 / 94.6` · **`163.2 / 103.0`** | `84.9 / 64.3` · **`104.2 / 87.1`** | `57.4 / 21.9` · **`57.5 / 22.0`** |
| **`B = 4` Concurrent · 4×JSON / 4×Code** | `153.4 / 123.4` · **`182.6 / 140.3`** | `338.8 / 304.1` · **`359.4 / 314.6`** | `134.8 / 129.8` · **`168.2 / 165.9`** | `92.0 / 42.3` · **`92.1 / 42.3`** |
| **`B = 4` Concurrent · Mixed / 4×Prose** | `94.0 / 86.1` · **`106.9 / 103.3`** | `227.2 / 199.4` · **`240.6 / 216.3`** | `126.0 / 129.5` · **`151.3 / 159.1`** | `41.5 / 20.8` · **`41.6 / 20.9`** |
| **Eco `36 W` (`8k` Prefill / `B=1` Code / Peak °C)** | `969` / `63.2` / **`54 °C`** | **`2,000`** / **`137.6`** / **`53 °C`** | `1,403` / `73.8` / **`54 °C`** | `315` / `30.2` / **`55 °C`** |

---

## Measured `v3.0.0` Speed — Windows 11 (`2 GB` UMA + `90%` WDDM `Segment 3`, `93 W`, HTTP Server)

End-to-end client throughput on **Windows 11** (`ROCm 10.3`, XRT `32.0.20102.4480`, `HwSchMode = 1` HAGS disabled, `temperature = 0`, thinking off / `low` on Glimmer 1.5, XDNA 2 NPU active on all four engines, `Normal / --fast`; **Pure code** measures natural algorithmic code generation without requesting or forbidding documentation, whereas the Native Linux `Code` rows above reflect the earlier docstring-annotated module prompt):

| Windows 11 Workload (`Normal` / **`--fast`**) | Qwen3.8-Flash-Next | Qwen4-35B-A3B (`v2`) | Mistral 5 Nano | Muse Glimmer 1.5 (`QAT INT4`) |
| :--- | :---: | :---: | :---: | :---: |
| **Prefill Cold (`8k / 32k` `tok/s`)** | `1,776 / 1,777` · **`1,784 / 1,821`** | `3,673 / 3,873` · **`3,694 / 3,902`** | — *(no Engram)* | — *(no Engram)* |
| **Prefill Hot (`8k / 32k` `tok/s`)** | **`1,892`** `/ 1,821` · `1,884 /` **`1,856`** | `4,151 / 4,043` · **`4,296 / 4,099`** | `2,508 /` **`2,468`** · **`2,516`** `/ 2,438` | `736 / 662` · **`740 / 666`** |
| **Follow-up `+100` after `32k` (`TTFT`)** | `366.4 ms` / **`354.7 ms`** | `163.2 ms` / **`162.8 ms`** | `200.5 ms` / **`195.8 ms`** | **`996.6 ms`** / `1,012.2 ms` |
| **`B = 1` Decode · JSON / Pure code (`tok/s`)** | `97.0 / 90.5` · **`113.5 / 104.9`** | `165.7 /` **`179.8`** · **`168.5`** `/ 173.7` | `96.6 / 97.4` · **`119.2 / 122.8`** | **`108.9`** `/ 58.9` · `108.8 /` **`59.6`** |
| **`B = 1` Decode · Math / Prose (`tok/s`)** | `66.4 / 46.6` · **`84.4 / 51.5`** | `143.6 /` **`94.6`** · **`152.0`** `/ 88.0` | `75.6 / 53.9` · **`93.2 / 74.7`** | `53.2 / 21.6` · `53.2 / 21.6` |
| **`B = 4` Concurrent · 4×JSON / 4×Pure code** | `124.6 / 148.5` · **`170.1 / 193.9`** | `299.5 / 330.8` · **`329.9 / 375.4`** | `182.2 / 182.1` · **`221.5 / 221.2`** | `176.7 /` **`126.4`** · `176.7 / 124.6` |
| **`B = 4` Concurrent · Mixed / 4×Prose** | `92.5 / 76.1` · **`110.3 / 97.8`** | **`225.6`** `/ 180.5` · `212.4 /` **`194.6`** | `124.1 / 112.3` · **`139.0 / 151.0`** | **`62.1 / 62.1`** · `61.8 / 62.0` |

**Accuracy reference (measured in `v2.10.0`):** `Qwen4-35B-A3B v2` official `HumanEval` pass@1 (`0`-shot, `164` problems, `temperature = 0`): **`156 / 164` (`95.12%`)** in `Normal` mode and **`153 / 164` (`93.29%`)** in `--fast` mode (`v3.0.0` retains the identical `v2` checkpoint and weight quantization).

`--eco-mode` (`<= 40 W` read-only check by default, or automatic host OS profile switch & unload restoration with `--eco-mode --apply-system-power`) runs **37–43 °C cooler** (`53–56 °C` peak SoC at `36 W` vs `90–98 °C` at `93 W` on Native Linux) while sustaining **`2,000 tok/s`** prefill and **`137.6 tok/s`** code decode (`255.2 tok/s` `4`-slot JSON) on `Qwen4-35B-A3B`.

---

## Quickstart

```powershell
# Windows 11 (PowerShell)
git clone https://github.com/mavizao/napkin.git C:\NAPKIN
cd C:\NAPKIN
.\installer\install.ps1        # disables HAGS (HwSchMode=1) + configures Unified Host Memory Mode (2 GB UMA + 90% WDDM), Python & ROCm (reboot Windows once)
.\napkin doctor
.\napkin pull qwen4-35b-a3b
.\napkin serve
```

```bash
# Native Linux (ROCm 10.3 + kernel 7.0+ amdxdna firmware >= 1.1.2.64)
git clone https://github.com/mavizao/napkin.git ~/napkin && cd ~/napkin
./installer/install.sh --configure-unified-memory        # prompts sudo only for /etc/modprobe.d, limits.d & udev FCLK rule, then sets up .venv as your user (reboot once with BIOS UMA = 2 GB)
./installer/install.sh --install-rocm-wheel
./napkin.sh doctor
./napkin.sh pull qwen4-35b-a3b
./napkin.sh serve                                        # on older PMFW < 10.100.8.0 / AGESA <= 1.0.0.2, warns and forces FCLK = 2,000 MHz (via udev or sudo tee) and restores on unload
```

Repository & full documentation: <https://github.com/mavizao/napkin>
