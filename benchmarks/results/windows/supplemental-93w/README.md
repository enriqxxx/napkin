# Windows 11 · supplemental 93 W run · January 1, 2027

**Incomplete — not the published v3.0.0 reference.** The [Fast](results_v3.0.0_win_93w.json) and [Normal](results_v3.0.0_win_normal_93w.json) snapshots contain all planned workloads but both say `run_complete: false`, `power_control.estado: restoration_incomplete`. Do not use them to regenerate the [release tables](../../../../BENCHMARKS.md) or replace the [original run](../results_v3.0.0_win_93w.json).

The controller initially confirmed 93 W for STAPM, fast PPT and slow PPT. STAPM varied during the run. Final readback was 81.577 / 86 / 70 W versus an initial 86 / 86 / 70 W, respectively. The helper could not confirm stable restoration. These are **limits**, not sustained consumption or a reading of the machine today. No thermal pause was recorded. The snapshots retain the original controller record path and telemetry filenames for provenance; these are not links to bundled logs.

## Protocol

Ryzen AI Max+ 395, Radeon 8060S, 128 GB, 2 GB UMA, Windows 11, ROCm 10.3.0rc1, XRT 32.0.20102.4480, NPU active. Streaming HTTP, temperature zero, one pass per point. Each model was measured separately. Fast and Normal reuse the same Glimmer run; the repeated row is not a replicate. Both files carry the application version `v3.0.0`, not a commit for the revised runner. `thinking: false` records the request, not a guarantee about model behavior.

Qwen Engram pages were warmed by a one-token preview. All long prompts reported zero cached tokens. Up to 256 output tokens were requested, including after prefill. The release used shorter continuations, separate Glimmer runs, and also measured cold prefill and follow-ups. Do not infer an engine speedup or regression from differences between these protocols.

## Warm prefill (tokens/s)

Sizes are nominal. A dash means not measured, not zero.

| Model | Mode | 4K | 8K | 16K | 32K |
|---|---|---:|---:|---:|---:|
| Flash Next | Fast | 2011.8 | 2109.3 | 2132.3 | 2054.8 |
| Flash Next | Normal | 1968.6 | 2109.7 | 2110.8 | 2053.9 |
| Qwen4 | Fast | 4098.2 | 4369.6 | 4240.0 | 4103.2 |
| Qwen4 | Normal | 4096.0 | 4352.2 | 4171.5 | 4164.9 |
| Nano | Fast | 2502.5 | 2414.9 | 2443.5 | 2446.6 |
| Nano | Normal | 2540.9 | 2458.4 | 2487.2 | 2421.5 |
| Glimmer | Both | 765.5 | 744.0 | — | — |

## Single-request decode (tokens/s)

| Model | Mode | JSON | Java | Math | Prose |
|---|---|---:|---:|---:|---:|
| Flash Next | Fast | 112.6 | 99.5 | 76.1 | 55.7 |
| Flash Next | Normal | 99.4 | 93.1 | 67.7 | 49.0 |
| Qwen4 | Fast | 166.4 | 170.2 | 150.4 | 85.3 |
| Qwen4 | Normal | 166.9 | 179.2 | 142.7 | 95.1 |
| Nano | Fast | 120.5 | 118.7 | 91.1 | 72.3 |
| Nano | Normal | 95.8 | 92.3 | 74.7 | 53.2 |
| Glimmer | Both | 107.8 | 58.9 | 52.7 | 21.2 |

## Four concurrent requests (aggregate tokens/s)

Mixed uses one of each domain. Nano's four prose requests produced 792 tokens in Fast and 840 in Normal; rates use actual output counts.

| Model | Mode | JSON | Java | Math | Prose | Mixed |
|---|---|---:|---:|---:|---:|---:|
| Flash Next | Fast | 202.6 | 203.7 | 193.2 | 98.8 | 109.3 |
| Flash Next | Normal | 175.4 | 157.7 | 124.5 | 89.3 | 92.3 |
| Qwen4 | Fast | 361.2 | 349.2 | 309.7 | 193.4 | 214.9 |
| Qwen4 | Normal | 332.2 | 349.8 | 299.0 | 176.8 | 207.9 |
| Nano | Fast | 208.1 | 183.2 | 167.3 | 133.9 | 138.3 |
| Nano | Normal | 186.8 | 186.7 | 132.5 | 100.4 | 118.3 |
| Glimmer | Both | 175.7 | 101.3 | 101.9 | 57.3 | 58.7 |

## Shared GPU memory (GiB) and run telemetry

The three memory snapshots include the resident allocation. Do not add them together. Power is the reported overall average, not wall power or isolated NPU consumption.

| Model | Mode | Resident | 1 × 65,536 | 4 × 65,536 | Mean W | Peak °C |
|---|---|---:|---:|---:|---:|---:|
| Flash Next | Fast | 61.742 | 82.342 | 85.472 | 85.3 | 90 |
| Flash Next | Normal | 62.969 | 83.567 | 86.698 | 84.8 | 90 |
| Qwen4 | Fast | 18.520 | 37.352 | 42.260 | 85.5 | 90 |
| Qwen4 | Normal | 19.014 | 37.846 | 42.754 | 87.1 | 88 |
| Nano | Fast | 49.395 | 59.075 | 60.781 | 86.4 | 90 |
| Nano | Normal | 51.143 | 60.824 | 62.532 | 86.0 | 89 |
| Glimmer | Both | 13.476 | 28.529 | 30.669 | 82.3 | 91 |
