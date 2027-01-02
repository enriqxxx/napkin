# NAPKIN benchmark data and reproduction

For published speeds see [BENCHMARKS](../BENCHMARKS.md). For accuracy, [QUALITY](../docs/QUALITY.md) explains which models and contexts were actually tested. The 128 GB Ryzen AI Max+ 395 is the **test machine**, not a requirement for every model. See [hardware support](../README.md#hardware-and-memory).

## Data inventory

| Evidence | Files | Interpretation |
|---|---|---|
| v3.0.0 Linux, 93 W | [Fast](results/linux/results_v3.0.0_linux_93w.json), [Normal](results/linux/results_v3.0.0_linux_normal_93w.json) | Median of three measurements per point. The Flash Next fan settings differ between modes. |
| v3.0.0 Linux, 36 W | [Eco](results/linux/results_v3.0.0_linux_eco36w.json) | Mean of two measurements. All four models in Fast; Qwen4 and Glimmer also in Normal. |
| v3.0.0 Windows, 93 W | [Both modes](results/windows/results_v3.0.0_win_93w.json) | One sample per point, collected in stages. Includes cold/hot prefill and follow-ups. |
| Windows, subsequent 93 W campaign | [Supplemental results](results/windows/supplemental-93w/README.md) | Incomplete final power restoration check. Separate protocol, not a replacement for the release. |
| Earlier versions | [History](history/HISTORY.md) | Archived results and original methodologies, not current scores. |

The release files are unchanged from tag `v3.0.0` (`eaa0016`). The application version alone does not identify the runner. Do not merge individual peaks, substitute results for missing contexts, or project results across platforms. Keep raw files unchanged and place later campaigns in distinct directories. Keep private logs and machine paths out of public reports.

## Running the suite

Use the installation's Python from the repository root. Stop other residents first. The suite loads real models and requires an active NPU. Use a fresh output directory outside the reference tree. **The runner attempts to switch the host to maximum performance by default.** Both examples below pass `--no-system-power` to leave the power profile unchanged. This is separate from the inference engine’s firmware safeguards.

Windows PowerShell:

```powershell
$out = "dados\benchmarks\$(Get-Date -Format 'yyyy-MM-dd_HH-mm-ss')"
.\.venv\Scripts\python.exe benchmarks\run_benchmarks.py --no-system-power --out-dir $out --weights-dir C:\weights
```

Native Linux:

```sh
out="dados/benchmarks/$(date +%Y-%m-%d_%H-%M-%S)"
.venv/bin/python benchmarks/run_benchmarks.py --no-system-power --out-dir "$out" --weights-dir /path/to/weights
```

- A run produces files only for its own OS. Fast and Normal are separate. The `_maxpower` suffix is also used when no numeric limit was detected; it is not proof of a specific power level.
- Default `--modes fast,normal` loads seven times. Glimmer's one run is reused; use `--force-duplicate-glimmer` for independent samples. `--models`, `--contexts` and `--modes` can restrict coverage. Glimmer caps this sweep at 8K. If a selected model has no compatible size, or the model list is empty, the runner refuses the request before power control. With both modes selected, Fast is the measured Glimmer run and only Normal carries `reused_identical_qat_int4`, regardless of argument order, unless independent runs were requested. A successful subset is not a complete release comparison.
- The current suite measures warm HTTP prefill and continuation at 4K, 8K, 16K and 32K where supported, then short JSON, Java, math and prose requests individually and in groups of four, including a mixed group. The limit is 256 output tokens per request. It does not reproduce the old cold sweep, follow-up or Eco protocol. See the [corpus description](corpus/README.md).
- The client requests temperature zero and `enable_thinking=false`. Glimmer uses `low`. Record the effective model settings for each comparison.
- The current uncached suite requires an explicit zero `cached_tokens` for each request. Missing counts and cache hits invalidate the request. Four-request results record prompt and cached token counts per slot. This is separate from file-cache residency.
- For measured, uncached prompts the client divides prompt tokens by time to the first streamed output, including reasoning. Individual decode uses output tokens after the first divided by the first-to-last interval. Concurrent throughput uses all output tokens divided by group elapsed time, not the sum of individual speeds.

## Before updating published results

1. Record commit, engine hashes, HTTP server version, OS, hardware, driver, power limits and observed power, cooling, prompt text, mode, KV type, slots, cache state, repetitions and aggregation. Keep a separate provenance note for information not captured by the runner.
2. Verify completion, restoration when applicable, expected model and workload coverage, actual token counts and cache hits. A missing measurement is not zero. The release runner does not record `run_complete`; the supplemental Windows data come from a different experimental controller and are not release inputs.
3. The [official renderer](../docs/BUILDING.md#render-the-published-data-without-loading-a-model) accepts only the two published 93 W performance inputs, checked by SHA-256 after normalizing line endings. Even a completed development campaign belongs in a separate report. A new release requires a deliberate change to the reference hashes, protocol checks, chart labels, manual tables and notes. `--tabelas` updates only marked Fast tables. Existing PNGs can only be regenerated at their own official destinations; export additional copies to fresh paths outside `assets/charts/`.
