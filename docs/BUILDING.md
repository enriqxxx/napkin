# Building NAPKIN

NAPKIN is [open source under the Apache License 2.0](../LICENSE). The [HIP/C++ engine](../kernels/host_win/), [device kernels](../kernels/native/), [NPU tooling](../tools/README.md) and [Python CLI and adapters](../napkin/) are in this repository. `napkin pull` supplies prebuilt components so you do not need to compile to run a model. Building the engine does not grant rights to redistribute third-party model weights, drivers or SDKs. See [hardware and memory](../README.md#hardware-and-memory) before choosing a model.

## Compile the engine

```powershell
.\napkin pull qwen4-35b-a3b                     # 1. the weights and the files that are not compiled here
.\napkin build qwen4-35b-a3b                    # 2. replaces the two engine binaries with your build
.\napkin resident --fast --model qwen4-35b-a3b  # 3. loads the weights with your build
```

`napkin build <model> --dry-run` prints the compiler commands without running them. The binaries go to `kernels\<model id>`, with
`build-receipt.tsv` (tool versions, commands and SHA-256) and the logs in `build-logs\`.

| Part of the engine | Where it comes from |
| :--- | :--- |
| `napkin-engine.dll` and `napkin-resident.exe` on Windows, `libnapkin-engine.so` and `napkin-resident` on Linux | `napkin build` |
| XDNA 2 NPU kernels, pruned MTP draft vocabulary and the Qwen `DFlash2` drafters | Installed by `napkin pull` across all four engines (`Muse Glimmer 1.5` downloads its official `DFlash2` assistant directly into `weights\muse-glimmer-1.5\dflash2\`). [tools/](../tools/README.md) shows how the NPU kernels and draft vocabulary are built |

A later `napkin pull` keeps your build and says so. To go back to the published engine, delete `kernels\<model id>\build-receipt.tsv` and run
`napkin pull` again.

## What you need

**Linux.** ROCm 10.3, as in [Linux and WSL2](GUIDE.md#linux-and-wsl2). Without any ROCm on the machine, `napkin build` offers to install it.

**Windows.** The first build asks before it installs the ROCm development files (about 2 GB). You also need:

| Tool | How to get it |
| :--- | :--- |
| MSVC Build Tools and the Windows SDK | `winget install -e --id Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"` |
| XRT SDK, for the NPU | The XRT SDK for Windows in `C:\Xilinx\XRT`, or in the folder of `XILINX_XRT` |

`napkin doctor` shows what is missing. Building does not require a live NPU. By default, running a model uses the XDNA 2 NPU on both operating systems (pass `--no-npu` for 100% GPU mode).

## Compare your build with the release

The same sources give the same binaries in any folder, if the tools are the same: the ROCm version (and its folder, on Linux), MSVC and the
Windows SDK. Compare the SHA-256 lines of `build-receipt.tsv` with `release` → `windows` or `linux` → `binarios` in `models\engines\<model id>.json`.

## Tests

The tests run on the CPU, without a model:

```bash
pip install pytest
PYTHONPATH=. pytest -q tests/
```

## Repository layout

| Folder | Content |
| :--- | :--- |
| `napkin/` | The `napkin` command: download, build, resident, server, and the weight converters |
| `napkin/server/` | The adapter between the engine and the HTTP server: batching, prefix cache, tokenizers, images |
| `kernels/native/gfx1151/` | RDNA 3.5 GPU kernels (`gfx1150`, `gfx1151`, `gfx1152`) and XDNA 2 NPU E3 bridges |
| `kernels/host_win/` | Engine, Unified Host Memory pool and resident code that runs on the CPU, for Windows and Linux |
| `models/` | Model catalog and, for each model, the engine package with its files and SHA-256 |
| `integrations/` | Lemonade Server C++ `NapkinServer` connector and hybrid catalog manifests |
| `installer/` | Installers for Windows and Linux |
| `benchmarks/` | Recorded results, prompts, and the scripts that render the report and the charts |
| `tests/` | Tests that need no GPU |
| `tools/` | How the NPU kernels and the draft vocabulary are made |

## Run the unified benchmark suite and render tables/charts

**Measurement and rendering are separate.** See [running the suite](../benchmarks/README.md#running-the-suite) for Windows and Linux commands. The runner attempts to select maximum performance unless `--no-system-power` is specified. Rendering the archived data below does not change power settings.

### Render the published data without loading a model

Use the repository root and an environment with Matplotlib. Both platforms' archived measurements can be rendered on the same host. The Windows performance chart requires an explicit output path. The memory chart reads the combined Windows reference, not the supplemental campaign.

```sh
python -m pip install matplotlib
python benchmarks/grafico_readme.py
python benchmarks/grafico_readme.py --json benchmarks/results/windows/results_v3.0.0_win_93w.json --output assets/charts/performance/00_tok_s_win.png
python benchmarks/grafico_readme.py --memoria-windows
```

The next two commands **rewrite the marked Fast tables** in the root README and benchmark report. They do not update manual rows, other modes, chart captions or methodology. Review those separately before publication.

```sh
python benchmarks/grafico_readme.py --json benchmarks/results/linux/results_v3.0.0_linux_93w.json --tabelas
python benchmarks/grafico_readme.py --json benchmarks/results/windows/results_v3.0.0_win_93w.json --tabelas
```

To render the historical 85 W measurements, use a **new output directory**. Existing files are never replaced. Charts 03 and 04 reproduce the corrected panels, not the misleading original labels. See [archive notes](../benchmarks/history/HISTORY.md).

```sh
python benchmarks/history/gerar_graficos.py --output-dir dados/history-render-01
```
