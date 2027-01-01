# Building NAPKIN

The engine that `napkin pull` installs is all you need to run NAPKIN. This page is for compiling it yourself.

## Compile the engine

```powershell
.\napkin pull qwen3.8-flash-next                     # 1. the weights and the files that are not compiled here
.\napkin build qwen3.8-flash-next                    # 2. replaces the two engine binaries with your build
.\napkin resident --fast --model qwen3.8-flash-next  # 3. loads the weights with your build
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
Windows SDK. Compare the SHA-256 lines of `build-receipt.tsv` with `release` → `binarios` in `models\engines\<model id>.json`.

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

```powershell
$out = "dados\benchmarks\$(Get-Date -Format 'yyyy-MM-dd_HH-mm')"
python benchmarks\run_benchmarks.py --out-dir $out                                               # unified Windows 11 & Linux HTTP benchmark (auto max system power + restore)
pip install matplotlib
python benchmarks\grafico_readme.py --json "$out\results_v3.0.0_linux_93w.json"                  # Linux 93 W --fast chart (assets/charts/00_tok_s.png)
python benchmarks\grafico_readme.py --json "$out\results_v3.0.0_win_93w.json" --output assets\charts\00_tok_s_win.png  # Windows 93 W --fast chart
python benchmarks\grafico_readme.py --json "$out\results_v3.0.0_linux_93w.json" --tabelas        # updates Native Linux speed tables in README.md & BENCHMARKS.md
python benchmarks\grafico_readme.py --json "$out\results_v3.0.0_win_93w.json" --tabelas          # updates Windows 11 speed_win tables in README.md & BENCHMARKS.md
python benchmarks\gerar_graficos.py                                                              # the v1.0.0 charts of benchmarks\HISTORY.md
```
