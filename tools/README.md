# NAPKIN Auxiliary Artifact Reconstruction Tools

This directory contains the standalone offline source scripts used to reconstruct the optional auxiliary release artifacts packaged by `napkin pull` for AMD Ryzen AI Max+ 395 (`gfx1151` + XDNA 2):

1. **[`npu_e3/`](npu_e3/)** — AMD XDNA 2 NPU dense prefill `.xclbin` & instruction generators (IRON / MLIR-AIE + AIE-MLv2 C++ microkernels).
2. **[`draft_selection/`](draft_selection/)** — Reproducible CPU vocabulary frequency selector for the pruned `65,536`-token MTP draft head (`draft-selection/ids.i32le` = `262,144` bytes + `manifesto.json`).

> **Note:** Neither tool is required to run NAPKIN. Prebuilt SHA-256-verified artifacts are downloaded automatically by `napkin pull`. By default, every engine uses the XDNA 2 NPU and its matching NPU programs on both Windows and native Linux (optional 100% GPU mode is available via `--no-npu`).

---

## 1. XDNA 2 NPU Prefill Kernels (`tools/npu_e3/`)

### Files

- [`gerar_densa_e3.py`](npu_e3/gerar_densa_e3.py) — Parametric shape planner, MLIR emitter, compiler orchestrator, and contract verifier for the dense projections of the prefill. The shapes without a suffix split the GDN input projection of layer `0` with the GPU (`K = 2560`, NPU slice `6,144` channels overlapped with `10,336` GPU channels on `Qwen3.8-Flash-Next`; `K = 2048`, NPU slice `4,096` / `8,256` GPU channels on `Qwen4-35B-A3B` via `MK395_MODELO=qwen4-35b-a3b`). The `_lr_urtp` shapes are the MemTile-resident universal-`.xclbin` contracts used across all layers (in both Normal and `--fast` modes on `Qwen4-35B-A3B`, `Mistral 5 Nano`, and `Muse Glimmer 1.5`, and in `--fast` on `Qwen3.8-Flash-Next`).
- [`dimensoes_modelo.py`](npu_e3/dimensoes_modelo.py) — Single-source C++ header reader parsing `kernels/native/gfx1151/dimensoes_modelo.h` and `modelos/<model>.h` with `static_assert` verification.
- [`montar_programas_moe_e3.py`](npu_e3/montar_programas_moe_e3.py) — Shared tiling rule (`ladrilho_por_K`) and `.e3` contract metadata writer imported by `gerar_densa_e3.py` (no command line of its own).
- [`gemm_e3_npu.py`](npu_e3/gemm_e3_npu.py) — Canonical IRON/MLIR-AIE GEMM generator (`4×8` array = 4 rows × 8 columns / 32 AIE tiles, asymmetric tile buffering, `k = 128`, `bfp16ebs8` / `x1bf16` microkernel dispatch). Derived from AMD `mlir-aie` `programming_examples/ml/block_datatypes/gemm_asymmetric_tile_buffering` (**Apache-2.0 WITH LLVM-exception**). Imported by `gerar_densa_e3.py` (no command line of its own); validate compiled `.xclbin`/`.e3` artifacts end-to-end via `napkin serve`.
- [`mm_bfp_par_f32.cc`](npu_e3/mm_bfp_par_f32.cc), [`mm_e3.cc`](npu_e3/mm_e3.cc) — AIE-MLv2 C++ tile microkernels compiled by the Peano/IRON toolchain. The generator writes one `mm_e3_<variant>.cc` wrapper per tile shape beside itself.

### Prerequisites (Windows 11)

- AMD Ryzen AI NPU driver + **XRT** (`C:\Xilinx\XRT\xclbinutil.exe`, or override with `AIE_XCLBINUTIL`)
- **AMD IRON / `mlir-aie`** Python environment (`ironenv`) with `aiecc.exe` and Peano (`llvm-aie`); set `MLIR_AIE_REPO` to your local `mlir-aie` checkout (and optionally `AIECC_PATH`, `PEANO_INSTALL_DIR`, `AIE_XCLBINUTIL` if installed outside standard paths)
- `numpy`

### Template Shapes Published in `models/engines/`

- **`qwen3.8-flash-next`** ([`models/engines/qwen3.8-flash-next.json`](../models/engines/qwen3.8-flash-next.json)): `npu/densa_M256_K2560_N6144.e3` and `npu/densa_M2048_K2560_N6144.e3` (`--projecoes entrada_GDN --M 256 2048`).
- **`qwen4-35b-a3b`** ([`models/engines/qwen4-35b-a3b.json`](../models/engines/qwen4-35b-a3b.json)): `npu/densa_M256_K2048_N4096.e3`, `npu/densa_M2048_K2048_N4096.e3`, `npu/densa_M1024_K4096_N1024.e3`, and `npu/densa_M2048_K4096_N1024.e3` (`--projecoes entrada_GDN saida --M 256 2048`, producing all 4 shapes in a single `plano_densas.json`; `saida` rounds `M=256` up to `M=1024` tiles).
- **Both Qwen models**, MemTile-resident `_lr_urtp` shapes (`Qwen4-35B-A3B` Normal & `--fast`; `Qwen3.8-Flash-Next` `--fast`): the `npu/*_lr_urtp.e3` files listed in the same two templates, described in `plano_densas_lr_urtp.json`. (`Mistral 5 Nano` and `Muse Glimmer 1.5` package their own universal `K = 3,072` `_lr_urtp.e3` contracts in `models/engines/mistral-5-nano.json` and `models/engines/muse-glimmer-1.5.json`.) The Qwen commands are in [MemTile-Resident `_lr_urtp` Shapes](#memtile-resident-_lr_urtp-shapes).

### Reconstruction Workflow (`Qwen3.8-Flash-Next` default)

```powershell
# Point to your local AMD mlir-aie checkout (required by gerar_densa_e3.py and gemm_e3_npu.py):
$env:MLIR_AIE_REPO = "D:\src\mlir-aie"
Remove-Item Env:MK395_MODELO -ErrorAction SilentlyContinue

# 1. Inspect the parametric dense shapes without touching IRON or writing files:
python tools\npu_e3\gerar_densa_e3.py listar --projecoes entrada_GDN --M 256 2048

# 2. Prepare an isolated copy of the generator + C++ microkernels (--gerador writes variant wrappers beside itself):
New-Item -ItemType Directory -Force C:\napkin-npu-build\fontes | Out-Null
Copy-Item tools\npu_e3\gemm_e3_npu.py, tools\npu_e3\mm_e3.cc, tools\npu_e3\mm_bfp_par_f32.cc C:\napkin-npu-build\fontes\

# 3. Generate the MLIR-AIE source files for all Flash-Next template shapes (M=256 and M=2048):
python tools\npu_e3\gerar_densa_e3.py gerar --projecoes entrada_GDN --M 256 2048 --gerador C:\napkin-npu-build\fontes\gemm_e3_npu.py --destino C:\napkin-npu-build\mlir

# 4. Compile .xclbin + instruction buffers and package the .e3 contract metadata:
python tools\npu_e3\gerar_densa_e3.py compilar --projecoes entrada_GDN --M 256 2048 --gerador C:\napkin-npu-build\fontes\gemm_e3_npu.py --destino C:\napkin-npu-build\out

# 5. Verify contract metadata and SHA-256 receipts of compiled artifacts:
python tools\npu_e3\gerar_densa_e3.py verificar --projecoes entrada_GDN --M 256 2048 --gerador C:\napkin-npu-build\fontes\gemm_e3_npu.py --destino C:\napkin-npu-build\out
```

To target **`Qwen4-35B-A3B`** in a separate step (remember to unset `MK395_MODELO` afterward when returning to Flash-Next):

```powershell
$env:MK395_MODELO = "qwen4-35b-a3b"
python tools\npu_e3\gerar_densa_e3.py listar --projecoes entrada_GDN saida --M 256 2048
python tools\npu_e3\gerar_densa_e3.py compilar --projecoes entrada_GDN saida --M 256 2048 --gerador C:\napkin-npu-build\fontes\gemm_e3_npu.py --destino C:\napkin-npu-build\out-qwen4
python tools\npu_e3\gerar_densa_e3.py verificar --projecoes entrada_GDN saida --M 256 2048 --gerador C:\napkin-npu-build\fontes\gemm_e3_npu.py --destino C:\napkin-npu-build\out-qwen4
Remove-Item Env:MK395_MODELO
```

### MemTile-Resident `_lr_urtp` Shapes

`--universal-rtp --residente-b` gives the `_lr_urtp` shapes. These commands list the ones that NAPKIN publishes. To build them, replace `listar` with `compilar` and then `verificar`, and add `--gerador` and a new `--destino`, as above:

```powershell
$env:MK395_MODELO = "qwen4-35b-a3b"
python tools\npu_e3\gerar_densa_e3.py listar --universal-rtp --residente-b --projecoes entrada_GDN entrada_QSA saida_metade_K saida_metade_K_parcial shared_gate_up shared_down moe_grouped_gu_8 moe_grouped_dn_8 --M 2048 --M-projecao shared_gate_up=2048,4096,8192 --M-projecao shared_down=2048,4096,8192 --M-projecao moe_grouped_gu_8=256,512 --M-projecao moe_grouped_dn_8=256,512
$env:MK395_MODELO = "qwen3.8-flash-next"
python tools\npu_e3\gerar_densa_e3.py listar --universal-rtp --residente-b --projecoes saida_metade_K saida_metade_K_parcial entrada_GDN entrada_QSA entrada_QSA_cauda shared_gate_up shared_down moe_grouped_gu_8 moe_grouped_dn_8 --canais-npu entrada_GDN=6144 --canais-npu entrada_QSA=4096 --canais-npu entrada_QSA_cauda=1024 --canais-npu saida_metade_K_parcial=1024 --M 2048 --M-projecao shared_gate_up=2048,4096,8192 --M-projecao shared_down=2048,4096,8192 --M-projecao moe_grouped_gu_8=256,512 --M-projecao moe_grouped_dn_8=256,512
Remove-Item Env:MK395_MODELO
```

---

## 2. Pruned MTP Draft Vocabulary Selection (`tools/draft_selection/`)

### Files

- [`selecao_cabeca_draft_395.py`](draft_selection/selecao_cabeca_draft_395.py) — Deterministic CPU frequency selector producing `ids.i32le` (`65,536 × int32` little-endian = `262,144` bytes by default, matching `draft-selection/ids.i32le` in `models/engines/qwen3.8-flash-next.json` and `models/engines/qwen4-35b-a3b.json`; `--capacidade 32768` is also supported) and `manifesto.json` with SHA-256 fingerprints. Never opens model weights — reads only the checkpoint `tokenizer.json` file and a single JSON calibration corpus file.

### Prerequisites (Windows or Linux, CPU-only)

- Python 3.12+ with `tokenizers` (already installed in NAPKIN's `.venv`)
- Checkpoint `tokenizer.json` file in your model weights directory
- A single public calibration corpus JSON file (`--corpus`) following this exact schema (at least 1 non-empty UTF-8 document `<= 64 KiB` in each of the 7 strata: `codigo_pt`, `codigo_en`, `conversa_pt`, `conversa_en`, `tecnico_pt`, `tecnico_en`, `repeticao`, up to 256 documents per stratum):

```json
{
  "uso": "calibracao_selecao",
  "separado_do_aceite": true,
  "documentos": [
    {
      "id": "doc-001",
      "estrato": "codigo_en",
      "origem": "public-source-url-or-name",
      "licenca": "MIT",
      "sintetico": false,
      "texto": "..."
    }
  ]
}
```

### Reconstruction Workflow

```bash
# View CLI options:
python3 tools/draft_selection/selecao_cabeca_draft_395.py --help

# Build a reproducible 65,536-ID draft vocabulary selection (262,144 bytes) into a fresh directory:
python3 tools/draft_selection/selecao_cabeca_draft_395.py \
  --tokenizador /path/to/weights/qwen3.8-flash-next/tokenizer.json \
  --corpus /path/to/calibration_corpus.json \
  --capacidade 65536 \
  --saida /tmp/draft-selection-out
```

> **Note on `--reserva-estrutural`:** Only pass `--reserva-estrutural` if your calibration corpus has fewer unique observed tokens than `--capacidade` (V1 frequency deficit); passing it when V1 already reaches `--capacidade` raises a fail-loud `ValueError`. Note also that the SHA-256 of `ids.i32le` depends on the exact calibration corpus supplied, while its format (`65,536 × int32` = `262,144` bytes) matches the `draft-selection/ids.i32le` contract in `models/engines/`.

---

## 3. Auxiliary Trained Weights (`DFlash2`)

The `DFlash2` block-diffusion drafters (`dflash2/model.safetensors` + `config.json`) are trained neural weights rather than compiled kernels. NAPKIN did not train them. The engine packages carry unmodified copies of these files:

| Engine | Source on Hugging Face | Revision | License | `model.safetensors` |
| :--- | :--- | :--- | :--- | :--- |
| `qwen3.8-flash-next` | [`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) | `99c1a314258760758f7a3a0a40172da1029d7289` | Apache-2.0 | `1,206,140,008` bytes, SHA-256 `d6723f2a359eaf33ec0c95f22ae8edda896774020c552296a85e1913b4d3186f` |
| `qwen4-35b-a3b` | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8` | Apache-2.0 | `790,326,352` bytes, SHA-256 `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d` |

The drafter of `Qwen3.8-Flash-Next` has `5` sliding-attention layers, `H=2560`, `block_size=8` and `target_layer_ids=[5,15,25,35,45]`. Its native `gfx1151` inference kernels live openly in [`kernels/native/gfx1151/dflash2/`](../kernels/native/gfx1151/dflash2/) and [`kernels/host_win/executor_dflash2_hip.h`](../kernels/host_win/executor_dflash2_hip.h), while the weight file is distributed as a SHA-256-verified GitHub Release asset via `napkin pull`. (`Muse Glimmer 1.5` downloads Meta's official `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` `DFlash2 T = 16` checkpoint directly from Hugging Face into `weights/muse-glimmer-1.5/dflash2/` under `muse-community`.)
