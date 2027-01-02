# NAPKIN Backend Integration for Lemonade SDK (`lemonade-sdk/lemonade`)

This folder contains the ready-to-upstream C++ backend wrapper and catalog fragments for integrating **NAPKIN** (`recipe: "napkin"`) into [**Lemonade Server (`lemond`)**](https://github.com/lemonade-sdk/lemonade).

NAPKIN is an [Apache-2.0 open-source engine](../../LICENSE) for RDNA 3.5 GPUs and XDNA 2 NPUs. [Source builds](../../docs/BUILDING.md) and prebuilt engine packages use the same model catalog. Model weights have separate licenses.

**64 GB Strix Halo works with Qwen4 or Glimmer.** The 128 GB minimum applies to Flash Next and Nano only. The table below lists installed RAM for one model; simultaneous loads and session sizes depend on free memory. The connector's `min_resident_gb` represents the required allocatable GPU pool, not minimum installed RAM or disk space. See [hardware requirements](../../docs/GUIDE.md#which-models-fit-my-apu).

---

## 1. Using NAPKIN with Lemonade Today (User Guide)

### Step 1 — Verify Unified Host Memory Mode & Hardware Readiness

NAPKIN requires **Unified Host Memory Mode** (`2 GB <= UMA <= 4 GB`, target `2 GB` + `90%` WDDM/GTT unified host memory pool). Run:

```powershell
.\napkin doctor --json
.\napkin lemonade status
```

On Linux:

```bash
./napkin.sh doctor --json
./napkin.sh lemonade status
```

When the machine is ready, `napkin doctor --json` outputs `"ok": true` and `"unified_memory_ok": true`; otherwise `"remediation"` gives the exact one-time command (`installer\install.ps1 -ConfigureMemoryOnly` on Windows 11, or `sudo ./installer/install.sh --configure-unified-memory` on Linux) before rebooting once.

### Step 2 — Register NAPKIN Hybrid Models in Lemonade's Local Registry

If you run a `lemond` build compiled with the `napkin` backend before the catalog entries ship in upstream `server_models.json`, merge the four hybrid models into `~/.config/lemonade/user_models.json` without touching your existing custom models:

```powershell
.\napkin lemonade install-user-models
```

This registers:

| Lemonade `user.*` ID | Built-in Catalog ID | Hugging Face Checkpoint | Min Unified RAM | Download |
| :--- | :--- | :--- | :---: | :---: |
| `user.NAPKIN-Qwen4-35B-A3B` | `Qwen4-35B-A3B-NAPKIN` | `amd/Qwen4-35B-A3B-Quark-MXFP4` | 48 GB (`gfx1150/1151/1152`) | 42 GB |
| `user.NAPKIN-Muse-Glimmer-1.5-30B-INT4` | `Muse-Glimmer-1.5-30B-INT4-NAPKIN` | `meta-models/Muse-Glimmer-1.5-30B-INT4` | 48 GB (`gfx1150/1151/1152`) | 18 GB |
| `user.NAPKIN-Mistral-5-Nano` | `Mistral-5-Nano-NAPKIN` | `mistralai/NemoChonk-Nano-95B-A7B-Preview` | 128 GB (`gfx1151`) | 65 GB |
| `user.NAPKIN-Qwen3.8-Flash-Next` | `Qwen3.8-Flash-Next-NAPKIN` | `amd/Qwen3.8-Flash-Next-Quark-MXFP4-PLEFP8` | 128 GB (`gfx1151`) | 123 GB |

`lemond` runs the `napkin` it finds in `PATH`: add the NAPKIN folder on Windows, or its `.venv/bin` folder on Linux. Then load and run any model through Lemonade:

```bash
lemonade run user.NAPKIN-Qwen4-35B-A3B
```

### Step 3 — Subprocess Lifecycle (`--lemonade` & `--stop-resident-on-exit`)

By default, standalone `napkin serve` leaves `napkin-resident` running in the background after `Ctrl+C` so a restart can reuse the weights. See [measured resident allocations](../../README.md#models); the download column above is disk space, not GPU memory.

When managed by `lemond`, `NapkinServer` launches:

```bash
napkin serve amd/Qwen4-35B-A3B-Quark-MXFP4 --lemonade --host 127.0.0.1 --port <PORT> [--context <CTX_SIZE>]
```

`--lemonade` automatically:

1. Enables **`--stop-resident-on-exit`**. On normal managed shutdown the coordinator closes its sessions and attempts to stop the residents under its control. A failed startup preserves pre-existing residents. An update handoff or unload failure can leave processes alive. Check shutdown errors before starting another backend.
2. Checks for conflicting residents before loading. An active HTTP server can prevent unloading a different model.
3. Resolves Lemonade catalog aliases (`Qwen4-35B-A3B-NAPKIN`, `user.NAPKIN-Qwen4-35B-A3B`, Hugging Face repo names, and NAPKIN catalog slugs) both on the CLI and on proxied `/v1/chat/completions`, `/v1/completions`, and `/v1/responses` calls.
4. Accepts optional `--auto-pull` to fetch missing files on startup. The C++ connector also has a separate download operation that calls `napkin pull <checkpoint> --yes`; `--lemonade` alone does not enable `--auto-pull`.

---

## 2. Opening the Upstream PR to `github.com/lemonade-sdk/lemonade`

Lemonade uses a self-describing backend layout ("one folder + three small appends", documented in `docs/dev/adding-a-backend.md`).

### Files in This Package

- `napkin.h` — The backend descriptor: recipe `napkin`, options, supported GPUs (`gfx1150`, `gfx1151`, `gfx1152`), Windows and Linux.
- `napkin_server.h` / `napkin_server.cpp` — `lemon::backends::NapkinServer`, on top of Lemonade's `OpenAIProxyServer`: starts `napkin serve --lemonade` and waits on `/health`, maps `ctx_size` and `napkin_args`, lists ready models with `napkin lemonade models-json --ready`, downloads with `napkin pull`, returns the exact Unified Host Memory Mode remediation from `napkin doctor --json` when a load fails for that reason, and stops `napkin-resident` on `unload()`.
- `server_models.napkin.json` — Exact catalog entries generated by `napkin lemonade models-json`.
- `lemonade.patch` — The small edits to files Lemonade already has: backend registration, the model name sent to the backend, the model update check, and the integration test entry.

NAPKIN is a `system` backend: `lemond` runs the `napkin` found in `PATH`, so there is no version to pin in `backend_versions.json`. Built and tested against Lemonade commit `15ca4b4`.

### Step-by-Step Upstream Integration

Run from the root of your `lemonade` checkout, with `NAPKIN` set to this repository:

1. **Copy the backend files:**
   ```bash
   mkdir -p src/cpp/include/lemon/backends/napkin src/cpp/server/backends/napkin
   cp "$NAPKIN"/integrations/lemonade/napkin.h "$NAPKIN"/integrations/lemonade/napkin_server.h src/cpp/include/lemon/backends/napkin/
   cp "$NAPKIN"/integrations/lemonade/napkin_server.cpp src/cpp/server/backends/napkin/
   ```

2. **Apply the edits to existing files:**
   ```bash
   git apply "$NAPKIN"/integrations/lemonade/lemonade.patch
   ```

3. **Add the 4 hybrid models:** merge the entries of `server_models.napkin.json` into `src/cpp/resources/server_models.json`.

4. **Build, then regenerate the docs and defaults Lemonade derives from the descriptor:**
   ```bash
   cmake --build --preset default
   python docs/tools/gen_backend_boilerplate.py
   ```

5. **Run the tests** (`lemond` running, `napkin` in `PATH`):
   ```bash
   ctest --test-dir build -L cpp-ci
   python test/server_llm.py --wrapped-server napkin --backend system
   ```

### Supported `RecipeOptions` Keys

- `ctx_size` (`int`): mapped to `--context <ctx_size>` (e.g., `65536`, `131072`, `262144`, `524288`, `1048576`). With `--lemonade`, any other value loads the smallest context profile that holds it. When omitted, NAPKIN automatically picks the largest measured context profile that fits free unified memory.
- `napkin_args` (`string`): extra CLI flags forwarded to `napkin serve` (for example `"--slots 2 --kv-cache fp8"`, `"--eco-mode"`, `"--yarn"`, or `"--no-npu"`). Flags owned by `lemond` (`--host`, `--port`, `--model`, `--context`, `--lemonade`, `--engine-config`, `--simulated`, `--dry-run`) and the ones that change network exposure or tokens are rejected explicitly.
