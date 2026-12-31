# sdrsc — build, run & backend guide

What `sdrsc` is, how to build it, how to use the CLI and the WebUI, and what each
GPU backend needs on the target machine.

```
prompt -> CLIP BPE tokenizer -> CLIP text encoder (12 layers)
       -> UNet denoiser (discrete DDPM schedule, optional CFG) on 4x(H/8)x(W/8) latents
       -> VAE decode -> RGB -> PNG/JPG
```

One binary, five interchangeable backends (`--backend l0|vulkan|cuda|hip|cpu`). All
model code goes through a single `Engine` trait (`src/ops.rs`); the GPU engines fall
back to CPU automatically if the device wedges, so a run always completes.

---

## 1. Building

Build-time dependency: **only the Rust toolchain**. Every GPU runtime (Level Zero,
Vulkan, CUDA, HIP) is loaded *at run time* by name via `libloading` — there are no
link flags, no device headers, no `nvcc`/`hipcc`/`ocloc` needed to compile `sdrsc`.
The GPU kernels are either embedded in the binary (L0, Vulkan) or compiled on the
first run and cached (CUDA, HIP).

```sh
cargo build --release
```

Artifacts (the release profile is tuned: `opt-level=3`, `lto="thin"`, `1` codegen
unit):

- `target/release/sdrsc` — the CLI (also serves the WebUI via `--webui`)
- `target/release/sdrsc-web` — the WebUI
- `target/release/examples/*` — per-backend op checks and numerics probes

Cargo features:

| feature | default | effect |
|---|---|---|
| `webui` | on | the axum WebUI + `sdrsc-web` binary; `--no-default-features` strips it |
| `cuda-rtc` | off | compile `src/cuda/kernels.cu` with NVRTC at run time (cached) instead of an embedded cubin; without it the backend still auto-falls-back to NVRTC when it can find `libnvrtc` |

To rebuild the embedded GPU kernels after editing them:

| backend | edit | rebuild command | tool needed |
|---|---|---|---|
| Level Zero | `src/l0/ocl/*.cl` | `tools/gen_l0.sh` | `ocloc` (Intel oneAPI Level Zero compiler) |
| Vulkan | `src/vulkan/shaders/kernels.comp` | `tools/gen_vulkan.sh` | `glslc` + `spirv-val` (Mesa Vulkan SDK) |

Both scripts are idempotent (skip work when the outputs are newer than the sources)
and stamp the toolchain version in the output directory.

---

## 2. CLI usage

```
sdrsc MODEL [options]
```

`MODEL` is a GGUF or a `.safetensors` file (both are mmap'd, diffusers tensor
naming, no conversion needed).

| flag | default | meaning |
|---|---|---|
| `--prompt` | `""` | positive prompt |
| `--negative-prompt` | `""` | negative prompt (drives CFG when both are set) |
| `-o, --output` | `out.png` | output path, `.png` or `.jpg`; batch mode writes `<stem>-0.<ext>`, `<stem>-1.<ext>`, … |
| `--w / --h` | `512` | width / height in px, must be multiples of 8 |
| `--steps` | `20` | denoising steps (SD-Turbo: 4 is enough) |
| `--cfg-scale` | `7.0` | classifier-free-guidance scale; `0` disables CFG (single pass) |
| `--seed` | `0` | RNG seed; `0` = random |
| `--schedule` | `dpm2` | sampler name (`euler, euler_a, heun, dpm2, dpm_fast, lcm`) — the update is an eps-prediction Euler step on the discrete DDPM sigma schedule for all of them |
| `--clip-skip` | `1` | CLIP skip (SDXL) |
| `--text-encoder2` | auto | second text encoder for dual-encoder models |
| `--backend` | `l0` | `l0` \| `vulkan` \| `cuda` \| `hip` \| `cpu` |
| `--batch` | `1` | images per run; seeds advance by 1 per image |
| `--init-image` / `--strength` | — | *reserved for the upcoming img2img path* (flags accepted, not yet used) |
| `--save-latents` | — | keep the final sampled latents here as raw f32 LE (debug) |
| `--verbose` | off | per-step progress lines |

### Examples

```sh
# SD-Turbo on an Arc (Mesa Vulkan is the stable path on an experimental L0 loader)
./target/release/sdrsc models/sd_turbo-f16-q8_0.gguf \
    --prompt "a cat sitting on a mat" \
    --backend vulkan --steps 8 --w 512 --h 512 --cfg-scale 7.0 --seed 42 -o cat.png

# CFG-free (SD-Turbo likes cfg ~ 1.0, 4 steps)
./target/release/sdrsc models/sd_turbo-f16-q8_0.gguf \
    --prompt "a red cube on a table" --steps 4 --cfg-scale 1.0 \
    --backend cuda -o cube.png

# Batch of 4 (seeds 42..45) on CPU
./target/release/sdrsc models/sd_turbo-f16-q8_0.gguf \
    --prompt "a forest at dusk" --batch 4 --seed 42 --backend cpu -o forest.png

# AMD
./target/release/sdrsc models/sd_turbo-f16-q8_0.gguf \
    --prompt "a rocket launch" --steps 12 --backend hip -o rocket.png
```

### Per-backend op checks (numerics vs CPU)

```sh
cargo run --example cuda_ops_check      # needs an NVIDIA GPU + NVRTC
cargo run --example hip_ops_check       # needs an AMD GPU + ROCm
cargo run --example vk_ops_check        # needs a Vulkan driver
cargo run --example te_check / unet_check / vae_check   # CPU numerics of the model stages
```

---

## 3. Backends & their dependencies

`sdrsc` links nothing GPU-specific; it resolves the runtime by file name at start-up
(`libloading`). Nothing below is needed at *build* time.

### 3.1 `l0` — Intel Arc, Level Zero (default)

| item | detail |
|---|---|
| runtime library | `libze_loader.so.1` (Intel Level Zero loader) + `libze_intel_gpu.so.1` (core driver), i.e. the **Intel Graphics Compute Runtime** / oneAPI level-zero packages on the distro |
| kernels | **embedded** — precompiled by `ocloc` for Battlemage (`bmg-g31`) into `src/l0/bin/sd_bmg.bin` and `include_bytes!`'d; no run-time compilation |
| kernel toolchain (rebuild only) | `ocloc` (Intel oneAPI) — `tools/gen_l0.sh` |
| env overrides | `SDRSC_L0` = explicit loader path; `SDRSC_L0_WEDGE_LOG` = log raw `ze_*` results |

Note: on a machine with Intel's *experimental* L0 loader the engine can hit
`ZE_RESULT_ERROR_DEVICE_LOST` on certain 256-thread launches; the engine detects
this and falls back to CPU mid-run. The `vulkan` backend is the stable Arc path in
that case (see README, *Known limitation*).

### 3.2 `vulkan` — any Vulkan GPU (Mesa Arc / AMD / NVIDIA)

| item | detail |
|---|---|
| runtime library | `libvulkan.so.1` — a Mesa/AMD/NVIDIA Vulkan driver; on the Arc this is Mesa's `anv` |
| Rust crates | `ash` (Vulkan bindings, statically linked) |
| kernels | **embedded** — GLSL (`src/vulkan/shaders/kernels.comp`) compiled to per-kernel SPIR-V in `src/vulkan/spv/*.spv` |
| kernel toolchain (rebuild only) | `glslc` + `spirv-val` (Vulkan SDK / Mesa) — `tools/gen_vulkan.sh` |

No device-specific precompilation: SPIR-V runs on any Vulkan 1.3 device.

**NVIDIA caveat (driver 595.x, measured 2026-12-31 on an RTX 3090):** every generation larger
than ~64px dies with kernel Xid 109 `CTX SWITCH TIMEOUT` — the NVRM kills the Vulkan context
because it never yields to the X server's. The engine's wedged → CPU fallback keeps the run
*correct* (the image matches the CPU reference within 1/255), but the GPU work is thrown away, so
on an NVIDIA box use `--backend cuda` for speed. The wedge is in the driver's context-switch
policy under this backend's buffer cadence, not in the submit pattern (a byte-identical standalone
submit loop is clean); it reproduces on every run and no host-side knob (fence vs null-fence,
spin-wait, priming) changes it. The one real fix it forced: `Weight::zeros` used to hand out
`id: 0`, and the Vulkan engine caches device-resident weights by id — every id-0 weight of the
same shape shared (and clobbered) one device buffer. Weights now get unique ids like every other
loader path; that fixed the 64px path completely.

### 3.3 `cuda` — NVIDIA (sm_70 and newer)

| item | detail |
|---|---|
| driver | NVIDIA driver exposing the CUDA 12.x driver API (`libcuda.so.1`) |
| runtime library | `libnvrtc.so` (NVRTC) — compiled **at run time**, first run only; the cubin is cached under `~/.cache/sdrsc/kernels-<arch>-<hash>.cubin` |
| Rust crates | `cudarc` (driver API, dynamic loading), `nvrtc` (type newtypes only) |
| arch | read from the driver (`cuDeviceGetAttribute`), never hardcoded — one binary runs on any sm_70+ card |
| env overrides | `SDRSC_NVRTC` = explicit `libnvrtc` path; `SDRSC_NVRTC_OPTS`; `SDRSC_CUDA_INCLUDE`; `SDRSC_CUDA_DEBUG` |

NVRTC discovery is lenient: bare `libnvrtc.so*` on the default search path, then
`CUDA_HOME`/`CUDA_PATH`, then `nvcc` on `PATH`, then `/usr/local/cuda*`, `/opt/cuda*`,
`~/cuda*`, and even pip `nvidia-cuda-nvrtc` wheels under `site-packages/nvidia/*/lib{,64}`.

### 3.4 `hip` — AMD (ROCm)

| item | detail |
|---|---|
| runtime library | `libamdhip64.so{,6,7}` — **ROCm** (`hipblas`-free; raw runtime calls) |
| compiler | `libhiprtc.so{,6,7}` — compiled **at run time** for the device's `gfx` target; code object cached under `~/.cache/sdrsc/hip-sdrsc-<arch>-<hash>.hsaco` |
| arch | read from `hipGetDeviceProperties` (`gcnArchName`), never hardcoded — one binary runs on gfx908 / gfx942 / gfx1100 / gfx1151 (Strix Halo) alike |
| env overrides | `SDRSC_HIP` = explicit runtime path; `SDRSC_HIPRTC`; `SDRSC_HIP_ARCH` = force e.g. `gfx1151` when the query fails; `SDRSC_HIP_TRACE`, `SDRSC_HIP_SYNC` |

Pitfall: ROCm wants a newer `libstdc++` than a conda/venv base environment tends to
put on `LD_LIBRARY_PATH`. If `libamdhip64` fails to load, `unset LD_LIBRARY_PATH` or
point `SDRSC_HIP` at the system library.

### 3.5 `cpu` — everywhere

rayon multi-threaded; no driver, no library. Also the automatic fallback engine of
all GPU backends when a device fails mid-run.

### Runtime dependency summary

| backend | machine needs (runtime) | compile-on-first-run? |
|---|---|---|
| `l0` | `libze_loader.so.1` + Intel L0 driver | no (embedded `ocloc` binary) |
| `vulkan` | `libvulkan.so.1` + any GPU driver | no (embedded SPIR-V) |
| `cuda` | NVIDIA driver + `libnvrtc` | yes (NVRTC → cached cubin) |
| `hip` | ROCm (`libamdhip64`, `libhiprtc`) | yes (hipRTC → cached hsaco) |
| `cpu` | — | no |

---

## 4. WebUI

```sh
./target/release/sdrsc-web --model models --port 7860
# or: ./target/release/sdrsc --webui --model models --port 7860
```

Open `http://127.0.0.1:7860` — a classic A1111-style dark theme, three columns:
settings (model, backend, steps/CFG, sampler, size presets, seed) | prompt /
negative / Generate | output with progress bar, live log monitor and a session
gallery.

**Configuration** — `~/.config/stable-diffusion.rs/config.yml`, created on first
run: host/port/proxy, model directories, and the generation defaults (steps, CFG,
size, schedule, backend, seed, batch).

**Models** — every subdirectory of `models_dir`
(`~/.local/share/stable-diffusion.rs/models/`) is one model *type*
(`checkpoints`, `loras`, `vae`, …); extra paths go in `model_dirs`. The dropdown is
grouped by type.

**Queue** — jobs run FIFO on a background worker, one at a time. **Enqueue** adds
without waiting; **Generate** runs one and tracks it; **⏸ Pause / ▶ Resume** (top
bar or API) halts the worker between jobs. Each job carries its own seed
(`-1`/`random` = random) and batch size; batch outputs are `<model>-<seed>-<i>.png`.

**HTTP API**

| route | method | purpose |
|---|---|---|
| `/` | GET | the page |
| `/txt2img` | POST | JSON or form-encoded generation request (queued) |
| `/api/models` | GET | model list, grouped by type |
| `/api/schedules` | GET | `["euler","euler_a","heun","dpm2","dpm_fast","lcm"]` |
| `/api/progress` | GET | current job progress |
| `/api/queue` | GET | the job queue |
| `/api/queue/pause`, `/api/queue/resume` | POST | pause / resume the worker |
| `/api/log` | GET | the job log (the monitor tail) |
| `/api/config` | GET / POST | read / update the config |
| `/outputs/<file>` | GET | serve generated images |

The frontend is plain HTML/CSS/JS in `webui/` (no build step); the server is axum
in `src/webui.rs`.

---

## 5. Models & formats

- **GGUF v3** — reader in `src/gguf.rs` (mmap; the dialect used has `n_dimensions`
  as `uint32`, dims as `uint64`, no per-tensor align field). Q4_0 / Q8_0 weights are
  dequantized to f32 on load. The CLIP BPE vocabulary is stored inside the file, so
  there is no external tokenizer.
- **safetensors** — `src/safetensors.rs` (mmap), dtypes F64/F32/F16/BF16 (BF16 →
  f32 by a 16-bit shift). Same tensor interface, diffusers key names
  (`model.diffusion_model.*`, `cond_stage_model.transformer.*`, `first_stage_model.*`).
- **Supported families**: SD1.x, SD2.x, SD-Turbo. `--clip-skip` / `--text-encoder2`
  are accepted for the SDXL / dual-encoder path. The DDPM beta family is picked
  from the CLIP hidden dim (768 → SD1 betas, 1024 → SD2 betas), the same
  discriminator stable-diffusion.cpp uses.

A working checkpoint is included: `models/sd_turbo-f16-q8_0.gguf` (~2 GB).

---

## 6. Environment variables (debug / plumbing)

| variable | purpose |
|---|---|
| `SDRSC_DEBUG` | verbose per-op numerics (UNet, text encoder, generator) |
| `SDRSC_VAE` | VAE decode stage tracing (`src/vae.rs`) |
| `SDRSC_L0` / `SDRSC_L0_WEDGE_LOG` | L0 loader path / raw `ze_*` result log |
| `SDRSC_HIP` / `SDRSC_HIPRTC` / `SDRSC_HIP_ARCH` | HIP runtime path / hipRTC path / force `gfx` target |
| `SDRSC_HIP_TRACE` / `SDRSC_HIP_SYNC` | per-launch trace / extra syncs |
| `SDRSC_NVRTC` / `SDRSC_NVRTC_OPTS` / `SDRSC_CUDA_INCLUDE` | NVRTC path / extra NVRTC options / extra include dir |
| `SDRSC_CUDA_DEBUG` | CUDA driver-call tracing |
| `SDRSC_CLIP_VOCAB` | alternate CLIP vocab dir (default `/ssd/models/clip-vocab`) |
| `SDRSC_DUMP_INIT_LATENT` / `SDRSC_DUMP_LATENT` | write the initial / final latent to a file (debug) |
| `SDRSC_DUMP_EPS0` / `SDRSC_DUMP_XIN0` / `SDRSC_DUMP_IM2COL` | per-stage debug dumps |

Runtime caches: `~/.cache/sdrsc/` — compiled CUDA cubins and HIP code objects,
keyed by (source hash, arch, NVRTC/hipRTC version). Delete it to force a
recompile.

---

## 7. Troubleshooting

| symptom | fix |
|---|---|
| `load libvulkan` fails | install a Vulkan driver (`mesa-vulkan-drivers` / `libvulkan1`) |
| L0 `DEVICE_LOST` (0x70000001) | experimental loader gremlin — use `--backend vulkan` on the Arc; the L0 engine already falls back to CPU so the run still finishes |
| `no HIP runtime (libamdhip64)` | `unset LD_LIBRARY_PATH` (conda/venv shadows the system libstdc++) or set `SDRSC_HIP` |
| `no embedded CUDA module … no NVRTC` | install `libnvrtc` (CUDA toolkit / pip `nvidia-cuda-nvrtc`) or build with `--features cuda-rtc` and a reachable NVRTC |
| `hipGetDeviceProperties failed` | set `SDRSC_HIP_ARCH=gfx1151` (or the device's `gcnArchName`) |
| slow first CUDA/HIP run | one-time NVRTC/hipRTC compile (~1 s); afterwards cached in `~/.cache/sdrsc/` |
| image looks wrong | try `--backend cpu` as the reference, then compare the suspect backend with `cargo run --example <name>_ops_check` |

---

## 8. Development notes

- **`src/ops.rs`** defines the `Engine` contract; add a backend by implementing it
  and registering it in `src/model_io.rs` (`RunContext::new`).
- **Numerics must mirror the CPU engine** — that is what the `*_ops_check` examples
  verify op-by-op (`gemm`, `gelu`, `silu`, `silu_mul`, `norm_rows`, `lincomb`,
  `attn`, …).
- **Kernel argument convention** (CUDA/HIP): operands are raw device pointers;
  scalars trail as 64-bit words in the order the host passes them.
- **Vulkan convention**: operand addresses are `u64` words in a host-visible
  address buffer (descriptor set 0, binding 0); scalars are 8-byte push-constant
  words the shaders read from a `double u[16]` block.
- **L0 convention**: shared-USM buffers, one immediate command list +
  `HostSynchronize` per op; the host writes inputs directly and the kernel reads
  the same pointer.
- **CUDA `attn` kernel**: one block per (query position, head), the QK scores computed
  ONCE into `nk` floats of dynamic shared memory and softmaxed there (the old kernel
  recomputed every score three times and looped the heads inside one block —
  29.5 s of the 85 s generate; the rewrite brings attention to 2.7 s, measured
  512px/4 steps on an RTX 3090).
- Embedding tables are stored `(dim, vocab)` and must **not** be transposed —
  that was the source of the multi-hour hangs.
- Tests: `cargo test` (BPE tokenizer: merge order, word-end ids, tokenization of
  contractions/punctuation); per-backend smoke tests via the `examples/`.
