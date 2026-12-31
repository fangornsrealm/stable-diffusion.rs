# sdrsc — stable-diffusion.cpp in pure Rust

A pure-Rust reimplementation of stable-diffusion.cpp's text-to-image pipeline (img2img on the roadmap).
One `sdrsc` binary runs the whole pipeline (CLIP encode → UNet denoise → VAE decode → PNG/JPG) on
**five interchangeable backends**:

| Backend | Target | How it runs |
|---|---|---|
| `l0` | Intel Arc (Battlemage) | Level Zero, OpenCL kernels precompiled by `ocloc` and embedded (`src/l0/bin/*.bin`) |
| `vulkan` | Intel Arc, AMD, NVIDIA | Vulkan 1.3 compute, GLSL kernels compiled by `glslc` to embedded SPIR-V (`src/vulkan/spv/*.spv`) |
| `cuda` | NVIDIA (sm_70+) | CUDA kernels compiled at run time by NVRTC, cubin cached in `~/.cache/sdrsc/` |
| `hip` | AMD (ROCm, gfx908/942/1100/1151…) | HIP kernels compiled at run time by hipRTC, code object cached in `~/.cache/sdrsc/` |
| `cpu` | any x86-64 | rayon, no driver at all — also the automatic fallback if a GPU wedges |

Plus a **classic A1111-style WebUI** (same binary: `sdrsc-web` / `sdrsc --webui`).

Full details, CLI reference, per-backend dependencies and troubleshooting: **[docs/GUIDE.md](docs/GUIDE.md)**.

## Quick start

```sh
# 1. build (release profile is tuned: opt-level 3, LTO thin, 1 codegen unit)
cargo build --release

# 2. generate (SD-Turbo, 4 steps is plenty; any GGUF or .safetensors checkpoint works)
./target/release/sdrsc models/sd_turbo-f16-q8_0.gguf \
    --prompt "a cat sitting on a mat" \
    --backend vulkan --steps 8 --w 512 --h 512 --seed 42 -o out.png

# 3. or serve the WebUI
./target/release/sdrsc-web --model models --port 7860   # -> http://127.0.0.1:7860
```

Build-time needs: only the Rust toolchain. Each GPU backend pulls its driver/library in at
**run time** by name (`libloading`), so a single binary runs on any machine — see
[docs/GUIDE.md](docs/GUIDE.md) for the exact per-backend dependencies.
Only re-compiling the kernels needs extra tools: `ocloc` (L0) and `glslc`/`spirv-val` (Vulkan),
via `tools/gen_l0.sh` / `tools/gen_vulkan.sh`.

## What it does

```
prompt -> CLIP BPE tokenizer -> CLIP text encoder (12 layers)
       -> UNet denoiser (DDIM/discrete schedule, optional CFG) on 4x(H/8)x(W/8) latents
       -> VAE decode -> RGB -> PNG/JPG
```

- **Model formats**: GGUF v3 (Q4_0/Q8_0 dequantized on load) and raw `.safetensors`
  (F16/BF16/F32/F64), both diffusers-keyed (`model.diffusion_model.*`, `cond_stage_model.*`,
  `first_stage_model.*`). The BPE vocabulary lives inside the GGUF — no external tokenizers.
- **Models**: SD1.x, SD2.x (beta family auto-picked from the CLIP hidden dim, 768 vs 1024, the same
  discriminator stable-diffusion.cpp uses) and SD-Turbo. `--clip-skip` / `--text-encoder2`
  are accepted for the SDXL / dual-encoder path.
- **Generation**: txt2img with batch (`--batch`, one seed increment per image),
  classifier-free guidance (`--cfg-scale`, 0 disables), seed control, and per-run latent dumps
  (`SDRSC_DUMP_LATENT` / `SDRSC_DUMP_INIT_LATENT` for debugging).
- **Engines**: all model code goes through one `Engine` trait (`src/ops.rs`); the five backends
  implement the same ops (`gemm`, `norm_rows`, `gelu`, `silu`, `silu_mul`, `attn`, `lincomb`, …)
  with numerics mirrored 1:1, and fall back to CPU if the device fails.

## Repository layout

```
src/
  args.rs            CLI flags (a stable-diffusion.cpp-compatible subset)
  main.rs            sdrsc CLI entry point (+ --webui)
  bin/webui.rs       sdrsc-web entry point
  gguf.rs            GGUF v3 reader (mmap)
  safetensors.rs     safetensors reader (mmap) — same TensorRef interface as GGUF
  model_io.rs        weight loading, Q4_0/Q8_0 dequantization, run context
  tokenizer.rs       CLIP BPE tokenizer (merge-queue BPE, O(n log n))
  text_encoder.rs    CLIP 12-layer encoder
  unet.rs            UNet denoiser (SD1/SD2/Turbo)
  vae.rs             VAE decoder
  scheduler.rs       DDPM beta schedule + sigma table (SD1 vs SD2 families)
  generator.rs       denoise loop + VAE decode driver
  ops.rs             Engine trait + CpuEngine (rayon)
  l0/                Level Zero backend: FFI, engine, OpenCL kernels (ocl/), prebuilt bin/
  vulkan/            Vulkan backend: ash setup + GLSL kernels (shaders/) + SPIR-V (spv/)
  cuda/              NVIDIA backend: cudarc runtime + NVRTC binding + kernels.cu
  hip/               AMD backend: libamdhip64 + hipRTC binding + kernels.cu
  webui.rs           axum WebUI server (feature `webui`)
  config.rs          ~/.config/stable-diffusion.rs/config.yml
examples/            per-backend op checks + numerics probes (cuda_ops_check, hip_ops_check, …)
tools/gen_l0.sh      ocloc -> src/l0/bin/*.bin     (needs: ocloc)
tools/gen_vulkan.sh  glslc -> src/vulkan/spv/*.spv (needs: glslc, spirv-val)
webui/               WebUI frontend: plain HTML/CSS/JS, no build step
docs/GUIDE.md        full usage + per-backend dependency guide
```

## Build & run (short)

```sh
cargo build --release          # sdrsc + sdrsc-web
cargo run --example cuda_ops_check        # NVIDIA op check vs CPU
cargo run --example hip_ops_check         # AMD op check vs CPU

./target/release/sdrsc MODEL --prompt "…" --backend vulkan --steps 8 -o out.png
./target/release/sdrsc MODEL --prompt "…" --backend hip --steps 20 -o out.png
./target/release/sdrsc MODEL --prompt "…" --backend cuda --steps 20 -o out.png
./target/release/sdrsc MODEL --prompt "…" --backend cpu  -o out.png   # anywhere
./target/release/sdrsc MODEL --prompt "…" --backend l0   -o out.png   # Intel Arc

./target/release/sdrsc-web --model models --port 7860
```

Kernels: edit `src/l0/ocl/sd.cl` then `tools/gen_l0.sh` (needs `ocloc`);
edit `src/vulkan/shaders/kernels.comp` then `tools/gen_vulkan.sh` (needs `glslc`, `spirv-val`).

## Features

- `webui` (default) — the axum WebUI; `--no-default-features` strips it.
- `cuda-rtc` — compile `src/cuda/kernels.cu` with NVRTC at run time (cached) instead of
  relying on an embedded cubin; without it the backend still finds NVRTC by name as a fallback.

## Known limitation: experimental Level Zero loader

This machine's Level Zero loader is Intel's **experimental** ABI, which wedges the device
(`ZE_RESULT_ERROR_DEVICE_LOST`, 0x70000001) on certain 256-thread workgroup launches — the
documented gremlin class in rustingstrata's `docs/level-zero-plan.md` (ASLR/parallel-load
sensitive). The L0 engine detects the wedge and falls back to the CPU engine for the rest of
the run, so the pipeline always completes. On a loader/driver pair without this gremlin the
`l0` backend runs the kernels on the Arc; the `vulkan` backend (Mesa) does not have the gremlin
and is the stable Arc path on this machine.

## Known limitation: NVIDIA's Vulkan ICD wedges at >64px (Xid 109)

On an NVIDIA box (driver 595.112.13, RTX 3090, measured 2026-12-31) every `vulkan` run larger
than ~64px is killed by the kernel with Xid 109 `CTX SWITCH TIMEOUT` — the NVRM reaps the Vulkan
context because it never yields to the X server's. The engine's wedged → CPU fallback keeps the
run *correct* (the image matches the CPU reference), but the GPU work is lost, so use
`--backend cuda` on NVIDIA: it is both correct and fast (the CUDA driver API does not have this
problem). See `docs/GUIDE.md` §3.2 for the measurements.

## WebUI (classic A1111-style theme)

```
./target/release/sdrsc --webui [--model models] [--host 127.0.0.1] [--port 7860]
# or equivalently:
./target/release/sdrsc-web [--model models] [--port 7860]
```

Configuration lives in `~/.config/stable-diffusion.rs/config.yml` (created on first run):
server setup, model directories (grouped by model type), generation defaults. Jobs are queued
FIFO by a background worker (one at a time); **Enqueue** / **Generate** / **⏸ Pause** in the
top bar or via `POST /api/queue/pause|resume`. The frontend is plain HTML/CSS/JS in `webui/`;
the server is axum in `src/webui.rs`.

## Status

Done: txt2img on all five backends (GGUF + safetensors), SD1/SD2/Turbo + dual-encoder models, batching, CFG,
the WebUI with queue, and the per-backend op checks in `examples/`.
Not wired up yet: `--init-image`/`--strength` (img2img) is an accepted CLI flag for the planned
img2img path. `--save-latents` keeps the final sampled latents (raw f32 LE) for debugging.

## Credits & license

Adapted from the `rustingstrata-intel` Level Zero / HIP backends; model formats and schedules
match stable-diffusion.cpp. License: MIT.
