# sdrsc — stable-diffusion.cpp in pure Rust for Intel Arc

A pure-Rust reimplementation of stable-diffusion.cpp's text-to-image / image-to-image pipeline,
targeting Intel Arc (Battlemage, e.g. Arc Pro B70) through a Level Zero (SYCL) tensor engine whose
FFI and OpenCL kernels are adapted from the `rustingstrata-intel` project.

## Pipeline

```
prompt -> CLIP BPE tokenizer -> CLIP text encoder (12 layers)
       -> UNet denoiser (DDIM/Euler, optional CFG) 4x(H/8)x(W/8) latents
       -> VAE decode -> RGB -> PNG/JPG
```

Backends: `--backend l0` (Level Zero on the Arc), `--backend vulkan` (ash), `--backend cuda`
(NVIDIA, via cudarc + NVRTC) or `--backend cpu`.

## Layout

- `src/gguf.rs` — GGUF v3 reader (mmap; note `n_dimensions` is **uint32**, dims uint64, no per-tensor
  align field in this dialect).
- `src/model_io.rs` — weight loading + Q4_0/Q8_0 dequantization. Embedding tables are stored
  `(dim, vocab)` and must NOT be transposed (that was the source of the multi-hour hangs).
- `src/ops.rs` — `Engine` trait (gemm/gelu/silu/norm/attention) with `CpuEngine` (rayon),
  `L0Engine` (Level Zero), `VulkanEngine` (ash) and `CudaEngine` (NVIDIA). The GPU engines fall back
  to CPU when the device wedges.
- `src/l0/` — Level Zero FFI (`ffi.rs`, adapted from rustingstrata) + tensor engine (`mod.rs`) +
  OpenCL kernels (`ocl/sd.cl`, compiled by `tools/gen_l0.sh` with `ocloc -device bmg-g31`).
- `src/cuda/` — CUDA backend adapted from rustingstrata-intel's `src/cuda/`: `mod.rs` (cudarc
  driver context, one stream, cubin disk cache), `nvrtc.rs` (NVRTC loaded by name with libloading —
  the pip `nvidia-cuda-nvrtc` wheels are found too), `kernels.cu` (the diffusion ops, numerics
  mirrored 1:1 with the L0/Vulkan kernels). The arch is read from the driver, so one binary runs on
  any sm_70+ card; the first run compiles the cubin with NVRTC (cached under `~/.cache/sdrsc/`).
  Check: `cargo run --example cuda_ops_check`.
- `src/text_encoder.rs`, `src/unet.rs`, `src/vae.rs` — the model components.
- `src/tokenizer.rs` — CLIP BPE tokenizer (merge-queue BPE, O(n log n)).
- `src/scheduler.rs` — DDPM linear-beta schedule.

## Known limitation: experimental Level Zero loader

This machine's Level Zero loader is Intel's **experimental** ABI, which wedges the device
(`ZE_RESULT_ERROR_DEVICE_LOST`, 0x70000001) on certain 256-thread workgroup launches — the documented
gremlin class in rustingstrata's `docs/level-zero-plan.md` (ASLR/parallel-load sensitive). The L0 engine
detects the wedge and falls back to the CPU engine for the rest of the run, so the pipeline always
completes; the GPU kernels are exercised until the first wedge. On a loader/driver pair without this
gremlin the `l0` backend runs the kernels on the Arc.

## Build & run

```
cargo build --release
./target/release/sdrsc /path/to/model.gguf --backend l0 --steps 8 --w 512 --h 512 \
    --cfg-scale 1.0 --seed 42 --prompt "a cat sitting on a mat" -o out.png
```

Kernels: edit `src/l0/ocl/sd.cl`, then `tools/gen_l0.sh` (requires `ocloc`).
## WebUI (classic A1111-style theme)

A classic Stable-Diffusion-WebUI-style dark theme (square teal-on-black, modeled on the
`sdnext` black-teal theme) served by the same binary:

```
./target/release/sdrsc --webui [--model models] [--host 127.0.0.1] [--port 7860]
# or equivalently:
./target/release/sdrsc-web [--model models] [--port 7860]
```

### Configuration: `~/.config/stable-diffusion.rs/config.yml`

Created on first run. Holds the server setup (`host`, `port`, `proxy`), the model
directories and the generation defaults (steps, cfg, size, schedule, backend, seed, batch).
The model dropdown is grouped by model *type*: every subdirectory of
`models_dir` (default `~/.local/share/stable-diffusion.rs/models/`) is one type
(`checkpoints`, `loras`, `vae`, ...); extra directories can be listed in `model_dirs`.

### Queue

Jobs are queued FIFO by a background worker (one at a time). **Enqueue** adds a job
without waiting; **Generate** runs one and tracks it; **⏸ Pause / ▶ Resume** (top bar or
`POST /api/queue/pause|resume`) pauses the worker between jobs. Each job carries its own
seed (`-1`/`random` = random per job) and batch size; batch outputs are named
`<model>-<seed>-<i>.png`.

- `GET /` — three-column classic layout: settings (model, backend, steps/CFG sliders,
  sampler, resolution presets, seed) | prompt / negative prompt / Generate | output with
  progress bar, log monitor and a session gallery.
- `POST /txt2img` — JSON or form-encoded; queued FIFO by a background worker, one job at
  a time. Outputs land in `outputs/webui/<seed>.png` (batch: `<model>-<seed>-<i>.png`).
- `GET /api/models`, `/api/schedules`, `/api/progress`, `/api/log`, `/api/queue`,
  `POST /api/queue/pause|resume`, `GET|POST /api/config`, `/outputs/<seed>.png`.

The frontend is plain HTML/CSS/JS in `webui/` (no build step); the server is axum in
`src/webui.rs` (feature `webui`, on by default; `--no-default-features` strips it).
