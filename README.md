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

Backends: `--backend l0` (Level Zero on the Arc) or `--backend cpu`.

## Layout

- `src/gguf.rs` — GGUF v3 reader (mmap; note `n_dimensions` is **uint32**, dims uint64, no per-tensor
  align field in this dialect).
- `src/model_io.rs` — weight loading + Q4_0/Q8_0 dequantization. Embedding tables are stored
  `(dim, vocab)` and must NOT be transposed (that was the source of the multi-hour hangs).
- `src/ops.rs` — `Engine` trait (gemm/gelu/silu/norm/attention) with `CpuEngine` (rayon) and
  `L0Engine` (Level Zero). The L0 engine falls back to CPU when the loader wedges the device.
- `src/l0/` — Level Zero FFI (`ffi.rs`, adapted from rustingstrata) + tensor engine (`mod.rs`) +
  OpenCL kernels (`ocl/sd.cl`, compiled by `tools/gen_l0.sh` with `ocloc -device bmg-g31`).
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