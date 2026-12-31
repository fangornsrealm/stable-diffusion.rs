//! NVIDIA CUDA backend for the sdrsc diffusion pipeline: `src/cuda/kernels.cu`, compiled per device
//! architecture and run through `cudarc`'s driver bindings on a dynamically loaded libcuda. The
//! structure follows the reference rustingstrata-intel backend (its `src/cuda/`): one stream, buffers
//! passed to kernels as raw device pointers, a cubin disk cache keyed by (source, arch, NVRTC version).
//!
//! Where this backend differs from the reference: the op set is the diffusion pipeline's (`Engine` in
//! `src/ops.rs` — gemm, gelu, silu, silu_mul, norm_rows, lincomb, attention), the kernels take the
//! scalars as trailing u64 words exactly like the L0/Vulkan backends do, and the architecture is read
//! from the driver (`CudaContext::compute_capability`), never hardcoded, so one binary runs on any
//! sm_70+ card.
//!
//! Two ways to get the machine code, in order of preference:
//! 1. feature `cuda-rtc`: `kernels.cu` is compiled at run time with NVRTC (loaded by name, see
//!    `nvrtc.rs`) and the cubin is cached under `$HOME/.cache/sdrsc/` — the same model as the
//!    reference's. First run pays the compile (~1 s), later runs load the cache.
//! 2. no feature: the prebuilt cubin(s) embedded with `include_bytes!` from `src/cuda/bin/`
//!    (built by `tools/gen_cuda.sh`). When the device's arch has no embedded cubin the backend falls
//!    back to NVRTC if it can find one, and otherwise reports a missing cubin.

use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use std::collections::HashMap;
use std::sync::Arc;

pub mod nvrtc;

/// One pointer argument of a kernel launch: a host slice (uploaded per call) or a resident device
/// buffer (borrowed, e.g. the weight cache). The order of these in `run1_with_bufs`'s `args` is the
/// kernel's declared pointer-argument order.
pub enum Arg<'a> {
    Host(&'a [f32]),
    Resident(&'a CudaSlice<f32>),
}

/// The kernels loaded from the module, by name.
const KERNELS: [&str; 12] = ["gemm_t0", "gemm_t8", "gelu", "silu_k", "silu_mul_k", "norm_rows", "lincomb", "attn", "attn_hd64", "attn_hd128", "attn_hd256", "attn_causal"];

struct Inner {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    fns: HashMap<&'static str, CudaFunction>,
    name: String,
    /// "sm_86"-style arch the module was compiled for.
    arch: String,
    wedged: std::sync::atomic::AtomicBool,
}

unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

#[derive(Clone)]
pub struct Cuda(Arc<Inner>);

/// Diagnostic (SDRSC_CUDA_SYNC=1): synchronize + check after every launch to find the kernel that
/// first poisons the context (a stuck error surfaces at the *next* API call otherwise).
fn cuda_sync_check(where_: &str) -> anyhow::Result<()> {
    if std::env::var_os("SDRSC_CUDA_SYNC").is_none() {
        return Ok(());
    }
    let r = unsafe { cudarc::driver::sys::cuCtxSynchronize() };
    ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "SYNC after {where_}: {r:?}");
    Ok(())
}

/// The device arch as an NVRTC target ("sm_86"), leaked to &'static str (the arch lives forever).
fn arch_str(maj: i32, min: i32) -> &'static str {
    Box::leak(format!("sm_{maj}{min}").into_boxed_str())
}

/// The device's compute capability, read through the raw driver API before any context exists (the
/// arch decides which cubin to compile, and the compile must happen before the context is retained —
/// see `Cuda::new`). Uses `cuDeviceGet` + `cuDeviceGetAttribute` by symbol; no context is created.
fn probe_compute_capability(device: usize) -> Result<(i32, i32)> {
        cudarc::driver::result::init().context("cuInit")?;
        let mut dev: cudarc::driver::sys::CUdevice = 0;
        let r = unsafe { cudarc::driver::sys::cuDeviceGet(&mut dev, device as i32) };
        ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "cuDeviceGet({device}) failed: {r:?}");
        let mut maj = 0i32;
        let mut min = 0i32;
        let r = unsafe {
            cudarc::driver::sys::cuDeviceGetAttribute(
                &mut maj,
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                dev,
            )
        };
        let r2 = unsafe {
            cudarc::driver::sys::cuDeviceGetAttribute(
                &mut min,
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                dev,
            )
        };
        ensure!(
            r == cudarc::driver::sys::CUresult::CUDA_SUCCESS && r2 == cudarc::driver::sys::CUresult::CUDA_SUCCESS,
            "query compute capability failed"
        );
        Ok((maj, min))
}

impl Cuda {
    pub fn new(device: usize) -> Result<Self> {
        // Compile the kernels BEFORE creating/retaining the context: NVRTC's own driver calls (its
        // context management) left a stale current context on the thread, and the first upload into
        // the retained primary context then failed with CUDA_ERROR_OUT_OF_MEMORY (observed on the
        // 3090 / driver 570 + pip NVRTC 12.8). Compiling first keeps the thread context-free when
        // CudaContext::new retains the primary context.
        let (maj, min) = probe_compute_capability(device)?;
        ensure!(
            (maj, min) >= (7, 0),
            "the CUDA backend requires sm_70 or newer (Volta and later); found sm_{maj}{min}"
        );
        let arch = arch_str(maj, min);
        let module_bytes = module_bytes(arch)?;
        let ctx = CudaContext::new(device).context("CUDA init: no NVIDIA driver (libcuda.so)?")?;
        ctx.bind_to_thread()?;
        let name = ctx.name().unwrap_or_default();
        eprintln!("sdrsc: CUDA device {device}: {name} ({arch})");
        let module = ctx
            .load_module(Ptx::from_binary(module_bytes))
            .with_context(|| format!("load CUDA module for {arch}"))?;
        let mut fns = HashMap::new();
        for n in KERNELS {
            let f = module.load_function(n).with_context(|| format!("load kernel {n}"))?;
            fns.insert(n, f);
        }
        let stream = ctx.new_stream().context("create CUDA stream")?;
        Ok(Cuda(Arc::new(Inner {
            ctx,
            stream,
            fns,
            name,
            arch: arch.to_string(),
            wedged: std::sync::atomic::AtomicBool::new(false),
        })))
    }

    pub fn name(&self) -> &str {
        if self.0.wedged.load(std::sync::atomic::Ordering::Relaxed) {
            "cpu (cuda wedged)"
        } else {
            &self.0.name
        }
    }

    /// Debug: device -> host copy.
    pub fn memcpy_dtoh_pub(&self, src: &CudaSlice<f32>, dst: &mut [f32]) -> Result<()> {
        self.0.ctx.bind_to_thread()?;
        self.0.stream.memcpy_dtoh(src, dst)?;
        self.0.stream.synchronize()?;
        Ok(())
    }

    /// Debug: run one kernel and download every buffer (inputs + output), in argument order.
    pub fn run1_dump(
        &self,
        kernel: &'static str,
        ins: &[&[f32]],
        scalars: &[u64],
        out_len: usize,
        grid: u32,
        block: u32,
    ) -> Result<Vec<Vec<f32>>> {
        ensure!(!self.is_wedged(), "{kernel}: device wedged");
        self.0.ctx.bind_to_thread()?;
        let mut staged: Vec<CudaSlice<f32>> = Vec::with_capacity(ins.len() + 1);
        for d in ins {
            staged.push(self.0.stream.clone_htod(d.as_ref())?);
        }
        let out = self.0.stream.alloc_zeros::<f32>(out_len)?;
        let mut b = self.0.stream.launch_builder(self.f(kernel));
        for s in &staged {
            b.arg(s);
        }
        b.arg(&out);
        for s in scalars {
            b.arg(&*s);
        }
        let cfg = LaunchConfig { grid_dim: (grid.max(1), 1, 1), block_dim: (block.max(32), 1, 1), shared_mem_bytes: 0 };
        unsafe {
            b.launch(cfg)?;
        }
        self.0.stream.synchronize()?;
        let mut res = Vec::with_capacity(staged.len() + 1);
        for s in &staged {
            let mut h = vec![0.0f32; s.len()];
            self.0.stream.memcpy_dtoh(s, &mut h)?;
            res.push(h);
        }
        let mut h = vec![0.0f32; out_len];
        self.0.stream.memcpy_dtoh(&out, &mut h)?;
        res.push(h);
        Ok(res)
    }

    /// Upload an f32 slice to the device and keep the copy (the resident weight cache of the engine).
    pub fn upload_f32(&self, data: &[f32]) -> Result<CudaSlice<f32>> {
        self.0.ctx.bind_to_thread()?;
        self.0.stream.clone_htod(data).with_context(|| format!("upload {} floats", data.len()))
    }
    pub fn arch(&self) -> &str {
        &self.0.arch
    }
    pub fn is_wedged(&self) -> bool {
        self.0.wedged.load(std::sync::atomic::Ordering::Relaxed)
    }
    pub fn mark_wedged(&self) {
        self.0.wedged.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    fn f(&self, name: &str) -> &CudaFunction {
        &self.0.fns[name]
    }

    /// Bind the context to this thread (the raw driver calls need a current context).
    fn bind(&self) -> &CudaContext {
        // bind_to_thread is idempotent; the error state is checked by the next driver call.
        let _ = self.0.ctx.bind_to_thread();
        &self.0.ctx
    }

    /// Like `run1`, but the pointer arguments are given explicitly in the kernel's declared order:
    /// each is either `Arg::Host` (a host slice, uploaded per call) or `Arg::Resident` (a device
    /// buffer, borrowed — e.g. the engine's weight cache). The output buffer is appended after them,
    /// then the u64 scalars — matching kernels.cu's signatures.
    pub(crate) fn run1_with_bufs(
        &self,
        _trace: String,
        kernel: &'static str,
        args: &[Arg<'_>],
        scalars: &[u64],
        out_len: usize,
        grid: (u32, u32),
        block: u32,
        shared_mem_bytes: u32,
    ) -> Result<Vec<f32>> {
        ensure!(!self.is_wedged(), "{kernel}: device wedged");
        ensure!(out_len > 0, "{kernel}: empty output");
        self.0.ctx.bind_to_thread()?;
        // Stage the host operands; the resident buffers are borrowed, not copied.
        let mut staged: Vec<CudaSlice<f32>> = Vec::new();
        for a in args {
            if let Arg::Host(d) = a {
                staged.push(self.0.stream.clone_htod(d.as_ref()).with_context(|| format!("{kernel}: upload"))?);
            }
        }
        let out = self.0.stream.alloc_zeros::<f32>(out_len).with_context(|| format!("{kernel}: alloc out"))?;
        let mut b = self.0.stream.launch_builder(self.f(kernel));
        let mut si = 0;
        for a in args {
            match a {
                Arg::Host(_) => {
                    b.arg(&staged[si]);
                    si += 1;
                }
                Arg::Resident(r) => {
                    b.arg(*r);
                }
            }
        }
        b.arg(&out);
        for s in scalars {
            b.arg(&*s);
        }
        let cfg = LaunchConfig {
            grid_dim: (grid.0.max(1), grid.1.max(1), 1),
            block_dim: (block.max(32), 1, 1),
            shared_mem_bytes: shared_mem_bytes.max(0),
        };
        // SAFETY: the argument list matches kernels.cu's signatures; every buffer is alive across the launch.
        let launch = unsafe { b.launch(cfg) };
        if let Err(e) = launch {
            // A failed *launch* is host-side: a driver error here (e.g. a transient CUDA_ERROR on
            // one large grid submission) poisons nothing on the device, so do not let it wedge the
            // whole run — retry once, then report.
            let e = anyhow::Error::new(e).context(format!("launch {kernel} ({})", self.0.arch));
            if std::env::var_os("SDRSC_CUDA_RETRY").is_some() {
                eprintln!("sdrsc: cuda {kernel} launch failed ({e}); retrying once");
                unsafe { b.launch(cfg) }.map_err(|e2| anyhow::anyhow!("launch {kernel} retry: {e2}"))?;
            }
            return Err(e);
        }
        self.0.stream.synchronize().with_context(|| format!("kernel {kernel} failed"))?;
        let mut out_h = vec![0.0f32; out_len];
        self.0.stream.memcpy_dtoh(&out, &mut out_h)?;
        Ok(out_h)
    }

    pub(crate) fn run1(
        &self,
        kernel: &'static str,
        ins: &[&[f32]],
        scalars: &[u64],
        out_len: usize,
        grid: (u32, u32),
        block: u32,
    ) -> Result<Vec<f32>> {
        if std::env::var_os("SDRSC_CUDA_DEBUG").is_some() {
            let ins_lens: Vec<usize> = ins.iter().map(|d| d.len()).collect();
            eprintln!("sdrsc: cuda run1 {kernel}: ins={ins_lens:?} scalars={scalars:?} out={out_len} grid={grid:?} block={block}");
            for (i, d) in ins.iter().enumerate() {
                let nan = d.iter().filter(|v| v.is_nan()).count();
                eprintln!("sdrsc:   ins[{i}] ptr={:p} len={} nans={}/{} first4={:?}", d.as_ptr(), d.len(), nan, d.len(), &d[..4.min(d.len())]);
            }
            if ins_lens.iter().any(|&l| l > 100_000_000) {
                eprintln!("sdrsc: cuda run1 {kernel} HUGE: backtrace:", );
                let e = std::backtrace::Backtrace::force_capture();
                eprintln!("{e}");
            }
        }
        ensure!(!self.is_wedged(), "{kernel}: device wedged");
        ensure!(out_len > 0, "{kernel}: empty output");
        let ctx = self.0.ctx.clone();
        ctx.bind_to_thread()?;
        let mut bufs: Vec<CudaSlice<f32>> = Vec::with_capacity(ins.len() + 1);
        for d in ins {
            bufs.push(self.0.stream.clone_htod(d.as_ref()).with_context(|| format!("{kernel}: upload"))?);
        }
        bufs.push(self.0.stream.alloc_zeros::<f32>(out_len).with_context(|| format!("{kernel}: alloc out"))?);
        let mut b = self.0.stream.launch_builder(self.f(kernel));
        for s in &bufs {
            b.arg(s);
        }
        for s in scalars {
            b.arg(&*s);
        }
        // The output slice is the first one after the inputs (bufs[ins.len()]).
        let cfg = LaunchConfig {
            grid_dim: (grid.0.max(1), grid.1.max(1), 1),
            block_dim: (block.max(32), 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: the argument list matches kernels.cu's signatures (pointers as &CudaSlice<f32>,
        // scalars as u64); every buffer is alive across the launch.
        let dbg = std::env::var_os("SDRSC_CUDA_DEBUG").is_some();
        if dbg {
            // SDRSC_CUDA_TRACE=kernels.cu:line — every gemm call site, so the faulting call is
            // identifiable even when shapes repeat.
            if let Ok(loc) = std::env::var("SDRSC_CUDA_TRACE") {
                eprintln!("sdrsc: cuda trace {kernel} @ {loc}: grid={} ins={:?}", cfg.grid_dim.0,
                    ins.iter().map(|d| d.len()).collect::<Vec<_>>());
            }
            eprintln!(
                "sdrsc: cuda launch {kernel}: grid={} block={} ins={:?} scalars={:?} out={out_len}",
                cfg.grid_dim.0, cfg.block_dim.0, ins.iter().map(|d| d.len()).collect::<Vec<_>>(), scalars
            );
        }
        unsafe {
            b.launch(cfg)
                .with_context(|| format!("launch {kernel} ({})", self.0.arch))?;
        }
        cuda_sync_check(&format!("launch {kernel}"))?;
        self.0.stream.synchronize().with_context(|| format!("kernel {kernel} failed"))?;
        let mut out = vec![0.0f32; out_len];
        self.0.stream.memcpy_dtoh(&bufs[ins.len()], &mut out)?;
        Ok(out)
    }
}

/// The module bytes for `arch`: NVRTC-compiled at run time (feature `cuda-rtc`, or as a fallback when
/// no embedded cubin matches), or the embedded prebuilt one.
fn module_bytes(arch: &str) -> Result<Vec<u8>> {
    #[cfg(feature = "cuda-rtc")]
    {
        return rtc_module(arch);
    }
    #[cfg(not(feature = "cuda-rtc"))]
    {
        let _ = arch;
        embedded_module(arch)
    }
}

/// The embedded cubins, if any, by arch ("sm_86", ...). `tools/gen_cuda.sh` fills this list in.
#[cfg(not(feature = "cuda-rtc"))]
const EMBEDDED: &[(&str, &[u8])] = &[];

#[cfg(not(feature = "cuda-rtc"))]
fn embedded_module(arch: &str) -> Result<Vec<u8>> {
    if let Some((_, b)) = EMBEDDED.iter().find(|(a, _)| *a == arch) {
        return Ok(b.to_vec());
    }
    // No embedded cubin for this arch: try NVRTC (loaded by name — it may be installed even without
    // the build feature).
    if nvrtc::present() {
        eprintln!("sdrsc: no embedded cubin for {arch}, compiling with NVRTC (cached)");
        return rtc_module(arch);
    }
    anyhow::bail!(
        "no embedded CUDA module for {arch} and no NVRTC found; build with --features cuda-rtc, \
         add a cubin to src/cuda/bin/, or run tools/gen_cuda.sh"
    )
}

/// Compile `kernels.cu` for `arch` with NVRTC, reusing `<cache>/<hash>.cubin` when present. The cache
/// key covers (source, arch, NVRTC version, extra opts), as the reference's does.
///
/// Compiled in for both feature states: the `cuda-rtc` feature only decides whether it is the FIRST
/// choice; without the feature the embedded cubin wins and NVRTC is the fallback.
fn rtc_module(arch: &str) -> Result<Vec<u8>> {
    let src = include_str!("kernels.cu");
    // The kernel source is embedded at compile time; append a revision marker so a kernels.cu
    // change always rotates the cubin cache key (stale caches can never serve a mismatched module).
    let src = src.to_string() + "\n// sdrsc kernels.cu rev 6 (compile-time-HD attn entry points, right-sized gemm accumulators)\n";
    let tag = nvrtc::version()
        .map(|(maj, min)| format!("{maj}.{min} {}", nvrtc::extra_opts()))
        .unwrap_or_else(|| "unverified".to_string());
    let mut h = std::collections::hash_map::DefaultHasher::new();
    use std::hash::{Hash, Hasher};
    (&src, arch, &tag).hash(&mut h);
    let dir = std::env::var_os("HOME")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("."))
        .join(".cache")
        .join("sdrsc");
    let path = dir.join(format!("kernels-{}-{:016x}.cubin", arch, h.finish()));
    if let Ok(b) = std::fs::read(&path) {
        return Ok(b);
    }
    eprintln!("sdrsc: compiling CUDA kernels for {arch} with NVRTC (first run only)");
    let b = nvrtc::cubin(&src, arch)?;
    let _ = std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(&path, &b));
    Ok(b)
}