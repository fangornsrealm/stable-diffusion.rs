//! AMD HIP/ROCm backend for the sdrsc diffusion pipeline. The numerics mirror the CUDA kernels
//! (src/cuda/kernels.cu / src/hip/kernels.cu) one for one; this module is the HIP counterpart of
//! `src/cuda/mod.rs`, following the reference rustingstrata-intel `src/hip/` backend:
//!
//! - the HIP runtime (libamdhip64) is loaded by name with `libloading` — no ROCm headers, link flags
//!   or `hipcc` at build time;
//! - the kernels are compiled at run time with hiprtc (see `hiprtc.rs`) for the device's `gfx`
//!   target and the code object cached on disk;
//! - kernels take the operands as raw device pointers and the scalars as trailing 64-bit words, in
//!   the order the Rust host passes them — the same contract as the CUDA backend's run1();
//! - the architecture is read from the device (`hipGetDeviceProperties`'s `gcnArchName`), never
//!   hardcoded, so one binary runs on gfx908 / gfx942 / gfx1100 / gfx1151 (Strix Halo, ...) alike.
//!
//! A note on the environment: the ROCm libraries require a `libstdc++` newer than the one a
//! conda/venv base environment tends to put on `LD_LIBRARY_PATH`. If `libamdhip64` fails to load
//! from such a path, unset `LD_LIBRARY_PATH` (or point `SDRSC_HIP` at the library).

use anyhow::{Context, Result, bail};
use libloading::Library;
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::Arc;

pub mod hiprtc;

type Sym<T> = unsafe extern "C" fn(T) -> c_int;

/// One pointer argument of a kernel launch: a host slice (uploaded per call) or a resident device
/// buffer (borrowed, e.g. the weight cache). The order of these in `run1_with_bufs`'s `args` is the
/// kernel's declared pointer-argument order.
pub enum Arg<'a> {
    Host(&'a [f32]),
    Resident(DevBuf),
}

const KERNELS: [&str; 7] = ["gemm", "gelu", "silu_k", "silu_mul_k", "norm_rows", "lincomb", "attn"];
const MEMCPY_H2D: c_int = 1;
const MEMCPY_D2H: c_int = 2;

// `hipDeviceProp_t` is version-specific; leave room for a larger one and find the arch by shape.
const PROP_BUF: usize = 16 << 10;

/// The first `gfxNNNN`-looking string at a 4-byte offset in `bytes` (at least 6 characters, at most
/// 16), read only within `bytes`.
fn find_gfx(bytes: &[u8]) -> Option<String> {
    for i in (0..bytes.len()).step_by(4) {
        let w = &bytes[i..(i + 16).min(bytes.len())];
        if !w.starts_with(b"gfx") {
            continue;
        }
        let end = w.iter().position(|&b| b == 0 || !b.is_ascii_alphanumeric()).unwrap_or(w.len());
        if end < 6 {
            continue;
        }
        return String::from_utf8(w[..end].to_vec()).ok();
    }
    None
}

fn candidates(env: Option<String>, names: &[&str]) -> Vec<PathBuf> {
    if let Some(p) = env {
        return vec![PathBuf::from(p)];
    }
    let mut v = Vec::new();
    for s in names {
        v.push(PathBuf::from(s));
    }
    for root in ["/opt/rocm/lib", "/usr/lib/x86_64-linux-gnu", "/usr/local/lib"] {
        for s in names {
            v.push(PathBuf::from(root).join(s));
        }
    }
    v
}

struct Inner {
    // -- runtime (libamdhip64)
    set_device: unsafe extern "C" fn(c_int) -> c_int,
    device_name: unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int,
    get_props: unsafe extern "C" fn(*mut c_void, c_int) -> c_int,
    malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int,
    free: unsafe extern "C" fn(*mut c_void) -> c_int,
    memcpy: unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int,
    module_load: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int,
    function: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int,
    launch: unsafe extern "C" fn(
        *mut c_void,
        u32, u32, u32,
        u32, u32, u32,
        u32,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> c_int,
    error_string: unsafe extern "C" fn(c_int) -> *const c_char,
    // -- state
    name: String,
    arch: String,
    fns: HashMap<&'static str, *mut c_void>,
    wedged: std::sync::atomic::AtomicBool,
    _lib: &'static Library,
}

unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

/// A device buffer handle that is `Send` (raw pointers are not): wraps the pointer + its length.
#[derive(Clone, Copy)]
pub struct DevBuf {
    pub ptr: *mut c_void,
    pub len: usize,
}

impl DevBuf {
    pub fn new(ptr: *mut c_void, len: usize) -> Self {
        DevBuf { ptr, len }
    }
    pub fn ptr(&self) -> *mut c_void {
        self.ptr
    }
    pub fn len(&self) -> usize {
        self.len
    }
}

unsafe impl Send for DevBuf {}
unsafe impl Sync for DevBuf {}

#[derive(Clone)]
pub struct Hip(Arc<Inner>);

impl Hip {
    pub fn new(device: usize) -> Result<Self> {
        let want = candidates(
            std::env::var("SDRSC_HIP").ok(),
            &["libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"],
        );
        let mut tried = Vec::new();
        let lib_owned: Option<Library> = {
            let mut found: Option<Library> = None;
            for path in &want {
                match unsafe { Library::new(path) } {
                    Ok(l) => {
                        found = Some(l);
                        break;
                    }
                    Err(e) => tried.push(format!("{}: {e}", path.display())),
                }
            }
            found
        };
        let lib: &'static Library = match lib_owned {
            Some(l) => Box::leak(Box::new(l)),
            None => bail!("no HIP runtime (libamdhip64): {} — on systems with a conda/venv base \
                       environment, try unsetting LD_LIBRARY_PATH or setting SDRSC_HIP", tried.join("; ")),
        };
        // bind every symbol
        macro_rules! g {
            ($t:ty, $n:literal) => {
                unsafe {
                    let mut full = $n.as_bytes().to_vec();
                    full.push(0);
                    match lib.get::<$t>(full.as_slice()) {
                        Ok(p) => *p,
                        Err(e) => bail!("libamdhip64: no {} ({e})", $n),
                    }
                }
            };
        }
        let set_device: unsafe extern "C" fn(c_int) -> c_int = g!(unsafe extern "C" fn(c_int) -> c_int, "hipSetDevice");
        let device_name: unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int = g!(unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int, "hipDeviceGetName");
        let get_props: unsafe extern "C" fn(*mut c_void, c_int) -> c_int = g!(unsafe extern "C" fn(*mut c_void, c_int) -> c_int, "hipGetDeviceProperties");
        let malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int = g!(unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int, "hipMalloc");
        let free: unsafe extern "C" fn(*mut c_void) -> c_int = g!(unsafe extern "C" fn(*mut c_void) -> c_int, "hipFree");
        let memcpy: unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int = g!(unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int, "hipMemcpy");
        let module_load: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int = g!(unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int, "hipModuleLoadData");
        let function: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int = g!(unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int, "hipModuleGetFunction");
        type LaunchFn = unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32, u32, u32, u32, *mut c_void, *mut *mut c_void, *mut *mut c_void) -> c_int;
        let launch: LaunchFn = g!(LaunchFn, "hipModuleLaunchKernel");
        let error_string: unsafe extern "C" fn(c_int) -> *const c_char = g!(unsafe extern "C" fn(c_int) -> *const c_char, "hipGetErrorString");

        // device present?
        let device_count: unsafe extern "C" fn(*mut c_int) -> c_int = g!(unsafe extern "C" fn(*mut c_int) -> c_int, "hipGetDeviceCount");
        let mut ndev: c_int = 0;
        unsafe { device_count(&mut ndev) };
        anyhow::ensure!(ndev > (device as c_int), "HIP: no device {device} (found {ndev})");
        let r = unsafe { set_device(device as c_int) };
        if r != 0 {
            let s = unsafe { CStr::from_ptr(error_string(r)) };
            bail!("hipSetDevice: {}", s.to_string_lossy());
        }

        let mut name = [0 as c_char; 256];
        unsafe { device_name(name.as_mut_ptr(), 256, device as c_int) };
        let name = unsafe { CStr::from_ptr(name.as_ptr()) }.to_string_lossy().into_owned();

        // arch from the device property struct (found by shape, the struct is version-specific)
        let arch = if let Ok(a) = std::env::var("SDRSC_HIP_ARCH") {
            a
        } else {
            let mut buf = vec![0u8; PROP_BUF];
            let r = unsafe { get_props(buf.as_mut_ptr().cast(), device as c_int) };
            if r == 0 {
                if let Some(a) = find_gfx(&buf) {
                    a
                } else {
                    bail!("HIP: cannot read the device's gfx architecture; set SDRSC_HIP_ARCH (e.g. gfx1151)");
                }
            } else {
                bail!("HIP: hipGetDeviceProperties failed ({r}); set SDRSC_HIP_ARCH");
            }
        };

        // compile the kernels for this arch (cached on disk)
        let code = hiprtc::module(include_str!("kernels.cu"), "sdrsc", &arch)?;

        // load the module and resolve the kernels
        let mut module: *mut c_void = std::ptr::null_mut();
        let r = unsafe { module_load(&mut module, code.as_ptr().cast()) };
        if r != 0 {
            let s = unsafe { CStr::from_ptr(error_string(r)) };
            bail!("hipModuleLoadData: {}", s.to_string_lossy());
        }
        let mut fns = HashMap::new();
        for n in KERNELS {
            let mut f: *mut c_void = std::ptr::null_mut();
            let cn = std::ffi::CString::new(n).unwrap();
            let r = unsafe { function(&mut f, module, cn.as_ptr()) };
            if r != 0 || f.is_null() {
                bail!("hipModuleGetFunction({n}) failed: code {r}");
            }
            fns.insert(n, f);
        }
        eprintln!("sdrsc: HIP device {device}: {name} ({arch})");
        Ok(Hip(Arc::new(Inner {
            set_device,
            device_name,
            get_props,
            malloc,
            free,
            memcpy,
            module_load,
            function,
            launch,
            error_string,
            name,
            arch,
            fns,
            wedged: std::sync::atomic::AtomicBool::new(false),
            _lib: lib,
        })))
    }

    pub fn name(&self) -> &str {
        if self.0.wedged.load(std::sync::atomic::Ordering::Relaxed) {
            "cpu (hip wedged)"
        } else {
            &self.0.name
        }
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

    /// A device buffer of `n` f32 slots (host-visible for the debug download path).
    pub fn dev_buf(&self, n: usize) -> Result<*mut c_void> {
        let mut p: *mut c_void = std::ptr::null_mut();
        let r = unsafe { (self.0.malloc)(&mut p, n * 4) };
        check(self.0.error_string, r, "hipMalloc")?;
        Ok(p)
    }

    /// A resident f32 device buffer (the weight cache of the engine).
    pub fn upload_f32(&self, data: &[f32]) -> Result<DevBuf> {
        let p = self.dev_buf(data.len())?;
        let r = unsafe { (self.0.memcpy)(p, data.as_ptr().cast(), data.len() * 4, MEMCPY_H2D) };
        check(self.0.error_string, r, "hipMemcpy(H2D)")?;
        Ok(DevBuf::new(p, data.len()))
    }

    /// Download a device buffer to the host.
    pub fn download(&self, p: *mut c_void, n: usize, out: &mut [f32]) -> Result<()> {
        let r = unsafe { (self.0.memcpy)(out.as_mut_ptr().cast(), p, n * 4, MEMCPY_D2H) };
        check(self.0.error_string, r, "hipMemcpy(D2H)")?;
        Ok(())
    }

    fn f(&self, name: &str) -> *mut c_void {
        self.0.fns[name]
    }

    /// Launch kernel `name` with `grid` thread-blocks of `block` threads and `args` (device
    /// pointers) then `scalars` (u64 words), in the kernel's declared order. Synchronous on the
    /// default stream.
    pub fn launch(
        &self,
        name: &'static str,
        grid: u32,
        block: u32,
        args: &[*mut c_void],
        scalars: &[u64],
    ) -> Result<()> {
        if std::env::var_os("SDRSC_HIP_TRACE").is_some() {
            eprintln!("sdrsc: hip launch {name} grid={grid} block={block} args={:?} scalars={scalars:?}", args.iter().map(|a| *a as usize).collect::<Vec<_>>());
        }
        // The HIP `kernelParams` is a `void**` where each entry must *point to* the argument value
        // (not be the value itself). We stage the values, then `params[i]` is the address of the i-th
        // value — the same pattern as the reference backend (rustingstrata-intel src/hip/mod.rs:523).
        let mut vals: Vec<*mut c_void> = Vec::with_capacity(args.len() + scalars.len());
        for a in args {
            vals.push(*a);
        }
        for s in scalars {
            vals.push(*s as *mut c_void);
        }
        // params[i] (a `*mut c_void`) is the address of the i-th staged value; `params.as_mut_ptr()`
        // is then the `*mut *mut c_void` the HIP runtime expects for `kernelParams`.
        let mut params: Vec<*mut c_void> = {
            let base = vals.as_mut_ptr();
            (0..vals.len()).map(|i| unsafe { base.add(i) } as *mut c_void).collect()
        };
        let r = unsafe {
            (self.0.launch)(
                self.f(name),
                grid.max(1),
                1,
                1,
                block.max(32),
                1,
                1,
                0,
                std::ptr::null_mut(),
                if params.is_empty() {
                    std::ptr::null_mut()
                } else {
                    params.as_mut_ptr()
                },
                std::ptr::null_mut(),
            )
        };
        check(self.0.error_string, r, &format!("hipModuleLaunchKernel({name})"))?;
        if std::env::var_os("SDRSC_HIP_SYNC").is_some() {
            // Force a full device sync so a fault names THIS kernel instead of a later async one.
            let lib = self.0._lib;
            let mut full = b"hipDeviceSynchronize\0".to_vec();
            let sync: unsafe extern "C" fn() -> c_int =
                unsafe { *lib.get::<unsafe extern "C" fn() -> c_int>(full.as_slice())
                    .map_err(|e| anyhow::anyhow!("no hipDeviceSynchronize: {e}"))? };
            let code = unsafe { sync() };
            if code != 0 {
                let es = self.0.error_string;
                let s = unsafe { CStr::from_ptr((es)(code)) };
                bail!("{name}: hipDeviceSynchronize failed: {} ({code})", s.to_string_lossy());
            }
            if std::env::var_os("SDRSC_HIP_TRACE").is_some() {
                eprintln!("sdrsc: hip OK {name}");
            }
        }
        Ok(())
    }

    /// Upload inputs, run one kernel, copy the result out — the mirror of `Cuda::run1`.
    pub fn run1(
        &self,
        kernel: &'static str,
        ins: &[&[f32]],
        scalars: &[u64],
        out_len: usize,
        grid: u32,
        block: u32,
    ) -> Result<Vec<f32>> {
        ensure_len(out_len, kernel)?;
        let mut bufs: Vec<*mut c_void> = Vec::with_capacity(ins.len() + 1);
        for d in ins {
            let p = self.dev_buf(d.len()).with_context(|| format!("{kernel}: upload"))?;
            let r = unsafe { (self.0.memcpy)(p, d.as_ptr().cast(), d.len() * 4, MEMCPY_H2D) };
            check(self.0.error_string, r, &format!("{kernel}: H2D"))?;
            bufs.push(p);
        }
        let out = self.dev_buf(out_len).with_context(|| format!("{kernel}: alloc out"))?;
        bufs.push(out);
        self.launch(kernel, grid, block.max(32), &bufs, scalars)
            .with_context(|| format!("launch {kernel} ({})", self.0.arch))?;
        let mut out_h = vec![0.0f32; out_len];
        self.download(out, out_len, &mut out_h).with_context(|| format!("kernel {kernel} result"))?;
        for p in bufs {
            unsafe { (self.0.free)(p) };
        }
        Ok(out_h)
    }

    /// Like `run1`, but the pointer arguments are given explicitly in the kernel's declared order:
    /// each is either `Arg::Host` (a host slice, uploaded per call) or `Arg::Resident` (a device
    /// buffer, borrowed — e.g. the engine's weight cache). The output buffer is appended after them,
    /// then the u64 scalars — matching kernels.cu's signatures.
    pub fn run1_with_bufs(
        &self,
        kernel: &'static str,
        args: &[Arg<'_>],
        scalars: &[u64],
        out_len: usize,
        grid: u32,
        block: u32,
    ) -> Result<Vec<f32>> {
        ensure_len(out_len, kernel)?;
        let mut bufs: Vec<*mut c_void> = Vec::new();
        let mut staged: Vec<*mut c_void> = Vec::new();
        for a in args {
            match a {
                Arg::Host(d) => {
                    let p = self.dev_buf(d.len()).with_context(|| format!("{kernel}: upload"))?;
                    let r = unsafe { (self.0.memcpy)(p, d.as_ptr().cast(), d.len() * 4, MEMCPY_H2D) };
                    check(self.0.error_string, r, &format!("{kernel}: H2D"))?;
                    staged.push(p);
                    bufs.push(p);
                }
                Arg::Resident(p) => {
                    bufs.push(p.ptr());
                }
            }
        }
        let out = self.dev_buf(out_len).with_context(|| format!("{kernel}: alloc out"))?;
        bufs.push(out);
        self.launch(kernel, grid, block.max(32), &bufs, scalars)
            .with_context(|| format!("launch {kernel} ({})", self.0.arch))?;
        let mut out_h = vec![0.0f32; out_len];
        self.download(out, out_len, &mut out_h).with_context(|| format!("kernel {kernel} result"))?;
        unsafe { (self.0.free)(out) };
        for p in staged {
            unsafe { (self.0.free)(p) };
        }
        Ok(out_h)
    }
}

fn check(err_string: unsafe extern "C" fn(c_int) -> *const c_char, code: c_int, what: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let s = unsafe { CStr::from_ptr(err_string(code)) };
    bail!("{what}: {}", s.to_string_lossy());
}

fn ensure_len(out_len: usize, kernel: &str) -> Result<()> {
    anyhow::ensure!(out_len > 0, "{kernel}: empty output");
    Ok(())
}
