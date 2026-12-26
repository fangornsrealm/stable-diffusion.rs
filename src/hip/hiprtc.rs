//! hiprtc, loaded by name like `cuda/nvrtc.rs` loads NVRTC: no ROCm headers, link flags or `hipcc`
//! at build time. Compiles a kernel source string into an AMDGPU code object for a gfx target.
//!
//! The reference backend (rustingstrata-intel `src/hip/ffi.rs`) ships the whole thing — runtime,
//! hipblas and hiprtc — behind a single `libloading::Library`. sdrsc splits it: this module owns
//! hiprtc only, and `mod.rs` binds the HIP runtime (libamdhip64) the same way.

use anyhow::{Context, Result, bail};
use libloading::Library;
use std::ffi::{CStr, CString, c_char, c_int};
use std::path::PathBuf;
use std::sync::OnceLock;

pub type Program = *mut std::ffi::c_void;

const HIP_SUCCESS: c_int = 0;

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

struct HipRtc {
    version: unsafe extern "C" fn(*mut c_int, *mut c_int) -> c_int,
    create: unsafe extern "C" fn(
        *mut Program,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int,
    compile: unsafe extern "C" fn(Program, c_int, *const *const c_char) -> c_int,
    log_size: unsafe extern "C" fn(Program, *mut usize) -> c_int,
    log: unsafe extern "C" fn(Program, *mut c_char) -> c_int,
    code_size: unsafe extern "C" fn(Program, *mut usize) -> c_int,
    code: unsafe extern "C" fn(Program, *mut c_char) -> c_int,
    destroy: unsafe extern "C" fn(*mut Program) -> c_int,
    error_string: unsafe extern "C" fn(c_int) -> *const c_char,
    lib_path: PathBuf,
    _lib: Library,
}

static RTC: OnceLock<Result<HipRtc, String>> = OnceLock::new();

fn sym<T: Copy>(lib: &Library, name: &str) -> Option<T> {
    let mut full = name.as_bytes().to_vec();
    full.push(0);
    unsafe { lib.get::<T>(full.as_slice()).ok() }.map(|p| *p)
}

impl HipRtc {
    fn open() -> Result<HipRtc, String> {
        let want = candidates(std::env::var("SDRSC_HIPRTC").ok(), &["libhiprtc.so", "libhiprtc.so.7", "libhiprtc.so.6"]);
        let mut tried = Vec::new();
        for path in &want {
            let lib = match unsafe { Library::new(path) } {
                Ok(l) => l,
                Err(e) => {
                    tried.push(format!("{}: not loadable ({e})", path.display()));
                    continue
                }
            };
            unsafe {
                let r = HipRtc {
                    version: sym(&lib, "hiprtcVersion").ok_or_else(|| format!("{}: no hiprtcVersion", path.display()))?,
                    create: sym(&lib, "hiprtcCreateProgram").ok_or_else(|| format!("{}: no hiprtcCreateProgram", path.display()))?,
                    compile: sym(&lib, "hiprtcCompileProgram").ok_or_else(|| format!("{}: no hiprtcCompileProgram", path.display()))?,
                    log_size: sym(&lib, "hiprtcGetProgramLogSize").ok_or_else(|| format!("{}: no log size", path.display()))?,
                    log: sym(&lib, "hiprtcGetProgramLog").ok_or_else(|| format!("{}: no log", path.display()))?,
                    code_size: sym(&lib, "hiprtcGetCodeSize").ok_or_else(|| format!("{}: no code size", path.display()))?,
                    code: sym(&lib, "hiprtcGetCode").ok_or_else(|| format!("{}: no code", path.display()))?,
                    destroy: sym(&lib, "hiprtcDestroyProgram").ok_or_else(|| format!("{}: no destroy", path.display()))?,
                    error_string: sym(&lib, "hiprtcGetErrorString").ok_or_else(|| format!("{}: no error string", path.display()))?,
                    lib_path: path.clone(),
                    _lib: lib,
                };
                return Ok(r);
            }
        }
        Err(format!("no hiprtc: {}", tried.join(", ")))
    }

    pub fn version(&self) -> (i32, i32) {
        let (mut maj, mut min) = (0, 0);
        unsafe { (self.version)(&mut maj, &mut min) };
        (maj, min)
    }

    /// Directories holding `hip/hip_runtime.h`, named for the compiler.
    fn include_dirs(&self) -> Vec<PathBuf> {
        let mut v = Vec::new();
        for k in ["ROCM_PATH", "HIP_PATH"] {
            if let Some(p) = std::env::var_os(k) {
                v.push(PathBuf::from(p).join("include"));
            }
        }
        if let Some(dir) = self.lib_path.parent() {
            v.push(dir.join("../include"));
        }
        for p in ["/opt/rocm/include", "/usr/include", "/usr/local/include"] {
            v.push(PathBuf::from(p));
        }
        v.retain(|p| p.join("hip/hip_runtime.h").exists());
        v
    }

    /// Compile `src` to an AMDGPU code object for `arch` (`gfx1151`, ...).
    pub fn compile(&self, src: &str, name: &str, arch: &str) -> Result<Vec<u8>> {
        let csrc = CString::new(src).context("kernel source contains a NUL byte")?;
        let cname = CString::new(name)?;
        let mut prog: Program = std::ptr::null_mut();
        let r = unsafe { (self.create)(&mut prog, csrc.as_ptr(), cname.as_ptr(), 0, std::ptr::null(), std::ptr::null()) };
        bail_on(r, "hiprtcCreateProgram")?;
        let mut opts: Vec<CString> = vec![
            CString::new(format!("--offload-arch={arch}"))?,
            CString::new("-O3")?,
            CString::new("--std=c++17")?,
        ];
        for dir in self.include_dirs() {
            opts.push(CString::new(format!("-I{}", dir.display()))?);
        }
        let ptrs: Vec<*const c_char> = opts.iter().map(|o| o.as_ptr()).collect();
        let r = unsafe { (self.compile)(prog, ptrs.len() as c_int, ptrs.as_ptr()) };
        let mut logsize = 0usize;
        unsafe { (self.log_size)(prog, &mut logsize) };
        if logsize > 1 {
            let mut log = vec![0 as c_char; logsize];
            unsafe { (self.log)(prog, log.as_mut_ptr()) };
            let text = unsafe { CStr::from_ptr(log.as_ptr()) }.to_string_lossy();
            if r != HIP_SUCCESS {
                bail!("hiprtc ({arch}): {}\n{}", self.err(r), text.trim_end());
            }
            let text = text.trim_end();
            if !text.is_empty() {
                eprintln!("sdrsc: hiprtc {name} ({arch}): {text}");
            }
        } else if r != HIP_SUCCESS {
            bail!("hiprtc ({arch}): {}", self.err(r));
        }
        let mut n = 0usize;
        unsafe { (self.code_size)(prog, &mut n) };
        anyhow::ensure!(n > 0, "hiprtc produced no code for {arch}");
        let mut code_obj = vec![0 as c_char; n];
        let r = unsafe { (self.code)(prog, code_obj.as_mut_ptr()) };
        unsafe { (self.destroy)(&mut prog) };
        if r != HIP_SUCCESS {
            bail!("hiprtcGetCode: {}", self.err(r));
        }
        Ok(unsafe { std::slice::from_raw_parts(code_obj.as_ptr().cast::<u8>(), n) }.to_vec())
    }

    fn err(&self, code: c_int) -> String {
        let s = unsafe { (self.error_string)(code) };
        if s.is_null() {
            return format!("hiprtc error {code}");
        }
        unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
    }
}

fn bail_on(r: c_int, what: &str) -> Result<()> {
    if r == HIP_SUCCESS {
        return Ok(());
    }
    bail!("{what}: hiprtc code {r}")
}

/// hiprtc or an error naming what was missing.
pub fn get() -> Result<&'static HipRtc> {
    RTC.get_or_init(HipRtc::open).as_ref().map_err(|e| anyhow::anyhow!("{e}"))
}

/// Compile `src` for `arch`, reusing `<cache>/kernels-{arch}-{hash}.hsaco` when present.
pub fn module(src: &str, name: &str, arch: &str) -> Result<Vec<u8>> {
    let rtc = get()?;
    let (maj, min) = rtc.version();
    let tag = format!("{maj}.{min}");
    let mut h = std::collections::hash_map::DefaultHasher::new();
    use std::hash::{Hash, Hasher};
    (src, name, arch, &tag).hash(&mut h);
    let dir = std::env::var_os("HOME")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".cache")
        .join("sdrsc");
    let path = dir.join(format!("hip-{name}-{arch}-{:016x}.hsaco", h.finish()));
    if let Ok(b) = std::fs::read(&path) {
        return Ok(b);
    }
    eprintln!("sdrsc: compiling HIP kernels for {arch} with hiprtc {tag} (first run only)");
    let b = rtc.compile(src, name, arch)?;
    let _ = std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(&path, &b));
    Ok(b)
}
