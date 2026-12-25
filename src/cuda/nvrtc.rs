//! NVRTC (the CUDA runtime compiler), loaded by name with `libloading` — the same trick as the L0
//! backend's `src/l0/ffi.rs` and the reference rustingstrata-intel's `src/cuda/nvrtc.rs`: cudarc's
//! own NVRTC binding fixes its library name list to one CUDA version at build time, while `libnvrtc.so`
//! covers every toolkit on Linux.
//!
//! Used as the fallback that turns `src/cuda/kernels.cu` into a cubin at run time (cached on disk);
//! the `cuda-rtc` feature makes it the primary source instead. No NVRTC anywhere is not fatal: a build
//! with an embedded cubin (src/cuda/bin/) never needs it.

use anyhow::{Context, bail};
use libloading::Library;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

type Prog = *mut c_void;

struct Nvrtc {
    version: unsafe extern "C" fn(*mut c_int, *mut c_int) -> c_int,
    create: unsafe extern "C" fn(*mut Prog, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> c_int,
    compile: unsafe extern "C" fn(Prog, c_int, *const *const c_char) -> c_int,
    log_size: unsafe extern "C" fn(Prog, *mut usize) -> c_int,
    log: unsafe extern "C" fn(Prog, *mut c_char) -> c_int,
    cubin_size: unsafe extern "C" fn(Prog, *mut usize) -> c_int,
    cubin: unsafe extern "C" fn(Prog, *mut c_char) -> c_int,
    destroy: unsafe extern "C" fn(*mut Prog) -> c_int,
    _lib: Library,
}

/// Library names and paths to try, in order. `SDRSC_NVRTC` (a path or a name) replaces the whole list.
pub fn candidates() -> Vec<PathBuf> {
    if let Some(p) = std::env::var_os("SDRSC_NVRTC") {
        return vec![p.into()];
    }
    let mut v: Vec<PathBuf> = ["libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.alt.so"]
        .into_iter()
        .map(PathBuf::from)
        .collect();
    // Toolkit roots the bare names might live under: CUDA_HOME / CUDA_PATH, the folder above nvcc on
    // PATH, /usr/local/cuda*, /opt/cuda*, ~/cuda*.
    let mut roots: Vec<PathBuf> = ["CUDA_HOME", "CUDA_PATH"]
        .iter()
        .filter_map(|k| std::env::var_os(k))
        .map(PathBuf::from)
        .collect();
    if let Some(p) = std::env::var_os("PATH") {
        roots.extend(
            std::env::split_paths(&p)
                .filter(|d| d.join("nvcc").is_file())
                .filter_map(|d| d.parent().map(Path::to_path_buf)),
        );
    }
    for (dir, prefix) in [
        (Some(PathBuf::from("/usr/local")), "cuda"),
        (Some(PathBuf::from("/opt")), "cuda"),
        (std::env::var_os("HOME").map(PathBuf::from), "cuda"),
    ] {
        let Some(dir) = dir else { continue };
        if let Ok(rd) = std::fs::read_dir(&dir) {
            roots.extend(
                rd.flatten()
                    .map(|e| e.path())
                    .filter(|p| p.is_dir() && p.file_name().map(|n| n.to_string_lossy().starts_with(prefix)).unwrap_or(false)),
            );
        }
    }
    for root in roots {
        for dir in ["lib64", "lib", "targets/x86_64-linux/lib"] {
            for so in ["libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.alt.so"] {
                v.push(root.join(dir).join(so));
            }
        }
    }
    v.extend(pip_nvrtc_candidates());
    v.dedup();
    v
}

/// The pip-installed NVIDIA wheels ship the runtime NVRTC (nvidia-cuda-nvrtc-cu12 / -cu13): scan the
/// user site-packages trees and the virtual environments on the machine (a venv prefix is recognised
/// by its `bin/` + `lib/python3*` layout).
fn pip_nvrtc_candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut sp_roots: Vec<PathBuf> = Vec::new();
    if let Some(home) = std::env::var_os("HOME") {
        sp_roots.push(std::path::Path::new(&home).join(".local/lib"));
    }
    sp_roots.push(PathBuf::from("/usr/lib"));
    sp_roots.push(PathBuf::from("/usr/lib64"));
    for root in sp_roots {
        collect_site_packages_nvidia(&root, &mut out);
    }
    // Virtual environments: under $HOME (project-local venvs, .venvs, …), /opt and /usr/local.
    let mut prefixes: Vec<PathBuf> = Vec::new();
    if let Some(home) = std::env::var_os("HOME") {
        for sub in [".venvs", "virtualenvs", ".virtualenvs", ".local/share"] {
            prefixes.push(std::path::Path::new(&home).join(sub));
        }
        if let Ok(rd) = std::fs::read_dir(&home) {
            prefixes.extend(rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()));
        }
    }
    prefixes.push(PathBuf::from("/opt"));
    prefixes.push(PathBuf::from("/usr/local"));
    for prefix_dir in prefixes {
        let Ok(rd) = std::fs::read_dir(&prefix_dir) else { continue };
        for e in rd.flatten() {
            let prefix = e.path();
            if !prefix.join("bin").is_dir() {
                continue;
            }
            let Ok(libtrees) = std::fs::read_dir(prefix.join("lib")) else { continue };
            for tree in libtrees.flatten().filter(|e| e.file_name().to_string_lossy().starts_with("python")) {
                collect_site_packages_nvidia(&tree.path().join("site-packages"), &mut out);
            }
        }
    }
    out
}

/// Collect every `libnvrtc*` under `<site-packages>/nvidia/*/lib{,64}`.
fn collect_site_packages_nvidia(sp: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(sp.join("nvidia")) else { return };
    for pkg in rd.flatten() {
        for dir in ["lib", "lib64"] {
            let d = pkg.path().join(dir);
            let Ok(rd) = std::fs::read_dir(&d) else { continue };
            out.extend(
                rd.flatten()
                    .map(|f| f.path())
                    .filter(|p| p.file_name().map(|n| n.to_string_lossy().starts_with("libnvrtc")).unwrap_or(false)),
            );
        }
    }
}

/// A pip wheel's CUDA include directory (the headers NVRTC needs: cuda_runtime.h & friends). The
/// nvidia wheels lay it out as site-packages/nvidia/cuda_runtime/include/; from any candidate lib
/// path, walk up to the `nvidia` dir and look in its wheel siblings.
fn pip_include_dir() -> Option<PathBuf> {
    candidates()
        .into_iter()
        .filter(|p| p.is_absolute())
        .filter_map(|p| {
            // libnvrtc sits in <...>/nvidia/<wheel>/lib|include; find the `nvidia` ancestor.
            let mut dir = Some(p.as_path());
            while let Some(d) = dir {
                if d.file_name().map(|n| n == "nvidia").unwrap_or(false) {
                    let cand = d.join("cuda_runtime").join("include");
                    if cand.join("cuda_runtime.h").is_file() {
                        return Some(cand);
                    }
                    // Some wheels ship include/ inside the cuda_nvrtc wheel itself.
                    for wheel in ["cuda_nvrtc", "cuda_runtime", "cuda_compiler_nv"] {
                        let cand = d.join(wheel).join("include");
                        if cand.join("cuda_runtime.h").is_file() {
                            return Some(cand);
                        }
                    }
                    return None;
                }
                dir = d.parent();
            }
            None
        })
        .next()
}

/// `None` when no candidate loads or one of the needed symbols is missing.
fn open(path: &Path) -> Option<Nvrtc> {
    unsafe {
        let lib = Library::new(path).ok()?;
        Some(Nvrtc {
            version: *lib.get(b"nvrtcVersion\0").ok()?,
            create: *lib.get(b"nvrtcCreateProgram\0").ok()?,
            compile: *lib.get(b"nvrtcCompileProgram\0").ok()?,
            log_size: *lib.get(b"nvrtcGetProgramLogSize\0").ok()?,
            log: *lib.get(b"nvrtcGetProgramLog\0").ok()?,
            cubin_size: *lib.get(b"nvrtcGetCUBINSize\0").ok()?,
            cubin: *lib.get(b"nvrtcGetCUBIN\0").ok()?,
            destroy: *lib.get(b"nvrtcDestroyProgram\0").ok()?,
            _lib: lib,
        })
    }
}

fn lib() -> Option<&'static Nvrtc> {
    static LIB: OnceLock<Option<Nvrtc>> = OnceLock::new();
    LIB.get_or_init(|| candidates().iter().find_map(|p| open(p))).as_ref()
}

pub fn present() -> bool {
    lib().is_some()
}

/// The loaded NVRTC's version, `None` when no library loads. Device-free: no driver call.
pub fn version() -> Option<(i32, i32)> {
    let (mut major, mut minor) = (0, 0);
    (unsafe { (lib()?.version)(&mut major, &mut minor) } == 0).then_some((major, minor))
}

/// The error for a machine with no usable NVRTC: names what was searched.
pub fn missing() -> anyhow::Error {
    anyhow::anyhow!(
        "the CUDA NVRTC library was not found ({} candidates tried, first: {}); install the CUDA \
         toolkit or its NVRTC package, set SDRSC_NVRTC to the library file, or use a build that \
         embeds src/cuda/bin/*.cubin",
        candidates().len(),
        candidates().first().map(|p| p.display().to_string()).unwrap_or_default()
    )
}

/// `SDRSC_NVRTC_OPTS`: extra NVRTC options, space-separated. Part of the cubin cache key.
pub fn extra_opts() -> String {
    std::env::var("SDRSC_NVRTC_OPTS").unwrap_or_default()
}

/// Compile `src` to a cubin for `arch` (e.g. "sm_86").
pub fn cubin(src: &str, arch: &str) -> anyhow::Result<Vec<u8>> {
    compile(src, arch)
}

/// Test hook: compile an arbitrary source string.
pub fn nvrtc_compile_for_test(src: &str, arch: &str) -> anyhow::Result<Vec<u8>> {
    compile(src, arch)
}

fn compile(src: &str, arch: &str) -> anyhow::Result<Vec<u8>> {
    let n = lib().ok_or_else(missing)?;
    let src = CString::new(src)?;
    let mut opts = vec![
        CString::new(format!("--gpu-architecture={arch}"))?,
        CString::new("-std=c++17")?,
    ];
    // The CUDA headers: SDRSC_CUDA_INCLUDE wins, else a pip wheel's include/ next to the NVRTC we
    // loaded (nvidia/cuda_nvrtc/.../lib -> nvidia/cuda_runtime/.../include or .../targets/*/include).
    if let Ok(inc) = std::env::var("SDRSC_CUDA_INCLUDE") {
        opts.push(CString::new(format!("--include-directory={inc}"))?);
    } else if let Some(inc) = pip_include_dir() {
        opts.push(CString::new(format!("-I{}", inc.display()))?);
    }
    for o in extra_opts().split_whitespace() {
        opts.push(CString::new(o)?);
    }
    if std::env::var_os("SDRSC_CUDA_DEBUG").is_some() {
        eprintln!("sdrsc: nvrtc opts: {:?} include={:?}", opts.iter().map(|o| o.to_string_lossy().into_owned()).collect::<Vec<_>>(), pip_include_dir());
    }
    let ptrs: Vec<*const c_char> = opts.iter().map(|o| o.as_ptr()).collect();
    let ok = |r: c_int, what: &str| {
        if r == 0 {
            Ok(())
        } else {
            Err(anyhow::anyhow!("{what} failed: NVRTC error {r}"))
        }
    };
    unsafe {
        let mut prog: Prog = std::ptr::null_mut();
        ok((n.create)(&mut prog, src.as_ptr(), std::ptr::null(), 0, std::ptr::null(), std::ptr::null()), "nvrtcCreateProgram")?;
        let out = (|| {
            let r = (n.compile)(prog, ptrs.len() as c_int, ptrs.as_ptr());
            if r != 0 {
                let mut len = 0;
                let mut log = vec![0u8; if (n.log_size)(prog, &mut len) == 0 { len.max(1) } else { 1 }];
                (n.log)(prog, log.as_mut_ptr() as *mut c_char);
                let log = CStr::from_bytes_until_nul(&log)
                    .map(|l| l.to_string_lossy().into_owned())
                    .unwrap_or_default();
                bail!("NVRTC compile of kernels.cu failed: NVRTC error {r}\n{log}");
            }
            let mut len = 0;
            ok((n.cubin_size)(prog, &mut len), "nvrtcGetCUBINSize")?;
            let mut b = vec![0u8; len];
            ok((n.cubin)(prog, b.as_mut_ptr() as *mut c_char), "nvrtcGetCUBIN")?;
            Ok(b)
        })();
        (n.destroy)(&mut prog);
        out.context("NVRTC")
    }
}