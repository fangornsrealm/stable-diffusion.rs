//! Intel Arc Level Zero tensor engine (Battlemage). Adapted from the rustingstrata-intel L0 backend:
//! same experimental-ABI FFI, shared-USM memory model, immediate command list + HostSynchronize, and
//! ocloc-built native kernels embedded with `include_bytes!` (`src/l0/bin/sd_bmg.bin`).
//!
//! The engine exposes dense f32 tensor ops used by the diffusion pipeline: `gemm`, `norm_rows`, `gelu`,
//! `silu`, `silu_mul`, `attn`, `scale`, `lincomb`, `add_scaled`. Every op is a single kernel launch on
//! shared memory; the host writes weights/inputs directly (memcpy) and the kernel reads the same pointer.

pub mod ffi;

use anyhow::{Context, Result, ensure, anyhow};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

static SD_BIN: &[u8] = include_bytes!("bin/sd_bmg.bin");

/// One shared (host-writable, device-visible) allocation. Dropping it frees the memory.
#[derive(Clone)]
pub struct Buf {
    l0: L0,
    ptr: *mut c_void,
    len: usize,
}

impl Buf {
    pub fn ptr(&self) -> *mut c_void { self.ptr }
    pub fn addr(&self) -> u64 { self.ptr as u64 }
    pub fn len(&self) -> usize { self.len }
    /// Host-visible slice (shared USM: the kernel sees the same address).
    ///
    /// # Safety
    /// Caller must not race kernel execution against this view.
    pub unsafe fn slice_mut(&self) -> &mut [f32] {
        std::slice::from_raw_parts_mut(self.ptr as *mut f32, self.len / 4)
    }
    pub unsafe fn slice(&self) -> &[f32] {
        std::slice::from_raw_parts(self.ptr as *const f32, self.len / 4)
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        if self.l0.0.wedged.load(std::sync::atomic::Ordering::Relaxed) {
            return; // device lost: freeing would crash; leak instead
        }
        let ze = self.l0.0.ze;
        unsafe { (ze.zeMemFree)(self.l0.0.context, self.ptr) };
    }
}

struct Kernel { module: ffi::Module, kernel: ffi::Kernel }

struct Inner {
    ze: &'static ffi::Ze,
    #[allow(dead_code)]
    device: ffi::Device,
    /// Set once the loader wedges the device (`DEVICE_LOST`); after that no L0 call is safe, including
    /// frees — the handles are leaked instead (the device is gone; the process is about to fall back to CPU).
    wedged: std::sync::atomic::AtomicBool,
    context: ffi::Ctx,
    queue: ffi::CmdQueue,
    list: ffi::CmdList,
    #[allow(dead_code)]
    fence: ffi::Fence,
    name: String,
    total_mem: usize,
    kernels: Mutex<HashMap<&'static str, Kernel>>,
}

unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

#[derive(Clone)]
pub struct L0(Arc<Inner>);

impl L0 {
    pub fn new(device: usize) -> Result<Self> {
        let ze = ffi::load()?;
        unsafe {
            ffi::check("zeInit", (ze.zeInit)(ffi::ZE_INIT_FLAG_GPU_ONLY))?;
            let mut nd = 0u32;
            ffi::check("zeDriverGet", (ze.zeDriverGet)(&mut nd, std::ptr::null_mut()))?;
            ensure!(nd > 0, "no L0 driver");
            let mut arr: [ffi::Driver; 16] = [std::ptr::null_mut(); 16];
            let mut cnt = 16u32;
            ffi::check("zeDriverGet", (ze.zeDriverGet)(&mut cnt, arr.as_mut_ptr()))?;
            let drivers = &mut arr[..cnt as usize];
            // Prefer an Intel GPU driver (vendor 0x8086) over validation/system-manageability layers.
            let vendor_id = |d: ffi::Driver| -> u32 {
                let mut props = [0u8; 64];
                if let Some(f) = ze.zeDriverGetProperties {
                    if f(d, props.as_mut_ptr() as *mut c_void) == ffi::ZE_RESULT_SUCCESS {
                        return u32::from_le_bytes(props[24..28].try_into().unwrap());
                    }
                }
                0
            };
            let driver = drivers.iter().copied()
                .find(|&d| vendor_id(d) == 0x8086)
                .unwrap_or(drivers[0]);
            let mut dev_arr: [ffi::Device; 16] = [std::ptr::null_mut(); 16];
            let mut cnt = 16u32;
            ffi::check("zeDeviceGet", (ze.zeDeviceGet)(driver, &mut cnt, dev_arr.as_mut_ptr()))?;
            let mut gpus: [ffi::Device; 16] = [std::ptr::null_mut(); 16];
            let mut ng = 0usize;
            for d in &mut dev_arr[..cnt as usize] {
                let mut p = [0u8; 384];
                if (ze.zeDeviceGetProperties)(*d, p.as_mut_ptr() as *mut c_void) == ffi::ZE_RESULT_SUCCESS
                    && u32::from_le_bytes([p[16], p[17], p[18], p[19]]) == 1 {
                    gpus[ng] = *d;
                    ng += 1;
                }
            }
            ensure!(ng > 0, "no GPU device under the L0 driver");
            ensure!(device < ng, "device index {device} out of range ({ng} GPUs)");
            let dev = gpus[device];
            let mut props = [0u8; 384];
            ffi::check("zeDeviceGetProperties", (ze.zeDeviceGetProperties)(dev, props.as_mut_ptr() as *mut c_void))?;
            let name_len = props[112..368].iter().position(|&b| b == 0).unwrap_or(256);
            let name = String::from_utf8_lossy(&props[112..112 + name_len]).into_owned();
            let mut total_mem = 0usize;
            let mut nm = 8u32;
            let mut mp = [[0u8; 128]; 8];
            for s in mp.iter_mut() { s[..4].copy_from_slice(&0x05u32.to_le_bytes()); }
            if (ze.zeDeviceGetMemoryProperties)(dev, &mut nm, mp.as_mut_ptr() as *mut c_void) == ffi::ZE_RESULT_SUCCESS {
                for i in 0..nm as usize {
                    total_mem += u64::from_le_bytes(mp[i][32..40].try_into().unwrap()) as usize;
                }
            }
            let mem_mib = total_mem / (1 << 20);
            eprintln!("sdrsc: L0 device {name}, {mem_mib} MiB");

            let mut context = std::ptr::null_mut();
            ffi::check("zeContextCreate", (ze.zeContextCreate)(driver, (&ffi::ContextDesc::default() as *const _ as *const c_void), &mut context))?;
            let mut queue = std::ptr::null_mut();
            let qdesc = ffi::CommandQueueDesc::default();
            ffi::check("zeCommandQueueCreate", (ze.zeCommandQueueCreate)(context, dev, (&qdesc as *const _ as *const c_void), &mut queue))?;
            let mut list = std::ptr::null_mut();
            ffi::check("zeCommandListCreateImmediate", (ze.zeCommandListCreateImmediate)(context, dev, (&qdesc as *const _ as *const c_void), &mut list))?;
            // Verbatim as the rustingstrata backend: a fence is created after the queue, always.
            let mut fence = std::ptr::null_mut();
            ffi::check("zeFenceCreate", (ze.zeFenceCreate)(queue, (&ffi::FenceDesc::default() as *const _ as *const c_void), &mut fence))?;

            let inner = Arc::new(Inner { ze, device: dev, wedged: std::sync::atomic::AtomicBool::new(false), context, queue, list, fence, name, total_mem, kernels: Mutex::new(HashMap::new()) });
            Ok(L0(inner))
        }
    }

    pub fn name(&self) -> &str { &self.0.name }

    /// Mark the device as lost so no further L0 call (including frees) is attempted.
    pub fn mark_wedged(&self) {
        self.0.wedged.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn is_wedged(&self) -> bool {
        self.0.wedged.load(std::sync::atomic::Ordering::Relaxed)
    }
    pub fn total_mem(&self) -> usize { self.0.total_mem }

    fn sync(&self) -> Result<()> {
        unsafe {
            let r = (self.0.ze.zeCommandListHostSynchronize)(self.0.list, u64::MAX);
            ffi::check("zeCommandListHostSynchronize", r)
        }
    }

    /// A zeroed shared buffer.
    /// A **device** buffer (zeMemAllocDevice). The rustingstrata L0 backend documents that the shared
    /// (`zeMemAllocShared`) path is what kills the process on the L0 1.18 driver (the driver drops the
    /// writes of every workgroup but the first from a kernel-written shared buffer's host view), so data
    /// buffers are device memory moved with explicit ordered copies.
    pub fn alloc_zeroed(&self, elems: usize) -> Result<Buf> {
        let bytes = (elems * 4).max(1);
        ensure!(bytes <= self.0.total_mem || bytes > 0, "alloc too large");
        // **Shared** (zeMemAllocShared) buffers, as the rustingstrata reference uses by default.
        // Probed on this machine (loader 1.32 / driver 1.17.39395, examples/l0_wedge_mode): the
        // *device*-memory path (zeMemAllocDevice) wedges the GPU with DEVICE_LOST (0x70000001, a real
        // engine hang per dmesg) whenever the total in-flight allocation is small (≲ 8 KiB); the
        // shared path never wedged at any size (64 B .. 16 KiB x 5 runs each). SDRSC_L0_DEVALLOC=1
        // restores the device path for A/B.
        let dev = std::env::var_os("SDRSC_L0_DEVALLOC").is_some();
        unsafe {
            let mut p = std::ptr::null_mut();
            let d = ffi::DeviceMemAllocDesc::default();
            let dp = &d as *const _ as *const c_void;
            if dev {
                ffi::check("zeMemAllocDevice", (self.0.ze.zeMemAllocDevice)(
                    self.0.context, dp, bytes, 256, self.0.device, &mut p))?;
            } else {
                let mut h = ffi::HostMemAllocDesc::default();
                let hp = &h as *const _ as *const c_void;
                ffi::check("zeMemAllocShared", (self.0.ze.zeMemAllocShared)(
                    self.0.context, dp, hp, bytes, 256, self.0.device, &mut p))?;
            }
            ensure!(!p.is_null(), "alloc returned null");
            // Zero verbatim as the rustingstrata backend does: ONE AppendMemoryFill of the whole
            // buffer, then a HostSynchronize. (An earlier version copied zeros in 4 KiB chunks; the
            // many appended copies per allocation are what wedged the loader with DEVICE_LOST.)
            let z = [0u8; 1];
            ffi::check("zeCommandListAppendMemoryFill", (self.0.ze.zeCommandListAppendMemoryFill)(
                self.0.list, p, z.as_ptr() as *const c_void, 1, bytes, std::ptr::null_mut(), 0, std::ptr::null_mut()))?;
            self.sync()?;
            Ok(Buf { l0: self.clone(), ptr: p, len: elems })
        }
    }

    /// A device buffer with initial contents copied from the host (host -> device, ordered).
    pub fn upload(&self, data: &[f32]) -> Result<Buf> {
        let mut b = self.alloc_zeroed(data.len())?;
        unsafe {
            ffi::check("zeCommandListAppendMemoryCopy", (self.0.ze.zeCommandListAppendMemoryCopy)(
                self.0.list, b.ptr, data.as_ptr() as *const c_void, data.len() * 4, std::ptr::null_mut(), 0, std::ptr::null()))?;
            self.sync()?;
        }
        Ok(b)
    }

    /// Copy a device buffer's contents back to the host (device -> host, ordered).
    pub fn download(&self, b: &Buf, out: &mut [f32]) -> Result<()> {
        ensure!(out.len() <= b.len, "download {} > buffer {}", out.len(), b.len);
        unsafe {
            ffi::check("zeCommandListAppendMemoryCopy", (self.0.ze.zeCommandListAppendMemoryCopy)(
                self.0.list, out.as_mut_ptr() as *mut c_void, b.ptr, out.len() * 4, std::ptr::null_mut(), 0, std::ptr::null()))?;
            self.sync()?;
        }
        Ok(())
    }

    fn kernel(&self, name: &'static str) -> Result<ffi::Kernel> {
        // Verbatim as the rustingstrata backend's kernel(): cache lookup, then create.
        {
            let ks = self.0.kernels.lock().unwrap();
            if let Some(k) = ks.get(name) {
                return Ok(k.kernel);
            }
        }
        // Do NOT hold the kernels Mutex across zeModuleCreate: the rustingstrata backend documents
        // that the experimental loader's zeModuleCreate corrupts memory if a Rust mutex is held
        // across it, and holding it here wedged the device with DEVICE_LOST on the first launch of
        // every kernel (probed: hold -> hang/DEVICE_LOST 3/3, no lock -> 200/200 launches ok).
        let ze = self.0.ze;
        unsafe {
            let mut md = ffi::ModuleDesc::default();
            md.input_size = SD_BIN.len();
            md.input = SD_BIN.as_ptr() as *const c_void;
            let mut module = std::ptr::null_mut();
            let mut log: *mut c_void = std::ptr::null_mut();
            let r = (ze.zeModuleCreate)(self.0.context, self.0.device, (&md as *const _ as *const c_void), &mut module, &mut log);
            ffi::check("zeModuleCreate", r)?;
            ffi::check_module("zeModuleCreate", module, r)?;
            let cname = std::ffi::CString::new(name)?;
            let mut kd = ffi::KernelDesc::default();
            kd.name = cname.as_ptr();
            let mut kernel = std::ptr::null_mut();
            ffi::check("zeKernelCreate", (ze.zeKernelCreate)(module, (&kd as *const _ as *const c_void), &mut kernel))?;
            // 256-thread workgroups, matching the kernels' expectations. The reference checks the
            // result; do the same.
            if let Some(f) = ze.zeKernelSetGroupSize {
                ffi::check("zeKernelSetGroupSize", f(kernel, 256, 1, 1))?;
            }
            // Verbatim as the reference: tell the driver the kernel accesses host/device/shared
            // allocations through the pointers pushed with zeKernelSetArgumentValue, always.
            if let Some(set_ind) = ze.zeKernelSetIndirectAccess {
                let r = unsafe { set_ind(kernel, 1 | 2 | 4) };
                if r != ffi::ZE_RESULT_SUCCESS && std::env::var_os("SDRSC_L0_WEDGE_LOG").is_some() {
                    eprintln!("DBG zeKernelSetIndirectAccess({name}) -> {r:#x}");
                }
            }
            let mut ks = self.0.kernels.lock().unwrap_or_else(|e| e.into_inner());
            ks.insert(name, Kernel { module, kernel });
            Ok(kernel)
        }
    }

    /// Launch one kernel. `args` are (arg_index, u64-bytes) pairs: pointers and little-endian scalars,
    /// exactly the kernel's declared parameter order (index = position among pointers/scalars in order).
    pub fn run(&self, name: &'static str, args: &[(u32, u64)], groups: [usize; 3]) -> Result<()> {
        let kernel = self.kernel(name)?;
        self.set_args(kernel, args)?;
        unsafe {
            let gc = ffi::GroupCount { x: groups[0] as u32, y: groups[1] as u32, z: groups[2] as u32 };
            ffi::check("zeCommandListAppendLaunchKernel", (self.0.ze.zeCommandListAppendLaunchKernel)(
                self.0.list, kernel, &gc, std::ptr::null_mut(), 0, std::ptr::null()))?;
            self.sync()
        }
    }

    fn set_args(&self, kernel: ffi::Kernel, args: &[(u32, u64)]) -> Result<()> {
        unsafe {
            for &(i, v) in args {
                // The width the kernel declares: pointers 8, u32/float scalars 4 (the reference's
                // set_arg takes the width per argument; here args are untyped u64s, so the value
                // itself decides — a pointer never fits in 4 bytes, a scalar always does).
                let bytes = if v > u32::MAX as u64 { 8 } else { 4 };
                let mut b = [0u8; 8];
                b[..bytes].copy_from_slice(&v.to_le_bytes()[..bytes]);
                let r = (self.0.ze.zeKernelSetArgumentValue)(kernel, i as u32, bytes, b.as_ptr() as *const c_void);
                ffi::check("zeKernelSetArgumentValue", r)?;
            }
        }
        Ok(())
    }
}

impl Drop for L0 {
    fn drop(&mut self) {
        // Like the rustingstrata reference backend, this leaks every handle on drop: the process-global
        // loader (dlopen'd, refcounted) tears down driver state when the *last* handle in the process is
        // destroyed, and a second L0 instance in the same process then segfaults in zeKernelDestroy on
        // its way out (probed deterministically with examples/l0_stress: two engines -> SIGSEGV in the
        // driver; the reference never destroys handles and never crashes). Leaking the context/queue/list
        // keeps the driver state alive for the process's lifetime; a wedged device leaks too (as before).
        if self.0.wedged.load(std::sync::atomic::Ordering::Relaxed) {
            return; // device lost: freeing would crash; leak instead
        }
    }
}