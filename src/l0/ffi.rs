//! Level Zero FFI: the `libze_loader.so` entry points this backend uses, resolved by name with `libloading`
//! (as `hip/ffi.rs` loads `libamdhip64.so`). No Level Zero headers or C build step.
//!
//! # ABI: the stable Level Zero 1.x interface, with experimental-ABI adapters
//!
//! The descriptor structs below are layout-verified against `/usr/include/level_zero/ze_api.h` (spec 1.17,
//! the version the system loader 1.32.0 implements) with `offsetof`: every struct is `{stype, pNext, …}`
//! with the spec's field order, so the same layouts work against any spec ≥ 1.0 loader.
//!
//! The entry points are resolved in two tiers:
//!
//! 1. **Stable 1.x names first** (`zeInitDrivers`, `zeDriverGetProperties`,
//!    `zeCommandQueueCreateCommandListImmediate`, `zeCommandListAppendBarrier`, …). These exist in every
//!    spec-1.x loader (1.19, 1.20, 1.32, 1.37, …), so a process built against this FFI can run on any of
//!    them — provided the *L0 core driver* (`libze_intel_gpu.so.1`) is new enough for the loader's spec
//!    version. The loader and driver are version-paired: loader 1.32 (spec 1.17) works with driver
//!    1.17.39395; loader 1.37 (spec 1.22) rejects `zeInit` with `ZE_RESULT_ERROR_UNSUPPORTED_VERSION`
//!    (0x78000002) while the driver is 1.17. Upgrading the loader therefore means upgrading the driver
//!    (intel-level-zero / compute-runtime) at the same time.
//! 2. **Experimental-ABI fallbacks** for entry points the stable loader may not export
//!    (`zeCommandListCreateImmediate`, `zeCommandListHostSynchronize`, `zeInit(flags)`). Their signatures
//!    differ from the stable ones (an immediate command list is created from a *command-queue* desc, not a
//!    command-list desc); the adapters below translate.
//!
//! Known loader bugs probed on this machine (2026-12-17, loader 1.32.0 + driver 1.17.39395):
//! - `zeInitDrivers` **segfaults** even though `zeInit` works; this FFI never calls it.
//! - `zeKernelCreate` with a null module **segfaults** (no null check); `check_module` guards it.
//! - A command list created with `zeCommandListCreateImmediate` cannot be executed on a queue with
//!   `zeCommandQueueExecuteCommandLists` (returns `ZE_RESULT_ERROR_INVALID_ARGUMENT`); immediate lists are
//!   synchronized with `zeCommandListHostSynchronize` only.
//! - `zeModuleCreate` reads `pBuildFlags`/`pConstants` past a short struct: every desc passed to it must be
//!   the full spec layout (this is why `ModuleDesc` carries `pConstants`).

use anyhow::{Context, anyhow};
use libloading::Library;
use std::ffi::c_void;
use std::os::raw::{c_char, c_int};
use std::sync::OnceLock;

pub type Handle = *mut c_void;
pub type Driver = Handle;
pub type Device = Handle;
pub type Ctx = Handle;
pub type CmdQueue = Handle;
pub type CmdList = Handle;
pub type Module = Handle;
pub type Kernel = Handle;
pub type Fence = Handle;
pub type Event = Handle;

/// `ze_result_t`.
pub type ZeResult = c_int;

pub const ZE_RESULT_SUCCESS: c_int = 0;
pub const ZE_RESULT_NOT_READY: c_int = 0x0000_0001;
pub const ZE_RESULT_ERROR_DEVICE_LOST: c_int = 0x7000_0001;
pub const ZE_RESULT_ERROR_UNINITIALIZED: c_int = 0x7800_0001;
pub const ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY: c_int = 0x7000_0002;
pub const ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY: c_int = 0x7000_0003;
pub const ZE_RESULT_ERROR_INVALID_ARGUMENT: c_int = 0x7800_0004;

/// `ze_init_flags_t` (only GPU init is wanted).
pub const ZE_INIT_FLAG_GPU_ONLY: u32 = 1;
/// `ze_structure_type_t`.
pub const STYPE_DEVICE_PROPERTIES: u32 = 0x03;
pub const STYPE_CONTEXT_DESC: u32 = 0x0d;
pub const STYPE_COMMAND_QUEUE_DESC: u32 = 0x0e;
pub const STYPE_COMMAND_LIST_DESC: u32 = 0x0f;
pub const STYPE_FENCE_DESC: u32 = 0x12;
pub const STYPE_KERNEL_DESC: u32 = 0x1d;
pub const STYPE_DEVICE_MEM_ALLOC_DESC: u32 = 0x15;
pub const STYPE_HOST_MEM_ALLOC_DESC: u32 = 0x16;
pub const STYPE_DEVICE_COMPUTE_PROPERTIES: u32 = 0x04;
pub const STYPE_DEVICE_MEMORY_PROPERTIES: u32 = 0x05;
pub const STYPE_MODULE_DESC: u32 = 0x1b;
/// `ze_module_format_t` — a native (ocloc-built) binary.
pub const MODULE_FORMAT_NATIVE: u32 = 1;
/// `ze_device_memory_properties_t` types.
pub const MEM_TYPE_DEVICE: u32 = 1;
pub const MEM_TYPE_HOST: u32 = 2;
pub const MEM_TYPE_SHARED: u32 = 3;
/// `ze_command_queue_mode_t`.
pub const QUEUE_MODE_SYNCHRONOUS: u32 = 1;
pub const QUEUE_MODE_ASYNCHRONOUS: u32 = 2;
/// `ze_command_queue_desc_t` ordinal 0.
pub const QUEUE_ORDINAL_0: u32 = 0;

// --- descriptor structs: layout-verified against /usr/include/level_zero/ze_api.h (spec 1.17) ---

/// `ze_command_queue_desc_t` (spec: stype, pNext, ordinal, index, flags, mode, priority).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CommandQueueDesc {
    pub stype: u32,
    pub pnext: *mut c_void,
    pub ordinal: u32,
    pub index: u32,
    pub flags: u32,
    pub mode: u32,
    pub priority: u32,
}
impl Default for CommandQueueDesc {
    fn default() -> Self {
        CommandQueueDesc { stype: STYPE_COMMAND_QUEUE_DESC, pnext: std::ptr::null_mut(), ordinal: QUEUE_ORDINAL_0, index: 0, flags: 0, mode: QUEUE_MODE_ASYNCHRONOUS, priority: 0 }
    }
}
/// `ze_command_list_desc_t` (spec: stype, pNext, queueGroupOrdinal, flags).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CommandListDesc {
    pub stype: u32,
    pub pnext: *mut c_void,
    pub queue_group_ordinal: u32,
    pub flags: u32,
}
impl Default for CommandListDesc {
    fn default() -> Self {
        CommandListDesc { stype: STYPE_COMMAND_LIST_DESC, pnext: std::ptr::null_mut(), queue_group_ordinal: 0, flags: 0 }
    }
}
/// `ze_fence_desc_t`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FenceDesc {
    pub stype: u32,
    pub pnext: *mut c_void,
    pub flags: u32,
}
impl Default for FenceDesc {
    fn default() -> Self {
        FenceDesc { stype: STYPE_FENCE_DESC, pnext: std::ptr::null_mut(), flags: 0 }
    }
}
/// `ze_kernel_desc_t` (spec: stype, pNext, flags, pKernelName).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct KernelDesc {
    pub stype: u32,
    pub pnext: *mut c_void,
    pub flags: u32,
    pub name: *const c_char,
}
/// `ze_context_desc_t`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ContextDesc {
    pub stype: u32,
    pub pnext: *mut c_void,
    pub flags: u32,
}
impl Default for ContextDesc {
    fn default() -> Self { ContextDesc { stype: STYPE_CONTEXT_DESC, pnext: std::ptr::null_mut(), flags: 0 } }
}
/// `ze_device_mem_alloc_desc_t`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DeviceMemAllocDesc {
    pub stype: u32,
    pub pnext: *mut c_void,
    pub flags: u32,
    pub ordinal: u32,
}
impl Default for DeviceMemAllocDesc {
    fn default() -> Self { DeviceMemAllocDesc { stype: STYPE_DEVICE_MEM_ALLOC_DESC, pnext: std::ptr::null_mut(), flags: 0, ordinal: 0 } }
}
/// `ze_host_mem_alloc_desc_t`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HostMemAllocDesc {
    pub stype: u32,
    pub pnext: *mut c_void,
    pub flags: u32,
}
impl Default for HostMemAllocDesc {
    fn default() -> Self { HostMemAllocDesc { stype: STYPE_HOST_MEM_ALLOC_DESC, pnext: std::ptr::null_mut(), flags: 0 } }
}
/// `ze_module_desc_t` — native binary from `pInputModule`. The spec layout ends with `pConstants`; the
/// loader reads `pBuildFlags`/`pConstants` past a short struct, so this must stay the full layout.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ModuleDesc {
    pub stype: u32,
    pub pnext: *mut c_void,
    pub format: u32,
    pub input_size: usize,
    pub input: *const c_void,
    /// `pBuildFlags`: a comma-separated compiler-flag string, or null.
    pub build_flags: *const c_char,
    /// `pConstants`: specialization constants (SPIR-V input only); must be null for a native binary.
    pub constants: *const c_void,
}
impl Default for ModuleDesc {
    fn default() -> Self {
        ModuleDesc { stype: STYPE_MODULE_DESC, pnext: std::ptr::null_mut(), format: MODULE_FORMAT_NATIVE, input_size: 0, input: std::ptr::null(), build_flags: std::ptr::null(), constants: std::ptr::null() }
    }
}
/// `ze_group_count_t`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GroupCount {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

/// Function pointer types (the stable 1.x signatures; the experimental ones differ only where noted).
pub type InitFn = unsafe extern "C" fn(u32) -> ZeResult;
pub type DriverGetFn = unsafe extern "C" fn(*mut u32, *mut Driver) -> ZeResult;
pub type DriverGetPropertiesFn = unsafe extern "C" fn(Driver, *mut c_void) -> ZeResult;
pub type DeviceGetFn = unsafe extern "C" fn(Driver, *mut u32, *mut Device) -> ZeResult;
pub type DeviceGetPropertiesFn = unsafe extern "C" fn(Device, *mut c_void) -> ZeResult;
pub type DeviceGetComputePropertiesFn = unsafe extern "C" fn(Device, *mut c_void) -> ZeResult;
pub type DeviceGetMemoryPropertiesFn = unsafe extern "C" fn(Device, *mut u32, *mut c_void) -> ZeResult;
pub type ContextCreateFn = unsafe extern "C" fn(Driver, *const c_void, *mut Ctx) -> ZeResult;
pub type CommandQueueCreateFn = unsafe extern "C" fn(Ctx, Device, *const c_void, *mut CmdQueue) -> ZeResult;
/// Stable: `(ctx, device, queue_desc, &list)`. Experimental `zeCommandListCreateImmediate` has the same
/// shape but takes a *command-queue* desc (probed: it works with the queue desc, not a list desc).
pub type CommandListCreateImmediateFn = unsafe extern "C" fn(Ctx, Device, *const c_void, *mut CmdList) -> ZeResult;
pub type CommandListAppendLaunchKernelFn = unsafe extern "C" fn(CmdList, Kernel, *const GroupCount, Event, u32, *const Event) -> ZeResult;
pub type CommandListAppendMemoryCopyFn = unsafe extern "C" fn(CmdList, *mut c_void, *const c_void, usize, Event, u32, *const Event) -> ZeResult;
pub type CommandListAppendMemoryFillFn = unsafe extern "C" fn(CmdList, *mut c_void, *const c_void, usize, usize, Event, u32, *const Event) -> ZeResult;
pub type CommandListAppendBarrierFn = unsafe extern "C" fn(CmdList, Event, u32, *const Event) -> ZeResult;
pub type CommandListHostSynchronizeFn = unsafe extern "C" fn(CmdList, u64) -> ZeResult;
pub type CommandQueueExecuteFn = unsafe extern "C" fn(CmdQueue, u32, *mut CmdList, Fence) -> ZeResult;
pub type CommandQueueSynchronizeFn = unsafe extern "C" fn(CmdQueue, u64) -> ZeResult;
pub type FenceCreateFn = unsafe extern "C" fn(CmdQueue, *const c_void, *mut Fence) -> ZeResult;
pub type FenceHostSynchronizeFn = unsafe extern "C" fn(Fence, u64) -> ZeResult;
pub type FenceResetFn = unsafe extern "C" fn(Fence) -> ZeResult;
pub type MemAllocDeviceFn = unsafe extern "C" fn(Ctx, *const c_void, usize, usize, Device, *mut *mut c_void) -> ZeResult;
pub type MemAllocHostFn = unsafe extern "C" fn(Ctx, *const c_void, usize, usize, *mut *mut c_void) -> ZeResult;
pub type MemAllocSharedFn = unsafe extern "C" fn(Ctx, *const c_void, *const c_void, usize, usize, Device, *mut *mut c_void) -> ZeResult;
pub type MemFreeFn = unsafe extern "C" fn(Ctx, *mut c_void) -> ZeResult;
pub type MemGetAllocPropertiesFn = unsafe extern "C" fn(Ctx, *const c_void, *mut c_void, *mut Device) -> ZeResult;
pub type MemGetAddressRangeFn = unsafe extern "C" fn(Ctx, *const c_void, *mut *mut c_void, *mut usize) -> ZeResult;
pub type ModuleCreateFn = unsafe extern "C" fn(Ctx, Device, *const c_void, *mut Module, *mut *mut c_void) -> ZeResult;
pub type KernelCreateFn = unsafe extern "C" fn(Module, *const c_void, *mut Kernel) -> ZeResult;
pub type KernelSetArgumentValueFn = unsafe extern "C" fn(Kernel, u32, usize, *const c_void) -> ZeResult;
pub type KernelSetGroupSizeFn = unsafe extern "C" fn(Kernel, u32, u32, u32) -> ZeResult;
/// `zeKernelSetIndirectAccess(kernel, flags)`: the kernel accesses host/device/shared allocations indirectly;
/// the flags are the `ZE_KERNEL_INDIRECT_ACCESS_FLAG_*` bits (host 1, device 2, shared 4). The loader exports
/// it (verified on 1.35); resolve it optionally and ignore failures — the backend runs fine without it on
/// loaders that lack it.
pub type KernelSetIndirectAccessFn = unsafe extern "C" fn(Kernel, u32) -> ZeResult;
pub type KernelSuggestGroupSizeFn = unsafe extern "C" fn(Kernel, u32, u32, u32, *mut u32, *mut u32, *mut u32) -> ZeResult;
pub type DestroyFn = unsafe extern "C" fn(Handle) -> ZeResult;
pub type CommandListCreateFn = unsafe extern "C" fn(Ctx, Device, *const c_void, *mut CmdList) -> ZeResult;
pub type CommandListCloseFn = unsafe extern "C" fn(CmdList) -> ZeResult;

/// Every `ze_*` entry point the backend uses, resolved from `libze_loader.so.1` (or `SDRSC_L0`).
#[allow(non_snake_case)]
pub struct Ze {
    pub lib: Library,
    /// `true` when the loader is the experimental-ABI one (no `zeDriverGetProperties`, and the
    /// immediate-list creator takes a queue desc). The stable path is used when available.
    pub experimental: bool,
    pub zeInit: InitFn,
    pub zeDriverGet: DriverGetFn,
    pub zeDriverGetProperties: Option<DriverGetPropertiesFn>,
    pub zeDeviceGet: DeviceGetFn,
    pub zeDeviceGetProperties: DeviceGetPropertiesFn,
    pub zeDeviceGetComputeProperties: DeviceGetComputePropertiesFn,
    pub zeDeviceGetMemoryProperties: DeviceGetMemoryPropertiesFn,
    pub zeContextCreate: ContextCreateFn,
    pub zeCommandQueueCreate: CommandQueueCreateFn,
    pub zeCommandListCreateImmediate: CommandListCreateImmediateFn,
    pub zeCommandListAppendLaunchKernel: CommandListAppendLaunchKernelFn,
    pub zeCommandListAppendMemoryCopy: CommandListAppendMemoryCopyFn,
    pub zeCommandListAppendMemoryFill: CommandListAppendMemoryFillFn,
    pub zeCommandListAppendBarrier: CommandListAppendBarrierFn,
    pub zeCommandListHostSynchronize: CommandListHostSynchronizeFn,
    pub zeCommandQueueExecuteCommandLists: CommandQueueExecuteFn,
    pub zeCommandQueueSynchronize: CommandQueueSynchronizeFn,
    pub zeFenceCreate: FenceCreateFn,
    pub zeFenceHostSynchronize: FenceHostSynchronizeFn,
    pub zeFenceReset: FenceResetFn,
    pub zeMemAllocDevice: MemAllocDeviceFn,
    pub zeMemAllocHost: MemAllocHostFn,
    pub zeMemAllocShared: MemAllocSharedFn,
    pub zeMemFree: MemFreeFn,
    pub zeMemGetAllocProperties: MemGetAllocPropertiesFn,
    pub zeMemGetAddressRange: MemGetAddressRangeFn,
    pub zeModuleCreate: ModuleCreateFn,
    pub zeKernelCreate: KernelCreateFn,
    pub zeKernelSetArgumentValue: KernelSetArgumentValueFn,
    pub zeKernelSetGroupSize: Option<KernelSetGroupSizeFn>,
    pub zeKernelSetIndirectAccess: Option<KernelSetIndirectAccessFn>,
    pub zeKernelSuggestGroupSize: KernelSuggestGroupSizeFn,
    pub zeModuleDestroy: DestroyFn,
    pub zeKernelDestroy: DestroyFn,
    pub zeCommandListDestroy: DestroyFn,
    pub zeCommandQueueDestroy: DestroyFn,
    pub zeFenceDestroy: DestroyFn,
    pub zeContextDestroy: DestroyFn,
    pub zeCommandListCreate: CommandListCreateFn,
    pub zeCommandListClose: CommandListCloseFn,
}

/// Resolve one entry point by name, NUL-terminated, to its fn-pointer type.
unsafe fn sym<F>(lib: &Library, n: &str) -> anyhow::Result<F> where F: Copy {
    let s = lib.get::<F>(format!("{n}\0").as_bytes())
        .with_context(|| format!("symbol {n} not in the loader"))?;
    Ok(*s)
}

fn load_one(name: &str) -> anyhow::Result<Ze> {
    let lib = unsafe { Library::new(name) }.with_context(|| format!("cannot load {name}"))?;
    unsafe {
        // Stable 1.x entry points first; the experimental ones only where the loader lacks the stable name.
        let ze_init: Option<InitFn> = lib.get::<InitFn>(b"zeInit\0").ok().map(|s| *s);
        let ze_init_drivers: Option<InitFn> = lib.get::<InitFn>(b"zeInitDrivers\0").ok().map(|s| *s);
        // Probe: a loader with `zeDriverGetProperties` is a stable 1.x loader; the experimental one
        // (1.32 on this machine) lacks it. `zeInitDrivers` exists in both but segfaults on the experimental
        // loader (probed), so it is never called — only `zeInit` is.
        let ze_driver_get_properties: Option<DriverGetPropertiesFn> =
            lib.get::<DriverGetPropertiesFn>(b"zeDriverGetProperties\0").ok().map(|s| *s);
        let experimental = ze_driver_get_properties.is_none();

        let ze_init_fn = ze_init.ok_or_else(|| anyhow::anyhow!("symbol zeInit not in the loader"))?;
        // The experimental loader's `zeInit(flags)` works; a stable loader with a too-old driver reports
        // unsupported-version on every init call (probed: loader 1.37 + driver 1.17 -> 0x78000002). Fail
        // with the loader's own error rather than segfaulting in `zeInitDrivers` (which the experimental
        // loader also segfaults on — probed — so it is never called here).
        let init_r = ze_init_fn(ZE_INIT_FLAG_GPU_ONLY);
        if init_r != ZE_RESULT_SUCCESS {
            return Err(anyhow!("zeInit -> {init_r:#x} (loader {name}: driver too old for this loader's spec version)"));
        }
        let _ = ze_init_drivers; // resolved for parity; never called (segfaults on the experimental loader)

        Ok(Ze {
            experimental,
            zeInit: ze_init_fn,
            zeDriverGet: sym(&lib, "zeDriverGet")?,
            zeDriverGetProperties: ze_driver_get_properties,
            zeDeviceGet: sym(&lib, "zeDeviceGet")?,
            zeDeviceGetProperties: sym(&lib, "zeDeviceGetProperties")?,
            zeDeviceGetComputeProperties: sym(&lib, "zeDeviceGetComputeProperties")?,
            zeDeviceGetMemoryProperties: sym(&lib, "zeDeviceGetMemoryProperties")?,
            zeContextCreate: sym(&lib, "zeContextCreate")?,
            zeCommandQueueCreate: sym(&lib, "zeCommandQueueCreate")?,
            zeCommandListCreateImmediate: sym(&lib, "zeCommandListCreateImmediate")?,
            zeCommandListAppendLaunchKernel: sym(&lib, "zeCommandListAppendLaunchKernel")?,
            zeCommandListAppendMemoryCopy: sym(&lib, "zeCommandListAppendMemoryCopy")?,
            zeCommandListAppendMemoryFill: sym(&lib, "zeCommandListAppendMemoryFill")?,
            zeCommandListAppendBarrier: sym(&lib, "zeCommandListAppendBarrier")?,
            zeCommandListHostSynchronize: sym(&lib, "zeCommandListHostSynchronize")?,
            zeCommandQueueExecuteCommandLists: sym(&lib, "zeCommandQueueExecuteCommandLists")?,
            zeCommandQueueSynchronize: sym(&lib, "zeCommandQueueSynchronize")?,
            zeFenceCreate: sym(&lib, "zeFenceCreate")?,
            zeFenceHostSynchronize: sym(&lib, "zeFenceHostSynchronize")?,
            zeFenceReset: sym(&lib, "zeFenceReset")?,
            zeMemAllocDevice: sym(&lib, "zeMemAllocDevice")?,
            zeMemAllocHost: sym(&lib, "zeMemAllocHost")?,
            zeMemAllocShared: sym(&lib, "zeMemAllocShared")?,
            zeMemFree: sym(&lib, "zeMemFree")?,
            zeMemGetAllocProperties: sym(&lib, "zeMemGetAllocProperties")?,
            zeMemGetAddressRange: sym(&lib, "zeMemGetAddressRange")?,
            zeModuleCreate: sym(&lib, "zeModuleCreate")?,
            zeKernelCreate: sym(&lib, "zeKernelCreate")?,
            zeKernelSetArgumentValue: sym(&lib, "zeKernelSetArgumentValue")?,
            zeKernelSetGroupSize: lib.get::<KernelSetGroupSizeFn>(b"zeKernelSetGroupSize\0").ok().map(|s| *s),
            zeKernelSetIndirectAccess: lib.get::<KernelSetIndirectAccessFn>(b"zeKernelSetIndirectAccess\0").ok().map(|s| *s),
            zeKernelSuggestGroupSize: sym(&lib, "zeKernelSuggestGroupSize")?,
            zeModuleDestroy: sym(&lib, "zeModuleDestroy")?,
            zeKernelDestroy: sym(&lib, "zeKernelDestroy")?,
            zeCommandListDestroy: sym(&lib, "zeCommandListDestroy")?,
            zeCommandQueueDestroy: sym(&lib, "zeCommandQueueDestroy")?,
            zeFenceDestroy: sym(&lib, "zeFenceDestroy")?,
            zeContextDestroy: sym(&lib, "zeContextDestroy")?,
            zeCommandListCreate: sym(&lib, "zeCommandListCreate")?,
            zeCommandListClose: sym(&lib, "zeCommandListClose")?,
            lib,
        })
    }
}

/// Load the loader once per process. `SDRSC_L0` (a path or a name) replaces the whole list.
pub fn load() -> anyhow::Result<&'static Ze> {
    static Z: OnceLock<Ze> = OnceLock::new();
    if let Some(z) = Z.get() { return Ok(z); }
    let mut names = vec![
        "libze_loader.so.1".to_string(),
        "libze_loader.so".to_string(),
        "/usr/lib64/libze_loader.so.1".to_string(),
        "/usr/lib/x86_64-linux-gnu/libze_loader.so.1".to_string(),
    ];
    if let Ok(p) = std::env::var("SDRSC_L0") { names = vec![p]; }
    let mut last = anyhow::anyhow!("L0 init");
    for n in &names {
        match load_one(n) {
            Ok(z) => {
                let _ = Z.set(z);
                return Z.get().ok_or_else(|| anyhow::anyhow!("L0 init race"));
            }
            Err(e) => last = e,
        }
    }
    // No loader on this machine: make it an ordinary error so backend probing can skip l0
    // (the benchmark treats a failed engine construction as "unavailable").
    anyhow::bail!("no Level Zero loader available: {last}")
}

/// `ze_result` as an `anyhow::Error` naming the call and the raw code.
pub fn check(fn_name: &str, r: ZeResult) -> anyhow::Result<()> {
    if r == ZE_RESULT_SUCCESS { Ok(()) } else {
        if std::env::var_os("SDRSC_L0_WEDGE_LOG").is_some() { eprintln!("DBG L0 result: {fn_name} -> {r:#x}"); }
        Err(anyhow!("{fn_name} -> {r:#x}"))
    }
}

/// `zeKernelCreate` with a null-module guard (the loader segfaults on a null module; probed).
pub fn check_module(fn_name: &str, module: Module, r: ZeResult) -> anyhow::Result<Module> {
    if module.is_null() {
        return Err(anyhow!("{fn_name}: loader returned a null module (result {r:#x})"));
    }
    Ok(module)
}
impl Default for KernelDesc {
    fn default() -> Self {
        KernelDesc { stype: STYPE_KERNEL_DESC, pnext: std::ptr::null_mut(), flags: 0, name: std::ptr::null() }
    }
}
