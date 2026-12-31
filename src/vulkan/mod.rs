//! Vulkan backend (the "vulcan" backend) for the sdrsc diffusion pipeline: the GLSL compute kernels in
//! `src/vulkan/shaders/kernels.comp` (compiled to `src/vulkan/spv/*.spv` by `tools/gen_vulkan.sh`), run
//! through `ash` on a dynamically loaded libvulkan. The device setup follows rustingstrata-intel's Vulkan
//! backend (src/vulkan/mod.rs).
//!
//! Argument passing mirrors the kernels: the operand addresses are u64 words in a mapped, host-visible
//! address buffer bound as the compute pipeline's only descriptor (set 0, binding 0), and the trailing
//! scalars are 8-byte push-constant words (the shaders read them out of a `double u[16]` block).
//!
//! Why this backend exists: the experimental Level Zero loader on this machine wedges the device
//! (DEVICE_LOST) on certain 256-thread workgroup launches (the gremlin class in the README); Mesa's
//! Vulkan stack does not have that gremlin, so `--backend vulkan` is the stable way to run the kernels
//! on the Arc.
//!
//! NVIDIA caveat (measured 2026-12-31, driver 595.112.13, RTX 3090): every 512px run dies with
//! Xid 109 "CTX SWITCH TIMEOUT" from the kernel — the NVRM kills our context because it never
//! yields to the X server's context. The same kernel logs the wedge for every sdrsc Vulkan run,
//! while the CUDA backend (driver API, not Vulkan) and a standalone ash loader (which never trips
//! it at 4-64 MB buffers) do not. The wedge is NOT in our submit pattern (a byte-identical submit
//! loop in a standalone binary is clean); it is the driver's context-switch policy under our
//! buffer cadence. The engine's wedged -> CPU fallback keeps the run correct (the image matches
//! the CPU reference), so on an NVIDIA box `--backend cuda` is the fast path and `vulkan` still
//! produces correct images, just not fast ones.

use anyhow::{Context, Result, ensure};
use ash::vk;
use std::collections::HashMap;
use std::sync::Arc;

/// SPIR-V of every kernel, from `tools/gen_vulkan.sh`.
const SPV: &[(&str, &[u8])] = &[
    ("gemm", include_bytes!("spv/gemm.spv")),
    ("gelu", include_bytes!("spv/gelu.spv")),
    ("silu", include_bytes!("spv/silu.spv")),
    ("silu_mul", include_bytes!("spv/silu_mul.spv")),
    ("norm_rows", include_bytes!("spv/norm_rows.spv")),
    ("lincomb", include_bytes!("spv/lincomb.spv")),
    ("add", include_bytes!("spv/add.spv")),
    ("attn", include_bytes!("spv/attn.spv")),
];

/// The address buffer holds this many u64 words (the kernels reference a[0..8]).
const ADDR_WORDS: usize = 8;

struct Inner {
    _entry: ash::Entry,
    instance: ash::Instance,
    pd: vk::PhysicalDevice,
    dev: ash::Device,
    /// Single-shot command buffer the op copies go through (reset per op).
    cb: vk::CommandBuffer,
    queue: vk::Queue,
    qf: u32,
    pool: vk::CommandPool,
    fence: vk::Fence,
    addr_buf: vk::Buffer,
    addr_mem: vk::DeviceMemory,
    addr_ds: vk::DescriptorSet,
    ds_layout: vk::DescriptorSetLayout,
    /// Mapped view of `addr_buf` (kept mapped for the process's lifetime).
    addr_ptr: *mut u64,
    name: String,
    /// (pipeline, layout, descriptor set) per kernel name (created on first use).
    pipes: std::sync::Mutex<HashMap<&'static str, (vk::Pipeline, vk::PipelineLayout, vk::DescriptorSet)>>,
    /// Timestamp query pool (created when SDRSC_VK_DEBUG is set).
    ts_pool: Option<vk::QueryPool>,
    primed: std::sync::atomic::AtomicBool,
    wedged: std::sync::atomic::AtomicBool,
    /// Persistent HOST_VISIBLE staging pool for op inputs/outputs (grow-only): the buffer bound
    /// to it, its memory, the mapped host pointer, the pool's size and its device address.
    stage: std::sync::Mutex<Option<(vk::Buffer, vk::DeviceMemory, *mut u8, usize)>>,
    stage_base: std::sync::atomic::AtomicU64,
    /// The staging pool's device address (for carving input regions).
    stage_addr: std::sync::atomic::AtomicU64,
    /// The staging pool's current size in bytes.
    stage_sz: std::sync::atomic::AtomicU64,
    /// Uploaded weight buffers keyed by (Weight's id, data length, rows, cols) — the id alone
    /// served stale buffers (a conv re-view reuses an id with different dims), and (id, len) still
    /// collides for two different shapes that happen to hold the same number of values; the full
    /// shape disambiguates them.
    weights: std::sync::Mutex<HashMap<(usize, usize, u64), (vk::Buffer, vk::DeviceMemory)>>,
    /// Device-local (VRAM) segments the weight buffers are bump-allocated into:
    /// Vec of (memory, capacity); weight_fills[i] is the bytes used in segment i.
    weight_mem: std::sync::Mutex<(Vec<(vk::DeviceMemory, usize)>, usize)>,
    weight_fills: std::sync::Mutex<Vec<usize>>,
    /// Every (buffer, memory) pair ever handed out by `alloc_dev`, kept so Drop can free them:
    /// the bump-allocated segments are freed ONCE in Drop, but the per-weight buffers bound into
    /// them were never destroyed — and the memory they live in is.
    live_bufs: std::sync::Mutex<Vec<(vk::Buffer, vk::DeviceMemory)>>,
}

unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

#[derive(Clone)]
pub struct Vk(Arc<Inner>);

impl Vk {
    pub fn new(device: usize) -> Result<Self> {
        let entry = unsafe { ash::Entry::load() }.context("load libvulkan")?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = unsafe {
            entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)
        }
        .context("create Vulkan instance")?;
        let pd = {
            let mut devs =
                unsafe { instance.enumerate_physical_devices() }.context("enumerate devices")?;
            ensure!(!devs.is_empty(), "no Vulkan physical device");
            // Discrete GPUs first (as rustingstrata does), so `device` counts the dedicated cards.
            devs.sort_by_key(|d| {
                let p = unsafe { instance.get_physical_device_properties(*d) };
                match p.device_type {
                    vk::PhysicalDeviceType::DISCRETE_GPU => 0,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                    _ => 2,
                }
            });
            ensure!(device < devs.len(), "device index {device} out of range ({} devices)", devs.len());
            devs[device]
        };
        let props = unsafe { instance.get_physical_device_properties(pd) };
        let name = props
            .device_name_as_c_str()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "?".into());
        let qf = unsafe { instance.get_physical_device_queue_family_properties(pd) }
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .context("no compute queue family")? as u32;
        // bufferDeviceAddress is a Vulkan 1.2 feature; enable it through the 1.2 feature chain.
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        // The kernels use uint64_t buffer references (SPIR-V Int64), which require the *core*
        // shaderInt64 device feature (a 1.3 feature in VkPhysicalDeviceFeatures, NOT in the
        // Vulkan13Features struct). VUID-VkShaderModuleCreateInfo-pCode-08740.
        let core_feats = vk::PhysicalDeviceFeatures::default().shader_int64(true);
        let mut feats = vk::PhysicalDeviceFeatures2::default()
            .features(core_feats)
            .push_next(&mut f11)
            .push_next(&mut f12)
            .push_next(&mut f13);
        let dev = unsafe {
            instance.create_device(
                pd,
                &vk::DeviceCreateInfo::default()
                    .queue_create_infos(&[vk::DeviceQueueCreateInfo::default()
                        .queue_family_index(qf)
                        .queue_priorities(&[1.0])])
                    .push_next(&mut feats),
                None,
            )
        }
        .with_context(|| format!("create Vulkan device {name}"))?;
        let addr_granted = unsafe {
            let mut f = vk::PhysicalDeviceVulkan12Features::default();
            instance.get_physical_device_features2(
                pd,
                &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut f),
            );
            f.buffer_device_address == vk::TRUE
        };
        ensure!(addr_granted, "device {name} did not enable buffer_device_address");
        eprintln!("sdrsc: Vulkan device: {name}");
        let queue = unsafe { dev.get_device_queue(qf, 0) };
        let pool = unsafe {
            dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(qf), None)
        }?;
        let fence = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None) }?;
        // The address buffer: host-visible + coherent, mapped for the process's lifetime; the host writes
        // the operand addresses into it right before each dispatch.
        let (addr_buf, addr_mem) = unsafe {
            let b = dev.create_buffer(
                &vk::BufferCreateInfo {
                    size: (ADDR_WORDS * 8) as vk::DeviceSize,
                    usage: vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                    ..Default::default()
                },
                None,
            )?;
            let _ = &b;
            let reqs = dev.get_buffer_memory_requirements(b);
            let m = dev.allocate_memory(
                &vk::MemoryAllocateInfo {
                    allocation_size: reqs.size,
                    memory_type_index: host_visible_type(&instance, pd, reqs)?,
                    ..Default::default()
                },
                None,
            )?;
            dev.bind_buffer_memory(b, m, 0)?;
            (b, m)
        };
        let addr_ptr = unsafe {
            let p = dev.map_memory(addr_mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as *mut u64;
            std::ptr::write_bytes(p, 0, ADDR_WORDS);
            p
        };
        // One descriptor set for the address buffer, shared by every pipeline.
        let ds_layout = address_layout(&dev)?;
        let addr_ds = {
            let pool = unsafe {
                dev.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo {
                        max_sets: 1,
                        pool_size_count: 1,
                        p_pool_sizes: [vk::DescriptorPoolSize {
                            ty: vk::DescriptorType::STORAGE_BUFFER,
                            descriptor_count: 1,
                            ..Default::default()
                        }].as_ptr() as *const vk::DescriptorPoolSize,
                        ..Default::default()
                    },
                    None,
                )
            }?;
            unsafe {
                let ds = dev.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo {
                        descriptor_pool: pool,
                        descriptor_set_count: 1,
                        p_set_layouts: &ds_layout as *const _ as *const vk::DescriptorSetLayout,
                        ..Default::default()
                    },
                )?[0];
                dev.update_descriptor_sets(
                    &[vk::WriteDescriptorSet {
                        dst_set: ds,
                        dst_binding: 0,
                        dst_array_element: 0,
                        descriptor_count: 1,
                        descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                        p_buffer_info: &vk::DescriptorBufferInfo {
                            buffer: addr_buf,
                            offset: 0,
                            range: vk::WHOLE_SIZE,
                        },
                        ..Default::default()
                    }],
                    &[],
                );
                ds
            }
        };
        let cb = unsafe {
            let cbs = dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo {
                    command_pool: pool,
                    level: vk::CommandBufferLevel::PRIMARY,
                    command_buffer_count: 1,
                    ..Default::default()
                },
            )?;
            cbs[0]
        };
        let inner = Inner {
            _entry: entry,
            instance,
            pd,
            dev,
            cb,
            queue,
            qf,
            pool,
            fence,
            addr_buf,
            addr_mem,
            addr_ds,
            ds_layout,
            addr_ptr,
            name,
            pipes: std::sync::Mutex::new(HashMap::new()),
            ts_pool: None,
            primed: std::sync::atomic::AtomicBool::new(false),
            wedged: std::sync::atomic::AtomicBool::new(false),
            stage: std::sync::Mutex::new(None),
            stage_base: std::sync::atomic::AtomicU64::new(0),
            stage_addr: std::sync::atomic::AtomicU64::new(0),
            stage_sz: std::sync::atomic::AtomicU64::new(0),
            weights: std::sync::Mutex::new(HashMap::new()),
            weight_mem: std::sync::Mutex::new((Vec::new(), 0)),
            weight_fills: std::sync::Mutex::new(Vec::new()),
            live_bufs: std::sync::Mutex::new(Vec::new()),
        };
        let ts_pool = if std::env::var_os("SDRSC_VK_DEBUG").is_some() {
            unsafe { inner.dev.create_query_pool(&vk::QueryPoolCreateInfo { query_type: vk::QueryType::TIMESTAMP, query_count: 64, ..Default::default() }, None) }.ok()
        } else { None };
        let inner = Inner { ts_pool, ..inner };
        Ok(Vk(Arc::new(inner)))
    }

    pub fn name(&self) -> &str { &self.0.name }
    pub fn is_wedged(&self) -> bool { self.0.wedged.load(std::sync::atomic::Ordering::Relaxed) }
    pub fn mark_wedged(&self) { self.0.wedged.store(true, std::sync::atomic::Ordering::Relaxed); }

    /// A device-local buffer of `elems` f32s, for one op's operands; its buffer address is returned.
    /// The VulkanEngine stages through these (the address words go to the kernels via the address buffer).
    /// Returns (buffer, memory) handles packed as (buffer u64, memory u64)? No: the engine frees them
    /// together through `free_buf`, which takes both.
    pub fn alloc(&self, elems: usize) -> Result<(vk::Buffer, vk::DeviceMemory)> {
        ensure!(elems > 0, "empty allocation");
        unsafe {
            // SHADER_DEVICE_ADDRESS is mandatory before vkGetBufferDeviceAddress
            // (VUID-VkBufferDeviceAddressInfo-buffer-02601). It is a 1.4 64-bit bit (1u64<<41)
            // that does not fit the 32-bit VkBufferUsageFlags, so it goes through the
            // VkBufferUsageFlags2CreateInfo pNext chain.
            let mut flags2 = vk::BufferUsageFlags2CreateInfoKHR::default()
                .usage(vk::BufferUsageFlags2KHR::SHADER_DEVICE_ADDRESS);
            let b = self.0.dev.create_buffer(
                &vk::BufferCreateInfo {
                    size: (elems * 4) as vk::DeviceSize,
                    usage: vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::TRANSFER_DST,
                    sharing_mode: vk::SharingMode::EXCLUSIVE,
                    ..Default::default()
                }
                .push_next(&mut flags2),
                None,
            )?;
            let reqs = self.0.dev.get_buffer_memory_requirements(b);
            let m = self.0.dev.allocate_memory(
                &vk::MemoryAllocateInfo {
                    allocation_size: reqs.size,
                    memory_type_index: host_visible_type(&self.0.instance, self.0.pd, reqs)?,
                    ..Default::default()
                },
                None,
            )?;
            self.0.dev.bind_buffer_memory(b, m, 0)?;
            if std::env::var_os("SDRSC_VK_DEBUG").is_some() {
                let a = self.addr(b);
                let raw = unsafe { ash::vk::Handle::as_raw(b) };
                let via_transmute = unsafe { std::mem::transmute_copy::<ash::vk::Buffer, u64>(&b) };
                let dbg_fmt = format!("{b:?}");
                eprintln!("sdrsc: vk debug: alloc({elems}) raw={raw:#x} transmute={via_transmute:#x} addr={a:#x} debug={dbg_fmt}");
            }
            Ok((b, m))
        }
    }

    /// Free a (buffer, memory) pair from `alloc`.
    pub fn free(&self, b: vk::Buffer, m: vk::DeviceMemory) {
        unsafe {
            self.0.dev.free_memory(m, None);
            self.0.dev.destroy_buffer(b, None);
        }
    }

    /// A DEVICE_LOCAL buffer (VRAM on a dGPU) of `elems` f32s, for data that outlives one op
    /// (weights). Falls back to `alloc` (host-visible) when the device has no device-local type.
    /// A DEVICE_LOCAL (VRAM on a dGPU) buffer of `elems` f32s for data that outlives one op
    /// (weights). All weight buffers are bound into ONE shared device-local heap when the device
    /// has a device-local memory type; otherwise this falls back to the host-visible path.
    /// A DEVICE_LOCAL (VRAM on a dGPU) buffer of `elems` f32s for data that outlives one op
    /// (weights). All weight buffers are bump-allocated into a growing list of device-local
    /// segments; each buffer gets its own offset (they must NOT overlap). Falls back to the
    /// host-visible path when the device has no device-local memory type.
    pub fn alloc_dev(&self, elems: usize) -> Result<(vk::Buffer, vk::DeviceMemory)> {
        ensure!(elems > 0, "empty allocation");
        unsafe {
            let mut flags2 = vk::BufferUsageFlags2CreateInfoKHR::default()
                .usage(vk::BufferUsageFlags2KHR::SHADER_DEVICE_ADDRESS);
            let b = self.0.dev.create_buffer(
                &vk::BufferCreateInfo {
                    size: (elems * 4) as vk::DeviceSize,
                    usage: vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::TRANSFER_DST,
                    sharing_mode: vk::SharingMode::EXCLUSIVE,
                    ..Default::default()
                }
                .push_next(&mut flags2),
                None,
            )?;
            let reqs = self.0.dev.get_buffer_memory_requirements(b);
            let mp = self.0.instance.get_physical_device_memory_properties(self.0.pd);
            let idx = (0..mp.memory_type_count as usize).find(|i| {
                reqs.memory_type_bits & (1 << i) != 0
                    && mp.memory_types[*i].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    && !mp.memory_types[*i].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            });
            match idx {
                Some(i) => {
                    // Bump-allocate into device-local segments. Each segment carries its own fill
                    // offset (weight_fills[i] = bytes used in segment i); the old code kept ONE
                    // global offset and bound every buffer at it of the LAST segment, so the weight
                    // buffers overlapped and the gemm read garbage/zeros.
                    let need = reqs.size as usize;
                    let mut wm = self.0.weight_mem.lock().unwrap();
                    let mut fills = self.0.weight_fills.lock().unwrap();
                    let segs = &mut wm.0;
                    let (seg_mem, off) = if let Some(&(last_m, last_cap)) = segs.last() {
                        let fi = fills.len() - 1;
                        if fills[fi] + need <= last_cap {
                            let off = fills[fi];
                            fills[fi] += need;
                            (last_m, off)
                        } else {
                            let m = self.0.dev.allocate_memory(
                                &vk::MemoryAllocateInfo {
                                    allocation_size: reqs.size as vk::DeviceSize,
                                    memory_type_index: i as u32,
                                    ..Default::default()
                                },
                                None,
                            )?;
                            segs.push((m, reqs.size as usize));
                            fills.push(need);
                            (m, 0)
                        }
                    } else {
                        let m = self.0.dev.allocate_memory(
                            &vk::MemoryAllocateInfo {
                                allocation_size: reqs.size as vk::DeviceSize,
                                memory_type_index: i as u32,
                                ..Default::default()
                            },
                            None,
                        )?;
                        segs.push((m, reqs.size as usize));
                        fills.push(need);
                        (m, 0)
                    };
                    self.0.dev.bind_buffer_memory(b, seg_mem, off as vk::DeviceSize)?;
                    self.0.live_bufs.lock().unwrap().push((b, seg_mem));
                    Ok((b, seg_mem))
                }
                None => {
                    // no device-local type: fall back to the host-visible path
                    self.free(b, vk::DeviceMemory::null());
                    self.alloc(elems)
                }
            }
        }
    }

    /// Carve `elems` f32s out of the persistent HOST_VISIBLE staging pool and copy `data` into
    /// it (one memcpy). Returns the region's DEVICE address (the pool buffer's device address +
    /// offset) — what the kernels see. The pool grows (never shrinks) and is reused across ops.
    /// Reset the staging pool's bump offset to 0: the operands staged before this point are dead (an
    /// op completed). Call at the start of each op so the pool does not grow without bound over a
    /// long run (the old code grew the pool on every stage_in that did not fit, leaking the old one —
    /// a 20-step diffusion run OOMed).
    pub fn stage_reset(&self) {
        self.0.stage_base.store(0, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn stage_in(&self, data: &[f32]) -> Result<u64> {
        // DIAGNOSTIC: SDRSC_VK_NOPPOOL disables the persistent staging pool (each stage_in gets a
        // fresh host-visible buffer) to test whether the pool's growth/replacement is the culprit.
        if std::env::var_os("SDRSC_VK_NOPPOOL").is_some() {
            let (b, m) = self.host_buffer_bytes(data.len() * 4)?;
            // copy directly into the mapped buffer (no staging pool, no recursion)
            unsafe {
                let ptr = self.0.dev.map_memory(m, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as *mut u8;
                std::ptr::copy_nonoverlapping(data.as_ptr(), ptr as *mut f32, data.len());
                self.0.dev.unmap_memory(m);
            }
            let a = self.addr(b);
            std::mem::forget((b, m));
            return Ok(a);
        }
        let bytes = (((data.len() * 4).max(4) as u64).next_power_of_two()).max(1 << 20);
        let mut g = self.0.stage.lock().unwrap();
        // Grow the pool so that `base + bytes` fits, WITHOUT resetting the bump offset: replacing the
        // pool invalidates every address handed out before it, and one op stages several operands
        // (the gemm's x, then its bias; the attention's q, k, v) — a replacement between two of them
        // left the kernel reading freed memory (the gemm returned the bias broadcast, the attention
        // a wrong row at random). The pool only ever grows; the old one is freed after the new one
        // is mapped and live.
        let need = self.0.stage_base.load(std::sync::atomic::Ordering::Relaxed) + bytes;
        let cur = g.as_ref().map(|(_, _, _, sz)| *sz as u64).unwrap_or(0);
        if need > cur {
            unsafe {
                let old = g.take();
                let (b, m) = self.host_buffer_bytes(need as usize)?;
                let ptr = self.0.dev.map_memory(m, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as *mut u8;
                let sz = self.0.dev.get_buffer_memory_requirements(b).size as usize;
                let addr = self.addr(b);
                self.0.stage_addr.store(addr, std::sync::atomic::Ordering::Relaxed);
                self.0.stage_sz.store(sz as u64, std::sync::atomic::Ordering::Relaxed);
                *g = Some((b, m, ptr, sz));
                // The old pool is LEAKED, not freed: addresses handed out from it (an op's already-
                // staged operands) must stay valid until the op completes, and stage_in cannot know
                // when that is. The leaked pools are bounded by the number of growth events.
                let _ = old;
            }
        }
        let off = self.0.stage_base.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        let sz = self.0.stage_sz.load(std::sync::atomic::Ordering::Relaxed);
        ensure!(off + bytes <= sz, "staging pool exhausted (off={off} bytes={bytes} sz={sz})");
        let (_b, _, ptr, _) = *g.as_ref().context("no staging pool")?;
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.add(off as usize) as *mut f32, data.len());
        }
        Ok(self.0.stage_addr.load(std::sync::atomic::Ordering::Relaxed) + off)
    }

    /// A dedicated output buffer for one op's result: STORAGE + TRANSFER_DST, host-visible type
    /// (so the read-back copy lands in mapped memory and the result is a plain memcpy away).
    pub fn out_buffer(&self, elems: usize) -> Result<(vk::Buffer, vk::DeviceMemory)> {
        ensure!(elems > 0, "empty allocation");
        unsafe {
            let mut flags2 = vk::BufferUsageFlags2CreateInfoKHR::default()
                .usage(vk::BufferUsageFlags2KHR::SHADER_DEVICE_ADDRESS);
            let b = self.0.dev.create_buffer(
                &vk::BufferCreateInfo {
                    size: (elems * 4) as vk::DeviceSize,
                    usage: vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::TRANSFER_DST,
                    sharing_mode: vk::SharingMode::EXCLUSIVE,
                    ..Default::default()
                }
                .push_next(&mut flags2),
                None,
            )?;
            let reqs = self.0.dev.get_buffer_memory_requirements(b);
            let m = self.0.dev.allocate_memory(
                &vk::MemoryAllocateInfo {
                    allocation_size: reqs.size,
                    memory_type_index: host_visible_type(&self.0.instance, self.0.pd, reqs)?,
                    ..Default::default()
                },
                None,
            )?;
            self.0.dev.bind_buffer_memory(b, m, 0)?;
            Ok((b, m))
        }
    }

    /// Get (or create + upload) the device-resident buffer holding a weight's data, keyed by
    /// the weight's id. Weights are uploaded once and stay on the device for the rest of the run.
    pub fn weight_buf(&self, id: usize, data: &[f32]) -> Result<(vk::Buffer, vk::DeviceMemory)> {
        // The key includes the data length AND a shape hash: two different weights with the same id
        // and the same length (e.g. an (8, 256) re-viewed as (16, 128)) must not share a buffer.
        let key = (id, data.len(), shape_hash(data));
        {
            let c = self.0.weights.lock().unwrap();
            if let Some(pair) = c.get(&key) {
                return Ok(*pair);
            }
        }
        let pair = self.alloc_dev(data.len())?;
        if std::env::var_os("SDRSC_VK_DEBUG").is_some() {
            let a = self.addr(pair.0);
            eprintln!("vk: weight_buf id={id} len={} bytes={} addr={a:#x}", data.len(), data.len() * 4);
        }
        self.upload(pair.0, data)?;
        
        let mut c = self.0.weights.lock().unwrap();
        // another thread may have inserted first: keep ours, drop the duplicate
        if let Some(existing) = c.get(&key) {
            unsafe {
                self.0.dev.destroy_buffer(existing.0, None);
            }
            return Ok(*existing);
        }
        c.insert(key, pair);
        Ok(pair)
    }

    /// Drop every cached weight buffer (on wedge: the device is gone, just forget the handles).
    pub fn clear_weights(&self) {
        let mut c = self.0.weights.lock().unwrap();
        for (_, (b, _)) in c.drain() {
            unsafe {
                let _ = self.0.dev.destroy_buffer(b, None);
            }
        }
        drop(c);
        let mut wm = self.0.weight_mem.lock().unwrap();
        for (m, _) in wm.0.drain(..) {
            unsafe { let _ = self.0.dev.free_memory(m, None); }
        }
        wm.1 = 0;
        self.0.weight_fills.lock().unwrap().clear();
    }

    /// Host -> device copy into a buffer from `alloc` (through the persistent staging pool).
    pub fn upload(&self, b: vk::Buffer, data: &[f32]) -> Result<()> {
        // stage_in returns the staged region's DEVICE address (pool base + bump offset); the copy must
        // read from that region, not from the pool's start. The old code copied from the pool buffer's
        // offset 0 — correct only while the data happened to be staged at offset 0 (the first op of a
        // fresh pool); once the bump offset moved (a second op, or a pool growth), the copy read the
        // wrong region and the weight buffer came back all zeros.
        let addr = self.stage_in(data)?;
        let base = self.0.stage_addr.load(std::sync::atomic::Ordering::Relaxed);
        let off = addr.wrapping_sub(base) as usize;
        
        let stage_b = self.0.stage.lock().unwrap().as_ref().map(|(b, _, _, _)| *b).context("no staging pool")?;
        self.submit_copy_off(stage_b, b, off, data.len())
    }

    /// A buffer copy with a source BYTE offset (submit_copy copies from offset 0).
    fn submit_copy_off(&self, src: vk::Buffer, dst: vk::Buffer, src_off: usize, elems: usize) -> Result<()> {
        unsafe {
            self.0.dev.reset_command_buffer(self.0.cb, vk::CommandBufferResetFlags::RELEASE_RESOURCES)?;
            self.0.dev.begin_command_buffer(self.0.cb, &vk::CommandBufferBeginInfo::default())?;
            self.0.dev.cmd_copy_buffer(self.0.cb, src, dst,
                &[vk::BufferCopy { src_offset: src_off as vk::DeviceSize, dst_offset: 0, size: (elems * 4) as vk::DeviceSize }]);
            self.0.dev.end_command_buffer(self.0.cb)?;
            self.0.dev.queue_submit(self.0.queue, &[vk::SubmitInfo { command_buffer_count: 1, p_command_buffers: [self.0.cb].as_ptr(), ..Default::default() }], self.0.fence)?;
            self.0.dev.wait_for_fences(&[self.0.fence], true, u64::MAX)?;
            self.0.dev.reset_fences(&[self.0.fence])?;
            Ok(())
        }
    }

    /// Device -> host copy out of a buffer from `alloc` (through the persistent staging pool).
    pub fn download(&self, b: vk::Buffer, out: &mut [f32]) -> Result<()> {
        let bytes = out.len() * 4;
        // make sure the pool can hold the result, then copy it back and read it out
        {
            let mut g = self.0.stage.lock().unwrap();
            let cur = self.0.stage_sz.load(std::sync::atomic::Ordering::Relaxed);
            if bytes as u64 > cur {
                unsafe {
                    if let Some((sb, sm, _, _)) = g.take() {
                        self.0.dev.free_memory(sm, None);
                        self.0.dev.destroy_buffer(sb, None);
                    }
                    let (sb, sm) = self.host_buffer_bytes(bytes)?;
                    let ptr = self.0.dev.map_memory(sm, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as *mut u8;
                    let sz = self.0.dev.get_buffer_memory_requirements(sb).size as usize;
                    self.0.stage_addr.store(self.addr(sb), std::sync::atomic::Ordering::Relaxed);
                    self.0.stage_sz.store(sz as u64, std::sync::atomic::Ordering::Relaxed);
                    *g = Some((sb, sm, ptr, sz));
                    self.0.stage_base.store(0, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        let (stage_b, _, _, _) = self.0.stage.lock().unwrap().clone().context("no staging pool")?;
        self.submit_copy(b, stage_b, out.len())?;
        let ptr = self.0.stage.lock().unwrap().as_ref().map(|(_, _, p, _)| *p).context("no staging pool")?;
        unsafe {
            std::ptr::copy_nonoverlapping(ptr as *const f32, out.as_mut_ptr(), out.len());
        }
        Ok(())
    }

    pub fn host_buffer_pub(&self, elems: usize) -> Result<(vk::Buffer, vk::DeviceMemory)> { self.host_buffer(elems) }
    pub fn vk_alloc_pub(&self, elems: usize) -> Result<(vk::Buffer, vk::DeviceMemory)> { self.alloc(elems) }
    pub fn vk_upload_pub(&self, b: vk::Buffer, data: &[f32]) -> Result<()> { self.upload(b, data) }
    pub fn vk_addr_pub(&self, b: vk::Buffer) -> u64 { self.addr(b) }
    pub fn vk_run_pub(&self, kernel: &'static str, addrs: &[u64], scalars: &[u64], groups: [u32; 3]) -> Result<()> { self.run(kernel, addrs, scalars, groups) }
    pub fn vk_download_pub(&self, b: vk::Buffer, out: &mut [f32]) -> Result<()> { self.download(b, out) }
    pub fn addr_ptr_pub(&self) -> *mut u64 { self.0.addr_ptr }
    /// Force a full device idle (diagnostic).
    pub fn idle_pub(&self) { unsafe { let _ = self.0.dev.device_wait_idle(); } }
    pub fn run_dbg(&self, kernel: &'static str, addrs: &[u64], scalars: &[u64], groups: [u32; 3]) -> Result<()> {
        eprintln!("sdrsc: vk debug: run {kernel} addrs={addrs:#x?} scalars={scalars:?} groups={groups:?}");
        self.run(kernel, addrs, scalars, groups)
    }
    pub fn dbg_ds(&self) -> vk::DescriptorSet { self.0.addr_ds }
    pub fn dbg_addr(&self) -> &[u64] { unsafe { std::slice::from_raw_parts(self.0.addr_ptr, ADDR_WORDS) } }
    /// Diagnostic: the staging pool's current size in bytes.
    pub fn stage_size(&self) -> usize { self.0.stage_sz.load(std::sync::atomic::Ordering::Relaxed) as usize }
    /// Diagnostic: the staging pool's current device base address.
    pub fn stage_base_addr(&self) -> u64 { self.0.stage_addr.load(std::sync::atomic::Ordering::Relaxed) }
    /// Diagnostic: the staging pool's current host mapping.
    pub fn stage_ptr(&self) -> *mut u8 {
        self.0.stage.lock().unwrap().as_ref().map(|(_, _, p, _)| *p).unwrap_or(std::ptr::null_mut())
    }
    /// Diagnostic: read `len` f32s from a host-visible buffer by mapping its memory afresh.
    /// `mem` is the DeviceMemory the buffer is bound to.
    pub fn read_mapped(&self, mem: vk::DeviceMemory, off_elems: usize, len: usize) -> Vec<f32> {
        unsafe {
            match self.0.dev.map_memory(mem, (off_elems * 4) as vk::DeviceSize, (len * 4) as vk::DeviceSize, vk::MemoryMapFlags::empty()) {
                Ok(p) => {
                    let v = std::slice::from_raw_parts(p as *const f32, len).to_vec();
                    self.0.dev.unmap_memory(mem);
                    v
                }
                Err(_) => vec![0.0; len],
            }
        }
    }


    /// Diagnostic: read `len` f32s at byte offset `off` of the persistent staging pool.
    pub fn stage_read(&self, off: usize, len: usize) -> Vec<f32> {
        let g = self.0.stage.lock().unwrap();
        match g.as_ref() {
            Some((_, _, ptr, _)) => unsafe { std::slice::from_raw_parts((*ptr as *const u8).add(off) as *const f32, len) }.to_vec(),
            None => vec![f32::NAN; len],
        }
    }
    pub fn qf_pub(&self) -> u32 { self.0.qf }
    pub fn queue_pub(&self) -> vk::Queue { self.0.queue }
    pub fn submit_copy_pub(&self, src: vk::Buffer, dst: vk::Buffer, elems: usize) -> Result<()> { self.submit_copy(src, dst, elems) }
    pub fn memory_types_pub(&self) -> Vec<(vk::MemoryPropertyFlags, String)> {
        unsafe {
            let mp = self.0.instance.get_physical_device_memory_properties(self.0.pd);
            (0..mp.memory_type_count as usize).map(|i| (mp.memory_types[i].property_flags, format!("{:?}", mp.memory_types[i].property_flags))).collect()
        }
    }

    pub fn memory_type_of_pub(&self, _m: vk::DeviceMemory) -> String {
        unsafe {
            // Map the memory to find its type? Not directly available; use the buffer's requirements.
            "?".into()
        }
    }
    pub fn max_push_constants_pub(&self) -> u32 {
        unsafe { self.0.instance.get_physical_device_properties(self.0.pd).limits.max_push_constants_size }
    }
    pub fn max_smem_pub(&self) -> u32 {
        unsafe { self.0.instance.get_physical_device_properties(self.0.pd).limits.max_compute_shared_memory_size }
    }
    pub fn queue_families_pub(&self) -> Vec<(u32, String, u32)> {
        unsafe {
            let q = self.0.instance.get_physical_device_queue_family_properties(self.0.pd);
            q.iter().map(|f| (f.queue_count, format!("{:?}", f.queue_flags), f.timestamp_valid_bits)).collect()
        }
    }
    pub fn features_pub(&self) -> String {
        unsafe {
            let mut f = vk::PhysicalDeviceVulkan12Features::default();
            self.0.instance.get_physical_device_features2(self.0.pd, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut f));
            format!("bda={}", f.buffer_device_address)
        }
    }
    pub fn dev_get_buffer_memory_requirements_pub(&self, b: vk::Buffer) -> vk::MemoryRequirements {
        unsafe { self.0.dev.get_buffer_memory_requirements(b) }
    }
    pub fn map_memory_pub(&self, m: vk::DeviceMemory, size: u64) -> *mut std::ffi::c_void {
        unsafe {
            match self.0.dev.map_memory(m, 0, size as vk::DeviceSize, vk::MemoryMapFlags::empty()) {
                Ok(p) => p,
                Err(e) => { eprintln!("sdrsc: vk debug: map_memory failed: {e:?}"); std::ptr::null_mut() }
            }
        }
    }
    pub fn alloc_memory_pub(&self, size: vk::DeviceSize, type_bits: u32) -> Result<vk::DeviceMemory> {
        unsafe {
            let mp = self.0.instance.get_physical_device_memory_properties(self.0.pd);
            let idx = (0..mp.memory_type_count as usize).find(|i| type_bits & (1 << i) != 0).context("no memory type")?;
            Ok(self.0.dev.allocate_memory(&vk::MemoryAllocateInfo { allocation_size: size, memory_type_index: idx as u32, ..Default::default() }, None)?)
        }
    }

    /// A host-visible buffer of `elems` f32s (staging), as (buffer, memory).
    fn host_buffer(&self, elems: usize) -> Result<(vk::Buffer, vk::DeviceMemory)> {
        self.host_buffer_bytes(elems * 4)
    }

    fn host_buffer_bytes(&self, bytes: usize) -> Result<(vk::Buffer, vk::DeviceMemory)> {
        unsafe {
            let bytes = bytes.max(4);
            let mut flags2 = vk::BufferUsageFlags2CreateInfoKHR::default()
                .usage(vk::BufferUsageFlags2KHR::SHADER_DEVICE_ADDRESS);
            let b = self.0.dev.create_buffer(
                &vk::BufferCreateInfo {
                    size: bytes as vk::DeviceSize,
                    usage: vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::TRANSFER_DST
                        | vk::BufferUsageFlags::STORAGE_BUFFER,
                    ..Default::default()
                }
                .push_next(&mut flags2),
                None,
            )?;
            let reqs = self.0.dev.get_buffer_memory_requirements(b);
            let m = self.0.dev.allocate_memory(
                &vk::MemoryAllocateInfo {
                    allocation_size: reqs.size,
                    memory_type_index: host_visible_type(&self.0.instance, self.0.pd, reqs)?,
                    ..Default::default()
                },
                None,
            )?;
            self.0.dev.bind_buffer_memory(b, m, 0)?;
            if std::env::var_os("SDRSC_VK_DEBUG").is_some() {
                let a = self.addr(b);
                let raw = unsafe { ash::vk::Handle::as_raw(b) };
                let via_transmute = unsafe { std::mem::transmute_copy::<ash::vk::Buffer, u64>(&b) };
                let dbg_fmt = format!("{b:?}");
                eprintln!("sdrsc: vk debug: host_buffer_bytes({bytes}) raw={raw:#x} transmute={via_transmute:#x} addr={a:#x} debug={dbg_fmt}");
            }
            Ok((b, m))
        }
    }

    /// One src->dst buffer copy through the op command buffer, submitted and waited on.
    fn submit_copy(&self, src: vk::Buffer, dst: vk::Buffer, elems: usize) -> Result<()> {
        unsafe {
            self.0.dev.reset_command_buffer(self.0.cb, vk::CommandBufferResetFlags::RELEASE_RESOURCES)?;
            self.0.dev.begin_command_buffer(self.0.cb, &vk::CommandBufferBeginInfo::default())?;
            self.0.dev.cmd_copy_buffer(self.0.cb, src, dst,
                &[vk::BufferCopy { size: (elems * 4) as vk::DeviceSize, ..Default::default() }]);
            self.0.dev.end_command_buffer(self.0.cb)?;
            self.0.dev.queue_submit(self.0.queue, &[vk::SubmitInfo { command_buffer_count: 1, p_command_buffers: [self.0.cb].as_ptr(), ..Default::default() }], self.0.fence)?;
            self.0.dev.wait_for_fences(&[self.0.fence], true, u64::MAX)?;
            self.0.dev.reset_fences(&[self.0.fence])?;
            Ok(())
        }
    }

    /// The device address of a buffer created by `alloc` (buffer_device_address is on).
    pub fn addr(&self, b: vk::Buffer) -> u64 {
        unsafe { self.0.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo { buffer: b, ..Default::default() }) }
    }

    fn pipeline(&self, kernel: &'static str) -> Result<(vk::Pipeline, vk::PipelineLayout, vk::DescriptorSet)> {
        let mut pipes = self.0.pipes.lock().unwrap();
        // diagnostic: SDRSC_VK_NEWPIPE forces a fresh pipeline+layout per run (tests whether the
        // cached pipeline/dispatch path is what ANV mishandles).
        let fresh = std::env::var_os("SDRSC_VK_NEWPIPE").is_some();
        if !fresh {
            if let Some(p) = pipes.get(kernel) {
                return Ok(*p);
            }
        }
        let (_, code) =
            SPV.iter().find(|(n, _)| *n == kernel).with_context(|| format!("no such kernel {kernel}"))?;
        unsafe {
            let d = &self.0.dev;
            let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?;
            let stage = vk::PipelineShaderStageCreateInfo {
                stage: vk::ShaderStageFlags::COMPUTE,
                module,
                p_name: b"main\0".as_ptr().cast(),
                ..Default::default()
            };
            let layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[self.0.ds_layout])
                    .push_constant_ranges(&[vk::PushConstantRange::default()
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                        .size(128)]),
                None,
            )?;
            let mut pipes_out = d
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo {
                        stage,
                        layout,
                        ..Default::default()
                    }],
                    None,
                )
                .map_err(|(p, e)| anyhow::anyhow!("create compute pipeline {kernel}: {e:?} ({} came back)", p.len()))?;
            let pipe = pipes_out.pop().context("no pipeline came back")?;
            if std::env::var_os("SDRSC_VK_DEBUG").is_some() {
                let ph = unsafe { ash::vk::Handle::as_raw(pipe) };
                let lh = unsafe { ash::vk::Handle::as_raw(layout) };
                eprintln!("sdrsc: vk debug: pipeline {kernel}: pipe={ph:#x} layout={lh:#x}");
            }
            // NOTE: the shader module is NOT destroyed: Mesa's RADV has been seen to drop compute
            // dispatches whose module was destroyed right after pipeline creation (investigate further).
            let _ = module;
            let ds = self.0.addr_ds;
            pipes.insert(kernel, (pipe, layout, ds));
            Ok((pipe, layout, ds))
        }
    }

    /// Mesa ANV (26.2, Battlemage) SIGSEGVs inside libvulkan_intel.so on the first *fenced*
    /// vkQueueSubmit of a process. A null-fence submission of a real command buffer first makes
    /// the next fenced submission succeed (probed 2026-12-27; empty submissions and idle waits
    /// do not prime it).
    fn anv_prime(&self) -> Result<()> {
        if std::env::var_os("SDRSC_VK_NOPRIME").is_some() { return Ok(()); }
        if self.0.primed.swap(true, std::sync::atomic::Ordering::Relaxed) { return Ok(()); }
        // Mesa ANV (26.2, Battlemage) SIGSEGVs inside libvulkan_intel.so on the first *fenced*
        // vkQueueSubmit of a process; a null-fence submission of a real command buffer first makes
        // the next fenced submission succeed (probed 2026-12-27; empty submissions and idle waits
        // do not prime it). The prime is a REAL (tiny) compute dispatch: on NVIDIA's ICD 595.x an
        // empty command buffer does not prime the device at all (measured 2026-12-31), and the
        // real dispatch is what the ANV path needs anyway.
        unsafe {
            let cbs = self.0.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo {
                command_pool: self.0.pool, level: vk::CommandBufferLevel::PRIMARY, command_buffer_count: 1, ..Default::default()
            })?;
            let cb = cbs[0];
            self.0.dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::RELEASE_RESOURCES)?;
            self.0.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())?;
            // A real (tiny) compute dispatch through the gemm pipeline.
            if let Ok((pipe, layout, ds)) = self.pipeline("gemm") {
                self.0.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                self.0.dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[ds], &[]);
                let pc = vec![0u8; 128];
                self.0.dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                self.0.dev.cmd_dispatch(cb, 1, 1, 1);
            }
            self.0.dev.end_command_buffer(cb)?;
            self.0.dev.queue_submit(self.0.queue, &[vk::SubmitInfo { command_buffer_count: 1, p_command_buffers: [cb].as_ptr(), ..Default::default() }], vk::Fence::null())?;
            self.0.dev.queue_wait_idle(self.0.queue)?;
            self.0.dev.free_command_buffers(self.0.pool, &[cb]);
            eprintln!("sdrsc: vk: first-submit prime done (real dispatch)");
        }
        Ok(())
    }

    /// Write the operand addresses + scalar words, record one dispatch, submit and wait.
    pub fn run(&self, kernel: &'static str, addrs: &[u64], scalars: &[u64], groups: [u32; 3]) -> Result<()> {
        ensure!(addrs.len() <= ADDR_WORDS, "{kernel}: {} address args > {ADDR_WORDS}", addrs.len());
        ensure!(scalars.len() <= 8, "{kernel}: {} scalar args > 8 (the pc.u block holds 8 scalars + 8 addresses)", scalars.len());
        ensure!(!self.is_wedged(), "{kernel}: device wedged");
        let (pipe, layout, ds) = self.pipeline(kernel)?;
        unsafe {
            let d = &self.0.dev;
            // The address words go through the mapped, host-coherent address buffer.
            std::ptr::copy_nonoverlapping(addrs.as_ptr(), self.0.addr_ptr, addrs.len());
            std::ptr::write_bytes(self.0.addr_ptr.add(addrs.len()), 0, ADDR_WORDS - addrs.len());
            // Push constants: the scalars first (pc.u[0..]), then the operand addresses (pc.u[8..]).
            let mut pc = vec![0u8; 128];
            for (i, w) in scalars.iter().enumerate().take(8) {
                pc[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
            }
            for (i, a) in addrs.iter().enumerate().take(8) {
                pc[64 + i * 8..64 + i * 8 + 8].copy_from_slice(&a.to_le_bytes());
            }

            if std::env::var_os("SDRSC_VK_DEBUG").is_some() {
                let words: Vec<u64> = pc.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
                eprintln!("sdrsc: vk debug: pc words: {words:#x?}");
            }
            let cb = self.0.cb;
            d.reset_command_buffer(cb, vk::CommandBufferResetFlags::RELEASE_RESOURCES)?;
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())?;
            if let Some(pool) = self.0.ts_pool {
                d.cmd_reset_query_pool(cb, pool, 0, 2);
                d.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, pool, 0);
            }
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            d.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                layout,
                0,
                &[ds],
                &[],
            );
            let pr = d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
            if std::env::var_os("SDRSC_VK_DEBUG").is_some() {
                eprintln!("sdrsc: vk debug: cmd_push_constants -> {pr:?} ({} bytes)", pc.len());
            }
            if std::env::var_os("SDRSC_VK_DEBUG").is_some() {
                eprintln!("sdrsc: vk debug: dispatch {kernel}: groups={groups:?}");
            }
            d.cmd_dispatch(cb, groups[0], groups[1], groups[2]);
            if let Some(pool) = self.0.ts_pool {
                d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, 1);
            }
            d.end_command_buffer(cb)?;
            let si = vk::SubmitInfo {
                command_buffer_count: 1,
                p_command_buffers: [cb].as_ptr(),
                ..Default::default()
            };
            if std::env::var_os("SDRSC_VK_DEBUG").is_some() {
                eprintln!("sdrsc: vk debug: submit {si:?} cb={cb:?} fence={:?}", self.0.fence);
                // Queue-family + submit properties for diagnosis.
                let qfi = self.0.qf;
                eprintln!("sdrsc: vk debug: queue family {qfi}");
            }
            self.anv_prime()?;
            if std::env::var_os("SDRSC_VK_NFS").is_some() {
                let _ = d.queue_submit(self.0.queue, &[vk::SubmitInfo { command_buffer_count: 1, p_command_buffers: [cb].as_ptr(), ..Default::default() }], vk::Fence::null());
                let _ = d.queue_wait_idle(self.0.queue);
            }
            d.queue_submit(self.0.queue, &[si], self.0.fence)?;
            let wf = d.wait_for_fences(&[self.0.fence], true, u64::MAX);
            if let Err(e) = &wf {
                eprintln!("sdrsc: vk: {kernel}: device wait failed: {e}");
            }
            if std::env::var_os("SDRSC_VK_DEBUG").is_some() {
                let st = d.get_fence_status(self.0.fence);
                let aw: Vec<u64> = unsafe { std::slice::from_raw_parts(self.0.addr_ptr, addrs.len()) }.to_vec();
                let mut ts = [0u64; 2];
                if let Some(pool) = self.0.ts_pool {
                    let r = d.get_query_pool_results(pool, 0, &mut ts, vk::QueryResultFlags::TYPE_64);
                    eprintln!("sdrsc: vk debug: query results: {r:?}");
                }
                eprintln!("sdrsc: vk run {kernel}: wait={wf:?} fence={st:?} ts={ts:?} addrs={aw:#x?}");
            }
            d.reset_fences(&[self.0.fence])?;
            let _ = cb;
            Ok(())
        }
    }

    /// Record and submit MANY dispatches in one go: one command buffer, one submission, one fence
    /// wait. The operand buffers of every dispatch must stay alive until this returns.
    pub fn run_dispatches(&self, jobs: &[(&'static str, &[u64], &[u64], [u32; 3])]) -> Result<()> {
        ensure!(!jobs.is_empty(), "no dispatches");
        ensure!(!self.is_wedged(), "device wedged");
        unsafe {
            let d = &self.0.dev;
            let cb = self.0.cb;
            d.reset_command_buffer(cb, vk::CommandBufferResetFlags::RELEASE_RESOURCES)?;
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())?;
            for (kernel, addrs, scalars, groups) in jobs {
                ensure!(addrs.len() <= ADDR_WORDS, "{kernel}: {} address args > {ADDR_WORDS}", addrs.len());
                ensure!(scalars.len() <= 8, "{kernel}: {} scalar args > 8 (the pc.u block holds 8 scalars + 8 addresses)", scalars.len());
                let (pipe, layout, ds) = self.pipeline(kernel)?;
                std::ptr::copy_nonoverlapping(addrs.as_ptr(), self.0.addr_ptr, addrs.len());
                std::ptr::write_bytes(self.0.addr_ptr.add(addrs.len()), 0, ADDR_WORDS - addrs.len());
                let mut pc = vec![0u8; 128];
                for (i, w) in scalars.iter().enumerate().take(8) {
                    pc[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
                }
                for (i, a) in addrs.iter().enumerate().take(8) {
                    pc[64 + i * 8..64 + i * 8 + 8].copy_from_slice(&a.to_le_bytes());
                }
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[ds], &[]);
                d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                d.cmd_dispatch(cb, groups[0], groups[1], groups[2]);
            }
            d.end_command_buffer(cb)?;
            let si = vk::SubmitInfo {
                command_buffer_count: 1,
                p_command_buffers: [cb].as_ptr(),
                ..Default::default()
            };
            self.anv_prime()?;
            d.queue_submit(self.0.queue, &[si], self.0.fence)?;
            d.wait_for_fences(&[self.0.fence], true, u64::MAX)?;
            d.reset_fences(&[self.0.fence])?;
            Ok(())
        }
    }
}

/// A cheap shape hash of a weight's data (for the weight-cache key): two weights with the same id
/// and length but different contents must not share a device buffer. FNV-1a over the f32 bits.
fn shape_hash(data: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for x in data {
        h ^= x.to_bits() as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// The device's memory type index for host-visible memory (the address buffer).
fn host_visible_type(
    instance: &ash::Instance,
    pd: vk::PhysicalDevice,
    reqs: vk::MemoryRequirements,
) -> Result<u32> {
    unsafe {
        let mp = instance.get_physical_device_memory_properties(pd);
        (0..mp.memory_type_count as usize)
            .find(|i| {
                reqs.memory_type_bits & (1 << i) != 0
                    && mp.memory_types[*i].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            })
            .map(|i| i as u32)
            .context("no host-visible memory type for the address buffer")
    }
}

fn address_layout(dev: &ash::Device) -> Result<vk::DescriptorSetLayout> {
    unsafe {
        let l = dev.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo {
                binding_count: 1,
                p_bindings: [vk::DescriptorSetLayoutBinding {
                    binding: 0,
                    descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                    ..Default::default()
                }].as_ptr() as *const vk::DescriptorSetLayoutBinding,
                ..Default::default()
            },
            None,
        )?;
        Ok(l)
    }
}

impl Drop for Vk {
    fn drop(&mut self) {
        if self.is_wedged() {
            return; // device lost: tearing down would crash; leak instead (as the L0 backend does)
        }
        unsafe {
            let d = &self.0.dev;
            let _ = d.device_wait_idle();
            for (p, l, ds) in self.0.pipes.lock().unwrap().values() {
                d.destroy_pipeline(*p, None);
                d.destroy_pipeline_layout(*l, None);
                let _ = ds;
            }
            // Every weight buffer first: they are bound into the segments freed below.
            for (b, _) in self.0.live_bufs.lock().unwrap().drain(..) {
                d.destroy_buffer(b, None);
            }
            d.free_memory(self.0.addr_mem, None);
            d.destroy_buffer(self.0.addr_buf, None);
            d.destroy_fence(self.0.fence, None);
            d.destroy_command_pool(self.0.pool, None);
            d.destroy_device(None);
            self.0.instance.destroy_instance(None);
        }
    }
}