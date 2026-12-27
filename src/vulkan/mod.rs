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

    /// Host -> device copy into a buffer from `alloc` (through the op command buffer, then idle).
    pub fn upload(&self, b: vk::Buffer, data: &[f32]) -> Result<()> {
        unsafe {
            let (stage, mem) = self.host_buffer(data.len())?;
            let ptr = self.0.dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as *mut f32;
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
            self.0.dev.unmap_memory(mem);
            self.submit_copy(stage, b, data.len())?;
            self.0.dev.destroy_buffer(stage, None);
            self.0.dev.free_memory(mem, None);
            Ok(())
        }
    }

    /// Device -> host copy out of a buffer from `alloc`.
    pub fn download(&self, b: vk::Buffer, out: &mut [f32]) -> Result<()> {
        unsafe {
            let (stage, mem) = self.host_buffer(out.len())?;
            self.submit_copy(b, stage, out.len())?;
            let ptr = self.0.dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as *const f32;
            std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), out.len());
            self.0.dev.unmap_memory(mem);
            self.0.dev.destroy_buffer(stage, None);
            self.0.dev.free_memory(mem, None);
            Ok(())
        }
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
    pub fn qf_pub(&self) -> u32 { self.0.qf }
    pub fn queue_pub(&self) -> vk::Queue { self.0.queue }
    pub fn submit_copy_pub(&self, src: vk::Buffer, dst: vk::Buffer, elems: usize) -> Result<()> { self.submit_copy(src, dst, elems) }
    pub fn memory_types_pub(&self) -> Vec<(vk::MemoryPropertyFlags, String)> {
        unsafe {
            let mp = self.0.instance.get_physical_device_memory_properties(self.0.pd);
            (0..mp.memory_type_count as usize).map(|i| (mp.memory_types[i].property_flags, format!("{:?}", mp.memory_types[i].property_flags))).collect()
        }
    }

    pub fn memory_type_of_pub(&self, m: vk::DeviceMemory) -> String {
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
        unsafe {
            let bytes = (elems * 4).max(4);
            let b = self.0.dev.create_buffer(
                &vk::BufferCreateInfo {
                    size: bytes as vk::DeviceSize,
                    usage: vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                    ..Default::default()
                },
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
        if let Some(p) = pipes.get(kernel) {
            return Ok(*p);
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
        if self.0.primed.swap(true, std::sync::atomic::Ordering::Relaxed) { return Ok(()); }
        unsafe {
            let cbs = self.0.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo {
                command_pool: self.0.pool, level: vk::CommandBufferLevel::PRIMARY, command_buffer_count: 1, ..Default::default()
            })?;
            let cb = cbs[0];
            self.0.dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::RELEASE_RESOURCES)?;
            self.0.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())?;
            self.0.dev.end_command_buffer(cb)?;
            self.0.dev.queue_submit(self.0.queue, &[vk::SubmitInfo { command_buffer_count: 1, p_command_buffers: [cb].as_ptr(), ..Default::default() }], vk::Fence::null())?;
            self.0.dev.queue_wait_idle(self.0.queue)?;
            self.0.dev.free_command_buffers(self.0.pool, &[cb]);
            eprintln!("sdrsc: vk: ANV first-submit prime done");
        }
        Ok(())
    }

    /// Write the operand addresses + scalar words, record one dispatch, submit and wait.
    pub fn run(&self, kernel: &'static str, addrs: &[u64], scalars: &[u64], groups: [u32; 3]) -> Result<()> {
        ensure!(addrs.len() <= ADDR_WORDS, "{kernel}: {} address args > {ADDR_WORDS}", addrs.len());
        ensure!(scalars.len() <= 16, "{kernel}: {} scalar args > 16", scalars.len());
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
            d.free_memory(self.0.addr_mem, None);
            d.destroy_buffer(self.0.addr_buf, None);
            d.destroy_fence(self.0.fence, None);
            d.destroy_command_pool(self.0.pool, None);
            d.destroy_device(None);
            self.0.instance.destroy_instance(None);
        }
    }
}