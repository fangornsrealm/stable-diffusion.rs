//! Raw-ash bisect probe: storage buffer + push constants + descriptor path, optional real kernel.
//! Usage: vk_raw2 <mode> [spv-file scalars...]
//!   mode=pc     : kernel reads nothing, just writes n to storage
//!   mode=spv    : load the given SPIR-V, dispatch with pc scalars
use std::ffi::c_void;

unsafe fn run_pipeline(dev: ash::Device, queue: ash::vk::Queue, fence: ash::vk::Fence, cb: ash::vk::CommandBuffer,
                      words: Option<&[u32]>, use_desc: bool, pc: &[u64], groups: u32) -> Result<(), String> {
    let module = match words {
        Some(w) => ash::Device::create_shader_module(&dev, &ash::vk::ShaderModuleCreateInfo::default().code(w), None)
            .map_err(|e| format!("module: {e:?}"))?,
        None => ash::vk::ShaderModule::null(),
    };
    let stage = if words.is_some() {
        ash::vk::PipelineShaderStageCreateInfo {
            stage: ash::vk::ShaderStageFlags::COMPUTE, module, p_name: b"main\0".as_ptr().cast(),
            ..Default::default()
        }
    } else { return Err("no module".into()) };
    let mut ranges = vec![ash::vk::PushConstantRange { stage_flags: ash::vk::ShaderStageFlags::COMPUTE, size: 128, offset: 0 }];
    let mut dsl = ash::vk::DescriptorSetLayout::null();
    let mut pool = ash::vk::DescriptorPool::null();
    let mut dslay = ash::vk::DescriptorSetLayout::null();
    let mut ds = ash::vk::DescriptorSet::null();
    if use_desc {
        let layout = ash::Device::create_descriptor_set_layout(&dev, &ash::vk::DescriptorSetLayoutCreateInfo {
            binding_count: 1,
            p_bindings: [ash::vk::DescriptorSetLayoutBinding {
                binding: 0, descriptor_type: ash::vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1,
                stage_flags: ash::vk::ShaderStageFlags::COMPUTE, ..Default::default()
            }].as_ptr() as *const ash::vk::DescriptorSetLayoutBinding,
            ..Default::default()
        }, None).map_err(|e| format!("dsl: {e:?}"))?;
        let mut dsl_ = layout; std::ptr::write(&mut dslay, dsl_);
        pool = ash::Device::create_descriptor_pool(&dev, &ash::vk::DescriptorPoolCreateInfo {
            max_sets: 1, pool_size_count: 1,
            p_pool_sizes: [ash::vk::DescriptorPoolSize { ty: ash::vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1, ..Default::default() }].as_ptr() as *const ash::vk::DescriptorPoolSize,
            ..Default::default()
        }, None).map_err(|e| format!("pool: {e:?}"))?;
        ds = ash::Device::allocate_descriptor_sets(&dev, &ash::vk::DescriptorSetAllocateInfo {
            descriptor_pool: pool, descriptor_set_count: 1, p_set_layouts: &dslay as *const _ as *const ash::vk::DescriptorSetLayout,
            ..Default::default()
        }).map_err(|e| format!("ds alloc: {e:?}"))?[0];
        dsl = dslay;
        let _ = dsl;
    }
    let layout = {
        let mut ci = ash::vk::PipelineLayoutCreateInfo::default();
        ci.p_set_layouts = if use_desc { [dsl].as_ptr() } else { std::ptr::null() };
        ci.set_layout_count = if use_desc { 1 } else { 0 };
        ci.p_push_constant_ranges = ranges.as_ptr();
        ci.push_constant_range_count = ranges.len() as u32;
        ash::Device::create_pipeline_layout(&dev, &ci, None)
    };
    let layout = match layout { Ok(l) => l, Err(e) => return Err(format!("layout: {e:?}")) };
    let pipe = match ash::Device::create_compute_pipelines(&dev, ash::vk::PipelineCache::null(),
            &[ash::vk::ComputePipelineCreateInfo { stage, layout, ..Default::default() }], None) {
        Ok(ps) => ps.into_iter().next().unwrap(),
        Err((ps, e)) => return Err(format!("pipeline: {e:?} ({} pipes)", ps.len())),
    };
    let mut pcb = vec![0u8; 128];
    for (i, w) in pc.iter().enumerate().take(8) { pcb[i*8..i*8+8].copy_from_slice(&w.to_le_bytes()); }
    ash::Device::reset_command_buffer(&dev, cb, ash::vk::CommandBufferResetFlags::RELEASE_RESOURCES).map_err(|e| format!("reset: {e:?}"))?;
    ash::Device::begin_command_buffer(&dev, cb, &ash::vk::CommandBufferBeginInfo::default()).map_err(|e| format!("begin: {e:?}"))?;
    ash::Device::cmd_bind_pipeline(&dev, cb, ash::vk::PipelineBindPoint::COMPUTE, pipe);
    if use_desc {
        ash::Device::cmd_bind_descriptor_sets(&dev, cb, ash::vk::PipelineBindPoint::COMPUTE, layout, 0, &[ds], &[]);
    }
    ash::Device::cmd_push_constants(&dev, cb, layout, ash::vk::ShaderStageFlags::COMPUTE, 0, &pcb);
    ash::Device::cmd_dispatch(&dev, cb, groups, 1, 1);
    ash::Device::end_command_buffer(&dev, cb).map_err(|e| format!("end: {e:?}"))?;
    ash::Device::queue_submit(&dev, queue, &[ash::vk::SubmitInfo {
        command_buffer_count: 1, p_command_buffers: [cb].as_ptr(), ..Default::default() }], fence)
        .map_err(|e| format!("submit: {e:?}"))?;
    let w = ash::Device::wait_for_fences(&dev, &[fence], true, 5_000_000_000);
    ash::Device::reset_fences(&dev, &[fence]).unwrap();
    w.map_err(|e| format!("wait: {e:?}"))?;
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).cloned().unwrap_or_default();
    let words: Option<Vec<u32>> = args.get(2).and_then(|p| {
        let code = std::fs::read(p).ok()?;
        Some(code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    });
    let scalars: Vec<u64> = args.iter().skip(if words.is_some() { 3 } else { 2 }).map(|s| s.parse().unwrap()).collect();
    unsafe {
        let entry = ash::Entry::load().unwrap();
        let instance = if std::env::var("INST13").is_ok() {
            let app = ash::vk::ApplicationInfo::default().api_version(ash::vk::API_VERSION_1_3);
            entry.create_instance(&ash::vk::InstanceCreateInfo::default().application_info(&app), None).unwrap()
        } else {
            entry.create_instance(&ash::vk::InstanceCreateInfo::default(), None).unwrap()
        };
        let pd = ash::Instance::enumerate_physical_devices(&instance).unwrap();
        let qf = ash::Instance::get_physical_device_queue_family_properties(&instance, pd[0])
            .iter().position(|q| q.queue_flags.contains(ash::vk::QueueFlags::COMPUTE)).unwrap() as u32;
        let mut f11 = ash::vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = ash::vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
        let mut f13 = ash::vk::PhysicalDeviceVulkan13Features::default();
        let mut feats = ash::vk::PhysicalDeviceFeatures2::default().push_next(&mut f11).push_next(&mut f12);
        if std::env::var("INST13").is_ok() { feats = feats.push_next(&mut f13); }
        let dev = ash::Instance::create_device(&instance, pd[0], &ash::vk::DeviceCreateInfo::default()
            .queue_create_infos(&[ash::vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&[1.0])])
            .push_next(&mut feats), None).unwrap();
        let queue = ash::Device::get_device_queue(&dev, qf, 0);
        let pool = ash::Device::create_command_pool(&dev, &ash::vk::CommandPoolCreateInfo::default().queue_family_index(qf), None).unwrap();
        let cb = ash::Device::allocate_command_buffers(&dev, &ash::vk::CommandBufferAllocateInfo {
            command_pool: pool, level: ash::vk::CommandBufferLevel::PRIMARY, command_buffer_count: 1, ..Default::default() }).unwrap()[0];
        let fence = ash::Device::create_fence(&dev, &ash::vk::FenceCreateInfo::default().flags(ash::vk::FenceCreateFlags::SIGNALED), None).unwrap();
        ash::Device::wait_for_fences(&dev, &[fence], true, u64::MAX).unwrap();
        ash::Device::reset_fences(&dev, &[fence]).unwrap();
        // one storage buffer, 4KB, host-visible for easy checking
        let buf = ash::Device::create_buffer(&dev, &ash::vk::BufferCreateInfo {
            size: 4096, usage: ash::vk::BufferUsageFlags::STORAGE_BUFFER, ..Default::default() }, None).unwrap();
        let reqs = ash::Device::get_buffer_memory_requirements(&dev, buf);
        let mem = ash::Device::allocate_memory(&dev, &ash::vk::MemoryAllocateInfo {
            allocation_size: reqs.size,
            memory_type_index: (0..32).find(|i| reqs.memory_type_bits & (1 << i) != 0).unwrap() as u32,
            ..Default::default() }, None).unwrap();
        ash::Device::bind_buffer_memory(&dev, buf, mem, 0).unwrap();
        let _ = std::ptr::null::<c_void>();
        if std::env::var("UPLOAD").is_ok() {
            // host->dev copy through the SAME shared cb, like Vk::submit_copy
            let stage = ash::Device::create_buffer(&dev, &ash::vk::BufferCreateInfo {
                size: 4096, usage: ash::vk::BufferUsageFlags::TRANSFER_SRC | ash::vk::BufferUsageFlags::TRANSFER_DST, ..Default::default() }, None).unwrap();
            let reqs2 = ash::Device::get_buffer_memory_requirements(&dev, stage);
            let mp = ash::Instance::get_physical_device_memory_properties(&instance, pd[0]);
            let hv = (0..mp.memory_type_count as usize).find(|i| mp.memory_types[*i].property_flags.contains(ash::vk::MemoryPropertyFlags::HOST_VISIBLE)).unwrap() as u32;
            let sm = ash::Device::allocate_memory(&dev, &ash::vk::MemoryAllocateInfo {
                allocation_size: reqs2.size, memory_type_index: hv, ..Default::default() }, None).unwrap();
            ash::Device::bind_buffer_memory(&dev, stage, sm, 0).unwrap();
            let p = ash::Device::map_memory(&dev, sm, 0, ash::vk::WHOLE_SIZE, ash::vk::MemoryMapFlags::empty()).unwrap() as *mut f32;
            for i in 0..1024 { *p.add(i) = i as f32 * 0.01; }
            ash::Device::unmap_memory(&dev, sm);
            ash::Device::reset_command_buffer(&dev, cb, ash::vk::CommandBufferResetFlags::RELEASE_RESOURCES).unwrap();
            ash::Device::begin_command_buffer(&dev, cb, &ash::vk::CommandBufferBeginInfo::default()).unwrap();
            ash::Device::cmd_copy_buffer(&dev, cb, stage, buf, &[ash::vk::BufferCopy { size: 4096, ..Default::default() }]);
            ash::Device::end_command_buffer(&dev, cb).unwrap();
            ash::Device::queue_submit(&dev, queue, &[ash::vk::SubmitInfo {
                command_buffer_count: 1, p_command_buffers: [cb].as_ptr(), ..Default::default() }], fence).unwrap();
            ash::Device::wait_for_fences(&dev, &[fence], true, u64::MAX).unwrap();
            ash::Device::reset_fences(&dev, &[fence]).unwrap();
            ash::Device::free_memory(&dev, sm, None);
            ash::Device::destroy_buffer(&dev, stage, None);
            eprintln!("UPLOAD done");
        }
        let r = run_pipeline(dev, queue, fence, cb, words.as_deref(), false, &scalars, 1);
        eprintln!("result: {r:?}");
        let _ = (buf, mem, std::ptr::null::<c_void>());
    }
}