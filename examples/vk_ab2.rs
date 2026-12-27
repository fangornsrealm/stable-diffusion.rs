//! Phase A = plain ash (no sdrsc Vulkan code), Phase B = sdrsc Vk engine, in one process.
use ash::vk;

fn phase_a() {
    unsafe {
        let entry = ash::Entry::load().unwrap();
        let app = vk::ApplicationInfo::default().api_version(ash::vk::API_VERSION_1_3);
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).unwrap();
        let pd = instance.enumerate_physical_devices().unwrap()[0];
        let qf = instance.get_physical_device_queue_family_properties(pd).iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)).unwrap() as u32;
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let core = vk::PhysicalDeviceFeatures::default().shader_int64(true);
        let mut feats2 = vk::PhysicalDeviceFeatures2::default().features(core);
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&[1.0])];
        let mut ci = vk::DeviceCreateInfo::default().queue_create_infos(&qci)
            .push_next(&mut feats2).push_next(&mut f11).push_next(&mut f12).push_next(&mut f13);
        let dev = instance.create_device(pd, &ci, None).unwrap();
        let queue = dev.get_device_queue(qf, 0);
        let pool = dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(qf), None).unwrap();
        let cb = dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo { command_pool: pool, level: vk::CommandBufferLevel::PRIMARY, command_buffer_count: 1, ..Default::default() }).unwrap()[0];
        let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
        let n = 256usize;
        let buf = dev.create_buffer(&vk::BufferCreateInfo { size: (n*4) as _, usage: vk::BufferUsageFlags::STORAGE_BUFFER, ..Default::default() }, None).unwrap();
        let reqs = dev.get_buffer_memory_requirements(buf);
        let mp = instance.get_physical_device_memory_properties(pd);
        let hv = (0..mp.memory_type_count as usize).find(|i| reqs.memory_type_bits & (1<<i) != 0 && mp.memory_types[*i].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)).unwrap() as u32;
        let mem = dev.allocate_memory(&vk::MemoryAllocateInfo { allocation_size: reqs.size, memory_type_index: hv, ..Default::default() }, None).unwrap();
        dev.bind_buffer_memory(buf, mem, 0).unwrap();
        let code = std::fs::read("src/vulkan/spv/gelu.spv").unwrap();
        let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect();
        let module = dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).unwrap();
        let stage = vk::PipelineShaderStageCreateInfo { stage: vk::ShaderStageFlags::COMPUTE, module, p_name: b"main\0".as_ptr().cast(), ..Default::default() };
        let layout = dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None).unwrap();
        let pipe = dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo { stage, layout, ..Default::default() }], None).map_err(|(p,e)| anyhow::anyhow!("{e:?}")).unwrap()[0];
        dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::RELEASE_RESOURCES).unwrap();
        dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).unwrap();
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
        dev.cmd_dispatch(cb, 1, 1, 1);
        dev.end_command_buffer(cb).unwrap();
        eprintln!("A: submitting");
        dev.queue_submit(queue, &[vk::SubmitInfo { command_buffer_count: 1, p_command_buffers: [cb].as_ptr(), ..Default::default() }], fence).unwrap();
        dev.wait_for_fences(&[fence], true, u64::MAX).unwrap();
        eprintln!("A: OK");
    }
}

fn phase_b() {
    let vk = sdrsc_lib::vulkan::Vk::new(0).unwrap();
    let n = 256usize;
    let (b, m) = vk.vk_alloc_pub(n).unwrap();
    vk.vk_upload_pub(b, &vec![0.5f32; n]).unwrap();
    let a = vk.vk_addr_pub(b);
    let r = vk.vk_run_pub("gelu", &[a, a], &[n as u64], [1,1,1]);
    eprintln!("B: run -> {:?}", r.as_ref().err().map(|e| e.to_string()));
}

fn phase_b_raw() {
    // Exactly Vk::new's setup but with raw ash calls in THIS binary.
    unsafe {
        let entry = ash::Entry::load().unwrap();
        let app = vk::ApplicationInfo::default().api_version(ash::vk::API_VERSION_1_3);
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).unwrap();
        let pd = instance.enumerate_physical_devices().unwrap()[0];
        let qf = instance.get_physical_device_queue_family_properties(pd).iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)).unwrap() as u32;
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let core = vk::PhysicalDeviceFeatures::default().shader_int64(true);
        let mut feats2 = vk::PhysicalDeviceFeatures2::default().features(core);
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&[1.0])];
        let mut ci = vk::DeviceCreateInfo::default().queue_create_infos(&qci)
            .push_next(&mut feats2).push_next(&mut f11).push_next(&mut f12).push_next(&mut f13);
        let dev = instance.create_device(pd, &ci, None).unwrap();
        let queue = dev.get_device_queue(qf, 0);
        let pool = dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(qf), None).unwrap();
        let cb = dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo { command_pool: pool, level: vk::CommandBufferLevel::PRIMARY, command_buffer_count: 1, ..Default::default() }).unwrap()[0];
        let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
        let n = 256usize;
        let bda_flag = std::env::var("BDA_FLAG").is_ok();
        let mut f2 = vk::BufferUsageFlags2CreateInfoKHR::default().usage(vk::BufferUsageFlags2KHR::SHADER_DEVICE_ADDRESS);
        let buf_ci = vk::BufferCreateInfo { size: (n*4) as _, usage: vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST, sharing_mode: vk::SharingMode::EXCLUSIVE, ..Default::default() };
        let buf = if bda_flag { dev.create_buffer(&buf_ci.push_next(&mut f2), None) } else { dev.create_buffer(&buf_ci, None) }.unwrap();
        let reqs = dev.get_buffer_memory_requirements(buf);
        let mp = instance.get_physical_device_memory_properties(pd);
        let hv = (0..mp.memory_type_count as usize).find(|i| reqs.memory_type_bits & (1<<i) != 0 && mp.memory_types[*i].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)).unwrap() as u32;
        let mem = dev.allocate_memory(&vk::MemoryAllocateInfo { allocation_size: reqs.size, memory_type_index: hv, ..Default::default() }, None).unwrap();
        dev.bind_buffer_memory(buf, mem, 0).unwrap();
        // address buffer like the engine
        let ab = dev.create_buffer(&vk::BufferCreateInfo { size: 64, usage: vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST, ..Default::default() }, None).unwrap();
        let areqs = dev.get_buffer_memory_requirements(ab);
        let amem = dev.allocate_memory(&vk::MemoryAllocateInfo { allocation_size: areqs.size, memory_type_index: hv, ..Default::default() }, None).unwrap();
        dev.bind_buffer_memory(ab, amem, 0).unwrap();
        let aptr = dev.map_memory(amem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *mut u64;
        std::ptr::write_bytes(aptr, 0, 8);
        let bda = dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo { buffer: buf, ..Default::default() });
        *aptr = bda; // engine writes addrs into the mapped address buffer
        let dsl = dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo { binding_count: 1,
            p_bindings: [vk::DescriptorSetLayoutBinding { binding: 0, descriptor_type: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1, stage_flags: vk::ShaderStageFlags::COMPUTE, ..Default::default() }].as_ptr() as *const _,
            ..Default::default() }, None).unwrap();
        let dpool = dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo { max_sets: 1, pool_size_count: 1,
            p_pool_sizes: [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1, ..Default::default() }].as_ptr() as *const _,
            ..Default::default() }, None).unwrap();
        let ds = dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo { descriptor_pool: dpool, descriptor_set_count: 1, p_set_layouts: &dsl as *const _ as *const _, ..Default::default() }).unwrap()[0];
        dev.update_descriptor_sets(&[vk::WriteDescriptorSet { dst_set: ds, dst_binding: 0, dst_array_element: 0, descriptor_count: 1, descriptor_type: vk::DescriptorType::STORAGE_BUFFER, p_buffer_info: &vk::DescriptorBufferInfo { buffer: ab, offset: 0, range: vk::WHOLE_SIZE }, ..Default::default() }], &[]);
        let code = std::fs::read("src/vulkan/spv/gelu.spv").unwrap();
        let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect();
        let module = dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).unwrap();
        let layout = dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[dsl]).push_constant_ranges(&[vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(128)]), None).unwrap();
        let pipe = dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo {
            stage: vk::PipelineShaderStageCreateInfo { stage: vk::ShaderStageFlags::COMPUTE, module, p_name: b"main\0".as_ptr().cast(), ..Default::default() },
            layout, ..Default::default() }], None).map_err(|(p,e)| anyhow::anyhow!("{e:?}")).unwrap()[0];
        let mut pc = vec![0u8; 128];
        pc[0..8].copy_from_slice(&(n as u64).to_le_bytes());
        pc[64..72].copy_from_slice(&bda.to_le_bytes());
        pc[72..80].copy_from_slice(&bda.to_le_bytes());
        dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::RELEASE_RESOURCES).unwrap();
        dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).unwrap();
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
        dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[ds], &[]);
        dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
        dev.cmd_dispatch(cb, 1, 1, 1);
        dev.end_command_buffer(cb).unwrap();
        eprintln!("B-raw: submitting");
        dev.queue_submit(queue, &[vk::SubmitInfo { command_buffer_count: 1, p_command_buffers: [cb].as_ptr(), ..Default::default() }], fence).unwrap();
        dev.wait_for_fences(&[fence], true, u64::MAX).unwrap();
        eprintln!("B-raw: OK");
    }
}

fn phase_b_raw3() {
    // phase_b_raw, then the engine's Vk::new + alloc + upload + run — isolating WHICH engine call crashes.
    phase_b_raw();
    unsafe {
        let entry = ash::Entry::load().unwrap();
        let app = vk::ApplicationInfo::default().api_version(ash::vk::API_VERSION_1_3);
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).unwrap();
        let pd = instance.enumerate_physical_devices().unwrap()[0];
        let qf = instance.get_physical_device_queue_family_properties(pd).iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)).unwrap() as u32;
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let core = vk::PhysicalDeviceFeatures::default().shader_int64(true);
        let mut feats2 = vk::PhysicalDeviceFeatures2::default().features(core);
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&[1.0])];
        let mut ci = vk::DeviceCreateInfo::default().queue_create_infos(&qci)
            .push_next(&mut feats2).push_next(&mut f11).push_next(&mut f12).push_next(&mut f13);
        let dev = instance.create_device(pd, &ci, None).unwrap();
        eprintln!("RAW3: device created");
        let queue = dev.get_device_queue(qf, 0);
        let pool = dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(qf), None).unwrap();
        let cb = dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo { command_pool: pool, level: vk::CommandBufferLevel::PRIMARY, command_buffer_count: 1, ..Default::default() }).unwrap()[0];
        let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
        let n = 256usize;
        let mut f2 = vk::BufferUsageFlags2CreateInfoKHR::default().usage(vk::BufferUsageFlags2KHR::SHADER_DEVICE_ADDRESS);
        let buf = dev.create_buffer(&vk::BufferCreateInfo { size: (n*4) as _, usage: vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST, sharing_mode: vk::SharingMode::EXCLUSIVE, ..Default::default() }.push_next(&mut f2), None).unwrap();
        let reqs = dev.get_buffer_memory_requirements(buf);
        let mp = instance.get_physical_device_memory_properties(pd);
        let hv = (0..mp.memory_type_count as usize).find(|i| reqs.memory_type_bits & (1<<i) != 0 && mp.memory_types[*i].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)).unwrap() as u32;
        let mem = dev.allocate_memory(&vk::MemoryAllocateInfo { allocation_size: reqs.size, memory_type_index: hv, ..Default::default() }, None).unwrap();
        dev.bind_buffer_memory(buf, mem, 0).unwrap();
        // The engine's address buffer: STORAGE|TRANSFER, mapped, written from host.
        let ab = dev.create_buffer(&vk::BufferCreateInfo { size: 64, usage: vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST, ..Default::default() }, None).unwrap();
        let areqs = dev.get_buffer_memory_requirements(ab);
        let amem = dev.allocate_memory(&vk::MemoryAllocateInfo { allocation_size: areqs.size, memory_type_index: hv, ..Default::default() }, None).unwrap();
        dev.bind_buffer_memory(ab, amem, 0).unwrap();
        let aptr = dev.map_memory(amem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *mut u64;
        std::ptr::write_bytes(aptr, 0, 8);
        eprintln!("RAW3: address buffer mapped");
        let dsl = dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo { binding_count: 1,
            p_bindings: [vk::DescriptorSetLayoutBinding { binding: 0, descriptor_type: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1, stage_flags: vk::ShaderStageFlags::COMPUTE, ..Default::default() }].as_ptr() as *const _,
            ..Default::default() }, None).unwrap();
        let dpool = dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo { max_sets: 1, pool_size_count: 1,
            p_pool_sizes: [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1, ..Default::default() }].as_ptr() as *const _,
            ..Default::default() }, None).unwrap();
        let ds = dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo { descriptor_pool: dpool, descriptor_set_count: 1, p_set_layouts: &dsl as *const _ as *const _, ..Default::default() }).unwrap()[0];
        dev.update_descriptor_sets(&[vk::WriteDescriptorSet { dst_set: ds, dst_binding: 0, dst_array_element: 0, descriptor_count: 1, descriptor_type: vk::DescriptorType::STORAGE_BUFFER, p_buffer_info: &vk::DescriptorBufferInfo { buffer: ab, offset: 0, range: vk::WHOLE_SIZE }, ..Default::default() }], &[]);
        let code = std::fs::read("src/vulkan/spv/gelu.spv").unwrap();
        let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect();
        let module = dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).unwrap();
        let layout = dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[dsl]).push_constant_ranges(&[vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(128)]), None).unwrap();
        let pipe = dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo {
            stage: vk::PipelineShaderStageCreateInfo { stage: vk::ShaderStageFlags::COMPUTE, module, p_name: b"main\0".as_ptr().cast(), ..Default::default() },
            layout, ..Default::default() }], None).map_err(|(p,e)| anyhow::anyhow!("{e:?}")).unwrap()[0];
        eprintln!("RAW3: pipeline created");
        if std::env::var("ABORT_BEFORE").is_ok() {
            eprintln!("RAW3: aborting before submit on purpose");
            std::process::abort();
        }
        let mut pc = vec![0u8; 128];
        pc[0..8].copy_from_slice(&(n as u64).to_le_bytes());
        dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::RELEASE_RESOURCES).unwrap();
        dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).unwrap();
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
        dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[ds], &[]);
        dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
        dev.cmd_dispatch(cb, 1, 1, 1);
        dev.end_command_buffer(cb).unwrap();
        eprintln!("RAW3: submitting");
        dev.queue_submit(queue, &[vk::SubmitInfo { command_buffer_count: 1, p_command_buffers: [cb].as_ptr(), ..Default::default() }], fence).unwrap();
        dev.wait_for_fences(&[fence], true, u64::MAX).unwrap();
        eprintln!("RAW3: OK");
    }
}

fn phase_b_raw2() {
    // Same as phase_b_raw but the dispatch goes through sdrsc's Vk::run (the crashing call),
    // using an engine built from scratch here? Can't inject. Instead: after BRAW's own success,
    // build the engine and run — does the engine crash even though raw ash worked in-process?
    phase_b_raw();
    phase_b();
}

fn main() {
    if std::env::var("A").is_ok() { phase_a(); }
    if std::env::var("B").is_ok() { phase_b(); }
    if std::env::var("BRAW").is_ok() { phase_b_raw(); }
    if std::env::var("BRAW2").is_ok() { phase_b_raw2(); }
    if std::env::var("BRAW3").is_ok() { phase_b_raw3(); }
}

#[allow(dead_code)]
fn phase_a_only_marker() {}
