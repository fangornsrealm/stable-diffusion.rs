//! Like vk_seq_probe but uses ONE shared command buffer (reset per submit with RELEASE_RESOURCES),
//! mirroring src/vulkan/mod.rs — to test the shared-CB hypothesis.
use ash::vk;

fn main() {
    let n: usize = std::env::var("N").ok().and_then(|s| s.parse().ok()).unwrap_or(256);
    unsafe {
        let app = vk::ApplicationInfo::default().api_version(ash::vk::API_VERSION_1_3);
        let entry = ash::Entry::load().unwrap();
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).unwrap();
        let pd = instance.enumerate_physical_devices().unwrap()[0];
        let qf = instance.get_physical_device_queue_family_properties(pd)
            .iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)).unwrap() as u32;
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let qci = vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&[1.0]);
        let qcis = [qci];
        let mut ci = vk::DeviceCreateInfo::default().queue_create_infos(&qcis)
            .push_next(&mut f11).push_next(&mut f12).push_next(&mut f13);
        let dev = instance.create_device(pd, &ci, None).unwrap();
        let queue = dev.get_device_queue(qf, 0);
        let mp = instance.get_physical_device_memory_properties(pd);
        let hv = (0..mp.memory_type_count as usize).find(|i| mp.memory_types[*i].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)).unwrap() as u32;
        unsafe fn mkbuf(dev: &ash::Device, hv: u32, size: u64) -> (vk::Buffer, vk::DeviceMemory) {
            let b = dev.create_buffer(&vk::BufferCreateInfo { size, usage: vk::BufferUsageFlags::STORAGE_BUFFER, ..Default::default() }, None).unwrap();
            let reqs = dev.get_buffer_memory_requirements(b);
            let m = dev.allocate_memory(&vk::MemoryAllocateInfo { allocation_size: reqs.size, memory_type_index: hv, ..Default::default() }, None).unwrap();
            dev.bind_buffer_memory(b, m, 0).unwrap();
            (b, m)
        }
        // THE SHARED CB + fence, created once (like Vk::new)
        let pool = dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(qf), None).unwrap();
        let cb = dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo { command_pool: pool, level: vk::CommandBufferLevel::PRIMARY, command_buffer_count: 1, ..Default::default() }).unwrap()[0];
        let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
        if std::env::var("MAPBUF").is_ok() {
            let ab = unsafe { mkbuf(&dev, hv, 64) };
            let ap = dev.map_memory(ab.1, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *mut u64;
            for i in 0..8 { *ap.add(i) = 0; }
            // leave it mapped for the process lifetime (like Vk::new's addr_buf)
            eprintln!("MAPBUF: leaving buffer mapped at {:p}", ap as *mut ());
        }

        let (b1, m1) = unsafe { mkbuf(&dev, hv, (n * 4) as u64) };
        let (b2, m2) = unsafe { mkbuf(&dev, hv, (n * 4) as u64) };
        for (b, _) in [(b1, m1), (b2, m2)] {
            let (stage, sm) = unsafe { mkbuf(&dev, hv, (n * 4) as u64) };
            let p = dev.map_memory(sm, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *mut f32;
            for i in 0..n { *p.add(i) = i as f32 * 0.01; }
            dev.unmap_memory(sm);
            dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::RELEASE_RESOURCES).unwrap();
            dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).unwrap();
            dev.cmd_copy_buffer(cb, stage, b, &[vk::BufferCopy { size: (n * 4) as u64, ..Default::default() }]);
            dev.end_command_buffer(cb).unwrap();
            dev.queue_submit(queue, &[vk::SubmitInfo { command_buffer_count: 1, p_command_buffers: [cb].as_ptr(), ..Default::default() }], fence).unwrap();
            dev.wait_for_fences(&[fence], true, u64::MAX).unwrap();
            dev.reset_fences(&[fence]).unwrap();
            dev.free_memory(sm, None);
            dev.destroy_buffer(stage, None);
        }
        let words: Vec<u32> = {
            let code = std::fs::read("src/vulkan/spv/gelu.spv").unwrap();
            code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        };
        let module = dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).unwrap();
        let stage = vk::PipelineShaderStageCreateInfo { stage: vk::ShaderStageFlags::COMPUTE, module, p_name: b"main\0".as_ptr().cast(), ..Default::default() };
        let mut dsl = vk::DescriptorSetLayout::null();
        let mut ds = vk::DescriptorSet::null();
        if std::env::var("MAPBUF").is_ok() && std::env::var("DESC").is_ok() {
            dsl = dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo {
                binding_count: 1,
                p_bindings: [vk::DescriptorSetLayoutBinding { binding: 0, descriptor_type: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1, stage_flags: vk::ShaderStageFlags::COMPUTE, ..Default::default() }].as_ptr() as *const _,
                ..Default::default() }, None).unwrap();
            let ab = unsafe { mkbuf(&dev, hv, 64) };
            let pool = dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo { max_sets: 1, pool_size_count: 1,
                p_pool_sizes: [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1, ..Default::default() }].as_ptr() as *const _,
                ..Default::default() }, None).unwrap();
            ds = dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo { descriptor_pool: pool, descriptor_set_count: 1, p_set_layouts: &dsl as *const _ as *const vk::DescriptorSetLayout, ..Default::default() }).unwrap()[0];
            dev.update_descriptor_sets(&[vk::WriteDescriptorSet { dst_set: ds, dst_binding: 0, dst_array_element: 0, descriptor_count: 1, descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                p_buffer_info: &vk::DescriptorBufferInfo { buffer: ab.0, offset: 0, range: vk::WHOLE_SIZE }, ..Default::default() }], &[]);
        }
        let dsls: [vk::DescriptorSetLayout; 1] = [dsl];
        let dl: [vk::DescriptorSetLayout; 0] = [];
        let layout = dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default()
            .set_layouts(if std::env::var("DESC").is_ok() { &dsls } else { &dl })
            .push_constant_ranges(&[vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(128)]), None).unwrap();
        let pipe = dev.create_compute_pipelines(vk::PipelineCache::null(),
            &[vk::ComputePipelineCreateInfo { stage, layout, ..Default::default() }], None).unwrap()[0];
        let a1 = dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo { buffer: b1, ..Default::default() });
        let a2 = dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo { buffer: b2, ..Default::default() });
        let mut pcb = vec![0u8; 128];
        pcb[0..8].copy_from_slice(&(n as u64).to_le_bytes());
        pcb[64..72].copy_from_slice(&a1.to_le_bytes());
        pcb[72..80].copy_from_slice(&a2.to_le_bytes());
        dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::RELEASE_RESOURCES).unwrap();
        dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).unwrap();
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
        if std::env::var("DESC").is_ok() {
            dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[ds], &[]);
        }
        dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pcb);
        dev.cmd_dispatch(cb, (n / 256) as u32 + 1, 1, 1);
        dev.end_command_buffer(cb).unwrap();
        dev.queue_submit(queue, &[vk::SubmitInfo { command_buffer_count: 1, p_command_buffers: [cb].as_ptr(), ..Default::default() }], fence).unwrap();
        dev.wait_for_fences(&[fence], true, u64::MAX).unwrap();
        dev.reset_fences(&[fence]).unwrap();
        eprintln!("DONE OK (shared cb)");
    }
}
