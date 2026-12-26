//! Shared-CB probe: TWO uploads (shared cb each) then ONE compute dispatch, all on the same shared
//! command buffer + fence — mirroring vk_min's exact call pattern through Vk-style shared state.
use ash::vk;
fn main() {
    let n = 256usize;
    unsafe {
        let app = vk::ApplicationInfo::default().api_version(ash::vk::API_VERSION_1_3);
        let entry = ash::Entry::load().unwrap();
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).unwrap();
        let devs = instance.enumerate_physical_devices().unwrap();
        let pd = devs[0];
        let qf = instance.get_physical_device_queue_family_properties(pd).iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)).unwrap() as u32;
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let qci = vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&[1.0]);
        let qcis = [qci];
        let mut ci = vk::DeviceCreateInfo::default().queue_create_infos(&qcis).push_next(&mut f11).push_next(&mut f12).push_next(&mut f13);
        let dev = instance.create_device(pd, &ci, None).unwrap();
        let queue = dev.get_device_queue(qf, 0);
        let pool = dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(qf), None).unwrap();
        let cb = dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo { command_pool: pool, level: vk::CommandBufferLevel::PRIMARY, command_buffer_count: 1, ..Default::default() }).unwrap()[0];
        let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
        let mp = instance.get_physical_device_memory_properties(pd);
        let hv = (0..mp.memory_type_count as usize).find(|i| mp.memory_types[*i].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)).unwrap() as u32;
        unsafe fn mkbuf(dev: &ash::Device, hv: u32, size: u64) -> (vk::Buffer, vk::DeviceMemory) {
            let b = dev.create_buffer(&vk::BufferCreateInfo { size, usage: vk::BufferUsageFlags::STORAGE_BUFFER, sharing_mode: vk::SharingMode::EXCLUSIVE, ..Default::default() }, None).unwrap();
            let reqs = dev.get_buffer_memory_requirements(b);
            let m = dev.allocate_memory(&vk::MemoryAllocateInfo { allocation_size: reqs.size, memory_type_index: hv, ..Default::default() }, None).unwrap();
            dev.bind_buffer_memory(b, m, 0).unwrap();
            (b, m)
        }
        unsafe fn submit_copy(dev: &ash::Device, queue: vk::Queue, cb: vk::CommandBuffer, fence: vk::Fence, src: vk::Buffer, dst: vk::Buffer, size: u64) {
            dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::RELEASE_RESOURCES).unwrap();
            dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).unwrap();
            dev.cmd_copy_buffer(cb, src, dst, &[vk::BufferCopy { size, ..Default::default() }]);
            dev.end_command_buffer(cb).unwrap();
            dev.queue_submit(queue, &[vk::SubmitInfo { command_buffer_count: 1, p_command_buffers: [cb].as_ptr(), ..Default::default() }], fence).unwrap();
            dev.wait_for_fences(&[fence], true, u64::MAX).unwrap();
            dev.reset_fences(&[fence]).unwrap();
        }
        // vk_min order: alloc b; upload(b); alloc o; run(gelu); download(o)
        let (b, m1) = unsafe { mkbuf(&dev, hv, (n * 4) as u64) };
        let (stage, sm) = unsafe { mkbuf(&dev, hv, (n * 4) as u64) };
        let p = dev.map_memory(sm, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *mut f32;
        for i in 0..n { *p.add(i) = i as f32 * 0.01; }
        dev.unmap_memory(sm);
        unsafe { submit_copy(&dev, queue, cb, fence, stage, b, (n * 4) as u64) };
        eprintln!("upload1 ok");
        dev.free_memory(sm, None); dev.destroy_buffer(stage, None);
        let (o, m2) = unsafe { mkbuf(&dev, hv, (n * 4) as u64) };
        let words: Vec<u32> = { let c = std::fs::read("src/vulkan/spv/gelu.spv").unwrap(); c.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
        let module = dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).unwrap();
        let stage2 = vk::PipelineShaderStageCreateInfo { stage: vk::ShaderStageFlags::COMPUTE, module, p_name: b"main\0".as_ptr().cast(), ..Default::default() };
        let layout = dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&[vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(128)]), None).unwrap();
        let pipe = dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo { stage: stage2, layout, ..Default::default() }], None).unwrap()[0];
        let ab = dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo { buffer: b, ..Default::default() });
        let ao = dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo { buffer: o, ..Default::default() });
        let mut pcb = vec![0u8; 128];
        pcb[0..8].copy_from_slice(&(n as u64).to_le_bytes());
        pcb[64..72].copy_from_slice(&ab.to_le_bytes());
        pcb[72..80].copy_from_slice(&ao.to_le_bytes());
        dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::RELEASE_RESOURCES).unwrap();
        dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).unwrap();
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
        dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pcb);
        dev.cmd_dispatch(cb, 2, 1, 1);
        dev.end_command_buffer(cb).unwrap();
        dev.queue_submit(queue, &[vk::SubmitInfo { command_buffer_count: 1, p_command_buffers: [cb].as_ptr(), ..Default::default() }], fence).unwrap();
        dev.wait_for_fences(&[fence], true, u64::MAX).unwrap();
        eprintln!("DONE OK");
        let _ = (m1, m2);
    }
}
