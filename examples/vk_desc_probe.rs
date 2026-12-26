//! Isolate: same gelu pipeline as the engine, but toggle (a) descriptor-set binding and
//! (b) host-visible vs device-local buffer memory. Usage: vk_desc_probe <desc name="0|1"> [mem=hv|dl]
use ash::vk;

fn main() {
    let use_desc = std::env::var("DESC").unwrap_or_else(|_| "1".into());
    let mem_hv = std::env::var("MEM").unwrap_or_else(|_| "hv".into());
    unsafe {
        let entry = ash::Entry::load().unwrap();
        let chain_full = std::env::var("CHAIN").unwrap_or_else(|_| "f12".into());
        let api = if chain_full == "full" { ash::vk::API_VERSION_1_3 } else { ash::vk::API_VERSION_1_2 };
        let app = vk::ApplicationInfo::default().api_version(api);
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).unwrap();
        let pd = instance.enumerate_physical_devices().unwrap()[0];
        eprintln!("device: {:?}", instance.get_physical_device_properties(pd).device_type);
        let qf = instance.get_physical_device_queue_family_properties(pd)
            .iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)).unwrap() as u32;
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let qci = vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&[1.0]);
        let qcis = [qci];
        let mut ci = vk::DeviceCreateInfo::default().queue_create_infos(&qcis);
        if chain_full == "full" {
            ci = ci.push_next(&mut f11).push_next(&mut f12).push_next(&mut f13);
        } else {
            ci = ci.push_next(&mut f12);
        }
        let dev = instance.create_device(pd, &ci, None).unwrap();
        eprintln!("device created, use_desc={use_desc} mem={mem_hv}");

        // pick memory type
        let mp = instance.get_physical_device_memory_properties(pd);
        let hv_idx = (0..mp.memory_type_count as usize).find(|i| mp.memory_types[*i].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)).unwrap() as u32;
        let dl_idx = (0..mp.memory_type_count as usize).find(|i| mp.memory_types[*i].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)).unwrap() as u32;

        let words: Vec<u32> = {
            let path = std::env::var("SPV_PATH").unwrap_or_else(|_| "src/vulkan/spv/gelu.spv".into());
            let code = std::fs::read(path).unwrap();
            code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        };
        let module = dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).unwrap();
        let stage = vk::PipelineShaderStageCreateInfo { stage: vk::ShaderStageFlags::COMPUTE, module, p_name: b"main\0".as_ptr().cast(), ..Default::default() };

        let mut dsl = vk::DescriptorSetLayout::null();
        let mut ds = vk::DescriptorSet::null();
        if use_desc == "1" {
            dsl = dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo {
                binding_count: 1,
                p_bindings: [vk::DescriptorSetLayoutBinding { binding: 0, descriptor_type: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1, stage_flags: vk::ShaderStageFlags::COMPUTE, ..Default::default() }].as_ptr() as *const _,
                ..Default::default() }, None).unwrap();
            let pool = dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo { max_sets: 1, pool_size_count: 1,
                p_pool_sizes: [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1, ..Default::default() }].as_ptr() as *const _,
                ..Default::default() }, None).unwrap();
            ds = dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo { descriptor_pool: pool, descriptor_set_count: 1, p_set_layouts: &dsl as *const _ as *const vk::DescriptorSetLayout, ..Default::default() }).unwrap()[0];
        }
        let layouts: [vk::DescriptorSetLayout; 1] = [dsl];
        let empty: [vk::DescriptorSetLayout; 0] = [];
        let layout = dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default()
            .set_layouts(if use_desc == "1" { &layouts } else { &empty })
            .push_constant_ranges(&[vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(128)]), None).unwrap();
        eprintln!("layout created (set_layouts={})", use_desc);
        let pipe = dev.create_compute_pipelines(vk::PipelineCache::null(),
            &[vk::ComputePipelineCreateInfo { stage, layout, ..Default::default() }], None).unwrap()[0];
        eprintln!("pipeline created");

        // buffer with BDA, chosen mem type; upload 256 floats
        let bsize: u64 = std::env::var("BUF_SIZE").ok().and_then(|s| s.parse().ok()).unwrap_or(1024);
        let usage = if std::env::var("NO_TRANSFER").is_ok() {
            vk::BufferUsageFlags::STORAGE_BUFFER
        } else {
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST
        };
        let buf = dev.create_buffer(&vk::BufferCreateInfo { size: bsize, usage, ..Default::default() }, None).unwrap();
        let reqs = dev.get_buffer_memory_requirements(buf);
        let ty = if mem_hv == "hv" { hv_idx } else { dl_idx };
        let mem = dev.allocate_memory(&vk::MemoryAllocateInfo { allocation_size: reqs.size, memory_type_index: ty, ..Default::default() }, None).unwrap();
        dev.bind_buffer_memory(buf, mem, 0).unwrap();
        let data: Vec<f32> = (0..256).map(|i| i as f32 * 0.01).collect();
        let ptr = dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *mut f32;
        std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, 256);
        dev.unmap_memory(mem);
        if use_desc == "1" {
            dev.update_descriptor_sets(&[vk::WriteDescriptorSet { dst_set: ds, dst_binding: 0, dst_array_element: 0, descriptor_count: 1, descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                p_buffer_info: &vk::DescriptorBufferInfo { buffer: buf, offset: 0, range: vk::WHOLE_SIZE }, ..Default::default() }], &[]);
            eprintln!("descriptor set written");
        }
        let addr = dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo { buffer: buf, ..Default::default() });
        eprintln!("bda={addr:#x}");

        let queue = dev.get_device_queue(qf, 0);
        let pool = dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(qf), None).unwrap();
        let cb = dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo { command_pool: pool, level: vk::CommandBufferLevel::PRIMARY, command_buffer_count: 1, ..Default::default() }).unwrap()[0];
        let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();

        // pc: [0]=n, [8]=addr (ADR(0)), [9]=addr (ADR(1)) — gelu writes into its own input for simplicity
        let mut pcb = vec![0u8; 128];
        pcb[0..8].copy_from_slice(&256u64.to_le_bytes());
        pcb[64..72].copy_from_slice(&addr.to_le_bytes());
        pcb[72..80].copy_from_slice(&addr.to_le_bytes());
        eprintln!("about to record + submit");
        dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::RELEASE_RESOURCES).unwrap();
        dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).unwrap();
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
        if use_desc == "1" {
            dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[ds], &[]);
            eprintln!("descriptor bound in cb");
        }
        dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pcb);
        dev.cmd_dispatch(cb, 1, 1, 1);
        dev.end_command_buffer(cb).unwrap();
        eprintln!("cb recorded; submitting...");
        dev.queue_submit(queue, &[vk::SubmitInfo { command_buffer_count: 1, p_command_buffers: [cb].as_ptr(), ..Default::default() }], fence).unwrap();
        eprintln!("submitted; waiting...");
        let r = dev.wait_for_fences(&[fence], true, u64::MAX);
        eprintln!("fence wait: {r:?}");
        if r.is_ok() {
            let p = dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *const f32;
            let o = std::ptr::read(p);
            eprintln!("out[0]={o} (expect gelu(0.0)=0.0)");
            let p2 = dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *const f32;
            let v1 = std::ptr::read(p2.add(1));
            eprintln!("out[1]={v1} (gelu(0.01)≈0.005)");
        }
        eprintln!("DONE OK");
    }
}
