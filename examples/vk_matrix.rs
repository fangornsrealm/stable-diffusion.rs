//! Bisect the RADV create_compute_pipelines SIGSEGV: try several pipelines in one process,
//! printing before each create. Usage: vk_matrix <mode>
//! modes: ssbo | pc | u64arr | kernels
use std::ffi::c_void;

unsafe fn try_create(dev: ash::Device, words: &[u32], use_desc: bool, has_pc: bool) -> Result<(), String> {
    let module = ash::Device::create_shader_module(&dev, &ash::vk::ShaderModuleCreateInfo::default().code(words), None)
        .map_err(|e| format!("module {e:?}"))?;
    let stage = ash::vk::PipelineShaderStageCreateInfo {
        stage: ash::vk::ShaderStageFlags::COMPUTE,
        module,
        p_name: b"main\0".as_ptr().cast(),
        ..Default::default()
    };
    let mut dsl = ash::vk::DescriptorSetLayout::null();
    if use_desc {
        dsl = ash::Device::create_descriptor_set_layout(&dev, &ash::vk::DescriptorSetLayoutCreateInfo {
            binding_count: 1,
            p_bindings: [ash::vk::DescriptorSetLayoutBinding {
                binding: 0, descriptor_type: ash::vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1,
                stage_flags: ash::vk::ShaderStageFlags::COMPUTE, ..ash::vk::DescriptorSetLayoutBinding::default()
            }].as_ptr() as *const ash::vk::DescriptorSetLayoutBinding,
            ..Default::default()
        }, None).map_err(|e| format!("dsl {e:?}"))?;
    }
    let mut ci = ash::vk::PipelineLayoutCreateInfo::default();
    ci.p_set_layouts = if use_desc { [dsl].as_ptr() } else { std::ptr::null() };
    ci.set_layout_count = if use_desc { 1 } else { 0 };
    let mut ranges = [ash::vk::PushConstantRange::default(); 1];
    ranges[0].stage_flags = ash::vk::ShaderStageFlags::COMPUTE;
    ranges[0].size = 128;
    ci.p_push_constant_ranges = if has_pc { ranges.as_ptr() } else { std::ptr::null() };
    ci.push_constant_range_count = if has_pc { 1 } else { 0 };
    let layout = ash::Device::create_pipeline_layout(&dev, &ci, None).map_err(|e| format!("layout {e:?}"))?;
    eprintln!("  layout ok");
    let ps = ash::Device::create_compute_pipelines(&dev, ash::vk::PipelineCache::null(),
        &[ash::vk::ComputePipelineCreateInfo { stage, layout, ..Default::default() }], None);
    match ps {
        Ok(p) if !p.is_empty() => { eprintln!("  pipeline OK"); Ok(()) }
        Ok(p) => Err(format!("empty pipeline list")),
        Err((_, e)) => Err(format!("pipeline err {e:?}")),
    }
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_default();
    let files: Vec<&str> = match mode.as_str() {
        "ssbo" => vec!["min_ssbo.spv"],
        "pc" => vec!["m_pc.spv"],
        "u64arr" => vec!["m_u64arr.spv"],
        "kernels" => vec!["../src/vulkan/spv/add.spv", "../src/vulkan/spv/gelu.spv", "../src/vulkan/spv/silu.spv", "../src/vulkan/spv/silu_mul.spv", "../src/vulkan/spv/norm_rows.spv", "../src/vulkan/spv/lincomb.spv", "../src/vulkan/spv/attn.spv", "../src/vulkan/spv/gemm.spv"],
        _ => { eprintln!("usage: vk_matrix <ssbo|pc|u64arr|kernels>"); return; }
    };
    unsafe {
        let entry = ash::Entry::load().unwrap();
        let instance = entry.create_instance(&ash::vk::InstanceCreateInfo::default(), None).unwrap();
        let pd = ash::Instance::enumerate_physical_devices(&instance).unwrap();
        let qf = ash::Instance::get_physical_device_queue_family_properties(&instance, pd[0])
            .iter().position(|q| q.queue_flags.contains(ash::vk::QueueFlags::COMPUTE)).unwrap() as u32;
        let dev = ash::Instance::create_device(&instance, pd[0], &ash::vk::DeviceCreateInfo::default()
            .queue_create_infos(&[ash::vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&[1.0])]),
            None).unwrap();
        for f in &files {
            let code = std::fs::read(f).unwrap_or_else(|e| panic!("{f}: {e}"));
            let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            eprintln!("== {f}");
            let r = try_create(dev.clone(), &words, mode == "ssbo", mode != "ssbo");            eprintln!("== {f}: {r:?}");
        }
        let _ = std::ptr::null::<c_void>();
    }
}