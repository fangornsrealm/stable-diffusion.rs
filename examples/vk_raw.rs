//! Raw-ash minimal compute probe: one SPIR-V file, one dispatch, no sdrsc engine code.
//! Usage: vk_raw <kernel.spv> [scalars-as-u64 words...]
use std::ffi::c_void;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let spv_path = args.get(1).expect("usage: vk_raw <file.spv> [scalars...]");
    let scalars: Vec<u64> = args[2..].iter().map(|s| s.parse().unwrap()).collect();
    let code = std::fs::read(spv_path).unwrap();
    let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();

    unsafe {
        let entry = ash::Entry::load().unwrap();
        let instance = entry
            .create_instance(&ash::vk::InstanceCreateInfo::default(), None)
            .unwrap();
        let mut pd = ash::Instance::enumerate_physical_devices(&instance).unwrap();
        eprintln!("{} physical devices", pd.len());
        // prefer the AMD device
        for d in &pd {
            let p = ash::Instance::get_physical_device_properties(&instance, *d);
            if p.device_type == ash::vk::PhysicalDeviceType::DISCRETE_GPU {
                pd = vec![*d];
                break;
            }
        }
        let qf = ash::Instance::get_physical_device_queue_family_properties(&instance, pd[0])
            .iter()
            .position(|q| q.queue_flags.contains(ash::vk::QueueFlags::COMPUTE))
            .unwrap() as u32;
        let mut f11 = ash::vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = ash::vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
        let mut feats = ash::vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut f11)
            .push_next(&mut f12);
        let dev = ash::Instance::create_device(
            &instance,
            pd[0],
            &ash::vk::DeviceCreateInfo::default()
                .queue_create_infos(&[ash::vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(qf)
                    .queue_priorities(&[1.0])])
                .push_next(&mut feats),
            None,
        )
        .unwrap();
        eprintln!("device ok");
        let module = ash::Device::create_shader_module(
            &dev,
            &ash::vk::ShaderModuleCreateInfo::default().code(&words),
            None,
        )
        .unwrap();
        eprintln!("module ok");
        let stage = ash::vk::PipelineShaderStageCreateInfo {
            stage: ash::vk::ShaderStageFlags::COMPUTE,
            module,
            p_name: b"main\0".as_ptr().cast(),
            ..Default::default()
        };
        let mut max_pc = 0u32;
        {
            let props = ash::Instance::get_physical_device_properties(&instance, pd[0]);
            max_pc = props.limits.max_push_constants_size;
            eprintln!("max_push_constants_size={max_pc}");
        }
        let pc_range = ash::vk::PushConstantRange {
            stage_flags: ash::vk::ShaderStageFlags::COMPUTE,
            size: 128,
            offset: 0,
        };
        let layout = ash::Device::create_pipeline_layout(
            &dev,
            &ash::vk::PipelineLayoutCreateInfo::default()
                .push_constant_ranges(&[pc_range]),
            None,
        )
        .unwrap();
        let pipe = match ash::Device::create_compute_pipelines(
            &dev,
            ash::vk::PipelineCache::null(),
            &[ash::vk::ComputePipelineCreateInfo {
                stage,
                layout,
                ..Default::default()
            }],
            None,
        ) {
            Ok(ps) => {
                assert_eq!(ps.len(), 1);
                ps.into_iter().next().unwrap()
            }
            Err((ps, e)) => {
                assert!(ps.is_empty(), "pipeline creation failed: {e:?}");
                unreachable!()
            }
        };
        eprintln!("pipeline ok");
        let mut pc = vec![0u8; 128];
        for (i, w) in scalars.iter().enumerate().take(8) {
            pc[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
        }
        let pool = ash::Device::create_command_pool(
            &dev,
            &ash::vk::CommandPoolCreateInfo::default().queue_family_index(qf),
            None,
        )
        .unwrap();
        let cb = ash::Device::allocate_command_buffers(
            &dev,
            &ash::vk::CommandBufferAllocateInfo {
                command_pool: pool,
                level: ash::vk::CommandBufferLevel::PRIMARY,
                command_buffer_count: 1,
                ..Default::default()
            },
        )
        .unwrap()[0];
        let fence = ash::Device::create_fence(
            &dev,
            &ash::vk::FenceCreateInfo::default().flags(ash::vk::FenceCreateFlags::SIGNALED),
            None,
        )
        .unwrap();
        ash::Device::wait_for_fences(&dev, &[fence], true, u64::MAX).unwrap();
        ash::Device::reset_fences(&dev, &[fence]).unwrap();
        let queue = ash::Device::get_device_queue(&dev, qf, 0);
        for it in 0..3u32 {
            ash::Device::reset_command_buffer(&dev, cb, ash::vk::CommandBufferResetFlags::empty()).unwrap();
            ash::Device::begin_command_buffer(&dev, cb, &ash::vk::CommandBufferBeginInfo::default()).unwrap();
            ash::Device::cmd_bind_pipeline(&dev, cb, ash::vk::PipelineBindPoint::COMPUTE, pipe);
            ash::Device::cmd_push_constants(
                &dev,
                cb,
                layout,
                ash::vk::ShaderStageFlags::COMPUTE,
                0,
                &pc,
            );
            ash::Device::cmd_dispatch(&dev, cb, 1, 1, 1);
            ash::Device::end_command_buffer(&dev, cb).unwrap();
            ash::Device::queue_submit(
                &dev,
                queue,
                &[ash::vk::SubmitInfo {
                    command_buffer_count: 1,
                    p_command_buffers: [cb].as_ptr(),
                    ..Default::default()
                }],
                fence,
            )
            .unwrap();
            eprintln!("iter {it}: submit ok, waiting...");
            let w = ash::Device::wait_for_fences(&dev, &[fence], true, 5_000_000_000);
            eprintln!("iter {it}: wait -> {w:?}");
            ash::Device::reset_fences(&dev, &[fence]).unwrap();
        }
        eprintln!("RAW OK");
        let _ = std::ptr::null::<c_void>();
    }
}