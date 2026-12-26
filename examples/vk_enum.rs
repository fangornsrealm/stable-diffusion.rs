//! Enumerate all Vulkan devices with type + BDA support, mimicking Vk::new's sort.
use ash::vk;
fn main() {
    unsafe {
        let app = vk::ApplicationInfo::default().api_version(ash::vk::API_VERSION_1_3);
        let entry = ash::Entry::load().unwrap();
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).unwrap();
        let mut devs = instance.enumerate_physical_devices().unwrap();
        eprintln!("{} devices (unsorted):", devs.len());
        for (i, d) in devs.iter().enumerate() {
            let p = instance.get_physical_device_properties(*d);
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
            instance.get_physical_device_features2(*d, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut f12));
            eprintln!("  [{i}] {:?} name={:?} BDA={}", p.device_type, p.device_name_as_c_str().map(|s| s.to_string_lossy().into_owned()), f12.buffer_device_address);
        }
        devs.sort_by_key(|d| {
            let p = instance.get_physical_device_properties(*d);
            match p.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 0,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                _ => 2,
            }
        });
        eprintln!("after Vk::new sort, device[0] = {:?}", instance.get_physical_device_properties(devs[0]).device_name_as_c_str().map(|s| s.to_string_lossy().into_owned()));
    }
}
