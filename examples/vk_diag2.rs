//! Like vk_diag but loads SPIR-V files from a directory (SDRSC_VK_SPV_DIR) — bisects RADV.
fn main() -> anyhow::Result<()> {
    let _dir = std::env::args().nth(1);
    let names: Vec<&'static str> = std::env::args()
        .skip(1)
        .map(|s| s.into_boxed_str())
        .map(|b| Box::leak(b) as &'static str)
        .collect();
    let vk = sdrsc_lib::vulkan::Vk::new(0)?;
    eprintln!("device: {}", vk.name());
    if std::env::var_os("PROBE_EMPTY").is_some() {
        // Bisect probe: one minimal dispatch (the smallest kernel the backend ships)
        // to check the device survives a trivial pipeline before loading real SPV files.
        let n = 256usize;
        let (b, m) = vk.alloc(n)?;
        let (o, om) = vk.alloc(n)?;
        let data: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01).collect();
        vk.upload(b, &data)?;
        let addrs = [vk.addr(b), vk.addr(o)];
        let r = vk.run("gelu", &addrs, &[n as u64], [(n / 256) as u32 + 1, 1, 1]);
        eprintln!("probe: {r:?}");
        vk.free(b, m);
        vk.free(o, om);
        eprintln!("probe done");
        return Ok(());
    }
    for k in &names {
        let n = 256usize;
        let (b, m) = vk.alloc(n)?;
        let (o, om) = vk.alloc(n)?;
        let data: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01).collect();
        vk.upload(b, &data)?;
        let addrs = [vk.addr(b), vk.addr(o)];
        let r = vk.run(k, &addrs, &[], [2, 1, 1]);
        eprintln!("{k}: {r:?}");
        vk.free(b, m);
        vk.free(o, om);
    }
    Ok(())
}