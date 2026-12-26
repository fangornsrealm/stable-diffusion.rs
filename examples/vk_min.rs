//! Minimal Vulkan engine repro: alloc -> upload -> run one kernel -> download, each step announced.
use sdrsc_lib::vulkan::Vk;

fn main() -> anyhow::Result<()> {
    let vk = Vk::new(0)?;
    println!("device: {}", vk.name());

    let n = 256usize;
    let (b, m) = vk.alloc(n)?;
    println!("alloc ok");
    let data: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01).collect();
    vk.upload(b, &data)?;
    println!("upload ok");

    // gelu(x) per element: addrs=[x, y], scalars=[n]
    let (o, om) = vk.alloc(n)?;
    let ax = vk.addr(b);
    let ao = vk.addr(o);
    println!("addrs x={ax:#x} o={ao:#x}");
    vk.run_dbg("gelu", &[ax, ao], &[n as u64], [(n / 256) as u32 + 1, 1, 1])?;
    println!("gelu run ok");
    let mut out = vec![0.0f32; n];
    vk.download(o, &mut out)?;
    println!("download ok: out[0..4]={:?}", &out[..4]);

    vk.free(b, m);
    vk.free(o, om);
    println!("DONE");
    Ok(())
}
