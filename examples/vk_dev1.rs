use sdrsc_lib::vulkan::Vk;
fn main() -> anyhow::Result<()> {
    let vk = Vk::new(1)?;
    println!("device: {}", vk.name());
    let n = 256usize;
    let (b, m) = vk.alloc(n)?;
    let data: Vec<f32> = (0..n).map(|i| i as f32 * 0.01).collect();
    vk.upload(b, &data)?;
    let (o, om) = vk.alloc(n)?;
    vk.run("gelu", &[vk.addr(b), vk.addr(o)], &[n as u64], [2,1,1])?;
    let mut out = vec![0.0f32; n];
    vk.download(o, &mut out)?;
    println!("DONE out[1]={}", out[1]);
    Ok(())
}
