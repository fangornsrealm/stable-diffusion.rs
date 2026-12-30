fn main() -> anyhow::Result<()> {
    let l0 = sdrsc_lib::l0::L0::new(0)?;
    let z = l0.alloc_zeroed(1024)?;
    let src: Vec<f32> = (0..1024).map(|i| i as f32).collect();
    let up = l0.upload(&src)?;
    let mut dst = vec![0.0f32; 1024];
    l0.download(&up, &mut dst)?;
    println!("roundtrip ok: {}", dst == src);
    Ok(())
}
