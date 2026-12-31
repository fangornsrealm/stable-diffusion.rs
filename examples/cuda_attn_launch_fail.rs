// Repro: the attn kernel launch fails with a large grid (SDXL self-attn at 1024x768 uses
// (b*nq, nh) = (12288, 8) blocks) while the same kernel with a small grid succeeds.
// Run: cargo run --release --example cuda_attn_launch_fail --features cuda-rtc
use sdrsc_lib::ops::Engine;
fn main() -> anyhow::Result<()> {
    let eng = sdrsc_lib::ops::CudaEngine::new(0)?;
    let (nhq, nhk, hd) = (8usize, 8usize, 64usize);
    for nq in [77usize, 256, 1024, 4096, 12288, 12296] {
        let q = sdrsc_lib::ops::Act::from(&[1, nq, nhq, hd], vec![0.1f32; nq * nhq * hd]);
        let k = sdrsc_lib::ops::Act::from(&[1, nq, nhk, hd], vec![0.1f32; nq * nhk * hd]);
        let v = sdrsc_lib::ops::Act::from(&[1, nq, nhk, hd], vec![0.1f32; nq * nhk * hd]);
        let mut out = sdrsc_lib::ops::Act::zeros(&[1, nq, nhq, hd]);
        let t = std::time::Instant::now();
        eng.attention(&q, &k, &v, &mut out);
        let nan = out.data.iter().filter(|v| v.is_nan()).count();
        println!("nq={nq} grid=({nq},{nhq}) shared={} elapsed={:?} nans={}", nq * nhk * 4, t.elapsed(), nan);
    }
    Ok(())
}