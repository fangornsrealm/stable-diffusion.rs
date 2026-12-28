use sdrsc_lib::ops::{Act, Engine};
fn main() -> anyhow::Result<()> {
    let eng = sdrsc_lib::ops::CudaEngine::new(0)?;
    let (nq, nk, hd) = (4096usize, 4096usize, 64usize);
    let q = Act::from(&[1, nq, 5, hd], vec![0.1f32; nq*5*hd]);
    let k = Act::from(&[1, nk, 5, hd], vec![0.1f32; nk*5*hd]);
    let v = Act::from(&[1, nk, 5, hd], vec![0.1f32; nk*5*hd]);
    let mut out = Act::zeros(&[1, nq, 5, hd]);
    let t = std::time::Instant::now();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| eng.attention(&q, &k, &v, &mut out)));
    println!("attn 4096x4096x64x5heads: {:?} in {:.2?}", r.is_ok(), t.elapsed());
    let (nq2, nk2) = (4096usize, 320usize);
    let q2 = Act::from(&[1, nq2, 5, hd], vec![0.1f32; nq2*5*hd]);
    let k2 = Act::from(&[1, nk2, 5, hd], vec![0.1f32; nk2*5*hd]);
    let v2 = Act::from(&[1, nk2, 5, hd], vec![0.1f32; nk2*5*hd]);
    let mut out2 = Act::zeros(&[1, nq2, 5, hd]);
    let t = std::time::Instant::now();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| eng.attention(&q2, &k2, &v2, &mut out2)));
    println!("attn 4096x320x64x5heads: {:?} in {:.2?}", r.is_ok(), t.elapsed());
    Ok(())
}
