//! The exact suspect sequence: gemm #15 (m=4096 k=320 n=2560), gemm #16 (m=4096 k=320 n=1280)
//! with the real resident weight cache, then the attn kernels the pipeline runs around them.
use sdrsc_lib::ops::{Act, Engine};
fn main() -> anyhow::Result<()> {
    let eng = sdrsc_lib::ops::CudaEngine::new(0)?;
    for &(m, k, n) in &[(4096usize, 320usize, 2560usize), (4096, 320, 1280)] {
        let x = Act::from(&[m, k], vec![0.5f32; m * k]);
        let w = sdrsc_lib::ops::Weight { rows: n, cols: k, data: vec![0.01f32; n * k], id: 7 };
        let mut out = Act::zeros(&[m, n]);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| eng.gemm(&x, &w, None, &mut out)));
        println!("gemm m={m} k={k} n={n}: {:?}", r.is_ok());
    }
    // gelu n=1310720 (grid 5120)
    {
        let x = Act::from(&[1310720usize], vec![0.5f32; 1310720]);
        let mut out = Act::zeros(&[1310720usize]);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| eng.gelu(&x, &mut out)));
        println!("gelu 1310720: {:?}", r.is_ok());
    }
    // attn 4096x320 (the causal CLIP one)
    {
        let q = Act::from(&[1, 4096, 5, 64], vec![0.1f32; 4096*5*64]);
        let k = Act::from(&[1, 320, 5, 64], vec![0.1f32; 320*5*64]);
        let v = Act::from(&[1, 320, 5, 64], vec![0.1f32; 320*5*64]);
        let mut out = Act::zeros(&[1, 4096, 5, 64]);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| eng.attention(&q, &k, &v, &mut out)));
        println!("attn 4096x320: {:?}", r.is_ok());
    }
    Ok(())
}
