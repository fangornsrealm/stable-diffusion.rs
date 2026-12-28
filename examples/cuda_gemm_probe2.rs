//! Launch the gemm kernel directly with known inputs and dump what it computes.
use sdrsc_lib::ops::{Act, Engine};
fn main() -> anyhow::Result<()> {
    let eng = sdrsc_lib::ops::CudaEngine::new(0)?;
    // m=1, k=16, n=8: x all 1.0, w[j][i] = j*100+i
    let (m, k, n) = (64usize, 16usize, 8usize);
    let x = Act::from(&[m, k], vec![1.0f32; m * k]);
    let w = sdrsc_lib::ops::Weight { rows: n, cols: k, data: (0..n * k).map(|t| (t as f32)).collect(), id: 0 };
    let mut out = Act::zeros(&[m, n]);
    eng.gemm(&x, &w, None, &mut out);
    println!("out: {:?}", out.data);
    // expected out[j] = sum_i w[j*k+i] = sum_{i<16} (j*16+i)
    for j in 0..n {
        let e: f32 = (0..k).map(|i| (j * k + i) as f32).sum();
        println!("j={j}: gpu={} expected={e}", out.data[j]);
    }
    Ok(())
}
