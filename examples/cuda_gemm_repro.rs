//! Reproduce / diagnose the real-pipeline gemm fault. usage: cuda_gemm_repro <m> <k> <n>
use sdrsc_lib::ops::{Act, Engine};
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let (m, k, n) = (args[1].parse().unwrap(), args[2].parse().unwrap(), args[3].parse().unwrap());
    let eng = sdrsc_lib::ops::CudaEngine::new(0)?;
    let w = sdrsc_lib::ops::Weight { rows: n, cols: k, data: vec![0.01f32; n * k], id: 0 };
    let x = Act::from(&[m, k], vec![0.5f32; m * k]);
    let mut out = Act::zeros(&[m, n]);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| eng.gemm(&x, &w, None, &mut out)));
    let mut refout = Act::zeros(&[m, n]);
    sdrsc_lib::ops::CpuEngine.gemm(&x, &w, None, &mut refout);
    let ok = r.is_ok() && out.data.iter().zip(refout.data.iter()).all(|(a, b)| (a - b).abs() < 1e-3 + 1e-3 * b.abs());
    println!("m={m} k={k} n={n}: launch={:?} correct={ok}", r.is_ok());
    Ok(())
}
