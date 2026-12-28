//! Sweep the cuda gemm over row counts to find where the kernel faults on this card.
use sdrsc_lib::ops::{Act, Engine};
fn main() -> anyhow::Result<()> {
    let eng = sdrsc_lib::ops::CudaEngine::new(0)?;
    let (k, n) = (1024usize, 2048usize);
    let w = sdrsc_lib::ops::Weight { rows: n, cols: k, data: vec![0.01f32; n * k], id: 0 };
    for &m in &[8usize, 64, 256, 1024, 2048, 4096, 8192, 16384] {
        let x = Act::from(&[m, k], vec![0.5f32; m * k]);
        let mut out = Act::zeros(&[m, n]);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| eng.gemm(&x, &w, None, &mut out)));
        // verify a sample against the CPU reference
        let mut refout = Act::zeros(&[m, n]);
        sdrsc_lib::ops::CpuEngine.gemm(&x, &w, None, &mut refout);
        let ok = r.is_ok() && out.data[..m * n.min(64)].iter().zip(refout.data.iter()).all(|(a, b)| (a - b).abs() < 1e-3 + 1e-3 * b.abs());
        println!("m={m:>6}: launch={:?} correct={ok}", r.is_ok());
    }
    Ok(())
}
