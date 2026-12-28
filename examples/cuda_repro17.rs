//! Replay the exact call sequence of the failing pipeline run (gemm #1..#17 shapes) against a fresh
//! CUDA engine to see whether the fault depends on the sequence, not just the shape.
use sdrsc_lib::ops::{Act, Engine};
fn main() -> anyhow::Result<()> {
    let eng = sdrsc_lib::ops::CudaEngine::new(0)?;
    // shapes observed in the log, in order: (m,k,n)
    let shapes: &[(usize, usize, usize)] = &[
        (1, 768, 768), (4096, 320, 320), (4096, 320, 320), (4096, 320, 320),
        (4096, 320, 320), (4096, 320, 320), (4096, 320, 320), (4096, 320, 320),
        (4096, 320, 320), (4096, 320, 320), (4096, 320, 320), (1, 1, 768), (1, 1, 768),
        (4096, 320, 320), (4096, 320, 2560), (4096, 320, 1280),
    ];
    let mut cache: std::collections::HashMap<usize, sdrsc_lib::ops::Act> = Default::default();
    for (i, &(m, k, n)) in shapes.iter().enumerate() {
        let x = Act::from(&[m, k], vec![0.5f32; m * k]);
        let w = sdrsc_lib::ops::Weight { rows: n, cols: k, data: vec![0.01f32; n * k], id: i };
        let mut out = Act::zeros(&[m, n]);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| eng.gemm(&x, &w, None, &mut out)));
        println!("gemm #{}: m={m} k={k} n={n} -> {:?}", i + 1, r.is_ok());
        if r.is_err() { println!("FAULT at #{}", i + 1); break; }
    }
    Ok(())
}
