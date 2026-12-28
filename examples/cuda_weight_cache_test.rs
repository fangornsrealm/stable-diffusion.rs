//! Does the CudaEngine resident-weight cache return corrupted results?
use sdrsc_lib::ops::{Act, Engine};
fn main() -> anyhow::Result<()> {
    let eng = sdrsc_lib::ops::CudaEngine::new(0)?;
    // several distinct weights with distinct ids
    let specs = [(1usize, 320, 1280), (1, 1280, 1280), (4096, 320, 2560), (4096, 320, 320), (4096, 320, 1280)];
    for (i, &(m, k, n)) in specs.iter().enumerate() {
        let x = Act::from(&[m, k], vec![0.5f32; m * k]);
        let w = sdrsc_lib::ops::Weight { rows: n, cols: k, data: (0..n * k).map(|j| (j as f32 * 1e-4).sin() * 0.1).collect(), id: 1000 + i };
        let mut out = Act::zeros(&[m, n]);
        eng.gemm(&x, &w, None, &mut out);
        let mut refout = Act::zeros(&[m, n]);
        sdrsc_lib::ops::CpuEngine.gemm(&x, &w, None, &mut refout);
        let bad = out.data.iter().zip(refout.data.iter()).filter(|p| { let (a, b) = *p; !((a - b).abs() <= 1e-2 + 1e-2 * b.abs()) }).count();
        println!("gemm #{i}: m={m} k={k} n={n} w.len={len}: mismatched={bad}/{total}", i=i, m=m, k=k, n=n, len=w.data.len(), bad=bad, total=out.data.len());
        // call twice more — the cache should serve the same (correct) buffer
        for rep in 0..2 {
            let mut out2 = Act::zeros(&[m, n]);
            eng.gemm(&x, &w, None, &mut out2);
            let bad2 = out2.data.iter().zip(refout.data.iter()).filter(|p| { let (a, b) = *p; !((a - b).abs() <= 1e-2 + 1e-2 * b.abs()) }).count();
            println!("  rep{rep}: mismatched={}", bad2);
        }
    }
    Ok(())
}
