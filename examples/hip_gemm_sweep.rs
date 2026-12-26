//! HIP backend size sweep: find the (m,k,n) sizes that trigger a GPU fault vs CPU.
use sdrsc_lib::ops::{Act, CpuEngine, Engine, HipEngine, Weight};

fn main() -> anyhow::Result<()> {
    let eng = HipEngine::new(0)?;
    let cpu = CpuEngine;
    println!("hip engine: {}", eng.name());
    let cases = [
        (64usize, 64usize, 64usize),
        (64, 256, 256),
        (64, 512, 512),
        (128, 512, 512),
        (256, 512, 512),
        (256, 768, 768),
        (512, 512, 512),
        (1024, 512, 1024),
    ];
    for (ci, (m, k, n)) in cases.iter().enumerate() {
        let (m, k, n) = (*m, *k, *n);
        let x = Act::from(&[1, m, k], (0..m * k).map(|i| ((i * 37) % 251) as f32 / 128.0 - 1.0).collect());
        let w = Weight { rows: n, cols: k, id: 1000 + ci, data: (0..n * k).map(|i| ((i * 91) % 199) as f32 / 64.0 - 1.0).collect() };
        let mut o1 = Act::zeros(&[1, m, n]);
        let mut o2 = Act::zeros(&[1, m, n]);
        cpu.gemm(&x, &w, None, &mut o1);
        let t0 = std::time::Instant::now();
        eng.gemm(&x, &w, None, &mut o2);
        let dt = t0.elapsed();
        let err = o1.data.iter().zip(o2.data.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("gemm m={m} k={k} n={n}: max err {err:.3e} ({dt:?})");
        if err > 1e-2 { println!("  *** MISMATCH ***"); }
    }
    println!("sweep done");
    Ok(())
}
