//! Reproduce the pipeline's first-kernel wedge in isolation: the real gemm shape.
use sdrsc_lib::l0::L0;

fn main() -> anyhow::Result<()> {
    let l0 = L0::new(0)?;
    // The pipeline's first gemm: x (320, 320), w (1280, 320), bias (1, 320 -> 1 elem), out (320, 1280)
    let spec = std::env::var("L0_GEMM").unwrap_or_else(|_| "320x320x1280".into());
    let mut it = spec.split('x').map(|s| s.trim().parse::<usize>().unwrap());
    let (m, k, n) = (it.next().unwrap(), it.next().unwrap(), it.next().unwrap());
    // L0_GEMM_ORDER=knm swaps the layout meaning (m*k rows of w become the output dim)
    if std::env::var_os("L0_GEMM_ORDER").is_some() {
        // reinterpret: use (n, m, k) as (rows-out, out-cols, red)
        let (a, b, c) = (n, m, k);
        let (m2, k2, n2) = (a, b, c);
        let _ = (m2, k2, n2);
    }
    let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.01).sin()).collect();
    let w: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.007).cos()).collect();
    let bias: Vec<f32> = vec![0.0];
    let xb = l0.upload(&x)?;
    let wb = l0.upload(&w)?;
    let bb = l0.upload(&bias)?;
    let ob = l0.alloc_zeroed(m * n)?;
    let args = vec![
        (0u32, xb.addr()), (1, wb.addr()), (2, bb.addr()), (3, ob.addr()),
        (4, m as u64), (5, n as u64), (6, k as u64), (7, 1u64),
    ];
    let groups = (m + 7) / 8;
    let iters: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(20);
    let t0 = std::time::Instant::now();
    for it in 0..iters {
        match l0.run("gemm", &args, [groups, 1, 1]) {
            Ok(()) => {}
            Err(e) => { println!("iter {it} FAILED: {e:#} (after {:?})", t0.elapsed()); return Ok(()); }
        }
        if it % 5 == 0 { println!("iter {it} ok ({:?})", t0.elapsed()); }
    }
    // verify one row against a CPU reference
    let mut out = vec![0.0f32; m * n];
    l0.download(&ob, &mut out)?;
    let mut worst = 0.0f32;
    for r in [0, 1, m - 1] {
        for c in [0, 5, n - 1] {
            let mut acc = 0.0;
            for kk in 0..k { acc += x[r * k + kk] * w[c * k + kk]; }
            let rel = (out[r * n + c] - acc).abs() / (acc.abs() + 1e-6);
            worst = worst.max(rel);
        }
    }
    println!("{iters} gemm launches ok, worst rel err {worst:.2e} ({:?})", t0.elapsed());
    Ok(())
}