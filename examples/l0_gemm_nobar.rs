//! gemm without the trailing barriers (the barrier pattern is the wedge suspect): one k-tile per
//! launch, no double buffering — the reference step3 gemm_f keeps its x tile in registers instead.
//! L0_GEMM=mnk L0_ITERS=n
use sdrsc_lib::l0::L0;

fn main() -> anyhow::Result<()> {
    let l0 = L0::new(0)?;
    let spec = std::env::var("L0_GEMM").unwrap_or_else(|_| "8x8x64".into());
    let mut it = spec.split('x').map(|s| s.trim().parse::<usize>().unwrap());
    let (m, k, n) = (it.next().unwrap(), it.next().unwrap(), it.next().unwrap());
    let iters: usize = std::env::var("L0_ITERS").ok().and_then(|s| s.parse().ok()).unwrap_or(20);
    let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.01).sin()).collect();
    let w: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.007).cos()).collect();
    let xb = l0.upload(&x)?; let wb = l0.upload(&w)?;
    let ob = l0.alloc_zeroed(m * n)?;
    let args = vec![(0u32, xb.addr()), (1, wb.addr()), (2, ob.addr()),
        (3, m as u64), (4, n as u64), (5, k as u64), (6, 0u64)];
    let groups = (m + 7) / 8;
    let t0 = std::time::Instant::now();
    for i in 0..iters {
        if let Err(e) = l0.run("gemm_nobar", &args, [groups, 1, 1]) {
            println!("iter {i} FAILED: {e:#} (after {:?})", t0.elapsed());
            return Ok(());
        }
    }
    let mut out = vec![0.0f32; m * n];
    l0.download(&ob, &mut out)?;
    let mut worst = 0.0f32;
    for r in [0, m - 1] {
        for c in [0, n - 1] {
            let mut acc = 0.0;
            for kk in 0..k { acc += x[r * k + kk] * w[c * k + kk]; }
            let rel = (out[r * n + c] - acc).abs() / (acc.abs() + 1e-6);
            worst = worst.max(rel);
        }
    }
    println!("{iters} gemm_nobar launches ok, worst rel err {worst:.2e} ({:?})", t0.elapsed());
    Ok(())
}