//! Procedure probe: one gemm shape repeated, for bisecting loader wedges. L0_GEMM=mnk, L0_ITERS=n.
use sdrsc_lib::l0::L0;

fn main() -> anyhow::Result<()> {
    let l0 = L0::new(0)?;
    let iters: usize = std::env::var("L0_ITERS").ok().and_then(|s| s.parse().ok()).unwrap_or(20);
    let spec = std::env::var("L0_GEMM").unwrap_or_else(|_| "320x320x1280".into());
    let mut it = spec.split('x').map(|s| s.trim().parse::<usize>().unwrap());
    let (m, k, n) = (it.next().unwrap(), it.next().unwrap(), it.next().unwrap());
    let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.01).sin()).collect();
    let w: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.007).cos()).collect();
    let xb = l0.upload(&x)?; let wb = l0.upload(&w)?; let ob = l0.alloc_zeroed(m * n)?;
    let args: Vec<(u32, u64)> = vec![
        (0, xb.addr()), (1, wb.addr()), (2, 0), (3, ob.addr()),
        (4, m as u64), (5, n as u64), (6, k as u64), (7, 0),
    ];
    let t0 = std::time::Instant::now();
    for i in 0..iters {
        if let Err(e) = l0.run("gemm", &args, [(m + 7) / 8, 1, 1]) {
            println!("iter {i} FAILED {e:#} (after {:?})", t0.elapsed());
            std::process::exit(1);
        }
    }
    println!("{iters} ok ({:?})", t0.elapsed());
    Ok(())
}