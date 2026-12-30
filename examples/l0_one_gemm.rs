//! One isolated gemm launch per process, exact pipeline shape. L0_GEMM=mnk
fn main() -> anyhow::Result<()> {
    let l0 = sdrsc_lib::l0::L0::new(0)?;
    let spec = std::env::var("L0_GEMM").unwrap_or_else(|_| "320x320x1280".into());
    let mut it = spec.split('x').map(|s| s.trim().parse::<usize>().unwrap());
    let (m, k, n) = (it.next().unwrap(), it.next().unwrap(), it.next().unwrap());
    let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.01).sin()).collect();
    let w: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.007).cos()).collect();
    let xb = l0.upload(&x)?; let wb = l0.upload(&w)?;
    let ob = l0.alloc_zeroed(m * n)?;
    // The kernel's declared order: x, w, bias, out, m, n, k, has_bias. Push the bias slot (index 2)
    // even when unused: a hole in the pushed arg table shifts every later argument.
    let args: Vec<(u32, u64)> = vec![
        (0, xb.addr()), (1, wb.addr()), (2, 0), (3, ob.addr()),
        (4, m as u64), (5, n as u64), (6, k as u64), (7, 0u64),
    ];
    let groups = (m + 7) / 8;
    let iters: usize = std::env::var("L0_ITERS").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let kernel = std::env::var("L0_KERNEL").unwrap_or_else(|_| "gemm".into());
    let t0 = std::time::Instant::now();
    for it in 0..iters {
        if let Err(e) = l0.run(Box::leak(kernel.clone().into_boxed_str()) as &'static str, &args, [groups, 1, 1]) {
            println!("{spec}: iter {it} FAILED {e:#} (after {:?})", t0.elapsed());
            std::process::exit(1);
        }
    }
    println!("{spec}: {iters} ok ({:?})", t0.elapsed());
    Ok(())
}