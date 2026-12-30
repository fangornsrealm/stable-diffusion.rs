//! Arg-table probe: does the gemm wedge depend on the pushed argument table?
//! L0_BIAS=0|1 (push a real bias buffer at index 2), L0_NARGS=n (truncate the table to n args).
use sdrsc_lib::l0::L0;

fn main() -> anyhow::Result<()> {
    let l0 = L0::new(0)?;
    let (m, k, n) = (8usize, 64usize, 64usize);
    let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.01).sin()).collect();
    let w: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.007).cos()).collect();
    let xb = l0.upload(&x)?; let wb = l0.upload(&w)?;
    let bias = std::env::var("L0_BIAS").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
    let mut args: Vec<(u32, u64)> = vec![(0, xb.addr()), (1, wb.addr())];
    let mut bb = None;
    if bias == 1 {
        let b = l0.upload(&x[..n])?;
        args.push((2, b.addr()));
        bb = Some(b);
    } else {
        args.push((2, 0)); // null bias pointer
    }
    let ob = l0.alloc_zeroed(m * n)?;
    args.push((3, ob.addr()));
    args.push((4, m as u64)); args.push((5, n as u64)); args.push((6, k as u64)); args.push((7, bias as u64));
    let nargs: usize = std::env::var("L0_NARGS").ok().and_then(|s| s.parse().ok()).unwrap_or(args.len());
    args.truncate(nargs);
    match l0.run("gemm", &args, [(m + 7) / 8, 1, 1]) {
        Ok(()) => println!("nargs={nargs} bias={bias}: ok"),
        Err(e) => println!("nargs={nargs} bias={bias}: FAILED {e:#}"),
    }
    Ok(())
}