//! Wedge probe: does the gemm wedge follow the launch count or the allocation sizes?
//! L0_MODE=count|size  L0_K=...  L0_WF=<w floats>  L0_XF=<x floats>  L0_ITERS=...
//! (L0_MODE=count runs `iters` launches of one shape; L0_MODE=size runs one launch per k.)
use sdrsc_lib::l0::L0;

fn main() -> anyhow::Result<()> {
    let l0 = L0::new(0)?;
    let mode = std::env::var("L0_MODE").unwrap_or_else(|_| "count".into());
    let iters: usize = std::env::var("L0_ITERS").ok().and_then(|s| s.parse().ok()).unwrap_or(20);
    let xf: usize = std::env::var("L0_XF").ok().and_then(|s| s.parse().ok()).unwrap_or(512);
    let wf: usize = std::env::var("L0_WF").ok().and_then(|s| s.parse().ok()).unwrap_or(4096);
    if mode == "count" {
        let (m, k, n) = (8usize, 64usize, 64usize);
        let x: Vec<f32> = (0..xf).map(|i| ((i as f32) * 0.01).sin()).collect();
        let w: Vec<f32> = (0..wf).map(|i| ((i as f32) * 0.007).cos()).collect();
        let xb = l0.upload(&x)?; let wb = l0.upload(&w)?;
        let ob = l0.alloc_zeroed(m * n)?;
        let args = vec![(0u32, xb.addr()), (1, wb.addr()), (2, 0), (3, ob.addr()),
            (4, m as u64), (5, n as u64), (6, k as u64), (7, 0u64)];
        for it in 0..iters {
            if let Err(e) = l0.run("gemm", &args, [(m + 7) / 8, 1, 1]) {
                println!("count mode: iter {it} FAILED: {e:#}"); return Ok(());
            }
        }
        println!("count mode: {iters} launches ok");
    } else {
        let spec = std::env::var("L0_K").unwrap_or_else(|_| "64,128,192,256,320,512,1280".into());
        for ks in spec.split(',') {
            let k: usize = ks.trim().parse().unwrap();
            let (m, n) = (8usize, 64usize);
            let x: Vec<f32> = (0..xf).map(|i| ((i as f32) * 0.01).sin()).collect();
            let w: Vec<f32> = (0..wf.max(n * k)).map(|i| ((i as f32) * 0.007).cos()).collect();
            let xb = l0.upload(&x)?; let wb = l0.upload(&w)?;
            let ob = l0.alloc_zeroed(m * n)?;
            let args = vec![(0u32, xb.addr()), (1, wb.addr()), (2, 0), (3, ob.addr()),
                (4, m as u64), (5, n as u64), (6, k as u64), (7, 0u64)];
            match l0.run("gemm", &args, [(m + 7) / 8, 1, 1]) {
                Ok(()) => println!("size mode k={k}: ok"),
                Err(e) => { println!("size mode k={k}: FAILED {e:#}"); return Ok(()); }
            }
        }
    }
    Ok(())
}