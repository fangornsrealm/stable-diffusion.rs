//! Replay the full trace sequence (gemm/attn/gelu, real shapes) on one engine.
use sdrsc_lib::ops::{Act, Engine};
fn main() -> anyhow::Result<()> {
    let eng = sdrsc_lib::ops::CudaEngine::new(0)?;
    let seq: Vec<(u64, u64, u64)> = vec![
        (1,1280,320),(1,320,1280),(4096,36,320),(4096,2880,320),(1,1280,1280),
        (4096,2880,320),(4096,320,320),(4096,320,320),(4096,320,320),(4096,320,320),
        (4096,320,320),(4096,320,320),(1,1,768),(1,1,768),(4096,320,320),(4096,320,2560),(4096,320,1280),
    ];
    let attns: Vec<(u64,u64,u64)> = vec![(4096,4096,4096),(4096,320,320)];
    let gels: Vec<u64> = vec![1310720];
    for (i, &(m, k, n)) in seq.iter().enumerate() {
        let x = Act::from(&[m as usize, k as usize], vec![0.5f32; (m*k) as usize]);
        let w = sdrsc_lib::ops::Weight { rows: n as usize, cols: k as usize, data: vec![0.01f32; (n*k) as usize], id: i };
        let mut out = Act::zeros(&[m as usize, n as usize]);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| eng.gemm(&x, &w, None, &mut out)));
        println!("gemm #{i}: m={m} k={k} n={n} -> {:?}", r.is_ok());
        if r.is_err() { println!("FAULT at gemm #{i}"); break; }
    }
    for (i, &(nq, nk, hd)) in attns.iter().enumerate() {
        let q = Act::from(&[1usize, nq as usize, 5, hd as usize], vec![0.1f32; (nq*5*hd) as usize]);
        let k = Act::from(&[1usize, nk as usize, 5, hd as usize], vec![0.1f32; (nk*5*hd) as usize]);
        let v = Act::from(&[1usize, nk as usize, 5, hd as usize], vec![0.1f32; (nk*5*hd) as usize]);
        let mut out = Act::zeros(&[1usize, nq as usize, 5, hd as usize]);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| eng.attention(&q, &k, &v, &mut out)));
        println!("attn #{i}: nq={nq} nk={nk} hd={hd} -> {:?}", r.is_ok());
        if r.is_err() { println!("FAULT at attn #{i}"); break; }
    }
    for (i, &n) in gels.iter().enumerate() {
        let x = Act::from(&[n as usize], vec![0.5f32; n as usize]);
        let mut out = Act::zeros(&[n as usize]);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| eng.gelu(&x, &mut out)));
        println!("gelu #{i}: n={n} -> {:?}", r.is_ok());
        if r.is_err() { println!("FAULT at gelu #{i}"); break; }
    }
    Ok(())
}
