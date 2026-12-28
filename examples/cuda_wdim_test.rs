//! Sweep w.cols (the gemm reduction axis) with zero weights to find the correctness boundary.
use sdrsc_lib::ops::{Act, Engine};
fn main() -> anyhow::Result<()> {
    let eng = sdrsc_lib::ops::CudaEngine::new(0)?;
    for &k in &[1usize, 2, 4, 8, 16, 32, 36, 64, 128, 256, 320, 512, 640, 1280, 2560, 2880] {
        let _ = k;
        let (m, n) = (64usize, 8usize);
        let x = Act::from(&[m, k], vec![0.5f32; m * k]);
        let w = sdrsc_lib::ops::Weight { rows: n, cols: k, data: (0..n*k).map(|j| ((j%97) as f32 - 48.0)/97.0).collect(), id: k };
        let _ = &w;
        let mut out = Act::zeros(&[m, n]);
        eng.gemm(&x, &w, None, &mut out);
        if std::env::var_os("SDRSC_DUMP_CASE").is_some() && k == std::env::var("SDRSC_DUMP_CASE").unwrap().parse::<usize>().unwrap() {
            let mut b = Vec::new();
            for v in &out.data { b.extend_from_slice(&v.to_le_bytes()); }
            std::fs::write("/tmp/alter-zero-1028/18f562b46c06011b-784/scratchpad/gemm_out.f32", &b).ok();
            let mut b = Vec::new();
            for v in &w.data { b.extend_from_slice(&v.to_le_bytes()); }
            std::fs::write("/tmp/alter-zero-1028/18f562b46c06011b-784/scratchpad/gemm_w.f32", &b).ok();
            let mut b = Vec::new();
            for v in &x.data { b.extend_from_slice(&v.to_le_bytes()); }
            std::fs::write("/tmp/alter-zero-1028/18f562b46c06011b-784/scratchpad/gemm_x.f32", &b).ok();
        }
        // reference computed HERE (not via the engine): row-major dot with the true k
        let mut refout = vec![0.0f32; m * n];
        for r in 0..m { for j in 0..n {
            let mut acc = 0.0;
            for i in 0..k { acc += x.data[r*k+i] * w.data[j*k+i]; }
            refout[r*n+j] = acc;
        } }
        let _ = &refout;
        let bad = out.data.iter().zip(refout.iter()).filter(|p| { let (a, b) = *p; (a - b).abs() > 1e-4 }).count();
        let _ = &out;
        println!("k={k:>5}: mismatched={bad}");
        if bad > 0 {
            for (i,(a,b)) in out.data.iter().zip(refout.iter()).enumerate() {
                if (*a - *b).abs() > 1e-6 { println!("   first: idx={i} gpu={a} ref={b} (row {}, col {})", i / n, i % n); for r in 0..m { let row: Vec<f32> = out.data[r*n..r*n+n].to_vec(); println!("     row {r}: {:?}", row.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>()); } break; }
            }
        }
    }
    Ok(())
}

#[allow(dead_code)]
fn _z() {}

#[allow(dead_code)]
fn _y() {}
