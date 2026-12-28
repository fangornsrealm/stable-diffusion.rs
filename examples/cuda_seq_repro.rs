//! Replay the exact pipeline op sequence (from SDRSC_CUDA_TRACE) against a fresh CUDA engine.
use sdrsc_lib::ops::{Act, Engine};
fn main() -> anyhow::Result<()> {
    let eng = sdrsc_lib::ops::CudaEngine::new(0)?;
    let seq: Vec<(&str, Vec<usize>)> = vec![
        ("attn", vec![1310720, 1310720, 1310720]),
        ("attn", vec![1310720, 320, 320]),
        ("gelu", vec![1310720]),
        ("gemm", vec![4096 * 320, 4096 * 320]),   // w len 102400
        ("gemm", vec![4096 * 320, 4096 * 2560]),  // w len 819200
        ("gemm", vec![4096 * 320, 4096 * 1280]),  // w len 409600
    ];
    for (i, (name, lens)) in seq.iter().enumerate() {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match *name {
            "attn" => {
                let q = Act::from(&[1, 4096, 5, 64], vec![0.1f32; lens[0]]);
                let k = Act::from(&[1, lens[1] / 320, 5, 64], vec![0.1f32; lens[1]]);
                let v = Act::from(&[1, lens[2] / 320, 5, 64], vec![0.1f32; lens[2]]);
                let mut out = Act::zeros(&[1, 4096, 5, 64]);
                eng.attention(&q, &k, &v, &mut out);
                out.data.len()
            }
            "gelu" => {
                let x = Act::from(&[lens[0]], vec![0.5f32; lens[0]]);
                let mut out = Act::zeros(&[lens[0]]);
                eng.gelu(&x, &mut out);
                out.data.len()
            }
            _ => {
                // gemm with the observed m/k/n
                let (m, k, n) = (4096usize, 320usize, lens[1] / 4096);
                let x = Act::from(&[m, k], vec![0.5f32; m * k]);
                let w = sdrsc_lib::ops::Weight { rows: n, cols: k, data: vec![0.01f32; n * k], id: i };
                let mut out = Act::zeros(&[m, n]);
                eng.gemm(&x, &w, None, &mut out);
                out.data.len()
            }
        }));
        println!("step {i} {name}: {:?}", r.is_ok());
        if r.is_err() { println!("FAULT at step {i}"); break; }
    }
    Ok(())
}
