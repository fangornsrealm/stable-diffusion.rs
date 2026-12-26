//! HIP backend numerics check: every Engine op on the HIP backend vs the CPU engine.
//! Run: cargo run --release --example hip_ops_check

use sdrsc_lib::ops::{Act, CpuEngine, Engine, HipEngine, Weight};

fn main() -> anyhow::Result<()> {
    let eng = HipEngine::new(0)?;
    let cpu = CpuEngine;
    println!("hip engine: {}", eng.name());

    // ---- gemm: (m,k) @ (n,k)^T + bias ----
    let (m, k, n) = (37usize, 64usize, 101usize);
    let x = Act::from(&[1, m, k], (0..m * k).map(|i| ((i * 37) % 251) as f32 / 128.0 - 1.0).collect());
    let w = Weight { rows: n, cols: k, id: 0, data: (0..n * k).map(|i| ((i * 91) % 199) as f32 / 64.0 - 1.0).collect() };
    let bias = Act::from(&[1, n], (0..n).map(|i| (i % 17) as f32 / 8.0).collect());
    let mut o1 = Act::zeros(&[1, m, n]);
    let mut o2 = Act::zeros(&[1, m, n]);
    cpu.gemm(&x, &w, Some(&bias), &mut o1);
    eng.gemm(&x, &w, Some(&bias), &mut o2);
    let err = o1.data.iter().zip(o2.data.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("gemm max abs err: {err:.3e}");
    assert!(err < 1e-3, "gemm mismatch");

    // ---- gelu / silu / silu_mul ----
    let n_elem = 4096usize;
    let xs = Act::from(&[n_elem], (0..n_elem).map(|i| (i as f32 / 500.0).sin() * 3.0).collect());
    let zs = Act::from(&[n_elem], (0..n_elem).map(|i| (i as f32 / 700.0).cos() * 2.0).collect());
    {
        let mut c = Act::zeros(&[n_elem]);
        let mut g = Act::zeros(&[n_elem]);
        cpu.gelu(&xs, &mut c);
        eng.gelu(&xs, &mut g);
        let err = c.data.iter().zip(g.data.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("gelu max abs err: {err:.3e}");
        assert!(err < 1e-4, "gelu mismatch");
        let mut c = Act::zeros(&[n_elem]);
        let mut g = Act::zeros(&[n_elem]);
        cpu.silu(&xs, &mut c);
        eng.silu(&xs, &mut g);
        let err = c.data.iter().zip(g.data.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("silu max abs err: {err:.3e}");
        assert!(err < 1e-4, "silu mismatch");
    }
    {
        let mut c = Act::zeros(&[n_elem]);
        let mut g = Act::zeros(&[n_elem]);
        cpu.silu_mul(&xs, &zs, &mut c);
        eng.silu_mul(&xs, &zs, &mut g);
        let err = c.data.iter().zip(g.data.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("silu_mul max abs err: {err:.3e}");
        assert!(err < 1e-4, "silu_mul mismatch");
    }

    // ---- norm_rows ----
    {
        let (rows, cols) = (16usize, 512usize);
        let eps = 1e-5f32;
        let x = Act::from(&[rows, cols], (0..rows * cols).map(|i| ((i * 13) % 211) as f32 / 64.0 - 1.0).collect());
        let mut c = Act::zeros(&[rows, cols]);
        let mut g = Act::zeros(&[rows, cols]);
        cpu.norm_rows(&x, eps, &mut c);
        eng.norm_rows(&x, eps, &mut g);
        let err = c.data.iter().zip(g.data.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("norm_rows max abs err: {err:.3e}");
        assert!(err < 1e-5, "norm_rows mismatch");
    }

    // ---- lincomb: out = a*x + b*z ----
    {
        let n_elem = 4096usize;
        let x = Act::from(&[n_elem], (0..n_elem).map(|i| (i as f32 / 300.0).sin() * 2.0).collect());
        let z = Act::from(&[n_elem], (0..n_elem).map(|i| (i as f32 / 400.0).cos() * 1.5).collect());
        let (a, b) = (0.7f32, 1.3f32);
        let mut c = Act::zeros(&[n_elem]);
        let mut g = Act::zeros(&[n_elem]);
        cpu.lincomb(a, &x, b, &z, &mut c);
        eng.lincomb(a, &x, b, &z, &mut g);
        let err = c.data.iter().zip(g.data.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("lincomb max abs err: {err:.3e}");
        assert!(err < 1e-4, "lincomb mismatch");
    }

    // ---- attention: token-major (b, nq, nhq, hd) vs (b, nk, nhk, hd), GQA + non-causal softmax ----
    for (nq, nk, nhq, nhk, hd) in [(16usize, 16usize, 8usize, 8usize, 64usize), (20, 20, 8, 2, 40), (5, 7, 1, 1, 32)] {
        let b = 1usize;
        let q = Act::from(&[b, nq, nhq, hd], (0..b * nq * nhq * hd).map(|i| ((i * 31) % 251) as f32 / 128.0 - 1.0).collect());
        let k = Act::from(&[b, nk, nhk, hd], (0..b * nk * nhk * hd).map(|i| ((i * 57) % 199) as f32 / 64.0 - 1.0).collect());
        let v = Act::from(&[b, nk, nhk, hd], (0..b * nk * nhk * hd).map(|i| ((i * 97) % 193) as f32 / 64.0 - 1.0).collect());
        let mut c = Act::zeros(&[b, nq, nhq, hd]);
        let mut g = Act::zeros(&[b, nq, nhq, hd]);
        cpu.attention(&q, &k, &v, &mut c);
        eng.attention(&q, &k, &v, &mut g);
        let err = c.data.iter().zip(g.data.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("attention (nq={nq}, nk={nk}, nhq={nhq}, nhk={nhk}, hd={hd}) max abs err: {err:.3e}");
        assert!(err < 1e-4, "attention mismatch");
    }

    println!("all ops match the CPU engine");
    Ok(())
}
