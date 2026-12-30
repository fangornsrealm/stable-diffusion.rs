//! Clean per-op parity check: every Engine op on the Vulkan backend vs the CpuEngine reference.
//!
//! Reports, per op, the max absolute error and the fraction of elements that differ by more than a
//! tight tolerance (1e-3 abs + 1e-3 rel). Run with `--backend vulkan` semantics built in: the
//! VulkanEngine routes to the CPU engine when it wedges, so a wedged device shows up as err == 0
//! everywhere but the engine name says "(vulkan wedged)".
use sdrsc_lib::ops::{Act, CpuEngine, Engine, VulkanEngine, Weight};

fn cmp(name: &str, a: &[f32], b: &[f32]) -> (f32, usize) {
    assert_eq!(a.len(), b.len(), "{name}: length mismatch");
    let mut max = 0.0f32;
    let mut bad = 0usize;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let e = (x - y).abs();
        if e > max { max = e; }
        if !(e <= 1e-3 + 1e-3 * y.abs()) { bad += 1; }
    }
    println!("{name}: max abs err {max:.3e}, {} / {} elements over tol", bad, a.len());
    (max, bad)
}

fn main() -> anyhow::Result<()> {
    let vk = VulkanEngine::new(0)?;
    let cpu = CpuEngine;
    println!("vulkan engine: {}", vk.name());

    // ---- gemm: (m,k) @ (n,k)^T + bias, m not a multiple of 8, n not a multiple of 32 ----
    let (m, k, n) = (37usize, 64usize, 101usize);
    let x = Act::from(&[1, m, k], (0..m * k).map(|i| ((i * 37) % 251) as f32 / 128.0 - 1.0).collect());
    let w = Weight { rows: n, cols: k, id: 0, data: (0..n * k).map(|i| ((i * 91) % 199) as f32 / 64.0 - 1.0).collect() };
    let bias = Act::from(&[1, n], (0..n).map(|i| (i % 17) as f32 / 8.0).collect());
    let mut o1 = Act::zeros(&[1, m, n]);
    let mut o2 = Act::zeros(&[1, m, n]);
    cpu.gemm(&x, &w, Some(&bias), &mut o1);
    vk.gemm(&x, &w, Some(&bias), &mut o2);
    cmp("gemm+bias", &o1.data, &o2.data);
    {
        // sweep shapes: which gemm shapes are wrong?
        for (m2, k2, n2) in [(1usize, 1usize, 1usize), (8, 64, 32), (37, 64, 101), (16, 64, 64), (37, 64, 32), (37, 32, 101), (64, 64, 101), (8, 8, 8), (37, 100, 101)] {
            let xt = Act::from(&[1, m2, k2], (0..m2 * k2).map(|i| ((i * 37) % 251) as f32 / 128.0 - 1.0).collect());
            let wt = Weight { rows: n2, cols: k2, id: 0, data: (0..n2 * k2).map(|i| ((i * 91) % 199) as f32 / 64.0 - 1.0).collect() };
            let bt = Act::from(&[1, n2], (0..n2).map(|i| (i % 17) as f32 / 8.0).collect());
            let mut c = Act::zeros(&[1, m2, n2]);
            let mut v = Act::zeros(&[1, m2, n2]);
            CpuEngine.gemm(&xt, &wt, Some(&bt), &mut c);
            vk.gemm(&xt, &wt, Some(&bt), &mut v);
            let err = c.data.iter().zip(v.data.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            println!("gemm sweep m={m2} k={k2} n={n2}: err {err:.3e}");
        }
    }
    // row 0 of each (the bias is added to every row: compare against cpu - bias pattern)
    println!("gemm row0 cpu[:6]: {:?}", &o1.data[..6]);
    println!("gemm row0 vk [:6]: {:?}", &o2.data[..6]);
    println!("gemm row1 cpu[:6]: {:?}", &o1.data[n..n+6]);
    println!("gemm row1 vk [:6]: {:?}", &o2.data[n..n+6]);
    {
        // dump the full gemm tensors for offline analysis
        std::fs::write("/tmp/alter-zero-1028/18f5c866104bfe0f-f34a6/scratchpad/gemm_x.f32", bytemuck_x(&x.data)).ok();
        std::fs::write("/tmp/alter-zero-1028/18f5c866104bfe0f-f34a6/scratchpad/gemm_w.f32", bytemuck_x(&w.data)).ok();
        std::fs::write("/tmp/alter-zero-1028/18f5c866104bfe0f-f34a6/scratchpad/gemm_out_vk.f32", bytemuck_x(&o2.data)).ok();
        std::fs::write("/tmp/alter-zero-1028/18f5c866104bfe0f-f34a6/scratchpad/gemm_out_cpu.f32", bytemuck_x(&o1.data)).ok();
        println!("dumped gemm operands");
        // structure probes: is vk's row r equal to cpu's row (m-1-r)? equal to cpu row r's cols reversed?
        let mut rev_rows = 0; let mut same_rows = 0;
        for r in 0..m {
            let a = &o1.data[r*n..(r+1)*n];
            let b = &o2.data[r*n..(r+1)*n];
            if a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() < 1e-3) { same_rows += 1; }
            let c = &o1.data[(m-1-r)*n..(m-r)*n];
            if c.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() < 1e-3) { rev_rows += 1; }
        }
        println!("gemm rows matching cpu same-order: {same_rows}/{m}, reverse-order: {rev_rows}/{m}");
    }
    let mut o3 = Act::zeros(&[1, m, n]);
    vk.gemm(&x, &w, None, &mut o3);
    let nob: Vec<f32> = { let mut t = o1.data.clone(); for v in &mut t { *v -= 0.0; } t };
    let _ = nob;

    // ---- gelu / silu / silu_mul over a wide value range (the expf_/tanh_ path) ----
    for scale in [0.1f32, 1.0, 4.0, 16.0] {
        let xs: Vec<f32> = (0..4096).map(|i| ((i as f32 * 0.017).sin()) * scale + scale * 0.3).collect();
        let xa = Act::from(&[1, xs.len()], xs.clone());
        let mut g1 = Act::zeros(&[1, xs.len()]);
        let mut g2 = Act::zeros(&[1, xs.len()]);
        cpu.gelu(&xa, &mut g1);
        vk.gelu(&xa, &mut g2);
        cmp(&format!("gelu (scale {scale})"), &g1.data, &g2.data);
        let mut s1 = Act::zeros(&[1, xs.len()]);
        let mut s2 = Act::zeros(&[1, xs.len()]);
        cpu.silu(&xa, &mut s1);
        vk.silu(&xa, &mut s2);
        cmp(&format!("silu (scale {scale})"), &s1.data, &s2.data);
        let bs: Vec<f32> = xs.iter().enumerate().map(|(i, v)| v * ((i as f32 * 0.13).cos() + 1.5)).collect();
        let ba = Act::from(&[1, bs.len()], bs);
        let mut m1 = Act::zeros(&[1, xs.len()]);
        let mut m2 = Act::zeros(&[1, xs.len()]);
        cpu.silu_mul(&xa, &ba, &mut m1);
        vk.silu_mul(&xa, &ba, &mut m2);
        cmp(&format!("silu_mul (scale {scale})"), &m1.data, &m2.data);
    }

    // ---- norm_rows ----
    let rows = 64usize;
    let cols = 2048usize;
    let xs: Vec<f32> = (0..rows * cols).map(|i| ((i as u64 * 2654435761u64) % 10_000) as f32 / 5000.0 - 1.0).collect();
    let xa = Act::from(&[rows, cols], xs);
    let mut n1 = Act::zeros(&[rows, cols]);
    let mut n2 = Act::zeros(&[rows, cols]);
    cpu.norm_rows(&xa, 1e-5, &mut n1);
    vk.norm_rows(&xa, 1e-5, &mut n2);
    cmp("norm_rows", &n1.data, &n2.data);

    // ---- lincomb ----
    let xs: Vec<f32> = (0..4096).map(|i| (i as f32 * 0.001).sin() * 3.0).collect();
    let zs: Vec<f32> = (0..4096).map(|i| (i as f32 * 0.003).cos() * 2.0).collect();
    let xs_len = xs.len();
    let xa = Act::from(&[1, xs_len], xs);
    let za = Act::from(&[1, zs.len()], zs);
    let mut l1 = Act::zeros(&[1, xs_len]);
    let mut l2 = Act::zeros(&[1, xs_len]);
    cpu.lincomb(0.7, &xa, -0.3, &za, &mut l1);
    vk.lincomb(0.7, &xa, -0.3, &za, &mut l2);
    cmp("lincomb", &l1.data, &l2.data);

    // ---- attention (b=1) ----
    for (nq, nk, nhq, nhk, hd) in [(16usize, 16usize, 8usize, 8usize, 64usize),
                                   (64usize, 64usize, 8usize, 2usize, 64usize),
                                   (77usize, 77usize, 16usize, 16usize, 40usize)] {
        let qs: Vec<f32> = (0..nq * nhq * hd).map(|i| ((i as u64 * 1103515245u64) % 2000) as f32 / 500.0 - 2.0).collect();
        let ks: Vec<f32> = (0..nk * nhk * hd).map(|i| ((i as u64 * 22695477u64) % 2000) as f32 / 500.0 - 2.0).collect();
        let vs: Vec<f32> = (0..nk * nhk * hd).map(|i| ((i as u64 * 16807u64) % 2000) as f32 / 500.0 - 2.0).collect();
        let qa = Act::from(&[1, nq, nhq, hd], qs);
        let ka = Act::from(&[1, nk, nhk, hd], ks);
        let va = Act::from(&[1, nk, nhk, hd], vs);
        let mut a1 = Act::zeros(&[1, nq, nhq, hd]);
        let mut a2 = Act::zeros(&[1, nq, nhq, hd]);
        cpu.attention(&qa, &ka, &va, &mut a1);
        vk.attention(&qa, &ka, &va, &mut a2);
        cmp(&format!("attention nq={nq} nk={nk} nhq={nhq} nhk={nhk} hd={hd}"), &a1.data, &a2.data);
    }

    println!("engine after checks: {}", vk.name());
    Ok(())
}
fn bytemuck_x(v: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for x in v { b.extend_from_slice(&x.to_le_bytes()); }
    b
}
