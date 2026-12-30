//! Attention parity probe: cpu.attention vs vk.attention AND cpu.attention_causal (the causal
//! sibling has not been exercised against anything since the layout rewrite — it is the prime
//! suspect for the text-encoder deviation).
use sdrsc_lib::ops::{Act, CpuEngine, Engine, VulkanEngine};

fn cmp(name: &str, a: &[f32], b: &[f32]) {
    let mut max = 0.0f32;
    let mut bad = 0usize;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let e = (x - y).abs();
        if e > max { max = e; }
        if !(e <= 1e-3 + 1e-3 * y.abs()) { bad += 1; }
    }
    println!("{name}: max abs err {max:.4e}, {bad}/{} over tol", a.len());
}

/// An independent, obviously-correct O(n^3) attention (no shared indexing code with the engines):
/// out[b,t,h,:] = sum_p softmax_p(q[b,t,h,:] . k[b,p,kvh,:] * scale) * v[b,p,kvh,:],
/// causal=true truncating the key range to p <= t.
fn ref_attention(q: &[f32], k: &[f32], v: &[f32], b: usize, nq: usize, nhq: usize, nk: usize, nhk: usize, hd: usize, causal: bool) -> Vec<f32> {
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0.0f32; b * nq * nhq * hd];
    for bi in 0..b {
        for t in 0..nq {
            for h in 0..nhq {
                let kvh = h * nhk / nhq;
                let lim = if causal { nk.min(t + 1) } else { nk };
                let mut scores = vec![0.0f32; nk];
                for p in 0..lim {
                    let mut s = 0.0;
                    for d in 0..hd {
                        let qv = q[((bi * nq + t) * nhq + h) * hd + d];
                        let kv = k[((bi * nk + p) * nhk + kvh) * hd + d];
                        s += qv * kv;
                    }
                    scores[p] = s * scale;
                }
                let m = scores[..lim].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let l: f32 = scores[..lim].iter().map(|s| (s - m).exp()).sum();
                for d in 0..hd {
                    let mut acc = 0.0;
                    for p in 0..lim {
                        let w = (scores[p] - m).exp() / l;
                        acc += w * v[((bi * nk + p) * nhk + kvh) * hd + d];
                    }
                    out[((bi * nq + t) * nhq + h) * hd + d] = acc;
                }
            }
        }
    }
    out
}

fn main() -> anyhow::Result<()> {
    let vk = VulkanEngine::new(0)?;
    let cpu = CpuEngine;
    let seed = |n: usize, salt: u32| -> Vec<f32> {
        (0..n).map(|i| ((i as u32).wrapping_mul(salt).wrapping_add(7) % 2000) as f32 / 500.0 - 2.0).collect()
    };
    let shapes: Vec<(usize, usize, usize, usize, usize, usize)> = std::env::var("SHAPES").map(|s| s.split(';').filter_map(|row| {
        let v: Vec<usize> = row.split(',').filter_map(|p| p.parse().ok()).collect();
        if v.len() == 6 { Some((v[0], v[1], v[2], v[3], v[4], v[5])) } else { None }
    }).collect()).unwrap_or_else(|_| vec![(1,4,4,2,2,8),(1,16,64,8,8,32),(2,8,8,4,2,16),(2,4,4,2,2,8),(3,5,5,2,2,8),(2,8,8,4,4,16),(2,8,8,2,2,16),(1,8,8,4,2,16)]);
    for (b, nq, nk, nhq, nhk, hd) in shapes {
        // fresh engine per shape? no — the probe intentionally reuses one engine. Add an env to force
        // a fresh engine per shape to confirm the state-carry hypothesis:
        let vk = if std::env::var_os("FRESH_ENGINE").is_some() { VulkanEngine::new(0)? } else { vk.clone() };
        let qa = Act::from(&[b, nq, nhq, hd], seed(b * nq * nhq * hd, 1103515245));
        let ka = Act::from(&[b, nk, nhk, hd], seed(b * nk * nhk * hd, 22695477));
        let va = Act::from(&[b, nk, nhk, hd], seed(b * nk * nhk * hd, 16807));
        let mut r0 = Act::zeros(&[b, nq, nhq, hd]);
        let mut r1 = Act::zeros(&[b, nq, nhq, hd]);
        let mut r2 = Act::zeros(&[b, nq, nhq, hd]);
        eprintln!("PROBE: before attention b={b} nq={nq} nhq={nhq} nhk={nhk} hd={hd}");
        cpu.attention(&qa, &ka, &va, &mut r0);
        eprintln!("PROBE: before vk.attention");
        vk.attention(&qa, &ka, &va, &mut r1);
        eprintln!("PROBE: after vk.attention");
        cpu.attention_causal(&qa, &ka, &va, &mut r2);
        eprintln!("PROBE: after causal");
        let refd = ref_attention(&qa.data, &ka.data, &va.data, b, nq, nhq, nk, nhk, hd, false);
        let refc = ref_attention(&qa.data, &ka.data, &va.data, b, nq, nhq, nk, nhk, hd, true);
        let tag = format!("b={b} nq={nq} nk={nk} nhq={nhq} nhk={nhk} hd={hd}");
        cmp(&format!("{tag} cpu.attention vs ref"), &r0.data, &refd);
        cmp(&format!("{tag} vk.attention  vs ref"), &r1.data, &refd);
        cmp(&format!("{tag} cpu.causal    vs ref-causal"), &r2.data, &refc);
    }
    // The Vk teardown segfaults inside libvulkan when engines are dropped in an order the driver
    // does not like (the probe clones engines); exit without running destructors.
    std::process::exit(0);
}
