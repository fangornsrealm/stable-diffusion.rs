//! CPU attention vs an independent reference at large nq.
use sdrsc_lib::ops::{Act, CpuEngine, Engine};
fn ref_attention(q: &[f32], k: &[f32], v: &[f32], b: usize, nq: usize, nhq: usize, nk: usize, nhk: usize, hd: usize) -> Vec<f32> {
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0.0f32; b * nq * nhq * hd];
    for bi in 0..b { for t in 0..nq { for h in 0..nhq {
        let kvh = h * nhk / nhq;
        let mut scores = vec![0.0f32; nk];
        for p in 0..nk {
            let mut s = 0.0;
            for d in 0..hd { s += q[((bi*nq+t)*nhq+h)*hd+d] * k[((bi*nk+p)*nhk+kvh)*hd+d]; }
            scores[p] = s * scale;
        }
        let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let l: f32 = scores.iter().map(|&s| (s - m).exp()).sum();
        let rl = 1.0 / l;
        for d in 0..hd {
            let mut acc = 0.0;
            for p in 0..nk { acc += (scores[p] - m).exp() * rl * v[((bi*nk+p)*nhk+kvh)*hd+d]; }
            out[((bi*nq+t)*nhq+h)*hd+d] = acc;
        }
    }}}
    out
}
fn main() {
    let seed = |n: usize, salt: u32| -> Vec<f32> {
        (0..n).map(|i| ((i as u32).wrapping_mul(salt).wrapping_add(7) % 2000) as f32 / 500.0 - 2.0).collect()
    };
    for (b, nq, nk, nhq, nhk, hd) in [(1usize, 4096, 4096, 8, 8, 64), (1, 1024, 1024, 8, 8, 64)] {
        let qa = Act::from(&[b, nq, nhq, hd], seed(b*nq*nhq*hd, 1103515245));
        let ka = Act::from(&[b, nk, nhk, hd], seed(b*nk*nhk*hd, 22695477));
        let va = Act::from(&[b, nk, nhk, hd], seed(b*nk*nhk*hd, 16807));
        let mut a1 = Act::zeros(&[b, nq, nhq, hd]);
        CpuEngine.attention(&qa, &ka, &va, &mut a1);
        let refd = ref_attention(&qa.data, &ka.data, &va.data, b, nq, nhq, nk, nhk, hd);
        let err = refd.iter().zip(a1.data.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        println!("cpu attention b={b} nq={nq}: err {err:.3e}");
    }
}
