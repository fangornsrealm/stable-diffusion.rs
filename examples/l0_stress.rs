//! Stress the whole L0 engine op surface (every kernel the pipeline launches) for the wedge.
//! L0_ITERS = repeats (default 50). L0_ONLY=gemm,gelu,... restricts to a subset (comma list).
use sdrsc_lib::ops::{Act, Engine, L0Engine, Weight};

fn act(dims: &[usize], seed: f32) -> Act {
    let n: usize = dims.iter().product();
    Act::from(dims, (0..n).map(|i| ((i as f32) * 0.013).sin() * seed).collect())
}

fn main() -> anyhow::Result<()> {
    let eng = L0Engine::new()?;
    let iters: usize = std::env::var("L0_ITERS").ok().and_then(|s| s.parse().ok()).unwrap_or(50);
    let only: Option<Vec<String>> = std::env::var("L0_ONLY").ok().map(|s| s.split(',').map(|x| x.trim().to_string()).collect());
    let want = |n: &str| only.as_ref().map_or(true, |v| v.iter().any(|o| o == n));

    let x = act(&[1, 320, 640], 1.0);
    let w = Weight { rows: 1280, cols: 640, data: act(&[1, 1280, 640], 0.7).data, id: 0 };
    let bias = act(&[1, 1, 1280], 0.3);
    let mut out = Act::zeros(&[1, 320, 1280]);
    let mut o1 = Act::zeros(&x.dims);
    let q = act(&[1, 16, 16, 64], 1.0);
    let k = act(&[1, 32, 16, 64], 1.0);
    let v = act(&[1, 32, 16, 64], 1.0);
    let mut ao = Act::zeros(&q.dims);

    for it in 0..iters {
        if eng.is_wedged() { println!("WEDGED at iter {it}"); break; }
        if want("gemm")        { eng.gemm(&x, &w, None, &mut out); }
        if want("gemm_bias")   { eng.gemm(&x, &w, Some(&bias), &mut out); }
        if want("gelu")        { eng.gelu(&x, &mut o1); }
        if want("silu")        { eng.silu(&x, &mut o1); }
        if want("silu_mul")    { eng.silu_mul(&x, &Act::from(&w.to_vec_dims(), w.data.clone()), &mut o1); }
        if want("norm_rows")   { eng.norm_rows(&x, 1e-5, &mut o1); }
        if want("attn")        { eng.attention(&q, &k, &v, &mut ao); }
        if want("attn_causal") { eng.attention_causal(&q, &k, &v, &mut ao); }
        if it % 10 == 0 { println!("iter {it} engine={}", eng.name()); }
    }
    println!("done: wedged={} engine={}", eng.is_wedged(), eng.name());
    std::process::exit(if eng.is_wedged() { 1 } else { 0 });
}

trait ToVecDims { fn to_vec_dims(&self) -> Vec<usize>; }
impl ToVecDims for Weight { fn to_vec_dims(&self) -> Vec<usize> { vec![1, self.rows, self.cols] } }