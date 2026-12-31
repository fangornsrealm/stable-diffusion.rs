// Benchmark the CUDA attn kernel on the shapes the SDXL pipeline actually calls.
// Run: cargo run --release --example cuda_attn_bench
fn main() -> anyhow::Result<()> {
    use sdrsc_lib::ops::{Act, Engine};
    let eng = sdrsc_lib::ops::CudaEngine::new(0)?;
    // SDXL at 1024x768: unet self-attn nq=nk=12288 (heads 8x... nh?), cross-attn nq=12288 nk=77,
    // plus the text encoder's causal 77.
    let shapes: Vec<(usize, usize, usize, usize)> = std::env::args().nth(1).map(|s| {
        let mut it = s.split(',');
        let n: Vec<usize> = it.filter_map(|x| x.parse().ok()).collect();
        vec![(n[0], n[1], n[2], n[3])]
    }).unwrap_or_else(|| vec![
        (12288, 12288, 8, 256), // unet mid self-attn (SDXL dim 1280)
        (12288, 77, 8, 256),    // unet cross-attn
        (4096, 4096, 8, 128),   // down blocks
        (77, 77, 12, 64),       // text encoder
    ]);
    for &(nq, nk, nh, hd) in &shapes {
        eprintln!("shape nq={nq} nk={nk} nh={nh} hd={hd} ...");
        let q = Act::from(&[1, nq, nh, hd], vec![0.1f32; nq * nh * hd]);
        let k = Act::from(&[1, nk, nh, hd], vec![0.1f32; nk * nh * hd]);
        let v = Act::from(&[1, nk, nh, hd], vec![0.1f32; nk * nh * hd]);
        let mut out = Act::zeros(&[1, nq, nh, hd]);
        // warmup
        eng.attention(&q, &k, &v, &mut out);
        let t = std::time::Instant::now();
        let reps = 5;
        for _ in 0..1 {
            eng.attention(&q, &k, &v, &mut out);
        }
        let per = t.elapsed() / reps;
        println!("nq={nq} nk={nk} nh={nh} hd={hd}: {:?}/call", per);
    }
    Ok(())
}