use sdrsc_lib::ops::Engine;
fn main() -> anyhow::Result<()> {
    let (m, k, n) = (1usize, 2usize, 64usize);
    // gemm_probe's exact data generation
    let x = sdrsc_lib::ops::Act::from(&[1, m, k], (0..m*k).map(|i| ((i*37)%251) as f32/128.0-1.0).collect());
    let w = sdrsc_lib::ops::Weight { rows: n, cols: k, data: (0..n*k).map(|i| ((i*91)%199) as f32/64.0-1.0).collect(), id: 999 };
    let bias = sdrsc_lib::ops::Act::from(&[1, n], (0..n).map(|i| (i%17) as f32/8.0).collect());
    let eng = sdrsc_lib::ops::CudaEngine::new(0)?;
    let mut o = sdrsc_lib::ops::Act::zeros(&[1, m, n]);
    eng.gemm(&x, &w, Some(&bias), &mut o);
    let mut o2 = sdrsc_lib::ops::Act::zeros(&[1, m, n]);
    sdrsc_lib::ops::CpuEngine.gemm(&x, &w, Some(&bias), &mut o2);
    let err = o.data.iter().zip(o2.data.iter()).map(|(a,b)| (a-b).abs()).fold(0.0f32, f32::max);
    println!("m={m} k={k} n={n} max err: {err}");
    println!("cuda[:6]: {:?}", &o.data[..6]);
    println!("cpu [:6]: {:?}", &o2.data[..6]);
    Ok(())
}
