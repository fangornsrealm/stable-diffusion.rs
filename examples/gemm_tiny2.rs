use sdrsc_lib::ops::Engine;
fn main() -> anyhow::Result<()> {
    let with_bias: bool = std::env::args().nth(1).map(|s| s == "1").unwrap_or(false);
    let (m, k, n) = (1usize, 2usize, 64usize);
    let x = sdrsc_lib::ops::Act::from(&[1, m, k], (0..m*k).map(|i| i as f32).collect());
    let w = sdrsc_lib::ops::Weight { rows: n, cols: k, data: (0..n*k).map(|i| ((i*7)%13) as f32 - 6.0).collect(), id: 42 };
    let eng = sdrsc_lib::ops::CudaEngine::new(0)?;
    let mut o = sdrsc_lib::ops::Act::zeros(&[1, m, n]);
    let bias_act = if with_bias { Some(sdrsc_lib::ops::Act::from(&[1, n], (0..n).map(|i| i as f32 * 0.1).collect())) } else { None };
    let bias = bias_act.as_ref();
    eng.gemm(&x, &w, bias, &mut o);
    let mut o2 = sdrsc_lib::ops::Act::zeros(&[1, m, n]);
    sdrsc_lib::ops::CpuEngine.gemm(&x, &w, bias, &mut o2);
    let err = o.data.iter().zip(o2.data.iter()).map(|(a,b)| (a-b).abs()).fold(0.0f32, f32::max);
    println!("bias={with_bias} m={m} k={k} n={n} max err: {err}");
    println!("cuda[:4]: {:?}", &o.data[..4]);
    println!("cpu [:4]: {:?}", &o2.data[..4]);
    Ok(())
}
