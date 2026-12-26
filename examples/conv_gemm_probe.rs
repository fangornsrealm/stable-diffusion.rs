use sdrsc_lib::ops::Engine;
fn main() -> anyhow::Result<()> {
    // conv-shaped gemm: rows = B*OH*OW, cols = in_c*k*k, out_c
    let (rows, cols, out_c) = (1024usize, 32*3*3, 32usize);
    let x = sdrsc_lib::ops::Act::from(&[1, rows, cols], (0..rows*cols).map(|i| ((i*37)%251) as f32/128.0-1.0).collect());
    let w = sdrsc_lib::ops::Weight { rows: out_c, cols, data: (0..out_c*cols).map(|i| ((i*91)%199) as f32/64.0-1.0).collect(), id: 7 };
    let eng = sdrsc_lib::ops::CudaEngine::new(0)?;
    let mut o = sdrsc_lib::ops::Act::zeros(&[1, rows, out_c]);
    eng.gemm(&x, &w, None, &mut o);
    let mut o2 = sdrsc_lib::ops::Act::zeros(&[1, rows, out_c]);
    sdrsc_lib::ops::CpuEngine.gemm(&x, &w, None, &mut o2);
    let err = o.data.iter().zip(o2.data.iter()).map(|(a,b)| (a-b).abs()).fold(0.0f32, f32::max);
    println!("conv gemm rows={rows} cols={cols} out_c={out_c} max err: {err}");
    Ok(())
}
