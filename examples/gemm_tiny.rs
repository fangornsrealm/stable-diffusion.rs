use sdrsc_lib::ops::Engine;
fn main() -> anyhow::Result<()> {
    // m=1, k=2, n=2: x = [1, 2], w = [[1,0],[0,1]] (identity), bias=0 -> out = [1, 2]
    let x = sdrsc_lib::ops::Act::from(&[1, 1, 2], vec![1.0, 2.0]);
    let w = sdrsc_lib::ops::Weight { rows: 2, cols: 2, data: vec![1.0, 0.0, 0.0, 1.0], id: 1 };
    let eng = sdrsc_lib::ops::CudaEngine::new(0)?;
    let mut o = sdrsc_lib::ops::Act::zeros(&[1, 1, 2]);
    eng.gemm(&x, &w, None, &mut o);
    println!("cuda out: {:?}", o.data);
    let mut o2 = sdrsc_lib::ops::Act::zeros(&[1, 1, 2]);
    sdrsc_lib::ops::CpuEngine.gemm(&x, &w, None, &mut o2);
    println!("cpu  out: {:?}", o2.data);
    Ok(())
}
