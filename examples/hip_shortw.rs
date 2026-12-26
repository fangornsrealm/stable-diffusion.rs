//! Reproduce the first-UNet-conv case: x (m,k), w claimed (n,k) but w.data.len() < n*k.
use sdrsc_lib::ops::{Act, CpuEngine, Engine, HipEngine, Weight};

fn main() -> anyhow::Result<()> {
    // The trace: scalars=[1024, 320, 36, 1, 11520] -> m=1024, n=320, k=36, has_bias=1, wlen=11520
    let (m, n, k) = (1024usize, 320usize, 36usize);
    let x = Act::from(&[m, k], (0..m*k).map(|i| ((i*7)%100) as f32/100.0).collect());
    let wlen = 11520usize; // = 320*36  (short: real matrix is 320x36, NOT 1024x36)
    let w = Weight { rows: n, cols: k, id: 42, data: (0..wlen).map(|i| ((i*13)%90) as f32/90.0).collect() };
    let bias = Act::from(&[1, n], (0..n).map(|i| (i%5) as f32).collect());
    let mut oc = Act::zeros(&[m, n]);
    let mut og = Act::zeros(&[m, n]);
    cpu_gemm(&x, &w, Some(&bias), &mut oc);
    let hip = HipEngine::new(0)?;
    hip.gemm(&x, &w, Some(&bias), &mut og);
    let err = oc.data.iter().zip(og.data.iter()).map(|(a,b)| (a-b).abs()).fold(0.0f32, f32::max);
    println!("short-weight gemm m={m} n={n} k={k} wlen={wlen}: cpu vs hip max err {err:.3e}");
    // also: is the hip output even finite / not all garbage?
    let nan = og.data.iter().filter(|v| v.is_nan() || v.is_infinite()).count();
    println!("hip out: first6={:?} nan={nan} cpu first6={:?}", &og.data[..6], &oc.data[..6]);
    Ok(())
}
fn cpu_gemm(x:&Act,w:&Weight,bias:Option<&Act>,out:&mut Act){ let c=CpuEngine; c.gemm(x,w,bias,out); }
