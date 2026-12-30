//! Verify gemm/norm_rows/attn RESULTS are correct (not just non-wedging) through the L0 engine.
use sdrsc_lib::ops::{Act, Engine, L0Engine, Weight};

fn main() -> anyhow::Result<()> {
    let eng = L0Engine::new()?;
    // gemm: x (1,2,3) @ w^T with w (2,3): out (1,2,2)
    let x = Act::from(&[1, 2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let w = Weight { rows: 2, cols: 3, data: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0], id: 0 };
    let mut out = Act::zeros(&[1, 2, 2]);
    eng.gemm(&x, &w, None, &mut out);
    println!("gemm out: {:?} (want [1,2,4,5])", out.data);
    // norm_rows: x (1,2,4) rows of 4
    let xr = Act::from(&[1, 2, 4], vec![1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]);
    let mut o = Act::zeros(&xr.dims);
    eng.norm_rows(&xr, 1e-5, &mut o);
    println!("norm_rows: {:?} (want all 1.0)", o.data);
    // silu_mul
    let a = Act::from(&[1, 4], vec![-1.0, 0.0, 1.0, 2.0]);
    let b = Act::from(&[1, 4], vec![1.0, 1.0, 1.0, 1.0]);
    let mut sm = Act::zeros(&a.dims);
    eng.silu_mul(&a, &b, &mut sm);
    println!("silu_mul: {:?} (want [silu(-1), 0, silu(1), silu(2)])", sm.data);
    Ok(())
}
