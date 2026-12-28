//! gemm with the REAL model weights — reproduce the pipeline's wrong results / fault.
use sdrsc_lib::ops::{Act, Engine};
fn main() -> anyhow::Result<()> {
    let eng = sdrsc_lib::ops::CudaEngine::new(0)?;
    let dir = "/tmp/alter-zero-1028/18f562b46c06011b-784/scratchpad";
    let specs: Vec<(&str, usize, usize, usize)> = vec![
        ("w_model_diffusion_model_input_blocks_1_1_transformer_blocks_0_ff_net_2_weight", 4096, 320, 1280),
        ("w_model_diffusion_model_input_blocks_1_1_transformer_blocks_0_ff_net_0_proj_weight", 4096, 2560, 320),
        ("w_model_diffusion_model_input_blocks_1_1_transformer_blocks_0_ff_net_0_proj_weight", 4096, 320, 320),
        ("w_model_diffusion_model_input_blocks_1_1_transformer_blocks_0_ff_net_0_proj_weight", 64, 2560, 320),
        ("w_model_diffusion_model_input_blocks_1_1_transformer_blocks_0_ff_net_0_proj_weight", 4096, 1280, 320),
        ("w_model_diffusion_model_input_blocks_1_1_transformer_blocks_0_ff_net_0_proj_weight_ZERO", 4096, 2560, 320),
        ("w_model_diffusion_model_input_blocks_1_1_transformer_blocks_0_ff_net_0_proj_weight_ZERO", 4096, 320, 320),
    ];
    for (stem, m, k, n) in specs {
        let bytes = if stem.ends_with("_ZERO") { Vec::new() } else { std::fs::read(format!("{dir}/{stem}.f32"))? };
        let mut wdata: Vec<f32> = bytes.chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // variant: zeroed weights
        if stem.ends_with("_ZERO") { wdata = vec![0.01f32; wdata.len()]; }
        let stem2 = stem.trim_end_matches("_ZERO");
        let x = Act::from(&[m, k], vec![0.5f32; m * k]);
        let w = sdrsc_lib::ops::Weight { rows: n, cols: k, data: wdata.clone(), id: 42 };
        if std::env::var_os("SDRSC_DUMP_X").is_some() {
            let mut b = Vec::with_capacity(x.data.len()*4);
            for v in &x.data { b.extend_from_slice(&v.to_le_bytes()); }
            std::fs::write(format!("{dir}/x_{m}x{k}.f32"), &b).ok();
        }
        let _ = stem2;
        let mut out = Act::zeros(&[m, n]);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| eng.gemm(&x, &w, None, &mut out)));
        let mut refout = Act::zeros(&[m, n]);
        sdrsc_lib::ops::CpuEngine.gemm(&x, &w, None, &mut refout);
        let bad = if r.is_ok() {
            out.data.iter().zip(refout.data.iter()).filter(|p| { let (a, b) = *p; !((a - b).abs() <= 1e-2 + 1e-2 * b.abs()) }).count()
        } else { usize::MAX };
        {
            // sample comparison: rows 0 and m-1, cols 0..4
            for &row in &[0usize, m - 1] {
                let g: Vec<f32> = out.data[row * n..row * n + 4.min(n)].to_vec();
                let c: Vec<f32> = refout.data[row * n..row * n + 4.min(n)].to_vec();
                println!("  row {row}: gpu={g:?}");
                println!("  row {row}: cpu={c:?}");
            }
        }
        println!("gemm real-weight {stem}: m={m} k={k} n={n} launch={ok:?} mismatched={bad}/{total}", stem=stem, m=m, k=k, n=n, ok=r.is_ok(), bad=bad, total=out.data.len());
    }
    Ok(())
}

#[allow(dead_code)]
fn _unused() {}
