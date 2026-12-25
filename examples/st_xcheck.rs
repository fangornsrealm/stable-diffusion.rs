//! Cross-check the safetensors reader against /tmp/py_vals.json (python-extracted reference values).
fn main() -> anyhow::Result<()> {
    let refs: Vec<(String, String, Vec<u64>, Vec<f64>)> =
        serde_json::from_str(&std::fs::read_to_string("/tmp/py_vals.json")?)?;
    let f = sdrsc_lib::model_io::ModelFile::open(std::path::Path::new(
        "models/Stable-diffusion/betterboys25D_v60.safetensors",
    ))?;
    for (name, _dt, shape, vals) in refs.iter().cloned() {
        let t = f.require(&name)?;
        assert_eq!(t.info.dims, shape, "{name}: shape");
        let got = sdrsc_lib::model_io::to_f32(&t)?;
        for (i, want) in vals.iter().enumerate() {
            let g = got[i] as f64;
            let rel = (g - want).abs() / want.abs().max(1e-30);
            assert!(rel < 1e-5, "{name}[{i}]: rust {g} vs python {want}");
        }
        println!("ok {name} {:?} (first {:?})", t.info.dims, &got[..vals.len().min(4)]);
    }
    println!("all {} tensors match python", refs.len());
    Ok(())
}
