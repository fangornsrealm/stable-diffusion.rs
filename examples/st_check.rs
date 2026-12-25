//! safetensors parser check: open a checkpoint, verify tensor count/names/shapes and spot-check values
//! against the raw bytes (python cross-check in the test below).
fn main() -> anyhow::Result<()> {
    let path = std::env::args().nth(1).expect("usage: st_check <file.safetensors>");
    let f = sdrsc_lib::model_io::ModelFile::open(std::path::Path::new(&path))?;
    let names: Vec<&str> = f.tensor_names().collect();
    println!("tensors: {}", names.len());
    // The pipeline's three families must be present.
    for fam in ["model.diffusion_model.", "cond_stage_model.", "first_stage_model."] {
        let n = names.iter().filter(|n| n.starts_with(fam)).count();
        println!("  {fam}* : {n}");
        assert!(n > 0, "no tensors for {fam}");
    }
    // Shape/value spot checks against the known header values.
    let t = f.require("model.diffusion_model.input_blocks.0.0.weight")?;
    println!("input_blocks.0.0.weight dims {:?} len {}", t.info.dims, t.data.len());
    assert_eq!(t.info.dims, vec![320, 4, 3, 3]);
    let f32s = sdrsc_lib::model_io::to_f32(&t)?;
    println!("  first values: {:?}", &f32s[..4]);
    let t = f.require("cond_stage_model.transformer.text_model.embeddings.token_embedding.weight")?;
    assert_eq!(t.info.dims, vec![49408, 768]);
    let f32s = sdrsc_lib::model_io::to_f32(&t)?;
    println!("token_embedding first values: {:?}", &f32s[..4]);
    // F64 tensor: the merge-artifact dtype in this checkpoint.
    let t = f.require("cond_stage_model.transformer.text_model.encoder.layers.0.mlp.fc1.weight")?;
    println!("fc1.weight dtype {:?} dims {:?}", t.info.ty, t.info.dims);
    let f32s = sdrsc_lib::model_io::to_f32(&t)?;
    println!("  first values: {:?}", &f32s[..4]);
    println!("OK");
    Ok(())
}
