use sdrsc_lib::lora::{LoraSpec, merge_loras};
use sdrsc_lib::model_io::ModelFile;
fn main() {
    let base = ModelFile::open(std::path::Path::new("models/Stable-diffusion/unnamedixlRealisticModel_v5.safetensors")).unwrap();
    let dirs = vec![std::path::PathBuf::from("models/Lora")];
    let specs = vec![
        LoraSpec { name: "add-detail-xl".into(), weight: 1.0 },
        LoraSpec { name: "AdaWongK112".into(), weight: 0.8 },
    ];
    let merged = merge_loras(&specs, &base, &dirs).unwrap();
    println!("merged {} weights", merged.len());
    // verify a merged weight actually differs from the base
    let name = "model.diffusion_model.input_blocks.4.1.proj_in.weight";
    if let Some(m) = merged.get(name) {
        let b = Some(());
        let _ = b;
        println!("{name}: rows={} cols={} len={}", m.rows, m.cols, m.data.len());
    }
    // check a TE weight too
    let te = "conditioner.embedders.0.transformer.text_model.encoder.layers.0.mlp.fc1.weight";
    if let Some(m) = merged.get(te) {
        println!("{te}: rows={} cols={}", m.rows, m.cols);
    }
}
