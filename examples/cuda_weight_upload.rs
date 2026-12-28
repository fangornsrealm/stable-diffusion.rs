//! Upload the real f64 UNet weights (the ones the pipeline wedges on) to the CUDA engine.
use sdrsc_lib::ops::Engine;
fn main() -> anyhow::Result<()> {
    let eng = sdrsc_lib::ops::CudaEngine::new(0)?;
    let file = sdrsc_lib::model_io::ModelFile::open(std::path::Path::new(
        "/home/fangorn/sdnext/models/Stable-diffusion/betterboys25D_v60.safetensors"))?;
    let names = [
        "model.diffusion_model.input_blocks.1.1.proj_in.weight",
        "model.diffusion_model.input_blocks.1.1.transformer_blocks.0.ff.net.0.proj.weight",
        "model.diffusion_model.input_blocks.1.1.transformer_blocks.0.ff.net.2.weight",
    ];
    for name in names {
        let w = sdrsc_lib::model_io::load_weight(&file, name)?;
        let t = std::time::Instant::now();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| eng.debug_weight_buf(&w).is_some()));
        println!("upload {} ({} floats): {:?} in {:.2?}", name, w.data.len(), r.as_ref().map(|_| ()).is_ok(), t.elapsed());
    }
    Ok(())
}
