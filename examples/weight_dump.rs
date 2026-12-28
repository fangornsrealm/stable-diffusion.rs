//! Dump loaded weights to .f32 files for inspection. usage: weight_dump <model> <name...>
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let file = sdrsc_lib::model_io::ModelFile::open(std::path::Path::new(&args[1]))?;
    for name in &args[2..] {
        let w = sdrsc_lib::model_io::load_weight(&file, name)?;
        let out = format!("/tmp/alter-zero-1028/18f562b46c06011b-784/scratchpad/w_{}.f32", name.replace('.', "_"));
        {
            let mut bytes = Vec::with_capacity(w.data.len() * 4);
            for v in &w.data { bytes.extend_from_slice(&v.to_le_bytes()); }
            std::fs::write(&out, &bytes)?;
        }
        eprintln!("{}: rows={} cols={} len={} id={} -> {}", name, w.rows, w.cols, w.data.len(), w.id, out);
    }
    Ok(())
}
