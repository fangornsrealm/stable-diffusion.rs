fn main() {
    let dirs = vec![std::path::PathBuf::from("models/upscalers")];
    let path = sdrsc_lib::upscaler::resolve_upscaler("ESRGAN-Box-4x", &dirs);
    let file = sdrsc_lib::model_io::ModelFile::open(&path).unwrap();
    let mut counts = std::collections::BTreeMap::<String, usize>::new();
    for name in file.tensor_names() {
        if !name.ends_with(".weight") { continue; }
        let base = name.strip_suffix(".weight").unwrap();
        let key = if base.contains(".RDB") { "rpdb".to_string() }
            else if base == "model.0" { "first".to_string() }
            else if base.starts_with("model.") { format!("body-{}", base.split('.').nth(1).unwrap()) }
            else { format!("other:{}", base) };
        *counts.entry(key).or_default() += 1;
    }
    for (k, v) in counts { println!("{k}: {v}"); }
}
