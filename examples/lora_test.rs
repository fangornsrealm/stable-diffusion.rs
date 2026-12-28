// quick integration test of lora parsing + merging against real files
use sdrsc_lib::lora;
fn main() {
    let prompt = "a <lora:add-detail-xl:1.0> cat <lora:cloud:0.8> sitting";
    let specs = lora::parse_lora_tags(prompt);
    println!("parsed {} specs:", specs.len());
    for s in &specs { println!("  {} -> {}", s.name, s.weight); }
    let stripped = lora::strip_lora_tags(prompt);
    println!("stripped: {stripped:?}");
    // resolve against the project models dir
    let dirs = vec![std::path::PathBuf::from("models/Lora")];
    for s in &specs {
        let p = lora::resolve_lora(&s.name, &dirs);
        println!("resolve {} -> {} exists={}", s.name, p.display(), p.exists());
    }
}
