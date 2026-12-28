use sdrsc_lib::lora::{KohyaIndex, LoraFile};
use sdrsc_lib::model_io::ModelFile;
fn main() {
    let base = ModelFile::open(std::path::Path::new("models/Stable-diffusion/unnamedixlRealisticModel_v5.safetensors")).unwrap();
    let idx = KohyaIndex::build(&base);
    let lora = LoraFile::open(std::path::Path::new("models/Lora/AdaWongK112.safetensors")).unwrap();
    let mut resolved = 0; let mut unresolved = 0;
    for (key, pair) in &lora.pairs {
        let up = (pair.up.len()/pair.rank.max(1), pair.rank);
        let down = (pair.rank, pair.down.len()/pair.rank.max(1));
        if idx.resolve(key, up, down).is_some() { resolved += 1 } else { unresolved += 1 }
    }
    println!("AdaWongK112: resolved {resolved} unresolved {unresolved}");
    // sample an unresolved key
    for (key, pair) in &lora.pairs {
        let up = (pair.up.len()/pair.rank.max(1), pair.rank);
        let down = (pair.rank, pair.down.len()/pair.rank.max(1));
        if idx.resolve(key, up, down).is_none() {
            println!("UNRESOLVED {key} up={up:?} down={down:?}");
            break;
        }
    }
}
