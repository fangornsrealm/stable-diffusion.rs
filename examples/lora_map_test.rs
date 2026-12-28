use sdrsc_lib::lora::{KohyaIndex, LoraFile};
use sdrsc_lib::model_io::ModelFile;
use std::collections::HashMap;
fn main() {
    let base = ModelFile::open(std::path::Path::new("models/Stable-diffusion/unnamedixlRealisticModel_v5.safetensors")).unwrap();
    let idx = KohyaIndex::build(&base);
    for path in ["models/Lora/add-detail-xl.safetensors", "models/Lora/AdaWongK112.safetensors"] {
        let lora = LoraFile::open(std::path::Path::new(path)).unwrap();
        let mut by_net: HashMap<String,(usize,usize)> = HashMap::new();
        for (key, pair) in &lora.pairs {
            let net = key.split('_').nth(1).unwrap_or("?").to_string();
            let up = (pair.up.len()/pair.rank.max(1), pair.rank);
            let down = (pair.rank, pair.down.len()/pair.rank.max(1));
            let e = by_net.entry(net).or_default();
            if idx.resolve(key, up, down).is_some() { e.0 += 1 } else { e.1 += 1 }
        }
        println!("{path}:");
        let mut v: Vec<_> = by_net.into_iter().collect();
        v.sort();
        for (net,(h,m)) in v { println!("  {net}: hit {h} miss {m}"); }
    }
}
