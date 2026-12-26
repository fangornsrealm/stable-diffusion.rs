use sdrsc_lib::model_io::ModelFile;
use std::io::Write;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let file = ModelFile::open(std::path::Path::new(&a[1])).unwrap();
    let name = a[2].clone();
    let t = file.require(&name).unwrap();
    let v = sdrsc_lib::model_io::to_f32(&t).unwrap();
    let mut f = std::fs::File::create("w_dump.bin").unwrap();
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    f.write_all(&bytes).unwrap();
    eprintln!("dumped {} len={}", name, v.len());
}
