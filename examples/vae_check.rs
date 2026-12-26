// Decode a given latent .npy through sdrsc's VAE and write the RGB as a raw f32 blob.
// usage: vae_check <model.gguf> <latent.npy> <out_rgb.f32>
use clap::Parser;
use sdrsc_lib::args::Args;

fn load_npy_f32(path: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap();
    let mut i = 6usize; i += 2;
    let header_len = u16::from_le_bytes([bytes[i], bytes[i + 1]]) as usize; i += 2; i += header_len;
    let data = &bytes[i..];
    let mut v = Vec::with_capacity(data.len() / 4);
    for chunk in data.chunks(4) {
        v.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    v
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model = args[1].clone();
    let latent_path = &args[2];
    let out_path = &args[3];
    let opt = Args::parse_from([
        "vae_check", &model, "--prompt", "x", "--w", "256", "--h", "256",
        "--steps", "4", "--cfg-scale", "0.0", "--seed", "1234", "--backend", "cpu", "-o", "out",
    ]);
    let ctx = sdrsc_lib::model_io::RunContext::new(opt).expect("run ctx");
    let file = sdrsc_lib::model_io::ModelFile::open(std::path::Path::new(&model)).expect("open model");
    let vae = sdrsc_lib::vae::VaeDecoder::load(&file).unwrap();
    let eng = ctx.engine.as_ref();
    let lat = load_npy_f32(latent_path);
    eprintln!("latent len={}", lat.len());
    let dims: Vec<usize> = if lat.len() == 4 * 32 * 32 { vec![1, 4, 32, 32] } else { vec![1, 4, 32, 32] };
    let lat_act = sdrsc_lib::ops::Act::from(&dims, lat);
    let mut rgb = sdrsc_lib::ops::Act::zeros(&[1, 3, 256, 256]);
    vae.decode(eng, &lat_act, 0.18215, &mut rgb);
    let bytes: Vec<u8> = rgb.data.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(out_path, bytes).unwrap();
    let mean: f32 = rgb.data.iter().sum::<f32>() / rgb.data.len() as f32;
    let rms: f32 = (rgb.data.iter().map(|v| v * v).sum::<f32>() / rgb.data.len() as f32).sqrt();
    eprintln!("rgb mean={:.4} rms={:.4} len={}", mean, rms, rgb.data.len());
}
