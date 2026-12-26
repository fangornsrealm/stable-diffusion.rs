// Dump sdrsc's text encoder context for a prompt as raw f32 (seq*dim, seq=77, dim=1024).
// usage: te_check <model.gguf> <prompt...>
use clap::Parser;
use std::io::Write;
use sdrsc_lib::args::Args;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model = args[1].clone();
    let prompt = args[2..].join(" ");
    let file = sdrsc_lib::model_io::ModelFile::open(std::path::Path::new(&model)).expect("open");
    let opt = Args::parse_from([
        "te_check", &model, "--prompt", "x", "--backend", "cpu",
    ]);
    let mut ctx = sdrsc_lib::model_io::RunContext::new(opt).expect("ctx");
    let te = sdrsc_lib::text_encoder::TextEncoder::load(&file).expect("load te");
    ctx.set_clip_dim(te.dim());
    let emb = te.encode(&ctx, &prompt).expect("encode");
    std::eprintln!("seq={} dim={} len={}", emb.seq, emb.dim, emb.data.len());
    let bytes: Vec<u8> = emb.data.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write("sdrsc_ctx.bin", bytes).unwrap();
    let rms: f32 = (emb.data.iter().map(|v| v * v).sum::<f32>() / emb.data.len() as f32).sqrt();
    let mean: f32 = emb.data.iter().sum::<f32>() / emb.data.len() as f32;
    std::eprintln!("sdrsc ctx rms={:.5} mean={:.5}", rms, mean);
}
