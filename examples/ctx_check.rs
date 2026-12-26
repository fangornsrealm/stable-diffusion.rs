//! Dump sdrsc's CLIP text embedding (seq x dim) f32 to a .npy for comparison
//! with stable-diffusion.cpp's `pos.crossattn`.
//! usage: ctx_check <model.gguf> <prompt> <out.npy>
use std::io::Write;
use clap::Parser;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (model, prompt, out) = (&args[1], &args[2], &args[3]);
    let file = sdrsc_lib::model_io::ModelFile::open(std::path::Path::new(model)).expect("open model");
    let opt = sdrsc_lib::args::Args::parse_from([
        "ctx_check", model, "--prompt", "x",
        "--backend", "cpu", "--w", "256", "--h", "256",
    ]);
    let mut ctx = sdrsc_lib::model_io::RunContext::new(opt).expect("run ctx");
    let te = sdrsc_lib::text_encoder::TextEncoder::load(&file).expect("load te");
    let ids: Vec<u32> = if prompt.trim().is_empty() {
        let mut v = vec![sdrsc_lib::tokenizer::EOS; 77]; v[0] = sdrsc_lib::tokenizer::BOS; v
    } else {
        let dir = std::path::PathBuf::from(std::env::var("SDRSC_CLIP_VOCAB").unwrap_or_else(|_| "/ssd/models/clip-vocab".into()));
        let tok = sdrsc_lib::tokenizer::ClipTokenizer::load(&dir).expect("tok");
        let mut ids = tok.encode(prompt).expect("encode");
        if ids.len() > 77 { ids.truncate(77); }
        ids
    };
    println!("token ids (n={}): {:?}", ids.len(), ids);
    let emb = te.encode(&ctx, prompt).expect("encode");
    let (seq, dim) = (emb.seq, emb.dim);
    // npy v1.0 header: magic(6) + version(2) + header_len(2, u16 LE) + dict(padded to 64 incl the trailing NUL)
    let dict = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({seq}, {dim}), }}");
    let total = 6 + 2 + 2 + dict.len() + 1; // +1 for the trailing NUL
    let pad = (64 - (total % 64)) % 64;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"\x93NUMPY");
    bytes.push(1u8);
    bytes.push(0u8);
    bytes.extend_from_slice(&((dict.len() + 1 + pad) as u16).to_le_bytes());
    bytes.extend_from_slice(dict.as_bytes());
    bytes.extend(std::iter::repeat(b' ').take(pad));
    bytes.push(b'\n');
    for v in &emb.data { bytes.extend_from_slice(&v.to_le_bytes()); }
    std::fs::write(out, &bytes).unwrap();
    let rms: f32 = emb.data.iter().map(|v| v * v).sum::<f32>().sqrt() / (emb.data.len() as f32).sqrt();
    let mx = emb.data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    println!("wrote {} seq={} dim={} elems={} rms={:.4} max={:.4}", out, seq, dim, emb.data.len(), rms, mx);
}
