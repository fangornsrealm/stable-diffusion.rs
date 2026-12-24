//! sdrsc — a pure-Rust stable-diffusion.cpp equivalent for Intel Arc (Battlemage) via Level Zero.
//!
//! Pipeline: prompt -> CLIP text encoder -> UNet denoise (DDIM) -> VAE decode -> PNG/JPG.
//! Backends: `l0` (Level Zero on the Arc, default) and `cpu`.

mod args;
mod gguf;
mod model_io;
mod ops;
mod scheduler;
mod text_encoder;
mod unet;
mod vae;
mod tokenizer;
mod tensor;
mod generator;
mod l0;

use anyhow::Context;
use clap::Parser;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let args = args::Args::parse();
    let t0 = Instant::now();

    println!("sdrsc: loading model {}", args.model.display());
    let file = gguf::GgufFile::open(&args.model)
        .with_context(|| format!("open {}", args.model.display()))?;
    println!("sdrsc: {} tensors, header in {:.2?}", file.tensors.len(), t0.elapsed());

    let mut ctx = model_io::RunContext::new(args.clone())?;
    println!("sdrsc: backend = {}", ctx.engine.name());

    // ---- text encoding ----
    if !args.prompt.is_empty() || args.negative_prompt.is_empty() {
        let mut te = text_encoder::TextEncoder::load(&file)?;
        if !args.prompt.is_empty() {
            let t = Instant::now();
            let emb = te.encode(&ctx, &args.prompt)?;
            println!("sdrsc: text encoded ({:?}) in {:.2?}", args.prompt, t.elapsed());
            ctx.set_cond(emb);
        }
        if !args.negative_prompt.is_empty() {
            let t = Instant::now();
            let emb = te.encode(&ctx, &args.negative_prompt)?;
            println!("sdrsc: negative encoded in {:.2?}", t.elapsed());
            ctx.set_uncond(emb);
        }
    }

    // ---- denoise + decode ----
    let mut gen = generator::Generator::new(&file, &ctx)?;
    let rgb = {
        let t = Instant::now();
        let img = gen.generate(&mut ctx)?;
        println!("sdrsc: generate in {:.2?}", t.elapsed());
        img
    };

    model_io::save_image(&rgb, args.out_path())?;
    println!(
        "sdrsc: wrote {} ({}x{}) — total {:.2?}",
        args.out_path().display(),
        rgb.w,
        rgb.h,
        t0.elapsed()
    );
    Ok(())
}