//! sdrsc — a pure-Rust stable-diffusion.cpp equivalent for Intel Arc (Battlemage) via Level Zero.
//!
//! Pipeline: prompt -> CLIP text encoder -> UNet denoise (DDIM) -> VAE decode -> PNG/JPG.
//! Backends: `l0` (Level Zero on the Arc, default), `vulkan` (ash), `cuda` (NVIDIA, via cudarc) and `cpu`.

pub mod args;
pub mod gguf;
pub mod model_io;
pub mod safetensors;
pub mod ops;
pub mod scheduler;
pub mod text_encoder;
pub mod unet;
pub mod vae;
pub mod tokenizer;
pub mod tensor;
pub mod generator;
pub mod l0;
pub mod vulkan;
pub mod cuda;
pub mod hip;

#[cfg(feature = "webui")]
pub mod webui;

#[cfg(feature = "webui")]
pub mod config;

use anyhow::Context;
use clap::Parser;
use std::path::PathBuf;
use std::time::Instant;

/// Run one generation from parsed CLI args, exactly as the CLI binary does.
/// `on_event` receives human-readable log lines (CLI prints them; the WebUI feeds its log monitor).
pub fn generate_from_args<F: FnMut(String)>(
    args: args::Args,
    mut on_event: F,
) -> anyhow::Result<()> {
    let mut say = |s: String| on_event(s);
    let t0 = Instant::now();

    say(format!("sdrsc: loading model {}", args.model.display()));
    let file = model_io::ModelFile::open(&args.model)
        .with_context(|| format!("open {}", args.model.display()))?;
    let ntensors = file.tensor_names().count();
    say(format!(
        "sdrsc: {} tensors, header in {:.2?}",
        ntensors,
        t0.elapsed()
    ));

    let mut ctx = model_io::RunContext::new(args.clone())?;
    say(format!("sdrsc: backend = {}", ctx.engine.name()));

    // ---- text encoding ----
    if !args.prompt.is_empty() || args.negative_prompt.is_empty() {
        let mut te = text_encoder::TextEncoder::load(&file)?;
        // Record the CLIP hidden dim so the scheduler picks the right beta family
        // (SD1 = 768, SD2 = 1024) — the same discriminator stable-diffusion.cpp uses.
        ctx.set_clip_dim(te.dim());
        if !args.prompt.is_empty() {
            let t = Instant::now();
            let emb = te.encode(&ctx, &args.prompt)?;
            say(format!("sdrsc: text encoded ({:?}) in {:.2?}", args.prompt, t.elapsed()));
            ctx.set_cond(emb);
        }
        if !args.negative_prompt.is_empty() {
            let t = Instant::now();
            let emb = te.encode(&ctx, &args.negative_prompt)?;
            say(format!("sdrsc: negative encoded in {:.2?}", t.elapsed()));
            ctx.set_uncond(emb);
        }
    }

    // ---- denoise + decode ----
    let mut gen = generator::Generator::new(&file, &ctx)?;
    let imgs = {
        let t = Instant::now();
        let v = gen.generate_batch(&mut ctx)?;
        say(format!("sdrsc: generate in {:.2?}", t.elapsed()));
        v
    };

    for (i, rgb) in imgs.iter().enumerate() {
        // The WebUI passes output == "-" as a sentinel: it pre-assigned the real
        // file name(s) and reads them back from the queue API. The CLI passes a
        // real path; batch mode derives <stem>-<i><ext> from it.
        let path = if args.output.as_os_str() == "-" {
            PathBuf::from(format!(
                "outputs/webui/{}-{}.png",
                args.model
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "out".into()),
                if imgs.len() == 1 {
                    args.seed.to_string()
                } else {
                    format!("{}-{}", args.seed, i)
                }
            ))
        } else if imgs.len() == 1 {
            args.out_path().to_path_buf()
        } else {
            let stem = args.out_path().with_extension("");
            let ext = args
                .out_path()
                .extension()
                .map(|e| format!(".{}", e.to_string_lossy()))
                .unwrap_or_else(|| ".png".into());
            stem.with_file_name(format!(
                "{}-{}{}",
                stem.file_name()
                    .map(|f| f.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "out".into()),
                i,
                ext
            ))
        };
        model_io::save_image(rgb, &path)?;
        say(format!(
            "sdrsc: wrote {} ({}x{}) — total {:.2?}",
            path.display(),
            rgb.w,
            rgb.h,
            t0.elapsed()
        ));
    }
    Ok(())
}

/// The CLI entry point.
pub fn run() -> anyhow::Result<()> {
    let args = args::Args::parse();
    generate_from_args(args, |line| println!("{line}"))
}