//! sdrsc — a pure-Rust stable-diffusion.cpp equivalent for Intel Arc (Battlemage) via Level Zero.
//!
//! Pipeline: prompt -> CLIP text encoder -> UNet denoise (DDIM) -> VAE decode -> PNG/JPG.
//! Backends: `l0` (Level Zero on the Arc, default), `vulkan` (ash), `cuda` (NVIDIA, via cudarc) and `cpu`.

pub mod args;
pub mod backend;
pub mod gguf;
pub mod model_io;
pub mod safetensors;
pub mod ops;
pub mod scheduler;
pub mod text_encoder;
pub mod sdxl_text_encoder;
pub mod unet;
pub mod vae;
pub mod lora;
pub mod upscaler;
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


/// The SDXL size-conditioning vector y (2816) = pooled projection (1280, zeros here — the
/// checkpoints ship no separate pooled tensor; stable-diffusion.cpp uses the OpenCLIP pooled
/// output, which for these merges is folded into the label_emb weights) followed by three
/// sinusoidal timestep_embedding(256) blocks: (h, w), (0, 0), (h, w) — the diffusers layout.
fn build_sdxl_y(w: u32, h: u32) -> Vec<f32> {
    const POOLED: usize = 1280;
    const EMB: usize = 256;
    let mut y = vec![0.0f32; POOLED + 3 * EMB];
    let pairs = [(h as f32, w as f32), (0.0, 0.0), (h as f32, w as f32)];
    for (pi, (hv, wv)) in pairs.iter().enumerate() {
        let half = EMB / 2;
        let mut row = vec![0.0f32; EMB];
        for j in 0..half {
            let freq = (-10000f32.ln() * j as f32 / half as f32).exp();
            // timestep_embedding pairs (t, w): the C++ reference uses sin for the first half,
            // cos for the second (flip_sin_to_cos = false default).
            row[j] = (wv * freq).sin();
            row[j + half] = (hv * freq).cos();
        }
        let off = POOLED + pi * EMB;
        y[off..off + EMB].copy_from_slice(&row);
    }
    y
}

/// Run one generation from parsed CLI args, exactly as the CLI binary does.
/// `on_event` receives human-readable log lines (CLI prints them; the WebUI feeds its log monitor).
pub fn generate_from_args<F: FnMut(String)>(
    mut args: args::Args,
    mut on_event: F,
) -> anyhow::Result<()> {
    let mut say = |s: String| on_event(s);
    let t0 = Instant::now();

    // ---- backend: resolve `auto` / validate the pinned one ----
    backend::resolve(&mut args);
    say(format!("sdrsc: backend = {}", args.backend_name()));

    // ---- LoRA: parse <lora:name:weight> tags out of the prompts ----
    let mut lora_specs = lora::parse_lora_tags(&args.prompt);
    lora_specs.extend(lora::parse_lora_tags(&args.negative_prompt));
    // explicit --lora flags append (dedup by name, first weight wins)
    for p in &args.loras {
        let name = p
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| p.to_string_lossy().into_owned());
        if !lora_specs.iter().any(|s| s.name == name) {
            lora_specs.push(lora::LoraSpec { name: p.to_string_lossy().into_owned(), weight: 1.0 });
        }
    }
    // strip the tags from the text the encoders see
    args.prompt = lora::strip_lora_tags(&args.prompt);
    args.negative_prompt = lora::strip_lora_tags(&args.negative_prompt);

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

    // ---- LoRA merge: fold the low-rank deltas into the base weights ----
    let cfg = crate::config::Config::load().unwrap_or_default();
    let mut search_dirs = cfg.model_search_dirs();
    // Always also search the well-known typed model dirs (loras, upscalers, ...) under
    // the data dir, plus the project-local `models/` tree — the config's model_dirs may
    // contain relative paths that don't resolve from the current directory.
    let mut extra: Vec<std::path::PathBuf> = Vec::new();
    let data_dir = cfg.models_dir.clone();
    for t in ["loras", "lora", "upscalers", "checkpoints", "vae", "text_encoder", "text_encoders", "clip", "embeddings"] {
        let p = data_dir.join(t);
        if p.is_dir() {
            extra.push(p);
        }
    }
    let proj_models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("models");
    if proj_models.is_dir() {
        extra.push(proj_models.clone());
        for t in ["Lora", "loras", "upscalers", "Stable-diffusion", "VAE", "Text-encoder"] {
            let p = proj_models.join(t);
            if p.is_dir() {
                extra.push(p);
            }
        }
    }
    search_dirs.extend(extra);
    let merged_weights = if lora_specs.is_empty() {
        std::collections::HashMap::new()
    } else {
        say(format!("sdrsc: merging {} lora(s)", lora_specs.len()));
        lora::merge_loras(&lora_specs, &file, &search_dirs)?
    };

    // ---- text encoding ----
    if sdxl_text_encoder::SdxlTextEncoder::is_sdxl(&file) {
        // SDXL dual-CLIP: the conditioning is the concat of the two towers (77, 2048).
        say("sdrsc: SDXL dual-CLIP text encoder".to_string());
        let mut te = sdxl_text_encoder::SdxlTextEncoder::load(&file)?;
        te.apply_lora_weights(&merged_weights);
        ctx.set_clip_dim(te.clip_total_dim());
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
        // SDXL size conditioning: y = pooled(1280, here zeros — no separate pooled projection
        // tensor in these checkpoints) + 3 x timestep_embedding(256) of the size pairs.
        let y = build_sdxl_y(args.w, args.h);
        ctx.set_sdxl_y(y);
    } else if !args.prompt.is_empty() || args.negative_prompt.is_empty() {
        let mut te = text_encoder::TextEncoder::load(&file)?;
        te.apply_lora_weights(&merged_weights);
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
    gen.set_lora_weights(merged_weights);
    let imgs = {
        let t = Instant::now();
        let v = gen.generate_batch(&mut ctx)?;
        say(format!("sdrsc: generate in {:.2?}", t.elapsed()));
        v
    };

    // ---- optional 4x upscale ----
    let imgs = if args.upscale.is_empty() {
        imgs
    } else {
        let path = upscaler::resolve_upscaler(&args.upscale, &search_dirs);
        say(format!("sdrsc: upscaling with {}", path.display()));
        let up_file = model_io::ModelFile::open(&path)
            .with_context(|| format!("open upscale model {}", path.display()))?;
        let up = upscaler::Upscaler::load(&up_file, &path)?;
        let scale = up.target_scale as u32;
        let t = Instant::now();
        let out: Vec<tensor::RgbImage> = imgs
            .iter()
            .map(|img| up.upscale(ctx.engine.as_ref(), img, 256).unwrap_or_else(|e| {
                say(format!("sdrsc: upscale failed ({e}); keeping original"));
                img.clone()
            }))
            .collect();
        say(format!("sdrsc: upscaled {scale}x in {:.2?}", t.elapsed()));
        out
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