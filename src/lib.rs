//! sdrsc — a pure-Rust stable-diffusion.cpp equivalent for Intel Arc (Battlemage) via Level Zero.
//!
//! Pipeline: prompt -> CLIP text encoder -> UNet denoise (DDIM) -> VAE decode -> PNG/JPG.
//! Backends: `l0` (Level Zero on the Arc, default), `vulkan` (ash), `cuda` (NVIDIA, via cudarc) and `cpu`.

pub mod args;
pub mod backend;
pub mod gguf;
pub mod model_io;
pub mod safetensors;
pub mod pth;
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
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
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
    generate_from_args_with_abort(args, &mut on_event, &Arc::new(Mutex::new(None)))
}

/// Cooperative-abort cancellation slot: the WebUI stores the generator's abort flag
/// here while a job runs, so its "Stop" endpoint can set it from the API thread.
pub type AbortSlot = Arc<Mutex<Option<Arc<AtomicBool>>>>;

/// As [`generate_from_args`], but registers the generator's abort flag in `abort`
/// while the batch runs (None = no cancellation possible).
pub fn generate_from_args_with_abort<F: FnMut(String)>(
    mut args: args::Args,
    on_event: &mut F,
    abort: &AbortSlot,
) -> anyhow::Result<()> {
    let mut say = |s: String| on_event(s);
    let t0 = Instant::now();

    // ---- backend: resolve `auto` / validate the pinned one ----
    backend::resolve(&mut args);
    say(format!("sdrsc: backend = {}", args.backend_name()));

    // ---- LoRA: parse <lora:name:weight> tags out of the prompts ----
    let mut lora_specs = lora::parse_lora_tags(&args.prompt);
    lora_specs.extend(lora::parse_lora_tags(&args.negative_prompt));
    // explicit --lora flags / WebUI LORA picker entries append (dedup by name,
    // first weight wins)
    for (name, weight) in args
        .loras
        .iter()
        .map(|p| (p.to_string_lossy().into_owned(), 1.0f32))
        .chain(args.lora_specs.iter().map(|s| {
            let (name, weight) = match s.rsplit_once('@') {
                Some((n, w)) => (n.to_string(), w.parse::<f32>().unwrap_or(1.0)),
                None => (s.clone(), 1.0),
            };
            (name, weight)
        }))
    {
        if !lora_specs.iter().any(|sp| sp.name == name) {
            lora_specs.push(lora::LoraSpec { name, weight });
        }
    }
    // strip the tags from the text the encoders see
    args.prompt = lora::strip_lora_tags(&args.prompt);
    args.negative_prompt = lora::strip_lora_tags(&args.negative_prompt);

    // ---- model resolution (sd-next style typed lookup) ----
    let cfg = crate::config::Config::load().unwrap_or_default();
    let model_ref = args::ModelRef::parse(&args.model.to_string_lossy());
    let model_path = model_ref.resolve(&cfg, "checkpoints").ok_or_else(|| {
        anyhow::anyhow!(
            "no checkpoint found for '{}': looked in the typed model dirs of {} and the project models/ tree",
            if model_ref.name.is_empty() { "<empty>" } else { &model_ref.name },
            cfg.models_dir.display()
        )
    })?;
    args.model = model_path.clone();

    say(format!("sdrsc: loading model {}", model_path.display()));
    let file = model_io::ModelFile::open(&model_path)
        .with_context(|| format!("open {}", model_path.display()))?;
    let ntensors = file.tensor_names().count();
    say(format!(
        "sdrsc: {} tensors, header in {:.2?}",
        ntensors,
        t0.elapsed()
    ));

    let mut ctx = model_io::RunContext::new(args.clone())?;
    say(format!("sdrsc: backend = {}", ctx.engine.name()));

    // ---- LoRA merge: fold the low-rank deltas into the base weights ----
    // Resolve each LoRA against the typed lora directories only (sd-next style).
    let lora_dirs: Vec<std::path::PathBuf> = {
        let dirs: Vec<std::path::PathBuf> = cfg.model_search_dirs();
        dirs.into_iter().filter(|d| crate::config::model_type_for_dir(&d.file_name().map(|s| s.to_string_lossy()).unwrap_or_default()).map_or(false, |t| t == "loras")).collect()
    };
    for spec in lora_specs.iter_mut() {
        if !PathBuf::from(&spec.name).exists() {
            let resolved = args::ModelRef::parse(&spec.name).resolve(&cfg, "loras");
            if let Some(p) = resolved {
                spec.name = p.to_string_lossy().into_owned();
            }
        }
    }
    let merged_weights = if lora_specs.is_empty() {
        std::collections::HashMap::new()
    } else {
        say(format!("sdrsc: merging {} lora(s)", lora_specs.len()));
        lora::merge_loras(&lora_specs, &file, &lora_dirs)?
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
    // Cooperative cancellation (WebUI Stop button): register the abort flag before the
    // batch so it can be triggered from the API thread.
    if let Ok(mut g) = abort.lock() {
        *g = Some(gen.abort_handle());
    }
    let imgs = {
        let t = Instant::now();
        let v = gen.generate_batch(&mut ctx)?;
        say(format!("sdrsc: generate in {:.2?}", t.elapsed()));
        v
    };
    if let Ok(mut g) = abort.lock() {
        *g = None;
    }

    // ---- optional 4x upscale ----
    let imgs = if args.upscale.is_empty() {
        imgs
    } else {
        let path = args::ModelRef::parse(&args.upscale)
            .resolve(&cfg, "upscalers")
            .ok_or_else(|| anyhow::anyhow!("no upscaler found for '{}'", args.upscale))?;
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

    // ---- EXIF/PNG metadata: prompt, negative prompt and generation parameters ----
    let meta_text = generation_metadata(
        &args.prompt,
        &args.negative_prompt,
        &args,
        args.backend_name(),
        t0.elapsed(),
    );

    for (i, rgb) in imgs.iter().enumerate() {
        // Stop button: nothing more is written once the abort flag is set; the
        // remaining batch images are discarded (the WebUI keeps the next jobs).
        if abort_aborted(abort) {
            anyhow::bail!("generation aborted by user after {i} image(s)");
        }
        // Output naming:
        //   - output == "-" (the WebUI's auto-naming request): <000001>-<ISO date>-<model>.jpg
        //     in the configured output directory (the numeric prefix is zero-padded to
        //     six digits so names sort lexicographically).
        //   - a real path: used as-is (single) or with a <stem>-<i><ext> suffix (batch).
        let path = if args.output.as_os_str() == "-" {
            let stem = args
                .model
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "out".into());
            let out_dir = crate::config::expand_tilde(&cfg.output_dir);
            std::fs::create_dir_all(&out_dir)
                .with_context(|| format!("create output dir {}", out_dir.display()))?;
            let n = model_io::next_output_number(&out_dir);
            let date = iso_date();
            let ext = args.output_ext(cfg.defaults.output_ext.clone());
            let name = if imgs.len() == 1 {
                format!("{n:06}-{date}-{stem}.{ext}")
            } else {
                format!("{n:06}-{date}-{stem}-{i}.{ext}")
            };
            out_dir.join(name)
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
        model_io::save_image_meta(rgb, &path, Some(&meta_text))?;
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

/// Whether the cooperative-abort slot holds a flag that was set.
fn abort_aborted(abort: &AbortSlot) -> bool {
    abort
        .lock()
        .ok()
        .and_then(|g| g.clone())
        .map(|f| f.load(Ordering::Relaxed))
        .unwrap_or(false)
}

/// The generation-parameters text embedded in saved images (PNG tEXt / JPEG EXIF).
fn generation_metadata(
    prompt: &str,
    negative_prompt: &str,
    args: &args::Args,
    backend: &str,
    total: std::time::Duration,
) -> String {
    format!(
        "Prompt: {prompt}\nNegative prompt: {negative_prompt}\n\
Steps: {steps}, Sampler: {schedule}, CFG scale: {cfg}, Seed: {seed}, \
Size: {w}x{h}, Batch: {batch}, Backend: {backend}, Model: {model}, Total time: {total:.2?}",
        steps = args.steps,
        schedule = args.schedule,
        cfg = args.cfg_scale,
        seed = args.seed,
        w = args.w,
        h = args.h,
        batch = args.batch,
        backend = backend,
        model = args.model.display(),
    )
}

/// Local wall-clock time as `YYYY-MM-DDThh:mm:ss` (RFC 3339, the automatic output
/// file names use `<number>-<ISO date>-<model>.jpg`).
fn iso_date() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let (y, mo, d, h, mi, s) = civil_from_secs(secs);
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}")
}

/// Seconds since the epoch -> local (y, month, day, hour, minute, second). The standard
/// civil-date algorithm (Howard Hinnant), UTC — the file names just need to sort and be
/// human-readable.
fn civil_from_secs(secs: u64) -> (u64, u64, u64, u64, u64, u64) {
    let days = (secs / 86400) as i64;
    let tod = secs % 86400;
    let h = tod / 3600;
    let mi = (tod % 3600) / 60;
    let s = tod % 60;
    // days since 1970-01-01 -> civil date (Hinnant; the era shift is +719468 days
    // because his epoch is 0000-03-01)
    let z = days as i64 + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    // Hinnant's own formulation uses a 4-year era (146097 days); here `era` is the
    // 400-year era (146097 * 4 days), hence era * 400.
    let y = (yoe as i64 + era * 400) as u64;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    // Hinnant's March-based year: mp 0 = March, so the civil January/February belong
    // to the FOLLOWING year (y + (mo <= 2)).
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = y + u64::from(mo <= 2);
    (y, mo, d, h, mi, s)
}

/// The CLI entry point.
pub fn run() -> anyhow::Result<()> {
    let args = args::Args::parse();
    generate_from_args(args, |line| println!("{line}"))
}