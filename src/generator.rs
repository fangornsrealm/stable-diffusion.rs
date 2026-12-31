//! The generation driver: load model parts, run the denoise loop, decode the VAE.

use rayon::prelude::*;
use crate::model_io::RunContext;
use crate::ops::Act;
use crate::scheduler;
use crate::tensor::{Embeddings, RgbImage};
use crate::unet::Unet;
use crate::vae::VaeDecoder;
use anyhow::{Result, ensure};
use indicatif::{ProgressBar, ProgressStyle};

pub struct Generator {
    unet: Unet,
    vae: VaeDecoder,
    /// `--save-latents`: keep the final sampled latents here (raw f32 LE).
    latents_path: Option<std::path::PathBuf>,
    /// Cooperative cancellation (WebUI "Stop"): checked between denoise steps, batch
    /// images and UNet forward calls. Set from any thread.
    abort: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl Generator {
    pub fn new(file: &crate::model_io::ModelFile, ctx: &RunContext) -> Result<Self> {
        let unet = Unet::load(file, ctx)?;
        let vae = VaeDecoder::load(file)?;
        Ok(Generator {
            unet,
            vae,
            latents_path: ctx.opt.save_latents.clone(),
            abort: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        })
    }

    /// Signal an abort: the denoise loop and batch loop stop as soon as possible and
    /// `generate_batch` returns an error ("generation aborted").
    pub fn abort_handle(&self) -> std::sync::Arc<std::sync::atomic::AtomicBool> {
        self.abort.clone()
    }

    /// Apply LoRA-merged weights (from `lora::merge_loras`) to the UNet, in place.
    pub fn set_lora_weights(&mut self, merged: std::collections::HashMap<String, crate::ops::Weight>) {
        self.unet.apply_lora_weights(&merged);
    }

    /// Run the full pipeline; returns the decoded RGB image.
    pub fn generate(&mut self, ctx: &mut RunContext) -> Result<RgbImage> {
        let imgs = self.generate_batch(ctx)?;
        Ok(imgs.into_iter().next().unwrap_or_else(|| RgbImage {
            w: 0,
            h: 0,
            data: Vec::new(),
        }))
    }

    /// Run the full pipeline `batch` times (independent seeds per image).
    pub fn generate_batch(&mut self, ctx: &mut RunContext) -> Result<Vec<RgbImage>> {
        let batch = ctx.opt.batch.max(1) as usize;
        let mut out = Vec::with_capacity(batch);
        for i in 0..batch {
            // Stop button: abort the whole remaining batch at an image boundary.
            if self.abort.load(std::sync::atomic::Ordering::Relaxed) {
                anyhow::bail!("generation aborted by user");
            }
            // vary the seed per image in a batch: seed 0 stays fully random, otherwise seed+i
            if batch > 1 {
                let base = ctx.opt.seed;
                ctx.opt.seed = if base == 0 { 0 } else { base + i as u64 };
            }
            out.push(self.generate_one(ctx)?);
        }
        Ok(out)
    }

    /// Run the denoise loop + VAE decode once; returns the decoded RGB image.
    fn generate_one(&mut self, ctx: &mut RunContext) -> Result<RgbImage> {
        let opt = &ctx.opt;
        let eng = ctx.engine.as_ref();
        let (w, h) = (opt.w as usize, opt.h as usize);
        ensure!(w % 8 == 0 && h % 8 == 0, "width/height must be multiples of 8");

        // ---- schedule first: init noise must be scaled to match sigma_max ----
        let sched = scheduler::make_schedule(&opt.schedule, 0.0, opt.steps as usize, ctx.clip_dim());

        // ---- initial latents: x = sigma_max * N(0,1) (B=1, 4, h/8, w/8) — the reference
        // sampling starts from noise scaled to the max sigma of the discrete schedule. ----
        let mut rng = if opt.seed == 0 {
            rand::rngs::StdRng::from_entropy()
        } else {
            rand::rngs::StdRng::seed_from_u64(opt.seed)
        };
        use rand::SeedableRng;
        let lz = (w / 8) * (h / 8);
        let mut latents = vec![0.0f32; 4 * lz];
        // standard normals via Box-Muller (rand 0.8's gen::<f32> is uniform [0,1)); scale to sigma_max.
        let mut have_spare = false;
        let mut spare = 0.0f32;
        for v in latents.iter_mut() {
            if !have_spare {
                // Box-Muller: u1 in (0,1) -> radius; u2 in (0,1) -> ANGLE must be scaled to
                // [0, 2*pi). Using u2 as the angle directly (a bug) made cos/sin always non-negative
                // (first quadrant only), so the initial noise — and therefore the whole trajectory
                // and the decoded image — was all-positive and gray.
                let u1 = rand::Rng::gen::<f32>(&mut rng).max(1e-12);
                let u2 = rand::Rng::gen::<f32>(&mut rng);
                let r = (-2.0 * u1.ln()).sqrt();
                let theta = 2.0 * std::f32::consts::PI * u2;
                *v = r * theta.cos() * sched.sigma_max;
                spare = r * theta.sin() * sched.sigma_max;
                have_spare = true;
            } else {
                *v = spare;
                have_spare = false;
            }
        }
        if let Ok(p) = std::env::var("SDRSC_DUMP_INIT_LATENT") {
            let bytes: Vec<u8> = latents.iter().flat_map(|v| v.to_le_bytes()).collect();
            let _ = std::fs::write(p.clone(), bytes);
            eprintln!("sdrsc: dumped init latent ({}) to {}", latents.len(), p);
        }
        let mut x = Act::from(&[1, 4, h / 8, w / 8], latents);

        // ---- conditioning ----
        let cond: Option<Embeddings> = ctx.cond().cloned();
        let uncond: Option<Embeddings> = ctx.uncond().cloned();
        let cfg = opt.cfg_scale;
        let use_cfg = cfg > 1.0 && cond.is_some();

        let pb = ProgressBar::new(opt.steps as u64);
        pb.set_style(ProgressStyle::default_bar()
            .template("{msg} {bar:40.cyan/blue} {pos}/{len} {eta}")
            .unwrap_or_else(|_| ProgressStyle::default_bar()));
        pb.set_message("denoise");

        // denoise loop: eps-prediction Euler (eta = 0), matching the reference
        // `sample_euler_ancestral`: x0 = x - sigma*eps; x_next = r*x + (1-r)*x0, r = sigma_to/sigma.
        let steps = sched.sigmas.len().saturating_sub(1);
        for i in 0..steps {
            // Stop button: abort mid-image; the partially decoded output is never written.
            if self.abort.load(std::sync::atomic::Ordering::Relaxed) {
                anyhow::bail!("generation aborted by user");
            }
            let sigma = sched.sigmas[i];
            let sigma_to = sched.sigmas[i + 1];
            // the UNet's time embedding is fed the integer timestep (0..=999), as in the
            // reference (get_timestep_from_sigma -> model(x, t)).
            let t_emb_val = sched.timesteps[i] as f32;
            let mut eps = Act::zeros(&x.dims);
            if std::env::var_os("SDRSC_DEBUG").is_some() {
            }
            let ctx_act = match &cond {
                Some(e) => Act::from(&[1, e.seq, e.dim], e.data.clone()),
                None => Act::from(&[1, 1, 1], vec![0.0f32; 1]),
            };
            // CompVis eps denoiser (denoiser.hpp get_scalings): the UNet receives the INPUT scaled by
            // c_in = 1/sqrt(sigma^2 + sigma_data^2) (dit.cpp `scaled = x * scaling[2]`), with
            // sigma_data = 1.0 for SD1/SD2. The output scaling (x0 = x*c_skip + raw*c_out = x - sigma*raw)
            // is applied below using the ORIGINAL x.
            let c_in = 1.0f32 / ((sigma * sigma + 1.0f32).sqrt());
            let x_in = Act::from(&x.dims, x.data.par_iter().map(|v| v * c_in).collect());
            let t_fwd = std::time::Instant::now();
            self.unet.forward_y(eng, &x_in, t_emb_val, &ctx_act, ctx.sdxl_y(), &mut eps);
            if i == 0 {
                if let Ok(p) = std::env::var("SDRSC_DUMP_EPS0") {
                    let bytes: Vec<u8> = eps.data.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let _ = std::fs::write(p.clone(), bytes);
                }
                if let Ok(p) = std::env::var("SDRSC_DUMP_XIN0") {
                    let bytes: Vec<u8> = x_in.data.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let _ = std::fs::write(p.clone(), bytes);
                }
            }
            if std::env::var_os("SDRSC_DEBUG").is_some() {
                eprintln!("sdrsc: unet forward step {i}: {:?}", t_fwd.elapsed());
            }

            // CFG: eps = eps_uncond + cfg * (eps_cond - eps_uncond). use_cfg already requires
            // cond.is_some(); guard uncond too (it may be absent even when cfg > 1).
            if use_cfg {
                if let Some(u) = uncond.as_ref() {
                    let mut eps_u = Act::zeros(&x.dims);
                    let uncond_act = Act::from(&[1, u.seq, u.dim], u.data.clone());
                    self.unet.forward_y(eng, &x_in, t_emb_val, &uncond_act, ctx.sdxl_y(), &mut eps_u);
                    eps.data.par_iter_mut().zip(eps_u.data.par_iter()).for_each(|(e, ee)| {
                        *e = *ee + cfg * (*e - *ee);
                    });
                }
            }

            if std::env::var_os("SDRSC_DEBUG").is_some() {
                let s = |v: &[f32]| -> (f32, f32) {
                    let n = v.len(); let s: f32 = v.iter().map(|x| x * x).sum();
                    let mx = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    ((s / n as f32).sqrt(), mx)
                };
                let (xr, xmx) = s(&x.data);
                let (er, emx) = s(&eps.data);
                let cr = match &cond { Some(e) => s(&e.data), _ => (0.0, 0.0) };
                // correlation between eps and x/sigma: a correct eps model predicts eps ≈ x/sigma,
                // so corr(eps, x) ≈ 1. ~0 means the UNet is not denoising (broken forward).
                let dot: f32 = x.data.iter().zip(eps.data.iter()).map(|(a, b)| (*a * *b) as f32).sum();
                let nx: f32 = x.data.iter().map(|a| (*a * *a) as f32).sum::<f32>().sqrt();
                let ne: f32 = eps.data.iter().map(|a| (*a * *a) as f32).sum::<f32>().sqrt();
                let corr = if nx > 0.0 && ne > 0.0 { dot / (nx * ne) } else { 0.0 };
                eprintln!("sdrsc: step {i} t={} sigma={:.4}: x rms={:.4} max={:.4} | eps rms={:.4} max={:.4} | ctx rms={:.4} | corr(x,eps)={:.4}",
                    t_emb_val, sigma, xr, xmx, er, emx, cr.0, corr);
            }

            // Euler step (eta = 0): x0 = x - sigma*eps; x_next = r*x + (1-r)*x0
            let r = sigma_to / sigma.max(1e-9);
            x.data.par_iter_mut().zip(eps.data.par_iter()).for_each(|(xi, &ei)| {
                let x0 = *xi - sigma * ei;
                *xi = r * *xi + (1.0 - r) * x0;
            });
            pb.set_position((i + 1) as u64);
        }
        pb.finish_and_clear();
        if std::env::var_os("SDRSC_DEBUG").is_some() {
            let n = x.data.len(); let s: f32 = x.data.iter().map(|v| v * v).sum();
            eprintln!("sdrsc: final latent rms={:.4}", (s / n as f32).sqrt());
        }

        // --save-latents (Args) and SDRSC_DUMP_LATENT (env) both keep the final sampled latents
        // as raw f32 LE (the GGUF-less debug dump); the CLI flag was parsed but never wired up.
        let latent_path = self
            .latents_path
            .as_ref()
            .map(|p| p.clone())
            .or_else(|| std::env::var("SDRSC_DUMP_LATENT").ok().map(std::path::PathBuf::from));
        if let Some(p) = latent_path {
            let bytes: Vec<u8> = x.data.iter().flat_map(|v| v.to_le_bytes()).collect();
            let _ = std::fs::write(&p, bytes);
            eprintln!("sdrsc: dumped final latent ({} floats) to {}", x.data.len(), p.display());
        }

        // ---- VAE decode (SD VAE: z / scaling_factor; the decoder's tanh output in [-1,1]) ----
        let scaling = 0.18215f32;
        let mut rgb = Act::zeros(&[1, 3, h, w]);
        self.vae.decode(eng, &x, scaling, &mut rgb);

        // clamp + to u8
        let mut data = vec![0u8; 3 * h * w];
        for i in 0..data.len() {
            data[i] = (rgb.data[i].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        Ok(RgbImage { w: w as u32, h: h as u32, data })
    }
}