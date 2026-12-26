//! The generation driver: load model parts, run the denoise loop, decode the VAE.

use rayon::prelude::*;
use crate::args::Args;
use crate::model_io::ModelFile;
use crate::model_io::RunContext;
use crate::ops::Act;
use crate::scheduler;
use crate::tensor::{Embeddings, RgbImage};
use crate::text_encoder::TextEncoder;
use crate::unet::Unet;
use crate::vae::VaeDecoder;
use anyhow::{Result, ensure};
use indicatif::{ProgressBar, ProgressStyle};

pub struct Generator {
    unet: Unet,
    vae: VaeDecoder,
}

impl Generator {
    pub fn new(file: &crate::model_io::ModelFile, ctx: &RunContext) -> Result<Self> {
        let unet = Unet::load(file, ctx)?;
        let vae = VaeDecoder::load(file)?;
        Ok(Generator { unet, vae })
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

        // ---- initial latents: Gaussian noise (B=1, 4, h/8, w/8) ----
        let mut rng = if opt.seed == 0 {
            rand::rngs::StdRng::from_entropy()
        } else {
            rand::rngs::StdRng::seed_from_u64(opt.seed)
        };
        use rand::{Rng, SeedableRng};
        let lz = (w / 8) * (h / 8);
        let mut latents = vec![0.0f32; 4 * lz];
        for v in latents.iter_mut() {
            *v = rand::Rng::gen::<f32>(&mut rng) * 2.0 - 1.0;
        }
        let mut x = Act::from(&[1, 4, h / 8, w / 8], latents);

        // ---- conditioning ----
        let cond: Option<Embeddings> = ctx.cond().cloned();
        let uncond: Option<Embeddings> = ctx.uncond().cloned();
        let cfg = opt.cfg_scale;
        let use_cfg = cfg > 1.0 && cond.is_some();

        // ---- schedule ----
        let sched = scheduler::make_schedule(&opt.schedule, 0.02, opt.steps as usize);
        let pb = ProgressBar::new(opt.steps as u64);
        pb.set_style(ProgressStyle::default_bar()
            .template("{msg} {bar:40.cyan/blue} {pos}/{len} {eta}")
            .unwrap_or_else(|_| ProgressStyle::default_bar()));
        pb.set_message("denoise");

        // denoise loop (DDIM/Euler deterministic path)
        let steps = sched.sigmas.len().saturating_sub(1);
        for i in 0..steps {
            let sigma = sched.sigmas[i];
            let abar_t = 1.0 / (1.0 + sigma * sigma);
            let next_sigma = sched.sigmas[i + 1];
            let abar_next = 1.0 / (1.0 + next_sigma * next_sigma);

            // model call: eps = unet(x, t, ctx)
            let t_emb_val = abar_t; // the unet's time embedding takes the scalar t; we pass abar as t
            let mut eps = Act::zeros(&x.dims);
            if std::env::var_os("SDRSC_DEBUG").is_some() {
            }
            let ctx_act = match &cond {
                Some(e) => Act::from(&[1, e.seq, e.dim], e.data.clone()),
                None => Act::from(&[1, 1, 1], vec![0.0f32; 1]),
            };
            let t_fwd = std::time::Instant::now();
            self.unet.forward(eng, &x, t_emb_val, &ctx_act, &mut eps);
            if std::env::var_os("SDRSC_DEBUG").is_some() {
                eprintln!("sdrsc: unet forward step {i}: {:?}", t_fwd.elapsed());
            }

            // CFG: eps = eps_uncond + cfg * (eps_cond - eps_uncond). use_cfg already requires
            // cond.is_some(); guard uncond too (it may be absent even when cfg > 1).
            if use_cfg {
                if let Some(u) = uncond.as_ref() {
                    let mut eps_u = Act::zeros(&x.dims);
                    let uncond_act = Act::from(&[1, u.seq, u.dim], u.data.clone());
                    self.unet.forward(eng, &x, t_emb_val, &uncond_act, &mut eps_u);
                    eps.data.par_iter_mut().zip(eps_u.data.par_iter()).for_each(|(e, ee)| {
                        *e = *ee + cfg * (*e - *ee);
                    });
                }
            }

            // DDIM update: x0 = (x - sqrt(1-abar) eps)/sqrt(abar); x_next = sqrt(abar_next) x0
            let st = (1.0 - abar_t).sqrt();
            let sp = (1.0 - abar_next).sqrt();
            let at = abar_t.sqrt();
            x.data.par_iter_mut().zip(eps.data.par_iter()).for_each(|(xi, &ei)| {
                let x0 = (*xi - st * ei) / at;
                *xi = sp * x0;
            });
            pb.set_position((i + 1) as u64);
        }
        pb.finish_and_clear();

        // ---- VAE decode ----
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