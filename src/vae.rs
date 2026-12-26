//! SD VAE decoder (`first_stage_model.decoder.*`): conv_in -> mid (Resnet + attn) -> up levels
//! (Resnet x3 + optional upsample conv) -> norm_out -> GN -> SiLU -> conv_out -> RGB.
//!
//! The decoder consumes 4-channel latents (B, 4, H/8, W/8) and produces (B, 3, H, W) in [0, 1].

use crate::model_io::ModelFile;
use crate::model_io::to_f32;
use crate::ops::{Act, Engine};
use crate::unet::Conv2d;
use anyhow::{Result, ensure};
use rayon::prelude::*;

fn group_norm(x: &mut Act, w: &[f32], b: &[f32], groups: usize, eps: f32) {
    let (rows, c) = (x.dims[0], x.dims[1]);
    let hw = x.dims[2] * x.dims[3];
    let cg = c / groups;
    let mut stats = vec![(0.0f32, 0.0f32); rows * groups];
    stats.par_iter_mut().enumerate().for_each(|(i, st)| {
        let r = i / groups;
        let g = i % groups;
        let mut s = 0.0f32;
        let mut s2 = 0.0f32;
        for cc in 0..cg {
            for p in 0..hw {
                let v = x.data[(r * c + g * cg + cc) * hw + p];
                s += v;
                s2 += v * v;
            }
        }
        let n = (cg * hw) as f32;
        st.0 = s / n;
        st.1 = (s2 / n - st.0 * st.0).max(0.0).sqrt();
    });
    x.data.par_chunks_mut(c * hw).enumerate().for_each(|(r, plane)| {
        for g in 0..groups {
            let (mean, std) = stats[r * groups + g];
            for cc in 0..cg {
                let ch = g * cg + cc;
                let sc = w.get(ch).copied().unwrap_or(1.0) / (std + eps);
                let bc = b.get(ch).copied().unwrap_or(0.0);
                for p in 0..hw {
                    let i = ch * hw + p;
                    plane[i] = (plane[i] - mean) * sc + bc;
                }
            }
        }
        let _ = c;
    });
}

fn silu_inplace(x: &mut Act) {
    // SiLU(x) = x / (1 + e^{-x}). (Was e^{+x} — a flipped-SiLU bug.)
    x.data.par_iter_mut().for_each(|v| {
        *v = *v / (1.0 + (-*v).exp());
    });
}

/// One VAE Resnet block: GN -> SiLU -> conv -> GN -> SiLU -> conv -> (+nin_shortcut(x)).
struct Resnet {
    gn1: (Vec<f32>, Vec<f32>),
    conv1: Conv2d,
    gn2: (Vec<f32>, Vec<f32>),
    conv2: Conv2d,
    shortcut: Option<Conv2d>,
}

impl Resnet {
    fn load(file: &crate::model_io::ModelFile, base: &str) -> Result<Self> {
        Ok(Resnet {
            gn1: np(file, base, "norm1")?,
            conv1: Conv2d::from_gguf(file, &format!("{base}.conv1"), 1)?,
            gn2: np(file, base, "norm2")?,
            conv2: Conv2d::from_gguf(file, &format!("{base}.conv2"), 1)?,
            shortcut: if file.has(&format!("{base}.nin_shortcut.weight")) {
                Some(Conv2d::from_gguf(file, &format!("{base}.nin_shortcut"), 1)?)
            } else {
                None
            },
        })
    }
    fn forward(&self, eng: &dyn Engine, x: &Act, out: &mut Act) {
        let mut h = x.clone();
        group_norm(&mut h, &self.gn1.0, &self.gn1.1, 32, 1e-6);
        silu_inplace(&mut h);
        // conv1: in = x channels, out = conv1.out_c
        let mut c1 = Act::zeros(&[h.dims[0], self.conv1.out_c, h.dims[2], h.dims[3]]);
        self.conv1.forward(eng, &h, &mut c1);
        h = c1;
        group_norm(&mut h, &self.gn2.0, &self.gn2.1, 32, 1e-6);
        silu_inplace(&mut h);
        // conv2: in = conv1.out_c, out = conv2.out_c
        let mut c2 = Act::zeros(&[h.dims[0], self.conv2.out_c, h.dims[2], h.dims[3]]);
        self.conv2.forward(eng, &h, &mut c2);
        std::mem::swap(&mut c2, out);
        if let Some(sc) = &self.shortcut {
            let mut s = Act::zeros(&out.dims);
            sc.forward(eng, x, &mut s);
            out.data.par_iter_mut().zip(s.data.par_iter()).for_each(|(o, sv)| *o += *sv);
        } else {
            out.data.par_iter_mut().zip(x.data.par_iter()).for_each(|(o, xv)| *o += *xv);
        }
    }
}

fn np(file: &crate::model_io::ModelFile, base: &str, norm: &str) -> Result<(Vec<f32>, Vec<f32>)> {
    Ok((
        to_f32(&file.require(&format!("{base}.{norm}.weight"))?)?,
        to_f32(&file.require(&format!("{base}.{norm}.bias"))?)?,
    ))
}

/// VAE mid attention: q/k/v 1x1 convs + softmax attention + proj_out.
struct Attn1 {
    q: Conv2d,
    k: Conv2d,
    v: Conv2d,
    norm: (Vec<f32>, Vec<f32>),
    proj: Conv2d,
}

impl Attn1 {
    fn load(file: &crate::model_io::ModelFile, base: &str) -> Result<Self> {
        Ok(Attn1 {
            q: Conv2d::from_gguf(file, &format!("{base}.q"), 1)?,
            k: Conv2d::from_gguf(file, &format!("{base}.k"), 1)?,
            v: Conv2d::from_gguf(file, &format!("{base}.v"), 1)?,
            norm: np(file, base, "norm")?,
            proj: Conv2d::from_gguf(file, &format!("{base}.proj_out"), 1)?,
        })
    }
    fn forward(&self, eng: &dyn Engine, x: &Act, out: &mut Act) {
        let (b, c, h, w) = (x.dims[0], x.dims[1], x.dims[2], x.dims[3]);
        let n = h * w;
        let mut xn = x.clone();
        group_norm(&mut xn, &self.norm.0, &self.norm.1, 32, 1e-6);
        // The 1x1 convs write NCHW (b, c, h, w); flat data = [b][c][h*w] (channel outer).
        let mut q = Act::zeros(&[b, c, h, w]);
        let mut k = Act::zeros(&[b, c, h, w]);
        let mut v = Act::zeros(&[b, c, h, w]);
        self.q.forward(eng, &xn, &mut q);
        self.k.forward(eng, &xn, &mut k);
        self.v.forward(eng, &xn, &mut v);
        // The reference (auto_encoder_kl.hpp AttnBlock) reshapes q/k/v to [c, h*w, n] and runs
        // attention with 1 head: SEQUENCE = h*w spatial positions, FEATURE = c channels, so each
        // spatial position is a token with a c-dim vector and the attention mixes the spatial
        // positions. sdrsc's eng.attention reads (b, nq=seq, nhq=1, hd=feature) with the data
        // laid out [seq][feature], so it wants [h*w][c] (spatial outer). The conv output is
        // [c][h*w] (channel outer) -> transpose each to [h*w][c] first, run attention, transpose
        // the output back to NCHW [c][h*w] for the 1x1 proj conv.
        // (The old code declared q4 as [b, 1, n, c] = (nq=1, nhq=n), i.e. it treated the n spatial
        // positions as n heads with a single query token — a near-identity attention that collapsed
        // the mid-block and turned the decoded image into gray noise.)
        let trans = |src: &Act| -> Vec<f32> {
            let mut dst = vec![0.0f32; b * n * c];
            dst.par_chunks_mut(n * c)
                .enumerate()
                .for_each(|(bi, plane)| {
                    for sp in 0..n {
                        for ch in 0..c {
                            plane[sp * c + ch] = src.data[(bi * c + ch) * n + sp];
                        }
                    }
                });
            dst
        };
        let mut q4 = Act::from(&[b, n, 1, c], trans(&q));
        let mut k4 = Act::from(&[b, n, 1, c], trans(&k));
        let mut v4 = Act::from(&[b, n, 1, c], trans(&v));
        let mut o4 = Act::zeros(&[b, n, 1, c]);
        eng.attention(&q4, &k4, &v4, &mut o4);
        // o4 = [seq][feature] = [h*w][c]; transpose back to [c][h*w] NCHW.
        let mut o_nchw = Act::zeros(&[b, c, h, w]);
        o_nchw.data.par_chunks_mut(n * c)
            .enumerate()
            .for_each(|(bi, plane)| {
                for sp in 0..n {
                    for ch in 0..c {
                        plane[ch * n + sp] = o4.data[bi * n * c + sp * c + ch];
                    }
                }
            });
        self.proj.forward(eng, &o_nchw, out);
        out.data.par_iter_mut().zip(x.data.par_iter()).for_each(|(o, xv)| *o += *xv);
    }
}

pub struct VaeDecoder {
    conv_in: Conv2d,
    /// The reference (auto_encoder_kl.hpp decoder) runs `mid.block_1 -> mid.attn_1 -> mid.block_2`,
    /// i.e. one resnet on EACH side of the mid attention. The gguf names them 1-indexed (`block_1`,
    /// `block_2`) — the old loader probed `block_0` first, found nothing, and silently skipped BOTH
    /// mid resnets (the trace showed conv_in going straight into mid_attn).
    mid_pre: Option<Resnet>,
    mid_post: Option<Resnet>,
    mid_attn: Option<Attn1>,
    /// up levels: each is (Resnet x3, optional upsample conv)
    up_levels: Vec<(Vec<Resnet>, Option<Conv2d>)>,
    norm_out: (Vec<f32>, Vec<f32>),
    conv_out: Conv2d,
}

impl VaeDecoder {
    pub fn load(file: &crate::model_io::ModelFile) -> Result<Self> {
        ensure!(file.has("first_stage_model.decoder.conv_in.weight"), "no VAE decoder in the model");
        let conv_in = Conv2d::from_gguf(file, "first_stage_model.decoder.conv_in", 1)?;
        // The reference runs mid.block_1 -> mid.attn_1 -> mid.block_2 (one resnet on each side of
        // the attention). Some VAEs (e.g. SDXL) also add a third resnet after attention; probe the
        // common 1-indexed names and keep them in order.
        let mid_pre = file
            .has("first_stage_model.decoder.mid.block_1.conv1.weight")
            .then(|| Resnet::load(file, "first_stage_model.decoder.mid.block_1"))
            .transpose()?;
        let mid_attn = if file.has("first_stage_model.decoder.mid.attn_1.q.weight") {
            Some(Attn1::load(file, "first_stage_model.decoder.mid.attn_1")?)
        } else {
            None
        };
        let mid_post = file
            .has("first_stage_model.decoder.mid.block_2.conv1.weight")
            .then(|| Resnet::load(file, "first_stage_model.decoder.mid.block_2"))
            .transpose()?;
        // up levels
        let mut up_levels = Vec::new();
        let mut u = 0;
        while file.has(&format!("first_stage_model.decoder.up.{u}.block.0.conv1.weight")) {
            let mut resnets = Vec::new();
            for j in 0..3 {
                if file.has(&format!("first_stage_model.decoder.up.{u}.block.{j}.conv1.weight")) {
                    resnets.push(Resnet::load(file, &format!("first_stage_model.decoder.up.{u}.block.{j}"))?);
                }
            }
            let upsample = if file.has(&format!("first_stage_model.decoder.up.{u}.upsample.conv.weight")) {
                Some(Conv2d::from_gguf(file, &format!("first_stage_model.decoder.up.{u}.upsample.conv"), 1)?)
            } else {
                None
            };
            up_levels.push((resnets, upsample));
            u += 1;
        }
        ensure!(!up_levels.is_empty(), "no VAE up levels");
        let norm_out = (to_f32(&file.require("first_stage_model.decoder.norm_out.weight")?)?, to_f32(&file.require("first_stage_model.decoder.norm_out.bias")?)?);
        let conv_out = Conv2d::from_gguf(file, "first_stage_model.decoder.conv_out", 1)?;
        Ok(VaeDecoder { conv_in, mid_pre, mid_post, mid_attn, up_levels, norm_out, conv_out })
    }

    /// Decode (B, 4, h, w) latents -> (B, 3, h*8, w*8) RGB in [0, 1].
    pub fn decode(&self, eng: &dyn Engine, latents: &Act, scaling: f32, out: &mut Act) {
        // SD VAE latents are scaled by `scaling_factor` (0.18215); stable-diffusion.cpp decodes with
        // `scale_by_factor` then `shift` by 0.5 (see vae decode path). We apply the inverse here.
        // The reference (vae.hpp / auto_encoder_kl.hpp) decodes `z / scale_factor` with no
        // shift (scale_factor = 0.18215, shift = 0 for SD 1.5/2.x).
        let mut x = Act::zeros(&latents.dims);
        x.data
            .par_iter_mut()
            .zip(latents.data.par_iter())
            .for_each(|(o, &v)| *o = v / scaling);
        let dbg = std::env::var_os("SDRSC_VAE").is_some();
        let rms = |a: &Act| (a.data.iter().map(|v| v * v).sum::<f32>() / a.data.len().max(1) as f32).sqrt();
        // conv_in
        let mut h = Act::zeros(&[latents.dims[0], self.conv_in.out_c, latents.dims[2], latents.dims[3]]);
        self.conv_in.forward(eng, &x, &mut h);
        if dbg { eprintln!("sdrsc VAE conv_in out dims={:?} rms={:.4}", h.dims, rms(&h)); }
        // mid: the reference runs block_1 -> attn_1 -> block_2.
        if let Some(r) = &self.mid_pre {
            let mut m = Act::zeros(&h.dims);
            r.forward(eng, &h, &mut m);
            h = m;
            if dbg { eprintln!("sdrsc VAE mid.block_1 dims={:?} rms={:.4}", h.dims, rms(&h)); }
        }
        if let Some(a) = &self.mid_attn {
            let mut m = Act::zeros(&h.dims);
            a.forward(eng, &h, &mut m);
            h = m;
            if dbg { eprintln!("sdrsc VAE mid.attn_1 dims={:?} rms={:.4}", h.dims, rms(&h)); }
        }
        if let Some(r) = &self.mid_post {
            let mut m = Act::zeros(&h.dims);
            r.forward(eng, &h, &mut m);
            h = m;
            if dbg { eprintln!("sdrsc VAE mid.block_2 dims={:?} rms={:.4}", h.dims, rms(&h)); }
        }
        // up levels: the reference iterates i from num_resolutions-1 downto 0 (up.3 .. up.0); the
        // channel plan threads block_in through the chain (512 -> 512 -> 512 -> 256 -> 128), so the
        // order matters — up.0 (the 256->128 level) runs LAST.
        for (li, (resnets, upsample)) in self.up_levels.iter().enumerate().rev() {
            for r in resnets.iter() {
                // The VAE resnets keep the input channel count except for the nin_shortcut ones;
                // allocate the output with the conv's own out_c (the resnet's residual adds x, whose
                // channel count must match the conv input — assert inside Resnet::forward covers it).
                let mut m = Act::zeros(&[h.dims[0], r.conv2.out_c, h.dims[2], h.dims[3]]);
                r.forward(eng, &h, &mut m);
                h = m;
            }
            if dbg { eprintln!("sdrsc VAE up.{} resnets out dims={:?} rms={:.4} has_upsample={}", li, h.dims, rms(&h), upsample.is_some()); }
            if let Some(u) = upsample {
                // nearest 2x upsample then conv
                let (b, c, hh, ww) = (h.dims[0], h.dims[1], h.dims[2], h.dims[3]);
                let mut up = Act::zeros(&[b, c, hh * 2, ww * 2]);
                up.data
                    .par_chunks_mut(c * hh * 2 * ww * 2)
                    .enumerate()
                    .for_each(|(bi, plane)| {
                        for ch in 0..c {
                            for oy in 0..hh * 2 {
                                for ox in 0..ww * 2 {
                                    plane[ch * hh * 2 * ww * 2 + oy * ww * 2 + ox] =
                                        h.data[(bi * c + ch) * hh * ww + (oy / 2) * ww + ox / 2];
                                }
                            }
                        }
                    });
                let mut m = Act::zeros(&[b, u.out_c, hh * 2, ww * 2]);
                u.forward(eng, &up, &mut m);
                h = m;
            }
        }
        // norm_out -> GN -> SiLU -> conv_out
        let mut o = h;
        group_norm(&mut o, &self.norm_out.0, &self.norm_out.1, 32, 1e-6);
        silu_inplace(&mut o);
        let mut co = Act::zeros(&[o.dims[0], self.conv_out.out_c, o.dims[2], o.dims[3]]);
        self.conv_out.forward(eng, &o, &mut co);
        std::mem::swap(&mut co, out);
        // SD VAE decoder output is tanh-range [-1, 1]; the reference maps it to [0, 1] with
        // (v + 1) * 0.5 + clamp (vae.hpp scale_tensor_to_0_1).
        out.data.par_iter_mut().for_each(|v| *v = ((*v + 1.0) * 0.5).clamp(0.0, 1.0));
    }
}