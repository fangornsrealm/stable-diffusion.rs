//! SD1.x/SD2.x UNet denoiser — flat `input_blocks`/`output_blocks` layout, exactly the structure
//! stable-diffusion.cpp's `UNet_model` walks (see its `src/model/diffusion/unet.hpp`):
//!
//!   time_embed.0/2            sinusoidal t -> 1280 emb
//!   input_blocks.{i}.0        ResBlock (in_layers.0 GN, in_layers.2 conv, emb_layers.1, out_layers.0/3, skip_connection)
//!   input_blocks.{i}.1        SpatialTransformer (norm, proj_in, transformer_blocks.0.{attn1,attn2,ff}, proj_out)
//!   input_blocks.{i}.0        DownSample conv (stride 2) at level boundaries
//!   middle_block.0/1/2        ResBlock, SpatialTransformer, ResBlock
//!   output_blocks.{i}.0/1/2   ResBlock, SpatialTransformer, UpSample (nearest + conv)
//!   out.0 (GN) / out.2 (conv)
//!
//! Conv weights are HF-style (kh, kw, in_c, out_c); the loader collapses trailing dims, so a conv weight
//! arrives as (kh*kw*in_c, out_c) row-major — we transpose to (out_c, in_c*k*k) for the GEMM.

use crate::model_io::ModelFile;
use crate::model_io::{RunContext, load_weight, to_f32};
use crate::ops::{Act, Engine, Weight};
use anyhow::{Result, bail, ensure};
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};

// Count of resblock-stage dumps performed (for debug: dump exactly b1's 6 stages, then stop).
static RB_DUMP_COUNT: AtomicUsize = AtomicUsize::new(0);

/// 2D conv as im2col + `Engine::gemm`. Weight (out_c, in_c*k*k) row-major; same-padding, stride 1 or 2.
#[derive(Clone)]
pub struct Conv2d {
    pub w: Weight,
    pub b: Vec<f32>,
    pub in_c: usize,
    pub out_c: usize,
    pub k: usize,
    pub stride: usize,
}

impl Conv2d {
    /// Build from GGUF tensors named `{base}.weight` (kh, kw, in_c, out_c) and `{base}.bias` (out_c).
    pub fn from_gguf(file: &crate::model_io::ModelFile, base: &str, stride: usize) -> Result<Self> {
        let wt = file.require(&format!("{base}.weight"))?;
        let dims = &wt.info.dims;
        // The two formats store conv weights in opposite orders: the GGUF (kh, kw, in_c, out_c) —
        // transposed relative to torch — and safetensors the torch layout (out_c, in_c, kh, kw).
        // The engine wants (out_c, in_c*k*k) row-major; the GGUF layout gets the element
        // permutation below, the torch layout is already (out_c, in_c*k*k) row-major.
        //
        // Some tensors are 2D: diffusers/SDXL store the attention `proj_in`/`proj_out` as
        // `Linear` (in_c, out_c), not Conv2d. Those are 1x1-kernel convs.
        let (kh, kw, in_c, out_c, gguf) = match dims.len() {
            2 => {
                // torch Linear layout: (out_c, in_c)
                let (out_c, in_c) = (dims[0] as usize, dims[1] as usize);
                (1, 1, in_c, out_c, false)
            }
            4 => {
                let gguf = matches!(file, crate::model_io::ModelFile::Gguf(_));
                if gguf {
                    (dims[0] as usize, dims[1] as usize, dims[2] as usize, dims[3] as usize, true)
                } else {
                    (dims[2] as usize, dims[3] as usize, dims[1] as usize, dims[0] as usize, false)
                }
            }
            _ => bail!("conv {base}: expected 2 or 4 dims, got {dims:?}"),
        };
        ensure!(kh == kw, "conv {base}: non-square kernel");
        let data = to_f32(&wt)?;
        let k2 = kh * kw;
        let w = if gguf {
            // GGML stores the conv kernel as [KW, KH, IC, OC] (KW fastest):
            //   flat(kx, ky, ic, oc) = kx + ky*KW + ic*KW*KH + oc*KW*KH*IC
            // (confirmed against ggml-cpu `ggml_compute_forward_conv_2d_impl` and the dw path).
            // sdrsc's im2col fills each row as (ic, ky, kx) -> we want W[oc, ic, ky, kx] with that
            // same (ic, ky, kx) inner order, i.e. w[oc*in_c*k2 + ic*k2 + ky*kh + kx].
            let mut w = vec![0.0f32; out_c * in_c * k2];
            for oc in 0..out_c {
                for ic in 0..in_c {
                    for kx in 0..kw {
                        for ky in 0..kh {
                            w[oc * in_c * k2 + ic * k2 + ky * kh + kx] =
                                data[kx + ky * kw + ic * k2 + oc * in_c * k2];
                        }
                    }
                }
            }
            w
        } else {
            data
        };
        let b = if file.has(&format!("{base}.bias")) {
            to_f32(&file.require(&format!("{base}.bias"))?)?
        } else {
            vec![0.0; out_c]
        };
        Ok(Conv2d { w: Weight { rows: out_c, cols: in_c * k2, data: w, id: crate::model_io::next_weight_id() }, b, in_c, out_c, k: kh, stride })
    }

    /// Forward: x (B, in_c, H, W) -> out (B, out_c, H', W'). Bias folded host-side.
    pub fn forward(&self, eng: &dyn Engine, x: &Act, out: &mut Act) {
        let (b, h, w) = (x.dims[0], x.dims[2], x.dims[3]);
        let _ = (x.dims[1], self.in_c); // conv in-channel check is informational for the quantized path
        let (k, s) = (self.k, self.stride);
        let p = k / 2;
        // guard against a stride-2 conv on a 1x1 input producing 0 rows (par_chunks panics on 0)
        let oh = if s == 1 { h } else { (h / s).max(1) };
        let ow = if s == 1 { w } else { (w / s).max(1) };
        let rows = b * oh * ow;
        let cols = self.in_c * k * k;
        if std::env::var_os("SDRSC_DEBUG").is_some() {
            eprintln!("sdrsc: conv {}x{}x{}x{} stride={} in_c={} out_c={} k={}", b, h, w, x.dims[1], self.stride, self.in_c, self.out_c, k);
            eprintln!("sdrsc:   w.data rms={:.5} len={} rows={} cols={}", (self.w.data.iter().map(|v| v*v).sum::<f32>() / self.w.data.len() as f32).sqrt(), self.w.data.len(), self.w.rows, self.w.cols);
            // per-output-channel weight row rms (first few)
            let nrows = self.w.data.len() / cols.max(1);
            let mut row_rms = Vec::with_capacity(nrows.min(3));
            for r in 0..nrows.min(3) {
                let start = r * cols;
                let end = (r + 1) * cols;
                let row = &self.w.data[start..end.min(self.w.data.len())];
                row_rms.push((row.iter().map(|v| v * v).sum::<f32>() / row.len().max(1) as f32).sqrt());
            }
            eprintln!("sdrsc:   weight rows={} cols={} first-row rms ~{:?}", nrows, cols, row_rms);
        }
        // im2col: (rows, cols)
        let mut cols_t = Act::zeros(&[rows, cols]);
        cols_t.data
            .par_chunks_mut(cols)
            .enumerate()
            .for_each(|(row, cr)| {
                let bi = row / (oh * ow);
                let rem = row % (oh * ow);
                let oy = rem / ow;
                let ox = rem % ow;
                for c in 0..self.in_c {
                    for ky in 0..k {
                        for kx in 0..k {
                            let iy = oy as i64 * s as i64 + ky as i64 - p as i64;
                            let ix = ox as i64 * s as i64 + kx as i64 - p as i64;
                            let v = if iy >= 0 && iy < h as i64 && ix >= 0 && ix < w as i64 {
                                let idx = ((bi * self.in_c + c) * h + iy as usize) * w + ix as usize;
                                if idx < x.data.len() { x.data[idx] } else { 0.0 }
                            } else {
                                0.0
                            };
                            cr[c * k * k + ky * k + kx] = v;
                        }
                    }
                }
            });
        if self.in_c == 4 {
            if let Ok(p) = std::env::var("SDRSC_DUMP_IM2COL") {
            let bytes: Vec<u8> = cols_t.data.iter().flat_map(|v| v.to_le_bytes()).collect();
            let _ = std::fs::write(format!("{}_im2col_{}x{}", p, rows, cols), bytes);
            let wbytes: Vec<u8> = self.w.data.iter().flat_map(|v| v.to_le_bytes()).collect();
            let _ = std::fs::write(format!("{}_w_{}x{}", p, self.out_c, cols), wbytes);
            let bbytes: Vec<u8> = self.b.iter().flat_map(|v| v.to_le_bytes()).collect();
            let _ = std::fs::write(format!("{}_b", p), bbytes);
            eprintln!("sdrsc: dumped im2col {}x{} and w {}x{} to {}", rows, cols, self.out_c, cols, p);
            }
        }
        // gemm + bias through the engine (rows, cols) @ (out_c, cols)^T + bias. The weight is stored
        // (out_c, in_c*k*k) row-major, i.e. exactly the (n, k) layout the engine's gemm wants.
        let w = crate::ops::Weight { rows: self.out_c, cols, data: self.w.data.clone(), id: self.w.id };
        let bias = if self.b.is_empty() {
            None
        } else {
            Some(crate::ops::Act::from(&[1, self.out_c], self.b.clone()))
        };
        eng.gemm(&cols_t, &w, bias.as_ref(), out);
        // The engine's gemm writes out as [spatial, channel] (row r = b*oh*ow + oy*ow+ox,
        // column j = output channel), i.e. NHWC. But the conv output is consumed as NCHW
        // (b, out_c, oh, ow), the layout every downstream op (GroupNorm, attention, the
        // next conv's im2col) expects. Transpose into NCHW here. This single swap was the
        // root-cause bug: it transposed every conv in the UNet/VAE, scrambling the network.
        let oc = self.out_c;
        let spc = oh * ow;
        let b = x.dims[0];
        let nsp = b * spc;
        let mut t = vec![0.0f32; nsp * oc];
        for sp in 0..nsp {
            let bi = sp / spc;
            let rem = sp % spc;
            let src = sp * oc;
            let dst_base = bi * oc * spc + rem;
            for j in 0..oc {
                t[dst_base + j * spc] = out.data[src + j];
            }
        }
        out.data = t;
        let _ = (oh, ow);
    }
}

/// Group-norm (32 groups) with affine, host-side. eps 1e-6 (GroupNorm32 default).
fn group_norm(x: &mut Act, w: &[f32], b: &[f32], groups: usize, eps: f32) {
    let (rows, c) = (x.dims[0], x.dims[1]);
    let hw = x.dims[2] * x.dims[3];
    let cg = c / groups;
    let mut stats = vec![(0.0f32, 0.0f32); rows * groups];
    stats
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, st)| {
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
    let chunk = (c * hw).max(1);
    x.data.par_chunks_mut(chunk).enumerate().for_each(|(r, plane)| {
        if plane.is_empty() { return; }
        for g in 0..groups {
            let (mean, std) = stats.get(r * groups + g).copied().unwrap_or((0.0, 1.0));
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
    });
}

fn silu_inplace(x: &mut Act) {
    // SiLU(x) = x * sigmoid(x) = x / (1 + e^{-x}).
    // (The old code used e^{+x}, which is a different function and scrambled every
    // resblock/attention/MLP activation — the source of the noise-image bug.)
    x.data.par_iter_mut().for_each(|v| {
        *v = *v / (1.0 + (-*v).exp());
    });
}

/// ResBlock: GN -> SiLU -> conv -> (+emb via emb_layers.1) -> GN -> SiLU -> conv -> (+skip conv).
pub struct ResBlock {
    pub gn1: (Vec<f32>, Vec<f32>),
    pub conv1: Conv2d,
    pub emb: Option<(Weight, Vec<f32>)>,
    pub gn2: (Vec<f32>, Vec<f32>),
    pub conv2: Conv2d,
    pub skip: Option<Conv2d>,
}

impl ResBlock {
    pub fn from_gguf(file: &crate::model_io::ModelFile, base: &str) -> Result<Self> {
        let gn1 = norm_params(file, base, "in_layers.0")?;
        let conv1 = Conv2d::from_gguf(file, &format!("{base}.in_layers.2"), 1)?;
        let emb = if file.has(&format!("{base}.emb_layers.1.weight")) {
            Some((
                load_weight(file, &format!("{base}.emb_layers.1.weight"))?,
                to_f32(&file.require(&format!("{base}.emb_layers.1.bias"))?)?,
            ))
        } else {
            None
        };
        let gn2 = norm_params(file, base, "out_layers.0")?;
        let conv2 = Conv2d::from_gguf(file, &format!("{base}.out_layers.3"), 1)?;
        let skip = if file.has(&format!("{base}.skip_connection.weight")) {
            Some(Conv2d::from_gguf(file, &format!("{base}.skip_connection"), 1)?)
        } else {
            None
        };
        Ok(ResBlock { gn1, conv1, emb, gn2, conv2, skip })
    }

    pub fn forward(&self, eng: &dyn Engine, x: &Act, temb: &[f32], out: &mut Act) {
        let dbg = std::env::var_os("SDRSC_RB").map(|v| v).is_some();
        let rms_of = |a: &Act| (a.data.iter().map(|v| v * v).sum::<f32>() / a.data.len().max(1) as f32).sqrt();
        let dump = |a: &Act, tag: &str| {
            if let Ok(p) = std::env::var("SDRSC_DUMP_RB") {
                // dump exactly b1's six stages (first 320ch/32x32 resblock), then stop
                if a.dims[1] == 320 && a.dims[2] == 32 && a.dims[3] == 32
                    && RB_DUMP_COUNT.fetch_add(1, Ordering::Relaxed) < 6
                {
                    let bytes: Vec<u8> = a.data.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let _ = std::fs::write(format!("{}_{tag}", p), bytes);
                }
            }
        };
        let mut h = x.clone();
        group_norm(&mut h, &self.gn1.0, &self.gn1.1, 32, 1e-6);
        if dbg { eprintln!("sdrsc RB: after GN1 rms={:.5}", rms_of(&h)); }
        dump(&h, "gn1");
        silu_inplace(&mut h);
        if dbg { eprintln!("sdrsc RB: after silu1 rms={:.5}", rms_of(&h)); }
        dump(&h, "silu1");
        let mut c1 = Act::zeros(&[h.dims[0], self.conv1.out_c, h.dims[2], h.dims[3]]);
        self.conv1.forward(eng, &h, &mut c1);
        if dbg { eprintln!("sdrsc RB: after conv1 rms={:.5}", rms_of(&c1)); }
        dump(&c1, "conv1");
        h = c1;
        if let Some((ew, eb)) = &self.emb {
            // emb: (B, C) -> silu -> linear -> add broadcast over spatial
            let b = h.dims[0];
            let c = h.dims[1];
            let hw = h.dims[2] * h.dims[3];
            let emb_w = if b > 0 { temb.len() / b } else { 0 };
            let mut e = Act::from(&[b, emb_w], temb.to_vec());
            silu_inplace(&mut e);
            let mut proj = Act::zeros(&[b, c]);
            eng.gemm(&e, ew, None, &mut proj);
            for bi in 0..b {
                for ch in 0..c {
                    let add = proj.data.get(bi * c + ch).copied().unwrap_or(0.0)
                        + eb.get(ch).copied().unwrap_or(0.0);
                    let base = (bi * c + ch) * hw;
                    for p in 0..hw {
                        let idx = base + p;
                        if idx < h.data.len() {
                            h.data[idx] += add;
                        }
                    }
                }
            }
        }
        group_norm(&mut h, &self.gn2.0, &self.gn2.1, 32, 1e-6);
        dump(&h, "gn2");
        silu_inplace(&mut h);
        dump(&h, "silu2");
        let mut h2 = Act::zeros(&[h.dims[0], self.conv2.out_c, h.dims[2], h.dims[3]]);
        self.conv2.forward(eng, &h, &mut h2);
        dump(&h2, "conv2");
        // residual: out = h2 + x (or skip-conv(x))
        match &self.skip {
            Some(sc) => {
                let mut s = Act::zeros(&h2.dims);
                sc.forward(eng, x, &mut s);
                out.data
                    .par_iter_mut()
                    .zip(h2.data.par_iter())
                    .zip(s.data.par_iter())
                    .for_each(|((o, h), s)| *o = *h + *s);
            }
            None => {
                out.data
                    .par_iter_mut()
                    .zip(h2.data.par_iter())
                    .zip(x.data.par_iter())
                    .for_each(|((o, h), xv)| *o = *h + *xv);
            }
        }
    }
}

fn norm_params(file: &crate::model_io::ModelFile, base: &str, norm: &str) -> Result<(Vec<f32>, Vec<f32>)> {
    let w = to_f32(&file.require(&format!("{base}.{norm}.weight"))?)?;
    let b = to_f32(&file.require(&format!("{base}.{norm}.bias"))?)?;
    Ok((w, b))
}

/// Linear layer as (rows, cols) weight + bias.
pub struct Linear {
    pub w: Weight,
    pub b: Vec<f32>,
}

impl Linear {
    pub fn from_gguf(file: &crate::model_io::ModelFile, base: &str) -> Result<Self> {
        let b = if file.has(&format!("{base}.bias")) {
            to_f32(&file.require(&format!("{base}.bias"))?)?
        } else {
            Vec::new()
        };
        Ok(Linear { w: load_weight(file, &format!("{base}.weight"))?, b })
    }
    /// y (B, out) = x (B, in) @ w^T + b
    pub fn forward(&self, eng: &dyn Engine, x: &Act, out: &mut Act) {
        eng.gemm(x, &self.w, None, out);
        if !self.b.is_empty() {
            for i in 0..out.data.len() {
                out.data[i] += self.b[i % self.b.len()];
            }
        }
    }
}

/// SpatialTransformer: GN -> proj_in (1x1) -> [self-attn, cross-attn, ff] x depth -> proj_out (1x1), residual.
pub struct SpatialTransformer {
    pub gn: (Vec<f32>, Vec<f32>),
    pub proj_in: Conv2d,
    pub blocks: Vec<TransformerBlock>,
    pub proj_out: Conv2d,
}

pub struct TransformerBlock {
    pub norm1: (Vec<f32>, Vec<f32>),
    pub attn1: CrossAttention,
    pub norm2: (Vec<f32>, Vec<f32>),
    pub attn2: CrossAttention,
    pub norm3: (Vec<f32>, Vec<f32>),
    pub ff: FeedForward,
}

pub struct CrossAttention {
    pub to_q: Linear,
    pub to_k: Linear,
    pub to_v: Linear,
    pub to_out: Linear,
    pub n_head: usize,
    pub d_head: usize,
}

pub struct FeedForward {
    pub net0: Linear,
    pub net2: Linear,
}

impl CrossAttention {
    pub fn from_gguf(file: &crate::model_io::ModelFile, base: &str, n_head: usize, d_head: usize) -> Result<Self> {
        Ok(CrossAttention {
            to_q: Linear::from_gguf(file, &format!("{base}.to_q"))?,
            to_k: Linear::from_gguf(file, &format!("{base}.to_k"))?,
            to_v: Linear::from_gguf(file, &format!("{base}.to_v"))?,
            to_out: Linear::from_gguf(file, &format!("{base}.to_out.0"))?,
            n_head,
            d_head,
        })
    }

    /// q from x (B, n, C); k/v from ctx (B, m, ctx_dim). Returns (B, n, C).
    pub fn forward(&self, eng: &dyn Engine, x: &Act, ctx: &Act, out: &mut Act) {
        let (b, n, c) = (x.dims[0], x.dims[1], x.dims[2]);
        let m = ctx.dims[1];
        if std::env::var_os("SDRSC_DEBUG").is_some() {
            eprintln!("sdrsc: cross-attn x {:?} ctx {:?} out.len {} q.w {}x{} k.w {}x{} v.w {}x{} o.w {}x{}", x.dims, ctx.dims, out.data.len(), self.to_q.w.rows, self.to_q.w.cols, self.to_k.w.rows, self.to_k.w.cols, self.to_v.w.rows, self.to_v.w.cols, self.to_out.w.rows, self.to_out.w.cols);
            eprintln!("sdrsc:   x.data.len {} ctx.data.len {} q.w.data.len {} q.w.rows {} q.w.cols {}", x.data.len(), ctx.data.len(), self.to_q.w.data.len(), self.to_q.w.rows, self.to_q.w.cols);
        }
        let (nh, dh) = (self.n_head, self.d_head);
        let inner = nh * dh;
        let mut q = Act::zeros(&[b * n, inner]);
        let mut k = Act::zeros(&[b * m, inner]);
        let mut v = Act::zeros(&[b * m, inner]);
        self.to_q.forward(eng, x, &mut q);
        self.to_k.forward(eng, ctx, &mut k);
        self.to_v.forward(eng, ctx, &mut v);
        // attention: token-major (B, n, nh, dh) — the linear layers output (n, nh*dh) so the
        // flat data is (token, head, dim); engine attention is GQA-capable (heads=nh here).
        let mut q4 = Act::from(&[b, n, nh, dh], q.data.clone());
        let mut k4 = Act::from(&[b, m, nh, dh], k.data.clone());
        let mut v4 = Act::from(&[b, m, nh, dh], v.data.clone());
        let mut o4 = Act::zeros(&[b, n, nh, dh]);
        eng.attention(&q4, &k4, &v4, &mut o4);
        let mut o = Act::from(&[b * n, inner], o4.data.clone());
        self.to_out.forward(eng, &o, out);
    }
}

impl FeedForward {
    pub fn from_gguf(file: &crate::model_io::ModelFile, base: &str) -> Result<Self> {
        Ok(FeedForward {
            net0: Linear::from_gguf(file, &format!("{base}.net.0.proj"))?,
            net2: Linear::from_gguf(file, &format!("{base}.net.2"))?,
        })
    }
    pub fn forward(&self, eng: &dyn Engine, x: &Act, out: &mut Act) {
        let mut mid = Act::zeros(&[x.dims[0] * x.dims[1], self.net0.w.rows]);
        self.net0.forward(eng, x, &mut mid);
        // the reference FeedForward uses GELU after fc1 (ggml_ext_gelu), not SiLU.
        let mut g = Act::zeros(&mid.dims);
        eng.gelu(&mid, &mut g);
        self.net2.forward(eng, &g, out);
    }
}

impl SpatialTransformer {
    pub fn from_gguf(file: &crate::model_io::ModelFile, base: &str, _n_head: usize, _d_head: usize, depth: usize) -> Result<Self> {
        let gn = norm_params(file, base, "norm")?;
        let proj_in = Conv2d::from_gguf(file, &format!("{base}.proj_in"), 1)?;
        let mut blocks = Vec::with_capacity(depth);
        for i in 0..depth {
            let tb = format!("{base}.transformer_blocks.{i}");
            // heads/heads-dim derived from the q_proj weight shape (square dim x dim): n_head = dim/64.
            let qd = file.require(&format!("{tb}.attn1.to_q.weight"))?.info.dims;
            let dim = qd[qd.len() - 1] as usize;
            let nh = if dim % 64 == 0 { dim / 64 } else { 1 };
            let dh = dim / nh;
            blocks.push(TransformerBlock {
                norm1: norm_params(file, &tb, "norm1")?,
                attn1: CrossAttention::from_gguf(file, &format!("{tb}.attn1"), nh, dh)?,
                norm2: norm_params(file, &tb, "norm2")?,
                attn2: CrossAttention::from_gguf(file, &format!("{tb}.attn2"), nh, dh)?,
                norm3: norm_params(file, &tb, "norm3")?,
                ff: FeedForward::from_gguf(file, &format!("{tb}.ff"))?,
            });
        }
        let proj_out = Conv2d::from_gguf(file, &format!("{base}.proj_out"), 1)?;
        Ok(SpatialTransformer { gn, proj_in, blocks, proj_out })
    }

    /// x: (B, C, H, W); ctx: (B, 77, ctx_dim). Returns (B, C, H, W) = x + attn path.
    pub fn forward(&self, eng: &dyn Engine, x: &Act, ctx: &Act, out: &mut Act) {
        let (b, c, h, w) = (x.dims[0], x.dims[1], x.dims[2], x.dims[3]);
        let n = h * w;
        let mut xn = x.clone();
        group_norm(&mut xn, &self.gn.0, &self.gn.1, 32, 1e-6);
        // proj_in 1x1 conv == gemm over (B*H*W, C)
        let mut flat = Act::zeros(&[b * n, c]);
        self.proj_in.forward(eng, &xn, &mut flat);
        let mut seq = Act::from(&[b, n, c], flat.data.clone());
        for tb in self.blocks.iter() {
            // self-attn
            let mut normed = seq.clone();
            layer_norm(&mut normed, &tb.norm1.0, &tb.norm1.1, 1e-5);
            let mut a = Act::zeros(&[b * n, c]);
            tb.attn1.forward(eng, &normed, &normed, &mut a);
            let mut a3 = Act::from(&[b, n, c], a.data.clone());
            add_inplace(&mut seq, &a3);
            // cross-attn
            let mut normed = seq.clone();
            layer_norm(&mut normed, &tb.norm2.0, &tb.norm2.1, 1e-5);
            let mut a = Act::zeros(&[b * n, c]);
            tb.attn2.forward(eng, &normed, ctx, &mut a);
            let mut a3 = Act::from(&[b, n, c], a.data.clone());
            add_inplace(&mut seq, &a3);
            // ff
            let mut normed = seq.clone();
            layer_norm(&mut normed, &tb.norm3.0, &tb.norm3.1, 1e-5);
            let mut f = Act::zeros(&[b * n, c]);
            tb.ff.forward(eng, &normed, &mut f);
            let mut f3 = Act::from(&[b, n, c], f.data.clone());
            add_inplace(&mut seq, &f3);
        }
        // proj_out 1x1 + residual against the ORIGINAL input x (reference: `x = proj_out(x); ...; x_in + x`)
        let mut flat = Act::zeros(&[b * n, c]);
        let mut flat_in = Act::from(&[b, c, h, w], seq.data.clone());
        self.proj_out.forward(eng, &flat_in, &mut flat);
        out.data
            .par_iter_mut()
            .zip(flat.data.par_iter())
            .zip(x.data.par_iter())
            .for_each(|((o, f), xv)| *o = *f + *xv);
    }
}

fn layer_norm(x: &mut Act, w: &[f32], b: &[f32], eps: f32) {
    let cols = *x.dims.last().unwrap();
    let rows = x.len() / cols;
    for r in 0..rows {
        let row = &mut x.data[r * cols..(r + 1) * cols];
        let mean: f32 = row.iter().sum::<f32>() / cols as f32;
        let var: f32 = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / cols as f32;
        let sc = 1.0 / (var + eps).sqrt();
        for (i, v) in row.iter_mut().enumerate() {
            let wi = w.get(i).copied().unwrap_or(1.0);
            let bi = b.get(i).copied().unwrap_or(0.0);
            *v = (*v - mean) * sc * wi + bi;
        }
    }
}

fn add_inplace(x: &mut Act, y: &Act) {
    x.data.par_iter_mut().zip(y.data.par_iter()).for_each(|(a, b)| *a += *b);
}

/// Nearest 2x upsample + 1x1 conv (UpSampleBlock).
pub struct UpSample {
    pub conv: Conv2d,
}

impl UpSample {
    pub fn from_gguf(file: &crate::model_io::ModelFile, base: &str) -> Result<Self> {
        Ok(UpSample { conv: Conv2d::from_gguf(file, base, 1)? })
    }
    pub fn forward(&self, eng: &dyn Engine, x: &Act, out: &mut Act) {
        let (b, c, h, w) = (x.dims[0], x.dims[1], x.dims[2], x.dims[3]);
        let mut up = Act::zeros(&[b, c, h * 2, w * 2]);
        up.data
            .par_chunks_mut(c * h * 2 * w * 2)
            .enumerate()
            .for_each(|(bi, plane)| {
                for ch in 0..c {
                    for oy in 0..h * 2 {
                        for ox in 0..w * 2 {
                            plane[ch * h * 2 * w * 2 + oy * w * 2 + ox] =
                                x.data[(bi * c + ch) * h * w + (oy / 2) * w + ox / 2];
                        }
                    }
                }
            });
        self.conv.forward(eng, &up, out);
    }
}

pub struct Unet {
    pub time_embed: (Linear, Linear),
    pub in_conv: Conv2d,
    /// SDXL size conditioning: add_time_embed.0 (Linear 256->1280) + label_emb.0 (Linear 2816->1280).
    /// None for SD1.x/SD2.x.
    pub sdxl_add_time: Option<Linear>,
    pub sdxl_label_emb: Option<Linear>,
    /// input blocks in order; each entry is Resnet | Attn | Down
    pub input_blocks: Vec<InputBlock>,
    pub middle: (ResBlock, Option<SpatialTransformer>, ResBlock),
    pub output_blocks: Vec<Vec<OutputBlock>>,
    pub out_norm: (Vec<f32>, Vec<f32>),
    pub out_conv: Conv2d,
    pub n_head: usize,
    pub d_head: usize,
}

pub enum InputBlock {
    Resnet(ResBlock),
    Attn(SpatialTransformer),
    Down(Conv2d),
}

impl Unet {
    /// Apply LoRA-merged weights (from `lora::merge_loras`) to every conv/linear in
    /// the UNet, in place. Keys are the base model's dotted tensor names
    /// (`model.diffusion_model.*.weight`); we match them against the tensor names the
    /// loader used for each block and add the deltas.
    pub fn apply_lora_weights(&mut self, merged: &std::collections::HashMap<String, crate::ops::Weight>) {
        if merged.is_empty() {
            return;
        }
        let dm = "model.diffusion_model";
        // time embed + SDXL conditioning linears
        add_linear(&mut self.time_embed.0, merged, &format!("{dm}.time_embed.0.weight"));
        add_linear(&mut self.time_embed.1, merged, &format!("{dm}.time_embed.2.weight"));
        if let Some(at) = &mut self.sdxl_add_time {
            add_linear(at, merged, &format!("{dm}.add_time_embed.0.weight"));
        }
        if let Some(le) = &mut self.sdxl_label_emb {
            add_linear(le, merged, &format!("{dm}.label_emb.0.0.weight"));
        }
        add_conv(&mut self.in_conv, merged, &format!("{dm}.input_blocks.0.0"));
        // input blocks
        let mut input_attn = 0usize;
        let mut input_res = 0usize;
        let mut input_down = 0usize;
        for blk in self.input_blocks.iter_mut() {
            match blk {
                InputBlock::Resnet(r) => {
                    let base = format!("{dm}.input_blocks.{input_res}.0");
                    apply_resblock(r, merged, &base);
                    input_res += 1;
                }
                InputBlock::Attn(a) => {
                    let base = format!("{dm}.input_blocks.{input_attn}.1");
                    apply_spatial_transformer(a, merged, &base);
                    input_attn += 1;
                }
                InputBlock::Down(d) => {
                    let base = format!("{dm}.input_blocks.{input_down}.0.op");
                    add_conv(d, merged, &base);
                    input_down += 1;
                }
            }
        }
        // middle
        let (pre, attn, post) = &mut self.middle;
        apply_resblock(pre, merged, &format!("{dm}.middle_block.0"));
        if let Some(a) = attn {
            apply_spatial_transformer(a, merged, &format!("{dm}.middle_block.1"));
        }
        apply_resblock(post, merged, &format!("{dm}.middle_block.2"));
        // output blocks
        for (li, level) in self.output_blocks.iter_mut().enumerate() {
            for (bi, blk) in level.iter_mut().enumerate() {
                let base = format!("{dm}.output_blocks.{li}.{bi}");
                match blk {
                    OutputBlock::Resnet(r) => apply_resblock(r, merged, &base),
                    OutputBlock::Attn(a) => apply_spatial_transformer(a, merged, &base),
                    OutputBlock::Up(u) => add_conv(&mut u.conv, merged, &format!("{base}.conv")),
                    OutputBlock::Down(d) => add_conv(d, merged, &base),
                }
            }
        }
        add_conv(&mut self.out_conv, merged, &format!("{dm}.out.2"));
    }
}

/// Add a merged LoRA delta into a Conv2d's weight, if present.
fn add_conv(c: &mut Conv2d, merged: &std::collections::HashMap<String, crate::ops::Weight>, base: &str) {
    if let Some(m) = merged.get(&format!("{base}.weight")) {
        if m.data.len() == c.w.data.len() {
            c.w.data
                .par_iter_mut()
                .zip(m.data.par_iter())
                .for_each(|(a, b)| *a += *b);
        }
    }
}

/// Add a merged LoRA delta into a Linear's weight, if present.
fn add_linear(l: &mut Linear, merged: &std::collections::HashMap<String, crate::ops::Weight>, name: &str) {
    if let Some(m) = merged.get(name) {
        if m.data.len() == l.w.data.len() {
            l.w.data.par_iter_mut().zip(m.data.par_iter()).for_each(|(a, b)| *a += *b);
        }
    }
}

/// Apply merged deltas to a ResBlock's convs.
fn apply_resblock(r: &mut ResBlock, merged: &std::collections::HashMap<String, crate::ops::Weight>, base: &str) {
    add_conv(&mut r.conv1, merged, &format!("{base}.in_layers.2"));
    add_conv(&mut r.conv2, merged, &format!("{base}.out_layers.3"));
    if let Some(sc) = &mut r.skip {
        add_conv(sc, merged, &format!("{base}.skip_connection"));
    }
}

/// Apply merged deltas to a SpatialTransformer's convs/linears. `base` is the
/// transformer block's full dotted path (e.g. `model.diffusion_model.input_blocks.3.1`).
fn apply_spatial_transformer(st: &mut SpatialTransformer, merged: &std::collections::HashMap<String, crate::ops::Weight>, base: &str) {
    add_conv(&mut st.proj_in, merged, &format!("{base}.proj_in"));
    add_conv(&mut st.proj_out, merged, &format!("{base}.proj_out"));
    for (i, tb) in st.blocks.iter_mut().enumerate() {
        let tb_base = format!("{base}.transformer_blocks.{i}");
        apply_cross_attention(&mut tb.attn1, merged, &format!("{tb_base}.attn1"));
        apply_cross_attention(&mut tb.attn2, merged, &format!("{tb_base}.attn2"));
        apply_feed_forward(&mut tb.ff, merged, &format!("{tb_base}.ff"));
    }
}

/// Apply merged deltas to a CrossAttention's q/k/v/out linears.
fn apply_cross_attention(ca: &mut CrossAttention, merged: &std::collections::HashMap<String, crate::ops::Weight>, base: &str) {
    add_linear(&mut ca.to_q, merged, &format!("{base}.to_q.weight"));
    add_linear(&mut ca.to_k, merged, &format!("{base}.to_k.weight"));
    add_linear(&mut ca.to_v, merged, &format!("{base}.to_v.weight"));
    add_linear(&mut ca.to_out, merged, &format!("{base}.to_out.0.weight"));
}

/// Apply merged deltas to a FeedForward's linears.
fn apply_feed_forward(ff: &mut FeedForward, merged: &std::collections::HashMap<String, crate::ops::Weight>, base: &str) {
    add_linear(&mut ff.net0, merged, &format!("{base}.net.0.proj.weight"));
    add_linear(&mut ff.net2, merged, &format!("{base}.net.2.weight"));
}

pub enum OutputBlock {
    Resnet(ResBlock),
    Attn(SpatialTransformer),
    Up(UpSample),
    Down(Conv2d),
}

impl Unet {
    pub fn load(file: &crate::model_io::ModelFile, _ctx: &RunContext) -> Result<Self> {
        let _t = std::time::Instant::now();
        // SDXL size conditioning: add_time_embed.0 (256->1280) + label_emb.0 (2816->1280).
        let sdxl_add_time = if file.has("model.diffusion_model.add_time_embed.0.weight") {
            Some(Linear::from_gguf(file, "model.diffusion_model.add_time_embed.0")?)
        } else {
            None
        };
        let sdxl_label_emb = if file.has("model.diffusion_model.label_emb.0.0.weight") {
            Some(Linear::from_gguf(file, "model.diffusion_model.label_emb.0.0")?)
        } else {
            None
        };
        // time embedding
        let time_embed = (
            Linear::from_gguf(file, "model.diffusion_model.time_embed.0")?,
            Linear::from_gguf(file, "model.diffusion_model.time_embed.2")?,
        );
        let in_conv = Conv2d::from_gguf(file, "model.diffusion_model.input_blocks.0.0", 1)?;
        // discover the block structure from the tensor names in a single pass (the naive
        // contains-rescan was O(n^2) over all tensor names — the multi-hour hang).
        let mut input_indices: Vec<usize> = Vec::new();
        {
            let mut seen: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
            for name in file.tensor_names() {
                if let Some(rest) = name.strip_prefix("model.diffusion_model.input_blocks.") {
                    if let Some(dot) = rest.find('.') {
                        if let Ok(n) = rest[..dot].parse::<usize>() {
                            seen.insert(n);
                        }
                    }
                }
            }
            input_indices.extend(seen.iter().copied());
        }
        input_indices.sort();
        ensure!(!input_indices.is_empty(), "no input_blocks in the model");
        let mut input_blocks = Vec::new();
        let mut n_head = 0usize;
        let mut d_head = 0usize;
        for &i in &input_indices {
            // block .0 = resnet or downsample; .1 = attention.
            // Index 0 (input_blocks.0.0, the 4->320 stride-1 in_conv) is handled separately as
            // `in_conv` (see forward below); the resblock loop starts at index 1, matching the
            // reference unet.hpp (input block 0 applied once, then the loop runs 1..=11).
            if i == 0 {
                continue;
            } else if file.has(&format!("model.diffusion_model.input_blocks.{i}.0.op.weight")) {
                // downsampler conv (the ".op" blocks at level boundaries), stride 2
                input_blocks.push(InputBlock::Down(Conv2d::from_gguf(
                    file,
                    &format!("model.diffusion_model.input_blocks.{i}.0.op"),
                    2,
                )?));
            } else if file.has(&format!("model.diffusion_model.input_blocks.{i}.0.in_layers.2.weight")) {
                input_blocks.push(InputBlock::Resnet(ResBlock::from_gguf(
                    file,
                    &format!("model.diffusion_model.input_blocks.{i}.0"),
                )?));
            }
            if file.has(&format!("model.diffusion_model.input_blocks.{i}.1.norm.weight")) {
                let st = SpatialTransformer::from_gguf(
                    file,
                    &format!("model.diffusion_model.input_blocks.{i}.1"),
                    0,
                    0,
                    1,
                )?;
                n_head = st.blocks[0].attn1.n_head;
                d_head = st.blocks[0].attn1.d_head;
                input_blocks.push(InputBlock::Attn(st));
            }
        }
        // middle block
        let middle = (
            ResBlock::from_gguf(file, "model.diffusion_model.middle_block.0")?,
            if file.has("model.diffusion_model.middle_block.1.norm.weight") {
                Some(SpatialTransformer::from_gguf(
                    file,
                    "model.diffusion_model.middle_block.1",
                    0,
                    0,
                    1,
                )?)
            } else {
                None
            },
            ResBlock::from_gguf(file, "model.diffusion_model.middle_block.2")?,
        );
        // output blocks: flat output_blocks.{i}.{j} where j indexes the block WITHIN level i
        // (resnet .0, attention .1, upsample .2). Levels are discovered from the tensor names in a
        // single pass (the naive per-level rescan was O(n^2) over all tensor names).
        let mut output_levels: Vec<usize> = Vec::new();
        let mut level_js: std::collections::BTreeMap<usize, Vec<usize>> = std::collections::BTreeMap::new();
        for name in file.tensor_names() {
            if let Some(rest) = name.strip_prefix("model.diffusion_model.output_blocks.") {
                if let Some(dot) = rest.find('.') {
                    if let Ok(n) = rest[..dot].parse::<usize>() {
                        let js = level_js.entry(n).or_default();
                        if let Some(rest2) = rest.get(dot + 1..) {
                            if let Some(dot2) = rest2.find('.') {
                                if let Ok(j) = rest2[..dot2].parse::<usize>() {
                                    if !js.contains(&j) {
                                        js.push(j);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut output_levels: Vec<usize> = level_js.keys().copied().collect();
        output_levels.sort();
        let mut output_blocks: Vec<Vec<OutputBlock>> = Vec::new();
        for &i in &output_levels {
            let js = level_js.get(&i).cloned().unwrap_or_default();
            let mut js = js;
            js.sort();
            let mut level = Vec::new();
            for &j in &js {
                let base = format!("model.diffusion_model.output_blocks.{i}.{j}");
                if file.has(&format!("{base}.in_layers.2.weight")) {
                    level.push(OutputBlock::Resnet(ResBlock::from_gguf(file, &base)?));
                } else if file.has(&format!("{base}.norm.weight")) {
                    level.push(OutputBlock::Attn(SpatialTransformer::from_gguf(file, &base, 0, 0, 1)?));
                } else if file.has(&format!("{base}.conv.weight")) {
                    // UpSampleBlock: nearest-neighbor 2x upsample + 3x3 conv, stored as {base}.conv
                    level.push(OutputBlock::Up(UpSample::from_gguf(file, &format!("{base}.conv"))?));
                } else if file.has(&format!("{base}.weight")) {
                    // bare conv: an upsample (1x1) when the level is not the last, else a downsample
                    let is_up = i != *output_levels.last().unwrap();
                    if is_up {
                        level.push(OutputBlock::Up(UpSample::from_gguf(file, &base)?));
                    } else {
                        level.push(OutputBlock::Down(Conv2d::from_gguf(file, &base, 2)?));
                    }
                }
            }
            output_blocks.push(level);
        }
        if std::env::var_os("SDRSC_DEBUG").is_some() {
            for (i, level) in output_blocks.iter().enumerate() {
                let kinds: Vec<&str> = level.iter().map(|b| match b {
                    OutputBlock::Resnet(_) => "RES",
                    OutputBlock::Attn(_) => "ATTN",
                    OutputBlock::Up(_) => "UP",
                    OutputBlock::Down(_) => "DOWN",
                }).collect();
                eprintln!("sdrsc: output_blocks[{}] = {:?}", i, kinds);
            }
        }
        let out_norm = (to_f32(&file.require("model.diffusion_model.out.0.weight")?)?, to_f32(&file.require("model.diffusion_model.out.0.bias")?)?);
        let out_conv = Conv2d::from_gguf(file, "model.diffusion_model.out.2", 1)?;
        eprintln!("sdrsc: unet load done in {:.2?}", _t.elapsed());
        Ok(Unet {
            time_embed,
            in_conv,
            sdxl_add_time,
            sdxl_label_emb,
            input_blocks,
            middle,
            output_blocks,
            out_norm,
            out_conv,
            n_head,
            d_head,
        })
    }

    /// Full forward. x: (B, 4, H, W) latents; t: scalar timestep; ctx: (B, 77, ctx_dim) text embeddings.
    pub fn forward(&self, eng: &dyn Engine, x: &Act, t: f32, ctx: &Act, out: &mut Act) {
        self.forward_y(eng, x, t, ctx, None, out)
    }

    /// forward with the SDXL size-conditioning vector y (2816) for the label_emb path.
    pub fn forward_y(&self, eng: &dyn Engine, x: &Act, t: f32, ctx: &Act, y: Option<&[f32]>, out: &mut Act) {
        // time embedding: sinusoidal (B, 320) -> linear -> silu -> linear -> (B, 1280)
        let b = x.dims[0];
        let temb_dim = self.time_embed.0.w.cols; // in features of time_embed.0 (320 = SD1, 256 = SDXL)
        let _ = temb_dim;
        let mut t_emb = Act::zeros(&[b, temb_dim]);
        sinusoidal_embedding(t, b, temb_dim, &mut t_emb);
        if std::env::var_os("SDRSC_DUMP_EMB2").is_some() {
            let bytes: Vec<u8> = t_emb.data.iter().flat_map(|v| v.to_le_bytes()).collect();
            let _ = std::fs::write("/tmp/alter-zero-1028/18f4be76daf7d84f-22224a/scratchpad/sdrsc_sinusoidal.bin", bytes);
        }
        let mut emb = Act::zeros(&[b, self.time_embed.0.w.rows]);
        self.time_embed.0.forward(eng, &t_emb, &mut emb);
        silu_inplace(&mut emb);
        // SDXL: add_time_embed (sinusoidal t -> 1280) + label_emb (size conditioning -> 1280),
        // both silu'd and added to the time embedding before time_embed.2 (diffusers:
        // emb = time_embed.2(silu(time_embed.0(sinusoidal) + silu(add_time_embed(...)) + silu(label_emb(...)))))
        if let Some(at) = &self.sdxl_add_time {
            let mut add = Act::zeros(&[b, at.w.rows]);
            at.forward(eng, &t_emb, &mut add);
            silu_inplace(&mut add);
            for i in 0..emb.data.len() {
                emb.data[i] += add.data.get(i).copied().unwrap_or(0.0);
            }
        }
        if let Some(le) = &self.sdxl_label_emb {
            // label_emb input: the SDXL size-conditioning vector y (2816 = pooled 1280 +
            // 3 x timestep_embedding(256)); the generator builds it and passes it via ctx.
            let inp_w = le.w.cols;
            let mut label_in = Act::zeros(&[b, inp_w]);
            if let Some(yv) = y {
                for bi in 0..b {
                    label_in.data[bi * inp_w..(bi + 1) * inp_w].copy_from_slice(&yv[..yv.len().min(inp_w)]);
                }
            }
            let mut lout = Act::zeros(&[b, le.w.rows]);
            le.forward(eng, &label_in, &mut lout);
            silu_inplace(&mut lout);
            for i in 0..emb.data.len() {
                emb.data[i] += lout.data.get(i).copied().unwrap_or(0.0);
            }
        }
        let mut emb2 = Act::zeros(&[b, self.time_embed.1.w.rows]);
        self.time_embed.1.forward(eng, &emb, &mut emb2);
        if let Ok(p) = std::env::var("SDRSC_DUMP_EMB2") {
            let bytes: Vec<u8> = emb2.data.iter().flat_map(|v| v.to_le_bytes()).collect();
            let _ = std::fs::write(&p, bytes);
            let rr: f32 = (emb2.data.iter().map(|v| v * v).sum::<f32>() / emb2.data.len() as f32).sqrt();
            eprintln!("sdrsc: emb2 rms={:.5} (ref 0.4651) t={}", rr, t);
        }

        // in conv: input_blocks.0.0 is a stride-1 4->320 conv, so the output keeps the input's
        // spatial size and takes the conv's output channel count (not the input's 4). See the
        // reference unet.hpp:601 — `input_blocks_0_0->forward(ctx, x)` produces h [N, 320, H, W].
        if std::env::var_os("SDRSC_DEBUG").is_some() {
        }
        let (oh, ow) = (if self.in_conv.stride == 1 { x.dims[2] } else { x.dims[2] / 2 },
                        if self.in_conv.stride == 1 { x.dims[3] } else { x.dims[3] / 2 });
        let mut h = Act::zeros(&[b, self.in_conv.out_c, oh, ow]);
        if std::env::var_os("SDRSC_DEBUG").is_some() {
            eprintln!("sdrsc: unet IN x rms={:.4} (t={})", (x.data.iter().map(|v| v*v).sum::<f32>() / x.data.len() as f32).sqrt(), t);
        }
        self.in_conv.forward(eng, x, &mut h);
        if std::env::var_os("SDRSC_DEBUG").is_some() {
            let hr: f32 = (h.data.iter().map(|v| v*v).sum::<f32>() / h.data.len() as f32).sqrt();
            eprintln!("sdrsc: unet in_conv OUT rms={:.4} dims={:?}", hr, h.dims);
            // dump to a file for direct comparison (B,C,H,W f32)
            if let Ok(p) = std::env::var("SDRSC_DUMP_INCONV") {
                let bytes: Vec<u8> = h.data.iter().flat_map(|v| v.to_le_bytes()).collect();
                let _ = std::fs::write(&p, bytes);
            }
        }

        // down path
        let mut hs: Vec<Act> = Vec::new();
        hs.push(h.clone());
        if std::env::var_os("SDRSC_DEBUG").is_some() {
            eprintln!("sdrsc: unet input_blocks={} middle_attn={} output_levels={:?}",
                self.input_blocks.len(), self.middle.1.is_some(), self.output_blocks.iter().map(|l| l.len()).collect::<Vec<_>>());
        }
        if std::env::var_os("SDRSC_DEBUG").is_some() {
        }
        for blk in self.input_blocks.iter() {
            // The reference (unet.hpp down path) pushes a skip after each resnet and after each
            // downsample, but NOT after an attention block (attention merges into its resnet's
            // activation). Pushing one skip per flat block over-counts and misaligns the up path's
            // LIFO pops, which is what scrambled the spatial resolution. Match the reference: push
            // only for Resnet and Down, leaving Attn as an in-place refinement of the current skip.
            let is_skip = matches!(blk, InputBlock::Resnet(_) | InputBlock::Down(_));
            match blk {
                InputBlock::Resnet(r) => {
                    // Use the block's output channel count, not h.dims[1] (the input channels).
                    // A ResBlock at a level transition (e.g. 320→640) changes the channel count.
                    let mut o = Act::zeros(&[b, r.conv2.out_c, h.dims[2], h.dims[3]]);
                    r.forward(eng, &h, &emb2.data, &mut o);
                    h = o;
                }
                InputBlock::Attn(a) => {
                    let mut o = Act::zeros(&h.dims);
                    a.forward(eng, &h, ctx, &mut o);
                    h = o;
                }
                InputBlock::Down(d) => {
                    let mut o = Act::zeros(&[b, d.out_c, h.dims[2] / 2, h.dims[3] / 2]);
                    d.forward(eng, &h, &mut o);
                    h = o;
                }
            }
            if is_skip {
                hs.push(h.clone());
                if std::env::var_os("SDRSC_DEBUG").is_some() {
                    let rr: f32 = (h.data.iter().map(|v| v*v).sum::<f32>() / h.data.len() as f32).sqrt();
                    eprintln!("sdrsc: unet DOWN block done h rms={:.4} dims={:?}", rr, h.dims);
                }
            }
        }

        // middle
        let mut m = Act::zeros(&h.dims);
        self.middle.0.forward(eng, &h, &emb2.data, &mut m);
        h = m;
        if let Some(a) = &self.middle.1 {
            let mut m = Act::zeros(&h.dims);
            a.forward(eng, &h, ctx, &mut m);
            h = m;
        }
        let mut m = Act::zeros(&h.dims);
        self.middle.2.forward(eng, &h, &emb2.data, &mut m);
        h = m;

        // up path: the reference pops one skip per resnet block (hs is LIFO), concatenates it with h,
        // runs the resnet, then applies attention / upsample at level boundaries.
        let mut skips: Vec<Act> = hs;
        let mut n_resnet_up = 0usize;
        if std::env::var_os("SDRSC_DEBUG").is_some() {
            eprintln!("sdrsc: unet down skips={} (expect up resnets to equal this)", skips.len());
        }
        for (li, level) in self.output_blocks.iter().enumerate() {
            for (bi, blk) in level.iter().enumerate() {
                let kind = match blk {
                    OutputBlock::Resnet(_) => "RES",
                    OutputBlock::Attn(_) => "ATTN",
                    OutputBlock::Up(_) => "UP",
                    OutputBlock::Down(_) => "DOWN",
                };
                if std::env::var_os("SDRSC_DEBUG").is_some() {
                    let (hh, ww) = (h.dims[2], h.dims[3]);
                    let cc = h.dims[1];
                    eprintln!("sdrsc: UP[{}.{}] {}  in=[{},{}]", li, bi, kind, cc, hh);
                }
                let h_in = h.dims.clone();
                match blk {
                    OutputBlock::Resnet(r) => {
                        n_resnet_up += 1;
                        if skips.is_empty() && std::env::var_os("SDRSC_DEBUG").is_some() {
                            eprintln!("sdrsc: unet resnet #{n_resnet_up} has NO skip (falling back to h)");
                        }
                        let skip = skips.pop().unwrap_or_else(|| h.clone());
                        // Reference order (unet.hpp: `h = ggml_concat(ctx, h, h_skip, 2)`): the
                        // current feature map's channels come first, then the skip's. The old code
                        // had these reversed, feeding every up-path resblock a channel-swapped
                        // input (its in_conv was trained on [h, skip] order).
                        let cat = concat_channels(&h, &skip);
                        let mut o = Act::zeros(&[b, r.conv2.out_c, cat.dims[2], cat.dims[3]]);
                        r.forward(eng, &cat, &emb2.data, &mut o);
                        h = o;
                    }
                    OutputBlock::Attn(a) => {
                        let mut o = Act::zeros(&h.dims);
                        a.forward(eng, &h, ctx, &mut o);
                        h = o;
                    }
                    OutputBlock::Up(u) => {
                        let mut o = Act::zeros(&[b, u.conv.out_c, h.dims[2] * 2, h.dims[3] * 2]);
                        u.forward(eng, &h, &mut o);
                        h = o;
                    }
                    OutputBlock::Down(d) => {
                        let mut o = Act::zeros(&[b, d.out_c, h.dims[2] / 2, h.dims[3] / 2]);
                        d.forward(eng, &h, &mut o);
                        h = o;
                    }
                }
            }
        }

        // out: GN -> silu -> conv
        let mut o = h;
        group_norm(&mut o, &self.out_norm.0, &self.out_norm.1, 32, 1e-6);
        silu_inplace(&mut o);
        self.out_conv.forward(eng, &o, out);
    }
}

fn concat_channels(a: &Act, b: &Act) -> Act {
    let (bb, ca, ha, wa) = (a.dims[0], a.dims[1], a.dims[2], a.dims[3]);
    let cb = b.dims[1];
    let mut out = Act::zeros(&[bb, ca + cb, ha, wa]);
    let chunk = ((ca + cb) * ha * wa).max(1);
    out.data
        .par_chunks_mut(chunk)
        .enumerate()
        .for_each(|(_bi, _plane)| {});
    // simple copy (parallel per batch element), guarded against short source tensors
    out.data
        .par_chunks_mut(chunk)
        .enumerate()
        .for_each(|(bi, plane)| {
            let a_s = (bi * ca * ha * wa).min(a.data.len());
            let a_e = ((bi + 1) * ca * ha * wa).min(a.data.len());
            let b_s = (bi * cb * ha * wa).min(b.data.len());
            let b_e = ((bi + 1) * cb * ha * wa).min(b.data.len());
            let an = a_e - a_s;
            let bn = b_e - b_s;
            let cn = an.min(ca * ha * wa);
            plane[..cn].copy_from_slice(&a.data[a_s..a_s + cn]);
            let dn = bn.min(cb * ha * wa);
            plane[ca * ha * wa..ca * ha * wa + dn].copy_from_slice(&b.data[b_s..b_s + dn]);
        });
    out
}

/// Sinusoidal timestep embedding matching ggml's `GGML_OP_TIMESTEP_EMBEDDING` (max_period = 10000):
/// `emb[j] = cos(t * exp(-ln(10000) * j / half))` for j < half, `emb[j + half] = sin(...)`.
/// (The block layout [cos...; sin...] — NOT the interleaved [sin,cos,sin,cos] the old code used,
/// which fed the time MLP a scrambled embedding and broke the whole UNet's conditioning.)
fn sinusoidal_embedding(t: f32, b: usize, dim: usize, out: &mut Act) {
    let half = dim / 2;
    for j in 0..half {
        let freq = (-(10000f32).ln() * j as f32 / half as f32).exp();
        let angle = t * freq;
        out.data[j] = angle.cos();
        out.data[j + half] = angle.sin();
    }
    let first: Vec<f32> = out.data[0..dim].to_vec();
    for r in 1..b {
        out.data[r * dim..(r + 1) * dim].copy_from_slice(&first);
    }
}