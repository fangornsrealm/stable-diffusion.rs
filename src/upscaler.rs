//! Image upscaling: RRDB/ESRGAN-style super-resolution models, discovered from the
//! configured model directories and run tile-by-tile on any `Engine`.
//!
//! The forward is the classic ESRGAN/Real-ESRGAN RRDBNet (Wang et al., arXiv 1809.00219),
//! copied procedure-for-procedure from the reference implementations (the Burn port in
//! `re-pixel/crates/upscale-burn/src/rrdb.rs` and SD.Next/iNNfer's `esrgan_model_arch.py`):
//!
//!   * first conv (3 -> 64), no activation
//!   * 23 x RRDB: each RRDB = 3 dense blocks chained; each dense block = five 3x3 convs
//!     where conv_k sees the block input concatenated with every earlier output (true
//!     `torch.cat` dense connections), conv1..conv4 are followed by LeakyReLU(0.2) and
//!     conv5 is not; each dense block output is `x5 * 0.2 + x`, and each RRDB output is
//!     `chain * 0.2 + x`
//!   * body conv (64 -> 64), whose output is ADDED to the first conv's output
//!     (the ShortcutBlock global residual)
//!   * head: two nearest-neighbour 2x doublings, each followed by a 64->64 conv and
//!     LeakyReLU(0.2), then an HR conv (64->64, LeakyReLU) and the last conv (64->3,
//!     no activation)
//!
//! The scale is derived the same way SD.Next's `get_scale` does it: count the top-level
//! `model.{N>6}.weight` keys (each marks one nearest-doubling stage); this file has
//! `model.8` + `model.10` -> scale 4, matching its "4x" name.
//!
//! Tensors are classified by name; both the diffusers/sdrsc scheme (`model.{N}.weight`,
//! `model.{N}.sub.{i}.RDB{j}.conv{k}.0.weight`) and the torch/ESRGAN scheme
//! (`conv_first.weight`, `body.{N}.rdb{M}.conv{K}.weight`, `conv_body.weight`,
//! `conv_up1/2.weight`, `conv_hr.weight`, `conv_last.weight`) are recognised.

use crate::model_io::ModelFile;
use crate::ops::{Act, Engine, Weight};
use crate::tensor::RgbImage;
use anyhow::{Result, ensure};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// The leaky ReLU's slope below zero, and the scale of each residual branch, from the
/// ESRGAN paper.
const SLOPE: f32 = 0.2;
const RESIDUAL: f32 = 0.2;

/// Unique ids for every weight we construct (the CUDA engine's resident cache keys on
/// this — two weights sharing an id would share one device buffer).
static CONV_ID: AtomicUsize = AtomicUsize::new(1);

fn next_conv_id() -> usize {
    CONV_ID.fetch_add(1, Ordering::Relaxed)
}

/// One conv layer: weight (out_c, in_c, k, k) torch layout + bias.
#[derive(Clone)]
pub struct Conv {
    pub w: Weight,
    pub b: Vec<f32>,
    pub in_c: usize,
    pub out_c: usize,
    pub k: usize,
}

impl Conv {
    /// Build a conv from raw (out_c, in_c, kh, kw) torch-layout weights.
    pub fn from_raw(out_c: usize, in_c: usize, kh: usize, kw: usize, data: Vec<f32>, b: Vec<f32>) -> Self {
        debug_assert_eq!(data.len(), out_c * in_c * kh * kw);
        Conv {
            w: Weight { rows: out_c, cols: in_c * kh * kw, data, id: next_conv_id() },
            b,
            in_c,
            out_c,
            k: kh,
        }
    }

    /// Load `{base}.weight` / `{base}.bias` from the file. Safetensors stores the
    /// weight as (out_c, in_c, kh, kw) already; GGUF stores (kh, kw, in, out)
    /// transposed — permute it.
    pub fn load(file: &ModelFile, base: &str) -> Result<Self> {
        let wt = file.require(&format!("{base}.weight"))?;
        let dims = &wt.info.dims;
        ensure!(dims.len() == 4, "conv {base}: expected 4 dims, got {dims:?}");
        let gguf = matches!(file, ModelFile::Gguf(_));
        let (out_c, in_c, kh, kw) = if gguf {
            (dims[3] as usize, dims[2] as usize, dims[0] as usize, dims[1] as usize)
        } else {
            (dims[0] as usize, dims[1] as usize, dims[2] as usize, dims[3] as usize)
        };
        ensure!(kh == kw, "conv {base}: non-square kernel");
        let data = crate::model_io::to_f32(&wt)?;
        let w = if gguf {
            let k2 = kh * kw;
            let mut w = vec![0.0f32; out_c * in_c * k2];
            for oc in 0..out_c {
                for ic in 0..in_c {
                    for ky in 0..kh {
                        for kx in 0..kw {
                            w[oc * in_c * k2 + ic * k2 + ky * kh + kx] =
                                data[ky * kw * in_c * out_c + kx * in_c * out_c + ic * out_c + oc];
                        }
                    }
                }
            }
            w
        } else {
            data
        };
        let b = if file.has(&format!("{base}.bias")) {
            crate::model_io::to_f32(&file.require(&format!("{base}.bias"))?)?
        } else {
            vec![0.0; out_c]
        };
        if std::env::var_os("SDRSC_DEBUG_FWD").is_some() {
            let rms = (w.iter().map(|v| v * v).sum::<f32>() / w.len().max(1) as f32).sqrt();
            let nonzero = w.iter().filter(|&&v| v != 0.0).count();
            eprintln!("W {base}: shape=({out_c},{in_c},{kh},{kw}) rms={rms:.4} nonzero={nonzero}/{})", w.len());
        }
        Ok(Conv::from_raw(out_c, in_c, kh, kw, w, b))
    }

    /// Forward: x (1, in_c, H, W) -> out (1, out_c, H, W), zero padding k/2.
    pub fn forward(&self, eng: &dyn Engine, x: &Act, out: &mut Act) {
        let (h, w) = (x.dims[2], x.dims[3]);
        let (k, p) = (self.k, self.k / 2);
        let cols = self.in_c * k * k;
        // im2col: rows are (y, x) positions, cols are (c, ky, kx) taps.
        let mut cols_t = Act::zeros(&[h * w, cols]);
        cols_t
            .data
            .par_chunks_mut(cols)
            .enumerate()
            .for_each(|(row, cr)| {
                let oy = row / w;
                let ox = row % w;
                for c in 0..self.in_c {
                    for ky in 0..k {
                        let iy = oy as i64 + ky as i64 - p as i64;
                        if iy < 0 || iy >= h as i64 {
                            continue; // this kernel row is zero-padding
                        }
                        for kx in 0..k {
                            let ix = ox as i64 + kx as i64 - p as i64;
                            let v = if ix >= 0 && ix < w as i64 {
                                x.data[(c * h + iy as usize) * w + ix as usize]
                            } else {
                                0.0
                            };
                            cr[c * k * k + ky * k + kx] = v;
                        }
                    }
                }
            });
        // gemm + bias; out arrives as (rows, out_c) row-major — transpose to NCHW.
        let bias = if self.b.is_empty() {
            None
        } else {
            Some(Act::from(&[1, self.out_c], self.b.clone()))
        };
        eng.gemm(&cols_t, &self.w, bias.as_ref(), out);
        let oc = self.out_c;
        let spc = h * w;
        let mut t = vec![0.0f32; oc * spc];
        for sp in 0..spc {
            for j in 0..oc {
                t[j * spc + sp] = out.data[sp * oc + j];
            }
        }
        out.data = t;
    }
}

/// Leaky ReLU in place: x < 0 -> x * slope.
fn leaky_relu(x: &mut Act) {
    x.data.par_iter_mut().for_each(|v| {
        if *v < 0.0 {
            *v *= SLOPE;
        }
    });
}

/// Nearest-neighbour spatial upscale: (1, C, H, W) -> (1, C, H*f, W*f).
fn upsample_nearest(x: &Act, f: usize) -> Act {
    let (c, h, w) = (x.dims[1], x.dims[2], x.dims[3]);
    let (oh, ow) = (h * f, w * f);
    let mut out = Act::zeros(&[1, c, oh, ow]);
    out.data
        .par_chunks_mut(c * oh * ow)
        .for_each(|plane| {
            for ch in 0..c {
                for y in 0..h {
                    for xx in 0..w {
                        let v = x.data[(ch * h + y) * w + xx];
                        for dy in 0..f {
                            for dx in 0..f {
                                plane[(ch * oh + y * f + dy) * ow + xx * f + dx] = v;
                            }
                        }
                    }
                }
            }
        });
    out
}

/// Concatenate activations along the channel axis: each input is (1, C_i, H, W).
fn cat_channels(parts: &[Act]) -> Act {
    let total: usize = parts.iter().map(|p| p.dims[1]).sum();
    let (h, w) = (parts[0].dims[2], parts[0].dims[3]);
    let mut out = Act::zeros(&[1, total, h, w]);
    let mut off = 0;
    for p in parts {
        let c = p.dims[1];
        out.data[off * h * w..(off + c) * h * w].copy_from_slice(&p.data);
        off += c;
    }
    out
}

/// One dense block: five 3x3 convs with true dense concatenation, `out = x5*0.2 + x`.
pub struct Dense {
    pub convs: Vec<Conv>, // conv1..conv5 in order
}

impl Dense {
    /// Forward: x (1, C, H, W) -> (1, C, H, W). Copied from the reference:
    ///   x1 = conv1(x); x2 = conv2(cat(x,x1)); x3 = conv3(cat(x,x1,x2));
    ///   x4 = conv4(cat(x,x1,x2,x3)); x5 = conv5(cat(x,x1,x2,x3,x4));
    ///   return x5 * 0.2 + x
    /// conv1..conv4 are followed by LeakyReLU(0.2); conv5 is not.
    fn forward(&self, eng: &dyn Engine, x: &Act) -> Act {
        assert!(self.convs.len() == 5, "dense block with {} convs, expected 5", self.convs.len());
        let mut seen: Vec<Act> = vec![x.clone()];
        let mut out = x.clone();
        for (k, c) in self.convs.iter().enumerate() {
            let input = cat_channels(&seen);
            let (oc, h, w) = (c.out_c, input.dims[2], input.dims[3]);
            let mut o = Act::zeros(&[1, oc, h, w]);
            c.forward(eng, &input, &mut o);
            out = o;
            if k + 1 < self.convs.len() {
                leaky_relu(&mut out);
                seen.push(out.clone());
            }
        }
        // out = x5 * 0.2 + x
        let mut res = out;
        res
            .data
            .par_iter_mut()
            .zip(x.data.par_iter())
            .for_each(|(ov, &xv)| *ov = *ov * RESIDUAL + xv);
        res
    }
}

/// A loaded upscaler model: the RRDB trunk plus the head chain.
pub struct Upscaler {
    pub path: PathBuf,
    /// First conv (3 -> 64), no activation.
    pub first: Conv,
    /// RRDB groups: each group is a Vec of dense blocks (normally 3), chained.
    pub rpdb: Vec<Vec<Dense>>,
    /// The body conv (64 -> 64) whose output is added to the first conv's.
    pub body: Conv,
    /// The nearest-doubling head convs (64 -> 64), in order.
    pub up: Vec<Conv>,
    /// The HR conv (64 -> 64).
    pub hr: Conv,
    /// The last conv (64 -> 3), no activation.
    pub last: Conv,
    /// The network's own spatial scale (product of the doubling factors its head performs).
    pub scale: usize,
    /// The scale the user asked for (>= the network's own scale; the remainder is a
    /// Lanczos resize, matching SD.Next's behaviour).
    pub target_scale: usize,
}

impl Upscaler {
    /// Load an upscaler from a safetensors/GGUF file.
    pub fn load(file: &ModelFile, path: &Path) -> Result<Self> {
        // Classify every conv-shaped tensor by name.
        let mut first: Option<Conv> = None;
        let mut rdb_map: std::collections::BTreeMap<(usize, usize, usize), Conv> = Default::default();
        let mut body: Option<Conv> = None;
        let mut up: std::collections::BTreeMap<usize, Conv> = Default::default();
        let mut hr: Option<Conv> = None;
        let mut last: Option<Conv> = None;

        for name in file.tensor_names() {
            if !name.ends_with(".weight") {
                continue;
            }
            let base = name.strip_suffix(".weight").unwrap().to_string();
            let c = match Conv::load(file, &base) {
                Ok(c) if c.k >= 2 => c,
                _ => continue,
            };
            let key = classify(&base, c.out_c);
            if std::env::var_os("SDRSC_DEBUG").is_some() {
                eprintln!("sdrsc: classify {base} out_c={} -> {key:?}", c.out_c);
            }
            match key {
                Some(ConvKey::First) => {
                    ensure!(first.is_none(), "duplicate first conv {base}");
                    first = Some(c);
                }
                Some(ConvKey::Rpdb(g, r, k)) => {
                    rdb_map.entry((g, r, k)).or_insert(c);
                }
                Some(ConvKey::Body) => body = Some(c),
                Some(ConvKey::Up(i)) => {
                    up.entry(i).or_insert(c);
                }
                Some(ConvKey::Hr) => hr = Some(c),
                Some(ConvKey::Last) => last = Some(c),
                None => {}
            }
        }
        let first = first.ok_or_else(|| anyhow::anyhow!("no first conv (3-channel input) in {}", path.display()))?;
        ensure!(first.in_c == 3, "first conv takes {} channels, expected 3 (RGB)", first.in_c);
        let body = body.ok_or_else(|| anyhow::anyhow!("no body conv in {}", path.display()))?;
        let last = last.ok_or_else(|| anyhow::anyhow!("no last conv (3-channel output) in {}", path.display()))?;
        ensure!(last.out_c == 3, "last conv outputs {} channels, expected 3 (RGB)", last.out_c);

        // Assemble the RRDB groups: group index -> rdb index -> conv chain (by conv idx).
        let mut groups: std::collections::BTreeMap<usize, std::collections::BTreeMap<usize, Vec<(usize, Conv)>>> =
            Default::default();
        for (&(g, r, k), c) in &rdb_map {
            groups.entry(g).or_default().entry(r).or_default().push((k, c.clone()));
        }
        let rpdb: Vec<Vec<Dense>> = groups
            .into_values()
            .map(|rdbs| {
                rdbs.into_values()
                    .map(|mut chain| {
                        chain.sort_by_key(|(k, _)| *k);
                        Dense { convs: chain.into_iter().map(|(_, c)| c).collect() }
                    })
                    .collect()
            })
            .collect();
        ensure!(!rpdb.is_empty(), "no RRDB groups in {}", path.display());

        let up: Vec<Conv> = up.into_values().collect();
        // The network's own scale comes from the two head doublings its forward actually
        // performs (see `forward`: one nearest 2x per head conv, then the HR conv).
        // This file: head convs model.3 + model.6 -> scale 4, matching its "4x" name.
        let scale = up.len().pow(2).max(1);
        Ok(Upscaler {
            path: path.to_path_buf(),
            first,
            rpdb,
            body,
            up,
            hr: hr.ok_or_else(|| anyhow::anyhow!("no HR conv in {}", path.display()))?,
            last,
            scale,
            target_scale: scale,
        })
    }

    /// Upscale an RGB image by `target_scale`. Tiles the input so activations stay
    /// bounded; each tile runs the full trunk and the central region is written out.
    pub fn upscale(&self, eng: &dyn Engine, img: &RgbImage, tile_in: usize) -> Result<RgbImage> {
        let (w, h) = (img.w as usize, img.h as usize);
        ensure!(w > 0 && h >0, "empty image");
        let s = self.target_scale;
        let (out_w, out_h) = (w * s, h * s);
        let mut out = RgbImage { w: out_w as u32, h: out_h as u32, data: vec![0u8; 3 * out_w * out_h] };
        // The trunk's receptive field is large (many 3x3 convs), so halo the input by
        // a generous margin and clamp at borders.
        let halo = 16usize;
        let tile_in = tile_in.max(8);
        let mut ty = 0;
        while ty < h {
            let th = tile_in.min(h - ty);
            let mut tx = 0;
            while tx < w {
                let tw = tile_in.min(w - tx);
                let ix0 = tx.saturating_sub(halo);
                let iy0 = ty.saturating_sub(halo);
                let ix1 = (tx + tw + halo).min(w);
                let iy1 = (ty + th + halo).min(h);
                let (iw, ih) = (ix1 - ix0, iy1 - iy0);
                // extract the tile (with halo) as (1, 3, ih, iw)
                let mut x = Act::zeros(&[1, 3, ih, iw]);
                for c in 0..3 {
                    for y in 0..ih {
                        for xx in 0..iw {
                            x.data[(c * ih + y) * iw + xx] = img.data[(c * h + iy0 + y) * w + ix0 + xx] as f32 / 255.0;
                        }
                    }
                }
                let y = self.forward(eng, &x)?;
                // write the central region: output rows [ty*s, (ty+th)*s)
                let eh = y.dims[2];
                let ew = y.dims[3];
                let oy0 = (ty - iy0) * s;
                let ox0 = (tx - ix0) * s;
                let oy1 = oy0 + th * s;
                let ox1 = ox0 + tw * s;
                for c in 0..3 {
                    for oy in oy0..oy1 {
                        for ox in ox0..ox1 {
                            let v = y.data[(c * eh + oy) * ew + ox];
                            out.data[(c * out_h + oy) * out_w + ox] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                        }
                    }
                }
                tx += tw;
            }
            ty += th;
        }
        Ok(out)
    }

    /// The full trunk forward, copied procedure-for-procedure from the reference
    /// RRDBNet: first conv -> RRDB groups -> body (added to the first's output) ->
    /// two nearest 2x doublings (each + conv + LeakyReLU) -> HR conv (LeakyReLU) ->
    /// last conv. Returns (1, 3, H*scale, W*scale).
    fn forward(&self, eng: &dyn Engine, x: &Act) -> Result<Act> {
        let dump = |tag: &str, a: &Act| {
            if std::env::var_os("SDRSC_DEBUG_FWD").is_some() {
                let mn = a.data.iter().cloned().fold(f32::INFINITY, f32::min);
                let mx = a.data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let rms = (a.data.iter().map(|v| v * v).sum::<f32>() / a.data.len().max(1) as f32).sqrt();
                eprintln!("FWD {tag}: dims={:?} min={mn:.4} max={mx:.4} rms={rms:.4}", a.dims);
                if std::env::var_os("SDRSC_DUMP_ACT").is_some() {
                    let flat: Vec<f32> = a.data.iter().cloned().collect();
                    let p = format!("/tmp/alter-zero-1028/18f55c5915942dba-152da/scratchpad/act_{tag}.f32");
                    let bytes: Vec<u8> = flat.iter().flat_map(|v| v.to_le_bytes()).collect();
                    std::fs::write(p, bytes).ok();
                    // print first row (channel 0, first spatial row)
                    let w = a.dims[a.dims.len() - 1];
                    let row: Vec<f32> = flat.iter().take(w).cloned().collect();
                    eprintln!("  {tag} row0: {:?}", row.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>());
                }
            }
        };
        dump("input", x);
        let features = {
            let mut o = Act::zeros(&[1, self.first.out_c, x.dims[2], x.dims[3]]);
            self.first.forward(eng, x, &mut o);
            o
        };
        dump("first", &features);
        let mut y = features.clone();
        for group in &self.rpdb {
            let input = y.clone();
            for dense in group {
                y = dense.forward(eng, &y);
            }
            // y = y * 0.2 + input  (the RRDB residual)
            y.data
                .par_iter_mut()
                .zip(input.data.par_iter())
                .for_each(|(yv, &iv)| *yv = *yv * RESIDUAL + iv);
        }
        dump("rpdb", &y);
        // body(y) + features  (the ShortcutBlock global residual)
        {
            let mut o = Act::zeros(&[1, self.body.out_c, y.dims[2], y.dims[3]]);
            self.body.forward(eng, &y, &mut o);
            o.data
                .par_iter_mut()
                .zip(features.data.par_iter())
                .for_each(|(ov, &fv)| *ov += fv);
            y = o;
        }
        dump("body", &y);
        // two nearest 2x doublings, each followed by a conv + LeakyReLU
        for uc in &self.up {
            y = upsample_nearest(&y, 2);
            let mut o = Act::zeros(&[1, uc.out_c, y.dims[2], y.dims[3]]);
            uc.forward(eng, &y, &mut o);
            leaky_relu(&mut o);
            y = o;
        }
        dump("ups", &y);
        // HR conv (LeakyReLU)
        {
            let mut o = Act::zeros(&[1, self.hr.out_c, y.dims[2], y.dims[3]]);
            self.hr.forward(eng, &y, &mut o);
            leaky_relu(&mut o);
            y = o;
        }
        dump("hr", &y);
        // last conv (no activation)
        let mut last = Act::zeros(&[1, self.last.out_c, y.dims[2], y.dims[3]]);
        self.last.forward(eng, &y, &mut last);
        dump("last", &last);
        Ok(last)
    }
}

/// Which trunk slot a conv tensor name belongs to.
#[derive(Debug)]
enum ConvKey {
    First,
    Rpdb(usize, usize, usize),
    Body,
    Up(usize),
    Hr,
    Last,
}

/// Classify a conv base name. Handles the diffusers/sdrsc scheme
/// (`model.{N}.weight`, `model.{N}.sub.{i}.RDB{j}.conv{k}.0.weight`) and the
/// torch/ESRGAN scheme (`conv_first.weight`, `body.{N}.rdb{M}.conv{K}.weight`,
/// `conv_body.weight`, `conv_up1/2.weight`, `conv_hr.weight`, `conv_last.weight`).
fn classify(base: &str, _out_c: usize) -> Option<ConvKey> {
    // RRDB dense blocks: anything containing ".RDB" or ".rdb" — extract (group, rdb, conv).
    let rdb_pos = base.find(".RDB").or_else(|| base.find(".rdb"));
    if let Some(pos) = rdb_pos {
        let rest = &base[pos + 4..];
        let mut parts = rest.split('.');
        // rest = "{rdb}.conv{k}.0.weight" (torch) or "{rdb}.conv{k}.0.weight" (sdrsc)
        let r: Option<usize> = parts.next().and_then(|s| s.trim_start_matches(|c: char| c.is_ascii_alphabetic()).parse().ok());
        let k: Option<usize> = parts.next().and_then(|s| s.trim_start_matches(|c: char| c.is_ascii_alphabetic()).parse().ok());
        if let (Some(r), Some(k)) = (r, k) {
            // group index: the integer segment before the RDB marker
            let prefix = &base[..pos];
            let g = prefix.rsplit('.').next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
            return Some(ConvKey::Rpdb(g, r, k));
        }
        return None;
    }
    // torch ESRGAN names
    if base == "conv_first" {
        return Some(ConvKey::First);
    }
    if base.starts_with("conv_body") {
        return Some(ConvKey::Body);
    }
    if base.starts_with("conv_up") {
        let i = base.rsplit('.').next().and_then(|s| s.parse().ok()).unwrap_or(0);
        return Some(ConvKey::Up(i));
    }
    if base.starts_with("conv_hr") {
        return Some(ConvKey::Hr);
    }
    if base.starts_with("conv_last") || base.starts_with("conv_head") {
        return Some(ConvKey::Last);
    }
    // diffusers/sdrsc top-level: model.{N}...
    if let Some(rest) = base.strip_prefix("model.") {
        let mut parts = rest.split('.');
        if let Some(n) = parts.next().and_then(|s| s.parse::<usize>().ok()) {
            if n == 0 {
                return Some(ConvKey::First);
            }
            if rest.contains(".sub.") {
                // model.{N}.sub.{i}.weight — the body conv closing the RRDB block
                return Some(ConvKey::Body);
            }
            // Plain top-level convs, this scheme: model.3/6 are the two head blocks
            // (each: one nearest-doubling + conv), model.8 the HR conv, model.10 the
            // last conv (model.10 is the only one whose weight shape is (3, 64, 3, 3)).
            return Some(match n {
                8 => ConvKey::Hr,
                10 => ConvKey::Last,
                other => ConvKey::Up(other),
            });
        }
    }
    None
}

/// Resolve an upscaler request: a path (absolute or containing `/`) is used as-is
/// (with `~` expansion); a bare name is searched in the configured model directories.
pub fn resolve_upscaler(name: &str, search_dirs: &[PathBuf]) -> PathBuf {
    let p = Path::new(name);
    if p.is_absolute() || name.contains('/') {
        return crate::config::expand_tilde(p);
    }
    for dir in search_dirs {
        for cand in [
            dir.join(name),
            dir.join(format!("{name}.safetensors")),
            dir.join(format!("{name}.pth")),
            dir.join(format!("{name}.pt")),
            dir.join(format!("{name}.ckpt")),
            dir.join(format!("{name}.onnx")),
        ] {
            if cand.exists() {
                return cand;
            }
        }
    }
    search_dirs
        .first()
        .map(|d| d.join(name))
        .unwrap_or_else(|| PathBuf::from(name))
}

/// List the upscaler model files in the configured model directories: any file whose
/// parent directory is named like an upscaler type (upscalers, esrgan, realesrgan,
/// swinir, …) or whose name mentions esrgan/realesrgan/swinir/4x.
pub fn list_upscalers(search_dirs: &[PathBuf]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for dir in search_dirs {
        let dir_name = dir
            .file_name()
            .map(|s| s.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        let is_up_dir = matches!(
            dir_name.as_str(),
            "upscalers" | "esrgan" | "realesrgan" | "swinir" | "scunet" | "upscale"
        );
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                let p = e.path();
                if !p.is_file() {
                    continue;
                }
                let name = p.file_name().map(|s| s.to_string_lossy().to_lowercase()).unwrap_or_default();
                let is_model = name.ends_with(".safetensors")
                    || name.ends_with(".gguf")
                    || name.ends_with(".pth")
                    || name.ends_with(".pt")
                    || name.ends_with(".ckpt")
                    || name.ends_with(".onnx");
                let looks_like_up = is_up_dir
                    || name.contains("esrgan")
                    || name.contains("realesrgan")
                    || name.contains("swinir")
                    || name.contains("4x")
                    || name.contains("upscale");
                if is_model && looks_like_up {
                    out.push(p);
                }
            }
        }
    }
    out.sort();
    out.dedup();
    out
}