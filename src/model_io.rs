//! Weight loading: GGUF tensors -> dequantized f32 `Weight`s, plus the run context and generator glue.

use crate::args::Args;
use crate::gguf::{GgufFile, TensorRef, Type};
use crate::ops::{CpuEngine, Engine, Weight};
use anyhow::{Result, bail, ensure};
use std::path::Path;

/// Dequantize a GGUF tensor to f32.
pub fn to_f32(t: &TensorRef<'_>) -> Result<Vec<f32>> {
    match t.info.ty {
        Type::F32 => Ok(t.as_f32().to_vec()),
        Type::F16 => Ok(t.as_f16().iter().map(|h| h.to_f32()).collect()),
        Type::Q4_0 => Ok(dequant_q4_0(t.data)),
        Type::Q8_0 => Ok(dequant_q8_0(t.data)),
        Type::Q4_K | Type::Q5_K | Type::Q6_K => {
            bail!("K-quant tensors ({:?}) not supported yet; re-quantize with Q4_0/Q8_0/F16", t.info.ty)
        }
    }
}

/// Load a weight WITHOUT the (in, out) -> (out, in) transpose. Use for embedding tables and any
/// tensor whose "rows" are vocabulary items rather than output features (transposing those produces
/// a dims-product-sized garbage vector — the source of the multi-hour hangs).
pub fn load_weight_raw(file: &GgufFile, name: &str) -> Result<Weight> {
    let t = file.require(name)?;
    let data = to_f32(&t)?;
    let (rows, cols) = match t.info.dims.len() {
        0 => (1, data.len()),
        1 => (1, data.len().max(1)),
        2 => (t.info.dims[0] as usize, t.info.dims[1] as usize),
        _ => {
            let cols = *t.info.dims.last().unwrap() as usize;
            (data.len() / cols, cols)
        }
    };
    Ok(Weight { rows, cols, data })
}

pub fn load_weight(file: &GgufFile, name: &str) -> Result<Weight> {
    let t = file.require(name)?;
    let data = to_f32(&t)?;
    if std::env::var_os("SDRSC_DEBUG_WEIGHTS").is_some() {
        eprintln!("sdrsc: weight {name}: dims {:?} et {:?} data.len {} ", t.info.dims, t.info.ty, data.len());
    }
    let (rows, cols) = match t.info.dims.len() {
        0 => (1, data.len()),
        1 => (1, data.len().max(1)),
        2 => (t.info.dims[1] as usize, t.info.dims[0] as usize),
        _ => {
            let cols = *t.info.dims.last().unwrap() as usize;
            (data.len() / cols, cols)
        }
    };
    // torch Linear stores (in, out); the engine's gemm wants (out, in) row-major -> transpose.
    let data = if t.info.dims.len() == 2 {
        let (din, dout) = (t.info.dims[0] as usize, t.info.dims[1] as usize);
        // Transpose (din, dout) -> (dout, din). Guard against a dims/data mismatch (some GGUFs
        // report logical dims that differ from the packed byte count).
        let mut out = vec![0.0f32; data.len()];
        let n = data.len();
        if din * dout == n {
            for r in 0..din {
                for c in 0..dout {
                    out[c * din + r] = data[r * dout + c];
                }
            }
        } else {
            // dims/data mismatch (quantized packing): transpose using the DATA's implied shape.
            let rows = n / dout.max(1);
            let mut out2 = vec![0.0f32; n];
            for r in 0..rows {
                for c in 0..dout {
                    out2[c * rows + r] = data[r * dout + c];
                }
            }
            out = out2;
        }
        out
    } else {
        data
    };
    Ok(Weight { rows, cols, data })
}

fn transpose2(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    // data is (rows, cols) row-major; out is (cols, rows) row-major.
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = data[r * cols + c];
        }
    }
    out
}

/// llama.cpp block_q4_0: 18 bytes per 32 values (f16 scale + 16 packed nibbles).
fn dequant_q4_0(data: &[u8]) -> Vec<f32> {
    let nblocks = data.len() / 18;
    let mut out = Vec::with_capacity(nblocks * 32);
    for b in 0..nblocks {
        let blk = &data[b * 18..(b + 1) * 18];
        let scale = half::f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
        for i in 0..16 {
            let byte = blk[2 + i];
            let lo = (byte & 0x0f) as f32;
            let hi = (byte >> 4) as f32;
            out.push((lo - 8.0) * scale);
            out.push((hi - 8.0) * scale);
        }
    }
    out
}

/// llama.cpp block_q8_0: 34 bytes per 32 values (f16 scale + 32 int8).
fn dequant_q8_0(data: &[u8]) -> Vec<f32> {
    let nblocks = data.len() / 34;
    let mut out = Vec::with_capacity(nblocks * 32);
    for b in 0..nblocks {
        let blk = &data[b * 34..(b + 1) * 34];
        let scale = half::f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
        for i in 0..32 {
            out.push((blk[2 + i] as i8) as f32 * scale);
        }
    }
    out
}

/// Shared runtime state for one generation run.
pub struct RunContext {
    pub opt: Args,
    pub engine: Box<dyn Engine>,
    cond: Option<crate::tensor::Embeddings>,
    uncond: Option<crate::tensor::Embeddings>,
}

impl RunContext {
    pub fn new(opt: Args) -> Result<Self> {
        let engine: Box<dyn Engine> = if opt.use_vulkan() {
            Box::new(crate::ops::VulkanEngine::new(0)?)
        } else if opt.use_gpu() {
            Box::new(crate::ops::L0Engine::new()?)
        } else {
            Box::new(CpuEngine)
        };
        Ok(RunContext { opt, engine, cond: None, uncond: None })
    }
    pub fn set_cond(&mut self, e: crate::tensor::Embeddings) {
        self.cond = Some(e);
    }
    pub fn set_uncond(&mut self, e: crate::tensor::Embeddings) {
        self.uncond = Some(e);
    }
    pub fn cond(&self) -> Option<&crate::tensor::Embeddings> { self.cond.as_ref() }
    pub fn uncond(&self) -> Option<&crate::tensor::Embeddings> { self.uncond.as_ref() }
}

/// Save an RGB image (png by extension).
pub fn save_image(img: &crate::tensor::RgbImage, path: &Path) -> Result<()> {
    use image::{ImageBuffer, Rgb};
    let buf: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_raw(img.w, img.h, img.data.clone()).ok_or_else(|| anyhow::anyhow!("image shape"))?;
    match path.extension().and_then(|e| e.to_str()) {
        Some("jpg") | Some("jpeg") => buf.save(path)?,
        _ => buf.save(path)?, // png default; image crate picks by extension
    }
    ensure!(path.exists(), "image not written");
    Ok(())
}