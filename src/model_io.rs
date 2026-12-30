//! Weight loading: GGUF tensors -> dequantized f32 `Weight`s, plus the run context and generator glue.

use crate::args::Args;
use crate::gguf::{GgufFile, TensorRef, Type};
use crate::ops::{CpuEngine, Engine, Weight};
use crate::safetensors::SafetensorsFile;
use anyhow::{Result, bail, ensure};
use std::path::Path;

/// An open model file: GGUF (this project's native format) or safetensors (what the A1111/diffusers
/// world ships). Both expose the same tensor interface, so the model code is format-agnostic; the
/// checkpoint tensor names (`model.diffusion_model.*`, `cond_stage_model.transformer.*`,
/// `first_stage_model.*`) are the raw diffusers keys in both formats.
///
/// Owned (not borrowed): `generate_from_args` opens one and passes `&ModelFile` down.
pub enum ModelFile {
    Gguf(GgufFile),
    Safetensors(SafetensorsFile),
    Pth(crate::pth::PthFile),
}

impl ModelFile {
    /// Open by extension: `.safetensors` -> the safetensors reader, `.pth`/`.pt` ->
    /// the torch pickle reader, anything else -> the GGUF reader.
    pub fn open(path: &Path) -> Result<Self> {
        let ext = path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase());
        match ext.as_deref() {
            Some("safetensors") => Ok(ModelFile::Safetensors(SafetensorsFile::open(path)?)),
            Some("pth") | Some("pt") => Ok(ModelFile::Pth(crate::pth::PthFile::open(path)?)),
            _ => Ok(ModelFile::Gguf(GgufFile::open(path)?)),
        }
    }
    pub fn get(&self, name: &str) -> Option<TensorRef<'_>> {
        match self {
            ModelFile::Gguf(g) => g.get(name),
            ModelFile::Safetensors(s) => s.get(name),
            ModelFile::Pth(p) => p.get(name),
        }
    }
    pub fn require(&self, name: &str) -> Result<TensorRef<'_>> {
        match self {
            ModelFile::Gguf(g) => g.require(name),
            ModelFile::Safetensors(s) => s.require(name),
            ModelFile::Pth(p) => p.require(name),
        }
    }
    pub fn has(&self, name: &str) -> bool {
        match self {
            ModelFile::Gguf(g) => g.has(name),
            ModelFile::Safetensors(s) => s.has(name),
            ModelFile::Pth(p) => p.has(name),
        }
    }
    pub fn metadata_str(&self, key: &str) -> Option<&str> {
        match self {
            ModelFile::Gguf(g) => g.metadata_str(key),
            ModelFile::Safetensors(s) => s.metadata_str(key),
            ModelFile::Pth(p) => p.metadata_str(key),
        }
    }
    /// Iterate the tensor names (the model code probes names; order is unspecified).
    pub fn tensor_names(&self) -> Box<dyn Iterator<Item = &str> + '_> {
        match self {
            ModelFile::Gguf(g) => Box::new(g.tensors.keys().map(|s| s.as_str())),
            ModelFile::Safetensors(s) => Box::new(s.tensor_names()),
            ModelFile::Pth(p) => Box::new(p.tensor_names()),
        }
    }
}

/// Dequantize a GGUF/safetensors tensor to f32.
pub fn to_f32(t: &TensorRef<'_>) -> Result<Vec<f32>> {
    match t.info.ty {
        Type::F32 => Ok(t.as_f32().to_vec()),
        Type::F16 => Ok(t.as_f16().iter().map(|h| h.to_f32()).collect()),
        Type::BF16 => Ok(t.as_bf16().iter().map(|&b| bf16_to_f32(b)).collect()),
        Type::F64 => Ok(t.f32_view()),
        Type::Q4_0 => Ok(dequant_q4_0(t.data)),
        Type::Q8_0 => Ok(dequant_q8_0(t.data)),
        Type::Q4_K | Type::Q5_K | Type::Q6_K => {
            bail!("K-quant tensors ({:?}) not supported yet; re-quantize with Q4_0/Q8_0/F16", t.info.ty)
        }
    }
}

/// bfloat16 -> f32: the bits are the top half of the f32.
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Load a weight WITHOUT the (in, out) -> (out, in) transpose. Use for embedding tables and any
/// tensor whose "rows" are vocabulary items rather than output features (transposing those produces
/// a dims-product-sized garbage vector — the source of the multi-hour hangs).
/// Monotonic weight identity counter: every loaded Weight gets a unique id (the CUDA engine's
/// resident-cache key). Weights are loaded once per run, so usize is plenty.
static WEIGHT_ID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);

/// The next unique weight id. The CUDA engine's resident weight cache is keyed by `Weight::id`, so
/// EVERY distinct weight must get its own id — two weights sharing an id share one device buffer,
/// and a larger gemm then reads past the smaller buffer (CUDA_ERROR_ILLEGAL_ADDRESS).
pub fn next_weight_id() -> usize {
    WEIGHT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

pub fn load_weight_raw(file: &ModelFile, name: &str) -> Result<Weight> {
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
    Ok(Weight { rows, cols, data, id: WEIGHT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) })
}

pub fn load_weight(file: &ModelFile, name: &str) -> Result<Weight> {
    let t = file.require(name)?;
    let data = to_f32(&t)?;
    if std::env::var_os("SDRSC_DEBUG_WEIGHTS").is_some() {
        eprintln!("sdrsc: weight {name}: dims {:?} et {:?} data.len {} ", t.info.dims, t.info.ty, data.len());
    }
    let _ = &name;
    if std::env::var_os("SDRSC_DEBUG_WEIGHTS").is_some() {
        eprintln!("sdrsc: load_weight {name}: dims={:?} ty={:?} data.len={}", t.info.dims, t.info.ty, data.len());
    }
    // GGML convention: a Linear weight has ne0 = in-features (the reduction axis) FASTEST and
    // ne1 = out-features slowest, so the flat buffer is already `(out, in)` row-major with the
    // in-features contiguous — exactly the layout the engine gemm wants (`w[j * cols + i]`,
    // rows = out, cols = in). NO transpose. (The old code transposed the data, which turned every
    // linear into `x @ W` in the (in, out) orientation and corrupted the text encoder, UNet and VAE
    // alike — the "noise on every backend" root cause.)
    //
    // Embedding tables (token/position embedding) follow the same rule: ne0 = dim fastest,
    // ne1 = vocab/ctx slowest, so flat = row * dim + col and each token row is contiguous.
    let (rows, cols) = match t.info.dims.len() {
        0 => (1, data.len()),
        1 => (1, data.len().max(1)),
        2 => (t.info.dims[1] as usize, t.info.dims[0] as usize), // rows = out (ne1), cols = in (ne0)
        _ => {
            let cols = *t.info.dims.last().unwrap() as usize;
            (data.len() / cols, cols)
        }
    };
    let data = data;
    if std::env::var_os("SDRSC_DEBUG_WEIGHTS").is_some() {
        eprintln!("sdrsc: weight {name}: -> Weight rows={rows} cols={cols} len={}", data.len());
    }
    Ok(Weight { rows, cols, data, id: WEIGHT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) })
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
    /// CLIP text-encoder hidden dim (768 = SD1.x, 1024 = SD2.x). Set when the text
    /// encoder loads; drives the beta schedule family in the scheduler.
    clip_dim: Option<usize>,
    /// SDXL size-conditioning vector y (2816 = pooled 1280 + 3 x timestep_embedding(256)).
    /// None for non-SDXL models.
    sdxl_y: Option<Vec<f32>>,
}

impl RunContext {
    pub fn new(opt: Args) -> Result<Self> {
        let engine: Box<dyn Engine> = if opt.use_vulkan() {
            Box::new(crate::ops::VulkanEngine::new(0)?)
        } else if opt.use_cuda() {
            Box::new(crate::ops::CudaEngine::new(0)?)
        } else if opt.use_hip() {
            Box::new(crate::ops::HipEngine::new(0)?)
        } else if opt.use_gpu() {
            Box::new(crate::ops::L0Engine::new()?)
        } else {
            Box::new(CpuEngine)
        };
        Ok(RunContext { opt, engine, cond: None, uncond: None, clip_dim: None, sdxl_y: None })
    }
    pub fn set_clip_dim(&mut self, dim: usize) {
        self.clip_dim = Some(dim);
    }
    pub fn clip_dim(&self) -> Option<usize> {
        self.clip_dim
    }
    pub fn set_cond(&mut self, e: crate::tensor::Embeddings) {
        if let Ok(p) = std::env::var("SDRSC_DUMP_COND") {
            let bytes: Vec<u8> = e.data.iter().flat_map(|v| v.to_le_bytes()).collect();
            let _ = std::fs::write(format!("{}_cond", p), bytes);
        }
        self.cond = Some(e);
    }
    pub fn set_uncond(&mut self, e: crate::tensor::Embeddings) {
        if let Ok(p) = std::env::var("SDRSC_DUMP_COND") {
            let bytes: Vec<u8> = e.data.iter().flat_map(|v| v.to_le_bytes()).collect();
            let _ = std::fs::write(format!("{}_uncond", p), bytes);
        }
        self.uncond = Some(e);
    }
    pub fn cond(&self) -> Option<&crate::tensor::Embeddings> { self.cond.as_ref() }
    pub fn uncond(&self) -> Option<&crate::tensor::Embeddings> { self.uncond.as_ref() }
    pub fn set_sdxl_y(&mut self, y: Vec<f32>) { self.sdxl_y = Some(y); }
    pub fn sdxl_y(&self) -> Option<&[f32]> { self.sdxl_y.as_deref() }
}

/// The highest leading `<number>` of the auto-named output files in a directory
/// (`<number>-<ISO date>-<model>.jpg`), or 0 when there are none.
pub fn highest_output_number(dir: &Path) -> u64 {
    let mut max = 0u64;
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if let Some(num) = name.split('-').next().and_then(|p| p.parse::<u64>().ok()) {
                if name.contains('-') && num > max {
                    max = num;
                }
            }
        }
    }
    max
}

/// The number for the next auto-named output file: highest existing number + 1 (1-based).
pub fn next_output_number(dir: &Path) -> u64 {
    highest_output_number(dir) + 1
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