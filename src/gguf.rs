//! GGUF v3 reader: parse the header, mmap the file, expose tensors as `TensorRef`s.
//!
//! Layout (GGUF spec): magic "GGUF", uint32 version, uint64 tensor_count, uint64 kv count, KV pairs,
//! tensor infos (name, n-dims, element type, offset aligned to 32), then aligned data.

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Type {
    F32,
    F16,
    /// bfloat16: only occurs in safetensors files (the GGUF dialect this reader parses has no BF16);
    /// dequantized to f32 by a 16-bit left shift.
    BF16,
    /// float64: some merged safetensors checkpoints ship F64 tensors; narrowed to f32 on read.
    F64,
    Q4_0,
    Q8_0,
    Q4_K,
    Q5_K,
    Q6_K,
}

impl Type {
    pub fn bpp8(self) -> u32 {
        match self {
            Type::F32 => 32,
            Type::F16 => 16,
            Type::BF16 => 16,
            Type::F64 => 64,
            Type::Q4_0 => 4,
            Type::Q8_0 => 8,
            Type::Q4_K => 4,
            Type::Q5_K => 5,
            Type::Q6_K => 6,
        }
    }
    /// Bytes per value for the quantized types (the block packing: Q4_0 18B/32 values, Q8_0 34B/32).
    pub fn bytes_per_value(self) -> f64 {
        match self {
            Type::Q4_0 => 18.0 / 32.0,
            Type::Q8_0 => 34.0 / 32.0,
            other => other.bpp8() as f64 / 8.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: Type,
    pub offset: u64,
    pub align: u64,
}

impl TensorInfo {
    pub fn len(&self) -> usize {
        self.dims.iter().map(|&d| d as usize).product::<usize>().max(if self.dims.is_empty() { 1 } else { 0 })
    }
    pub fn nbytes(&self) -> usize {
        // Quantized types pack 32 values per block (Q4_0: 18B, Q8_0: 34B), so the byte count is
        // len * bytes_per_value, not len * bpp8 / 8.
        let bpv = self.ty.bytes_per_value();
        (self.len() as f64 * bpv).ceil() as usize
    }
}

#[derive(Debug, Clone)]
pub enum Value {
    U8(u32), I8(u32), U16(u32), I16(u32), U32(u32), I32(u32), F32(u32), Bool(bool), Str(Vec<u8>), Arr(),
}

/// A borrowed view onto one tensor's data inside the mmap.
pub struct TensorRef<'a> {
    pub info: TensorInfo,
    pub data: &'a [u8],
}

impl<'a> TensorRef<'a> {
    /// Interpret as f32 slice (quantized types are NOT dequantized here — see `ops::dequant_to_f32`).
    pub fn as_f32(&self) -> Vec<f32> {
        if self.info.ty != Type::F32 {
            return Vec::new();
        }
        bytemap(self.data)
    }
    pub fn as_f16(&self) -> Vec<half::f16> {
        if self.info.ty != Type::F16 {
            return Vec::new();
        }
        bytemap(self.data)
    }
    /// Interpret as bfloat16 (u16 bits); see `Type::BF16`.
    pub fn as_bf16(&self) -> Vec<u16> {
        if self.info.ty != Type::BF16 {
            return Vec::new();
        }
        bytemap(self.data)
    }
    /// A borrowed f32 view of the tensor, whatever its element type: F32 reinterprets, F16/BF16 widen.
    /// (The safetensors world ships F64 tensors — merge artifacts — which must be narrowed, not
    /// reinterpreted; `to_f32` handles the owned case, this covers the borrowed one.)
    pub fn f32_view(&self) -> Vec<f32> {
        match self.info.ty {
            Type::F32 => self.as_f32().to_vec(),
            Type::F16 => self.as_f16().iter().map(|h| h.to_f32()).collect(),
            Type::BF16 => self.as_bf16().iter().map(|&b| f32::from_bits((b as u32) << 16)).collect(),
            Type::F64 => {
                let mut out = Vec::with_capacity(self.data.len() / 8);
                for c in self.data.chunks_exact(8) {
                    out.push(f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32);
                }
                out
            }
            other => {
                // Quantized types pack 32 values per block; dequantize through the block decoders.
                let _ = other;
                Vec::new()
            }
        }
    }
}

/// Reinterpret a byte slice as `T`s. The slice is only zero-copy reinterpreted when it
/// starts aligned for `T`; safetensors places tensors back-to-back with no padding, so
/// an odd header length makes every tensor misaligned, and a misaligned `from_raw_parts`
/// is UB (and trips the debug UB checks). Misaligned data is copied through unaligned
/// reads instead.
fn bytemap<T: Copy>(b: &[u8]) -> Vec<T> {
    use std::mem::{align_of, size_of};
    let n = b.len() / size_of::<T>();
    if b.as_ptr().align_offset(align_of::<T>()) == 0 {
        // SAFETY: pointer is aligned for T; n * size_of::<T>() <= b.len() <= isize::MAX.
        unsafe { std::slice::from_raw_parts(b.as_ptr() as *const T, n).to_vec() }
    } else {
        // SAFETY: each read targets a fully in-bounds, but misaligned, T-sized range.
        (0..n)
            .map(|i| unsafe { std::ptr::read_unaligned(b.as_ptr().add(i * size_of::<T>()).cast::<T>()) })
            .collect()
    }
}

pub struct GgufFile {
    #[allow(dead_code)]
    map: Mmap,
    kv: HashMap<String, Value>,
    pub tensors: HashMap<String, TensorInfo>,
    data_base: u64,
    path: std::path::PathBuf,
}

fn rd_u32(b: &[u8], o: &mut usize) -> Result<u32> {
    ensure!(b.len() >= *o + 4, "eof in header");
    let v = u32::from_le_bytes(b[*o..*o + 4].try_into().unwrap());
    *o += 4;
    Ok(v)
}
fn rd_u64(b: &[u8], o: &mut usize) -> Result<u64> {
    ensure!(b.len() >= *o + 8, "eof in header");
    let v = u64::from_le_bytes(b[*o..*o + 8].try_into().unwrap());
    *o += 8;
    Ok(v)
}
fn rd_string(b: &[u8], o: &mut usize) -> Result<String> {
    let n = rd_u64(b, o)? as usize;
    ensure!(b.len() >= *o + n, "eof in string");
    let s = String::from_utf8_lossy(&b[*o..*o + n]).into_owned();
    *o += n;
    Ok(s)
}

fn rd_value(b: &[u8], o: &mut usize) -> Result<Value> {
    let t = rd_u32(b, o)?;
    Ok(match t {
        0 => Value::U8(rd_u32(b, o)?),
        1 => Value::I8(rd_u32(b, o)?),
        2 => Value::U16(rd_u32(b, o)?),
        3 => Value::I16(rd_u32(b, o)?),
        4 => Value::U32(rd_u32(b, o)?),
        5 => Value::I32(rd_u32(b, o)?),
        6 => {
            let v = u32::from_le_bytes(b[*o..*o + 4].try_into().unwrap());
            *o += 4;
            Value::F32(v)
        }
        7 => Value::Bool(rd_u32(b, o)? != 0),
        8 => Value::Str({
            let n = rd_u64(b, o)? as usize;
            ensure!(b.len() >= *o + n, "eof in str");
            let s = b[*o..*o + n].to_vec();
            *o += n;
            s
        }),
        // Array values (token-embed arrays etc.) are not needed by the diffusion pipeline;
        // skip them structurally: elem type, count, then count * elem size bytes.
        9 => {
            let et = rd_u32(b, o)?;
            let n = rd_u64(b, o)? as usize;
            let esz: usize = match et {
                0 | 7 => 1, 1 => 1, 2 | 3 => 2, 4 | 5 | 6 => 4, 10 => 4, 11 => 2,
                12 | 19 => 0, // quantized: skip not supported
                _ => bail!("gguf: unknown array elem type {et}"),
            };
            let skip = if esz == 0 { 0 } else { n * esz };
            ensure!(b.len() >= *o + skip, "eof in array");
            *o += skip;
            Value::Arr()
        }
        _ => bail!("gguf: unknown value type {t}"),
    })
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self> {
        let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let map = unsafe { Mmap::map(&f) }.context("mmap model")?;
        let mut o = 0usize;
        ensure!(map.len() >= 8 && &map[..4] == b"GGUF", "not a GGUF file");
        o = 4; // skip magic(4); the version field is read below
        let version = rd_u32(&map, &mut o)?;
        ensure!(version == 3, "unsupported GGUF version {version}");
        let n_tensors = rd_u64(&map, &mut o)?;
        let n_kv = rd_u64(&map, &mut o)?;
        eprintln!("sdrsc: gguf v{version}: {n_tensors} tensors, {n_kv} kv, header at {o}");

        let mut kv = HashMap::new();
        for _ in 0..n_kv {
            let k = rd_string(&map, &mut o)?;
            let v = rd_value(&map, &mut o)?;
            kv.insert(k, v);
        }

        let mut tensors = HashMap::new();
        for _ in 0..n_tensors {
            let name = rd_string(&map, &mut o)?;
            // gguf spec: n_dimensions is uint32, dimensions are uint64.
            let ndim = rd_u32(&map, &mut o)?;
            let mut dims = Vec::with_capacity(ndim as usize);
            for _ in 0..ndim {
                dims.push(rd_u64(&map, &mut o)?);
            }
            let et = rd_u32(&map, &mut o)?;
            if et as u64 == 0xFFFFFFFF_FFFFFFFF || et > 30 {
                eprintln!("sdrsc: et {et} out of range at tensor offset {o} (name {name})");
            }
            let ty = match et {
                0 => Type::F32,
                1 => Type::F16,
                2 => Type::Q4_0,
                8 => Type::Q8_0,
                10 => Type::Q4_K,
                11 => Type::Q5_K, // note: real et numbering per gguf spec
                12 => Type::Q6_K,
                other => bail!("gguf: unknown tensor type {other} for {name}"),
            };
            let offset = rd_u64(&map, &mut o)?;
            // NOTE: no per-tensor align field in this dialect (verified against the file: the next
            // record's name-length follows the offset directly).
            tensors.insert(
                name.clone(),
                TensorInfo { name, dims, ty, offset, align: 32 },
            );
        }
        let data_base = o as u64;
        // GGUF aligns the data section to the max tensor alignment (typically 32).
        let data_base = (data_base + 31) & !31;
        Ok(Self { map, kv, tensors, data_base, path: path.to_path_buf() })
    }

    pub fn get(&self, name: &str) -> Option<TensorRef<'_>> {
        let info = self.tensors.get(name)?;
        let start = (self.data_base + info.offset) as usize;
        let end = start + info.nbytes();
        let data = self.map.get(start..end)?;
        Some(TensorRef { info: info.clone(), data })
    }
    pub fn require(&self, name: &str) -> Result<TensorRef<'_>> {
        self.get(name).with_context(|| format!("missing tensor {name} in {}", self.path.display()))
    }
    pub fn metadata_str(&self, key: &str) -> Option<&str> {
        match self.kv.get(key) {
            Some(Value::Str(s)) => Some(std::str::from_utf8(s).ok()?),
            _ => None,
        }
    }
    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }
}