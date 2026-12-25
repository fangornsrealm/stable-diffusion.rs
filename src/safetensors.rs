//! safetensors reader: the format the diffusers/A1111 checkpoint world ships in, so the pipeline can
//! consume `.safetensors` files directly instead of requiring a GGUF conversion.
//!
//! Layout (https://safetensors.dev): little-endian u64 header length, the header JSON
//! (`{"<name>": {"dtype": "...", "shape": [...], "data_offsets": [start, end]}, "__metadata__": {...}}`),
//! then the raw little-endian tensor data concatenated in header order. Tensors are exposed as the same
//! `TensorRef`s the GGUF reader produces, so the model code does not know which format it read.
//!
//! Supported dtypes: F64/F32/F16/BF16 (BF16 -> f32 by a 16-bit left shift). The GGUF quantized types
//! (Q4_0/Q8_0/...) do not occur in safetensors files.

use crate::gguf::{TensorInfo, TensorRef, Type};
use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// One entry of the safetensors header, as parsed.
#[derive(Debug, Clone)]
pub struct StTensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub start: u64,
    pub end: u64,
}

impl StTensor {
    pub fn info(&self) -> TensorInfo {
        TensorInfo {
            name: self.name.clone(),
            dims: self.shape.clone(),
            ty: st_dtype_to_type(&self.dtype).unwrap_or_else(|| {
                // Unreachable: `open` validates every dtype before a TensorRef can be built.
                panic!("safetensors dtype {:?} (tensor {}) is not supported: only F64/F32/F16/BF16", self.dtype, self.name)
            }),
            offset: self.start,
            align: 1,
        }
    }
}

/// Map a safetensors dtype name onto the pipeline's `Type`. Only the float types occur in checkpoints;
/// `open` rejects anything else up front, so the `None` branch is unreachable in practice.
pub fn st_dtype_to_type(dtype: &str) -> Option<Type> {
    match dtype.to_ascii_uppercase().as_str() {
        "F64" | "DOUBLE" => Some(Type::F64),
        "F32" | "FLOAT" => Some(Type::F32),
        "F16" | "HALF" => Some(Type::F16),
        "BF16" => Some(Type::BF16),
        _ => None,
    }
}

/// An open safetensors file: the mmap'd data section plus the parsed header.
pub struct SafetensorsFile {
    map: Mmap,
    /// Tensor data starts here in `map` (8 + header length, no padding in the format).
    data_base: u64,
    tensors: HashMap<String, TensorInfo>,
    order: Vec<StTensor>,
    metadata: HashMap<String, String>,
    path: PathBuf,
}

impl SafetensorsFile {
    pub fn open(path: &Path) -> Result<Self> {
        let mut f = std::fs::File::options().read(true).open(path)
            .with_context(|| format!("open {}", path.display()))?;
        let mut len_buf = [0u8; 8];
        use std::io::Read;
        f.read_exact(&mut len_buf).context("read safetensors header length")?;
        let hlen = u64::from_le_bytes(len_buf) as usize;
        // Sanity: a header over 64 MiB would mean a corrupt file (real ones are a few hundred KB).
        ensure!(hlen > 0 && hlen < (64 << 20), "implausible safetensors header length {hlen}");
        let mut hdr = vec![0u8; hlen];
        f.read_exact(&mut hdr).context("read safetensors header")?;
        let map = unsafe { Mmap::map(&f) }.context("mmap safetensors")?;
        let data_base = 8 + hlen as u64;

        let header: serde_json::Value =
            serde_json::from_slice(&hdr).context("parse safetensors header JSON")?;
        let obj = header.as_object().context("safetensors header is not a JSON object")?;
        let mut tensors = HashMap::new();
        let mut order = Vec::new();
        let mut metadata = HashMap::new();
        for (name, v) in obj {
            if name == "__metadata__" {
                if let Some(m) = v.as_object() {
                    for (k, val) in m {
                        if let Some(s) = val.as_str() {
                            metadata.insert(k.clone(), s.to_string());
                        }
                    }
                }
                continue;
            }
            let o = v.as_object().with_context(|| format!("tensor {name} header is not an object"))?;
            let dtype = o.get("dtype").and_then(|d| d.as_str()).context("tensor dtype")?;
            let shape: Vec<u64> = o.get("shape").and_then(|s| s.as_array()).context("tensor shape")?
                .iter().map(|d| d.as_u64()).collect::<Option<Vec<u64>>>()
                .context("tensor shape values")?;
            let offs = o.get("data_offsets").and_then(|s| s.as_array()).context("tensor data_offsets")?;
            ensure!(offs.len() == 2, "tensor {name}: data_offsets must have 2 entries");
            let start = offs[0].as_u64().context("data_offsets start")?;
            let end = offs[1].as_u64().context("data_offsets end")?;
            ensure!(start <= end, "tensor {name}: data_offsets out of order");
            ensure!(
                st_dtype_to_type(dtype).is_some(),
                "tensor {name}: unsupported safetensors dtype {dtype:?} (only F64/F32/F16/BF16)"
            );
            let st = StTensor { name: name.clone(), dtype: dtype.to_string(), shape, start, end };
            tensors.insert(name.clone(), st.info());
            order.push(st);
        }
        ensure!(!tensors.is_empty(), "safetensors file has no tensors");
        // Every tensor must fit the file: the data section is exactly max(end) bytes (no trailing pad
        // in the format, but be strict anyway).
        let max_end = order.iter().map(|t| t.end).max().unwrap_or(0);
        ensure!(data_base + max_end <= map.len() as u64, "safetensors data section runs past EOF");
        Ok(SafetensorsFile { map, data_base, tensors, order, metadata, path: path.to_path_buf() })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Iterate the tensor names (the model code probes names; order is unspecified).
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.order.iter().map(|t| t.name.as_str())
    }

    pub fn get(&self, name: &str) -> Option<TensorRef<'_>> {
        let st = self.order.iter().find(|t| t.name == name)?;
        let start = (self.data_base + st.start) as usize;
        let end = (self.data_base + st.end) as usize;
        let data = self.map.get(start..end)?;
        Some(TensorRef { info: st.info(), data })
    }

    pub fn require(&self, name: &str) -> Result<TensorRef<'_>> {
        self.get(name).with_context(|| format!("missing tensor {name} in {}", self.path.display()))
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn metadata_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).map(|s| s.as_str())
    }
}