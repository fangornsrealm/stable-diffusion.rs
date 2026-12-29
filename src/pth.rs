//! Minimal reader for torch `.pth` checkpoints (the ESRGAN/RealESRGAN/SwinIR world).
//!
//! Supports the subset these upscaler checkpoints use: zip containers
//! (`archive/data.pkl` + `archive/data/<storage-id>` raw little-endian f32 buffers)
//! and pickle protocol 2 with an `OrderedDict`/`dict` of str -> tensor. Tensors are
//! recognised by the `torch._utils._rebuild_tensor_v2` / `_rebuild_tensor` globals:
//! a tensor's value is the tuple `(storage_key, storage_offset, size, ...)` — the
//! storage key arrives as its own string frame (or PERSIVE id) just before the tuple.
//! Everything else (legacy non-zip pickles, protobuf containers, quantized tensors)
//! is rejected with a clear error rather than misparsed.

use crate::gguf::{TensorInfo, TensorRef, Type};
use anyhow::{Result, bail, ensure};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// One tensor of a .pth checkpoint: shape + the raw little-endian f32 data.
#[derive(Clone)]
pub struct PthTensor {
    pub name: String,
    pub shape: Vec<u64>,
    pub data: Vec<u8>,
}

impl PthTensor {
    pub fn info(&self) -> TensorInfo {
        TensorInfo { name: self.name.clone(), dims: self.shape.clone(), ty: Type::F32, offset: 0, align: 4 }
    }
}

/// An open .pth file exposing the same tensor interface as the other readers.
pub struct PthFile {
    tensors: Vec<PthTensor>,
    index: HashMap<String, usize>,
    path: PathBuf,
}

impl PthFile {
    pub fn open(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let tensors = if bytes.starts_with(b"PK") {
            read_zip_pth(&bytes)?
        } else {
            bail!(
                "{}: legacy (non-zip) torch pickles are not supported; re-save with \
                 torch.save(..., _use_new_zipfile_serialization=True)",
                path.display()
            );
        };
        ensure!(!tensors.is_empty(), "{} contains no tensors", path.display());
        let mut index = HashMap::new();
        for (i, t) in tensors.iter().enumerate() {
            index.insert(t.name.clone(), i);
        }
        Ok(PthFile { tensors, index, path: path.to_path_buf() })
    }
    pub fn get(&self, name: &str) -> Option<TensorRef<'_>> {
        let t = self.tensors.get(*self.index.get(name)?)?;
        Some(TensorRef { info: t.info(), data: &t.data })
    }
    pub fn require(&self, name: &str) -> Result<TensorRef<'_>> {
        self.get(name)
            .ok_or_else(|| anyhow::anyhow!("missing tensor {name} in {}", self.path.display()))
    }
    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.iter().map(|t| t.name.as_str())
    }
    pub fn metadata_str(&self, _key: &str) -> Option<&str> {
        None
    }
}

/// Unpack the zip container and parse the pickle stream.
///
/// The local file headers of torch-written zips carry zero sizes (data descriptors
/// follow each entry), so the entry table is read from the CENTRAL directory
/// (`PK\x01\x02`), whose offsets/sizes are authoritative.
fn read_zip_pth(bytes: &[u8]) -> Result<Vec<PthTensor>> {
    use flate2::read::DeflateDecoder;
    use std::io::Read;
    let eocd = (0..bytes.len())
        .rev()
        .find(|&i| i + 4 <= bytes.len() && &bytes[i..i + 4] == b"PK\x05\x06")
        .ok_or_else(|| anyhow::anyhow!("not a zip file (no EOCD)"))?;
    let cd_size = u32::from_le_bytes([bytes[eocd + 12], bytes[eocd + 13], bytes[eocd + 14], bytes[eocd + 15]]) as usize;
    let cd_off = u32::from_le_bytes([bytes[eocd + 16], bytes[eocd + 17], bytes[eocd + 18], bytes[eocd + 19]]) as usize;
    ensure!(cd_off + cd_size <= bytes.len(), "zip central directory runs past EOF");
    let mut entries: Vec<(String, Vec<u8>)> = Vec::new();
    let mut i = cd_off;
    let end = cd_off + cd_size;
    while i + 46 <= end {
        if &bytes[i..i + 4] != b"PK\x01\x02" {
            break;
        }
        let method = u16::from_le_bytes([bytes[i + 10], bytes[i + 11]]);
        let csize = u32::from_le_bytes([bytes[i + 20], bytes[i + 21], bytes[i + 22], bytes[i + 23]]) as usize;
        let nlen = u16::from_le_bytes([bytes[i + 28], bytes[i + 29]]) as usize;
        let elen = u16::from_le_bytes([bytes[i + 30], bytes[i + 31]]) as usize;
        let clen = u16::from_le_bytes([bytes[i + 32], bytes[i + 33]]) as usize;
        let lho = u32::from_le_bytes([bytes[i + 42], bytes[i + 43], bytes[i + 44], bytes[i + 45]]) as usize;
        ensure!(i + 46 + nlen <= bytes.len(), "zip central header truncated");
        let name = String::from_utf8_lossy(&bytes[i + 46..i + 46 + nlen]).into_owned();
        // the local header repeats the name/extra lengths; the data follows it
        ensure!(lho + 30 <= bytes.len(), "zip local header for {name} truncated");
        let lnlen = u16::from_le_bytes([bytes[lho + 26], bytes[lho + 27]]) as usize;
        let lelen = u16::from_le_bytes([bytes[lho + 28], bytes[lho + 29]]) as usize;
        let data_start = lho + 30 + lnlen + lelen;
        ensure!(data_start + csize <= bytes.len(), "zip entry {name} truncated");
        let raw = &bytes[data_start..data_start + csize];
        let data = match method {
            0 => raw.to_vec(),
            8 => {
                let mut out = Vec::new();
                DeflateDecoder::new(raw).read_to_end(&mut out)?;
                out
            }
            m => bail!("zip entry {name}: unsupported compression method {m}"),
        };
        entries.push((name, data));
        i += 46 + nlen + elen + clen;
    }
    ensure!(!entries.is_empty(), "zip central directory has no entries");
    if std::env::var_os("SDRSC_DEBUG").is_some() {
        eprintln!("sdrsc: zip entries: {:?}", entries.iter().map(|(n, d)| (n.clone(), d.len())).collect::<Vec<_>>());
    }
    let pkl = entries
        .iter()
        .find(|(n, _)| n.ends_with("data.pkl"))
        .map(|(_, d)| d.clone())
        .ok_or_else(|| anyhow::anyhow!("not a torch zip checkpoint (no data.pkl)"))?;
    // torch names the storage buffers `archive/data/<id>`; the pickle references
    // them by their id (the buffer's own basename).
    let storages: HashMap<String, &[u8]> = entries
        .iter()
        .filter(|(n, _)| n.starts_with("archive/data/"))
        .map(|(n, d)| (n.rsplit('/').next().unwrap_or("").to_string(), d.as_slice()))
        .collect();
    parse_pickle(&pkl, &storages)
}

// ---------------------------------------------------------------------------
// Pickle protocol 2 stream parser (tensor extraction only)
// ---------------------------------------------------------------------------

struct Pickle<'a> {
    d: &'a [u8],
    pos: usize,
    storages: HashMap<String, &'a [u8]>,
    out: Vec<PthTensor>,
    /// most recent string value (a tensor name, a class name, or a storage key)
    last_str: String,
    /// ints seen since the last string (a tensor's size list)
    ints: Vec<u64>,
    /// the class name of the GLOBAL whose REDUCE is pending
    pending_class: String,
    /// the tensor name (the string frame before the rebuild tuple)
    tensor_name: String,
    /// the storage key (the first string/PERSIVE frame inside the rebuild tuple)
    tensor_key: String,
    /// true while inside the argument tuple of a _rebuild_tensor* call
    in_rebuild_tuple: bool,
    /// the storage keys seen inside the current rebuild tuple (first = the tensor's)
    rebuild_keys: Vec<String>,
    /// memo entries that hold a storage key (for BINGET/GET references)
    memo_keys: Vec<String>,
}

fn parse_pickle(data: &[u8], storages: &HashMap<String, &[u8]>) -> Result<Vec<PthTensor>> {
    let mut p = Pickle {
        d: data,
        pos: 0,
        storages: storages.clone(),
        out: Vec::new(),
        last_str: String::new(),
        ints: Vec::new(),
        pending_class: String::new(),
        tensor_name: String::new(),
        tensor_key: String::new(),
        in_rebuild_tuple: false,
        rebuild_keys: Vec::new(),
        memo_keys: Vec::new(),
    };
    while p.pos < p.d.len() {
        let before = p.pos;
        p.value()?;
        ensure!(p.pos > before, "pickle parser stuck at {before}");
    }
    Ok(p.out)
}

impl<'a> Pickle<'a> {
    fn u8(&mut self) -> Result<u8> {
        let b = *self.d.get(self.pos).ok_or_else(|| anyhow::anyhow!("pickle truncated"))?;
        self.pos += 1;
        Ok(b)
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(self.pos + n <= self.d.len(), "pickle truncated");
        let s = &self.d[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn le(&mut self, n: usize) -> Result<u64> {
        let s = self.take(n)?;
        let mut b = [0u8; 8];
        b[..n].copy_from_slice(s);
        Ok(u64::from_le_bytes(b))
    }

    /// Parse one pickle value frame, tracking just enough state to pull the tensors
    /// out: string frames feed `last_str`, int frames feed `ints`, and a REDUCE of
    /// a `_rebuild_tensor*` global materialises a tensor from those.
    fn value(&mut self) -> Result<()> {
        let op = self.u8()?;
        match op {
            b'\x80' => {
                let _v = self.u8()?; // PROTO version
                Ok(())
            }
            b'.' => Ok(()), // STOP (ends the stream; the loop checks progress)
            // strings
            b'\x8c' | b'X' | b'\x8d' => {
                let n = match op {
                    b'\x8c' => self.u8()? as usize,
                    b'X' => self.le(4)? as usize,
                    _ => self.le(8)? as usize,
                };
                let s = String::from_utf8_lossy(self.take(n)?).into_owned();
                if !self.in_rebuild_tuple && self.tensor_name.is_empty() {
                    self.tensor_name = s.clone();
                }
                self.last_str = s;
                self.ints.clear();
                Ok(())
            }
            // ints
            b'K' => {
                let v = self.u8()? as u64;
                self.ints.push(v);
                Ok(())
            }
            b'\x8a' => {
                let v = self.le(1)?;
                self.ints.push(v);
                Ok(())
            }
            b'\x8b' | b'M' => {
                let v = self.le(2)?;
                self.ints.push(v);
                Ok(())
            }
            b'J' => {
                let v = self.le(4)?;
                self.ints.push(v);
                Ok(())
            }
            b'i' | b'I' => {
                let _ = self.le(4)?;
                Ok(())
            }
            // bools / floats: no payload to track
            b'\x88' | b'\x89' | b'\x86' | b'E' | b'D' => {
                match op {
                    b'\x86' => { let _ = self.le(4)?; }
                    b'E' | b'D' => { let _ = self.le(8)?; }
                    _ => {}
                }
                Ok(())
            }
            // memoization: record which memo entries hold storage keys
            b'q' => {
                let idx = self.u8()? as usize;
                self.set_memo_key(idx);
                Ok(())
            }
            b'h' => {
                // BINGET: a reference to a memoized value (often a storage key)
                let idx = self.u8()? as usize;
                if let Some(k) = self.memo_keys.get(idx).cloned() {
                    if self.in_rebuild_tuple {
                        self.rebuild_keys.push(k.clone());
                    }
                    self.last_str = k;
                    self.ints.clear();
                }
                Ok(())
            }
            b'j' => {
                let _ = self.le(4)?;
                Ok(())
            }
            b'r' => {
                let _ = self.le(4)?;
                Ok(())
            }
            // persistent storage id: torch writes the buffer's own name as the id
            b'Q' => {
                // BINPERSID: the payload is a 1-byte memo index; the persistent
                // id string itself was memoized before (it is the zip member's
                // basename).
                let idx = self.u8()? as usize;
                let key = self
                    .memo_keys
                    .get(idx)
                    .cloned()
                    .unwrap_or_else(|| self.last_str.clone());
                if self.storages.contains_key(&key) {
                    if self.in_rebuild_tuple {
                        self.rebuild_keys.push(key.clone());
                    }
                    self.last_str = key;
                    self.ints.clear();
                }
                Ok(())
            }
            // containers: skip their contents transparently
            b'(' => self.mark_tuple(),
            b')' => Ok(()), // EMPTY_TUPLE
            b']' | b'l' => self.list(),
            b'{' | b'}' | b'd' => self.dict(),
            b'u' | b's' | b'v' | b'e' => Ok(()), // SETITEMS / SETITEM / EMPTY_LIST terminator
            b't' => Ok(()), // TUPLE: closes the MARK tuple — the enclosing
                            // mark_tuple/list/dict loop consumes it as its terminator
            b'\x85' | b'\x90' | b'\x91' => Ok(()), // TUPLE1/2/3
            // legacy text-mode opcodes: skip their payloads
            b'O' | b'S' | b'P' | b'a' | b'_' => {
                let _ = self.string_frame()?;
                Ok(())
            }
            b'o' => {
                // OLD_OBJ / INST: module \n name \n args
                let _m = self.string_frame()?;
                let _n = self.string_frame()?;
                Ok(())
            }
            b'N' | b'n' => Ok(()), // NONE
            // class reference: the GLOBAL's name arrives as a string frame before
            // the opcode; remember it as the pending class.
            b'c' => {
                self.pending_class = std::mem::take(&mut self.last_str);
                Ok(())
            }
            // a string frame while a rebuild tuple is open: the first one is the
            // storage key, subsequent ones are unrelated (nested classes).

            b'R' => {
                // REDUCE of the argument tuple that just closed
                let class = std::mem::take(&mut self.pending_class);
                if class.contains("_rebuild_tensor") {
                    // the tuple is (storage, storage_offset, size, ...): the storage
                    // key arrived as a string/PERSIVE frame, the size as int frames.
                    self.extract_tensor()?;
                }
                Ok(())
            }
            other => bail!("unsupported pickle opcode {other:#04x} at {}", self.pos - 1),
        }
    }

    /// Record that memo entry `idx` holds a storage key (if it holds a string).
    fn set_memo_key(&mut self, idx: usize) {
        // The memo index space is ours alone (we never push non-key entries);
        // grow it to hold `idx` and mark the entry with the last string.
        while self.memo_keys.len() <= idx {
            self.memo_keys.push(String::new());
        }
        if self.memo_keys[idx].is_empty() {
            self.memo_keys[idx] = self.last_str.clone();
        }
    }

    /// Skip one string frame (legacy opcodes' payloads).
    fn string_frame(&mut self) -> Result<String> {
        let op = self.u8()?;
        let n = match op {
            b'\x8c' => self.u8()? as usize,
            b'X' => self.le(4)? as usize,
            b'\x8d' => self.le(8)? as usize,
            other => {
                self.pos -= 1;
                let _ = other;
                0
            }
        };
        if n == 0 && self.pos <= self.d.len() {
            return Ok(String::new());
        }
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }

    /// `(` MARK ... terminated by `.` / `t` / `e`.
    fn mark_tuple(&mut self) -> Result<()> {
        // The rebuild args tuple is the one whose first element is the storage key;
        // track it so the key string is recognised as such.
        let outer = self.in_rebuild_tuple;
        self.in_rebuild_tuple = true;
        let r = self.mark_tuple_inner();
        self.in_rebuild_tuple = outer;
        r
    }

    fn mark_tuple_inner(&mut self) -> Result<()> {
        loop {
            let save = self.pos;
            let op = self.u8()?;
            match op {
                b'.' | b't' => return Ok(()),
                b'(' => {
                    let s2 = self.pos;
                    let o2 = self.u8()?;
                    if o2 == b'.' || o2 == b't' {
                        continue; // empty nested tuple
                    }
                    self.pos = s2;
                    self.mark_tuple()?;
                }
                b')' => continue, // EMPTY_TUPLE
                _ => {
                    self.pos = save;
                    self.value()?;
                }
            }
        }
    }

    /// `]` EMPTY_LIST + APPENDs until `e`/`l`.
    fn list(&mut self) -> Result<()> {
        loop {
            let save = self.pos;
            let op = self.u8()?;
            if op == b'e' || op == b'l' {
                return Ok(());
            }
            self.pos = save;
            self.value()?;
        }
    }

    /// Materialise the tensor whose rebuild tuple just closed.
    fn extract_tensor(&mut self) -> Result<()> {
        let name = std::mem::take(&mut self.tensor_name);
        let key = self.rebuild_keys.first().cloned().unwrap_or_default();
        let shape = std::mem::take(&mut self.ints);
        self.rebuild_keys.clear();
        let buf: &[u8] = self
            .storages
            .get(&key)
            .ok_or_else(|| anyhow::anyhow!("tensor {name}: unknown storage {key}"))?;
        ensure!(!name.is_empty(), "tensor with empty name (storage {key})");
        ensure!(buf.len() % 4 == 0, "tensor {name}: storage length {} not a multiple of 4", buf.len());
        self.out.push(PthTensor { name, shape, data: buf.to_vec() });
        Ok(())
    }

    /// `{` EMPTY_DICT + SETITEM/SETITEMS frames until `.`/`d`/`s`/`v`.
    fn dict(&mut self) -> Result<()> {
        loop {
            let save = self.pos;
            let op = self.u8()?;
            match op {
                b'.' | b'd' | b's' | b'v' => return Ok(()),
                b'(' => {
                    let s2 = self.pos;
                    let o2 = self.u8()?;
                    if o2 == b'.' || o2 == b't' {
                        continue;
                    }
                    self.pos = s2;
                    self.value()?;
                }
                _ => {
                    self.pos = save;
                    self.value()?;
                }
            }
        }
    }
}
