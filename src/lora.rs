//! LoRA support: parse `<lora:name:weight>` entries out of prompts (A1111 syntax),
//! resolve the names against the configured model directories, load the LoRA files
//! (safetensors or GGUF) and merge their deltas into the base model weights.
//!
//! A kohya LoRA stores, per targeted linear layer, a pair of low-rank matrices
//! `lora_down` (rank, in) and `lora_up` (out, rank) plus a scalar `alpha`. The merge
//! is `W += scale * (up @ down)` with `scale = weight * alpha / rank`. Multiple LoRA
//! entries compose: each is applied in sequence (A1111 semantics).
//!
//! kohya keys look like `lora_unet_input_blocks_1_1_transformer_blocks_0_attn1_to_q`
//! or `lora_te1_text_model_encoder_layers_0_mlp_fc1`; the underscores after the
//! network prefix stand for the dots of the base model's tensor path. The mapping is
//! resolved against the base model's actual tensor names (see `map_lora_key`).
//!
//! Files that are full checkpoints rather than LoRAs (every tensor a full weight, no
//! `lora_down`/`lora_up` pairs) are detected and skipped with a warning.

use crate::model_io::ModelFile;
use crate::ops::Weight;
use anyhow::{Result, bail, ensure};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// One parsed `<lora:name:weight>` entry from a prompt.
#[derive(Debug, Clone)]
pub struct LoraSpec {
    /// The name as written in the prompt (file stem, or path).
    pub name: String,
    /// Multiplier applied to the merge scale (A1111 default 1.0).
    pub weight: f32,
}

/// Extract every `<lora:...>` entry from a prompt, in order of appearance.
/// Accepts `<lora:name>`, `<lora:name:weight>` and `<lora:name:weight:extra>`
/// (extra fields are ignored, matching A1111's tolerance).
pub fn parse_lora_tags(prompt: &str) -> Vec<LoraSpec> {
    let mut out = Vec::new();
    let bytes = prompt.as_bytes();
    let mut i = 0usize;
    while i + 6 <= bytes.len() {
        if &bytes[i..i + 6] == b"<lora:" {
            if let Some(end) = prompt[i + 6..].find('>') {
                let inner = &prompt[i + 6..i + 6 + end];
                let mut parts = inner.split(':');
                let name = parts.next().unwrap_or("").trim().to_string();
                let weight = parts
                    .next()
                    .and_then(|w| w.trim().parse::<f32>().ok())
                    .unwrap_or(1.0);
                if !name.is_empty() {
                    out.push(LoraSpec { name, weight });
                }
                i += 6 + end + 1;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// Strip every `<lora:...>` tag from a prompt (the tags are conditioning metadata,
/// not text the CLIP encoder should see).
pub fn strip_lora_tags(prompt: &str) -> String {
    let mut out = String::with_capacity(prompt.len());
    let mut rest = prompt;
    while let Some(start) = rest.find("<lora:") {
        out.push_str(&rest[..start]);
        match rest[start..].find('>') {
            Some(end) => rest = &rest[start + end + 1..],
            None => {
                // unterminated tag: keep the remainder verbatim
                out.push_str(&rest[start..]);
                rest = "";
            }
        }
    }
    out
}

/// Resolve a LoRA name to a file path: absolute/relative paths are used as-is (with
/// `~` expansion), bare names are searched in every configured model directory
/// (exact name first, then with the usual extensions).
pub fn resolve_lora(name: &str, search_dirs: &[PathBuf]) -> PathBuf {
    let p = Path::new(name);
    if p.is_absolute() || name.contains('/') {
        return crate::config::expand_tilde(p);
    }
    for dir in search_dirs {
        for cand in [
            dir.join(name),
            dir.join(format!("{name}.safetensors")),
            dir.join(format!("{name}.gguf")),
            dir.join(format!("{name}.ckpt")),
            dir.join(format!("{name}.bin")),
        ] {
            if cand.exists() {
                return cand;
            }
        }
    }
    // not found: return the first candidate for a good error message
    search_dirs
        .first()
        .map(|d| d.join(name))
        .unwrap_or_else(|| PathBuf::from(name))
}

/// One low-rank pair of a kohya LoRA.
#[derive(Clone)]
pub struct LoraPair {
    /// (rank, in_dim) row-major
    pub down: Vec<f32>,
    /// (out_dim, rank) row-major
    pub up: Vec<f32>,
    pub rank: usize,
    pub alpha: f32,
}

/// An open LoRA file: its low-rank pairs keyed by kohya tensor base name.
pub struct LoraFile {
    pub path: PathBuf,
    /// kohya base name (e.g. `lora_unet_input_blocks_1_1_..._to_q`) -> pair
    pub pairs: HashMap<String, LoraPair>,
}

impl LoraFile {
    /// Open a LoRA file (safetensors by extension, else GGUF) and index its pairs.
    pub fn open(path: &Path) -> Result<Self> {
        let file = ModelFile::open(path)?;
        let mut pairs: HashMap<String, LoraPair> = HashMap::new();
        let mut downs: Vec<String> = Vec::new();
        for name in file.tensor_names() {
            if name.ends_with(".lora_down.weight")
                || name.ends_with(".lora_A.weight")
                || name.ends_with(".lora_embed.weight")
                || name.ends_with(".lora1.weight")
                || name.ends_with(".lora0.weight")
            {
                downs.push(name.to_string());
            }
        }
        for down_name in downs {
            let base = down_name
                .trim_end_matches(".lora_down.weight")
                .trim_end_matches(".lora_A.weight")
                .trim_end_matches(".lora_embed.weight")
                .trim_end_matches(".lora1.weight")
                .trim_end_matches(".lora0.weight");
            let up_name = first_existing(
                &file,
                &[
                    format!("{base}.lora_up.weight"),
                    format!("{base}.lora_B.weight"),
                    format!("{base}.lora_up"),
                    format!("{base}.lora_B"),
                    format!("{base}.lora1.weight"),
                    format!("{base}.lora0.weight"),
                ],
            );
            let alpha_name = first_existing(
                &file,
                &[
                    format!("{base}.alpha"),
                    format!("{base}.lora_alpha"),
                ],
            );
            let down_t = file.require(&down_name)?;
            let down = crate::model_io::to_f32(&down_t)?;
            let (rank, _in_dim) = match down_t.info.dims.len() {
                2 => (down_t.info.dims[0] as usize, down_t.info.dims[1] as usize),
                _ => bail!("lora {down_name}: expected 2D down matrix, got {:?}", down_t.info.dims),
            };
            let up = match &up_name {
                Some(n) => crate::model_io::to_f32(&file.require(n)?)?,
                None => Vec::new(),
            };
            let alpha = match &alpha_name {
                Some(n) => {
                    let v = crate::model_io::to_f32(&file.require(n)?)?;
                    v.first().copied().unwrap_or(1.0)
                }
                None => rank as f32,
            };
            pairs.insert(base.to_string(), LoraPair { down, up, rank, alpha });
        }
        ensure!(!pairs.is_empty(), "no LoRA tensors found in {}", path.display());
        Ok(LoraFile { path: path.to_path_buf(), pairs })
    }

    /// True when the file looks like a full checkpoint (every tensor a full weight)
    /// rather than a LoRA — i.e. it has no low-rank pairs at all.
    pub fn is_full_checkpoint(&self) -> bool {
        self.pairs.is_empty()
    }
}

fn first_existing(file: &ModelFile, names: &[String]) -> Option<String> {
    names.iter().find(|n| file.has(n)).cloned()
}

/// Translate an old A1111/Pony-style UNet key segment onto the diffusers naming the
/// base checkpoints use. The two schemes describe the same network:
///   A1111 `down_blocks.{i}.attentions.{j}` == diffusers `input_blocks.{i}.1`
///   A1111 `up_blocks.{i}.attentions.{j}`   == diffusers `output_blocks.{i}.1`
///   A1111 `down_blocks.{i}.resnets.{j}`    == diffusers `input_blocks.{i}.0`
///   A1111 `up_blocks.{i}.resnets.{j}`      == diffusers `output_blocks.{i}.0`
///   A1111 `mid_block.attentions.0`          == diffusers `middle_block.1`
///   A1111 `mid_block.resnets.0/1`           == diffusers `middle_block.0/2`
/// Returns the translated key (without the .weight/.bias suffix), or None when no
/// translation applies.
fn translate_a1111_unet_name(body: &str) -> Option<String> {
    // body is the kohya key with `lora_unet_` stripped, e.g.
    // `down_blocks_1_attentions_0_proj_in` or `up_blocks_0_resnets_2_conv_out`.
    let parts: Vec<&str> = body.split('_').collect();
    if parts.len() < 3 {
        return None;
    }
    // The head is `down_blocks`, `up_blocks` or `mid_block` (possibly split across
    // underscore-separated segments).
    let head: &str = if parts[0] == "down" && parts.get(1) == Some(&"blocks") {
        "down_blocks"
    } else if parts[0] == "up" && parts.get(1) == Some(&"blocks") {
        "up_blocks"
    } else if parts[0] == "mid" && parts.get(1) == Some(&"block") {
        "mid_block"
    } else {
        return None;
    };
    let head_segs = 2;
    let mut i = head_segs;
    // The A1111 key layout is `down_blocks_{i}_{kind}_{j}_{leaf...}` where `kind`
    // is `attentions` or `resnets` (a word, not a number). Collect the numeric
    // segments AND the kind word that follow the head.
    let mut nums: Vec<usize> = Vec::new();
    let mut kind: Option<String> = None;
    while i < parts.len() {
        let p = parts[i];
        if !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()) {
            nums.push(p.parse().unwrap());
            i += 1;
        } else if kind.is_none() && (p == "attentions" || p == "resnets") {
            kind = Some(p.to_string());
            i += 1;
        } else {
            break;
        }
    }
    if nums.is_empty() {
        return None;
    }
    // The leaf path after the numbers/kind (e.g. `proj_in`, `conv_out`, `norm`).
    let leaf: Vec<String> = parts[i..].iter().map(|s| s.to_string()).collect();
    let diffusers = match head {
        // A1111 `down_blocks.{i}.attentions.{j}` == diffusers `input_blocks.{j}.1`
        // (the attention index is the sub-block; the block index is the A1111 level).
        // A1111 `down_blocks.{i}.resnets.{j}` == diffusers `input_blocks.{j}.0`.
        "down_blocks" | "up_blocks" => {
            let prefix = if head == "down_blocks" { "input_blocks" } else { "output_blocks" };
            // The sub-block index is the second numeric segment when present, else the
            // first; the kind word (attentions/resnets) selects sub 1 vs sub 0.
            let sub = if nums.len() >= 2 { nums[1] } else { nums[0] };
            let subblock = match kind.as_deref() {
                Some("attentions") => 1,
                Some("resnets") => 0,
                _ => 0,
            };
            format!("{prefix}.{sub}.{subblock}")
        }
        "mid_block" => {
            // mid_block.attentions.0 -> middle_block.1; mid_block.resnets.0/1 -> middle_block.0/2
            match kind.as_deref() {
                Some("attentions") => "middle_block.1".to_string(),
                Some("resnets") => match nums.first().copied() {
                    Some(0) => "middle_block.0".to_string(),
                    Some(1) => "middle_block.2".to_string(),
                    _ => return None,
                },
                _ => return None,
            }
        }
        _ => return None,
    };
    let full = if leaf.is_empty() {
        diffusers
    } else {
        format!("{diffusers}.{}", leaf.join("."))
    };
    Some(full)
}

/// An index from "kohya form" (a base tensor name with dots replaced by underscores,
/// and with known network prefixes stripped) to the base tensor names that produce it.
/// Used to invert the kohya key -> base name mapping, which is otherwise ambiguous
/// (a kohya key cannot tell us where the dots go).
pub struct KohyaIndex {
    /// underscore-form suffix -> base names (with .weight/.bias stripped)
    map: HashMap<String, Vec<String>>,
    /// (shape) -> base names with that shape, for the fallback matcher
    by_shape: HashMap<(usize, usize), Vec<String>>,
    /// base name -> its 2-D (out, in) shape, for the shape validation in `resolve`
    shapes: HashMap<String, (usize, usize)>,
}

/// Known base-path prefixes that kohya strips from its keys, per network tag.
const NET_PREFIXES: &[(&str, &str)] = &[
    ("te1", "conditioner.embedders.0.transformer."),
    ("te1", "cond_stage_model.transformer."),
    ("te2", "conditioner.embedders.1.model."),
    ("te", "cond_stage_model.transformer."),
    ("unet", "model.diffusion_model."),
];

impl KohyaIndex {
    /// Build the index from the base model's tensor names.
    pub fn build(file: &ModelFile) -> Self {
        let mut map: HashMap<String, Vec<String>> = HashMap::new();
        let mut by_shape: HashMap<(usize, usize), Vec<String>> = HashMap::new();
        let mut shapes: HashMap<String, (usize, usize)> = HashMap::new();
        for name in file.tensor_names() {
            // strip the .weight/.bias suffix
            let base = name
                .strip_suffix(".weight")
                .or_else(|| name.strip_suffix(".bias"))
                .unwrap_or(name);
            // index the full underscore form
            let underscore = base.replace('.', "_");
            map.entry(underscore).or_default().push(base.to_string());
            // index with each known network prefix stripped
            for (_net, prefix) in NET_PREFIXES {
                if let Some(rest) = base.strip_prefix(prefix) {
                    let form = rest.replace('.', "_");
                    map.entry(form).or_default().push(base.to_string());
                }
            }
            // index (rows, cols) shapes for the fallback matcher
            if let Some(t) = file.get(name) {
                let dims = &t.info.dims;
                if dims.len() == 2 {
                    let shape = (dims[0] as usize, dims[1] as usize);
                    by_shape.entry(shape).or_default().push(base.to_string());
                    shapes.insert(base.to_string(), shape);
                }
            }
        }
        KohyaIndex { map, by_shape, shapes }
    }

    /// Resolve a kohya LoRA key to the base tensor names it targets (without the
    /// .weight/.bias suffix). `up_shape`/`down_shape` are the low-rank pair's
    /// (rows, cols); they enable the shape-based fallback. Returns None when nothing
    /// matches.
    pub fn resolve(&self, key: &str, up_shape: (usize, usize), down_shape: (usize, usize)) -> Option<Vec<String>> {
        // strip the trailing .lora_*.weight / .alpha suffix
        let mut rest = key;
        for suf in [".lora_down.weight", ".lora_up.weight", ".lora_A.weight", ".lora_B.weight", ".alpha", ".lora_embed.weight"] {
            if let Some(r) = rest.strip_suffix(suf) {
                rest = r;
                break;
            }
        }
        // strip the `lora_<net>_` prefix
        let body = match rest.strip_prefix("lora_") {
            Some(after) => match after.split_once('_') {
                Some((net, b)) => {
                    // Old A1111/Pony UNet naming: translate down_blocks/up_blocks/mid_block
                    // onto the diffusers naming the base checkpoints use.
                    if net == "unet" {
                        if let Some(t) = translate_a1111_unet_name(b) {
                            // index the translated form too
                            if let Some(v) = self.map.get(&t.replace('.', "_")) {
                                return Some(v.clone());
                            }
                        }
                    }
                    b.to_string()
                }
                None => after.to_string(),
            },
            None => rest.to_string(),
        };
        // exact lookup, then suffix matches (the kohya body may be a suffix of the
        // base underscore form when the prefix wasn't stripped). Every candidate set
        // is filtered to the base weights whose shape is consistent with the pair
        // (up = (out, rank), down = (rank, in) -> base weight (out, in)): a name
        // match against an incompatible layer is a naming collision (e.g. two LoRAs
        // from different nets sharing a key), not a target — and merging it would
        // either corrupt weights or force a bogus shape resolution downstream.
        let ok = |cands: Vec<String>| -> Vec<String> {
            if up_shape.0 == 0 {
                return cands; // shapes unknown (map_lora_key): keep as-is
            }
            cands.into_iter().filter(|c| self.weight_shape_is(c, up_shape, down_shape)).collect()
        };
        if let Some(v) = self.map.get(&body) {
            let hits = ok(v.clone());
            if !hits.is_empty() {
                return Some(hits);
            }
        }
        let mut hits: Vec<String> = Vec::new();
        for (form, names) in &self.map {
            if form.ends_with(&format!("_{body}")) || *form == body {
                hits.extend(names.iter().cloned());
            }
        }
        hits.sort();
        hits.dedup();
        let hits = ok(hits);
        if !hits.is_empty() {
            return Some(hits);
        }
        // Fallback: the LoRA uses a different naming scheme than the base (e.g. a
        // CLIP-style `text_model_encoder_layers_N_mlp_fc1` key against a ViT-style
        // `transformer.resblocks.N.mlp.c_fc` base). Match by the layer index and the
        // tensor role, verifying shapes.
        if let Some(hits) = self.resolve_by_layer_index(&body) {
            let hits = ok(hits);
            if !hits.is_empty() {
                return Some(hits);
            }
        }
        // Last resort: match by the LoRA tensor's shape. A kohya `lora_up` is
        // (out, rank) and `lora_down` is (rank, in); the base weight it targets is
        // (out, in). Find base weights whose (out, in) is consistent with the pair.
        self.resolve_by_shape(up_shape, down_shape)
    }

    /// Whether the base weight `base` (a dotted name without the `.weight` suffix)
    /// has a shape the pair (up, down) fits: up = (out, rank), down = (rank, in)
    /// implies the base weight is (out, in).
    fn weight_shape_is(&self, base: &str, up_shape: (usize, usize), down_shape: (usize, usize)) -> bool {
        if up_shape.0 == 0 {
            return true; // shapes unknown: accept
        }
        match self.shapes.get(base) {
            Some(&(out, inn)) => out == up_shape.0 && inn == down_shape.1,
            None => false,
        }
    }

    /// Resolve a kohya key by matching its low-rank pair's shape against the base
    /// model's weight shapes: a `lora_up` (out, rank) + `lora_down` (rank, in) pair
    /// targets a base weight of shape (out, in). `up_shape`/`down_shape` are the
    /// pair's (rows, cols); returns the base names whose weight shape is consistent,
    /// or None when no base weight matches.
    fn resolve_by_shape(&self, up_shape: (usize, usize), down_shape: (usize, usize)) -> Option<Vec<String>> {
        // The base weight shape implied by the pair: (up_rows, down_cols).
        let target = (up_shape.0, down_shape.1);
        if let Some(names) = self.by_shape.get(&target) {
            // Only use the shape fallback when the shape is UNAMBIGUOUS: exactly one
            // distinct base weight (by name) has this shape. Otherwise the match could
            // pick the wrong layer (e.g. a q_proj delta applied to a k_proj weight).
            let mut uniq: Vec<String> = names.clone();
            uniq.sort();
            uniq.dedup();
            if uniq.len() == 1 {
                return Some(uniq);
            }
        }
        None
    }

    /// Resolve a kohya key whose naming scheme differs from the base's by matching
    /// the layer index and the tensor role (fc1/c_fc, q_proj/in_proj, ...).
    fn resolve_by_layer_index(&self, body: &str) -> Option<Vec<String>> {
        // body like `text_model_encoder_layers_0_mlp_fc1` or
        // `text_model_encoder_layers_0_self_attn_q_proj`
        let parts: Vec<&str> = body.split('_').collect();
        // find the layer index: the first all-digit segment
        let idx_pos = parts.iter().position(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))?;
        let layer_idx: usize = parts[idx_pos].parse().ok()?;
        let role: Vec<String> = parts[idx_pos + 1..].iter().map(|s| s.to_string()).collect();
        if role.is_empty() {
            return None;
        }
        // candidate base names containing this layer index whose tail role matches
        let mut hits: Vec<String> = Vec::new();
        for names in self.map.values() {
            for n in names {
                if !n.contains(&format!(".{layer_idx}.")) {
                    continue;
                }
                if role_matches(&role, n) {
                    hits.push(n.clone());
                }
            }
        }
        hits.sort();
        hits.dedup();
        if hits.is_empty() {
            None
        } else {
            Some(hits)
        }
    }
}

/// Whether a kohya role segment list (`mlp_fc1`, `self_attn_q_proj`, ...) matches the
/// tail of a base tensor name. The match is positional from the end: the last role
/// segment must equal (or be equivalent to) the last base-name segment, and so on.
fn role_matches(role: &[String], base_name: &str) -> bool {
    let tail: Vec<&str> = base_name.split('.').collect();
    if role.len() > tail.len() {
        return false;
    }
    for (i, r) in role.iter().enumerate() {
        // align from the end
        let j = tail.len() - role.len() + i;
        if !equivalent_role(r, tail[j]) {
            return false;
        }
    }
    true
}

/// Whether two role segments name the same tensor role across naming schemes.
/// Segments are compared after removing underscores and lowercasing; a small table
/// covers the known cross-scheme renames (CLIP `self_attn_q_proj` vs OpenCLIP fused
/// `attn_in_proj_weight`, `mlp_fc1` vs `mlp_c_fc`, ...).
fn equivalent_role(a: &str, b: &str) -> bool {
    let norm = |s: &str| -> String {
        s.chars().filter(|c| *c != '_' && *c != '.').collect::<String>().to_lowercase()
    };
    let (na, nb) = (norm(a), norm(b));
    if na == nb {
        return true;
    }
    // CLIP-style role -> OpenCLIP/ViT-style role
    matches!(
        (na.as_str(), nb.as_str()),
        // mlp fc1/fc2 vs c_fc/c_proj
        ("mlpfc1", "mlpcfc") | ("mlpfc2", "mlpcproj")
        // separate q/k/v vs fused in_proj; out_proj vs out_proj
        | ("selfattnqproj", "attninprojweight")
        | ("selfattnkproj", "attninprojweight")
        | ("selfattnvproj", "attninprojweight")
        | ("selfattnoutproj", "attnoutproj")
        | ("selfattnoutproj", "attnoutprojweight")
    )
}

/// Map a kohya LoRA key onto the base model's tensor names using a prebuilt index.
pub fn map_lora_key(file: &ModelFile, key: &str) -> Option<Vec<String>> {
    let idx = KohyaIndex::build(file);
    idx.resolve(key, (0, 0), (0, 0))
}

/// Merge one LoRA into a map of base weights, in place. Base weights are looked up by
/// their dotted name (`*.weight`); missing entries are skipped (the LoRA targets a
/// layer the base model does not have). Returns the number of tensors merged.
pub fn merge_lora_into_weights(
    lora: &LoraFile,
    _base: &ModelFile,
    idx: &KohyaIndex,
    weights: &mut HashMap<String, Weight>,
    global_scale: f32,
) -> Result<usize> {
    let mut merged = 0usize;
    for (key, pair) in &lora.pairs {
        let up_shape = (pair.up.len() / pair.rank.max(1), pair.rank);
        let down_shape = (pair.rank, pair.down.len() / pair.rank.max(1));
        let Some(cands) = idx.resolve(key, up_shape, down_shape) else {
            continue;
        };
        // Prefer the candidate whose base weight exists in `weights`.
        let mut target: Option<String> = None;
        for c in &cands {
            let wname = format!("{c}.weight");
            if weights.contains_key(&wname) {
                target = Some(wname);
                break;
            }
        }
        let Some(wname) = target else {
            continue;
        };
        let w = weights.get_mut(&wname).expect("checked above");
        let scale = global_scale * pair.alpha / pair.rank as f32;
        // W (out, in) += scale * up (out, rank) @ down (rank, in)
        let (out, rank, in_dim) = (w.rows, pair.rank, w.cols);
        // Skip pairs whose shape doesn't fit the base weight: the name mapping can
        // resolve to a layer with different dimensions than the LoRA was trained
        // against (e.g. a Pony LoRA's middle_block attention vs the base's). Merging
        // a mismatched pair would corrupt the weight, so we skip it and keep going.
        if pair.up.len() != out * rank || pair.down.len() != rank * in_dim {
            if std::env::var_os("SDRSC_DEBUG").is_some() {
                eprintln!(
                    "sdrsc: lora {key}: shape mismatch (up {} vs W {}x{}, down {} vs rank {} x {}) — skipping",
                    pair.up.len(),
                    out,
                    rank,
                    pair.down.len(),
                    rank,
                    in_dim
                );
            }
            continue;
        }
        w.data
            .par_chunks_mut(in_dim)
            .enumerate()
            .for_each(|(o, row)| {
                if o >= out {
                    return;
                }
                for r in 0..rank {
                    let u = pair.up[o * rank + r];
                    if u == 0.0 {
                        continue;
                    }
                    let drow = &pair.down[r * in_dim..(r + 1) * in_dim];
                    row.iter_mut()
                        .zip(drow.iter())
                        .for_each(|(x, d)| *x += scale * u * d);
                }
            });
        merged += 1;
    }
    Ok(merged)
}

/// Load and merge every LoRA in `specs` into a fresh map of the base model's weights.
///
/// For each spec: resolve the name, open the file, and merge. Base weights are loaded
/// lazily — only the tensors a LoRA actually targets are read from the base file.
/// Returns the merged weights keyed by base tensor name (`*.weight`).
pub fn merge_loras(
    specs: &[LoraSpec],
    base: &ModelFile,
    search_dirs: &[PathBuf],
) -> Result<HashMap<String, Weight>> {
    let mut weights: HashMap<String, Weight> = HashMap::new();
    let idx = KohyaIndex::build(base);
    for spec in specs {
        let path = resolve_lora(&spec.name, search_dirs);
        ensure!(path.exists(), "lora not found: {}", spec.name);
        let lora = LoraFile::open(&path)?;
        if lora.pairs.is_empty() {
            eprintln!("sdrsc: lora {} contains no low-rank tensors (full checkpoint?) — skipping", spec.name);
            continue;
        }
        // Pre-load the base weights this LoRA targets.
        let mut touched: Vec<String> = Vec::new();
        for (key, pair) in &lora.pairs {
            let up_shape = (pair.up.len() / pair.rank.max(1), pair.rank);
            let down_shape = (pair.rank, pair.down.len() / pair.rank.max(1));
            if let Some(cands) = idx.resolve(key, up_shape, down_shape) {
                for c in cands {
                    let wname = format!("{c}.weight");
                    if base.has(&wname) && !weights.contains_key(&wname) {
                        match crate::model_io::load_weight(base, &wname) {
                            Ok(w) => {
                                weights.insert(wname.clone(), w);
                                touched.push(wname);
                            }
                            Err(e) => {
                                eprintln!("sdrsc: lora {key}: could not load base weight {wname}: {e}");
                            }
                        }
                        break;
                    }
                }
            }
        }
        let _n = merge_lora_into_weights(&lora, base, &idx, &mut weights, spec.weight)?;
        eprintln!(
            "sdrsc: merged lora {} ({} pairs, {} weights touched, scale {})",
            path.display(),
            lora.pairs.len(),
            touched.len(),
            spec.weight
        );
    }
    Ok(weights)
}