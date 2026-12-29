//! SDXL dual-CLIP text encoder. SDXL conditions the UNet on the CONCATENATION of two text
//! embeddings: the diffusers-style checkpoint stores them under
//!   conditioner.embedders.0.transformer.text_model.*   (the SD2.x-style CLIP, dim 768)
//!   conditioner.embedders.1.model.*                    (the OpenCLIP ViT-H/14, dim 1280)
//! (A1111 .safetensors checkpoints use cond_stage_model.transformer.* / cond_stage_model.1.*;
//! both layouts are accepted.) The encoder produces the (77, 2048) conditioning the SDXL UNet's
//! cross-attention expects; the generator concatenates the negative prompt's embedding the same way
//! (CFG is applied on the concatenated vector).
//!
//! Embedder 0 is the CLIP GELU text tower this project already walks (same Layer layout as
//! `text_encoder.rs`); embedder 1 is the OpenCLIP text tower: token_embedding + positional_embedding
//! + 32 resblocks of (ln_1 -> attn -> residual, ln_2 -> mlp -> residual) + ln_final + text_projection,
//! with GELU-style MLPs and a causal-ish (SDXL uses no mask in the diffusers implementation — the
//! diffusers CLIPTextEncoder uses full self-attention, no causal mask) attention.
use crate::model_io::ModelFile;
use crate::model_io::{RunContext, load_weight, to_f32};
use crate::ops::{Act, Engine, Weight};
use crate::tensor::Embeddings;
use crate::tokenizer::ClipTokenizer;
use anyhow::{Result, ensure};
use rayon::prelude::*;
use std::path::Path;

const N_CTX: usize = 77;

/// LayerNorm + affine, host-side (same as text_encoder.rs's ln).
fn ln(x: &mut Act, w: &[f32], b: &[f32], eps: f32) {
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

fn gelu_inplace(x: &mut Act) {
    use rayon::prelude::*;
    x.data.par_iter_mut().for_each(|v| {
        let val = *v;
        let inner = 0.7978845608028654f32 * (val + 0.044715f32 * val * val * val);
        *v = 0.5 * val * (1.0 + inner.tanh());
    });
}

/// One OpenCLIP resblock: ln_1 -> causal self-attn -> residual; ln_2 -> mlp (fc1 gelu fc2) -> residual.
struct OpenClipLayer {
    ln1: (Vec<f32>, Vec<f32>),
    /// in_proj_weight is (3*dim, dim): rows [0..dim)=q, [dim..2dim)=k, [2dim..3dim)=v (torch order).
    in_proj: (Weight, Vec<f32>),
    out_proj: (Weight, Vec<f32>),
    ln2: (Vec<f32>, Vec<f32>),
    fc1: (Weight, Vec<f32>),
    fc2: (Weight, Vec<f32>),
    n_head: usize,
    d_head: usize,
}

/// The SDXL dual-CLIP encoder. `embed0` is the CLIP tower (dim 768), `embed1` the OpenCLIP tower
/// (dim 1280); `encode` concatenates their (77, dim) outputs into the (77, 2048) conditioning.
pub struct SdxlTextEncoder {
    /// CLIP tower layers (the text_encoder.rs Layer layout, rebuilt from the safetensors names).
    clip_layers: Vec<ClipLayer>,
    clip_final_ln: (Vec<f32>, Vec<f32>),
    clip_token_emb: Vec<f32>,
    clip_pos_emb: Vec<f32>,
    clip_dim: usize,
    /// OpenCLIP tower.
    oc_layers: Vec<OpenClipLayer>,
    oc_ln_final: (Vec<f32>, Vec<f32>),
    oc_token_emb: Vec<f32>,
    oc_pos_emb: Vec<f32>,
    oc_text_projection: Option<(Weight, Vec<f32>)>,
    oc_dim: usize,
}

/// The CLIP-tower layer (same field layout as text_encoder.rs's private Layer).
struct ClipLayer {
    ln1: (Vec<f32>, Vec<f32>),
    qkv: (Weight, Vec<f32>),
    out: (Weight, Vec<f32>),
    ln2: (Vec<f32>, Vec<f32>),
    fc1: (Weight, Vec<f32>),
    fc2: (Weight, Vec<f32>),
    n_head: usize,
    d_head: usize,
}

fn np(file: &ModelFile, base: &str) -> Result<(Vec<f32>, Vec<f32>)> {
    Ok((
        to_f32(&file.require(&format!("{base}.weight"))?)?,
        to_f32(&file.require(&format!("{base}.bias"))?)?,
    ))
}

fn w_b(file: &ModelFile, base: &str) -> Result<(Weight, Vec<f32>)> {
    Ok((load_weight(file, &format!("{base}.weight"))?, to_f32(&file.require(&format!("{base}.bias"))?)?))
}

impl SdxlTextEncoder {
    /// The concatenated conditioning dim (768 + 1280 = 2048) — drives the scheduler's beta family.
    pub fn clip_total_dim(&self) -> usize {
        self.clip_dim + self.oc_dim
    }

    /// Apply LoRA-merged weights (from `lora::merge_loras`) to both CLIP towers, in
    /// place. Keys are the base model's dotted tensor names (`*.weight`). The SDXL
    /// checkpoint stores the towers under `conditioner.embedders.0.transformer.text_model.*`
    /// (CLIP) and `conditioner.embedders.1.model.*` (OpenCLIP); kohya `lora_te1`/`lora_te2`
    /// keys map onto those paths (see `lora::map_lora_key`).
    pub fn apply_lora_weights(&mut self, merged: &std::collections::HashMap<String, crate::ops::Weight>) {
        if merged.is_empty() {
            return;
        }
        // ---- CLIP tower (embedder 0) ----
        let p0 = "conditioner.embedders.0.transformer.text_model";
        for (i, layer) in self.clip_layers.iter_mut().enumerate() {
            let p = format!("{p0}.encoder.layers.{i}");
            let dim = self.clip_dim;
            add_block(&mut layer.qkv.0, merged, &format!("{p}.self_attn.q_proj.weight"), 0, dim);
            add_block(&mut layer.qkv.0, merged, &format!("{p}.self_attn.k_proj.weight"), dim, dim);
            add_block(&mut layer.qkv.0, merged, &format!("{p}.self_attn.v_proj.weight"), 2 * dim, dim);
            add_weight(&mut layer.out.0, merged, &format!("{p}.self_attn.out_proj.weight"));
            add_weight(&mut layer.fc1.0, merged, &format!("{p}.mlp.fc1.weight"));
            add_weight(&mut layer.fc2.0, merged, &format!("{p}.mlp.fc2.weight"));
        }
        // ---- OpenCLIP tower (embedder 1) ----
        let p1 = "conditioner.embedders.1.model";
        for (i, layer) in self.oc_layers.iter_mut().enumerate() {
            let p = format!("{p1}.transformer.resblocks.{i}");
            let dim = self.oc_dim;
            add_block(&mut layer.in_proj.0, merged, &format!("{p}.attn.in_proj_weight"), 0, dim);
            add_block(&mut layer.in_proj.0, merged, &format!("{p}.attn.in_proj_weight_q"), 0, dim);
            add_block(&mut layer.in_proj.0, merged, &format!("{p}.attn.in_proj_weight_k"), dim, dim);
            add_block(&mut layer.in_proj.0, merged, &format!("{p}.attn.in_proj_weight_v"), 2 * dim, dim);
            add_weight(&mut layer.out_proj.0, merged, &format!("{p}.attn.out_proj.weight"));
            add_weight(&mut layer.fc1.0, merged, &format!("{p}.mlp.c_fc.weight"));
            add_weight(&mut layer.fc2.0, merged, &format!("{p}.mlp.c_proj.weight"));
        }
    }

    /// True when the model file looks like an SDXL diffusers checkpoint (dual embedders).
    pub fn is_sdxl(file: &ModelFile) -> bool {
        file.has("conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight")
            && file.has("conditioner.embedders.1.model.token_embedding.weight")
    }

    pub fn load(file: &ModelFile) -> Result<Self> {
        // ---- embedder 0: the CLIP text tower (diffusers naming) ----
        let p0 = "conditioner.embedders.0.transformer.text_model";
        let mut nlayers = 0usize;
        for name in file.tensor_names() {
            if let Some(rest) = name.strip_prefix(&format!("{p0}.encoder.layers.")) {
                if let Some(dot) = rest.find('.') {
                    if let Ok(n) = rest[..dot].parse::<usize>() {
                        nlayers = nlayers.max(n + 1);
                    }
                }
            }
        }
        ensure!(nlayers > 0, "SDXL embedder 0 has no encoder layers");
        let token_t = file.require(&format!("{p0}.embeddings.token_embedding.weight"))?;
        let clip_token_emb = to_f32(&token_t)?;
        // safetensors dims are (rows, cols) torch layout: (vocab, dim) — the dim is
        // dims[1]. dims[0] is the VOCAB size (>= 49408), so a dims[0]-based "dim"
        // made every 3*dim*dim weight buffer astronomically large (OOM).
        let clip_dim = match token_t.info.dims.len() {
            2 => token_t.info.dims[1] as usize,
            _ => (clip_token_emb.len() / 49408).max(1),
        };
        // safetensors position_embedding is (77, dim) torch layout: flat = pos*dim + d.
        let clip_pos_emb = if file.has(&format!("{p0}.embeddings.position_embedding.weight")) {
            to_f32(&file.require(&format!("{p0}.embeddings.position_embedding.weight"))?)?
        } else {
            Vec::new()
        };
        let mut clip_layers = Vec::with_capacity(nlayers);
        for i in 0..nlayers {
            let p = format!("{p0}.encoder.layers.{i}");
            let qkv_w = load_weight(file, &format!("{p}.self_attn.q_proj.weight"))?;
            let qkv_b = to_f32(&file.require(&format!("{p}.self_attn.q_proj.bias"))?)?;
            let k_w = load_weight(file, &format!("{p}.self_attn.k_proj.weight"))?;
            let v_w = load_weight(file, &format!("{p}.self_attn.v_proj.weight"))?;
            let o_w = load_weight(file, &format!("{p}.self_attn.out_proj.weight"))?;
            let o_b = to_f32(&file.require(&format!("{p}.self_attn.out_proj.bias"))?)?;
            let k_b = to_f32(&file.require(&format!("{p}.self_attn.k_proj.bias"))?)?;
            let v_b = to_f32(&file.require(&format!("{p}.self_attn.v_proj.bias"))?)?;
            let dim = clip_dim;
            let mut qkv = vec![0.0f32; 3 * dim * dim];
            let mut qkvb = vec![0.0f32; 3 * dim];
            let qn = qkv_w.data.len().min(dim * dim);
            qkv[..qn].copy_from_slice(&qkv_w.data[..qn]);
            let kn = k_w.data.len().min(dim * dim);
            qkv[dim * dim..dim * dim + kn].copy_from_slice(&k_w.data[..kn]);
            let vn = v_w.data.len().min(dim * dim);
            qkv[2 * dim * dim..2 * dim * dim + vn].copy_from_slice(&v_w.data[..vn]);
            let qb = qkv_b.len().min(dim);
            qkvb[..qb].copy_from_slice(&qkv_b[..qb]);
            let kb = k_b.len().min(dim);
            qkvb[dim..dim + kb].copy_from_slice(&k_b[..kb]);
            let vb = v_b.len().min(dim);
            qkvb[2 * dim..2 * dim + vb].copy_from_slice(&v_b[..vb]);
            let n_head = if dim % 16 == 0 { dim / 64 } else { 1 };
            clip_layers.push(ClipLayer {
                ln1: np(file, &format!("{p}.layer_norm1"))?,
                qkv: (Weight { rows: 3 * dim, cols: dim, data: qkv, id: crate::model_io::next_weight_id() }, qkvb),
                out: (o_w, o_b),
                ln2: np(file, &format!("{p}.layer_norm2"))?,
                fc1: w_b(file, &format!("{p}.mlp.fc1"))?,
                fc2: w_b(file, &format!("{p}.mlp.fc2"))?,
                n_head,
                d_head: dim / n_head.max(1),
            });
        }
        let clip_final_ln = np(file, &format!("{p0}.final_layer_norm"))?;

        // ---- embedder 1: the OpenCLIP ViT-H/14 text tower ----
        let p1 = "conditioner.embedders.1.model";
        let mut nres = 0usize;
        for name in file.tensor_names() {
            if let Some(rest) = name.strip_prefix(&format!("{p1}.transformer.resblocks.")) {
                if let Some(dot) = rest.find('.') {
                    if let Ok(n) = rest[..dot].parse::<usize>() {
                        nres = nres.max(n + 1);
                    }
                }
            }
        }
        ensure!(nres > 0, "SDXL embedder 1 has no resblocks");
        let oc_token_t = file.require(&format!("{p1}.token_embedding.weight"))?;
        let oc_token_emb = to_f32(&oc_token_t)?;
        let oc_dim = match oc_token_t.info.dims.len() {
            2 => oc_token_t.info.dims[1] as usize,
            _ => (oc_token_emb.len() / 49408).max(1),
        };
        // positional_embedding is (77, dim) torch layout.
        let oc_pos_emb = if file.has(&format!("{p1}.positional_embedding")) {
            to_f32(&file.require(&format!("{p1}.positional_embedding"))?)?
        } else {
            Vec::new()
        };
        let mut oc_layers = Vec::with_capacity(nres);
        for i in 0..nres {
            let p = format!("{p1}.transformer.resblocks.{i}");
            // in_proj_weight (3*dim, dim) + in_proj_bias (3*dim): torch layout, rows q|k|v.
            let ip = load_weight(file, &format!("{p}.attn.in_proj_weight"))?;
            let ipb = to_f32(&file.require(&format!("{p}.attn.in_proj_bias"))?)?;
            let op = w_b(file, &format!("{p}.attn.out_proj"))?;
            let n_head = if oc_dim % 32 == 0 { oc_dim / 64 } else { 1 };
            oc_layers.push(OpenClipLayer {
                ln1: np(file, &format!("{p}.ln_1"))?,
                in_proj: (ip, ipb),
                out_proj: op,
                ln2: np(file, &format!("{p}.ln_2"))?,
                fc1: w_b(file, &format!("{p}.mlp.c_fc"))?,
                fc2: w_b(file, &format!("{p}.mlp.c_proj"))?,
                n_head,
                d_head: oc_dim / n_head.max(1),
            });
        }
        let oc_ln_final = np(file, &format!("{p1}.ln_final"))?;
        let oc_text_projection = if file.has(&format!("{p1}.text_projection.weight")) {
            Some(w_b(file, &format!("{p1}.text_projection"))?)
        } else {
            None
        };

        Ok(SdxlTextEncoder {
            clip_layers,
            clip_final_ln,
            clip_token_emb,
            clip_pos_emb,
            clip_dim,
            oc_layers,
            oc_ln_final,
            oc_token_emb,
            oc_pos_emb,
            oc_text_projection,
            oc_dim,
        })
    }

    /// Token ids for a prompt (BOS + BPE + EOS, padded to 77), via the structural CLIP vocab.
    fn ids(tok: &ClipTokenizer, prompt: &str) -> Vec<u32> {
        let mut ids: Vec<u32> = Vec::with_capacity(N_CTX);
        ids.push(crate::tokenizer::BOS);
        for word in crate::tokenizer::split_words(prompt) {
            let mut toks: Vec<String> = word.bytes().map(|b| tok.byte_encoder[b as usize].clone()).collect();
            toks.last_mut().unwrap().push_str("</w>");
            let toks = tok.bpe(&toks);
            for t in &toks {
                if let Some(&id) = tok.to_id.get(t) {
                    ids.push(id);
                }
            }
        }
        ids.push(crate::tokenizer::EOS);
        if ids.len() > N_CTX {
            ids.truncate(N_CTX);
        }
        while ids.len() < N_CTX {
            ids.push(crate::tokenizer::PAD);
        }
        ids
    }

    /// Embed one prompt through one CLIP tower (the text_encoder.rs walk).
    fn embed_clip(&self, eng: &dyn Engine, ids: &[u32], n: usize) -> Result<Vec<f32>> {
        let dim = self.clip_dim;
        let mut x = Act::zeros(&[n, dim]);
        let max_id = self.clip_token_emb.len() / dim;
        for (i, id) in ids.iter().take(n).enumerate() {
            let id = (*id as usize).min(max_id.saturating_sub(1));
            x.data[i * dim..(i + 1) * dim].copy_from_slice(&self.clip_token_emb[id * dim..(id + 1) * dim]);
        }
        if !self.clip_pos_emb.is_empty() {
            // safetensors (pos, dim) row-major: pos*dim + d.
            let nrows = self.clip_pos_emb.len() / dim;
            for i in 0..n.min(nrows).min(N_CTX) {
                for d in 0..dim {
                    x.data[i * dim + d] += self.clip_pos_emb[i * dim + d];
                }
            }
        }
        let mut h = x.clone();
        let mut normed = Act::zeros(&[n, dim]);
        let mut qkv_out = Act::zeros(&[n, 3 * dim]);
        let mut proj_out = Act::zeros(&[n, dim]);
        let mut mid = Act::zeros(&[n, dim * 4]);
        let mut mlp_out = Act::zeros(&[n, dim]);
        let mut q4 = Act::zeros(&[1, n, self.clip_layers[0].n_head, self.clip_layers[0].d_head]);
        let mut k4 = Act::zeros(&[1, n, self.clip_layers[0].n_head, self.clip_layers[0].d_head]);
        let mut v4 = Act::zeros(&[1, n, self.clip_layers[0].n_head, self.clip_layers[0].d_head]);
        let mut attn_out = Act::zeros(&[1, n, self.clip_layers[0].n_head, self.clip_layers[0].d_head]);
        for layer in self.clip_layers.iter() {
            let nh = layer.n_head;
            let dh = layer.d_head;
            normed.data.copy_from_slice(&h.data);
            ln(&mut normed, &layer.ln1.0, &layer.ln1.1, 1e-5);
            eng.gemm(&normed, &layer.qkv.0, Some(&Act::from(&[1, 3 * dim], layer.qkv.1.clone())), &mut qkv_out);
            for t in 0..n {
                for hh in 0..nh {
                    for d in 0..dh {
                        let base = t * 3 * dim + hh * dh + d;
                        q4.data[(t * nh + hh) * dh + d] = qkv_out.data[base];
                        k4.data[(t * nh + hh) * dh + d] = qkv_out.data[base + dim];
                        v4.data[(t * nh + hh) * dh + d] = qkv_out.data[base + 2 * dim];
                    }
                }
            }
            eng.attention_causal(&q4, &k4, &v4, &mut attn_out);
            attn_out.dims = vec![n, dim];
            eng.gemm(&attn_out, &layer.out.0, Some(&Act::from(&[1, dim], layer.out.1.clone())), &mut proj_out);
            for i in 0..h.len() {
                h.data[i] += proj_out.data[i];
            }
            normed.data.copy_from_slice(&h.data);
            ln(&mut normed, &layer.ln2.0, &layer.ln2.1, 1e-5);
            eng.gemm(&normed, &layer.fc1.0, Some(&Act::from(&[1, layer.fc1.0.rows], layer.fc1.1.clone())), &mut mid);
            gelu_inplace(&mut mid);
            eng.gemm(&mid, &layer.fc2.0, Some(&Act::from(&[1, layer.fc2.0.rows], layer.fc2.1.clone())), &mut mlp_out);
            for i in 0..h.len() {
                h.data[i] += mlp_out.data[i];
            }
        }
        let mut emb = h;
        ln(&mut emb, &self.clip_final_ln.0, &self.clip_final_ln.1, 1e-5);
        Ok(emb.data)
    }

    /// Embed one prompt through the OpenCLIP tower (resblocks + ln_final + text_projection).
    fn embed_openclip(&self, eng: &dyn Engine, ids: &[u32], n: usize) -> Result<Vec<f32>> {
        let dim = self.oc_dim;
        let mut x = Act::zeros(&[n, dim]);
        let max_id = self.oc_token_emb.len() / dim;
        for (i, id) in ids.iter().take(n).enumerate() {
            let id = (*id as usize).min(max_id.saturating_sub(1));
            x.data[i * dim..(i + 1) * dim].copy_from_slice(&self.oc_token_emb[id * dim..(id + 1) * dim]);
        }
        if !self.oc_pos_emb.is_empty() {
            let nrows = self.oc_pos_emb.len() / dim;
            for i in 0..n.min(nrows).min(N_CTX) {
                for d in 0..dim {
                    x.data[i * dim + d] += self.oc_pos_emb[i * dim + d];
                }
            }
        }
        let mut h = x;
        let mut normed = Act::zeros(&[n, dim]);
        let mut qkv_out = Act::zeros(&[n, 3 * dim]);
        let mut proj_out = Act::zeros(&[n, dim]);
        let mut mid = Act::zeros(&[n, dim * 4]);
        let mut mlp_out = Act::zeros(&[n, dim]);
        let mut q4 = Act::zeros(&[1, n, self.oc_layers[0].n_head, self.oc_layers[0].d_head]);
        let mut k4 = Act::zeros(&[1, n, self.oc_layers[0].n_head, self.oc_layers[0].d_head]);
        let mut v4 = Act::zeros(&[1, n, self.oc_layers[0].n_head, self.oc_layers[0].d_head]);
        let mut attn_out = Act::zeros(&[1, n, self.oc_layers[0].n_head, self.oc_layers[0].d_head]);
        for layer in self.oc_layers.iter() {
            let nh = layer.n_head;
            let dh = layer.d_head;
            normed.data.copy_from_slice(&h.data);
            ln(&mut normed, &layer.ln1.0, &layer.ln1.1, 1e-5);
            eng.gemm(&normed, &layer.in_proj.0, Some(&Act::from(&[1, 3 * dim], layer.in_proj.1.clone())), &mut qkv_out);
            for t in 0..n {
                for hh in 0..nh {
                    for d in 0..dh {
                        let base = t * 3 * dim + hh * dh + d;
                        q4.data[(t * nh + hh) * dh + d] = qkv_out.data[base];
                        k4.data[(t * nh + hh) * dh + d] = qkv_out.data[base + dim];
                        v4.data[(t * nh + hh) * dh + d] = qkv_out.data[base + 2 * dim];
                    }
                }
            }
            // OpenCLIP text tower in the diffusers implementation uses FULL (non-causal) self-attention.
            eng.attention(&q4, &k4, &v4, &mut attn_out);
            attn_out.dims = vec![n, dim];
            eng.gemm(&attn_out, &layer.out_proj.0, Some(&Act::from(&[1, dim], layer.out_proj.1.clone())), &mut proj_out);
            for i in 0..h.len() {
                h.data[i] += proj_out.data[i];
            }
            normed.data.copy_from_slice(&h.data);
            ln(&mut normed, &layer.ln2.0, &layer.ln2.1, 1e-5);
            eng.gemm(&normed, &layer.fc1.0, Some(&Act::from(&[1, layer.fc1.0.rows], layer.fc1.1.clone())), &mut mid);
            gelu_inplace(&mut mid);
            eng.gemm(&mid, &layer.fc2.0, Some(&Act::from(&[1, layer.fc2.0.rows], layer.fc2.1.clone())), &mut mlp_out);
            for i in 0..h.len() {
                h.data[i] += mlp_out.data[i];
            }
        }
        let mut emb = h;
        ln(&mut emb, &self.oc_ln_final.0, &self.oc_ln_final.1, 1e-5);
        // text_projection: (dim, dim) — applied per row.
        if let Some((tp, _tpb)) = &self.oc_text_projection {
            let mut proj = Act::zeros(&[n, dim]);
            eng.gemm(&emb, tp, None, &mut proj);
            emb.data.copy_from_slice(&proj.data);
        }
        Ok(emb.data)
    }

    /// Encode a prompt -> the (77, clip_dim + oc_dim) SDXL conditioning (concat of both towers).
    pub fn encode(&self, ctx: &RunContext, prompt: &str) -> Result<Embeddings> {
        let dir = std::env::var("SDRSC_CLIP_VOCAB").unwrap_or_else(|_| "/ssd/models/clip-vocab".to_string());
        let tok = ClipTokenizer::load(std::path::Path::new(&dir))?;
        let ids = Self::ids(&tok, prompt);
        let n = ids.len().min(N_CTX);
        let eng = ctx.engine.as_ref();
        let c0 = self.embed_clip(eng, &ids, n)?;
        let c1 = self.embed_openclip(eng, &ids, n)?;
        let dim = self.clip_dim + self.oc_dim;
        let mut data = Vec::with_capacity(n * dim);
        for i in 0..n {
            data.extend_from_slice(&c0[i * self.clip_dim..(i + 1) * self.clip_dim]);
            data.extend_from_slice(&c1[i * self.oc_dim..(i + 1) * self.oc_dim]);
        }
        Ok(Embeddings::new(n, dim, data))
    }
}
/// Add a merged LoRA delta into a weight's rows [row0..row0+rows), if present.
fn add_block(w: &mut crate::ops::Weight, merged: &std::collections::HashMap<String, crate::ops::Weight>, name: &str, row0: usize, rows: usize) {
    if let Some(m) = merged.get(name) {
        let cols = w.cols;
        for r in 0..rows {
            let src = (row0 + r) * cols;
            let dst = r * cols;
            if src + cols <= m.data.len() && dst + cols <= w.data.len() {
                for c in 0..cols {
                    w.data[dst + c] += m.data[src + c];
                }
            }
        }
    }
}

/// Add a merged LoRA delta into a whole weight, if present and shape-matched.
fn add_weight(w: &mut crate::ops::Weight, merged: &std::collections::HashMap<String, crate::ops::Weight>, name: &str) {
    if let Some(m) = merged.get(name) {
        if m.data.len() == w.data.len() {
            w.data.par_iter_mut().zip(m.data.par_iter()).for_each(|(a, b)| *a += *b);
        }
    }
}
