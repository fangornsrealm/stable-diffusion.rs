//! CLIP text encoder for the SD2-style GGUFs (`cond_stage_model.transformer.text_model.*`):
//! token+position embedding, 12 (or 24) transformer layers of (LN -> self-attn -> residual,
//! LN -> MLP -> residual), final layer norm. The engine is whatever `RunContext` holds.

use crate::model_io::ModelFile;
use crate::model_io::{RunContext, load_weight, to_f32};
use crate::ops::{Act, Weight};
use crate::tensor::Embeddings;
use crate::tokenizer::ClipTokenizer;
use anyhow::{Result, ensure};
use std::path::Path;

const N_CTX: usize = 77;

struct Layer {
    ln1: (Vec<f32>, Vec<f32>),
    qkv: (Weight, Vec<f32>),
    out: (Weight, Vec<f32>),
    ln2: (Vec<f32>, Vec<f32>),
    fc1: (Weight, Vec<f32>),
    fc2: (Weight, Vec<f32>),
    n_head: usize,
    d_head: usize,
}

pub struct TextEncoder {
    layers: Vec<Layer>,
    final_ln: (Vec<f32>, Vec<f32>),
    token_emb: Vec<f32>,
    pos_emb: Vec<f32>,
    vocab_size: usize,
    dim: usize,
    n_ctx: usize,
}

/// LayerNorm with affine, host-side.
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

fn w_b(file: &crate::model_io::ModelFile, base: &str) -> Result<(Weight, Vec<f32>)> {
    Ok((load_weight(file, &format!("{base}.weight"))?, to_f32(&file.require(&format!("{base}.bias"))?)?))
}

impl TextEncoder {
    pub fn load(file: &crate::model_io::ModelFile) -> Result<Self> {
        let prefix = "cond_stage_model.transformer.text_model";
        let mut nlayers = 0usize;
        for name in file.tensor_names() {
            if let Some(rest) = name.strip_prefix(&format!("{prefix}.encoder.layers.")) {
                if let Some(dot) = rest.find('.') {
                    if let Ok(n) = rest[..dot].parse::<usize>() {
                        nlayers = nlayers.max(n + 1);
                    }
                }
            }
        }
        ensure!(nlayers > 0, "no CLIP text-encoder layers in the model");
        // Embedding tables are (vocab, dim) — NEVER transpose them (load_weight would produce a
        // dims-product-sized garbage vector; that was the multi-hour hang).
        let token_t = file.require(&format!("{prefix}.embeddings.token_embedding.weight"))?;
        // The GGUF stores the table (dim, vocab) (transposed); safetensors stores the torch layout
        // (vocab, dim). Normalize to (vocab, dim) so token rows are contiguous either way — the
        // GGUF layout gets the manual transpose, the safetensors layout is used as-is.
        let (d_stored, v_stored) = match token_t.info.dims.len() {
            2 => (token_t.info.dims[0] as usize, token_t.info.dims[1] as usize),
            _ => (1, token_t.data.len()),
        };
        let gguf_layout = matches!(file, crate::model_io::ModelFile::Gguf(_));
        let token_emb = {
            let raw = to_f32(&token_t)?;
            let (d, v) = if gguf_layout { (d_stored, v_stored) } else { (v_stored, d_stored) };
            // (d, v) -> (v, d): t[vi * d + di] = raw[di * v + vi]
            let mut t = vec![0.0f32; v * d];
            for vi in 0..v {
                for di in 0..d {
                    t[vi * d + di] = raw[di * v + vi];
                }
            }
            t
        };
        // The embedding table is (vocab, dim) after the normalization above; the model dim is the
        // second axis. Reading the first axis as the dim made every downstream shape explode (the hang).
        let dim = match token_t.info.dims.len() {
            2 if gguf_layout => token_t.info.dims[0] as usize,
            2 => token_t.info.dims[1] as usize,
            _ => token_emb.len(),
        };
        let pos_emb = if file.has(&format!("{prefix}.embeddings.position_embedding.weight")) {
            to_f32(&file.require(&format!("{prefix}.embeddings.position_embedding.weight"))?)?
        } else {
            Vec::new()
        };
        let mut layers = Vec::with_capacity(nlayers);
        for i in 0..nlayers {
            let p = format!("{prefix}.encoder.layers.{i}");
            let (qkv_w, qkv_b) = w_b(file, &format!("{p}.self_attn.q_proj"))?;
            // q/k/v/out are separate (dim, dim) linears; fold qkv by stacking rows.
            let k_w = load_weight(file, &format!("{p}.self_attn.k_proj.weight"))?;
            let v_w = load_weight(file, &format!("{p}.self_attn.v_proj.weight"))?;
            let o_w = load_weight(file, &format!("{p}.self_attn.out_proj.weight"))?;
            let k_b = to_f32(&file.require(&format!("{p}.self_attn.k_proj.bias"))?)?;
            let v_b = to_f32(&file.require(&format!("{p}.self_attn.v_proj.bias"))?)?;
            let o_b = to_f32(&file.require(&format!("{p}.self_attn.out_proj.bias"))?)?;
            // Fold q/k/v into one (3*dim, dim) weight: rows [0..dim) = q, [dim..2dim) = k, [2dim..3dim) = v.
            // Each of q/k/v/out is (dim, dim) but the Q8_0 dequant may yield fewer values than the
            // logical dims imply; copy min(len) defensively.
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
            layers.push(Layer {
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
        let final_ln = np(file, &format!("{prefix}.final_layer_norm"))?;
        let vocab_size = token_emb.len() / dim.max(1);
        Ok(TextEncoder {
            layers,
            final_ln,
            token_emb,
            pos_emb,
            vocab_size,
            dim,
            n_ctx: N_CTX,
        })
    }

    /// Encode a prompt -> (77, dim) embeddings. Empty prompt -> the CLIP empty-prompt sequence
    /// (BOS + EOS + padding), matching stable-diffusion.cpp's unconditional path.
    pub fn encode(&self, ctx: &RunContext, prompt: &str) -> Result<Embeddings> {
        let ids: Vec<u32> = if prompt.trim().is_empty() {
            let mut v = vec![crate::tokenizer::EOS; self.n_ctx];
            v[0] = crate::tokenizer::BOS;
            v
        } else {
            let dir = std::env::var("SDRSC_CLIP_VOCAB").unwrap_or_else(|_| "/ssd/models/clip-vocab".to_string());
            let tok = ClipTokenizer::load(std::path::Path::new(&dir))?;
            let mut ids = tok.encode(prompt)?;
            // CLIP truncates content to 75 tokens + BOS/EOS = 77; a longer prompt would overflow the
            // 77-position window the UNet's attention expects.
            if ids.len() > self.n_ctx {
                ids.truncate(self.n_ctx);
            }
            ids
        };
        let n = ids.len().min(self.n_ctx);
        let eng = ctx.engine.as_ref();
        let dim = self.dim;

        // token + position embedding
        let mut x = Act::zeros(&[n, dim]);
        let max_id = self.token_emb.len() / dim;
        for (i, id) in ids.iter().take(n).enumerate() {
            let id = (*id as usize).min(max_id.saturating_sub(1));
            let row = &self.token_emb[id * dim..(id + 1) * dim];
            x.data[i * dim..(i + 1) * dim].copy_from_slice(row);
        }
        if !self.pos_emb.is_empty() {
            // position_embedding.weight is (dim, n_ctx) in this GGUF (column-major per token);
            // add pos_emb[:, i] to x[:, i].
            let pc = self.pos_emb.len() / self.n_ctx;
            for i in 0..n.min(self.n_ctx) {
                for d in 0..dim.min(pc) {
                    x.data[i * dim + d] += self.pos_emb[i * pc + d];
                }
            }
        }

        let mut h = x.clone();
        let mut qkv_out = Act::zeros(&[n, 3 * dim]);
        let mut proj_out = Act::zeros(&[n, dim]);
        let mut mid = Act::zeros(&[n, dim * 4]);
        let mut mlp_out = Act::zeros(&[n, dim]);
        let mut normed = Act::zeros(&[n, dim]);
        let mut q4 = Act::zeros(&[1, self.layers[0].n_head, n, self.layers[0].d_head]);
        let mut k4 = Act::zeros(&[1, self.layers[0].n_head, n, self.layers[0].d_head]);
        let mut v4 = Act::zeros(&[1, self.layers[0].n_head, n, self.layers[0].d_head]);
        let mut attn_out = Act::zeros(&[1, self.layers[0].n_head, n, self.layers[0].d_head]);

        for (li, layer) in self.layers.iter().enumerate() {
            let nh = layer.n_head;
            let dh = layer.d_head;
            // self-attention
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
            eng.attention(&q4, &k4, &v4, &mut attn_out);
            for t in 0..n {
                for hh in 0..nh {
                    for d in 0..dh {
                        h.data[t * dim + hh * dh + d] = attn_out.data[(t * nh + hh) * dh + d];
                    }
                }
            }
            
            eng.gemm(&h, &layer.out.0, Some(&Act::from(&[1, dim], layer.out.1.clone())), &mut proj_out);
            for i in 0..h.len() {
                h.data[i] += proj_out.data[i];
            }
            
            // MLP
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
        ln(&mut emb, &self.final_ln.0, &self.final_ln.1, 1e-5);
        Ok(Embeddings::new(n, dim, emb.data))
    }
}

fn np(file: &crate::model_io::ModelFile, base: &str) -> Result<(Vec<f32>, Vec<f32>)> {
    Ok((
        to_f32(&file.require(&format!("{base}.weight"))?)?,
        to_f32(&file.require(&format!("{base}.bias"))?)?,
    ))
}

fn gelu_inplace(x: &mut Act) {
    use rayon::prelude::*;
    x.data.par_iter_mut().for_each(|v| {
        let val = *v;
        let inner = 0.7978845608028654f32 * (val + 0.044715f32 * val * val * val);
        *v = 0.5 * val * (1.0 + inner.tanh());
    });
}