//! Tensor ops. `Engine` is the backend abstraction: the L0 engine runs the OpenCL kernels on the Arc;
//! the CPU engine runs the same math with rayon. Model code goes through `Engine` only.
//!
//! L0 path design: activations live in the host heap (`Act::data`); each op uploads its inputs into
//! shared-USM buffers, launches the kernel(s) in place, then copies the output back. Shared USM makes the
//! round trip cheap and keeps the numerics host-visible for debugging. (A resident-weights GPU path can be
//! layered on later; correctness first.)

use anyhow::Result;
use rayon::prelude::*;

/// Debug aid: a call-site tag ("ops.rs:LINE") for the SDRSC_CUDA_TRACE logging, empty otherwise.
macro_rules! trace {
    ($kind:expr) => {
        if std::env::var_os("SDRSC_CUDA_TRACE").is_some() {
            format!("{}:{}+{}", file!(), line!(), $kind)
        } else {
            String::new()
        }
    };
}

/// One dense f32 activation tensor.
#[derive(Debug, Clone)]
pub struct Act {
    pub dims: Vec<usize>,
    pub data: Vec<f32>,
}

impl Act {
    pub fn zeros(dims: &[usize]) -> Self {
        let n: usize = dims.iter().product();
        Act { dims: dims.to_vec(), data: vec![0.0; n] }
    }
    pub fn from(dims: &[usize], data: Vec<f32>) -> Self {
        // The product check is informational only: quantized GGUF weights can carry fewer values than
        // their logical dims imply (see model_io::load_weight); the gemm/gelu paths guard lengths.
        if std::env::var_os("SDRSC_DEBUG").is_some() && dims.iter().product::<usize>() != data.len() {
        }
        Act { dims: dims.to_vec(), data }
    }
    pub fn len(&self) -> usize { self.data.len() }
    /// Rows x cols view (last two dims collapsed) for 2D ops.
    pub fn rows_cols(&self) -> (usize, usize) {
        match self.dims.len() {
            0 => (1, self.data.len()),
            1 => (1, self.data.len()),
            _ => {
                // The leading dims may contain 1s (a degenerate batch): the product of the LEADING
                // dims is the row count — collapsing them into the column count (the old form) made
                // a (1, n, C) attention tensor look like (n, C) and scrambled every head.
                let last = *self.dims.last().unwrap();
                let lead: usize = self.dims[..self.dims.len() - 1].iter().product();
                (lead, last)
            }
        }
    }
}

/// A weight tensor: rows x cols f32, stored row-major. Quantized GGUF weights are dequantized on load.
///
/// The `id` is the weight's identity (its address in the model's weight list): the CUDA engine keeps
/// the device copy of each id resident, so a gemm uploads its weight matrix once per model, not once
/// per call. Clones share the id (they are the same weight); a re-allocated Weight gets a new one.
#[derive(Debug, Clone)]
pub struct Weight {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
    pub id: usize,
}

impl Weight {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Weight { rows, cols, data: vec![0.0; rows * cols], id: crate::model_io::next_weight_id() }
    }
}

/// Backend trait: all tensor math the diffusion pipeline needs.
pub trait Engine: Send + Sync {
    fn name(&self) -> &str;
    /// The CUDA engine behind this backend, if any (debug/profiling hooks). Default: none.
    fn as_any_cuda(&self) -> Option<&CudaEngine> {
        None
    }
    /// out (..., n) = x (..., k) @ w^T + bias, w stored (n, k).
    fn gemm(&self, x: &Act, w: &Weight, bias: Option<&Act>, out: &mut Act);
    /// Elementwise: out = gelu_tanh(x)
    fn gelu(&self, x: &Act, out: &mut Act);
    /// Elementwise: out = silu(x)
    fn silu(&self, x: &Act, out: &mut Act);
    /// Elementwise: out = silu(a) * b
    fn silu_mul(&self, a: &Act, b: &Act, out: &mut Act);
    /// Row-wise RMS norm (no affine): out[r] = x[r] / rms(x[r])
    fn norm_rows(&self, x: &Act, eps: f32, out: &mut Act);
    /// CFG combine: out = a*x + b*z (elementwise, a/b are 1-element scalars in data[0])
    fn lincomb(&self, a: f32, x: &Act, b: f32, z: &Act, out: &mut Act);
    /// Attention: q (B, nh_q, nq, hd), k/v (B, nh_k, nk, hd) -> out (B, nh_q, nq, hd);
    /// non-causal softmax over nk keys, GQA mapping h -> h * nh_k / nh_q, scale = 1/sqrt(hd).
    fn attention(&self, q: &Act, k: &Act, v: &Act, out: &mut Act);
    /// Causal (lower-triangular) attention — the CLIP text encoder attends only to prior tokens.
    /// UNet/VAE attention is bidirectional and uses `attention`. Default runs the CPU reference;
    /// the GPU wrappers inherit it (they already fall back to `CpuEngine`).
    fn attention_causal(&self, q: &Act, k: &Act, v: &Act, out: &mut Act) {
        static CPU: std::sync::OnceLock<CpuEngine> = std::sync::OnceLock::new();
        CPU.get_or_init(Default::default).attention_causal(q, k, v, out);
    }
}

pub fn ceil_div(a: usize, b: usize) -> usize { a.div_ceil(b) }

// ---------------- CPU engine ----------------

#[derive(Default)]
pub struct CpuEngine;

impl CpuEngine {
    fn cpu_gemm_impl(&self, x: &Act, w: &Weight, bias: Option<&Act>, out: &mut Act) {
        let (_m, k, n) = (x.dims[x.dims.len() - 2], x.dims[x.dims.len() - 1], w.rows);
        // Guard every slice against a short tensor (quantized weights can carry fewer values than the
        // logical dims imply — see model_io::load_weight). Out-of-range reads yield zeros instead of
        // panicking or (worse) churning through hours of O(n^3) work on mis-shaped inputs.
        let x_len = x.data.len();
        let w_len = w.data.len();
        out.data.par_iter_mut().enumerate().for_each(|(oi, o)| {
            let r = oi / n;
            let j = oi % n;
            // The reduction axis is the *activation* row length k (the gemm contract:
            // out[r, j] = sum_{i<k} x[r, i] * w[j, i] + bias[j]). The weight's row stride is
            // w.cols, which can be SHORTER than k (a weight re-viewed as (in, out), e.g. the
            // SDXL time_embed.0 1280x320 stored as rows=320 cols=1280) — the reduction then reads
            // past the row end into the next rows (and past the buffer, yielding zeros). The Vulkan
            // kernel does exactly this (it indexes w by the row stride and reduces k values); this
            // reference must match it bit for bit, or the CPU "reference" is not a reference at all.
            let xr_start = (r * k).min(x_len);
            let xr_end = (xr_start + k).min(x_len);
            let xr = &x.data[xr_start..xr_end];
            let w_start = (j * w.cols).min(w_len);
            let w_end = (w_start + k).min(w_len);
            let wr = &w.data[w_start..w_end];
            let mut acc = 0.0f32;
            let n_i = xr.len().min(wr.len());
            for i in 0..n_i {
                acc += xr[i] * wr[i];
            }
            if let Some(b) = bias {
                acc += b.data.get(j).copied().unwrap_or(0.0);
            }
            *o = acc;
        });
    }
}

impl Engine for CpuEngine {
    fn name(&self) -> &str { "cpu" }

    fn gemm(&self, x: &Act, w: &Weight, bias: Option<&Act>, out: &mut Act) {
        let t0 = std::time::Instant::now();
        self.cpu_gemm_impl(x, w, bias, out);
        if std::env::var_os("SDRSC_DEBUG").is_some() {
            use std::sync::atomic::{AtomicU64, Ordering};
            static NS: AtomicU64 = AtomicU64::new(0);
            static CNT: AtomicU64 = AtomicU64::new(0);
            let n = CNT.fetch_add(1, Ordering::Relaxed) + 1;
            NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if n <= 8 || n % 500 == 0 {
                eprintln!("sdrsc: cpu gemm x{n} {:?} x.dims={:?} w.rows={} w.cols={}", t0.elapsed(), x.dims, w.rows, w.cols);
            }
        }
    }

    fn gelu(&self, x: &Act, out: &mut Act) {
        out.data.par_iter_mut().zip(x.data.par_iter()).for_each(|(o, &v)| {
            let inner = 0.7978845608028654 * (v + 0.044715 * v * v * v);
            *o = 0.5 * v * (1.0 + inner.tanh());
        });
    }

    fn silu(&self, x: &Act, out: &mut Act) {
        out.data.par_iter_mut().zip(x.data.par_iter()).for_each(|(o, &v)| {
            *o = v * (1.0 / (1.0 + (-v).exp()));
        });
    }

    fn silu_mul(&self, a: &Act, b: &Act, out: &mut Act) {
        out.data.par_iter_mut().zip(a.data.par_iter()).zip(b.data.par_iter()).for_each(|((o, &av), &bv)| {
            *o = av / (1.0 + (-av).exp()) * bv;
        });
    }

    fn norm_rows(&self, x: &Act, eps: f32, out: &mut Act) {
        let cols = *x.dims.last().unwrap();
        out.data.par_chunks_mut(cols).zip(x.data.par_chunks(cols)).for_each(|(o, xr)| {
            let s: f32 = xr.iter().map(|v| v * v).sum();
            let sc = 1.0 / ((s / cols as f32 + eps).sqrt());
            for i in 0..cols {
                o[i] = xr[i] * sc;
            }
        });
    }

    fn lincomb(&self, a: f32, x: &Act, b: f32, z: &Act, out: &mut Act) {
        out.data.par_iter_mut().zip(x.data.par_iter()).zip(z.data.par_iter()).for_each(|((o, &xv), &zv)| {
            *o = a * xv + b * zv;
        });
    }

    /// Token-major attention: q/k/v/out dims are (b, n, nh, hd) (the L0 `attn` kernel's convention
    /// and rustingstrata's: token-outer, head-inner — NOT head-outer as an earlier draft had it,
    /// which permuted heads and query positions for any head count > 1).
    /// q: (b, nq, nhq, hd), k: (b, nk, nhk, hd), v: (b, nk, nhk, hd), out: (b, nq, nhq, hd).
    /// GQA supported via nhk < nhq.
    fn attention(&self, q: &Act, k: &Act, v: &Act, out: &mut Act) {
        let (_b, nq, nhq, hd) = (q.dims[0], q.dims[1], q.dims[2], q.dims[3]);
        let (nk, nhk) = (k.dims[1], k.dims[2]);
        let scale = 1.0 / (hd as f32).sqrt();
        // One pass per (batch, query position): every head's scores for that position, softmax per
        // head, then the weighted V sum. The previous per-(query,head,dim) formulation recomputed
        // every score for every output dim — O(nq*nk*hd) per head instead of O(nq*nk).
        out.data
            .par_chunks_mut(nhq * hd)
            .enumerate()
            .for_each(|(bnt, oblock)| {
                let bi = bnt / nq;
                let t = bnt % nq;
                // scores[p] per head (heads loop outside; each head softmaxes on its own max).
                let mut scores = vec![0.0f32; nhq * nk];
                for h in 0..nhq {
                    let kvh = h * nhk / nhq;
                    let qo = ((bi * nq + t) * nhq + h) * hd;
                    let sc = &mut scores[h * nk..(h + 1) * nk];
                    let mut m = f32::NEG_INFINITY;
                    for p in 0..nk {
                        let ko = ((bi * nk + p) * nhk + kvh) * hd;
                        let mut s = 0.0;
                        for i in 0..hd {
                            s += q.data[qo + i] * k.data[ko + i];
                        }
                        s *= scale;
                        sc[p] = s;
                        if s > m { m = s; }
                    }
                    let l: f32 = sc.iter().map(|&s| (s - m).exp()).sum();
                    let rl = 1.0 / l;
                    for d in 0..hd {
                        let mut acc = 0.0;
                        for p in 0..nk {
                            let w = (sc[p] - m).exp() * rl;
                            let vo = ((bi * nk + p) * nhk + kvh) * hd + d;
                            acc += w * v.data[vo];
                        }
                        oblock[h * hd + d] = acc;
                    }
                }
            });
    }

    fn attention_causal(&self, q: &Act, k: &Act, v: &Act, out: &mut Act) {
        // Lower-triangular masking: query token t may attend to key positions p <= t.
        // (q, k, v are token-major (b, n, nh, hd); here nq == nk for the text encoder.)
        //
        // This is `attention` with the key range truncated to p <= t per query position — per-head
        // softmax over the MASKED keys, the GQA head mapping h -> h * nhk / nhq included. The
        // original implementation computed this correctly but indexed its output head-outer
        // ((t, h, d) = oi / (nhq*hd), ... — the head count and the query count were swapped for
        // every shape but nq == nhq), which the 16-head CLIP text encoder scrambled; the probe in
        // examples/vk_attn_probe.rs pins the semantics against an independent reference.
        let (_b, nq, nhq, hd) = (q.dims[0], q.dims[1], q.dims[2], q.dims[3]);
        let (nk, nhk) = (k.dims[1], k.dims[2]);
        let scale = 1.0 / (hd as f32).sqrt();
        out.data
            .par_chunks_mut(nhq * hd)
            .enumerate()
            .for_each(|(bnt, oblock)| {
                let bi = bnt / nq;
                let t = bnt % nq;
                let lim = nk.min(t + 1);
                let mut scores = vec![0.0f32; nhq * nk];
                for h in 0..nhq {
                    let kvh = h * nhk / nhq;
                    let qo = ((bi * nq + t) * nhq + h) * hd;
                    let sc = &mut scores[h * nk..h * nk + lim];
                    let mut m = f32::NEG_INFINITY;
                    for p in 0..lim {
                        let ko = ((bi * nk + p) * nhk + kvh) * hd;
                        let mut s = 0.0;
                        for i in 0..hd {
                            s += q.data[qo + i] * k.data[ko + i];
                        }
                        s *= scale;
                        sc[p] = s;
                        if s > m { m = s; }
                    }
                    let l: f32 = sc.iter().map(|&s| (s - m).exp()).sum();
                    let rl = 1.0 / l;
                    for d in 0..hd {
                        let mut acc = 0.0;
                        for p in 0..lim {
                            let w = (sc[p] - m).exp() * rl;
                            let vo = ((bi * nk + p) * nhk + kvh) * hd + d;
                            acc += w * v.data[vo];
                        }
                        oblock[h * hd + d] = acc;
                    }
                }
            });
    }
}

// ---------------- L0 engine ----------------

pub struct L0Engine {
    l0: crate::l0::L0,
    /// The experimental Level Zero loader wedges the device (`DEVICE_LOST`) on certain 256-thread
    /// workgroup launches (the documented gremlin class). Once that happens we route every op through
    /// the CPU engine for the rest of the run so the pipeline still completes.
    wedged: std::sync::atomic::AtomicBool,
}

impl L0Engine {
    pub fn new() -> Result<Self> {
        let l0 = crate::l0::L0::new(0)?;
        Ok(L0Engine { l0, wedged: std::sync::atomic::AtomicBool::new(false) })
    }

    pub fn is_wedged(&self) -> bool {
        self.wedged.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn set_wedged(&self) {
        self.wedged.store(true, std::sync::atomic::Ordering::Relaxed);
        self.l0.mark_wedged();
        eprintln!("sdrsc: L0 device lost — falling back to CPU for the rest of the run");
        crate::backend::blacklist("l0");
    }

    /// Upload inputs, run one kernel, copy the result out.
    fn run1(&self, name: &'static str, ins: &[&[f32]], scalars: &[u64], out_len: usize, groups: usize) -> Vec<f32> {
        let bufs: Vec<crate::l0::Buf> = ins.iter().map(|d| self.l0.upload(d).expect("upload")).collect();
        let ob = self.l0.alloc_zeroed(out_len).expect("alloc out");
        let mut args: Vec<(u32, u64)> = Vec::new();
        for (i, b) in bufs.iter().enumerate() {
            args.push((i as u32, b.addr()));
        }
        // The output buffer is the kernel's next pointer argument (index ins.len()), *before* the
        // trailing scalars — the kernels declare it between the inputs and the scalars (e.g. gemm:
        // x, w, bias, out, m, n, k, has_bias). Without it every scalar lands one slot early: the
        // kernel reads `out` as a small integer (a garbage device pointer) and faults the device
        // (DEVICE_LOST 0x70000001 at the next sync).
        args.push((bufs.len() as u32, ob.addr()));
        for (i, s) in scalars.iter().enumerate() {
            args.push((bufs.len() as u32 + 1 + i as u32, *s));
        }
        match self.l0.run(name, &args, [groups, 1, 1]) {
            Ok(()) => {}
            Err(e) => {
                // DEVICE_LOST / loader wedge: fall back to CPU for the rest of the run.
                let _ = e;
                self.set_wedged();
                return Vec::new();
            }
        }
        // Device memory: copy the result back to the host with an ordered device->host transfer.
        let mut out = vec![0.0f32; out_len];
        if let Err(e) = self.l0.download(&ob, &mut out) {
            let _ = e;
            self.set_wedged();
            return Vec::new();
        }
        out
    }
}

impl Engine for L0Engine {
    fn name(&self) -> &str {
        if self.is_wedged() { "cpu (L0 wedged)" } else { self.l0.name() }
    }

    fn gemm(&self, x: &Act, w: &Weight, bias: Option<&Act>, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.gemm(x, w, bias, out);
        }
        let (m, _k, n) = (x.dims[x.dims.len() - 2], x.dims[x.dims.len() - 1], w.rows);
        let _ = (x.dims[x.dims.len() - 1], w.cols);
        let bias_data: Vec<f32> = match bias {
            Some(b) => b.data.clone(),
            None => vec![0.0],
        };
        let has_bias = if bias.is_some() { 1 } else { 0 };
        let res = self.run1("gemm", &[&x.data, &w.data, &bias_data],
                            &[m as u64, n as u64, x.dims[x.dims.len() - 1] as u64, has_bias],
                            out.data.len(), ceil_div(m, 8));
        if res.len() == out.data.len() {
            out.data.copy_from_slice(&res);
        } else {
            self.set_wedged();
            CpuEngine.gemm(x, w, bias, out);
        }
    }

    fn gelu(&self, x: &Act, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.gelu(x, out);
        }
        let _t0 = std::time::Instant::now();
        let res = self.run1("gelu", &[&x.data], &[], out.data.len(), ceil_div(out.data.len(), 256));
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.gelu(x, out); }
    }

    fn silu(&self, x: &Act, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.silu(x, out);
        }
        let _t0 = std::time::Instant::now();
        let res = self.run1("silu_k", &[&x.data], &[], out.data.len(), ceil_div(out.data.len(), 256));
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.silu(x, out); }
    }

    fn silu_mul(&self, a: &Act, b: &Act, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.silu_mul(a, b, out);
        }
        let _t0 = std::time::Instant::now();
        let res = self.run1("silu_mul_k", &[&a.data, &b.data], &[out.data.len() as u64],
                            out.data.len(), ceil_div(out.data.len(), 256));
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.silu_mul(a, b, out); }
    }

    fn norm_rows(&self, x: &Act, eps: f32, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.norm_rows(x, eps, out);
        }
        let cols = *x.dims.last().unwrap();
        let rows = x.len() / cols;
        let _t0 = std::time::Instant::now();
        let res = self.run1("norm_rows", &[&x.data], &[rows as u64, cols as u64, eps.to_bits() as u64],
                            out.data.len(), rows);
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.norm_rows(x, eps, out); }
    }

    fn lincomb(&self, a: f32, x: &Act, b: f32, z: &Act, out: &mut Act) {
        CpuEngine.lincomb(a, x, b, z, out);
    }

    fn attention(&self, q: &Act, k: &Act, v: &Act, out: &mut Act) {
        // (dump harness removed from L0Engine)
        if self.is_wedged() {
            return CpuEngine.attention(q, k, v, out);
        }

        let (b, nq, nhq, hd) = (q.dims[0], q.dims[1], q.dims[2], q.dims[3]);
        let (nk, nhk) = (k.dims[1], k.dims[2]);
        const ATTN_MAX_GROUPS: u32 = 2048;
        if (b * nq) as u32 > ATTN_MAX_GROUPS {
            return CpuEngine.attention(q, k, v, out);
        }
        let scale = 1.0 / (hd as f32).sqrt();
        let res = self.run1("attn", &[&q.data, &k.data, &v.data],
                            &[nhq as u64, nhk as u64, nq as u64, nk as u64, hd as u64, scale.to_bits() as u64],
                            out.data.len(), b * nq);
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.attention(q, k, v, out); }
    }
}

// ---------------- CUDA engine ----------------

/// The NVIDIA CUDA backend: the same ops as the L0/Vulkan engines, run as CUDA kernels
/// (src/cuda/kernels.cu) through cudarc on a dynamically loaded libcuda. Same wedged -> CPU fallback
/// contract as the other GPU engines: the first failed launch routes every later op through the CPU
/// engine for the rest of the run.
pub struct CudaEngine {
    cu: crate::cuda::Cuda,
    wedged: std::sync::atomic::AtomicBool,
    /// Resident device copies of the weight matrices, keyed by (id, len). The length is part of the
    /// key because a conv re-view (unet.rs) reuses the original weight's `id` with different dims,
    /// and quantized GGUF weights can carry fewer values than rows*cols — two logically-distinct
    /// tensors may share an id, and caching by id alone served a stale buffer (wrong results).
    weights: std::sync::Mutex<std::collections::HashMap<(usize, usize), cudarc::driver::CudaSlice<f32>>>,
    /// Per-op timing (SDRSC_CUDA_DEBUG): calls and total time per kernel name.
    timing: std::sync::Mutex<std::collections::HashMap<&'static str, (u64, std::time::Duration)>>,
}

impl CudaEngine {
    fn timed(&self, name: &'static str, d: std::time::Duration) {
        if std::env::var_os("SDRSC_CUDA_DEBUG").is_none() {
            return;
        }
        let mut t = self.timing.lock().unwrap();
        let e = t.entry(name).or_insert((0, std::time::Duration::ZERO));
        e.0 += 1;
        e.1 += d;
    }
    fn dump_timing(&self) {
        let t = self.timing.lock().unwrap();
        let mut v: Vec<_> = t.iter().map(|(k, (n, d))| (*k, *n, d.as_secs_f64())).collect();
        v.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
        for (k, n, s) in v {
            eprintln!("sdrsc: cuda timing {k}: {n} calls, {s:.3}s total");
        }
    }

    pub fn new(device: usize) -> Result<Self> {
        let cu = crate::cuda::Cuda::new(device)?;
        Ok(CudaEngine {
            cu,
            wedged: std::sync::atomic::AtomicBool::new(false),
            weights: std::sync::Mutex::new(std::collections::HashMap::new()),
            timing: std::sync::Mutex::new(std::collections::HashMap::new()),
        })
    }
    /// Wrap an already-built CUDA context (used by the parity-check example).
    pub fn from_cuda(cu: crate::cuda::Cuda) -> Self {
        CudaEngine {
            cu,
            wedged: std::sync::atomic::AtomicBool::new(false),
            weights: std::sync::Mutex::new(std::collections::HashMap::new()),
            timing: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }

    /// Debug: the resident device copy of `w` (uploads it if needed).
    pub fn debug_weight_buf(&self, w: &Weight) -> Option<cudarc::driver::CudaSlice<f32>> {
        self.weight_buf(w)
    }
    /// Debug: download a device buffer to the host.
    pub fn debug_download(&self, b: &cudarc::driver::CudaSlice<f32>) -> Vec<f32> {
        let mut h = vec![0.0f32; b.len()];
        let _ = self.cu.memcpy_dtoh_pub(b, &mut h);
        h
    }
    /// Debug: run the gemm kernel once on the given host operands and download every buffer.
    pub fn debug_gemm_dump(&self, x: &Act, w: &Weight, bias: Option<&Act>, out_len: usize) -> anyhow::Result<Vec<Vec<f32>>> {
        let bias_data: Vec<f32> = match bias { Some(b) => b.data.clone(), None => vec![0.0] };
        let has_bias = if bias.is_some() { 1 } else { 0 };
        let m = x.dims[x.dims.len() - 2];
        let n = w.rows;
        let k = x.dims[x.dims.len() - 1];
        self.cu.run1_dump("gemm_t8", &[&x.data, &bias_data], &[m as u64, n as u64, k as u64, w.cols as u64, has_bias, out_len as u64, ((k as usize + 63) / 64).min(16) as u64], out_len, ceil_div(m, 8) as u32, 256)
    }

    /// The resident device copy of `w`, uploading it on first use. Keyed by the weight's identity
    /// (`Weight::id`); the host `data` stays the source of truth for the CPU fallback.
    fn weight_buf(&self, w: &Weight) -> Option<cudarc::driver::CudaSlice<f32>> {
        let key = (w.id, w.data.len());
        {
            let cache = self.weights.lock().unwrap();
            if let Some(b) = cache.get(&key) {
                return Some(b.clone());
            }
        }
        match self.cu.upload_f32(&w.data) {
            Ok(b) => {
                self.weights.lock().unwrap().insert(key, b.clone());
                Some(b)
            }
            Err(_) => None,
        }
    }

    fn is_wedged(&self) -> bool {
        self.wedged.load(std::sync::atomic::Ordering::Relaxed) || self.cu.is_wedged()
    }

    fn set_wedged(&self) {
        self.wedged.store(true, std::sync::atomic::Ordering::Relaxed);
        self.cu.mark_wedged();
        eprintln!("sdrsc: CUDA error — falling back to CPU for the rest of the run");
        crate::backend::blacklist("cuda");
    }

    /// Upload inputs, run one kernel, copy the result out — the mirror of L0Engine::run1 / VulkanEngine::run1.
    fn run1(&self, trace: String, name: &'static str, ins: &[&[f32]], scalars: &[u64], out_len: usize, groups: u32) -> Vec<f32> {
        if std::env::var_os("SDRSC_CUDA_TRACE").is_some() {
            eprintln!("sdrsc: cuda trace {name} @ {trace}: grid={groups} ins={:?}", ins.iter().map(|d| d.len()).collect::<Vec<_>>());
        }
        match self.cu.run1(name, ins, scalars, out_len, (groups, 1), 256) {
            Ok(out) => out,
            Err(e) => {
                if std::env::var_os("SDRSC_CUDA_DEBUG").is_some() {
                    eprintln!("sdrsc: cuda {name} failed: {e:?}");
                }
                self.set_wedged();
                Vec::new()
            }
        }
    }
}

impl Drop for CudaEngine {
    fn drop(&mut self) {
        self.dump_timing();
    }
}

impl Engine for CudaEngine {
    fn name(&self) -> &str {
        if self.is_wedged() { "cpu (cuda wedged)" } else { /* name lives behind an Arc; keep it short */ "cuda" }
    }
    fn as_any_cuda(&self) -> Option<&CudaEngine> {
        Some(self)
    }

    fn gemm(&self, x: &Act, w: &Weight, bias: Option<&Act>, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.gemm(x, w, bias, out);
        }
        let (m, _k, n) = (x.dims[x.dims.len() - 2], x.dims[x.dims.len() - 1], w.rows);
        // The weight matrix is resident on the device (uploaded once per Weight::id); only the
        // activation and the bias are staged per call.
        let w_buf = match self.weight_buf(w) {
            Some(b) => b,
            None => {
                self.set_wedged();
                return CpuEngine.gemm(x, w, bias, out);
            }
        };
        let bias_data: Vec<f32> = match bias {
            Some(b) => b.data.clone(),
            None => vec![0.0],
        };
        let has_bias = if bias.is_some() { 1 } else { 0 };
        if std::env::var_os("SDRSC_CUDA_SHAPES").is_some() {
            static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let call = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            eprintln!("sdrsc: cuda gemm #{call}: m={m} k={} n={n} w.id={} w.len={} bias={} out={}", x.dims[x.dims.len()-1], w.id, w.data.len(), bias.map(|b| b.data.len()).unwrap_or(0), out.data.len());
        }
        let t0 = std::time::Instant::now();
        // The kernel's pointer order is (x, w, bias): the resident weight goes in the middle.
        let args = [
            crate::cuda::Arg::Host(&x.data),
            crate::cuda::Arg::Resident(&w_buf),
            crate::cuda::Arg::Host(&bias_data),
        ];
        if std::env::var_os("SDRSC_CUDA_TRACE").is_some() {
            eprintln!("sdrsc: cuda trace gemm @ {}:{}: m={} k={} n={} w.id={} w.len={} grid={}",
                file!(), line!(), m, x.dims[x.dims.len() - 1], n, w.id, w.data.len(), ceil_div(m, 8));
        }
        let verify = std::env::var_os("SDRSC_CUDA_VERIFY").is_some();
        // The kernel's per-thread accumulator array holds GEMM_CPG columns per lane, so a block
        // covers n <= GEMM_CPG * GEMM_TPR columns (GEMM_TPR = 32). Wider layers would silently
        // drop columns (the kernel's `if (j >= n) break` only clamps the WRITE, the accumulator
        // array is the limit) — route them to the CPU engine instead.
        const CUDA_GEMM_MAX_N: usize = 160 * 32; // GEMM_CPG * GEMM_TPR (src/cuda/kernels.cu)
        if n > CUDA_GEMM_MAX_N {
            return CpuEngine.gemm(x, w, bias, out);
        }
        // Kernel selection (kernels.cu): gemm_t0 is the batch-mode entry point — one block per
        // x row, 256 lanes over the columns, the K-loop unrolled over ntiles 64-wide tiles
        // (ntiles in {4, 8, 16, 32} — every projection width of SD1.x/SDXL: k = 256 ... 4096).
        // gemm_t8 packs eight rows per block for the narrow-k single-image shapes (k <= 1024).
        // Wider k (SDXL's 2048/4096) has no unrolled entry point and is routed to the CPU engine.
        let kdim = x.dims[x.dims.len() - 1];
        let ntiles = (kdim + 63) / 64;
        let (kernel, grid): (&'static str, u32) = if ntiles == 4 || ntiles == 8 || ntiles == 16 || ntiles == 32 {
            ("gemm_t0", m as u32)
        } else if ntiles <= 16 && m > 1 {
            // k <= 1024 with eight rows per block: fewer blocks, more work each
            ("gemm_t8", ceil_div(m, 8) as u32)
        } else {
            return CpuEngine.gemm(x, w, bias, out);
        };
        let res = match self.cu.run1_with_bufs(trace!("gemm"), kernel, &args,
                                           &[m as u64, n as u64, kdim as u64, w.cols as u64, has_bias, out.data.len() as u64, ntiles as u64],
                                           out.data.len(), (grid, 1), 256, 0) {
            Ok(r) => r,
            Err(e) => {
                if std::env::var_os("SDRSC_CUDA_DEBUG").is_some() {
                    eprintln!("sdrsc: cuda gemm failed: {e:?}");
                }
                self.set_wedged();
                return CpuEngine.gemm(x, w, bias, out);
            }
        };
        self.timed("gemm", t0.elapsed());
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.gemm(x, w, bias, out); }
        if verify {
            let mut refout = Act::zeros(&[m, n]);
            CpuEngine.gemm(x, w, bias, &mut refout);
            let bad = out.data.iter().zip(refout.data.iter()).filter(|p| { let (a, b) = *p; !((a - b).abs() <= 1e-2 + 1e-2 * b.abs()) }).count();
            eprintln!("sdrsc: cuda verify gemm m={} k={} n={}: mismatched={}/{} w.len={} w.id={} x.len={} out.len={}",
                m, x.dims[x.dims.len()-1], n, bad, out.data.len(), w.data.len(), w.id, x.data.len(), out.data.len());
            if bad > 0 {
                // dump the first few mismatches
                for (i, (a, b)) in out.data.iter().zip(refout.data.iter()).enumerate() {
                    if !((a - b).abs() <= 1e-2 + 1e-2 * b.abs()) {
                        eprintln!("sdrsc:   first mismatch at {i}: gpu={a} cpu={b} (row {}, col {})", i / n, i % n);
                        break;
                    }
                }
                if std::env::var_os("SDRSC_DUMP_OPERANDS").is_some() {
                    let dir = "/tmp/alter-zero-1028/18f562b46c06011b-784/scratchpad";
                    let dump = |name: &str, v: &[f32]| {
                        let mut b = Vec::with_capacity(v.len() * 4);
                        for x in v { b.extend_from_slice(&x.to_le_bytes()); }
                        std::fs::write(format!("{dir}/{name}.f32"), &b).ok();
                    };
                    dump("op_x", &x.data);
                    dump("op_w", &w.data);
                    dump("op_out_gpu", &out.data);
                    dump("op_out_cpu", &refout.data);
                    eprintln!("sdrsc: dumped operands (m={m} k={} n={})", x.dims[x.dims.len()-1], n);
                }
            }
        }
    }

    fn gelu(&self, x: &Act, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.gelu(x, out);
        }
        let res = self.run1(trace!("gelu"), "gelu", &[&x.data], &[out.data.len() as u64], out.data.len(), ceil_div(out.data.len(), 256) as u32);
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.gelu(x, out); }
    }

    fn silu(&self, x: &Act, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.silu(x, out);
        }
        let res = self.run1(trace!("silu_k"), "silu_k", &[&x.data], &[out.data.len() as u64], out.data.len(), ceil_div(out.data.len(), 256) as u32);
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.silu(x, out); }
    }

    fn silu_mul(&self, a: &Act, b: &Act, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.silu_mul(a, b, out);
        }
        let res = self.run1(trace!("silu_mul_k"), "silu_mul_k", &[&a.data, &b.data], &[out.data.len() as u64],
                            out.data.len(), ceil_div(out.data.len(), 256) as u32);
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.silu_mul(a, b, out); }
    }

    fn norm_rows(&self, x: &Act, eps: f32, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.norm_rows(x, eps, out);
        }
        let cols = *x.dims.last().unwrap();
        let rows = x.len() / cols;
        let res = self.run1(trace!("norm_rows"), "norm_rows", &[&x.data],
                            &[rows as u64, cols as u64, eps.to_bits() as u64],
                            out.data.len(), rows as u32);
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.norm_rows(x, eps, out); }
    }

    fn lincomb(&self, a: f32, x: &Act, b: f32, z: &Act, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.lincomb(a, x, b, z, out);
        }
        let _t0 = std::time::Instant::now();
        let res = self.run1(trace!("lincomb"), "lincomb", &[&x.data, &z.data],
                            &[out.data.len() as u64, a.to_bits() as u64, b.to_bits() as u64],
                            out.data.len(), ceil_div(out.data.len(), 256) as u32);
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.lincomb(a, x, b, z, out); }
    }

    fn attention(&self, q: &Act, k: &Act, v: &Act, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.attention(q, k, v, out);
        }
        let (b, nq, nhq, hd) = (q.dims[0], q.dims[1], q.dims[2], q.dims[3]);
        let (nk, nhk) = (k.dims[1], k.dims[2]);
        let scale = 1.0 / (hd as f32).sqrt();
        let t0 = std::time::Instant::now();
        // The kernel scores each (query, head) pair in ATTN_CHUNK-wide chunks through a small
        // dynamic shared buffer (kernels.cu's attn): the grid is (nq, nh_q) and the shared size
        // is min(nk, ATTN_CHUNK)*4 bytes. Requesting nk*4 (384 KiB at SDXL 1024x768 self-attn)
        // exceeds the 99 KiB opt-in max and the launch fails outright — which wedged the engine
        // to the CPU mid-run.
        const ATTN_CHUNK: usize = 2048;
        let shared = (nk.min(ATTN_CHUNK) as u64 * 4) as u32;
        // The compile-time-HD entry points (kernels.cu's ATTN_FAST): the score loops fully
        // unroll for the real head dims. The generic `attn` is the fallback for odd shapes.
        let kernel: &'static str = match hd {
            64 => "attn_hd64",
            128 => "attn_hd128",
            256 => "attn_hd256",
            _ => "attn",
        };
        let res = self.cu.run1_with_bufs(trace!("attn"), kernel,
                            &[crate::cuda::Arg::Host(&q.data), crate::cuda::Arg::Host(&k.data), crate::cuda::Arg::Host(&v.data)],
                            &[nhq as u64, nhk as u64, nq as u64, nk as u64, hd as u64, scale.to_bits() as u64],
                            out.data.len(), ((b * nq) as u32, nhq as u32), 256, shared)
                        .map_err(|e| { self.set_wedged(); e })
                        .unwrap_or_else(|e| { eprintln!("sdrsc: cuda attn failed: {e}"); Vec::new() });
        self.timed("attn", t0.elapsed());
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.attention(q, k, v, out); }
    }

    fn attention_causal(&self, q: &Act, k: &Act, v: &Act, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.attention_causal(q, k, v, out);
        }
        let (b, nq, nhq, hd) = (q.dims[0], q.dims[1], q.dims[2], q.dims[3]);
        let (nk, nhk) = (k.dims[1], k.dims[2]);
        let scale = 1.0 / (hd as f32).sqrt();
        let t0 = std::time::Instant::now();
        // The causal kernel caches the whole score row (nk floats) in shared memory; the text
        // encoder's nk is 77, so the dynamic shared request is tiny.
        let shared = (nk as u64 * 4) as u32;
        let res = self.cu.run1_with_bufs(trace!("attn_causal"), "attn_causal",
                            &[crate::cuda::Arg::Host(&q.data), crate::cuda::Arg::Host(&k.data), crate::cuda::Arg::Host(&v.data)],
                            &[nhq as u64, nhk as u64, nq as u64, nk as u64, hd as u64, scale.to_bits() as u64],
                            out.data.len(), ((b * nq) as u32, nhq as u32), 256, shared)
                        .map_err(|e| { self.set_wedged(); e })
                        .unwrap_or_else(|e| { eprintln!("sdrsc: cuda attn_causal failed: {e}"); Vec::new() });
        self.timed("attn_causal", t0.elapsed());
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.attention_causal(q, k, v, out); }
    }
}

// ---------------- HIP engine ----------------

/// The AMD HIP/ROCm backend: the same ops as the CUDA engine, run as HIP kernels (src/hip/kernels.cu)
/// through the HIP runtime loaded by name on libamdhip64. Same wedged -> CPU fallback contract as
/// the other GPU engines: the first failed launch routes every later op through the CPU engine for
/// the rest of the run.
pub struct HipEngine {
    hip: crate::hip::Hip,
    wedged: std::sync::atomic::AtomicBool,
    /// Resident device copies of the weight matrices, keyed by (id, data length) — the same
    /// upload-once cache as CudaEngine. The length is part of the key because a conv re-view
    /// (unet.rs) reuses the original weight's `id`, and quantized GGUF weights can carry fewer
    /// values than rows*cols, so two logically-distinct tensors may share an id.
    weights: std::sync::Mutex<std::collections::HashMap<(usize, usize), crate::hip::DevBuf>>,
}

impl HipEngine {
    pub fn new(device: usize) -> Result<Self> {
        let hip = crate::hip::Hip::new(device)?;
        Ok(HipEngine {
            hip,
            wedged: std::sync::atomic::AtomicBool::new(false),
            weights: std::sync::Mutex::new(std::collections::HashMap::new()),
        })
    }

    fn is_wedged(&self) -> bool {
        self.wedged.load(std::sync::atomic::Ordering::Relaxed) || self.hip.is_wedged()
    }

    fn set_wedged(&self) {
        self.wedged.store(true, std::sync::atomic::Ordering::Relaxed);
        self.hip.mark_wedged();
        eprintln!("sdrsc: HIP error — falling back to CPU for the rest of the run");
        crate::backend::blacklist("hip");
    }

    /// The resident device copy of `w`, uploading it on first use.
    fn weight_buf(&self, w: &Weight) -> Option<crate::hip::DevBuf> {
        let key = (w.id, w.data.len());
        {
            let cache = self.weights.lock().unwrap();
            if let Some(b) = cache.get(&key) {
                return Some(*b);
            }
        }
        match self.hip.upload_f32(&w.data) {
            Ok(b) => {
                self.weights.lock().unwrap().insert(key, b);
                Some(b)
            }
            Err(_) => None,
        }
    }

    /// Upload inputs, run one kernel, copy the result out — the mirror of CudaEngine::run1.
    fn run1(&self, name: &'static str, ins: &[&[f32]], scalars: &[u64], out_len: usize, grid: u32) -> Vec<f32> {
        match self.hip.run1(name, ins, scalars, out_len, grid, 256) {
            Ok(out) => out,
            Err(e) => {
                if std::env::var_os("SDRSC_HIP_DEBUG").is_some() {
                    eprintln!("sdrsc: hip {name} failed: {e:?}");
                }
                self.set_wedged();
                Vec::new()
            }
        }
    }
}

impl Engine for HipEngine {
    fn name(&self) -> &str {
        if self.is_wedged() {
            "cpu (hip wedged)"
        } else {
            self.hip.name()
        }
    }

    fn gemm(&self, x: &Act, w: &Weight, bias: Option<&Act>, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.gemm(x, w, bias, out);
        }
        let (m, _k, n) = (x.dims[x.dims.len() - 2], x.dims[x.dims.len() - 1], w.rows);
        let w_buf = match self.weight_buf(w) {
            Some(b) => b,
            None => {
                self.set_wedged();
                return CpuEngine.gemm(x, w, bias, out);
            }
        };
        let bias_data: Vec<f32> = match bias {
            Some(b) => b.data.clone(),
            None => vec![0.0],
        };
        let has_bias = if bias.is_some() { 1 } else { 0 };
        // The kernel's pointer order is (x, w, bias): the resident weight goes in the middle.
        let args = [
            crate::hip::Arg::Host(&x.data),
            crate::hip::Arg::Resident(w_buf),
            crate::hip::Arg::Host(&bias_data),
        ];
        if std::env::var_os("SDRSC_HIP_TRACE").is_some() {
            eprintln!("sdrsc: hip gemm m={m} n={n} k={} x.len={} w.len={} w.rows={} w.cols={} bias={} out.len={}",
                x.dims[x.dims.len()-1], x.data.len(), w.data.len(), w.rows, w.cols, bias.map(|b|b.data.len()).unwrap_or(0), out.data.len());
        }
        let res = match self.hip.run1_with_bufs("gemm", &args,
                                               &[m as u64, n as u64, x.dims[x.dims.len() - 1] as u64, has_bias, w.data.len() as u64],
                                               out.data.len(), ceil_div(m * n, 256) as u32, 256) {
            Ok(r) => r,
            Err(e) => {
                if std::env::var_os("SDRSC_HIP_DEBUG").is_some() {
                    eprintln!("sdrsc: hip gemm failed: {e:?}");
                }
                self.set_wedged();
                return CpuEngine.gemm(x, w, bias, out);
            }
        };
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.gemm(x, w, bias, out); }
    }

    fn gelu(&self, x: &Act, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.gelu(x, out);
        }
        let res = self.run1("gelu", &[&x.data], &[out.data.len() as u64], out.data.len(), ceil_div(out.data.len(), 256) as u32);
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.gelu(x, out); }
    }

    fn silu(&self, x: &Act, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.silu(x, out);
        }
        let res = self.run1("silu_k", &[&x.data], &[out.data.len() as u64], out.data.len(), ceil_div(out.data.len(), 256) as u32);
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.silu(x, out); }
    }

    fn silu_mul(&self, a: &Act, b: &Act, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.silu_mul(a, b, out);
        }
        let res = self.run1("silu_mul_k", &[&a.data, &b.data], &[out.data.len() as u64],
                            out.data.len(), ceil_div(out.data.len(), 256) as u32);
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.silu_mul(a, b, out); }
    }

    fn norm_rows(&self, x: &Act, eps: f32, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.norm_rows(x, eps, out);
        }
        let cols = *x.dims.last().unwrap();
        let rows = x.len() / cols;
        let res = self.run1("norm_rows", &[&x.data],
                            &[rows as u64, cols as u64, eps.to_bits() as u64],
                            out.data.len(), rows as u32);
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.norm_rows(x, eps, out); }
    }

    fn lincomb(&self, a: f32, x: &Act, b: f32, z: &Act, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.lincomb(a, x, b, z, out);
        }
        let res = self.run1("lincomb", &[&x.data, &z.data],
                            &[out.data.len() as u64, a.to_bits() as u64, b.to_bits() as u64],
                            out.data.len(), ceil_div(out.data.len(), 256) as u32);
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.lincomb(a, x, b, z, out); }
    }

    fn attention(&self, q: &Act, k: &Act, v: &Act, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.attention(q, k, v, out);
        }

        let (b, nq, nhq, hd) = (q.dims[0], q.dims[1], q.dims[2], q.dims[3]);
        let (nk, nhk) = (k.dims[1], k.dims[2]);
        // The attn kernel is one 256-thread workgroup per query position; ANV (Mesa 26.2, BMG)
        // wedges the device (ERROR_DEVICE_LOST) on large dispatches (4096 groups at 512px wedged
        // intermittently, 16384 at 1024px always). Below the threshold it is correct and fast.
        const ATTN_MAX_GROUPS: u32 = 2048;
        if (b * nq) as u32 > ATTN_MAX_GROUPS {
            return CpuEngine.attention(q, k, v, out);
        }
        let scale = 1.0 / (hd as f32).sqrt();
        let res = self.run1("attn", &[&q.data, &k.data, &v.data],
                            &[nhq as u64, nhk as u64, nq as u64, nk as u64, hd as u64, scale.to_bits() as u64],
                            out.data.len(), (b * nq) as u32);
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.attention(q, k, v, out); }
    }
}

// ---------------- Vulkan engine ----------------

/// One operand of a Vulkan kernel run, in the kernel's argument order: either staged from the host
/// (a slice copied into the persistent staging pool) or a device address passed through as-is (a
/// device-resident weight). The kernel reads the operands in the order the engine lists them —
/// the gemm kernel expects (x, w, bias, out); an earlier draft passed (x, bias, w, out) and the
/// kernel read the 1-element no-bias placeholder as the weight matrix (every output zero).
pub enum VkArg<'a> {
    Host(&'a [f32]),
    Dev(u64),
}

/// The "vulcan" backend: the same ops as the L0 engine, run as Vulkan compute kernels through ash
/// (src/vulkan/shaders/kernels.comp). Same wedged -> CPU fallback contract as L0Engine: the first
/// failed submission routes every later op through theCPU engine for the rest of the run.
pub struct VulkanEngine {
    vk: crate::vulkan::Vk,
    wedged: std::sync::atomic::AtomicBool,
}

impl Clone for VulkanEngine {
    fn clone(&self) -> Self {
        VulkanEngine { vk: self.vk.clone(), wedged: std::sync::atomic::AtomicBool::new(false) }
    }
}

impl VulkanEngine {
    pub fn new(device: usize) -> Result<Self> {
        let vk = crate::vulkan::Vk::new(device)?;
        Ok(VulkanEngine { vk, wedged: std::sync::atomic::AtomicBool::new(false) })
    }
    pub fn vk_alloc_pub(&self, elems: usize) -> Result<(ash::vk::Buffer, ash::vk::DeviceMemory)> { self.vk.alloc(elems) }
    pub fn vk_upload_pub(&self, b: ash::vk::Buffer, data: &[f32]) -> Result<()> { self.vk.upload(b, data) }
    pub fn vk_addr_pub(&self, b: ash::vk::Buffer) -> u64 { self.vk.addr(b) }
    pub fn vk_run_pub(&self, kernel: &'static str, addrs: &[u64], scalars: &[u64], groups: [u32; 3]) -> Result<()> { self.vk.run(kernel, addrs, scalars, groups) }
    pub fn vk_download_pub(&self, b: ash::vk::Buffer, out: &mut [f32]) -> Result<()> { self.vk.download(b, out) }
    pub fn vk_addr_words(&self) -> &[u64] { self.vk.dbg_addr() }
    pub fn vk_run(&self, kernel: &'static str, addrs: &[u64], scalars: &[u64], groups: [u32; 3]) -> anyhow::Result<()> { self.vk.run(kernel, addrs, scalars, groups) }
    pub fn vk_alloc(&self, elems: usize) -> anyhow::Result<(ash::vk::Buffer, ash::vk::DeviceMemory)> { self.vk.alloc(elems) }
    pub fn vk_addr(&self, b: ash::vk::Buffer) -> u64 { self.vk.addr(b) }
    pub fn vk_download(&self, b: ash::vk::Buffer, out: &mut [f32]) -> anyhow::Result<()> { self.vk.download(b, out) }
    pub fn vk_out_buf_pub(&self, elems: usize) -> anyhow::Result<(ash::vk::Buffer, ash::vk::DeviceMemory)> { self.vk.out_buffer(elems) }
    pub fn vk_stage_in_pub(&self, data: &[f32]) -> u64 { self.vk.stage_in(data).unwrap_or(0) }
    pub fn vk_stage_read_pub(&self, off: usize, len: usize) -> Vec<f32> { self.vk.stage_read(off, len) }
    pub fn vk_stage_size_pub(&self) -> usize { self.vk.stage_size() }
    pub fn vk_stage_base_pub(&self) -> u64 { self.vk.stage_base_addr() }
    pub fn vk_stage_ptr_pub(&self) -> *mut u8 { self.vk.stage_ptr() }
    pub fn vk_addr_ptr_pub(&self) -> *mut u64 { self.vk.addr_ptr_pub() }
    pub fn memory_types_pub(&self) -> Vec<(ash::vk::MemoryPropertyFlags, String)> { self.vk.memory_types_pub() }
    pub fn vk_alloc_dev_pub(&self, elems: usize) -> anyhow::Result<(ash::vk::Buffer, ash::vk::DeviceMemory)> { self.vk.alloc_dev(elems) }
    pub fn weight_buf_pub(&self, id: usize, data: &[f32]) -> anyhow::Result<(ash::vk::Buffer, ash::vk::DeviceMemory)> { self.vk.weight_buf(id, data) }
    pub fn is_wedged_pub(&self) -> bool { self.is_wedged() }
    pub fn read_mapped_pub(&self, mem: ash::vk::DeviceMemory, off: usize, len: usize) -> Vec<f32> { self.vk.read_mapped(mem, off, len) }
    pub fn max_smem_pub(&self) -> u32 { self.vk.max_smem_pub() }

    fn is_wedged(&self) -> bool {
        self.wedged.load(std::sync::atomic::Ordering::Relaxed) || self.vk.is_wedged()
    }

    fn set_wedged(&self) {
        self.wedged.store(true, std::sync::atomic::Ordering::Relaxed);
        self.vk.mark_wedged();
        self.vk.clear_weights();
        eprintln!("sdrsc: Vulkan device lost — falling back to CPU for the rest of the run");
        crate::backend::blacklist("vulkan");
    }

    /// Upload inputs, run one kernel, copy the result out (the mirror of L0Engine::run1).
    fn run1(&self, name: &'static str, ins: &[&[f32]], scalars: &[u64], out_len: usize, groups: u32) -> Vec<f32> {
        let args: Vec<VkArg> = ins.iter().map(|d| VkArg::Host(d)).collect();
        self.run1_addr(name, &args, scalars, out_len, groups)
    }

    /// Start of an op: the previously staged operands are dead, so the staging pool's bump offset
    /// resets (the pool itself is kept). Without this the offset grew on every stage_in and the pool
    /// grew without bound over a long run (OOM).
    #[inline]
    fn stage_op_start(&self) { self.vk.stage_reset(); }

    /// Like `run1`, but the operands arrive in the KERNEL's argument order as `VkArg`s: `Host`
    /// slices are staged through the persistent staging pool, `Dev` addresses are passed through.
    /// The order is preserved exactly — the kernel's buffer references (BUF(0), BUF(1), ...) map
    /// one-to-one onto this list (plus the output buffer appended last).
    fn run1_addr(&self, name: &'static str, args: &[VkArg<'_>], scalars: &[u64], out_len: usize, groups: u32) -> Vec<f32> {
        self.stage_op_start();
        let mut addrs: Vec<u64> = Vec::with_capacity(args.len() + 1);
        let mut ok = true;
        for a in args {
            match a {
                VkArg::Host(d) => match self.vk.stage_in(d) {
                    Ok(addr) => addrs.push(addr),
                    Err(_) => { ok = false; break; }
                },
                VkArg::Dev(addr) => addrs.push(*addr),
            }
        }
        let out_pair = if ok { self.vk.out_buffer(out_len).ok() } else { None };
        if let Some((b, _)) = &out_pair {
            addrs.push(self.vk.addr(*b));
        }
        let r = if ok && out_pair.is_some() {
            self.vk.run(name, &addrs, scalars, [groups, 1, 1])
        } else {
            Err(anyhow::anyhow!("vulkan staging failed"))
        };
        let mut out = vec![0.0f32; out_len];
        if let Some((b, _)) = &out_pair {
            if r.is_ok() {
                if self.vk.download(*b, &mut out).is_err() {
                    self.set_wedged();
                }
            } else {
                self.set_wedged();
            }
        }
        if let Some((b, m)) = out_pair {
            self.vk.free(b, m);
        }
        out
    }
}

impl Engine for VulkanEngine {
    fn name(&self) -> &str {
        if self.is_wedged() { "cpu (vulkan wedged)" } else { self.vk.name() }
    }

    fn gemm(&self, x: &Act, w: &Weight, bias: Option<&Act>, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.gemm(x, w, bias, out);
        }
        let (m, _k, n) = (x.dims[x.dims.len() - 2], x.dims[x.dims.len() - 1], w.rows);
        let bias_data: Vec<f32> = match bias {
            Some(b) => b.data.clone(),
            None => vec![0.0],
        };
        let has_bias = if bias.is_some() { 1 } else { 0 };
        // ANV (Mesa 26.2, BMG) wedges the device on very large gemm dispatches at 1024px
        // (m = 16384 rows -> 2048 groups measured wedging once; the attn guard above keeps the
        // 16384-group attn dispatches off the GPU). Cap the row-block count likewise.
        const GEMM_MAX_GROUPS: u32 = 4096;
        let groups = ceil_div(m, 8) as u32;
        if groups > GEMM_MAX_GROUPS {
            return CpuEngine.gemm(x, w, bias, out);
        }
        // The weight is uploaded ONCE and stays device-resident (VRAM on a dGPU); only the
        // activation + bias + output travel through the staging pool per op.
        let w_addr = match self.vk.weight_buf(w.id, &w.data) {
            Ok((b, _)) => self.vk.addr(b),
            Err(_) => {
                self.set_wedged();
                return CpuEngine.gemm(x, w, bias, out);
            }
        };
        // The kernel's operand order is (x, w, bias, out): the weight is device-resident (middle),
        // the bias is staged. An earlier draft passed (x, bias, w, out) — the kernel read the
        // 1-element no-bias placeholder as the weight matrix and every output came back zero.
        // The weight's row stride is w.cols (the Weight's `cols`), NOT k: a weight can carry more
        // values per row than the activation's reduction axis (the SDXL time_embed.0 1280x320 is
        // stored as rows=320 cols=1280). The kernel indexes w by w_stride (pc.u[4]); passing k there
        // served the wrong rows (the time-embedding scramble). w_stride defaults to k in the kernel
        // when it is 0.
        let res = self.run1_addr("gemm", &[VkArg::Host(&x.data), VkArg::Dev(w_addr), VkArg::Host(&bias_data)],
                                  &[m as u64, n as u64, x.dims[x.dims.len() - 1] as u64, has_bias, w.cols as u64],
                                  out.data.len(), groups);
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.gemm(x, w, bias, out); }
    }

    fn gelu(&self, x: &Act, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.gelu(x, out);
        }
        let res = self.run1("gelu", &[&x.data], &[out.data.len() as u64], out.data.len(), ceil_div(out.data.len(), 256) as u32);
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.gelu(x, out); }
    }

    fn silu(&self, x: &Act, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.silu(x, out);
        }
        let res = self.run1("silu", &[&x.data], &[out.data.len() as u64], out.data.len(), ceil_div(out.data.len(), 256) as u32);
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.silu(x, out); }
    }

    fn silu_mul(&self, a: &Act, b: &Act, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.silu_mul(a, b, out);
        }
        let res = self.run1("silu_mul", &[&a.data, &b.data], &[out.data.len() as u64],
                            out.data.len(), ceil_div(out.data.len(), 256) as u32);
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.silu_mul(a, b, out); }
    }

    fn norm_rows(&self, x: &Act, eps: f32, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.norm_rows(x, eps, out);
        }
        let cols = *x.dims.last().unwrap();
        let rows = x.len() / cols;
        let res = self.run1("norm_rows", &[&x.data],
                            &[rows as u64, cols as u64, eps.to_bits() as u64],
                            out.data.len(), rows as u32);
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.norm_rows(x, eps, out); }
    }

    fn lincomb(&self, a: f32, x: &Act, b: f32, z: &Act, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.lincomb(a, x, b, z, out);
        }
        let res = self.run1("lincomb", &[&x.data, &z.data],
                            &[out.data.len() as u64, a.to_bits() as u64, b.to_bits() as u64],
                            out.data.len(), ceil_div(out.data.len(), 256) as u32);
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.lincomb(a, x, b, z, out); }
    }

    fn attention(&self, q: &Act, k: &Act, v: &Act, out: &mut Act) {
        if self.is_wedged() {
            return CpuEngine.attention(q, k, v, out);
        }

        let (b, nq, nhq, hd) = (q.dims[0], q.dims[1], q.dims[2], q.dims[3]);
        let (nk, nhk) = (k.dims[1], k.dims[2]);
        // The attn kernel is one 256-thread workgroup per query position; ANV (Mesa 26.2, BMG)
        // wedges the device (ERROR_DEVICE_LOST) on large dispatches (4096 groups at 512px wedged
        // intermittently, 16384 at 1024px always). Below the threshold it is correct and fast.
        const ATTN_MAX_GROUPS: u32 = 2048;
        if (b * nq) as u32 > ATTN_MAX_GROUPS {
            return CpuEngine.attention(q, k, v, out);
        }
        let scale = 1.0 / (hd as f32).sqrt();
        let res = self.run1("attn", &[&q.data, &k.data, &v.data],
                            &[nhq as u64, nhk as u64, nq as u64, nk as u64, hd as u64, scale.to_bits() as u64],
                            out.data.len(), (b * nq) as u32);
        if res.len() == out.data.len() { out.data.copy_from_slice(&res); } else { self.set_wedged(); CpuEngine.attention(q, k, v, out); }
    }
}
