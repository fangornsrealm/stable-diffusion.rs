// Level Zero kernels for the diffusion pipeline (compiled with ocloc -device bmg-g31, embedded via
// include_bytes! and loaded with zeModuleCreate). All buffers are shared USM allocations the kernel
// reaches through __global pointers. Scalars are trailing arguments in the order the host passes them.
#include "num.cl"

// x[i] = c * x[i]  (in place)
__kernel void scale(__global float* __restrict x, float c, uint n) {
  uint i = get_global_id(0);
  if (i < n) x[i] *= c;
}

// y[i] = a*x[i] + b*z[i]
__kernel void lincomb(__global const float* __restrict x, __global const float* __restrict z,
                      __global float* __restrict y, float a, float b, uint n) {
  uint i = get_global_id(0);
  if (i < n) y[i] = a * x[i] + b * z[i];
}

// y[i] = x[i] + s*z[i]
__kernel void add_scaled(__global float* __restrict x, __global const float* __restrict z,
                         float s, uint n) {
  uint i = get_global_id(0);
  if (i < n) x[i] += s * z[i];
}

// out = x / (sum(x, dim=1) + eps), row-wise. x is (rows, cols) row-major.
__kernel void norm_rows(__global const float* __restrict x, __global float* __restrict out,
                        uint rows, uint cols, float eps) {
  __local float ls[256];
  uint r = get_group_id(0);
  if (r >= rows) return;
  __global const float* xr = x + (size_t)r * cols;
  __global float* orow = out + (size_t)r * cols;
  float s = 0.0f;
  for (uint i = get_local_id(0); i < cols; i += get_local_size(0)) {
    float v = xr[i];
    s += v * v;
  }
  float sc = fdiv(1.0f, sqrt_(fdiv(block_sum(s, ls), (float)cols) + eps));
  for (uint i = get_local_id(0); i < cols; i += get_local_size(0)) orow[i] = xr[i] * sc;
}

static inline float tanh2(float x) { return tanh_(x); }
static inline float silu_(float v) { return silu(v); }

// y = gelu(x) with the tanh approximation (OpenCL GELU default).
__kernel void gelu(__global const float* __restrict x, __global float* __restrict y, uint n) {
  uint i = get_global_id(0);
  if (i >= n) return;
  float v = x[i];
  float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
  y[i] = 0.5f * v * (1.0f + tanh2(inner));
}



// y = silu(x) = x * sigmoid(x)
__kernel void silu_k(__global const float* __restrict x, __global float* __restrict y, uint n) {
  uint i = get_global_id(0);
  if (i >= n) return;
  float v = x[i];
  y[i] = v * sigmoid(v);
}

// out = silu(gate) * up  (row-pair layout: gate is rows x cols, up is rows x cols interleaved or split)
// Here gate/up are separate full tensors; out[r, c] = silu(gate[r, c]) * up[r, c].
__kernel void silu_mul_k(__global const float* __restrict gate, __global const float* __restrict up,
                         __global float* __restrict out, uint n) {
  uint i = get_global_id(0);
  if (i >= n) return;
  out[i] = silu_(gate[i]) * up[i];
}




static inline float block_max(float v, __local float* ls) {
  // workgroup reduction through local memory (the loader's subgroup ops are unreliable; see num.cl)
  uint lid = get_local_id(0);
  uint sz = get_local_size(0);
  ls[lid] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint s = sz >> 1; s > 0; s >>= 1) {
    if (lid < s) ls[lid] = fmax(ls[lid], ls[lid + s]);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  return ls[0];
}

// ---- attention (QK^T softmax V), one workgroup per query position, non-causal ----
// q: (nh_q, nq, hd) f32; k: (nh_k, nk, hd); v: (nh_k, nk, hd); out: (nh_q, nq, hd)
// heads map q head h to kv head h * nh_k / nh_q. Workgroup size 256.
__kernel void attn(__global const float* __restrict q, __global const float* __restrict k,
                   __global const float* __restrict v, __global float* __restrict out,
                   uint nh_q, uint nh_k, uint nq, uint nk, uint hd, float scale,
                   uint q_stride, uint k_stride, uint v_stride, uint o_stride) {
  // token-major: q/out (nq, nh_q, hd), k/v (nk, nh_k, hd)
  __local float ls[256];
  uint t = get_group_id(0);           // query position 0..nq-1
  if (t >= nq) return;
  uint tid = get_local_id(0);
  float ninf = as_float(0xff800000u);
  for (uint h = 0; h < nh_q; h++) {
    // score for every kv position, strided over the workgroup; keep max in local, two-pass softmax
    // pass 1: max
    float m = ninf;
    for (uint p = tid; p < nk; p += get_local_size(0)) {
      uint kvh = h * nh_k / nh_q;
      float s = 0.0f;
      for (uint d = 0; d < hd; d++)
        s += q[((size_t)t * nh_q + h) * hd + d] * k[((size_t)p * nh_k + kvh) * hd + d];
      s *= scale;
      m = fmax(m, s);
    }
    m = block_max(m, ls);
    // pass 2: exp-sum
    float l = 0.0f;
    for (uint p = tid; p < nk; p += get_local_size(0)) {
      uint kvh = h * nh_k / nh_q;
      float s = 0.0f;
      for (uint d = 0; d < hd; d++)
        s += q[((size_t)t * nh_q + h) * hd + d] * k[((size_t)p * nh_k + kvh) * hd + d];
      s = expf_(s * scale - m);
      l += s;
    }
    l = block_sum(l, ls);
    float rl = fdiv(1.0f, l);
    // pass 3: weighted V accumulate, dims strided over the workgroup
    for (uint d = tid; d < hd; d += get_local_size(0)) {
      float acc = 0.0f;
      for (uint p = 0; p < nk; p++) {
        uint kvh = h * nh_k / nh_q;
        float s = 0.0f;
        for (uint dd = 0; dd < hd; dd++)
          s += q[((size_t)t * nh_q + h) * hd + dd] * k[((size_t)p * nh_k + kvh) * hd + dd];
        s = expf_(s * scale - m) * rl;
        acc += s * v[((size_t)p * nh_k + kvh) * hd + d];
      }
      out[(((size_t)t * nh_q) + h) * hd + d] = acc;
    }
  }
}

// ---- GEMM: out (m, n) = x (m, k) @ w^T, w stored (n, k) row-major. Workgroup 256 threads; each
// thread accumulates one (row, col) output element of an 8-row block, K-loop through a local tile. ----
#define GEMM_R 8
#define GEMM_C 32
__kernel void gemm(__global const float* __restrict x, __global const float* __restrict w,
                   __global const float* __restrict bias, __global float* __restrict out,
                   uint m, uint n, uint k, uint has_bias) {
  __local float tk[GEMM_C * 64];
  uint r0 = get_group_id(0) * GEMM_R;
  if (r0 >= m) return;
  uint tid = get_local_id(0);
  uint tg = get_local_size(0);
  // threads laid out (GEMM_C cols) x (GEMM_R rows): tid -> (j, r)
  uint jj = tid / GEMM_R;        // 0..GEMM_C-1
  uint rr = tid % GEMM_R;        // 0..GEMM_R-1
  for (uint j0 = 0; j0 < (uint)n; j0 += GEMM_C) {
    float acc = 0.0f;
    uint j = j0 + jj;
    uint r = r0 + rr;
    if (j < n) {
      __global const float* wr = w + (size_t)j * k;
      for (uint k0 = 0; k0 < (uint)k; k0 += 64) {
        uint kn = min((uint)64, (uint)k - k0);
        barrier(CLK_LOCAL_MEM_FENCE);
        // cooperative load of the x tile (GEMM_R x kn)
        for (uint i = tid; i < GEMM_R * kn; i += tg) {
          uint i_r = i / kn, i_c = i % kn;
          tk[i] = (r0 + i_r < m) ? x[(size_t)(r0 + i_r) * k + k0 + i_c] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint c = 0; c < kn; c++) acc += tk[rr * kn + c] * wr[k0 + c];
      }
    }
    if (j < n && r < m) out[(size_t)r * n + j] = acc + (has_bias ? bias[j] : 0.0f);
  }
}
