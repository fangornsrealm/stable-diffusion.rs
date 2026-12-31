// CUDA compute kernels for the sdrsc diffusion pipeline. The numerics mirror the L0 OpenCL kernels
// (src/l0/ocl/sd.cl, attn.cl) and the Vulkan GLSL ones (src/vulkan/shaders/kernels.comp) one for one, so
// all three backends produce the same results within float rounding.
//
// One source, many kernels: the host (src/cuda/mod.rs) compiles it per architecture with NVRTC (feature
// `cuda-rtc`) or ships the prebuilt cubin (src/cuda/bin/). Kernels take the operands as raw device
// pointers (cudarc CudaSlice device ptrs) and the scalars as trailing 64-bit words, in the order the
// Rust host passes them — the same contract as the L0 backend's run1().
//
// Requires sm_70 or newer (Volta and later). All launches use 256-thread blocks unless noted.

#include <cuda_runtime.h>

#define __local __shared__
typedef unsigned int uint;

// ---------------------------------------------------------------- block reductions (num.cl) ----------
// A block reduction through shared memory, the CUDA equivalent of the L0 kernels' block_sum/block_max:
// every thread hits every barrier (a divergent barrier is UB), threads past the useful work hold the
// identity (0 for sum, -inf for max), so the tree below is always run in full.

__device__ __forceinline__ float block_sum_(float v) {
  __shared__ float red[256];
  const uint tid = threadIdx.x;
  red[tid] = v;
  __syncthreads();
  #pragma unroll
  for (uint s = 128; s > 0; s >>= 1) {
    if (tid < s) red[tid] += red[tid + s];
    __syncthreads();
  }
  return red[0];
}

__device__ __forceinline__ float block_max_(float v) {
  __shared__ float red[256];
  const uint tid = threadIdx.x;
  red[tid] = v;
  __syncthreads();
  #pragma unroll
  for (uint s = 128; s > 0; s >>= 1) {
    if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
    __syncthreads();
  }
  return red[0];
}

// ---------------------------------------------------------------- elementwise kernels ----------------

// y[i] = gelu_tanh(x[i]) — the exact form of CpuEngine::gelu / sd.cl's `gelu`.
extern "C" __global__ void gelu(const float* __restrict x, float* __restrict y, unsigned long long n) {
  const uint i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = x[i];
  const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
  y[i] = 0.5f * v * (1.0f + tanhf(inner));
}

// y[i] = silu(x[i]) = x / (1 + exp(-x)) — the CpuEngine's exact silu form (one division).
extern "C" __global__ void silu_k(const float* __restrict x, float* __restrict y, unsigned long long n) {
  const uint i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = x[i];
  y[i] = v / (1.0f + __expf(-v));
}

// out[i] = silu(a[i]) * b[i]
extern "C" __global__ void silu_mul_k(const float* __restrict a, const float* __restrict b,
                                       float* __restrict out, unsigned long long n) {
  const uint i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float av = a[i];
  out[i] = (av / (1.0f + __expf(-av))) * b[i];
}

// out[i] = alpha * x[i] + beta * z[i]. The scalars arrive as 64-bit words holding float bits
// (the host passes f32::to_bits), matching the Vulkan kernel's PCF reads.
extern "C" __global__ void lincomb(const float* __restrict x, const float* __restrict z,
                                    float* __restrict out, unsigned long long n,
                                    unsigned long long alpha, unsigned long long beta) {
  const uint i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float av = __uint_as_float((unsigned)alpha);
  const float bv = __uint_as_float((unsigned)beta);
  out[i] = av * x[i] + bv * z[i];
}

// ---------------------------------------------------------------- norm_rows ----------------
// out[r] = x[r] / sqrt(mean(x[r]^2) + eps), row-wise. One block per row (the host dispatches rows
// blocks); threads stride the row, then a block reduction sums the squares.
extern "C" __global__ void norm_rows(const float* __restrict x, float* __restrict out,
                                      unsigned long long rows, unsigned long long cols,
                                      unsigned long long eps_bits) {
  const uint r = blockIdx.x;
  if (r >= rows) return;
  const float epsv = __uint_as_float((unsigned)eps_bits);
  const float* __restrict xr = x + (size_t)r * cols;
  float* __restrict orow = out + (size_t)r * cols;
  const uint tid = threadIdx.x;
  float s = 0.0f;
  for (uint i = tid; i < cols; i += blockDim.x) {
    const float v = xr[i];
    s += v * v;
  }
  const float sc = 1.0f / sqrtf(block_sum_(s) / (float)cols + epsv);
  for (uint i = tid; i < cols; i += blockDim.x) orow[i] = xr[i] * sc;
}

// ---------------------------------------------------------------- gemm ----------------
// out (m, n) = x (m, k) @ w^T (+ bias[j] when has_bias), w stored (n, k) row-major. One block per
// GEMM_R-row block of x; the K-loop stages an x tile in shared memory, exactly as sd.cl's `gemm` does.
//
// Thread mapping (256 threads): the block computes GEMM_R rows; the threads split into GEMM_R
// row-groups of GEMM_TPR = 256/GEMM_R threads, each group striding over the row's n-columns
// (column j = lane + c*GEMM_TPR). Every thread of the block hits every __syncthreads the same
// number of times — a divergent barrier is UB and produced the illegal-address wedges and dropped
// columns this replaced (the old `jj = tid / GEMM_R` mapping only covered GEMM_C*GEMM_R of the
// 256 threads whenever n > GEMM_C, silently zeroing columns lane..n).
// The per-thread accumulator array: GEMM_CPG floats per thread, GEMM_R rows per block, so a
// block covers n <= GEMM_CPG * GEMM_TPR columns (GEMM_TPR = 256/GEMM_R = 32 threads per row).
// The widest n of any real layer is 4*dim (SD1.x/SDXL ff layers: 4*1280 = 5120), which needs
// GEMM_CPG >= 5120/32 = 160. The old 320 floats/thread (1280 bytes of registers) spilled to
// local memory and cost ~40% of the gemm time; 160 covers every real layer and the host routes
// anything wider to the CPU engine (CUDA_GEMM_MAX_N in ops.rs).
#define GEMM_CPG 160u
#define GEMM_R 8u
#define GEMM_TPR (256u / GEMM_R)   // threads per row-group
#define GEMM_KC 64u                // K-tile width (the shared-memory stage)
extern "C" __global__ void gemm(const float* __restrict x, const float* __restrict w,
                                const float* __restrict bias, float* __restrict out,
                                unsigned long long m, unsigned long long n, unsigned long long k,
                                unsigned long long w_stride, unsigned long long has_bias,
                                unsigned long long out_len) {
  __shared__ float tk[GEMM_R * GEMM_KC];
  const uint r0 = blockIdx.x * GEMM_R;
  if (r0 >= m) return;
  const uint tid = threadIdx.x;
  const uint grp = tid / GEMM_TPR;   // row within the block (0..GEMM_R-1)
  const uint lane = tid % GEMM_TPR;  // thread within the row-group
  const uint r = r0 + grp;
  // Columns this thread's group writes: j = lane, lane+GEMM_TPR, ... < n. The accumulator array
  // is indexed by a compile-time-bounded loop counter so it lives in registers; the n of every
  // real model layer fits in GEMM_CPG * GEMM_TPR columns.
  float acc[GEMM_CPG];
  #pragma unroll
  for (int c = 0; c < (int)GEMM_CPG; c++) acc[c] = 0.0f;
  for (uint k0 = 0; k0 < k; k0 += GEMM_KC) {
    const uint kn = k - k0 < GEMM_KC ? (uint)(k - k0) : (uint)GEMM_KC;
    __syncthreads();
    // stage the GEMM_R x kn x-tile (row-major in tk, each row padded to GEMM_KC). The loop covers
    // all GEMM_R rows for ANY kn: indexing by (row, col) directly instead of a flat i/kn split, which
    // left rows 1..GEMM_R-1 of tk uninitialized whenever GEMM_R*kn < 256 (the "half the columns"
    // wrong results — shared memory past the staged region held garbage).
    for (uint i_r = 0; i_r < GEMM_R; i_r++) {
      for (uint i_c = tid; i_c < kn; i_c += 256u) {
        tk[i_r * GEMM_KC + i_c] = (r0 + i_r < m) ? x[(size_t)(r0 + i_r) * k + k0 + i_c] : 0.0f;
      }
    }
    __syncthreads();
    // each row-group reduces its row against its slice of w's rows
    for (int c = 0; c < (int)GEMM_CPG; c++) {
      const uint j = lane + (uint)c * GEMM_TPR;
      if (j >= n) break;
      // The weight row stride is w_stride (the Weight's `cols`), NOT k: a weight can carry more
      // values per row than the activation's reduction axis (a [out,in] safetensors tensor read as
      // (in, out) metadata), and indexing w by k served the wrong rows (the wrong-results bug).
      const float* __restrict wr = w + (size_t)j * w_stride + k0;
      float a = 0.0f;
      #pragma unroll
      for (uint cc = 0; cc < GEMM_KC; cc++) {
        if (cc < kn) a += tk[grp * GEMM_KC + cc] * wr[cc];
      }
      acc[c] += a;
    }
  }
  // write out
  #pragma unroll
  for (int c = 0; c < (int)GEMM_CPG; c++) {
    const uint j = lane + (uint)c * GEMM_TPR;
    // Clamp to the out buffer's length: a caller may pass an out Act sized for a different n than
    // the weight's row count (the model's ff layers do); writing the full m*n would fault.
    if (j < n && r < m && (size_t)r * n + j < out_len)
      out[(size_t)r * n + j] = acc[c] + (has_bias ? bias[j] : 0.0f);
  }
}

// ---------------------------------------------------------------- attention ----------------
// QK^T -> softmax -> V, non-causal, GQA mapping h -> h * nh_k / nh_q.
//
// The original kernel looped the query HEADS inside one block per query position and recomputed
// every QK score THREE times (max pass, exp-sum pass, weighted-V pass). The new kernel computes
// each score once into shared memory (nk floats), softmaxes there, and accumulates the weighted V
// sum — the same numerics (same reductions, same expf, same per-element accumulation order), but
// a third of the QK work and a block per (query position, head).
extern "C" __global__ void attn(const float* __restrict q, const float* __restrict k,
                                const float* __restrict v, float* __restrict out,
                                unsigned long long nh_q, unsigned long long nh_k,
                                unsigned long long nq, unsigned long long nk, unsigned long long hd,
                                unsigned long long scale_bits) {
  // token-major: q/out (nq, nh_q, hd), k/v (nk, nh_k, hd)
  const float scl = __uint_as_float((unsigned)scale_bits);
  const uint t = blockIdx.x;             // query position
  const uint h = blockIdx.y;             // query head
  if (t >= nq || h >= nh_q) return;
  const uint tid = threadIdx.x;
  const uint kvh = h * nh_k / nh_q;
  const size_t qoff = ((size_t)t * nh_q + h) * hd;

  // scores once, in shared memory (the host dispatches nk*4 bytes of dynamic shared memory)
  extern __shared__ float sc[];
  for (uint p = tid; p < nk; p += blockDim.x) {
    const float* __restrict krow = k + ((size_t)p * nh_k + kvh) * hd;
    float s = 0.0f;
    for (uint d = 0; d < hd; d++) s += q[qoff + d] * krow[d];
    sc[p] = s * scl;
  }
  __syncthreads();

  // block max, then block sum of exp (the same reductions the old kernel ran, on the cached scores)
  float m = -__int_as_float(0x7f800000);
  for (uint p = tid; p < nk; p += blockDim.x) m = fmaxf(m, sc[p]);
  m = block_max_(m);
  float l = 0.0f;
  for (uint p = tid; p < nk; p += blockDim.x) l += expf(sc[p] - m);
  l = block_sum_(l);
  const float rl = 1.0f / l;

  // out[d] = sum_p w[p] * v[p][d]: one thread per output dim, walking all p (weights from shared)
  for (uint d = tid; d < hd; d += blockDim.x) {
    float acc = 0.0f;
    for (uint p = 0; p < nk; p++) {
      const float* __restrict vrow = v + ((size_t)p * nh_k + kvh) * hd;
      acc += expf(sc[p] - m) * rl * vrow[d];
    }
    out[((size_t)t * nh_q + h) * hd + d] = acc;
  }
}
