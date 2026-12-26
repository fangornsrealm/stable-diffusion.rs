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
// 8-row block of x; the K-loop stages an x tile in shared memory, exactly as sd.cl's `gemm` does.
#define GEMM_R 8u
#define GEMM_C 32u
extern "C" __global__ void gemm(const float* __restrict x, const float* __restrict w,
                                const float* __restrict bias, float* __restrict out,
                                unsigned long long m, unsigned long long n, unsigned long long k,
                                unsigned long long has_bias) {
  __shared__ float tk[GEMM_C * 64];
  const uint r0 = blockIdx.x * GEMM_R;
  if (r0 >= m) return;
  const uint tid = threadIdx.x;
  const uint jj = tid / GEMM_R;   // column within the tile
  const uint rr = tid % GEMM_R;   // row within the block
  for (uint j0 = 0; j0 < n; j0 += GEMM_C) {
    float acc = 0.0f;
    const uint j = j0 + jj;
    const uint r = r0 + rr;
    // The `j < n` guard wraps the whole K-loop (as in the L0 kernel): every thread of the block hits
    // every barrier the same number of times — a divergent barrier is UB and produced the NaN/illegal
    // -access mess this replaced.
    if (j < n) {
      const float* __restrict wr = w + (size_t)j * k;
      for (uint k0 = 0; k0 < k; k0 += 64u) {
        const uint kn = k - k0 < 64u ? (uint)(k - k0) : 64u;
        __syncthreads();
        for (uint i = tid; i < GEMM_R * kn; i += 256u) {
          const uint i_r = i / kn, i_c = i % kn;
          tk[i] = (r0 + i_r < m) ? x[(size_t)(r0 + i_r) * k + k0 + i_c] : 0.0f;
        }
        __syncthreads();
        for (uint c = 0; c < kn; c++) acc += tk[rr * kn + c] * wr[k0 + c];
      }
    }
    if (j < n && r < m)
      out[(size_t)r * n + j] = acc + (has_bias ? bias[j] : 0.0f);
  }
}

// ---------------------------------------------------------------- attention ----------------
// QK^T -> softmax -> V, non-causal, GQA mapping h -> h * nh_k / nh_q. One block per query position;
// the query heads are looped, the softmax runs the same three passes as sd.cl's `attn` (scores are
// recomputed per pass — the memory pattern beats caching nk scores for these shapes).
extern "C" __global__ void attn(const float* __restrict q, const float* __restrict k,
                                const float* __restrict v, float* __restrict out,
                                unsigned long long nh_q, unsigned long long nh_k,
                                unsigned long long nq, unsigned long long nk, unsigned long long hd,
                                unsigned long long scale_bits) {
  const float scl = __uint_as_float((unsigned)scale_bits);
  const uint t = blockIdx.x;             // query position
  if (t >= nq) return;
  const uint tid = threadIdx.x;
  const float ninf = -__int_as_float(0x7f800000);
  for (uint h = 0; h < nh_q; h++) {
    const uint kvh = h * nh_k / nh_q;
    // pass 1: max
    float m = ninf;
    for (uint p = tid; p < nk; p += blockDim.x) {
      float s = 0.0f;
      const float* __restrict qrow = q + ((size_t)h * nq + t) * hd;
      const float* __restrict krow = k + ((size_t)kvh * nk + p) * hd;
      for (uint d = 0; d < hd; d++) s += qrow[d] * krow[d];
      m = fmaxf(m, s * scl);
    }
    m = block_max_(m);
    // pass 2: exp-sum
    float l = 0.0f;
    for (uint p = tid; p < nk; p += blockDim.x) {
      float s = 0.0f;
      const float* __restrict qrow = q + ((size_t)h * nq + t) * hd;
      const float* __restrict krow = k + ((size_t)kvh * nk + p) * hd;
      for (uint d = 0; d < hd; d++) s += qrow[d] * krow[d];
      l += expf(s * scl - m);
    }
    l = block_sum_(l);
    const float rl = 1.0f / l;
    // pass 3: weighted V accumulate, dims strided over the block
    for (uint d = tid; d < hd; d += blockDim.x) {
      float acc = 0.0f;
      const float* __restrict qrow = q + ((size_t)h * nq + t) * hd;
      for (uint p = 0; p < nk; p++) {
        const float* __restrict krow = k + ((size_t)kvh * nk + p) * hd;
        float s = 0.0f;
        for (uint dd = 0; dd < hd; dd++) s += qrow[dd] * krow[dd];
        acc += expf(s * scl - m) * rl * v[((size_t)kvh * nk + p) * hd + d];
      }
      out[((size_t)h * nq + t) * hd + d] = acc;
    }
  }
}