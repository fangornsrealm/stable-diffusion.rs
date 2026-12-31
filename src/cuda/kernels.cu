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
//
// K-loop layout: the 256 threads form a J-tile of GEMM_TPR lanes (each owning GEMM_CPG columns
// j = lane + c*GEMM_TPR) x a row-group of GEMM_R rows. The x-tile is staged in shared memory as a
// (GEMM_R, GEMM_KC) block, but unlike the old kernel EVERY K-tile iteration is unrolled: with
// K-tile pointers precomputed (wr[c], tk-row base) the K loop is pure register FMA with no
// per-element branches — the old `if (cc < kn)` inside the unrolled body cost more than the FMA
// itself (the gemm dominated the whole pipeline: ~6x slower than the torch backend in batch mode).
// The tile count is bounded by a template parameter and chosen by the host per call:
//   GEMM_R=1  -> 16 tiles of 256 (k <= 4096), one block per x row (the batch-mode regime)
//   GEMM_R=8  ->  8 tiles of 128 (k <= 1024), eight rows per block (the single-image regime)
// Wider k than the chosen config covers falls back to the runtime-k path (NTILES=0), and the host
// routes those calls to the CPU engine.
#define GEMM_CPG 160u
#define GEMM_R 8u
#define GEMM_TPR (256u / GEMM_R)   // threads per row-group
#define GEMM_KC 64u                // K-tile width (the shared-memory stage)

// out[m, j] += sum_cc tk[grp][cc] * w[j][kt + cc], for the columns j this thread owns
// (j = lane + c*GEMM_TPR, c < GEMM_CPG, clamped to n). NCOL (<= GEMM_CPG) bounds the unrolled
// accumulator loop: NCOL16 (16 floats/thread, 256 lanes) for the k > 1024 entry point, NCOL160
// for the narrow-k one. `kt` is the K-tile's column base in w / x.
template <uint NCOL>
__device__ __forceinline__ void gemm_fma_tile(const float* __restrict tk, const float* __restrict w,
                                               float* __restrict acc, uint kt, uint n, uint w_stride,
                                               uint grp, uint lane) {
  #pragma unroll
  for (uint c = 0; c < NCOL; c++) {
    const uint j = lane + c * GEMM_TPR;
    if (j >= n) break;
    const float* __restrict wr = w + (size_t)j * w_stride + kt;
    const float* __restrict trow = tk + grp * GEMM_KC;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (uint cc = 0; cc < GEMM_KC; cc += 4) {
      a0 += trow[cc] * wr[cc];
      a1 += trow[cc + 1] * wr[cc + 1];
      a2 += trow[cc + 2] * wr[cc + 2];
      a3 += trow[cc + 3] * wr[cc + 3];
    }
    acc[c] += (a0 + a1) + (a2 + a3);
  }
}

// The K-loop, unrolled over a compile-time tile count NTILES (NTILES*GEMM_KC >= k guaranteed by
// the host) with NCOL accumulator slots per thread: every tile's x-stage and FMA is a straight-line
// block with no runtime bounds check in the inner loop. All threads hit both barriers per tile —
// uniform barriers, no divergence. The unroll is ESSENTIAL: with a runtime tile loop the compiler
// keeps the 640+-FMA-per-tile body in a call and re-materialises the accumulator array per tile
// (measured: the k = 2048 shape ran 20x slower than the unrolled k = 1024 one).
template <uint NTILES, uint NCOL>
__device__ __forceinline__ void gemm_kloop(const float* __restrict x, const float* __restrict w,
                                            float* __restrict acc, uint m, uint n, uint k,
                                            uint w_stride, uint r0, uint grp, uint lane, uint tid) {
  __shared__ float tk[GEMM_R * GEMM_KC];
  #pragma unroll
  for (uint tile = 0; tile < NTILES; tile++) {
    const uint kt = tile * GEMM_KC;
    if (kt >= k) break;
    __syncthreads();
    // stage the (GEMM_R, GEMM_KC) x-tile: rows past m and columns past k contribute zeros.
    #pragma unroll
    for (uint i_r = 0; i_r < GEMM_R; i_r++) {
      const uint xr = r0 + i_r;
      for (uint i_c = tid; i_c < GEMM_KC; i_c += 256u) {
        const uint kc = kt + i_c;
        tk[i_r * GEMM_KC + i_c] = (xr < m && kc < k) ? x[(size_t)xr * k + kc] : 0.0f;
      }
    }
    __syncthreads();
    gemm_fma_tile<NCOL>(tk, w, acc, kt, n, w_stride, grp, lane);
  }
}

// The accumulator write-out shared by the gemm_t0 dispatches: columns j = lane + c*256 (one block
// per x row: GEMM_R = 1, every thread is its own row-group of one).
#define GEMM1_TPR 256u
__device__ __forceinline__ void gemm_t0_write(const float* __restrict acc, float* __restrict out,
                                               uint n, uint m, uint r, uint out_len,
                                               const float* __restrict bias, uint has_bias) {
  if (r >= m) return;
  #pragma unroll
  for (uint c = 0; c < GEMM_CPG; c++) {
    const uint j = c * GEMM1_TPR + threadIdx.x;
    if (j >= n) break;
    if ((size_t)r * n + j < out_len)
      out[(size_t)r * n + j] = acc[c] + (has_bias ? bias[j] : 0.0f);
  }
}

// gemm_t0: GEMM_R = 1 — one block per x row, 256 lanes over the columns, K-loop unrolled over
// NTILES 64-wide tiles with NCOL accumulator slots per thread (the host guarantees the coverage;
// the tile loop is unrolled and the K-loop body is branch-free). Used for the batch-mode shapes.
//
// The accumulator budget is NCOL * 256 floats per block, so the tile count and the per-thread
// column count trade off: ntiles = 4/8 (k <= 512) use NCOL = 160, ntiles = 16 (k <= 1024) NCOL =
// 40, ntiles = 32 (k <= 2048) NCOL = 20 — every keeps the block under the 64 KiB register file
// (32 floats/thread = 128 regs, plus addressing). Wider k (SDXL's 4096) has no unrolled entry
// point here; the host routes those to the CPU engine (or a future tiled-w kernel).
#define GEMM1_TPR 256u
extern "C" __global__ void gemm_t0(const float* __restrict x, const float* __restrict w,
                                    const float* __restrict bias, float* __restrict out,
                                    unsigned long long m, unsigned long long n, unsigned long long k,
                                    unsigned long long w_stride, unsigned long long has_bias,
                                    unsigned long long out_len, unsigned long long ntiles) {
  const uint tid = threadIdx.x;
  const uint lane = tid;             // GEMM_R = 1: every thread is its own row-group
  const uint r = blockIdx.x;
  if (ntiles == 4) {
    float acc[160];
    #pragma unroll
    for (uint c = 0; c < 160; c++) acc[c] = 0.0f;
    gemm_kloop<4, 160>(x, w, acc, (uint)m, (uint)n, (uint)k, (uint)w_stride, r, 0, lane, tid);
    gemm_t0_write(acc, out, n, m, r, out_len, bias, has_bias);
  } else if (ntiles == 8) {
    float acc[160];
    #pragma unroll
    for (uint c = 0; c < 160; c++) acc[c] = 0.0f;
    gemm_kloop<8, 160>(x, w, acc, (uint)m, (uint)n, (uint)k, (uint)w_stride, r, 0, lane, tid);
    gemm_t0_write(acc, out, n, m, r, out_len, bias, has_bias);
  } else if (ntiles == 16) {
    float acc[48];
    #pragma unroll
    for (uint c = 0; c < 48; c++) acc[c] = 0.0f;
    gemm_kloop<16, 48>(x, w, acc, (uint)m, (uint)n, (uint)k, (uint)w_stride, r, 0, lane, tid);
    gemm_t0_write(acc, out, n, m, r, out_len, bias, has_bias);
  } else if (ntiles == 32) {
    float acc[24];
    #pragma unroll
    for (uint c = 0; c < 24; c++) acc[c] = 0.0f;
    gemm_kloop<32, 24>(x, w, acc, (uint)m, (uint)n, (uint)k, (uint)w_stride, r, 0, lane, tid);
    gemm_t0_write(acc, out, n, m, r, out_len, bias, has_bias);
  }
  // any other ntiles: the host routes those calls to the CPU engine
}

// gemm_t8: GEMM_R = 8 — eight x rows per block, 32 lanes per row, K-loop unrolled over 8
// 128-wide tiles (k <= 1024). Kept for the single-image regime (m = 1, k = 256/1024).
extern "C" __global__ void gemm_t8(const float* __restrict x, const float* __restrict w,
                                    const float* __restrict bias, float* __restrict out,
                                    unsigned long long m, unsigned long long n, unsigned long long k,
                                    unsigned long long w_stride, unsigned long long has_bias,
                                    unsigned long long out_len, unsigned long long ntiles) {
  float acc[GEMM_CPG];
  #pragma unroll
  for (uint c = 0; c < GEMM_CPG; c++) acc[c] = 0.0f;
  const uint tid = threadIdx.x;
  const uint grp = tid / GEMM_TPR;
  const uint lane = tid % GEMM_TPR;
  const uint r0 = blockIdx.x * GEMM_R;
  if (r0 >= m || ntiles != 8) return;
  gemm_kloop<8, 160>(x, w, acc, (uint)m, (uint)n, (uint)k, (uint)w_stride, r0, grp, lane, tid);
  const uint r = r0 + grp;
  #pragma unroll
  for (uint c = 0; c < GEMM_CPG; c++) {
    const uint j = lane + c * GEMM_TPR;
    if (j < n && r < m && (size_t)r * n + j < out_len)
      out[(size_t)r * n + j] = acc[c] + (has_bias ? bias[j] : 0.0f);
  }
}

// ---------------------------------------------------------------- attention ----------------
// QK^T -> softmax -> V, non-causal, GQA mapping h -> h * nh_k / nh_q. One block per (query
// position, head); scores are computed once, cached in shared memory, exp'd once (the old kernel
// recomputed every QK score three times and expf'd every score twice more). The chunked score
// passes keep the dynamic shared memory small: a 384 KiB request (SDXL self-attn at 1024x768,
// nk = 12288) exceeds the 99 KiB opt-in limit and the launch fails outright, and an oversized
// request leaves the kernel a fraction of the SMs resident. With CHUNK = 2048 the shared
// footprint is 8 KiB and every block fits 8-per-SM.
//
// The score buffer is chunked to ATTN_CHUNK scores per pass so the dynamic shared memory stays
// small (the host dispatches min(nk, ATTN_CHUNK)*4 bytes, not nk*4).
//
// Loop bounds are COMPILE-TIME constants: a fully runtime-bound `for (d = 0; d < hd; d++)` inside
// the score loop kept the whole kernel at a fraction of the achievable rate (the k = 12288 self-attn
// shape ran 60 s/call with runtime bounds vs ~ms with them — the inner loops did not unroll and the
// QK dot product became scalar-addressed FMA at 1/60 of peak).
#define ATTN_CHUNK 2048u



// One chunk of the V pass: the chunk's softmax weights -> sc[], then out[d] += sum_p sc[p]*v[p][d].
// HD compile-time; the weight computation is unrolled, the p loop over the chunk is not (pn is
// runtime) but every score is expf'd once per chunk instead of once per (score, output dim).
#define ATTN_V_CHUNK(HD)                                                          \
  for (uint p = tid; p < pn; p += nth) {                                             \
    const float* __restrict krow = k + ((size_t)(p0 + p) * nh_k + kvh) * (HD);         \
    float s = 0.0f;                                                                    \
    _Pragma("unroll")                                                                      \
    for (uint d = 0; d < (HD); d++) s += qrow[d] * krow[d];                            \
    sc[p] = expf(s * scl - m) * rl;                                                       \
  }                                                                                                \
  __syncthreads();                                                                             \
  for (uint d = tid; d < (HD); d += nth) {                                                \
    float acc = 0.0f;                                                                           \
    for (uint p = 0; p < pn; p++) {                                                          \
      const float* __restrict vrow = v + ((size_t)(p0 + p) * nh_k + kvh) * (HD);            \
      acc += sc[p] * vrow[d];                                                                         \
    }                                                                                                       \
    out[((size_t)t * nh_q + h) * (HD) + d] += acc;                                               \
  }                                                                                                       \
  __syncthreads();

#define ATTN_BODY(HD)                                                                         \
  float m = -__int_as_float(0x7f800000);                                                             \
  for (uint p0 = 0; p0 < nk; p0 += ATTN_CHUNK) {                                                       \
    const uint pn = nk - p0 < ATTN_CHUNK ? (uint)(nk - p0) : ATTN_CHUNK;                                \
    for (uint p = tid; p < pn; p += nth) {                                                                \
      const float* __restrict krow = k + ((size_t)(p0 + p) * nh_k + kvh) * (HD);                          \
      float s = 0.0f;                                                                                       \
      _Pragma("unroll")                                                                                         \
      for (uint d = 0; d < (HD); d++) s += qrow[d] * krow[d];                                                  \
      sc[p] = s * scl;                                                                                              \
    }                                                                                                               \
    __syncthreads();                                                                                                    \
    for (uint p = tid; p < pn; p += nth) m = fmaxf(m, sc[p]);                                                 \
  }                                                                                                                       \
  m = block_max_(m);                                                                                                    \
  float l = 0.0f;                                                                                                         \
  for (uint p0 = 0; p0 < nk; p0 += ATTN_CHUNK) {                                                       \
    const uint pn = nk - p0 < ATTN_CHUNK ? (uint)(nk - p0) : ATTN_CHUNK;                                \
    for (uint p = tid; p < pn; p += nth) l += expf(sc[p] - m);                                            \
  }                                                                                                                                   \
  l = block_sum_(l);                                                                                                         \
  const float rl = 1.0f / l;                                                                                   \
  for (uint p0 = 0; p0 < nk; p0 += ATTN_CHUNK) {                                                       \
    const uint pn = nk - p0 < ATTN_CHUNK ? (uint)(nk - p0) : ATTN_CHUNK;                                \
    ATTN_V_CHUNK(HD)                                                                                                    \
  }

#define ATTN_SETUP(HD)                                                                                \
  const float scl = __uint_as_float((unsigned)scale_bits);                                  \
  const uint t = blockIdx.x;                                                                              \
  const uint h = blockIdx.y;                                                                                \
  const uint tid = threadIdx.x;                                                                 \
  const uint nth = blockDim.x;                                                                       \
  if (t >= nq || h >= nh_q) return;                                                             \
  const uint kvh = h * nh_k / nh_q;                                                              \
  const float* __restrict qrow = q + ((size_t)t * nh_q + h) * (HD);          \
  extern __shared__ float sc[];

// The fast entry points: HD is a compile-time constant, so every score loop fully unrolls and the
// QK dot product runs at register-FMA rate. The runtime-`hd` generic kernel below is the fallback
// for the odd shapes.
#define ATTN_FAST(NAME, HD)                                                       \
extern "C" __global__ void NAME(const float* __restrict q, const float* __restrict k, \
                                const float* __restrict v, float* __restrict out,    \
                                unsigned long long nh_q, unsigned long long nh_k,     \
                                unsigned long long nq, unsigned long long nk,         \
                                unsigned long long hd, unsigned long long scale_bits) { \
  ATTN_SETUP(HD)                                                                              \
  ATTN_BODY(HD)                                                                                   \
}
ATTN_FAST(attn_hd64, 64)
ATTN_FAST(attn_hd128, 128)
ATTN_FAST(attn_hd256, 256)

// The generic fallback (runtime hd): correct for any shape, slow — the loops do not unroll.
extern "C" __global__ void attn(const float* __restrict q, const float* __restrict k,
                                const float* __restrict v, float* __restrict out,
                                unsigned long long nh_q, unsigned long long nh_k,
                                unsigned long long nq, unsigned long long nk, unsigned long long hd,
                                unsigned long long scale_bits) {
  const float scl = __uint_as_float((unsigned)scale_bits);
  const uint t = blockIdx.x;
  const uint h = blockIdx.y;
  const uint tid = threadIdx.x;
  const uint nth = blockDim.x;
  if (t >= nq || h >= nh_q) return;
  const uint kvh = h * nh_k / nh_q;
  const float* __restrict qrow = q + ((size_t)t * nh_q + h) * hd;
  extern __shared__ float sc[];
  float m = -__int_as_float(0x7f800000);
  for (uint p0 = 0; p0 < nk; p0 += ATTN_CHUNK) {
    const uint pn = nk - p0 < ATTN_CHUNK ? (uint)(nk - p0) : ATTN_CHUNK;
    for (uint p = tid; p < pn; p += nth) {
      const float* __restrict krow = k + ((size_t)(p0 + p) * nh_k + kvh) * hd;
      float s = 0.0f;
      for (uint d = 0; d < hd; d++) s += qrow[d] * krow[d];
      sc[p] = s * scl;
    }
    __syncthreads();
    for (uint p = tid; p < pn; p += nth) m = fmaxf(m, sc[p]);
  }
  m = block_max_(m);
  float l = 0.0f;
  for (uint p0 = 0; p0 < nk; p0 += ATTN_CHUNK) {
    const uint pn = nk - p0 < ATTN_CHUNK ? (uint)(nk - p0) : ATTN_CHUNK;
    for (uint p = tid; p < pn; p += nth) l += expf(sc[p] - m);
  }
  l = block_sum_(l);
  const float rl = 1.0f / l;
  for (uint p0 = 0; p0 < nk; p0 += ATTN_CHUNK) {
    const uint pn = nk - p0 < ATTN_CHUNK ? (uint)(nk - p0) : ATTN_CHUNK;
    for (uint p = tid; p < pn; p += nth) {
      const float* __restrict krow = k + ((size_t)(p0 + p) * nh_k + kvh) * hd;
      float s = 0.0f;
      for (uint d = 0; d < hd; d++) s += qrow[d] * krow[d];
      sc[p] = expf(s * scl - m) * rl;
    }
    __syncthreads();
    for (uint d = tid; d < hd; d += nth) {
      float acc = 0.0f;
      for (uint p = 0; p < pn; p++) {
        const float* __restrict vrow = v + ((size_t)(p0 + p) * nh_k + kvh) * hd;
        acc += sc[p] * vrow[d];
      }
      out[((size_t)t * nh_q + h) * hd + d] += acc;
    }
    __syncthreads();
  }
}

// attn_causal: the CLIP text encoder's lower-triangular attention (query token t attends to key
// positions p <= t; nq == nk == 77). One block per (query position, head); the whole score row
// lives in shared memory (nk floats, the host dispatches nk*4 bytes — 77*4 = 308 B), exp'd once,
// and the weighted V sum is accumulated per output dim. Previously EVERY text-encoder attention
// call went through the CPU engine (the trait default), which dominated the whole encode.
extern "C" __global__ void attn_causal(const float* __restrict q, const float* __restrict k,
                                        const float* __restrict v, float* __restrict out,
                                        unsigned long long nh_q, unsigned long long nh_k,
                                        unsigned long long nq, unsigned long long nk, unsigned long long hd,
                                        unsigned long long scale_bits) {
  const float scl = __uint_as_float((unsigned)scale_bits);
  const uint t = blockIdx.x;
  const uint h = blockIdx.y;
  const uint tid = threadIdx.x;
  const uint nth = blockDim.x;
  if (t >= nq || h >= nh_q) return;
  const uint kvh = h * nh_k / nh_q;
  const float* __restrict qrow = q + ((size_t)t * nh_q + h) * hd;

  // scores for p <= t, cached in shared memory; the causal mask is the p loop bound
  extern __shared__ float sc[];
  for (uint p = tid; p <= t && p < nk; p += nth) {
    const float* __restrict krow = k + ((size_t)p * nh_k + kvh) * hd;
    float s = 0.0f;
    for (uint d = 0; d < hd; d++) s += qrow[d] * krow[d];
    sc[p] = s * scl;
  }
  __syncthreads();

  float m = -__int_as_float(0x7f800000);
  for (uint p = tid; p <= t && p < nk; p += nth) m = fmaxf(m, sc[p]);
  m = block_max_(m);
  float l = 0.0f;
  for (uint p = tid; p <= t && p < nk; p += nth) l += expf(sc[p] - m);
  l = block_sum_(l);
  const float rl = 1.0f / l;

  for (uint d = tid; d < hd; d += nth) {
    float acc = 0.0f;
    for (uint p = 0; p <= t && p < nk; p++) {
      const float* __restrict vrow = v + ((size_t)p * nh_k + kvh) * hd;
      acc += expf(sc[p] - m) * rl * vrow[d];
    }
    out[((size_t)t * nh_q + h) * hd + d] = acc;
  }
}
