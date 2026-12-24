#ifndef L0_NUM_CL
#define L0_NUM_CL

// roundEven: ties to even (OpenCL's rint is half-to-even; the double overload avoids the half16 pick).
static inline float rint_(float x) { return (float)rint((double)x); }
// Shared OpenCL numerics for the Level Zero backend: the exact-CUDA `fdiv` / `sqrt_` / `expf_` / `rh` from
// `src/vulkan/shaders/common.glsl`, byte-level bit helpers (`ld8`, `ld16`, `pack4`, `vsub4`) and the
// whole-workgroup sum. The workgroup size (256) is set by the host (`zeKernelSetGroupSize`), matching the GLSL
// `layout(local_size_x = 256)`; the GLSL 32-lane warp shuffles port to the `sg_*` helpers below, which emulate
// 32-lane subgroups through local memory (the loader reports one sub-group as wide as the whole workgroup and
// the compiler's subgroup ops do not match the hardware's 32-lane sub-blocks — see the `sg_*` block).

// a / b refined to the IEEE (CUDA) result; `fma` keeps the contraction the GLSL `precise` fma had.
static inline float fdiv(float a, float b) {
  float y0 = 1.0f / b;
  float y = fma(fma(-b, y0, 1.0f), y0, y0);
  float q = a * y;
  float r = fma(fma(-q, b, a), y, q);
  return isinf(a) || isinf(b) || b == 0.0f ? a / b : r;
}
// rcp_d (common.glsl): the double-division form when LLAMA_Q8, the refined fdiv otherwise.
static inline float rcp_d(float a, float b, int llama) { return llama != 0 ? (float)((double)a / (double)b) : fdiv(a, b); }
// sqrt(x) refined by one Newton step.
static inline float sqrt_(float x) {
  float s = sqrt(x);
  float r = fma(fma(-s, s, x), fdiv(0.5f, s), s);
  return x > 0.0f && !isinf(x) ? r : s;
}
// expf as CUDA compiles it (its PTX): x = j ln2 + r with j from a rounded-down fma, then ex2.approx(r) * 2^j.
static inline float expf_(float x) {
  float t = clamp(fma(x, as_float(0x3bbb989d), 0.5f), 0.0f, 1.0f), y = floor(t * 252.0f);
  if (fma(t, 252.0f, -y) < 0.0f) y -= 1.0f;  // t * 252 rounded up to an integer: fma.rm takes the floor
  float r = fma(x, as_float(0x32a57060u), fma(x, as_float(0x3fb8aa3bu), 126.0f - y));
  return exp2(r) * as_float(((uint)(y + 1.0f)) << 23);
}
// x rounded to f16 (nearest even) in integer ops, as common.glsl's rh (no overflow: callers' values are < 65504).
static inline float rh(float x) {
  uint u = as_uint(x), a = u & 0x7fffffffu;
  if (a < 0x38800000u) return rint_(x * 16777216.0f) * (1.0f / 16777216.0f);  // f16 subnormal: steps of 2^-24
  return as_float((u & 0x80000000u) | ((a + 0xfffu + ((a >> 13) & 1u)) & 0xffffe000u));
}
// f32 to f16 bits, rounded to nearest even (cvt.rn.f16.f32).
static inline uint f2h(float x) {
  uint b = as_uint(x), s = b >> 16 & 0x8000u, a = b & 0x7fffffffu;
  if (a > 0x7f800000u) return s | 0x7e00u;
  if (a >= 0x477ff000u) return s | 0x7c00u;  // 65520 and up round to infinity
  if (a < 0x38800000u) return s | (uint)rint_(as_float(a) * 16777216.0f);  // subnormal: units of 2^-24
  uint r = a - 0x38000000u;
  return s | ((r + 0xfffu + (r >> 13 & 1u)) >> 13);
}
// f16 bits to f32 (exact).
static inline float h2f(uint h) {
  h &= 0xffffu;
  uint s = h & 0x8000u, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
  if (e == 0u) return as_float((s << 16) | (m << 13)) * 0x1.0p-24f * 0x1.0p9f;  // subnormal: m * 2^-24
  return as_float((s << 16) | ((e + 112u) << 23) | (m << 13));
}
// f16 bits as a float's bits (the OpenCL half built-in, kept explicit for symmetry with the GLSL).
static inline float u16f(uint h) { return h2f(h); }

static inline float silu(float x) { return fdiv(x, 1.0f + expf_(-x)); }
static inline float sigmoid(float x) { return fdiv(1.0f, 1.0f + expf_(-x)); }

// log1pf as CUDA compiles it (its PTX): 1 + a rounded toward zero picks the scale 2^e, then a polynomial in the
// scaled argument (common.glsl's log1p_, bit-identical to the Vulkan/CUDA path the ssm_gates test checks).
static inline float log1p_(float a) {
  float m = a + 1.0f, bb = m - a, err = (a - (m - bb)) + (1.0f - bb);
  if (err != 0.0f && (err < 0.0f) != (m < 0.0f)) m = as_float(as_uint(m) - 1u);  // round toward zero
  int e = ((int)as_uint(m) - 0x3f400000) & (int)0xff800000u;
  float s = fma(0.25f, as_float(0x40800000u - (uint)e), -1.0f) + as_float((uint)((int)as_uint(a) - e));
  float q = fma(as_float(0xbd39bf78u), s, as_float(0x3dd80012u));
  q = fma(q, s, as_float(0xbe0778e0u));
  q = fma(q, s, as_float(0x3e146475u));
  q = fma(q, s, as_float(0xbe2a68ddu));
  q = fma(q, s, as_float(0x3e4caf9eu));
  q = fma(q, s, as_float(0xbe800042u));
  q = fma(q, s, as_float(0x3eaaaae6u));
  q = fma(q, s, -0.5f);
  float r = fma((float)e * as_float(0x34000000u), as_float(0x3f317218u), fma(s * q, s, s));
  if (as_uint(a) >= 0x7f800000u) {  // negative, inf or NaN
    if ((int)as_uint(a) >= (int)0xbf800001u) r = fma(a, as_float(0x7f800000u), as_float(0x7f800000u));
    if (a == 0.0f) r = -0.0f;
  }
  return r;
}
static inline float softplus(float x) { return x > 20.0f ? x : log1p_(expf_(x)); }
// tanh of a clamped value (the situ kernel clamps to [-10, 10] first; a driver may compute it from exp).
static inline float tanh_(float x) { float e = expf_(2.0f * x); return fdiv(e - 1.0f, e + 1.0f); }

// roundEven: ties to even, as the GLSL roundEven() (OpenCL's rint is the same half-to-even).
static inline uint round_even_u(float x) { return (uint)rint_(x); }

// --- 32-lane subgroup emulation ---------------------------------------------------------------
// Battlemage runs 32-lane sub-blocks whatever the launch declares, but this loader reports one sub-group as
// wide as the whole workgroup (`get_sub_group_size()` = 256 at workgroup 256, `get_sub_group_id()` = 0
// everywhere), and the compiler's `intel_sub_group_shuffle*` then take part in an exchange that does not match
// the hardware's sub-blocks (measured: `shuffle(v, o)` returns o for every lane of a 32-lane range but the
// wrong lanes elsewhere; `shuffle_xor` is only correct within the first 32 lanes). Every kernel therefore
// routes its subgroup ops through these helpers, which exchange through local memory and barriers — correct at
// any workgroup size, at the cost of a few barriers per call. `sg_lane`/`sg_block` replace the sub-group-id
// and sub-group-local-id builtins on the kernels' assumption of 32-lane subgroups.

static inline uint sg_lane(uint lid) { return lid & 31u; }        // get_sub_group_local_id() at 32-lane subgroups
static inline uint sg_block(uint lid) { return lid >> 5; }         // get_sub_group_id() at 32-lane subgroups

// v from lane `src` of the same 32-lane sub-block (every lane of the sub-block gets it).
// OpenCL C allows no program-scope local memory and no local in a non-kernel function, so every kernel that
// uses the sg_* helpers declares `__local uint sg_u8[256]; __local float sg_f8[256];` itself and passes them
// as the last two kernel arguments (`sgs`).
static inline uint sgu(__local const uint* sg_u8, uint v, uint lid, uint src) {
  __local uint* sg = (__local uint*)sg_u8;
  sg[lid] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  uint r = sg[(lid & ~31u) | (src & 31u)];
  barrier(CLK_LOCAL_MEM_FENCE);
  return r;
}
static inline float sgf(__local const float* sg_f8, float v, uint lid, uint src) {
  __local float* sg = (__local float*)sg_f8;
  sg[lid] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  float r = sg[(lid & ~31u) | (src & 31u)];
  barrier(CLK_LOCAL_MEM_FENCE);
  return r;
}
// The v of the lane `lid ^ mask` in the same 32-lane sub-block.
static inline uint sgx_u(__local const uint* sg_u8, uint v, uint lid, uint mask) { return sgu(sg_u8, v, lid, lid ^ mask); }
static inline float sgx_f(__local const float* sg_f8, float v, uint lid, uint mask) { return sgf(sg_f8, v, lid, lid ^ mask); }

// The 32-lane butterfly the GLSL warp_sum / warp_max do: xor 16, 8, 4, 2, 1 within the 32-lane sub-block.
static inline float warp_sum(__local const float* sg_f8, float v, uint lid) {
  for (uint o = 16; o > 0; o >>= 1) v += sgx_f(sg_f8, v, lid, o);
  return v;
}
static inline float warp_max(__local const float* sg_f8, float v, uint lid) {
  for (uint o = 16; o > 0; o >>= 1) v = max(v, sgx_f(sg_f8, v, lid, o));
  return v;
}
static inline uint warp_max_uint(__local const uint* sg_u8, uint v, uint lid) {
  for (uint o = 16; o > 0; o >>= 1) v = max(v, sgx_u(sg_u8, v, lid, o));
  return v;
}
static inline uint warp_min_uint(__local const uint* sg_u8, uint v, uint lid) {
  for (uint o = 16; o > 0; o >>= 1) v = min(v, sgx_u(sg_u8, v, lid, o));
  return v;
}

// Exclusive prefix sum of `v` over the whole workgroup, in two levels (the GLSL qsa_select block_scan's shape):
// the per-32-lane-sub-block exclusive scan (Hillis-Steele, the same lane pairing as subgroupInclusiveAdd's
// exclusive form), then the per-sub-block total scanned the same way through the buffer's words 256..287. The
// kernel declares `__local uint sg_u8[512]` (the exchange helpers use the first 256; qsa_select needs the
// extra 256 for the sub-block level and its histogram lives in its own shared array). Every thread gets the
// sum of the values of the lower-indexed threads.
static inline uint excl_scan_local(uint v, __local const uint* sg_u8) {
  __local uint* sg = (__local uint*)sg_u8;
  uint lid = get_local_id(0);
  // Level 1: the exclusive scan inside the 32-lane sub-block (a thread adds the partner when its own bit is set).
  uint x = v;
  for (uint o = 1; o < 32; o <<= 1) {
    uint y = sgx_u(sg, x, lid, o);
    if ((lid & o) != 0u) x += y;
  }
  // Level 2: the per-sub-block totals (x of each sub-block's last lane), written to the buffer's words
  // 256..256+nb and prefix-added with a direct O(nb) local-memory loop (nb <= 32 at workgroup <= 1024).
  uint nb = get_local_size(0) >> 5;
  uint add = 0;
  if (nb > 1) {
    __local uint* tot = (__local uint*)(sg + 256);
    barrier(CLK_LOCAL_MEM_FENCE);
    if ((lid & 31u) == 31u) tot[lid >> 5] = x;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint b = 0; b < lid >> 5; b++) add += tot[b];
  }
  return x - v + add;
}

// Sum of `v` over the whole workgroup, using the kernel's `__local float* ls` (size >= local_size_x); every
// thread gets the result. OpenCL `barrier` (works on any subgroup size; the GLSL warp-shuffle reduction is
// replaced by a local-memory butterfly).
static inline float block_sum(float v, __local float* ls) {
  unsigned int lid = get_local_id(0);
  ls[lid] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (unsigned int stride = get_local_size(0) / 2; stride > 0; stride >>= 1) {
    if (lid < stride) ls[lid] += ls[lid + stride];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  return ls[0];
}

// --- byte-level loads (the GLSL U8/U16/U32 buffer references become plain pointers) ---
// 8 bytes at 2-aligned p + o, as uvec2 (the GLSL ld8): one 64-bit load for the A8 types, two word loads for
// A4, else the three words around them shifted, without a branch.
typedef struct { uint x, y; } uvec2o;
static inline uvec2o ld8(const uchar* p, uint o, int a8, int a4) {
  ulong a = (ulong)(p + o);
  if (a8) { uvec2o r; *(ulong*)&r = *(const ulong*)(p + o); return r; }
  if (a4) { uvec2o r; r.x = *(const uint*)(p + o); r.y = *(const uint*)(p + o + 4); return r; }
  uint sh = (uint)(a & 2) * 8u;
  // The GLSL's U32(a & ~3) reads through a buffer reference (always 4-aligned); an OpenCL
  // `*(const uint*)(p + o)` on a 2-aligned address is an unaligned load, which this loader/device does
  // not tolerate for the 2-aligned Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 blocks. Read the words as byte pairs.
  uint base = o & ~3u;
  uint w0 = (uint)p[base] | ((uint)p[base + 1u] << 8) | ((uint)p[base + 2u] << 16) | ((uint)p[base + 3u] << 24);
  uint w1 = (uint)p[base + 4u] | ((uint)p[base + 5u] << 8) | ((uint)p[base + 6u] << 16) | ((uint)p[base + 7u] << 24);
  uint w2 = (uint)p[base + 8u] | ((uint)p[base + 9u] << 8) | ((uint)p[base + 10u] << 16) | ((uint)p[base + 11u] << 24);
  uvec2o r;
  r.x = (w0 | (w1 << 16)) >> sh;  // packUint2x32(uvec2(w0, w1)): (w1 << 16) | w0, then >> sh
  r.y = (w1 | (w2 << 16)) >> sh;
  return r;
}
// The 16 bits at the 2-aligned byte offset o (the GLSL U16(uint64_t(w)).v[o >> 1]): a halfword load.
static inline uint ld16(const uchar* p, uint o) { return (uint) *(const ushort*)(p + o); }
// The 32 bits at the 4-aligned byte offset o (the GLSL ld32 = ld16(o) | ld16(o + 2) << 16).
static inline uint ld32(const uchar* p, uint o) { return ld16(p, o) | (ld16(p, o + 2) << 16); }
// A byte.
static inline uint u8_(const uchar* p, uint o) { return (uint)p[o]; }
// The low byte, signed (the GLSL sb).
static inline int sb(uint x) { return (int)(x << 24) >> 24; }
// pack4: four int8 codes in one u32.
static inline uint pack4(int a, int b, int c, int d) { return ((uint)(a & 255)) | ((uint)(b & 255) << 8) | ((uint)(c & 255) << 16) | ((uint)(d & 255) << 24); }
// Bytewise a - c (each byte of a below 128; CUDA __vsub4).
static inline uint vsub4(uint a, uint c) { return ((a | 0x80808080u) - c) ^ 0x80808080u; }
// ksigns_iq2xs[i]: the 7 sign bits i and their parity as bit 7, computed instead of a table load.
static inline uint ksign(uint i) { return i | ((uint)popcount(i) & 1) << 7; }
// The 4 bytes of g, negated where bit j of s is set (j < 4), as apply_signs in deq.glsl.
static inline uint apply_signs(uint g, uint s) { uint n = (s * 0x00204081u) & 0x01010101u; return (g ^ (n * 0xFFu)) + n; }
// An unsigned E4M3 scale halved (ue4m3 in deq.glsl); 0x7F is 0.
static inline float ue4m3(uint x) {
  uint e = (x >> 3) & 15u, m = x & 7u;
  return x == 0x7Fu ? 0.0f : e != 0u ? as_float((e + 119u) << 23 | m << 20) : (float)m * (1.0f / 1024.0f);
}
// f8_e4m3 to f32 (deq.glsl).
static inline float f8_e4m3_to_f32(uint x) {
  uint ax = x & 0x7Fu;
  if (ax == 0u || ax == 0x7Fu) return 0.0f;
  uint exp = ax >> 3u, man = ax & 7u;
  float mag = (exp == 0u) ? (float)man * (1.0f / 512.0f) : as_float(((exp + 120u) << 23u) | (man << 20u));
  return (x & 0x80u) != 0u ? -mag : mag;
}
// 3^n, n < 5, with no table (tq.glsl).
static inline uint tq_pow3(uint n) { return n == 4u ? 81u : ((0x1B090301u >> (8u * n)) & 255u); }
// TQ1_0 trit n of byte v (llama.cpp dequantize_row_tq1_0).
static inline int tq1_trit(uint v, uint n) { uint q = (v * tq_pow3(n)) & 255u; return (int)((q * 3u) >> 8) - 1; }
// Trit n of each byte of w (p = 3^n) as a byte 0..2, two bytes at a time in 16-bit lanes (tq.glsl).
static inline uint trit4(uint w, uint p) {
  uint a = ((w & 0x00ff00ffu) * p) & 0x00ff00ffu, c = (((w >> 8) & 0x00ff00ffu) * p) & 0x00ff00ffu;
  return (((a * 3u) >> 8) & 0x00030003u) | ((((c * 3u) >> 8) & 0x00030003u) << 8);
}

// The GLSL `dotPacked4x8EXT(int, int)`: the four int8 of each operand dotted, as one int32 (the NVIDIA
// dp4a; OpenCL's dot product of char4 vectors compiles to the same DP4A on Intel).
static inline int dp4a8(int a, int b) {
  char4 av = (char4)(a & 255, (a >> 8) & 255, (a >> 16) & 255, (a >> 24) & 255);
  char4 bv = (char4)(b & 255, (b >> 8) & 255, (b >> 16) & 255, (b >> 24) & 255);
  return av.s0 * bv.s0 + av.s1 * bv.s1 + av.s2 * bv.s2 + av.s3 * bv.s3;
}
// dotPacked4x8EXT(lo, x) + dotPacked4x8EXT(hi, c) as in the gemv_q sb_step.
static inline int dp4a_lo_hi(uint lo, uint hi, uint a, uint c) {
  return dp4a8((int)lo, (int)a) + dp4a8((int)hi, (int)c);
}

#endif
