#ifndef L0_ATTN_CL
#define L0_ATTN_CL
// Step 4 of docs/level-zero-plan.md: the decode attention family. Ports of src/vulkan/shaders/attn_decode.comp,
// attn_decode_llama.comp and attn_merge.comp. The GLSL specialization constants (PER/G/GQA/WIDE) become trailing
// runtime arguments; the KV cache is the f16 mode 0 the L0 backend runs (kv_store's f16 path), so the quantized-KV
// load paths (ldkv2/ldkv4, tq, WIDE) are not ported here.
//
// The GLSL's subgroupShuffleXor chains are replaced by the local-memory sg_* helpers of num.cl (the loader's
// sub-group ops are broken on this machine — docs/level-zero-plan.md): the kernels' last two arguments are the
// exchange buffers (step3's `ocl_sg_uses` pushes them).
#include "num.cl"

// ---------------------------------------------------------------- attn_decode (attn_decode.comp) --------------
// Split-position decode attention. Workgroup (x, s): token x % nt, the G query heads (x / nt) * G .. + G - 1 of one
// KV head, split s of the positions. Lane owns PER = hd / 32 dims. GQA picks the entry point: the G = 1 kernel
// works below gq_min positions, the G > 1 one from it on (the host dispatches, as the Vulkan backend does).
//
// The local arrays mirror the GLSL's `shared` ones (one __local float block, sized by the host):
//   sq[8 * 256]   the G * HD query values; at the end of the kernel it again holds the NW * HD partials
//   ss[8 * 32]    the chunk's scores per head
//   sc[8] sm[8] sl[8]   the per-head rescale factor, max and sum
__kernel void attn_decode(__global const float* __restrict q, __global const unsigned short* __restrict kc,
                         __global const unsigned short* __restrict vc, __global float* __restrict part,
                         __global const int* __restrict step, __global const int* __restrict sel,
                         uint sst, uint nh, uint nkv, float scale, int gq_min, uint pz, uint nt, int win,
                         __global const float* __restrict sink, uint per, uint g, uint gqa,
                         __local const uint* sg_u8, __local const float* sg_f8) {
  const uint C = 32, J = 4, NW = 8;
  uint HD = per * 32;
  uint t = get_group_id(0) % nt, bx = get_group_id(0) / nt, sy = get_group_id(1), ns = get_num_groups(1);
  uint qo = t * nh * HD, po = t * pz;
  int pos = step[2 * t];
  // The regime filter must not `return`: this loader's barrier does not synchronise threads that hit
  // different barrier counts (docs/level-zero-plan.md), so every thread runs the structure with an empty
  // range instead and the part writes are skipped for the off-regime.
  int off = (pos + 1 >= gq_min) != (gqa != 0u) ? 1 : 0;
  float ninf = as_float(0xff800000u);
  uint so = t * sst;
  int sp = sel != 0 && sel[so] >= 0;
  // At least 16 positions per split: short contexts use few workgroups instead of many near-empty ones.
  uint base = sp ? 0u : (win > 0 ? (uint)(pos + 1 - win > 0 ? pos + 1 - win : 0) : 0u);
  uint n_pos = sp ? (uint)sel[so] : (uint)(pos) + 1 - base;
  uint per_s = max((n_pos + ns - 1) / ns, 16u), p0 = sy * per_s, p1 = min(n_pos, p0 + per_s);
  uint tid = get_local_id(0), w = sg_block(tid), lane = sg_lane(tid), h0 = bx * g;
  __local float sq[8 * 256];
  __local float ss[8 * 32];
  __local float sc[8], sm[8], sl[8];
  // The V accumulator, in local memory (see the note at its use below).
  __local float acc_l[8 * 256];
  if (off != 0 || p0 >= n_pos) {  // empty split / off-regime: the merge reads max = -inf, sum = 0 from these
    for (uint i = 0; i < g; i++)
      for (uint d = tid; d < HD + 2; d += 256) part[po + ((h0 + i) * ns + sy) * (HD + 2) + d] = d == HD ? ninf : 0.0f;
  } else {
  uint gg = h0 / (nh / nkv);
  for (uint i = tid; i < g * HD; i += 256) sq[i] = q[qo + h0 * HD + i];
  // The V accumulator lives in local memory, not in a per-thread register array: ocloc 26.44 mis-compiles
  // the register array for the workgroup's upper lanes (measured: acc[0..1] NaN for tid >= 32, correct for
  // tid < 32 — the local-memory version is exact). The GLSL keeps it in registers (precise float acc[G*PER])
  // and Vulkan does not hit it; revisit if the register version is ever exact on this compiler.
  float *acc = acc_l + tid * 8;
  float l = 0.0f, m = ninf;
  for (uint i = 0; i < 8 * 8; i++) acc[i] = 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint c0 = p0; c0 < p1; c0 += C) {
    float s_part[8 * 8];  // J * G scores of this lane's chunk
    for (uint j = 0; j < J; j++) {
      uint tt = c0 + w * J + j;
      uint cellv = sp ? (uint)sel[so + 1 + (tt < p1 ? tt : p1 - 1)] : base + (tt < p1 ? tt : p1 - 1);
      // The f16 cache's word index of this lane's first dim: (cell * nkv + gg) * HD + lane * PER, over 2.
      uint r = ((cellv * nkv + gg) * HD + lane * per) >> 1;
      uint kr[8];
      for (uint d = 0; d < per / 2; d++) kr[d] = tt < p1 ? (uint)kc[r + d] : 0u;
      float kf[8];
      for (uint d = 0; d < per; d++) kf[d] = (d & 1) ? h2f(kr[d >> 1] >> 16) : h2f(kr[d >> 1] & 0xffffu);
      for (uint i = 0; i < g; i++) {
        float s = 0.0f;
        for (uint d = 0; d < per; d++) s = fma(sq[i * HD + lane * per + d], kf[d], s);
        s_part[j * g + i] = s;
      }
    }
    // The J * G scores across the 32 lanes of the subgroup (the GLSL's subgroupShuffleXor chain): a local block
    // reduction over the subgroup's lanes; lane l ends with the sum of s_part[l / (32 / (J * G))].
    {
      const uint N = J * g > 32 ? 32 : J * g;  // scores reduced per subgroup (J * G <= 32 for the tested shapes)
      const uint L = 32 / N;
      for (uint S = N / 2; S >= 1; S /= 2) {
        bool hi = (lane & (S * L)) != 0;
        for (uint i = 0; i < S; i++) {
          float keep = hi ? s_part[i + S] : s_part[i], send = hi ? s_part[i] : s_part[i + S];
          s_part[i] = keep + sgx_f(sg_f8, send, tid, S * L);
        }
      }
      float s = s_part[0];
      for (uint o = 16 / N; o >= 1; o /= 2) s += sgx_f(sg_f8, s, tid, o);
      uint k = lane / L, j = k / g;
      if (lane % L == 0) {
        uint slot = (k % g) * C + w * J + j;
        ss[slot] = c0 + w * J + j < p1 ? s * scale : ninf;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    {  // the chunk holds at least one position, so mn is finite. Every thread runs the exchange helpers'
      // barriers (the `w < g` branch version mis-compiles for the workgroup's upper lanes — measured:
      // acc NaN for tid >= 32). The threads past the head count read ss out of its bounds (harmless:
      // the read value only feeds their own, discarded, softmax).
      float s = ss[w * C + lane], mn = fmax(m, warp_max(sg_f8, s, tid));
      float e = expf_(s - mn), c = expf_(m - mn);
      ss[w * C + lane] = e;
      l = fma(l, c, warp_sum(sg_f8, e, tid));
      m = mn;
      if (lane == 0) sc[w] = c;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint j = 0; j < J; j++) {
      uint tt = c0 + w * J + j;
      uint cellv = sp ? (uint)sel[so + 1 + (tt < p1 ? tt : p1 - 1)] : base + (tt < p1 ? tt : p1 - 1);
      uint r = ((cellv * nkv + gg) * HD + lane * per) >> 1;
      uint vr[8];
      for (uint d = 0; d < per / 2; d++) vr[d] = tt < p1 ? (uint)vc[r + d] : 0u;
      float vf[8];
      for (uint d = 0; d < per; d++) vf[d] = (d & 1) ? h2f(vr[d >> 1] >> 16) : h2f(vr[d >> 1] & 0xffffu);
      for (uint i = 0; i < g; i++) {
        float e = ss[i * C + w * J + j];
        for (uint d = 0; d < per; d++) {
          // The GLSL rescales the accumulator by the chunk's rescale factor on its first j (acc * sc, then add).
          acc[i * per + d] = j == 0 ? fma(acc[i * per + d], sc[i], e * vf[d]) : fma(e, vf[d], acc[i * per + d]);
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  // The queries are no longer needed (the loop ends on a barrier): sq again holds the NW * HD subgroup partials,
  // written per head as the GLSL does (acc[i] spread over the workgroup, summed over the NW subgroups).
  if (w < g && lane == 0) { sm[w] = m; sl[w] = l; }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint i = 0; i < g; i++) {
    // The GLSL writes acc[i * PER + d] into sq[w * HD + lane * PER + d] (the queries' slot), then sums sq over
    // the NW subgroups per dim. Here acc is in registers: spread it through sq the same way.
    for (uint d = 0; d < per; d++) sq[w * HD + lane * per + d] = acc[i * per + d];
    barrier(CLK_LOCAL_MEM_FENCE);
    uint pp = po + ((h0 + i) * ns + sy) * (HD + 2);
    for (uint d = tid; d < HD; d += 256) {
      float o = 0.0f;
      for (uint k = 0; k < NW; k++) o += sq[k * HD + d];
      part[pp + d] = o;
    }
    if (tid == 0) { part[pp + HD] = sm[i]; part[pp + HD + 1] = sl[i]; }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  }  // empty (off-regime / no positions)
}

// ---------------------------------------------------------------- attn_decode_llama (attn_decode_llama.comp) ----
// --llama-numerics decode attention: one query head per workgroup, the q and every accumulation rounded to f16.
// Workgroup (x, s) = token x % nt, head x / nt, chunk s of the positions. Writes attn_decode's partials for
// attn_merge. The GLSL's NTH = 6 / R = (hd + 255)/256 become the runtime arguments nth and r.
__kernel void attn_decode_llama(__global const float* __restrict q, __global const unsigned short* __restrict kc,
                                __global const unsigned short* __restrict vc, __global float* __restrict part,
                                __global const int* __restrict step, __global const int* __restrict sel,
                                uint sst, uint nh, uint nkv, float scale, uint pz, uint nt, int win,
                                __global const float* __restrict sink, uint hd, uint nth, uint r,
                                __local const uint* sg_u8, __local const float* sg_f8) {
  uint t = get_group_id(0) % nt, h = get_group_id(0) / nt, sy = get_group_id(1), ns = get_num_groups(1);
  uint tid = get_local_id(0), w = sg_block(tid), lane = sg_lane(tid), g = h / (nh / nkv);
  uint so = t * sst;
  int sp = sel != 0 && sel[so] >= 0;
  uint base = sp ? 0u : (win > 0 ? (uint)((step[2 * t] + 1 - win) > 0 ? step[2 * t] + 1 - win : 0) : 0u);
  uint n_pos = sp ? (uint)sel[so] : (uint)step[2 * t] + 1 - base;
  uint n_kv = (n_pos + 255) / 256 * 256, nc = n_kv >= 512 ? nth : 1;
  uint cs = (n_kv + nc - 1) / nc, p0 = sy * cs, p1 = sy < nc ? (n_pos < p0 + cs ? n_pos : p0 + cs) : 0;
  __local float sq[256], ss[256];
  for (uint d = tid; d < hd; d += 256) sq[d] = rh(q[(t * nh + h) * hd + d]);
  float acc[2], l = 0.0f;
  float m = as_float(0xff800000u);
  for (uint i = 0; i < 2; i++) acc[i] = 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint t0 = p0; t0 < p1; t0 += 32) {
    uint n = p1 - t0 < 32 ? p1 - t0 : 32;
    for (uint j = w; j < n; j += 8) {
      uint cell = sp ? (uint)sel[so + 1 + t0 + j] : base + t0 + j;
      uint kr = (cell * nkv + g) * hd;
      float s = 0.0f;
      for (uint d = lane; d < hd; d += 32) s = fma(sq[d], h2f((uint)kc[kr + d]), s);
      s = warp_sum(sg_f8, s, tid);
      if (lane == 0) ss[j] = s * scale;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint j = 0; j < n; j++) {
      uint cell = sp ? (uint)sel[so + 1 + t0 + j] : base + t0 + j;
      uint vr = (cell * nkv + g) * hd;
      float s = ss[j], ms = 1.0f, vs = 1.0f;
      if (s > m) { ms = expf_(m - s); m = s; for (uint i = 0; i < (int)r; i++) acc[i] = rh(acc[i] * ms); }
      else vs = expf_(s - m);
      for (uint i = 0; i < (int)r; i++) {
        uint d = tid + 256 * i;
        if (d < hd) acc[i] = rh(fma(h2f((uint)vc[vr + d]), vs, acc[i]));
      }
      l = fma(l, ms, vs);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  uint pp = t * pz + (h * ns + sy) * (hd + 2);
  for (uint i = 0; i < (int)r; i++) { uint d = tid + 256 * i; if (d < hd) part[pp + d] = acc[i]; }
  if (tid == 0) { part[pp + hd] = m; part[pp + hd + 1] = l; }
}

// ---------------------------------------------------------------- attn_merge (attn_merge.comp) -----------------
// Workgroup (h, 0, t) = query head h of token t: out = (sum of split partials) / (sum of split sums) * sigmoid(gate),
// the gate skipped when qg is null. The f16 cache is mode 0 (no TQ inverse WHT), and xq is not written (the L0
// backend's attn_decode_q leaves that to quant_xq, as the trait's default does).
__kernel void attn_merge(__global const float* __restrict part, __global const float* __restrict qg,
                         __global float* __restrict out_, __global const int* __restrict step,
                         uint hd, uint ns, uint ns1, int gq_min, __global const float* __restrict sink,
                         uint nh, uint nt, __local const uint* sg_u8, __local const float* sg_f8) {
  uint h = get_group_id(0), z = get_group_id(2), tid = get_local_id(0);
  uint ns_ = step[2 * z] + 1 < gq_min ? ns1 : ns;  // attn_decode ran, not attn_decode_gqa
  uint pp = z * nh * ns_ * (hd + 2) + h * ns_ * (hd + 2);
  __local float ws[256];
  float sk = sink != 0 ? sink[h] : as_float(0xff800000u);
  if (tid < ns_) ws[tid] = part[pp + tid * (hd + 2) + hd];
  barrier(CLK_LOCAL_MEM_FENCE);
  float M = as_float(0xff800000u);
  for (uint s = 0; s < ns_; s++) M = fmax(M, ws[s]);
  M = fmax(M, sk);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (tid < ns_) ws[tid] = expf_(ws[tid] - M);
  barrier(CLK_LOCAL_MEM_FENCE);
  float L = 0.0f;
  for (uint s = 0; s < ns_; s++) L = fma(part[pp + s * (hd + 2) + hd + 1], ws[s], L);
  if (sink != 0) L += expf_(sk - M);
  for (uint d = tid; d < hd; d += 256) {
    float o = 0.0f;
    for (uint s = 0; s < ns_; s++) o = fma(part[pp + s * (hd + 2) + d], ws[s], o);
    o = fdiv(o, L);
    float gate = qg != 0 ? sigmoid(qg[(z * nh + h) * 2 * hd + hd + d]) : 1.0f;
    out_[(z * nh + h) * hd + d] = o * gate;
  }
}
#endif