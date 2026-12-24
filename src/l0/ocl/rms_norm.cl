// Level Zero kernel `rms_norm` (the `rms_norm_q` with `xq == 0` and `res == 0` path — the only path the
// engine calls on this backend): one workgroup per row, `out[r] = rmsnorm(x[r]) * w[r]`.
// Arguments are scalars/pointers in the order `l0::Gpu::rms_norm_q` sets them.
#include "num.cl"

__kernel void rms_norm(__global const float* __restrict x,
                       __global const float* __restrict w,
                       __global float* __restrict o,
                       uint xs,
                       uint os,
                       uint n,
                       float eps) {
  __local float ls[256];
  uint r = get_group_id(0);
  uint xo = r * xs;
  uint oo = r * os;
  uint i = get_local_id(0);
  float s = 0.0f;
  for (; i < n; i += get_local_size(0)) s += x[xo + i] * x[xo + i];
  float sc = fdiv(1.0f, sqrt_(fdiv(block_sum(s, ls), (float)n) + eps));
  for (i = get_local_id(0); i < n; i += get_local_size(0)) o[oo + i] = x[xo + i] * sc * w[i];
}
