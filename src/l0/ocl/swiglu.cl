// Level Zero kernel `swiglu`: g = silu(g) * u. OpenCL port of `src/vulkan/shaders/swiglu.comp`.
// The workgroup size (256) is set by the host via `zeKernelSetGroupSize`, matching the GLSL
// `layout(local_size_x = 256)`.
#include "num.cl"

__kernel void swiglu(__global float* __restrict g,
                     __global const float* __restrict u,
                     uint n) {
  uint i = get_global_id(0);
  if (i < n) g[i] = silu(g[i]) * u[i];
}
