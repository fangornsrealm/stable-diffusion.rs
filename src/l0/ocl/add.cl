// Level Zero kernel `add`: x += y. OpenCL port of `src/vulkan/shaders/add.comp` (buffer references -> `__global`
// pointers). Arguments below are scalars/pointers in the exact order `l0::Gpu::add` sets them, so the test in
// `tests/backend.rs` (which calls `add(x, y, n)`) matches the Vulkan kernel's semantics.
__kernel void add(__global float* __restrict x,
                  __global const float* __restrict y,
                  uint n) {
  uint i = get_global_id(0);
  if (i < n) x[i] += y[i];
}
