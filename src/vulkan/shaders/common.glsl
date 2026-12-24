// Shared numerics for the sdrsc Vulkan backend, ported from the rustingstrata-intel Vulkan kernels
// (`src/vulkan/shaders/common.glsl`). The host passes the same values the L0 OpenCL kernels take:
// device addresses as u64 through a 128-byte push-constant block, then the trailing scalars in order.
#version 450
#extension GL_EXT_scalar_block_layout : require
layout(set = 0, binding = 0, scalar) buffer AddrBlock { u64 a[16]; };
#define P(i) addressOf(a[i])
#define BUF(i) ((float[])P(i))

// a / b refined toward the IEEE (CUDA) result, as common.glsl's fdiv.
float fdiv(float a, float b) {
    float y0 = 1.0 / b;
    float y = fma(fma(-b, y0, 1.0), y0, y0);
    float q = a * y;
    float r = fma(fma(-q, b, a), y, q);
    return (isinf(a) || isinf(b) || b == 0.0) ? a / b : r;
}
// sqrt refined by one Newton step (common.glsl).
float sqrt_(float x) {
    float s = sqrt(x);
    float r = fma(fma(-s, s, x), fdiv(0.5, s), s);
    return (x > 0.0 && !isinf(x)) ? r : s;
}
// expf as CUDA compiles it (common.glsl's expf_).
float expf_(float x) {
    float t = clamp(fma(x, -0.00000717641f, 0.5), 0.0, 1.0);
    float y = floor(t * 252.0);
    if (fma(t, 252.0, -y) < 0.0) y -= 1.0;
    float r = fma(x, -1.4426950216e7f / 4.194304e6f, fma(x, 1.4426950408889634, 126.0 - y));
    return exp2(r) * floatBitsToUint(intBitsToFloat((int(uint(y + 1.0)) << 23)));
}
float sigmoid_(float v) { return 1.0 / (1.0 + expf_(-v)); }
float silu_(float v) { return v * sigmoid_(v); }
// GELU tanh approximation (the OpenCL kernel's gelu).
float gelu_(float v) {
    float inner = 0.7978845608028654 * (v + 0.044715 * v * v * v);
    return 0.5 * v * (1.0 + tanh(inner));
}
// Whole-workgroup sum through shared memory (the kernels dispatch with local_size_x = 256).
shared float ls_[256];
float block_sum_(float v) {
    uint tid = gl_LocalInvocationIndex;
    uint sz = 256;
    ls_[tid] = v;
    barrier();
    for (uint s = sz >> 1; s > 0; s >>= 1) {
        if (tid < s) ls_[tid] = ls_[tid] + ls_[tid + s];
        barrier();
    }
    return ls_[0];
}