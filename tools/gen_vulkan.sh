#!/bin/sh
# Compile src/vulkan/shaders/kernels.comp into one SPIR-V per kernel into src/vulkan/spv/<name>.spv
# (embedded by src/vulkan/mod.rs with include_bytes!). Same convention as rustingstrata's
# tools/gen_spirv.sh. Rerun after editing kernels.comp or on a glslc upgrade.
set -eu
cd "$(dirname "$0")/.."
src=src/vulkan/shaders/kernels.comp
out=src/vulkan/spv
mkdir -p "$out"
KERNELS="GEMM GELU SILU SILU_MUL NORM_ROWS LINCOMB ADD ATTN ECHO"
for k in $KERNELS; do
    if [ -f "$out/$k.spv" ] && [ "$out/$k.spv" -nt "$src" ] && [ "$out/$k.spv" -nt tools/gen_vulkan.sh ]; then
        continue
    fi
    echo "comp  kernels.comp -DKERNEL_$k -> $(echo $k | tr A-Z a-z).spv"
    glslc --target-env=vulkan1.3 -O "-DKERNEL_$k" -o "$out/$(echo $k | tr A-Z a-z).spv" "$src"
    spirv-val "$out/$(echo $k | tr A-Z a-z).spv" || { echo "spirv-val failed for $k" >&2; exit 1; }
done
echo "done: $(ls "$out"/*.spv | wc -l) SPIR-V modules in $out"