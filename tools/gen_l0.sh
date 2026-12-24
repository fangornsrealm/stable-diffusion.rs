#!/bin/bash
# Compile every src/l0/ocl/sd.cl to a native Level Zero binary for this device (Battlemage `bmg-g31`) into
# src/l0/bin/<name>_bmg.bin. The Rust side `include_bytes!`s those (src/l0/mod.rs); a fresh binary per source
# is checked by tests/backend.rs l0_bins_are_fresh. Rerun after editing any .cl or on an ocloc upgrade:
#   ocloc --version && touch src/l0/ocl/sd.cl && tools/gen_l0.sh
set -euo pipefail
cd "$(dirname "$0")/.."
DEVICE=${L0_DEVICE:-bmg-g31}
OCLOC=${OCLOC:-ocloc}
OUT=src/l0/bin
mkdir -p "$OUT"
stamp="$OUT/.ocloc-toolchain"
cur="$($OCLOC --version 2>/dev/null)"
if [ -f "$stamp" ] && [ "$(cat "$stamp")" = "$cur" ]; then
    echo "ocloc $cur unchanged"
else
    echo "$cur" > "$stamp"
fi
for f in src/l0/ocl/sd.cl; do
    name=$(basename "$f" .cl)
    case "$name" in *_probe) continue;; esac  # probe kernels are not shipped
    bin="$OUT/${name}_bmg.bin"
    if [ -f "$bin" ] && [ "$bin" -nt "$f" ] && [ "$bin" -nt tools/gen_l0.sh ]; then
        echo "skip  $name (up to date)"
        continue
    fi
    echo "comp  $name -> ${name}_bmg.bin"
    tmp=$(mktemp -d)
    # No -q: with it, ocloc 26.31 segfaults (exit 245, no diagnostics) on any compile error; without it the
    # diagnostic prints and the exit code is clean. ocloc resolves #include relative to the *cwd*, not the source
    # file, so compile from the ocl directory.
    (cd src/l0/ocl && $OCLOC compile -file "$(basename "$f")" -device "$DEVICE" -options "-cl-std=CL3.0" -out_dir "$tmp")
    # ocloc writes <name>.bin next to nothing useful; find whatever it produced
    produced=$(find "$tmp" -name "*.bin" | head -1)
    [ -n "$produced" ] || { echo "ocloc produced no binary for $name" >&2; cat "$tmp"/* 2>/dev/null | head -20; exit 1; }
    cp "$produced" "$bin"
    rm -rf "$tmp"
done
echo "done: $(ls "$OUT"/*.bin | wc -l) binaries in $OUT"
