#!/usr/bin/env bash
# Build ot-wasm: cargo → wasm-bindgen → wasm-opt. Output: packages/ot-wasm/pkg/
# Usage: scripts/build_wasm.sh [release|size]
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:-release}"
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env"
PROFILE_FLAG="--release"
OPT="-O3"
if [ "$MODE" = "size" ]; then PROFILE_FLAG="--profile wasm-size"; OPT="-Oz"; fi
cargo build -p ot-wasm --target wasm32-unknown-unknown $PROFILE_FLAG
DIR=target/wasm32-unknown-unknown/release
[ "$MODE" = "size" ] && DIR=target/wasm32-unknown-unknown/wasm-size
OUT=packages/ot-wasm/pkg
rm -rf "$OUT" && mkdir -p "$OUT"
wasm-bindgen --target web --out-dir "$OUT" --out-name ot_wasm "$DIR/ot_wasm.wasm"
# Results leave wasm memory through the Float64Array (Float32Array) copy
# constructor, which allocates without zero-filling, instead of
# TypedArray.prototype.slice (Node 24: 3.9 instead of 5.6 us for 128 KB, 0.6
# instead of 1.4 us for 8 KB).
node -e '
const fs = require("fs"), f = process.argv[1];
const src = fs.readFileSync(f, "utf8");
const re = /getArray(F64|F32)FromWasm0\((ret\[0\], ret\[1\])\)\.slice\(\)/g;
const found = src.match(re) || [];
if (!found.some((s) => s.includes("F64")) || !found.some((s) => s.includes("F32"))) {
  console.error("build_wasm.sh: Float64Array and Float32Array result copies not both found in the wasm-bindgen glue"); process.exit(1);
}
fs.writeFileSync(f, src.replace(re, (_, t, args) => `new Float${t.slice(1)}Array(getArray${t}FromWasm0(${args}))`));
console.log(`result copies rewritten: ${found.length}`);
' "$OUT/ot_wasm.js"
if command -v wasm-opt >/dev/null; then
  wasm-opt $OPT --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-reference-types --enable-multivalue \
    -o "$OUT/ot_wasm_bg.wasm" "$OUT/ot_wasm_bg.wasm"
fi
ls -la "$OUT"
