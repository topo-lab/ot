#!/usr/bin/env bash
# Build ot-wasm: cargo → wasm-bindgen → wasm-opt. Output: packages/ot-wasm/pkg/
# Usage: scripts/build_wasm.sh [release|size]
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:-release}"
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env"
case "$MODE" in
  release) PROFILE_FLAGS=(--release); PROFILE=release; OPT=-O3 ;;
  size) PROFILE_FLAGS=(--profile wasm-size); PROFILE=wasm-size; OPT=-Oz ;;
  *) echo "Usage: scripts/build_wasm.sh [release|size]" >&2; exit 1 ;;
esac
cargo build -p ot-wasm --target wasm32-unknown-unknown "${PROFILE_FLAGS[@]}"
DIR="${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/$PROFILE"
OUT=packages/ot-wasm/pkg
if [ ! -f "$DIR/ot_wasm.wasm" ]; then
  echo "Compiled WASM not found at $DIR/ot_wasm.wasm" >&2
  exit 1
fi
# Keep the previous loader/binary pair intact until both new files are ready.
STAGE="$(mktemp -d "${OUT}.build.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT
wasm-bindgen --target web --out-dir "$STAGE" --out-name ot_wasm "$DIR/ot_wasm.wasm"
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
' "$STAGE/ot_wasm.js"
if command -v wasm-opt >/dev/null; then
  # The producers and target_features custom sections are metadata no engine
  # reads (250 bytes); the code is the same with or without them.
  wasm-opt $OPT --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-reference-types --enable-multivalue \
    --strip-producers --strip-target-features \
    -o "$STAGE/ot_wasm_bg.wasm" "$STAGE/ot_wasm_bg.wasm"
fi
chmod 755 "$STAGE"
rm -rf "$OUT"
mv "$STAGE" "$OUT"
ls -la "$OUT"
