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
if command -v wasm-opt >/dev/null; then
  wasm-opt $OPT --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-reference-types --enable-multivalue \
    -o "$OUT/ot_wasm_bg.wasm" "$OUT/ot_wasm_bg.wasm"
fi
ls -la "$OUT"
