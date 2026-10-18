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
# RUSTFLAGS would replace the target flags of .cargo/config.toml (simd128 and
# the other wasm features) and the path remapping below.
if [ -n "${RUSTFLAGS:-}" ] || [ -n "${CARGO_ENCODED_RUSTFLAGS:-}" ]; then
  echo "build_wasm.sh: unset RUSTFLAGS / CARGO_ENCODED_RUSTFLAGS; they override .cargo/config.toml" >&2
  exit 1
fi
TARGET_DIR="${CARGO_TARGET_DIR:-target}"

# Panic locations embed source paths, which would put the build machine's home
# directory into the wasm (for example the cargo registry path of js-sys).
# Remap every local prefix to a neutral one. rustc applies the last matching
# --remap-path-prefix, so the mappings go from the shortest prefix to the
# longest: a more specific prefix nested in another one wins.
REMAPS=()
add_remap() { # add_remap FROM TO: the path as given and, if different, its physical path
  [ -n "$1" ] && [ -d "$1" ] || return 0
  REMAPS+=("${#1}	$1=$2")
  local phys
  phys="$(cd "$1" && pwd -P)"
  [ "$phys" = "$1" ] || REMAPS+=("${#phys}	$phys=$2")
}
add_remap "$PWD" /ot-wasm
add_remap "$(mkdir -p "$TARGET_DIR" && cd "$TARGET_DIR" && pwd)" /ot-wasm/target
add_remap "$(rustc --print sysroot)" /rustc-sysroot
CARGO_HOME_DIR="${CARGO_HOME:-$HOME/.cargo}"
add_remap "$CARGO_HOME_DIR/registry/src" /cargo/registry/src
add_remap "$CARGO_HOME_DIR/git/checkouts" /cargo/git/checkouts
toml_str() { local s="${1//\\/\\\\}"; printf '"%s"' "${s//\"/\\\"}"; }
MAX_MEMORY="${WASM_MAX_MEMORY:-4294967296}"
FLAGS="$(toml_str "-C"), $(toml_str "link-arg=--max-memory=$MAX_MEMORY")"
while IFS= read -r m; do
  FLAGS="${FLAGS:+$FLAGS, }$(toml_str "--remap-path-prefix=$m")"
done < <(printf '%s\n' "${REMAPS[@]}" | sort -n -s -k1,1 | cut -f2-)
# --config arrays are appended to the target rustflags of .cargo/config.toml.
cargo build -p ot-wasm --target wasm32-unknown-unknown "${PROFILE_FLAGS[@]}" \
  --config "target.wasm32-unknown-unknown.rustflags = [$FLAGS]"
DIR="$TARGET_DIR/wasm32-unknown-unknown/$PROFILE"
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
# The glue keeps the instance in module variables and has no way to drop it;
# `unload()` of the TypeScript API needs one, so the glue gets an export that
# forgets the instance and the views of its memory, after which the memory
# can be reclaimed and the next init instantiates the module afresh. The
# variables are read from __wbg_finalize_init, which sets them; the build
# fails if the glue no longer has that shape.
node -e '
const fs = require("fs"), [js, dts] = process.argv.slice(1);
const src = fs.readFileSync(js, "utf8");
const fin = /function __wbg_finalize_init\(instance, module\) \{\n([\s\S]*?)\n\}/.exec(src);
const caches = fin ? [...fin[1].matchAll(/^\s*(cached\w+Memory0) = null;$/gm)].map((m) => m[1]) : [];
if (!fin || !/^let wasmModule, wasmInstance, wasm;$/m.test(src) || caches.length === 0) {
  console.error("build_wasm.sh: the wasm-bindgen glue no longer keeps its instance as expected; __ot_unload cannot be added"); process.exit(1);
}
const body = ["wasm = undefined;", "wasmInstance = undefined;", "wasmModule = undefined;", ...caches.map((c) => `${c} = null;`)];
fs.writeFileSync(js, src + "\n/** Added by scripts/build_wasm.sh: forget the instance (`unload()` of @topolab/ot-wasm). */\nexport function __ot_unload() {\n" + body.map((l) => `    ${l}\n`).join("") + "}\n");
fs.appendFileSync(dts, "\n/** Added by scripts/build_wasm.sh: forget the instance (`unload()` of @topolab/ot-wasm). */\nexport function __ot_unload(): void;\n");
console.log(`__ot_unload added (clears ${caches.length} memory views)`);
' "$STAGE/ot_wasm.js" "$STAGE/ot_wasm.d.ts"
node scripts/patch_memory_glue.mjs "$STAGE/ot_wasm.js" "$STAGE/ot_wasm_bg.wasm" "$MAX_MEMORY"
if command -v wasm-opt >/dev/null; then
  # The producers and target_features custom sections are metadata no engine
  # reads (250 bytes); the code is the same with or without them.
  wasm-opt $OPT --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-reference-types --enable-multivalue \
    --strip-producers --strip-target-features \
    -o "$STAGE/ot_wasm_bg.wasm" "$STAGE/ot_wasm_bg.wasm"
fi
# Floating-point lane reads through an integer lane. Rosetta for Linux
# (Docker Desktop's linux/amd64 containers and other Linux VMs on Apple
# silicon) gives a scalar floating-point instruction the register's previous
# value when the register was last written by movhlps or by a VEX vector load,
# which is how V8 compiles f64x2.extract_lane (lane 1; lane 0 of a loaded or
# reloaded v128); @topolab/tda-wasm computed wrong values there without an
# error. Each f64x2.extract_lane k becomes i64x2.extract_lane k;
# f64.reinterpret_i64: the same bits on every engine, moved through a
# general-purpose register (one byte more per read). After wasm-opt, so that
# no pass can fold it back. scripts/f64_lane_reads.mjs is a copy of
# tda-wasm's (scripts/sync-f64-lane-reads.mjs); binaryen's own reading of the
# result, when wasm-dis is installed (CI and ci-local), must show no
# floating-point lane read either.
node scripts/f64_lane_reads.mjs rewrite "$STAGE/ot_wasm_bg.wasm" "$STAGE/ot_wasm_bg.wasm"
if command -v wasm-dis >/dev/null; then
  left=$(wasm-dis --enable-simd "$STAGE/ot_wasm_bg.wasm" | grep -cE '\((f64x2|f32x4)\.extract_lane' || true)
  [ "$left" = 0 ] || { echo "build_wasm.sh: binaryen still reads $left floating-point lane reads after the rewrite" >&2; exit 1; }
fi
node scripts/check_wasm_paths.mjs "$STAGE"
chmod 755 "$STAGE"
rm -rf "$OUT"
mv "$STAGE" "$OUT"
ls -la "$OUT"
