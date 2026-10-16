#!/usr/bin/env bash
# Checks the built package where Rosetta for Linux runs it: in a linux/amd64
# Docker container. Not part of npm test or ci-local; run it on demand, on an
# Apple-silicon Mac with Docker Desktop's "Use Rosetta for x86_64/amd64
# emulation on Apple Silicon" on. Elsewhere linux/amd64 runs natively or under
# QEMU, which execute these instructions correctly: the script says so and the
# check proves less. Adapted from @topolab/tda-wasm's scripts/rosetta_check.sh.
#
#   scripts/build_wasm.sh && npm run build:ts --prefix packages/ot-wasm
#   scripts/rosetta_check.sh                       # Node 24
#   ROSETTA_CHECK_NODE=22 scripts/rosetta_check.sh # Node 22
#
# Rosetta for Linux gives a scalar floating-point instruction the register's
# previous value when that register was last written by movhlps/vmovhlps or by
# a VEX vector load (vmovdqu ...), which V8 emits for f64x2.extract_lane;
# scripts/build_wasm.sh rewrites those reads (scripts/f64_lane_reads.mjs).
#
# In the container (ubuntu 24.04, linux/amd64, pinned by digest; the checkout
# mounted read-only, with the host's packages/ot-wasm/node_modules, which are
# JavaScript only; named ot-rosetta-check-<pid>, removed afterwards):
#   1. the CPU it reports ("VirtualApple" is Rosetta);
#   2. the probe packages/ot-wasm/test/fixtures/rosetta_probe.mjs as written,
#      whose wrong values show that this machine has the fault, and rewritten,
#      which must be exact;
#   3. the package's test suite (npm test's node --test test/*.test.mjs).
# Exits 0 when the rewritten probe and the suite pass.
#
# Needs docker (on PATH, or Docker Desktop's), a built packages/ot-wasm (pkg/
# and dist/) with its node_modules, and the network the first time: Node's
# linux-x64 build from nodejs.org, checked against the SHA-256 below and
# cached in ~/.cache/tda-wasm-rosetta-check (the cache tda-wasm's script uses).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
die() { echo "rosetta_check: $*" >&2; exit 2; }

DOCKER_DESKTOP_BIN=/Applications/Docker.app/Contents/Resources/bin
if ! command -v docker >/dev/null && [ -x "$DOCKER_DESKTOP_BIN/docker" ]; then
  export PATH="$DOCKER_DESKTOP_BIN:$PATH" # also its credential helpers
fi
DOCKER=$(command -v docker) || die "docker not found"
PKG="$ROOT_DIR/packages/ot-wasm"
[ -f "$PKG/pkg/ot_wasm_bg.wasm" ] && [ -f "$PKG/dist/src/index.js" ] || die "no built package: run scripts/build_wasm.sh and npm run build:ts --prefix packages/ot-wasm"
[ -d "$PKG/node_modules" ] || die "no packages/ot-wasm/node_modules: run npm ci --prefix packages/ot-wasm"

# ubuntu:24.04, the linux/amd64 image (by digest: no local tag is re-pointed).
IMAGE=ubuntu@sha256:f610ab94648195aa356059f5b41d6085c9d4d903c072430cdd1af7bdb646106b
case "${ROSETTA_CHECK_NODE:-24}" in
  24) NODE=24.22.0 SHA256=cc2f601cee82d9a5a233302fe307abc600727035fd7d2c3a3571755989e95008 ;;
  22) NODE=22.23.3 SHA256=df450af89261115ef9f9e3830c3eeb2cc9213b63c720b1af623cb5dcbe2e02de ;;
  *) die "ROSETTA_CHECK_NODE must be 24 or 22" ;;
esac

CACHE=${XDG_CACHE_HOME:-$HOME/.cache}/tda-wasm-rosetta-check
DIR="node-v$NODE-linux-x64"
if [ ! -x "$CACHE/$DIR/bin/node" ]; then
  mkdir -p "$CACHE"
  curl -fsSL -o "$CACHE/$DIR.tar.xz" "https://nodejs.org/dist/v$NODE/$DIR.tar.xz" || die "cannot download Node $NODE"
  echo "$SHA256  $CACHE/$DIR.tar.xz" | shasum -a 256 -c - >/dev/null \
    || { rm -f "$CACHE/$DIR.tar.xz"; die "Node $NODE: SHA-256 mismatch"; }
  tar -xJf "$CACHE/$DIR.tar.xz" -C "$CACHE" && rm -f "$CACHE/$DIR.tar.xz"
fi

NAME="ot-rosetta-check-$$"
trap '"$DOCKER" rm -f "$NAME" >/dev/null 2>&1 || true' EXIT
"$DOCKER" run --rm --name "$NAME" --platform linux/amd64 \
  -v "$ROOT_DIR:/repo:ro" -v "$CACHE/$DIR:/node:ro" -w /repo/packages/ot-wasm -e HOME=/tmp "$IMAGE" bash -c '
set -uo pipefail
PATH=/node/bin:$PATH
cpu=$(sed -nE "s/^model name[[:space:]]*: //p" /proc/cpuinfo | head -1)
echo "rosetta_check: $(uname -m), CPU \"$cpu\", Node $(node --version)"
case "$cpu" in
  VirtualApple*) echo "rosetta_check: this is Rosetta for Linux" ;;
  *) echo "rosetta_check: not Rosetta (native or QEMU); the faults are not expected here" ;;
esac
node --input-type=module -e "
import { probeModule, runProbe } from \"/repo/packages/ot-wasm/test/fixtures/rosetta_probe.mjs\";
import { rewriteLaneReads } from \"/repo/scripts/f64_lane_reads.mjs\";
const show = (r) => [\"dist2\", \"lane0\"].map((k) => k + \" \" + r.got[k].join(\" \") + \" (exact \" + r.want[k] + \")\").join(\"; \");
const ok = (r) => [\"dist2\", \"lane0\"].every((k) => r.got[k].every((v) => v === r.want[k]));
const asWritten = await runProbe(probeModule());
const rewritten = await runProbe(rewriteLaneReads(probeModule()).bytes);
console.log(\"rosetta_check: probe as written: \" + show(asWritten) + (ok(asWritten) ? \": exact, this machine does not show the fault\" : \": WRONG, this machine has the fault\"));
console.log(\"rosetta_check: probe rewritten:  \" + show(rewritten) + (ok(rewritten) ? \": exact\" : \": WRONG\"));
process.exit(ok(rewritten) ? 0 : 1);
" || exit 1
node --test test/*.test.mjs
'
echo "rosetta_check: passed"
