#!/usr/bin/env bash
# Runs the jobs of .github/workflows/ci.yml that run on a pull request ("Rust
# native" and "wasm + npm package") on this machine, in a fresh clone of one
# commit, so uncommitted files and earlier build output cannot change the
# result. CI runs the native job on Linux and macOS; this runs it once, here.
# Keep the steps in step with ci.yml.
#
#   scripts/ci-local.sh                 # HEAD
#   scripts/ci-local.sh <commit-ish>    # a branch, tag or commit
#   scripts/ci-local.sh <number>        # the head of that pull request, fetched from origin
#   CI_LOCAL_GPU=1 scripts/ci-local.sh  # also the WebGPU parity job (manual in CI; needs a GPU),
#                                       # with the consumer test's bundle run in headless Chrome
#
# Tools, at the versions the tested commit pins. A different version stops the
# run; CI_LOCAL_ALLOW_VERSION_MISMATCH=1 continues with a warning.
#   - Rust from rust-toolchain.toml (rustup selects it), with rustfmt, clippy,
#     llvm-tools and the wasm32-unknown-unknown target, and cargo-llvm-cov at
#     the version ci.yml installs.
#   - wasm-bindgen-cli at the wasm-bindgen version in Cargo.lock.
#   - binaryen at the version ci.yml downloads. When wasm-opt on PATH is another
#     version, the release is downloaded once into ~/.cache/ot-wasm-ci-local and
#     checked against its SHA-256 (arm64 macOS and x86_64 Linux).
#   - uv, for the Python package (python/scripts/ci.sh pins maturin and pytest).
#   - Node 22 and 24: CI_LOCAL_NODE22 and CI_LOCAL_NODE24 name their bin
#     directories; otherwise the newest v22.* and v24.* under $NVM_DIR
#     (default ~/.nvm) are used (Node 24 runs the docs site and its tests).
#
# Prints one line per step and exits non-zero when a step fails. The logs stay
# in the directory printed at the start; the clone is deleted after a clean
# run unless CI_LOCAL_KEEP=1.
set -uo pipefail

die() { echo "ci-local: $*" >&2; exit 2; }
need() {
  if [ "${CI_LOCAL_ALLOW_VERSION_MISMATCH:-0}" = 1 ]; then echo "ci-local: warning: $*" >&2
  else die "$* (set CI_LOCAL_ALLOW_VERSION_MISMATCH=1 to run anyway)"; fi
}

ROOT=$(git rev-parse --show-toplevel 2>/dev/null) || die "run it inside the repository"
ARG=${1:-HEAD}
if [[ "$ARG" =~ ^[0-9]+$ ]]; then
  git -C "$ROOT" fetch --quiet origin "pull/$ARG/head" || die "cannot fetch pull request $ARG from origin"
  REV=$(git -C "$ROOT" rev-parse FETCH_HEAD)
else
  REV=$(git -C "$ROOT" rev-parse --verify --quiet "$ARG^{commit}") || die "unknown commit: $ARG"
fi

WORK=$(mktemp -d "${TMPDIR:-/tmp}/ot-wasm-ci-local.XXXXXX") || die "mktemp failed"
CLONE=$WORK/repo LOGS=$WORK/logs
mkdir -p "$LOGS"
git clone --quiet --no-checkout "$ROOT" "$CLONE" && git -C "$CLONE" checkout --quiet --detach "$REV" \
  || die "cannot clone $REV"
cd "$CLONE" || die "cannot enter $CLONE"

# Pinned versions, from the tested commit.
CI=.github/workflows/ci.yml
RUST_VERSION=$(sed -nE 's/^[[:space:]]*RUST_TOOLCHAIN:[[:space:]]*"?([^"[:space:]]+)"?.*/\1/p' "$CI" | head -1)
BINARYEN_VERSION=$(sed -nE 's/.*binaryen\/releases\/download\/version_([0-9]+)\/.*/\1/p' "$CI" | head -1)
BINARYEN_LINUX_SHA256=$(sed -nE 's/.*echo "([0-9a-f]{64})  binaryen\.tar\.gz".*/\1/p' "$CI" | head -1)
LLVM_COV_VERSION=$(sed -nE 's/.*cargo install cargo-llvm-cov --locked --version ([0-9.]+).*/\1/p' "$CI" | head -1)
BINDGEN_VERSION=$(grep -A1 '^name = "wasm-bindgen"$' Cargo.lock | sed -nE 's/^version = "([^"]+)"/\1/p' | head -1)
for v in RUST_VERSION BINARYEN_VERSION LLVM_COV_VERSION BINDGEN_VERSION; do
  [ -n "${!v}" ] || die "cannot read $v from $CI or Cargo.lock; update this script"
done

# Rust (rust-toolchain.toml selects the toolchain inside the clone).
[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
unset CARGO_TARGET_DIR RUSTUP_TOOLCHAIN
rustc --version 2>/dev/null | grep -q " $RUST_VERSION " \
  || need "Rust $RUST_VERSION is not installed (rustup toolchain install $RUST_VERSION --component rustfmt,clippy,llvm-tools --target wasm32-unknown-unknown)"
rustup target list --installed 2>/dev/null | grep -qx wasm32-unknown-unknown \
  || need "the Rust target wasm32-unknown-unknown is missing (rustup target add wasm32-unknown-unknown --toolchain $RUST_VERSION)"
rustup component list --installed 2>/dev/null | grep -q '^llvm-tools' \
  || need "llvm-tools is missing for coverage (rustup component add llvm-tools --toolchain $RUST_VERSION)"
cargo llvm-cov --version 2>/dev/null | grep -q " $LLVM_COV_VERSION\$" \
  || need "cargo-llvm-cov $LLVM_COV_VERSION is not installed (cargo install cargo-llvm-cov --locked --version $LLVM_COV_VERSION)"

# wasm-bindgen-cli.
wasm-bindgen --version 2>/dev/null | grep -q " $BINDGEN_VERSION\$" \
  || need "wasm-bindgen-cli $BINDGEN_VERSION is not installed (cargo install wasm-bindgen-cli --locked --version $BINDGEN_VERSION)"

# binaryen (wasm-opt), which sets the wasm size.
if ! wasm-opt --version 2>/dev/null | grep -qE "version $BINARYEN_VERSION([^0-9]|\$)"; then
  case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) PLATFORM=arm64-macos
      case "$BINARYEN_VERSION" in
        123) SHA256=74428be348c1a09863e7b642a1fa948cabf8ec9561052233d8288e941951725b ;;
        *) SHA256= ;;
      esac ;;
    Linux-x86_64) PLATFORM=x86_64-linux SHA256=$BINARYEN_LINUX_SHA256 ;;
    *) PLATFORM= SHA256= ;;
  esac
  [ -n "$SHA256" ] || die "put binaryen $BINARYEN_VERSION's wasm-opt on PATH (no pinned download for this platform)"
  CACHE=${XDG_CACHE_HOME:-$HOME/.cache}/ot-wasm-ci-local/binaryen-$BINARYEN_VERSION
  if [ ! -x "$CACHE/bin/wasm-opt" ]; then
    mkdir -p "$CACHE" || die "cannot create $CACHE"
    curl -fsSL -o "$CACHE.tar.gz" \
      "https://github.com/WebAssembly/binaryen/releases/download/version_$BINARYEN_VERSION/binaryen-version_$BINARYEN_VERSION-$PLATFORM.tar.gz" \
      || die "cannot download binaryen $BINARYEN_VERSION"
    echo "$SHA256  $CACHE.tar.gz" | shasum -a 256 -c - >/dev/null || { rm -f "$CACHE.tar.gz"; die "binaryen $BINARYEN_VERSION: SHA-256 mismatch"; }
    tar -xzf "$CACHE.tar.gz" -C "$CACHE" --strip-components 1 && rm -f "$CACHE.tar.gz" || die "cannot unpack binaryen"
  fi
  export PATH="$CACHE/bin:$PATH"
fi

# Node 22 and 24.
node_dir() {
  local var=CI_LOCAL_NODE$1 dir
  dir=${!var:-}
  if [ -z "$dir" ]; then
    dir=$(ls -d "${NVM_DIR:-$HOME/.nvm}"/versions/node/v"$1".*/bin 2>/dev/null | sort -V | tail -1)
  fi
  [ -n "$dir" ] && "$dir/node" --version 2>/dev/null | grep -q "^v$1\." || die "Node $1 not found; set CI_LOCAL_NODE$1 to its bin directory"
  echo "$dir"
}
NODE22=$(node_dir 22) || exit 2
command -v uv >/dev/null || die "uv is not installed (the Python package's step needs it)"
NODE24=$(node_dir 24) || exit 2
export CYPRESS_INSTALL_BINARY=0   # CI never runs Cypress; skip its binary download

fail=0
step() {
  local name=$1 t0 status; shift
  t0=$(date +%s)
  if "$@" < /dev/null > "$LOGS/$name.log" 2>&1; then status=ok; else status=FAILED; fail=1; fi
  echo "$name $status ($(( $(date +%s) - t0 ))s)"
}
on22() { env PATH="$NODE22:$PATH" "$@"; }
on24() { env PATH="$NODE24:$PATH" "$@"; }

echo "commit: $(git log --oneline -1)"
echo "logs:   $LOGS"
echo "rustc $(rustc --version | cut -d' ' -f2), $(wasm-bindgen --version), wasm-opt $(wasm-opt --version | sed -E 's/.*version ([0-9]+).*/\1/'), cargo-llvm-cov $LLVM_COV_VERSION, node $("$NODE22/node" --version) and $("$NODE24/node" --version)"

# Job "Rust native".
step fmt cargo fmt --all -- --check
step clippy cargo clippy --workspace --all-targets -- -D warnings
step test cargo test --workspace --release
step docs_rust on22 node scripts/docs_rust_examples.mjs
step doc env RUSTDOCFLAGS='-D warnings' cargo doc --no-deps --workspace
step coverage cargo llvm-cov --workspace --release --ignore-filename-regex 'ot-wasm/src/lib\.rs|musl-math/src/data\.rs|musl-math-oracle/' --fail-under-lines 95
# Job "wasm + npm package" (Node 22).
step build_wasm on22 scripts/build_wasm.sh
step wasm_web on22 cargo test -p ot-wasm --release --target wasm32-unknown-unknown --test web --test musl_math
step npm_ci on22 npm ci --prefix packages/ot-wasm --no-audit --no-fund
step build_ts on22 npm run build:ts --prefix packages/ot-wasm
step npm_test on22 npm test --prefix packages/ot-wasm
step consumer on22 npm run test:consumer --prefix packages/ot-wasm
step no_local_paths on22 node scripts/check_wasm_paths.mjs packages/ot-wasm/pkg packages/ot-wasm/dist
# The Python package (python/): oracle tests against the npm package just built, the
# wheel and the sdist installed in fresh environments for CPython 3.10 and 3.14 (uv).
step python on22 python/scripts/ci.sh
# The docs site, on its vendored package: unit tests of the live examples, the site's checks and
# build, integration tests against the package, and the Cypress suite against the build.
step docs_site_ci on24 bash -c 'cd docs-site && npm ci --no-audit --no-fund'
step docs_site_unit on24 bash -c 'cd docs-site && npm run test:unit'
step docs_site_check on24 bash -c 'cd docs-site && npm run check'
step docs_site_build on24 bash -c 'cd docs-site && npm run build'
step docs_site_integration on24 bash -c 'cd docs-site && npm run test:integration'
step docs_site_e2e on24 bash -c 'cd docs-site && npm run test:e2e'
# Job "WebGPU parity" (manual in CI).
if [ "${CI_LOCAL_GPU:-0}" = 1 ]; then
  step gpu on22 npm run test:gpu --prefix packages/ot-wasm
  step consumer_browser on22 npm run test:consumer --prefix packages/ot-wasm -- --browser
fi

echo "cargo: $(grep -h -E '^test result:' "$LOGS/test.log" | awk '{p += $4; f += $6} END {print p " passed, " f " failed"}'); line coverage: $(grep -E '^TOTAL' "$LOGS/coverage.log" | awk '{print $(NF-3)}')"
echo "npm: $(grep -h -E '^(# |ℹ )(tests|pass|fail) [0-9]+' "$LOGS/npm_test.log" | sed -E 's/^(# |ℹ )//' | tr '\n' ' ')"
echo "consumer: $(grep -h -E '^consumer: (run in Node|bundle with Vite|all checks passed|FAILED)' "$LOGS/consumer.log" | sed -E 's/^consumer: //' | tr '\n' ' ')"
echo "docs rust: $(grep -h -E '^docs Rust examples:' "$LOGS/docs_rust.log" | sed -E 's/^docs Rust examples: //')"
echo "python: $(grep -h -E '^[0-9]+ passed' "$LOGS/python.log" | tr '\n' ' ')"
echo "wasm: $(wc -c < packages/ot-wasm/pkg/ot_wasm_bg.wasm 2>/dev/null | tr -d ' ') bytes"
if [ "$fail" = 0 ] && [ "${CI_LOCAL_KEEP:-0}" != 1 ]; then cd / && rm -rf "$CLONE"; fi
if [ "$fail" = 0 ]; then echo "ci-local: all steps passed"; else echo "ci-local: FAILED; the clone is kept at $CLONE"; fi
exit "$fail"
