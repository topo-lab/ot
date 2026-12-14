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
#   - Node 22: CI_LOCAL_NODE22 names its bin directory; otherwise the newest
#     v22.* under $NVM_DIR (default ~/.nvm) is used.
#
# CI_LOCAL_ALL_TESTS=1 also runs the two opt-in Rust tests and the two
# Node tests that require specific runtimes. Supply OT_P5_A and OT_P5_B
# (absolute paths to the two P5 f64le clouds), Node 24 (CI_LOCAL_NODE24
# or nvm), and on non-x64 machines CI_LOCAL_NODE22_X64 (the executable).
#
# CI_LOCAL_BROWSER_MAX_LOAD waits for the one-minute load average to fall
# below this value before starting either browser job.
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

# Node 22.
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
export CYPRESS_INSTALL_BINARY=0   # CI never runs Cypress; skip its binary download

rust_args=()
if [ "${CI_LOCAL_ALL_TESTS:-0}" = 1 ]; then
  [ -r "${OT_P5_A:-}" ] && [ -r "${OT_P5_B:-}" ] || die "set OT_P5_A and OT_P5_B to the P5 inputs"
  rust_args=(-- --include-ignored)
  NODE24=$(node_dir 24) || exit 2
  export OT_NODE24="$NODE24/node"
  export OT_NODE_X64="${CI_LOCAL_NODE22_X64:-$NODE22/node}"
  "$OT_NODE_X64" -e 'process.exit(process.arch === "x64" && process.versions.node.startsWith("22.") ? 0 : 1)' \
    || die "set CI_LOCAL_NODE22_X64 to an x64 Node 22 executable"
  echo "extra runtimes: $("$OT_NODE24" --version), $("$OT_NODE_X64" --version) x64"
fi

fail=0
step() {
  local name=$1 t0 status; shift
  t0=$(date +%s)
  if "$@" < /dev/null > "$LOGS/$name.log" 2>&1; then status=ok; else status=FAILED; fail=1; fi
  echo "$name $status ($(( $(date +%s) - t0 ))s)"
}
on22() { env PATH="$NODE22:$PATH" "$@"; }

echo "commit: $(git log --oneline -1)"
echo "logs:   $LOGS"
echo "rustc $(rustc --version | cut -d' ' -f2), $(wasm-bindgen --version), wasm-opt $(wasm-opt --version | sed -E 's/.*version ([0-9]+).*/\1/'), cargo-llvm-cov $LLVM_COV_VERSION, node $("$NODE22/node" --version)"

# Run a crate-local test without editing the files pinned by UPSTREAM.json.
# The copied source stays a byte-for-byte prefix, so its coverage coordinates
# match the workspace report. Keep this separate profile beside the step log.
test_musl_sign() (
  set -e
  local dir="$WORK/musl-math/src"
  mkdir -p "$dir"
  cp crates/musl-math/src/*.rs "$dir/"
  cat test/musl_divzero.rs >> "$dir/lib.rs"
  rustc --edition=2021 --test -C opt-level=3 -C instrument-coverage "$dir/lib.rs" -o "$WORK/math-test"
  LLVM_PROFILE_FILE="$LOGS/math.profraw" "$WORK/math-test"
)

# Job "Rust native".
step fmt cargo fmt --all -- --check
step clippy cargo clippy --workspace --all-targets -- -D warnings
step test cargo test --workspace --release ${rust_args[@]+"${rust_args[@]}"}
step musl_sign test_musl_sign
step readme_rust on22 node scripts/readme_rust_examples.mjs
step doc env RUSTDOCFLAGS='-D warnings' cargo doc --no-deps --workspace
step coverage cargo llvm-cov --workspace --release --ignore-filename-regex 'ot-wasm/src/lib\.rs|musl-math/src/data\.rs|musl-math-oracle/' --fail-under-lines 95 ${rust_args[@]+"${rust_args[@]}"}
# Job "wasm + npm package" (Node 22).
step build_wasm on22 scripts/build_wasm.sh
step wasm_web on22 cargo test -p ot-wasm --release --target wasm32-unknown-unknown --test web --test musl_math
step npm_ci on22 npm ci --prefix packages/ot-wasm --no-audit --no-fund
step build_ts on22 npm run build:ts --prefix packages/ot-wasm
step npm_test on22 npm test --prefix packages/ot-wasm
if [ "${CI_LOCAL_ALL_TESTS:-0}" = 1 ]; then
  if grep -Eq '[1-9][0-9]* ignored;' "$LOGS/test.log" "$LOGS/coverage.log" ||
     grep -Eq '^(# |ℹ )(skipped|todo|cancelled) [1-9]' "$LOGS/npm_test.log"; then
    echo "ci-local: expected all Rust and Node tests to run" >&2
    fail=1
  fi
fi
step consumer on22 npm run test:consumer --prefix packages/ot-wasm
step no_local_paths on22 node scripts/check_wasm_paths.mjs packages/ot-wasm/pkg packages/ot-wasm/dist
# The Python package (python/): oracle tests against the npm package just built, the
# wheel and the sdist installed in fresh environments for CPython 3.10 and 3.14 (uv).
step python on22 python/scripts/ci.sh
wait_for_browser() {
  [ -n "${CI_LOCAL_BROWSER_MAX_LOAD:-}" ] || return 0
  on22 node -e '
    const max = Number(process.env.CI_LOCAL_BROWSER_MAX_LOAD);
    if (!(max > 0 && Number.isFinite(max))) throw Error("invalid CI_LOCAL_BROWSER_MAX_LOAD");
    function check() {
      const load = require("node:os").loadavg()[0];
      console.log("browser load:", load);
      if (load >= max) setTimeout(check, 10000);
    }
    check();
  ' || die "cannot check the load before running browser tests"
}

# Job "WebGPU parity" (manual in CI).
if [ "${CI_LOCAL_GPU:-0}" = 1 ]; then
  wait_for_browser
  step gpu on22 npm run test:gpu --prefix packages/ot-wasm
  wait_for_browser
  step consumer_browser on22 npm run test:consumer --prefix packages/ot-wasm -- --browser
fi

echo "cargo: $(grep -h -E '^test result:' "$LOGS/test.log" | awk '{p += $4; f += $6} END {print p " passed, " f " failed"}'); line coverage: $(grep -E '^TOTAL' "$LOGS/coverage.log" | awk '{print $(NF-3)}')"
echo "npm: $(grep -h -E '^(# |ℹ )(tests|pass|fail) [0-9]+' "$LOGS/npm_test.log" | sed -E 's/^(# |ℹ )//' | tr '\n' ' ')"
echo "consumer: $(grep -h -E '^consumer: (run in Node|bundle with Vite|all checks passed|FAILED)' "$LOGS/consumer.log" | sed -E 's/^consumer: //' | tr '\n' ' ')"
echo "readme rust: $(grep -h -E '^README Rust examples:' "$LOGS/readme_rust.log" | sed -E 's/^README Rust examples: //')"
echo "python: $(grep -h -E '^[0-9]+ passed' "$LOGS/python.log" | tr '\n' ' ')"
echo "wasm: $(wc -c < packages/ot-wasm/pkg/ot_wasm_bg.wasm 2>/dev/null | tr -d ' ') bytes"
if [ "$fail" = 0 ] && [ "${CI_LOCAL_KEEP:-0}" != 1 ]; then cd / && rm -rf "$CLONE"; fi
if [ "$fail" = 0 ]; then echo "ci-local: all steps passed"; else echo "ci-local: FAILED; the clone is kept at $CLONE"; fi
exit "$fail"
