#!/usr/bin/env bash
# The Python package's gate (a step of scripts/ci-local.sh, after the npm build):
#   1. cargo fmt, clippy and the unit tests of python/, and the notices file up to date;
#   2. the oracle recording from the freshly built npm package (packages/ot-wasm/dist, pkg);
#   3. the wheel and the sdist, built with maturin;
#   4. for CPython 3.10 and 3.14, a fresh virtual environment with the wheel, then
#      another with the sdist (built there from source), each with an import, a
#      smoke test and the full test suite run against the installed package.
# Needs uv, cargo, and node (on PATH) for the recording. The reference tests
# (POT, GUDHI) run only when OT_REFERENCE_PYTHON is set.
set -euo pipefail
PY=$(cd "$(dirname "$0")/.." && pwd)
MATURIN=maturin@1.16.0
VERSION=$(sed -nE 's/^version = "([^"]+)"$/\1/p' "$PY/pyproject.toml" | head -1)
[ -n "$VERSION" ] || { echo "cannot read the version from pyproject.toml" >&2; exit 1; }
PYTEST=pytest==9.2.0
PYTHONS=${CI_PYTHON_VERSIONS:-"3.10 3.14"}
WORK=$(mktemp -d "${TMPDIR:-/tmp}/topolab-ot-python.XXXXXX")
trap 'rm -rf "$WORK"' EXIT
# maturin refuses to run with both set; uv venvs are what it should see
unset CONDA_PREFIX VIRTUAL_ENV

echo "== lint"
(cd "$PY" && cargo fmt --check && cargo clippy --locked --all-targets -- -D warnings)
# the crate's own unit tests link libpython: run them against a uv-managed interpreter
TEST_PYTHON=$(uv python find "${PYTHONS##* }")
TEST_LIBDIR=$("$TEST_PYTHON" -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))")
(cd "$PY" && PYO3_PYTHON="$TEST_PYTHON" DYLD_LIBRARY_PATH="$TEST_LIBDIR" LD_LIBRARY_PATH="$TEST_LIBDIR" cargo test --locked -q)
python3 "$PY/scripts/notices.py" --check

echo "== oracle recording"
export OT_PY_ORACLE="$WORK/cases.json"
node "$PY/tests/oracle/record.mjs" "$OT_PY_ORACLE"

echo "== build"
(cd "$PY" && uvx "$MATURIN" build --release --locked -o "$WORK/dist" && uvx "$MATURIN" sdist -o "$WORK/dist")
WHEEL=$(ls "$WORK"/dist/*.whl)
SDIST=$(ls "$WORK"/dist/*.tar.gz)
echo "wheel: $(basename "$WHEEL") ($(wc -c < "$WHEEL" | tr -d ' ') bytes)"
# the wheel ships the package, its stubs, the README (METADATA) and the licence files, nothing else
unzip -Z1 "$WHEEL" | sort > "$WORK/wheel.txt"
ALLOWED="^topolab_ot/(__init__\\.pyi?|_native\\.pyi|_native\\.abi3\\.(so|pyd)|py\\.typed)\$|^topolab_ot-${VERSION//./\\.}\\.dist-info/(METADATA|WHEEL|RECORD|licenses/(LICENSE|THIRD_PARTY_LICENSES\\.md))\$"
if grep -vE "$ALLOWED" "$WORK/wheel.txt"; then
  echo "unexpected files in the wheel" >&2; exit 1
fi
if tar tzf "$SDIST" | grep -E '/tests/|/scripts/|\.json$|/benches/'; then
  echo "unexpected files in the sdist" >&2; exit 1
fi

run_suite() { # run_suite VENV LABEL
  local venv=$1 label=$2
  (cd "$WORK" && "$venv/bin/python" -I -c "
import topolab_ot as ot, numpy as np, sys
assert 'site-packages' in ot.__file__, ot.__file__
r = ot.emd(np.full(2, .5), np.full(2, .5), [[0., 1.], [1., 0.]])
assert r.cost == 0 and ot.emd_verify(np.full(2, .5), np.full(2, .5), [[0., 1.], [1., 0.]], r).ok
print('$label: import and smoke test passed,', sys.version.split()[0], ot.__file__)
")
  # from outside the source tree, so that the installed package is the one imported
  (cd "$WORK" && "$venv/bin/python" -m pytest -q -p no:cacheprovider --rootdir "$PY" "$PY/tests")
}

for v in $PYTHONS; do
  echo "== CPython $v, wheel"
  uv venv -q -p "$v" "$WORK/wheel-$v"
  uv pip install -q -p "$WORK/wheel-$v/bin/python" "$WHEEL" "$PYTEST"
  run_suite "$WORK/wheel-$v" "wheel $v"
  echo "== CPython $v, sdist"
  uv venv -q -p "$v" "$WORK/sdist-$v"
  uv pip install -q --no-cache -p "$WORK/sdist-$v/bin/python" "$SDIST" "$PYTEST"
  run_suite "$WORK/sdist-$v" "sdist $v"
done
echo "python: all checks passed"
