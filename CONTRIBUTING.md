# Contributing

ot-wasm is maintained by a small team. Issues and pull requests are welcome;
they are reviewed as time allows. Contributions are accepted under the
repository's MIT licence. Security problems: see `SECURITY.md`.

## Running the checks

CI (`.github/workflows/ci.yml`) runs the following; run them before opening a
pull request. Rust is pinned in `rust-toolchain.toml`, `wasm-bindgen-cli` must
match the `wasm-bindgen` version in `Cargo.lock`, and `wasm-opt` (binaryen 123
in CI) is needed for the size budget; its `wasm-dis` cross-checks the build's
rewrite of the f64x2 lane reads. On an Apple-silicon Mac with Docker,
`npm run test:rosetta --prefix packages/ot-wasm` runs the suite under Rosetta
for Linux (on demand, not in CI). `scripts/f64_lane_reads.mjs` is a copy of
@topolab/tda-wasm's: change it there and copy it with
`node scripts/sync-f64-lane-reads.mjs --from <tda-wasm checkout>`.

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
RUSTDOCFLAGS='-D warnings' cargo doc --no-deps --workspace
cargo llvm-cov --workspace --release --ignore-filename-regex 'ot-wasm/src/lib\.rs' --fail-under-lines 100

scripts/build_wasm.sh            # → packages/ot-wasm/pkg/, fails if a local path ends up in the wasm
cargo test -p ot-wasm --release --target wasm32-unknown-unknown --test web
cd packages/ot-wasm && npm ci && npm run build:ts && npm test
node ../../scripts/check_wasm_paths.mjs pkg dist
npm run test:gpu                 # WebGPU parity in headless Chrome; needs a GPU (macOS: Metal)
```

The wasm must stay within 262,144 bytes (`packages/ot-wasm/pkg/ot_wasm_bg.wasm`).

`scripts/ci-local.sh` runs the pull-request jobs above in a fresh clone of one
commit (`scripts/ci-local.sh <commit>`, or `scripts/ci-local.sh <number>` for a
pull request's head), with the tool versions the repository pins;
`CI_LOCAL_GPU=1` adds the WebGPU job. Its header lists the tools.
`property.proptest-regressions` is not updated by pull requests.

## Public API

Each entry point of `@topolab/ot-wasm` exports exactly what the README's API
section lists, and `packages/ot-wasm/test/exports.test.mjs` fails otherwise
(its run-time exports, its declared types and the README's tables). Results
are plain data (`test/plain_data.test.mjs`); a bad argument throws a
`TypeError` or `RangeError` naming the parameter. A change to a name records
the old and the new call in the CHANGELOG.

## Oracles and parity

- Every solver is tested against an oracle that does not share its code:
  committed fixtures from POT, SciPy, GUDHI, Hera and networkx
  (`test/fixtures/*.json`), closed forms, brute force, and the LP-duality
  certificate of `emd`. A change that moves a result past its documented
  tolerance (`docs/NUMERICAL_CONTRACTS.md`) needs a reason in the pull request,
  not a looser tolerance.
- Fixtures are regenerated only on purpose, with `scripts/gen_fixtures.py`,
  `scripts/gen_exact_fixtures.py` or `scripts/generate_experimental_oracles.py`
  (versions in `scripts/requirements-oracles.txt`); the pull request says why.
  `python scripts/check_python_oracles.py` checks the package against freshly
  generated references without touching the fixtures.
- The WebGPU kernels are checked against the f64 CPU solvers
  (`npm run test:gpu`); a change to `packages/ot-wasm/gpu/` reports that run.
- New code cites the paper it implements in its module header. Code that
  follows another project's source names the project, file and functions in
  its header and adds the notice to `THIRD_PARTY_LICENSES.md` (ADR-003 in
  `docs/DECISIONS.md`). Code under copyleft licences (GPL, LGPL) is not
  accepted.

## Questions a review asks

- Which equation in the cited paper does this loop implement, and which test
  would fail if a sign were wrong?
- What is the oracle for this behaviour, and why is the tolerance what it is?
- What is the largest argument to `exp` here, and in which precision?
- Does this change the public API, the wasm size or an ADR, and where is that
  recorded?
- Where did this code come from, and does the header say so?
