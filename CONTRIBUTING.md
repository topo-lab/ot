# Contributing

topolab OT is maintained by a small team. Issues and pull requests are welcome;
they are reviewed as time allows. Contributions are accepted under the
repository's MIT licence. Security problems: see `SECURITY.md`.

Everyone taking part is expected to follow the
[Code of Conduct](CODE_OF_CONDUCT.md).

## Running the checks

CI (`.github/workflows/ci.yml`) runs the following; run them before opening a
pull request. Rust is pinned in `rust-toolchain.toml`, `wasm-bindgen-cli` must
match the `wasm-bindgen` version in `Cargo.lock`, and `wasm-opt` (binaryen 123
in CI) optimises the build; its `wasm-dis` cross-checks the build's rewrite of
the f64x2 lane reads. On an Apple-silicon Mac with Docker,
`npm run test:rosetta --prefix packages/ot-wasm` runs the suite under Rosetta
for Linux (on demand, not in CI). `scripts/f64_lane_reads.mjs`,
`crates/musl-math` and `crates/memory-phase` are copies of @topolab/tda's:
change them there and copy them with `node scripts/sync-f64-lane-reads.mjs`,
`sync-musl-math.mjs` or `sync-memory-phase.mjs --from <tda checkout>`.

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
RUSTDOCFLAGS='-D warnings' cargo doc --no-deps --workspace
cargo llvm-cov --workspace --release --ignore-filename-regex 'ot-wasm/src/lib\.rs|musl-math/src/data\.rs|musl-math-oracle/' --fail-under-lines 95

scripts/build_wasm.sh            # → packages/ot-wasm/pkg/, fails if a local path ends up in the wasm
cargo test -p ot-wasm --release --target wasm32-unknown-unknown --test web
cd packages/ot-wasm && npm ci && npm run build:ts && npm test
node ../../scripts/check_wasm_paths.mjs pkg dist
npm run test:gpu                 # WebGPU parity in headless Chrome; needs a GPU (macOS: Metal)
```

`scripts/ci-local.sh` runs the pull-request jobs above in a fresh clone of one
commit (`scripts/ci-local.sh <commit>`, or `scripts/ci-local.sh <number>` for a
pull request's head), with the tool versions the repository pins;
`CI_LOCAL_GPU=1` adds the WebGPU job. Its header lists the tools.
`property.proptest-regressions` is not updated by pull requests.

## Tests and oracles

What each suite covers (counts change with every commit, so they are not listed;
`cargo test --workspace --release` and `npm test --prefix packages/ot-wasm` print
them):

| Suite | Oracle |
|---|---|
| Rust unit tests (`ot-core`) | closed forms, hand-solved instances, LP optimality certificate (failing closed on non-finite input), pivot-by-pivot tree invariants (also for the diagonal-start simplex), vectorised `exp` within 2 ulp of libm, tiled matrix product bit-identical to the naive loop, kernel fallbacks, the ε-schedule cap |
| Rust oracle tests | POT 0.9.6 (`sinkhorn_log`, `emd`, `wasserstein_1d`, `sliced`, `unbalanced`, `barycenter`, `entropic_gromov`), SciPy (`cdist` for every metric, `linear_sum_assignment`, HiGHS LP), exact integer min-cost flow (networkx, for tiny cost scales and separated clusters), 1-D Gaussian closed form, GUDHI 3.12 and Hera (persistence diagrams; also scaled by 10^±60, and with a shifted copy 10^3 or 10^6 away whose share is solved on its own), brute force |
| Rust property tests (proptest) | unit directions that depend on the seed modulo 2³² and not on how they are requested, a certificate that holds for optima and catches tampering, duality certificate, transpose symmetry, scale invariance of `emd` (k = 10^-150 … 10^150), marginal feasibility, `OT_ε ≥ EMD`, `S_ε ≥ 0`, 1-D = simplex, mass bounds, diagram distances = brute force with metric axioms |
| Rust validation, audit and transport regression tests | every error path of every public function; non-finite controls, unbounded ε schedules and derived overflow; barycenter and Gromov–Wasserstein stopping tests, initial plans and starts that differ; small residual masses on the line; certificates of unequal masses |
| TypeScript contract (`ot-core`, native) | `randomDirections` (468 cases: SHA-256 of every output and its first and last rows, bit for bit) and `emdVerify` (187 cases: verdicts and messages word for word) as an earlier TypeScript implementation returned them; fdlibm's `log` against V8's `Math.log` (x86-64) on 2,866 arguments and JavaScript's spelling of numbers on 2,704 |
| Binding logic tests (`ot-wasm::api`, native) | every export and error path, the packed layouts, the TypeScript parameter names in error messages and which errors are `RangeError`s |
| wasm-bindgen wrapper tests (real wasm in Node) | every `#[wasm_bindgen]` export, JS `RangeError` and `Error` mapping, the assignment kernels |
| Node package tests | the `randomDirections` and `emdVerify` fixtures again through the TypeScript API (216 `emdVerify` cases with the TypeScript plumbing of arrays, typed arrays and argument errors), and differentials against the old TypeScript code (2,000 `randomDirections` calls, 20,000 `emdVerify` results); all 105 fixture cases again through the compiled wasm and the TypeScript API (SciPy `cdist` for every metric included, POT's default exponents of `wasserstein1d` and `slicedWasserstein`); the experimental POT corpus; each entry point's exports pinned against this README; `load`, `unload` and `isLoaded`; results that survive `postMessage` whole; `TypeError` and `RangeError` naming the parameter; integer controls, fail-closed `emdVerify`, convergence diagnostics, budget exhaustion, GPU host preflight, `dispose` and `using`, JavaScript's spelling of numbers in wasm errors |
| Experimental POT corpus (`test/fixtures/experimental.json`) | 2 unresolved debiased references kept; full GW plans, independently summed quadratic objectives, three shared initial plans |
| WebGPU parity (headless Chrome) | f64 CPU solver: balanced, unbalanced, d = 1…4, ω = 1.5, no ε-scaling, zero weights, budget exhaustion, error paths; f64 product: `GpuMatmul` on both paths (wasm, GPU) with padded shapes and non-f32 inputs, chains, resident matrices, error paths, `dispose` and the `using` key; invalid controls, input f32 cannot hold and unequal balanced masses fail before any buffer is allocated, and no solve leaves a buffer behind |

Line coverage of the Rust workspace must stay at or above 95% (`cargo llvm-cov`,
command above), excluding the `#[wasm_bindgen]` wrappers in `crates/ot-wasm/src/lib.rs`, which
cannot run natively and are executed as wasm in Node by the wrapper tests. The
gate is run locally with `scripts/ci-local.sh` while hosted CI is off, and hosted
CI enforces it once it is re-enabled. The examples of the TypeScript manual
(`packages/ot-wasm/README.md`) are run by
`packages/ot-wasm/test/readme_examples.test.mjs`; the repository's `README.md`
holds only examples that are run elsewhere (`test/repository_readme.test.mjs`).

Two findings from the oracle work are recorded in the code rather than hidden by
loose tolerances: POT's classical `method='sinkhorn'` does not reach the
`sinkhorn_log` fixed point on zero-mass atoms, and some POT `barycenter_debiased`
references fail convergence or doubled-budget drift checks. Those unresolved
cases are kept alongside the 15 accepted small-support references;
`debiased` remains experimental (`crates/ot-core/src/barycenter.rs`).

## Public API

Each entry point of `@topolab/ot` exports exactly what the manual's API
section lists, and `packages/ot-wasm/test/exports.test.mjs` fails otherwise
(its run-time exports, its declared types and the manual's tables). Results
are plain data (`test/plain_data.test.mjs`); a bad argument throws a
`TypeError` or `RangeError` naming the parameter. A change to a name records
the old and the new call in CHANGELOG.md.

Add an entry under `[Unreleased]` in CHANGELOG.md for every user-visible
change.

The documentation at https://topolab.ai/ot/docs/ is built from a separate
repository. Include any corresponding documentation changes in the library
issue or pull request so the site can pick them up with the next release.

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
  its header and adds the notice to `THIRD_PARTY_LICENSES.md`. Code under copyleft licences (GPL, LGPL) is not
  accepted.

## Questions a review asks

- Which equation in the cited paper does this loop implement, and which test
  would fail if a sign were wrong?
- What is the oracle for this behaviour, and why is the tolerance what it is?
- What is the largest argument to `exp` here, and in which precision?
- Does this change the public API or the wasm size, and where is that
  recorded?
- Where did this code come from, and does the header say so?
