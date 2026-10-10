# ot-wasm

Optimal transport in the browser. A Rust core compiled to WebAssembly, with a
WebGPU kernel for large entropic problems. MIT. Not yet published to npm.

> Provenance: the solvers are written from the papers cited in their modules
> (`docs/REFERENCES.md`), except the pivot of the network simplex in
> `ot-core::emd` (block search, leaving arc, flow, tree and potential updates),
> which is derived from LEMON 1.3.1's `NetworkSimplex` under the Boost Software
> License 1.0; the notice is in `THIRD_PARTY_LICENSES.md`. POT, SciPy, GUDHI,
> Hera and networkx provide the test oracles and are not shipped. See
> `docs/DECISIONS.md` (ADR-003).

## What is implemented

| Solver | Where | Status | Oracle |
|---|---|---|---|
| Pairwise costs (sq-Euclidean, Euclidean, Minkowski-p) | `ot-core::cost` | stable | SciPy `cdist`; hand-computed |
| Entropic OT: stabilised kernel scaling with absorption (Schmitzer 2019) and safeguarded over-relaxation (Thibault et al. 2021) by default, log-domain fallback, ε-scaling for large cost spread / ε, dense method, Sinkhorn divergence `S_ε` | `ot-core::sinkhorn` | stable | POT `sinkhorn(method='sinkhorn_log')`, `sinkhorn2`; closed forms |
| Exact OT (transportation LP) by network simplex; square problems with equal masses (n ≤ 512) first as assignments (Jonker–Volgenant shortest augmenting paths), returned with an exact optimality certificate | `ot-core::emd` | stable | POT `emd`; LP-duality certificate on random instances; brute force and exact integer optima |
| 1-D closed form (`W_p^p`) and sliced Wasserstein | `ot-core::one_d` | stable | POT `wasserstein_1d`, `sliced_wasserstein_distance`; exact EMD on 1-D inputs |
| KL-unbalanced Sinkhorn (same stabilised kernel, over-relaxed) | `ot-core::unbalanced` | stable | POT `sinkhorn_unbalanced` |
| Fixed-support entropic barycenters (IBP on stabilised kernels, over-relaxed); debiased variant (Janati et al. 2020, log domain) | `ot-core::barycenter` | stable (plain IBP) / **experimental** (`debiased=true`) | POT `bregman.barycenter` for plain IBP; log-domain IBP; symmetry tests; debiased: 15 accepted small-support POT references, unresolved cases kept, not under the 1e-7 POT claim |
| Entropic Gromov–Wasserstein (f32 gradient products for the early outer steps, f64 to the tolerance) | `ot-core::gromov` | experimental | POT `entropic_gromov_wasserstein` (same init); 12 full plans with three shared initial plans; all-f64 run |
| Persistence-diagram distances: exact `W_q` (`L_p` ground metric, `q ≥ 1`) and exact bottleneck, essential points matched by kind | `ot-core::persistence` | stable | GUDHI `wasserstein_distance` (POT exact) and `bottleneck_distance(e=0)`, Hera bottleneck (δ=0), brute force over partial matchings; metric axioms (proptest) |
| **WebGPU** log-domain Sinkhorn, on-the-fly cost, O(n+m) memory, unbalanced + over-relaxation knobs | `packages/ot-wasm/gpu` | stable (d ≤ 4, f32) | f64 CPU solver, `benchmarks/gpu_parity_*.md` |
| **WebGPU** tiled matrix product `GpuMatmul` (GW gradient building block): small products in wasm, matrices can stay on the GPU; imported from `ot-wasm/experimental`, not the root | `packages/ot-wasm/gpu/matmul.ts`, `ot-core::linalg` | experimental (f32) | f64 product, ≤ 1e-6 relative to the largest entry, on both paths |

CPU solvers other than Gromov match POT to 1e-7 or better on the committed
fixtures (`cargo test --release`); the persistence-diagram distances match
GUDHI to 1e-12 relative (`W_q`) and GUDHI and Hera to 4 ulp (bottleneck). Entropic Gromov–Wasserstein is experimental
and non-convex: the oracle gate is ~1e-4 relative on `gw_dist` with a shared
init (`gromov_matches_pot_loosely`), not 1e-7. Debiased barycenters
(`debiased=true`) are experimental and are not under the 1e-7 POT claim. On
the parity scenarios the GPU kernel's transport costs are within 1e-5 relative
of the f64 solver; the parity gate allows 2e-3. See
[numerical contracts](docs/NUMERICAL_CONTRACTS.md) for what each result
certifies, residuals, initialization, experimental scope and fresh-reference
commands.

## Tests and oracles

| Suite | Count | Oracle |
|---|---|---|
| Rust unit tests (`ot-core`) | 73 | closed forms, hand-solved instances, LP-duality certificate (failing closed on non-finite input), pivot-by-pivot tree invariants (also for the diagonal-start simplex), vectorised `exp` within 2 ulp of libm, tiled matrix product bit-identical to the naive loop, kernel fallbacks, the ε-schedule cap |
| Rust oracle tests | 23 functions, 81 fixture cases | POT 0.9.6 (`sinkhorn_log`, `emd`, `wasserstein_1d`, `sliced`, `unbalanced`, `barycenter`, `entropic_gromov`), SciPy (`linear_sum_assignment`, HiGHS LP), exact integer min-cost flow (networkx, for tiny cost scales and separated clusters), 1-D Gaussian closed form, GUDHI 3.12 and Hera (persistence diagrams; also scaled by 10^±60, and with a shifted copy 10^3 or 10^6 away whose share is solved on its own), brute force |
| Rust property tests (proptest) | 7 properties × 300–400 cases | duality certificate, transpose symmetry, scale invariance of `emd` (k = 10^-150 … 10^150), marginal feasibility, `OT_ε ≥ EMD`, `S_ε ≥ 0`, 1-D = simplex, mass bounds, diagram distances = brute force with metric axioms |
| Rust validation, audit and transport regression tests | 25 | every error path of every public function; non-finite controls, unbounded ε schedules and derived overflow; barycenter and GW stopping certificates, initial plans and starts that differ; small residual masses on the line; certificates of unequal masses |
| Binding logic tests (`ot-wasm::api`, native) | 9 | every export and error path, the packed layouts of the plain and detailed exports |
| wasm-bindgen wrapper tests (real wasm in Node) | 4 | every `#[wasm_bindgen]` export, JS `Error` mapping, the assignment kernels |
| Node package tests | 78 | all 105 fixture cases again through the compiled wasm and the TypeScript API (SciPy `cdist` for every metric included); the experimental POT corpus; integer controls, fail-closed `emdVerify`, `initOt` after a failed load, convergence diagnostics, budget exhaustion, GPU host preflight, JavaScript's spelling of numbers in wasm errors |
| Experimental POT corpus (`test/fixtures/experimental.json`) | 15 accepted debiased barycenters, 12 GW plans | 2 unresolved debiased references kept; full GW plans, independently summed quadratic objectives, three shared initial plans |
| WebGPU parity (headless Chrome) | 19 checks, 17 safety assertions | f64 CPU solver: balanced, unbalanced, d = 1…4, ω = 1.5, no ε-scaling, zero weights, budget exhaustion, error paths; f64 product: `GpuMatmul` on both paths (wasm, GPU) with padded shapes and non-f32 inputs, chains, resident matrices, error paths; invalid controls, input f32 cannot hold and unequal balanced masses fail before any buffer is allocated, and no solve leaves a buffer behind |

Line coverage of the Rust workspace is **100%** (`cargo llvm-cov`, CI-gated), excluding
the `#[wasm_bindgen]` wrappers in `crates/ot-wasm/src/lib.rs`, which cannot run
natively and are instead executed as wasm in Node by the wrapper tests.

Two findings from the oracle work are recorded in the code rather than hidden by
loose tolerances: POT's classical `method='sinkhorn'` does not reach the
`sinkhorn_log` fixed point on zero-mass atoms, and some POT `barycenter_debiased`
references fail convergence or doubled-budget drift checks. Those unresolved
cases are kept alongside the 15 accepted small-support references;
`debiased` remains experimental (`crates/ot-core/src/barycenter.rs`).

## Numbers (2026-10-05, Apple M2 Ultra, one core)

Same inputs and parameters on both sides; ot-wasm runs as wasm in Node 24 (the
GPU rows in headless Chrome), the Python libraries natively with
single-threaded BLAS. Iterative solvers are compared at matched accuracy: each
side's stopping parameter is calibrated to the same float64 target (L¹
marginal error ≤ 1e-6 for Sinkhorn). Minimum over five alternating rounds.
Every export, every counterpart, the accuracies and the protocol are in
`benchmarks/python_comparison/RESULTS.md`; ot-wasm is faster in 89 of the 92
pairings there, and the three others are `GpuMatmul` against Apple's MPS
through torch.

Every function is also measured at 6–8 sizes from n = 8, where the fixed
cost of a call dominates, to the sizes below or beyond
(`benchmarks/python_comparison/SWEEP.md`, medians of three alternating
rounds after a 50 ms warm-up; the `emd` and `GpuMatmul` rows re-measured
on f3cb552 on 2026-10-06, in five rounds): ot-wasm is faster at 252 of the
271 (function, counterpart, size) points. Exact EMD is faster than SciPy's
`linear_sum_assignment` at every size, 1.85× at n = 8 and 1.47× at n = 32
(0.47 against 0.87 µs, 4.6 against 6.7 µs), while it returns the plan, its
duals and an exact certificate of optimality where SciPy returns the
permutation. The 19 slower points are all `GpuMatmul`: its wasm path is
slower than NumPy's f64 product at n = 8 and 32 and ties it at 128 (0.82×,
0.91× and 0.99×; wasm SIMD has no fused multiply-add, so f32 runs at
OpenBLAS's f64 rate, and the call costs a little more), and on the GPU it
is slower than torch on MPS with host arrays from n = 1024 (0.44–0.65×:
Chrome copies every transfer between processes) and with device tensors
(resident matrices: 0.48–0.89× at every size; host-array calls:
0.20–0.56× from n = 256), where Apple's kernel uses simdgroup matrix
instructions that portable WGSL cannot reach
(`benchmarks/gpu_matmul_2026-10-06.md`).

| Problem | Python (native) | ot-wasm (wasm) |
|---|---|---|
| Sinkhorn n = m = 1024, ε = 0.01 / 0.05 | POT `ot.sinkhorn` (Sinkhorn–Knopp) 105 / 25 ms, stabilized 186 / 51 ms | 21 / 15 ms |
| Sinkhorn n = m = 2048, ε = 0.01 / 0.05 | POT Sinkhorn–Knopp 389 / 104 ms, stabilized 727 / 217 ms | 99 / 59 ms |
| Unbalanced Sinkhorn n = 1024 / 2048, ε = 0.05, ρ = 1 | POT `sinkhorn_unbalanced` 54 / 221 ms | 23 / 102 ms |
| Barycenter n = 256 / 512, k = 4, ε = 0.002 | POT `bregman.barycenter` 8.3 / 27 ms | 5.0 / 15 ms |
| Exact EMD n = 1024 / 2048 | POT 51 / 277 ms, SciPy LSA 42 / 228 ms | 22 / 96 ms |
| Sliced, n = 2048, 500 directions | POT 495 ms | 47 ms |
| Entropic GW n = 128 / 256 | POT 132 / 650 ms | 63 / 583 ms |
| Diagram W₂ (L∞), 1000 points | GUDHI+POT 89 ms (exact), Hera 303 ms (δ = 0.01) | 17 ms (exact) |
| Diagram bottleneck, 1000 points | GUDHI 55 ms, GUDHI e=0 106 ms, Hera exact 110 ms | 4.3 ms (exact) |
| WebGPU Sinkhorn n = 2048 / 8192 (f32, L¹ marginal error ≤ 1e-4) | POT on torch MPS (f32, the faster of `sinkhorn_log` and `sinkhorn_stabilized`) 195 / 575 ms | 8 / 104 ms |

## Layout

See `docs/ARCHITECTURE.md`. Short version: `crates/ot-core` (pure Rust,
no deps) → `crates/ot-wasm` (wasm-bindgen) → `packages/ot-wasm`
(TypeScript API + WGSL kernels + tests).

## Build

```bash
# Rust toolchain: rustup with stable + wasm32-unknown-unknown (rust-toolchain.toml)
cargo install wasm-bindgen-cli --locked      # version must match Cargo.lock
brew install binaryen                        # wasm-opt (optional)

cargo test --workspace --release             # native unit, oracle, property, validation tests
RUSTDOCFLAGS='-D warnings' cargo doc --no-deps --workspace
cargo llvm-cov --workspace --release --ignore-filename-regex 'ot-wasm/src/lib\.rs' --fail-under-lines 100
cargo test -p ot-wasm --release --target wasm32-unknown-unknown --test web   # wrappers as wasm in Node
scripts/build_wasm.sh                        # → packages/ot-wasm/pkg/ (fails if a local path is left in the wasm)
cd packages/ot-wasm && npm ci && npm run build:ts && npm test
npm run test:gpu                             # headless Chrome with WebGPU (macOS: Metal)
npm run bench:gpu                            # GPU timings, repeated runs
```

Fresh temporary oracle checks: install `scripts/requirements-oracles.txt`, then
run `python scripts/check_python_oracles.py`; the optional manual CI job
`oracle-check` runs the same check. To replace fixtures on purpose, use
`scripts/gen_fixtures.py`, `scripts/gen_exact_fixtures.py` and
`scripts/generate_experimental_oracles.py`.

## Usage

```ts
import { initOt, emd, sinkhorn, pairwiseCost, diagramWasserstein, diagramBottleneck, GpuSinkhorn } from "ot-wasm";

await initOt();
const C = pairwiseCost(x, y, 2);                       // n×m squared Euclidean
const exact = emd(a, b, C);                            // { cost, support, mass, plan, u, v, pivots }
const ent = sinkhorn(a, b, C, { reg: 0.05 });          // { f, g, transportCost, ... }

const gpu = await GpuSinkhorn.create();                // WebGPU, no n×m memory
const r = await gpu.solve({ x, y, d: 2, a, b }, { reg: 0.01, tol: 1e-5 });

// persistence diagrams as flat [birth, death, ...]; Infinity marks essential points
const w2 = diagramWasserstein(dgm1, dgm2, { order: 2, internalP: Infinity }); // { distance, matching }
const bn = diagramBottleneck(dgm1, dgm2);                // matching: Int32Array [i, j, ...], -1 = diagonal
```

Weights must be finite and non-negative; balanced solvers need equal total
mass. Errors are thrown as JS `Error`s with a message, never wasm traps; the
numbers in a message are spelled as JavaScript spells them (`String(x)`:
`invalid parameter reg=Infinity`, `invalid parameter tol=-1e-7`).

Behaviour worth knowing:

- `initOt` caches a successful load only. If the load fails (bad URL, truncated
  binary) the next call retries instead of returning the first error again.
- `emdVerify` returns `""` only when the LP-duality certificate holds. A
  non-finite weight, cost, plan entry, potential, reported cost or tolerance,
  a negative tolerance, and input masses that differ by more than the
  solver's relative 1e-9 are reported as violations that name the field, and
  so is a result without `plan`, `u` or `v`.
- `emd` returns a class instance whose `support`, `mass`, `u`, `v` and `plan`
  are getters: a spread (`{ ...r }`) or a structured clone (`postMessage` to a
  Worker) keeps only `cost` and `pivots`. Copy the arrays by name.
- `barycenter` returns `{ barycenter, iterations, converged, change, residual }`.
  Success requires both the histogram change and the coupling residual to meet
  `tol`. A false status returns the last iterate; `maxIter: 0` is an error,
  and so are histograms of different masses.
- `gromovWasserstein` accepts `initialPlan` and `innerMaxIter` and returns
  `change` and `marginalError`; the structures must be symmetric. Its status
  describes local stopping and feasibility; different initializations can
  yield different results.
- `sinkhornDivergence` adds aggregate `converged`, `marginalError` and
  `iterations` for all three solves. Inspect these before using its value.
- `sinkhornUnbalanced` with `regM: Infinity` is balanced Sinkhorn and needs
  equal masses.
- Integer controls (`d`, `n`, `l`, `maxIter`, `innerMaxIter`, `maxPivots`,
  `seed`) must be integers in range; a fraction or a value that would wrap at
  the wasm boundary is an error, not a truncated value.

## Precision

CPU is f64. WebGPU is f32: scale coordinates to O(1) and keep
`ε / max C ≳ 1e-4`; for smaller ε or a sparse plan use `emd`.

`GpuSinkhorn.solve` rejects, before allocating any GPU buffer, input the f32
kernels cannot represent: a coordinate that is not finite as f32 (NaN, ±∞, or
|v| > 3.4e38, so `1e40` is an error), a squared point-cloud diameter above
3.4e38, and a `reg` that is not finite or is below the smallest normal f32
(1.2e-38); also integer controls that are not u32 integers (`maxIter`,
`checkEvery`, `levelSweeps`) and, for balanced OT, masses that differ by more
than a relative 1e-9. The ε-scaling schedule has at most 1024 levels (as on
the CPU); a ratio so close to 1 that it would need more throws and names the
cap. Buffers are released on every exit path, including failures.

## Roadmap

`docs/ROADMAP.md`: semi-discrete OT (power diagrams + damped Newton),
entropic persistence-diagram OT and Fréchet means, convolutional barycenters
on grids, exact-on-GPU exploration, column-generation simplex for n ≈ 10⁴.

## References and citation

The solvers are written from the papers listed in `docs/REFERENCES.md`; the
network simplex pivot in `crates/ot-core/src/emd.rs` is derived from LEMON
(`THIRD_PARTY_LICENSES.md` names the functions). To cite the software, use
`CITATION.cff` (GitHub renders it as "Cite this repository").

## License

MIT (`LICENSE`). The parts of `crates/ot-core/src/emd.rs` derived from LEMON
also carry LEMON's copyright notice and the Boost Software License 1.0, which
asks for them in source copies but not in machine-executable object code such
as the wasm; `THIRD_PARTY_LICENSES.md` has the notice, the licence text and
the other third-party components. Contributing: `CONTRIBUTING.md`. Security
reports: `SECURITY.md`.
