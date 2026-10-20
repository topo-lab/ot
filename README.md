# ot-wasm

Optimal transport in the browser. A Rust core compiled to WebAssembly, with a
WebGPU kernel for large entropic problems. MIT. The npm package is
`@topolab/ot-wasm`. Release preparation and approval are documented in
[`docs/PUBLICATION.md`](docs/PUBLICATION.md). Version 0.2.0 changed
the whole API: [`docs/MIGRATION-0.2.md`](docs/MIGRATION-0.2.md) maps every
0.1 call to its replacement.

> Provenance: the solvers are written from the papers cited in their modules
> (`docs/REFERENCES.md`), except the pivot of the network simplex in
> `ot-core::emd` (block search, leaving arc, flow, tree and potential updates),
> which is derived from LEMON 1.3.1's `NetworkSimplex` under the Boost Software
> License 1.0, and the logarithm `randomDirections` uses, a translation of
> fdlibm's `e_log.c` under Sun Microsystems' notice; both notices are in
> `THIRD_PARTY_LICENSES.md`. POT, SciPy, GUDHI,
> Hera and networkx provide the test oracles and are not shipped. See
> `docs/DECISIONS.md` (ADR-003).

## What is implemented

| Solver | Where | Status | Oracle |
|---|---|---|---|
| Pairwise costs (squared Euclidean, Euclidean, Minkowski distance `\|x − y\|_p`) | `ot-core::cost` | stable | SciPy `cdist`; hand-computed |
| Entropic OT: stabilised kernel scaling with absorption (Schmitzer 2019) and safeguarded over-relaxation (Thibault et al. 2021) by default, log-domain fallback, ε-scaling for large cost spread / ε, dense method, Sinkhorn divergence `S_ε` | `ot-core::sinkhorn` | stable | POT `sinkhorn(method='sinkhorn_log')`, `sinkhorn2`; closed forms |
| Exact OT (transportation LP) by network simplex; square problems with equal masses (n ≤ 512) first as assignments (Jonker–Volgenant shortest augmenting paths), returned with an exact optimality certificate | `ot-core::emd` | stable | POT `emd`; LP-duality certificate on random instances; brute force and exact integer optima |
| 1-D closed form (`W_p^p`) and sliced Wasserstein | `ot-core::one_d` | stable | POT `wasserstein_1d`, `sliced_wasserstein_distance`; exact EMD on 1-D inputs |
| KL-unbalanced Sinkhorn (same stabilised kernel, over-relaxed) | `ot-core::unbalanced` | stable | POT `sinkhorn_unbalanced` |
| Fixed-support entropic barycenters (IBP on stabilised kernels, over-relaxed); debiased variant (Janati et al. 2020, log domain) | `ot-core::barycenter` | stable (plain IBP) / **experimental** (`debiased=true`) | POT `bregman.barycenter` for plain IBP; log-domain IBP; symmetry tests; debiased: 15 accepted small-support POT references, unresolved cases kept, not under the 1e-7 POT claim |
| Entropic Gromov–Wasserstein (f32 gradient products for the early outer steps, f64 to the tolerance) | `ot-core::gromov` | experimental | POT `entropic_gromov_wasserstein` (same init); 12 full plans with three shared initial plans; all-f64 run |
| Persistence-diagram distances: exact `W_q` (`L_p` ground metric, `q ≥ 1`) and exact bottleneck, essential points matched by kind | `ot-core::persistence` | stable | GUDHI `wasserstein_distance` (POT exact) and `bottleneck_distance(e=0)`, Hera bottleneck (δ=0), brute force over partial matchings; metric axioms (proptest) |
| LP-duality certificate of an exact result (`emdVerify`): feasibility, complementary slackness and dual feasibility with tolerances scaled by the costs the plan moves | `ot-core::certificate` | stable | `test/fixtures/emd_verify.json` (the 0.2.0 TypeScript code's verdicts and messages); the old TypeScript code as a differential oracle |
| Reproducible unit directions on the sphere (`randomDirections`): xoshiro128**, Marsaglia's disc-to-sphere map (d = 3), polar-method normals (d ≥ 4), fdlibm's logarithm, the same bits on every host | `ot-core::directions` | stable | `test/fixtures/random_directions.json` (the 0.2.0 TypeScript code's output, bit for bit); the reference xoshiro128** stream |
| **WebGPU** log-domain Sinkhorn, on-the-fly cost, O(n+m) memory, unbalanced + over-relaxation knobs | `packages/ot-wasm/gpu` | stable (d ≤ 4, f32) | f64 CPU solver, `benchmarks/gpu_parity_*.md` |
| **WebGPU** tiled matrix product `GpuMatmul` (GW gradient building block): small products in wasm, matrices can stay on the GPU; imported from `@topolab/ot-wasm/experimental`, not the root | `packages/ot-wasm/gpu/matmul.ts`, `ot-core::linalg` | experimental (f32) | f64 product, ≤ 1e-6 relative to the largest entry, on both paths |

CPU solvers other than Gromov match POT to 1e-7 or better on the committed
fixtures (`cargo test --release`); the persistence-diagram distances match
GUDHI to 1e-12 relative (`W_q`) and GUDHI and Hera to 4 ulp (bottleneck). Entropic Gromov–Wasserstein is experimental
and non-convex: the oracle gate is ~1e-4 relative on its `cost` with a shared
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
| Rust unit tests (`ot-core`) | 89 | closed forms, hand-solved instances, LP-duality certificate (failing closed on non-finite input), pivot-by-pivot tree invariants (also for the diagonal-start simplex), vectorised `exp` within 2 ulp of libm, tiled matrix product bit-identical to the naive loop, kernel fallbacks, the ε-schedule cap |
| Rust oracle tests | 24 functions, 105 fixture cases | POT 0.9.6 (`sinkhorn_log`, `emd`, `wasserstein_1d`, `sliced`, `unbalanced`, `barycenter`, `entropic_gromov`), SciPy (`cdist` for every metric, `linear_sum_assignment`, HiGHS LP), exact integer min-cost flow (networkx, for tiny cost scales and separated clusters), 1-D Gaussian closed form, GUDHI 3.12 and Hera (persistence diagrams; also scaled by 10^±60, and with a shifted copy 10^3 or 10^6 away whose share is solved on its own), brute force |
| Rust property tests (proptest) | 9 properties × 300–400 cases | unit directions that depend on the seed modulo 2³² and not on how they are requested, a certificate that holds for optima and catches tampering, duality certificate, transpose symmetry, scale invariance of `emd` (k = 10^-150 … 10^150), marginal feasibility, `OT_ε ≥ EMD`, `S_ε ≥ 0`, 1-D = simplex, mass bounds, diagram distances = brute force with metric axioms |
| Rust validation, audit and transport regression tests | 25 | every error path of every public function; non-finite controls, unbounded ε schedules and derived overflow; barycenter and GW stopping certificates, initial plans and starts that differ; small residual masses on the line; certificates of unequal masses |
| TypeScript contract (`ot-core`, native) | 4 | `randomDirections` (468 cases: SHA-256 of every output and its first and last rows, bit for bit) and `emdVerify` (187 cases: verdicts and messages word for word) as the 0.2.0 TypeScript code returned them; fdlibm's `log` against V8's `Math.log` (x86-64) on 2,866 arguments and JavaScript's spelling of numbers on 2,704 |
| Binding logic tests (`ot-wasm::api`, native) | 11 | every export and error path, the packed layouts, the TypeScript parameter names in error messages and which errors are `RangeError`s |
| wasm-bindgen wrapper tests (real wasm in Node) | 7 | every `#[wasm_bindgen]` export, JS `RangeError` and `Error` mapping, the assignment kernels |
| Node package tests | 114 | the `randomDirections` and `emdVerify` fixtures again through the TypeScript API (216 `emdVerify` cases with the TypeScript plumbing of arrays, typed arrays and argument errors), and differentials against the old TypeScript code (2,000 `randomDirections` calls, 20,000 `emdVerify` results); all 105 fixture cases again through the compiled wasm and the TypeScript API (SciPy `cdist` for every metric included, POT's default exponents of `wasserstein1d` and `slicedWasserstein`); the experimental POT corpus; each entry point's exports pinned against this README; `load`, `unload` and `isLoaded`; results that survive `postMessage` whole; `TypeError` and `RangeError` naming the parameter; integer controls, fail-closed `emdVerify`, convergence diagnostics, budget exhaustion, GPU host preflight, `dispose` and `using`, JavaScript's spelling of numbers in wasm errors |
| Experimental POT corpus (`test/fixtures/experimental.json`) | 15 accepted debiased barycenters, 12 GW plans | 2 unresolved debiased references kept; full GW plans, independently summed quadratic objectives, three shared initial plans |
| WebGPU parity (headless Chrome) | 21 checks, 17 safety assertions | f64 CPU solver: balanced, unbalanced, d = 1…4, ω = 1.5, no ε-scaling, zero weights, budget exhaustion, error paths; f64 product: `GpuMatmul` on both paths (wasm, GPU) with padded shapes and non-f32 inputs, chains, resident matrices, error paths, `dispose` and the `using` key; invalid controls, input f32 cannot hold and unequal balanced masses fail before any buffer is allocated, and no solve leaves a buffer behind |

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
on f3cb552 on 2026-10-06, in five rounds, before 0.2.0): ot-wasm is faster
at 252 of the 271 (function, counterpart, size) points. On f3cb552 exact
EMD was faster than SciPy's `linear_sum_assignment` at every size, 1.85× at
n = 8 and 1.47× at n = 32 (0.47 against 0.87 µs, 4.6 against 6.7 µs), while
it returns the plan, its duals and an exact certificate of optimality where
SciPy returns the permutation. Since 0.2.0 `emd` returns its arrays as plain
data instead of building them on first read, which adds about 0.3 µs to a
call: at n = 8, 0.37 → 0.69 µs when only the cost is read and 0.67 → 0.72
µs when the plan is read too, 4.8 → 5.4 µs at n = 32, and at most 6% from
n = 128 to 2048 (Node 24.4 on the same machine, old and new builds in
alternating rounds, medians of 7; a microbenchmark, not the sweep's
protocol). Against the sweep's SciPy times that makes n = 8 a tie and
n = 32 1.25×; the sweep's `emd` rows have not been re-measured on 0.2.0 on
an idle machine. The 19 slower points of f3cb552 are all `GpuMatmul`: its wasm path is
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
scripts/build_wasm.sh                        # → packages/ot-wasm/pkg/ (fails if a local path is left in the wasm; every f64x2 lane read rewritten, see below)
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
import * as ot from "@topolab/ot-wasm";

await ot.load();                                        // fetches @topolab/ot-wasm/ot.wasm
const x = ot.pointCloud([[0, 0], [1, 0], [0, 1]]);      // { coords: Float64Array, d: 2 }
const y = { coords: Float64Array.of(1, 1, 2, 0, 0, 2), d: 2 };
const a = [1 / 3, 1 / 3, 1 / 3], b = a;

const M = ot.pairwiseCost(x, y);                        // 3×3 squared Euclidean, row-major
const exact = ot.emd(a, b, M);                          // { cost, plan, support, mass, u, v, pivots }
const { ok, reason } = ot.emdVerify(a, b, M, exact);    // LP-duality certificate
const ent = ot.sinkhorn(a, b, M, { reg: 0.05 });        // { f, g, cost, iterations, converged, ... }

const gpu = await ot.GpuSinkhorn.create();              // WebGPU, no n×m matrix in memory
const r = await gpu.solve({ x, y, a, b }, { reg: 0.01, tol: 1e-5 });

// one homology dimension's persistence pairs, flat [birth, death, ...]; Infinity marks essential points
const w2 = ot.diagramWasserstein(D, E, { order: 2 });   // { distance, matching }; internalP = Infinity
const bn = ot.diagramBottleneck(D, E);                  // matching: Int32Array [i, j, ...], -1 = diagonal
```

`load(source?)` takes a URL, a `Response`, the bytes or a compiled
`WebAssembly.Module`; without one it fetches the binary next to the
package's code, which bundlers that understand `new URL(…,
import.meta.url)` resolve. The binary is exported as
`@topolab/ot-wasm/ot.wasm` for apps that serve it themselves. In a Web
Worker, load once in the worker and post results back: every result is a
plain object of typed arrays, numbers and booleans, so `postMessage` and
`structuredClone` keep all of it.

## API

Every function below is a plain call once `load()` has resolved, except
`pointCloud`, which does not need the module. Every computation runs in the
Rust core (wasm) or, for `GpuSinkhorn` and `GpuMatmul`, in WGSL on the GPU;
the TypeScript layer checks arguments and moves typed arrays. Matrices are row-major flat arrays (`M[i·m + j]`); weights, matrices
and values are a `Float64Array` or an array of numbers; point clouds are
`{ coords: Float64Array, d }` (`d` coordinates per point). A variant is an
option, not another function. TypeDoc pages: `npm run docs` in
`packages/ot-wasm`.

### `@topolab/ot-wasm`

| Export | Kind | What it is |
|---|---|---|
| `load` | function | `load(source?)` loads the module; async. Calling it again while a load is in progress or done returns the same promise; a failed load is not kept, so a later call retries. |
| `unload` | function | `unload()` drops the module so that its memory (which wasm never shrinks) can be reclaimed. Results already returned stay valid; functions that need the module throw until the next `load`. |
| `isLoaded` | function | `isLoaded()`: whether a `load` has resolved and no `unload` followed. |
| `version` | function | `version()`: the loaded module's version, equal to the package's. |
| `pointCloud` | function | `pointCloud(rows)`: a point cloud from one array of coordinates per point. |
| `pairwiseCost` | function | `pairwiseCost(x, y, { metric, p })`: the n×m cost matrix between two point clouds; `metric` `"sqeuclidean"` (default), `"euclidean"` or `"minkowski"`, the Minkowski distance `\|x − y\|_p` of SciPy's `cdist` and POT's `ot.dist` (raise it to `p` for the `W_p` ground cost). |
| `sinkhorn` | function | `sinkhorn(a, b, M, { reg, maxIter, tol, epsilonScaling, method, overrelaxation })`: entropic OT. |
| `sinkhornPlan` | function | `sinkhornPlan(a, b, M, f, g, reg)`: the dense entropic plan from the potentials of `sinkhorn` or `sinkhornUnbalanced`. |
| `sinkhornDivergence` | function | `sinkhornDivergence(a, b, MXY, MXX, MYY, { reg, maxIter, tol, epsilonScaling })`: `S_ε` from the three cost matrices. |
| `sinkhornUnbalanced` | function | `sinkhornUnbalanced(a, b, M, { reg, regM, maxIter, tol, epsilonScaling })`: KL-unbalanced entropic OT; `regM` is the marginal penalty (POT's `reg_m`). |
| `emd` | function | `emd(a, b, M, { maxPivots })`: exact OT by network simplex (assignments first for equal masses, n ≤ 512). |
| `emdVerify` | function | `emdVerify(a, b, M, result, { tol })`: the LP-duality certificate of an `emd` result, `{ ok, reason }`. |
| `wasserstein1d` | function | `wasserstein1d(x, y, { a, b, p })`: `W_p^p` on the line, p = 1 by default (POT's `wasserstein_1d`). |
| `slicedWasserstein` | function | `slicedWasserstein(x, y, { a, b, projections, p })`: the sliced distance `W_p` over the given directions, p = 2 by default (POT's `sliced_wasserstein_distance`). |
| `randomDirections` | function | `randomDirections(count, d, { seed })`: unit directions, uniform on the sphere and reproducible, `count × d`. |
| `barycenter` | function | `barycenter(hists, n, M, weights, { reg, maxIter, tol, debiased })`: fixed-support entropic barycenter (`debiased` is experimental). |
| `gromovWasserstein` | function | `gromovWasserstein(C1, C2, a, b, { reg, maxIter, tol, innerMaxIter, initialPlan })`: entropic Gromov–Wasserstein (experimental), in POT's argument order. |
| `diagramWasserstein` | function | `diagramWasserstein(D, E, { order, internalP })`: exact Wasserstein distance between two persistence diagrams of one homology dimension; `order` is required, `internalP` defaults to `Infinity`. |
| `diagramBottleneck` | function | `diagramBottleneck(D, E)`: exact bottleneck distance between two persistence diagrams of one homology dimension. |
| `GpuSinkhorn` | class | WebGPU entropic OT between point clouds, f32: `GpuSinkhorn.available`, `await GpuSinkhorn.create(device?)`, `await solver.solve({ x, y, a, b }, { reg, maxIter, tol, epsilonScaling, checkEvery, levelSweeps, regM, omega })`. It keeps no buffer between solves, so it has no `dispose`. |
| `LoadSource` | type | What `load` accepts. |
| `PointCloud` | type | `{ coords: Float64Array, d: number }`. |
| `Vec` | type | `Float64Array \| number[]`. |
| `MetricName` | type | The metrics of `pairwiseCost`. |
| `PairwiseCostOptions` | type | Options of `pairwiseCost`. |
| `EntropicOptions` | type | `{ reg, maxIter, tol, epsilonScaling }`, the options of `sinkhornDivergence` and the base of the next two. |
| `SinkhornOptions` | type | Options of `sinkhorn`. |
| `UnbalancedOptions` | type | Options of `sinkhornUnbalanced`. |
| `SinkhornResult` | type | `{ f, g, cost, dualValue, marginalError, iterations, converged }`. |
| `SinkhornDivergenceResult` | type | `{ divergence, costXY, costXX, costYY, converged, marginalError, iterations }`. |
| `UnbalancedResult` | type | `{ f, g, cost, mass, iterations, converged }`. |
| `EmdOptions` | type | Options of `emd`. |
| `EmdResult` | type | `{ cost, pivots, support, mass, u, v, plan }`. |
| `EmdPlan` | type | What `emdVerify` reads: `{ plan, cost, u, v }` (an `EmdResult`, or one built by hand). |
| `EmdVerifyOptions` | type | Options of `emdVerify`. |
| `EmdVerification` | type | `{ ok, reason }`. |
| `Wasserstein1dOptions` | type | Options of `wasserstein1d`. |
| `SlicedWassersteinOptions` | type | Options of `slicedWasserstein`. |
| `RandomDirectionsOptions` | type | Options of `randomDirections`. |
| `CapacityError` | type | A handled `RangeError` with `code: 'TOO_LARGE'` and `details`. |
| `CapacityDetails` | type | Reservation bytes, input sizes, parameters, memory limits and labelled capacity estimates. |
| `BarycenterOptions` | type | Options of `barycenter`. |
| `BarycenterResult` | type | `{ barycenter, iterations, converged, change, residual }`. |
| `GromovOptions` | type | Options of `gromovWasserstein`. |
| `GromovResult` | type | `{ cost, plan, iterations, converged, change, marginalError }`. |
| `DiagramWassersteinOptions` | type | Options of `diagramWasserstein`. |
| `DiagramMatching` | type | `{ distance, matching }`. |
| `GpuSinkhornProblem` | type | `{ x, y, a, b }` for `GpuSinkhorn.solve`. |
| `GpuSinkhornOptions` | type | Options of `GpuSinkhorn.solve`. |
| `GpuSinkhornResult` | type | `{ f, g, cost, mass, marginalError, iterations, converged, timeMs }`. |

### `@topolab/ot-wasm/experimental`

APIs that may change or go away in any release.

| Export | Kind | What it is |
|---|---|---|
| `GpuMatmul` | class | f32 matrix products on WebGPU, small ones in wasm: `await GpuMatmul.create(device?, { cpuMaxFlops })`, `multiply`, `chain`, `upload`, `product`, `read`, `sync`, `dispose()`; works with `using`. `dispose` frees its buffers and destroys the device if `create` made it. |
| `GpuMatrix` | class | A matrix in GPU memory made by `upload` or `product`: `rows`, `cols`, `dispose()`; works with `using`. |
| `GpuMatmulOptions` | type | Options of `GpuMatmul.create`. |

### `@topolab/ot-wasm/ot.wasm`

The WebAssembly binary, for `load(url)` when an app serves it itself. No
other file of the package is exported.

## Errors

A bad argument throws a `TypeError` (a value of the wrong type) or a
`RangeError` (a value out of range); the message names the parameter as the
API calls it (`invalid parameter regM=0`, `M: expected length 4, got 3`,
`maxIter must be an integer from 0 to 4294967295, got 1.5`). A failure
inside the engine throws an `Error` with the engine's message (the exact
solver's pivot guard, a WebGPU adapter that is missing, a shader that does
not compile), and so does a call that needs the module before `load`.
There are no error classes or codes of the package's own. Numbers in a
message are spelled as JavaScript spells them (`String(x)`: `Infinity`,
`1e-7`).

Behaviour worth knowing:

- Balanced CPU `sinkhorn` reports `converged: true` exactly when its finite
  reported L1 `marginalError` is at most `tol`. Failed full residual checks
  continue within the iteration budget. `tol: 0` requires an evaluated
  floating-point zero, not proof of exact real feasibility. Certification uses
  the plan reconstructed from exported potentials, with sequential marginal
  sums; see the numerical contracts.
- `emdVerify` returns `ok: true` only when the certificate holds at `tol`.
  A defect of the result's values (a non-finite entry, a wrong length, a
  negative plan entry, a cost that does not match the plan) is a violation
  named in `reason`; a problem out of range (weights that are not finite
  and non-negative, masses that differ by more than a relative 1e-9, a
  non-finite `M`, a `tol` that is not finite and non-negative) throws, as
  it does in `emd`.
- `barycenter` succeeds only when both the histogram change and the
  coupling residual meet `tol`; otherwise it returns the last iterate with
  `converged: false`. `maxIter: 0` is an error, and so are histograms of
  different masses.
- `gromovWasserstein` needs symmetric structure matrices. Its status
  describes local stopping and feasibility; different `initialPlan`s can
  reach different stationary points.
- `sinkhornDivergence` reports `converged`, `marginalError` and
  `iterations` for its three solves together. Inspect them before using
  the value.
- `sinkhornUnbalanced` with `regM: Infinity` is balanced Sinkhorn and
  needs equal masses.
- `randomDirections` gives the same bits on every host for a seed (seeds
  that differ by a multiple of 2³² give the same stream). Before
  2026-10-15 it was TypeScript and called `Math.log` for d ≥ 4, which V8
  computes differently on arm64 than on x86-64: those outputs depended on
  the host: on arm64, 114 of the 234 d ≥ 4 cases of the fixture grid differ
  from today's output.
- Rosetta for Linux (Docker Desktop's linux/amd64 containers on Apple
  silicon) mis-executes two x86-64 patterns that V8 emits for f64x2 lane
  reads. The build reads every lane through an integer lane instead
  (`scripts/f64_lane_reads.mjs`, the same bits everywhere); no wrong value
  had been observed from this module there, while @topolab/tda-wasm's gave
  wrong ones. `npm run test:rosetta` runs the suite in such a container.
  x86-64 Node on macOS (macOS's own Rosetta) is not affected.
- Integer controls (`d`, `n`, `count`, `maxIter`, `innerMaxIter`,
  `maxPivots`, `checkEvery`, `levelSweeps`) must be integers from their
  minimum to 2³² − 1 and `seed` a safe integer: a fraction or a value that
  would wrap at the wasm boundary is a `RangeError`, not a truncated value.
  `epsilonScaling` must be 0 or in (0, 1).

## Precision

CPU is f64. WebGPU is f32: scale coordinates to O(1) and keep
`ε / max C ≳ 1e-4`; for smaller ε or a sparse plan use `emd`.

`GpuSinkhorn.solve` rejects with a `RangeError`, before allocating any GPU
buffer, input the f32 kernels cannot represent: a coordinate that is not
finite as f32 (NaN, ±∞, or |v| > 3.4e38, so `1e40` is an error), a squared
point-cloud diameter above 3.4e38, and a `reg` that is not finite or is below
the smallest normal f32 (1.2e-38); also integer controls that are not u32
integers (`maxIter`, `checkEvery`, `levelSweeps`) and, for balanced OT
(`regM: Infinity`), masses that differ by more than a relative 1e-9. Points
have at most four coordinates (`x.d` from 1 to 4). The ε-scaling schedule has at most 1024 levels (as on
the CPU); a ratio so close to 1 that it would need more throws and names the
cap. Buffers are released on every exit path, including failures.

## Roadmap

`docs/ROADMAP.md`: semi-discrete OT (power diagrams + damped Newton),
entropic persistence-diagram OT and Fréchet means, convolutional barycenters
on grids, exact-on-GPU exploration, column-generation simplex for n ≈ 10⁴.

## References and citation

The solvers are written from the papers listed in `docs/REFERENCES.md`; the
network simplex pivot in `crates/ot-core/src/emd.rs` is derived from LEMON
(`THIRD_PARTY_LICENSES.md` names the functions) and the logarithm in
`crates/ot-core/src/fdlibm.rs` from fdlibm. To cite the software, use
`CITATION.cff` (GitHub renders it as "Cite this repository").

## License

MIT (`LICENSE`). The parts of `crates/ot-core/src/emd.rs` derived from LEMON
also carry LEMON's copyright notice and the Boost Software License 1.0, which
asks for them in source copies but not in machine-executable object code such
as the wasm; `crates/ot-core/src/fdlibm.rs` carries Sun Microsystems' fdlibm
notice, which asks that it be preserved; `THIRD_PARTY_LICENSES.md` has the notice, the licence text and
the other third-party components. Contributing: `CONTRIBUTING.md`. Security
reports: `SECURITY.md`.

## WebAssembly allocation failure and recovery

Every engine call is guarded, including main-module, Mapper, ladder and
CPU preprocessing calls used by WebGPU where those modules are present.
A wasm-only global allocator delegates to Rust's current `System` allocator.
On a null allocation or realloc it writes requested bytes, alignment, function
id, current large-stage id and committed wasm pages into a fixed static record before Rust aborts with
`unreachable`. No string or heap allocation is needed to write the record.
Core numerical algorithms retain their ordinary allocations.

The JavaScript call boundary reads that record from the trapped instance,
replaces the instance synchronously using its already compiled
`WebAssembly.Module`, and throws `RangeError` with `code: 'TOO_LARGE'`.
Recovery does not fetch or compile the module again. The next small call works
without `load()`. A trap with an empty allocation record is an internal `Error`
with the original `WebAssembly.RuntimeError` as its cause, after recovery.
Prepared complexes and all raw instance handles become invalid; old finalizers
cannot free pointers in the replacement instance. Already copied results survive.

`CapacityError.details` includes `function`, `phase`, `requestedBytes`, `input`,
`parameters`, `memoryBytes`, `committedBytes`, `inUseBytes`, `limitBytes` and
`allocationLimitBytes`. Recorded allocator failures additionally give `alignment`,
`functionId`, `phaseId` and `recoveryMilliseconds`. Phase `allocator` means the
precise internal structure is unknown. `requestedBytes` is the requested total
buffer capacity, including on realloc. `memoryBytes` and `committedBytes` are
committed linear memory, including freed allocator space; live usage is unknown,
so `inUseBytes` is `null`. The error states both the module maximum and, when
relevant, the wasm32 per-allocation ceiling (`isize::MAX`, 2,147,483,647 bytes).

Input-copy reservations and checked result-copy failures can throw the same
error without replacing the instance. Messages use binary sizes such as
`1.00 GiB requested; 1.00 GiB committed (live usage unknown) of a 2.00 GiB maximum`;
exact byte counts remain in details. Large-stage entry stores one phase id;
examples include `edge list`, `coboundary columns`, `Delaunay triangulation`,
`filtration`, `boundary matrix`, `cost matrix` and `transport plan`.

Where a growth model is available, `details.estimatedMaxInput` is a rounded-down
fresh-instance estimate, labelled by `estimateUnit` and (for grids/matrices)
`estimatedInputShape`. `estimateMethod` states the growth, failed-request scaling,
working-set allowance and exclusions. `capacityReference`, when present, is the
measured report-42 success for the explicitly labelled uniform-data parameters.
It is not a universal input limit. Discard retained handles before retrying;
fragmentation and later data-dependent reductions can lower capacity. Tests
actually execute every offered estimate in a real 64 MiB variant. Data-dependent
geometry, finite-threshold Rips and reductions without a fixed storage model
omit whole-input estimates and give the reason. A single-buffer ceiling in
`capacityEstimate` remains distinct from this estimate. See
[FIT_ESTIMATES.md](docs/FIT_ESTIMATES.md) for the per-export laws and omissions.

Native Rust allocation failure follows the OS: infallible allocation failure
aborts the process, and the OS may kill it. Existing fallible `Result` refusals
remain where already present; there is no package-wide native recovery promise.
Native builds have no wasm32 address-space limit. This contract covers a live
JavaScript host and WebAssembly memory exhaustion. It cannot recover an OS kill,
a JavaScript engine terminating on host heap exhaustion, or failure to allocate
even the replacement instance and its JavaScript error object. JS-only input
materialization and GPU device-memory errors retain their existing contracts.
The wasm allocator record is for single-threaded, unshared-memory builds.

## Input size limits

These are measured largest successful calls, not guaranteed limits. Report 42 used a doubling ladder, fresh process per size, a 60 second call budget after input generation, and a 10,000,000 native ceiling for sample and point counts. Native processes were killed above 68,719,476,736 bytes (64 GiB) RSS. Measurements were Node v24.4.0, Chrome for Testing, Playwright WebKit, and native Rust on Apple M2 Ultra, macOS arm64. Sizes, cost and weight settings are included below; for sliced Wasserstein size is points on each side, and for wasserstein1d it is sample length.

| Workload and parameters | Node 24 | Chrome | WebKit | Native Rust |
|---|---:|---:|---:|---:|
| emd, n by n, weights 1/n, cost = squared Euclidean between two independent uniform clouds in the unit square [0,1]^2, maxPivots omitted (the default) | 8192 | 8192 | 8192 | 32768 |
| sinkhorn, same n by n cost and uniform weights as emd, reg 0.1, tol 1e-6, maxIter 10000 (the default), epsilonScaling 0.5 (the default), method log (the default), overrelaxation true (the default) | 8192 | 8192 | 8192 | 32768 |
| slicedWasserstein, two uniform clouds in the unit square [0,1]^2, p 2, four axis directions (1,0), (-1,0), (0,1), (0,-1). Size is the number of points on each side | 33554432 | 33554432 | 33554432 | 10000000 |
| wasserstein1d, two independent uniform samples in [0,1], p 1, weights omitted (uniform). The return value is W_1^1. Size is the sample length | 67108864 | 67108864 | 67108864 | 10000000 |


Next tested size and stop by runtime:

| Workload | Node next size / stop | Chrome next size / stop | WebKit next size / stop | Native next size / stop |
|---|---|---|---|---|
| EMD | 16384 trap; Report 45 `TOO_LARGE` | 16384 trap; `TOO_LARGE` | 16384 trap; `TOO_LARGE` | 65536 timeout at 60000 ms |
| Sinkhorn | 16384 trap; Report 45 `TOO_LARGE` | 16384 trap; `TOO_LARGE` | 16384 trap; `TOO_LARGE` | 65536 killed at the 68,719,476,736 byte RSS guard |
| Sliced Wasserstein | 67108864 trap; Report 45 `TOO_LARGE` | 67108864 trap; `TOO_LARGE` | 67108864 trap; `TOO_LARGE` | ceiling 10000000; returned ok |
| Wasserstein 1D | 134217728 trap; Report 45 `TOO_LARGE` | 134217728 trap; `TOO_LARGE` | 134217728 trap; `TOO_LARGE` | ceiling 10000000; returned ok |

At the next WebAssembly size, the module trapped on allocation. Report 45 recovers the instance and throws a `RangeError` with `code: "TOO_LARGE"`, the function, phase, requested bytes, input, parameters, committed memory and WebAssembly maximum. The next small call works without calling `load()`. The specific next sizes were 16384 for `emd` and `sinkhorn`, 67108864 for `slicedWasserstein`, and 134217728 for `wasserstein1d`. Native `emd` next timed out at 65536; native `sinkhorn` next crossed the 68,719,476,736 byte RSS guard at 65536. Native sliced and 1D sizes reached the 10,000,000 measurement ceiling and returned ok. Native infallible allocation failure follows the OS and can abort the process.

Run large calls in a Web Worker so a long synchronous computation does not freeze the page. A worker keeps the page responsive; it does not increase the WebAssembly memory limit.


### Checked WebAssembly capacity overflow (report 51)

Large up-front vector reservations, repeated buffers, resizes and known-length
collections check their byte count before Rust constructs a wasm32 Layout.
The arithmetic is wide before multiplication or narrowing. A refusal records
requested bytes, alignment, phase and committed pages without allocating, then
uses the existing instance-recovery path. It reports `RangeError` with
`code: 'TOO_LARGE'`, `details.capacityOverflow: true`, and the single-allocation
ceiling of 2,147,483,647 bytes as `limitBytes` (or a lower declared module maximum).
`declaredMaxBytes` still identifies the module maximum. Amortized reserves also
check the capacity Vec would request after doubling. Unknown traps with neither
record remain internal errors. Existing native allocation calls and numerical
fixtures are unchanged; native infallible OOM may still abort.

The checked ceiling describes one buffer, not the whole live working set.
Geometry and zigzag still omit whole-input fit estimates because their later
allocations depend on the data. A live JS host and memory for recovery are still
required; this does not promise survival of host heap termination or an OS kill.
