# ot-wasm

Optimal transport in the browser. An original Rust core compiled to WebAssembly,
with a WebGPU kernel for large entropic problems. Private (topo-lab), MIT.

> Clean-room: every solver is written from the primary papers (see
> `docs/RESEARCH_ALGORITHMS.md`). No third-party OT code is ported. POT (MIT)
> is used only to generate test oracles. See `docs/DECISIONS.md` for why.

## What is implemented

| Solver | Where | Status | Oracle |
|---|---|---|---|
| Pairwise costs (sq-Euclidean, Euclidean, Minkowski-p) | `ot-core::cost` | stable | hand-computed |
| Entropic OT, log-domain Sinkhorn with ε-scaling, dense fallback, Sinkhorn divergence `S_ε` | `ot-core::sinkhorn` | stable | POT `sinkhorn(method='sinkhorn_log')`, `sinkhorn2`; closed forms |
| Exact OT (transportation LP) by network simplex | `ot-core::emd` | stable | POT `emd`; LP-duality certificate on random instances |
| 1-D closed form (`W_p^p`) and sliced Wasserstein | `ot-core::one_d` | stable | POT `wasserstein_1d`, `sliced_wasserstein_distance`; exact EMD on 1-D inputs |
| KL-unbalanced Sinkhorn | `ot-core::unbalanced` | stable | POT `sinkhorn_unbalanced` |
| Fixed-support entropic barycenters (IBP); debiased variant (Janati et al. 2020) | `ot-core::barycenter` | stable (plain IBP) / **experimental** (`debiased=true`) | POT `bregman.barycenter` for plain IBP; symmetry tests; debiased is not under the 1e-7 POT claim |
| Entropic Gromov–Wasserstein | `ot-core::gromov` | experimental | POT `entropic_gromov_wasserstein` (same init) |
| **WebGPU** log-domain Sinkhorn, on-the-fly cost, O(n+m) memory, unbalanced + over-relaxation knobs | `packages/ot-wasm/gpu` | stable (d ≤ 4, f32) | f64 CPU solver, `benchmarks/gpu_parity_*.md` |

CPU solvers other than Gromov match POT to 1e-7 or better on the committed
fixtures (`cargo test --release`). Entropic Gromov–Wasserstein is experimental
and non-convex: the oracle gate is ~1e-4 relative on `gw_dist` with a shared
init (`gromov_matches_pot_loosely`), not 1e-7. Debiased barycenters
(`debiased=true`) are experimental and are not under the 1e-7 POT claim. The
GPU kernel matches the f64 solver to ~1e-6 relative in transport cost.

## Tests and oracles

| Suite | Count | Oracle |
|---|---|---|
| Rust unit tests (`ot-core`) | 27 | closed forms, hand-solved instances, LP-duality certificate, pivot-by-pivot tree invariants |
| Rust oracle tests | 15 functions, 55 fixture cases | POT 0.9.6 (`sinkhorn_log`, `emd`, `wasserstein_1d`, `sliced`, `unbalanced`, `barycenter`, `entropic_gromov`), SciPy (`linear_sum_assignment`, HiGHS LP), 1-D Gaussian closed form |
| Rust property tests (proptest) | 5 properties × 400 cases | duality certificate, transpose symmetry, marginal feasibility, `OT_ε ≥ EMD`, `S_ε ≥ 0`, 1-D = simplex, mass bounds |
| Rust validation tests | 10 | every error path of every public function |
| Binding logic tests (`ot-wasm::api`, native) | 5 | every export and error path |
| wasm-bindgen wrapper tests (real wasm in Node) | 2 | every `#[wasm_bindgen]` export, JS `Error` mapping |
| Node package tests | 15 | all 55 fixtures again through the compiled wasm and the TypeScript API |
| WebGPU parity (headless Chrome) | 12 checks | f64 CPU solver: balanced, unbalanced, d = 1…4, ω = 1.5, no ε-scaling, zero weights, budget exhaustion, error paths |

Line coverage of the Rust workspace is **100%** (`cargo llvm-cov`, CI-gated), excluding
the `#[wasm_bindgen]` wrappers in `crates/ot-wasm/src/lib.rs`, which cannot run
natively and are instead executed as wasm in Node by the wrapper tests.

Two findings from the oracle work are recorded in the code rather than hidden by
loose tolerances: POT's classical `method='sinkhorn'` does not reach the
`sinkhorn_log` fixed point on zero-mass atoms, and POT's `barycenter_debiased`
does not converge on our 1-D fixtures (neither does ours: `debiased` is
experimental, see `crates/ot-core/src/barycenter.rs`).

## Numbers (2026-09-14, Apple Silicon)

| Problem | CPU native f64 | CPU wasm | WebGPU f32 |
|---|---|---|---|
| Exact EMD, n = m = 1024 | 42 ms | — | — |
| Sinkhorn ε = 0.01, n = m = 1024 | 2.5 s | — | — |
| Sinkhorn ε = 0.01, n = m = 2048 | — | 23.8 s | 0.14 s |
| Sinkhorn ε = 0.01, n = m = 8192 | — | — | 0.52 s |

Details in `benchmarks/`.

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
cargo llvm-cov --workspace --release --ignore-filename-regex 'ot-wasm/src/lib\.rs' --fail-under-lines 100
cargo test -p ot-wasm --release --target wasm32-unknown-unknown --test web   # wrappers as wasm in Node
scripts/build_wasm.sh                        # → packages/ot-wasm/pkg/
cd packages/ot-wasm && npm ci && npm run build:ts && npm test
npm run test:gpu                             # headless Chrome with WebGPU (macOS: Metal)
```

Regenerate oracles (needs Python with `pot`, `numpy`): `python3 scripts/gen_fixtures.py`.

## Usage

```ts
import { initOt, emd, sinkhorn, pairwiseCost, GpuSinkhorn } from "ot-wasm";

await initOt();
const C = pairwiseCost(x, y, 2);                       // n×m squared Euclidean
const exact = emd(a, b, C);                            // { plan, cost, u, v, pivots }
const ent = sinkhorn(a, b, C, { reg: 0.05 });          // { f, g, transportCost, ... }

const gpu = await GpuSinkhorn.create();                // WebGPU, no n×m memory
const r = await gpu.solve({ x, y, d: 2, a, b }, { reg: 0.01, tol: 1e-5 });
```

Weights must be finite and non-negative; balanced solvers need equal total
mass. Errors are thrown as JS `Error`s with a message, never wasm traps.

## Precision

CPU is f64. WebGPU is f32: scale coordinates to O(1) and keep
`ε / max C ≳ 1e-4`; for smaller ε or a sparse plan use `emd`.

## Roadmap

`docs/ROADMAP.md`: semi-discrete OT (power diagrams + damped Newton),
persistence-diagram OT (Hera parity + entropic), convolutional barycenters on
grids, exact-on-GPU exploration, column-generation simplex for n ≈ 10⁴.

## References and citation

Every solver is written from the papers listed in `docs/REFERENCES.md`; no
optimal-transport code was ported from another project. To cite the software,
use `CITATION.cff` (GitHub renders it as "Cite this repository").

## License

MIT. Third-party notices: `THIRD_PARTY_LICENSES.md`.
