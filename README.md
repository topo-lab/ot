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

cargo test --workspace --release             # native unit + POT-oracle tests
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

## License

MIT. Third-party notices: `THIRD_PARTY_LICENSES.md`.
