# Roadmap

Perf targets are for a 2024-class laptop (Apple M-series or comparable) in Chrome unless stated. "Oracle" names the reference each item is tested against.

## M1: CPU core, wasm, GPU Sinkhorn, oracle tests (week of 2026-09-14)

| Item | Status | Oracle | Perf target |
|---|---|---|---|
| Cargo workspace, MIT licence, toolchain pin, `.cargo/config.toml` with simd128 | done | | |
| POT fixture generator (`scripts/gen_fixtures.py`) and `test/fixtures/*.json` | done | POT 0.9.6 | |
| Pairwise costs (squared Euclidean, Euclidean, Minkowski distance) | done | SciPy `cdist`; hand-computed | |
| 1-D OT by quantile merge; sliced Wasserstein with caller-supplied directions | done | POT `wasserstein_1d`, `sliced_wasserstein_distance`; exact simplex on 1-D inputs | n=10⁵, L=100 slices under 200 ms |
| Log-domain Sinkhorn, ε-scaling, dense fallback, symmetric fixed point, divergence | done | POT `sinkhorn(method='sinkhorn_log')`, `sinkhorn2`; `S_ε(a,a)=0`; two-point closed form | n=m=1024, ε=0.01: under 1 s CPU |
| Network simplex (block pivot, artificial root, invariant checker) | done | LP-duality certificate; POT `emd`; sparsity ≤ n+m−1 | n=m=1024 under 2 s; n=m=4000 under 60 s |
| Unbalanced KL Sinkhorn | done | POT `sinkhorn_unbalanced`; ρ→∞ recovers balanced; mass monotone in ρ | as Sinkhorn |
| Fixed-support barycenters (IBP) + Janati debiasing | done | POT `bregman.barycenter`; single-histogram debiased fixed point | k=4, n=64² under 1 s |
| Entropic Gromov-Wasserstein (PGD, experimental) | done | POT `entropic_gromov_wasserstein` to 1e-4 relative; isometry invariance | n=m=200 under 2 s |
| Research and decision docs (`docs/`) | done | | |
| `wasm-bindgen` surface + TypeScript wrapper + `scripts/build_wasm.sh` | done (119 KB .wasm) | `wasm-bindgen-test`, Node tests reuse fixtures | `.wasm` under 300 KB gzipped |
| WGSL Sinkhorn (on-the-fly cost, tiled online LSE, residual reduction) | done (parity 1e-6; n=8192 in 0.5 s) | CPU f64 parity within ADR-005 bound | n=m=10⁴, ε/‖C‖∞=1e-3: under 50 ms per 100 iterations |
| CI: native tests, wasm build, headless-Chrome GPU test, size budget | done (GPU job needs a self-hosted `gpu` runner) | | |
| README with CPU and GPU examples, CHANGELOG 0.1.0 (now in `docs/DEVELOPMENT_HISTORY.md`) | done | | |

Exit criterion. `cargo test --release`, `npm test`, and the GPU parity test all green in CI; tagged `v0.1.0`.

## M2: semi-discrete OT, assignment path, faster Sinkhorn

| Item | Oracle | Perf target |
|---|---|---|
| 2-D semi-discrete OT: power diagrams from tda-wasm's Geogram regular triangulation (lifted points `(y_i, |y_i|² − ψ_i)`), cell clipping against the image rectangle, exact per-pixel mass and centroid integrals, facet integrals for the Hessian, KMT damped Newton with `ψ ← ψ − mean ψ` re-centring | uniform square vs 2 or 4 symmetric Diracs (ψ = 0); weighted Diracs on a line; `μ(Lag_i) = ν_i` to 1e-9; quadratic tail convergence; pysdot/Geogram on the same input | 10⁴ Diracs on a 512² image under 3 s |
| Auction algorithm with ε-scaling for assignment and integerised transportation (Bertsekas 1988; Bertsekas-Castañon 1989), k-d-tree bid search for geometric costs | `scipy.optimize.linear_sum_assignment`; simplex on the same instance | n=10⁴ assignment, d=2, under 5 s |
| Overrelaxation with Lyapunov safeguard (Thibault et al. 2021) and Acc-Sinkhorn column extrapolation (Xu & Chen 2026) as options in `SinkhornOptions` and the WGSL kernel | same POT fixtures; iteration count must not increase on any fixture | 2 to 5× fewer iterations at ε/‖C‖∞ = 1e-3 |
| Debiased barycenter convergence study: the Janati et al. 2020 fixed point drifts for ε ≳ 0.05·diam² here and in POT; try POT's inner `c` loop, damping, and Anderson on `d`; establish an oracle (fine-grid 1-D closed form) | 1-D quantile average as ε→0; `converged` true within 10⁴ iterations on the M1 fixtures | |
| Sparse plan extraction (`f_i + g_j − C_ij ≥ −θε`) for downstream display | plan mass captured ≥ 1 − 1e-6 at θ = 20 | |
| Worker-per-instance batching helper in the TS package | results identical to sequential | linear speed-up to core count on 100 small problems |

## M3: persistence-diagram OT, grid barycenters, exact-on-GPU exploration

| Item | Oracle | Perf target |
|---|---|---|
| Persistence-diagram `W_q` via the reservoir formulation on the network simplex (diagonal as one extra node per side) — **done 2026-10-04**, with the exact bottleneck distance; the auction path is not needed for exactness and stays open for approximate use on 10⁵ points | GUDHI `wasserstein_distance` (POT exact) and `bottleneck_distance(e=0)`, Hera bottleneck (δ=0), brute force | done: 1000 points W₂ 20 ms, bottleneck 0.5–4 ms in wasm (GUDHI 101–122 ms and 7–49 ms natively) |
| Entropic PD-OT (Lacombe et al. 2018) as unbalanced Sinkhorn with diagonal reservoir rows/columns on the GPU; Fréchet means (Turner et al. 2014) | converges to Hera as ε ↓; objective decreases monotonically on hand-made 3-diagram examples | 100 diagrams × 500 points barycenter under 5 s GPU |
| Convolutional barycenters on grids: separable log-domain soft-min passes in WGSL (exact for separable costs), Gaussian-blur standard-domain variant for large ε | POT `convolutional_barycenter2d` / `_debiased`; 1-D quantile-average closed form; midpoint of two translates | 512² image, k=4, 200 iterations under 100 ms GPU |
| IPOT (Xie et al. 2019) on GPU with O(n+m) memory (running potential sums, cost recomputed); PDOT-style restarted PDHG prototype | simplex on the same instance to 1e-4 | n=m=10⁴ to 1e-4 in under 2 s GPU |
| Fused GW by Frank-Wolfe with the simplex as the linear oracle | POT `fused_gromov_wasserstein`; α=0 reduces to EMD | n=m=500 under 5 s |

## M4: scale and public release

| Item | Oracle | Perf target |
|---|---|---|
| Column-generation network simplex seeded by the entropic dual (candidate arcs with `f_i + g_j − C_ij ≥ −θε`, reduced-cost verification pass, add violators) | dense simplex on n ≤ 4000; certificate on the full arc set | n=m=10⁴, d=2, exact under 30 s CPU |
| Low-rank Sinkhorn and low-rank GW (Scetbon et al. 2021, 2022), only if a product need appears with n ≫ 10⁵ | OTT-JAX on the same instance | |
| Relaxed-simd second build selected via `wasm-feature-detect` | bit-for-bit equal results on the exact solvers; Sinkhorn within tolerance | 10 to 20 % on LSE loops in Chrome |
| Public release: npm publish with provenance, README examples, a demo page | `THIRD_PARTY_LICENSES.md` lists every third-party part with its notice (the LEMON-derived network simplex pivot included) | |

## Out of scope until a product asks

Dynamic OT / Benamou-Brenier, neural OT, Greenkhorn, sparse-Newton Sinkhorn, 3-D semi-discrete OT (would need a 3-D regular triangulation in Rust or Geogram in-process; see ADR-001 and ADR-004).
