# Native criterion benchmarks, 2026-09-14

Apple Silicon, `cargo bench -p ot-core --bench solvers` (release, single thread, f64).
Uniform weights, uniform random points in the unit square (d = 2), squared Euclidean cost.

| n = m | Sinkhorn log-domain, ε = 0.01, tol 1e-6, ε-scaling 0.5 | Exact EMD (network simplex) |
|---|---|---|
| 128 | 48.0 ms | 0.60 ms |
| 512 | 657 ms | 10.2 ms |
| 1024 | 2.51 s | 42.1 ms |

Observations:
- Exact OT by network simplex is 50–100× faster than log-domain Sinkhorn at
  this ε on the CPU up to n ≈ 1000, and is exact. Sinkhorn on the CPU is worth
  it only for large ε (use `Method::Dense`) or when potentials/gradients are
  needed; for large n it belongs on the GPU (see `gpu_parity_2026-09-14.md`).
- The log-domain sweep is `exp`-bound (2·n·m exponentials per sweep). Planned:
  simd128 `exp` polynomial, and the dense multiplicative path with absorption
  (Schmitzer 2019) for the ε levels where `K` does not underflow.
