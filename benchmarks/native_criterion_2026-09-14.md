# Native criterion benchmarks, 2026-09-14

> **Status.** An in-repo measurement, made before the pipeline benchmark's rule of comparing with the fastest
> measured configuration of every other package, and not independently reviewed. It is history, not a current
> claim: the reviewed results are the pipeline benchmark report's Stage S and Stage M, summarised in the README
> (Speed). The ratios below compare with the competitor's settings of the day, which were not always its fastest.

Apple Silicon, `cargo bench -p topolab-ot --bench solvers` (release, single thread, f64).
Uniform weights, uniform random points in the unit square (d = 2), squared Euclidean cost.

| n = m | Sinkhorn log-domain, ε = 0.01, tol 1e-6, ε-scaling 0.5 | Exact EMD (network simplex) |
|---|---|---|
| 128 | 48.0 ms | 0.60 ms |
| 512 | 657 ms | 10.2 ms |
| 1024 | 2.51 s | 42.1 ms |

Observations:
- On 2026-09-14, exact OT by network simplex was 50–100× faster than
  log-domain Sinkhorn at this ε on the CPU up to n ≈ 1000, and is exact. That
  no longer holds: the Sinkhorn solver was rewritten afterwards, and in the
  reviewed pipeline benchmark (n = 1000, ε = 0.05, Node 24) the exact EMD stage
  took 18.5 ms and the Sinkhorn stage 16.6 ms. Sinkhorn on the CPU is worth
  it only for large ε (use `Method::SinkhornKnopp`) or when potentials/gradients are
  needed; for large n it belongs on the GPU (see `gpu_parity_2026-09-14.md`).
- The log-domain sweep is `exp`-bound (2·n·m exponentials per sweep). Planned:
  simd128 `exp` polynomial, and the dense multiplicative path with absorption
  (Schmitzer 2019) for the ε levels where `K` does not underflow.
