# GPU parity and scaling, 2026-09-14

> **Status.** An in-repo measurement, made before the pipeline benchmark's rule of comparing with the fastest
> measured configuration of every other package, and not independently reviewed. It is history, not a current
> claim: the reviewed results are the pipeline benchmark report's Stage S and Stage M, summarised in the README
> (Speed). The ratios below compare with the competitor's settings of the day, which were not always its fastest.

Machine: Apple Silicon Mac, Chrome 153 headless (Metal), `packages/ot-wasm/test/run_gpu_parity.mjs`.
CPU = ot-core f64 log-domain Sinkhorn in wasm (single thread, simd128). GPU = `gpu/sinkhorn.wgsl` f32, on-the-fly cost.
Both use ε-scaling (ratio 0.5). CPU tol 1e-10 in parity rows; GPU tol 1e-5 (L¹ marginal).

| n | m | d | ε | CPU cost | GPU cost | rel. err | max potential err | GPU sweeps | CPU ms | GPU ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 80 | 2 | 0.05 | 0.0713974 | 0.0713972 | 1.7e-6 | 1.0e-6 | 150 | 17.6 | 7.7 |
| 256 | 256 | 3 | 0.02 | 0.0378656 | 0.0378654 | 4.6e-6 | 3.2e-6 | 220 | 433 | 18 |
| 512 | 400 | 2 | 0.01 | 0.0127456 | 0.0127455 | 8.2e-6 | 4.5e-6 | 250 | 2084 | 36 |

Scaling (GPU only; d = 2, ε = 0.01, tol 1e-5):

| n = m | sweeps | GPU ms | pairs per half-step |
|---|---|---|---|
| 2048 | 260 | 139 | 4.2 M |
| 4096 | 240 | 200 | 16.8 M |
| 8192 | 220 | 516 | 67 M |

Reference: CPU wasm at n = m = 2048, ε = 0.01, tol 1e-5: 298 sweeps, 23 776 ms (same cost to 7 digits: 0.0103259).
The GPU never allocates an n×m buffer; memory is O(n + m).

## Update 2026-09-15: unbalanced, higher dimensions, over-relaxation

| Case | CPU cost | GPU cost | rel. err | mass err |
|---|---|---|---|---|
| unbalanced ρ = 1, n = 96, m = 80, d = 1, ε = 0.05 | 0.0217113 | 0.0217113 | 3.7e-7 | 3.1e-7 |
| unbalanced ρ = 0.3, n = m = 128, d = 4, ε = 0.05 | 0.0754439 | 0.0754440 | 2.6e-7 | 1.5e-7 |
| balanced n = 200, m = 150, d = 2, ε = 0.02: ω = 1 / ω = 1.5 / no ε-scaling | 0.0334941 | 0.0334941 (all three) | 1.5e-6 | — |

Sweeps to tolerance 1e-6 on the last row: 240 (ω = 1), 170 (ω = 1.5), 140 (no ε-scaling; small problem, ε already moderate).
