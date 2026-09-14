# GPU parity and scaling, 2026-09-14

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
