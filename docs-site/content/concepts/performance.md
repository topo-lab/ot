---
title: Performance
description: Measured speed against other packages and measured accuracy, with the exact conditions of each measurement.
---

Every number on this page was measured on one machine under the conditions stated with it. Other sizes, machines, operating systems and browsers were not measured.

The speed tables were measured on 2026-10-20 and 2026-10-21 on a pre-release build (source commit 96a78bc), not on the published 0.2.0 build; they will be updated from a run on the published build.

## How speed was measured

- **Machine**: one Apple M2 Ultra (macOS, arm64), one numerical thread on every side.
- **Build**: the pre-release build of source commit 96a78bc, Rust compiled to wasm; Node 24 and Chrome 155.
- **Runs**: 2026-10-20, with baselines re-measured on 2026-10-21; two sizes per pipeline (n = 1000 and 4000 points, 50 and 200 diagrams). Larger sizes were not run.
- **Statistic**: every time is the median of five interleaved rounds.
- **Baselines**: "faster" and "slower" compare with the best measured configuration of each other package: its documented options, alternative algorithms and APIs, chosen by measuring at each size. The search over configurations is not certified exhaustive.
- **Checks**: a configuration counts only if it passes the same checks (marginal L¹ error ≤ 1e-6, transport cost within 1e-6 relative). The checks establish feasibility and the unregularised cost, not elementwise agreement of the plans. A whole-pipeline ratio is taken only against a package whose every stage gives the same checked output; each stage ratio has its own best measured baseline.

## Optimal transport pipeline

The pipeline is the squared Euclidean cost matrix, exact EMD, then Sinkhorn at ε = 0.05 (`maxIter` 10,000), between two independent uniform point clouds in the unit square (d = 2) or cube (d = 3) with uniform weights 1/n.

### Node 24

Pre-release build 96a78bc, 2026-10-20 and 2026-10-21.

| Size                      | Whole pipeline, versus POT | `emd` stage             | `sinkhorn` stage        | `pairwiseCost` stage      |
| ------------------------- | -------------------------- | ----------------------- | ----------------------- | ------------------------- |
| n = 1000, d = 2           | 35.84 ms, 1.9× faster      | 2.33× faster than POT   | 1.29× faster than Julia | 1.23× slower than OTT-JAX |
| n = 1000, d = 3           | 37.88 ms, 1.87× faster     | 1.71× faster than SciPy | 1.27× faster than POT   | 1.27× slower than OTT-JAX |
| n = 4000, d = 2           | 691.6 ms, 2.12× faster     | 2.48× faster than POT   | 1.52× faster than POT   | 1.55× slower than OTT-JAX |
| n = 4000, d = 3           | 773.5 ms, 2.12× faster     | 2.49× faster than POT   | 1.54× faster than POT   | 1.63× slower than OTT-JAX |

### Chrome 155

Pre-release build 96a78bc, 2026-10-20 and 2026-10-21.

| Case            | topolab OT | Best measured other package | Result       |
| --------------- | -------- | --------------------- | ------------ |
| n = 1000, d = 2 | 38.4 ms  | POT, 68.01 ms         | 1.77× faster |
| n = 1000, d = 3 | 41.3 ms  | POT, 70.91 ms         | 1.72× faster |
| n = 4000, d = 2 | 712.8 ms | POT, 1,466 ms         | 2.06× faster |
| n = 4000, d = 3 | 769.7 ms | POT, 1,640 ms         | 2.13× faster |

Stages of the same Chrome runs:

| Stage              | Case            | topolab OT | Best measured other package | Result       |
| ------------------ | --------------- | -------- | ---------------------- | ------------ |
| Cost matrix        | n = 1000, d = 2 | 1.3 ms   | OTT-JAX CPU, 0.6429 ms | 2.02× slower |
| Cost matrix        | n = 1000, d = 3 | 1.4 ms   | OTT-JAX CPU, 0.6778 ms | 2.07× slower |
| Cost matrix        | n = 4000, d = 2 | 15.4 ms  | OTT-JAX CPU, 10.01 ms  | 1.54× slower |
| Cost matrix        | n = 4000, d = 3 | 18.2 ms  | OTT-JAX CPU, 10.44 ms  | 1.74× slower |
| EMD                | n = 1000, d = 2 | 19.5 ms  | POT, 43.02 ms          | 2.21× faster |
| EMD                | n = 1000, d = 3 | 22.2 ms  | SciPy, 35.89 ms        | 1.62× faster |
| EMD                | n = 4000, d = 2 | 416.2 ms | POT, 1,001 ms          | 2.41× faster |
| EMD                | n = 4000, d = 3 | 474.7 ms | POT, 1,171 ms          | 2.47× faster |
| Sinkhorn, ε = 0.05 | n = 1000, d = 2 | 17.5 ms  | Julia, 21.43 ms        | 1.22× faster |
| Sinkhorn, ε = 0.05 | n = 1000, d = 3 | 17.6 ms  | POT, 20.65 ms          | 1.17× faster |
| Sinkhorn, ε = 0.05 | n = 4000, d = 2 | 281.2 ms | POT, 411 ms            | 1.46× faster |
| Sinkhorn, ε = 0.05 | n = 4000, d = 3 | 274.9 ms | POT, 412.7 ms          | 1.5× faster  |

OTT-JAX CPU times a persistent jitted solve and has no EMD; SciPy has no Sinkhorn. POT's `emd` at n = 4000, d = 3 reaches the optimum only with its documented iteration limit raised (the default limit stops before optimality), and it was timed with the raised limit.

## Persistence-diagram distances

Full matrices of bottleneck, Wasserstein-1 and Wasserstein-2 distances between H1 diagrams, L∞ ground norm, in Node 24, on the same pre-release build and dates. The distance code is shared with `@topolab/tda`, through which the benchmark ran it.

| Size                   | Whole pipeline, versus GUDHI with CGAL bottleneck and POT Wasserstein | Bottleneck stage | Wasserstein-1 stage | Wasserstein-2 stage |
| ---------------------- | --------------------------------------------------------------------- | ---------------- | ------------------- | ------------------- |
| 50 diagrams            | 393.4 ms, 5.35× faster                                                | 21.8× faster     | 2.67× faster        | 2.77× faster        |
| 200 diagrams           | 6521 ms, 5.29× faster                                                 | 21.4× faster     | 2.53× faster        | 2.74× faster        |

## Not measured

The WebGPU Sinkhorn, the experimental GPU matrix product and the other solvers (unbalanced, barycenter, sliced, Gromov–Wasserstein) have no reviewed speed measurement, so these docs give no speed for them.

## Accuracy

The comparisons with independent references are listed under [Numerical contracts](/concepts/numerical-contracts/#comparisons-with-independent-references): POT within 1e-7 absolute for the CPU solvers other than Gromov–Wasserstein, GUDHI and Hera for the diagram distances, and the parity of the WebGPU kernel below.

### WebGPU parity

Recorded 2026-11-26 on the 0.2.0 build, in headless Chrome with WebGPU (Metal) on the same machine. CPU is the f64 log-domain solver in wasm with tol 1e-10; GPU is the f32 kernel with tol 1e-5 (L¹ marginal). Both use ε-scaling with ratio 0.5.

|   n |   m |   d |    ε |  CPU cost |  GPU cost | Relative difference | GPU sweeps |
| --: | --: | --: | ---: | --------: | --------: | ------------------: | ---------: |
|  64 |  80 |   2 | 0.05 | 0.0713974 | 0.0713971 |              3.9e-6 |         60 |
| 256 | 256 |   3 | 0.02 | 0.0378656 | 0.0378653 |              7.8e-6 |        110 |
| 512 | 400 |   2 | 0.01 | 0.0127456 | 0.0127456 |              3.8e-6 |        150 |

Unbalanced, higher dimensions and over-relaxation, in the same run:

| Case                                                                             |  CPU cost |              GPU cost | Relative difference | Mass difference |
| -------------------------------------------------------------------------------- | --------: | --------------------: | ------------------: | --------------: |
| unbalanced ρ = 1, n = 96, m = 80, d = 1, ε = 0.05                                | 0.0217113 |             0.0217114 |              4.7e-6 |          4.6e-6 |
| unbalanced ρ = 0.3, n = m = 128, d = 4, ε = 0.05                                 | 0.0754439 |             0.0754443 |              4.3e-6 |          3.0e-6 |
| balanced n = 200, m = 150, d = 2, ε = 0.02, with ω = 1, ω = 1.5 and no ε-scaling | 0.0334941 | 0.0334941 (all three) |              1.5e-6 |               — |

The parity gate allows 2e-3 relative difference; it is a tested gate on these named scenarios, not a universal f32 accuracy bound.
