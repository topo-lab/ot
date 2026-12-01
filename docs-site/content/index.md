---
title: Overview
description: What topolab OT computes, which parts are stable and which experimental, where it runs and its licence.
---

topolab OT is a library for discrete optimal transport that runs in the browser, in Web Workers and in Node.js; its npm package is `@topolab/ot`. A Rust core compiled to WebAssembly does the CPU work in f64; a WebGPU kernel solves entropic problems between point clouds in f32. The TypeScript layer checks the arguments and passes typed arrays to the engine. The same Rust core is a Python package and a Rust crate.

## Packages

| Package                              | Install                    | Start                                                | API reference                                                                     |
| ------------------------------------ | -------------------------- | ---------------------------------------------------- | --------------------------------------------------------------------------------- |
| `@topolab/ot` 0.2.0 (npm)            | `npm install @topolab/ot`  | [Getting started](/getting-started/?lang=javascript) | [in JavaScript](/api/?lang=javascript)                                            |
| `topolab-ot` 0.1.0 (PyPI, Python)    | `pip install topolab-ot`   | [Getting started](/getting-started/?lang=python)     | [in Python](/api/?lang=python)                                                    |
| `topolab-ot` 0.1.0 (crates.io, Rust) | `cargo add topolab-ot`     | [Getting started](/getting-started/?lang=rust)       | [in Rust](/api/?lang=rust), with links to [docs.rs](https://docs.rs/topolab-ot) |

The Python package and the crate have the CPU functions; `GpuSinkhorn` and the experimental `GpuMatmul` run on WebGPU and are in the npm package only. The language selector in the header shows every example and the [API reference](/api/) in JavaScript, Python or Rust, or in all three; the names below are the npm package's (`pairwise_cost` in Python, `cost::pairwise` in Rust: see the table in [Getting started](/getting-started/#npm-python-and-rust)).

## What it computes

- **Exact optimal transport**: the transportation LP by network simplex, with square equal-mass problems up to n = 512 solved first as assignments (`emd`), and a check of the LP-duality certificate of a plan (`emdVerify`). `emd`'s plan passes it at the default tolerance: its marginals are within 2⁻⁵² Σa of `a` and `b`, and its cost is optimal for those marginals.
- **Entropic optimal transport**: Sinkhorn on the CPU (`sinkhorn`, `sinkhornPlan`, `sinkhornDivergence`) and on WebGPU (`GpuSinkhorn`).
- **Unbalanced transport**: KL-penalised marginals (`sinkhornUnbalanced`, and `GpuSinkhorn` with a finite `regM`).
- **Barycenters**: fixed-support entropic barycenters by iterative Bregman projection, plain or debiased (`barycenter`).
- **Gromov–Wasserstein**: entropic, between two spaces given by symmetric structure matrices (`gromovWasserstein`).
- **One-dimensional and sliced Wasserstein**: the closed form on the line and its average over projections (`wasserstein1d`, `slicedWasserstein`), with seeded directions (`randomDirections`).
- **Persistence-diagram distances**: exact Wasserstein and bottleneck distances with an optimal matching (`diagramWasserstein`, `diagramBottleneck`).
- **Cost matrices**: squared Euclidean, Euclidean and Minkowski (`pairwiseCost`).

## Status

Stable means part of the API that the package intends to keep: a change to it is listed in the changelog. Experimental means it may change or go away in any release. The label, not the entry point, tells which is which: `gromovWasserstein` and `barycenter`'s `debiased: true` are experimental and are exported from the root, while the `@topolab/ot/experimental` entry holds the GPU matrix product only.

| Function                                                   | Status                 | Checked against                                                                                                          |
| ---------------------------------------------------------- | ---------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `pairwiseCost`                                             | stable                 | SciPy `cdist`; hand-computed values                                                                                      |
| `sinkhorn`, `sinkhornPlan`, `sinkhornDivergence`           | stable                 | POT `sinkhorn(method='sinkhorn_log')`, `sinkhorn2`; closed forms                                                         |
| `emd`                                                      | stable                 | POT `emd`; LP-duality certificate on random instances; brute force and exact integer optima                              |
| `emdVerify`                                                | stable                 | recorded verdicts and messages; a second implementation in JavaScript on 20,000 random results                           |
| `wasserstein1d`, `slicedWasserstein`                       | stable                 | POT `wasserstein_1d`, `sliced_wasserstein_distance`; exact EMD on 1-D inputs                                             |
| `randomDirections`                                         | stable                 | a recorded output, bit for bit; the reference xoshiro128** stream                                                        |
| `sinkhornUnbalanced`                                       | stable                 | POT `sinkhorn_unbalanced`                                                                                                |
| `barycenter` (plain IBP)                                   | stable                 | POT `bregman.barycenter`                                                                                                 |
| `barycenter` with `debiased: true`                         | **experimental**       | 15 accepted small-support POT references; not under the 1e-7 POT claim                                                   |
| `gromovWasserstein`                                        | **experimental**       | POT `entropic_gromov_wasserstein` with the same initial plan                                                             |
| `diagramWasserstein`, `diagramBottleneck`                  | stable                 | GUDHI `wasserstein_distance` and `bottleneck_distance(e=0)`, Hera bottleneck (δ = 0), brute force over partial matchings |
| `GpuSinkhorn`                                              | stable (d ≤ 4, f32)    | the f64 CPU solver, on parity scenarios in headless Chrome                                                               |
| `GpuMatmul`, `GpuMatrix` (`@topolab/ot/experimental`) | **experimental** (f32) | an f64 product, within 1e-6 relative to the largest entry for k ≤ 300 (the f32 error grows as √k · 2⁻²⁴)                 |

Diagnostic fields of `CapacityDetails` are marked `@internal` in the type declarations and are not part of the stable API.

## Conventions

The npm package's; those of the Python package and the crate are under [Conventions](/getting-started/#conventions) in Getting started.

- Call `await load()` once; every other function is then a plain synchronous call. `pointCloud` does not need the module, and `GpuSinkhorn` is asynchronous.
- Matrices are row-major flat arrays (`M[i·m + j]`). Weights, matrices and values are a `Float64Array` or an array of numbers. Point clouds are `{ coords: Float64Array, d }`, with `d` coordinates per point.
- Option names follow POT: `M` is the cost matrix, `cost` the scalar objective, `a` and `b` the marginal weights, `reg` the entropic regularisation ε, `regM` the unbalanced penalty, `tol` and `maxIter` the stopping controls. A variant is an option, not another function.
- Every result is plain data (typed arrays, numbers and booleans), so `postMessage` and `structuredClone` keep all of it.
- Iterative solvers report `iterations` and `converged`. Check `converged` before using a result.

## Platforms

- Node.js 20 or later.
- A browser with WebAssembly SIMD, bulk memory, reference types, multi-value and non-trapping float-to-integer conversion (first available in Chrome 96, Firefox 89 and Safari 16.4).
- WebGPU only for `GpuSinkhorn` and the experimental `GpuMatmul`; everything else runs on the CPU.
- ES modules only, no runtime dependencies.
- The Python package: CPython 3.10 or later with NumPy 1.23 or later; wheels for macOS, Linux and Windows (see [Getting started](/getting-started/?lang=python#install)).
- The Rust crate: Rust 1.86 or later.

The versions actually tested are listed under [Platforms tested](/concepts/platforms/); they are not minimums.

## Licence

MIT, © topolab. The network simplex pivot of `emd` is derived from LEMON 1.3.1 under the Boost Software License 1.0; the details and the other notices are under [Licences](/licences/).
