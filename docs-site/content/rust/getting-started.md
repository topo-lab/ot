---
title: Getting started (Rust)
description: Add the topolab-ot crate, run a first exact and entropic solve, the error type, and the Rust function for each function of the npm package.
---

The crate `topolab-ot` is the Rust engine of `@topolab/ot` and of the Python package `topolab-ot`. It has no dependencies outside topolab, forbids unsafe code and builds for every target, `wasm32-unknown-unknown` included. Its API reference is on [docs.rs](https://docs.rs/topolab-ot).

## Install

```sh
cargo add topolab-ot
```

The crate needs Rust 1.86 or later (its `rust-version`). The library is `topolab_ot`.

## First computation

The first computation of [Getting started](/getting-started/#first-computation) in Rust: three points against three points in the plane, with uniform weights. `emd` gives the exact optimum and `certificate::verify` checks its LP-duality certificate; `sinkhorn` gives the entropic solution at ε = 0.1.

```rust
use topolab_ot::certificate::verify;
use topolab_ot::cost::{pairwise, Metric};
use topolab_ot::emd::{emd, EmdOptions};
use topolab_ot::sinkhorn::{sinkhorn, SinkhornOptions};
use topolab_ot::OtError;

fn main() -> Result<(), OtError> {
    // 3 points in the plane, row-major: (0, 0), (1, 0), (0, 1)
    let x = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    let y = [1.0, 1.0, 2.0, 0.0, 0.0, 2.0];
    let a = [1.0 / 3.0; 3]; // weights of x
    let b = [1.0 / 3.0; 3]; // weights of y

    let cost = pairwise(&x, &y, 2, Metric::SqEuclidean)?; // 3 × 3, row-major
    let exact = emd(&a, &b, &cost, &EmdOptions::default())?; // exact optimal transport
    println!("{:.6}", exact.cost); // 1.333333
    // The LP-duality certificate holds:
    println!("{}", verify(&a, &b, &cost, &exact, 1e-9).is_ok()); // true

    let opts = SinkhornOptions { reg: 0.1, ..SinkhornOptions::default() };
    let soft = sinkhorn(&a, &b, &cost, &opts)?; // entropic transport
    println!("{} {:.4}", soft.converged, soft.transport_cost); // true 1.3334
    println!("{}", soft.plan(&a, &b, &cost, 0.1)?.len()); // 9
    Ok(())
}
```

Each comment after a `println!` is what the line prints.

## Conventions

- Every matrix is a dense, row-major `&[f64]`: a cost between `n` sources and `m` targets has `n * m` entries, `C[i * m + j]`. A point cloud is a row-major slice of `n * d` coordinates with its dimension `d` passed beside it.
- Each solver takes an options struct (`SinkhornOptions`, `EmdOptions`, `UnbalancedOptions`, `BarycenterOptions`, `GromovOptions`) that implements `Default`. npm requires `reg` and `regM`; the Rust structs have a default for them, so set them explicitly. An ε-scaling ratio is `epsilon_scaling: Option<f64>`, with `None` for npm's `0`.
- Results are structs with public fields. Two fields are named differently from npm: the transport cost of `SinkhornResult` and `UnbalancedResult` is `transport_cost`, the objective of `GromovResult` is `gw_dist`.
- The persistence-diagram functions take a diagram as a flat `[birth, death, …]` slice, as npm does, and return the matching as `(Option<usize>, Option<usize>)` pairs, `None` for the diagonal.

## Errors

Invalid input returns an `Err` instead of panicking: the crate documents this for every solver, and its tests check every public entry point with invalid input. The error type is `topolab_ot::OtError`, an enum marked `#[non_exhaustive]` (new variants may come in a minor release, so match it with a wildcard arm). Its `Display` is a message that names the argument and, for a value out of range, the values it may take. `certificate::verify` returns `Err(Rejection)` instead: `Rejection::Problem` for a problem out of range, `Rejection::Violation` for a result that fails the certificate.

```rust
use topolab_ot::sinkhorn::{sinkhorn, SinkhornOptions};
use topolab_ot::OtError;

fn main() {
    let opts = SinkhornOptions { reg: -1.0, ..SinkhornOptions::default() };
    let error = sinkhorn(&[1.0], &[1.0], &[0.0], &opts).unwrap_err();
    println!("{}", matches!(error, OtError::InvalidParameter { name: "reg", .. })); // true
    println!("{error}"); // reg must be positive and finite, got -1
}
```

`OtError::TooLarge` is a fixed input limit, refused before anything that size is allocated (`persistence::wasserstein` above 16,777,216 cost entries). Native allocation failure follows the operating system and Rust's allocator; the crate makes no recovery promise for it.

Random directions and the persistence-diagram distances give the same bits on every target. The other solvers call the platform's `exp`, `ln` and `powf`, so their last bits, and the iteration count of an iterative solver, can differ between targets.

## npm, Python and Rust

Each function of the npm package, the Python package and the crate. Rust paths are below `topolab_ot::`.

| npm (`@topolab/ot`)                   | Python (`topolab_ot`)           | Rust (`topolab_ot`)                                                                     |
| ------------------------------------- | ------------------------------- | --------------------------------------------------------------------------------------- |
| `pairwiseCost`                        | `pairwise_cost`                 | `cost::pairwise` with a `cost::Metric`                                                  |
| `sinkhorn`                            | `sinkhorn`                      | `sinkhorn::sinkhorn`                                                                    |
| `sinkhornPlan`                        | `sinkhorn_plan`                 | `sinkhorn::plan_from_potentials`, or the `plan` method of the result                    |
| `sinkhornDivergence`                  | `sinkhorn_divergence`           | `sinkhorn::sinkhorn_divergence`: the four costs, without `converged`, `marginal_error` or `iterations` |
| `sinkhornUnbalanced`                  | `sinkhorn_unbalanced`           | `unbalanced::sinkhorn_unbalanced`                                                       |
| `emd`                                 | `emd`                           | `emd::emd` (the dense plan) and `emd::emd_sparse` (`support` and `mass`)                |
| `emdVerify`                           | `emd_verify`                    | `certificate::verify`                                                                   |
| `wasserstein1d`                       | `wasserstein_1d`                | `one_d::wasserstein_1d`, with the weights required                                      |
| `slicedWasserstein`                   | `sliced_wasserstein`            | `one_d::sliced_wasserstein`, with the weights required                                  |
| `randomDirections`                    | `random_directions`             | `directions::random_directions`                                                         |
| `barycenter`                          | `barycenter`                    | `barycenter::barycenter`                                                                |
| `gromovWasserstein` (experimental)    | `gromov_wasserstein`            | `gromov::entropic_gromov_wasserstein`, arguments `(C1, a, C2, b, opts)`                 |
| `diagramWasserstein`                  | `diagram_wasserstein`           | `persistence::wasserstein`                                                              |
| `diagramBottleneck`                   | `diagram_bottleneck`            | `persistence::bottleneck`                                                               |
| `version`                             | `version`, `__version__`        | none                                                                                    |
| `load`, `unload`, `isLoaded`          | none                            | none                                                                                    |
| `pointCloud`                          | none: an `(n, d)` array         | none: a row-major slice and `d`                                                         |
| `GpuSinkhorn` (WebGPU)                | none                            | none                                                                                    |
| `GpuMatmul`, `GpuMatrix` (WebGPU, `@topolab/ot/experimental`) | none    | none                                                                                    |

The WebGPU solvers are in the npm package only. These are in the crate only:

| Rust                                     | What it is                                                                                                   |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `sinkhorn::symmetric_sinkhorn`           | `OT_ε(α, α)` by the averaged fixed point, the self-terms of the divergence                                   |
| `sinkhorn::sinkhorn_divergence_dual`     | The Sinkhorn divergence from the dual objectives instead of the transport costs                              |
| `emd::EmdSolver`                         | `emd_sparse` with its buffers kept between solves                                                            |
| `directions::Directions`                 | The stream of `random_directions`, drawn in parts; `directions::fold_seed` folds a seed as npm does           |
| `linalg::matmul_f32`                     | An f32 matrix product on the CPU                                                                             |
| `check_reg`, `matrix_len`                | The check of an ε, and the length `n * m` of a matrix as a `u64`                              |
| Options `check_every`, `overrelaxation`, `mixed_precision` | Controls that npm fixes: the convergence-check interval of the log-domain sweeps, over-relaxation of `barycenter` and `sinkhorn_unbalanced`, the f32 products of `entropic_gromov_wasserstein` |

## Next

- [API reference (Rust)](https://docs.rs/topolab-ot) on docs.rs.
- The guides: [Persistence-diagram distances](/guides/persistence-diagrams/), [1-D and sliced Wasserstein](/guides/one-d-and-sliced/) and [Reproducible directions](/guides/random-directions/) have their example in Rust too; the others apply to the Rust functions of the table above.
