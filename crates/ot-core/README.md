# topolab-ot

Optimal transport in pure Rust, with no dependencies outside topolab:

- exact transport by network simplex (`emd`), with dual potentials and an LP-duality certificate;
- entropic transport by Sinkhorn, with ε-scaling, and half the Sinkhorn loss [6](https://topolab.ai/ot/docs/references/#genevay-peyré-and-cuturi-2018);
- 1-D and sliced Wasserstein distances;
- unbalanced (KL-penalised) entropic transport;
- fixed-support entropic barycenters, plain or debiased (debiased: experimental);
- entropic Gromov–Wasserstein (experimental);
- the exact Wasserstein and bottleneck distances between persistence diagrams.

This is the engine of the npm package [`@topolab/ot`](https://www.npmjs.com/package/@topolab/ot) (0.2.2), compiled natively.
It builds for every target, `wasm32-unknown-unknown` included. Random directions and the persistence-diagram distances give the same bits on every target. The other solvers call the platform's `exp`, `ln` and `powf`, so their last bits can differ between targets.

```rust
use topolab_ot::cost::{pairwise, Metric};
use topolab_ot::emd::{emd, EmdOptions};

// Three source points and two target points in the plane, row-major.
let x = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
let y = [1.0, 1.0, 2.0, 0.0];
let cost = pairwise(&x, &y, 2, Metric::SqEuclidean)?;

let a = [1.0 / 3.0; 3];
let b = [0.5; 2];
let result = emd(&a, &b, &cost, &EmdOptions::default())?;
assert_eq!(result.plan.len(), 3 * 2);
assert!(result.cost > 0.0);
# Ok::<(), topolab_ot::OtError>(())
```

All matrices are dense, row-major `f64` slices: a cost between `n` sources and `m` targets has length `n * m`, with `C[i*m + j]`.
Invalid input returns an `OtError`; the solvers do not panic on it.

Documentation: the API reference at <https://docs.rs/topolab-ot>; getting started in Rust at <https://topolab.ai/ot/docs/getting-started/?lang=rust>; the Rust items of each function of the npm package at <https://topolab.ai/ot/docs/api/?lang=rust>; the guides at <https://topolab.ai/ot/docs/?lang=rust>.

## Licence

`MIT AND BSL-1.0 AND SunPro`. topolab's code is MIT (LICENSE). The network simplex pivot is derived from LEMON (Boost Software License 1.0), and the logarithm used for random directions is derived from fdlibm; THIRD_PARTY_LICENSES.md has both notices.
