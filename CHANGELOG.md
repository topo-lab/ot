# Changelog

Every user-visible change to `@topolab/ot` is listed here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions
follow [Semantic Versioning](https://semver.org/), under which a 0.x version
promises no compatibility.

## [Unreleased] — first public release

- **Entry points.** `@topolab/ot` (the root), `@topolab/ot/experimental`
  (`GpuMatmul`, `GpuMatrix`), the binary `@topolab/ot/ot.wasm` for
  `load(source)`, and `@topolab/ot/package.json`.
- **Loading.** `load`, `unload`, `isLoaded` and `version`; the functions that
  need the module throw until `load()` resolves. Without an argument `load()`
  reads the packaged binary (from the file in Node, by `fetch` in a browser).
- **Costs.** `pairwiseCost` (squared Euclidean, Euclidean, Minkowski distance)
  and `pointCloud`.
- **Exact OT.** `emd` by network simplex (equal-mass square problems up to
  n = 512 first as assignments), with the potentials, and `emdVerify`, its
  LP-duality certificate.
- **Entropic OT.** `sinkhorn` (stabilised kernel scaling with over-relaxation
  by default, log-domain fallback, ε-scaling; `method: "dense"` is over-relaxed
  too), `sinkhornPlan`,
  `sinkhornDivergence`, KL-unbalanced `sinkhornUnbalanced`, fixed-support
  `barycenter` (`debiased: true` experimental) and entropic
  `gromovWasserstein` (experimental).
- **WebGPU.** `GpuSinkhorn`: log-domain Sinkhorn in f32 between point clouds of
  at most four coordinates, with the cost computed on the fly (no n×m matrix),
  balanced or unbalanced. `GpuMatmul` (experimental): f32 matrix products.
- **One-dimensional and sliced.** `wasserstein1d`, `slicedWasserstein` and
  `randomDirections` (the same bits on every host for a seed).
- **Persistence diagrams.** The exact `diagramWasserstein` and
  `diagramBottleneck` between the pairs of one homology dimension, with the
  matching.
- **Errors.** `TypeError` or `RangeError` naming the parameter for a bad
  argument, `Error` for a failure inside the engine or a call before `load()`.
  An input too large for the module's memory is a `RangeError` with
  `code: 'TOO_LARGE'` and a `details` object (types `CapacityError`,
  `CapacityDetails`); the instance is replaced before the error is thrown, so
  the next call needs no `load()`.
- **Runtimes.** ES modules only, no runtime dependencies. Node.js 20 or later,
  or a browser with WebAssembly SIMD, bulk memory and non-trapping
  float-to-integer conversion; WebGPU only for `GpuSinkhorn` and `GpuMatmul`.
- **Fixed: zero-weight points at small `reg`.** A zero-weight point far from
  the mass made the stabilised kernel overflow (`exp(2 f_i / reg)` on its
  diagonal), and `0 · ∞` turned the result of `sinkhorn` (`cost`,
  `marginalError`), `sinkhornPlan` and `sinkhornDivergence` into `NaN`. Such
  entries now multiply their zero weight to exactly zero, and the results
  equal those without the point (#11).
- **Fixed: `gromovWasserstein` reports `converged` once the plan has
  stopped.** Each inner Sinkhorn solve ran to a tenth of the last outer step,
  down to 1e-12; when the plan had stopped moving, that asked a
  near-permutation plan for a marginal error Sinkhorn cannot reach, and
  `converged` stayed `false` until `maxIter` ran out (three points at `reg`
  0.05, 0.1, 0.25 and 0.3). The inner tolerance no longer goes below `tol`,
  so `converged` means an f64 step within `tol` and a plan feasible to `tol`
  (to 1e-12 for a smaller `tol`).
- **Docs: the unbalanced `tol`.** `sinkhornUnbalanced` stops when a sweep at
  the final ε moves no potential by more than `tol · ε`; `EntropicOptions.tol`
  described it as an L¹ marginal error.
- **Licence.** MIT (LICENSE); third-party notices in THIRD_PARTY_LICENSES.md.
- **Name.** The library is topolab OT and its npm package is `@topolab/ot`,
  renamed from `@topolab/ot-wasm` before the first release: the library is
  named for what it computes, and this package is the WebAssembly build of its
  Rust core. Import specifiers and error messages name `@topolab/ot`.

The record of development before this release, with the measurements and
oracles that the documents and tests cite, is `docs/DEVELOPMENT_HISTORY.md` in
the source repository.
