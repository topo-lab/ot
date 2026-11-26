# Changelog

Every user-visible change to `@topolab/ot` is listed here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions
follow [Semantic Versioning](https://semver.org/), under which a 0.x version
promises no compatibility.

## [0.2.0] — first public release

- **Entry points.** `@topolab/ot` (the root), `@topolab/ot/experimental`
  (`GpuMatmul`, `GpuMatrix`), the binary `@topolab/ot/ot.wasm` for
  `load(source)`, and `@topolab/ot/package.json`.
- **Loading.** `load`, `unload`, `isLoaded` and `version`; the functions that
  need the module throw until `load()` resolves. Without an argument `load()`
  reads the packaged binary (from the file in Node, by `fetch` in a browser);
  it also takes a URL, a `Request`, a `Response`, the bytes (any
  `ArrayBufferView`) or a compiled `WebAssembly.Module`.
- **Costs.** `pairwiseCost` (squared Euclidean, Euclidean, Minkowski distance)
  and `pointCloud`.
- **Exact OT.** `emd` by network simplex (equal-mass square problems up to
  n = 512 first as assignments), with the potentials, and `emdVerify`, a
  check of the LP-duality certificate of a plan, which `emd`'s own plan
  passes at the default tolerance at every scale of the masses.
- **Entropic OT.** `sinkhorn` (stabilised kernel scaling with over-relaxation
  by default, log-domain fallback, ε-scaling; `method: "dense"` is over-relaxed
  too), `sinkhornPlan`,
  `sinkhornDivergence`, KL-unbalanced `sinkhornUnbalanced`, fixed-support
  `barycenter` (`debiased: true` experimental) and entropic
  `gromovWasserstein` (experimental). Zero weights are allowed; their plan
  entries are exactly 0. `sinkhorn`, `sinkhornDivergence` and
  `sinkhornUnbalanced` never report a result that is not finite as
  converged.
- **WebGPU.** `GpuSinkhorn`: log-domain Sinkhorn in f32 between point clouds of
  at most four coordinates, with the cost computed on the fly (no n×m matrix),
  balanced or unbalanced. `GpuMatmul` (experimental): f32 matrix products.
- **One-dimensional and sliced.** `wasserstein1d`, `slicedWasserstein` and
  `randomDirections` (reproducible bit for bit from a seed: its logarithm is
  fdlibm's, not the host's).
- **Persistence diagrams.** The exact `diagramWasserstein` and
  `diagramBottleneck` between the pairs of one homology dimension, with the
  matching.
- **Errors.** `TypeError` or `RangeError` naming the parameter for a bad
  argument (for a value out of range, with the values it may take; for an
  entry of an array, with its index), `Error` for a failure inside the engine
  or a call before `load()`.
  An unknown key of an options object or of an input object (a point cloud,
  the problem of `GpuSinkhorn.solve`, the result `emdVerify` checks) and an
  entry of a number array that is not a number are `TypeError`s; typed arrays
  from another realm are accepted.
  An input too large for the module's memory is a `RangeError` with
  `code: 'TOO_LARGE'` and a `details` object (types `CapacityError`,
  `CapacityDetails`); the instance is replaced before the error is thrown, so
  the next call needs no `load()`.
- **Runtimes.** ES modules only, no runtime dependencies. Node.js 20 or later,
  or a browser with WebAssembly SIMD, bulk memory, reference types,
  multi-value and non-trapping float-to-integer conversion; WebGPU only for
  `GpuSinkhorn` and `GpuMatmul`. A page with a Content Security Policy needs
  `'wasm-unsafe-eval'` in `script-src`.
- **Licence.** MIT (LICENSE); third-party notices in THIRD_PARTY_LICENSES.md.
- **Name.** The library is topolab OT and its npm package is `@topolab/ot`.
