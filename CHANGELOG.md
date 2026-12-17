# Changelog

Every user-visible change to the npm package `@topolab/ot`, the Python
package `topolab-ot` and the Rust crate `topolab-ot` is listed here, under the
package and version it ships in. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/), under which a 0.x version promises
no compatibility.

## `@topolab/ot` [0.3.0] and Python package and Rust crate `topolab-ot` [0.2.0] (unreleased)

### Breaking change and migration

| API | TypeScript | Rust | Python |
| --- | --- | --- | --- |
| Gromov–Wasserstein discrepancy | `GromovResult.cost` → `EntropicGromovWassersteinResult.cost` | `GromovResult.gw_dist` → `EntropicGromovWassersteinResult.gw_discrepancy` | `GromovResult.cost` → `EntropicGromovWassersteinResult.cost` |
| EMD verification failure | — | `Violation::DualityGap` → `Violation::ComplementarySlacknessAndDualFeasibility` | — |
| EMD message | Combined complementary slackness and dual feasibility error exceeds tolerance | Same, with measured terms and bound | Same, with measured terms and bound |
| GPU only, last checked residual before the extra update, ∞ if unchecked | `marginalError` → `stoppingResidual` | — | — |
| Sinkhorn dual, ordinary and symmetric | `dualValue` includes the mass correction | `dual_value` includes the mass correction | `dual_value` includes the mass correction |
| Dual divergence | Uses the corrected cross term and both corrected self terms | Same | Same |
| Entropic Gromov–Wasserstein | `gromovWasserstein` → `entropicGromovWasserstein`, `GromovOptions` → `EntropicGromovWassersteinOptions`, `GromovResult` → `EntropicGromovWassersteinResult` | `entropic_gromov_wasserstein` unchanged, `GromovOptions` → `EntropicGromovWassersteinOptions`, `GromovResult` → `EntropicGromovWassersteinResult` | `gromov_wasserstein` → `entropic_gromov_wasserstein`, `GromovResult` → `EntropicGromovWassersteinResult` |
| Balanced and unbalanced Sinkhorn, including GPU | `cost` → `transportCost` | `transport_cost` unchanged | `cost` → `transport_cost` |
| Wasserstein cost-entry limit | `diagramWasserstein` and `diagramBottleneck` | `persistence::wasserstein` and `persistence::bottleneck` | `diagram_wasserstein` and `diagram_bottleneck` |
| Initial plan error | Reports the marginal error of `initialPlan` and tolerance | Reports the marginal error of `initial_plan` and tolerance | Same as Rust |
| Sinkhorn–Knopp scaling | `dense` → `sinkhornKnopp` | `Method::Dense` → `Method::SinkhornKnopp` | `dense` → `sinkhorn_knopp` |
| Stabilized scaling (default) | `log` → `sinkhornStabilized` | `Method::Log` → `Method::SinkhornStabilized` | `log` → `sinkhorn_stabilized` |

The corrected Sinkhorn dual is ⟨a,f⟩ + ⟨b,g⟩ − ε(ΣP − Σa·Σb) at the
returned potentials, including when iteration stops early. With unit masses,
C = [1], ε = 1 and zero sweeps, the result changes from 0 to 1 − exp(−1).
The transport-cost divergence is unchanged. GPU stopping uses the last
checked row L¹ error in balanced mode and maxᵢ abs(Δfᵢ)/ε before
overrelaxation in unbalanced mode. The separate mass check still applies.

The Rust field `gw_discrepancy` holds the Gromov–Wasserstein discrepancy evaluated at the
returned plan, without entropy, a square root or a factor of ½. In
[Peyré, Cuturi & Solomon, §2.2](https://proceedings.mlr.press/v48/peyre16.pdf),
the loss compares a single pair of matrix entries. The field sums that
loss over the plan twice. The calculation is unchanged. There is no alias.

## `@topolab/ot` [0.2.2]

- WebAssembly includes the exact transport fixes in `topolab-ot` 0.1.3.
- The WebGPU documentation specifies which marginals hold with over-relaxation
  and which matrix products use the CPU threshold.

## Python package `topolab-ot` and Rust crate `topolab-ot` [0.1.3]

- Exact transport rescales extreme costs by powers of two before solving.
  At a cost scale of `1e308`, an overflowing reduced cost could previously
  leave the initial plan unchanged even when a cheaper plan existed.
  Assignment, network simplex, diagram matching and the independent
  optimality check now guard against non-finite arithmetic.
- The API documentation gives the pivot limit, the correction from the
  Sinkhorn potential sum to the dual objective, and the normalizations
  of the Sinkhorn loss and Gromov–Wasserstein discrepancy.

## `@topolab/ot` [0.2.1]

- The JavaScript loader can retry after a WebAssembly module fails to export a
  required function. It releases its reference to the input buffer when
  loading succeeds or fails.
- The WebAssembly build includes the shared solver changes in `topolab-ot`
  0.1.2. WebGPU also checks the relative mass difference for subnormal totals.

## Python package `topolab-ot` and Rust crate `topolab-ot` [0.1.2]

- Gromov–Wasserstein evaluates the square loss on the returned plan even when
  it reaches the iteration limit. Convergence does not guarantee a local
  minimum.
- One-dimensional and sliced Wasserstein transport combine weights at the same
  location before normalization. Splitting mass among identical points no
  longer adds spurious cost.
- Balanced solvers and EMD verification check the relative difference between
  total masses even for subnormal totals. EMD verification compares column
  sums with the rescaled target.
- Euclidean distances remain accurate when squaring would overflow or
  underflow. A positive squared distance or powered transport cost that rounds
  to zero raises an error.
- Exact transport and persistence diagram matching use less peak memory
  because the network simplex stores flow on tree edges and checks candidate
  edges as it scans them.
- For equal weights, one-dimensional and sliced transport sort coordinates
  without an index array. Sliced transport reuses the projection buffer.
  Gromov–Wasserstein reuses the previous plan as workspace.
- On AArch64, the assignment solver uses NEON instructions for column
  reduction and shortest path updates. It keeps the scalar tie rules and
  checks the same optimality certificate.

## Python package `topolab-ot` and Rust crate `topolab-ot` [0.1.1]

- **The packages name their source repository.** The PyPI page of
  `topolab-ot` lists Repository, Issues and Changelog, and the crates.io page
  of `topolab-ot` links the repository, <https://github.com/topo-lab/ot>,
  which is public. The crate's keyword `earth-movers-distance` is
  `earth-movers` (crates.io takes keywords of fewer than 20 characters). The
  two support crates, `topolab-memory-phase` and `topolab-musl-math`, are
  0.1.1 too and link topolab TDA's repository, where they are kept. No
  function and no result changes: the code is that of 0.1.0.

## Python package `topolab-ot` [0.1.0] — first release

- **Functions.** The CPU functions of `@topolab/ot` 0.2.0 in snake_case:
  `pairwise_cost`, `sinkhorn`, `sinkhorn_plan`, `sinkhorn_divergence`,
  `sinkhorn_unbalanced`, `emd`, `emd_verify`, `wasserstein_1d`,
  `sliced_wasserstein`, `random_directions`, `barycenter`,
  `gromov_wasserstein` (experimental), `diagram_wasserstein`,
  `diagram_bottleneck` and `version`, computed by the same Rust engine,
  called natively in float64. Arrays are positional arguments; every option
  is a keyword-only argument with the npm default.
- **Arrays.** NumPy arrays in and out: a point cloud is an `(n, d)` array, a
  cost matrix `(n, m)` (or its `n * m` entries), a persistence diagram
  `(k, 2)`; `barycenter` takes the histograms as a `(k, n)` array.
- **Results.** Frozen dataclasses with the npm result's fields in snake_case
  (`SinkhornResult`, `SinkhornDivergenceResult`, `UnbalancedResult`,
  `EmdResult`, `EmdVerification`, `BarycenterResult`, `GromovResult`,
  `DiagramMatching`).
- **Errors.** `TypeError` for a value of the wrong type, `ValueError` for one
  out of range (the npm message in this package's names), `RuntimeError` for
  the exact solver's pivot limit, `MemoryError` for a buffer that cannot be
  held.
- **Threads.** Every function releases the GIL while the engine runs.
- **Platforms.** CPython 3.10 or later with NumPy 1.23 or later; abi3 wheels
  for macOS (arm64, x86_64), Linux (manylinux_2_28, x86_64 and aarch64) and
  Windows (x86_64), and a source distribution that builds with Rust 1.86 or
  later. Type stubs ship with the package.
- **Licence.** MIT, with the BSL-1.0 and SunPro notices of the engine
  (LICENSE, THIRD_PARTY_LICENSES.md).

## Rust crate `topolab-ot` [0.1.0] — first release

- **Modules.** `cost` (pairwise cost matrices), `sinkhorn` (entropic
  transport, its plan and the Sinkhorn divergence, also as the packages
  compute them: `sinkhorn_plan` with their checks, and
  `sinkhorn_divergence_detailed` with the status of its three solves),
  `unbalanced`, `emd`
  (exact transport, dense or sparse, and `EmdSolver`, which keeps its
  buffers between solves), `certificate` (the LP-duality certificate of a
  plan), `one_d` (1-D and sliced Wasserstein), `directions` (reproducible
  unit directions), `barycenter`, `gromov` (experimental), `persistence`
  (the Wasserstein and bottleneck distances between persistence diagrams)
  and `linalg` (an f32 matrix product): the engine of `@topolab/ot` 0.2.0
  and of the Python package.
- **Errors.** Invalid input returns `Err(OtError)` instead of panicking;
  `OtError` is `#[non_exhaustive]`. `certificate::verify` returns
  `Err(Rejection)`, `sinkhorn::sinkhorn_divergence_detailed`
  `Err(DivergenceError)`, which names the solve that failed.
- **Targets.** No dependencies outside topolab, no unsafe code; it builds for
  every target, `wasm32-unknown-unknown` included. Rust 1.86 or later.
- **Licence.** MIT AND BSL-1.0 AND SunPro (LICENSE, THIRD_PARTY_LICENSES.md).

## `@topolab/ot` [0.2.0] — first public release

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
